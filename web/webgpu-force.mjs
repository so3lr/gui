// SO3LR energies and forces on the GPU through WebGPU (Tauri S, M and L). Everything per atom and
// per pair runs in WGSL kernels (webgpu-kernels.mjs): the neighbour rows, the pair geometry and the
// short-range repulsion (positions as hi + lo float32 pairs), the model (its attention layers, post
// blocks and heads, forward and backward), the charge equilibration, the long range (electrostatics
// and dispersion over all pairs within the long-range cutoff) and the per-atom forces and energies;
// here the energy's float64 sum. One submission per evaluation, one read of [N 4]. evaluate.md runs
// whole Langevin MD runs on the GPU and evaluate.optimize whole relaxations, many steps per
// submission, reading back only the frames kept.
//
// The weights file is the CPU kernels' (browser-engine/export_weights.py); the tables the model
// needs are made from it when it loads: the radial filters' (on the GPU) and the long range's
// electrostatic pair function (here, float64).
import {
  attnOffsets, pairFwdWGSL, pairBwdWGSL, rowBwdWGSL, pairTablesWGSL, pairForceWGSL,
  postBwdWGSL, postFwdWGSL,
  lrFinishWGSL, lrPrepWGSL, lrSg4WGSL, lrSumWGSL, lrSymWGSL, ewaldStructWGSL, ewaldForceWGSL,
  packPolyWGSL, postOffsets, saveOffsets, subgroupCheckWGSL, tablesWGSL, rowsWGSL, rowsCellWGSL,
  cellBoundWGSL, cellCountWGSL, cellScanWGSL, cellScatterWGSL,
  pruneVerletWGSL, pairStartsWGSL, pairsWGSL, assembleWGSL, mdWGSL, lbfgsWGSL, stageFrameWGSL,
} from './webgpu-kernels.mjs';
import { fetchWeights } from './download.mjs';

const GPU_PHI_INTERVALS = 1024;
const KE = 14.399645351950548, HARTREE = 27.211386024367243, BOHR = 0.5291772105638411;
const GAMMA = 0.944863062918464;
const GAMMA_FIT = [-0.00433008, 0.24428889, 0.04125273, -0.00078893];
// rows: room for 10 % more neighbours than the most an atom has (30 % in MD, where they are found
// on the GPU between reads), in multiples of 16
const ROW_HEADROOM = 1.1, MD_HEADROOM = 1.3, ROW_MULTIPLE = 16, VERLET_SKIN = 0.8;

// ---- the weights file (SO3LRW01, export_weights.py) -------------------------------------------
export function parseWeights(buffer) {
  const u8 = new Uint8Array(buffer);
  if (new TextDecoder().decode(u8.subarray(0, 8)) !== 'SO3LRW01') throw Error('Not an SO3LR weights file.');
  const hl = new DataView(buffer).getUint32(8, true);
  const data0 = 12 + hl;
  const statics = {}, arrays = {};
  for (const line of new TextDecoder().decode(u8.subarray(12, data0)).split('\n')) {
    const p = line.trim().split(/\s+/);
    if (p[0] === 's') statics[p[1]] = p[2];
    else if (p[0] === 'a') arrays[p[1]] = { t: p[2], off: +p[3], shape: p.slice(5).map(Number) };
  }
  const get = (name) => {
    const a = arrays[name];
    if (!a) throw Error('weights file: no array ' + name);
    const count = a.shape.reduce((x, y) => x * y, 1);
    const src = buffer.slice(data0 + a.off, data0 + a.off + count * (a.t === 'f8' ? 8 : 4));
    return Float64Array.from(a.t === 'f8' ? new Float64Array(src) : new Float32Array(src));
  };
  return { statics, has: (n) => n in arrays, shape: (n) => arrays[n]?.shape, get, num: (n) => Number(statics[n]) };
}

// ---- numerics (float64) -----------------------------------------------------------------------
const silu = (x) => x / (1 + Math.exp(-x));
const softplus = (x) => Math.log1p(Math.exp(-Math.abs(x))) + Math.max(x, 0);

// erf by its positive series erf(x) = 2/sqrt(pi) exp(-x^2) sum 2^n x^(2n+1) / (2n+1)!! (no
// cancellation; 1 in float64 from x = 6)
function erf(x) {
  if (x < 0) return -erf(-x);
  if (x >= 6) return 1;
  let term = x, sum = x;
  for (let n = 1; n < 400; n++) {
    term *= (2 * x * x) / (2 * n + 1);
    sum += term;
    if (term < 1e-17 * sum) break;
  }
  return (2 / Math.sqrt(Math.PI)) * Math.exp(-x * x) * sum;
}

// so3lr's switching_fn(x, on, off) and its derivative
function switchFn(x, on, off) {
  const c = (x - on) / (off - on), p = 1 - c;
  const sa = p > 0 ? Math.exp(-1 / p) : 0, sb = c > 0 ? Math.exp(-1 / c) : 0;
  const da = sa > 0 ? -sa / (p * p) / (off - on) : 0, db = sb > 0 ? sb / (c * c) / (off - on) : 0;
  const den = sa + sb;
  if (!(den > 0)) return [0, 0];
  return [sa / den, (da * sb - sa * db) / (den * den)];
}

// engine._bernstein64 on np.linspace(0, end, n + 1): basis and d/dr, [n + 1, nb] each
function bernstein(end, n, nb) {
  const lsum = (hi) => { let s = 0; for (let i = 1; i <= hi; i++) s += Math.log(i); return s; };
  const logFact = lsum(nb - 1);
  const b = Array.from({ length: nb }, (_, k) => logFact - lsum(k) - lsum(nb - 1 - k));
  const basis = new Float64Array((n + 1) * nb), dbasis = new Float64Array((n + 1) * nb);
  for (let i = 0; i <= n; i++) {
    const r = i === n ? end : i * (end / n);
    const x = Math.exp(-GAMMA * r);
    if (x === 0 || x === 1) continue;
    for (let k = 0; k < nb; k++) {
      const kr = nb - 1 - k;
      const v = Math.exp(b[k] + (k ? k * Math.log(x) : 0) + (kr ? kr * Math.log1p(-x) : 0));
      const dlog = (k ? k / x : 0) - (kr ? kr / (1 - x) : 0);
      basis[i * nb + k] = v;
      dbasis[i * nb + k] = v * dlog * (-GAMMA * x);
    }
  }
  return { basis, dbasis };
}

// engine._phi_table: phi(r) = V(r) - V(rc) - (1 - f) V'(rc) (r - rc), V = erf(r / sigma) / r
// (minus erf(r / (sqrt(2) * smearing)) / r for periodic Ewald real-space splitting) and phi'
function phiTable(rc, sigma, n, end, smearing = 0) {
  const sp = Math.sqrt(Math.PI);
  const sk = smearing > 0 ? smearing * Math.SQRT2 : 0;
  const V1 = (x, s) => (x > 0 ? erf(x / s) / x : 2 / (sp * s));
  const dV1 = (x, s) => (x > 0 ? ((2 * x * Math.exp(-((x / s) ** 2))) / (sp * s) - erf(x / s)) / (x * x) : 0);
  const V = (x) => (sk > 0 ? V1(x, sigma) - V1(x, sk) : V1(x, sigma));
  const dV = (x) => (sk > 0 ? dV1(x, sigma) - dV1(x, sk) : dV1(x, sigma));
  const vc = V(rc), dvc = dV(rc);
  const phi = new Float64Array(n + 1), dphi = new Float64Array(n + 1);
  for (let i = 0; i <= n; i++) {
    const r = i === n ? end : i * (end / n);
    const [f, df] = switchFn(r, 0.45 * rc, rc);
    phi[i] = V(r) - vc - (1 - f) * dvc * (r - rc);
    dphi[i] = dV(r) - (1 - f) * dvc + df * dvc * (r - rc);
  }
  return { phi, dphi, spacing: end / n };
}

// The long range with cutoff rcLr: its constants, and the electrostatics' pair function and the
// dispersion's switch (from 1 at dstart to 0 at dcut) as cubics. eta: the Ewald smearing.
function farField(device, W, rcLr, { dstart, dcut = rcLr, eta = 0, pbc = false }) {
  const sigma = W.num('electrostatic_energy_scale'), gsc = W.num('dispersion_energy_scale'), count = GPU_PHI_INTERVALS;
  const { phi, dphi, spacing } = phiTable(rcLr, sigma || 1, count, rcLr, eta), table = new Float32Array(8 * count);
  const cubic = (f0, f1, d0, d1) => [f0, spacing * d0, 3 * (f1 - f0) - spacing * (2 * d0 + d1), 2 * (f0 - f1) + spacing * (d0 + d1)];
  for (let i = 0; i < count; i++) {
    const [s0, ds0] = switchFn(i * spacing, dstart, dcut), [s1, ds1] = switchFn((i + 1) * spacing, dstart, dcut);
    if (sigma) table.set(cubic(phi[i], phi[i + 1], dphi[i], dphi[i + 1]), 8 * i);
    table.set(cubic(s0, s1, ds0, ds1), 8 * i + 4);
  }
  return {
    rcLr, eta, elec: sigma !== 0, table: upload(device, table),
    constants: { ke: KE, hartree: HARTREE, bohr: BOHR, rcLr, phs: spacing, intervals: count, dcut: gsc ? dcut : 0,
      fs: W.num('fine_structure') ** (-4 / 21), gsc, gamma: GAMMA_FIT, pbc },
  };
}

// the kernels that differ under PBC
const cellKernels = (gc, lc) => ({
  lrSg4: () => lrSg4WGSL(lc), ...Object.fromEntries([64, 128].flatMap((B) => [['lrSym' + B, () => lrSymWGSL(lc, B)], ['lrSum' + B, () => lrSumWGSL(lc, B)]])),
  rows: () => rowsWGSL(gc), rowsVerlet: () => pruneVerletWGSL(gc, true), pruneVerlet: () => pruneVerletWGSL(gc),
  pairs: () => pairsWGSL(gc), assemble: () => assembleWGSL(lc.pbc),
  mdA: () => mdWGSL('A', VERLET_SKIN, lc.pbc), mdB: () => mdWGSL('B', VERLET_SKIN, lc.pbc),
});

// Pipelines by name, compiled when first asked for (needPipes(names)) and then in pipes. specs: a
// name's WGSL; optional: names that may fail.
function pipelineSet(device, specs, { tag = '', optional = [] } = {}) {
  const pipes = {}, pending = new Map();
  const make = async (name) => {
    try { return (pipes[name] = await compile(device, specs[name](), name + tag)); } catch (error) {
      if (!optional.includes(name)) { pending.delete(name); throw error; }
    }
    return null;
  };
  const need = (name) => { if (!pending.has(name)) pending.set(name, make(name)); return pending.get(name); };
  return { pipes, needPipes: (names) => Promise.all([...new Set(names)].map(need)) };
}

// ---- the device -------------------------------------------------------------------------------
let devicePromise = null;

async function compile(device, code, label) {
  const module = device.createShaderModule({ code, label });
  try {
    return await device.createComputePipelineAsync({ layout: 'auto', compute: { module, entryPoint: 'main' }, label });
  } catch (err) {
    const info = await module.getCompilationInfo().catch(() => null);
    const errors = info?.messages?.filter((m) => m.type === 'error') ?? [];
    if (errors.length) throw Error(label + ': ' + errors.map((m) => `${m.lineNum}:${m.linePos} ${m.message}`).join('; '));
    throw err;
  }
}

const STORAGE = () => GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC | GPUBufferUsage.COPY_DST;

// weights and features in memory: half precision, or as they are
const asHalf = (a, f16) => (f16 ? new Float16Array(a) : a);

// data in a buffer with room for `count` of its numbers
function upload(device, data, usage = STORAGE(), count = data.length) {
  const f = ArrayBuffer.isView(data) && !(data instanceof Float64Array) ? data : Float32Array.from(data);
  const b = device.createBuffer({ size: Math.max(16, Math.ceil((count * f.BYTES_PER_ELEMENT) / 16) * 16), usage, mappedAtCreation: true });
  new Uint8Array(b.getMappedRange()).set(new Uint8Array(f.buffer, f.byteOffset, f.byteLength));
  b.unmap();
  return b;
}
// a uniform's contents: u32s, then float32s
const uniform = (ints, floats) => {
  const u = new Uint32Array(ints.length + floats.length);
  u.set(ints);
  new Float32Array(u.buffer, 4 * ints.length).set(floats);
  return u;
};
const zeros = (device, floats) => device.createBuffer({ size: Math.max(16, Math.ceil((4 * floats) / 16) * 16), usage: STORAGE() });

// The adapter, if it serves the kernels: subgroups of 32 laid out as consecutive invocations, ten
// storage buffers per stage, enough workgroup memory. Else null with the reason.
export function webgpuDevice() {
  devicePromise ??= (async () => {
    if (typeof navigator === 'undefined' || !navigator.gpu) throw Error('WebGPU is not available.');
    const adapter = await navigator.gpu.requestAdapter({ powerPreference: 'high-performance' });
    if (!adapter) throw Error('No WebGPU adapter.');
    if (!adapter.features.has('subgroups')) throw Error('The GPU has no WebGPU subgroups.');
    const lim = adapter.limits;
    if (lim.maxStorageBuffersPerShaderStage < 10) throw Error('Too few storage buffers per shader stage.');
    if (lim.maxComputeWorkgroupStorageSize < 24576) throw Error('Too little workgroup memory.');
    const wantF16 = adapter.features.has('shader-f16') && 'Float16Array' in globalThis;
    const device = await adapter.requestDevice({
      requiredFeatures: wantF16 ? ['subgroups', 'shader-f16'] : ['subgroups'],
      requiredLimits: {
        maxStorageBuffersPerShaderStage: 10,
        maxComputeWorkgroupStorageSize: lim.maxComputeWorkgroupStorageSize,
        maxStorageBufferBindingSize: lim.maxStorageBufferBindingSize,
        maxBufferSize: lim.maxBufferSize,
      },
    });
    device.so3lrF16 = device.features.has('shader-f16');
    // workgroups of 128 threads (Tauri S and M) and of 256 (L), eight of each: [8 128] then [8 256]
    const sizes = [128, 256];
    const pipes = await Promise.all(sizes.map((size) => compile(device, subgroupCheckWGSL(size), 'subgroup check ' + size)));
    const out = zeros(device, 384 * 8);
    const read = device.createBuffer({ size: 4 * 384 * 8, usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST });
    const enc = device.createCommandEncoder();
    const pass = enc.beginComputePass();
    pipes.forEach((pipe, k) => {
      pass.setPipeline(pipe);
      pass.setBindGroup(0, device.createBindGroup({ layout: pipe.getBindGroupLayout(0),
        entries: [{ binding: 0, resource: { buffer: out, offset: 4 * 8 * sizes[0] * k, size: 4 * 8 * sizes[k] } }] }));
      pass.dispatchWorkgroups(8);
    });
    pass.end();
    enc.copyBufferToBuffer(out, 0, read, 0, 4 * 384 * 8);
    device.queue.submit([enc.finish()]);
    await read.mapAsync(GPUMapMode.READ);
    const flags = new Uint32Array(read.getMappedRange());
    const bad = (from, to) => flags.subarray(from, to).some((v) => v);
    // 256 threads: Tauri L only (buildModel refuses it)
    device.so3lrWide = !bad(8 * sizes[0], 8 * (sizes[0] + sizes[1]));
    const narrowBad = bad(0, 8 * sizes[0]);
    read.unmap();
    read.destroy();
    out.destroy();
    if (narrowBad) throw Error('The GPU lays out subgroups other than the kernels assume.');
    // work the GPU refuses (a buffer it has no memory for) is left out, and what is read back is wrong
    device.addEventListener('uncapturederror', ({ error }) => { device.so3lrFault ??= error.message || 'out of memory'; });
    device.lost.then((info) => {
      console.warn('SO3LR: the WebGPU device was lost (' + info.message + ').');
      devicePromise = null;
      models.clear();
    });
    return device;
  })();
  devicePromise.catch(() => {});
  return devicePromise;
}

// ---- the model --------------------------------------------------------------------------------
const models = new Map();
// tables: 'gpu' (double-float on the GPU, checked against float64 here at a few nodes; float64 here
// if they differ) or 'f64' (float64 here). mdRows: the rows' width an MD run starts with (0: from the
// most neighbours seen; else a check of the widening when they outgrow it). pairTables: layer 0 by
// element pairs (up to 16 elements, 15 with Tauri L in float32, 64 MB of tables; false: by the
// other layers' kernels, a check). f16: weights and features in memory as f16, and the pairs'
// filters computed in it, when shader-f16 is available (false: pure f32).
export const options = { tables: 'gpu', mdRows: 0, pairTables: true, f16: true };

export function loadWebGPUModel(key) {
  const ck = key + (options.f16 ? ':16' : ':32');
  if (!models.has(ck)) {
    const loading = buildModel(key);
    models.set(ck, loading);
    loading.catch(() => models.delete(ck));
  }
  return models.get(ck);
}

async function buildModel(key) {
  const started = performance.now();
  const [device, bytes] = await Promise.all([
    webgpuDevice(),
    fetchWeights(new URL('./browser-engine/so3lr-tauri-' + key + '.bin.gz', import.meta.url)),
  ]);
  const W = parseWeights(bytes);
  const L = W.num('num_layers'), F = W.num('num_features'), NH = W.num('num_heads');
  const degrees = W.statics.degrees.split(',').map(Number);
  const G = F / NH;
  const md = [], yc = [];
  {
    let start = 0;
    const st = [], base = [];
    degrees.forEach((dg, e) => {
      for (let c = 0; c < 2 * dg + 1; c++) md.push(e);
      st.push(start);
      base.push(dg * dg - 1);
      start += 2 * dg + 1;
    });
    md.forEach((e, m) => yc.push(m - st[e] + base[e]));
  }
  const M = md.length;
  const SH = W.shape('layers_1/attention_block/spherical_filter1_layer_1/kernel')[1];
  const NB = W.num('num_radial_basis_fn');
  const HR = W.shape('layers_0/attention_block/radial_filter1_layer_1/kernel')[1];
  if (G !== 32 || F !== NH * G || F > 256 || F !== 4 * SH || degrees.length !== NH || M > F / 4 || M % 4 ||
      Math.max(...degrees) > 4 || L < 2)
    throw Error('The WebGPU kernels take the SO3LR Tauri widths only (128 or 256 features, heads of 32).');
  if (F === 256 && !device.so3lrWide) throw Error('The GPU lays out subgroups of 256 threads other than the kernels assume.');
  const useF16 = Boolean(options.f16 && device.so3lrF16);
  const rc = W.num('cutoff'), rcLr = W.num('long_range_cutoff');
  const rMax = 1.05 * rc;
  const tableIntervals = useF16 ? 512 : 1024;   // of the radial filters, about 0.01 Å each
  const spacing = Math.fround(rMax / tableIntervals);
  const nodes = tableIntervals + 1;
  const hid = ['observables_0/energy_dense_regression',
    'observables_0/electrostatic_energy/partial_charges/charge_dense_regression_vec',
    'observables_2/hirshfeld_ratios_dense_regression', 'observables_3/c6_ratios_dense_regression'];
  const fin = ['observables_0/energy_dense_final',
    'observables_0/electrostatic_energy/partial_charges/charge_dense_final_vec',
    'observables_2/hirshfeld_ratios_dense_final', 'observables_3/c6_ratios_dense_final'];
  const hs = hid.map((h) => W.shape(h + '/kernel')[1]);
  const cdeg = degrees.map((dg) => (2 * dg + 1) ** -0.5);
  const d = {
    F, NH, G, M, SH, nodes, spacing, spacing64: rMax / tableIntervals, rc, md, yc, NB, HR, cdeg,
    HE: hs[0], HQ: hs[1], HA: hs[2], HC: hs[3], HP: hs[0] + hs[1] + hs[2] + hs[3],
  };
  const x = { ...d, f16: useF16 };
  // A matrix as f16, each output's rounding errors made to cancel by a few of its weights, those nearest
  // to a tie first, rounded the other way: inputs share signs, so that errors left to chance add up to a
  // shift of every atom. An output's weights stand `apart` from one another.
  const evened = (A, outs, apart = outs) => {
    if (!useF16) return A;
    const half = new Float16Array(A), bits = new Uint16Array(half.buffer), h = new Float64Array(half), ins = A.length / outs;
    for (let o = 0; o < outs; o++) {
      const first = apart === outs ? o : o * ins, end = first + ins * apart;
      let left = 0, sum = 0;
      for (let k = first; k < end; k += apart) { const d = A[k] - h[k]; left += d; sum += Math.abs(d); }
      const way = Math.sign(left), least = sum / ins;
      for (let near = 0.4; near > -0.05 && left * way > least; near -= 0.1) for (let k = first; k < end && left * way > least; k += apart) {
        const step = 2 ** (Math.max((bits[k] >>> 10) & 31, 1) - 25);
        if ((A[k] - h[k]) * way > near * step && left * way > step / 2) { h[k] += way * step; left -= way * step; }
      }
    }
    return h;
  };
  // numbers in two parts to add up, for the f16 buffers
  const inParts = (to, at, a) => a.forEach((v, k) => { to[at + k] = useF16 ? Math.f16round(v) : v; to[at + a.length + k] = v - to[at + k]; });
  // The spherical filters' hidden units that depend on their inputs. Training has left the others' weights
  // at nothing (products of 2e-5 at most, the least of these 2e-3 and most 10 to 200): their constants go
  // with the bias to the radial filter's last bias. So does all of layer 0's, where the inputs are zero.
  const spherical = Array.from({ length: L }, (_, li) => [1, 2].map((c) => {
    const s = 'layers_' + li + '/attention_block/spherical_filter' + c;
    const [wa, ba, wb, bias] = ['_layer_1/kernel', '_layer_1/bias', '_layer_2/kernel', '_layer_2/bias'].map((k) => W.get(s + k)), live = [];
    for (let u = 0; u < SH; u++) {
      const out = wb.subarray(u * F, (u + 1) * F), most = (a) => a.reduce((m, v) => Math.max(m, Math.abs(v)), 0);
      if (li && most(wa.filter((_, k) => k % SH === u)) * most(out) > 1e-4) live.push(u);
      else out.forEach((v, f) => { bias[f] += silu(ba[u]) * v; out[f] = 0; });
    }
    return { wa: evened(wa, SH), ba, wb: evened(wb, F), bias, live };
  }));
  const attnSizes = (li) => ({ ...x, live: spherical[li].map((f) => f.live.length || 1) });
  const sa = W.shape('nlh/a');
  const zm = sa[0], nk = sa[2], ps = Math.ceil((1 + 2 * nk) / 4) * 4;
  const gc = { rc, skin: VERLET_SKIN, invNc: Math.fround(1 / W.num('avg_num_neighbors')), w0: W.num('pair_floor_width'), ke: KE, nk, zm, ps, d: x };
  // the dispersion's own cutoff: shorter in the f16 path
  const dstart = rcLr - W.num('dispersion_damping'), near = useF16 && rcLr > 20;
  const free = farField(device, W, rcLr, near ? { dstart: Math.min(dstart, 17), dcut: 20 } : { dstart });
  const lc = free.constants;
  const { pipes, needPipes } = pipelineSet(device, {
    // the pairs' kernels, by pairs in a workgroup, threads that share a sum, and layer
    ...Object.fromEntries([[4, 4], [4, 1], [8, 1]].flatMap(([Q, T]) => spherical.flatMap((_, li) => [
      ['pairFwd' + Q + 'x' + T + '_' + li, () => pairFwdWGSL(attnSizes(li), Q, T)], ['pairBwd' + Q + 'x' + T + '_' + li, () => pairBwdWGSL(attnSizes(li), Q, T, li === L - 1)],
    ]))),
    rowBwd: () => rowBwdWGSL(x), pairForce: () => pairForceWGSL(x), pairForce0: () => pairForceWGSL(x, true),
    pairTables: () => pairTablesWGSL(d), pairStarts: () => pairStartsWGSL(),
    // the dense layers' kernels, by threads that share a sum and atoms in a tile
    ...Object.fromEntries([[8, 1], [4, 1], [4, 2], [2, 2], [2, 4]].flatMap(([S, A]) => Object.entries({
      postFwd: () => postFwdWGSL(x, S, A), postFwdTables: () => postFwdWGSL(x, S, A, { tables: true }), postFwdEnd: () => postFwdWGSL(x, S, A, { last: true }), postBwd: () => postBwdWGSL(x, S, A),
      postBwdEnd: () => postBwdWGSL(x, S, A, true), postBwdLr: () => postBwdWGSL(x, S, A, true, true),
    }).map(([k, make]) => [k + S + 'x' + A, make]))),
    lrPrep: () => lrPrepWGSL(lc), lrFinish: () => lrFinishWGSL(lc),
    rowsCell: () => rowsCellWGSL(gc), rowsCellVerlet: () => rowsCellWGSL(gc, true),
    cellBound: () => cellBoundWGSL(), cellBoundVerlet: () => cellBoundWGSL(true),
    cellCount: () => cellCountWGSL(), cellScan: () => cellScanWGSL(), cellScatter: () => cellScatterWGSL(),
    lbfgsCheck: () => lbfgsWGSL('check', VERLET_SKIN), lbfgsStep: () => lbfgsWGSL('step', VERLET_SKIN),
    stageFrameMd: () => stageFrameWGSL(true), stageFrameOpt: () => stageFrameWGSL(false),
    ewaldStruct: () => ewaldStructWGSL(KE), ewaldForce: () => ewaldForceWGSL(KE),
    ...cellKernels(gc, lc),
  }, { optional: ['pairTables', 'pairForce0'] });   // else the other layers' kernels
  // Compile only the two radial-table shaders synchronously; start universal core shaders
  // in the background right after so tablesGPU() never contends with unused size regimes.
  const tablesReady = Promise.all([
    compile(device, tablesWGSL(d), 'tables').then((p) => { pipes.tables = p; }),
    compile(device, packPolyWGSL(x), 'packPoly').then((p) => { pipes.packPoly = p; }),
  ]);
  tablesReady.then(() => {
    const core = ['pairStarts', 'rowBwd'];
    core.push(...(options.pairTables ? ['pairTables', 'pairForce0'] : ['pairForce']));
    needPipes(core).catch(() => {});
  }, () => {});

  const uploadHalf = (a) => upload(device, asHalf(a, useF16));
  const lay = (li) => 'layers_' + li + '/';
  const po = postOffsets(d);
  const FE = F + NH;
  const transpose = (A, rows, cols) => {
    const T = new Float64Array(rows * cols);
    for (let r = 0; r < rows; r++) for (let c = 0; c < cols; c++) T[c * rows + r] = A[r * cols + c];
    return T;
  };
  const layers = [];
  for (let li = 0; li < L; li++) {
    const o = attnOffsets(attnSizes(li)), aw = new Float32Array(o.total - o.wa), biases = new Float64Array(o.S);
    spherical[li].forEach(({ wa, ba, wb, live }, c) => live.forEach((u, k) => {
      const s = c * o.second + k;
      biases[s] = ba[u];
      for (let e = 0; e < NH; e++) aw[e * o.S + s] = wa[e * SH + u];
      for (let f = 0; f < F; f++) aw[o.wb - o.wa + s * F + f] = aw[o.wbt - o.wa + f * o.S + s] = wb[u * F + f];
    }));
    inParts(aw, o.ba - o.wa, biases);
    const attn = zeros(device, o.total);
    device.queue.writeBuffer(attn, o.wa * (useF16 ? 2 : 4), asHalf(aw, useF16));
    const pf = new Float32Array(po.total + 5 * F * G), pt = new Float32Array(po.total + 5 * F * G);
    const getOr0 = (n, size) => (W.has(n) ? W.get(n) : new Float64Array(size));
    const w1 = evened(W.get(lay(li) + 'res_mlp_1_layer_1/kernel'), F), w2 = evened(W.get(lay(li) + 'res_mlp_1_layer_2/kernel'), F);
    const we = evened(W.get(lay(li) + 'exchange_block/mlp_layer_2/kernel'), FE);
    for (const [arr, tr] of [[pf, false], [pt, true]]) {
      arr.set(tr ? transpose(w1, F, F) : w1, po.w1);
      inParts(arr, po.b1, getOr0(lay(li) + 'res_mlp_1_layer_1/bias', F));
      arr.set(tr ? transpose(w2, F, F) : w2, po.w2);
      inParts(arr, po.b2, getOr0(lay(li) + 'res_mlp_1_layer_2/bias', F));
      const weM = tr ? transpose(we, FE, FE) : we;
      arr.set(weM, po.we);
      inParts(arr, po.be, getOr0(lay(li) + 'exchange_block/mlp_layer_2/bias', FE));
      for (let e = 0; e < NH; e++) for (let k = 0; k < FE; k++) arr[po.wet + e * FE + k] = weM[k * FE + F + e];
    }
    // the next layer's projections: [5 NH G(in) G(out)] forward, transposed backward
    const projections = (li) => ['Wq1', 'Wk1', 'Wv1', 'Wq2', 'Wk2'].map((n) => W.get(lay(li) + 'attention_block/' + n));
    if (li + 1 < L) projections(li + 1).map((Wc) => evened(Wc, F, 1)).forEach((Wc, c) => {
      for (let h = 0; h < NH; h++)
        for (let i = 0; i < G; i++)
          for (let j = 0; j < G; j++) {
            pt[po.total + ((c * NH + h) * G + i) * G + j] = Wc[(h * G + i) * G + j];
            pf[po.total + ((c * NH + h) * G + j) * G + i] = Wc[(h * G + i) * G + j];
          }
    });
    layers.push({ attn, post: uploadHalf(pf), postT: uploadHalf(pt), Wproj: projections(li) });
  }

  // the radial filters' tables, on the GPU from the float64 basis (or here in float64): layer 0's
  // nodes [NODES 4 F] for its pair tables, and every layer's parabolas before its weights
  const tab0 = zeros(device, nodes * 4 * F);
  const { basis, dbasis } = bernstein(rMax, tableIntervals, NB);
  const filterCache = new Map();
  const filter = (li, c) => {
    const fk = (li << 1) | c;
    if (filterCache.has(fk)) return filterCache.get(fk);
    const p = lay(li) + 'attention_block/radial_filter' + (c + 1);
    const c2 = W.get(p + '_layer_2/bias');
    c2.forEach((v, f) => { c2[f] = Math.fround(v + spherical[li][c].bias[f]); });
    const entry = { w1: W.get(p + '_layer_1/kernel'), c1: W.get(p + '_layer_1/bias'), w2: W.get(p + '_layer_2/kernel'), c2 };
    filterCache.set(fk, entry);
    return entry;
  };
  // node s of filter c of layer li in float64: values and d/dr, [F] each
  const nodeF64 = ({ w1, c1, w2, c2 }, s) => {
    const h = new Float64Array(HR), dh = new Float64Array(HR), v = new Float64Array(F), dv = new Float64Array(F);
    for (let o = 0; o < HR; o++) h[o] = c1[o];
    for (let k = 0; k < NB; k++) {
      const b = basis[s * NB + k], db = dbasis[s * NB + k];
      for (let o = 0; o < HR; o++) { h[o] += b * w1[k * HR + o]; dh[o] += db * w1[k * HR + o]; }
    }
    for (let o = 0; o < HR; o++) {
      const sg = 1 / (1 + Math.exp(-h[o]));
      dh[o] *= sg * (1 + h[o] * (1 - sg));
      h[o] *= sg;
    }
    for (let f = 0; f < F; f++) v[f] = c2[f];
    for (let o = 0; o < HR; o++)
      for (let f = 0; f < F; f++) { v[f] += h[o] * w2[o * F + f]; dv[f] += dh[o] * w2[o * F + f]; }
    return [v, dv];
  };
  const tablesF64 = () => {
    const t0 = performance.now();
    const h = rMax / tableIntervals;
    for (let li = 0; li < L; li++) {
      const tab = new Float32Array(nodes * 4 * F), quad = new Float32Array(tableIntervals * 6 * F);
      for (let c = 0; c < 2; c++) {
        const fw = filter(li, c);
        let prev = null;
        for (let s = 0; s < nodes; s++) {
          const next = nodeF64(fw, s);
          tab.set(next[0], (s * 4 + 2 * c) * F);
          tab.set(next[1], (s * 4 + 2 * c + 1) * F);
          if (prev) for (let f = 0; f < F; f++) {
            const c2 = 0.5 * h * (next[1][f] - prev[1][f]), o = ((s - 1) * 6 + 3 * c) * F + f;
            quad[o] = prev[0][f];
            quad[o + F] = next[0][f] - prev[0][f] - c2;
            quad[o + 2 * F] = 256 * c2;
          }
          prev = next;
        }
      }
      if (li === 0) device.queue.writeBuffer(tab0, 0, tab);
      device.queue.writeBuffer(layers[li].attn, 0, asHalf(quad, useF16));
    }
    console.log('SO3LR WebGPU: float64 tables in ' + (performance.now() - t0).toFixed(0) + ' ms');
  };
  const tablesGPU = async () => {
    await tablesReady;
    const B = new Float32Array(4 * nodes * NB);          // (hi, lo) pairs: basis, then d/dr
    [basis, dbasis].forEach((a, h) => a.forEach((v, i) => {
      const hi = Math.fround(v);
      B[2 * (h * nodes * NB + i)] = hi;
      B[2 * (h * nodes * NB + i) + 1] = Math.fround(v - hi);
    }));
    const bBuf = upload(device, B);
    const enc = device.createCommandEncoder();
    const hTabs = layers.map((_, li) => (li === 0 ? tab0 : zeros(device, nodes * 4 * F)));
    const ddBuf = zeros(device, nodes * 4 * F * 2);
    const u0z = upload(device, new Uint32Array([0, 0, 0, 0]), GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST);
    const temp = [bBuf, ddBuf, u0z, ...hTabs.slice(1)];
    const pass = enc.beginComputePass();
    for (let li = 0; li < L; li++) {
      for (let c = 0; c < 2; c++) {
        const { w1, c1, w2, c2 } = filter(li, c);
        const rw = new Float32Array(NB * HR + HR + HR * F + F);
        rw.set(w1, 0);
        rw.set(c1, NB * HR);
        rw.set(w2, NB * HR + HR);
        rw.set(c2, NB * HR + HR + HR * F);
        const rwBuf = upload(device, rw);
        const u = upload(device, new Uint32Array([c, 0, 0, 0]), GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST);
        temp.push(rwBuf, u);
        pass.setPipeline(pipes.tables);
        pass.setBindGroup(0, device.createBindGroup({
          layout: pipes.tables.getBindGroupLayout(0),
          entries: [u, bBuf, rwBuf, hTabs[li], ddBuf].map((b, k) => ({ binding: k, resource: { buffer: b } })),
        }));
        pass.dispatchWorkgroups(nodes);
      }
      pass.setPipeline(pipes.packPoly);
      pass.setBindGroup(0, device.createBindGroup({
        layout: pipes.packPoly.getBindGroupLayout(0),
        entries: [u0z, ddBuf, layers[li].attn].map((b, k) => ({ binding: k, resource: { buffer: b } })),
      }));
      pass.dispatchWorkgroups(nodes - 1);
    }
    pass.end();
    // a few nodes back, against float64: the double-float arithmetic needs each rounding kept as
    // written, which a shader compiler may not do (then the tables are worse than float32 ones)
    const sample = Array.from({ length: 16 }, (_, k) => Math.round((k * (nodes - 1)) / 15));
    const row = 4 * F;
    const read = device.createBuffer({ size: 4 * row * sample.length * L, usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST });
    for (let li = 0; li < L; li++)
      sample.forEach((s, k) => enc.copyBufferToBuffer(hTabs[li], 4 * row * s, read, 4 * row * (li * sample.length + k), 4 * row));
    device.queue.submit([enc.finish()]);
    await read.mapAsync(GPUMapMode.READ);
    const got = new Float32Array(read.getMappedRange().slice(0));
    read.destroy();
    temp.forEach((b) => b.destroy());
    let beyond = 0, total = 0, worst = 0;
    for (let li = 0; li < L; li++)
      for (let c = 0; c < 2; c++) {
        const fw = filter(li, c);
        sample.forEach((s, k) => {
          nodeF64(fw, s).forEach((want, w) => {
            for (let f = 0; f < F; f++) {
              const g = got[(li * sample.length + k) * row + (2 * c + w) * F + f], v = Math.fround(want[f]);
              const ulps = Math.abs(g - v) / Math.max(Math.abs(v) * 2 ** -23, 1e-30);
              total++;
              if (ulps > 1.01) beyond++;
              worst = Math.max(worst, ulps);
            }
          });
        });
      }
    return beyond <= 0.002 * total && worst <= 8;
  };
  if (options.tables === 'f64' || !(await tablesGPU())) {
    if (options.tables !== 'f64') console.warn('SO3LR WebGPU: the GPU tables differ from float64; making them here.');
    tablesF64();
  }

  // the heads: their hidden layers side by side, the final kernels after them
  const HP = d.HP;
  const hw = new Float32Array(F * HP + 4 * HP), ht = new Float32Array(HP * F + 2 * HP), hb1 = new Float64Array(HP), hw2 = new Float64Array(HP);
  const hbias = [0, 0, 0, 0];
  {
    let off = 0;
    hid.forEach((h, k) => {
      const K1 = evened(W.get(h + '/kernel'), hs[k]), b1 = W.get(h + '/bias'), w2 = W.get(fin[k] + '/kernel');
      for (let r = 0; r < F; r++)
        for (let c = 0; c < hs[k]; c++) {
          hw[r * HP + off + c] = K1[r * hs[k] + c];
          ht[(off + c) * F + r] = K1[r * hs[k] + c];
        }
      for (let c = 0; c < hs[k]; c++) {
        hb1[off + c] = b1[c];
        hw2[off + c] = w2[c];
      }
      if (W.has(fin[k] + '/bias')) hbias[k] = W.get(fin[k] + '/bias')[0];
      off += hs[k];
    });
    inParts(hw, F * HP, hb1);
    inParts(hw, (F + 2) * HP, hw2);
    inParts(ht, HP * F, hw2);
  }

  const pt = new Float32Array(zm * zm * ps);
  {
    const ra = W.get('nlh/a'), rb = W.get('nlh/b'), rmin = W.get('nlh/rmin'), w0 = W.num('pair_floor_width');
    for (let p = 0; p < zm * zm; p++) {
      pt[p * ps] = rmin[p] + w0;
      for (let q = 0; q < nk; q++) { pt[p * ps + 1 + q] = ra[p * nk + q]; pt[p * ps + 1 + nk + q] = rb[p * nk + q]; }
    }
  }
  return {
    pairTable: upload(device, pt),
    key, device, pipes, needPipes, d, W, L, F, NH, G, M, rc, layers, tab0, useF16, gc, free: { ...free, pipes, needPipes },
    pbcCache: new Map(),
    heads: { hw: uploadHalf(hw), ht: uploadHalf(ht), bias: hbias },
    lambdas: { resid: W.get('resid_lambdas'), x0: W.get('x0_lambdas') },
    alphas: W.get('dispersion/alphas'), c6: W.get('dispersion/c6'),
    perElement: {
      scale: W.get('observables_0/atomic_scales'), offset: W.get('observables_0/energy_offset'),
      eq: W.get('observables_0/electrostatic_energy/partial_charges/Embed_0/embedding'),
      ea: W.get('observables_2/Embed_0/embedding'), ec: W.get('observables_3/Embed_0/embedding'),
    },
    timing: { loadMs: performance.now() - started },
  };
}

// ---- a system: atoms of given elements, charge and unpaired electrons --------------------------
function embedTable(model, zu, counts, charge, unpaired) {
  const { W, F } = model;
  const NT = zu.length;
  const E0 = W.get('feature_embeddings_0/Embed_0/embedding');
  const cs = [];
  for (let c = 0; c < 2; c++) {
    const p = 'feature_embeddings_' + (c + 1) + '/ChargeSpinEmbedSparse_0/';
    const psi = c === 0 ? charge : unpaired;
    const qv = W.get(p + 'Embed_0/embedding'), k = W.get(p + 'Embed_1/embedding'), v = W.get(p + 'Embed_2/embedding');
    const r0 = W.get(p + 'Residual_0/layers_0/kernel'), r1 = W.get(p + 'Residual_0/layers_1/kernel');
    const bucket = psi < 0 ? 1 : 0;
    const y = zu.map((z) => {
      let s = 0;
      for (let f = 0; f < F; f++) s += qv[z * F + f] * k[bucket * F + f];
      return softplus(s / Math.sqrt(F));
    });
    const S = y.reduce((acc, yt, t) => acc + counts[t] * yt, 0);
    const out = new Float64Array(NT * F);
    for (let t = 0; t < NT; t++) {
      const a = (psi * y[t]) / S;
      const x = new Float64Array(F), sx = new Float64Array(F), h = new Float64Array(F);
      for (let f = 0; f < F; f++) { x[f] = a * v[bucket * F + f]; sx[f] = silu(x[f]); }
      for (let o = 0; o < F; o++) { let s = 0; for (let f = 0; f < F; f++) s += sx[f] * r0[f * F + o]; h[o] = silu(s); }
      for (let o = 0; o < F; o++) { let s = 0; for (let f = 0; f < F; f++) s += h[f] * r1[f * F + o]; out[t * F + o] = x[o] + s; }
    }
    cs.push(out);
  }
  const x0 = new Float64Array(NT * F);
  for (let t = 0; t < NT; t++)
    for (let f = 0; f < F; f++) x0[t * F + f] = (E0[zu[t] * F + f] + cs[0][t * F + f] + cs[1][t * F + f]) / Math.sqrt(3);
  return x0;
}

// layer 0's projections per element (its input is x0 per element; ev is zero)
function layer0Projections(model, x0, NT) {
  const { F, NH, G, lambdas, layers } = model;
  const xe = x0.map((v) => lambdas.resid[0] * v + lambdas.x0[0] * v);
  const out = layers[0].Wproj.map((Wc, c) => {
    const o = new Float64Array(NT * F);
    for (let t = 0; t < NT; t++)
      for (let h = 0; h < NH; h++) {
        for (let i = 0; i < G; i++) {
          let s = 0;
          for (let j = 0; j < G; j++) s += Wc[(h * G + i) * G + j] * xe[t * F + h * G + j];
          o[t * F + h * G + i] = s;
        }
        if (c !== 2) {
          let ms = 0;
          for (let i = 0; i < G; i++) ms += o[t * F + h * G + i] ** 2;
          const r = 1 / Math.sqrt(ms / G + 1e-6);
          for (let i = 0; i < G; i++) o[t * F + h * G + i] *= r;
        }
      }
    return o;
  });
  return { xe, out };
}

function parsePeriodicCell(cell, minHalfRequired) {
  if (!cell) return null;
  if (!Array.isArray(cell) || cell.length !== 3 || !cell.every((r) => Array.isArray(r) && r.length === 3 && r.every(Number.isFinite)))
    throw Error('Supply three finite lattice vectors in ångströms.');
  const [a, b, c] = cell.map((r) => r.map(Number));
  const cr = (u, v) => [u[1] * v[2] - u[2] * v[1], u[2] * v[0] - u[0] * v[2], u[0] * v[1] - u[1] * v[0]];
  const dt = (u, v) => u[0] * v[0] + u[1] * v[1] + u[2] * v[2];
  const bc = cr(b, c), ca = cr(c, a), ab = cr(a, b);
  const vol = dt(a, bc);
  if (!Number.isFinite(vol) || vol <= 1e-6) throw Error('The periodic cell must be three-dimensional and right-handed.');
  const invA = bc.map((v) => v / vol), invB = ca.map((v) => v / vol), invC = ab.map((v) => v / vol);
  const minHalfSpan = 0.5 / Math.max(Math.hypot(...invA), Math.hypot(...invB), Math.hypot(...invC));
  if (!(minHalfSpan > minHalfRequired)) {
    throw Error('The periodic cell is narrower than twice the ' + minHalfRequired.toFixed(1) + ' Å cutoff.');
  }
  const split = (vec) => {
    const hi = vec.map(Math.fround);
    return [hi, vec.map((v, k) => v - hi[k])];
  };
  const [aHi, aLo] = split(a), [bHi, bLo] = split(b), [cHi, cLo] = split(c);
  const mic = (dx, dy, dz) => {
    const fa = Math.round(dx * invA[0] + dy * invA[1] + dz * invA[2]);
    const fb = Math.round(dx * invB[0] + dy * invB[1] + dz * invB[2]);
    const fc = Math.round(dx * invC[0] + dy * invC[1] + dz * invC[2]);
    return [
      dx - fa * a[0] - fb * b[0] - fc * c[0],
      dy - fa * a[1] - fb * b[1] - fc * c[1],
      dz - fa * a[2] - fb * b[2] - fc * c[2],
    ];
  };
  const fracWrap = (px, py, pz) => {
    let fa = px * invA[0] + py * invA[1] + pz * invA[2];
    let fb = px * invB[0] + py * invB[1] + pz * invB[2];
    let fc = px * invC[0] + py * invC[1] + pz * invC[2];
    fa -= Math.floor(fa); fb -= Math.floor(fb); fc -= Math.floor(fc);
    return [
      fa * a[0] + fb * b[0] + fc * c[0],
      fa * a[1] + fb * b[1] + fc * c[1],
      fa * a[2] + fb * b[2] + fc * c[2],
    ];
  };
  const kind = [...a, ...b, ...c].every((v, k) => k % 4 === 0 || v === 0) ? 'box' : 'cell';
  return { a, b, c, kind, vol, maxEdge: Math.max(Math.hypot(...a), Math.hypot(...b), Math.hypot(...c)),
    aHi, aLo, bHi, bLo, cHi, cLo, invA, invB, invC, minHalfSpan, mic, fracWrap,
    scaleCell: (s) => [a.map((v) => v * s), b.map((v) => v * s), c.map((v) => v * s)],
    key: [...a, ...b, ...c].map((v) => v.toFixed(6)).join(',') };
}

function packPbcState(pbc, { barostat = null, scaleMin = 0.90, scaleMax = 1.25 } = {}) {
  const f = new Float32Array(84);
  f.set(pbc.aHi, 0);  f.set(pbc.aLo, 4);
  f.set(pbc.bHi, 8);  f.set(pbc.bLo, 12);
  f.set(pbc.cHi, 16); f.set(pbc.cLo, 20);
  f.set(pbc.invA, 24); f.set(pbc.invB, 28); f.set(pbc.invC, 32);
  f.set([1.0, 0.0, pbc.vol, 1.0], 36);
  f.set(pbc.aHi, 40); f.set(pbc.aLo, 44);
  f.set(pbc.bHi, 48); f.set(pbc.bLo, 52);
  f.set(pbc.cHi, 56); f.set(pbc.cLo, 60);
  f.set(pbc.invA, 64); f.set(pbc.invB, 68); f.set(pbc.invC, 72);
  const BAR_TO_EV_A3 = 6.241509074e-7;
  const KB_EV_K = 8.617333262e-5;
  const p0 = (barostat?.pressure_bar ?? 1) * BAR_TO_EV_A3;
  const kT = KB_EV_K * (barostat?.temperature_K ?? 300);
  const beta = (barostat?.compressibility_per_bar ?? 4.5e-5) / BAR_TO_EV_A3;
  const dtFs = barostat?.timestep_fs ?? 1;
  const tauFs = Math.max(50, barostat?.tau_p_fs ?? 1000);
  f.set([pbc.vol, p0, kT, (beta * dtFs) / tauFs], 76);
  f.set([scaleMin, scaleMax, 2.2 * pbc.maxEdge, barostat ? 1.0 : 0.0], 80);
  return f;
}

function buildEwaldKvecs(pbc, eta, spacing, minCellScale = 1) {
  const twoPi = 2 * Math.PI;
  const recA = pbc.invA.map((v) => v * twoPi);
  const recB = pbc.invB.map((v) => v * twoPi);
  const recC = pbc.invC.map((v) => v * twoPi);
  const na = Math.max(1, Math.ceil(Math.hypot(...pbc.a) / spacing));
  const nb = Math.max(1, Math.ceil(Math.hypot(...pbc.b) / spacing));
  const nc = Math.max(1, Math.ceil(Math.hypot(...pbc.c) / spacing));
  const loA = -Math.floor(na / 2), hiA = Math.floor((na - 1) / 2);
  const loB = -Math.floor(nb / 2), hiB = Math.floor((nb - 1) / 2);
  const loC = -Math.floor(nc / 2), hiC = Math.floor((nc - 1) / 2);
  const etaMin2 = (eta * Math.min(1, minCellScale)) ** 2;
  const out = [];
  for (let ma = loA; ma <= hiA; ma++) {
    for (let mb = loB; mb <= hiB; mb++) {
      for (let mc = loC; mc <= hiC; mc++) {
        if (ma === 0 && mb === 0 && mc === 0) continue;
        const hasNeg = -ma >= loA && -ma <= hiA && -mb >= loB && -mb <= hiB && -mc >= loC && -mc <= hiC;
        if (hasNeg && !(ma > 0 || (ma === 0 && mb > 0) || (ma === 0 && mb === 0 && mc > 0))) continue;
        const kx = ma * recA[0] + mb * recB[0] + mc * recC[0];
        const ky = ma * recA[1] + mb * recB[1] + mc * recC[1];
        const kz = ma * recA[2] + mb * recB[2] + mc * recC[2];
        const k2 = kx * kx + ky * ky + kz * kz;
        if (0.5 * etaMin2 * k2 > 13.5) continue;
        out.push(kx, ky, kz, hasNeg ? 2.0 : 1.0);
      }
    }
  }
  return new Float32Array(out);
}

// what the kernels need of a periodic system: the long range cut at half the cell's narrowest span
// (as small as a barostat may make it), smeared for the Ewald sum
function periodicField(model, pbc, minCellScale) {
  const { device, W, free, gc, pbcCache } = model;
  const cap = pbc.minHalfSpan * minCellScale * 0.985;
  const rcLr = Math.min(free.rcLr, minCellScale < 1 ? Math.floor(cap * 20) / 20 : cap);
  const cacheKey = rcLr.toFixed(6) + pbc.kind;
  if (!pbcCache.has(cacheKey)) {
    const dstart = Math.max(0.45 * rcLr, rcLr - W.num('dispersion_damping') * (rcLr / free.rcLr));
    const field = farField(device, W, rcLr, { dstart, eta: free.elec ? rcLr / 3.85 : 0, pbc: pbc.kind });
    pbcCache.set(cacheKey, { ...field, ...pipelineSet(device, cellKernels({ ...gc, pbc: pbc.kind }, field.constants), { tag: ' (pbc)' }) });
  }
  return pbcCache.get(cacheKey);
}

// evaluate(positions [3n] Å) -> {energy (eV), forces [3n] (eV/Å)}; evaluate.free() releases the
// GPU buffers. Throws when WebGPU cannot serve the model.
export async function createWebGPUEvaluator(key, species, charge = 0, unpaired = 0, evalOptions = {}) {
  const model = await loadWebGPUModel(key);
  if (model.device.so3lrFault) {   // of a system before this one: its last errors are in once its work is done
    await model.device.queue.onSubmittedWorkDone();
    model.device.so3lrFault = null;
  }
  const minCellScale = evalOptions?.barostat
    ? Math.max(0.86, Math.min(0.95, evalOptions.minCellScale ?? 0.92))
    : 1;
  const pbc = parsePeriodicCell(evalOptions?.cell ?? null, (model.rc + VERLET_SKIN * 0.52) / minCellScale);
  const field = pbc ? periodicField(model, pbc, minCellScale) : model.free;   // the long range, and the kernels that differ under PBC
  const { device, pipes, d, F, M, NH, L, layers, useF16 } = model, half = useF16 ? 0.5 : 1;   // float32s per weight or feature in memory
  const n = species.length;
  const z = Int32Array.from(species);
  for (const v of z) if (!(v >= 1 && v <= Math.min(model.gc.zm, 86))) throw Error('Element ' + v + ' is not supported.');
  const zu = [...new Set(z)].sort((a, b) => a - b);
  const elem = Int32Array.from(z, (v) => zu.indexOf(v));
  const counts = zu.map((_, t) => elem.reduce((s, e) => s + (e === t), 0));
  const NT = zu.length;
  const lrBlock = n < 2500 ? 64 : 128, lrBlocks = Math.ceil(n / lrBlock);
  const lrParts = lrBlocks * n * (pbc ? 9 : 8), useLrSym = n >= 768 && 4 * lrParts <= device.limits.maxStorageBufferBindingSize;
  const useCellRows = !pbc && n >= 1500;
  const kvecs = field.eta ? buildEwaldKvecs(pbc, field.eta, 0.77 * field.eta, minCellScale) : new Float32Array(0);
  const ewaldNk = kvecs.length >> 2;
  const wantPairs = options.pairTables && NT <= 16 && 32 * NT * NT * d.nodes * NH <= 64 << 20;
  // by atoms times features (measured in whole steps): the per-atom kernels' threads that share a sum and
  // atoms in a tile; the pairs in a workgroup of theirs and threads that share a sum
  const [, share, A, Q, T] = [[8000, 1024 / F, 1, 4, 4], [12000, 4, 1, 4, 4], [16000, 4, 1, 4, 1], [36000, 4, 2, 4, 1], [76000, 2, 2, 4, 1],
    [Infinity, 2, 4, 8, 1]].find(([most]) => n * F < most);
  const tile = share + 'x' + A, team = Q + 'x' + T, rowsApart = share <= A;
  const task = evalOptions?.task;
  // what depends on the cell comes from its bundle: pair geometry, the long range, the integrator
  const ownNames = [...(useLrSym ? ['lrSym' + lrBlock, 'lrSum' + lrBlock] : ['lrSg4']), 'rows', 'pairs', 'assemble', ...(task === 'md' ? ['mdA', 'mdB'] : []), ...(task ? [useCellRows ? 'pruneVerlet' : 'rowsVerlet'] : [])];
  const pairKernels = (from) => layers.flatMap((_, li) => (li < from ? [] : ['pairFwd' + team + '_' + li, 'pairBwd' + team + '_' + li]));
  const needModel = [
    ...(L > 2 || !wantPairs ? ['postFwd' + tile] : []), ...(wantPairs ? ['postFwdTables' + tile] : []), 'postFwdEnd' + tile, 'postBwd' + tile, ...(useLrSym ? ['lrPrep', 'lrFinish', 'postBwdEnd' + tile] : ['postBwdLr' + tile]),
    'pairStarts', ...(rowsApart ? ['rowBwd'] : []), ...pairKernels(wantPairs ? 1 : 0),
    ...(wantPairs ? ['pairTables', 'pairForce0'] : ['pairForce']),
    ...(task === 'md' ? ['stageFrameMd'] : task === 'relax' ? ['lbfgsCheck', 'lbfgsStep', 'stageFrameOpt'] : []),
    ...(ewaldNk > 0 ? ['ewaldStruct', 'ewaldForce'] : []),
    ...(useCellRows ? ['cellBound', 'cellCount', 'cellScan', 'cellScatter', 'rowsCell', ...(task ? ['cellBoundVerlet', 'rowsCellVerlet'] : [])] : []),
  ];
  // Compile only the exact pipelines this system needs, overlapped with host setup & uploads.
  const pipesReady = Promise.all([model.needPipes(needModel),
    field.needPipes(ownNames.filter((name) => !(useCellRows && /^rows/.test(name))))]);
  const x0 = embedTable(model, zu, counts, charge, unpaired);
  const { xe, out: p0 } = layer0Projections(model, x0, zu.length);
  // the elements' rows of a table, per atom in the engine's order
  const perAtom = (table, order = Array.from(elem.keys()), width = F) => {
    const a = new Float32Array(n * width);
    order.forEach((from, i) => a.set(table.subarray(elem[from] * width, (elem[from] + 1) * width), i * width));
    return a;
  };
  // layer 0 by element pairs (pairTablesWGSL): the per-element projections XE [NT 5F], per atom its row
  // of element pairs and its element (EL), and the pairs' tables (PT0, made here once)
  const XE = new Float32Array(NT * 5 * F);
  for (let t = 0; t < NT; t++) for (let c = 0; c < 5; c++) XE.set(p0[c].subarray(t * F, t * F + F), (t * 5 + c) * F);
  const sv = saveOffsets(d);
  const pa = new Float32Array(8 * n);
  {
    const he = model.perElement, hb = model.heads.bias;
    for (let i = 0; i < n; i++)
      pa.set([hb[1] + he.eq[z[i]], hb[2] + he.ea[z[i]], hb[3] + he.ec[z[i]], model.alphas[z[i] - 1],
        model.c6[z[i] - 1], he.scale[z[i]], he.scale[z[i]] * hb[0], 0], 8 * i);
  }
  const B = [];          // every buffer of this system (free)
  const keep = (b) => (B.push(b), b);
  const UNIFORM = GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST;
  const constants = (ints, floats = []) => keep(upload(device, uniform(ints, floats), UNIFORM));
  const write = (b, data, at = 0) => device.queue.writeBuffer(b, at, data);
  const buf = {
    // the atoms' embeddings: layer 0's input [N F] and what every layer's takes [N F]
    XA: keep(zeros(device, n * 2 * F)), HO: keep(zeros(device, n * 4)),
    GH: keep(zeros(device, n * 4)),
    ...(rowsApart ? { GXA: keep(zeros(device, half * n * 5 * F)), GEVA: keep(zeros(device, n * M)) } : {}),
    // the long range: positions, per-atom constants, charges and ratios, per-atom results (lrSg4WGSL)
    POS: keep(zeros(device, n * 4)), PA: keep(upload(device, pa)), QA: keep(zeros(device, n * 4)),
    LRO: keep(zeros(device, n * 8)),
    LRP: keep(zeros(device, useLrSym ? lrParts : 8)),
    LU: constants([n, 0], [charge, 0]),
    // positions' low parts (POS holds the high ones), forces and energies, atomic numbers, the status
    // words (webgpu-kernels.mjs); for MD velocities (VF: a frame's), 1/m sqrt(kT/m) m, and the run's constants
    XL: keep(zeros(device, n * 4)), POS_REF: keep(zeros(device, n * 4)),
    FE: keep(zeros(device, n * 4)), ZB: keep(upload(device, Uint32Array.from(z))),
    ST: keep(zeros(device, 8)), V: keep(zeros(device, n * 4)), VF: keep(zeros(device, n * 4)), AM: keep(zeros(device, n * 4)),
    MU: constants(Array(8).fill(0)), VU: constants([0, 0, 0, 0]),
    // layer 0 by element pairs
    XE: keep(upload(device, XE)), EL: keep(upload(device, Uint32Array.from({ length: 2 * n }, (_, k) => (k % 2 ? elem[k >> 1] : elem[k >> 1] * NT)))),
    PT0: null,
    ...(pbc ? { PBCS: keep(upload(device, packPbcState(pbc, { scaleMin: minCellScale }))), VIR: keep(zeros(device, n)) } : {}),
    ...(ewaldNk > 0 ? {
      EU: constants([n, ewaldNk, 0, 0], [field.eta, charge, 0, 0]), KVEC: keep(upload(device, kvecs)), KSF: keep(zeros(device, 4 * ewaldNk)),
    } : {}),
  };
  // GPU 3D spatial cell list buffers for medium/large N (replaces O(N^2) rows with O(N))
  const MAX_CELLS = 16384;
  let cell = null;
  if (useCellRows) {
    cell = {
      U: constants([n, MAX_CELLS], [1 / Math.max(model.rc + VERLET_SKIN, 6), 0]),
      META: keep(zeros(device, 8)), CNT: keep(zeros(device, MAX_CELLS)),
      OFF: keep(zeros(device, MAX_CELLS + 1)), CUR: keep(zeros(device, MAX_CELLS)),
      CID: keep(zeros(device, n)), ORD: keep(zeros(device, n)),
      POS_S: keep(zeros(device, n * 4)),
    };
  }
  try {
    await pipesReady;
  } catch (err) {
    for (const b of B) b.destroy();
    B.length = 0;
    throw err;
  }
  const pairs = wantPairs && Boolean(pipes.pairTables && pipes['postFwdTables' + tile] && pipes.pairForce0);
  if (wantPairs && !pairs) await model.needPipes([...pairKernels(0), 'postFwd' + tile, 'pairForce']);
  buf.PT0 = keep(zeros(device, pairs ? NT * NT * (d.nodes - 1) * NH * 8 : 4));
  // per layer: what its attention takes (X: [N 5F] | [N M]), its block's output and what the backward needs
  // of it (SAVE: [N F] | [N sv]; layer 0's, by element pairs, ends with the elements' values [NT F] and
  // [N NT 2NH] of the backward, the last one's with the heads' hidden inputs [N HP]) and its inputs'
  // cotangents (G1: [N F] | [N M])
  const per = layers.map((_, li) => ({
    X: li || !pairs ? keep(zeros(device, half * n * (5 * F + M))) : null, G1: keep(zeros(device, half * n * (F + M))),
    SAVE: keep(zeros(device, n * (F + sv.total) + (li === L - 1 ? n * d.HP : li || !pairs ? 0 : NT * (F + n * 2 * NH)))),
    U: constants([n, 0], [model.lambdas.resid[li], model.lambdas.x0[li]]),
  }));
  const embed = (order) => {
    write(buf.XA, perAtom(xe, order));
    write(buf.XA, perAtom(x0, order), 4 * n * F);
    if (!pairs) write(per[0].X, asHalf(perAtom(XE, order, 5 * F), useF16));
  };
  embed();
  if (pairs) {
    const enc = device.createCommandEncoder(), pass = enc.beginComputePass();
    dispatch(pass, run('pairTables', [null, model.tab0, buf.XE, buf.PT0], [d.nodes - 1, NT * NT]));
    pass.end();
    device.queue.submit([enc.finish()]);
    for (let t = 0; t < NT; t++) write(per[0].SAVE, XE.subarray((t * 5 + 2) * F, (t * 5 + 3) * F), 4 * (n * (F + sv.total) + t * F));
  }
  // FE [n 4] | ST [8] (| VIR [n] under PBC): one read per evaluation
  const feRead = keep(device.createBuffer({ size: 16 * n + 32 + (pbc ? 4 * n : 0), usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST }));
  // the per-element energy offsets (float64, constant)
  let offsetSum = 0;
  for (let i = 0; i < n; i++) offsetSum += model.perElement.offset[z[i]];

  // the rows of width K, and room for np pairs and per layer from 1 (0 without its tables) their
  // filters (TAB) and scores (S)
  let K = 0, KV = 0, np = 0, R = null, groups = null;
  let most = 0, count = 0;      // the most neighbours of an atom yet, and the pairs when last counted
  const rowWidth = (m, headroom) =>
    Math.min(Math.max(ROW_MULTIPLE, Math.ceil((Math.max(m, 1) * headroom) / ROW_MULTIPLE) * ROW_MULTIPLE),
      Math.max(ROW_MULTIPLE, Math.ceil((n - 1) / ROW_MULTIPLE) * ROW_MULTIPLE));
  const sizeRows = async (m, pairCount, headroom = ROW_HEADROOM) => {
    most = Math.max(most, m);
    count = pairCount || count;
    K = rowWidth(m, headroom);
    KV = Math.min(Math.max(ROW_MULTIPLE, Math.ceil(Math.max(n - 1, 1) / ROW_MULTIPLE) * ROW_MULTIPLE),
      Math.max(K + 32, Math.ceil((K * 1.9) / ROW_MULTIPLE) * ROW_MULTIPLE));
    for (const b of Object.values(R ?? {}).flat()) if (b) { b.destroy(); B.splice(B.indexOf(b), 1); }
    np = Math.min((n * K) / 2, 64 * Math.ceil((count * headroom) / 64 + 1));
    const perPair = (floats) => keep(zeros(device, np * floats));
    if (4 * np * half * 2 * F > device.limits.maxStorageBufferBindingSize) throw Error('Too many atom pairs for this GPU\'s buffers.');
    R = {
      IDX: keep(zeros(device, 2 * n * (K + 1))), IDX_V: keep(zeros(device, n * (KV + 1))), PL: keep(zeros(device, 2 * (np + 1))),
      GP: perPair(8), FP: perPair(4), Y: perPair(half * M), SG: perPair(half * (4 + M)),
      TAB: layers.map((_, li) => (li > 0 || !pairs ? perPair(half * 2 * F) : null)),
      S: layers.map((_, li) => (li > 0 || !pairs ? perPair(half * 10 * NH) : null)),
    };
    for (const { U } of per) write(U, new Uint32Array([K]), 4);
    write(buf.VU, new Uint32Array([n, K, KV, 0]));
    groups = makeGroups();
  };
  // one dispatch: the kernel, its buffers in binding order (null: a binding it does not use), its
  // workgroups. own: a kernel that depends on the cell, from its bundle and with the extra buffers
  // under PBC.
  function run(name, buffers, dims = grid(1), from = pipes) {
    const entries = buffers.flatMap((buffer, binding) => (buffer ? [{ binding, resource: { buffer } }] : []));
    return [from[name], device.createBindGroup({ layout: from[name].getBindGroupLayout(0), entries }), dims];
  }
  const own = (name, buffers, dims, extra = [buf.PBCS]) => run(name, pbc ? [...buffers, ...extra] : buffers, dims, field.pipes);
  function dispatch(pass, [pipe, group, dims]) {
    pass.setPipeline(pipe);
    pass.setBindGroup(0, group);
    pass.dispatchWorkgroups(...dims);
  }
  // the workgroups for n (or items) at t per workgroup
  const one = [1, 1];
  const grid = (t, items = n) => { const w = Math.ceil(items / t); return [Math.min(w, 65535), Math.ceil(w / 65535)]; };
  function makeGroups() {
    const { IDX, IDX_V, PL, GP, FP, Y, SG, TAB, S } = R;
    const atoms = grid(64), tiles = grid(A), pairwise = (t) => grid(t, np);
    const byTables = (li) => pairs && li === 0;
    // forward a layer's pairs and its post block, which starts with the sums over each atom's neighbours
    // and ends with the next layer's projections or the heads
    const f = layers.flatMap((_, li) => {
      const y = per[li], next = per[li + 1], of = byTables(li) ? 'Tables' : next ? '' : 'End';
      return [...(byTables(li) ? [] : [run('pairFwd' + team + '_' + li, [null, layers[li].attn, PL, GP, y.X, null, TAB[li], S[li]], pairwise(Q))]),
        run('postFwd' + of + tile, [(next ?? y).U, li ? per[li - 1].SAVE : buf.XA, IDX, byTables(li) ? GP : null, layers[li].post, Y, byTables(li) ? buf.PT0 : S[li], y.SAVE,
          byTables(li) ? buf.XE : next ? buf.XA : model.heads.hw, next ? next.X : buf.HO, byTables(li) ? buf.EL : y.X], tiles)];
    });
    // backward: the last post block from the heads, then each layer's pairs with the post block before,
    // which starts with the sums over neighbours of that layer's cotangents (or has them from rowBwd)
    const end = per[L - 1], weights = layers[L - 1].postT, b = [
      useLrSym ? run('postBwdEnd' + tile, [end.U, buf.GH, null, end.SAVE, weights, end.G1, model.heads.ht], tiles)
        : run('postBwdLr' + tile, [end.U, buf.LRO, null, end.SAVE, weights, end.G1, model.heads.ht, buf.HO, buf.PA], tiles)];
    for (let li = L - 1; li >= (pairs ? 1 : 0); li--) {
      const y = per[li], prev = per[li - 1];
      b.push(run('pairBwd' + team + '_' + li, [null, layers[li].attn, PL, GP, Y, y.X, null, y.G1, S[li], SG], pairwise(Q)));
      if (prev && rowsApart) b.push(run('rowBwd', [y.U, IDX, y.X, prev.SAVE, buf.GXA, buf.GEVA, y.G1, S[li], TAB[li]]));
      if (prev) b.push(run('postBwd' + tile, [y.U, rowsApart ? buf.GXA : IDX, rowsApart ? buf.GEVA : y.X, prev.SAVE, layers[li - 1].postT, prev.G1, y.G1,
        ...(rowsApart ? [] : [S[li], TAB[li]])], tiles));
    }
    b.push(pairs ? run('pairForce0', [null, PL, GP, null, SG, FP, Y, buf.PT0, buf.EL, per[0].SAVE, per[0].G1], pairwise(64))
      : run('pairForce', [null, PL, GP, null, SG, FP], pairwise(64)));
    const ewald = ewaldNk > 0 ? [
      run('ewaldStruct', [buf.EU, buf.POS, buf.QA, buf.KVEC, buf.PBCS, buf.KSF], grid(4, ewaldNk)),
      run('ewaldForce', [buf.EU, buf.POS, buf.QA, buf.KVEC, buf.KSF, buf.PBCS, buf.LRO, buf.VIR], grid(4)),
    ] : [];
    const l = useLrSym ? [
      run('lrPrep', [buf.LU, buf.HO, buf.PA, buf.QA], one),
      own('lrSym' + lrBlock, [buf.LU, buf.POS, buf.QA, field.table, buf.LRP], grid(1, (lrBlocks * (lrBlocks + 1)) / 2)),
      own('lrSum' + lrBlock, [buf.LU, buf.LRP, buf.LRO], atoms, [buf.VIR]),
      ...ewald,
      run('lrFinish', [buf.LU, buf.HO, buf.PA, buf.LRO, buf.GH], one),
    ] : [run('lrSg4', [buf.LU, buf.POS, buf.QA, field.table, buf.LRO, pbc && buf.PBCS, pbc && buf.VIR, buf.HO, buf.PA], grid(4), field.pipes), ...ewald];
    // the rows and pair geometry before the model, the force sums after it; for MD and relaxation the
    // rows are pruned from a wider list, made again only when an atom has moved far enough
    const intoCells = (bound) => [
      bound,
      run('cellCount', [cell.U, buf.POS, cell.META, cell.CNT, cell.CID], atoms),
      run('cellScan', [cell.META, cell.CNT, cell.OFF, cell.CUR], one),
      run('cellScatter', [cell.U, buf.POS, cell.META, cell.CID, cell.CUR, cell.ORD, cell.POS_S], atoms),
    ];
    const sorted = cell && [cell.META, cell.OFF, cell.CID, cell.ORD, cell.POS_S];
    const network = [run('pairStarts', [per[0].U, IDX, PL, buf.ST], one),
      own('pairs', [per[0].U, buf.POS, buf.XL, IDX, buf.ZB, model.pairTable, PL, GP, null, Y], grid(64, n * K)), ...f, ...l, ...b,
      own('assemble', [per[0].U, IDX, FP, pbc && GP, buf.HO, buf.LRO, buf.PA, buf.FE, buf.ST], atoms, [buf.VIR])];
    const rowPass = cell ? [
      ...intoCells(run('cellBound', [cell.U, buf.POS, cell.META, cell.CNT], one)), run('rowsCell', [per[0].U, ...sorted, IDX, buf.ST], atoms),
    ] : [own('rows', [per[0].U, buf.POS, IDX, buf.ST], atoms)];
    let mdGpu = null;
    return {
      gpu: [...rowPass, ...network],
      get mdGpu() {
        return mdGpu ??= [
          ...(cell ? [...intoCells(run('cellBoundVerlet', [cell.U, buf.POS, cell.META, cell.CNT, buf.ST], one)), run('rowsCellVerlet', [buf.VU, ...sorted, IDX_V, buf.POS_REF], atoms),
            own('pruneVerlet', [buf.VU, buf.POS, IDX_V, IDX, buf.ST], atoms)]
            : [own('rowsVerlet', [buf.VU, buf.POS, IDX_V, IDX, buf.ST, buf.POS_REF], atoms)]), ...network,
        ];
      },
    };
  }
  const encode = (list, after) => {
    const enc = device.createCommandEncoder();
    const pass = enc.beginComputePass();
    for (const step of list) dispatch(pass, step);
    pass.end();
    after?.(enc);
    device.queue.submit([enc.finish()]);
  };

  const FAULT_SAME = 'Two atoms occupy the same position.';
  // the most neighbours of an atom and the pairs (the rows' first size), by a grid of cells at least
  // the cutoff wide. A free system goes in a box that keeps its images out of reach.
  function countNeighbours(x) {
    const of = new Int32Array(n);
    const rc = model.rc, rc2 = rc * rc, lo = [0, 0, 0];
    let box = pbc;
    if (!pbc) {
      const hi = [-Infinity, -Infinity, -Infinity];
      lo.fill(Infinity);
      for (let i = 0; i < 3 * n; i++) { lo[i % 3] = Math.min(lo[i % 3], x[i]); hi[i % 3] = Math.max(hi[i % 3], x[i]); }
      const [a, b, c] = hi.map((v, k) => v - lo[k] + 2 * rc);
      box = { a: [a, 0, 0], b: [0, b, 0], c: [0, 0, c], invA: [1 / a, 0, 0], invB: [0, 1 / b, 0], invC: [0, 0, 1 / c] };
    }
    const [a0, a1, a2] = box.a, [b0, b1, b2] = box.b, [c0, c1, c2] = box.c;
    const [p0, p1, p2] = box.invA, [q0, q1, q2] = box.invB, [r0, r1, r2] = box.invC;
    const dims = [box.invA, box.invB, box.invC].map((v) => Math.max(1, Math.min(64, Math.floor(1 / Math.hypot(...v) / rc))));
    const near = dims.map((m) => (m === 1 ? [0] : m === 2 ? [0, 1] : [m - 1, 0, 1]));   // each cell once
    const first = new Int32Array(dims[0] * dims[1] * dims[2]).fill(-1), next = new Int32Array(n), at = new Int32Array(3 * n);
    for (let i = 0; i < n; i++) {
      const dx = x[3 * i] - lo[0], dy = x[3 * i + 1] - lo[1], dz = x[3 * i + 2] - lo[2];
      [dx * p0 + dy * p1 + dz * p2, dx * q0 + dy * q1 + dz * q2, dx * r0 + dy * r1 + dz * r2].forEach((f, k) => {
        at[3 * i + k] = Math.min(dims[k] - 1, Math.floor((f - Math.floor(f)) * dims[k]));
      });
      const c = (at[3 * i] * dims[1] + at[3 * i + 1]) * dims[2] + at[3 * i + 2];
      next[i] = first[c];
      first[c] = i;
    }
    for (let i = 0; i < n; i++)
      for (const u of near[0]) for (const v of near[1]) for (const w of near[2]) {
        const c = (((at[3 * i] + u) % dims[0]) * dims[1] + (at[3 * i + 1] + v) % dims[1]) * dims[2] + (at[3 * i + 2] + w) % dims[2];
        for (let j = first[c]; j > i; j = next[j]) {   // a cell's atoms come in descending order
          const dx = x[3 * j] - x[3 * i], dy = x[3 * j + 1] - x[3 * i + 1], dz = x[3 * j + 2] - x[3 * i + 2];
          const fa = Math.round(dx * p0 + dy * p1 + dz * p2), fb = Math.round(dx * q0 + dy * q1 + dz * q2), fc = Math.round(dx * r0 + dy * r1 + dz * r2);
          const ex = dx - fa * a0 - fb * b0 - fc * c0, ey = dy - fa * a1 - fb * b1 - fc * c1, ez = dz - fa * a2 - fb * b2 - fc * c2;
          const d2 = ex * ex + ey * ey + ez * ez;
          if (d2 < 1e-8) throw Error(FAULT_SAME);
          if (d2 < rc2) { of[i]++; of[j]++; }
        }
      }
    return [of.reduce((m, v) => Math.max(m, v), 0), of.reduce((s, v) => s + v, 0) / 2];
  }
  // the GPU long range's charges, ratios and their cotangents (checks)
  function lrInfo(ho, lro, qa) {
    const q = new Float64Array(n), a0 = new Float64Array(n), c6 = new Float64Array(n), raw = new Float64Array(n);
    const gq = new Float64Array(n), ga = new Float64Array(n), gc = new Float64Array(n);
    for (let i = 0; i < n; i++) {
      const pi = pa.subarray(8 * i, 8 * i + 8);
      q[i] = qa[4 * i];
      raw[i] = ho[4 * i + 1] + pi[0];
      a0[i] = qa[4 * i + 1] / pi[3];
      c6[i] = qa[4 * i + 1] / qa[4 * i + 2] / pi[4];
      gq[i] = lro[8 * i + 2];
      ga[i] = lro[8 * i + 3] * pi[3];
      gc[i] = lro[8 * i + 4] * pi[4];
    }
    return { q, a0, c6, raw, gq, ga, gc };
  }

  async function readBack(b, floats) {
    const r = device.createBuffer({ size: 4 * floats, usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST });
    const enc = device.createCommandEncoder();
    enc.copyBufferToBuffer(b, 0, r, 0, 4 * floats);
    device.queue.submit([enc.finish()]);
    await r.mapAsync(GPUMapMode.READ);
    const out = new Float32Array(r.getMappedRange().slice(0));
    r.unmap();
    r.destroy();
    return out;
  }
  // ---- everything on the GPU -----------------------------------------------------------------
  const FAULT_NAN = 'Non-finite model output. Check the geometry and time step.';
  const centroid = (x) => {
    const c = [0, 0, 0];
    for (let i = 0; i < n; i++) for (let a = 0; a < 3; a++) c[a] += x[3 * i + a] / n;
    return c;
  };
  let perm = null;      // the GPU's atom i is atom at(i) here
  const at = (i) => (perm ? perm[i] : i);
  // the atoms by halving the cell, or the box around them, across its longest side again and again:
  // blocks of 128 and sets of 32 that lie close together, for the long range and the caches
  function compactOrder(x) {
    const p = Float64Array.from(x), order = Int32Array.from({ length: n }, (_, i) => i);
    if (pbc) [[pbc.a, pbc.invA], [pbc.b, pbc.invB], [pbc.c, pbc.invC]].forEach(([edge, inv], k) => {
      for (let i = 0; i < n; i++) {
        const f = x[3 * i] * inv[0] + x[3 * i + 1] * inv[1] + x[3 * i + 2] * inv[2];
        p[3 * i + k] = (f - Math.floor(f)) * Math.hypot(...edge);
      }
    });
    const halve = (from, to) => {
      if (to - from < 2) return;
      const part = order.subarray(from, to);
      const sides = [0, 1, 2].map((k) => {
        let lo = Infinity, hi = -Infinity;
        for (const i of part) { lo = Math.min(lo, p[3 * i + k]); hi = Math.max(hi, p[3 * i + k]); }
        return hi - lo;
      });
      const k = sides.indexOf(Math.max(...sides)), unit = part.length > 128 ? 128 : part.length > 32 ? 32 : 1;
      part.sort((i, j) => p[3 * i + k] - p[3 * j + k] || i - j);
      const mid = from + Math.ceil(part.length / 2 / unit) * unit;
      halve(from, mid);
      halve(mid, to);
    };
    halve(0, n);
    return order;
  }
  function applyOrder(newPerm) {
    if (!perm && !newPerm) return;
    perm = newPerm;
    const order = Array.from({ length: n }, (_, i) => at(i));
    write(buf.PA, Float32Array.from({ length: 8 * n }, (_, k) => pa[8 * order[k >> 3] + (k & 7)]));
    write(buf.ZB, Uint32Array.from(order, (i) => z[i]));
    write(buf.EL, Uint32Array.from(order.flatMap((i) => [elem[i] * NT, elem[i]])));
    embed(order);
  }
  // positions about c as hi + lo float32 pairs (wrapped into [-0.5, 0.5)^3 under PBC when wrap=true)
  function putPositions(x, c, wrap = false) {
    const hi = new Float32Array(4 * n), lo = new Float32Array(4 * n);
    for (let i = 0; i < n; i++) {
      const oi = at(i);
      const pt = wrap && pbc
        ? pbc.mic(x[3 * oi], x[3 * oi + 1], x[3 * oi + 2])
        : [x[3 * oi] - c[0], x[3 * oi + 1] - c[1], x[3 * oi + 2] - c[2]];
      for (let a = 0; a < 3; a++) {
        const v = pt[a], h = Math.fround(v);
        hi[4 * i + a] = h;
        lo[4 * i + a] = v - h;
      }
    }
    write(buf.POS, hi);
    write(buf.XL, lo);
  }
  // step, positions changed, and the cell's scale 1 (its bits)
  const clearStatus = (step = 0) => write(buf.ST, new Uint32Array([0, 0, step, 0, 1, 0x3f800000, 0, 0]));
  // one evaluation or run at a time per system: the buffers are shared
  let busy = null;
  const lock = async () => {
    while (busy) await busy;
    let done;
    busy = new Promise((r) => (done = r));
    return () => { busy = null; done(); };
  };

  const checkFault = () => { if (device.so3lrFault) throw Error('The GPU refused work: ' + device.so3lrFault); };
  const evaluate = async (positions, debug) => {
    const unlock = await lock();
    try {
      const t = [performance.now()];
      const x = Float64Array.from(positions);
      // the first evaluation: rows here size K (and find atoms at one position)
      if (!R) await sizeRows(...countNeighbours(x));
      if (debug) { if (perm) applyOrder(null); }
      else if (!perm && n >= 64) applyOrder(compactOrder(x));
      if (pbc) write(buf.PBCS, packPbcState(pbc, { scaleMin: minCellScale }));
      putPositions(x, pbc ? [0, 0, 0] : centroid(x), Boolean(pbc));
      let energy = offsetSum, virial;
      const forces = new Float64Array(3 * n);
      for (;;) {
        clearStatus();
        encode(groups.gpu, (enc) => {
          enc.copyBufferToBuffer(buf.FE, 0, feRead, 0, 16 * n);
          enc.copyBufferToBuffer(buf.ST, 0, feRead, 16 * n, 32);
          if (pbc) enc.copyBufferToBuffer(buf.VIR, 0, feRead, 16 * n + 32, 4 * n);
        });
        t.push(performance.now());
        await feRead.mapAsync(GPUMapMode.READ);
        if (device.so3lrFault) feRead.unmap();
        checkFault();
        t.push(performance.now());
        const mapped = feRead.getMappedRange();
        const st = new Uint32Array(mapped, 16 * n, 8);
        const st0 = st[0], st1 = st[1];
        most = Math.max(most, st0);
        if (st1 & 1) { feRead.unmap(); throw Error(FAULT_SAME); }
        if (st1 & 2) { feRead.unmap(); await sizeRows(st0, 64 * (st1 >>> 8)); continue; }
        const fe = new Float32Array(mapped, 0, 4 * n);
        energy = offsetSum;
        for (let i = 0; i < n; i++) {
          const oi = at(i);
          energy += fe[4 * i + 3];
          for (let a = 0; a < 3; a++) forces[3 * oi + a] = fe[4 * i + a];
        }
        if (pbc) {
          const vr = new Float32Array(mapped, 16 * n + 32, n);
          let vsum = 0;
          for (let i = 0; i < n; i++) vsum += vr[i];
          virial = vsum;
        }
        feRead.unmap();
        break;
      }
      t.push(performance.now());
      let host = t[1] - t[0], wait = 0;
      for (let k = 1; k + 1 < t.length; k += 2) { wait += t[k + 1] - t[k]; host += t[k + 2] - t[k + 1]; }
      evaluate.timing = { host, wait, total: t[t.length - 1] - t[0] };
      if (!debug) return { energy, forces, ...(pbc ? { virial, virial_pressure_bar: (-virial / (3 * pbc.vol)) * 1602176.634 } : {}) };
      // the energy's parts and the long range's inputs, read again (checks)
      const ho = await readBack(buf.HO, 4 * n), lro = await readBack(buf.LRO, 8 * n);
      const np = new Uint32Array((await readBack(R.PL, 2)).buffer)[0], gp = await readBack(R.GP, 8 * np);
      let eloc = 0, erep = 0, elr = 0;
      for (let i = 0; i < n; i++) {
        eloc += (ho[4 * i] + model.heads.bias[0]) * pa[8 * i + 5] + model.perElement.offset[z[i]];
        elr += lro[8 * i] + lro[8 * i + 1];
      }
      for (let p = 0; p < np; p++) erep += 2 * gp[8 * p + 7];
      return { energy, forces, parts: { e_loc: eloc, e_rep: erep, e_lr: elr }, ...lrInfo(ho, lro, await readBack(buf.QA, 4 * n)),
        K, read: (b, len) => readBack(b, len), buffers: { buf, per } };
    } finally {
      unlock();
    }
  };

  // Many steps per submission, for md and optimize: per step the force evaluation, `after` (which ends
  // the step; each: also where no frame is kept) and `move` (to the next). Each submission takes about
  // target() ms of GPU work, two in flight. Read back: the frames kept (run.record(step), and `to`) and
  // each submission's last step, for its status and, with no frame kept, a live preview. A frame is
  // POS | XL | (V) | FE | ST. A row that outgrows K (atoms crowding closer): nothing moves from that step
  // on (webgpu-kernels.mjs mdWGSL); wider rows, the same steps again. start(): writes the run's buffers,
  // gives after, move and each.
  const runSteps = async (settings, { velocities, first, to, moveFirst, target, maxPer, guess, kernels = [], start, onFrame, onProgress }) => {
    const unlock = await lock();
    const flight = [], pool = [], made = [];
    const mine = (b) => (made.push(b), b);     // for this run only
    const cancelled = () => Boolean(settings.isCancelled?.()), paused = () => Boolean(settings.isPaused?.());
    const checkCancel = () => { if (cancelled()) throw Object.assign(Error('Run cancelled.'), { cancelled: true }); };
    try {
      const keepName = velocities ? 'stageFrameMd' : 'stageFrameOpt';
      const ready = Promise.all([model.needPipes([keepName, ...kernels, ...(cell ? ['cellBoundVerlet', 'rowsCellVerlet'] : [])]),
        field.needPipes([cell ? 'pruneVerlet' : 'rowsVerlet', ...(velocities ? ['mdA', 'mdB'] : [])])]);
      const x0 = Float64Array.from(settings.x);
      if (!R) await sizeRows(...countNeighbours(x0));
      if (options.mdRows) await sizeRows(options.mdRows, count, 1);
      else if (K < rowWidth(most, MD_HEADROOM)) await sizeRows(most, count, MD_HEADROOM);
      if (n >= 64) applyOrder(compactOrder(x0));
      const c = pbc ? [0, 0, 0] : centroid(x0);
      putPositions(x0, c);
      if (pbc) write(buf.PBCS, packPbcState(pbc, { barostat: settings.barostat ?? null, scaleMin: minCellScale }));
      clearStatus(settings.from ?? 0);
      await ready;
      checkCancel();
      const { after, move, each = true } = start(mine);
      const frameBytes = (velocities ? 64 : 48) * n + 32;
      const frameU = mine(upload(device, new Uint32Array([n, frameBytes >> 4, 0, 0]), UNIFORM)), frameMeta = mine(zeros(device, 4));
      let gpuStage = null, keepFrame = null;
      const unpack = (data, o) => {
        const part = (k) => new Float32Array(data, o + 16 * n * k, 4 * n), st = new Float32Array(data, o + frameBytes - 32, 8);
        const hi = part(0), lo = part(1), vv = velocities && part(2), fe = part(velocities ? 3 : 2);
        const x = new Float64Array(3 * n), v = new Float64Array(3 * n), forces = new Float64Array(3 * n);
        let energy = offsetSum;
        for (let i = 0; i < n; i++) {
          const oi = at(i);
          energy += fe[4 * i + 3];
          for (let a = 0; a < 3; a++) {
            x[3 * oi + a] = hi[4 * i + a] + lo[4 * i + a] + c[a];
            forces[3 * oi + a] = fe[4 * i + a];
            if (vv) v[3 * oi + a] = vv[4 * i + a];
          }
        }
        if (!Number.isFinite(energy)) throw Error(FAULT_NAN);
        return { step: new Uint32Array(data, st.byteOffset, 3)[2], x, v, energy, forces, kinetic: st[3],
          ...(pbc && velocities ? { cell: pbc.scaleCell(st[5] + st[6] || 1), pressure_bar: st[7] } : {}) };
      };
      const perStep = (ms) => Math.max(4, Math.min(maxPer, Math.round(target / ms)));
      let next = first, per = perStep(evaluate.timing?.total ?? guess), rate = null, since = performance.now(), last = null;
      let widened = 0, shown = { step: settings.from ?? 0, x: null };
      const submit = () => {
        const b = { first: next, end: Math.min(to, next + per - 1), frames: [] };
        for (let s = b.first; s <= b.end; s++) if (s > (settings.from ?? 0) && (s === to || settings.record(s))) b.frames.push(s);
        b.slots = b.frames.length + (b.frames.at(-1) === b.end ? 0 : 1);
        b.bytes = b.slots * frameBytes;
        if (!gpuStage || gpuStage.size < b.bytes) {
          gpuStage = mine(device.createBuffer({ size: b.bytes, usage: STORAGE() }));
          keepFrame = run(keepName, [frameU, buf.POS, buf.XL, buf.FE, buf.ST, gpuStage, frameMeta, ...(velocities ? [buf.VF] : [])], one);
        }
        const fits = pool.findIndex((stage) => stage.size >= b.bytes);
        b.stage = fits < 0 ? device.createBuffer({ size: b.bytes, usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST }) : pool.splice(fits, 1)[0];
        const enc = device.createCommandEncoder();
        enc.clearBuffer(frameMeta, 0, 16);
        const pass = enc.beginComputePass();
        if (moveFirst) { dispatch(pass, move); moveFirst = false; }
        for (let s = b.first, f = 0; s <= b.end; s++) {
          for (const item of groups.mdGpu) dispatch(pass, item);
          const kept = s === b.frames[f] || s === b.end;
          if (each || kept) dispatch(pass, after);
          if (kept) { dispatch(pass, keepFrame); f++; }
          if (s < to) dispatch(pass, move);
        }
        pass.end();
        enc.copyBufferToBuffer(gpuStage, 0, b.stage, 0, b.bytes);
        device.queue.submit([enc.finish()]);
        b.mapped = b.stage.mapAsync(GPUMapMode.READ).then(() => true, () => false);
        flight.push(b);
        next = b.end + 1;
      };
      while (!last?.converged && (next <= to || flight.length)) {
        if (cancelled()) break;
        if (!flight.length && next <= to && paused()) {
          await settings.waitIfPaused(() => onProgress?.(shown.step, shown.x, true));
          if (cancelled()) break;
          since = performance.now();
        }
        while (flight.length < 2 && next <= to && !paused() && !cancelled()) submit();
        if (!flight.length) continue;
        const b = flight.shift();
        const data = (await b.mapped) && b.stage.getMappedRange().slice(0, b.bytes);
        b.stage.unmap();
        if (pool.length < 3) pool.push(b.stage); else b.stage.destroy();
        if (cancelled()) break;
        checkFault();
        if (!data) throw Error('The GPU did not return the steps.');
        // steps per submission at the rate so far
        const now = performance.now(), ms = (now - since) / (b.end - b.first + 1);
        since = now;
        rate = rate === null ? ms : 0.5 * (rate + ms);
        per = perStep(rate);
        let fault = null;
        for (let f = 0; f < b.slots; f++) {
          const st = new Uint32Array(data, (f + 1) * frameBytes - 32, 8);
          if (st[1] & 7) { fault = { bits: st[1], step: st[2], most: st[0] }; break; }
          const converged = (st[1] & 8) !== 0, kept = converged || f < b.frames.length;
          if (!kept && !(onProgress && !b.frames.length)) break;
          shown = unpack(data, f * frameBytes);
          if (!kept) onProgress(shown.step, shown.x, false, shown.cell);
          else onFrame(last = { ...shown, converged });
          if (converged) break;
        }
        if (fault) {
          // void from the faulty step on: the submission in flight ends first
          for (const q of flight) { await q.mapped; q.stage.destroy(); }
          flight.length = 0;
          if (fault.bits & 1) throw Error(FAULT_SAME);
          if ((fault.bits & 6) === 4) throw Error(FAULT_NAN);   // with a row cut short (2), of no meaning
          if (++widened > 16) throw Error('The neighbour rows keep outgrowing their width.');
          await sizeRows(fault.most, 64 * (fault.bits >>> 8), MD_HEADROOM);
          write(buf.ST, new Uint32Array([0, 0]));
          write(buf.ST, new Uint32Array([1]), 16);
          next = fault.step;
        }
      }
      checkCancel();
      return last && { ...last, msPerStep: rate, widened };
    } finally {
      for (const b of [...flight.map((q) => q.stage), ...pool, ...made]) b.destroy();
      unlock();
    }
  };

  // Langevin BAOAB MD, as browser-simulation.mjs takes it step by step in float64. run: x, v (Å and Å
  // per ASE time unit: step `from`'s positions and its velocities before its second half kick; at
  // from = 0 there is none, v are the starting velocities), mass (amu), thermal (sqrt(kT/m)), dt (ASE
  // time units), decay, noiseScale, seed, from, to, barostat, record(step), isPaused, isCancelled,
  // waitIfPaused. onFrame and the result: { step, x, v, energy, forces, kinetic, cell, pressure_bar }.
  // About 28 ms per submission with a live preview (35 a second), else 50 ms.
  const md = (settings, onFrame, onProgress) => runSteps(settings, {
    velocities: true, first: settings.from, to: settings.to, target: onProgress ? 28 : 50, maxPer: 2000, guess: 10, onFrame, onProgress,
    start() {
      const v = new Float32Array(4 * n), am = new Float32Array(4 * n), ids = new Uint32Array(am.buffer);
      let massSum = 0;
      for (let i = 0; i < n; i++) {
        const oi = at(i), m = settings.mass[oi];
        for (let a = 0; a < 3; a++) v[4 * i + a] = settings.v[3 * oi + a];
        am.set([1 / m, settings.thermal[oi], m], 4 * i);
        ids[4 * i + 3] = oi;
        massSum += m;
      }
      write(buf.V, v);
      write(buf.AM, am);
      write(buf.MU, uniform([n, settings.seed >>> 0, 0, 0], [0.5 * settings.dt, settings.decay, settings.noiseScale, 1 / massSum]));
      const state = [buf.MU, buf.POS, buf.XL, buf.V, buf.FE, buf.AM, buf.ST];
      return { after: own('mdB', state.with(1, buf.VF).with(2, null), one, [buf.VIR, buf.PBCS]), move: own('mdA', [...state, buf.POS_REF], one),
        each: Boolean(settings.barostat) };
    },
  });

  // ASE's fixed-step L-BFGS (m = 20, H0 = 1/70, largest atom step 0.15 Å; the cell fixed). run: x and
  // forces (step 0's), steps (at most), fmax (eV/Å), maxStep, record(step), isPaused, isCancelled,
  // waitIfPaused. onFrame and the result: { step, x, energy, forces, converged }.
  const optimize = (settings, onFrame, onProgress) => runSteps(settings, {
    velocities: false, first: 1, to: settings.steps, moveFirst: true, target: onProgress ? 24 : 40, maxPer: n < 64 ? 16 : 32, guess: 5, kernels: ['lbfgsCheck', 'lbfgsStep'], onFrame, onProgress,
    start(mine) {
      write(buf.FE, Float32Array.from({ length: 4 * n }, (_, k) => ((k & 3) < 3 ? settings.forces[3 * at(k >> 2) + (k & 3)] : 0)));
      const U = mine(upload(device, uniform([n, 20, 0, 0], [settings.fmax * settings.fmax, settings.maxStep ?? 0.15, 1 / 70, 0]), UNIFORM));
      return {
        after: run('lbfgsCheck', [U, buf.FE, buf.ST], one),
        move: run('lbfgsStep', [U, buf.POS, buf.XL, buf.FE, buf.ST, buf.POS_REF, mine(zeros(device, 40 * n * 4)), mine(zeros(device, 800)), mine(zeros(device, 4))], one),
      };
    },
  });

  evaluate.free = () => { for (const b of B) b.destroy(); B.length = 0; };
  evaluate.md = md;
  evaluate.optimize = optimize;
  evaluate.model = model;
  return evaluate;
}
