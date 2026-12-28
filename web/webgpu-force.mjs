// SO3LR energies and forces on the GPU through WebGPU (Tauri S, M and L). Everything per atom and
// per pair runs in WGSL kernels (webgpu-kernels.mjs): the neighbour rows, the pair geometry and the
// short-range repulsion (positions as hi + lo float32 pairs), the model (its attention layers, post
// blocks and heads, forward and backward), the charge equilibration, the long range (electrostatics
// and dispersion over all pairs within the long-range cutoff) and the per-atom forces and energies;
// here the energy's float64 sum. One submission and one read per evaluation. evaluate.md runs
// whole Langevin MD runs on the GPU and evaluate.optimize whole relaxations, many steps per
// submission, reading back only the frames kept.
//
// The weights file is the CPU kernels' (browser-engine/export_weights.py); the tables the model
// needs are made from it here, in float64: the radial filters', layer 0's scores and the long range's
// electrostatic pair function.
import {
  forDevice, attnOffsets, pairFwdWGSL, pairBwdWGSL, rowBwdWGSL, pairForceWGSL,
  postBwdWGSL, postFwdWGSL,
  lrFinishWGSL, lrPrepWGSL, lrSg4WGSL, lrSumWGSL, lrSymWGSL, ewaldStructWGSL, ewaldForceWGSL,
  postOffsets, saveOffsets, subgroupCheckWGSL, rowsWGSL,
  pairStartsWGSL, pairsWGSL, assembleWGSL, mdWGSL, biasSpringWGSL, sculptBiasWGSL, lbfgsWGSL, stageFrameWGSL,
} from './webgpu-kernels.mjs';
import { evictWeights, fetchWeights } from './download.mjs';
import { lattice } from './cell.mjs';

const GPU_PHI_INTERVALS = 1024;
const KE = 14.399645351950548, HARTREE = 27.211386024367243, BOHR = 0.5291772105638411;
const GAMMA = 0.944863062918464;
const GAMMA_FIT = [-0.00433008, 0.24428889, 0.04125273, -0.00078893];
// rows: room for 10 % more neighbours than the most an atom has (30 % in MD, where they are found
// on the GPU between reads), in multiples of 16
const ROW_HEADROOM = 1.1, MD_HEADROOM = 1.3, ROW_MULTIPLE = 16, VERLET_SKIN = 0.8;
// Per-layer radial soft-cap on spherical features ev (matches so3lr/mlff/nn/layer/so3krates_layer_sparse.py)
const EV_CAP_WIDTH = 0.15;
const EV_CAP_THRESHOLDS = {
  '2,128': { pre: [2.00, 4.80], post: [1.10, 0.0] },
  '3,128': { pre: [2.00, 1.85, 2.85], post: [0.60, 1.55, 0.0] },
  '3,256': { pre: [2.00, 1.30, 3.55], post: [0.58, 0.95, 0.0] },
};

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

// the Bernstein basis on np.linspace(0, end, n + 1): [n + 1, nb]
function bernstein(end, n, nb) {
  const lsum = (hi) => { let s = 0; for (let i = 1; i <= hi; i++) s += Math.log(i); return s; };
  const choose = Array.from({ length: nb }, (_, k) => lsum(nb - 1) - lsum(k) - lsum(nb - 1 - k));
  return Float64Array.from({ length: (n + 1) * nb }, (_, i) => {
    const k = i % nb, left = nb - 1 - k, x = Math.exp((-GAMMA * end * Math.floor(i / nb)) / n);
    return x === 1 ? +!left : Math.exp(choose[k] + k * Math.log(x) + left * Math.log1p(-x));
  });
}
// A [n][m] times B [m][k], m a multiple of 4: two rows of A by four of B at a time
function product(A, B, m) {
  const n = A.length / m, k = B.length / m, out = new Float64Array((n + 1) * k);
  for (let i = 0; i < n; i += 2) for (let j = 0; j < m; j += 4) {
    const r = i * m + j, s = Math.min(r + m, A.length - m + j);
    const a = A[r], b = A[r + 1], c = A[r + 2], d = A[r + 3], e = A[s], f = A[s + 1], g = A[s + 2], h = A[s + 3];
    for (let q = i * k, o = j * k; o < (j + 1) * k; q++, o++) {
      const w = B[o], x = B[o + k], y = B[o + 2 * k], z = B[o + 3 * k];
      out[q] += a * w + b * x + c * y + d * z; out[q + k] += e * w + f * x + g * y + h * z;
    }
  }
  return out.subarray(0, n * k);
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
function farField(device, W, rcLr, { dstart, dcut = rcLr, eta = 0, pbc = false, images = null }) {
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
      fs: W.num('fine_structure') ** (-4 / 21), gsc, gamma: GAMMA_FIT, pbc, images },
  };
}

// the kernels that differ under PBC
const cellKernels = (gc, lc) => ({
  lrSg4: () => lrSg4WGSL(lc), ...Object.fromEntries([64, 128].flatMap((B) => [['lrSym' + B, () => lrSymWGSL(lc, B)], ['lrSum' + B, () => lrSumWGSL(lc, B)]])),
  rows: () => rowsWGSL(gc),
  pairs: () => pairsWGSL(gc), assemble: () => assembleWGSL(lc.pbc),
  mdA: () => mdWGSL('A', VERLET_SKIN, lc.pbc, gc.rc), mdB: () => mdWGSL('B', VERLET_SKIN, lc.pbc, gc.rc),
  biasSpring: () => biasSpringWGSL(lc.pbc),
});

// Pipelines by name, compiled when first asked for (needPipes(names)) and then in pipes. specs: a
// name's WGSL; optional: matches the names that may fail.
function pipelineSet(device, specs, { tag = '', optional = null } = {}) {
  const pipes = {}, pending = new Map();
  const make = async (name) => {
    try { return (pipes[name] = await compile(device, specs[name](), name + tag)); } catch (error) {
      if (!optional?.test(name)) { pending.delete(name); throw error; }
    }
    return null;
  };
  const need = (name) => { if (!pending.has(name)) pending.set(name, make(name)); return pending.get(name); };
  return { pipes, needPipes: (names) => Promise.all([...new Set(names)].map(need)) };
}

// ---- the device -------------------------------------------------------------------------------
let devicePromise = null;

async function compile(device, code, label) {
  const module = device.createShaderModule({ code: forDevice(code, device.so3lrSubgroups), label });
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

// data in a buffer of its own
function upload(device, data, usage = STORAGE()) {
  const f = ArrayBuffer.isView(data) && !(data instanceof Float64Array) ? data : Float32Array.from(data);
  const b = device.createBuffer({ size: Math.max(16, Math.ceil(f.byteLength / 16) * 16), usage, mappedAtCreation: true });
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

// one dispatch: the pipeline, its buffers (or { buffer, offset, size }) in binding order (null: a binding
// it does not use), its workgroups
const step = (device, pipe, buffers, dims) => [pipe, device.createBindGroup({ layout: pipe.getBindGroupLayout(0),
  entries: buffers.flatMap((b, binding) => (b ? [{ binding, resource: b.buffer ? b : { buffer: b } }] : [])) }), dims];
function dispatch(pass, [pipe, group, dims]) {
  pass.setPipeline(pipe);
  pass.setBindGroup(0, group);
  pass.dispatchWorkgroups(...dims);
}
// a pass of these, submitted; after(encoder): copies behind it
function submitSteps(device, list, after) {
  const enc = device.createCommandEncoder(), pass = enc.beginComputePass();
  for (const item of list) dispatch(pass, item);
  pass.end();
  after?.(enc);
  device.queue.submit([enc.finish()]);
}
// the bytes of parts [buffer, from, size] of buffers, one after another
async function readParts(device, parts) {
  const read = device.createBuffer({ size: parts.reduce((s, [, , size]) => s + size, 0), usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST });
  const enc = device.createCommandEncoder();
  let to = 0;
  for (const [buffer, from, size] of parts) { enc.copyBufferToBuffer(buffer, from, read, to, size); to += size; }
  device.queue.submit([enc.finish()]);
  await read.mapAsync(GPUMapMode.READ);
  const bytes = read.getMappedRange().slice(0);
  read.destroy();
  return bytes;
}

// The device, if it serves the kernels (hardware, ten storage buffers per stage, enough workgroup memory);
// else it throws the reason. so3lrSubgroups: it has subgroups of 32 laid out as consecutive invocations;
// the kernels do without them otherwise (as in Safari).
export function webgpuDevice() {
  devicePromise ??= (async () => {
    if (typeof navigator === 'undefined' || !navigator.gpu) throw Error('WebGPU is not available.');
    const adapter = await navigator.gpu.requestAdapter({ powerPreference: 'high-performance' });
    if (!adapter) throw Error('No WebGPU adapter.');
    const info = adapter.info ?? {}, lim = adapter.limits;
    if (info.isFallbackAdapter ?? adapter.isFallbackAdapter) throw Error('WebGPU runs in software here.');   // slower than the CPU engine
    const subgroups = options.subgroups && adapter.features.has('subgroups') && !(info.subgroupMinSize > 32 || info.subgroupMaxSize < 32);
    if (lim.maxStorageBuffersPerShaderStage < 10) throw Error('Too few storage buffers per shader stage.');
    const wantF16 = adapter.features.has('shader-f16') && 'Float16Array' in globalThis;
    const device = await adapter.requestDevice({
      requiredFeatures: [...(subgroups ? ['subgroups'] : []), ...(wantF16 ? ['shader-f16'] : [])],
      requiredLimits: {
        maxStorageBuffersPerShaderStage: 10,
        maxComputeWorkgroupStorageSize: lim.maxComputeWorkgroupStorageSize,
        maxStorageBufferBindingSize: lim.maxStorageBufferBindingSize,
        maxBufferSize: lim.maxBufferSize,
      },
    });
    device.so3lrF16 = wantF16; device.so3lrSubgroups = false;
    device.so3lrAdapterInfo = {
      vendor: info.vendor || '',
      architecture: info.architecture || '',
      device: info.device || '',
      description: info.description || '',
    };
    if (subgroups) try {   // check every workgroup size the kernels use, eight workgroups each
      const sizes = [32, 64, 128, 256], first = (k) => 256 * (2 ** k - 1), out = zeros(device, first(4));
      const pipes = await Promise.all(sizes.map((size) => compile(device, subgroupCheckWGSL(size), 'subgroup check ' + size)));
      submitSteps(device, pipes.map((pipe, k) => step(device, pipe, [{ buffer: out, offset: 4 * first(k), size: 4 * 8 * sizes[k] }], [8])));
      device.so3lrSubgroups = !new Uint32Array(await readParts(device, [[out, 0, 4 * first(4)]])).some((v) => v);
      out.destroy();
    } catch { /* a check that does not compile: no subgroups */ }
    // the kernels' most, and what the sums take without subgroups
    if (lim.maxComputeWorkgroupStorageSize < (wantF16 ? 16384 : 24576) + (device.so3lrSubgroups ? 0 : 6144)) {
      device.destroy();
      throw Error('Too little workgroup memory.');
    }
    // work the GPU refuses (a buffer it has no memory for) is left out, and what is read back is wrong
    // (of a model's buffers too: the next system loads it again and frees the abandoned ones once idle)
    device.so3lrStale = [];
    device.addEventListener('uncapturederror', ({ error }) => {
      device.so3lrFault ??= error.message || 'out of memory';
      for (const loading of models.values()) device.so3lrStale.push(loading);
      models.clear();
    });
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
// mdRows: the rows' width an MD run starts with (0: from the most neighbours seen; else a check of the
// widening when they outgrow it). pairTables: layer 0 by element pairs (up to 16 elements, 15 with Tauri L
// in float32, 64 MB of tables; false: by the other layers' kernels, a check). f16: weights and features in
// memory as f16, and the pairs' filters computed in it, when shader-f16 is available (false: pure f32).
// subgroups: used where the device has them (false, before the device opens: a check of the kernels without).
export const options = { mdRows: 0, pairTables: true, f16: true, subgroups: true };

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
  const [device, bytes] = await Promise.all([webgpuDevice(), fetchWeights(key)]);
  let W;
  try { W = parseWeights(bytes); } catch (err) { await evictWeights(key); throw err; }
  const L = W.num('num_layers'), F = W.num('num_features'), NH = W.num('num_heads');
  const degrees = W.statics.degrees.split(',').map(Number);
  const G = F / NH;
  const md = [], yc = [];   // per component its head and its place among the harmonics from degree 1
  degrees.forEach((dg, e) => { for (let c = 0; c < 2 * dg + 1; c++) { md.push(e); yc.push(dg * dg - 1 + c); } });
  const M = md.length;
  const SH = W.shape('layers_1/attention_block/spherical_filter1_layer_1/kernel')[1];
  const NB = W.num('num_radial_basis_fn');
  const HR = W.shape('layers_0/attention_block/radial_filter1_layer_1/kernel')[1];
  if (G !== 32 || F !== NH * G || F > 256 || F !== 4 * SH || degrees.length !== NH || M > F / 4 || M % 4 || NB % 4 || HR % 4 ||
      Math.max(...degrees) > 4 || L < 2)
    throw Error('The WebGPU kernels take the SO3LR Tauri widths only (128 or 256 features, heads of 32).');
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
    F, NH, G, M, SH, nodes, spacing, rc, md, yc, cdeg, degrees,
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
  const forceApart = !useF16 && F === 256 && device.limits.maxComputeWorkgroupStorageSize < 26112;
  const { pipes, needPipes } = pipelineSet(device, {
    // the pairs' kernels, by pairs in a workgroup, threads that share a sum, and layer
    ...Object.fromEntries([[4, 4], [4, 1], [8, 1]].flatMap(([Q, T]) => spherical.flatMap((_, li) => [
      ['pairFwd' + Q + 'x' + T + '_' + li, () => pairFwdWGSL(attnSizes(li), Q, T)], ['pairBwd' + Q + 'x' + T + '_' + li, () => pairBwdWGSL(attnSizes(li), Q, T, li === L - 1)],
    ]))),
    rowBwd: () => rowBwdWGSL(x), pairForce: () => pairForceWGSL(x), pairForce0: () => pairForceWGSL(x, true),
    pairStarts: () => pairStartsWGSL(),
    // the dense layers' kernels, by threads that share a sum and atoms in a tile
    ...Object.fromEntries([[8, 1], [4, 1], [4, 2], [2, 2], [2, 4]].flatMap(([S, A]) => Object.entries({
      postFwd: () => postFwdWGSL(x, S, A), postFwdTables: () => postFwdWGSL(x, S, A, { tables: true }), postFwdEnd: () => postFwdWGSL(x, S, A, { last: true }), postBwd: () => postBwdWGSL(x, S, A, false, false, forceApart),
      postBwdEnd: () => postBwdWGSL(x, S, A, true), postBwdLr: () => postBwdWGSL(x, S, A, true, true),
    }).map(([k, make]) => [k + S + 'x' + A, make]))),
    lrPrep: () => lrPrepWGSL(), lrFinish: () => lrFinishWGSL(),
    lbfgsCheck: () => lbfgsWGSL('check', VERLET_SKIN), lbfgsStep: () => lbfgsWGSL('step', VERLET_SKIN),
    sculptBias: () => sculptBiasWGSL(),
    stageFrameMd: () => stageFrameWGSL(true), stageFrameOpt: () => stageFrameWGSL(false),
    ewaldStruct: () => ewaldStructWGSL(KE), ewaldForce: () => ewaldForceWGSL(KE),
    ...cellKernels(gc, lc),
  }, { optional: /^(pairForce0|postFwdTables)/ });   // else the other layers' kernels
  needPipes(['pairStarts', 'rowBwd', options.pairTables ? 'pairForce0' : 'pairForce']).catch(() => {});   // most systems'

  const uploadHalf = (a) => upload(device, asHalf(a, useF16));
  const lay = (li) => 'layers_' + li + '/';
  const po = postOffsets(d);
  const FE = F + NH;
  const transpose = (A, rows, cols) => {
    const T = new Float64Array(rows * cols);
    for (let r = 0; r < rows; r++) for (let c = 0; c < cols; c++) T[c * rows + r] = A[r * cols + c];
    return T;
  };
  // A [n][F] times 1 + the exchange block's we [FE][FE], to its outputs (x', u)
  const exchanged = (A, we) => {
    const n = A.length / F, out = new Float64Array(n * FE);
    for (let r = 0; r < n; r++) for (let k = 0; k < F; k++) {
      const v = A[r * F + k];
      out[r * FE + k] += v;
      for (let f = 0; f < FE; f++) out[r * FE + f] += v * we[k * FE + f];
    }
    return out;
  };
  let exchange;   // the last layer's
  const projections = (li) => ['Wq1', 'Wk1', 'Wv1', 'Wq2', 'Wk2'].map((n) => W.get(lay(li) + 'attention_block/' + n));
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
    // the block's second matrix and the exchange block's in one step; the last layer's exchange with the heads
    const last = li === L - 1, mat = (n) => W.get(lay(li) + n + '/kernel'), raw2 = mat('res_mlp_1_layer_2'), rawE = mat('exchange_block/mlp_layer_2');
    const b2 = getOr0(lay(li) + 'res_mlp_1_layer_2/bias', F), be = getOr0(lay(li) + 'exchange_block/mlp_layer_2/bias', FE);
    const wide = last ? F : FE;
    const w1 = evened(mat('res_mlp_1_layer_1'), F), w2 = evened(last ? raw2 : exchanged(raw2, rawE), wide), we = last ? null : evened(rawE, FE);
    const b2e = last ? b2 : exchanged(b2, rawE).map((v, f) => v + be[f]);
    if (last) exchange = { weT: transpose(rawE, FE, FE), be };
    for (const [arr, tr] of [[pf, false], [pt, true]]) {
      arr.set(tr ? transpose(w1, F, F) : w1, po.w1);
      inParts(arr, po.b1, getOr0(lay(li) + 'res_mlp_1_layer_1/bias', F));
      const w2M = tr ? transpose(w2, F, wide) : w2;
      arr.set(w2M, po.w2);
      inParts(arr, po.be, b2e);
      if (last) continue;
      const weM = tr ? transpose(we, FE, FE) : we;
      arr.set(weM, po.we);
      // the columns F + e, one after another
      let to = po.wet;
      for (let e = F; e < FE; e++) for (const A of tr ? [weM] : [w2M, weM]) for (let i = e; i < A.length; i += FE) arr[to++] = A[i];
    }
    // the next layer's projections: [5 NH G(in) G(out)] forward, transposed backward
    if (li + 1 < L) projections(li + 1).map((Wc) => evened(Wc, F, 1)).forEach((Wc, c) => {
      for (let h = 0; h < NH; h++)
        for (let i = 0; i < G; i++)
          for (let j = 0; j < G; j++) {
            pt[po.total + ((c * NH + h) * G + i) * G + j] = Wc[(h * G + i) * G + j];
            pf[po.total + ((c * NH + h) * G + j) * G + i] = Wc[(h * G + i) * G + j];
          }
    });
    layers.push({ attn, post: uploadHalf(pf), postT: uploadHalf(pt) });
  }

  // The radial filters, silu(basis w1 + c1) w2 + c2, as tables: per interval and filter the parabola in
  // u = 0 to 1 through its nodes' values with the mean of their second differences (no distance reaches
  // the first and last interval, where that is only rough), [intervals][filter]
  // [1, u, 256 u^2][F] ahead of the layer's other weights. (In float32 the nodes' rounding would show in the forces.)
  const basis = bernstein(rMax, tableIntervals, NB);
  const filters = layers.map(({ attn }, li) => {
    const table = new Float32Array(tableIntervals * 6 * F);
    const values = spherical[li].map(({ bias }, c) => {
      const [w1, c1, w2, c2] = ['1/kernel', '1/bias', '2/kernel', '2/bias'].map((k) => W.get(lay(li) + 'attention_block/radial_filter' + (c + 1) + '_layer_' + k));
      const v = product(product(basis, w1, NB).map((h, i) => silu(h + c1[i % HR])), w2, HR).map((h, i) => h + c2[i % F] + bias[i % F]), last = v.length - F;
      for (let s = 0, a = 0; s < tableIntervals; s++) for (let f = 0; f < F; f++, a++) {
        const b = a + F, curve = 0.25 * (v[a < F ? a : a - F] - v[a] - v[b] + v[b < last ? b + F : b]), o = (s * 6 + 3 * c) * F + f;
        table[o] = v[a];
        table[o + F] = v[b] - v[a] - curve;
        table[o + 2 * F] = 256 * curve;
      }
      return v;
    });
    device.queue.writeBuffer(attn, 0, asHalf(table, useF16));
    return values;
  });

  // the heads: their hidden layers side by side, the final kernels after them
  const HP = d.HP;
  const hw = new Float32Array((FE + 4) * HP), ht = new Float32Array((FE + 2) * HP), hb1 = new Float64Array(HP), hw2 = new Float64Array(HP);
  const hbias = [0, 0, 0, 0];
  {
    let off = 0;
    hid.forEach((h, k) => {
      // the head's first matrix with 1 + we ahead of it, as [n][FE], and be with its bias
      const raw = W.get(h + '/kernel'), n = hs[k], b1 = W.get(h + '/bias'), w2 = W.get(fin[k] + '/kernel');
      raw.forEach((v, i) => { b1[i % n] += exchange.be[Math.floor(i / n)] * v; });
      evened(exchanged(transpose(raw, F, n), exchange.weT), n, 1).forEach((v, i) => {
        const r = i % FE, c = off + Math.floor(i / FE);
        hw[r * HP + c] = v;
        ht[r < F ? c * F + r : (r + 2) * HP + c] = v;
      });
      for (let c = 0; c < hs[k]; c++) {
        hb1[off + c] = b1[c];
        hw2[off + c] = w2[c];
      }
      if (W.has(fin[k] + '/bias')) hbias[k] = W.get(fin[k] + '/bias')[0];
      off += hs[k];
    });
    inParts(hw, FE * HP, hb1);
    inParts(hw, (FE + 2) * HP, hw2);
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
    key, device, pipes, needPipes, d, W, L, F, NH, G, M, rc, layers, Wproj0: projections(0), filters0: filters[0], useF16, forceApart, gc, free: { ...free, pipes, needPipes },
    pbcCache: new Map(),
    heads: { hw: uploadHalf(hw), ht: uploadHalf(ht), bias: hbias },
    lambdas: { resid: W.get('resid_lambdas'), x0: W.get('x0_lambdas') },
    alphas: W.get('dispersion/alphas'), c6: W.get('dispersion/c6'),
    perElement: {
      scale: W.get('observables_0/atomic_scales'), offset: W.get('observables_0/energy_offset'),
      eq: W.get('observables_0/electrostatic_energy/partial_charges/Embed_0/embedding'),
      ea: W.get('observables_2/Embed_0/embedding'), ec: W.get('observables_3/Embed_0/embedding'),
    },
    destroy() {
      this.pairTable.destroy();
      this.free.table.destroy();
      this.heads.hw.destroy();
      this.heads.ht.destroy();
      for (const lay of this.layers) { lay.attn.destroy(); lay.post.destroy(); lay.postT.destroy(); }
      for (const entry of this.pbcCache.values()) entry.table?.destroy();
      this.pbcCache.clear();
    },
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
  const { F, NH, G, lambdas, Wproj0 } = model;
  const xe = x0.map((v) => lambdas.resid[0] * v + lambdas.x0[0] * v);
  const out = Wproj0.map((Wc, c) => {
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

// layer 0's scores by elements, sums over a head's features of q k times the radial filters: [zi zj]
// [interval][head][s1, s2] the cubics (1, u, u^2, u^3) in u = 0 to 1 through the four nodes around
function pairTables({ F, NH, G, filters0 }, [q1, k1, , q2, k2], NT) {
  const sets = filters0[0].length / F - 1, out = new Float32Array(NT * NT * sets * NH * 8);
  const qk = new Float64Array(F), v = new Float64Array(sets + 1);
  for (let zi = 0; zi < NT; zi++) for (let zj = 0; zj < NT; zj++) for (let c = 0; c < 2; c++) {
    for (let f = 0; f < F; f++) qk[f] = c ? q2[zi * F + f] * k2[zj * F + f] : q1[zi * F + f] * k1[zj * F + f];
    for (let h = 0; h < NH; h++) {
      for (let s = 0; s <= sets; s++) {
        let sum = 0;
        for (let f = h * G; f < (h + 1) * G; f++) sum += qk[f] * filters0[c][s * F + f];
        v[s] = sum;
      }
      for (let s = 0, o = 8 * ((zi * NT + zj) * sets * NH + h) + 4 * c; s < sets; s++, o += 8 * NH) {
        const p = v[Math.max(s - 1, 0)], a = v[s], b = v[s + 1], n = v[Math.min(s + 2, sets)];
        out[o] = a; out[o + 1] = b - p / 3 - a / 2 - n / 6; out[o + 2] = (p + b) / 2 - a; out[o + 3] = (n - p) / 6 + (a - b) / 2;
      }
    }
  }
  return out;
}

// a periodic system's cell: its vectors, their reciprocals, the volume, how near the closest faces are
// and the nearest image of a displacement
function parsePeriodicCell(rows, minHalfRequired) {
  if (!rows) return null;
  if (!Array.isArray(rows) || rows.length !== 3 || !rows.every((r) => Array.isArray(r) && r.length === 3 && r.every(Number.isFinite)))
    throw Error('Supply three finite lattice vectors in ångströms.');
  const cell = rows.map((r) => [...r]), { reciprocal: inv, volume: vol, cart, fractions } = lattice(cell);
  if (!(vol > 1e-6)) throw Error('The periodic cell must be three-dimensional and right-handed.');
  const spans = inv.map((v) => 1 / Math.hypot(...v)), minHalfSpan = 0.5 * Math.min(...spans);
  if (!(minHalfSpan > minHalfRequired)) throw Error('The periodic cell is narrower than twice the ' + minHalfRequired.toFixed(1) + ' Å cutoff.');
  const mic = (d) => { const image = cart(fractions(d).map(Math.round)); return d.map((v, k) => v - image[k]); };
  return { cell, inv, vol, spans, minHalfSpan, cart, fractions, mic, kind: cell.flat().every((v, k) => k % 4 === 0 || v === 0) ? 'box' : 'cell' };
}

// webgpu-kernels.mjs PbcState
function packPbcState({ cell, inv, vol }, scaleMin, barostat = null) {
  const f = new Float32Array(84);
  for (const at of [0, 40]) cell.forEach((v, k) => {
    f.set(v, at + 4 * k);
    f.set(v.map((x) => x - Math.fround(x)), at + 12 + 4 * k);
    f.set(inv[k], at + 24 + 4 * k);
  });
  f.set([1.0, 0.0, vol, 1.0], 36);
  const BAR_TO_EV_A3 = 6.241509074e-7;
  const KB_EV_K = 8.617333262e-5;
  const p0 = (barostat?.pressure_bar ?? 1) * BAR_TO_EV_A3;
  const kT = KB_EV_K * (barostat?.temperature_K ?? 300);
  const beta = (barostat?.compressibility_per_bar ?? 4.5e-5) / BAR_TO_EV_A3;
  const dtFs = barostat?.timestep_fs ?? 1;
  const tauFs = Math.max(50, barostat?.tau_p_fs ?? 1000);
  f.set([vol, p0, kT, (beta * dtFs) / tauFs], 76);
  f.set([scaleMin, 1.25, 0.0, barostat ? 1.0 : 0.0], 80);
  return f;
}

// the Ewald sum's k-vectors [kx ky kz weight]: symmetric bounds sized for maxCellScale so the
// spherical cutoff 0.5*(eta/maxCellScale)^2*k^2 <= 13.5 governs without box clipping under NPT.
function buildEwaldKvecs(pbc, eta, maxCellScale = 1) {
  const rec = pbc.inv.map((v) => v.map((x) => x * 2 * Math.PI));
  const etaEff = eta / maxCellScale, etaEff2 = etaEff * etaEff, kMax = Math.sqrt(27) / etaEff;
  const bound = pbc.cell.map((v) => Math.max(1, Math.ceil((Math.hypot(...v) * kMax) / (2 * Math.PI))));
  const out = [];
  for (let a = -bound[0]; a <= bound[0]; a++)
    for (let b = -bound[1]; b <= bound[1]; b++)
      for (let c = -bound[2]; c <= bound[2]; c++) {
        const lead = a || b || c;
        if (lead <= 0) continue;
        const k = [0, 1, 2].map((e) => a * rec[0][e] + b * rec[1][e] + c * rec[2][e]);
        if (0.5 * etaEff2 * (k[0] ** 2 + k[1] ** 2 + k[2] ** 2) <= 13.5) out.push(...k, 2);
      }
  return new Float32Array(out);
}

// What the kernels need of a periodic system: dispersion cut at 12 Å, as so3lr's calculator does, and the
// Ewald sum's pairs there too or, in a cell of more than two cutoffs, at half its narrowest span (as small
// as a barostat may make it). Across less than two cutoffs a pair has several images within reach, and
// the pairs' smearing is sharper: an atom's own images just past the cutoff leave out errors that add up.
const PERIODIC_CUTOFF = 12;
function periodicField(model, pbc, minCellScale) {
  const { device, W, free, gc, pbcCache } = model;
  const cap = pbc.minHalfSpan * minCellScale * 0.985, dcut = PERIODIC_CUTOFF;
  const rcLr = Math.max(dcut, Math.min(free.rcLr, minCellScale < 1 ? Math.floor(cap * 20) / 20 : cap));
  const across = pbc.spans.map((h) => { const s = (h * minCellScale) / rcLr; return s >= 2 ? 1 : s >= 1 ? 2 : 3; });
  const images = Math.max(...across) > 1 ? across : null;
  const cacheKey = rcLr.toFixed(6) + pbc.kind + images;
  if (!pbcCache.has(cacheKey)) {
    const field = farField(device, W, rcLr, { dstart: dcut - W.num('dispersion_damping'), dcut, eta: free.elec ? rcLr / (images ? 4.5 : 3.85) : 0, pbc: pbc.kind, images });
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
    for (const stale of model.device.so3lrStale.splice(0)) stale.then((m) => m !== model && m.destroy()).catch(() => {});
  }
  const minCellScale = evalOptions.barostat ? 0.92 : 1, maxCellScale = evalOptions.barostat ? 1.25 : 1;
  const pbc = parsePeriodicCell(evalOptions.cell, (model.rc + VERLET_SKIN * 0.52) / minCellScale);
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
  const lrParts = lrBlocks * n * (pbc ? 10 : 9), useLrSym = n >= 768 && !field.constants.images && 4 * lrParts <= device.limits.maxStorageBufferBindingSize;
  const kvecs = field.eta ? buildEwaldKvecs(pbc, field.eta, maxCellScale) : new Float32Array(0);
  const ewaldNk = kvecs.length >> 2;
  const wantPairs = options.pairTables && NT <= 16 && 32 * NT * NT * d.nodes * NH <= 64 << 20;
  // by atoms times features (measured in whole steps): the per-atom kernels' threads that share a sum and
  // atoms in a tile; the pairs in a workgroup of theirs and threads that share a sum
  const [, share, A, Q, T] = [[8000, 1024 / F, 1, 4, 4], [12000, 4, 1, 4, 4], [16000, 4, 1, 4, 1], [36000, 4, 2, 4, 1], [76000, 2, 2, 4, 1],
    [Infinity, 2, 4, 8, 1]].find(([most]) => n * F < most);
  const tile = share + 'x' + A, team = Q + 'x' + T;
  const rowsApart = share <= A || model.forceApart;
  const task = evalOptions.task;
  // what depends on the cell comes from its bundle: pair geometry, the long range, the integrator
  const ownNames = [...(useLrSym ? ['lrSym' + lrBlock, 'lrSum' + lrBlock] : ['lrSg4']), 'rows', 'pairs', 'assemble', ...(task === 'md' ? ['mdA', 'mdB', 'biasSpring'] : [])];
  const pairKernels = (from) => layers.flatMap((_, li) => (li < from ? [] : ['pairFwd' + team + '_' + li, 'pairBwd' + team + '_' + li]));
  const needModel = [
    ...(L > 2 || !wantPairs ? ['postFwd' + tile] : []), ...(wantPairs ? ['postFwdTables' + tile] : []), 'postFwdEnd' + tile, 'postBwd' + tile, ...(useLrSym ? ['lrPrep', 'lrFinish', 'postBwdEnd' + tile] : ['postBwdLr' + tile]),
    'pairStarts', ...(rowsApart ? ['rowBwd'] : []), ...pairKernels(wantPairs ? 1 : 0),
    wantPairs ? 'pairForce0' : 'pairForce',
    ...(task === 'md' ? ['stageFrameMd'] : task === 'relax' ? ['lbfgsCheck', 'lbfgsStep', 'stageFrameOpt'] : task === 'sculpt' ? ['lbfgsCheck', 'lbfgsStep', 'sculptBias'] : []),
    ...(ewaldNk > 0 ? ['ewaldStruct', 'ewaldForce'] : []),
  ];
  // Compile only the exact pipelines this system needs, overlapped with host setup & uploads.
  const pipesReady = Promise.all([model.needPipes(needModel), field.needPipes(ownNames)]);
  let x0 = embedTable(model, zu, counts, charge, unpaired);
  const initL0 = layer0Projections(model, x0, zu.length);
  let xe = initL0.xe;
  const p0 = initL0.out;
  const totalElectrons = z.reduce((acc, v) => acc + v, 0) - charge;
  // the elements' rows of a table, per atom in the engine's order
  const perAtom = (table, order = Array.from(elem.keys()), width = F) => {
    const a = new Float32Array(n * width);
    order.forEach((from, i) => a.set(table.subarray(elem[from] * width, (elem[from] + 1) * width), i * width));
    return a;
  };
  // layer 0 by element pairs: the per-element projections XE [NT 5F], per atom its row of element pairs
  // and its element (EL), and the pairs' tables (PT0)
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
    // the long range: positions, per-atom constants, charges and ratios, per-atom results (lrSg4WGSL),
    // and per-atom energy components [short_no_offset, zbl, elec, disp]
    POS: keep(zeros(device, n * 4)), PA: keep(upload(device, pa)), QA: keep(zeros(device, n * 4)),
    LRO: keep(zeros(device, n * 8)), EC: keep(zeros(device, n * 4)),
    LRP: keep(zeros(device, useLrSym ? lrParts : 8)),
    LU: constants([n, 0], [charge, 0]),
    // positions' low parts (POS holds the high ones), forces and energies, atomic numbers, the status
    // words (webgpu-kernels.mjs); for MD velocities (VF: a frame's), 1/m sqrt(kT/m) m, and the run's constants
    XL: keep(zeros(device, n * 4)), POS_REF: keep(zeros(device, n * 4)),
    FE: keep(zeros(device, n * 4)), ZB: keep(upload(device, Uint32Array.from(z))),
    ST: keep(zeros(device, 8)), V: keep(zeros(device, n * 4)), VF: keep(zeros(device, n * 4)), AM: keep(zeros(device, n * 4)),
    MU: constants(Array(8).fill(0)), VU: constants([0, 0, 0, 0]), BIAS: constants([0, 0], [0, 0, 0, 0, 0, 0]),
    // layer 0 by element pairs
    XE: keep(upload(device, XE)), EL: keep(upload(device, Uint32Array.from({ length: 2 * n }, (_, k) => (k % 2 ? elem[k >> 1] : elem[k >> 1] * NT)))),
    PT0: null,
    ...(pbc ? { PBCS: keep(upload(device, packPbcState(pbc, minCellScale))), VIR: keep(zeros(device, n)) } : {}),
    ...(ewaldNk > 0 ? {
      EU: constants([n, ewaldNk, 0, 0], [field.eta, charge]), KVEC: keep(upload(device, kvecs)), KSF: keep(zeros(device, 4 * ewaldNk)),
    } : {}),
  };
  let pairs;
  try {
    await pipesReady;
    pairs = wantPairs && Boolean(pipes['postFwdTables' + tile] && pipes.pairForce0);
    if (wantPairs && !pairs) await model.needPipes([...pairKernels(0), 'postFwd' + tile, 'pairForce']);
    buf.PT0 = keep(upload(device, pairs ? pairTables(model, p0, NT) : [0]));
  } catch (err) {
    for (const b of B) b.destroy();
    B.length = 0;
    throw err;
  }
  // per layer: what its attention takes (X: [N 5F] | [N M]), its block's output and what the backward needs
  // of it (SAVE: [N F] | [N sv]; layer 0's, by element pairs, ends with the elements' values [NT F] and
  // [N NT 2NH] of the backward, the last one's with the heads' hidden inputs [N HP]) and its inputs'
  // cotangents (G1: [N F] | [N M])
  const useEvCap = model.W.num('ln1') === 1 && model.W.num('rms_norm') === 1 && model.W.num('ln2') === 0;
  const evCap = (useEvCap && EV_CAP_THRESHOLDS[`${L},${F}`]) || { pre: Array(L).fill(0), post: Array(L).fill(0) };
  const per = layers.map((_, li) => ({
    X: li || !pairs ? keep(zeros(device, half * n * (5 * F + M))) : null, G1: keep(zeros(device, half * n * (F + M))),
    SAVE: keep(zeros(device, n * (F + sv.total) + (li === L - 1 ? n * d.HP : li || !pairs ? 0 : NT * (F + n * 2 * NH)))),
    U: constants([n, 0], [
      li < L - 1 ? model.lambdas.resid[li + 1] : 1,
      li < L - 1 ? model.lambdas.x0[li + 1] : 0,
      evCap.pre[li],
      evCap.post[li],
      EV_CAP_WIDTH,
      0,
    ]),
  }));
  const embed = (order) => {
    write(buf.XA, perAtom(xe, order));
    write(buf.XA, perAtom(x0, order), 4 * n * F);
    if (!pairs) write(per[0].X, asHalf(perAtom(XE, order, 5 * F), useF16));
  };
  embed();
  if (pairs) {
    for (let t = 0; t < NT; t++) write(per[0].SAVE, XE.subarray((t * 5 + 2) * F, (t * 5 + 3) * F), 4 * (n * (F + sv.total) + t * F));
  }
  // FE [n 4] | ST [8] | QA [n 4] | EC [n 4] (| VIR [n] under PBC): one read per evaluation
  const feRead = keep(device.createBuffer({ size: 48 * n + 32 + (pbc ? 4 * n : 0), usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST }));
  // the per-element energy offsets (float64, constant)
  let offsetSum = 0;
  for (let i = 0; i < n; i++) offsetSum += model.perElement.offset[z[i]];

  // the rows of width K, and room for np pairs and per layer from 1 (0 without its tables) their two
  // filters (TAB) and scores (S); without the headroom where a buffer of filters cannot hold it
  let K = 0, KV = 0, np = 0, R = null, steps = null, sculptBuf = null;
  let most = 0, count = 0;      // the most neighbours of an atom yet, and the pairs when last counted
  const rowWidth = (m, headroom) =>
    Math.min(Math.max(ROW_MULTIPLE, Math.ceil((Math.max(m, 1) * headroom) / ROW_MULTIPLE) * ROW_MULTIPLE),
      Math.max(ROW_MULTIPLE, Math.ceil((n - 1) / ROW_MULTIPLE) * ROW_MULTIPLE));
  const pairLimit = 64 * Math.floor(device.limits.maxStorageBufferBindingSize / (64 * 4 * half * F));
  const sizeRows = (m, pairCount, headroom = ROW_HEADROOM) => {
    if (pairCount > pairLimit) throw Error('Too many atom pairs for this GPU\'s buffers.');
    most = Math.max(most, m);
    count = pairCount || count;
    K = rowWidth(m, headroom);
    KV = Math.min(Math.max(ROW_MULTIPLE, Math.ceil(Math.max(n - 1, 1) / ROW_MULTIPLE) * ROW_MULTIPLE),
      Math.max(K + 32, Math.ceil((K * 1.9) / ROW_MULTIPLE) * ROW_MULTIPLE));
    for (const b of Object.values(R ?? {}).flat(2)) if (b) { b.destroy(); B.splice(B.indexOf(b), 1); }
    np = Math.min((n * K) / 2, 64 * Math.ceil((count * headroom) / 64 + 1), pairLimit);
    const perPair = (floats) => keep(zeros(device, np * floats));
    R = {
      IDX: keep(zeros(device, 2 * n * (K + 1))), IDX_V: keep(zeros(device, n * (KV + 1))), PL: keep(zeros(device, 2 * (np + 2))),
      GP: perPair(8), FP: perPair(4), Y: perPair(half * M), SG: perPair(half * (4 + M)),
      TAB: layers.map((_, li) => (li > 0 || !pairs ? [perPair(half * F), perPair(half * F)] : [])),
      S: layers.map((_, li) => (li > 0 || !pairs ? perPair(half * 10 * NH) : null)),
    };
    for (const { U } of per) write(U, new Uint32Array([K]), 4);
    write(buf.VU, new Uint32Array([n, K, KV, 0]));
    if (sculptBuf) sculptBuf.needsRows = true;
    steps = makeSteps();
  };
  // a kernel's dispatch. own: one that depends on the cell, from its bundle and with the extra buffers
  // under PBC.
  function run(name, buffers, dims = grid(1), from = pipes) { return step(device, from[name], buffers, dims); }
  const own = (name, buffers, dims, extra = [buf.PBCS]) => run(name, pbc ? [...buffers, ...extra] : buffers, dims, field.pipes);
  // the workgroups for n (or items) at t per workgroup
  const one = [1, 1];
  const grid = (t, items = n) => { const w = Math.ceil(items / t); return [Math.min(w, 65535), Math.ceil(w / 65535)]; };
  function makeSteps() {
    const { IDX, IDX_V, PL, GP, FP, Y, SG, TAB, S } = R;
    const atoms = grid(64), tiles = grid(A), pairwise = (t) => grid(t, np);
    const byTables = (li) => pairs && li === 0;
    // forward a layer's pairs and its post block, which starts with the sums over each atom's neighbours
    // and ends with the next layer's projections or the heads
    const f = layers.flatMap((_, li) => {
      const y = per[li], next = per[li + 1], of = byTables(li) ? 'Tables' : next ? '' : 'End';
      return [...(byTables(li) ? [] : [run('pairFwd' + team + '_' + li, [null, layers[li].attn, PL, GP, y.X, ...TAB[li], S[li]], pairwise(Q))]),
        run('postFwd' + of + tile, [y.U, li ? per[li - 1].SAVE : buf.XA, IDX, byTables(li) ? GP : null, layers[li].post, Y, byTables(li) ? buf.PT0 : S[li], y.SAVE,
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
      if (prev && rowsApart) b.push(run('rowBwd', [y.U, IDX, y.X, prev.SAVE, buf.GXA, buf.GEVA, y.G1, S[li], ...TAB[li]]));
      if (prev) b.push(run('postBwd' + tile, [prev.U, rowsApart ? buf.GXA : IDX, rowsApart ? buf.GEVA : y.X, prev.SAVE, layers[li - 1].postT, prev.G1, y.G1,
        ...(rowsApart ? [] : [S[li], ...TAB[li]])], tiles));
    }
    b.push(pairs ? run('pairForce0', [null, PL, GP, null, SG, FP, Y, buf.PT0, buf.EL, per[0].SAVE, per[0].G1], pairwise(64))
      : run('pairForce', [null, PL, GP, null, SG, FP], pairwise(64)));
    const ewald = ewaldNk > 0 ? [
      run('ewaldStruct', [buf.EU, buf.POS, buf.QA, buf.KVEC, buf.PBCS, buf.KSF], grid(4, ewaldNk)),
      run('ewaldForce', [buf.EU, buf.POS, buf.QA, buf.KVEC, buf.PBCS, buf.KSF, buf.LRO, buf.VIR], grid(4)),
    ] : [];
    const l = useLrSym ? [
      run('lrPrep', [buf.LU, buf.HO, buf.PA, buf.QA], one),
      own('lrSym' + lrBlock, [buf.LU, buf.POS, buf.QA, field.table, buf.LRP], grid(1, (lrBlocks * (lrBlocks + 1)) / 2)),
      run('lrSum' + lrBlock, [buf.LU, buf.LRP, buf.LRO, pbc ? buf.VIR : null, buf.EC], atoms, field.pipes),
      ...ewald,
      run('lrFinish', [buf.LU, buf.HO, buf.PA, buf.LRO, buf.GH], one),
    ] : [run('lrSg4', [buf.LU, buf.POS, buf.QA, field.table, buf.LRO, pbc && buf.PBCS, pbc && buf.VIR, buf.HO, buf.PA, buf.EC], grid(4), field.pipes), ...ewald];
    // the rows and pair geometry before the model, the force sums after it
    return [own('rows', [buf.VU, buf.POS, IDX_V, IDX, buf.ST, buf.POS_REF], atoms), run('pairStarts', [per[0].U, IDX, PL, buf.ST], one),
      own('pairs', [per[0].U, buf.POS, buf.XL, IDX, buf.ZB, model.pairTable, PL, GP, null, Y], grid(64, n * K)), ...f, ...l, ...b,
      run('assemble', [per[0].U, IDX, FP, pbc ? GP : null, buf.HO, buf.LRO, buf.PA, buf.FE, buf.ST, pbc ? buf.VIR : null, buf.EC], atoms, field.pipes)];
  }

  const FAULT_SAME = 'Two atoms occupy the same position.';
  // the GPU long range's charges, ratios and their cotangents (checks)
  const lrInfo = (ho, lro, qa) => {
    const of = (f) => Float64Array.from({ length: n }, (_, i) => f(4 * i, 8 * i));
    return { q: of((i) => qa[i]), a0: of((i, o) => qa[i + 1] / pa[o + 3]), c6: of((i, o) => qa[i + 1] / qa[i + 2] / pa[o + 4]), raw: of((i, o) => ho[i + 1] + pa[o]),
      gq: of((i, o) => lro[o + 2]), ga: of((i, o) => lro[o + 3] * pa[o + 3]), gc: of((i, o) => lro[o + 4] * pa[o + 4]) };
  };
  const readBack = async (b, floats) => new Float32Array(await readParts(device, [[b, 0, 4 * floats]]));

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
    if (pbc) pbc.inv.forEach((inv, k) => {
      const edge = pbc.cell[k];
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
    if (sculptBuf) { sculptBuf.onGpu = false; sculptBuf.needsRows = true; }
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
        ? pbc.mic([...x.subarray(3 * oi, 3 * oi + 3)])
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
  let busy = null, took = null;   // ms, the last evaluation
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
      const started = performance.now(), x = Float64Array.from(positions);
      if (!x.every(Number.isFinite)) throw Error('Non-finite coordinates.');
      if (debug) { if (perm) applyOrder(null); }
      else if (!perm && n >= 64) applyOrder(compactOrder(x));
      if (sculptBuf) { sculptBuf.onGpu = false; sculptBuf.needsRows = true; }
      if (pbc) write(buf.PBCS, packPbcState(pbc, minCellScale));
      putPositions(x, pbc ? [0, 0, 0] : centroid(x), Boolean(pbc));
      let energy = offsetSum, virial, energy_components;
      const forces = new Float64Array(3 * n);
      const partial_charges = new Float64Array(n), hirshfeld_ratios = new Float64Array(n);
      for (let sized = Boolean(R); ; sized = true) {   // the first one's rows only count: the most neighbours of an atom, the pairs
        if (!R) sizeRows(1, 1);
        clearStatus();
        submitSteps(device, sized ? steps : steps.slice(0, 1), (enc) => {
          enc.copyBufferToBuffer(buf.FE, 0, feRead, 0, 16 * n);
          enc.copyBufferToBuffer(buf.ST, 0, feRead, 16 * n, 32);
          enc.copyBufferToBuffer(buf.QA, 0, feRead, 16 * n + 32, 16 * n);
          enc.copyBufferToBuffer(buf.EC, 0, feRead, 32 * n + 32, 16 * n);
          if (pbc) enc.copyBufferToBuffer(buf.VIR, 0, feRead, 48 * n + 32, 4 * n);
        });
        await feRead.mapAsync(GPUMapMode.READ);
        if (device.so3lrFault) feRead.unmap();
        checkFault();
        const mapped = feRead.getMappedRange();
        const st = new Uint32Array(mapped, 16 * n, 8);
        const [widest, faults, , twice] = st;
        if (faults & 1) { feRead.unmap(); throw Error(FAULT_SAME); }
        if (!sized || faults & 2) { feRead.unmap(); sizeRows(widest, twice / 2, task === 'sculpt' ? MD_HEADROOM : ROW_HEADROOM); continue; }
        most = Math.max(most, widest);
        const fe = new Float32Array(mapped, 0, 4 * n);
        const qa = new Float32Array(mapped, 16 * n + 32, 4 * n);
        const ec = new Float32Array(mapped, 32 * n + 32, 4 * n);
        energy = offsetSum;
        let eShort = offsetSum, eZbl = 0, eElec = 0, eDisp = 0;
        for (let i = 0; i < n; i++) {
          const oi = at(i);
          energy += fe[4 * i + 3];
          eShort += ec[4 * i];
          eZbl += ec[4 * i + 1];
          eElec += ec[4 * i + 2];
          eDisp += ec[4 * i + 3];
          partial_charges[oi] = qa[4 * i];
          hirshfeld_ratios[oi] = qa[4 * i + 1] / pa[8 * oi + 3];
          for (let a = 0; a < 3; a++) forces[3 * oi + a] = fe[4 * i + a];
        }
        energy_components = { short: eShort, zbl: eZbl, elec: eElec, disp: eDisp };
        if (pbc) {
          const vr = new Float32Array(mapped, 48 * n + 32, n);
          let vsum = 0;
          for (let i = 0; i < n; i++) vsum += vr[i];
          virial = vsum;
        }
        feRead.unmap();
        break;
      }
      took = performance.now() - started;
      if (!debug) return {
        energy, forces, partial_charges, hirshfeld_ratios, energy_components,
        ...(pbc ? { virial, virial_pressure_bar: (-virial / (3 * pbc.vol)) * 1602176.634 } : {}),
      };
      // the energy's parts and the long range's inputs, read again (checks)
      const ho = await readBack(buf.HO, 4 * n), lro = await readBack(buf.LRO, 8 * n);
      const np = new Uint32Array((await readBack(R.PL, 2)).buffer)[0], gp = await readBack(R.GP, 8 * np);
      let eloc = 0, erep = 0, elr = 0;
      for (let i = 0; i < n; i++) {
        eloc += (ho[4 * i] + model.heads.bias[0]) * pa[8 * i + 5] + model.perElement.offset[z[i]];
        elr += lro[8 * i] + lro[8 * i + 1];
      }
      for (let p = 0; p < np; p++) erep += 2 * gp[8 * p + 7];
      return { energy, forces, partial_charges, hirshfeld_ratios, energy_components,
        parts: { e_loc: eloc, e_rep: erep, e_lr: elr }, ...lrInfo(ho, lro, await readBack(buf.QA, 4 * n)),
        K, read: (b, len) => readBack(b, len), buffers: { buf, per } };
    } finally {
      unlock();
    }
  };

  let curMultiplicity = unpaired + 1;
  // Mid-flight vertical Franck-Condon spin multiplicity change (isolated molecules only):
  // hot-recomputes embedTable -> layer0Projections -> XA/XE/PT0 without touching POS or V.
  const setSpinMultiplicity = (mult) => {
    if (pbc) return false;
    const m = Math.round(Number(mult));
    if (!Number.isInteger(m) || m < 1 || m > 11 || m - 1 > totalElectrons || ((totalElectrons - (m - 1)) & 1) !== 0) return false;
    if (m === curMultiplicity) return true;
    curMultiplicity = m;
    x0 = embedTable(model, zu, counts, charge, m - 1);
    const nextL0 = layer0Projections(model, x0, NT);
    xe = nextL0.xe;
    for (let t = 0; t < NT; t++) for (let c = 0; c < 5; c++) XE.set(nextL0.out[c].subarray(t * F, t * F + F), (t * 5 + c) * F);
    const order = Array.from({ length: n }, (_, i) => at(i));
    embed(order);
    if (pairs) {
      write(buf.XE, XE);
      write(buf.PT0, pairTables(model, nextL0.out, NT));
      for (let t = 0; t < NT; t++) write(per[0].SAVE, XE.subarray((t * 5 + 2) * F, (t * 5 + 3) * F), 4 * (n * (F + sv.total) + t * F));
    }
    return true;
  };

  // Many steps per submission, for md and optimize: per step the force evaluation, `after` (which ends
  // the step; each: also where no frame is kept) and `move` (to the next). Each submission takes about
  // target() ms of GPU work, two in flight. Read back: the frames kept (settings.record(step), and `to`) and
  // each submission's last step, for its status and, with no frame kept, a live preview. A frame is
  // POS | XL | (V) | FE | ST. A row that outgrows K (atoms crowding closer): nothing moves from that step
  // on (webgpu-kernels.mjs mdWGSL); wider rows, the same steps again. start(): writes the run's buffers,
  // gives after, move and each.
  const runSteps = async (settings, { velocities, first, to, moveFirst, target, maxPer, guess, kernels = [], start, onFrame, onProgress }) => {
    if (!R) await evaluate(settings.x);
    const unlock = await lock();
    const flight = [], pool = [], made = [];
    const mine = (b) => (made.push(b), b);     // for this run only
    const cancelled = () => Boolean(settings.isCancelled?.()), paused = () => Boolean(settings.isPaused?.());
    const checkCancel = () => { if (cancelled()) throw Object.assign(Error('Run cancelled.'), { cancelled: true }); };
    try {
      const keepName = velocities ? 'stageFrameMd' : 'stageFrameOpt';
      const ready = Promise.all([model.needPipes([keepName, ...kernels]), field.needPipes(velocities ? ['mdA', 'mdB', 'biasSpring'] : [])]);
      const x0 = Float64Array.from(settings.x);
      if (options.mdRows) sizeRows(options.mdRows, count, 1);
      else if (K < rowWidth(most, MD_HEADROOM) || np < Math.min((n * K) / 2, 64 * Math.ceil((count * MD_HEADROOM) / 64 + 1), pairLimit))
        sizeRows(most, count, MD_HEADROOM);
      if (n >= 64) applyOrder(compactOrder(x0));
      if (sculptBuf) { sculptBuf.onGpu = false; sculptBuf.needsRows = true; }
      const c = pbc ? pbc.cart(pbc.fractions(centroid(x0)).map(Math.round)) : centroid(x0);
      putPositions(x0, c);
      if (pbc) write(buf.PBCS, packPbcState(pbc, minCellScale, settings.barostat));
      clearStatus(settings.from ?? 0);
      await ready;
      checkCancel();
      const { after, move, bias = null, each = true, syncBias = null, syncLive = null, cleanup = null } = start(mine, { c });
      let lastCellScale = 1;
      const frameBytes = (velocities ? 96 : 80) * n + 32;
      const frameU = mine(upload(device, new Uint32Array([n, frameBytes >> 4]), UNIFORM)), frameMeta = mine(zeros(device, 4));
      let gpuStage = null, keepFrame = null;
      const unpack = (data, o) => {
        const part = (k) => new Float32Array(data, o + 16 * n * k, 4 * n), st = new Float32Array(data, o + frameBytes - 32, 8);
        const hi = part(0), lo = part(1), vv = velocities && part(2), fe = part(velocities ? 3 : 2);
        const qa = part(velocities ? 4 : 3), ec = part(velocities ? 5 : 4);
        const x = new Float64Array(3 * n), v = new Float64Array(3 * n), forces = new Float64Array(3 * n);
        const partial_charges = new Float64Array(n), hirshfeld_ratios = new Float64Array(n);
        const cellScale = pbc && velocities ? (st[5] + st[6] || 1) : 1;
        lastCellScale = cellScale;
        let energy = offsetSum, eShort = offsetSum, eZbl = 0, eElec = 0, eDisp = 0;
        for (let i = 0; i < n; i++) {
          const oi = at(i);
          energy += fe[4 * i + 3];
          eShort += ec[4 * i];
          eZbl += ec[4 * i + 1];
          eElec += ec[4 * i + 2];
          eDisp += ec[4 * i + 3];
          partial_charges[oi] = qa[4 * i];
          hirshfeld_ratios[oi] = qa[4 * i + 1] / pa[8 * oi + 3];
          for (let a = 0; a < 3; a++) {
            x[3 * oi + a] = hi[4 * i + a] + lo[4 * i + a] + c[a] * cellScale;
            forces[3 * oi + a] = fe[4 * i + a];
            if (vv) v[3 * oi + a] = vv[4 * i + a];
          }
        }
        if (!Number.isFinite(energy)) throw Error(FAULT_NAN);
        return {
          step: new Uint32Array(data, st.byteOffset, 3)[2], x, v, energy, forces, kinetic: st[3],
          partial_charges, hirshfeld_ratios,
          energy_components: { short: eShort, zbl: eZbl, elec: eElec, disp: eDisp },
          ...(pbc && velocities ? { cell: pbc.cell.map((v) => v.map((e) => e * cellScale)), pressure_bar: st[7] } : {}),
        };
      };
      const perStep = (ms) => Math.max(4, Math.min(maxPer, Math.round(target / ms)));
      let next = first, per = perStep(took ?? guess), rate = null, since = performance.now(), last = null;
      let widened = 0, shown = { step: settings.from ?? 0, x: null };
      let liveDirtyAt = 0;
      const offLive = settings.onLiveParamsChange?.(() => { liveDirtyAt = performance.now(); });
      const submit = () => {
        const pulling = Boolean(settings.getPull?.());
        const liveHot = performance.now() - liveDirtyAt < 400;
        const batchPer = (pulling || liveHot) ? Math.min(per, Math.max(4, Math.round(14 / (rate ?? took ?? guess)))) : per;
        syncBias?.(settings.getPull?.(), lastCellScale);
        syncLive?.(settings.getLiveParams?.());
        const b = { first: next, end: Math.min(to, next + batchPer - 1), frames: [] };
        for (let s = b.first; s <= b.end; s++) if (s > (settings.from ?? 0) && (s === to || settings.record(s))) b.frames.push(s);
        b.slots = b.frames.length + (b.frames.at(-1) === b.end ? 0 : 1);
        b.bytes = b.slots * frameBytes;
        if (!gpuStage || gpuStage.size < b.bytes) {
          gpuStage = mine(device.createBuffer({ size: b.bytes, usage: STORAGE() }));
          keepFrame = run(keepName, [frameU, buf.POS, buf.XL, buf.FE, buf.ST, gpuStage, frameMeta, velocities ? buf.VF : null, buf.QA, buf.EC], one);
        }
        const fits = pool.findIndex((stage) => stage.size >= b.bytes);
        b.stage = fits < 0 ? device.createBuffer({ size: b.bytes, usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST }) : pool.splice(fits, 1)[0];
        const enc = device.createCommandEncoder();
        enc.clearBuffer(frameMeta, 0, 16);
        const pass = enc.beginComputePass();
        if (moveFirst) { dispatch(pass, move); moveFirst = false; }
        for (let s = b.first, f = 0; s <= b.end; s++) {
          for (const item of steps) dispatch(pass, item);
          if (bias) dispatch(pass, bias);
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
      try {
      while (!last?.converged && (next <= to || flight.length)) {
        if (cancelled()) break;
        if (!flight.length && next <= to && paused()) {
          await settings.waitIfPaused(() => onProgress?.(shown.step, shown.x, true));
          if (cancelled()) break;
          since = performance.now();
        }
        const maxFlight = (settings.getPull?.() || (performance.now() - liveDirtyAt < 400)) ? 1 : 2;
        while (flight.length < maxFlight && next <= to && !paused() && !cancelled()) submit();
        if (!flight.length) continue;
        const b = flight.shift();
        const mapped = await b.mapped;
        const data = mapped ? b.stage.getMappedRange().slice(0, b.bytes) : null;
        if (mapped) b.stage.unmap();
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
          sizeRows(fault.most, 64 * (fault.bits >>> 8), MD_HEADROOM);
          write(buf.ST, new Uint32Array([0, 0]));
          write(buf.ST, new Uint32Array([1]), 16);
          next = fault.step;
        }
      }
      // stopped between two frames kept: the step last read back is one more
      if (cancelled() && shown.step > (last?.step ?? settings.from ?? 0)) onFrame(shown);
      checkCancel();
      return last && { ...last, msPerStep: rate, widened };
      } finally {
        offLive?.();
        cleanup?.();
      }
    } finally {
      if (flight.length) await Promise.allSettled(flight.map((q) => q.mapped));
      for (const b of [...flight.map((q) => q.stage), ...pool, ...made]) b.destroy();
      unlock();
    }
  };

  // Langevin BAOAB MD, as browser-simulation.mjs takes it step by step in float64. settings: x, v (Å and Å
  // per ASE time unit: step `from`'s positions and its velocities before its second half kick; at
  // from = 0 there is none, v are the starting velocities), mass (amu), thermal (sqrt(kT/m)), dt (ASE
  // time units), decay, noiseScale, seed, from, to, barostat, record(step), isPaused, isCancelled,
  // waitIfPaused. onFrame and the result: { step, x, v, energy, forces, kinetic, cell, pressure_bar }.
  // About 28 ms per submission with a live preview (35 a second), else 50 ms.
  const md = (settings, onFrame, onProgress) => runSteps(settings, {
    velocities: true, first: settings.from, to: settings.to, target: onProgress ? 28 : 50, maxPer: 2000, guess: 10, onFrame, onProgress,
    start(_mine, { c }) {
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
      write(buf.MU, uniform([n, settings.seed >>> 0, 0], [1.0, 0.5 * settings.dt, settings.decay, settings.noiseScale, 1 / massSum]));
      const baseTemp = Math.max(1, Number(settings.temperature ?? settings.barostat?.temperature_K ?? 300));
      const baseMult = unpaired + 1;
      const KB_EV_K = 8.617333262e-5;
      let curTemp = baseTemp;
      const syncLive = (lp) => {
        if (!lp) return;
        const nextTemp = Number.isFinite(lp.temperature) ? Math.max(1, Math.min(2000, lp.temperature)) : curTemp;
        if (nextTemp !== curTemp) {
          curTemp = nextTemp;
          write(buf.MU, new Float32Array([Math.sqrt(curTemp / baseTemp)]), 12);
          if (pbc && settings.barostat) {
            write(buf.PBCS, new Float32Array([KB_EV_K * curTemp]), 312);
          }
        }
        if (Number.isInteger(lp.multiplicity) && !pbc) {
          setSpinMultiplicity(lp.multiplicity);
        }
      };
      syncLive(settings.getLiveParams?.());
      let curScale = 1;
      const syncBias = (pullState, cellScale = curScale) => {
        curScale = cellScale || 1;
        if (!pullState || !Number.isInteger(pullState.atom) || pullState.atom < 0 || pullState.atom >= n || !Array.isArray(pullState.target)) {
          write(buf.BIAS, uniform([0, 0], [0, 0, 0, 0, 0, 0]));
          return;
        }
        const gpuAtom = perm ? perm.indexOf(pullState.atom) : pullState.atom;
        if (gpuAtom < 0) {
          write(buf.BIAS, uniform([0, 0], [0, 0, 0, 0, 0, 0]));
          return;
        }
        const k = Number.isFinite(pullState.k) ? Math.max(0, pullState.k) : 6.0;
        const fmax = Number.isFinite(pullState.fmax) ? Math.max(0.1, pullState.fmax) : 18.0;
        const damp = Number.isFinite(pullState.damp) ? Math.max(0.1, Math.min(1.0, pullState.damp)) : 0.92;
        const [tx, ty, tz] = pullState.target;
        write(buf.BIAS, uniform(
          [gpuAtom, 1],
          [k, fmax, tx - c[0] * curScale, ty - c[1] * curScale, tz - c[2] * curScale, damp],
        ));
      };
      syncBias(settings.getPull?.(), 1);
      const offBias = settings.onBiasChange?.((p) => syncBias(p, curScale));
      const state = [buf.MU, buf.POS, buf.XL, buf.V, buf.FE, buf.AM, buf.ST];
      return {
        bias: own('biasSpring', [buf.BIAS, buf.POS, buf.XL, buf.V, buf.FE, buf.ST], one),
        after: own('mdB', state.with(1, buf.VF).with(2, null), one, [buf.VIR, buf.PBCS]),
        move: own('mdA', [...state, buf.POS_REF], one),
        each: Boolean(settings.barostat),
        syncBias,
        syncLive,
        cleanup() {
          offBias?.();
          syncBias(null, 1);
          if (!pbc && curMultiplicity !== baseMult) setSpinMultiplicity(baseMult);
        },
      };
    },
  });

  // ASE's fixed-step L-BFGS (m = 20, H0 = 1/70, largest atom step 0.15 Å; the cell fixed). settings: x
  // and forces (step 0's), steps (at most), fmax (eV/Å), record(step), isPaused, isCancelled,
  // waitIfPaused. onFrame and the result: { step, x, energy, forces, converged }.
  const optimize = (settings, onFrame, onProgress) => runSteps(settings, {
    velocities: false, first: 1, to: settings.steps, moveFirst: true, target: onProgress ? 24 : 40, maxPer: n < 64 ? 16 : 32, guess: 5, kernels: ['lbfgsCheck', 'lbfgsStep'], onFrame, onProgress,
    start(mine) {
      write(buf.FE, Float32Array.from({ length: 4 * n }, (_, k) => ((k & 3) < 3 ? settings.forces[3 * at(k >> 2) + (k & 3)] : 0)));
      const U = mine(upload(device, uniform([n, 0], [settings.fmax * settings.fmax, 0]), UNIFORM)), state = [U, buf.FE, buf.ST];
      return {
        after: run('lbfgsCheck', state, one),
        move: run('lbfgsStep', [...state, buf.POS, buf.XL, buf.POS_REF, mine(zeros(device, 40 * n * 4)), mine(zeros(device, 800)), mine(zeros(device, 4))], one),
      };
    },
  });

  // On-GPU batched Neural Sculpting for isolated molecules: runs `steps` biased L-BFGS iterations
  // followed by 1 exact unbiased SO3LR force evaluation in ONE compute pass and ONE mapAsync read.
  const sculpt = async (opts) => {
    if (pbc) throw Error('Neural sculpting supports isolated (non-periodic) molecules.');
    if (!R) await evaluate(opts.x);
    const unlock = await lock();
    try {
      const xStart = Float64Array.from(opts.x);
      if (xStart.length !== 3 * n || !xStart.every(Number.isFinite)) throw Error('Non-finite coordinates.');
      const atom = opts.atom;
      if (!Number.isInteger(atom) || atom < 0 || atom >= n) throw Error('Invalid sculpt atom.');
      const target = opts.target;
      if (!Array.isArray(target) || target.length !== 3 || !target.every(Number.isFinite)) throw Error('Invalid sculpt target.');

      const ready = model.needPipes(['lbfgsCheck', 'lbfgsStep', 'sculptBias']);
      if (!perm && n >= 64) applyOrder(compactOrder(xStart));
      if (K < rowWidth(most, MD_HEADROOM) || np < Math.min((n * K) / 2, 64 * Math.ceil((count * MD_HEADROOM) / 64 + 1), pairLimit)) {
        sizeRows(most, count, MD_HEADROOM);
      }
      await ready;

      if (!sculptBuf) {
        const initFmax = Number.isFinite(opts.fmax) ? Math.max(1e-4, opts.fmax) : 0.04;
        const initFmax2 = initFmax * initFmax;
        const SCULPT_U = keep(device.createBuffer({ size: 96, usage: UNIFORM }));
        const OPT_U = constants([n, 0], [initFmax2, 0]);
        const SY = keep(zeros(device, 40 * n * 4));
        const DOTS = keep(zeros(device, 800));
        const AT = keep(zeros(device, 4));
        const SCULPT_READ = keep(device.createBuffer({ size: 80 * n + 32, usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST }));
        const optState = [OPT_U, buf.FE, buf.ST];
        sculptBuf = {
          SCULPT_U, OPT_U, SY, DOTS, AT, SCULPT_READ,
          c: centroid(xStart),
          onGpu: false,
          needsRows: true,
          fmax2: initFmax2,
          biasStep: run('sculptBias', [SCULPT_U, buf.POS, buf.XL, buf.FE, buf.ST], one),
          checkStep: run('lbfgsCheck', optState, one),
          moveStep: run('lbfgsStep', [...optState, buf.POS, buf.XL, buf.POS_REF, SY, DOTS, AT], one),
        };
      }

      const fmax = Number.isFinite(opts.fmax) ? Math.max(1e-4, opts.fmax) : 0.04;
      const fmax2 = fmax * fmax;
      if (sculptBuf.fmax2 !== fmax2) {
        sculptBuf.fmax2 = fmax2;
        write(sculptBuf.OPT_U, uniform([n, 0], [fmax2, 0]));
      }

      const kPull = Number.isFinite(opts.kPull) ? Math.max(0, opts.kPull) : 36.0;
      const fmaxPull = Number.isFinite(opts.fmaxPull) ? Math.max(0.1, opts.fmaxPull) : 60.0;
      const kAnchor = Number.isFinite(opts.kAnchor) ? Math.max(0, opts.kAnchor) : 0.4;
      const fmaxAnchor = Number.isFinite(opts.fmaxAnchor) ? Math.max(0.1, opts.fmaxAnchor) : 5.0;
      const numSteps = Math.max(1, Math.min(64, Math.round(opts.steps ?? 16)));

      const gpuAtom = perm ? perm.indexOf(atom) : atom;
      const rawAnchors = opts.anchors ?? [];
      const rawAnchorCoords = opts.anchorCoords ?? [];
      const validAnchors = [];
      for (let i = 0; i < rawAnchors.length && validAnchors.length < 3; i++) {
        const aIdx = rawAnchors[i], ac = rawAnchorCoords[i];
        if (!Number.isInteger(aIdx) || aIdx < 0 || aIdx >= n || aIdx === atom || !ac) continue;
        const gIdx = perm ? perm.indexOf(aIdx) : aIdx;
        if (gIdx < 0) continue;
        validAnchors.push([gIdx, ac]);
      }

      let forceUpload = Boolean(opts.resetCoords) || !sculptBuf.onGpu;
      for (let attempt = 0; attempt < 8; attempt++) {
        let rebuildRows = sculptBuf.needsRows;
        if (forceUpload) {
          sculptBuf.c = centroid(xStart);
          putPositions(xStart, sculptBuf.c);
          rebuildRows = true;
          sculptBuf.onGpu = true;
        }
        const c = sculptBuf.c;
        const suBuf = new ArrayBuffer(96);
        const suU32 = new Uint32Array(suBuf);
        const suF32 = new Float32Array(suBuf);
        suU32[0] = gpuAtom;
        suU32[1] = validAnchors[0]?.[0] ?? 0xffffffff;
        suU32[2] = validAnchors[1]?.[0] ?? 0xffffffff;
        suU32[3] = validAnchors[2]?.[0] ?? 0xffffffff;
        suF32[4] = kPull;
        suF32[5] = fmaxPull;
        suF32[6] = kAnchor;
        suF32[7] = fmaxAnchor;
        suF32[8] = target[0] - c[0];
        suF32[9] = target[1] - c[1];
        suF32[10] = target[2] - c[2];
        suF32[11] = validAnchors.length;
        for (let k = 0; k < 3; k++) {
          const ac = validAnchors[k]?.[1];
          suF32[12 + 4 * k] = ac ? ac[0] - c[0] : 0;
          suF32[13 + 4 * k] = ac ? ac[1] - c[1] : 0;
          suF32[14 + 4 * k] = ac ? ac[2] - c[2] : 0;
          suF32[15 + 4 * k] = 0;
        }
        write(sculptBuf.SCULPT_U, suBuf);
        write(buf.ST, new Uint32Array([0, 0, 0, 0, rebuildRows ? 1 : 0, 0x3f800000, 0, 0]));

        const enc = device.createCommandEncoder();
        enc.clearBuffer(sculptBuf.AT, 0, 16);
        const pass = enc.beginComputePass();
        for (let s = 0; s < numSteps; s++) {
          for (const item of steps) dispatch(pass, item);
          dispatch(pass, sculptBuf.biasStep);
          dispatch(pass, sculptBuf.checkStep);
          dispatch(pass, sculptBuf.moveStep);
        }
        // Final unbiased pass: steps never skip on ST[1] & 8, so FE, QA, EC hold exact unbiased values.
        for (const item of steps) dispatch(pass, item);
        pass.end();
        enc.copyBufferToBuffer(buf.POS, 0, sculptBuf.SCULPT_READ, 0, 16 * n);
        enc.copyBufferToBuffer(buf.XL, 0, sculptBuf.SCULPT_READ, 16 * n, 16 * n);
        enc.copyBufferToBuffer(buf.FE, 0, sculptBuf.SCULPT_READ, 32 * n, 16 * n);
        enc.copyBufferToBuffer(buf.QA, 0, sculptBuf.SCULPT_READ, 48 * n, 16 * n);
        enc.copyBufferToBuffer(buf.EC, 0, sculptBuf.SCULPT_READ, 64 * n, 16 * n);
        enc.copyBufferToBuffer(buf.ST, 0, sculptBuf.SCULPT_READ, 80 * n, 32);
        device.queue.submit([enc.finish()]);

        await sculptBuf.SCULPT_READ.mapAsync(GPUMapMode.READ);
        if (device.so3lrFault) sculptBuf.SCULPT_READ.unmap();
        checkFault();
        const mapped = sculptBuf.SCULPT_READ.getMappedRange();
        const st = new Uint32Array(mapped, 80 * n, 8);
        const [widest, faults] = st;
        if (faults & 2) {
          sculptBuf.SCULPT_READ.unmap();
          sizeRows(Math.max(most, widest), 64 * (faults >>> 8), MD_HEADROOM);
          forceUpload = true;
          continue;
        }
        if (faults & 1) {
          sculptBuf.SCULPT_READ.unmap();
          putPositions(xStart, sculptBuf.c);
          sculptBuf.needsRows = true;
          throw Error(FAULT_SAME);
        }
        if (faults & 4) {
          sculptBuf.SCULPT_READ.unmap();
          putPositions(xStart, sculptBuf.c);
          sculptBuf.needsRows = true;
          throw Error(FAULT_NAN);
        }

        most = Math.max(most, widest);
        sculptBuf.needsRows = false;
        const hi = new Float32Array(mapped, 0, 4 * n);
        const lo = new Float32Array(mapped, 16 * n, 4 * n);
        const fe = new Float32Array(mapped, 32 * n, 4 * n);
        const qa = new Float32Array(mapped, 48 * n, 4 * n);
        const ec = new Float32Array(mapped, 64 * n, 4 * n);
        const x = new Float64Array(3 * n), forces = new Float64Array(3 * n);
        const partial_charges = new Float64Array(n), hirshfeld_ratios = new Float64Array(n);
        let energy = offsetSum, eShort = offsetSum, eZbl = 0, eElec = 0, eDisp = 0;
        let ok = true;
        for (let i = 0; i < n; i++) {
          const oi = at(i);
          energy += fe[4 * i + 3];
          eShort += ec[4 * i];
          eZbl += ec[4 * i + 1];
          eElec += ec[4 * i + 2];
          eDisp += ec[4 * i + 3];
          partial_charges[oi] = qa[4 * i];
          hirshfeld_ratios[oi] = qa[4 * i + 1] / pa[8 * oi + 3];
          for (let a = 0; a < 3; a++) {
            const xv = hi[4 * i + a] + lo[4 * i + a] + c[a];
            const fv = fe[4 * i + a];
            if (!Number.isFinite(xv) || !Number.isFinite(fv)) ok = false;
            x[3 * oi + a] = xv;
            forces[3 * oi + a] = fv;
          }
        }
        const converged = (faults & 8) !== 0;
        sculptBuf.SCULPT_READ.unmap();
        if (!ok || !Number.isFinite(energy)) {
          putPositions(xStart, sculptBuf.c);
          sculptBuf.needsRows = true;
          throw Error(FAULT_NAN);
        }
        const oa = 3 * atom;
        const fpull_eV_A = Math.min(fmaxPull, kPull * Math.hypot(target[0] - x[oa], target[1] - x[oa + 1], target[2] - x[oa + 2]));
        return {
          x, energy, forces, partial_charges, hirshfeld_ratios,
          energy_components: { short: eShort, zbl: eZbl, elec: eElec, disp: eDisp },
          fpull_eV_A, converged,
        };
      }
      putPositions(xStart, sculptBuf.c);
      sculptBuf.needsRows = true;
      throw Error('The neighbour rows keep outgrowing their width.');
    } catch (err) {
      if (sculptBuf) { sculptBuf.onGpu = false; sculptBuf.needsRows = true; }
      throw err;
    } finally {
      unlock();
    }
  };

  evaluate.free = () => { for (const b of B) b.destroy(); B.length = 0; sculptBuf = null; };
  evaluate.md = md;
  evaluate.optimize = optimize;
  evaluate.sculpt = sculpt;
  evaluate.setSpinMultiplicity = setSpinMultiplicity;
  evaluate.model = model;
  return evaluate;
}
