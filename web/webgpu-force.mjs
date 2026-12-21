// SO3LR energies and forces on the GPU through WebGPU (Tauri S, M and L). Everything per atom and
// per pair runs in WGSL kernels (webgpu-kernels.mjs) in float32: the neighbour rows, the pair
// geometry and the short-range repulsion (positions as hi + lo float32 pairs), the model (its
// attention layers, their projections and post blocks, the heads; forward and backward), the charge
// equilibration and the long range (electrostatics and dispersion over all pairs within the
// long-range cutoff), and the per-atom forces and energies; here the energy's float64 sum. One
// submission per evaluation, one read of [N 4]. evaluate.md runs whole Langevin MD runs on the GPU,
// many steps per submission, reading back only the frames kept. options.geometry = 'js' makes the
// rows, geometry and force sums here in float64 (as before; options.lr = 'js' too: a check).
//
// The weights file is the CPU kernels' (browser-engine/export_weights.py); the tables the model
// needs are made from it when it loads: the radial filters' (on the GPU) and the long range's
// electrostatic pair function (here, float64). Free space only, as the other browser engines.
import {
  attn0BwdWGSL, attn0FwdWGSL, attn0PairBwdWGSL, attn0PairFwdWGSL, attnBwdWGSL, pairTablesWGSL, attnFwdLoWGSL, attnFwdWGSL, attnOffsets,
  headsBwd2DWGSL, headsBwdWGSL, headsFwd2DWGSL, headsFwdWGSL, postBwd2DWGSL, postBwd2x4WGSL, postBwd4x8WGSL, postBwdWGSL,
  postFwd2DWGSL, postFwd2x4WGSL, postFwd4x8WGSL, postFwdWGSL, harmonicsWGSL, lrFinishWGSL, lrPrepWGSL, lrSg4WGSL,
  lrSumWGSL, lrSymWGSL, lrTile8WGSL, lrWGSL, ewaldStructWGSL, ewaldForceWGSL,
  packPolyWGSL, postOffsets, projBwdWGSL, projFwdWGSL, saveOffsets, subgroupCheckWGSL, tablesWGSL, rowsWGSL, rowsCellWGSL,
  cellBoundWGSL, cellBoundVerletWGSL, cellCountWGSL, cellScanWGSL, cellScatterWGSL,
  rowsVerletWGSL, rowsCellVerletWGSL, pruneVerletWGSL, slotsWGSL, assembleWGSL, mdWGSL, lbfgsWGSL, stageFrameWGSL,
} from './webgpu-kernels.mjs';

// the radial filters' tables: 512 intervals (about 0.01 Å), stored as per-interval cubic polynomials
// for layers >= 1 (one row read per lookup) and Hermite nodes for layer 0 (pair tables / fallback).
const TABLE_INTERVALS = 512;
const PAIR_INTERVALS = 4096;
const GPU_PHI_INTERVALS = 1024;
const KE = 14.399645351950548, HARTREE = 27.211386024367243, BOHR = 0.5291772105638411;
const GAMMA = 0.944863062918464;
const GAMMA_FIT = [-0.00433008, 0.24428889, 0.04125273, -0.00078893];
// rows: room for 10 % more neighbours than the most an atom has (30 % in MD, where they are found
// on the GPU between reads), in multiples of the forward attention's 16-slot blocks
const ROW_HEADROOM = 1.1, MD_HEADROOM = 1.3, ROW_MULTIPLE = 16, VERLET_SKIN = 0.8;

// ---- the weights file (SO3LRW01, export_weights.py) -------------------------------------------
const WEIGHTS_CACHE = 'so3lr-weights-v1';
const WEIGHTS_REVALIDATE_MS = 3600_000;
const canUseWeightCache = () =>
  typeof caches !== 'undefined' &&
  typeof location !== 'undefined' &&
  location.protocol === 'https:' &&
  !['127.0.0.1', 'localhost', '[::1]'].includes(location.hostname);

async function decodeStream(response) {
  if (response.body && typeof DecompressionStream === 'function') {
    const reader = response.body.getReader();
    const { value: first, done } = await reader.read();
    if (done || !first?.byteLength) return new ArrayBuffer(0);
    let head = first;
    if (head.byteLength === 1) {
      const next = await reader.read();
      if (!next.done && next.value?.byteLength) {
        head = new Uint8Array(1 + next.value.byteLength);
        head[0] = first[0];
        head.set(next.value, 1);
      }
    }
    const stream = new ReadableStream({
      start(controller) { controller.enqueue(head); },
      async pull(controller) {
        const { value, done: d } = await reader.read();
        if (d) controller.close();
        else controller.enqueue(value);
      },
      cancel(reason) { return reader.cancel(reason); },
    });
    const isGzip = head.byteLength >= 2 && head[0] === 0x1f && head[1] === 0x8b;
    return new Response(isGzip ? stream.pipeThrough(new DecompressionStream('gzip')) : stream).arrayBuffer();
  }
  const bytes = await response.arrayBuffer();
  const header = new Uint8Array(bytes, 0, Math.min(2, bytes.byteLength));
  if (header[0] !== 0x1f || header[1] !== 0x8b) return bytes;
  const decoded = new Blob([bytes]).stream().pipeThrough(new DecompressionStream('gzip'));
  return new Response(decoded).arrayBuffer();
}

async function fetchBytes(url) {
  const key = typeof url === 'string' ? url : url.href;
  const useCache = canUseWeightCache();
  let cache = null;
  if (useCache) {
    try {
      cache = await caches.open(WEIGHTS_CACHE);
      const cached = await cache.match(key);
      if (cached) {
        const cachedAt = Number(cached.headers.get('X-SO3LR-Cached-At') || 0);
        if (cachedAt && Date.now() - cachedAt > WEIGHTS_REVALIDATE_MS && typeof navigator !== 'undefined' && navigator.onLine !== false) {
          const prevTag = cached.headers.get('X-SO3LR-ETag') || '';
          const prevMod = cached.headers.get('X-SO3LR-Last-Modified') || '';
          fetch(url, { method: 'HEAD' }).then((head) => {
            if (!head.ok) return;
            const nextTag = head.headers.get('ETag') || '';
            const nextMod = head.headers.get('Last-Modified') || '';
            if ((nextTag && prevTag && nextTag !== prevTag) || (nextMod && prevMod && nextMod !== prevMod)) {
              cache.delete(key).catch(() => {});
            }
          }).catch(() => {});
        }
        return cached.arrayBuffer();
      }
    } catch { cache = null; }
  }
  const response = await fetch(url);
  if (!response.ok) throw Error('Could not load the browser model (' + response.status + ').');
  const bytes = await decodeStream(response);
  if (cache && bytes.byteLength > 0) {
    const headers = {
      'Content-Type': 'application/octet-stream',
      'X-SO3LR-Cached-At': String(Date.now()),
    };
    const etag = response.headers.get('ETag');
    const lastMod = response.headers.get('Last-Modified');
    if (etag) headers['X-SO3LR-ETag'] = etag;
    if (lastMod) headers['X-SO3LR-Last-Modified'] = lastMod;
    cache.put(key, new Response(bytes.slice(0), { headers })).catch(() => {});
  }
  return bytes;
}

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

const _f32 = new Float32Array(1), _u32 = new Uint32Array(_f32.buffer);
function f32ToF16(src) {
  const out = new Uint16Array(src.length);
  for (let i = 0; i < src.length; i++) {
    _f32[0] = src[i];
    const x = _u32[0], sign = (x >>> 16) & 0x8000, exp = (x >>> 23) & 0xff;
    let mant = x & 0x7fffff;
    if (exp === 0xff) out[i] = sign | 0x7c00 | (mant ? 0x0200 | (mant >>> 13) : 0);
    else if (exp > 142) out[i] = sign | 0x7c00;
    else if (exp < 113) {
      if (exp < 102) out[i] = sign;
      else {
        mant |= 0x800000;
        const shift = 126 - exp, half = 1 << (shift - 1);
        let h = mant >>> shift;
        const rem = mant & ((1 << shift) - 1);
        if (rem > half || (rem === half && (h & 1))) h++;
        out[i] = sign | h;
      }
    } else {
      const e = exp - 112;
      let m = mant >>> 13;
      const rem = mant & 0x1fff;
      if (rem > 0x1000 || (rem === 0x1000 && (m & 1))) {
        if (++m === 0x400) { out[i] = sign | ((e + 1) << 10); continue; }
      }
      out[i] = sign | (e << 10) | m;
    }
  }
  return out;
}

function upload(device, data, usage = STORAGE()) {
  const f = data instanceof Float32Array || data instanceof Int32Array || data instanceof Uint32Array || data instanceof Uint16Array
    ? data : Float32Array.from(data);
  const b = device.createBuffer({ size: Math.max(16, Math.ceil(f.byteLength / 16) * 16), usage, mappedAtCreation: true });
  new Uint8Array(b.getMappedRange()).set(new Uint8Array(f.buffer, f.byteOffset, f.byteLength));
  b.unmap();
  return b;
}
const zeros = (device, floats) => device.createBuffer({ size: Math.max(16, Math.ceil((4 * floats) / 16) * 16), usage: STORAGE() });

// The adapter, if it serves the kernels: subgroups of 32 laid out as consecutive invocations, ten
// storage buffers per stage, the attention backward's workgroup memory. Else null with the reason.
export function webgpuDevice() {
  devicePromise ??= (async () => {
    if (typeof navigator === 'undefined' || !navigator.gpu) throw Error('WebGPU is not available.');
    const adapter = await navigator.gpu.requestAdapter({ powerPreference: 'high-performance' });
    if (!adapter) throw Error('No WebGPU adapter.');
    if (!adapter.features.has('subgroups')) throw Error('The GPU has no WebGPU subgroups.');
    const lim = adapter.limits;
    if (lim.maxStorageBuffersPerShaderStage < 10) throw Error('Too few storage buffers per shader stage.');
    if (lim.maxComputeWorkgroupStorageSize < 24576) throw Error('Too little workgroup memory.');
    const wantF16 = adapter.features.has('shader-f16');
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
// if they differ) or 'f64' (float64 here). lr: the long range on the GPU ('gpu') or here ('js').
// geometry: the rows, pair geometry and force sums on the GPU ('gpu') or here ('js', float64).
// mdRows: the rows' width an MD run starts with (0: from the most neighbours seen; else a check of
// the widening when they outgrow it).
// filterStore: the most bytes per layer for the slots' filters kept from the forward for the
// backward, from layer 1 (packed f16 pairs; 384 MB: Tauri M to ~7,000 atoms, L to ~4,500);
// larger runs recompute them. pairTables: layer 0 by element pairs (up to 16 elements and 64 MB
// of tables, 15 elements with Tauri L; false: the general layer-0 kernels, a check). f16: use
// native f16 weights/buffers and attention ALU (with f32 accumulators in post/heads) when
// shader-f16 is available (false: pure f32).
export const options = { tables: 'gpu', lr: 'gpu', geometry: 'gpu', mdRows: 0, filterStore: 384 << 20, pairTables: true, f16: true, stageFrame: true };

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
    fetchBytes(new URL('./browser-engine/so3lr-tauri-' + key + '.bin.gz', import.meta.url)),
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
  // the attention kernels take a block of PB slots at a time, as four-slot vectors: 8, or 4 in a
  // kernel that needs more workgroup memory than the device has with 8 (Tauri L's backward: about
  // 30 KB). Their backward forms per slot and head (PB x NH threads) the spherical
  // filters' inputs and, in the next subgroups, the harmonic score cotangents; its hidden-layer
  // cotangent gives each of the F threads one of the two filters' SH hidden units and half of F
  // (F = 4 SH)
  const PB = 8;
  if (G !== 32 || F !== NH * G || F > 256 || F !== 4 * SH || degrees.length !== NH || 2 * PB * NH > F ||
      M > F || Math.max(...degrees) > 4 || L < 2)
    throw Error('The WebGPU kernels take the SO3LR Tauri widths only (128 or 256 features, heads of 32).');
  if (F === 256 && !device.so3lrWide) throw Error('The GPU lays out subgroups of 256 threads other than the kernels assume.');
  const useF16 = Boolean(options.f16 && device.so3lrF16);
  const rc = W.num('cutoff'), rcLr = W.num('long_range_cutoff');
  const rMax = 1.05 * rc;
  const tableIntervals = useF16 ? 256 : TABLE_INTERVALS;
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
    F, NH, G, M, SH, PB, nodes, spacing, spacing64: rMax / tableIntervals, rc, md, yc, NB, HR, cdeg,
    HE: hs[0], HQ: hs[1], HA: hs[2], HC: hs[3], HP: hs[0] + hs[1] + hs[2] + hs[3],
  };
  // Prepare long-range and geometry shader constants upfront so all model, LR, and geometry
  // pipelines compile in a single overlapped parallel batch while CPU weight prep & tablesGPU run.
  const sigma = W.num('electrostatic_energy_scale');
  const elec = sigma !== 0, disp = W.num('dispersion_energy_scale') !== 0;
  const rTab = rcLr;
  let _phiHost = null;
  const phiGpu = phiTable(rcLr, elec ? sigma : 1, GPU_PHI_INTERVALS, rTab);
  const fs = W.num('fine_structure') ** (-4 / 21), gsc = W.num('dispersion_energy_scale');
  const dstart = rcLr - W.num('dispersion_damping');
  const phiNodes = new Float32Array(4 * GPU_PHI_INTERVALS);
  const hp = phiGpu.spacing;
  for (let i = 0; i < GPU_PHI_INTERVALS; i++) {
    const f0 = phiGpu.phi[i], df = phiGpu.phi[i + 1] - f0, hd0 = hp * phiGpu.dphi[i], hd1 = hp * phiGpu.dphi[i + 1];
    phiNodes.set([f0, hd0, 3 * df - 2 * hd0 - hd1, -2 * df + hd0 + hd1], 4 * i);
  }
  const dcut = useF16 && rcLr > 20 ? 20 : rcLr;
  const dstartEff = useF16 && rcLr > 20 ? Math.min(dstart, 17) : dstart;
  const rPureMin = elec && sigma > 0 ? 4.2 * sigma : 1e30;
  const rPureMax = 0.45 * rcLr;
  const lc = {
    ke: KE, hartree: HARTREE, bohr: BOHR, rcLr, rTab, phs: phiGpu.spacing, intervals: GPU_PHI_INTERVALS, dstart, dcut, dstartEff,
    fs, gsc, gamma: GAMMA_FIT, elec, disp, pureCoul: elec && sigma > 0 && rPureMin < rPureMax, rPureMin, rPureMax,
  };
  const sa = W.shape('nlh/a');
  const zm = sa[0], nk = sa[2], ps = Math.ceil((1 + 2 * nk) / 4) * 4;
  const gc = { rc, skin: VERLET_SKIN, invNc: Math.fround(1 / W.num('avg_num_neighbors')), w0: W.num('pair_floor_width'), ke: KE, nk, zm, ps,
    sgs: d.M + 2 };

  const pipes = {};
  const pipePending = new Map();
  const attnBlocks = {
    attnFwd: [16, 8, 4], attnFwdS: [16, 8, 4], attnFwdHi: [16, 8, 4],
    attnBwd: [8, 4], attnBwdS: [8, 4], attnBwd1: [8, 4], attnBwdS1: [8, 4],
    attnBwdSym: [8, 4], attnBwdSym1: [8, 4],
  };
  const optional = new Set(['pairTables', 'attn0PairFwd', 'attn0PairBwd']);   // else the general layer-0 kernels
  const canHeadsFwd2D = d.HP % 128 === 0 && d.HE % 4 === 0 && d.HQ % 4 === 0 && d.HA % 4 === 0 && d.HC % 4 === 0;
  const canHeadsBwd2D = d.HP % 4 === 0;
  const multiMid = L > 2;
  const modelSpecs = {
    attnFwd: (x) => attnFwdWGSL({ ...x, f16: useF16 }),
    ...(multiMid ? { attnBwd: (x) => attnBwdWGSL({ ...x, f16: useF16 }) } : {}),
    attnBwd1: (x) => attnBwdWGSL({ ...x, firstBwd: true, f16: useF16 }),
    ...(!useF16 ? {
      attnFwdS: (x) => attnFwdWGSL({ ...x, store: true, f16: false }),
      ...(multiMid ? { attnBwdS: (x) => attnBwdWGSL({ ...x, store: true, f16: false }) } : {}),
      attnBwdS1: (x) => attnBwdWGSL({ ...x, store: true, firstBwd: true, f16: false }),
      postFwd2D4: (x) => postFwd2DWGSL({ ...x, f16: false }, 4),
      postBwd2D4: (x) => postBwd2DWGSL({ ...x, f16: false }, 4),
    } : {
      attnFwdHi: (x) => attnFwdWGSL({ ...x, store: true, f16: true, symHi: true }),
      attnFwdLo: (x) => attnFwdLoWGSL({ ...x, f16: true }),
      ...(multiMid ? { attnBwdSym: (x) => attnBwdWGSL({ ...x, store: true, f16: true, sym: true }) } : {}),
      attnBwdSym1: (x) => attnBwdWGSL({ ...x, store: true, firstBwd: true, f16: true, sym: true }),
      projBwdSym: (x) => projBwdWGSL({ ...x, f16: true, sym: true }),
      projBwdSym4: (x) => projBwdWGSL({ ...x, f16: true, sym: true }, 4),
    }),
    projFwd: (x) => projFwdWGSL({ ...x, f16: useF16 }), projBwd: (x) => projBwdWGSL({ ...x, f16: useF16 }),
    projFwd4: (x) => projFwdWGSL({ ...x, f16: useF16 }, 4), projBwd4: (x) => projBwdWGSL({ ...x, f16: useF16 }, 4),
    postFwd: (x) => postFwdWGSL({ ...x, f16: useF16 }), postBwd: (x) => postBwdWGSL({ ...x, f16: useF16 }),
    postFwd2D1: (x) => postFwd2DWGSL({ ...x, f16: useF16 }, 1), postBwd2D1: (x) => postBwd2DWGSL({ ...x, f16: useF16 }, 1),
    postFwd2x4: (x) => postFwd2x4WGSL({ ...x, f16: useF16 }), postBwd2x4: (x) => postBwd2x4WGSL({ ...x, f16: useF16 }),
    postFwd4x8: (x) => postFwd4x8WGSL({ ...x, f16: useF16 }), postBwd4x8: (x) => postBwd4x8WGSL({ ...x, f16: useF16 }),
    headsFwd: headsFwdWGSL, headsBwd: headsBwdWGSL,
    ...(canHeadsFwd2D ? { headsFwd2D1: (x) => headsFwd2DWGSL({ ...x, f16: useF16 }, 1), headsFwd2D2: (x) => headsFwd2DWGSL({ ...x, f16: useF16 }, 2) } : {}),
    ...(canHeadsBwd2D ? {
      headsBwd2D1: (x) => headsBwd2DWGSL({ ...x, f16: useF16 }, 1), headsBwd2D2: (x) => headsBwd2DWGSL({ ...x, f16: useF16 }, 2),
      headsBwd2D4: (x) => headsBwd2DWGSL({ ...x, f16: useF16 }, 4),
    } : {}),
    harmonics: (x) => harmonicsWGSL({ ...x, f16: useF16 }), attn0Fwd: attn0FwdWGSL, attn0Bwd: (x) => attn0BwdWGSL({ ...x, f16: useF16 }),
    pairTables: pairTablesWGSL, attn0PairFwd: attn0PairFwdWGSL, attn0PairBwd: (x) => attn0PairBwdWGSL({ ...x, f16: useF16 }),
  };
  const lrSpecs = {
    lrPrep: () => lrPrepWGSL(lc), lr: () => lrWGSL(lc), lrSg4: () => lrSg4WGSL(lc),
    lrTile8: () => lrTile8WGSL(lc), lrSym: () => lrSymWGSL(lc), lrSum: () => lrSumWGSL(lc), lrFinish: () => lrFinishWGSL(lc),
  };
  const geomSpecs = {
    rows: () => rowsWGSL(gc), rowsCell: () => rowsCellWGSL(gc),
    rowsVerlet: () => rowsVerletWGSL(gc), rowsCellVerlet: () => rowsCellVerletWGSL(gc), pruneVerlet: () => pruneVerletWGSL(gc),
    cellBound: () => cellBoundWGSL(), cellBoundVerlet: () => cellBoundVerletWGSL(),
    cellCount: () => cellCountWGSL(), cellScan: () => cellScanWGSL(), cellScatter: () => cellScatterWGSL(),
    slots: () => slotsWGSL(gc), assemble: () => assembleWGSL(), mdA: () => mdWGSL('A', VERLET_SKIN), mdB: () => mdWGSL('B', VERLET_SKIN),
    lbfgsCheck: () => lbfgsWGSL('check', VERLET_SKIN), lbfgsStep: () => lbfgsWGSL('step', VERLET_SKIN),
    stageFrameMd: () => stageFrameWGSL(true), stageFrameOpt: () => stageFrameWGSL(false),
    ewaldStruct: () => ewaldStructWGSL(KE), ewaldForce: () => ewaldForceWGSL(KE),
  };
  const compileNamed = (name) => {
    if (pipes[name]) return Promise.resolve(pipes[name]);
    if (pipePending.has(name)) return pipePending.get(name);
    let task;
    if (name in modelSpecs) {
      const src = modelSpecs[name];
      const pbs = attnBlocks[name];
      task = pbs ? (async () => {
        let lastErr;
        for (const pb of pbs) {
          try {
            return await compile(device, src({ ...d, PB: pb }), pb === pbs[0] ? name : `${name} (${pb} slots per block)`);
          } catch (e) { lastErr = e; }
        }
        throw lastErr;
      })() : compile(device, src(d), name);
    } else if (name in lrSpecs) {
      task = compile(device, lrSpecs[name](), name);
    } else if (name in geomSpecs) {
      task = compile(device, geomSpecs[name](), name);
    } else {
      return Promise.resolve(null);
    }
    const p = task.then((pipe) => {
      if (pipe) pipes[name] = pipe;
      return pipe;
    }, (err) => {
      if (optional.has(name)) return null;
      pipePending.delete(name);
      throw err;
    });
    pipePending.set(name, p);
    return p;
  };
  const needPipes = (names) => Promise.all([...new Set(names)].map(compileNamed));
  // Compile only the two radial-table shaders synchronously; start universal core shaders
  // in the background right after so tablesGPU() never contends with unused size regimes.
  const tablesReady = Promise.all([
    compile(device, tablesWGSL(d), 'tables').then((p) => { pipes.tables = p; }),
    compile(device, packPolyWGSL({ ...d, f16: useF16 }), 'packPoly').then((p) => { pipes.packPoly = p; }),
  ]);
  tablesReady.then(() => {
    const core = ['harmonics', 'lrPrep', 'lrFinish'];
    if (options.pairTables) core.push('pairTables', 'attn0PairFwd', 'attn0PairBwd');
    if (useF16 && options.filterStore > 0) core.push('attnFwdHi', 'attnFwdLo', 'attnBwdSym1', ...(multiMid ? ['attnBwdSym'] : []));
    needPipes(core).catch(() => {});
  }, () => {});

  const lay = (li) => 'layers_' + li + '/';
  const ao = attnOffsets(d), po = postOffsets(d);
  const FE = F + NH;
  const transpose = (A, rows, cols) => {
    const T = new Float64Array(rows * cols);
    for (let r = 0; r < rows; r++) for (let c = 0; c < cols; c++) T[c * rows + r] = A[r * cols + c];
    return T;
  };
  const layers = [];
  for (let li = 0; li < L; li++) {
    const p = lay(li) + 'attention_block/';
    const aw = new Float32Array(ao.total);
    for (const c of [1, 2]) {
      const s = p + 'spherical_filter' + c;
      aw.set(W.get(s + '_layer_1/kernel'), ao['wa' + c]);
      aw.set(W.get(s + '_layer_1/bias'), ao['ba' + c]);
      const wb = W.get(s + '_layer_2/kernel');
      aw.set(wb, ao['wb' + c]);
      aw.set(W.get(s + '_layer_2/bias'), ao['bb' + c]);
      if (useF16) {
        // 2x8 unrolled coalesced vec4<f16> layout [F / 8, 2 * SH, 4] for attention backward pull
        for (let iter2 = 0; iter2 < d.F / 8; iter2++)
          for (let sh2 = 0; sh2 < 2 * d.SH; sh2++) {
            const hp = sh2 >> 2, kl = sh2 & 3;
            const ff0 = (iter2 * 2) * 4 + kl, ff1 = (iter2 * 2 + 1) * 4 + kl;
            const dst = ao['wbt' + c] + (iter2 * 2 * d.SH + sh2) * 4;
            aw[dst] = wb[hp * 2 * d.F + ff0];
            aw[dst + 1] = wb[(hp * 2 + 1) * d.F + ff0];
            aw[dst + 2] = wb[hp * 2 * d.F + ff1];
            aw[dst + 3] = wb[(hp * 2 + 1) * d.F + ff1];
          }
      } else if (d.F === 256) {
        // 2x8 coalesced vec2 layout [F / 4, 2 * SH, 2] for attention backward pull
        for (let iter = 0; iter < d.F / 4; iter++)
          for (let sh2 = 0; sh2 < 2 * d.SH; sh2++) {
            const hp = sh2 >> 2, kl = sh2 & 3, ff = iter * 4 + kl;
            const dst = ao['wbt' + c] + (iter * 2 * d.SH + sh2) * 2;
            aw[dst] = wb[hp * 2 * d.F + ff];
            aw[dst + 1] = wb[(hp * 2 + 1) * d.F + ff];
          }
      } else {
        for (let u = 0; u < d.SH; u++) for (let f = 0; f < d.F; f++) aw[ao['wbt' + c] + f * d.SH + u] = wb[u * d.F + f];
      }
    }
    aw.set(cdeg, ao.cdeg);
    const pf = new Float32Array(po.total), pt = new Float32Array(po.total);
    const getOr0 = (n, size) => (W.has(n) ? W.get(n) : new Float64Array(size));
    const w1 = W.get(lay(li) + 'res_mlp_1_layer_1/kernel'), w2 = W.get(lay(li) + 'res_mlp_1_layer_2/kernel');
    const we = W.get(lay(li) + 'exchange_block/mlp_layer_2/kernel');
    for (const [arr, tr] of [[pf, false], [pt, true]]) {
      arr.set(tr ? transpose(w1, F, F) : w1, po.w1);
      arr.set(getOr0(lay(li) + 'res_mlp_1_layer_1/bias', F), po.b1);
      arr.set(tr ? transpose(w2, F, F) : w2, po.w2);
      arr.set(getOr0(lay(li) + 'res_mlp_1_layer_2/bias', F), po.b2);
      const weM = tr ? transpose(we, FE, FE) : we;
      arr.set(weM, po.we);
      arr.set(getOr0(lay(li) + 'exchange_block/mlp_layer_2/bias', FE), po.be);
      arr.set(cdeg, po.cdeg);
      for (let e = 0; e < NH; e++) for (let k = 0; k < FE; k++) arr[po.wet + e * FE + k] = weM[k * FE + F + e];
    }
    const proj = ['Wq1', 'Wk1', 'Wv1', 'Wq2', 'Wk2'].map((n) => W.get(p + n));
    const pw = new Float32Array(5 * F * G), pwt = new Float32Array(5 * F * G);
    proj.forEach((Wc, c) => {
      for (let h = 0; h < NH; h++)
        for (let i = 0; i < G; i++)
          for (let j = 0; j < G; j++) {
            const v = Wc[(h * G + i) * G + j];
            pw[((c * NH + h) * G + i) * G + j] = v;
            pwt[((c * NH + h) * G + j) * G + i] = v;
          }
    });
    let attnBuf;
    if (li > 0 && useF16) {
      const otab16 = Math.ceil(ao.total / 8) * 8;
      const awPad = new Uint16Array(otab16 + (nodes - 1) * 8 * F);
      awPad.set(f32ToF16(aw), 0);
      attnBuf = upload(device, awPad);
    } else attnBuf = upload(device, aw);
    layers.push({
      attn: attnBuf, attnBwd: attnBuf,
      post: upload(device, pf), postT: upload(device, pt),
      post16: useF16 ? upload(device, f32ToF16(pf)) : null,
      postT16: useF16 ? upload(device, f32ToF16(pt)) : null,
      proj: upload(device, pw), projT: upload(device, pwt),
      tab: zeros(device, li === 0 ? nodes * 4 * F : (nodes - 1) * (useF16 ? 4 : 8) * F), Wproj: proj,
    });
  }

  // the radial filters' tables, on the GPU from the float64 basis (or here in float64)
  const { basis, dbasis } = bernstein(rMax, tableIntervals, NB);
  // layer 0's equivariant features are zero, so its spherical filters' inputs are too and each filter
  // is a constant per feature, bb + silu(ba) wb: added here to its radial filter's last bias (the
  // layer-0 attention kernels take the table alone), rounded to float32 as the weights are (the GPU
  // builds the tables from float32 weights)
  const sphere0 = [1, 2].map((c) => {
    const s = lay(0) + 'attention_block/spherical_filter' + c;
    const ba = W.get(s + '_layer_1/bias'), wb = W.get(s + '_layer_2/kernel'), k = W.get(s + '_layer_2/bias');
    for (let u = 0; u < SH; u++) {
      const hv = silu(ba[u]);
      for (let f = 0; f < F; f++) k[f] += hv * wb[u * F + f];
    }
    return k;
  });
  const filterCache = new Map();
  const filter = (li, c) => {
    const fk = (li << 1) | c;
    if (filterCache.has(fk)) return filterCache.get(fk);
    const p = lay(li) + 'attention_block/radial_filter' + (c + 1);
    const c2 = W.get(p + '_layer_2/bias');
    if (li === 0) c2.forEach((v, f) => { c2[f] = Math.fround(v + sphere0[c][f]); });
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
      if (li === 0) {
        const tab = new Float32Array(nodes * 4 * F);
        for (let c = 0; c < 2; c++) {
          const fw = filter(li, c);
          for (let s = 0; s < nodes; s++) {
            const [v, dv] = nodeF64(fw, s);
            tab.set(v, (s * 4 + 2 * c) * F);
            tab.set(dv, (s * 4 + 2 * c + 1) * F);
          }
        }
        device.queue.writeBuffer(layers[li].tab, 0, tab);
      } else {
        const tab = new Float32Array((nodes - 1) * 8 * F);
        for (let c = 0; c < 2; c++) {
          const fw = filter(li, c);
          let prev = nodeF64(fw, 0);
          for (let s = 0; s < nodes - 1; s++) {
            const next = nodeF64(fw, s + 1);
            const [f0, d0] = prev, [f1, d1] = next;
            for (let f = 0; f < F; f++) {
              const df = f1[f] - f0[f], hd0 = h * d0[f], hd1 = h * d1[f];
              const c2 = 3 * df - 2 * hd0 - hd1, c3 = -2 * df + hd0 + hd1;
              const dst = ((s * F + f) * 2 + c) * 4;
              tab[dst] = f0[f];
              tab[dst + 1] = hd0;
              tab[dst + 2] = useF16 ? c2 * 256 : c2;
              tab[dst + 3] = useF16 ? c3 * 4096 : c3;
            }
            prev = next;
          }
        }
        device.queue.writeBuffer(layers[li].tab, 0, useF16 ? f32ToF16(tab) : tab);
      }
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
    const hTabs = layers.map((lw, li) => (li === 0 ? lw.tab : zeros(device, nodes * 4 * F)));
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
      if (li > 0) {
        pass.setPipeline(pipes.packPoly);
        pass.setBindGroup(0, device.createBindGroup({
          layout: pipes.packPoly.getBindGroupLayout(0),
          entries: [u0z, ddBuf, layers[li].tab].map((b, k) => ({ binding: k, resource: { buffer: b } })),
        }));
        pass.dispatchWorkgroups(nodes - 1);
      }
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
  if (useF16) {
    const otabBytes = Math.ceil(ao.total / 8) * 16, tabBytes = 16 * (nodes - 1) * F;
    const enc = device.createCommandEncoder();
    for (let li = 1; li < L; li++) enc.copyBufferToBuffer(layers[li].tab, 0, layers[li].attn, otabBytes, tabBytes);
    device.queue.submit([enc.finish()]);
  }

  // the heads: their hidden layers side by side, the final kernels after them
  const HP = d.HP;
  const hw = new Float32Array(F * HP + 2 * HP), ht = new Float32Array(HP * F + HP);
  const hbias = [0, 0, 0, 0];
  {
    let off = 0;
    hid.forEach((h, k) => {
      const K1 = W.get(h + '/kernel'), b1 = W.get(h + '/bias'), w2 = W.get(fin[k] + '/kernel');
      for (let r = 0; r < F; r++)
        for (let c = 0; c < hs[k]; c++) {
          hw[r * HP + off + c] = K1[r * hs[k] + c];
          ht[(off + c) * F + r] = K1[r * hs[k] + c];
        }
      for (let c = 0; c < hs[k]; c++) {
        hw[F * HP + off + c] = b1[c];
        hw[F * HP + HP + off + c] = w2[c];
        ht[HP * F + off + c] = w2[c];
      }
      if (W.has(fin[k] + '/bias')) hbias[k] = W.get(fin[k] + '/bias')[0];
      off += hs[k];
    });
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
    key, device, pipes, needPipes, canHeadsFwd2D, canHeadsBwd2D, d, W, L, F, NH, G, M, rc, rcLr, layers, useF16,
    pbcCache: new Map(),
    heads: {
      hw: upload(device, hw), ht: upload(device, ht),
      hw16: useF16 ? upload(device, f32ToF16(hw)) : null, ht16: useF16 ? upload(device, f32ToF16(ht)) : null,
      bias: hbias,
    }, phiNodes: upload(device, phiNodes),
    lambdas: { resid: W.get('resid_lambdas'), x0: W.get('x0_lambdas') },
    lr: {
      elec, disp, rTab,
      get phi() { return _phiHost ??= phiTable(rcLr, elec ? sigma : 1, PAIR_INTERVALS, rTab); },
      ke: KE, dstart, gsc, fs, alphas: W.get('dispersion/alphas'), c6: W.get('dispersion/c6'),
    },
    sr: {
      zmax: sa[0], nk: sa[2], a: W.get('nlh/a'), b: W.get('nlh/b'), rmin: W.get('nlh/rmin'),
      floorWidth: W.num('pair_floor_width'), invNc: Math.fround(1 / W.num('avg_num_neighbors')),
    },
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
  return { a, b, c, vol, maxEdge: Math.max(Math.hypot(...a), Math.hypot(...b), Math.hypot(...c)),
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

async function getPbcBundle(model, pbc, minCellScale = 1) {
  const rawCap = pbc.minHalfSpan * minCellScale * 0.985;
  const rcLrEff = minCellScale < 1
    ? Math.min(model.rcLr, Math.floor(rawCap * 20) / 20)
    : Math.min(model.rcLr, rawCap);
  const { device, W, rc, d } = model;
  const sigma = W.num('electrostatic_energy_scale');
  const elec = sigma !== 0, disp = W.num('dispersion_energy_scale') !== 0;
  const ewaldEta = elec ? rcLrEff / 3.85 : 0;
  const cacheKey = rcLrEff.toFixed(6) + ':' + ewaldEta.toFixed(6);
  if (model.pbcCache.has(cacheKey)) return model.pbcCache.get(cacheKey);
  let _phiHostPbc = null;
  const phiGpu = phiTable(rcLrEff, elec ? sigma : 1, GPU_PHI_INTERVALS, rcLrEff, ewaldEta);
  const phiNodes = new Float32Array(4 * GPU_PHI_INTERVALS);
  const hp = phiGpu.spacing;
  for (let i = 0; i < GPU_PHI_INTERVALS; i++) {
    const f0 = phiGpu.phi[i], df = phiGpu.phi[i + 1] - f0, hd0 = hp * phiGpu.dphi[i], hd1 = hp * phiGpu.dphi[i + 1];
    phiNodes.set([f0, hd0, 3 * df - 2 * hd0 - hd1, -2 * df + hd0 + hd1], 4 * i);
  }
  const fs = W.num('fine_structure') ** (-4 / 21), gsc = W.num('dispersion_energy_scale');
  const dampScale = rcLrEff / model.rcLr;
  const dstart = Math.max(0.45 * rcLrEff, rcLrEff - W.num('dispersion_damping') * dampScale);
  const lc = {
    ke: KE, hartree: HARTREE, bohr: BOHR, rcLr: rcLrEff, rTab: rcLrEff, phs: phiGpu.spacing,
    intervals: GPU_PHI_INTERVALS, dstart, dcut: rcLrEff, dstartEff: dstart,
    fs, gsc, gamma: GAMMA_FIT, elec, disp, pbc: true,
  };
  const sa = W.shape('nlh/a');
  const zm = sa[0], nk = sa[2], ps = Math.ceil((1 + 2 * nk) / 4) * 4;
  const gc = { rc, skin: VERLET_SKIN, invNc: Math.fround(1 / W.num('avg_num_neighbors')),
    w0: W.num('pair_floor_width'), ke: KE, nk, zm, ps, sgs: d.M + 2, pbc: true };
  const pbcPipes = {};
  const pbcPending = new Map();
  const pbcSpecs = {
    lr: () => lrWGSL(lc), lrSg4: () => lrSg4WGSL(lc),
    rows: () => rowsWGSL(gc), rowsVerlet: () => rowsVerletWGSL(gc),
    pruneVerlet: () => pruneVerletWGSL(gc), slots: () => slotsWGSL(gc),
    assemble: () => assembleWGSL(true),
    mdA: () => mdWGSL('A', VERLET_SKIN, true), mdB: () => mdWGSL('B', VERLET_SKIN, true),
  };
  const needPipes = (names) => Promise.all([...new Set(names)].map((name) => {
    if (pbcPipes[name]) return Promise.resolve(pbcPipes[name]);
    if (pbcPending.has(name)) return pbcPending.get(name);
    const spec = pbcSpecs[name];
    if (!spec) return Promise.resolve(null);
    const p = compile(device, spec(), name + ' (pbc)').then((pipe) => {
      pbcPipes[name] = pipe;
      return pipe;
    }, (err) => {
      pbcPending.delete(name);
      throw err;
    });
    pbcPending.set(name, p);
    return p;
  }));
  const bundle = {
    pipes: pbcPipes, needPipes, phiNodes: upload(device, phiNodes),
    get phi() { return _phiHostPbc ??= phiTable(rcLrEff, elec ? sigma : 1, PAIR_INTERVALS, rcLrEff, ewaldEta); },
    rcLrEff, dstart, ewaldEta,
  };
  model.pbcCache.set(cacheKey, bundle);
  return bundle;
}

// evaluate(positions [3n] Å) -> {energy (eV), forces [3n] (eV/Å)}; evaluate.free() releases the
// GPU buffers. Throws when WebGPU cannot serve the model.
export async function createWebGPUEvaluator(key, species, charge = 0, unpaired = 0, evalOptions = {}) {
  const model = await loadWebGPUModel(key);
  const minCellScale = evalOptions?.barostat
    ? Math.max(0.86, Math.min(0.95, evalOptions.minCellScale ?? 0.92))
    : 1;
  const pbc = parsePeriodicCell(evalOptions?.cell ?? null, (model.rc + VERLET_SKIN * 0.52) / minCellScale);
  const pbcBundle = pbc ? await getPbcBundle(model, pbc, minCellScale) : null;
  const { device, pipes, d, F, M, NH, L, layers, useF16 } = model;
  const n = species.length;
  const z = Int32Array.from(species);
  for (const v of z) if (!(v >= 1 && v <= Math.min(model.sr.zmax, 86))) throw Error('Element ' + v + ' is not supported.');
  const zu = [...new Set(z)].sort((a, b) => a - b);
  const elem = Int32Array.from(z, (v) => zu.indexOf(v));
  const counts = zu.map((_, t) => elem.reduce((s, e) => s + (e === t), 0));
  const NT = zu.length;
  const multiMid = L > 2;
  const maxStore = Math.min(options.filterStore, Math.floor(device.limits.maxStorageBufferBindingSize / 4));
  const useLrSym = !pbc && n >= 768 && 32 * Math.ceil(n / 64) * n <= device.limits.maxStorageBufferBindingSize;
  const useCellRows = !pbc && n >= 1500;
  const kvecs = pbc && model.lr.elec
    ? buildEwaldKvecs(pbc, pbcBundle.ewaldEta, 0.77 * pbcBundle.ewaldEta, minCellScale)
    : new Float32Array(0);
  const ewaldNk = kvecs.length >> 2;
  const wantPairs = options.pairTables && NT <= 16 && 32 * NT * NT * d.nodes * NH <= 64 << 20;
  const post4x8Min = useF16 ? (F >= 256 ? 256 : 900) : 2000;
  const postNames = n >= post4x8Min ? ['postFwd4x8', 'postBwd4x8']
    : (!useF16 && n >= 900) ? ['postFwd2D4', 'postBwd2D4']
    : n >= 64 ? ['postFwd2x4', 'postBwd2x4']
    : n >= 16 ? ['postFwd2D1', 'postBwd2D1']
    : ['postFwd', 'postBwd'];
  const jT = n >= 48 ? 4 : 1;
  const hFName = model.canHeadsFwd2D && n >= 128 ? 'headsFwd2D2'
    : model.canHeadsFwd2D && n >= 32 ? 'headsFwd2D1' : 'headsFwd';
  const hBName = model.canHeadsBwd2D && n >= 900 ? 'headsBwd2D4'
    : model.canHeadsBwd2D && n >= 128 ? 'headsBwd2D2'
    : model.canHeadsBwd2D && n >= 32 ? 'headsBwd2D1' : 'headsBwd';
  const attnPipeNames = (store) => {
    const sym = store && useF16;
    const names = [jT === 4 ? 'projFwd4' : 'projFwd'];
    names.push(sym ? (jT === 4 ? 'projBwdSym4' : 'projBwdSym') : (jT === 4 ? 'projBwd4' : 'projBwd'));
    if (sym) names.push('attnFwdHi', 'attnFwdLo', 'attnBwdSym1', ...(multiMid ? ['attnBwdSym'] : []));
    else if (store) names.push('attnFwdS', 'attnBwdS1', ...(multiMid ? ['attnBwdS'] : []));
    else names.push('attnFwd', 'attnBwd1', ...(multiMid ? ['attnBwd'] : []));
    return names;
  };
  const likelyStore = 4 * n * 64 * (F + (useF16 ? NH : 0)) <= maxStore;
  const task = evalOptions?.task;
  const needTaskModel = task === 'md'
    ? ['stageFrameMd', ...(!pbc ? ['mdA', 'mdB', ...(useCellRows ? ['cellBoundVerlet', 'rowsCellVerlet', 'pruneVerlet'] : ['rowsVerlet', 'pruneVerlet'])] : [])]
    : task === 'relax'
      ? ['lbfgsCheck', 'lbfgsStep', 'stageFrameOpt', ...(!pbc ? (useCellRows ? ['cellBoundVerlet', 'rowsCellVerlet', 'pruneVerlet'] : ['rowsVerlet', 'pruneVerlet']) : [])]
      : [];
  const needTaskPbc = pbc
    ? (task === 'md' ? ['rowsVerlet', 'pruneVerlet', 'mdA', 'mdB']
      : task === 'relax' ? ['rowsVerlet', 'pruneVerlet'] : [])
    : [];
  const needModel = [
    ...postNames, hFName, hBName, 'harmonics', 'lrPrep', 'lrFinish',
    ...attnPipeNames(likelyStore),
    ...(wantPairs ? ['pairTables', 'attn0PairFwd', 'attn0PairBwd'] : ['attn0Fwd', 'attn0Bwd']),
    ...(useLrSym ? ['lrSym', 'lrSum']
      : pbc ? (ewaldNk > 0 ? ['ewaldStruct', 'ewaldForce'] : [])
      : [n >= 1024 ? 'lrTile8' : n >= 48 ? 'lrSg4' : 'lr']),
    ...(!pbc ? (useCellRows
      ? ['cellBound', 'cellCount', 'cellScan', 'cellScatter', 'rowsCell', 'slots', 'assemble']
      : ['rows', 'slots', 'assemble']) : []),
    ...needTaskModel,
  ];
  const needPbc = pbc ? [n >= 48 ? 'lrSg4' : 'lr', 'rows', 'slots', 'assemble', ...needTaskPbc] : [];
  // Compile only the exact pipelines this system needs, overlapped with host setup & uploads.
  const pipesReady = Promise.all([
    model.needPipes(needModel),
    pbc ? pbcBundle.needPipes(needPbc) : null,
  ]);
  const x0 = embedTable(model, zu, counts, charge, unpaired);
  const { xe, out: p0 } = layer0Projections(model, x0, zu.length);
  const perAtom = (table, width) => {
    const a = new Float32Array(n * width);
    for (let i = 0; i < n; i++) a.set(table.subarray(elem[i] * width, elem[i] * width + width), i * width);
    return a;
  };
  const X0 = new Float32Array(n * 5 * F);
  for (let i = 0; i < n; i++)
    for (let c = 0; c < 5; c++) X0.set(p0[c].subarray(elem[i] * F, elem[i] * F + F), (i * 5 + c) * F);
  // layer 0 by element pairs (attn0PairFwdWGSL): the per-element projections XE [NT 5F], per atom
  // its row of element pairs and its element (EL), and the pairs' tables (PT0, made here once)
  const XE = new Float32Array(NT * 5 * F);
  for (let t = 0; t < NT; t++) for (let c = 0; c < 5; c++) XE.set(p0[c].subarray(t * F, t * F + F), (t * 5 + c) * F);
  const sv = saveOffsets(d);
  const pa = new Float32Array(8 * n);
  {
    const he = model.perElement, hb = model.heads.bias;
    for (let i = 0; i < n; i++)
      pa.set([hb[1] + he.eq[z[i]], hb[2] + he.ea[z[i]], hb[3] + he.ec[z[i]], model.lr.alphas[z[i] - 1],
        model.lr.c6[z[i] - 1], he.scale[z[i]], he.scale[z[i]] * hb[0], 0], 8 * i);
  }
  const lrUniform = new ArrayBuffer(16);
  new Uint32Array(lrUniform, 0, 2).set([n, 0]);
  new Float32Array(lrUniform, 8, 1).set([charge]);
  const B = [];          // every buffer of this system (free)
  const keep = (b) => (B.push(b), b);
  const x0e = new Float32Array(2 * NT * F);
  x0e.set(x0, 0);
  x0e.set(xe, NT * F);
  const buf = {
    X0: keep(upload(device, X0)), X0A: keep(upload(device, perAtom(x0, F))),
    X0E: keep(upload(device, x0e)),
    EVZ: keep(zeros(device, n * M)), HO: keep(zeros(device, n * 4)), HZ: keep(zeros(device, n * d.HP)),
    GH: keep(zeros(device, n * 4)), GXT: keep(zeros(device, n * F)), GXA: keep(zeros(device, useF16 ? Math.ceil((n * 5 * F) / 2) : n * 5 * F)),
    // the long range: positions, per-atom constants, charges and ratios, per-atom results (lrWGSL)
    POS: keep(zeros(device, n * 4)), PA: keep(upload(device, pa)), QA: keep(zeros(device, n * 4)),
    LRO: keep(zeros(device, n * 8)),
    LRP: keep(zeros(device, useLrSym ? Math.ceil(n / 64) * n * 8 : 8)),
    LU: keep(upload(device, new Uint32Array(lrUniform), GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST)),
    // positions' low parts (POS holds the high ones), forces and energies, atomic numbers, the status
    // words (webgpu-kernels.mjs); for MD velocities, 1/m sqrt(kT/m) m, and the run's constants
    XL: keep(zeros(device, n * 4)), POS_REF: keep(zeros(device, n * 4)), XL_REF: keep(zeros(device, n * 4)),
    FE: keep(zeros(device, n * 4)), ZB: keep(upload(device, Uint32Array.from(z))),
    ST: keep(zeros(device, 8)), V: keep(zeros(device, n * 4)), AM: keep(zeros(device, n * 4)),
    MU: keep(device.createBuffer({ size: 32, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST })),
    VU: keep(device.createBuffer({ size: 16, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST })),
    // layer 0 by element pairs; U0: n K, the number of elements (float)
    XE: keep(upload(device, XE)), EL: keep(upload(device, Uint32Array.from({ length: 2 * n }, (_, k) => (k % 2 ? elem[k >> 1] : elem[k >> 1] * NT)))),
    PT0: null,
    U0: keep(device.createBuffer({ size: 16, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST })),
    ...(pbc ? (() => {
      const eu = new ArrayBuffer(32);
      new Uint32Array(eu, 0, 4).set([n, ewaldNk, 0, 0]);
      new Float32Array(eu, 16, 4).set([pbcBundle.ewaldEta || 1, charge, 0, 0]);
      return {
        PBCS: keep(upload(device, packPbcState(pbc, { scaleMin: minCellScale }))),
        VIR: keep(zeros(device, n)),
        ewaldNk,
        ...(ewaldNk > 0 ? {
          EU: keep(upload(device, new Uint32Array(eu), GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST)),
          KVEC: keep(upload(device, kvecs)),
          KSF: keep(zeros(device, 4 * ewaldNk)),
        } : {}),
      };
    })() : {}),
  };
  // GPU 3D spatial cell list buffers for medium/large N (replaces O(N^2) rows with O(N))
  const MAX_CELLS = 16384;
  let cell = null;
  if (useCellRows) {
    const cu = new ArrayBuffer(16);
    new Uint32Array(cu, 0, 2).set([n, MAX_CELLS]);
    new Float32Array(cu, 8, 1).set([1 / Math.max(model.rc + VERLET_SKIN, 6.0)]);
    cell = {
      U: keep(upload(device, new Uint32Array(cu), GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST)),
      META: keep(zeros(device, 8)), CNT: keep(zeros(device, MAX_CELLS)),
      OFF: keep(zeros(device, MAX_CELLS + 1)), CUR: keep(zeros(device, MAX_CELLS)),
      CID: keep(zeros(device, n)), ORD: keep(zeros(device, n)),
      POS_S: keep(zeros(device, n * 4)), XL_S: keep(zeros(device, n * 4)),
    };
  }
  const per = layers.map((_, li) => ({
    O: keep(zeros(device, n * (F + M))), XO: keep(zeros(device, n * F)), EVO: keep(zeros(device, useF16 ? Math.ceil((n * M) / 2) : n * M)),
    SAVE: keep(zeros(device, n * sv.total)), G1: keep(zeros(device, useF16 ? n * F + Math.ceil((n * M) / 2) : n * (F + M))),
    ...(li > 0 ? {
      X: keep(zeros(device, useF16 ? n * 2 * F : n * 5 * F)), INV: keep(zeros(device, n * 4 * NH)),
      GXP: keep(zeros(device, n * F)), GEVP: keep(zeros(device, n * M)),
    } : {}),
    U: keep(device.createBuffer({ size: 16, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST })),
  }));
  try {
    await pipesReady;
  } catch (err) {
    for (const b of B) b.destroy();
    B.length = 0;
    throw err;
  }
  const pairs = wantPairs && Boolean(pipes.pairTables && pipes.attn0PairFwd && pipes.attn0PairBwd);
  if (wantPairs && !pairs) await model.needPipes(['attn0Fwd', 'attn0Bwd']);
  buf.PT0 = keep(zeros(device, pairs ? NT * NT * (d.nodes - 1) * NH * 8 : 4));
  if (pairs) {
    const u = new ArrayBuffer(16);
    new Uint32Array(u, 0, 2).set([n, 0]);
    new Float32Array(u, 8, 1).set([NT]);
    device.queue.writeBuffer(buf.U0, 0, u);
    const enc = device.createCommandEncoder();
    const pass = enc.beginComputePass();
    pass.setPipeline(pipes.pairTables);
    pass.setBindGroup(0, device.createBindGroup({
      layout: pipes.pairTables.getBindGroupLayout(0),
      entries: [buf.U0, layers[0].tab, buf.XE, buf.PT0].map((b, k) => ({ binding: k, resource: { buffer: b } })),
    }));
    pass.dispatchWorkgroups(d.nodes - 1, NT * NT);
    pass.end();
    device.queue.submit([enc.finish()]);
  }
  const ensureVerletPipes = () => pbc
    ? pbcBundle.needPipes(['rowsVerlet', 'pruneVerlet'])
    : model.needPipes(cell ? ['cellBoundVerlet', 'rowsCellVerlet', 'pruneVerlet'] : ['rowsVerlet', 'pruneVerlet']);
  let hoRead = null;
  const getHoRead = () => (hoRead ??= keep(device.createBuffer({ size: Math.max(16, 16 * n), usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST })));
  // FE [n 4] | ST [8] (| VIR [n] under PBC): one read per evaluation
  const feRead = keep(device.createBuffer({ size: 16 * n + 32 + (pbc ? 4 * n : 0), usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST }));
  // the per-element energy offsets (float64, constant)
  let offsetSum = 0;
  for (let i = 0; i < n; i++) offsetSum += model.perElement.offset[z[i]];
  const he = model.perElement, hb = model.heads.bias;
  const zf = Float64Array.from(z);

  // the rows' width K and everything sized by it
  // SGA: what the attention backwards add per slot (gce grt and the harmonics' cotangents); SG: gce
  // grt gu, from SGA by the harmonics kernel
  let K = 0, KV = 0, IDX = null, IDX_V = null, P = null, SG = null, SGA = null, SLOT = null, GEVA = null, sgRead = null, allRead = null, groups = null;
  // up to options.filterStore bytes per layer, each layer's table buffer also keeps its slots'
  // filters from the forward for the backward (TF: the table, then [n K 2F]; from layer 1: layer 0's
  // filters are its table's alone)
  let TF = [];
  let most = 0;      // the most neighbours of an atom yet
  const rowWidth = (m, headroom) =>
    Math.min(Math.max(ROW_MULTIPLE, Math.ceil((Math.max(m, 1) * headroom) / ROW_MULTIPLE) * ROW_MULTIPLE),
      Math.max(ROW_MULTIPLE, Math.ceil((n - 1) / ROW_MULTIPLE) * ROW_MULTIPLE));
  const sizeRows = async (m, headroom = ROW_HEADROOM) => {
    most = Math.max(most, m);
    K = rowWidth(m, headroom);
    KV = Math.min(Math.max(ROW_MULTIPLE, Math.ceil(Math.max(n - 1, 1) / ROW_MULTIPLE) * ROW_MULTIPLE),
      Math.max(K + 32, Math.ceil((K * 1.9) / ROW_MULTIPLE) * ROW_MULTIPLE));
    for (const b of [IDX, IDX_V, P, SG, SGA, SLOT, GEVA, sgRead, allRead, ...TF]) if (b) { b.destroy(); B.splice(B.indexOf(b), 1); }
    sgRead = null; allRead = null;
    TF = [];
    IDX = keep(device.createBuffer({ size: 4 * (2 * n * K + n + 4), usage: STORAGE() }));
    IDX_V = keep(device.createBuffer({ size: 4 * (n * KV + n + 4), usage: STORAGE() }));
    P = keep(zeros(device, n * K * 5));
    SG = keep(zeros(device, n * K * 5));
    SGA = keep(zeros(device, n * K * (useF16 ? 2 + M / 2 : M + 2)));
    SLOT = keep(zeros(device, n * K * 8));
    GEVA = keep(zeros(device, n * M + (useF16 ? n * K * NH : 0)));
    const storeBytes = 4 * n * K * (F + (useF16 ? NH : 0));
    const store = storeBytes <= maxStore;
    await model.needPipes(attnPipeNames(store));
    if (store) {
      if (useF16) {
        TF = layers.map((_, li) => (li === 0 ? null : keep(device.createBuffer({ size: Math.max(16, storeBytes), usage: STORAGE() }))));
      } else {
        const tabBytes = 32 * (d.nodes - 1) * F;
        const enc = device.createCommandEncoder();
        TF = layers.map((lw, li) => {
          if (li === 0) return null;
          const b = keep(device.createBuffer({ size: tabBytes + storeBytes, usage: STORAGE() }));
          enc.copyBufferToBuffer(lw.tab, 0, b, 0, tabBytes);
          return b;
        });
        device.queue.submit([enc.finish()]);
      }
    }
    layers.forEach((_, li) => {
      const lam = li > 0 ? [model.lambdas.resid[li], model.lambdas.x0[li]] : [0, NT];
      const u = new ArrayBuffer(16);
      new Uint32Array(u, 0, 2).set([n, K]);
      new Float32Array(u, 8, 2).set(lam);
      device.queue.writeBuffer(per[li].U, 0, u);
    });
    const u0 = new ArrayBuffer(16);
    new Uint32Array(u0, 0, 2).set([n, K]);
    new Float32Array(u0, 8, 1).set([NT]);
    device.queue.writeBuffer(buf.U0, 0, u0);
    device.queue.writeBuffer(buf.VU, 0, new Uint32Array([n, K, KV, 0]));
    groups = makeGroups();
  };
  const bg = (pipe, buffers) => device.createBindGroup({
    layout: pipe.getBindGroupLayout(0),
    entries: buffers.map((b, k) => ({ binding: k, resource: { buffer: b } })),
  });
  function makeGroups() {
    const f = [], b = [];
    const lw = layers;
    const store = TF.length > 0, sym = store && useF16;
    const aF = sym ? pipes.attnFwdHi : store ? pipes.attnFwdS : pipes.attnFwd;
    const aB = sym ? pipes.attnBwdSym : store ? pipes.attnBwdS : pipes.attnBwd;
    const aB1 = sym ? pipes.attnBwdSym1 : store ? pipes.attnBwdS1 : pipes.attnBwd1;
    const tab = (li) => (store ? TF[li] : lw[li].tab);
    const grid = (t) => { const w = Math.ceil(n / t); return [Math.min(w, 65535), Math.ceil(w / 65535)]; };
    // adaptive tiling for dense kernels: keep enough workgroups to saturate the GPU at small N,
    // and amortize weight reads across 4-16 atoms at medium and large N
    let pF, pB, pd;
    if (n >= post4x8Min) { pF = pipes.postFwd4x8; pB = pipes.postBwd4x8; pd = grid(16); }
    else if (!useF16 && n >= 900) { pF = pipes.postFwd2D4; pB = pipes.postBwd2D4; pd = grid(16); }
    else if (n >= 64) { pF = pipes.postFwd2x4; pB = pipes.postBwd2x4; pd = grid(8); }
    else if (n >= 16) { pF = pipes.postFwd2D1; pB = pipes.postBwd2D1; pd = grid(4); }
    else { pF = pipes.postFwd; pB = pipes.postBwd; pd = undefined; }
    const postUse16 = useF16 && pF !== pipes.postFwd;
    const jT = n >= 48 ? 4 : 1;
    const jF = jT === 4 ? pipes.projFwd4 : pipes.projFwd;
    const jB = sym ? (jT === 4 ? pipes.projBwdSym4 : pipes.projBwdSym) : (jT === 4 ? pipes.projBwd4 : pipes.projBwd);
    const jd = jT > 1 ? grid(jT) : undefined;
    const hF = pipes.headsFwd2D2 && n >= 128 ? pipes.headsFwd2D2 : pipes.headsFwd2D1 && n >= 32 ? pipes.headsFwd2D1 : pipes.headsFwd;
    const hFd = pipes.headsFwd2D2 && n >= 128 ? grid(8) : pipes.headsFwd2D1 && n >= 32 ? grid(4) : undefined;
    const hB = pipes.headsBwd2D4 && n >= 900 ? pipes.headsBwd2D4
      : pipes.headsBwd2D2 && n >= 128 ? pipes.headsBwd2D2
      : pipes.headsBwd2D1 && n >= 32 ? pipes.headsBwd2D1 : pipes.headsBwd;
    const hBd = pipes.headsBwd2D4 && n >= 900 ? grid(16)
      : pipes.headsBwd2D2 && n >= 128 ? grid(8)
      : pipes.headsBwd2D1 && n >= 32 ? grid(4) : undefined;
    const a0F = pairs ? pipes.attn0PairFwd : pipes.attn0Fwd, a0B = pairs ? pipes.attn0PairBwd : pipes.attn0Bwd;
    f.push([a0F, bg(a0F, pairs ? [buf.U0, buf.PT0, IDX, P, buf.XE, buf.EL, per[0].O] : [per[0].U, lw[0].tab, IDX, P, buf.X0, per[0].O])]);
    f.push([pF, bg(pF, [per[0].U, buf.X0A, per[0].O, buf.EVZ, postUse16 ? lw[0].post16 : lw[0].post, per[0].XO, per[0].EVO, per[0].SAVE, buf.X0E, buf.EL]), pd]);
    for (let li = 1; li < L; li++) {
      const y = per[li], p = per[li - 1];
      f.push([jF, bg(jF, useF16 ? [y.U, p.XO, buf.X0E, lw[li].projT, y.X, y.INV, buf.EL, y.G1] : [y.U, p.XO, buf.X0E, lw[li].projT, y.X, y.INV, buf.EL]), jd]);
      f.push([aF, bg(aF, useF16 ? [y.U, lw[li].attn, tab(li), IDX, P, y.X, p.EVO, y.O, y.G1] : [y.U, lw[li].attn, tab(li), IDX, P, y.X, p.EVO, y.O])]);
      if (sym) f.push([pipes.attnFwdLo, bg(pipes.attnFwdLo, [y.U, tab(li), IDX, P, y.X, y.O, y.G1])]);
      f.push([pF, bg(pF, [y.U, p.XO, y.O, p.EVO, postUse16 ? lw[li].post16 : lw[li].post, y.XO, y.EVO, y.SAVE, buf.X0E, buf.EL]), pd]);
    }
    f.push([hF, bg(hF, [per[0].U, per[L - 1].XO, hF !== pipes.headsFwd && model.heads.hw16 ? model.heads.hw16 : model.heads.hw, buf.HO, buf.HZ]), hFd]);
    b.push([hB, bg(hB, [per[0].U, buf.GH, buf.HZ, hB !== pipes.headsBwd && model.heads.ht16 ? model.heads.ht16 : model.heads.ht, buf.GXT]), hBd]);
    b.push([pB, bg(pB, [per[L - 1].U, buf.GXT, buf.EVZ, per[L - 1].SAVE, postUse16 ? lw[L - 1].postT16 : lw[L - 1].postT, per[L - 1].G1]), pd]);
    for (let li = L - 1; li >= 1; li--) {
      const y = per[li], p = per[li - 1];
      const abp = li === L - 1 ? aB1 : aB;
      b.push([abp, bg(abp, [y.U, lw[li].attnBwd, tab(li), IDX, P, y.X, p.EVO, y.G1, buf.GXA, GEVA, SGA])]);
      b.push([jB, bg(jB, sym
        ? [y.U, buf.GXA, y.X, y.INV, lw[li].proj, y.G1, GEVA, y.GXP, y.GEVP, IDX, p.EVO]
        : [y.U, buf.GXA, y.X, y.INV, lw[li].proj, y.G1, GEVA, y.GXP, y.GEVP]), jd]);
      b.push([pB, bg(pB, [p.U, y.GXP, y.GEVP, p.SAVE, postUse16 ? lw[li - 1].postT16 : lw[li - 1].postT, p.G1]), pd]);
    }
    b.push([a0B, bg(a0B, pairs ? [buf.U0, buf.PT0, IDX, P, buf.XE, buf.EL, per[0].G1, SGA] : [per[0].U, lw[0].tab, IDX, P, buf.X0, per[0].G1, SGA])]);
    const one = [1, 1];
    const wide = (items) => { const w = Math.ceil(items / 64); return [Math.min(w, 65535), Math.ceil(w / 65535)]; };
    b.push([pipes.harmonics, bg(pipes.harmonics, [per[0].U, IDX, P, SGA, SG]), wide(n * K)]);
    const nbLr = Math.ceil(n / 64), nPairsLr = (nbLr * (nbLr + 1)) / 2;
    const effPipes = pbc ? pbcBundle.pipes : pipes;
    const effPhi = pbc ? pbcBundle.phiNodes : model.phiNodes;
    const lrPipe = pbc
      ? (n >= 48 ? effPipes.lrSg4 : effPipes.lr)
      : (n >= 1024 ? pipes.lrTile8 : n >= 48 ? pipes.lrSg4 : pipes.lr);
    const lrDims = !pbc && n >= 1024 ? grid(16) : n >= 48 ? grid(4) : undefined;
    const kGrid = (kItems) => { const w = Math.ceil(kItems / 4); return [Math.min(w, 65535), Math.ceil(w / 65535)]; };
    const l = useLrSym ? [
      [pipes.lrPrep, bg(pipes.lrPrep, [buf.LU, buf.HO, buf.PA, buf.QA]), one],
      [pipes.lrSym, bg(pipes.lrSym, [buf.LU, buf.POS, buf.QA, model.phiNodes, buf.LRP]), [Math.min(nPairsLr, 65535), Math.ceil(nPairsLr / 65535)]],
      [pipes.lrSum, bg(pipes.lrSum, [buf.LU, buf.LRP, buf.LRO]), wide(n)],
      [pipes.lrFinish, bg(pipes.lrFinish, [buf.LU, buf.HO, buf.PA, buf.LRO, buf.GH]), one],
    ] : [
      [pipes.lrPrep, bg(pipes.lrPrep, [buf.LU, buf.HO, buf.PA, buf.QA]), one],
      [lrPipe, bg(lrPipe, pbc ? [buf.LU, buf.POS, buf.QA, effPhi, buf.LRO, buf.PBCS, buf.VIR] : [buf.LU, buf.POS, buf.QA, effPhi, buf.LRO]), lrDims],
      ...(pbc && buf.ewaldNk > 0 ? [
        [pipes.ewaldStruct, bg(pipes.ewaldStruct, [buf.EU, buf.POS, buf.QA, buf.KVEC, buf.PBCS, buf.KSF]), kGrid(buf.ewaldNk)],
        [pipes.ewaldForce, bg(pipes.ewaldForce, [buf.EU, buf.POS, buf.QA, buf.KVEC, buf.KSF, buf.PBCS, buf.LRO, buf.VIR]), grid(4)],
      ] : []),
      [pipes.lrFinish, bg(pipes.lrFinish, [buf.LU, buf.HO, buf.PA, buf.LRO, buf.GH]), one],
    ];
    // the rows and pair geometry before the model, the force sums after it
    const rowPass = cell ? [
      [pipes.cellBound, bg(pipes.cellBound, [cell.U, buf.POS, cell.META, cell.CNT]), one],
      [pipes.cellCount, bg(pipes.cellCount, [cell.U, buf.POS, cell.META, cell.CNT, cell.CID]), wide(n)],
      [pipes.cellScan, bg(pipes.cellScan, [cell.META, cell.CNT, cell.OFF, cell.CUR]), one],
      [pipes.cellScatter, bg(pipes.cellScatter, [cell.U, buf.POS, buf.XL, cell.META, cell.CID, cell.CUR, cell.ORD, cell.POS_S, cell.XL_S]), wide(n)],
      [pipes.rowsCell, bg(pipes.rowsCell, [per[0].U, cell.META, cell.OFF, cell.CID, cell.ORD, cell.POS_S, cell.XL_S, IDX, buf.ST]), wide(n)],
    ] : [[effPipes.rows, bg(effPipes.rows, pbc ? [per[0].U, buf.POS, buf.XL, IDX, buf.ST, buf.PBCS] : [per[0].U, buf.POS, buf.XL, IDX, buf.ST]), wide(n)]];
    const slots = [effPipes.slots, bg(effPipes.slots, pbc ? [per[0].U, buf.POS, buf.XL, IDX, buf.ZB, model.pairTable, P, SLOT, buf.PBCS] : [per[0].U, buf.POS, buf.XL, IDX, buf.ZB, model.pairTable, P, SLOT]),
      wide(n * K)];
    const sums = [effPipes.assemble, bg(effPipes.assemble, pbc ? [per[0].U, IDX, SG, SLOT, buf.HO, buf.LRO, buf.PA, buf.FE, buf.ST, buf.VIR] : [per[0].U, IDX, SG, SLOT, buf.HO, buf.LRO, buf.PA, buf.FE, buf.ST]),
      wide(n)];
    let mdGpuCache = null;
    const buildMdGpu = () => {
      const mdRowPass = cell ? [
        [pipes.cellBoundVerlet, bg(pipes.cellBoundVerlet, [cell.U, buf.POS, cell.META, cell.CNT, buf.ST]), one],
        [pipes.cellCount, bg(pipes.cellCount, [cell.U, buf.POS, cell.META, cell.CNT, cell.CID]), wide(n)],
        [pipes.cellScan, bg(pipes.cellScan, [cell.META, cell.CNT, cell.OFF, cell.CUR]), one],
        [pipes.cellScatter, bg(pipes.cellScatter, [cell.U, buf.POS, buf.XL, cell.META, cell.CID, cell.CUR, cell.ORD, cell.POS_S, cell.XL_S]), wide(n)],
        [pipes.rowsCellVerlet, bg(pipes.rowsCellVerlet, [buf.VU, cell.META, cell.OFF, cell.CID, cell.ORD, cell.POS_S, cell.XL_S, buf.POS_REF, buf.XL_REF, IDX_V]), wide(n)],
        [pipes.pruneVerlet, bg(pipes.pruneVerlet, [buf.VU, buf.POS, buf.XL, IDX_V, IDX, buf.ST]), wide(n)],
      ] : [
        [effPipes.rowsVerlet, bg(effPipes.rowsVerlet, pbc ? [buf.VU, buf.POS, buf.XL, buf.POS_REF, buf.XL_REF, IDX_V, buf.ST, buf.PBCS] : [buf.VU, buf.POS, buf.XL, buf.POS_REF, buf.XL_REF, IDX_V, buf.ST]), wide(n)],
        [effPipes.pruneVerlet, bg(effPipes.pruneVerlet, pbc ? [buf.VU, buf.POS, buf.XL, IDX_V, IDX, buf.ST, buf.PBCS] : [buf.VU, buf.POS, buf.XL, IDX_V, IDX, buf.ST]), wide(n)],
      ];
      return [...mdRowPass, slots, ...f, ...l, ...b, sums];
    };
    return {
      f, b, l, all: [...f, ...l, ...b],
      gpu: [...rowPass, slots, ...f, ...l, ...b, sums],
      get mdGpu() { return mdGpuCache ??= buildMdGpu(); },
    };
  }
  const gx = Math.min(n, 65535), gy = Math.ceil(n / 65535);
  const encode = (list, before, after) => {
    const enc = device.createCommandEncoder();
    before?.(enc);
    const pass = enc.beginComputePass();
    for (const [pipe, group, dims] of list) {
      pass.setPipeline(pipe);
      pass.setBindGroup(0, group);
      pass.dispatchWorkgroups(...(dims ?? [gx, gy]));
    }
    pass.end();
    after(enc);
    device.queue.submit([enc.finish()]);
  };

  // per-evaluation host arrays
  const sr = model.sr, lr = model.lr;
  let nbr, rev, cnt, slot;      // rows; slot: per slot r, dce/dr, drt/dr, d(repulsion)/dr, ux, uy, uz

  const FAULT_SAME = 'Two atoms occupy the same position.';
  // visit(i, j) for each pair within the cutoff, once, by a grid of cells at least the cutoff wide. A
  // free system goes in a box that keeps its images out of reach.
  function eachPair(x, visit) {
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
          if (d2 < rc2) visit(i, j);
        }
      }
  }
  // the most neighbours of an atom: the rows' first width
  function mostNeighbours(x) {
    const count = new Int32Array(n);
    eachPair(x, (i, j) => { count[i]++; count[j]++; });
    return count.reduce((m, v) => Math.max(m, v), 0);
  }
  // the rows here (checks): neighbours ascending, and each one's place in the other's row
  async function rows(x) {
    const adj = Array.from({ length: n }, () => []);
    eachPair(x, (i, j) => { adj[i].push(j); adj[j].push(i); });
    for (const row of adj) row.sort((a, b) => a - b);
    const widest = adj.reduce((m, row) => Math.max(m, row.length), 0);
    if (!IDX || widest > K) await sizeRows(widest);
    nbr = new Int32Array(n * K);
    rev = new Int32Array(n * K);
    cnt = Int32Array.from(adj, (row) => row.length);
    adj.forEach((row, i) => row.forEach((j, k) => { nbr[i * K + k] = j; rev[i * K + k] = adj[j].indexOf(i); }));
  }

  // per slot: ce rt u for the kernels (Pf), and what the forces need (slot); the repulsion's energy
  function geometry(x) {
    const Pf = new Float32Array(n * K * 5);
    slot = new Float64Array(n * K * 7);
    const rc = model.rc, W0 = sr.floorWidth, sw0 = 1.5;
    let erep = 0;
    for (let i = 0; i < n; i++)
      for (let k = 0; k < cnt[i]; k++) {
        const a = i * K + k, j = nbr[a];
        let dx = x[3 * j] - x[3 * i], dy = x[3 * j + 1] - x[3 * i + 1], dz = x[3 * j + 2] - x[3 * i + 2];
        if (pbc) [dx, dy, dz] = pbc.mic(dx, dy, dz);
        const r = Math.sqrt(dx * dx + dy * dy + dz * dz);
        const ux = dx / r, uy = dy / r, uz = dz / r;
        const xr = r / rc, y = (rc - r) / rc, y2 = y * y;
        const cut = r < rc ? y2 * y * (1 + xr * (3 + 6 * xr)) : 0;
        const dcut = r < rc ? (-30 * xr * xr * y2) / rc : 0;
        const za = z[i], zb = z[j];
        const lo = Math.min(za, zb) - 1, hi = Math.max(za, zb) - 1;
        const dOff = sr.rmin[lo * sr.zmax + hi] + W0;
        let rt = r, drt = 1;
        if (r < dOff) {
          const t = Math.exp(-2 * Math.max((dOff - r) / W0, 0));
          const th = (1 - t) / (1 + t);
          rt = dOff - W0 * th;
          drt = 1 - th * th;
        }
        // the repulsion, half from each end
        const tb = (lo * sr.zmax + hi) * sr.nk;
        let screen = 0, dscreen = 0;
        for (let q = 0; q < sr.nk; q++) {
          const e = sr.a[tb + q] * Math.exp(-sr.b[tb + q] * r);
          screen += e;
          dscreen -= sr.b[tb + q] * e;
        }
        const [s, ds] = switchFn(r, 0, sw0);
        const C = 0.5 * KE * za * zb;
        erep += (C * s * cut * screen) / r;
        const de = C * ((ds * cut * screen + s * dcut * screen + s * cut * dscreen) / r - (s * cut * screen) / (r * r));
        Pf.set([cut * sr.invNc, rt, ux, uy, uz], a * 5);
        slot.set([r, dcut * sr.invNc, drt, de, ux, uy, uz], a * 7);
      }
    return { Pf, erep };
  }

  // the long range over all pairs within its cutoff: energy, d/dR, and d/d(q, a0, c6)
  function longRange(x, q, a0, c6, gR) {
    const gq = new Float64Array(n), ga = new Float64Array(n), gc = new Float64Array(n);
    const phi = pbc ? pbcBundle.phi : lr.phi;
    const rTab = pbc ? pbcBundle.rcLrEff : lr.rTab;
    const sp = phi.spacing, ni = PAIR_INTERVALS;
    const rcl = pbc ? pbcBundle.rcLrEff : model.rcLr, fc = -1 / (rcl * rcl);
    const dstartEff = pbc ? pbcBundle.dstart : lr.dstart;
    const al = new Float64Array(n), cc = new Float64Array(n);
    for (let i = 0; i < n; i++) { al[i] = lr.alphas[z[i] - 1] * a0[i]; cc[i] = lr.c6[z[i] - 1] * c6[i]; }
    const [b0, b1, b2, b3] = GAMMA_FIT;
    let e = 0;
    for (let i = 0; i < n; i++)
      for (let j = i + 1; j < n; j++) {
        let dx = x[3 * j] - x[3 * i], dy = x[3 * j + 1] - x[3 * i + 1], dz = x[3 * j + 2] - x[3 * i + 2];
        if (pbc) [dx, dy, dz] = pbc.mic(dx, dy, dz);
        const r = Math.sqrt(dx * dx + dy * dy + dz * dz);
        if (!(r < rcl)) continue;
        let dEdr = 0;
        if (lr.elec) {
          let ph, dph;
          if (r > rTab) {
            const inv = 1 / r;
            const [f, df] = switchFn(r, 0.45 * rcl, rcl);
            ph = inv - 1 / rcl - (1 - f) * fc * (r - rcl);
            dph = -inv * inv - (1 - f) * fc + df * fc * (r - rcl);
          } else {
            const t = r / sp;
            const i0 = Math.min(Math.max(Math.floor(t), 0), ni - 1);
            const u = t - i0, u2 = u * u, u3 = u2 * u;
            const f0 = phi.phi[i0], f1 = phi.phi[i0 + 1], d0 = phi.dphi[i0], d1 = phi.dphi[i0 + 1];
            ph = (2 * u3 - 3 * u2 + 1) * f0 + (3 * u2 - 2 * u3) * f1 + sp * ((u3 - 2 * u2 + u) * d0 + (u3 - u2) * d1);
            dph = ((6 * u2 - 6 * u) * (f0 - f1)) / sp + (3 * u2 - 4 * u + 1) * d0 + (3 * u2 - 2 * u) * d1;
          }
          e += KE * q[i] * q[j] * ph;
          gq[i] += KE * q[j] * ph;
          gq[j] += KE * q[i] * ph;
          dEdr += KE * q[i] * q[j] * dph;
        }
        if (lr.disp) {
          const A = al[i], Bb = al[j], Ca = cc[i], Cb = cc[j];
          const D = A * A * Cb + Bb * Bb * Ca;
          const c6p = (2 * Ca * Cb * A * Bb) / D;
          const s = 0.5 * (A + Bb);
          const a17 = Math.exp(Math.log(s) / 7);
          const rv = lr.fs * a17;
          const sg = ((b3 * rv + b2) * rv + b1) * rv + b0;
          const dsg = (3 * b3 * rv + 2 * b2) * rv + b1;
          const ig = 2 * sg * sg;
          const p = lr.gsc * 5.08 * a17;
          const R = r / BOHR;
          const R2 = R * R, p2 = p * p;
          const R6 = R2 * R2 * R2, p6 = p2 * p2 * p2;
          const R8 = R6 * R2, p8 = p6 * p2, R10 = R8 * R2, p10 = p8 * p2;
          const T6 = 1 / (R6 + p6), T8 = 1 / (R8 + p8), T10 = 1 / (R10 + p10);
          const T = T6 + 5 * ig * T8 + (245 / 8) * ig * ig * T10;
          const v = -c6p * T;
          const [w, dw] = switchFn(r, dstartEff, rcl);
          e += HARTREE * w * v;
          // d/d R (Bohr), p and ig
          const dTdR = -6 * R ** 5 * T6 * T6 - 5 * ig * 8 * R ** 7 * T8 * T8 - (245 / 8) * ig * ig * 10 * R ** 9 * T10 * T10;
          const dTdp = -6 * p ** 5 * T6 * T6 - 5 * ig * 8 * p ** 7 * T8 * T8 - (245 / 8) * ig * ig * 10 * p ** 9 * T10 * T10;
          const dTdig = 5 * T8 + (245 / 4) * ig * T10;
          dEdr += HARTREE * (dw * v + (w * -c6p * dTdR) / BOHR);
          const dvda17 = -c6p * (dTdig * 4 * sg * dsg * lr.fs + dTdp * lr.gsc * 5.08);
          const da17 = (0.5 * (1 / 7) * a17) / s;
          const k = HARTREE * w;
          const gA = k * (-T * c6p * (1 / A - (2 * A * Cb) / D) + dvda17 * da17);
          const gB = k * (-T * c6p * (1 / Bb - (2 * Bb * Ca) / D) + dvda17 * da17);
          const gCa = k * (-T * c6p * (1 / Ca - (Bb * Bb) / D));
          const gCb = k * (-T * c6p * (1 / Cb - (A * A) / D));
          ga[i] += gA * lr.alphas[z[i] - 1];
          ga[j] += gB * lr.alphas[z[j] - 1];
          gc[i] += gCa * lr.c6[z[i] - 1];
          gc[j] += gCb * lr.c6[z[j] - 1];
        }
        const fx = (dEdr * dx) / r, fy = (dEdr * dy) / r, fz = (dEdr * dz) / r;
        gR[3 * i] -= fx; gR[3 * i + 1] -= fy; gR[3 * i + 2] -= fz;
        gR[3 * j] += fx; gR[3 * j + 1] += fy; gR[3 * j + 2] += fz;
      }
    return { e, gq, ga, gc };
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
      c6[i] = qa[4 * i + 2] / pi[4];
      gq[i] = lro[8 * i + 2];
      ga[i] = lro[8 * i + 3] * pi[3];
      gc[i] = lro[8 * i + 4] * pi[4];
    }
    return { q, a0, c6, raw, gq, ga, gc };
  }

  let busy = null;
  // the rows, geometry and force sums here (options.geometry or options.lr 'js')
  const evaluateHost = async (positions, debug) => {
    // one evaluation at a time per system: the buffers are shared
    while (busy) await busy;
    let done;
    busy = new Promise((r) => (done = r));
    try {
      if (perm) applyOrder(null);
      const t = [performance.now()];
      const x = Float64Array.from(positions);
      await rows(x);
      const { Pf, erep } = geometry(x);
      const idx = new Int32Array(2 * n * K + n);
      idx.set(nbr, 0);
      idx.set(rev, n * K);
      idx.set(cnt, 2 * n * K);
      device.queue.writeBuffer(IDX, 0, idx);
      device.queue.writeBuffer(P, 0, Pf);
      const gR = new Float64Array(3 * n);
      let ho, sg, elr = 0, info = null;
      if (options.lr === 'js') {
        const hoR = getHoRead();
        encode(groups.f, null, (enc) => enc.copyBufferToBuffer(buf.HO, 0, hoR, 0, 16 * n));
        t.push(performance.now());
        await hoR.mapAsync(GPUMapMode.READ);
        t.push(performance.now());
        ho = new Float32Array(hoR.getMappedRange().slice(0));
        hoR.unmap();
        // the equilibrated charges, the long range, the heads' cotangents
        const raw = new Float64Array(n), a0 = new Float64Array(n), c6 = new Float64Array(n);
        const apre = new Float64Array(n), cpre = new Float64Array(n);
        for (let i = 0; i < n; i++) {
          const zi = z[i];
          raw[i] = ho[4 * i + 1] + hb[1] + he.eq[zi];
          apre[i] = ho[4 * i + 2] + hb[2] + he.ea[zi];
          cpre[i] = ho[4 * i + 3] + hb[3] + he.ec[zi];
          a0[i] = Math.abs(apre[i]);
          c6[i] = Math.abs(cpre[i]);
        }
        const shift = (charge - raw.reduce((s, v) => s + v, 0)) / n;
        const q = raw.map((v) => v + shift);
        const L_ = longRange(x, q, a0, c6, gR);
        elr = L_.e;
        const mq = L_.gq.reduce((s, v) => s + v, 0) / n;
        const gh = new Float32Array(4 * n);
        for (let i = 0; i < n; i++)
          gh.set([he.scale[z[i]], L_.gq[i] - mq, Math.sign(apre[i]) * L_.ga[i], Math.sign(cpre[i]) * L_.gc[i]], 4 * i);
        device.queue.writeBuffer(buf.GH, 0, gh);
        info = { q, a0, c6, raw, gq: L_.gq, ga: L_.ga, gc: L_.gc };
        sgRead ??= keep(device.createBuffer({ size: 20 * n * K, usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST }));
        encode(groups.b, (enc) => enc.clearBuffer(SGA), (enc) => enc.copyBufferToBuffer(SG, 0, sgRead, 0, 20 * n * K));
        t.push(performance.now());
        await sgRead.mapAsync(GPUMapMode.READ);
        t.push(performance.now());
        sg = new Float32Array(sgRead.getMappedRange().slice(0));
        sgRead.unmap();
      } else {
        // positions about their centroid (float64 first): the long range differences them in float32
        const c = [0, 0, 0];
        for (let i = 0; i < n; i++) for (let a = 0; a < 3; a++) c[a] += x[3 * i + a] / n;
        const pos = new Float32Array(4 * n);
        for (let i = 0; i < n; i++) for (let a = 0; a < 3; a++) pos[4 * i + a] = x[3 * i + a] - c[a];
        device.queue.writeBuffer(buf.POS, 0, pos);
        allRead ??= keep(device.createBuffer({ size: 48 * n + 20 * n * K, usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST }));
        encode(groups.all, (enc) => enc.clearBuffer(SGA), (enc) => {
          enc.copyBufferToBuffer(buf.HO, 0, allRead, 0, 16 * n);
          enc.copyBufferToBuffer(buf.LRO, 0, allRead, 16 * n, 32 * n);
          enc.copyBufferToBuffer(SG, 0, allRead, 48 * n, 20 * n * K);
        });
        t.push(performance.now());
        await allRead.mapAsync(GPUMapMode.READ);
        t.push(performance.now());
        const all = new Float32Array(allRead.getMappedRange().slice(0));
        allRead.unmap();
        ho = all.subarray(0, 4 * n);
        const lro = all.subarray(4 * n, 12 * n);
        sg = all.subarray(12 * n);
        for (let i = 0; i < n; i++) {
          elr += lro[8 * i] + lro[8 * i + 1];
          for (let a = 0; a < 3; a++) gR[3 * i + a] += lro[8 * i + 5 + a];
        }
        if (debug) info = lrInfo(ho, lro, await readBack(buf.QA, 4 * n));
      }
      let eloc = 0;
      for (let i = 0; i < n; i++) eloc += (ho[4 * i] + hb[0]) * he.scale[z[i]] + he.offset[z[i]];
      // the pairs' geometry: forces
      for (let i = 0; i < n; i++)
        for (let k = 0; k < cnt[i]; k++) {
          const a = i * K + k, j = nbr[a];
          const o = a * 7, r = slot[o], dce = slot[o + 1], drt = slot[o + 2], drep = slot[o + 3];
          const ux = slot[o + 4], uy = slot[o + 5], uz = slot[o + 6];
          const gr = sg[a * 5] * dce + sg[a * 5 + 1] * drt + drep;
          const gux = sg[a * 5 + 2], guy = sg[a * 5 + 3], guz = sg[a * 5 + 4];
          const gu = gux * ux + guy * uy + guz * uz;
          const gdx = gr * ux + (gux - gu * ux) / r, gdy = gr * uy + (guy - gu * uy) / r, gdz = gr * uz + (guz - gu * uz) / r;
          gR[3 * i] -= gdx; gR[3 * i + 1] -= gdy; gR[3 * i + 2] -= gdz;
          gR[3 * j] += gdx; gR[3 * j + 1] += gdy; gR[3 * j + 2] += gdz;
        }
      const energy = eloc + erep + elr;
      const forces = gR.map((v) => -v);
      t.push(performance.now());
      // host: before and after each wait on the GPU (one or two)
      let host = t[1] - t[0], wait = 0;
      for (let k = 1; k + 1 < t.length; k += 2) { wait += t[k + 1] - t[k]; host += t[k + 2] - t[k + 1]; }
      evaluate.timing = { host, wait, total: t[t.length - 1] - t[0] };
      if (debug) return { energy, forces, parts: { e_loc: eloc, e_rep: erep, e_lr: elr }, ...info, K, read: (b, len) => readBack(b, len), buffers: { buf, per, SG } };
      return { energy, forces };
    } finally {
      busy = null;
      done();
    }
  };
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
  let perm = null;
  function mortonOrder(x) {
    const spread = (v) => {
      v &= 0x3ff;
      v = (v | (v << 16)) & 0x030000ff;
      v = (v | (v << 8)) & 0x0300f00f;
      v = (v | (v << 4)) & 0x030c30c3;
      return (v | (v << 2)) & 0x09249249;
    };
    const keys = new Uint32Array(n);
    const ord = Int32Array.from({ length: n }, (_, i) => i);
    if (pbc) {
      const { invA, invB, invC } = pbc;
      for (let i = 0; i < n; i++) {
        const px = x[3 * i], py = x[3 * i + 1], pz = x[3 * i + 2];
        let fa = px * invA[0] + py * invA[1] + pz * invA[2];
        let fb = px * invB[0] + py * invB[1] + pz * invB[2];
        let fc = px * invC[0] + py * invC[1] + pz * invC[2];
        fa -= Math.floor(fa); fb -= Math.floor(fb); fc -= Math.floor(fc);
        const ix = Math.min(1023, Math.max(0, (fa * 1024) | 0));
        const iy = Math.min(1023, Math.max(0, (fb * 1024) | 0));
        const iz = Math.min(1023, Math.max(0, (fc * 1024) | 0));
        keys[i] = spread(ix) | (spread(iy) << 1) | (spread(iz) << 2);
      }
    } else {
      let x0 = Infinity, y0 = Infinity, z0 = Infinity, x1 = -Infinity, y1 = -Infinity, z1 = -Infinity;
      for (let i = 0; i < n; i++) {
        const px = x[3 * i], py = x[3 * i + 1], pz = x[3 * i + 2];
        if (px < x0) x0 = px; if (px > x1) x1 = px;
        if (py < y0) y0 = py; if (py > y1) y1 = py;
        if (pz < z0) z0 = pz; if (pz > z1) z1 = pz;
      }
      const sx = 1023 / Math.max(x1 - x0, 1e-6), sy = 1023 / Math.max(y1 - y0, 1e-6), sz = 1023 / Math.max(z1 - z0, 1e-6);
      for (let i = 0; i < n; i++) {
        const ix = Math.min(1023, Math.max(0, ((x[3 * i] - x0) * sx) | 0));
        const iy = Math.min(1023, Math.max(0, ((x[3 * i + 1] - y0) * sy) | 0));
        const iz = Math.min(1023, Math.max(0, ((x[3 * i + 2] - z0) * sz) | 0));
        keys[i] = spread(ix) | (spread(iy) << 1) | (spread(iz) << 2);
      }
    }
    ord.sort((a, b) => keys[a] - keys[b]);
    return ord;
  }
  function applyOrder(newPerm) {
    if (!perm && !newPerm) return;
    perm = newPerm;
    const paP = new Float32Array(8 * n), zbP = new Uint32Array(n), elP = new Uint32Array(2 * n);
    for (let i = 0; i < n; i++) {
      const oi = perm ? perm[i] : i, e = elem[oi];
      paP.set(pa.subarray(8 * oi, 8 * oi + 8), 8 * i);
      zbP[i] = z[oi];
      elP[2 * i] = e * NT;
      elP[2 * i + 1] = e;
    }
    device.queue.writeBuffer(buf.PA, 0, paP);
    device.queue.writeBuffer(buf.ZB, 0, zbP);
    device.queue.writeBuffer(buf.EL, 0, elP);
    if (!pairs) {
      const x0P = new Float32Array(n * 5 * F);
      for (let i = 0; i < n; i++) {
        const oi = perm ? perm[i] : i;
        x0P.set(X0.subarray(oi * 5 * F, (oi + 1) * 5 * F), i * 5 * F);
      }
      device.queue.writeBuffer(buf.X0, 0, x0P);
    }
  }
  // positions about c as hi + lo float32 pairs (wrapped into [-0.5, 0.5)^3 under PBC when wrap=true)
  function putPositions(x, c, wrap = false) {
    const hi = new Float32Array(4 * n), lo = new Float32Array(4 * n);
    for (let i = 0; i < n; i++) {
      const oi = perm ? perm[i] : i;
      const pt = wrap && pbc
        ? pbc.mic(x[3 * oi], x[3 * oi + 1], x[3 * oi + 2])
        : [x[3 * oi] - c[0], x[3 * oi + 1] - c[1], x[3 * oi + 2] - c[2]];
      for (let a = 0; a < 3; a++) {
        const v = pt[a], h = Math.fround(v);
        hi[4 * i + a] = h;
        lo[4 * i + a] = v - h;
      }
    }
    device.queue.writeBuffer(buf.POS, 0, hi);
    device.queue.writeBuffer(buf.XL, 0, lo);
  }
  const clearStatus = (step = 0) => device.queue.writeBuffer(buf.ST, 0, new Uint32Array([0, 0, step, 0, 1, 0, 0, 0]));
  const dispatch = (pass, [pipe, group, dims]) => {
    pass.setPipeline(pipe);
    pass.setBindGroup(0, group);
    pass.dispatchWorkgroups(...(dims ?? [gx, gy]));
  };
  const lock = async () => {
    while (busy) await busy;
    let done;
    busy = new Promise((r) => (done = r));
    return () => { busy = null; done(); };
  };

  const evaluateGPU = async (positions, debug) => {
    const unlock = await lock();
    try {
      const t = [performance.now()];
      const x = Float64Array.from(positions);
      // the first evaluation: rows here size K (and find atoms at one position)
      if (!IDX) await sizeRows(mostNeighbours(x));
      if (debug) { if (perm) applyOrder(null); }
      else if (!perm && n >= 64) applyOrder(mortonOrder(x));
      if (pbc) device.queue.writeBuffer(buf.PBCS, 0, packPbcState(pbc, { scaleMin: minCellScale }));
      putPositions(x, pbc ? [0, 0, 0] : centroid(x), Boolean(pbc));
      let energy = offsetSum, virial;
      const forces = new Float64Array(3 * n);
      for (;;) {
        clearStatus();
        encode(groups.gpu, null, (enc) => {
          enc.copyBufferToBuffer(buf.FE, 0, feRead, 0, 16 * n);
          enc.copyBufferToBuffer(buf.ST, 0, feRead, 16 * n, 32);
          if (pbc) enc.copyBufferToBuffer(buf.VIR, 0, feRead, 16 * n + 32, 4 * n);
        });
        t.push(performance.now());
        await feRead.mapAsync(GPUMapMode.READ);
        t.push(performance.now());
        const mapped = feRead.getMappedRange();
        const st = new Uint32Array(mapped, 16 * n, 8);
        const st0 = st[0], st1 = st[1];
        most = Math.max(most, st0);
        if (st1 & 1) { feRead.unmap(); throw Error(FAULT_SAME); }
        if (st1 & 2) { feRead.unmap(); await sizeRows(st0); continue; }
        const fe = new Float32Array(mapped, 0, 4 * n);
        energy = offsetSum;
        for (let i = 0; i < n; i++) {
          const oi = perm ? perm[i] : i;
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
      const sl = await readBack(SLOT, n * K * 8), ix = new Int32Array((await readBack(IDX, 2 * n * K + n)).buffer);
      let eloc = 0, erep = 0, elr = 0;
      for (let i = 0; i < n; i++) {
        eloc += (ho[4 * i] + hb[0]) * he.scale[z[i]] + he.offset[z[i]];
        elr += lro[8 * i] + lro[8 * i + 1];
        for (let k = 0; k < ix[2 * n * K + i]; k++) erep += sl[(2 * (i * K + k) + 1) * 4 + 3];
      }
      return { energy, forces, parts: { e_loc: eloc, e_rep: erep, e_lr: elr }, ...lrInfo(ho, lro, await readBack(buf.QA, 4 * n)),
        K, read: (b, len) => readBack(b, len), buffers: { buf, per, SG } };
    } finally {
      unlock();
    }
  };

  // Langevin BAOAB MD on the GPU, as browser-simulation.mjs takes it step by step in float64.
  // run: x, v (Å and Å per ASE time unit: step `from`'s positions and its velocities before its
  // second half kick; at from = 0 there is none, v are the starting velocities), mass (amu), thermal
  // (sqrt(kT/m)), dt (ASE time units), decay, noiseScale, seed, from, to, record(step). Each
  // submission takes many steps (about 50 ms of GPU work; two in flight): per step the force
  // evaluation, the second half kick, then the next step's half kick, drift, friction and noise and
  // drift. Read back: the frames kept (record(step), and `to`): onFrame(step, x, v, energy, kinetic
  // energy). Returns the last frame and its forces. A row that outgrows K (atoms crowding closer):
  // nothing moves from that step on (webgpu-kernels.mjs mdWGSL); wider rows, the same steps again.
  const md = async (run, onFrame, onProgress) => {
    const unlock = await lock();
    const flight = [], stagePool = [], mdBufs = [];
    const takeStage = (need) => {
      for (let i = 0; i < stagePool.length; i++) {
        if (stagePool[i].size >= need) return stagePool.splice(i, 1)[0];
      }
      return device.createBuffer({ size: need, usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST });
    };
    try {
      const { from, to } = run;
      const checkCancel = () => {
        if (run.isCancelled?.()) throw Object.assign(Error('Run cancelled.'), { cancelled: true });
      };
      const mdPipesReady = Promise.all([
        ensureVerletPipes(),
        model.needPipes(['stageFrameMd']),
        pbc ? pbcBundle.needPipes(['mdA', 'mdB']) : model.needPipes(['mdA', 'mdB']),
      ]);
      const x0 = Float64Array.from(run.x);
      if (!IDX) await sizeRows(mostNeighbours(x0));
      if (options.mdRows) await sizeRows(options.mdRows, 1);
      else if (K < rowWidth(most, MD_HEADROOM)) await sizeRows(most, MD_HEADROOM);
      if (n >= 64) applyOrder(mortonOrder(x0));
      const c = pbc ? [0, 0, 0] : centroid(x0);
      putPositions(x0, c);
      if (pbc) {
        device.queue.writeBuffer(buf.PBCS, 0, packPbcState(pbc, {
          barostat: run.barostat ?? null,
          scaleMin: minCellScale,
          scaleMax: 1.25,
        }));
      }
      const v4 = new Float32Array(4 * n), am = new Float32Array(4 * n), amU = new Uint32Array(am.buffer);
      let massSum = 0;
      for (let i = 0; i < n; i++) {
        const oi = perm ? perm[i] : i;
        for (let a = 0; a < 3; a++) v4[4 * i + a] = run.v[3 * oi + a];
        am.set([1 / run.mass[oi], run.thermal[oi], run.mass[oi], 0], 4 * i);
        amU[4 * i + 3] = oi;
        massSum += run.mass[oi];
      }
      device.queue.writeBuffer(buf.V, 0, v4);
      device.queue.writeBuffer(buf.AM, 0, am);
      const mu = new ArrayBuffer(32);
      new Uint32Array(mu, 0, 4).set([n, run.seed >>> 0, 0, 0]);
      new Float32Array(mu, 16, 4).set([0.5 * run.dt, run.decay, run.noiseScale, 1 / massSum]);
      device.queue.writeBuffer(buf.MU, 0, mu);
      clearStatus(from);
      if (pbc) {
        const oneBits = new Uint32Array(new Float32Array([1.0]).buffer)[0];
        device.queue.writeBuffer(buf.ST, 20, new Uint32Array([oneBits, 0, 0]));
      }
      await mdPipesReady;
      checkCancel();
      const group = (pipe, entries) => device.createBindGroup({
        layout: pipe.getBindGroupLayout(0),
        entries: entries.map(([binding, buffer]) => ({ binding, resource: { buffer } })),
      });
      const mdAPipe = pbc ? pbcBundle.pipes.mdA : pipes.mdA;
      const mdBPipe = pbc ? pbcBundle.pipes.mdB : pipes.mdB;
      const stepA = [mdAPipe, group(mdAPipe, pbc
        ? [[0, buf.MU], [1, buf.POS], [2, buf.XL], [3, buf.V], [4, buf.FE], [5, buf.AM], [6, buf.ST], [7, buf.POS_REF], [8, buf.XL_REF], [9, buf.PBCS]]
        : [[0, buf.MU], [1, buf.POS], [2, buf.XL], [3, buf.V], [4, buf.FE], [5, buf.AM], [6, buf.ST], [7, buf.POS_REF], [8, buf.XL_REF]]), [1, 1]];
      const stepB = [mdBPipe, group(mdBPipe, pbc
        ? [[0, buf.MU], [3, buf.V], [4, buf.FE], [5, buf.AM], [6, buf.ST], [7, buf.VIR], [8, buf.PBCS]]
        : [[0, buf.MU], [3, buf.V], [4, buf.FE], [5, buf.AM], [6, buf.ST]]), [1, 1]];
      const frameBytes = 64 * n + 32;
      const frameU = upload(device, new Uint32Array([n, frameBytes >> 4, 0, 0]), GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST);
      const frameMeta = zeros(device, 4);
      mdBufs.push(frameU, frameMeta);
      let gpuStage = null, stepStage = null;
      const ensureGpuStage = (nFrames) => {
        if (!options.stageFrame) return null;
        const need = Math.max(frameBytes, nFrames * frameBytes);
        if (!gpuStage || gpuStage.size < need) {
          const alloc = Math.min(device.limits.maxStorageBufferBindingSize, Math.max(need, Math.min(32, Math.max(1, nFrames)) * frameBytes));
          if (alloc < need) return null;
          gpuStage = device.createBuffer({ size: alloc, usage: STORAGE() });
          mdBufs.push(gpuStage);
          stepStage = [pipes.stageFrameMd, group(pipes.stageFrameMd, [
            [0, frameU], [1, buf.POS], [2, buf.XL], [3, buf.FE], [4, buf.ST], [5, gpuStage], [6, frameMeta], [7, buf.V],
          ]), [1, 1]];
        }
        return stepStage;
      };
      const kept = (s) => s > from && (s === to || run.record(s));
      // interactive UI runs use ~28 ms submissions (~35 Hz live preview); headless batches use ~50 ms
      const targetMs = onProgress ? 28 : 50;
      const perStep = (ms) => Math.max(4, Math.min(2000, Math.round(targetMs / ms)));
      let next = from, per = perStep(evaluate.timing?.total ?? 10), rate = null, since = performance.now(), last = null;
      let widened = 0, lastStep = from, lastPos = null;
      const submit = () => {
        const first = next, end = Math.min(to, first + per - 1);
        const frames = [];
        for (let s = first; s <= end; s++) if (kept(s)) frames.push(s);
        const preview = Boolean(onProgress) && frames.length === 0;
        // per frame POS | XL | V | FE | ST; ST at the end (plus POS when streaming live preview)
        const readBytes = frames.length * frameBytes + 32 + (preview ? 16 * n : 0);
        const stage = takeStage(readBytes);
        const enc = device.createCommandEncoder();
        const stager = frames.length > 0 ? ensureGpuStage(frames.length) : null;
        if (stager) enc.clearBuffer(frameMeta, 0, 16);
        let pass = enc.beginComputePass(), f = 0;
        for (let s = first; s <= end; s++) {
          for (const item of groups.mdGpu) dispatch(pass, item);
          dispatch(pass, stepB);
          if (frames[f] === s) {
            if (stager) {
              dispatch(pass, stager);
              f++;
            } else {
              pass.end();
              const o = f++ * frameBytes;
              enc.copyBufferToBuffer(buf.POS, 0, stage, o, 16 * n);
              enc.copyBufferToBuffer(buf.XL, 0, stage, o + 16 * n, 16 * n);
              enc.copyBufferToBuffer(buf.V, 0, stage, o + 32 * n, 16 * n);
              enc.copyBufferToBuffer(buf.FE, 0, stage, o + 48 * n, 16 * n);
              enc.copyBufferToBuffer(buf.ST, 0, stage, o + 64 * n, 32);
              pass = s < end || s < to ? enc.beginComputePass() : null;
            }
          }
          if (s < to) dispatch(pass, stepA);
        }
        if (pass) pass.end();
        const stOffset = frames.length * frameBytes;
        if (stager) enc.copyBufferToBuffer(gpuStage, 0, stage, 0, stOffset);
        enc.copyBufferToBuffer(buf.ST, 0, stage, stOffset, 32);
        if (preview) enc.copyBufferToBuffer(buf.POS, 0, stage, stOffset + 32, 16 * n);
        device.queue.submit([enc.finish()]);
        flight.push({ first, end, frames, preview, readBytes, stage, mapped: stage.mapAsync(GPUMapMode.READ).then(() => true, () => false) });
        next = end + 1;
      };
      while (next <= to || flight.length) {
        if (run.isCancelled?.()) break;
        if (!flight.length && next <= to && run.isPaused?.()) {
          await run.waitIfPaused(() => onProgress?.(lastStep, lastPos, true));
          if (run.isCancelled?.()) break;
          since = performance.now();
        }
        while (flight.length < (run.isPaused?.() || run.isCancelled?.() ? 0 : 2) && next <= to) {
          submit();
          if (run.isPaused?.() || run.isCancelled?.()) break;
        }
        if (!flight.length) continue;
        const b = flight.shift();
        if (!(await b.mapped)) {
          if (run.isCancelled?.()) break;
          throw Error('The GPU did not return the MD steps.');
        }
        if (run.isCancelled?.()) {
          b.stage.unmap();
          if (stagePool.length < 3) stagePool.push(b.stage); else b.stage.destroy();
          break;
        }
        const data = b.stage.getMappedRange().slice(0, b.readBytes);
        b.stage.unmap();
        if (stagePool.length < 3) stagePool.push(b.stage); else b.stage.destroy();
        // steps per submission: about 50 ms of GPU work at the rate so far
        const now = performance.now(), ms = (now - since) / (b.end - b.first + 1);
        since = now;
        rate = rate === null ? ms : 0.5 * (rate + ms);
        per = perStep(rate);
        let fault = null;
        for (let f = 0; f <= b.frames.length; f++) {
          const o = f * frameBytes, so = f < b.frames.length ? o + 64 * n : o;
          const st = new Uint32Array(data, so, 8);
          if (st[1]) { fault = { bits: st[1], step: st[2], most: st[0] }; break; }
          if (f === b.frames.length) break;
          const hi = new Float32Array(data, o, 4 * n), lo = new Float32Array(data, o + 16 * n, 4 * n);
          const vv = new Float32Array(data, o + 32 * n, 4 * n), fe = new Float32Array(data, o + 48 * n, 4 * n);
          const xs = new Float64Array(3 * n), vs = new Float64Array(3 * n), fs = new Float64Array(3 * n);
          let energy = offsetSum;
          for (let i = 0; i < n; i++) {
            const oi = perm ? perm[i] : i;
            energy += fe[4 * i + 3];
            for (let a = 0; a < 3; a++) {
              xs[3 * oi + a] = hi[4 * i + a] + lo[4 * i + a] + c[a];
              vs[3 * oi + a] = vv[4 * i + a];
              fs[3 * oi + a] = fe[4 * i + a];
            }
          }
          if (!Number.isFinite(energy)) throw Error(FAULT_NAN);
          const stF = new Float32Array(data, so, 8);
          const cellScale = pbc ? (stF[5] + stF[6] || 1) : 1;
          const frameCell = pbc ? pbc.scaleCell(cellScale) : undefined;
          const pressureBar = pbc ? stF[7] : undefined;
          last = { step: b.frames[f], x: xs, v: vs, energy, forces: fs, ...(frameCell ? { cell: frameCell, pressure_bar: pressureBar } : {}) };
          lastStep = last.step;
          lastPos = xs;
          onFrame(last.step, xs, vs, energy, stF[3], frameCell, pressureBar);
        }
        if (!fault && b.preview) {
          const stEndF = new Float32Array(data, b.frames.length * frameBytes, 8);
          const prevCell = pbc ? pbc.scaleCell(stEndF[5] + stEndF[6] || 1) : undefined;
          const hi = new Float32Array(data, b.frames.length * frameBytes + 32, 4 * n);
          const xp = new Float64Array(3 * n);
          for (let i = 0; i < n; i++) {
            const oi = perm ? perm[i] : i;
            for (let a = 0; a < 3; a++) xp[3 * oi + a] = hi[4 * i + a] + c[a];
          }
          lastStep = b.end;
          lastPos = xp;
          onProgress(b.end, xp, false, prevCell);
        }
        if (fault) {
          // void from the faulty step on: the submission in flight ends first
          for (const q of flight) { await q.mapped; q.stage.destroy(); }
          flight.length = 0;
          if (fault.bits & 1) throw Error(FAULT_SAME);
          if (fault.bits & 4) throw Error(FAULT_NAN);
          if (++widened > 16) throw Error('The neighbour rows keep outgrowing their width.');
          await sizeRows(fault.most, MD_HEADROOM);
          device.queue.writeBuffer(buf.ST, 0, new Uint32Array([0, 0]));
          device.queue.writeBuffer(buf.ST, 16, new Uint32Array([1]));
          next = fault.step;
        }
      }
      checkCancel();
      return { ...last, msPerStep: rate, widened };
    } finally {
      for (const q of flight) q.stage.destroy();
      for (const s of stagePool) s.destroy();
      for (const b of mdBufs) b.destroy();
      unlock();
    }
  };

  // GPU-resident ASE L-BFGS (m = 20, H0 = 1/70, max atom step 0.15 Å, fixed-cell PBC or free space).
  // run: x (step 0 positions [3n]), forces (step 0 forces [3n]), steps (max steps), fmax (eV/Å),
  // record(step), isPaused, isCancelled, waitIfPaused.
  const optimize = async (run, onFrame, onProgress) => {
    const unlock = await lock();
    const flight = [], stagePool = [], optBufs = [];
    const takeStage = (need) => {
      for (let i = 0; i < stagePool.length; i++) {
        if (stagePool[i].size >= need) return stagePool.splice(i, 1)[0];
      }
      return device.createBuffer({ size: need, usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST });
    };
    try {
      const to = run.steps;
      const checkCancel = () => {
        if (run.isCancelled?.()) throw Object.assign(Error('Run cancelled.'), { cancelled: true });
      };
      const optPipesReady = Promise.all([
        ensureVerletPipes(),
        model.needPipes(['lbfgsCheck', 'lbfgsStep', 'stageFrameOpt']),
      ]);
      const x0 = Float64Array.from(run.x);
      if (!IDX) await sizeRows(mostNeighbours(x0));
      if (options.mdRows) await sizeRows(options.mdRows, 1);
      else if (K < rowWidth(most, MD_HEADROOM)) await sizeRows(most, MD_HEADROOM);
      if (!perm && n >= 64) applyOrder(mortonOrder(x0));
      const c = pbc ? [0, 0, 0] : centroid(x0);
      putPositions(x0, c);
      if (pbc) device.queue.writeBuffer(buf.PBCS, 0, packPbcState(pbc, { scaleMin: minCellScale }));
      const fe0 = new Float32Array(4 * n);
      for (let i = 0; i < n; i++) {
        const oi = perm ? perm[i] : i;
        fe0[4 * i] = run.forces[3 * oi];
        fe0[4 * i + 1] = run.forces[3 * oi + 1];
        fe0[4 * i + 2] = run.forces[3 * oi + 2];
      }
      device.queue.writeBuffer(buf.FE, 0, fe0);
      clearStatus(0);
      const optU = device.createBuffer({ size: 32, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
      const optWork = zeros(device, (3 + 40) * n * 4);
      const optState = zeros(device, 64);
      optBufs.push(optU, optWork, optState);
      const ou = new ArrayBuffer(32);
      new Uint32Array(ou, 0, 4).set([n, 20, 0, 0]);
      new Float32Array(ou, 16, 4).set([run.fmax * run.fmax, run.maxStep ?? 0.15, 1 / 70, 0]);
      device.queue.writeBuffer(optU, 0, ou);
      await optPipesReady;
      checkCancel();
      const group = (pipe, entries) => device.createBindGroup({
        layout: pipe.getBindGroupLayout(0),
        entries: entries.map(([binding, buffer]) => ({ binding, resource: { buffer } })),
      });
      const stepCheck = [pipes.lbfgsCheck, group(pipes.lbfgsCheck, [[0, optU], [1, buf.FE], [2, buf.ST]]), [1, 1]];
      const stepAdvance = [pipes.lbfgsStep, group(pipes.lbfgsStep, [
        [0, optU], [1, buf.POS], [2, buf.XL], [3, buf.FE], [4, buf.ST],
        [5, buf.POS_REF], [6, buf.XL_REF], [7, optWork], [8, optState],
      ]), [1, 1]];
      const frameBytes = 48 * n + 32;
      const frameU = upload(device, new Uint32Array([n, frameBytes >> 4, 0, 0]), GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST);
      const frameMeta = zeros(device, 4);
      optBufs.push(frameU, frameMeta);
      let gpuStage = null, stepStage = null;
      const ensureGpuStage = (nFrames) => {
        if (!options.stageFrame) return null;
        const need = Math.max(frameBytes, nFrames * frameBytes);
        if (!gpuStage || gpuStage.size < need) {
          const alloc = Math.min(device.limits.maxStorageBufferBindingSize, Math.max(need, Math.min(32, Math.max(1, nFrames)) * frameBytes));
          if (alloc < need) return null;
          gpuStage = device.createBuffer({ size: alloc, usage: STORAGE() });
          optBufs.push(gpuStage);
          stepStage = [pipes.stageFrameOpt, group(pipes.stageFrameOpt, [
            [0, frameU], [1, buf.POS], [2, buf.XL], [3, buf.FE], [4, buf.ST], [5, gpuStage], [6, frameMeta],
          ]), [1, 1]];
        }
        return stepStage;
      };
      const kept = (s) => s === to || run.record(s);
      const targetMs = onProgress ? 24 : 40;
      const maxPer = n < 64 ? 16 : 32;
      const perStep = (ms) => Math.max(4, Math.min(maxPer, Math.round(targetMs / ms)));
      let next = 1, needInitStep = true, per = perStep(evaluate.timing?.total ?? 5), rate = null, since = performance.now(), last = null;
      let widened = 0, lastStep = 0, lastPos = null, converged = false;
      const unpackFrame = (data, o) => {
        const hi = new Float32Array(data, o, 4 * n), lo = new Float32Array(data, o + 16 * n, 4 * n);
        const fe = new Float32Array(data, o + 32 * n, 4 * n);
        const xs = new Float64Array(3 * n), fs = new Float64Array(3 * n);
        let energy = offsetSum;
        for (let i = 0; i < n; i++) {
          const oi = perm ? perm[i] : i;
          energy += fe[4 * i + 3];
          for (let a = 0; a < 3; a++) {
            xs[3 * oi + a] = hi[4 * i + a] + lo[4 * i + a] + c[a];
            fs[3 * oi + a] = fe[4 * i + a];
          }
        }
        if (!Number.isFinite(energy)) throw Error(FAULT_NAN);
        return { xs, fs, energy };
      };
      const submit = () => {
        const first = next, end = Math.min(to, first + per - 1);
        const frames = [];
        for (let s = first; s <= end; s++) if (kept(s)) frames.push(s);
        const tailSnap = frames.at(-1) !== end;
        const totalFrames = frames.length + (tailSnap ? 1 : 0);
        const readBytes = totalFrames * frameBytes;
        const stage = takeStage(readBytes);
        const enc = device.createCommandEncoder();
        const stager = totalFrames > 0 ? ensureGpuStage(totalFrames) : null;
        if (stager) enc.clearBuffer(frameMeta, 0, 16);
        let pass = enc.beginComputePass(), f = 0;
        if (needInitStep) {
          dispatch(pass, stepAdvance);
          needInitStep = false;
        }
        for (let s = first; s <= end; s++) {
          for (const item of groups.mdGpu) dispatch(pass, item);
          dispatch(pass, stepCheck);
          if (frames[f] === s) {
            if (stager) {
              dispatch(pass, stager);
              f++;
            } else {
              pass.end();
              const o = f++ * frameBytes;
              enc.copyBufferToBuffer(buf.POS, 0, stage, o, 16 * n);
              enc.copyBufferToBuffer(buf.XL, 0, stage, o + 16 * n, 16 * n);
              enc.copyBufferToBuffer(buf.FE, 0, stage, o + 32 * n, 16 * n);
              enc.copyBufferToBuffer(buf.ST, 0, stage, o + 48 * n, 32);
              pass = s < end || s < to ? enc.beginComputePass() : null;
            }
          }
          if (tailSnap && s === end && stager) dispatch(pass, stager);
          if (s < to) dispatch(pass, stepAdvance);
        }
        if (pass) pass.end();
        if (stager) {
          enc.copyBufferToBuffer(gpuStage, 0, stage, 0, readBytes);
        } else if (tailSnap) {
          const o = frames.length * frameBytes;
          enc.copyBufferToBuffer(buf.POS, 0, stage, o, 16 * n);
          enc.copyBufferToBuffer(buf.XL, 0, stage, o + 16 * n, 16 * n);
          enc.copyBufferToBuffer(buf.FE, 0, stage, o + 32 * n, 16 * n);
          enc.copyBufferToBuffer(buf.ST, 0, stage, o + 48 * n, 32);
        }
        device.queue.submit([enc.finish()]);
        flight.push({ first, end, frames, tailSnap, readBytes, stage, mapped: stage.mapAsync(GPUMapMode.READ).then(() => true, () => false) });
        next = end + 1;
      };
      while (!converged && (next <= to || flight.length)) {
        if (run.isCancelled?.()) break;
        if (!flight.length && next <= to && run.isPaused?.()) {
          await run.waitIfPaused(() => onProgress?.(lastStep, lastPos, true));
          if (run.isCancelled?.()) break;
          since = performance.now();
        }
        while (flight.length < (run.isPaused?.() || run.isCancelled?.() ? 0 : 2) && next <= to) {
          submit();
          if (run.isPaused?.() || run.isCancelled?.()) break;
        }
        if (!flight.length) continue;
        const b = flight.shift();
        if (!(await b.mapped)) {
          if (run.isCancelled?.()) break;
          throw Error('The GPU did not return the optimization steps.');
        }
        if (run.isCancelled?.()) {
          b.stage.unmap();
          if (stagePool.length < 3) stagePool.push(b.stage); else b.stage.destroy();
          break;
        }
        const data = b.stage.getMappedRange().slice(0, b.readBytes);
        b.stage.unmap();
        if (stagePool.length < 3) stagePool.push(b.stage); else b.stage.destroy();
        const now = performance.now(), ms = (now - since) / (b.end - b.first + 1);
        since = now;
        rate = rate === null ? ms : 0.5 * (rate + ms);
        per = perStep(rate);
        let fault = null;
        const totalSlots = b.frames.length + (b.tailSnap ? 1 : 0);
        for (let f = 0; f < totalSlots; f++) {
          const o = f * frameBytes;
          const st = new Uint32Array(data, o + 48 * n, 8);
          const errBits = st[1] & 7;
          if (errBits) { fault = { bits: errBits, step: st[2], most: st[0] }; break; }
          const isConv = (st[1] & 8) !== 0;
          const actualStep = st[2];
          const isTail = f === b.frames.length;
          if (isTail) {
            if (isConv) {
              const { xs, fs, energy } = unpackFrame(data, o);
              last = { step: actualStep, x: xs, energy, forces: fs, converged: true };
              lastStep = actualStep;
              lastPos = xs;
              onFrame(actualStep, xs, energy, fs, true);
              converged = true;
              break;
            }
            if (onProgress && !b.frames.length) {
              const hi = new Float32Array(data, o, 4 * n), lo = new Float32Array(data, o + 16 * n, 4 * n);
              const xp = new Float64Array(3 * n);
              for (let i = 0; i < n; i++) {
                const oi = perm ? perm[i] : i;
                for (let a = 0; a < 3; a++) xp[3 * oi + a] = hi[4 * i + a] + lo[4 * i + a] + c[a];
              }
              lastStep = actualStep;
              lastPos = xp;
              onProgress(actualStep, xp, false);
            }
            continue;
          }
          if (isConv) {
            const { xs, fs, energy } = unpackFrame(data, o);
            last = { step: actualStep, x: xs, energy, forces: fs, converged: true };
            lastStep = actualStep;
            lastPos = xs;
            onFrame(actualStep, xs, energy, fs, true);
            converged = true;
            break;
          }
          const { xs, fs, energy } = unpackFrame(data, o);
          last = { step: actualStep, x: xs, energy, forces: fs, converged: false };
          lastStep = actualStep;
          lastPos = xs;
          onFrame(actualStep, xs, energy, fs, false);
        }
        if (converged) {
          for (const q of flight) q.stage.destroy();
          flight.length = 0;
          break;
        }
        if (fault) {
          for (const q of flight) { await q.mapped; q.stage.destroy(); }
          flight.length = 0;
          if (fault.bits & 1) throw Error(FAULT_SAME);
          if (fault.bits & 4) throw Error(FAULT_NAN);
          if (++widened > 16) throw Error('The neighbour rows keep outgrowing their width.');
          await sizeRows(fault.most, MD_HEADROOM);
          device.queue.writeBuffer(buf.ST, 0, new Uint32Array([0, 0]));
          device.queue.writeBuffer(buf.ST, 16, new Uint32Array([1]));
          next = fault.step;
        }
      }
      checkCancel();
      return last ? { ...last, msPerStep: rate, widened } : null;
    } finally {
      for (const q of flight) q.stage.destroy();
      for (const s of stagePool) s.destroy();
      for (const b of optBufs) b.destroy();
      unlock();
    }
  };

  const evaluate = (positions, debug) =>
    options.geometry === 'js' || options.lr === 'js' ? evaluateHost(positions, debug) : evaluateGPU(positions, debug);
  evaluate.free = () => { for (const b of B) b.destroy(); B.length = 0; };
  evaluate.md = md;
  evaluate.optimize = optimize;
  evaluate.model = model;
  return evaluate;
}
