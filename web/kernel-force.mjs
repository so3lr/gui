// SO3LR energies and forces from the so3lr CPU engine's C++ kernels, compiled to WebAssembly
// (browser-engine/engine.cc). One module per kernel width serves its models (S and M share one,
// L has its own); a model's tables are built from its weights when it first loads, once per
// worker. Free space, float32, one thread.
const family = { s: 'sm', m: 'sm', l: 'l' };
const modules = new Map(),
  models = new Map();

const WEIGHTS_CACHE = 'so3lr-weights-v1';
const WEIGHTS_REVALIDATE_MS = 3600_000;
const canUseWeightCache = () =>
  typeof caches !== 'undefined' &&
  typeof location !== 'undefined' &&
  location.protocol === 'https:' &&
  !['127.0.0.1', 'localhost', '[::1]'].includes(location.hostname);

async function decodeStream(response) {
  // Some static hosts deliver .gz as a file; others set Content-Encoding
  // and Fetch has already decompressed the response.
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

function instance(key) {
  const name = family[key];
  if (!modules.has(name))
    modules.set(
      name,
      import('./browser-engine/so3lr-engine-' + name + '.mjs').then((glue) => glue.default()),
    );
  return modules.get(name);
}

// precision: 0 float32 (model and positions), 2 float32 model with float64 positions
export function loadKernelModel(key, precision = 0) {
  const id = key + ':' + precision;
  if (!models.has(id)) {
    const loading = (async () => {
      const started = performance.now();
      const [module, weights] = await Promise.all([
        instance(key),
        fetchBytes(new URL('./browser-engine/so3lr-tauri-' + key + '.bin.gz', import.meta.url)),
      ]);
      const fetched = performance.now();
      const blob = module._malloc(weights.byteLength);
      module.HEAPU8.set(new Uint8Array(weights), blob);
      const model = module._so3lr_model_load(blob, weights.byteLength, precision);
      module._free(blob);
      if (!model) throw Error('Could not load SO3LR: ' + module.UTF8ToString(module._so3lr_error()));
      return {
        module,
        model,
        cutoff: module._so3lr_model_info(model, 0),
        timing: { fetchMs: fetched - started, tablesMs: module._so3lr_model_info(model, 4) },
      };
    })();
    models.set(id, loading);
    loading.catch(() => models.delete(id));
  }
  return models.get(id);
}

// evaluate(positions [3n] in Å) -> {energy (eV), forces [3n] (eV/Å)} for atoms of atomic numbers
// `species`, total charge `charge` and `unpaired` unpaired electrons (multiplicity - 1)
export async function createKernelEvaluator(key, species, charge, unpaired = 0, precision = 0) {
  const { module, model } = await loadKernelModel(key, precision);
  const n = species.length;
  const z = module._malloc(4 * n);
  module.HEAP32.set(Int32Array.from(species), z / 4);
  const system = module._so3lr_system(model, z, n, charge, unpaired);
  module._free(z);
  if (!system) throw Error('Could not set up SO3LR: ' + module.UTF8ToString(module._so3lr_error()));
  const r = module._malloc(8 * 3 * n),
    out = module._malloc(8 * (1 + 3 * n));
  function evaluate(x) {
    // HEAPF64 is replaced when the memory grows: read it at every call
    module.HEAPF64.set(x, r / 8);
    if (module._so3lr_evaluate(system, r, out))
      throw Error('SO3LR force evaluation failed: ' + module.UTF8ToString(module._so3lr_error()));
    const values = module.HEAPF64.subarray(out / 8, out / 8 + 1 + 3 * n);
    return { energy: values[0], forces: Float64Array.from(values.subarray(1)) };
  }
  let freed = false;
  evaluate.free = () => {
    if (freed) return;
    freed = true;
    module._so3lr_system_free(system);
    module._free(r);
    module._free(out);
  };
  evaluate.rows = () => module._so3lr_system_info(system, 0);
  return evaluate;
}
