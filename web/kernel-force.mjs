// SO3LR energies and forces from the so3lr CPU engine's C++ kernels, compiled to WebAssembly
// (browser-engine/engine.cc). One module per kernel width serves its models (S and M share one,
// L has its own); a model's tables are built from its weights when it first loads, once per
// worker. Free space, float32, one thread.
import { evictWeights, fetchWeights } from './download.mjs';

const family = { s: 'sm', m: 'sm', l: 'l' };
const moduleUrls = {
  sm: './browser-engine/so3lr-engine-sm.mjs',
  l: './browser-engine/so3lr-engine-l.mjs',
};
const modules = new Map(),
  models = new Map();

function instance(key) {
  const name = family[key];
  if (!modules.has(name)) {
    const loading = import(moduleUrls[name]).then((glue) => glue.default());
    modules.set(name, loading);
    loading.catch(() => modules.delete(name));
  }
  return modules.get(name);
}

function loadKernelModel(key) {
  if (!models.has(key)) {
    const loading = (async () => {
      const [module, weights] = await Promise.all([instance(key), fetchWeights(key)]);
      const blob = module._malloc(weights.byteLength);
      if (!blob) throw Error('Out of WebAssembly memory while loading SO3LR.');
      module.HEAPU8.set(new Uint8Array(weights), blob);
      const model = module._so3lr_model_load(blob, weights.byteLength, 0);   // 0: float32
      module._free(blob);
      if (!model) {
        await evictWeights(key);
        throw Error('Could not load SO3LR: ' + module.UTF8ToString(module._so3lr_error()));
      }
      return { module, model };
    })();
    models.set(key, loading);
    loading.catch(() => models.delete(key));
  }
  return models.get(key);
}

// evaluate(positions [3n] in Å) -> {energy (eV), forces [3n] (eV/Å)} for atoms of atomic numbers
// `species`, total charge `charge` and `unpaired` unpaired electrons (multiplicity - 1)
export async function createKernelEvaluator(key, species, charge, unpaired = 0) {
  const { module, model } = await loadKernelModel(key);
  const n = species.length;
  const z = module._malloc(4 * n);
  if (!z) throw Error('Out of WebAssembly memory while setting up SO3LR.');
  module.HEAP32.set(Int32Array.from(species), z / 4);
  let system = module._so3lr_system(model, z, n, charge, unpaired);
  module._free(z);
  if (!system) throw Error('Could not set up SO3LR: ' + module.UTF8ToString(module._so3lr_error()));
  const r = module._malloc(8 * 3 * n),
    out = module._malloc(8 * (1 + 3 * n));
  if (!r || !out) {
    if (r) module._free(r);
    if (out) module._free(out);
    module._so3lr_system_free(system);
    throw Error('Out of WebAssembly memory while allocating force buffers.');
  }
  const speciesArr = Int32Array.from(species);
  const totalElectrons = speciesArr.reduce((s, zi) => s + zi, 0) - charge;
  let curUnpaired = unpaired;
  function evaluate(x) {
    // HEAPF64 is replaced when the memory grows: read it at every call
    module.HEAPF64.set(x, r / 8);
    if (module._so3lr_evaluate(system, r, out))
      throw Error('SO3LR force evaluation failed: ' + module.UTF8ToString(module._so3lr_error()));
    const values = module.HEAPF64.subarray(out / 8, out / 8 + 1 + 3 * n);
    return { energy: values[0], forces: Float64Array.from(values.subarray(1)) };
  }
  let freed = false;
  evaluate.setSpinMultiplicity = (mult) => {
    if (freed) return false;
    const m = Math.round(Number(mult));
    if (!Number.isInteger(m) || m < 1 || m > 11 || m - 1 > totalElectrons || ((totalElectrons - (m - 1)) & 1) !== 0) {
      return false;
    }
    const nextUnpaired = m - 1;
    if (nextUnpaired === curUnpaired) return true;
    const zPtr = module._malloc(4 * n);
    if (!zPtr) return false;
    module.HEAP32.set(speciesArr, zPtr / 4);
    const nextSystem = module._so3lr_system(model, zPtr, n, charge, nextUnpaired);
    module._free(zPtr);
    if (!nextSystem) return false;
    module._so3lr_system_free(system);
    system = nextSystem;
    curUnpaired = nextUnpaired;
    return true;
  };
  evaluate.free = () => {
    if (freed) return;
    freed = true;
    module._so3lr_system_free(system);
    module._free(r);
    module._free(out);
  };
  return evaluate;
}
