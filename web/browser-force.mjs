import { atomLimits } from './chemistry.mjs';
import { createKernelEvaluator } from './kernel-force.mjs';

function checkOverlap(x) {
  for (let i = 0; i < x.length; i += 3)
    for (let j = i + 3; j < x.length; j += 3) {
      const dx = x[i] - x[j],
        dy = x[i + 1] - x[j + 1],
        dz = x[i + 2] - x[j + 2];
      if (dx * dx + dy * dy + dz * dz < 1e-8) throw Error('Two atoms occupy the same position.');
    }
}

const released = new FinalizationRegistry((free) => free());

// evaluate(positions) -> {energy, forces, engine}. options.engine: 'webgpu' (default: SO3LR Tauri
// S, M or L on the GPU, webgpu-force.mjs) or 'kernels' (the so3lr CPU engine's kernels,
// kernel-force.mjs). Falls back from WebGPU to CPU kernels when the GPU cannot serve them, up to 256
// atoms and without a cell.
// options.multiplicity: 2S + 1. evaluate.free() releases this system's buffers.
export function createForceEvaluator(model, species, charge, options = {}) {
  const key = { 'so3lr-tauri-s': 's', 'so3lr-tauri-m': 'm', 'so3lr-tauri-l': 'l' }[model];
  if (!key) throw Error('Unknown SO3LR model.');
  const requested = options.engine ?? 'webgpu';
  if (!['webgpu', 'kernels'].includes(requested)) throw Error('Unknown force engine.');
  let unpaired = (options.multiplicity ?? 1) - 1;
  if (!Number.isInteger(unpaired) || unpaired < 0) throw Error('Choose a multiplicity of 1 or more.');
  const totalElectrons = species.reduce((s, zi) => s + zi, 0) - charge;
  const pbcCell = options.cell ?? null;
  if (pbcCell && requested !== 'webgpu')
    throw Error('Periodic cells in the browser require a GPU with WebGPU.');
  let gpu = null,
    kernels = null,
    engine = requested;
  const evaluate = async (x) => {
    if (engine === 'webgpu') {
      gpu ??= import('./webgpu-force.mjs').then((m) =>
        m.createWebGPUEvaluator(key, species, charge, unpaired, {
          cell: pbcCell,
          barostat: Boolean(options.barostat),
          task: options.task,
        }),
      );
      let out;
      try {
        out = await (await gpu)(x);
      } catch (error) {
        if (/same position|periodic cell|Non-finite|Element \d+ is not supported/i.test(error.message)) throw error;
        if (pbcCell || species.length > atomLimits.browser)
          throw Error('Periodic cells and structures over 256 atoms run only on this device’s GPU: ' + error.message);
        console.warn('SO3LR: WebGPU cannot serve (' + error.message + '); using the CPU kernels.');
        engine = 'kernels';
        gpu.then((g) => g.free()).catch(() => {});
      }
      if (out) {
        if (!Number.isFinite(out.energy) || !out.forces.every(Number.isFinite))
          throw Error('Non-finite model output. Check the geometry and time step.');
        return {
          energy: out.energy,
          forces: out.forces,
          ...(out.partial_charges ? { partial_charges: out.partial_charges } : {}),
          ...(out.hirshfeld_ratios ? { hirshfeld_ratios: out.hirshfeld_ratios } : {}),
          ...(out.energy_components ? { energy_components: out.energy_components } : {}),
          ...(out.virial !== undefined ? { virial: out.virial, virial_pressure_bar: out.virial_pressure_bar } : {}),
          engine,
        };
      }
    }
    checkOverlap(x);
    kernels ??= createKernelEvaluator(key, species, charge, unpaired).then((k) => {
      released.register(evaluate, k.free, evaluate);
      return k;
    });
    const kernel = await kernels;
    const { energy, forces } = kernel(x);
    if (!Number.isFinite(energy) || !forces.every(Number.isFinite))
      throw Error('Non-finite model output. Check the geometry and time step.');
    return { energy, forces, engine };
  };
  // the WebGPU evaluator while WebGPU serves this system (its md runs whole MD runs on the GPU), else null
  evaluate.webgpu = async () => (engine === 'webgpu' && gpu ? gpu.catch(() => null) : null);
  // live vertical Franck-Condon spin multiplicity update across both WebGPU and CPU/WASM engines
  evaluate.setSpinMultiplicity = async (mult) => {
    if (pbcCell) return false;
    const m = Math.round(Number(mult));
    if (!Number.isInteger(m) || m < 1 || m > 11 || m - 1 > totalElectrons || ((totalElectrons - (m - 1)) & 1) !== 0) {
      return false;
    }
    if (engine === 'webgpu' && gpu) {
      const g = await gpu.catch(() => null);
      if (g?.setSpinMultiplicity) {
        const ok = g.setSpinMultiplicity(m);
        if (ok) unpaired = m - 1;
        return ok;
      }
    }
    if (kernels) {
      const k = await kernels.catch(() => null);
      if (k?.setSpinMultiplicity) {
        const ok = k.setSpinMultiplicity(m);
        if (ok) unpaired = m - 1;
        return ok;
      }
    }
    unpaired = m - 1;
    return true;
  };
  // the CPU kernels' memory for this system, given back now (else when the evaluator is collected)
  evaluate.free = async () => {
    (await gpu?.catch(() => null))?.free();
    const kernel = await kernels?.catch(() => null);
    if (!kernel) return;
    released.unregister(evaluate);
    kernel.free();
  };
  return evaluate;
}
