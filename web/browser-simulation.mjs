import { atomLimits, validate } from './chemistry.mjs';
import { analyzeFrames } from './browser-analysis.mjs';
import { createForceEvaluator } from './browser-force.mjs';
import { symbols, masses, validateMultiplicity } from './atomic-data.mjs';
import { lattice } from './cell.mjs';

const fsInAseUnits = 0.09822694788464063;
// 1 / ase.units.Debye (e·Å -> Debye)
const E_ANG_TO_DEBYE = 4.803204712570263;
const backends = {
  webgpu: 'SO3LR WebGPU kernels (GPU)',
  kernels: 'so3lr CPU-engine kernels (WebAssembly)',
};
const kB = 8.617330337217213e-5;
// recorded atom positions per run at most (frames × atoms): large structures keep fewer frames
const frameBudget = 1000000;
// Langevin friction (per fs), as native_md.py's: 1 per ps holds the temperature, while ten times more
// slows a peptide's folding and unfolding. Steps over 1 fs keep the stronger 0.01: with 0.001, bonds to H
// heat up near 2 fs.
const frictionAt = (timestep) => (timestep > 1 ? 0.01 : 0.001);
function triples(v) {
  const n = v.length / 3,
    out = new Array(n);
  for (let i = 0; i < n; i++) out[i] = [v[3 * i], v[3 * i + 1], v[3 * i + 2]];
  return out;
}
function dot(a, b) {
  let sum = 0;
  for (let i = 0; i < a.length; i++) sum += a[i] * b[i];
  return sum;
}
const yieldMacrotask =
  typeof MessageChannel === 'function'
    ? (() => {
        const ch = new MessageChannel();
        const queue = [];
        ch.port1.onmessage = () => { queue.shift()?.(); };
        return () =>
          new Promise((r) => {
            queue.push(r);
            ch.port2.postMessage(0);
          });
      })()
    : () => new Promise((r) => setTimeout(r, 0));
function maxNorm(x) {
  let max = 0;
  for (let i = 0; i < x.length; i += 3) max = Math.max(max, Math.hypot(x[i], x[i + 1], x[i + 2]));
  return max;
}
// Limited-memory BFGS in Cartesian coordinates. The two-loop recursion
// applies an inverse Hessian approximation to the negative energy gradient.
function lbfgsStep() {
  const history = [];
  let displacement, previousForces;
  return (positions, forces) => {
    if (previousForces) {
      const gradientChange = previousForces.map((v, i) => v - forces[i]);
      const curvature = dot(displacement, gradientChange);
      if (curvature > 1e-12) {
        history.push({ displacement, gradientChange, inverseCurvature: 1 / curvature });
        if (history.length > 20) history.shift();
      }
    }
    const direction = forces.slice();
    const alpha = [];
    for (let i = history.length - 1; i >= 0; i--) {
      const pair = history[i];
      alpha[i] = dot(pair.displacement, direction) * pair.inverseCurvature;
      for (let k = 0; k < direction.length; k++) direction[k] -= alpha[i] * pair.gradientChange[k];
    }
    // Initial diagonal stiffness in eV/Å², as in ASE LBFGS.
    for (let k = 0; k < direction.length; k++) direction[k] /= 70;
    for (let i = 0; i < history.length; i++) {
      const pair = history[i];
      const beta = dot(pair.gradientChange, direction) * pair.inverseCurvature;
      for (let k = 0; k < direction.length; k++) direction[k] += (alpha[i] - beta) * pair.displacement[k];
    }
    const scale = Math.min(1, 0.15 / maxNorm(direction));
    displacement = direction.map(v => v * scale);
    for (let i = 0; i < positions.length; i++) positions[i] += displacement[i];
    previousForces = forces;
  };
}

function normals(seed) {
  // Mulberry32 with Box–Muller normal sampling.
  function uniform() {
    seed = (seed + 0x6d2b79f5) >>> 0;
    let t = Math.imul(seed ^ (seed >>> 15), seed | 1);
    t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
    return (((t ^ (t >>> 14)) >>> 0) + 0.5) / 4294967296;
  }
  return () => Math.sqrt(-2 * Math.log(uniform())) * Math.cos(2 * Math.PI * uniform());
}

// Optional Hydrogen Mass Repartitioning (Hopkins et al., JCTC 2015) for 2 fs MD steps: transfers
// mass from each covalently bonded heavy atom (r < 1.35 Å) to its hydrogens while conserving total
// mass and keeping heavy atoms >= 4 amu.
export function repartitionHydrogenMasses(z, x, mass, targetH = 3.024, cell = null) {
  const n = z.length, parent = new Int32Array(n).fill(-1), counts = new Int32Array(n);
  const lat = cell ? lattice(cell) : null;
  const a0 = cell?.[0][0] ?? 0, a1 = cell?.[0][1] ?? 0, a2 = cell?.[0][2] ?? 0;
  const b0 = cell?.[1][0] ?? 0, b1 = cell?.[1][1] ?? 0, b2 = cell?.[1][2] ?? 0;
  const c0 = cell?.[2][0] ?? 0, c1 = cell?.[2][1] ?? 0, c2 = cell?.[2][2] ?? 0;
  const r00 = lat?.reciprocal[0][0] ?? 0, r01 = lat?.reciprocal[0][1] ?? 0, r02 = lat?.reciprocal[0][2] ?? 0;
  const r10 = lat?.reciprocal[1][0] ?? 0, r11 = lat?.reciprocal[1][1] ?? 0, r12 = lat?.reciprocal[1][2] ?? 0;
  const r20 = lat?.reciprocal[2][0] ?? 0, r21 = lat?.reciprocal[2][1] ?? 0, r22 = lat?.reciprocal[2][2] ?? 0;
  for (let i = 0; i < n; i++) {
    if (z[i] !== 1) continue;
    const xi = x[3 * i], yi = x[3 * i + 1], zi = x[3 * i + 2];
    let best = -1, bestR2 = 1.35 * 1.35;
    for (let j = 0; j < n; j++) {
      if (z[j] <= 1) continue;
      let dx = x[3 * j] - xi, dy = x[3 * j + 1] - yi, dz = x[3 * j + 2] - zi;
      if (lat) {
        const s0 = Math.round(dx * r00 + dy * r01 + dz * r02);
        const s1 = Math.round(dx * r10 + dy * r11 + dz * r12);
        const s2 = Math.round(dx * r20 + dy * r21 + dz * r22);
        dx -= s0 * a0 + s1 * b0 + s2 * c0;
        dy -= s0 * a1 + s1 * b1 + s2 * c1;
        dz -= s0 * a2 + s1 * b2 + s2 * c2;
      }
      const r2 = dx * dx + dy * dy + dz * dz;
      if (r2 < bestR2) { bestR2 = r2; best = j; }
    }
    if (best >= 0) { parent[i] = best; counts[best]++; }
  }
  let moved = 0;
  const maxShare = new Float64Array(n);
  for (let j = 0; j < n; j++) if (counts[j] > 0) maxShare[j] = Math.max(0, (mass[j] - 4.0) / counts[j]);
  for (let i = 0; i < n; i++) {
    const j = parent[i];
    if (j < 0) continue;
    const dm = Math.max(0, Math.min(targetH - mass[i], maxShare[j]));
    if (dm > 0) { mass[i] += dm; mass[j] -= dm; moved++; }
  }
  return moved;
}

export async function simulate(structure, config, onFrame, control) {
  validate({ ...structure, charge: config.charge }, config.engine === 'kernels' ? atomLimits.browser : atomLimits.gpu);
  validateMultiplicity(structure.elements, config.charge, config.multiplicity ?? 1, Boolean(structure.cell));
  const z = structure.elements.map((el) => symbols.indexOf(el));
  const x = Float64Array.from(structure.coordinates.flat());
  const mass = z.map((i) => masses[i]);
  const hmrTarget = typeof config.hmr === 'number' && config.hmr > 1 ? config.hmr : 3.024;
  const hmrCount = config.task === 'md' && config.hmr ? repartitionHydrogenMasses(z, x, mass, hmrTarget, structure.cell) : 0;
  const massSum = mass.reduce((a, b) => a + b, 0);
  const isNpt = config.task === 'md' && Boolean(structure.cell) && String(config.ensemble || 'nvt').toLowerCase() === 'npt';
  const targetPressureBar = Number.isFinite(Number(config.pressure)) ? Number(config.pressure) : 1.0;
  let currentCell = structure.cell ?? null;
  const evaluate = createForceEvaluator(config.model, z, config.charge, {
    engine: config.engine,
    multiplicity: config.multiplicity,
    cell: currentCell,
    barostat: isNpt,
    task: config.task,
  });
  const result = {
    frames: [],
    frame_steps: [],
    energies: [],
    model: config.model,
    precision: 'float32',
    ...(structure.cell ? { cell: structure.cell, pbc: [true, true, true] } : {}),
  };
  const maxFrames = Math.max(100, Math.floor(frameBudget / z.length));
  const checkCancelled = () => {
    if (control?.isCancelled?.()) throw Object.assign(Error('Run cancelled.'), { cancelled: true });
  };
  const wasCancelled = (error) => error?.cancelled || control?.isCancelled?.();
  let step = 0,
    state,
    firstEngine,
    velocity = null,
    kept = null;   // the last recorded frame's forces, velocities and time
  let stepStart = null,
    basePausedMs = 0,
    lastProgress = 0,
    lastYield = performance.now();
  const activeElapsedS = () =>
    stepStart !== null
      ? Math.max(0, (performance.now() - stepStart - ((control ? control.pausedMs() : 0) - basePausedMs)) / 1000)
      : 0;
  try {
  checkCancelled();
  const evalStart = performance.now();
  state = await evaluate(x);
  checkCancelled();
  result.force_backend = backends[state.engine];
  firstEngine = state.engine;
  function record(ke, frameCell = currentCell, pressureBar = undefined) {
    const frame = triples(x);
    result.frames.push(frame);
    result.frame_steps.push(step);
    result.energies.push(state.energy);
    if (state.forces) (result.frame_forces ??= []).push(triples(state.forces));
    if (state.partial_charges) {
      const q = Array.from(state.partial_charges);
      (result.partial_charges ??= []).push(q);
      if (!structure.cell && config.charge === 0) {
        let dx = 0, dy = 0, dz = 0;
        for (let i = 0; i < q.length; i++) {
          dx += q[i] * x[3 * i];
          dy += q[i] * x[3 * i + 1];
          dz += q[i] * x[3 * i + 2];
        }
        (result.dipoles_debye ??= []).push([dx * E_ANG_TO_DEBYE, dy * E_ANG_TO_DEBYE, dz * E_ANG_TO_DEBYE]);
      }
    }
    if (state.hirshfeld_ratios) (result.hirshfeld_ratios ??= []).push(Array.from(state.hirshfeld_ratios));
    if (state.energy_components) {
      result.energy_components ??= { short: [], zbl: [], elec: [], disp: [] };
      result.energy_components.short.push(state.energy_components.short);
      result.energy_components.zbl.push(state.energy_components.zbl);
      result.energy_components.elec.push(state.energy_components.elec);
      result.energy_components.disp.push(state.energy_components.disp);
    }
    kept = { forces: state.forces, velocity: velocity?.slice(), elapsed_s: activeElapsedS() };
    if (isNpt && frameCell) result.cells.push(frameCell);
    if (Number.isFinite(pressureBar)) (result.pressures_bar ??= []).push(Math.round(pressureBar * 10) / 10);
    if (ke !== undefined) {
      result.times_fs.push(step * config.timestep);
      result.kinetic_energies.push(ke);
      result.temperatures.push((2 * ke) / ((x.length - 3) * kB));
    }
    const now = performance.now();
    if (step <= 2 || step === config.steps || stepStart === null || now - lastProgress >= 28) {
      if (stepStart !== null) lastProgress = now;
      onFrame(
        step,
        frame,
        stepStart !== null && step > 0 ? activeElapsedS() : undefined,
        isNpt && frameCell ? { cell: frameCell } : undefined,
      );
    }
  }
  const reportProgress = (s, xp, settled = false, prevCell = undefined) => {
    if (prevCell) currentCell = prevCell;
    const now = performance.now();
    const cellExtra = isNpt && currentCell ? { cell: currentCell } : {};
    if (settled) {
      lastProgress = now;
      onFrame(s, triples(xp ?? x), stepStart !== null && s > 0 ? activeElapsedS() : undefined, { paused: true, ...cellExtra });
      return;
    }
    if (stepStart !== null && s > 0 && now - lastProgress >= 28) {
      lastProgress = now;
      onFrame(s, xp ? triples(xp) : null, activeElapsedS(), Object.keys(cellExtra).length ? cellExtra : undefined);
    }
  };
  const checkpoint = async (s) => {
    if (!control) return;
    checkCancelled();
    const now = performance.now();
    if (control.isPaused() || now - lastYield >= 20) {
      await yieldMacrotask();
      lastYield = performance.now();
      checkCancelled();
    }
    if (control.isPaused()) {
      await control.waitIfPaused(() => reportProgress(s, x, true));
      lastYield = performance.now();
      checkCancelled();
    }
  };
  // a run stopped between two saved frames keeps the step it has reached
  const pauseOrStop = (ke) => checkpoint(step).catch((error) => {
    if (result.frame_steps.at(-1) !== step) record(ke);
    throw error;
  });
  if (config.task === 'md') {
    // Short 10-step L-BFGS pre-relaxation on fresh MD runs to relieve high-force contacts
    // before thermalization (skipped on continued runs and already-relaxed geometries).
    let preRelaxStepsDone = 0;
    const preRelaxCap = !config.start && config.preRelax !== false && config.steps > 0
      ? Math.max(0, Math.min(20, Number.isFinite(Number(config.preRelaxSteps)) ? Math.round(Number(config.preRelaxSteps)) : 10))
      : 0;
    const preRelaxFmax = 0.05;
    if (preRelaxCap > 0 && maxNorm(state.forces) > preRelaxFmax) {
      const gpuPre = state.engine === 'webgpu' && config.gpuLoop !== false ? await evaluate.webgpu() : null;
      let preOnGpu = false;
      if (gpuPre?.optimize) {
        try {
          await gpuPre.optimize({
            x,
            forces: state.forces,
            steps: preRelaxCap,
            fmax: preRelaxFmax,
            record: (s) => s === preRelaxCap,
            ...control,
          }, (frame) => {
            x.set(frame.x);
            preRelaxStepsDone = frame.step;
          });
          checkCancelled();
          state = await evaluate(x);
          preOnGpu = true;
        } catch (error) {
          if (wasCancelled(error) || /same position|Non-finite/.test(error.message)) throw error;
          state = await evaluate(x);
        }
      }
      if (!preOnGpu) {
        const advancePre = lbfgsStep();
        while (preRelaxStepsDone < preRelaxCap && maxNorm(state.forces) > preRelaxFmax) {
          checkCancelled();
          advancePre(x, state.forces);
          state = await evaluate(x);
          preRelaxStepsDone++;
        }
      }
    }
    velocity = new Float64Array(x.length);
    const dt = config.timestep * fsInAseUnits,
      friction = frictionAt(config.timestep),
      decay = Math.exp(-friction * config.timestep);
    const noiseScale = Math.sqrt(-Math.expm1(-2 * friction * config.timestep));
    const gaussian = normals(config.seed),
      thermal = mass.map((m) => Math.sqrt((kB * config.temperature) / m));
    const noise = new Float64Array(x.length);
    function removeCOM(v) {
      for (let k = 0; k < 3; k++) {
        let mean = 0;
        for (let i = 0; i < mass.length; i++) mean += (v[3 * i + k] * mass[i]) / massSum;
        for (let i = k; i < v.length; i += 3) v[i] -= mean;
      }
    }
    const kinetic = () =>
      velocity.reduce((e, v, i) => e + 0.5 * mass[Math.floor(i / 3)] * v * v, 0);
    function draw(v, tempScale = 1) {
      for (let i = 0; i < v.length; i++) v[i] = thermal[Math.floor(i / 3)] * tempScale * gaussian();
      removeCOM(v);
    }
    function kick() {
      for (let i = 0; i < x.length; i++)
        velocity[i] += (0.5 * dt * state.forces[i]) / mass[Math.floor(i / 3)];
      removeCOM(velocity);
    }
    // Identical clamped harmonic steering force + gentle velocity damping as WebGPU biasSpringWGSL
    // so Molecular Tweezers works seamlessly on both WebGPU and CPU WASM backends.
    function applyPullBias(forcesArr, posArr, velArr) {
      const pull = control?.getPull?.();
      if (!pull || !Number.isInteger(pull.atom) || pull.atom < 0 || pull.atom >= z.length || !Array.isArray(pull.target)) return;
      const a = pull.atom;
      const o = 3 * a;
      let dx = pull.target[0] - posArr[o];
      let dy = pull.target[1] - posArr[o + 1];
      let dz = pull.target[2] - posArr[o + 2];
      if (currentCell) {
        const lat = lattice(currentCell);
        const f = lat.fractions([dx, dy, dz]).map((u) => u - Math.round(u));
        [dx, dy, dz] = lat.cart(f);
      }
      const k = Number.isFinite(pull.k) ? Math.max(0, pull.k) : 6.0;
      const fmax = Number.isFinite(pull.fmax) ? Math.max(0.1, pull.fmax) : 18.0;
      const damp = Number.isFinite(pull.damp) ? Math.max(0.1, Math.min(1.0, pull.damp)) : 0.92;
      let fx = k * dx, fy = k * dy, fz = k * dz;
      const fmag = Math.hypot(fx, fy, fz);
      if (fmag > fmax && fmag > 0) {
        const s = fmax / fmag;
        fx *= s; fy *= s; fz *= s;
      }
      forcesArr[o] += fx;
      forcesArr[o + 1] += fy;
      forcesArr[o + 2] += fz;
      let vx = velArr[o] * damp, vy = velArr[o + 1] * damp, vz = velArr[o + 2] * damp;
      const vmag = Math.hypot(vx, vy, vz);
      if (vmag > 0.65) {
        const s = 0.65 / vmag;
        vx *= s; vy *= s; vz *= s;
      }
      velArr[o] = vx; velArr[o + 1] = vy; velArr[o + 2] = vz;
    }
    Object.assign(result, {
      times_fs: [],
      temperatures: [],
      kinetic_energies: [],
      ...(isNpt ? { cells: [] } : {}),
      md: {
        integrator: isNpt ? 'BAOAB Langevin + C-rescale' : 'BAOAB Langevin',
        engine: 'wasm',
        ensemble: isNpt ? 'NPT' : 'NVT',
        thermostat: 'Langevin',
        friction_per_fs: friction,
        temperature: config.temperature,
        temperature_dof: x.length - 3,
        force_backend: result.force_backend,
        ...(preRelaxStepsDone > 0 ? { pre_relax_steps: preRelaxStepsDone } : {}),
        ...(isNpt ? { barostat: 'C-rescale', pressure_bar: targetPressureBar, tau_p_fs: config.tau_p_fs ?? 1000 } : {}),
        ...(hmrCount > 0 ? { hmr_amu: hmrTarget, hmr_hydrogens: hmrCount } : {}),
      },
    });
    // a continued run starts from the last frame's velocities (after its second half kick, as BAOAB
    // continues); a new run draws them at the temperature
    if (config.start?.velocities) {
      velocity.set(config.start.velocities.flat());
      removeCOM(velocity);
    } else draw(velocity);
    const ke0 = kinetic();
    const p0Bar = currentCell && state.virial !== undefined
      ? ((2 * ke0 - state.virial) / (3 * Math.abs(lattice(currentCell).volume))) * 1602176.634
      : undefined;
    record(ke0, currentCell, p0Bar);
    let stride = Math.max(1, Math.ceil(config.steps / (config.steps > 2000 ? 1000 : 100)),
      Math.ceil(config.steps / maxFrames));
    // a continued run keeps the earlier frames' grid: a multiple of their interval
    if (config.start?.stride) stride = config.start.stride * Math.ceil(stride / config.start.stride);
    result.md.frame_stride = stride;
    // on WebGPU the whole run stays on the GPU (webgpu-force.mjs md), reading back only the frames
    // kept; should it stop, the steps go on here from the last frame
    let from = 0;
    const gpu = state.engine === 'webgpu' && config.gpuLoop !== false && config.steps > 0 ? await evaluate.webgpu() : null;
    await checkpoint(0);
    basePausedMs = control ? control.pausedMs() : 0;
    stepStart = performance.now();
    if (gpu) {
      try {
        result.md.engine = 'webgpu';
        await gpu.md({
          x, v: velocity, mass, thermal, dt, decay, noiseScale, seed: config.seed, from: 0, to: config.steps,
          temperature: config.temperature,
          barostat: isNpt ? {
            pressure_bar: targetPressureBar,
            temperature_K: config.temperature,
            timestep_fs: config.timestep,
            tau_p_fs: config.tau_p_fs ?? 1000,
            compressibility_per_bar: 4.5e-5,
          } : null,
          record: (s) => s % stride === 0,
          ...control,
        }, (frame) => {
          x.set(frame.x);
          velocity.set(frame.v);
          if (frame.cell) currentCell = frame.cell;
          step = from = frame.step;
          state = {
            energy: frame.energy,
            forces: frame.forces,
            partial_charges: frame.partial_charges,
            hirshfeld_ratios: frame.hirshfeld_ratios,
            energy_components: frame.energy_components,
            engine: 'webgpu',
          };
          record(frame.kinetic, currentCell, frame.pressure_bar);
        }, reportProgress);
      } catch (error) {
        // (the steps here hold the cell: a run at constant pressure ends)
        if (isNpt || wasCancelled(error) || /same position|Non-finite/.test(error.message)) throw error;
        console.warn('SO3LR: the MD run left the GPU (' + error.message + '); going on step by step.');
        step = from;
        state = await evaluate(x);
        result.md.engine = state.engine === 'webgpu' ? 'webgpu' : 'webgpu-then-wasm';
      }
    }
    if (from < config.steps) applyPullBias(state.forces, x, velocity);
    let liveMult = config.multiplicity ?? 1;
    for (step = from + 1; step <= config.steps; step++) {
      const lp = control?.getLiveParams?.();
      const tempScale = Number.isFinite(lp?.temperature) && config.temperature > 0
        ? Math.sqrt(Math.max(1, Math.min(2000, lp.temperature)) / config.temperature)
        : 1;
      if (!currentCell && Number.isInteger(lp?.multiplicity) && lp.multiplicity !== liveMult) {
        if (await evaluate.setSpinMultiplicity?.(lp.multiplicity)) {
          liveMult = lp.multiplicity;
        }
      }
      kick();
      draw(noise, tempScale);
      for (let i = 0; i < x.length; i++) {
        x[i] += 0.5 * dt * velocity[i];
        velocity[i] = decay * velocity[i] + noiseScale * noise[i];
        x[i] += 0.5 * dt * velocity[i];
      }
      state = await evaluate(x);
      applyPullBias(state.forces, x, velocity);
      // (before the second half kick, where BAOAB samples it at the temperature)
      const ke = kinetic();
      kick();
      if (step % stride === 0 || step === config.steps) record(ke);
      else reportProgress(step, x);
      if (step < config.steps) await pauseOrStop(ke);
    }
  } else if (config.task === 'energy') {
    stepStart = evalStart;
    basePausedMs = control ? control.pausedMs() : 0;
    const p0Bar = currentCell && state.virial !== undefined
      ? (-state.virial / (3 * Math.abs(lattice(currentCell).volume))) * 1602176.634
      : undefined;
    record(undefined, currentCell, p0Bar);
  } else {
    result.optimizer = 'LBFGS';
    const advance = lbfgsStep();
    const stride = Math.ceil(config.steps / maxFrames);
    record();
    await checkpoint(0);
    basePausedMs = control ? control.pausedMs() : 0;
    stepStart = performance.now();
    const gpu = state.engine === 'webgpu' && config.gpuLoop !== false && config.steps > 0 && maxNorm(state.forces) > config.fmax
      ? await evaluate.webgpu() : null;
    let doneOnGpu = false;
    if (gpu?.optimize) {
      try {
        await gpu.optimize({
          x, forces: state.forces, steps: config.steps, fmax: config.fmax,
          record: (s) => s % stride === 0,
          ...control,
        }, (frame) => {
          x.set(frame.x);
          step = frame.step;
          state = {
            energy: frame.energy,
            forces: frame.forces,
            partial_charges: frame.partial_charges,
            hirshfeld_ratios: frame.hirshfeld_ratios,
            energy_components: frame.energy_components,
            engine: 'webgpu',
          };
          record();
        }, reportProgress);
        doneOnGpu = true;
      } catch (error) {
        if (wasCancelled(error) || /same position|Non-finite/.test(error.message)) throw error;
        console.warn('SO3LR: the optimization left the GPU (' + error.message + '); going on step by step.');
        state = await evaluate(x);
      }
    }
    if (!doneOnGpu) {
      while (step < config.steps && maxNorm(state.forces) > config.fmax) {
        advance(x, state.forces);
        state = await evaluate(x);
        step++;
        if (step % stride === 0) record();
        else reportProgress(step, x);
        if (step < config.steps && maxNorm(state.forces) > config.fmax) await pauseOrStop();
      }
    }
    if (result.frame_steps.at(-1) !== step) record();
    result.converged = maxNorm(state.forces) <= config.fmax;
  }
  } catch (error) {
    // a run that is cancelled or fails keeps its frames, and can go on from the last
    if (result.frames.length < 2) throw error;
    result.stopped = { steps: config.steps, ...(wasCancelled(error) ? {} : { error: error.message }) };
  } finally {
    await evaluate.free();
  }
  // an engine that fails mid-run hands over to the next one: name both
  if (state.engine !== firstEngine) {
    result.force_backend += ', then ' + backends[state.engine];
    if (result.md) {
      result.md.force_backend = result.force_backend;
      if (firstEngine === 'webgpu') result.md.engine = 'webgpu-then-wasm';
    }
  }
  const steps = result.frame_steps.at(-1), { elapsed_s } = kept;
  const nf = result.frames.length;
  if (result.partial_charges?.length !== nf) delete result.partial_charges;
  if (result.hirshfeld_ratios?.length !== nf) delete result.hirshfeld_ratios;
  if (result.dipoles_debye?.length !== nf) delete result.dipoles_debye;
  if (result.frame_forces?.length !== nf) delete result.frame_forces;
  if (result.energy_components?.short?.length !== nf) delete result.energy_components;
  result.timing = { elapsed_s, steps, atoms: z.length, s_per_atom_step: steps > 0 ? elapsed_s / (z.length * steps) : null };
  result.coordinates = result.frames.at(-1);
  if (kept.velocity) result.velocities = triples(kept.velocity);
  if (result.cells?.length) result.cell = result.cells.at(-1);
  result.energy = result.energies.at(-1);
  result.forces = triples(kept.forces);
  onFrame(steps, null, elapsed_s, { ended: true });
  result.analysis = config.analysis === false
    ? {}
    : await analyzeFrames(structure, result.frames, {
        times_fs: result.times_fs,
        cells: result.cells,
        temperature_K: config.temperature,
        temperatures: result.temperatures,
      }).catch((error) => (console.warn('SO3LR: no analysis (' + error.message + ').'), {}));   // (the frames stay)
  return result;
}
