import { simulate } from './browser-simulation.mjs';
import { createForceEvaluator } from './browser-force.mjs';
import { atomLimits, validate } from './chemistry.mjs';
import { symbols, defaultMultiplicity, validateMultiplicity } from './atomic-data.mjs';
import { EV_TO_KCAL_MOL, pickSculptAnchors, runPesScan, sculptStep } from './pes-scan.mjs';

const E_ANG_TO_DEBYE = 4.803204712570263;
const BACKENDS = {
  webgpu: 'SO3LR WebGPU kernels (GPU)',
  kernels: 'so3lr CPU-engine kernels (WebAssembly)',
};

function triples(v) {
  const n = v.length / 3;
  const out = new Array(n);
  for (let i = 0; i < n; i++) out[i] = [v[3 * i], v[3 * i + 1], v[3 * i + 2]];
  return out;
}

function sameCoords(a, b) {
  if (!a || !b || a.length !== b.length) return false;
  for (let i = 0; i < a.length; i++) if (a[i] !== b[i]) return false;
  return true;
}

function computeDipole(charges, x, charge) {
  if (!charges || charge !== 0) return null;
  let dx = 0, dy = 0, dz = 0;
  for (let i = 0; i < charges.length; i++) {
    dx += charges[i] * x[3 * i];
    dy += charges[i] * x[3 * i + 1];
    dz += charges[i] * x[3 * i + 2];
  }
  return [dx * E_ANG_TO_DEBYE, dy * E_ANG_TO_DEBYE, dz * E_ANG_TO_DEBYE];
}

function createRunControl() {
  let paused = false;
  let cancelled = false;
  let waitingAt = 0;
  let totalPausedMs = 0;
  let resumeWaiter = null;
  let pullState = null;
  const biasListeners = new Set();
  const notifyBias = () => {
    for (const fn of biasListeners) {
      try { fn(pullState); } catch {}
    }
  };
  return {
    isPaused: () => paused,
    isCancelled: () => cancelled,
    pausedMs: () => totalPausedMs + (waitingAt > 0 ? performance.now() - waitingAt : 0),
    getPull: () => pullState,
    setPull(next) {
      pullState = next ? {
        atom: next.atom,
        target: Array.isArray(next.target) ? [next.target[0], next.target[1], next.target[2]] : null,
        k: next.k,
        fmax: next.fmax,
        damp: next.damp,
      } : null;
      notifyBias();
    },
    onBiasChange(fn) {
      biasListeners.add(fn);
      return () => biasListeners.delete(fn);
    },
    pause() {
      if (!cancelled) paused = true;
    },
    resume() {
      if (!paused) return;
      paused = false;
      if (waitingAt > 0) {
        totalPausedMs += performance.now() - waitingAt;
        waitingAt = 0;
      }
      const wake = resumeWaiter;
      resumeWaiter = null;
      wake?.();
    },
    cancel() {
      cancelled = true;
      pullState = null;
      notifyBias();
      this.resume();
    },
    async waitIfPaused(onSettled) {
      if (!paused || cancelled) return;
      waitingAt = performance.now();
      onSettled?.();
      while (paused && !cancelled) {
        await new Promise((resolve) => { resumeWaiter = resolve; });
      }
      if (waitingAt > 0) {
        totalPausedMs += performance.now() - waitingAt;
        waitingAt = 0;
      }
    },
  };
}

let activeControl = null;
const pendingControls = new Map();
let cachedProbeEval = null;
let latestProbeId = 0;
let handledProbeId = 0;
// one system on the GPU at a time: when it refuses work, it does not say whose
let runTail = Promise.resolve();
const inTurn = (task) => (runTail = runTail.catch(() => {}).then(task));

async function releaseProbeEvaluator() {
  if (!cachedProbeEval) return;
  const prev = cachedProbeEval;
  cachedProbeEval = null;
  await prev.evaluate.free().catch(() => {});
}

// Warm evaluator session for interactive Neural Sculpting outside MD, with request coalescing
// so rapid pointer drags always run only the latest target without queueing stale frames.
let sculptSession = null;
let sculptRunning = false;
let pendingSculpt = null;

async function freeSculptSession() {
  pendingSculpt = null;
  const s = sculptSession;
  sculptSession = null;
  if (s?.evaluator) await s.evaluator.free().catch(() => {});
}

async function ensureSculptSession({ structure, model, charge, multiplicity, engine, baseCoords, startCoords, resetBase }) {
  const z = structure.elements.map((el) => symbols.indexOf(el));
  const effCharge = charge ?? 0;
  const effMult = multiplicity ?? defaultMultiplicity(structure.elements, effCharge);
  const effEngine = engine ?? 'webgpu';
  const key = JSON.stringify({ model, z, charge: effCharge, multiplicity: effMult, engine: effEngine });
  let coordsChanged = false;
  if (!sculptSession || sculptSession.key !== key) {
    if (sculptSession?.evaluator) await sculptSession.evaluator.free().catch(() => {});
    const evaluator = createForceEvaluator(model, z, effCharge, {
      engine: effEngine,
      multiplicity: effMult,
      task: 'sculpt',
    });
    const restX = Float64Array.from((baseCoords ?? structure.coordinates).flat());
    const restOut = await evaluator(restX);
    const gpu = restOut.engine === 'webgpu' ? await evaluator.webgpu() : null;
    const startX = Float64Array.from((startCoords ?? structure.coordinates).flat());
    const sameAsRest = sameCoords(startX, restX);
    sculptSession = {
      key,
      model,
      charge: effCharge,
      multiplicity: effMult,
      engine: restOut.engine,
      evaluator,
      gpu,
      baseEnergy: restOut.energy,
      baseX: restX,
      x: startX,
      lastState: sameAsRest ? { energy: restOut.energy, forces: restOut.forces } : null,
      onGpu: false,
      dragAtom: -1,
      anchors: [],
      anchorCoords: [],
    };
    coordsChanged = true;
  } else {
    if (resetBase && baseCoords) {
      const nextBaseX = Float64Array.from(baseCoords.flat());
      if (!sameCoords(sculptSession.baseX, nextBaseX)) {
        const restOut = await sculptSession.evaluator(nextBaseX);
        sculptSession.baseX = nextBaseX;
        sculptSession.baseEnergy = restOut.energy;
        sculptSession.onGpu = false;
        if (sameCoords(sculptSession.x, nextBaseX)) {
          sculptSession.lastState = { energy: restOut.energy, forces: restOut.forces };
        }
      }
    }
    if (startCoords) {
      const nextX = Float64Array.from(startCoords.flat());
      if (!sameCoords(sculptSession.x, nextX)) {
        sculptSession.x = nextX;
        sculptSession.lastState = null;
        sculptSession.onGpu = false;
        coordsChanged = true;
      }
    }
  }
  return coordsChanged;
}

async function processSculptQueue() {
  if (sculptRunning) return;
  sculptRunning = true;
  try {
    while (pendingSculpt) {
      if (activeControl || pendingControls.size) {
        pendingSculpt = null;
        break;
      }
      const req = pendingSculpt;
      pendingSculpt = null;
      await inTurn(async () => {
        if (activeControl || pendingControls.size) return;
        await releaseProbeEvaluator();
        const { reqId, structure, model, charge, multiplicity, engine, atom, target, startCoords, baseCoords, resetBase, steps } = req;
        try {
          const coordsChanged = await ensureSculptSession({
            structure,
            model,
            charge,
            multiplicity,
            engine,
            baseCoords,
            startCoords,
            resetBase,
          });

          if (req.newDrag || sculptSession.dragAtom !== atom) {
            const curTriples = triples(sculptSession.x);
            sculptSession.dragAtom = atom;
            sculptSession.anchors = pickSculptAnchors(structure.elements, curTriples, atom);
            sculptSession.anchorCoords = sculptSession.anchors.map((idx) => [...curTriples[idx]]);
          }

          let out = null;
          if (sculptSession.gpu?.sculpt) {
            try {
              out = await sculptSession.gpu.sculpt({
                x: sculptSession.x,
                atom,
                target,
                anchors: sculptSession.anchors,
                anchorCoords: sculptSession.anchorCoords,
                kPull: 36.0,
                fmaxPull: 60.0,
                kAnchor: 0.4,
                fmaxAnchor: 5.0,
                steps: steps ?? 16,
                resetCoords: Boolean(startCoords) || coordsChanged || !sculptSession.onGpu,
              });
              sculptSession.x = out.x;
              sculptSession.onGpu = true;
              sculptSession.lastState = { energy: out.energy, forces: out.forces };
            } catch (gpuErr) {
              if (/same position|Non-finite|Invalid sculpt/i.test(gpuErr.message)) throw gpuErr;
              console.warn('SO3LR: GPU sculpt fell back to CPU kernels (' + gpuErr.message + ').');
              sculptSession.gpu = null;
              sculptSession.onGpu = false;
              sculptSession.lastState = null;
            }
          }
          if (!out) {
            out = await sculptStep(sculptSession.evaluator, sculptSession.x, {
              atom,
              target,
              anchors: sculptSession.anchors,
              anchorCoords: sculptSession.anchorCoords,
              maxSteps: steps ?? 8,
              timeBudgetMs: 42,
              initState: sculptSession.lastState,
            });
            sculptSession.lastState = { energy: out.energy, forces: out.forces };
          }

          const partial_charges = out.partial_charges ? Array.from(out.partial_charges) : null;
          const hirshfeld_ratios = out.hirshfeld_ratios ? Array.from(out.hirshfeld_ratios) : null;
          const forces = out.forces ? triples(out.forces) : null;
          const dipole_debye = computeDipole(partial_charges, sculptSession.x, sculptSession.charge);
          const deltaKcal = (out.energy - sculptSession.baseEnergy) * EV_TO_KCAL_MOL;
          postMessage({
            sculptResult: true,
            reqId,
            atom,
            coordinates: triples(sculptSession.x),
            energy: out.energy,
            baseEnergy: sculptSession.baseEnergy,
            delta_kcal_mol: deltaKcal,
            fpull_eV_A: out.fpull_eV_A,
            ...(partial_charges ? { partial_charges } : {}),
            ...(hirshfeld_ratios ? { hirshfeld_ratios } : {}),
            ...(forces ? { forces } : {}),
            ...(out.energy_components ? { energy_components: out.energy_components } : {}),
            ...(dipole_debye ? { dipole_debye } : {}),
            model: sculptSession.model,
            charge: sculptSession.charge,
            multiplicity: sculptSession.multiplicity,
            engine: sculptSession.engine,
          });
        } catch (error) {
          if (sculptSession) {
            sculptSession.onGpu = false;
            sculptSession.lastState = null;
          }
          postMessage({ sculptResult: true, reqId, error: error.message });
        }
      });
    }
  } finally {
    sculptRunning = false;
  }
}

self.onmessage = async ({ data }) => {
  if (data?.control) {
    const target = data.runId != null ? pendingControls.get(data.runId) : activeControl;
    if (data.control === 'pause') target?.pause();
    else if (data.control === 'resume') target?.resume();
    else if (data.control === 'cancel') target?.cancel();
    else if (data.control === 'pull') target?.setPull({ atom: data.atom, target: data.target, k: data.k, fmax: data.fmax, damp: data.damp });
    else if (data.control === 'release') target?.setPull(null);
    return;
  }
  if (data?.sculptReset) {
    inTurn(() => freeSculptSession());
    return;
  }
  if (data?.sculptWarmup) {
    const req = data.sculptWarmup;
    if (activeControl || pendingControls.size || sculptRunning || pendingSculpt) return;
    inTurn(async () => {
      if (activeControl || pendingControls.size || sculptRunning || pendingSculpt || latestProbeId > handledProbeId) return;
      try {
        const s = req.structure;
        if (!s?.elements?.length || s.cell || s.elements.length > atomLimits.browser) return;
        const effCharge = req.charge ?? s.charge ?? 0;
        const effMult = req.multiplicity ?? defaultMultiplicity(s.elements, effCharge);
        validate({ ...s, charge: effCharge }, atomLimits.browser);
        validateMultiplicity(s.elements, effCharge, effMult, false);
        await releaseProbeEvaluator();
        await ensureSculptSession({
          structure: s,
          model: req.model,
          charge: effCharge,
          multiplicity: effMult,
          engine: req.engine,
          baseCoords: s.coordinates,
          startCoords: s.coordinates,
          resetBase: true,
        });
      } catch {}
    });
    return;
  }
  if (data?.sculpt) {
    const prev = pendingSculpt;
    const next = data.sculpt;
    pendingSculpt = prev ? {
      ...next,
      newDrag: Boolean(prev.newDrag || next.newDrag),
      resetBase: Boolean(prev.resetBase || next.resetBase),
      startCoords: next.startCoords ?? prev.startCoords,
      baseCoords: next.baseCoords ?? prev.baseCoords,
    } : next;
    processSculptQueue();
    return;
  }
  if (data?.releaseProbe) {
    inTurn(() => releaseProbeEvaluator());
    return;
  }
  if (data?.analyze) {
    const { reqId, structure: s, frames, options } = data.analyze;
    import('./browser-analysis.mjs')
      .then((m) => m.analyzeFrames(s, frames, options))
      .then((analysis) => postMessage({ analyzeResult: true, reqId, analysis }))
      .catch((error) => postMessage({ analyzeResult: true, reqId, error: error.message }));
    return;
  }
  if (data?.fragmentInteraction) {
    const req = data.fragmentInteraction;
    inTurn(async () => {
      await freeSculptSession();
      await releaseProbeEvaluator();
      try {
        const evalSub = async (els, coords, chg, mult) => {
          validateMultiplicity(els, chg, mult, false);
          const z = els.map((el) => symbols.indexOf(el));
          const ev = createForceEvaluator(req.model, z, chg, {
            engine: req.engine ?? 'webgpu',
            multiplicity: mult,
            task: 'energy',
          });
          try {
            const out = await ev(Float64Array.from(coords.flat()));
            return {
              energy: out.energy,
              energy_components: out.energy_components ?? null,
              partial_charges: out.partial_charges ? Array.from(out.partial_charges) : null,
              engine: out.engine,
            };
          } finally {
            await ev.free();
          }
        };
        const { elements, coordinates, charge, multiplicity, idxA, idxB, chargeA, chargeB } = req;
        const elA = idxA.map((i) => elements[i]), cA = idxA.map((i) => coordinates[i]);
        const elB = idxB.map((i) => elements[i]), cB = idxB.map((i) => coordinates[i]);
        const multA = defaultMultiplicity(elA, chargeA);
        const multB = defaultMultiplicity(elB, chargeB);
        const rAB = req.abResult?.energy_components && req.abResult?.partial_charges
          ? req.abResult
          : await evalSub(elements, coordinates, charge, multiplicity ?? defaultMultiplicity(elements, charge));
        const rA = await evalSub(elA, cA, chargeA, multA);
        const rB = await evalSub(elB, cB, chargeB, multB);
        const dE_eV = rAB.energy - rA.energy - rB.energy;
        let components = null;
        if (rAB.energy_components && rA.energy_components && rB.energy_components) {
          const dShort = rAB.energy_components.short - rA.energy_components.short - rB.energy_components.short;
          const dZbl = rAB.energy_components.zbl - rA.energy_components.zbl - rB.energy_components.zbl;
          const dElec = rAB.energy_components.elec - rA.energy_components.elec - rB.energy_components.elec;
          const dDisp = rAB.energy_components.disp - rA.energy_components.disp - rB.energy_components.disp;
          components = {
            short_eV: dShort,
            zbl_eV: dZbl,
            sr_zbl_eV: dShort + dZbl,
            elec_eV: dElec,
            disp_eV: dDisp,
            sr_zbl_kcal: (dShort + dZbl) * EV_TO_KCAL_MOL,
            elec_kcal: dElec * EV_TO_KCAL_MOL,
            disp_kcal: dDisp * EV_TO_KCAL_MOL,
          };
        }
        let chargeTransfer = null;
        if (rAB.partial_charges?.length === elements.length) {
          let qAInAB = 0, qBInAB = 0;
          for (const i of idxA) qAInAB += rAB.partial_charges[i];
          for (const i of idxB) qBInAB += rAB.partial_charges[i];
          chargeTransfer = { qA_in_AB: qAInAB, qB_in_AB: qBInAB, dQ: qAInAB - chargeA };
        }
        postMessage({
          fragmentResult: true,
          reqId: req.reqId,
          interaction: {
            model: req.model,
            engine: rA.engine,
            chargeA, chargeB, multA, multB,
            eAB_eV: rAB.energy, eA_eV: rA.energy, eB_eV: rB.energy,
            dE_eV,
            dE_kcal: dE_eV * EV_TO_KCAL_MOL,
            components,
            chargeTransfer,
          },
        });
      } catch (error) {
        postMessage({ fragmentResult: true, reqId: req.reqId, error: error.message });
      }
    });
    return;
  }
  if (data?.scan) {
    const { runId, structure, config } = data.scan;
    const control = createRunControl();
    if (runId != null) pendingControls.set(runId, control);
    const tag = runId !== undefined ? { runId } : {};
    inTurn(async () => {
      await freeSculptSession();
      if (control.isCancelled()) {
        postMessage({ ...tag, cancelled: true });
        if (runId != null) pendingControls.delete(runId);
        return;
      }
      await releaseProbeEvaluator();
      activeControl = control;
      try {
        const result = await runPesScan(
          structure,
          config,
          (step, total, positions, extra) => postMessage({ ...tag, step, total, positions, ...extra }),
          control,
        );
        postMessage({ ...tag, result });
      } catch (error) {
        if (error?.cancelled || control.isCancelled()) postMessage({ ...tag, cancelled: true });
        else postMessage({ ...tag, error: error.message });
      } finally {
        if (activeControl === control) activeControl = null;
        if (runId != null) pendingControls.delete(runId);
      }
    });
    return;
  }
  const { structure, config, probe, warmup, runId } = data;
  // whether this worker can run the WebGPU engine (structures over 256 atoms need it)
  if (probe === 'gpu') {
    try {
      await (await import('./webgpu-force.mjs')).webgpuDevice();
      postMessage({ probeResult: true, gpu: true });
    } catch (error) {
      postMessage({ probeResult: true, gpu: false, reason: error.message });
    }
    return;
  }
  // lightweight non-destructive single-point physics probe for any snapshot/frame
  if (probe && typeof probe === 'object') {
    const { probeId, structure: s, config: cfg } = probe;
    latestProbeId = Math.max(latestProbeId, probeId ?? 0);
    if (activeControl || pendingControls.size > 0 || sculptRunning || pendingSculpt) {
      handledProbeId = Math.max(handledProbeId, probeId ?? 0);
      postMessage({ probeSnapshot: true, probeId, skipped: true, reason: 'busy' });
      return;
    }
    inTurn(async () => {
      handledProbeId = Math.max(handledProbeId, probeId ?? 0);
      if (activeControl || pendingControls.size > 0 || sculptRunning || pendingSculpt) {
        postMessage({ probeSnapshot: true, probeId, skipped: true, reason: 'busy' });
        return;
      }
      if (probeId < latestProbeId) {
        postMessage({ probeSnapshot: true, probeId, skipped: true, reason: 'superseded' });
        return;
      }
      await freeSculptSession();
      try {
        const model = cfg?.model || 'so3lr-tauri-m';
        const engine = cfg?.engine ?? 'webgpu';
        const periodic = Boolean(s?.cell);
        const requestedCharge = cfg?.charge ?? s?.charge ?? 0;
        if (periodic && requestedCharge !== 0) {
          throw Error('Periodic calculations require a neutral cell (charge 0).');
        }
        const charge = periodic ? 0 : requestedCharge;
        validate({ ...s, charge }, atomLimits.gpu);
        const multiplicity = periodic
          ? 1
          : (cfg?.multiplicity ?? s?.multiplicity ?? defaultMultiplicity(s.elements, charge));
        validateMultiplicity(s.elements, charge, multiplicity, periodic);
        const z = s.elements.map((el) => symbols.indexOf(el));
        const needsGpu = z.length > atomLimits.browser || periodic;
        if (needsGpu) {
          if (engine !== 'webgpu') {
            throw Object.assign(
              Error('Periodic cells and structures over 256 atoms require the WebGPU engine.'),
              { gpuUnavailable: true },
            );
          }
          try {
            await (await import('./webgpu-force.mjs')).webgpuDevice();
          } catch (gpuErr) {
            throw Object.assign(
              Error('Periodic cells and structures over 256 atoms require a GPU with WebGPU (' + (gpuErr?.message || 'unavailable') + ').'),
              { gpuUnavailable: true },
            );
          }
        }
        const cellKey = s.cell ? s.cell.flat().map((v) => Number(v).toPrecision(10)).join(',') : '';
        const evalKey = [model, engine, charge, multiplicity, z.join(','), cellKey].join('|');
        if (!cachedProbeEval || cachedProbeEval.key !== evalKey) {
          await releaseProbeEvaluator();
          const evaluate = createForceEvaluator(model, z, charge, {
            engine,
            multiplicity,
            cell: s.cell ?? null,
            barostat: false,
            task: 'energy',
          });
          cachedProbeEval = { key: evalKey, evaluate };
        }
        const x = Float64Array.from(s.coordinates.flat());
        const out = await cachedProbeEval.evaluate(x);
        if (needsGpu && out.engine !== 'webgpu') {
          await releaseProbeEvaluator();
          throw Object.assign(
            Error('Periodic cells and structures over 256 atoms run on this device’s GPU (WebGPU).'),
            { gpuUnavailable: true },
          );
        }
        const partial_charges = out.partial_charges ? Array.from(out.partial_charges) : null;
        const hirshfeld_ratios = out.hirshfeld_ratios ? Array.from(out.hirshfeld_ratios) : null;
        let dipole_debye = null;
        if (partial_charges && !periodic && charge === 0) {
          let dx = 0, dy = 0, dz = 0;
          for (let i = 0; i < partial_charges.length; i++) {
            dx += partial_charges[i] * x[3 * i];
            dy += partial_charges[i] * x[3 * i + 1];
            dz += partial_charges[i] * x[3 * i + 2];
          }
          dipole_debye = [dx * E_ANG_TO_DEBYE, dy * E_ANG_TO_DEBYE, dz * E_ANG_TO_DEBYE];
        }
        postMessage({
          probeSnapshot: true,
          probeId,
          partial_charges,
          hirshfeld_ratios,
          forces: triples(out.forces),
          energy: out.energy,
          energy_components: out.energy_components ?? null,
          dipole_debye,
          force_backend: BACKENDS[out.engine] ?? out.engine,
          engine: out.engine,
        });
      } catch (error) {
        await releaseProbeEvaluator();
        postMessage({
          probeSnapshot: true,
          probeId,
          error: error.message,
          ...(error?.gpuUnavailable ? { gpuUnavailable: true } : {}),
        });
      }
    });
    return;
  }
  if (warmup?.model) {
    const key = { 'so3lr-tauri-s': 's', 'so3lr-tauri-m': 'm', 'so3lr-tauri-l': 'l' }[warmup.model];
    const { elements, task, cell, barostat } = warmup;
    if (key) import('./webgpu-force.mjs').then(async (m) => {
      await m.loadWebGPUModel(key);
      // (a run or cached probe already owns the GPU buffers: skip duplicating a second large system)
      if (elements && !pendingControls.size) await inTurn(async () => {
        if (pendingControls.size || activeControl || latestProbeId > handledProbeId || cachedProbeEval || sculptSession || sculptRunning || pendingSculpt) return;
        (await m.createWebGPUEvaluator(key, elements.map((el) => symbols.indexOf(el)), 0, 0, { task, cell, barostat })).free();
      });
    }).catch(() => {});
    return;
  }
  const control = createRunControl();
  if (runId != null) pendingControls.set(runId, control);
  const tag = runId !== undefined ? { runId } : {};
  inTurn(async () => {
    await freeSculptSession();
    if (control.isCancelled()) {
      postMessage({ ...tag, cancelled: true });
      if (runId != null) pendingControls.delete(runId);
      return;
    }
    await releaseProbeEvaluator();
    activeControl = control;
    try {
      const result = await simulate(
        structure,
        config,
        (step, positions, elapsedS, extra) => postMessage({ ...tag, step, positions, elapsedS, ...extra }),
        control,
      );
      postMessage({ ...tag, result });
    } catch (error) {
      if (error?.cancelled || control.isCancelled()) postMessage({ ...tag, cancelled: true });
      else postMessage({ ...tag, error: error.message });
    } finally {
      if (activeControl === control) activeControl = null;
      if (runId != null) pendingControls.delete(runId);
    }
  });
};
