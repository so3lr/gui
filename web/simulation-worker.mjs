import { simulate } from './browser-simulation.mjs';
import { createForceEvaluator } from './browser-force.mjs';
import { atomLimits, validate } from './chemistry.mjs';
import { symbols, defaultMultiplicity, validateMultiplicity } from './atomic-data.mjs';
import { EV_TO_KCAL_MOL, pickSculptAnchors, runPesScan, sculptStep } from './pes-scan.mjs';
import { runConformerSearch, runTautomerComparison } from './conformers.mjs';
import { relaxHydrogensConstrained, relaxDesignStructure } from './protonate.mjs';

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
  let liveParams = {};
  const biasListeners = new Set();
  const liveListeners = new Set();
  const notifyBias = () => {
    for (const fn of biasListeners) {
      try { fn(pullState); } catch {}
    }
  };
  const notifyLive = () => {
    for (const fn of liveListeners) {
      try { fn(liveParams); } catch {}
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
    getLiveParams: () => liveParams,
    setLiveParams(patch) {
      if (!patch || typeof patch !== 'object') return;
      liveParams = {
        ...liveParams,
        ...(Number.isFinite(patch.temperature) ? { temperature: patch.temperature } : {}),
        ...(Number.isInteger(patch.multiplicity) ? { multiplicity: patch.multiplicity } : {}),
      };
      notifyLive();
    },
    onLiveParamsChange(fn) {
      liveListeners.add(fn);
      return () => liveListeners.delete(fn);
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
let cachedSnapEval = null;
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

async function releaseSnapEvaluator() {
  if (!cachedSnapEval) return;
  const prev = cachedSnapEval;
  cachedSnapEval = null;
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
        await releaseSnapEvaluator();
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
    else if (data.control === 'liveParams') target?.setLiveParams(data.params);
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
        await releaseSnapEvaluator();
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
    inTurn(async () => { await releaseProbeEvaluator(); await releaseSnapEvaluator(); });
    return;
  }
  if (data?.quickSnap) {
    const req = data.quickSnap;
    inTurn(async () => {
      await freeSculptSession();
      await releaseProbeEvaluator();
      const started = performance.now();
      try {
        const { reqId, structure: s, model = 'so3lr-tauri-s', charge = s?.charge ?? 0, multiplicity, engine = 'webgpu', steps = 45, fmax = 0.02 } = req;
        const effMult = multiplicity ?? defaultMultiplicity(s.elements, charge);
        validate({ ...s, charge }, engine === 'kernels' ? atomLimits.browser : atomLimits.gpu);
        validateMultiplicity(s.elements, charge, effMult, false);
        const z = s.elements.map((el) => symbols.indexOf(el));
        const snapKey = [model, engine, charge, effMult, z.join(',')].join('|');
        if (!cachedSnapEval || cachedSnapEval.key !== snapKey) {
          await releaseSnapEvaluator();
          const evaluate = createForceEvaluator(model, z, charge, { engine, multiplicity: effMult, task: 'relax' });
          cachedSnapEval = { key: snapKey, evaluate };
        }
        const evaluate = cachedSnapEval.evaluate;
        const x = Float64Array.from(s.coordinates.flat());
        let state = await evaluate(x);
        const initialEnergy = state.energy;
        let doneSteps = 0;
        const maxAtomF = (f) => {
          let m = 0;
          for (let i = 0; i < f.length; i += 3) m = Math.max(m, Math.hypot(f[i], f[i + 1], f[i + 2]));
          return m;
        };
        const gpu = state.engine === 'webgpu' && steps > 0 && maxAtomF(state.forces) > fmax ? await evaluate.webgpu() : null;
        let usedGpuOpt = false;
        if (gpu?.optimize) {
          try {
            await gpu.optimize({
              x, forces: state.forces, steps, fmax,
              record: (st) => st === steps,
            }, (frame) => {
              x.set(frame.x);
              doneSteps = frame.step;
              state = {
                energy: frame.energy,
                forces: frame.forces,
                partial_charges: frame.partial_charges,
                hirshfeld_ratios: frame.hirshfeld_ratios,
                energy_components: frame.energy_components,
                engine: 'webgpu',
              };
            });
            usedGpuOpt = true;
          } catch {}
        }
        if (!usedGpuOpt) {
          const n3 = x.length;
          const hist = [];
          let prevF = null, prevDisp = null;
          while (doneSteps < steps && maxAtomF(state.forces) > fmax) {
            let h0 = 1 / 70;
            if (prevF && prevDisp) {
              const y = new Float64Array(n3);
              let sy = 0, yy = 0;
              for (let i = 0; i < n3; i++) { y[i] = prevF[i] - state.forces[i]; sy += prevDisp[i] * y[i]; yy += y[i] * y[i]; }
              if (sy > 1e-12 && yy > 1e-18) { hist.push({ s: prevDisp, y, rho: 1 / sy }); if (hist.length > 14) hist.shift(); h0 = Math.max(1 / 400, Math.min(1 / 15, sy / yy)); }
              else hist.length = 0;
            }
            const q = Float64Array.from(state.forces);
            const al = new Float64Array(hist.length);
            for (let i = hist.length - 1; i >= 0; i--) {
              let sq = 0; for (let k = 0; k < n3; k++) sq += hist[i].s[k] * q[k];
              al[i] = sq * hist[i].rho;
              for (let k = 0; k < n3; k++) q[k] -= al[i] * hist[i].y[k];
            }
            for (let k = 0; k < n3; k++) q[k] *= h0;
            for (let i = 0; i < hist.length; i++) {
              let yq = 0; for (let k = 0; k < n3; k++) yq += hist[i].y[k] * q[k];
              const c = al[i] - yq * hist[i].rho;
              for (let k = 0; k < n3; k++) q[k] += c * hist[i].s[k];
            }
            let qf = 0; for (let k = 0; k < n3; k++) qf += q[k] * state.forces[k];
            if (qf <= 0) { hist.length = 0; for (let k = 0; k < n3; k++) q[k] = state.forces[k] / 70; }
            const mn = maxAtomF(q);
            if (!(mn > 1e-15)) break;
            const sc = Math.min(1, 0.14 / mn);
            const disp = new Float64Array(n3);
            for (let k = 0; k < n3; k++) { disp[k] = q[k] * sc; x[k] += disp[k]; }
            prevF = Float64Array.from(state.forces);
            prevDisp = disp;
            state = await evaluate(x);
            doneSteps++;
          }
        }
        const partial_charges = state.partial_charges ? Array.from(state.partial_charges) : null;
        const hirshfeld_ratios = state.hirshfeld_ratios ? Array.from(state.hirshfeld_ratios) : null;
        const dipole_debye = computeDipole(partial_charges, x, charge);
        postMessage({
          snapResult: true,
          reqId,
          coordinates: triples(x),
          energy: state.energy,
          initialEnergy,
          delta_kcal_mol: (state.energy - initialEnergy) * EV_TO_KCAL_MOL,
          fmax: maxAtomF(state.forces),
          converged: maxAtomF(state.forces) <= fmax,
          steps: doneSteps,
          elapsed_s: (performance.now() - started) / 1000,
          ...(partial_charges ? { partial_charges } : {}),
          ...(hirshfeld_ratios ? { hirshfeld_ratios } : {}),
          forces: triples(state.forces),
          ...(state.energy_components ? { energy_components: state.energy_components } : {}),
          ...(dipole_debye ? { dipole_debye } : {}),
          engine: state.engine,
        });
      } catch (error) {
        await releaseSnapEvaluator();
        postMessage({ snapResult: true, reqId: req.reqId, error: error.message });
      }
    });
    return;
  }
  if (data?.nebRun || data?.electronicRun || data?.widomRun) {
    const kind = data.nebRun ? 'neb' : data.electronicRun ? 'electronic' : 'widom';
    const payload = data.nebRun ?? data.electronicRun ?? data.widomRun;
    const { runId, config } = payload;
    const control = createRunControl();
    if (runId != null) pendingControls.set(runId, control);
    const tag = { labTool: kind, runId };
    inTurn(async () => {
      await freeSculptSession();
      await releaseProbeEvaluator();
      await releaseSnapEvaluator();
      if (control.isCancelled()) {
        postMessage({ ...tag, cancelled: true });
        if (runId != null) pendingControls.delete(runId);
        return;
      }
      activeControl = control;
      try {
        let result;
        if (kind === 'neb') {
          const { runNebWorkbench } = await import('./neb.mjs');
          result = await runNebWorkbench(config, (progress) => postMessage({ ...tag, progress }), control);
        } else if (kind === 'electronic') {
          const { runElectronicWorkbench } = await import('./electronic.mjs');
          result = await runElectronicWorkbench(config, (progress) => postMessage({ ...tag, progress }), control);
        } else {
          const { runWidomWorkbench } = await import('./widom.mjs');
          result = await runWidomWorkbench(config, (progress) => postMessage({ ...tag, progress }), control);
        }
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
      await releaseSnapEvaluator();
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
            short_kcal: dShort * EV_TO_KCAL_MOL,
            zbl_kcal: dZbl * EV_TO_KCAL_MOL,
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
  if (data?.relaxH) {
    const { reqId, structure, config } = data.relaxH;
    inTurn(async () => {
      await freeSculptSession();
      await releaseProbeEvaluator();
      await releaseSnapEvaluator();
      try {
        const out = await relaxHydrogensConstrained(structure, {
          ...config,
          onProgress: (p) => postMessage({ relaxHProgress: true, reqId, ...p }),
        });
        postMessage({ relaxHResult: true, reqId, relaxH: out });
      } catch (error) {
        postMessage({ relaxHResult: true, reqId, error: error.message });
      }
    });
    return;
  }
  if (data?.relaxDesign) {
    const { reqId, structure, config } = data.relaxDesign;
    inTurn(async () => {
      await freeSculptSession();
      await releaseProbeEvaluator();
      await releaseSnapEvaluator();
      try {
        const out = await relaxDesignStructure(structure, {
          ...config,
          onProgress: (p) => postMessage({ relaxDesignProgress: true, reqId, ...p }),
        });
        postMessage({ relaxDesignResult: true, reqId, relaxDesign: out });
      } catch (error) {
        postMessage({ relaxDesignResult: true, reqId, error: error.message });
      }
    });
    return;
  }
  if (data?.conformers) {
    const { runId, structure, config } = data.conformers;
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
      await releaseSnapEvaluator();
      activeControl = control;
      try {
        const onProgress = (prog) => postMessage({ ...tag, confProgress: prog });
        const out = config.mode === 'tautomer'
          ? await runTautomerComparison(config.smilesList, config, onProgress, control)
          : await runConformerSearch(structure, config, onProgress, control);
        postMessage({ ...tag, confResult: out });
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
      await releaseSnapEvaluator();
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
  if (data?.benchmark) {
    const {
      runId,
      structure: s,
      model = 'so3lr-tauri-m',
      engine = 'webgpu',
      minWarmupSteps = 60,
      warmupTargetMs,
      blockTargetMs,
      blocks,
    } = data.benchmark;
    const control = createRunControl();
    if (runId != null) pendingControls.set(runId, control);
    inTurn(async () => {
      await freeSculptSession();
      await releaseProbeEvaluator();
      await releaseSnapEvaluator();
      if (control.isCancelled()) {
        postMessage({ benchmarkResult: true, runId, cancelled: true });
        if (runId != null) pendingControls.delete(runId);
        return;
      }
      activeControl = control;
      try {
        const [bench, { masses }] = await Promise.all([
          import('./benchmark-suite.mjs'),
          import('./atomic-data.mjs'),
        ]);
        const key = { 'so3lr-tauri-s': 's', 'so3lr-tauri-m': 'm', 'so3lr-tauri-l': 'l' }[model] ?? 'm';
        const z = s.elements.map((el) => symbols.indexOf(el));
        const n = z.length;
        const charge = s.cell ? 0 : (s.charge ?? 0);
        const mult = s.cell ? 1 : (s.multiplicity ?? defaultMultiplicity(s.elements, charge));

        const x = Float64Array.from(s.coordinates.flat());
        const mass = z.map((i) => masses[i]);
        const massSum = mass.reduce((a, b) => a + b, 0);
        const kB = 8.617330337217213e-5;
        const dt = 0.09822694788464063;
        const decay = Math.exp(-0.001);
        const noiseScale = Math.sqrt(-Math.expm1(-0.002));
        const thermal = mass.map((m) => Math.sqrt((kB * 300) / m));
        // Deterministic 300 K Maxwell-Boltzmann starting velocities (COM removed)
        const v = new Float64Array(3 * n);
        let rng = 42 >>> 0;
        const randU = () => {
          rng = (rng + 0x6d2b79f5) >>> 0;
          let t = Math.imul(rng ^ (rng >>> 15), rng | 1);
          t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
          return (((t ^ (t >>> 14)) >>> 0) + 0.5) / 4294967296;
        };
        const randN = () => Math.sqrt(-2 * Math.log(randU())) * Math.cos(2 * Math.PI * randU());
        for (let i = 0; i < 3 * n; i++) v[i] = thermal[Math.floor(i / 3)] * randN();
        for (let k = 0; k < 3; k++) {
          let cm = 0;
          for (let i = 0; i < n; i++) cm += (v[3 * i + k] * mass[i]) / massSum;
          for (let i = 0; i < n; i++) v[3 * i + k] -= cm;
        }

        if (engine === 'kernels') {
          if (s.cell) throw Error('Browser CPU kernels support isolated molecules only.');
          const { createKernelEvaluator } = await import('./kernel-force.mjs');
          const cfg = {
            ...bench.CPU_BENCHMARK_CONFIG,
            ...(Number.isFinite(warmupTargetMs) ? { warmupTargetMs } : {}),
            ...(Number.isFinite(blockTargetMs) ? { blockTargetMs } : {}),
            ...(Number.isInteger(blocks) && blocks > 0 ? { blocks } : {}),
          };
          postMessage({ benchmarkProgress: true, runId, phase: 'compile' });
          const kernel = await createKernelEvaluator(key, z, charge, mult - 1);
          try {
            let forces = kernel(x).forces;
            if (control.isCancelled()) throw Object.assign(Error('Cancelled'), { cancelled: true });

            const stepBaoab = () => {
              for (let i = 0; i < n; i++) {
                const invM = 0.5 * dt / mass[i], base = 3 * i;
                v[base] += invM * forces[base];
                v[base + 1] += invM * forces[base + 1];
                v[base + 2] += invM * forces[base + 2];
                x[base] += 0.5 * dt * v[base];
                x[base + 1] += 0.5 * dt * v[base + 1];
                x[base + 2] += 0.5 * dt * v[base + 2];
                const sig = noiseScale * thermal[i];
                v[base] = decay * v[base] + sig * randN();
                v[base + 1] = decay * v[base + 1] + sig * randN();
                v[base + 2] = decay * v[base + 2] + sig * randN();
                x[base] += 0.5 * dt * v[base];
                x[base + 1] += 0.5 * dt * v[base + 1];
                x[base + 2] += 0.5 * dt * v[base + 2];
              }
              const out = kernel(x);
              if (!Number.isFinite(out.energy) || !out.forces.every(Number.isFinite)) {
                throw Error('Non-finite CPU kernel output.');
              }
              forces = out.forces;
              for (let i = 0; i < n; i++) {
                const invM = 0.5 * dt / mass[i], base = 3 * i;
                v[base] += invM * forces[base];
                v[base + 1] += invM * forces[base + 1];
                v[base + 2] += invM * forces[base + 2];
              }
            };

            // Warmup: >= minWarmupSteps AND >= warmupTargetMs
            postMessage({ benchmarkProgress: true, runId, phase: 'warmup' });
            const minWarm = Math.max(cfg.warmupMinSteps, Math.min(40, Math.round(minWarmupSteps)));
            let warmSteps = 0, warmMs = 0;
            while (warmSteps < minWarm || warmMs < cfg.warmupTargetMs) {
              if (control.isCancelled()) throw Object.assign(Error('Cancelled'), { cancelled: true });
              const t0 = performance.now();
              stepBaoab();
              warmMs += Math.max(1e-3, performance.now() - t0);
              warmSteps++;
              if (warmMs >= 1500 && warmSteps >= cfg.warmupMinSteps) break;
              if (warmSteps % 4 === 0) await new Promise((r) => setTimeout(r, 0));
            }
            const estMsPerStep = warmMs / Math.max(1, warmSteps);
            const blockSteps = bench.chooseBlockSteps(estMsPerStep, cfg);
            const blockResults = [];

            for (let b = 0; b < cfg.blocks; b++) {
              if (control.isCancelled()) throw Object.assign(Error('Cancelled'), { cancelled: true });
              postMessage({
                benchmarkProgress: true,
                runId,
                phase: 'block',
                block: b + 1,
                blocks: cfg.blocks,
                step: 0,
                blockSteps,
              });
              let computeMs = 0, chunkStart = performance.now();
              let tSlice = chunkStart;
              for (let st = 1; st <= blockSteps; st++) {
                stepBaoab();
                const now = performance.now();
                if (st === blockSteps || now - tSlice >= 120) {
                  computeMs += Math.max(1e-3, now - tSlice);
                  postMessage({
                    benchmarkFrame: true,
                    runId,
                    block: b + 1,
                    blocks: cfg.blocks,
                    step: st,
                    total: blockSteps,
                    positions: triples(x),
                  });
                  await new Promise((r) => setTimeout(r, 0));
                  if (control.isCancelled()) throw Object.assign(Error('Cancelled'), { cancelled: true });
                  tSlice = performance.now();
                }
              }
              blockResults.push({ steps: blockSteps, elapsedMs: computeMs });
            }

            const stats = bench.computeBlockStats(blockResults, n, cfg);
            postMessage({
              benchmarkResult: true,
              runId,
              engine: 'kernels',
              atoms: n,
              warmupSteps: warmSteps,
              warmupMs: warmMs,
              ...stats,
            });
          } finally {
            kernel.free();
          }
          return;
        }

        const wg = await import('./webgpu-force.mjs');
        const cfg = {
          ...bench.BENCHMARK_CONFIG,
          ...(Number.isFinite(warmupTargetMs) ? { warmupTargetMs } : {}),
          ...(Number.isFinite(blockTargetMs) ? { blockTargetMs } : {}),
          ...(Number.isInteger(blocks) && blocks > 0 ? { blocks } : {}),
        };
        const device = await wg.webgpuDevice();
        const adapterInfo = device.so3lrAdapterInfo ?? {};
        postMessage({ benchmarkProgress: true, runId, phase: 'compile' });
        const ev = await wg.createWebGPUEvaluator(key, z, charge, mult - 1, {
          cell: s.cell ?? null,
          barostat: false,
          task: 'md',
        });
        try {
          // Stage 0: initial force eval (sizes neighbor list & compiles force shaders)
          await ev(x);
          if (control.isCancelled()) throw Object.assign(Error('Cancelled'), { cancelled: true });

          // Stage 1: priming MD burst (compiles MD pipelines & sizes MD_HEADROOM)
          postMessage({ benchmarkProgress: true, runId, phase: 'warmup' });
          const primeSteps = Math.max(4, cfg.primeSteps);
          const prime = await ev.md({
            x, v, mass, thermal, dt, decay, noiseScale, seed: 3, from: 0, to: primeSteps,
            temperature: 300, barostat: null,
            record: (st) => st === primeSteps,
            ...control,
          }, () => {}, null);
          if (control.isCancelled()) throw Object.assign(Error('Cancelled'), { cancelled: true });
          let xCur = prime?.x ?? x;
          let vCur = prime?.v ?? v;

          // Stage 2: discarded steady-state warmup (>= minWarmupSteps AND >= ~250 ms)
          const warm1Steps = Math.max(40, Math.min(200, Math.round(minWarmupSteps)));
          const tW1 = performance.now();
          const warm1 = await ev.md({
            x: xCur, v: vCur, mass, thermal, dt, decay, noiseScale, seed: 7, from: 0, to: warm1Steps,
            temperature: 300, barostat: null,
            record: (st) => st === warm1Steps,
            ...control,
          }, () => {}, () => {});
          const warm1Ms = Math.max(1e-3, performance.now() - tW1);
          if (control.isCancelled()) throw Object.assign(Error('Cancelled'), { cancelled: true });
          xCur = warm1?.x ?? xCur;
          vCur = warm1?.v ?? vCur;
          const done1 = warm1?.step || warm1Steps;
          let estMsPerStep = warm1Ms / done1;
          let warmupStepsDone = done1;
          let warmupElapsedMs = warm1Ms;

          if (warm1Ms < cfg.warmupTargetMs) {
            const extraSteps = Math.max(
              warm1Steps,
              Math.min(cfg.maxBlockSteps, Math.round((cfg.warmupTargetMs - warm1Ms) / Math.max(1e-4, estMsPerStep))),
            );
            const tW2 = performance.now();
            const warm2 = await ev.md({
              x: xCur, v: vCur, mass, thermal, dt, decay, noiseScale, seed: 11, from: 0, to: extraSteps,
              temperature: 300, barostat: null,
              record: (st) => st === extraSteps,
              ...control,
            }, () => {}, () => {});
            const warm2Ms = Math.max(1e-3, performance.now() - tW2);
            if (control.isCancelled()) throw Object.assign(Error('Cancelled'), { cancelled: true });
            xCur = warm2?.x ?? xCur;
            vCur = warm2?.v ?? vCur;
            const done2 = warm2?.step || extraSteps;
            estMsPerStep = warm2Ms / done2;
            warmupStepsDone += done2;
            warmupElapsedMs += warm2Ms;
          }

          // Stage 3: 3 consecutive steady-state timed blocks (~0.8–1.0 s each, clamped to [120, 6000])
          const blockSteps = bench.chooseBlockSteps(estMsPerStep, cfg);
          const blockResults = [];
          let lastEmit = 0;
          for (let b = 0; b < cfg.blocks; b++) {
            if (control.isCancelled()) throw Object.assign(Error('Cancelled'), { cancelled: true });
            postMessage({
              benchmarkProgress: true,
              runId,
              phase: 'block',
              block: b + 1,
              blocks: cfg.blocks,
              step: 0,
              blockSteps,
            });
            const t0 = performance.now();
            const res = await ev.md({
              x: xCur, v: vCur, mass, thermal, dt, decay, noiseScale, seed: 101 + b, from: 0, to: blockSteps,
              temperature: 300, barostat: null,
              record: (st) => st === blockSteps,
              ...control,
            }, (frame) => {
              postMessage({
                benchmarkFrame: true,
                runId,
                block: b + 1,
                blocks: cfg.blocks,
                step: frame.step,
                total: blockSteps,
                positions: triples(frame.x),
              });
            }, (st, xp) => {
              const now = performance.now();
              if (xp && now - lastEmit >= 75) {
                lastEmit = now;
                postMessage({
                  benchmarkFrame: true,
                  runId,
                  block: b + 1,
                  blocks: cfg.blocks,
                  step: st,
                  total: blockSteps,
                  positions: triples(xp),
                });
              }
            });
            const elapsedMs = Math.max(1e-3, performance.now() - t0);
            if (control.isCancelled()) throw Object.assign(Error('Cancelled'), { cancelled: true });
            xCur = res?.x ?? xCur;
            vCur = res?.v ?? vCur;
            blockResults.push({ steps: res?.step || blockSteps, elapsedMs });
          }

          const stats = bench.computeBlockStats(blockResults, n, cfg);
          postMessage({
            benchmarkResult: true,
            runId,
            atoms: n,
            warmupSteps: warmupStepsDone,
            warmupMs: warmupElapsedMs,
            ...stats,
            adapterInfo,
            f16: Boolean(device.so3lrF16),
            subgroups: Boolean(device.so3lrSubgroups),
          });
        } finally {
          ev.free();
        }
      } catch (error) {
        if (error?.cancelled || control.isCancelled()) postMessage({ benchmarkResult: true, runId, cancelled: true });
        else postMessage({ benchmarkResult: true, runId, error: error.message });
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
      const dev = await (await import('./webgpu-force.mjs')).webgpuDevice();
      postMessage({ probeResult: true, gpu: true, adapterInfo: dev.so3lrAdapterInfo ?? null, f16: Boolean(dev.so3lrF16), subgroups: Boolean(dev.so3lrSubgroups) });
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
      await releaseSnapEvaluator();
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
        if (pendingControls.size || activeControl || latestProbeId > handledProbeId || cachedProbeEval || cachedSnapEval || sculptSession || sculptRunning || pendingSculpt) return;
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
    await releaseSnapEvaluator();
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
