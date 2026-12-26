import { simulate } from './browser-simulation.mjs';
import { symbols } from './atomic-data.mjs';

function createRunControl() {
  let paused = false;
  let cancelled = false;
  let waitingAt = 0;
  let totalPausedMs = 0;
  let resumeWaiter = null;
  return {
    isPaused: () => paused,
    isCancelled: () => cancelled,
    pausedMs: () => totalPausedMs + (waitingAt > 0 ? performance.now() - waitingAt : 0),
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
// one system on the GPU at a time: when it refuses work, it does not say whose
let runTail = Promise.resolve();
const inTurn = (task) => (runTail = runTail.catch(() => {}).then(task));

self.onmessage = async ({ data }) => {
  if (data?.control) {
    const target = data.runId != null ? pendingControls.get(data.runId) : activeControl;
    if (data.control === 'pause') target?.pause();
    else if (data.control === 'resume') target?.resume();
    else if (data.control === 'cancel') target?.cancel();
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
  if (warmup?.model) {
    const key = { 'so3lr-tauri-s': 's', 'so3lr-tauri-m': 'm', 'so3lr-tauri-l': 'l' }[warmup.model];
    const { elements, task, cell, barostat } = warmup;
    if (key) import('./webgpu-force.mjs').then(async (m) => {
      await m.loadWebGPUModel(key);
      // (a run asked for meanwhile sets up its own system)
      if (elements && !pendingControls.size) await inTurn(async () => {
        if (pendingControls.size || activeControl) return;
        (await m.createWebGPUEvaluator(key, elements.map((el) => symbols.indexOf(el)), 0, 0, { task, cell, barostat })).free();
      });
    }).catch(() => {});
    return;
  }
  const control = createRunControl();
  if (runId != null) pendingControls.set(runId, control);
  const tag = runId !== undefined ? { runId } : {};
  inTurn(async () => {
    if (control.isCancelled()) {
      postMessage({ ...tag, cancelled: true });
      if (runId != null) pendingControls.delete(runId);
      return;
    }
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
