import { simulate } from './browser-simulation.mjs';

function createRunControl() {
  let paused = false;
  let waitingAt = 0;
  let totalPausedMs = 0;
  let resumeWaiter = null;
  return {
    isPaused: () => paused,
    pausedMs: () => totalPausedMs + (waitingAt > 0 ? performance.now() - waitingAt : 0),
    pause() {
      paused = true;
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
    async waitIfPaused(onSettled) {
      if (!paused) return;
      waitingAt = performance.now();
      onSettled?.();
      while (paused) {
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

self.onmessage = async ({ data }) => {
  if (data?.control) {
    if (data.control === 'pause') activeControl?.pause();
    else if (data.control === 'resume') activeControl?.resume();
    return;
  }
  const { structure, config, probe } = data;
  // whether this worker can run the WebGPU engine (structures over 256 atoms need it)
  if (probe === 'gpu') {
    try {
      await (await import('./webgpu-force.mjs')).webgpuDevice();
      postMessage({ gpu: true });
    } catch (error) {
      postMessage({ gpu: false, reason: error.message });
    }
    return;
  }
  const control = (activeControl = createRunControl());
  try {
    const result = await simulate(
      structure,
      config,
      (step, positions, elapsedS, extra) => postMessage({ step, positions, elapsedS, ...extra }),
      control,
    );
    postMessage({ result });
  } catch (error) {
    postMessage({ error: error.message });
  } finally {
    if (activeControl === control) activeControl = null;
  }
};
