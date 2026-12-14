import { simulate } from './browser-simulation.mjs';
self.onmessage = async ({ data: { structure, config, probe } }) => {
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
  try {
    const result = await simulate(structure, config, (step, positions, elapsedS) =>
      postMessage({ step, positions, elapsedS }),
    );
    postMessage({ result });
  } catch (error) {
    postMessage({ error: error.message });
  }
};
