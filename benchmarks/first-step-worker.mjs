// One force evaluation in a new worker, as a browser run starts (engine-speed.cjs).
self.onmessage = async ({ data: { model, species, x, charge, engine } }) => {
  try {
    const t0 = performance.now();
    const { createForceEvaluator } = await import('../web/browser-force.mjs');
    const result = await createForceEvaluator(model, species, charge, { engine })(x);
    postMessage({ engine: result.engine, energy: result.energy, worker_ms: performance.now() - t0 });
  } catch (error) {
    postMessage({ error: error.message });
  }
};
