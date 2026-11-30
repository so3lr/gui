// Time to a run's first forces in a fresh Node process (as a new GUI worker): import
// browser-force.mjs, build an evaluator and evaluate Ala4 once; then a second evaluator in the
// same process (the GUI's later runs, which share a worker).
//   node benchmarks/first-forces.mjs <model s|m|l> <engine kernels|iree>
import fs from 'node:fs';
import { fileURLToPath } from 'node:url';

const realFetch = globalThis.fetch;
globalThis.fetch = async (url) => {
  const u = new URL(url);
  if (u.protocol !== 'file:') return realFetch(url);
  return new Response(fs.readFileSync(fileURLToPath(u)));
};
const [model = 's', engine = 'kernels'] = process.argv.slice(2);
const web = new URL('../web/', import.meta.url);
const ala4 = JSON.parse(fs.readFileSync(new URL('molecules.json', web))).find((s) => s.id === 'ala4');
const t0 = performance.now();
const { createForceEvaluator } = await import(new URL('browser-force.mjs', web).href);
const { symbols } = await import(new URL('atomic-data.mjs', web).href);
const species = ala4.elements.map((e) => symbols.indexOf(e));
const run = async () => {
  const evaluate = createForceEvaluator('so3lr-tauri-' + model, species, ala4.charge || 0, { engine });
  return evaluate(ala4.coordinates.flat());
};
const first = await run();
const t1 = performance.now();
const second = await run();
const t2 = performance.now();
console.log(JSON.stringify({ model, engine: first.engine, molecule: 'ala4', first_ms: +(t1 - t0).toFixed(1),
  second_run_ms: +(t2 - t1).toFixed(1), energy: second.energy }));
