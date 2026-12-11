// The browser force engines against test_data/browser_forces.json in Node, with each fixture's
// margin (test_browser.cjs checks the same in a browser, pass or fail):
//   node browser-engine/fixtures.mjs [engines=kernels,iree]   (webgpu: in a browser, Tauri M only)
import fs from 'node:fs';
import { fileURLToPath } from 'node:url';

const realFetch = globalThis.fetch;
globalThis.fetch = async (url) => {
  const u = new URL(url);
  if (u.protocol !== 'file:') return realFetch(url);
  return new Response(fs.readFileSync(fileURLToPath(u)));
};
const web = new URL('../web/', import.meta.url);
const read = (path) => JSON.parse(fs.readFileSync(new URL(path, web)));
const { createForceEvaluator } = await import(new URL('browser-force.mjs', web).href);
const { symbols } = await import(new URL('atomic-data.mjs', web).href);
const reference = JSON.parse(fs.readFileSync(new URL('../test_data/browser_forces.json', import.meta.url)));
const items = [...read('molecules.json'), ...read('paper-catalog.json')];
let failed = 0;
for (const engine of (process.argv[2] || 'kernels,iree').split(',')) {
  let worstE = 0, worstF = 0;
  for (const { id, model, e, f } of reference) {
    if (engine === 'webgpu' && model !== 'm') continue;
    const item = items.find((s) => s.id === id);
    const st = item.structure_file ? { ...item, ...read(item.structure_file) } : item;
    const evaluate = createForceEvaluator('so3lr-tauri-' + model, st.elements.map((el) => symbols.indexOf(el)),
      st.charge, { engine });
    const out = await evaluate(st.coordinates.flat());
    const dE = Math.abs(out.energy - e);
    const dF = Math.max(...f.map((v, i) => Math.abs(v - out.forces[i])));
    worstE = Math.max(worstE, dE);
    worstF = Math.max(worstF, dF);
    const ok = out.engine === engine && dE < 0.002 && dF < 0.001;
    failed += !ok;
    console.log(`${ok ? 'ok  ' : 'FAIL'} ${engine.padEnd(7)} ${model} ${id.padEnd(30)} dE ${dE.toExponential(2)} eV  max dF ${dF.toExponential(2)} eV/A`);
  }
  console.log(`${engine}: worst dE ${worstE.toExponential(2)} eV (tolerance 2e-3), worst dF ${worstF.toExponential(2)} eV/A (1e-3)`);
}
process.exitCode = failed ? 1 : 0;
