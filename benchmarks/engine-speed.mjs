// Time the GUI's two browser force engines (browser-force.mjs: the so3lr CPU engine's kernels and
// the IREE kernels) on its library molecules, one thread, in Node or a browser page:
//   node benchmarks/engine-speed.mjs [models=s,m,l] [engines=kernels,iree] [ids] [seconds=2]
// Per molecule: the first evaluation of a new evaluator (in a fresh process the first one of each
// model also loads its module and weights and builds its tables) and the median of the
// evaluations after three warm-up calls, the whole force call (the IREE path's pair lists in
// JavaScript included, as in a run). Prints one JSON line per molecule and engine.
const inNode = typeof process !== 'undefined' && !!process.versions?.node;

export async function timeEngines({ web, models, engines, ids, seconds, log = console.log }) {
  const load = async (path) => {
    if (inNode) {
      const fs = await import('node:fs');
      return JSON.parse(fs.readFileSync(new URL(path, web)));
    }
    return (await fetch(new URL(path, web))).json();
  };
  const { createForceEvaluator } = await import(new URL('browser-force.mjs', web).href);
  const { symbols } = await import(new URL('atomic-data.mjs', web).href);
  const items = [...(await load('molecules.json')), ...(await load('paper-catalog.json'))];
  const rows = [];
  for (const engine of engines)
    for (const model of models)
      for (const item of items) {
        if (ids.length ? !ids.includes(item.id) : !item.elements && !item.structure_file) continue;
        const st = item.structure_file ? { ...item, ...(await load(item.structure_file)) } : item;
        if (!st.elements || st.cell || st.elements.length > 256) continue;
        const species = st.elements.map((el) => symbols.indexOf(el));
        const x = Float64Array.from(st.coordinates.flat());
        const t0 = performance.now();
        const evaluate = createForceEvaluator('so3lr-tauri-' + model, species, st.charge || 0, { engine });
        let result = await evaluate(x);
        const first = performance.now() - t0;
        for (let k = 0; k < 3; k++) result = await evaluate(x);
        const times = [];
        const start = performance.now();
        while (times.length < 10 || (performance.now() - start < 1e3 * seconds && times.length < 2000)) {
          const a = performance.now();
          result = await evaluate(x);
          times.push(performance.now() - a);
        }
        times.sort((a, b) => a - b);
        const row = {
          id: st.id,
          model,
          engine: result.engine,
          atoms: species.length,
          first_ms: +first.toFixed(1),
          median_ms: +times[times.length >> 1].toFixed(3),
          min_ms: +times[0].toFixed(3),
          evaluations: times.length,
          energy: result.energy,
        };
        rows.push(row);
        log(JSON.stringify(row));
      }
  return rows;
}

const isMain = async () => {
  const fs = await import('node:fs');
  const { fileURLToPath } = await import('node:url');
  return fs.realpathSync(process.argv[1]) === fs.realpathSync(fileURLToPath(import.meta.url));
};
if (inNode && process.argv[1] && (await isMain())) {
  const fs = await import('node:fs');
  const { fileURLToPath } = await import('node:url');
  // the modules fetch their binaries next to themselves: file URLs read from disk
  const realFetch = globalThis.fetch;
  globalThis.fetch = async (url) => {
    const u = new URL(url);
    if (u.protocol !== 'file:') return realFetch(url);
    return new Response(fs.readFileSync(fileURLToPath(u)));
  };
  const [models = 's,m,l', engines = 'kernels,iree', ids = '', seconds = '2'] = process.argv.slice(2);
  await timeEngines({
    web: new URL('../web/', import.meta.url),
    models: models.split(','),
    engines: engines.split(','),
    ids: ids ? ids.split(',') : [],
    seconds: Number(seconds),
  });
}
