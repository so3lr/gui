// The browser force engines timed in headless Chromium (Playwright), serving this checkout:
//   node benchmarks/engine-speed.cjs [models=s,m,l] [engines=kernels,iree] [ids] [seconds=2]
// First, the time to a run's first forces: a new worker that imports browser-force.mjs, builds an
// evaluator and evaluates once, twice per model and engine (the first with empty caches, the
// second with the browser's HTTP and code caches warm), then a second run in one worker (its
// worker_ms: the GUI's later runs, which share a worker). Then engine-speed.mjs's per-molecule
// timings in the page. CHROME_PATH picks the browser.
const http = require('node:http');
const fs = require('node:fs');
const path = require('node:path');
const { chromium } = require('playwright');

const root = path.resolve(__dirname, '..');
const types = { '.mjs': 'text/javascript', '.js': 'text/javascript', '.json': 'application/json',
  '.wasm': 'application/wasm', '.html': 'text/html', '.gz': 'application/gzip' };

async function main() {
  const [models = 's,m,l', engines = 'kernels,iree', ids = '', seconds = '2'] = process.argv.slice(2);
  const server = http.createServer((req, res) => {
    const url = new URL(req.url, 'http://x');
    if (url.pathname === '/blank.html') return res.end('<!doctype html><title>speed</title>');
    const file = path.join(root, decodeURIComponent(url.pathname));
    if (!file.startsWith(root) || !fs.existsSync(file)) { res.statusCode = 404; return res.end(); }
    res.setHeader('Content-Type', types[path.extname(file)] || 'application/octet-stream');
    fs.createReadStream(file).pipe(res);
  });
  await new Promise((resolve) => server.listen(0, '127.0.0.1', resolve));
  const base = 'http://127.0.0.1:' + server.address().port + '/';
  let browser;
  try {
    browser = await chromium.launch({ executablePath: process.env.CHROME_PATH });
    const page = await browser.newPage();
    page.on('console', (m) => console.log('[page]', m.text()));
    await page.goto(base + 'blank.html');
    console.log(JSON.stringify({ browser: browser.version(), userAgent: await page.evaluate(() => navigator.userAgent) }));
    for (const engine of engines.split(','))
      for (const model of models.split(','))
        for (const pass of ['cold', 'warm', 'same worker']) {
          const row = await page.evaluate(async ({ model, engine, again }) => {
            const ala4 = (await (await fetch('/web/molecules.json')).json()).find((s) => s.id === 'ala4');
            const { symbols } = await import('/web/atomic-data.mjs');
            const t0 = performance.now();
            const worker = new Worker('/benchmarks/first-step-worker.mjs', { type: 'module' });
            const once = () => new Promise((resolve) => {
              worker.onmessage = ({ data }) => resolve(data);
              worker.onerror = (e) => resolve({ error: e.message });
              worker.postMessage({ model: 'so3lr-tauri-' + model, species: ala4.elements.map((e) => symbols.indexOf(e)),
                x: ala4.coordinates.flat(), charge: ala4.charge || 0, engine });
            });
            let out = await once();
            if (again) out = await once();          // a second run in the same worker (the GUI's)
            worker.terminate();
            return { ...out, total_ms: performance.now() - t0 };
          }, { model, engine, again: pass === 'same worker' });
          console.log(JSON.stringify({ first_step: pass, model, engine, molecule: 'ala4', ...row }));
        }
    await page.evaluate(async (opts) => {
      const { timeEngines } = await import('/benchmarks/engine-speed.mjs');
      await timeEngines({ ...opts, web: new URL('/web/', location.href) });
    }, { models: models.split(','), engines: engines.split(','), ids: ids ? ids.split(',') : [], seconds: Number(seconds) });
  } finally {
    await browser?.close();
    server.close();
  }
}
main().catch((error) => { console.error(error); process.exitCode = 1; });
