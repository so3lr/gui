// With the web/ directory served at TEST_URL, run this with Node and Playwright.
const assert = require('node:assert/strict');
const { chromium, webkit } = require('playwright');
const { readFile } = require('node:fs/promises');
const reference = require('./test_data/browser_forces.json');

async function main() {
  const browser =
    process.env.BROWSER === 'webkit'
      ? await webkit.launch()
      : await chromium.launch({ executablePath: process.env.CHROME_PATH });
  try {
    const context = await browser.newContext({ reducedMotion: 'reduce' });
    const page = await context.newPage();
    const calculations = [];
    context.on('request', (req) => {
      if (req.method() !== 'GET' || new URL(req.url()).pathname.includes('/api/'))
        calculations.push(req.url());
    });
    await page.goto(process.env.TEST_URL || 'http://localhost:8000/gui/');
    await page.locator('#scrub').waitFor({ state: 'visible' });
    assert.equal(await page.locator('#trajectory-name').textContent(), 'Saved 500 ps trajectory');
    assert.match(await page.locator('#molecular-info').textContent(), /522 atoms/);
    // The opening three peptides need a GPU to run; the checks below use Ala15 (162 atoms).
    await page.goto(new URL('?example=ala15', page.url()).href);
    await page.locator('#scrub').waitFor({ state: 'visible' });
    assert.equal(await page.locator('#trajectory-name').textContent(), 'Saved 500 ps trajectory');
    assert.equal(await page.locator('#action').textContent(), 'Run dynamics');
    await page.click('#open-file-btn');
    await page.click('#import-tab-traj');
    const importer = page.getByRole('dialog', { name: 'Open trajectory' });
    assert.ok(await importer.getByRole('link', { name: 'Local service setup' }).isVisible());
    assert.ok(await importer.locator('#trajectory-pane').isVisible());
    await page.keyboard.press('Escape');

    const selectedModel = page.locator('input[name=potential]:checked');
    assert.equal(await selectedModel.inputValue(), 'so3lr-tauri-m');
    assert.match(await page.locator('#provenance').textContent(), /Tauri M/);
    assert.equal(await page.locator('#md-steps').inputValue(), '10000');
    assert.equal(await page.locator('#duration').textContent(), '10 ps');

    // The force engines against the float32 references: the so3lr CPU engine's kernels and WebGPU.
    // FORCE_ENGINES=kernels checks the CPU kernels; FORCE_ENGINES=webgpu checks WebGPU, in float32.
    const engines = (process.env.FORCE_ENGINES || 'kernels').split(',');
    for (const engine of engines) for (const { id, model, e, f } of reference) {
      const actual = await page.evaluate(
        async ({ id, model, engine }) => {
          const { createForceEvaluator } = await import('./browser-force.mjs');
          if (engine === 'webgpu') (await import('./webgpu-force.mjs')).options.f16 = false;
          const { symbols } = await import('./atomic-data.mjs');
          const inputs = await (await fetch('molecules.json')).json();
          let structure = inputs.find((s) => s.id === id);
          if (!structure) {
            const catalog = await (await fetch('paper-catalog.json')).json();
            const item = catalog.find((s) => s.id === id);
            structure = { ...item, ...(await (await fetch(item.structure_file)).json()) };
          }
          const evaluate = createForceEvaluator(
            'so3lr-tauri-' + model,
            structure.elements.map((el) => symbols.indexOf(el)),
            structure.charge,
            { engine },
          );
          const { energy, forces, engine: used } = await evaluate(structure.coordinates.flat());
          return { energy, forces: [...forces], used };
        },
        { id, model, engine },
      );
      const label = id + ' ' + model + ' (' + engine + ')';
      assert.equal(actual.used, engine, label + ' engine');
      assert.ok(Math.abs(e - actual.energy) < 0.002, label + ' total energy (eV)');
      assert.equal(f.length, actual.forces.length);
      assert.ok(
        f.every((v, i) => Math.abs(v - actual.forces[i]) < 0.001),
        label + ' force components (eV/Å)',
      );
    }

    for (const engine of engines) {
      // Open shells: CH3 radical, Tauri S; the reference is the so3lr CPU engine's float64 energy.
      const radical = await page.evaluate(async (engine) => {
        const { createForceEvaluator } = await import('./browser-force.mjs');
        const x = [0, 0, 0, 1.08, 0, 0, -0.54, 0.935, 0, -0.54, -0.935, 0];
        const doublet = await createForceEvaluator('so3lr-tauri-s', [6, 1, 1, 1], 0, { multiplicity: 2, engine })(x);
        return { energy: doublet.energy, engine: doublet.engine };
      }, engine);
      assert.equal(radical.engine, engine);
      assert.ok(Math.abs(radical.energy - -14.5726252) < 0.002, 'CH3 doublet energy (eV)');
      const promotion = await page.evaluate(async (engine) => {
        const {createForceEvaluator} = await import('./browser-force.mjs');
        const {symbols} = await import('./atomic-data.mjs');
        const structures = await (await fetch('molecules.json')).json();
        const gc = structures.find(s => s.id === 'stacked-gc');
        const model = engine === 'webgpu' ? 'so3lr-tauri-m' : 'so3lr-tauri-l';
        const make = () => createForceEvaluator(model, gc.elements.map(el => symbols.indexOf(el)), gc.charge, {engine});
        // A 1% contraction takes this geometry from 634 to 644 short-range pairs.
        const x = gc.coordinates.flat(), contracted = x.map(v => v * 0.99);
        const evaluate = make();
        const original = await evaluate(x);
        const promoted = await evaluate(contracted), fresh = await make()(contracted);
        const restored = await evaluate(x);
        return [[promoted, fresh], [restored, original]].map(([a,b]) => ({
          energy: Math.abs(a.energy - b.energy),
          force: Math.max(...a.forces.map((v,i) => Math.abs(v - b.forces[i]))),
        }));
      }, engine);
      assert.ok(promotion.every(d => d.energy < 0.002 && d.force < 0.001), 'Neighbor capacity change (' + engine + ')');
    }

    const populationError = await page.evaluate(async () => {
      const resp = await fetch('ala15-paper.recording.gz');
      let bytes = new Uint8Array(await resp.arrayBuffer());
      if (bytes[0] === 0x1f && bytes[1] === 0x8b) {
        bytes = new Uint8Array(await new Response(new Blob([bytes]).stream().pipeThrough(new DecompressionStream('gzip'))).arrayBuffer());
      }
      const size = new DataView(bytes.buffer, bytes.byteOffset, 4).getUint32(0, true);
      const saved = JSON.parse(new TextDecoder().decode(bytes.subarray(4, 4 + size)));
      const { frames_encoding: { decimals, frames: count, atoms }, ...result } = saved.result;
      const data = bytes.subarray(4 + size), n = 3 * count * atoms, scale = 10 ** decimals;
      const frames = Array.from({ length: count }, () => Array.from({ length: atoms }, () => [0, 0, 0]));
      for (let axis = 0, i = 0; axis < 3; axis++) {
        const sum = new Int32Array(atoms);
        for (let f = 0; f < count; f++) for (let a = 0; a < atoms; a++, i++) {
          sum[a] += (data[i] | (data[n + i] << 8)) << 16 >> 16;
          frames[f][a][axis] = sum[a] / scale;
        }
      }
      const { analyzeFrames } = await import('./browser-analysis.mjs');
      const catalog = await (await fetch('molecules.json')).json();
      const ala15 = catalog.find(s => s.id === 'ala15_folded');
      const { peptide } = await analyzeFrames({ id: 'ala15_folded', elements: ala15.elements }, frames);
      return Math.max(
        ...Object.entries(peptide.fractions).flatMap(([code, values]) =>
          values.map((v, i) => Math.abs(result.analysis.peptide.fractions[code][i] - v)),
        ),
      );
    });
    assert.ok(populationError < 0.0001, 'Ala15 DSSP population discrepancy: ' + populationError);

    async function waitForResult() {
      await page.waitForFunction(
        () =>
          !document.querySelector('#job-error').hidden ||
          (!document.querySelector('#result').hidden &&
            document.querySelector('#provenance').textContent.includes('Browser calculation')),
        null,
        { timeout: 90_000 },
      );
      assert.ok(
        await page.locator('#job-error').isHidden(),
        await page.locator('#job-error').textContent(),
      );
    }
    await page.locator('#md-steps').fill('3');
    assert.ok(await page.locator('#viewport-player').isVisible());
    assert.equal(await page.locator('#trajectory-name').textContent(), 'Saved 500 ps trajectory');
    await page.locator('#scrub').focus();
    await page.keyboard.press('ArrowRight');
    await page.getByRole('button', { name: 'Restart recording' }).click();
    assert.equal(await page.locator('#scrub').inputValue(), '0');
    assert.equal(await page.locator('#md-steps').inputValue(), '3');
    await page.click('#action');
    await waitForResult();
    assert.equal(await page.locator('#frame-index').textContent(), '3 fs / 3 fs');
    assert.equal(await page.locator('#scrub').getAttribute('aria-valuetext'), '3 fs / 3 fs');
    assert.equal(await page.locator('#trajectory-name').textContent(), 'Dynamics trajectory');
    assert.equal(await page.locator('#scrub').getAttribute('max'), '3');
    assert.ok(await page.locator('#result').evaluate((el) => el.classList.contains('drawer-closed')));
    assert.ok(await page.locator('#run-result-bar').isVisible());
    assert.ok(await page.locator('#analysis-toggle').isVisible());
    await page.click('#run-open-analysis');
    assert.ok(await page.getByText('Secondary structure over time', { exact: true }).isVisible());
    await page.click('#result-to-run');
    assert.ok(await page.locator('#result').evaluate((el) => el.classList.contains('drawer-closed')));

    await page.click('#open-file-btn');
    await page
      .locator('#coordinates')
      .fill('3\nStretched water\nO 0 0 0\nH 1.18 0 0\nH -0.24 0.927 0');
    await page.click('#read-paste');
    await page.locator('#importer').waitFor({ state: 'hidden' });
    assert.equal(await selectedModel.inputValue(), 'so3lr-tauri-s');
    await page.selectOption('#method', 'relax');
    assert.equal(await page.locator('#action').textContent(), 'Optimize geometry');
    await page.click('#action');
    await waitForResult();
    assert.ok(await page.locator('#result').evaluate((el) => el.classList.contains('drawer-closed')));
    assert.match(await page.locator('#run-result-summary').textContent(), /Converged/);
    assert.match(await page.locator('#measurements').textContent(), /Converged/);
    const pending = page.waitForEvent('download');
    await page.click('#save-trajectory');
    const xyz = await readFile(await (await pending).path(), 'utf8');
    const energies = [...xyz.matchAll(/\benergy=([-+0-9.eE]+)/g)].map((m) => Number(m[1]));
    assert.ok(energies.length > 1 && energies.at(-1) < energies[0]);
    assert.match(xyz, /model=so3lr-tauri-s/);
    assert.match(xyz, /optimizer="LBFGS"/);
    await page.locator('#omnibox-input').fill('C[NH3+]');
    await page.locator('#omnibox-input').press('Enter');
    await page.waitForFunction(() => document.querySelector('#charge')?.value === '1');
    assert.equal(await page.locator('#charge').inputValue(), '1');
    await page.selectOption('#method', 'md');
    await page.locator('#md-steps').fill('10000');
    await page.click('#action');
    await page.waitForFunction(() => /Step [1-9]\d/.test(document.getElementById('engine-note').textContent));
    await page.click('#pause-job');
    assert.equal(await page.locator('#pause-job').textContent(), 'Resume');
    await page.click('#cancel-job');
    await page.locator('#action:not(:disabled)').waitFor();
    assert.match(await page.locator('#provenance').textContent(), /^Stopped calculation/);
    assert.ok(Number(await page.locator('#scrub').getAttribute('max')) >= 1);
    assert.ok(await page.locator('#pause-job').isHidden());
    await page.locator('#md-steps').fill('2');
    await page.click('#action');
    await waitForResult();
    assert.equal(await page.locator('#scrub').getAttribute('max'), '2');
    await page.goto(new URL('?example=ala15&view=structure', page.url()).href);
    await page.locator('#action:not(:disabled)').waitFor();
    assert.equal(await selectedModel.inputValue(), 'so3lr-tauri-m');
    await page.goto(new URL('?example=paper-benchmark-torsionnet500', page.url()).href);
    await page.locator('#action:not(:disabled)').waitFor();
    assert.equal(await page.locator('#method').inputValue(), 'relax');
    assert.equal(await page.locator('#force-limit').inputValue(), '0.01');
    assert.equal(await page.locator('#max-steps').inputValue(), '2000');
    assert.ok(await page.locator('#setup').evaluate(form => form.checkValidity()));
    await page.click('#action');
    await waitForResult();
    assert.ok(await page.locator('#result').evaluate((el) => el.classList.contains('drawer-closed')));
    assert.match(await page.locator('#run-result-summary').textContent(), /Converged/);
    assert.match(await page.locator('#measurements').textContent(), /Converged/);
    const torsionDownload = page.waitForEvent('download');
    await page.click('#save-trajectory');
    const torsionXYZ = await readFile(await (await torsionDownload).path(), 'utf8');
    assert.match(torsionXYZ, /optimizer="LBFGS"/);
    assert.match(torsionXYZ, /force_backend="(so3lr CPU-engine kernels \(WebAssembly\)|SO3LR WebGPU kernels \(GPU\))"/);
    const hasCharges = /Properties=[^\n]*:partial_charges:R:1/.test(torsionXYZ);
    const expectedCols = hasCharges ? 7 : 6;
    const lastAtoms = torsionXYZ.trim().split('\n').slice(-28).map(line => line.split(/\s+/).slice(1).map(Number));
    assert.ok(lastAtoms.every(atom => atom.length === expectedCols && Math.hypot(...atom.slice(-3)) <= 0.01));
    // The first four atoms span the inter-ring bond in the deposited XYZ.
    const bonds = lastAtoms.slice(0, 3).map((a, i) => a.slice(0, 3).map((v, k) => lastAtoms[i+1][k] - v));
    const cross = (a, b) => [a[1]*b[2]-a[2]*b[1], a[2]*b[0]-a[0]*b[2], a[0]*b[1]-a[1]*b[0]];
    const n1 = cross(bonds[0], bonds[1]), n2 = cross(bonds[1], bonds[2]);
    const cosine = n1.reduce((sum, v, i) => sum + v*n2[i], 0) / (Math.hypot(...n1) * Math.hypot(...n2));
    assert.ok(Math.abs(cosine) > Math.cos(3 * Math.PI / 180), 'Final inter-ring torsion within 3° of planar');

    // Track C: single-point energy on CH3 radical (multiplicity=2) and client-side trajectory import.
    await page.click('#open-file-btn');
    await page.locator('#coordinates').fill('4\nCH3 radical\nC 0 0 0\nH 1.08 0 0\nH -0.54 0.935 0\nH -0.54 -0.935 0');
    await page.click('#read-paste');
    await page.locator('#importer').waitFor({ state: 'hidden' });
    assert.equal(await page.locator('#multiplicity').inputValue(), '2');
    await page.selectOption('#method', 'energy');
    assert.equal(await page.locator('#action').textContent(), 'Calculate energy');
    await page.click('#action');
    await waitForResult();
    assert.ok(await page.locator('#result').evaluate((el) => !el.classList.contains('drawer-closed')));
    assert.match(await page.locator('#provenance').textContent(), /2S\+1 = 2/);
    assert.match(await page.locator('#measurements').textContent(), /Potential energy/);
    assert.ok(await page.locator('#viewport-player').isHidden());

    await page.click('#open-file-btn');
    await page.click('#import-tab-traj');
    const trajDialog = page.getByRole('dialog', { name: 'Open trajectory' });
    const sampleTraj = [
      '3',
      'Properties=species:S:1:pos:R:3 pbc="F F F" charge=0 task=md time_fs=0 step=0 energy=-10.12 temperature_K=295',
      'O 0 0 0', 'H 0.96 0 0', 'H -0.24 0.93 0',
      '3',
      'Properties=species:S:1:pos:R:3 pbc="F F F" charge=0 task=md time_fs=5 step=5 energy=-10.11 temperature_K=305',
      'O 0.01 0 0', 'H 0.97 0.01 0', 'H -0.23 0.92 0',
    ].join('\n');
    await trajDialog.locator('#trajectory-file').setInputFiles({
      name: 'water-mini.extxyz',
      mimeType: 'text/plain',
      buffer: Buffer.from(sampleTraj, 'utf8'),
    });
    await trajDialog.locator('#analyze-file').click();
    await trajDialog.waitFor({ state: 'hidden' });
    assert.ok(await page.locator('#result').evaluate((el) => !el.classList.contains('drawer-closed')));
    assert.equal(await page.locator('#trajectory-name').textContent(), 'Imported trajectory');
    assert.equal(await page.locator('#scrub').getAttribute('max'), '1');

    assert.deepEqual(calculations, []);
  } finally {
    await browser.close();
  }
}
main().catch((error) => {
  console.error(error);
  process.exitCode = 1;
});
