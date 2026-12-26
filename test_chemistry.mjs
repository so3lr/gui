import assert from 'node:assert/strict';
import {test} from 'node:test';
import {readFileSync} from 'node:fs';
import {makePython, parseXYZ} from './web/chemistry.mjs';
import {forDevice} from './web/webgpu-kernels.mjs';

const atoms = 'H 0 0 0\nF 0 0 0.917';
const molecule = parseXYZ('2\nHF\n' + atoms, 'HF');
const dynamics = readFileSync(new URL('./web/native_md.py', import.meta.url), 'utf8');

test('single-structure import rejects explicit coordinate-unit metadata', () => {
  for (const key of ['length_unit', 'coordinate_unit', 'units']) {
    assert.throws(() => parseXYZ('2\n' + key + '=bohr\n' + atoms, 'HF'), /plain XYZ/);
  }
});

test('the browser, the local service and the scripts share one friction', () => {
  const browser = readFileSync(new URL('./web/browser-simulation.mjs', import.meta.url), 'utf8');
  const [, step, large, small] = browser.match(/timestep > (\S+) \? (\S+) : ([\d.]+)/);
  assert.ok(dynamics.includes(`return ${large} if timestep > ${step} else ${small}`));
  assert.match(makePython(molecule, 'so3lr-tauri-m', 'md', {}, dynamics), /friction_per_fs=friction\(timestep_fs\)/);
});

test('the page, the scripts and the local service take steps up to 1.5 fs', () => {
  const script = timestep => makePython(molecule, 'so3lr-tauri-m', 'md', {timestep}, dynamics);
  assert.match(script(1.5), /timestep_fs, steps, seed = 300, 1\.5,/);
  assert.throws(() => script(1.6), /0\.05 to 1\.5 for time step/);
  const read = name => readFileSync(new URL(name, import.meta.url), 'utf8');
  assert.match(read('./web/index.html'), /id="md-dt"[^>]* max="1\.5"/);
  assert.match(read('./serve.py'), /0\.05 <= timestep <= 1\.5:/);
});

test('MD scripts identify saved frames and include CUDA for automatic or GPU selection', () => {
  for (const device of ['auto', 'gpu', 'cpu']) {
    const script = makePython(molecule, 'so3lr-tauri-m', 'md', {device}, dynamics);
    assert.match(script, /frame\.info\.update\(task="md"/);
    assert.equal(script.includes('jax[cuda12]'), device !== 'cpu');
  }
});

test('Python optimization exports accept the larger step budget and tighter default force limit', () => {
  const settings = {steps: 2000};
  const model = 'so3lr-tauri-s';
  const script = makePython(molecule, model, 'relax', settings);
  assert.match(script, /optimizer = LBFGS\(atoms,/);
  assert.match(script, /optimizer\.run\(fmax=0\.01, steps=2000\)/);
  const periodic = {...molecule, cell:[[10,0,0],[0,10,0],[0,0,10]], pbc:[true,true,true]};
  const source = readFileSync(new URL('./web/periodic_job.py', import.meta.url), 'utf8');
  assert.match(makePython(periodic, model, 'relax', settings, source), /steps=2000, fmax=0\.01/);
});

test('the GPU kernels’ unrolled loops take the turns of the loops they stand for', () => {
  const turns = (loop, t, subgroups) => {
    const code = forDevice(`const M = 25u; @workgroup_size(32) fn main(x) { ${loop} { hit(k); } }`, subgroups), out = [];
    Function('hit', 't', 'M', code.slice(code.indexOf('{') + 1, code.lastIndexOf('}')).replace(/\b(\d+)u\b/g, '$1').replaceAll('var ', 'let '))((k) => out.push(k), t, 25);
    return out;
  };
  for (const loop of ['for (var k = 0u; k < M; k++)', 'for (var k = t; k < 3u * M; k += 32u)', 'for (var k = 5u + t; k < 300u; k += 32u)', 'for (var k = t % 4u; k < M; k += 4u)'])
    for (let t = 0; t < 32; t++) assert.deepEqual(turns(loop, t, false), turns(loop, t, true), loop);
});
