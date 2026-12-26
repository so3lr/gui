import assert from 'node:assert/strict';
import {test} from 'node:test';
import {readFileSync} from 'node:fs';
import {defaultMultiplicity, makePython, parseTrajectoryXYZ, parseXYZ, validate, validateMultiplicity} from './web/chemistry.mjs';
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

test('spin multiplicity inference and parity validation', () => {
  assert.equal(defaultMultiplicity(['O', 'H', 'H'], 0), 1);
  assert.equal(defaultMultiplicity(['C', 'H', 'H', 'H'], 0), 2);
  assert.equal(validateMultiplicity(['C', 'H', 'H', 'H'], 0, 2), 2);
  assert.equal(validateMultiplicity(['O', 'O'], 0, 3), 3);
  assert.throws(() => validateMultiplicity(['O', 'H', 'H'], 0, 2), /incompatible with 10 electrons/);
  assert.throws(() => validateMultiplicity(['O', 'H', 'H'], 0, 2, true), /require spin multiplicity 1/);
  assert.throws(() => validate({ elements: ['H', 'H'], coordinates: [[0, 0, 0], [0, 0, 0]], charge: 0 }), /overlap/);
});

test('makePython supports single-point energy and periodic PME MD without duplicate step 0', () => {
  const sp = makePython(molecule, 'so3lr-tauri-s', 'energy', {});
  assert.match(sp, /so3lr_energy\.extxyz/);
  const periodic = {...molecule, cell:[[10,0,0],[0,10,0],[0,0,10]], pbc:[true,true,true]};
  const nvt = makePython(periodic, 'so3lr-tauri-s', 'md', {steps: 5, timestep: 1.5, ensemble: 'nvt'});
  assert.match(nvt, /kspace_electrostatics="pme"/);
  assert.match(nvt, /neighbor_backend="exact"/);
  assert.match(nvt, /friction=0\.01 \/ units\.fs/);
  assert.match(nvt, /dyn\.attach\(save_md_frame, interval=stride\)\n\s+dyn\.run\(steps\)/);
  assert.match(nvt, /if dyn\.nsteps % stride != 0:\n\s+save_md_frame\(\)/);
  const npt = makePython(periodic, 'so3lr-tauri-s', 'md', {steps: 10, ensemble: 'npt', pressure: 2.5});
  assert.match(npt, /NPTBerendsen/);
  assert.match(npt, /pressure_au=2\.5 \* units\.bar/);
  assert.throws(() => makePython(periodic, 'so3lr-tauri-s', 'md', {multiplicity: 2}), /spin multiplicity 1/);
});

test('parseTrajectoryXYZ handles extxyz metadata and rejects singular lattices, bad units, and truncation', () => {
  const reordered = [
    '2',
    'Properties=pos:R:3:species:S:1 pbc="T T T" Lattice="10 0 0 0 10 0 0 0 10" charge=0 task=md time_fs=0 step=0 energy=-5.0',
    '0 0 0 H', '0 0 0.92 F',
    '2',
    'Properties=pos:R:3:species:S:1 pbc="T T T" Lattice="10 0 0 0 10 0 0 0 10" charge=0 task=md time_fs=1 step=1 energy=-5.1',
    '0 0 0.01 H', '0 0 0.93 F',
  ].join('\n');
  const parsed = parseTrajectoryXYZ(reordered, {name: 'hf-periodic'});
  assert.equal(parsed.result.frames.length, 2);
  assert.deepEqual(parsed.structure.elements, ['H', 'F']);
  assert.equal(parsed.result.cells.length, 2);
  assert.deepEqual(parsed.result.energies, [-5.0, -5.1]);

  // Singular lattice
  assert.throws(() => parseTrajectoryXYZ(
    '2\nLattice="4 0 0 0 0 0 0 0 4" pbc="T T T"\nH 0 0 0\nF 0 0 0.92\n',
  ), /independent lattice vectors/);
  // Non-angstrom units
  assert.throws(() => parseTrajectoryXYZ(
    '2\nlength_unit=bohr\nH 0 0 0\nF 0 0 0.92\n',
  ), /ångströms/);
  // Truncated last atom line (off-by-one check)
  assert.throws(() => parseTrajectoryXYZ('2\ncomment\nH 0 0 0'), /incomplete/);
  // Non-monotonic times
  assert.throws(() => parseTrajectoryXYZ(
    '2\ntime_fs=5\nH 0 0 0\nF 0 0 0.92\n2\ntime_fs=5\nH 0 0 0\nF 0 0 0.92\n',
  ), /strictly increasing/);
  // Non-positive spacingFs
  assert.throws(() => parseTrajectoryXYZ('2\nplain\nH 0 0 0\nF 0 0 0.92\n', {spacingFs: 0}), /positive/);
  // Malformed charge
  assert.throws(() => parseTrajectoryXYZ('2\ncharge=abc\nH 0 0 0\nF 0 0 0.92\n'), /invalid charge/);
});
