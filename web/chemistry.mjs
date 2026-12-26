import {defaultMultiplicity, symbols, validateMultiplicity} from './atomic-data.mjs';
import {lattice} from './cell.mjs';

export {defaultMultiplicity, validateMultiplicity};

const supported = new Set(symbols.slice(1));

// Browser calculations take 2-256 atoms on every engine, and up to atomLimits.gpu on the device's
// GPU (WebGPU); imports may hold that many.
export const atomLimits = { browser: 256, gpu: 10000 };

export function validate({ elements, coordinates, charge }, maxAtoms = atomLimits.browser) {
  if (!Array.isArray(elements) || elements.length < 2 || elements.length > maxAtoms) {
    throw new Error(`An isolated structure must contain 2 to ${maxAtoms.toLocaleString('en-US')} atoms.`);
  }
  if (!Array.isArray(coordinates) || coordinates.length !== elements.length) {
    throw new Error('Supply one coordinate triplet for every atom.');
  }
  if (!Number.isInteger(charge) || Math.abs(charge) > 10) {
    throw new Error('Choose an integer charge from −10 to +10.');
  }
  const composition = new Map();
  const n = elements.length;
  for (let i = 0; i < n; i++) {
    const atom = elements[i];
    if (!supported.has(atom)) throw new Error(`Atom ${i + 1} must use an element symbol from H through At.`);
    const point = coordinates[i];
    if (!Array.isArray(point) || point.length !== 3 || !point.every(Number.isFinite)) {
      throw new Error(`Atom ${i + 1} needs three finite coordinates in ångströms.`);
    }
    composition.set(atom, (composition.get(atom) ?? 0) + 1);
  }
  // X-sorted sweep-and-prune overlap check: O(N log N) instead of O(N^2) (exact 1e-4 Å threshold).
  const order = new Int32Array(n);
  for (let i = 0; i < n; i++) order[i] = i;
  order.sort((a, b) => coordinates[a][0] - coordinates[b][0]);
  for (let a = 0; a < n; a++) {
    const ia = order[a], pa = coordinates[ia], ax = pa[0], ay = pa[1], az = pa[2];
    for (let b = a + 1; b < n; b++) {
      const ib = order[b], pb = coordinates[ib];
      const dx = pb[0] - ax;
      if (dx >= 1e-4) break;
      const dy = pb[1] - ay, dz = pb[2] - az;
      if (dx * dx + dy * dy + dz * dz < 1e-8) {
        const lo = Math.min(ia, ib), hi = Math.max(ia, ib);
        throw new Error(`Atoms ${lo + 1} and ${hi + 1} overlap. Check their coordinates.`);
      }
    }
  }
  const alphabetic = [...composition.keys()].sort();
  const hill = composition.has('C')
    ? ['C', ...alphabetic.filter(x => x === 'H'), ...alphabetic.filter(x => x !== 'H' && x !== 'C')]
    : alphabetic;
  return hill.map(element => element + (composition.get(element) > 1 ? composition.get(element) : '')).join('');
}

// Accept the single-frame XYZ format: atom count, one comment, then element/x/y/z.
// Structured extxyz headers must be converted explicitly to keep their units, cell
// information or per-atom data from silently acquiring a different meaning.
export function parseXYZ(text, name = 'Imported molecule') {
  if (typeof text !== 'string' || !text.trim()) throw new Error('The XYZ file is empty.');
  if (text.length > 2000000) throw new Error('The XYZ file exceeds 2 MB.');
  const rows = text.replace(/^(?:[ \t]*(?:\r\n|[\r\n]))+/, '').trimEnd().split(/\r\n|[\r\n]/);
  const size = rows[0].trim();
  if (!/^\d+$/.test(size)) throw new Error('Start the XYZ file with its atom count.');
  const count = Number(size);
  if (count < 2 || count > atomLimits.gpu) {
    throw new Error(`Import a structure containing 2 to ${atomLimits.gpu.toLocaleString('en-US')} atoms.`);
  }
  if (rows.length > count + 2) throw new Error('Import one frame. There are extra rows after the last atom.');
  if (rows.length < count + 2) throw new Error(`Include a comment line and all ${count} atom rows.`);
  const comment = rows[1];
  if (/\b(?:Lattice|Properties|pbc|(?:length_|coordinate_)?units?|coordinates?)\s*=/i.test(comment)) {
    throw new Error('This header contains extended XYZ metadata. Export a single isolated structure as plain XYZ in ångströms.');
  }
  const assignedCharges = [...comment.matchAll(/(?:^|\s)(?:charge|total_charge)\s*=\s*("[^"]*"|'[^']*'|\S+|$)/gi)];
  if (assignedCharges.length > 1) throw new Error('The XYZ comment gives more than one total charge.');
  let charge = 0;
  if (assignedCharges.length) {
    const value = assignedCharges[0][1].replace(/^(?:"([^"]*)"|'([^']*)')$/, (_, double, single) => double ?? single);
    if (!/^[+-]?\d+(?:\.0+)?$/.test(value)) throw new Error('Use an integer for charge in the XYZ comment.');
    charge = Number(value);
  }
  const elements = [];
  const coordinates = [];
  const real = /^[+-]?(?:\d+\.?\d*|\.\d+)(?:e[+-]?\d+)?$/i;
  for (let line = 2; line < rows.length; line++) {
    const [element, ...fields] = rows[line].trim().split(/\s+/);
    if (fields.length !== 3 || !fields.every(field => real.test(field))) {
      throw new Error(`Line ${line + 1} must contain an element symbol and three numeric coordinates.`);
    }
    elements.push(element);
    coordinates.push(fields.map(Number));
  }
  const formula = validate({elements, coordinates, charge}, atomLimits.gpu);
  const multiplicity = defaultMultiplicity(elements, charge);
  return {
    id: 'imported', name, formula, charge, multiplicity, elements, coordinates,
    source: 'Imported from a single-frame XYZ structure with coordinates in ångströms.',
  };
}

function parseExtxyzComment(comment) {
  const out = {};
  const re = /([A-Za-z_][\w-]*)\s*=\s*(?:"([^"]*)"|'([^']*)'|(\S+))/g;
  let m;
  while ((m = re.exec(comment))) {
    out[m[1]] = m[2] ?? m[3] ?? m[4] ?? '';
  }
  return out;
}

function parsePropertiesOffsets(propStr) {
  if (!propStr) return { speciesCol: 0, posCol: 1 };
  const parts = propStr.split(':');
  if (parts.length % 3 !== 0) throw new Error('Invalid Properties header in extended XYZ.');
  let col = 0, speciesCol = -1, posCol = -1;
  for (let i = 0; i + 2 < parts.length; i += 3) {
    const name = parts[i].toLowerCase(), count = Number(parts[i + 2]);
    if (!Number.isInteger(count) || count < 1) throw new Error('Invalid column count in Properties header.');
    if (name === 'species' && count === 1) speciesCol = col;
    else if (name === 'pos' && count === 3) posCol = col;
    col += count;
  }
  if (speciesCol < 0 || posCol < 0) throw new Error('Extended XYZ Properties must include species:S:1 and pos:R:3.');
  return { speciesCol, posCol };
}

// Client-side multi-frame XYZ / extended XYZ trajectory parser matching trajectory_io.py limits
// (up to 5,000 frames, 500,000 atom positions, 2–10,000 atoms per frame).
export function parseTrajectoryXYZ(text, { name = 'Imported trajectory', spacingFs = undefined } = {}) {
  if (typeof text !== 'string' || !text.trim()) throw new Error('The trajectory file is empty.');
  if (spacingFs !== undefined && (!Number.isFinite(spacingFs) || spacingFs <= 0)) {
    throw new Error('The time between saved frames must be positive.');
  }
  const lines = text.replace(/\r\n?/g, '\n').split('\n');
  let cursor = 0;
  const frames = [], cells = [], energies = [], timesFs = [], frameSteps = [], temps = [], kes = [], pressures = [];
  let elements = null, charge = 0, multiplicity = null, isPeriodic = null, meta0 = {};
  const real = /^[+-]?(?:\d+\.?\d*|\.\d+)(?:e[+-]?\d+)?$/i;
  const validLengthUnits = new Set(['angstrom', 'angstroms', 'å', 'ångström', 'ångströms']);
  const optNum = (kv, k) => (kv[k] !== undefined && kv[k] !== '' && Number.isFinite(Number(kv[k])) ? Number(kv[k]) : null);

  while (cursor < lines.length) {
    while (cursor < lines.length && !lines[cursor].trim()) cursor++;
    if (cursor >= lines.length) break;
    const countStr = lines[cursor++].trim();
    if (!/^\d+$/.test(countStr)) throw new Error(`Expected an integer atom count on line ${cursor}.`);
    const count = Number(countStr);
    if (count < 2 || count > atomLimits.gpu) {
      throw new Error(`Use 2 to ${atomLimits.gpu.toLocaleString('en-US')} atoms per frame.`);
    }
    if (elements && count !== elements.length) {
      throw new Error(`Frame ${frames.length + 1} has ${count} atoms; expected ${elements.length}.`);
    }
    if (frames.length >= 5000) throw new Error('Trajectories support at most 5,000 frames.');
    if ((frames.length + 1) * count > 500000) throw new Error('Trajectories support at most 500,000 total atom positions.');
    if (cursor + 1 + count > lines.length) throw new Error(`Frame ${frames.length + 1} is incomplete.`);

    const comment = lines[cursor++] ?? '';
    const kv = parseExtxyzComment(comment);
    if (!frames.length) meta0 = kv;
    const lengthUnit = (kv.length_unit ?? kv.coordinate_unit ?? kv.units ?? 'angstrom').toLowerCase();
    if (!validLengthUnits.has(lengthUnit)) {
      throw new Error('Trajectory coordinates must use ångströms.');
    }
    if (kv.energy !== undefined && kv.energy_unit !== undefined && kv.energy_unit.toLowerCase() !== 'ev') {
      throw new Error('Trajectory potential energies must use eV.');
    }
    if (kv.force_unit !== undefined && !['ev/angstrom', 'ev/å'].includes(kv.force_unit.toLowerCase())) {
      throw new Error('Trajectory forces must use eV/Å.');
    }
    const { speciesCol, posCol } = parsePropertiesOffsets(kv.Properties);

    let frameCell = null;
    if (kv.Lattice) {
      const nums = kv.Lattice.trim().split(/\s+/).map(Number);
      if (nums.length !== 9 || !nums.every(Number.isFinite)) {
        throw new Error(`Frame ${frames.length + 1} has an invalid Lattice header.`);
      }
      frameCell = [nums.slice(0, 3), nums.slice(3, 6), nums.slice(6, 9)];
      try { lattice(frameCell); } catch {
        throw new Error(`Frame ${frames.length + 1} requires three independent lattice vectors.`);
      }
    }
    const pbcTokens = kv.pbc ? kv.pbc.trim().split(/\s+/) : null;
    const pbcAllTrue = pbcTokens?.length === 3 && pbcTokens.every(t => /^(?:T|True|1)$/i.test(t));
    const pbcAllFalse = pbcTokens?.length === 3 && pbcTokens.every(t => /^(?:F|False|0)$/i.test(t));
    if (pbcTokens && !pbcAllTrue && !pbcAllFalse) {
      throw new Error(`Frame ${frames.length + 1} has mixed periodic boundaries; use all T or all F.`);
    }
    const periodicFrame = pbcAllTrue || (frameCell !== null && !pbcAllFalse);
    if (periodicFrame && !frameCell) throw new Error(`Frame ${frames.length + 1} is marked periodic but has no Lattice.`);
    if (isPeriodic === null) isPeriodic = periodicFrame;
    else if (periodicFrame !== isPeriodic) throw new Error('Periodic boundary conditions must stay consistent across all frames.');

    const rawQ = kv.charge ?? kv.total_charge;
    let frameQ = 0;
    if (rawQ !== undefined) {
      if (!/^[+-]?\d+(?:\.0+)?$/.test(rawQ) || Math.abs(Number(rawQ)) > 10) {
        throw new Error(`Frame ${frames.length + 1} has an invalid charge (must be an integer from −10 to +10).`);
      }
      frameQ = Number(rawQ);
    }
    const rawM = kv.multiplicity ?? kv.spin;
    let frameM = null;
    if (rawM !== undefined) {
      if (!/^\d+$/.test(rawM) || Number(rawM) < 1 || Number(rawM) > 11) {
        throw new Error(`Frame ${frames.length + 1} has an invalid spin multiplicity (must be 1 to 11).`);
      }
      frameM = Number(rawM);
    }
    if (!frames.length) {
      charge = frameQ;
      multiplicity = frameM;
    } else {
      if (frameQ !== charge) throw new Error('Total charge must stay consistent across all frames.');
      if (frameM !== multiplicity) throw new Error('Spin multiplicity must stay consistent across all frames.');
    }

    const frameEls = [], coords = [];
    for (let i = 0; i < count; i++) {
      const cols = (lines[cursor++] ?? '').trim().split(/\s+/);
      const el = cols[speciesCol];
      const xyz = [cols[posCol], cols[posCol + 1], cols[posCol + 2]];
      if (!supported.has(el) || xyz.some(v => !real.test(v ?? ''))) {
        throw new Error(`Invalid atom record in frame ${frames.length + 1}, atom ${i + 1}.`);
      }
      frameEls.push(el);
      coords.push(xyz.map(Number));
    }
    if (!elements) elements = frameEls;
    else {
      for (let i = 0; i < count; i++) {
        if (frameEls[i] !== elements[i]) throw new Error(`Atom order changed in frame ${frames.length + 1} at atom ${i + 1}.`);
      }
    }
    frames.push(coords);
    if (periodicFrame) cells.push(frameCell);
    const eVal = optNum(kv, 'energy'); if (eVal !== null) energies.push(eVal);
    const tVal = optNum(kv, 'time_fs'); if (tVal !== null) timesFs.push(tVal);
    const sVal = optNum(kv, 'step');
    if (sVal !== null) {
      if (!Number.isInteger(sVal) || sVal < 0) throw new Error('Trajectory step numbers must be nonnegative integers.');
      frameSteps.push(sVal);
    }
    const tempVal = optNum(kv, 'temperature_K');
    if (tempVal !== null) {
      if (tempVal < 0) throw new Error('Kinetic temperatures must be nonnegative.');
      temps.push(tempVal);
    }
    const keVal = optNum(kv, 'kinetic_energy_eV');
    if (keVal !== null) {
      if (keVal < 0) throw new Error('Kinetic energies must be nonnegative.');
      kes.push(keVal);
    }
    const pVal = optNum(kv, 'pressure_bar'); if (pVal !== null) pressures.push(pVal);
  }
  if (!frames.length) throw new Error('No frames found in the trajectory file.');

  const F = frames.length;
  const formula = validate({ elements, coordinates: frames[0], charge }, atomLimits.gpu);
  const resolvedMult = multiplicity !== null
    ? validateMultiplicity(elements, charge, multiplicity, Boolean(isPeriodic))
    : (isPeriodic ? 1 : defaultMultiplicity(elements, charge));
  if (timesFs.length === F) {
    for (let i = 1; i < F; i++) if (!(timesFs[i] > timesFs[i - 1])) throw new Error('Frame times must be strictly increasing.');
  }
  if (frameSteps.length === F) {
    for (let i = 1; i < F; i++) if (!(frameSteps[i] > frameSteps[i - 1])) throw new Error('Frame steps must be strictly increasing.');
  }
  const finalTimes = timesFs.length === F
    ? timesFs
    : (Number.isFinite(spacingFs) && spacingFs > 0 ? Array.from({ length: F }, (_, i) => i * spacingFs) : undefined);
  const finalSteps = frameSteps.length === F ? frameSteps : Array.from({ length: F }, (_, i) => i);
  const task = ['energy', 'relax', 'md'].includes(meta0.task) ? meta0.task : (finalTimes ? 'md' : 'trajectory');
  const targetT = optNum(meta0, 'target_temperature_K');
  const targetP = optNum(meta0, 'target_pressure_bar');
  const dt = optNum(meta0, 'timestep_fs');

  const structure = {
    id: 'imported-traj',
    name: name || 'Imported trajectory',
    formula,
    charge,
    multiplicity: resolvedMult,
    elements,
    coordinates: frames[0],
    ...(cells.length ? { cell: cells[0], pbc: [true, true, true] } : {}),
    source: `Imported ${F}-frame ${cells.length ? 'periodic ' : ''}trajectory in your browser.`,
  };
  const result = {
    frames,
    frame_steps: finalSteps,
    coordinates: frames.at(-1),
    task,
    ...(meta0.model ? { model: meta0.model } : {}),
    ...(energies.length === F ? { energies, energy: energies.at(-1) } : {}),
    ...(finalTimes ? { times_fs: finalTimes } : {}),
    ...(temps.length === F ? { temperatures: temps } : {}),
    ...(kes.length === F ? { kinetic_energies: kes } : {}),
    ...(pressures.length === F ? { pressures_bar: pressures } : {}),
    ...(cells.length === F ? { cells, cell: cells.at(-1), pbc: [true, true, true] } : {}),
    ...(task === 'md' || finalTimes ? {
      md: {
        ...(meta0.ensemble ? { ensemble: meta0.ensemble } : {}),
        ...(meta0.integrator ? { integrator: meta0.integrator } : {}),
        ...(targetT !== null ? { temperature: targetT } : {}),
        ...(targetP !== null ? { pressure_bar: targetP } : {}),
        ...(dt !== null ? { timestep: dt } : {}),
      },
    } : {}),
  };
  return { structure, result };
}

function parameter(raw, fallback, low, high, name, integer = false) {
  const value = Number(raw ?? fallback);
  if (!Number.isFinite(value) || (integer && !Number.isInteger(value)) || value < low || value > high) {
    throw new Error(`Use ${integer ? 'a whole number' : 'a number'} from ${low} to ${high} for ${name}.`);
  }
  return value;
}

export function makePython(structure, model, task, params = {}, nativeSource = '') {
  validate(structure, atomLimits.gpu);
  if (!['so3lr-tauri-s', 'so3lr-tauri-m', 'so3lr-tauri-l'].includes(model)) throw new Error('Choose a supported SO3LR-Tauri model.');
  if (!['energy', 'relax', 'md'].includes(task)) throw new Error('Choose a supported calculation type.');
  const device = params.device ?? 'auto';
  if (!['auto', 'cpu', 'gpu'].includes(device)) throw new Error('Choose Auto, CPU, or GPU.');
  const precision = params.precision ?? 'mixed';
  if (!['mixed', 'float32'].includes(precision)) throw new Error('Choose mixed or float32 precision.');
  const periodic = Boolean(structure.pbc?.some(Boolean) || structure.cell);
  const multiplicity = validateMultiplicity(
    structure.elements,
    structure.charge,
    parameter(params.multiplicity ?? structure.multiplicity, 1, 1, 11, 'spin multiplicity', true),
    periodic,
  );
  let imports = '';
  let mdSettings = '';
  let calculation = '';
  if (task === 'relax' && !periodic) {
    const fmax = parameter(params.fmax, 0.01, 0.001, 1, 'force tolerance (eV/Å)');
    const steps = parameter(params.steps, 100, 1, 2000, 'optimization steps', true);
    imports = 'from ase.optimize import LBFGS';
    calculation = `optimizer = LBFGS(atoms, memory=20, maxstep=0.15, logfile=None)
opt_frames = []
def record_opt_step():
    step_e = float(atoms.get_potential_energy())
    step_f = atoms.get_forces(apply_constraint=False)
    step_aux = atoms.calc.results["aux"]
    step_dip = np.asarray(step_aux["dipole_vec"]).reshape(3) / units.Debye if atoms.info["charge"] == 0 else None
    step_frame = atoms.copy()
    step_frame.info.update(task="relax", step=optimizer.nsteps, optimizer="LBFGS")
    attach_observables(step_frame, step_e, step_f, step_aux["partial_charges"], step_dip)
    write("so3lr_relax.extxyz", step_frame, format="extxyz", append=len(opt_frames) > 0)
    opt_frames.append(optimizer.nsteps)
optimizer.attach(record_opt_step, interval=1)
converged = optimizer.run(fmax=${fmax}, steps=${steps})
print(f"Optimization converged: {converged} (steps: {optimizer.nsteps}, saved {len(opt_frames)} frames to so3lr_relax.extxyz)")
`;
  }
  if (task === 'md' && !periodic) {
    const steps = parameter(params.steps, 1000, 1, 1000000, 'MD steps', true);
    const temperature = parameter(params.temperature, 300, 1, 2000, 'temperature (K)');
    const timestep = parameter(params.timestep, 1.0, 0.05, 1.5, 'time step (fs)');
    if (params.seed == null) imports = 'from random import randint';
    const seed = params.seed == null ? 'randint(0, 100)' : parameter(params.seed, 0, 0, 2**32 - 1, 'seed', true);
    if (!nativeSource.includes('def run_dynamics(')) throw new Error('The JAX dynamics source could not be loaded.');
    mdSettings = `temperature_K, timestep_fs, steps, seed = ${temperature}, ${timestep}, ${steps}, ${seed}`;
    calculation = `samples = run_dynamics(atoms.numbers, atoms.positions, model=model, charge=atoms.info["charge"],
                       multiplicity=atoms.info["multiplicity"], precision=precision, temperature=temperature_K,
                       timestep=timestep_fs, steps=steps, seed=seed)
for frame_number, sample in enumerate(samples):
    step = sample["step"]
    frame = atoms.copy()
    frame.positions = sample["positions"]
    frame.info.update(task="md", step=step, time_fs=step * timestep_fs, timestep_fs=timestep_fs,
                      temperature_K=sample["temperature"], target_temperature_K=temperature_K,
                      kinetic_energy_eV=sample["kinetic_energy"], force_backend=sample["force_backend"],
                      seed=seed, ensemble="NVT", thermostat="Langevin", integrator="JAX BAOAB Langevin", md_engine="jax",
                      friction_per_fs=friction(timestep_fs), center_of_mass_fixed=True)
    attach_observables(frame, sample["energy"], sample["forces"], sample["partial_charges"], sample["dipole_debye"])
    write("so3lr_md.extxyz", frame, format="extxyz", append=frame_number > 0)
print(f"Wrote {frame_number + 1} frames to so3lr_md.extxyz")
print(f"Final potential energy (eV): {sample['energy']:.8f}")
print(f"Final maximum force (eV/Å): {np.linalg.norm(sample['forces'], axis=1).max():.8f}")
`;
  }
  const syms = structure.elements.map(s => JSON.stringify(s)).join(', ');
  const coords = structure.coordinates.map(xyz => '        [' + xyz.join(', ') + '],').join('\n');
  if (periodic) {
    if (!Array.isArray(structure.cell) || structure.cell.length !== 3 || structure.cell.some(row => row.length !== 3 || !row.every(Number.isFinite))) {
      throw Error('Supply a three-dimensional periodic cell.');
    }
    if (structure.charge !== 0) throw Error('Periodic calculations require a neutral cell (charge 0).');
    if (task === 'md') {
      const steps = parameter(params.steps, 1000, 1, 1000000, 'MD steps', true);
      const temperature = parameter(params.temperature, 300, 1, 2000, 'temperature (K)');
      const timestep = parameter(params.timestep, 1.0, 0.05, 1.5, 'time step (fs)');
      const isNpt = String(params.ensemble || 'nvt').toLowerCase() === 'npt';
      const pressureBar = isNpt ? parameter(params.pressure, 1.0, -1000, 50000, 'pressure (bar)') : 1.0;
      const stride = Math.max(1, Math.ceil(steps / (steps > 2000 ? 1000 : 100)));
      imports = isNpt
        ? 'from ase.md.nptberendsen import NPTBerendsen\nfrom ase.md.velocitydistribution import MaxwellBoltzmannDistribution, Stationary'
        : 'from ase.md.langevin import Langevin\nfrom ase.md.velocitydistribution import MaxwellBoltzmannDistribution, Stationary';
      mdSettings = `temperature_K, timestep_fs, steps, stride = ${temperature}, ${timestep}, ${steps}, ${stride}`;
      calculation = `atoms.calc = So3lrCalculator(
    model=model, lr_cutoff=12., precision=precision, neighbor_backend="exact",
    kspace_electrostatics="pme", kspace_smearing=4., kspace_spacing=0.5,
    calculate_stress=${isNpt ? 'True' : 'False'},
)
MaxwellBoltzmannDistribution(atoms, temperature_K=temperature_K)
Stationary(atoms)
${isNpt
  ? `dyn = NPTBerendsen(atoms, timestep=timestep_fs * units.fs, temperature_K=temperature_K, pressure_au=${pressureBar} * units.bar, taut=100 * units.fs, taup=1000 * units.fs, compressibility_au=4.5e-5 / units.bar)`
  : `dyn = Langevin(atoms, timestep=timestep_fs * units.fs, temperature_K=temperature_K, friction=${timestep > 1 ? 0.01 : 0.001} / units.fs)`}
saved_count = [0]
def save_md_frame():
    step = dyn.nsteps
    frame = atoms.copy()
    e = float(atoms.get_potential_energy())
    ke = float(atoms.get_kinetic_energy())
    f = atoms.get_forces(apply_constraint=False)
    frame.info.update(task="md", step=step, time_fs=step * timestep_fs, timestep_fs=timestep_fs,
                      temperature_K=float(atoms.get_temperature()), target_temperature_K=temperature_K,
                      kinetic_energy_eV=ke, ensemble="${isNpt ? 'NPT' : 'NVT'}", model=model, precision=precision${isNpt ? `, target_pressure_bar=${pressureBar}` : ''})
    frame.calc = SinglePointCalculator(frame, energy=e, forces=f)
    write("so3lr_periodic_md.extxyz", frame, format="extxyz", append=saved_count[0] > 0)
    saved_count[0] += 1
dyn.attach(save_md_frame, interval=stride)
dyn.run(steps)
if dyn.nsteps % stride != 0:
    save_md_frame()
print(f"Wrote {saved_count[0]} periodic frames to so3lr_periodic_md.extxyz")`;
    } else {
      if (!nativeSource.includes('def run_periodic(')) throw Error('The periodic calculation source could not be loaded.');
      const steps = task === 'relax' ? parameter(params.steps, 100, 1, 2000, 'optimization steps', true) : 1;
      const fmax = task === 'relax' ? parameter(params.fmax, .01, .001, 1, 'force tolerance') : 0.01;
      calculation = `result = run_periodic(atoms.get_chemical_symbols(), atoms.positions, atoms.cell.array, model=model,
                          precision=precision, task="${task}", steps=${steps}, fmax=${fmax})
write_periodic_result("so3lr_periodic.extxyz", atoms.get_chemical_symbols(), result, model, precision)
print(f"Saved {len(result['frames'])} periodic frames to so3lr_periodic.extxyz")`;
    }
  } else if (task !== 'md') {
    const tail = task === 'energy'
      ? `energy = float(atoms.get_potential_energy())
forces = atoms.get_forces(apply_constraint=False)
aux = atoms.calc.results["aux"]
dipole = np.asarray(aux["dipole_vec"]).reshape(3) / units.Debye if atoms.info["charge"] == 0 else None
frame = atoms.copy()
attach_observables(frame, energy, forces, aux["partial_charges"], dipole)
write("so3lr_energy.extxyz", frame, format="extxyz")
print(f"Potential energy (eV): {energy:.8f}")
print(f"Maximum force (eV/Å): {np.linalg.norm(forces, axis=1).max():.8f}")
print("Forces (eV/Å):")
print(forces)
print("Wrote so3lr_energy.extxyz")`
      : `energy = float(atoms.get_potential_energy())
forces = atoms.get_forces(apply_constraint=False)
print(f"Final potential energy (eV): {energy:.8f}")
print(f"Final maximum force (eV/Å): {np.linalg.norm(forces, axis=1).max():.8f}")`;
    calculation = `atoms.calc = So3lrCalculator(model=model, lr_cutoff=100., precision=precision,
                             has_aux=True, observables=["partial_charges", "dipole_vec"])
` + calculation + tail;
  }
  const cudaDependency = device !== 'cpu' ? '\n#   "jax[cuda12]==0.10.1; sys_platform == \'linux\' and platform_machine == \'x86_64\'",' : '';
  const bodyLines = calculation.trimEnd().split('\n');
  const body = bodyLines.map(line => line ? '    ' + line : '').join('\n');
  return `# /// script
# requires-python = ">=3.12,<3.14"
# dependencies = [
#   "so3lr @ git+https://github.com/general-molecular-simulations/so3lr.git@e13d51b094bd7e2e7b8a4758aacdbafea9e82819",
#   "jax==0.10.1",
#   "jaxlib==0.10.1",
#   "ase==3.29.0",${cudaDependency}
# ]
# ///
# Run with uv run <filename.py>.
${task === 'md' && !periodic ? '# run_dynamics integrates with JAX BAOAB on the selected device. The ASE utilities\n# provide structure handling, the reference calculation and extended XYZ output.' : '# SO3LR evaluates this ASE calculation with the JAX force field.'}
import os
import sys
if sys.platform == "darwin":
    os.environ.setdefault("JAX_PLATFORMS", "cpu")

import jax
jax.config.update("jax_enable_x64", True)

import numpy as np
from ase import Atoms, units
from ase.calculators.singlepoint import SinglePointCalculator
from ase.io import write
with jax.default_device(jax.local_devices(backend='cpu')[0]):
    from so3lr import So3lrCalculator
${imports}

precision = "${precision}"
requested_device = "${device}"
atoms = Atoms(
    [${syms}],
    positions=[
${coords}
    ],
    ${periodic?'cell='+JSON.stringify(structure.cell)+', pbc=True,':'pbc=False,'}
)
model = "${model}"
atoms.info["charge"] = ${structure.charge}
atoms.info["multiplicity"] = ${multiplicity}
${mdSettings}

${(task === 'md' && !periodic) || (periodic && task !== 'md') ? nativeSource : ''}
def attach_observables(frame, energy, forces, charges, dipole):
    frame.info.update(model=model, precision=precision, charge_source="so3lr", compute_device=device.device_kind,
                      energy_unit="eV", length_unit="angstrom", force_unit="eV/angstrom")
    q = np.asarray(charges, dtype=float).reshape(len(frame))
    tolerance = max(1e-4, 128 * len(frame) * np.finfo(np.float32).eps)
    if not np.isfinite(q).all() or abs(q.sum() - frame.info["charge"]) > tolerance:
        raise ValueError("Invalid SO3LR partial charges.")
    frame.set_array("partial_charges", q)
    if dipole is not None:
        frame.info["dipole_debye"] = np.asarray(dipole, dtype=float).reshape(3)
    frame.calc = SinglePointCalculator(frame, energy=float(energy), forces=np.asarray(forces))

def water_reference(precision_name):
    water = Atoms("OH2", positions=[[0, 0, 0], [.9572, 0, 0], [-.24, .9266, 0]])
    water.calc = So3lrCalculator(model="so3lr-tauri-s", lr_cutoff=100., precision=precision_name,
                                has_aux=True, observables=["partial_charges", "dipole_vec"])
    return water.get_potential_energy(), water.get_forces(), water.calc.results["aux"]["partial_charges"]

# An explicit mixed-precision CPU job initializes the model at full precision on its own.
# Other paths initialize shared constants here.
if requested_device != "cpu" or precision != "mixed":
    with jax.enable_x64(True), jax.default_device(jax.local_devices(backend="cpu")[0]):
        water_reference("mixed")

def select_device():
    backends = ("gpu", "cpu") if requested_device == "auto" else (
        ("gpu",) if requested_device == "gpu" else ("cpu",))
    for backend in backends:
        try:
            candidates = jax.local_devices(backend=backend)
        except RuntimeError:
            continue
        if candidates:
            return candidates[0]
    raise RuntimeError(f"No {requested_device} device available.")

with jax.enable_x64(precision == "mixed"):
    device = select_device()
    print(f"SO3LR device: {device.device_kind} ({device.platform}), precision: {precision}")

with jax.enable_x64(precision == "mixed"), jax.default_device(device):
${body}
`;
}
