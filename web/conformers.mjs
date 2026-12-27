// 10-Second Boltzmann Conformer Ensemble, Bioactive Pose-Strain Auditor,
// and Tautomer / Isomer Comparator for SO3LR WebGPU / WASM.
import { alignedView } from './alignment.mjs';
import {
  symbols,
  masses,
  covalentRadii,
  isCovalentBond,
  defaultMultiplicity,
  validateMultiplicity,
} from './atomic-data.mjs';
import { buildAdjacency, partitionSubtree, EV_TO_KCAL_MOL } from './pes-scan.mjs';

const E_ANG_TO_DEBYE = 4.803204712570263;
const R_KCAL_MOL_K = 0.00198720425864083;
const R_CAL_MOL_K = 1.98720425864083;
const KB_EV_K = 8.617333262e-5;
const FS_IN_ASE = 0.09822694788464063;
const RAD = Math.PI / 180;
const DEG = 180 / Math.PI;
const finiteOr = (v, fb) => (v !== null && v !== undefined && v !== '' && Number.isFinite(Number(v))) ? Number(v) : fb;
const BACKENDS = {
  webgpu: 'SO3LR WebGPU kernels (GPU)',
  kernels: 'so3lr CPU-engine kernels (WebAssembly)',
};

// ---- Small Math / PRNG Helpers ----
function makeRng(seed = 20261119) {
  let s = seed >>> 0;
  return () => {
    s = (s + 0x6d2b79f5) >>> 0;
    let t = Math.imul(s ^ (s >>> 15), s | 1);
    t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

function dot(a, b) {
  let s = 0;
  for (let i = 0; i < a.length; i++) s += a[i] * b[i];
  return s;
}

function maxNorm(f) {
  let m = 0;
  for (let i = 0; i < f.length; i += 3) {
    const n = Math.hypot(f[i], f[i + 1], f[i + 2]);
    if (n > m) m = n;
  }
  return m;
}

function triples(v) {
  const n = v.length / 3;
  const out = new Array(n);
  for (let i = 0; i < n; i++) out[i] = [v[3 * i], v[3 * i + 1], v[3 * i + 2]];
  return out;
}

function computeDipole(charges, coords, charge) {
  if (!charges || charge !== 0) return null;
  let dx = 0, dy = 0, dz = 0;
  for (let i = 0; i < charges.length; i++) {
    dx += charges[i] * coords[i][0];
    dy += charges[i] * coords[i][1];
    dz += charges[i] * coords[i][2];
  }
  return [dx * E_ANG_TO_DEBYE, dy * E_ANG_TO_DEBYE, dz * E_ANG_TO_DEBYE];
}

function dipoleMagnitude(dip) {
  return dip ? Math.hypot(dip[0], dip[1], dip[2]) : null;
}

function yieldTick() {
  if (typeof MessageChannel === 'function') {
    return new Promise((resolve) => {
      const ch = new MessageChannel();
      ch.port1.onmessage = () => resolve();
      ch.port2.postMessage(0);
    });
  }
  return new Promise((resolve) => setTimeout(resolve, 0));
}

// ---- Exact Heavy-Atom Kabsch Alignment & RMSD (via Horn's quaternion in alignment.mjs) ----
export function kabschAlign(coords, refCoords, elements) {
  const n = coords.length;
  const heavyIdx = [];
  for (let i = 0; i < n; i++) if (elements[i] !== 'H') heavyIdx.push(i);
  const fitIdx = heavyIdx.length >= 2 ? heavyIdx : Array.from({ length: n }, (_, i) => i);
  const m = fitIdx.length;
  const cP = [0, 0, 0], cR = [0, 0, 0];
  for (const i of fitIdx) {
    for (let k = 0; k < 3; k++) {
      cP[k] += coords[i][k];
      cR[k] += refCoords[i][k];
    }
  }
  for (let k = 0; k < 3; k++) { cP[k] /= m; cR[k] /= m; }

  const pCent = coords.map((p) => [p[0] - cP[0], p[1] - cP[1], p[2] - cP[2]]);
  const rCent = refCoords.map((p) => [p[0] - cR[0], p[1] - cR[1], p[2] - cR[2]]);
  // If all atoms are H, pass dummy 'C' elements to alignedView so it includes them
  const fitElements = heavyIdx.length >= 2 ? elements : elements.map(() => 'C');
  const { positions: rotated } = alignedView(pCent, rCent, fitElements);

  const alignedCoords = rotated.map((p) => [p[0] + cR[0], p[1] + cR[1], p[2] + cR[2]]);
  let sumSq = 0;
  for (const i of fitIdx) {
    const dx = alignedCoords[i][0] - refCoords[i][0];
    const dy = alignedCoords[i][1] - refCoords[i][1];
    const dz = alignedCoords[i][2] - refCoords[i][2];
    sumSq += dx * dx + dy * dy + dz * dz;
  }
  return { alignedCoords, rmsd: Math.sqrt(sumSq / m) };
}

export function kabschRmsd(coordsA, coordsB, elements) {
  return kabschAlign(coordsA, coordsB, elements).rmsd;
}

// ---- Intramolecular H-Bond Detector ----
const HBOND_ATOMS = new Set(['N', 'O', 'F']);

export function countIntramolecularHBonds(elements, coords, adj = null) {
  const n = elements.length;
  const graph = adj ?? buildAdjacency(elements, coords);
  // Compute shortest path distance up to 3 hops to exclude 1-2 and 1-3 bonded pairs
  const isCloseTopo = (src, dst) => {
    const visited = new Uint8Array(n);
    visited[src] = 1;
    let frontier = [src];
    for (let depth = 0; depth < 2; depth++) {
      const next = [];
      for (const u of frontier) {
        for (const v of graph[u]) {
          if (v === dst) return true;
          if (!visited[v]) { visited[v] = 1; next.push(v); }
        }
      }
      frontier = next;
    }
    return false;
  };

  const pairs = [];
  for (let d = 0; d < n; d++) {
    if (!HBOND_ATOMS.has(elements[d])) continue;
    const hydrogens = graph[d].filter((h) => elements[h] === 'H');
    if (!hydrogens.length) continue;
    for (let a = 0; a < n; a++) {
      if (a === d || !HBOND_ATOMS.has(elements[a])) continue;
      const dxDA = coords[a][0] - coords[d][0];
      const dyDA = coords[a][1] - coords[d][1];
      const dzDA = coords[a][2] - coords[d][2];
      const distDA = Math.hypot(dxDA, dyDA, dzDA);
      if (distDA > 3.4 || distDA < 2.1) continue;
      if (isCloseTopo(d, a)) continue;
      for (const h of hydrogens) {
        const dxHA = coords[a][0] - coords[h][0];
        const dyHA = coords[a][1] - coords[h][1];
        const dzHA = coords[a][2] - coords[h][2];
        const distHA = Math.hypot(dxHA, dyHA, dzHA);
        if (distHA > 2.5 || distHA < 1.2) continue;
        const ux = coords[d][0] - coords[h][0];
        const uy = coords[d][1] - coords[h][1];
        const uz = coords[d][2] - coords[h][2];
        const uLen = Math.hypot(ux, uy, uz) || 1;
        const cosAng = (ux * dxHA + uy * dyHA + uz * dzHA) / (uLen * distHA);
        const angleDeg = Math.acos(Math.max(-1, Math.min(1, cosAng))) * DEG;
        if (angleDeg >= 120) {
          pairs.push({ d, h, a, distDA, distHA, angleDeg });
        }
      }
    }
  }
  return { count: pairs.length, pairs };
}

// ---- Rotatable Bond Finder & 3D Torsion Sampler ----
export function findRotatableBonds(elements, coords, adj = null) {
  const n = elements.length;
  const graph = adj ?? buildAdjacency(elements, coords);
  const rotors = [];
  const dist = (a, b) => Math.hypot(
    coords[a][0] - coords[b][0],
    coords[a][1] - coords[b][1],
    coords[a][2] - coords[b][2],
  );
  const isCarbonylC = (idx) => {
    if (elements[idx] !== 'C') return false;
    return graph[idx].some((nb) => elements[nb] === 'O' && graph[nb].length === 1 && dist(idx, nb) < 1.29);
  };

  for (let j = 0; j < n; j++) {
    if (elements[j] === 'H') continue;
    for (const k of graph[j]) {
      if (k <= j || elements[k] === 'H') continue;
      // Exclude terminal bonds (degree 1 on either end)
      if (graph[j].length < 2 || graph[k].length < 2) continue;
      // Exclude obvious double / triple bonds by length
      const d = dist(j, k);
      const ej = elements[j], ek = elements[k];
      if ((ej === 'C' && ek === 'C' && d < 1.38)
        || (((ej === 'C' && ek === 'N') || (ej === 'N' && ek === 'C')) && d < 1.33)
        || (ej === 'N' && ek === 'N' && d < 1.30)) continue;
      // Exclude rigid amide C(=O)-N bond unless explicitly requested
      const isAmide = (isCarbonylC(j) && ek === 'N' && d < 1.39) || (isCarbonylC(k) && ej === 'N' && d < 1.39);
      if (isAmide) continue;

      // Check acyclicity
      const partK = partitionSubtree(graph, k, j);
      if (partK.hitsBlocked) continue;
      const partJ = partitionSubtree(graph, j, k);

      // Classify terminal symmetric rotors to skip (-CH3, -NH3+, -CF3) while KEEPING -OH, -SH, -NH2!
      const isSymTerminal = (center, members) => {
        const others = members.filter((a) => a !== center);
        if (!others.length) return true;
        const allH = others.every((a) => elements[a] === 'H');
        if (allH) {
          if (elements[center] === 'C' && others.length === 3) return true; // -CH3
          if (elements[center] === 'N' && others.length === 3) return true; // -NH3+
          return false; // Keep -OH, -SH, -NH2, -CH2-
        }
        const allF = others.length === 3 && others.every((a) => elements[a] === 'F');
        if (allF && elements[center] === 'C') return true; // -CF3
        return false;
      };
      if (isSymTerminal(j, partJ.members) || isSymTerminal(k, partK.members)) continue;

      // Pick the smaller moving subtree
      const moveK = partK.members.length <= partJ.members.length;
      const pivotA = moveK ? j : k;
      const pivotB = moveK ? k : j;
      const moving = (moveK ? partK.members : partJ.members).filter((a) => a !== pivotB);
      const refI = graph[pivotA].find((a) => a !== pivotB && elements[a] !== 'H') ?? graph[pivotA].find((a) => a !== pivotB);
      const refL = graph[pivotB].find((a) => a !== pivotA && elements[a] !== 'H') ?? graph[pivotB].find((a) => a !== pivotA);
      const isPolarH = (elements[pivotB] === 'O' || elements[pivotB] === 'S') && moving.every((a) => elements[a] === 'H');
      rotors.push({
        i: refI,
        j: pivotA,
        k: pivotB,
        l: refL,
        moving,
        isPolarH,
        isSp2: graph[pivotA].length === 3 || graph[pivotB].length === 3,
      });
    }
  }
  return rotors;
}

function rotateSubtreeInPlace(coords, j, k, moving, angleRad) {
  const origin = coords[k];
  const ax = coords[k][0] - coords[j][0];
  const ay = coords[k][1] - coords[j][1];
  const az = coords[k][2] - coords[j][2];
  const len = Math.hypot(ax, ay, az);
  if (len < 1e-8) return;
  const ux = ax / len, uy = ay / len, uz = az / len;
  const c = Math.cos(angleRad), s = Math.sin(angleRad), omc = 1 - c;
  for (let m = 0; m < moving.length; m++) {
    const idx = moving[m];
    const px = coords[idx][0] - origin[0];
    const py = coords[idx][1] - origin[1];
    const pz = coords[idx][2] - origin[2];
    const ud = ux * px + uy * py + uz * pz;
    const cx = uy * pz - uz * py;
    const cy = uz * px - ux * pz;
    const cz = ux * py - uy * px;
    coords[idx][0] = origin[0] + px * c + cx * s + ux * ud * omc;
    coords[idx][1] = origin[1] + py * c + cy * s + uy * ud * omc;
    coords[idx][2] = origin[2] + pz * c + cz * s + uz * ud * omc;
  }
}

function minNonBondedDistance(coords, elements, adjSet) {
  const n = coords.length;
  let minD = Infinity;
  for (let i = 0; i < n; i++) {
    const pi = coords[i], isHi = elements[i] === 'H';
    for (let j = i + 1; j < n; j++) {
      if (adjSet.has(i * n + j)) continue;
      const dx = pi[0] - coords[j][0];
      const dy = pi[1] - coords[j][1];
      const dz = pi[2] - coords[j][2];
      const d = Math.hypot(dx, dy, dz);
      // Scale threshold slightly for H..H vs heavy..heavy
      const thresh = isHi && elements[j] === 'H' ? 0.90 : (isHi || elements[j] === 'H') ? 1.15 : 1.55;
      const ratio = d / thresh;
      if (ratio < minD) minD = ratio;
    }
  }
  return minD;
}

// ---- OpenChemLib Loader (Lazy, Browser + Headless Compatible) ----
let cachedOCL = null;
async function loadOCL(providedOCL = null) {
  if (providedOCL) return providedOCL;
  if (cachedOCL) return cachedOCL;
  const vendor = new URL('./vendor/openchemlib/', import.meta.url);
  const OCL = await import(new URL('openchemlib.js', vendor).href);
  await OCL.Resources.registerFromUrl(new URL('resources.json', vendor).href);
  cachedOCL = OCL;
  return OCL;
}

// Generate diverse conformers from SMILES via vendored OpenChemLib ConformerGenerator
export async function generateSmilesConformers(smiles, { count = 32, seed = 20261119, OCL = null, mmff = true } = {}) {
  const lib = await loadOCL(OCL);
  const clean = String(smiles || '').trim();
  if (!clean || /\s/.test(clean) || clean.includes('*')) {
    throw new Error('Provide a valid single SMILES string without wildcards or spaces.');
  }
  let mol;
  try { mol = lib.Molecule.fromSmiles(clean); } catch {
    throw new Error(`Could not parse SMILES "${clean}".`);
  }
  const canonical = mol.toIsomericSmiles();
  let charge = 0;
  for (let i = 0; i < mol.getAllAtoms(); i++) {
    const z = mol.getAtomicNo(i);
    if (!(z >= 1 && z <= 85)) throw new Error('Only elements H through At are supported.');
    charge += mol.getAtomCharge(i);
  }
  mol.addImplicitHydrogens();
  const nAtoms = mol.getAllAtoms();
  if (nAtoms < 2 || nAtoms > 256) {
    throw new Error(`Conformer search supports 2–256 atoms (got ${nAtoms}).`);
  }

  const cg = new lib.ConformerGenerator(seed);
  cg.initializeConformers(mol, {
    strategy: lib.ConformerGenerator.STRATEGY_ADAPTIVE_RANDOM,
    maxTorsionSets: Math.max(64, count * 4),
    use60degreeSteps: true,
  });

  const elements = [];
  const rawConformers = [];
  const tryCollect = (confMol) => {
    if (!confMol || confMol.getAllAtoms() !== nAtoms) return;
    if (!elements.length) {
      for (let i = 0; i < nAtoms; i++) elements.push(confMol.getAtomLabel(i));
    }
    const backup = Array.from({ length: nAtoms }, (_, i) => [
      confMol.getAtomX(i), confMol.getAtomY(i), confMol.getAtomZ(i),
    ]);
    if (mmff) {
      try {
        new lib.ForceFieldMMFF94(confMol, lib.ForceFieldMMFF94.MMFF94).minimise({ maxIts: 120 });
        for (let i = 0; i < nAtoms; i++) {
          if (!Number.isFinite(confMol.getAtomX(i))) throw new Error('NaN');
        }
      } catch {
        for (let i = 0; i < nAtoms; i++) {
          confMol.setAtomX(i, backup[i][0]);
          confMol.setAtomY(i, backup[i][1]);
          confMol.setAtomZ(i, backup[i][2]);
        }
      }
    }
    const coords = Array.from({ length: nAtoms }, (_, i) => [
      confMol.getAtomX(i), confMol.getAtomY(i), confMol.getAtomZ(i),
    ]);
    // Center at origin
    const cen = [0, 1, 2].map((k) => coords.reduce((s, p) => s + p[k], 0) / nAtoms);
    for (const p of coords) for (let k = 0; k < 3; k++) p[k] -= cen[k];
    rawConformers.push(coords);
  };

  let iter = 0;
  for (const c of cg.molecules()) {
    tryCollect(c.getCompactCopy ? c.getCompactCopy() : c);
    iter++;
    if (rawConformers.length >= count * 2 || iter >= count * 4) break;
  }
  if (!rawConformers.length) {
    const one = new lib.ConformerGenerator(seed).getOneConformerAsMolecule(mol.getCompactCopy());
    if (!one) throw new Error('OpenChemLib could not generate a 3D conformer for this SMILES.');
    tryCollect(one);
  }

  // Deduplicate initial seeds by heavy-atom Kabsch RMSD > 0.15 Å
  const unique = [];
  for (const coords of rawConformers) {
    if (unique.every((u) => kabschRmsd(coords, u, elements) > 0.15)) {
      unique.push(coords);
      if (unique.length >= count) break;
    }
  }
  // If OCL returned fewer than requested (e.g. small torsion count), supplement with 3D torsion sampling
  if (unique.length < count && unique.length > 0) {
    const extra = generateTorsionSeeds(elements, unique[0], {
      count: count - unique.length + 1,
      seed: seed + 7919,
      includeRef: false,
    });
    for (const coords of extra) {
      if (unique.every((u) => kabschRmsd(coords, u, elements) > 0.15)) {
        unique.push(coords);
        if (unique.length >= count) break;
      }
    }
  }

  const formulaMap = new Map();
  for (const el of elements) formulaMap.set(el, (formulaMap.get(el) ?? 0) + 1);
  const alpha = [...formulaMap.keys()].sort();
  const order = formulaMap.has('C') ? ['C', ...alpha.filter((x) => x === 'H'), ...alpha.filter((x) => x !== 'C' && x !== 'H')] : alpha;
  const formula = order.map((el) => el + (formulaMap.get(el) > 1 ? formulaMap.get(el) : '')).join('');

  return {
    structure: {
      id: 'smiles-conf',
      name: canonical.length <= 32 ? canonical : 'SMILES molecule',
      smiles: canonical,
      formula,
      charge,
      multiplicity: defaultMultiplicity(elements, charge),
      elements,
      coordinates: unique[0],
    },
    seeds: unique,
    method: 'OpenChemLib ConformerGenerator + torsion sampling',
  };
}

// Merge optional explicit covalent bonds (e.g. stretched TS bonds from mmCIF _chem_comp_bond) into distance adjacency
function buildMergedAdjacency(elements, coords, extraBonds = null) {
  const adj = buildAdjacency(elements, coords);
  if (extraBonds?.length) {
    const n = elements.length;
    for (const pair of extraBonds) {
      if (!Array.isArray(pair) || pair.length < 2) continue;
      const i = pair[0], j = pair[1];
      if (!Number.isInteger(i) || !Number.isInteger(j) || i < 0 || j < 0 || i >= n || j >= n || i === j) continue;
      if (!adj[i].includes(j)) adj[i].push(j);
      if (!adj[j].includes(i)) adj[j].push(i);
    }
  }
  return adj;
}

// Generate diverse 3D seeds directly from existing 3D coordinates (preserving EXACT atom order!)
export function generateTorsionSeeds(elements, refCoords, { count = 32, seed = 20261119, includeRef = true, bonds = null } = {}) {
  const n = elements.length;
  const adj = buildMergedAdjacency(elements, refCoords, bonds);
  const adjSet = new Set();
  for (let i = 0; i < n; i++) {
    for (const j of adj[i]) {
      adjSet.add(i * n + j);
      // Also ignore 1-3 pairs (share a neighbor) for steric check
      for (const k of adj[j]) {
        if (k !== i) adjSet.add(i * n + k);
      }
    }
  }
  const rotors = findRotatableBonds(elements, refCoords, adj);
  const rng = makeRng(seed);
  const seeds = [];
  if (includeRef) seeds.push(refCoords.map((p) => [...p]));

  const acceptCandidate = (cand) => {
    if (minNonBondedDistance(cand, elements, adjSet) < 0.72) return false;
    for (const prev of seeds) {
      if (kabschRmsd(cand, prev, elements) < 0.12) return false;
    }
    seeds.push(cand);
    return true;
  };

  if (rotors.length > 0) {
    // 1. Single-rotor systematic probes (great for discovering intramolecular H-bonds and flips)
    const singleAngles = [180, 120, -120, 60, -60, 90, -90];
    for (const ang of singleAngles) {
      for (const r of rotors) {
        if (seeds.length >= count) break;
        const cand = refCoords.map((p) => [...p]);
        rotateSubtreeInPlace(cand, r.j, r.k, r.moving, ang * RAD);
        acceptCandidate(cand);
      }
      if (seeds.length >= count) break;
    }

    // 2. Multi-rotor combinatorial / LHS-style sampling
    const torsionPalette = [0, 60, 120, 180, -120, -60, 30, -30, 90, -90, 150, -150];
    const maxAttempts = count * 18;
    for (let attempt = 0; attempt < maxAttempts && seeds.length < count; attempt++) {
      const cand = refCoords.map((p) => [...p]);
      const nFlip = rotors.length <= 2 ? rotors.length : Math.min(rotors.length, 2 + Math.floor(rng() * Math.min(4, rotors.length)));
      for (let m = 0; m < nFlip; m++) {
        const r = rotors[Math.floor(rng() * rotors.length)];
        const baseDeg = torsionPalette[Math.floor(rng() * (r.isPolarH ? 6 : torsionPalette.length))];
        const jitter = (rng() - 0.5) * 24;
        rotateSubtreeInPlace(cand, r.j, r.k, r.moving, (baseDeg + jitter) * RAD);
      }
      acceptCandidate(cand);
    }
  } else {
    // Rigid / cyclic molecule without acyclic rotors: gentle ring-pucker / normal-mode kicks
    for (let attempt = 0; attempt < count * 6 && seeds.length < Math.min(count, 16); attempt++) {
      const cand = refCoords.map((p) => [
        p[0] + (rng() - 0.5) * 0.32,
        p[1] + (rng() - 0.5) * 0.32,
        p[2] + (rng() - 0.5) * 0.32,
      ]);
      acceptCandidate(cand);
    }
  }

  return seeds;
}

// ---- High-T Quenched MD Snapshot Generator (Fallback for Macrocycles / Peptides / Organometallics) ----
async function generateHighTQuenchSeeds(evaluate, elements, refCoords, {
  targetCount = 12,
  temperatureK = 700,
  stepsPerSnapshot = 45,
  seed = 20261119,
  control = null,
} = {}) {
  const n = elements.length;
  const z = elements.map((el) => symbols.indexOf(el));
  const mass = z.map((zi) => masses[zi]);
  const massSum = mass.reduce((a, b) => a + b, 0);
  const dt = 0.75 * FS_IN_ASE;
  const friction = 0.01;
  const decay = Math.exp(-friction * 0.75);
  const noiseScale = Math.sqrt(-Math.expm1(-2 * friction * 0.75));
  const thermal = mass.map((m) => Math.sqrt((KB_EV_K * temperatureK) / m));
  const rng = makeRng(seed + 1337);
  const gaussian = () => Math.sqrt(-2 * Math.log(Math.max(1e-12, rng()))) * Math.cos(2 * Math.PI * rng());

  const x = Float64Array.from(refCoords.flat());
  const v = new Float64Array(3 * n);
  const removeCOM = (vel) => {
    for (let k = 0; k < 3; k++) {
      let mean = 0;
      for (let i = 0; i < n; i++) mean += (vel[3 * i + k] * mass[i]) / massSum;
      for (let i = k; i < 3 * n; i += 3) vel[i] -= mean;
    }
  };
  for (let i = 0; i < 3 * n; i++) v[i] = thermal[Math.floor(i / 3)] * gaussian();
  removeCOM(v);

  const snapshots = [];
  const totalSteps = targetCount * stepsPerSnapshot;
  const gpu = await evaluate.webgpu?.();
  if (gpu?.md) {
    try {
      await gpu.md({
        x, v, mass, thermal, dt, decay, noiseScale, seed: seed >>> 0,
        from: 0, to: totalSteps, barostat: null,
        record: (s) => s > 0 && s % stepsPerSnapshot === 0,
        ...control,
      }, (frame) => {
        snapshots.push(triples(frame.x));
      });
      return snapshots;
    } catch {
      // Fallback to JS BAOAB below
    }
  }

  let state = await evaluate(x);
  const noise = new Float64Array(3 * n);
  for (let step = 1; step <= totalSteps; step++) {
    if (control?.isCancelled?.()) break;
    for (let i = 0; i < 3 * n; i++) v[i] += (0.5 * dt * state.forces[i]) / mass[Math.floor(i / 3)];
    removeCOM(v);
    for (let i = 0; i < 3 * n; i++) noise[i] = thermal[Math.floor(i / 3)] * gaussian();
    removeCOM(noise);
    for (let i = 0; i < 3 * n; i++) {
      x[i] += 0.5 * dt * v[i];
      v[i] = decay * v[i] + noiseScale * noise[i];
      x[i] += 0.5 * dt * v[i];
    }
    state = await evaluate(x);
    for (let i = 0; i < 3 * n; i++) v[i] += (0.5 * dt * state.forces[i]) / mass[Math.floor(i / 3)];
    removeCOM(v);
    if (step % stepsPerSnapshot === 0) snapshots.push(triples(x));
  }
  return snapshots;
}

// ---- Single-Evaluator Reusable L-BFGS Relaxer (WebGPU Fast Path + JS Fallback) ----
async function relaxWithEvaluator(evaluate, gpu, coords, { steps = 25, fmax = 0.05, control = null } = {}) {
  const x = Float64Array.from(coords.flat());
  let state = await evaluate(x);
  if (maxNorm(state.forces) <= fmax || steps <= 0) {
    return {
      coordinates: triples(x),
      energy: state.energy,
      forces: triples(state.forces),
      partial_charges: state.partial_charges ? Array.from(state.partial_charges) : null,
      hirshfeld_ratios: state.hirshfeld_ratios ? Array.from(state.hirshfeld_ratios) : null,
      energy_components: state.energy_components ?? null,
      fmax: maxNorm(state.forces),
      steps: 0,
      converged: maxNorm(state.forces) <= fmax,
      engine: state.engine,
    };
  }

  // Fast WebGPU L-BFGS path: reuses ONE pre-allocated evaluator, zero shader recompile!
  if (gpu?.optimize) {
    let last = null;
    try {
      await gpu.optimize({
        x,
        forces: state.forces,
        steps,
        fmax,
        record: () => false,
        ...control,
      }, (frame) => { last = frame; });
      if (last) {
        return {
          coordinates: triples(last.x),
          energy: last.energy,
          forces: triples(last.forces),
          partial_charges: last.partial_charges ? Array.from(last.partial_charges) : null,
          hirshfeld_ratios: last.hirshfeld_ratios ? Array.from(last.hirshfeld_ratios) : null,
          energy_components: last.energy_components ?? null,
          fmax: maxNorm(last.forces),
          steps: last.step,
          converged: Boolean(last.converged) || maxNorm(last.forces) <= fmax,
          engine: 'webgpu',
        };
      }
    } catch (err) {
      if (err?.cancelled || control?.isCancelled?.()) throw err;
      // Fall back cleanly to JS L-BFGS on the same evaluator
    }
  }

  // JS L-BFGS fallback (exact ASE memory=20, H0=1/70, maxstep=0.15 Å)
  const history = [];
  let prevF = null, disp = null;
  let step = 0;
  let f = state.forces;
  while (step < steps && maxNorm(f) > fmax) {
    if (control?.isCancelled?.()) throw Object.assign(Error('Conformer search cancelled.'), { cancelled: true });
    if (prevF && disp) {
      const dg = new Float64Array(f.length);
      for (let k = 0; k < f.length; k++) dg[k] = prevF[k] - f[k];
      const curv = dot(disp, dg);
      if (curv > 1e-12) {
        history.push({ disp, dg, invCurv: 1 / curv });
        if (history.length > 20) history.shift();
      }
    }
    const dir = Float64Array.from(f);
    const alpha = new Float64Array(history.length);
    for (let h = history.length - 1; h >= 0; h--) {
      const p = history[h];
      alpha[h] = dot(p.disp, dir) * p.invCurv;
      for (let k = 0; k < dir.length; k++) dir[k] -= alpha[h] * p.dg[k];
    }
    for (let k = 0; k < dir.length; k++) dir[k] /= 70;
    for (let h = 0; h < history.length; h++) {
      const p = history[h];
      const beta = dot(p.dg, dir) * p.invCurv;
      for (let k = 0; k < dir.length; k++) dir[k] += (alpha[h] - beta) * p.disp[k];
    }
    const scale = Math.min(1, 0.15 / Math.max(1e-12, maxNorm(dir)));
    disp = new Float64Array(dir.length);
    for (let k = 0; k < dir.length; k++) {
      disp[k] = dir[k] * scale;
      x[k] += disp[k];
    }
    prevF = f;
    state = await evaluate(x);
    f = state.forces;
    step++;
    if (step % 5 === 0) await yieldTick();
  }
  return {
    coordinates: triples(x),
    energy: state.energy,
    forces: triples(state.forces),
    partial_charges: state.partial_charges ? Array.from(state.partial_charges) : null,
    hirshfeld_ratios: state.hirshfeld_ratios ? Array.from(state.hirshfeld_ratios) : null,
    energy_components: state.energy_components ?? null,
    fmax: maxNorm(state.forces),
    steps: step,
    converged: maxNorm(state.forces) <= fmax,
    engine: state.engine,
  };
}

// ---- Kabsch RMSD + ΔE Clustering ----
export function clusterConformers(candidates, elements, {
  rmsdThreshold = 0.25,
  energyThresholdKcal = 0.1,
  energyWindowKcal = Infinity,
  refCoords = null,
} = {}) {
  const valid = candidates.filter((c) => Number.isFinite(c?.energy) && c?.coordinates?.length === elements.length);
  if (!valid.length) return [];
  valid.sort((a, b) => a.energy - b.energy);
  const eMin = valid[0].energy;

  const unique = [];
  for (const cand of valid) {
    const relKcal = (cand.energy - eMin) * EV_TO_KCAL_MOL;
    if (relKcal > energyWindowKcal && !cand.keepForced) continue;
    let merged = false;
    for (const rep of unique) {
      const dEKcal = Math.abs(cand.energy - rep.energy) * EV_TO_KCAL_MOL;
      if (dEKcal <= energyThresholdKcal) {
        const rmsd = kabschRmsd(cand.coordinates, rep.coordinates, elements);
        if (rmsd <= rmsdThreshold) {
          rep.degeneracy = (rep.degeneracy ?? 1) + (cand.degeneracy ?? 1);
          if (cand.isLocalMin) rep.isLocalMin = true;
          merged = true;
          break;
        }
      }
    }
    if (!merged) {
      unique.push({ ...cand, degeneracy: cand.degeneracy ?? 1 });
    }
  }

  const globalCoords = unique[0].coordinates;
  const globalEC = unique[0].energy_components ?? null;
  const adj = buildAdjacency(elements, globalCoords);

  return unique.map((c, idx) => {
    const relKcal = Math.max(0, (c.energy - eMin) * EV_TO_KCAL_MOL);
    const { alignedCoords: alignedToGlobal, rmsd: rmsdGlobal } = idx === 0
      ? { alignedCoords: c.coordinates, rmsd: 0 }
      : kabschAlign(c.coordinates, globalCoords, elements);
    let rmsdRef = null;
    let ghostPose0 = null;
    if (refCoords) {
      const fit = kabschAlign(refCoords, alignedToGlobal, elements);
      rmsdRef = fit.rmsd;
      ghostPose0 = fit.alignedCoords;
    }
    const hb = countIntramolecularHBonds(elements, alignedToGlobal, adj);
    const ec = c.energy_components ?? null;
    const relComponents = ec && globalEC ? {
      short: (ec.short - globalEC.short) * EV_TO_KCAL_MOL,
      zbl: (ec.zbl - globalEC.zbl) * EV_TO_KCAL_MOL,
      elec: (ec.elec - globalEC.elec) * EV_TO_KCAL_MOL,
      disp: (ec.disp - globalEC.disp) * EV_TO_KCAL_MOL,
    } : null;

    return {
      ...c,
      rank: idx + 1,
      coordinates: alignedToGlobal,
      rel_kcal_mol: relKcal,
      rmsd_to_global: rmsdGlobal,
      rmsd_to_ref: rmsdRef,
      ghost_pose0: ghostPose0,
      imhb_count: hb.count,
      dipole_mag: dipoleMagnitude(c.dipole_debye),
      rel_components_kcal: relComponents,
    };
  });
}

// ---- Exact Boltzmann Statistical Mechanics ----
export function computeBoltzmannStats(conformers, temperatureK = 298.15) {
  const T = Math.max(10, Math.min(2000, finiteOr(temperatureK, 298.15)));
  if (!conformers?.length) {
    return {
      temperatureK: T,
      Z: 0,
      weights: [],
      S_conf_cal_mol_K: 0,
      TS_conf_kcal_mol: 0,
      n_eff: 0,
      avg_energy_kcal: 0,
      avg_dipole_debye: null,
      avg_imhb: 0,
      avg_rmsd_to_global: 0,
      component_spread: null,
    };
  }
  const RT = R_KCAL_MOL_K * T;
  const minRel = Math.min(...conformers.map((c) => Number.isFinite(c.rel_kcal_mol) ? c.rel_kcal_mol : 0));
  const rawW = conformers.map((c) => {
    const dE = (Number.isFinite(c.rel_kcal_mol) ? c.rel_kcal_mol : 0) - minRel;
    return Math.exp(-dE / RT);
  });
  const Z = rawW.reduce((s, w) => s + w, 0) || 1;
  const weights = rawW.map((w) => w / Z);

  let entropyTerm = 0;
  let avgE = 0;
  let avgDip = 0, hasDip = false;
  let avgImhb = 0;
  let avgRmsd = 0;

  for (let i = 0; i < conformers.length; i++) {
    const p = weights[i];
    const c = conformers[i];
    if (p > 1e-15) entropyTerm -= p * Math.log(p);
    avgE += p * (c.rel_kcal_mol ?? 0);
    if (Number.isFinite(c.dipole_mag)) { avgDip += p * c.dipole_mag; hasDip = true; }
    avgImhb += p * (c.imhb_count ?? 0);
    avgRmsd += p * (c.rmsd_to_global ?? 0);
  }

  const S_conf_cal_mol_K = Math.max(0, R_CAL_MOL_K * entropyTerm);
  const TS_conf_kcal_mol = (T * S_conf_cal_mol_K) / 1000;
  const n_eff = Math.exp(Math.max(0, entropyTerm));

  // Energy component spread across conformers (kcal/mol relative to Global Min)
  let component_spread = null;
  if (conformers.every((c) => c.rel_components_kcal)) {
    component_spread = {};
    for (const term of ['short', 'zbl', 'elec', 'disp']) {
      let lo = Infinity, hi = -Infinity, bAvg = 0;
      for (let i = 0; i < conformers.length; i++) {
        const val = conformers[i].rel_components_kcal[term];
        if (val < lo) lo = val;
        if (val > hi) hi = val;
        bAvg += weights[i] * val;
      }
      component_spread[term] = { min: lo, max: hi, span: hi - lo, boltzmannAvg: bAvg };
    }
  }

  return {
    temperatureK: T,
    Z,
    weights,
    S_conf_cal_mol_K,
    TS_conf_kcal_mol,
    n_eff,
    avg_energy_kcal: avgE,
    avg_dipole_debye: hasDip ? avgDip : null,
    avg_imhb: avgImhb,
    avg_rmsd_to_global: avgRmsd,
    component_spread,
  };
}

// ---- Medchem Bioactive Pose-Strain Triage Classification ----
export function classifyPoseStrain(deltaEGlobalKcal, deltaELocalKcal = 0, deltaETorsionKcal = null) {
  const g = Number.isFinite(deltaEGlobalKcal) ? deltaEGlobalKcal : 0;
  const l = Number.isFinite(deltaELocalKcal) ? deltaELocalKcal : 0;
  const t = Number.isFinite(deltaETorsionKcal) ? Math.max(0, deltaETorsionKcal) : Math.max(0, g - l);
  let badge;
  if (g < 3.0) {
    badge = {
      tier: 'low',
      label: 'Low strain',
      detail: '< 3 kcal/mol · near global minimum',
      color: '#186a44',
      bg: '#dff5ea',
      border: '#9fd9be',
    };
  } else if (g <= 6.0) {
    badge = {
      tier: 'moderate',
      label: 'Moderate strain',
      detail: '3–6 kcal/mol · typical bound reorganization',
      color: '#9a5400',
      bg: '#fef3dc',
      border: '#e8c47c',
    };
  } else if (l > 6.0 && t <= 6.0) {
    badge = {
      tier: 'high',
      label: 'Bond/angle noise',
      detail: `ΔE_local +${l.toFixed(1)} kcal/mol (raw diffusion noise) · ΔE_torsion +${t.toFixed(1)} kcal/mol`,
      color: '#a82e1c',
      bg: '#fde8e4',
      border: '#e8a89d',
    };
  } else {
    badge = {
      tier: 'high',
      label: 'High strain warning',
      detail: '> 6 kcal/mol · strained bioactive pose or clash',
      color: '#a82e1c',
      bg: '#fde8e4',
      border: '#e8a89d',
    };
  }
  return {
    ...badge,
    deltaE_global_kcal: g,
    deltaE_local_kcal: l,
    deltaE_torsion_kcal: t,
    torsionTier: t < 3.0 ? 'low' : t <= 6.0 ? 'moderate' : 'high',
    localDistortionWarning: l > 3.0,
  };
}

// ---- Two-Stage Pipelined WebGPU L-BFGS Conformer Search & Pose-Strain Auditor ----
export async function runConformerSearch(structure, config = {}, onProgress = null, control = null) {
  const { createForceEvaluator } = await import('./browser-force.mjs');
  const t0 = typeof performance !== 'undefined' ? performance.now() : Date.now();
  const mode = config.mode ?? 'pose-strain'; // 'ensemble' | 'pose-strain'
  const model = config.model ?? 'so3lr-tauri-m';
  const engine = config.engine ?? 'webgpu';
  const nConformers = Math.max(8, Math.min(64, Number(config.nConformers) || 32));
  const stage1Steps = Math.max(8, Math.min(40, Number(config.stage1Steps) || 22));
  const stage2Steps = Math.max(20, Math.min(120, Number(config.stage2Steps) || 75));
  const stage2MaxKeep = Math.max(6, Math.min(24, Number(config.stage2MaxKeep) || 14));
  const temperatureK = finiteOr(config.temperature, 298.15);
  const seed = finiteOr(config.seed, 20261119);

  // Resolve source structure & initial seeds
  let workStructure = structure;
  let seeds = [];
  let seedMethod = '3D torsion sampling';
  const isPoseAudit = mode === 'pose-strain';

  if (config.smiles && !isPoseAudit) {
    onProgress?.({ phase: 'seeds', done: 0, total: nConformers, message: 'Enumerating OpenChemLib conformers…' });
    const gen = await generateSmilesConformers(config.smiles, { count: nConformers, seed, OCL: config.OCL });
    workStructure = gen.structure;
    seeds = gen.seeds;
    seedMethod = gen.method;
  } else {
    onProgress?.({ phase: 'seeds', done: 0, total: nConformers, message: 'Sampling diverse 3D conformers…' });
    seeds = generateTorsionSeeds(workStructure.elements, workStructure.coordinates, {
      count: nConformers,
      seed,
      includeRef: true,
      bonds: workStructure.bonds ?? null,
    });
    seedMethod = '3D torsion sampling';
  }

  const elements = workStructure.elements;
  const charge = config.charge ?? workStructure.charge ?? 0;
  const multiplicity = config.multiplicity ?? workStructure.multiplicity ?? defaultMultiplicity(elements, charge);
  validateMultiplicity(elements, charge, multiplicity, false);
  const z = elements.map((el) => symbols.indexOf(el));

  // Allocate ONE single evaluator across the entire conformer funnel (zero shader recompile!)
  const evaluate = createForceEvaluator(model, z, charge, { engine, multiplicity, task: 'relax' });
  let usedEngine = engine;

  try {
    const refCoords = workStructure.coordinates.map((p) => [...p]);
    let pose0 = null;
    let localMin = null;

    // Warm up evaluator on Pose 0 (also gives exact Pose 0 single-point energy for Pose-Strain Audit!)
    const initEval = await evaluate(Float64Array.from(refCoords.flat()));
    usedEngine = initEval.engine;
    const gpu = usedEngine === 'webgpu' ? await evaluate.webgpu() : null;

    const makeDip = (q, c) => computeDipole(q ? Array.from(q) : null, c, charge);
    const adj0 = buildMergedAdjacency(elements, refCoords, workStructure.bonds ?? null);
    pose0 = {
      coordinates: refCoords,
      energy: initEval.energy,
      forces: triples(initEval.forces),
      partial_charges: initEval.partial_charges ? Array.from(initEval.partial_charges) : null,
      hirshfeld_ratios: initEval.hirshfeld_ratios ? Array.from(initEval.hirshfeld_ratios) : null,
      energy_components: initEval.energy_components ?? null,
      dipole_debye: makeDip(initEval.partial_charges, refCoords),
      fmax: maxNorm(initEval.forces),
      imhb_count: countIntramolecularHBonds(elements, refCoords, adj0).count,
      isPose0: true,
    };

    // High-T 700 K quenched MD fallback when molecule has no acyclic rotors (macrocycles/peptides/organometallics)
    const rotors = findRotatableBonds(elements, refCoords, adj0);
    if (rotors.length === 0 && seeds.length < Math.min(12, nConformers)) {
      onProgress?.({ phase: 'quench', done: 0, total: 10, message: 'Running 700 K quenched MD sampling (cyclic/rigid scaffold)…' });
      const quenched = await generateHighTQuenchSeeds(evaluate, elements, refCoords, {
        targetCount: Math.min(12, nConformers - seeds.length + 2),
        temperatureK: 700,
        stepsPerSnapshot: 40,
        seed,
        control,
      });
      for (const qCoords of quenched) {
        if (seeds.every((s) => kabschRmsd(qCoords, s, elements) > 0.18)) {
          seeds.push(qCoords);
          if (seeds.length >= nConformers) break;
        }
      }
      seedMethod = '700 K quenched MD + coordinate kicks';
    }

    // If Pose-Strain Audit: tightly relax Pose 0 first to find exact Local Min
    const stage1Results = [];
    if (isPoseAudit) {
      onProgress?.({
        phase: 'local',
        done: 0,
        total: seeds.length,
        positions: refCoords,
        message: 'Relaxing Reference Pose 0 → Local Min…',
      });
      const loc = await relaxWithEvaluator(evaluate, gpu, refCoords, {
        steps: stage2Steps,
        fmax: 0.015,
        control,
      });
      loc.dipole_debye = computeDipole(loc.partial_charges, loc.coordinates, charge);
      loc.isLocalMin = true;
      loc.keepForced = true;
      localMin = loc;
      stage1Results.push(loc);
    }

    // ---- Stage 1: Coarse Funnel (22 L-BFGS steps per candidate, dedup, prune > 15 kcal/mol) ----
    const startIdx = isPoseAudit ? 1 : 0;
    const totalS1 = Math.max(1, seeds.length - startIdx);
    for (let i = startIdx; i < seeds.length; i++) {
      if (control?.isCancelled?.()) throw Object.assign(Error('Conformer search cancelled.'), { cancelled: true });
      const res = await relaxWithEvaluator(evaluate, gpu, seeds[i], {
        steps: stage1Steps,
        fmax: 0.08,
        control,
      });
      res.dipole_debye = computeDipole(res.partial_charges, res.coordinates, charge);
      stage1Results.push(res);
      const elapsedS = ((typeof performance !== 'undefined' ? performance.now() : Date.now()) - t0) / 1000;
      onProgress?.({
        phase: 'stage1',
        done: i - startIdx + 1,
        total: totalS1,
        positions: res.coordinates,
        elapsedS,
        message: `Stage 1 coarse filter: ${i - startIdx + 1} / ${totalS1}`,
      });
      await yieldTick();
    }

    // Deduplicate & prune basins > 15 kcal/mol above best
    const survivors = clusterConformers(stage1Results, elements, {
      rmsdThreshold: 0.25,
      energyThresholdKcal: 0.2,
      energyWindowKcal: 15.0,
    }).slice(0, stage2MaxKeep);

    // Ensure Local Min stays in survivors if it was > 15 kcal/mol above global
    if (localMin && !survivors.some((s) => s.isLocalMin)) {
      survivors.push(localMin);
    }

    // ---- Stage 2: Tight Polish (fmax < 0.015 eV/Å) ----
    const stage2Results = [];
    for (let i = 0; i < survivors.length; i++) {
      if (control?.isCancelled?.()) throw Object.assign(Error('Conformer search cancelled.'), { cancelled: true });
      const cand = survivors[i];
      let polished = cand;
      if (!cand.converged || cand.fmax > 0.015) {
        polished = await relaxWithEvaluator(evaluate, gpu, cand.coordinates, {
          steps: stage2Steps,
          fmax: 0.015,
          control,
        });
        polished.dipole_debye = computeDipole(polished.partial_charges, polished.coordinates, charge);
        polished.degeneracy = cand.degeneracy ?? 1;
        if (cand.isLocalMin) polished.isLocalMin = true;
        if (cand.keepForced) polished.keepForced = true;
      }
      stage2Results.push(polished);
      const elapsedS = ((typeof performance !== 'undefined' ? performance.now() : Date.now()) - t0) / 1000;
      onProgress?.({
        phase: 'stage2',
        done: i + 1,
        total: survivors.length,
        positions: polished.coordinates,
        elapsedS,
        message: `Stage 2 tight polish: ${i + 1} / ${survivors.length} unique basins`,
      });
      await yieldTick();
    }

    // Final Kabsch RMSD (0.25 Å) + ΔE (0.1 kcal/mol) clustering
    const uniqueConformers = clusterConformers(stage2Results, elements, {
      rmsdThreshold: 0.25,
      energyThresholdKcal: 0.1,
      refCoords: isPoseAudit ? refCoords : null,
    });

    const stats = computeBoltzmannStats(uniqueConformers, temperatureK);
    const globalMin = uniqueConformers[0];

    // Assemble Pose-Strain summary (exact decomposition: ΔE_total = ΔE_local + ΔE_torsion)
    let poseStrain = null;
    if (isPoseAudit && pose0 && localMin && globalMin) {
      const deltaELocalKcal = (pose0.energy - localMin.energy) * EV_TO_KCAL_MOL;
      const deltaETorsionKcal = Math.max(0, (localMin.energy - globalMin.energy) * EV_TO_KCAL_MOL);
      const deltaEGlobalKcal = (pose0.energy - globalMin.energy) * EV_TO_KCAL_MOL;
      const rmsdLocal = kabschRmsd(pose0.coordinates, localMin.coordinates, elements);
      const rmsdGlobal = kabschRmsd(pose0.coordinates, globalMin.coordinates, elements);
      const rmsdLocalToGlobal = kabschRmsd(localMin.coordinates, globalMin.coordinates, elements);
      const localMinRank = uniqueConformers.findIndex((c) => c.isLocalMin);
      const pose0AlignedToGlobal = kabschAlign(pose0.coordinates, globalMin.coordinates, elements).alignedCoords;
      poseStrain = {
        ...classifyPoseStrain(deltaEGlobalKcal, deltaELocalKcal, deltaETorsionKcal),
        pose0_energy_eV: pose0.energy,
        local_min_energy_eV: localMin.energy,
        global_min_energy_eV: globalMin.energy,
        rmsd_local_A: rmsdLocal,
        rmsd_global_A: rmsdGlobal,
        rmsd_local_to_global_A: rmsdLocalToGlobal,
        local_min_index: localMinRank >= 0 ? localMinRank : 0,
        pose0_aligned_to_global: pose0AlignedToGlobal,
        pose0_fmax: pose0.fmax,
        pose0_dipole_mag: dipoleMagnitude(pose0.dipole_debye),
        pose0_imhb: pose0.imhb_count,
      };
    }

    const elapsed_s = ((typeof performance !== 'undefined' ? performance.now() : Date.now()) - t0) / 1000;

    // Build workbench-compatible frames array: [0..K-1] = ranked conformers; [K] = Reference Pose 0 (if pose-strain)
    const allItems = uniqueConformers.map((c, idx) => ({
      ...c,
      frameIndex: idx,
      weight: stats.weights[idx],
    }));
    const frames = allItems.map((c) => c.coordinates);
    const energies = allItems.map((c) => c.energy);
    const frame_forces = allItems.map((c) => c.forces);
    const partial_charges = allItems.every((c) => c.partial_charges) ? allItems.map((c) => c.partial_charges) : undefined;
    const hirshfeld_ratios = allItems.every((c) => c.hirshfeld_ratios) ? allItems.map((c) => c.hirshfeld_ratios) : undefined;
    const dipoles_debye = allItems.every((c) => c.dipole_debye) ? allItems.map((c) => c.dipole_debye) : undefined;
    const energy_components = allItems.every((c) => c.energy_components)
      ? {
          short: allItems.map((c) => c.energy_components.short),
          zbl: allItems.map((c) => c.energy_components.zbl),
          elec: allItems.map((c) => c.energy_components.elec),
          disp: allItems.map((c) => c.energy_components.disp),
        }
      : undefined;

    let pose0FrameIndex = null;
    if (isPoseAudit && pose0) {
      pose0FrameIndex = frames.length;
      const p0Coords = poseStrain?.pose0_aligned_to_global ?? pose0.coordinates;
      frames.push(p0Coords);
      energies.push(pose0.energy);
      frame_forces.push(pose0.forces);
      if (partial_charges && pose0.partial_charges) partial_charges.push(pose0.partial_charges);
      if (hirshfeld_ratios && pose0.hirshfeld_ratios) hirshfeld_ratios.push(pose0.hirshfeld_ratios);
      if (dipoles_debye && pose0.dipole_debye) dipoles_debye.push(pose0.dipole_debye);
      if (energy_components && pose0.energy_components) {
        energy_components.short.push(pose0.energy_components.short);
        energy_components.zbl.push(pose0.energy_components.zbl);
        energy_components.elec.push(pose0.energy_components.elec);
        energy_components.disp.push(pose0.energy_components.disp);
      }
    }

    return {
      structure: workStructure,
      result: {
        task: 'conformers',
        model,
        precision: 'float32',
        force_backend: BACKENDS[usedEngine] ?? usedEngine,
        frames,
        frame_steps: frames.map((_, i) => i + 1),
        coordinates: frames[0],
        energies,
        energy: energies[0],
        forces: frame_forces[0],
        frame_forces,
        ...(partial_charges ? { partial_charges } : {}),
        ...(hirshfeld_ratios ? { hirshfeld_ratios } : {}),
        ...(dipoles_debye ? { dipoles_debye } : {}),
        ...(energy_components ? { energy_components } : {}),
        timing: { elapsed_s, steps: seeds.length, atoms: elements.length, s_per_atom_step: null },
        conformers: {
          mode,
          seedMethod,
          seedsEvaluated: seeds.length,
          survivorsPolished: survivors.length,
          uniqueCount: allItems.length,
          temperatureK,
          items: allItems,
          stats,
          poseStrain,
          pose0FrameIndex,
          pose0Coords: isPoseAudit ? pose0.coordinates : null,
        },
        analysis: {},
      },
    };
  } finally {
    await evaluate.free().catch(() => {});
  }
}

// ---- Tautomer / Isomer Comparator ----
export async function runTautomerComparison(smilesList, config = {}, onProgress = null, control = null) {
  const { createForceEvaluator } = await import('./browser-force.mjs');
  const t0 = typeof performance !== 'undefined' ? performance.now() : Date.now();
  const cleanList = smilesList.map((s) => String(s || '').trim()).filter(Boolean);
  if (cleanList.length < 2 || cleanList.length > 6) {
    throw new Error('Enter 2 to 6 SMILES strings (one per line) to compare tautomers or isomers.');
  }
  const model = config.model ?? 'so3lr-tauri-m';
  const engine = config.engine ?? 'webgpu';
  const perTautomerConfs = Math.max(3, Math.min(12, Number(config.perTautomerConfs) || 6));
  const temperatureK = finiteOr(config.temperature, 298.15);
  const seed = finiteOr(config.seed, 20261119);

  const built = [];
  for (let i = 0; i < cleanList.length; i++) {
    const gen = await generateSmilesConformers(cleanList[i], {
      count: perTautomerConfs,
      seed: seed + i * 997,
      OCL: config.OCL,
    });
    built.push({ rawSmiles: cleanList[i], ...gen });
  }
  const refFormula = built[0].structure.formula;
  const refCharge = built[0].structure.charge;
  for (let i = 1; i < built.length; i++) {
    if (built[i].structure.formula !== refFormula || built[i].structure.charge !== refCharge) {
      throw new Error(
        `Isomer / tautomer comparison requires identical formula and charge: entry 1 is ${refFormula} (q=${refCharge}), entry ${i + 1} is ${built[i].structure.formula} (q=${built[i].structure.charge}).`,
      );
    }
  }

  const entries = [];
  let usedEngine = engine;
  for (let i = 0; i < built.length; i++) {
    if (control?.isCancelled?.()) throw Object.assign(Error('Comparison cancelled.'), { cancelled: true });
    const { structure, seeds, rawSmiles } = built[i];
    const z = structure.elements.map((el) => symbols.indexOf(el));
    const evaluate = createForceEvaluator(model, z, structure.charge, {
      engine,
      multiplicity: structure.multiplicity,
      task: 'relax',
    });
    try {
      const first = await evaluate(Float64Array.from(seeds[0].flat()));
      usedEngine = first.engine;
      const gpu = usedEngine === 'webgpu' ? await evaluate.webgpu() : null;
      let best = null;
      for (let k = 0; k < seeds.length; k++) {
        if (control?.isCancelled?.()) throw Object.assign(Error('Comparison cancelled.'), { cancelled: true });
        onProgress?.({
          phase: 'tautomer',
          done: i * perTautomerConfs + k + 1,
          total: built.length * perTautomerConfs,
          message: `Optimizing isomer ${i + 1}/${built.length} (conf ${k + 1}/${seeds.length})…`,
        });
        const relaxed = await relaxWithEvaluator(evaluate, gpu, seeds[k], { steps: 60, fmax: 0.015, control });
        if (!best || relaxed.energy < best.energy) best = relaxed;
      }
      const dip = computeDipole(best.partial_charges, best.coordinates, structure.charge);
      const hb = countIntramolecularHBonds(structure.elements, best.coordinates);
      entries.push({
        label: rawSmiles.length <= 28 ? rawSmiles : `Isomer ${i + 1}`,
        smiles: structure.smiles,
        formula: structure.formula,
        charge: structure.charge,
        multiplicity: structure.multiplicity,
        elements: structure.elements,
        coordinates: best.coordinates,
        energy: best.energy,
        forces: best.forces,
        partial_charges: best.partial_charges,
        hirshfeld_ratios: best.hirshfeld_ratios,
        energy_components: best.energy_components,
        dipole_debye: dip,
        dipole_mag: dipoleMagnitude(dip),
        imhb_count: hb.count,
        fmax: best.fmax,
        converged: best.converged,
        structure: { ...structure, coordinates: best.coordinates },
      });
    } finally {
      await evaluate.free().catch(() => {});
    }
  }

  entries.sort((a, b) => a.energy - b.energy);
  const eMin = entries[0].energy;
  const globalEC = entries[0].energy_components ?? null;
  const ranked = entries.map((e, idx) => ({
    ...e,
    rank: idx + 1,
    rel_kcal_mol: Math.max(0, (e.energy - eMin) * EV_TO_KCAL_MOL),
    rel_components_kcal: e.energy_components && globalEC ? {
      short: (e.energy_components.short - globalEC.short) * EV_TO_KCAL_MOL,
      zbl: (e.energy_components.zbl - globalEC.zbl) * EV_TO_KCAL_MOL,
      elec: (e.energy_components.elec - globalEC.elec) * EV_TO_KCAL_MOL,
      disp: (e.energy_components.disp - globalEC.disp) * EV_TO_KCAL_MOL,
    } : null,
  }));
  const stats = computeBoltzmannStats(ranked, temperatureK);
  const items = ranked.map((e, i) => ({ ...e, weight: stats.weights[i] }));
  const elapsed_s = ((typeof performance !== 'undefined' ? performance.now() : Date.now()) - t0) / 1000;

  return {
    structure: items[0].structure,
    result: {
      task: 'conformers',
      model,
      precision: 'float32',
      force_backend: BACKENDS[usedEngine] ?? usedEngine,
      frames: [items[0].coordinates],
      frame_steps: [1],
      coordinates: items[0].coordinates,
      energies: [items[0].energy],
      energy: items[0].energy,
      forces: items[0].forces,
      ...(items[0].partial_charges ? { partial_charges: [items[0].partial_charges] } : {}),
      ...(items[0].hirshfeld_ratios ? { hirshfeld_ratios: [items[0].hirshfeld_ratios] } : {}),
      ...(items[0].dipole_debye ? { dipoles_debye: [items[0].dipole_debye] } : {}),
      ...(items[0].energy_components ? {
        energy_components: {
          short: [items[0].energy_components.short],
          zbl: [items[0].energy_components.zbl],
          elec: [items[0].energy_components.elec],
          disp: [items[0].energy_components.disp],
        },
      } : {}),
      timing: { elapsed_s, steps: built.length * perTautomerConfs, atoms: items[0].elements.length, s_per_atom_step: null },
      conformers: {
        mode: 'tautomer',
        seedMethod: 'OpenChemLib + SO3LR L-BFGS',
        uniqueCount: items.length,
        temperatureK,
        items,
        stats,
        poseStrain: null,
        pose0FrameIndex: null,
      },
      analysis: {},
    },
  };
}

// ---- Multi-Conformer Export Formatters (.extxyz, .sdf, .csv) ----
export function formatConformersExtxyz(structure, confData, temperatureK = null) {
  const items = confData?.items ?? [];
  const stats = temperatureK ? computeBoltzmannStats(items, temperatureK) : confData?.stats;
  const lines = [];
  for (let i = 0; i < items.length; i++) {
    const c = items[i];
    const els = c.elements ?? structure.elements;
    const coords = c.coordinates;
    const q = c.partial_charges;
    const props = 'Properties=species:S:1:pos:R:3' + (q ? ':partial_charges:R:1' : '');
    const meta = [
      props,
      'pbc="F F F"',
      `charge=${c.charge ?? structure.charge ?? 0}`,
      `conformer_rank=${c.rank}`,
      `energy=${c.energy.toFixed(8)}`,
      `rel_kcal_mol=${c.rel_kcal_mol.toFixed(4)}`,
      `boltzmann_weight=${(stats?.weights?.[i] ?? c.weight ?? 0).toFixed(6)}`,
      `temperature_K=${(stats?.temperatureK ?? confData.temperatureK ?? 298.15).toFixed(2)}`,
    ];
    if (Number.isFinite(c.rmsd_to_global)) meta.push(`rmsd_to_global_A=${c.rmsd_to_global.toFixed(4)}`);
    if (Number.isFinite(c.dipole_mag)) meta.push(`dipole_debye=${c.dipole_mag.toFixed(4)}`);
    if (Number.isFinite(c.imhb_count)) meta.push(`imhb_count=${c.imhb_count}`);
    if (c.smiles) meta.push(`smiles=${JSON.stringify(c.smiles)}`);
    lines.push(String(els.length), meta.join(' '));
    for (let a = 0; a < els.length; a++) {
      lines.push([els[a], ...coords[a].map((v) => v.toFixed(6)), ...(q ? [q[a].toFixed(6)] : [])].join(' '));
    }
  }
  return lines.join('\n') + '\n';
}

export function formatConformersSdf(structure, confData, temperatureK = null) {
  const items = confData?.items ?? [];
  const stats = temperatureK ? computeBoltzmannStats(items, temperatureK) : confData?.stats;
  const padL = (s, w) => String(s).padStart(w, ' ');
  const padR = (s, w) => String(s).padEnd(w, ' ');
  const blocks = [];

  for (let i = 0; i < items.length; i++) {
    const c = items[i];
    const els = c.elements ?? structure.elements;
    const coords = c.coordinates;
    const n = els.length;
    const adj = buildAdjacency(els, coords);
    const bonds = [];
    for (let u = 0; u < n; u++) {
      for (const v of adj[u]) if (v > u) bonds.push([u + 1, v + 1, 1]);
    }
    const title = c.label ?? `${structure.name || 'molecule'}_conf_${c.rank}`;
    const out = [
      title.slice(0, 78),
      '  SO3LR-GUI WebGPU Conformer Engine',
      '',
      `${padL(n, 3)}${padL(bonds.length, 3)}  0  0  0  0  0  0  0  0999 V2000`,
    ];
    for (let a = 0; a < n; a++) {
      const [x, y, z] = coords[a];
      out.push(`${padL(x.toFixed(4), 10)}${padL(y.toFixed(4), 10)}${padL(z.toFixed(4), 10)} ${padR(els[a], 3)} 0  0  0  0  0  0  0  0  0  0  0  0`);
    }
    for (const [u, v, ord] of bonds) {
      out.push(`${padL(u, 3)}${padL(v, 3)}${padL(ord, 3)}  0  0  0  0`);
    }
    out.push('M  END');
    const prop = (name, val) => { out.push(`>  <${name}>`, String(val), ''); };
    prop('CONFORMER_RANK', c.rank);
    prop('SO3LR_ENERGY_EV', c.energy.toFixed(8));
    prop('REL_ENERGY_KCAL_MOL', c.rel_kcal_mol.toFixed(4));
    prop('BOLTZMANN_WEIGHT', (stats?.weights?.[i] ?? c.weight ?? 0).toFixed(6));
    prop('TEMPERATURE_K', (stats?.temperatureK ?? confData.temperatureK ?? 298.15).toFixed(2));
    if (Number.isFinite(c.rmsd_to_global)) prop('RMSD_TO_GLOBAL_A', c.rmsd_to_global.toFixed(4));
    if (Number.isFinite(c.rmsd_to_ref)) prop('RMSD_TO_POSE0_A', c.rmsd_to_ref.toFixed(4));
    if (Number.isFinite(c.dipole_mag)) prop('DIPOLE_DEBYE', c.dipole_mag.toFixed(4));
    if (Number.isFinite(c.imhb_count)) prop('IMHB_COUNT', c.imhb_count);
    if (c.smiles) prop('SMILES', c.smiles);
    out.push('$$$$');
    blocks.push(out.join('\n'));
  }
  return blocks.join('\n') + '\n';
}

export function formatConformersCsv(confData, statsOverride = null) {
  const items = confData?.items ?? [];
  const stats = statsOverride ?? confData?.stats;
  const isTautomer = confData?.mode === 'tautomer';
  const header = isTautomer
    ? 'rank,smiles,energy_eV,rel_kcal_mol,boltzmann_pct,dipole_D,imhb,dE_SR_kcal,dE_ZBL_kcal,dE_elec_kcal,dE_disp_kcal'
    : 'rank,tag,energy_eV,rel_kcal_mol,boltzmann_pct,rmsd_global_A,rmsd_pose0_A,dipole_D,imhb,degeneracy,dE_SR_kcal,dE_ZBL_kcal,dE_elec_kcal,dE_disp_kcal';
  const rows = [header];
  for (let i = 0; i < items.length; i++) {
    const c = items[i];
    const pct = ((stats?.weights?.[i] ?? c.weight ?? 0) * 100).toFixed(2);
    const rc = c.rel_components_kcal;
    const compCols = rc
      ? [rc.short.toFixed(3), rc.zbl.toFixed(3), rc.elec.toFixed(3), rc.disp.toFixed(3)]
      : ['', '', '', ''];
    if (isTautomer) {
      rows.push([
        c.rank,
        JSON.stringify(c.smiles || c.label || ''),
        c.energy.toFixed(6),
        c.rel_kcal_mol.toFixed(3),
        pct,
        Number.isFinite(c.dipole_mag) ? c.dipole_mag.toFixed(3) : '',
        c.imhb_count ?? '',
        ...compCols,
      ].join(','));
    } else {
      const tag = c.rank === 1 ? (c.isLocalMin ? 'Global+Local Min' : 'Global Min') : (c.isLocalMin ? 'Local Min' : `#${c.rank}`);
      rows.push([
        c.rank,
        tag,
        c.energy.toFixed(6),
        c.rel_kcal_mol.toFixed(3),
        pct,
        Number.isFinite(c.rmsd_to_global) ? c.rmsd_to_global.toFixed(3) : '',
        Number.isFinite(c.rmsd_to_ref) ? c.rmsd_to_ref.toFixed(3) : '',
        Number.isFinite(c.dipole_mag) ? c.dipole_mag.toFixed(3) : '',
        c.imhb_count ?? '',
        c.degeneracy ?? 1,
        ...compCols,
      ].join(','));
    }
  }
  return rows.join('\n') + '\n';
}
