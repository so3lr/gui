// 5-Second Polarizable MOF Widom Adsorption & 3D Pore-Cloud Lab:
// - Periodic MOF guest auto-stripper (percolation-based framework isolation) + CIF parser
// - 0.5 Å periodic voxel geometric pore analyzer (exact DSU periodic PLD, LCD, φ_acc, cm³/g)
// - Stratified Sobol + uniform SO(3) quaternion Widom insertion with 1 or 2 gases (selectivity!)
// - Live K_H (mol/kg/bar), Q_st^0 (kJ/mol & kcal/mol), 95% bootstrap CIs, 3D glowing ΔF(r) cloud
// - Top-3 distinct binding site relaxation (rigid/flexible host) + Gaussian .cube & CSV exports
import {
  covalentRadii,
  isCovalentBond,
  masses,
  symbols,
  vdwRadii,
} from './atomic-data.mjs';
import { cellGeometry, lattice } from './cell.mjs';

export const EV_TO_KJ_MOL = 96.48533212331001;
export const EV_TO_KCAL_MOL = 23.06054783061903;
const KB_EV_K = 8.617333262e-5;
const R_KJ_MOL_K = 8.314462618e-3;
const R_J_MOL_K = 8.314462618;
const AVOGADRO = 6.02214076e23;
const ANG_TO_BOHR = 1.8897259886;

// Built-in guest probe library (equilibrium geometries centered at center-of-mass, Å)
export const GUEST_PROBES = {
  CO2: {
    id: 'CO2',
    name: 'CO₂',
    label: 'Carbon dioxide (CO₂)',
    kineticDiameter_A: 3.30,
    color: '#0ea5e9',
    elements: ['C', 'O', 'O'],
    coordinates: [[0, 0, 0], [1.163, 0, 0], [-1.163, 0, 0]],
  },
  N2: {
    id: 'N2',
    name: 'N₂',
    label: 'Nitrogen (N₂)',
    kineticDiameter_A: 3.64,
    color: '#6366f1',
    elements: ['N', 'N'],
    coordinates: [[-0.549, 0, 0], [0.549, 0, 0]],
  },
  CH4: {
    id: 'CH4',
    name: 'CH₄',
    label: 'Methane (CH₄)',
    kineticDiameter_A: 3.80,
    color: '#10b981',
    elements: ['C', 'H', 'H', 'H', 'H'],
    coordinates: (() => {
      const a = 1.09 / Math.sqrt(3);
      return [[0, 0, 0], [a, a, a], [a, -a, -a], [-a, a, -a], [-a, -a, a]];
    })(),
  },
  H2O: {
    id: 'H2O',
    name: 'H₂O',
    label: 'Water (H₂O)',
    kineticDiameter_A: 2.65,
    color: '#3b82f6',
    elements: ['O', 'H', 'H'],
    coordinates: (() => {
      const r = 0.958, h = (52.25 * Math.PI) / 180;
      const hx = r * Math.sin(h), hz = r * Math.cos(h);
      // Shift to COM
      const zCom = (2 * 1.008 * hz) / (15.999 + 2 * 1.008);
      return [[0, 0, -zCom], [hx, 0, hz - zCom], [-hx, 0, hz - zCom]];
    })(),
  },
  H2: {
    id: 'H2',
    name: 'H₂',
    label: 'Hydrogen (H₂)',
    kineticDiameter_A: 2.89,
    color: '#f59e0b',
    elements: ['H', 'H'],
    coordinates: [[-0.3705, 0, 0], [0.3705, 0, 0]],
  },
  NH3: {
    id: 'NH3',
    name: 'NH₃',
    label: 'Ammonia (NH₃)',
    kineticDiameter_A: 2.60,
    color: '#8b5cf6',
    elements: ['N', 'H', 'H', 'H'],
    coordinates: (() => {
      const r = 1.012, theta = (68.0 * Math.PI) / 180; // H-N-H ~ 106.7 deg
      const rad = r * Math.sin(theta), zH = r * Math.cos(theta);
      const zCom = (3 * 1.008 * zH) / (14.007 + 3 * 1.008);
      return [
        [0, 0, -zCom],
        [rad, 0, zH - zCom],
        [-0.5 * rad, (Math.sqrt(3) / 2) * rad, zH - zCom],
        [-0.5 * rad, -(Math.sqrt(3) / 2) * rad, zH - zCom],
      ];
    })(),
  },
  CO: {
    id: 'CO',
    name: 'CO',
    label: 'Carbon monoxide (CO)',
    kineticDiameter_A: 3.76,
    color: '#ef4444',
    elements: ['C', 'O'],
    coordinates: (() => {
      const r = 1.128;
      const xO = (12.011 / (12.011 + 15.999)) * r;
      return [[xO - r, 0, 0], [xO, 0, 0]];
    })(),
  },
};

function hillFormula(elements) {
  const counts = new Map();
  for (const el of elements) counts.set(el, (counts.get(el) ?? 0) + 1);
  const alpha = [...counts.keys()].sort();
  const order = counts.has('C')
    ? ['C', ...alpha.filter((x) => x === 'H'), ...alpha.filter((x) => x !== 'C' && x !== 'H')]
    : alpha;
  return order.map((el) => el + (counts.get(el) > 1 ? counts.get(el) : '')).join('');
}

function cellParametersToMatrix(a, b, c, alphaDeg, betaDeg, gammaDeg) {
  const deg = Math.PI / 180;
  const al = alphaDeg * deg, be = betaDeg * deg, ga = gammaDeg * deg;
  const ca = Math.cos(al), cb = Math.cos(be), cg = Math.cos(ga), sg = Math.sin(ga);
  const ax = a, ay = 0, az = 0;
  const bx = b * cg, by = b * sg, bz = 0;
  const cx = c * cb;
  const cy = (c * (ca - cb * cg)) / sg;
  const cz = Math.sqrt(Math.max(0, c * c - cx * cx - cy * cy));
  return [
    [ax, ay, az],
    [bx, by, bz],
    [cx, cy, cz],
  ];
}

function cleanCifNum(raw) {
  if (raw == null) return NaN;
  const s = String(raw).trim().replace(/\([^)]*\)$/, '');
  return Number(s);
}

function cleanElementSymbol(raw) {
  if (!raw) return null;
  const m = String(raw).trim().match(/^([A-Za-z]{1,2})/);
  if (!m) return null;
  const cand2 = m[1].length === 2 ? m[1][0].toUpperCase() + m[1][1].toLowerCase() : null;
  if (cand2 && symbols.includes(cand2)) return cand2;
  const cand1 = m[1][0].toUpperCase();
  if (symbols.includes(cand1)) return cand1;
  return null;
}

function evalSymOp(expr, x, y, z) {
  const clean = expr.toLowerCase().replace(/\s+/g, '');
  let val = 0;
  const terms = clean.match(/[+-]?[^+-]+/g) || [];
  for (const t of terms) {
    let sign = 1;
    let body = t;
    if (body.startsWith('+')) body = body.slice(1);
    else if (body.startsWith('-')) { sign = -1; body = body.slice(1); }
    if (body === 'x') val += sign * x;
    else if (body === 'y') val += sign * y;
    else if (body === 'z') val += sign * z;
    else if (body.includes('/')) {
      const [num, den] = body.split('/').map(Number);
      if (Number.isFinite(num) && Number.isFinite(den) && den !== 0) val += (sign * num) / den;
    } else {
      const num = Number(body);
      if (Number.isFinite(num)) val += sign * num;
    }
  }
  return val - Math.floor(val);
}

function tokenizeCifLine(line) {
  const tokens = [];
  const re = /'([^']*)'|"([^"]*)"|(\S+)/g;
  let m;
  while ((m = re.exec(line))) tokens.push(m[1] ?? m[2] ?? m[3]);
  return tokens;
}

// Lightweight crystallographic .cif parser supporting triclinic cells & symmetry expansion.
export function parseCIF(text, name = 'Uploaded MOF') {
  if (typeof text !== 'string' || !text.trim()) throw new Error('CIF file is empty.');
  const lines = text.replace(/\r\n?/g, '\n').split('\n');
  const scalars = {};
  const symOps = [];
  const atomRows = [];

  for (let i = 0; i < lines.length; i++) {
    const raw = lines[i].trim();
    if (!raw || raw.startsWith('#')) continue;
    if (raw.startsWith('loop_')) {
      const headers = [];
      let j = i + 1;
      while (j < lines.length) {
        const l = lines[j].trim();
        if (!l || l.startsWith('#')) { j++; continue; }
        if (l.startsWith('_')) { headers.push(l.split(/\s+/)[0].toLowerCase()); j++; }
        else break;
      }
      const isAtomLoop = headers.some((h) => h.startsWith('_atom_site_'));
      const isSymLoop = headers.some((h) => h.includes('equiv_pos_as_xyz') || h.includes('symop_operation_xyz'));
      const rows = [];
      while (j < lines.length) {
        const l = lines[j].trim();
        if (!l || l.startsWith('#')) { j++; continue; }
        if (l.startsWith('loop_') || l.startsWith('_') || l.startsWith('data_')) break;
        const toks = tokenizeCifLine(l);
        if (toks.length >= headers.length) rows.push(toks);
        j++;
      }
      if (isSymLoop) {
        const idx = headers.findIndex((h) => h.includes('equiv_pos_as_xyz') || h.includes('symop_operation_xyz'));
        for (const r of rows) if (r[idx]) symOps.push(r[idx]);
      } else if (isAtomLoop) {
        const col = (cands) => cands.map((c) => headers.indexOf(c)).find((k) => k >= 0) ?? -1;
        const cSym = col(['_atom_site_type_symbol', '_atom_site_label']);
        const cFx = col(['_atom_site_fract_x']);
        const cFy = col(['_atom_site_fract_y']);
        const cFz = col(['_atom_site_fract_z']);
        const cCx = col(['_atom_site_cartn_x']);
        const cCy = col(['_atom_site_cartn_y']);
        const cCz = col(['_atom_site_cartn_z']);
        for (const r of rows) {
          const el = cleanElementSymbol(r[cSym]);
          if (!el) continue;
          if (cFx >= 0 && cFy >= 0 && cFz >= 0) {
            const fx = cleanCifNum(r[cFx]), fy = cleanCifNum(r[cFy]), fz = cleanCifNum(r[cFz]);
            if (Number.isFinite(fx) && Number.isFinite(fy) && Number.isFinite(fz)) {
              atomRows.push({ el, frac: [fx, fy, fz] });
            }
          } else if (cCx >= 0 && cCy >= 0 && cCz >= 0) {
            const cx = cleanCifNum(r[cCx]), cy = cleanCifNum(r[cCy]), cz = cleanCifNum(r[cCz]);
            if (Number.isFinite(cx) && Number.isFinite(cy) && Number.isFinite(cz)) {
              atomRows.push({ el, cart: [cx, cy, cz] });
            }
          }
        }
      }
      i = j - 1;
    } else if (raw.startsWith('_')) {
      const toks = tokenizeCifLine(raw);
      if (toks.length >= 2) scalars[toks[0].toLowerCase()] = toks[1];
    }
  }

  const a = cleanCifNum(scalars['_cell_length_a']);
  const b = cleanCifNum(scalars['_cell_length_b']);
  const c = cleanCifNum(scalars['_cell_length_c']);
  const al = cleanCifNum(scalars['_cell_angle_alpha'] ?? 90);
  const be = cleanCifNum(scalars['_cell_angle_beta'] ?? 90);
  const ga = cleanCifNum(scalars['_cell_angle_gamma'] ?? 90);
  if (!(a > 0 && b > 0 && c > 0 && Number.isFinite(al) && Number.isFinite(be) && Number.isFinite(ga))) {
    throw new Error('CIF is missing valid _cell_length_{a,b,c} or _cell_angle parameters.');
  }
  const cell = cellParametersToMatrix(a, b, c, al, be, ga);
  const lat = lattice(cell);

  if (!atomRows.length) throw new Error('No valid _atom_site coordinates found in CIF.');

  const ops = symOps.length ? symOps : ['x,y,z'];
  const expanded = [];
  const elements = [];
  const coordinates = [];
  const dedup2 = 0.25 * 0.25;

  for (const row of atomRows) {
    const baseFrac = row.frac ?? lat.fractions(row.cart);
    for (const op of ops) {
      const parts = op.split(',');
      if (parts.length !== 3) continue;
      const fx = evalSymOp(parts[0], baseFrac[0], baseFrac[1], baseFrac[2]);
      const fy = evalSymOp(parts[1], baseFrac[0], baseFrac[1], baseFrac[2]);
      const fz = evalSymOp(parts[2], baseFrac[0], baseFrac[1], baseFrac[2]);
      const p = lat.cart([fx, fy, fz]);
      let dup = false;
      for (let k = 0; k < expanded.length; k++) {
        let dfx = fx - expanded[k][0]; dfx -= Math.round(dfx);
        let dfy = fy - expanded[k][1]; dfy -= Math.round(dfy);
        let dfz = fz - expanded[k][2]; dfz -= Math.round(dfz);
        const dp = lat.cart([dfx, dfy, dfz]);
        if (dp[0] * dp[0] + dp[1] * dp[1] + dp[2] * dp[2] < dedup2) { dup = true; break; }
      }
      if (!dup) {
        expanded.push([fx, fy, fz]);
        elements.push(row.el);
        coordinates.push(p);
      }
    }
  }

  if (elements.length < 2) throw new Error('CIF yielded fewer than 2 atoms.');
  return {
    id: 'cif-' + Date.now().toString(36),
    name,
    formula: hillFormula(elements),
    charge: 0,
    multiplicity: 1,
    elements,
    coordinates,
    cell,
    pbc: [true, true, true],
    periodic: true,
    source: `Imported periodic CIF (${elements.length} atoms, ${ops.length} symop${ops.length === 1 ? '' : 's'}).`,
  };
}

// ============================================================================
// 1. Periodic Framework Isolation (Auto-Strips Guest Molecules like CO2 in ZIF-8)
// ============================================================================
export function extractMofFramework(structure) {
  if (!structure?.cell || !structure?.elements?.length) {
    throw new Error('Widom adsorption requires a 3D periodic framework structure.');
  }
  const { elements, coordinates, cell } = structure;
  const n = elements.length;
  const lat = lattice(cell);

  // Build exact periodic covalent adjacency graph with lattice image shifts!
  const geom = cellGeometry(cell, coordinates, elements, (el) => covalentRadii[el] ?? 0.88, true, isCovalentBond);
  const frac = geom.points.map((p) => lat.fractions(p));
  const adj = Array.from({ length: n }, () => []);
  const addEdge = (u, v) => {
    const df = [frac[v][0] - frac[u][0], frac[v][1] - frac[u][1], frac[v][2] - frac[u][2]];
    const sh = [Math.round(df[0]), Math.round(df[1]), Math.round(df[2])];
    // Image shift of v relative to u in unwrapped coordinates is -sh
    adj[u].push({ to: v, sx: -sh[0], sy: -sh[1], sz: -sh[2] });
    adj[v].push({ to: u, sx: sh[0], sy: sh[1], sz: sh[2] });
  };
  for (const [i, j] of geom.links) addEdge(i, j);
  const seenCross = new Set();
  for (const [, , i, j] of geom.outside) {
    if (i == null || j == null || i === j) continue;
    const key = i < j ? `${i}:${j}` : `${j}:${i}`;
    if (seenCross.has(key)) continue;
    seenCross.add(key);
    addEdge(i, j);
  }

  // BFS per component tracking integer lattice shifts to detect periodic percolation!
  const visited = new Uint8Array(n);
  const shiftX = new Int32Array(n);
  const shiftY = new Int32Array(n);
  const shiftZ = new Int32Array(n);
  const components = [];

  for (let start = 0; start < n; start++) {
    if (visited[start]) continue;
    const members = [start];
    visited[start] = 1;
    let percolates = false;
    for (let q = 0; q < members.length; q++) {
      const u = members[q];
      for (const edge of adj[u]) {
        const v = edge.to;
        const nx = shiftX[u] + edge.sx;
        const ny = shiftY[u] + edge.sy;
        const nz = shiftZ[u] + edge.sz;
        if (!visited[v]) {
          visited[v] = 1;
          shiftX[v] = nx; shiftY[v] = ny; shiftZ[v] = nz;
          members.push(v);
        } else if (shiftX[v] !== nx || shiftY[v] !== ny || shiftZ[v] !== nz) {
          percolates = true;
        }
      }
    }
    members.sort((a, b) => a - b);
    components.push({ members, percolates, size: members.length });
  }

  // Keep all percolating framework components (or largest component if none percolates)
  const percolating = components.filter((c) => c.percolates);
  const keepComps = percolating.length
    ? percolating
    : [components.reduce((best, c) => (c.size > best.size ? c : best), components[0])];
  const keepSet = new Set(keepComps.flatMap((c) => c.members));
  const guestComps = components.filter((c) => !keepSet.has(c.members[0]));

  const keptIndices = [];
  const removedIndices = [];
  const hostElements = [];
  const hostCoords = [];
  for (let i = 0; i < n; i++) {
    if (keepSet.has(i)) {
      keptIndices.push(i);
      hostElements.push(elements[i]);
      hostCoords.push([...geom.points[i]]);
    } else {
      removedIndices.push(i);
    }
  }

  const guestFormulas = new Map();
  for (const gc of guestComps) {
    const f = hillFormula(gc.members.map((i) => elements[i]));
    guestFormulas.set(f, (guestFormulas.get(f) ?? 0) + 1);
  }
  const guestSummary = [...guestFormulas.entries()].map(([f, cnt]) => `${cnt} ${f}`).join(', ');

  const hostStructure = {
    id: `${structure.id || 'mof'}-host`,
    name: guestComps.length ? `${structure.name || 'MOF'} (empty host)` : (structure.name || 'MOF'),
    formula: hillFormula(hostElements),
    charge: 0,
    multiplicity: 1,
    elements: hostElements,
    coordinates: hostCoords,
    cell: cell.map((r) => [...r]),
    pbc: [true, true, true],
    periodic: true,
  };

  return {
    hostStructure,
    strippedGuests: guestComps.length,
    guestAtoms: removedIndices.length,
    guestSummary,
    keptIndices,
    removedIndices,
  };
}

// ============================================================================
// 2. Geometric Pore & Void Analyzer (0.5 Å Periodic Voxel Grid, < 20 ms)
// ============================================================================
export function analyzeMofPores(hostStructure, {
  gridSpacing = 0.5,
  probeRadius = 1.2,   // Helium geometric probe radius (Å) for φ_acc & pore volume
  sampleClearance = 0.85, // Min framework clearance (Å) for stratified Widom sampling Ω_acc
} = {}) {
  const t0 = typeof performance !== 'undefined' ? performance.now() : Date.now();
  const { elements, coordinates, cell } = hostStructure;
  const lat = lattice(cell);
  const [va, vb, vc] = cell;
  const lenA = Math.hypot(va[0], va[1], va[2]);
  const lenB = Math.hypot(vb[0], vb[1], vb[2]);
  const lenC = Math.hypot(vc[0], vc[1], vc[2]);
  const volume_A3 = Math.abs(lat.volume);

  // Framework mass & crystallographic density
  let mass_g_mol = 0;
  for (const el of elements) {
    const z = symbols.indexOf(el);
    mass_g_mol += z > 0 ? masses[z] : 12.0;
  }
  const density_g_cm3 = (mass_g_mol / AVOGADRO) / (volume_A3 * 1e-24);
  const density_kg_m3 = density_g_cm3 * 1000;

  const nx = Math.max(8, Math.min(72, Math.round(lenA / gridSpacing)));
  const ny = Math.max(8, Math.min(72, Math.round(lenB / gridSpacing)));
  const nz = Math.max(8, Math.min(72, Math.round(lenC / gridSpacing)));
  const totalVoxels = nx * ny * nz;

  const nAtoms = elements.length;
  const atomR = new Float64Array(nAtoms);
  const atomFx = new Float64Array(nAtoms);
  const atomFy = new Float64Array(nAtoms);
  const atomFz = new Float64Array(nAtoms);
  let maxAtomR = 0;
  for (let i = 0; i < nAtoms; i++) {
    const r = vdwRadii[elements[i]] ?? 1.70;
    atomR[i] = r;
    if (r > maxAtomR) maxAtomR = r;
    const f = lat.fractions(coordinates[i]);
    atomFx[i] = f[0] - Math.floor(f[0]);
    atomFy[i] = f[1] - Math.floor(f[1]);
    atomFz[i] = f[2] - Math.floor(f[2]);
  }

  const a0 = va[0], a1 = va[1], a2 = va[2];
  const b0 = vb[0], b1 = vb[1], b2 = vb[2];
  const c0 = vc[0], c1 = vc[1], c2 = vc[2];

  // Exact clearance at arbitrary fractional point (fx, fy, fz), avoiding sqrt when beyond current minClear
  const clearanceAtFrac = (fx, fy, fz) => {
    let minClear = 1e9;
    for (let i = 0; i < nAtoms; i++) {
      let dfx = fx - atomFx[i]; if (dfx > 0.5) dfx -= 1; else if (dfx < -0.5) dfx += 1;
      let dfy = fy - atomFy[i]; if (dfy > 0.5) dfy -= 1; else if (dfy < -0.5) dfy += 1;
      let dfz = fz - atomFz[i]; if (dfz > 0.5) dfz -= 1; else if (dfz < -0.5) dfz += 1;
      const dx = dfx * a0 + dfy * b0 + dfz * c0;
      const dy = dfx * a1 + dfy * b1 + dfz * c1;
      const dz = dfx * a2 + dfy * b2 + dfz * c2;
      const d2 = dx * dx + dy * dy + dz * dz;
      const lim = minClear + atomR[i];
      if (lim > 0 && d2 >= lim * lim) continue;
      const cl = Math.sqrt(d2) - atomR[i];
      if (cl < minClear) minClear = cl;
    }
    return minClear;
  };

  // Spatial binning for large frameworks (> 400 atoms); fast direct scan with squared-distance culling otherwise
  const useBins = nAtoms > 400 && lenA > 14 && lenB > 14 && lenC > 14;
  let bxN = 1, byN = 1, bzN = 1, bins = null, rBinX = 1, rBinY = 1, rBinZ = 1;
  if (useBins) {
    bxN = Math.max(4, Math.floor(lenA / 4.0));
    byN = Math.max(4, Math.floor(lenB / 4.0));
    bzN = Math.max(4, Math.floor(lenC / 4.0));
    bins = Array.from({ length: bxN * byN * bzN }, () => []);
    for (let i = 0; i < nAtoms; i++) {
      const bx = Math.min(bxN - 1, Math.floor(atomFx[i] * bxN));
      const by = Math.min(byN - 1, Math.floor(atomFy[i] * byN));
      const bz = Math.min(bzN - 1, Math.floor(atomFz[i] * bzN));
      bins[(bx * byN + by) * bzN + bz].push(i);
    }
    rBinX = Math.min(Math.floor(bxN / 2), 2);
    rBinY = Math.min(Math.floor(byN / 2), 2);
    rBinZ = Math.min(Math.floor(bzN / 2), 2);
  }

  const clearance = new Float32Array(totalVoxels);
  let maxClearance = -Infinity;
  let maxVoxelIdx = 0;
  let voidCount = 0;
  let probeAccCount = 0;
  const positiveIndices = [];
  const sampleIndices = [];

  let idx = 0;
  for (let ix = 0; ix < nx; ix++) {
    const fx = (ix + 0.5) / nx;
    const bx0 = useBins ? Math.min(bxN - 1, Math.floor(fx * bxN)) : 0;
    for (let iy = 0; iy < ny; iy++) {
      const fy = (iy + 0.5) / ny;
      const by0 = useBins ? Math.min(byN - 1, Math.floor(fy * byN)) : 0;
      for (let iz = 0; iz < nz; iz++, idx++) {
        const fz = (iz + 0.5) / nz;
        let minClear = 1e9;

        if (!useBins) {
          for (let i = 0; i < nAtoms; i++) {
            let dfx = fx - atomFx[i]; if (dfx > 0.5) dfx -= 1; else if (dfx < -0.5) dfx += 1;
            let dfy = fy - atomFy[i]; if (dfy > 0.5) dfy -= 1; else if (dfy < -0.5) dfy += 1;
            let dfz = fz - atomFz[i]; if (dfz > 0.5) dfz -= 1; else if (dfz < -0.5) dfz += 1;
            const dx = dfx * a0 + dfy * b0 + dfz * c0;
            const dy = dfx * a1 + dfy * b1 + dfz * c1;
            const dz = dfx * a2 + dfy * b2 + dfz * c2;
            const d2 = dx * dx + dy * dy + dz * dz;
            const lim = minClear + atomR[i];
            if (lim > 0 && d2 >= lim * lim) continue;
            const cl = Math.sqrt(d2) - atomR[i];
            if (cl < minClear) minClear = cl;
          }
        } else {
          const bz0 = Math.min(bzN - 1, Math.floor(fz * bzN));
          let checked = 0;
          for (let ox = -rBinX; ox <= rBinX; ox++) {
            const bx = (bx0 + ox + bxN) % bxN;
            for (let oy = -rBinY; oy <= rBinY; oy++) {
              const by = (by0 + oy + byN) % byN;
              const base = (bx * byN + by) * bzN;
              for (let oz = -rBinZ; oz <= rBinZ; oz++) {
                const bz = (bz0 + oz + bzN) % bzN;
                const list = bins[base + bz];
                for (let k = 0; k < list.length; k++) {
                  const i = list[k];
                  let dfx = fx - atomFx[i]; if (dfx > 0.5) dfx -= 1; else if (dfx < -0.5) dfx += 1;
                  let dfy = fy - atomFy[i]; if (dfy > 0.5) dfy -= 1; else if (dfy < -0.5) dfy += 1;
                  let dfz = fz - atomFz[i]; if (dfz > 0.5) dfz -= 1; else if (dfz < -0.5) dfz += 1;
                  const dx = dfx * a0 + dfy * b0 + dfz * c0;
                  const dy = dfx * a1 + dfy * b1 + dfz * c1;
                  const dz = dfx * a2 + dfy * b2 + dfz * c2;
                  const d2 = dx * dx + dy * dy + dz * dz;
                  const lim = minClear + atomR[i];
                  if (lim > 0 && d2 >= lim * lim) continue;
                  const cl = Math.sqrt(d2) - atomR[i];
                  if (cl < minClear) minClear = cl;
                  checked++;
                }
              }
            }
          }
          if (checked === 0) minClear = clearanceAtFrac(fx, fy, fz);
        }

        clearance[idx] = minClear;
        if (minClear > maxClearance) { maxClearance = minClear; maxVoxelIdx = idx; }
        if (minClear > 0) {
          voidCount++;
          positiveIndices.push(idx);
        }
        if (minClear >= probeRadius) probeAccCount++;
        if (minClear >= sampleClearance) sampleIndices.push(idx);
      }
    }
  }

  // Sub-voxel continuous refinement around the largest cavity center for exact LCD (< 0.5 ms)
  if (maxClearance > 0) {
    const mix = Math.floor(maxVoxelIdx / (ny * nz));
    const mrem = maxVoxelIdx - mix * ny * nz;
    const miy = Math.floor(mrem / nz);
    const miz = mrem - miy * nz;
    let bestFx = (mix + 0.5) / nx, bestFy = (miy + 0.5) / ny, bestFz = (miz + 0.5) / nz;
    for (const span of [0.6, 0.2]) {
      let nFx = bestFx, nFy = bestFy, nFz = bestFz;
      for (let ox = -2; ox <= 2; ox++) {
        for (let oy = -2; oy <= 2; oy++) {
          for (let oz = -2; oz <= 2; oz++) {
            const cFx = ((bestFx + (ox * span) / (2 * nx)) % 1 + 1) % 1;
            const cFy = ((bestFy + (oy * span) / (2 * ny)) % 1 + 1) % 1;
            const cFz = ((bestFz + (oz * span) / (2 * nz)) % 1 + 1) % 1;
            const cl = clearanceAtFrac(cFx, cFy, cFz);
            if (cl > maxClearance) { maxClearance = cl; nFx = cFx; nFy = cFy; nFz = cFz; }
          }
        }
      }
      bestFx = nFx; bestFy = nFy; bestFz = nFz;
    }
  }

  // Exact periodic Pore Limiting Diameter (PLD) via 26-connected descending-clearance Union-Find
  // with 3D integer lattice-shift tracking (handles diagonal <111> channels cleanly without zig-zag loss!)
  positiveIndices.sort((p, q) => clearance[q] - clearance[p]);
  const parent = new Int32Array(totalVoxels).fill(-1);
  const dsuSx = new Int32Array(totalVoxels);
  const dsuSy = new Int32Array(totalVoxels);
  const dsuSz = new Int32Array(totalVoxels);
  const active = new Uint8Array(totalVoxels);

  // Path-compressed find returning root and accumulating integer cell shift from u -> root
  const findRoot = (u) => {
    let cur = u;
    let sx = 0, sy = 0, sz = 0;
    while (parent[cur] !== cur) {
      sx += dsuSx[cur]; sy += dsuSy[cur]; sz += dsuSz[cur];
      cur = parent[cur];
    }
    const root = cur;
    cur = u;
    let rx = sx, ry = sy, rz = sz;
    while (parent[cur] !== root) {
      const next = parent[cur];
      const cx = dsuSx[cur], cy = dsuSy[cur], cz = dsuSz[cur];
      parent[cur] = root;
      dsuSx[cur] = rx; dsuSy[cur] = ry; dsuSz[cur] = rz;
      rx -= cx; ry -= cy; rz -= cz;
      cur = next;
    }
    return [root, sx, sy, sz];
  };

  let pldRadius = 0;
  const dirs26 = [];
  for (let dx = -1; dx <= 1; dx++) {
    for (let dy = -1; dy <= 1; dy++) {
      for (let dz = -1; dz <= 1; dz++) {
        if (dx || dy || dz) dirs26.push([dx, dy, dz]);
      }
    }
  }
  outer: for (let k = 0; k < positiveIndices.length; k++) {
    const u = positiveIndices[k];
    active[u] = 1;
    parent[u] = u;
    const ix = Math.floor(u / (ny * nz));
    const rem = u - ix * ny * nz;
    const iy = Math.floor(rem / nz);
    const iz = rem - iy * nz;

    for (let d = 0; d < 26; d++) {
      const dir = dirs26[d];
      let jx = ix + dir[0], wx = 0;
      if (jx < 0) { jx += nx; wx = -1; } else if (jx >= nx) { jx -= nx; wx = 1; }
      let jy = iy + dir[1], wy = 0;
      if (jy < 0) { jy += ny; wy = -1; } else if (jy >= ny) { jy -= ny; wy = 1; }
      let jz = iz + dir[2], wz = 0;
      if (jz < 0) { jz += nz; wz = -1; } else if (jz >= nz) { jz -= nz; wz = 1; }
      const v = (jx * ny + jy) * nz + jz;
      if (!active[v]) continue;

      const [ru, ux, uy, uz] = findRoot(u);
      const [rv, vx, vy, vz] = findRoot(v);
      const relX = vx - ux - wx;
      const relY = vy - uy - wy;
      const relZ = vz - uz - wz;
      if (ru === rv) {
        if (relX !== 0 || relY !== 0 || relZ !== 0) {
          pldRadius = clearance[u];
          break outer;
        }
      } else {
        parent[ru] = rv;
        dsuSx[ru] = relX;
        dsuSy[ru] = relY;
        dsuSz[ru] = relZ;
      }
    }
  }

  const lcd_A = Math.max(0, 2 * maxClearance);
  const pld_A = Math.max(0, 2 * pldRadius);
  const voidFraction = voidCount / totalVoxels;
  // Geometric accessible void fraction (probe center volume + probe sphere coverage heuristic, or exact He-center fraction)
  // Standard Zeo++ / RASPA probe-center accessible void fraction φ_acc at probeRadius (1.2 Å He) + total void volume
  const accessibleFraction = probeAccCount / totalVoxels;
  const poreVolume_cm3_g = voidFraction / density_g_cm3;
  const accessiblePoreVolume_cm3_g = accessibleFraction / density_g_cm3;
  const sampleFraction = sampleIndices.length / totalVoxels;
  const elapsed_ms = (typeof performance !== 'undefined' ? performance.now() : Date.now()) - t0;

  return {
    nx, ny, nz,
    totalVoxels,
    volume_A3,
    mass_g_mol,
    density_g_cm3,
    density_kg_m3,
    lcd_A,
    pld_A,
    voidFraction,
    accessibleFraction,
    poreVolume_cm3_g,
    accessiblePoreVolume_cm3_g,
    sampleClearance_A: sampleClearance,
    sampleFraction,
    sampleIndices: Int32Array.from(sampleIndices),
    elapsed_ms,
  };
}

// ============================================================================
// 3. 6D Sobol Quasi-Random Sequence + Uniform SO(3) Shoemake Quaternions
// ============================================================================
// Direction numbers from Joe & Kuo (2008) for dimensions 1..7 (32-bit precision)
const SOBOL_POLY = [
  { s: 1, a: 0, m: [1] }, // dim 1 (van der Corput base 2)
  { s: 1, a: 0, m: [1] },
  { s: 2, a: 1, m: [1, 3] },
  { s: 3, a: 1, m: [1, 3, 1] },
  { s: 3, a: 2, m: [1, 1, 1] },
  { s: 4, a: 1, m: [1, 1, 3, 3] },
  { s: 4, a: 4, m: [1, 1, 5, 5] },
];

const SOBOL_V = SOBOL_POLY.map((cfg, dim) => {
  const V = new Uint32Array(32);
  if (dim === 0) {
    for (let i = 0; i < 32; i++) V[i] = 1 << (31 - i);
    return V;
  }
  const { s, a, m } = cfg;
  for (let i = 0; i < s; i++) V[i] = m[i] << (31 - i);
  for (let i = s; i < 32; i++) {
    let v = V[i - s] ^ (V[i - s] >>> s);
    for (let k = 1; k < s; k++) {
      if ((a >>> (s - 1 - k)) & 1) v ^= V[i - k];
    }
    V[i] = v >>> 0;
  }
  return V;
});

export function createSobol6(seedOffset = 1) {
  let idx = Math.max(1, seedOffset | 0);
  const scale = 1 / 4294967296;
  const dims = SOBOL_V.length;
  return () => {
    // Evaluate 7D Sobol point at index `idx` via Gray code (voxel + 3D sub-voxel jitter + 3D SO(3) quaternion)
    const out = new Float64Array(dims);
    const g = idx ^ (idx >>> 1);
    for (let d = 0; d < dims; d++) {
      let x = 0;
      const V = SOBOL_V[d];
      let bits = g;
      let bit = 0;
      while (bits) {
        if (bits & 1) x ^= V[bit];
        bits >>>= 1;
        bit++;
      }
      out[d] = ((x >>> 0) + 0.5) * scale;
    }
    idx++;
    return out;
  };
}

// Shoemake (1992) exact uniform random rotation quaternion on SO(3) from (u1, u2, u3) in (0, 1)^3.
export function shoemakeQuaternion(u1, u2, u3) {
  const r1 = Math.sqrt(Math.max(0, 1 - u1));
  const r2 = Math.sqrt(Math.max(0, u1));
  const t1 = 2 * Math.PI * u2;
  const t2 = 2 * Math.PI * u3;
  return [
    r1 * Math.sin(t1),
    r1 * Math.cos(t1),
    r2 * Math.sin(t2),
    r2 * Math.cos(t2),
  ];
}

export function rotateVecByQuat([qx, qy, qz, qw], [x, y, z]) {
  const tx = 2 * (qy * z - qz * y);
  const ty = 2 * (qz * x - qx * z);
  const tz = 2 * (qx * y - qy * x);
  return [
    x + qw * tx + (qy * tz - qz * ty),
    y + qw * ty + (qz * tx - qx * tz),
    z + qw * tz + (qx * ty - qy * tx),
  ];
}

// ============================================================================
// 4. Statistical Mechanics: Henry's Constant K_H, Q_st^0 & Bootstrap 95% CI
// ============================================================================
// Given interaction energies deltaE_eV[m] (or Infinity for pre-screened hard-core clashes)
// sampled uniformly in stratified domain Ω_sample of exact volume fraction fSample:
//   W = fSample * (1/M) * sum_m exp(-β ΔE_m)
//   K_H [mol/kg/bar] = W * 1e5 / (ρ [kg/m³] * R [J/mol/K] * T [K])
//   Q_st^0 [kJ/mol]  = R T - <ΔE exp(-β ΔE)> / <exp(-β ΔE)>
export function computeWidomStats(deltaE_eV, fSample, temperature_K, density_kg_m3, { bootstrapReps = 200, seed = 42 } = {}) {
  const M = deltaE_eV.length;
  if (M === 0) {
    return {
      samples: 0,
      K_H_mol_kg_bar: 0,
      K_H_ci95: [0, 0],
      Q_st0_kJ_mol: 0,
      Q_st0_kcal_mol: 0,
      Q_st0_ci95_kJ: [0, 0],
      minDeltaE_kJ_mol: 0,
      validBoltzmannCount: 0,
    };
  }
  const beta = 1 / (KB_EV_K * temperature_K); // eV^-1
  const idealKh = 1e5 / (density_kg_m3 * R_J_MOL_K * temperature_K); // mol / (kg · bar)
  const RT_kJ = R_KJ_MOL_K * temperature_K;

  const evalSubset = (indices) => {
    let maxLogW = -Infinity;
    const n = indices ? indices.length : M;
    for (let k = 0; k < n; k++) {
      const dE = deltaE_eV[indices ? indices[k] : k];
      if (!Number.isFinite(dE) || dE > 4.0) continue;
      const lw = -beta * dE;
      if (lw > maxLogW) maxLogW = lw;
    }
    if (!Number.isFinite(maxLogW)) {
      return { K_H: 0, Q_st0_kJ: 0, valid: 0 };
    }
    let sumW = 0, sumEW = 0, valid = 0;
    for (let k = 0; k < n; k++) {
      const dE = deltaE_eV[indices ? indices[k] : k];
      if (!Number.isFinite(dE) || dE > 4.0) continue;
      const w = Math.exp(-beta * dE - maxLogW);
      sumW += w;
      sumEW += dE * w;
      valid++;
    }
    if (!(sumW > 0)) return { K_H: 0, Q_st0_kJ: 0, valid: 0 };
    const meanBoltz = fSample * (sumW / n) * Math.exp(maxLogW);
    const K_H = meanBoltz * idealKh;
    const avgE_kJ = (sumEW / sumW) * EV_TO_KJ_MOL;
    const Q_st0_kJ = RT_kJ - avgE_kJ;
    return { K_H, Q_st0_kJ, valid };
  };

  const main = evalSubset(null);
  let minE = Infinity;
  for (let m = 0; m < M; m++) if (Number.isFinite(deltaE_eV[m]) && deltaE_eV[m] < minE) minE = deltaE_eV[m];

  // Deterministic Mulberry32 PRNG for reproducible bootstrap 95% CI
  let s = seed >>> 0;
  const rand = () => {
    s = (s + 0x6d2b79f5) >>> 0;
    let t = Math.imul(s ^ (s >>> 15), s | 1);
    t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
  const khBoot = [];
  const qBoot = [];
  const idxBuf = new Int32Array(M);
  for (let r = 0; r < bootstrapReps; r++) {
    for (let k = 0; k < M; k++) idxBuf[k] = Math.floor(rand() * M);
    const b = evalSubset(idxBuf);
    if (Number.isFinite(b.K_H)) khBoot.push(b.K_H);
    if (Number.isFinite(b.Q_st0_kJ) && b.valid > 0) qBoot.push(b.Q_st0_kJ);
  }
  khBoot.sort((a, b) => a - b);
  qBoot.sort((a, b) => a - b);
  const pct = (arr, p) => (arr.length ? arr[Math.max(0, Math.min(arr.length - 1, Math.floor(p * arr.length)))] : 0);

  return {
    samples: M,
    K_H_mol_kg_bar: main.K_H,
    K_H_ci95: [pct(khBoot, 0.025), pct(khBoot, 0.975)],
    Q_st0_kJ_mol: main.Q_st0_kJ,
    Q_st0_kcal_mol: main.Q_st0_kJ / 4.184,
    Q_st0_ci95_kJ: [pct(qBoot, 0.025), pct(qBoot, 0.975)],
    minDeltaE_kJ_mol: Number.isFinite(minE) ? minE * EV_TO_KJ_MOL : 0,
    validBoltzmannCount: main.valid,
  };
}

// ============================================================================
// 5. Periodic 3D Pore Free-Energy Cloud ΔF(r) = -kT ln <exp(-β ΔE)>_r
// ============================================================================
export function buildFreeEnergyCloud(samples, cell, temperature_K, {
  gridSpacing = 1.25,
  sigma_A = 0.85,
  maxVoxels = 220,
  color = '#0ea5e9',
} = {}) {
  const lat = lattice(cell);
  const [va, vb, vc] = cell;
  const lenA = Math.hypot(va[0], va[1], va[2]);
  const lenB = Math.hypot(vb[0], vb[1], vb[2]);
  const lenC = Math.hypot(vc[0], vc[1], vc[2]);
  const nx = Math.max(8, Math.min(24, Math.round(lenA / gridSpacing)));
  const ny = Math.max(8, Math.min(24, Math.round(lenB / gridSpacing)));
  const nz = Math.max(8, Math.min(24, Math.round(lenC / gridSpacing)));
  const total = nx * ny * nz;

  const beta = 1 / (KB_EV_K * temperature_K);
  const kT_kJ = R_KJ_MOL_K * temperature_K;

  // Shift log-Boltzmann weights by maxLogW to avoid overflow
  let maxLogW = -Infinity;
  for (const s of samples) {
    if (!Number.isFinite(s.dE_eV) || s.dE_eV > 3.0) continue;
    const lw = -beta * s.dE_eV;
    if (lw > maxLogW) maxLogW = lw;
  }
  const boltzSum = new Float64Array(total);
  const countSum = new Float64Array(total);
  const inv2Sig2 = 1 / (2 * sigma_A * sigma_A);

  if (Number.isFinite(maxLogW)) {
    for (const s of samples) {
      // Hard-core clashes (dE = Infinity) contribute w = 0 to boltzSum AND still increment countSum,
      // avoiding upward bias of <exp(-β ΔE)>_r near pore walls where most orientations clash!
      const w = (!Number.isFinite(s.dE_eV) || s.dE_eV > 3.0) ? 0 : Math.exp(-beta * s.dE_eV - maxLogW);
      const f = lat.fractions(s.pos);
      const fx = f[0] - Math.floor(f[0]);
      const fy = f[1] - Math.floor(f[1]);
      const fz = f[2] - Math.floor(f[2]);
      const cx = Math.floor(fx * nx) % nx;
      const cy = Math.floor(fy * ny) % ny;
      const cz = Math.floor(fz * nz) % nz;
      // Gaussian splat over +/- 1 periodic neighbor bins for smooth pore clouds
      for (let ox = -1; ox <= 1; ox++) {
        const ix = (cx + ox + nx) % nx;
        let dfx = (ix + 0.5) / nx - fx; if (dfx > 0.5) dfx -= 1; else if (dfx < -0.5) dfx += 1;
        for (let oy = -1; oy <= 1; oy++) {
          const iy = (cy + oy + ny) % ny;
          let dfy = (iy + 0.5) / ny - fy; if (dfy > 0.5) dfy -= 1; else if (dfy < -0.5) dfy += 1;
          for (let oz = -1; oz <= 1; oz++) {
            const iz = (cz + oz + nz) % nz;
            let dfz = (iz + 0.5) / nz - fz; if (dfz > 0.5) dfz -= 1; else if (dfz < -0.5) dfz += 1;
            const d = lat.cart([dfx, dfy, dfz]);
            const r2 = d[0] * d[0] + d[1] * d[1] + d[2] * d[2];
            const kW = Math.exp(-r2 * inv2Sig2);
            const bi = (ix * ny + iy) * nz + iz;
            boltzSum[bi] += w * kW;
            countSum[bi] += kW;
          }
        }
      }
    }
  }

  const densityGrid = new Float32Array(total);
  const dFGrid = new Float32Array(total).fill(50);
  let maxDensity = 0;
  for (let i = 0; i < total; i++) {
    if (countSum[i] > 1e-4 && boltzSum[i] > 0) {
      const avgB = boltzSum[i] / countSum[i];
      const dF = -kT_kJ * (Math.log(avgB) + maxLogW);
      dFGrid[i] = dF;
      densityGrid[i] = avgB;
      if (avgB > maxDensity) maxDensity = avgB;
    }
  }

  // Extract top favorable hotspots for 3D viewer glowing pore cloud
  const candidates = [];
  if (maxDensity > 0) {
    let idx = 0;
    for (let ix = 0; ix < nx; ix++) {
      for (let iy = 0; iy < ny; iy++) {
        for (let iz = 0; iz < nz; iz++, idx++) {
          const rel = densityGrid[idx] / maxDensity;
          if (rel < 0.06) continue;
          const pos = lat.cart([(ix + 0.5) / nx, (iy + 0.5) / ny, (iz + 0.5) / nz]);
          candidates.push({
            pos,
            weight: Math.pow(rel, 0.55),
            dF_kJ_mol: dFGrid[idx],
            radius_A: 0.72 * gridSpacing,
            color,
          });
        }
      }
    }
    candidates.sort((a, b) => b.weight - a.weight);
  }

  return {
    nx, ny, nz,
    cell: cell.map((r) => [...r]),
    densityGrid,
    dFGrid,
    maxDensity,
    voxels: candidates.slice(0, maxVoxels),
  };
}

// ============================================================================
// 6. Stratified Polarizable MLIP Widom Worker Runner (1 or 2 Gases + Top-3 Sites)
// ============================================================================
function micDist(a, b, lat) {
  const f = lat.fractions([b[0] - a[0], b[1] - a[1], b[2] - a[2]]);
  const d = lat.cart([f[0] - Math.round(f[0]), f[1] - Math.round(f[1]), f[2] - Math.round(f[2])]);
  return Math.hypot(d[0], d[1], d[2]);
}

function hasGuestOverlap(hostCoords, guestCoords, lat, minContact = 1.05) {
  const cut2 = minContact * minContact;
  for (let g = 0; g < guestCoords.length; g++) {
    const pg = guestCoords[g];
    for (let h = 0; h < hostCoords.length; h++) {
      const f = lat.fractions([pg[0] - hostCoords[h][0], pg[1] - hostCoords[h][1], pg[2] - hostCoords[h][2]]);
      const d = lat.cart([f[0] - Math.round(f[0]), f[1] - Math.round(f[1]), f[2] - Math.round(f[2])]);
      if (d[0] * d[0] + d[1] * d[1] + d[2] * d[2] < cut2) return true;
    }
  }
  return false;
}

async function relaxBindingSite(evaluate, hostCoords, guestCoords, {
  flexibleHost = false,
  maxSteps = 22,
  fmax = 0.04,
  checkCancel = null,
} = {}) {
  const nH = hostCoords.length;
  const nG = guestCoords.length;
  const x = new Float64Array((nH + nG) * 3);
  for (let i = 0; i < nH; i++) {
    x[3 * i] = hostCoords[i][0]; x[3 * i + 1] = hostCoords[i][1]; x[3 * i + 2] = hostCoords[i][2];
  }
  for (let i = 0; i < nG; i++) {
    const o = 3 * (nH + i);
    x[o] = guestCoords[i][0]; x[o + 1] = guestCoords[i][1]; x[o + 2] = guestCoords[i][2];
  }
  const maskStart = flexibleHost ? 0 : 3 * nH;
  let state = await evaluate(x);
  const fNorm = (f) => {
    let m = 0;
    for (let i = maskStart; i < f.length; i += 3) {
      const nm = Math.hypot(f[i], f[i + 1], f[i + 2]);
      if (nm > m) m = nm;
    }
    return m;
  };

  // Damped L-BFGS / steepest descent on active DOFs (guest-only if rigid host, all atoms if flexible)
  const nActive = x.length - maskStart;
  const history = [];
  let prevF = null, prevDisp = null;
  for (let step = 0; step < maxSteps && fNorm(state.forces) > fmax; step++) {
    checkCancel?.();
    const actF = new Float64Array(nActive);
    for (let k = 0; k < nActive; k++) actF[k] = state.forces[maskStart + k];

    let h0 = 1 / 80;
    if (prevF && prevDisp) {
      let sy = 0, yy = 0;
      const y = new Float64Array(nActive);
      for (let k = 0; k < nActive; k++) {
        y[k] = prevF[k] - actF[k];
        sy += prevDisp[k] * y[k];
        yy += y[k] * y[k];
      }
      if (sy > 1e-12 && yy > 1e-18) {
        history.push({ s: prevDisp, y, rho: 1 / sy });
        if (history.length > 10) history.shift();
        h0 = Math.max(1 / 400, Math.min(1 / 20, sy / yy));
      } else history.length = 0;
    }
    const q = Float64Array.from(actF);
    const alphas = new Float64Array(history.length);
    for (let i = history.length - 1; i >= 0; i--) {
      let sq = 0;
      for (let k = 0; k < nActive; k++) sq += history[i].s[k] * q[k];
      alphas[i] = sq * history[i].rho;
      for (let k = 0; k < nActive; k++) q[k] -= alphas[i] * history[i].y[k];
    }
    for (let k = 0; k < nActive; k++) q[k] *= h0;
    for (let i = 0; i < history.length; i++) {
      let yq = 0;
      for (let k = 0; k < nActive; k++) yq += history[i].y[k] * q[k];
      const c = alphas[i] - yq * history[i].rho;
      for (let k = 0; k < nActive; k++) q[k] += c * history[i].s[k];
    }
    let qf = 0;
    for (let k = 0; k < nActive; k++) qf += q[k] * actF[k];
    if (qf <= 0) {
      history.length = 0;
      for (let k = 0; k < nActive; k++) q[k] = actF[k] / 80;
    }
    let maxD = 0;
    for (let k = 0; k < nActive; k += 3) {
      maxD = Math.max(maxD, Math.hypot(q[k], q[k + 1], q[k + 2]));
    }
    if (!(maxD > 1e-15)) break;
    const sc = Math.min(1, 0.10 / maxD);
    const disp = new Float64Array(nActive);
    for (let k = 0; k < nActive; k++) {
      disp[k] = q[k] * sc;
      x[maskStart + k] += disp[k];
    }
    prevF = actF;
    prevDisp = disp;
    state = await evaluate(x);
  }

  const fullCoords = Array.from({ length: nH + nG }, (_, i) => [x[3 * i], x[3 * i + 1], x[3 * i + 2]]);
  return { state, coordinates: fullCoords, guestCoords: fullCoords.slice(nH) };
}

export async function runWidomWorkbench(config, onProgress, control) {
  const { createForceEvaluator } = await import('./browser-force.mjs');
  const checkCancel = () => {
    if (control?.isCancelled?.()) throw Object.assign(Error('Widom calculation cancelled.'), { cancelled: true });
  };
  const started = typeof performance !== 'undefined' ? performance.now() : Date.now();
  const {
    structure,
    gases = ['CO2', 'N2'],
    samplesPerGas = 400,
    temperature_K = 298.15,
    model = 'so3lr-tauri-m',
    engine = 'webgpu',
    flexibleHost = false,
    stripGuests = true,
  } = config;

  if (!structure?.cell) throw new Error('Load a 3D periodic MOF or upload a .cif / periodic .extxyz first.');
  const extracted = stripGuests
    ? extractMofFramework(structure)
    : { hostStructure: structure, strippedGuests: 0, guestAtoms: 0, guestSummary: '' };
  const host = extracted.hostStructure;
  const lat = lattice(host.cell);

  onProgress?.({ phase: 'pores', message: 'Analyzing 0.5 Å periodic pore network (LCD, PLD, φ_acc)…' });
  const pores = analyzeMofPores(host, { gridSpacing: 0.5, probeRadius: 1.2, sampleClearance: 0.85 });
  if (pores.sampleIndices.length === 0) {
    throw new Error('No accessible void space found in this framework (LCD too small for insertion).');
  }

  // Evaluate empty host energy once on GPU
  onProgress?.({ phase: 'host', message: `Evaluating empty host (${host.elements.length} atoms)…` });
  const hostZ = host.elements.map((el) => symbols.indexOf(el));
  const hostX = new Float64Array(host.coordinates.flat());
  const evHost = createForceEvaluator(model, hostZ, 0, { engine, multiplicity: 1, cell: host.cell, task: 'energy' });
  let hostOut;
  try {
    hostOut = await evHost(hostX);
  } finally {
    await evHost.free().catch(() => {});
  }
  checkCancel();

  const gasList = (Array.isArray(gases) ? gases : [gases])
    .filter((id) => GUEST_PROBES[id])
    .slice(0, 2);
  if (!gasList.length) throw new Error('Select at least one guest gas probe.');

  const M = Math.max(80, Math.min(1200, Math.round(samplesPerGas)));
  const gasResults = {};

  for (let gi = 0; gi < gasList.length; gi++) {
    checkCancel();
    const probe = GUEST_PROBES[gasList[gi]];
    // Evaluate guest reference inside the SAME periodic host.cell (Ewald + 12 Å dispersion)
    // so E(host+guest) - E(host) - E(guest) has zero isolated shifted-force vs Ewald Coulomb offset!
    onProgress?.({ phase: 'gas', gas: probe.id, message: `Evaluating periodic ${probe.name} reference…` });
    const gZ = probe.elements.map((el) => symbols.indexOf(el));
    const evGas = createForceEvaluator(model, gZ, 0, { engine, multiplicity: 1, cell: host.cell, task: 'energy' });
    const cellCenter = lat.cart([0.5, 0.5, 0.5]);
    const centeredGuestX = new Float64Array(
      probe.coordinates.flatMap((p) => [p[0] + cellCenter[0], p[1] + cellCenter[1], p[2] + cellCenter[2]]),
    );
    let gasOut;
    try {
      gasOut = await evGas(centeredGuestX);
    } finally {
      await evGas.free().catch(() => {});
    }

    // Allocate ONE reusable periodic host + guest evaluator for all M insertions + top-3 relaxations!
    const combElements = [...host.elements, ...probe.elements];
    const combZ = combElements.map((el) => symbols.indexOf(el));
    const evComb = createForceEvaluator(model, combZ, 0, { engine, multiplicity: 1, cell: host.cell, task: 'energy' });

    const nH = host.elements.length;
    const nG = probe.elements.length;
    const combX = new Float64Array((nH + nG) * 3);
    combX.set(hostX);

    const sobol = createSobol6(1 + gi * 1009);
    const { nx, ny, nz, sampleIndices, sampleFraction, density_kg_m3 } = pores;
    const nSampleVox = sampleIndices.length;

    const deltaE_eV = new Float64Array(M);
    const samples = [];
    const convergence = [];
    let gpuEvals = 0;
    let skippedClashes = 0;

    try {
      for (let m = 0; m < M; m++) {
        checkCancel();
        const u = sobol();
        // Stratified position inside accessible voxel domain Ω_sample
        const vIdx = sampleIndices[Math.min(nSampleVox - 1, Math.floor(u[0] * nSampleVox))];
        const ix = Math.floor(vIdx / (ny * nz));
        const rem = vIdx - ix * ny * nz;
        const iy = Math.floor(rem / nz);
        const iz = rem - iy * nz;
        // Sub-voxel jitter using independent Sobol dims 1, 2, 3 and SO(3) orientation from dims 4, 5, 6
        const jx = (ix + u[1]) / nx;
        const jy = (iy + u[2]) / ny;
        const jz = (iz + u[3]) / nz;
        const com = lat.cart([jx, jy, jz]);

        const q = shoemakeQuaternion(u[4], u[5], u[6]);
        const placedGuest = probe.coordinates.map((p) => {
          const r = rotateVecByQuat(q, p);
          return [com[0] + r[0], com[1] + r[1], com[2] + r[2]];
        });

        let dE = Infinity;
        let comps = null;
        if (hasGuestOverlap(host.coordinates, placedGuest, lat, 1.50)) {
          skippedClashes++;
        } else {
          for (let k = 0; k < nG; k++) {
            const o = 3 * (nH + k);
            combX[o] = placedGuest[k][0];
            combX[o + 1] = placedGuest[k][1];
            combX[o + 2] = placedGuest[k][2];
          }
          const out = await evComb(combX);
          gpuEvals++;
          dE = out.energy - hostOut.energy - gasOut.energy;
          if (out.energy_components && hostOut.energy_components && gasOut.energy_components) {
            const hEc = hostOut.energy_components, gEc = gasOut.energy_components, tEc = out.energy_components;
            comps = {
              sr_zbl_kJ: ((tEc.short + tEc.zbl) - (hEc.short + hEc.zbl) - (gEc.short + gEc.zbl)) * EV_TO_KJ_MOL,
              elec_kJ: (tEc.elec - hEc.elec - gEc.elec) * EV_TO_KJ_MOL,
              disp_kJ: (tEc.disp - hEc.disp - gEc.disp) * EV_TO_KJ_MOL,
            };
          }
        }
        deltaE_eV[m] = dE;
        samples.push({ pos: com, guestCoords: placedGuest, dE_eV: dE, comps });

        const stepNum = m + 1;
        if (stepNum % 25 === 0 || stepNum === M) {
          const partialStats = computeWidomStats(deltaE_eV.subarray(0, stepNum), sampleFraction, temperature_K, density_kg_m3, { bootstrapReps: 0 });
          convergence.push({
            m: stepNum,
            K_H: partialStats.K_H_mol_kg_bar,
            Q_st0_kJ: partialStats.Q_st0_kJ_mol,
          });
          const liveCloud = gi === 0 && (stepNum % 50 === 0 || stepNum === M)
            ? buildFreeEnergyCloud(samples, host.cell, temperature_K, { color: probe.color })
            : null;
          onProgress?.({
            phase: 'widom',
            gas: probe.id,
            gasName: probe.name,
            gasIndex: gi,
            gasCount: gasList.length,
            done: stepNum,
            total: M,
            K_H: partialStats.K_H_mol_kg_bar,
            Q_st0_kJ: partialStats.Q_st0_kJ_mol,
            ...(liveCloud ? { cloudVoxels: liveCloud.voxels } : {}),
            elapsedS: ((typeof performance !== 'undefined' ? performance.now() : Date.now()) - started) / 1000,
          });
        }
      }

      const stats = computeWidomStats(deltaE_eV, sampleFraction, temperature_K, density_kg_m3, { bootstrapReps: 200 });
      const cloud = buildFreeEnergyCloud(samples, host.cell, temperature_K, { color: probe.color });

      // Pick top-3 distinct favorable binding sites (separated by >= 3.0 Å MIC) and relax!
      const sortedFavorable = samples
        .filter((s) => Number.isFinite(s.dE_eV))
        .sort((a, b) => a.dE_eV - b.dE_eV);
      const pickedSites = [];
      for (const cand of sortedFavorable) {
        if (pickedSites.length >= 3) break;
        if (pickedSites.every((p) => micDist(p.pos, cand.pos, lat) >= 3.0)) {
          pickedSites.push(cand);
        }
      }

      const bindingSites = [];
      for (let si = 0; si < pickedSites.length; si++) {
        checkCancel();
        onProgress?.({ phase: 'sites', gas: probe.id, message: `Relaxing ${probe.name} binding site #${si + 1} (${flexibleHost ? 'flexible' : 'rigid'} host)…` });
        const rel = await relaxBindingSite(evComb, host.coordinates, pickedSites[si].guestCoords, {
          flexibleHost,
          maxSteps: flexibleHost ? 18 : 24,
          fmax: 0.04,
          checkCancel,
        });
        const dE_eV = rel.state.energy - hostOut.energy - gasOut.energy;
        let components = null;
        if (rel.state.energy_components && hostOut.energy_components && gasOut.energy_components) {
          const hEc = hostOut.energy_components, gEc = gasOut.energy_components, tEc = rel.state.energy_components;
          components = {
            sr_zbl_kJ: ((tEc.short + tEc.zbl) - (hEc.short + hEc.zbl) - (gEc.short + gEc.zbl)) * EV_TO_KJ_MOL,
            elec_kJ: (tEc.elec - hEc.elec - gEc.elec) * EV_TO_KJ_MOL,
            disp_kJ: (tEc.disp - hEc.disp - gEc.disp) * EV_TO_KJ_MOL,
          };
        }
        // Closest host atom contact to relaxed guest
        let minHostD = Infinity, minHostLabel = '';
        for (let g = 0; g < nG; g++) {
          for (let h = 0; h < nH; h++) {
            const d = micDist(rel.guestCoords[g], rel.coordinates[h], lat);
            if (d < minHostD) { minHostD = d; minHostLabel = `${probe.elements[g]}···${host.elements[h]}${h + 1}`; }
          }
        }
        bindingSites.push({
          rank: si + 1,
          dE_kJ_mol: dE_eV * EV_TO_KJ_MOL,
          dE_kcal_mol: dE_eV * EV_TO_KCAL_MOL,
          components,
          closestContact: minHostLabel,
          closestDist_A: minHostD,
          elements: combElements,
          coordinates: rel.coordinates,
          guestCoords: rel.guestCoords,
        });
      }

      gasResults[probe.id] = {
        probe,
        stats,
        gpuEvals,
        skippedClashes,
        convergence,
        cloud,
        bindingSites,
      };
    } finally {
      await evComb.free().catch(() => {});
    }
  }

  let selectivity = null;
  if (gasList.length === 2) {
    const gA = gasResults[gasList[0]];
    const gB = gasResults[gasList[1]];
    const khA = gA.stats.K_H_mol_kg_bar;
    const khB = gB.stats.K_H_mol_kg_bar;
    selectivity = {
      gasA: gasList[0],
      gasB: gasList[1],
      label: `${gA.probe.name} / ${gB.probe.name}`,
      ratio: khB > 1e-18 ? khA / khB : Infinity,
    };
  }

  const elapsed_s = ((typeof performance !== 'undefined' ? performance.now() : Date.now()) - started) / 1000;
  return {
    host,
    strippedGuests: extracted.strippedGuests,
    guestSummary: extracted.guestSummary,
    pores: {
      ...pores,
      sampleIndices: undefined, // keep result JSON-friendly & lightweight
    },
    temperature_K,
    model,
    flexibleHost,
    gases: gasList,
    gasResults,
    selectivity,
    elapsed_s,
  };
}

// ============================================================================
// 7. Exporters: Gaussian .cube Volumetric Density & Scorecard CSV
// ============================================================================
export function exportGaussianCube(hostStructure, cloud, { gasName = 'CO2', title = 'SO3LR Widom Pore Density' } = {}) {
  const { elements, coordinates } = hostStructure;
  const { nx, ny, nz, cell, densityGrid } = cloud;
  const lines = [
    `${title} (${gasName})`,
    `Generated by SO3LR Polarizable MOF Widom Lab · Volumetric Boltzmann density`,
    `${String(elements.length).padStart(5)} ${0.0.toFixed(6).padStart(12)} ${0.0.toFixed(6).padStart(12)} ${0.0.toFixed(6).padStart(12)}`,
    `${String(nx).padStart(5)} ${cell[0].map((v) => ((v / nx) * ANG_TO_BOHR).toFixed(6).padStart(12)).join(' ')}`,
    `${String(ny).padStart(5)} ${cell[1].map((v) => ((v / ny) * ANG_TO_BOHR).toFixed(6).padStart(12)).join(' ')}`,
    `${String(nz).padStart(5)} ${cell[2].map((v) => ((v / nz) * ANG_TO_BOHR).toFixed(6).padStart(12)).join(' ')}`,
  ];
  for (let i = 0; i < elements.length; i++) {
    const z = Math.max(1, symbols.indexOf(elements[i]));
    const p = coordinates[i].map((v) => (v * ANG_TO_BOHR).toFixed(6).padStart(12)).join(' ');
    lines.push(`${String(z).padStart(5)} ${z.toFixed(6).padStart(12)} ${p}`);
  }
  for (let ix = 0; ix < nx; ix++) {
    for (let iy = 0; iy < ny; iy++) {
      let row = [];
      for (let iz = 0; iz < nz; iz++) {
        const val = densityGrid[(ix * ny + iy) * nz + iz] ?? 0;
        row.push(val.toExponential(5).padStart(13));
        if (row.length === 6) {
          lines.push(row.join(' '));
          row = [];
        }
      }
      if (row.length) lines.push(row.join(' '));
    }
  }
  return lines.join('\n') + '\n';
}

export function exportWidomCsv(result) {
  const p = result.pores;
  const lines = [
    '# SO3LR MOF Widom Adsorption Scorecard',
    `# Host,${result.host.name},${result.host.formula},${result.host.elements.length} atoms`,
    `# Temperature_K,${result.temperature_K},Model,${result.model}`,
    `# Density_g_cm3,${p.density_g_cm3.toFixed(4)},LCD_A,${p.lcd_A.toFixed(2)},PLD_A,${p.pld_A.toFixed(2)},VoidFrac,${p.voidFraction.toFixed(4)},AccVoidFrac,${p.accessibleFraction.toFixed(4)},PoreVol_cm3_g,${p.poreVolume_cm3_g.toFixed(4)}`,
    'gas,samples,K_H_mol_kg_bar,K_H_ci95_lo,K_H_ci95_hi,Q_st0_kJ_mol,Q_st0_kcal_mol,Q_st0_ci95_lo_kJ,Q_st0_ci95_hi_kJ,best_site_dE_kJ_mol,best_site_SR_ZBL_kJ,best_site_Elec_kJ,best_site_Disp_kJ',
  ];
  for (const id of result.gases) {
    const gr = result.gasResults[id];
    const st = gr.stats;
    const top = gr.bindingSites?.[0];
    lines.push([
      id,
      st.samples,
      st.K_H_mol_kg_bar.toExponential(4),
      st.K_H_ci95[0].toExponential(4),
      st.K_H_ci95[1].toExponential(4),
      st.Q_st0_kJ_mol.toFixed(3),
      st.Q_st0_kcal_mol.toFixed(3),
      st.Q_st0_ci95_kJ[0].toFixed(3),
      st.Q_st0_ci95_kJ[1].toFixed(3),
      top ? top.dE_kJ_mol.toFixed(3) : '',
      top?.components ? top.components.sr_zbl_kJ.toFixed(3) : '',
      top?.components ? top.components.elec_kJ.toFixed(3) : '',
      top?.components ? top.components.disp_kJ.toFixed(3) : '',
    ].join(','));
  }
  if (result.selectivity) {
    lines.push(`# Selectivity,${result.selectivity.label},${result.selectivity.ratio.toFixed(3)}`);
  }
  return lines.join('\n') + '\n';
}
