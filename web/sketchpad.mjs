// Live 2D-to-3D Quantum Sketchpad (OpenChemLib CanvasEditor + MMFF94 -> SO3LR)
// and 3D Click-to-Mutate with Δq Electronic Ripple & Matched Molecular Pair (MMP) pinning.
import {
  covalentRadii,
  defaultMultiplicity,
  elementName,
  hillFormula,
  symbols,
  validateMultiplicity,
} from './atomic-data.mjs';
import { alignedView } from './alignment.mjs';
import { buildAdjacency, EV_TO_KCAL_MOL } from './pes-scan.mjs';
import { loadOpenChemLib } from './smiles-browser.mjs';

export { EV_TO_KCAL_MOL, loadOpenChemLib };
const SEED = 20261119;

// Local-frame substituent templates grafted along unit bond axis u = (1, 0, 0),
// with v = (0, 1, 0), w = (0, 0, 1) rotated by optimal torsion phi around u.
// Every template replaces one -H (1 electron) with an odd-electron radical substituent,
// preserving total electron parity and closed-shell singlet multiplicity.
export const SUBSTITUENT_TEMPLATES = {
  F: {
    label: '–F',
    name: 'Fluoro',
    atoms: [{ el: 'F', pos: [1.35, 0, 0] }],
    bondLen: (anchorEl) => (anchorEl === 'C' ? 1.35 : (covalentRadii[anchorEl] ?? 0.76) + 0.59),
  },
  Me: {
    label: '–Me',
    name: 'Methyl',
    bondLen: (anchorEl) => (anchorEl === 'C' ? 1.52 : (covalentRadii[anchorEl] ?? 0.76) + 0.77),
    build: (r0) => {
      const rCH = 1.09;
      const cosT = Math.cos((70.5 * Math.PI) / 180);
      const sinT = Math.sin((70.5 * Math.PI) / 180);
      return [
        { el: 'C', pos: [r0, 0, 0] },
        { el: 'H', pos: [r0 + rCH * cosT, rCH * sinT, 0] },
        { el: 'H', pos: [r0 + rCH * cosT, -0.5 * rCH * sinT, (Math.sqrt(3) / 2) * rCH * sinT] },
        { el: 'H', pos: [r0 + rCH * cosT, -0.5 * rCH * sinT, -(Math.sqrt(3) / 2) * rCH * sinT] },
      ];
    },
  },
  CF3: {
    label: '–CF₃',
    name: 'Trifluoromethyl',
    bondLen: (anchorEl) => (anchorEl === 'C' ? 1.51 : (covalentRadii[anchorEl] ?? 0.76) + 0.76),
    build: (r0) => {
      const rCF = 1.34;
      const cosT = Math.cos((70.5 * Math.PI) / 180);
      const sinT = Math.sin((70.5 * Math.PI) / 180);
      return [
        { el: 'C', pos: [r0, 0, 0] },
        { el: 'F', pos: [r0 + rCF * cosT, rCF * sinT, 0] },
        { el: 'F', pos: [r0 + rCF * cosT, -0.5 * rCF * sinT, (Math.sqrt(3) / 2) * rCF * sinT] },
        { el: 'F', pos: [r0 + rCF * cosT, -0.5 * rCF * sinT, -(Math.sqrt(3) / 2) * rCF * sinT] },
      ];
    },
  },
  OH: {
    label: '–OH',
    name: 'Hydroxyl',
    bondLen: (anchorEl) => (anchorEl === 'C' ? 1.38 : (covalentRadii[anchorEl] ?? 0.76) + 0.67),
    build: (r0) => {
      const rOH = 0.97;
      const ang = (72 * Math.PI) / 180; // C-O-H = 108 deg
      return [
        { el: 'O', pos: [r0, 0, 0] },
        { el: 'H', pos: [r0 + rOH * Math.cos(ang), rOH * Math.sin(ang), 0] },
      ];
    },
  },
  NH2: {
    label: '–NH₂',
    name: 'Amino',
    bondLen: (anchorEl) => (anchorEl === 'C' ? 1.40 : (covalentRadii[anchorEl] ?? 0.76) + 0.71),
    build: (r0) => {
      const rNH = 1.01;
      const dx = rNH * Math.cos((68 * Math.PI) / 180);
      const dy = rNH * Math.sin((68 * Math.PI) / 180);
      const halfSpread = (58 * Math.PI) / 180;
      return [
        { el: 'N', pos: [r0, 0, 0] },
        { el: 'H', pos: [r0 + dx, dy * Math.cos(halfSpread), dy * Math.sin(halfSpread)] },
        { el: 'H', pos: [r0 + dx, dy * Math.cos(halfSpread), -dy * Math.sin(halfSpread)] },
      ];
    },
  },
  NO2: {
    label: '–NO₂',
    name: 'Nitro',
    bondLen: (anchorEl) => (anchorEl === 'C' ? 1.47 : (covalentRadii[anchorEl] ?? 0.76) + 0.73),
    build: (r0) => {
      const rNO = 1.23;
      const ang = (62.5 * Math.PI) / 180; // O-N-O = 125 deg, planar
      return [
        { el: 'N', pos: [r0, 0, 0] },
        { el: 'O', pos: [r0 + rNO * Math.cos(ang), rNO * Math.sin(ang), 0] },
        { el: 'O', pos: [r0 + rNO * Math.cos(ang), -rNO * Math.sin(ang), 0] },
      ];
    },
  },
  OMe: {
    label: '–OMe',
    name: 'Methoxy',
    bondLen: (anchorEl) => (anchorEl === 'C' ? 1.38 : (covalentRadii[anchorEl] ?? 0.76) + 0.67),
    build: (r0) => {
      const rOC = 1.42;
      const ang = (66 * Math.PI) / 180; // C-O-C = 114 deg
      const cx = r0 + rOC * Math.cos(ang);
      const cy = rOC * Math.sin(ang);
      // Unit vector along O->C and orthogonal axes for staggered methyl hydrogens
      const ux = Math.cos(ang), uy = Math.sin(ang);
      const vx = -uy, vy = ux;
      const rCH = 1.09;
      const cosT = Math.cos((70.5 * Math.PI) / 180);
      const sinT = Math.sin((70.5 * Math.PI) / 180);
      const hPos = (phi) => {
        const c = Math.cos(phi), s = Math.sin(phi);
        return [
          cx + rCH * (cosT * ux + sinT * c * vx),
          cy + rCH * (cosT * uy + sinT * c * vy),
          rCH * sinT * s,
        ];
      };
      return [
        { el: 'O', pos: [r0, 0, 0] },
        { el: 'C', pos: [cx, cy, 0] },
        { el: 'H', pos: hPos(Math.PI) }, // trans to anchor atom
        { el: 'H', pos: hPos(Math.PI / 3) },
        { el: 'H', pos: hPos(-Math.PI / 3) },
      ];
    },
  },
};

export const ELEMENT_SWAPS = {
  C: ['N'],
  N: ['C'],
  O: ['S'],
  S: ['O'],
  F: ['Cl', 'Br', 'I'],
  Cl: ['F', 'Br', 'I'],
  Br: ['F', 'Cl', 'I'],
  I: ['F', 'Cl', 'Br'],
};

function norm3(v) {
  return Math.hypot(v[0], v[1], v[2]);
}

function unit3(v) {
  const n = norm3(v);
  return n > 1e-12 ? [v[0] / n, v[1] / n, v[2] / n] : [1, 0, 0];
}

function cross3(a, b) {
  return [
    a[1] * b[2] - a[2] * b[1],
    a[2] * b[0] - a[0] * b[2],
    a[0] * b[1] - a[1] * b[0],
  ];
}

function dot3(a, b) {
  return a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
}

function dist3(a, b) {
  return Math.hypot(a[0] - b[0], a[1] - b[1], a[2] - b[2]);
}

function orthonormalFrame(u) {
  const ref = Math.abs(u[0]) < 0.85 ? [1, 0, 0] : [0, 1, 0];
  const v = unit3(cross3(u, ref));
  const w = unit3(cross3(u, v));
  return [u, v, w];
}

function findAnchorAtom(elements, coords, adj, hIdx) {
  const nbrs = adj[hIdx] || [];
  if (nbrs.length) {
    let best = nbrs[0], bestD = Infinity;
    for (const j of nbrs) {
      const d = dist3(coords[hIdx], coords[j]);
      if (d < bestD) { bestD = d; best = j; }
    }
    return best;
  }
  // Fallback: closest heavy atom
  let best = -1, bestD = Infinity;
  for (let j = 0; j < elements.length; j++) {
    if (j === hIdx) continue;
    const d = dist3(coords[hIdx], coords[j]);
    if (d < bestD) { bestD = d; best = j; }
  }
  return best;
}

function pickExposedHydrogen(elements, coords, adj, heavyIdx) {
  const hNbrs = (adj[heavyIdx] || []).filter((j) => elements[j] === 'H');
  if (!hNbrs.length) return -1;
  if (hNbrs.length === 1) return hNbrs[0];
  // Choose the H farthest from all non-anchor atoms (most sterically exposed)
  let best = hNbrs[0], bestMinD = -1;
  for (const h of hNbrs) {
    let minD = Infinity;
    for (let k = 0; k < elements.length; k++) {
      if (k === h || k === heavyIdx) continue;
      const d = dist3(coords[h], coords[k]);
      if (d < minD) minD = d;
    }
    if (minD > bestMinD) { bestMinD = minD; best = h; }
  }
  return best;
}

// Find an open unit direction around `anchorIdx` maximizing clearance from existing bonds & other atoms.
function bestOpenDirection(elements, coords, adj, anchorIdx, bondLen) {
  const pA = coords[anchorIdx];
  const nbrs = adj[anchorIdx] || [];
  const nbrDirs = nbrs.map((j) => unit3([
    coords[j][0] - pA[0],
    coords[j][1] - pA[1],
    coords[j][2] - pA[2],
  ]));

  // Candidate directions: negative vector sum of neighbors + Fibonacci sphere (96 points)
  const candidates = [];
  if (nbrDirs.length) {
    const sx = -nbrDirs.reduce((s, d) => s + d[0], 0);
    const sy = -nbrDirs.reduce((s, d) => s + d[1], 0);
    const sz = -nbrDirs.reduce((s, d) => s + d[2], 0);
    if (Math.hypot(sx, sy, sz) > 0.15) candidates.push(unit3([sx, sy, sz]));
    if (nbrDirs.length === 2) {
      const nPlane = cross3(nbrDirs[0], nbrDirs[1]);
      if (norm3(nPlane) > 0.15) {
        const up = unit3(nPlane);
        candidates.push(up, [-up[0], -up[1], -up[2]]);
      }
    }
  }
  const golden = Math.PI * (3 - Math.sqrt(5));
  const M = 96;
  for (let i = 0; i < M; i++) {
    const y = 1 - (2 * (i + 0.5)) / M;
    const r = Math.sqrt(Math.max(0, 1 - y * y));
    const theta = golden * i;
    candidates.push([Math.cos(theta) * r, y, Math.sin(theta) * r]);
  }

  let bestDir = candidates[0] || [1, 0, 0];
  let bestScore = -Infinity;
  for (const dir of candidates) {
    const candPos = [pA[0] + dir[0] * bondLen, pA[1] + dir[1] * bondLen, pA[2] + dir[2] * bondLen];
    let maxCos = -1;
    for (const nd of nbrDirs) maxCos = Math.max(maxCos, dot3(dir, nd));
    let minOther = Infinity;
    for (let k = 0; k < elements.length; k++) {
      if (k === anchorIdx) continue;
      const d = dist3(candPos, coords[k]);
      if (d < minOther) minOther = d;
    }
    // Strongly reward wide angle from existing bonds + large clearance from all other atoms
    const score = (1 - maxCos) * 2.2 + Math.min(minOther, 3.0);
    if (score > bestScore) {
      bestScore = score;
      bestDir = dir;
    }
  }
  return bestDir;
}

function minimumInteratomicDistance(coords) {
  let minD = Infinity;
  for (let i = 0; i < coords.length; i++) {
    for (let j = i + 1; j < coords.length; j++) {
      const d = dist3(coords[i], coords[j]);
      if (d < minD) minD = d;
    }
  }
  return minD;
}

// Pure 3D structural mutation engine:
// - { kind: 'swap', targetElement: 'N'|'C'|'O'|'S'|'F'|'Cl'|'Br'|'I' }
// - { kind: 'graft', group: 'F'|'Me'|'CF3'|'OH'|'NH2'|'NO2'|'OMe' }
// - { kind: 'protonate' }   (+H+, charge += 1)
// - { kind: 'deprotonate' } (-H+, charge -= 1)
export function mutateStructure(structure, atomIndex, mutation) {
  if (!structure?.elements?.length || !structure?.coordinates?.length) {
    throw new Error('No molecule loaded to mutate.');
  }
  if (structure.cell || structure.periodic) {
    throw new Error('3D Click-to-Mutate supports isolated (non-periodic) molecules.');
  }
  const n = structure.elements.length;
  if (!Number.isInteger(atomIndex) || atomIndex < 0 || atomIndex >= n) {
    throw new Error('Select a valid atom index to mutate.');
  }
  const elements = structure.elements.slice();
  const coords = structure.coordinates.map((p) => [p[0], p[1], p[2]]);
  const adj = buildAdjacency(elements, coords);
  const parentCharge = Number.isInteger(structure.charge) ? structure.charge : 0;
  let newCharge = parentCharge;
  let label = '';
  const removedSet = new Set();
  const addedAtoms = []; // { el, pos }
  let mutatedAnchor = atomIndex;

  if (mutation.kind === 'swap') {
    const curEl = elements[atomIndex];
    const targetEl = mutation.targetElement;
    if (!targetEl || !symbols.includes(targetEl) || targetEl === curEl) {
      throw new Error(`Invalid element swap ${curEl} → ${targetEl}.`);
    }
    elements[atomIndex] = targetEl;
    label = `${curEl}${atomIndex + 1}→${targetEl}`;

    // Preserve closed-shell electron parity and realistic bond geometry:
    if (curEl === 'C' && targetEl === 'N') {
      // Aza-scan: CH -> N preserves electron count & neutrality; bare C -> N+ preserves parity
      const hIdx = pickExposedHydrogen(structure.elements, coords, adj, atomIndex);
      if (hIdx >= 0) {
        removedSet.add(hIdx);
        label = `CH(${atomIndex + 1})→N`;
      } else {
        newCharge += 1;
        label = `C${atomIndex + 1}→N⁺`;
      }
    } else if (curEl === 'N' && targetEl === 'C') {
      // Reverse aza-scan: N -> CH (or N+ -> C if positively charged quaternary N)
      if (parentCharge > 0 && (adj[atomIndex]?.length ?? 0) >= 4) {
        newCharge -= 1;
        label = `N⁺(${atomIndex + 1})→C`;
      } else {
        const dir = bestOpenDirection(elements, coords, adj, atomIndex, 1.09);
        const p = coords[atomIndex];
        addedAtoms.push({ el: 'H', pos: [p[0] + dir[0] * 1.09, p[1] + dir[1] * 1.09, p[2] + dir[2] * 1.09] });
        label = `N${atomIndex + 1}→CH`;
      }
    } else if (['F', 'Cl', 'Br', 'I'].includes(curEl) && ['F', 'Cl', 'Br', 'I'].includes(targetEl)) {
      // Stretch/contract terminal halogen bond cleanly to avoid steric clashes on F -> I
      const nbrs = adj[atomIndex] || [];
      if (nbrs.length === 1) {
        const anchor = nbrs[0];
        const pA = coords[anchor], pX = coords[atomIndex];
        const u = unit3([pX[0] - pA[0], pX[1] - pA[1], pX[2] - pA[2]]);
        const idealLen = (covalentRadii[elements[anchor]] ?? 0.76) + (covalentRadii[targetEl] ?? 1.0) + 0.01;
        coords[atomIndex] = [pA[0] + u[0] * idealLen, pA[1] + u[1] * idealLen, pA[2] + u[2] * idealLen];
      }
    } else if ((curEl === 'O' && targetEl === 'S') || (curEl === 'S' && targetEl === 'O')) {
      const nbrs = adj[atomIndex] || [];
      if (nbrs.length === 1) {
        const anchor = nbrs[0];
        const pA = coords[anchor], pX = coords[atomIndex];
        const u = unit3([pX[0] - pA[0], pX[1] - pA[1], pX[2] - pA[2]]);
        const idealLen = (covalentRadii[elements[anchor]] ?? 0.76) + (covalentRadii[targetEl] ?? 0.85) - 0.08;
        coords[atomIndex] = [pA[0] + u[0] * idealLen, pA[1] + u[1] * idealLen, pA[2] + u[2] * idealLen];
      }
    }
  } else if (mutation.kind === 'graft') {
    const tpl = SUBSTITUENT_TEMPLATES[mutation.group];
    if (!tpl) throw new Error(`Unknown substituent "${mutation.group}".`);
    let targetH = atomIndex;
    if (elements[atomIndex] !== 'H') {
      targetH = pickExposedHydrogen(elements, coords, adj, atomIndex);
      if (targetH < 0) {
        throw new Error(`${elements[atomIndex]}${atomIndex + 1} has no bonded H to substitute.`);
      }
    }
    const anchor = findAnchorAtom(elements, coords, adj, targetH);
    if (anchor < 0) throw new Error('Could not determine anchor atom for substituent grafting.');
    mutatedAnchor = anchor;
    const pA = coords[anchor], pH = coords[targetH];
    const u = unit3([pH[0] - pA[0], pH[1] - pA[1], pH[2] - pA[2]]);
    const [, v0, w0] = orthonormalFrame(u);
    const r0 = tpl.bondLen(elements[anchor]);
    const localAtoms = tpl.build
      ? tpl.build(r0)
      : tpl.atoms.map((a, idx) => ({
        el: a.el,
        pos: idx === 0 ? [r0, 0, 0] : [r0 + (a.pos?.[0] ?? 0), a.pos?.[1] ?? 0, a.pos?.[2] ?? 0],
      }));

    // Sweep 24 torsion angles around bond axis `u` to maximize clearance from scaffold
    let bestPlaced = null;
    let bestClearance = -Infinity;
    const nAngles = localAtoms.length > 1 ? 24 : 1;
    for (let k = 0; k < nAngles; k++) {
      const phi = (2 * Math.PI * k) / nAngles;
      const cp = Math.cos(phi), sp = Math.sin(phi);
      const v = [v0[0] * cp + w0[0] * sp, v0[1] * cp + w0[1] * sp, v0[2] * cp + w0[2] * sp];
      const w = [-v0[0] * sp + w0[0] * cp, -v0[1] * sp + w0[1] * cp, -v0[2] * sp + w0[2] * cp];
      const placed = localAtoms.map((a) => ({
        el: a.el,
        pos: [
          pA[0] + a.pos[0] * u[0] + a.pos[1] * v[0] + a.pos[2] * w[0],
          pA[1] + a.pos[0] * u[1] + a.pos[1] * v[1] + a.pos[2] * w[1],
          pA[2] + a.pos[0] * u[2] + a.pos[1] * v[2] + a.pos[2] * w[2],
        ],
      }));
      let minD = Infinity;
      for (const pa of placed) {
        for (let j = 0; j < n; j++) {
          if (j === targetH || j === anchor) continue;
          const d = dist3(pa.pos, coords[j]);
          if (d < minD) minD = d;
        }
      }
      if (minD > bestClearance) {
        bestClearance = minD;
        bestPlaced = placed;
      }
    }
    removedSet.add(targetH);
    for (const a of bestPlaced) addedAtoms.push(a);
    label = `H${targetH + 1}→${tpl.label}`;
  } else if (mutation.kind === 'protonate') {
    const anchor = elements[atomIndex] === 'H' ? findAnchorAtom(elements, coords, adj, atomIndex) : atomIndex;
    if (anchor < 0) throw new Error('Select a heavy atom to protonate.');
    mutatedAnchor = anchor;
    const bondLen = Math.max(0.97, Math.min(1.38, (covalentRadii[elements[anchor]] ?? 0.72) + 0.34));
    const dir = bestOpenDirection(elements, coords, adj, anchor, bondLen);
    const pA = coords[anchor];
    addedAtoms.push({
      el: 'H',
      pos: [pA[0] + dir[0] * bondLen, pA[1] + dir[1] * bondLen, pA[2] + dir[2] * bondLen],
    });
    newCharge += 1;
    label = `+H⁺ @ ${elements[anchor]}${anchor + 1}`;
  } else if (mutation.kind === 'deprotonate') {
    let targetH = atomIndex;
    if (elements[atomIndex] !== 'H') {
      targetH = pickExposedHydrogen(elements, coords, adj, atomIndex);
      if (targetH < 0) {
        throw new Error(`${elements[atomIndex]}${atomIndex + 1} has no bonded H to deprotonate.`);
      }
    }
    const anchor = findAnchorAtom(elements, coords, adj, targetH);
    mutatedAnchor = anchor >= 0 ? anchor : 0;
    removedSet.add(targetH);
    newCharge -= 1;
    label = `−H⁺ @ H${targetH + 1}`;
  } else {
    throw new Error(`Unsupported mutation kind "${mutation.kind}".`);
  }

  if (Math.abs(newCharge) > 10) {
    throw new Error(`Resulting charge (${newCharge}) exceeds supported range [−10, +10].`);
  }

  // Assemble new structure + exact parentMap for scaffold Δq electronic ripple
  const newElements = [];
  const newCoords = [];
  const parentMap = [];
  const addedIndices = [];
  for (let i = 0; i < n; i++) {
    if (removedSet.has(i)) continue;
    newElements.push(elements[i]);
    newCoords.push(coords[i]);
    parentMap.push(i);
  }
  for (const a of addedAtoms) {
    addedIndices.push(newElements.length);
    newElements.push(a.el);
    newCoords.push(a.pos);
    parentMap.push(-1);
  }
  if (newElements.length < 2 || newElements.length > 256) {
    throw new Error(`Mutated molecule must have 2–256 atoms (got ${newElements.length}).`);
  }

  // Ensure valid spin multiplicity preserving parent's spin when parity allows
  const parentMult = Number.isInteger(structure.multiplicity)
    ? structure.multiplicity
    : defaultMultiplicity(structure.elements, parentCharge);
  let newMult = defaultMultiplicity(newElements, newCharge);
  try {
    validateMultiplicity(newElements, newCharge, parentMult, false);
    newMult = parentMult;
  } catch {
    validateMultiplicity(newElements, newCharge, newMult, false);
  }

  const formula = hillFormula(newElements);
  const minDist = minimumInteratomicDistance(newCoords);
  const baseName = String(structure.name || 'Molecule').replace(/\s*\[[^\]]+\]$/, '');
  const nextStructure = {
    id: `${structure.id || 'mol'}-mut-${Date.now().toString(36)}`,
    name: `${baseName} [${label}]`,
    formula,
    charge: newCharge,
    multiplicity: newMult,
    elements: newElements,
    coordinates: newCoords,
    source: `3D mutated (${label}) from ${structure.name || structure.id}.`,
  };

  return {
    structure: nextStructure,
    parentMap,
    removedIndices: [...removedSet],
    addedIndices,
    anchorIndex: parentMap.indexOf(mutatedAnchor),
    label,
    minDist_A: minDist,
  };
}

// Compute Δq_i = q_mutant(i) - q_parent(parentMap[i]) across all preserved scaffold atoms.
export function computeDeltaQ(parentCharges, mutantCharges, parentMap) {
  if (!Array.isArray(parentCharges) || !Array.isArray(mutantCharges) || !Array.isArray(parentMap)) {
    return null;
  }
  const n = mutantCharges.length;
  const deltaQ = new Array(n).fill(NaN);
  let maxAbs = 0;
  let sumSq = 0;
  let count = 0;
  let mostGainAtom = -1, minDq = Infinity;
  let mostDepletedAtom = -1, maxDq = -Infinity;
  for (let i = 0; i < n; i++) {
    const pIdx = parentMap[i];
    if (pIdx == null || pIdx < 0 || pIdx >= parentCharges.length) continue;
    const qp = parentCharges[pIdx];
    const qm = mutantCharges[i];
    if (!Number.isFinite(qp) || !Number.isFinite(qm)) continue;
    const dq = qm - qp;
    deltaQ[i] = dq;
    const a = Math.abs(dq);
    if (a > maxAbs) maxAbs = a;
    sumSq += dq * dq;
    count++;
    if (dq < minDq) { minDq = dq; mostGainAtom = i; }
    if (dq > maxDq) { maxDq = dq; mostDepletedAtom = i; }
  }
  return {
    deltaQ,
    maxAbs: Math.max(0.02, maxAbs),
    rawMaxAbs: maxAbs,
    rmsDeltaQ: count > 0 ? Math.sqrt(sumSq / count) : 0,
    mappedCount: count,
    mostGainAtom,
    minDeltaQ: Number.isFinite(minDq) ? minDq : 0,
    mostDepletedAtom,
    maxDeltaQ: Number.isFinite(maxDq) ? maxDq : 0,
  };
}

// Kabsch-align coordsA onto coordsB (full translation + proper rotation) and compute all-atom & heavy-atom RMSD.
export function kabschAlignAndRmsd(coordsA, coordsB, elements = null) {
  const n = Math.min(coordsA?.length ?? 0, coordsB?.length ?? 0);
  if (n < 1) return { aligned: [], rmsd: 0, heavyRmsd: 0 };
  const els = elements && elements.length === n ? elements : Array(n).fill('C');
  const hasHeavy = els.filter((e) => e !== 'H').length >= 3;
  const weightEls = hasHeavy ? els : Array(n).fill('C');

  const meanA = [0, 0, 0], meanB = [0, 0, 0];
  let wCount = 0;
  for (let i = 0; i < n; i++) {
    if (weightEls[i] === 'H') continue;
    wCount++;
    for (let k = 0; k < 3; k++) { meanA[k] += coordsA[i][k]; meanB[k] += coordsB[i][k]; }
  }
  if (!wCount) {
    for (let i = 0; i < n; i++) {
      wCount++;
      for (let k = 0; k < 3; k++) { meanA[k] += coordsA[i][k]; meanB[k] += coordsB[i][k]; }
    }
  }
  for (let k = 0; k < 3; k++) { meanA[k] /= wCount; meanB[k] /= wCount; }

  const centA = coordsA.slice(0, n).map((p) => [p[0] - meanA[0], p[1] - meanA[1], p[2] - meanA[2]]);
  const centB = coordsB.slice(0, n).map((p) => [p[0] - meanB[0], p[1] - meanB[1], p[2] - meanB[2]]);
  const rot = n >= 3 ? alignedView(centA, centB, weightEls).positions : centA;
  const aligned = rot.map((p) => [p[0] + meanB[0], p[1] + meanB[1], p[2] + meanB[2]]);

  let sqAll = 0, sqHeavy = 0, nHeavy = 0;
  for (let i = 0; i < n; i++) {
    const dx = aligned[i][0] - coordsB[i][0];
    const dy = aligned[i][1] - coordsB[i][1];
    const dz = aligned[i][2] - coordsB[i][2];
    const d2 = dx * dx + dy * dy + dz * dz;
    sqAll += d2;
    if (els[i] !== 'H') { sqHeavy += d2; nHeavy++; }
  }
  return {
    aligned,
    rmsd: Math.sqrt(sqAll / n),
    heavyRmsd: nHeavy > 0 ? Math.sqrt(sqHeavy / nHeavy) : Math.sqrt(sqAll / n),
  };
}

const NEUTRAL_VALENCE = { H: 1, B: 3, C: 4, N: 3, O: 2, F: 1, Si: 4, P: 3, S: 2, Cl: 1, Br: 1, I: 1 };
const HALIDE_SET = new Set(['F', 'Cl', 'Br', 'I']);

// Perceive Kekulé bond orders and formal charges from all-atom 3D XYZ coordinates using
// organic valence deficits (excluding dative metal bonds), hypervalent S/P & carboxylate/nitro
// recognition, and MRV backtracking matching prioritized by normalized bond shortness.
function inferBondOrdersFrom3D(elements, coordinates, adj) {
  const n = elements.length;
  const need = new Int8Array(n);
  const charges = new Int8Array(n);
  const orgAdj = Array.from({ length: n }, () => []);
  for (let i = 0; i < n; i++) {
    for (const j of adj[i]) {
      if (NEUTRAL_VALENCE[elements[j]] != null) orgAdj[i].push(j);
    }
  }
  for (let i = 0; i < n; i++) {
    const el = elements[i];
    const v = NEUTRAL_VALENCE[el];
    if (v == null) continue;
    const deg = orgAdj[i].length;
    if (HALIDE_SET.has(el) && deg === 0) {
      charges[i] = -1;
    } else if (el === 'N' && deg === 4) {
      charges[i] = 1;
    } else if (el === 'O' && deg === 3) {
      charges[i] = 1;
    } else if (el === 'B' && deg === 4) {
      charges[i] = -1;
    } else {
      need[i] = Math.max(0, v - deg);
    }
  }

  const edges = [];
  const edgeIndex = new Map();
  for (let i = 0; i < n; i++) {
    for (const j of adj[i]) {
      if (j <= i) continue;
      const d = dist3(coordinates[i], coordinates[j]);
      const rSum = (covalentRadii[elements[i]] ?? 0.76) + (covalentRadii[elements[j]] ?? 0.76);
      const idx = edges.length;
      edges.push({ i, j, d, ratio: d / Math.max(0.5, rSum), order: 1 });
      edgeIndex.set(`${i}:${j}`, idx);
    }
  }
  const getEdge = (a, b) => edges[edgeIndex.get(a < b ? `${a}:${b}` : `${b}:${a}`)];
  const byShortness = (center, list) => list.slice().sort((a, b) => (getEdge(center, a)?.ratio ?? 9) - (getEdge(center, b)?.ratio ?? 9));

  // 1. Multi-oxygen functional groups: nitro (-NO2), nitrate (NO3-), carboxylate (-COO-),
  //    hypervalent sulfur (sulfoxide/sulfone/sulfonate/sulfate), and phosphorus (P=O/phosphate).
  for (let i = 0; i < n; i++) {
    const el = elements[i];
    const deg = orgAdj[i].length;
    const termOs = orgAdj[i].filter((j) => elements[j] === 'O' && orgAdj[j].length === 1);
    if (!termOs.length) continue;

    if (el === 'N' && deg === 3 && termOs.length >= 2) {
      const sorted = byShortness(i, termOs);
      const e0 = getEdge(i, sorted[0]);
      if (e0) { e0.order = 2; need[sorted[0]] = 0; }
      charges[i] = 1;
      need[i] = 0;
      for (let k = 1; k < sorted.length; k++) {
        charges[sorted[k]] = -1;
        need[sorted[k]] = 0;
      }
    } else if (el === 'C' && deg === 3 && termOs.length === 2) {
      const sorted = byShortness(i, termOs);
      const e0 = getEdge(i, sorted[0]);
      if (e0) { e0.order = 2; need[sorted[0]] = 0; }
      charges[sorted[1]] = -1;
      need[sorted[1]] = 0;
      need[i] = 0;
    } else if (el === 'S' && (deg === 3 || deg === 4)) {
      const sorted = byShortness(i, termOs);
      const maxDoubles = deg === 4 ? 2 : 1;
      const nDoubles = Math.min(maxDoubles, sorted.length);
      for (let k = 0; k < nDoubles; k++) {
        const e = getEdge(i, sorted[k]);
        if (e) { e.order = 2; need[sorted[k]] = 0; }
      }
      for (let k = nDoubles; k < sorted.length; k++) {
        charges[sorted[k]] = -1;
        need[sorted[k]] = 0;
      }
      need[i] = 0;
    } else if (el === 'P' && deg === 4) {
      const sorted = byShortness(i, termOs);
      const e0 = getEdge(i, sorted[0]);
      if (e0) { e0.order = 2; need[sorted[0]] = 0; }
      for (let k = 1; k < sorted.length; k++) {
        charges[sorted[k]] = -1;
        need[sorted[k]] = 0;
      }
      need[i] = 0;
    }
  }

  const sortedEdges = edges.slice().sort((a, b) => a.ratio - b.ratio);

  // 2. Unambiguous triple bonds (alkynes C#C, nitriles C#N, N#N) with need >= 2 and short distance.
  for (const e of sortedEdges) {
    if (e.order !== 1) continue;
    if (need[e.i] >= 2 && need[e.j] >= 2 && e.ratio < 0.84) {
      e.order = 3;
      need[e.i] -= 2;
      need[e.j] -= 2;
    }
  }

  // 3. Unambiguous terminal double bonds (C=O, C=S, C=NH), shortest first; avoid breaking
  //    aromatic rings on phenoxides (C-O- ratio ~0.92-0.94 vs carbonyl C=O ~0.85-0.87).
  for (const e of sortedEdges) {
    if (e.order !== 1) continue;
    const termI = orgAdj[e.i].length === 1 && need[e.i] === 1;
    const termJ = orgAdj[e.j].length === 1 && need[e.j] === 1;
    if (!((termI && need[e.j] >= 1) || (termJ && need[e.i] >= 1))) continue;
    const term = termI ? e.i : e.j;
    const host = termI ? e.j : e.i;
    if ((elements[term] === 'O' || elements[term] === 'S') && elements[host] === 'C') {
      const unsatHeavyNbs = orgAdj[host].filter((nb) => nb !== term && need[nb] > 0).length;
      if (unsatHeavyNbs >= 2 && e.ratio >= 0.90) continue;
    }
    e.order = 2;
    need[e.i] = Math.max(0, need[e.i] - 1);
    need[e.j] = Math.max(0, need[e.j] - 1);
  }

  // 4. Connected components of remaining unsaturated heavy atoms -> exact Kekulé matching.
  const uAdj = Array.from({ length: n }, () => []);
  for (let ei = 0; ei < edges.length; ei++) {
    const e = edges[ei];
    if (e.order !== 1 || need[e.i] <= 0 || need[e.j] <= 0) continue;
    uAdj[e.i].push({ to: e.j, edge: e });
    uAdj[e.j].push({ to: e.i, edge: e });
  }
  for (let i = 0; i < n; i++) uAdj[i].sort((a, b) => a.edge.ratio - b.edge.ratio);

  const visited = new Uint8Array(n);
  for (let s = 0; s < n; s++) {
    if (visited[s] || need[s] <= 0 || !uAdj[s].length) continue;
    const comp = [];
    const queue = [s];
    visited[s] = 1;
    for (let q = 0; q < queue.length; q++) {
      const u = queue[q];
      comp.push(u);
      for (const { to } of uAdj[u]) {
        if (!visited[to]) { visited[to] = 1; queue.push(to); }
      }
    }

    if (comp.length <= 36) {
      // Exact backtracking with MRV (minimum remaining degree) prefers shortest bonds first.
      const rem = new Int8Array(n);
      let totalNeed = 0;
      for (const u of comp) { rem[u] = need[u]; totalNeed += need[u]; }
      const chosen = [];
      let bestChosen = [];
      let bestScore = Infinity;
      let steps = 0;
      const MAX_STEPS = 25000;

      const dfs = (score) => {
        if (++steps > MAX_STEPS) return;
        let pick = -1, bestDeg = Infinity;
        for (const u of comp) {
          if (rem[u] <= 0) continue;
          let deg = 0;
          for (const nb of uAdj[u]) if (rem[nb.to] > 0) deg++;
          if (deg < bestDeg) { bestDeg = deg; pick = u; if (deg <= 1) break; }
        }
        if (pick === -1) {
          if (chosen.length > bestChosen.length || (chosen.length === bestChosen.length && score < bestScore)) {
            bestChosen = chosen.slice();
            bestScore = score;
          }
          return;
        }
        if (bestDeg === 0) {
          // Unmatchable odd vertex (e.g., radical/ion): skip and maximize remaining matches.
          const saved = rem[pick];
          rem[pick] = 0;
          dfs(score + 10);
          rem[pick] = saved;
          return;
        }
        for (const nb of uAdj[pick]) {
          if (rem[nb.to] <= 0) continue;
          rem[pick]--;
          rem[nb.to]--;
          chosen.push(nb.edge);
          dfs(score + nb.edge.ratio);
          chosen.pop();
          rem[pick]++;
          rem[nb.to]++;
          if (bestChosen.length * 2 === totalNeed && steps > 512) return;
        }
      };
      dfs(0);
      for (const e of bestChosen) {
        if (need[e.i] > 0 && need[e.j] > 0) {
          e.order = Math.min(3, e.order + 1);
          need[e.i]--;
          need[e.j]--;
        }
      }
    } else {
      const compSet = new Set(comp);
      const compEdges = edges
        .filter((e) => e.order === 1 && compSet.has(e.i) && compSet.has(e.j))
        .sort((a, b) => a.ratio - b.ratio);
      for (const e of compEdges) {
        if (need[e.i] > 0 && need[e.j] > 0) {
          e.order = 2;
          need[e.i]--;
          need[e.j]--;
        }
      }
    }
  }

  // 5. Assign formal negative charges to residual 1-coordinate O/S (alkoxides, phenoxides, thiolates).
  for (let i = 0; i < n; i++) {
    if (need[i] === 1 && charges[i] === 0 && (elements[i] === 'O' || elements[i] === 'S') && orgAdj[i].length === 1) {
      charges[i] = -1;
      need[i] = 0;
    }
  }

  return { edges, charges };
}

// Convert a SO3LR 3D structure into an OpenChemLib 2D Molecule for CanvasEditor initialization.
export function structureToOclMolecule(OCL, structure) {
  if (!structure?.elements?.length) {
    return OCL.Molecule.fromSmiles('c1ccccc1');
  }
  if (structure.smiles) {
    try {
      const m = OCL.Molecule.fromSmiles(structure.smiles);
      if (m.getAllAtoms() > 0) {
        m.removeExplicitHydrogens();
        m.inventCoordinates();
        return m;
      }
    } catch {}
  }
  // Reconstruct graph from 3D coordinates (supports <= 120 heavy atoms cleanly)
  const { elements, coordinates } = structure;
  const n = elements.length;
  const adj = buildAdjacency(elements, coordinates);
  const { edges, charges } = inferBondOrdersFrom3D(elements, coordinates, adj);
  const mol = new OCL.Molecule(n, n * 2);
  for (let i = 0; i < n; i++) {
    const z = symbols.indexOf(elements[i]);
    mol.addAtom(z > 0 ? z : 6);
    if (charges[i]) mol.setAtomCharge(i, charges[i]);
    mol.setAtomX(i, coordinates[i][0]);
    mol.setAtomY(i, coordinates[i][1]);
  }
  for (const e of edges) {
    const b = mol.addBond(e.i, e.j);
    if (e.order > 1) mol.setBondOrder(b, e.order);
  }
  try {
    mol.removeExplicitHydrogens();
    mol.inventCoordinates();
  } catch {}
  return mol;
}

// Convert a 2D OCL.Molecule into a 3D MMFF94-pre-relaxed SO3LR structure.
export function oclMoleculeTo3D(OCL, rawMol, seed = SEED) {
  const mol = rawMol.getCompactCopy();
  if (mol.getAllAtoms() < 1) throw new Error('Draw a molecule on the 2D canvas first.');
  let charge = 0;
  let radicals = 0;
  const radD = OCL.Molecule.cAtomRadicalStateD ?? 32;
  const radT = OCL.Molecule.cAtomRadicalStateT ?? 48;
  for (let i = 0; i < mol.getAllAtoms(); i++) {
    const z = mol.getAtomicNo(i);
    if (!(z >= 1 && z <= 85)) throw new Error('Only elements H–At are supported.');
    charge += mol.getAtomCharge(i);
    const rad = mol.getAtomRadical?.(i) ?? 0;
    if (rad === radD) radicals += 1;
    else if (rad === radT) radicals += 2;
  }
  if (Math.abs(charge) > 10) throw new Error('Formal charge must be between −10 and +10.');
  const canonical = mol.toIsomericSmiles();
  mol.addImplicitHydrogens();
  const nAtoms = mol.getAllAtoms();
  if (nAtoms < 2 || nAtoms > 256) {
    throw new Error(`Sketchpad supports 2–256 atoms including hydrogens (got ${nAtoms}).`);
  }

  const conformer = new OCL.ConformerGenerator(seed).getOneConformerAsMolecule(mol);
  if (!conformer) throw new Error('Could not generate a 3D conformer from this 2D sketch.');

  // Separate disconnected fragments cleanly before MMFF94
  const count = conformer.getAllAtoms();
  const nbrs = Array.from({ length: count }, () => []);
  for (let b = 0; b < conformer.getAllBonds(); b++) {
    const i = conformer.getBondAtom(0, b), j = conformer.getBondAtom(1, b);
    nbrs[i].push(j); nbrs[j].push(i);
  }
  const seen = new Uint8Array(count), parts = [];
  for (let s = 0; s < count; s++) {
    if (seen[s]) continue;
    const part = [], stack = [s];
    seen[s] = 1;
    while (stack.length) {
      const u = stack.pop();
      part.push(u);
      for (const v of nbrs[u]) if (!seen[v]) { seen[v] = 1; stack.push(v); }
    }
    parts.push(part);
  }
  const separate = () => {
    if (parts.length <= 1) return;
    let offset = 0;
    for (const part of parts) {
      let lo = Infinity, hi = -Infinity;
      for (const i of part) { const x = conformer.getAtomX(i); if (x < lo) lo = x; if (x > hi) hi = x; }
      const shift = offset - lo;
      for (const i of part) conformer.setAtomX(i, conformer.getAtomX(i) + shift);
      offset = hi + shift + 3.5;
    }
  };
  separate();

  const backup = Array.from({ length: count }, (_, i) => [
    conformer.getAtomX(i), conformer.getAtomY(i), conformer.getAtomZ(i),
  ]);
  let mmffSucceeded = true;
  try {
    new OCL.ForceFieldMMFF94(conformer, OCL.ForceFieldMMFF94.MMFF94).minimise({ maxIts: 300 });
    for (let i = 0; i < count; i++) {
      if (!Number.isFinite(conformer.getAtomX(i)) || !Number.isFinite(conformer.getAtomY(i)) || !Number.isFinite(conformer.getAtomZ(i))) {
        throw new Error('Non-finite MMFF94 coordinates');
      }
    }
  } catch {
    mmffSucceeded = false;
    for (let i = 0; i < count; i++) {
      conformer.setAtomX(i, backup[i][0]);
      conformer.setAtomY(i, backup[i][1]);
      conformer.setAtomZ(i, backup[i][2]);
    }
  }
  separate();

  const elements = [], coordinates = [];
  for (let i = 0; i < count; i++) {
    elements.push(conformer.getAtomLabel(i));
    coordinates.push([conformer.getAtomX(i), conformer.getAtomY(i), conformer.getAtomZ(i)]);
  }
  const c0 = [0, 1, 2].map((k) => coordinates.reduce((s, p) => s + p[k], 0) / count);
  for (const p of coordinates) for (let k = 0; k < 3; k++) p[k] = Math.round((p[k] - c0[k]) * 1e6) / 1e6;

  const baseMult = defaultMultiplicity(elements, charge);
  const maxMult = baseMult === 2 ? 10 : 11;
  const multiplicity = radicals > 0 && ((radicals + 1 - baseMult) & 1) === 0
    ? Math.min(maxMult, radicals + 1)
    : baseMult;
  const formula = hillFormula(elements);

  return {
    structure: {
      id: 'sketch-' + Date.now().toString(36),
      name: canonical.length <= 28 ? canonical : '2D Sketched molecule',
      formula,
      charge,
      multiplicity,
      elements,
      coordinates,
      smiles: canonical,
      source: `2D Quantum Sketchpad (${canonical}) · ${mmffSucceeded ? 'MMFF94 pre-relaxed' : 'ConformerGenerator'} → SO3LR.`,
    },
    mmffCoords: coordinates.map((p) => [...p]),
    mmffSucceeded,
    smiles: canonical,
  };
}

// Compute quick mutation menu items available for a clicked atom.
export function availableMutations(structure, atomIndex) {
  if (!structure?.elements?.length || structure.cell || atomIndex == null || atomIndex < 0 || atomIndex >= structure.elements.length) {
    return { swaps: [], grafts: [], canProtonate: false, canDeprotonate: false };
  }
  const el = structure.elements[atomIndex];
  const adj = buildAdjacency(structure.elements, structure.coordinates);
  const hasBondedH = el === 'H' || (adj[atomIndex] || []).some((j) => structure.elements[j] === 'H');
  const swaps = (ELEMENT_SWAPS[el] || []).map((targetElement) => ({
    kind: 'swap',
    targetElement,
    label: `${el}→${targetElement}`,
  }));
  const grafts = hasBondedH
    ? Object.entries(SUBSTITUENT_TEMPLATES).map(([group, info]) => ({
        kind: 'graft',
        group,
        label: info.label,
        title: `Graft ${info.name} (${info.label})`,
      }))
    : [];
  const canProtonate = el !== 'H' || (adj[atomIndex]?.length ?? 0) > 0;
  const canDeprotonate = hasBondedH;
  return {
    element: el,
    elementName: elementName(el),
    swaps,
    grafts,
    canProtonate,
    canDeprotonate,
  };
}
