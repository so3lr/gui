// 1D Potential Energy Surface (PES) / Torsion scans (distance, angle, dihedral) with warm-started
// constrained L-BFGS, plus fast damped neural sculpting for outside-MD interactive dragging.
import { symbols, covalentRadii, isCovalentBond, validateMultiplicity } from './atomic-data.mjs';

export const EV_TO_KCAL_MOL = 23.06054783061903;
const E_ANG_TO_DEBYE = 4.803204712570263;
const DEG = 180 / Math.PI;
const RAD = Math.PI / 180;
const BACKENDS = {
  webgpu: 'SO3LR WebGPU kernels (GPU)',
  kernels: 'so3lr CPU-engine kernels (WebAssembly)',
};

function triples(v) {
  const n = v.length / 3;
  const out = new Array(n);
  for (let i = 0; i < n; i++) out[i] = [v[3 * i], v[3 * i + 1], v[3 * i + 2]];
  return out;
}

function dot(a, b) {
  let s = 0;
  for (let i = 0; i < a.length; i++) s += a[i] * b[i];
  return s;
}

function maxNorm(x) {
  let m = 0;
  for (let i = 0; i < x.length; i += 3) {
    const n = Math.hypot(x[i], x[i + 1], x[i + 2]);
    if (n > m) m = n;
  }
  return m;
}

let macrotaskYield = null;
function yieldMacrotask() {
  if (!macrotaskYield) {
    if (typeof MessageChannel === 'function') {
      const ch = new MessageChannel();
      const queue = [];
      ch.port1.onmessage = () => { queue.shift()?.(); };
      macrotaskYield = () => new Promise((r) => { queue.push(r); ch.port2.postMessage(0); });
    } else {
      macrotaskYield = () => new Promise((r) => setTimeout(r, 0));
    }
  }
  return macrotaskYield();
}

// Covalent bond graph using the exact Cordero radii & bond thresholds of atomic-data.mjs / renderer.mjs.
export function buildAdjacency(elements, coords) {
  const n = elements.length;
  const adj = Array.from({ length: n }, () => []);
  const rad = elements.map((el) => covalentRadii[el] ?? 0.88);
  for (let i = 0; i < n; i++) {
    const pi = coords[i], ri = rad[i], ei = elements[i];
    for (let j = i + 1; j < n; j++) {
      const pj = coords[j];
      const dx = pi[0] - pj[0], dy = pi[1] - pj[1], dz = pi[2] - pj[2];
      const d2 = dx * dx + dy * dy + dz * dz;
      if (isCovalentBond(ei, elements[j], d2, ri, rad[j])) {
        adj[i].push(j);
        adj[j].push(i);
      }
    }
  }
  return adj;
}

// BFS starting at `fromAtom` without traversing direct edge `(fromAtom, blockedAtom)`.
// If `blockedAtom` is still reached, the edge lies inside a ring/cycle.
export function partitionSubtree(adj, fromAtom, blockedAtom) {
  const visited = new Set([fromAtom]);
  const queue = [fromAtom];
  let hitsBlocked = false;
  for (let q = 0; q < queue.length; q++) {
    const u = queue[q];
    for (const v of adj[u]) {
      if (u === fromAtom && v === blockedAtom) continue;
      if (v === blockedAtom) {
        hitsBlocked = true;
        continue;
      }
      if (!visited.has(v)) {
        visited.add(v);
        queue.push(v);
      }
    }
  }
  return { members: queue, visited, hitsBlocked };
}

function adjacencyFromLinks(n, links) {
  if (!Array.isArray(links)) return null;
  let isAdjList = links.length === n;
  if (isAdjList) {
    for (let u = 0; u < n; u++) {
      const row = links[u];
      if (!Array.isArray(row)) { isAdjList = false; break; }
      for (const v of row) {
        if (!Number.isInteger(v) || v < 0 || v >= n || v === u || !links[v]?.includes(u)) {
          isAdjList = false;
          break;
        }
      }
      if (!isAdjList) break;
    }
  }
  if (isAdjList) return links;
  const adj = Array.from({ length: n }, () => []);
  for (const edge of links) {
    if (!Array.isArray(edge) || edge.length < 2) continue;
    const u = edge[0], v = edge[1];
    if (!Number.isInteger(u) || !Number.isInteger(v) || u === v || u < 0 || v < 0 || u >= n || v >= n) continue;
    if (!adj[u].includes(v)) adj[u].push(v);
    if (!adj[v].includes(u)) adj[v].push(u);
  }
  return adj;
}

// Pick a canonical, scannable (non-ring) central rotatable 4-atom dihedral `[i, j, k, l]`
// for an isolated small/medium molecule (4 <= N <= 100), or `null` if none exists.
export function findDefaultDihedral(elements, coords, links = null) {
  if (!Array.isArray(elements) || !Array.isArray(coords)) return null;
  const n = elements.length;
  if (n < 4 || n > 100 || coords.length !== n) return null;

  let heavyCount = 0;
  for (let a = 0; a < n; a++) {
    if (elements[a] !== 'H') heavyCount++;
  }
  if (heavyCount < 2) return null;

  const adj = links ? adjacencyFromLinks(n, links) : buildAdjacency(elements, coords);
  if (!adj) return null;

  const heavyDeg = adj.map((nbrs) => {
    let c = 0;
    for (const a of nbrs) if (elements[a] !== 'H') c++;
    return c;
  });

  const isNearCollinear = (a, center, other) => {
    const pa = coords[a], pc = coords[center], po = coords[other];
    const ux = pa[0] - pc[0], uy = pa[1] - pc[1], uz = pa[2] - pc[2];
    const vx = po[0] - pc[0], vy = po[1] - pc[1], vz = po[2] - pc[2];
    const ru = Math.hypot(ux, uy, uz), rv = Math.hypot(vx, vy, vz);
    if (!(ru > 1e-6) || !(rv > 1e-6)) return true;
    const cosTheta = (ux * vx + uy * vy + uz * vz) / (ru * rv);
    return Math.abs(cosTheta) > 0.966; // reject < 15° or > 165° (singular dihedral)
  };

  const pickNeighbor = (center, blocked) => {
    let best = -1;
    let bestScore = null;
    for (const a of adj[center]) {
      if (a === blocked || isNearCollinear(a, center, blocked)) continue;
      const isHeavy = elements[a] !== 'H' ? 1 : 0;
      const sub = isHeavy ? partitionSubtree(adj, a, center) : null;
      const branch = isHeavy ? (sub.hitsBlocked ? n : sub.visited.size) : 0;
      const hDeg = isHeavy ? heavyDeg[a] : 0;
      const score = [isHeavy, branch, hDeg, -a];
      if (!bestScore || compareTuples(score, bestScore) > 0) {
        best = a;
        bestScore = score;
      }
    }
    return best >= 0 ? best : null;
  };

  let bestAtoms = null;
  let bestBondScore = null;

  for (let j = 0; j < n; j++) {
    if (elements[j] === 'H' || adj[j].length < 2) continue;
    for (const k of adj[j]) {
      if (k <= j || elements[k] === 'H' || adj[k].length < 2) continue;

      // Skip likely double/triple bonds (short distance between low-coordination atoms).
      const pj = coords[j], pk = coords[k];
      const d = Math.hypot(pj[0] - pk[0], pj[1] - pk[1], pj[2] - pk[2]);
      const rSum = (covalentRadii[elements[j]] ?? 0.88) + (covalentRadii[elements[k]] ?? 0.88);
      if (d < 0.90 * rSum && adj[j].length <= 3 && adj[k].length <= 3) continue;

      const partK = partitionSubtree(adj, k, j);
      if (partK.hitsBlocked) continue;
      const partJ = partitionSubtree(adj, j, k);
      if (partJ.hitsBlocked) continue;

      let heavyJ = 0, heavyK = 0;
      for (const a of partJ.members) if (elements[a] !== 'H') heavyJ++;
      for (const a of partK.members) if (elements[a] !== 'H') heavyK++;
      const minHeavy = Math.min(heavyJ, heavyK);

      // For molecules with >= 4 heavy atoms, require a true conformational heavy-atom torsion
      // (both sides >= 2 heavy atoms), avoiding terminal -NH2/-CH3/-OH stubs on rigid aromatics.
      if (heavyCount >= 4 && minHeavy < 2) continue;

      const i = pickNeighbor(j, k);
      const l = pickNeighbor(k, j);
      if (i == null || l == null) continue;
      if (i === l || partK.visited.has(i) || !partK.visited.has(l)) continue;

      const minSide = Math.min(partJ.visited.size, partK.visited.size);
      const bothHeavyEnds = elements[i] !== 'H' && elements[l] !== 'H' ? 1 : 0;
      const bondScore = [minSide, minHeavy, bothHeavyEnds, -j, -k];
      if (!bestBondScore || compareTuples(bondScore, bestBondScore) > 0) {
        bestBondScore = bondScore;
        bestAtoms = [i, j, k, l];
      }
    }
  }

  return bestAtoms;
}

function compareTuples(a, b) {
  for (let i = 0; i < a.length; i++) {
    if (a[i] !== b[i]) return a[i] - b[i];
  }
  return 0;
}

// Wrap angle difference into (-pi, pi].
export function wrapRad(delta) {
  return Math.atan2(Math.sin(delta), Math.cos(delta));
}

// Exact distance r = |r_j - r_i| and analytical Cartesian gradients dr/dr_i, dr/dr_j.
export function distanceWithGradient(x, i, j) {
  const oi = 3 * i, oj = 3 * j;
  const dx = x[oj] - x[oi], dy = x[oj + 1] - x[oi + 1], dz = x[oj + 2] - x[oi + 2];
  const r = Math.hypot(dx, dy, dz);
  if (!(r > 1e-12)) return { value: 0, grad: [[i, 0, 0, 0], [j, 0, 0, 0]] };
  const ux = dx / r, uy = dy / r, uz = dz / r;
  return {
    value: r,
    grad: [
      [i, -ux, -uy, -uz],
      [j, ux, uy, uz],
    ],
  };
}

// Exact bond angle theta = angle(i-j-k) in radians and analytical gradients dtheta/dr_{i,j,k}.
export function angleWithGradient(x, i, j, k) {
  const oi = 3 * i, oj = 3 * j, ok = 3 * k;
  const ux = x[oi] - x[oj], uy = x[oi + 1] - x[oj + 1], uz = x[oi + 2] - x[oj + 2];
  const vx = x[ok] - x[oj], vy = x[ok + 1] - x[oj + 1], vz = x[ok + 2] - x[oj + 2];
  const ru = Math.hypot(ux, uy, uz), rv = Math.hypot(vx, vy, vz);
  if (!(ru > 1e-12) || !(rv > 1e-12)) {
    return { value: 0, deg: 0, grad: [[i, 0, 0, 0], [j, 0, 0, 0], [k, 0, 0, 0]] };
  }
  const uhx = ux / ru, uhy = uy / ru, uhz = uz / ru;
  const vhx = vx / rv, vhy = vy / rv, vhz = vz / rv;
  const c = Math.max(-1 + 1e-12, Math.min(1 - 1e-12, uhx * vhx + uhy * vhy + uhz * vhz));
  const s = Math.sqrt(Math.max(1e-12, 1 - c * c));
  const invUs = 1 / (ru * s), invVs = 1 / (rv * s);
  const gix = (c * uhx - vhx) * invUs, giy = (c * uhy - vhy) * invUs, giz = (c * uhz - vhz) * invUs;
  const gkx = (c * vhx - uhx) * invVs, gky = (c * vhy - uhy) * invVs, gkz = (c * vhz - uhz) * invVs;
  const theta = Math.acos(c);
  return {
    value: theta,
    deg: theta * DEG,
    grad: [
      [i, gix, giy, giz],
      [j, -(gix + gkx), -(giy + gky), -(giz + gkz)],
      [k, gkx, gky, gkz],
    ],
  };
}

// Exact IUPAC dihedral angle phi(i-j-k-l) in (-pi, pi] matching renderer.mjs convention,
// with Blondel & Karplus (1996) singularity-free analytical Cartesian gradients dphi/dr_{i,j,k,l}.
// Convention: b0 = r_i - r_j, u = r_k - r_j, b1 = u / |u|, b2 = r_l - r_k;
// v = b0 - (b0.b1)b1, w = b2 - (b2.b1)b1, phi = atan2((b1 x v).w, v.w).
export function dihedralWithGradient(x, i, j, k, l) {
  const oi = 3 * i, oj = 3 * j, ok = 3 * k, ol = 3 * l;
  const b0x = x[oi] - x[oj], b0y = x[oi + 1] - x[oj + 1], b0z = x[oi + 2] - x[oj + 2];
  const ux = x[ok] - x[oj], uy = x[ok + 1] - x[oj + 1], uz = x[ok + 2] - x[oj + 2];
  const b2x = x[ol] - x[ok], b2y = x[ol + 1] - x[ok + 1], b2z = x[ol + 2] - x[ok + 2];

  const u2 = ux * ux + uy * uy + uz * uz;
  const uLen = Math.sqrt(u2);
  if (!(uLen > 1e-12)) {
    return { value: 0, deg: 0, grad: [[i, 0, 0, 0], [j, 0, 0, 0], [k, 0, 0, 0], [l, 0, 0, 0]] };
  }
  const b1x = ux / uLen, b1y = uy / uLen, b1z = uz / uLen;

  // m = b0 x u, n = b2 x u
  const mx = b0y * uz - b0z * uy, my = b0z * ux - b0x * uz, mz = b0x * uy - b0y * ux;
  const nx = b2y * uz - b2z * uy, ny = b2z * ux - b2x * uz, nz = b2x * uy - b2y * ux;
  const m2 = mx * mx + my * my + mz * mz;
  const n2 = nx * nx + ny * ny + nz * nz;

  // Value via exact renderer formula: v = b0 - (b0.b1)b1, w = b2 - (b2.b1)b1
  const b0u = b0x * ux + b0y * uy + b0z * uz;
  const b2u = b2x * ux + b2y * uy + b2z * uz;
  const a = b0u / u2;
  const c = b2u / u2;
  const vx = b0x - a * ux, vy = b0y - a * uy, vz = b0z - a * uz;
  const wx = b2x - c * ux, wy = b2y - c * uy, wz = b2z - c * uz;
  const cx = b1y * vz - b1z * vy, cy = b1z * vx - b1x * vz, cz = b1x * vy - b1y * vx;
  const phi = Math.atan2(cx * wx + cy * wy + cz * wz, vx * wx + vy * wy + vz * wz);

  if (!(m2 > 1e-14) || !(n2 > 1e-14)) {
    return { value: phi, deg: phi * DEG, grad: [[i, 0, 0, 0], [j, 0, 0, 0], [k, 0, 0, 0], [l, 0, 0, 0]] };
  }
  const giScale = uLen / m2;
  const glScale = -uLen / n2;
  const gix = giScale * mx, giy = giScale * my, giz = giScale * mz;
  const glx = glScale * nx, gly = glScale * ny, glz = glScale * nz;
  const gjx = (a - 1) * gix + c * glx;
  const gjy = (a - 1) * giy + c * gly;
  const gjz = (a - 1) * giz + c * glz;
  const gkx = -a * gix - (c + 1) * glx;
  const gky = -a * giy - (c + 1) * gly;
  const gkz = -a * giz - (c + 1) * glz;
  return {
    value: phi,
    deg: phi * DEG,
    grad: [
      [i, gix, giy, giz],
      [j, gjx, gjy, gjz],
      [k, gkx, gky, gkz],
      [l, glx, gly, glz],
    ],
  };
}

export function rotateAtoms(x, indices, origin, axis, radians) {
  if (!radians || !indices.length) return;
  const axLen = Math.hypot(axis[0], axis[1], axis[2]);
  if (!(axLen > 1e-12)) return;
  const ux = axis[0] / axLen, uy = axis[1] / axLen, uz = axis[2] / axLen;
  const cosA = Math.cos(radians), sinA = Math.sin(radians), oneMC = 1 - cosA;
  const ox = origin[0], oy = origin[1], oz = origin[2];
  for (const idx of indices) {
    const o = 3 * idx;
    const px = x[o] - ox, py = x[o + 1] - oy, pz = x[o + 2] - oz;
    const d = ux * px + uy * py + uz * pz;
    const cx = uy * pz - uz * py, cy = uz * px - ux * pz, cz = ux * py - uy * px;
    x[o] = ox + px * cosA + cx * sinA + ux * d * oneMC;
    x[o + 1] = oy + py * cosA + cy * sinA + uy * d * oneMC;
    x[o + 2] = oz + pz * cosA + cz * sinA + uz * d * oneMC;
  }
}

export function translateAtoms(x, indices, delta) {
  const [dx, dy, dz] = delta;
  for (const idx of indices) {
    const o = 3 * idx;
    x[o] += dx;
    x[o + 1] += dy;
    x[o + 2] += dz;
  }
}

function hasCloseOverlap(x, minDist = 0.48) {
  const min2 = minDist * minDist;
  for (let i = 0; i < x.length; i += 3) {
    for (let j = i + 3; j < x.length; j += 3) {
      const dx = x[i] - x[j], dy = x[i + 1] - x[j + 1], dz = x[i + 2] - x[j + 2];
      if (dx * dx + dy * dy + dz * dz < min2) return true;
    }
  }
  return false;
}

// Constrained L-BFGS with Barzilai-Borwein diagonal scaling and strict descent guard.
// `addBias(x, totalForces)` adds restraint forces (-dV_bias/dx) in place onto totalForces.
async function constrainedLbfgs(evaluate, x, addBias, {
  maxSteps = 45,
  fmax = 0.03,
  maxAtomStep = 0.12,
  timeBudgetMs = Infinity,
  minSteps = 1,
  checkCancel = null,
  initState = null,
} = {}) {
  const started = performance.now();
  const n3 = x.length;
  let state = initState?.forces?.length === n3 && Number.isFinite(initState.energy)
    ? initState
    : await evaluate(x);
  let evals = state === initState ? 0 : 1;
  let totalF = Float64Array.from(state.forces);
  addBias?.(x, totalF);
  let fmaxVal = maxNorm(totalF);
  const pack = () => ({
    energy: state.energy,
    forces: state.forces,
    partial_charges: state.partial_charges ?? null,
    hirshfeld_ratios: state.hirshfeld_ratios ?? null,
    energy_components: state.energy_components ?? null,
    totalFmax: fmaxVal,
    evals,
    converged: fmaxVal <= fmax,
  });
  if (maxSteps <= 0 || fmaxVal <= fmax) return pack();

  const history = [];
  let prevF = null;
  let prevDisp = null;
  const trial = new Float64Array(n3);

  for (let iter = 0; iter < maxSteps; iter++) {
    if (checkCancel) checkCancel();
    if (iter >= minSteps && performance.now() - started >= timeBudgetMs) break;

    let h0 = 1 / 120;
    if (prevF && prevDisp) {
      const y = new Float64Array(n3);
      for (let i = 0; i < n3; i++) y[i] = prevF[i] - totalF[i];
      const sy = dot(prevDisp, y);
      const yy = dot(y, y);
      if (sy > 1e-12 && yy > 1e-18) {
        history.push({ s: prevDisp, y, rho: 1 / sy });
        if (history.length > 16) history.shift();
        h0 = Math.max(1 / 600, Math.min(1 / 30, sy / yy));
      } else {
        history.length = 0;
      }
    }

    const q = Float64Array.from(totalF);
    const alphas = new Float64Array(history.length);
    for (let i = history.length - 1; i >= 0; i--) {
      const pair = history[i];
      const a = dot(pair.s, q) * pair.rho;
      alphas[i] = a;
      for (let k = 0; k < n3; k++) q[k] -= a * pair.y[k];
    }
    for (let k = 0; k < n3; k++) q[k] *= h0;
    for (let i = 0; i < history.length; i++) {
      const pair = history[i];
      const b = dot(pair.y, q) * pair.rho;
      const c = alphas[i] - b;
      for (let k = 0; k < n3; k++) q[k] += c * pair.s[k];
    }

    // Strict descent guard: if L-BFGS points uphill, reset history and use damped steepest descent.
    if (dot(q, totalF) <= 0) {
      history.length = 0;
      for (let k = 0; k < n3; k++) q[k] = totalF[k] / 120;
    }

    const stepNorm = maxNorm(q);
    if (!(stepNorm > 1e-15)) break;
    let scale = Math.min(1, maxAtomStep / stepNorm);

    // Prevent catastrophic atom overlaps on steep steps (halve step if needed).
    for (let tries = 0; tries < 4; tries++) {
      for (let k = 0; k < n3; k++) trial[k] = x[k] + q[k] * scale;
      if (!hasCloseOverlap(trial, 0.45)) break;
      scale *= 0.5;
    }

    const disp = new Float64Array(n3);
    for (let k = 0; k < n3; k++) {
      disp[k] = q[k] * scale;
      x[k] += disp[k];
    }

    prevF = totalF;
    prevDisp = disp;
    state = await evaluate(x);
    evals++;
    totalF = Float64Array.from(state.forces);
    addBias?.(x, totalF);
    fmaxVal = maxNorm(totalF);
    if (fmaxVal <= fmax) break;
  }

  return pack();
}

// Fast damped neural sculpting step outside MD: pulls `atom` smoothly toward `target` while
// softly anchoring the farthest heavy atom(s) so the molecule deforms naturally under SO3LR.
export function pickSculptAnchors(elements, coords, draggedAtom) {
  const n = elements.length;
  if (n <= 1) return [];
  const p0 = coords[draggedAtom];
  const heavy = [];
  const all = [];
  for (let i = 0; i < n; i++) {
    if (i === draggedAtom) continue;
    const p = coords[i];
    const d2 = (p[0] - p0[0]) ** 2 + (p[1] - p0[1]) ** 2 + (p[2] - p0[2]) ** 2;
    all.push([i, d2]);
    if (elements[i] !== 'H') heavy.push([i, d2]);
  }
  const pool = heavy.length ? heavy : all;
  pool.sort((a, b) => b[1] - a[1]);
  const count = n <= 4 ? 1 : Math.min(3, Math.max(1, Math.floor(pool.length / 4)));
  return pool.slice(0, count).map(([idx]) => idx);
}

export async function sculptStep(evaluate, x, {
  atom,
  target,
  anchors = [],
  anchorCoords = [],
  kPull = 32.0,
  fmaxPull = 50.0,
  kAnchor = 0.4,
  fmaxAnchor = 5.0,
  maxSteps = 8,
  maxAtomStep = 0.22,
  timeBudgetMs = 42,
  initState = null,
} = {}) {
  let lastFpull = 0;
  const addBias = (pos, forces) => {
    const o = 3 * atom;
    const dx = target[0] - pos[o], dy = target[1] - pos[o + 1], dz = target[2] - pos[o + 2];
    let fx = kPull * dx, fy = kPull * dy, fz = kPull * dz;
    const fmag = Math.hypot(fx, fy, fz);
    if (fmag > fmaxPull && fmag > 0) {
      const s = fmaxPull / fmag;
      fx *= s; fy *= s; fz *= s;
      lastFpull = fmaxPull;
    } else {
      lastFpull = fmag;
    }
    forces[o] += fx;
    forces[o + 1] += fy;
    forces[o + 2] += fz;

    for (let idx = 0; idx < anchors.length; idx++) {
      const j = anchors[idx];
      const ac = anchorCoords[idx];
      if (j === atom || !ac) continue;
      const oj = 3 * j;
      let ax = kAnchor * (ac[0] - pos[oj]);
      let ay = kAnchor * (ac[1] - pos[oj + 1]);
      let az = kAnchor * (ac[2] - pos[oj + 2]);
      const amag = Math.hypot(ax, ay, az);
      if (amag > fmaxAnchor && amag > 0) {
        const s = fmaxAnchor / amag;
        ax *= s; ay *= s; az *= s;
      }
      forces[oj] += ax;
      forces[oj + 1] += ay;
      forces[oj + 2] += az;
    }
  };

  const out = await constrainedLbfgs(evaluate, x, addBias, {
    maxSteps,
    fmax: 0.04,
    maxAtomStep,
    timeBudgetMs,
    minSteps: 2,
    initState,
  });
  return { ...out, fpull_eV_A: lastFpull };
}

// 1D Potential Energy Surface / Torsion Scan for 2 (distance), 3 (angle), or 4 (dihedral) atoms.
export async function runPesScan(structure, config, onProgress, control) {
  if (structure.cell || structure.periodic || structure.pbc?.some(Boolean)) {
    throw Error('1D PES scans support isolated gas-phase molecules (non-periodic).');
  }
  const [{ atomLimits, validate }, { createForceEvaluator }] = await Promise.all([
    import('./chemistry.mjs'),
    import('./browser-force.mjs'),
  ]);
  const charge = config.charge ?? structure.charge ?? 0;
  validate({ ...structure, charge }, atomLimits.gpu);
  validateMultiplicity(structure.elements, charge, config.multiplicity ?? 1, false);

  const atoms = config.atoms;
  if (!Array.isArray(atoms) || atoms.length < 2 || atoms.length > 4) {
    throw Error('Select 2 (distance), 3 (angle), or 4 (dihedral) atoms to scan.');
  }
  const n = structure.elements.length;
  if (new Set(atoms).size !== atoms.length || atoms.some((i) => !Number.isInteger(i) || i < 0 || i >= n)) {
    throw Error('Selected scan atoms must be distinct valid atom indices.');
  }

  const relaxed = config.relaxed !== false;
  const points = Math.max(6, Math.min(72, Math.round(config.points ?? 24)));
  const maxOptSteps = Math.max(10, Math.min(120, Math.round(config.maxOptSteps ?? 60)));
  const fmax = Number.isFinite(config.fmax) ? config.fmax : 0.03;
  const kRestraint = Number.isFinite(config.kRestraint) ? config.kRestraint : 150.0;

  const elements = structure.elements;
  const coords0 = structure.coordinates;
  const x0 = Float64Array.from(coords0.flat());
  const adj = buildAdjacency(elements, coords0);
  const shortLabel = atoms.map((i) => elements[i] + (i + 1)).join('–');

  let kind, label, axisLabel, unit;
  let targetValues = [];
  let startIdx = 0;
  let applyStep = null;
  let makeBias = null;
  let measureActual = null;
  let closePeriodic = false;

  if (atoms.length === 4) {
    const [i, j, k, l] = atoms;
    const part = partitionSubtree(adj, k, j);
    if (part.hitsBlocked) {
      throw Error(`Bond ${elements[j]}${j + 1}–${elements[k]}${k + 1} is part of a ring and cannot be rotated as a 1D torsion.`);
    }
    if (part.visited.has(i) || !part.visited.has(l)) {
      throw Error(`Atoms ${shortLabel} do not partition cleanly across bond ${elements[j]}${j + 1}–${elements[k]}${k + 1}.`);
    }
    kind = 'dihedral';
    label = `${shortLabel} dihedral`;
    axisLabel = 'Dihedral angle φ';
    unit = '°';
    closePeriodic = true;
    const stepDeg = 360 / points;
    for (let m = 0; m < points; m++) targetValues.push(Number((m * stepDeg).toFixed(4)));
    const initPhiDeg = ((dihedralWithGradient(x0, i, j, k, l).deg % 360) + 360) % 360;
    startIdx = Math.round(initPhiDeg / stepDeg) % points;

    const rotMembers = part.members;
    applyStep = (x, targetDeg) => {
      const cur = dihedralWithGradient(x, i, j, k, l).value;
      const dPhi = wrapRad(targetDeg * RAD - cur);
      const ox = x[3 * j], oy = x[3 * j + 1], oz = x[3 * j + 2];
      const ax = [x[3 * k] - ox, x[3 * k + 1] - oy, x[3 * k + 2] - oz];
      rotateAtoms(x, rotMembers, [ox, oy, oz], ax, dPhi);
    };
    makeBias = (targetDeg) => {
      const targetRad = targetDeg * RAD;
      return (pos, forces) => {
        const { value, grad } = dihedralWithGradient(pos, i, j, k, l);
        const diff = wrapRad(value - targetRad);
        const coeff = -kRestraint * diff;
        for (const [idx, gx, gy, gz] of grad) {
          const o = 3 * idx;
          forces[o] += coeff * gx;
          forces[o + 1] += coeff * gy;
          forces[o + 2] += coeff * gz;
        }
      };
    };
    measureActual = (pos) => ((dihedralWithGradient(pos, i, j, k, l).deg % 360) + 360) % 360;
  } else if (atoms.length === 2) {
    const [i, j] = atoms;
    const r0 = distanceWithGradient(x0, i, j).value;
    if (!(r0 > 0.2)) throw Error('Selected atoms are too close for a distance scan.');
    const part = partitionSubtree(adj, j, i);
    const moveMembers = part.hitsBlocked ? null : part.members;
    kind = 'distance';
    label = `${shortLabel} distance`;
    axisLabel = 'Distance r';
    unit = 'Å';
    const rMin = Math.max(0.55, 0.85 * r0);
    const rMax = r0 + 3.0;
    for (let m = 0; m < points; m++) {
      targetValues.push(Number((rMin + (m / (points - 1)) * (rMax - rMin)).toFixed(4)));
    }
    startIdx = targetValues.reduce((best, v, idx) => (Math.abs(v - r0) < Math.abs(targetValues[best] - r0) ? idx : best), 0);

    applyStep = (x, targetR) => {
      const oi = 3 * i, oj = 3 * j;
      const dx = x[oj] - x[oi], dy = x[oj + 1] - x[oi + 1], dz = x[oj + 2] - x[oi + 2];
      const r = Math.hypot(dx, dy, dz) || 1;
      const dr = targetR - r;
      const ux = dx / r, uy = dy / r, uz = dz / r;
      if (moveMembers) {
        translateAtoms(x, moveMembers, [dr * ux, dr * uy, dr * uz]);
      } else {
        const h = 0.5 * dr;
        x[oi] -= h * ux; x[oi + 1] -= h * uy; x[oi + 2] -= h * uz;
        x[oj] += h * ux; x[oj + 1] += h * uy; x[oj + 2] += h * uz;
      }
    };
    makeBias = (targetR) => (pos, forces) => {
      const { value, grad } = distanceWithGradient(pos, i, j);
      const coeff = -kRestraint * (value - targetR);
      for (const [idx, gx, gy, gz] of grad) {
        const o = 3 * idx;
        forces[o] += coeff * gx;
        forces[o + 1] += coeff * gy;
        forces[o + 2] += coeff * gz;
      }
    };
    measureActual = (pos) => distanceWithGradient(pos, i, j).value;
  } else {
    const [i, j, k] = atoms;
    const theta0Deg = angleWithGradient(x0, i, j, k).deg;
    const part = partitionSubtree(adj, k, j);
    const rotMembers = !part.hitsBlocked && !part.visited.has(i) ? part.members : [k];
    kind = 'angle';
    label = `${shortLabel} angle`;
    axisLabel = 'Bond angle θ';
    unit = '°';
    let tMin = Math.max(15, theta0Deg - 40);
    let tMax = Math.min(175, theta0Deg + 40);
    if (tMax - tMin < 20) {
      tMin = Math.max(15, tMax - 40);
      tMax = Math.min(175, tMin + 40);
    }
    for (let m = 0; m < points; m++) {
      targetValues.push(Number((tMin + (m / (points - 1)) * (tMax - tMin)).toFixed(4)));
    }
    startIdx = targetValues.reduce((best, v, idx) => (Math.abs(v - theta0Deg) < Math.abs(targetValues[best] - theta0Deg) ? idx : best), 0);

    applyStep = (x, targetDeg) => {
      const cur = angleWithGradient(x, i, j, k).value;
      const dTheta = targetDeg * RAD - cur;
      const oi = 3 * i, oj = 3 * j, ok = 3 * k;
      const ux = x[oi] - x[oj], uy = x[oi + 1] - x[oj + 1], uz = x[oi + 2] - x[oj + 2];
      const vx = x[ok] - x[oj], vy = x[ok + 1] - x[oj + 1], vz = x[ok + 2] - x[oj + 2];
      let nx = uy * vz - uz * vy, ny = uz * vx - ux * vz, nz = ux * vy - uy * vx;
      if (Math.hypot(nx, ny, nz) < 1e-8) {
        const ref = Math.abs(ux) < 0.9 * (Math.hypot(ux, uy, uz) || 1) ? [1, 0, 0] : [0, 1, 0];
        nx = uy * ref[2] - uz * ref[1];
        ny = uz * ref[0] - ux * ref[2];
        nz = ux * ref[1] - uy * ref[0];
      }
      rotateAtoms(x, rotMembers, [x[oj], x[oj + 1], x[oj + 2]], [nx, ny, nz], dTheta);
    };
    makeBias = (targetDeg) => {
      const targetRad = targetDeg * RAD;
      return (pos, forces) => {
        const { value, grad } = angleWithGradient(pos, i, j, k);
        const coeff = -kRestraint * (value - targetRad);
        for (const [idx, gx, gy, gz] of grad) {
          const o = 3 * idx;
          forces[o] += coeff * gx;
          forces[o + 1] += coeff * gy;
          forces[o + 2] += coeff * gz;
        }
      };
    };
    measureActual = (pos) => angleWithGradient(pos, i, j, k).deg;
  }

  const z = elements.map((el) => symbols.indexOf(el));
  const forces = createForceEvaluator(config.model, z, charge, {
    engine: config.engine,
    multiplicity: config.multiplicity,
    task: 'energy',
  });
  const evaluate = async (positions) => {
    const out = await forces(positions);
    if (z.length > atomLimits.browser && out.engine !== 'webgpu') {
      throw Error('Structures over 256 atoms require WebGPU.');
    }
    return out;
  };
  evaluate.free = forces.free;

  const checkCancel = () => {
    if (control?.isCancelled?.()) throw Object.assign(Error('Scan cancelled.'), { cancelled: true });
  };

  // Build bidirectional warm-start walk order starting at `startIdx`.
  const walkPlan = []; // { idx, fromIdx }
  if (closePeriodic) {
    const half = Math.floor(points / 2);
    walkPlan.push({ idx: startIdx, fromIdx: -1 });
    for (let s = 1; s <= half; s++) {
      walkPlan.push({ idx: (startIdx + s) % points, fromIdx: (startIdx + s - 1) % points });
    }
    for (let s = 1; s < points - half; s++) {
      const idx = (startIdx - s + points) % points;
      const prev = (startIdx - s + 1 + points) % points;
      walkPlan.push({ idx, fromIdx: prev });
    }
  } else {
    walkPlan.push({ idx: startIdx, fromIdx: -1 });
    for (let idx = startIdx + 1; idx < points; idx++) walkPlan.push({ idx, fromIdx: idx - 1 });
    for (let idx = startIdx - 1; idx >= 0; idx--) walkPlan.push({ idx, fromIdx: idx + 1 });
  }

  const slotX = new Array(points);
  const slotE = new Float64Array(points);
  const slotF = new Array(points);
  const slotQ = new Array(points);
  const slotA0 = new Array(points);
  const slotEc = new Array(points);
  const slotActual = new Float64Array(points);
  let totalEvals = 0;
  let convergedCount = 0;
  let usedEngine = null;
  let minSeenE = Infinity;
  const startedAt = performance.now();

  try {
    checkCancel();
    // Warm up / detect engine on initial structure
    const initProbe = await evaluate(x0);
    usedEngine = initProbe.engine;
    checkCancel();

    let done = 0;
    for (const { idx, fromIdx } of walkPlan) {
      checkCancel();
      const targetVal = targetValues[idx];
      const x = relaxed && fromIdx >= 0 && slotX[fromIdx] ? Float64Array.from(slotX[fromIdx]) : Float64Array.from(x0);
      applyStep(x, targetVal);
      const out = await constrainedLbfgs(evaluate, x, relaxed ? makeBias(targetVal) : null, {
        maxSteps: relaxed ? maxOptSteps : 0,
        fmax,
        maxAtomStep: 0.12,
        checkCancel,
      });
      slotX[idx] = x;
      slotE[idx] = out.energy;
      slotF[idx] = out.forces;
      slotQ[idx] = out.partial_charges ? Array.from(out.partial_charges) : null;
      slotA0[idx] = out.hirshfeld_ratios ? Array.from(out.hirshfeld_ratios) : null;
      slotEc[idx] = out.energy_components ?? null;
      slotActual[idx] = measureActual(x);
      totalEvals += out.evals;
      if (out.converged) convergedCount++;
      if (out.energy < minSeenE) minSeenE = out.energy;
      done++;
      const elapsedS = (performance.now() - startedAt) / 1000;
      onProgress?.(done, points, triples(x), {
        scanPoint: done,
        scanTotal: points,
        coordValue: targetVal,
        coordUnit: unit,
        energy_eV: out.energy,
        rel_kcal_mol: (out.energy - minSeenE) * EV_TO_KCAL_MOL,
        elapsedS,
      });
      await yieldMacrotask();
    }
  } finally {
    await evaluate.free();
  }

  const values = [...targetValues];
  const actualValues = Array.from(slotActual);
  const energiesEv = Array.from(slotE);
  const frames = slotX.map((x) => triples(x));
  const frameForces = slotF.map((f) => triples(f));
  const hasQ = slotQ.every(Boolean);
  const hasA0 = slotA0.every(Boolean);
  const hasEc = slotEc.every(Boolean);
  const partialCharges = hasQ ? [...slotQ] : null;
  const hirshfeldRatios = hasA0 ? [...slotA0] : null;
  const energyComponents = hasEc ? {
    short: slotEc.map((e) => e.short),
    zbl: slotEc.map((e) => e.zbl),
    elec: slotEc.map((e) => e.elec),
    disp: slotEc.map((e) => e.disp),
  } : null;

  // Close 0° → 360° periodic dihedral scan cleanly by duplicating frame 0 at 360°.
  if (closePeriodic) {
    values.push(360);
    actualValues.push(actualValues[0] < 180 ? actualValues[0] + 360 : actualValues[0]);
    energiesEv.push(energiesEv[0]);
    frames.push(frames[0].map((p) => [...p]));
    frameForces.push(frameForces[0]);
    if (partialCharges) partialCharges.push(partialCharges[0]);
    if (hirshfeldRatios) hirshfeldRatios.push(hirshfeldRatios[0]);
    if (energyComponents) {
      for (const ck of ['short', 'zbl', 'elec', 'disp']) energyComponents[ck].push(energyComponents[ck][0]);
    }
  }

  const dipolesDebye = partialCharges && charge === 0
    ? frames.map((pts, fi) => {
        const q = partialCharges[fi];
        let dx = 0, dy = 0, dz = 0;
        for (let i = 0; i < q.length; i++) {
          dx += q[i] * pts[i][0];
          dy += q[i] * pts[i][1];
          dz += q[i] * pts[i][2];
        }
        return [dx * E_ANG_TO_DEBYE, dy * E_ANG_TO_DEBYE, dz * E_ANG_TO_DEBYE];
      })
    : null;

  let minIndex = 0, maxIndex = 0;
  for (let m = 1; m < energiesEv.length; m++) {
    if (energiesEv[m] < energiesEv[minIndex]) minIndex = m;
    if (energiesEv[m] > energiesEv[maxIndex]) maxIndex = m;
  }
  const minE = energiesEv[minIndex];
  const relKcalMol = energiesEv.map((e) => (e - minE) * EV_TO_KCAL_MOL);
  const barrierKcalMol = (energiesEv[maxIndex] - minE) * EV_TO_KCAL_MOL;
  const elapsedS = Math.max(0.001, (performance.now() - startedAt) / 1000);

  return {
    frames,
    frame_steps: values.map((_, idx) => idx),
    energies: energiesEv,
    coordinates: frames[minIndex],
    energy: energiesEv[minIndex],
    forces: frameForces[minIndex],
    frame_forces: frameForces,
    ...(partialCharges ? { partial_charges: partialCharges } : {}),
    ...(hirshfeldRatios ? { hirshfeld_ratios: hirshfeldRatios } : {}),
    ...(energyComponents ? { energy_components: energyComponents } : {}),
    ...(dipolesDebye ? { dipoles_debye: dipolesDebye } : {}),
    model: config.model,
    precision: 'float32',
    force_backend: BACKENDS[usedEngine] ?? BACKENDS.kernels,
    optimizer: relaxed ? 'Constrained LBFGS' : 'Rigid scan',
    timing: {
      elapsed_s: elapsedS,
      steps: totalEvals,
      atoms: z.length,
      s_per_atom_step: totalEvals > 0 ? elapsedS / (z.length * totalEvals) : null,
    },
    scan: {
      kind,
      atoms: [...atoms],
      label,
      short_label: shortLabel,
      axis_label: axisLabel,
      unit,
      values,
      actual_values: actualValues,
      energies_eV: energiesEv,
      rel_kcal_mol: relKcalMol,
      min_index: minIndex,
      max_index: maxIndex,
      barrier_kcal_mol: barrierKcalMol,
      relaxed,
      k_restraint: kRestraint,
      eval_steps: totalEvals,
      converged_count: convergedCount,
      unique_points: points,
    },
    analysis: {},
  };
}
