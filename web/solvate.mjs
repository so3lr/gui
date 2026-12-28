// Pure-JS in-browser biomolecular solvation & neutralization engine for SO3LR WebGPU MD.
// Performs proper right-handed PCA + minimum-volume box alignment, tiles the pre-equilibrated
// SO3LR water box with periodic minimum-image seam clash removal, places counter-ions (Na+/Cl-)
// and optional 0.15 M NaCl guided by the solute's SO3LR electrostatic potential, and configures
// PR #49 periodic viewer fields (Full cell + translucent water + Richardson cartoon + NPT).
import {
  symbols,
  masses,
  defaultMultiplicity,
  electronCount,
  hillFormula as computeHillFormula,
} from './atomic-data.mjs';

const AVOGADRO_A3 = 0.602214076; // N_A * 1e-24 (converts amu / Å^3 -> g / cm^3)
const MOLAR_TO_PER_A3 = 6.02214076e-4; // 1 M = 6.02214e-4 molecules / Å^3
const WATER_BOX_PATH = './paper-data/water-box-501.json';
const RAD = Math.PI / 180;

let cachedWaterTemplate = null;

// ---- Exact 3x3 Symmetric Jacobi Eigendecomposition ----
function jacobiEigen3x3(symMat) {
  const A = [
    [symMat[0][0], symMat[0][1], symMat[0][2]],
    [symMat[1][0], symMat[1][1], symMat[1][2]],
    [symMat[2][0], symMat[2][1], symMat[2][2]],
  ];
  const V = [
    [1, 0, 0],
    [0, 1, 0],
    [0, 0, 1],
  ];
  for (let sweep = 0; sweep < 24; sweep++) {
    let maxOff = 0;
    let p = 0, q = 1;
    for (let i = 0; i < 3; i++) {
      for (let j = i + 1; j < 3; j++) {
        const val = Math.abs(A[i][j]);
        if (val > maxOff) { maxOff = val; p = i; q = j; }
      }
    }
    if (maxOff < 1e-14) break;
    const diff = A[q][q] - A[p][p];
    const phi = 0.5 * Math.atan2(2 * A[p][q], diff);
    const c = Math.cos(phi), s = Math.sin(phi);
    const app = A[p][p], aqq = A[q][q], apq = A[p][q];
    A[p][p] = c * c * app - 2 * s * c * apq + s * s * aqq;
    A[q][q] = s * s * app + 2 * s * c * apq + c * c * aqq;
    A[p][q] = 0;
    A[q][p] = 0;
    const r = 3 - p - q;
    const arp = A[r][p], arq = A[r][q];
    A[r][p] = A[p][r] = c * arp - s * arq;
    A[r][q] = A[q][r] = s * arp + c * arq;
    for (let k = 0; k < 3; k++) {
      const vkp = V[k][p], vkq = V[k][q];
      V[k][p] = c * vkp - s * vkq;
      V[k][q] = s * vkp + c * vkq;
    }
  }
  const pairs = [0, 1, 2].map((i) => ({
    val: A[i][i],
    vec: [V[0][i], V[1][i], V[2][i]],
  })).sort((a, b) => b.val - a.val);
  // Rows of R are the orthonormal eigenvectors
  const R = [pairs[0].vec, pairs[1].vec, pairs[2].vec];
  enforceRightHanded(R);
  return { values: pairs.map((p) => p.val), R };
}

function det3(M) {
  return (
    M[0][0] * (M[1][1] * M[2][2] - M[1][2] * M[2][1])
    - M[0][1] * (M[1][0] * M[2][2] - M[1][2] * M[2][0])
    + M[0][2] * (M[1][0] * M[2][1] - M[1][1] * M[2][0])
  );
}

function enforceRightHanded(R) {
  if (det3(R) < 0) {
    R[2][0] = -R[2][0];
    R[2][1] = -R[2][1];
    R[2][2] = -R[2][2];
  }
  return R;
}

function matMul3(A, B) {
  const out = [[0, 0, 0], [0, 0, 0], [0, 0, 0]];
  for (let i = 0; i < 3; i++) {
    for (let j = 0; j < 3; j++) {
      out[i][j] = A[i][0] * B[0][j] + A[i][1] * B[1][j] + A[i][2] * B[2][j];
    }
  }
  return out;
}

function axisRot3(axis, angleRad) {
  const c = Math.cos(angleRad), s = Math.sin(angleRad);
  if (axis === 0) return [[1, 0, 0], [0, c, -s], [0, s, c]];
  if (axis === 1) return [[c, 0, s], [0, 1, 0], [-s, 0, c]];
  return [[c, -s, 0], [s, c, 0], [0, 0, 1]];
}

// ---- Proper Right-Handed PCA + Minimum-Volume Orthorhombic Alignment ----
export function alignPrincipalAxes(elements, coordinates, {
  paddingA = 6.5,
  minEdgeA = 20.0,
  refineMinBox = true,
} = {}) {
  const n = coordinates.length;
  const heavyIdx = [];
  for (let i = 0; i < n; i++) if (elements[i] !== 'H') heavyIdx.push(i);
  const pcaIdx = heavyIdx.length >= 3 ? heavyIdx : Array.from({ length: n }, (_, i) => i);

  // Heavy-atom centroid
  let cx = 0, cy = 0, cz = 0;
  for (const i of pcaIdx) {
    cx += coordinates[i][0];
    cy += coordinates[i][1];
    cz += coordinates[i][2];
  }
  const centroid = [cx / pcaIdx.length, cy / pcaIdx.length, cz / pcaIdx.length];
  const centered = coordinates.map((p) => [p[0] - centroid[0], p[1] - centroid[1], p[2] - centroid[2]]);

  // 3x3 heavy-atom covariance matrix
  const cov = [[0, 0, 0], [0, 0, 0], [0, 0, 0]];
  for (const i of pcaIdx) {
    const p = centered[i];
    cov[0][0] += p[0] * p[0]; cov[0][1] += p[0] * p[1]; cov[0][2] += p[0] * p[2];
    cov[1][1] += p[1] * p[1]; cov[1][2] += p[1] * p[2]; cov[2][2] += p[2] * p[2];
  }
  cov[1][0] = cov[0][1]; cov[2][0] = cov[0][2]; cov[2][1] = cov[1][2];

  const { R: R_pca } = jacobiEigen3x3(cov);
  const R_id = [[1, 0, 0], [0, 1, 0], [0, 0, 1]];

  const evalBox = (R) => {
    let x0 = Infinity, x1 = -Infinity, y0 = Infinity, y1 = -Infinity, z0 = Infinity, z1 = -Infinity;
    const r00 = R[0][0], r01 = R[0][1], r02 = R[0][2];
    const r10 = R[1][0], r11 = R[1][1], r12 = R[1][2];
    const r20 = R[2][0], r21 = R[2][1], r22 = R[2][2];
    for (let i = 0; i < n; i++) {
      const p = centered[i];
      const rx = r00 * p[0] + r01 * p[1] + r02 * p[2];
      const ry = r10 * p[0] + r11 * p[1] + r12 * p[2];
      const rz = r20 * p[0] + r21 * p[1] + r22 * p[2];
      if (rx < x0) x0 = rx; if (rx > x1) x1 = rx;
      if (ry < y0) y0 = ry; if (ry > y1) y1 = ry;
      if (rz < z0) z0 = rz; if (rz > z1) z1 = rz;
    }
    const sx = x1 - x0, sy = y1 - y0, sz = z1 - z0;
    const lx = Math.max(minEdgeA, sx + 2 * paddingA);
    const ly = Math.max(minEdgeA, sy + 2 * paddingA);
    const lz = Math.max(minEdgeA, sz + 2 * paddingA);
    return { vol: lx * ly * lz, spans: [sx, sy, sz], min: [x0, y0, z0], max: [x1, y1, z1], box: [lx, ly, lz] };
  };

  const rawInfo = evalBox(R_id);
  const pcaInfo = evalBox(R_pca);
  let bestR = R_pca;
  let bestInfo = pcaInfo;
  if (rawInfo.vol < bestInfo.vol) {
    bestR = R_id;
    bestInfo = rawInfo;
  }

  // Coordinate-descent proper rotation refinement (always det(R) = +1) to guarantee
  // minimum orthorhombic padded volume even for rectangular/globular proteins.
  if (refineMinBox) {
    for (const [spanDeg, stepDeg] of [[45, 10], [10, 2.5]]) {
      for (let pass = 0; pass < 2; pass++) {
        for (let ax = 0; ax < 3; ax++) {
          for (let deg = -spanDeg; deg <= spanDeg + 1e-6; deg += stepDeg) {
            if (Math.abs(deg) < 1e-6) continue;
            const tryR = matMul3(axisRot3(ax, deg * RAD), bestR);
            const info = evalBox(tryR);
            if (info.vol < bestInfo.vol - 1e-3) {
              bestR = tryR;
              bestInfo = info;
            }
          }
        }
      }
    }
  }

  // Reorder axes so Lx >= Ly >= Lz while strictly preserving right-handedness (det = +1)
  const order = [0, 1, 2].sort((a, b) => bestInfo.spans[b] - bestInfo.spans[a]);
  const sortedR = [
    [...bestR[order[0]]],
    [...bestR[order[1]]],
    [...bestR[order[2]]],
  ];
  enforceRightHanded(sortedR);
  const finalInfo = evalBox(sortedR);

  const rotated = centered.map((p) => [
    sortedR[0][0] * p[0] + sortedR[0][1] * p[1] + sortedR[0][2] * p[2],
    sortedR[1][0] * p[0] + sortedR[1][1] * p[1] + sortedR[1][2] * p[2],
    sortedR[2][0] * p[0] + sortedR[2][1] * p[1] + sortedR[2][2] * p[2],
  ]);

  return {
    coordinates: rotated,
    rotationMatrix: sortedR,
    centroid,
    min: finalInfo.min,
    max: finalInfo.max,
    spans: finalInfo.spans,
    rawVolumeA3: rawInfo.vol,
    pcaVolumeA3: pcaInfo.vol,
    boxVolumeA3: finalInfo.vol,
  };
}

// ---- Pre-Equilibrated Water Box Template Loader ----
export function parseWaterBoxTemplate(raw) {
  if (!raw?.elements?.length || !raw?.coordinates?.length || !raw?.cell?.length) {
    throw new Error('Invalid water box template JSON.');
  }
  const Lx = raw.cell[0][0], Ly = raw.cell[1][1], Lz = raw.cell[2][2];
  if (!(Lx > 5 && Ly > 5 && Lz > 5)) {
    throw new Error('Water box template must define an orthorhombic cell.');
  }
  const wrapCoord = (v, L) => v - Math.floor(v / L) * L;
  const micDelta = (d, L) => d - Math.round(d / L) * L;
  const OH_EQ = 0.96; // normalize MD thermal O-H fluctuations (0.90-1.05 Å) to clean equilibrium 0.96 Å
  const normBond = (o, hRaw, Lx, Ly, Lz) => {
    const dx = micDelta(hRaw[0] - o[0], Lx);
    const dy = micDelta(hRaw[1] - o[1], Ly);
    const dz = micDelta(hRaw[2] - o[2], Lz);
    const len = Math.hypot(dx, dy, dz) || 1;
    const s = OH_EQ / len;
    return [o[0] + dx * s, o[1] + dy * s, o[2] + dz * s];
  };
  const molecules = [];
  for (let i = 0; i + 2 < raw.elements.length; i += 3) {
    if (raw.elements[i] !== 'O' || raw.elements[i + 1] !== 'H' || raw.elements[i + 2] !== 'H') continue;
    const oRaw = raw.coordinates[i];
    const h1Raw = raw.coordinates[i + 1];
    const h2Raw = raw.coordinates[i + 2];
    const O = [wrapCoord(oRaw[0], Lx), wrapCoord(oRaw[1], Ly), wrapCoord(oRaw[2], Lz)];
    const H1 = normBond(O, h1Raw, Lx, Ly, Lz);
    const H2 = normBond(O, h2Raw, Lx, Ly, Lz);
    molecules.push({ O, H1, H2 });
  }
  if (!molecules.length) throw new Error('No water molecules found in water box template.');
  return { box: [Lx, Ly, Lz], molecules };
}

export async function loadEquilibratedWaterBox(provided = null) {
  if (provided) return provided.molecules ? provided : parseWaterBoxTemplate(provided);
  if (cachedWaterTemplate) return cachedWaterTemplate;
  const url = new URL(WATER_BOX_PATH, import.meta.url);
  const resp = await fetch(url);
  if (!resp.ok) throw new Error(`Could not load equilibrated water box (${resp.status}).`);
  cachedWaterTemplate = parseWaterBoxTemplate(await resp.json());
  return cachedWaterTemplate;
}

// ---- Periodic Minimum-Image Spatial Hash Grid (O(1) neighbor & clash lookup) ----
class PeriodicGrid {
  constructor(Lx, Ly, Lz, targetCell = 3.0) {
    this.Lx = Lx; this.Ly = Ly; this.Lz = Lz;
    this.nx = Math.max(3, Math.floor(Lx / targetCell));
    this.ny = Math.max(3, Math.floor(Ly / targetCell));
    this.nz = Math.max(3, Math.floor(Lz / targetCell));
    this.invDx = this.nx / Lx;
    this.invDy = this.ny / Ly;
    this.invDz = this.nz / Lz;
    this.buckets = new Array(this.nx * this.ny * this.nz);
    this.items = [];
  }
  _cellIndex(x, y, z) {
    let ix = Math.floor(x * this.invDx) % this.nx; if (ix < 0) ix += this.nx;
    let iy = Math.floor(y * this.invDy) % this.ny; if (iy < 0) iy += this.ny;
    let iz = Math.floor(z * this.invDz) % this.nz; if (iz < 0) iz += this.nz;
    return (ix * this.ny + iy) * this.nz + iz;
  }
  add(p, tag = 0) {
    const id = this.items.length;
    this.items.push({ x: p[0], y: p[1], z: p[2], tag });
    const cid = this._cellIndex(p[0], p[1], p[2]);
    let b = this.buckets[cid];
    if (!b) { b = []; this.buckets[cid] = b; }
    b.push(id);
    return id;
  }
  micDist2(ax, ay, az, bx, by, bz) {
    let dx = ax - bx;
    let dy = ay - by;
    let dz = az - bz;
    const Lx = this.Lx, Ly = this.Ly, Lz = this.Lz;
    if (dx > 0.5 * Lx) dx -= Lx; else if (dx < -0.5 * Lx) dx += Lx;
    if (dy > 0.5 * Ly) dy -= Ly; else if (dy < -0.5 * Ly) dy += Ly;
    if (dz > 0.5 * Lz) dz -= Lz; else if (dz < -0.5 * Lz) dz += Lz;
    return dx * dx + dy * dy + dz * dz;
  }
  // Visit all items in 3x3x3 periodic neighbor cells; returns true immediately if predicate(d2, tag, id) returns true
  anyNeighbor(p, predicate) {
    const px = p[0], py = p[1], pz = p[2];
    const nx = this.nx, ny = this.ny, nz = this.nz;
    let ix0 = Math.floor(px * this.invDx) % nx; if (ix0 < 0) ix0 += nx;
    let iy0 = Math.floor(py * this.invDy) % ny; if (iy0 < 0) iy0 += ny;
    let iz0 = Math.floor(pz * this.invDz) % nz; if (iz0 < 0) iz0 += nz;
    for (let dx = -1; dx <= 1; dx++) {
      let ix = ix0 + dx; if (ix < 0) ix += nx; else if (ix >= nx) ix -= nx;
      for (let dy = -1; dy <= 1; dy++) {
        let iy = iy0 + dy; if (iy < 0) iy += ny; else if (iy >= ny) iy -= ny;
        const base = (ix * ny + iy) * nz;
        for (let dz = -1; dz <= 1; dz++) {
          let iz = iz0 + dz; if (iz < 0) iz += nz; else if (iz >= nz) iz -= nz;
          const b = this.buckets[base + iz];
          if (!b) continue;
          for (let k = 0; k < b.length; k++) {
            const id = b[k];
            const it = this.items[id];
            const d2 = this.micDist2(px, py, pz, it.x, it.y, it.z);
            if (predicate(d2, it.tag, id)) return true;
          }
        }
      }
    }
    return false;
  }
}

function micDist(a, b, Lx, Ly, Lz) {
  let dx = a[0] - b[0];
  let dy = a[1] - b[1];
  let dz = a[2] - b[2];
  if (dx > 0.5 * Lx) dx -= Lx; else if (dx < -0.5 * Lx) dx += Lx;
  if (dy > 0.5 * Ly) dy -= Ly; else if (dy < -0.5 * Ly) dy += Ly;
  if (dz > 0.5 * Lz) dz -= Lz; else if (dz < -0.5 * Lz) dz += Lz;
  return Math.hypot(dx, dy, dz);
}

// ---- Core Pure-JS Solvate + Electrostatic-Guided Ion Placement ----
export function solvateAndNeutralize(structure, waterTemplate, {
  paddingA = 5.5,
  minEdgeA = 22.0,
  minPaddingA = 4.2,
  maxAtoms = 9800,
  saltMolarity = 0,
  partialCharges = null,
  soluteHeavyCutA = 2.60,
  xtalWaterCutA = 2.50,
  soluteHCutA = 1.90,
  waterOCutA = 2.45,
  waterOHCutA = 1.55,
  waterHHCutA = 1.25,
  ionSoluteMinA = 4.5,
  ionIonMinA = 4.5,
  refineMinBox = true,
  focusLabel = null,
} = {}) {
  if (!structure?.elements?.length || !structure?.coordinates?.length) {
    throw new Error('No solute structure provided for solvation.');
  }
  const tpl = waterTemplate?.molecules ? waterTemplate : parseWaterBoxTemplate(waterTemplate);
  const solElements = structure.elements;
  const nSol = solElements.length;
  const soluteCharge = Number.isInteger(structure.charge) ? structure.charge : Math.round(structure.charge ?? 0);
  if (nSol >= maxAtoms - 30) {
    throw new Error(`Solute already has ${nSol.toLocaleString()} atoms — crop the active-site pocket before solvating within the ${maxAtoms.toLocaleString()}-atom WebGPU limit.`);
  }

  // Identify crystallographic / catalytic water oxygen indices in the solute (e.g. W:1)
  const xtalWaterOSet = new Set();
  if (structure.biomol?.waterReports?.length) {
    for (const w of structure.biomol.waterReports) {
      if (w.indices?.length) xtalWaterOSet.add(w.indices[0]);
    }
  }

  // PCA + minimum-volume right-handed rotation
  const aligned = alignPrincipalAxes(solElements, structure.coordinates, {
    paddingA,
    minEdgeA,
    refineMinBox,
  });

  // Tile waters at requested padding, smoothly tightening only if total atoms would exceed WebGPU limit
  const solHeavyCut2 = soluteHeavyCutA * soluteHeavyCutA;
  const xtalCut2 = xtalWaterCutA * xtalWaterCutA;
  const solHCut2 = soluteHCutA * soluteHCutA;
  const watOCut2 = waterOCutA * waterOCutA;
  const watOHCut2 = waterOHCutA * waterOHCutA;
  const watHHCut2 = waterHHCutA * waterHHCutA;

  const tryTile = (effPad) => {
    const Lx = Math.max(minEdgeA, aligned.spans[0] + 2 * effPad);
    const Ly = Math.max(minEdgeA, aligned.spans[1] + 2 * effPad);
    const Lz = Math.max(minEdgeA, aligned.spans[2] + 2 * effPad);
    const mid = [
      0.5 * (aligned.min[0] + aligned.max[0]),
      0.5 * (aligned.min[1] + aligned.max[1]),
      0.5 * (aligned.min[2] + aligned.max[2]),
    ];
    const shift = [0.5 * Lx - mid[0], 0.5 * Ly - mid[1], 0.5 * Lz - mid[2]];
    const solCoords = aligned.coordinates.map((p) => [p[0] + shift[0], p[1] + shift[1], p[2] + shift[2]]);

    // Solute periodic spatial hash: tag 0 = H, tag 1 = non-water heavy, tag 2 = xtal water O
    const solGrid = new PeriodicGrid(Lx, Ly, Lz, 3.0);
    for (let i = 0; i < nSol; i++) {
      const tag = solElements[i] === 'H' ? 0 : (xtalWaterOSet.has(i) ? 2 : 1);
      solGrid.add(solCoords[i], tag);
    }

    // Accepted bulk waters periodic spatial hash: tag 0 = H, tag 1 = O (prevents periodic boundary seam clashes!)
    const watGrid = new PeriodicGrid(Lx, Ly, Lz, 2.8);
    const [bx, by, bz] = tpl.box;
    const nxTiles = Math.ceil(Lx / bx);
    const nyTiles = Math.ceil(Ly / by);
    const nzTiles = Math.ceil(Lz / bz);

    const waters = [];
    const tryAddWater = (O, H1, H2, ooCut2, ohCut2, hhCut2) => {
      // 1. Carve against solute & crystallographic/catalytic waters
      const clashSolO = solGrid.anyNeighbor(O, (d2, tag) => {
        if (tag === 1) return d2 < solHeavyCut2;
        if (tag === 2) return d2 < xtalCut2;
        return d2 < solHCut2;
      });
      if (clashSolO) return false;
      const clashSolH1 = solGrid.anyNeighbor(H1, (d2, tag) => d2 < (tag === 0 ? 1.55 * 1.55 : solHCut2));
      if (clashSolH1) return false;
      const clashSolH2 = solGrid.anyNeighbor(H2, (d2, tag) => d2 < (tag === 0 ? 1.55 * 1.55 : solHCut2));
      if (clashSolH2) return false;

      // 2. Carve periodic-seam water-water overlaps (O-O, O-H, H-H under MIC)
      const clashWatO = watGrid.anyNeighbor(O, (d2, tag) => (tag === 1 ? d2 < ooCut2 : d2 < ohCut2));
      if (clashWatO) return false;
      const clashWatH1 = watGrid.anyNeighbor(H1, (d2, tag) => (tag === 1 ? d2 < ohCut2 : d2 < hhCut2));
      if (clashWatH1) return false;
      const clashWatH2 = watGrid.anyNeighbor(H2, (d2, tag) => (tag === 1 ? d2 < ohCut2 : d2 < hhCut2));
      if (clashWatH2) return false;

      watGrid.add(O, 1);
      watGrid.add(H1, 0);
      watGrid.add(H2, 0);
      waters.push({ O, H1, H2 });
      return true;
    };

    // Pass 1: Primary equilibrated water box tiling
    for (let tx = 0; tx < nxTiles; tx++) {
      const oxOff = tx * bx;
      for (let ty = 0; ty < nyTiles; ty++) {
        const oyOff = ty * by;
        for (let tz = 0; tz < nzTiles; tz++) {
          const ozOff = tz * bz;
          for (let m = 0; m < tpl.molecules.length; m++) {
            const w = tpl.molecules[m];
            const ox = w.O[0] + oxOff;
            if (ox >= Lx) continue;
            const oy = w.O[1] + oyOff;
            if (oy >= Ly) continue;
            const oz = w.O[2] + ozOff;
            if (oz >= Lz) continue;
            tryAddWater(
              [ox, oy, oz],
              [w.H1[0] + oxOff, w.H1[1] + oyOff, w.H1[2] + ozOff],
              [w.H2[0] + oxOff, w.H2[1] + oyOff, w.H2[2] + ozOff],
              watOCut2, watOHCut2, watHHCut2,
            );
          }
        }
      }
    }

    // Pass 2 & Pass 3: Offset seam backfill passes to heal periodic boundary voids (~0.97-1.00 g/cm^3 like Chignolin)
    const backfillPasses = [
      { shiftFrac: 0.5, oo: 2.62, oh: 1.65, hh: 1.35 },
      { shiftFrac: 0.25, oo: 2.68, oh: 1.70, hh: 1.40 },
      { shiftFrac: 0.75, oo: 2.68, oh: 1.70, hh: 1.40 },
    ];
    for (const bp of backfillPasses) {
      const fillO2 = Math.max(watOCut2, bp.oo * bp.oo);
      const fillOH2 = Math.max(watOHCut2, bp.oh * bp.oh);
      const fillHH2 = Math.max(watHHCut2, bp.hh * bp.hh);
      for (let tx = 0; tx <= nxTiles; tx++) {
        const oxOff = (tx - bp.shiftFrac) * bx;
        for (let ty = 0; ty <= nyTiles; ty++) {
          const oyOff = (ty - bp.shiftFrac) * by;
          for (let tz = 0; tz <= nzTiles; tz++) {
            const ozOff = (tz - bp.shiftFrac) * bz;
            for (let m = 0; m < tpl.molecules.length; m++) {
              const w = tpl.molecules[m];
              const ox = w.O[0] + oxOff;
              if (ox < 0 || ox >= Lx) continue;
              const oy = w.O[1] + oyOff;
              if (oy < 0 || oy >= Ly) continue;
              const oz = w.O[2] + ozOff;
              if (oz < 0 || oz >= Lz) continue;
              tryAddWater(
                [ox, oy, oz],
                [w.H1[0] + oxOff, w.H1[1] + oyOff, w.H1[2] + ozOff],
                [w.H2[0] + oxOff, w.H2[1] + oyOff, w.H2[2] + ozOff],
                fillO2, fillOH2, fillHH2,
              );
            }
          }
        }
      }
    }
    return { Lx, Ly, Lz, shift, solCoords, waters, effPad };
  };

  let tiled = tryTile(paddingA);
  let cappedToGpuLimit = false;
  if (nSol + tiled.waters.length * 3 > maxAtoms) {
    let effPad = paddingA - 0.5;
    while (effPad >= minPaddingA - 1e-6) {
      const next = tryTile(effPad);
      tiled = next;
      cappedToGpuLimit = true;
      if (nSol + tiled.waters.length * 3 <= maxAtoms) break;
      effPad -= 0.5;
    }
    if (nSol + tiled.waters.length * 3 > maxAtoms) {
      throw new Error(`Solvated box (${(nSol + tiled.waters.length * 3).toLocaleString()} atoms) exceeds the ${maxAtoms.toLocaleString()}-atom WebGPU limit. Crop the active-site pocket first.`);
    }
  }

  const { Lx, Ly, Lz, shift, solCoords, waters, effPad } = tiled;
  const volumeA3 = Lx * Ly * Lz;

  // ---- Counter-Ions (Na+ / Cl-) + Optional Physiological NaCl ----
  // Compute salt pairs from actual bulk water count (55.5 M pure water) rather than total
  // cell volume so compact boxes with high solute volume fraction match target molarity.
  let nNa = soluteCharge < 0 ? -soluteCharge : 0;
  let nCl = soluteCharge > 0 ? soluteCharge : 0;
  const saltM = Number.isFinite(Number(saltMolarity)) && Number(saltMolarity) > 0 ? Number(saltMolarity) : 0;
  const nSaltPairs = saltM > 0 ? Math.max(0, Math.round(waters.length * saltM / 55.5)) : 0;
  nNa += nSaltPairs;
  nCl += nSaltPairs;
  const totalIonsNeeded = nNa + nCl;

  const solHeavyCoords = [];
  for (let i = 0; i < nSol; i++) {
    if (solElements[i] !== 'H') solHeavyCoords.push(solCoords[i]);
  }

  const hasCharges = Array.isArray(partialCharges)
    && partialCharges.length === nSol
    && partialCharges.every(Number.isFinite);

  const placedIons = []; // { element: 'Na'|'Cl', charge: +1|-1, coord: [x,y,z], waterIdx }
  const replacedWaterSet = new Set();

  if (totalIonsNeeded > 0) {
    // Score every bulk water by minimum distance to all solute heavy atoms (and metals)
    const waterMinSolDist = new Float64Array(waters.length);
    for (let w = 0; w < waters.length; w++) {
      const ow = waters[w].O;
      let minD = Infinity;
      for (let h = 0; h < solHeavyCoords.length; h++) {
        const d = micDist(ow, solHeavyCoords[h], Lx, Ly, Lz);
        if (d < minD) minD = d;
      }
      waterMinSolDist[w] = minD;
    }

    let eligible = [];
    for (let w = 0; w < waters.length; w++) {
      if (waterMinSolDist[w] >= ionSoluteMinA) eligible.push(w);
    }
    if (eligible.length < totalIonsNeeded) {
      eligible = [];
      for (let w = 0; w < waters.length; w++) {
        if (waterMinSolDist[w] >= 3.6) eligible.push(w);
      }
    }
    if (eligible.length < totalIonsNeeded) {
      eligible = Array.from({ length: waters.length }, (_, w) => w)
        .sort((a, b) => waterMinSolDist[b] - waterMinSolDist[a]);
    }
    if (eligible.length < totalIonsNeeded) {
      throw new Error(`Not enough bulk water sites (${eligible.length}) to place ${totalIonsNeeded} ions.`);
    }

    // Compute solute Coulomb potential Phi(r_w) = sum_i q_i / |r_w - r_i| (MIC) when SO3LR partial charges are available
    const phi = hasCharges ? new Float64Array(waters.length) : null;
    if (phi) {
      for (let e = 0; e < eligible.length; e++) {
        const w = eligible[e];
        const ow = waters[w].O;
        let pot = 0;
        for (let i = 0; i < nSol; i++) {
          const d = Math.max(0.5, micDist(ow, solCoords[i], Lx, Ly, Lz));
          pot += partialCharges[i] / d;
        }
        phi[w] = pot;
      }
    }

    // Place neutralizing counter-ions first (guided by solute Coulomb potential),
    // then bulk NaCl pairs dispersed via max-min bulk separation so salt doesn't clump on surface patches.
    const ionQueue = [];
    const nNeutNa = soluteCharge < 0 ? -soluteCharge : 0;
    const nNeutCl = soluteCharge > 0 ? soluteCharge : 0;
    for (let k = 0; k < nNeutNa; k++) ionQueue.push({ element: 'Na', charge: 1, neutralizing: true });
    for (let k = 0; k < nNeutCl; k++) ionQueue.push({ element: 'Cl', charge: -1, neutralizing: true });
    for (let k = 0; k < nSaltPairs; k++) {
      ionQueue.push({ element: 'Na', charge: 1, neutralizing: false });
      ionQueue.push({ element: 'Cl', charge: -1, neutralizing: false });
    }

    for (const spec of ionQueue) {
      let chosenW = -1;
      const useCoulomb = Boolean(phi && spec.neutralizing);
      for (const minIonSep of [ionIonMinA, 3.5, 2.5, 0]) {
        let bestScore = useCoulomb
          ? (spec.charge > 0 ? Infinity : -Infinity)
          : -Infinity;
        for (let e = 0; e < eligible.length; e++) {
          const w = eligible[e];
          if (replacedWaterSet.has(w)) continue;
          const ow = waters[w].O;
          let minSep = Infinity;
          let tooClose = false;
          for (let p = 0; p < placedIons.length; p++) {
            const d = micDist(ow, placedIons[p].coord, Lx, Ly, Lz);
            if (d < minIonSep) { tooClose = true; break; }
            if (d < minSep) minSep = d;
          }
          if (tooClose) continue;
          if (useCoulomb) {
            // Na+ (+1) picks LOWEST potential Phi; Cl- (-1) picks HIGHEST potential Phi
            const val = phi[w];
            if ((spec.charge > 0 && val < bestScore) || (spec.charge < 0 && val > bestScore)) {
              bestScore = val;
              chosenW = w;
            }
          } else {
            // Bulk salt (or fallback without charges): maximize minimum separation from solute & placed ions
            const sepScore = Math.min(waterMinSolDist[w], placedIons.length ? minSep : 12.0) + 0.05 * waterMinSolDist[w];
            if (sepScore > bestScore) {
              bestScore = sepScore;
              chosenW = w;
            }
          }
        }
        if (chosenW >= 0) break;
      }
      if (chosenW < 0) throw new Error('Could not find a clash-free bulk site for counter-ion placement.');
      replacedWaterSet.add(chosenW);
      const coord = [...waters[chosenW].O];
      placedIons.push({ element: spec.element, charge: spec.charge, coord, waterIdx: chosenW });
      // Update Coulomb potential self-consistently so subsequent ions avoid like-charge clustering
      if (phi) {
        for (let e = 0; e < eligible.length; e++) {
          const w = eligible[e];
          if (replacedWaterSet.has(w)) continue;
          const d = Math.max(0.5, micDist(waters[w].O, coord, Lx, Ly, Lz));
          phi[w] += spec.charge / d;
        }
      }
    }
  }

  // ---- Assemble Final Periodic Structure: [solute..., addedIons..., bulkWaters...] ----
  const elements = solElements.slice();
  const coordinates = solCoords.map((p) => [...p]);
  const soluteHeavyFixedMask = new Uint8Array(nSol + placedIons.length + (waters.length - replacedWaterSet.size) * 3);
  for (let i = 0; i < nSol; i++) {
    soluteHeavyFixedMask[i] = solElements[i] === 'H' ? 0 : 1;
  }

  const ionStart = elements.length;
  for (const ion of placedIons) {
    elements.push(ion.element);
    coordinates.push(ion.coord);
  }
  const ionEnd = elements.length;

  const solventStart = elements.length;
  let keptWaters = 0;
  for (let w = 0; w < waters.length; w++) {
    if (replacedWaterSet.has(w)) continue;
    elements.push('O', 'H', 'H');
    coordinates.push(waters[w].O, waters[w].H1, waters[w].H2);
    keptWaters++;
  }
  const solventEnd = elements.length;

  // Compute exact total charge, electrons, multiplicity, mass density, and periodic minDist
  const addedIonCharge = placedIons.reduce((s, ion) => s + ion.charge, 0);
  const totalCharge = soluteCharge + addedIonCharge;
  const totalElectrons = electronCount(elements, totalCharge);
  const multiplicity = defaultMultiplicity(elements, totalCharge);

  let totalMass = 0;
  for (let i = 0; i < elements.length; i++) {
    const z = symbols.indexOf(elements[i]);
    totalMass += z > 0 ? masses[z] : 0;
  }
  const densityGcm3 = totalMass / (AVOGADRO_A3 * volumeA3);

  // Fast O(N) periodic minimum-distance audit across the entire box
  const checkGrid = new PeriodicGrid(Lx, Ly, Lz, 2.5);
  let minDist2 = Infinity;
  for (let i = 0; i < elements.length; i++) {
    checkGrid.anyNeighbor(coordinates[i], (d2) => {
      if (d2 < minDist2) minDist2 = d2;
      return false;
    });
    checkGrid.add(coordinates[i], i);
  }
  const minDistA = Number.isFinite(minDist2) ? Math.sqrt(minDist2) : null;

  const cell = [
    [Number(Lx.toFixed(4)), 0, 0],
    [0, Number(Ly.toFixed(4)), 0],
    [0, 0, Number(Lz.toFixed(4))],
  ];
  const formula = computeHillFormula(elements);
  const soluteChargeTag = soluteCharge
    ? `^${Math.abs(soluteCharge) > 1 ? Math.abs(soluteCharge) : ''}${soluteCharge > 0 ? '+' : '-'}`
    : '';
  const display_formula = [
    `${computeHillFormula(solElements)}${soluteChargeTag}`,
    nNa > 0 ? `${nNa > 1 ? nNa.toLocaleString('en-US') + ' ' : ''}Na^+` : null,
    nCl > 0 ? `${nCl > 1 ? nCl.toLocaleString('en-US') + ' ' : ''}Cl^-` : null,
    keptWaters > 0 ? `${keptWaters > 1 ? keptWaters.toLocaleString('en-US') + ' ' : ''}H2O` : null,
  ].filter(Boolean).join(' · ');
  const shortLabel = focusLabel
    || (structure.name?.length <= 24 ? structure.name : (structure.biomol?.ligandReports?.length ? 'Design complex' : 'Solute'));
  const ionDesc = [
    nNa > 0 ? `+${nNa} Na⁺` : null,
    nCl > 0 ? `+${nCl} Cl⁻` : null,
  ].filter(Boolean).join(', ');

  const ionPhrase = ionDesc ? `neutralized with ${ionDesc} ` : '';
  const chignolinStyleDesc = `${structure.name} ${ionPhrase}in ${keptWaters.toLocaleString()} explicit periodic waters (${elements.length.toLocaleString()} atoms, ${Lx.toFixed(1)}×${Ly.toFixed(1)}×${Lz.toFixed(1)} Å box, ${densityGcm3.toFixed(2)} g/cm³, Q = ${totalCharge} e). Toggle Show water to hide solvent.`;

  return {
    id: `${structure.id || 'biomol'}-solvated`,
    name: `${structure.name} in water`,
    formula,
    display_formula,
    charge: totalCharge,
    multiplicity,
    elements,
    coordinates,
    cell,
    pbc: [true, true, true],
    focus_range: [0, nSol],
    focus_label: shortLabel,
    default_scope: 'cell',
    default_task: 'md',
    default_model: 'so3lr-tauri-m',
    default_ensemble: 'npt',
    default_dt: 1.0,
    default_steps: 5000,
    description: chignolinStyleDesc,
    source: `${structure.name} solvated in browser (+${keptWaters} H₂O${ionDesc ? ', ' + ionDesc : ''}, ${Lx.toFixed(1)}×${Ly.toFixed(1)}×${Lz.toFixed(1)} Å, ρ = ${densityGcm3.toFixed(2)} g/cm³, Q = ${totalCharge} e).`,
    ...(structure.biomol ? {
      biomol: {
        ...structure.biomol,
        fixedMask: soluteHeavyFixedMask,
      },
    } : {}),
    solvation: {
      paddingA,
      effectivePaddingA: effPad,
      cappedToGpuLimit,
      saltMolarity: saltM,
      saltPairs: nSaltPairs,
      boxA: [Lx, Ly, Lz],
      volumeA3,
      rawVolumeA3: aligned.rawVolumeA3,
      pcaVolumeA3: aligned.pcaVolumeA3,
      densityGcm3,
      minDistA,
      soluteAtoms: nSol,
      soluteCharge,
      addedWaters: keptWaters,
      addedNa: nNa,
      addedCl: nCl,
      totalCharge,
      totalElectrons,
      multiplicity,
      ionRange: [ionStart, ionEnd],
      solventRange: [solventStart, solventEnd],
      soluteHeavyFixedMask,
      electrostaticGuided: hasCharges && totalIonsNeeded > 0,
      pcaAligned: true,
      rotationMatrix: aligned.rotationMatrix,
      centroid: aligned.centroid,
      translation: shift,
      oddElectronWarning: multiplicity !== 1,
    },
  };
}

export async function solvateStructure(structure, options = {}) {
  const tpl = await loadEquilibratedWaterBox(options.waterBox ?? null);
  return solvateAndNeutralize(structure, tpl, options);
}
