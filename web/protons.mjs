// Excess-proton (H3O+ / Zundel H5O2+ / OH-) topology, live Grotthuss tracking,
// and trajectory analysis. Single source of truth for renderer, analysis, and sharing.
import { lattice } from './cell.mjs';
import { covalentRadii } from './atomic-data.mjs';

// 6 high-contrast track colors distinct from red O / white H / green Cl, plus cyan for OH-.
export const PROTON_COLORS = ['#e11d48', '#d97706', '#7c3aed', '#0284c7', '#059669', '#db2777'];
export const OH_COLOR = '#0891b2';

// Alkali and alkaline-earth ions coordinate water electrostatically, not covalently.
const IONIC_METALS = new Set(['Li', 'Na', 'K', 'Rb', 'Cs', 'Mg', 'Ca', 'Sr', 'Ba']);

const R_COV_H = covalentRadii.H ?? 0.31;
const R_COV_O = covalentRadii.O ?? 0.66;
const WATER_O_COVALENT_SCALE = 1.22;
const H_OWNER_MARGIN = 0.60;
const ZUNDEL_H_OTHER_O_CUT = 2.15;
const ZUNDEL_H_OTHER_O_CUT2 = ZUNDEL_H_OTHER_O_CUT * ZUNDEL_H_OTHER_O_CUT;
const ZUNDEL_OO_CUT = 2.85;
const ZUNDEL_OO_CUT2 = ZUNDEL_OO_CUT * ZUNDEL_OO_CUT;
const ZUNDEL_DELTA_CUT = 0.22;
const TRACK_MATCH_CUT = 4.5;
const TRACK_MATCH_CUT2 = TRACK_MATCH_CUT * TRACK_MATCH_CUT;
const TRACK_GRACE_FRAMES = 3;

const round = (v, digits = 3) => {
  const p = 10 ** digits;
  return Number.isFinite(v) ? Math.round(v * p) / p : v;
};

function makePbc(cell) {
  if (!cell || cell.length !== 3) return null;
  try {
    const { reciprocal } = lattice(cell);
    const [a, b, c] = cell;
    return {
      a0: a[0], a1: a[1], a2: a[2],
      b0: b[0], b1: b[1], b2: b[2],
      c0: c[0], c1: c[1], c2: c[2],
      r00: reciprocal[0][0], r01: reciprocal[0][1], r02: reciprocal[0][2],
      r10: reciprocal[1][0], r11: reciprocal[1][1], r12: reciprocal[1][2],
      r20: reciprocal[2][0], r21: reciprocal[2][1], r22: reciprocal[2][2],
    };
  } catch {
    return null;
  }
}

function micDist2(p, q, pbc) {
  let dx = q[0] - p[0], dy = q[1] - p[1], dz = q[2] - p[2];
  if (pbc) {
    let u = dx * pbc.r00 + dy * pbc.r01 + dz * pbc.r02; u -= Math.round(u);
    let v = dx * pbc.r10 + dy * pbc.r11 + dz * pbc.r12; v -= Math.round(v);
    let w = dx * pbc.r20 + dy * pbc.r21 + dz * pbc.r22; w -= Math.round(w);
    dx = u * pbc.a0 + v * pbc.b0 + w * pbc.c0;
    dy = u * pbc.a1 + v * pbc.b1 + w * pbc.c1;
    dz = u * pbc.a2 + v * pbc.b2 + w * pbc.c2;
  }
  return dx * dx + dy * dy + dz * dz;
}

// Identify water-class oxygens: every 'O' with NO covalent non-'H' neighbor within
// 1.22 * (r_cov(O) + r_cov(X)) under PBC MIC. Excludes carbonyl/ester/peptide/carbonate/CO2 O's
// while keeping all H2O / H3O+ / H5O2+ / OH- oxygens (including waters hydrating Na+/Li+).
export function classifyWaterTopology(elements, coords, cell = null, { solventRange = null } = {}) {
  const n = elements?.length ?? 0;
  const heavyIdx = [];
  const hIdx = [];
  const oIdx = [];
  const covHeavy = [];

  for (let i = 0; i < n; i++) {
    const el = elements[i];
    if (el === 'H') {
      hIdx.push(i);
    } else {
      heavyIdx.push(i);
      if (el === 'O') oIdx.push(i);
      if (!IONIC_METALS.has(el)) covHeavy.push(i);
    }
  }

  const isWaterO = new Uint8Array(n);
  const isWaterH = new Uint8Array(n);
  const waterO = [];
  const solvStart = Array.isArray(solventRange) && solventRange.length === 2 ? Math.max(0, solventRange[0] | 0) : -1;
  const solvEnd = Array.isArray(solventRange) && solventRange.length === 2 ? Math.min(n, solventRange[1] | 0) : -1;
  const inSolventRange = (idx) => solvStart >= 0 && idx >= solvStart && idx < solvEnd;

  if (oIdx.length && coords?.length === n) {
    const pbc = makePbc(cell);
    const mCov = covHeavy.length;
    const covCut2 = new Float64Array(mCov);
    const cX = new Float64Array(mCov);
    const cY = new Float64Array(mCov);
    const cZ = new Float64Array(mCov);

    for (let k = 0; k < mCov; k++) {
      const idx = covHeavy[k];
      const cut = WATER_O_COVALENT_SCALE * (R_COV_O + (covalentRadii[elements[idx]] ?? 0.88));
      covCut2[k] = cut * cut;
      const p = coords[idx];
      if (pbc) {
        cX[k] = p[0] * pbc.r00 + p[1] * pbc.r01 + p[2] * pbc.r02;
        cY[k] = p[0] * pbc.r10 + p[1] * pbc.r11 + p[2] * pbc.r12;
        cZ[k] = p[0] * pbc.r20 + p[1] * pbc.r21 + p[2] * pbc.r22;
      } else {
        cX[k] = p[0]; cY[k] = p[1]; cZ[k] = p[2];
      }
    }

    for (let oi = 0; oi < oIdx.length; oi++) {
      const o = oIdx[oi];
      const po = coords[o];
      let bonded = false;
      if (pbc) {
        const fx0 = po[0] * pbc.r00 + po[1] * pbc.r01 + po[2] * pbc.r02;
        const fy0 = po[0] * pbc.r10 + po[1] * pbc.r11 + po[2] * pbc.r12;
        const fz0 = po[0] * pbc.r20 + po[1] * pbc.r21 + po[2] * pbc.r22;
        const { a0, a1, a2, b0, b1, b2, c0, c1, c2 } = pbc;
        for (let k = 0; k < mCov; k++) {
          const j = covHeavy[k];
          if (j === o) continue;
          let u = cX[k] - fx0; u -= Math.round(u);
          let v = cY[k] - fy0; v -= Math.round(v);
          let w = cZ[k] - fz0; w -= Math.round(w);
          const dx = u * a0 + v * b0 + w * c0;
          const dy = u * a1 + v * b1 + w * c1;
          const dz = u * a2 + v * b2 + w * c2;
          if (dx * dx + dy * dy + dz * dz <= covCut2[k]) { bonded = true; break; }
        }
      } else {
        const ox = po[0], oy = po[1], oz = po[2];
        for (let k = 0; k < mCov; k++) {
          const j = covHeavy[k];
          if (j === o) continue;
          const dx = cX[k] - ox, dy = cY[k] - oy, dz = cZ[k] - oz;
          if (dx * dx + dy * dy + dz * dz <= covCut2[k]) { bonded = true; break; }
        }
      }
      if (!bonded || inSolventRange(o)) {
        isWaterO[o] = 1;
        waterO.push(o);
      }
    }
  }

  if (solvStart >= 0) {
    for (let i = solvStart; i < solvEnd; i++) {
      if (elements[i] === 'H') isWaterH[i] = 1;
    }
  }

  // Precompute reusable typed lookup & scratch buffers for fast per-frame detection.
  const nH = hIdx.length;
  const nHeavy = heavyIdx.length;
  const nW = waterO.length;
  const waterOToSlot = new Int32Array(n).fill(-1);
  for (let s = 0; s < nW; s++) waterOToSlot[waterO[s]] = s;

  const heavyCut2 = new Float64Array(nHeavy);
  const heavyIsWaterO = new Uint8Array(nHeavy);
  let maxCut = ZUNDEL_H_OTHER_O_CUT;
  for (let k = 0; k < nHeavy; k++) {
    const idx = heavyIdx[k];
    const cut = R_COV_H + (covalentRadii[elements[idx]] ?? 0.88) + H_OWNER_MARGIN;
    heavyCut2[k] = cut * cut;
    if (cut > maxCut) maxCut = cut;
    heavyIsWaterO[k] = isWaterO[idx];
  }

  const topo = {
    waterO,
    hIdx,
    heavyIdx,
    isWaterO,
    isWaterH,
    hasWater: nW >= 1 && nH >= 2,
    _n: n,
    _maxCut: maxCut,
    _waterOToSlot: waterOToSlot,
    _heavyCut2: heavyCut2,
    _heavyIsWaterO: heavyIsWaterO,
    _hX: new Float64Array(nH),
    _hY: new Float64Array(nH),
    _hZ: new Float64Array(nH),
    _vX: new Float64Array(nHeavy),
    _vY: new Float64Array(nHeavy),
    _vZ: new Float64Array(nHeavy),
    _hOtherO: new Int32Array(nH),
    _hOtherD2: new Float64Array(nH),
    _ownedCount: new Uint8Array(nW),
    _ownedH: new Int32Array(nW * 4),
    _ownedHi: new Int32Array(nW * 4),
    _ownedD2: new Float64Array(nW * 4),
    _next: new Int32Array(nHeavy),
    _head: null,
  };

  // Geometrically classify every water-owned H under PBC MIC (works even without covalent links/topology).
  if (topo.hasWater && coords?.length === n) {
    const res = detectProtonDefects(elements, coords, cell, topo);
    const roles = res.atomRole;
    for (let hi = 0; hi < nH; hi++) {
      const idx = hIdx[hi];
      if (roles[idx] >= 1) isWaterH[idx] = 1;
    }
  }
  return topo;
}

// Fast single-frame proton defect classifier (< 0.5 ms on 500 atoms).
// Roles: 0 = non-water solute/ion/intact acid, 1 = spectator H2O,
//        2 = active excess proton (H3O+ / H5O2+), 3 = active hydroxide (OH-).
export function detectProtonDefects(elements, coords, cell = null, topo = null) {
  const n = elements?.length ?? 0;
  const t = topo && topo._n === n ? topo : classifyWaterTopology(elements, coords, cell);
  const atomRole = new Uint8Array(n);
  if (!t.hasWater || coords?.length !== n) {
    return { defects: [], atomRole, nH3O: 0, nZundel: 0, nOH: 0, waterCount: 0 };
  }

  const { waterO, hIdx, heavyIdx, isWaterO } = t;
  const nH = hIdx.length;
  const nHeavy = heavyIdx.length;
  const nW = waterO.length;
  const slotOf = t._waterOToSlot;
  const heavyCut2 = t._heavyCut2;
  const heavyIsWaterO = t._heavyIsWaterO;
  const hX = t._hX, hY = t._hY, hZ = t._hZ;
  const vX = t._vX, vY = t._vY, vZ = t._vZ;
  const hOtherO = t._hOtherO, hOtherD2 = t._hOtherD2;
  const ownedCount = t._ownedCount;
  const ownedH = t._ownedH, ownedHi = t._ownedHi, ownedD2 = t._ownedD2;
  ownedCount.fill(0);
  let overflow = null; // rare case of >4 H's assigned to one O

  const pbc = makePbc(cell);
  if (pbc) {
    const { r00, r01, r02, r10, r11, r12, r20, r21, r22 } = pbc;
    for (let hi = 0; hi < nH; hi++) {
      const p = coords[hIdx[hi]];
      hX[hi] = p[0] * r00 + p[1] * r01 + p[2] * r02;
      hY[hi] = p[0] * r10 + p[1] * r11 + p[2] * r12;
      hZ[hi] = p[0] * r20 + p[1] * r21 + p[2] * r22;
    }
    for (let k = 0; k < nHeavy; k++) {
      const p = coords[heavyIdx[k]];
      vX[k] = p[0] * r00 + p[1] * r01 + p[2] * r02;
      vY[k] = p[0] * r10 + p[1] * r11 + p[2] * r12;
      vZ[k] = p[0] * r20 + p[1] * r21 + p[2] * r22;
    }
  } else {
    for (let hi = 0; hi < nH; hi++) {
      const p = coords[hIdx[hi]];
      hX[hi] = p[0]; hY[hi] = p[1]; hZ[hi] = p[2];
    }
    for (let k = 0; k < nHeavy; k++) {
      const p = coords[heavyIdx[k]];
      vX[k] = p[0]; vY[k] = p[1]; vZ[k] = p[2];
    }
  }

  // Assign each H to its nearest heavy atom within r_cov(H)+r_cov(X)+0.60 Å,
  // while simultaneously tracking its two nearest waterO atoms within 2.15 Å.
  const recordOwner = (hi, bestHeavy, bestD2, nearO1, nearO1D2, nearO2, nearO2D2) => {
    if (bestHeavy < 0 || !isWaterO[bestHeavy]) {
      hOtherO[hi] = -1;
      hOtherD2[hi] = Infinity;
      return;
    }
    const s = slotOf[bestHeavy];
    const c = ownedCount[s];
    if (c < 4) {
      const off = s * 4 + c;
      ownedH[off] = hIdx[hi];
      ownedHi[off] = hi;
      ownedD2[off] = bestD2;
      ownedCount[s] = c + 1;
    } else {
      if (!overflow) overflow = new Map();
      let extra = overflow.get(s);
      if (!extra) { extra = []; overflow.set(s, extra); }
      extra.push([hIdx[hi], hi, bestD2]);
    }
    if (nearO1 === bestHeavy) {
      hOtherO[hi] = nearO2;
      hOtherD2[hi] = nearO2D2;
    } else {
      hOtherO[hi] = nearO1;
      hOtherD2[hi] = nearO1D2;
    }
  };

  if (pbc) {
    const { a0, a1, a2, b0, b1, b2, c0, c1, c2, r00, r01, r02, r10, r11, r12, r20, r21, r22 } = pbc;
    const R = t._maxCut;
    const nx = Math.min(32, Math.floor(1 / Math.max(1e-9, R * Math.hypot(r00, r01, r02))));
    const ny = Math.min(32, Math.floor(1 / Math.max(1e-9, R * Math.hypot(r10, r11, r12))));
    const nz = Math.min(32, Math.floor(1 / Math.max(1e-9, R * Math.hypot(r20, r21, r22))));
    if (nx >= 3 && ny >= 3 && nz >= 3 && nHeavy >= 32) {
      const nCells = nx * ny * nz;
      if (!t._head || t._head.length < nCells) t._head = new Int32Array(nCells);
      const head = t._head;
      head.fill(-1, 0, nCells);
      const next = t._next;
      for (let k = 0; k < nHeavy; k++) {
        let fx = vX[k]; fx -= Math.floor(fx); if (fx >= 1) fx = 0;
        let fy = vY[k]; fy -= Math.floor(fy); if (fy >= 1) fy = 0;
        let fz = vZ[k]; fz -= Math.floor(fz); if (fz >= 1) fz = 0;
        vX[k] = fx; vY[k] = fy; vZ[k] = fz;
        const bx = (fx * nx) | 0;
        const by = (fy * ny) | 0;
        const bz = (fz * nz) | 0;
        const cid = (bx * ny + by) * nz + bz;
        next[k] = head[cid];
        head[cid] = k;
      }
      for (let hi = 0; hi < nH; hi++) {
        let fx = hX[hi]; fx -= Math.floor(fx); if (fx >= 1) fx = 0;
        let fy = hY[hi]; fy -= Math.floor(fy); if (fy >= 1) fy = 0;
        let fz = hZ[hi]; fz -= Math.floor(fz); if (fz >= 1) fz = 0;
        const bx = (fx * nx) | 0;
        const by = (fy * ny) | 0;
        const bz = (fz * nz) | 0;
        let bestHeavy = -1, bestD2 = Infinity;
        let nearO1 = -1, nearO1D2 = Infinity;
        let nearO2 = -1, nearO2D2 = Infinity;
        for (let du = -1; du <= 1; du++) {
          let uCell = bx + du;
          if (uCell < 0) uCell += nx; else if (uCell >= nx) uCell -= nx;
          const uOff = uCell * ny;
          for (let dv = -1; dv <= 1; dv++) {
            let vCell = by + dv;
            if (vCell < 0) vCell += ny; else if (vCell >= ny) vCell -= ny;
            const uvOff = (uOff + vCell) * nz;
            for (let dw = -1; dw <= 1; dw++) {
              let wCell = bz + dw;
              if (wCell < 0) wCell += nz; else if (wCell >= nz) wCell -= nz;
              for (let k = head[uvOff + wCell]; k !== -1; k = next[k]) {
                let u = vX[k] - fx; if (u > 0.5) u -= 1; else if (u < -0.5) u += 1;
                let v = vY[k] - fy; if (v > 0.5) v -= 1; else if (v < -0.5) v += 1;
                let w = vZ[k] - fz; if (w > 0.5) w -= 1; else if (w < -0.5) w += 1;
                const dx = u * a0 + v * b0 + w * c0;
                const dy = u * a1 + v * b1 + w * c1;
                const dz = u * a2 + v * b2 + w * c2;
                const d2 = dx * dx + dy * dy + dz * dz;
                if (d2 <= heavyCut2[k] && d2 < bestD2) {
                  bestD2 = d2;
                  bestHeavy = heavyIdx[k];
                }
                if (heavyIsWaterO[k] && d2 <= ZUNDEL_H_OTHER_O_CUT2) {
                  const oIdx = heavyIdx[k];
                  if (d2 < nearO1D2) {
                    nearO2 = nearO1; nearO2D2 = nearO1D2;
                    nearO1 = oIdx; nearO1D2 = d2;
                  } else if (d2 < nearO2D2) {
                    nearO2 = oIdx; nearO2D2 = d2;
                  }
                }
              }
            }
          }
        }
        recordOwner(hi, bestHeavy, bestD2, nearO1, nearO1D2, nearO2, nearO2D2);
      }
    } else {
      for (let hi = 0; hi < nH; hi++) {
        const fx = hX[hi], fy = hY[hi], fz = hZ[hi];
        let bestHeavy = -1, bestD2 = Infinity;
        let nearO1 = -1, nearO1D2 = Infinity;
        let nearO2 = -1, nearO2D2 = Infinity;
        for (let k = 0; k < nHeavy; k++) {
          let u = vX[k] - fx; u -= Math.round(u);
          let v = vY[k] - fy; v -= Math.round(v);
          let w = vZ[k] - fz; w -= Math.round(w);
          const dx = u * a0 + v * b0 + w * c0;
          const dy = u * a1 + v * b1 + w * c1;
          const dz = u * a2 + v * b2 + w * c2;
          const d2 = dx * dx + dy * dy + dz * dz;
          if (d2 <= heavyCut2[k] && d2 < bestD2) {
            bestD2 = d2;
            bestHeavy = heavyIdx[k];
          }
          if (heavyIsWaterO[k] && d2 <= ZUNDEL_H_OTHER_O_CUT2) {
            const oIdx = heavyIdx[k];
            if (d2 < nearO1D2) {
              nearO2 = nearO1; nearO2D2 = nearO1D2;
              nearO1 = oIdx; nearO1D2 = d2;
            } else if (d2 < nearO2D2) {
              nearO2 = oIdx; nearO2D2 = d2;
            }
          }
        }
        recordOwner(hi, bestHeavy, bestD2, nearO1, nearO1D2, nearO2, nearO2D2);
      }
    }
  } else {
    for (let hi = 0; hi < nH; hi++) {
      const px = hX[hi], py = hY[hi], pz = hZ[hi];
      let bestHeavy = -1, bestD2 = Infinity;
      let nearO1 = -1, nearO1D2 = Infinity;
      let nearO2 = -1, nearO2D2 = Infinity;
      for (let k = 0; k < nHeavy; k++) {
        const dx = vX[k] - px, dy = vY[k] - py, dz = vZ[k] - pz;
        const d2 = dx * dx + dy * dy + dz * dz;
        if (d2 <= heavyCut2[k] && d2 < bestD2) {
          bestD2 = d2;
          bestHeavy = heavyIdx[k];
        }
        if (heavyIsWaterO[k] && d2 <= ZUNDEL_H_OTHER_O_CUT2) {
          const oIdx = heavyIdx[k];
          if (d2 < nearO1D2) {
            nearO2 = nearO1; nearO2D2 = nearO1D2;
            nearO1 = oIdx; nearO1D2 = d2;
          } else if (d2 < nearO2D2) {
            nearO2 = oIdx; nearO2D2 = d2;
          }
        }
      }
      recordOwner(hi, bestHeavy, bestD2, nearO1, nearO1D2, nearO2, nearO2D2);
    }
  }

  const defects = [];
  let nH3O = 0, nZundel = 0, nOH = 0;

  for (let s = 0; s < nW; s++) {
    const o = waterO[s];
    const base = s * 4;
    const c = ownedCount[s];
    const extra = overflow?.get(s);
    const totalH = c + (extra ? extra.length : 0);

    if (totalH === 2) {
      atomRole[o] = 1;
      atomRole[ownedH[base]] = 1;
      atomRole[ownedH[base + 1]] = 1;
      continue;
    }

    if (totalH >= 3) {
      const hydrogens = [];
      let bestDelta = Infinity, bestPartner = -1, bestSharedH = -1;
      const checkOwnedH = (hAtom, hi, dOwn2) => {
        hydrogens.push(hAtom);
        const pO = hOtherO[hi];
        if (pO < 0 || pO === o) return;
        const ps = slotOf[pO];
        if (ps < 0 || ownedCount[ps] !== 2 || overflow?.has(ps)) return;
        const dOO2 = micDist2(coords[o], coords[pO], pbc);
        if (dOO2 >= ZUNDEL_OO_CUT2) return;
        const delta = Math.sqrt(hOtherD2[hi]) - Math.sqrt(dOwn2);
        if (delta < bestDelta) {
          bestDelta = delta;
          bestPartner = pO;
          bestSharedH = hAtom;
        }
      };
      for (let k = 0; k < c; k++) checkOwnedH(ownedH[base + k], ownedHi[base + k], ownedD2[base + k]);
      if (extra) for (const [hAtom, hi, dOwn2] of extra) checkOwnedH(hAtom, hi, dOwn2);

      const isZundel = bestPartner >= 0 && bestDelta < ZUNDEL_DELTA_CUT;
      let partnerH = [];
      if (isZundel) {
        const ps = slotOf[bestPartner];
        partnerH = [ownedH[ps * 4], ownedH[ps * 4 + 1]];
      }
      nH3O++;
      if (isZundel) nZundel++;
      defects.push({
        kind: 'h3o',
        oxygen: o,
        hydrogens,
        isZundel,
        partner: isZundel ? bestPartner : -1,
        partnerH,
        sharedH: isZundel ? bestSharedH : -1,
        delta: bestDelta,
      });
    } else if (totalH === 1) {
      nOH++;
      defects.push({
        kind: 'oh',
        oxygen: o,
        hydrogens: [ownedH[base]],
        isZundel: false,
        partner: -1,
        partnerH: [],
        sharedH: -1,
        delta: Infinity,
      });
    }
  }

  // Apply defect roles second so Zundel partner oxygens & H's upgrade from 1 -> 2.
  for (let i = 0; i < defects.length; i++) {
    const d = defects[i];
    const role = d.kind === 'oh' ? 3 : 2;
    atomRole[d.oxygen] = role;
    for (let k = 0; k < d.hydrogens.length; k++) atomRole[d.hydrogens[k]] = role;
    if (d.isZundel && d.partner >= 0) {
      atomRole[d.partner] = 2;
      for (let k = 0; k < d.partnerH.length; k++) atomRole[d.partnerH[k]] = 2;
    }
  }

  return { defects, atomRole, nH3O, nZundel, nOH, waterCount: nW };
}

// Stateful lightweight tracker for live streaming MD and full-trajectory building.
// Assigns persistent trackId & colorIdx across Grotthuss hops using exact-oxygen,
// Zundel-partner handoff, and greedy nearest-image (< 4.5 Å) matching.
export function createLiveProtonTracker(elements, initCoords, initCell = null, { maxHops = 250, keepHistory = false } = {}) {
  let topo = classifyWaterTopology(elements, initCoords, initCell);
  let nextTrackId = 0;
  let stepCounter = 0;
  let recentTracks = [];
  const allTracks = [];

  function reset(newCoords = initCoords, newCell = initCell) {
    if (newCoords && newCoords !== initCoords) {
      topo = classifyWaterTopology(elements, newCoords, newCell);
    }
    nextTrackId = 0;
    stepCounter = 0;
    recentTracks = [];
    allTracks.length = 0;
  }

  function update(coords, cell = initCell, frameIndex = stepCounter++) {
    const det = detectProtonDefects(elements, coords, cell, topo);
    if (!det.defects.length) {
      recentTracks = recentTracks.filter((tr) => frameIndex - tr.lastFrame <= TRACK_GRACE_FRAMES);
      return { ...det, frame: frameIndex, tracks: [] };
    }

    const pbc = makePbc(cell);
    const candidates = recentTracks.filter((tr) => frameIndex - tr.lastFrame <= TRACK_GRACE_FRAMES);
    const nD = det.defects.length;
    const matchedTrack = new Array(nD).fill(null);
    const usedTrack = new Set();

    // Pass 1: exact donor-oxygen match of same kind.
    for (let i = 0; i < nD; i++) {
      const d = det.defects[i];
      for (let j = 0; j < candidates.length; j++) {
        const tr = candidates[j];
        if (usedTrack.has(tr.trackId) || tr.kind !== d.kind) continue;
        if (tr.oxygen === d.oxygen) {
          matchedTrack[i] = tr;
          usedTrack.add(tr.trackId);
          break;
        }
      }
    }

    // Pass 2: Zundel partner handoff (O_a <-> O_b) or greedy nearest-image distance (< 4.5 Å).
    const pairs = [];
    for (let i = 0; i < nD; i++) {
      if (matchedTrack[i]) continue;
      const d = det.defects[i];
      const pD = coords[d.oxygen];
      for (let j = 0; j < candidates.length; j++) {
        const tr = candidates[j];
        if (usedTrack.has(tr.trackId) || tr.kind !== d.kind) continue;
        const pTr = coords[tr.oxygen];
        if (!pTr) continue;
        const d2 = micDist2(pD, pTr, pbc);
        if (d2 >= TRACK_MATCH_CUT2) continue;
        const isHandoff = tr.partner === d.oxygen || (d.partner >= 0 && d.partner === tr.oxygen);
        pairs.push({ i, tr, score: isHandoff ? d2 * 0.25 : d2 });
      }
    }
    pairs.sort((a, b) => a.score - b.score);
    for (let k = 0; k < pairs.length; k++) {
      const { i, tr } = pairs[k];
      if (matchedTrack[i] || usedTrack.has(tr.trackId)) continue;
      matchedTrack[i] = tr;
      usedTrack.add(tr.trackId);
    }

    const activeTracks = [];
    for (let i = 0; i < nD; i++) {
      const d = det.defects[i];
      let tr = matchedTrack[i];
      if (!tr) {
        const trackId = nextTrackId++;
        const colorIdx = trackId % PROTON_COLORS.length;
        tr = {
          trackId,
          colorIdx,
          kind: d.kind,
          oxygen: d.oxygen,
          partner: d.partner,
          isZundel: d.isZundel,
          startFrame: frameIndex,
          lastFrame: frameIndex,
          hops: [{ frame: frameIndex, oxygen: d.oxygen }],
        };
        if (keepHistory) allTracks.push(tr);
      } else {
        const hopped = tr.oxygen !== d.oxygen;
        tr.oxygen = d.oxygen;
        tr.partner = d.partner;
        tr.isZundel = d.isZundel;
        tr.lastFrame = frameIndex;
        if (hopped) {
          tr.hops.push({ frame: frameIndex, oxygen: d.oxygen });
          if (Number.isFinite(maxHops) && tr.hops.length > maxHops) {
            tr.hops.splice(0, tr.hops.length - maxHops);
          }
        }
      }
      d.trackId = tr.trackId;
      d.colorIdx = tr.colorIdx;
      d.color = d.kind === 'oh' ? OH_COLOR : PROTON_COLORS[tr.colorIdx];
      d.hops = tr.hops;
      activeTracks.push(tr);
    }

    // Keep active tracks plus still-within-grace recently vanished tracks.
    const nextRecent = [...activeTracks];
    for (let j = 0; j < candidates.length; j++) {
      const tr = candidates[j];
      if (!usedTrack.has(tr.trackId) && frameIndex - tr.lastFrame <= TRACK_GRACE_FRAMES) {
        nextRecent.push(tr);
      }
    }
    recentTracks = nextRecent;

    return { ...det, frame: frameIndex, tracks: activeTracks };
  }

  return {
    get topo() { return topo; },
    get hasWater() { return topo.hasWater; },
    update,
    reset,
    getAllTracks: () => allTracks,
  };
}

// Full-trajectory excess-proton & Grotthuss hopping analysis.
// Returns null when no H3O+ or OH- defects appear in any frame (zero overhead on neutral systems).
export function analyzeProtons(elements, frames, { times_fs, cells, cell } = {}) {
  const F = frames?.length ?? 0;
  if (!elements?.length || F === 0) return null;

  const cell0 = cells?.[0] ?? cell ?? null;
  const tracker = createLiveProtonTracker(elements, frames[0], cell0, { maxHops: Infinity, keepHistory: true });
  if (!tracker.hasWater) return null;

  const n_h3o = new Array(F);
  const n_zundel = new Array(F);
  const n_oh = new Array(F);
  const trackVisits = new Map(); // trackId -> [{ frame, oxygen }]

  let max_h3o = 0, max_oh = 0;
  let sumH3O = 0, sumZundel = 0;

  for (let f = 0; f < F; f++) {
    const frameCell = cells?.[f] ?? cell0;
    const st = tracker.update(frames[f], frameCell, f);
    n_h3o[f] = st.nH3O;
    n_zundel[f] = st.nZundel;
    n_oh[f] = st.nOH;
    if (st.nH3O > max_h3o) max_h3o = st.nH3O;
    if (st.nOH > max_oh) max_oh = st.nOH;
    sumH3O += st.nH3O;
    sumZundel += st.nZundel;

    for (let i = 0; i < st.defects.length; i++) {
      const d = st.defects[i];
      let visits = trackVisits.get(d.trackId);
      if (!visits) {
        visits = [];
        trackVisits.set(d.trackId, visits);
      }
      visits.push({ frame: f, oxygen: d.oxygen });
    }
  }

  if (max_h3o === 0 && max_oh === 0) return null;

  const halfStart = Math.floor(F / 2);
  let sum2nd = 0;
  for (let f = halfStart; f < F; f++) sum2nd += n_h3o[f];
  const mean_h3o_2nd_half = round(sum2nd / Math.max(1, F - halfStart), 2);
  const zundel_fraction = sumH3O > 0 ? round(sumZundel / sumH3O, 4) : 0;

  const allTracks = tracker.getAllTracks();
  const tracks = new Array(allTracks.length);
  const track_hops = new Array(allTracks.length);
  const uniqueOSet = new Set();
  let total_hops = 0;
  let net_hops = 0;
  const allHopEvents = [];

  for (let ti = 0; ti < allTracks.length; ti++) {
    const tr = allTracks[ti];
    tracks[tr.trackId] = {
      id: tr.trackId,
      colorIdx: tr.colorIdx,
      kind: tr.kind,
      start: tr.startFrame,
      end: tr.lastFrame,
    };
    track_hops[tr.trackId] = tr.hops.map((h) => [h.frame, h.oxygen]);

    const visits = trackVisits.get(tr.trackId) ?? [];
    if (!visits.length) continue;

    // Collapse contiguous frames on the same oxygen into dwell runs.
    const runs = [];
    for (let k = 0; k < visits.length; k++) {
      const v = visits[k];
      uniqueOSet.add(v.oxygen);
      const last = runs[runs.length - 1];
      if (last && last.oxygen === v.oxygen) {
        last.endFrame = v.frame;
        last.dwell++;
      } else {
        runs.push({ oxygen: v.oxygen, startFrame: v.frame, endFrame: v.frame, dwell: 1 });
      }
    }
    total_hops += Math.max(0, runs.length - 1);

    // Filter to settled visits (dwell >= 2 frames) and merge adjacent runs on the same O
    // separated only by 1-frame spikes.
    const settled = [];
    for (let k = 0; k < runs.length; k++) {
      const r = runs[k];
      if (r.dwell < 2) continue;
      const last = settled[settled.length - 1];
      if (last && last.oxygen === r.oxygen) {
        last.endFrame = r.endFrame;
        last.dwell += r.dwell;
      } else {
        settled.push({ ...r });
      }
    }

    if (settled.length >= 2) {
      let committedO = settled[0].oxygen;
      for (let k = 1; k < settled.length; k++) {
        const cur = settled[k];
        if (cur.oxygen === committedO) continue;
        // Skip immediate bounce-back rattling (O_a -> O_b -> O_a).
        if (k + 1 < settled.length && settled[k + 1].oxygen === committedO) continue;
        net_hops++;
        allHopEvents.push({
          frame: cur.startFrame,
          time_fs: Number.isFinite(times_fs?.[cur.startFrame]) ? round(times_fs[cur.startFrame], 3) : null,
          trackId: tr.trackId,
          colorIdx: tr.colorIdx,
          kind: tr.kind,
          fromO: committedO,
          toO: cur.oxygen,
          label: `O${committedO + 1} → O${cur.oxygen + 1}`,
        });
        committedO = cur.oxygen;
      }
    }
  }

  allHopEvents.sort((a, b) => a.frame - b.frame || a.trackId - b.trackId);
  let hop_events = allHopEvents;
  if (allHopEvents.length > 24) {
    // Keep up to 24 evenly distributed notable hops (always including first and last).
    hop_events = [];
    for (let k = 0; k < 24; k++) {
      hop_events.push(allHopEvents[Math.round((k * (allHopEvents.length - 1)) / 23)]);
    }
  }

  return {
    n_h3o,
    n_zundel,
    n_oh,
    max_h3o,
    max_oh,
    mean_h3o_2nd_half,
    zundel_fraction,
    total_hops,
    net_hops,
    unique_oxygens: uniqueOSet.size,
    hop_events,
    tracks,
    track_hops,
  };
}
