import { alignedView } from './alignment.mjs';
import { lattice } from './cell.mjs';
import { assignSecondarySeries, covalentNeighbors, findBackbone, loadDssp } from './secondary.mjs';

const MASS_O = 15.999;
const MASS_H = 1.008;
const MASS_H2O = MASS_O + 2 * MASS_H;
const H_COM_WEIGHT = MASS_H / MASS_H2O;
const AMU_A3_TO_G_CM3 = 1.6605390666;
const KB_J_PER_K = 1.380649e-23;
const YEH_HUMMER_XI = 2.837297;

// IAPWS-95 liquid water density [g/cm^3] at 0.1 MPa (1 bar), Wagner & Pruss, JPCRD 31, 387 (2002).
const IAPWS95_1BAR = [
  [275, 0.99994], [280, 0.99990], [285, 0.99949], [290, 0.99877], [295, 0.99777],
  [298.15, 0.99705], [300, 0.99656], [305, 0.99503], [310, 0.99333], [315, 0.99144],
  [320, 0.98938], [330, 0.98479], [340, 0.97957], [350, 0.97370], [360, 0.96725], [370, 0.96020],
];

function iapws95Density1Bar(T = 300) {
  const t = Number.isFinite(T) ? T : 300;
  if (t <= IAPWS95_1BAR[0][0]) return IAPWS95_1BAR[0][1];
  if (t >= IAPWS95_1BAR.at(-1)[0]) return IAPWS95_1BAR.at(-1)[1];
  for (let i = 0; i < IAPWS95_1BAR.length - 1; i++) {
    const [t0, r0] = IAPWS95_1BAR[i], [t1, r1] = IAPWS95_1BAR[i + 1];
    if (t >= t0 && t <= t1) return r0 + ((t - t0) / (t1 - t0)) * (r1 - r0);
  }
  return 0.99656;
}

// Experimental liquid water shear viscosity [mPa·s] at 0.1 MPa (0.890 mPa·s at 298.15 K, 0.854 at 300 K).
function waterViscosityMPaS(T = 300) {
  const t = Math.max(273.15, Math.min(373.15, Number.isFinite(T) ? T : 300));
  return 0.02414 * 10 ** (247.8 / (t - 140));
}

// Experimental liquid water self-diffusion coefficient [10^-5 cm^2/s] at 0.1 MPa (273-373 K),
// Holz, Heil & Sacco, Phys. Chem. Chem. Phys. 2, 4740 (2000): D(T) = D0 * (T/Ts - 1)^gamma
// (2.30 x 10^-5 cm^2/s at 298.15 K, matching Mills 1973; 2.41 x 10^-5 cm^2/s at 300 K).
function holzWaterDiffusion1e5(T = 298.15) {
  const t = Math.max(273.15, Math.min(373.15, Number.isFinite(T) ? T : 298.15));
  return 16.35 * (t / 215.05 - 1) ** 2.063;
}

// Check if a 3x3 cell is approximately cubic (within 5% edge ratio and 5 deg of 90 deg),
// as required for the cubic Yeh-Hummer constant xi = 2.837297.
function isNearlyCubic(cell) {
  if (!cell || cell.length !== 3) return false;
  const lens = cell.map((v) => Math.hypot(v[0], v[1], v[2]));
  const lo = Math.min(...lens), hi = Math.max(...lens);
  if (!(lo > 0) || hi / lo > 1.05) return false;
  const dot = (a, b) => a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
  for (const [i, j] of [[0, 1], [1, 2], [0, 2]]) {
    if (Math.abs(dot(cell[i], cell[j]) / (lens[i] * lens[j])) > 0.088) return false; // cos(85 deg) ~ 0.0872
  }
  return true;
}

// Yeh-Hummer finite-size periodic hydrodynamic self-diffusion correction [Å^2/ns]:
// ΔD_YH = ξ k_B T / (6 π η L), Yeh & Hummer, J. Phys. Chem. B 108, 15873 (2004).
function yehHummerDeltaA2Ns(T = 300, boxLA = 17.114) {
  if (!(boxLA > 0)) return 0;
  const t = Number.isFinite(T) && T > 0 ? T : 300;
  const etaPaS = waterViscosityMPaS(t) * 1e-3;
  const L_m = boxLA * 1e-10;
  const dM2S = (YEH_HUMMER_XI * KB_J_PER_K * t) / (6 * Math.PI * etaPaS * L_m);
  return dM2S * 1e11; // 1 m^2/s = 10^20 Å^2 / 10^9 ns = 10^11 Å^2/ns
}

const round = (v, digits = 4) => {
  const p = 10 ** digits;
  return Number.isFinite(v) ? Math.round(v * p) / p : v;
};

// a cell's volume, half its smallest height and the nearest image of a vector; null without a cell
function periodic(cell) {
  if (cell?.length !== 3 || !cell.every((r) => r?.length === 3 && r.every(Number.isFinite))) return null;
  let box;
  try { box = lattice(cell); } catch { return null; }
  const { volume, reciprocal, cart, fractions } = box;
  return {
    cell, reciprocal, cart, fractions, volume: Math.abs(volume),
    half: 0.5 / Math.max(...reciprocal.map((v) => Math.hypot(...v))),
    image: (from, to) => cart(fractions([to[0] - from[0], to[1] - from[1], to[2] - from[2]]).map((u) => u - Math.round(u))),
  };
}

function findWaterTriplets(elements, frame0, pbc) {
  if (!elements || elements.length < 24 || elements.length % 3 !== 0 || !frame0 || frame0.length !== elements.length)
    return null;
  const M = elements.length / 3;
  const bond2 = (o, h) => pbc.image(frame0[o], frame0[h]).reduce((sum, v) => sum + v * v, 0), max2 = 1.35 ** 2;
  const inOrder = Int32Array.from(elements, (_, i) => i);
  if (inOrder.every((i) => (i % 3 ? elements[i] === 'H' && bond2(i - (i % 3), i) <= max2 : elements[i] === 'O'))) return inOrder;
  const oxygens = inOrder.filter((i) => elements[i] === 'O'), hydrogens = inOrder.filter((i) => elements[i] === 'H');
  if (oxygens.length !== M || hydrogens.length !== 2 * M) return null;
  // else each oxygen's two nearest hydrogens
  const used = new Set(), out = [];
  for (const o of oxygens) {
    let near = [-1, -1], r = [max2, max2];
    for (const h of hydrogens) {
      const d2 = bond2(o, h);
      if (d2 < r[0]) { near = [h, near[0]]; r = [d2, r[0]]; }
      else if (d2 < r[1]) { near[1] = h; r[1] = d2; }
    }
    if (near.some((h) => h < 0 || used.has(h))) return null;
    near.forEach((h) => used.add(h));
    out.push(o, ...near);
  }
  return Int32Array.from(out);
}

function smoothRdf(r, gRaw, coreCutoff) {
  const sigma = 0.05, n = r.length, dr = r[1] - r[0];
  const half = Math.max(1, Math.round((3.5 * sigma) / dr));
  const weights = new Float64Array(2 * half + 1);
  for (let k = -half; k <= half; k++) weights[k + half] = Math.exp(-0.5 * ((k * dr) / sigma) ** 2);
  const out = new Array(n);
  for (let i = 0; i < n; i++) {
    if (r[i] < coreCutoff && gRaw[i] === 0) {
      out[i] = 0;
      continue;
    }
    let acc = 0, wSum = 0;
    const j0 = Math.max(0, i - half), j1 = Math.min(n - 1, i + half);
    for (let j = j0; j <= j1; j++) {
      const w = weights[j - i + half];
      acc += w * gRaw[j];
      wSum += w;
    }
    out[i] = round(wSum > 0 ? acc / wSum : 0, 4);
  }
  return out;
}

function findExtrema(r, g, lo, hi, mode = 'max') {
  let bestIdx = -1, bestVal = mode === 'max' ? -Infinity : Infinity;
  for (let i = 0; i < r.length; i++) {
    if (r[i] < lo || r[i] > hi) continue;
    if (mode === 'max' ? g[i] > bestVal : g[i] < bestVal) {
      bestVal = g[i];
      bestIdx = i;
    }
  }
  if (bestIdx < 0) return null;
  let rExt = r[bestIdx], gExt = g[bestIdx];
  if (bestIdx > 0 && bestIdx < r.length - 1) {
    const y0 = g[bestIdx - 1], y1 = g[bestIdx], y2 = g[bestIdx + 1];
    const denom = y0 - 2 * y1 + y2;
    if (Math.abs(denom) > 1e-9) {
      const delta = Math.max(-0.5, Math.min(0.5, (0.5 * (y0 - y2)) / denom));
      const dr = r[1] - r[0];
      rExt = r[bestIdx] + delta * dr;
      gExt = y1 - 0.25 * (y0 - y2) * delta;
    }
  }
  return { r: round(rExt, 3), g: round(gExt, 3) };
}

function computeMsd(comUnwrapped, F, M, timesFs, { boxLA = 17.114, temperatureK = 300, prodStart = 0, nearlyCubic = true } = {}) {
  const fStart = Math.max(0, Math.min(F - 4, prodStart));
  const Fp = F - fStart;
  if (Fp < 4 || !Array.isArray(timesFs) || timesFs.length !== F) return null;
  for (let f = fStart; f < F; f++) {
    if (!Number.isFinite(timesFs[f]) || (f > fStart && !(timesFs[f] > timesFs[f - 1]))) return null;
  }
  const tSlice = fStart > 0 ? timesFs.slice(fStart) : timesFs;
  const totalPs = (tSlice[Fp - 1] - tSlice[0]) / 1000;
  if (!(totalPs > 0)) return null;
  const eqDiscardedPs = fStart > 0 ? Math.max(0, (timesFs[fStart] - timesFs[0]) / 1000) : 0;
  const dt0 = tSlice[1] - tSlice[0];
  const isUniform = (len) => {
    const tol = Math.max(1e-3, 0.01 * dt0);
    for (let i = 0; i < len; i++) if (Math.abs(tSlice[i] - tSlice[0] - i * dt0) > tol) return false;
    return true;
  };
  const uniformFull = isUniform(Fp);
  const uniformPrefix = !uniformFull && Fp >= 5 && isUniform(Fp - 1);
  const uniform = uniformFull || uniformPrefix;
  const FpUse = uniformPrefix ? Fp - 1 : Fp;

  const tauPs = [0];
  const msdA2 = [0];
  // sum over molecules of the squared displacement between production frames f0 and f1
  const squared = (f0, f1) => {
    const a = (fStart + f0) * M * 3, b = (fStart + f1) * M * 3;
    let sum = 0;
    for (let k = 0; k < 3 * M; k += 3) {
      const dx = comUnwrapped[b + k] - comUnwrapped[a + k];
      const dy = comUnwrapped[b + k + 1] - comUnwrapped[a + k + 1];
      const dz = comUnwrapped[b + k + 2] - comUnwrapped[a + k + 2];
      sum += dx * dx + dy * dy + dz * dz;
    }
    return sum;
  };

  if (uniform) {
    const dtPs = dt0 / 1000;
    const maxLag = FpUse >= 10 ? Math.max(3, Math.floor(0.5 * (FpUse - 1))) : FpUse - 1;
    // Union of dense early lags, log-spaced lags (for log-log linearity across all decades), and linear lags
    const lagSet = new Set();
    const denseHead = Math.min(maxLag, 24);
    for (let l = 1; l <= denseHead; l++) lagSet.add(l);
    if (maxLag > 1) {
      const logMax = Math.log(maxLag);
      for (let k = 1; k <= 72; k++) lagSet.add(Math.min(maxLag, Math.max(1, Math.round(Math.exp((k / 72) * logMax)))));
      for (let k = 1; k <= 64; k++) lagSet.add(Math.min(maxLag, Math.max(1, Math.round((k * maxLag) / 64))));
    }
    const lagList = Array.from(lagSet).sort((a, b) => a - b);
    for (const l of lagList) {
      const origins = FpUse - l;
      let acc = 0;
      for (let f = 0; f < origins; f++) acc += squared(f, f + l);
      tauPs.push(round(l * dtPs, 5));
      msdA2.push(round(acc / (origins * M), 5));
    }
  } else {
    const maxLagPs = Fp >= 10 ? 0.5 * totalPs : totalPs;
    const nBins = Math.min(60, Fp - 1);
    const bw = maxLagPs / nBins;
    const tauSum = new Float64Array(nBins), msdSum = new Float64Array(nBins), cnt = new Int32Array(nBins);
    for (let f0 = 0; f0 < Fp - 1; f0++) {
      for (let f1 = f0 + 1; f1 < Fp; f1++) {
        const dtPs = (tSlice[f1] - tSlice[f0]) / 1000;
        if (dtPs > maxLagPs * 1.001) break;
        const b = Math.min(nBins - 1, Math.max(0, Math.floor((dtPs - 1e-9) / bw)));
        tauSum[b] += dtPs;
        msdSum[b] += squared(f0, f1) / M;
        cnt[b]++;
      }
    }
    for (let b = 0; b < nBins; b++) {
      if (cnt[b] > 0) {
        tauPs.push(round(tauSum[b] / cnt[b], 5));
        msdA2.push(round(msdSum[b] / cnt[b], 5));
      }
    }
  }

  if (tauPs.length < 4) return null;
  const tauEnd = tauPs.at(-1);
  // Match paper/04_liquids/MSD fit window (~26-300 ps) on long runs, or late diffusive window on shorter runs
  const targetStart = tauEnd >= 100
    ? Math.min(26, 0.2 * tauEnd)
    : tauEnd >= 15
      ? Math.max(5.0, 0.25 * tauEnd)
      : 0.30 * tauEnd;
  const targetEnd = tauEnd >= 400 ? Math.min(300, tauEnd) : tauEnd;
  let fitIdx = [];
  for (let i = 1; i < tauPs.length; i++) if (tauPs[i] >= targetStart && tauPs[i] <= targetEnd + 1e-6) fitIdx.push(i);
  if (fitIdx.length < 3) {
    fitIdx = Array.from({ length: Math.min(tauPs.length - 1, 3) }, (_, k) => tauPs.length - 3 + k).filter((i) => i >= 1);
  }

  let sx = 0, sy = 0, sxx = 0, sxy = 0;
  let lx = 0, ly = 0, lxx = 0, lxy = 0, lCount = 0;
  for (const i of fitIdx) {
    const x = tauPs[i], y = msdA2[i];
    sx += x; sy += y; sxx += x * x; sxy += x * y;
    if (x > 0 && y > 1e-9) {
      const u = Math.log(x), v = Math.log(y);
      lx += u; ly += v; lxx += u * u; lxy += u * v;
      lCount++;
    }
  }
  const mFit = fitIdx.length;
  const denom = mFit * sxx - sx * sx;
  const slope = Math.abs(denom) > 1e-12 ? (mFit * sxy - sx * sy) / denom : 0;
  const intercept = (sy - slope * sx) / mFit;
  let ssRes = 0, ssTot = 0;
  const yMean = sy / mFit;
  for (const i of fitIdx) {
    const y = msdA2[i], yh = slope * tauPs[i] + intercept;
    ssRes += (y - yh) ** 2;
    ssTot += (y - yMean) ** 2;
  }
  const r2 = ssTot > 1e-12 ? 1 - ssRes / ssTot : 1;
  const lDenom = lCount * lxx - lx * lx;
  const alpha = lCount >= 2 && Math.abs(lDenom) > 1e-12 ? (lCount * lxy - lx * ly) / lDenom : null;

  const fitStartPs = tauPs[fitIdx[0]];
  const fitEndPs = tauPs[fitIdx.at(-1)];
  const anchorTauPs = Math.sqrt(Math.max(1e-6, fitStartPs * fitEndPs));
  const anchorMsdA2 = lCount >= 2 && alpha !== null
    ? Math.exp(ly / lCount + alpha * (Math.log(anchorTauPs) - lx / lCount))
    : Math.max(1e-6, slope * anchorTauPs + intercept);

  const dPbcA2Ps = Math.max(0, slope / 6);
  const dPbcA2Ns = dPbcA2Ps * 1000;
  const dYhDeltaA2Ns = nearlyCubic ? yehHummerDeltaA2Ns(temperatureK, boxLA) : null;
  const dYhA2Ns = dYhDeltaA2Ns !== null ? dPbcA2Ns + dYhDeltaA2Ns : null;
  const expDT = Math.max(273.15, Math.min(373.15, Number.isFinite(temperatureK) ? temperatureK : 298.15));
  const expD1e5 = holzWaterDiffusion1e5(expDT);

  return {
    tau_ps: tauPs,
    msd_A2: msdA2,
    D_1e5_cm2_s: round(dPbcA2Ps * 10, 3),
    D_A2_ns: round(dPbcA2Ns, 1),
    ...(dYhA2Ns !== null ? {
      D_yh_1e5_cm2_s: round(dYhA2Ns / 100, 3),
      D_yh_A2_ns: round(dYhA2Ns, 1),
      D_yh_delta_A2_ns: round(dYhDeltaA2Ns, 1),
    } : {}),
    eta_mPa_s: round(waterViscosityMPaS(temperatureK), 3),
    exp_D_1e5_cm2_s: round(expD1e5, 3),
    exp_D_T_K: round(expDT, 1),
    fit_slope_A2_ps: round(slope, 5),
    fit_intercept_A2: round(intercept, 5),
    fit_start_ps: fitStartPs,
    fit_end_ps: fitEndPs,
    anchor_tau_ps: round(anchorTauPs, 5),
    anchor_msd_A2: round(anchorMsdA2, 5),
    alpha: alpha !== null ? round(alpha, 2) : null,
    r2: round(r2, 4),
    equilibration_discarded_ps: round(eqDiscardedPs, 4),
    production_ps: round(totalPs, 4),
  };
}

// Fast molecule-level pair counter with fractional 3D cell-linked list (when box >= 3 cutoffs),
// O-O distance pre-filtering (using exact torus triangle inequality rOO <= rMax + 2.2 Å),
// pure-Cartesian inner-shell fast path, plus simultaneous Luzar-Chandler H-bond counting and
// Errington-Debenedetti tetrahedral order parameter q.
const HBOND_R_OO2 = 3.5 * 3.5;
const HBOND_COS_HOO = Math.cos((30 * Math.PI) / 180);

function countWaterFrame(oFrac, hVecs, pbc, rMax, rMax2, invDr, nBins, { rawOO, rawOH, rawHH }) {
  const M = oFrac.length / 3;
  const [[ax, ay, az], [bx, by, bz], [cx, cy, cz]] = pbc.cell;
  const [[r00, r01, r02], [r10, r11, r12], [r20, r21, r22]] = pbc.reciprocal;
  const rOO = Math.max(rMax + 2.7, 4.5);
  const rOO2 = rOO * rOO;
  const safeInner = Math.max(0, pbc.half - 2.7);
  const safeInner2 = safeInner * safeInner;

  // Per-molecule 4 nearest O neighbors for tetrahedral order q (distances squared + unit vectors)
  const nnD2 = new Float64Array(4 * M).fill(Infinity);
  const nnVec = new Float64Array(12 * M);
  let hbonds = 0;

  // Build fractional 3D cell grid when each axis fits at least 3 cells of width rOO
  const hx = 1 / Math.hypot(r00, r01, r02);
  const hy = 1 / Math.hypot(r10, r11, r12);
  const hz = 1 / Math.hypot(r20, r21, r22);
  const nx = Math.max(1, Math.floor(hx / rOO));
  const ny = Math.max(1, Math.floor(hy / rOO));
  const nz = Math.max(1, Math.floor(hz / rOO));
  const useGrid = nx >= 3 || ny >= 3 || nz >= 3;

  const hLen = new Float64Array(2 * M);
  for (let m = 0; m < M; m++) {
    const b = 6 * m;
    hLen[2 * m] = Math.hypot(hVecs[b], hVecs[b + 1], hVecs[b + 2]) || 1;
    hLen[2 * m + 1] = Math.hypot(hVecs[b + 3], hVecs[b + 4], hVecs[b + 5]) || 1;
  }

  const recordNN = (m, d2, vx, vy, vz, invD) => {
    const off = 4 * m;
    let worst = -1, worstD2 = d2;
    for (let k = 0; k < 4; k++) {
      if (nnD2[off + k] > worstD2) { worstD2 = nnD2[off + k]; worst = k; }
    }
    if (worst >= 0) {
      nnD2[off + worst] = d2;
      const vo = 12 * m + 3 * worst;
      nnVec[vo] = vx * invD; nnVec[vo + 1] = vy * invD; nnVec[vo + 2] = vz * invD;
    }
  };

  const micAdd = (dx, dy, dz, arr) => {
    let u = dx * r00 + dy * r01 + dz * r02;
    let v = dx * r10 + dy * r11 + dz * r12;
    let w = dx * r20 + dy * r21 + dz * r22;
    u -= Math.round(u); v -= Math.round(v); w -= Math.round(w);
    const sx = u * ax + v * bx + w * cx;
    const sy = u * ay + v * by + w * cy;
    const sz = u * az + v * bz + w * cz;
    const d2 = sx * sx + sy * sy + sz * sz;
    if (d2 < rMax2) {
      const bin = (Math.sqrt(d2) * invDr) | 0;
      if (bin < nBins) arr[bin]++;
    }
  };

  const visitPair = (m1, m2) => {
    const p1 = 3 * m1, p2 = 3 * m2;
    let u = oFrac[p2] - oFrac[p1], v = oFrac[p2 + 1] - oFrac[p1 + 1], w = oFrac[p2 + 2] - oFrac[p1 + 2];
    u -= Math.round(u); v -= Math.round(v); w -= Math.round(w);
    const dx = u * ax + v * bx + w * cx;
    const dy = u * ay + v * by + w * cy;
    const dz = u * az + v * bz + w * cz;
    const d2 = dx * dx + dy * dy + dz * dz;
    if (d2 >= rOO2 || d2 <= 1e-12) return;

    const d = Math.sqrt(d2), invD = 1 / d;
    if (nBins > 0 && d2 < rMax2) {
      const bin = (d * invDr) | 0;
      if (bin < nBins) rawOO[bin]++;
    }

    // Track 4 nearest O neighbors for both m1 and m2
    recordNN(m1, d2, dx, dy, dz, invD);
    recordNN(m2, d2, -dx, -dy, -dz, invD);

    const b1 = 6 * m1, b2 = 6 * m2;
    const h10x = hVecs[b1], h10y = hVecs[b1 + 1], h10z = hVecs[b1 + 2];
    const h11x = hVecs[b1 + 3], h11y = hVecs[b1 + 4], h11z = hVecs[b1 + 5];
    const h20x = hVecs[b2], h20y = hVecs[b2 + 1], h20z = hVecs[b2 + 2];
    const h21x = hVecs[b2 + 3], h21y = hVecs[b2 + 4], h21z = hVecs[b2 + 5];

    // Luzar-Chandler H-bond check: r_OO <= 3.5 Å and cos(angle(H-O_d..O_a)) >= cos(30 deg)
    if (d2 <= HBOND_R_OO2) {
      const c10 = (h10x * dx + h10y * dy + h10z * dz) * invD / hLen[2 * m1];
      const c11 = (h11x * dx + h11y * dy + h11z * dz) * invD / hLen[2 * m1 + 1];
      const c20 = -(h20x * dx + h20y * dy + h20z * dz) * invD / hLen[2 * m2];
      const c21 = -(h21x * dx + h21y * dy + h21z * dz) * invD / hLen[2 * m2 + 1];
      if (c10 >= HBOND_COS_HOO) hbonds++;
      if (c11 >= HBOND_COS_HOO) hbonds++;
      if (c20 >= HBOND_COS_HOO) hbonds++;
      if (c21 >= HBOND_COS_HOO) hbonds++;
    }

    if (nBins <= 0) return;

    // 4 O-H pairs and 4 H-H pairs
    if (d2 < safeInner2) {
      // Strictly inside minimum-image safe sphere: direct Cartesian offsets need zero re-wrapping
      const addCart = (ex, ey, ez, arr) => {
        const s2 = ex * ex + ey * ey + ez * ez;
        if (s2 < rMax2) {
          const bin = (Math.sqrt(s2) * invDr) | 0;
          if (bin < nBins) arr[bin]++;
        }
      };
      addCart(dx + h20x, dy + h20y, dz + h20z, rawOH);
      addCart(dx + h21x, dy + h21y, dz + h21z, rawOH);
      addCart(dx - h10x, dy - h10y, dz - h10z, rawOH);
      addCart(dx - h11x, dy - h11y, dz - h11z, rawOH);
      addCart(dx + h20x - h10x, dy + h20y - h10y, dz + h20z - h10z, rawHH);
      addCart(dx + h21x - h10x, dy + h21y - h10y, dz + h21z - h10z, rawHH);
      addCart(dx + h20x - h11x, dy + h20y - h11y, dz + h20z - h11z, rawHH);
      addCart(dx + h21x - h11x, dy + h21y - h11y, dz + h21z - h11z, rawHH);
    } else {
      micAdd(dx + h20x, dy + h20y, dz + h20z, rawOH);
      micAdd(dx + h21x, dy + h21y, dz + h21z, rawOH);
      micAdd(dx - h10x, dy - h10y, dz - h10z, rawOH);
      micAdd(dx - h11x, dy - h11y, dz - h11z, rawOH);
      micAdd(dx + h20x - h10x, dy + h20y - h10y, dz + h20z - h10z, rawHH);
      micAdd(dx + h21x - h10x, dy + h21y - h10y, dz + h21z - h10z, rawHH);
      micAdd(dx + h20x - h11x, dy + h20y - h11y, dz + h20z - h11z, rawHH);
      micAdd(dx + h21x - h11x, dy + h21y - h11y, dz + h21z - h11z, rawHH);
    }
  };

  if (useGrid) {
    const head = new Int32Array(nx * ny * nz).fill(-1);
    const next = new Int32Array(M);
    const cxArr = new Int32Array(M), cyArr = new Int32Array(M), czArr = new Int32Array(M);
    for (let m = 0; m < M; m++) {
      let fx = oFrac[3 * m]; fx -= Math.floor(fx);
      let fy = oFrac[3 * m + 1]; fy -= Math.floor(fy);
      let fz = oFrac[3 * m + 2]; fz -= Math.floor(fz);
      const ix = Math.min(nx - 1, Math.floor(fx * nx));
      const iy = Math.min(ny - 1, Math.floor(fy * ny));
      const iz = Math.min(nz - 1, Math.floor(fz * nz));
      cxArr[m] = ix; cyArr[m] = iy; czArr[m] = iz;
      const cid = (ix * ny + iy) * nz + iz;
      next[m] = head[cid]; head[cid] = m;
    }
    const dxRange = nx >= 3 ? [-1, 0, 1] : Array.from({ length: nx }, (_, i) => i);
    const dyRange = ny >= 3 ? [-1, 0, 1] : Array.from({ length: ny }, (_, i) => i);
    const dzRange = nz >= 3 ? [-1, 0, 1] : Array.from({ length: nz }, (_, i) => i);
    for (let m1 = 0; m1 < M; m1++) {
      const ix = cxArr[m1], iy = cyArr[m1], iz = czArr[m1];
      for (let a = 0; a < dxRange.length; a++) {
        const jx = nx >= 3 ? (ix + dxRange[a] + nx) % nx : dxRange[a];
        for (let b = 0; b < dyRange.length; b++) {
          const jy = ny >= 3 ? (iy + dyRange[b] + ny) % ny : dyRange[b];
          for (let c = 0; c < dzRange.length; c++) {
            const jz = nz >= 3 ? (iz + dzRange[c] + nz) % nz : dzRange[c];
            for (let m2 = head[(jx * ny + jy) * nz + jz]; m2 !== -1; m2 = next[m2]) {
              if (m2 > m1) visitPair(m1, m2);
            }
          }
        }
      }
    }
  } else {
    for (let m1 = 0; m1 < M - 1; m1++) {
      for (let m2 = m1 + 1; m2 < M; m2++) visitPair(m1, m2);
    }
  }

  // Compute mean Errington-Debenedetti tetrahedral order q across molecules with 4 neighbors
  let qSum = 0, qCount = 0;
  for (let m = 0; m < M; m++) {
    const off = 4 * m;
    if (!Number.isFinite(nnD2[off]) || !Number.isFinite(nnD2[off + 1]) || !Number.isFinite(nnD2[off + 2]) || !Number.isFinite(nnD2[off + 3])) continue;
    const vo = 12 * m;
    let s = 0;
    for (let j = 0; j < 3; j++) {
      const jx = nnVec[vo + 3 * j], jy = nnVec[vo + 3 * j + 1], jz = nnVec[vo + 3 * j + 2];
      for (let k = j + 1; k < 4; k++) {
        const cosPsi = jx * nnVec[vo + 3 * k] + jy * nnVec[vo + 3 * k + 1] + jz * nnVec[vo + 3 * k + 2];
        const term = cosPsi + 1 / 3;
        s += term * term;
      }
    }
    qSum += 1 - (3 / 8) * s;
    qCount++;
  }
  return { hbonds, qSum, qCount };
}

export function analyzeWater(structure, frames, { times_fs, cells, temperature_K = 300 } = {}) {
  const F = frames?.length ?? 0;
  if (!F) return null;
  const pbc0 = periodic(cells?.[0] ?? structure?.cell);
  if (!pbc0) return null;
  const triplets = findWaterTriplets(structure?.elements, frames[0], pbc0);
  if (!triplets) return null;
  const M = triplets.length / 3;
  const targetT = Number.isFinite(temperature_K) && temperature_K > 0 ? temperature_K : 300;

  // Discard initial 25% equilibration window on all multi-frame MD trajectories (F >= 8)
  const prodStart = F >= 8 ? Math.max(1, Math.floor(0.25 * F)) : 0;

  // up to 200 evenly spaced production frames for the RDFs
  const production = F - prodStart, picked = Math.min(200, production);
  const sampled = new Set(Array.from({ length: picked }, (_, k) =>
    prodStart + (picked < production ? Math.round((k * (production - 1)) / (picked - 1)) : k)));

  const boxes = frames.map((_, f) => (cells?.[f] && periodic(cells[f])) || pbc0);
  const dr = 0.05;
  const minHalf = Math.min(...(cells?.length === F ? boxes : [pbc0]).map((b) => b.half));
  // Never exceed inscribed half-height minHalf, or pairs in (minHalf, rMax] are missed while shells stay full.
  const rMax = Math.min(8.0, Math.floor(minHalf * 20) / 20);
  const hasRdf = rMax >= 2.0;
  const nBins = hasRdf ? Math.round(rMax / dr) : 0;
  const invDr = 1 / dr;
  const rMax2 = (nBins * dr) ** 2;
  const rawOO = new Float64Array(nBins), rawOH = new Float64Array(nBins), rawHH = new Float64Array(nBins);

  const densitySeries = boxes.map((b) => round((M * MASS_H2O * AMU_A3_TO_G_CM3) / b.volume, 5));
  const comUnwrapped = new Float64Array(F * M * 3);
  let beforeFrac = null, prevBox = null;
  const oFrac = new Float64Array(3 * M);
  const hVecs = new Float64Array(6 * M);
  let volSumRdf = 0, invVolSumRdf = 0, totalHbonds = 0, totalQSum = 0, totalQCount = 0;

  for (let f = 0; f < F; f++) {
    const frame = frames[f], pbc = boxes[f], base = f * M * 3;
    const curFrac = new Array(M), drift = [0, 0, 0];
    const midCell = prevBox ? prevBox.cell.map((row, a) => row.map((v, b) => 0.5 * (v + pbc.cell[a][b]))) : pbc.cell;
    const isSampled = sampled.has(f);
    for (let m = 0; m < M; m++) {
      const O = frame[triplets[3 * m]];
      const d1 = pbc.image(O, frame[triplets[3 * m + 1]]), d2 = pbc.image(O, frame[triplets[3 * m + 2]]);
      const center = [O[0] + H_COM_WEIGHT * (d1[0] + d2[0]), O[1] + H_COM_WEIGHT * (d1[1] + d2[1]), O[2] + H_COM_WEIGHT * (d1[2] + d2[2])];
      const frac = pbc.fractions(center);
      curFrac[m] = frac;
      let step;
      if (f) {
        const df0 = frac[0] - beforeFrac[m][0], df1 = frac[1] - beforeFrac[m][1], df2 = frac[2] - beforeFrac[m][2];
        const u0 = df0 - Math.round(df0), u1 = df1 - Math.round(df1), u2 = df2 - Math.round(df2);
        step = [
          u0 * midCell[0][0] + u1 * midCell[1][0] + u2 * midCell[2][0],
          u0 * midCell[0][1] + u1 * midCell[1][1] + u2 * midCell[2][1],
          u0 * midCell[0][2] + u1 * midCell[1][2] + u2 * midCell[2][2],
        ];
      } else {
        step = center;
      }
      for (let k = 0; k < 3; k++) {
        const at = base + 3 * m + k;
        comUnwrapped[at] = step[k] + (f ? comUnwrapped[at - 3 * M] : 0);
        drift[k] += comUnwrapped[at] / M;
      }
      if (isSampled) {
        const of = pbc.fractions(O);
        oFrac[3 * m] = of[0]; oFrac[3 * m + 1] = of[1]; oFrac[3 * m + 2] = of[2];
        hVecs[6 * m] = d1[0]; hVecs[6 * m + 1] = d1[1]; hVecs[6 * m + 2] = d1[2];
        hVecs[6 * m + 3] = d2[0]; hVecs[6 * m + 4] = d2[1]; hVecs[6 * m + 5] = d2[2];
      }
    }
    beforeFrac = curFrac;
    prevBox = pbc;
    // displacements are about the box's centre of mass
    for (let at = 0; at < 3 * M; at++) comUnwrapped[base + at] -= drift[at % 3];
    if (!isSampled) continue;

    volSumRdf += pbc.volume;
    invVolSumRdf += 1 / pbc.volume;
    const stats = countWaterFrame(oFrac, hVecs, pbc, rMax, rMax2, invDr, nBins, { rawOO, rawOH, rawHH });
    totalHbonds += stats.hbonds;
    totalQSum += stats.qSum;
    totalQCount += stats.qCount;
  }
  const nRdf = sampled.size;

  // Normalize RDFs using exact ensemble average <1/V> under NPT
  const meanVolRdf = volSumRdf / Math.max(1, nRdf);
  const meanInvVolRdf = invVolSumRdf / Math.max(1, nRdf);
  let rdf = null;
  if (hasRdf) {
    const rGrid = Array.from({ length: nBins }, (_, b) => round((b + 0.5) * dr, 3));
    const pairsOO = 0.5 * M * (M - 1);
    const pairsInter = 2 * M * (M - 1);
    const gOORaw = new Float64Array(nBins);
    const gOHRaw = new Float64Array(nBins);
    const gHHRaw = new Float64Array(nBins);
    for (let b = 0; b < nBins; b++) {
      const r0 = b * dr, r1 = (b + 1) * dr;
      const shell = (4 / 3) * Math.PI * (r1 ** 3 - r0 ** 3);
      const volFrac = shell * meanInvVolRdf;
      gOORaw[b] = rawOO[b] / (nRdf * pairsOO * volFrac);
      gOHRaw[b] = rawOH[b] / (nRdf * pairsInter * volFrac);
      gHHRaw[b] = rawHH[b] / (nRdf * pairsInter * volFrac);
    }

    const shown = (raw, core) => (nRdf * M >= 3000 ? Array.from(raw, (v) => round(v, 4)) : smoothRdf(rGrid, raw, core));
    const gOO = shown(gOORaw, 2.2), gOH = shown(gOHRaw, 1.3), gHH = shown(gHHRaw, 1.55);

    const ooPeak = findExtrema(rGrid, gOO, 2.45, Math.min(3.15, rMax), 'max') ?? { r: 2.8, g: 0 };
    const ooMin = findExtrema(rGrid, gOO, Math.max(3.15, ooPeak.r + 0.25), Math.min(3.85, rMax), 'min') ?? { r: Math.min(3.36, rMax), g: 0 };
    const ohPeak = findExtrema(rGrid, gOH, 1.45, Math.min(2.35, rMax), 'max') ?? { r: 1.85, g: 0 };
    const hhPeak = findExtrema(rGrid, gHH, 1.95, Math.min(2.9, rMax), 'max') ?? { r: 2.4, g: 0 };

    let cnPairs = 0;
    for (let b = 0; b < nBins; b++) {
      const r0 = b * dr, r1 = (b + 1) * dr;
      if (r1 <= ooMin.r) cnPairs += rawOO[b];
      else if (r0 < ooMin.r) cnPairs += rawOO[b] * ((ooMin.r - r0) / dr);
      else break;
    }
    const ooCn = round((2 * cnPairs) / (nRdf * M), 2);
    rdf = {
      r: rGrid,
      g_OO: gOO,
      g_OH: gOH,
      g_HH: gHH,
      oo_peak_g: ooPeak.g,
      oo_peak_r: ooPeak.r,
      oo_min_g: ooMin.g,
      oo_min_r: ooMin.r,
      oo_cn: ooCn,
      oh_peak_g: ohPeak.g,
      oh_peak_r: ohPeak.r,
      hh_peak_g: hhPeak.g,
      hh_peak_r: hhPeak.r,
    };
  }

  // Mass density statistics over production window [prodStart..F-1]
  const prodDensities = densitySeries.slice(prodStart);
  let rhoMin = Infinity, rhoMax = -Infinity, rhoSum = 0, rhoSum2 = 0;
  for (const r of prodDensities) {
    if (r < rhoMin) rhoMin = r;
    if (r > rhoMax) rhoMax = r;
    rhoSum += r;
    rhoSum2 += r * r;
  }
  const rhoMean = rhoSum / Math.max(1, prodDensities.length);
  const rhoStd = Math.sqrt(Math.max(0, rhoSum2 / Math.max(1, prodDensities.length) - rhoMean * rhoMean));
  const isNpt = F > 1 && rhoMax - rhoMin > 1e-4;
  const expRhoT = Math.max(273.15, Math.min(370, Number.isFinite(targetT) ? targetT : 300));
  const expRho = iapws95Density1Bar(expRhoT);
  const densityInfo = {
    is_npt: isNpt,
    series_g_cm3: densitySeries,
    mean_g_cm3: round(rhoMean, 4),
    std_g_cm3: round(rhoStd, 4),
    exp_g_cm3: round(expRho, 4),
    exp_T_K: round(expRhoT, 1),
    deviation_pct: round(((rhoMean - expRho) / expRho) * 100, 2),
  };

  const meanBoxLA = Math.cbrt(meanVolRdf);
  const hasTimes = Array.isArray(times_fs) && times_fs.length === F;
  const nearlyCubic = isNearlyCubic(boxes[prodStart]?.cell ?? pbc0.cell);
  const hbondsPerWater = nRdf > 0 && M > 0 ? round((2 * totalHbonds) / (nRdf * M), 2) : null;
  const tetrahedralQ = totalQCount > 0 ? round(totalQSum / totalQCount, 3) : null;

  return {
    molecules: M,
    frames_analyzed: nRdf,
    total_frames: F,
    production_start_frame: prodStart,
    equilibration_duration_fs: prodStart > 0 && hasTimes ? Math.max(0, times_fs[prodStart] - times_fs[0]) : 0,
    production_duration_fs: hasTimes && F > prodStart ? Math.max(0, times_fs[F - 1] - times_fs[prodStart]) : 0,
    box_L_A: round(meanBoxLA, 3),
    target_T_K: round(targetT, 1),
    density_g_cm3: round(rhoMean, 4),
    density: densityInfo,
    structure_order: {
      hbonds_per_water: hbondsPerWater,
      tetrahedral_q: tetrahedralQ,
    },
    rdf,
    msd: computeMsd(comUnwrapped, F, M, times_fs, { boxLA: meanBoxLA, temperatureK: targetT, prodStart, nearlyCubic }),
  };
}

// General peptide DSSP via backbone perception + batched MDTraj DSSP for any chain >= 10 residues.
async function peptideDssp(structure, frames) {
  const protein = findBackbone(structure.elements, covalentNeighbors(structure.elements, frames[0]));
  const longChains = protein?.chains.filter((c) => c.residues.length >= 10) ?? [];
  if (!longChains.length) return null;
  await loadDssp();
  const series = assignSecondarySeries({ chains: longChains }, frames);
  if (!series) return null;
  const alphabet = Array.from('HGTCBEIS');
  let offset = 0;
  const perChain = longChains.map((c, idx) => {
    const count = c.residues.length, start = offset;
    offset += count;
    const fractions = Object.fromEntries(alphabet.map((code) => [
      code,
      series.map((row) => {
        let hits = 0;
        for (let r = 0; r < count; r++) if (row[start + r] === code) hits++;
        return hits / count;
      }),
    ]));
    return {
      method: 'DSSP (MDTraj)',
      residue_count: count,
      ...(longChains.length > 1 ? { label: 'Chain ' + (idx < 26 ? String.fromCharCode(65 + idx) : String(idx + 1)) } : {}),
      fractions,
    };
  });
  return perChain.length === 1 ? { peptide: perChain[0] } : { peptides: perChain };
}

export async function analyzeFrames(structure, frames, options = {}) {
  const heavy = structure.elements.flatMap((el, i) => (el === 'H' ? [] : [i]));
  if (!heavy.length) return {};
  const reference = frames[0];
  if (structure.cell || options.cells?.length) {
    const water = analyzeWater(structure, frames, options);
    if (water) return { heavy_atom_count: heavy.length, water };
    const pbc0 = periodic(options.cells?.[0] ?? structure.cell);
    const boxes = frames.map((_, f) => (options.cells?.[f] && periodic(options.cells[f])) || pbc0);
    const unwrapped = heavy.map((i) => [...reference[i]]);
    let prevFrac = boxes[0] ? heavy.map((i) => boxes[0].fractions(reference[i])) : null;
    const displacement = [0];
    for (let f = 1; f < frames.length; f++) {
      const prev = frames[f - 1], cur = frames[f], pbc = boxes[f], prevBox = boxes[f - 1];
      const curFrac = pbc ? heavy.map((i) => pbc.fractions(cur[i])) : null;
      const midCell = pbc && prevBox ? prevBox.cell.map((row, a) => row.map((v, b) => 0.5 * (v + pbc.cell[a][b]))) : pbc?.cell;
      let squared = 0;
      for (let h = 0; h < heavy.length; h++) {
        const i = heavy[h];
        let step;
        if (curFrac && prevFrac && midCell) {
          const u0 = curFrac[h][0] - prevFrac[h][0], u1 = curFrac[h][1] - prevFrac[h][1], u2 = curFrac[h][2] - prevFrac[h][2];
          const w0 = u0 - Math.round(u0), w1 = u1 - Math.round(u1), w2 = u2 - Math.round(u2);
          step = [
            w0 * midCell[0][0] + w1 * midCell[1][0] + w2 * midCell[2][0],
            w0 * midCell[0][1] + w1 * midCell[1][1] + w2 * midCell[2][1],
            w0 * midCell[0][2] + w1 * midCell[1][2] + w2 * midCell[2][2],
          ];
        } else {
          step = pbc ? pbc.image(prev[i], cur[i]) : [cur[i][0] - prev[i][0], cur[i][1] - prev[i][1], cur[i][2] - prev[i][2]];
        }
        for (let k = 0; k < 3; k++) {
          unwrapped[h][k] += step[k];
          squared += (unwrapped[h][k] - reference[i][k]) ** 2;
        }
      }
      prevFrac = curFrac;
      displacement.push(Math.sqrt(squared / heavy.length));
    }
    let dssp = null;
    const range = Array.isArray(structure.focus_range) && structure.focus_range.length === 2 ? structure.focus_range : null;
    if (range) {
      const [lo, hi] = range;
      if (Number.isInteger(lo) && Number.isInteger(hi) && lo >= 0 && hi > lo && hi <= structure.elements.length) {
        const subStruct = { elements: structure.elements.slice(lo, hi) };
        const subFrames = frames.map((frame, f) => {
          const pbc = boxes[f];
          const out = new Array(hi - lo);
          out[0] = frame[lo];
          for (let k = 1; k < hi - lo; k++) {
            if (pbc) {
              const step = pbc.image(frame[lo + k - 1], frame[lo + k]);
              out[k] = [out[k - 1][0] + step[0], out[k - 1][1] + step[1], out[k - 1][2] + step[2]];
            } else {
              out[k] = frame[lo + k];
            }
          }
          return out;
        });
        dssp = await peptideDssp(subStruct, subFrames).catch(() => null);
      }
    }
    return { ...(dssp ?? {}), displacement, heavy_atom_count: heavy.length };
  }
  const rmsd = frames.map((frame) => {
    const rotated = alignedView(frame, reference, structure.elements).positions;
    const mean = [0, 0, 0];
    for (const i of heavy)
      for (let k = 0; k < 3; k++) mean[k] += (rotated[i][k] - reference[i][k]) / heavy.length;
    let squared = 0;
    for (const i of heavy)
      for (let k = 0; k < 3; k++) squared += (rotated[i][k] - reference[i][k] - mean[k]) ** 2;
    return Math.sqrt(squared / heavy.length);
  });
  const dssp = await peptideDssp(structure, frames).catch(() => null);
  return { ...(dssp ?? {}), rmsd, heavy_atom_count: heavy.length };
}
