import { alignedView } from './alignment.mjs';
import { lattice } from './cell.mjs';
import { assignSecondary, loadDssp } from './secondary.mjs';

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
    cell, reciprocal, volume: Math.abs(volume),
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

function computeMsd(comUnwrapped, F, M, timesFs, { boxLA = 17.114, temperatureK = 300, prodStart = 0 } = {}) {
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
  const uniform = tSlice.every((t, i) => Math.abs(t - tSlice[0] - i * dt0) <= Math.max(1e-3, 0.01 * dt0));
  const maxLagPs = Fp >= 10 ? 0.5 * totalPs : totalPs;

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
    const maxLag = Fp >= 10 ? Math.max(3, Math.floor(0.5 * (Fp - 1))) : Fp - 1;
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
      const origins = Fp - l;
      let acc = 0;
      for (let f = 0; f < origins; f++) acc += squared(f, f + l);
      tauPs.push(round(l * dtPs, 5));
      msdA2.push(round(acc / (origins * M), 5));
    }
  } else {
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
  const dYhDeltaA2Ns = yehHummerDeltaA2Ns(temperatureK, boxLA);
  const dYhA2Ns = dPbcA2Ns + dYhDeltaA2Ns;

  return {
    tau_ps: tauPs,
    msd_A2: msdA2,
    D_1e5_cm2_s: round(dPbcA2Ps * 10, 3),
    D_A2_ns: round(dPbcA2Ns, 1),
    D_yh_1e5_cm2_s: round(dYhA2Ns / 100, 3),
    D_yh_A2_ns: round(dYhA2Ns, 1),
    D_yh_delta_A2_ns: round(dYhDeltaA2Ns, 1),
    eta_mPa_s: round(waterViscosityMPaS(temperatureK), 3),
    exp_D_1e5_cm2_s: 2.30,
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

// A frame's pairs of sites of different molecules, by distance. (Within analyzeWater this loop is several
// times slower in Safari.)
function countPairs(sites, cell, rMax2, invDr, { rawOO, rawOH, rawHH }) {
  const [[ax, ay, az], [bx, by, bz], [cx, cy, cz]] = cell;
  for (let p = 0; p < sites.length; p += 3) for (let q = 9 * (Math.floor(p / 9) + 1); q < sites.length; q += 3) {
    let u = sites[q] - sites[p], v = sites[q + 1] - sites[p + 1], w = sites[q + 2] - sites[p + 2];
    u -= Math.round(u); v -= Math.round(v); w -= Math.round(w);
    const dx = u * ax + v * bx + w * cx, dy = u * ay + v * by + w * cy, dz = u * az + v * bz + w * cz;
    const d2 = dx * dx + dy * dy + dz * dz;
    if (d2 < rMax2) (p % 9 ? (q % 9 ? rawHH : rawOH) : (q % 9 ? rawOH : rawOO))[(Math.sqrt(d2) * invDr) | 0]++;
  }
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
  const rMax = Math.max(4.0, Math.min(8.0, Math.floor(minHalf * 20) / 20));
  const nBins = Math.round(rMax / dr);
  const invDr = 1 / dr;
  const rMax2 = (nBins * dr) ** 2;
  const rawOO = new Float64Array(nBins), rawOH = new Float64Array(nBins), rawHH = new Float64Array(nBins);

  const densitySeries = boxes.map((b) => round((M * MASS_H2O * AMU_A3_TO_G_CM3) / b.volume, 5));
  const comUnwrapped = new Float64Array(F * M * 3);
  let before = [];
  const sites = new Float64Array(9 * M); // O, H, H of each molecule, in fractions of the cell
  let volSumRdf = 0;

  for (let f = 0; f < F; f++) {
    const frame = frames[f], pbc = boxes[f], base = f * M * 3;
    const centers = [], drift = [0, 0, 0];
    for (let m = 0; m < M; m++) {
      const O = frame[triplets[3 * m]];
      const d1 = pbc.image(O, frame[triplets[3 * m + 1]]), d2 = pbc.image(O, frame[triplets[3 * m + 2]]);
      const center = O.map((v, k) => v + H_COM_WEIGHT * (d1[k] + d2[k]));
      const step = f ? pbc.image(before[m], center) : center;
      for (let k = 0; k < 3; k++) {
        const at = base + 3 * m + k;
        comUnwrapped[at] = step[k] + (f ? comUnwrapped[at - 3 * M] : 0);
        drift[k] += comUnwrapped[at] / M;
      }
      centers.push(center);
      if (sampled.has(f)) [O, O.map((v, k) => v + d1[k]), O.map((v, k) => v + d2[k])].forEach((p, a) =>
        pbc.reciprocal.forEach((r, k) => { sites[9 * m + 3 * a + k] = p[0] * r[0] + p[1] * r[1] + p[2] * r[2]; }));
    }
    before = centers;
    // displacements are about the box's centre of mass
    for (let at = 0; at < 3 * M; at++) comUnwrapped[base + at] -= drift[at % 3];
    if (!sampled.has(f)) continue;

    volSumRdf += pbc.volume;
    countPairs(sites, pbc.cell, rMax2, invDr, { rawOO, rawOH, rawHH });
  }
  const nRdf = sampled.size;

  // Normalize RDFs
  const meanVolRdf = volSumRdf / Math.max(1, nRdf);
  const rGrid = Array.from({ length: nBins }, (_, b) => round((b + 0.5) * dr, 3));
  const pairsOO = 0.5 * M * (M - 1);
  const pairsInter = 2 * M * (M - 1);
  const gOORaw = new Float64Array(nBins);
  const gOHRaw = new Float64Array(nBins);
  const gHHRaw = new Float64Array(nBins);
  for (let b = 0; b < nBins; b++) {
    const r0 = b * dr, r1 = (b + 1) * dr;
    const shell = (4 / 3) * Math.PI * (r1 ** 3 - r0 ** 3);
    const volFrac = shell / meanVolRdf;
    gOORaw[b] = rawOO[b] / (nRdf * pairsOO * volFrac);
    gOHRaw[b] = rawOH[b] / (nRdf * pairsInter * volFrac);
    gHHRaw[b] = rawHH[b] / (nRdf * pairsInter * volFrac);
  }

  const shown = (raw, core) => (nRdf * M >= 3000 ? Array.from(raw, (v) => round(v, 4)) : smoothRdf(rGrid, raw, core));
  const gOO = shown(gOORaw, 2.2), gOH = shown(gOHRaw, 1.3), gHH = shown(gHHRaw, 1.55);

  const ooPeak = findExtrema(rGrid, gOO, 2.45, 3.15, 'max') ?? { r: 2.8, g: 0 };
  const ooMin = findExtrema(rGrid, gOO, Math.max(3.15, ooPeak.r + 0.25), 3.85, 'min') ?? { r: 3.36, g: 0 };
  const ohPeak = findExtrema(rGrid, gOH, 1.45, 2.35, 'max') ?? { r: 1.85, g: 0 };
  const hhPeak = findExtrema(rGrid, gHH, 1.95, 2.9, 'max') ?? { r: 2.4, g: 0 };

  let cnPairs = 0;
  for (let b = 0; b < nBins; b++) {
    const r0 = b * dr, r1 = (b + 1) * dr;
    if (r1 <= ooMin.r) cnPairs += rawOO[b];
    else if (r0 < ooMin.r) cnPairs += rawOO[b] * ((ooMin.r - r0) / dr);
    else break;
  }
  const ooCn = round((2 * cnPairs) / (nRdf * M), 2);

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
  const expRho = iapws95Density1Bar(targetT);
  const densityInfo = {
    is_npt: isNpt,
    series_g_cm3: densitySeries,
    mean_g_cm3: round(rhoMean, 4),
    std_g_cm3: round(rhoStd, 4),
    exp_g_cm3: round(expRho, 4),
    exp_T_K: round(targetT, 1),
    deviation_pct: round(((rhoMean - expRho) / expRho) * 100, 2),
  };

  const meanBoxLA = Math.cbrt(meanVolRdf);
  const hasTimes = Array.isArray(times_fs) && times_fs.length === F;

  return {
    molecules: M,
    frames_analyzed: nRdf,
    total_frames: F,
    production_start_frame: prodStart,
    equilibration_duration_fs: prodStart > 0 && hasTimes ? Math.max(0, times_fs[prodStart] - times_fs[0]) : 0,
    production_duration_fs: hasTimes && F > prodStart ? Math.max(0, times_fs[F - 1] - times_fs[prodStart]) : 0,
    box_L_A: round(meanBoxLA, 3),
    density_g_cm3: round(rhoMean, 4),
    density: densityInfo,
    rdf: {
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
    },
    msd: computeMsd(comUnwrapped, F, M, times_fs, { boxLA: meanBoxLA, temperatureK: targetT, prodStart }),
  };
}

// The bundled Ac-(Ala)15-NHMe: each Ala is ten atoms, N first; the caps have no DSSP class.
async function ala15Dssp(frames) {
  await loadDssp();
  const residues = Array.from({ length: 15 }, (_, i) => ({ n: 6 + 10 * i, ca: 8 + 10 * i, c: 14 + 10 * i, o: 15 + 10 * i }));
  const codes = frames.map((frame) => assignSecondary({ chains: [{ residues }] }, frame));
  const fractions = Object.fromEntries(Array.from('HGTCBEIS', (code) => [code, codes.map((row) => (row.split(code).length - 1) / 15)]));
  return { method: 'DSSP (MDTraj)', residue_count: 15, fractions };
}

export async function analyzeFrames(structure, frames, options = {}) {
  if (structure.id === 'ala15_folded') return { peptide: await ala15Dssp(frames) };
  const heavy = structure.elements.flatMap((el, i) => (el === 'H' ? [] : [i]));
  if (!heavy.length) return {};
  const reference = frames[0];
  if (structure.cell || options.cells?.length) {
    const water = analyzeWater(structure, frames, options);
    if (water) return { heavy_atom_count: heavy.length, water };
    const displacement = frames.map((frame) => {
      let squared = 0;
      for (const i of heavy)
        for (let k = 0; k < 3; k++) squared += (frame[i][k] - reference[i][k]) ** 2;
      return Math.sqrt(squared / heavy.length);
    });
    return { displacement, heavy_atom_count: heavy.length };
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
  return { rmsd, heavy_atom_count: heavy.length };
}
