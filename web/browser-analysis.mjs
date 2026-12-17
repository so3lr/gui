import { alignedView } from './alignment.mjs';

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

function makeCellPbc(cell) {
  if (!Array.isArray(cell) || cell.length !== 3) return null;
  const [a, b, c] = cell;
  if (![a, b, c].every((r) => Array.isArray(r) && r.length === 3 && r.every(Number.isFinite))) return null;
  const cross = (u, v) => [
    u[1] * v[2] - u[2] * v[1],
    u[2] * v[0] - u[0] * v[2],
    u[0] * v[1] - u[1] * v[0],
  ];
  const bc = cross(b, c), ca = cross(c, a), ab = cross(a, b);
  const det = a[0] * bc[0] + a[1] * bc[1] + a[2] * bc[2];
  const volume = Math.abs(det);
  if (!(volume > 1e-6)) return null;
  const ortho =
    Math.abs(a[1]) + Math.abs(a[2]) + Math.abs(b[0]) + Math.abs(b[2]) + Math.abs(c[0]) + Math.abs(c[1]) < 1e-9 &&
    a[0] > 0 && b[1] > 0 && c[2] > 0;
  if (ortho) {
    const Lx = a[0], Ly = b[1], Lz = c[2];
    const iLx = 1 / Lx, iLy = 1 / Ly, iLz = 1 / Lz;
    return {
      ortho: true,
      volume,
      Lx, Ly, Lz, iLx, iLy, iLz,
      hLx: 0.5 * Lx, hLy: 0.5 * Ly, hLz: 0.5 * Lz,
      rHalf: 0.5 * Math.min(Lx, Ly, Lz),
      boxL: Math.cbrt(volume),
      mic(dx, dy, dz) {
        return [dx - Lx * Math.round(dx * iLx), dy - Ly * Math.round(dy * iLy), dz - Lz * Math.round(dz * iLz)];
      },
    };
  }
  const invA = bc.map((v) => v / det);
  const invB = ca.map((v) => v / det);
  const invC = ab.map((v) => v / det);
  const ha = 1 / Math.hypot(...invA), hb = 1 / Math.hypot(...invB), hc = 1 / Math.hypot(...invC);
  return {
    ortho: false,
    volume,
    a, b, c, invA, invB, invC,
    rHalf: 0.5 * Math.min(ha, hb, hc),
    boxL: Math.cbrt(volume),
    mic(dx, dy, dz) {
      let sa = dx * invA[0] + dy * invA[1] + dz * invA[2];
      let sb = dx * invB[0] + dy * invB[1] + dz * invB[2];
      let sc = dx * invC[0] + dy * invC[1] + dz * invC[2];
      sa -= Math.round(sa);
      sb -= Math.round(sb);
      sc -= Math.round(sc);
      return [
        sa * a[0] + sb * b[0] + sc * c[0],
        sa * a[1] + sb * b[1] + sc * c[1],
        sa * a[2] + sb * b[2] + sc * c[2],
      ];
    },
  };
}

function findWaterTriplets(elements, frame0, pbc) {
  if (!elements || elements.length < 24 || elements.length % 3 !== 0 || !frame0 || frame0.length !== elements.length)
    return null;
  const M = elements.length / 3;
  const maxCov2 = 1.35 * 1.35;
  let consecutive = true;
  for (let m = 0; m < M; m++) {
    const o = 3 * m, h1 = o + 1, h2 = o + 2;
    if (elements[o] !== 'O' || elements[h1] !== 'H' || elements[h2] !== 'H') {
      consecutive = false;
      break;
    }
    const pO = frame0[o], p1 = frame0[h1], p2 = frame0[h2];
    const d1 = pbc.mic(p1[0] - pO[0], p1[1] - pO[1], p1[2] - pO[2]);
    const d2 = pbc.mic(p2[0] - pO[0], p2[1] - pO[1], p2[2] - pO[2]);
    if (d1[0] ** 2 + d1[1] ** 2 + d1[2] ** 2 > maxCov2 || d2[0] ** 2 + d2[1] ** 2 + d2[2] ** 2 > maxCov2) {
      consecutive = false;
      break;
    }
  }
  if (consecutive) {
    const out = new Int32Array(3 * M);
    for (let i = 0; i < 3 * M; i++) out[i] = i;
    return out;
  }
  const oxygens = [], hydrogens = [];
  for (let i = 0; i < elements.length; i++) {
    if (elements[i] === 'O') oxygens.push(i);
    else if (elements[i] === 'H') hydrogens.push(i);
    else return null;
  }
  if (oxygens.length !== M || hydrogens.length !== 2 * M) return null;
  const used = new Uint8Array(elements.length);
  const out = new Int32Array(3 * M);
  for (let m = 0; m < M; m++) {
    const o = oxygens[m], pO = frame0[o];
    let b1 = -1, b2 = -1, r1 = maxCov2, r2 = maxCov2;
    for (let k = 0; k < hydrogens.length; k++) {
      const h = hydrogens[k];
      const pH = frame0[h];
      const d = pbc.mic(pH[0] - pO[0], pH[1] - pO[1], pH[2] - pO[2]);
      const d2 = d[0] * d[0] + d[1] * d[1] + d[2] * d[2];
      if (d2 < r1) { b2 = b1; r2 = r1; b1 = h; r1 = d2; }
      else if (d2 < r2) { b2 = h; r2 = d2; }
    }
    if (b1 < 0 || b2 < 0 || used[b1] || used[b2]) return null;
    used[b1] = 1;
    used[b2] = 1;
    out[3 * m] = o;
    out[3 * m + 1] = b1;
    out[3 * m + 2] = b2;
  }
  return out;
}

function smoothRdf(r, gRaw, sigma, coreCutoff) {
  const n = r.length, dr = r[1] - r[0];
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
      for (let f = 0; f < origins; f++) {
        const baseA = (fStart + f) * M * 3, baseB = (fStart + f + l) * M * 3;
        for (let m = 0; m < M; m++) {
          const oA = baseA + 3 * m, oB = baseB + 3 * m;
          const dx = comUnwrapped[oB] - comUnwrapped[oA];
          const dy = comUnwrapped[oB + 1] - comUnwrapped[oA + 1];
          const dz = comUnwrapped[oB + 2] - comUnwrapped[oA + 2];
          acc += dx * dx + dy * dy + dz * dz;
        }
      }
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
        let acc = 0;
        const baseA = (fStart + f0) * M * 3, baseB = (fStart + f1) * M * 3;
        for (let m = 0; m < M; m++) {
          const oA = baseA + 3 * m, oB = baseB + 3 * m;
          const dx = comUnwrapped[oB] - comUnwrapped[oA];
          const dy = comUnwrapped[oB + 1] - comUnwrapped[oA + 1];
          const dz = comUnwrapped[oB + 2] - comUnwrapped[oA + 2];
          acc += dx * dx + dy * dy + dz * dz;
        }
        tauSum[b] += dtPs;
        msdSum[b] += acc / M;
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

export function analyzeWater(structure, frames, { times_fs, cells, temperature_K = 300 } = {}) {
  const F = frames?.length ?? 0;
  if (!F) return null;
  const baseCell = cells?.[0] ?? structure?.cell;
  const pbc0 = makeCellPbc(baseCell);
  if (!pbc0) return null;
  const triplets = findWaterTriplets(structure?.elements, frames[0], pbc0);
  if (!triplets) return null;
  const M = triplets.length / 3;
  const targetT = Number.isFinite(temperature_K) && temperature_K > 0 ? temperature_K : 300;

  // Discard initial 25% equilibration window on all multi-frame MD trajectories (F >= 8)
  const prodStart = F >= 8 ? Math.max(1, Math.floor(0.25 * F)) : 0;

  // Choose up to 200 evenly spaced production frames for RDFs and tetrahedral order distribution
  const maxSample = 200;
  const sampleSet = new Set();
  const Fprod = F - prodStart;
  if (Fprod <= maxSample) {
    for (let f = prodStart; f < F; f++) sampleSet.add(f);
  } else {
    for (let k = 0; k < maxSample; k++) {
      sampleSet.add(prodStart + Math.round((k * (Fprod - 1)) / (maxSample - 1)));
    }
  }

  let minHalf = pbc0.rHalf;
  if (Array.isArray(cells) && cells.length === F) {
    for (const c of cells) {
      const p = makeCellPbc(c);
      if (p && p.rHalf < minHalf) minHalf = p.rHalf;
    }
  }
  const dr = 0.05;
  const rMax = Math.max(4.0, Math.min(8.0, Math.floor(minHalf * 20) / 20));
  const nBins = Math.round(rMax / dr);
  const invDr = 1 / dr;
  const rMax2 = (nBins * dr) ** 2;
  const rawOO = new Float64Array(nBins);
  const rawOH = new Float64Array(nBins);
  const rawHH = new Float64Array(nBins);

  const densitySeries = new Array(F);

  const comPrev = new Float64Array(3 * M);
  const comUnwrapped = new Float64Array(F * M * 3);

  const oxW = new Float64Array(M), oyW = new Float64Array(M), ozW = new Float64Array(M);
  const h1xW = new Float64Array(M), h1yW = new Float64Array(M), h1zW = new Float64Array(M);
  const h2xW = new Float64Array(M), h2yW = new Float64Array(M), h2zW = new Float64Array(M);

  let volSumRdf = 0, nRdf = 0;

  for (let f = 0; f < F; f++) {
    const frame = frames[f];
    const pbc = cells?.[f] ? (makeCellPbc(cells[f]) ?? pbc0) : pbc0;
    densitySeries[f] = round((M * MASS_H2O * AMU_A3_TO_G_CM3) / pbc.volume, 5);
    const isSample = sampleSet.has(f);
    if (isSample) {
      volSumRdf += pbc.volume;
      nRdf++;
    }

    let comMeanX = 0, comMeanY = 0, comMeanZ = 0;
    const fBase = f * M * 3;

    for (let m = 0; m < M; m++) {
      const iO = triplets[3 * m], iH1 = triplets[3 * m + 1], iH2 = triplets[3 * m + 2];
      const pO = frame[iO], pH1 = frame[iH1], pH2 = frame[iH2];
      const d1 = pbc.mic(pH1[0] - pO[0], pH1[1] - pO[1], pH1[2] - pO[2]);
      const d2 = pbc.mic(pH2[0] - pO[0], pH2[1] - pO[1], pH2[2] - pO[2]);

      const cx = pO[0] + H_COM_WEIGHT * (d1[0] + d2[0]);
      const cy = pO[1] + H_COM_WEIGHT * (d1[1] + d2[1]);
      const cz = pO[2] + H_COM_WEIGHT * (d1[2] + d2[2]);

      if (f === 0) {
        comPrev[3 * m] = cx; comPrev[3 * m + 1] = cy; comPrev[3 * m + 2] = cz;
        comUnwrapped[fBase + 3 * m] = cx;
        comUnwrapped[fBase + 3 * m + 1] = cy;
        comUnwrapped[fBase + 3 * m + 2] = cz;
      } else {
        const step = pbc.mic(cx - comPrev[3 * m], cy - comPrev[3 * m + 1], cz - comPrev[3 * m + 2]);
        const prevBase = (f - 1) * M * 3;
        comUnwrapped[fBase + 3 * m] = comUnwrapped[prevBase + 3 * m] + step[0];
        comUnwrapped[fBase + 3 * m + 1] = comUnwrapped[prevBase + 3 * m + 1] + step[1];
        comUnwrapped[fBase + 3 * m + 2] = comUnwrapped[prevBase + 3 * m + 2] + step[2];
        comPrev[3 * m] = cx; comPrev[3 * m + 1] = cy; comPrev[3 * m + 2] = cz;
      }
      comMeanX += comUnwrapped[fBase + 3 * m];
      comMeanY += comUnwrapped[fBase + 3 * m + 1];
      comMeanZ += comUnwrapped[fBase + 3 * m + 2];

      if (isSample) {
        if (pbc.ortho) {
          const { Lx, Ly, Lz, iLx, iLy, iLz } = pbc;
          oxW[m] = pO[0] - Lx * Math.floor(pO[0] * iLx);
          oyW[m] = pO[1] - Ly * Math.floor(pO[1] * iLy);
          ozW[m] = pO[2] - Lz * Math.floor(pO[2] * iLz);
          const x1 = pO[0] + d1[0], y1 = pO[1] + d1[1], z1 = pO[2] + d1[2];
          const x2 = pO[0] + d2[0], y2 = pO[1] + d2[1], z2 = pO[2] + d2[2];
          h1xW[m] = x1 - Lx * Math.floor(x1 * iLx);
          h1yW[m] = y1 - Ly * Math.floor(y1 * iLy);
          h1zW[m] = z1 - Lz * Math.floor(z1 * iLz);
          h2xW[m] = x2 - Lx * Math.floor(x2 * iLx);
          h2yW[m] = y2 - Ly * Math.floor(y2 * iLy);
          h2zW[m] = z2 - Lz * Math.floor(z2 * iLz);
        } else {
          oxW[m] = pO[0]; oyW[m] = pO[1]; ozW[m] = pO[2];
          h1xW[m] = pO[0] + d1[0]; h1yW[m] = pO[1] + d1[1]; h1zW[m] = pO[2] + d1[2];
          h2xW[m] = pO[0] + d2[0]; h2yW[m] = pO[1] + d2[1]; h2zW[m] = pO[2] + d2[2];
        }
      }
    }

    // Remove instantaneous net box COM drift on every frame f >= 0
    const driftX = comMeanX / M, driftY = comMeanY / M, driftZ = comMeanZ / M;
    for (let m = 0; m < M; m++) {
      comUnwrapped[fBase + 3 * m] -= driftX;
      comUnwrapped[fBase + 3 * m + 1] -= driftY;
      comUnwrapped[fBase + 3 * m + 2] -= driftZ;
    }

    if (!isSample) continue;

    if (pbc.ortho) {
      const { Lx, Ly, Lz, hLx, hLy, hLz } = pbc;
      const binPair = (ax, ay, az, bx, by, bz, hist) => {
        let dx = bx - ax, dy = by - ay, dz = bz - az;
        if (dx > hLx) dx -= Lx; else if (dx < -hLx) dx += Lx;
        if (dy > hLy) dy -= Ly; else if (dy < -hLy) dy += Ly;
        if (dz > hLz) dz -= Lz; else if (dz < -hLz) dz += Lz;
        const d2 = dx * dx + dy * dy + dz * dz;
        if (d2 < rMax2) hist[(Math.sqrt(d2) * invDr) | 0]++;
      };

      for (let i = 0; i < M; i++) {
        const oxi = oxW[i], oyi = oyW[i], ozi = ozW[i];
        for (let j = i + 1; j < M; j++) {
          let dx = oxW[j] - oxi, dy = oyW[j] - oyi, dz = ozW[j] - ozi;
          if (dx > hLx) dx -= Lx; else if (dx < -hLx) dx += Lx;
          if (dy > hLy) dy -= Ly; else if (dy < -hLy) dy += Ly;
          if (dz > hLz) dz -= Lz; else if (dz < -hLz) dz += Lz;
          const d2 = dx * dx + dy * dy + dz * dz;
          if (d2 >= 1e-8 && d2 < rMax2) rawOO[(Math.sqrt(d2) * invDr) | 0]++;

          binPair(oxi, oyi, ozi, h1xW[j], h1yW[j], h1zW[j], rawOH);
          binPair(oxi, oyi, ozi, h2xW[j], h2yW[j], h2zW[j], rawOH);
          binPair(oxW[j], oyW[j], ozW[j], h1xW[i], h1yW[i], h1zW[i], rawOH);
          binPair(oxW[j], oyW[j], ozW[j], h2xW[i], h2yW[i], h2zW[i], rawOH);

          binPair(h1xW[i], h1yW[i], h1zW[i], h1xW[j], h1yW[j], h1zW[j], rawHH);
          binPair(h1xW[i], h1yW[i], h1zW[i], h2xW[j], h2yW[j], h2zW[j], rawHH);
          binPair(h2xW[i], h2yW[i], h2zW[i], h1xW[j], h1yW[j], h1zW[j], rawHH);
          binPair(h2xW[i], h2yW[i], h2zW[i], h2xW[j], h2yW[j], h2zW[j], rawHH);
        }
      }
    } else {
      const binPairGen = (ax, ay, az, bx, by, bz, hist) => {
        const [dx, dy, dz] = pbc.mic(bx - ax, by - ay, bz - az);
        const d2 = dx * dx + dy * dy + dz * dz;
        if (d2 < rMax2) hist[(Math.sqrt(d2) * invDr) | 0]++;
      };
      for (let i = 0; i < M; i++) {
        for (let j = i + 1; j < M; j++) {
          const [dx, dy, dz] = pbc.mic(oxW[j] - oxW[i], oyW[j] - oyW[i], ozW[j] - ozW[i]);
          const d2 = dx * dx + dy * dy + dz * dz;
          if (d2 >= 1e-8 && d2 < rMax2) rawOO[(Math.sqrt(d2) * invDr) | 0]++;

          binPairGen(oxW[i], oyW[i], ozW[i], h1xW[j], h1yW[j], h1zW[j], rawOH);
          binPairGen(oxW[i], oyW[i], ozW[i], h2xW[j], h2yW[j], h2zW[j], rawOH);
          binPairGen(oxW[j], oyW[j], ozW[j], h1xW[i], h1yW[i], h1zW[i], rawOH);
          binPairGen(oxW[j], oyW[j], ozW[j], h2xW[i], h2yW[i], h2zW[i], rawOH);

          binPairGen(h1xW[i], h1yW[i], h1zW[i], h1xW[j], h1yW[j], h1zW[j], rawHH);
          binPairGen(h1xW[i], h1yW[i], h1zW[i], h2xW[j], h2yW[j], h2zW[j], rawHH);
          binPairGen(h2xW[i], h2yW[i], h2zW[i], h1xW[j], h1yW[j], h1zW[j], rawHH);
          binPairGen(h2xW[i], h2yW[i], h2zW[i], h2xW[j], h2yW[j], h2zW[j], rawHH);
        }
      }
    }
  }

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

  const enoughStats = nRdf * M >= 3000;
  const sigma = enoughStats ? 0 : 0.05;
  const gOO = enoughStats ? Array.from(gOORaw, (v) => round(v, 4)) : smoothRdf(rGrid, gOORaw, sigma, 2.2);
  const gOH = enoughStats ? Array.from(gOHRaw, (v) => round(v, 4)) : smoothRdf(rGrid, gOHRaw, sigma, 1.3);
  const gHH = enoughStats ? Array.from(gHHRaw, (v) => round(v, 4)) : smoothRdf(rGrid, gHHRaw, sigma, 1.55);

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

// Atom order in the bundled Ac-(Ala)15-NHMe XYZ. Each Ala contributes ten
// atoms. The incomplete caps do not participate in the DSSP topology.
async function ala15Dssp(frames) {
  const { default: load } = await import('./vendor/mdtraj/dssp.mjs');
  const runtime = await load();
  const residues = 15;
  const atoms = residues * 4;
  const nco = runtime._malloc(residues * 3 * 4);
  const ca = runtime._malloc(residues * 4);
  const zeros = runtime._malloc(residues * 4);
  const xyz = runtime._malloc(atoms * 3 * 4);
  const output = runtime._malloc(residues);
  const indices = [];
  for (let i = 0; i < residues; i++) {
    const n = 6 + i * 10;
    indices.push(n, n + 2, n + 8, n + 9);
    runtime.HEAP32.set([4 * i, 4 * i + 2, 4 * i + 3], nco / 4 + 3 * i);
    runtime.HEAP32[ca / 4 + i] = 4 * i + 1;
  }
  runtime.HEAP32.fill(0, zeros / 4, zeros / 4 + residues);
  const fractions = Object.fromEntries(Array.from('HGTCBEIS', (code) => [code, []]));
  for (const frame of frames) {
    indices.forEach((atom, i) => {
      for (let k = 0; k < 3; k++) runtime.HEAPF32[xyz / 4 + 3 * i + k] = frame[atom][k] * 0.1;
    });
    runtime._dssp(xyz, nco, ca, zeros, zeros, 1, atoms, residues, output);
    const codes = String.fromCharCode(
      ...runtime.HEAPU8.subarray(output, output + residues),
    ).replaceAll(' ', 'C');
    for (const [code, values] of Object.entries(fractions)) {
      values.push(Array.from(codes).filter((value) => value === code).length / residues);
    }
  }
  for (const ptr of [nco, ca, zeros, xyz, output]) runtime._free(ptr);
  return { method: 'DSSP (MDTraj)', residue_count: residues, fractions };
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
