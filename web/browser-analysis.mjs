import { alignedView } from './alignment.mjs';
import { covalentRadii, isCovalentBond, masses, symbols } from './atomic-data.mjs';
import { lattice } from './cell.mjs';
import { analyzeProtons } from './protons.mjs';
import { assignSecondarySeries, covalentNeighbors, findBackbone, loadDssp } from './secondary.mjs';

const MASS_O = 15.999;
const MASS_H = 1.008;
const MASS_H2O = MASS_O + 2 * MASS_H;
const H_COM_WEIGHT = MASS_H / MASS_H2O;
const AMU_A3_TO_G_CM3 = 1.6605390666;
const KB_J_PER_K = 1.380649e-23;
const YEH_HUMMER_XI = 2.837297;

const HBOND_EL = new Set(['N', 'O', 'F', 'S']);
const IONIC_METALS = new Set(['Li', 'Na', 'K', 'Rb', 'Cs', 'Mg', 'Ca', 'Sr', 'Ba']);
const HBOND_R_DA = 3.5;
const HBOND_R_DA2 = HBOND_R_DA * HBOND_R_DA;
const HBOND_R_DA_MIN2 = 1.85 * 1.85;
const HBOND_R_DH2 = 1.25 * 1.25;
const HBOND_R_HA_MIN2 = 1.15 * 1.15;
const HBOND_COS_HDA = Math.cos((30 * Math.PI) / 180);

// Element symbol -> atomic mass lookup
const ELEMENT_MASS = Object.fromEntries(symbols.slice(1).map((s, i) => [s, masses[i + 1]]));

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
// Holz, Heil & Sacco, Phys. Chem. Chem. Phys. 2, 4740 (2000).
function holzWaterDiffusion1e5(T = 298.15) {
  const t = Math.max(273.15, Math.min(373.15, Number.isFinite(T) ? T : 298.15));
  return 16.35 * (t / 215.05 - 1) ** 2.063;
}

function isNearlyCubic(cell) {
  if (!cell || cell.length !== 3) return false;
  const lens = cell.map((v) => Math.hypot(v[0], v[1], v[2]));
  const lo = Math.min(...lens), hi = Math.max(...lens);
  if (!(lo > 0) || hi / lo > 1.05) return false;
  const dot = (a, b) => a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
  for (const [i, j] of [[0, 1], [1, 2], [0, 2]]) {
    if (Math.abs(dot(cell[i], cell[j]) / (lens[i] * lens[j])) > 0.088) return false;
  }
  return true;
}

function yehHummerDeltaA2Ns(T = 300, boxLA = 17.114) {
  if (!(boxLA > 0)) return 0;
  const t = Number.isFinite(T) && T > 0 ? T : 300;
  const etaPaS = waterViscosityMPaS(t) * 1e-3;
  const L_m = boxLA * 1e-10;
  const dM2S = (YEH_HUMMER_XI * KB_J_PER_K * t) / (6 * Math.PI * etaPaS * L_m);
  return dM2S * 1e11;
}

const round = (v, digits = 4) => {
  const p = 10 ** digits;
  return Number.isFinite(v) ? Math.round(v * p) / p : v;
};

// A cell's volume, half its smallest height and the nearest image of a vector; null without a cell.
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

// Compute isothermal compressibility kappa_T [GPa^-1] from NPT volume fluctuations:
// kappa_T = (<V^2> - <V>^2) / (k_B T <V>).
function computeKappaT(prodVols, tempK) {
  if (!prodVols || prodVols.length < 4 || !(tempK > 0)) return null;
  let vSum = 0, v2Sum = 0;
  for (const v of prodVols) { vSum += v; v2Sum += v * v; }
  const vMean = vSum / prodVols.length;
  if (!(vMean > 0)) return null;
  const vVar = Math.max(0, v2Sum / prodVols.length - vMean * vMean);
  const kappaPa = (vVar * 1e-30) / (KB_J_PER_K * tempK * vMean);
  return {
    kappa_T_inv_GPa: round(kappaPa * 1e9, 3),
    kappa_T_1e5_inv_bar: round(kappaPa * 1e10, 2),
  };
}

function productionTemp(temperatures, prodStart, fallbackT) {
  if (Array.isArray(temperatures) && temperatures.length > prodStart) {
    let s = 0, c = 0;
    for (let f = prodStart; f < temperatures.length; f++) {
      if (Number.isFinite(temperatures[f]) && temperatures[f] > 0) { s += temperatures[f]; c++; }
    }
    if (c > 0) return s / c;
  }
  return Number.isFinite(fallbackT) && fallbackT > 0 ? fallbackT : 300;
}

// Fast spatial neighbor pair iterator for periodic and non-periodic coordinates over an arbitrary index list.
function forEachPair(coords, indices, cutoff, pbc, callback) {
  const m = indices.length;
  if (m < 2) return;
  const cut2 = cutoff * cutoff;
  if (pbc) {
    const [[ax, ay, az], [bx, by, bz], [cx, cy, cz]] = pbc.cell;
    const [[r00, r01, r02], [r10, r11, r12], [r20, r21, r22]] = pbc.reciprocal;
    const fx = new Float64Array(m), fy = new Float64Array(m), fz = new Float64Array(m);
    for (let a = 0; a < m; a++) {
      const p = coords[indices[a]];
      let u = p[0] * r00 + p[1] * r01 + p[2] * r02; u -= Math.floor(u);
      let v = p[0] * r10 + p[1] * r11 + p[2] * r12; v -= Math.floor(v);
      let w = p[0] * r20 + p[1] * r21 + p[2] * r22; w -= Math.floor(w);
      fx[a] = u; fy[a] = v; fz[a] = w;
    }
    const hx = 1 / Math.hypot(r00, r01, r02);
    const hy = 1 / Math.hypot(r10, r11, r12);
    const hz = 1 / Math.hypot(r20, r21, r22);
    const nx = Math.max(1, Math.floor(hx / cutoff));
    const ny = Math.max(1, Math.floor(hy / cutoff));
    const nz = Math.max(1, Math.floor(hz / cutoff));
    const useGrid = m > 48 && (nx >= 4 || ny >= 4 || nz >= 4) && nx * ny * nz <= 262144;
    const test = (a, b) => {
      let u = fx[b] - fx[a], v = fy[b] - fy[a], w = fz[b] - fz[a];
      u -= Math.round(u); v -= Math.round(v); w -= Math.round(w);
      const dx = u * ax + v * bx + w * cx;
      const dy = u * ay + v * by + w * cy;
      const dz = u * az + v * bz + w * cz;
      const d2 = dx * dx + dy * dy + dz * dz;
      if (d2 < cut2 && d2 > 1e-12) callback(a, b, dx, dy, dz, d2);
    };
    if (useGrid) {
      const head = new Int32Array(nx * ny * nz).fill(-1);
      const next = new Int32Array(m);
      const cxA = new Int32Array(m), cyA = new Int32Array(m), czA = new Int32Array(m);
      for (let a = 0; a < m; a++) {
        const ix = Math.min(nx - 1, Math.floor(fx[a] * nx));
        const iy = Math.min(ny - 1, Math.floor(fy[a] * ny));
        const iz = Math.min(nz - 1, Math.floor(fz[a] * nz));
        cxA[a] = ix; cyA[a] = iy; czA[a] = iz;
        const cid = (ix * ny + iy) * nz + iz;
        next[a] = head[cid]; head[cid] = a;
      }
      const dxR = nx >= 3 ? [-1, 0, 1] : Array.from({ length: nx }, (_, i) => i);
      const dyR = ny >= 3 ? [-1, 0, 1] : Array.from({ length: ny }, (_, i) => i);
      const dzR = nz >= 3 ? [-1, 0, 1] : Array.from({ length: nz }, (_, i) => i);
      for (let a = 0; a < m; a++) {
        const ix = cxA[a], iy = cyA[a], iz = czA[a];
        for (let da = 0; da < dxR.length; da++) {
          const jx = nx >= 3 ? (ix + dxR[da] + nx) % nx : dxR[da];
          for (let db = 0; db < dyR.length; db++) {
            const jy = ny >= 3 ? (iy + dyR[db] + ny) % ny : dyR[db];
            for (let dc = 0; dc < dzR.length; dc++) {
              const jz = nz >= 3 ? (iz + dzR[dc] + nz) % nz : dzR[dc];
              for (let b = head[(jx * ny + jy) * nz + jz]; b !== -1; b = next[b]) {
                if (b > a) test(a, b);
              }
            }
          }
        }
      }
    } else {
      for (let a = 0; a < m - 1; a++) for (let b = a + 1; b < m; b++) test(a, b);
    }
    return;
  }

  // Non-periodic Cartesian spatial hash
  if (m <= 64) {
    for (let a = 0; a < m - 1; a++) {
      const p = coords[indices[a]];
      for (let b = a + 1; b < m; b++) {
        const q = coords[indices[b]];
        const dx = q[0] - p[0], dy = q[1] - p[1], dz = q[2] - p[2];
        const d2 = dx * dx + dy * dy + dz * dz;
        if (d2 < cut2 && d2 > 1e-12) callback(a, b, dx, dy, dz, d2);
      }
    }
    return;
  }
  const inv = 1 / cutoff;
  let x0 = Infinity, y0 = Infinity, z0 = Infinity, x1 = -Infinity, y1 = -Infinity, z1 = -Infinity;
  for (let a = 0; a < m; a++) {
    const p = coords[indices[a]];
    if (p[0] < x0) x0 = p[0]; if (p[0] > x1) x1 = p[0];
    if (p[1] < y0) y0 = p[1]; if (p[1] > y1) y1 = p[1];
    if (p[2] < z0) z0 = p[2]; if (p[2] > z1) z1 = p[2];
  }
  const nx = Math.floor((x1 - x0) * inv) + 1;
  const ny = Math.floor((y1 - y0) * inv) + 1;
  const nz = Math.floor((z1 - z0) * inv) + 1;
  const nc = nx * ny * nz, sparse = nc > 8 * m + 4096 || nc > 262144;
  const head = sparse ? new Map() : new Int32Array(nc).fill(-1);
  const next = new Int32Array(m);
  const cx = new Int32Array(m), cy = new Int32Array(m), cz = new Int32Array(m);
  for (let a = 0; a < m; a++) {
    const p = coords[indices[a]];
    const gx = Math.floor((p[0] - x0) * inv), gy = Math.floor((p[1] - y0) * inv), gz = Math.floor((p[2] - z0) * inv);
    cx[a] = gx; cy[a] = gy; cz[a] = gz;
    if (sparse) {
      const k = `${gx},${gy},${gz}`;
      next[a] = head.get(k) ?? -1; head.set(k, a);
    } else {
      const cid = (gx * ny + gy) * nz + gz;
      next[a] = head[cid]; head[cid] = a;
    }
  }
  for (let a = 0; a < m; a++) {
    const gx = cx[a], gy = cy[a], gz = cz[a], p = coords[indices[a]];
    const xl = Math.max(0, gx - 1), xh = Math.min(nx - 1, gx + 1);
    const yl = Math.max(0, gy - 1), yh = Math.min(ny - 1, gy + 1);
    const zl = Math.max(0, gz - 1), zh = Math.min(nz - 1, gz + 1);
    for (let x = xl; x <= xh; x++) for (let y = yl; y <= yh; y++) for (let z = zl; z <= zh; z++) {
      let b = sparse ? (head.get(`${x},${y},${z}`) ?? -1) : head[(x * ny + y) * nz + z];
      for (; b !== -1; b = next[b]) {
        if (b <= a) continue;
        const q = coords[indices[b]];
        const dx = q[0] - p[0], dy = q[1] - p[1], dz = q[2] - p[2];
        const d2 = dx * dx + dy * dy + dz * dz;
        if (d2 < cut2 && d2 > 1e-12) callback(a, b, dx, dy, dz, d2);
      }
    }
  }
}

function pbcCovalentNeighbors(elements, coords, pbc) {
  const n = elements.length, links = [];
  if (n < 2) return links;
  const r = Float64Array.from(elements, (el) => covalentRadii[el] ?? 0.88);
  let maxR = 0.88;
  for (let i = 0; i < n; i++) if (r[i] > maxR) maxR = r[i];
  const cut = Math.max(2.38 * maxR, 1.55);
  const all = Int32Array.from({ length: n }, (_, i) => i);
  forEachPair(coords, all, cut, pbc, (i, j, _dx, _dy, _dz, d2) => {
    if (isCovalentBond(elements[i], elements[j], d2, r[i], r[j])) links.push([i, j]);
  });
  return links;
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

function buildMsdLags(timesFs, F, prodStart) {
  const fStart = Math.max(0, Math.min(F - 4, prodStart));
  const Fp = F - fStart;
  if (Fp < 4 || !Array.isArray(timesFs) || timesFs.length !== F) return null;
  for (let f = fStart; f < F; f++) {
    if (!Number.isFinite(timesFs[f]) || (f > fStart && !(timesFs[f] > timesFs[f - 1]))) return null;
  }
  const tSlice = fStart > 0 ? timesFs.slice(fStart) : timesFs;
  const totalPs = (tSlice[Fp - 1] - tSlice[0]) / 1000;
  if (!(totalPs > 0)) return null;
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
  let lagList = null;
  if (uniform) {
    const maxLag = FpUse >= 10 ? Math.max(3, Math.floor(0.5 * (FpUse - 1))) : FpUse - 1;
    const lagSet = new Set();
    const denseHead = Math.min(maxLag, 24);
    for (let l = 1; l <= denseHead; l++) lagSet.add(l);
    if (maxLag > 1) {
      const logMax = Math.log(maxLag);
      for (let k = 1; k <= 72; k++) lagSet.add(Math.min(maxLag, Math.max(1, Math.round(Math.exp((k / 72) * logMax)))));
      for (let k = 1; k <= 64; k++) lagSet.add(Math.min(maxLag, Math.max(1, Math.round((k * maxLag) / 64))));
    }
    lagList = Array.from(lagSet).sort((a, b) => a - b);
  }
  return { fStart, Fp, FpUse, tSlice, totalPs, dt0, uniform, lagList };
}

function fitMsdCurve(tauPs, msdA2) {
  if (tauPs.length < 4) return null;
  const tauEnd = tauPs.at(-1);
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
  return { slope, intercept, r2, alpha, fitStartPs, fitEndPs, anchorTauPs, anchorMsdA2 };
}

function computeMsd(comUnwrapped, F, M, timesFs, { boxLA = 17.114, temperatureK = 300, prodStart = 0, nearlyCubic = true } = {}) {
  const plan = buildMsdLags(timesFs, F, prodStart);
  if (!plan) return null;
  const { fStart, Fp, FpUse, tSlice, totalPs, dt0, uniform, lagList } = plan;
  const eqDiscardedPs = fStart > 0 ? Math.max(0, (timesFs[fStart] - timesFs[0]) / 1000) : 0;

  const tauPs = [0];
  const msdA2 = [0];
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

  const fit = fitMsdCurve(tauPs, msdA2);
  if (!fit) return null;
  const { slope, intercept, r2, alpha, fitStartPs, fitEndPs, anchorTauPs, anchorMsdA2 } = fit;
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

// Water molecule-level pair counter with fractional 3D cell-linked list, Luzar-Chandler H-bond counting,
// and Errington-Debenedetti tetrahedral order q.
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

  const nnD2 = new Float64Array(4 * M).fill(Infinity);
  const nnVec = new Float64Array(12 * M);
  let hbonds = 0;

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

    recordNN(m1, d2, dx, dy, dz, invD);
    recordNN(m2, d2, -dx, -dy, -dz, invD);

    const b1 = 6 * m1, b2 = 6 * m2;
    const h10x = hVecs[b1], h10y = hVecs[b1 + 1], h10z = hVecs[b1 + 2];
    const h11x = hVecs[b1 + 3], h11y = hVecs[b1 + 4], h11z = hVecs[b1 + 5];
    const h20x = hVecs[b2], h20y = hVecs[b2 + 1], h20z = hVecs[b2 + 2];
    const h21x = hVecs[b2 + 3], h21y = hVecs[b2 + 4], h21z = hVecs[b2 + 5];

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

    if (d2 < safeInner2) {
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

export function analyzeWater(structure, frames, { times_fs, cells, temperature_K = 300, temperatures } = {}) {
  const F = frames?.length ?? 0;
  if (!F) return null;
  const pbc0 = periodic(cells?.[0] ?? structure?.cell);
  if (!pbc0) return null;
  const triplets = findWaterTriplets(structure?.elements, frames[0], pbc0);
  if (!triplets) return null;
  const M = triplets.length / 3;
  const targetT = Number.isFinite(temperature_K) && temperature_K > 0 ? temperature_K : 300;
  const prodStart = F >= 8 ? Math.max(1, Math.floor(0.25 * F)) : 0;

  const production = F - prodStart, picked = Math.min(200, production);
  const sampled = new Set(Array.from({ length: picked }, (_, k) =>
    prodStart + (picked < production ? Math.round((k * (production - 1)) / (picked - 1)) : k)));

  const boxes = frames.map((_, f) => (cells?.[f] && periodic(cells[f])) || pbc0);
  const dr = 0.05;
  const minHalf = Math.min(...(cells?.length === F ? boxes : [pbc0]).map((b) => b.half));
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
    const nOO = new Array(nBins);
    let cumOO = 0;
    for (let b = 0; b < nBins; b++) {
      const r0 = b * dr, r1 = (b + 1) * dr;
      const shell = (4 / 3) * Math.PI * (r1 ** 3 - r0 ** 3);
      const volFrac = shell * meanInvVolRdf;
      gOORaw[b] = rawOO[b] / (nRdf * pairsOO * volFrac);
      gOHRaw[b] = rawOH[b] / (nRdf * pairsInter * volFrac);
      gHHRaw[b] = rawHH[b] / (nRdf * pairsInter * volFrac);
      cumOO += rawOO[b];
      nOO[b] = round((2 * cumOO) / (nRdf * M), 3);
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
      n_OO: nOO,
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
  const prodVols = boxes.slice(prodStart).map((b) => b.volume);
  const kappa = isNpt ? computeKappaT(prodVols, productionTemp(temperatures, prodStart, targetT)) : null;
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
    ...(kappa ?? {}),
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

// Generalized condensed-phase analyzer for ANY non-water periodic system:
// selectable element-pair partial RDF g_ab(r) + exact running CN n_ab(r),
// species-resolved unwrapped MSD_a(tau) & diffusion D_a (suppressed when caged alpha < 0.25),
// and universal NPT mass density rho(t) + isothermal compressibility kappa_T.
export function analyzePeriodicLiquid(structure, frames, { times_fs, cells, temperature_K = 300, temperatures } = {}) {
  const F = frames?.length ?? 0;
  const elements = structure?.elements;
  if (!F || !elements?.length) return null;
  const pbc0 = periodic(cells?.[0] ?? structure?.cell);
  if (!pbc0) return null;
  const N = elements.length;
  const targetT = Number.isFinite(temperature_K) && temperature_K > 0 ? temperature_K : 300;
  const prodStart = F >= 8 ? Math.max(1, Math.floor(0.25 * F)) : 0;
  const boxes = frames.map((_, f) => (cells?.[f] && periodic(cells[f])) || pbc0);

  // Total mass and universal mass density rho(t) + NPT isothermal compressibility kappa_T
  const atomMass = Float64Array.from(elements, (el) => ELEMENT_MASS[el] ?? 12.011);
  let totalMass = 0;
  for (let i = 0; i < N; i++) totalMass += atomMass[i];
  const densitySeries = boxes.map((b) => round((totalMass * AMU_A3_TO_G_CM3) / b.volume, 5));
  const prodDensities = densitySeries.slice(prodStart);
  const prodVols = boxes.slice(prodStart).map((b) => b.volume);
  let rhoMin = Infinity, rhoMax = -Infinity, rhoSum = 0, rhoSum2 = 0, volSum = 0;
  for (let i = 0; i < prodDensities.length; i++) {
    const r = prodDensities[i];
    if (r < rhoMin) rhoMin = r;
    if (r > rhoMax) rhoMax = r;
    rhoSum += r; rhoSum2 += r * r;
    volSum += prodVols[i];
  }
  const rhoMean = rhoSum / Math.max(1, prodDensities.length);
  const rhoStd = Math.sqrt(Math.max(0, rhoSum2 / Math.max(1, prodDensities.length) - rhoMean * rhoMean));
  const meanVol = volSum / Math.max(1, prodVols.length);
  const isNpt = F > 1 && rhoMax - rhoMin > 1e-4;
  const meanT = productionTemp(temperatures, prodStart, targetT);
  const kappa = isNpt ? computeKappaT(prodVols, meanT) : null;
  const density = {
    is_npt: isNpt,
    series_g_cm3: densitySeries,
    mean_g_cm3: round(rhoMean, 4),
    std_g_cm3: round(rhoStd, 4),
    mean_vol_A3: round(meanVol, 2),
    box_L_A: round(Math.cbrt(meanVol), 3),
    mean_T_K: round(meanT, 1),
    ...(kappa ?? {}),
  };

  // Element species table (heavy elements first sorted by count desc, H last)
  const speciesCounts = new Map();
  for (const el of elements) speciesCounts.set(el, (speciesCounts.get(el) || 0) + 1);
  const speciesOrder = [...speciesCounts.keys()].sort((a, b) => {
    if (a === 'H' && b !== 'H') return 1;
    if (b === 'H' && a !== 'H') return -1;
    return speciesCounts.get(b) - speciesCounts.get(a) || a.localeCompare(b);
  });
  const nTypes = speciesOrder.length;
  const typeOf = new Int32Array(N);
  const speciesIndices = speciesOrder.map(() => []);
  for (let i = 0; i < N; i++) {
    const t = speciesOrder.indexOf(elements[i]);
    typeOf[i] = t;
    speciesIndices[t].push(i);
  }

  // Pair RDFs g_{ab}(r) and exact running coordination numbers n_{a->b}(r)
  const dr = 0.05;
  const minHalf = Math.min(...(cells?.length === F ? boxes : [pbc0]).map((b) => b.half));
  const rMax = Math.min(8.0, Math.floor(minHalf * 20) / 20);
  const hasRdf = rMax >= 1.5;
  const nBins = hasRdf ? Math.round(rMax / dr) : 0;
  const invDr = 1 / dr;
  const production = F - prodStart;
  const picked = Math.min(N > 800 ? 60 : 150, production);
  const sampled = new Set(Array.from({ length: picked }, (_, k) =>
    prodStart + (picked < production ? Math.round((k * (production - 1)) / (picked - 1)) : k)));

  // Map unordered (tA <= tB) to compact pair index
  const pairDefs = [];
  const pairLookup = new Int32Array(nTypes * nTypes).fill(-1);
  for (let a = 0; a < nTypes; a++) {
    for (let b = a; b < nTypes; b++) {
      if (a === b && speciesIndices[a].length < 2) continue;
      const pid = pairDefs.length;
      pairLookup[a * nTypes + b] = pid;
      pairLookup[b * nTypes + a] = pid;
      pairDefs.push({ a, b, elA: speciesOrder[a], elB: speciesOrder[b], nA: speciesIndices[a].length, nB: speciesIndices[b].length });
    }
  }
  const rawPairs = hasRdf ? pairDefs.map(() => new Float64Array(nBins)) : null;
  let invVolSumRdf = 0;

  // Unwrap all atoms with mass-weighted COM drift removal for species-resolved MSD
  const unwrapped = F >= 2 ? new Float64Array(F * N * 3) : null;
  let prevFrac = null, prevBox = null;
  const allIdx = Int32Array.from({ length: N }, (_, i) => i);

  for (let f = 0; f < F; f++) {
    const frame = frames[f], pbc = boxes[f];
    if (unwrapped) {
      const base = f * N * 3;
      const curFrac = new Array(N);
      const midCell = prevBox ? prevBox.cell.map((row, a) => row.map((v, b) => 0.5 * (v + pbc.cell[a][b]))) : pbc.cell;
      let cx = 0, cy = 0, cz = 0;
      for (let i = 0; i < N; i++) {
        const frac = pbc.fractions(frame[i]);
        curFrac[i] = frac;
        let x, y, z;
        if (f) {
          const u0 = frac[0] - prevFrac[i][0], u1 = frac[1] - prevFrac[i][1], u2 = frac[2] - prevFrac[i][2];
          const w0 = u0 - Math.round(u0), w1 = u1 - Math.round(u1), w2 = u2 - Math.round(u2);
          x = unwrapped[base - 3 * N + 3 * i] + w0 * midCell[0][0] + w1 * midCell[1][0] + w2 * midCell[2][0];
          y = unwrapped[base - 3 * N + 3 * i + 1] + w0 * midCell[0][1] + w1 * midCell[1][1] + w2 * midCell[2][1];
          z = unwrapped[base - 3 * N + 3 * i + 2] + w0 * midCell[0][2] + w1 * midCell[1][2] + w2 * midCell[2][2];
        } else {
          x = frame[i][0]; y = frame[i][1]; z = frame[i][2];
        }
        unwrapped[base + 3 * i] = x;
        unwrapped[base + 3 * i + 1] = y;
        unwrapped[base + 3 * i + 2] = z;
        const mw = atomMass[i] / totalMass;
        cx += mw * x; cy += mw * y; cz += mw * z;
      }
      for (let i = 0; i < N; i++) {
        unwrapped[base + 3 * i] -= cx;
        unwrapped[base + 3 * i + 1] -= cy;
        unwrapped[base + 3 * i + 2] -= cz;
      }
      prevFrac = curFrac;
      prevBox = pbc;
    }

    if (hasRdf && sampled.has(f)) {
      invVolSumRdf += 1 / pbc.volume;
      forEachPair(frame, allIdx, rMax, pbc, (i, j, _dx, _dy, _dz, d2) => {
        const pid = pairLookup[typeOf[i] * nTypes + typeOf[j]];
        if (pid < 0) return;
        const bin = (Math.sqrt(d2) * invDr) | 0;
        if (bin < nBins) rawPairs[pid][bin]++;
      });
    }
  }

  let rdf = null;
  if (hasRdf && pairDefs.length) {
    const nRdf = sampled.size;
    const meanInvVol = invVolSumRdf / Math.max(1, nRdf);
    const rGrid = Array.from({ length: nBins }, (_, b) => round((b + 0.5) * dr, 3));
    const pairs = pairDefs.map((def, pid) => {
      const raw = rawPairs[pid];
      const normPairs = def.a === def.b ? 0.5 * def.nA * (def.nA - 1) : def.nA * def.nB;
      const gRaw = new Float64Array(nBins);
      const cnAB = new Array(nBins);
      const cnBA = def.a !== def.b ? new Array(nBins) : null;
      let cum = 0;
      for (let b = 0; b < nBins; b++) {
        const r0 = b * dr, r1 = (b + 1) * dr;
        const shell = (4 / 3) * Math.PI * (r1 ** 3 - r0 ** 3);
        gRaw[b] = raw[b] / (nRdf * normPairs * shell * meanInvVol);
        cum += raw[b];
        cnAB[b] = round((def.a === def.b ? 2 * cum : cum) / (nRdf * def.nA), 3);
        if (cnBA) cnBA[b] = round(cum / (nRdf * def.nB), 3);
      }
      const statWeight = nRdf * Math.sqrt(def.nA * def.nB);
      const gShown = statWeight >= 3000 ? Array.from(gRaw, (v) => round(v, 4)) : smoothRdf(rGrid, gRaw, 0.8);

      // Detect first prominent peak (r >= 0.8 Å) and following first minimum + exact 1st-shell CN
      let gMax = 0;
      for (let b = 0; b < nBins; b++) if (rGrid[b] >= 0.8 && gShown[b] > gMax) gMax = gShown[b];
      const thresh = Math.max(0.5, 0.32 * gMax);
      let peakIdx = -1;
      for (let b = 1; b < nBins - 1; b++) {
        if (rGrid[b] < 0.8) continue;
        if (gShown[b] >= thresh && gShown[b] >= gShown[b - 1] && gShown[b] >= gShown[b + 1]) {
          peakIdx = b;
          break;
        }
      }
      const peak = peakIdx >= 0
        ? findExtrema(rGrid, gShown, Math.max(0.8, rGrid[peakIdx] - 0.15), Math.min(rMax, rGrid[peakIdx] + 0.15), 'max')
        : findExtrema(rGrid, gShown, 0.8, rMax, 'max');
      const min = peak && peak.r + 0.25 < rMax
        ? findExtrema(rGrid, gShown, peak.r + 0.18, Math.min(rMax, peak.r + 2.5), 'min')
        : null;
      let cnFirst = null, cnFirstBA = null;
      if (min) {
        let cRaw = 0;
        for (let b = 0; b < nBins; b++) {
          const r0 = b * dr, r1 = (b + 1) * dr;
          if (r1 <= min.r) cRaw += raw[b];
          else if (r0 < min.r) cRaw += raw[b] * ((min.r - r0) / dr);
          else break;
        }
        cnFirst = round((def.a === def.b ? 2 * cRaw : cRaw) / (nRdf * def.nA), 2);
        if (def.a !== def.b) cnFirstBA = round(cRaw / (nRdf * def.nB), 2);
      }
      return {
        key: `${def.elA}–${def.elB}`,
        a: def.elA,
        b: def.elB,
        count_a: def.nA,
        count_b: def.nB,
        g: gShown,
        cn_ab: cnAB,
        ...(cnBA ? { cn_ba: cnBA } : {}),
        peak_r: peak?.r ?? null,
        peak_g: peak?.g ?? null,
        min_r: min?.r ?? null,
        min_g: min?.g ?? null,
        cn_first: cnFirst,
        ...(cnFirstBA !== null ? { cn_first_ba: cnFirstBA } : {}),
      };
    });
    rdf = { r: rGrid, pairs, frames_analyzed: nRdf };
  }

  // Species-resolved MSD_a(tau) & diffusion D_a with caged/crystalline suppression (alpha < 0.25)
  let msd = null;
  const plan = unwrapped ? buildMsdLags(times_fs, F, prodStart) : null;
  if (plan) {
    const { fStart, Fp, FpUse, tSlice, totalPs, dt0, uniform, lagList } = plan;
    const eqDiscardedPs = fStart > 0 ? Math.max(0, (timesFsSafe(times_fs, fStart) - timesFsSafe(times_fs, 0)) / 1000) : 0;
    const tauPs = [0];
    if (uniform) {
      const dtPs = dt0 / 1000;
      for (const l of lagList) tauPs.push(round(l * dtPs, 5));
    }
    const speciesList = [];
    for (let sIdx = 0; sIdx < nTypes; sIdx++) {
      const idxs = speciesIndices[sIdx];
      const count = idxs.length;
      if (!count) continue;
      const spTau = uniform ? tauPs : [0];
      const spMsd = [0];
      const sqSp = (f0, f1) => {
        const a = (fStart + f0) * N * 3, b = (fStart + f1) * N * 3;
        let sum = 0;
        for (let q = 0; q < count; q++) {
          const k = 3 * idxs[q];
          const dx = unwrapped[b + k] - unwrapped[a + k];
          const dy = unwrapped[b + k + 1] - unwrapped[a + k + 1];
          const dz = unwrapped[b + k + 2] - unwrapped[a + k + 2];
          sum += dx * dx + dy * dy + dz * dz;
        }
        return sum;
      };
      if (uniform) {
        for (const l of lagList) {
          const origins = FpUse - l;
          let acc = 0;
          for (let f = 0; f < origins; f++) acc += sqSp(f, f + l);
          spMsd.push(round(acc / (origins * count), 5));
        }
      } else {
        const maxLagPs = Fp >= 10 ? 0.5 * totalPs : totalPs;
        const nBinsMsd = Math.min(60, Fp - 1);
        const bw = maxLagPs / nBinsMsd;
        const tauSum = new Float64Array(nBinsMsd), msdSum = new Float64Array(nBinsMsd), cnt = new Int32Array(nBinsMsd);
        for (let f0 = 0; f0 < Fp - 1; f0++) {
          for (let f1 = f0 + 1; f1 < Fp; f1++) {
            const dtPs = (tSlice[f1] - tSlice[f0]) / 1000;
            if (dtPs > maxLagPs * 1.001) break;
            const b = Math.min(nBinsMsd - 1, Math.max(0, Math.floor((dtPs - 1e-9) / bw)));
            tauSum[b] += dtPs;
            msdSum[b] += sqSp(f0, f1) / count;
            cnt[b]++;
          }
        }
        for (let b = 0; b < nBinsMsd; b++) {
          if (cnt[b] > 0) {
            spTau.push(round(tauSum[b] / cnt[b], 5));
            spMsd.push(round(msdSum[b] / cnt[b], 5));
          }
        }
      }
      const fit = fitMsdCurve(spTau, spMsd);
      if (!fit) continue;
      const alphaVal = fit.alpha !== null ? round(fit.alpha, 2) : null;
      const caged = !(fit.alpha !== null && fit.alpha >= 0.25) || !(fit.slope > 0);
      const dA2Ps = caged ? null : fit.slope / 6;
      speciesList.push({
        element: speciesOrder[sIdx],
        count,
        tau_ps: spTau,
        msd_A2: spMsd,
        caged,
        D_1e5_cm2_s: caged ? null : round(dA2Ps * 10, 3),
        D_A2_ns: caged ? null : round(dA2Ps * 1000, 1),
        alpha: alphaVal,
        r2: round(fit.r2, 4),
        fit_start_ps: fit.fitStartPs,
        fit_end_ps: fit.fitEndPs,
        fit_slope_A2_ps: round(fit.slope, 5),
        fit_intercept_A2: round(fit.intercept, 5),
      });
    }
    if (speciesList.length) {
      msd = {
        tau_ps: speciesList[0].tau_ps,
        species: speciesList,
        equilibration_discarded_ps: round(eqDiscardedPs, 4),
        production_ps: round(totalPs, 4),
      };
    }
  }

  const hasTimes = Array.isArray(times_fs) && times_fs.length === F;
  return {
    atom_count: N,
    total_frames: F,
    frames_analyzed: sampled.size,
    production_start_frame: prodStart,
    equilibration_duration_fs: prodStart > 0 && hasTimes ? Math.max(0, times_fs[prodStart] - times_fs[0]) : 0,
    production_duration_fs: hasTimes && F > prodStart ? Math.max(0, times_fs[F - 1] - times_fs[prodStart]) : 0,
    box_L_A: density.box_L_A,
    density,
    rdf,
    msd,
  };
}

function timesFsSafe(arr, idx) {
  return Number.isFinite(arr?.[idx]) ? arr[idx] : 0;
}

// Horn's quaternion rigid Kabsch alignment on a small point set (e.g. a single chain's Cα atoms).
// Returns centered points aligned onto centered reference.
function kabschAlignPoints(pts, ref) {
  const m = pts.length;
  let px = 0, py = 0, pz = 0, rx = 0, ry = 0, rz = 0;
  for (let i = 0; i < m; i++) {
    px += pts[i][0]; py += pts[i][1]; pz += pts[i][2];
    rx += ref[i][0]; ry += ref[i][1]; rz += ref[i][2];
  }
  px /= m; py /= m; pz /= m; rx /= m; ry /= m; rz /= m;
  let xx = 0, xy = 0, xz = 0, yx = 0, yy = 0, yz = 0, zx = 0, zy = 0, zz = 0;
  for (let i = 0; i < m; i++) {
    const ax = pts[i][0] - px, ay = pts[i][1] - py, az = pts[i][2] - pz;
    const bx = ref[i][0] - rx, by = ref[i][1] - ry, bz = ref[i][2] - rz;
    xx += ax * bx; xy += ax * by; xz += ax * bz;
    yx += ay * bx; yy += ay * by; yz += ay * bz;
    zx += az * bx; zy += az * by; zz += az * bz;
  }
  const h = [
    [xx + yy + zz, yz - zy, zx - xz, xy - yx],
    [yz - zy, xx - yy - zz, xy + yx, xz + zx],
    [zx - xz, xy + yx, yy - xx - zz, yz + zy],
    [xy - yx, xz + zx, yz + zy, zz - xx - yy],
  ];
  const axes = [
    [1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1],
  ];
  for (let sweep = 0; sweep < 12; sweep++) {
    let changed = false;
    for (let p = 0; p < 3; p++) for (let q = p + 1; q < 4; q++) {
      const off = h[p][q];
      if (Math.abs(off) < 1e-12) continue;
      changed = true;
      const delta = (h[q][q] - h[p][p]) / (2 * off);
      const t = (delta < 0 ? -1 : 1) / (Math.abs(delta) + Math.hypot(1, delta));
      const c = 1 / Math.hypot(1, t), s = t * c;
      h[p][p] -= t * off;
      h[q][q] += t * off;
      h[p][q] = h[q][p] = 0;
      for (let k = 0; k < 4; k++) {
        if (k !== p && k !== q) {
          const u = h[k][p], v = h[k][q];
          h[k][p] = h[p][k] = c * u - s * v;
          h[k][q] = h[q][k] = s * u + c * v;
        }
        const u = axes[k][p], v = axes[k][q];
        axes[k][p] = c * u - s * v;
        axes[k][q] = s * u + c * v;
      }
    }
    if (!changed) break;
  }
  let best = 0;
  for (let i = 1; i < 4; i++) if (h[i][i] > h[best][best]) best = i;
  const w = axes[0][best], x = axes[1][best], y = axes[2][best], z = axes[3][best];
  const out = new Array(m);
  for (let i = 0; i < m; i++) {
    const a = pts[i][0] - px, b = pts[i][1] - py, c = pts[i][2] - pz;
    const u = 2 * (y * c - z * b), v = 2 * (z * a - x * c), t = 2 * (x * b - y * a);
    out[i] = [a + w * u + y * t - z * v, b + w * v + z * u - x * t, c + w * t + x * v - y * u];
  }
  return out;
}

// 2-pass Kabsch-aligned per-residue Cα RMSF, aligned independently per chain.
function computeBackboneRmsf(protein, pepFrames, chainLabels) {
  const F = pepFrames.length;
  if (!protein?.chains?.length || F < 2) return null;
  const chains = [];
  const perResidueFlat = [];
  let globalMin = Infinity, globalMax = -Infinity;

  protein.chains.forEach((chain, cIdx) => {
    const R = chain.residues.length;
    const caIdx = chain.residues.map((r) => r.ca);
    const rawCa = pepFrames.map((frame) => caIdx.map((idx) => frame[idx]));
    // Pass 1: align all frames to frame 0 -> mean Cα structure
    const ref0 = rawCa[0];
    const mean1 = Array.from({ length: R }, () => [0, 0, 0]);
    for (let f = 0; f < F; f++) {
      const al = kabschAlignPoints(rawCa[f], ref0);
      for (let r = 0; r < R; r++) {
        mean1[r][0] += al[r][0] / F;
        mean1[r][1] += al[r][1] / F;
        mean1[r][2] += al[r][2] / F;
      }
    }
    // Pass 2: align all frames to mean1 -> final mean & per-residue RMSF
    const aligned2 = new Array(F);
    const mean2 = Array.from({ length: R }, () => [0, 0, 0]);
    for (let f = 0; f < F; f++) {
      const al = kabschAlignPoints(rawCa[f], mean1);
      aligned2[f] = al;
      for (let r = 0; r < R; r++) {
        mean2[r][0] += al[r][0] / F;
        mean2[r][1] += al[r][1] / F;
        mean2[r][2] += al[r][2] / F;
      }
    }
    const values = new Array(R);
    let sum = 0, maxV = -Infinity, maxR = 1;
    for (let r = 0; r < R; r++) {
      let sq = 0;
      const mx = mean2[r][0], my = mean2[r][1], mz = mean2[r][2];
      for (let f = 0; f < F; f++) {
        const p = aligned2[f][r];
        const dx = p[0] - mx, dy = p[1] - my, dz = p[2] - mz;
        sq += dx * dx + dy * dy + dz * dz;
      }
      const val = round(Math.sqrt(sq / F), 4);
      values[r] = val;
      perResidueFlat.push(val);
      sum += val;
      if (val > maxV) { maxV = val; maxR = r + 1; }
      if (val < globalMin) globalMin = val;
      if (val > globalMax) globalMax = val;
    }
    chains.push({
      label: chainLabels[cIdx],
      residue_count: R,
      values,
      mean_A: round(sum / R, 3),
      max_A: round(maxV, 3),
      max_residue: maxR,
      ca_indices: caIdx,
    });
  });

  return {
    chains,
    per_residue_flat: perResidueFlat,
    min_A: round(Number.isFinite(globalMin) ? globalMin : 0, 3),
    max_A: round(Number.isFinite(globalMax) ? globalMax : 0, 3),
  };
}

// IUPAC dihedral angle in degrees [-180, 180] for four 3D points (p0, p1, p2, p3).
function dihedralDeg(p0, p1, p2, p3) {
  const b0x = p0[0] - p1[0], b0y = p0[1] - p1[1], b0z = p0[2] - p1[2];
  let b1x = p2[0] - p1[0], b1y = p2[1] - p1[1], b1z = p2[2] - p1[2];
  const b1Len = Math.hypot(b1x, b1y, b1z);
  if (!(b1Len > 1e-9)) return NaN;
  b1x /= b1Len; b1y /= b1Len; b1z /= b1Len;
  const b2x = p3[0] - p2[0], b2y = p3[1] - p2[1], b2z = p3[2] - p2[2];
  const d0 = b0x * b1x + b0y * b1y + b0z * b1z;
  const d2 = b2x * b1x + b2y * b1y + b2z * b1z;
  const vx = b0x - d0 * b1x, vy = b0y - d0 * b1y, vz = b0z - d0 * b1z;
  const wx = b2x - d2 * b1x, wy = b2y - d2 * b1y, wz = b2z - d2 * b1z;
  const cx = b1y * vz - b1z * vy, cy = b1z * vx - b1x * vz, cz = b1x * vy - b1y * vx;
  const x = vx * wx + vy * wy + vz * wz;
  const y = cx * wx + cy * wy + cz * wz;
  return (Math.atan2(y, x) * 180) / Math.PI;
}

function classifyRamaBasin(phi, psi) {
  if (phi >= -105 && phi <= -30 && psi >= -75 && psi <= 15) return 'alpha_R';
  if ((phi <= -95 || phi >= 165) && (psi >= 90 || psi <= -150)) return 'beta';
  if (phi > -95 && phi <= -40 && (psi >= 95 || psi <= -165)) return 'ppii';
  if (phi >= 30 && phi <= 105 && psi >= -15 && psi <= 85) return 'alpha_L';
  return 'other';
}

// Backbone (phi, psi) Ramachandran dihedrals for all peptide chains >= 3 residues,
// including Ace (headC) and NMe (tailN) caps so Ala4 gets full 3-residue Ramachandran maps.
function computeRamachandran(protein, pepFrames, chainLabels, dsspChainIndexMap) {
  const F = pepFrames.length;
  if (!protein?.chains?.length || !F) return null;
  const chains = [];
  protein.chains.forEach((chain, cIdx) => {
    const R = chain.residues.length;
    const defs = [];
    for (let r = 0; r < R; r++) {
      const res = chain.residues[r];
      const cPrev = r > 0 ? chain.residues[r - 1].c : (chain.cyclic ? chain.residues[R - 1].c : chain.headC);
      const nNext = r < R - 1 ? chain.residues[r + 1].n : (chain.cyclic ? chain.residues[0].n : chain.tailN);
      if (cPrev != null && nNext != null) {
        defs.push({ resNum: r + 1, cPrev, n: res.n, ca: res.ca, c: res.c, nNext });
      }
    }
    if (!defs.length) return;
    const M = defs.length;
    const phi = new Array(F * M);
    const psi = new Array(F * M);
    const counts = { alpha_R: 0, beta: 0, ppii: 0, alpha_L: 0, other: 0 };
    let totalValid = 0;
    for (let f = 0; f < F; f++) {
      const frame = pepFrames[f];
      const off = f * M;
      for (let k = 0; k < M; k++) {
        const d = defs[k];
        const ph = dihedralDeg(frame[d.cPrev], frame[d.n], frame[d.ca], frame[d.c]);
        const ps = dihedralDeg(frame[d.n], frame[d.ca], frame[d.c], frame[d.nNext]);
        const phR = round(ph, 1), psR = round(ps, 1);
        phi[off + k] = phR;
        psi[off + k] = psR;
        if (Number.isFinite(ph) && Number.isFinite(ps)) {
          counts[classifyRamaBasin(ph, ps)]++;
          totalValid++;
        }
      }
    }
    const denom = Math.max(1, totalValid);
    chains.push({
      label: chainLabels[cIdx],
      residue_count: R,
      residues: defs.map((d) => d.resNum),
      phi,
      psi,
      dssp_chain_index: dsspChainIndexMap.get(cIdx) ?? null,
      basins: {
        alpha_R: round(counts.alpha_R / denom, 4),
        beta: round(counts.beta / denom, 4),
        ppii: round(counts.ppii / denom, 4),
        alpha_L: round(counts.alpha_L / denom, 4),
        other: round(counts.other / denom, 4),
      },
    });
  });
  return chains.length ? { frames: F, chains } : null;
}

// Unwrap each protein chain continuously under PBC so DSSP, RMSF, and Ramachandran are exact across box faces.
function unwrapProteinFrames(protein, links, frames, boxes) {
  if (!boxes || !protein?.chains?.length) return frames;
  const n = frames[0].length;
  const adj = Array.from({ length: n }, () => []);
  for (const [a, b] of links) { adj[a].push(b); adj[b].push(a); }
  // Precompute BFS spanning forest over all protein atoms (backbone + caps + sidechains)
  const bfsOrder = [];
  const visited = new Uint8Array(n);
  for (const chain of protein.chains) {
    const seed = chain.residues[0].n;
    if (visited[seed]) continue;
    visited[seed] = 1;
    const queue = [seed];
    bfsOrder.push([seed, -1]);
    for (let q = 0; q < queue.length; q++) {
      const u = queue[q];
      for (const v of adj[u]) {
        if (visited[v] || !protein.role[v]) continue;
        visited[v] = 1;
        queue.push(v);
        bfsOrder.push([v, u]);
      }
    }
  }
  return frames.map((frame, f) => {
    const pbc = boxes[f];
    if (!pbc) return frame;
    const out = frame.slice();
    for (let k = 0; k < bfsOrder.length; k++) {
      const [atom, parent] = bfsOrder[k];
      if (parent < 0) continue;
      const base = out[parent];
      const delta = pbc.image(frame[parent], frame[atom]);
      out[atom] = [base[0] + delta[0], base[1] + delta[1], base[2] + delta[2]];
    }
    return out;
  });
}

// Full peptide structural atlas: DSSP fractions + per-frame codes (>=10 res),
// 2-pass per-chain Cα RMSF (>=3 res), and Ramachandran (phi, psi) (>=3 res including caps).
async function analyzePeptides(structure, frames, { boxes = null, existing = null } = {}) {
  const links0 = boxes?.[0]
    ? pbcCovalentNeighbors(structure.elements, frames[0], boxes[0])
    : covalentNeighbors(structure.elements, frames[0]);
  const protein = findBackbone(structure.elements, links0);
  if (!protein?.chains?.length) return { protein: null, atlas: {} };

  const pepFrames = unwrapProteinFrames(protein, links0, frames, boxes);
  const longChains = [];
  const dsspChainIndexMap = new Map();
  protein.chains.forEach((c, idx) => {
    if (c.residues.length >= 10) {
      dsspChainIndexMap.set(idx, longChains.length);
      longChains.push(c);
    }
  });

  // Preserve custom recording labels (e.g. 'Left · Ac-(Ala)₁₅-NHMe') when available.
  const existingPeps = existing?.peptides?.length
    ? existing.peptides
    : existing?.peptide ? [existing.peptide] : [];
  const defaultLabel = (cIdx, total) => (total > 1 ? 'Chain ' + (cIdx < 26 ? String.fromCharCode(65 + cIdx) : String(cIdx + 1)) : null);
  const chainLabels = protein.chains.map((c, cIdx) => {
    const dsspIdx = dsspChainIndexMap.get(cIdx);
    if (dsspIdx != null && existingPeps.length === longChains.length && existingPeps[dsspIdx]?.label) {
      return existingPeps[dsspIdx].label;
    }
    return defaultLabel(cIdx, protein.chains.length);
  });

  const atlas = {};
  if (longChains.length) {
    try {
      await loadDssp();
      const series = assignSecondarySeries({ chains: longChains }, pepFrames);
      if (series) {
        const alphabet = Array.from('HGTCBEIS');
        let offset = 0;
        const perChain = longChains.map((c, idx) => {
          const count = c.residues.length, start = offset;
          offset += count;
          const codes = series.map((row) => row.slice(start, start + count));
          const existingMatch = existingPeps.length === longChains.length && existingPeps[idx]?.residue_count === count
            ? existingPeps[idx] : null;
          const fractions = existingMatch?.fractions ?? Object.fromEntries(alphabet.map((code) => [
            code,
            codes.map((row) => {
              let hits = 0;
              for (let r = 0; r < count; r++) if (row[r] === code) hits++;
              return hits / count;
            }),
          ]));
          const label = existingMatch?.label ?? (longChains.length > 1 ? 'Chain ' + (idx < 26 ? String.fromCharCode(65 + idx) : String(idx + 1)) : undefined);
          return {
            method: existingMatch?.method ?? 'DSSP (MDTraj)',
            residue_count: count,
            ...(label ? { label } : {}),
            fractions,
            codes,
          };
        });
        if (perChain.length === 1 && !existing?.peptides?.length) atlas.peptide = perChain[0];
        else atlas.peptides = perChain;
      }
    } catch {}
  }

  const rmsf = computeBackboneRmsf(protein, pepFrames, chainLabels);
  if (rmsf) {
    atlas.rmsf = rmsf;
    // Also mirror per-chain rmsf onto peptide / peptides entries for convenience
    const targetPeps = atlas.peptides ?? (atlas.peptide ? [atlas.peptide] : []);
    protein.chains.forEach((_, cIdx) => {
      const dIdx = dsspChainIndexMap.get(cIdx);
      if (dIdx != null && targetPeps[dIdx]) {
        targetPeps[dIdx].rmsf = rmsf.chains[cIdx].values;
      }
    });
  }

  const ramachandran = computeRamachandran(protein, pepFrames, chainLabels, dsspChainIndexMap);
  if (ramachandran) atlas.ramachandran = ramachandran;

  return { protein, atlas, chainLabels };
}

// Geometric H-bond network analyzer:
// D, A in {N, O, F, S}, r_DH <= 1.25 Å, r_DA <= 3.5 Å, angle(H-D...A) <= 30 deg, MIC-aware under PBC.
// Computes N_HB(t), peptide i->i+4 / i->i+3 breakdown, top persistent pairs, and water intermittent C_HB(tau)/tau_HB.
function analyzeHBonds(structure, frames, { times_fs, boxes = null, protein = null, chainLabels = null, triplets = null, prodStart = 0, reactiveHFrames = null } = {}) {
  const F = frames.length;
  const elements = structure.elements;
  const N = elements.length;
  if (!F || !N) return null;

  // Map peptide backbone N and O atoms for biological labeling & i->i+4 / i->i+3 classification
  const bbInfo = new Map();
  if (protein?.chains?.length) {
    const multi = protein.chains.length > 1;
    protein.chains.forEach((chain, cIdx) => {
      const rawLab = chainLabels?.[cIdx] ?? (multi ? 'Chain ' + String.fromCharCode(65 + cIdx) : '');
      const shortChain = multi ? rawLab.split('·')[0].trim() : '';
      chain.residues.forEach((r, rIdx) => {
        bbInfo.set(r.n, { chainIdx: cIdx, resIdx: rIdx, kind: 'N', shortChain });
        bbInfo.set(r.o, { chainIdx: cIdx, resIdx: rIdx, kind: 'O', shortChain });
      });
    });
  }

  const classifyPair = (dAtom, aAtom) => {
    const dBB = bbInfo.get(dAtom), aBB = bbInfo.get(aAtom);
    if (dBB && aBB && dBB.kind === 'N' && aBB.kind === 'O' && dBB.chainIdx === aBB.chainIdx) {
      const delta = dBB.resIdx - aBB.resIdx;
      if (delta === 4) return 'i→i+4';
      if (delta === 3) return 'i→i+3';
      if (delta === 5) return 'i→i+5';
      return 'backbone';
    }
    return 'other';
  };
  const labelPair = (dAtom, aAtom) => {
    const dBB = bbInfo.get(dAtom), aBB = bbInfo.get(aAtom);
    if (dBB && aBB && dBB.kind === 'N' && aBB.kind === 'O') {
      if (dBB.shortChain) {
        const apfx = aBB.shortChain && aBB.chainIdx !== dBB.chainIdx ? `${aBB.shortChain} ` : '';
        return `${dBB.shortChain} ${dBB.resIdx + 1}N···${apfx}${aBB.resIdx + 1}O`;
      }
      return `Res ${dBB.resIdx + 1} N···Res ${aBB.resIdx + 1} O`;
    }
    return `${elements[dAtom]}${dAtom + 1}–H···${elements[aAtom]}${aAtom + 1}`;
  };

  // Fast dedicated water path (exact molecule triplets + intermittent H-bond lifetime C_HB(tau))
  if (triplets && boxes) {
    const M = triplets.length / 3;
    const count = new Array(F).fill(0);
    const pairStats = new Map();
    const oIndices = Int32Array.from({ length: M }, (_, m) => triplets[3 * m]);
    const h1Idx = Int32Array.from({ length: M }, (_, m) => triplets[3 * m + 1]);
    const h2Idx = Int32Array.from({ length: M }, (_, m) => triplets[3 * m + 2]);
    const trackLifetime = F >= 4 && Array.isArray(times_fs) && times_fs.length === F;
    const prodPairs = trackLifetime ? new Array(F - prodStart) : null;

    for (let f = 0; f < F; f++) {
      const frame = frames[f], pbc = boxes[f];
      const h1x = new Float64Array(M), h1y = new Float64Array(M), h1z = new Float64Array(M), h1l = new Float64Array(M);
      const h2x = new Float64Array(M), h2y = new Float64Array(M), h2z = new Float64Array(M), h2l = new Float64Array(M);
      for (let m = 0; m < M; m++) {
        const O = frame[oIndices[m]];
        const v1 = pbc.image(O, frame[h1Idx[m]]), v2 = pbc.image(O, frame[h2Idx[m]]);
        h1x[m] = v1[0]; h1y[m] = v1[1]; h1z[m] = v1[2]; h1l[m] = Math.hypot(v1[0], v1[1], v1[2]) || 1;
        h2x[m] = v2[0]; h2y[m] = v2[1]; h2z[m] = v2[2]; h2l[m] = Math.hypot(v2[0], v2[1], v2[2]) || 1;
      }
      const frameKeys = trackLifetime && f >= prodStart ? [] : null;
      let frameCnt = 0;
      forEachPair(frame, oIndices, HBOND_R_DA, pbc, (m1, m2, dx, dy, dz, d2) => {
        if (d2 <= HBOND_R_DA_MIN2) return;
        const d = Math.sqrt(d2), invD = 1 / d;
        const c1a = (h1x[m1] * dx + h1y[m1] * dy + h1z[m1] * dz) * invD / h1l[m1];
        const c1b = (h2x[m1] * dx + h2y[m1] * dy + h2z[m1] * dz) * invD / h2l[m1];
        if (c1a >= HBOND_COS_HDA || c1b >= HBOND_COS_HDA) {
          frameCnt++;
          const key = m1 * M + m2;
          if (frameKeys) frameKeys.push(key);
          let st = pairStats.get(key);
          if (!st) { st = { d: oIndices[m1], a: oIndices[m2], hits: 0, sumR: 0 }; pairStats.set(key, st); }
          st.hits++; st.sumR += d;
        }
        const c2a = -(h1x[m2] * dx + h1y[m2] * dy + h1z[m2] * dz) * invD / h1l[m2];
        const c2b = -(h2x[m2] * dx + h2y[m2] * dy + h2z[m2] * dz) * invD / h2l[m2];
        if (c2a >= HBOND_COS_HDA || c2b >= HBOND_COS_HDA) {
          frameCnt++;
          const key = m2 * M + m1;
          if (frameKeys) frameKeys.push(key);
          let st = pairStats.get(key);
          if (!st) { st = { d: oIndices[m2], a: oIndices[m1], hits: 0, sumR: 0 }; pairStats.set(key, st); }
          st.hits++; st.sumR += d;
        }
      });
      count[f] = frameCnt;
      if (frameKeys) prodPairs[f - prodStart] = Int32Array.from(frameKeys);
    }

    // Intermittent H-bond correlation C_HB(tau) = <h(0)h(tau)> / <h> over production frames
    let lifetime = null;
    if (prodPairs && prodPairs.length >= 4) {
      const plan = buildMsdLags(times_fs, F, prodStart);
      if (plan && plan.uniform) {
        const { FpUse, dt0, lagList } = plan;
        const dtPs = dt0 / 1000;
        const maxC = Math.min(lagList.length, 48);
        const step = lagList.length > maxC ? lagList.length / maxC : 1;
        const lags = [];
        for (let k = 0; k < maxC; k++) {
          const l = lagList[Math.min(lagList.length - 1, Math.floor(k * step))];
          if (!lags.length || lags.at(-1) !== l) lags.push(l);
        }
        if (lags.at(-1) !== lagList.at(-1)) lags.push(lagList.at(-1));
        const seen = new Int32Array(M * M);
        let stamp = 0;
        const tauPs = [0], cHb = [1.0];
        for (const l of lags) {
          const origins = FpUse - l;
          if (origins < 1) continue;
          let num = 0, den = 0;
          for (let f = 0; f < origins; f++) {
            const p0 = prodPairs[f], p1 = prodPairs[f + l];
            if (!p0.length) continue;
            den += p0.length;
            if (++stamp >= 0x7ffffff0) { seen.fill(0); stamp = 1; }
            for (let k = 0; k < p1.length; k++) seen[p1[k]] = stamp;
            for (let k = 0; k < p0.length; k++) if (seen[p0[k]] === stamp) num++;
          }
          if (den > 0) {
            tauPs.push(round(l * dtPs, 5));
            cHb.push(round(num / den, 4));
          }
        }
        // Estimate intermittent tau_HB: exact 1/e crossing or log-linear exponential fit
        const invE = Math.exp(-1);
        let tau1e = null;
        for (let i = 1; i < cHb.length; i++) {
          if (cHb[i] <= invE && cHb[i - 1] > invE) {
            const frac = (cHb[i - 1] - invE) / Math.max(1e-9, cHb[i - 1] - cHb[i]);
            tau1e = tauPs[i - 1] + frac * (tauPs[i] - tauPs[i - 1]);
            break;
          }
        }
        let sx = 0, sy = 0, sxx = 0, sxy = 0, cntFit = 0;
        for (let i = 1; i < cHb.length; i++) {
          if (cHb[i] >= 0.12 && cHb[i] <= 0.96) {
            const x = tauPs[i], y = Math.log(cHb[i]);
            sx += x; sy += y; sxx += x * x; sxy += x * y; cntFit++;
          }
        }
        let tauFit = null;
        if (cntFit >= 2) {
          const den = cntFit * sxx - sx * sx;
          const sl = Math.abs(den) > 1e-12 ? (cntFit * sxy - sx * sy) / den : 0;
          if (sl < -1e-6) tauFit = -1 / sl;
        }
        const tauBest = tau1e ?? tauFit;
        lifetime = {
          tau_ps: tauPs,
          c_hb: cHb,
          tau_hb_ps: tauBest !== null ? round(tauBest, 3) : null,
          tau_1e_ps: tau1e !== null ? round(tau1e, 3) : null,
          extrapolated: tau1e === null && tauFit !== null,
        };
      }
    }

    const persistent = [...pairStats.values()]
      .sort((a, b) => b.hits - a.hits)
      .filter((p) => F === 1 || p.hits / F >= 0.05)
      .slice(0, 8)
      .map((p) => ({
        donor: p.d,
        acceptor: p.a,
        label: labelPair(p.d, p.a),
        kind: 'other',
        occupancy: round(p.hits / F, 4),
        mean_r_DA: round(p.sumR / p.hits, 2),
      }));

    return summarizeHBonds(count, persistent, null, lifetime, F);
  }

  // General H-bond path (peptides, DNA, small molecules, periodic mixtures)
  const daIndices = [], hIndices = [];
  for (let i = 0; i < N; i++) {
    if (HBOND_EL.has(elements[i])) daIndices.push(i);
    else if (elements[i] === 'H') hIndices.push(i);
  }
  if (daIndices.length < 2 || !hIndices.length) return null;
  const nDA = daIndices.length;

  const daAndH = Int32Array.from([...daIndices, ...hIndices]);
  // Fast donor-H covalent attachment finder (uses spatial grid via forEachPair on larger systems)
  const findDonorHs = (frame, pbc) => {
    const out = Array.from({ length: nDA }, () => []);
    if (nDA * hIndices.length > 4096) {
      forEachPair(frame, daAndH, 1.25, pbc, (a, b, _dx, _dy, _dz, d2) => {
        if (d2 <= 0.25 || d2 > HBOND_R_DH2) return;
        const aIsDA = a < nDA, bIsDA = b < nDA;
        if (aIsDA === bIsDA) return;
        const daPos = aIsDA ? a : b;
        const hAtom = daAndH[aIsDA ? b : a];
        out[daPos].push(hAtom);
      });
      return out;
    }
    for (let a = 0; a < nDA; a++) {
      const p = frame[daIndices[a]];
      for (let hi = 0; hi < hIndices.length; hi++) {
        const hAtom = hIndices[hi], q = frame[hAtom];
        let dx, dy, dz;
        if (pbc) { [dx, dy, dz] = pbc.image(p, q); }
        else { dx = q[0] - p[0]; dy = q[1] - p[1]; dz = q[2] - p[2]; }
        const d2 = dx * dx + dy * dy + dz * dz;
        if (d2 <= HBOND_R_DH2 && d2 > 0.25) out[a].push(hAtom);
      }
    }
    return out;
  };
  let curDonorHs = findDonorHs(frames[0], boxes?.[0] ?? null);

  const count = new Array(F).fill(0);
  const byKind = protein ? { i4: new Array(F).fill(0), i3: new Array(F).fill(0), other: new Array(F).fill(0) } : null;
  const pairStats = new Map();
  const daTyped = Int32Array.from(daIndices);

  for (let f = 0; f < F; f++) {
    const frame = frames[f], pbc = boxes?.[f] ?? null;
    // Verify current donor-H bonds are still intact; refresh and cache on proton hops or reactive H events
    let needRefresh = Boolean(reactiveHFrames?.has(f));
    if (!needRefresh) {
      outerCheck: for (let a = 0; a < nDA; a++) {
        const hs = curDonorHs[a];
        if (!hs.length) continue;
        const p = frame[daIndices[a]];
        for (let k = 0; k < hs.length; k++) {
          const q = frame[hs[k]];
          const v = pbc ? pbc.image(p, q) : [q[0] - p[0], q[1] - p[1], q[2] - p[2]];
          if (v[0] * v[0] + v[1] * v[1] + v[2] * v[2] > HBOND_R_DH2) { needRefresh = true; break outerCheck; }
        }
      }
    }
    if (needRefresh) curDonorHs = findDonorHs(frame, pbc);
    const donorHs = curDonorHs;

    // Precompute D->H unit vectors for this frame
    const dhVecs = donorHs.map((hs, a) => {
      if (!hs.length) return null;
      const p = frame[daIndices[a]];
      return hs.map((hAtom) => {
        const q = frame[hAtom];
        const v = pbc ? pbc.image(p, q) : [q[0] - p[0], q[1] - p[1], q[2] - p[2]];
        const l = Math.hypot(v[0], v[1], v[2]) || 1;
        return [v[0], v[1], v[2], 1 / l];
      });
    });

    let fCnt = 0, fI4 = 0, fI3 = 0, fOther = 0;
    const checkDir = (di, ai, dx, dy, dz, d, invD) => {
      const vecs = dhVecs[di];
      if (!vecs) return;
      for (let k = 0; k < vecs.length; k++) {
        const vh = vecs[k];
        const cosA = (vh[0] * dx + vh[1] * dy + vh[2] * dz) * invD * vh[3];
        if (cosA < HBOND_COS_HDA) continue;
        // Reject covalent bridges where H..A <= 1.15 Å
        const hax = dx - vh[0], hay = dy - vh[1], haz = dz - vh[2];
        if (hax * hax + hay * hay + haz * haz <= HBOND_R_HA_MIN2) continue;
        const dAtom = daIndices[di], aAtom = daIndices[ai];
        const kind = classifyPair(dAtom, aAtom);
        fCnt++;
        if (byKind) {
          if (kind === 'i→i+4') fI4++;
          else if (kind === 'i→i+3') fI3++;
          else fOther++;
        }
        const key = dAtom * N + aAtom;
        let st = pairStats.get(key);
        if (!st) { st = { d: dAtom, a: aAtom, kind, hits: 0, sumR: 0 }; pairStats.set(key, st); }
        st.hits++; st.sumR += d;
        break; // at most one H-bond per directed D->A pair per frame
      }
    };

    forEachPair(frame, daTyped, HBOND_R_DA, pbc, (a, b, dx, dy, dz, d2) => {
      if (d2 <= HBOND_R_DA_MIN2) return;
      const d = Math.sqrt(d2), invD = 1 / d;
      checkDir(a, b, dx, dy, dz, d, invD);
      checkDir(b, a, -dx, -dy, -dz, d, invD);
    });
    count[f] = fCnt;
    if (byKind) { byKind.i4[f] = fI4; byKind.i3[f] = fI3; byKind.other[f] = fOther; }
  }

  const persistent = [...pairStats.values()]
    .sort((a, b) => b.hits - a.hits)
    .filter((p) => F === 1 || p.hits / F >= 0.05)
    .slice(0, 10)
    .map((p) => ({
      donor: p.d,
      acceptor: p.a,
      label: labelPair(p.d, p.a),
      kind: p.kind,
      occupancy: round(p.hits / F, 4),
      mean_r_DA: round(p.sumR / p.hits, 2),
    }));

  return summarizeHBonds(count, persistent, byKind, null, F);
}

function summarizeHBonds(count, persistent, byKind, lifetime, F) {
  let sum = 0, sum2 = 0, min = Infinity, max = -Infinity;
  for (const v of count) {
    sum += v; sum2 += v * v;
    if (v < min) min = v;
    if (v > max) max = v;
  }
  if (max <= 0 && !persistent.length) return null;
  const mean = sum / Math.max(1, F);
  const std = Math.sqrt(Math.max(0, sum2 / Math.max(1, F) - mean * mean));
  return {
    count,
    mean: round(mean, 2),
    std: round(std, 2),
    min,
    max,
    ...(byKind ? { by_kind: byKind } : {}),
    persistent,
    ...(lifetime ? { lifetime } : {}),
  };
}

// Reactive bond-event detector with hysteretic thresholds:
// break > 1.35(r_i+r_j), form < 1.15(r_i+r_j), confirmed >= 2 consecutive frames.
// Returns null (completely silent) when no covalent bonds change.
function detectBondEvents(structure, frames, { times_fs, boxes = null } = {}) {
  const F = frames.length;
  const elements = structure.elements;
  const N = elements.length;
  if (F < 3 || N < 2 || N > 3000) return null;

  const radii = Float64Array.from(elements, (el) => covalentRadii[el] ?? 0.88);
  const skipAtom = Uint8Array.from(elements, (el) => (IONIC_METALS.has(el) ? 1 : 0));
  const activeIndices = [];
  let maxR = 0;
  for (let i = 0; i < N; i++) {
    if (skipAtom[i]) continue;
    activeIndices.push(i);
    if (radii[i] > maxR) maxR = radii[i];
  }
  if (activeIndices.length < 2) return null;

  const formCut = (elA, elB, rA, rB) => {
    if (elA === 'H' && elB === 'H') return 0.85;
    if (elA === 'F' && elB === 'F') return 1.50;
    return 1.15 * (rA + rB);
  };
  const breakCut = (elA, elB, rA, rB) => {
    if (elA === 'H' && elB === 'H') return 1.05;
    if (elA === 'F' && elB === 'F') return 1.75;
    return 1.35 * (rA + rB);
  };

  const maxInitCut = Math.max(2.38 * maxR, 1.55);
  const maxFormCut = Math.max(2.30 * maxR, 1.50);
  const activeTyped = Int32Array.from(activeIndices);

  // Frame 0 initial covalent bond graph
  const bonded = new Map(); // key -> { i, j, breakCut2, formCut2, breakStreak, breakStartD }
  forEachPair(frames[0], activeTyped, maxInitCut, boxes?.[0] ?? null, (a, b, _dx, _dy, _dz, d2) => {
    const i = activeIndices[a], j = activeIndices[b];
    if (isCovalentBond(elements[i], elements[j], d2, radii[i], radii[j])) {
      const lo = Math.min(i, j), hi = Math.max(i, j);
      const fc = formCut(elements[lo], elements[hi], radii[lo], radii[hi]);
      const bc = breakCut(elements[lo], elements[hi], radii[lo], radii[hi]);
      bonded.set(lo * N + hi, { i: lo, j: hi, formCut2: fc * fc, breakCut2: bc * bc, streak: 0, startD: 0 });
    }
  });

  let formStreaks = new Map(); // key -> { i, j, count, startD }
  const events = [];
  let brokenCount = 0, formedCount = 0;

  for (let f = 1; f < F; f++) {
    const frame = frames[f], pbc = boxes?.[f] ?? null;

    // 1. Check all currently bonded pairs for hysteretic breaking (> 1.35*(r_i+r_j) for >=2 consecutive frames)
    const toRemove = [];
    for (const [key, b] of bonded) {
      const p = frame[b.i], q = frame[b.j];
      const v = pbc ? pbc.image(p, q) : [q[0] - p[0], q[1] - p[1], q[2] - p[2]];
      const d2 = v[0] * v[0] + v[1] * v[1] + v[2] * v[2];
      if (d2 > b.breakCut2) {
        if (b.streak === 0) b.startD = Math.sqrt(d2);
        b.streak++;
        if (b.streak >= 2) {
          toRemove.push(key);
          brokenCount++;
          if (events.length < 200) {
            events.push({
              type: 'broke',
              frame: f - 1,
              time_fs: Number.isFinite(times_fs?.[f - 1]) ? round(times_fs[f - 1], 3) : null,
              atoms: [b.i, b.j],
              elements: [elements[b.i], elements[b.j]],
              label: `${elements[b.i]}${b.i + 1}–${elements[b.j]}${b.j + 1}`,
              distance_A: round(b.startD, 2),
            });
          }
        }
      } else {
        b.streak = 0;
      }
    }
    for (const key of toRemove) bonded.delete(key);

    // 2. Scan close non-bonded pairs for hysteretic formation (< 1.15*(r_i+r_j) for >=2 consecutive frames)
    const nextForm = new Map();
    forEachPair(frame, activeTyped, maxFormCut, pbc, (a, b, _dx, _dy, _dz, d2) => {
      const i = activeIndices[a], j = activeIndices[b];
      const lo = Math.min(i, j), hi = Math.max(i, j);
      const key = lo * N + hi;
      if (bonded.has(key)) return;
      const fc = formCut(elements[lo], elements[hi], radii[lo], radii[hi]);
      if (d2 >= fc * fc || d2 <= 0.0625) return;
      const prev = formStreaks.get(key);
      if (prev) {
        const bc = breakCut(elements[lo], elements[hi], radii[lo], radii[hi]);
        bonded.set(key, { i: lo, j: hi, formCut2: fc * fc, breakCut2: bc * bc, streak: 0, startD: 0 });
        formedCount++;
        if (events.length < 200) {
          events.push({
            type: 'formed',
            frame: f - 1,
            time_fs: Number.isFinite(times_fs?.[f - 1]) ? round(times_fs[f - 1], 3) : null,
            atoms: [lo, hi],
            elements: [elements[lo], elements[hi]],
            label: `${elements[lo]}${lo + 1}–${elements[hi]}${hi + 1}`,
            distance_A: round(prev.startD, 2),
          });
        }
      } else {
        nextForm.set(key, { i: lo, j: hi, startD: Math.sqrt(d2) });
      }
    });
    formStreaks = nextForm;
  }

  if (!events.length) return null;
  events.sort((a, b) => a.frame - b.frame);
  return {
    events,
    total_events: brokenCount + formedCount,
    broken_count: brokenCount,
    formed_count: formedCount,
  };
}

export async function analyzeFrames(structure, frames, options = {}) {
  const heavy = structure.elements.flatMap((el, i) => (el === 'H' ? [] : [i]));
  if (!heavy.length || !frames?.length) return {};
  const reference = frames[0];
  const existing = options.existing ?? null;
  const isPeriodic = Boolean(structure.cell || options.cells?.length);

  if (isPeriodic) {
    const pbc0 = periodic(options.cells?.[0] ?? structure.cell);
    const boxes = pbc0 ? frames.map((_, f) => (options.cells?.[f] && periodic(options.cells[f])) || pbc0) : null;
    const triplets = pbc0 ? findWaterTriplets(structure.elements, frames[0], pbc0) : null;
    const water = triplets ? analyzeWater(structure, frames, options) : null;

    if (water) {
      const hbonds = analyzeHBonds(structure, frames, {
        times_fs: options.times_fs,
        boxes,
        triplets,
        prodStart: water.production_start_frame ?? 0,
      });
      const bond_events = detectBondEvents(structure, frames, { times_fs: options.times_fs, boxes });
      const protons = analyzeProtons(structure.elements, frames, { times_fs: options.times_fs, cells: options.cells, cell: structure.cell });
      return {
        _v: 3,
        heavy_atom_count: heavy.length,
        water,
        ...(hbonds ? { hbonds } : {}),
        ...(bond_events ? { bond_events } : {}),
        ...(protons ? { protons } : {}),
      };
    }

    // Generalized non-water periodic trajectory: scope peptide analysis to focus_range when present
    // (e.g. solvated Chignolin in water) so solute unwrapping, DSSP, RMSF, Ramachandran, and intraprotein
    // H-bonds stay fast and match the default solute view.
    const general_periodic = pbc0 ? analyzePeriodicLiquid(structure, frames, options) : null;
    const [lo, hi] = Array.isArray(structure.focus_range) && structure.focus_range.length === 2 ? structure.focus_range : [];
    const hasFocus = Number.isInteger(lo) && Number.isInteger(hi) && lo >= 0 && hi - lo >= 4 && hi <= structure.elements.length;
    const pepStruct = hasFocus ? { elements: structure.elements.slice(lo, hi) } : structure;
    const pepFramesIn = hasFocus ? frames.map((frame) => frame.slice(lo, hi)) : frames;
    const { protein, atlas, chainLabels } = await analyzePeptides(pepStruct, pepFramesIn, { boxes, existing })
      .catch(() => ({ protein: null, atlas: {}, chainLabels: null }));
    if (hasFocus && lo > 0 && atlas.rmsf?.chains?.length) {
      for (const ch of atlas.rmsf.chains) ch.ca_indices = ch.ca_indices.map((i) => i + lo);
    }
    const bond_events = detectBondEvents(structure, frames, { times_fs: options.times_fs, boxes });
    const reactiveHFrames = bond_events?.events?.length
      ? new Set(bond_events.events.filter((ev) => ev.elements.includes('H')).map((ev) => ev.frame))
      : null;
    let hbonds;
    if (hasFocus && protein) {
      hbonds = analyzeHBonds(pepStruct, pepFramesIn, { times_fs: options.times_fs, boxes, protein, chainLabels, reactiveHFrames });
      if (lo > 0 && hbonds?.persistent?.length) {
        for (const p of hbonds.persistent) { p.donor += lo; p.acceptor += lo; }
      }
    } else {
      hbonds = analyzeHBonds(structure, frames, { times_fs: options.times_fs, boxes, protein, chainLabels, reactiveHFrames });
    }

    // Retain heavy-atom unwrapped displacement series as well
    const unwrapped = heavy.map((i) => [...reference[i]]);
    let prevFrac = boxes?.[0] ? heavy.map((i) => boxes[0].fractions(reference[i])) : null;
    const displacement = [0];
    for (let f = 1; f < frames.length; f++) {
      const prev = frames[f - 1], cur = frames[f], pbc = boxes?.[f], prevBox = boxes?.[f - 1];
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
    const protons = analyzeProtons(structure.elements, frames, { times_fs: options.times_fs, cells: options.cells, cell: structure.cell });
    return {
      ...(existing ?? {}),
      _v: 3,
      ...atlas,
      ...(general_periodic ? { general_periodic } : {}),
      ...(hbonds ? { hbonds } : {}),
      ...(bond_events ? { bond_events } : {}),
      ...(protons ? { protons } : {}),
      displacement,
      heavy_atom_count: heavy.length,
    };
  }

  // Non-periodic (gas-phase) trajectory
  const skipGlobalRmsd = Boolean(existing?.peptides?.length > 1 && !existing.rmsd);
  const rmsd = skipGlobalRmsd
    ? undefined
    : existing?.rmsd?.length === frames.length
      ? existing.rmsd
      : frames.map((frame) => {
        const rotated = alignedView(frame, reference, structure.elements).positions;
        const mean = [0, 0, 0];
        for (const i of heavy)
          for (let k = 0; k < 3; k++) mean[k] += (rotated[i][k] - reference[i][k]) / heavy.length;
        let squared = 0;
        for (const i of heavy)
          for (let k = 0; k < 3; k++) squared += (rotated[i][k] - reference[i][k] - mean[k]) ** 2;
        return Math.sqrt(squared / heavy.length);
      });

  const { protein, atlas, chainLabels } = await analyzePeptides(structure, frames, { existing }).catch(() => ({ protein: null, atlas: {}, chainLabels: null }));
  const bond_events = detectBondEvents(structure, frames, { times_fs: options.times_fs });
  const reactiveHFrames = bond_events?.events?.length
    ? new Set(bond_events.events.filter((ev) => ev.elements.includes('H')).map((ev) => ev.frame))
    : null;
  const hbonds = analyzeHBonds(structure, frames, { times_fs: options.times_fs, protein, chainLabels, reactiveHFrames });
  const protons = analyzeProtons(structure.elements, frames, { times_fs: options.times_fs });

  return {
    ...(existing ?? {}),
    _v: 3,
    ...atlas,
    ...(hbonds ? { hbonds } : {}),
    ...(bond_events ? { bond_events } : {}),
    ...(protons ? { protons } : {}),
    ...(rmsd ? { rmsd } : {}),
    heavy_atom_count: heavy.length,
  };
}
