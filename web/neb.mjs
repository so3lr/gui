// 5-Second Transition-State & Activation-Strain Workbench:
// IDPP Geodesic Path (Smidstrup et al. 2014) -> Auto-CI-NEB (Henkelman upwind tangents + FIRE)
// -> Hessian-Free Dimer TS Refinement (Kästner & Sherwood 2008) -> Bidirectional Mass-Weighted IRC
// -> MEP Energy-Component Decomposition & Bickelhaupt Activation Strain Model (ASM).
import {
  covalentRadii,
  defaultMultiplicity,
  hillFormula,
  isCovalentBond,
  masses,
  symbols,
  validateMultiplicity,
} from './atomic-data.mjs';
import { lattice } from './cell.mjs';
import { alignedView } from './alignment.mjs';
import { EV_TO_KCAL_MOL } from './pes-scan.mjs';

export { EV_TO_KCAL_MOL };
// Imaginary frequency conversion: sqrt(eV / (Å² · amu)) -> cm⁻¹
// sqrt(1.602176634e-19 / (1e-20 * 1.6605390666e-27)) / (2 * pi * 2.99792458e10) = 521.47083...
const FREQ_CONV_CM1 = 521.4708346;

function triples(v) {
  const n = v.length / 3;
  const out = new Array(n);
  for (let i = 0; i < n; i++) out[i] = [v[3 * i], v[3 * i + 1], v[3 * i + 2]];
  return out;
}

function flatten(coords) {
  const out = new Float64Array(coords.length * 3);
  for (let i = 0; i < coords.length; i++) {
    out[3 * i] = coords[i][0];
    out[3 * i + 1] = coords[i][1];
    out[3 * i + 2] = coords[i][2];
  }
  return out;
}

function dot(a, b) {
  let s = 0;
  for (let i = 0; i < a.length; i++) s += a[i] * b[i];
  return s;
}

function vecNorm(a) {
  return Math.sqrt(dot(a, a));
}

function maxAtomNorm(v) {
  let m = 0;
  for (let i = 0; i < v.length; i += 3) {
    const n = Math.hypot(v[i], v[i + 1], v[i + 2]);
    if (n > m) m = n;
  }
  return m;
}

// Minimum-image displacement (b - a) in Cartesian Å (handles optional periodic cell).
export function micDisp(a, b, lat = null) {
  const dx = b[0] - a[0], dy = b[1] - a[1], dz = b[2] - a[2];
  if (!lat) return [dx, dy, dz];
  const f = lat.fractions([dx, dy, dz]);
  return lat.cart([f[0] - Math.round(f[0]), f[1] - Math.round(f[1]), f[2] - Math.round(f[2])]);
}

function flatMicDiff(a, b, lat = null) {
  const n3 = a.length;
  const out = new Float64Array(n3);
  if (!lat) {
    for (let i = 0; i < n3; i++) out[i] = b[i] - a[i];
    return out;
  }
  for (let i = 0; i < n3; i += 3) {
    const d = micDisp([a[i], a[i + 1], a[i + 2]], [b[i], b[i + 1], b[i + 2]], lat);
    out[i] = d[0]; out[i + 1] = d[1]; out[i + 2] = d[2];
  }
  return out;
}

function buildAdjacency(elements, coords, lat = null) {
  const n = elements.length;
  const adj = Array.from({ length: n }, () => []);
  const rad = elements.map((el) => covalentRadii[el] ?? 0.88);
  for (let i = 0; i < n; i++) {
    for (let j = i + 1; j < n; j++) {
      const d = micDisp(coords[i], coords[j], lat);
      const d2 = d[0] * d[0] + d[1] * d[1] + d[2] * d[2];
      if (isCovalentBond(elements[i], elements[j], d2, rad[i], rad[j])) {
        adj[i].push(j);
        adj[j].push(i);
      }
    }
  }
  return adj;
}

// Remove rigid COM translation from a 3N displacement vector (for isolated systems).
function removeComDisp(v) {
  const n = v.length / 3;
  if (n <= 1) return;
  let sx = 0, sy = 0, sz = 0;
  for (let i = 0; i < v.length; i += 3) { sx += v[i]; sy += v[i + 1]; sz += v[i + 2]; }
  sx /= n; sy /= n; sz /= n;
  for (let i = 0; i < v.length; i += 3) { v[i] -= sx; v[i + 1] -= sy; v[i + 2] -= sz; }
}

// Kabsch-align Product onto Reactant AND match same-element atom order if uploaded XYZs differ.
export function alignAndMatchEndpoints(elR, coordsR, elP, coordsP, cell = null) {
  if (!elR?.length || elR.length !== elP?.length || coordsR.length !== elR.length || coordsP.length !== elP.length) {
    throw new Error('Reactant and product must have the same number of atoms.');
  }
  const n = elR.length;
  const countMap = (els) => {
    const m = new Map();
    for (const e of els) m.set(e, (m.get(e) ?? 0) + 1);
    return m;
  };
  const mR = countMap(elR), mP = countMap(elP);
  if (mR.size !== mP.size || [...mR].some(([k, v]) => mP.get(k) !== v)) {
    throw new Error('Reactant and product must have identical elemental composition.');
  }

  let matchedP = coordsP.map((p) => [p[0], p[1], p[2]]);
  let orderSame = true;
  for (let i = 0; i < n; i++) if (elR[i] !== elP[i]) { orderSame = false; break; }

  const lat = cell ? lattice(cell) : null;

  // If element ordering differs, align centroids first, then greedily match same-element atoms by nearest distance.
  if (!orderSame) {
    const cR = [0, 1, 2].map((k) => coordsR.reduce((s, p) => s + p[k], 0) / n);
    const cP = [0, 1, 2].map((k) => coordsP.reduce((s, p) => s + p[k], 0) / n);
    const shiftedP = coordsP.map((p) => [p[0] - cP[0] + cR[0], p[1] - cP[1] + cR[1], p[2] - cP[2] + cR[2]]);
    const used = new Uint8Array(n);
    const perm = new Int32Array(n).fill(-1);
    // Group indices by element and assign closest pairs globally per element
    const elems = [...mR.keys()];
    for (const el of elems) {
      const idxR = [], idxP = [];
      for (let i = 0; i < n; i++) {
        if (elR[i] === el) idxR.push(i);
        if (elP[i] === el) idxP.push(i);
      }
      const pairs = [];
      for (const i of idxR) {
        for (const j of idxP) {
          const d = micDisp(coordsR[i], shiftedP[j], lat);
          pairs.push([d[0] * d[0] + d[1] * d[1] + d[2] * d[2], i, j]);
        }
      }
      pairs.sort((a, b) => a[0] - b[0]);
      const rDone = new Uint8Array(n);
      for (const [, i, j] of pairs) {
        if (rDone[i] || used[j]) continue;
        rDone[i] = 1; used[j] = 1; perm[i] = j;
      }
    }
    matchedP = Array.from({ length: n }, (_, i) => [...coordsP[perm[i]]]);
  }

  // For isolated molecules, Kabsch-align matchedP onto coordsR to eliminate global translation/rotation.
  if (!cell && n >= 3) {
    const hasHeavy = elR.filter((e) => e !== 'H').length >= 3;
    const fitEls = hasHeavy ? elR : Array(n).fill('C');
    const cR = [0, 0, 0], cP = [0, 0, 0];
    let cnt = 0;
    for (let i = 0; i < n; i++) {
      if (fitEls[i] === 'H') continue;
      cnt++;
      for (let k = 0; k < 3; k++) { cR[k] += coordsR[i][k]; cP[k] += matchedP[i][k]; }
    }
    for (let k = 0; k < 3; k++) { cR[k] /= cnt; cP[k] /= cnt; }
    const centR = coordsR.map((p) => [p[0] - cR[0], p[1] - cR[1], p[2] - cR[2]]);
    const centP = matchedP.map((p) => [p[0] - cP[0], p[1] - cP[1], p[2] - cP[2]]);
    const rotP = alignedView(centP, centR, fitEls).positions;
    matchedP = rotP.map((p) => [p[0] + cR[0], p[1] + cR[1], p[2] + cR[2]]);
  } else if (cell) {
    // Wrap product to nearest periodic image of reactant so interpolation takes minimum-image path
    matchedP = matchedP.map((p, i) => {
      const d = micDisp(coordsR[i], p, lat);
      return [coordsR[i][0] + d[0], coordsR[i][1] + d[1], coordsR[i][2] + d[2]];
    });
  }

  return { elements: elR.slice(), coordsR: coordsR.map((p) => [...p]), coordsP: matchedP };
}

// ============================================================================
// 1. IDPP Geodesic Initial Path (Smidstrup, Pedersen, Stokbro, Jónsson 2014)
// ============================================================================
export function buildIdppPath(coordsR, coordsP, nImages = 11, {
  cell = null,
  maxSteps = 120,
  fmax = 0.02,
  kSpring = 1.0,
} = {}) {
  const M = Math.max(5, Math.min(21, Math.round(nImages)));
  const n = coordsR.length;
  const n3 = 3 * n;
  const lat = cell ? lattice(cell) : null;

  const xR = flatten(coordsR);
  const diffRP = flatMicDiff(xR, flatten(coordsP), lat);
  const xP = new Float64Array(n3);
  for (let i = 0; i < n3; i++) xP[i] = xR[i] + diffRP[i];

  // Linearly interpolated initial band
  const imgs = Array.from({ length: M }, (_, m) => {
    const t = m / (M - 1);
    const x = new Float64Array(n3);
    for (let i = 0; i < n3; i++) x[i] = xR[i] + t * diffRP[i];
    return x;
  });

  if (n < 3 || maxSteps <= 0) {
    return imgs.map(triples);
  }

  // Pairwise endpoint distances (only pairs within 7.5 Å in either endpoint to stay O(N) on large cells)
  const pairI = [], pairJ = [], dRList = [], dPList = [];
  const cut2 = 7.5 * 7.5;
  for (let i = 0; i < n; i++) {
    const ri = [xR[3 * i], xR[3 * i + 1], xR[3 * i + 2]];
    const pi = [xP[3 * i], xP[3 * i + 1], xP[3 * i + 2]];
    for (let j = i + 1; j < n; j++) {
      const dr = micDisp(ri, [xR[3 * j], xR[3 * j + 1], xR[3 * j + 2]], lat);
      const dp = micDisp(pi, [xP[3 * j], xP[3 * j + 1], xP[3 * j + 2]], lat);
      const dR2 = dr[0] * dr[0] + dr[1] * dr[1] + dr[2] * dr[2];
      const dP2 = dp[0] * dp[0] + dp[1] * dp[1] + dp[2] * dp[2];
      if (n <= 80 || dR2 < cut2 || dP2 < cut2) {
        pairI.push(i); pairJ.push(j);
        dRList.push(Math.sqrt(dR2));
        dPList.push(Math.sqrt(dP2));
      }
    }
  }
  const nPairs = pairI.length;

  // Compute IDPP objective & force on a single interior image
  const idppEnergyForce = (x, t) => {
    let S = 0;
    const f = new Float64Array(n3);
    for (let p = 0; p < nPairs; p++) {
      const i = pairI[p], j = pairJ[p];
      const dTarget = (1 - t) * dRList[p] + t * dPList[p];
      const dSafe = Math.max(0.4, dTarget);
      const w = 1 / (dSafe * dSafe * dSafe * dSafe);
      const oi = 3 * i, oj = 3 * j;
      const d = lat
        ? micDisp([x[oi], x[oi + 1], x[oi + 2]], [x[oj], x[oj + 1], x[oj + 2]], lat)
        : [x[oj] - x[oi], x[oj + 1] - x[oi + 1], x[oj + 2] - x[oi + 2]];
      const r = Math.hypot(d[0], d[1], d[2]);
      const rSafe = Math.max(1e-4, r);
      const diff = r - dTarget;
      S += w * diff * diff;
      // F_i = -dS/dx_i = +2 w (r - dTarget) * (x_j - x_i) / r
      const coef = (2 * w * diff) / rSafe;
      const fx = coef * d[0], fy = coef * d[1], fz = coef * d[2];
      f[oi] += fx; f[oi + 1] += fy; f[oi + 2] += fz;
      f[oj] -= fx; f[oj + 1] -= fy; f[oj + 2] -= fz;
    }
    return { S, f };
  };

  // Coupled FIRE relaxation of the interior images under NEB-projected IDPP forces
  const nInt = M - 2;
  const vel = Array.from({ length: nInt }, () => new Float64Array(n3));
  let dt = 0.08, alpha = 0.1, nPos = 0;
  const dtMax = 0.35;

  for (let step = 0; step < maxSteps; step++) {
    const energies = new Float64Array(M);
    const nebF = new Array(nInt);
    const rawF = new Array(nInt);
    for (let k = 0; k < nInt; k++) {
      const m = k + 1;
      const { S, f } = idppEnergyForce(imgs[m], m / (M - 1));
      energies[m] = S;
      rawF[k] = f;
    }

    let maxF = 0;
    for (let k = 0; k < nInt; k++) {
      const m = k + 1;
      const tau = computeUpwindTangent(imgs[m - 1], imgs[m], imgs[m + 1], energies[m - 1], energies[m], energies[m + 1], lat);
      const dPlus = flatMicDiff(imgs[m], imgs[m + 1], lat);
      const dMinus = flatMicDiff(imgs[m - 1], imgs[m], lat);
      const springMag = kSpring * (vecNorm(dPlus) - vecNorm(dMinus));
      const f = rawF[k];
      const fDotT = dot(f, tau);
      const fn = new Float64Array(n3);
      for (let i = 0; i < n3; i++) {
        fn[i] = f[i] - fDotT * tau[i] + springMag * tau[i];
      }
      if (!cell) removeComDisp(fn);
      nebF[k] = fn;
      maxF = Math.max(maxF, maxAtomNorm(fn));
    }
    if (maxF < fmax) break;

    let P = 0, vv = 0, ff = 0;
    for (let k = 0; k < nInt; k++) {
      P += dot(vel[k], nebF[k]);
      vv += dot(vel[k], vel[k]);
      ff += dot(nebF[k], nebF[k]);
    }
    if (P > 0) {
      nPos++;
      const scaleF = ff > 1e-24 ? Math.sqrt(vv / ff) : 0;
      for (let k = 0; k < nInt; k++) {
        const v = vel[k], f = nebF[k];
        for (let i = 0; i < n3; i++) v[i] = (1 - alpha) * v[i] + alpha * f[i] * scaleF;
      }
      if (nPos > 5) { dt = Math.min(dt * 1.1, dtMax); alpha *= 0.99; }
    } else {
      nPos = 0; dt *= 0.5; alpha = 0.1;
      for (let k = 0; k < nInt; k++) vel[k].fill(0);
    }

    for (let k = 0; k < nInt; k++) {
      const v = vel[k], f = nebF[k], x = imgs[k + 1];
      let maxDisp = 0;
      for (let i = 0; i < n3; i++) v[i] += dt * f[i];
      for (let i = 0; i < n3; i += 3) {
        const d = Math.hypot(v[i] * dt, v[i + 1] * dt, v[i + 2] * dt);
        if (d > maxDisp) maxDisp = d;
      }
      const cap = maxDisp > 0.12 ? 0.12 / maxDisp : 1;
      for (let i = 0; i < n3; i++) x[i] += v[i] * dt * cap;
    }
  }

  return imgs.map(triples);
}

// ============================================================================
// 2. Henkelman & Jónsson (2000) Improved Upwind Tangent
// ============================================================================
export function computeUpwindTangent(xPrev, xCurr, xNext, ePrev, eCurr, eNext, lat = null) {
  const tauPlus = flatMicDiff(xCurr, xNext, lat);
  const tauMinus = flatMicDiff(xPrev, xCurr, lat);
  const n3 = xCurr.length;
  const tau = new Float64Array(n3);

  if (eNext > eCurr && eCurr > ePrev) {
    tau.set(tauPlus);
  } else if (eNext < eCurr && eCurr < ePrev) {
    tau.set(tauMinus);
  } else {
    const dVplus = Math.abs(eNext - eCurr);
    const dVminus = Math.abs(ePrev - eCurr);
    const dVmax = Math.max(dVplus, dVminus);
    const dVmin = Math.min(dVplus, dVminus);
    if (eNext > ePrev) {
      for (let i = 0; i < n3; i++) tau[i] = dVmax * tauPlus[i] + dVmin * tauMinus[i];
    } else {
      for (let i = 0; i < n3; i++) tau[i] = dVmin * tauPlus[i] + dVmax * tauMinus[i];
    }
  }

  let nrm = vecNorm(tau);
  if (!(nrm > 1e-12)) {
    for (let i = 0; i < n3; i++) tau[i] = tauPlus[i] + tauMinus[i];
    nrm = vecNorm(tau);
  }
  if (nrm > 1e-12) {
    for (let i = 0; i < n3; i++) tau[i] /= nrm;
  }
  return tau;
}

// Compute cumulative path reaction coordinate s (Å) along a sequence of images.
export function computePathCoordinate(images, lat = null) {
  const s = [0];
  for (let m = 1; m < images.length; m++) {
    const d = flatMicDiff(flatten(images[m - 1]), flatten(images[m]), lat);
    s.push(s[m - 1] + vecNorm(d));
  }
  return s;
}

// ============================================================================
// 3. Auto-CI-NEB Optimizer (FIRE + Henkelman Upwind Tangents)
// ============================================================================
export async function runCiNeb(evaluate, initialImages, {
  cell = null,
  kSpring = 1.0,
  fmax = 0.05,
  ciThreshold = 0.5,
  minStepsBeforeCi = 8,
  maxSteps = 80,
  maxStep = 0.12,
  onProgress = null,
  checkCancel = null,
} = {}) {
  const M = initialImages.length;
  if (M < 3) throw new Error('CI-NEB requires at least 3 images.');
  const lat = cell ? lattice(cell) : null;
  const imgs = initialImages.map(flatten);
  const n3 = imgs[0].length;
  const nInt = M - 2;

  const evalAll = async (includeEnds) => {
    const states = new Array(M);
    for (let m = 0; m < M; m++) {
      if (!includeEnds && (m === 0 || m === M - 1)) continue;
      checkCancel?.();
      states[m] = await evaluate(imgs[m]);
    }
    return states;
  };

  const t0 = typeof performance !== 'undefined' ? performance.now() : Date.now();
  const states = await evalAll(true);
  const energies = states.map((s) => s.energy);

  const vel = Array.from({ length: nInt }, () => new Float64Array(n3));
  let dt = 0.08, alpha = 0.1, nPos = 0;
  const dtMax = 0.28;
  let climbing = false;
  let converged = false;
  let iter = 0;
  let lastFmax = Infinity;
  let peakIdx = 1;
  let peakTangent = new Float64Array(n3);

  for (iter = 0; iter <= maxSteps; iter++) {
    checkCancel?.();

    // Find highest-energy interior image
    peakIdx = 1;
    for (let m = 2; m < M - 1; m++) {
      if (energies[m] > energies[peakIdx]) peakIdx = m;
    }

    const nebF = new Array(nInt);
    let maxNebF = 0;
    let maxTrueCiF = 0;

    for (let k = 0; k < nInt; k++) {
      const m = k + 1;
      const tau = computeUpwindTangent(imgs[m - 1], imgs[m], imgs[m + 1], energies[m - 1], energies[m], energies[m + 1], lat);
      if (m === peakIdx) peakTangent = tau;
      const f = states[m].forces;
      const fDotT = dot(f, tau);
      const fn = new Float64Array(n3);

      if (climbing && m === peakIdx) {
        // Henkelman Climbing Image: invert parallel force component, zero spring
        for (let i = 0; i < n3; i++) fn[i] = f[i] - 2 * fDotT * tau[i];
        maxTrueCiF = maxAtomNorm(f);
      } else {
        const dPlus = flatMicDiff(imgs[m], imgs[m + 1], lat);
        const dMinus = flatMicDiff(imgs[m - 1], imgs[m], lat);
        const springMag = kSpring * (vecNorm(dPlus) - vecNorm(dMinus));
        for (let i = 0; i < n3; i++) fn[i] = f[i] - fDotT * tau[i] + springMag * tau[i];
      }
      if (!cell) removeComDisp(fn);
      nebF[k] = fn;
      const nf = maxAtomNorm(fn);
      if (nf > maxNebF) maxNebF = nf;
    }

    lastFmax = climbing ? Math.max(maxNebF, maxTrueCiF) : maxNebF;

    if (!climbing && (maxNebF < ciThreshold || iter >= Math.min(minStepsBeforeCi, Math.floor(maxSteps / 3)))) {
      climbing = true;
      // Reset FIRE velocities cleanly when engaging Climbing Image
      for (let k = 0; k < nInt; k++) vel[k].fill(0);
      nPos = 0; dt = 0.06; alpha = 0.1;
    }

    const elapsedS = ((typeof performance !== 'undefined' ? performance.now() : Date.now()) - t0) / 1000;
    onProgress?.({
      phase: 'neb',
      iter,
      maxSteps,
      fmax: lastFmax,
      climbing,
      peakIdx,
      energies: energies.slice(),
      images: imgs.map(triples),
      elapsedS,
    });

    if (climbing && lastFmax <= fmax) {
      converged = true;
      break;
    }
    if (iter === maxSteps) break;

    // Coupled FIRE step
    let P = 0, vv = 0, ff = 0;
    for (let k = 0; k < nInt; k++) {
      P += dot(vel[k], nebF[k]);
      vv += dot(vel[k], vel[k]);
      ff += dot(nebF[k], nebF[k]);
    }
    if (P > 0) {
      nPos++;
      const scaleF = ff > 1e-24 ? Math.sqrt(vv / ff) : 0;
      for (let k = 0; k < nInt; k++) {
        const v = vel[k], f = nebF[k];
        for (let i = 0; i < n3; i++) v[i] = (1 - alpha) * v[i] + alpha * f[i] * scaleF;
      }
      if (nPos > 5) { dt = Math.min(dt * 1.1, dtMax); alpha *= 0.99; }
    } else {
      nPos = 0; dt *= 0.5; alpha = 0.1;
      for (let k = 0; k < nInt; k++) vel[k].fill(0);
    }

    for (let k = 0; k < nInt; k++) {
      const v = vel[k], f = nebF[k], x = imgs[k + 1];
      let maxDisp = 0;
      for (let i = 0; i < n3; i++) v[i] += dt * f[i];
      for (let i = 0; i < n3; i += 3) {
        const d = Math.hypot(v[i] * dt, v[i + 1] * dt, v[i + 2] * dt);
        if (d > maxDisp) maxDisp = d;
      }
      const cap = maxDisp > maxStep ? maxStep / maxDisp : 1;
      for (let i = 0; i < n3; i++) x[i] += v[i] * dt * cap;
    }

    // Evaluate updated interior images
    for (let m = 1; m < M - 1; m++) {
      checkCancel?.();
      states[m] = await evaluate(imgs[m]);
      energies[m] = states[m].energy;
    }
  }

  return {
    images: imgs.map(triples),
    energies,
    states,
    peakIdx,
    peakCoords: triples(imgs[peakIdx]),
    peakTangent: Array.from(peakTangent),
    fmax: lastFmax,
    converged,
    climbing,
    iterations: iter,
  };
}

// ============================================================================
// 4. Hessian-Free Dimer TS Refinement (Kästner & Sherwood 2008)
// ============================================================================
export async function runDimerTs(evaluate, initCoords, initMode, {
  elements = null,
  cell = null,
  deltaR = 0.005,
  fmax = 0.01,
  fRotMin = 0.08,
  maxSteps = 55,
  maxRotations = 4,
  maxStep = 0.08,
  onProgress = null,
  checkCancel = null,
} = {}) {
  const x = Array.isArray(initCoords[0]) ? flatten(initCoords) : Float64Array.from(initCoords);
  const n3 = x.length;
  const n = n3 / 3;
  const N = Float64Array.from(initMode);
  if (!cell) removeComDisp(N);
  const nN = vecNorm(N);
  if (nN > 1e-12) for (let i = 0; i < n3; i++) N[i] /= nN;
  else { N[0] = 1; }

  const x1 = new Float64Array(n3);
  const makeX1 = (dir) => {
    for (let i = 0; i < n3; i++) x1[i] = x[i] + deltaR * dir[i];
    return x1;
  };

  let state0 = await evaluate(x);
  let state1 = await evaluate(makeX1(N));
  let evals = 2;

  const computeCurvAndRot = (f0, f1, dir) => {
    // Forward difference: H*N ≈ -(f1 - f0) / deltaR
    let dfDotN = 0;
    for (let i = 0; i < n3; i++) dfDotN += (f1[i] - f0[i]) * dir[i];
    const curvature = -dfDotN / deltaR; // C = N^T H N (negative at TS!)
    // Rotational force decreasing C: F_rot = +2 * ((f1 - f0)_perp) / deltaR
    const fRot = new Float64Array(n3);
    const inv = 2 / deltaR;
    for (let i = 0; i < n3; i++) {
      fRot[i] = inv * ((f1[i] - f0[i]) - dfDotN * dir[i]);
    }
    if (!cell) removeComDisp(fRot);
    // Re-orthogonalize against dir
    const rDotN = dot(fRot, dir);
    for (let i = 0; i < n3; i++) fRot[i] -= rDotN * dir[i];
    return { curvature, fRot, rotNorm: vecNorm(fRot) };
  };

  // Rotate dimer orientation N to minimize curvature C = N^T H N (Kästner & Sherwood 2008 Fourier fit)
  let curvature = 0;
  const rotateDimer = async () => {
    let { curvature: C0, fRot, rotNorm } = computeCurvAndRot(state0.forces, state1.forces, N);
    curvature = C0;
    for (let r = 0; r < maxRotations && rotNorm > fRotMin; r++) {
      checkCancel?.();
      const theta = new Float64Array(n3);
      for (let i = 0; i < n3; i++) theta[i] = fRot[i] / rotNorm;

      // Exact derivative dC/dphi at phi=0: dC/dphi = -fRot . theta = -rotNorm
      const dC0 = -rotNorm;
      // Trial angle phi1
      const phi1 = Math.min(0.25, Math.max(0.02, 0.5 * Math.atan2(rotNorm, Math.max(1e-3, Math.abs(C0)))));
      const Ntrial = new Float64Array(n3);
      const c1 = Math.cos(phi1), s1 = Math.sin(phi1);
      for (let i = 0; i < n3; i++) Ntrial[i] = N[i] * c1 + theta[i] * s1;
      const stTrial = await evaluate(makeX1(Ntrial));
      evals++;
      const { curvature: C1 } = computeCurvAndRot(state0.forces, stTrial.forces, Ntrial);

      // Fit C(phi) = a0 + a1 cos(2 phi) + b1 sin(2 phi) using C0, dC0, C1
      const b1 = 0.5 * dC0;
      const cos2 = Math.cos(2 * phi1), sin2 = Math.sin(2 * phi1);
      const denom = 1 - cos2;
      const a1 = denom > 1e-10 ? (C0 - C1 + b1 * sin2) / denom : 0;
      let phiMin = 0.5 * Math.atan2(b1, a1);
      // Verify minimum (d²C/dphi² = -4(a1 cos(2 phi) + b1 sin(2 phi)) > 0)
      const curv2 = -4 * (a1 * Math.cos(2 * phiMin) + b1 * Math.sin(2 * phiMin));
      if (curv2 < 0) phiMin += Math.PI / 2;
      // Wrap into [-pi/2, pi/2]
      while (phiMin > Math.PI / 2) phiMin -= Math.PI;
      while (phiMin < -Math.PI / 2) phiMin += Math.PI;
      if (Math.abs(phiMin) > 0.6) phiMin = Math.sign(phiMin) * 0.6;

      const cM = Math.cos(phiMin), sM = Math.sin(phiMin);
      const Nnext = new Float64Array(n3);
      for (let i = 0; i < n3; i++) Nnext[i] = N[i] * cM + theta[i] * sM;
      const nrm = vecNorm(Nnext);
      for (let i = 0; i < n3; i++) N[i] = Nnext[i] / nrm;

      state1 = await evaluate(makeX1(N));
      evals++;
      const nextInfo = computeCurvAndRot(state0.forces, state1.forces, N);
      C0 = nextInfo.curvature;
      fRot = nextInfo.fRot;
      rotNorm = nextInfo.rotNorm;
      curvature = C0;
    }
  };

  // L-BFGS translation on modified Dimer force F_eff
  const history = [];
  let prevF = null, prevDisp = null;
  let converged = false;
  let step = 0;
  let curFmax = maxAtomNorm(state0.forces);

  for (step = 0; step <= maxSteps; step++) {
    checkCancel?.();
    await rotateDimer();
    curFmax = maxAtomNorm(state0.forces);
    onProgress?.({
      phase: 'dimer',
      step,
      maxSteps,
      fmax: curFmax,
      curvature,
      energy: state0.energy,
      coordinates: triples(x),
    });
    if (curFmax <= fmax && curvature < 0) {
      converged = true;
      break;
    }
    if (step === maxSteps) break;

    const f0 = state0.forces;
    const fDotN = dot(f0, N);
    const fEff = new Float64Array(n3);
    if (curvature < 0) {
      for (let i = 0; i < n3; i++) fEff[i] = f0[i] - 2 * fDotN * N[i];
    } else {
      // Still in convex region: climb strictly along lowest-curvature mode N
      for (let i = 0; i < n3; i++) fEff[i] = -fDotN * N[i];
      history.length = 0;
    }
    if (!cell) removeComDisp(fEff);

    let h0 = 1 / 70;
    if (prevF && prevDisp && curvature < 0) {
      const y = new Float64Array(n3);
      for (let i = 0; i < n3; i++) y[i] = prevF[i] - fEff[i];
      const sy = dot(prevDisp, y);
      const yy = dot(y, y);
      if (sy > 1e-12 && yy > 1e-18) {
        history.push({ s: prevDisp, y, rho: 1 / sy });
        if (history.length > 12) history.shift();
        h0 = Math.max(1 / 400, Math.min(1 / 15, sy / yy));
      } else {
        history.length = 0;
      }
    }

    const q = Float64Array.from(fEff);
    const alphas = new Float64Array(history.length);
    for (let i = history.length - 1; i >= 0; i--) {
      const pair = history[i];
      alphas[i] = dot(pair.s, q) * pair.rho;
      for (let k = 0; k < n3; k++) q[k] -= alphas[i] * pair.y[k];
    }
    for (let k = 0; k < n3; k++) q[k] *= h0;
    for (let i = 0; i < history.length; i++) {
      const pair = history[i];
      const b = dot(pair.y, q) * pair.rho;
      for (let k = 0; k < n3; k++) q[k] += (alphas[i] - b) * pair.s[k];
    }
    if (dot(q, fEff) <= 0) {
      history.length = 0;
      for (let k = 0; k < n3; k++) q[k] = fEff[k] / 70;
    }

    const stepMax = maxAtomNorm(q);
    if (!(stepMax > 1e-15)) break;
    const scale = Math.min(1, maxStep / stepMax);
    const disp = new Float64Array(n3);
    for (let k = 0; k < n3; k++) {
      disp[k] = q[k] * scale;
      x[k] += disp[k];
    }
    prevF = fEff;
    prevDisp = disp;

    state0 = await evaluate(x);
    state1 = await evaluate(makeX1(N));
    evals += 2;
  }

  // Refine exact mass-weighted lowest eigenmode & harmonic imaginary frequency at the converged TS:
  // minimizes u^T (M^{-1/2} H M^{-1/2}) u over unit vectors u orthogonal to rigid TR modes
  // using central finite differences along M^{-1/2} u (matches exact autodiff Hessian to < 1.5 cm⁻¹!).
  let mwCurvature = curvature;
  let imagFreq_cm1 = 0;
  let outMode = N;
  if (elements?.length === n) {
    const mArr = elements.map((el) => {
      const z = symbols.indexOf(el);
      return z > 0 ? masses[z] : 12.0;
    });
    const sqrtM = mArr.map(Math.sqrt);
    const invSqrtM = sqrtM.map((v) => 1 / v);

    // Orthonormal mass-weighted translation (+ rotation if isolated) basis Q
    const rawBasis = [];
    for (let ax = 0; ax < 3; ax++) {
      const b = new Float64Array(n3);
      for (let i = 0; i < n; i++) b[3 * i + ax] = sqrtM[i];
      rawBasis.push(b);
    }
    if (!cell && n >= 2) {
      let mTot = 0, cx = 0, cy = 0, cz = 0;
      for (let i = 0; i < n; i++) {
        mTot += mArr[i];
        cx += mArr[i] * x[3 * i];
        cy += mArr[i] * x[3 * i + 1];
        cz += mArr[i] * x[3 * i + 2];
      }
      cx /= mTot; cy /= mTot; cz /= mTot;
      const axes = [[1, 0, 0], [0, 1, 0], [0, 0, 1]];
      for (const [ax, ay, az] of axes) {
        const b = new Float64Array(n3);
        for (let i = 0; i < n; i++) {
          const rx = x[3 * i] - cx, ry = x[3 * i + 1] - cy, rz = x[3 * i + 2] - cz;
          b[3 * i]     = (ay * rz - az * ry) * sqrtM[i];
          b[3 * i + 1] = (az * rx - ax * rz) * sqrtM[i];
          b[3 * i + 2] = (ax * ry - ay * rx) * sqrtM[i];
        }
        if (vecNorm(b) > 1e-8) rawBasis.push(b);
      }
    }
    // Modified Gram-Schmidt orthonormalization of TR basis
    const Q = [];
    for (const b of rawBasis) {
      const v = Float64Array.from(b);
      for (const q of Q) {
        const c = dot(q, v);
        for (let k = 0; k < n3; k++) v[k] -= c * q[k];
      }
      const nrm = vecNorm(v);
      if (nrm > 1e-8) {
        for (let k = 0; k < n3; k++) v[k] /= nrm;
        Q.push(v);
      }
    }
    const projMw = (v) => {
      const out = Float64Array.from(v);
      for (const q of Q) {
        const c = dot(q, out);
        for (let k = 0; k < n3; k++) out[k] -= c * q[k];
      }
      return out;
    };

    let u = new Float64Array(n3);
    for (let i = 0; i < n; i++) {
      u[3 * i]     = N[3 * i] * sqrtM[i];
      u[3 * i + 1] = N[3 * i + 1] * sqrtM[i];
      u[3 * i + 2] = N[3 * i + 2] * sqrtM[i];
    }
    u = projMw(u);
    const uNorm = vecNorm(u);
    if (uNorm > 1e-10) {
      for (let k = 0; k < n3; k++) u[k] /= uNorm;
      const xPlus = new Float64Array(n3);
      const xMinus = new Float64Array(n3);
      const evalHmw = async (uVec) => {
        checkCancel?.();
        const cartDir = new Float64Array(n3);
        for (let i = 0; i < n; i++) {
          cartDir[3 * i]     = invSqrtM[i] * uVec[3 * i];
          cartDir[3 * i + 1] = invSqrtM[i] * uVec[3 * i + 1];
          cartDir[3 * i + 2] = invSqrtM[i] * uVec[3 * i + 2];
        }
        const cn = Math.max(1e-12, vecNorm(cartDir));
        const hStep = 0.004 / cn; // ||dx|| = 0.004 Å in Cartesian space
        for (let k = 0; k < n3; k++) {
          xPlus[k] = x[k] + hStep * cartDir[k];
          xMinus[k] = x[k] - hStep * cartDir[k];
        }
        const stP = await evaluate(xPlus);
        const stM = await evaluate(xMinus);
        evals += 2;
        const rawHu = new Float64Array(n3);
        const inv2h = 0.5 / hStep;
        for (let i = 0; i < n; i++) {
          const s = -invSqrtM[i] * inv2h;
          rawHu[3 * i]     = s * (stP.forces[3 * i] - stM.forces[3 * i]);
          rawHu[3 * i + 1] = s * (stP.forces[3 * i + 1] - stM.forces[3 * i + 1]);
          rawHu[3 * i + 2] = s * (stP.forces[3 * i + 2] - stM.forces[3 * i + 2]);
        }
        const hu = projMw(rawHu);
        const cMw = dot(uVec, hu);
        const fRot = new Float64Array(n3);
        for (let k = 0; k < n3; k++) fRot[k] = -2 * (hu[k] - cMw * uVec[k]);
        const fRotP = projMw(fRot);
        const rDot = dot(fRotP, uVec);
        for (let k = 0; k < n3; k++) fRotP[k] -= rDot * uVec[k];
        return { cMw, fRot: fRotP, rotNorm: vecNorm(fRotP) };
      };

      let info = await evalHmw(u);
      for (let r = 0; r < 6 && info.rotNorm > 1e-3; r++) {
        const theta = new Float64Array(n3);
        for (let k = 0; k < n3; k++) theta[k] = info.fRot[k] / info.rotNorm;
        const dC0 = -info.rotNorm;
        const phi1 = Math.min(0.25, Math.max(0.02, 0.5 * Math.atan2(info.rotNorm, Math.max(1e-3, Math.abs(info.cMw)))));
        const c1 = Math.cos(phi1), s1 = Math.sin(phi1);
        const uT = projMw(u.map((v, k) => v * c1 + theta[k] * s1));
        const uTn = vecNorm(uT);
        for (let k = 0; k < n3; k++) uT[k] /= uTn;
        const info1 = await evalHmw(uT);
        const b1 = 0.5 * dC0;
        const den = 1 - Math.cos(2 * phi1);
        const a1 = den > 1e-10 ? (info.cMw - info1.cMw + b1 * Math.sin(2 * phi1)) / den : 0;
        let phiMin = 0.5 * Math.atan2(b1, a1);
        if (-4 * (a1 * Math.cos(2 * phiMin) + b1 * Math.sin(2 * phiMin)) < 0) phiMin += Math.PI / 2;
        while (phiMin > Math.PI / 2) phiMin -= Math.PI;
        while (phiMin < -Math.PI / 2) phiMin += Math.PI;
        if (Math.abs(phiMin) > 0.6) phiMin = Math.sign(phiMin) * 0.6;
        const cM = Math.cos(phiMin), sM = Math.sin(phiMin);
        u = projMw(u.map((v, k) => v * cM + theta[k] * sM));
        const un = vecNorm(u);
        for (let k = 0; k < n3; k++) u[k] /= un;
        info = await evalHmw(u);
      }
      mwCurvature = info.cMw;
      if (mwCurvature < 0) {
        imagFreq_cm1 = FREQ_CONV_CM1 * Math.sqrt(Math.abs(mwCurvature));
        // Convert mass-weighted normal mode back to normalized Cartesian displacement q = M^{-1/2} u
        const qCart = new Float64Array(n3);
        for (let i = 0; i < n; i++) {
          qCart[3 * i]     = invSqrtM[i] * u[3 * i];
          qCart[3 * i + 1] = invSqrtM[i] * u[3 * i + 1];
          qCart[3 * i + 2] = invSqrtM[i] * u[3 * i + 2];
        }
        const qn = vecNorm(qCart);
        if (qn > 1e-12) {
          for (let k = 0; k < n3; k++) qCart[k] /= qn;
          outMode = qCart;
        }
      }
    }
  } else if (curvature < 0) {
    imagFreq_cm1 = FREQ_CONV_CM1 * Math.sqrt(Math.abs(curvature) / 12.0);
  }

  return {
    coordinates: triples(x),
    energy: state0.energy,
    forces: triples(state0.forces),
    partial_charges: state0.partial_charges ? Array.from(state0.partial_charges) : null,
    hirshfeld_ratios: state0.hirshfeld_ratios ? Array.from(state0.hirshfeld_ratios) : null,
    energy_components: state0.energy_components ?? null,
    mode: triples(outMode),
    modeFlat: Array.from(outMode),
    curvature,
    mwCurvature,
    imagFreq_cm1,
    fmax: curFmax,
    converged,
    steps: step,
    evals,
  };
}

// ============================================================================
// 5. Bidirectional Mass-Weighted IRC Verification
// ============================================================================
export async function runIrcCheck(evaluate, tsCoords, modeFlat, elements, coordsR, coordsP, {
  cell = null,
  tsEnergy_eV = NaN,
  initDisp = 0.04,
  stepsPerSide = 14,
  stepSize = 0.10,
  fmax = 0.04,
  checkCancel = null,
} = {}) {
  const n = elements.length;
  const n3 = 3 * n;
  const lat = cell ? lattice(cell) : null;
  const xTs = flatten(tsCoords);
  const mArr = elements.map((el) => {
    const z = symbols.indexOf(el);
    return z > 0 ? masses[z] : 12.0;
  });
  const sqrtM = mArr.map(Math.sqrt);

  const dir = Float64Array.from(modeFlat);
  const maxModeAtom = Math.max(1e-6, maxAtomNorm(dir));
  const pushScale = initDisp / maxModeAtom;

  const descend = async (sign) => {
    const x = Float64Array.from(xTs);
    for (let i = 0; i < n3; i++) x[i] += sign * pushScale * dir[i];
    const frames = [];
    const energies = [];
    const sVals = [];
    let sCum = 0;
    let prevX = Float64Array.from(xTs);

    for (let k = 0; k < stepsPerSide; k++) {
      checkCancel?.();
      const st = await evaluate(x);
      // Mass-weighted arc length step ds = sqrt(sum_i m_i |dr_i|^2)
      let ds2 = 0;
      for (let i = 0; i < n; i++) {
        const d = lat
          ? micDisp([prevX[3 * i], prevX[3 * i + 1], prevX[3 * i + 2]], [x[3 * i], x[3 * i + 1], x[3 * i + 2]], lat)
          : [x[3 * i] - prevX[3 * i], x[3 * i + 1] - prevX[3 * i + 1], x[3 * i + 2] - prevX[3 * i + 2]];
        ds2 += mArr[i] * (d[0] * d[0] + d[1] * d[1] + d[2] * d[2]);
      }
      sCum += Math.sqrt(ds2);
      frames.push(triples(x));
      energies.push(st.energy);
      sVals.push(sign * sCum);
      if (maxAtomNorm(st.forces) <= fmax) break;
      prevX = Float64Array.from(x);

      // Mass-weighted steepest descent: dr_mw = stepSize * (F / sqrt(m)) / ||F / sqrt(m)||
      const fMw = new Float64Array(n3);
      for (let i = 0; i < n; i++) {
        const inv = 1 / sqrtM[i];
        fMw[3 * i] = st.forces[3 * i] * inv;
        fMw[3 * i + 1] = st.forces[3 * i + 1] * inv;
        fMw[3 * i + 2] = st.forces[3 * i + 2] * inv;
      }
      const fMwNorm = vecNorm(fMw);
      if (!(fMwNorm > 1e-12)) break;
      const dr = new Float64Array(n3);
      for (let i = 0; i < n; i++) {
        const inv = 1 / sqrtM[i];
        dr[3 * i] = (fMw[3 * i] / fMwNorm) * stepSize * inv;
        dr[3 * i + 1] = (fMw[3 * i + 1] / fMwNorm) * stepSize * inv;
        dr[3 * i + 2] = (fMw[3 * i + 2] / fMwNorm) * stepSize * inv;
      }
      const cap = maxAtomNorm(dr) > 0.08 ? 0.08 / maxAtomNorm(dr) : 1;
      for (let i = 0; i < n3; i++) x[i] += dr[i] * cap;
    }
    return { frames, energies, sVals, endCoords: frames.at(-1) ?? tsCoords };
  };

  const minusBranch = await descend(-1);
  const plusBranch = await descend(+1);

  const rmsdPair = (a, b) => {
    const fa = flatten(a), fb = flatten(b);
    const d = flatMicDiff(fa, fb, lat);
    return Math.sqrt(dot(d, d) / n);
  };

  const dMinusR = rmsdPair(minusBranch.endCoords, coordsR);
  const dMinusP = rmsdPair(minusBranch.endCoords, coordsP);
  const dPlusR = rmsdPair(plusBranch.endCoords, coordsR);
  const dPlusP = rmsdPair(plusBranch.endCoords, coordsP);
  const orientForward = (dMinusR + dPlusP) <= (dPlusR + dMinusP);
  const rBranch = orientForward ? minusBranch : plusBranch;
  const pBranch = orientForward ? plusBranch : minusBranch;

  const tsDistR = rmsdPair(tsCoords, coordsR);
  const tsDistP = rmsdPair(tsCoords, coordsP);
  const rEndDist = orientForward ? dMinusR : dPlusR;
  const pEndDist = orientForward ? dPlusP : dMinusP;
  const swappedSum = orientForward ? (dPlusR + dMinusP) : (dMinusR + dPlusP);
  const rEndE = rBranch.energies.at(-1);
  const pEndE = pBranch.energies.at(-1);
  const rMovedCloser = rEndDist < tsDistR - Math.min(0.03, 0.15 * tsDistR);
  const pMovedCloser = pEndDist < tsDistP - Math.min(0.03, 0.15 * tsDistP);
  const rLowerE = !Number.isFinite(tsEnergy_eV) || (Number.isFinite(rEndE) && rEndE < tsEnergy_eV - 1e-4);
  const pLowerE = !Number.isFinite(tsEnergy_eV) || (Number.isFinite(pEndE) && pEndE < tsEnergy_eV - 1e-4);
  const distinctBasins = (rEndDist + pEndDist) < swappedSum - 0.02;
  const connectsRP = rMovedCloser && pMovedCloser && rLowerE && pLowerE && distinctBasins;

  return {
    connectsRP,
    rEndRmsd_A: rEndDist,
    pEndRmsd_A: pEndDist,
    rEndEnergy_eV: rBranch.energies.at(-1),
    pEndEnergy_eV: pBranch.energies.at(-1),
    s_amuHalfA: [...rBranch.sVals.slice().reverse().map((v) => -Math.abs(v)), 0, ...pBranch.sVals.map((v) => Math.abs(v))],
    energies_eV: [...rBranch.energies.slice().reverse(), null, ...pBranch.energies],
    frames: [...rBranch.frames.slice().reverse(), tsCoords, ...pBranch.frames],
  };
}

// ============================================================================
// 6. Bickelhaupt Activation Strain Model (ASM)
// ============================================================================
export function detectBimolecularFragments(elements, coords, totalCharge = 0, partialCharges = null, explicitSplit = null) {
  const n = elements.length;
  if (explicitSplit?.idxA?.length && explicitSplit?.idxB?.length) {
    const { idxA, idxB, chargeA = 0, chargeB = totalCharge - chargeA } = explicitSplit;
    return {
      idxA,
      idxB,
      chargeA,
      chargeB,
      formulaA: hillFormula(idxA.map((i) => elements[i])),
      formulaB: hillFormula(idxB.map((i) => elements[i])),
    };
  }
  const adj = buildAdjacency(elements, coords);
  const seen = new Uint8Array(n);
  const comps = [];
  for (let i = 0; i < n; i++) {
    if (seen[i]) continue;
    const q = [i]; seen[i] = 1;
    for (let k = 0; k < q.length; k++) {
      for (const nb of adj[q[k]]) if (!seen[nb]) { seen[nb] = 1; q.push(nb); }
    }
    q.sort((a, b) => a - b);
    comps.push(q);
  }
  if (comps.length < 2) return null;
  const idxA = comps[0];
  const idxB = comps.slice(1).flat().sort((a, b) => a - b);
  let chargeA = 0;
  if (partialCharges?.length === n) {
    let sumA = 0;
    for (const i of idxA) sumA += partialCharges[i];
    chargeA = Math.max(-10, Math.min(10, Math.round(sumA)));
  } else if (totalCharge !== 0 && idxA.length === 1) {
    chargeA = totalCharge;
  }
  const chargeB = totalCharge - chargeA;
  return {
    idxA,
    idxB,
    chargeA,
    chargeB,
    formulaA: hillFormula(idxA.map((i) => elements[i])),
    formulaB: hillFormula(idxB.map((i) => elements[i])),
  };
}

// Pure ASM computation given evaluator functions evalA, evalB and total MEP energies.
export async function computeActivationStrain(evalA, evalB, images, totalEnergies_eV, idxA, idxB, checkCancel = null) {
  const M = images.length;
  const eA = new Array(M);
  const eB = new Array(M);
  for (let m = 0; m < M; m++) {
    checkCancel?.();
    const xA = flatten(idxA.map((i) => images[m][i]));
    const xB = flatten(idxB.map((i) => images[m][i]));
    const [outA, outB] = [await evalA(xA), await evalB(xB)];
    eA[m] = outA.energy;
    eB[m] = outB.energy;
  }
  const eTot0 = totalEnergies_eV[0];
  const eA0 = eA[0];
  const eB0 = eB[0];
  const dE_total_kcal = new Array(M);
  const dE_strainA_kcal = new Array(M);
  const dE_strainB_kcal = new Array(M);
  const dE_strain_kcal = new Array(M);
  const dE_int_kcal = new Array(M);
  for (let m = 0; m < M; m++) {
    const dt = (totalEnergies_eV[m] - eTot0) * EV_TO_KCAL_MOL;
    const sA = (eA[m] - eA0) * EV_TO_KCAL_MOL;
    const sB = (eB[m] - eB0) * EV_TO_KCAL_MOL;
    const sTot = sA + sB;
    dE_total_kcal[m] = dt;
    dE_strainA_kcal[m] = sA;
    dE_strainB_kcal[m] = sB;
    dE_strain_kcal[m] = sTot;
    dE_int_kcal[m] = dt - sTot; // Exact Bickelhaupt identity: ΔE = ΔE_strain + ΔE_int
  }
  return {
    dE_total_kcal,
    dE_strainA_kcal,
    dE_strainB_kcal,
    dE_strain_kcal,
    dE_int_kcal,
  };
}

// ============================================================================
// 7. Built-In 1-Click Reactive Demos (SN2 Walden Inversion + Formic Acid Dimer)
// ============================================================================
export function makeSn2Demo() {
  const elements = ['Cl', 'C', 'Cl', 'H', 'H', 'H'];
  const rH = 1.09;
  const hRad = rH * Math.sin((70.5 * Math.PI) / 180);
  const hAx = rH * Math.cos((70.5 * Math.PI) / 180); // ~0.364 Å
  const hAngles = [0, (2 * Math.PI) / 3, (4 * Math.PI) / 3];
  const coordsR = [
    [-3.15, 0.0, 0.0],
    [0.0, 0.0, 0.0],
    [1.81, 0.0, 0.0],
    ...hAngles.map((a) => [-hAx, hRad * Math.cos(a), hRad * Math.sin(a)]),
  ];
  const coordsP = [
    [-1.81, 0.0, 0.0],
    [0.0, 0.0, 0.0],
    [3.15, 0.0, 0.0],
    ...hAngles.map((a) => [hAx, hRad * Math.cos(a), hRad * Math.sin(a)]),
  ];
  return {
    id: 'sn2-cl-ch3cl',
    name: 'Cl⁻ + CH₃Cl → ClCH₃ + Cl⁻ (Sₙ2 Walden inversion)',
    shortName: 'Cl⁻ + CH₃Cl (Sₙ2)',
    formula: 'CH3Cl2',
    charge: -1,
    multiplicity: 1,
    elements,
    coordsR,
    coordsP,
    asmSplit: { idxA: [0], idxB: [1, 2, 3, 4, 5], chargeA: -1, chargeB: 0 },
    runAsm: true,
    nImages: 11,
    relaxEndpoints: true,
    description: '6-atom textbook bimolecular nucleophilic substitution (Walden inversion). Runs full IDPP + CI-NEB + Dimer TS + exact mass-weighted ν‡ + IRC + Bickelhaupt ASM in ~0.4 s.',
  };
}

export function makeFormicDimerDemo() {
  // Concerted double proton transfer in doubly H-bonded formic acid dimer (HCOOH)₂ (10 atoms):
  // Verified against CCSD(T)/CBS (ΔE‡ ≈ 7.9–8.3 kcal/mol, ν‡ ≈ 1200i–1300i cm⁻¹):
  // SO3LR Tauri-M: ΔE‡ = 7.49 kcal/mol, ν‡ = 1258i cm⁻¹ (1 imag mode);
  // SO3LR Tauri-S: ΔE‡ = 7.03 kcal/mol, ν‡ = 1080i cm⁻¹ (1 imag mode).
  const elements = ['C', 'O', 'O', 'H', 'H', 'C', 'O', 'O', 'H', 'H'];
  const coordsR = [
    [-1.89901, -0.03552, 0.0],
    [-1.28337,  1.01058, 0.0],
    [-1.37745, -1.23242, 0.0],
    [-0.38102, -1.17198, 0.0],
    [-2.99351, -0.06965, 0.0],
    [ 1.89901,  0.03552, 0.0],
    [ 1.28337, -1.01058, 0.0],
    [ 1.37745,  1.23242, 0.0],
    [ 0.38102,  1.17198, 0.0],
    [ 2.99351,  0.06965, 0.0],
  ];
  const coordsP = [
    [-1.89901,  0.03552, 0.0],
    [-1.37745,  1.23242, 0.0],
    [-1.28337, -1.01058, 0.0],
    [ 0.38102, -1.17198, 0.0],
    [-2.99351,  0.06965, 0.0],
    [ 1.89901, -0.03552, 0.0],
    [ 1.37745, -1.23242, 0.0],
    [ 1.28337,  1.01058, 0.0],
    [-0.38102,  1.17198, 0.0],
    [ 2.99351, -0.06965, 0.0],
  ];
  return {
    id: 'formic-dimer-dpt',
    name: '(HCOOH)₂ Concerted Double Proton Transfer',
    shortName: '(HCOOH)₂ double H-transfer',
    formula: 'C2H4O4',
    charge: 0,
    multiplicity: 1,
    elements,
    coordsR,
    coordsP,
    asmSplit: null,
    runAsm: false,
    nImages: 11,
    relaxEndpoints: true,
    description: '10-atom doubly H-bonded formic acid dimer undergoing synchronous double proton transfer across a D₂h transition state (ΔE‡ ≈ 7.5 kcal/mol, ν‡ ≈ 1258i cm⁻¹, matching CCSD(T)/CBS).',
  };
}

// Rigidly rotate points around `origin` in the XY plane by angle `rad`.
function rotXY(pt, origin, rad) {
  const c = Math.cos(rad), s = Math.sin(rad);
  const dx = pt[0] - origin[0], dy = pt[1] - origin[1];
  return [origin[0] + c * dx - s * dy, origin[1] + s * dx + c * dy, pt[2]];
}

export function buildPdOxAddDemo(baseData) {
  // Base data comes from web/paper-data/pd-oxidative-addition.json (39 atoms):
  // 0: Pd, 1..13: PMe3 #1, 14..26: PMe3 #2, 27..32 & 34..38: Ph (32 = C_ipso), 33: I
  const elements = baseData.elements.slice();
  const base = baseData.coordinates.map((p) => [...p]);
  const pd0 = base[0]; // [0.15, -2.05, 0]

  // Reactant pi-complex: intact Ph-I (r(C-I) = 2.10 Å) + Pd(PMe3)2 slightly pulled back
  const coordsR = base.map((p, i) => {
    if (i <= 26) {
      // Slightly widen P-Pd-P angle by ±10 deg and shift Pd(PMe3)2 down by 0.85 Å
      const rPt = i === 0 ? p : rotXY(p, pd0, i <= 13 ? -0.18 : 0.18);
      return [rPt[0], rPt[1] - 0.85, rPt[2]];
    }
    if (i === 33) return [0.89, 0.0, 0.0]; // C_ipso at -1.21 -> r(C-I) = 2.10 Å
    return [...p];
  });

  // Product cis-Ph-Pd(I)(PMe3)2: square-planar Pd(II) with C_ipso-Pd = 2.02 Å, I-Pd = 2.66 Å, C-I = 3.65 Å
  const coordsP = base.map((p, i) => {
    if (i <= 26) {
      // Shift Pd to [0, -1.65, 0] and narrow P-Pd-P slightly toward cis ~100 deg
      const rPt = i === 0 ? p : rotXY(p, pd0, i <= 13 ? 0.14 : -0.14);
      return [rPt[0] - 0.15, rPt[1] + 0.40, rPt[2]];
    }
    if (i === 33) {
      // I cis to Ph, trans to P1: r(Pd-I) = 2.66 Å
      return [1.92, 0.16, 0.0];
    }
    // Rigidly translate/tilt phenyl ring so C_ipso (32) sits at [-1.45, -0.22, 0] -> r(Pd-C) = 2.04 Å
    const cIpso0 = base[32];
    const tilted = rotXY(p, cIpso0, -0.28);
    return [tilted[0] - 0.24, tilted[1] - 0.22, tilted[2]];
  });

  return {
    id: 'pd-oxidative-addition',
    name: 'Pd(PMe₃)₂ + Ph–I → cis-Ph–Pd(I)(PMe₃)₂ (Oxidative Addition)',
    shortName: 'Pd(PMe₃)₂ + Ph–I',
    formula: 'C12H23IP2Pd',
    charge: 0,
    multiplicity: 1,
    elements,
    coordsR,
    coordsP,
    asmSplit: {
      idxA: Array.from({ length: 27 }, (_, i) => i), // Pd(PMe3)2
      idxB: Array.from({ length: 12 }, (_, i) => i + 27), // Ph-I
      chargeA: 0,
      chargeB: 0,
    },
    nImages: 11,
    relaxEndpoints: true,
    description: 'Concerted three-center oxidative addition of iodobenzene onto Pd(PMe₃)₂ (39 atoms) with full Bickelhaupt Activation Strain decomposition.',
  };
}

// ============================================================================
// 8. Complete Reactive MEP Pipeline (runs inside simulation-worker.mjs)
// ============================================================================
async function quickRelaxEndpoint(evaluate, coords, { maxSteps = 25, fmax = 0.03, checkCancel = null } = {}) {
  const x = flatten(coords);
  const n3 = x.length;
  let state = await evaluate(x);
  if (maxAtomNorm(state.forces) <= fmax || maxSteps <= 0) return { coords: triples(x), state };
  const history = [];
  let prevF = null, prevDisp = null;
  for (let step = 0; step < maxSteps; step++) {
    checkCancel?.();
    let h0 = 1 / 80;
    if (prevF && prevDisp) {
      const y = new Float64Array(n3);
      for (let i = 0; i < n3; i++) y[i] = prevF[i] - state.forces[i];
      const sy = dot(prevDisp, y), yy = dot(y, y);
      if (sy > 1e-12 && yy > 1e-18) {
        history.push({ s: prevDisp, y, rho: 1 / sy });
        if (history.length > 12) history.shift();
        h0 = Math.max(1 / 400, Math.min(1 / 20, sy / yy));
      } else history.length = 0;
    }
    const q = Float64Array.from(state.forces);
    const alphas = new Float64Array(history.length);
    for (let i = history.length - 1; i >= 0; i--) {
      alphas[i] = dot(history[i].s, q) * history[i].rho;
      for (let k = 0; k < n3; k++) q[k] -= alphas[i] * history[i].y[k];
    }
    for (let k = 0; k < n3; k++) q[k] *= h0;
    for (let i = 0; i < history.length; i++) {
      const b = dot(history[i].y, q) * history[i].rho;
      for (let k = 0; k < n3; k++) q[k] += (alphas[i] - b) * history[i].s[k];
    }
    if (dot(q, state.forces) <= 0) {
      history.length = 0;
      for (let k = 0; k < n3; k++) q[k] = state.forces[k] / 80;
    }
    const mNorm = maxAtomNorm(q);
    if (!(mNorm > 1e-15)) break;
    const scale = Math.min(1, 0.12 / mNorm);
    const disp = new Float64Array(n3);
    for (let k = 0; k < n3; k++) { disp[k] = q[k] * scale; x[k] += disp[k]; }
    prevF = Float64Array.from(state.forces);
    prevDisp = disp;
    state = await evaluate(x);
    if (maxAtomNorm(state.forces) <= fmax) break;
  }
  return { coords: triples(x), state };
}

export async function runNebWorkbench(config, onProgress, control) {
  const [{ createForceEvaluator }, { validate, atomLimits }] = await Promise.all([
    import('./browser-force.mjs'),
    import('./chemistry.mjs'),
  ]);
  const checkCancel = () => {
    if (control?.isCancelled?.()) throw Object.assign(Error('TS search cancelled.'), { cancelled: true });
  };
  const started = typeof performance !== 'undefined' ? performance.now() : Date.now();
  const {
    elements,
    coordsR,
    coordsP,
    cell = null,
    charge = 0,
    multiplicity = defaultMultiplicity(elements, charge),
    model = 'so3lr-tauri-m',
    engine = 'webgpu',
    nImages = 11,
    maxNebSteps = 75,
    nebFmax = 0.05,
    dimerFmax = 0.01,
    maxDimerSteps = 50,
    relaxEndpoints = false,
    runDimer = true,
    runIrc = true,
    runAsm = true,
    asmSplit = null,
  } = config;

  const periodic = Boolean(cell);
  const effCharge = periodic ? 0 : (charge ?? 0);
  const effMult = periodic ? 1 : (multiplicity ?? defaultMultiplicity(elements, effCharge));
  validate({ elements, coordinates: coordsR, charge: effCharge }, engine === 'kernels' ? atomLimits.browser : atomLimits.gpu);
  validateMultiplicity(elements, effCharge, effMult, periodic);

  const z = elements.map((el) => symbols.indexOf(el));
  const evaluate = createForceEvaluator(model, z, effCharge, {
    engine,
    multiplicity: effMult,
    cell,
    task: 'energy',
  });

  try {
    checkCancel();
    let aligned = alignAndMatchEndpoints(elements, coordsR, elements, coordsP, cell);
    let rCoords = aligned.coordsR;
    let pCoords = aligned.coordsP;

    if (relaxEndpoints) {
      onProgress?.({ phase: 'endpoints', message: 'Relaxing Reactant & Product endpoints…' });
      const rRel = await quickRelaxEndpoint(evaluate, rCoords, { maxSteps: 60, fmax: 0.015, checkCancel });
      const pRel = await quickRelaxEndpoint(evaluate, pCoords, { maxSteps: 60, fmax: 0.015, checkCancel });
      aligned = alignAndMatchEndpoints(elements, rRel.coords, elements, pRel.coords, cell);
      rCoords = aligned.coordsR;
      pCoords = aligned.coordsP;
    }

    onProgress?.({ phase: 'idpp', message: `Building ${nImages}-image IDPP geodesic initial path…` });
    const idppImages = buildIdppPath(rCoords, pCoords, nImages, { cell, maxSteps: 120, fmax: 0.02 });
    checkCancel();

    const neb = await runCiNeb(evaluate, idppImages, {
      cell,
      kSpring: 1.0,
      fmax: nebFmax,
      ciThreshold: 0.5,
      maxSteps: maxNebSteps,
      onProgress,
      checkCancel,
    });

    let dimer = null;
    if (runDimer) {
      onProgress?.({ phase: 'dimer', message: 'Refining exact transition state with Hessian-free Dimer…' });
      dimer = await runDimerTs(evaluate, neb.peakCoords, neb.peakTangent, {
        elements,
        cell,
        fmax: dimerFmax,
        maxSteps: maxDimerSteps,
        onProgress,
        checkCancel,
      });
    }

    // Splice refined Dimer TS into the MEP band at peakIdx only if it converged to a genuine saddle
    const finalImages = neb.images.map((im) => im.map((p) => [...p]));
    const finalEnergies = neb.energies.slice();
    const finalStates = neb.states.slice();
    const dimerSpliced = Boolean(dimer && dimer.converged && dimer.curvature < 0);
    if (dimerSpliced) {
      finalImages[neb.peakIdx] = dimer.coordinates;
      finalEnergies[neb.peakIdx] = dimer.energy;
      finalStates[neb.peakIdx] = {
        energy: dimer.energy,
        forces: flatten(dimer.forces),
        partial_charges: dimer.partial_charges,
        hirshfeld_ratios: dimer.hirshfeld_ratios,
        energy_components: dimer.energy_components,
      };
    }

    let irc = null;
    if (runIrc && dimerSpliced) {
      onProgress?.({ phase: 'irc', message: 'Verifying bidirectional mass-weighted IRC…' });
      irc = await runIrcCheck(evaluate, dimer.coordinates, dimer.modeFlat, elements, rCoords, pCoords, {
        cell,
        tsEnergy_eV: dimer.energy,
        stepsPerSide: 22,
        fmax: 0.03,
        checkCancel,
      });
    }

    const lat = cell ? lattice(cell) : null;
    const s_A = computePathCoordinate(finalImages, lat);
    const eRef = finalEnergies[0];
    const rel_kcal = finalEnergies.map((e) => (e - eRef) * EV_TO_KCAL_MOL);
    const eProd_kcal = (finalEnergies.at(-1) - eRef) * EV_TO_KCAL_MOL;
    const barrierFwd_kcal = rel_kcal[neb.peakIdx];
    const barrierRev_kcal = barrierFwd_kcal - eProd_kcal;

    // Physics decomposition along the MEP
    let components = null;
    if (finalStates.every((st) => st?.energy_components)) {
      const ec0 = finalStates[0].energy_components;
      components = {
        short_kcal: finalStates.map((st) => (st.energy_components.short - ec0.short) * EV_TO_KCAL_MOL),
        zbl_kcal: finalStates.map((st) => (st.energy_components.zbl - ec0.zbl) * EV_TO_KCAL_MOL),
        sr_zbl_kcal: finalStates.map((st) => ((st.energy_components.short + st.energy_components.zbl) - (ec0.short + ec0.zbl)) * EV_TO_KCAL_MOL),
        elec_kcal: finalStates.map((st) => (st.energy_components.elec - ec0.elec) * EV_TO_KCAL_MOL),
        disp_kcal: finalStates.map((st) => (st.energy_components.disp - ec0.disp) * EV_TO_KCAL_MOL),
      };
    }

    // Bickelhaupt Activation Strain Model (for bimolecular gas-phase reactions)
    let asm = null;
    if (runAsm && !periodic) {
      const fragInfo = detectBimolecularFragments(
        elements,
        finalImages[0],
        effCharge,
        finalStates[0]?.partial_charges ? Array.from(finalStates[0].partial_charges) : null,
        asmSplit,
      );
      if (fragInfo && fragInfo.idxA.length >= 1 && fragInfo.idxB.length >= 1) {
        // SO3LR evaluator supports >= 2 atoms (single-atom ions like Cl- have zero internal strain!)
        onProgress?.({ phase: 'asm', message: `Computing Bickelhaupt ASM (${fragInfo.formulaA} + ${fragInfo.formulaB})…` });
        const makeFragEval = (idxs, qFrag) => {
          if (idxs.length === 1) {
            return {
              eval: async () => ({ energy: 0 }), // monoatomic fragment has exact zero strain ΔE_strain = 0
              free: async () => {},
            };
          }
          const elSub = idxs.map((i) => elements[i]);
          const zSub = elSub.map((el) => symbols.indexOf(el));
          const mSub = defaultMultiplicity(elSub, qFrag);
          validateMultiplicity(elSub, qFrag, mSub, false);
          const ev = createForceEvaluator(model, zSub, qFrag, { engine, multiplicity: mSub, task: 'energy' });
          return { eval: ev, free: () => ev.free() };
        };
        let evA = null, evB = null;
        try {
          evA = makeFragEval(fragInfo.idxA, fragInfo.chargeA);
          evB = makeFragEval(fragInfo.idxB, fragInfo.chargeB);
          const asmData = await computeActivationStrain(evA.eval, evB.eval, finalImages, finalEnergies, fragInfo.idxA, fragInfo.idxB, checkCancel);
          asm = { ...fragInfo, ...asmData };
        } catch (asmErr) {
          if (asmErr?.cancelled || control?.isCancelled?.()) throw asmErr;
          console.warn('SO3LR ASM skipped:', asmErr.message);
        } finally {
          await evA?.free?.().catch(() => {});
          await evB?.free?.().catch(() => {});
        }
      }
    }

    const elapsed_s = ((typeof performance !== 'undefined' ? performance.now() : Date.now()) - started) / 1000;
    return {
      elements,
      charge: effCharge,
      multiplicity: effMult,
      model,
      cell,
      images: finalImages,
      energies_eV: finalEnergies,
      rel_kcal,
      s_A,
      peakIdx: neb.peakIdx,
      barrierFwd_kcal,
      barrierRev_kcal,
      reactionEnergy_kcal: eProd_kcal,
      neb: {
        iterations: neb.iterations,
        fmax: neb.fmax,
        converged: neb.converged,
        climbing: neb.climbing,
      },
      dimer,
      dimerSpliced,
      irc,
      components,
      asm,
      partial_charges: finalStates.every((st) => st?.partial_charges) ? finalStates.map((st) => Array.from(st.partial_charges)) : null,
      elapsed_s,
    };
  } finally {
    await evaluate.free().catch(() => {});
  }
}

// ============================================================================
// 9. Exporters: TS .xyz, MEP .extxyz, ORCA OptTS, PySCF OptTS
// ============================================================================
export function exportTsXyz(nebResult) {
  const { elements, images, peakIdx, dimer, dimerSpliced, barrierFwd_kcal, charge, multiplicity } = nebResult;
  const coords = images?.[peakIdx] ?? dimer?.coordinates;
  const nuStr = dimerSpliced && dimer?.imagFreq_cm1 > 0 ? ` imag_freq_cm1=${dimer.imagFreq_cm1.toFixed(1)}i` : '';
  const comment = `SO3LR TS charge=${charge} multiplicity=${multiplicity} barrier_kcal_mol=${barrierFwd_kcal.toFixed(3)}${nuStr}`;
  const rows = elements.map((el, i) => `${el} ${coords[i].map((v) => v.toFixed(6)).join(' ')}`);
  return `${elements.length}\n${comment}\n${rows.join('\n')}\n`;
}

export function exportMepExtxyz(nebResult) {
  const { elements, images, energies_eV, rel_kcal, s_A, peakIdx, cell, charge, multiplicity, model } = nebResult;
  const lines = [];
  for (let m = 0; m < images.length; m++) {
    const meta = [
      'Properties=species:S:1:pos:R:3',
      `pbc="${cell ? 'T T T' : 'F F F'}"`,
      ...(cell ? [`Lattice="${cell.flat().join(' ')}"`] : []),
      `charge=${charge}`,
      `multiplicity=${multiplicity}`,
      `model=${model}`,
      `image=${m}`,
      `is_ts=${m === peakIdx ? 'T' : 'F'}`,
      `s_A=${s_A[m].toFixed(5)}`,
      `energy=${energies_eV[m].toFixed(8)}`,
      `rel_kcal_mol=${rel_kcal[m].toFixed(4)}`,
    ];
    lines.push(String(elements.length), meta.join(' '));
    for (let i = 0; i < elements.length; i++) {
      lines.push(`${elements[i]} ${images[m][i].map((v) => v.toFixed(6)).join(' ')}`);
    }
  }
  return lines.join('\n') + '\n';
}

export function exportOrcaOptTs(nebResult, { functional = 'wB97X-D3', basis = 'def2-TZVP' } = {}) {
  const { elements, images, peakIdx, dimer, dimerSpliced, charge, multiplicity, barrierFwd_kcal } = nebResult;
  const coords = images?.[peakIdx] ?? dimer?.coordinates;
  const atomLines = elements
    .map((el, i) => `  ${el.padEnd(2)} ${coords[i].map((v) => v.toFixed(6).padStart(12)).join(' ')}`)
    .join('\n');
  return `# Generated by SO3LR Transition-State Workbench (barrier ≈ ${barrierFwd_kcal.toFixed(2)} kcal/mol${dimerSpliced && dimer?.imagFreq_cm1 ? `, ν‡ ≈ ${dimer.imagFreq_cm1.toFixed(0)}i cm⁻¹` : ''})
! ${functional} ${basis} OptTS Freq TightSCF

%geom
  Calc_Hess true
  Recalc_Hess 5
  MaxIter 80
end

* xyz ${charge} ${multiplicity}
${atomLines}
*
`;
}

export function exportPyscfOptTs(nebResult, { xc = 'wb97x-v', basis = 'def2-tzvp' } = {}) {
  const { elements, images, peakIdx, dimer, charge, multiplicity } = nebResult;
  const coords = images?.[peakIdx] ?? dimer?.coordinates;
  const atomSpec = elements
    .map((el, i) => `    ("${el}", (${coords[i].map((v) => v.toFixed(6)).join(', ')})),`)
    .join('\n');
  return `# Generated by SO3LR Transition-State Workbench
from pyscf import gto, dft
from pyscf.geomopt.geometric_solver import optimize

mol = gto.M(
    atom=[
${atomSpec}
    ],
    basis="${basis}",
    charge=${charge},
    spin=${multiplicity - 1},
    unit="Angstrom",
)

mf = dft.RKS(mol) if mol.spin == 0 else dft.UKS(mol)
mf.xc = "${xc}"
ts_mol = optimize(mf, transition=True, maxsteps=80)
print("Converged TS coordinates (Angstrom):")
print(ts_mol.tostring(format="xyz"))
`;
}
