// Multi-State Electronic Reactivity & Spin Workbench:
// 1. 10-ms Conceptual DFT Reactivity Lens (IP, EA, χ, η, ω, Fukui f+/f-/f0, Morell Δf)
// 2. Adiabatic Redox & Marcus Inner-Sphere Reorganization Energy (λ_h, λ_e)
// 3. Spin-State Ladder (M-L bond breathing + energy components) & Harvey MECP Optimizer + 15-pt LIIC
import {
  covalentRadii,
  defaultMultiplicity,
  electronCount,
  symbols,
  validateMultiplicity,
} from './atomic-data.mjs';
import { alignedView } from './alignment.mjs';
import { EV_TO_KCAL_MOL } from './pes-scan.mjs';

export { EV_TO_KCAL_MOL };

const TRANSITION_METALS = new Set([
  'Sc', 'Ti', 'V', 'Cr', 'Mn', 'Fe', 'Co', 'Ni', 'Cu', 'Zn',
  'Y', 'Zr', 'Nb', 'Mo', 'Tc', 'Ru', 'Rh', 'Pd', 'Ag', 'Cd',
  'La', 'Hf', 'Ta', 'W', 'Re', 'Os', 'Ir', 'Pt', 'Au', 'Hg',
]);

function flatten(coords) {
  const out = new Float64Array(coords.length * 3);
  for (let i = 0; i < coords.length; i++) {
    out[3 * i] = coords[i][0];
    out[3 * i + 1] = coords[i][1];
    out[3 * i + 2] = coords[i][2];
  }
  return out;
}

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

// Choose a parity-valid multiplicity for a +/- 1 electron state adjacent to baseMult.
export function neighborMultiplicity(elements, targetCharge, baseMult = 1) {
  const electrons = electronCount(elements, targetCharge);
  if (electrons < 0) throw new Error(`Charge ${targetCharge} leaves fewer than 0 electrons.`);
  const candidates = baseMult > 1 ? [baseMult - 1, baseMult + 1] : [2];
  for (const m of candidates) {
    try {
      return validateMultiplicity(elements, targetCharge, m, false);
    } catch {}
  }
  return validateMultiplicity(elements, targetCharge, defaultMultiplicity(elements, targetCharge), false);
}

// Enumerate valid spin multiplicities (e.g. 1, 3, 5 for even-electron systems; 2, 4, 6 for odd).
export function enumerateSpinMultiplicities(elements, charge = 0, maxStates = 3) {
  const electrons = electronCount(elements, charge);
  const start = Math.abs(electrons) % 2 === 1 ? 2 : 1;
  const out = [];
  for (let m = start; m <= 11 && out.length < maxStates; m += 2) {
    try {
      validateMultiplicity(elements, charge, m, false);
      out.push(m);
    } catch {}
  }
  return out;
}

export function spinLabel(mult) {
  const names = {
    1: 'Singlet', 2: 'Doublet', 3: 'Triplet', 4: 'Quartet',
    5: 'Quintet', 6: 'Sextet', 7: 'Septet', 8: 'Octet',
  };
  return `${names[mult] ?? `M=${mult}`} (2S+1=${mult})`;
}

// Textbook Conceptual DFT showcase molecule: p-Benzoquinone (C₆H₄O₂, 12 atoms, SO3LR Tauri-M equilibrium).
// Unambiguously positive valence EA (~+0.8 to +1.0 eV), accurate IP (~9.5 eV vs expt 10.0 eV),
// and clean Morell Dual Descriptor Δf on both Tauri-S and Tauri-M: carbonyl C1/C4 strongly electrophilic (+),
// carbonyl O7/O8 strongly nucleophilic (−) with zero hydrogen-atom noise.
export function makeBenzoquinoneDemo() {
  return {
    id: 'p-benzoquinone-cdft',
    name: 'p-Benzoquinone',
    formula: 'C6H4O2',
    charge: 0,
    multiplicity: 1,
    smiles: 'O=C1C=CC(=O)C=C1',
    elements: ['C', 'C', 'C', 'C', 'C', 'C', 'O', 'O', 'H', 'H', 'H', 'H'],
    coordinates: [
      [ 1.43482,  0.00000, 0.0],
      [ 0.66461,  1.27061, 0.0],
      [-0.66461,  1.27061, 0.0],
      [-1.43482,  0.00000, 0.0],
      [-0.66461, -1.27061, 0.0],
      [ 0.66461, -1.27061, 0.0],
      [ 2.64618,  0.00000, 0.0],
      [-2.64618,  0.00000, 0.0],
      [ 1.25235,  2.17948, 0.0],
      [-1.25235,  2.17948, 0.0],
      [-1.25235, -2.17948, 0.0],
      [ 1.25235, -2.17948, 0.0],
    ],
    source: 'Relaxed p-benzoquinone (C₆H₄O₂) — classic Conceptual DFT & redox showcase (electrophilic carbonyl C, nucleophilic O).',
  };
}

// ============================================================================
// 1. Conceptual DFT Reactivity Descriptors & Condensed Fukui / Morell Dual Descriptor
// ============================================================================
export function computeConceptualDft(state0, statePlus, stateMinus, { elements, charge = 0 } = {}) {
  const e0 = state0.energy;
  const ePlus = statePlus.energy; // Q + 1 (N - 1 electrons, oxidized)
  const eMinus = stateMinus.energy; // Q - 1 (N + 1 electrons, reduced)

  const ip_eV = ePlus - e0;
  const ea_eV = e0 - eMinus;
  const chi_eV = 0.5 * (ip_eV + ea_eV); // Mulliken electronegativity = -mu
  const mu_eV = -chi_eV; // Electronic chemical potential
  const eta_eV = 0.5 * (ip_eV - ea_eV); // Chemical hardness (Parr & Pearson)
  const softness_inv_eV = Math.abs(eta_eV) > 1e-6 ? 1 / (2 * eta_eV) : NaN;
  // Parr-Szentpály-Liu electrophilicity index: omega = mu^2 / (2 * (IP - EA)) = chi^2 / (4 * eta)
  const omega_eV = eta_eV > 1e-6 ? (chi_eV * chi_eV) / (4 * eta_eV) : NaN;

  const q0 = state0.partial_charges ? Array.from(state0.partial_charges) : null;
  const qP = statePlus.partial_charges ? Array.from(statePlus.partial_charges) : null;
  const qM = stateMinus.partial_charges ? Array.from(stateMinus.partial_charges) : null;

  let fPlus = null, fMinus = null, fZero = null, dual = null;
  let sumFPlus = 0, sumFMinus = 0, sumDual = 0;
  let ranked = [];

  if (q0 && qP && qM && q0.length === qP.length && q0.length === qM.length) {
    const n = q0.length;
    fPlus = new Array(n);
    fMinus = new Array(n);
    fZero = new Array(n);
    dual = new Array(n);
    for (let i = 0; i < n; i++) {
      // q_i = Z_i - N_i  =>  f+_i = N_i(N+1) - N_i(N) = q_i(N) - q_i(N+1)
      //                  =>  f-_i = N_i(N) - N_i(N-1) = q_i(N-1) - q_i(N)
      const fp = q0[i] - qM[i];
      const fm = qP[i] - q0[i];
      const f0 = 0.5 * (fp + fm);
      const df = fp - fm; // Morell Dual Descriptor: > 0 electrophilic, < 0 nucleophilic
      fPlus[i] = fp;
      fMinus[i] = fm;
      fZero[i] = f0;
      dual[i] = df;
      sumFPlus += fp;
      sumFMinus += fm;
      sumDual += df;
    }
    ranked = Array.from({ length: n }, (_, i) => ({
      index: i,
      element: elements?.[i] ?? 'X',
      label: `${elements?.[i] ?? 'X'}${i + 1}`,
      q0: q0[i],
      fPlus: fPlus[i],
      fMinus: fMinus[i],
      fZero: fZero[i],
      dual: dual[i],
      character: dual[i] > 0.015 ? 'Electrophilic' : dual[i] < -0.015 ? 'Nucleophilic' : 'Ambiphilic',
    })).sort((a, b) => Math.abs(b.dual) - Math.abs(a.dual));
  }

  return {
    charge,
    e0_eV: e0,
    ePlus_eV: ePlus,
    eMinus_eV: eMinus,
    ip_eV,
    ea_eV,
    chi_eV,
    mu_eV,
    eta_eV,
    softness_inv_eV,
    omega_eV,
    ip_kcal: ip_eV * EV_TO_KCAL_MOL,
    ea_kcal: ea_eV * EV_TO_KCAL_MOL,
    q0,
    qPlus: qP,
    qMinus: qM,
    fPlus,
    fMinus,
    fZero,
    dual,
    sumRules: fPlus ? { sumFPlus, sumFMinus, sumDual } : null,
    ranked,
  };
}

// ============================================================================
// 2. Nelsen 4-Point Marcus Inner-Sphere Reorganization Energy
// ============================================================================
export function computeMarcusReorganization({ e0_R0, eP_RP, eM_RM, e0_RP, eP_R0, e0_RM, eM_R0 }) {
  const ipVert_eV = eP_R0 - e0_R0;
  const eaVert_eV = e0_R0 - eM_R0;
  const ipAd_eV = eP_RP - e0_R0;
  const eaAd_eV = e0_R0 - eM_RM;
  // Hole-transfer inner-sphere reorganization: λ_h = [E_0(R+) - E_0(R0)] + [E_+(R0) - E_+(R+)]
  const lambdaH_eV = (e0_RP - e0_R0) + (eP_R0 - eP_RP);
  // Electron-transfer inner-sphere reorganization: λ_e = [E_0(R-) - E_0(R0)] + [E_-(R0) - E_-(R-)]
  const lambdaE_eV = (e0_RM - e0_R0) + (eM_R0 - eM_RM);
  return {
    ipVert_eV,
    eaVert_eV,
    ipAd_eV,
    eaAd_eV,
    lambdaH_eV,
    lambdaE_eV,
    lambdaH_kcal: lambdaH_eV * EV_TO_KCAL_MOL,
    lambdaE_kcal: lambdaE_eV * EV_TO_KCAL_MOL,
    holeRelaxNeutral_eV: e0_RP - e0_R0,
    holeRelaxCation_eV: eP_R0 - eP_RP,
    elecRelaxNeutral_eV: e0_RM - e0_R0,
    elecRelaxAnion_eV: eM_R0 - eM_RM,
  };
}

// ============================================================================
// 3. Transition-Metal Coordination Breathing Helper
// ============================================================================
export function computeMetalLigandStats(elements, coords) {
  const n = elements.length;
  const metals = [];
  for (let i = 0; i < n; i++) if (TRANSITION_METALS.has(elements[i])) metals.push(i);
  if (!metals.length) return null;
  const mIdx = metals[0];
  const mEl = elements[mIdx];
  const rM = covalentRadii[mEl] ?? 1.35;
  const pm = coords[mIdx];
  const bonds = [];
  for (let j = 0; j < n; j++) {
    if (j === mIdx || elements[j] === 'H') continue;
    const pj = coords[j];
    const d = Math.hypot(pm[0] - pj[0], pm[1] - pj[1], pm[2] - pj[2]);
    const cut = 1.35 * (rM + (covalentRadii[elements[j]] ?? 0.76));
    if (d <= Math.max(2.65, cut)) {
      bonds.push({ metal: mIdx, ligand: j, label: `${mEl}${mIdx + 1}–${elements[j]}${j + 1}`, dist_A: d });
    }
  }
  if (!bonds.length) return null;
  bonds.sort((a, b) => a.dist_A - b.dist_A);
  const mean_A = bonds.reduce((s, b) => s + b.dist_A, 0) / bonds.length;
  return {
    metalIndex: mIdx,
    metalElement: mEl,
    coordNumber: bonds.length,
    mean_A,
    min_A: bonds[0].dist_A,
    max_A: bonds.at(-1).dist_A,
    bonds,
  };
}

// ============================================================================
// 4. Harvey (1998) Exact Projected-Gradient MECP Optimizer
// ============================================================================
// g_eff = 2 (E_A - E_B) x_1 + [g_A - (g_A · x_1) x_1], where x_1 = (g_A - g_B) / ||g_A - g_B||
export function harveyEffectiveGradient(eA, fA, eB, fB) {
  const n3 = fA.length;
  const gA = new Float64Array(n3);
  const dg = new Float64Array(n3);
  for (let i = 0; i < n3; i++) {
    gA[i] = -fA[i];
    dg[i] = -fA[i] + fB[i]; // g_A - g_B
  }
  const dE = eA - eB;
  const dgNorm = vecNorm(dg);
  const gEff = new Float64Array(n3);
  if (dgNorm > 1e-10) {
    const inv = 1 / dgNorm;
    const x1 = new Float64Array(n3);
    for (let i = 0; i < n3; i++) x1[i] = dg[i] * inv;
    const gAdotX1 = dot(gA, x1);
    const fPerpScale = 2 * dE;
    for (let i = 0; i < n3; i++) {
      const gPar = gA[i] - gAdotX1 * x1[i];
      gEff[i] = fPerpScale * x1[i] + gPar;
    }
  } else {
    for (let i = 0; i < n3; i++) gEff[i] = 0.5 * (-fA[i] - fB[i]);
  }
  const fEff = new Float64Array(n3);
  for (let i = 0; i < n3; i++) fEff[i] = -gEff[i];
  return { dE, dgNorm, gEff, fEff, gMax: maxAtomNorm(gEff) };
}

export async function optimizeHarveyMecp(evalA, evalB, initCoords, {
  maxSteps = 90,
  eTol = 1e-4,
  gTol = 0.015,
  maxStep = 0.10,
  onProgress = null,
  checkCancel = null,
} = {}) {
  const x = Array.isArray(initCoords[0]) ? flatten(initCoords) : Float64Array.from(initCoords);
  const n3 = x.length;
  let stA = await evalA(x);
  let stB = await evalB(x);
  let h = harveyEffectiveGradient(stA.energy, stA.forces, stB.energy, stB.forces);
  let converged = Math.abs(h.dE) < eTol && h.gMax < gTol;
  const trace = [{ step: 0, eA: stA.energy, eB: stB.energy, dE: h.dE, gMax: h.gMax }];

  const history = [];
  let prevF = null, prevDisp = null;
  let step = 0;

  for (step = 0; step < maxSteps && !converged; step++) {
    checkCancel?.();
    onProgress?.({
      phase: 'mecp',
      step,
      maxSteps,
      dE_eV: h.dE,
      gMax: h.gMax,
      eA: stA.energy,
      eB: stB.energy,
      coordinates: triples(x),
    });

    let h0 = 1 / 40;
    if (prevF && prevDisp) {
      const y = new Float64Array(n3);
      for (let i = 0; i < n3; i++) y[i] = prevF[i] - h.fEff[i];
      const sy = dot(prevDisp, y);
      const yy = dot(y, y);
      if (sy > 1e-12 && yy > 1e-18) {
        history.push({ s: prevDisp, y, rho: 1 / sy });
        if (history.length > 14) history.shift();
        h0 = Math.max(1 / 400, Math.min(0.25, sy / yy));
      } else {
        history.length = 0;
      }
    }

    const q = Float64Array.from(h.fEff);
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

    // Strict descent guard along F_eff
    if (dot(q, h.fEff) <= 0) {
      history.length = 0;
      const damp = Math.min(0.1, 1 / Math.max(10, 2 * h.dgNorm));
      for (let k = 0; k < n3; k++) q[k] = h.fEff[k] * damp;
    }

    const stepNorm = maxAtomNorm(q);
    if (!(stepNorm > 1e-15)) break;
    const scale = Math.min(1, maxStep / stepNorm);
    const disp = new Float64Array(n3);
    for (let k = 0; k < n3; k++) {
      disp[k] = q[k] * scale;
      x[k] += disp[k];
    }
    prevF = Float64Array.from(h.fEff);
    prevDisp = disp;

    stA = await evalA(x);
    stB = await evalB(x);
    h = harveyEffectiveGradient(stA.energy, stA.forces, stB.energy, stB.forces);
    trace.push({ step: step + 1, eA: stA.energy, eB: stB.energy, dE: h.dE, gMax: h.gMax });
    if (Math.abs(h.dE) < eTol && h.gMax < gTol) {
      converged = true;
      step++;
      break;
    }
  }

  return {
    coordinates: triples(x),
    eA_eV: stA.energy,
    eB_eV: stB.energy,
    eMecp_eV: 0.5 * (stA.energy + stB.energy),
    dE_eV: h.dE,
    gMax_eV_A: h.gMax,
    converged,
    steps: step,
    trace,
    chargesA: stA.partial_charges ? Array.from(stA.partial_charges) : null,
    chargesB: stB.partial_charges ? Array.from(stB.partial_charges) : null,
  };
}

// ============================================================================
// Shared fast L-BFGS helper for Redox & Spin optimizations
// ============================================================================
async function lbfgsRelax(evaluate, initCoords, { maxSteps = 60, fmax = 0.02, maxStep = 0.12, checkCancel = null } = {}) {
  const x = flatten(initCoords);
  const n3 = x.length;
  let state = await evaluate(x);
  if (maxAtomNorm(state.forces) <= fmax || maxSteps <= 0) {
    return { coordinates: triples(x), state, steps: 0, converged: maxAtomNorm(state.forces) <= fmax };
  }
  const history = [];
  let prevF = null, prevDisp = null;
  let step = 0;
  for (step = 0; step < maxSteps; step++) {
    checkCancel?.();
    let h0 = 1 / 70;
    if (prevF && prevDisp) {
      const y = new Float64Array(n3);
      for (let i = 0; i < n3; i++) y[i] = prevF[i] - state.forces[i];
      const sy = dot(prevDisp, y), yy = dot(y, y);
      if (sy > 1e-12 && yy > 1e-18) {
        history.push({ s: prevDisp, y, rho: 1 / sy });
        if (history.length > 14) history.shift();
        h0 = Math.max(1 / 400, Math.min(1 / 15, sy / yy));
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
      for (let k = 0; k < n3; k++) q[k] = state.forces[k] / 70;
    }
    const nm = maxAtomNorm(q);
    if (!(nm > 1e-15)) break;
    const sc = Math.min(1, maxStep / nm);
    const disp = new Float64Array(n3);
    for (let k = 0; k < n3; k++) { disp[k] = q[k] * sc; x[k] += disp[k]; }
    prevF = Float64Array.from(state.forces);
    prevDisp = disp;
    state = await evaluate(x);
    if (maxAtomNorm(state.forces) <= fmax) { step++; break; }
  }
  return { coordinates: triples(x), state, steps: step, converged: maxAtomNorm(state.forces) <= fmax };
}

function kabschOnto(coords, ref, elements) {
  const n = coords.length;
  if (n < 3) return coords.map((p) => [...p]);
  const hasHeavy = elements.filter((e) => e !== 'H').length >= 3;
  const fitEls = hasHeavy ? elements : Array(n).fill('C');
  const cA = [0, 0, 0], cB = [0, 0, 0];
  let cnt = 0;
  for (let i = 0; i < n; i++) {
    if (fitEls[i] === 'H') continue;
    cnt++;
    for (let k = 0; k < 3; k++) { cA[k] += coords[i][k]; cB[k] += ref[i][k]; }
  }
  for (let k = 0; k < 3; k++) { cA[k] /= cnt; cB[k] /= cnt; }
  const centA = coords.map((p) => [p[0] - cA[0], p[1] - cA[1], p[2] - cA[2]]);
  const centB = ref.map((p) => [p[0] - cB[0], p[1] - cB[1], p[2] - cB[2]]);
  return alignedView(centA, centB, fitEls).positions.map((p) => [p[0] + cB[0], p[1] + cB[1], p[2] + cB[2]]);
}

function rmsdCoords(a, b) {
  let s = 0;
  for (let i = 0; i < a.length; i++) {
    s += (a[i][0] - b[i][0]) ** 2 + (a[i][1] - b[i][1]) ** 2 + (a[i][2] - b[i][2]) ** 2;
  }
  return Math.sqrt(s / Math.max(1, a.length));
}

// ============================================================================
// 5. Worker Runners for all 3 Electronic & Spin Modes
// ============================================================================
export async function runElectronicWorkbench(config, onProgress, control) {
  const [{ createForceEvaluator }, { validate, atomLimits }] = await Promise.all([
    import('./browser-force.mjs'),
    import('./chemistry.mjs'),
  ]);
  const checkCancel = () => {
    if (control?.isCancelled?.()) throw Object.assign(Error('Electronic calculation cancelled.'), { cancelled: true });
  };
  const started = typeof performance !== 'undefined' ? performance.now() : Date.now();
  const {
    mode = 'fukui', // 'fukui' | 'marcus' | 'spin' | 'mecp'
    structure,
    model = 'so3lr-tauri-m',
    engine = 'webgpu',
    charge = structure?.charge ?? 0,
    multiplicity = structure?.multiplicity ?? defaultMultiplicity(structure?.elements, charge),
    spinStates = null,
    relaxSpin = true,
    mecpStateA = null,
    mecpStateB = null,
  } = config;

  if (!structure?.elements?.length || !structure?.coordinates?.length) {
    throw new Error('Load an isolated molecule first.');
  }
  if (structure.cell || structure.periodic) {
    throw new Error('Multi-state electronic & spin modes support isolated (non-periodic) molecules.');
  }
  const elements = structure.elements;
  const coords0 = structure.coordinates;
  validate({ elements, coordinates: coords0, charge }, engine === 'kernels' ? atomLimits.browser : atomLimits.gpu);
  validateMultiplicity(elements, charge, multiplicity, false);
  const z = elements.map((el) => symbols.indexOf(el));

  const makeEval = (q, m) => {
    validateMultiplicity(elements, q, m, false);
    return createForceEvaluator(model, z, q, { engine, multiplicity: m, task: 'energy' });
  };

  if (mode === 'fukui') {
    const qPlus = charge + 1;
    const qMinus = charge - 1;
    if (Math.abs(qPlus) > 10 || Math.abs(qMinus) > 10) {
      throw new Error('Fukui descriptors evaluate Q, Q+1, and Q−1 (keep |Q| ≤ 9).');
    }
    const mPlus = neighborMultiplicity(elements, qPlus, multiplicity);
    const mMinus = neighborMultiplicity(elements, qMinus, multiplicity);
    onProgress?.({ phase: 'fukui', message: `Evaluating (Q=${charge}, M=${multiplicity}), (Q=${qPlus}, M=${mPlus}), (Q=${qMinus}, M=${mMinus})…` });
    const x0 = flatten(coords0);
    let ev0 = null, evP = null, evM = null;
    try {
      ev0 = makeEval(charge, multiplicity);
      const st0 = await ev0(x0);
      checkCancel();
      await ev0.free(); ev0 = null;

      evP = makeEval(qPlus, mPlus);
      const stP = await evP(x0);
      checkCancel();
      await evP.free(); evP = null;

      evM = makeEval(qMinus, mMinus);
      const stM = await evM(x0);
      await evM.free(); evM = null;

      const cdft = computeConceptualDft(st0, stP, stM, { elements, charge });
      const elapsed_s = ((typeof performance !== 'undefined' ? performance.now() : Date.now()) - started) / 1000;
      return {
        mode: 'fukui',
        elements,
        coordinates: coords0,
        charge,
        multiplicity,
        mPlus,
        mMinus,
        model,
        engine: st0.engine,
        elapsed_s,
        ...cdft,
      };
    } finally {
      await ev0?.free().catch(() => {});
      await evP?.free().catch(() => {});
      await evM?.free().catch(() => {});
    }
  }

  if (mode === 'marcus') {
    const qPlus = charge + 1;
    const qMinus = charge - 1;
    if (Math.abs(qPlus) > 10 || Math.abs(qMinus) > 10) {
      throw new Error('Adiabatic redox & Marcus λ require |Q| ≤ 9.');
    }
    const mPlus = neighborMultiplicity(elements, qPlus, multiplicity);
    const mMinus = neighborMultiplicity(elements, qMinus, multiplicity);
    let ev0 = null, evP = null, evM = null;
    try {
      onProgress?.({ phase: 'marcus', message: `Relaxing reference state (Q=${charge}, M=${multiplicity})…` });
      ev0 = makeEval(charge, multiplicity);
      const rel0 = await lbfgsRelax(ev0, coords0, { maxSteps: 65, fmax: 0.02, checkCancel });

      onProgress?.({ phase: 'marcus', message: `Relaxing oxidized state (Q=${qPlus}, M=${mPlus})…` });
      evP = makeEval(qPlus, mPlus);
      const stP_R0 = await evP(flatten(rel0.coordinates));
      const relP = await lbfgsRelax(evP, rel0.coordinates, { maxSteps: 65, fmax: 0.02, checkCancel });

      onProgress?.({ phase: 'marcus', message: `Relaxing reduced state (Q=${qMinus}, M=${mMinus})…` });
      evM = makeEval(qMinus, mMinus);
      const stM_R0 = await evM(flatten(rel0.coordinates));
      const relM = await lbfgsRelax(evM, rel0.coordinates, { maxSteps: 65, fmax: 0.02, checkCancel });

      onProgress?.({ phase: 'marcus', message: 'Evaluating cross-geometry single points for Marcus λ…' });
      const st0_RP = await ev0(flatten(relP.coordinates));
      const st0_RM = await ev0(flatten(relM.coordinates));

      const marcus = computeMarcusReorganization({
        e0_R0: rel0.state.energy,
        eP_RP: relP.state.energy,
        eM_RM: relM.state.energy,
        e0_RP: st0_RP.energy,
        eP_R0: stP_R0.energy,
        e0_RM: st0_RM.energy,
        eM_R0: stM_R0.energy,
      });

      const coordsP = kabschOnto(relP.coordinates, rel0.coordinates, elements);
      const coordsM = kabschOnto(relM.coordinates, rel0.coordinates, elements);
      const q0 = rel0.state.partial_charges ? Array.from(rel0.state.partial_charges) : null;
      const qP = relP.state.partial_charges ? Array.from(relP.state.partial_charges) : null;
      const qM = relM.state.partial_charges ? Array.from(relM.state.partial_charges) : null;

      const elapsed_s = ((typeof performance !== 'undefined' ? performance.now() : Date.now()) - started) / 1000;
      return {
        mode: 'marcus',
        elements,
        charge,
        multiplicity,
        mPlus,
        mMinus,
        model,
        elapsed_s,
        ...marcus,
        geometries: {
          neutral: rel0.coordinates,
          oxidized: coordsP,
          reduced: coordsM,
        },
        rmsdOx_A: rmsdCoords(coordsP, rel0.coordinates),
        rmsdRed_A: rmsdCoords(coordsM, rel0.coordinates),
        deltaQOx: q0 && qP ? qP.map((v, i) => v - q0[i]) : null,
        deltaQRed: q0 && qM ? qM.map((v, i) => v - q0[i]) : null,
        q0,
      };
    } finally {
      await ev0?.free().catch(() => {});
      await evP?.free().catch(() => {});
      await evM?.free().catch(() => {});
    }
  }

  // Spin-State Ladder (+ optional Harvey MECP Crossing & 15-point LIIC)
  const mults = Array.isArray(spinStates) && spinStates.length
    ? spinStates.filter((m) => { try { validateMultiplicity(elements, charge, m, false); return true; } catch { return false; } })
    : enumerateSpinMultiplicities(elements, charge, 3);
  if (!mults.length) throw new Error('No valid spin multiplicities for this electron count.');

  const statesOut = [];
  const xStart = flatten(coords0);
  for (const m of mults) {
    checkCancel();
    onProgress?.({ phase: 'spin', message: `Evaluating ${spinLabel(m)}…` });
    const ev = makeEval(charge, m);
    try {
      const vert = await ev(xStart);
      let optCoords = coords0.map((p) => [...p]);
      let optState = vert;
      let optSteps = 0;
      let converged = true;
      if (relaxSpin) {
        onProgress?.({ phase: 'spin', message: `Relaxing ${spinLabel(m)} geometry…` });
        const rel = await lbfgsRelax(ev, coords0, { maxSteps: 65, fmax: 0.02, checkCancel });
        optCoords = kabschOnto(rel.coordinates, coords0, elements);
        optState = rel.state;
        optSteps = rel.steps;
        converged = rel.converged;
      }
      statesOut.push({
        multiplicity: m,
        label: spinLabel(m),
        eVert_eV: vert.energy,
        eAdiab_eV: optState.energy,
        components: optState.energy_components ?? null,
        vertComponents: vert.energy_components ?? null,
        coordinates: optCoords,
        partial_charges: optState.partial_charges ? Array.from(optState.partial_charges) : null,
        metalLigand: computeMetalLigandStats(elements, optCoords),
        rmsdFromInput_A: rmsdCoords(optCoords, coords0),
        steps: optSteps,
        converged,
      });
    } finally {
      await ev.free().catch(() => {});
    }
  }

  const minVert = Math.min(...statesOut.map((s) => s.eVert_eV));
  const minAdiab = Math.min(...statesOut.map((s) => s.eAdiab_eV));
  const groundState = statesOut.reduce((best, s) => (s.eAdiab_eV < best.eAdiab_eV ? s : best), statesOut[0]);
  for (const s of statesOut) {
    s.dEVert_kcal = (s.eVert_eV - minVert) * EV_TO_KCAL_MOL;
    s.dEAdiab_kcal = (s.eAdiab_eV - minAdiab) * EV_TO_KCAL_MOL;
    if (s.components && groundState.components) {
      s.dComponents_kcal = {
        sr_zbl: ((s.components.short + s.components.zbl) - (groundState.components.short + groundState.components.zbl)) * EV_TO_KCAL_MOL,
        elec: (s.components.elec - groundState.components.elec) * EV_TO_KCAL_MOL,
        disp: (s.components.disp - groundState.components.disp) * EV_TO_KCAL_MOL,
      };
    }
  }

  let mecp = null;
  let liic = null;
  if (mode === 'mecp' && statesOut.length >= 2) {
    const mA = mecpStateA && statesOut.some((s) => s.multiplicity === mecpStateA)
      ? mecpStateA : statesOut[0].multiplicity;
    const mBFallback = [...statesOut].reverse().find((s) => s.multiplicity !== mA)?.multiplicity ?? null;
    const mB = (mecpStateB && statesOut.some((s) => s.multiplicity === mecpStateB) && mecpStateB !== mA)
      ? mecpStateB : mBFallback;
    if (mB != null && mB !== mA) {
    const stAObj = statesOut.find((s) => s.multiplicity === mA);
    const stBObj = statesOut.find((s) => s.multiplicity === mB);
    const coordsA = stAObj.coordinates;
    const coordsB = kabschOnto(stBObj.coordinates, coordsA, elements);
    const interp = (a, b, t) => a.map((p, i) => [
      (1 - t) * p[0] + t * b[i][0],
      (1 - t) * p[1] + t * b[i][1],
      (1 - t) * p[2] + t * b[i][2],
    ]);

    onProgress?.({ phase: 'mecp', message: `Bracketing & optimizing Harvey MECP (${spinLabel(mA)} × ${spinLabel(mB)})…` });
    const evA = makeEval(charge, mA);
    const evB = makeEval(charge, mB);
    try {
      // Fast 1D crossing bracket along R(t) = (1 - t) R_A + t R_B (including symmetric Marcus inverted extrapolations t < 0 and t > 1.7)
      const probeTs = [0.0, 0.35, 0.70, 1.0, 1.35, 1.70];
      const probeGaps = [];
      for (const t of probeTs) {
        checkCancel();
        const xt = flatten(interp(coordsA, coordsB, t));
        const [rA, rB] = [await evA(xt), await evB(xt)];
        probeGaps.push(rA.energy - rB.energy);
      }
      const sameSign = (arr) => arr.every((g) => g > 0) || arr.every((g) => g < 0);
      if (sameSign(probeGaps)) {
        if (Math.abs(probeGaps[0]) < Math.abs(probeGaps.at(-1))) {
          for (const t of [-0.35, -0.70, -1.05]) {
            checkCancel();
            const xt = flatten(interp(coordsA, coordsB, t));
            const [rA, rB] = [await evA(xt), await evB(xt)];
            const g = rA.energy - rB.energy;
            const crossed = g * probeGaps[0] <= 0;
            probeTs.unshift(t);
            probeGaps.unshift(g);
            if (crossed) break;
          }
        } else if (Math.abs(probeGaps.at(-1)) < Math.abs(probeGaps[0])) {
          for (const t of [2.05, 2.40, 2.75]) {
            checkCancel();
            const xt = flatten(interp(coordsA, coordsB, t));
            const [rA, rB] = [await evA(xt), await evB(xt)];
            const g = rA.energy - rB.energy;
            const crossed = g * probeGaps.at(-1) <= 0;
            probeTs.push(t);
            probeGaps.push(g);
            if (crossed) break;
          }
        }
      }
      let tInit = 0.5;
      let bracketFound = false;
      for (let k = 0; k < probeTs.length - 1; k++) {
        if (probeGaps[k] * probeGaps[k + 1] <= 0) {
          const frac = Math.abs(probeGaps[k]) / Math.max(1e-12, Math.abs(probeGaps[k]) + Math.abs(probeGaps[k + 1]));
          tInit = probeTs[k] + frac * (probeTs[k + 1] - probeTs[k]);
          bracketFound = true;
          break;
        }
      }
      if (!bracketFound) {
        let bestK = 0;
        for (let k = 1; k < probeGaps.length; k++) {
          if (Math.abs(probeGaps[k]) < Math.abs(probeGaps[bestK])) bestK = k;
        }
        tInit = probeTs[bestK];
      }
      const startCoords = interp(coordsA, coordsB, tInit);

      mecp = await optimizeHarveyMecp(evA, evB, startCoords, {
        maxSteps: 110,
        eTol: 1e-4,
        gTol: 0.015,
        onProgress,
        checkCancel,
      });
      mecp.bracketFound = bracketFound;
      mecp.multA = mA;
      mecp.multB = mB;
      mecp.labelA = spinLabel(mA);
      mecp.labelB = spinLabel(mB);
      mecp.metalLigand = computeMetalLigandStats(elements, mecp.coordinates);

      // Classify crossing regime via scalar projection of (MECP - A_min) onto (B_min - A_min):
      //   0 <= tProj <= 1: Normal crossing regime (A_min -> MECP -> B_min)
      //   tProj > 1:       Marcus inverted regime beyond B_min (A_min -> B_min -> MECP -> past MECP)
      //   tProj < 0:       Marcus inverted regime before A_min (past MECP -> MECP -> A_min -> B_min)
      onProgress?.({ phase: 'liic', message: 'Computing monotonic diabatic crossing curve…' });
      const mecpAligned = kabschOnto(mecp.coordinates, coordsA, elements);
      const bAligned = kabschOnto(coordsB, coordsA, elements);
      let numProj = 0, denProj = 0;
      for (let i = 0; i < elements.length; i++) {
        for (let k = 0; k < 3; k++) {
          const dab = bAligned[i][k] - coordsA[i][k];
          const dam = mecpAligned[i][k] - coordsA[i][k];
          numProj += dam * dab;
          denProj += dab * dab;
        }
      }
      const tProj = denProj > 1e-8 ? numProj / denProj : 0.5;
      const regime = tProj > 1.03 ? 'inverted-high' : tProj < -0.03 ? 'inverted-low' : 'normal';
      mecp.regime = regime;
      mecp.tProj = tProj;

      // Build 15-point monotonically ordered LIIC path so the coordinate never folds back on itself
      const nPts = 15;
      let minAIndex = 0, minBIndex = nPts - 1, mecpIndex = 7;
      const frames = [];
      if (regime === 'normal') {
        minAIndex = 0; mecpIndex = 7; minBIndex = 14;
        for (let k = 0; k < nPts; k++) {
          frames.push(k <= mecpIndex
            ? interp(coordsA, mecpAligned, k / mecpIndex)
            : interp(mecpAligned, bAligned, (k - mecpIndex) / (minBIndex - mecpIndex)));
        }
      } else if (regime === 'inverted-high') {
        // Monotonic expansion: A_min (0) -> B_min (8) -> MECP (12) -> slight overshoot (14) to show true crossing!
        minAIndex = 0; minBIndex = 8; mecpIndex = 12;
        const pastMecp = interp(bAligned, mecpAligned, 1.32);
        for (let k = 0; k < nPts; k++) {
          if (k <= minBIndex) frames.push(interp(coordsA, bAligned, k / minBIndex));
          else if (k <= mecpIndex) frames.push(interp(bAligned, mecpAligned, (k - minBIndex) / (mecpIndex - minBIndex)));
          else frames.push(interp(mecpAligned, pastMecp, (k - mecpIndex) / (nPts - 1 - mecpIndex)));
        }
      } else {
        // Monotonic path: slight overshoot (0) -> MECP (2) -> A_min (6) -> B_min (14)
        mecpIndex = 2; minAIndex = 6; minBIndex = 14;
        const pastMecp = interp(coordsA, mecpAligned, 1.32);
        for (let k = 0; k < nPts; k++) {
          if (k <= mecpIndex) frames.push(interp(pastMecp, mecpAligned, k / mecpIndex));
          else if (k <= minAIndex) frames.push(interp(mecpAligned, coordsA, (k - mecpIndex) / (minAIndex - mecpIndex)));
          else frames.push(interp(coordsA, bAligned, (k - minAIndex) / (minBIndex - minAIndex)));
        }
      }

      const lambdas = [];
      const metalLigand_A = [];
      const eA_eV = [];
      const eB_eV = [];
      for (let k = 0; k < nPts; k++) {
        checkCancel();
        const pt = frames[k];
        const xk = flatten(pt);
        const [rA, rB] = [await evA(xk), await evB(xk)];
        lambdas.push(k / (nPts - 1));
        const ml = computeMetalLigandStats(elements, pt);
        metalLigand_A.push(ml ? ml.mean_A : NaN);
        eA_eV.push(rA.energy);
        eB_eV.push(rB.energy);
      }
      // Use physical M-L bond length (Å) as x-axis when strictly monotonic; else normalized λ
      const allMlFinite = metalLigand_A.every(Number.isFinite);
      const mlMonoInc = allMlFinite && metalLigand_A.every((v, i) => i === 0 || v > metalLigand_A[i - 1] + 1e-4);
      const mlMonoDec = allMlFinite && metalLigand_A.every((v, i) => i === 0 || v < metalLigand_A[i - 1] - 1e-4);
      const useMetalX = mlMonoInc || mlMonoDec;
      const xVals = useMetalX ? metalLigand_A : lambdas;
      const refE = Math.min(stAObj.eAdiab_eV, stBObj.eAdiab_eV);
      liic = {
        multA: mA,
        multB: mB,
        labelA: spinLabel(mA),
        labelB: spinLabel(mB),
        regime,
        tProj,
        minAIndex,
        minBIndex,
        mecpIndex,
        lambdas,
        xVals,
        useMetalX,
        metalElement: mecp.metalLigand?.metalElement ?? null,
        metalLigand_A: allMlFinite ? metalLigand_A : null,
        frames,
        eA_eV,
        eB_eV,
        eA_kcal: eA_eV.map((e) => (e - refE) * EV_TO_KCAL_MOL),
        eB_kcal: eB_eV.map((e) => (e - refE) * EV_TO_KCAL_MOL),
        barrierFromA_kcal: (mecp.eMecp_eV - stAObj.eAdiab_eV) * EV_TO_KCAL_MOL,
        barrierFromB_kcal: (mecp.eMecp_eV - stBObj.eAdiab_eV) * EV_TO_KCAL_MOL,
      };
    } finally {
      await evA.free().catch(() => {});
      await evB.free().catch(() => {});
    }
    }
  }

  const elapsed_s = ((typeof performance !== 'undefined' ? performance.now() : Date.now()) - started) / 1000;
  return {
    mode,
    elements,
    charge,
    model,
    states: statesOut,
    groundMultiplicity: groundState.multiplicity,
    mecp,
    liic,
    elapsed_s,
  };
}

export function exportMecpXyz(elecResult) {
  const { elements, charge, mecp } = elecResult;
  if (!mecp) return '';
  const comment = `SO3LR Harvey MECP charge=${charge} states=${mecp.multA}/${mecp.multB} dE_eV=${mecp.dE_eV.toExponential(3)} gMax_eV_A=${mecp.gMax_eV_A.toFixed(5)}`;
  const rows = elements.map((el, i) => `${el} ${mecp.coordinates[i].map((v) => v.toFixed(6)).join(' ')}`);
  return `${elements.length}\n${comment}\n${rows.join('\n')}\n`;
}
