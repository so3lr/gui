// Shared Boltzmann statistics and multi-conformer export formatters (.extxyz, .sdf, .csv).
// Kept pure and lightweight so both conformers.mjs, analysis.mjs, and offline HTML reports (share.mjs)
// use a single source of truth.
import { covalentRadii, isCovalentBond } from './atomic-data.mjs';

const R_KCAL_MOL_K = 0.00198720425864083;
const R_CAL_MOL_K = 1.98720425864083;
const finiteOr = (v, fb) => (v !== null && v !== undefined && v !== '' && Number.isFinite(Number(v))) ? Number(v) : fb;

function covalentBonds(elements, coords) {
  const n = elements.length;
  const rad = elements.map((el) => covalentRadii[el] ?? 0.88);
  const bonds = [];
  for (let u = 0; u < n; u++) {
    const pu = coords[u], ru = rad[u], eu = elements[u];
    for (let v = u + 1; v < n; v++) {
      const pv = coords[v];
      const dx = pu[0] - pv[0], dy = pu[1] - pv[1], dz = pu[2] - pv[2];
      if (isCovalentBond(eu, elements[v], dx * dx + dy * dy + dz * dz, ru, rad[v])) {
        bonds.push([u + 1, v + 1, 1]);
      }
    }
  }
  return bonds;
}

// ---- Exact Boltzmann Statistical Mechanics ----
export function computeBoltzmannStats(conformers, temperatureK = 298.15) {
  const T = Math.max(10, Math.min(2000, finiteOr(temperatureK, 298.15)));
  if (!conformers?.length) {
    return {
      temperatureK: T,
      Z: 0,
      weights: [],
      S_conf_cal_mol_K: 0,
      TS_conf_kcal_mol: 0,
      n_eff: 0,
      avg_energy_kcal: 0,
      avg_dipole_debye: null,
      avg_imhb: 0,
      avg_rmsd_to_global: 0,
      component_spread: null,
    };
  }
  const RT = R_KCAL_MOL_K * T;
  const minRel = Math.min(...conformers.map((c) => Number.isFinite(c.rel_kcal_mol) ? c.rel_kcal_mol : 0));
  const rawW = conformers.map((c) => {
    const dE = (Number.isFinite(c.rel_kcal_mol) ? c.rel_kcal_mol : 0) - minRel;
    return Math.exp(-dE / RT);
  });
  const Z = rawW.reduce((s, w) => s + w, 0) || 1;
  const weights = rawW.map((w) => w / Z);

  let entropyTerm = 0;
  let avgE = 0;
  let avgDip = 0, hasDip = false;
  let avgImhb = 0;
  let avgRmsd = 0;

  for (let i = 0; i < conformers.length; i++) {
    const p = weights[i];
    const c = conformers[i];
    if (p > 1e-15) entropyTerm -= p * Math.log(p);
    avgE += p * (c.rel_kcal_mol ?? 0);
    if (Number.isFinite(c.dipole_mag)) { avgDip += p * c.dipole_mag; hasDip = true; }
    avgImhb += p * (c.imhb_count ?? 0);
    avgRmsd += p * (c.rmsd_to_global ?? 0);
  }

  const S_conf_cal_mol_K = Math.max(0, R_CAL_MOL_K * entropyTerm);
  const TS_conf_kcal_mol = (T * S_conf_cal_mol_K) / 1000;
  const n_eff = Math.exp(Math.max(0, entropyTerm));

  let component_spread = null;
  if (conformers.every((c) => c.rel_components_kcal)) {
    component_spread = {};
    for (const term of ['short', 'zbl', 'elec', 'disp']) {
      let lo = Infinity, hi = -Infinity, bAvg = 0;
      for (let i = 0; i < conformers.length; i++) {
        const val = conformers[i].rel_components_kcal[term];
        if (val < lo) lo = val;
        if (val > hi) hi = val;
        bAvg += weights[i] * val;
      }
      component_spread[term] = { min: lo, max: hi, span: hi - lo, boltzmannAvg: bAvg };
    }
  }

  return {
    temperatureK: T,
    Z,
    weights,
    S_conf_cal_mol_K,
    TS_conf_kcal_mol,
    n_eff,
    avg_energy_kcal: avgE,
    avg_dipole_debye: hasDip ? avgDip : null,
    avg_imhb: avgImhb,
    avg_rmsd_to_global: avgRmsd,
    component_spread,
  };
}

// ---- Multi-Conformer Export Formatters (.extxyz, .sdf, .csv) ----
export function formatConformersExtxyz(structure, confData, temperatureK = null) {
  const items = confData?.items ?? [];
  const stats = temperatureK ? computeBoltzmannStats(items, temperatureK) : confData?.stats;
  const lines = [];
  for (let i = 0; i < items.length; i++) {
    const c = items[i];
    const els = c.elements ?? structure.elements;
    const coords = c.coordinates;
    const q = c.partial_charges;
    const props = 'Properties=species:S:1:pos:R:3' + (q ? ':partial_charges:R:1' : '');
    const meta = [
      props,
      'pbc="F F F"',
      `charge=${c.charge ?? structure.charge ?? 0}`,
      `conformer_rank=${c.rank}`,
      `energy=${c.energy.toFixed(8)}`,
      `rel_kcal_mol=${c.rel_kcal_mol.toFixed(4)}`,
      `boltzmann_weight=${(stats?.weights?.[i] ?? c.weight ?? 0).toFixed(6)}`,
      `temperature_K=${(stats?.temperatureK ?? confData.temperatureK ?? 298.15).toFixed(2)}`,
    ];
    if (Number.isFinite(c.rmsd_to_global)) meta.push(`rmsd_to_global_A=${c.rmsd_to_global.toFixed(4)}`);
    if (Number.isFinite(c.dipole_mag)) meta.push(`dipole_debye=${c.dipole_mag.toFixed(4)}`);
    if (Number.isFinite(c.imhb_count)) meta.push(`imhb_count=${c.imhb_count}`);
    if (c.smiles) meta.push(`smiles=${JSON.stringify(c.smiles)}`);
    lines.push(String(els.length), meta.join(' '));
    for (let a = 0; a < els.length; a++) {
      lines.push([els[a], ...coords[a].map((v) => v.toFixed(6)), ...(q ? [q[a].toFixed(6)] : [])].join(' '));
    }
  }
  return lines.join('\n') + '\n';
}

export function formatConformersSdf(structure, confData, temperatureK = null) {
  const items = confData?.items ?? [];
  const stats = temperatureK ? computeBoltzmannStats(items, temperatureK) : confData?.stats;
  const padL = (s, w) => String(s).padStart(w, ' ');
  const padR = (s, w) => String(s).padEnd(w, ' ');
  const blocks = [];

  for (let i = 0; i < items.length; i++) {
    const c = items[i];
    const els = c.elements ?? structure.elements;
    const coords = c.coordinates;
    const n = els.length;
    const bonds = covalentBonds(els, coords);
    const title = c.label ?? `${structure.name || 'molecule'}_conf_${c.rank}`;
    const out = [
      title.slice(0, 78),
      '  SO3LR-GUI WebGPU Conformer Engine',
      '',
      `${padL(n, 3)}${padL(bonds.length, 3)}  0  0  0  0  0  0  0  0999 V2000`,
    ];
    for (let a = 0; a < n; a++) {
      const [x, y, z] = coords[a];
      out.push(`${padL(x.toFixed(4), 10)}${padL(y.toFixed(4), 10)}${padL(z.toFixed(4), 10)} ${padR(els[a], 3)} 0  0  0  0  0  0  0  0  0  0  0  0`);
    }
    for (const [u, v, ord] of bonds) {
      out.push(`${padL(u, 3)}${padL(v, 3)}${padL(ord, 3)}  0  0  0  0`);
    }
    out.push('M  END');
    const prop = (name, val) => { out.push(`>  <${name}>`, String(val), ''); };
    prop('CONFORMER_RANK', c.rank);
    prop('SO3LR_ENERGY_EV', c.energy.toFixed(8));
    prop('REL_ENERGY_KCAL_MOL', c.rel_kcal_mol.toFixed(4));
    prop('BOLTZMANN_WEIGHT', (stats?.weights?.[i] ?? c.weight ?? 0).toFixed(6));
    prop('TEMPERATURE_K', (stats?.temperatureK ?? confData.temperatureK ?? 298.15).toFixed(2));
    if (Number.isFinite(c.rmsd_to_global)) prop('RMSD_TO_GLOBAL_A', c.rmsd_to_global.toFixed(4));
    if (Number.isFinite(c.rmsd_to_ref)) prop('RMSD_TO_POSE0_A', c.rmsd_to_ref.toFixed(4));
    if (Number.isFinite(c.dipole_mag)) prop('DIPOLE_DEBYE', c.dipole_mag.toFixed(4));
    if (Number.isFinite(c.imhb_count)) prop('IMHB_COUNT', c.imhb_count);
    if (c.smiles) prop('SMILES', c.smiles);
    out.push('$$$$');
    blocks.push(out.join('\n'));
  }
  return blocks.join('\n') + '\n';
}

export function formatConformersCsv(confData, statsOverride = null) {
  const items = confData?.items ?? [];
  const stats = statsOverride ?? confData?.stats;
  const isTautomer = confData?.mode === 'tautomer';
  const header = isTautomer
    ? 'rank,smiles,energy_eV,rel_kcal_mol,boltzmann_pct,dipole_D,imhb,dE_SR_kcal,dE_ZBL_kcal,dE_elec_kcal,dE_disp_kcal'
    : 'rank,tag,energy_eV,rel_kcal_mol,boltzmann_pct,rmsd_global_A,rmsd_pose0_A,dipole_D,imhb,degeneracy,dE_SR_kcal,dE_ZBL_kcal,dE_elec_kcal,dE_disp_kcal';
  const rows = [header];
  for (let i = 0; i < items.length; i++) {
    const c = items[i];
    const pct = ((stats?.weights?.[i] ?? c.weight ?? 0) * 100).toFixed(2);
    const rc = c.rel_components_kcal;
    const compCols = rc
      ? [rc.short.toFixed(3), rc.zbl.toFixed(3), rc.elec.toFixed(3), rc.disp.toFixed(3)]
      : ['', '', '', ''];
    if (isTautomer) {
      rows.push([
        c.rank,
        JSON.stringify(c.smiles || c.label || ''),
        c.energy.toFixed(6),
        c.rel_kcal_mol.toFixed(3),
        pct,
        Number.isFinite(c.dipole_mag) ? c.dipole_mag.toFixed(3) : '',
        c.imhb_count ?? '',
        ...compCols,
      ].join(','));
    } else {
      const tag = c.rank === 1 ? (c.isLocalMin ? 'Global+Local Min' : 'Global Min') : (c.isLocalMin ? 'Local Min' : `#${c.rank}`);
      rows.push([
        c.rank,
        tag,
        c.energy.toFixed(6),
        c.rel_kcal_mol.toFixed(3),
        pct,
        Number.isFinite(c.rmsd_to_global) ? c.rmsd_to_global.toFixed(3) : '',
        Number.isFinite(c.rmsd_to_ref) ? c.rmsd_to_ref.toFixed(3) : '',
        Number.isFinite(c.dipole_mag) ? c.dipole_mag.toFixed(3) : '',
        c.imhb_count ?? '',
        c.degeneracy ?? 1,
        ...compCols,
      ].join(','));
    }
  }
  return rows.join('\n') + '\n';
}
