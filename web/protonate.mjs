// Universal mmCIF & PDB parser (RFD4-Proteina, AlphaFold 3, Boltz-2, RCSB PDB),
// pure-JS pH 7.4 protein & ligand protonator, active-site pocket cropper, and
// constrained H-only SO3LR relaxation helper.
import {
  symbols,
  covalentRadii,
  isCovalentBond,
  defaultMultiplicity,
  electronCount,
  hillFormula as computeHillFormula,
} from './atomic-data.mjs';
import { EV_TO_KCAL_MOL } from './pes-scan.mjs';

const SUPPORTED_SET = new Set(symbols.slice(1));
const RAD = Math.PI / 180;
const DEG = 180 / Math.PI;

// ---- 3D Vector Helpers ----
const vAdd = (a, b) => [a[0] + b[0], a[1] + b[1], a[2] + b[2]];
const vSub = (a, b) => [a[0] - b[0], a[1] - b[1], a[2] - b[2]];
const vScale = (a, s) => [a[0] * s, a[1] * s, a[2] * s];
const vDot = (a, b) => a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
const vCross = (a, b) => [
  a[1] * b[2] - a[2] * b[1],
  a[2] * b[0] - a[0] * b[2],
  a[0] * b[1] - a[1] * b[0],
];
const vLen = (a) => Math.hypot(a[0], a[1], a[2]);
const vDist2 = (a, b) => {
  const dx = a[0] - b[0], dy = a[1] - b[1], dz = a[2] - b[2];
  return dx * dx + dy * dy + dz * dz;
};
const vDist = (a, b) => Math.sqrt(vDist2(a, b));
function vUnit(a) {
  const l = vLen(a);
  if (l < 1e-12) return [1, 0, 0];
  return [a[0] / l, a[1] / l, a[2] / l];
}
function orthogonalUnit(u) {
  const ref = Math.abs(u[0]) < 0.85 ? [1, 0, 0] : [0, 1, 0];
  return vUnit(vCross(u, ref));
}
function rotateAroundAxis(vec, axisUnit, angleRad) {
  const c = Math.cos(angleRad), s = Math.sin(angleRad);
  const uxv = vCross(axisUnit, vec);
  const udv = vDot(axisUnit, vec);
  return [
    vec[0] * c + uxv[0] * s + axisUnit[0] * udv * (1 - c),
    vec[1] * c + uxv[1] * s + axisUnit[1] * udv * (1 - c),
    vec[2] * c + uxv[2] * s + axisUnit[2] * udv * (1 - c),
  ];
}

// ---- Biomolecular Dictionaries ----
export const STANDARD_AA = new Set([
  'ALA', 'ARG', 'ASN', 'ASP', 'CYS', 'GLN', 'GLU', 'GLY', 'HIS', 'ILE',
  'LEU', 'LYS', 'MET', 'PHE', 'PRO', 'SER', 'THR', 'TRP', 'TYR', 'VAL',
]);

const AA_ALIASES = {
  HID: 'HIS', HIE: 'HIS', HIP: 'HIS', HSD: 'HIS', HSE: 'HIS', HSP: 'HIS',
  CYX: 'CYS', CYM: 'CYS', ASH: 'ASP', GLH: 'GLU', LYN: 'LYS',
  MSE: 'MET', SEC: 'CYS',
};

const NONSTANDARD_AA = new Set([
  'KCX', 'SEP', 'TPO', 'PTR', 'CSO', 'HYP', 'MLY', 'M3L', 'ALY', 'PCA', 'ORN', 'DAB', 'NLE', 'AIB',
]);

const CAP_RESNAMES = new Set(['ACE', 'NME', 'NMA']);
const WATER_RESNAMES = new Set(['HOH', 'WAT', 'DOD', 'H2O', 'SOL', 'TIP3', 'TIP', 'SPC', 'OH2']);
const METAL_ELEMENTS = new Set(['Zn', 'Fe', 'Cu', 'Co', 'Ni', 'Mn', 'Mg', 'Ca', 'Cd', 'Hg', 'Al', 'Pt', 'Pd', 'Ru', 'Rh', 'Ir']);

const AA_1LETTER = {
  ALA: 'A', ARG: 'R', ASN: 'N', ASP: 'D', CYS: 'C',
  GLN: 'Q', GLU: 'E', GLY: 'G', HIS: 'H', ILE: 'I',
  LEU: 'L', LYS: 'K', MET: 'M', PHE: 'F', PRO: 'P',
  SER: 'S', THR: 'T', TRP: 'W', TYR: 'Y', VAL: 'V',
  KCX: 'K', SEP: 'S', TPO: 'T', PTR: 'Y', CSO: 'C',
  HYP: 'P', MLY: 'K', M3L: 'K', ALY: 'K', PCA: 'E',
};

const ION_CHARGES = {
  NA: 1, K: 1, LI: 1, RB: 1, CS: 1,
  CL: -1, BR: -1, F: -1, IOD: -1, I: -1,
  MG: 2, CA: 2, ZN: 2, MN: 2, CO: 2, NI: 2, CU: 2, CU1: 1, CD: 2, HG: 2, BA: 2, SR: 2,
  FE: 2, FE2: 2, FE3: 3, AL: 3,
};

const ION_ELEMENTS = {
  NA: 'Na', K: 'K', LI: 'Li', RB: 'Rb', CS: 'Cs',
  CL: 'Cl', BR: 'Br', F: 'F', IOD: 'I', I: 'I',
  MG: 'Mg', CA: 'Ca', ZN: 'Zn', MN: 'Mn', CO: 'Co', NI: 'Ni', CU: 'Cu', CU1: 'Cu',
  CD: 'Cd', HG: 'Hg', BA: 'Ba', SR: 'Sr', FE: 'Fe', FE2: 'Fe', FE3: 'Fe', AL: 'Al',
};

function canonicalResName(resName) {
  const up = String(resName || '').trim().toUpperCase();
  return AA_ALIASES[up] ?? up;
}

function isProteinResName(resName) {
  const up = String(resName || '').trim().toUpperCase();
  return STANDARD_AA.has(up) || Boolean(AA_ALIASES[up]) || NONSTANDARD_AA.has(up) || CAP_RESNAMES.has(up);
}

function isWaterResName(resName) {
  const up = String(resName || '').trim().toUpperCase();
  return WATER_RESNAMES.has(up) || /^W(?::\d+)?$/.test(up);
}

function normalizeElement(rawSym, atomName = '', resName = '', isHet = false) {
  const s = String(rawSym || '').trim();
  if (s && s !== '.' && s !== '?') {
    const clean = s.replace(/[^A-Za-z]/g, '');
    if (clean === 'D') return 'H';
    if (clean.length >= 1) {
      const cand = clean[0].toUpperCase() + clean.slice(1).toLowerCase();
      if (SUPPORTED_SET.has(cand)) return cand;
      const c1 = clean[0].toUpperCase();
      if (SUPPORTED_SET.has(c1)) return c1;
    }
  }
  // Fallback inference from atom name and residue name
  const resUp = String(resName || '').trim().toUpperCase();
  if (isHet && ION_ELEMENTS[resUp]) return ION_ELEMENTS[resUp];
  const nm = String(atomName || '').trim().replace(/^[0-9]+/, '').replace(/[^A-Za-z]/g, '');
  if (!nm) return 'C';
  // For standard amino acids & caps, backbone/sidechain atom names start with C, N, O, S, H, Se
  if (isProteinResName(resUp)) {
    if (nm.toUpperCase() === 'SE') return 'Se';
    const first = nm[0].toUpperCase();
    if (first === 'D') return 'H';
    if (SUPPORTED_SET.has(first)) return first;
  }
  if (nm.length >= 2) {
    const two = nm[0].toUpperCase() + nm[1].toLowerCase();
    const commonTwo = new Set(['Cl', 'Br', 'Fe', 'Zn', 'Mg', 'Ca', 'Na', 'Mn', 'Cu', 'Co', 'Ni', 'Si', 'Se', 'Pt', 'Pd', 'Ru', 'Rh', 'Ir', 'Au', 'Ag', 'Hg', 'Al', 'Li']);
    if (commonTwo.has(two)) return two;
  }
  const one = nm[0].toUpperCase();
  if (one === 'D') return 'H';
  return SUPPORTED_SET.has(one) ? one : 'C';
}

function parseFormalChargeStr(raw) {
  const s = String(raw ?? '').trim();
  if (!s || s === '.' || s === '?') return null;
  if (/^[+-]?\d+$/.test(s)) return Number(s);
  const m = s.match(/^(\d*)([+-])$/);
  if (m) {
    const mag = m[1] ? Number(m[1]) : 1;
    return m[2] === '-' ? -mag : mag;
  }
  const m2 = s.match(/^([+-])(\d+)$/);
  if (m2) return m2[1] === '-' ? -Number(m2[2]) : Number(m2[2]);
  return null;
}

function cellVectorsFromParams(a, b, c, alphaDeg, betaDeg, gammaDeg) {
  if (!(a > 1.5 && b > 1.5 && c > 1.5)) return null;
  if (!(alphaDeg > 10 && alphaDeg < 170 && betaDeg > 10 && betaDeg < 170 && gammaDeg > 10 && gammaDeg < 170)) return null;
  const al = alphaDeg * RAD, be = betaDeg * RAD, ga = gammaDeg * RAD;
  const cosA = Math.cos(al), cosB = Math.cos(be), cosG = Math.cos(ga), sinG = Math.sin(ga);
  if (Math.abs(sinG) < 1e-6) return null;
  const ax = a, ay = 0, az = 0;
  const bx = b * cosG, by = b * sinG, bz = 0;
  const cx = c * cosB;
  const cy = (c * (cosA - cosB * cosG)) / sinG;
  const cz2 = c * c - cx * cx - cy * cy;
  if (!(cz2 > 1e-6)) return null;
  const cz = Math.sqrt(cz2);
  return [[ax, ay, az], [bx, by, bz], [cx, cy, cz]];
}

// ---- mmCIF Tokenizer & Parser ----
function tokenizeCif(text) {
  const tokens = [];
  const n = text.length;
  let i = 0;
  while (i < n) {
    const ch = text[i];
    // Whitespace
    if (ch === ' ' || ch === '\t' || ch === '\r' || ch === '\n') { i++; continue; }
    // Comment
    if (ch === '#') {
      while (i < n && text[i] !== '\n') i++;
      continue;
    }
    // Semicolon-delimited multiline string at start of line
    if (ch === ';' && (i === 0 || text[i - 1] === '\n' || text[i - 1] === '\r')) {
      i++;
      const start = i;
      while (i < n) {
        if (text[i] === ';' && (text[i - 1] === '\n' || text[i - 1] === '\r')) break;
        i++;
      }
      tokens.push(text.slice(start, i).trim());
      if (i < n && text[i] === ';') i++;
      continue;
    }
    // Quoted string ('...' or "...")
    if (ch === '\'' || ch === '"') {
      const quote = ch;
      i++;
      const start = i;
      while (i < n) {
        if (text[i] === quote && (i + 1 >= n || text[i + 1] === ' ' || text[i + 1] === '\t' || text[i + 1] === '\r' || text[i + 1] === '\n')) {
          break;
        }
        i++;
      }
      tokens.push(text.slice(start, i));
      if (i < n && text[i] === quote) i++;
      continue;
    }
    // Ordinary token
    const start = i;
    while (i < n && text[i] !== ' ' && text[i] !== '\t' && text[i] !== '\r' && text[i] !== '\n') i++;
    tokens.push(text.slice(start, i));
  }
  return tokens;
}

function parseMmCif(text) {
  const tokens = tokenizeCif(text);
  const scalars = new Map();
  const loops = new Map(); // category -> { cols: string[], rows: string[][] }
  let dataBlockName = '';
  let i = 0;
  while (i < tokens.length) {
    const tok = tokens[i];
    const low = tok.toLowerCase();
    if (low.startsWith('data_')) {
      if (!dataBlockName) dataBlockName = tok.slice(5);
      i++;
      continue;
    }
    if (low === 'loop_') {
      i++;
      const cols = [];
      while (i < tokens.length && tokens[i].startsWith('_')) {
        cols.push(tokens[i]);
        i++;
      }
      const ncols = cols.length;
      if (!ncols) continue;
      const cat = cols[0].split('.')[0].toLowerCase();
      const colNames = cols.map((c) => (c.includes('.') ? c.slice(c.indexOf('.') + 1) : c));
      const rows = [];
      while (i < tokens.length) {
        const cur = tokens[i];
        const curLow = cur.toLowerCase();
        if (curLow === 'loop_' || curLow.startsWith('data_') || curLow.startsWith('save_') || curLow === 'global_' || cur.startsWith('_')) {
          break;
        }
        if (i + ncols > tokens.length) break;
        const row = new Array(ncols);
        for (let c = 0; c < ncols; c++) row[c] = tokens[i + c];
        rows.push(row);
        i += ncols;
      }
      loops.set(cat, { cols: colNames, rows });
      continue;
    }
    if (tok.startsWith('_')) {
      if (i + 1 < tokens.length) {
        scalars.set(tok.toLowerCase(), tokens[i + 1]);
        i += 2;
      } else {
        i++;
      }
      continue;
    }
    i++;
  }

  const atomLoop = loops.get('_atom_site');
  if (!atomLoop || !atomLoop.rows.length) {
    throw new Error('No _atom_site records found in this mmCIF file.');
  }
  const colIdx = new Map(atomLoop.cols.map((c, idx) => [c, idx]));
  const getCol = (...names) => {
    for (const nm of names) {
      if (colIdx.has(nm)) return colIdx.get(nm);
    }
    return -1;
  };
  const iGroup = getCol('group_PDB');
  const iId = getCol('id');
  const iSym = getCol('type_symbol');
  const iAtomAuth = getCol('auth_atom_id');
  const iAtomLabel = getCol('label_atom_id');
  const iAlt = getCol('label_alt_id');
  const iCompAuth = getCol('auth_comp_id');
  const iCompLabel = getCol('label_comp_id');
  const iChainAuth = getCol('auth_asym_id');
  const iChainLabel = getCol('label_asym_id');
  const iSeqAuth = getCol('auth_seq_id');
  const iSeqLabel = getCol('label_seq_id');
  const iIns = getCol('pdbx_PDB_ins_code');
  const iX = getCol('Cartn_x');
  const iY = getCol('Cartn_y');
  const iZ = getCol('Cartn_z');
  const iB = getCol('B_iso_or_equiv');
  const iChg = getCol('pdbx_formal_charge');
  const iModel = getCol('pdbx_PDB_model_num');
  if (iX < 0 || iY < 0 || iZ < 0) {
    throw new Error('mmCIF _atom_site loop is missing Cartn_x/y/z coordinates.');
  }

  const pickVal = (row, a, b, fallback = '') => {
    const va = a >= 0 ? row[a] : '';
    if (va && va !== '.' && va !== '?') return va;
    const vb = b >= 0 ? row[b] : '';
    if (vb && vb !== '.' && vb !== '?') return vb;
    return fallback;
  };

  let firstModel = null;
  const rawAtoms = [];
  for (let r = 0; r < atomLoop.rows.length; r++) {
    const row = atomLoop.rows[r];
    if (iModel >= 0) {
      const m = row[iModel];
      if (m && m !== '.' && m !== '?') {
        if (firstModel === null) firstModel = m;
        else if (m !== firstModel) continue;
      }
    }
    const rawAlt = iAlt >= 0 ? row[iAlt] : '';
    const altLoc = rawAlt && rawAlt !== '.' && rawAlt !== '?' ? rawAlt : '';
    const x = Number(row[iX]), y = Number(row[iY]), z = Number(row[iZ]);
    if (!Number.isFinite(x) || !Number.isFinite(y) || !Number.isFinite(z)) continue;
    const groupPDB = (iGroup >= 0 ? row[iGroup] : 'ATOM').toUpperCase();
    const atomName = pickVal(row, iAtomAuth, iAtomLabel, 'X').trim();
    const resName = pickVal(row, iCompAuth, iCompLabel, 'UNK').trim().toUpperCase();
    const chainId = pickVal(row, iChainAuth, iChainLabel, 'A').trim();
    const seqStr = pickVal(row, iSeqAuth, iSeqLabel, '1').trim();
    const seqNum = Number.isFinite(Number(seqStr)) ? Number(seqStr) : r + 1;
    const insCode = iIns >= 0 && row[iIns] !== '.' && row[iIns] !== '?' ? row[iIns] : '';
    const isHet = groupPDB === 'HETATM';
    const element = normalizeElement(iSym >= 0 ? row[iSym] : '', atomName, resName, isHet);
    const bFactor = iB >= 0 && Number.isFinite(Number(row[iB])) ? Number(row[iB]) : null;
    const formalCharge = iChg >= 0 ? parseFormalChargeStr(row[iChg]) : null;
    const serial = iId >= 0 && Number.isFinite(Number(row[iId])) ? Number(row[iId]) : rawAtoms.length + 1;
    rawAtoms.push({
      serial, groupPDB, atomName, resName, chainId, seqId: seqNum, insCode, altLoc,
      element, coord: [x, y, z], bFactor, formalCharge,
    });
  }

  // Optional _chem_comp_bond for ligand bond orders
  const chemCompBonds = new Map(); // compId -> [{ a1, a2, order }]
  const bondLoop = loops.get('_chem_comp_bond');
  if (bondLoop) {
    const bc = new Map(bondLoop.cols.map((c, idx) => [c, idx]));
    const iComp = bc.get('comp_id') ?? -1;
    const iA1 = bc.get('atom_id_1') ?? -1;
    const iA2 = bc.get('atom_id_2') ?? -1;
    const iOrd = bc.get('value_order') ?? -1;
    const iArom = bc.get('pdbx_aromatic_flag') ?? -1;
    if (iComp >= 0 && iA1 >= 0 && iA2 >= 0) {
      for (const row of bondLoop.rows) {
        const comp = row[iComp].toUpperCase();
        const ordStr = (iOrd >= 0 ? row[iOrd] : 'SING').toUpperCase();
        const isArom = iArom >= 0 && row[iArom].toUpperCase() === 'Y';
        const order = isArom ? 1.5 : (ordStr.startsWith('TRIP') ? 3 : ordStr.startsWith('DOUB') ? 2 : ordStr.startsWith('AROM') ? 1.5 : 1);
        if (!chemCompBonds.has(comp)) chemCompBonds.set(comp, []);
        chemCompBonds.get(comp).push({ a1: row[iA1], a2: row[iA2], order, aromatic: isArom });
      }
    }
  }

  // Optional crystal cell
  const cell = cellVectorsFromParams(
    Number(scalars.get('_cell.length_a')),
    Number(scalars.get('_cell.length_b')),
    Number(scalars.get('_cell.length_c')),
    Number(scalars.get('_cell.angle_alpha')),
    Number(scalars.get('_cell.angle_beta')),
    Number(scalars.get('_cell.angle_gamma')),
  );

  return { format: 'mmcif', blockName: dataBlockName, rawAtoms: filterAltLocations(rawAtoms), conect: new Map(), chemCompBonds, cell };
}

function filterAltLocations(rawAtoms) {
  // Per residue, prefer altLoc 'A' or '1' if present; otherwise keep the first non-blank altLoc encountered.
  const resAlts = new Map();
  for (const a of rawAtoms) {
    if (!a.altLoc) continue;
    const rk = `${a.chainId}:${a.seqId}:${a.insCode}`;
    const cur = resAlts.get(rk);
    if (!cur || (cur !== 'A' && cur !== '1' && (a.altLoc === 'A' || a.altLoc === '1'))) {
      resAlts.set(rk, a.altLoc);
    }
  }
  return rawAtoms.filter((a) => !a.altLoc || a.altLoc === resAlts.get(`${a.chainId}:${a.seqId}:${a.insCode}`));
}

// ---- PDB Parser ----
function parsePdb(text) {
  const lines = text.replace(/\r\n?/g, '\n').split('\n');
  const rawAtoms = [];
  const conect = new Map();
  let cell = null;
  let sawModel = false;
  let title = '';
  for (const line of lines) {
    const rec = line.slice(0, 6).trim().toUpperCase();
    if (rec === 'TITLE' && !title) {
      title = line.slice(10).trim();
    } else if (rec === 'MODEL') {
      if (sawModel) break;
      sawModel = true;
    } else if (rec === 'ENDMDL') {
      if (rawAtoms.length) break;
    } else if (rec === 'CRYST1') {
      const a = Number(line.slice(6, 15)), b = Number(line.slice(15, 24)), c = Number(line.slice(24, 33));
      const al = Number(line.slice(33, 40)), be = Number(line.slice(40, 47)), ga = Number(line.slice(47, 54));
      cell = cellVectorsFromParams(a, b, c, al, be, ga);
    } else if (rec === 'ATOM' || rec === 'HETATM') {
      const rawAlt = (line[16] ?? ' ').trim();
      const altLoc = rawAlt && rawAlt !== '.' && rawAlt !== '?' ? rawAlt : '';
      const x = Number(line.slice(30, 38));
      const y = Number(line.slice(38, 46));
      const z = Number(line.slice(46, 54));
      if (!Number.isFinite(x) || !Number.isFinite(y) || !Number.isFinite(z)) continue;
      const serial = Number(line.slice(6, 11).trim()) || rawAtoms.length + 1;
      const atomName = line.slice(12, 16).trim();
      const resName = line.slice(17, 20).trim().toUpperCase() || 'UNK';
      const chainId = (line[21] ?? 'A').trim() || 'A';
      const seqStr = line.slice(22, 26).trim();
      const seqId = Number.isFinite(Number(seqStr)) ? Number(seqStr) : rawAtoms.length + 1;
      const insCode = (line[26] ?? '').trim();
      const bStr = line.slice(60, 66).trim();
      const bFactor = bStr && Number.isFinite(Number(bStr)) ? Number(bStr) : null;
      const elemRaw = line.slice(76, 78).trim();
      const chgRaw = line.slice(78, 80).trim();
      const isHet = rec === 'HETATM';
      const element = normalizeElement(elemRaw, atomName, resName, isHet);
      const formalCharge = parseFormalChargeStr(chgRaw);
      rawAtoms.push({
        serial, groupPDB: rec, atomName, resName, chainId, seqId, insCode, altLoc,
        element, coord: [x, y, z], bFactor, formalCharge,
      });
    } else if (rec === 'CONECT') {
      const src = Number(line.slice(6, 11).trim());
      if (!Number.isInteger(src)) continue;
      if (!conect.has(src)) conect.set(src, []);
      for (let pos = 11; pos < Math.min(line.length, 31); pos += 5) {
        const dst = Number(line.slice(pos, pos + 5).trim());
        if (Number.isInteger(dst) && dst > 0) conect.get(src).push(dst);
      }
    }
  }
  if (!rawAtoms.length) {
    throw new Error('No ATOM or HETATM records found in this PDB file.');
  }
  return { format: 'pdb', blockName: title, rawAtoms: filterAltLocations(rawAtoms), conect, chemCompBonds: new Map(), cell };
}

export function detectBiomolFormat(text, filename = '') {
  const ext = String(filename || '').toLowerCase();
  const sample = String(text || '').slice(0, 8192);
  if (/(?:^|\n)\s*(?:data_|_atom_site\.)/i.test(sample)) return 'mmcif';
  if (/(?:^|\n)(?:ATOM  |HETATM|HEADER|CRYST1|MODEL )/.test(sample)) return 'pdb';
  if (ext.endsWith('.cif') || ext.endsWith('.mmcif')) return 'mmcif';
  if (ext.endsWith('.pdb') || ext.endsWith('.ent')) return 'pdb';
  return null;
}

export function parseBiomolFile(text, filename = '') {
  if (typeof text !== 'string' || !text.trim()) {
    throw new Error('The structure file is empty.');
  }
  const fmt = detectBiomolFormat(text, filename);
  if (!fmt) {
    throw new Error('Unrecognized biomolecular structure format. Supply an mmCIF (.cif) or PDB (.pdb) file.');
  }
  const raw = fmt === 'mmcif' ? parseMmCif(text) : parsePdb(text);
  const baseName = String(filename || raw.blockName || 'Biomolecular structure')
    .replace(/\.(mmcif|cif|pdb|ent)$/i, '')
    .trim() || 'Biomolecular structure';

  // Group atoms into polymer chains, ligands, ions, and waters
  const chainMap = new Map(); // chainId -> Map(resKey -> residue)
  const ligandMap = new Map(); // key -> ligand
  const ions = [];
  const waters = [];
  const waterMap = new Map();

  let heavyAtomCount = 0;
  let hydrogenCount = 0;
  let bSum = 0, bCount = 0;

  for (const a of raw.rawAtoms) {
    if (a.element === 'H') hydrogenCount++;
    else heavyAtomCount++;
    if (Number.isFinite(a.bFactor)) { bSum += a.bFactor; bCount++; }

    const resUp = a.resName.toUpperCase();
    const resKey = `${a.seqId}:${a.insCode}`;

    if (isWaterResName(resUp) && (a.groupPDB === 'HETATM' || a.element === 'O' || a.element === 'H')) {
      const wKey = `${a.chainId}:${resKey}`;
      if (!waterMap.has(wKey)) {
        const w = { key: wKey, chainId: a.chainId, seqId: a.seqId, resName: resUp, atoms: [] };
        waterMap.set(wKey, w);
        waters.push(w);
      }
      waterMap.get(wKey).atoms.push(a);
      continue;
    }

    // Protein residue: ATOM record with standard/modified AA or cap, OR HETATM with MSE/KCX/ACE/NME
    const treatAsProtein = (a.groupPDB === 'ATOM' && isProteinResName(resUp))
      || (a.groupPDB === 'HETATM' && (resUp === 'MSE' || NONSTANDARD_AA.has(resUp) || CAP_RESNAMES.has(resUp)));

    if (treatAsProtein) {
      if (!chainMap.has(a.chainId)) chainMap.set(a.chainId, new Map());
      const rMap = chainMap.get(a.chainId);
      if (!rMap.has(resKey)) {
        rMap.set(resKey, {
          chainId: a.chainId,
          seqId: a.seqId,
          insCode: a.insCode,
          origResName: resUp,
          resName: canonicalResName(resUp),
          atoms: [],
          byName: new Map(),
          chemCompBonds: raw.chemCompBonds.get(resUp) ?? [],
          capN: false,
          capC: false,
          prevCapGeom: null,
          nextCapGeom: null,
        });
      }
      const res = rMap.get(resKey);
      // Avoid duplicate atom names inside same residue
      const nmKey = a.atomName.toUpperCase();
      if (!res.byName.has(nmKey)) {
        res.atoms.push(a);
        res.byName.set(nmKey, a);
      }
      continue;
    }

    // Single-atom ion?
    if (ION_CHARGES[resUp] !== undefined && a.groupPDB === 'HETATM') {
      const ionKey = `${a.chainId}:${resUp}:${a.seqId}`;
      ions.push({
        key: ionKey,
        chainId: a.chainId,
        resName: resUp,
        seqId: a.seqId,
        atom: a,
        formalCharge: a.formalCharge ?? ION_CHARGES[resUp],
      });
      continue;
    }

    // Non-water, non-ion HETATM (or non-standard ATOM): treat as small-molecule ligand
    const ligKey = `${a.chainId}:${resUp}:${a.seqId}${a.insCode}`;
    if (!ligandMap.has(ligKey)) {
      ligandMap.set(ligKey, {
        key: ligKey,
        chainId: a.chainId,
        resName: resUp,
        seqId: a.seqId,
        atoms: [],
        chemCompBonds: raw.chemCompBonds.get(resUp) ?? [],
      });
    }
    ligandMap.get(ligKey).atoms.push(a);
  }

  // Finalize chains & check if any single-atom "ligand" is actually an ion or single-O water
  const ligands = [];
  for (const lig of ligandMap.values()) {
    const heavyLig = lig.atoms.filter((a) => a.element !== 'H');
    if (heavyLig.length === 1 && heavyLig[0].element === 'O' && lig.atoms.every((a) => a.element === 'O' || a.element === 'H')) {
      waters.push({
        key: lig.key,
        chainId: lig.chainId,
        seqId: lig.seqId,
        resName: lig.resName,
        atoms: lig.atoms,
      });
      continue;
    }
    if (heavyLig.length === 1 && ION_CHARGES[heavyLig[0].element.toUpperCase()] !== undefined) {
      const a = heavyLig[0];
      ions.push({
        key: lig.key,
        chainId: lig.chainId,
        resName: lig.resName,
        seqId: lig.seqId,
        atom: a,
        formalCharge: a.formalCharge ?? ION_CHARGES[a.element.toUpperCase()],
      });
      continue;
    }
    // Extract CONECT subset for this ligand
    const serialToLocal = new Map(lig.atoms.map((a, idx) => [a.serial, idx]));
    const localConect = [];
    for (const [src, dsts] of raw.conect.entries()) {
      const i = serialToLocal.get(src);
      if (i == null) continue;
      for (const dst of dsts) {
        const j = serialToLocal.get(dst);
        if (j != null && j > i) localConect.push([i, j]);
      }
    }
    lig.conect = localConect;
    lig.heavyCount = heavyLig.length;
    lig.hCount = lig.atoms.length - heavyLig.length;
    ligands.push(lig);
  }

  const chains = [];
  for (const [chainId, rMap] of chainMap.entries()) {
    const residues = [...rMap.values()].sort((a, b) => (a.seqId - b.seqId) || String(a.insCode || '').localeCompare(String(b.insCode || '')));
    const seq = residues
      .filter((r) => !CAP_RESNAMES.has(r.resName))
      .map((r) => AA_1LETTER[r.resName] ?? 'X')
      .join('');
    let chainB = 0, chainBC = 0, heavyC = 0;
    for (const r of residues) {
      for (const a of r.atoms) {
        if (a.element !== 'H') heavyC++;
        if (Number.isFinite(a.bFactor)) { chainB += a.bFactor; chainBC++; }
      }
    }
    chains.push({
      chainId,
      key: `chain:${chainId}`,
      residues,
      sequence: seq,
      residueCount: residues.filter((r) => !CAP_RESNAMES.has(r.resName)).length,
      heavyCount: heavyC,
      meanBfactor: chainBC > 0 ? chainB / chainBC : null,
    });
  }

  const meanBfactor = bCount > 0 ? bSum / bCount : null;
  const looksLikePlddt = meanBfactor !== null && meanBfactor >= 50 && meanBfactor <= 100 && raw.format === 'mmcif';
  const needsProtonation = hydrogenCount === 0 || hydrogenCount < heavyAtomCount * 0.25;

  return {
    format: raw.format,
    name: baseName,
    chains,
    ligands,
    ions,
    waters,
    cell: raw.cell,
    heavyAtomCount,
    hydrogenCount,
    totalAtomCount: heavyAtomCount + hydrogenCount,
    needsProtonation,
    meanBfactor,
    looksLikePlddt,
    isCroppedPocket: false,
    pocketRadiusA: null,
  };
}

// ---- Exact Local Geometry H Placement Primitives ----
// Standard ideal covalent X–H lengths (Å)
const LEN_CH_SP3 = 1.09;
const LEN_CH_SP2 = 1.08;
const LEN_CH_SP = 1.06;
const LEN_NH = 1.01;
const LEN_OH = 0.97;
const LEN_SH = 1.34;
const LEN_PH = 1.42;

const TET_COS = 1 / Math.sqrt(3);         // cos(54.7356°) = 0.57735027
const TET_SIN = Math.sqrt(2 / 3);         // sin(54.7356°) = 0.81649658
const METHYL_AXIAL = 1 / 3;               // cos(70.5288°) = 0.33333333
const METHYL_RADIAL = Math.sqrt(8 / 9);   // sin(70.5288°) = 0.94280904
const SIN60 = Math.sqrt(3) / 2;

// Spatial grid for fast clash checks (< 0.1 ms even for 1000+ atoms)
class SpatialChecker {
  constructor(initialCoords = []) {
    this.cellSize = 2.4;
    this.grid = new Map();
    this.points = [];
    for (const p of initialCoords) this.add(p);
  }
  _key(ix, iy, iz) { return `${ix},${iy},${iz}`; }
  add(p) {
    const idx = this.points.length;
    this.points.push(p);
    const ix = Math.floor(p[0] / this.cellSize);
    const iy = Math.floor(p[1] / this.cellSize);
    const iz = Math.floor(p[2] / this.cellSize);
    const k = this._key(ix, iy, iz);
    let bucket = this.grid.get(k);
    if (!bucket) { bucket = []; this.grid.set(k, bucket); }
    bucket.push(idx);
    return idx;
  }
  // Minimum squared distance from `p` to any point EXCEPT points within `ignoreOrigin` (bonded parent)
  minDist2Excluding(p, parentCoord, parentRadius2 = 1.7 * 1.7) {
    const ix = Math.floor(p[0] / this.cellSize);
    const iy = Math.floor(p[1] / this.cellSize);
    const iz = Math.floor(p[2] / this.cellSize);
    let best2 = Infinity;
    for (let dx = -1; dx <= 1; dx++) {
      for (let dy = -1; dy <= 1; dy++) {
        for (let dz = -1; dz <= 1; dz++) {
          const bucket = this.grid.get(this._key(ix + dx, iy + dy, iz + dz));
          if (!bucket) continue;
          for (let b = 0; b < bucket.length; b++) {
            const q = this.points[bucket[b]];
            if (parentCoord && vDist2(q, parentCoord) < 0.01) continue;
            // Ignore sibling hydrogens or atoms directly bonded to parent that are very close to parent
            if (parentCoord && vDist2(q, parentCoord) < parentRadius2 && vDist2(p, q) > 0.72 * 0.72) {
              // Still penalize severe H-H overlap (< 0.72 Å), allow normal geminal ~1.75 Å / vicinal ~2.1 Å
            }
            const d2 = vDist2(p, q);
            if (d2 < best2) best2 = d2;
          }
        }
      }
    }
    return best2;
  }
  // Strict minimum distance to any point not equal to `parentCoord`
  minDistExcludingParent(p, parentCoord) {
    const ix = Math.floor(p[0] / this.cellSize);
    const iy = Math.floor(p[1] / this.cellSize);
    const iz = Math.floor(p[2] / this.cellSize);
    let best2 = Infinity;
    for (let dx = -1; dx <= 1; dx++) {
      for (let dy = -1; dy <= 1; dy++) {
        for (let dz = -1; dz <= 1; dz++) {
          const bucket = this.grid.get(this._key(ix + dx, iy + dy, iz + dz));
          if (!bucket) continue;
          for (let b = 0; b < bucket.length; b++) {
            const q = this.points[bucket[b]];
            if (parentCoord && vDist2(q, parentCoord) < 0.04) continue;
            const d2 = vDist2(p, q);
            if (d2 < best2) best2 = d2;
          }
        }
      }
    }
    return Math.sqrt(best2);
  }
}

// Primitive A: Planar trigonal 1 H (amide N-H, aromatic C-H, C=CH)
function placeTrigonalH(center, n1, n2, bondLen) {
  const u1 = vUnit(vSub(n1, center));
  const u2 = vUnit(vSub(n2, center));
  const sum = vAdd(u1, u2);
  const dir = vLen(sum) > 1e-6 ? vUnit(vScale(sum, -1)) : orthogonalUnit(u1);
  return vAdd(center, vScale(dir, bondLen));
}

// Primitive B: Planar sp2 2 H (-CONH2, guanidinium -NH2, =CH2)
function placeSp2PairH(center, bonded, planeRef, bondLen) {
  const u = vUnit(vSub(center, bonded));
  let v;
  if (planeRef) {
    const r = vSub(planeRef, bonded);
    const proj = vSub(r, vScale(u, vDot(r, u)));
    v = vLen(proj) > 1e-5 ? vUnit(proj) : orthogonalUnit(u);
  } else {
    v = orthogonalUnit(u);
  }
  const d1 = vAdd(vScale(u, 0.5), vScale(v, SIN60));
  const d2 = vAdd(vScale(u, 0.5), vScale(v, -SIN60));
  return [
    vAdd(center, vScale(d1, bondLen)),
    vAdd(center, vScale(d2, bondLen)),
  ];
}

// Primitive C: Tetrahedral sp3 1 H with 3 heavy neighbors (exact L-CA-H chirality!)
function placeSp3OneH(center, n1, n2, n3, bondLen) {
  const u1 = vUnit(vSub(n1, center));
  const u2 = vUnit(vSub(n2, center));
  const u3 = vUnit(vSub(n3, center));
  const sum = vAdd(vAdd(u1, u2), u3);
  const dir = vLen(sum) > 1e-5 ? vUnit(vScale(sum, -1)) : vUnit(vCross(u1, u2));
  return vAdd(center, vScale(dir, bondLen));
}

// Fallback L-amino-acid CA-H when CB is missing: guarantees (N-CA)x(C-CA).(HA-CA) < 0
function placeLAlphaHWithoutCB(ca, nCoord, cCoord, bondLen = LEN_CH_SP3) {
  const uN = vUnit(vSub(nCoord, ca));
  const uC = vUnit(vSub(cCoord, ca));
  const bisect = vUnit(vScale(vAdd(uN, uC), -1));
  const normal = vUnit(vCross(uN, uC)); // (N-CA)x(C-CA) points toward L-CB (+) and away from L-HA (-)
  const dir = vAdd(vScale(bisect, TET_COS), vScale(normal, -TET_SIN));
  return vAdd(ca, vScale(vUnit(dir), bondLen));
}

// Primitive D: Tetrahedral sp3 2 H (-CH2-, N-term PRO -NH2+-) with clash-avoiding fallback for distorted RFD4 bonds
function placeSp3TwoH(center, n1, n2, bondLen, checker = null) {
  const u1 = vUnit(vSub(n1, center));
  const u2 = vUnit(vSub(n2, center));
  const sum = vAdd(u1, u2);
  const bisect = vLen(sum) > 1e-5 ? vUnit(vScale(sum, -1)) : orthogonalUnit(u1);
  const cr = vCross(u1, u2);
  const perp = vLen(cr) > 1e-5 ? vUnit(cr) : orthogonalUnit(bisect);
  const pairFrom = (bAxis, pAxis) => [
    vAdd(center, vScale(vUnit(vAdd(vScale(bAxis, TET_COS), vScale(pAxis, TET_SIN))), bondLen)),
    vAdd(center, vScale(vUnit(vAdd(vScale(bAxis, TET_COS), vScale(pAxis, -TET_SIN))), bondLen)),
  ];
  const base = pairFrom(bisect, perp);
  if (!checker) return base;
  const minD0 = Math.min(
    checker.minDistExcludingParent(base[0], center),
    checker.minDistExcludingParent(base[1], center),
  );
  if (minD0 >= 1.25) return base;
  // Gently twist the CH2 plane if a compressed heavy bond causes an H..H or H..heavy clash
  let best = base;
  let bestMin = minD0;
  const rockAxis = vUnit(vSub(u2, u1));
  for (const twistDeg of [0, 15, -15, 30, -30, 45, -45, 60, -60]) {
    const pRot = twistDeg === 0 ? perp : rotateAroundAxis(perp, bisect, twistDeg * RAD);
    for (const rockDeg of [0, 12, -12, 24, -24]) {
      const bRot = rockDeg === 0 ? bisect : rotateAroundAxis(bisect, rockAxis, rockDeg * RAD);
      const pCur = rockDeg === 0 ? pRot : rotateAroundAxis(pRot, rockAxis, rockDeg * RAD);
      const cand = pairFrom(bRot, pCur);
      const md = Math.min(
        checker.minDistExcludingParent(cand[0], center),
        checker.minDistExcludingParent(cand[1], center),
      );
      if (md > bestMin + 1e-3) {
        bestMin = md;
        best = cand;
      }
    }
  }
  return best;
}

// Clash-free, metal-avoiding, H-bond-aware water H2O placement (O-H = 0.96 Å, H-O-H = 104.5°)
function placeWaterHydrogens(oCoord, checker, acceptors = [], metalCoords = []) {
  const LEN_W = 0.96;
  const COS_W = Math.cos(104.5 * RAD);
  const SIN_W = Math.sin(104.5 * RAD);
  const GOLDEN = Math.PI * (3 - Math.sqrt(5));
  const nearbyMetals = metalCoords.filter((m) => vDist2(oCoord, m) < 4.2 * 4.2);
  const nearbyAcceptors = acceptors.filter((acc) => {
    const d2 = vDist2(oCoord, acc);
    return d2 >= 2.3 * 2.3 && d2 <= 3.6 * 3.6;
  });

  let best = [
    vAdd(oCoord, [LEN_W, 0, 0]),
    vAdd(oCoord, [LEN_W * COS_W, LEN_W * SIN_W, 0]),
  ];
  let bestScore = -Infinity;

  const M = 64;
  for (let k = 0; k < M; k++) {
    const y = 1 - (2 * (k + 0.5)) / M;
    const r = Math.sqrt(Math.max(0, 1 - y * y));
    const th = k * GOLDEN;
    const u1 = [Math.cos(th) * r, y, Math.sin(th) * r];
    const v = orthogonalUnit(u1);
    const w = vUnit(vCross(u1, v));
    const h1 = vAdd(oCoord, vScale(u1, LEN_W));
    const d1 = checker ? checker.minDistExcludingParent(h1, oCoord) : 2.5;
    if (d1 < 0.85) continue;

    for (let m = 0; m < 12; m++) {
      const phi = (m * 2 * Math.PI) / 12;
      const radial = vAdd(vScale(v, Math.cos(phi)), vScale(w, Math.sin(phi)));
      const u2 = vAdd(vScale(u1, COS_W), vScale(radial, SIN_W));
      const h2 = vAdd(oCoord, vScale(u2, LEN_W));
      const d2 = checker ? checker.minDistExcludingParent(h2, oCoord) : 2.5;
      const minD = Math.min(d1, d2);
      let score = Math.min(d1, 2.3) * 2.5 + Math.min(d2, 2.3) * 2.5 + Math.min(minD, 1.9) * 6.0;
      if (minD < 1.50) score -= (1.50 - minD) * 45.0;

      // Orient water H away from metal cations (Zn2+) so oxygen lone pairs coordinate the metal
      for (let mi = 0; mi < nearbyMetals.length; mi++) {
        const mc = nearbyMetals[mi];
        const dm1 = vDist(h1, mc);
        const dm2 = vDist(h2, mc);
        score += 0.9 * (Math.min(dm1, 3.4) + Math.min(dm2, 3.4));
        if (dm1 < 2.2) score -= (2.2 - dm1) * 18.0;
        if (dm2 < 2.2) score -= (2.2 - dm2) * 18.0;
      }

      // Bonus for clean H-bonds toward nearby O/N acceptors
      for (let ai = 0; ai < nearbyAcceptors.length; ai++) {
        const acc = nearbyAcceptors[ai];
        for (const [h, u] of [[h1, u1], [h2, u2]]) {
          const ha = vDist(h, acc);
          if (ha >= 1.55 && ha <= 2.55) {
            const cosA = vDot(u, vUnit(vSub(acc, h)));
            if (cosA > 0.35) score += 1.0 * cosA * Math.exp(-Math.abs(ha - 1.95));
          }
        }
      }

      if (score > bestScore) {
        bestScore = score;
        best = [h1, h2];
      }
    }
  }
  return best;
}

// Primitive E: Tetrahedral sp3 3 H (-CH3, -NH3+) staggered with clash avoidance
function placeSp3ThreeH(center, bonded, staggerRef, bondLen, checker) {
  const u = vUnit(vSub(center, bonded));
  let w;
  if (staggerRef) {
    const r = vSub(staggerRef, bonded);
    const proj = vSub(r, vScale(u, vDot(r, u)));
    w = vLen(proj) > 1e-5 ? vUnit(proj) : orthogonalUnit(u);
  } else {
    w = orthogonalUnit(u);
  }
  const v = vUnit(vCross(u, w));
  const buildTriad = (phi0) => {
    const out = [];
    for (let k = 0; k < 3; k++) {
      const ang = phi0 + (k * 2 * Math.PI) / 3;
      const radial = vAdd(vScale(w, Math.cos(ang)), vScale(v, Math.sin(ang)));
      const dir = vAdd(vScale(u, METHYL_AXIAL), vScale(radial, METHYL_RADIAL));
      out.push(vAdd(center, vScale(dir, bondLen)));
    }
    return out;
  };
  // Staggered starts at phi0 = Math.PI (one H trans to staggerRef)
  let best = buildTriad(Math.PI);
  if (!checker) return best;
  let bestScore = -Infinity;
  // Test staggered (180°), then 30° increments if there is any close contact
  const phases = [Math.PI, Math.PI + Math.PI / 6, Math.PI - Math.PI / 6, Math.PI + Math.PI / 3, Math.PI - Math.PI / 3, 0];
  for (let p = 0; p < phases.length; p++) {
    const cand = buildTriad(phases[p]);
    let minD = Infinity;
    for (const h of cand) {
      const d = checker.minDistExcludingParent(h, center);
      if (d < minD) minD = d;
    }
    // Slight preference for canonical staggered phase (p === 0) if clash-free
    const score = minD + (p === 0 ? 0.08 : 0);
    if (score > bestScore) { bestScore = score; best = cand; }
    if (p === 0 && minD > 1.75) break;
  }
  return best;
}

// Primitive F: Rotatable single H (-OH, -SH, -COOH) with H-bond & clash awareness
function placeSingleRotatableH(center, bonded, ref, bondLen, angleDeg, checker, acceptors = [], preferredAnglesDeg = null) {
  const u = vUnit(vSub(center, bonded));
  let w;
  if (ref) {
    const r = vSub(ref, bonded);
    const proj = vSub(r, vScale(u, vDot(r, u)));
    w = vLen(proj) > 1e-5 ? vUnit(proj) : orthogonalUnit(u);
  } else {
    w = orthogonalUnit(u);
  }
  const v = vUnit(vCross(u, w));
  const theta = (180 - angleDeg) * RAD;
  const ax = Math.cos(theta), rad = Math.sin(theta);
  const angles = preferredAnglesDeg ?? [180, 60, 300, 120, 240, 0, 30, 90, 150, 210, 270, 330];
  let best = null, bestScore = -Infinity;
  for (let k = 0; k < angles.length; k++) {
    const phi = angles[k] * RAD;
    const radial = vAdd(vScale(w, Math.cos(phi)), vScale(v, Math.sin(phi)));
    const dir = vAdd(vScale(u, ax), vScale(radial, rad));
    const cand = vAdd(center, vScale(dir, bondLen));
    const minD = checker ? checker.minDistExcludingParent(cand, center) : 2.5;
    let score = Math.min(minD, 2.2) * 3.0;
    if (minD < 1.35) score -= (1.35 - minD) * 20.0;
    // Bonus for pointing cleanly toward an H-bond acceptor (1.65..2.5 Å from H, D..A > 2.4 Å)
    for (let a = 0; a < acceptors.length; a++) {
      const acc = acceptors[a];
      const da2 = vDist2(center, acc);
      if (da2 < 2.3 * 2.3 || da2 > 3.6 * 3.6) continue;
      const ha = vDist(cand, acc);
      if (ha >= 1.55 && ha <= 2.55) {
        const cosDHA = vDot(vUnit(vSub(cand, center)), vUnit(vSub(acc, cand)));
        if (cosDHA > 0.35) {
          score += 1.2 * cosDHA * Math.exp(-Math.abs(ha - 1.95));
        }
      }
    }
    if (preferredAnglesDeg && k < 2) score += 0.12;
    if (score > bestScore) { bestScore = score; best = cand; }
  }
  return best;
}

// Primitive G: Linear sp 1 H (C≡C-H)
function placeLinearH(center, bonded, bondLen = LEN_CH_SP) {
  return vAdd(center, vScale(vUnit(vSub(center, bonded)), bondLen));
}

// Synthesize missing C-terminal OXT planar on C opposite CA and O
function synthesizeOXT(cCoord, caCoord, oCoord) {
  const uCA = vUnit(vSub(caCoord, cCoord));
  const uO = vUnit(vSub(oCoord, cCoord));
  const dir = vUnit(vScale(vAdd(uCA, uO), -1));
  return vAdd(cCoord, vScale(dir, 1.25));
}

// Synthesize ideal ACE cap (C, O, CH3) attached to N when neighbor coordinates aren't available
function synthesizeACE(nCoord, caCoord, cCoord) {
  const uCA = vUnit(vSub(caCoord, nCoord));
  let planeV;
  if (cCoord) {
    const r = vSub(cCoord, caCoord);
    const proj = vSub(r, vScale(uCA, vDot(r, uCA)));
    planeV = vLen(proj) > 1e-5 ? vUnit(proj) : orthogonalUnit(uCA);
  } else {
    planeV = orthogonalUnit(uCA);
  }
  // C_ace at C-N-CA = 121°
  const dirC = vAdd(vScale(uCA, Math.cos(121 * RAD)), vScale(planeV, Math.sin(121 * RAD)));
  const cAce = vAdd(nCoord, vScale(vUnit(dirC), 1.33));
  const uNC = vUnit(vSub(nCoord, cAce));
  // O_ace cis to H (trans to CA), C=O = 1.23 Å, N-C-O = 123°
  const projCA = vSub(vSub(caCoord, nCoord), vScale(uNC, vDot(vSub(caCoord, nCoord), uNC)));
  const pOut = vLen(projCA) > 1e-5 ? vUnit(projCA) : orthogonalUnit(uNC);
  const dirO = vAdd(vScale(uNC, Math.cos(123 * RAD)), vScale(pOut, -Math.sin(123 * RAD)));
  const dirCH3 = vAdd(vScale(uNC, Math.cos(116 * RAD)), vScale(pOut, Math.sin(116 * RAD)));
  const oAce = vAdd(cAce, vScale(vUnit(dirO), 1.23));
  const ch3Ace = vAdd(cAce, vScale(vUnit(dirCH3), 1.51));
  return { C: cAce, O: oAce, CH3: ch3Ace };
}

// Synthesize ideal NME cap (N, CH3) attached to C when neighbor coordinates aren't available
function synthesizeNME(cCoord, caCoord, oCoord) {
  const uCA = vUnit(vSub(caCoord, cCoord));
  const uO = vUnit(vSub(oCoord, cCoord));
  const dirN = vUnit(vScale(vAdd(uCA, uO), -1));
  const nNme = vAdd(cCoord, vScale(dirN, 1.33));
  const uCN = vUnit(vSub(cCoord, nNme));
  // Trans peptide: CH3 trans to O (same side as CA)
  const projO = vSub(vSub(oCoord, cCoord), vScale(uCN, vDot(vSub(oCoord, cCoord), uCN)));
  const pOut = vLen(projO) > 1e-5 ? vUnit(projO) : orthogonalUnit(uCN);
  const dirCH3 = vAdd(vScale(uCN, Math.cos(121 * RAD)), vScale(pOut, -Math.sin(121 * RAD)));
  const ch3Nme = vAdd(nNme, vScale(vUnit(dirCH3), 1.46));
  return { N: nNme, CH3: ch3Nme };
}

// ---- Sidechain Protonation Engine (All 20 Standard Amino Acids + KCX & Modified Residues) ----
function protonateSidechain(res, { pH, disulfide, checker, acceptors, histidineState, metalCoords = [] }, addH) {
  const g = (name) => res.byName.get(name)?.coord ?? null;
  const rn = res.resName;
  const orig = res.origResName;
  let q = 0;
  const CA = g('CA'), N = g('N'), C = g('C'), CB = g('CB');

  // Helper to place CH2 / CH3 / trigonal H safely when atoms exist.
  // If an X-ray crystal sidechain is truncated (missing downstream heavy atom n2), cap with -CH3/-CH2
  // instead of leaving a bare carbon radical.
  const h3 = (c, b, ref, len = LEN_CH_SP3) => {
    if (c && b) for (const p of placeSp3ThreeH(c, b, ref, len, checker)) addH(p);
  };
  const h2 = (c, n1, n2, len = LEN_CH_SP3) => {
    if (c && n1 && n2) for (const p of placeSp3TwoH(c, n1, n2, len, checker)) addH(p);
    else if (c && n1 && !n2) h3(c, n1, CA ?? N, len);
  };
  const h1tet = (c, n1, n2, n3, len = LEN_CH_SP3) => {
    if (c && n1 && n2 && n3) addH(placeSp3OneH(c, n1, n2, n3, len));
    else if (c && n1 && (n2 || n3)) h2(c, n1, n2 ?? n3, len);
    else if (c && n1) h3(c, n1, N, len);
  };
  const h1trig = (c, n1, n2, len = LEN_CH_SP2) => {
    if (c && n1 && n2) addH(placeTrigonalH(c, n1, n2, len));
  };
  const h2sp2 = (c, b, ref, len = LEN_NH) => {
    if (c && b) for (const p of placeSp2PairH(c, b, ref, len)) addH(p);
  };

  switch (rn) {
    case 'GLY':
      break;
    case 'ALA':
      h3(CB, CA, N);
      break;
    case 'VAL': {
      const CG1 = g('CG1'), CG2 = g('CG2');
      h1tet(CB, CA, CG1, CG2);
      h3(CG1, CB, CA);
      h3(CG2, CB, CA);
      break;
    }
    case 'LEU': {
      const CG = g('CG'), CD1 = g('CD1'), CD2 = g('CD2');
      h2(CB, CA, CG);
      h1tet(CG, CB, CD1, CD2);
      h3(CD1, CG, CB);
      h3(CD2, CG, CB);
      break;
    }
    case 'ILE': {
      const CG1 = g('CG1'), CG2 = g('CG2'), CD1 = g('CD1');
      h1tet(CB, CA, CG1, CG2);
      h2(CG1, CB, CD1);
      h3(CG2, CB, CA);
      h3(CD1, CG1, CB);
      break;
    }
    case 'PRO': {
      const CG = g('CG'), CD = g('CD');
      h2(CB, CA, CG);
      h2(CG, CB, CD);
      h2(CD, CG, N);
      break;
    }
    case 'PHE': {
      const CG = g('CG'), CD1 = g('CD1'), CD2 = g('CD2'), CE1 = g('CE1'), CE2 = g('CE2'), CZ = g('CZ');
      h2(CB, CA, CG);
      h1trig(CD1, CG, CE1);
      h1trig(CD2, CG, CE2);
      h1trig(CE1, CD1, CZ);
      h1trig(CE2, CD2, CZ);
      h1trig(CZ, CE1, CE2);
      break;
    }
    case 'TYR': {
      const CG = g('CG'), CD1 = g('CD1'), CD2 = g('CD2'), CE1 = g('CE1'), CE2 = g('CE2'), CZ = g('CZ'), OH = g('OH');
      h2(CB, CA, CG);
      h1trig(CD1, CG, CE1);
      h1trig(CD2, CG, CE2);
      h1trig(CE1, CD1, CZ);
      h1trig(CE2, CD2, CZ);
      if (OH && CZ) {
        if (pH < 10.1) {
          // Phenolic OH prefers being coplanar with aromatic ring (0° or 180° relative to CE1)
          addH(placeSingleRotatableH(OH, CZ, CE1 ?? CE2, LEN_OH, 110, checker, acceptors, [0, 180, 30, 150, 210, 330]));
        } else {
          q -= 1;
        }
      }
      break;
    }
    case 'TRP': {
      const CG = g('CG'), CD1 = g('CD1'), CD2 = g('CD2'), NE1 = g('NE1'), CE2 = g('CE2');
      const CE3 = g('CE3'), CZ2 = g('CZ2'), CZ3 = g('CZ3'), CH2 = g('CH2');
      h2(CB, CA, CG);
      h1trig(CD1, CG, NE1);
      h1trig(NE1, CD1, CE2, LEN_NH);
      h1trig(CE3, CD2, CZ3);
      h1trig(CZ2, CE2, CH2);
      h1trig(CZ3, CE3, CH2);
      h1trig(CH2, CZ2, CZ3);
      break;
    }
    case 'SER': {
      const OG = g('OG');
      h2(CB, CA, OG);
      if (OG && CB) addH(placeSingleRotatableH(OG, CB, CA, LEN_OH, 109.5, checker, acceptors));
      break;
    }
    case 'THR': {
      const OG1 = g('OG1'), CG2 = g('CG2');
      h1tet(CB, CA, OG1, CG2);
      if (OG1 && CB) addH(placeSingleRotatableH(OG1, CB, CA, LEN_OH, 109.5, checker, acceptors));
      h3(CG2, CB, CA);
      break;
    }
    case 'CYS': {
      const SG = g('SG') ?? g('SE');
      h2(CB, CA, SG);
      const metalBound = Boolean(SG && metalCoords.some((m) => vDist2(SG, m) <= 2.65 * 2.65));
      if (SG && CB && !disulfide && !metalBound && orig !== 'CYX' && orig !== 'CYM') {
        if (pH < 8.3) {
          addH(placeSingleRotatableH(SG, CB, CA, LEN_SH, 96, checker, acceptors));
        } else {
          q -= 1;
        }
      } else if (orig === 'CYM' || (metalBound && !disulfide && orig !== 'CYX')) {
        // Metal-coordinated cysteine is a deprotonated thiolate (S-, q = -1)
        q -= 1;
      }
      break;
    }
    case 'MET': {
      const CG = g('CG'), SD = g('SD') ?? g('SE'), CE = g('CE');
      h2(CB, CA, CG);
      h2(CG, CB, SD);
      h3(CE, SD, CG);
      break;
    }
    case 'ASN': {
      const CG = g('CG'), OD1 = g('OD1'), ND2 = g('ND2');
      h2(CB, CA, CG);
      h2sp2(ND2, CG, OD1, LEN_NH);
      break;
    }
    case 'GLN': {
      const CG = g('CG'), CD = g('CD'), OE1 = g('OE1'), NE2 = g('NE2');
      h2(CB, CA, CG);
      h2(CG, CB, CD);
      h2sp2(NE2, CD, OE1, LEN_NH);
      break;
    }
    case 'ASP': {
      const CG = g('CG'), OD1 = g('OD1'), OD2 = g('OD2');
      h2(CB, CA, CG);
      const metalBound = Boolean(
        (OD1 && metalCoords.some((m) => vDist2(OD1, m) <= 2.65 * 2.65))
        || (OD2 && metalCoords.some((m) => vDist2(OD2, m) <= 2.65 * 2.65))
      );
      const protonated = !metalBound && (orig === 'ASH' || pH < 3.9);
      if (protonated && OD2 && CG) {
        addH(placeSingleRotatableH(OD2, CG, OD1 ?? CB, LEN_OH, 110, checker, acceptors, [0, 180]));
      } else if (OD1 && OD2) {
        q -= 1;
      }
      break;
    }
    case 'GLU': {
      const CG = g('CG'), CD = g('CD'), OE1 = g('OE1'), OE2 = g('OE2');
      h2(CB, CA, CG);
      h2(CG, CB, CD);
      const metalBound = Boolean(
        (OE1 && metalCoords.some((m) => vDist2(OE1, m) <= 2.65 * 2.65))
        || (OE2 && metalCoords.some((m) => vDist2(OE2, m) <= 2.65 * 2.65))
      );
      const protonated = !metalBound && (orig === 'GLH' || pH < 4.2);
      if (protonated && OE2 && CD) {
        addH(placeSingleRotatableH(OE2, CD, OE1 ?? CG, LEN_OH, 110, checker, acceptors, [0, 180]));
      } else if (OE1 && OE2) {
        q -= 1;
      }
      break;
    }
    case 'LYS': {
      const CG = g('CG'), CD = g('CD'), CE = g('CE'), NZ = g('NZ');
      h2(CB, CA, CG);
      h2(CG, CB, CD);
      h2(CD, CG, CE);
      h2(CE, CD, NZ);
      const protonated = orig !== 'LYN' && pH < 10.5;
      if (NZ && CE) {
        if (protonated) {
          h3(NZ, CE, CD, LEN_NH);
          q += 1;
        } else {
          // Neutral -NH2: pick 2 of 3 staggered positions
          const triad = placeSp3ThreeH(NZ, CE, CD, LEN_NH, checker);
          addH(triad[0]);
          addH(triad[1]);
        }
      }
      break;
    }
    case 'ARG': {
      const CG = g('CG'), CD = g('CD'), NE = g('NE'), CZ = g('CZ'), NH1 = g('NH1'), NH2 = g('NH2');
      h2(CB, CA, CG);
      h2(CG, CB, CD);
      h2(CD, CG, NE);
      h1trig(NE, CD, CZ, LEN_NH);
      h2sp2(NH1, CZ, NE ?? NH2, LEN_NH);
      h2sp2(NH2, CZ, NE ?? NH1, LEN_NH);
      if (NE && CZ && NH1 && NH2) q += 1;
      break;
    }
    case 'HIS': {
      const CG = g('CG'), ND1 = g('ND1'), CD2 = g('CD2'), CE1 = g('CE1'), NE2 = g('NE2');
      h2(CB, CA, CG);
      h1trig(CD2, CG, NE2);
      h1trig(CE1, ND1, NE2);
      const nearMetal = (pt) => Boolean(pt && metalCoords.some((m) => vDist2(pt, m) <= 2.65 * 2.65));
      const mND1 = nearMetal(ND1);
      const mNE2 = nearMetal(NE2);
      let state = histidineState;
      if (mND1 && mNE2) {
        state = 'IMID';
      } else if (mNE2 && !mND1) {
        state = 'HID';
      } else if (mND1 && !mNE2) {
        state = 'HIE';
      } else if (orig === 'HIP' || orig === 'HSP') {
        state = 'HIP';
      } else if (orig === 'HID' || orig === 'HSD') {
        state = 'HID';
      } else if (orig === 'HIE' || orig === 'HSE') {
        state = 'HIE';
      } else if (state === 'auto') {
        if (pH < 6.0) {
          state = 'HIP';
        } else {
          // Pick HID vs HIE based on nearest H-bond acceptor (default HIE, the more common physiological tautomer)
          const hND1 = ND1 && CG && CE1 ? placeTrigonalH(ND1, CG, CE1, LEN_NH) : null;
          const hNE2 = NE2 && CD2 && CE1 ? placeTrigonalH(NE2, CD2, CE1, LEN_NH) : null;
          let scoreD = 0, scoreE = 0.05; // tiny tie-break toward HIE
          if (hND1) {
            const clashD = checker ? checker.minDistExcludingParent(hND1, ND1) : 2.5;
            if (clashD < 1.5) scoreD -= 5;
            for (const acc of acceptors) {
              const d = vDist(hND1, acc);
              if (d >= 1.6 && d <= 2.5 && vDist(ND1, acc) > 2.4) scoreD += 1.0 / d;
            }
          }
          if (hNE2) {
            const clashE = checker ? checker.minDistExcludingParent(hNE2, NE2) : 2.5;
            if (clashE < 1.5) scoreE -= 5;
            for (const acc of acceptors) {
              const d = vDist(hNE2, acc);
              if (d >= 1.6 && d <= 2.5 && vDist(NE2, acc) > 2.4) scoreE += 1.0 / d;
            }
          }
          state = scoreD > scoreE ? 'HID' : 'HIE';
        }
      }
      if (state === 'IMID') {
        q -= 1;
      } else if (state === 'HIP') {
        h1trig(ND1, CG, CE1, LEN_NH);
        h1trig(NE2, CD2, CE1, LEN_NH);
        q += 1;
      } else if (state === 'HID') {
        h1trig(ND1, CG, CE1, LEN_NH);
      } else {
        h1trig(NE2, CD2, CE1, LEN_NH);
      }
      break;
    }
    case 'KCX': {
      // Nζ-carboxylated lysine: -CH2(CB)-CH2(CG)-CH2(CD)-CH2(CE)-NH(NZ)-COO-(CX, OQ1, OQ2)
      const CG = g('CG'), CD = g('CD'), CE = g('CE'), NZ = g('NZ');
      const CX = g('CX'), OQ1 = g('OQ1'), OQ2 = g('OQ2');
      h2(CB, CA, CG);
      h2(CG, CB, CD);
      h2(CD, CG, CE);
      h2(CE, CD, NZ);
      h1trig(NZ, CE, CX, LEN_NH);
      if (CX && OQ1 && OQ2) {
        if (pH < 4.5) {
          addH(placeSingleRotatableH(OQ2, CX, OQ1, LEN_OH, 110, checker, acceptors, [0, 180]));
        } else {
          q -= 1;
        }
      }
      break;
    }
    default: {
      // Generic fallback for other non-standard polymer residues (e.g. SEP, TPO, PTR, MLY)
      const backboneSet = new Set(['N', 'CA', 'C', 'O', 'OXT']);
      const scAtoms = res.atoms.filter((a) => a.element !== 'H' && !backboneSet.has(a.atomName.toUpperCase()));
      const caAtom = res.byName.get('CA');
      if (scAtoms.length > 0 && caAtom) {
        const subLig = {
          atoms: [caAtom, ...scAtoms],
          chemCompBonds: res.chemCompBonds ?? [],
          conect: [],
        };
        const scRes = protonateLigand(subLig, { pH, checker, acceptors, keepExistingH: false, fixedZeroHIndices: [0] });
        const heavyN = subLig.atoms.length;
        for (let k = heavyN; k < scRes.coordinates.length; k++) addH(scRes.coordinates[k]);
        q += scRes.charge;
      }
      break;
    }
  }
  return q;
}

// ---- Small-Molecule HETATM Ligand Protonator (Pure JS 3D Geometry + Valence Perception) ----
function findSmallRings(n, adj) {
  // Find all 5- and 6-membered elementary cycles (and 3/4 for strain checks)
  const rings = [];
  const seenKey = new Set();
  for (let start = 0; start < n; start++) {
    // DFS up to depth 6
    const stack = [[start, [start]]];
    while (stack.length) {
      const [u, path] = stack.pop();
      for (const v of adj[u]) {
        if (v === start && path.length >= 3) {
          const minIdx = Math.min(...path);
          if (minIdx !== start) continue;
          const sorted = [...path].sort((a, b) => a - b).join(',');
          if (!seenKey.has(sorted)) {
            seenKey.add(sorted);
            rings.push(path.slice());
          }
          continue;
        }
        if (v > start && path.length < 6 && !path.includes(v)) {
          stack.push([v, [...path, v]]);
        }
      }
    }
  }
  return rings;
}

function isPlanarRing(ring, coords) {
  if (ring.length < 5 || ring.length > 6) return false;
  // Compute centroid & average cross-product normal
  let cx = 0, cy = 0, cz = 0;
  for (const idx of ring) {
    cx += coords[idx][0]; cy += coords[idx][1]; cz += coords[idx][2];
  }
  const cen = [cx / ring.length, cy / ring.length, cz / ring.length];
  let nx = 0, ny = 0, nz = 0;
  for (let k = 0; k < ring.length; k++) {
    const a = vSub(coords[ring[k]], cen);
    const b = vSub(coords[ring[(k + 1) % ring.length]], cen);
    const cr = vCross(a, b);
    nx += cr[0]; ny += cr[1]; nz += cr[2];
  }
  const nLen = Math.hypot(nx, ny, nz);
  if (nLen < 1e-4) return false;
  const normal = [nx / nLen, ny / nLen, nz / nLen];
  let maxDev = 0;
  for (const idx of ring) {
    const dev = Math.abs(vDot(vSub(coords[idx], cen), normal));
    if (dev > maxDev) maxDev = dev;
  }
  return maxDev < 0.14;
}

function meanAngleAround(i, nbs, coords) {
  if (nbs.length < 2) return 109.5;
  let sum = 0, cnt = 0;
  for (let a = 0; a < nbs.length; a++) {
    const va = vUnit(vSub(coords[nbs[a]], coords[i]));
    for (let b = a + 1; b < nbs.length; b++) {
      const vb = vUnit(vSub(coords[nbs[b]], coords[i]));
      sum += Math.acos(Math.max(-1, Math.min(1, vDot(va, vb)))) * DEG;
      cnt++;
    }
  }
  return sum / cnt;
}

function angleSumAround3(i, nbs, coords) {
  if (nbs.length !== 3) return 0;
  const u = nbs.map((j) => vUnit(vSub(coords[j], coords[i])));
  const a01 = Math.acos(Math.max(-1, Math.min(1, vDot(u[0], u[1])))) * DEG;
  const a12 = Math.acos(Math.max(-1, Math.min(1, vDot(u[1], u[2])))) * DEG;
  const a20 = Math.acos(Math.max(-1, Math.min(1, vDot(u[2], u[0])))) * DEG;
  return a01 + a12 + a20;
}

export function protonateLigand(ligand, { pH = 7.4, checker = null, acceptors = [], keepExistingH = false, fixedZeroHIndices = null, bridgingPhosphates = null } = {}) {
  // Keep heavy atoms (and optionally existing H)
  const heavyAtoms = ligand.atoms.filter((a) => a.element !== 'H');
  const existingH = ligand.atoms.filter((a) => a.element === 'H');
  if (keepExistingH && existingH.length >= heavyAtoms.length * 0.4) {
    let q = 0;
    for (const a of ligand.atoms) q += a.formalCharge ?? 0;
    return {
      elements: ligand.atoms.map((a) => a.element),
      coordinates: ligand.atoms.map((a) => [...a.coord]),
      fixedMask: ligand.atoms.map(() => 1),
      charge: q,
      addedH: 0,
      bonds: [],
    };
  }

  const n = heavyAtoms.length;
  const els = heavyAtoms.map((a) => a.element);
  const coords = heavyAtoms.map((a) => [...a.coord]);
  const adj = Array.from({ length: n }, () => []);
  const bondOrder = new Map(); // "lo:hi" -> order (1, 1.5, 2, 3)
  const bKey = (i, j) => (i < j ? `${i}:${j}` : `${j}:${i}`);
  const explicitArom = new Uint8Array(n);

  const addBond = (i, j, ord = 1) => {
    if (i === j) return;
    const k = bKey(i, j);
    if (!bondOrder.has(k)) {
      adj[i].push(j);
      adj[j].push(i);
      bondOrder.set(k, ord);
    } else if (ord > bondOrder.get(k)) {
      bondOrder.set(k, ord);
    }
  };

  // 1. Apply explicit chemCompBonds if present in mmCIF
  const explicitBondKeys = new Set();
  if (ligand.chemCompBonds?.length) {
    const byName = new Map(heavyAtoms.map((a, idx) => [a.atomName.toUpperCase(), idx]));
    for (const b of ligand.chemCompBonds) {
      const i = byName.get(b.a1.toUpperCase());
      const j = byName.get(b.a2.toUpperCase());
      if (i != null && j != null) {
        addBond(i, j, b.order);
        explicitBondKeys.add(bKey(i, j));
        if (b.aromatic || b.order === 1.5) {
          explicitArom[i] = 1;
          explicitArom[j] = 1;
        }
      }
    }
  }
  // 2. Apply PDB CONECT records (remapped to heavyAtoms)
  if (ligand.conect?.length) {
    const origToHeavy = new Map();
    ligand.atoms.forEach((a, origIdx) => {
      if (a.element !== 'H') origToHeavy.set(origIdx, heavyAtoms.indexOf(a));
    });
    for (const [oi, oj] of ligand.conect) {
      const i = origToHeavy.get(oi), j = origToHeavy.get(oj);
      if (i != null && j != null && i >= 0 && j >= 0) addBond(i, j, 1);
    }
  }
  // 3. Distance-based covalent bond perception
  const rad = els.map((e) => covalentRadii[e] ?? 0.88);
  for (let i = 0; i < n; i++) {
    for (let j = i + 1; j < n; j++) {
      const d2 = vDist2(coords[i], coords[j]);
      if (isCovalentBond(els[i], els[j], d2, rad[i], rad[j])) addBond(i, j, 1);
    }
  }

  // 4. Aromatic ring detection
  const rings = findSmallRings(n, adj);
  const aromaticAtom = Uint8Array.from(explicitArom);
  const ringMembership = Array.from({ length: n }, () => []);
  const aromaticRings = [];
  for (const ring of rings) {
    ring.forEach((idx) => ringMembership[idx].push(ring));
    if (!isPlanarRing(ring, coords)) continue;
    // Check that all ring atoms are C, N, O, S, B and have bond lengths consistent with aromaticity
    const aromEls = new Set(['C', 'N', 'O', 'S']);
    if (!ring.every((idx) => aromEls.has(els[idx]))) continue;
    let allShort = true;
    for (let k = 0; k < ring.length; k++) {
      const a = ring[k], b = ring[(k + 1) % ring.length];
      const d = vDist(coords[a], coords[b]);
      const maxLen = (els[a] === 'S' || els[b] === 'S') ? 1.78 : 1.48;
      if (d > maxLen) { allShort = false; break; }
    }
    if (!allShort) continue;
    // Also reject rings with an sp3 tetrahedral carbon (degree 3 with angle sum < 342° or degree 4)
    let hasSp3 = false;
    for (const idx of ring) {
      if (adj[idx].length >= 4) { hasSp3 = true; break; }
      if (adj[idx].length === 3 && angleSumAround3(idx, adj[idx], coords) < 342) { hasSp3 = true; break; }
    }
    if (hasSp3) continue;
    aromaticRings.push(ring);
    for (let k = 0; k < ring.length; k++) {
      const a = ring[k], b = ring[(k + 1) % ring.length];
      aromaticAtom[a] = 1;
      bondOrder.set(bKey(a, b), Math.max(bondOrder.get(bKey(a, b)) ?? 1, 1.5));
    }
  }

  // 5. Formal charges & functional-group / hybridization perception
  const formalCharges = heavyAtoms.map((a) => a.formalCharge);
  const hyb = new Array(n).fill('sp3');
  const assignedH = new Int32Array(n).fill(-1); // -1 means solve from valence
  if (fixedZeroHIndices?.length) {
    for (const idx of fixedZeroHIndices) {
      if (idx >= 0 && idx < n) {
        assignedH[idx] = 0;
        formalCharges[idx] = 0;
      }
    }
  }

  for (let i = 0; i < n; i++) {
    const el = els[i], nbs = adj[i], deg = nbs.length;
    if (aromaticAtom[i]) { hyb[i] = 'sp2'; continue; }
    // When explicit _chem_comp_bond records cover every heavy bond of atom i, derive hybridization
    // directly from those bond orders instead of letting noisy X-ray angles misclassify sp3 methylenes.
    if (deg > 0 && explicitBondKeys.size > 0 && nbs.every((j) => explicitBondKeys.has(bKey(i, j)))) {
      let maxOrd = 1;
      for (const j of nbs) {
        const ord = bondOrder.get(bKey(i, j)) ?? 1;
        if (ord > maxOrd) maxOrd = ord;
      }
      if (maxOrd >= 3) hyb[i] = 'sp';
      else if (maxOrd >= 1.5) hyb[i] = 'sp2';
      continue;
    }
    if (deg === 2) {
      const ang = meanAngleAround(i, nbs, coords);
      const hasPiBondLen = nbs.some((j) => {
        const d = vDist(coords[i], coords[j]);
        const ej = els[j];
        return (el === 'S' || ej === 'S' || el === 'P' || ej === 'P') ? d < 1.70 : d < 1.43;
      });
      if (ang > 162 && hasPiBondLen) hyb[i] = 'sp';
      else if (ang > 115.5 && hasPiBondLen) hyb[i] = 'sp2';
    } else if (deg === 3) {
      const sum = angleSumAround3(i, nbs, coords);
      if (sum > 348) hyb[i] = 'sp2';
    } else if (deg === 1) {
      const j = nbs[0], d = vDist(coords[i], coords[j]);
      if ((el === 'N' && els[j] === 'C' && d < 1.21) || (el === 'C' && els[j] === 'C' && d < 1.24)) {
        hyb[i] = 'sp';
        bondOrder.set(bKey(i, j), 3);
      } else if (
        (el === 'O' && els[j] === 'C' && d < 1.28)
        || (el === 'O' && (els[j] === 'N' || els[j] === 'S' || els[j] === 'P') && d < 1.53)
        || (el === 'C' && els[j] === 'C' && d < 1.38)
        || (el === 'N' && els[j] === 'C' && d < 1.33)
        || (el === 'S' && els[j] === 'C' && d < 1.68)
      ) {
        hyb[i] = 'sp2';
        bondOrder.set(bKey(i, j), Math.max(bondOrder.get(bKey(i, j)) ?? 1, 2));
      }
    }
  }

  // Recognize functional groups before general valence assignment
  const terminalO = (idx) => els[idx] === 'O' && adj[idx].length === 1;
  for (let i = 0; i < n; i++) {
    const el = els[i], nbs = adj[i];
    // Carboxylate / carboxylic acid: C bonded to 2 terminal O's and 1 other atom
    if (el === 'C' && nbs.length === 3) {
      const termOs = nbs.filter(terminalO);
      if (termOs.length === 2) {
        hyb[i] = 'sp2';
        assignedH[i] = 0;
        const [o1, o2] = termOs;
        const d1 = vDist(coords[i], coords[o1]), d2 = vDist(coords[i], coords[o2]);
        const explicitQ = (formalCharges[o1] ?? 0) + (formalCharges[o2] ?? 0);
        if (explicitQ < 0 || (formalCharges[o1] === null && formalCharges[o2] === null && pH >= 4.5)) {
          // Deprotonated -COO-
          assignedH[o1] = 0; assignedH[o2] = 0;
          formalCharges[o1] = 0; formalCharges[o2] = -1;
          bondOrder.set(bKey(i, o1), 2);
          bondOrder.set(bKey(i, o2), 1);
        } else {
          // Neutral -COOH: longer C-O gets H
          const [oCarb, oHyd] = d1 <= d2 ? [o1, o2] : [o2, o1];
          assignedH[oCarb] = 0; assignedH[oHyd] = 1;
          formalCharges[oCarb] = 0; formalCharges[oHyd] = 0;
          bondOrder.set(bKey(i, oCarb), 2);
          bondOrder.set(bKey(i, oHyd), 1);
        }
        continue;
      }
    }
    // Nitro group: N bonded to 2 terminal O's and 1 other atom
    if (el === 'N' && nbs.length === 3) {
      const termOs = nbs.filter(terminalO);
      if (termOs.length === 2) {
        hyb[i] = 'sp2';
        assignedH[i] = 0;
        assignedH[termOs[0]] = 0;
        assignedH[termOs[1]] = 0;
        formalCharges[i] = 1;
        formalCharges[termOs[0]] = 0;
        formalCharges[termOs[1]] = -1;
        bondOrder.set(bKey(i, termOs[0]), 2);
        bondOrder.set(bKey(i, termOs[1]), 1);
        continue;
      }
    }
    // Sulfone / sulfonamide / sulfoxide: S bonded to 1-2 terminal O's
    if (el === 'S' && nbs.length >= 3) {
      const termOs = nbs.filter(terminalO);
      if (termOs.length >= 1) {
        assignedH[i] = 0;
        for (const o of termOs) {
          assignedH[o] = 0;
          formalCharges[o] = formalCharges[o] ?? 0;
          bondOrder.set(bKey(i, o), 2);
        }
        continue;
      }
    }
    // Phosphate / phosphonate / nucleic phosphodiester: P bonded to 4 O's (or 3 + inter-residue O3')
    if (el === 'P' && (nbs.length === 4 || bridgingPhosphates?.has(i))) {
      const termOs = nbs.filter(terminalO);
      if (termOs.length >= 1) {
        assignedH[i] = 0;
        // Shortest P-O is P=O (neutral, 0 H); remaining terminal O's are -O- at pH 7.4
        const sorted = [...termOs].sort((a, b) => vDist(coords[i], coords[a]) - vDist(coords[i], coords[b]));
        assignedH[sorted[0]] = 0;
        formalCharges[sorted[0]] = 0;
        bondOrder.set(bKey(i, sorted[0]), 2);
        for (let k = 1; k < sorted.length; k++) {
          const o = sorted[k];
          if (formalCharges[o] !== null) {
            assignedH[o] = formalCharges[o] < 0 ? 0 : 1;
          } else if (pH >= 6.5) {
            assignedH[o] = 0;
            formalCharges[o] = -1;
          } else {
            assignedH[o] = 1;
            formalCharges[o] = 0;
          }
          bondOrder.set(bKey(i, o), 1);
        }
        continue;
      }
    }
    // Carbonyl / ester / amide C=O: C bonded to 1 terminal O at < 1.29 Å
    if (el === 'C') {
      const carbO = nbs.find((j) => terminalO(j) && vDist(coords[i], coords[j]) < 1.30);
      if (carbO !== undefined) {
        hyb[i] = 'sp2';
        assignedH[carbO] = 0;
        formalCharges[carbO] = formalCharges[carbO] ?? 0;
        bondOrder.set(bKey(i, carbO), 2);
        // Any adjacent N is an amide N (planar sp2, neutral!)
        for (const nb of nbs) {
          if (els[nb] === 'N' && !aromaticAtom[nb]) {
            hyb[nb] = 'sp2';
            formalCharges[nb] = formalCharges[nb] ?? 0;
          }
        }
      }
    }
  }

  // Upgrade short non-aromatic C=C, C=N, C≡C, C≡N bond orders
  for (let i = 0; i < n; i++) {
    for (const j of adj[i]) {
      if (j <= i) continue;
      const k = bKey(i, j);
      if (bondOrder.get(k) > 1) continue;
      const d = vDist(coords[i], coords[j]);
      const ei = els[i], ej = els[j];
      if (ei === 'C' && ej === 'C') {
        if (d < 1.24) { bondOrder.set(k, 3); hyb[i] = 'sp'; hyb[j] = 'sp'; }
        else if (d < 1.37 && hyb[i] === 'sp2' && hyb[j] === 'sp2') bondOrder.set(k, 2);
      } else if ((ei === 'C' && ej === 'N') || (ei === 'N' && ej === 'C')) {
        if (d < 1.20) { bondOrder.set(k, 3); hyb[i] = 'sp'; hyb[j] = 'sp'; }
        else if (d < 1.32 && !aromaticAtom[i] && !aromaticAtom[j]) {
          // Imine C=N (not amide: check C doesn't already have C=O)
          const cIdx = ei === 'C' ? i : j;
          const hasDoubleO = adj[cIdx].some((nb) => els[nb] === 'O' && (bondOrder.get(bKey(cIdx, nb)) ?? 1) >= 2);
          if (!hasDoubleO) { bondOrder.set(k, 2); hyb[i] = 'sp2'; hyb[j] = 'sp2'; }
        }
      }
    }
  }

  // Determine missing hydrogens for all remaining heavy atoms
  const ambiguousAromN = [];
  for (let i = 0; i < n; i++) {
    if (assignedH[i] >= 0) continue;
    const el = els[i], nbs = adj[i], deg = nbs.length;
    let q = formalCharges[i];
    if (el === 'C') {
      q = q ?? 0;
      formalCharges[i] = q;
      if (aromaticAtom[i]) {
        assignedH[i] = Math.max(0, 3 - deg);
      } else {
        let bo = 0;
        for (const j of nbs) bo += Math.round(bondOrder.get(bKey(i, j)) ?? 1);
        if (hyb[i] === 'sp2' && bo === deg && deg <= 2) bo = deg + 1;
        else if (hyb[i] === 'sp' && bo === deg && deg === 1) bo = 3;
        assignedH[i] = Math.max(0, 4 - Math.abs(q) - bo);
      }
    } else if (el === 'N') {
      const adjToPi = nbs.some((j) =>
        aromaticAtom[j] || hyb[j] === 'sp2' || hyb[j] === 'sp'
        || els[j] === 'S' || els[j] === 'P'
      );
      if (aromaticAtom[i]) {
        q = q ?? 0;
        formalCharges[i] = q;
        if (deg >= 3) {
          assignedH[i] = 0;
        } else if (deg === 2) {
          // 5-membered ring N (pyrrole/indole/imidazole) vs 6-membered ring N (pyridine/pyrimidine):
          const in5 = ringMembership[i].some((r) => r.length === 5);
          const in6 = ringMembership[i].some((r) => r.length === 6);
          if (in5 && !in6) {
            // Check if ring already has another heteroatom (O, S, or 3-coord N)
            const ring5 = ringMembership[i].find((r) => r.length === 5);
            const hasDonor = ring5.some((a) => a !== i && (els[a] === 'O' || els[a] === 'S' || (els[a] === 'N' && adj[a].length >= 3)));
            if (hasDonor) {
              assignedH[i] = 0;
            } else {
              // If ring has two 2-coord N's (like imidazole/pyrazole), protonate the first one only
              const otherN = ring5.find((a) => a !== i && els[a] === 'N' && adj[a].length === 2);
              if (otherN != null && otherN < i && assignedH[otherN] === 1) assignedH[i] = 0;
              else assignedH[i] = 1;
            }
            ambiguousAromN.push(i);
          } else {
            assignedH[i] = q > 0 ? 1 : 0;
            ambiguousAromN.push(i);
          }
        } else {
          assignedH[i] = Math.max(0, 2 + q);
        }
      } else {
        // Non-aromatic N: check quaternary ammonium (deg === 4) or basic aliphatic amine
        if (deg === 4) {
          q = q ?? 1;
          formalCharges[i] = q;
          assignedH[i] = 0;
        } else if (q !== null) {
          let bo = 0;
          for (const j of nbs) bo += Math.round(bondOrder.get(bKey(i, j)) ?? 1);
          assignedH[i] = Math.max(0, 3 + q - bo);
        } else if (hyb[i] === 'sp' || adj.length === 0) {
          formalCharges[i] = 0;
          let bo = 0;
          for (const j of nbs) bo += Math.round(bondOrder.get(bKey(i, j)) ?? 1);
          assignedH[i] = Math.max(0, 3 - bo);
        } else {
          let bo = 0;
          for (const j of nbs) bo += Math.round(bondOrder.get(bKey(i, j)) ?? 1);
          const isAliphaticAmine = !adjToPi && bo === deg && deg >= 1 && deg <= 3 && hyb[i] === 'sp3';
          if (isAliphaticAmine && pH <= 8.5) {
            formalCharges[i] = 1;
            assignedH[i] = 4 - deg;
          } else {
            formalCharges[i] = 0;
            assignedH[i] = Math.max(0, 3 - bo);
          }
        }
      }
    } else if (el === 'O') {
      q = q ?? 0;
      formalCharges[i] = q;
      if (aromaticAtom[i]) {
        assignedH[i] = 0;
      } else {
        let bo = 0;
        for (const j of nbs) bo += Math.round(bondOrder.get(bKey(i, j)) ?? 1);
        assignedH[i] = Math.max(0, 2 + q - bo);
      }
    } else if (el === 'S') {
      q = q ?? 0;
      formalCharges[i] = q;
      if (aromaticAtom[i] || deg >= 2) assignedH[i] = 0;
      else {
        let bo = 0;
        for (const j of nbs) bo += Math.round(bondOrder.get(bKey(i, j)) ?? 1);
        assignedH[i] = Math.max(0, 2 + q - bo);
      }
    } else if (el === 'P') {
      q = q ?? 0;
      formalCharges[i] = q;
      let bo = 0;
      for (const j of nbs) bo += Math.round(bondOrder.get(bKey(i, j)) ?? 1);
      assignedH[i] = bo <= 3 ? Math.max(0, 3 + q - bo) : 0;
    } else if (el === 'B') {
      q = q ?? (deg >= 4 ? -1 : 0);
      formalCharges[i] = q;
      assignedH[i] = Math.max(0, 3 - q - deg);
    } else if (el === 'Si') {
      q = q ?? 0;
      formalCharges[i] = q;
      assignedH[i] = Math.max(0, 4 - deg);
    } else if (el === 'F' || el === 'Cl' || el === 'Br' || el === 'I') {
      formalCharges[i] = q ?? (deg === 0 ? -1 : 0);
      assignedH[i] = 0;
    } else {
      formalCharges[i] = q ?? 0;
      assignedH[i] = 0;
    }
  }

  // Electron parity safeguard: ensure closed-shell even electrons for organic ligands
  let totalQ = formalCharges.reduce((s, v) => s + (v ?? 0), 0);
  let totalZ = els.reduce((s, el) => s + Math.max(0, symbols.indexOf(el)), 0);
  let totalH = assignedH.reduce((s, h) => s + Math.max(0, h), 0);
  if (!fixedZeroHIndices?.length && Math.abs(totalZ + totalH - totalQ) % 2 === 1) {
    // Prefer resolving an ambiguous aromatic N or an sp2 C with degree 2
    let fixed = false;
    for (const idx of ambiguousAromN) {
      assignedH[idx] = assignedH[idx] > 0 ? 0 : 1;
      fixed = true;
      break;
    }
    if (!fixed) {
      // Check for an un-doubled terminal or sp2 atom (e.g. an alkene where one C got 2 H and one got 1 H)
      for (let i = 0; i < n; i++) {
        if ((els[i] === 'N' || els[i] === 'C') && hyb[i] === 'sp2' && assignedH[i] > 0) {
          assignedH[i] -= 1;
          fixed = true;
          break;
        }
      }
    }
    if (!fixed) {
      // Last resort: check a terminal O or N
      for (let i = 0; i < n; i++) {
        if ((els[i] === 'O' || els[i] === 'N') && adj[i].length === 1 && assignedH[i] === 0 && (formalCharges[i] ?? 0) === 0) {
          assignedH[i] = 1;
          break;
        }
      }
    }
  }

  // 6. Place hydrogens with local geometry primitives
  const outElements = els.slice();
  const outCoords = coords.map((p) => [...p]);
  const fixedMask = new Array(n).fill(1);
  const bonds = [];
  for (const k of bondOrder.keys()) {
    const [a, b] = k.split(':').map(Number);
    bonds.push([a, b]);
  }
  const localChecker = checker ?? new SpatialChecker(outCoords);
  const ligAcceptors = [...acceptors];
  for (let i = 0; i < n; i++) {
    if (els[i] === 'O' || els[i] === 'N') ligAcceptors.push(coords[i]);
  }

  const pushH = (pos, parentIdx) => {
    const hIdx = outElements.length;
    outElements.push('H');
    outCoords.push(pos);
    fixedMask.push(0);
    if (parentIdx != null) bonds.push([parentIdx, hIdx]);
    localChecker.add(pos);
  };

  for (let i = 0; i < n; i++) {
    const nh = assignedH[i];
    if (nh <= 0) continue;
    const el = els[i], c = coords[i], nbs = adj[i], deg = nbs.length;
    const hLen = el === 'O' ? LEN_OH
      : el === 'N' ? LEN_NH
      : el === 'S' ? LEN_SH
      : el === 'P' ? LEN_PH
      : hyb[i] === 'sp' ? LEN_CH_SP
      : hyb[i] === 'sp2' ? LEN_CH_SP2
      : LEN_CH_SP3;

    if (deg === 0) {
      // Isolated atom (e.g. CH4, NH3, H2O)
      const dirs = [
        [1, 1, 1], [1, -1, -1], [-1, 1, -1], [-1, -1, 1],
      ].map(vUnit);
      for (let k = 0; k < Math.min(nh, 4); k++) pushH(vAdd(c, vScale(dirs[k], hLen)), i);
      continue;
    }

    if (deg === 3 && nh === 1) {
      pushH(placeSp3OneH(c, coords[nbs[0]], coords[nbs[1]], coords[nbs[2]], hLen), i);
    } else if (deg === 2 && nh === 1) {
      if (hyb[i] === 'sp2' || aromaticAtom[i]) {
        pushH(placeTrigonalH(c, coords[nbs[0]], coords[nbs[1]], hLen), i);
      } else {
        // Tetrahedral 1 H (e.g. secondary amine R2NH): pick best of the two tetrahedral slots
        const [p1, p2] = placeSp3TwoH(c, coords[nbs[0]], coords[nbs[1]], hLen, localChecker);
        const d1 = localChecker.minDistExcludingParent(p1, c);
        const d2 = localChecker.minDistExcludingParent(p2, c);
        pushH(d1 >= d2 ? p1 : p2, i);
      }
    } else if (deg === 2 && nh === 2) {
      for (const p of placeSp3TwoH(c, coords[nbs[0]], coords[nbs[1]], hLen, localChecker)) pushH(p, i);
    } else if (deg === 1) {
      const bIdx = nbs[0];
      const bCoord = coords[bIdx];
      const refIdx = adj[bIdx].find((k) => k !== i);
      const refCoord = refIdx != null ? coords[refIdx] : null;
      if (nh === 1) {
        if (hyb[i] === 'sp') {
          pushH(placeLinearH(c, bCoord, hLen), i);
        } else {
          const ang = el === 'S' ? 96 : (hyb[i] === 'sp2' ? 120 : 109.5);
          pushH(placeSingleRotatableH(c, bCoord, refCoord, hLen, ang, localChecker, ligAcceptors), i);
        }
      } else if (nh === 2) {
        if (hyb[i] === 'sp2') {
          for (const p of placeSp2PairH(c, bCoord, refCoord, hLen)) pushH(p, i);
        } else {
          // Neutral primary amine -NH2: pick 2 least-clashing tetrahedral positions
          const triad = placeSp3ThreeH(c, bCoord, refCoord, hLen, localChecker);
          const scored = triad.map((p) => ({ p, d: localChecker.minDistExcludingParent(p, c) }))
            .sort((a, b) => b.d - a.d);
          pushH(scored[0].p, i);
          pushH(scored[1].p, i);
        }
      } else if (nh >= 3) {
        for (const p of placeSp3ThreeH(c, bCoord, refCoord, hLen, localChecker)) pushH(p, i);
      }
    }
  }

  return {
    elements: outElements,
    coordinates: outCoords,
    fixedMask,
    charge: formalCharges.reduce((s, v) => s + (v ?? 0), 0),
    addedH: outElements.length - n,
    bonds,
  };
}

// ---- Segment Splitting & Active-Site Pocket Cropping ----
function splitChainSegments(chain) {
  const segments = [];
  let cur = [];
  for (let i = 0; i < chain.residues.length; i++) {
    const res = chain.residues[i];
    if (cur.length) {
      const prev = cur[cur.length - 1];
      const prevC = prev.byName.get('C')?.coord;
      const curN = res.byName.get('N')?.coord;
      // Split by actual 3D peptide geometry (d(C_prev, N_cur) > 2.2 Å or missing backbone atom), not blindly by seq_id delta
      if (!prevC || !curN || vDist(prevC, curN) > 2.2) {
        segments.push(cur);
        cur = [];
      }
    }
    cur.push(res);
  }
  if (cur.length) segments.push(cur);
  return segments;
}

export function cropActiveSitePocket(parsed, ligandKey = null, radiusA = 6.5) {
  if (!parsed?.ligands?.length) {
    throw new Error('No bound ligand detected to crop an active-site pocket around.');
  }
  const lig = ligandKey
    ? parsed.ligands.find((l) => l.key === ligandKey)
    : [...parsed.ligands].sort((a, b) => b.heavyCount - a.heavyCount)[0];
  if (!lig) throw new Error(`Ligand "${ligandKey}" not found.`);

  const ligHeavy = lig.atoms.filter((a) => a.element !== 'H').map((a) => a.coord);
  const r2 = radiusA * radiusA;
  const rBridge2 = (radiusA + 2.0) * (radiusA + 2.0);
  const minLigDist2 = (res) => {
    let best = Infinity;
    for (const a of res.atoms) {
      if (a.element === 'H') continue;
      for (const lp of ligHeavy) {
        const d2 = vDist2(a.coord, lp);
        if (d2 < best) best = d2;
      }
    }
    return best;
  };

  let totalResidues = 0;
  let keptResidues = 0;
  const croppedChains = [];

  for (const chain of parsed.chains) {
    const resList = chain.residues;
    totalResidues += chain.residueCount;
    const dists2 = resList.map(minLigDist2);
    const keep = dists2.map((d2) => d2 <= r2);
    // Always bridge 1-residue covalently bonded gaps so adjacent NME and ACE caps can never collide on the same CA
    for (let i = 1; i < resList.length - 1; i++) {
      if (!keep[i] && keep[i - 1] && keep[i + 1]) {
        const pC = resList[i - 1].byName.get('C')?.coord;
        const cN = resList[i].byName.get('N')?.coord;
        const cC = resList[i].byName.get('C')?.coord;
        const nN = resList[i + 1].byName.get('N')?.coord;
        const covalentlyBridged = pC && cN && cC && nN && vDist(pC, cN) < 2.2 && vDist(cC, nN) < 2.2;
        if (covalentlyBridged || dists2[i] <= rBridge2) {
          keep[i] = true;
        }
      }
    }
    const kept = [];
    for (let i = 0; i < resList.length; i++) {
      if (!keep[i]) continue;
      const r = resList[i];
      const prevWasCut = i > 0 && !keep[i - 1] && !CAP_RESNAMES.has(r.resName);
      const nextWasCut = i < resList.length - 1 && !keep[i + 1] && !CAP_RESNAMES.has(r.resName);
      // Borrow real adjacent backbone coords from original protein for clash-free ACE / NME caps!
      let prevCapGeom = null;
      if (prevWasCut) {
        const pr = resList[i - 1];
        const pC = pr.byName.get('C')?.coord, pO = pr.byName.get('O')?.coord, pCA = pr.byName.get('CA')?.coord;
        const rN = r.byName.get('N')?.coord;
        if (pC && pO && pCA && rN && vDist(pC, rN) < 2.25) {
          prevCapGeom = { C: [...pC], O: [...pO], CH3: [...pCA] };
        }
      }
      let nextCapGeom = null;
      if (nextWasCut) {
        const nr = resList[i + 1];
        const nN = nr.byName.get('N')?.coord, nCA = nr.byName.get('CA')?.coord;
        const rC = r.byName.get('C')?.coord;
        if (nN && nCA && rC && vDist(rC, nN) < 2.25) {
          nextCapGeom = { N: [...nN], CH3: [...nCA] };
        }
      }
      kept.push({
        ...r,
        capN: prevWasCut,
        capC: nextWasCut,
        prevCapGeom,
        nextCapGeom,
      });
      if (!CAP_RESNAMES.has(r.resName)) keptResidues++;
    }
    if (kept.length) {
      croppedChains.push({
        ...chain,
        residues: kept,
        residueCount: kept.filter((r) => !CAP_RESNAMES.has(r.resName)).length,
        heavyCount: kept.reduce((s, r) => s + r.atoms.filter((a) => a.element !== 'H').length, 0),
      });
    }
  }

  // Keep ions and catalytic waters within radiusA of the ligand
  const keptIons = parsed.ions.filter((ion) =>
    ligHeavy.some((lp) => vDist2(ion.atom.coord, lp) <= r2)
  );
  const keptWaters = parsed.waters
    .map((w) => {
      const oAtom = w.atoms.find((a) => a.element === 'O');
      if (!oAtom) return null;
      let bestD2 = Infinity;
      for (const lp of ligHeavy) {
        const d2 = vDist2(oAtom.coord, lp);
        if (d2 < bestD2) bestD2 = d2;
      }
      return bestD2 <= r2 ? { w, d2: bestD2 } : null;
    })
    .filter(Boolean)
    .sort((a, b) => a.d2 - b.d2)
    .slice(0, 20)
    .map((entry) => entry.w);

  const heavyAtomCount = croppedChains.reduce((s, c) => s + c.heavyCount, 0)
    + lig.heavyCount
    + keptIons.length
    + keptWaters.length;

  return {
    ...parsed,
    name: `${parsed.name} (${radiusA.toFixed(1)} Å pocket)`,
    chains: croppedChains,
    ligands: [lig],
    ions: keptIons,
    waters: keptWaters,
    cell: null,
    heavyAtomCount,
    hydrogenCount: 0,
    totalAtomCount: heavyAtomCount,
    needsProtonation: true,
    isCroppedPocket: true,
    pocketRadiusA: radiusA,
    ligandKey: lig.key,
    keptResidues,
    totalResidues,
  };
}

// ---- Fast Spatial Geometry / Clash Audit & Metal Coordination Helper ----
export function auditGeometry(elements, coordinates) {
  const n = elements.length;
  const cellSize = 2.6;
  const grid = new Map();
  const key = (ix, iy, iz) => `${ix},${iy},${iz}`;
  let minDist2 = Infinity;
  let minHeavyDist2 = Infinity;
  let clashCount = 0;

  for (let i = 0; i < n; i++) {
    const p = coordinates[i];
    const ix = Math.floor(p[0] / cellSize);
    const iy = Math.floor(p[1] / cellSize);
    const iz = Math.floor(p[2] / cellSize);
    const isHi = elements[i] === 'H';
    for (let dx = -1; dx <= 1; dx++) {
      for (let dy = -1; dy <= 1; dy++) {
        for (let dz = -1; dz <= 1; dz++) {
          const bucket = grid.get(key(ix + dx, iy + dy, iz + dz));
          if (!bucket) continue;
          for (let b = 0; b < bucket.length; b++) {
            const j = bucket[b];
            const d2 = vDist2(p, coordinates[j]);
            if (d2 < minDist2) minDist2 = d2;
            if (!isHi && elements[j] !== 'H' && d2 < minHeavyDist2) minHeavyDist2 = d2;
            if (d2 < 0.80 * 0.80) clashCount++;
          }
        }
      }
    }
    const k = key(ix, iy, iz);
    let bucket = grid.get(k);
    if (!bucket) { bucket = []; grid.set(k, bucket); }
    bucket.push(i);
  }
  return {
    minDistA: Number.isFinite(minDist2) ? Math.sqrt(minDist2) : null,
    minHeavyDistA: Number.isFinite(minHeavyDist2) ? Math.sqrt(minHeavyDist2) : null,
    clashCount,
  };
}

export function measureMetalCoordinations(coordinates, metalCoordinations = []) {
  return metalCoordinations.map((mc) => ({
    ...mc,
    distA: vDist(coordinates[mc.metalIndex], coordinates[mc.ligIndex]),
  }));
}

// ---- Full Biomolecular Protonator ----
export function protonateBiomol(parsed, options = {}) {
  const {
    pH = 7.4,
    capCropped = Boolean(parsed.isCroppedPocket),
    neutralInternalBreaks = true,
    includeWaters = 'auto',
    includeIons = true,
    keepExistingH = false,
    histidineState = 'auto',
  } = options;

  const doIncludeWaters = includeWaters === true
    || (includeWaters === 'auto' && parsed.waters.length > 0 && parsed.waters.length <= 20);

  // Seed global spatial checker, metal list, and H-bond acceptor list from all included heavy atoms
  const allHeavyCoords = [];
  const acceptors = [];
  const metalCoords = [];
  for (const chain of parsed.chains) {
    for (const res of chain.residues) {
      for (const a of res.atoms) {
        if (a.element === 'H') continue;
        allHeavyCoords.push(a.coord);
        if (a.element === 'O' || a.element === 'N') acceptors.push(a.coord);
      }
    }
  }
  for (const lig of parsed.ligands) {
    for (const a of lig.atoms) {
      if (a.element === 'H') continue;
      allHeavyCoords.push(a.coord);
      if (a.element === 'O' || a.element === 'N') acceptors.push(a.coord);
    }
  }
  if (includeIons) {
    for (const ion of parsed.ions) {
      allHeavyCoords.push(ion.atom.coord);
      if (METAL_ELEMENTS.has(ion.atom.element)) metalCoords.push(ion.atom.coord);
    }
  }
  if (doIncludeWaters) {
    for (const w of parsed.waters) {
      const oAtom = w.atoms.find((a) => a.element === 'O');
      if (oAtom) {
        allHeavyCoords.push(oAtom.coord);
        acceptors.push(oAtom.coord);
      }
    }
  }
  const checker = new SpatialChecker(allHeavyCoords);

  // Detect disulfide bridges across all CYS SG atoms (S-S < 2.30 Å -> CYX, no thiol H)
  const cysSGs = [];
  for (const chain of parsed.chains) {
    for (const res of chain.residues) {
      if (res.resName === 'CYS') {
        const sg = res.byName.get('SG');
        if (sg) cysSGs.push({ res, coord: sg.coord });
      }
    }
  }
  const disulfideSet = new Set();
  const disulfideBonds = [];
  const disulfidePairs = [];
  for (let i = 0; i < cysSGs.length; i++) {
    for (let j = i + 1; j < cysSGs.length; j++) {
      const d2 = vDist2(cysSGs[i].coord, cysSGs[j].coord);
      if (d2 < 2.30 * 2.30) disulfidePairs.push({ i, j, d2 });
    }
  }
  disulfidePairs.sort((a, b) => a.d2 - b.d2);
  for (const { i, j, d2 } of disulfidePairs) {
    if (disulfideSet.has(cysSGs[i].res) || disulfideSet.has(cysSGs[j].res)) continue;
    disulfideSet.add(cysSGs[i].res);
    disulfideSet.add(cysSGs[j].res);
    disulfideBonds.push({
      a: `${cysSGs[i].res.chainId}:${cysSGs[i].res.resName}${cysSGs[i].res.seqId}`,
      b: `${cysSGs[j].res.chainId}:${cysSGs[j].res.resName}${cysSGs[j].res.seqId}`,
      distA: Math.sqrt(d2),
    });
  }

  const elements = [];
  const coordinates = [];
  const fixedMask = [];
  const atomLabels = [];
  let addedHydrogenCount = 0;
  let addedHeavyCount = 0;
  let internalBreakCount = 0;

  const pushHeavy = (el, coord, isOriginal = true, label = '') => {
    const idx = elements.length;
    elements.push(el);
    coordinates.push([coord[0], coord[1], coord[2]]);
    fixedMask.push(isOriginal ? 1 : 0);
    atomLabels.push(label);
    if (!isOriginal) {
      addedHeavyCount++;
      checker.add(coord);
    }
    return idx;
  };
  const pushH = (coord, label = '') => {
    const idx = elements.length;
    elements.push('H');
    coordinates.push([coord[0], coord[1], coord[2]]);
    fixedMask.push(0);
    atomLabels.push(label);
    addedHydrogenCount++;
    checker.add(coord);
    return idx;
  };

  const chainReports = [];
  const proteinAtomIndices = [];
  let proteinCharge = 0;

  // 1. Protonate protein polymer chains
  for (const chain of parsed.chains) {
    const segments = splitChainSegments(chain);
    let chainQ = 0;
    let chainHAdded = 0;
    let chainInternalBreaks = 0;
    const hBefore = addedHydrogenCount;
    const startIdx = elements.length;

    for (let sIdx = 0; sIdx < segments.length; sIdx++) {
      const seg = segments[sIdx];
      if (sIdx > 0) {
        internalBreakCount++;
        chainInternalBreaks++;
      }
      for (let rIdx = 0; rIdx < seg.length; rIdx++) {
        const res = seg[rIdx];
        const isFirst = rIdx === 0;
        const isLast = rIdx === seg.length - 1;
        const prevRes = !isFirst ? seg[rIdx - 1] : null;
        const nextRes = !isLast ? seg[rIdx + 1] : null;
        const isCapRes = CAP_RESNAMES.has(res.resName);
        const resTag = `${res.origResName}${res.seqId}`;

        // Emit heavy atoms of this residue (skip existing H unless keepExistingH)
        const heavyOfRes = res.atoms.filter((a) => a.element !== 'H');
        for (const a of heavyOfRes) {
          pushHeavy(a.element, a.coord, true, `${resTag}.${a.atomName}`);
        }

        // Handle existing ACE / NME cap residues directly
        if (isCapRes) {
          if (res.resName === 'ACE') {
            const ch3 = res.byName.get('CH3')?.coord ?? res.byName.get('CA')?.coord;
            const c = res.byName.get('C')?.coord;
            const o = res.byName.get('O')?.coord;
            if (ch3 && c) for (const p of placeSp3ThreeH(ch3, c, o, LEN_CH_SP3, checker)) pushH(p);
          } else {
            const nC = res.byName.get('N')?.coord;
            const ch3 = res.byName.get('CH3')?.coord ?? res.byName.get('C')?.coord ?? res.byName.get('CA')?.coord;
            const prevC = prevRes?.byName.get('C')?.coord;
            if (nC && prevC && ch3) pushH(placeTrigonalH(nC, prevC, ch3, LEN_NH));
            if (ch3 && nC) for (const p of placeSp3ThreeH(ch3, nC, prevC, LEN_CH_SP3, checker)) pushH(p);
          }
          continue;
        }

        const N = res.byName.get('N')?.coord;
        const CA = res.byName.get('CA')?.coord;
        const C = res.byName.get('C')?.coord;
        const O = res.byName.get('O')?.coord;
        const CB = res.byName.get('CB')?.coord;
        const OXT = res.byName.get('OXT')?.coord;

        // N-terminal / internal chain-break / backbone amide handling
        const isInternalNBreak = isFirst && sIdx > 0;
        const wantCapN = isFirst && (res.capN || (capCropped && sIdx > 0));
        if (isFirst && N && CA) {
          if (wantCapN) {
            const ace = res.prevCapGeom ?? synthesizeACE(N, CA, C);
            pushHeavy('C', ace.C, false, `${resTag}.ACE_C`);
            pushHeavy('O', ace.O, false, `${resTag}.ACE_O`);
            pushHeavy('C', ace.CH3, false, `${resTag}.ACE_CH3`);
            for (const p of placeSp3ThreeH(ace.CH3, ace.C, ace.O, LEN_CH_SP3, checker)) pushH(p);
            if (res.resName !== 'PRO') {
              pushH(placeTrigonalH(N, ace.C, CA, LEN_NH));
            }
          } else if (isInternalNBreak && neutralInternalBreaks) {
            // Internal chain break: cap neutrally (-NH2 or Pro -NH-) so no spurious +1 NH3+ appears inside a fold/active site
            if (res.resName === 'PRO') {
              const CD = res.byName.get('CD')?.coord;
              if (CD) {
                const [p1, p2] = placeSp3TwoH(N, CA, CD, LEN_NH, checker);
                pushH(checker.minDistExcludingParent(p1, N) >= checker.minDistExcludingParent(p2, N) ? p1 : p2);
              }
            } else {
              const triad = placeSp3ThreeH(N, CA, C, LEN_NH, checker);
              const scored = triad
                .map((p) => ({ p, d: checker.minDistExcludingParent(p, N) }))
                .sort((a, b) => b.d - a.d);
              pushH(scored[0].p);
              pushH(scored[1].p);
            }
          } else if (res.resName === 'PRO') {
            const CD = res.byName.get('CD')?.coord;
            if (CD) {
              if (pH < 9.5) {
                for (const p of placeSp3TwoH(N, CA, CD, LEN_NH, checker)) pushH(p);
                chainQ += 1;
              } else {
                const [p1, p2] = placeSp3TwoH(N, CA, CD, LEN_NH, checker);
                pushH(checker.minDistExcludingParent(p1, N) >= checker.minDistExcludingParent(p2, N) ? p1 : p2);
              }
            }
          } else {
            if (pH < 8.5) {
              for (const p of placeSp3ThreeH(N, CA, C, LEN_NH, checker)) pushH(p);
              chainQ += 1;
            } else {
              const triad = placeSp3ThreeH(N, CA, C, LEN_NH, checker);
              const scored = triad
                .map((p) => ({ p, d: checker.minDistExcludingParent(p, N) }))
                .sort((a, b) => b.d - a.d);
              pushH(scored[0].p);
              pushH(scored[1].p);
            }
          }
        } else if (!isFirst && N && CA && res.resName !== 'PRO') {
          const prevC = prevRes?.byName.get('C')?.coord;
          if (prevC) pushH(placeTrigonalH(N, prevC, CA, LEN_NH));
        }

        // Backbone CA–H (exact L-chirality for all non-GLY residues!)
        if (CA && N && C) {
          if (res.resName === 'GLY') {
            for (const p of placeSp3TwoH(CA, N, C, LEN_CH_SP3, checker)) pushH(p);
          } else if (CB) {
            pushH(placeSp3OneH(CA, N, C, CB, LEN_CH_SP3));
          } else {
            pushH(placeLAlphaHWithoutCB(CA, N, C, LEN_CH_SP3));
          }
        }

        // Sidechain hydrogens & charge
        chainQ += protonateSidechain(
          res,
          { pH, disulfide: disulfideSet.has(res), checker, acceptors, histidineState, metalCoords },
          pushH,
        );

        // C-terminal / internal chain-break handling
        const isInternalCBreak = isLast && sIdx < segments.length - 1;
        const wantCapC = isLast && (res.capC || (capCropped && sIdx < segments.length - 1));
        if (isLast && C && CA && O) {
          if (wantCapC) {
            const nme = res.nextCapGeom ?? synthesizeNME(C, CA, O);
            pushHeavy('N', nme.N, false, `${resTag}.NME_N`);
            pushHeavy('C', nme.CH3, false, `${resTag}.NME_CH3`);
            pushH(placeTrigonalH(nme.N, C, nme.CH3, LEN_NH));
            for (const p of placeSp3ThreeH(nme.CH3, nme.N, C, LEN_CH_SP3, checker)) pushH(p);
          } else if (isInternalCBreak && neutralInternalBreaks && !OXT) {
            // Internal chain break: neutral aldehyde -C(=O)H (zero spurious COO- charge, zero extra OXT clash)
            pushH(placeTrigonalH(C, CA, O, LEN_CH_SP2));
          } else {
            let oxtCoord = OXT;
            if (!oxtCoord) {
              oxtCoord = synthesizeOXT(C, CA, O);
              pushHeavy('O', oxtCoord, false, `${resTag}.OXT`);
            }
            if (pH < 3.1) {
              pushH(placeSingleRotatableH(oxtCoord, C, O, LEN_OH, 110, checker, acceptors, [0, 180]));
            } else {
              chainQ -= 1;
            }
          }
        }
      }
    }

    const endIdx = elements.length;
    for (let k = startIdx; k < endIdx; k++) proteinAtomIndices.push(k);
    chainHAdded = addedHydrogenCount - hBefore;
    proteinCharge += chainQ;
    chainReports.push({
      chainId: chain.chainId,
      residues: chain.residueCount,
      segments: segments.length,
      internalBreaks: chainInternalBreaks,
      atoms: endIdx - startIdx,
      addedH: chainHAdded,
      charge: chainQ,
      sequence: chain.sequence,
    });
  }

  // 2. Protonate bound HETATM ligands (and inter-residue phosphodiesters on nucleic acids)
  const NUCLEIC_RES = new Set(['DA', 'DT', 'DG', 'DC', 'DI', 'DU', 'A', 'U', 'G', 'C', 'I']);
  const nucP = [];
  const nucO3 = [];
  for (let li = 0; li < parsed.ligands.length; li++) {
    const lig = parsed.ligands[li];
    if (!NUCLEIC_RES.has(String(lig.resName || '').toUpperCase())) continue;
    for (const a of lig.atoms) {
      const nm = String(a.atomName || '').toUpperCase();
      if (a.element === 'P' && nm === 'P') nucP.push({ li, coord: a.coord });
      else if (a.element === 'O' && (nm === "O3'" || nm === 'O3*')) nucO3.push({ li, coord: a.coord });
    }
  }
  const ligandReports = [];
  for (let li = 0; li < parsed.ligands.length; li++) {
    const lig = parsed.ligands[li];
    const startIdx = elements.length;
    const ligHeavyAtoms = lig.atoms.filter((a) => a.element !== 'H');
    let fixedZeroHIndices = null;
    let bridgingPhosphates = null;
    if (NUCLEIC_RES.has(String(lig.resName || '').toUpperCase()) && nucP.length && nucO3.length) {
      for (let hi = 0; hi < ligHeavyAtoms.length; hi++) {
        const a = ligHeavyAtoms[hi];
        const nm = String(a.atomName || '').toUpperCase();
        if (a.element === 'O' && (nm === "O3'" || nm === 'O3*')) {
          if (nucP.some((p) => p.li !== li && vDist(a.coord, p.coord) < 1.9)) {
            (fixedZeroHIndices ||= []).push(hi);
          }
        } else if (a.element === 'P' && nm === 'P') {
          if (nucO3.some((o) => o.li !== li && vDist(a.coord, o.coord) < 1.9)) {
            (bridgingPhosphates ||= new Set()).add(hi);
          }
        }
      }
    }
    const resLig = protonateLigand(lig, { pH, checker, acceptors, keepExistingH, fixedZeroHIndices, bridgingPhosphates });
    for (let i = 0; i < resLig.elements.length; i++) {
      elements.push(resLig.elements[i]);
      coordinates.push(resLig.coordinates[i]);
      fixedMask.push(resLig.fixedMask[i]);
      const aName = i < ligHeavyAtoms.length ? ligHeavyAtoms[i].atomName : `H${i - ligHeavyAtoms.length + 1}`;
      atomLabels.push(`${lig.resName}.${aName}`);
    }
    addedHydrogenCount += resLig.addedH;
    const endIdx = elements.length;
    const indices = [];
    for (let k = startIdx; k < endIdx; k++) indices.push(k);
    ligandReports.push({
      key: lig.key,
      resName: lig.resName,
      chainId: lig.chainId,
      seqId: lig.seqId,
      heavyAtoms: lig.heavyCount,
      atoms: endIdx - startIdx,
      addedH: resLig.addedH,
      charge: resLig.charge,
      formula: computeHillFormula(resLig.elements),
      indices,
      structure: {
        id: `ligand-${lig.resName.toLowerCase()}-${lig.chainId}${lig.seqId}`,
        name: `${lig.resName} (bound ligand from ${parsed.name})`,
        formula: computeHillFormula(resLig.elements),
        charge: resLig.charge,
        multiplicity: defaultMultiplicity(resLig.elements, resLig.charge),
        elements: resLig.elements,
        coordinates: resLig.coordinates,
        bonds: resLig.bonds,
        fixedMask: Uint8Array.from(resLig.fixedMask),
        source: `Extracted bound ligand ${lig.resName} (${lig.chainId}:${lig.seqId}) from ${parsed.name}, protonated at pH ${pH}.`,
      },
    });
  }

  // 3. Ions
  const ionReports = [];
  const ionAtomIndices = [];
  let ionCharge = 0;
  if (includeIons) {
    for (const ion of parsed.ions) {
      const idx = pushHeavy(ion.atom.element, ion.atom.coord, true, `${ion.atom.element}(${ion.chainId})`);
      ionAtomIndices.push(idx);
      ionCharge += ion.formalCharge;
      ionReports.push({
        key: ion.key,
        resName: ion.resName,
        element: ion.atom.element,
        charge: ion.formalCharge,
        index: idx,
      });
    }
  }

  // 4. Catalytic / active-site waters and bridging hydroxides (respect explicit formalCharge = -1 for μ-OH⁻)
  let waterCount = 0;
  let waterCharge = 0;
  const waterAtomIndices = [];
  const waterReports = [];
  if (doIncludeWaters) {
    for (const w of parsed.waters) {
      const oAtom = w.atoms.find((a) => a.element === 'O');
      if (!oAtom) continue;
      const oIdx = pushHeavy('O', oAtom.coord, true, `${w.resName}.${oAtom.atomName}`);
      waterAtomIndices.push(oIdx);
      const hAtoms = w.atoms.filter((a) => a.element === 'H');
      const isHydroxide = oAtom.formalCharge === -1 || w.resName === 'OH' || w.resName === 'OHX';
      if (isHydroxide) {
        let h1Idx;
        if (keepExistingH && hAtoms.length >= 1) {
          h1Idx = pushHeavy('H', hAtoms[0].coord, true, `${w.resName}.H1`);
        } else {
          // Orient OH⁻ hydrogen away from coordinating metals and towards H-bond acceptors
          const [cand1, cand2] = placeWaterHydrogens(oAtom.coord, checker, acceptors, metalCoords);
          const minMetalDist = (pt) => metalCoords.length
            ? Math.min(...metalCoords.map((m) => vDist(pt, m)))
            : 10;
          const hBest = minMetalDist(cand1) >= minMetalDist(cand2) ? cand1 : cand2;
          h1Idx = pushH(hBest, `${w.resName}.H1`);
        }
        waterAtomIndices.push(h1Idx);
        waterCharge -= 1;
        waterReports.push({ key: w.key, resName: w.resName, indices: [oIdx, h1Idx], charge: -1 });
      } else {
        let h1Idx, h2Idx;
        if (keepExistingH && hAtoms.length >= 2) {
          h1Idx = pushHeavy('H', hAtoms[0].coord, true, `${w.resName}.H1`);
          h2Idx = pushHeavy('H', hAtoms[1].coord, true, `${w.resName}.H2`);
        } else {
          const [h1, h2] = placeWaterHydrogens(oAtom.coord, checker, acceptors, metalCoords);
          h1Idx = pushH(h1, `${w.resName}.H1`);
          h2Idx = pushH(h2, `${w.resName}.H2`);
        }
        waterAtomIndices.push(h1Idx, h2Idx);
        waterReports.push({ key: w.key, resName: w.resName, indices: [oIdx, h1Idx, h2Idx], charge: 0 });
      }
      waterCount++;
    }
  }

  // Detect primary metal-ligand coordination shell (N/O/S donors within 2.70 Å)
  const metalCoordinations = [];
  const coordDonors = new Set(['N', 'O', 'S']);
  for (const ion of ionReports) {
    if (!METAL_ELEMENTS.has(ion.element)) continue;
    const mc = coordinates[ion.index];
    for (let j = 0; j < elements.length; j++) {
      if (j === ion.index || !coordDonors.has(elements[j])) continue;
      const d2 = vDist2(mc, coordinates[j]);
      if (d2 <= 2.70 * 2.70) {
        metalCoordinations.push({
          metalIndex: ion.index,
          metalElement: ion.element,
          metalKey: ion.key,
          ligIndex: j,
          ligElement: elements[j],
          ligLabel: atomLabels[j] || `${elements[j]}${j + 1}`,
          distA: Math.sqrt(d2),
        });
      }
    }
  }
  const geometryAudit = auditGeometry(elements, coordinates);

  const ligandCharge = ligandReports.reduce((s, l) => s + l.charge, 0);
  const totalCharge = proteinCharge + ligandCharge + ionCharge + waterCharge;
  const formula = computeHillFormula(elements);
  const electrons = electronCount(elements, totalCharge);
  const multiplicity = defaultMultiplicity(elements, totalCharge);

  // Fragment split metadata for instant Pocket Binding Energy (primary ligand vs holo receptor+ions+catalytic waters)
  const primaryLigand = ligandReports.length
    ? [...ligandReports].sort((a, b) => b.heavyAtoms - a.heavyAtoms)[0]
    : null;
  const receptorIndices = [...proteinAtomIndices, ...ionAtomIndices, ...waterAtomIndices];
  const fragmentSplit = primaryLigand && receptorIndices.length > 0
    ? {
        ligandKey: primaryLigand.key,
        ligandName: primaryLigand.resName,
        idxA: primaryLigand.indices,
        idxB: receptorIndices,
        chargeA: primaryLigand.charge,
        chargeB: proteinCharge + ionCharge + waterCharge,
      }
    : null;

  return {
    id: `biomol-${parsed.name.toLowerCase().replace(/[^a-z0-9]+/g, '-').replace(/^-|-$/g, '') || 'design'}`,
    name: parsed.name,
    formula,
    charge: totalCharge,
    multiplicity,
    elements,
    coordinates,
    source: `${parsed.format.toUpperCase()} design (${parsed.chains.length} chain${parsed.chains.length === 1 ? '' : 's'}, ${parsed.ligands.length} ligand${parsed.ligands.length === 1 ? '' : 's'}) protonated in browser at pH ${pH} (+${addedHydrogenCount} H${addedHeavyCount ? `, +${addedHeavyCount} cap/OXT heavy atoms` : ''}, Q = ${totalCharge >= 0 ? '+' : ''}${totalCharge} e).`,
    biomol: {
      format: parsed.format,
      pH,
      isCroppedPocket: Boolean(parsed.isCroppedPocket),
      pocketRadiusA: parsed.pocketRadiusA ?? null,
      keptResidues: parsed.keptResidues ?? null,
      totalResidues: parsed.totalResidues ?? null,
      originalHeavyCount: parsed.heavyAtomCount,
      addedHydrogenCount,
      addedHeavyCount,
      internalBreakCount,
      disulfideBonds,
      metalCoordinations,
      geometryAudit,
      fixedMask: Uint8Array.from(fixedMask),
      electrons,
      chargeBreakdown: {
        total: totalCharge,
        protein: proteinCharge,
        ligands: ligandCharge,
        ions: ionCharge,
        ...(waterCharge ? { waters: waterCharge } : {}),
      },
      chainReports,
      ligandReports,
      ionReports,
      waterReports,
      waterCount,
      proteinAtomIndices,
      ionAtomIndices,
      waterAtomIndices,
      fragmentSplit,
      meanBfactor: parsed.meanBfactor,
      looksLikePlddt: parsed.looksLikePlddt,
    },
  };
}

// ---- Constrained H-Only L-BFGS Relaxation (Heavy Atoms Fixed) ----
function dotArr(a, b) {
  let s = 0;
  for (let i = 0; i < a.length; i++) s += a[i] * b[i];
  return s;
}
function maxAtomNormMasked(forces, fixedMask) {
  let max = 0;
  const n = forces.length / 3;
  for (let i = 0; i < n; i++) {
    if (fixedMask && fixedMask[i]) continue;
    const m = Math.hypot(forces[3 * i], forces[3 * i + 1], forces[3 * i + 2]);
    if (m > max) max = m;
  }
  return max;
}
function triplesFromFlat(x) {
  const n = x.length / 3;
  const out = new Array(n);
  for (let i = 0; i < n; i++) out[i] = [x[3 * i], x[3 * i + 1], x[3 * i + 2]];
  return out;
}

export async function relaxHydrogensConstrained(
  structure,
  {
    model = 'so3lr-tauri-s',
    engine = 'webgpu',
    steps = 20,
    fmax = 0.05,
    maxStep = 0.08,
    fixedMask = null,
    onProgress = null,
    control = null,
    evaluator = null,
  } = {},
) {
  const n = structure.elements.length;
  const mask = fixedMask ?? structure.biomol?.fixedMask
    ?? Uint8Array.from(structure.elements, (el) => (el === 'H' ? 0 : 1));
  const freeCount = mask.reduce((s, f) => s + (f ? 0 : 1), 0);
  const charge = structure.cell ? 0 : (structure.charge ?? 0);
  const multiplicity = structure.cell ? 1 : (structure.multiplicity ?? defaultMultiplicity(structure.elements, charge));
  const z = structure.elements.map((el) => symbols.indexOf(el));
  const x = Float64Array.from(structure.coordinates.flat());

  let ownedEvaluator = null;
  let evaluate = evaluator;
  if (!evaluate) {
    const { createForceEvaluator } = await import('./browser-force.mjs');
    ownedEvaluator = createForceEvaluator(model, z, charge, {
      engine,
      multiplicity,
      cell: structure.cell ?? null,
      barostat: false,
      task: 'energy',
    });
    evaluate = ownedEvaluator;
  }

  const t0 = typeof performance !== 'undefined' ? performance.now() : Date.now();
  const maskedForces = (rawF) => {
    const out = new Float64Array(3 * n);
    for (let i = 0; i < n; i++) {
      if (mask[i]) continue;
      out[3 * i] = rawF[3 * i];
      out[3 * i + 1] = rawF[3 * i + 1];
      out[3 * i + 2] = rawF[3 * i + 2];
    }
    return out;
  };

  try {
    let state = await evaluate(x);
    const initialEnergy = state.energy;
    const initialFmaxAll = maxAtomNormMasked(state.forces, null);
    let f = maskedForces(state.forces);
    let fmaxH = maxAtomNormMasked(f, mask);
    let step = 0;

    if (freeCount > 0 && fmaxH > fmax) {
      const history = [];
      let prevF = null, disp = null;
      while (step < steps && fmaxH > fmax) {
        if (control?.isCancelled?.()) break;
        if (prevF && disp) {
          const dg = new Float64Array(3 * n);
          for (let k = 0; k < 3 * n; k++) dg[k] = prevF[k] - f[k];
          const curv = dotArr(disp, dg);
          if (curv > 1e-12) {
            history.push({ disp, dg, invCurv: 1 / curv });
            if (history.length > 12) history.shift();
          }
        }
        const dir = f.slice();
        const alpha = new Float64Array(history.length);
        for (let h = history.length - 1; h >= 0; h--) {
          const p = history[h];
          alpha[h] = dotArr(p.disp, dir) * p.invCurv;
          for (let k = 0; k < dir.length; k++) dir[k] -= alpha[h] * p.dg[k];
        }
        for (let k = 0; k < dir.length; k++) dir[k] /= 70;
        for (let h = 0; h < history.length; h++) {
          const p = history[h];
          const beta = dotArr(p.dg, dir) * p.invCurv;
          for (let k = 0; k < dir.length; k++) dir[k] += (alpha[h] - beta) * p.disp[k];
        }
        // Zero out any numerical drift on fixed heavy atoms
        for (let i = 0; i < n; i++) {
          if (mask[i]) { dir[3 * i] = 0; dir[3 * i + 1] = 0; dir[3 * i + 2] = 0; }
        }
        const stepNorm = maxAtomNormMasked(dir, mask);
        const scale = stepNorm > maxStep ? maxStep / stepNorm : 1;
        disp = new Float64Array(3 * n);
        for (let k = 0; k < 3 * n; k++) {
          disp[k] = dir[k] * scale;
          x[k] += disp[k];
        }
        prevF = f;
        state = await evaluate(x);
        f = maskedForces(state.forces);
        fmaxH = maxAtomNormMasked(f, mask);
        step++;
        onProgress?.({
          step,
          total: steps,
          energy: state.energy,
          deltaE_kcal: (state.energy - initialEnergy) * EV_TO_KCAL_MOL,
          fmaxH,
          fmaxAll: maxAtomNormMasked(state.forces, null),
          coordinates: triplesFromFlat(x),
        });
      }
    }

    const elapsed_s = ((typeof performance !== 'undefined' ? performance.now() : Date.now()) - t0) / 1000;
    return {
      coordinates: triplesFromFlat(x),
      initialEnergy,
      finalEnergy: state.energy,
      deltaE_kcal: (state.energy - initialEnergy) * EV_TO_KCAL_MOL,
      initialFmaxAll,
      finalFmaxAll: maxAtomNormMasked(state.forces, null),
      fmaxH,
      stepsRun: step,
      converged: fmaxH <= fmax,
      freeAtoms: freeCount,
      partial_charges: state.partial_charges ? Array.from(state.partial_charges) : null,
      hirshfeld_ratios: state.hirshfeld_ratios ? Array.from(state.hirshfeld_ratios) : null,
      forces: state.forces ? triplesFromFlat(state.forces) : null,
      energy_components: state.energy_components ?? null,
      engine: state.engine,
      elapsed_s,
    };
  } finally {
    if (ownedEvaluator) await ownedEvaluator.free().catch(() => {});
  }
}

// Fast all-atom (or two-phase constrained + all-atom) L-BFGS relaxation for RFD4 designs & solvated boxes.
// Uses WebGPU gpu.optimize fast path when available, with exact JS L-BFGS fallback.
export async function relaxDesignStructure(
  structure,
  {
    model = 'so3lr-tauri-s',
    engine = 'webgpu',
    constrainedSteps = 0,
    fixedMask = null,
    steps = 35,
    fmax = 0.05,
    maxStep = 0.12,
    referenceCoords = null,
    onProgress = null,
    control = null,
  } = {},
) {
  const { createForceEvaluator } = await import('./browser-force.mjs');
  const n = structure.elements.length;
  const charge = structure.cell ? 0 : (structure.charge ?? 0);
  const multiplicity = structure.cell ? 1 : (structure.multiplicity ?? defaultMultiplicity(structure.elements, charge));
  const z = structure.elements.map((el) => symbols.indexOf(el));
  const ref = referenceCoords ?? structure.coordinates;
  const totalSteps = Math.max(0, constrainedSteps) + Math.max(0, steps);
  const t0 = typeof performance !== 'undefined' ? performance.now() : Date.now();

  const evaluate = createForceEvaluator(model, z, charge, {
    engine,
    multiplicity,
    cell: structure.cell ?? null,
    barostat: false,
    task: 'relax',
  });

  try {
    let curCoords = structure.coordinates.map((p) => [...p]);
    let initialState = await evaluate(Float64Array.from(curCoords.flat()));
    const initialEnergy = initialState.energy;
    const initialFmax = maxAtomNormMasked(initialState.forces, null);
    let stepsRun = 0;
    let lastState = initialState;

    // Phase 1 (optional): Constrained solvent/H relaxation keeping solute heavy atoms fixed
    if (constrainedSteps > 0 && fixedMask) {
      const p1 = await relaxHydrogensConstrained(
        { ...structure, coordinates: curCoords },
        {
          model,
          engine,
          steps: constrainedSteps,
          fmax: Math.max(fmax, 0.15),
          maxStep: Math.min(maxStep, 0.08),
          fixedMask,
          evaluator: evaluate,
          control,
          onProgress: (p) => {
            onProgress?.({
              phase: 'constrained',
              step: p.step,
              total: totalSteps,
              energy: p.energy,
              deltaE_kcal: (p.energy - initialEnergy) * EV_TO_KCAL_MOL,
              fmax: p.fmaxH,
              coordinates: p.coordinates,
            });
          },
        },
      );
      curCoords = p1.coordinates;
      stepsRun += p1.stepsRun;
      lastState = await evaluate(Float64Array.from(curCoords.flat()));
    }

    // Phase 2: All-atom L-BFGS (WebGPU single-submission fast path when available)
    if (steps > 0 && maxAtomNormMasked(lastState.forces, null) > fmax && !control?.isCancelled?.()) {
      const x = Float64Array.from(curCoords.flat());
      const gpu = lastState.engine === 'webgpu' ? await evaluate.webgpu?.() : null;
      let ranGpu = false;
      if (gpu?.optimize) {
        try {
          let lastFrame = null;
          await gpu.optimize({
            x,
            forces: lastState.forces,
            steps,
            fmax,
            record: (s) => s === steps || s % 5 === 0,
            ...control,
          }, (frame) => {
            lastFrame = frame;
            onProgress?.({
              phase: 'all-atom',
              step: stepsRun + frame.step,
              total: totalSteps,
              energy: frame.energy,
              deltaE_kcal: (frame.energy - initialEnergy) * EV_TO_KCAL_MOL,
              fmax: maxAtomNormMasked(frame.forces, null),
              coordinates: triplesFromFlat(frame.x),
            });
          });
          if (lastFrame) {
            curCoords = triplesFromFlat(lastFrame.x);
            stepsRun += lastFrame.step;
            lastState = {
              energy: lastFrame.energy,
              forces: lastFrame.forces,
              partial_charges: lastFrame.partial_charges,
              hirshfeld_ratios: lastFrame.hirshfeld_ratios,
              energy_components: lastFrame.energy_components,
              engine: 'webgpu',
            };
            ranGpu = true;
          }
        } catch (err) {
          if (err?.cancelled || control?.isCancelled?.()) throw err;
        }
      }
      if (!ranGpu) {
        const zeroMask = new Uint8Array(n);
        const p2 = await relaxHydrogensConstrained(
          { ...structure, coordinates: curCoords },
          {
            model,
            engine,
            steps,
            fmax,
            maxStep,
            fixedMask: zeroMask,
            evaluator: evaluate,
            control,
            onProgress: (p) => {
              onProgress?.({
                phase: 'all-atom',
                step: stepsRun + p.step,
                total: totalSteps,
                energy: p.energy,
                deltaE_kcal: (p.energy - initialEnergy) * EV_TO_KCAL_MOL,
                fmax: p.fmaxH,
                coordinates: p.coordinates,
              });
            },
          },
        );
        curCoords = p2.coordinates;
        stepsRun += p2.stepsRun;
        lastState = await evaluate(Float64Array.from(curCoords.flat()));
      }
    }

    // Compute heavy-atom displacement RMSD on solute atoms (respecting focus_range if solvated)
    const solEnd = structure.focus_range?.[1] ?? n;
    let sumSq = 0, heavyN = 0;
    for (let i = 0; i < solEnd; i++) {
      if (structure.elements[i] === 'H') continue;
      sumSq += vDist2(curCoords[i], ref[i]);
      heavyN++;
    }
    const heavyRmsdA = heavyN > 0 ? Math.sqrt(sumSq / heavyN) : 0;
    const finalFmax = maxAtomNormMasked(lastState.forces, null);
    const elapsed_s = ((typeof performance !== 'undefined' ? performance.now() : Date.now()) - t0) / 1000;
    const metalBefore = structure.biomol?.metalCoordinations?.length
      ? measureMetalCoordinations(ref, structure.biomol.metalCoordinations)
      : [];
    const metalAfter = structure.biomol?.metalCoordinations?.length
      ? measureMetalCoordinations(curCoords, structure.biomol.metalCoordinations)
      : [];

    return {
      coordinates: curCoords,
      initialEnergy,
      finalEnergy: lastState.energy,
      deltaE_kcal: (lastState.energy - initialEnergy) * EV_TO_KCAL_MOL,
      initialFmax,
      finalFmax,
      heavyRmsdA,
      stepsRun,
      converged: finalFmax <= fmax,
      metalBefore,
      metalAfter,
      partial_charges: lastState.partial_charges ? Array.from(lastState.partial_charges) : null,
      hirshfeld_ratios: lastState.hirshfeld_ratios ? Array.from(lastState.hirshfeld_ratios) : null,
      forces: lastState.forces ? triplesFromFlat(lastState.forces) : null,
      energy_components: lastState.energy_components ?? null,
      engine: lastState.engine,
      elapsed_s,
    };
  } finally {
    await evaluate.free().catch(() => {});
  }
}
