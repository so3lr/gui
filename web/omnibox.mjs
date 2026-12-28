// Molecule Omnibox & Universal Structure Parsers (SDF/MOL, PDB, CIF, VASP POSCAR/CONTCAR, XYZ/extXYZ).
// Offline ~30-molecule dictionary first, then CORS-enabled PubChem PUG REST 3D SDF (falling back to
// canonical SMILES -> smiles-browser.mjs), RCSB PDB, and COD CIF lookups.
import { defaultMultiplicity, symbols } from './atomic-data.mjs';
import { lattice } from './cell.mjs';
import { atomLimits, parseTrajectoryXYZ, parseXYZ, validate } from './chemistry.mjs';

const SUPPORTED = new Set(symbols.slice(1));
const UPPER_TO_SYMBOL = new Map(symbols.slice(1).map(s => [s.toUpperCase(), s]));
const TWO_LETTER_METALS = new Set([
  'LI', 'BE', 'NA', 'MG', 'AL', 'SI', 'CL', 'AR', 'CA', 'SC', 'TI', 'CR', 'MN', 'FE', 'CO', 'NI',
  'CU', 'ZN', 'GA', 'GE', 'AS', 'SE', 'BR', 'KR', 'RB', 'SR', 'ZR', 'NB', 'MO', 'TC', 'RU', 'RH',
  'PD', 'AG', 'CD', 'IN', 'SN', 'SB', 'TE', 'XE', 'CS', 'BA', 'LA', 'CE', 'PR', 'ND', 'PM', 'SM',
  'EU', 'GD', 'TB', 'DY', 'HO', 'ER', 'TM', 'YB', 'LU', 'HF', 'TA', 'RE', 'OS', 'IR', 'PT', 'AU',
  'HG', 'TL', 'PB', 'BI', 'PO', 'AT', 'HE', 'NE',
]);

// Build staggered D5d ferrocene [Fe(C5H5)2] in exact 3D coordinates (21 atoms, Å)
// so it loads instantaneously offline with accurate organometallic sandwich geometry.
function makeFerroceneCoords() {
  const elements = ['Fe'];
  const coordinates = [[0, 0, 0]];
  const zRing = 1.66;
  const rC = 1.43 / (2 * Math.sin(Math.PI / 5)); // ~1.216 Å
  const rH = rC + 1.08;
  for (let ring = 0; ring < 2; ring++) {
    const z = ring === 0 ? zRing : -zRing;
    const phase = ring === 0 ? 0 : Math.PI / 5;
    for (let k = 0; k < 5; k++) {
      const a = phase + (2 * Math.PI * k) / 5;
      elements.push('C');
      coordinates.push([+(rC * Math.cos(a)).toFixed(4), +(rC * Math.sin(a)).toFixed(4), z]);
      elements.push('H');
      coordinates.push([+(rH * Math.cos(a)).toFixed(4), +(rH * Math.sin(a)).toFixed(4), z]);
    }
  }
  return { elements, coordinates };
}

// Exact Oh-symmetric cubane (C8H8, C–C = 1.572 Å, C–H = 1.09 Å) so strained cage loads instantly offline.
function makeCubaneCoords() {
  const elements = [], coordinates = [];
  const c = 1.572 / 2, h = c + 1.09 / Math.sqrt(3);
  for (const sx of [-1, 1]) for (const sy of [-1, 1]) for (const sz of [-1, 1]) {
    elements.push('C'); coordinates.push([+(sx * c).toFixed(4), +(sy * c).toFixed(4), +(sz * c).toFixed(4)]);
    elements.push('H'); coordinates.push([+(sx * h).toFixed(4), +(sy * h).toFixed(4), +(sz * h).toFixed(4)]);
  }
  return { elements, coordinates };
}

export const OFFLINE_MOLECULES = {
  caffeine: { name: 'Caffeine', smiles: 'Cn1cnc2c1c(=O)n(C)c(=O)n2C' },
  ibuprofen: { name: 'Ibuprofen', smiles: 'CC(C)Cc1ccc(C(C)C(=O)O)cc1' },
  acetaminophen: { name: 'Acetaminophen', smiles: 'CC(=O)Nc1ccc(O)cc1' },
  paracetamol: { name: 'Paracetamol', smiles: 'CC(=O)Nc1ccc(O)cc1' },
  tylenol: { name: 'Acetaminophen', smiles: 'CC(=O)Nc1ccc(O)cc1' },
  dopamine: { name: 'Dopamine', smiles: 'NCCc1ccc(O)c(O)c1' },
  serotonin: { name: 'Serotonin', smiles: 'NCCc1c[nH]c2ccc(O)cc12' },
  adrenaline: { name: 'Adrenaline', smiles: 'CNC[C@H](O)c1ccc(O)c(O)c1' },
  epinephrine: { name: 'Epinephrine', smiles: 'CNC[C@H](O)c1ccc(O)c(O)c1' },
  ethanol: { name: 'Ethanol', smiles: 'CCO' },
  methanol: { name: 'Methanol', smiles: 'CO' },
  acetone: { name: 'Acetone', smiles: 'CC(=O)C' },
  benzene: { name: 'Benzene', smiles: 'c1ccccc1' },
  toluene: { name: 'Toluene', smiles: 'Cc1ccccc1' },
  water: { name: 'Water', smiles: 'O' },
  methane: { name: 'Methane', smiles: 'C' },
  ammonia: { name: 'Ammonia', smiles: 'N' },
  urea: { name: 'Urea', smiles: 'NC(=O)N' },
  glucose: { name: 'D-Glucose', smiles: 'OC[C@H]1OC(O)[C@H](O)[C@@H](O)[C@@H]1O' },
  sucrose: { name: 'Sucrose', smiles: 'OC[C@H]1O[C@](CO)(O[C@H]2O[C@H](CO)[C@@H](O)[C@H](O)[C@H]2O)[C@@H](O)[C@@H]1O' },
  cubane: { name: 'Cubane', smiles: 'C12C3C4C1C5C2C3C45', direct: makeCubaneCoords },
  adamantane: { name: 'Adamantane', smiles: 'C1C2CC3CC1CC(C2)C3' },
  atp: { name: 'ATP', smiles: 'Nc1ncnc2c1ncn2[C@@H]1O[C@H](COP(=O)(O)OP(=O)(O)OP(=O)(O)O)[C@@H](O)[C@H]1O' },
  nicotine: { name: 'Nicotine', smiles: 'CN1CCC[C@H]1c1cccnc1' },
  penicillin: { name: 'Penicillin G', smiles: 'CC1(C)S[C@@H]2[C@H](NC(=O)Cc3ccccc3)C(=O)N2[C@H]1C(=O)O' },
  'penicillin g': { name: 'Penicillin G', smiles: 'CC1(C)S[C@@H]2[C@H](NC(=O)Cc3ccccc3)C(=O)N2[C@H]1C(=O)O' },
  morphine: { name: 'Morphine', smiles: 'CN1CC[C@]23c4c5ccc(O)c4O[C@H]2[C@@H](O)C=C[C@H]3[C@H]1C5' },
  capsaicin: { name: 'Capsaicin', smiles: 'COc1cc(CNC(=O)CCCC/C=C/C(C)C)ccc1O' },
  vanillin: { name: 'Vanillin', smiles: 'COc1cc(C=O)ccc1O' },
  menthol: { name: 'L-Menthol', smiles: 'CC(C)[C@@H]1CC[C@@H](C)C[C@H]1O' },
  cholesterol: { name: 'Cholesterol', smiles: 'C[C@H](CCCC(C)C)[C@H]1CC[C@@H]2[C@@]1(CC[C@H]3[C@H]2CC=C4[C@@]3(CC[C@@H](C4)O)C)C' },
  taxol: { name: 'Paclitaxel (Taxol)', smiles: 'CC(=O)O[C@H]1C(=O)[C@@]2(C)[C@@H](O)C[C@H]3OC[C@@]3(OC(C)=O)[C@H]2[C@H](OC(=O)c2ccccc2)[C@]2(O)C[C@H](OC(=O)[C@H](O)[C@@H](NC(=O)c3ccccc3)c3ccccc3)C(C)=C1C2(C)C' },
  paclitaxel: { name: 'Paclitaxel (Taxol)', smiles: 'CC(=O)O[C@H]1C(=O)[C@@]2(C)[C@@H](O)C[C@H]3OC[C@@]3(OC(C)=O)[C@H]2[C@H](OC(=O)c2ccccc2)[C@]2(O)C[C@H](OC(=O)[C@H](O)[C@@H](NC(=O)c3ccccc3)c3ccccc3)C(C)=C1C2(C)C' },
  melatonin: { name: 'Melatonin', smiles: 'COc1ccc2[nH]cc(CCNC(C)=O)c2c1' },
  histamine: { name: 'Histamine', smiles: 'NCCc1c[nH]cn1' },
  glycine: { name: 'Glycine', smiles: 'NCC(=O)O' },
  alanine: { name: 'L-Alanine', smiles: 'C[C@H](N)C(=O)O' },
  tryptophan: { name: 'L-Tryptophan', smiles: 'N[C@@H](Cc1c[nH]c2ccccc12)C(=O)O' },
  ferrocene: { name: 'Ferrocene', direct: makeFerroceneCoords },
};

function cleanElement(raw) {
  if (!raw) return null;
  let s = String(raw).trim().replace(/[0-9+\-_.()'"*]/g, '');
  if (!s) return null;
  if (s.toUpperCase() === 'D' || s.toUpperCase() === 'T') return 'H';
  if (s.length > 2) s = s.slice(0, 2);
  const hit2 = UPPER_TO_SYMBOL.get(s.toUpperCase());
  if (hit2) return hit2;
  const hit1 = UPPER_TO_SYMBOL.get(s[0].toUpperCase());
  return hit1 ?? null;
}

function centerCoords(coordinates) {
  const n = coordinates.length || 1;
  const c = [0, 1, 2].map(k => coordinates.reduce((s, p) => s + p[k], 0) / n);
  return coordinates.map(p => [
    Math.round((p[0] - c[0]) * 1e6) / 1e6,
    Math.round((p[1] - c[1]) * 1e6) / 1e6,
    Math.round((p[2] - c[2]) * 1e6) / 1e6,
  ]);
}

function slugId(prefix, name) {
  const slug = String(name || 'structure').toLowerCase().replace(/[^a-z0-9]+/g, '-').replace(/^-|-$/g, '').slice(0, 32) || 'mol';
  return `${prefix}-${slug}`;
}

// Parse MDL V2000 or V3000 SDF/MOL using OpenChemLib's SDFileParser when available (inverting
// OCL's screen-Y/Z convention back to exact right-handed 3D coordinates), with a pure-JS fallback.
export function parseSDF(text, name = 'SDF molecule', { OCL = null, source = null } = {}) {
  if (typeof text !== 'string' || !text.trim()) throw new Error('The SDF/MOL file is empty.');
  const rawLines = text.replace(/\r\n?/g, '\n').split('\n');
  const firstTitle = (rawLines[0] || '').trim();
  const displayName = (name && name !== 'SDF molecule') ? name : (firstTitle || 'SDF molecule');

  let elements = null;
  let coordinates = null;
  let charge = 0;
  let radicals = 0;

  if (OCL?.SDFileParser) {
    try {
      const parser = new OCL.SDFileParser(text);
      if (parser.next()) {
        const mol = parser.getMolecule();
        const count = mol?.getAllAtoms?.() ?? 0;
        if (count >= 2 && count <= atomLimits.gpu) {
          const els = [], coords = [];
          const radD = OCL.Molecule?.cAtomRadicalStateD ?? 32;
          const radT = OCL.Molecule?.cAtomRadicalStateT ?? 48;
          let q = 0, r = 0;
          let zMin = Infinity, zMax = -Infinity;
          for (let i = 0; i < count; i++) {
            const z = mol.getAtomicNo(i);
            if (!(z >= 1 && z <= 85)) throw new Error(`Unsupported element atomic number ${z}.`);
            els.push(mol.getAtomLabel(i));
            const x = mol.getAtomX(i), y = -mol.getAtomY(i), zz = -mol.getAtomZ(i);
            if (zz < zMin) zMin = zz;
            if (zz > zMax) zMax = zz;
            coords.push([x, y, zz]);
            q += mol.getAtomCharge(i) || 0;
            const rad = mol.getAtomRadical?.(i) ?? 0;
            if (rad === radD) r += 1;
            else if (rad === radT) r += 2;
          }
          elements = els;
          coordinates = coords;
          charge = q;
          radicals = r;
        }
      }
    } catch {
      elements = null;
    }
  }

  if (!elements) {
    // Pure-JS V2000 / V3000 SDF/MOL parser
    const endIdx = rawLines.findIndex(l => l.startsWith('$$$$'));
    const block = endIdx >= 0 ? rawLines.slice(0, endIdx) : rawLines;
    const isV3000 = block.some(l => l.includes('V3000'));
    elements = [];
    coordinates = [];
    if (isV3000) {
      let inAtom = false;
      for (const line of block) {
        if (line.includes('BEGIN ATOM')) { inAtom = true; continue; }
        if (line.includes('END ATOM')) { inAtom = false; continue; }
        if (!inAtom) continue;
        const body = line.replace(/^M\s+V30\s+/, '').trim();
        const parts = body.split(/\s+/);
        if (parts.length < 5) continue;
        const el = cleanElement(parts[1]);
        const x = Number(parts[2]), y = Number(parts[3]), z = Number(parts[4]);
        if (!el || !Number.isFinite(x) || !Number.isFinite(y) || !Number.isFinite(z)) {
          throw new Error('Invalid V3000 atom line in SDF/MOL.');
        }
        elements.push(el);
        coordinates.push([x, y, z]);
        for (let k = 6; k < parts.length; k++) {
          const cm = /^CHG=([+-]?\d+)$/i.exec(parts[k]);
          if (cm) charge += Number(cm[1]);
        }
      }
    } else {
      if (block.length < 5) throw new Error('Invalid MDL V2000 SDF/MOL file.');
      const countsLine = block[3] || '';
      const nAtoms = parseInt(countsLine.slice(0, 3).trim(), 10);
      if (!Number.isInteger(nAtoms) || nAtoms < 2 || block.length < 4 + nAtoms) {
        throw new Error('Could not read the MDL V2000 atom count line.');
      }
      const chargeCodeMap = { 1: 3, 2: 2, 3: 1, 5: -1, 6: -2, 7: -3 };
      let legacyCharge = 0, hasMChg = false, mChgSum = 0;
      for (let i = 0; i < nAtoms; i++) {
        const line = block[4 + i];
        const x = parseFloat(line.slice(0, 10));
        const y = parseFloat(line.slice(10, 20));
        const z = parseFloat(line.slice(20, 30));
        const symRaw = line.slice(31, 34).trim();
        const el = cleanElement(symRaw);
        if (!el || !Number.isFinite(x) || !Number.isFinite(y) || !Number.isFinite(z)) {
          throw new Error(`Invalid atom record on SDF line ${5 + i}.`);
        }
        elements.push(el);
        coordinates.push([x, y, z]);
        const chgCode = parseInt(line.slice(36, 39).trim(), 10);
        if (chgCode in chargeCodeMap) legacyCharge += chargeCodeMap[chgCode];
      }
      for (let i = 4 + nAtoms; i < block.length; i++) {
        const line = block[i];
        if (line.startsWith('M  END')) break;
        if (line.startsWith('M  CHG')) {
          hasMChg = true;
          const nums = line.slice(6).trim().split(/\s+/).map(Number);
          const pairs = nums[0] || 0;
          for (let p = 0; p < pairs; p++) mChgSum += nums[2 + 2 * p] || 0;
        }
      }
      charge = hasMChg ? mChgSum : legacyCharge;
    }
  }

  charge = Math.max(-10, Math.min(10, Math.round(charge)));
  const centered = centerCoords(coordinates);
  const formula = validate({ elements, coordinates: centered, charge }, atomLimits.gpu);
  const baseMult = defaultMultiplicity(elements, charge);
  const maxMult = baseMult === 2 ? 10 : 11;
  const multiplicity = radicals > 0 && ((radicals + 1 - baseMult) & 1) === 0
    ? Math.min(maxMult, radicals + 1)
    : baseMult;
  const warning = !elements.includes('H') && elements.length > 2
    ? 'This SDF/MOL file has no explicit hydrogens.'
    : null;
  return {
    id: slugId('sdf', displayName),
    name: displayName,
    formula,
    charge,
    multiplicity,
    elements,
    coordinates: centered,
    ...(warning ? { warning } : {}),
    source: source || 'Imported from SDF/MOL coordinates (Å).',
  };
}

// Pure-JS PDB parser (ATOM / HETATM, first NMR model only, altLoc deduplication,
// element columns 77-78 with clean atom-name fallback, missing-hydrogen warning).
export function parsePDB(text, name = 'PDB structure', { source = null, source_url = null } = {}) {
  if (typeof text !== 'string' || !text.trim()) throw new Error('The PDB file is empty.');
  const lines = text.replace(/\r\n?/g, '\n').split('\n');
  let title = '';
  const elements = [];
  const coordinates = [];
  let charge = 0;
  const seenKeys = new Set();
  let modelCount = 0;

  for (const line of lines) {
    const rec = line.slice(0, 6).trim();
    if (rec === 'TITLE' && !title) {
      title = line.slice(10).trim();
      continue;
    }
    if (rec === 'MODEL') {
      modelCount++;
      if (modelCount > 1) break;
      continue;
    }
    if (rec === 'ENDMDL') break;
    if (rec !== 'ATOM' && rec !== 'HETATM') continue;

    const altLoc = line[16] || ' ';
    const atomName = line.slice(12, 16);
    const resName = line.slice(17, 20).trim();
    const chainId = line[21] || ' ';
    const resSeq = line.slice(22, 27).trim();
    const key = `${chainId}:${resSeq}:${resName}:${atomName.trim()}`;
    if (altLoc !== ' ' && altLoc !== 'A' && altLoc !== '1' && seenKeys.has(key)) continue;
    if (seenKeys.has(key) && altLoc !== ' ') continue;
    seenKeys.add(key);

    const x = parseFloat(line.slice(30, 38));
    const y = parseFloat(line.slice(38, 46));
    const z = parseFloat(line.slice(46, 54));
    if (!Number.isFinite(x) || !Number.isFinite(y) || !Number.isFinite(z)) continue;

    let el = cleanElement(line.slice(76, 78));
    if (!el) {
      const trimmed = atomName.trim();
      const firstTwo = atomName.slice(0, 2).trim().toUpperCase();
      if (rec === 'HETATM' && TWO_LETTER_METALS.has(firstTwo)) {
        el = UPPER_TO_SYMBOL.get(firstTwo);
      } else if (/^[0-9]?H/i.test(trimmed)) {
        el = 'H';
      } else {
        const letters = trimmed.replace(/[0-9]/g, '');
        if (rec === 'ATOM' && ['C', 'N', 'O', 'S', 'P', 'H'].includes(letters[0]?.toUpperCase())) {
          el = letters[0].toUpperCase();
        } else {
          el = cleanElement(letters);
        }
      }
    }
    if (!el || !SUPPORTED.has(el)) continue;

    const chgRaw = line.slice(78, 80).trim();
    if (/^[1-9][+-]$/.test(chgRaw)) {
      charge += (chgRaw[1] === '+' ? 1 : -1) * Number(chgRaw[0]);
    } else if (/^[+-][1-9]$/.test(chgRaw)) {
      charge += (chgRaw[0] === '+' ? 1 : -1) * Number(chgRaw[1]);
    }
    elements.push(el);
    coordinates.push([x, y, z]);
    if (elements.length > atomLimits.gpu) {
      throw new Error(`PDB structure exceeds the ${atomLimits.gpu.toLocaleString('en-US')}-atom browser limit.`);
    }
  }

  if (elements.length < 2) throw new Error('No valid ATOM/HETATM coordinates found in this PDB file.');
  charge = Math.max(-10, Math.min(10, Math.round(charge)));
  const centered = centerCoords(coordinates);
  const formula = validate({ elements, coordinates: centered, charge }, atomLimits.gpu);
  const multiplicity = defaultMultiplicity(elements, charge);
  const hasH = elements.includes('H');
  const displayName = (name && name !== 'PDB structure') ? name : (title || 'PDB structure');
  const warning = !hasH
    ? 'This X-ray PDB lacks explicit hydrogens — you can inspect it, but add hydrogens before running quantum dynamics.'
    : null;
  return {
    id: slugId('pdb', displayName),
    name: displayName,
    formula,
    charge,
    multiplicity,
    elements,
    coordinates: centered,
    ...(warning ? { warning } : {}),
    ...(source_url ? { source_url } : {}),
    source: source || `Imported from PDB (${elements.length} atoms${hasH ? '' : ', heavy atoms only'}).`,
  };
}

// Parse a single affine symmetry expression like "-x+1/2" or "y-x+2/3" into [cx, cy, cz, t].
function parseSymExpr(expr) {
  const s = expr.replace(/\s+/g, '').toLowerCase();
  const out = [0, 0, 0, 0];
  const terms = s.match(/[+-]?[^+-]+/g) || [];
  for (const raw of terms) {
    let sign = 1, tok = raw;
    if (tok[0] === '+') tok = tok.slice(1);
    else if (tok[0] === '-') { sign = -1; tok = tok.slice(1); }
    const axisIdx = tok.includes('x') ? 0 : tok.includes('y') ? 1 : tok.includes('z') ? 2 : -1;
    if (axisIdx >= 0) {
      const coeffStr = tok.replace(/[xyz]/, '').replace(/\*$/, '');
      const c = coeffStr ? (coeffStr.includes('/') ? (() => { const [a, b] = coeffStr.split('/').map(Number); return a / b; })() : Number(coeffStr)) : 1;
      out[axisIdx] += sign * c;
    } else if (tok.includes('/')) {
      const [a, b] = tok.split('/').map(Number);
      if (Number.isFinite(a) && Number.isFinite(b) && b !== 0) out[3] += sign * (a / b);
    } else {
      const n = Number(tok);
      if (Number.isFinite(n)) out[3] += sign * n;
    }
  }
  return out;
}

function parseSymOp(str) {
  const parts = String(str).replace(/^['"]|['"]$/g, '').split(',');
  if (parts.length !== 3) return null;
  return parts.map(parseSymExpr);
}

// Tokenize a CIF file while respecting single/double quoted strings, semicolon multiline blocks, and # comments.
function tokenizeCif(text) {
  const tokens = [];
  const lines = text.replace(/\r\n?/g, '\n').split('\n');
  let i = 0;
  while (i < lines.length) {
    const line = lines[i];
    if (line.startsWith(';')) {
      const buf = [line.slice(1)];
      i++;
      while (i < lines.length && !lines[i].startsWith(';')) { buf.push(lines[i]); i++; }
      tokens.push(buf.join('\n').trim());
      i++;
      continue;
    }
    let j = 0;
    const L = line.length;
    while (j < L) {
      while (j < L && (line[j] === ' ' || line[j] === '\t')) j++;
      if (j >= L || line[j] === '#') break;
      const ch = line[j];
      if (ch === '\'' || ch === '"') {
        const quote = ch;
        let k = j + 1;
        while (k < L) {
          if (line[k] === quote && (k + 1 >= L || line[k + 1] === ' ' || line[k + 1] === '\t')) break;
          k++;
        }
        tokens.push(line.slice(j + 1, k));
        j = k + 1;
      } else {
        let k = j;
        while (k < L && line[k] !== ' ' && line[k] !== '\t') k++;
        tokens.push(line.slice(j, k));
        j = k;
      }
    }
    i++;
  }
  return tokens;
}

function cifNum(raw) {
  if (raw == null || raw === '.' || raw === '?') return NaN;
  return Number(String(raw).replace(/\([^)]*\)$/, ''));
}

// Convert crystallographic cell parameters (a, b, c in Å; alpha, beta, gamma in deg) to 3x3 row-vector lattice.
export function cellFromParameters(a, b, c, alpha, beta, gamma) {
  const d2r = Math.PI / 180;
  const al = alpha * d2r, be = beta * d2r, ga = gamma * d2r;
  const cosA = Math.cos(al), cosB = Math.cos(be), cosG = Math.cos(ga), sinG = Math.sin(ga);
  if (!(a > 0 && b > 0 && c > 0 && Math.abs(sinG) > 1e-6)) throw new Error('Invalid CIF unit cell parameters.');
  const cx = c * cosB;
  const cy = (c * (cosA - cosB * cosG)) / sinG;
  const cz2 = c * c - cx * cx - cy * cy;
  if (!(cz2 > 1e-8)) throw new Error('Degenerate CIF unit cell angles.');
  const cz = Math.sqrt(cz2);
  const round = v => Math.abs(v) < 1e-12 ? 0 : Math.round(v * 1e8) / 1e8;
  return [
    [round(a), 0, 0],
    [round(b * cosG), round(b * sinG), 0],
    [round(cx), round(cy), round(cz)],
  ];
}

// Pure-JS Crystallographic Information File (.cif) parser supporting cell parameters,
// fractional or Cartesian coordinates, and automatic space-group symmetry expansion to P1.
export function parseCIF(text, name = 'CIF crystal', { source = null, source_url = null } = {}) {
  if (typeof text !== 'string' || !text.trim()) throw new Error('The CIF file is empty.');
  const tokens = tokenizeCif(text);
  const scalars = {};
  const loops = [];
  let idx = 0;
  while (idx < tokens.length) {
    const tok = tokens[idx];
    if (tok.toLowerCase() === 'loop_') {
      idx++;
      const headers = [];
      while (idx < tokens.length && tokens[idx].startsWith('_')) {
        headers.push(tokens[idx].toLowerCase());
        idx++;
      }
      const rows = [];
      const ncols = headers.length;
      while (idx < tokens.length) {
        const t = tokens[idx];
        const low = t.toLowerCase();
        if (low === 'loop_' || low.startsWith('data_') || t.startsWith('_')) break;
        if (ncols === 0) { idx++; continue; }
        if (idx + ncols > tokens.length) break;
        rows.push(tokens.slice(idx, idx + ncols));
        idx += ncols;
      }
      if (ncols > 0 && rows.length > 0) loops.push({ headers, rows });
    } else if (tok.startsWith('_')) {
      const key = tok.toLowerCase();
      if (idx + 1 < tokens.length && !tokens[idx + 1].startsWith('_') && tokens[idx + 1].toLowerCase() !== 'loop_') {
        scalars[key] = tokens[idx + 1];
        idx += 2;
      } else {
        idx++;
      }
    } else {
      idx++;
    }
  }

  const a = cifNum(scalars['_cell_length_a']);
  const b = cifNum(scalars['_cell_length_b']);
  const c = cifNum(scalars['_cell_length_c']);
  const alpha = cifNum(scalars['_cell_angle_alpha'] ?? '90');
  const beta = cifNum(scalars['_cell_angle_beta'] ?? '90');
  const gamma = cifNum(scalars['_cell_angle_gamma'] ?? '90');
  const hasCell = Number.isFinite(a) && Number.isFinite(b) && Number.isFinite(c);
  const cell = hasCell ? cellFromParameters(a, b, c, alpha, beta, gamma) : null;
  const lat = cell ? lattice(cell) : null;

  const atomLoop = loops.find(l => l.headers.some(h => h.startsWith('_atom_site_fract_x') || h.startsWith('_atom_site_cartn_x')));
  if (!atomLoop) throw new Error('No _atom_site coordinates found in this CIF file.');
  const H = atomLoop.headers;
  const col = k => H.indexOf(k);
  const symCol = col('_atom_site_type_symbol');
  const lblCol = col('_atom_site_label');
  const fxCol = col('_atom_site_fract_x'), fyCol = col('_atom_site_fract_y'), fzCol = col('_atom_site_fract_z');
  const cxCol = col('_atom_site_cartn_x'), cyCol = col('_atom_site_cartn_y'), czCol = col('_atom_site_cartn_z');
  const useFract = fxCol >= 0 && fyCol >= 0 && fzCol >= 0;
  if (!useFract && !(cxCol >= 0 && cyCol >= 0 && czCol >= 0)) {
    throw new Error('CIF _atom_site loop must contain fract_x/y/z or Cartn_x/y/z columns.');
  }
  if (useFract && !lat) throw new Error('CIF uses fractional coordinates but is missing _cell_length_a/b/c.');

  const symLoop = loops.find(l =>
    l.headers.includes('_symmetry_equiv_pos_as_xyz') || l.headers.includes('_space_group_symop_operation_xyz')
  );
  const symOps = [];
  if (symLoop && lat) {
    const sc = symLoop.headers.includes('_space_group_symop_operation_xyz')
      ? symLoop.headers.indexOf('_space_group_symop_operation_xyz')
      : symLoop.headers.indexOf('_symmetry_equiv_pos_as_xyz');
    for (const row of symLoop.rows) {
      const op = parseSymOp(row[sc]);
      if (op) symOps.push(op);
    }
  }
  if (!symOps.length) symOps.push([[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 1, 0]]);

  const asym = [];
  for (const row of atomLoop.rows) {
    const rawSym = (symCol >= 0 ? row[symCol] : '') || (lblCol >= 0 ? row[lblCol] : '');
    const el = cleanElement(rawSym);
    if (!el || !SUPPORTED.has(el)) continue;
    const x = cifNum(row[useFract ? fxCol : cxCol]);
    const y = cifNum(row[useFract ? fyCol : cyCol]);
    const z = cifNum(row[useFract ? fzCol : czCol]);
    if (!Number.isFinite(x) || !Number.isFinite(y) || !Number.isFinite(z)) continue;
    const f = useFract ? [x, y, z] : (lat ? lat.fractions([x, y, z]) : [x, y, z]);
    asym.push({ el, pos: f });
  }
  if (!asym.length) throw new Error('No valid atoms parsed from CIF _atom_site table.');

  const wrap1 = u => { const w = u - Math.floor(u); return w >= 1 - 1e-7 ? 0 : w; };
  const elements = [];
  const coordinates = [];
  if (lat) {
    const keptFract = [];
    for (const site of asym) {
      const [fx, fy, fz] = site.pos;
      for (const op of symOps) {
        const nf = [
          wrap1(op[0][0] * fx + op[0][1] * fy + op[0][2] * fz + op[0][3]),
          wrap1(op[1][0] * fx + op[1][1] * fy + op[1][2] * fz + op[1][3]),
          wrap1(op[2][0] * fx + op[2][1] * fy + op[2][2] * fz + op[2][3]),
        ];
        // Deduplicate symmetry-equivalent / disordered sites within 0.25 Å MIC
        let dup = false;
        for (let k = 0; k < keptFract.length; k++) {
          const kf = keptFract[k];
          let du = nf[0] - kf[0]; du -= Math.round(du);
          let dv = nf[1] - kf[1]; dv -= Math.round(dv);
          let dw = nf[2] - kf[2]; dw -= Math.round(dw);
          if (Math.abs(du) < 0.15 && Math.abs(dv) < 0.15 && Math.abs(dw) < 0.15) {
            const dc = lat.cart([du, dv, dw]);
            if (dc[0] * dc[0] + dc[1] * dc[1] + dc[2] * dc[2] < 0.0625) { dup = true; break; }
          }
        }
        if (dup) continue;
        keptFract.push(nf);
        const cart = lat.cart(nf);
        elements.push(site.el);
        coordinates.push([Math.round(cart[0] * 1e6) / 1e6, Math.round(cart[1] * 1e6) / 1e6, Math.round(cart[2] * 1e6) / 1e6]);
        if (elements.length > atomLimits.gpu) {
          throw new Error(`Expanded CIF unit cell exceeds the ${atomLimits.gpu.toLocaleString('en-US')}-atom browser limit.`);
        }
      }
    }
  } else {
    for (const site of asym) {
      elements.push(site.el);
      coordinates.push(site.pos);
    }
  }

  const formula = validate({ elements, coordinates, charge: 0 }, atomLimits.gpu);
  const cifName = scalars['_chemical_name_common'] || scalars['_chemical_name_mineral'] || scalars['_chemical_formula_sum'];
  const displayName = (name && name !== 'CIF crystal') ? name : (cifName || 'CIF crystal');
  return {
    id: slugId('cif', displayName),
    name: displayName,
    formula,
    charge: 0,
    multiplicity: 1,
    elements,
    coordinates,
    ...(cell ? { cell, pbc: [true, true, true], periodic: true } : {}),
    ...(source_url ? { source_url } : {}),
    source: source || `Imported from CIF (${elements.length} atoms${symOps.length > 1 ? `, expanded from ${asym.length} asymmetric sites` : ''}).`,
  };
}

// Pure-JS VASP POSCAR / CONTCAR parser (VASP 5 & VASP 4, Direct & Cartesian, Selective dynamics, negative volume scale).
export function parsePOSCAR(text, name = 'VASP POSCAR', { source = null } = {}) {
  if (typeof text !== 'string' || !text.trim()) throw new Error('The POSCAR file is empty.');
  const lines = text.replace(/\r\n?/g, '\n').split('\n').map(l => l.trim());
  if (lines.length < 8) throw new Error('Incomplete POSCAR/CONTCAR file.');
  const comment = lines[0] || 'VASP structure';
  const rawScale = Number(lines[1].split(/\s+/)[0]);
  if (!Number.isFinite(rawScale) || rawScale === 0) throw new Error('Invalid POSCAR scaling factor on line 2.');
  const rawCell = [2, 3, 4].map(i => {
    const nums = lines[i].split(/\s+/).slice(0, 3).map(Number);
    if (nums.length !== 3 || !nums.every(Number.isFinite)) throw new Error(`Invalid POSCAR lattice vector on line ${i + 1}.`);
    return nums;
  });
  let scale = rawScale;
  if (rawScale < 0) {
    const v0 = Math.abs(lattice(rawCell).volume);
    scale = Math.cbrt(-rawScale / v0);
  }
  const cell = rawCell.map(row => row.map(v => Math.round(v * scale * 1e8) / 1e8));
  const lat = lattice(cell);

  let cursor = 5;
  const line5Tokens = lines[cursor].split(/\s+/).filter(Boolean);
  let speciesNames, speciesCounts;
  if (line5Tokens.every(t => /^\d+$/.test(t))) {
    // VASP 4: element symbols come from comment line
    speciesCounts = line5Tokens.map(Number);
    speciesNames = comment.split(/\s+/).map(cleanElement).filter(Boolean).slice(0, speciesCounts.length);
    if (speciesNames.length !== speciesCounts.length) {
      throw new Error('VASP 4 POSCAR must list element symbols on line 1 or use VASP 5 species line.');
    }
    cursor += 1;
  } else {
    speciesNames = line5Tokens.map(cleanElement);
    if (speciesNames.some(s => !s || !SUPPORTED.has(s))) throw new Error('Unsupported element symbol in POSCAR species line.');
    cursor += 1;
    speciesCounts = lines[cursor].split(/\s+/).filter(Boolean).map(Number);
    if (speciesCounts.length !== speciesNames.length || !speciesCounts.every(n => Number.isInteger(n) && n >= 0)) {
      throw new Error('POSCAR species counts must match the element list.');
    }
    cursor += 1;
  }

  if (/^s/i.test(lines[cursor] || '')) cursor += 1; // Optional "Selective dynamics"
  const modeLine = (lines[cursor] || '').trim();
  const isDirect = /^d/i.test(modeLine);
  const isCart = /^[ck]/i.test(modeLine);
  if (!isDirect && !isCart) throw new Error('POSCAR coordinate mode must be Direct or Cartesian.');
  cursor += 1;

  const elements = [];
  for (let s = 0; s < speciesNames.length; s++) {
    for (let k = 0; k < speciesCounts[s]; k++) elements.push(speciesNames[s]);
  }
  if (elements.length < 2 || elements.length > atomLimits.gpu) {
    throw new Error(`POSCAR must contain 2 to ${atomLimits.gpu.toLocaleString('en-US')} atoms.`);
  }
  const coordinates = [];
  for (let i = 0; i < elements.length; i++) {
    const row = (lines[cursor + i] || '').split(/\s+/).slice(0, 3).map(Number);
    if (row.length !== 3 || !row.every(Number.isFinite)) {
      throw new Error(`Invalid POSCAR coordinate on atom ${i + 1}.`);
    }
    const cart = isDirect ? lat.cart(row) : row.map(v => v * scale);
    coordinates.push([Math.round(cart[0] * 1e6) / 1e6, Math.round(cart[1] * 1e6) / 1e6, Math.round(cart[2] * 1e6) / 1e6]);
  }

  const formula = validate({ elements, coordinates, charge: 0 }, atomLimits.gpu);
  const displayName = (name && name !== 'VASP POSCAR') ? name : (comment.slice(0, 48) || 'VASP POSCAR');
  return {
    id: slugId('poscar', displayName),
    name: displayName,
    formula,
    charge: 0,
    multiplicity: 1,
    elements,
    coordinates,
    cell,
    pbc: [true, true, true],
    periodic: true,
    source: source || `Imported from VASP POSCAR/CONTCAR (${elements.length} atoms, ${isDirect ? 'Direct' : 'Cartesian'}).`,
  };
}

// Auto-detect format from filename and content, returning either { kind: 'structure', structure }
// or { kind: 'trajectory', structure, result } for multi-frame XYZ/extXYZ files.
export function parseUniversalStructure(text, filename = '', { OCL = null } = {}) {
  const fn = String(filename || '').trim();
  const base = fn.split(/[\\/]/).pop() || '';
  const lower = base.toLowerCase();
  const stem = base.replace(/\.(?:extxyz|xyz|sdf|mol|pdb|ent|cif|vasp)$/i, '') || 'Imported structure';

  const looksPoscar = () => {
    const ls = text.replace(/\r\n?/g, '\n').split('\n').slice(0, 10).map(l => l.trim());
    return ls.length >= 8 && /^[+-]?\d+(?:\.\d+)?$/.test(ls[1]) && ls.slice(5, 9).some(l => /^(?:direct|cartesian|selective)/i.test(l));
  };

  if (lower.endsWith('.sdf') || lower.endsWith('.mol') || (!lower.endsWith('.xyz') && /M\s+END|V[23]000/.test(text))) {
    return { kind: 'structure', structure: parseSDF(text, stem, { OCL }) };
  }
  if (lower.endsWith('.cif') || /(?:^|\n)\s*_cell_length_a\b/i.test(text) || /(?:^|\n)\s*_atom_site_/i.test(text)) {
    return { kind: 'structure', structure: parseCIF(text, stem) };
  }
  if (lower.endsWith('.pdb') || lower.endsWith('.ent') || /(?:^|\n)(?:ATOM  |HETATM)/.test(text)) {
    return { kind: 'structure', structure: parsePDB(text, stem) };
  }
  if (lower === 'poscar' || lower === 'contcar' || lower.startsWith('poscar.') || lower.startsWith('contcar.') || lower.endsWith('.vasp') || looksPoscar()) {
    return { kind: 'structure', structure: parsePOSCAR(text, stem) };
  }
  // XYZ or extended XYZ (single frame or multi-frame)
  const firstNonEmpty = text.trimStart().split(/\r?\n/, 2);
  const count = Number((firstNonEmpty[0] || '').trim());
  const hasExtxyz = /\b(?:Lattice|Properties|pbc)\s*=/i.test(firstNonEmpty[1] || '');
  const nonEmptyLines = text.trim().split(/\r?\n/).length;
  if (lower.endsWith('.extxyz') || hasExtxyz || (Number.isInteger(count) && count >= 2 && nonEmptyLines >= 2 * (count + 2))) {
    const parsed = parseTrajectoryXYZ(text, { name: stem });
    if (parsed.result.frames.length === 1) {
      return { kind: 'structure', structure: parsed.structure };
    }
    return { kind: 'trajectory', structure: parsed.structure, result: parsed.result };
  }
  return { kind: 'structure', structure: parseXYZ(text, stem) };
}

// Resolve a Molecule Omnibox query:
// 1) COD ID (`cod:1500001`), 2) 4-character PDB ID (`1L2Y` / `pdb:1L2Y`),
// 3) matching built-in catalog item, 4) baked-in offline molecule table (~30 molecules),
// 5) CORS-enabled PubChem PUG REST 3D SDF -> canonical SMILES fallback, 6) raw SMILES fallback.
export async function resolveOmniboxQuery(
  rawQuery,
  {
    buildFromSmiles,
    loadOCL = null,
    catalogItems = [],
    fetchImpl = globalThis.fetch?.bind(globalThis),
    signal = undefined,
  } = {},
) {
  const q = String(rawQuery || '').trim();
  if (!q) throw new Error('Enter a molecule name, 4-letter PDB ID, cod:<id>, or SMILES.');

  // 1. Crystallography Open Database (COD) ID
  const codMatch = /^cod\s*[:# ]?\s*(\d{5,8})$/i.exec(q);
  if (codMatch) {
    const id = codMatch[1];
    if (!fetchImpl) throw new Error('Network fetch is unavailable for COD lookup.');
    const url = `https://www.crystallography.net/cod/${id}.cif`;
    const res = await fetchImpl(url, { signal });
    if (!res.ok) throw new Error(`COD entry ${id} could not be fetched (HTTP ${res.status}).`);
    const cifText = await res.text();
    return {
      kind: 'structure',
      structure: parseCIF(cifText, `COD ${id}`, {
        source: `Fetched from Crystallography Open Database (COD ${id}).`,
        source_url: `https://www.crystallography.net/cod/${id}.html`,
      }),
    };
  }

  // 2. 4-character PDB ID (always starts with 1-9, or explicit pdb:XXXX)
  const pdbMatch = /^(?:pdb\s*[:# ]?\s*)?([1-9][a-zA-Z0-9]{3})$/i.exec(q);
  if (pdbMatch) {
    const id = pdbMatch[1].toUpperCase();
    if (!fetchImpl) throw new Error('Network fetch is unavailable for PDB lookup.');
    const res = await fetchImpl(`https://files.rcsb.org/download/${id}.pdb`, { signal });
    if (!res.ok) throw new Error(`PDB ${id} was not found on RCSB (HTTP ${res.status}).`);
    const pdbText = await res.text();
    return {
      kind: 'structure',
      rawText: pdbText,
      filename: `${id}.pdb`,
      isPdb: true,
      structure: parsePDB(pdbText, `PDB ${id}`, {
        source: `Fetched from RCSB PDB (${id}).`,
        source_url: `https://www.rcsb.org/structure/${id}`,
      }),
    };
  }

  const norm = q.toLowerCase().replace(/[\s_-]+/g, ' ').trim();

  // 3. Built-in SO3LR catalog exact / alias match (skipping generic "water" so omnibox "water" builds H2O fast,
  // unless user types "water box" or "water-box-501").
  const catalogHit = catalogItems.find(item => {
    const idNorm = String(item.id || '').toLowerCase();
    const nameNorm = String(item.name || '').toLowerCase();
    if (norm === 'water' && idNorm === 'water-box-501') return false;
    return idNorm === norm || idNorm === q.toLowerCase() || nameNorm === norm
      || (norm === 'zif-8' && idNorm === 'zif8-co2-300')
      || (norm === 'zif8' && idNorm === 'zif8-co2-300')
      || (norm === 'chignolin' && idNorm === 'chignolin-water-1514')
      || ((norm === 'rna' || norm === 'tetraloop' || norm === 'uucg' || norm === 'cuucgg') && idNorm === 'rna-uucg-tetraloop')
      || ((norm === 'glycoprotein' || norm === 'glycan' || norm === 'calcitonin') && idNorm === 'glycoprotein-calcitonin')
      || ((norm === 'dmpc' || norm === 'bilayer' || norm === 'lipid bilayer' || norm === 'membrane') && idNorm === 'dmpc-bilayer-water')
      || ((norm === 'lipf6' || norm === 'electrolyte') && idNorm === 'lipf6-ec-dmc-420')
      || ((norm === 'fe(bpy)3' || norm === 'febpy3') && idNorm === 'fe-bpy3-spin')
      || (norm === 'stacked gc' && idNorm === 'stacked-gc');
  });
  if (catalogHit) {
    return { kind: 'example', item: catalogHit };
  }

  // 4. Baked-in instant offline dictionary (~30 molecules)
  const offline = OFFLINE_MOLECULES[norm];
  if (offline) {
    if (offline.direct) {
      const { elements, coordinates } = offline.direct();
      const formula = validate({ elements, coordinates, charge: 0 }, atomLimits.browser);
      return {
        kind: 'structure',
        structure: {
          id: slugId('mol', offline.name),
          name: offline.name,
          formula,
          charge: 0,
          multiplicity: defaultMultiplicity(elements, 0),
          elements,
          coordinates,
          source: `Built-in 3D geometry for ${offline.name} (offline instant lookup).`,
        },
      };
    }
    if (!buildFromSmiles) throw new Error('SMILES builder is unavailable.');
    const built = await buildFromSmiles(offline.smiles, signal);
    return {
      kind: 'structure',
      structure: {
        ...built,
        id: slugId('mol', offline.name),
        name: offline.name,
        source: `${offline.name} (offline instant lookup) · ${built.source}`,
      },
    };
  }

  // 5. If query has explicit SMILES syntax (brackets, bonds, branches, chirality, rings, or aliphatic chains like CCO), build directly.
  const looksLikeSmiles = !/\s/.test(q) && (
    /[=#@\[\]\\\/()]/.test(q)
    || (/^(?:[BCNOPSFIClBrIcnops0-9+-]+)$/.test(q) && /[0-9]/.test(q))
    || (q.length >= 3 && q.includes('C') && /^(?:Cl|Br|[BCNOPSFI])+$/.test(q))
  );
  if (looksLikeSmiles && buildFromSmiles) {
    try {
      const built = await buildFromSmiles(q, signal);
      return { kind: 'structure', structure: built };
    } catch {
      // Fall through to PubChem in case it's a chemical name with digits/hyphens like "2-butanol"
    }
  }

  // 6. CORS-enabled PubChem PUG REST 3D SDF -> canonical SMILES fallback
  if (fetchImpl) {
    const enc = encodeURIComponent(q);
    try {
      const sdfRes = await fetchImpl(
        `https://pubchem.ncbi.nlm.nih.gov/rest/pug/compound/name/${enc}/record/SDF/?record_type=3d`,
        { signal },
      );
      if (sdfRes.ok) {
        const sdfText = await sdfRes.text();
        const OCL = loadOCL ? await loadOCL().catch(() => null) : null;
        const prettyTitle = q.length <= 42 ? q.charAt(0).toUpperCase() + q.slice(1) : 'PubChem molecule';
        const structure = parseSDF(sdfText, prettyTitle, {
          OCL,
          source: `3D conformer fetched from PubChem PUG REST (${q}).`,
        });
        structure.source_url = `https://pubchem.ncbi.nlm.nih.gov/#query=${enc}`;
        return { kind: 'structure', structure };
      }
    } catch (err) {
      if (err?.name === 'AbortError') throw err;
    }

    try {
      const smiRes = await fetchImpl(
        `https://pubchem.ncbi.nlm.nih.gov/rest/pug/compound/name/${enc}/property/IsomericSMILES,CanonicalSMILES,Title/JSON`,
        { signal },
      );
      if (smiRes.ok) {
        const data = await smiRes.json();
        const props = data?.PropertyTable?.Properties?.[0];
        const smi = props?.IsomericSMILES || props?.CanonicalSMILES || props?.ConnectivitySMILES;
        if (smi && buildFromSmiles) {
          const built = await buildFromSmiles(smi, signal);
          const title = props?.Title || q;
          return {
            kind: 'structure',
            structure: {
              ...built,
              id: slugId('pubchem', title),
              name: title,
              source_url: `https://pubchem.ncbi.nlm.nih.gov/#query=${enc}`,
              source: `Resolved via PubChem (${title}) · ${built.source}`,
            },
          };
        }
      }
    } catch (err) {
      if (err?.name === 'AbortError') throw err;
    }
  }

  // 7. Final direct SMILES fallback
  if (buildFromSmiles && !/\s/.test(q)) {
    const built = await buildFromSmiles(q, signal);
    return { kind: 'structure', structure: built };
  }

  throw new Error(`Could not find "${q}" in PubChem, PDB, COD, or SMILES.`);
}
