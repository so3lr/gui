// Protein backbones and their secondary structure, found from elements and bonds alone: an XYZ
// file names no atoms or residues. The assignment is MDTraj's DSSP (vendor/mdtraj), which the
// trajectory analysis also uses.

// Eight-state DSSP; C is the original blank code.
export const secondaryClasses = {
  H: {name:'α-helix', color:'#c95715'}, G: {name:'3₁₀-helix', color:'#2879b3'},
  T: {name:'Turn', color:'#308451'}, C: {name:'Coil', color:'#686b70'},
  S: {name:'Bend', color:'#a77a18'}, I: {name:'π-helix', color:'#8e5ab0'},
  E: {name:'β-strand', color:'#25868c'}, B: {name:'β-bridge', color:'#ac5878'},
};

// SO3LR default secondary-structure classes keep α-helix ('H') and 3₁₀-helix ('G') distinct,
// while also supporting β-strands ('E') and optional PyMOL / Jmol 3-state palettes from py2Dmol.
export const cartoonClasses = ['H', 'G', 'E'];
export const cartoonLabels = { H: 'Helix', E: 'Sheet', C: 'Loop' };
export const cartoonClass = code => cartoonClasses.includes(code) ? code : 'C';

export const ssePalettes = {
  so3lr: { H: '#c95715', G: '#2879b3', E: '#25868c', C: '#a3a8b0', L: '#a0a0a0' },
  pymol: { H: '#e06060', G: '#e06060', E: '#f0d060', C: '#7ec87e', N: '#f0a05a', L: '#c878c8' },
  jmol:  { H: '#e864aa', G: '#e864aa', E: '#f0d060', C: '#ebebe6', N: '#96beeb', L: '#969696' },
};

export function cartoonColor(code, palette = 'so3lr') {
  const cls = cartoonClass(code);
  const table = ssePalettes[palette] ?? ssePalettes.so3lr;
  return table[cls] ?? table.C;
}

const LIGHTEN_FACTOR = 0.25;
const toHex2 = v => Math.max(0, Math.min(255, Math.round(v))).toString(16).padStart(2, '0');
const lightenRgb = (r, g, b, factor = LIGHTEN_FACTOR) => [
  Math.round(r * (1 - factor) + 255 * factor),
  Math.round(g * (1 - factor) + 255 * factor),
  Math.round(b * (1 - factor) + 255 * factor),
];
const lightenHex = (hex, factor = LIGHTEN_FACTOR) => {
  const [r, g, b] = lightenRgb(
    parseInt(hex.slice(1, 3), 16),
    parseInt(hex.slice(3, 5), 16),
    parseInt(hex.slice(5, 7), 16),
    factor,
  );
  return '#' + toHex2(r) + toHex2(g) + toHex2(b);
};

function hsvToRgb(h, s, v) {
  const c = v * s;
  const x = c * (1 - Math.abs(((h / 60) % 2) - 1));
  const m = v - c;
  let r = 0, g = 0, b = 0;
  if (h < 60) { r = c; g = x; }
  else if (h < 120) { r = x; g = c; }
  else if (h < 180) { g = c; b = x; }
  else if (h < 240) { g = x; b = c; }
  else if (h < 300) { r = x; b = c; }
  else { r = c; b = x; }
  return [Math.round((r + m) * 255), Math.round((g + m) * 255), Math.round((b + m) * 255)];
}

// Exact py2Dmol getRainbowColor: N-term blue (240°) to C-term red (0°), lightened by 0.25.
// Pre-quantized to 128 bins so rainbow mode shares cached atom sprites instead of generating
// thousands of unique 24-bit hex sprites.
const RAINBOW_BINS = 128;
const rainbowTable = Array.from({length: RAINBOW_BINS}, (_, i) => {
  const u = i / (RAINBOW_BINS - 1);
  const [r, g, b] = lightenRgb(...hsvToRgb(240 * (1 - u), 1.0, 1.0));
  return '#' + toHex2(r) + toHex2(g) + toHex2(b);
});
export function rainbowColor(t) {
  const u = Math.max(0, Math.min(1, Number.isFinite(t) ? t : 0));
  return rainbowTable[Math.round(u * (RAINBOW_BINS - 1))];
}

// Exact py2Dmol pymolColors lightened by LIGHTEN_FACTOR = 0.25.
const pymolColors = [
  '#33ff33', '#00ffff', '#ff33cc', '#ffff00', '#ff9999', '#e5e5e5', '#7f7fff', '#ff7f00',
  '#7fff7f', '#199999', '#ff007f', '#ffdd5e', '#8c3f99', '#b2b2b2', '#007fff', '#c4b200',
  '#8cb266', '#00bfbf', '#b27f7f', '#fcd1a5', '#ff7f7f', '#ffbfdd', '#7fffff', '#ffff7f',
  '#00ff7f', '#337fcc', '#d8337f', '#bfff3f', '#ff7fff', '#d8d8ff', '#3fffbf', '#b78c4c',
  '#339933', '#66b2b2', '#ba8c84', '#84bf00', '#b24c66', '#7f7f7f', '#3f3fa5', '#a5512b',
];
export const chainPalette = pymolColors.map(hex => lightenHex(hex));
export const chainColor = index => chainPalette[((index % chainPalette.length) + chainPalette.length) % chainPalette.length];

// Residues are N–CA–C(=O): CA an sp3 carbon bonded to one nitrogen and one carbonyl carbon (a
// carbon with three neighbours, one of them a terminal oxygen). Peptide bonds C→N chain them;
// chains of fewer than three residues are dropped. Small groups on either end of a chain (an
// acetyl or N-methyl cap) extend its trace and are hidden with the backbone.
//
// Returns null without a chain, else {chains, role, residues}: chains hold residues {n, ca, c,
// o, proline} plus the trace's end atoms (head, tail; null without a cap); role is per atom
// 0 not protein, 1 backbone or cap (drawn as the cartoon), 2 side chain (CA included when the
// residue has one), 3 a hydrogen on the protein.
export function findBackbone(elements, links) {
  const n = elements.length, adj = Array.from({length: n}, () => []);
  for (const [i, j] of links) { adj[i].push(j); adj[j].push(i); }
  const is = (i, symbol) => elements[i] === symbol;
  const oxygens = c => adj[c].filter(o => is(o, 'O') && adj[o].length === 1);
  const carbonyl = c => is(c, 'C') && adj[c].length === 3 && oxygens(c).length > 0;
  const found = [];
  for (let ca = 0; ca < n; ca++) {
    if (!is(ca, 'C') || adj[ca].length !== 4) continue;
    const N = adj[ca].filter(a => is(a, 'N')), C = adj[ca].filter(carbonyl);
    if (N.length === 1 && C.length === 1)
      found.push({n: N[0], ca, c: C[0], o: oxygens(C[0])[0], proline: !adj[N[0]].some(a => is(a, 'H'))});
  }
  const byN = new Map(found.map(r => [r.n, r])), byC = new Map(found.map(r => [r.c, r]));
  const next = r => byN.get(adj[r.c].find(a => byN.has(a) && a !== r.n));
  const following = new Set(found.map(next).filter(Boolean));
  const chains = [], seen = new Set();
  for (const start of [...found.filter(r => !following.has(r)), ...found]) {
    if (seen.has(start)) continue;
    const residues = [];
    for (let r = start; r && !seen.has(r); r = next(r)) { seen.add(r); residues.push(r); }
    if (residues.length >= 3) chains.push({residues, head: null, tail: null});
  }
  if (!chains.length) return null;

  const role = new Uint8Array(n);
  const backbone = new Set(chains.flatMap(({residues}) => residues.flatMap(r => [r.n, r.ca, r.c, r.o])));
  // atoms reachable from `from` without entering `stop`, or null past `limit` atoms
  const flood = (from, stop, limit) => {
    const stopSet = stop instanceof Set ? stop : new Set(stop);
    const out = [from], mark = new Set([from]);
    for (let k = 0; k < out.length; k++) for (const a of adj[out[k]]) {
      if (mark.has(a) || stopSet.has(a)) continue;
      mark.add(a); out.push(a);
      if (out.length > limit) return null;
    }
    return out;
  };
  for (const chain of chains) {
    const first = chain.residues[0], last = chain.residues.at(-1);
    const head = adj[first.n].find(a => carbonyl(a) && a !== first.ca && !byC.has(a));
    const tail = adj[last.c].find(a => is(a, 'N') && !byN.has(a));
    for (const [end, through, key] of [[head, first.n, 'head'], [tail, last.c, 'tail']]) {
      if (end === undefined) continue;
      const cap = flood(end, [through], 10);
      if (!cap) continue;
      cap.forEach(a => { role[a] = 1; });
      chain[key] = cap.find(a => a !== end && is(a, 'C')) ?? end;
    }
    for (const r of chain.residues) {
      for (const a of [r.n, r.c, ...adj[r.c].filter(a => is(a, 'O'))]) role[a] = 1;
      role[r.ca] = 1;
      for (const a of adj[r.ca]) {
        if (backbone.has(a) || is(a, 'H')) continue;
        role[r.ca] = 2;
        for (const s of flood(a, backbone, Infinity)) role[s] = 2;
      }
    }
  }
  for (let i = 0; i < n; i++) if (is(i, 'H') && adj[i].some(a => role[a])) role[i] = 3;
  return {chains, role, residues: chains.reduce((sum, c) => sum + c.residues.length, 0)};
}

// Calmer playback of a trajectory: each residue takes the class most common in the five frames
// around it (its own on a tie), then changes class only to one that lasts five frames. On the
// Ala15 recording this cuts the residues that change per frame from 2.5 to 0.5 and keeps 88% of
// the per-frame classes. Takes DSSP codes, one string per frame; returns cartoon classes.
export function smoothSecondary(series, half = 2, dwell = 5) {
  const frames = series.map(codes => Array.from(codes, cartoonClass)), F = frames.length;
  const voted = frames.map((row, k) => row.map((own, i) => {
    const count = {};
    for (let j = Math.max(0, k - half); j <= Math.min(F - 1, k + half); j++) count[frames[j][i]] = (count[frames[j][i]] || 0) + 1;
    let best = own;
    for (const [code, n] of Object.entries(count)) if (n > count[best]) best = code;
    return best;
  }));
  const out = voted.map(row => row.slice());
  for (let i = 0; i < (voted[0]?.length ?? 0); i++) {
    let shown = voted[0][i];
    for (let k = 0; k < F; k++) {
      const code = voted[k][i];
      if (code !== shown) {
        let lasts = true;
        for (let j = k; j < Math.min(F, k + dwell); j++) if (voted[j][i] !== code) { lasts = false; break; }
        if (lasts) shown = code;
      }
      out[k][i] = shown;
    }
  }
  return out.map(row => row.join(''));
}

let runtime = null, loading = null;
export function loadDssp() {
  return loading ??= import('./vendor/mdtraj/dssp.mjs').then(m => m.default()).then(r => { runtime = r; return r; });
}

// One DSSP code per residue, chain after chain, or null until loadDssp() has resolved.
export function assignSecondary(protein, coords) {
  if (!runtime || !protein) return null;
  const residues = protein.chains.flatMap(c => c.residues), m = residues.length, atoms = 4*m;
  const xyz = runtime._malloc(atoms*12), nco = runtime._malloc(m*12), ca = runtime._malloc(m*4);
  const pro = runtime._malloc(m*4), chain = runtime._malloc(m*4), out = runtime._malloc(m);
  let k = 0;
  protein.chains.forEach((c, id) => c.residues.forEach(r => {
    [r.n, r.ca, r.c, r.o].forEach((atom, j) => {
      for (let x = 0; x < 3; x++) runtime.HEAPF32[xyz/4 + 12*k + 3*j + x] = coords[atom][x]*0.1;
    });
    runtime.HEAP32.set([4*k, 4*k + 2, 4*k + 3], nco/4 + 3*k);
    runtime.HEAP32[ca/4 + k] = 4*k + 1;
    runtime.HEAP32[pro/4 + k] = r.proline ? 1 : 0;
    runtime.HEAP32[chain/4 + k] = id;
    k++;
  }));
  runtime._dssp(xyz, nco, ca, pro, chain, 1, atoms, m, out);
  const codes = String.fromCharCode(...runtime.HEAPU8.subarray(out, out + m)).replaceAll(' ', 'C');
  for (const p of [xyz, nco, ca, pro, chain, out]) runtime._free(p);
  return codes;
}
