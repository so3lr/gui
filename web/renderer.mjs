import {cellGeometry,lattice} from './cell.mjs';
import {findBackbone,findNucleicBackbone,nucleicBaseColors,nucleicBackboneColors,assignSecondary,assignSecondarySeries,loadDssp,cartoonClass,cartoonColor,ssePalettes,rainbowColor,mobilityColor,chainColor} from './secondary.mjs';
import {elementHex,covalentRadii,vdwRadii,isCovalentBond} from './atomic-data.mjs';
import {PROTON_COLORS,OH_COLOR,classifyWaterTopology,detectProtonDefects,createLiveProtonTracker} from './protons.mjs';

export const LARGE_ATOM_LIMIT = 4500;
const LARGE_SOLVATED_LIMIT = 12000;

export function tint(symbol) {
  return elementHex[symbol] ?? '#a0a0a0';
}

const bondRadius = s => covalentRadii[s] ?? 0.88;
const radius = (s, mode) => mode === 'space' ? (vdwRadii[s] ?? 1.80)
  : mode === 'wire' ? 0.17 : mode === 'sticks' ? 0.2
  : mode === 'tube' ? 0.24
  : mode === 'illustrative' || PY2D_STYLES.has(mode) ? (s === 'H' ? 0.26 : 0.36 + 0.10 * bondRadius(s))
  : s === 'H' ? 0.26 : 0.35 + 0.11 * bondRadius(s);
const rodWidth = {ball: 0.096, wire: 0.112, sticks: 0.2, cartoon: 0.096, illustrative: 0.115, richardson: 0.115, ribbon: 0.115, '3d': 0.115, tube: 0.2};

// Style presets: py2Dmol (src/core/mol.js + src/cartoon/geom.js) plus SO3LR's classic 3D 'cartoon'.
const ALL_STYLES = ['tube','richardson','ribbon','3d','cartoon','illustrative','ball','sticks','space','wire','points'];
const PY2D_STYLES = new Set(['tube','richardson','ribbon','3d']);
const BACKBONE_STYLES = new Set(['tube','richardson','ribbon','3d','cartoon']);

const PRESET_WIDTH = 3.0;
const isHelix = c => c === 'H' || c === 'G' || c === 'I';
const SS_HALF_A = { H: 1.3, G: 1.3, I: 1.3, E: 1.1, C: 0.42 };
const RICH_HALF_A = { H: 0.9667, G: 0.9667, I: 0.9667, E: 1.1, C: 0.35 };
const RICH_TH_REL = { H: 0.2, G: 0.2, I: 0.2, E: 1.0, C: 1.0 };
const RICH_ARROW_W = 1.5;
const RICH_ARROW_TIP = 0.06;
const ARROW_LEN_A = 3.8 * 0.65;
const SHEET_SMOOTH = 3;

const LOOK_DEFAULTS = {
  richardson: {
    width: PRESET_WIDTH,
    outlineWidth: 1.0,
    thickness: 0.7,
    outlineTint: 0.8,
    highlight: 3.0,
    sheetFlat: 1.0,
    pencil: 1.0,
    arrows: true,
    detail: 4,
    fade: 0,
    shade: 0.7,
    smooth: true,
    dark: false,
  },
  ribbon: {
    width: PRESET_WIDTH,
    outlineWidth: 2.0,
    thickness: 0,
    outlineTint: 0,
    highlight: 1.8,
    sheetFlat: 0,
    pencil: 0,
    arrows: true,
    detail: 4,
    fade: 0,
    shade: 1.0,
    smooth: false,
    dark: false,
  },
  '3d': {
    width: PRESET_WIDTH,
    outlineWidth: 0,
    thickness: 1.0,
    outlineTint: 0,
    highlight: 3.0,
    sheetFlat: 1.0,
    pencil: 0,
    arrows: true,
    detail: 4,
    fade: 0,
    shade: 1.0,
    smooth: true,
    dark: true,
  },
  tube: {
    width: PRESET_WIDTH,
    outlineWidth: 3.0,
    thickness: 0,
    outlineTint: 1.0,
    highlight: 1.8,
    sheetFlat: 0,
    pencil: 0,
    arrows: false,
    detail: 4,
    fade: 0,
    shade: 1.0,
    smooth: false,
    dark: false,
  },
  illustrative: {
    width: PRESET_WIDTH,
    outlineWidth: 1.5,
    thickness: 0.5,
    outlineTint: 0.35,
    highlight: 2.0,
    sheetFlat: 0,
    pencil: 0,
    arrows: false,
    detail: 4,
    fade: 0,
    shade: 0.85,
    smooth: false,
    dark: false,
  },
};

// Exact py2Dmol shading & paper grain constants (src/cartoon/geom.js & paint2d.js).
const len3 = (x, y, z) => Math.sqrt(x * x + y * y + z * z);
const LIGHT = (() => {
  const m = len3(-0.45, 0.60, 0.75);
  return [-0.45 / m, 0.60 / m, 0.75 / m];
})();
const LIGHT_AMB = 0.72;
const LIGHT_DIFF = 0.28;
const LIGHT_HI = 0.22;
const HI_KNEE = 0.55;
const RICH_HI_KNEE = 0.25;
const INNER_SHADE = 0.22;
const BACK_INNER_SHADE = 0.3;
const RICH_INNER_TINT = 0.68;
const RICH_TINT_K0 = 0.15;
const RICH_TINT_K1 = 0.60;
const FLAT_TONE = 0.72;
const LUM_NEUTRAL = LIGHT_AMB + LIGHT_DIFF * 0.5;
const RIBBON_INK_MUL = 0.7;
const INK_W_MUL = 0.55;
const INK_W_MIN = 0.35;
const CEL_LEVELS = 8;
const SHEET_EDGE_RGB = [244, 246, 240];
const PENCIL_STRENGTH = 0.54;
const GRAIN_SCALE = 0.4;
const PENCIL_TOOTH = 70;
const PENCIL_GRIT = 26;
const PENCIL_MOTTLE = 40;
const SKETCH_ON_WHITE = 'rgb(74, 68, 62)';
const SKETCH_ON_BLACK = 'rgb(228, 223, 213)';
const SKETCH_ALPHA = 0.55;
const SKETCH_PX = 1.3;
const SKETCH_UNDER = 0.45;
const SKETCH_WOBBLE_PX = 0.9;
const WASH_OFF_X = 0.9;
const WASH_OFF_Y = -0.7;
const WASH_SMEAR_FRAC = 0.18;
const WASH_BLEED_ALPHA = 0.30;
const WASH_BLEED_PX = 3.0;

// Exact py2Dmol Tube 3D ambient-occlusion constants (src/core/mol.js + src/parts/shadow.js).
const TYPE_BASELINES = { L: 0.4, P: 1.0 };
const REF_LENGTHS = { L: 1.5, P: 3.8 };
const SHADOW_CUTOFF_MULTIPLIER = 2.0;
const TINT_CUTOFF_MULTIPLIER = 0.5;
const SHADOW_OFFSET_MULTIPLIER = 2.5;
const TINT_OFFSET_MULTIPLIER = 2.5;
const MAX_SHADOW_SUM = 12;
const TUBE_SHADOW_STRENGTH = 0.5;
const TUBE_SHADOW_INTENSITY = 0.95;

//Exact py2Dmol perspective constants (ortho = 0.5 default).
const PERSPECTIVE_MIN_MULT = 1.5;
const PERSPECTIVE_MAX_MULT = 20.0;
const PERSPECTIVE_STD_DEV_MULT = 2.0;
const PERSPECTIVE_DEFAULT_SIZE = 30.0;
const DEFAULT_ORTHO = 0.5;

// Helix-exact cubic Hermite tangent & curvature stencils (src/cartoon/geom.js).
const HELIX_THETA = (100 * Math.PI) / 180;
const HSIN1 = Math.sin(HELIX_THETA), HSIN2 = Math.sin(2 * HELIX_THETA);
const HTAN_B = (HELIX_THETA - HSIN1) / (2 * HSIN2 - 4 * HSIN1);
const HTAN_A = (1 - 4 * HTAN_B) / 2;
const HT1_A = 1.82814575, HT1_B = -1.2497675, HT1_C = 0.55712975;
const HK1_A = -0.39633845, HK1_B = 2.14477528, HK1_C = -1.29773737;

const scale = (v, a) => v.map(n => n * a);
const minus = (a, b) => [a[0] - b[0], a[1] - b[1], a[2] - b[2]];
const plus = (a, b) => [a[0] + b[0], a[1] + b[1], a[2] + b[2]];
const inner = (a, b) => a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
const unit = v => {
  const m = len3(v[0], v[1], v[2]) || 1;
  return [v[0] / m, v[1] / m, v[2] / m];
};
const cross = ([a,b,c], [x,y,z]) => [b*z - c*y, c*x - a*z, a*y - b*x];
const identity = [1, 0, 0, 0];

function quaternion(axis, radians) {
  return [Math.cos(radians / 2), ...scale(unit(axis), Math.sin(radians / 2))];
}
function compose([w,x,y,z], [s,i,j,k]) {
  const q = [w*s - x*i - y*j - z*k, w*i + x*s + y*k - z*j, w*j - x*k + y*s + z*i, w*k + x*j - y*i + z*s];
  const m = Math.hypot(...q) || 1;
  return q.map(v => v / m);
}
function turn([w,x,y,z], [a,b,c]) {
  const u = 2 * (y*c - z*b), v = 2 * (z*a - x*c), t = 2 * (x*b - y*a);
  return [a + w*u + y*t - z*v, b + w*v + z*u - x*t, c + w*t + x*v - y*u];
}

function molecularFrame(elements, coords) {
  let anchors = coords.filter((_, i) => elements[i] !== 'H');
  if (anchors.length < 2) anchors = coords;
  if (anchors.length < 2) return [[1,0,0],[0,1,0],[0,0,1]];
  const farthest = from => anchors.reduce((best, p) => {
    const dp = minus(p, from), db = minus(best, from);
    return inner(dp, dp) > inner(db, db) ? p : best;
  });
  const first = farthest(anchors[0]);
  const horizontal = unit(minus(farthest(first), first));
  let vertical = [0,0,0], width = 0;
  for (const atom of anchors) {
    const v = minus(atom, first);
    const side = minus(v, scale(horizontal, inner(v, horizontal)));
    const d = inner(side, side);
    if (d > width) { vertical = side; width = d; }
  }
  if (width < 1e-12) vertical = cross(Math.abs(horizontal[1]) < 0.9 ? [0,1,0] : [0,0,1], horizontal);
  vertical = unit(vertical);
  return [horizontal, vertical, cross(horizontal, vertical)];
}

export function neighbors(elements, coords) {
  const links = [], n = coords.length;
  if (n < 2) return links;
  const rad = new Float64Array(n);
  let maxR = 0;
  let x0 = Infinity, y0 = Infinity, z0 = Infinity, x1 = -Infinity, y1 = -Infinity, z1 = -Infinity;
  for (let i = 0; i < n; i++) {
    const r = bondRadius(elements[i]);
    rad[i] = r;
    if (r > maxR) maxR = r;
    const p = coords[i];
    if (p[0] < x0) x0 = p[0]; if (p[0] > x1) x1 = p[0];
    if (p[1] < y0) y0 = p[1]; if (p[1] > y1) y1 = p[1];
    if (p[2] < z0) z0 = p[2]; if (p[2] > z1) z1 = p[2];
  }
  const maxCut = Math.max(2.38 * maxR, elements.includes('F') ? 1.55 : (elements.includes('H') ? 0.90 : 0));
  const inv = 1 / (maxCut || 1);
  const nx = Math.floor((x1 - x0) * inv) + 1, ny = Math.floor((y1 - y0) * inv) + 1, nz = Math.floor((z1 - z0) * inv) + 1;
  const nc = nx * ny * nz, sparse = nc > 8 * n + 4096;
  const first = sparse ? new Map() : new Int32Array(nc).fill(-1), next = new Int32Array(n);
  const cx = new Int32Array(n), cy = new Int32Array(n), cz = new Int32Array(n);
  for (let i = 0; i < n; i++) {
    const p = coords[i];
    const a = Math.floor((p[0] - x0) * inv), b = Math.floor((p[1] - y0) * inv), c = Math.floor((p[2] - z0) * inv);
    cx[i] = a; cy[i] = b; cz[i] = c;
    if (sparse) {
      const id = `${a},${b},${c}`;
      next[i] = first.get(id) ?? -1; first.set(id, i);
    } else {
      const id = (a * ny + b) * nz + c;
      next[i] = first[id]; first[id] = i;
    }
  }
  for (let i = 0; i < n; i++) {
    const a = cx[i], b = cy[i], c = cz[i], p = coords[i], ri = rad[i], eli = elements[i];
    const xl = a > 0 ? a - 1 : 0, xh = a + 1 < nx ? a + 1 : nx - 1;
    const yl = b > 0 ? b - 1 : 0, yh = b + 1 < ny ? b + 1 : ny - 1;
    const zl = c > 0 ? c - 1 : 0, zh = c + 1 < nz ? c + 1 : nz - 1;
    for (let x = xl; x <= xh; x++) for (let y = yl; y <= yh; y++) for (let z = zl; z <= zh; z++) {
      let j = sparse ? (first.get(`${x},${y},${z}`) ?? -1) : first[(x * ny + y) * nz + z];
      for (; j >= 0; j = next[j]) {
        if (j >= i) continue;
        const q = coords[j], dx = p[0] - q[0], dy = p[1] - q[1], dz = p[2] - q[2];
        const d2 = dx * dx + dy * dy + dz * dz;
        if (isCovalentBond(eli, elements[j], d2, ri, rad[j])) links.push([i, j]);
      }
    }
  }
  return links;
}

function buildChainLayout(elements, coords, links, protein, nucleic = null) {
  const n = elements.length;
  const chainOf = new Int32Array(n).fill(-1);
  const chainT = new Float32Array(n);
  const drawU = new Float32Array(n);
  if (!n) return {chainOf, chainT, drawU, chainCount: 0};

  const adj = Array.from({length: n}, () => []);
  for (const [a, b] of links) { adj[a].push(b); adj[b].push(a); }
  const walkOrder = [];
  let nextChain = 0;

  if (protein) {
    for (const chain of protein.chains) {
      const cid = nextChain++;
      const m = chain.residues.length;
      const seed = [];
      if (chain.head != null) {
        chainOf[chain.head] = cid; chainT[chain.head] = 0; seed.push(chain.head);
      }
      chain.residues.forEach((r, idx) => {
        const t = m > 1 ? idx / (m - 1) : 0.5;
        for (const a of [r.n, r.ca, r.c, r.o]) {
          if (chainOf[a] < 0) { chainOf[a] = cid; chainT[a] = t; seed.push(a); }
        }
      });
      if (chain.tail != null && chainOf[chain.tail] < 0) {
        chainOf[chain.tail] = cid; chainT[chain.tail] = 1; seed.push(chain.tail);
      }
      for (let q = 0; q < seed.length; q++) {
        const u = seed[q];
        walkOrder.push(u);
        for (const v of adj[u]) {
          if (chainOf[v] < 0 && protein.role[v] > 0) {
            chainOf[v] = cid; chainT[v] = chainT[u]; seed.push(v);
          }
        }
      }
    }
  }

  if (nucleic) {
    for (const chain of nucleic.chains) {
      const cid = nextChain++;
      const m = chain.residues.length;
      chain.residues.forEach((nt, idx) => {
        const t = m > 1 ? idx / (m - 1) : 0.5;
        for (const a of nt.atoms) {
          if (chainOf[a] < 0) {
            chainOf[a] = cid; chainT[a] = t; walkOrder.push(a);
          }
        }
      });
    }
  }

  const remaining = [];
  for (let i = 0; i < n; i++) if (chainOf[i] < 0) remaining.push(i);
  remaining.sort((a, b) => (elements[a] === 'H') - (elements[b] === 'H') || coords[a][0] - coords[b][0]);

  const comps = [];
  for (const start of remaining) {
    if (chainOf[start] >= 0) continue;
    const cid = nextChain++;
    const seen = [start];
    chainOf[start] = cid;
    for (let q = 0; q < seen.length; q++) {
      for (const v of adj[seen[q]]) if (chainOf[v] < 0) { chainOf[v] = cid; seen.push(v); }
    }
    let root = seen[0];
    for (const v of seen) {
      if ((elements[v] !== 'H' && elements[root] === 'H') ||
          ((elements[v] === 'H') === (elements[root] === 'H') && coords[v][0] < coords[root][0])) root = v;
    }
    const visited = new Set([root]), order = [root];
    for (let q = 0; q < order.length; q++) {
      const u = order[q];
      const nbrs = adj[u].filter(v => !visited.has(v));
      nbrs.sort((a, b) => (elements[a] === 'H') - (elements[b] === 'H') || coords[a][0] - coords[b][0]);
      for (const v of nbrs) { visited.add(v); order.push(v); }
    }
    const heavy = order.filter(v => elements[v] !== 'H');
    const span = Math.max(1, (heavy.length || order.length) - 1);
    let hIdx = 0;
    for (const v of order) if (elements[v] !== 'H') chainT[v] = Math.min(1, hIdx++ / span);
    for (const v of order) {
      if (elements[v] === 'H') {
        const parent = adj[v].find(p => elements[p] !== 'H');
        chainT[v] = parent !== undefined ? chainT[parent] : 0.5;
      }
    }
    const meanX = seen.reduce((s, v) => s + coords[v][0], 0) / seen.length;
    comps.push({cid, order, meanX});
  }
  comps.sort((a, b) => a.meanX - b.meanX);
  const polyChains = (protein ? protein.chains.length : 0) + (nucleic ? nucleic.chains.length : 0);
  comps.forEach((comp, idx) => {
    const cid = polyChains + idx;
    for (const v of comp.order) { chainOf[v] = cid; walkOrder.push(v); }
  });

  const denom = Math.max(1, walkOrder.length - 1);
  walkOrder.forEach((atom, idx) => { drawU[atom] = idx / denom; });
  return {chainOf, chainT, drawU, chainCount: nextChain};
}

const diffuse = [-0.46,-0.61,0.645];
const softbox = unit([diffuse[0],diffuse[1],diffuse[2]+1]);
const keyLight = unit([diffuse[0],-diffuse[1],diffuse[2]]);
const highlight = unit([keyLight[0],keyLight[1],keyLight[2]+1]);
const sphereCache = new Map();
const SPHERE_CACHE_MAX = 512;
function touchSphere(id) {
  const tile = sphereCache.get(id);
  if (tile !== undefined) {
    sphereCache.delete(id);
    sphereCache.set(id, tile);
  }
  return tile;
}
function cacheSphere(id, tile) {
  if (sphereCache.size >= SPHERE_CACHE_MAX) {
    const oldest = sphereCache.keys().next().value;
    if (oldest !== undefined) sphereCache.delete(oldest);
  }
  sphereCache.set(id, tile);
  return tile;
}

function rgb(hex) {
  return [
    parseInt(hex.slice(1, 3), 16),
    parseInt(hex.slice(3, 5), 16),
    parseInt(hex.slice(5, 7), 16),
  ];
}
const css = ([r,g,b]) => `rgb(${Math.round(r)},${Math.round(g)},${Math.round(b)})`;
const mix = (a, b, t) => [a[0]+(b[0]-a[0])*t, a[1]+(b[1]-a[1])*t, a[2]+(b[2]-a[2])*t];
const clamp01 = v => v <= 0 ? 0 : v >= 1 ? 1 : v;
const smooth = t => t <= 0 ? 0 : t >= 1 ? 1 : t * t * (3 - 2 * t);

// 65-bin quantized scientific colormaps for 3D physics lenses (keeps sphereCache <= 65 entries/size).
const PHYSICS_BINS = 65;
function buildRamp(stops, bins = PHYSICS_BINS) {
  const toHex2 = v => Math.max(0, Math.min(255, Math.round(v))).toString(16).padStart(2, '0');
  const parsed = stops.map(([t, hex]) => [t, rgb(hex)]);
  return Array.from({ length: bins }, (_, i) => {
    const u = i / (bins - 1);
    let s = 0;
    while (s + 1 < parsed.length - 1 && parsed[s + 1][0] < u) s++;
    const [t0, c0] = parsed[s], [t1, c1] = parsed[s + 1];
    const f = t1 > t0 ? clamp01((u - t0) / (t1 - t0)) : 0;
    const c = mix(c0, c1, f);
    return '#' + toHex2(c[0]) + toHex2(c[1]) + toHex2(c[2]);
  });
}
export const CHARGE_STOPS = [[0, '#1d4ed8'], [0.25, '#60a5fa'], [0.5, '#eef1f6'], [0.75, '#f87171'], [1, '#b91c1c']];
export const HIRSHFELD_STOPS = [[0, '#0f766e'], [0.3, '#4db6ac'], [0.55, '#f3ebd8'], [0.8, '#f59e0b'], [1, '#b45309']];
export const FORCE_STOPS = [[0, '#e2e8f0'], [0.32, '#fdba74'], [0.68, '#ea580c'], [1, '#991b1b']];
export const DELTA_Q_STOPS = CHARGE_STOPS;
export const FUKUI_STOPS = CHARGE_STOPS;
const chargeTable = buildRamp(CHARGE_STOPS);
const hirshfeldTable = buildRamp(HIRSHFELD_STOPS);
const forceTable = buildRamp(FORCE_STOPS);
function sampleRamp(table, t) {
  const u = clamp01(Number.isFinite(t) ? t : 0.5);
  return table[Math.round(u * (table.length - 1))];
}
function buildResidueAtomGroups(protein, links, n) {
  if (!protein?.chains?.length) return null;
  const adj = Array.from({ length: n }, () => []);
  for (const [a, b] of links) { adj[a].push(b); adj[b].push(a); }
  const owner = new Int32Array(n).fill(-1);
  const groups = [];
  let resGlobal = 0;
  for (const chain of protein.chains) {
    const cg = [];
    for (const r of chain.residues) {
      const id = resGlobal++;
      const list = [];
      for (const a of [r.n, r.ca, r.c, r.o]) {
        if (a != null && owner[a] < 0) { owner[a] = id; list.push(a); }
      }
      cg.push({ id, list });
    }
    groups.push(cg);
  }
  const flat = groups.flat();
  const queue = [];
  for (const g of flat) for (const a of g.list) queue.push(a);
  for (let q = 0; q < queue.length; q++) {
    const u = queue[q], id = owner[u];
    for (const v of adj[u]) {
      if (owner[v] < 0 && protein.role[v] > 0) {
        owner[v] = id;
        flat[id].list.push(v);
        queue.push(v);
      }
    }
  }
  return groups.map(cg => cg.map(g => g.list));
}
function buildProteinTree(protein, nucleic, links, n) {
  if (!protein?.chains?.length && !nucleic?.chains?.length) return null;
  const adj = Array.from({ length: n }, () => []);
  for (let k = 0; k < links.length; k++) {
    const a = links[k][0], b = links[k][1];
    adj[a].push(b); adj[b].push(a);
  }
  const visited = new Uint8Array(n);
  const inProtein = new Uint8Array(n);
  const components = [];
  let total = 0;

  const bfsFrom = (seed) => {
    if (seed == null || seed < 0 || seed >= n || visited[seed]) return;
    visited[seed] = 1;
    const idxList = [seed];
    const parentSlotList = [-1];
    for (let q = 0; q < idxList.length; q++) {
      const u = idxList[q];
      const nbrs = adj[u];
      for (let j = 0; j < nbrs.length; j++) {
        const v = nbrs[j];
        if (visited[v]) continue;
        visited[v] = 1;
        idxList.push(v);
        parentSlotList.push(q);
      }
    }
    for (let k = 0; k < idxList.length; k++) inProtein[idxList[k]] = 1;
    components.push({
      idx: Int32Array.from(idxList),
      parentSlot: Int32Array.from(parentSlotList),
    });
    total += idxList.length;
  };

  if (protein?.chains) {
    for (const chain of protein.chains) {
      if (chain.residues.length) bfsFrom(chain.residues[0].n);
    }
    for (let i = 0; i < n; i++) {
      if (protein.role[i] > 0 && !visited[i]) bfsFrom(i);
    }
  }
  if (nucleic?.chains) {
    for (const chain of nucleic.chains) {
      if (chain.residues.length) bfsFrom(chain.residues[0].c4);
    }
    for (let i = 0; i < n; i++) {
      if (nucleic.role[i] > 0 && !visited[i]) bfsFrom(i);
    }
  }
  if (!total) return null;
  return {
    components,
    inProtein,
    total,
    uX: new Float64Array(total),
    uY: new Float64Array(total),
    uZ: new Float64Array(total),
  };
}
function unwrapProteinInPlace(tree, coords, useCell) {
  const lat = lattice(useCell);
  const [[a0, a1, a2], [b0, b1, b2], [c0, c1, c2]] = useCell;
  const [[r00, r01, r02], [r10, r11, r12], [r20, r21, r22]] = lat.reciprocal;
  const { components, uX, uY, uZ } = tree;
  let off = 0, sumX = 0, sumY = 0, sumZ = 0;
  let refX = 0, refY = 0, refZ = 0;

  for (let ci = 0; ci < components.length; ci++) {
    const { idx, parentSlot } = components[ci];
    const m = idx.length;
    const p0 = coords[idx[0]];
    if (ci === 0) {
      uX[off] = p0[0]; uY[off] = p0[1]; uZ[off] = p0[2];
    } else {
      const dx = p0[0] - refX, dy = p0[1] - refY, dz = p0[2] - refZ;
      let fu = dx * r00 + dy * r01 + dz * r02; fu -= Math.round(fu);
      let fv = dx * r10 + dy * r11 + dz * r12; fv -= Math.round(fv);
      let fw = dx * r20 + dy * r21 + dz * r22; fw -= Math.round(fw);
      uX[off] = refX + fu * a0 + fv * b0 + fw * c0;
      uY[off] = refY + fu * a1 + fv * b1 + fw * c1;
      uZ[off] = refZ + fu * a2 + fv * b2 + fw * c2;
    }
    let cSumX = uX[off], cSumY = uY[off], cSumZ = uZ[off];
    for (let k = 1; k < m; k++) {
      const i = idx[k], pSlot = parentSlot[k], pIdx = idx[pSlot];
      const pi = coords[i], pp = coords[pIdx];
      const dx = pi[0] - pp[0], dy = pi[1] - pp[1], dz = pi[2] - pp[2];
      let fu = dx * r00 + dy * r01 + dz * r02; fu -= Math.round(fu);
      let fv = dx * r10 + dy * r11 + dz * r12; fv -= Math.round(fv);
      let fw = dx * r20 + dy * r21 + dz * r22; fw -= Math.round(fw);
      const x = uX[off + pSlot] + fu * a0 + fv * b0 + fw * c0;
      const y = uY[off + pSlot] + fu * a1 + fv * b1 + fw * c1;
      const z = uZ[off + pSlot] + fu * a2 + fv * b2 + fw * c2;
      uX[off + k] = x; uY[off + k] = y; uZ[off + k] = z;
      cSumX += x; cSumY += y; cSumZ += z;
    }
    if (ci === 0) {
      refX = cSumX / m; refY = cSumY / m; refZ = cSumZ / m;
    }
    sumX += cSumX; sumY += cSumY; sumZ += cSumZ;
    off += m;
  }
  const invN = 1 / tree.total;
  return { lat, cx: sumX * invN, cy: sumY * invN, cz: sumZ * invN };
}
function drawForceArrow(ctx, a, dark) {
  const { x0, y0, x1, y1, pe, frac, pointingFront } = a;
  const dx = x1 - x0, dy = y1 - y0, d = Math.hypot(dx, dy);
  const cLo = dark ? [251, 191, 36] : [217, 119, 6];
  const cHi = dark ? [251, 113, 133] : [185, 28, 28];
  const col = css(mix(cLo, cHi, clamp01(frac)));
  const halo = dark ? 'rgba(12,16,24,0.72)' : 'rgba(255,255,255,0.88)';
  const shaftW = Math.max(1.6, Math.min(4.0, (1.7 + 1.5 * frac) * pe));
  ctx.save();
  ctx.lineCap = 'round';
  ctx.lineJoin = 'round';
  if (d < 3.5) {
    const r = Math.max(2.4, shaftW * 1.15);
    ctx.fillStyle = col;
    ctx.strokeStyle = halo;
    ctx.lineWidth = 1.4;
    ctx.beginPath();
    ctx.arc(x1, y1, r, 0, Math.PI * 2);
    ctx.fill();
    ctx.stroke();
    if (pointingFront) {
      ctx.fillStyle = halo;
      ctx.beginPath();
      ctx.arc(x1, y1, r * 0.35, 0, Math.PI * 2);
      ctx.fill();
    }
    ctx.restore();
    return;
  }
  const ux = dx / d, uy = dy / d;
  const headL = Math.min(d * 0.46, Math.max(6.2, shaftW * 3.1));
  const headW = headL * 0.56;
  const sx = x1 - ux * headL * 0.85, sy = y1 - uy * headL * 0.85;
  // Crisp halo under shaft and arrowhead so vectors stay legible over busy atoms.
  ctx.strokeStyle = halo;
  ctx.lineWidth = shaftW + 2.2;
  ctx.beginPath(); ctx.moveTo(x0, y0); ctx.lineTo(sx, sy); ctx.stroke();
  ctx.strokeStyle = col;
  ctx.lineWidth = shaftW;
  ctx.beginPath(); ctx.moveTo(x0, y0); ctx.lineTo(sx, sy); ctx.stroke();
  const bx = x1 - ux * headL, by = y1 - uy * headL;
  const nx = -uy * headW, ny = ux * headW;
  ctx.beginPath();
  ctx.moveTo(x1, y1);
  ctx.lineTo(bx + nx, by + ny);
  ctx.lineTo(bx - nx, by - ny);
  ctx.closePath();
  ctx.strokeStyle = halo;
  ctx.lineWidth = 1.5;
  ctx.stroke();
  ctx.fillStyle = col;
  ctx.fill();
  ctx.restore();
}

function quantize(v, lo, hi, levels = CEL_LEVELS) {
  if (hi - lo < 1e-9) return v;
  const t = clamp01((v - lo) / (hi - lo));
  return lo + (Math.round(t * (levels - 1)) / (levels - 1)) * (hi - lo);
}

const richTintAmount = k => clamp01((Math.abs(k) - RICH_TINT_K0) / (RICH_TINT_K1 - RICH_TINT_K0));
const tintWhite = (c, f) => [
  c[0] + (255 - c[0]) * f,
  c[1] + (255 - c[1]) * f,
  c[2] + (255 - c[2]) * f,
];

// Exact py2Dmol shade() & inkColor() (src/cartoon/geom.js L2889-2943).
function py2dShade(c, dim = 1, extra = 1, lum = 1, paperRGB = [255, 255, 255], nearFactor = 1) {
  const f = nearFactor * dim * extra;
  const mul = lum < 1 ? lum : 1;
  const hi = lum > 1 ? Math.min(1, lum - 1) : 0;
  const ch = (v, p) => {
    const base = (v * f + p * (1 - f)) * mul;
    return Math.round(hi > 0 ? base + (255 - base) * hi : base);
  };
  return `rgb(${ch(c[0], paperRGB[0])},${ch(c[1], paperRGB[1])},${ch(c[2], paperRGB[2])})`;
}

function py2dInkColor(c, tintAmt, dark = false) {
  const t = c && tintAmt ? clamp01(tintAmt) : 0;
  if (t === 0) return dark ? 'rgb(255,255,255)' : 'rgb(0,0,0)';
  if (dark) {
    const ch = v => Math.round(255 * (1 - t) + Math.min(255, v * 1.18 + 40) * t);
    return `rgb(${ch(c[0])},${ch(c[1])},${ch(c[2])})`;
  }
  const ch = v => Math.round(v * RIBBON_INK_MUL * t);
  return `rgb(${ch(c[0])},${ch(c[1])},${ch(c[2])})`;
}

const wobble = (a, b) => {
  const h = Math.sin(a * 12.9898 + b * 78.233) * 43758.5453;
  return h - Math.floor(h) - 0.5;
};

// Exact py2Dmol 128x128 3-octave paper-tooth tile (src/cartoon/geom.js L3109-3177).
let cachedPaperTile = null;
function getPaperTile(owner) {
  if (cachedPaperTile) return cachedPaperTile;
  if (!owner?.createElement) return null;
  const TS = 128;
  const tile = owner.createElement('canvas');
  tile.width = tile.height = TS;
  const tc = tile.getContext('2d');
  if (!tc) return null;
  let seed = 0x51f2d9a3;
  const rand = () => {
    seed = (seed + 0x6d2b79f5) | 0;
    let t = Math.imul(seed ^ (seed >>> 15), 1 | seed);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
  const lerp = (a, b, t) => a + (b - a) * t;
  const mkOctave = G => {
    const g = new Float32Array(G * G);
    for (let i = 0; i < g.length; i++) g[i] = rand();
    return (x, y) => {
      const gx = (x / TS) * G, gy = (y / TS) * G;
      const x0 = Math.floor(gx), y0 = Math.floor(gy);
      const fx = smooth(gx - x0), fy = smooth(gy - y0);
      const ix = (a, b2) => g[(((b2 % G) + G) % G) * G + (((a % G) + G) % G)];
      return lerp(lerp(ix(x0, y0), ix(x0 + 1, y0), fx), lerp(ix(x0, y0 + 1), ix(x0 + 1, y0 + 1), fx), fy);
    };
  };
  const mottleAt = mkOctave(8), toothAt = mkOctave(44), gritAt = mkOctave(96);
  const im = tc.createImageData(TS, TS);
  for (let y = 0; y < TS; y++) for (let x = 0; x < TS; x++) {
    const i = (y * TS + x) * 4;
    let v = Math.round(232 + (toothAt(x, y) - 0.5) * PENCIL_TOOTH + (gritAt(x, y) - 0.5) * PENCIL_GRIT + (mottleAt(x, y) - 0.5) * PENCIL_MOTTLE);
    v = v < 120 ? 120 : (v > 255 ? 255 : v);
    im.data[i] = v;
    im.data[i + 1] = v;
    im.data[i + 2] = v - 3;
    im.data[i + 3] = 255;
  }
  tc.putImageData(im, 0, 0);
  cachedPaperTile = tile;
  return tile;
}

// Lit 3D sphere sprite for classic all-atom styles (ball, sticks, space, wire, points).
function sphere(owner, key, size = 160) {
  const id = key + '|' + size;
  const cached = touchSphere(id);
  if (cached) return cached;
  const half = size / 2 - 1;
  const tile = owner.createElement('canvas');
  tile.width = tile.height = size;
  const ctx = tile.getContext('2d'), pixels = ctx.createImageData(size, size);
  const base = rgb(key);
  for (let y = 0; y < size; y++) for (let x = 0; x < size; x++) {
    const nx = (x + 0.5 - size / 2) / half, ny = (y + 0.5 - size / 2) / half;
    const d = nx * nx + ny * ny;
    if (d > 1.0125) continue;
    const nz = Math.sqrt(Math.max(0, 1 - d)), r = Math.sqrt(d);
    const keyL = Math.max(0, nx * diffuse[0] + ny * diffuse[1] + nz * diffuse[2]);
    const sky = Math.max(0, 0.65 * nx - 0.15 * ny + 0.74 * nz);
    const spec = Math.pow(Math.max(0, nx * softbox[0] + ny * softbox[1] + nz * softbox[2]), 20);
    const rim = Math.max(0, -0.64 * nx - 0.62 * ny - 0.45 * nz) * (1 - nz);
    const edge = r > 0.8 ? 1 - 0.5 * Math.min(1, (r - 0.8) / 0.2) ** 1.6 : 1;
    const light = (0.34 + 0.58 * keyL + 0.11 * sky) * edge;
    const k = 4 * (y * size + x);
    for (let c = 0; c < 3; c++) pixels.data[k + c] = Math.min(255, base[c] * light + (46 * spec + 21 * rim) * edge + c * 1.7 * (1 - keyL));
    pixels.data[k + 3] = Math.round(255 * Math.max(0, Math.min(1, (1 - r) * half + 0.5)));
  }
  ctx.putImageData(pixels, 0, 0);
  return cacheSphere(id, tile);
}

const fogSteps = 12;
function fogged(owner, key, amount, fog, size) {
  const step = Math.round(amount * fogSteps);
  if (!step) return sphere(owner, key, size);
  const id = key + '|' + size + '|' + step + '|' + fog;
  const cached = touchSphere(id);
  if (cached) return cached;
  const tile = owner.createElement('canvas');
  tile.width = tile.height = size;
  const ctx = tile.getContext('2d');
  ctx.drawImage(sphere(owner, key, size), 0, 0);
  ctx.globalCompositeOperation = 'source-atop'; ctx.globalAlpha = step / fogSteps;
  ctx.fillStyle = fog; ctx.fillRect(0, 0, size, size);
  return cacheSphere(id, tile);
}

function rod(ctx, a, b, width, color, fade = 0, fog = null) {
  const dx = b[0] - a[0], dy = b[1] - a[1], distance = Math.hypot(dx, dy);
  if (distance < 0.1) return;
  let nx = -dy / distance * width, ny = dx / distance * width;
  if (0.6 * nx + ny < 0) { nx = -nx; ny = -ny; }
  const grad = ctx.createLinearGradient(a[0] - nx, a[1] - ny, a[0] + nx, a[1] + ny);
  const base = rgb(color);
  for (const [stop, lit, gloss] of [[0,.42,0],[.2,.84,6],[.36,1.01,12],[.58,.89,2],[.83,.62,0],[1,.4,0]]) {
    const shade = base.map(v => Math.min(255, v * lit + gloss));
    grad.addColorStop(stop, css(fade ? mix(shade, fog, fade) : shade));
  }
  ctx.fillStyle = grad;
  ctx.beginPath();
  ctx.moveTo(a[0] - nx, a[1] - ny); ctx.lineTo(b[0] - nx, b[1] - ny);
  ctx.lineTo(b[0] + nx, b[1] + ny); ctx.lineTo(a[0] + nx, a[1] + ny);
  ctx.closePath(); ctx.fill();
}

// py2Dmol-styled atom & half-bond helpers for non-protein atoms / small molecules / water box.
const INK_RING_FRAC = 0.105;
function py2dAtomSprite(owner, key, lookKey, withInk, dark, size = 128) {
  const id = `py2a|${key}|${lookKey}|${withInk ? 1 : 0}|${dark ? 1 : 0}|${size}`;
  const cached = touchSphere(id);
  if (cached) return cached;
  const look = LOOK_DEFAULTS[lookKey] ?? LOOK_DEFAULTS.illustrative;
  const half = size / 2 - 1.25;
  const tile = owner.createElement('canvas');
  tile.width = tile.height = size;
  const ctx = tile.getContext('2d'), pixels = ctx.createImageData(size, size);
  const base = rgb(key);
  const inkRGB = look.outlineTint > 0
    ? (dark
      ? base.map(v => Math.round(255 * (1 - look.outlineTint) + Math.min(255, v * 1.18 + 40) * look.outlineTint))
      : base.map(v => Math.round(v * RIBBON_INK_MUL * look.outlineTint)))
    : (dark ? [255, 255, 255] : [0, 0, 0]);
  const hasRing = withInk && look.outlineWidth > 0;
  const ringFrac = INK_RING_FRAC * Math.min(1.35, Math.max(0.65, look.outlineWidth * 0.72));
  const innerR = hasRing ? (1 - ringFrac) : 1.0;
  const aa = 1.05 / half;
  const cel = !look.smooth;
  const soft = v => 1 + (v - 1) * look.shade;
  const knee = lookKey === 'richardson' ? RICH_HI_KNEE : HI_KNEE;

  for (let y = 0; y < size; y++) for (let x = 0; x < size; x++) {
    const nx = (x + 0.5 - size / 2) / half, ny = (y + 0.5 - size / 2) / half;
    const d = nx * nx + ny * ny;
    if (d > (1 + aa) * (1 + aa)) continue;
    const r = Math.sqrt(d);
    const alpha = clamp01((1 - r) / aa + 0.5);
    if (alpha <= 0) continue;
    const snx = nx / Math.max(innerR, 1e-3), sny = ny / Math.max(innerR, 1e-3);
    const sd = Math.min(1, snx * snx + sny * sny);
    const snz = Math.sqrt(Math.max(0, 1 - sd));
    // Screen y is down, LIGHT y is up -> flip y dot.
    const nl = snx * LIGHT[0] - sny * LIGHT[1] + snz * LIGHT[2];
    let q = soft(LIGHT_AMB + LIGHT_DIFF * Math.max(0, nl));
    if (look.highlight > 0 && nl > knee) {
      q += LIGHT_HI * look.highlight * 0.48 * ((nl - knee) / (1 - knee));
    }
    if (cel) {
      q = quantize(q, soft(LIGHT_AMB), soft(1) + LIGHT_HI * look.highlight * 0.48, 4);
    }
    const mul = q < 1 ? q : 1;
    const hi = q > 1 ? Math.min(1, q - 1) : 0;
    let col = base.map(v => {
      const c = v * mul;
      return hi > 0 ? c + (255 - c) * hi : c;
    });
    if (hasRing) {
      const inkW = smooth((r - (innerR - aa * 0.5)) / aa);
      if (inkW > 0) col = mix(col, inkRGB, inkW);
    }
    const k = 4 * (y * size + x);
    pixels.data[k] = Math.round(col[0]);
    pixels.data[k + 1] = Math.round(col[1]);
    pixels.data[k + 2] = Math.round(col[2]);
    pixels.data[k + 3] = Math.round(255 * alpha);
  }
  ctx.putImageData(pixels, 0, 0);
  return cacheSphere(id, tile);
}

function py2dHalfBond(ctx, item, look, dark, zoomW, phase = 'both', washShift = null) {
  const {endX, endY, endR, mx, my, width, color} = item;
  const dx = mx - endX, dy = my - endY, d = Math.hypot(dx, dy);
  if (d < 0.15) return;
  const ux = dx / d, uy = dy / d;
  const base = rgb(color);
  const hasOutline = look.outlineWidth > 0;
  const inkPx = hasOutline ? Math.max(INK_W_MIN, look.outlineWidth * zoomW * INK_W_MUL * 1.35) : 0;
  const ringFrac = hasOutline ? INK_RING_FRAC * Math.min(1.35, Math.max(0.65, look.outlineWidth * 0.72)) : 0;
  const rInner = Math.max(0, endR * (1 - ringFrac));
  const halfOut = width + inkPx;
  const inkStart = Math.min(d, Math.sqrt(Math.max(0, rInner * rInner - halfOut * halfOut)));
  const fillStart = hasOutline ? Math.min(inkStart, rInner * 0.58) : Math.min(d, endR * 0.65);

  if (hasOutline && (phase === 'both' || phase === 'ink') && d > inkStart + 0.15) {
    const ax = endX + ux * inkStart, ay = endY + uy * inkStart;
    const bx = mx + ux * 0.3, by = my + uy * 0.3;
    const nx = -uy * halfOut, ny = ux * halfOut;
    ctx.fillStyle = py2dInkColor(base, look.outlineTint, dark);
    ctx.beginPath();
    ctx.moveTo(ax - nx, ay - ny); ctx.lineTo(bx - nx, by - ny);
    ctx.lineTo(bx + nx, by + ny); ctx.lineTo(ax + nx, ay + ny);
    ctx.closePath(); ctx.fill();
  }
  if (phase === 'both' || phase === 'fill') {
    const sx = washShift ? washShift[0] : 0, sy = washShift ? washShift[1] : 0;
    const ax = endX + ux * fillStart + sx, ay = endY + uy * fillStart + sy;
    const bx = mx + ux * 0.42 + sx, by = my + uy * 0.42 + sy;
    let nx = -uy * width, ny = ux * width;
    if (nx * LIGHT[0] - ny * LIGHT[1] < 0) { nx = -nx; ny = -ny; }
    const soft = v => 1 + (v - 1) * look.shade;
    const paperRGB = dark ? [0, 0, 0] : [255, 255, 255];
    const hi = py2dShade(base, 1, 1, soft(1) + LIGHT_HI * look.highlight * 0.38, paperRGB);
    const mid = py2dShade(base, 1, 1, soft(LUM_NEUTRAL + 0.08), paperRGB);
    const sh = py2dShade(base, 1, 1, soft(LIGHT_AMB), paperRGB);
    if (width > 1.8) {
      const grad = ctx.createLinearGradient(ax + nx, ay + ny, ax - nx, ay - ny);
      if (look.smooth) {
        grad.addColorStop(0, hi); grad.addColorStop(0.45, mid); grad.addColorStop(1, sh);
      } else {
        grad.addColorStop(0, hi); grad.addColorStop(0.30, hi);
        grad.addColorStop(0.34, mid); grad.addColorStop(0.72, mid);
        grad.addColorStop(0.76, sh); grad.addColorStop(1, sh);
      }
      ctx.fillStyle = grad;
    } else {
      ctx.fillStyle = mid;
    }
    ctx.beginPath(); ctx.arc(ax, ay, width, 0, Math.PI * 2); ctx.fill();
    ctx.beginPath();
    ctx.moveTo(ax - nx, ay - ny); ctx.lineTo(bx - nx, by - ny);
    ctx.lineTo(bx + nx, by + ny); ctx.lineTo(ax + nx, ay + ny);
    ctx.closePath(); ctx.fill();
  }
}

function hermite(p1, p2, m1, m2, u) {
  const t2 = u * u, t3 = t2 * u;
  const h00 = 2 * t3 - 3 * t2 + 1, h10 = t3 - 2 * t2 + u, h01 = -2 * t3 + 3 * t2, h11 = t3 - t2;
  return [
    h00 * p1[0] + h10 * m1[0] + h01 * p2[0] + h11 * m2[0],
    h00 * p1[1] + h10 * m1[1] + h01 * p2[1] + h11 * m2[1],
    h00 * p1[2] + h10 * m1[2] + h01 * p2[2] + h11 * m2[2],
  ];
}

// Derivative along a trace at node j: from the three nodes on one side (dir) ...
const oneSided = (p, j, dir, a = HT1_A, b = HT1_B, c = HT1_C) => [0, 1, 2].map(k =>
  dir * (a * (p[j + dir][k] - p[j][k]) + b * (p[j + 2 * dir][k] - p[j][k]) + c * (p[j + 3 * dir][k] - p[j][k])));
// ... or, away from the ends, from two on each.
function tangentAt(p, j) {
  const last = p.length - 1;
  if (j < 2 && j + 3 <= last) return oneSided(p, j, 1);
  if (j + 2 > last && j >= 3) return oneSided(p, j, -1);
  const at = i => p[Math.min(last, Math.max(0, i))];
  const q0 = at(j - 2), q1 = at(j - 1), q2 = at(j + 1), q3 = at(j + 2);
  return [0, 1, 2].map(k => HTAN_A * (q2[k] - q1[k]) + HTAN_B * (q3[k] - q0[k]));
}

// A chain's trace, cap to cap: each node's atom, class, colour and place along the drawing (0-1).
function chainTrace(protein, chainIdx, codes, colorAt, [u0, u1] = [0, 1]) {
  const {head, tail, residues} = protein.chains[chainIdx], m = residues.length;
  const offset = protein.chains.slice(0, chainIdx).reduce((sum, c) => sum + c.residues.length, 0);
  const node = (atom, i, cls, t, residue = null) => ({atom, cls, residue, color: colorAt(chainIdx, i, m, cls), u: u0 + (u1 - u0) * t});
  return [
    ...(head != null ? [node(head, 0, 'C', 0)] : []),
    ...residues.map((r, i) => node(r.ca, i, codes ? cartoonClass(codes[offset + i]) : 'C', m > 1 ? i / (m - 1) : 0.5, r)),
    ...(tail != null ? [node(tail, m - 1, 'C', 1)] : []),
  ];
}

// Classic SO3LR 3D Catmull-Rom elliptical ribbon/coil mesh ('cartoon' mode).
const classicSections = {H:[1.25,0.26], G:[1.25,0.26], I:[1.25,0.26], E:[1.05,0.3], T:[0.3,0.3], C:[0.3,0.3]};
function catmull(p0, p1, p2, p3, t) {
  const t2 = t * t, t3 = t2 * t;
  return [0,1,2].map(k => 0.5 * (2 * p1[k] + (p2[k] - p0[k]) * t + (2 * p0[k] - 5 * p1[k] + 4 * p2[k] - p3[k]) * t2 + (3 * p1[k] - p0[k] - 3 * p2[k] + p3[k]) * t3));
}
const ringTrig = new Map();
function trigTable(K) {
  let tab = ringTrig.get(K);
  if (!tab) {
    const cos = new Float64Array(K), sin = new Float64Array(K);
    for (let j = 0; j < K; j++) { cos[j] = Math.cos((2 * Math.PI * j) / K); sin[j] = Math.sin((2 * Math.PI * j) / K); }
    tab = { cos, sin };
    ringTrig.set(K, tab);
  }
  return tab;
}
function buildClassicCartoon(protein, P, codes, S, K, coilRadius, residueColorAt) {
  const { cos: cosT, sin: sinT } = trigTable(K);
  const section = c => (c === 'C' || c === 'T') ? [coilRadius, coilRadius] : (classicSections[c] ?? [coilRadius, coilRadius]);
  const tubes = [];
  protein.chains.forEach((_, chainIdx) => {
    const trace = chainTrace(protein, chainIdx, codes, residueColorAt);
    const guide = trace.map(n => P[n.atom]), cls = trace.map(n => n.cls), cols = trace.map(n => n.color);
    const side = trace.map(({residue: r}) => r && minus(P[r.o], P[r.c]));
    const g = guide.length;
    for (let k = 0; k < g; k++) side[k] ??= side[k + 1] ?? side[k - 1] ?? [0, 0, 1];
    const tangent = k => unit(minus(guide[Math.min(g - 1, k + 1)], guide[Math.max(0, k - 1)]));
    for (let k = 1; k < g - 1; k++) if ('HGI'.includes(cls[k])) {
      side[k] = cross(tangent(k), minus(plus(guide[k - 1], guide[k + 1]), scale(guide[k], 2)));
    }
    for (let k = 0; k < g; k++) {
      const t = tangent(k);
      let d = unit(minus(side[k], scale(t, inner(side[k], t))));
      if (k && inner(d, side[k - 1]) < 0) d = scale(d, -1);
      side[k] = d;
    }
    const raw = side.slice();
    for (let k = 0; k < g; k++) {
      const t = tangent(k), d = plus(plus(raw[Math.max(0, k - 1)], scale(raw[k], 2)), raw[Math.min(g - 1, k + 1)]);
      side[k] = unit(minus(d, scale(t, inner(d, t))));
    }
    const samples = [];
    for (let k = 0; k < g - 1; k++) {
      const p0 = guide[Math.max(0, k - 1)], p1 = guide[k], p2 = guide[k + 1], p3 = guide[Math.min(g - 1, k + 2)];
      const [a0, b0] = section(cls[k]), [a1, b1] = section(cls[k + 1]);
      const arrow = cls[k] === 'E' && cls[k + 1] !== 'E';
      for (let s = 0; s <= S; s++) {
        if (s === S && k < g - 2) break;
        const t = s / S, X = catmull(p0, p1, p2, p3, t), D = plus(scale(side[k], 1 - t), scale(side[k + 1], t));
        if (arrow) {
          if (s === 0) samples.push({X, D, a: a0, b: b0, color: cols[k]});
          samples.push({X, D, a: 1.75 * (1 - t) + a1 * t, b: b0 + (b1 - b0) * t, color: cols[k], back: s === 0});
        } else {
          const w = cls[k] === cls[k + 1] ? 0 : smooth((t - 0.2) / 0.6);
          samples.push({X, D, a: a0 + (a1 - a0) * w, b: b0 + (b1 - b0) * w, color: t < 0.5 ? cols[k] : cols[k + 1]});
        }
      }
    }
    const rings = samples.map((q, s) => {
      const prev = samples[Math.max(0, s - 1)].X, next = samples[Math.min(samples.length - 1, s + 1)].X;
      let T = minus(next, prev);
      if (Math.hypot(...T) < 1e-9) T = minus(samples[Math.min(samples.length - 1, s + 2)].X, samples[Math.max(0, s - 2)].X);
      T = unit(T);
      const rawD = minus(q.D, scale(T, inner(q.D, T)));
      const D = len3(...rawD) > 1e-9 ? unit(rawD) : unit(cross(T, Math.abs(T[0]) < 0.9 ? [1, 0, 0] : [0, 1, 0]));
      const N = cross(T, D);
      const points = [], normals = [];
      for (let j = 0; j < K; j++) {
        const c = cosT[j], s2 = sinT[j];
        points.push([q.X[0] + D[0] * q.a * c + N[0] * q.b * s2, q.X[1] + D[1] * q.a * c + N[1] * q.b * s2, q.X[2] + D[2] * q.a * c + N[2] * q.b * s2]);
        normals.push(unit([D[0] * q.b * c + N[0] * q.a * s2, D[1] * q.b * c + N[1] * q.a * s2, D[2] * q.b * c + N[2] * q.a * s2]));
      }
      return {points, normals, T, color: q.color, back: q.back};
    });
    tubes.push(rings);
  });
  return tubes;
}

// Precompute per-chain raw trace, 3-state sec, raw curvature side vectors, sheet flattening, and tangents
// matching py2Dmol src/cartoon/geom.js drawRun() (L6874, L7363-8835).
function buildPy2dCartoonChains(protein, P, codes, lookKey, residueColorAt, ssMode, uRangeAt) {
  const look = LOOK_DEFAULTS[lookKey] ?? LOOK_DEFAULTS.richardson;
  const rich = lookKey === 'richardson';
  const WIDTHS = rich ? RICH_HALF_A : SS_HALF_A;
  const widthScale = (look.width || PRESET_WIDTH) / 3.0;
  const thickScale = (look.thickness ?? 0) / 2;
  const arrowsOn = look.arrows !== false;
  const nsub0 = Math.max(2, Math.round(8 * ((look.detail || 4) / 8)));

  const chains = [];
  protein.chains.forEach((chain, chainIdx) => {
    if (chain.residues.length < 2) return;
    const trace = chainTrace(protein, chainIdx, codes, residueColorAt, uRangeAt(chainIdx));
    const rawPts = trace.map(n => P[n.atom]), sec = trace.map(n => n.cls), resCols = trace.map(n => rgb(n.color));

    // Drop single-residue strand runs (py2Dmol SS.minStrand = 2).
    const g = rawPts.length;
    for (let i = 0; i < g; ) {
      if (sec[i] !== 'E') { i++; continue; }
      let j = i;
      while (j < g && sec[j] === 'E') j++;
      if (j - i < 2) for (let k = i; k < j; k++) sec[k] = 'C';
      i = j;
    }

    // Side vectors from UNFLATTENED trace (src/cartoon/geom.js sideOf, L6874-6914).
    const sideOf = idx => {
      const end = g >= 4 && (idx === 0 ? 1 : idx === g - 1 ? -1 : 0);
      let t, k;
      if (end) {
        t = oneSided(rawPts, idx, end);
        k = oneSided(rawPts, idx, end, HK1_A, HK1_B, HK1_C).map(v => end * v);
      } else {
        const a = rawPts[Math.max(0, idx - 1)], b = rawPts[idx], c = rawPts[Math.min(g - 1, idx + 1)];
        t = minus(c, a);
        k = [0, 1, 2].map(i => a[i] + c[i] - 2 * b[i]);
      }
      const side = cross(t, k), length = len3(...side);
      return length > 1e-9 ? side.map(v => v / length) : null;
    };

    const rawSides = new Array(g);
    for (let i = 0; i < g; i++) rawSides[i] = sideOf(i);
    let firstDef = rawSides.findIndex(Boolean);
    if (firstDef < 0) firstDef = 0;
    for (let i = 0; i < firstDef; i++) rawSides[i] = rawSides[firstDef];

    const sides = new Array(g);
    let prevSide = null;
    for (let i = 0; i < g; i++) {
      let sv = rawSides[i] || prevSide || [0, 0, 1];
      if (prevSide && inner(sv, prevSide) < 0) sv = [-sv[0], -sv[1], -sv[2]];
      sides[i] = sv;
      prevSide = sv;
    }

    // Smooth strand side vectors over ±SHEET_SMOOTH so β-strands form flat blades instead of twisting with pleat.
    const preSmooth = sides.slice();
    for (let i = 0; i < g; i++) {
      if (sec[i] !== 'E') continue;
      let sx = 0, sy = 0, sz = 0;
      for (let j = Math.max(0, i - SHEET_SMOOTH); j <= Math.min(g - 1, i + SHEET_SMOOTH); j++) {
        if (sec[j] !== 'E') continue;
        sx += preSmooth[j][0]; sy += preSmooth[j][1]; sz += preSmooth[j][2];
      }
      const ml = len3(sx, sy, sz);
      if (ml > 1e-9) sides[i] = [sx / ml, sy / ml, sz / ml];
    }

    // Sheet centreline flattening (look.sheetFlat = 1.0 on richardson & 3d, 0 on ribbon).
    let pts = rawPts;
    if (look.sheetFlat > 0) {
      pts = rawPts.slice();
      for (let pass = 0; pass < 2; pass++) {
        const src = pts.slice();
        for (let i = 1; i < g - 1; i++) {
          if (sec[i] === 'E' && (sec[i - 1] === 'E' || sec[i + 1] === 'E')) {
            const avg = [
              0.25 * src[i - 1][0] + 0.5 * src[i][0] + 0.25 * src[i + 1][0],
              0.25 * src[i - 1][1] + 0.5 * src[i][1] + 0.25 * src[i + 1][1],
              0.25 * src[i - 1][2] + 0.5 * src[i][2] + 0.25 * src[i + 1][2],
            ];
            pts[i] = mix(src[i], avg, look.sheetFlat);
          }
        }
      }
    }

    const wrap = k => Math.min(g - 1, Math.max(0, k));
    const sideTanAt = (j, t0) => isHelix(t0) ? tangentAt(sides, j)
      : minus(sides[wrap(j + 1)], sides[wrap(j - 1)]).map(v => 0.5 * v);

    const halfW = j => (WIDTHS[sec[wrap(j)]] || WIDTHS.C) * widthScale;
    const halfT = j => {
      if (!rich) return thickScale;
      const t = sec[wrap(j)];
      return thickScale * (RICH_TH_REL[t] ?? RICH_TH_REL.C);
    };
    const isArrowInterval = j => arrowsOn && j >= 0 && j + 1 < g
      && sec[j] === 'E' && sec[j + 1] === 'E' && (j + 2 >= g || sec[j + 2] !== 'E');

    const intervals = [];
    for (let i = 0; i < g - 1; i++) {
      const iN = i + 1;
      const t0 = sec[i], t1 = sec[iN];
      const bothHelix = isHelix(t0) && isHelix(t1);
      const anyHelix = isHelix(t0) || isHelix(t1);
      const ssCls = t0 === t1 ? t0 : (bothHelix ? 'H' : (anyHelix ? (isHelix(t0) ? t0 : t1) : 'C'));
      const isElem = bothHelix || (t0 === 'E' && t1 === 'E');
      const squareLoop = !isElem;
      let col = resCols[i], colFar = resCols[iN];
      if (ssMode) {
        if (bothHelix && t0 !== t1) {
          col = rgb(cartoonColor(t0, ssMode));
          colFar = rgb(cartoonColor(t1, ssMode));
        } else {
          const palCol = rgb(cartoonColor(ssCls, ssMode));
          col = palCol; colFar = palCol;
        }
      }

      const afterArrow = isArrowInterval(i - 1);
      const beforeStrand = arrowsOn && sec[iN] === 'E' && sec[i] !== 'E';
      const startStep = arrowsOn && sec[i] === 'E' && i > 0 && sec[i - 1] !== 'E';
      const tipStep = afterArrow && !startStep && nsub0 >= 3 && halfT(i) > 1e-6;
      const hwA = halfW(afterArrow ? iN : i), hwB = halfW(beforeStrand ? i : iN);
      const htA = halfT(afterArrow ? iN : i), htB = halfT(beforeStrand ? i : iN);
      const hwRim = startStep ? halfW(i - 1) : (tipStep ? RICH_ARROW_TIP * widthScale : 0);
      const htRim = startStep ? halfT(i - 1) : (tipStep ? halfT(i) : 0);
      const arrowHead = isArrowInterval(i);
      const arrowBase = (WIDTHS.E || SS_HALF_A.E) * widthScale;
      const tipHW = RICH_ARROW_TIP * widthScale;

      const pa = pts[i], pb = pts[iN];
      const mA = tangentAt(pts, i), mB = tangentAt(pts, iN);
      const s1 = sides[i];
      let s2 = sides[iN];
      if (inner(s1, s2) < 0) s2 = [-s2[0], -s2[1], -s2[2]];
      const nTanA = sideTanAt(i, t0), nTanB = sideTanAt(iN, t1);

      let dupSeam = arrowHead && nsub0 >= 3;
      let dupRim = (startStep && nsub0 >= (dupSeam ? 4 : 2)) || tipStep;
      if (arrowHead && startStep && !(dupSeam && dupRim)) {
        dupSeam = false;
        dupRim = true;
      }
      const headFillsInterval = !dupSeam;
      let arrowU = 0.5;
      if (arrowHead) {
        const SN = 16;
        const cum = new Float64Array(SN + 1);
        let prev = pa;
        for (let k = 1; k <= SN; k++) {
          const cur = hermite(pa, pb, mA, mB, k / SN);
          cum[k] = cum[k - 1] + len3(cur[0] - prev[0], cur[1] - prev[1], cur[2] - prev[2]);
          prev = cur;
        }
        const total = cum[SN];
        if (total > 1e-6) {
          if (headFillsInterval) arrowU = 0;
          else {
            const headLen = Math.min(total * 0.85, ARROW_LEN_A);
            const target = total - headLen;
            let k = SN;
            while (k > 0 && cum[k - 1] > target) k--;
            const c0 = cum[Math.max(0, k - 1)], c1 = cum[k];
            const f = c1 > c0 ? (target - c0) / (c1 - c0) : 0;
            arrowU = Math.min(0.98, Math.max(0.02, (k - 1 + f) / SN));
          }
        }
      }

      const us = [];
      let seamIdx = -1, rimIdx = -1;
      if (dupSeam || dupRim) {
        const dups = (dupSeam ? 1 : 0) + (dupRim ? 1 : 0);
        const seg = nsub0 - dups;
        const list = [];
        let seamPos = -1;
        if (dupSeam) {
          const shaftN = Math.max(1, Math.floor(seg / 2)), barbN = seg - shaftN;
          for (let k = 0; k <= shaftN; k++) list.push(arrowU * k / shaftN);
          seamPos = list.length - 1;
          for (let k = 1; k <= barbN; k++) list.push(arrowU + (1 - arrowU) * k / barbN);
        } else {
          for (let k = 0; k <= seg; k++) list.push(k / seg);
        }
        for (let k = 0; k < list.length; k++) {
          if (k === 0 && dupRim) { rimIdx = us.length; us.push(0); }
          us.push(list[k]);
          if (k === seamPos) { seamIdx = us.length - 1; us.push(list[k]); }
        }
        if (arrowHead && seamIdx < 0 && rimIdx >= 0) seamIdx = rimIdx;
      } else {
        for (let k = 0; k <= nsub0; k++) us.push(k / nsub0);
      }

      // Concavity vector in model space (src/cartoon/geom.js L8815-8835).
      const qm = pts[wrap(i - 1)], q1 = pts[i], q2 = pts[iN], qp = pts[wrap(i + 2)];
      let kvx = (qm[0] + q2[0] - 2 * q1[0] + q1[0] + qp[0] - 2 * q2[0]) / 2;
      let kvy = (qm[1] + q2[1] - 2 * q1[1] + q1[1] + qp[1] - 2 * q2[1]) / 2;
      let kvz = (qm[2] + q2[2] - 2 * q1[2] + q1[2] + qp[2] - 2 * q2[2]) / 2;
      const km = len3(kvx, kvy, kvz);
      const kw = clamp01((km - 0.5) / 1.5);
      const kv = km > 1e-9 ? [(kvx / km) * kw, (kvy / km) * kw, (kvz / km) * kw] : [0, 0, 0];

      const stations = [];
      for (let k = 0; k < us.length; k++) {
        const u = us[k];
        const afterSeam = arrowHead && k > seamIdx;
        const atRim = rimIdx >= 0 && k === rimIdx;
        const pos = hermite(pa, pb, mA, mB, u);
        const nVec = unit(hermite(s1, s2, nTanA, nTanB, u));
        const t2 = u * u, d00 = 6 * t2 - 6 * u, d10 = 3 * t2 - 4 * u + 1, d01 = -6 * t2 + 6 * u, d11 = 3 * t2 - 2 * u;
        const tVec = unit([0, 1, 2].map(i => d00 * pa[i] + d10 * mA[i] + d01 * pb[i] + d11 * mB[i]));
        const rawB = cross(tVec, nVec);
        const bVec = len3(...rawB) > 1e-9 ? unit(rawB) : unit(cross(tVec, Math.abs(tVec[0]) < 0.9 ? [1, 0, 0] : [0, 1, 0]));
        const uu = u * u * (3 - 2 * u);
        let hwU = hwA + (hwB - hwA) * uu;
        let htU = htA + (htB - htA) * uu;
        if (arrowHead) {
          const v = afterSeam ? (u - arrowU) / Math.max(1e-6, 1 - arrowU) : 0;
          hwU = afterSeam ? arrowBase * RICH_ARROW_W + (tipHW - arrowBase * RICH_ARROW_W) * v : arrowBase;
        }
        if (atRim) { hwU = hwRim; htU = htRim; }
        else if (startStep && !dupRim) {
          const uv = Math.min(1, u * nsub0);
          const u2 = uv * uv * (3 - 2 * uv);
          hwU = hwRim + (hwU - hwRim) * u2;
          htU = htRim + (htU - htRim) * u2;
        }
        stations.push({
          pos, nVec, bVec, tVec,
          hw: hwU, ht: htU,
          oK: inner(bVec, kv),
        });
      }

      intervals.push({
        stations,
        seamIdx,
        ssCls,
        squareLoop,
        arrowHead,
        col,
        colFar,
        capStart: i === 0,
        capEnd: iN === g - 1,
        u0: trace[i].u,
        u1: trace[iN].u,
      });
    }
    chains.push(intervals);
  });
  return chains;
}

// Compute planar geometry (centroid, glycosidic long axis, ring normal, in-plane width, slab endpoints)
// for a single nucleobase directly from its heavy-atom 3D coordinates.
function nucleobaseFrame(nt, P, fallbackFrom) {
  const pN = P[nt.nBase];
  let cx = 0, cy = 0, cz = 0;
  const bh = nt.baseHeavy;
  for (let k = 0; k < bh.length; k++) {
    const pt = P[bh[k]];
    cx += pt[0]; cy += pt[1]; cz += pt[2];
  }
  const cBase = [cx / bh.length, cy / bh.length, cz / bh.length];
  const rawU = minus(cBase, pN);
  const axisU = len3(...rawU) > 1e-4 ? unit(rawU) : unit(minus(cBase, fallbackFrom));

  // Area-weighted ring normal from heavy-atom vectors relative to centroid.
  let nx = 0, ny = 0, nz = 0;
  let ref = null;
  for (let a = 0; a < bh.length; a++) {
    const va = minus(P[bh[a]], cBase);
    for (let b = a + 1; b < bh.length; b++) {
      const cr = cross(va, minus(P[bh[b]], cBase));
      const cl = len3(...cr);
      if (cl < 0.15) continue;
      if (!ref) ref = cr;
      const sgn = inner(cr, ref) >= 0 ? 1 : -1;
      nx += sgn * cr[0]; ny += sgn * cr[1]; nz += sgn * cr[2];
    }
  }
  let planeN = len3(nx, ny, nz) > 1e-5
    ? unit([nx, ny, nz])
    : unit(cross(axisU, Math.abs(axisU[0]) < 0.9 ? [1, 0, 0] : [0, 1, 0]));
  const rawW = cross(planeN, axisU);
  const axisW = len3(...rawW) > 1e-5 ? unit(rawW) : unit(cross(axisU, Math.abs(axisU[1]) < 0.9 ? [0, 1, 0] : [1, 0, 0]));
  planeN = unit(cross(axisU, axisW));

  let uMax = 0, wMin = Infinity, wMax = -Infinity;
  for (let k = 0; k < bh.length; k++) {
    const pt = P[bh[k]];
    const du = inner(minus(pt, pN), axisU);
    if (du > uMax) uMax = du;
    const dw = inner(minus(pt, cBase), axisW);
    if (dw < wMin) wMin = dw;
    if (dw > wMax) wMax = dw;
  }
  const wCenter = Number.isFinite(wMin) && Number.isFinite(wMax) ? 0.5 * (wMin + wMax) : 0;
  const wSpan = Number.isFinite(wMin) && Number.isFinite(wMax) ? 0.5 * (wMax - wMin) : 1.0;
  const wHalf = Math.max(nt.isPurine ? 1.02 : 0.84, Math.min(nt.isPurine ? 1.50 : 1.16, wSpan + 0.22));
  const slabStart = plus(plus(pN, scale(axisU, 0.12)), scale(axisW, wCenter * 0.55));
  const slabEnd = plus(plus(pN, scale(axisU, Math.max(nt.isPurine ? 3.2 : 2.3, uMax + 0.24))), scale(axisW, wCenter));
  return { cBase, pN, axisU, axisW, planeN, wHalf, slabStart, slabEnd };
}

// Build smooth phosphate-backbone ribbon intervals + slender rungs + planar nucleobase slabs
// in the exact same station-slab representation as buildPy2dCartoonChains so DNA/RNA inherit
// CAD hidden-line ink outlines, Richardson/3D shading, depth slabbing, and sketch reveal natively.
function buildPy2dNucleicChains(nucleic, P, lookKey, nucColorAt, uRangeAt) {
  const look = LOOK_DEFAULTS[lookKey] ?? LOOK_DEFAULTS.richardson;
  const rich = lookKey === 'richardson';
  const widthScale = (look.width || PRESET_WIDTH) / 3.0;
  const arrowsOn = look.arrows !== false;
  const nsub0 = Math.max(3, Math.round(8 * ((look.detail || 4) / 8)));
  const bbHW = 0.86 * widthScale;
  const bbHT = (rich ? 0.25 : 0.29) * Math.max(0.8, Math.min(1.25, widthScale));
  const tipHW = 0.10 * widthScale;

  const chains = [];
  nucleic.chains.forEach((chain, chainIdx) => {
    const res = chain.residues;
    const m = res.length;
    if (m < 2) return;
    const [uStart, uEnd] = uRangeAt(chainIdx);
    const pts = new Array(m + 1);
    for (let i = 0; i < m; i++) pts[i] = P[res[i].anchor];
    pts[m] = P[res[m - 1].o3 ?? res[m - 1].c3];
    const g = m + 1;

    // Precompute base frames and orient the phosphate ribbon smoothly tangential to the helix.
    const baseFrames = res.map((nt, i) => nucleobaseFrame(nt, P, pts[i]));
    const sides = new Array(g);
    let prevSide = null;
    for (let i = 0; i < g; i++) {
      const ntIdx = Math.min(m - 1, i);
      const t = tangentAt(pts, i);
      const toBase = minus(baseFrames[ntIdx].cBase, pts[i]);
      const cr = cross(t, toBase);
      let sv = len3(...cr) > 1e-5
        ? unit(cr)
        : (prevSide || unit(cross(t, Math.abs(t[0]) < 0.9 ? [1, 0, 0] : [0, 1, 0])));
      if (prevSide && inner(sv, prevSide) < 0) sv = [-sv[0], -sv[1], -sv[2]];
      sides[i] = sv;
      prevSide = sv;
    }
    const wrap = k => Math.min(g - 1, Math.max(0, k));
    const sideTanAt = j => minus(sides[wrap(j + 1)], sides[wrap(j - 1)]).map(v => 0.5 * v);

    const intervals = [];
    for (let i = 0; i < m; i++) {
      const iN = i + 1;
      const pa = pts[i], pb = pts[iN];
      const mA = tangentAt(pts, i), mB = tangentAt(pts, iN);
      const s1 = sides[i];
      let s2 = sides[iN];
      if (inner(s1, s2) < 0) s2 = [-s2[0], -s2[1], -s2[2]];
      const nTanA = sideTanAt(i), nTanB = sideTanAt(iN);

      const u0 = uStart + (uEnd - uStart) * (i / m);
      const u1 = uStart + (uEnd - uStart) * ((i + 1) / m);
      const cA = nucColorAt(chainIdx, i, m, res[i]);
      const cB = nucColorAt(chainIdx, Math.min(m - 1, i + 1), m, res[Math.min(m - 1, i + 1)]);
      const bbColA = rgb(cA.backbone);
      const bbColB = rgb(cB.backbone);
      const arrowHead = arrowsOn && i === m - 1;
      const arrowU = 0.48;

      const us = [];
      let seamIdx = -1;
      if (arrowHead && nsub0 >= 3) {
        const shaftN = Math.max(1, Math.floor((nsub0 - 1) / 2));
        const barbN = Math.max(1, nsub0 - 1 - shaftN);
        for (let k = 0; k <= shaftN; k++) us.push(arrowU * k / shaftN);
        seamIdx = us.length - 1;
        us.push(arrowU);
        for (let k = 1; k <= barbN; k++) us.push(arrowU + (1 - arrowU) * k / barbN);
      } else {
        for (let k = 0; k <= nsub0; k++) us.push(k / nsub0);
      }

      const qm = pts[wrap(i - 1)], q1 = pts[i], q2 = pts[iN], qp = pts[wrap(i + 2)];
      const kvx = (qm[0] + q2[0] - 2 * q1[0] + q1[0] + qp[0] - 2 * q2[0]) / 2;
      const kvy = (qm[1] + q2[1] - 2 * q1[1] + q1[1] + qp[1] - 2 * q2[1]) / 2;
      const kvz = (qm[2] + q2[2] - 2 * q1[2] + q1[2] + qp[2] - 2 * q2[2]) / 2;
      const km = len3(kvx, kvy, kvz);
      const kw = clamp01((km - 0.5) / 1.5);
      const kv = km > 1e-9 ? [(kvx / km) * kw, (kvy / km) * kw, (kvz / km) * kw] : [0, 0, 0];

      const stations = [];
      for (let k = 0; k < us.length; k++) {
        const u = us[k];
        const pos = hermite(pa, pb, mA, mB, u);
        const nVec = unit(hermite(s1, s2, nTanA, nTanB, u));
        const t2 = u * u, d00 = 6 * t2 - 6 * u, d10 = 3 * t2 - 4 * u + 1, d01 = -6 * t2 + 6 * u, d11 = 3 * t2 - 2 * u;
        const tVec = unit([0, 1, 2].map(d => d00 * pa[d] + d10 * mA[d] + d01 * pb[d] + d11 * mB[d]));
        const rawB = cross(tVec, nVec);
        const bVec = len3(...rawB) > 1e-9 ? unit(rawB) : unit(cross(tVec, Math.abs(tVec[0]) < 0.9 ? [1, 0, 0] : [0, 1, 0]));
        let hwU = bbHW;
        if (arrowHead && seamIdx >= 0 && k > seamIdx) {
          const v = (u - arrowU) / Math.max(1e-6, 1 - arrowU);
          hwU = bbHW * 1.62 + (tipHW - bbHW * 1.62) * v;
        }
        stations.push({ pos, nVec, bVec, tVec, hw: hwU, ht: bbHT, oK: inner(bVec, kv) });
      }
      intervals.push({
        stations,
        seamIdx,
        ssCls: 'N',
        squareLoop: false,
        arrowHead,
        col: bbColA,
        colFar: bbColB,
        capStart: i === 0,
        capEnd: i === m - 1,
        u0,
        u1,
      });

      // Slender rung connecting the backbone spline midpoint to the nucleobase slab, plus the slab itself.
      const bf = baseFrames[i];
      const pRib = hermite(pa, pb, mA, mB, 0.45);
      const uMid = 0.5 * (u0 + u1);
      const rungDir = minus(bf.slabStart, pRib);
      if (len3(...rungDir) > 0.25) {
        const rungT = unit(rungDir);
        const rawRN = cross(bf.planeN, rungT);
        const rungN = len3(...rawRN) > 1e-4 ? unit(rawRN) : bf.axisW;
        const rungB = unit(cross(rungT, rungN));
        const rHW = 0.21 * Math.max(0.85, Math.min(1.15, widthScale));
        const rHT = 0.19 * Math.max(0.85, Math.min(1.15, widthScale));
        intervals.push({
          stations: [
            { pos: pRib, nVec: rungN, bVec: rungB, tVec: rungT, hw: rHW, ht: rHT, oK: 0 },
            { pos: mix(pRib, bf.slabStart, 0.5), nVec: rungN, bVec: rungB, tVec: rungT, hw: rHW, ht: rHT, oK: 0 },
            { pos: bf.slabStart, nVec: rungN, bVec: rungB, tVec: rungT, hw: rHW, ht: rHT, oK: 0 },
          ],
          seamIdx: -1,
          ssCls: 'N',
          squareLoop: true,
          arrowHead: false,
          col: bbColA,
          colFar: bbColA,
          capStart: false,
          capEnd: false,
          u0: uMid,
          u1: uMid,
        });
      }

      const slabDir = minus(bf.slabEnd, bf.slabStart);
      if (len3(...slabDir) > 0.3) {
        const slabT = unit(slabDir);
        const rawSN = cross(bf.planeN, slabT);
        const slabN = len3(...rawSN) > 1e-4 ? unit(rawSN) : bf.axisW;
        const slabB = unit(cross(slabT, slabN));
        const baseCol = rgb(cA.base);
        const sHT = 0.21;
        intervals.push({
          stations: [
            { pos: bf.slabStart, nVec: slabN, bVec: slabB, tVec: slabT, hw: bf.wHalf, ht: sHT, oK: 0 },
            { pos: mix(bf.slabStart, bf.slabEnd, 0.5), nVec: slabN, bVec: slabB, tVec: slabT, hw: bf.wHalf, ht: sHT, oK: 0 },
            { pos: bf.slabEnd, nVec: slabN, bVec: slabB, tVec: slabT, hw: bf.wHalf, ht: sHT, oK: 0 },
          ],
          seamIdx: -1,
          ssCls: 'N',
          squareLoop: false,
          arrowHead: false,
          col: baseCol,
          colFar: baseCol,
          capStart: true,
          capEnd: true,
          u0: uMid,
          u1: uMid,
        });
      }
    }
    chains.push(intervals);
  });
  return chains;
}

// Convex-hull + crease silhouette emitter from py2Dmol (src/cartoon/geom.js emitSlabInk, L5532-5742).
const _hx = new Float64Array(8), _hy = new Float64Array(8);
const _idx8 = [0, 1, 2, 3, 4, 5, 6, 7], _hull = [];
const _v0 = new Float64Array(4), _v1 = new Float64Array(4);

function emitSlabInk(inkCurves, Lp, Lm, Rp, Rm, oN, oB, oK, col, colFar, midStation, u0, u1, outerOnly) {
  const nsF = Lp.length;
  const curves = [Lp, Lm, Rp, Rm];
  const visC = [new Uint8Array(nsF - 1), new Uint8Array(nsF - 1), new Uint8Array(nsF - 1), new Uint8Array(nsF - 1)];
  const cross2 = (ox, oy, ax, ay, bx, by) => (ax - ox) * (by - oy) - (ay - oy) * (bx - ox);
  const TOL2 = 1.5 * 1.5;

  for (let s = 0; s + 1 < nsF; s++) {
    for (let c = 0; c < 4; c++) {
      _hx[c * 2] = curves[c][s][0]; _hy[c * 2] = curves[c][s][1];
      _hx[c * 2 + 1] = curves[c][s + 1][0]; _hy[c * 2 + 1] = curves[c][s + 1][1];
    }
    for (let k = 0; k < 8; k++) _idx8[k] = k;
    for (let i = 1; i < 8; i++) {
      const key = _idx8[i], kx = _hx[key], ky = _hy[key];
      let j = i - 1;
      while (j >= 0) {
        const ik = _idx8[j], dx = _hx[ik] - kx;
        if (dx > 0 || (dx === 0 && _hy[ik] > ky)) { _idx8[j + 1] = ik; j--; }
        else break;
      }
      _idx8[j + 1] = key;
    }
    _hull.length = 0;
    for (let ii = 0; ii < 8; ii++) {
      const iP = _idx8[ii];
      while (_hull.length >= 2 && cross2(
        _hx[_hull[_hull.length - 2]], _hy[_hull[_hull.length - 2]],
        _hx[_hull[_hull.length - 1]], _hy[_hull[_hull.length - 1]],
        _hx[iP], _hy[iP]) <= 0) _hull.pop();
      _hull.push(iP);
    }
    const lower = _hull.length + 1;
    for (let k = 6; k >= 0; k--) {
      const iP = _idx8[k];
      while (_hull.length >= lower && cross2(
        _hx[_hull[_hull.length - 2]], _hy[_hull[_hull.length - 2]],
        _hx[_hull[_hull.length - 1]], _hy[_hull[_hull.length - 1]],
        _hx[iP], _hy[iP]) <= 0) _hull.pop();
      _hull.push(iP);
    }
    _hull.pop();
    const hLen = _hull.length;
    for (let c8 = 0; c8 < 8; c8++) {
      let on = false;
      for (let h = 0; h < hLen && !on; h++) {
        const a = _hull[h];
        if (a === c8) { on = true; break; }
        const b = _hull[(h + 1) % hLen];
        const abx = _hx[b] - _hx[a], aby = _hy[b] - _hy[a];
        const L2 = abx * abx + aby * aby;
        const t = L2 > 1e-9 ? clamp01(((_hx[c8] - _hx[a]) * abx + (_hy[c8] - _hy[a]) * aby) / L2) : 0;
        const ex = _hx[a] + t * abx - _hx[c8], ey = _hy[a] + t * aby - _hy[c8];
        if (ex * ex + ey * ey <= TOL2) on = true;
      }
      if (on) visC[c8 >> 1][s] = 1;
    }

    const nMid = (oN[s] + oN[s + 1]) * 0.5;
    const bMid = (oB[s] + oB[s + 1]) * 0.5;
    const kMid = (oK[s] + oK[s + 1]) * 0.5;
    const CE = 0.25;
    const topOuter = bMid > CE && kMid <= 0.15;
    const botOuter = bMid < -CE && kMid >= -0.15;
    if (nMid > CE || topOuter) visC[0][s] = 1;
    if (nMid > CE || botOuter) visC[1][s] = 1;
    if (nMid < -CE || topOuter) visC[2][s] = 1;
    if (nMid < -CE || botOuter) visC[3][s] = 1;

    if (outerOnly) {
      let mx0 = 0, my0 = 0, mx1 = 0, my1 = 0;
      for (let c = 0; c < 4; c++) {
        mx0 += curves[c][s][0]; my0 += curves[c][s][1];
        mx1 += curves[c][s + 1][0]; my1 += curves[c][s + 1][1];
      }
      const perpX = (my0 - my1) * 0.25, perpY = (mx1 - mx0) * 0.25;
      if (perpX * perpX + perpY * perpY > 1e-4) {
        let hi0 = -Infinity, lo0 = Infinity, hi1 = -Infinity, lo1 = Infinity;
        for (let c = 0; c < 4; c++) {
          const a = curves[c][s][0] * perpX + curves[c][s][1] * perpY;
          const b = curves[c][s + 1][0] * perpX + curves[c][s + 1][1] * perpY;
          _v0[c] = a; _v1[c] = b;
          if (a > hi0) hi0 = a; if (a < lo0) lo0 = a;
          if (b > hi1) hi1 = b; if (b < lo1) lo1 = b;
        }
        for (let c = 0; c < 4; c++) {
          if (!(_v0[c] >= hi0 || _v1[c] >= hi1 || _v0[c] <= lo0 || _v1[c] <= lo1)) visC[c][s] = 0;
        }
      }
    }
  }

  for (let c = 0; c < 4; c++) {
    let any = false;
    for (let s = 0; s < visC[c].length; s++) if (visC[c][s]) { any = true; break; }
    if (any) {
      inkCurves.push({
        id: inkCurves.length,
        pts: curves[c],
        vis: visC[c],
        col,
        colFar,
        midStation,
        u0,
        u1,
      });
    }
  }
}

// Exact py2Dmol Tube 3D ambient-occlusion shadows & depth-separation tints (src/parts/shadow.js),
// accelerated with a 2D spatial cell grid over (mx, my) so large structures run in O(n) instead of O(n^2).
function computeTubeShadows(segs, order) {
  const n = order.length;
  const shadows = new Float32Array(segs.length).fill(1.0);
  const tints = new Float32Array(segs.length).fill(1.0);
  if (!n) return {shadows, tints};

  let maxEff = REF_LENGTHS.P;
  for (let k = 0; k < n; k++) {
    const s = segs[order[k]];
    const eff = s.isPos ? (REF_LENGTHS[s.type] ?? REF_LENGTHS.P) : s.len;
    if (eff > maxEff) maxEff = eff;
  }
  const useGrid = n > 64;
  const cellSize = Math.max(1.0, maxEff * SHADOW_CUTOFF_MULTIPLIER + Math.max(REF_LENGTHS.P, REF_LENGTHS.L) * SHADOW_OFFSET_MULTIPLIER);
  const invCell = 1 / cellSize;
  const grid = useGrid ? new Map() : null;

  for (let ii = n - 1; ii >= 0; ii--) {
    const i = order[ii], s1 = segs[i];
    let shadowSum = 0, maxTint = 0;
    const refLen1 = REF_LENGTHS[s1.type] ?? REF_LENGTHS.P;
    const effLen1 = s1.isPos ? refLen1 : s1.len;
    const shadowOffset = refLen1 * SHADOW_OFFSET_MULTIPLIER;
    const tintOffset = refLen1 * TINT_OFFSET_MULTIPLIER;

    const visit = (j) => {
      const s2 = segs[j];
      if (s1.group !== s2.group) return;
      const dx = s1.mx - s2.mx, dy = s1.my - s2.my;
      const dist2D_sq = dx * dx + dy * dy;
      const effLen2 = s2.isPos ? (REF_LENGTHS[s2.type] ?? REF_LENGTHS.P) : s2.len;
      const avgLen = (effLen1 + effLen2) * 0.5;
      const shadowCutoff = avgLen * SHADOW_CUTOFF_MULTIPLIER;
      const maxCutoff = shadowCutoff + shadowOffset;
      const maxCutoffSq = maxCutoff * maxCutoff;
      if (dist2D_sq > maxCutoffSq) return;

      const dz = s1.mz - s2.mz;
      const dist3D_sq = dist2D_sq + dz * dz;
      let shadow = 0, tintVal = 0;
      if (dist3D_sq < maxCutoffSq) {
        const sc2 = shadowCutoff * shadowCutoff;
        shadow = sc2 / (sc2 + dist3D_sq * 2.0);
      }
      const tintCutoff = avgLen * TINT_CUTOFF_MULTIPLIER;
      const tintMax = tintCutoff + tintOffset;
      if (dist2D_sq < tintMax * tintMax) {
        const tc2 = tintCutoff * tintCutoff;
        tintVal = tc2 / (tc2 + dist2D_sq * 2.0);
      }
      let mult = s2.type === 'L' ? (REF_LENGTHS.L / REF_LENGTHS.P) : 1.0;
      if (s2.isPos) mult *= 0.5;
      mult *= TUBE_SHADOW_STRENGTH;
      shadowSum = Math.min(shadowSum + shadow * mult, MAX_SHADOW_SUM);
      const tv = tintVal * mult;
      if (tv > maxTint) maxTint = tv;
    };

    if (useGrid) {
      const gx = Math.floor(s1.mx * invCell), gy = Math.floor(s1.my * invCell);
      outer: for (let ux = gx - 1; ux <= gx + 1; ux++) {
        for (let uy = gy - 1; uy <= gy + 1; uy++) {
          const bucket = grid.get(`${ux},${uy}`);
          if (!bucket) continue;
          for (let bi = 0; bi < bucket.length; bi++) {
            visit(bucket[bi]);
            if (shadowSum >= MAX_SHADOW_SUM) break outer;
          }
        }
      }
      const key = `${gx},${gy}`;
      let bucket = grid.get(key);
      if (!bucket) { bucket = []; grid.set(key, bucket); }
      bucket.push(i);
    } else {
      for (let jj = ii + 1; jj < n; jj++) {
        if (shadowSum >= MAX_SHADOW_SUM) break;
        visit(order[jj]);
      }
    }
    shadows[i] = Math.pow(TUBE_SHADOW_INTENSITY, shadowSum);
    tints[i] = 1 - maxTint;
  }
  return {shadows, tints};
}

export function createScene(canvas, {onSelect,onMeasure,onSecondary,onHBonds,onProtons,onDrawDone,onPullStart,onPullMove,onPullEnd,interactive=true,insets=null}={}) {
  const ctx = canvas.getContext('2d', {alpha: true});
  let elements=[], sketch=[], reference=[], links=[], basis=[], origin=[0,0,0];
  let picked=null, hover=null, measured=[], mode='richardson', colorMode='auto', paper=true, showHydrogens=true, showWater=true, showForces=false, factor=1, panX=0, panY=0, disposed=false, dots=[];
  let physics = { charges: null, hirshfeld: null, forces: null, scale: null };
  let customScalar = { values: null, maxAbs: 0.1, diverging: true };
  let ghostState = null; // unified ghost overlay (Live MD sketch snapshot, Conformer Pose 0, or Sketchpad MMFF94)
  let adsorptionCloud = null; // { voxels, alpha }
  let modeVectors = null; // { vecs, color, scale }
  let residueAtomGroups = null;
  let tugMode=false, tugState=null, tugRaf=0, lastDrawAt=0, viewProj=null;
  const initialCamera = compose(quaternion([0,0,1],0.25), compose(quaternion([0,1,0],0.3), quaternion([1,0,0],-0.9)));
  let home = initialCamera;
  let span=null, edges=null, depthCache=null, padCache=null;
  let canvasW=0, canvasH=0, pendingDrawRaf=0;
  let coil = classicSections.C[0];
  let camera=identity, dipole=null, cell=null, corners=[], outside=[];
  let protein=null, nucleic=null, proteinTree=null, shiftedBuf=[], pureProtein=false, cartoonGuides=null, covered=null, linksDirty=false, topology=[], codes=null;
  let cartoonCache=null, cartoonCacheKey='', tubes=null, fresh=false;
  let chainLayout = {chainOf:new Int32Array(0), chainT:new Float32Array(0), drawU:new Float32Array(0), chainCount:0};
  let mobilityValues=null, mobilityRange=[0,1], atomMobility=null;
  let showHBonds=false, hbondsCache=[], hbondsDirty=true, highlightedHBond=null, bbAtomMap=null;
  let showProtons=false, protonTopo=null, liveProtonTracker=null, protonTrajectory=null, protonFrameIdx=-1, protonState=null, protonDirty=true, lastProtonNotifyKey='';
  let initialWaterH=null, solventRoleBuf=null, solventRoleCache=null, solventRoleDirty=true, lastDimRole=null;
  let given=null, fog=null;
  let offCv=null, grainCv=null, grainPat=null, grainPatTile=null, grainPatW=0, grainPatH=0, lastOffRect=null;
  let drawAnim=null, drawRaf=0;
  const occPool = [];
  let occGrid = [];
  const invalidateMetrics = () => { depthCache = null; padCache = null; };
  const scheduleDraw = () => {
    if (pendingDrawRaf || disposed) return;
    pendingDrawRaf = requestAnimationFrame(() => { pendingDrawRaf = 0; draw(); });
  };

  const isBackboneMode = m => BACKBONE_STYLES.has(m);
  const hasProteinCartoon = () => Boolean(protein) && protein.residues >= 10;
  const hasNucleicCartoon = () => Boolean(nucleic) && nucleic.residues >= 3;
  const hasCartoon = () => hasProteinCartoon() || hasNucleicCartoon();
  const polymerRole = i => (hasProteinCartoon() && protein.role[i]) || (hasNucleicCartoon() && nucleic.role[i]) || 0;
  const drawn = () => mode === 'cartoon' ? (hasProteinCartoon() ? 'cartoon' : 'ball') : mode;
  const isBackboneDrawn = () => hasCartoon() && isBackboneMode(mode);
  const isHiddenWater = i => {
    if (showWater || !protonTopo?.hasWater) return false;
    if (showProtons && protonState?.atomRole?.length === elements.length) return protonState.atomRole[i] === 1;
    return ensureSolventRole()?.[i] === 1;
  };
  const shown = i => (showHydrogens || elements[i] !== 'H') && !isHiddenWater(i) && (!isBackboneDrawn() || polymerRole(i) === 0);
  const radiusAt = i => radius(elements[i], drawn() === 'cartoon' ? 'ball' : (isBackboneDrawn() ? 'illustrative' : drawn()));
  const boundPoints = pts => isBackboneDrawn() && cartoonGuides?.length ? cartoonGuides.map(i => pts[i]) : pts;
  const boundPad = () => drawn() === 'cartoon' && hasProteinCartoon()
    ? Math.max(1.45, coil, cartoonGuides.reduce((n,i) => polymerRole(i) === 0 ? Math.max(n, radiusAt(i)) : n, 0))
    : isBackboneDrawn() && cartoonGuides
      ? Math.max(1.25, cartoonGuides.reduce((n,i) => polymerRole(i) === 0 ? Math.max(n, radiusAt(i)) : n, 0))
      : sketch.reduce((n,_,i) => Math.max(n, radiusAt(i)), 0);

  // Default ('auto') keeps SO3LR's α-helix (#c95715) / 3₁₀-helix (#2879b3) secondary-structure colours on peptides.
  function effectivePolymerColorMode() {
    return colorMode === 'auto' ? 'so3lr' : colorMode;
  }
  function ssePaletteName() {
    if (colorMode === 'auto' || colorMode === 'so3lr') return 'so3lr';
    if (colorMode === 'jmol') return 'jmol';
    if (colorMode === 'pymol') return 'pymol';
    return null;
  }
  function chargeHex(q) {
    const qMax = Math.max(0.2, physics.scale?.qMax ?? 0.5);
    return sampleRamp(chargeTable, 0.5 + 0.5 * (q / qMax));
  }
  function hirshfeldHex(a0) {
    const lo = physics.scale?.a0Min ?? 0.4, hi = Math.max(lo + 0.1, physics.scale?.a0Max ?? 1.2);
    return sampleRamp(hirshfeldTable, (a0 - lo) / (hi - lo));
  }
  function forceHex(fMag) {
    const fMax = Math.max(0.05, physics.scale?.fMax ?? 1.0);
    return sampleRamp(forceTable, fMag / fMax);
  }
  function residueColor(chainIdx, resIdx, resCount, ssCode) {
    const eff = effectivePolymerColorMode();
    if (eff === 'charge' && physics.charges?.length === elements.length) {
      const atoms = residueAtomGroups?.[chainIdx]?.[resIdx];
      if (atoms?.length) {
        let sum = 0;
        for (const idx of atoms) sum += physics.charges[idx] ?? 0;
        return sampleRamp(chargeTable, 0.5 + 0.5 * (sum / Math.max(0.5, physics.scale?.qMax ?? 0.5)));
      }
    }
    if (eff === 'hirshfeld' && physics.hirshfeld?.length === elements.length) {
      const atoms = residueAtomGroups?.[chainIdx]?.[resIdx];
      if (atoms?.length) {
        let sum = 0;
        for (const idx of atoms) sum += physics.hirshfeld[idx] ?? 0;
        return hirshfeldHex(sum / atoms.length);
      }
    }
    if (eff === 'force' && physics.forces?.length === elements.length) {
      const atoms = residueAtomGroups?.[chainIdx]?.[resIdx];
      if (atoms?.length) {
        let maxF = 0;
        for (const idx of atoms) {
          const f = physics.forces[idx];
          if (f) maxF = Math.max(maxF, len3(f[0], f[1], f[2]));
        }
        return forceHex(maxF);
      }
    }
    if (eff === 'rmsf' && mobilityValues && protein) {
      let off = resIdx;
      for (let c = 0; c < chainIdx; c++) off += protein.chains[c].residues.length;
      const val = mobilityValues[off];
      if (Number.isFinite(val)) {
        const [lo, hi] = mobilityRange;
        return mobilityColor((val - lo) / Math.max(1e-6, hi - lo));
      }
    }
    if (eff === 'rainbow') return rainbowColor(resCount > 1 ? resIdx / (resCount - 1) : 0.5);
    if (eff === 'chain') return chainColor(chainIdx);
    if (eff === 'element') return elementHex.C;
    return cartoonColor(ssCode, ssePaletteName() ?? 'so3lr');
  }
  function nucleicColor(chainIdx, ntIdx, ntCount, nt) {
    const eff = effectivePolymerColorMode();
    if (eff === 'charge' && physics.charges?.length === elements.length && nt.atoms.length) {
      let sum = 0;
      for (const idx of nt.atoms) sum += physics.charges[idx] ?? 0;
      const col = sampleRamp(chargeTable, 0.5 + 0.5 * (sum / Math.max(0.5, physics.scale?.qMax ?? 0.5)));
      return { backbone: col, base: col };
    }
    if (eff === 'hirshfeld' && physics.hirshfeld?.length === elements.length && nt.atoms.length) {
      let sum = 0;
      for (const idx of nt.atoms) sum += physics.hirshfeld[idx] ?? 0;
      const col = hirshfeldHex(sum / nt.atoms.length);
      return { backbone: col, base: col };
    }
    if (eff === 'force' && physics.forces?.length === elements.length && nt.atoms.length) {
      let maxF = 0;
      for (const idx of nt.atoms) {
        const f = physics.forces[idx];
        if (f) maxF = Math.max(maxF, len3(f[0], f[1], f[2]));
      }
      const col = forceHex(maxF);
      return { backbone: col, base: col };
    }
    if (eff === 'rainbow') {
      const col = rainbowColor(ntCount > 1 ? ntIdx / (ntCount - 1) : 0.5);
      return { backbone: col, base: col };
    }
    if (eff === 'chain') {
      const col = chainColor((protein?.chains.length ?? 0) + chainIdx);
      return { backbone: col, base: col };
    }
    if (eff === 'element') {
      return { backbone: elementHex.P, base: elementHex.N };
    }
    const bb = nucleicBackboneColors[chainIdx % nucleicBackboneColors.length];
    const base = nucleicBaseColors[nt.baseType]?.color ?? '#9c5a9d';
    return { backbone: bb, base };
  }
  function atomColor(i) {
    const el = elements[i];
    if ((colorMode === 'deltaq' || colorMode === 'fukui') && customScalar.values?.length === elements.length) {
      const v = customScalar.values[i];
      if (!Number.isFinite(v)) return '#b8c0cc';
      const cap = Math.max(0.015, customScalar.maxAbs ?? 0.1);
      if (customScalar.diverging === false) {
        return sampleRamp(forceTable, v / cap);
      }
      return sampleRamp(chargeTable, 0.5 + 0.5 * (v / cap));
    }
    if (colorMode === 'charge' && physics.charges?.length === elements.length && Number.isFinite(physics.charges[i])) {
      return chargeHex(physics.charges[i]);
    }
    if (colorMode === 'hirshfeld' && physics.hirshfeld?.length === elements.length && Number.isFinite(physics.hirshfeld[i])) {
      return hirshfeldHex(physics.hirshfeld[i]);
    }
    if (colorMode === 'force' && physics.forces?.length === elements.length && physics.forces[i]) {
      const f = physics.forces[i];
      return forceHex(len3(f[0], f[1], f[2]));
    }
    if (colorMode === 'rmsf' && atomMobility && Number.isFinite(atomMobility[i])) {
      const [lo, hi] = mobilityRange;
      return mobilityColor((atomMobility[i] - lo) / Math.max(1e-6, hi - lo));
    }
    if (colorMode === 'element' || colorMode === 'auto' || colorMode === 'so3lr') return tint(el);
    if (colorMode === 'rainbow') return rainbowColor(chainLayout.chainT[i] ?? 0);
    if (colorMode === 'chain') {
      return (el === 'C' || (!protein && !nucleic)) ? chainColor(chainLayout.chainOf[i] ?? 0) : tint(el);
    }
    if (colorMode === 'pymol' || colorMode === 'jmol') {
      if (el !== 'C') return tint(el);
      return (ssePalettes[colorMode] ?? ssePalettes.pymol).L;
    }
    return tint(el);
  }
  function buildForceArrows(project) {
    if (!showForces || !physics.forces?.length || physics.forces.length !== sketch.length) return [];
    const fRef = Math.max(0.05, physics.scale?.fMax ?? 1.0);
    const arrows = [];
    const candidates = [];
    for (let i = 0; i < sketch.length; i++) {
      if (shown(i)) candidates.push({ i, r: radiusAt(i) });
    }
    if (isBackboneDrawn() && hasProteinCartoon()) {
      for (const chain of protein.chains) {
        for (const r of chain.residues) candidates.push({ i: r.ca, r: 0.55 });
      }
    }
    if (isBackboneDrawn() && hasNucleicCartoon()) {
      for (const chain of nucleic.chains) {
        for (const nt of chain.residues) candidates.push({ i: nt.anchor, r: 0.55 });
      }
    }
    for (const { i, r: rad } of candidates) {
      const fWorld = physics.forces[i];
      if (!fWorld) continue;
      const fMag = len3(fWorld[0], fWorld[1], fWorld[2]);
      if (!(fMag > 1e-4) || fMag < 0.015 * fRef) continue;
      const fLocal = basis.map(axis => inner(fWorld, axis));
      const uDir = [fLocal[0] / fMag, fLocal[1] / fMag, fLocal[2] / fMag];
      const frac = clamp01(fMag / fRef);
      const lenA = Math.min(1.85, Math.max(0.24, 1.55 * (fMag / fRef)));
      const p0 = plus(sketch[i], scale(uDir, rad * 0.78));
      const p1 = plus(p0, scale(uDir, lenA));
      const s0 = project(p0), s1 = project(p1);
      if (!s0 || !s1) continue;
      const zMid = 0.5 * (s0[2] + s1[2]);
      arrows.push({
        kind: 'arrow',
        x0: s0[0], y0: s0[1], x1: s1[0], y1: s1[1],
        pe: 0.5 * (s0[3] + s1[3]),
        frac,
        pointingFront: s1[2] >= s0[2],
        depth: zMid,
        z: zMid,
        u: chainLayout.drawU[i] ?? 0,
      });
    }
    return arrows;
  }
  function nucleicURange(chainIdx) {
    if (!nucleic?.chains.length) return [0, 1];
    const chain = nucleic.chains[chainIdx];
    const first = chain.residues[0].anchor;
    const last = chain.residues.at(-1).o3 ?? chain.residues.at(-1).c3;
    const u0 = chainLayout.drawU[first] ?? (chainIdx / nucleic.chains.length);
    const u1 = chainLayout.drawU[last] ?? ((chainIdx + 1) / nucleic.chains.length);
    return u1 > u0 ? [u0, u1] : [u0, Math.min(1, u0 + 0.01)];
  }
  function chainURange(chainIdx) {
    if (!protein?.chains.length) return [0, 1];
    const chain = protein.chains[chainIdx];
    const first = chain.head ?? chain.residues[0].n;
    const last = chain.tail ?? chain.residues.at(-1).o;
    const u0 = chainLayout.drawU[first] ?? (chainIdx / protein.chains.length);
    const u1 = chainLayout.drawU[last] ?? ((chainIdx + 1) / protein.chains.length);
    return [Math.min(u0, u1), Math.max(u0, u1)];
  }

  const convert = p => basis.map(axis => inner(minus(p, origin), axis));
  const unconvert = q => [
    origin[0] + q[0] * basis[0][0] + q[1] * basis[1][0] + q[2] * basis[2][0],
    origin[1] + q[0] * basis[0][1] + q[1] * basis[1][1] + q[2] * basis[2][1],
    origin[2] + q[0] * basis[0][2] + q[1] * basis[1][2] + q[2] * basis[2][2],
  ];
  function unprojectPoint(sx, sy, planeZ) {
    if (!viewProj || !basis.length) return null;
    const { ox, oy, size, focal } = viewProj;
    const pe = focal / Math.max(focal * 0.18, focal - planeZ);
    const f = size * pe;
    if (!(f > 1e-9)) return null;
    const xc = (sx - ox) / f;
    const yc = (oy - sy) / f;
    const p = turn([camera[0], -camera[1], -camera[2], -camera[3]], [xc, yc, planeZ]);
    return unconvert(p);
  }
  function stopTugAnim() {
    if (tugRaf) { cancelAnimationFrame(tugRaf); tugRaf = 0; }
  }
  function startTugAnim() {
    if (tugRaf || disposed) return;
    if (typeof matchMedia === 'function' && matchMedia('(prefers-reduced-motion: reduce)').matches) return;
    if (sketch.length > 150) return;
    const tick = () => {
      if (!tugState || disposed || sketch.length > 150) { tugRaf = 0; return; }
      if (performance.now() - lastDrawAt >= 80) scheduleDraw();
      tugRaf = requestAnimationFrame(tick);
    };
    tugRaf = requestAnimationFrame(tick);
  }
  function cancelTug(notify = true) {
    stopTugAnim();
    if (!tugState) return;
    const pid = tugState.pointerId;
    tugState = null;
    if (pid != null && canvas.hasPointerCapture?.(pid)) {
      try { canvas.releasePointerCapture(pid); } catch {}
    }
    if (interactive) canvas.style.cursor = tugMode ? 'crosshair' : 'grab';
    if (notify) onPullEnd?.();
    scheduleDraw();
  }
  function micVec(a, b) {
    const d = minus(b, a);
    if (!cell) return d;
    try {
      const lat = lattice(cell);
      return lat.cart(lat.fractions(d).map(u => u - Math.round(u)));
    } catch { return d; }
  }
  function computeMeasurement() {
    if (measured.length < 2 || !sketch.length) return null;
    if (measured.some(i => i < 0 || i >= sketch.length)) return null;
    if (measured.length === 2) {
      const [i, j] = measured;
      const d = len3(...micVec(sketch[i], sketch[j]));
      return { atoms: [...measured], kind: 'distance', value: d, unit: 'Å', text: d.toFixed(2) + ' Å' };
    }
    if (measured.length === 3) {
      const [i, j, k] = measured;
      const u = unit(micVec(sketch[j], sketch[i])), v = unit(micVec(sketch[j], sketch[k]));
      const deg = (Math.acos(Math.max(-1, Math.min(1, inner(u, v)))) * 180) / Math.PI;
      return { atoms: [...measured], kind: 'angle', value: deg, unit: '°', text: deg.toFixed(1) + '°' };
    }
    const [i, j, k, l] = measured;
    const b0 = micVec(sketch[j], sketch[i]), b1 = unit(micVec(sketch[j], sketch[k])), b2 = micVec(sketch[k], sketch[l]);
    const v = minus(b0, scale(b1, inner(b0, b1))), w = minus(b2, scale(b1, inner(b2, b1)));
    const deg = (Math.atan2(inner(cross(b1, v), w), inner(v, w)) * 180) / Math.PI;
    return { atoms: [...measured], kind: 'dihedral', value: deg, unit: '°', text: deg.toFixed(1) + '°' };
  }
  function current(coords, keepLinks = false, prebuilt = null) {
    if (cell) {
      if ((protein || nucleic) && proteinTree?.total) {
        const { cx, cy, cz } = unwrapProteinInPlace(proteinTree, coords, cell);
        const tx = origin[0] - cx, ty = origin[1] - cy, tz = origin[2] - cz;
        const n = coords.length;
        if (shiftedBuf.length !== n) {
          shiftedBuf = Array.from({ length: n }, () => [0, 0, 0]);
        }
        for (let i = 0; i < n; i++) {
          const p = coords[i], dst = shiftedBuf[i];
          dst[0] = p[0] + tx; dst[1] = p[1] + ty; dst[2] = p[2] + tz;
        }
        const view = cellGeometry(cell, shiftedBuf, elements, bondRadius, elements.length <= (isBackboneDrawn() ? LARGE_SOLVATED_LIMIT : LARGE_ATOM_LIMIT), isCovalentBond);
        sketch = view.points.map(convert);
        corners = view.corners.map(convert);
        links = view.links;
        const { components, inProtein, uX, uY, uZ } = proteinTree;
        let off = 0;
        for (let ci = 0; ci < components.length; ci++) {
          const idx = components[ci].idx;
          for (let k = 0; k < idx.length; k++) {
            sketch[idx[k]] = convert([uX[off + k] + tx, uY[off + k] + ty, uZ[off + k] + tz]);
          }
          off += idx.length;
        }
        if (view.outside.length) {
          outside = [];
          let seenLink = null;
          for (let k = 0; k < view.outside.length; k++) {
            const entry = view.outside[k];
            const a = entry[2], b = entry[3];
            if (a != null && b != null && inProtein[a] && inProtein[b]) {
              if (!seenLink) {
                seenLink = new Set();
                for (let l = 0; l < links.length; l++) {
                  const u = links[l][0], v = links[l][1];
                  seenLink.add((u < v ? u : v) * n + (u < v ? v : u));
                }
              }
              const lo = a < b ? a : b, hi = a < b ? b : a;
              const key = lo * n + hi;
              if (!seenLink.has(key)) {
                seenLink.add(key);
                const pa = sketch[lo], pb = sketch[hi];
                const dx = pa[0] - pb[0], dy = pa[1] - pb[1], dz = pa[2] - pb[2];
                if (dx * dx + dy * dy + dz * dz < 16) links.push([lo, hi]);
              }
            } else {
              outside.push([convert(entry[0]), convert(entry[1]), a, b]);
            }
          }
        } else {
          outside = [];
        }
      } else {
        const view = prebuilt ?? cellGeometry(cell, coords, elements, bondRadius, elements.length <= LARGE_ATOM_LIMIT, isCovalentBond);
        sketch = view.points.map(convert); corners = view.corners.map(convert); links = view.links;
        outside = view.outside.map(([a,b,i,j]) => [convert(a), convert(b), i, j]);
      }
      linksDirty = false;
      invalidateMetrics();
    } else {
      if (!tugState) {
        origin = [0,1,2].map(i => coords.reduce((sum,p) => sum + p[i], 0) / coords.length);
      }
      sketch = coords.map(convert); corners = []; outside = [];
      if (isBackboneDrawn() && pureProtein) {
        links = []; linksDirty = true;
      } else if (prebuilt) {
        links = prebuilt;
        linksDirty = false;
      } else if (!keepLinks) {
        links = elements.length <= LARGE_ATOM_LIMIT ? neighbors(elements, sketch) : [];
        linksDirty = false;
      }
      if (reference.length && !tugState) {
        const bp = boundPoints(sketch);
        if (depthCache) {
          let maxR2 = 0;
          for (const p of bp) { const r2 = p[0] * p[0] + p[1] * p[1] + p[2] * p[2]; if (r2 > maxR2) maxR2 = r2; }
          if (Math.sqrt(maxR2) + boundPadCached() > depthCache.extent * 1.02) invalidateMetrics();
        }
        const {focal} = depth();
        span = extend(span ?? extend(null, boundPoints(reference), focal), bp, focal);
      }
    }
    fresh = true; cartoonCache = null; tubes = null; hbondsDirty = true; protonDirty = true; solventRoleDirty = true;
  }

  function ensureSolventRole() {
    if (!solventRoleDirty) return solventRoleCache;
    solventRoleDirty = false;
    if (!protonTopo?.hasWater || !sketch.length) {
      solventRoleCache = null;
      return null;
    }
    const n = elements.length;
    const role = solventRoleBuf && solventRoleBuf.length === n ? solventRoleBuf : (solventRoleBuf = new Uint8Array(n));
    role.fill(0);
    const isWO = protonTopo.isWaterO;
    const isWH = protonTopo.isWaterH;
    const protRole = protein?.role;
    const nucRole = nucleic?.role;
    const inProt = proteinTree?.inProtein;
    const isSolute = i => (protRole?.[i] > 0) || (nucRole?.[i] > 0) || Boolean(inProt?.[i]);
    for (let i = 0; i < n; i++) {
      if ((isWO[i] || isWH?.[i]) && !isSolute(i)) role[i] = 1;
    }
    for (let k = 0; k < links.length; k++) {
      const a = links[k][0], b = links[k][1];
      if (role[a] === 1 && elements[b] === 'H' && !isSolute(b)) role[b] = 1;
      else if (role[b] === 1 && elements[a] === 'H' && !isSolute(a)) role[a] = 1;
    }
    for (let k = 0; k < outside.length; k++) {
      const a = outside[k][2], b = outside[k][3];
      if (a == null || b == null) continue;
      if (role[a] === 1 && elements[b] === 'H' && !isSolute(b)) role[b] = 1;
      else if (role[b] === 1 && elements[a] === 'H' && !isSolute(a)) role[a] = 1;
    }
    if (initialWaterH) {
      for (let k = 0; k < initialWaterH.length; k++) {
        const h = initialWaterH[k];
        if (!role[h] && !isSolute(h)) role[h] = 1;
      }
    }
    solventRoleCache = role;
    return role;
  }

  // Geometric H-bond detector on current frame coordinates (MIC-aware under PBC):
  // D, A in {N, O, F, S}, r_DH <= 1.25 Å, r_DA <= 3.5 Å, angle(H-D...A) <= 30 deg.
  const HBOND_ELS = new Set(['N', 'O', 'F', 'S']);
  const HB_R_DA2 = 3.5 * 3.5, HB_R_MIN2 = 1.85 * 1.85, HB_R_DH2 = 1.25 * 1.25, HB_R_HA2 = 1.15 * 1.15;
  const HB_COS30 = Math.cos(Math.PI / 6);

  function ensureHBonds() {
    if (!hbondsDirty) return hbondsCache;
    hbondsDirty = false;
    hbondsCache = [];
    if (!showHBonds || !sketch.length) return hbondsCache;
    const n = elements.length;
    const da = [], hs = [];
    for (let i = 0; i < n; i++) {
      if (HBOND_ELS.has(elements[i])) da.push(i);
      else if (elements[i] === 'H') hs.push(i);
    }
    if (da.length < 2 || !hs.length) { onHBonds?.(0); return hbondsCache; }
    let lat = null;
    if (cell) { try { lat = lattice(cell); } catch {} }

    // Precompute fractional coordinates once under PBC so inner loops do zero matrix solves or array allocations.
    let daFx, daFy, daFz, hFx, hFy, hFz, ax, ay, az, bx, by, bz, cx, cy, cz;
    let pbcGrid = null;
    if (lat) {
      [[ax, ay, az], [bx, by, bz], [cx, cy, cz]] = cell;
      daFx = new Float64Array(da.length); daFy = new Float64Array(da.length); daFz = new Float64Array(da.length);
      for (let i = 0; i < da.length; i++) {
        const f = lat.fractions(sketch[da[i]]);
        let u = f[0]; u -= Math.floor(u); if (u >= 1) u = 0;
        let v = f[1]; v -= Math.floor(v); if (v >= 1) v = 0;
        let w = f[2]; w -= Math.floor(w); if (w >= 1) w = 0;
        daFx[i] = u; daFy[i] = v; daFz[i] = w;
      }
      hFx = new Float64Array(hs.length); hFy = new Float64Array(hs.length); hFz = new Float64Array(hs.length);
      for (let i = 0; i < hs.length; i++) {
        const f = lat.fractions(sketch[hs[i]]);
        let u = f[0]; u -= Math.floor(u); if (u >= 1) u = 0;
        let v = f[1]; v -= Math.floor(v); if (v >= 1) v = 0;
        let w = f[2]; w -= Math.floor(w); if (w >= 1) w = 0;
        hFx[i] = u; hFy[i] = v; hFz[i] = w;
      }
      const rec = lat.reciprocal;
      const nx = Math.min(32, Math.floor(1 / Math.max(1e-9, 3.55 * Math.hypot(rec[0][0], rec[0][1], rec[0][2]))));
      const ny = Math.min(32, Math.floor(1 / Math.max(1e-9, 3.55 * Math.hypot(rec[1][0], rec[1][1], rec[1][2]))));
      const nz = Math.min(32, Math.floor(1 / Math.max(1e-9, 3.55 * Math.hypot(rec[2][0], rec[2][1], rec[2][2]))));
      if (nx >= 3 && ny >= 3 && nz >= 3 && da.length >= 64) {
        const head = new Int32Array(nx * ny * nz).fill(-1);
        const next = new Int32Array(da.length);
        for (let i = 0; i < da.length; i++) {
          const cid = (((daFx[i] * nx) | 0) * ny + ((daFy[i] * ny) | 0)) * nz + ((daFz[i] * nz) | 0);
          next[i] = head[cid];
          head[cid] = i;
        }
        pbcGrid = { nx, ny, nz, head, next };
      }
    }

    // Map bonded H atoms to each donor in da
    const donorHs = Array.from({length: da.length}, () => []);
    if (pbcGrid) {
      const { nx, ny, nz, head, next } = pbcGrid;
      for (let hi = 0; hi < hs.length; hi++) {
        const fx = hFx[hi], fy = hFy[hi], fz = hFz[hi];
        const bx0 = (fx * nx) | 0, by0 = (fy * ny) | 0, bz0 = (fz * nz) | 0;
        for (let du = -1; du <= 1; du++) {
          let uC = bx0 + du; if (uC < 0) uC += nx; else if (uC >= nx) uC -= nx;
          const uOff = uC * ny;
          for (let dv = -1; dv <= 1; dv++) {
            let vC = by0 + dv; if (vC < 0) vC += ny; else if (vC >= ny) vC -= ny;
            const uvOff = (uOff + vC) * nz;
            for (let dw = -1; dw <= 1; dw++) {
              let wC = bz0 + dw; if (wC < 0) wC += nz; else if (wC >= nz) wC -= nz;
              for (let a = head[uvOff + wC]; a !== -1; a = next[a]) {
                let u = fx - daFx[a]; if (u > 0.5) u -= 1; else if (u < -0.5) u += 1;
                let v = fy - daFy[a]; if (v > 0.5) v -= 1; else if (v < -0.5) v += 1;
                let w = fz - daFz[a]; if (w > 0.5) w -= 1; else if (w < -0.5) w += 1;
                const dx = u * ax + v * bx + w * cx, dy = u * ay + v * by + w * cy, dz = u * az + v * bz + w * cz;
                const d2 = dx * dx + dy * dy + dz * dz;
                if (d2 <= HB_R_DH2 && d2 > 0.25) donorHs[a].push([hs[hi], [dx, dy, dz], 1 / Math.sqrt(d2)]);
              }
            }
          }
        }
      }
    } else if (lat) {
      for (let a = 0; a < da.length; a++) {
        const fx0 = daFx[a], fy0 = daFy[a], fz0 = daFz[a];
        for (let hi = 0; hi < hs.length; hi++) {
          let u = hFx[hi] - fx0, v = hFy[hi] - fy0, w = hFz[hi] - fz0;
          u -= Math.round(u); v -= Math.round(v); w -= Math.round(w);
          const dx = u * ax + v * bx + w * cx, dy = u * ay + v * by + w * cy, dz = u * az + v * bz + w * cz;
          const d2 = dx * dx + dy * dy + dz * dz;
          if (d2 <= HB_R_DH2 && d2 > 0.25) donorHs[a].push([hs[hi], [dx, dy, dz], 1 / Math.sqrt(d2)]);
        }
      }
    } else if (da.length * hs.length <= 24000) {
      for (let a = 0; a < da.length; a++) {
        const p = sketch[da[a]];
        for (let hi = 0; hi < hs.length; hi++) {
          const h = hs[hi], q = sketch[h];
          const dx = q[0] - p[0], dy = q[1] - p[1], dz = q[2] - p[2];
          const d2 = dx * dx + dy * dy + dz * dz;
          if (d2 <= HB_R_DH2 && d2 > 0.25) donorHs[a].push([h, [dx, dy, dz], 1 / Math.sqrt(d2)]);
        }
      }
    } else {
      const invS = 1 / 1.35, hGrid = new Map();
      for (const h of hs) {
        const q = sketch[h], k = `${Math.floor(q[0] * invS)},${Math.floor(q[1] * invS)},${Math.floor(q[2] * invS)}`;
        let b = hGrid.get(k); if (!b) { b = []; hGrid.set(k, b); } b.push(h);
      }
      for (let a = 0; a < da.length; a++) {
        const p = sketch[da[a]], gx = Math.floor(p[0] * invS), gy = Math.floor(p[1] * invS), gz = Math.floor(p[2] * invS);
        for (let ux = gx - 1; ux <= gx + 1; ux++) for (let uy = gy - 1; uy <= gy + 1; uy++) for (let uz = gz - 1; uz <= gz + 1; uz++) {
          const b = hGrid.get(`${ux},${uy},${uz}`); if (!b) continue;
          for (const h of b) {
            const q = sketch[h], dx = q[0] - p[0], dy = q[1] - p[1], dz = q[2] - p[2];
            const d2 = dx * dx + dy * dy + dz * dz;
            if (d2 <= HB_R_DH2 && d2 > 0.25) donorHs[a].push([h, [dx, dy, dz], 1 / Math.sqrt(d2)]);
          }
        }
      }
    }

    const classify = (dAtom, aAtom) => {
      if (!bbAtomMap) return 'other';
      const dB = bbAtomMap.get(dAtom), aB = bbAtomMap.get(aAtom);
      if (dB && aB && dB.kind === 'N' && aB.kind === 'O' && dB.chainIdx === aB.chainIdx) {
        const delta = dB.resIdx - aB.resIdx;
        if (delta === 4) return 'i4';
        if (delta === 3) return 'i3';
      }
      return 'other';
    };

    const checkPair = (ai, bi, dx, dy, dz, d2) => {
      if (d2 > HB_R_DA2 || d2 <= HB_R_MIN2) return;
      const dist = Math.sqrt(d2), invD = 1 / dist;
      const testDir = (di, accIdx, vx, vy, vz) => {
        const list = donorHs[di];
        for (let k = 0; k < list.length; k++) {
          const [hAtom, vh, invH] = list[k];
          const cosA = (vh[0] * vx + vh[1] * vy + vh[2] * vz) * invD * invH;
          if (cosA < HB_COS30) continue;
          const hax = vx - vh[0], hay = vy - vh[1], haz = vz - vh[2];
          if (hax * hax + hay * hay + haz * haz <= HB_R_HA2) continue;
          const dAtom = da[di], aAtom = da[accIdx];
          hbondsCache.push({d: dAtom, h: hAtom, a: aAtom, dist, kind: classify(dAtom, aAtom)});
          break;
        }
      };
      testDir(ai, bi, dx, dy, dz);
      testDir(bi, ai, -dx, -dy, -dz);
    };

    if (pbcGrid) {
      const { nx, ny, nz, head, next } = pbcGrid;
      for (let i = 0; i < da.length; i++) {
        const fx0 = daFx[i], fy0 = daFy[i], fz0 = daFz[i];
        const bx0 = (fx0 * nx) | 0, by0 = (fy0 * ny) | 0, bz0 = (fz0 * nz) | 0;
        for (let du = -1; du <= 1; du++) {
          let uC = bx0 + du; if (uC < 0) uC += nx; else if (uC >= nx) uC -= nx;
          const uOff = uC * ny;
          for (let dv = -1; dv <= 1; dv++) {
            let vC = by0 + dv; if (vC < 0) vC += ny; else if (vC >= ny) vC -= ny;
            const uvOff = (uOff + vC) * nz;
            for (let dw = -1; dw <= 1; dw++) {
              let wC = bz0 + dw; if (wC < 0) wC += nz; else if (wC >= nz) wC -= nz;
              for (let j = head[uvOff + wC]; j !== -1; j = next[j]) {
                if (j <= i) continue;
                let u = daFx[j] - fx0; if (u > 0.5) u -= 1; else if (u < -0.5) u += 1;
                let v = daFy[j] - fy0; if (v > 0.5) v -= 1; else if (v < -0.5) v += 1;
                let w = daFz[j] - fz0; if (w > 0.5) w -= 1; else if (w < -0.5) w += 1;
                const dx = u * ax + v * bx + w * cx, dy = u * ay + v * by + w * cy, dz = u * az + v * bz + w * cz;
                checkPair(i, j, dx, dy, dz, dx * dx + dy * dy + dz * dz);
              }
            }
          }
        }
      }
    } else if (lat) {
      for (let i = 0; i < da.length - 1; i++) {
        const fx0 = daFx[i], fy0 = daFy[i], fz0 = daFz[i];
        for (let j = i + 1; j < da.length; j++) {
          let u = daFx[j] - fx0, v = daFy[j] - fy0, w = daFz[j] - fz0;
          u -= Math.round(u); v -= Math.round(v); w -= Math.round(w);
          const dx = u * ax + v * bx + w * cx, dy = u * ay + v * by + w * cy, dz = u * az + v * bz + w * cz;
          checkPair(i, j, dx, dy, dz, dx * dx + dy * dy + dz * dz);
        }
      }
    } else if (da.length <= 260) {
      for (let i = 0; i < da.length - 1; i++) {
        const p = sketch[da[i]];
        for (let j = i + 1; j < da.length; j++) {
          const q = sketch[da[j]], dx = q[0] - p[0], dy = q[1] - p[1], dz = q[2] - p[2];
          checkPair(i, j, dx, dy, dz, dx * dx + dy * dy + dz * dz);
        }
      }
    } else {
      const invC = 1 / 3.55, grid = new Map();
      for (let i = 0; i < da.length; i++) {
        const p = sketch[da[i]], k = `${Math.floor(p[0] * invC)},${Math.floor(p[1] * invC)},${Math.floor(p[2] * invC)}`;
        let b = grid.get(k); if (!b) { b = []; grid.set(k, b); } b.push(i);
      }
      for (let i = 0; i < da.length; i++) {
        const p = sketch[da[i]], gx = Math.floor(p[0] * invC), gy = Math.floor(p[1] * invC), gz = Math.floor(p[2] * invC);
        for (let ux = gx - 1; ux <= gx + 1; ux++) for (let uy = gy - 1; uy <= gy + 1; uy++) for (let uz = gz - 1; uz <= gz + 1; uz++) {
          const b = grid.get(`${ux},${uy},${uz}`); if (!b) continue;
          for (const j of b) {
            if (j <= i) continue;
            const q = sketch[da[j]], dx = q[0] - p[0], dy = q[1] - p[1], dz = q[2] - p[2];
            checkPair(i, j, dx, dy, dz, dx * dx + dy * dy + dz * dz);
          }
        }
      }
    }
    onHBonds?.(hbondsCache.length);
    return hbondsCache;
  }

  // Clip a 3D segment p1 -> p2 against periodic unit-cell faces [0,1]^3 in fractional space.
  // Calls emitFn(pA, pB, startsAtP1, endsAtP2, fracLen) once when unwrapped, or up to twice when wrapped.
  function clipPeriodicSegment(lat, p1, p2, minFrac, emitFn) {
    if (!lat) { emitFn(p1, p2, true, true, 1); return; }
    const raw = minus(p2, p1);
    const dfRaw = lat.fractions(raw);
    const sx = Math.round(dfRaw[0]), sy = Math.round(dfRaw[1]), sz = Math.round(dfRaw[2]);
    if (sx === 0 && sy === 0 && sz === 0) {
      emitFn(p1, p2, true, true, 1);
      return;
    }
    const df = [dfRaw[0] - sx, dfRaw[1] - sy, dfRaw[2] - sz];
    const v = lat.cart(df);
    const clipRay = (start, deltaFrac) => {
      const f0 = lat.fractions(plus(start, origin));
      let tEnd = 1;
      for (let k = 0; k < 3; k++) {
        const fk = clamp01(f0[k]), d = deltaFrac[k];
        if (fk + d < 0 && d < -1e-9) tEnd = Math.min(tEnd, -fk / d);
        if (fk + d > 1 && d > 1e-9) tEnd = Math.min(tEnd, (1 - fk) / d);
      }
      return Number.isFinite(tEnd) ? Math.max(0, tEnd) : 0;
    };
    const t1 = clipRay(p1, df);
    if (t1 > minFrac) {
      emitFn(p1, [p1[0] + t1 * v[0], p1[1] + t1 * v[1], p1[2] + t1 * v[2]], true, false, t1);
    }
    const t2 = clipRay(p2, [-df[0], -df[1], -df[2]]);
    if (t2 > minFrac) {
      emitFn([p2[0] - t2 * v[0], p2[1] - t2 * v[1], p2[2] - t2 * v[2]], p2, false, true, t2);
    }
  }

  // Project H-bonds (plus optional highlighted donor-acceptor pair) into depth-sortable 2D segments,
  // clipping periodic boundary-crossing H-bonds neatly at the unit cell faces.
  function buildHBondSegments(project, dark, dimRole = null) {
    if (!showHBonds && !highlightedHBond) return [];
    const list = ensureHBonds();
    let lat = null;
    if (cell) { try { lat = lattice(cell); } catch {} }
    const colorOf = (kind, hl) => {
      if (hl) return dark ? '#fbbf24' : '#d97706';
      if (kind === 'i4') return dark ? '#f5924c' : '#c95715';
      if (kind === 'i3') return dark ? '#60b4f5' : '#2879b3';
      return dark ? '#4fd1c5' : '#0f8a8c';
    };
    const out = [];
    const pushSeg = (pA, pB, color, width, dash, anchorsA, anchorsB, highlighted, distText, dim) => {
      const a = project(pA), b = project(pB);
      if (!a || !b) return;
      const zMid = (a[2] + b[2]) * 0.5;
      out.push({
        kind: 'hbond', a, b, z: zMid, depth: zMid, color, width, dash,
        anchorsA, anchorsB, highlighted, distText, dim, u: 0.5,
      });
    };
    const emitPair = (fromIdx, toIdx, kind, highlighted, distText, softBroken = false, dim = false) => {
      const p1 = sketch[fromIdx], p2 = sketch[toIdx];
      if (!p1 || !p2) return;
      const col = colorOf(kind, highlighted);
      const w = highlighted ? 2.6 : 1.75;
      const dash = softBroken ? [2.5, 4] : highlighted ? [5.5, 3.5] : [4.2, 3.6];
      const anc1 = !shown(fromIdx), anc2 = !shown(toIdx);
      clipPeriodicSegment(lat, p1, p2, 0.05, (pA, pB, startsAt1, endsAt2, fracLen) => {
        pushSeg(pA, pB, col, w, dash, startsAt1 && anc1, endsAt2 && anc2, highlighted, fracLen > 0.45 ? distText : null, dim);
      });
    };

    const hl = highlightedHBond;
    let hlMatched = false;
    for (const hb of list) {
      const isHl = Boolean(hl && ((hb.d === hl[0] && hb.a === hl[1]) || (hb.d === hl[1] && hb.a === hl[0])));
      if (isHl) hlMatched = true;
      if (!isHl && (isHiddenWater(hb.d) || isHiddenWater(hb.a))) continue;
      const useH = shown(hb.h) && shown(hb.a);
      const dim = Boolean(!isHl && dimRole && dimRole[hb.d] === 1 && dimRole[hb.a] === 1);
      emitPair(useH ? hb.h : hb.d, hb.a, hb.kind, isHl, isHl ? hb.dist.toFixed(2) + ' Å' : null, false, dim);
    }
    if (hl && !hlMatched && hl[0] >= 0 && hl[0] < sketch.length && hl[1] >= 0 && hl[1] < sketch.length) {
      const d = len3(...micVec(sketch[hl[0]], sketch[hl[1]]));
      emitPair(hl[0], hl[1], 'other', true, d.toFixed(2) + ' Å', d > 3.5, false);
    }
    return out;
  }

  function drawHBondSegment(targetCtx, hb, dark) {
    const {a, b, color, width, dash, anchorsA, anchorsB, highlighted, distText, dim} = hb;
    targetCtx.save();
    if (dim) targetCtx.globalAlpha = 0.28;
    targetCtx.lineCap = 'round';
    targetCtx.setLineDash(dash);
    // Crisp subtle halo so dashed H-bonds read clearly over colored ribbons and dark canvases
    targetCtx.strokeStyle = dark ? 'rgba(0,0,0,0.68)' : 'rgba(255,255,255,0.82)';
    targetCtx.lineWidth = width + 2.0;
    targetCtx.beginPath(); targetCtx.moveTo(a[0], a[1]); targetCtx.lineTo(b[0], b[1]); targetCtx.stroke();
    targetCtx.strokeStyle = color;
    targetCtx.lineWidth = width;
    targetCtx.beginPath(); targetCtx.moveTo(a[0], a[1]); targetCtx.lineTo(b[0], b[1]); targetCtx.stroke();
    targetCtx.setLineDash([]);
    if (anchorsA || anchorsB || highlighted) {
      const rDot = highlighted ? 3.2 : 2.1;
      targetCtx.fillStyle = color;
      targetCtx.strokeStyle = dark ? '#11151c' : '#ffffff';
      targetCtx.lineWidth = 1.0;
      if (anchorsA || highlighted) {
        targetCtx.beginPath(); targetCtx.arc(a[0], a[1], rDot, 0, Math.PI * 2); targetCtx.fill(); targetCtx.stroke();
      }
      if (anchorsB || highlighted) {
        targetCtx.beginPath(); targetCtx.arc(b[0], b[1], rDot, 0, Math.PI * 2); targetCtx.fill(); targetCtx.stroke();
      }
    }
    if (highlighted && distText) {
      const mx = (a[0] + b[0]) * 0.5, my = (a[1] + b[1]) * 0.5;
      targetCtx.font = '600 11px "SFMono-Regular",Consolas,monospace';
      const tw = targetCtx.measureText(distText).width;
      const bw = tw + 10, bh = 18;
      targetCtx.fillStyle = dark ? 'rgba(20,24,32,0.92)' : 'rgba(255,255,255,0.95)';
      targetCtx.strokeStyle = color;
      targetCtx.lineWidth = 1.2;
      targetCtx.beginPath();
      if (targetCtx.roundRect) targetCtx.roundRect(mx - bw / 2, my - bh / 2, bw, bh, 4);
      else targetCtx.rect(mx - bw / 2, my - bh / 2, bw, bh);
      targetCtx.fill(); targetCtx.stroke();
      targetCtx.fillStyle = dark ? '#fef3c7' : '#7c2d12';
      targetCtx.textAlign = 'center'; targetCtx.textBaseline = 'middle';
      targetCtx.fillText(distText, mx, my + 0.5);
    }
    targetCtx.restore();
  }

  function notifyProtons() {
    const nH3O = showProtons && protonState ? protonState.nH3O : 0;
    const nZundel = showProtons && protonState ? protonState.nZundel : 0;
    const nOH = showProtons && protonState ? protonState.nOH : 0;
    const key = `${showProtons ? 1 : 0}|${nH3O}|${nZundel}|${nOH}`;
    if (key === lastProtonNotifyKey) return;
    lastProtonNotifyKey = key;
    onProtons?.({ nH3O, nZundel, nOH, active: showProtons });
  }

  function activeTracksAtFrame(traj, frameIdx) {
    if (!traj || frameIdx < 0) return [];
    const meta = traj.tracks;
    const allHops = traj.track_hops;
    if (Array.isArray(meta) && Array.isArray(allHops)) {
      const out = [];
      for (let i = 0; i < meta.length; i++) {
        const m = meta[i];
        if (!m || frameIdx < m.start || frameIdx > m.end) continue;
        const hops = allHops[m.id] ?? allHops[i];
        if (!hops?.length) continue;
        let oxygen = -1;
        for (let k = 0; k < hops.length; k++) {
          const h = hops[k];
          const hf = Array.isArray(h) ? h[0] : h.frame;
          if (hf > frameIdx) break;
          oxygen = Array.isArray(h) ? h[1] : h.oxygen;
        }
        if (oxygen >= 0) out.push({ trackId: m.id, colorIdx: m.colorIdx, kind: m.kind, oxygen });
      }
      return out;
    }
    return Array.isArray(traj.frame_tracks?.[frameIdx]) ? traj.frame_tracks[frameIdx] : [];
  }

  function ensureProtons(advanceLive = false) {
    if (!showProtons || !protonTopo?.hasWater || !sketch.length) {
      if (protonDirty) { protonState = null; protonDirty = false; }
      notifyProtons();
      return null;
    }
    if (!protonDirty && protonState && !advanceLive) return protonState;
    protonDirty = false;

    if (protonTrajectory) {
      const det = detectProtonDefects(elements, sketch, cell, protonTopo);
      const ft = activeTracksAtFrame(protonTrajectory, protonFrameIdx);
      const nD = det.defects.length;
      const matched = new Array(nD).fill(null);
      const used = new Set();
      // Pass 1: exact donor-oxygen match of same kind.
      for (let i = 0; i < nD; i++) {
        const d = det.defects[i];
        for (let j = 0; j < ft.length; j++) {
          const t = ft[j];
          if (used.has(t.trackId) || t.kind !== d.kind) continue;
          if (t.oxygen === d.oxygen) { matched[i] = t; used.add(t.trackId); break; }
        }
      }
      // Pass 2: greedy nearest-image distance (< 4.5 Å), prioritizing Zundel handoffs.
      if (ft.length) {
        const pairs = [];
        for (let i = 0; i < nD; i++) {
          if (matched[i]) continue;
          const d = det.defects[i];
          for (let j = 0; j < ft.length; j++) {
            const t = ft[j];
            if (used.has(t.trackId) || t.kind !== d.kind) continue;
            const pT = sketch[t.oxygen];
            if (!pT) continue;
            const dist = len3(...micVec(sketch[d.oxygen], pT));
            if (dist >= 4.5) continue;
            const isHandoff = t.partner === d.oxygen || (d.partner >= 0 && d.partner === t.oxygen);
            pairs.push({ i, t, score: isHandoff ? dist * 0.5 : dist });
          }
        }
        pairs.sort((a, b) => a.score - b.score);
        for (let k = 0; k < pairs.length; k++) {
          const { i, t } = pairs[k];
          if (matched[i] || used.has(t.trackId)) continue;
          matched[i] = t;
          used.add(t.trackId);
        }
      }
      for (let i = 0; i < nD; i++) {
        const d = det.defects[i];
        const m = matched[i];
        if (m) {
          d.trackId = m.trackId;
          d.colorIdx = m.colorIdx;
          const hops = protonTrajectory.track_hops?.[m.trackId] ?? [];
          const seq = [];
          for (let k = 0; k < hops.length; k++) {
            const h = hops[k];
            const hf = Array.isArray(h) ? h[0] : h.frame;
            if (hf > protonFrameIdx) break;
            const ho = Array.isArray(h) ? h[1] : h.oxygen;
            if (!seq.length || seq[seq.length - 1] !== ho) seq.push(ho);
          }
          if (!seq.length || seq[seq.length - 1] !== d.oxygen) seq.push(d.oxygen);
          d.trailOxygens = seq;
        } else {
          d.trackId = i;
          d.colorIdx = d.oxygen % PROTON_COLORS.length;
          d.trailOxygens = [d.oxygen];
        }
        d.color = d.kind === 'oh' ? OH_COLOR : PROTON_COLORS[d.colorIdx % PROTON_COLORS.length];
      }
      protonState = det;
    } else {
      if (!liveProtonTracker) liveProtonTracker = createLiveProtonTracker(elements, sketch, cell);
      if (advanceLive || !protonState) {
        const st = liveProtonTracker.update(sketch, cell);
        for (let i = 0; i < st.defects.length; i++) {
          const d = st.defects[i];
          const seq = [];
          const hops = d.hops ?? [];
          for (let k = 0; k < hops.length; k++) {
            if (!seq.length || seq[seq.length - 1] !== hops[k].oxygen) seq.push(hops[k].oxygen);
          }
          if (!seq.length || seq[seq.length - 1] !== d.oxygen) seq.push(d.oxygen);
          d.trailOxygens = seq;
        }
        protonState = st;
      }
    }
    notifyProtons();
    return protonState;
  }

  function buildProtonPrimitives(project, size) {
    if (!showProtons || !protonState?.defects?.length) return [];
    let lat = null;
    if (cell) { try { lat = lattice(cell); } catch {} }
    const backPrims = [];

    const emitClippedSeg = (p1, p2, emitFn) => clipPeriodicSegment(lat, p1, p2, 0.04, emitFn);

    for (const d of protonState.defects) {
      if (d.oxygen < 0 || d.oxygen >= sketch.length) continue;
      const col = d.color || (d.kind === 'oh' ? OH_COLOR : PROTON_COLORS[(d.colorIdx ?? 0) % PROTON_COLORS.length]);
      const colRGB = rgb(col);
      const hasPartner = d.isZundel && d.partner >= 0 && d.partner < sketch.length;

      // 1. Radial glow halos on donor O (and Zundel partner O).
      const haloOxygens = hasPartner ? [d.oxygen, d.partner] : [d.oxygen];
      for (const oIdx of haloOxygens) {
        const pr = project(sketch[oIdx]);
        if (!pr) continue;
        const dotR = dots[oIdx]?.r ?? (0.45 * size * pr[3]);
        backPrims.push({
          kind: 'proton-halo',
          x: pr[0], y: pr[1],
          r: Math.max(6.5, dotR),
          haloR: Math.max(15, dotR * 2.35),
          color: col, rgb: colRGB,
          isZundel: d.isZundel,
          z: pr[2] - 0.15, depth: pr[2] - 0.15, u: 0.5,
        });
      }

      // 2. Vibrant glowing O-H bonds & Zundel O1-H*-O2 shared-proton bridge.
      let drewSharedDot = false;
      for (const h of (d.hydrogens ?? [])) {
        if (h < 0 || h >= sketch.length || !shown(h)) continue;
        const isShared = hasPartner && h === d.sharedH;
        emitClippedSeg(sketch[d.oxygen], sketch[h], (pA, pB, _sA, endsAtB) => {
          const a = project(pA), b = project(pB);
          if (!a || !b) return;
          const zMid = (a[2] + b[2]) * 0.5 + 0.05;
          const sharedDot = isShared && endsAtB ? b : null;
          if (sharedDot) drewSharedDot = true;
          backPrims.push({
            kind: 'proton-bond', a, b, color: col, rgb: colRGB,
            width: isShared ? 3.2 : 2.3, aura: isShared ? 8.0 : 5.5,
            alpha: 0.94, dashed: false,
            sharedDot,
            z: zMid, depth: zMid, u: 0.5,
          });
        });
      }
      if (hasPartner) {
        if (d.sharedH >= 0 && d.sharedH < sketch.length && shown(d.sharedH)) {
          emitClippedSeg(sketch[d.sharedH], sketch[d.partner], (pA, pB, startsAtA) => {
            const a = project(pA), b = project(pB);
            if (!a || !b) return;
            const zMid = (a[2] + b[2]) * 0.5 + 0.05;
            const sharedDot = !drewSharedDot && startsAtA ? a : null;
            if (sharedDot) drewSharedDot = true;
            backPrims.push({
              kind: 'proton-bond', a, b, color: col, rgb: colRGB,
              width: 3.2, aura: 8.0, alpha: 0.94, dashed: false, sharedDot,
              z: zMid, depth: zMid, u: 0.5,
            });
          });
        } else {
          emitClippedSeg(sketch[d.oxygen], sketch[d.partner], (pA, pB) => {
            const a = project(pA), b = project(pB);
            if (!a || !b) return;
            const zMid = (a[2] + b[2]) * 0.5 + 0.05;
            backPrims.push({
              kind: 'proton-bond', a, b, color: col, rgb: colRGB,
              width: 3.0, aura: 7.5, alpha: 0.92, dashed: true, sharedDot: null,
              z: zMid, depth: zMid, u: 0.5,
            });
          });
        }
        for (const ph of (d.partnerH ?? [])) {
          if (ph < 0 || ph >= sketch.length || !shown(ph)) continue;
          emitClippedSeg(sketch[d.partner], sketch[ph], (pA, pB) => {
            const a = project(pA), b = project(pB);
            if (!a || !b) return;
            const zMid = (a[2] + b[2]) * 0.5 + 0.04;
            backPrims.push({
              kind: 'proton-bond', a, b, color: col, rgb: colRGB,
              width: 2.0, aura: 4.8, alpha: 0.72, dashed: false, sharedDot: null,
              z: zMid, depth: zMid, u: 0.5,
            });
          });
        }
      }

      // 3. 3D Grotthuss hop trail (fading waypoints + directional arrowhead on latest hop).
      const rawSeq = d.trailOxygens ?? [];
      const seq = rawSeq.length > 32 ? rawSeq.slice(rawSeq.length - 32) : rawSeq;
      if (seq.length >= 2) {
        const M = seq.length - 1;
        for (let k = 0; k < M; k++) {
          const oA = seq[k], oB = seq[k + 1];
          if (oA < 0 || oA >= sketch.length || oB < 0 || oB >= sketch.length) continue;
          const isLatest = k === M - 1;
          const frac = (k + 1) / M;
          const segAlpha = 0.28 + 0.66 * frac;
          const targetR = dots[oB]?.r ?? 6;
          emitClippedSeg(sketch[oA], sketch[oB], (pA, pB, startsAtA, endsAtB) => {
            const a = project(pA), b = project(pB);
            if (!a || !b) return;
            const zMid = (a[2] + b[2]) * 0.5 + 0.02;
            backPrims.push({
              kind: 'proton-trail',
              a, b, color: col, alpha: segAlpha, width: 2.4,
              dashed: !isLatest, dotA: startsAtA, arrowB: isLatest && endsAtB, targetR,
              z: zMid, depth: zMid, u: 0.5,
            });
          });
        }
      }
    }
    return backPrims;
  }

  function drawProtonPrimitive(targetCtx, item, dark) {
    targetCtx.save();
    if (item.kind === 'proton-halo') {
      const [R, G, B] = item.rgb;
      const g = targetCtx.createRadialGradient(item.x, item.y, 0, item.x, item.y, item.haloR);
      g.addColorStop(0, `rgba(${R},${G},${B},${dark ? 0.50 : 0.42})`);
      g.addColorStop(0.52, `rgba(${R},${G},${B},${dark ? 0.22 : 0.16})`);
      g.addColorStop(1, `rgba(${R},${G},${B},0)`);
      targetCtx.fillStyle = g;
      targetCtx.beginPath();
      targetCtx.arc(item.x, item.y, item.haloR, 0, Math.PI * 2);
      targetCtx.fill();
      targetCtx.strokeStyle = item.color;
      targetCtx.globalAlpha = 0.88;
      targetCtx.lineWidth = item.isZundel ? 2.1 : 1.7;
      targetCtx.beginPath();
      targetCtx.arc(item.x, item.y, item.r + 3.0, 0, Math.PI * 2);
      targetCtx.stroke();
    } else if (item.kind === 'proton-bond') {
      const { a, b, color, width, aura, alpha, dashed, sharedDot } = item;
      targetCtx.lineCap = 'round';
      if (dashed) targetCtx.setLineDash([4.5, 3.5]);
      targetCtx.strokeStyle = color;
      targetCtx.globalAlpha = alpha * 0.30;
      targetCtx.lineWidth = aura;
      targetCtx.beginPath(); targetCtx.moveTo(a[0], a[1]); targetCtx.lineTo(b[0], b[1]); targetCtx.stroke();
      targetCtx.globalAlpha = alpha;
      targetCtx.lineWidth = width;
      targetCtx.beginPath(); targetCtx.moveTo(a[0], a[1]); targetCtx.lineTo(b[0], b[1]); targetCtx.stroke();
      targetCtx.setLineDash([]);
      if (sharedDot) {
        targetCtx.fillStyle = '#ffffff';
        targetCtx.strokeStyle = color;
        targetCtx.lineWidth = 1.9;
        targetCtx.globalAlpha = 0.96;
        targetCtx.beginPath();
        targetCtx.arc(sharedDot[0], sharedDot[1], 3.4, 0, Math.PI * 2);
        targetCtx.fill(); targetCtx.stroke();
      }
    } else if (item.kind === 'proton-trail') {
      const { a, b, color, alpha, width, dashed, dotA, arrowB, targetR } = item;
      targetCtx.lineCap = 'round';
      const dx = b[0] - a[0], dy = b[1] - a[1], dist = Math.hypot(dx, dy);
      if (dist > 1) {
        const pullBack = arrowB ? Math.min(dist * 0.45, Math.max(4, targetR + 2.5)) : 0;
        const endX = b[0] - (dx / dist) * pullBack;
        const endY = b[1] - (dy / dist) * pullBack;
        if (dashed) targetCtx.setLineDash([5.5, 4]);
        targetCtx.strokeStyle = dark ? 'rgba(0,0,0,0.68)' : 'rgba(255,255,255,0.88)';
        targetCtx.globalAlpha = alpha * 0.85;
        targetCtx.lineWidth = width + 2.2;
        targetCtx.beginPath(); targetCtx.moveTo(a[0], a[1]); targetCtx.lineTo(endX, endY); targetCtx.stroke();
        targetCtx.strokeStyle = color;
        targetCtx.globalAlpha = alpha;
        targetCtx.lineWidth = width;
        targetCtx.beginPath(); targetCtx.moveTo(a[0], a[1]); targetCtx.lineTo(endX, endY); targetCtx.stroke();
        targetCtx.setLineDash([]);
        if (arrowB && dist > pullBack + 5) {
          const ang = Math.atan2(dy, dx);
          const headLen = 8.5;
          targetCtx.fillStyle = color;
          targetCtx.strokeStyle = dark ? '#0b0f17' : '#ffffff';
          targetCtx.lineWidth = 1.1;
          targetCtx.globalAlpha = Math.min(1, alpha + 0.08);
          targetCtx.beginPath();
          targetCtx.moveTo(endX, endY);
          targetCtx.lineTo(endX - headLen * Math.cos(ang - 0.44), endY - headLen * Math.sin(ang - 0.44));
          targetCtx.lineTo(endX - headLen * Math.cos(ang + 0.44), endY - headLen * Math.sin(ang + 0.44));
          targetCtx.closePath();
          targetCtx.fill(); targetCtx.stroke();
        }
      }
      if (dotA) {
        targetCtx.fillStyle = color;
        targetCtx.strokeStyle = dark ? '#11151c' : '#ffffff';
        targetCtx.lineWidth = 1.1;
        targetCtx.globalAlpha = Math.min(0.95, alpha + 0.08);
        targetCtx.beginPath(); targetCtx.arc(a[0], a[1], 3.1, 0, Math.PI * 2); targetCtx.fill(); targetCtx.stroke();
      }
    }
    targetCtx.restore();
  }

  function backdrop(darkLook) {
    for (let el = interactive ? null : canvas; el; el = el.parentElement) {
      const c = getComputedStyle(el).backgroundColor, m = c.match(/[\d.]+/g);
      if (m && (m.length < 4 || +m[3] > 0)) return 'rgb(' + m.slice(0,3).join(',') + ')';
    }
    return !darkLook ? 'rgb(255,255,255)' : (mode === 'cartoon' ? 'rgb(43,52,68)' : 'rgb(0,0,0)');
  }

  function ensureSecondary() {
    if (fresh && protein) {
      const next = given?.length === protein.residues ? given : assignSecondary(protein, sketch);
      if (next) {
        fresh = false;
        if (next !== codes) { codes = next; tubes = null; onSecondary?.(codes); }
      }
    }
  }

  function draw(ratioOverride = null) {
    if (disposed || !ctx) return;
    if (pendingDrawRaf && ratioOverride == null) { cancelAnimationFrame(pendingDrawRaf); pendingDrawRaf = 0; }
    const w = canvasW || canvas.clientWidth, h = canvasH || canvas.clientHeight;
    if (!w || !h) return;
    lastDrawAt = performance.now();
    canvasW = w; canvasH = h;
    const ratio = ratioOverride ?? Math.min(3, window.devicePixelRatio || 1);
    const dw = Math.round(w * ratio), dh = Math.round(h * ratio);
    if (canvas.width !== dw) { canvas.width = dw; lastOffRect = null; }
    if (canvas.height !== dh) { canvas.height = dh; lastOffRect = null; }
    ctx.setTransform(ratio, 0, 0, ratio, 0, 0);
    ctx.clearRect(0, 0, w, h);
    dots = [];
    if (!sketch.length) return;

    const styleName = drawn();
    const isPy2d = PY2D_STYLES.has(styleName) || styleName === 'illustrative' || Boolean(drawAnim);
    const lookKey = PY2D_STYLES.has(styleName) ? styleName : (hasCartoon() && drawAnim ? 'richardson' : 'illustrative');
    const look = LOOK_DEFAULTS[lookKey] ?? LOOK_DEFAULTS.richardson;
    const dark = !paper;
    const paperRGB = dark ? [0, 0, 0] : [255, 255, 255];
    fog ??= backdrop(dark);
    const fogRGB = fog.match(/\d+/g).map(Number);

    const {extent, focal} = depth();
    const deepest = styleName === 'cartoon'
      ? Math.min(interactive ? 0.5 : 0.38, 0.06 + 0.024 * extent)
      : Math.min(interactive ? 0.45 : 0.36, 0.06 + 0.022 * extent);

    let box;
    if (cell) box = extend(null, corners, focal, 0.5);
    else {
      if (!span) span = extend(extend(null, boundPoints(reference), focal), boundPoints(sketch), focal);
      const pad = boundPadCached();
      box = {left: span.left - pad, right: span.right + pad, bottom: span.bottom - pad, top: span.top + pad};
    }
    edges ??= insets?.() ?? {top: 0, bottom: 0, camWidth: 0};
    const boxW = Math.max(1e-3, box.right - box.left), boxH = Math.max(1e-3, box.top - box.bottom);
    const above = interactive ? Math.min(edges.top, h * 0.3) : 0;
    const floorPad = interactive ? 6 : 0, camBelow = interactive ? Math.min(edges.bottom, h * 0.3) : 0;
    const fillW = 0.94, fillH = interactive ? 0.98 : 0.84;
    let baseSize = Math.min(65, w * fillW / boxW, Math.max(1, h - above - floorPad) * fillH / boxH);
    let below = floorPad;
    if (interactive && edges.camWidth > 0 && w / 2 + 0.5 * boxW * baseSize > w - edges.camWidth) {
      below = camBelow;
      baseSize = Math.min(65, w * fillW / boxW, Math.max(1, h - above - below) * fillH / boxH);
    }
    const size = factor * baseSize, room = h - above - below;
    const ox = w / 2 + panX - (box.left + box.right) * size / 2, oy = above + room / 2 + panY + (box.bottom + box.top) * size / 2;
    const zoomW = Math.max(0.35, Math.min(1.5, factor));
    viewProj = { ox, oy, size, focal };

    dots = [];
    sketch.forEach((p, i) => {
      if (!shown(i)) return;
      const [x, y, z] = turn(camera, p), pe = focal / Math.max(focal * 0.18, focal - z), f = size * pe, r = radiusAt(i);
      dots[i] = {x: ox + x * f, y: oy - y * f, z, pe, r: r * f, f, i, depth: z + 0.4 * r, u: chainLayout.drawU[i] ?? 0, slabAlpha: 1};
    });
    // ChimeraX-style zoom-responsive depth slabbing & surrounding-atom fade:
    // inactive at default overview zoom (factor <= 1.25) or on tiny molecules, smoothly fades foreground
    // occluders and cues distant background as you zoom into a pocket or picked atom.
    const slabEligible = interactive && !drawAnim && (elements.length >= 30 || extent >= 7.0);
    const slabZoom = slabEligible ? clamp01((factor - 1.25) / 1.55) : 0;
    const smoothstep = (e0, e1, x) => {
      const t = clamp01((x - e0) / (e1 - e0));
      return t * t * (3 - 2 * t);
    };
    const isPinnedAtom = idx => idx != null && (idx === picked || measured.includes(idx));
    const pickedDot = picked != null ? dots[picked] : null;
    const pickedPos = picked != null && sketch[picked] ? sketch[picked] : null;
    const zFocus = pickedDot ? pickedDot.z : 0;
    const halfSlab = Math.max(3.6, extent * (0.72 - 0.36 * slabZoom));
    const frontStart = zFocus + Math.max(2.4, halfSlab * 0.62);
    const frontEnd = frontStart + Math.max(2.4, halfSlab * 0.72);
    const backStart = zFocus - Math.max(2.8, halfSlab * 0.68);
    const backEnd = backStart - Math.max(3.2, halfSlab * 1.05);
    const nearAlpha = (z, idx = null) => (slabZoom > 0.005 && !isPinnedAtom(idx)) ? 1 - slabZoom * 0.88 * smoothstep(frontStart, frontEnd, z) : 1;
    const farAlpha = (z, idx = null) => (slabZoom > 0.005 && !isPinnedAtom(idx)) ? 1 - slabZoom * 0.66 * smoothstep(backStart, backEnd, z) : 1;
    const focusAlpha = idx => {
      if (!pickedPos || slabZoom <= 0.02 || idx == null || isPinnedAtom(idx)) return 1;
      const p = sketch[idx];
      if (!p) return 1;
      const d = Math.hypot(p[0] - pickedPos[0], p[1] - pickedPos[1], p[2] - pickedPos[2]);
      return 1 - slabZoom * 0.56 * smoothstep(5.5, 12.5, d);
    };
    const slabAlpha = (z, idx = null) => {
      if (slabZoom <= 0.005 || isPinnedAtom(idx)) return 1;
      return Math.max(0.08, Math.min(nearAlpha(z, idx), farAlpha(z, idx)) * focusAlpha(idx));
    };
    const depthSlab = slabZoom > 0.005 ? { active: true, zoom: slabZoom, nearAlpha, farAlpha, focusAlpha, slabAlpha } : null;
    if (depthSlab) {
      for (const d of dots) {
        if (!d) continue;
        d.slabAlpha = isPy2d ? slabAlpha(d.z, d.i) : (isPinnedAtom(d.i) ? 1 : Math.max(0.08, nearAlpha(d.z, d.i) * focusAlpha(d.i)));
      }
    }
    const classicFade = (z, idx = null) => {
      const base = deepest * clamp01((extent - z) / (2 * extent)) ** (styleName === 'cartoon' ? 1.4 : 1.35);
      if (slabZoom <= 0.005 || isPinnedAtom(idx)) return base;
      const extra = 0.72 * slabZoom * smoothstep(backStart, backEnd, z);
      return Math.min(0.84, base + (1 - base) * extra);
    };
    const projectCam = ([x, y, z]) => {
      const dz = focal - z;
      if (dz <= 0.1) return null;
      const pe = focal / dz;
      return [ox + x * size * pe, oy - y * size * pe, z, pe];
    };
    const project = p => projectCam(turn(camera, p));

    if (cell) {
      const vertices = corners.map(project);
      ctx.save(); ctx.lineWidth = 1; ctx.strokeStyle = dark ? '#7e8896' : '#6f7784'; ctx.globalAlpha = 0.78;
      ctx.beginPath();
      for (let i = 0; i < 8; i++) for (const bit of [1,2,4]) {
        if (i & bit || !vertices[i] || !vertices[i | bit]) continue;
        ctx.moveTo(vertices[i][0], vertices[i][1]); ctx.lineTo(vertices[i | bit][0], vertices[i | bit][1]);
      }
      ctx.stroke(); ctx.restore();
    }

    const owner = canvas.ownerDocument;
    if (showProtons) ensureProtons(false);
    const protonRole = showProtons && protonState?.waterCount > 0 && protonState.atomRole?.length === elements.length
      ? protonState.atomRole : null;
    const dimRole = protonRole ?? (hasSolvatedWater() ? ensureSolventRole() : null);
    lastDimRole = dimRole;
    const dimAlpha = protonRole ? 0.22 : 0.24;
    const isSpectatorAtom = i => Boolean(dimRole && dimRole[i] === 1);
    const isSpectatorBond = (i, j) => Boolean(dimRole && dimRole[i] === 1 && (j == null || dimRole[j] === 1));
    const protonPrims = showProtons && !drawAnim ? buildProtonPrimitives(project, size) : [];
    const forceArrows = buildForceArrows(project);
    if (styleName === 'points' || (elements.length > LARGE_ATOM_LIMIT && !isBackboneDrawn())) {
      const ordered = [...dots.filter(Boolean), ...forceArrows, ...buildHBondSegments(project, dark, dimRole), ...protonPrims].sort((a, b) => (a.z ?? a.depth) - (b.z ?? b.depth));
      for (const d of ordered) {
        if (d.kind === 'arrow') { drawForceArrow(ctx, d, dark); continue; }
        if (d.kind === 'hbond') { drawHBondSegment(ctx, d, dark); continue; }
        if (d.kind?.startsWith('proton-')) { drawProtonPrimitive(ctx, d, dark); continue; }
        const r = Math.max(1.1, d.r);
        const dim = isSpectatorAtom(d.i);
        const a = (dim ? 0.28 : 1) * d.slabAlpha;
        if (a < 0.06) continue;
        if (a < 0.99) ctx.globalAlpha = a;
        ctx.drawImage(fogged(owner, atomColor(d.i), classicFade(d.z, d.i), fog, r > 6 ? 64 : 24), d.x - r, d.y - r, 2 * r, 2 * r);
        if (a < 0.99) ctx.globalAlpha = 1;
      }
      if (picked != null && dots[picked]) {
        ctx.strokeStyle = dark ? '#f3d084' : '#c45719'; ctx.beginPath(); ctx.arc(dots[picked].x, dots[picked].y, 5, 0, 2 * Math.PI); ctx.stroke();
      }
    } else if (!isPy2d) {
      // Classic SO3LR 3D cartoon and all-atom modes (cartoon, ball, sticks, space, wire).
      const waterAlpha = styleName === 'wire' ? 0.28 : dimAlpha;
      const items = [...dots.filter(Boolean), ...forceArrows, ...buildHBondSegments(project, dark, dimRole), ...protonPrims];
      const bonds = styleName === 'cartoon' && elements.length > LARGE_ATOM_LIMIT ? topology : links;
      if (styleName !== 'space') for (const [i, j] of bonds) {
        const a = dots[i], b = dots[j];
        if (!a || !b) continue;
        if (cell && elements.length > LARGE_ATOM_LIMIT) {
          const pi = sketch[i], pj = sketch[j];
          const dx = pi[0] - pj[0], dy = pi[1] - pj[1], dz = pi[2] - pj[2];
          if (dx * dx + dy * dy + dz * dz > 12.25) continue;
        }
        const dim = isSpectatorBond(i, j);
        const mx = (a.x + b.x) / 2, my = (a.y + b.y) / 2, mz = (a.z + b.z) / 2;
        for (const end of [a, b]) {
          const dx = mx - end.x, dy = my - end.y, d = Math.hypot(dx, dy);
          if (d < 0.1) continue;
          const cut = Math.min(0.92, end.r * 0.70 / d);
          items.push({
            a: [end.x + dx * cut, end.y + dy * cut],
            b: [mx + 0.25 * dx / d, my + 0.25 * dy / d],
            width: end.f * rodWidth[styleName],
            color: atomColor(end.i),
            depth: end.z + (mz - end.z) * (0.5 + 0.5 * cut),
            dim,
            atomI: end.i,
          });
        }
      }
      if (styleName !== 'space') for (const [p, q, i, j] of outside) {
        if (!shown(i) || (j != null && !shown(j))) continue;
        const a = project(p), b = project(q);
        if (!a || !b) continue;
        items.push({a, b, width: a[3] * size * rodWidth[styleName], color: atomColor(i), depth: (a[2] + b[2]) / 2, dim: isSpectatorBond(i, j), atomI: i});
      }
      if (styleName === 'cartoon' && hasProteinCartoon()) {
        ensureSecondary();
        if (!tubes) {
          const r = protein.residues;
          tubes = buildClassicCartoon(protein, sketch, codes, r > 300 ? 3 : r > 80 ? 6 : 10, r > 300 ? 6 : r > 80 ? 10 : 16, coil, residueColor);
        }
        const pushFace = (points, normal, base) => {
          const n = turn(camera, normal);
          if (n[2] < -0.3) return;
          const poly = [];
          let z = 0;
          for (const p of points) {
            const v = project(p);
            if (!v) return;
            poly.push(v[0], v[1]);
            z += v[2];
          }
          z /= points.length;
          const lit = 0.34 + 0.6 * Math.max(0, inner(n, keyLight)) + 0.1 * Math.max(0, n[2]);
          const spec = 38 * Math.max(0, inner(n, highlight)) ** 10;
          items.push({poly, depth: z, fill: css(mix(base.map(v => Math.min(255, v * lit + spec)), fogRGB, classicFade(z)))});
        };
        for (const rings of tubes) {
          for (let s = 0; s + 1 < rings.length; s++) {
            const A = rings[s], B = rings[s + 1], base = rgb(A.color), K = A.points.length;
            for (let j = 0; j < K; j++) {
              const k = (j + 1) % K;
              const normal = B.back ? scale(B.T, -1) : unit(plus(plus(A.normals[j], A.normals[k]), plus(B.normals[j], B.normals[k])));
              pushFace([A.points[j], A.points[k], B.points[k], B.points[j]], normal, base);
            }
          }
          const first = rings[0], last = rings.at(-1);
          pushFace(first.points, scale(first.T, -1), rgb(first.color));
          pushFace(last.points, last.T, rgb(last.color));
        }
      }
      items.sort((a, b) => a.depth - b.depth);
      ctx.lineJoin = 'round';
      for (const item of items) {
        if (item.kind === 'arrow') { drawForceArrow(ctx, item, dark); continue; }
        if (item.kind === 'hbond') { drawHBondSegment(ctx, item, dark); continue; }
        if (item.kind?.startsWith('proton-')) { drawProtonPrimitive(ctx, item, dark); continue; }
        if (item.poly) {
          const a = depthSlab ? nearAlpha(item.depth) : 1;
          if (a < 0.06) continue;
          if (a < 0.99) ctx.globalAlpha = a;
          const q = item.poly;
          ctx.beginPath(); ctx.moveTo(q[0], q[1]);
          for (let k = 2; k < q.length; k += 2) ctx.lineTo(q[k], q[k + 1]);
          ctx.closePath();
          ctx.fillStyle = ctx.strokeStyle = item.fill; ctx.lineWidth = 0.7; ctx.fill(); ctx.stroke();
          if (a < 0.99) ctx.globalAlpha = 1;
          continue;
        }
        if (item.i === undefined) {
          const a = (item.dim ? waterAlpha : 1) * (depthSlab ? Math.max(0.08, nearAlpha(item.depth, item.atomI) * focusAlpha(item.atomI)) : 1);
          if (a < 0.06) continue;
          if (a < 0.99) ctx.globalAlpha = a;
          rod(ctx, item.a, item.b, item.width, item.color, classicFade(item.depth, item.atomI), fogRGB);
          if (a < 0.99) ctx.globalAlpha = 1;
          continue;
        }
        const {x, y, r, i} = item;
        const dim = isSpectatorAtom(i);
        const a = (dim ? waterAlpha : 1) * item.slabAlpha;
        if (a < 0.06) continue;
        if (i === picked || (i === hover && item.slabAlpha >= 0.35)) {
          const ringA = i === picked ? 1 : item.slabAlpha;
          if (ringA < 0.99) ctx.globalAlpha = ringA;
          ctx.beginPath(); ctx.arc(x, y, r + 3, 0, 2 * Math.PI);
          ctx.strokeStyle = i === picked ? (dark ? '#f3d084' : '#c45719') : (dark ? 'rgba(236,238,244,.78)' : 'rgba(32,38,48,.55)');
          ctx.lineWidth = i === picked ? 2 : 1; ctx.stroke();
          if (ringA < 0.99) ctx.globalAlpha = 1;
        }
        const shadow = !dim && a > 0.7 && interactive && styleName !== 'wire' && styleName !== 'cartoon' && elements.length <= 256;
        if (a < 0.99) ctx.globalAlpha = a;
        if (shadow) {
          ctx.shadowColor = dark ? 'rgba(3,5,9,.24)' : 'rgba(20,25,35,.18)';
          ctx.shadowBlur = r * 0.14; ctx.shadowOffsetX = r * 0.05; ctx.shadowOffsetY = r * 0.10;
        }
        ctx.drawImage(fogged(owner, atomColor(i), classicFade(item.z, i), fog, r > 12 ? 160 : 64), x - r, y - r, r * 2, r * 2);
        if (shadow) { ctx.shadowColor = 'transparent'; ctx.shadowBlur = ctx.shadowOffsetX = ctx.shadowOffsetY = 0; }
        if (a < 0.99) ctx.globalAlpha = 1;
      }
    } else if (lookKey === 'tube') {
      // Exact py2Dmol Tube painter (src/core/mol.js _paintTubeSegments + src/parts/shadow.js).
      if (protein) ensureSecondary();
      paintPy2dTube(ctx, w, h, size, focal, project, projectCam, dark, dimRole, protonPrims, dimAlpha, depthSlab);
      if (forceArrows.length) {
        forceArrows.sort((a, b) => a.z - b.z);
        for (const a of forceArrows) drawForceArrow(ctx, a, dark);
      }
    } else {
      // Exact py2Dmol Cartoon & Illustrative 2D painter (src/cartoon/geom.js + src/cartoon/paint2d.js).
      paintPy2dCartoonAndAtoms(ctx, owner, w, h, dw, dh, ratio, size, focal, zoomW, project, projectCam, lookKey, look, dark, paperRGB, forceArrows, dimRole, protonPrims, dimAlpha, depthSlab);
    }

    // Unified 3D Ghost Superposition (Live MD Ghost ref, Conformer Pose 0, or 2D Sketchpad MMFF94 diff)
    if (ghostState && !drawAnim) {
      const gPts = ghostState.sketch
        ? ghostState.sketch
        : (ghostState.coords ? ghostState.coords.map(convert) : null);
      if (gPts?.length) {
        const gProj = gPts.map((gp, idx) => (idx < elements.length ? (shown(idx) ? project(gp) : null) : project(gp)));
        const gBonds = ghostState.links?.length ? ghostState.links : (links.length ? links : topology);
        ctx.save();
        ctx.lineCap = 'round';
        ctx.lineJoin = 'round';
        if (ghostState.style === 'conformer') {
          const strokeMain = dark ? 'rgba(104, 200, 255, 0.56)' : 'rgba(24, 114, 166, 0.48)';
          const strokeHalo = dark ? 'rgba(6, 12, 22, 0.45)' : 'rgba(255, 255, 255, 0.55)';
          const atomFill = dark ? 'rgba(116, 206, 255, 0.45)' : 'rgba(30, 124, 178, 0.34)';
          for (let b = 0; b < gBonds.length; b++) {
            const [i, j] = gBonds[b];
            const a = gProj[i], bp = gProj[j];
            if (!a || !bp) continue;
            const isHBond = elements[i] === 'H' || elements[j] === 'H';
            const lw = Math.max(1.4, (a[3] + bp[3]) * 0.5 * size * (isHBond ? 0.055 : 0.105));
            ctx.strokeStyle = strokeHalo;
            ctx.lineWidth = lw + 1.8;
            ctx.setLineDash(isHBond ? [3, 3] : []);
            ctx.beginPath(); ctx.moveTo(a[0], a[1]); ctx.lineTo(bp[0], bp[1]); ctx.stroke();
            ctx.strokeStyle = strokeMain;
            ctx.lineWidth = lw;
            ctx.beginPath(); ctx.moveTo(a[0], a[1]); ctx.lineTo(bp[0], bp[1]); ctx.stroke();
          }
          ctx.setLineDash([]);
          for (let i = 0; i < gProj.length; i++) {
            if (elements[i] === 'H') continue;
            const gp = gProj[i];
            if (!gp) continue;
            const gr = Math.max(2.6, radiusAt(i) * gp[3] * size * 0.56);
            ctx.beginPath();
            ctx.arc(gp[0], gp[1], gr, 0, Math.PI * 2);
            ctx.fillStyle = atomFill;
            ctx.fill();
            ctx.strokeStyle = strokeMain;
            ctx.lineWidth = 1.1;
            ctx.stroke();
          }
          if (ghostState.label) {
            ctx.font = '560 11px "SFMono-Regular",Consolas,monospace';
            const tw = ctx.measureText(ghostState.label).width;
            const bx = 20, by = Math.max(12, Math.min(h - 46, (edges?.top ?? 58) + 6));
            ctx.fillStyle = dark ? 'rgba(18,24,34,0.88)' : 'rgba(244,250,255,0.92)';
            ctx.strokeStyle = dark ? 'rgba(104,200,255,0.55)' : 'rgba(24,114,166,0.42)';
            ctx.lineWidth = 1;
            ctx.beginPath();
            if (ctx.roundRect) ctx.roundRect(bx, by, tw + 24, 21, 5);
            else ctx.rect(bx, by, tw + 24, 21);
            ctx.fill(); ctx.stroke();
            ctx.fillStyle = strokeMain;
            ctx.beginPath(); ctx.arc(bx + 10, by + 10.5, 3.4, 0, Math.PI * 2); ctx.fill();
            ctx.fillStyle = dark ? '#bae6fd' : '#15547a';
            ctx.textAlign = 'left';
            ctx.textBaseline = 'middle';
            ctx.fillText(ghostState.label, bx + 18, by + 11);
          }
        } else {
          const gColor = ghostState.color ?? (dark ? '#7dd3fc' : '#2c64b0');
          ctx.globalAlpha = ghostState.alpha ?? (dark ? 0.36 : 0.32);
          ctx.strokeStyle = gColor;
          ctx.fillStyle = gColor;
          ctx.setLineDash([4, 3]);
          ctx.lineWidth = Math.max(1.3, Math.min(2.6, size * 0.095));
          ctx.beginPath();
          for (let k = 0; k < gBonds.length; k++) {
            const a = gProj[gBonds[k][0]], b = gProj[gBonds[k][1]];
            if (!a || !b) continue;
            ctx.moveTo(a[0], a[1]); ctx.lineTo(b[0], b[1]);
          }
          ctx.stroke();
          ctx.setLineDash([]);
          if (gProj.length <= 450) {
            ctx.lineWidth = 1.1;
            for (let i = 0; i < gProj.length; i++) {
              const p = gProj[i];
              if (!p) continue;
              const gr = Math.max(2.2, Math.min(8.5, (i < elements.length ? radiusAt(i) : 0.35) * size * p[3] * 0.58));
              ctx.beginPath(); ctx.arc(p[0], p[1], gr, 0, Math.PI * 2);
              ctx.fill();
            }
          }
        }
        ctx.restore();
      }
    }

    // 3D Glowing MOF Adsorption Free-Energy Cloud ΔF(r)
    if (adsorptionCloud?.voxels?.length) {
      const cloudItems = [];
      for (const v of adsorptionCloud.voxels) {
        if (!v?.pos) continue;
        const p = project(convert(v.pos));
        if (!p) continue;
        cloudItems.push({ x: p[0], y: p[1], z: p[2], pe: p[3], v });
      }
      cloudItems.sort((a, b) => a.z - b.z);
      ctx.save();
      if (dark) ctx.globalCompositeOperation = 'lighter';
      const baseAlpha = adsorptionCloud.alpha ?? (dark ? 0.52 : 0.42);
      for (const item of cloudItems) {
        const wgt = clamp01(item.v.weight ?? 0.5);
        const radPx = Math.max(4, (item.v.radius_A ?? 0.85) * size * item.pe * (0.75 + 0.55 * wgt));
        const col = rgb(item.v.color ?? '#0ea5e9');
        const hotCol = [Math.min(255, col[0] + 60), Math.min(255, col[1] + 55), Math.min(255, col[2] + 40)];
        const a0 = Math.min(0.82, baseAlpha * (0.28 + 0.72 * wgt));
        const grad = ctx.createRadialGradient(item.x, item.y, 0, item.x, item.y, radPx);
        grad.addColorStop(0, `rgba(${hotCol[0]},${hotCol[1]},${hotCol[2]},${a0.toFixed(3)})`);
        grad.addColorStop(0.5, `rgba(${col[0]},${col[1]},${col[2]},${(a0 * 0.52).toFixed(3)})`);
        grad.addColorStop(1, `rgba(${col[0]},${col[1]},${col[2]},0)`);
        ctx.fillStyle = grad;
        ctx.beginPath();
        ctx.arc(item.x, item.y, radPx, 0, Math.PI * 2);
        ctx.fill();
      }
      ctx.restore();
    }

    // 3D Reaction-Mode Eigenvector Arrows (±N̂ at Transition State)
    if (modeVectors?.vecs?.length === sketch.length) {
      const mv = modeVectors.vecs;
      let maxM = 0;
      for (let i = 0; i < mv.length; i++) maxM = Math.max(maxM, len3(mv[i][0], mv[i][1], mv[i][2]));
      if (maxM > 1e-4) {
        const mColor = modeVectors.color ?? (dark ? '#2dd4bf' : '#0f766e');
        const mScale = modeVectors.scale ?? 1.75;
        ctx.save();
        ctx.strokeStyle = mColor;
        ctx.fillStyle = mColor;
        ctx.lineCap = 'round';
        for (let i = 0; i < sketch.length; i++) {
          if (!shown(i)) continue;
          const vW = mv[i];
          const mag = len3(vW[0], vW[1], vW[2]);
          if (mag < 0.08 * maxM) continue;
          const vLoc = basis.map(axis => inner(vW, axis));
          const u = [vLoc[0] / mag, vLoc[1] / mag, vLoc[2] / mag];
          const L = (mag / maxM) * mScale;
          const p0 = plus(sketch[i], scale(u, radiusAt(i) * 0.65));
          const p1 = plus(p0, scale(u, L));
          const s0 = project(p0), s1 = project(p1);
          if (!s0 || !s1) continue;
          ctx.lineWidth = Math.max(2.0, 2.5 * (mag / maxM));
          ctx.beginPath();
          ctx.moveTo(s0[0], s0[1]);
          ctx.lineTo(s1[0], s1[1]);
          ctx.stroke();
          const ang = Math.atan2(s1[1] - s0[1], s1[0] - s0[0]);
          const hl = 8.5;
          ctx.beginPath();
          ctx.moveTo(s1[0], s1[1]);
          ctx.lineTo(s1[0] - hl * Math.cos(ang - 0.44), s1[1] - hl * Math.sin(ang - 0.44));
          ctx.lineTo(s1[0] - hl * Math.cos(ang + 0.44), s1[1] - hl * Math.sin(ang + 0.44));
          ctx.closePath();
          ctx.fill();
        }
        ctx.restore();
      }
    }

    if (dipole && Math.hypot(...dipole) > 1e-6) {
      const direction = turn(camera, basis.map(axis => inner(unit(dipole), axis)));
      const center = sketch.reduce((sum,p) => sum.map((v,j) => v + p[j] / sketch.length), [0,0,0]);
      const [cx,cy,cz] = turn(camera, center), projection = size * focal / Math.max(0.18 * focal, focal - cz);
      const x = ox + cx * projection, y = oy - cy * projection, len = Math.min(w, h) * 0.23;
      const dx = direction[0] * len, dy = -direction[1] * len, a = Math.atan2(dy, dx);
      ctx.save();
      ctx.strokeStyle = ctx.fillStyle = dark ? '#ffdb85' : '#b85418';
      ctx.shadowColor = dark ? '#27221c' : 'rgba(255,255,255,.7)'; ctx.shadowBlur = 2; ctx.lineWidth = 3;
      ctx.beginPath(); ctx.moveTo(x, y); ctx.lineTo(x + dx, y + dy); ctx.stroke();
      if (Math.hypot(dx, dy) > 5) {
        ctx.beginPath(); ctx.moveTo(x + dx, y + dy);
        for (const side of [-0.5, 0.5]) ctx.lineTo(x + dx - 10 * Math.cos(a + side), y + dy - 10 * Math.sin(a + side));
        ctx.closePath(); ctx.fill();
      } else { ctx.beginPath(); ctx.arc(x, y, 4, 0, Math.PI * 2); ctx.stroke(); }
      ctx.font = 'bold 15px system-ui'; ctx.fillText('μ', x + dx + 7, y + dy - 5); ctx.restore();
    }

    if (measured.length) {
      const mPts = measured.map(idx => dots[idx] ? [dots[idx].x, dots[idx].y, dots[idx].r] : (() => {
        const p = project(sketch[idx]);
        return p ? [p[0], p[1], 5] : null;
      })());
      ctx.save();
      const accent = dark ? '#fbbf24' : '#b45309';
      for (const mp of mPts) {
        if (!mp) continue;
        ctx.beginPath(); ctx.arc(mp[0], mp[1], Math.max(5.5, mp[2] + 3.5), 0, Math.PI * 2);
        ctx.strokeStyle = accent; ctx.lineWidth = 2.2; ctx.stroke();
      }
      if (mPts.length >= 2 && mPts.every(Boolean)) {
        ctx.strokeStyle = accent;
        ctx.lineWidth = 2;
        ctx.setLineDash([5, 4]);
        ctx.beginPath();
        ctx.moveTo(mPts[0][0], mPts[0][1]);
        for (let k = 1; k < mPts.length; k++) ctx.lineTo(mPts[k][0], mPts[k][1]);
        ctx.stroke();
        ctx.setLineDash([]);
        const info = computeMeasurement();
        if (info) {
          const anchor = mPts.length === 2
            ? [(mPts[0][0] + mPts[1][0]) * 0.5, (mPts[0][1] + mPts[1][1]) * 0.5]
            : mPts.length === 3
              ? [mPts[1][0], mPts[1][1] - Math.max(18, mPts[1][2] + 12)]
              : [(mPts[1][0] + mPts[2][0]) * 0.5, (mPts[1][1] + mPts[2][1]) * 0.5];
          ctx.font = '600 12px "SFMono-Regular",Consolas,monospace';
          const tw = ctx.measureText(info.text).width;
          const bw = tw + 12, bh = 21, bx = anchor[0] - bw / 2, by = anchor[1] - bh / 2;
          ctx.fillStyle = dark ? 'rgba(20,24,32,0.92)' : 'rgba(255,255,255,0.95)';
          ctx.strokeStyle = accent;
          ctx.lineWidth = 1.25;
          ctx.beginPath();
          if (ctx.roundRect) ctx.roundRect(bx, by, bw, bh, 5);
          else ctx.rect(bx, by, bw, bh);
          ctx.fill(); ctx.stroke();
          ctx.fillStyle = dark ? '#fef3c7' : '#7c2d12';
          ctx.textAlign = 'center'; ctx.textBaseline = 'middle';
          ctx.fillText(info.text, anchor[0], anchor[1] + 0.5);
        }
      }
      ctx.restore();
    }

    // Hover ring for backbone Cα atoms in Tug mode (when ribbon hides individual atom sprites).
    if (hover != null && !dots[hover] && sketch[hover] && tugMode) {
      const hp = project(sketch[hover]);
      if (hp) {
        ctx.save();
        ctx.beginPath();
        ctx.arc(hp[0], hp[1], Math.max(7, 0.75 * size * hp[3]), 0, Math.PI * 2);
        ctx.strokeStyle = dark ? '#fbbf24' : '#ae4e18';
        ctx.lineWidth = 2;
        ctx.setLineDash([4, 3]);
        ctx.stroke();
        ctx.restore();
      }
    }

    // Animated elastic spring tether & live force/ΔE pill for Molecular Tweezers / Neural Sculpting.
    if (tugState && sketch[tugState.atom]) {
      const atomDot = dots[tugState.atom];
      const atomPt = atomDot ? [atomDot.x, atomDot.y, atomDot.r] : (() => {
        const p = project(sketch[tugState.atom]);
        return p ? [p[0], p[1], Math.max(6.5, 0.65 * size * p[3])] : null;
      })();
      const targetPt = tugState.targetWorld ? project(convert(tugState.targetWorld)) : null;
      if (atomPt && targetPt) {
        const [ax, ay, ar] = atomPt;
        const [tx, ty] = targetPt;
        const dx = tx - ax, dy = ty - ay, dist = Math.hypot(dx, dy);
        const accent = dark ? '#ffbe55' : '#ae4e18';
        const glow = dark ? 'rgba(255,190,85,0.25)' : 'rgba(174,78,24,0.20)';
        ctx.save();

        // Grabbed atom glowing anchor ring
        ctx.beginPath();
        ctx.arc(ax, ay, Math.max(6.5, ar + 4), 0, Math.PI * 2);
        ctx.strokeStyle = glow;
        ctx.lineWidth = 5.5;
        ctx.stroke();
        ctx.beginPath();
        ctx.arc(ax, ay, Math.max(6.5, ar + 3.5), 0, Math.PI * 2);
        ctx.strokeStyle = accent;
        ctx.lineWidth = 2.2;
        ctx.stroke();

        // Elastic tether line (soft glow + animated dashed spring)
        if (dist > 2) {
          ctx.lineCap = 'round';
          ctx.beginPath();
          ctx.moveTo(ax, ay);
          ctx.lineTo(tx, ty);
          ctx.strokeStyle = glow;
          ctx.lineWidth = 6;
          ctx.stroke();

          ctx.beginPath();
          ctx.moveTo(ax, ay);
          ctx.lineTo(tx, ty);
          ctx.strokeStyle = accent;
          ctx.lineWidth = 2.3;
          ctx.setLineDash([7, 5]);
          ctx.lineDashOffset = -((performance.now() / 36) % 12);
          ctx.stroke();
          ctx.setLineDash([]);

          if (dist > 22) {
            const ang = Math.atan2(dy, dx);
            const tipX = tx - (dx / dist) * 8;
            const tipY = ty - (dy / dist) * 8;
            ctx.fillStyle = accent;
            ctx.beginPath();
            ctx.moveTo(tipX, tipY);
            ctx.lineTo(tipX - 8 * Math.cos(ang - 0.45), tipY - 8 * Math.sin(ang - 0.45));
            ctx.lineTo(tipX - 8 * Math.cos(ang + 0.45), tipY - 8 * Math.sin(ang + 0.45));
            ctx.closePath();
            ctx.fill();
          }
        }

        // Pointer target crosshair reticle
        ctx.beginPath();
        ctx.arc(tx, ty, 6.5, 0, Math.PI * 2);
        ctx.fillStyle = dark ? 'rgba(20,24,32,0.75)' : 'rgba(255,255,255,0.85)';
        ctx.fill();
        ctx.strokeStyle = accent;
        ctx.lineWidth = 1.8;
        ctx.stroke();
        ctx.beginPath();
        ctx.arc(tx, ty, 2.3, 0, Math.PI * 2);
        ctx.fillStyle = accent;
        ctx.fill();

        // Midpoint live force / ΔE pill
        if (tugState.label) {
          ctx.font = '600 11.5px "SFMono-Regular",Consolas,monospace';
          const tw = ctx.measureText(tugState.label).width;
          const bw = tw + 14, bh = 22;
          const mx = (ax + tx) * 0.5;
          const my = (ay + ty) * 0.5;
          const clearOff = Math.max(24, ar + 14);
          let oxPill = 0, oyPill = -clearOff;
          if (dist > 26) {
            const nx = -dy / dist, ny = dx / dist;
            const sign = ny <= 0 ? 1 : -1;
            oxPill = nx * sign * 22;
            oyPill = ny * sign * 22;
          }
          const pxPill = Math.max(bw / 2 + 8, Math.min(w - bw / 2 - 8, mx + oxPill));
          const pyPill = Math.max(bh / 2 + 8, Math.min(h - bh / 2 - 8, my + oyPill));
          const bx = pxPill - bw / 2, by = pyPill - bh / 2;
          ctx.fillStyle = dark ? 'rgba(18,22,30,0.94)' : 'rgba(255,255,255,0.96)';
          ctx.strokeStyle = accent;
          ctx.lineWidth = 1.3;
          ctx.beginPath();
          if (ctx.roundRect) ctx.roundRect(bx, by, bw, bh, 6);
          else ctx.rect(bx, by, bw, bh);
          ctx.fill();
          ctx.stroke();
          ctx.fillStyle = dark ? '#ffefc4' : '#7c2d12';
          ctx.textAlign = 'center';
          ctx.textBaseline = 'middle';
          ctx.fillText(tugState.label, pxPill, pyPill + 0.5);
        }
        ctx.restore();
      }
    }
  }

  // Exact py2Dmol Tube painter: CA-CA (and ligand half-bond) segments with 3D ambient-occlusion
  // shadows, white depth-separation tints, and 0.7x gap-filler outlines at lineWidth + 3.0 px.
  function paintPy2dTube(targetCtx, w, h, size, focal, project, projectCam, dark, protonRole = null, protonBackPrims = [], dimAlpha = 0.22, depthSlab = null) {
    const segs = [];
    // from A to B in camera space (behind the eye: nothing); `more` holds colour, joints and place
    const add = (A, B, type, more) => {
      const pA = projectCam(A), pB = projectCam(B);
      if (pA && pB) segs.push({
        pA, pB, mx: (A[0] + B[0]) * 0.5, my: (A[1] + B[1]) * 0.5, mz: (A[2] + B[2]) * 0.5,
        len: len3(B[0] - A[0], B[1] - A[1], B[2] - A[2]), type, isPos: false, mult: TYPE_BASELINES[type],
        term0: false, term1: false, ...more,
      });
    };
    const atomSegment = i => ({col: rgb(atomColor(i)), group: 1000 + (chainLayout.chainOf[i] ?? 0), u: chainLayout.drawU[i] ?? 0, atomI: i});
    const baseLineWidthPx = PRESET_WIDTH * size;
    const outlineWidthPx = LOOK_DEFAULTS.tube.outlineWidth;
    let jointSeq = 1;

    if (hasProteinCartoon()) {
      const ssMode = ssePaletteName();
      protein.chains.forEach((_, chainIdx) => {
        const trace = chainTrace(protein, chainIdx, codes, residueColor, chainURange(chainIdx));
        const nodes = trace.map(n => turn(camera, sketch[n.atom])), joint0 = jointSeq;
        jointSeq += nodes.length;
        for (let i = 0; i + 1 < nodes.length; i++) {
          const t0 = trace[i].cls, t1 = trace[i + 1].cls;
          const cls = t0 === t1 || isHelix(t0) ? t0 : isHelix(t1) ? t1 : 'C';
          add(nodes[i], nodes[i + 1], 'P', {
            col: rgb(ssMode ? cartoonColor(cls, ssMode) : trace[i].color),
            j0: joint0 + i, j1: joint0 + i + 1, term0: i === 0, term1: i + 2 === nodes.length,
            group: chainIdx, u: (trace[i].u + trace[i + 1].u) * 0.5,
          });
        }
      });
    }
    if (hasNucleicCartoon()) {
      const baseGroup = (protein?.chains.length ?? 0) + 100;
      nucleic.chains.forEach((chain, chainIdx) => {
        const res = chain.residues, m = res.length;
        if (m < 2) return;
        const [uStart, uEnd] = nucleicURange(chainIdx);
        const pts = res.map(nt => sketch[nt.anchor]);
        pts.push(sketch[res[m - 1].o3 ?? res[m - 1].c3]);
        const nodes = pts.map(p => turn(camera, p)), joint0 = jointSeq;
        jointSeq += nodes.length;
        for (let i = 0; i < m; i++) {
          const c = nucleicColor(chainIdx, i, m, res[i]);
          const uMid = uStart + (uEnd - uStart) * ((i + 0.5) / m);
          add(nodes[i], nodes[i + 1], 'P', {
            col: rgb(c.backbone),
            j0: joint0 + i, j1: joint0 + i + 1, term0: i === 0, term1: i === m - 1,
            group: baseGroup + chainIdx, u: uMid, atomI: res[i].anchor,
          });
          const bf = nucleobaseFrame(res[i], sketch, pts[i]);
          const pMid = mix(pts[i], pts[i + 1], 0.45);
          const camMid = turn(camera, pMid), camStart = turn(camera, bf.slabStart), camEnd = turn(camera, bf.slabEnd);
          const jBase = jointSeq++;
          add(camMid, camStart, 'L', {
            col: rgb(c.backbone), mult: 0.72,
            j0: 0, j1: jBase, term0: true, term1: false,
            group: baseGroup + chainIdx, u: uMid, atomI: res[i].c1,
          });
          add(camStart, camEnd, 'P', {
            col: rgb(c.base), mult: res[i].isPurine ? 1.05 : 0.92,
            j0: jBase, j1: jointSeq++, term0: false, term1: true,
            group: baseGroup + chainIdx, u: uMid, atomI: res[i].nBase,
          });
        }
      });
    }

    // Any visible non-protein atoms / small molecules / periodic bonds in Tube mode.
    const activeBonds = isBackboneDrawn() && elements.length > LARGE_ATOM_LIMIT ? topology : links;
    const atomJoints = new Int32Array(elements.length);
    const deg = new Uint16Array(elements.length);
    const getJoint = i => (atomJoints[i] || (atomJoints[i] = jointSeq++));
    for (const [i, j] of activeBonds) {
      if (!shown(i) || !shown(j)) continue;
      if (cell && elements.length > LARGE_ATOM_LIMIT) {
        const pi = sketch[i], pj = sketch[j];
        const dx = pi[0] - pj[0], dy = pi[1] - pj[1], dz = pi[2] - pj[2];
        if (dx * dx + dy * dy + dz * dz > 12.25) continue;
      }
      deg[i]++; deg[j]++;
      const dim = Boolean(protonRole && protonRole[i] === 1 && protonRole[j] === 1);
      const A = turn(camera, sketch[i]), B = turn(camera, sketch[j]);
      const M = [(A[0] + B[0]) * 0.5, (A[1] + B[1]) * 0.5, (A[2] + B[2]) * 0.5];
      const jm = jointSeq++, {group} = atomSegment(i);
      add(A, M, 'L', {...atomSegment(i), j0: getJoint(i), j1: jm, dim});
      add(M, B, 'L', {...atomSegment(j), group, j0: jm, j1: getJoint(j), dim});
    }
    for (const [p, q, i, j] of outside) {
      if (!shown(i) || (j != null && !shown(j))) continue;
      deg[i]++;
      const dim = Boolean(protonRole && protonRole[i] === 1 && (j == null || protonRole[j] === 1));
      add(turn(camera, p), turn(camera, q), 'L', {...atomSegment(i), j0: jointSeq++, j1: jointSeq++, term0: true, term1: true, dim});
    }
    for (let i = 0; i < elements.length; i++) {
      if (!shown(i) || deg[i] > 0) continue;
      const A = turn(camera, sketch[i]);
      const dim = Boolean(protonRole && protonRole[i] === 1);
      add(A, A, 'L', {...atomSegment(i), isPos: true, mult: 0.5, j0: 0, j1: 0, term0: true, term1: true, dim});
    }

    const order = Array.from({length: segs.length}, (_, i) => i).sort((a, b) => segs[a].mz - segs[b].mz);
    const {shadows, tints} = computeTubeShadows(segs, order);

    const jointMin = new Map();
    const jointDeg = new Map();
    for (let rank = 0; rank < order.length; rank++) {
      const s = segs[order[rank]];
      s.rank = rank;
      for (const jid of [s.j0, s.j1]) {
        if (!jid) continue;
        if (!jointMin.has(jid)) jointMin.set(jid, rank);
        jointDeg.set(jid, (jointDeg.get(jid) || 0) + 1);
      }
    }

    const anim = drawAnim;
    const sketchFront = anim ? anim.sketch : 1;
    const washFront = anim ? anim.wash : 1;
    const sketchCss = dark ? SKETCH_ON_BLACK : SKETCH_ON_WHITE;
    const hbSegs = !anim ? [...buildHBondSegments(project, dark, protonRole), ...protonBackPrims].sort((a, b) => a.z - b.z) : [];
    let hbCur = 0;
    const drawOverlayItem = item => {
      if (item.kind?.startsWith('proton-')) drawProtonPrimitive(targetCtx, item, dark);
      else drawHBondSegment(targetCtx, item, dark);
    };

    for (let k = 0; k < order.length; k++) {
      const idx = order[k], s = segs[idx];
      while (hbCur < hbSegs.length && hbSegs[hbCur].z <= s.mz) {
        drawOverlayItem(hbSegs[hbCur++]);
      }
      if (anim && s.u > sketchFront) continue;
      const x1 = s.pA[0], y1 = s.pA[1], x2 = s.pB[0], y2 = s.pB[1];
      const avgPe = (s.pA[3] + s.pB[3]) * 0.5;
      const lw = Math.max(0.5, baseLineWidthPx * s.mult * avgPe);
      const m = (lw + outlineWidthPx) * 0.5 + 2;
      if ((x1 < -m && x2 < -m) || (x1 > w + m && x2 > w + m) || (y1 < -m && y2 < -m) || (y1 > h + m && y2 > h + m)) continue;

      let r = s.col[0] / 255, g = s.col[1] / 255, b = s.col[2] / 255;
      const tintFactor = (0.50 * tints[idx]) / 3;
      r = r + (1 - r) * tintFactor;
      g = g + (1 - g) * tintFactor;
      b = b + (1 - b) * tintFactor;
      const shadowFactor = 0.20 + 0.80 * shadows[idx];
      r *= shadowFactor; g *= shadowFactor; b *= shadowFactor;
      const rInt = (r * 255) | 0, gInt = (g * 255) | 0, bInt = (b * 255) | 0;
      const fillCss = `rgb(${rInt},${gInt},${bInt})`;
      const outCss = `rgb(${(rInt * RIBBON_INK_MUL) | 0},${(gInt * RIBBON_INK_MUL) | 0},${(bInt * RIBBON_INK_MUL) | 0})`;
      const totalOutW = lw + outlineWidthPx;

      const hasWash = !anim || (washFront > 0 && s.u <= washFront);
      if (!anim) {
        const segAlpha = (s.dim ? dimAlpha : 1) * (depthSlab ? depthSlab.slabAlpha(s.mz, s.atomI ?? null) : 1);
        if (segAlpha < 0.06) continue;
        if (segAlpha < 0.99) targetCtx.globalAlpha = segAlpha;
        const disc = (x, y, r, style) => {
          targetCtx.fillStyle = style;
          targetCtx.beginPath(); targetCtx.arc(x, y, r, 0, Math.PI * 2); targetCtx.fill();
        };
        const line = (width, cap, style) => {
          targetCtx.strokeStyle = style; targetCtx.lineWidth = width; targetCtx.lineCap = cap;
          targetCtx.beginPath(); targetCtx.moveTo(x1, y1); targetCtx.lineTo(x2, y2); targetCtx.stroke();
        };
        const round = (term, j) => term || (j && (jointDeg.get(j) === 1 || jointMin.get(j) === s.rank));
        if (s.isPos) {
          disc(x1, y1, totalOutW * 0.5, outCss);
          disc(x1, y1, lw * 0.5, fillCss);
        } else {
          line(totalOutW, 'butt', outCss);
          if (round(s.term0, s.j0)) disc(x1, y1, totalOutW * 0.5, outCss);
          if (round(s.term1, s.j1)) disc(x2, y2, totalOutW * 0.5, outCss);
          line(lw, 'round', fillCss);
        }
        if (segAlpha < 0.99) targetCtx.globalAlpha = 1;
      } else {
        if (hasWash) {
          if (s.dim) { targetCtx.save(); targetCtx.globalAlpha = dimAlpha; }
          targetCtx.strokeStyle = fillCss;
          targetCtx.lineWidth = lw;
          targetCtx.lineCap = 'round';
          targetCtx.beginPath();
          targetCtx.moveTo(x1 + WASH_OFF_X, y1 + WASH_OFF_Y);
          targetCtx.lineTo(x2 + WASH_OFF_X, y2 + WASH_OFF_Y);
          targetCtx.stroke();
          if (s.dim) targetCtx.restore();
        }
        if (!s.dim) {
          const dx = x2 - x1, dy = y2 - y1, dl = Math.hypot(dx, dy) || 1;
          const nx = (-dy / dl) * lw * 0.5, ny = (dx / dl) * lw * 0.5;
          targetCtx.save();
          targetCtx.strokeStyle = sketchCss;
          targetCtx.lineWidth = SKETCH_PX;
          targetCtx.globalAlpha = SKETCH_ALPHA * (hasWash ? SKETCH_UNDER : 1);
          targetCtx.beginPath();
          targetCtx.moveTo(x1 - nx + SKETCH_WOBBLE_PX * wobble(idx, 1), y1 - ny + SKETCH_WOBBLE_PX * wobble(1, idx));
          targetCtx.lineTo(x2 - nx + SKETCH_WOBBLE_PX * wobble(idx, 2), y2 - ny + SKETCH_WOBBLE_PX * wobble(2, idx));
          targetCtx.moveTo(x1 + nx + SKETCH_WOBBLE_PX * wobble(idx, 3), y1 + ny + SKETCH_WOBBLE_PX * wobble(3, idx));
          targetCtx.lineTo(x2 + nx + SKETCH_WOBBLE_PX * wobble(idx, 4), y2 + ny + SKETCH_WOBBLE_PX * wobble(4, idx));
          targetCtx.stroke();
          targetCtx.restore();
        }
      }
    }
    while (hbCur < hbSegs.length) drawOverlayItem(hbSegs[hbCur++]);

    for (const i of [picked, hover]) {
      if (i == null || !dots[i]) continue;
      const d = dots[i];
      if (i !== picked && d.slabAlpha < 0.35) continue;
      const ringA = i === picked ? 1 : d.slabAlpha;
      if (ringA < 0.99) targetCtx.globalAlpha = ringA;
      targetCtx.beginPath(); targetCtx.arc(d.x, d.y, Math.max(5, d.r + 3), 0, Math.PI * 2);
      targetCtx.strokeStyle = i === picked ? 'rgb(255, 190, 0)' : (dark ? 'rgba(238,238,244,0.6)' : 'rgba(40,42,55,0.55)');
      targetCtx.lineWidth = i === picked ? 2.4 : 1.4;
      targetCtx.stroke();
      if (ringA < 0.99) targetCtx.globalAlpha = 1;
    }
  }

  // Exact py2Dmol Cartoon (Richardson, Ribbon, 3D) + Illustrative 2D painter with CAD hidden-line ink pass
  // and 0.4x fine paper-tooth grain (src/cartoon/geom.js + src/cartoon/paint2d.js).
  function paintPy2dCartoonAndAtoms(realCtx, owner, w, h, dw, dh, ratio, size, focal, zoomW, project, projectCam, lookKey, look, dark, paperRGB, forceArrows = [], protonRole = null, protonBackPrims = [], dimAlpha = 0.22, depthSlab = null) {
    const rich = lookKey === 'richardson';
    const cel = !look.smooth;
    const soft = v => 1 + (v - 1) * look.shade;
    const edgeTone = soft(FLAT_TONE);
    const hiGain = look.highlight;
    const outlineW = look.outlineWidth > 0 ? look.outlineWidth * zoomW : 0;
    const inkW = outlineW > 0 ? Math.max(INK_W_MIN, outlineW * INK_W_MUL) : 0;
    const anim = drawAnim;
    const paintInkW = anim ? 0 : outlineW;
    const inkWanted = outlineW > 0 || Boolean(anim);
    const pencilWanted = !dark ? (look.pencil || 0) : 0;
    const useOffscreen = pencilWanted > 0.001 && owner?.createElement;

    let pCtx = realCtx;
    if (useOffscreen) {
      offCv ??= owner.createElement('canvas');
      if (offCv.width !== dw || offCv.height !== dh) {
        offCv.width = dw; offCv.height = dh; lastOffRect = null;
      }
      pCtx = offCv.getContext('2d');
      pCtx.setTransform(1, 0, 0, 1, 0, 0);
      if (lastOffRect) pCtx.clearRect(lastOffRect[0], lastOffRect[1], lastOffRect[2], lastOffRect[3]);
      else pCtx.clearRect(0, 0, dw, dh);
      pCtx.setTransform(ratio, 0, 0, ratio, 0, 0);
    }

    const prims = [];
    const inkCurves = [];

    // 1. Collect visible non-protein / small-molecule atoms, bonds, and 3D force arrows.
    for (const d of dots) {
      if (!d) continue;
      prims.push({kind: 'atom', ...d, color: atomColor(d.i), z: d.depth, id: 100000 + d.i, dim: Boolean(protonRole && protonRole[d.i] === 1)});
    }
    for (const a of forceArrows) prims.push(a);
    const activeBonds = isBackboneDrawn() && elements.length > LARGE_ATOM_LIMIT ? topology : links;
    let bondSeq = 200000;
    for (const [i, j] of activeBonds) {
      const a = dots[i], b = dots[j];
      if (!a || !b) continue;
      if (cell && elements.length > LARGE_ATOM_LIMIT) {
        const pi = sketch[i], pj = sketch[j];
        const dx = pi[0] - pj[0], dy = pi[1] - pj[1], dz = pi[2] - pj[2];
        if (dx * dx + dy * dy + dz * dz > 12.25) continue;
      }
      const dim = Boolean(protonRole && protonRole[i] === 1 && protonRole[j] === 1);
      const mx = (a.x + b.x) * 0.5, my = (a.y + b.y) * 0.5, mz = (a.z + b.z) * 0.5;
      const rw = rodWidth[lookKey] ?? rodWidth.illustrative;
      for (const end of [a, b]) {
        prims.push({
          kind: 'bond',
          endX: end.x, endY: end.y, endR: end.r, mx, my,
          p0: [end.x, end.y, end.z, end.pe],
          p1: [mx, my, mz, (a.pe + b.pe) * 0.5],
          width: end.f * rw,
          color: atomColor(end.i),
          z: end.z + (mz - end.z) * 0.62,
          u: end.u,
          id: bondSeq++,
          dim,
          atomI: end.i,
        });
      }
    }
    for (const [p, q, i, j] of outside) {
      if (!shown(i) || (j != null && !shown(j))) continue;
      const a = project(p), b = project(q), d = dots[i];
      if (!a || !b) continue;
      const atAtom = d && Math.hypot(a[0] - d.x, a[1] - d.y) < 0.75;
      const rw = rodWidth[lookKey] ?? rodWidth.illustrative;
      prims.push({
        kind: 'bond',
        endX: a[0], endY: a[1], endR: atAtom ? d.r : 0, mx: b[0], my: b[1],
        p0: a, p1: b,
        width: a[3] * size * rw,
        color: atomColor(i),
        z: (a[2] + b[2]) * 0.5,
        u: chainLayout.drawU[i] ?? 0,
        id: bondSeq++,
        dim: Boolean(protonRole && protonRole[i] === 1 && (j == null || protonRole[j] === 1)),
        atomI: i,
      });
    }

    // 2. Build & project continuous profiled ribbon intervals + quarter/sign-fold pieces + silhouette curves.
    if (hasCartoon() && isBackboneMode(mode)) {
      if (hasProteinCartoon()) ensureSecondary();
      const ssMode = ssePaletteName();
      const cacheKey = `${lookKey}|${effectivePolymerColorMode()}|${codes || ''}|${nucleic?.residues || 0}`;
      if (!cartoonCache || cartoonCacheKey !== cacheKey) {
        cartoonCache = [
          ...(hasProteinCartoon() ? buildPy2dCartoonChains(protein, sketch, codes, lookKey, residueColor, ssMode, chainURange) : []),
          ...(hasNucleicCartoon() ? buildPy2dNucleicChains(nucleic, sketch, lookKey, nucleicColor, nucleicURange) : []),
        ];
        cartoonCacheKey = cacheKey;
      }

      for (const intervals of cartoonCache) {
        for (const iv of intervals) {
          const stList = iv.stations;
          const ns = stList.length;
          const Lp = new Array(ns), Lm = new Array(ns), Rp = new Array(ns), Rm = new Array(ns);
          const oN = new Float64Array(ns), oB = new Float64Array(ns), oT = new Float64Array(ns);
          const oK = new Float64Array(ns), oLb = new Float64Array(ns), oLn = new Float64Array(ns);
          let ok = true;

          for (let k = 0; k < ns; k++) {
            const st = stList[k];
            const q0 = turn(camera, st.pos);
            const nV = turn(camera, st.nVec);
            const bV = turn(camera, st.bVec);
            const tV = turn(camera, st.tVec);
            const wx = nV[0] * st.hw, wy = nV[1] * st.hw, wz = nV[2] * st.hw;
            const bx = bV[0] * st.ht, by = bV[1] * st.ht, bz = bV[2] * st.ht;
            const c0 = projectCam([q0[0] + wx + bx, q0[1] + wy + by, q0[2] + wz + bz]);
            const c1 = projectCam([q0[0] + wx - bx, q0[1] + wy - by, q0[2] + wz - bz]);
            const c2 = projectCam([q0[0] - wx + bx, q0[1] - wy + by, q0[2] - wz + bz]);
            const c3 = projectCam([q0[0] - wx - bx, q0[1] - wy - by, q0[2] - wz - bz]);
            if (!c0 || !c1 || !c2 || !c3) { ok = false; break; }
            Lp[k] = c0; Lm[k] = c1; Rp[k] = c2; Rm[k] = c3;

            const vx = -q0[0], vy = -q0[1], vz = focal - q0[2];
            const vm = len3(vx, vy, vz) || 1;
            const evx = vx / vm, evy = vy / vm, evz = vz / vm;
            oN[k] = nV[0] * evx + nV[1] * evy + nV[2] * evz;
            oB[k] = bV[0] * evx + bV[1] * evy + bV[2] * evz;
            oT[k] = tV[0] * evx + tV[1] * evy + tV[2] * evz;
            oK[k] = st.oK;
            oLb[k] = inner(bV, LIGHT);
            oLn[k] = inner(nV, LIGHT);
          }
          if (!ok) continue;

          const nsub = ns - 1;
          const q1 = Math.max(1, Math.floor(nsub / 4));
          const q2c = Math.max(q1 + 1, Math.floor(nsub / 2));
          const q3 = Math.max(q2c + 1, Math.floor((3 * nsub) / 4));
          const cutSet = nsub < 4 ? [0, Math.max(1, Math.floor(nsub / 2)), nsub] : [0, q1, q2c, q3, nsub];
          for (let k = 1; k < nsub; k++) {
            if ((oB[k - 1] < 0) !== (oB[k] < 0) || (oN[k - 1] < 0) !== (oN[k] < 0)) cutSet.push(k);
          }
          if (iv.seamIdx > 0) cutSet.push(iv.seamIdx);
          let midCut = -1, bestD = Infinity;
          for (let ci = 0; ci < cutSet.length; ci++) {
            const c = cutSet[ci];
            if (c <= 0 || c >= nsub) continue;
            const d = Math.abs(c - nsub / 2);
            if (d < bestD) { bestD = d; midCut = c; }
          }
          if (midCut < 0) { midCut = Math.max(1, Math.min(nsub - 1, Math.round(nsub / 2))); cutSet.push(midCut); }
          cutSet.sort((a, b) => a - b);

          for (let ci = 0; ci + 1 < cutSet.length; ci++) {
            const a0 = cutSet[ci], e0 = cutSet[ci + 1];
            if (e0 <= a0) continue;
            let zSeg = 0;
            for (let k = a0; k <= e0; k++) zSeg += (Lp[k][2] + Lm[k][2] + Rp[k][2] + Rm[k][2]) * 0.25;
            const zSort = zSeg / (e0 - a0 + 1);
            const far = a0 >= midCut;
            const uMid = iv.u0 + (iv.u1 - iv.u0) * ((a0 + e0) * 0.5 / Math.max(1, nsub));
            prims.push({
              kind: 'rib',
              ss: iv.ssCls,
              arrow: iv.arrowHead,
              c: far ? iv.colFar : iv.col,
              Lp: Lp.slice(a0, e0 + 1),
              Lm: Lm.slice(a0, e0 + 1),
              Rp: Rp.slice(a0, e0 + 1),
              Rm: Rm.slice(a0, e0 + 1),
              oN: oN.subarray(a0, e0 + 1),
              oB: oB.subarray(a0, e0 + 1),
              oT: oT.subarray(a0, e0 + 1),
              oK: oK.subarray(a0, e0 + 1),
              oLb: oLb.subarray(a0, e0 + 1),
              oLn: oLn.subarray(a0, e0 + 1),
              capStart: iv.capStart && a0 === 0,
              capEnd: iv.capEnd && e0 === nsub,
              z: zSort,
              u: uMid,
              gs0: iv.u0 * 1000 + ci,
            });
          }

          if (inkWanted) {
            emitSlabInk(inkCurves, Lp, Lm, Rp, Rm, oN, oB, oK, iv.col, iv.colFar, midCut, iv.u0, iv.u1, iv.squareLoop || !rich);
          }
        }
      }
    }

    // 3. Collect H-bond & proton-tracking primitives and sort back-to-front by centroid z.
    if (!anim) {
      for (const hb of buildHBondSegments(project, dark, protonRole)) prims.push(hb);
      for (const pp of protonBackPrims) prims.push(pp);
    }
    prims.sort((a, b) => a.z - b.z);
    pCtx.lineJoin = 'round';

    const animWash = anim ? anim.wash : 1;
    const sketchMax = anim ? anim.sketch : 0;
    const sketching = Boolean(anim && anim.sketch > 0);
    const sketchCss = dark ? SKETCH_ON_BLACK : SKETCH_ON_WHITE;

    // the closed outline through points, added to the current path
    const outline = points => {
      pCtx.moveTo(points[0][0], points[0][1]);
      for (let i = 1; i < points.length; i++) pCtx.lineTo(points[i][0], points[i][1]);
      pCtx.closePath();
    };

    // Optional watercolour bleed during hand-drawn Draw animation (src/cartoon/paint2d.js L475-496).
    if (anim && animWash > 0) {
      pCtx.save();
      pCtx.translate(WASH_OFF_X * 2 + WASH_BLEED_PX * 0.4, WASH_OFF_Y * 2 + WASH_BLEED_PX);
      pCtx.globalAlpha = WASH_BLEED_ALPHA;
      for (const g of prims) {
        if (g.u > animWash || (wobble(g.gs0 ?? g.id ?? 0, 3.7) + 0.5) >= WASH_SMEAR_FRAC) continue;
        if (g.kind === 'rib' && g.Lp.length >= 2) {
          pCtx.fillStyle = css(g.c);
          pCtx.beginPath();
          outline([...g.Lp, ...g.Rp.slice().reverse()]);
          pCtx.fill();
        }
      }
      pCtx.restore();
    }
    if (anim) {
      pCtx.save();
      pCtx.translate(WASH_OFF_X, WASH_OFF_Y);
    }

    const faceTone = (b, isTop) => {
      if (look.shade <= 0.001) return 1;
      const a = isTop ? b : -b;
      return soft(0.72 + 0.28 * clamp01(a / 0.4));
    };
    const faceLum = (lb, k, isTop, a, t, innerMul = 1) => {
      const nL = isTop ? lb : -lb;
      const innerVal = isTop ? k : -k;
      let q = LIGHT_AMB + LIGHT_DIFF * Math.max(0, nL);
      const shadowF = innerVal > 0 ? 1 - INNER_SHADE * innerMul * Math.min(1, innerVal) : 1;
      q *= shadowF;
      const wConv = Math.min(1, Math.max(0, a) / 0.35) * Math.min(1, Math.max(0, (1 - Math.abs(t)) / 0.3));
      const base = soft(LUM_NEUTRAL + (q - LUM_NEUTRAL) * wConv);
      const knee = rich ? RICH_HI_KNEE : HI_KNEE;
      if (hiGain > 0 && nL > knee) {
        return base + LIGHT_HI * hiGain * ((nL - knee) / (1 - knee)) * wConv * shadowF;
      }
      return base;
    };

    // a filled outline, its own colour stroked over the seams with its neighbours
    const fillSeamless = (style, points) => {
      pCtx.fillStyle = pCtx.strokeStyle = style;
      pCtx.lineWidth = 1;
      pCtx.lineJoin = 'round';
      pCtx.beginPath();
      outline(points);
      pCtx.fill();
      pCtx.stroke();
    };

    // 4. Paint opaque surfaces back-to-front (src/cartoon/paint2d.js L510-1554).
    for (const g of prims) {
      if (anim && (animWash <= 0 || g.u > animWash)) continue;

      if (g.kind === 'arrow') {
        if (!anim) drawForceArrow(pCtx, g, dark);
        continue;
      }
      if (g.kind === 'hbond') {
        const hbAlpha = depthSlab ? depthSlab.slabAlpha(g.z) : 1;
        if (hbAlpha < 0.08) continue;
        if (hbAlpha < 0.99) { pCtx.save(); pCtx.globalAlpha = hbAlpha; drawHBondSegment(pCtx, g, dark); pCtx.restore(); }
        else drawHBondSegment(pCtx, g, dark);
        continue;
      }
      if (g.kind?.startsWith('proton-')) {
        drawProtonPrimitive(pCtx, g, dark);
        continue;
      }

      if (g.kind === 'atom') {
        const sz = g.r > 12 ? 128 : 64;
        const sa = !anim && depthSlab ? depthSlab.slabAlpha(g.z, g.i) : 1;
        const a = (g.dim ? dimAlpha : 1) * sa;
        if (a < 0.06) continue;
        if (a < 0.99) pCtx.globalAlpha = a;
        pCtx.drawImage(py2dAtomSprite(owner, g.color, lookKey, !anim, dark, sz), g.x - g.r, g.y - g.r, g.r * 2, g.r * 2);
        if (a < 0.99) pCtx.globalAlpha = 1;
        if (!anim && (g.i === picked || (g.i === hover && sa >= 0.35))) {
          const ringA = g.i === picked ? 1 : sa;
          if (ringA < 0.99) pCtx.globalAlpha = ringA;
          pCtx.beginPath(); pCtx.arc(g.x, g.y, g.r + 3.2, 0, Math.PI * 2);
          pCtx.strokeStyle = g.i === picked ? 'rgb(255, 190, 0)' : (dark ? 'rgba(238,238,244,0.75)' : 'rgba(40,42,55,0.55)');
          pCtx.lineWidth = g.i === picked ? 2.2 : 1.2;
          pCtx.stroke();
          if (ringA < 0.99) pCtx.globalAlpha = 1;
        }
        continue;
      }

      if (g.kind === 'bond') {
        const a = (g.dim ? dimAlpha : 1) * (!anim && depthSlab ? depthSlab.slabAlpha(g.z, g.atomI ?? null) : 1);
        if (a < 0.06) continue;
        if (a < 0.99) pCtx.globalAlpha = a;
        py2dHalfBond(pCtx, g, look, dark, zoomW, anim ? 'fill' : 'both', null);
        if (a < 0.99) pCtx.globalAlpha = 1;
        continue;
      }

      if (g.kind === 'rib') {
        const ribAlpha = !anim && depthSlab ? depthSlab.slabAlpha(g.z) : 1;
        if (ribAlpha < 0.06) continue;
        if (ribAlpha < 0.99) { pCtx.save(); pCtx.globalAlpha = ribAlpha; }
        const {Lp, Lm, Rp, Rm} = g;
        const ns = Lp.length;
        const nSub = Math.max(1, ns - 1);
        const endOf = k => [Lp[k], Lm[k], Rm[k], Rp[k]];
        let bAvg = 0, nAvg = 0, kAvg = 0, lbAvg = 0, tAvg = 0;
        let nMax = -2, nMin = 2, bMax = -2, bMin = 2;
        for (let s = 0; s < ns; s++) {
          if (g.oN[s] > nMax) nMax = g.oN[s];
          if (g.oN[s] < nMin) nMin = g.oN[s];
          if (g.oB[s] > bMax) bMax = g.oB[s];
          if (g.oB[s] < bMin) bMin = g.oB[s];
          kAvg += g.oK[s]; lbAvg += g.oLb[s]; tAvg += g.oT[s];
          if (s + 1 < ns) {
            bAvg += (g.oB[s] + g.oB[s + 1]) * 0.5;
            nAvg += (g.oN[s] + g.oN[s + 1]) * 0.5;
          }
        }
        bAvg /= nSub; nAvg /= nSub;
        kAvg /= ns; lbAvg /= ns; tAvg /= ns;

        const CULL_EPS = 0.12;
        let showL = nMax > -CULL_EPS;
        let showR = nMin < CULL_EPS;
        let showTop = bMax > -CULL_EPS;
        let showBot = bMin < CULL_EPS;

        let flatSlab = true;
        for (let s2 = 0; s2 < ns; s2++) {
          const dx2 = Lp[s2][0] - Lm[s2][0], dy2 = Lp[s2][1] - Lm[s2][1];
          if (dx2 * dx2 + dy2 * dy2 > 0.0625) { flatSlab = false; break; }
        }
        if (flatSlab) {
          showL = false; showR = false;
          let bSum = 0;
          for (let s2 = 0; s2 < ns; s2++) bSum += g.oB[s2];
          showTop = bSum >= 0;
          showBot = !showTop;
        }

        if (paintInkW > 0 && (g.capStart || g.capEnd)) {
          pCtx.strokeStyle = py2dInkColor(g.c, look.outlineTint, dark);
          pCtx.lineWidth = outlineW;
          pCtx.lineCap = 'butt';
          pCtx.lineJoin = 'round';
          pCtx.beginPath();
          if (g.capStart) outline(endOf(0));
          if (g.capEnd) outline(endOf(ns - 1));
          pCtx.stroke();
        }

        const capCol = py2dShade(rich && g.ss === 'E' ? SHEET_EDGE_RGB : g.c, 1, edgeTone, soft(LUM_NEUTRAL), paperRGB);
        const showCapStart = !flatSlab && g.capStart && g.oT[0] < CULL_EPS;
        const showCapEnd = !flatSlab && g.capEnd && g.oT[ns - 1] > -CULL_EPS;

        const paintCap = k => { pCtx.fillStyle = capCol; pCtx.beginPath(); outline(endOf(k)); pCtx.fill(); };
        for (const k of [0, ns - 1]) if (!flatSlab && Math.abs(g.oT[k]) > 0.85) paintCap(k);

        // The strip between rails A and B: one colour, or with a gradient per step where its tone changes.
        const strip = (A, B, color, tone) => fillSeamless(py2dShade(color, 1, ...tone, paperRGB), [...A, ...B.slice().reverse()]);
        const gradedStrip = (A, B, color, toneAt, skip) => {
          let next = toneAt(0);
          for (let s = 0; s + 1 < ns; s++) {
            const [t0, l0] = next;
            next = toneAt(s + 1);
            if (skip && skip(s)) continue;
            const [t1, l1] = next;
            let style = null;
            if (Math.abs(t0 * l0 - t1 * l1) * 255 > 3) {
              const x0 = (A[s][0] + B[s][0]) * 0.5, y0 = (A[s][1] + B[s][1]) * 0.5;
              const x1 = (A[s + 1][0] + B[s + 1][0]) * 0.5, y1 = (A[s + 1][1] + B[s + 1][1]) * 0.5;
              if ((x1 - x0) * (x1 - x0) + (y1 - y0) * (y1 - y0) >= 1) {
                style = pCtx.createLinearGradient(x0, y0, x1, y1);
                style.addColorStop(0, py2dShade(color, 1, t0, l0, paperRGB));
                style.addColorStop(1, py2dShade(color, 1, t1, l1, paperRGB));
              }
            }
            fillSeamless(style ?? py2dShade(color, 1, (t0 + t1) * 0.5, (l0 + l1) * 0.5, paperRGB), [A[s], A[s + 1], B[s + 1], B[s]]);
          }
        };

        const paintFace = isTop => {
          const A = isTop ? Lp : Lm, B = isTop ? Rp : Rm;
          const inward = (isTop ? kAvg : -kAvg) > 0;
          const kDec = richTintAmount(kAvg);
          let fc = g.c;
          if (inward && kDec > 0 && rich && isHelix(g.ss)) {
            fc = tintWhite(g.c, RICH_INNER_TINT * kDec);
          }
          const iMul = fc === g.c ? 1 : 1 - (1 - BACK_INNER_SHADE) * kDec;

          if (cel) {
            const tv = quantize(faceTone(bAvg, isTop), edgeTone, 1);
            const lv = quantize(
              faceLum(lbAvg, kAvg, isTop, isTop ? bAvg : -bAvg, tAvg, iMul),
              soft(LIGHT_AMB * (1 - INNER_SHADE * Math.max(0, iMul))),
              soft(1 + INNER_SHADE * Math.max(0, -iMul)) + LIGHT_HI * hiGain,
            );
            strip(A, B, fc, [tv, lv]);
          } else {
            gradedStrip(A, B, fc, s => [
              faceTone(g.oB[s], isTop),
              faceLum(g.oLb[s], g.oK[s], isTop, isTop ? g.oB[s] : -g.oB[s], g.oT[s], iMul),
            ]);
          }
        };

        const paintSide = (A, B, outward, cullWind = false) => {
          const gc = rich && g.ss === 'E' ? SHEET_EDGE_RGB : g.c;
          const isPos = outward > 0;
          if (cel) {
            const mean = values => values.reduce((sum, v) => sum + v, 0) / ns;
            const nA = mean(g.oN);
            const lv = quantize(faceLum(mean(g.oLn), 0, isPos, isPos ? nA : -nA, mean(g.oT)), soft(LIGHT_AMB), soft(1) + LIGHT_HI * hiGain);
            strip(A, B, gc, [edgeTone, lv]);
          } else {
            // an arrowhead's sides show only where they face the viewer
            const facing = (p, q, r) => ((q[0] - p[0]) * (r[1] - p[1]) - (r[0] - p[0]) * (q[1] - p[1])) * outward < 0;
            gradedStrip(A, B, gc, s => [edgeTone, faceLum(g.oLn[s], 0, isPos, isPos ? g.oN[s] : -g.oN[s], g.oT[s])],
              cullWind && (s => !facing(A[s], A[s + 1], B[s + 1]) && !facing(A[s], B[s + 1], B[s])));
          }
        };

        const surfaces = [];
        if (showTop) surfaces.push([bAvg, () => paintFace(true)]);
        if (showBot) surfaces.push([-bAvg, () => paintFace(false)]);
        const windSides = g.arrow && !flatSlab;
        if (showL || windSides) surfaces.push([nAvg, () => paintSide(Lp, Lm, 1, windSides)]);
        if (showR || windSides) surfaces.push([-nAvg, () => paintSide(Rp, Rm, -1, windSides)]);
        if (showCapStart) surfaces.push([-g.oT[0], () => paintCap(0)]);
        if (showCapEnd) surfaces.push([g.oT[ns - 1], () => paintCap(ns - 1)]);
        surfaces.sort((s1, s2) => s1[0] - s2[0]);
        for (const s of surfaces) s[1]();
        if (ribAlpha < 0.99) pCtx.restore();
      }
    }
    if (anim) pCtx.restore();

    // 5. CAD-style exact vector Hidden-Line Silhouette Ink Pass (src/cartoon/paint2d.js L1570-2335).
    if (inkWanted && inkCurves.length) {
      let occN = 0;
      for (const g of prims) {
        if (g.kind === 'rib') occN += 4 * Math.max(0, g.Lp.length - 1) + (g.capStart ? 1 : 0) + (g.capEnd ? 1 : 0);
        else if (g.kind === 'atom' || g.kind === 'bond') occN++;
      }
      const CELL = Math.max(4, Math.min(24, Math.round(Math.sqrt((w * h * 3) / Math.max(1, occN))) || 24));
      const gw = Math.max(1, Math.ceil(w / CELL)), gh = Math.max(1, Math.ceil(h / CELL));
      const gridLen = gw * gh;
      if (occGrid.length < gridLen) occGrid = new Array(gridLen);
      for (let k = 0; k < gridLen; k++) if (occGrid[k]) occGrid[k].length = 0;
      let poolUsed = 0;
      const allocOcc = () => {
        let o = occPool[poolUsed++];
        if (!o) {
          o = {isSeg: false, q0: null, q1: null, q2: null, q3: null, r: 0, x0: 0, y0: 0, x1: 0, y1: 0, zM: 0};
          occPool[poolUsed - 1] = o;
        }
        return o;
      };
      const invCell = 1 / CELL;
      const addToGrid = (o, x0, y0, x1, y1) => {
        const c0 = Math.max(0, Math.floor(x0 * invCell)), r0 = Math.max(0, Math.floor(y0 * invCell));
        const c1 = Math.min(gw - 1, Math.floor(x1 * invCell)), r1 = Math.min(gh - 1, Math.floor(y1 * invCell));
        for (let r = r0; r <= r1; r++) {
          const rowOff = r * gw;
          for (let c = c0; c <= c1; c++) (occGrid[rowOff + c] ||= []).push(o);
        }
      };
      const addQuad4 = (q0, q1, q2, q3) => {
        const x0 = Math.min(q0[0], q1[0], q2[0], q3[0]), x1 = Math.max(q0[0], q1[0], q2[0], q3[0]);
        const y0 = Math.min(q0[1], q1[1], q2[1], q3[1]), y1 = Math.max(q0[1], q1[1], q2[1], q3[1]);
        const zM = Math.max(q0[2], q1[2], q2[2], q3[2]);
        const o = allocOcc();
        o.isSeg = false; o.q0 = q0; o.q1 = q1; o.q2 = q2; o.q3 = q3;
        o.x0 = x0; o.y0 = y0; o.x1 = x1; o.y1 = y1; o.zM = zM;
        addToGrid(o, x0, y0, x1, y1);
      };
      const addCapsule = (a, b, rr) => {
        if (rr <= 0.5) return;
        const x0 = Math.min(a[0], b[0]) - rr, y0 = Math.min(a[1], b[1]) - rr;
        const x1 = Math.max(a[0], b[0]) + rr, y1 = Math.max(a[1], b[1]) + rr;
        const o = allocOcc();
        o.isSeg = true; o.q0 = a; o.q1 = b; o.r = rr;
        o.x0 = x0; o.y0 = y0; o.x1 = x1; o.y1 = y1; o.zM = Math.max(a[2], b[2]);
        addToGrid(o, x0, y0, x1, y1);
      };

      const reached = Math.max(animWash > 0 ? animWash : -1, sketchMax);
      for (const g of prims) {
        if (anim && g.u > reached) continue;
        if (!anim && depthSlab && depthSlab.nearAlpha(g.z) < 0.45) continue;
        if (g.kind === 'rib') {
          const nsO = g.Lp.length;
          if (g.capStart) addQuad4(g.Lp[0], g.Lm[0], g.Rm[0], g.Rp[0]);
          if (g.capEnd) addQuad4(g.Lp[nsO - 1], g.Lm[nsO - 1], g.Rm[nsO - 1], g.Rp[nsO - 1]);
          for (const [A, B] of [[g.Lp, g.Rp], [g.Lm, g.Rm], [g.Lp, g.Lm], [g.Rp, g.Rm]]) {
            for (let s = 0; s + 1 < nsO; s++) addQuad4(A[s], A[s + 1], B[s + 1], B[s]);
          }
        } else if (g.kind === 'atom') {
          if (g.dim) continue;
          const pt = [g.x, g.y, g.z, g.pe];
          addCapsule(pt, pt, Math.max(0, g.r - 0.8));
        } else if (g.kind === 'bond') {
          if (g.dim) continue;
          addCapsule(g.p0, g.p1, Math.max(0, g.width - 0.5));
        }
      }

      for (let k = 0; k < gridLen; k++) {
        const cellList = occGrid[k];
        if (cellList && cellList.length > 1) cellList.sort((a, b) => b.zM - a.zM);
      }

      const EPS_OCC = 0.15;
      const zOf = D => focal - focal / D;
      const triHides = (p0, p1, p2, x, y, z) => {
        const dy12 = p1[1] - p2[1], dx21 = p2[0] - p1[0];
        const d = dy12 * (p0[0] - p2[0]) + dx21 * (p0[1] - p2[1]);
        if (d > -1e-9 && d < 1e-9) return false;
        const dx = x - p2[0], dy = y - p2[1], invD = 1 / d;
        const w0 = (dy12 * dx + dx21 * dy) * invD;
        if (w0 < 0 || w0 > 1) return false;
        const w1 = ((p2[1] - p0[1]) * dx + (p0[0] - p2[0]) * dy) * invD;
        if (w1 < 0 || w0 + w1 > 1) return false;
        const w2 = 1 - w0 - w1;
        const zo = focal - focal / (w0 * p0[3] + w1 * p1[3] + w2 * p2[3]);
        return zo > z + EPS_OCC;
      };
      const hidden = (x, y, z) => {
        const c = Math.floor(x * invCell), r = Math.floor(y * invCell);
        if (c < 0 || r < 0 || c >= gw || r >= gh) return false;
        const list = occGrid[r * gw + c];
        if (!list) return false;
        const zCut = z + EPS_OCC;
        for (let i = 0; i < list.length; i++) {
          const o = list[i];
          if (o.zM <= zCut) break;
          if (x < o.x0 || x > o.x1 || y < o.y0 || y > o.y1) continue;
          if (!o.isSeg) {
            if (triHides(o.q0, o.q1, o.q2, x, y, z)) return true;
            if (o.q3 !== o.q0 && triHides(o.q0, o.q2, o.q3, x, y, z)) return true;
          } else {
            const a = o.q0, b = o.q1, dx = b[0] - a[0], dy = b[1] - a[1];
            const L2 = dx * dx + dy * dy;
            const t = L2 > 1e-9 ? clamp01(((x - a[0]) * dx + (y - a[1]) * dy) / L2) : 0;
            const ex = a[0] + t * dx - x, ey = a[1] + t * dy - y;
            if (ex * ex + ey * ey < o.r * o.r) {
              if (zOf(a[3] + t * (b[3] - a[3])) > zCut) return true;
            }
          }
        }
        return false;
      };

      const inkGroups = new Map();
      const sketchSegs = [];
      let mids = new Uint8Array(64);
      for (const cv of inkCurves) {
        const pts = cv.pts, vis = cv.vis, nSeg = vis.length;
        if (nSeg > mids.length) mids = new Uint8Array(nSeg);
        for (let s = 0; s < nSeg; s++) {
          if (!vis[s]) { mids[s] = 0; continue; }
          const mx = (pts[s][0] + pts[s + 1][0]) * 0.5, my = (pts[s][1] + pts[s + 1][1]) * 0.5;
          const mz = zOf((pts[s][3] + pts[s + 1][3]) * 0.5);
          mids[s] = hidden(mx, my, mz) ? 1 : 0;
        }
        const okAt = s => vis[s] && !mids[s];
        for (let s = 0; s < nSeg; s++) {
          let visible = Boolean(okAt(s));
          if (visible && (s === 0 || !okAt(s - 1) || s + 1 >= nSeg || !okAt(s + 1))) {
            if (hidden(pts[s][0], pts[s][1], pts[s][2]) || hidden(pts[s + 1][0], pts[s + 1][1], pts[s + 1][2])) visible = false;
          }
          if (!visible) continue;
          const uSeg = cv.u0 + (cv.u1 - cv.u0) * ((s + 0.5) / Math.max(1, nSeg));
          if (sketching && uSeg <= sketchMax) {
            sketchSegs.push(pts[s][0], pts[s][1], pts[s + 1][0], pts[s + 1][1], uSeg, cv.id, s);
          }
          if (!anim && outlineW > 0) {
            const segCol = s >= cv.midStation ? cv.colFar : cv.col;
            const strokeCss = py2dInkColor(segCol, look.outlineTint, dark);
            let aBucket = 1;
            if (depthSlab) {
              const midZ = (pts[s][2] + pts[s + 1][2]) * 0.5;
              if (depthSlab.nearAlpha(midZ) < 0.45) continue;
              const sa = depthSlab.slabAlpha(midZ);
              if (sa < 0.14) continue;
              aBucket = sa >= 0.85 ? 1 : (sa >= 0.58 ? 0.72 : (sa >= 0.34 ? 0.44 : 0.22));
            }
            const key = aBucket === 1 ? strokeCss : strokeCss + '|' + aBucket;
            let grp = inkGroups.get(key);
            if (!grp) { grp = { strokeCss, alpha: aBucket, coords: [] }; inkGroups.set(key, grp); }
            grp.coords.push(pts[s][0], pts[s][1], pts[s + 1][0], pts[s + 1][1]);
          }
        }
      }

      if (!anim && outlineW > 0) {
        pCtx.lineWidth = inkW;
        pCtx.lineCap = 'round';
        pCtx.lineJoin = 'round';
        for (const grp of inkGroups.values()) {
          if (grp.alpha < 0.99) { pCtx.save(); pCtx.globalAlpha = grp.alpha; }
          pCtx.strokeStyle = grp.strokeCss;
          pCtx.beginPath();
          const segCoords = grp.coords;
          for (let k = 0; k < segCoords.length; k += 4) {
            pCtx.moveTo(segCoords[k], segCoords[k + 1]);
            pCtx.lineTo(segCoords[k + 2], segCoords[k + 3]);
          }
          pCtx.stroke();
          if (grp.alpha < 0.99) pCtx.restore();
        }
      }

      // Graphite pencil under-drawing during Draw animation (src/cartoon/paint2d.js L2295-2334).
      if (sketching) {
        for (const g of prims) {
          if (g.u > sketchMax || g.dim) continue;
          if (g.kind === 'bond') {
            const dx = g.mx - g.endX, dy = g.my - g.endY, dl = Math.hypot(dx, dy);
            if (dl > g.endR * 0.75) {
              const ux = dx / dl, uy = dy / dl, nx = -uy * g.width, ny = ux * g.width;
              const ax = g.endX + ux * g.endR * 0.8, ay = g.endY + uy * g.endR * 0.8;
              sketchSegs.push(ax - nx, ay - ny, g.mx - nx, g.my - ny, g.u, g.id, 0);
              sketchSegs.push(ax + nx, ay + ny, g.mx + nx, g.my + ny, g.u, g.id + 17, 1);
            }
          } else if (g.kind === 'atom') {
            const segs = 10;
            for (let s = 0; s < segs; s++) {
              const a0 = (2 * Math.PI * s) / segs, a1 = (2 * Math.PI * (s + 1)) / segs;
              sketchSegs.push(
                g.x + Math.cos(a0) * g.r * 0.95, g.y + Math.sin(a0) * g.r * 0.95,
                g.x + Math.cos(a1) * g.r * 0.95, g.y + Math.sin(a1) * g.r * 0.95,
                g.u, g.id, s,
              );
            }
          }
        }
        if (sketchSegs.length) {
          pCtx.save();
          pCtx.strokeStyle = sketchCss;
          pCtx.lineCap = 'round';
          pCtx.lineJoin = 'round';
          pCtx.lineWidth = SKETCH_PX;
          for (const [isBehind, alphaMul] of [[true, SKETCH_UNDER], [false, 1.0]]) {
            pCtx.globalAlpha = SKETCH_ALPHA * alphaMul;
            pCtx.beginPath();
            for (let k = 0; k < sketchSegs.length; k += 7) {
              const u = sketchSegs[k + 4];
              if ((u <= animWash) !== isBehind) continue;
              const id = sketchSegs[k + 5], st = sketchSegs[k + 6];
              pCtx.moveTo(sketchSegs[k] + SKETCH_WOBBLE_PX * wobble(st, id), sketchSegs[k + 1] + SKETCH_WOBBLE_PX * wobble(id, st));
              pCtx.lineTo(sketchSegs[k + 2] + SKETCH_WOBBLE_PX * wobble(st + 1, id), sketchSegs[k + 3] + SKETCH_WOBBLE_PX * wobble(id, st + 1));
            }
            pCtx.stroke();
          }
          pCtx.restore();
        }
      }
    }

    // 6. Coloured-pencil paper-tooth grain pass (PENCIL_STRENGTH = 0.54, GRAIN_SCALE = 0.4),
    // cropped to the projected molecule's screen AABB to avoid touching empty viewport pixels.
    if (pCtx !== realCtx && offCv) {
      let minX = w, minY = h, maxX = 0, maxY = 0;
      for (const g of prims) {
        if (g.kind === 'atom') {
          if (g.x - g.r < minX) minX = g.x - g.r;
          if (g.x + g.r > maxX) maxX = g.x + g.r;
          if (g.y - g.r < minY) minY = g.y - g.r;
          if (g.y + g.r > maxY) maxY = g.y + g.r;
        } else if (g.kind === 'bond') {
          const padB = Math.max(g.width || 0, g.endR || 0);
          const x0 = Math.min(g.endX, g.mx) - padB, x1 = Math.max(g.endX, g.mx) + padB;
          const y0 = Math.min(g.endY, g.my) - padB, y1 = Math.max(g.endY, g.my) + padB;
          if (x0 < minX) minX = x0; if (x1 > maxX) maxX = x1;
          if (y0 < minY) minY = y0; if (y1 > maxY) maxY = y1;
        } else if (g.kind === 'arrow') {
          const x0 = Math.min(g.x0, g.x1) - 14, x1 = Math.max(g.x0, g.x1) + 14;
          const y0 = Math.min(g.y0, g.y1) - 14, y1 = Math.max(g.y0, g.y1) + 14;
          if (x0 < minX) minX = x0; if (x1 > maxX) maxX = x1;
          if (y0 < minY) minY = y0; if (y1 > maxY) maxY = y1;
        } else if (g.kind === 'hbond') {
          const padH = 28;
          const x0 = Math.min(g.a[0], g.b[0]) - padH, x1 = Math.max(g.a[0], g.b[0]) + padH;
          const y0 = Math.min(g.a[1], g.b[1]) - padH, y1 = Math.max(g.a[1], g.b[1]) + padH;
          if (x0 < minX) minX = x0; if (x1 > maxX) maxX = x1;
          if (y0 < minY) minY = y0; if (y1 > maxY) maxY = y1;
        } else if (g.kind === 'proton-halo') {
          const rH = g.haloR + 4;
          if (g.x - rH < minX) minX = g.x - rH; if (g.x + rH > maxX) maxX = g.x + rH;
          if (g.y - rH < minY) minY = g.y - rH; if (g.y + rH > maxY) maxY = g.y + rH;
        } else if (g.kind === 'proton-bond' || g.kind === 'proton-trail') {
          const padP = 16;
          const x0 = Math.min(g.a[0], g.b[0]) - padP, x1 = Math.max(g.a[0], g.b[0]) + padP;
          const y0 = Math.min(g.a[1], g.b[1]) - padP, y1 = Math.max(g.a[1], g.b[1]) + padP;
          if (x0 < minX) minX = x0; if (x1 > maxX) maxX = x1;
          if (y0 < minY) minY = y0; if (y1 > maxY) maxY = y1;
        } else if (g.kind === 'rib') {
          for (const arr of [g.Lp, g.Lm, g.Rp, g.Rm]) {
            if (!arr) continue;
            for (let s = 0; s < arr.length; s++) {
              const px = arr[s][0], py = arr[s][1];
              if (px < minX) minX = px; if (px > maxX) maxX = px;
              if (py < minY) minY = py; if (py > maxY) maxY = py;
            }
          }
        }
      }
      const padCss = outlineW + (anim ? 14 : 6);
      const rx = Math.max(0, Math.floor((minX - padCss) * ratio));
      const ry = Math.max(0, Math.floor((minY - padCss) * ratio));
      const rx2 = Math.min(dw, Math.ceil((maxX + padCss) * ratio));
      const ry2 = Math.min(dh, Math.ceil((maxY + padCss) * ratio));
      const rw = rx2 - rx, rh = ry2 - ry;
      if (rw > 0 && rh > 0) {
        lastOffRect = [rx, ry, rw, rh];
        const tile = getPaperTile(owner);
        if (tile) {
          grainCv ??= owner.createElement('canvas');
          if (grainCv.width !== dw) grainCv.width = dw;
          if (grainCv.height !== dh) grainCv.height = dh;
          const g2 = grainCv.getContext('2d');
          if (g2) {
            g2.setTransform(1, 0, 0, 1, 0, 0);
            g2.globalCompositeOperation = 'source-over';
            g2.globalAlpha = 1;
            g2.clearRect(rx, ry, rw, rh);
            if (!grainPat || grainPatTile !== tile || grainPatW !== dw || grainPatH !== dh) {
              grainPat = g2.createPattern(tile, 'repeat');
              grainPatTile = tile; grainPatW = dw; grainPatH = dh;
              if (grainPat?.setTransform && typeof DOMMatrix !== 'undefined') {
                try {
                  const cx = dw / 2, cy = dh / 2;
                  grainPat.setTransform(new DOMMatrix([GRAIN_SCALE, 0, 0, GRAIN_SCALE, cx - GRAIN_SCALE * cx, cy - GRAIN_SCALE * cy]));
                } catch {}
              }
            }
            if (grainPat) {
              g2.fillStyle = grainPat;
              g2.fillRect(rx, ry, rw, rh);
              g2.globalCompositeOperation = 'destination-in';
              g2.drawImage(offCv, rx, ry, rw, rh, rx, ry, rw, rh);
              pCtx.save();
              pCtx.setTransform(1, 0, 0, 1, 0, 0);
              pCtx.globalCompositeOperation = 'multiply';
              pCtx.globalAlpha = PENCIL_STRENGTH * pencilWanted;
              pCtx.drawImage(grainCv, rx, ry, rw, rh, rx, ry, rw, rh);
              pCtx.restore();
            }
          }
        }
        realCtx.save();
        realCtx.setTransform(1, 0, 0, 1, 0, 0);
        realCtx.drawImage(offCv, rx, ry, rw, rh, rx, ry, rw, rh);
        realCtx.restore();
      } else {
        lastOffRect = null;
      }
    }
  }

  function boundPadCached() {
    if (padCache === null) padCache = boundPad();
    return padCache;
  }

  // Exact py2Dmol focalLengthFor(stats, ortho = 0.5) perspective (or classic 5.5x extent for 'cartoon').
  function depth() {
    if (depthCache) return depthCache;
    const bounds = cell ? corners : boundPoints(reference);
    const pad = cell ? 0.5 : boundPadCached();
    let maxExtent = 1, sumSq = 0;
    for (const p of bounds) {
      const r2 = p[0] * p[0] + p[1] * p[1] + p[2] * p[2];
      sumSq += r2;
      const r = Math.sqrt(r2) + pad;
      if (r > maxExtent) maxExtent = r;
    }
    if (!cell && sketch.length && sketch !== reference) {
      for (const p of boundPoints(sketch)) {
        const r = Math.sqrt(p[0] * p[0] + p[1] * p[1] + p[2] * p[2]) + pad;
        if (r > maxExtent) maxExtent = r;
      }
    }
    if (drawn() === 'cartoon') return (depthCache = {extent: maxExtent, focal: Math.max(6, maxExtent * 5.5)});
    const stdDev = bounds.length > 0 ? Math.sqrt(sumSq / bounds.length) : 0;
    const baseSize = Math.max(stdDev > 0 ? stdDev * PERSPECTIVE_STD_DEV_MULT : (maxExtent || PERSPECTIVE_DEFAULT_SIZE), maxExtent * 0.55);
    const mult = PERSPECTIVE_MIN_MULT + (PERSPECTIVE_MAX_MULT - PERSPECTIVE_MIN_MULT) * DEFAULT_ORTHO;
    return (depthCache = {extent: maxExtent, focal: Math.max(10, baseSize * mult)});
  }

  function extend(box, points, focal, r = 0) {
    box ??= {left: Infinity, right: -Infinity, bottom: Infinity, top: -Infinity};
    for (const p of points) {
      const [x, y, z] = turn(home, p), f = focal / Math.max(focal * 0.18, focal - z);
      box.left = Math.min(box.left, (x - r) * f); box.right = Math.max(box.right, (x + r) * f);
      box.bottom = Math.min(box.bottom, (y - r) * f); box.top = Math.max(box.top, (y + r) * f);
    }
    return box;
  }
  function fitCovered() {
    if (!covered || cell || !reference.length) return;
    const kept = origin, {focal} = depth();
    const samples = [];
    for (const coords of covered) {
      if (coords.length !== elements.length) continue;
      origin = [0,1,2].map(i => coords.reduce((sum,p) => sum + p[i], 0) / coords.length);
      samples.push(extend(null, boundPoints(coords).map(convert), focal));
    }
    origin = kept;
    if (!samples.length) return;
    const pick = (vals, q) => {
      vals.sort((a, b) => a - b);
      const i = Math.max(0, Math.min(vals.length - 1, Math.round((vals.length - 1) * q)));
      return vals[i];
    };
    const trim = samples.length >= 40 ? 0.05 : 0;
    const next = {
      left: pick(samples.map(b => b.left), trim),
      right: pick(samples.map(b => b.right), 1 - trim),
      bottom: pick(samples.map(b => b.bottom), trim),
      top: pick(samples.map(b => b.top), 1 - trim),
    };
    span = span
      ? {left: Math.min(span.left, next.left), right: Math.max(span.right, next.right), bottom: Math.min(span.bottom, next.bottom), top: Math.max(span.top, next.top)}
      : next;
  }
  function cover(frames) {
    if (cell || !reference.length) return;
    covered = frames;
    fitCovered();
    draw();
  }
  function stopDraw(redraw = false) {
    if (drawRaf) { cancelAnimationFrame(drawRaf); drawRaf = 0; }
    const was = Boolean(drawAnim);
    drawAnim = null;
    if (was) onDrawDone?.();
    if (redraw && was) draw();
  }
  function animateDraw({duration = 2350} = {}) {
    stopDraw(false);
    if (!sketch.length || disposed) return;
    const start = performance.now();
    drawAnim = {sketch: 0.02, wash: 0};
    draw();
    const tick = now => {
      if (disposed || !drawAnim) return;
      const t = clamp01((now - start) / duration);
      drawAnim = {
        sketch: clamp01(t / 0.55),
        wash: clamp01((t - 0.18) / 0.64),
      };
      draw();
      if (t >= 1) {
        drawRaf = 0;
        drawAnim = null;
        onDrawDone?.();
        draw();
      } else {
        drawRaf = requestAnimationFrame(tick);
      }
    };
    drawRaf = requestAnimationFrame(tick);
  }
  function setDrawProgress(sketchT, washT = 0) {
    if (drawRaf) { cancelAnimationFrame(drawRaf); drawRaf = 0; }
    if (sketchT == null) {
      if (drawAnim) { drawAnim = null; draw(); }
      return;
    }
    drawAnim = { sketch: clamp01(sketchT), wash: clamp01(washT) };
    draw();
  }
  function load(nextElements, coords, nextCell = null, {given:isGiven = false, coil:coilRadius = null, solventRange = null} = {}) {
    if (nextElements.length !== coords.length) throw new Error('Expected one position per atom.');
    stopDraw(false);
    cancelTug(false);
    occPool.length = 0; occGrid = [];
    elements = Array.from(nextElements);
    cell = nextCell;
    basis = cell || isGiven || elements.length > LARGE_ATOM_LIMIT ? [[1,0,0],[0,1,0],[0,0,1]] : molecularFrame(elements, coords);
    home = isGiven ? identity : initialCamera;
    coil = coilRadius ?? classicSections.C[0];
    origin = [0,1,2].map(i => coords.reduce((s,p) => s + p[i], 0) / (coords.length || 1));
    if (cell) origin = lattice(cell).cart([0.5, 0.5, 0.5]);
    let initView = null;
    if (cell) {
      if (elements.length <= LARGE_SOLVATED_LIMIT) {
        initView = cellGeometry(cell, coords, elements, bondRadius, true, isCovalentBond);
        topology = initView.links.slice();
        if (initView.outside.length) {
          const n = elements.length;
          const seen = new Set();
          for (let k = 0; k < topology.length; k++) {
            const a = topology[k][0], b = topology[k][1];
            seen.add((a < b ? a : b) * n + (a < b ? b : a));
          }
          for (let k = 0; k < initView.outside.length; k++) {
            const a = initView.outside[k][2], b = initView.outside[k][3];
            if (a == null || b == null || a === b) continue;
            const lo = a < b ? a : b, hi = a < b ? b : a;
            const key = lo * n + hi;
            if (!seen.has(key)) { seen.add(key); topology.push([lo, hi]); }
          }
        }
      } else {
        topology = [];
      }
    } else {
      topology = neighbors(elements, coords);
    }
    protein = topology.length ? findBackbone(elements, topology) : null;
    nucleic = topology.length ? findNucleicBackbone(elements, topology) : null;
    proteinTree = cell && (protein || nucleic) ? buildProteinTree(protein, nucleic, topology, elements.length) : null;
    shiftedBuf = [];
    residueAtomGroups = buildResidueAtomGroups(protein, topology, elements.length);
    physics = { charges: null, hirshfeld: null, forces: null, scale: null };
    customScalar = { values: null, maxAbs: 0.1, diverging: true };
    ghostState = null;
    adsorptionCloud = null;
    modeVectors = null;
    bbAtomMap = null;
    if (protein) {
      bbAtomMap = new Map();
      protein.chains.forEach((chain, chainIdx) => {
        chain.residues.forEach((r, resIdx) => {
          bbAtomMap.set(r.n, {chainIdx, resIdx, kind: 'N'});
          bbAtomMap.set(r.o, {chainIdx, resIdx, kind: 'O'});
        });
      });
    }
    mobilityValues = null; mobilityRange = [0, 1]; atomMobility = null;
    highlightedHBond = null; hbondsCache = []; hbondsDirty = true;
    protonTopo = classifyWaterTopology(elements, coords, cell, { solventRange });
    initialWaterH = null;
    if (protonTopo?.hasWater) {
      const isWO = protonTopo.isWaterO;
      const isWH = protonTopo.isWaterH;
      const protRole = protein?.role;
      const nucRole = nucleic?.role;
      const inProt = proteinTree?.inProtein;
      const isSolute = i => (protRole?.[i] > 0) || (nucRole?.[i] > 0) || Boolean(inProt?.[i]);
      const wH = new Uint8Array(elements.length);
      if (isWH) {
        for (let i = 0; i < elements.length; i++) {
          if (isWH[i] && !isSolute(i)) wH[i] = 1;
        }
      }
      for (let k = 0; k < topology.length; k++) {
        const a = topology[k][0], b = topology[k][1];
        if (isWO[a] && elements[b] === 'H' && !isSolute(b)) wH[b] = 1;
        else if (isWO[b] && elements[a] === 'H' && !isSolute(a)) wH[a] = 1;
      }
      const list = [];
      for (let i = 0; i < elements.length; i++) if (wH[i]) list.push(i);
      if (list.length) initialWaterH = Int32Array.from(list);
    }
    solventRoleCache = null; solventRoleDirty = true; lastDimRole = null;
    liveProtonTracker = null; protonTrajectory = null; protonFrameIdx = -1; protonState = null; protonDirty = true; lastProtonNotifyKey = '';
    cartoonGuides = hasCartoon() ? [
      ...(hasProteinCartoon() ? protein.chains.flatMap(c => [c.head, ...c.residues.map(r => r.ca), c.tail].filter(i => i != null)) : []),
      ...(hasNucleicCartoon() ? nucleic.chains.flatMap(c => c.residues.flatMap(nt => [nt.anchor, nt.nBase, nt.baseHeavy[0]].filter(i => i != null))) : []),
      ...elements.map((_,i) => i).filter(i => polymerRole(i) === 0),
    ] : null;
    const otherSet = new Set(elements.filter((_,i) => !polymerRole(i)));
    pureProtein = hasCartoon() && otherSet.size === 0;
    codes = null; fog = null; given = null; covered = null; tubes = null; reference = [];
    invalidateMetrics();
    if (protein) loadDssp().then(() => { if (!disposed) { fresh = true; cartoonCache = null; tubes = null; draw(); } }).catch(() => {});
    current(coords, false, cell ? ((protein || nucleic) ? null : initView) : (elements.length <= LARGE_ATOM_LIMIT ? topology : null));
    chainLayout = buildChainLayout(elements, sketch, topology, protein, nucleic);
    reference = sketch; span = null; edges = null; invalidateMetrics();
    picked = hover = null; measured = []; dipole = null; panX = 0; panY = 0;
    onMeasure?.(null);
    reset();
    return {
      residues: protein?.residues ?? 0,
      nucleotides: nucleic?.residues ?? 0,
      nucleicBases: nucleic?.baseCounts ?? null,
      nucleicChains: nucleic?.chains.length ?? 0,
      chains: ((protein?.chains.length ?? 0) + (nucleic?.chains.length ?? 0)) || chainLayout.chainCount,
      otherElements: otherSet,
    };
  }
  function positions(coords, vector = null, nextCell = cell, classes = null, keepLinks = false) {
    cell = nextCell; dipole = vector; given = classes;
    if (cell) origin = lattice(cell).cart([0.5, 0.5, 0.5]);
    if (coords.length !== elements.length) throw new Error('The atom count changed between frames.');
    current(coords, keepLinks);
    if (showProtons && protonTopo?.hasWater && !protonTrajectory) ensureProtons(true);
    if (measured.length >= 2) onMeasure?.(computeMeasurement());
    draw();
  }
  async function secondarySeries(frames, frameCells = null) {
    const chain = protein;
    if (!chain) return null;
    await loadDssp();
    if (!cell || !proteinTree?.total) return assignSecondarySeries(chain, frames);
    const { components, uX, uY, uZ } = proteinTree;
    const unwrappedFrames = frames.map((coords, f) => {
      const useCell = frameCells?.[f] ?? cell;
      if (!useCell) return coords;
      const out = coords.slice();
      unwrapProteinInPlace(proteinTree, coords, useCell);
      let off = 0;
      for (let ci = 0; ci < components.length; ci++) {
        const idx = components[ci].idx;
        for (let k = 0; k < idx.length; k++) {
          out[idx[k]] = [uX[off + k], uY[off + k], uZ[off + k]];
        }
        off += idx.length;
      }
      return out;
    });
    return assignSecondarySeries(chain, unwrappedFrames);
  }
  function style(name) {
    if (!ALL_STYLES.includes(name)) return;
    const wasBackbone = isBackboneDrawn(), wasClassicCartoon = drawn() === 'cartoon';
    mode = name;
    cartoonCache = null; tubes = null; fog = null; invalidateMetrics();
    if (isBackboneDrawn() !== wasBackbone || (drawn() === 'cartoon') !== wasClassicCartoon) { span = null; fitCovered(); }
    if (linksDirty && !isBackboneDrawn() && !cell && sketch.length) {
      links = elements.length <= LARGE_ATOM_LIMIT ? neighbors(elements, sketch) : [];
      linksDirty = false;
    }
    edges = null;
    draw();
  }
  function setColorMode(next) {
    if (!['auto','so3lr','pymol','jmol','rainbow','chain','element','charge','hirshfeld','force','rmsf','deltaq','fukui'].includes(next)) return;
    colorMode = next;
    cartoonCache = null; tubes = null;
    draw();
  }
  function setCustomScalar(values, { maxAbs = null, diverging = true } = {}, redraw = true) {
    if (!Array.isArray(values) || !values.length) {
      customScalar = { values: null, maxAbs: 0.1, diverging: true };
    } else {
      let computedMax = 0;
      for (const v of values) if (Number.isFinite(v)) computedMax = Math.max(computedMax, Math.abs(v));
      customScalar = {
        values: values.slice(),
        maxAbs: Number.isFinite(maxAbs) && maxAbs > 0 ? maxAbs : Math.max(0.02, computedMax),
        diverging: diverging !== false,
      };
    }
    if (colorMode === 'deltaq' || colorMode === 'fukui') { cartoonCache = null; tubes = null; }
    if (redraw) draw();
  }
  function setGhostPositions(coords, labelOrOpts = null) {
    if (!coords) {
      if (ghostState) { ghostState = null; draw(); }
      return;
    }
    if (coords === true) {
      ghostState = {
        sketch: sketch.map(p => [p[0], p[1], p[2]]),
        links: (links.length ? links : topology).map(e => [e[0], e[1]]),
        style: 'dashed',
        label: typeof labelOrOpts === 'string' ? labelOrOpts : '',
      };
      scheduleDraw();
      return;
    }
    if (!Array.isArray(coords) || !coords.length) return;
    if (typeof labelOrOpts === 'string') {
      ghostState = {
        coords: coords.map(p => [p[0], p[1], p[2]]),
        links: coords.length === elements.length ? (links.length ? links : topology) : neighbors(elements, coords),
        style: 'conformer',
        label: labelOrOpts,
      };
    } else {
      const opts = labelOrOpts && typeof labelOrOpts === 'object' ? labelOrOpts : {};
      const gLinks = opts.links ?? (coords.length === elements.length ? (links.length ? links : topology) : neighbors(opts.elements ?? elements, coords));
      ghostState = {
        coords: coords.map(p => [p[0], p[1], p[2]]),
        links: gLinks,
        style: opts.label ? 'conformer' : 'dashed',
        label: opts.label || '',
        color: opts.color ?? null,
        alpha: opts.alpha ?? 0.38,
      };
    }
    draw();
  }
  function setAdsorptionCloud(voxels, opts = {}) {
    if (!Array.isArray(voxels) || !voxels.length) {
      adsorptionCloud = null;
    } else {
      adsorptionCloud = { voxels, alpha: opts.alpha ?? null };
    }
    draw();
  }
  function setModeVectors(vecs, opts = {}) {
    if (!Array.isArray(vecs) || !vecs.length) {
      modeVectors = null;
    } else {
      modeVectors = { vecs, color: opts.color ?? null, scale: opts.scale ?? 1.75 };
    }
    draw();
  }
  function setPhysics(next, redraw = true) {
    physics = {
      charges: next?.charges ?? null,
      hirshfeld: next?.hirshfeld ?? null,
      forces: next?.forces ?? null,
      scale: next?.scale ?? null,
    };
    if (['charge', 'hirshfeld', 'force'].includes(colorMode)) {
      cartoonCache = null; tubes = null;
    }
    if (redraw) draw();
  }
  function setShowForces(next) {
    const want = Boolean(next);
    if (showForces === want) return;
    showForces = want;
    draw();
  }
  function setResidueMobility(values, range = null) {
    if (!Array.isArray(values) || !values.length) {
      mobilityValues = null; atomMobility = null; mobilityRange = [0, 1];
      cartoonCache = null; tubes = null; draw(); return;
    }
    mobilityValues = Float64Array.from(values);
    let lo = Infinity, hi = -Infinity;
    for (let i = 0; i < mobilityValues.length; i++) {
      const v = mobilityValues[i];
      if (Number.isFinite(v)) { if (v < lo) lo = v; if (v > hi) hi = v; }
    }
    if (Array.isArray(range) && range.length === 2 && range[1] > range[0]) {
      mobilityRange = [range[0], range[1]];
    } else if (Number.isFinite(lo) && Number.isFinite(hi)) {
      mobilityRange = hi - lo > 0.04 ? [lo, hi] : [0, Math.max(0.5, hi)];
    } else {
      mobilityRange = [0, 1];
    }
    atomMobility = new Float64Array(elements.length).fill(NaN);
    if (residueAtomGroups) {
      let off = 0;
      for (const cg of residueAtomGroups) {
        for (const atoms of cg) {
          const val = mobilityValues[off++];
          if (!Number.isFinite(val)) continue;
          for (const a of atoms) atomMobility[a] = val;
        }
      }
    }
    cartoonCache = null; tubes = null;
    draw();
  }
  function setShowHBonds(next) {
    const want = Boolean(next);
    if (showHBonds === want) return;
    showHBonds = want;
    hbondsDirty = true;
    if (!showHBonds) onHBonds?.(0);
    draw();
  }
  function setHighlightedHBond(pair) {
    highlightedHBond = Array.isArray(pair) && pair.length === 2 ? [pair[0], pair[1]] : null;
    hbondsDirty = true;
    draw();
  }
  function setMeasuredAtoms(indices) {
    const valid = Array.isArray(indices)
      ? indices.filter(i => Number.isInteger(i) && i >= 0 && i < sketch.length)
      : [];
    measured = valid.slice(0, 4);
    picked = measured.length === 1 ? measured[0] : null;
    onSelect?.(picked);
    onMeasure?.(computeMeasurement());
    draw();
  }
  function hasHBondPotential() {
    let hasH = false, daCount = 0;
    for (let i = 0; i < elements.length; i++) {
      if (elements[i] === 'H') hasH = true;
      else if (HBOND_ELS.has(elements[i])) daCount++;
      if (hasH && daCount >= 2) return true;
    }
    return false;
  }
  function hasProtonWater() {
    return Boolean(protonTopo?.hasWater);
  }
  function hasProtonDefects() {
    if (!protonTopo?.hasWater || !sketch.length) return false;
    if (protonTrajectory && (protonTrajectory.totalHops > 0 || protonTrajectory.tracks?.length > 0)) return true;
    const det = detectProtonDefects(elements, sketch, cell, protonTopo);
    return det.nH3O > 0 || det.nOH > 0;
  }
  function setShowProtons(next) {
    const want = Boolean(next);
    if (showProtons === want) {
      if (want) { lastProtonNotifyKey = ''; ensureProtons(false); notifyProtons(); }
      return;
    }
    showProtons = want;
    protonDirty = true;
    if (!showProtons) {
      lastProtonNotifyKey = '';
      onProtons?.({ nH3O: 0, nZundel: 0, nOH: 0, active: false });
    } else {
      ensureProtons(false);
    }
    draw();
  }
  function setProtonTrajectory(protonsData, frameIdx = -1) {
    protonTrajectory = protonsData ?? null;
    protonFrameIdx = Number.isInteger(frameIdx) ? frameIdx : -1;
    protonDirty = true;
    if (!protonTrajectory) liveProtonTracker = null;
    if (showProtons) { ensureProtons(false); scheduleDraw(); }
  }
  function setProtonFrame(frameIdx) {
    const next = Number.isInteger(frameIdx) ? frameIdx : -1;
    if (protonFrameIdx === next) return;
    protonFrameIdx = next;
    protonDirty = true;
    if (showProtons) scheduleDraw();
  }
  function resetProtonTracker() {
    liveProtonTracker = null;
    protonTrajectory = null;
    protonFrameIdx = -1;
    protonState = null;
    protonDirty = true;
    lastProtonNotifyKey = '';
  }
  function setPaper(nextPaper) {
    const want = Boolean(nextPaper);
    if (paper === want) return;
    paper = want;
    fog = null;
    cartoonCache = null;
    draw();
  }
  function hasSolvatedWater() {
    if (!protonTopo?.hasWater) return false;
    if (protein || nucleic) return true;
    if (protonTopo.waterO.length < 4) return false;
    for (let i = 0; i < elements.length; i++) {
      if (elements[i] !== 'O' && elements[i] !== 'H') return true;
    }
    return false;
  }
  function setShowWater(next) {
    const want = Boolean(next);
    if (showWater === want) return;
    showWater = want;
    if (!showWater) {
      if (picked != null && isHiddenWater(picked)) { picked = null; onSelect?.(null); }
      if (measured.some(i => isHiddenWater(i))) {
        measured = measured.filter(i => !isHiddenWater(i));
        onMeasure?.(computeMeasurement());
      }
    }
    draw();
  }
  function setShowHydrogens(next) {
    const want = Boolean(next);
    if (showHydrogens === want) return;
    showHydrogens = want;
    if (!showHydrogens) {
      if (picked != null && elements[picked] === 'H') { picked = null; onSelect?.(null); }
      if (measured.some(i => elements[i] === 'H')) {
        measured = measured.filter(i => elements[i] !== 'H');
        onMeasure?.(computeMeasurement());
      }
    }
    draw();
  }
  function clearMeasure() {
    if (!measured.length && picked == null) return;
    measured = [];
    picked = null;
    onMeasure?.(null);
    onSelect?.(null);
    draw();
  }
  function setTugMode(enabled) {
    const want = Boolean(enabled);
    if (tugMode === want) return;
    tugMode = want;
    if (!tugMode) cancelTug(true);
    if (interactive) canvas.style.cursor = tugMode ? 'crosshair' : 'grab';
    scheduleDraw();
  }
  function setTugLabel(text) {
    if (!tugState) return;
    const next = String(text ?? '');
    if (tugState.label !== next) {
      tugState.label = next;
      scheduleDraw();
    }
  }
  function paintToContext(octx, w, h) {
    if (pendingDrawRaf || !canvas.width || !canvas.height) draw();
    if (!canvas.width || !canvas.height) return false;
    if (!paper && mode === 'cartoon') {
      const g = octx.createRadialGradient(w * 0.52, h * 0.54, 0, w * 0.52, h * 0.54, Math.hypot(w, h) * 0.65);
      g.addColorStop(0, '#3b4556'); g.addColorStop(0.54, '#2b3444'); g.addColorStop(1, '#232b38');
      octx.fillStyle = g;
    } else {
      octx.fillStyle = backdrop(!paper);
    }
    octx.fillRect(0, 0, w, h);
    octx.drawImage(canvas, 0, 0, w, h);
    return true;
  }
  function snapshotPng({ transparent = false, resolution = '2x' } = {}) {
    const w = canvasW || canvas.clientWidth, h = canvasH || canvas.clientHeight;
    if (!w || !h) return Promise.reject(Error('Viewer is not ready yet.'));
    const screenRatio = Math.min(3, window.devicePixelRatio || 1);
    let targetRatio = screenRatio;
    if (resolution === '4k') {
      targetRatio = Math.max(screenRatio, 3840 / Math.max(320, w));
    } else if (resolution === '2x') {
      targetRatio = Math.max(2, Math.min(4, screenRatio * 2));
    }
    // Cap total pixels (~16.5 MP) so 4K export stays crisp without exhausting browser canvas memory.
    const maxRatio = Math.sqrt(16_500_000 / Math.max(1, w * h));
    targetRatio = Math.max(1, Math.min(targetRatio, maxRatio));

    const needRedraw = Math.abs(targetRatio - screenRatio) > 0.01 || pendingDrawRaf || !canvas.width || !canvas.height;
    const out = canvas.ownerDocument.createElement('canvas');
    try {
      if (needRedraw) draw(targetRatio);
      if (!canvas.width || !canvas.height) return Promise.reject(Error('Viewer is not ready yet.'));
      out.width = canvas.width;
      out.height = canvas.height;
      const octx = out.getContext('2d');
      if (transparent) {
        octx.clearRect(0, 0, out.width, out.height);
        octx.drawImage(canvas, 0, 0, out.width, out.height);
      } else {
        octx.fillStyle = backdrop(!paper);
        octx.fillRect(0, 0, out.width, out.height);
        octx.drawImage(canvas, 0, 0, out.width, out.height);
      }
    } finally {
      if (needRedraw && Math.abs(targetRatio - screenRatio) > 0.01) draw();
    }
    return new Promise((resolve, reject) => out.toBlob((blob) => {
      if (!blob) { reject(Error('Could not encode PNG.')); return; }
      blob.pixelWidth = out.width;
      blob.pixelHeight = out.height;
      resolve(blob);
    }, 'image/png'));
  }
  function orbitBy(dYaw, dPitch = 0, immediate = false) {
    const angle = Math.hypot(dYaw, dPitch);
    if (!angle) return;
    camera = compose(quaternion([dPitch, dYaw, 0], angle), camera);
    if (immediate) draw();
    else scheduleDraw();
  }
  function getCameraState() {
    return { camera: [...camera], factor, panX, panY };
  }
  function setCameraState(st, immediate = false) {
    if (!st) return;
    if (Array.isArray(st.camera) && st.camera.length === 4) camera = [...st.camera];
    if (Number.isFinite(st.factor)) factor = st.factor;
    if (Number.isFinite(st.panX)) panX = st.panX;
    if (Number.isFinite(st.panY)) panY = st.panY;
    if (immediate) draw();
    else scheduleDraw();
  }
  function zoom(amount) {
    if (!(amount > 0) || !Number.isFinite(amount)) return;
    factor = Math.max(0.22, Math.min(6, factor * amount)); scheduleDraw();
  }
  function reset() {
    camera = home; factor = 1; panX = 0; panY = 0; draw();
  }
  function at(x, y, includeBackbone = false) {
    let index = null, nearest = -Infinity;
    for (const p of dots) {
      if (!p) continue;
      if (p.slabAlpha < 0.35 && p.i !== picked && !measured.includes(p.i)) continue;
      const inside = p.r * p.r - (x - p.x) ** 2 - (y - p.y) ** 2;
      if (inside < 0) continue;
      const front = p.z + Math.sqrt(inside) / p.f;
      if (front > nearest) { nearest = front; index = p.i; }
    }
    const preferBackbone = includeBackbone && (index === null || Boolean(lastDimRole && lastDimRole[index] === 1));
    if (preferBackbone && isBackboneDrawn() && cartoonGuides?.length && viewProj) {
      const { ox, oy, size, focal } = viewProj;
      let bbIndex = null, bbNearest = -Infinity;
      for (const i of cartoonGuides) {
        if (!polymerRole(i)) continue;
        const pt = sketch[i];
        if (!pt) continue;
        const [cx, cy, cz] = turn(camera, pt);
        const dz = focal - cz;
        if (dz <= 0.1) continue;
        const pe = focal / dz, f = size * pe;
        const sx = ox + cx * f, sy = oy - cy * f;
        const hitR = Math.max(13, 1.35 * f);
        if ((x - sx) ** 2 + (y - sy) ** 2 <= hitR * hitR && cz > bbNearest) {
          bbNearest = cz;
          bbIndex = i;
        }
      }
      if (bbIndex !== null) return bbIndex;
    }
    return index;
  }
  const orbit = (dx, dy) => {
    const angle = Math.hypot(dx, dy);
    if (!angle) return;
    camera = compose(quaternion([dy, dx, 0], angle), camera);
    scheduleDraw();
  };
  const events = new AbortController();
  if (interactive) {
    const active = new Map(); let dragging = false, panMode = false, downButton = 0, start;
    canvas.style.touchAction = 'none';
    canvas.style.cursor = 'grab';
    if (!canvas.hasAttribute('tabindex')) canvas.tabIndex = 0;
    if (!canvas.hasAttribute('aria-label')) canvas.setAttribute('aria-label', 'Molecule. Arrow keys rotate, Shift+Arrows pan, plus and minus zoom, Home resets, Shift+click measures.');
    const on = (type, fn, extra = {}) => canvas.addEventListener(type, fn, {signal: events.signal, ...extra});
    const point = e => { const r = canvas.getBoundingClientRect(); return [e.clientX - r.left, e.clientY - r.top]; };
    const spread = () => { const [a, b] = active.values(); return Math.hypot(a[0] - b[0], a[1] - b[1]); };
    const mid2 = () => { const [a, b] = active.values(); return [(a[0] + b[0]) * 0.5, (a[1] + b[1]) * 0.5]; };
    on('contextmenu', e => e.preventDefault());
    on('pointerdown', e => {
      if (e.button !== 0 && e.button !== 2) return;
      canvas.focus({preventScroll: true});
      try { canvas.setPointerCapture(e.pointerId); } catch {}
      start = point(e);
      if (e.button === 0 && !e.shiftKey && active.size === 0 && (tugMode || e.altKey)) {
        const hit = at(start[0], start[1], true);
        if (hit != null && sketch[hit]) {
          if (e.altKey) e.preventDefault();
          const planeZ = turn(camera, sketch[hit])[2];
          const worldTarget = unprojectPoint(start[0], start[1], planeZ);
          const atomWorld = unconvert(sketch[hit]);
          if (worldTarget) {
            tugState = { atom: hit, pointerId: e.pointerId, planeZ, targetWorld: worldTarget, label: '' };
            hover = null;
            canvas.style.cursor = 'grabbing';
            startTugAnim();
            onPullStart?.(hit, worldTarget, atomWorld);
            scheduleDraw();
            return;
          }
        }
      }
      active.set(e.pointerId, start); dragging = active.size > 1;
      downButton = e.button; panMode = e.button === 2 || e.shiftKey;
      const hadHover = hover !== null;
      hover = null; canvas.style.cursor = panMode ? 'move' : 'grabbing'; if (hadHover) scheduleDraw();
    });
    on('pointermove', e => {
      const p = point(e);
      if (tugState && e.pointerId === tugState.pointerId) {
        const worldTarget = unprojectPoint(p[0], p[1], tugState.planeZ);
        if (worldTarget) {
          tugState.targetWorld = worldTarget;
          const atomWorld = sketch[tugState.atom] ? unconvert(sketch[tugState.atom]) : worldTarget;
          onPullMove?.(tugState.atom, worldTarget, atomWorld);
          scheduleDraw();
        }
        return;
      }
      const prev = active.get(e.pointerId);
      if (!prev) {
        if (active.size || e.pointerType === 'touch') return;
        const hit = at(p[0], p[1], tugMode);
        const idleCursor = tugMode ? 'crosshair' : 'grab';
        const hitCursor = tugMode ? 'grab' : 'pointer';
        if (hover !== hit) { hover = hit; canvas.style.cursor = hover === null ? idleCursor : hitCursor; scheduleDraw(); }
        return;
      }
      const oldSpread = active.size === 2 ? spread() : 0;
      const oldMid = active.size === 2 ? mid2() : null;
      active.set(e.pointerId, p);
      if (active.size === 2 && oldSpread > 1) {
        const nm = mid2();
        panX += nm[0] - oldMid[0]; panY += nm[1] - oldMid[1];
        zoom(spread() / oldSpread);
        return;
      }
      if (active.size !== 1) return;
      if (Math.hypot(p[0] - start[0], p[1] - start[1]) > 3) dragging = true;
      if (dragging) {
        if (panMode) { panX += p[0] - prev[0]; panY += p[1] - prev[1]; scheduleDraw(); }
        else orbit((p[0] - prev[0]) * 0.009, (p[1] - prev[1]) * 0.009);
      }
    });
    const finish = e => {
      if (tugState && e.pointerId === tugState.pointerId) {
        if (canvas.hasPointerCapture(e.pointerId)) canvas.releasePointerCapture(e.pointerId);
        stopTugAnim();
        tugState = null;
        canvas.style.cursor = tugMode ? 'crosshair' : 'grab';
        onPullEnd?.();
        scheduleDraw();
        return;
      }
      if (!active.has(e.pointerId)) return;
      active.delete(e.pointerId);
      if (canvas.hasPointerCapture(e.pointerId)) canvas.releasePointerCapture(e.pointerId);
      if (e.type === 'pointerup' && !dragging && downButton === 0) {
        const hit = at(...point(e));
        if (e.shiftKey && hit != null) {
          const pos = measured.indexOf(hit);
          if (pos >= 0) {
            measured.splice(pos, 1);
            picked = measured.at(-1) ?? null;
          } else {
            if (measured.length >= 4) measured = [hit];
            else measured.push(hit);
            picked = hit;
          }
          onMeasure?.(computeMeasurement());
          onSelect?.(picked);
        } else {
          if (measured.length) { measured = []; onMeasure?.(null); }
          picked = hit;
          onSelect?.(picked);
        }
        draw();
      }
      if (active.size) start = active.values().next().value;
      else panMode = false;
      canvas.style.cursor = active.size ? 'grabbing' : (tugMode ? 'crosshair' : 'grab');
    };
    on('pointerup', finish); on('pointercancel', finish); on('lostpointercapture', finish);
    on('pointerleave', () => { if (hover !== null) { hover = null; scheduleDraw(); } });
    on('wheel', e => {
      e.preventDefault();
      const pixels = e.deltaY * (e.deltaMode === 1 ? 16 : e.deltaMode === 2 ? (canvasH || canvas.clientHeight) : 1);
      zoom(Math.exp(-Math.max(-200, Math.min(200, pixels)) * 0.002));
    }, {passive: false});
    on('keydown', e => {
      if (e.ctrlKey || e.metaKey || e.altKey) return;
      const rotations = {ArrowLeft:[-0.12,0], ArrowRight:[0.12,0], ArrowUp:[0,-0.12], ArrowDown:[0,0.12]};
      if (rotations[e.key]) {
        if (e.shiftKey) {
          panX += rotations[e.key][0] * 150;
          panY += rotations[e.key][1] * 150;
          scheduleDraw();
        } else orbit(...rotations[e.key]);
      }
      else if (e.key === '+' || e.key === '=') zoom(1.18);
      else if (e.key === '-') zoom(1 / 1.18);
      else if ((e.key === '[' || e.key === ']') && elements.length) {
        const direction = e.key === ']' ? 1 : -1;
        const n = elements.length;
        let next = picked === null ? (direction === 1 ? -1 : 0) : picked;
        let found = null;
        for (let step = 0; step < n; step++) {
          next = (next + direction + n) % n;
          if (shown(next)) { found = next; break; }
        }
        if (found === null) return;
        if (measured.length) { measured = []; onMeasure?.(null); }
        picked = found;
        onSelect?.(picked); draw();
      } else if (e.key === 'Escape' && (measured.length || picked != null)) {
        e.stopPropagation();
        clearMeasure();
      } else if (e.key === 'Home') reset();
      else return;
      e.preventDefault();
    });
  }
  const resize = new ResizeObserver(entries => {
    const rect = entries[0]?.contentRect;
    if (rect && rect.width > 0 && rect.height > 0) {
      canvasW = Math.round(rect.width);
      canvasH = Math.round(rect.height);
    } else {
      canvasW = canvas.clientWidth;
      canvasH = canvas.clientHeight;
    }
    edges = null;
    scheduleDraw();
  });
  resize.observe(canvas);
  function dispose() {
    stopDraw(false);
    cancelTug(false);
    if (pendingDrawRaf) { cancelAnimationFrame(pendingDrawRaf); pendingDrawRaf = 0; }
    disposed = true; resize.disconnect(); events.abort(); dots = []; offCv = null; grainCv = null;
    occPool.length = 0; occGrid = [];
  }
  function refreshInsets() { edges = null; scheduleDraw(); }
  return {load,positions,cover,secondarySeries,style,setColorMode,setPhysics,setCustomScalar,setGhostPositions,setAdsorptionCloud,setPoreCloud:setAdsorptionCloud,setModeVectors,setShowForces,setResidueMobility,setShowHBonds,setHighlightedHBond,setShowProtons,setProtonTrajectory,setProtonFrame,resetProtonTracker,hasProtonWater,hasProtonDefects,hasSolvatedWater,setShowWater,setMeasuredAtoms,setMeasure:setMeasuredAtoms,hasHBondPotential,setPaper,setShowHydrogens,clearMeasure,getMeasure:computeMeasurement,setTugMode,setTugLabel,cancelTug,orbitBy,getCameraState,setCameraState,setDrawProgress,paintToContext,snapshotPng,animateDraw,stopDraw,isDrawing:()=>Boolean(drawAnim),zoom,reset,refreshInsets,dispose};
}
