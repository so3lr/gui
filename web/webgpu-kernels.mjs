// The WGSL kernels of the WebGPU force engine (webgpu-force.mjs): SO3LR Tauri's per-pair and per-atom
// work, forward and backward. In an evaluation: the rows of neighbours, the pairs and their geometry; per
// layer pairFwd (the filters and scores) and postFwd (the messages, the post block, the next layer's
// projections or the heads); the long range; back through postBwd, pairBwd and rowBwd; pairForce, assemble.
//
// Weights, features and what a pair keeps are half precision in memory where the device has it (H), and
// so are the sums over the filters' hidden units; the other arithmetic is float32. A thread holds four
// features of a pair or an atom, and a head's threads are among 32 side by side: a subgroup, where the
// device has subgroups laid out so (webgpu-force.mjs checks), else they add up by way of workgroup memory
// (forDevice). N, K (atoms, slots per row) and the pairs are run-time values; everything else is the
// model's and compiled in.

const fl = (v) => {
  const s = Number(v).toPrecision(9);
  return /[.eE]/.test(s) ? s : s + '.0';
};

// Sums over threads, as the kernels write them: SUM<stride>x<count>(v: type, ...) makes each v its sum over
// the `count` threads, `stride` apart, that thread t is one of (SUMMIN, SUMMAX: the least, the most), and
// LANE(v: type, k) is v of thread k of its 32. forDevice puts in subgroup operations or, on a device
// without subgroups of 32, reads of what the threads leave in workgroup memory (TV; ME: t, for functions).
const FOURS = { f32: ['vec4f(@, 0.0, 0.0, 0.0)', '@.x'], vec2f: ['vec4f(@, 0.0, 0.0)', '@.xy'], vec3f: ['vec4f(@, 0.0)', '@.xyz'], vec4f: ['@', '@'], V4: ['vec4f(@)', 'V4(@)'] };
const asFour = (v, T) => FOURS[T][0].replace('@', v), ofFour = (v, T) => FOURS[T][1].replace('@', v);
export function forDevice(code, subgroups) {
  const WG = Number(/@workgroup_size\((\d+)/.exec(code)[1]), room = WG > 128 ? 1 : 4;   // values at a time, for the limit on workgroup memory
  let used = 0;
  const reduce = (op, stride, count, list) => {
    if (list.length > room) return reduce(op, stride, count, list.slice(0, room)) + ' ' + reduce(op, stride, count, list.slice(room));
    if (count > 8) return reduce(op, stride, 8, list) + ' ' + reduce(op, 8 * stride, count / 8, list);
    used = Math.max(used, list.length);
    const all = (k) => [...Array(count).keys()].map((c) => `TV[b + ${c * stride + k * WG}u]`).reduce((x, y) => (op ? `${op.toLowerCase()}(${x}, ${y})` : `${x} + ${y}`));
    return `{ ${list.map(([v, T], k) => `TV[ME + ${k * WG}u] = ${asFour(v, T)};`).join(' ')} workgroupBarrier(); let b = ME & ${~((count - 1) * stride) >>> 0}u; ${
      list.map(([v, T], k) => `${v} = ${ofFour(`(${all(k)})`, T)};`).join(' ')} workgroupBarrier(); }`;
  };
  const out = code.replace(/SUM(MIN|MAX|)(\d+)x(\d+)\(([^;]*)\);/g, (_, op, stride, count, vars) => {
    const list = vars.split(', ').map((v) => v.split(': '));
    if (!subgroups) return reduce(op, +stride, +count, list);
    return list.map(([v]) => (count === '32' ? `${v} = subgroup${{ MIN: 'Min', MAX: 'Max' }[op] ?? 'Add'}(${v});`
      : [1, 2, 4, 8, 16].filter((b) => b < count).map((b) => `${v} += subgroupShuffleXor(${v}, ${b * stride}u);`).join(' '))).join(' ');
  }).replace(/LANE\((\w+): (\w+), ([^()]*)\)/g, (_, v, T, k) => {
    used ||= 1;
    return subgroups ? `subgroupShuffle(${v}, ${k})` : `lane_${T}(${v}, ${k})`;
  });
  if (subgroups) return (out === code ? '' : 'enable subgroups;\n') + out;
  const lanes = [...new Set(out.match(/lane_\w+(?=\()/g))].map((f) => `fn ${f}(v: ${f.slice(5)}, k: u32) -> ${f.slice(5)} {
  TV[ME] = ${asFour('v', f.slice(5))}; workgroupBarrier(); let four = TV[(ME & 0xffffffe0u) + k]; workgroupBarrier(); return ${ofFour('four', f.slice(5))};
}\n`).join('');
  return unrolled(used ? out.replace(/fn main\([^{]*\{/, '$& ME = t;') + `var<private> ME: u32; var<workgroup> TV: array<vec4f, ${WG * used}>;\n` + lanes : out);
}
// The loops of a known number of turns, from 0 or a thread's own place within the stride, by eight turns
// at a time: WebKit, which has no subgroups, does not unroll them itself and spends some 40 ns on a turn.
function unrolled(code, outer = {}) {
  const consts = { ...outer, ...Object.fromEntries([...code.matchAll(/const (\w+) = (\d+)u;/g)].map(([, k, v]) => [k, Number(v)])) };
  const value = (e) => e.split(' * ').reduce((p, f) => p * (/^\d+u$/.test(f) ? parseInt(f) : consts[f]), 1);
  const head = /for \(var (\w+) = (?:(\d+)u \+ )?(0u|t|kp|lane|t % \d+u); \1 < ([^;]+); \1(?:\+\+| \+= (\w+))\) \{/g;
  let out = '', from = 0;
  for (let m; (m = head.exec(code));) {
    let end = head.lastIndex;
    for (let depth = 1; depth; end++) depth += { '{': 1, '}': -1 }[code[end]] ?? 0;
    const [, v, base = '0', start, bound, by = '1u'] = m, last = value(bound), stride = value(by), turns = Math.ceil((last - base) / stride);
    const body = unrolled(code.slice(head.lastIndex, end - 1), consts), some = start !== '0u' && (last - base) % stride;   // threads with a turn less
    let many = turns > 0 && !/\b(continue|break|return)\b/.test(body) ? 8 : 1;
    while (many > 1 && (many - 1) * body.length > 2000) many /= 2;   // (more code runs slower)
    const turn = (k, of = '') => `{ let ${v} = ${of}${Number(base) + k * stride}u + ${start}; ${some ? `if (${v} < ${last}u) { ${body} }` : body} }`;
    const run = (first, count, of) => Array.from({ length: count }, (_, k) => turn(first + k, of)).join(' ');
    const rounds = turns > many ? Math.floor(turns / many) : 0;
    out += code.slice(from, m.index) + (many === 1 ? m[0] + body + '}'
      : (rounds ? `for (var ${v}8 = 0u; ${v}8 < ${rounds}u; ${v}8++) { ${run(0, many, `${v}8 * ${many * stride}u + `)} } ` : '') + run(rounds * many, turns - rounds * many));
    from = head.lastIndex = end;
  }
  return out + code.slice(from);
}

// A layer's attention weights: the radial tables, then the spherical filters' two
// layers. The first filter's `live` hidden units and the second's start at whole vec4s and stand in S
// units, zeros between and after; for the backward's pull the second layer is there transposed too, and
// S / 4 splits into `parts`, powers of two, among which a workgroup's threads divide evenly. Biases (ba)
// are in two parts to add up, here and in the post blocks: rounded to f16, they would shift every atom.
const twoParts = (load, at, size, i) => `(${load(at / 4 + 'u + ' + i)} + ${load((at + size) / 4 + 'u + ' + i)})`;
export function attnOffsets({ F, NH, nodes, live: [n1, n2] }) {
  const pow2 = (x) => 2 ** Math.ceil(Math.log2(x)), first = Math.ceil(n1 / 4), g = first + Math.ceil(n2 / 4);
  const half = pow2(g) / 2, two = [half, pow2(g - half)], parts = two[0] + two[1] + 2 <= 2 * half ? two : [2 * half];
  const S = 4 * parts.reduce((x, y) => x + y), wa = (nodes - 1) * 6 * F, ba = wa + NH * S, wb = ba + 2 * S, wbt = wb + S * F;
  return { n1, n2, second: 4 * first, parts, S, wa, ba, wb, wbt, total: wbt + F * S };
}

// The post blocks' weights: forward ([in][out]) and backward ([out][in]) layouts. Its second matrix w2 [F]
// and the exchange block's we [FE] are one step, from (sz, xn, l0) to (x', u): w2 stands there times
// 1 + we. wet: their columns for u, or backward their rows for l0. In the last layer w2 is itself, and
// we part of the heads' first.
export function postOffsets(d) {
  const FE = d.F + d.NH;
  const o = {};
  let p = 0;
  for (const [k, size] of [['w1', d.F * d.F], ['b1', 2 * d.F], ['w2', d.F * FE], ['we', FE * FE], ['be', 2 * FE],
    ['wet', d.NH * (d.F + FE)]]) { o[k] = p; p += size; }
  o.total = p;
  return o;
}

// what the post block keeps per atom for its backward
export function saveOffsets(d) {
  const o = { xn: 0, z1: d.F, ev1: 2 * d.F, eu: 2 * d.F + d.M, inv: 2 * d.F + d.M + d.NH, r1: 2 * d.F + d.M + 5 * d.NH };
  o.total = (o.r1 + 1 + 3) & ~3;
  return o;
}

// The real harmonics at a unit vector (x, y, z), by their place among those from degree 1 on: that of
// degree l and order m is d^|m| P_l / dz^|m|, times the real part (a, m >= 0) or the imaginary (b) of
// (x + i y)^|m|, normalized. HARMONICS: its m, that part, and as code the polynomial in z and its slope.
const POWERS = [1, 2, 3, 4].map((m) => `let a${m} = x * a${m - 1} - y * b${m - 1}; let b${m} = x * b${m - 1} + y * a${m - 1};`).join(' ');
const HARMONICS = [1, 2, 3, 4].flatMap((l) => Array.from({ length: 2 * l + 1 }, (_, c) => {
  const m = Math.abs(c - l), slope = (p) => p.slice(1).map((v, k) => v * (k + 1)), code = (p) => p.map(fl).reduceRight((s, v) => `(${s} * z + ${v})`, '0.0');
  let p = [1], before = [];   // P_l by its recurrence
  for (let n = 1; n <= l; n++) [p, before] = [[0, ...p].map((v, k) => ((2 * n - 1) * v - (n - 1) * (before[k] ?? 0)) / n), p];
  let norm = ((m ? 2 : 1) * (2 * l + 1)) / (4 * Math.PI);
  for (let n = l - m + 1; n <= l + m; n++) norm /= n;
  for (let n = 0; n < m; n++) p = slope(p);
  p = p.map((v) => v * Math.sqrt(norm));
  return { m, of: c < l ? 'b' : 'a', at: code(p), slope: code(slope(p)) };
}));

function common(d) {
  const moff = [0];
  for (let e = 0; e < d.NH; e++) {
    let m = moff[e];
    while (m < d.M && d.md[m] === e) m++;
    moff.push(m);
  }
  const H = d.f16 ? 'f16' : 'f32';
  return (d.f16 ? 'enable f16;\n' : '') + /* wgsl */ `alias H = ${H}; alias V2 = vec2<${H}>; alias V4 = vec4<${H}>;   // weights and features in memory
const F = ${d.F}u; const NH = ${d.NH}u; const G = ${d.G}u; const M = ${d.M}u;
const NODES = ${d.nodes}u;
const INV_SP: f32 = ${fl(1 / d.spacing)}; const RC: f32 = ${fl(d.rc)};
var<private> MDA: array<u32, ${d.M}> = array<u32, ${d.M}>(${d.md.map((v) => v + 'u').join(', ')});
var<private> CDEG: array<f32, ${d.NH}> = array<f32, ${d.NH}>(${d.cdeg.map(fl).join(', ')});
var<private> MOFF: array<u32, ${moff.length}> = array<u32, ${moff.length}>(${moff.map((v) => v + 'u').join(', ')});
struct Dims { n: u32, k: u32, lr: f32, l0: f32, cap_pre: f32, cap_post: f32, cap_w: f32, pad0: f32 }
@group(0) @binding(0) var<uniform> UD: Dims;
fn atom_id(wg: vec3u) -> u32 { return wg.x + wg.y * 65535u; }
`;
}

// ---- attention, by pairs and by rows ------------------------------------------------------------
// A pair (i < j) is taken once for both its directions. Two kernels go over pairs, Q to a workgroup:
// pairFwd makes the two filters (kept in TA, TB) and the scores s1 s2 of both directions, pairBwd the
// scores' cotangents, and from those the geometry's (SG) and the filters' inputs'. In a small system a
// dispatch lasts as long as one workgroup, so there T threads side by side share a feature group: each
// sums every T-th hidden unit and takes every T-th pair. What adds up over an atom's row, the messages
// and the projections' cotangents, the post blocks do (ROW_FWD, ROW_BWD), or rowBwd.
//
// IDX: (neighbour, pair) [N K] | (count, first) [N]: slot k of row i with j > i is pair first + k.
// PL: (pairs, N), then (i, j) per pair. GP per pair: ce, the cutoff's weight, the floored distance rt,
// drt/dr, d(repulsion)/dr | R_j - R_i, repulsion. Y: the harmonics at u, from i to j [M] (at -u: times
// the degree's parity). S per pair [4][NH] (1, 2): the scores i <- j and j <- i, their cotangents
// i <- j and j <- i, all times ce; then the second filter's inputs [NH], or their cotangents (float32).
// TA, TB per pair: the filters w1, w2 [F], a buffer each for GPUs that limit a buffer to 128 MB.
const PAIR_WGSL = (d) => {
  const odd = d.degrees.map((l) => (l % 2 ? '-1.0' : '1.0'));
  return /* wgsl */ `
const F4 = ${d.F / 4}u; const SS = ${4 + d.M}u; const SC = ${5 * d.NH}u;
var<private> PAR: array<f32, ${d.NH}> = array<f32, ${d.NH}>(${odd.join(', ')});
`;
};
// v summed over a team, T threads side by side; and the thread kp's of a team's T vectors
const teamSum = (vs, T, type = 'vec4f') => (T > 1 ? `SUM1x${T}(${vs.map((v) => `${v}: ${type}`).join(', ')});` : '');
const pickOf = (vs) => vs.reduce((a, v, k) => (k ? `select(${a}, ${v}, kp == ${k}u)` : v));
// v summed over the thread's head, of eight groups of S threads
const headSum = (v, S = 1, type = 'vec4f') => `SUM${S}x8(${v}: ${type});`;
// each(fn): fn(q) for the workgroup's pairs
const perPair = (Q) => (fn, sep = '\n  ') => [...Array(Q).keys()].map(fn).join(sep);
// Over atom i's neighbours j (pair p, its geometry g; back: j < i), four a turn, for their loads to
// wait together. After the last, `on` is false and the cutoff's weight ce is 0.
const overRow = (body, { load = '', parts = 1, count = 'u32(IDX[N * K + i].x)' } = {}) => /* wgsl */ `let end = i * K + ${count};
  for (var at = i * K${parts > 1 ? ' + 4u * part' : ''}; at < end; at += ${4 * parts}u) {
    ${[0, 1, 2, 3].map((k) => /* wgsl */ `{
    let on = at + ${k}u < end; let a = min(at + ${k}u, end - 1u);
    let j = u32(IDX[a].x); let p = u32(IDX[a].y); let back = j < i; ${load}
    ${body}
    }`).join(' ')}
  }`;
// over head e's components m, in as many turns for every head (compilers unroll those): `on` for its own
const overHead = (d, e, body) => `for (var c = 0u; c < ${2 * Math.max(...d.degrees) + 1}u; c++) { let on = MOFF[${e}] + c < MOFF[${e} + 1u]; let m = min(MOFF[${e}] + c, M - 1u); ${body} }`;
// a head's harmonics (3 to 9) over its threads: thread c the c-th, the first the ninth too
const HEAD_M = /* wgsl */ `let h = f >> 3u; let c8 = f & 7u; let mc = MOFF[h + 1u] - MOFF[h]; let par = PAR[h];
  let has1 = c8 < mc; let m1 = MOFF[h] + min(c8, mc - 1u); let has2 = c8 == 0u && mc == 9u; let m2 = MOFF[h] + min(8u, mc - 1u);`;

// the filters' weights and radial tables: per interval [3][F] coefficients of 1, u, 256 u^2 for each
const RADIAL = /* wgsl */ `
// a pair's interval of the tables, and the place within
fn radial(rt: f32) -> vec2f { let x = rt * INV_SP; let i = clamp(floor(x), 0.0, f32(NODES - 2u)); return vec2f(i, x - i); }`;
const FILTER_WGSL = RADIAL + /* wgsl */ `
fn Wf(i: u32) -> f32 { return f32(W[i >> 2u][i & 3u]); }
fn Wv(i: u32) -> vec4f { return vec4f(W[i]); }
fn radialAt(i: f32) -> u32 { return u32(i) * 6u * F4; }
`;
// atom i's equivariant input m of a layer: after its N atoms' projections X
const EV_WGSL = 'fn ev(i: u32, m: u32, N: u32) -> f32 { let k = (N * 5u * F) + i * M + m; return f32(X[k >> 2u][k & 3u]); }';
// a float32 in S, the pairs' half-precision pairs of numbers
const inS = (d) => (d.f16 ? 'bitcast<V2>(s)' : 'V2(s, 0.0)'), ofS = (d, at) => (d.f16 ? `bitcast<f32>(S[${at}])` : `S[${at}].x`);
export function pairFwdWGSL(d, Q, T) {
  const o = attnOffsets(d), { n1, n2 } = o, each = perPair(Q), WG = (d.F / 4) * T, B = Q / 4, blocks = [...Array(B).keys()];
  const weights = (unit) => `W[${o.wb / 4}u + (${unit}) * F4 + f]`;
  const add = (to, h, w) => each((q) => `${to}${q} = fma(V4(${h}${q >> 2}.${'xyzw'[q & 3]}), ${w}, ${to}${q});`, ' ');
  return common(d) + PAIR_WGSL(d) + /* wgsl */ `
@group(0) @binding(1) var<storage, read> W: array<V4>;
@group(0) @binding(2) var<storage, read> PL: array<vec2u>;
@group(0) @binding(3) var<storage, read> GP: array<vec4f>;
@group(0) @binding(4) var<storage, read> X: array<V4>;
@group(0) @binding(5) var<storage, read_write> TA: array<V4>;
@group(0) @binding(6) var<storage, read_write> TB: array<V4>;
@group(0) @binding(7) var<storage, read_write> S: array<V2>;
${FILTER_WGSL}${EV_WGSL}
var<workgroup> w_c: array<f32, ${Q * d.NH}>;
var<workgroup> w_h: array<V4, ${B * (n1 + n2)}>;   // [unit][pair / 4]
@compute @workgroup_size(${WG})
fn main(@builtin(workgroup_id) wg: vec3u, @builtin(local_invocation_index) t: u32) {
  let p0 = atom_id(wg) * ${Q}u; let np = PL[0].x;
  if (p0 >= np) { return; }
  // the filters' inputs, the change of each head's features between the pair's atoms; also for the backward
  for (var idx = t; idx < ${Q * d.NH}u; idx += ${WG}u) {
    let e = idx % NH; let p = p0 + idx / NH; let ij = PL[1u + min(p, np - 1u)];
    var s = 0.0;
    ${overHead(d, 'e', 'let dd = ev(ij.y, m, PL[0].y) - ev(ij.x, m, PL[0].y); s += select(0.0, dd * dd, on);')}
    s *= CDEG[e]; w_c[idx] = s;
    if (p < np) { S[p * SC + 4u * NH + e] = ${inS(d)}; }
  }
  workgroupBarrier();
  for (var idx = t; idx < ${B * (n1 + n2)}u; idx += ${WG}u) {
    let u = idx / ${B}u; let s = select(u, u + ${o.second - n1}u, u >= ${n1}u); let q = (idx % ${B}u) * 4u * NH;
    var z = vec4f(Wf(${o.ba}u + s) + Wf(${o.ba + o.S}u + s));
    for (var e = 0u; e < NH; e++) {
      z += vec4f(w_c[q + e], w_c[q + NH + e], w_c[q + 2u * NH + e], w_c[q + 3u * NH + e]) * Wf(${o.wa}u + e * ${o.S}u + s);
    }
    w_h[idx] = V4(z / (1.0 + exp(-z)));
  }
  workgroupBarrier();
  let f = t / ${T}u; let kp = t % ${T}u;
  ${each((q) => `var a${q} = V4(); var b${q} = V4();`, ' ')}
  for (var s = kp; s < ${Math.min(n1, n2)}u; s += ${T}u) {
    let w1 = ${weights('s')}; let w2 = ${weights(o.second + 'u + s')};
    ${blocks.map((k) => `let h${k} = w_h[s * ${B}u + ${k}u]; let g${k} = w_h[(${n1}u + s) * ${B}u + ${k}u];`).join(' ')}
    ${add('a', 'h', 'w1')}
    ${add('b', 'g', 'w2')}
  }
  for (var s = ${Math.min(n1, n2)}u + kp; s < ${Math.max(n1, n2)}u; s += ${T}u) {
    let w = ${weights(n1 < n2 ? o.second + 'u + s' : 's')}; ${blocks.map((k) => `let h${k} = w_h[(${n1 < n2 ? n1 : 0}u + s) * ${B}u + ${k}u];`).join(' ')}
    ${add(n1 < n2 ? 'b' : 'a', 'h', 'w')}
  }
  ${each((q) => teamSum(['a' + q, 'b' + q], T, 'V4'))}
  ${perPair(Q / T)((q) => /* wgsl */ `{
    ${T > 1 ? ['a', 'b'].map((v) => `${v}${q} = ${pickOf([...Array(T).keys()].map((k) => v + (q * T + k)))};`).join(' ') : ''}
    let pq = p0 + ${q * T}u + kp; let p = min(pq, np - 1u); let ij = PL[1u + p]; let g = GP[2u * p]; let r = radial(g.y); let u = r.y; let tb = radialAt(r.x) + f;
    let w1 = vec4f(a${q}) + Wv(tb) + u * (Wv(tb + F4) + (u / 256.0) * Wv(tb + 2u * F4));
    let w2 = vec4f(b${q}) + Wv(tb + 3u * F4) + u * (Wv(tb + 4u * F4) + (u / 256.0) * Wv(tb + 5u * F4));
    let xi = ij.x * 5u * F4 + f; let xj = ij.y * 5u * F4 + f;
    var s = vec4f(dot(vec4f(X[xi]) * w1, vec4f(X[xj + F4])), dot(vec4f(X[xi + 3u * F4]) * w2, vec4f(X[xj + 4u * F4])),
      dot(vec4f(X[xj]) * w1, vec4f(X[xi + F4])), dot(vec4f(X[xj + 3u * F4]) * w2, vec4f(X[xi + 4u * F4])));
    ${headSum('s', T)} s *= g.x;
    if (pq < np) {
      TA[p * F4 + f] = V4(w1); TB[p * F4 + f] = V4(w2);
      if ((f & 7u) == 0u) { let b = p * SC + (f >> 3u); S[b] = V2(s.xy); S[b + NH] = V2(s.zw); }
    }
  }`)}
}
`;
}


// From G1 = gmx [N F] | gmev [N M]: the cotangents of the scores s1 s2 of both directions (in S, times
// the cutoff's weight), of the pair's geometry (SG: of the weight and the distance, float32 in 4 H, and
// of the harmonics [M]; first: written, else added to) and of the filters' inputs (in S, in place of
// them). The filters' last layers are taken by Wb transposed: a thread sums four hidden units of a
// filter over its share of the features.
export function pairBwdWGSL(d, Q, T, first) {
  const o = attnOffsets(d), S4 = o.S / 4, each = perPair(Q), WG = (d.F / 4) * T, sgs = WG / 32, blocks = [...Array(Q / 4).keys()];
  return common(d) + PAIR_WGSL(d) + /* wgsl */ `
@group(0) @binding(1) var<storage, read> W: array<V4>;
@group(0) @binding(2) var<storage, read> PL: array<vec2u>;
@group(0) @binding(3) var<storage, read> GP: array<vec4f>;
@group(0) @binding(4) var<storage, read> Y: array<H>;
@group(0) @binding(5) var<storage, read> X: array<V4>;
@group(0) @binding(7) var<storage, read> G1: array<V4>;
@group(0) @binding(8) var<storage, read_write> S: array<V2>;
@group(0) @binding(9) var<storage, read_write> SG: array<H>;
${FILTER_WGSL}
fn gmev(i: u32) -> f32 { return f32(G1[i >> 2u][i & 3u]); }
var<workgroup> w_z: array<V4, ${S4 * Q}>;           // d silu at the hidden units [unit / 4][pair]
var<workgroup> w_g: array<V4, ${(Q * d.F) / 2}>;    // the filters' cotangents [filter][pair][feature / 4]
var<workgroup> w_r: array<vec2f, ${Q * sgs}>;
var<workgroup> w_gc: array<vec4f, ${(sgs * Q * d.NH) / 4}>;
@compute @workgroup_size(${WG})
fn main(@builtin(workgroup_id) wg: vec3u, @builtin(local_invocation_index) t: u32) {
  let p0 = atom_id(wg) * ${Q}u; let np = PL[0].x; let NF = PL[0].y * F;
  if (p0 >= np) { return; }
  for (var idx = t; idx < ${S4 * Q}u; idx += ${WG}u) {
    let c0 = min(p0 + idx % ${Q}u, np - 1u) * SC + 4u * NH; let s = idx / ${Q}u;
    var z = ${twoParts((k) => `Wv(${k})`, o.ba, o.S, 's')};
    for (var e = 0u; e < NH; e++) { z += ${ofS(d, 'c0 + e')} * Wv(${o.wa / 4}u + e * ${S4}u + s); }
    let sg = 1.0 / (1.0 + exp(-z));
    w_z[idx] = V4(sg * (1.0 + z * (1.0 - sg)));
  }
  let f = t / ${T}u;
  ${HEAD_M}
  // the first atom's rows of X and G1, read when it changes: most of a workgroup's pairs share it
  var held = 0xffffffffu; ${[0, 1, 2, 3, 4].map((c) => `var i${c} = V4();`).join(' ')} var gi = V4();
  for (var turn = 0u; turn < ${Q / T}u; turn++) {
    let q = turn * ${T}u + t % ${T}u; let live = p0 + q < np; let p = min(p0 + q, np - 1u); let ij = PL[1u + p]; let g0 = GP[2u * p]; let ce = select(0.0, g0.x, live);
    if (ij.x != held) { held = ij.x; ${[0, 1, 2, 3, 4].map((c) => `i${c} = X[(ij.x * 5u + ${c}u) * F4 + f];`).join(' ')} gi = G1[ij.x * F4 + f]; }
    let xj = ij.y * 5u * F4 + f; let ei = NF + ij.x * M; let ej = NF + ij.y * M;
    let gi1 = gmev(ei + m1); let gj1 = par * gmev(ej + m1); let y1 = select(0.0, f32(Y[p * M + m1]), has1);
    let gi2 = gmev(ei + m2); let gj2 = par * gmev(ej + m2); let y2 = select(0.0, f32(Y[p * M + m2]), has2);
    var ga = vec4f(dot(vec4f(gi), vec4f(X[xj + 2u * F4])), gi1 * y1 + gi2 * y2,
      dot(vec4f(G1[ij.y * F4 + f]), vec4f(i2)), gj1 * y1 + gj2 * y2);
    ${headSum('ga', T)}
    let b = p * SC + h; let s = vec4f(vec2f(S[b]), vec2f(S[b + NH])); let g = ce * ga;
    let gw1 = g.x * vec4f(i0) * vec4f(X[xj + F4]) + g.z * vec4f(X[xj]) * vec4f(i1);
    let gw2 = g.y * vec4f(i3) * vec4f(X[xj + 4u * F4]) + g.w * vec4f(X[xj + 3u * F4]) * vec4f(i4);
    w_g[q * F4 + f] = V4(gw1); w_g[(${Q}u + q) * F4 + f] = V4(gw2);
    let r = radial(g0.y); let u = r.y / 128.0; let tb = radialAt(r.x) + f;
    let grt = dot(gw1, Wv(tb + F4) + u * Wv(tb + 2u * F4)) + dot(gw2, Wv(tb + 4u * F4) + u * Wv(tb + 5u * F4));
    var sum = vec2f(select(0.0, dot(ga, s), c8 == 0u), grt * INV_SP); ${T > 1 ? headSum('sum', T, 'vec2f') : 'SUM1x32(sum: vec2f);'}
    if ((t & 31u) ${T > 1 ? `< ${T}u` : '== 0u'}) { w_r[q * ${sgs}u + (t >> 5u)] = sum; }
    if (live && c8 == 0u) { S[b + 2u * NH] = V2(g.xy); S[b + 3u * NH] = V2(g.zw); }
    ${[1, 2].map((k) => `if (live && has${k}) { SG[p * SS + 4u + m${k}] ${first ? '=' : '+='} H(s.y * gi${k} + s.w * gj${k}); }`).join('\n    ')}
  }
  workgroupBarrier();
  if (t < ${Q}u && p0 + t < np) {
    let b = (p0 + t) * SS;
    let r = ${[...Array(sgs).keys()].map((k) => `w_r[t * ${sgs}u + ${k}u]`).join(' + ')}${first ? '' : ` + ${d.f16 ? 'bitcast<vec2f>(vec4<f16>(SG[b], SG[b + 1u], SG[b + 2u], SG[b + 3u]))' : 'vec2f(SG[b], SG[b + 1u])'}`};
    let v = ${d.f16 ? 'bitcast<vec4<f16>>(r)' : 'vec4f(r, 0.0, 0.0)'}; ${[0, 1, 2, 3].map((k) => `SG[b + ${k}u] = v.${'xyzw'[k]};`).join(' ')}
  }
  ${o.parts.map((units, k) => /* wgsl */ `let u${k} = ${o.parts[k - 1] ?? 0}u + t / ${WG / units}u; let from${k} = select(0u, ${Q}u * F4, u${k} >= ${o.second / 4}u); ${each((q) => `var a${k}${q} = V4();`, ' ')}
  for (var g = t % ${WG / units}u; g < F4; g += ${WG / units}u) {
    let w = ${o.wbt / 4}u + g * ${o.S}u + u${k}; ${[0, 1, 2, 3].map((c) => `let w${c} = W[w + ${c * S4}u];`).join(' ')}
    ${each((q) => `let g${q} = w_g[from${k} + ${q}u * F4 + g]; ${[0, 1, 2, 3].map((c) => `a${k}${q} = fma(V4(g${q}.${'xyzw'[c]}), w${c}, a${k}${q});`).join(' ')}`, '\n    ')}
  }
  ${each((q) => `a${k}${q} *= w_z[${Q}u * u${k} + ${q}u];`, ' ')}`).join('\n  ')}
  for (var e = 0u; e < NH; e++) {
    ${o.parts.map((_, k) => `let wa${k} = Wv(${o.wa / 4}u + e * ${S4}u + u${k});`).join(' ')}
    ${blocks.map((b) => `var v${b} = vec4f(${[0, 1, 2, 3].map((c) => o.parts.map((_, k) => `dot(vec4f(a${k}${4 * b + c}), wa${k})`).join(' + ')).join(', ')});`).join(' ')} SUM1x32(${blocks.map((b) => `v${b}: vec4f`).join(', ')});
    if ((t & 31u) == 0u) { ${blocks.map((k) => `w_gc[((t >> 5u) * NH + e) * ${Q / 4}u + ${k}u] = v${k};`).join(' ')} }
  }
  workgroupBarrier();
  for (var idx = t; idx < ${Q * d.NH}u; idx += ${WG}u) {
    let q = idx / NH; let e = idx % NH;
    let s = ${[...Array(sgs).keys()].map((k) => `w_gc[(${k}u * NH + e) * ${Q / 4}u + (q >> 2u)][q & 3u]`).join(' + ')};
    if (p0 + q < np) { S[(p0 + q) * SC + 4u * NH + e] = ${inS(d)}; }
  }
}
`;
}

// Layer 0's equivariant features are zero, so its spherical filters see zero and are a constant per
// feature, which webgpu-force.mjs folds into the radial table, and its projections are the elements'.
// So a pair's score is a function of distance for each head and pair of elements: PT [zi zj][interval]
// [head] holds the cubics of s1 and of s2 (1 to 16 elements; with more, layer 0 takes the kernels
// above). pairT: s1, s2 and their slopes.
const PAIR_COMMON = /* wgsl */ `${RADIAL}
fn pairT(pz: u32, rt: f32, h: u32) -> vec4f {
  let r = radial(rt); let u = r.y; let o = 2u * ((pz * (NODES - 1u) + u32(r.x)) * NH + h); let a = PT[o]; let b = PT[o + 1u];
  let at = vec4f(1.0, u, u * u, u * u * u); let slope = INV_SP * vec4f(0.0, 1.0, 2.0 * u, 3.0 * u * u);
  return vec4f(dot(a, at), dot(b, at), dot(a, slope), dot(b, slope));
}
`;

// d ln ce / dr, the cutoff's weight being y^3 (1 + 3 x + 6 x^2), x = r / RC, y = 1 - x
const DLN_CE = /* wgsl */ `
fn dln_ce(r: f32) -> f32 { let x = r / RC; return -30.0 * x * x / (max(RC - r, 1e-6) * (1.0 + x * (3.0 + 6.0 * x))); }
`;
// Per pair (one thread each): dE/d(R_j - R_i) from SG, the harmonics' cotangents contracted with
// their gradients, and the repulsion's energy: FP [pairs] = g, e.
// tables: layer 0's part as well. Nothing reads its inputs' cotangents, and a partner's values depend
// on its element alone, so the scores' cotangents come from sums per atom and element, the end of layer 0's
// SAVE (GE).
export function pairForceWGSL(d, tables) {
  // with ga, gb the cotangents of a degree's harmonics of orders m, -m: d (ga a_m + gb b_m) p(z)
  const back = HARMONICS.map(({ m, of, at, slope }, v) => {
    const g = d.yc.flatMap((c, i) => (c === v ? [`c${i >> 2}.${'xyzw'[i & 3]}`] : [])).join(' + ');
    return g && `{ let g = ${g}; gu.z += g * ${of}${m} * ${slope};${m ? ` let h = ${m}.0 * g * ${at}; gu.x += h * ${of}${m - 1}; gu.y ${of === 'a' ? '-= h * b' : '+= h * a'}${m - 1};` : ''} }`;
  }).join('\n  ');
  // layer 0's own part, from its scores' tables: ga, the scores' cotangents by head (s1 s2 i <- j,
  // s1 s2 j <- i), the first of each from the post block, by element
  const fours = [...Array(d.M / 4).keys()], heads = [...Array(d.NH).keys()], odd = d.degrees.map((l) => l % 2), four = (k, fn) => `vec4f(${q4((c) => fn(d.md[4 * k + c]), ', ')})`;
  const over = (e, v) => d.md.flatMap((h, m) => (h === e ? [`${v}${m >> 2}.${'xyzw'[m & 3]}`] : [])).join(' + ');
  const layer0 = /* wgsl */ `
  let ij = PL[1u + p]; let N = PL[0].y; let zi = EL[ij.x]; let zj = EL[ij.y]; let kept = N * ${(d.F + saveOffsets(d).total) / 2}u; let types = (arrayLength(&GE) - kept) / (F / 2u + N * NH); let ge = kept + types * (F / 2u);
  let gi = ge + (ij.x * types + zj.y) * NH; let gj = ge + (ij.y * types + zi.y) * NH; let ei = (N * F + ij.x * M) / 4u; let ej = (N * F + ij.y * M) / 4u;
  let ce = GP[2u * p].x; let rt = GP[2u * p].y;
  ${fours.map((k) => `let mi${k} = vec4f(G1[ei + ${k}u]); let mj${k} = vec4f(G1[ej + ${k}u]) * ${four(k, (e) => (odd[e] ? '-1.0' : '1.0'))}; let y${k} = vec4f(Y[p * ${d.M / 4}u + ${k}u]); let yi${k} = mi${k} * y${k}; let yj${k} = mj${k} * y${k};`).join('\n  ')}
  ${heads.map((e) => `let si${e} = pairT(zi.x + zj.y, rt, ${e}u); let sj${e} = pairT(zj.x + zi.y, rt, ${e}u);
  { let ga = vec4f(dot(GE[gi + ${e}u], vec2f(1.0)), ${over(e, 'yi')}, dot(GE[gj + ${e}u], vec2f(1.0)), ${over(e, 'yj')});
    r += ce * vec2f(dot(ga, vec4f(si${e}.xy, sj${e}.xy)), dot(ga, vec4f(si${e}.zw, sj${e}.zw))); }`).join('\n  ')}
  ${fours.map((k) => `c${k} += ce * (${four(k, (e) => `si${e}.y`)} * mi${k} + ${four(k, (e) => `sj${e}.y`)} * mj${k});`).join(' ')}`;
  return common(d) + DLN_CE + /* wgsl */ `
@group(0) @binding(1) var<storage, read> PL: array<vec2u>;
@group(0) @binding(2) var<storage, read> GP: array<vec4f>;
@group(0) @binding(4) var<storage, read> SG: array<V4>;
@group(0) @binding(5) var<storage, read_write> FP: array<vec4f>;
${tables ? /* wgsl */ `@group(0) @binding(6) var<storage, read> Y: array<V4>;
@group(0) @binding(7) var<storage, read> PT: array<vec4f>;
@group(0) @binding(8) var<storage, read> EL: array<vec2u>;
@group(0) @binding(9) var<storage, read> GE: array<vec2f>;
@group(0) @binding(10) var<storage, read> G1: array<V4>;
${PAIR_COMMON}` : ''}
@compute @workgroup_size(64)
fn main(@builtin(workgroup_id) wg: vec3u, @builtin(local_invocation_index) t: u32) {
  let p = atom_id(wg) * 64u + t;
  if (p >= PL[0].x) { return; }
  let b = p * ${1 + d.M / 4}u; var r = ${d.f16 ? 'bitcast<vec2f>(SG[b])' : 'SG[b].xy'};
  ${fours.map((k) => `var c${k} = vec4f(SG[b + ${k + 1}u]);`).join(' ')}${tables ? layer0 : ''}
  let gp = GP[2u * p]; let de = GP[2u * p + 1u]; let R = length(de.xyz); let u = de.xyz / R; let x = u.x; let y = u.y; let z = u.z;
  var gu = vec3f(0.0); let a0 = 1.0; let b0 = 0.0; ${POWERS}
  ${back}
  FP[p] = vec4f((r.x * dln_ce(R) + r.y * gp.z + gp.w) * u + (gu - dot(gu, u) * u) / R, de.w);
}
`;
}

// The per-atom kernels (post blocks, projections, heads) take a tile of A atoms per workgroup: four, for
// one read of the weights to serve them all, fewer where there are few atoms to spread over the GPU. A
// thread holds a group fg of four features, one vector v_a for each atom a. S threads side by side share
// a dense layer's sum over its inputs, thread kp every S-th one.
const q4 = (fn, sep = '\n  ') => [0, 1, 2, 3].map(fn).join(sep);
const atoms = (A) => ({ each: perPair(A), vec: (fn) => `vec4f(${q4((a) => (a < A ? fn(a) : '0.0'), ', ')})` });
const denseTile = (S, A, H4, w_q = 'w_q', { each, vec } = atoms(A), input = (k) => `vec4f(${w_q}[${k}])`) => ({
  place: `let fg = t / ${S}u; let kp = t % ${S}u;`,
  // y_a += the inputs w_q[from + k], k below count, times the rows of weights at `at` + k stride, for each
  // [y, at, from, stride]. A loop of a fixed number of turns, which shader compilers unroll, its loads ahead of its sums
  times: (weights, parts, count, stride) => {
    const turns = Math.floor(count / S), left = count % S, ys = [...new Set(parts.map(([y]) => y))], froms = [...new Set(parts.map(([, , from = '']) => from))];
    const row = `${froms.map((from, c) => `let q${c} = ${input(`${from}k`)};`).join(' ')} ${parts.map(([, at, , apart = stride], c) => `let w${c} = vec4f(${weights}[${at} + k * ${apart}u]);`).join(' ')}
    ${parts.map(([y, , from = ''], c) => each((a) => `s${y}_${a} = fma(vec4f(q${froms.indexOf(from)}.${'xyzw'[a]}), w${c}, s${y}_${a});`, ' ')).join('\n    ')}`;
    const over = (fn) => ys.map((y) => each((a) => fn(y, a), ' ')).join(' ');
    return /* wgsl */ `{ ${over((y, a) => `var s${y}_${a} = vec4f(0.0);`)}
  for (var turn = 0u; turn < ${turns}u; turn++) { let k = turn * ${S}u + kp; ${row} }${left ? `
  if (kp < ${left}u) { let k = ${turns * S}u + kp; ${row} }` : ''}
  ${teamSum(ys.flatMap((y) => [...Array(A).keys()].map((a) => `s${y}_${a}`)), S)}
  ${over((y, a) => `${y}_${a} += s${y}_${a};`)} }`;
  },
  // y_a into w_q, a feature's four atoms together
  put: (y, from = '', when = 'kp == 0u') => `if (${when}) { ${q4((c) => `${w_q}[${from}fg * 4u + ${c}u] = ${H4}(${vec((a) => `${y}_${a}.${'xyzw'[c]}`)});`, ' ')} }`,
});
// y_a += the degrees' norms l0 times their rows of weights, which follow the features'
const plusL0 = (A, y, weights, at, stride) => /* wgsl */ `for (var e = 0u; e < NH; e++) { let w = vec4f(${weights}[(F + e) * ${stride}u + ${at}]); let l = w_l0[e]; ${atoms(A).each((a) => `${y}_${a} = fma(vec4f(l[${a}]), w, ${y}_${a});`, ' ')} }`;
const TILE_MAIN = (WG, A) => /* wgsl */ `@compute @workgroup_size(${WG})
fn main(@builtin(workgroup_id) wg: vec3u, @builtin(local_invocation_index) t: u32) {
  let i0 = atom_id(wg) * ${A}u; let N = UD.n;
  if (i0 >= N) { return; }
  ${[1, 2, 3].slice(0, A - 1).map((a) => `let i${a} = min(i0 + ${a}u, N - 1u);`).join(' ')}`;

// where an atom's part of SAVE starts: after the atoms' outputs x'
const keptWGSL = (d) => `fn kept(i: u32) -> u32 { return UD.n * F + i * ${saveOffsets(d).total}u; }\n`;
// The sums over an atom's neighbours, with which a post block starts: teams of F4 threads, S for A atoms,
// take an atom each, or two in turn, or an atom's row in parts. A team's sums stay in workgroup memory by
// task: of (the task of part k for atom a) adds the parts up.
const rowTasks = (S, A) => {
  const parts = Math.max(1, S / A), tasks = Math.max(S, A);
  return { parts, tasks, of: (fn, a) => [...Array(parts).keys()].map((k) => fn(`${k * A + a}u`)).join(' + '),
    all: /* wgsl */ `for (var turn = 0u; turn < ${tasks / S}u; turn++) {
    let task = t / F4 + turn * ${S}u; let a = task % ${A}u;
    row(min(i0 + a, N - 1u), i0 + a < N, task / ${A}u, t % F4, task);
  }
  workgroupBarrier();` };
};
const LIVE_ROW = 'select(0u, u32(IDX[N * K + i].x), live)';
// forward: mx into w_m, mev into w_me
const ROW_FWD = ({ parts, tasks }) => EV_WGSL + /* wgsl */ `
var<workgroup> w_m: array<vec4f, ${tasks} * F4>;
var<workgroup> w_me: array<f32, ${tasks} * M>;
fn row(i: u32, live: bool, part: u32, t: u32, to: u32) {
  let N = UD.n; let K = UD.k; let h = t >> 3u; let m = min(t, M - 1u); let e = MDA[m];
  var mx = vec4f(0.0); var mev = 0.0;
  ${overRow(/* wgsl */ `let b = p * SC + select(0u, NH, back);
    mx += select(0.0, f32(S[b + h].x), on) * vec4f(X[(j * 5u + 2u) * F4 + t]);
    mev += select(0.0, select(1.0, PAR[e], back), on) * f32(S[b + e].y) * f32(Y[p * M + m]);`, { parts, count: LIVE_ROW })}
  w_m[to * F4 + t] = mx;
  if (t < M) { w_me[to * M + t] = mev; }
}
`;
// the same for layer 0 by element. EL per atom: its row of element pairs, its element
const ROW_FWD0 = ({ parts, tasks }) => PAIR_COMMON + /* wgsl */ `
var<workgroup> w_m: array<vec4f, ${tasks} * F4>;
var<workgroup> w_me: array<f32, ${tasks} * M>;
fn row(i: u32, live: bool, part: u32, t: u32, to: u32) {
  // a head's threads each take every eighth neighbour, and add up the scores by its element (s1) and
  // times the head's harmonics (s2)
  let N = UD.n; let K = UD.k; let h = t >> 3u; let c8 = t & 7u; let row = EL[i].x; let m0 = MOFF[h];
  let end = i * K + ${LIVE_ROW};
  ${q4((k) => `var b${k} = vec4f(0.0);`, ' ')} var y0 = vec4f(0.0); var y1 = vec4f(0.0); var y2 = 0.0;
  for (var at = i * K + c8${parts > 1 ? ' + 8u * part' : ''}; at < end; at += ${8 * parts}u) {
    let j = u32(IDX[at].x); let p = u32(IDX[at].y); let z = EL[j].y; let g = GP[2u * p]; let s = pairT(row + z, g.y, h);
    ${q4((k) => `b${k} += select(vec4f(0.0), vec4f(g.x * s.x), vec4u(z) == vec4u(${q4((c) => 4 * k + c + 'u', ', ')}));`, ' ')}
    let s2 = g.x * s.y * select(1.0, PAR[h], j < i); let m = p * M + m0;
    ${[0, 4].map((k) => `y${k / 4} += s2 * vec4f(${q4((c) => `f32(Y[m + ${k + c}u])`, ', ')});`).join(' ')} y2 += s2 * f32(Y[m + 8u]);
  }
  let types = arrayLength(&XE) / (5u * F4); var mx = vec4f(0.0);
  ${q4((k) => `if (types > ${4 * k}u) { ${headSum('b' + k)} for (var z = ${4 * k}u; z < min(types, ${4 * k + 4}u); z++) { mx += b${k}[z & 3u] * XE[(z * 5u + 2u) * F4 + t]; } }`)}
  SUM1x8(y0: vec4f, y1: vec4f, y2: f32);
  w_m[to * F4 + t] = mx;
  let count = MOFF[h + 1u] - m0;
  if (c8 < count) { w_me[to * M + m0 + c8] = select(y0, y1, c8 > 3u)[c8 & 3u]; }
  if (c8 == 0u && count == 9u) { w_me[to * M + m0 + 8u] = y2; }
}
`;
// backward: gq1 gk1 gv1 gq2 gk2 ahead of the normalization of q and k per head (linear: a part at a
// time), and gev. In workgroup memory (w_x [5 F][task], w_ge) for the teams that share a row; else a
// kernel of its own (rowBwdWGSL) puts them in GXA [N 5F] and GEVA [N M]
const ROW_BWD = (d, { parts, tasks }, apart = false) => EV_WGSL + /* wgsl */ `
@group(0) @binding(1) var<storage, read> IDX: array<vec2i>;
@group(0) @binding(2) var<storage, read> X: array<V4>;
@group(0) @binding(6) var<storage, read> G1N: array<V4>;
@group(0) @binding(7) var<storage, read> S: array<V2>;
@group(0) @binding(8) var<storage, read> TA: array<V4>;
@group(0) @binding(9) var<storage, read> TB: array<V4>;
${apart ? '' : `var<workgroup> w_x: array<H, ${tasks * 5} * F>;
var<workgroup> w_ge: array<f32, ${tasks} * M>;`}
fn row(i: u32, live: bool, part: u32, t: u32, to: u32) {
  let N = UD.n; let K = UD.k; let h = t >> 3u; let m = min(t, M - 1u); let e = MDA[m]; let evi = ev(i, m, N);
  var gq1 = vec4f(0.0); var gk1 = vec4f(0.0); var gv1 = vec4f(0.0); var gq2 = vec4f(0.0); var gk2 = vec4f(0.0); var gev = 0.0;
  ${overRow(/* wgsl */ `// the scores' cotangents towards i and towards j
    let to = select(0u, NH, back); let fro = NH - to; let b = p * SC + h; let x = j * 5u * F4 + t;
    let one = f32(on); let gi = one * vec2f(S[b + 2u * NH + to]); let gj = one * vec2f(S[b + 2u * NH + fro]);
    let w1 = vec4f(TA[p * F4 + t]); let w2 = vec4f(TB[p * F4 + t]);
    gq1 += gi.x * w1 * vec4f(X[x + F4]); gk1 += gj.x * w1 * vec4f(X[x]);
    gq2 += gi.y * w2 * vec4f(X[x + 4u * F4]); gk2 += gj.y * w2 * vec4f(X[x + 3u * F4]);
    gv1 += (one * f32(S[b + fro].x)) * vec4f(G1N[j * F4 + t]);
    gev += select(0.0, (ev(j, m, N) - evi) * ${ofS(d, 'p * SC + 4u * NH + e')}, on);`, { parts, count: LIVE_ROW })}
  let q = i * 5u * F4 + t; let inv = kept(i) + ${saveOffsets(d).inv}u + h; var gy = 0.0;
  ${['gq1', 'gk1', 'gv1', 'gq2', 'gk2'].map((g, c) => `${c === 2 ? '' : `let y${c} = vec4f(X[q + ${c}u * F4]); gy = dot(${g}, y${c}); ${headSum('gy', 1, 'f32')} ${g} = SAVE[inv + ${normOf(c)}u * NH] * (${g} - y${c} * (gy / f32(G)));
  `}${apart ? `GXA[q + ${c}u * F4] = V4(${g});` : q4((k) => `w_x[(${c}u * F + 4u * t + ${k}u) * ${tasks}u + to] = H(${g}.${'xyzw'[k]});`, ' ')}`).join('\n  ')}
  if (t < M) { ${apart ? 'GEVA[i * M + t]' : 'w_ge[to * M + t]'} = -2.0 * CDEG[e] * gev; }
}
`;
export function rowBwdWGSL(d) {
  return common(d) + PAIR_WGSL(d) + keptWGSL(d) + ROW_BWD(d, rowTasks(1, 1), true) + /* wgsl */ `
@group(0) @binding(3) var<storage, read> SAVE: array<f32>;
@group(0) @binding(4) var<storage, read_write> GXA: array<V4>;
@group(0) @binding(5) var<storage, read_write> GEVA: array<f32>;
@compute @workgroup_size(${d.F / 4})
fn main(@builtin(workgroup_id) wg: vec3u, @builtin(local_invocation_index) t: u32) {
  if (atom_id(wg) < UD.n) { row(atom_id(wg), true, 0u, t, 0u); }
}
`;
}

// The post block: x1 = x_in + mx, ev1 = ev + mev; x = rms(x1); x += mlp(silu(x)); x', u =
// mlp([x, l0(ev1)]) with l0 the degrees' norms; ev' = ev1 (1 + u). Then, but in the last layer, the
// next one's input x_in = lr x' + l0 x0 and its projections q1 k1 v1 q2 k2 (per head G x G, their
// weights after the block's: W [5 NH G(in) G(out)], WT [5 NH G(out) G(in)]; q and k RMS-normalized
// per head). SAVE keeps for the backward xn, z1, ev1, u, r1 and the norms' 1/rms (saveOffsets).
function postTile(d, S, A) {
  const R = d.F / 4, WG = R * S, SG = WG / 32, heads = Math.min(SG, d.NH), o = postOffsets(d), sv = saveOffsets(d);
  return { ...denseTile(S, A, 'V4'), ...atoms(A), o, sv, WG,
    // over the features, per atom
    total: (sum, of) => `var ${sum} = ${atoms(A).vec(of)};
  ${overThreads(WG, [sum, 'vec4f', 'w_sum'])} ${sum} /= ${S * d.F}.0;`,
    // count of the inputs q times a column of the weights from `at` per head, a subgroup each
    perHead: (count, stride, l0, then, [at, w, q] = [o.wet, 'WT', 'w_q']) => /* wgsl */ `for (var step = 0u; step < ${d.NH / heads}u; step++) {
    let eh = step * ${heads}u + (t >> 5u); let ehm = min(eh, NH - 1u); let lane = t & 31u; let col = ${at}u + ehm * ${stride}u;
    var u = vec4f(0.0);
    if (eh < NH) {
      for (var k = lane; k < ${count}u; k += 32u) { let at = col + k; u = fma(vec4f(${q}[k]), vec4f(f32(${w}[at >> 2u][at & 3u])), u); }
      ${l0}
    }
    ${then}
  }`,
    head: common(d) + PAIR_WGSL(d) + /* wgsl */ `
const FE = ${d.F + d.NH}u; const WG = ${WG}u; const R = ${R}u;
${keptWGSL(d)}@group(0) @binding(4) var<storage, read> WT: array<V4>;
fn WTf(k: u32) -> f32 { return f32(WT[k >> 2u][k & 3u]); }
fn sig(z: vec4f) -> vec4f { return 1.0 / (1.0 + exp(-z)); }
fn ev_cap_scale(s2: vec4f, r_on: f32, w: f32) -> vec4f {
  if (r_on <= 0.0) { return vec4f(1.0); }
  let r2 = r_on * r_on;
  let act = s2 > vec4f(r2);
  if (!any(act)) { return vec4f(1.0); }
  let r = sqrt(select(vec4f(r2), s2, act));
  let dr = r - r_on;
  let rc = r_on + dr / (1.0 + dr / w);
  return select(vec4f(1.0), rc / r, act);
}
fn ev_cap_fp(s2: vec4f, r_on: f32, w: f32) -> mat2x4<f32> {
  if (r_on <= 0.0) { return mat2x4<f32>(vec4f(1.0), vec4f(1.0)); }
  let r2 = r_on * r_on;
  let act = s2 > vec4f(r2);
  if (!any(act)) { return mat2x4<f32>(vec4f(1.0), vec4f(1.0)); }
  let r = sqrt(select(vec4f(r2), s2, act));
  let dr = r - r_on;
  let inv_t = 1.0 / (1.0 + dr / w);
  let rc = r_on + dr * inv_t;
  return mat2x4<f32>(select(vec4f(1.0), rc / r, act), select(vec4f(1.0), inv_t * inv_t, act));
}
var<workgroup> w_ev: array<f32, ${A} * M>;
var<workgroup> w_l0: array<vec4f, NH>;
var<workgroup> w_sum: array<vec4f, ${SG}>;
`,
  };
}
// The five projections in rounds. A head's features (8 threads) stay in one subgroup, so at most 4
// threads share a sum; with 8 to a sum in the post block, its threads make two teams of a matrix each.
const PROJ = (d, S, A) => {
  const SP = Math.min(S, 4), team = (d.F / 4) * SP, tile = denseTile(SP, A, 'vec4f', 'w_x');
  return { ...tile, rounds: S > SP ? [[0, 3], [1, 4], [2, 2]] : [[0], [1], [2], [3], [4]],
    sum: (v) => headSum(v, SP), place: `let fg = t % ${team}u / ${SP}u; let kp = t % ${SP}u;
  let h = fg >> 3u; let o = fg & 7u;`,
    of: (r, f = (c) => c) => (f(r[0]) === f(r.at(-1)) ? f(r[0]) + 'u' : `select(${f(r[0])}u, ${f(r.at(-1))}u, t >= ${team}u)`),
    lead: (r) => (r[1] === r[0] ? `t < ${team}u && kp == 0u` : 'kp == 0u') };
};
const normOf = (c) => c - (c > 2);   // the kept norms: of q1 k1 q2 k2

// The heads, at the end of the last post block: their hidden layer (inputs in SAVE for the backward, after
// the atoms' parts [N HP]) and final dense layers without bias. HO [N 4]: the energy's, charge's,
// Hirshfeld ratio's and C6 ratio's sums; webgpu-force.mjs adds the biases and per-element terms in
// float64. HW: W1 [FE][HP], from x2 and l0 (the last exchange block is in it) | b1 [2 HP] | w2 [2 HP].
const HEADS = (d, S, A) => {
  const { each, vec } = atoms(A), R = d.F / 4, H4 = d.HP / 4, SG = (R * S) / 32;
  // in rounds of R groups; when half a round is left, by twice the threads to a sum
  const rounds = [...Array(Math.ceil(H4 / R)).keys()].map((r) => ({ from: r * R, ...denseTile(H4 - r * R < R ? 2 * S : S, A, '', 'w_x') }));
  const ends = [d.HE, d.HE + d.HQ, d.HE + d.HQ + d.HA].map((v) => v / 4 + 'u');
  return { vars: /* wgsl */ `
@group(0) @binding(8) var<storage, read> HW: array<V4>;
@group(0) @binding(9) var<storage, read_write> HO: array<vec4f>;
var<workgroup> w_x: array<vec4f, F>;
var<workgroup> w_ho: array<mat4x4f, ${SG}>;`, main: /* wgsl */ `
  if (kp == 0u) { ${q4((c) => `w_x[fg * 4u + ${c}u] = ${vec((a) => `x2_${a}.${'xyzw'[c]}`)};`, ' ')} }
  workgroupBarrier();
  var sums = mat4x4f();
  ${rounds.map(({ from, place, times }) => /* wgsl */ `{
    ${place} let g = ${from}u + fg; let b1 = ${twoParts((k) => `vec4f(HW[${k}])`, (d.F + d.NH) * d.HP, d.HP, 'g')}; let w2 = ${twoParts((k) => `vec4f(HW[${k}])`, (d.F + d.NH + 2) * d.HP, d.HP, 'g')};
    ${each((a) => `var z_${a} = b1;`, ' ')}
    ${times('HW', [['z', 'g']], d.F, H4)}
    ${plusL0(A, 'z', 'HW', 'g', H4)}
    ${each((a) => `if (kp == 0u && i0 + ${a}u < N) { let at = kept(N) + i${a} * ${d.HP}u + 4u * g; ${q4((c) => `SAVE[at + ${c}u] = z_${a}.${'xyzw'[c]};`, ' ')} }`, '\n    ')}
    let v = select(vec4f(0.0), ${vec((a) => `dot(z_${a} * sig(z_${a}), w2)`)}, kp == 0u);
    sums[select(select(select(3u, 2u, g < ${ends[2]}), 1u, g < ${ends[1]}), 0u, g < ${ends[0]})] += v;
  }`).join('\n  ')}
  SUM1x32(${q4((c) => `sums[${c}]: vec4f`, ', ')});
  if ((t & 31u) == 0u) { w_ho[t >> 5u] = sums; }
  workgroupBarrier();
  if (t < ${A}u && i0 + t < N) {
    let all = ${[...Array(SG).keys()].map((s) => `w_ho[${s}]`).join(' + ')};
    HO[i0 + t] = vec4f(all[0][t], all[1][t], all[2][t], all[3][t]);
  }` };
};

export function postFwdWGSL(d, S, A, { last = false, tables = false } = {}) {
  const rows = rowTasks(S, A), { o, sv, WG, place, head, put, times, total, perHead, each, vec } = postTile(d, S, A), proj = PROJ(d, S, A), heads = HEADS(d, S, A);
  const keep = d.f16 ? 'let b = bitcast<vec2f>(V4(v)); SAVE[at + 2u * fg] = b.x; SAVE[at + 2u * fg + 1u] = b.y;'
    : q4((c) => `SAVE[at + 4u * fg + ${c}u] = v.${'xyzw'[c]};`, ' ');
  return head + /* wgsl */ `
var<workgroup> w_q: array<V4, ${last ? 'F' : '2 * F'}>;   // sx, then sz | xn
@group(0) @binding(1) var<storage, read> XP: array<vec4f>;
@group(0) @binding(2) var<storage, read> IDX: array<vec2i>;
@group(0) @binding(5) var<storage, read> Y: array<H>;
@group(0) @binding(7) var<storage, read_write> SAVE: array<f32>;
${tables ? /* wgsl */ `@group(0) @binding(3) var<storage, read> GP: array<vec4f>;
@group(0) @binding(6) var<storage, read> PT: array<vec4f>;
@group(0) @binding(8) var<storage, read> XE: array<vec4f>;
@group(0) @binding(10) var<storage, read> EL: array<vec2u>;
${ROW_FWD0(rows)}` : /* wgsl */ `@group(0) @binding(6) var<storage, read> S: array<V2>;
@group(0) @binding(10) var<storage, read> X: array<V4>;
${ROW_FWD(rows)}`}
${last ? heads.vars : `${tables ? '' : '@group(0) @binding(8) var<storage, read> X0: array<vec4f>;\n'}@group(0) @binding(9) var<storage, read_write> XN: array<V4>;
var<workgroup> w_eu: array<f32, ${A} * NH>;
var<workgroup> w_a1: array<vec4f, NH>;
var<workgroup> w_s1: array<vec4f, NH>;
var<workgroup> w_x: array<vec4f, F>;`}
fn keep(at: u32, fg: u32, v: vec4f) { ${keep} }
${TILE_MAIN(WG, A)}
  ${rows.all}
  ${place}
  ${each((a) => `let x1_${a} = XP[i${a} * R + fg] + ${rows.of((k) => `w_m[${k} * F4 + fg]`, a)};`)}
  ${total('ms', (a) => `dot(x1_${a}, x1_${a})`)}
  let r = inverseSqrt(ms + 1e-6);
  ${each((a) => `let xn_${a} = x1_${a} * r[${a}]; let sx_${a} = xn_${a} * sig(xn_${a});`)}
  ${put('sx')}${last ? '' : ' ' + put('xn', 'F + ')}
  for (var k = t; k < ${A}u * M; k += WG) {
    let ia = min(i0 + k / M, N - 1u);
    let ev1 = ${tables ? '' : 'ev(ia, k % M, N) + '}${rows.of((task) => `w_me[${task} * M + k]`, 0)};
    w_ev[k] = ev1;
    if (i0 + k / M < N) { SAVE[kept(ia) + ${sv.ev1}u + k % M] = ev1; }
  }
  workgroupBarrier();

  let b1 = ${twoParts((k) => `vec4f(WT[${k}])`, o.b1, d.F, 'fg')};
  ${each((a) => `var z1_${a} = b1;`, ' ')}
  ${times('WT', [['z1', `${o.w1 / 4}u + fg`]], d.F, d.F / 4)}
  if (t < NH) {
    var sl = vec4f(0.0);
    ${overHead(d, 't', `let ev4 = ${vec((a) => `w_ev[${a}u * M + m]`)}; sl += select(vec4f(0.0), ev4 * ev4, on);`)}
    let a1 = ev_cap_scale(sl, UD.cap_pre, UD.cap_w);
    let sl_cap = sl * a1 * a1;
    w_l0[t] = sl_cap * CDEG[t];
    ${last ? '' : 'w_a1[t] = a1; w_s1[t] = sl_cap;'}
  }
  workgroupBarrier();
  ${each((a) => `if (kp == 0u && i0 + ${a}u < N) {
    keep(kept(i${a}) + ${sv.xn}u, fg, xn_${a}); keep(kept(i${a}) + ${sv.z1}u, fg, z1_${a});
    if (fg == 0u) { SAVE[kept(i${a}) + ${sv.r1}u] = r[${a}]; }
  }
  let sz_${a} = z1_${a} * sig(z1_${a});`)}
  ${put('sz')}
  workgroupBarrier();

  let be = ${twoParts((k) => `vec4f(WT[${k}])`, o.be, last ? d.F : d.F + d.NH, 'fg')};
  ${each((a) => `var x2_${a} = xn_${a} + be;`, ' ')}
  ${last ? times('WT', [['x2', `${o.w2 / 4}u + fg`]], d.F, d.F / 4) : `${times('WT', [['x2', `${o.w2 / 4}u + fg`], ['x2', `${o.we / 4}u + fg`, 'F + ']], d.F, (d.F + d.NH) / 4)}
  ${plusL0(A, 'x2', 'WT', `${o.we / 4}u + fg`, (d.F + d.NH) / 4)}`}
  ${last ? heads.main : /* wgsl */ `
  ${perHead(2 * d.F, 2 * d.F + d.NH, 'if (lane < NH) { u = fma(w_l0[lane], vec4f(WTf(col + 2u * F + lane)), u); }', `SUM1x32(u: vec4f); u += WTf(${o.be}u + F + ehm) + WTf(${o.be}u + FE + F + ehm);
    if (lane == 0u && eh < NH) {
      let a1 = w_a1[eh]; let g = 1.0 + u;
      let a2 = ev_cap_scale(g * g * w_s1[eh], UD.cap_post, UD.cap_w);
      let eff = a1 * g * a2;
      for (var a = 0u; a < ${A}u; a++) { w_eu[a * NH + eh] = eff[a]; if (i0 + a < N) { SAVE[kept(i0 + a) + ${sv.eu}u + eh] = u[a]; } }
    }`)}
  ${each((a) => `x2_${a} = UD.lr * x2_${a} + UD.l0 * ${tables ? 'XP' : 'X0'}[(N + i${a}) * R + fg];`, ' ')}
  if (kp == 0u) { ${each((a) => `if (i0 + ${a}u < N) { ${q4((c) => `SAVE[i${a} * F + 4u * fg + ${c}u] = x2_${a}.${'xyzw'[c]};`, ' ')} }`, ' ')} }
  ${proj.put('x2')}
  workgroupBarrier();
  for (var k = t; k < ${A * d.M / 4}u; k += WG) {
    let a = k / (M / 4u); let m = 4u * k;
    if (i0 + a < N) { XN[N * 5u * R + i0 * (M / 4u) + k] = V4(${q4((c) => `H(w_ev[m + ${c}u] * w_eu[a * NH + MDA[(m + ${c}u) % M]])`, ', ')}); }
  }
  { ${proj.place}
  ${proj.rounds.map((r) => /* wgsl */ `{
    let c = ${proj.of(r)}; ${each((a) => `var p_${a} = vec4f(0.0);`, ' ')}
    ${proj.times('WT', [['p', `${o.total / 4}u + (c * NH + h) * G * 8u + o`, 'h * G + ']], d.G, 8)}
    ${r[0] === 2 ? '' : `var ms = ${vec((a) => `dot(p_${a}, p_${a})`)}; ${proj.sum('ms')}
    let r = inverseSqrt(ms / f32(G) + 1e-6);
    ${each((a) => `p_${a} *= r.${'xyzw'[a]};`, ' ')}`}
    if (${proj.lead(r)}) {
      ${each((a) => `if (i0 + ${a}u < N) { XN[(i${a} * 5u + c) * R + fg] = V4(p_${a});${r[0] === 2 ? '' : ` if (o == 0u) { SAVE[kept(i${a}) + ${sv.inv}u + ${proj.of(r, normOf)} * NH + h] = r.${'xyzw'[a]}; }`} }`, '\n      ')}
    }
  }`).join('\n  ')}
  }`}
}
`;
}

// The post block's backward: (gx_out, gev_out) -> G1 = gx1 [N F] | gev1 [N M]. Ahead of it the
// projections' backward: from the next layer's attention, gq1 ... gk2 (GXA) and gev (GEVA), and its
// post block (G1N). In the last layer (first) the heads': GH [N 4], the energy's cotangents at the
// four sums (lr: made here, from the long range and the charges), and HT, W1's part for x2 transposed [HP][F] | w2 [2 HP] | its rows for l0 [NH][HP].
export function postBwdWGSL(d, S, A, first = false, lr = false, forceApart = false) {
  const rows = rowTasks(S, A), apart = rows.parts === 1 || forceApart, { o, sv, WG, place, head, put, times, total, perHead, each, vec } = postTile(d, S, A), G = d.G, ins = first ? d.HP : d.F + d.NH;
  const inX = first ? denseTile(S, A, 'V4', 'w_x') : denseTile(S, A, '', '', atoms(A), (k) => vec((a) => (apart ? `f32(GXA[i${a} * 5u * F + ${k}])`
    : rows.of((task) => `f32(w_x[(${k}) * ${rows.tasks}u + ${task}])`, a))));
  return head + /* wgsl */ `
var<workgroup> w_q: array<V4, ${first ? 'F' : 'FE'}>;   // the cotangents of (x', u), then of sz
var<workgroup> w_c1: array<vec4f, NH>;
${first ? '' : `var<workgroup> w_gev: array<f32, ${A} * M>;
var<workgroup> w_ae: array<vec4f, NH>;
var<workgroup> w_b0: array<vec4f, NH>;`}
@group(0) @binding(3) var<storage, ${first ? 'read' : 'read_write'}> SAVE: array<f32>;
@group(0) @binding(5) var<storage, read_write> G1: array<H>;
${first ? `const HP = ${d.HP}u;
${lr ? /* wgsl */ `@group(0) @binding(1) var<storage, read> LRO: array<f32>;
@group(0) @binding(7) var<storage, read> HO: array<f32>;
@group(0) @binding(8) var<storage, read> PA: array<f32>;
var<workgroup> w_s: array<f32, ${WG / 32}>;${HEADS_BACK}` : '@group(0) @binding(1) var<storage, read> GH: array<vec4f>;'}
@group(0) @binding(6) var<storage, read> HT: array<V4>;
var<workgroup> w_x: array<V4, HP>;
fn gevo(a: u32, b: u32, m: u32) -> f32 { return 0.0; }` : `
${apart ? /* wgsl */ `@group(0) @binding(1) var<storage, read> GXA: array<H>;
@group(0) @binding(2) var<storage, read> GEVA: array<f32>;
@group(0) @binding(6) var<storage, read> G1N: array<V4>;` : ROW_BWD(d, rows)}
fn gevo(a: u32, i: u32, m: u32) -> f32 {
  let k = UD.n * F + i * M + m; let b = a * M + m;
  return f32(G1N[k >> 2u][k & 3u]) + ${apart ? 'GEVA[i * M + m]' : rows.of((task) => `w_ge[${task} * M + b]`, 0)};
}`}
fn load(at: u32, fg: u32) -> vec4f { return ${d.f16 ? 'vec4f(bitcast<V4>(vec2f(SAVE[at + 2u * fg], SAVE[at + 2u * fg + 1u])))' : `vec4f(${q4((c) => `SAVE[at + 4u * fg + ${c}u]`, ', ')})`}; }
fn dsilu(z: vec4f) -> vec4f { let g = sig(z); return g * (1.0 + z * (1.0 - g)); }
${TILE_MAIN(WG, A)}
  ${first ? /* wgsl */ `${lr ? overAtoms('sum', 'LRO[i * 8u + 2u]', 'N', WG) : ''}
  ${each((a) => `let gh_${a} = ${lr ? `heads_back(i${a}, sum / f32(N))` : `GH[i${a}]`};`, ' ')}
  for (var c = t; c < HP; c += WG) {
    let ch = select(select(select(3u, 2u, c < ${d.HE + d.HQ + d.HA}u), 1u, c < ${d.HE + d.HQ}u), 0u, c < ${d.HE}u);
    let gc = ${vec((a) => `gh_${a}[ch]`)};
    let z = ${vec((a) => `SAVE[kept(N) + i${a} * HP + c]`)};
    let k = HP * F + c; let w2 = f32(HT[k >> 2u][k & 3u]) + f32(HT[(k + HP) >> 2u][k & 3u]);
    w_x[c] = V4(gc * w2 * dsilu(z));
  }
  workgroupBarrier();` : apart ? '' : rows.all}
  ${place}
  ${each((a) => `var gx_${a} = ${first ? 'vec4f(0.0)' : `vec4f(G1N[i${a} * R + fg])`};`, ' ')}
  ${first ? inX.times('HT', [['gx', 'fg']], d.HP, d.F / 4) : `let h = fg >> 3u; let row = ${o.total / 4}u + h * G * 8u + (fg & 7u);
  ${inX.times('WT', [0, 1, 2, 3, 4].map((c) => ['gx', `row + ${c * d.NH * G * 8}u`, `(${c}u * NH + h) * G + `]), G, 8)}
  ${each((a) => `gx_${a} *= UD.lr;`, ' ')}`}
  ${put('gx')}
  ${each((a) => `var gz_${a} = vec4f(0.0);`, ' ')}
  ${first ? /* wgsl */ `for (var k = t; k < ${A}u * M; k += WG) {
    let ia = min(i0 + k / M, N - 1u);
    w_ev[k] = SAVE[kept(ia) + ${sv.ev1}u + k % M];
  }
  workgroupBarrier();
  if (t < NH) {
    var s0 = vec4f(0.0);
    ${overHead(d, 't', `let e4 = ${vec((a) => `w_ev[${a}u * M + m]`)}; s0 += select(vec4f(0.0), e4 * e4, on);`)}
    let c1 = ev_cap_fp(s0, UD.cap_pre, UD.cap_w);
    w_c1[t] = 2.0 * c1[0] * c1[1];
  }` : /* wgsl */ `for (var k = t; k < ${A}u * M; k += WG) {
    let ia = min(i0 + k / M, N - 1u); let m = k % M;
    w_ev[k] = SAVE[kept(ia) + ${sv.ev1}u + m];
    w_gev[k] = gevo(k / M, ia, m);
  }
  workgroupBarrier();
  if (t < NH) {
    var s0 = vec4f(0.0); var D = vec4f(0.0);
    ${overHead(d, 't', `let e4 = ${vec((a) => `w_ev[${a}u * M + m]`)}; let g4 = ${vec((a) => `w_gev[${a}u * M + m]`)}; s0 += select(vec4f(0.0), e4 * e4, on); D += select(vec4f(0.0), g4 * e4, on);`)}
    let c1 = ev_cap_fp(s0, UD.cap_pre, UD.cap_w);
    let al1 = c1[0]; let fp1 = c1[1];
    let g = 1.0 + ${vec((a) => `SAVE[kept(i${a}) + ${sv.eu}u + t]`)};
    let c2 = ev_cap_fp(g * g * s0 * al1 * al1, UD.cap_post, UD.cap_w);
    let al2 = c2[0]; let fp2 = c2[1];
    w_q[F + t] = V4(al1 * fp2 * D);
    w_ae[t] = al1 * g * al2;
    w_c1[t] = 2.0 * al1 * fp1;
    let safe_s0 = select(vec4f(1.0), s0, s0 > vec4f(0.0));
    w_b0[t] = select(vec4f(0.0), (g * D / safe_s0) * (fp1 * fp2 - al1 * al2), s0 > vec4f(0.0));
  }
  workgroupBarrier();
  ${times('WT', [['gz', `${o.w2 / 4}u + fg`, '', d.F / 4], ['gx', `${o.we / 4}u + fg`]], ins, ins / 4)}`}
  ${perHead(ins, ins, '', `SUM1x32(u: vec4f); u *= CDEG[ehm];
    if (lane == 0u && eh < NH) { w_l0[eh] = u; }`, first ? [(d.F + 2) * d.HP, 'HT', 'w_x'] : undefined)}
  workgroupBarrier();
  for (var k = t; k < ${A}u * M; k += WG) {
    let a = k / M; let m = k % M; let gi = i0 + a; let e = MDA[m];
    if (gi < N) {
      G1[N * F + gi * M + m] = H(${first ? 'w_ev[k] * w_c1[e][a] * w_l0[e][a]' : 'w_gev[k] * w_ae[e][a] + w_ev[k] * (w_c1[e][a] * w_l0[e][a] + w_b0[e][a])'});
    }
  }
  ${first ? `${times('WT', [['gz', `${o.w2 / 4}u + fg`]], d.F, d.F / 4)}
  workgroupBarrier();` : ''}
  ${each((a) => `gz_${a} *= dsilu(load(kept(i${a}) + ${sv.z1}u, fg));`, ' ')}
  ${put('gz')}
  workgroupBarrier();

  ${each((a) => `var gn_${a} = vec4f(0.0);`, ' ')}
  ${times('WT', [['gn', `${o.w1 / 4}u + fg`]], d.F, d.F / 4)}
  ${each((a) => `let xn_${a} = load(kept(i${a}) + ${sv.xn}u, fg); gn_${a} = gx_${a} + gn_${a} * dsilu(xn_${a});`)}
  ${total('mg', (a) => `dot(gn_${a}, xn_${a})`)}
  ${each((a) => `let v_${a} = SAVE[kept(i${a}) + ${sv.r1}u] * (gn_${a} - xn_${a} * mg[${a}]);
  if (kp == 0u && i0 + ${a}u < N) { ${q4((c) => `G1[i${a} * F + fg * 4u + ${c}u] = H(v_${a}.${'xyzw'[c]});`, ' ')} }`)}${first ? '' : /* wgsl */ `
  // layer 0 by element: also their products with the elements' values, summed over half a head. SAVE ends
  // with the values [types F] and these [N types 2 NH]
  let end = kept(N); let types = (arrayLength(&SAVE) - end) / (F + N * 2u * NH);
  for (var z = 0u; z < types; z++) {
    let v = end + z * F + 4u * fg; let ve = vec4f(SAVE[v], SAVE[v + 1u], SAVE[v + 2u], SAVE[v + 3u]);
    var ge = ${vec((a) => `dot(v_${a}, ve)`)}; SUM${S}x4(ge: vec4f);
    if (kp == 0u && (fg & 3u) == 0u) { ${each((a) => `if (i0 + ${a}u < N) { SAVE[end + types * F + (i${a} * types + z) * 2u * NH + (fg >> 2u)] = ge[${a}]; }`, ' ')} }
  }`}
}
`;
}

// Double-float arithmetic (a value is hi + lo, two float32s). opq(x) is x through an XOR with a
// run-time 0: Metal compiles WGSL with fast math, which reassociates sums and so folds the error
// terms of these transforms to 0; every step goes through opq, which it cannot see through.
const DD = (zero) => /* wgsl */ `
fn opq(x: f32) -> f32 { return bitcast<f32>(bitcast<u32>(x) ^ ${zero}); }
fn two_sum(a: f32, b: f32) -> vec2f {
  let s = opq(a + b); let bb = opq(s - a);
  return vec2f(s, opq(opq(a - opq(s - bb)) + opq(b - bb)));
}
fn fast_two_sum(a: f32, b: f32) -> vec2f { let s = opq(a + b); return vec2f(s, opq(b - opq(s - a))); }
fn two_prod(a: f32, b: f32) -> vec2f { let p = opq(a * b); return vec2f(p, opq(fma(a, b, -p))); }
fn dd_add(a: vec2f, b: vec2f) -> vec2f {
  let s = two_sum(a.x, b.x);
  return fast_two_sum(s.x, opq(opq(s.y + a.y) + b.y));
}
fn dd_mul(a: vec2f, b: vec2f) -> vec2f {
  let p = two_prod(a.x, b.x);
  return fast_two_sum(p.x, opq(p.y + opq(opq(a.x * b.y) + opq(a.y * b.x))));
}
fn dd_mulf(a: vec2f, b: f32) -> vec2f { let p = two_prod(a.x, b); return fast_two_sum(p.x, opq(p.y + opq(a.y * b))); }
`;

// ---- the long range (every pair within its cutoff) --------------------------------------------
// LU: n, a run-time 0 (opq), the total charge. PA per atom [N 8]: the charge head's bias plus its
// per-element shift, the Hirshfeld and C6 heads' likewise, the free-atom polarizability and C6, the
// energy scale. QA per atom [N 4]: charge q, polarizability a, a / C6 and 1 / a, of which a pair's C6 is
// 2 / (u_i v_j + v_i u_j).
const LR_HEAD = /* wgsl */ `
struct LRD { n: u32, zero: u32, charge: f32, pad: f32 }
@group(0) @binding(0) var<uniform> LU: LRD;
`;

// [v, type, w, 'max']: the variable v summed, or its most, over a workgroup of WG threads, by way of w [WG / 32]
const overThreads = (WG, ...vars) => /* wgsl */ `${vars.map(([v, type, , op = '']) => `SUM${op.toUpperCase()}1x32(${v}: ${type});`).join(' ')}
  if ((t & 31u) == 0u) { ${vars.map(([v, , w]) => `${w}[t >> 5u] = ${v};`).join(' ')} }
  workgroupBarrier();
  ${vars.map(([v, , w, op]) => `${v} = ${[...Array(WG / 32).keys()].map((k) => `${w}[${k}]`).reduce((a, b) => (op ? `${op}(${a}, ${b})` : `${a} + ${b}`))};`).join(' ')}`;
// `of` (of atom i) summed over all atoms by a workgroup of WG threads
const overAtoms = (sum, of, n, WG) => `var ${sum} = 0.0;
  for (var i = t; i < ${n}; i += ${WG}u) { ${sum} += ${of}; }
  ${overThreads(WG, [sum, 'f32', 'w_s'])}`;
// An atom's QA from the heads HO, `shift` the charges' for the total charge; and the heads' cotangents:
// the energy's per-element scale, dE/dq less its mean (the shift's), the ratios' through their abs and
// free-atom values
const CHARGES = /* wgsl */ `
fn raw_charge(i: u32) -> f32 { return HO[i * 4u + 1u] + PA[i * 8u]; }
fn charges(i: u32, shift: f32) -> vec4f {
  let a = abs(HO[i * 4u + 2u] + PA[i * 8u + 1u]) * PA[i * 8u + 3u]; let c6 = abs(HO[i * 4u + 3u] + PA[i * 8u + 2u]) * PA[i * 8u + 4u];
  return vec4f(raw_charge(i) + shift, a, select(1e12, a / c6, c6 > 0.0), select(1e12, 1.0 / a, a > 0.0));
}`, HEADS_BACK = /* wgsl */ `
fn heads_back(i: u32, mean: f32) -> vec4f {
  return vec4f(PA[i * 8u + 5u], LRO[i * 8u + 2u] - mean, sign(HO[i * 4u + 2u] + PA[i * 8u + 1u]) * LRO[i * 8u + 3u] * PA[i * 8u + 3u],
    sign(HO[i * 4u + 3u] + PA[i * 8u + 2u]) * LRO[i * 8u + 4u] * PA[i * 8u + 4u]);
}`;

// For the long range by blocks, one workgroup each: the charges, and GH [N 4], the heads' cotangents.
// lrSg4WGSL and the last post block's backward make their own.
const LR_ATOMS = (vars, of, then) => LR_HEAD + /* wgsl */ `
@group(0) @binding(1) var<storage, read> HO: array<f32>;
@group(0) @binding(2) var<storage, read> PA: array<f32>;
var<workgroup> w_s: array<f32, 4>;
${vars}
@compute @workgroup_size(128)
fn main(@builtin(local_invocation_index) t: u32) {
  let n = LU.n;
  ${overAtoms('sum', of, 'n', 128)}
  for (var i = t; i < n; i += 128u) { ${then} }
}
`;
export const lrPrepWGSL = () => LR_ATOMS('@group(0) @binding(3) var<storage, read_write> QA: array<vec4f>;' + CHARGES, 'raw_charge(i)', 'QA[i] = charges(i, (LU.charge - sum) / f32(n));');
export const lrFinishWGSL = () => LR_ATOMS(`@group(0) @binding(3) var<storage, read> LRO: array<f32>;
@group(0) @binding(4) var<storage, read_write> GH: array<vec4f>;` + HEADS_BACK, 'LRO[i * 8u + 2u]', 'GH[i] = heads_back(i, sum / f32(n));');

// from the long range's table (per interval two cubics c0 c1 c2 c3) at r: the electrostatic potential ph
// and its slope dph
const PHI_AT = /* wgsl */ `let tt = r * INV_PHS; let i0 = min(u32(tt), NI - 1u); let u = tt - f32(i0);
        let cf = PHI[2u * i0]; let ph = fma(u, fma(u, fma(u, cf.w, cf.z), cf.y), cf.x); let dph = fma(u, fma(3.0 * u, cf.w, 2.0 * cf.z), cf.y) * INV_PHS;`;

// One long-range pair, atom i's at d = xj - xi: energy, force and the cotangents g of i's charge,
// a / C6, 1 / a and a (by the damping alone; dqac puts them together). sym: the pair is visited
// once, so all of its energy and j's share too (w_fg: force and charge, w_gj: the other three).
// Dispersion: -C6 / R^6 (e6 + 5 y e8 + 245 / 8 y^2 e10), with x = (p / R)^2, y = gamma / R^2 and
// e_n = 1 / (1 + x^(n / 2)).
const lrPair = ({ vir = false, sym = false } = {}) => /* wgsl */ `
        let invR = inverseSqrt(r2); let r = r2 * invR;
        ${PHI_AT}
        var gi = vec4f(KE * qj.x * ph, 0.0, 0.0, 0.0);
        var epair = qi.x * gi.x; var dEdr = KE * qi.x * qj.x * dph;
        if (r2 < DCUT2) {
          let D = qi.z * qj.w + qi.w * qj.z; let s = 0.5 * (qi.y + qj.y);
          let invDs = 1.0 / (D * s); let invD = invDs * s;
          let a17 = exp2(log2(s) * (1.0 / 7.0)); let rv = FS * a17; let p = (GSC * 5.08) * a17;
          let gm = fma(fma(fma(B3, rv, B2), rv, B1), rv, B0); let dgm = fma(fma(3.0 * B3, rv, 2.0 * B2), rv, B1);
          let iR = BOHR * invR; let iR2 = iR * iR;
          let x = p * p * iR2; let x2 = x * x; let y = 2.0 * gm * gm * iR2;
          let d6 = fma(x2, x, 1.0); let d8 = fma(x2, x2, 1.0); let d10 = fma(x2 * x2, x, 1.0);
          let d68 = d6 * d8; let all = 1.0 / (d68 * d10);
          let e6 = all * d8 * d10; let e8 = all * d6 * d10; let e10 = all * d68;
          let w8 = 5.0 * e8; let w10 = 30.625 * y * e10; let t8 = y * w8; let t10 = y * w10;
          let T = e6 + t8 + t10; let h = 6.0 * e6 * e6 + 8.0 * t8 * e8 + 10.0 * t10 * e10;
          let cw = PHI[2u * i0 + 1u];   // the switch to 0 at the cutoff
          let c = (2.0 * HARTREE) * invD * iR2 * iR2 * iR2; let k = c * fma(u, fma(u, fma(u, cw.w, cw.z), cw.y), cw.x);
          let edisp = -k * T;
          epair += edisp;
          ed += ${sym ? 'edisp' : '0.5 * edisp'};
          dEdr += k * h * invR - c * T * (fma(u, fma(3.0 * u, cw.w, 2.0 * cw.z), cw.y) * INV_PHS);
          let kd = k * T * invD;
          let ks = k * (6.0 * e6 + 8.0 * t8 + 10.0 * t10 - h - 4.0 * gm * dgm * rv * iR2 * (w8 + 2.0 * w10)) * (invDs * D * (1.0 / 14.0));
          gi = vec4f(gi.x, kd * qj.w, kd * qj.z, ks);${sym ? '\n          gj_j += vec3f(kd * qi.w, kd * qi.z, ks);' : ''}
        }
        g += gi; ec += ${sym ? 'epair' : '0.5 * epair'};
        let fv = (dEdr * invR) * d;
        gr -= fv;${sym ? ' fg_j += vec4f(fv, KE * qi.x * ph);' : ''}${vir ? ` vr += ${sym ? '' : '0.5 * '}r * dEdr;` : ''}`;

// A cell: its vectors (hi + lo) and their reciprocals as they are, with cur (their scale, hi and lo, the
// volume, the scale at which the rows were made), and at scale 1; the barostat's constants (volume at
// scale 1, pressure, kT, compressibility dt / tau) and limits (scale from, to, 2.2 longest vectors, on)
const PBC_STRUCT = /* wgsl */ `
struct PbcState {
  hi: array<vec4f, 3>, lo: array<vec4f, 3>, inv: array<vec4f, 3>, cur: vec4f,
  hi0: array<vec4f, 3>, lo0: array<vec4f, 3>, inv0: array<vec4f, 3>, baro: vec4f, lim: vec4f,
}
`;
// the nearest image of a displacement (and of one in two parts, hi + lo); pbc is 'box' for a cell whose
// vectors lie along x, y and z, 'cell' for any other, false without one. along: f times the vectors
const along = (pbc, of = 'hi') => (pbc === 'box' ? `f * vec3f(PBC.${of}[0].x, PBC.${of}[1].y, PBC.${of}[2].z)` : `(f.x * PBC.${of}[0].xyz + f.y * PBC.${of}[1].xyz + f.z * PBC.${of}[2].xyz)`);
const PBC_MIC = (pbc, bind = 5) => pbc ? PBC_STRUCT + /* wgsl */ `@group(0) @binding(${bind}) var<storage, read> PBC: PbcState;
fn fractions(d: vec3f) -> vec3f { return ${pbc === 'box' ? 'd * vec3f(PBC.inv[0].x, PBC.inv[1].y, PBC.inv[2].z)' : 'vec3f(dot(d, PBC.inv[0].xyz), dot(d, PBC.inv[1].xyz), dot(d, PBC.inv[2].xyz))'}; }
fn mic(d: vec3f) -> vec3f { let f = round(fractions(d)); return d - ${along(pbc)}; }
fn mic_hl(hi: vec3f, lo: vec3f) -> vec3f { let f = round(fractions(hi + lo)); return (hi - ${along(pbc)}) + (lo - ${along(pbc, 'lo')}); }
` : '';

// Boxes around 32 atoms, a subgroup's (under PBC around their images nearest to its first), and the least
// distance squared between the atoms of two whose middles lie d apart, `half` their half sides' sum: in
// a tilted cell the most that a pair of its faces tells
const BOXES = (pbc) => /* wgsl */ `
struct Box { mid: vec3f, half: vec3f }
fn box_of(p: vec3f) -> Box {
  ${pbc ? 'let at = LANE(p: vec3f, 0u); let d = mic(p - at);' : 'let at = vec3f(0.0); let d = p;'}
  var lo = d; var hi = d; SUMMIN1x32(lo: vec3f); SUMMAX1x32(hi: vec3f);
  return Box(at + 0.5 * (lo + hi), 0.5 * (hi - lo));
}
fn apart2(d: vec3f, half: vec3f) -> f32 {
  ${pbc === 'cell' ? /* wgsl */ `let inv = mat3x3f(PBC.inv[0].xyz, PBC.inv[1].xyz, PBC.inv[2].xyz); let f = d * inv;
  let g = max(vec3f(0.0), abs(f - round(f)) - half * mat3x3f(abs(inv[0]), abs(inv[1]), abs(inv[2])));
  let far = g * g / vec3f(dot(inv[0], inv[0]), dot(inv[1], inv[1]), dot(inv[2], inv[2]));
  return max(far.x, max(far.y, far.z));` : `let g = max(vec3f(0.0), abs(${pbc ? 'mic(d)' : 'd'}) - half); return dot(g, g);`}
}
`;

const LR_COMMON = (c, qa = 'read') => LR_HEAD + DD('LU.zero') + PBC_MIC(c.pbc, 5) + /* wgsl */ `
const KE: f32 = ${fl(c.ke)}; const HARTREE: f32 = ${fl(c.hartree)}; const BOHR: f32 = ${fl(c.bohr)};
const RCL2: f32 = ${fl(c.rcLr ** 2)}; const DCUT2: f32 = ${fl(c.dcut ** 2)};
const INV_PHS: f32 = ${fl(1 / c.phs)}; const NI = ${c.intervals}u;
const FS: f32 = ${fl(c.fs)}; const GSC: f32 = ${fl(c.gsc)};
const B0: f32 = ${fl(c.gamma[0])}; const B1: f32 = ${fl(c.gamma[1])}; const B2: f32 = ${fl(c.gamma[2])}; const B3: f32 = ${fl(c.gamma[3])};
@group(0) @binding(1) var<storage, read> POS: array<vec4f>;
@group(0) @binding(2) var<storage, ${qa}> QA: array<vec4f>;
@group(0) @binding(3) var<storage, read> PHI: array<vec4f>;
@group(0) @binding(4) var<storage, read_write> LRO: array<f32>;

// dE / d(charge, polarizability, C6) from a pair sum's cotangents g and the atom's q = QA
fn dqac(g: vec4f, q: vec4f) -> vec3f { return vec3f(g.x, g.w + q.w * (g.y * q.z - g.z * q.w), -g.y * q.z * q.z * q.w); }
`;

// The images of a pair in a cell less than two cutoffs wide: near is the nearest, and IMAGES goes on
// along each vector to the next, on its other side, and across less than one cutoff to the one after
// (images: 1, 2 or 3 of them along each). images_of: those within reach, a bit each.
const PAIR_IMAGES = ({ pbc, images: [a, b, c] }) => {
  const box = pbc === 'box', to = [0, -1, 1], all = Array.from({ length: a * b * c }, (_, k) => [k % a, Math.floor(k / a) % b, Math.floor(k / (a * b))]);
  return /* wgsl */ `
const IMAGES = array<vec3f, ${all.length}>(${all.map((v) => `vec3f(${v.map((k) => to[k]).join(', ')})`).join(', ')});
var<private> near: vec3f; var<private> side: vec3f;
fn image(k: u32) -> vec3f {
  let f = side * IMAGES[k];
  return near + ${along(pbc)};
}
fn images_of(d: vec3f) -> u32 {
  near = mic(d);
  side = select(vec3f(-1.0), vec3f(1.0), fractions(near) >= vec3f(0.0));
  ${box ? `let f = side; let x = ${along(pbc)}; ${to.map((k, i) => `let s${i} = (near + ${k}.0 * x) * (near + ${k}.0 * x);`).join(' ')}` : ''}
  return ${all.map((v, k) => `select(0u, ${2 ** k}u, ${box ? v.map((i, c) => `s${i}.${'xyz'[c]}`).join(' + ') : `dot(image(${k}u), image(${k}u))`} < RCL2)`).join(' | ')};
}
`;
};

// Every pair twice, for small systems and cells: four atoms per workgroup, a subgroup each, that share 64
// atoms at a time in workgroup memory; with the charges, which QA keeps
export function lrSg4WGSL(c) {
  return LR_COMMON(c, 'read_write') + (c.images ? PAIR_IMAGES(c) : '') + /* wgsl */ `
${c.pbc ? '@group(0) @binding(6) var<storage, read_write> VIR: array<f32>;' : ''}
@group(0) @binding(7) var<storage, read> HO: array<f32>;
@group(0) @binding(8) var<storage, read> PA: array<f32>;
@group(0) @binding(9) var<storage, read_write> EC: array<vec4f>;
var<workgroup> w_s: array<f32, 4>;${CHARGES}
var<workgroup> w_pos: array<vec4f, 64>;
var<workgroup> w_qa: array<vec4f, 64>;
@compute @workgroup_size(128)
fn main(@builtin(workgroup_id) wg: vec3u, @builtin(local_invocation_index) t: u32) {
  let n = LU.n;
  let sg = t >> 5u; let lane = t & 31u;
  let i = (wg.x + wg.y * 65535u) * 4u + sg;
  let live = i < n;
  let ic = min(i, n - 1u);
  ${overAtoms('sum', 'raw_charge(i)', 'n', 128)}
  let shift = (LU.charge - sum) / f32(n); let pi = POS[ic].xyz; let qi = charges(ic, shift);
  var g = vec4f(0.0); var gr = vec3f(0.0); var ec = 0.0; var ed = 0.0;${c.pbc ? ' var vr = 0.0;' : ''}
  for (var base = 0u; base < n; base += 64u) {
    if (t < 64u) {
      let idx = min(base + t, n - 1u);
      w_pos[t] = POS[idx]; w_qa[t] = charges(idx, shift);
    }
    workgroupBarrier();
    if (live) {
      let m = min(64u, n - base);
${c.images ? /* wgsl */ `      var q = lane; var at = 0u; var left = 0u;
      loop {   // each thread goes on to its next atom with images within reach, then all take one image
        while (left == 0u && q < m) {
          left = images_of(w_pos[q].xyz - pi) & select(0xffffffffu, 0xfffffffeu, base + q == i);
          at = q; q += 32u;
        }
        if (left == 0u) { break; }
        let d = image(firstTrailingBit(left)); left &= left - 1u; let r2 = dot(d, d);
        let qj = w_qa[at];` : /* wgsl */ `      for (var q = lane; q < m; q += 32u) {
        let j = base + q;
        if (j == i) { continue; }
        let d = ${c.pbc ? 'mic(w_pos[q].xyz - pi)' : 'w_pos[q].xyz - pi'};
        let r2 = dot(d, d);
        if (!(r2 < RCL2)) { continue; }
        let qj = w_qa[q];`}
${lrPair({ vir: c.pbc })}
      }
    }
    workgroupBarrier();
  }
  var e = vec2f(ec, 0.0);
  for (var o = 1u; o < 32u; o = o << 1u) { e = dd_add(e, LANE(e: vec2f, lane ^ o)); }
  SUM1x32(g: vec4f, gr: vec3f, ed: f32${c.pbc ? ', vr: f32' : ''}); let gs = dqac(g, qi);
  if (live && lane == 0u) {
    QA[i] = qi;
    ${lrOut('i', 'e', 'gs', 'gr')}
    EC[i] = vec4f(0.0, 0.0, 0.0, ed);
    ${c.pbc ? 'VIR[i] = vr;' : ''}
  }
}
`;
}

// an atom's long range at place `at` of LRO: energy (double-float), cotangents, force (and, in lrSym's
// parts, the dispersion energy and under PBC the virial)
const lrPartStride = (pbc) => (pbc ? 10 : 9);
const lrOut = (at, e, g, f, vir, disp) => {
  const stride = disp ? lrPartStride(vir) : (vir ? 9 : 8);
  const dOff = vir ? 9 : 8;
  return /* wgsl */ `let o = (${at}) * ${stride}u;
      LRO[o] = ${e}.x; LRO[o + 1u] = ${e}.y; LRO[o + 2u] = ${g}.x; LRO[o + 3u] = ${g}.y; LRO[o + 4u] = ${g}.z;
      LRO[o + 5u] = ${f}.x; LRO[o + 6u] = ${f}.y; LRO[o + 7u] = ${f}.z;${vir ? ` LRO[o + 8u] = ${vir};` : ''}${disp ? ` LRO[o + ${dOff}u] = ${disp};` : ''}`;
};

// Every pair once, by pairs of B-atom blocks bi <= bj, a subgroup's 32 atoms against 32 of the other
// block at a time (inside a block, two sets of 32 take half of their pairs each). LRO [blocks][N] here
// holds what each block's atoms give each atom, for lrSumWGSL to add up. Sets of 32 too far
// apart are skipped. Without a cell, for those past the dispersion's cutoff the charges alone are taken, in
// full blocks within reach without tests.
export function lrSymWGSL(c, B) {
  const vir = c.pbc, SG = B / 32;
  // each thread with another atom at a time, rotating partner accumulators in registers from thread
  // to thread (LANE) to avoid intra-subgroup shared-memory RMW races across divergent branches.
  // Loop trip count (`iters`) and dispatch mode (`wgMode`) are workgroup-uniform for Tint uniformity.
  const turns = (pair, rotate, guarded = true) => /* wgsl */ `for (var k = 0u; k < ${guarded ? 'iters' : '32u'}; k++) {
        let s = ${guarded ? 'first + k' : 'k'};
        let q = other * 32u + ((lane + s) & 31u);
        ${guarded ? `if (near2 < RCL2 && liveI && bj * B + q < n && !(s == 16u && twice)) {
          let d = ${vir ? 'mic(w_pj[q].xyz - pi)' : 'w_pj[q].xyz - pi'}; let r2 = dot(d, d);
          if (r2 < RCL2) {
            ${pair}
          }
        }` : `let d = ${vir ? 'mic(w_pj[q].xyz - pi)' : 'w_pj[q].xyz - pi'}; let r2 = dot(d, d);
        ${pair}`}
        ${rotate}
      }`;
  const all = /* wgsl */ `{
      var ec = 0.0; var fg_j = vec4f(0.0); var gj_j = vec3f(0.0);
      ${turns('let qj = w_qj[q];' + lrPair({ sym: true, vir }), 'fg_j = LANE(fg_j: vec4f, beside); gj_j = LANE(gj_j: vec3f, beside);')}
      let dst = other * 32u + ((lane + first + iters) & 31u);
      w_fg[dst] += fg_j; w_gj[dst] += gj_j;
      e = dd_add(e, vec2f(ec, 0.0));
    }`;
  // a unit charge's force and potential, each atom's times the other's charge
  const charges = (guarded) => /* wgsl */ `{
      var f = vec4f(0.0); var fj_j = vec4f(0.0);
      ${turns(/* wgsl */ `let invR = inverseSqrt(r2); let r = r2 * invR;
        ${PHI_AT}
        let unit = vec4f((dph * invR) * d, ph);
        f += w_pj[q].w * unit; fj_j += qi.x * unit;`, 'fj_j = LANE(fj_j: vec4f, beside);', guarded)}
      w_fj[other * 32u + ((lane + ${guarded ? 'first + iters' : '32u'}) & 31u)] += fj_j;
      f *= KE;
      g.x += f.w; gr -= qi.x * f.xyz; e = dd_add(e, vec2f(qi.x * f.w, 0.0));
    }`;
  return LR_COMMON(c) + BOXES(c.pbc) + /* wgsl */ `
const B = ${B}u;
var<workgroup> w_pj: array<vec4f, B>;
var<workgroup> w_qj: array<vec4f, B>;
var<workgroup> w_gj: array<vec3f, B>;
var<workgroup> w_fg: array<vec4f, B>;
${vir ? '' : 'var<workgroup> w_fj: array<vec4f, B>;'}
var<workgroup> w_box: array<Box, ${SG}>;   // around each 32 of bj
var<workgroup> w_mode: array<u32, ${SG}>;
var<workgroup> w_run: u32;
@compute @workgroup_size(${B})
fn main(@builtin(workgroup_id) wg: vec3u, @builtin(local_invocation_index) t: u32) {
  let n = LU.n; let nb = (n + B - 1u) / B;
  let total = (nb * (nb + 1u)) >> 1u;
  let wid = wg.x + wg.y * 65535u;
  if (wid >= total) { return; }
  let rem = total - 1u - wid;
  var rr = u32(max(0.0, (sqrt(f32(8u * rem + 1u)) - 1.0) * 0.5));
  if ((rr + 1u) * (rr + 2u) <= 2u * rem) { rr += 1u; }
  if (rr * (rr + 1u) > 2u * rem) { rr -= 1u; }
  let bi = nb - 1u - rr;
  let bj = nb - 1u - (rem - ((rr * (rr + 1u)) >> 1u));

  let sg = t >> 5u; let lane = t & 31u; let beside = (lane + 1u) & 31u;
  let i = bi * B + t; let liveI = i < n; let ic = min(i, n - 1u);
  let j0 = bj * B + t; let liveJ0 = j0 < n; let jc0 = min(j0, n - 1u);
  let pi = POS[ic].xyz; let qi = QA[ic];
  let pj0 = POS[jc0].xyz; let qj0 = QA[jc0];
  w_pj[t] = vec4f(pj0, qj0.x);
  w_qj[t] = qj0;
  let boxI = box_of(pi); let boxJ = box_of(pj0);
  if (lane == 0u) { w_box[sg] = boxJ; }
  workgroupBarrier();
  var e = vec2f(0.0); var g = vec4f(0.0); var gr = vec3f(0.0); var ed = 0.0;${vir ? ' var vr = 0.0;' : ''}

  let own = bi == bj; let iters = select(32u, 16u, own);${vir ? '' : ' let full = !own && bj * B + B <= n;'}
  for (var step = 0u; step < ${SG}u; step++) {
    let other = sg ^ step;
    let first = select(0u, 1u, own && other <= sg); let twice = own && step == 0u && lane > 15u;
    let box = w_box[other]; let mids = box.mid - boxI.mid; let halves = box.half + boxI.half; let near2 = apart2(mids, halves);
    if (lane == 0u) {
      ${vir ? 'w_mode[sg] = select(0u, 3u, near2 < RCL2);' : /* wgsl */ `let span = abs(mids) + halves;
      w_mode[sg] = select(0u, select(select(2u, 1u, full && dot(span, span) < RCL2), 3u, near2 < DCUT2), near2 < RCL2);`}
    }
    workgroupBarrier();
    if (t == 0u) {
      var m = 0u;${vir ? '' : ' var allFull = full;'}
      for (var s0 = 0u; s0 < ${SG}u; s0++) { let v = w_mode[s0]; m = max(m, v);${vir ? '' : ' if (v != 1u) { allFull = false; }'} }
      w_run = ${vir ? 'm' : 'select(m, 2u, m == 1u && !allFull)'};
    }
    let wgMode = workgroupUniformLoad(&w_run);
    if (wgMode == 3u) ${all}${vir ? '' : ` else if (wgMode == 1u) ${charges(false)} else if (wgMode == 2u) ${charges(true)}`}
    workgroupBarrier();
  }
  let fj = w_fg[t]${vir ? '' : ' + KE * w_fj[t] * vec4f(qj0.xxx, 1.0)'}; let gj = vec4f(fj.w, w_gj[t]); let grj = fj.xyz;
  if (own) { g += gj; gr += grj; }
  if (liveI) {
    let ga = dqac(g, qi);
    ${lrOut('bj * n + i', 'e', 'ga', 'gr', vir && 'vr', 'ed')}
  }
  if (liveJ0 && !own) {
    let zero = vec2f(0.0); let ga = dqac(gj, qj0);
    ${lrOut('bi * n + j0', 'zero', 'ga', 'grj', vir && '0.0', '0.0')}
  }
}
`;
}

export function lrSumWGSL({ pbc }, B) {
  const dOff = pbc ? 9 : 8;
  return LR_HEAD + DD('LU.zero') + /* wgsl */ `
@group(0) @binding(1) var<storage, read> PART: array<f32>;
@group(0) @binding(2) var<storage, read_write> LRO: array<f32>;
${pbc ? '@group(0) @binding(3) var<storage, read_write> VIR: array<f32>;' : ''}
@group(0) @binding(4) var<storage, read_write> EC: array<vec4f>;
@compute @workgroup_size(64)
fn main(@builtin(workgroup_id) wg: vec3u, @builtin(local_invocation_index) t: u32) {
  let n = LU.n;
  let i = (wg.x + wg.y * 65535u) * 64u + t;
  if (i >= n) { return; }
  let nb = (n + ${B - 1}u) / ${B}u;
  var e = vec2f(0.0); var g = vec3f(0.0); var gr = vec3f(0.0); var ed = 0.0;${pbc ? ' var vr = 0.0;' : ''}
  for (var b = 0u; b < nb; b++) {
    let o = (b * n + i) * ${lrPartStride(pbc)}u;
    let e0 = PART[o]; let e1 = PART[o + 1u];
    if (e0 != 0.0 || e1 != 0.0) { e = dd_add(e, vec2f(e0, e1)); }
    g += vec3f(PART[o + 2u], PART[o + 3u], PART[o + 4u]);
    gr += vec3f(PART[o + 5u], PART[o + 6u], PART[o + 7u]);${pbc ? ' vr += PART[o + 8u];' : ''} ed += PART[o + ${dOff}u];
  }
  ${lrOut('i', 'e', 'g', 'gr')}${pbc ? '\n  VIR[i] = vr;' : ''}
  EC[i] = vec4f(0.0, 0.0, 0.0, ed);
}
`;
}

// The Ewald sum in reciprocal space, for the pair function V(r) = erf(r / sigma) / r - erf(r / (sqrt(2)
// eta)) / r that PHI then holds: a subgroup per wave vector (KVEC, at scale 1) makes from S = sum q
// exp(i k r) KSF [k] = G S, G |S|^2 / 2 and its virial; then one per atom adds dE/dq, the force and the energy (with
// the charges' own and the background's) to LRO, and atom 0 the virial to its own.
const EWALD = (vars, count, body) => DD('EU.zero') + PBC_STRUCT + /* wgsl */ `
struct EwaldU { n: u32, nk: u32, zero: u32, pad: u32, eta: f32, charge: f32 }
@group(0) @binding(0) var<uniform> EU: EwaldU;
@group(0) @binding(1) var<storage, read> POS: array<vec4f>;
@group(0) @binding(2) var<storage, read> QA: array<vec4f>;
@group(0) @binding(3) var<storage, read> KVEC: array<vec4f>;
@group(0) @binding(4) var<storage, read> PBC: PbcState;
${vars}
@compute @workgroup_size(128)
fn main(@builtin(workgroup_id) wg: vec3u, @builtin(local_invocation_index) t: u32) {
  let lane = t & 31u; let at = (wg.x + wg.y * 65535u) * 4u + (t >> 5u); let live = at < ${count}; let i = min(at, ${count} - 1u);
  let invS = 1.0 / (PBC.cur.x + PBC.cur.y); let vol = PBC.cur.z; let eta2 = EU.eta * EU.eta;
  ${body}
}
`;
export const ewaldStructWGSL = (ke) => EWALD('@group(0) @binding(5) var<storage, read_write> KSF: array<vec4f>;', 'EU.nk', /* wgsl */ `
  let k = KVEC[i].xyz * invS; let k2 = dot(k, k); var s = vec2f(0.0);
  for (var j = lane; j < EU.n; j += 32u) { let th = dot(k, POS[j].xyz); s += QA[j].x * vec2f(cos(th), sin(th)); }
  SUM1x32(s: vec2f);
  if (live && lane == 0u) {
    let g = KVEC[i].w * ${fl(4 * Math.PI * ke)} / (vol * k2) * exp(-0.5 * eta2 * k2); let e = 0.5 * g * dot(s, s);
    KSF[i] = vec4f(g * s, e, (eta2 * k2 - 1.0) * e);
  }`);
export const ewaldForceWGSL = (ke) => EWALD(`@group(0) @binding(5) var<storage, read> KSF: array<vec4f>;
@group(0) @binding(6) var<storage, read_write> LRO: array<f32>;
@group(0) @binding(7) var<storage, read_write> VIR: array<f32>;`, 'EU.n', /* wgsl */ `
  let q = QA[i].x; var g = vec4f(0.0); var virial = 0.0;   // g: q's cotangent times k = 0, then the position's / q
  for (var j = lane; j < EU.nk; j += 32u) {
    let k = KVEC[j].xyz * invS; let s = KSF[j]; let th = dot(k, POS[i].xyz); let c = cos(th); let d = sin(th);
    g += vec4f(s.x * c + s.y * d, (s.y * c - s.x * d) * k); virial += s.w;
  }
  SUM1x32(g: vec4f, virial: f32);
  if (live && lane == 0u) {
    let back = ${fl(Math.PI * ke)} * eta2 / vol * EU.charge; let gq = g.x - ${fl((2 * ke) / Math.sqrt(2 * Math.PI))} / EU.eta * q - 2.0 * back;
    let o = i * 8u; let e = dd_add(vec2f(LRO[o], LRO[o + 1u]), vec2f(0.5 * q * gq, 0.0));
    LRO[o] = e.x; LRO[o + 1u] = e.y; LRO[o + 2u] += gq;
    LRO[o + 5u] += q * g.y; LRO[o + 6u] += q * g.z; LRO[o + 7u] += q * g.w;
    if (i == 0u) { VIR[0] += virial + 3.0 * back * EU.charge; }
  }`);

// threads whose subgroup is not the 32 consecutive invocations the kernels assume, in workgroups of
// `size` (the kernels': up to 256)
export const subgroupCheckWGSL = (size) => /* wgsl */ `
enable subgroups;
@group(0) @binding(0) var<storage, read_write> OUT: array<u32>;
@compute @workgroup_size(${size})
fn main(@builtin(local_invocation_index) t: u32, @builtin(subgroup_invocation_id) l: u32,
        @builtin(subgroup_size) sz: u32, @builtin(workgroup_id) wg: vec3u) {
  let first = subgroupBroadcastFirst(t);
  let bad = (sz != 32u) || (l != t % 32u) || (first != t - t % 32u);
  OUT[wg.x * ${size}u + t] = select(0u, 1u, bad);
}
`;

// ---- the pair geometry, the force sums and MD steps on the GPU ---------------------------------
// Positions are hi + lo float32 pairs about a centre (POS, XL [N 4]); a pair's vector is
// (hi_j - hi_i) + (lo_j - lo_i). ST [8] u32: 0 the most neighbours of an atom, 1 faults (1 two
// atoms at one position, 2 a row longer than K or more pairs than there is room for, from bit 8 up
// their number / 64, 4 a non-finite force or energy) and 8, a relaxation has converged, 2 the step whose
// forces FE holds, 3 the kinetic energy or a relaxation's largest force (float32 bits; before it, from
// rowsWGSL, twice the pairs), 4 the rows must be made again, 5 6 the cell's scale (hi, lo), 7 the pressure.
const ITEM = 'fn item(wg: vec3u, t: u32) -> u32 { return (wg.x + wg.y * 65535u) * 64u + t; }\n';
const GEOM_HEAD = /* wgsl */ `
struct Dims { n: u32, k: u32, lr: f32, l0: f32, cap_pre: f32, cap_post: f32, cap_w: f32, pad0: f32 }
@group(0) @binding(0) var<uniform> UD: Dims;
${ITEM}`;

// The rows (IDX, as the attention kernels read them; its last part here the row's atoms before i), by one
// thread per atom: every atom within the cutoff, ascending. They are pruned from wider ones (cutoff + skin,
// IDX_V [N KV] | cnt, -1 for a row longer than KV), which are first made again where ST[4] says that an
// atom has moved more than 0.48 of the skin since the positions kept in POS_REF. Both take the positions'
// high parts: a pair's difference there is exactly the other's reversed, and pairsWGSL cuts off at the
// exact distance.
export function rowsWGSL(c) {
  const from = (p) => (c.pbc ? `mic(${p}.xyz - xi)` : `${p}.xyz - xi`), eight = [0, 1, 2, 3, 4, 5, 6, 7];
  return ITEM + PBC_MIC(c.pbc, 6) + BOXES(c.pbc) + /* wgsl */ `
struct Widths { n: u32, k: u32, kv: u32, pad: u32 }
const RC2: f32 = ${fl(c.rc ** 2)}; const RC2_V: f32 = ${fl((c.rc + c.skin) ** 2)};
@group(0) @binding(0) var<uniform> VU: Widths;
@group(0) @binding(1) var<storage, read> POS: array<vec4f>;
@group(0) @binding(2) var<storage, read_write> IDX_V: array<i32>;
@group(0) @binding(3) var<storage, read_write> IDX: array<i32>;
@group(0) @binding(4) var<storage, read_write> ST: array<atomic<u32>, 8>;
@group(0) @binding(5) var<storage, read_write> POS_REF: array<vec4f>;
var<workgroup> w_dirty: u32;
var<workgroup> w_x: array<vec4f, 64>;
var<workgroup> w_box: array<Box, 2>;
@compute @workgroup_size(64)
fn main(@builtin(workgroup_id) wg: vec3u, @builtin(local_invocation_index) t: u32) {
  let n = VU.n; let K = VU.k; let KV = VU.kv;
  let i = item(wg, t); let live = i < n; let xi = POS[min(i, n - 1u)].xyz;
  var c = 0u;
  if (t == 0u) { w_dirty = atomicLoad(&ST[4]); }
  if (workgroupUniformLoad(&w_dirty) != 0u) {
    // over all atoms in tiles of 64, but for the 32s of a tile whose box is out of reach
    let mine = box_of(xi);
    for (var base = 0u; base < n; base += 64u) {
      let xj = POS[min(base + t, n - 1u)]; w_x[t] = xj;
      let theirs = box_of(xj.xyz);
      if ((t & 31u) == 0u) { w_box[t >> 5u] = theirs; }
      workgroupBarrier();
      for (var part = 0u; part < 2u; part++) {
        let other = w_box[part];
        if (apart2(other.mid - mine.mid, other.half + mine.half) > 1.0001 * RC2_V) { continue; }
        for (var q = 32u * part; q < 32u * part + 32u; q++) {
          if (!live || base + q >= n || base + q == i) { continue; }
          let d = ${from('w_x[q]')};
          if (dot(d, d) < RC2_V) {
            if (c < KV) { IDX_V[i * KV + c] = i32(base + q); }
            c += 1u;
          }
        }
      }
      workgroupBarrier();
    }
    if (live) { IDX_V[n * KV + i] = select(-1, i32(c), c <= KV); POS_REF[i] = POS[i]; }
  }
  c = 0u; var below = 0u; var close = false;
  if (live) {
    let cv = IDX_V[n * KV + i]; let m = select(n, u32(cv), cv >= 0);
    // eight a turn, for their loads to wait together
    for (var at = 0u; at < m; at += 8u) {
      ${eight.map((q) => `let k${q} = min(at + ${q}u, m - 1u); let j${q} = select(k${q}, u32(IDX_V[i * KV + k${q}]), cv >= 0); let x${q} = POS[j${q}];`).join('\n      ')}
      ${eight.map((q) => /* wgsl */ `{
        let d = ${from('x' + q)}; let r2 = dot(d, d);
        if (at + ${q}u < m && j${q} != i && r2 < RC2) {
          if (r2 < 1e-8) { close = true; }
          if (c < K) { IDX[2u * (i * K + c)] = i32(j${q}); }
          c += 1u; if (j${q} < i) { below += 1u; }
        }
      }`).join('\n      ')}
    }
  }
  var widest = f32(c); var twice = f32(c); SUMMAX1x32(widest: f32); SUM1x32(twice: f32);
  if ((t & 31u) == 0u) { atomicMax(&ST[0], u32(widest)); atomicAdd(&ST[3], u32(twice)); }
  if (!live) { return; }
  IDX[2u * (n * K + i)] = i32(min(c, K)); IDX[2u * (n * K + i) + 1u] = i32(min(below, K));
  if (c > K) { atomicOr(&ST[1], 2u); }
  if (close) { atomicOr(&ST[1], 1u); }
}
`;
}

// where each row's pairs start (a prefix sum by one workgroup): IDX's last part, PL[0]. More pairs
// than there is room for: ST[1] |= 2 and their number / 64 above its low byte
export function pairStartsWGSL() {
  return GEOM_HEAD + /* wgsl */ `
@group(0) @binding(1) var<storage, read_write> IDX: array<i32>;
@group(0) @binding(2) var<storage, read_write> PL: array<vec2u>;
@group(0) @binding(3) var<storage, read_write> ST: array<atomic<u32>, 8>;
var<workgroup> w_s: array<i32, 256>; var<workgroup> w_g: array<i32, 16>;
@compute @workgroup_size(256)
fn main(@builtin(local_invocation_index) t: u32) {
  let n = UD.n; let cnt = 2u * n * UD.k; let first = cnt + 1u;
  let each = (n + 255u) / 256u; let lo = min(t * each, n); let hi = min(lo + each, n);
  var s = 0;
  for (var i = lo; i < hi; i++) { s += IDX[cnt + 2u * i] - IDX[first + 2u * i]; }
  // the counts ahead of the thread's: of its 16 threads, then of the 16s before
  w_s[t] = s; workgroupBarrier(); var o = 0;
  for (var k = 0u; k < 15u; k++) { let c = (t & 240u) + k; o += select(0, w_s[c], c < t); }
  if ((t & 15u) == 15u) { w_g[t >> 4u] = o + s; }
  workgroupBarrier();
  for (var k = 0u; k < 15u; k++) { o += select(0, w_g[k], k < (t >> 4u)); }
  for (var i = lo; i < hi; i++) { let below = IDX[first + 2u * i]; IDX[first + 2u * i] = o - below; o += IDX[cnt + 2u * i] - below; }
  if (t == 255u) {
    let np = u32(o); let room = arrayLength(&PL) - 2u; PL[0] = vec2u(min(np, room), n);
    if (np > room) { atomicOr(&ST[1], 2u | (((np + 63u) >> 6u) << 8u)); }
  }
}
`;
}

// per slot (one thread each) its pair, and for j > i the pair: its atoms (PL) and what the attention
// takes (GP; the harmonics Y at u, the unit vector from i to j). PT per element pair (lower Z first,
// both from 1): r_min + floor width, a [NK], b [NK].
export function pairsWGSL(c) {
  const d = c.d, H = d.f16 ? 'f16' : 'f32';
  return (d.f16 ? 'enable f16;\n' : '') + GEOM_HEAD + PBC_MIC(c.pbc, 10) + /* wgsl */ `
const RC: f32 = ${fl(c.rc)}; const INV_NC: f32 = ${fl(c.invNc)}; const W0: f32 = ${fl(c.w0)};
const KE: f32 = ${fl(c.ke)}; const NK = ${c.nk}u; const ZM = ${c.zm}u; const PS = ${c.ps}u;
@group(0) @binding(1) var<storage, read> POS: array<vec4f>;
@group(0) @binding(2) var<storage, read> XL: array<vec4f>;
@group(0) @binding(3) var<storage, read_write> IDX: array<i32>;
@group(0) @binding(4) var<storage, read> Z: array<u32>;
@group(0) @binding(5) var<storage, read> PT: array<f32>;
@group(0) @binding(6) var<storage, read_write> PL: array<vec2u>;
@group(0) @binding(7) var<storage, read_write> GP: array<vec4f>;
@group(0) @binding(9) var<storage, read_write> Y: array<${H}>;
${DLN_CE}fn sw(x: f32, on: f32, off: f32) -> vec2f {
  if (x <= on) { return vec2f(1.0, 0.0); }
  if (x >= off) { return vec2f(0.0, 0.0); }
  let inv = 1.0 / (off - on);
  let c = (x - on) * inv; let p = 1.0 - c;
  let k = 1.0 / max(c * p, 1e-12); let ip = c * k; let ic = p * k;
  let s = 1.0 / (1.0 + exp(min(ip - ic, 80.0)));
  return vec2f(s, -s * (1.0 - s) * (ip * ip + ic * ic) * inv);
}
@compute @workgroup_size(64)
fn main(@builtin(workgroup_id) wg: vec3u, @builtin(local_invocation_index) t: u32) {
  let n = UD.n; let K = UD.k;
  let a = item(wg, t);
  if (a >= n * K) { return; }
  let i = a / K; let k = a % K; let cnt = 2u * n * K; let first = cnt + 1u;
  if (k >= u32(IDX[cnt + 2u * i])) { return; }
  let j = u32(IDX[2u * a]);
  if (j < i) {
    var lo = 0u; var hi = u32(IDX[cnt + 2u * j]);
    while (lo < hi) {
      let mid = (lo + hi) / 2u;
      if (u32(IDX[2u * (j * K + mid)]) < i) { lo = mid + 1u; } else { hi = mid; }
    }
    let lim = max(PL[0].x, 1u) - 1u;
    IDX[2u * a + 1u] = min(IDX[first + 2u * j] + i32(lo), i32(lim));
    return;
  }
  let p = u32(IDX[first + 2u * i]) + k;
  let room = PL[0].x;
  if (p >= room) {
    IDX[2u * a + 1u] = i32(max(room, 1u) - 1u);
    return;
  }
  IDX[2u * a + 1u] = i32(p); PL[1u + p] = vec2u(i, j);
  let d = ${c.pbc ? 'mic_hl(POS[j].xyz - POS[i].xyz, XL[j].xyz - XL[i].xyz)' : '(POS[j].xyz - POS[i].xyz) + (XL[j].xyz - XL[i].xyz)'};
  let r = length(d); let u = d / r;
  let xr = r / RC; let y = max(RC - r, 0.0) / RC; let cut = y * y * y * (1.0 + xr * (3.0 + 6.0 * xr));
  let za = Z[i]; let zb = Z[j];
  let o = ((min(za, zb) - 1u) * ZM + max(za, zb) - 1u) * PS;
  let dOff = PT[o];
  var rt = r; var drt = 1.0;
  if (r < dOff) {
    let e2 = exp(-2.0 * max((dOff - r) / W0, 0.0));
    let th = (1.0 - e2) / (1.0 + e2);
    rt = dOff - W0 * th; drt = 1.0 - th * th;
  }
  var erep = 0.0; var de = 0.0;
  if (r < 1.5) {
    var sc = 0.0; var dsc = 0.0;
    for (var q = 0u; q < NK; q++) {
      let b = PT[o + 1u + NK + q];
      let e = PT[o + 1u + q] * exp(-b * r);
      sc += e; dsc -= b * e;
    }
    let s = sw(r, 0.0, 1.5);
    let C = 0.5 * KE * f32(za) * f32(zb);
    erep = C * s.x * cut * sc / r;
    de = C * cut * ((s.y * sc + s.x * dln_ce(r) * sc + s.x * dsc) / r - s.x * sc / (r * r));
  }
  GP[2u * p] = vec4f(cut * INV_NC, rt, drt, 2.0 * de); GP[2u * p + 1u] = vec4f(d, erep);
  { let x = u.x; let y = u.y; let z = u.z; let a0 = 1.0; let b0 = 0.0; ${POWERS} let at = p * ${d.M}u;
  ${d.yc.map((v, m) => `Y[at + ${m}u] = ${H}(${HARMONICS[v].of}${HARMONICS[v].m} * ${HARMONICS[v].at});`).join(' ')} }
}
`;
}

// per atom (one thread each): its force, gathered from its row's pairs (no scatter), and its energy
// without the per-element offset: FE [N 4] = F, e. PA [N 8]: 5 the energy's scale, 6 the scale times
// the energy head's bias.
export function assembleWGSL(withVir = false) {
  return GEOM_HEAD + /* wgsl */ `
@group(0) @binding(1) var<storage, read> IDX: array<vec2i>;
@group(0) @binding(2) var<storage, read> FP: array<vec4f>;
${withVir ? '@group(0) @binding(3) var<storage, read> GP: array<vec4f>;' : ''}
@group(0) @binding(4) var<storage, read> HO: array<f32>;
@group(0) @binding(5) var<storage, read> LRO: array<f32>;
@group(0) @binding(6) var<storage, read> PA: array<f32>;
@group(0) @binding(7) var<storage, read_write> FE: array<vec4f>;
@group(0) @binding(8) var<storage, read_write> ST: array<atomic<u32>, 8>;
${withVir ? '@group(0) @binding(9) var<storage, read_write> VIR: array<f32>;' : ''}
@group(0) @binding(10) var<storage, read_write> EC: array<vec4f>;
// through its bits: Metal's fast math may drop x != x
fn nonfinite(x: f32) -> bool { return (bitcast<u32>(x) & 0x7f800000u) == 0x7f800000u; }
@compute @workgroup_size(64)
fn main(@builtin(workgroup_id) wg: vec3u, @builtin(local_invocation_index) t: u32) {
  let N = UD.n; let K = UD.k;
  let i = item(wg, t);
  if (i >= N) { return; }
  var g = vec3f(LRO[i * 8u + 5u], LRO[i * 8u + 6u], LRO[i * 8u + 7u]);
  var e = 0.0;
  ${withVir ? 'var vr = VIR[i];' : ''}
  ${overRow(`g += select(-f.xyz, f.xyz, back); e += f.w;${withVir ? ' vr += 0.5 * dot(f.xyz, GP[2u * p + 1u].xyz);' : ''}`,
    { load: 'let f = select(vec4f(0.0), FP[p], on);' })}
  ${withVir ? 'VIR[i] = vr;' : ''}
  let e_short = PA[i * 8u + 5u] * HO[i * 4u] + PA[i * 8u + 6u];
  let e_disp = EC[i].w;
  let e_elec = (LRO[i * 8u] - e_disp) + LRO[i * 8u + 1u];
  let et = e_short + e + LRO[i * 8u] + LRO[i * 8u + 1u];
  FE[i] = vec4f(-g, et);
  EC[i] = vec4f(e_short, e, e_elec, e_disp);
  if (nonfinite(g.x) || nonfinite(g.y) || nonfinite(g.z) || nonfinite(et)) { atomicOr(&ST[1], 4u); }
}
`;
}

// BAOAB Langevin steps (one workgroup), as browser-simulation.mjs takes them in float64. 'A' goes from
// step s = ST[2] to s + 1: the second half kick of s (none at s = 0) with the first of s + 1, both with
// F(x_s); the centre-of-mass velocity out; half drift; friction and noise, its centre-of-mass part out;
// half drift; with a barostat the cell's change of scale (C-rescale); ST[4] for the wide rows.
// 'B' looks at step s, for a kept frame and the barostat: the velocities after its second half kick
// (VF), the kinetic energy and, in a cell, the scale and pressure. The kinetic energy is
// that before the second half kick, where BAOAB samples it at the temperature; after it, it reads 2-3 %
// low at 1 fs (and an NPT run's pressure over 100 bar). AM per atom: 1/m, sqrt(kT/m), m, its number.
const MD = (pbc, vars, body) => DD('MU.zero') + (pbc ? PBC_STRUCT : '') + /* wgsl */ `
struct MD { n: u32, seed: u32, zero: u32, tscale: f32, h: f32, decay: f32, ns: f32, inv_m: f32 }
@group(0) @binding(0) var<uniform> MU: MD;
@group(0) @binding(4) var<storage, read> FE: array<vec4f>;
@group(0) @binding(5) var<storage, read> AM: array<vec4f>;
@group(0) @binding(6) var<storage, read_write> ST: array<atomic<u32>, 8>;
var<workgroup> w_p: array<vec4f, 8>;
var<workgroup> w_u: u32;
${vars}
@compute @workgroup_size(256)
fn main(@builtin(local_invocation_index) t: u32) {
  if (t == 0u) { w_u = atomicLoad(&ST[1]); }
  if (workgroupUniformLoad(&w_u) != 0u) { return; }
  let n = MU.n; let s = atomicLoad(&ST[2]) + 1u; let half = select(0.0, MU.h, s > 1u); var p = vec4f(0.0);
  ${body}
}
`;
const mdA = (pbc, skin, rc = 4.5) => MD(pbc, /* wgsl */ `@group(0) @binding(1) var<storage, read_write> POS: array<vec4f>;
@group(0) @binding(2) var<storage, read_write> XL: array<vec4f>;
@group(0) @binding(3) var<storage, read_write> V: array<vec4f>;
@group(0) @binding(7) var<storage, read> POS_REF: array<vec4f>;
${pbc ? `@group(0) @binding(8) var<storage, read_write> PBC: PbcState;
var<workgroup> w_cell: vec2f;` : ''}
var<workgroup> w_q: array<vec4f, 8>;
fn pcg(v: u32) -> u32 {
  let s = v * 747796405u + 2891336453u;
  let w = ((s >> ((s >> 28u) + 4u)) ^ s) * 277803737u;
  return (w >> 22u) ^ w;
}
fn gauss(key: u32, a: u32, b: u32) -> f32 {
  let u1 = (f32(pcg(key ^ a) >> 8u) + 0.5) * (1.0 / 16777216.0); let u2 = f32(pcg(key ^ b) >> 8u) * (1.0 / 16777216.0);
  return sqrt(-2.0 * log(u1)) * cos(6.28318531 * u2);
}
fn gauss3(s: u32, i: u32) -> vec3f {
  let key = pcg(MU.seed ^ pcg(s)); let k = 6u * i;
  return vec3f(gauss(key, pcg(k), pcg(k + 1u)), gauss(key, pcg(k + 2u), pcg(k + 3u)), gauss(key, pcg(k + 4u), pcg(k + 5u)));
}`, /* wgsl */ `var q = vec4f(0.0);
  for (var i = t; i < n; i += 256u) {
    let am = AM[i]; let v = V[i].xyz + (half + MU.h) * FE[i].xyz * am.x;
    V[i] = vec4f(v, 0.0); p += vec4f(am.z * v, 0.0); q += vec4f(am.z * am.y * MU.tscale * gauss3(s, bitcast<u32>(am.w)), 0.0);
  }
  ${overThreads(256, ['p', 'vec4f', 'w_p'], ['q', 'vec4f', 'w_q'])}
  let vcm = p.xyz * MU.inv_m; let ncm = q.xyz * MU.inv_m;
  if (t == 0u) {${pbc ? /* wgsl */ `
    let was = PBC.cur.x + PBC.cur.y; let made = select(PBC.cur.w, was, atomicLoad(&ST[4]) != 0u); var now = PBC.cur.xy; var mu = 1.0;
    if (PBC.lim.w > 0.5) {
      let kT = PBC.baro.z; let c = PBC.baro.w; let vol = PBC.cur.z; let pressure = bitcast<f32>(atomicLoad(&ST[7])) * 6.24150907e-7;
      let noise = sqrt(2.0 * kT * c / vol) * gauss(pcg(MU.seed ^ pcg(s ^ 2654435761u)), 1013904223u, 1664525u);
      // Bernetti & Bussi (2020) C-rescale in ln(V): the Ito term -c*kT/V cancels linear-dV +c*kT/V.
      let dlnV = clamp(c * (pressure - PBC.baro.y) + noise, -0.015, 0.015);
      mu = clamp(was * exp(dlnV / 3.0), PBC.lim.x, PBC.lim.y) / was; now = dd_mulf(now, mu);
      let scale = now.x + now.y;
      for (var k = 0u; k < 3u; k++) {
        for (var e = 0u; e < 3u; e++) { let v = dd_mul(vec2f(PBC.hi0[k][e], PBC.lo0[k][e]), now); PBC.hi[k][e] = v.x; PBC.lo[k][e] = v.y; }
        PBC.inv[k] = PBC.inv0[k] / scale;
      }
      PBC.cur = vec4f(now, PBC.baro.x * scale * scale * scale, made);
    }
    w_cell = vec2f(mu, (now.x + now.y) / made);` : ''}
    atomicStore(&ST[2], s); atomicStore(&ST[4], 0u);
  }
  storageBarrier();
  ${pbc ? `let cell = workgroupUniformLoad(&w_cell); let most = 0.48 * (cell.y * ${fl(rc + skin)} - ${fl(rc)});` : 'let most = SKIN_HALF;'} var dirty = false;
  for (var i = t; i < n; i += 256u) {
    let am = AM[i]; let noise = MU.ns * (am.y * MU.tscale * gauss3(s, bitcast<u32>(am.w)) - ncm);
    var v = V[i].xyz - vcm; var x = POS[i].xyz; var xl = XL[i].xyz;
    for (var c = 0u; c < 3u; c++) {
      var xd = dd_add(vec2f(x[c], xl[c]), vec2f(MU.h * v[c], 0.0));
      v[c] = MU.decay * v[c] + noise[c];
      xd = dd_add(xd, vec2f(MU.h * v[c], 0.0));${pbc ? ' xd = dd_mulf(xd, cell.x);' : ''}
      x[c] = xd.x; xl[c] = xd.y;
    }
    POS[i] = vec4f(x, 0.0); XL[i] = vec4f(xl, 0.0); V[i] = vec4f(v${pbc ? ' / cell.x' : ''}, 0.0);
    let moved = x - ${pbc ? 'cell.y * ' : ''}POS_REF[i].xyz; dirty |= most <= 0.0 || dot(moved, moved) > most * most;
  }
  if (dirty) { atomicStore(&ST[4], 1u); }`.replaceAll('SKIN_HALF', fl(0.48 * skin)));
const mdB = (pbc) => MD(pbc, /* wgsl */ `@group(0) @binding(1) var<storage, read_write> VF: array<vec4f>;
@group(0) @binding(3) var<storage, read> V: array<vec4f>;
${pbc ? `@group(0) @binding(7) var<storage, read> VIR: array<f32>;
@group(0) @binding(8) var<storage, read> PBC: PbcState;` : ''}`, /* wgsl */ `for (var i = t; i < n; i += 256u) {
    let v = V[i].xyz + half * FE[i].xyz * AM[i].x;
    VF[i] = vec4f(v, 0.0); p += vec4f(AM[i].z * v, 0.0);
  }
  ${overThreads(256, ['p', 'vec4f', 'w_p'])}
  let vcm = select(vec3f(0.0), p.xyz * MU.inv_m, half > 0.0);
  workgroupBarrier();
  p = vec4f(0.0);   // the kinetic energy, the virial
  for (var i = t; i < n; i += 256u) {
    VF[i] = vec4f(VF[i].xyz - vcm, 0.0);
    p += vec4f(0.5 * AM[i].z * dot(V[i].xyz, V[i].xyz), ${pbc ? 'VIR[i]' : '0.0'}, 0.0, 0.0);
  }
  ${overThreads(256, ['p', 'vec4f', 'w_p'])}
  if (t == 0u) {
    atomicStore(&ST[3], bitcast<u32>(p.x));${pbc ? /* wgsl */ `
    atomicStore(&ST[5], bitcast<u32>(PBC.cur.x)); atomicStore(&ST[6], bitcast<u32>(PBC.cur.y));
    atomicStore(&ST[7], bitcast<u32>((2.0 * p.x - p.y) / (3.0 * PBC.cur.z) * 1602176.634));` : ''}
  }`);
export const mdWGSL = (phase, skin, pbc, rc = 4.5) => (phase === 'A' ? mdA(pbc, skin, rc) : mdB(pbc));

// Clamped harmonic steering force on one atom ("Molecular Tweezers") with gentle velocity damping
// on the pulled atom so interactive dragging cannot destabilize the MD integrator.
// BiasU (32 bytes): atom (GPU index), active (0/1), k (eV/Å²), fmax (eV/Å), target xyz (GPU frame), damp.
export function biasSpringWGSL(pbc = false) {
  return PBC_MIC(pbc, 6) + /* wgsl */ `
struct BiasU { atom: u32, on: u32, k: f32, fmax: f32, tx: f32, ty: f32, tz: f32, damp: f32 }
@group(0) @binding(0) var<uniform> BU: BiasU;
@group(0) @binding(1) var<storage, read> POS: array<vec4f>;
@group(0) @binding(2) var<storage, read> XL: array<vec4f>;
@group(0) @binding(3) var<storage, read_write> V: array<vec4f>;
@group(0) @binding(4) var<storage, read_write> FE: array<vec4f>;
@group(0) @binding(5) var<storage, read> ST: array<u32, 8>;
@compute @workgroup_size(1)
fn main() {
  if (BU.on == 0u || ST[1] != 0u) { return; }
  let i = BU.atom;
  if (i >= arrayLength(&FE)) { return; }
  let pos = POS[i].xyz + XL[i].xyz;
  let d = ${pbc ? 'mic(vec3f(BU.tx, BU.ty, BU.tz) - pos)' : 'vec3f(BU.tx, BU.ty, BU.tz) - pos'};
  var f = BU.k * d;
  let fmag = length(f);
  if (fmag > BU.fmax && fmag > 0.0) { f *= BU.fmax / fmag; }
  let fe = FE[i];
  FE[i] = vec4f(fe.xyz + f, fe.w);
  var v = V[i].xyz * BU.damp;
  let vmag = length(v);
  if (vmag > 0.65) { v *= 0.65 / vmag; }
  V[i] = vec4f(v, 0.0);
}
`;
}

// Clamped harmonic pull force on one dragged atom plus gentle anchor forces on up to 3 distant
// atoms for on-GPU batched Neural Sculpting (leaves FE[i].w unbiased per-atom energy untouched).
// SculptU (96 bytes): atoms (drag, a0, a1, a2), params (kPull, fmaxPull, kAnchor, fmaxAnchor),
// target (xyz in GPU frame, w = anchorCount), anc0..anc2 (anchor rest positions in GPU frame).
export function sculptBiasWGSL() {
  return /* wgsl */ `
struct SculptU {
  atoms: vec4u,
  params: vec4f,
  goal: vec4f,
  anc0: vec4f,
  anc1: vec4f,
  anc2: vec4f,
}
@group(0) @binding(0) var<uniform> SU: SculptU;
@group(0) @binding(1) var<storage, read> POS: array<vec4f>;
@group(0) @binding(2) var<storage, read> XL: array<vec4f>;
@group(0) @binding(3) var<storage, read_write> FE: array<vec4f>;
@group(0) @binding(4) var<storage, read> ST: array<u32, 8>;
fn add_spring(idx: u32, dst: vec3f, k: f32, fmax: f32) {
  if (idx >= arrayLength(&FE) || !(k > 0.0)) { return; }
  let pos = POS[idx].xyz + XL[idx].xyz;
  var f = k * (dst - pos);
  let fmag = length(f);
  if (fmag > fmax && fmag > 0.0) { f *= fmax / fmag; }
  let fe = FE[idx];
  FE[idx] = vec4f(fe.xyz + f, fe.w);
}
@compute @workgroup_size(1)
fn main() {
  if (ST[1] != 0u) { return; }
  add_spring(SU.atoms.x, SU.goal.xyz, SU.params.x, SU.params.y);
  let na = u32(SU.goal.w);
  if (na > 0u && SU.atoms.y != SU.atoms.x) { add_spring(SU.atoms.y, SU.anc0.xyz, SU.params.z, SU.params.w); }
  if (na > 1u && SU.atoms.z != SU.atoms.x) { add_spring(SU.atoms.z, SU.anc1.xyz, SU.params.z, SU.params.w); }
  if (na > 2u && SU.atoms.w != SU.atoms.x) { add_spring(SU.atoms.w, SU.anc2.xyz, SU.params.z, SU.params.w); }
}
`;
}

// ASE's fixed-step L-BFGS (m = 20, H0 = 1/70, the longest atom step 0.15 Å, no line search), as
// browser-simulation.mjs lbfgsStep() takes it. 'check': the largest force, and ST[1] |= 8 when converged.
// 'step': the move. SY [2 20][n]: the last 20 pairs s, y; DOTS [2][20][20] their products s·y (older with
// newer) and y·y, so that the recursion's two loops run on the pairs' coefficients and the history is
// read twice a step. AT: a move was made, pairs kept, the slot of the next (which holds the last move and
// the forces before it).
const LBFGS = (vars, body) => DD('OU.zero') + /* wgsl */ `
struct OptU { n: u32, zero: u32, fmax2: f32, pad: f32 }
@group(0) @binding(0) var<uniform> OU: OptU;
@group(0) @binding(1) var<storage, read> FE: array<vec4f>;
@group(0) @binding(2) var<storage, read_write> ST: array<atomic<u32>, 8>;
var<workgroup> w_s: array<f32, 8>;
var<workgroup> w_at: vec4u;
${vars}
@compute @workgroup_size(256)
fn main(@builtin(local_invocation_index) t: u32) {
  let n = OU.n;
  ${body}
}
`;
const lbfgsCheck = LBFGS('', /* wgsl */ `if (t == 0u) { w_at.w = atomicLoad(&ST[1]); }
  if (workgroupUniformLoad(&w_at).w != 0u) { return; }
  var f2 = 0.0;
  for (var i = t; i < n; i += 256u) { f2 = max(f2, dot(FE[i].xyz, FE[i].xyz)); }
  ${overThreads(256, ['f2', 'f32', 'w_s', 'max'])}
  if (t == 0u) {
    atomicStore(&ST[3], bitcast<u32>(sqrt(f2))); atomicStore(&ST[4], 0u);
    if (f2 <= OU.fmax2) { atomicOr(&ST[1], 8u); }
  }`);
const lbfgsStep = (skin) => LBFGS(/* wgsl */ `@group(0) @binding(3) var<storage, read_write> POS: array<vec4f>;
@group(0) @binding(4) var<storage, read_write> XL: array<vec4f>;
@group(0) @binding(5) var<storage, read> POS_REF: array<vec4f>;
@group(0) @binding(6) var<storage, read_write> SY: array<vec4f>;
@group(0) @binding(7) var<storage, read_write> DOTS: array<f32, 800>;
@group(0) @binding(8) var<storage, read_write> AT: vec4u;
var<workgroup> w_dot: array<vec4f, 24>;
var<workgroup> w_c: array<vec2f, 20>;
var<workgroup> w_d: array<f32, 8>;
var<workgroup> w_desc: u32;
const M = 20u; const H0 = 1.0 / 70.0;`, /* wgsl */ `if (t == 0u) { w_at = vec4u(AT.xyz, atomicLoad(&ST[1])); }
  let was = workgroupUniformLoad(&w_at); let q = was.z; let sg = t >> 5u; let lane = t & 31u;
  if (was.w != 0u) { return; }
  // the last move and the forces before it become its pair
  if (was.x != 0u) { for (var i = t; i < n; i += 256u) { SY[(M + q) * n + i] -= FE[i]; } }
  storageBarrier();
  // three slots a subgroup: s and y with the forces and with the new y (and ||s_q||^2 on sg 0)
  var d: array<vec4f, 3>; var ssq = 0.0;
  for (var i = lane; i < n; i += 32u) {
    let f = FE[i].xyz; let yq = SY[(M + q) * n + i].xyz;
    if (sg == 0u) { let sq = SY[q * n + i].xyz; ssq += dot(sq, sq); }
    for (var k = 0u; k < 3u; k++) {
      let slot = min(sg + 8u * k, M - 1u); let s = SY[slot * n + i].xyz; let y = SY[(M + slot) * n + i].xyz;
      d[k] += vec4f(dot(s, f), dot(y, f), dot(s, yq), dot(y, yq));
    }
  }
  SUM1x32(ssq: f32, d[0]: vec4f, d[1]: vec4f, d[2]: vec4f); if (t == 0u) { w_s[0] = ssq; }
  if (lane == 0u) { for (var k = 0u; k < 3u; k++) { w_dot[sg + 8u * k] = d[k]; } }
  workgroupBarrier();
  if (t < M) { let with_q = w_dot[t]; DOTS[t * M + q] = with_q.z; DOTS[(M + t) * M + q] = with_q.w; DOTS[(M + q) * M + t] = with_q.w; }
  if (t == 0u) {   // kept if its curvature clears float32 roundoff; else its slot is given up
    let good = was.x != 0u && w_dot[q].z > max(1e-12, 1e-6 * sqrt(max(w_s[0], 0.0)) * sqrt(max(w_dot[q].w, 0.0)));
    w_at = vec4u(1u, min(was.y + u32(good), M - u32(!good)), (q + u32(good)) % M, 0u);
    AT = w_at; atomicAdd(&ST[2], 1u);
  }
  storageBarrier();
  // the two loops, a slot to a lane. age: pairs newer than it; p, u: its s and y with the step in the
  // making; c: what its s and y add to the step
  let now = workgroupUniformLoad(&w_at); let count = now.y; let next = now.z; let me = min(lane, M - 1u);
  let age = (next + 2u * M - 1u - me) % M; var p = w_dot[me].x; var u = w_dot[me].y; var c = vec2f(0.0);
  for (var r = 0u; r < count; r++) {
    let b = (next + 2u * M - 1u - r) % M; let a = LANE(p: f32, b) / DOTS[b * M + b];
    if (age == r) { c.y = -a; }
    if (age > r) { p -= a * DOTS[me * M + b]; }
    u -= a * DOTS[(M + me) * M + b];
  }
  u *= H0;
  for (var r = count; r > 0u; r--) {
    let b = (next + 2u * M - r) % M; let cu = vec2f(c.y, u); let got = LANE(cu: vec2f, b); let a = -got.x - got.y / DOTS[b * M + b];
    if (age + 1u == r) { c.x = a; }
    if (age + 1u < r) { u += a * DOTS[b * M + me]; }
  }
  if (t < M) { w_c[t] = select(vec2f(0.0), c * vec2f(1.0, H0), age < count); }
  workgroupBarrier();
  var longest = 0.0; var desc = 0.0;
  for (var i = t; i < n; i += 256u) {
    var made = H0 * FE[i];
    for (var k = 0u; k < M; k++) { made += w_c[k].x * SY[k * n + i] + w_c[k].y * SY[(M + k) * n + i]; }
    SY[next * n + i] = made; SY[(M + next) * n + i] = FE[i];
    longest = max(longest, length(made.xyz)); desc += dot(made.xyz, FE[i].xyz);
  }
  ${overThreads(256, ['longest', 'f32', 'w_s', 'max'], ['desc', 'f32', 'w_d'])}
  if (t == 0u) { w_desc = select(0u, 1u, desc > 0.0); }
  if (workgroupUniformLoad(&w_desc) == 0u) {
    if (t == 0u) { AT = vec4u(1u, 0u, next, 0u); }
    longest = 0.0;
    for (var i = t; i < n; i += 256u) {
      let made = H0 * FE[i];
      SY[next * n + i] = made;
      longest = max(longest, length(made.xyz));
    }
    ${overThreads(256, ['longest', 'f32', 'w_s', 'max'])}
  }
  let scale = min(1.0, 0.15 / max(longest, 1e-30)); var dirty = false;
  for (var i = t; i < n; i += 256u) {
    let d = SY[next * n + i].xyz * scale; var x = POS[i].xyz; var xl = XL[i].xyz; SY[next * n + i] = vec4f(d, 0.0);
    for (var c = 0u; c < 3u; c++) { let xd = dd_add(vec2f(x[c], xl[c]), vec2f(d[c], 0.0)); x[c] = xd.x; xl[c] = xd.y; }
    POS[i] = vec4f(x, 0.0); XL[i] = vec4f(xl, 0.0);
    let moved = x - POS_REF[i].xyz; dirty |= dot(moved, moved) > ${fl((0.48 * skin) ** 2)};
  }
  if (dirty) { atomicStore(&ST[4], 1u); }`);
export const lbfgsWGSL = (phase, skin) => (phase === 'check' ? lbfgsCheck : lbfgsStep(skin));

// A frame kept, within the steps' own pass: `parts` [N 4] and the status words, in OUT after those there
export function stageFrameWGSL(withVel = true) {
  const parts = ['POS', 'XL', ...(withVel ? ['V'] : []), 'FE', 'QA', 'EC'], at = { POS: 1, XL: 2, FE: 3, V: 7, QA: 8, EC: 9 };
  return /* wgsl */ `
struct FrameU { n: u32, size: u32 }
@group(0) @binding(0) var<uniform> FU: FrameU;
${parts.map((p) => `@group(0) @binding(${at[p]}) var<storage, read> ${p}: array<vec4u>;`).join('\n')}
@group(0) @binding(4) var<storage, read> ST: array<vec4u>;
@group(0) @binding(5) var<storage, read_write> OUT: array<vec4u>;
@group(0) @binding(6) var<storage, read_write> COUNT: u32;
var<workgroup> w_count: u32;
@compute @workgroup_size(256)
fn main(@builtin(local_invocation_index) t: u32) {
  if (t == 0u) { w_count = COUNT; COUNT += 1u; }
  let n = FU.n; let o = workgroupUniformLoad(&w_count) * FU.size;
  for (var i = t; i < n; i += 256u) { ${parts.map((p, c) => `OUT[o + ${c}u * n + i] = ${p}[i];`).join(' ')} }
  if (t < 2u) { OUT[o + ${parts.length}u * n + t] = ST[t]; }
}
`;
}
