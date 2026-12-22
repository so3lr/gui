// The WGSL kernels of the WebGPU force engine (webgpu-force.mjs): SO3LR Tauri's per-atom and
// per-pair work, forward and backward, float32. One workgroup of F threads per atom: thread f
// holds feature f, and in the attention, projection and head-wise norms one subgroup of 32 is one
// head (webgpu-force.mjs checks the device lays subgroups out so, and falls back otherwise).
//
// The attention kernels follow so3lr's CPU engine's (so3lr/flash/cpp/attn.cc): per slot (an atom's
// partner) the cutoff weight ce, the floored distance rt and the unit vector u; per atom the
// projections q1 k1 v1 q2 k2 and the equivariant features ev. Forward: messages mx, mev. Backward:
// one kernel that pulls each atom's gradients from its partners' slots (the filters are symmetric
// in the pair; the partner's score cotangent is formed in place, its harmonics at -u by parity),
// with no atomics. The backward keeps each slot's cotangent of its harmonics' values; one kernel
// (harmonicsWGSL) turns them into the gradient in u once per evaluation, not once per layer. N and K (atoms, slots per atom) are run-time values; everything else is the
// model's and compiled in.

const YC = {
  c1: Math.sqrt(3 / (4 * Math.PI)), a2: 0.5 * Math.sqrt(15 / Math.PI),
  b2: 0.25 * Math.sqrt(5 / Math.PI), c2: 0.25 * Math.sqrt(15 / Math.PI),
  d0: 0.25 * Math.sqrt(35 / (2 * Math.PI)), d1: 0.5 * Math.sqrt(105 / Math.PI),
  d2: 0.25 * Math.sqrt(21 / (2 * Math.PI)), d3: 0.25 * Math.sqrt(7 / Math.PI),
  d5: 0.25 * Math.sqrt(105 / Math.PI), e0: 0.75 * Math.sqrt(35 / Math.PI),
  e1: 0.75 * Math.sqrt(35 / (2 * Math.PI)), e2: 0.75 * Math.sqrt(5 / Math.PI),
  e3: 0.75 * Math.sqrt(5 / (2 * Math.PI)), e4: (3 / 16) * Math.sqrt(1 / Math.PI),
  e6: 0.375 * Math.sqrt(5 / Math.PI), e8: (3 / 16) * Math.sqrt(35 / Math.PI),
};
const fl = (v) => {
  const s = Number(v).toPrecision(9);
  return /[.eE]/.test(s) ? s : s + '.0';
};

// A layer's attention weights: the radial tables (packPolyWGSL), then the spherical filters' two
// layers. The first filter's `live` hidden units and the second's start at whole vec4s and stand in S
// units, zeros between and after; for the backward's pull the second layer is there transposed too, and
// S / 4 splits into `parts`, powers of two, among which a workgroup's threads divide evenly.
export function attnOffsets({ F, NH, nodes, live: [n1, n2] }) {
  const pow2 = (x) => 2 ** Math.ceil(Math.log2(x)), first = Math.ceil(n1 / 4), g = first + Math.ceil(n2 / 4);
  const half = pow2(g) / 2, two = [half, pow2(g - half)], parts = two[0] + two[1] + 2 <= 2 * half ? two : [2 * half];
  const S = 4 * parts.reduce((x, y) => x + y), wa = (nodes - 1) * 6 * F, ba = wa + NH * S, wb = ba + S, wbt = wb + S * F, cdeg = wbt + F * S;
  return { n1, n2, second: 4 * first, parts, S, wa, ba, wb, wbt, cdeg, total: cdeg + NH };
}

// The post blocks' weights: forward ([in][out]) and backward ([out][in]) layouts
export function postOffsets(d) {
  const FE = d.F + d.NH;
  const o = {};
  let p = 0;
  for (const [k, size] of [['w1', d.F * d.F], ['b1', d.F], ['w2', d.F * d.F], ['b2', d.F], ['we', FE * FE],
    ['be', FE], ['cdeg', d.NH], ['wet', d.NH * FE]]) { o[k] = p; p += size; }
  o.total = p;
  return o;
}

// what the post block keeps per atom for its backward
export function saveOffsets(d) {
  const o = { xn: 0, z1: d.F, ev1: 2 * d.F, eu: 2 * d.F + d.M, inv: 2 * d.F + d.M + d.NH, r1: 2 * d.F + d.M + 5 * d.NH };
  o.total = (o.r1 + 1 + 3) & ~3;
  return o;
}

// the real harmonics of degrees 1 to 4 at the unit vector (x, uy, z), squares xx yy zz
const YLM = ((k) => [`uy * ${k.c1}`, `z * ${k.c1}`, `x * ${k.c1}`,
  `x * uy * ${k.a2}`, `uy * z * ${k.a2}`, `(3.0 * zz - 1.0) * ${k.b2}`, `x * z * ${k.a2}`, `(xx - yy) * ${k.c2}`,
  `uy * (3.0 * xx - yy) * ${k.d0}`, `x * uy * z * ${k.d1}`, `uy * (5.0 * zz - 1.0) * ${k.d2}`, `z * (5.0 * zz - 3.0) * ${k.d3}`,
  `x * (5.0 * zz - 1.0) * ${k.d2}`, `(xx - yy) * z * ${k.d5}`, `x * (xx - 3.0 * yy) * ${k.d0}`,
  `x * uy * (xx - yy) * ${k.e0}`, `uy * (3.0 * xx - yy) * z * ${k.e1}`, `x * uy * (7.0 * zz - 1.0) * ${k.e2}`, `uy * z * (7.0 * zz - 3.0) * ${k.e3}`,
  `((35.0 * zz - 30.0) * zz + 3.0) * ${k.e4}`, `x * z * (7.0 * zz - 3.0) * ${k.e3}`, `(xx - yy) * (7.0 * zz - 1.0) * ${k.e6}`,
  `x * (xx - 3.0 * yy) * z * ${k.e1}`, `(xx * (xx - 3.0 * yy) - yy * (3.0 * xx - yy)) * ${k.e8}`])(Object.fromEntries(Object.entries(YC).map(([n, v]) => [n, fl(v)])));
const YK = Object.fromEntries(Object.entries(YC).map(([n, v]) => [n, fl(v)]));
const headDegrees = (d) => Array.from({ length: d.NH }, (_, e) => {
  const c = d.yc[d.md.indexOf(e)];
  return c < 3 ? 1 : c < 8 ? 2 : c < 15 ? 3 : 4;
});

function common(d) {
  const moff = [0];
  for (let e = 0; e < d.NH; e++) {
    let m = moff[e];
    while (m < d.M && d.md[m] === e) m++;
    moff.push(m);
  }
  const H = d.f16 ? 'f16' : 'f32';
  return (d.f16 ? 'enable f16;\n' : '') + /* wgsl */ `enable subgroups;
alias H = ${H}; alias V2 = vec2<${H}>; alias V4 = vec4<${H}>;   // weights and features in memory
const F = ${d.F}u; const NH = ${d.NH}u; const G = ${d.G}u; const M = ${d.M}u;
const NODES = ${d.nodes}u;
const SP: f32 = ${fl(d.spacing)}; const INV_SP: f32 = ${fl(1 / d.spacing)}; const RC: f32 = ${fl(d.rc)};
var<private> MDA: array<u32, ${d.M}> = array<u32, ${d.M}>(${d.md.map((v) => v + 'u').join(', ')});
var<private> MOFF: array<u32, ${moff.length}> = array<u32, ${moff.length}>(${moff.map((v) => v + 'u').join(', ')});
struct Dims { n: u32, k: u32, lr: f32, l0: f32 }
@group(0) @binding(0) var<uniform> UD: Dims;
fn atom_id(wg: vec3u) -> u32 { return wg.x + wg.y * 65535u; }
fn sigm(z: f32) -> f32 { return 1.0 / (1.0 + exp(-z)); }
`;
}

// ---- attention, by pairs and by rows ------------------------------------------------------------
// A pair (i < j) is taken once for both its directions. Two kernels go over pairs, Q to a workgroup:
// pairFwd makes the two filters (kept in TAB) and the scores s1 s2 of both directions, pairBwd the
// scores' cotangents, and from those the geometry's (SG) and the filters' hidden inputs' (GC). Two go
// over the atoms' rows and only add up: rowFwd the messages, rowBwd the projections' cotangents. A
// thread holds four features, eight consecutive threads a head.
//
// IDX: (neighbour, pair) [N K] | (count, first) [N]: slot k of row i with j > i is pair first + k.
// PL: (pairs, N), then (i, j) per pair. GP per pair: ce, the cutoff's weight, the floored distance rt,
// drt/dr, d(repulsion)/dr | R_j - R_i, repulsion. Y: the harmonics at u, from i to j [M] (at -u: times
// the degree's parity). S per pair [4][NH] (1, 2): the scores i <- j and j <- i, their cotangents
// i <- j and j <- i, all times ce; then the second filter's inputs [NH], or their cotangents (float32).
// TAB: w1 [F] w2 [F] per pair.
const PAIR_WGSL = (d) => {
  const odd = headDegrees(d).map((l) => (l % 2 ? '-1.0' : '1.0'));
  return /* wgsl */ `
const F4 = ${d.F / 4}u; const SS = ${4 + d.M}u; const SC = ${5 * d.NH}u; const LAST = f32(NODES - 2u);
var<private> PAR: array<f32, ${d.NH}> = array<f32, ${d.NH}>(${odd.join(', ')});
`;
};
// v summed over a team, T threads side by side; and the thread kp's of a team's T vectors
const teamSum = (v, T) => [1, 2, 4, 8, 16].filter((b) => b < T).map((b) => `${v} += subgroupShuffleXor(${v}, ${b}u);`).join(' ');
const pickOf = (vs) => vs.reduce((a, v, k) => (k ? `select(${a}, ${v}, kp == ${k}u)` : v));
// v summed over the thread's head, of eight groups of S threads
const headSum = (v, S = 1) => [1, 2, 4].map((b) => `${v} += subgroupShuffleXor(${v}, ${b * S}u);`).join(' ');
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
// a head's harmonics (3 to 9) over its threads: thread c the c-th, the first the ninth too
const HEAD_M = /* wgsl */ `let h = f >> 3u; let c8 = f & 7u; let mc = MOFF[h + 1u] - MOFF[h]; let par = PAR[h];
  let has1 = c8 < mc; let m1 = MOFF[h] + min(c8, mc - 1u); let has2 = c8 == 0u && mc == 9u; let m2 = MOFF[h] + min(8u, mc - 1u);`;

// the filters' weights and radial tables: per interval [3][F] coefficients of 1, u, 256 u^2 for each
const FILTER_WGSL = /* wgsl */ `
fn Wf(i: u32) -> f32 { return f32(W[i >> 2u][i & 3u]); }
fn Wv(i: u32) -> vec4f { return vec4f(W[i]); }
// a pair's interval of the tables: where it starts, and the place within
fn radial(rt: f32) -> vec2f { let x = rt * INV_SP; let i = clamp(floor(x), 0.0, LAST); return vec2f(i, x - i); }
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
@group(0) @binding(6) var<storage, read_write> TAB: array<V4>;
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
    for (var m = MOFF[e]; m < MOFF[e + 1u]; m++) { let dd = ev(ij.y, m, PL[0].y) - ev(ij.x, m, PL[0].y); s += dd * dd; }
    s *= Wf(${o.cdeg}u + e); w_c[idx] = s;
    if (p < np) { S[p * SC + 4u * NH + e] = ${inS(d)}; }
  }
  workgroupBarrier();
  for (var idx = t; idx < ${B * (n1 + n2)}u; idx += ${WG}u) {
    let u = idx / ${B}u; let s = select(u, u + ${o.second - n1}u, u >= ${n1}u); let q = (idx % ${B}u) * 4u * NH;
    var z = vec4f(Wf(${o.ba}u + s));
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
  ${T > 1 ? each((q) => ['a', 'b'].map((v) => teamSum(v + q, T)).join(' ')) : ''}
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
      TAB[2u * p * F4 + f] = V4(w1); TAB[(2u * p + 1u) * F4 + f] = V4(w2);
      if ((f & 7u) == 0u) { let b = p * SC + (f >> 3u); S[b] = V2(s.xy); S[b + NH] = V2(s.zw); }
    }
  }`)}
}
`;
}


// From G1 = gmx [N F] | gmev [N M]: ga, the cotangents without ce of the scores (s1 s2 i <- j, s1 s2
// j <- i). SG per pair: gce grt (float32, 4 H) | the harmonics' cotangents [M]; first: written, else added
// to. The filters' inputs in S become their cotangents. The filters' last layers are taken by Wb
// transposed: a thread sums four hidden units of a filter over its share of the features.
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
    var z = Wv(${o.ba / 4}u + s);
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
    var sum = vec2f(select(0.0, dot(ga, s), c8 == 0u), grt * INV_SP); ${T > 1 ? headSum('sum', T) : 'sum = subgroupAdd(sum);'}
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
    ${blocks.map((b) => `let v${b} = subgroupAdd(vec4f(${[0, 1, 2, 3].map((c) => o.parts.map((_, k) => `dot(vec4f(a${k}${4 * b + c}), wa${k})`).join(' + ')).join(', ')}));`).join(' ')}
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
// [head] holds the cubic's coefficients for s1 and s2 (1 to 16 elements; for more, webgpu-force.mjs
// runs the kernels above for layer 0 too).
const PAIR_COMMON = /* wgsl */ `
const NINT = NODES - 1u;
fn pairT(pz: u32, rt: f32, h: u32) -> vec4f {
  let tt = rt * INV_SP;
  let i0 = u32(clamp(floor(tt), 0.0, f32(NODES - 2u)));
  let u = tt - f32(i0);
  let o = 2u * ((pz * NINT + i0) * NH + h);
  let c1 = PT[o]; let c2 = PT[o + 1u];
  return vec4f(fma(u, fma(u, fma(u, c1.w, c1.z), c1.y), c1.x),
               fma(u, fma(u, fma(u, c2.w, c2.z), c2.y), c2.x),
               fma(u, fma(3.0 * u, c1.w, 2.0 * c1.z), c1.y) * INV_SP,
               fma(u, fma(3.0 * u, c2.w, 2.0 * c2.z), c2.y) * INV_SP);
}
`;

// the pair tables from layer 0's radial table (TAB [NODES 4 F]) and the per-element projections
// (XE [NT 5F]: q1 k1 v1 q2 k2); one workgroup per interval and element pair
export function pairTablesWGSL(d) {
  return common(d) + /* wgsl */ `
@group(0) @binding(1) var<storage, read> TAB: array<f32>;
@group(0) @binding(2) var<storage, read> XE: array<f32>;
@group(0) @binding(3) var<storage, read_write> PT: array<vec4f>;
@compute @workgroup_size(${d.F})
fn main(@builtin(workgroup_id) wg: vec3u, @builtin(local_invocation_index) t: u32) {
  let nt = arrayLength(&XE) / (5u * F);
  let s = wg.x; let pz = wg.y; let zi = pz / nt; let zj = pz % nt;
  if (s >= NODES - 1u) { return; }
  let f = t; let h = t / G; let b = s * 4u * F; let bn = (s + 1u) * 4u * F;
  let qk1 = XE[(zi * 5u + 0u) * F + f] * XE[(zj * 5u + 1u) * F + f];
  let qk2 = XE[(zi * 5u + 3u) * F + f] * XE[(zj * 5u + 4u) * F + f];
  let v1 = subgroupAdd(qk1 * TAB[b + f]); let hd1 = subgroupAdd(qk1 * (SP * TAB[b + F + f]));
  let hd1n = subgroupAdd(qk1 * (SP * TAB[bn + F + f]));
  let n1 = subgroupAdd(qk1 * (TAB[bn + f] - TAB[b + f]));
  let v2 = subgroupAdd(qk2 * TAB[b + 2u * F + f]); let hd2 = subgroupAdd(qk2 * (SP * TAB[b + 3u * F + f]));
  let hd2n = subgroupAdd(qk2 * (SP * TAB[bn + 3u * F + f]));
  let n2 = subgroupAdd(qk2 * (TAB[bn + 2u * F + f] - TAB[b + 2u * F + f]));
  if ((t % G) == 0u) {
    let o = 2u * ((pz * (NODES - 1u) + s) * NH + h);
    PT[o] = vec4f(v1, hd1, 3.0 * n1 - 2.0 * hd1 - hd1n, -2.0 * n1 + hd1 + hd1n);
    PT[o + 1u] = vec4f(v2, hd2, 3.0 * n2 - 2.0 * hd2 - hd2n, -2.0 * n2 + hd2 + hd2n);
  }
}
`;
}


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
  const byC = Array.from({ length: 24 }, () => []);
  d.yc.forEach((c, m) => byC[c].push(m));
  const degBlock = (cs, body) => (cs.some((c) => byC[c].length) ? `{ ${cs.map((c) => `let g${c} = ${byC[c].map((m) => `c${m >> 2}.${'xyzw'[m & 3]}`).join(' + ') || '0.0'};`).join(' ')}
      ${body} }` : '');
  const b1 = degBlock([0, 1, 2], `
      guy += g0 * ${YK.c1};
      guz += g1 * ${YK.c1};
      gux += g2 * ${YK.c1};`);
  const b2 = degBlock([3, 4, 5, 6, 7], `
      let w3 = g3 * ${YK.a2}; let w4 = g4 * ${YK.a2}; let w5 = g5 * ${YK.b2};
      let w6 = g6 * ${YK.a2}; let w7 = g7 * ${YK.c2};
      gux += w3 * y + w6 * z + w7 * (2.0 * x);
      guy += w3 * x + w4 * z - w7 * (2.0 * y);
      guz += w4 * y + w5 * (6.0 * z) + w6 * x;`);
  const b3 = degBlock([8, 9, 10, 11, 12, 13, 14], `
      let w8 = g8 * ${YK.d0}; let w9 = g9 * ${YK.d1}; let w10 = g10 * ${YK.d2};
      let w11 = g11 * ${YK.d3}; let w12 = g12 * ${YK.d2}; let w13 = g13 * ${YK.d5}; let w14 = g14 * ${YK.d0};
      let z5 = 5.0 * zz - 1.0;
      gux += w8 * (6.0 * xy) + w9 * yz + w12 * z5 + w13 * (2.0 * xz) + w14 * (3.0 * xmy);
      guy += w8 * (3.0 * xmy) + w9 * xz + w10 * z5 - w13 * (2.0 * yz) - w14 * (6.0 * xy);
      guz += w9 * xy + w10 * (10.0 * yz) + w11 * (15.0 * zz - 3.0) + w12 * (10.0 * xz) + w13 * xmy;`);
  const b4 = degBlock([15, 16, 17, 18, 19, 20, 21, 22, 23], `
      let w15 = g15 * ${YK.e0}; let w16 = g16 * ${YK.e1}; let w17 = g17 * ${YK.e2};
      let w18 = g18 * ${YK.e3}; let w19 = g19 * ${YK.e4}; let w20 = g20 * ${YK.e3};
      let w21 = g21 * ${YK.e6}; let w22 = g22 * ${YK.e1}; let w23 = g23 * ${YK.e8};
      let s3xmy = 3.0 * xx - yy; let sx3y = xx - 3.0 * yy;
      let z7 = 7.0 * zz - 1.0; let z73 = z * (7.0 * zz - 3.0); let dz73 = 21.0 * zz - 3.0;
      let xyz = xy * z; let xmyz = xmy * z;
      gux += w15 * (y * s3xmy) + w16 * (6.0 * xyz) + w17 * (y * z7) + w20 * z73 + w21 * (2.0 * x * z7) + w22 * (3.0 * xmyz) + w23 * (4.0 * x * sx3y);
      guy += w15 * (x * sx3y) + w16 * (3.0 * xmyz) + w17 * (x * z7) + w18 * z73 - w21 * (2.0 * y * z7) - w22 * (6.0 * xyz) - w23 * (4.0 * y * s3xmy);
      guz += w16 * (y * s3xmy) + w17 * (14.0 * xyz) + w18 * (y * dz73) + w19 * (z * (140.0 * zz - 60.0)) + w20 * (x * dz73) + w21 * (14.0 * xmyz) + w22 * (x * sx3y);`);
  // layer 0's own part, from its scores' tables: ga, the scores' cotangents by head (s1 s2 i <- j,
  // s1 s2 j <- i), the first of each from the post block, by element
  const fours = [...Array(d.M / 4).keys()], heads = [...Array(d.NH).keys()], odd = headDegrees(d).map((l) => l % 2), four = (k, fn) => `vec4f(${q4((c) => fn(d.md[4 * k + c]), ', ')})`;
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
  var gux = 0.0; var guy = 0.0; var guz = 0.0;
  let xx = x * x; let yy = y * y; let zz = z * z;
  let xy = x * y; let xz = x * z; let yz = y * z; let xmy = xx - yy;
  ${b1}
  ${b2}
  ${b3}
  ${b4}
  let gu = vec3f(gux, guy, guz);
  FP[p] = vec4f((r.x * dln_ce(R) + r.y * gp.z + gp.w) * u + (gu - dot(gu, u) * u) / R, de.w);
}
`;
}

// The per-atom kernels (post blocks, projections, heads) take a tile of A atoms per workgroup, four for
// one read of the weights to serve them all, two where there are few atoms to spread over the GPU: a
// thread holds a group fg of four features, one vector v_a for each atom a. S threads share a dense layer's sum over its inputs, thread kp every S-th one: a small
// system's dispatch lasts as long as one workgroup. A subgroup holds S sums for each of 32 / S groups.
const q4 = (fn, sep = '\n  ') => [0, 1, 2, 3].map(fn).join(sep);
const atoms = (A) => ({ each: (fn, sep = '\n  ') => [...Array(A).keys()].map(fn).join(sep), vec: (fn) => `vec4f(${q4((a) => (a < A ? fn(a) : '0.0'), ', ')})` });
const denseTile = (S, A, H4, w_q = 'w_q', { each, vec } = atoms(A), input = (k) => `vec4f(${w_q}[${k}])`) => ({
  place: `let fg = t / ${S}u; let kp = t % ${S}u;`,
  // y_a += the inputs w_q[from + k], k below count, times the rows of weights at `at` + k stride, for each
  // [at, from]. A loop of a fixed number of turns, which shader compilers unroll, its loads ahead of its sums
  times: (y, weights, parts, count, stride) => {
    const turns = Math.floor(count / S), left = count % S;
    return /* wgsl */ `{ ${each((a) => `var s_${a} = vec4f(0.0);`, ' ')}
  ${parts.map(([at, from = '']) => {
    const row = /* wgsl */ `let w = vec4f(${weights}[${at} + k * ${stride}u]); let q = ${input(`${from}k`)};
    ${each((a) => `s_${a} = fma(vec4f(q.${'xyzw'[a]}), w, s_${a});`, ' ')}`;
    return `for (var turn = 0u; turn < ${turns}u; turn++) { let k = turn * ${S}u + kp; ${row} }${left ? `
  if (kp < ${left}u) { let k = ${turns * S}u + kp; ${row} }` : ''}`;
  }).join('\n  ')}
  ${[1, 2, 4, 8, 16].filter((b) => b < S).map((b) => each((a) => `s_${a} += subgroupShuffleXor(s_${a}, ${b}u);`, ' ')).join('\n  ')}
  ${each((a) => `${y}_${a} += s_${a};`, ' ')} }`;
  },
  // y_a into w_q, a feature's four atoms together
  put: (y, from = '', when = 'kp == 0u') => `if (${when}) { ${q4((c) => `${w_q}[${from}fg * 4u + ${c}u] = ${H4}(${vec((a) => `${y}_${a}.${'xyzw'[c]}`)});`, ' ')} }`,
});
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
const ROW_FWD = (d, { parts, tasks }) => EV_WGSL + /* wgsl */ `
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
const ROW_FWD0 = (d, { parts, tasks }) => PAIR_COMMON + /* wgsl */ `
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
  ${['b0', 'b1', 'b2', 'b3', 'y0', 'y1', 'y2'].map((v) => headSum(v)).join('\n  ')}
  let b = array<vec4f, 4>(b0, b1, b2, b3); let types = arrayLength(&XE) / (5u * F4);
  var mx = vec4f(0.0);
  for (var z = 0u; z < types; z++) { mx += b[z >> 2u][z & 3u] * XE[(z * 5u + 2u) * F4 + t]; }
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
@group(0) @binding(8) var<storage, read> TAB: array<V4>;
var<private> CD: array<f32, ${d.NH}> = array<f32, ${d.NH}>(${d.cdeg.map((v) => fl(-2 * v)).join(', ')});
${apart ? '' : `var<workgroup> w_x: array<H, ${tasks * 5} * F>;
var<workgroup> w_ge: array<f32, ${tasks} * M>;`}
fn row(i: u32, live: bool, part: u32, t: u32, to: u32) {
  let N = UD.n; let K = UD.k; let h = t >> 3u; let m = min(t, M - 1u); let e = MDA[m]; let evi = ev(i, m, N);
  var gq1 = vec4f(0.0); var gk1 = vec4f(0.0); var gv1 = vec4f(0.0); var gq2 = vec4f(0.0); var gk2 = vec4f(0.0); var gev = 0.0;
  ${overRow(/* wgsl */ `// the scores' cotangents towards i and towards j
    let to = select(0u, NH, back); let fro = NH - to; let b = p * SC + h; let x = j * 5u * F4 + t;
    let one = f32(on); let gi = one * vec2f(S[b + 2u * NH + to]); let gj = one * vec2f(S[b + 2u * NH + fro]);
    let w1 = vec4f(TAB[2u * p * F4 + t]); let w2 = vec4f(TAB[(2u * p + 1u) * F4 + t]);
    gq1 += gi.x * w1 * vec4f(X[x + F4]); gk1 += gj.x * w1 * vec4f(X[x]);
    gq2 += gi.y * w2 * vec4f(X[x + 4u * F4]); gk2 += gj.y * w2 * vec4f(X[x + 3u * F4]);
    gv1 += (one * f32(S[b + fro].x)) * vec4f(G1N[j * F4 + t]);
    gev += select(0.0, (ev(j, m, N) - evi) * ${ofS(d, 'p * SC + 4u * NH + e')}, on);`, { parts, count: LIVE_ROW })}
  let q = i * 5u * F4 + t; let inv = kept(i) + ${saveOffsets(d).inv}u + h; var gy = 0.0;
  ${['gq1', 'gk1', 'gv1', 'gq2', 'gk2'].map((g, c) => `${c === 2 ? '' : `let y${c} = vec4f(X[q + ${c}u * F4]); gy = dot(${g}, y${c}); ${headSum('gy')} ${g} = SAVE[inv + ${normOf(c)}u * NH] * (${g} - y${c} * (gy / f32(G)));
  `}${apart ? `GXA[q + ${c}u * F4] = V4(${g});` : q4((k) => `w_x[(${c}u * F + 4u * t + ${k}u) * ${tasks}u + to] = H(${g}.${'xyzw'[k]});`, ' ')}`).join('\n  ')}
  if (t < M) { ${apart ? 'GEVA[i * M + t]' : 'w_ge[to * M + t]'} = CD[e] * gev; }
}
`;
export function rowBwdWGSL(d) {
  return common(d) + PAIR_WGSL(d) + keptWGSL(d) + ROW_BWD(d, rowTasks(1, 1), true) + /* wgsl */ `
@group(0) @binding(3) var<storage, read> SAVE: array<f32>;
@group(0) @binding(4) var<storage, read_write> GXA: array<V4>;
@group(0) @binding(5) var<storage, read_write> GEVA: array<f32>;
@compute @workgroup_size(F4)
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
    total: (sum, of) => /* wgsl */ `let part = subgroupAdd(${atoms(A).vec(of)});
  if ((t & 31u) == 0u) { w_sum[t >> 5u] = part; }
  workgroupBarrier();
  let ${sum} = (${[...Array(SG).keys()].map((s) => `w_sum[${s}]`).join(' + ')}) / ${S * d.F}.0;`,
    // l0's part of [x, l0] times one column per head, a subgroup each
    perHead: (count, l0, then) => /* wgsl */ `for (var step = 0u; step < ${d.NH / heads}u; step++) {
    let eh = step * ${heads}u + (t >> 5u); let lane = t & 31u; let col = ${o.wet}u + eh * FE;
    var u = vec4f(0.0);
    for (var k = lane; k < ${count}; k += 32u) { u = fma(vec4f(w_q[k]), vec4f(WTf(col + k)), u); }
    ${l0}
    ${then}
  }`,
    head: common(d) + PAIR_WGSL(d) + /* wgsl */ `
const FE = ${d.F + d.NH}u; const WG = ${WG}u; const R = ${R}u;
${keptWGSL(d)}@group(0) @binding(4) var<storage, read> WT: array<V4>;
fn WTf(k: u32) -> f32 { return f32(WT[k >> 2u][k & 3u]); }
fn sig(z: vec4f) -> vec4f { return 1.0 / (1.0 + exp(-z)); }
var<workgroup> w_q: array<V4, FE>;
var<workgroup> w_ev: array<f32, ${A} * M>;
var<workgroup> w_l0: array<vec4f, NH>;
var<workgroup> w_sum: array<vec4f, ${SG}>;
`,
  };
}
// The five projections in rounds. A head's features (8 threads) stay in one subgroup, so at most 4
// threads share a sum; with 8 to a sum in the post block, its threads make two teams of a matrix each.
// Their inputs in workgroup memory (H4) are half precision backward: that is 5 F features, and the
// memory limits how many workgroups run at once.
const PROJ = (d, S, A, H4) => {
  const SP = Math.min(S, 4), team = (d.F / 4) * SP, tile = denseTile(SP, A, H4, 'w_x');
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
// float64. HW: W1 [F][HP] | b1 [HP] | w2 [HP].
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
    ${place} let g = ${from}u + fg; let b1 = vec4f(HW[F * ${H4}u + g]); let w2 = vec4f(HW[(F + 1u) * ${H4}u + g]);
    ${each((a) => `var z_${a} = b1;`, ' ')}
    ${times('z', 'HW', [['g']], d.F, H4)}
    ${each((a) => `if (kp == 0u && i0 + ${a}u < N) { let at = kept(N) + i${a} * ${d.HP}u + 4u * g; ${q4((c) => `SAVE[at + ${c}u] = z_${a}.${'xyzw'[c]};`, ' ')} }`, '\n    ')}
    let v = select(vec4f(0.0), ${vec((a) => `dot(z_${a} * sig(z_${a}), w2)`)}, kp == 0u);
    sums[select(select(select(3u, 2u, g < ${ends[2]}), 1u, g < ${ends[1]}), 0u, g < ${ends[0]})] += v;
  }`).join('\n  ')}
  sums = mat4x4f(${q4((c) => `subgroupAdd(sums[${c}])`, ', ')});
  if ((t & 31u) == 0u) { w_ho[t >> 5u] = sums; }
  workgroupBarrier();
  if (t < ${A}u && i0 + t < N) {
    let all = ${[...Array(SG).keys()].map((s) => `w_ho[${s}]`).join(' + ')};
    HO[i0 + t] = vec4f(all[0][t], all[1][t], all[2][t], all[3][t]);
  }` };
};

export function postFwdWGSL(d, S, A, { last = false, tables = false } = {}) {
  const rows = rowTasks(S, A), { o, sv, WG, place, head, put, times, total, perHead, each, vec } = postTile(d, S, A), proj = PROJ(d, S, A, 'vec4f'), heads = HEADS(d, S, A);
  const keep = d.f16 ? 'let b = bitcast<vec2f>(V4(v)); SAVE[at + 2u * fg] = b.x; SAVE[at + 2u * fg + 1u] = b.y;'
    : q4((c) => `SAVE[at + 4u * fg + ${c}u] = v.${'xyzw'[c]};`, ' ');
  return head + /* wgsl */ `
@group(0) @binding(1) var<storage, read> XP: array<vec4f>;
@group(0) @binding(2) var<storage, read> IDX: array<vec2i>;
@group(0) @binding(5) var<storage, read> Y: array<H>;
@group(0) @binding(7) var<storage, read_write> SAVE: array<f32>;
${tables ? /* wgsl */ `@group(0) @binding(3) var<storage, read> GP: array<vec4f>;
@group(0) @binding(6) var<storage, read> PT: array<vec4f>;
@group(0) @binding(8) var<storage, read> XE: array<vec4f>;
@group(0) @binding(10) var<storage, read> EL: array<vec2u>;
${ROW_FWD0(d, rows)}` : /* wgsl */ `@group(0) @binding(6) var<storage, read> S: array<V2>;
@group(0) @binding(10) var<storage, read> X: array<V4>;
${ROW_FWD(d, rows)}`}
${last ? heads.vars : `${tables ? '' : '@group(0) @binding(8) var<storage, read> X0: array<vec4f>;\n'}@group(0) @binding(9) var<storage, read_write> XN: array<V4>;
var<workgroup> w_eu: array<f32, ${A} * NH>;
var<workgroup> w_x: array<vec4f, F>;`}
fn keep(at: u32, fg: u32, v: vec4f) { ${keep} }
${TILE_MAIN(WG, A)}
  ${rows.all}
  ${place}
  ${each((a) => `let x1_${a} = XP[i${a} * R + fg] + ${rows.of((k) => `w_m[${k} * F4 + fg]`, a)};`)}
  ${total('ms', (a) => `dot(x1_${a}, x1_${a})`)}
  let r = inverseSqrt(ms + 1e-6);
  ${each((a) => `let xn_${a} = x1_${a} * r[${a}]; let sx_${a} = xn_${a} * sig(xn_${a});`)}
  ${put('sx')}
  for (var k = t; k < ${A}u * M; k += WG) {
    let ia = min(i0 + k / M, N - 1u);
    let ev1 = ${tables ? '' : 'ev(ia, k % M, N) + '}${[...Array(rows.parts).keys()].map((r) => `w_me[${r * A}u * M + k]`).join(' + ')};
    w_ev[k] = ev1;
    if (i0 + k / M < N) { SAVE[kept(ia) + ${sv.ev1}u + k % M] = ev1; }
  }
  workgroupBarrier();

  let b1 = vec4f(WT[${o.b1 / 4}u + fg]);
  ${each((a) => `var z1_${a} = b1;`, ' ')}
  ${times('z1', 'WT', [[`${o.w1 / 4}u + fg`]], d.F, d.F / 4)}
  if (t < NH) {
    var sl = vec4f(0.0);
    for (var m = MOFF[t]; m < MOFF[t + 1u]; m++) { let ev4 = ${vec((a) => `w_ev[${a}u * M + m]`)}; sl = fma(ev4, ev4, sl); }
    w_l0[t] = sl * WTf(${o.cdeg}u + t);
  }
  workgroupBarrier();
  ${each((a) => `if (kp == 0u && i0 + ${a}u < N) {
    keep(kept(i${a}) + ${sv.xn}u, fg, xn_${a}); keep(kept(i${a}) + ${sv.z1}u, fg, z1_${a});
    if (fg == 0u) { SAVE[kept(i${a}) + ${sv.r1}u] = r[${a}]; }
  }
  let sz_${a} = z1_${a} * sig(z1_${a});`)}
  ${put('sz')}
  workgroupBarrier();

  let b2 = vec4f(WT[${o.b2 / 4}u + fg]);
  ${each((a) => `var x2_${a} = xn_${a} + b2;`, ' ')}
  ${times('x2', 'WT', [[`${o.w2 / 4}u + fg`]], d.F, d.F / 4)}
  workgroupBarrier();
  ${put('x2')}
  workgroupBarrier();

  let be = vec4f(WT[${o.be / 4}u + fg]);
  ${each((a) => `x2_${a} += be;`, ' ')}
  ${times('x2', 'WT', [[`${o.we / 4}u + fg`]], d.F, (d.F + d.NH) / 4)}
  for (var e = 0u; e < NH; e++) {
    let w = vec4f(WT[${o.we / 4}u + (F + e) * ${(d.F + d.NH) / 4}u + fg]); let l = w_l0[e];
    ${each((a) => `x2_${a} = fma(vec4f(l[${a}]), w, x2_${a});`, ' ')}
  }
  ${last ? heads.main : /* wgsl */ `
  ${perHead('F', 'if (lane < NH) { u = fma(w_l0[lane], vec4f(WTf(col + F + lane)), u); }', `u = subgroupAdd(u) + WTf(${o.be}u + F + eh);
    if (lane == 0u && eh < NH) {
      for (var a = 0u; a < ${A}u; a++) { w_eu[a * NH + eh] = u[a]; if (i0 + a < N) { SAVE[kept(i0 + a) + ${sv.eu}u + eh] = u[a]; } }
    }`)}
  ${each((a) => `x2_${a} = UD.lr * x2_${a} + UD.l0 * ${tables ? 'XP' : 'X0'}[(N + i${a}) * R + fg];`, ' ')}
  if (kp == 0u) { ${each((a) => `if (i0 + ${a}u < N) { ${q4((c) => `SAVE[i${a} * F + 4u * fg + ${c}u] = x2_${a}.${'xyzw'[c]};`, ' ')} }`, ' ')} }
  ${proj.put('x2')}
  workgroupBarrier();
  for (var k = t; k < ${A * d.M / 4}u; k += WG) {
    let a = k / (M / 4u); let m = 4u * k;
    if (i0 + a < N) { XN[N * 5u * R + i0 * (M / 4u) + k] = V4(${q4((c) => `H(w_ev[m + ${c}u] * (1.0 + w_eu[a * NH + MDA[(m + ${c}u) % M]]))`, ', ')}); }
  }
  { ${proj.place}
  ${proj.rounds.map((r) => /* wgsl */ `{
    let c = ${proj.of(r)}; ${each((a) => `var p_${a} = vec4f(0.0);`, ' ')}
    ${proj.times('p', 'WT', [[`${o.total / 4}u + (c * NH + h) * G * 8u + o`, 'h * G + ']], d.G, 8)}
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
// four sums, and HT, W1 transposed [HP][F] | w2 [HP].
// first: the last layer's, from the heads. lr: with their cotangents, from the long range and the charges
export function postBwdWGSL(d, S, A, first = false, lr = false) {
  const rows = rowTasks(S, A), apart = rows.parts === 1, { o, sv, WG, place, head, put, times, total, perHead, each, vec } = postTile(d, S, A), G = d.G;
  const inX = first ? denseTile(S, A, 'V4', 'w_x') : denseTile(S, A, '', '', atoms(A), (k) => vec((a) => (apart ? `f32(GXA[i${a} * 5u * F + ${k}])`
    : rows.of((task) => `f32(w_x[(${k}) * ${rows.tasks}u + ${task}])`, a))));
  return head + /* wgsl */ `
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
  return f32(G1N[k >> 2u][k & 3u]) + ${apart ? 'GEVA[i * M + m]' : [...Array(rows.parts).keys()].map((r) => `w_ge[${r * A}u * M + b]`).join(' + ')};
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
    let k = HP * F + c;
    w_x[c] = V4(gc * f32(HT[k >> 2u][k & 3u]) * dsilu(z));
  }
  workgroupBarrier();` : apart ? '' : rows.all}
  ${place}
  ${each((a) => `var gx_${a} = ${first ? 'vec4f(0.0)' : `vec4f(G1N[i${a} * R + fg])`};`, ' ')}
  ${first ? inX.times('gx', 'HT', [['fg']], d.HP, d.F / 4) : `let h = fg >> 3u; let row = ${o.total / 4}u + h * G * 8u + (fg & 7u);
  ${inX.times('gx', 'WT', [0, 1, 2, 3, 4].map((c) => [`row + ${c * d.NH * G * 8}u`, `(${c}u * NH + h) * G + `]), G, 8)}
  ${each((a) => `gx_${a} *= UD.lr;`, ' ')}`}
  ${put('gx')}
  for (var k = t; k < ${A}u * M; k += WG) {
    let ia = min(i0 + k / M, N - 1u); let m = k % M;
    w_ev[k] = gevo(k / M, ia, m) * SAVE[kept(ia) + ${sv.ev1}u + m];
  }
  workgroupBarrier();
  if (t < NH) {
    var sl = vec4f(0.0);
    for (var m = MOFF[t]; m < MOFF[t + 1u]; m++) { sl += ${vec((a) => `w_ev[${a}u * M + m]`)}; }
    w_q[F + t] = V4(sl);
  }
  workgroupBarrier();

  ${times('gx', 'WT', [[`${o.we / 4}u + fg`]], d.F + d.NH, (d.F + d.NH) / 4)}
  ${perHead('FE', '', `u = subgroupAdd(u) * WTf(${o.cdeg}u + eh);
    if (lane == 0u && eh < NH) { w_l0[eh] = u; }`)}
  workgroupBarrier();
  for (var k = t; k < ${A}u * M; k += WG) {
    let a = k / M; let m = k % M; let gi = i0 + a; let e = MDA[m];
    if (gi < N) {
      G1[N * F + gi * M + m] = H(gevo(a, gi, m) * (1.0 + SAVE[kept(gi) + ${sv.eu}u + e]) + 2.0 * SAVE[kept(gi) + ${sv.ev1}u + m] * w_l0[e][a]);
    }
  }
  ${put('gx')}
  workgroupBarrier();

  ${each((a) => `var gz_${a} = vec4f(0.0);`, ' ')}
  ${times('gz', 'WT', [[`${o.w2 / 4}u + fg`]], d.F, d.F / 4)}
  ${each((a) => `gz_${a} *= dsilu(load(kept(i${a}) + ${sv.z1}u, fg));`, ' ')}
  workgroupBarrier();
  ${put('gz')}
  workgroupBarrier();

  ${each((a) => `var gn_${a} = vec4f(0.0);`, ' ')}
  ${times('gn', 'WT', [[`${o.w1 / 4}u + fg`]], d.F, d.F / 4)}
  ${each((a) => `let xn_${a} = load(kept(i${a}) + ${sv.xn}u, fg); gn_${a} = gx_${a} + gn_${a} * dsilu(xn_${a});`)}
  ${total('mg', (a) => `dot(gn_${a}, xn_${a})`)}
  ${each((a) => `let v_${a} = SAVE[kept(i${a}) + ${sv.r1}u] * (gn_${a} - xn_${a} * mg[${a}]);
  if (kp == 0u && i0 + ${a}u < N) { ${q4((c) => `G1[i${a} * F + fg * 4u + ${c}u] = H(v_${a}.${'xyzw'[c]});`, ' ')} }`)}${first ? '' : /* wgsl */ `
  // layer 0 by element: also their products with the elements' values, summed over half a head. SAVE ends
  // with the values [types F] and these [N types 2 NH] 
  let end = kept(N); let types = (arrayLength(&SAVE) - end) / (F + N * 2u * NH);
  for (var z = 0u; z < types; z++) {
    let v = end + z * F + 4u * fg; let ve = vec4f(SAVE[v], SAVE[v + 1u], SAVE[v + 2u], SAVE[v + 3u]);
    var ge = ${vec((a) => `dot(v_${a}, ve)`)}; ge += subgroupShuffleXor(ge, ${S}u); ge += subgroupShuffleXor(ge, ${2 * S}u);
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
fn dd_rcp(a: vec2f) -> vec2f {
  let q1 = 1.0 / a.x;
  let r = dd_add(vec2f(1.0, 0.0), -dd_mulf(a, q1));
  let q2 = r.x / a.x;
  let r2 = dd_add(r, -dd_mulf(a, q2));
  return dd_add(fast_two_sum(q1, q2), vec2f(r2.x / a.x, 0.0));
}
`;

// The radial filters' tables: mlp(bernstein(r)) and d/dr at each node, one filter of one layer
// per dispatch (columns 2 c, 2 c + 1 of TAB [NODES, 4, F]), in double-float arithmetic (a value is
// hi + lo, two float32s: about 44 bits): the Hermite derivative divides differences of neighbouring
// nodes by the spacing, so float32 rounding noise from node to node would show in the forces.
// B: the basis and its d/dr ([2, NODES, NB] pairs (hi, lo), from float64); RW: w1 [NB][H] | c1 [H] |
// w2 [H][F] | c2 [F] (float32, as the weights are).
export function tablesWGSL(d) {
  return /* wgsl */ `
const F = ${d.F}u; const NB = ${d.NB}u; const H = ${d.HR}u; const NODES = ${d.nodes}u;
struct TD { col: u32, zero: u32, pad1: u32, pad2: u32 }
@group(0) @binding(0) var<uniform> TU: TD;
@group(0) @binding(1) var<storage, read> B: array<vec2f>;
@group(0) @binding(2) var<storage, read> RW: array<f32>;
@group(0) @binding(3) var<storage, read_write> TAB: array<f32>;
@group(0) @binding(4) var<storage, read_write> DDT: array<vec2f>;
var<workgroup> w_b: array<vec2f, ${2 * d.NB}>;
var<workgroup> w_h: array<vec2f, ${2 * d.HR}>;

${DD('TU.zero')}
// exp: 2^k exp(r), r = a - k ln 2, exp(r) = exp(r / 16)^16 by its Taylor series
fn dd_exp(a: vec2f) -> vec2f {
  let k = round(a.x * 1.44269504);
  // ln 2 = 0.693145751953125 (k times it exact) + 1.428606765e-06 + 5.497923148e-14
  let r = dd_add(dd_add(a, vec2f(-k * 0.693145751953125, 0.0)), two_prod(-k, 1.428606765e-06));
  let r2 = dd_add(r, vec2f(-k * 5.497923148e-14, 0.0));
  let s = r2 * 0.0625;
  var p = vec2f(1.0, 0.0); var term = vec2f(1.0, 0.0);
  for (var i = 1; i <= 9; i++) { term = dd_mulf(dd_mul(term, s), 1.0 / f32(i)); p = dd_add(p, term); }
  for (var i = 0; i < 4; i++) { p = dd_mul(p, p); }
  return vec2f(ldexp(p.x, i32(k)), ldexp(p.y, i32(k)));
}

@compute @workgroup_size(${d.F})
fn main(@builtin(workgroup_id) wg: vec3u, @builtin(local_invocation_index) t: u32) {
  let s = wg.x;
  for (var k = t; k < NB; k += F) { w_b[k] = B[s * NB + k]; w_b[NB + k] = B[NODES * NB + s * NB + k]; }
  workgroupBarrier();
  for (var hh = t; hh < H; hh += F) {
    var z = vec2f(RW[NB * H + hh], 0.0); var dz = vec2f(0.0);
    for (var k = 0u; k < NB; k++) {
      let w = RW[k * H + hh];
      z = dd_add(z, dd_mulf(w_b[k], w));
      dz = dd_add(dz, dd_mulf(w_b[NB + k], w));
    }
    let sg = dd_rcp(dd_add(vec2f(1.0, 0.0), dd_exp(-z)));                    // sigmoid(z)
    w_h[hh] = dd_mul(z, sg);
    // d silu / dz = sg (1 + z (1 - sg))
    w_h[H + hh] = dd_mul(dz, dd_mul(sg, dd_add(vec2f(1.0, 0.0), dd_mul(z, dd_add(vec2f(1.0, 0.0), -sg)))));
  }
  workgroupBarrier();
  let o2 = NB * H + H;
  var v = vec2f(RW[o2 + H * F + t], 0.0); var dv = vec2f(0.0);
  for (var hh = 0u; hh < H; hh++) {
    let w = RW[o2 + hh * F + t];
    v = dd_add(v, dd_mulf(w_h[hh], w));
    dv = dd_add(dv, dd_mulf(w_h[H + hh], w));
  }
  let o = (s * 4u + 2u * TU.col) * F + t;
  TAB[o] = v.x + v.y; TAB[o + F] = dv.x + dv.y;
  DDT[o] = v; DDT[o + F] = dv;
}
`;
}

// Double-float nodes [NODES, 4, F] into the attention kernels' tables:
// per interval and filter the parabola in u = 0 to 1 through both nodes' values with the mean of
// their slopes: [NODES - 1][filter][1, u, 256 u^2][F].
export function packPolyWGSL(d) {
  const hHi = Math.fround(d.spacing64);
  return (d.f16 ? 'enable f16;\n' : '') + /* wgsl */ `
const F = ${d.F}u; const NODES = ${d.nodes}u;
struct TD { col: u32, zero: u32, pad1: u32, pad2: u32 }
@group(0) @binding(0) var<uniform> TU: TD;
@group(0) @binding(1) var<storage, read> DD_TAB: array<vec2f>;
@group(0) @binding(2) var<storage, read_write> W: array<${d.f16 ? 'f16' : 'f32'}>;
${DD('TU.zero')}
@compute @workgroup_size(${d.F})
fn main(@builtin(workgroup_id) wg: vec3u, @builtin(local_invocation_index) t: u32) {
  let s = wg.x; let h = vec2f(${fl(hHi)}, ${fl(d.spacing64 - hHi)});
  for (var c = 0u; c < 2u; c++) {
    let a = (s * 4u + 2u * c) * F + t; let b = a + 4u * F;
    let f0 = DD_TAB[a]; let df = dd_add(DD_TAB[b], -f0);
    let c2 = 0.5 * dd_mul(h, dd_add(DD_TAB[b + F], -DD_TAB[a + F]));
    let c1 = dd_add(df, -c2);
    let o = (s * 6u + 3u * c) * F + t;
    W[o] = ${d.f16 ? 'f16' : 'f32'}(f0.x + f0.y); W[o + F] = ${d.f16 ? 'f16' : 'f32'}(c1.x + c1.y); W[o + 2u * F] = ${d.f16 ? 'f16' : 'f32'}((c2.x + c2.y) * 256.0);
  }
}
`;
}

// ---- the long range (free space, every pair within its cutoff) --------------------------------
// LU: n, a run-time 0 (opq), the total charge. PA per atom [N 8]: the charge head's bias plus its
// per-element shift, the Hirshfeld and C6 heads' likewise, the free-atom polarizability and C6, the
// energy scale. QA per atom [N 4]: charge q, polarizability a, a / C6 and 1 / a, of which a pair's C6 is
// 2 / (u_i v_j + v_i u_j).
const LR_HEAD = /* wgsl */ `
struct LRD { n: u32, zero: u32, charge: f32, pad: f32 }
@group(0) @binding(0) var<uniform> LU: LRD;
`;

// `of` (of atom i) summed over all atoms by a workgroup of WG threads
const overAtoms = (sum, of, n, WG) => /* wgsl */ `var share = 0.0;
  for (var i = t; i < ${n}; i += ${WG}u) { share += ${of}; }
  share = subgroupAdd(share);
  if ((t & 31u) == 0u) { w_s[t >> 5u] = share; }
  workgroupBarrier();
  let ${sum} = ${[...Array(WG / 32).keys()].map((k) => `w_s[${k}]`).join(' + ')};`;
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

// The charges (one workgroup) and GH [N 4], the heads' cotangents (one workgroup), for the long range
// by blocks; lrSg4WGSL and the last post block's backward make their own
export function lrPrepWGSL() {
  return 'enable subgroups;\n' + LR_HEAD + /* wgsl */ `
@group(0) @binding(1) var<storage, read> HO: array<f32>;
@group(0) @binding(2) var<storage, read> PA: array<f32>;
@group(0) @binding(3) var<storage, read_write> QA: array<vec4f>;
var<workgroup> w_s: array<f32, 4>;${CHARGES}
@compute @workgroup_size(128)
fn main(@builtin(local_invocation_index) t: u32) {
  let n = LU.n;
  ${overAtoms('sum', 'raw_charge(i)', 'n', 128)}
  for (var i = t; i < n; i += 128u) { QA[i] = charges(i, (LU.charge - sum) / f32(n)); }
}
`;
}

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
          epair -= k * T;
          dEdr += k * h * invR - c * T * (fma(u, fma(3.0 * u, cw.w, 2.0 * cw.z), cw.y) * INV_PHS);
          let kd = k * T * invD;
          let ks = k * (6.0 * e6 + 8.0 * t8 + 10.0 * t10 - h - 4.0 * gm * dgm * rv * iR2 * (w8 + 2.0 * w10)) * (invDs * D * (1.0 / 14.0));
          gi = vec4f(gi.x, kd * qj.w, kd * qj.z, ks);${sym ? '\n          w_gj[q] += vec3f(kd * qi.w, kd * qi.z, ks);' : ''}
        }
        g += gi; ec += ${sym ? 'epair' : '0.5 * epair'};
        let fv = (dEdr * invR) * d;
        gr -= fv;${sym ? ' w_fg[q] += vec4f(fv, KE * qi.x * ph);' : ''}${vir ? ` vr += ${sym ? '' : '0.5 * '}r * dEdr;` : ''}`;

const PBC_STRUCT = /* wgsl */ `
struct PbcState {
  aHi: vec4f, aLo: vec4f, bHi: vec4f, bLo: vec4f, cHi: vec4f, cLo: vec4f,
  invA: vec4f, invB: vec4f, invC: vec4f, cur: vec4f,
  a0Hi: vec4f, a0Lo: vec4f, b0Hi: vec4f, b0Lo: vec4f, c0Hi: vec4f, c0Lo: vec4f,
  invA0: vec4f, invB0: vec4f, invC0: vec4f, baro: vec4f, lim: vec4f,
}
`;

// the nearest image of a displacement (and of one in two parts, hi + lo); pbc is 'box' for a cell whose
// vectors lie along x, y and z, 'cell' for any other, false without one
const PBC_MIC = (pbc, bind = 5) => pbc ? PBC_STRUCT + `@group(0) @binding(${bind}) var<storage, read> PBC: PbcState;\n` + (pbc === 'box' ? /* wgsl */ `
fn mic_hl(hi: vec3f, lo: vec3f) -> vec3f {
  let f = round((hi + lo) * vec3f(PBC.invA.x, PBC.invB.y, PBC.invC.z));
  return (hi - f * vec3f(PBC.aHi.x, PBC.bHi.y, PBC.cHi.z)) + (lo - f * vec3f(PBC.aLo.x, PBC.bLo.y, PBC.cLo.z));
}
fn mic(d: vec3f) -> vec3f { return d - round(d * vec3f(PBC.invA.x, PBC.invB.y, PBC.invC.z)) * vec3f(PBC.aHi.x, PBC.bHi.y, PBC.cHi.z); }
` : /* wgsl */ `
fn turns(d: vec3f) -> vec3f { return round(vec3f(dot(d, PBC.invA.xyz), dot(d, PBC.invB.xyz), dot(d, PBC.invC.xyz))); }
fn mic(d: vec3f) -> vec3f { let f = turns(d); return d - f.x * PBC.aHi.xyz - f.y * PBC.bHi.xyz - f.z * PBC.cHi.xyz; }
fn mic_hl(hi: vec3f, lo: vec3f) -> vec3f {
  let f = turns(hi + lo);
  return (hi - f.x * PBC.aHi.xyz - f.y * PBC.bHi.xyz - f.z * PBC.cHi.xyz) + (lo - f.x * PBC.aLo.xyz - f.y * PBC.bLo.xyz - f.z * PBC.cLo.xyz);
}
`) : '';

const LR_COMMON = (c, qa = 'read') => 'enable subgroups;\n' + LR_HEAD + DD('LU.zero') + PBC_MIC(c.pbc, 5) + /* wgsl */ `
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

// Every pair twice, for small systems: four atoms per workgroup, a subgroup each, that share 64 atoms
// at a time in workgroup memory; with the charges, which QA keeps
export function lrSg4WGSL(c) {
  return LR_COMMON(c, 'read_write') + /* wgsl */ `
${c.pbc ? '@group(0) @binding(6) var<storage, read_write> VIR: array<f32>;' : ''}
@group(0) @binding(7) var<storage, read> HO: array<f32>;
@group(0) @binding(8) var<storage, read> PA: array<f32>;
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
  var g = vec4f(0.0); var gr = vec3f(0.0); var ec = 0.0;${c.pbc ? ' var vr = 0.0;' : ''}
  for (var base = 0u; base < n; base += 64u) {
    if (t < 64u) {
      let idx = min(base + t, n - 1u);
      w_pos[t] = POS[idx]; w_qa[t] = charges(idx, shift);
    }
    workgroupBarrier();
    if (live) {
      let m = min(64u, n - base);
      for (var q = lane; q < m; q += 32u) {
        let j = base + q;
        if (j == i) { continue; }
        let d = ${c.pbc ? 'mic(w_pos[q].xyz - pi)' : 'w_pos[q].xyz - pi'};
        let r2 = dot(d, d);
        if (!(r2 < RCL2)) { continue; }
        let qj = w_qa[q];
${lrPair({ vir: c.pbc })}
      }
    }
    workgroupBarrier();
  }
  var e = vec2f(ec, 0.0);
  for (var o = 1u; o < 32u; o = o << 1u) { e = dd_add(e, subgroupShuffleXor(e, o)); }
  let gs = dqac(subgroupAdd(g), qi); let grs = subgroupAdd(gr);${c.pbc ? ' let vrs = subgroupAdd(vr);' : ''}
  if (live && lane == 0u) {
    QA[i] = qi;
    ${lrOut('i', 'e', 'gs', 'grs')}
    ${c.pbc ? 'VIR[i] = vrs;' : ''}
  }
}
`;
}

// an atom's long range at place `at` of LRO: energy (double-float), cotangents, force (and, in lrSym's
// parts under PBC, the virial)
const lrStride = (pbc) => (pbc ? 9 : 8);
const lrOut = (at, e, g, f, vir) => /* wgsl */ `let o = (${at}) * ${lrStride(vir)}u;
      LRO[o] = ${e}.x; LRO[o + 1u] = ${e}.y; LRO[o + 2u] = ${g}.x; LRO[o + 3u] = ${g}.y; LRO[o + 4u] = ${g}.z;
      LRO[o + 5u] = ${f}.x; LRO[o + 6u] = ${f}.y; LRO[o + 7u] = ${f}.z;${vir ? ` LRO[o + 8u] = ${vir};` : ''}`;

// Every pair once, by pairs of B-atom blocks bi <= bj, a subgroup's 32 atoms against 32 of the
// other block at a time (inside a block, two sets of 32 take half of their pairs each). LRO [blocks][N] here holds what each block's atoms give each atom, for
// lrSumWGSL to add up. Without a cell, sets of 32 too far apart are skipped, and for those past the
// dispersion's cutoff the charges alone are taken, in full blocks within reach without tests.
export function lrSymWGSL(c, B) {
  const vir = c.pbc, SG = B / 32, away = (a, b) => (vir ? `mic(${a} - ${b})` : `${a} - ${b}`);
  // each thread with another atom at a time. guarded: pairs may lie past the cutoff or the last atom.
  const turns = (pair, guarded = true) => /* wgsl */ `for (var s = ${guarded ? 'first; s < end' : '0u; s < 32u'}; s++) {
        let q = other * 32u + ((lane + s) & 31u);${guarded ? '\n        if (!liveI || bj * B + q >= n || (s == 16u && twice)) { continue; }' : ''}
        let d = ${away('w_pj[q].xyz', 'pi')}; let r2 = dot(d, d);${guarded ? '\n        if (!(r2 < RCL2)) { continue; }' : ''}
        ${pair}
      }`;
  const all = /* wgsl */ `{
      var ec = 0.0;
      ${turns('let qj = w_qj[q];' + lrPair({ sym: true, vir }))}
      e = dd_add(e, vec2f(ec, 0.0));
    }`;
  // a unit charge's force and potential, each atom's times the other's charge
  const charges = (guarded) => /* wgsl */ `{
      var f = vec4f(0.0);
      ${turns(/* wgsl */ `let invR = inverseSqrt(r2); let r = r2 * invR;
        ${PHI_AT}
        let unit = vec4f((dph * invR) * d, ph);
        f += w_pj[q].w * unit; w_fj[q] += qi.x * unit;`, guarded)}
      f *= KE;
      g.x += f.w; gr -= qi.x * f.xyz; e = dd_add(e, vec2f(qi.x * f.w, 0.0));
    }`;
  return LR_COMMON(c) + /* wgsl */ `
const B = ${B}u;
var<workgroup> w_pj: array<vec4f, B>;
var<workgroup> w_qj: array<vec4f, B>;
var<workgroup> w_gj: array<vec3f, B>;
var<workgroup> w_fg: array<vec4f, B>;
${vir ? '' : /* wgsl */ `var<workgroup> w_fj: array<vec4f, B>;
struct Box { lo: vec3f, hi: vec3f }
var<workgroup> w_box: array<Box, ${2 * SG}>;   // around each 32 of bi, then of bj`}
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

  let sg = t >> 5u; let lane = t & 31u;
  let i = bi * B + t; let liveI = i < n; let ic = min(i, n - 1u);
  let j0 = bj * B + t; let liveJ0 = j0 < n; let jc0 = min(j0, n - 1u);
  let pi = POS[ic].xyz; let qi = QA[ic];
  let pj0 = POS[jc0].xyz; let qj0 = QA[jc0];
  w_pj[t] = vec4f(pj0, qj0.x);
  w_qj[t] = qj0;
  ${vir ? '' : /* wgsl */ `let boxI = Box(subgroupMin(pi), subgroupMax(pi)); let boxJ = Box(subgroupMin(pj0), subgroupMax(pj0));
  if (lane == 0u) { w_box[sg] = boxI; w_box[${SG}u + sg] = boxJ; }`}
  workgroupBarrier();
  var e = vec2f(0.0); var g = vec4f(0.0); var gr = vec3f(0.0);${vir ? ' var vr = 0.0;' : ''}

  let own = bi == bj;${vir ? '' : ' let full = !own && bj * B + B <= n;'}
  for (var step = 0u; step < ${SG}u; step++) {
    let other = sg ^ step;
    let first = select(0u, 1u, own && other <= sg); let end = select(32u, 16u + first, own); let twice = own && step == 0u && lane > 15u;
    ${vir ? all : /* wgsl */ `let box = w_box[${SG}u + other];
    let gap = max(vec3f(0.0), max(box.lo - boxI.hi, boxI.lo - box.hi)); let near2 = dot(gap, gap);
    let span = max(box.hi - boxI.lo, boxI.hi - box.lo);
    if (near2 < RCL2) {
      if (near2 < DCUT2) ${all} else if (full && dot(span, span) < RCL2) ${charges(false)} else ${charges(true)}
    }`}
    workgroupBarrier();
  }
  let fj = w_fg[t]${vir ? '' : ' + KE * w_fj[t] * vec4f(qj0.xxx, 1.0)'}; let gj = vec4f(fj.w, w_gj[t]); let grj = fj.xyz;
  if (own) { g += gj; gr += grj; }
  if (liveI) {
    let ga = dqac(g, qi);
    ${lrOut('bj * n + i', 'e', 'ga', 'gr', vir && 'vr')}
  }
  if (liveJ0 && !own) {
    let zero = vec2f(0.0); let ga = dqac(gj, qj0);
    ${lrOut('bi * n + j0', 'zero', 'ga', 'grj', vir && '0.0')}
  }
}
`;
}

export function lrSumWGSL({ pbc }, B) {
  return LR_HEAD + DD('LU.zero') + /* wgsl */ `
@group(0) @binding(1) var<storage, read> PART: array<f32>;
@group(0) @binding(2) var<storage, read_write> LRO: array<f32>;
${pbc ? '@group(0) @binding(3) var<storage, read_write> VIR: array<f32>;' : ''}
@compute @workgroup_size(64)
fn main(@builtin(workgroup_id) wg: vec3u, @builtin(local_invocation_index) t: u32) {
  let n = LU.n;
  let i = (wg.x + wg.y * 65535u) * 64u + t;
  if (i >= n) { return; }
  let nb = (n + ${B - 1}u) / ${B}u;
  var e = vec2f(0.0); var g = vec3f(0.0); var gr = vec3f(0.0);${pbc ? ' var vr = 0.0;' : ''}
  for (var b = 0u; b < nb; b++) {
    let o = (b * n + i) * ${lrStride(pbc)}u;
    let e0 = PART[o]; let e1 = PART[o + 1u];
    if (e0 != 0.0 || e1 != 0.0) { e = dd_add(e, vec2f(e0, e1)); }
    g += vec3f(PART[o + 2u], PART[o + 3u], PART[o + 4u]);
    gr += vec3f(PART[o + 5u], PART[o + 6u], PART[o + 7u]);${pbc ? ' vr += PART[o + 8u];' : ''}
  }
  ${lrOut('i', 'e', 'g', 'gr')}${pbc ? '\n  VIR[i] = vr;' : ''}
}
`;
}

export function lrFinishWGSL() {
  return 'enable subgroups;\n' + LR_HEAD + /* wgsl */ `
@group(0) @binding(1) var<storage, read> HO: array<f32>;
@group(0) @binding(2) var<storage, read> PA: array<f32>;
@group(0) @binding(3) var<storage, read> LRO: array<f32>;
@group(0) @binding(4) var<storage, read_write> GH: array<vec4f>;
var<workgroup> w_s: array<f32, 4>;${HEADS_BACK}
@compute @workgroup_size(128)
fn main(@builtin(local_invocation_index) t: u32) {
  let n = LU.n;
  ${overAtoms('sum', 'LRO[i * 8u + 2u]', 'n', 128)}
  for (var i = t; i < n; i += 128u) { GH[i] = heads_back(i, sum / f32(n)); }
}
`;
}

// 3D reciprocal-space Ewald electrostatics for periodic cells (paired with real-space Ewald
// V(r) = erf(r/sigma)/r - erf(r/(sqrt(2)*eta))/r in PHI).
// Pass 1 (ewaldStructWGSL): 1 subgroup per half-space k-vector (4 k-vectors/WG), computes structure
// factor C_k + i S_k and stores KSF[k] = (G_k C_k, G_k S_k, 0.5 G_k |S_k|^2, 0.5 G_k (eta^2 k^2 - 1) |S_k|^2).
export function ewaldStructWGSL(ke) {
  return 'enable subgroups;\n' + PBC_STRUCT + /* wgsl */ `
struct EwaldU { n: u32, nk: u32, zero: u32, pad: u32, eta: f32, charge: f32, pad0: f32, pad1: f32 }
const FOUR_PI_KE: f32 = ${fl(4 * Math.PI * ke)};
@group(0) @binding(0) var<uniform> EU: EwaldU;
@group(0) @binding(1) var<storage, read> POS: array<vec4f>;
@group(0) @binding(2) var<storage, read> QA: array<vec4f>;
@group(0) @binding(3) var<storage, read> KVEC: array<vec4f>;
@group(0) @binding(4) var<storage, read> PBC: PbcState;
@group(0) @binding(5) var<storage, read_write> KSF: array<vec4f>;
var<workgroup> w_pq: array<vec4f, 64>;
@compute @workgroup_size(128)
fn main(@builtin(workgroup_id) wg: vec3u, @builtin(local_invocation_index) t: u32) {
  let n = EU.n; let nk = EU.nk;
  let sg = t >> 5u; let lane = t & 31u;
  let ki = (wg.x + wg.y * 65535u) * 4u + sg;
  let live = ki < nk;
  let kv0 = KVEC[min(ki, max(1u, nk) - 1u)];
  let invS = 1.0 / max(1e-8, PBC.cur.x + PBC.cur.y);
  let kvec = kv0.xyz * invS;
  var ck = 0.0; var sk = 0.0;
  for (var base = 0u; base < n; base += 64u) {
    if (t < 64u) {
      let idx = min(base + t, n - 1u);
      w_pq[t] = vec4f(POS[idx].xyz, QA[idx].x);
    }
    workgroupBarrier();
    if (live) {
      let m = min(64u, n - base);
      for (var q = lane; q < m; q += 32u) {
        let pq = w_pq[q];
        let th = dot(kvec, pq.xyz);
        ck += pq.w * cos(th);
        sk += pq.w * sin(th);
      }
    }
    workgroupBarrier();
  }
  let csum = subgroupAdd(ck);
  let ssum = subgroupAdd(sk);
  if (live && lane == 0u) {
    let k2 = max(1e-12, dot(kvec, kvec));
    let eta2k2 = (EU.eta * EU.eta) * k2;
    let vol = max(1e-6, PBC.cur.z);
    let gk = kv0.w * (FOUR_PI_KE / (vol * k2)) * exp(-0.5 * eta2k2);
    let s2 = csum * csum + ssum * ssum;
    KSF[ki] = vec4f(gk * csum, gk * ssum, 0.5 * gk * s2, 0.5 * gk * (eta2k2 - 1.0) * s2);
  }
}
`;
}

// Pass 2 (ewaldForceWGSL): 1 subgroup per atom (4 atoms/WG), accumulates k-space + self + background
// energy, dE/dq_i, dE/dR_i into LRO (before lrFinishWGSL!) and k-space isotropic virial into VIR[0].
export function ewaldForceWGSL(ke) {
  return 'enable subgroups;\n' + PBC_STRUCT + /* wgsl */ `
struct EwaldU { n: u32, nk: u32, zero: u32, pad: u32, eta: f32, charge: f32, pad0: f32, pad1: f32 }
` + DD('EU.zero') + /* wgsl */ `
const SELF_PREF: f32 = ${fl((2 * ke) / Math.sqrt(2 * Math.PI))};
const BG_PREF: f32 = ${fl(Math.PI * ke)};
@group(0) @binding(0) var<uniform> EU: EwaldU;
@group(0) @binding(1) var<storage, read> POS: array<vec4f>;
@group(0) @binding(2) var<storage, read> QA: array<vec4f>;
@group(0) @binding(3) var<storage, read> KVEC: array<vec4f>;
@group(0) @binding(4) var<storage, read> KSF: array<vec4f>;
@group(0) @binding(5) var<storage, read> PBC: PbcState;
@group(0) @binding(6) var<storage, read_write> LRO: array<f32>;
@group(0) @binding(7) var<storage, read_write> VIR: array<f32>;
var<workgroup> w_kv: array<vec4f, 64>;
var<workgroup> w_sf: array<vec4f, 64>;
@compute @workgroup_size(128)
fn main(@builtin(workgroup_id) wg: vec3u, @builtin(local_invocation_index) t: u32) {
  let n = EU.n; let nk = EU.nk;
  let sg = t >> 5u; let lane = t & 31u;
  let i = (wg.x + wg.y * 65535u) * 4u + sg;
  let live = i < n;
  let ic = min(i, n - 1u);
  let pi = POS[ic].xyz;
  let qi = QA[ic].x;
  let invS = 1.0 / max(1e-8, PBC.cur.x + PBC.cur.y);
  let vol = max(1e-6, PBC.cur.z);
  var dq = 0.0;
  var gr = vec3f(0.0);
  var vk = 0.0;
  for (var base = 0u; base < nk; base += 64u) {
    if (t < 64u && base + t < nk) {
      w_kv[t] = vec4f(KVEC[base + t].xyz * invS, 0.0);
      w_sf[t] = KSF[base + t];
    }
    workgroupBarrier();
    let m = min(64u, nk - base);
    if (live) {
      for (var q = lane; q < m; q += 32u) {
        let kv = w_kv[q].xyz;
        let sf = w_sf[q];
        let th = dot(kv, pi);
        let c = cos(th); let s = sin(th);
        dq += sf.x * c + sf.y * s;
        gr += (-sf.x * s + sf.y * c) * kv;
        if (i == 0u) { vk += sf.w; }
      }
    }
    workgroupBarrier();
  }
  let dqs = subgroupAdd(dq);
  let grs = subgroupAdd(gr) * qi;
  let vks = subgroupAdd(vk);
  if (live && lane == 0u) {
    let eta2 = EU.eta * EU.eta;
    let dqTot = dqs - (SELF_PREF / EU.eta) * qi - (2.0 * BG_PREF * eta2 / vol) * EU.charge;
    let de = 0.5 * qi * dqTot;
    let o = i * 8u;
    let esum = dd_add(vec2f(LRO[o], LRO[o + 1u]), vec2f(de, 0.0));
    LRO[o] = esum.x; LRO[o + 1u] = esum.y;
    LRO[o + 2u] += dqTot;
    LRO[o + 5u] += grs.x; LRO[o + 6u] += grs.y; LRO[o + 7u] += grs.z;
    if (i == 0u) {
      VIR[0] += vks + (3.0 * BG_PREF * eta2 / vol) * (EU.charge * EU.charge);
    }
  }
}
`;
}

// threads whose subgroup is not the 32 consecutive invocations the kernels assume, in workgroups of
// `size` (the kernels': 128 for Tauri S and M, 256 for L)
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
// atoms at one position, 2 a row longer than K, 4 a non-finite force or energy), 2 the MD step whose
// forces FE holds, 3 the kinetic energy (float32 bits).
const GEOM_HEAD = /* wgsl */ `
struct Dims { n: u32, k: u32, lr: f32, l0: f32 }
@group(0) @binding(0) var<uniform> UD: Dims;
fn item(wg: vec3u, t: u32) -> u32 { return (wg.x + wg.y * 65535u) * 64u + t; }
`;

// The rows (IDX, as the attention kernels read them; its last part here the row's atoms before i):
// every atom within the cutoff, ascending. verlet: the wider rows (cutoff + skin) that MD and
// relaxation prune theirs from (IDX_V [N KV] | cnt, -1 for a row longer than KV), made again only when
// ST[4] says an atom has moved more than 0.48 of the skin since the positions kept in
// POS_REF. They take the positions' high parts: a pair's difference there is exactly the other's reversed,
// and pairsWGSL cuts off at the exact distance.
const VERLET_HEAD = /* wgsl */ `
struct VerletU { n: u32, k: u32, kv: u32, pad: u32 }
@group(0) @binding(0) var<uniform> VU: VerletU;
fn item(wg: vec3u, t: u32) -> u32 { return (wg.x + wg.y * 65535u) * 64u + t; }
`;
const rowsHead = (c, verlet) => 'enable subgroups;\n' + (verlet ? VERLET_HEAD : GEOM_HEAD) +
  `const RC2: f32 = ${fl(c.rc ** 2)}; const RC2_V: f32 = ${fl((c.rc + c.skin) ** 2)};\n`;
const rowSizes = (verlet) => (verlet ? 'let n = VU.n; let K = VU.k; let KV = VU.kv;' : 'let n = UD.n; let K = UD.k;');
// atom j into the row of atom i (at xi, c atoms so far) if it is within the cutoff
const keepNear = (pbc, j, pos, verlet, on = '') => /* wgsl */ `
        let d = ${pbc ? `mic(${pos}.xyz - xi)` : `${pos}.xyz - xi`};
        let r2 = dot(d, d);
        if (${on}r2 < ${verlet ? 'RC2_V' : 'RC2'}) {${verlet ? `
          if (c < KV) { IDX_V[i * KV + c] = i32(${j}); }
          c += 1u;` : `
          if (r2 < 1e-8) { close = true; }
          if (c < K) { IDX[2u * (i * K + c)] = i32(${j}); }
          c += 1u; if (${j} < i) { below += 1u; }`}
        }`;
const endRow = (verlet) => (verlet ? 'if (live) { IDX_V[n * KV + i] = select(-1, i32(c), c <= KV); }' : /* wgsl */ `let mc = subgroupMax(select(0u, c, live));
  if (subgroupElect()) { atomicMax(&ST[0], mc); }
  if (!live) { return; }
  IDX[2u * (n * K + i)] = i32(min(c, K)); IDX[2u * (n * K + i) + 1u] = i32(min(below, K));
  if (c > K) { atomicOr(&ST[1], 2u); }
  if (close) { atomicOr(&ST[1], 1u); }`);

// one thread per atom over all atoms in tiles of 64
const allAtoms = (pbc, verlet) => /* wgsl */ `for (var base = 0u; base < n; base += 64u) {
    if (base + t < n) { w_x[t] = POS[base + t]; }
    workgroupBarrier();
    if (live) {
      let m = min(64u, n - base);
      for (var q = 0u; q < m; q++) {
        if (base + q == i) { continue; }${keepNear(pbc, 'base + q', 'w_x[q]', verlet)}
      }
    }
    workgroupBarrier();
  }
  ${endRow(verlet)}`;
export function rowsWGSL(c) {
  return rowsHead(c) + PBC_MIC(c.pbc, 4) + /* wgsl */ `
@group(0) @binding(1) var<storage, read> POS: array<vec4f>;
@group(0) @binding(2) var<storage, read_write> IDX: array<i32>;
@group(0) @binding(3) var<storage, read_write> ST: array<atomic<u32>, 8>;
var<workgroup> w_x: array<vec4f, 64>;
@compute @workgroup_size(64)
fn main(@builtin(workgroup_id) wg: vec3u, @builtin(local_invocation_index) t: u32) {
  ${rowSizes()}
  let i = item(wg, t); let live = i < n; let xi = POS[min(i, n - 1u)].xyz;
  var c = 0u; var below = 0u; var close = false;
  ${allAtoms(c.pbc)}
}
`;
}

// GPU 3D spatial cell list for large N (eliminates O(N^2) neighbour search in rows while falling
// back seamlessly to an exact O(N^2) scan if atoms span more than maxCells grid cells).
const CELL_META = 'struct CellMeta { lo: vec3f, ok: u32, dims: vec3u, nCells: u32 }'; // ok: 1 grid, 0 none, 2 rows still good
const CELL_HEAD = /* wgsl */ `
struct CellU { n: u32, maxCells: u32, invCell: f32, pad: f32 }
${CELL_META}
fn item(wg: vec3u, t: u32) -> u32 { return (wg.x + wg.y * 65535u) * 64u + t; }
`;

export function cellBoundWGSL(verlet = false) {
  return 'enable subgroups;\n' + CELL_HEAD + /* wgsl */ `
@group(0) @binding(0) var<uniform> CU: CellU;
@group(0) @binding(1) var<storage, read> POS: array<vec4f>;
@group(0) @binding(2) var<storage, read_write> META: CellMeta;
@group(0) @binding(3) var<storage, read_write> CNT: array<u32>;
${verlet ? '@group(0) @binding(4) var<storage, read> ST: array<u32, 8>;' : ''}
var<workgroup> w_lo: array<vec3f, 8>;
var<workgroup> w_hi: array<vec3f, 8>;
var<workgroup> w_nc: u32;
@compute @workgroup_size(256)
fn main(@builtin(local_invocation_index) t: u32) {
  ${verlet ? `if (t == 0u) { w_nc = ST[4]; }
  if (workgroupUniformLoad(&w_nc) == 0u) {
    if (t == 0u) { META.ok = 2u; }
    return;
  }` : ''}
  let n = CU.n;
  var lo = vec3f(1e30); var hi = vec3f(-1e30);
  for (var i = t; i < n; i += 256u) {
    let p = POS[i].xyz;
    lo = min(lo, p); hi = max(hi, p);
  }
  lo = subgroupMin(lo); hi = subgroupMax(hi);
  let sg = t >> 5u; let lane = t & 31u;
  if (lane == 0u) { w_lo[sg] = lo; w_hi[sg] = hi; }
  workgroupBarrier();
  if (t == 0u) {
    var flo = w_lo[0]; var fhi = w_hi[0];
    for (var s = 1u; s < 8u; s++) { flo = min(flo, w_lo[s]); fhi = max(fhi, w_hi[s]); }
    let span = max(vec3f(0.0), (fhi - flo) * CU.invCell);
    let df = floor(span) + vec3f(1.0);
    let ok = all(df <= vec3f(f32(CU.maxCells))) && (df.x * df.y * df.z <= f32(CU.maxCells));
    let d = select(vec3u(1u), vec3u(df), ok);
    let nc = select(0u, d.x * d.y * d.z, ok);
    META.lo = flo; META.dims = d; META.nCells = nc;
    META.ok = select(0u, 1u, ok);
    w_nc = nc;
  }
  let nc = workgroupUniformLoad(&w_nc);
  for (var c = t; c < nc; c += 256u) { CNT[c] = 0u; }
}
`;
}

export function cellCountWGSL() {
  return CELL_HEAD + /* wgsl */ `
@group(0) @binding(0) var<uniform> CU: CellU;
@group(0) @binding(1) var<storage, read> POS: array<vec4f>;
@group(0) @binding(2) var<storage, read> META: CellMeta;
@group(0) @binding(3) var<storage, read_write> CNT: array<atomic<u32>>;
@group(0) @binding(4) var<storage, read_write> CID: array<u32>;
@compute @workgroup_size(64)
fn main(@builtin(workgroup_id) wg: vec3u, @builtin(local_invocation_index) t: u32) {
  let i = item(wg, t);
  if (i >= CU.n || META.ok != 1u) { return; }
  let c = min(vec3u(max(vec3f(0.0), floor((POS[i].xyz - META.lo) * CU.invCell))), META.dims - vec3u(1u));
  let cid = (c.x * META.dims.y + c.y) * META.dims.z + c.z;
  CID[i] = cid;
  atomicAdd(&CNT[cid], 1u);
}
`;
}

export function cellScanWGSL() {
  return 'enable subgroups;\n' + CELL_HEAD + /* wgsl */ `
@group(0) @binding(0) var<storage, read> META: CellMeta;
@group(0) @binding(1) var<storage, read> CNT: array<u32>;
@group(0) @binding(2) var<storage, read_write> OFF: array<u32>;
@group(0) @binding(3) var<storage, read_write> CUR: array<u32>;
var<workgroup> w_sg: array<u32, 8>;
var<workgroup> w_tot: u32;
var<workgroup> w_nc: u32;
@compute @workgroup_size(256)
fn main(@builtin(local_invocation_index) t: u32) {
  if (t == 0u) { w_nc = select(0u, META.nCells, META.ok == 1u); w_tot = 0u; }
  let nc = workgroupUniformLoad(&w_nc);
  if (nc == 0u) { return; }
  let sg = t >> 5u; let lane = t & 31u;
  for (var base = 0u; base < nc; base += 256u) {
    let idx = base + t;
    let v = select(0u, CNT[idx], idx < nc);
    let p = subgroupExclusiveAdd(v);
    if (lane == 31u) { w_sg[sg] = p + v; }
    workgroupBarrier();
    var sgOff = 0u;
    for (var s = 0u; s < sg; s++) { sgOff += w_sg[s]; }
    let gOff = w_tot + sgOff + p;
    if (idx < nc) { OFF[idx] = gOff; CUR[idx] = gOff; }
    workgroupBarrier();
    if (t == 0u) {
      var bt = 0u;
      for (var s = 0u; s < 8u; s++) { bt += w_sg[s]; }
      w_tot += bt;
    }
    workgroupBarrier();
  }
  if (t == 0u) { OFF[nc] = w_tot; }
}
`;
}

export function cellScatterWGSL() {
  return CELL_HEAD + /* wgsl */ `
@group(0) @binding(0) var<uniform> CU: CellU;
@group(0) @binding(1) var<storage, read> POS: array<vec4f>;
@group(0) @binding(2) var<storage, read> META: CellMeta;
@group(0) @binding(3) var<storage, read> CID: array<u32>;
@group(0) @binding(4) var<storage, read_write> CUR: array<atomic<u32>>;
@group(0) @binding(5) var<storage, read_write> ORD: array<u32>;
@group(0) @binding(6) var<storage, read_write> POS_S: array<vec4f>;
@compute @workgroup_size(64)
fn main(@builtin(workgroup_id) wg: vec3u, @builtin(local_invocation_index) t: u32) {
  let i = item(wg, t);
  if (i >= CU.n || META.ok == 2u) { return; }
  var dst = i;
  if (META.ok == 1u) { dst = atomicAdd(&CUR[CID[i]], 1u); }
  ORD[dst] = i;
  POS_S[dst] = POS[i];
}
`;
}

// from the 27 cells around the atom's, or from all atoms when the grid would take too many cells
export function rowsCellWGSL(c, verlet = false) {
  const row = verlet ? 'IDX_V' : 'IDX';
  return rowsHead(c, verlet) + CELL_META + /* wgsl */ `
@group(0) @binding(1) var<storage, read> META: CellMeta;
@group(0) @binding(2) var<storage, read> OFF: array<u32>;
@group(0) @binding(3) var<storage, read> CID: array<u32>;
@group(0) @binding(4) var<storage, read> ORD: array<u32>;
@group(0) @binding(5) var<storage, read> POS_S: array<vec4f>;
@group(0) @binding(6) var<storage, read_write> ${verlet ? 'IDX_V' : 'IDX'}: array<i32>;
@group(0) @binding(7) var<storage, read_write> ${verlet ? 'POS_REF: array<vec4f>' : 'ST: array<atomic<u32>, 8>'};
@compute @workgroup_size(64)
fn main(@builtin(workgroup_id) wg: vec3u, @builtin(local_invocation_index) t: u32) {
  ${verlet ? 'if (META.ok == 2u) { return; }' : ''}
  let s = item(wg, t);
  ${rowSizes(verlet)}
  let live = s < n;
  var c = 0u; var below = 0u; var close = false; var i = 0u;
  if (live) {
    i = ORD[s];
    let xi = POS_S[s].xyz;${verlet ? ' POS_REF[i] = POS_S[s];' : ''}
    // the runs of cells along z around the atom's; without a grid, one run of all atoms
    let grid = META.ok == 1u;
    let dim = vec3i(META.dims);
    let cid = i32(select(0u, CID[i], grid));
    let at = vec3i(cid / (dim.y * dim.z), (cid / dim.z) % dim.y, cid % dim.z);
    let first = max(vec3i(0), at - 1); let last = min(dim - 1, at + 1);
    for (var ax = first.x; ax <= last.x; ax++) {
      for (var ay = first.y; ay <= last.y; ay++) {
        var q = 0u; var end = n;
        if (grid) {
          let row = (ax * dim.y + ay) * dim.z;
          q = OFF[row + first.z]; end = OFF[row + last.z + 1];
        }
        for (; q < end; q++) {
          if (q == s) { continue; }${keepNear(false, 'ORD[q]', 'POS_S[q]', verlet)}
        }
      }
    }
    // ascending, for pairsWGSL's binary search (shell sort)
    if (c <= ${verlet ? 'KV' : 'K'}) {
      let base = i * ${verlet ? 'KV' : 'K'};
      for (var gap = 64u; gap > 0u; gap >>= 2u) {
        for (var k = gap; k < c; k++) {
          let v = ${row}[base + k];
          var p = k;
          while (p >= gap && ${row}[base + p - gap] > v) {
            ${row}[base + p] = ${row}[base + p - gap];
            p -= gap;
          }
          ${row}[base + p] = v;
        }
      }
    }
  }
  ${endRow(verlet)}
}
`;
}

// the rows from the wide ones, by one thread per atom; make: which it first makes again where ST[4]
// says so (by cells there is a kernel of its own, rowsCellWGSL)
export function pruneVerletWGSL(c, make = false) {
  return rowsHead(c, true) + PBC_MIC(c.pbc, make ? 6 : 5) + /* wgsl */ `
@group(0) @binding(1) var<storage, read> POS: array<vec4f>;
@group(0) @binding(2) var<storage, ${make ? 'read_write' : 'read'}> IDX_V: array<i32>;
@group(0) @binding(3) var<storage, read_write> IDX: array<i32>;
@group(0) @binding(4) var<storage, read_write> ST: array<atomic<u32>, 8>;
${make ? `@group(0) @binding(5) var<storage, read_write> POS_REF: array<vec4f>;
var<workgroup> w_dirty: u32;
var<workgroup> w_x: array<vec4f, 64>;` : ''}
@compute @workgroup_size(64)
fn main(@builtin(workgroup_id) wg: vec3u, @builtin(local_invocation_index) t: u32) {
  ${rowSizes(true)}
  let i = item(wg, t); let live = i < n; let xi = POS[min(i, n - 1u)].xyz;
  ${make ? /* wgsl */ `if (t == 0u) { w_dirty = atomicLoad(&ST[4]); }
  if (workgroupUniformLoad(&w_dirty) != 0u) {
  var c = 0u;
  if (live) { POS_REF[i] = POS[i]; }
  ${allAtoms(c.pbc, true)}
  }` : ''}
  var c = 0u; var below = 0u; var close = false;
  if (live) {
    let cv = IDX_V[n * KV + i]; let m = select(n, u32(cv), cv >= 0);
    // eight a turn, for their loads to wait together
    for (var at = 0u; at < m; at += 8u) {
      ${[0, 1, 2, 3, 4, 5, 6, 7].map((q) => `let k${q} = min(at + ${q}u, m - 1u); let j${q} = select(k${q}, u32(IDX_V[i * KV + k${q}]), cv >= 0); let x${q} = POS[j${q}];`).join('\n      ')}
      ${[0, 1, 2, 3, 4, 5, 6, 7].map((q) => `{${keepNear(c.pbc, 'j' + q, 'x' + q, false, `at + ${q}u < m && j${q} != i && `)}\n      }`).join('\n      ')}
    }
  }
  ${endRow()}
}
`;
}

// where each row's pairs start (a prefix sum by one workgroup): IDX's last part, PL[0]. More pairs
// than there is room for: ST[1] |= 2 and their number / 64 above its low byte
export function pairStartsWGSL() {
  return 'enable subgroups;\n' + GEOM_HEAD + /* wgsl */ `
@group(0) @binding(1) var<storage, read_write> IDX: array<i32>;
@group(0) @binding(2) var<storage, read_write> PL: array<vec2u>;
@group(0) @binding(3) var<storage, read_write> ST: array<atomic<u32>, 8>;
var<workgroup> w_s: array<i32, 8>;
@compute @workgroup_size(256)
fn main(@builtin(local_invocation_index) t: u32) {
  let n = UD.n; let cnt = 2u * n * UD.k; let first = cnt + 1u;
  let each = (n + 255u) / 256u; let lo = min(t * each, n); let hi = min(lo + each, n);
  var s = 0;
  for (var i = lo; i < hi; i++) { s += IDX[cnt + 2u * i] - IDX[first + 2u * i]; }
  var o = subgroupExclusiveAdd(s);
  if ((t & 31u) == 31u) { w_s[t >> 5u] = o + s; }
  workgroupBarrier();
  for (var g = 0u; g < (t >> 5u); g++) { o += w_s[g]; }
  for (var i = lo; i < hi; i++) { let below = IDX[first + 2u * i]; IDX[first + 2u * i] = o - below; o += IDX[cnt + 2u * i] - below; }
  if (t == 255u) {
    let np = u32(o); let room = arrayLength(&PL) - 1u; PL[0] = vec2u(min(np, room), n);
    if (np > room) { atomicOr(&ST[1], 2u | ((np / 64u + 1u) << 8u)); }
  }
}
`;
}

// per slot (one thread each) its pair, and for j > i the pair: its atoms (PL), what the attention
// takes (GP, Y; the harmonics Y at u, the unit vector from i to j). PT per
// element pair (lower Z first, both from 1): r_min + floor width, a [NK], b [NK].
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
    IDX[2u * a + 1u] = IDX[first + 2u * j] + i32(lo);
    return;
  }
  let p = u32(IDX[first + 2u * i]) + k;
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
  let x = u.x; let uy = u.y; let z = u.z; let xx = x * x; let yy = uy * uy; let zz = z * z; let b = p * ${d.M}u;
  ${d.yc.map((v, m) => `Y[b + ${m}u] = ${H}(${YLM[v]});`).join(' ')}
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
  let et = PA[i * 8u + 5u] * HO[i * 4u] + PA[i * 8u + 6u] + e + LRO[i * 8u] + LRO[i * 8u + 1u];
  FE[i] = vec4f(-g, et);
  if (nonfinite(g.x) || nonfinite(g.y) || nonfinite(g.z) || nonfinite(et)) { atomicOr(&ST[1], 4u); }
}
`;
}

// BAOAB Langevin steps (one workgroup), as browser-simulation.mjs takes them in float64. 'A' goes from
// step s = ST[2] to s + 1: the second half kick of s (none at s = 0) with the first of s + 1, both with
// F(x_s); the centre-of-mass velocity out; half drift; friction and noise, its centre-of-mass part out;
// half drift; plus C-rescale isotropic barostat step when NPT is active; ST[4] for the wide rows.
// 'B' looks at step s, for a kept frame and the barostat: the velocities after its second half kick
// (VF), the kinetic energy, plus instantaneous pressure & cell scale when pbc=true.
export function mdWGSL(phase, skin = 0.8, pbc = false) {
  const skinHalf = 0.48 * skin;
  const skinHalf2 = skinHalf ** 2;
  return 'enable subgroups;\n' + DD('MU.zero') + (pbc ? PBC_STRUCT : '') + /* wgsl */ `
struct MD { n: u32, seed: u32, zero: u32, pad: u32, h: f32, decay: f32, ns: f32, inv_m: f32 }
const SKIN_HALF: f32 = ${fl(skinHalf)};
const SKIN_HALF2: f32 = ${fl(skinHalf2)};
@group(0) @binding(0) var<uniform> MU: MD;
${phase === 'A' ? `@group(0) @binding(1) var<storage, read_write> POS: array<vec4f>;
@group(0) @binding(2) var<storage, read_write> XL: array<vec4f>;` : '@group(0) @binding(1) var<storage, read_write> VF: array<vec4f>;'}
@group(0) @binding(3) var<storage, ${phase === 'A' ? 'read_write' : 'read'}> V: array<vec4f>;
@group(0) @binding(4) var<storage, read> FE: array<vec4f>;
@group(0) @binding(5) var<storage, read> AM: array<vec4f>;
@group(0) @binding(6) var<storage, read_write> ST: array<atomic<u32>, 8>;
${phase === 'A' ? `@group(0) @binding(7) var<storage, read> POS_REF: array<vec4f>;
${pbc ? '@group(0) @binding(8) var<storage, read_write> PBC: PbcState;' : ''}` : (pbc ? `@group(0) @binding(7) var<storage, read> VIR: array<f32>;
@group(0) @binding(8) var<storage, read> PBC: PbcState;` : '')}
var<workgroup> w_p: array<vec4f, 8>;
${phase === 'A' ? 'var<workgroup> w_q: array<vec4f, 8>;\nvar<workgroup> w_dirty: atomic<u32>;' : ''}
var<workgroup> w_u: u32;
${phase === 'A' && pbc ? `var<workgroup> w_mu: f32;
var<workgroup> w_box_dr: f32;` : ''}
fn pcg(v: u32) -> u32 {
  let s = v * 747796405u + 2891336453u;
  let w = ((s >> ((s >> 28u) + 4u)) ^ s) * 277803737u;
  return (w >> 22u) ^ w;
}
fn gauss3(s: u32, i: u32) -> vec3f {
  let key = pcg(MU.seed ^ pcg(s));
  var g = vec3f(0.0);
  for (var a = 0u; a < 3u; a++) {
    let u1 = (f32(pcg(key ^ pcg(6u * i + 2u * a)) >> 8u) + 0.5) * (1.0 / 16777216.0);
    let u2 = f32(pcg(key ^ pcg(6u * i + 2u * a + 1u)) >> 8u) * (1.0 / 16777216.0);
    g[a] = sqrt(-2.0 * log(u1)) * cos(6.28318531 * u2);
  }
  return g;
}
@compute @workgroup_size(256)
fn main(@builtin(local_invocation_index) t: u32) {
  if (t == 0u) {
    w_u = atomicLoad(&ST[1]);
    ${phase === 'A' ? 'atomicStore(&w_dirty, 0u);' : ''}
  }
  if (workgroupUniformLoad(&w_u) != 0u) { return; }
  let n = MU.n;
  let sg = t >> 5u; let lane = t & 31u;
  let half = select(0.0, MU.h, atomicLoad(&ST[2]) > 0u);
  ${phase === 'B' ? /* wgsl */ `var p = vec4f(0.0);
  for (var i = t; i < n; i += 256u) {
    let v = V[i].xyz + half * FE[i].xyz * AM[i].x;
    VF[i] = vec4f(v, 0.0);
    p += vec4f(AM[i].z * v, 0.0);
  }
  let ps = subgroupAdd(p);
  if (lane == 0u) { w_p[sg] = ps; }
  workgroupBarrier();
  var pTot = w_p[0];
  for (var k = 1u; k < 8u; k++) { pTot += w_p[k]; }
  let vcm = select(vec3f(0.0), pTot.xyz * MU.inv_m, half > 0.0);
  workgroupBarrier();
  var ke = 0.0;${pbc ? ' var vir = 0.0;' : ''}
  for (var i = t; i < n; i += 256u) {
    let v = VF[i].xyz - vcm;
    VF[i] = vec4f(v, 0.0);
    ke += 0.5 * AM[i].z * dot(v, v);
    ${pbc ? 'vir += VIR[i];' : ''}
  }
  let kv = subgroupAdd(vec4f(ke, ${pbc ? 'vir' : '0.0'}, 0.0, 0.0));
  if (lane == 0u) { w_p[sg] = kv; }
  workgroupBarrier();
  if (t == 0u) {
    var tot = w_p[0];
    for (var k = 1u; k < 8u; k++) { tot += w_p[k]; }
    atomicStore(&ST[3], bitcast<u32>(tot.x));
    ${pbc ? `let vol = max(1e-6, PBC.cur.z);
    let pBar = ((2.0 * tot.x - tot.y) / (3.0 * vol)) * 1602176.634;
    atomicStore(&ST[5], bitcast<u32>(PBC.cur.x));
    atomicStore(&ST[6], bitcast<u32>(PBC.cur.y));
    atomicStore(&ST[7], bitcast<u32>(pBar));` : ''}
  }` : /* wgsl */ `let s = atomicLoad(&ST[2]) + 1u;
  var p = vec4f(0.0); var q = vec4f(0.0);
  var v_first = vec3f(0.0); var g_first = vec3f(0.0);
  for (var i = t; i < n; i += 256u) {
    let am = AM[i];
    let v = V[i].xyz + (half + MU.h) * FE[i].xyz * am.x;
    let g = gauss3(s, bitcast<u32>(am.w));
    if (i == t) { v_first = v; g_first = g; } else { V[i] = vec4f(v, 0.0); }
    p += vec4f(am.z * v, 0.0);
    q += vec4f(am.z * am.y * g, 0.0);
  }
  let ps = subgroupAdd(p); let qs = subgroupAdd(q);
  if (lane == 0u) { w_p[sg] = ps; w_q[sg] = qs; }
  workgroupBarrier();
  var pTot = w_p[0]; var qTot = w_q[0];
  for (var k = 1u; k < 8u; k++) { pTot += w_p[k]; qTot += w_q[k]; }
  let vcm = pTot.xyz * MU.inv_m; let ncm = qTot.xyz * MU.inv_m;
  ${pbc ? `if (t == 0u) {
    var mu = 1.0;
    var newSc = vec2f(PBC.cur.x, PBC.cur.y);
    let vsc = PBC.cur.w;
    if (PBC.lim.w > 0.5) {
      let vol = max(1e-6, PBC.cur.z);
      let pInt = bitcast<f32>(atomicLoad(&ST[7])) * 6.24150907e-7;
      let p0 = PBC.baro.y;
      let kT = PBC.baro.z;
      let cbaro = PBC.baro.w;
      let bk = pcg(MU.seed ^ pcg(s ^ 2654435761u));
      let bu1 = (f32(pcg(bk ^ 1013904223u) >> 8u) + 0.5) * (1.0 / 16777216.0);
      let bu2 = f32(pcg(bk ^ 1664525u) >> 8u) * (1.0 / 16777216.0);
      let rg = sqrt(-2.0 * log(bu1)) * cos(6.28318531 * bu2);
      let dlnV = clamp(-cbaro * (p0 - pInt - kT / vol) + sqrt(max(0.0, 2.0 * kT * cbaro / vol)) * rg, -0.015, 0.015);
      let oldS = max(1e-8, PBC.cur.x + PBC.cur.y);
      let clampedS = clamp(oldS * exp(dlnV * (1.0 / 3.0)), PBC.lim.x, PBC.lim.y);
      mu = clampedS / oldS;
      newSc = dd_mulf(vec2f(PBC.cur.x, PBC.cur.y), mu);
      ${['a', 'b', 'c'].map((v) => `for (var k = 0u; k < 3u; k++) {
        let e = dd_mul(vec2f(PBC.${v}0Hi[k], PBC.${v}0Lo[k]), newSc); PBC.${v}Hi[k] = e.x; PBC.${v}Lo[k] = e.y;
      }`).join('\n      ')}
      let sTot = newSc.x + newSc.y;
      let invS = 1.0 / sTot;
      PBC.invA = vec4f(PBC.invA0.xyz * invS, 0.0);
      PBC.invB = vec4f(PBC.invB0.xyz * invS, 0.0);
      PBC.invC = vec4f(PBC.invC0.xyz * invS, 0.0);
      PBC.cur = vec4f(newSc.x, newSc.y, PBC.baro.x * sTot * sTot * sTot, vsc);
    }
    w_mu = mu;
    w_box_dr = abs((newSc.x + newSc.y) - vsc) * PBC.lim.z;
  }
  let mu = workgroupUniformLoad(&w_mu);
  let invMu = 1.0 / mu;
  let boxDr = workgroupUniformLoad(&w_box_dr);` : ''}
  var dirty = false;
  for (var i = t; i < n; i += 256u) {
    let am = AM[i];
    var v: vec3f; var g: vec3f;
    if (i == t) { v = v_first - vcm; g = g_first; }
    else { v = V[i].xyz - vcm; g = gauss3(s, bitcast<u32>(am.w)); }
    let nz = am.y * g - ncm;
    var x = POS[i].xyz; var xl = XL[i].xyz;
    for (var c = 0u; c < 3u; c++) {
      var xd = dd_add(vec2f(x[c], xl[c]), vec2f(MU.h * v[c], 0.0));
      var vc = MU.decay * v[c] + MU.ns * nz[c];
      xd = dd_add(xd, vec2f(MU.h * vc, 0.0));
      ${pbc ? 'if (mu != 1.0) { xd = dd_mulf(xd, mu); vc *= invMu; }' : ''}
      x[c] = xd.x; xl[c] = xd.y; v[c] = vc;
    }
    POS[i] = vec4f(x, 0.0); XL[i] = vec4f(xl, 0.0); V[i] = vec4f(v, 0.0);
    let dr = x - POS_REF[i].xyz;
    ${pbc ? `let maxDr = SKIN_HALF - boxDr;
    if (maxDr <= 0.0 || dot(dr, dr) > maxDr * maxDr) { dirty = true; }` : 'if (dot(dr, dr) > SKIN_HALF2) { dirty = true; }'}
  }
  if (subgroupAny(dirty) && lane == 0u) { atomicStore(&w_dirty, 1u); }
  workgroupBarrier();
  if (t == 0u) {
    atomicStore(&ST[2], s); atomicStore(&ST[4], atomicLoad(&w_dirty));
    ${pbc ? 'if (atomicLoad(&w_dirty) != 0u) { PBC.cur.w = PBC.cur.x + PBC.cur.y; }' : ''}
  }`}
}
`;
}

// GPU-resident ASE fixed-step L-BFGS (m = 20, H0 = 1/70, max atom step 0.15 Å, no line search),
// matching browser-simulation.mjs lbfgsStep(). Uses double-float inner products + subgroup shuffles
// so curvature and two-loop dot products stay accurate near convergence (fmax <= 0.01 eV/Å).
// phase 'check': computes max ||F_i||, clears ST[4] = 0, sets ST[1] |= 8u when converged.
// phase 'step':  runs two-loop recursion, updates POS/XL (hi+lo), checks Verlet half-skin, ST[2] += 1.
const OPT_U = /* wgsl */ `
struct OptU { n: u32, m: u32, zero: u32, pad: u32, fmax2: f32, maxStep: f32, invH0: f32, pad2: f32 }
@group(0) @binding(0) var<uniform> OU: OptU;
`;
export function lbfgsWGSL(phase, skin = 0.8) {
  if (phase === 'check') {
    return 'enable subgroups;\n' + OPT_U + /* wgsl */ `
@group(0) @binding(1) var<storage, read> FE: array<vec4f>;
@group(0) @binding(2) var<storage, read_write> ST: array<atomic<u32>, 8>;
var<workgroup> w_s: array<f32, 8>;
var<workgroup> w_u: u32;
@compute @workgroup_size(256)
fn main(@builtin(local_invocation_index) t: u32) {
  if (t == 0u) { w_u = atomicLoad(&ST[1]); }
  if (workgroupUniformLoad(&w_u) != 0u) { return; }
  let n = OU.n;
  let sg = t >> 5u; let lane = t & 31u;
  var f2 = 0.0;
  for (var i = t; i < n; i += 256u) {
    let f = FE[i].xyz;
    f2 = max(f2, dot(f, f));
  }
  let sm = subgroupMax(f2);
  if (lane == 0u) { w_s[sg] = sm; }
  workgroupBarrier();
  if (t == 0u) {
    var m2 = w_s[0];
    for (var k = 1u; k < 8u; k++) { m2 = max(m2, w_s[k]); }
    atomicStore(&ST[3], bitcast<u32>(sqrt(m2)));
    atomicStore(&ST[4], 0u);
    if (m2 <= OU.fmax2) { atomicOr(&ST[1], 8u); }
  }
}
`;
  }
  // the inner product of two atom vectors, in double floats
  const dotOf = (name, a, b) => `var acc = vec2f(0.0);
    for (var i = t; i < n; i += 256u) {
      let a = ${a}; let b = ${b};
      for (var k = 0u; k < 3u; k++) { acc = dd_add(acc, two_prod(a[k], b[k])); }
    }
    let ${name} = wg_dd_sum(acc, sg, lane);`;
  return 'enable subgroups;\n' + DD('OU.zero') + OPT_U + /* wgsl */ `
const M_HIST: u32 = 20u;
const SKIN_HALF2: f32 = ${fl((0.48 * skin) ** 2)};
@group(0) @binding(1) var<storage, read_write> POS: array<vec4f>;
@group(0) @binding(2) var<storage, read_write> XL: array<vec4f>;
@group(0) @binding(3) var<storage, read> FE: array<vec4f>;
@group(0) @binding(4) var<storage, read_write> ST: array<atomic<u32>, 8>;
@group(0) @binding(5) var<storage, read> POS_REF: array<vec4f>;
@group(0) @binding(6) var<storage, read_write> WORK: array<vec4f>;
@group(0) @binding(7) var<storage, read_write> LSTATE: array<f32>;
var<workgroup> w_dd: array<vec2f, 8>;
var<workgroup> w_s: array<f32, 8>;
var<workgroup> w_rho: array<vec2f, 20>;
var<workgroup> w_alpha: array<vec2f, 20>;
var<workgroup> w_u: u32;
var<workgroup> w_hasPrev: u32;
var<workgroup> w_hcnt: u32;
var<workgroup> w_hnext: u32;
var<workgroup> w_push: u32;
var<workgroup> w_dirty: atomic<u32>;
fn sg_dd_sum(v: vec2f) -> vec2f {
  var a = v;
  ${[16, 8, 4, 2, 1].map((k) => `a = dd_add(a, subgroupShuffleXor(a, ${k}u));`).join(' ')}
  return a;
}
fn wg_dd_sum(v: vec2f, sg: u32, lane: u32) -> vec2f {
  let s = sg_dd_sum(v);
  if (lane == 0u) { w_dd[sg] = s; }
  workgroupBarrier();
  var tot = w_dd[0];
  for (var k = 1u; k < 8u; k++) { tot = dd_add(tot, w_dd[k]); }
  workgroupBarrier();
  return tot;
}
@compute @workgroup_size(256)
fn main(@builtin(local_invocation_index) t: u32) {
  if (t == 0u) {
    w_u = atomicLoad(&ST[1]);
    w_hasPrev = bitcast<u32>(LSTATE[0]);
    w_hcnt = bitcast<u32>(LSTATE[1]);
    w_hnext = bitcast<u32>(LSTATE[2]);
    atomicStore(&w_dirty, 0u);
  }
  if (t < M_HIST) { w_rho[t] = vec2f(LSTATE[4u + t], LSTATE[24u + t]); }
  if (workgroupUniformLoad(&w_u) != 0u) { return; }
  let hasPrev = workgroupUniformLoad(&w_hasPrev);
  let n = OU.n;
  let sg = t >> 5u; let lane = t & 31u;
  let offPrev = 0u;
  let offDisp = n;
  let offQ = 2u * n;
  let offS = 3u * n;
  let offY = (3u + M_HIST) * n;
  if (hasPrev != 0u) {
    ${dotOf('curv', 'WORK[offDisp + i].xyz', 'WORK[offPrev + i].xyz - FE[i].xyz')}
    if (t == 0u) {
      let ok = curv.x + curv.y > 1e-12;
      w_push = select(0u, 1u, ok);
      if (ok) {
        let slot = w_hnext;
        let rho = dd_rcp(curv);
        w_rho[slot] = rho;
        LSTATE[4u + slot] = rho.x;
        LSTATE[24u + slot] = rho.y;
      }
    }
    if (workgroupUniformLoad(&w_push) != 0u) {
      let slot = workgroupUniformLoad(&w_hnext);
      let baseS = offS + slot * n;
      let baseY = offY + slot * n;
      for (var i = t; i < n; i += 256u) {
        WORK[baseS + i] = WORK[offDisp + i];
        WORK[baseY + i] = vec4f(WORK[offPrev + i].xyz - FE[i].xyz, 0.0);
      }
      if (t == 0u) {
        w_hnext = (slot + 1u) % M_HIST;
        w_hcnt = min(w_hcnt + 1u, M_HIST);
      }
    }
  }
  let hcnt = workgroupUniformLoad(&w_hcnt);
  let hnext = workgroupUniformLoad(&w_hnext);
  for (var i = t; i < n; i += 256u) { WORK[offQ + i] = vec4f(FE[i].xyz, 0.0); }
  for (var r = 0u; r < hcnt; r++) {
    let idx = hcnt - 1u - r;
    let slot = (hnext + M_HIST - hcnt + idx) % M_HIST;
    let baseS = offS + slot * n;
    ${dotOf('sq', 'WORK[baseS + i].xyz', 'WORK[offQ + i].xyz')}
    let a = dd_mul(sq, w_rho[slot]);
    if (t == 0u) { w_alpha[idx] = a; }
    let af = a.x + a.y;
    let baseY = offY + slot * n;
    for (var i = t; i < n; i += 256u) {
      WORK[offQ + i] = vec4f(WORK[offQ + i].xyz - af * WORK[baseY + i].xyz, 0.0);
    }
  }
  for (var i = t; i < n; i += 256u) { WORK[offQ + i] = vec4f(WORK[offQ + i].xyz * OU.invH0, 0.0); }
  workgroupBarrier();
  for (var idx = 0u; idx < hcnt; idx++) {
    let slot = (hnext + M_HIST - hcnt + idx) % M_HIST;
    let baseY = offY + slot * n;
    ${dotOf('yq', 'WORK[baseY + i].xyz', 'WORK[offQ + i].xyz')}
    let beta = dd_mul(yq, w_rho[slot]);
    let diff = dd_add(w_alpha[idx], vec2f(-beta.x, -beta.y));
    let df = diff.x + diff.y;
    let baseS = offS + slot * n;
    for (var i = t; i < n; i += 256u) {
      WORK[offQ + i] = vec4f(WORK[offQ + i].xyz + df * WORK[baseS + i].xyz, 0.0);
    }
  }
  var maxD2 = 0.0;
  for (var i = t; i < n; i += 256u) {
    let q = WORK[offQ + i].xyz;
    maxD2 = max(maxD2, dot(q, q));
  }
  let sm = subgroupMax(maxD2);
  if (lane == 0u) { w_s[sg] = sm; }
  workgroupBarrier();
  var gMaxD2 = w_s[0];
  for (var k = 1u; k < 8u; k++) { gMaxD2 = max(gMaxD2, w_s[k]); }
  let maxD = sqrt(gMaxD2);
  let scale = select(1.0, min(1.0, OU.maxStep / maxD), maxD > 0.0);
  var dirty = false;
  for (var i = t; i < n; i += 256u) {
    let d = WORK[offQ + i].xyz * scale;
    WORK[offDisp + i] = vec4f(d, 0.0);
    WORK[offPrev + i] = vec4f(FE[i].xyz, 0.0);
    var x = POS[i].xyz; var xl = XL[i].xyz;
    for (var c = 0u; c < 3u; c++) {
      let xd = dd_add(vec2f(x[c], xl[c]), vec2f(d[c], 0.0));
      x[c] = xd.x; xl[c] = xd.y;
    }
    POS[i] = vec4f(x, 0.0); XL[i] = vec4f(xl, 0.0);
    let dr = x - POS_REF[i].xyz;
    if (dot(dr, dr) > SKIN_HALF2) { dirty = true; }
  }
  if (subgroupAny(dirty) && lane == 0u) { atomicStore(&w_dirty, 1u); }
  workgroupBarrier();
  if (t == 0u) {
    LSTATE[0] = bitcast<f32>(1u);
    LSTATE[1] = bitcast<f32>(hcnt);
    LSTATE[2] = bitcast<f32>(hnext);
    atomicStore(&ST[2], atomicLoad(&ST[2]) + 1u);
    if (atomicLoad(&w_dirty) != 0u) { atomicStore(&ST[4], 1u); }
  }
}
`;
}

// Single-compute-pass 128-bit vectorized GPU frame staging for MD (POS|XL|V|FE|ST) and L-BFGS (POS|XL|FE|ST).
// Appends the current frame into OUT[META[0] * frameVec4 ..] and increments META[0], eliminating
// mid-batch compute-pass / blit-encoder switches on every recorded frame.
export function stageFrameWGSL(withVel = true) {
  return /* wgsl */ `
struct FrameU { n: u32, frameVec4: u32, pad0: u32, pad1: u32 }
@group(0) @binding(0) var<uniform> FU: FrameU;
@group(0) @binding(1) var<storage, read> POS: array<vec4u>;
@group(0) @binding(2) var<storage, read> XL: array<vec4u>;
@group(0) @binding(3) var<storage, read> FE: array<vec4u>;
@group(0) @binding(4) var<storage, read> ST: array<vec4u>;
@group(0) @binding(5) var<storage, read_write> OUT: array<vec4u>;
@group(0) @binding(6) var<storage, read_write> META: array<u32>;
${withVel ? '@group(0) @binding(7) var<storage, read> V: array<vec4u>;' : ''}
var<workgroup> w_slot: u32;
@compute @workgroup_size(256)
fn main(@builtin(local_invocation_index) t: u32) {
  if (t == 0u) { w_slot = META[0]; }
  let slot = workgroupUniformLoad(&w_slot);
  let n = FU.n;
  let base = slot * FU.frameVec4;
  for (var i = t; i < n; i += 256u) {
    OUT[base + i] = POS[i];
    OUT[base + n + i] = XL[i];
    ${withVel ? `OUT[base + 2u * n + i] = V[i];
    OUT[base + 3u * n + i] = FE[i];` : 'OUT[base + 2u * n + i] = FE[i];'}
  }
  if (t < 2u) {
    OUT[base + ${withVel ? '4u' : '3u'} * n + t] = ST[t];
  }
  workgroupBarrier();
  if (t == 0u) { META[0] = slot + 1u; }
}
`;
}
