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

// The attention filters' weights in one buffer per layer (attnWeights in webgpu-force.mjs)
export function attnOffsets(d) {
  const o = {};
  let p = 0;
  for (const c of [1, 2]) {
    o[`wa${c}`] = p; p += d.NH * d.SH;
    o[`ba${c}`] = p; p += d.SH;
    o[`wb${c}`] = p; p += d.SH * d.F;
    o[`bb${c}`] = p; p += d.F;
    o[`wbt${c}`] = p; p += d.F * d.SH;   // layer 2 transposed [F SH], for the backward's pull
  }
  o.cdeg = p; p += d.NH;
  o.total = p;
  return o;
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
  const o = { xn: 0, z1: d.F, ev1: 2 * d.F, eu: 2 * d.F + d.M, r1: 2 * d.F + d.M + d.NH };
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
const F = ${d.F}u; const NH = ${d.NH}u; const G = ${d.G}u; const M = ${d.M}u; const SH = ${d.SH}u;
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
// IDX: nbr [N K] | pair [N K] | cnt [N] | first [N] (slot k of row i with j > i is pair first + k).
// PL: (pairs, N), then (i, j) per pair. GP per pair: ce rt 0 0 | u 1/r, u from i to j; Y: the
// harmonics at u [M] (at -u: times the degree's parity). S per pair [4][NH] (1, 2): the scores i <- j
// and j <- i, their cotangents (without ce) i <- j and j <- i. TAB: w1 [F] w2 [F] per pair.
const PAIR_WGSL = (d) => {
  const odd = headDegrees(d).map((l) => (l % 2 ? '-1.0' : '1.0'));
  return /* wgsl */ `
const F4 = ${d.F / 4}u; const SS = ${4 + d.M}u; const LAST = f32(NODES - 2u);
var<private> PAR: array<f32, ${d.NH}> = array<f32, ${d.NH}>(${odd.join(', ')});
`;
};
// v summed over the thread's head
const headSum = (v) => [1, 2, 4].map((b) => `${v} += subgroupShuffleXor(${v}, ${b}u);`).join(' ');
// each(fn): fn(q) for the workgroup's pairs
const perPair = (Q) => (fn, sep = '\n  ') => [...Array(Q).keys()].map(fn).join(sep);
// a head's harmonics (3 to 9) over its threads: thread c the c-th, the first the ninth too
const HEAD_M = /* wgsl */ `let h = t >> 3u; let c8 = t & 7u; let mc = MOFF[h + 1u] - MOFF[h]; let par = PAR[h];
  let has1 = c8 < mc; let m1 = MOFF[h] + min(c8, mc - 1u); let has2 = c8 == 0u && mc == 9u; let m2 = MOFF[h] + min(8u, mc - 1u);`;

// the filters' weights and radial tables: per interval [3][F] coefficients of 1, u, 256 u^2 for each
const FILTER_WGSL = (d, o) => /* wgsl */ `
fn Wf(i: u32) -> f32 { return f32(W[i >> 2u][i & 3u]); }
fn Wv(i: u32) -> vec4f { return vec4f(W[i]); }
// a pair's interval of the tables: where it starts, and the place within
fn radial(rt: f32) -> vec2f { let x = rt * INV_SP; let i = clamp(floor(x), 0.0, LAST); return vec2f(i, x - i); }
fn radialAt(i: f32) -> u32 { return ${tableOffset(o) / 4}u + u32(i) * 6u * F4; }
`;
export const tableOffset = (o) => Math.ceil(o.total / 4) * 4;
// the filters' inputs, the change of each head's features between the pair's atoms: w_c [Q][NH]
const filterInputs = (d, o, Q) => /* wgsl */ `for (var idx = t; idx < ${Q * d.NH}u; idx += ${d.F / 4}u) {
    let e = idx % NH; let ij = PL[1u + min(p0 + idx / NH, np - 1u)];
    var s = 0.0;
    for (var m = MOFF[e]; m < MOFF[e + 1u]; m++) { let dd = f32(EV[ij.y * M + m]) - f32(EV[ij.x * M + m]); s += dd * dd; }
    w_c[idx] = s * Wf(${o.cdeg}u + e);
  }
  workgroupBarrier();`;

export function pairFwdWGSL(d, Q) {
  const o = attnOffsets(d), each = perPair(Q), WG = d.F / 4, blocks = [...Array(Q / 4).keys()];
  return common(d) + PAIR_WGSL(d) + /* wgsl */ `
@group(0) @binding(1) var<storage, read> W: array<V4>;
@group(0) @binding(2) var<storage, read> PL: array<vec2u>;
@group(0) @binding(3) var<storage, read> GP: array<vec4f>;
@group(0) @binding(4) var<storage, read> X: array<V4>;
@group(0) @binding(5) var<storage, read> EV: array<H>;
@group(0) @binding(6) var<storage, read_write> TAB: array<V4>;
@group(0) @binding(7) var<storage, read_write> S: array<V2>;
${FILTER_WGSL(d, o)}
var<workgroup> w_c: array<f32, ${Q * d.NH}>;
var<workgroup> w_h: array<V4, ${(Q / 2) * d.SH}>;   // [filter][unit][pair / 4]
@compute @workgroup_size(${WG})
fn main(@builtin(workgroup_id) wg: vec3u, @builtin(local_invocation_index) t: u32) {
  let p0 = atom_id(wg) * ${Q}u; let np = PL[0].x;
  if (p0 >= np) { return; }
  ${filterInputs(d, o, Q)}
  for (var idx = t; idx < ${(Q / 2) * d.SH}u; idx += ${WG}u) {
    let cs = idx / ${Q / 4}u; let q = (idx % ${Q / 4}u) * 4u * NH; let two = cs >= SH; let s = cs % SH;
    var z = vec4f(Wf(select(${o.ba1}u, ${o.ba2}u, two) + s));
    for (var e = 0u; e < NH; e++) {
      z += vec4f(w_c[q + e], w_c[q + NH + e], w_c[q + 2u * NH + e], w_c[q + 3u * NH + e]) * Wf(select(${o.wa1}u, ${o.wa2}u, two) + e * SH + s);
    }
    w_h[idx] = V4(z / (1.0 + exp(-z)));
  }
  workgroupBarrier();
  let bias1 = W[${o.bb1 / 4}u + t]; let bias2 = W[${o.bb2 / 4}u + t];
  ${each((q) => `var a${q} = bias1; var b${q} = bias2;`, ' ')}
  for (var s = 0u; s < SH; s++) {
    let w1 = W[${o.wb1 / 4}u + s * F4 + t]; let w2 = W[${o.wb2 / 4}u + s * F4 + t];
    ${blocks.map((k) => `let h${k} = w_h[s * ${Q / 4}u + ${k}u]; let g${k} = w_h[(SH + s) * ${Q / 4}u + ${k}u];`).join(' ')}
    ${each((q) => `a${q} = fma(V4(h${q >> 2}.${'xyzw'[q & 3]}), w1, a${q}); b${q} = fma(V4(g${q >> 2}.${'xyzw'[q & 3]}), w2, b${q});`, '\n    ')}
  }
  ${each((q) => /* wgsl */ `{
    let p = min(p0 + ${q}u, np - 1u); let ij = PL[1u + p]; let r = radial(GP[2u * p].y); let u = r.y; let tb = radialAt(r.x) + t;
    let w1 = vec4f(a${q}) + Wv(tb) + u * (Wv(tb + F4) + (u / 256.0) * Wv(tb + 2u * F4));
    let w2 = vec4f(b${q}) + Wv(tb + 3u * F4) + u * (Wv(tb + 4u * F4) + (u / 256.0) * Wv(tb + 5u * F4));
    let xi = ij.x * 5u * F4 + t; let xj = ij.y * 5u * F4 + t;
    var s = vec4f(dot(vec4f(X[xi]) * w1, vec4f(X[xj + F4])), dot(vec4f(X[xi + 3u * F4]) * w2, vec4f(X[xj + 4u * F4])),
      dot(vec4f(X[xj]) * w1, vec4f(X[xi + F4])), dot(vec4f(X[xj + 3u * F4]) * w2, vec4f(X[xi + 4u * F4])));
    ${headSum('s')}
    if (p0 + ${q}u < np) {
      TAB[2u * p * F4 + t] = V4(w1); TAB[(2u * p + 1u) * F4 + t] = V4(w2);
      if ((t & 7u) == 0u) { let b = 4u * p * NH + (t >> 3u); S[b] = V2(s.xy); S[b + NH] = V2(s.zw); }
    }
  }`)}
}
`;
}

// O = mx [N F] | mev [N M]
export function rowFwdWGSL(d) {
  return common(d) + PAIR_WGSL(d) + /* wgsl */ `
@group(0) @binding(1) var<storage, read> IDX: array<i32>;
@group(0) @binding(2) var<storage, read> GP: array<vec4f>;
@group(0) @binding(3) var<storage, read> Y: array<H>;
@group(0) @binding(4) var<storage, read> X: array<V4>;
@group(0) @binding(5) var<storage, read> S: array<V2>;
@group(0) @binding(6) var<storage, read_write> O: array<f32>;
@compute @workgroup_size(${d.F / 4})
fn main(@builtin(workgroup_id) wg: vec3u, @builtin(local_invocation_index) t: u32) {
  let i = atom_id(wg); let N = UD.n; let K = UD.k;
  if (i >= N) { return; }
  let h = t >> 3u; let m = min(t, M - 1u); let e = MDA[m];
  var mx = vec4f(0.0); var mev = 0.0;
  let end = i * K + u32(IDX[2u * N * K + i]);
  for (var a = i * K; a < end; a++) {
    let j = u32(IDX[a]); let p = u32(IDX[N * K + a]); let ce = GP[2u * p].x; let back = j < i;
    let b = 4u * p * NH + select(0u, NH, back);
    mx += (ce * f32(S[b + h].x)) * vec4f(X[(j * 5u + 2u) * F4 + t]);
    mev += ce * select(1.0, PAR[e], back) * f32(S[b + e].y) * f32(Y[p * M + m]);
  }
  ${putRow('O', 'mx')}
  if (t < M) { O[N * F + i * M + t] = mev; }
}
`;
}
const putRow = (to, v) => [0, 1, 2, 3].map((c) => `${to}[i * F + 4u * t + ${c}u] = ${v}.${'xyzw'[c]};`).join(' ');

// What layer 0's and the other layers' backwards over pairs share. scoreCotangents: ga, those of the
// scores (s1 s2 i <- j, s1 s2 j <- i) without ce, from G1 = gmx [N F] | gmev [N M] and the values
// v1(atom); keepAngular: the harmonics' cotangents, given the scores s; keepRadial: gce grt [Q] from
// each subgroup's r. SG per pair: gce grt (float32, 4 H) | [M]; first: written, else added to.
const PAIR_BWD = /* wgsl */ `
fn gmev(i: u32) -> f32 { return f32(G1[i >> 2u][i & 3u]); }
`;
const scoreCotangents = (v1) => /* wgsl */ `
    let ei = NF + ij.x * M; let ej = NF + ij.y * M;
    let gi1 = gmev(ei + m1); let gj1 = par * gmev(ej + m1); let y1 = select(0.0, f32(Y[p * M + m1]), has1);
    let gi2 = gmev(ei + m2); let gj2 = par * gmev(ej + m2); let y2 = select(0.0, f32(Y[p * M + m2]), has2);
    var ga = vec4f(dot(vec4f(G1[ij.x * F4 + t]), ${v1('ij.y')}), gi1 * y1 + gi2 * y2,
      dot(vec4f(G1[ij.y * F4 + t]), ${v1('ij.x')}), gj1 * y1 + gj2 * y2);
    ${headSum('ga')}`;
const keepAngular = (first) => [1, 2].map((k) => `if (live && has${k}) { SG[p * SS + 4u + m${k}] ${first ? '=' : '+='} H(ce * (s.y * gi${k} + s.w * gj${k})); }`).join('\n    ');
const keepRadial = (d, Q, first) => {
  const sgs = d.F / 128, bits = d.f16 ? 'bitcast<vec4<f16>>(r)' : 'vec4f(r, 0.0, 0.0)', old = d.f16 ? 'bitcast<vec2f>(vec4<f16>(SG[b], SG[b + 1u], SG[b + 2u], SG[b + 3u]))' : 'vec2f(SG[b], SG[b + 1u])';
  return /* wgsl */ `workgroupBarrier();
  if (t < ${Q}u && p0 + t < np) {
    let b = (p0 + t) * SS;
    let r = ${[...Array(sgs).keys()].map((k) => `w_r[t * ${sgs}u + ${k}u]`).join(' + ')}${first ? '' : ' + ' + old};
    let v = ${bits}; SG[b] = v.x; SG[b + 1u] = v.y; SG[b + 2u] = v.z; SG[b + 3u] = v.w;
  }`;
};

// GC [pairs NH]: the cotangents of the filters' inputs. The filters' last layers are taken by Wb
// transposed [F][SH]: a thread sums four hidden units of one filter over half the features.
export function pairBwdWGSL(d, Q, first) {
  const o = attnOffsets(d), each = perPair(Q), WG = d.F / 4, S4 = d.SH / 4, sgs = WG / 32, blocks = [...Array(Q / 4).keys()];
  return common(d) + PAIR_WGSL(d) + /* wgsl */ `
@group(0) @binding(1) var<storage, read> W: array<V4>;
@group(0) @binding(2) var<storage, read> PL: array<vec2u>;
@group(0) @binding(3) var<storage, read> GP: array<vec4f>;
@group(0) @binding(4) var<storage, read> Y: array<H>;
@group(0) @binding(5) var<storage, read> X: array<V4>;
@group(0) @binding(6) var<storage, read> EV: array<H>;
@group(0) @binding(7) var<storage, read> G1: array<V4>;
@group(0) @binding(8) var<storage, read_write> S: array<V2>;
@group(0) @binding(9) var<storage, read_write> SG: array<H>;
@group(0) @binding(10) var<storage, read_write> GC: array<f32>;
${FILTER_WGSL(d, o)}${PAIR_BWD}
var<workgroup> w_c: array<f32, ${Q * d.NH}>;
var<workgroup> w_z: array<V4, ${2 * S4 * Q}>;       // d silu at the hidden units [filter][unit / 4][pair]
var<workgroup> w_g: array<V4, ${(Q * d.F) / 2}>;    // the filters' cotangents [filter][pair][feature / 4]
var<workgroup> w_r: array<vec2f, ${Q * sgs}>;
var<workgroup> w_gc: array<vec4f, ${(sgs * Q * d.NH) / 4}>;
@compute @workgroup_size(${WG})
fn main(@builtin(workgroup_id) wg: vec3u, @builtin(local_invocation_index) t: u32) {
  let p0 = atom_id(wg) * ${Q}u; let np = PL[0].x; let NF = PL[0].y * F;
  if (p0 >= np) { return; }
  ${filterInputs(d, o, Q)}
  for (var idx = t; idx < ${2 * S4 * Q}u; idx += ${WG}u) {
    let q = (idx % ${Q}u) * NH; let cs = idx / ${Q}u; let two = cs >= ${S4}u; let s = cs % ${S4}u;
    var z = Wv(select(${o.ba1 / 4}u, ${o.ba2 / 4}u, two) + s);
    for (var e = 0u; e < NH; e++) { z += w_c[q + e] * Wv(select(${o.wa1 / 4}u, ${o.wa2 / 4}u, two) + e * ${S4}u + s); }
    let sg = 1.0 / (1.0 + exp(-z));
    w_z[idx] = V4(sg * (1.0 + z * (1.0 - sg)));
  }
  ${HEAD_M}
  for (var q = 0u; q < ${Q}u; q++) {
    let live = p0 + q < np; let p = min(p0 + q, np - 1u); let ij = PL[1u + p]; let g0 = GP[2u * p]; let ce = select(0.0, g0.x, live);
    let xi = ij.x * 5u * F4 + t; let xj = ij.y * 5u * F4 + t;${scoreCotangents((j) => `vec4f(X[(${j} * 5u + 2u) * F4 + t])`)}
    let b = 4u * p * NH + h; let s = vec4f(vec2f(S[b]), vec2f(S[b + NH])); let g = ce * ga;
    let gw1 = g.x * vec4f(X[xi]) * vec4f(X[xj + F4]) + g.z * vec4f(X[xj]) * vec4f(X[xi + F4]);
    let gw2 = g.y * vec4f(X[xi + 3u * F4]) * vec4f(X[xj + 4u * F4]) + g.w * vec4f(X[xj + 3u * F4]) * vec4f(X[xi + 4u * F4]);
    w_g[q * F4 + t] = V4(gw1); w_g[(${Q}u + q) * F4 + t] = V4(gw2);
    let r = radial(g0.y); let u = r.y / 128.0; let tb = radialAt(r.x) + t;
    let grt = dot(gw1, Wv(tb + F4) + u * Wv(tb + 2u * F4)) + dot(gw2, Wv(tb + 4u * F4) + u * Wv(tb + 5u * F4));
    let sum = subgroupAdd(vec2f(select(0.0, dot(ga, s), c8 == 0u), grt * INV_SP));
    if ((t & 31u) == 0u) { w_r[q * ${sgs}u + (t >> 5u)] = sum; }
    if (live && c8 == 0u) { S[b + 2u * NH] = V2(ga.xy); S[b + 3u * NH] = V2(ga.zw); }
    ${keepAngular(first)}
  }
  ${keepRadial(d, Q, first)}
  let two = (t >> 1u) >= ${S4}u; let s4 = (t >> 1u) % ${S4}u;
  let wb = select(${o.wbt1 / 4}u, ${o.wbt2 / 4}u, two) + s4; let gb = select(0u, ${Q}u * F4, two);
  ${each((q) => `var a${q} = V4();`, ' ')}
  for (var g = t & 1u; g < F4; g += 2u) {
    let w = wb + g * SH; let w0 = W[w]; let w1 = W[w + ${S4}u]; let w2 = W[w + ${2 * S4}u]; let w3 = W[w + ${3 * S4}u];
    ${each((q) => `let g${q} = w_g[gb + ${q}u * F4 + g]; ${[0, 1, 2, 3].map((c) => `a${q} = fma(V4(g${q}.${'xyzw'[c]}), w${c}, a${q});`).join(' ')}`, '\n    ')}
  }
  ${each((q) => `let z${q} = vec4f(a${q} * w_z[${Q}u * (t >> 1u) + ${q}u]);`, ' ')}
  for (var e = 0u; e < NH; e++) {
    let wa = Wv(select(${o.wa1 / 4}u, ${o.wa2 / 4}u, two) + e * ${S4}u + s4);
    ${blocks.map((k) => `let v${k} = subgroupAdd(vec4f(${[0, 1, 2, 3].map((c) => `dot(z${4 * k + c}, wa)`).join(', ')}));`).join(' ')}
    if ((t & 31u) == 0u) { ${blocks.map((k) => `w_gc[((t >> 5u) * NH + e) * ${Q / 4}u + ${k}u] = v${k};`).join(' ')} }
  }
  workgroupBarrier();
  for (var idx = t; idx < ${Q * d.NH}u; idx += ${WG}u) {
    let q = idx / NH; let e = idx % NH;
    if (p0 + q < np) { GC[(p0 + q) * NH + e] = ${[...Array(sgs).keys()].map((k) => `w_gc[(${k}u * NH + e) * ${Q / 4}u + (q >> 2u)][q & 3u]`).join(' + ')}; }
  }
}
`;
}

// GX = gq1 gk1 gv1 gq2 gk2 [N 5F]; GEV [N M]
export function rowBwdWGSL(d) {
  return common(d) + PAIR_WGSL(d) + /* wgsl */ `
@group(0) @binding(1) var<storage, read> IDX: array<i32>;
@group(0) @binding(2) var<storage, read> GP: array<vec4f>;
@group(0) @binding(3) var<storage, read> TAB: array<V4>;
@group(0) @binding(4) var<storage, read> X: array<V4>;
@group(0) @binding(5) var<storage, read> EV: array<H>;
@group(0) @binding(6) var<storage, read> G1: array<V4>;
@group(0) @binding(7) var<storage, read> S: array<V2>;
@group(0) @binding(8) var<storage, read> GC: array<f32>;
@group(0) @binding(9) var<storage, read_write> GX: array<V4>;
@group(0) @binding(10) var<storage, read_write> GEV: array<f32>;
var<private> CD: array<f32, ${d.NH}> = array<f32, ${d.NH}>(${d.cdeg.map((v) => fl(-2 * v)).join(', ')});
@compute @workgroup_size(${d.F / 4})
fn main(@builtin(workgroup_id) wg: vec3u, @builtin(local_invocation_index) t: u32) {
  let i = atom_id(wg); let N = UD.n; let K = UD.k;
  if (i >= N) { return; }
  let h = t >> 3u; let m = min(t, M - 1u); let e = MDA[m]; let evi = f32(EV[i * M + m]);
  var gq1 = vec4f(0.0); var gk1 = vec4f(0.0); var gv1 = vec4f(0.0); var gq2 = vec4f(0.0); var gk2 = vec4f(0.0); var gev = 0.0;
  let end = i * K + u32(IDX[2u * N * K + i]);
  for (var a = i * K; a < end; a++) {
    let j = u32(IDX[a]); let p = u32(IDX[N * K + a]); let ce = GP[2u * p].x; let back = j < i;
    // the scores' cotangents towards i and towards j
    let to = select(0u, NH, back); let fro = NH - to; let b = 4u * p * NH + h; let x = j * 5u * F4 + t;
    let gi = ce * vec2f(S[b + 2u * NH + to]); let gj = ce * vec2f(S[b + 2u * NH + fro]);
    let w1 = vec4f(TAB[2u * p * F4 + t]); let w2 = vec4f(TAB[(2u * p + 1u) * F4 + t]);
    gq1 += gi.x * w1 * vec4f(X[x + F4]); gk1 += gj.x * w1 * vec4f(X[x]);
    gq2 += gi.y * w2 * vec4f(X[x + 4u * F4]); gk2 += gj.y * w2 * vec4f(X[x + 3u * F4]);
    gv1 += (ce * f32(S[b + fro].x)) * vec4f(G1[j * F4 + t]);
    gev += (f32(EV[j * M + m]) - evi) * GC[p * NH + e];
  }
  let g = i * 5u * F4 + t;
  GX[g] = V4(gq1); GX[g + F4] = V4(gk1); GX[g + 2u * F4] = V4(gv1); GX[g + 3u * F4] = V4(gq2); GX[g + 4u * F4] = V4(gk2);
  if (t < M) { GEV[i * M + t] = CD[e] * gev; }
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
  let nt = u32(UD.l0);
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

// O = mx [N F] | mev [N M]. EL per atom: its row of element pairs, its element
export function rowFwd0WGSL(d) {
  return common(d) + PAIR_WGSL(d) + /* wgsl */ `
@group(0) @binding(1) var<storage, read> IDX: array<i32>;
@group(0) @binding(2) var<storage, read> GP: array<vec4f>;
@group(0) @binding(3) var<storage, read> Y: array<H>;
@group(0) @binding(4) var<storage, read> PT: array<vec4f>;
@group(0) @binding(5) var<storage, read> XE: array<vec4f>;
@group(0) @binding(6) var<storage, read> EL: array<vec2u>;
@group(0) @binding(7) var<storage, read_write> O: array<f32>;
${PAIR_COMMON}
@compute @workgroup_size(${d.F / 4})
fn main(@builtin(workgroup_id) wg: vec3u, @builtin(local_invocation_index) t: u32) {
  let i = atom_id(wg); let N = UD.n; let K = UD.k;
  if (i >= N) { return; }
  ${HEAD_M}
  let row = EL[i].x;
  var mx = vec4f(0.0); var mev1 = 0.0; var mev2 = 0.0;
  let end = i * K + u32(IDX[2u * N * K + i]);
  for (var a = i * K; a < end; a++) {
    let j = u32(IDX[a]); let p = u32(IDX[N * K + a]); let g = GP[2u * p]; let zj = EL[j].y;
    let s = pairT(row + zj, g.y, h); let s2 = g.x * s.y * select(1.0, par, j < i);
    mx += (g.x * s.x) * XE[(zj * 5u + 2u) * F4 + t];
    mev1 += s2 * f32(Y[p * M + m1]); mev2 += s2 * f32(Y[p * M + m2]);
  }
  ${putRow('O', 'mx')}
  if (has1) { O[N * F + i * M + m1] = mev1; }
  if (has2) { O[N * F + i * M + m2] = mev2; }
}
`;
}

// only the geometry's cotangents, added to SG: nothing reads layer 0's inputs'
export function pairBwd0WGSL(d) {
  const Q = 4, sgs = d.F / 128;
  return common(d) + PAIR_WGSL(d) + /* wgsl */ `
@group(0) @binding(1) var<storage, read> PL: array<vec2u>;
@group(0) @binding(2) var<storage, read> GP: array<vec4f>;
@group(0) @binding(3) var<storage, read> Y: array<H>;
@group(0) @binding(4) var<storage, read> PT: array<vec4f>;
@group(0) @binding(5) var<storage, read> XE: array<vec4f>;
@group(0) @binding(6) var<storage, read> EL: array<vec2u>;
@group(0) @binding(7) var<storage, read> G1: array<V4>;
@group(0) @binding(8) var<storage, read_write> SG: array<H>;
${PAIR_COMMON}${PAIR_BWD}
var<workgroup> w_r: array<vec2f, ${Q * sgs}>;
@compute @workgroup_size(${d.F / 4})
fn main(@builtin(workgroup_id) wg: vec3u, @builtin(local_invocation_index) t: u32) {
  let p0 = atom_id(wg) * ${Q}u; let np = PL[0].x; let NF = PL[0].y * F;
  if (p0 >= np) { return; }
  ${HEAD_M}
  for (var q = 0u; q < ${Q}u; q++) {
    let live = p0 + q < np; let p = min(p0 + q, np - 1u); let ij = PL[1u + p]; let g0 = GP[2u * p]; let ce = g0.x;
    let zi = EL[ij.x]; let zj = EL[ij.y];${scoreCotangents((j) => `XE[(z${j === 'ij.y' ? 'j' : 'i'}.y * 5u + 2u) * F4 + t]`)}
    let si = pairT(zi.x + zj.y, g0.y, h); let sj = pairT(zj.x + zi.y, g0.y, h); let s = vec4f(si.xy, sj.xy);
    let sum = subgroupAdd(select(vec2f(0.0), vec2f(dot(ga, s), ce * dot(ga, vec4f(si.zw, sj.zw))), c8 == 0u));
    if ((t & 31u) == 0u) { w_r[q * ${sgs}u + (t >> 5u)] = sum; }
    ${keepAngular(false)}
  }
  ${keepRadial(d, Q, false)}
}
`;
}

// Per pair (one thread each): dE/d(R_j - R_i) from SG, the harmonics' cotangents contracted with
// their gradients, and the repulsion's energy: FP [pairs] = g, e. GD: dce/dr drt/dr d(repulsion)/dr e.
export function pairForceWGSL(d) {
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
  return common(d) + /* wgsl */ `
@group(0) @binding(1) var<storage, read> PL: array<vec2u>;
@group(0) @binding(2) var<storage, read> GP: array<vec4f>;
@group(0) @binding(3) var<storage, read> GD: array<vec4f>;
@group(0) @binding(4) var<storage, read> SG: array<V4>;
@group(0) @binding(5) var<storage, read_write> FP: array<vec4f>;
@compute @workgroup_size(64)
fn main(@builtin(workgroup_id) wg: vec3u, @builtin(local_invocation_index) t: u32) {
  let p = atom_id(wg) * 64u + t;
  if (p >= PL[0].x) { return; }
  let b = p * ${1 + d.M / 4}u; let r = ${d.f16 ? 'bitcast<vec2f>(SG[b])' : 'SG[b].xy'};
  ${[...Array(d.M / 4).keys()].map((k) => `let c${k} = vec4f(SG[b + ${k + 1}u]);`).join(' ')}
  let ur = GP[2u * p + 1u]; let u = ur.xyz; let x = u.x; let y = u.y; let z = u.z; let gd = GD[p];
  var gux = 0.0; var guy = 0.0; var guz = 0.0;
  let xx = x * x; let yy = y * y; let zz = z * z;
  let xy = x * y; let xz = x * z; let yz = y * z; let xmy = xx - yy;
  ${b1}
  ${b2}
  ${b3}
  ${b4}
  let gu = vec3f(gux, guy, guz);
  FP[p] = vec4f((r.x * gd.x + r.y * gd.y + gd.z) * u + (gu - dot(gu, u) * u) * ur.w, gd.w);
}
`;
}

// Tiles of T atoms per workgroup (T = 1, or 4: each thread holds feature t of four atoms as a
// vector, reading weights once for four atoms). perAtom(fn): the WGSL value of fn(index of atom a)
// for a = 0..T-1 as one V, missing tail atoms reading N - 1.
function tile(T) {
  const V = T === 1 ? 'f32' : `vec${T}f`;
  const perAtom = (fn) => (T === 1 ? fn('i0') : `${V}(${[...Array(T).keys()].map((a) => fn(`min(i0 + ${a}u, N - 1u)`)).join(', ')})`);
  const head = /* wgsl */ `
const T = ${T}u;
alias V = ${V};
fn at(v: V, a: u32) -> f32 { return ${T === 1 ? 'v' : 'v[a]'}; }
`;
  return { V, perAtom, head };
}

// Layer li's input x_in = lr x + l0 x0[elem] and its projections q1 k1 v1 q2 k2 (per head G x G;
// q and k RMS-normalized per head). PW: the five [NH, G(out), G(in)] matrices, transposed to
// [NH, G(in), G(out)] for reading along out; INV keeps each normalized one's 1/rms.
export function projFwdWGSL(d, T = 1) {
  const { V, perAtom, head } = tile(T);
  return common(d) + head + /* wgsl */ `
@group(0) @binding(1) var<storage, read> XP: array<f32>;
@group(0) @binding(2) var<storage, read> X0E: array<f32>;
@group(0) @binding(3) var<storage, read> PWT: array<f32>;
@group(0) @binding(4) var<storage, read_write> X: array<H>;
@group(0) @binding(5) var<storage, read_write> INV: array<f32>;
@group(0) @binding(6) var<storage, read> EL: array<u32>;
var<workgroup> w_x: array<V, F>;
@compute @workgroup_size(${d.F})
fn main(@builtin(workgroup_id) wg: vec3u, @builtin(local_invocation_index) t: u32) {
  let i0 = atom_id(wg) * T;
  let N = UD.n;
  if (i0 >= N) { return; }
  let h = t / G; let o = t % G;
  let xin = ${perAtom((i) => `UD.lr * XP[${i} * F + t] + UD.l0 * X0E[EL[2u * (${i}) + 1u] * F + t]`)};
  w_x[t] = xin;
  workgroupBarrier();
  for (var c = 0u; c < 5u; c++) {
    var s = V(0.0);
    let wo = (c * NH + h) * G * G + o;
    for (var j = 0u; j < G; j++) { s += w_x[h * G + j] * PWT[wo + j * G]; }
    if (c != 2u) {
      let r = inverseSqrt(subgroupAdd(s * s) / f32(G) + 1e-6);
      s = s * r;
      let slot = select(c, c - 1u, c > 2u);
      if (o == 0u) { for (var a = 0u; a < T; a++) { if (i0 + a < N) { INV[((i0 + a) * 4u + slot) * NH + h] = at(r, a); } } }
    }
    for (var a = 0u; a < T; a++) { if (i0 + a < N) { X[((i0 + a) * 5u + c) * F + t] = H(at(s, a)); } }
  }
}
`;
}

// The projections' backward: from the attention's gq1 ... gk2 (GXA) to the layer input's
// cotangent, plus the post block's input cotangent gx1 (x1 = x_in + messages), times lr: the
// previous layer's output cotangent; and its ev's: the post block's gev1 plus the attention's.
export function projBwdWGSL(d, T = 1) {
  const { V, perAtom, head } = tile(T);
  return common(d) + head + /* wgsl */ `
@group(0) @binding(1) var<storage, read> GXA: array<H>;
@group(0) @binding(2) var<storage, read> X: array<H>;
@group(0) @binding(3) var<storage, read> INV: array<f32>;
@group(0) @binding(4) var<storage, read> PW: array<f32>;
@group(0) @binding(5) var<storage, read> G1: array<H>;
@group(0) @binding(6) var<storage, read> GEVA: array<f32>;
@group(0) @binding(7) var<storage, read_write> GXP: array<f32>;
@group(0) @binding(8) var<storage, read_write> GEVP: array<f32>;
var<workgroup> w_gp: array<V, F>;
@compute @workgroup_size(${d.F})
fn main(@builtin(workgroup_id) wg: vec3u, @builtin(local_invocation_index) t: u32) {
  let i0 = atom_id(wg) * T;
  let N = UD.n;
  if (i0 >= N) { return; }
  let h = t / G; let jj = t % G;
  var gx = ${perAtom((i) => `f32(G1[(${i}) * F + t])`)};
  for (var c = 0u; c < 5u; c++) {
    var gp = ${perAtom((i) => `f32(GXA[(${i} * 5u + c) * F + t])`)};
    if (c != 2u) {
      let y = ${perAtom((i) => `f32(X[(${i} * 5u + c) * F + t])`)};
      let slot = select(c, c - 1u, c > 2u);
      let r = ${perAtom((i) => `INV[(${i} * 4u + slot) * NH + h]`)};
      gp = r * (gp - y * subgroupAdd(gp * y) / f32(G));
    }
    w_gp[t] = gp;
    workgroupBarrier();
    let wo = (c * NH + h) * G * G + jj;
    for (var o = 0u; o < G; o++) { gx += w_gp[h * G + o] * PW[wo + o * G]; }
    workgroupBarrier();
  }
  for (var a = 0u; a < T; a++) {
    let i = i0 + a;
    if (i < N) {
      GXP[i * F + t] = UD.lr * at(gx, a);
      if (t < M) { GEVP[i * M + t] = f32(G1[N * F + i * M + t]) + GEVA[i * M + t]; }
    }
  }
}
`;
}

// The post block: x1 = x_in + mx, ev1 = ev + mev; x = rms(x1); x += mlp(silu(x)); x', u =
// mlp([x, l0(ev1)]) with l0 the degrees' norms; ev' = ev1 (1 + u). SAVE keeps for the backward xn,
// z1, ev1, u and r1 per atom (saveOffsets).
//
// In tiles, for one read of the weights to serve several atoms: a thread holds W features of P quads
// of atoms, one vector per atom (y_p_a: quad p, atom a), and F / W threads make a row that covers
// all features; two rows per workgroup, so 8 P atoms. [W, P] = [2, 1] fills the GPU at small N,
// [4, 2] reads the weights half as often.
// In the smallest systems a dispatch lasts as long as one workgroup, so S threads share a feature
// group's sum over the inputs: thread kp takes every S-th input, and a subgroup holds S whole sums.
const TILES = { 4: [4, 1, 1], 8: [2, 1, 2], 16: [4, 2, 2] };   // atoms per workgroup: W, P, rows
function quadTile(W, P, f16, S = 1) {
  const V = `vec${W}f`, H = f16 ? `vec${W}<f16>` : V, H4 = f16 ? 'vec4<f16>' : 'vec4f', C = [...'xyzw'].slice(0, W);
  const quads = [...Array(P).keys()], line = (fn, sep = ' ') => (p) => [0, 1, 2, 3].map((a) => fn(`${p}_${a}`, p, a)).join(sep);
  return {
    V, H, H4, quads,
    // fn(p_a, p, a) for the thread's atoms; the index of atom a of quad p
    each: (fn) => quads.map(line(fn)).join('\n  '),
    atom: (p, a) => `i0 + (row * ${P}u + ${p}u) * 4u + ${a}u`,
    // a row of R feature groups: the thread's group and its share kp of the sums
    place: (R) => (S === 1 ? `let fg = t % ${R}u; let row = t / ${R}u;` : `let fg = (t >> 5u) * ${32 / S}u + (t & ${32 / S - 1}u); let kp = (t & 31u) / ${32 / S}u; let row = 0u;`),
    first: S === 1 ? '' : 'kp == 0u && ',
    // y += the rows [count] of w_q times the weights at offset
    times: (y, weights, offset, count, stride) => {
      const sum = S === 1 ? y : 's', each = (fn) => quads.map(line(fn)).join('\n    ');
      const loop = /* wgsl */ `for (var k = ${S === 1 ? '0u' : 'kp'}; k < ${count}; k += ${S}u) {
    let w = ${V}(${weights}[${offset}u + k * ${stride}u + fg]);
    ${quads.map((p) => `let a${p} = vec4f(w_q[q${p} + k]); ` + line((i, _, a) => `${sum}_${i} = fma(${V}(a${p}.${'xyzw'[a]}), w, ${sum}_${i});`)(p)).join('\n    ')}
  }`;
      if (S === 1) return loop;
      const swaps = [16, 8, 4, 2, 1].filter((b) => b >= 32 / S);
      return `{ ${each((i) => `var s_${i} = ${V}(0.0);`)}
  ${loop}
  ${swaps.map((b) => each((i) => `s_${i} += subgroupShuffleXor(s_${i}, ${b}u);`)).join('\n  ')}
  ${each((i) => `${y}_${i} += s_${i};`)} }`;
    },
    // y into w_q, a feature's four atoms together
    put: (y) => (S === 1 ? '' : 'if (kp == 0u) { ') + quads.map((p) => C.map((c, k) => `w_q[q${p} + fg * ${W}u + ${k}u] = ${H4}(vec4f(${line((i) => `${y}_${i}.${c}`, ', ')(p)}));`).join(' ')).join('\n  ') + (S === 1 ? '' : ' }'),
    sum4: (p, fn) => `vec4f(${line(fn, ', ')(p)})`,
  };
}
function postTile(d, tile) {
  const [W, P, rows] = TILES[tile], o = postOffsets(d), sv = saveOffsets(d), R = d.F / W, T = 4 * P * rows, half = Boolean(d.f16);
  const share = rows === 1 ? 256 / R : 1, S = (R * share) / 32, WG = rows * R * share;   // S: subgroups in a row
  const q = quadTile(W, P, half, share), all = [...Array(rows * P).keys()], heads = Math.min(WG / 32, d.NH);
  const halves = [...Array(W / 2).keys()], xy = (h) => (h ? 'zw' : 'xy');
  return { ...q, o, sv, R, FE: d.F + d.NH, all,
    // over a row's threads, of one vec4f per quad
    rowSum: (sum, of) => q.quads.map((p) => `let s${p} = subgroupAdd(${of(p)});`).join(' ') + (S === 1 ? '' : `
  if ((t & 31u) == 0u) { ${q.quads.map((p) => `w_rms[(row * ${P}u + ${p}u) * ${S}u + (${share === 1 ? 'fg' : 't'} >> 5u)] = s${p};`).join(' ')} }
  workgroupBarrier();`) + `
  ${q.quads.map((p) => `let ${sum}${p} = (${S === 1 ? `s${p}` : [...Array(S).keys()].map((s) => `w_rms[(row * ${P}u + ${p}u) * ${S}u + ${s}u]`).join(' + ')}) / ${share}.0 / f32(F);`).join(' ')}`,
    // l0's part of [x, l0] times one column per head, a subgroup each: u_k for quad k
    perHead: (count, l0, then) => `for (var step = 0u; step < ${d.NH / heads}u; step++) {
    let eh = step * ${heads}u + (t >> 5u); let lane = t & 31u;
    ${all.map((k) => `var u${k} = vec4f(0.0);`).join(' ')}
    for (var k = lane; k < ${count}; k += 32u) {
      let w = vec4f(WTf(${o.wet}u + eh * FE + k));
      ${all.map((k) => `u${k} = fma(vec4f(w_q[${k}u * ${count} + k]), w, u${k});`).join(' ')}
    }
    ${l0}
    ${then}
  }`,
    head: common(d) + /* wgsl */ `
const FE = ${d.F + d.NH}u; const SV = ${sv.total}u; const T = ${T}u; const WG = ${WG}u; const R = ${R}u;
@group(0) @binding(4) var<storage, read> WT: array<${q.H}>;
fn WTf(k: u32) -> f32 { return f32(WT[k / ${W}u][k % ${W}u]); }
fn sig(z: ${q.V}) -> ${q.V} { return 1.0 / (1.0 + exp(-z)); }
fn load(at: u32, fg: u32) -> ${q.V} {
  return ${half ? `${q.V}(${halves.map((h) => `unpack2x16float(bitcast<u32>(SAVE[at + fg * ${W / 2}u + ${h}u]))`).join(', ')})`
    : `${q.V}(${[...Array(W).keys()].map((c) => `SAVE[at + fg * ${W}u + ${c}u]`).join(', ')})`};
}
var<workgroup> w_q: array<${q.H4}, ${rows * P * (d.F + d.NH)}>;
var<workgroup> w_ev: array<f32, ${T * d.M}>;
var<workgroup> w_l0: array<vec4f, ${rows * P * d.NH}>;
${S === 1 ? '' : `var<workgroup> w_rms: array<vec4f, ${rows * P * S}>;`}
`,
    save: half ? halves.map((h) => `SAVE[at + fg * ${W / 2}u + ${h}u] = bitcast<f32>(pack2x16float(v.${xy(h)}));`).join(' ')
      : [...Array(W).keys()].map((c) => `SAVE[at + fg * ${W}u + ${c}u] = v[${c}];`).join(' '),
    main: /* wgsl */ `@compute @workgroup_size(${WG})
fn main(@builtin(workgroup_id) wg: vec3u, @builtin(local_invocation_index) t: u32) {
  let i0 = atom_id(wg) * T; let N = UD.n;
  if (i0 >= N) { return; }
  ${q.place(R)}
  ${q.each((i, p, a) => `let i${i} = min(${q.atom(p, a)}, N - 1u);`)}
  ${q.quads.map((p) => `let q${p} = (row * ${P}u + ${p}u) * ROW;`).join(' ')}`,
  };
}

export function postFwdWGSL(d, tile) {
  const { V, o, sv, R, FE, all, quads, head, main, save, each, atom, times, put, sum4, rowSum, perHead, first } = postTile(d, tile);
  const H1 = d.f16 ? 'f16' : 'f32', W = d.F / R;
  return head + /* wgsl */ `
const ROW = F;
@group(0) @binding(1) var<storage, read> XP: array<${V}>;
@group(0) @binding(2) var<storage, read> O: array<${V}>;
@group(0) @binding(3) var<storage, read> EVP: array<${H1}>;
@group(0) @binding(5) var<storage, read_write> XO: array<${V}>;
@group(0) @binding(6) var<storage, read_write> EVO: array<${H1}>;
@group(0) @binding(7) var<storage, read_write> SAVE: array<f32>;
@group(0) @binding(8) var<storage, read> X0E: array<${V}>;
@group(0) @binding(9) var<storage, read> EL: array<u32>;
fn keep(at: u32, fg: u32, v: ${V}) { ${save} }
fn xin(ia: u32, fg: u32) -> ${V} {
  let el = EL[2u * ia + 1u];
  if (UD.lr == 0.0) { return X0E[(u32(UD.l0) + el) * R + fg]; }
  return UD.lr * XP[ia * R + fg] + UD.l0 * X0E[el * R + fg];
}
var<workgroup> w_eu: array<f32, T * NH>;
${main}
  ${each((i) => `let x1_${i} = xin(i${i}, fg) + O[i${i} * R + fg];`)}
  ${rowSum('ms', (p) => sum4(p, (i) => `dot(x1_${i}, x1_${i})`))}
  ${quads.map((p) => `let r${p} = inverseSqrt(ms${p} + 1e-6);`).join(' ')}
  ${each((i, p, a) => `let xn_${i} = x1_${i} * r${p}[${a}]; let sx_${i} = xn_${i} * sig(xn_${i});`)}
  ${put('sx')}
  for (var k = t; k < T * M; k += WG) {
    let a = k / M; let m = k % M; let ia = min(i0 + a, N - 1u);
    let oi = N * F + ia * M + m;
    let ev1 = f32(EVP[ia * M + m]) + O[oi / ${W}u][oi % ${W}u];
    w_ev[k] = ev1;
    if (i0 + a < N) { SAVE[ia * SV + ${sv.ev1}u + m] = ev1; }
  }
  workgroupBarrier();

  let b1 = ${V}(WT[${o.b1 / W}u + fg]);
  ${each((i) => `var z1_${i} = b1;`)}
  ${times('z1', 'WT', o.w1 / W, 'F', R)}
  if (t < ${all.length}u * NH) {
    let k = t / NH; let e = t % NH; var sl = vec4f(0.0);
    for (var m = MOFF[e]; m < MOFF[e + 1u]; m++) {
      let ev4 = vec4f(w_ev[(k * 4u) * M + m], w_ev[(k * 4u + 1u) * M + m], w_ev[(k * 4u + 2u) * M + m], w_ev[(k * 4u + 3u) * M + m]);
      sl = fma(ev4, ev4, sl);
    }
    w_l0[t] = sl * WTf(${o.cdeg}u + e);
  }
  workgroupBarrier();
  ${each((i, p, a) => `if (${first}${atom(p, a)} < N) {
    keep(i${i} * SV + ${sv.xn}u, fg, xn_${i}); keep(i${i} * SV + ${sv.z1}u, fg, z1_${i});
    if (fg == 0u) { SAVE[i${i} * SV + ${sv.r1}u] = r${p}[${a}]; }
  }
  let sz_${i} = z1_${i} * sig(z1_${i});`)}
  ${put('sz')}
  workgroupBarrier();

  let b2 = ${V}(WT[${o.b2 / W}u + fg]);
  ${each((i) => `var x2_${i} = xn_${i} + b2;`)}
  ${times('x2', 'WT', o.w2 / W, 'F', R)}
  workgroupBarrier();
  ${put('x2')}
  workgroupBarrier();

  let be = ${V}(WT[${o.be / W}u + fg]);
  ${each((i) => `x2_${i} += be;`)}
  ${times('x2', 'WT', o.we / W, 'F', FE / W)}
  for (var e = 0u; e < NH; e++) {
    let w = ${V}(WT[${o.we / W}u + (F + e) * ${FE / W}u + fg]);
    ${quads.map((p) => `let a${p} = w_l0[(row * ${quads.length}u + ${p}u) * NH + e];`).join(' ')}
    ${each((i, p, a) => `x2_${i} = fma(${V}(a${p}[${a}]), w, x2_${i});`)}
  }
  ${perHead('F', `if (lane < NH) {
      let w = vec4f(WTf(${o.wet}u + eh * FE + F + lane));
      ${all.map((k) => `u${k} = fma(w_l0[${k}u * NH + lane], w, u${k});`).join(' ')}
    }`, `let bh = WTf(${o.be}u + F + eh);
    ${all.map((k) => `u${k} = subgroupAdd(u${k}) + bh;`).join(' ')}
    if (lane == 0u && eh < NH) {
      for (var a = 0u; a < 4u; a++) {
        ${all.map((k) => `w_eu[(${4 * k}u + a) * NH + eh] = u${k}[a]; if (i0 + ${4 * k}u + a < N) { SAVE[(i0 + ${4 * k}u + a) * SV + ${sv.eu}u + eh] = u${k}[a]; }`).join('\n        ')}
      }
    }`)}
  workgroupBarrier();
  ${each((i, p, a) => `if (${first}${atom(p, a)} < N) { XO[i${i} * R + fg] = x2_${i}; }`)}
  for (var k = t; k < T * M; k += WG) {
    let a = k / M; let m = k % M;
    if (i0 + a < N) { EVO[(i0 + a) * M + m] = ${H1}(w_ev[k] * (1.0 + w_eu[a * NH + MDA[m]])); }
  }
}
`;
}

// The post block's backward: (gx_out, gev_out) -> G1 = gx1 [N F] | gev1 [N M].
export function postBwdWGSL(d, tile) {
  const { V, o, sv, R, FE, all, quads, head, main, each, atom, times, put, sum4, rowSum, perHead, first } = postTile(d, tile);
  const H1 = d.f16 ? 'f16' : 'f32', W = d.F / R;
  // d silu(z) times g
  const back = (g, z) => `${g} * sig(${z}) * (1.0 + ${z} * (1.0 - sig(${z})))`;
  return head + /* wgsl */ `
const ROW = FE;
@group(0) @binding(1) var<storage, read> GXO: array<${V}>;
@group(0) @binding(2) var<storage, read> GEVO: array<f32>;
@group(0) @binding(3) var<storage, read> SAVE: array<f32>;
@group(0) @binding(5) var<storage, read_write> G1: array<${H1}>;
${main}
  ${each((i) => `var gx_${i} = GXO[i${i} * R + fg];`)}
  ${put('gx')}
  for (var k = t; k < T * M; k += WG) {
    let a = k / M; let m = k % M; let ia = min(i0 + a, N - 1u);
    w_ev[k] = GEVO[ia * M + m] * SAVE[ia * SV + ${sv.ev1}u + m];
  }
  workgroupBarrier();
  if (t < ${all.length}u * NH) {
    let k = t / NH; let e = t % NH; var sl = vec4f(0.0);
    for (var m = MOFF[e]; m < MOFF[e + 1u]; m++) {
      sl += vec4f(w_ev[(k * 4u) * M + m], w_ev[(k * 4u + 1u) * M + m], w_ev[(k * 4u + 2u) * M + m], w_ev[(k * 4u + 3u) * M + m]);
    }
    w_q[k * FE + F + e] = ${d.f16 ? 'vec4<f16>(sl)' : 'sl'};
  }
  workgroupBarrier();

  ${times('gx', 'WT', o.we / W, 'FE', FE / W)}
  ${perHead('FE', '', `let cd = WTf(${o.cdeg}u + eh);
    ${all.map((k) => `u${k} = subgroupAdd(u${k}) * cd;`).join(' ')}
    if (lane == 0u && eh < NH) { ${all.map((k) => `w_l0[${k}u * NH + eh] = u${k};`).join(' ')} }`)}
  workgroupBarrier();
  for (var k = t; k < T * M; k += WG) {
    let a = k / M; let m = k % M; let gi = i0 + a; let e = MDA[m];
    if (gi < N) {
      G1[N * F + gi * M + m] = ${H1}(GEVO[gi * M + m] * (1.0 + SAVE[gi * SV + ${sv.eu}u + e])
        + 2.0 * SAVE[gi * SV + ${sv.ev1}u + m] * w_l0[(a >> 2u) * NH + e][a & 3u]);
    }
  }
  ${put('gx')}
  workgroupBarrier();

  ${each((i) => `var gh_${i} = ${V}(0.0);`)}
  ${times('gh', 'WT', o.w2 / W, 'F', R)}
  ${each((i) => `let z_${i} = load(i${i} * SV + ${sv.z1}u, fg); let gz_${i} = ${back(`gh_${i}`, `z_${i}`)};`)}
  workgroupBarrier();
  ${put('gz')}
  workgroupBarrier();

  ${each((i) => `var gs_${i} = ${V}(0.0);`)}
  ${times('gs', 'WT', o.w1 / W, 'F', R)}
  ${each((i) => `let xn_${i} = load(i${i} * SV + ${sv.xn}u, fg); let gn_${i} = gx_${i} + ${back(`gs_${i}`, `xn_${i}`)};`)}
  ${rowSum('mg', (p) => sum4(p, (i) => `dot(gn_${i}, xn_${i})`))}
  ${each((i, p, a) => `if (${first}${atom(p, a)} < N) {
    let v = SAVE[i${i} * SV + ${sv.r1}u] * (gn_${i} - xn_${i} * mg${p}[${a}]);
    ${[...Array(W).keys()].map((c) => `G1[i${i} * F + fg * ${W}u + ${c}u] = ${H1}(v[${c}]);`).join(' ')}
  }`)}
}
`;
}

// The heads' hidden layer and their final dense layers without bias: per atom the energy's,
// charge's, Hirshfeld ratio's and C6 ratio's sums (HO [N 4]); webgpu-force.mjs adds the biases
// and per-element terms in float64. HW: W1 [F][HP] | b1 [HP] | w2 [HP] (w2: the final kernels).
// Tiles of one quad of atoms per row of threads (HP a multiple of 128: whole subgroups).
export function headsFwdWGSL(d, T = 8) {
  const R = d.HP / 4, share = T === 4 ? 2 : 1, WG = (R * share * T) / 4, S = (R * share) / 32;   // S: subgroups in a row
  const { H, each, atom, times, sum4, place, first } = quadTile(4, 1, Boolean(d.f16), share);
  const to = [d.HE, d.HE + d.HQ, d.HE + d.HQ + d.HA].map((v) => v / 4 + 'u');
  return common(d) + /* wgsl */ `
const HP = ${d.HP}u; const R = ${R}u; const WG = ${WG}u; const T = ${T}u;
@group(0) @binding(1) var<storage, read> XT: array<f32>;
@group(0) @binding(2) var<storage, read> HW: array<${H}>;
@group(0) @binding(3) var<storage, read_write> HO: array<f32>;
@group(0) @binding(4) var<storage, read_write> HZ: array<f32>;
fn sig(z: vec4f) -> vec4f { return 1.0 / (1.0 + exp(-z)); }
var<workgroup> w_q: array<vec4f, ${(T / 4) * d.F}>;
var<workgroup> w_ho: array<vec4f, ${T * S}>;
@compute @workgroup_size(${WG})
fn main(@builtin(workgroup_id) wg: vec3u, @builtin(local_invocation_index) t: u32) {
  let i0 = atom_id(wg) * T; let N = UD.n;
  if (i0 >= N) { return; }
  for (var k = t; k < T / 4u * F; k += WG) {
    let row = k / F;
    w_q[k] = ${sum4(0, (_, p, a) => `XT[min(${atom(p, a)}, N - 1u) * F + k % F]`)};
  }
  workgroupBarrier();
  ${place(R)} let q0 = row * F;
  let b1 = vec4f(HW[F * R + fg]); let w2 = vec4f(HW[(F + 1u) * R + fg]);
  ${each((i) => `var z_${i} = b1;`)}
  ${times('z', 'HW', 0, 'F', R)}
  ${each((i, p, a) => `if (${first}${atom(p, a)} < N) {
    let o = (${atom(p, a)}) * HP + fg * 4u;
    HZ[o] = z_${i}.x; HZ[o + 1u] = z_${i}.y; HZ[o + 2u] = z_${i}.z; HZ[o + 3u] = z_${i}.w;
  }`)}
  let v = ${sum4(0, (i) => `dot(z_${i} * sig(z_${i}), w2)`)};
  let pe = subgroupAdd(select(vec4f(0.0), v, ${first}fg < ${to[0]}));
  let pq = subgroupAdd(select(vec4f(0.0), v, ${first}fg >= ${to[0]} && fg < ${to[1]}));
  let pa = subgroupAdd(select(vec4f(0.0), v, ${first}fg >= ${to[1]} && fg < ${to[2]}));
  let pc = subgroupAdd(select(vec4f(0.0), v, ${first}fg >= ${to[2]}));
  if ((t & 31u) == 0u) {
    for (var a = 0u; a < 4u; a++) { w_ho[(row * 4u + a) * ${S}u + (${share === 1 ? 'fg' : 't'} >> 5u)] = vec4f(pe[a], pq[a], pa[a], pc[a]); }
  }
  workgroupBarrier();
  if (t < T && i0 + t < N) {
    var tot = vec4f(0.0);
    for (var k = 0u; k < ${S}u; k++) { tot += w_ho[t * ${S}u + k]; }
    let o = (i0 + t) * 4u;
    HO[o] = tot.x; HO[o + 1u] = tot.y; HO[o + 2u] = tot.z; HO[o + 3u] = tot.w;
  }
}
`;
}

// The heads' backward: GH [N 4] (the energy's cotangents at the four sums) -> GXT [N F].
// HT: W1 transposed [HP][F] | w2 [HP].
export function headsBwdWGSL(d, T = 8) {
  const R = d.F / 4, share = T === 4 ? 256 / R : 1, WG = (R * share * T) / 4;
  const { H, H4, each, atom, times, sum4, place, first } = quadTile(4, 1, Boolean(d.f16), share);
  return common(d) + /* wgsl */ `
const HP = ${d.HP}u; const R = ${R}u; const WG = ${WG}u; const T = ${T}u;
const H1 = ${d.HE}u; const H2 = ${d.HE + d.HQ}u; const H3 = ${d.HE + d.HQ + d.HA}u;
@group(0) @binding(1) var<storage, read> GH: array<f32>;
@group(0) @binding(2) var<storage, read> HZ: array<f32>;
@group(0) @binding(3) var<storage, read> HT: array<${H}>;
@group(0) @binding(4) var<storage, read_write> GXT: array<f32>;
var<workgroup> w_q: array<${H4}, ${(T / 4) * d.HP}>;
@compute @workgroup_size(${WG})
fn main(@builtin(workgroup_id) wg: vec3u, @builtin(local_invocation_index) t: u32) {
  let i0 = atom_id(wg) * T; let N = UD.n;
  if (i0 >= N) { return; }
  for (var k = t; k < T / 4u * HP; k += WG) {
    let row = k / HP; let c = k % HP;
    ${each((i, p, a) => `let i${i} = min(${atom(p, a)}, N - 1u);`)}
    let ch = select(select(select(3u, 2u, c < H3), 1u, c < H2), 0u, c < H1);
    let gc = ${sum4(0, (i) => `GH[i${i} * 4u + ch]`)};
    let z = ${sum4(0, (i) => `HZ[i${i} * HP + c]`)};
    let sg = 1.0 / (1.0 + exp(-z)); let o = HP * F + c;
    w_q[k] = ${H4}(gc * f32(HT[o >> 2u][o & 3u]) * sg * (1.0 + z * (1.0 - sg)));
  }
  workgroupBarrier();
  ${place(R)} let q0 = row * HP;
  ${each((i) => `var gx_${i} = vec4f(0.0);`)}
  ${times('gx', 'HT', 0, 'HP', R)}
  ${each((i, p, a) => `if (${first}${atom(p, a)} < N) {
    let o = (${atom(p, a)}) * F + fg * 4u;
    GXT[o] = gx_${i}.x; GXT[o + 1u] = gx_${i}.y; GXT[o + 2u] = gx_${i}.z; GXT[o + 3u] = gx_${i}.w;
  }`)}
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

// Double-float nodes [NODES, 4, F] into the attention kernels' tables, after the layer's weights:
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
    let o = ${tableOffset(attnOffsets(d))}u + (s * 6u + 3u * c) * F + t;
    W[o] = ${d.f16 ? 'f16' : 'f32'}(f0.x + f0.y); W[o + F] = ${d.f16 ? 'f16' : 'f32'}(c1.x + c1.y); W[o + 2u * F] = ${d.f16 ? 'f16' : 'f32'}((c2.x + c2.y) * 256.0);
  }
}
`;
}

// ---- the long range (free space, every pair within its cutoff) --------------------------------
// LU: n, a run-time 0 (opq), the total charge. PA per atom [N 8]: the charge head's bias plus its
// per-element shift, the Hirshfeld and C6 heads' likewise, the free-atom polarizability and C6, the
// energy scale. QA per atom [N 4]: charge, polarizability, C6.
const LR_HEAD = /* wgsl */ `
struct LRD { n: u32, zero: u32, charge: f32, pad: f32 }
@group(0) @binding(0) var<uniform> LU: LRD;
`;

// the charges equilibrated to the total charge, and the dispersion's per-atom inputs (one workgroup)
export function lrPrepWGSL() {
  return 'enable subgroups;\n' + LR_HEAD + /* wgsl */ `
@group(0) @binding(1) var<storage, read> HO: array<f32>;
@group(0) @binding(2) var<storage, read> PA: array<f32>;
@group(0) @binding(3) var<storage, read_write> QA: array<f32>;
var<workgroup> w_s: array<f32, 4>;
@compute @workgroup_size(128)
fn main(@builtin(local_invocation_index) t: u32) {
  let n = LU.n;
  var s = 0.0;
  for (var i = t; i < n; i += 128u) { s += HO[i * 4u + 1u] + PA[i * 8u]; }
  let sg = subgroupAdd(s);
  if ((t & 31u) == 0u) { w_s[t >> 5u] = sg; }
  workgroupBarrier();
  let shift = (LU.charge - (w_s[0] + w_s[1] + w_s[2] + w_s[3])) / f32(n);
  for (var i = t; i < n; i += 128u) {
    QA[i * 4u] = HO[i * 4u + 1u] + PA[i * 8u] + shift;
    QA[i * 4u + 1u] = abs(HO[i * 4u + 2u] + PA[i * 8u + 1u]) * PA[i * 8u + 3u];
    QA[i * 4u + 2u] = abs(HO[i * 4u + 3u] + PA[i * 8u + 2u]) * PA[i * 8u + 4u];
    QA[i * 4u + 3u] = 0.0;
  }
}
`;
}

// the electrostatic potential and its slope at r from PHI (per interval a cubic's c0 c1 c2 c3)
const PHI_AT = /* wgsl */ `let tt = r * INV_PHS;
      let i0 = min(u32(tt), NI - 1u);
      let u = tt - f32(i0);
      let cf = PHI[i0];
      let ph = fma(u, fma(u, fma(u, cf.w, cf.z), cf.y), cf.x);
      let dph = fma(u, fma(3.0 * u, cf.w, 2.0 * cf.z), cf.y) * INV_PHS;`;

// One long-range pair, atom i's at d = xj - xi: energy, force and the cotangents g of i's charge,
// polarizability and C6. sym: the pair is visited once, so all of its energy and j's share too.
const lrPair = ({ vir = false, sym = false } = {}) => /* wgsl */ `
    let invR = inverseSqrt(r2); let r = r2 * invR;
    var epair = 0.0; var dEdr = 0.0;
    if (ELEC) {
      ${PHI_AT}
      let qph = KE * qj.x * ph;
      epair += qi.x * qph;
      g.x += qph;
      dEdr += KE * qi.x * qj.x * dph;${sym ? '\n      w_gj[q].x += KE * qi.x * ph;' : ''}
    }
    if (DISP && r2 < DCUT2) {
      let A = qi.y; let Bb = qj.y; let Ca = qi.z; let Cb = qj.z;
      let Bb2 = Bb * Bb;
      let D = A2 * Cb + Bb2 * Ca;
      let invD = 1.0 / D;
      let c6p = 2.0 * Ca * Cb * A * Bb * invD;
      let s = 0.5 * (A + Bb);
      let a17 = exp2(log2(s) * (1.0 / 7.0));
      let rv = FS * a17;
      let sgv = fma(fma(fma(B3, rv, B2), rv, B1), rv, B0);
      let dsg = fma(fma(3.0 * B3, rv, 2.0 * B2), rv, B1);
      let ig = 2.0 * sgv * sgv;
      let p = (GSC * 5.08) * a17;
      let R = r * INV_BOHR;
      let R2 = R * R; let p2 = p * p;
      let R6 = R2 * R2 * R2; let p6 = p2 * p2 * p2;
      let T6 = 1.0 / (R6 + p6); let T8 = 1.0 / (R6 * R2 + p6 * p2); let T10 = 1.0 / (R6 * R2 * R2 + p6 * p2 * p2);
      let T = T6 + 5.0 * ig * T8 + (245.0 / 8.0) * ig * ig * T10;
      let v = -c6p * T;
      var w = vec2f(1.0, 0.0);
      if (r > DSTART) { w = sw(r, DSTART, DCUT); }
      epair += HARTREE * w.x * v;
      // d T / d R and d T / d p, each power over its denominator first (no float32 underflow)
      let R5 = R2 * R2 * R; let p5 = p2 * p2 * p;
      let dTdR = -6.0 * (R5 * T6) * T6 - 40.0 * ig * (R5 * R2 * T8) * T8 - 306.25 * ig * ig * (R5 * R2 * R2 * T10) * T10;
      let dTdp = -6.0 * (p5 * T6) * T6 - 40.0 * ig * (p5 * p2 * T8) * T8 - 306.25 * ig * ig * (p5 * p2 * p2 * T10) * T10;
      let dTdig = 5.0 * T8 + (245.0 / 4.0) * ig * T10;
      dEdr += HARTREE * (w.y * v - w.x * c6p * dTdR * INV_BOHR);
      let ds = -c6p * (dTdig * 4.0 * sgv * dsg * FS + dTdp * (GSC * 5.08)) * (a17 / (14.0 * s));
      let k = HARTREE * w.x; let tc = -T * c6p;
      g.y += k * (tc * (invA - 2.0 * A * Cb * invD) + ds);
      g.z += k * (tc * (invCa - Bb2 * invD));${sym ? `
      w_gj[q].y += k * (tc * (w_invj[q].x - 2.0 * Bb * Ca * invD) + ds);
      w_gj[q].z += k * (tc * (w_invj[q].y - A2 * invD));` : ''}
    }
    ec += ${sym ? 'epair' : '0.5 * epair'};
    cnt += 1u;
    if (cnt == 8u) { e = dd_add(e, vec2f(ec, 0.0)); ec = 0.0; cnt = 0u; }
    let fv = (dEdr * invR) * d;
    gr -= fv;${sym ? '\n    w_grj[q] += fv;' : ''}${vir ? '\n    vr += 0.5 * r * dEdr;' : ''}`;

const PBC_STRUCT = /* wgsl */ `
struct PbcState {
  aHi: vec4f, aLo: vec4f, bHi: vec4f, bLo: vec4f, cHi: vec4f, cLo: vec4f,
  invA: vec4f, invB: vec4f, invC: vec4f, cur: vec4f,
  a0Hi: vec4f, a0Lo: vec4f, b0Hi: vec4f, b0Lo: vec4f, c0Hi: vec4f, c0Lo: vec4f,
  invA0: vec4f, invB0: vec4f, invC0: vec4f, baro: vec4f, lim: vec4f,
}
`;

const PBC_MIC = (pbc, bind = 5) => pbc ? PBC_STRUCT + /* wgsl */ `
@group(0) @binding(${bind}) var<storage, read> PBC: PbcState;
fn mic(d0: vec3f) -> vec3f {
  let f = round(vec3f(dot(d0, PBC.invA.xyz), dot(d0, PBC.invB.xyz), dot(d0, PBC.invC.xyz)));
  return d0 - f.x * PBC.aHi.xyz - f.y * PBC.bHi.xyz - f.z * PBC.cHi.xyz;
}
fn mic_hl(dhi: vec3f, dlo: vec3f) -> vec3f {
  let d0 = dhi + dlo;
  let f = round(vec3f(dot(d0, PBC.invA.xyz), dot(d0, PBC.invB.xyz), dot(d0, PBC.invC.xyz)));
  return (dhi - f.x * PBC.aHi.xyz - f.y * PBC.bHi.xyz - f.z * PBC.cHi.xyz) +
         (dlo - f.x * PBC.aLo.xyz - f.y * PBC.bLo.xyz - f.z * PBC.cLo.xyz);
}
` : '';

const LR_COMMON = (c) => {
  const dcut = c.dcut ?? c.rcLr;
  const dstart = c.dstartEff ?? c.dstart;
  const rPureMin = c.rPureMin ?? 1e9;
  const rPureMax = c.rPureMax ?? 0;
  const pureCoul = Boolean(c.pureCoul && !c.pbc && c.elec && rPureMin < rPureMax);
  return 'enable subgroups;\n' + LR_HEAD + DD('LU.zero') + PBC_MIC(c.pbc, 5) + /* wgsl */ `
const KE: f32 = ${fl(c.ke)}; const HARTREE: f32 = ${fl(c.hartree)}; const BOHR: f32 = ${fl(c.bohr)};
const RCL: f32 = ${fl(c.rcLr)}; const RCL2: f32 = ${fl(c.rcLr * c.rcLr)};
const DCUT: f32 = ${fl(dcut)}; const DCUT2: f32 = ${fl(dcut * dcut)};
const PURE_COUL = ${pureCoul};
const R_PURE_MIN2: f32 = ${fl(rPureMin * rPureMin)};
const R_PURE_MAX2: f32 = ${fl(rPureMax * rPureMax)};
const INV_PHS: f32 = ${fl(1 / c.phs)}; const NI = ${c.intervals}u;
const DSTART: f32 = ${fl(dstart)}; const FS: f32 = ${fl(c.fs)}; const GSC: f32 = ${fl(c.gsc)};
const B0: f32 = ${fl(c.gamma[0])}; const B1: f32 = ${fl(c.gamma[1])}; const B2: f32 = ${fl(c.gamma[2])}; const B3: f32 = ${fl(c.gamma[3])};
const ELEC = ${c.elec}; const DISP = ${c.disp};
const INV_BOHR: f32 = ${fl(1 / c.bohr)}; const FC: f32 = ${fl(-1 / (c.rcLr * c.rcLr))}; const INV_RCL: f32 = ${fl(1 / c.rcLr)};
@group(0) @binding(1) var<storage, read> POS: array<vec4f>;
@group(0) @binding(2) var<storage, read> QA: array<vec4f>;
@group(0) @binding(3) var<storage, read> PHI: array<vec4f>;
@group(0) @binding(4) var<storage, read_write> LRO: array<f32>;
${c.pbc ? '@group(0) @binding(6) var<storage, read_write> VIR: array<f32>;' : ''}

// switching_fn(x, on, off) and its derivative
fn sw(x: f32, on: f32, off: f32) -> vec2f {
  if (x <= on) { return vec2f(1.0, 0.0); }
  if (x >= off) { return vec2f(0.0, 0.0); }
  let inv = 1.0 / (off - on);
  let c = (x - on) * inv; let p = 1.0 - c;
  var sa = 0.0; var sb = 0.0; var da = 0.0; var db = 0.0;
  if (p > 0.0) { sa = exp(-1.0 / p); da = -sa / (p * p) * inv; }
  if (c > 0.0) { sb = exp(-1.0 / c); db = sb / (c * c) * inv; }
  let den = sa + sb;
  if (!(den > 0.0)) { return vec2f(0.0); }
  return vec2f(sa / den, (da * sb - sa * db) / (den * den));
}
`;
};

// 4 atoms per workgroup (one subgroup per atom) sharing 64-atom POS/QA tiles in workgroup memory:
// cuts POS/QA global reads 4x and needs zero workgroup barriers for final reduction at medium N.
export function lrSg4WGSL(c) {
  return LR_COMMON(c) + /* wgsl */ `
var<workgroup> w_pos: array<vec4f, 64>;
var<workgroup> w_qa: array<vec4f, 64>;
@compute @workgroup_size(128)
fn main(@builtin(workgroup_id) wg: vec3u, @builtin(local_invocation_index) t: u32) {
  let n = LU.n;
  let sg = t >> 5u; let lane = t & 31u;
  let i = (wg.x + wg.y * 65535u) * 4u + sg;
  let live = i < n;
  let ic = min(i, n - 1u);
  let pi = POS[ic].xyz; let qi = QA[ic];
  let invA = select(0.0, 1.0 / qi.y, qi.y != 0.0);
  let invCa = select(0.0, 1.0 / qi.z, qi.z != 0.0);
  let A2 = qi.y * qi.y;
  var e = vec2f(0.0); var g = vec4f(0.0); var gr = vec3f(0.0);
  var ec = 0.0; var cnt = 0u;${c.pbc ? ' var vr = 0.0;' : ''}
  for (var base = 0u; base < n; base += 64u) {
    if (t < 64u) {
      let idx = min(base + t, n - 1u);
      w_pos[t] = POS[idx]; w_qa[t] = QA[idx];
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
  if (cnt > 0u) { e = dd_add(e, vec2f(ec, 0.0)); }
  for (var o = 1u; o < 32u; o = o << 1u) { e = dd_add(e, subgroupShuffleXor(e, o)); }
  let gs = subgroupAdd(g); let grs = subgroupAdd(gr);${c.pbc ? ' let vrs = subgroupAdd(vr);' : ''}
  if (live && lane == 0u) {
    let o = i * 8u;
    LRO[o] = e.x; LRO[o + 1u] = e.y; LRO[o + 2u] = gs.x; LRO[o + 3u] = gs.y; LRO[o + 4u] = gs.z;
    LRO[o + 5u] = grs.x; LRO[o + 6u] = grs.y; LRO[o + 7u] = grs.z;
    ${c.pbc ? 'VIR[i] = vrs;' : ''}
  }
}
`;
}

// Symmetric 64x64 upper-triangular block-pair long-range kernel (bi <= bj): evaluates every pair
// {i, j} ONCE instead of twice (Newton's 3rd law) with zero atomics. Uses vectorized shared tiles
// and a workgroup-uniform analytic 1/r fast path for 16.8 <= r <= 45 Å (zero PHI reads).
export function lrSymWGSL(c) {
  // a subgroup's threads against 32 atoms of the other block, electrostatics alone. guarded: pairs
  // may lie past the cutoff or the last atom.
  const charges = (potential, guarded) => /* wgsl */ `{
        var ef = 0.0;
        for (var s = 0u; s < 32u; s++) {
          let q = qoff + ((lane + s) & 31u);${guarded ? '\n          if (!liveI || bj * 64u + q >= n) { continue; }' : ''}
          let d = w_pj[q].xyz - pi;
          let r2 = dot(d, d);${guarded ? '\n          if (!(r2 < RCL2)) { continue; }' : ''}
          let invR = inverseSqrt(r2); let r = r2 * invR;
          ${potential}
          let qjx = w_qj[q].x;
          g.x += KE * qjx * ph;
          w_gj[q].x += qix * ph;
          ef += qix * qjx * ph;
          let fv = ((qix * qjx * dph) * invR) * d;
          gr -= fv;
          w_grj[q] += fv;
        }
        e = dd_add(e, vec2f(ef, 0.0));
      }`;
  return LR_COMMON(c) + /* wgsl */ `
var<workgroup> w_pj: array<vec4f, 64>;
var<workgroup> w_qj: array<vec4f, 64>;
var<workgroup> w_invj: array<vec2f, 64>;
var<workgroup> w_gj: array<vec3f, 64>;
var<workgroup> w_grj: array<vec3f, 64>;
var<workgroup> w_box: array<vec3f, 8>;

@compute @workgroup_size(64)
fn main(@builtin(workgroup_id) wg: vec3u, @builtin(local_invocation_index) t: u32) {
  let n = LU.n;
  let nb = (n + 63u) >> 6u;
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
  let i = bi * 64u + t; let liveI = i < n; let ic = min(i, n - 1u);
  let j0 = bj * 64u + t; let liveJ0 = j0 < n; let jc0 = min(j0, n - 1u);
  let pi = POS[ic].xyz; let qi = QA[ic];
  let pj0 = POS[jc0].xyz; let qj0 = QA[jc0];
  let invA = select(0.0, 1.0 / qi.y, qi.y != 0.0);
  let invCa = select(0.0, 1.0 / qi.z, qi.z != 0.0);
  let A2 = qi.y * qi.y;
  w_pj[t] = vec4f(pj0, 0.0);
  w_qj[t] = qj0;
  w_invj[t] = vec2f(select(0.0, 1.0 / qj0.y, qj0.y != 0.0), select(0.0, 1.0 / qj0.z, qj0.z != 0.0));
  w_gj[t] = vec3f(0.0);
  w_grj[t] = vec3f(0.0);

  let ilo_s = subgroupMin(select(vec3f(1e30), pi, liveI));
  let ihi_s = subgroupMax(select(vec3f(-1e30), pi, liveI));
  let jlo_s = subgroupMin(select(vec3f(1e30), pj0, liveJ0));
  let jhi_s = subgroupMax(select(vec3f(-1e30), pj0, liveJ0));
  if (lane == 0u) {
    w_box[sg] = ilo_s; w_box[2u + sg] = ihi_s;
    w_box[4u + sg] = jlo_s; w_box[6u + sg] = jhi_s;
  }
  workgroupBarrier();

  let ilo = min(w_box[0], w_box[1]); let ihi = max(w_box[2], w_box[3]);
  let jlo = min(w_box[4], w_box[5]); let jhi = max(w_box[6], w_box[7]);
  let bmin = max(vec3f(0.0), max(jlo - ihi, ilo - jhi));
  let br2min = dot(bmin, bmin);

  var e = vec2f(0.0); var g = vec4f(0.0); var gr = vec3f(0.0);
  var ec = 0.0; var cnt = 0u;

  if (bi == bj) {
    if (liveI) {
      if (br2min < RCL2) {
        let mj = min(64u, n - bj * 64u);
        for (var q = 0u; q < mj; q++) {
          if (q == t) { continue; }
          let d = w_pj[q].xyz - pi;
          let r2 = dot(d, d);
          if (!(r2 < RCL2)) { continue; }
          let qj = w_qj[q];
${lrPair()}
        }
        if (cnt > 0u) { e = dd_add(e, vec2f(ec, 0.0)); }
      }
      let o = (bi * n + i) * 8u;
      LRO[o] = e.x; LRO[o + 1u] = e.y; LRO[o + 2u] = g.x; LRO[o + 3u] = g.y; LRO[o + 4u] = g.z;
      LRO[o + 5u] = gr.x; LRO[o + 6u] = gr.y; LRO[o + 7u] = gr.z;
    }
    return;
  }

  let bmax = max(ihi - jlo, jhi - ilo);
  let br2max = dot(bmax, bmax);
  let full64 = (bi * 64u + 64u <= n) && (bj * 64u + 64u <= n);
  let noDisp = !DISP || (br2min >= DCUT2);
  let fastElec = full64 && noDisp && (br2max < RCL2);
  let pureCoul = PURE_COUL && fastElec && (br2min >= R_PURE_MIN2) && (br2max <= R_PURE_MAX2);
  let qix = KE * qi.x;

  for (var half = 0u; half < 2u; half++) {
    let qoff = ((sg ^ half) * 32u);
    if (br2min < RCL2) {
      if (pureCoul) ${charges('let ph = invR - INV_RCL; let dph = -invR * invR;')} else if (fastElec) ${charges(PHI_AT)} else if (noDisp) ${charges(PHI_AT, true)} else {
        for (var s = 0u; s < 32u; s++) {
          let q = qoff + ((lane + s) & 31u);
          if (!liveI || bj * 64u + q >= n) { continue; }
          let d = w_pj[q].xyz - pi;
          let r2 = dot(d, d);
          if (!(r2 < RCL2)) { continue; }
          let qj = w_qj[q];
${lrPair({ sym: true })}
        }
      }
    }
    workgroupBarrier();
  }
  if (cnt > 0u) { e = dd_add(e, vec2f(ec, 0.0)); }
  if (liveI) {
    let o = (bj * n + i) * 8u;
    LRO[o] = e.x; LRO[o + 1u] = e.y; LRO[o + 2u] = g.x; LRO[o + 3u] = g.y; LRO[o + 4u] = g.z;
    LRO[o + 5u] = gr.x; LRO[o + 6u] = gr.y; LRO[o + 7u] = gr.z;
  }
  if (liveJ0) {
    let o = (bi * n + j0) * 8u;
    let gj = w_gj[t]; let grj = w_grj[t];
    LRO[o] = 0.0; LRO[o + 1u] = 0.0; LRO[o + 2u] = gj.x; LRO[o + 3u] = gj.y; LRO[o + 4u] = gj.z;
    LRO[o + 5u] = grj.x; LRO[o + 6u] = grj.y; LRO[o + 7u] = grj.z;
  }
}
`;
}

export function lrSumWGSL() {
  return LR_HEAD + DD('LU.zero') + /* wgsl */ `
@group(0) @binding(1) var<storage, read> PART: array<f32>;
@group(0) @binding(2) var<storage, read_write> LRO: array<f32>;
@compute @workgroup_size(64)
fn main(@builtin(workgroup_id) wg: vec3u, @builtin(local_invocation_index) t: u32) {
  let n = LU.n;
  let i = (wg.x + wg.y * 65535u) * 64u + t;
  if (i >= n) { return; }
  let nb = (n + 63u) >> 6u;
  var e = vec2f(0.0); var g = vec3f(0.0); var gr = vec3f(0.0);
  for (var b = 0u; b < nb; b++) {
    let o = (b * n + i) * 8u;
    let e0 = PART[o]; let e1 = PART[o + 1u];
    if (e0 != 0.0 || e1 != 0.0) { e = dd_add(e, vec2f(e0, e1)); }
    g += vec3f(PART[o + 2u], PART[o + 3u], PART[o + 4u]);
    gr += vec3f(PART[o + 5u], PART[o + 6u], PART[o + 7u]);
  }
  let dst = i * 8u;
  LRO[dst] = e.x; LRO[dst + 1u] = e.y; LRO[dst + 2u] = g.x; LRO[dst + 3u] = g.y; LRO[dst + 4u] = g.z;
  LRO[dst + 5u] = gr.x; LRO[dst + 6u] = gr.y; LRO[dst + 7u] = gr.z;
}
`;
}

// The heads' cotangents GH [N 4] (one workgroup): the energy's per-element scale, dE/dq through the
// equilibration (minus its mean), the ratios' through their abs and free-atom values.
export function lrFinishWGSL() {
  return 'enable subgroups;\n' + LR_HEAD + /* wgsl */ `
@group(0) @binding(1) var<storage, read> HO: array<f32>;
@group(0) @binding(2) var<storage, read> PA: array<f32>;
@group(0) @binding(3) var<storage, read> LRO: array<f32>;
@group(0) @binding(4) var<storage, read_write> GH: array<f32>;
var<workgroup> w_s: array<f32, 4>;
@compute @workgroup_size(128)
fn main(@builtin(local_invocation_index) t: u32) {
  let n = LU.n;
  var s = 0.0;
  for (var i = t; i < n; i += 128u) { s += LRO[i * 8u + 2u]; }
  let sg = subgroupAdd(s);
  if ((t & 31u) == 0u) { w_s[t >> 5u] = sg; }
  workgroupBarrier();
  let mean = (w_s[0] + w_s[1] + w_s[2] + w_s[3]) / f32(n);
  for (var i = t; i < n; i += 128u) {
    GH[i * 4u] = PA[i * 8u + 5u];
    GH[i * 4u + 1u] = LRO[i * 8u + 2u] - mean;
    GH[i * 4u + 2u] = sign(HO[i * 4u + 2u] + PA[i * 8u + 1u]) * LRO[i * 8u + 3u] * PA[i * 8u + 3u];
    GH[i * 4u + 3u] = sign(HO[i * 4u + 3u] + PA[i * 8u + 2u]) * LRO[i * 8u + 4u] * PA[i * 8u + 4u];
  }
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
// relaxation prune theirs from (IDX [N KV] | cnt, -1 for a row longer than KV), made again only when
// ST[4] says an atom has moved more than 0.48 of the skin since the positions kept in POS_REF, XL_REF.
const VERLET_HEAD = /* wgsl */ `
struct VerletU { n: u32, k: u32, kv: u32, pad: u32 }
@group(0) @binding(0) var<uniform> VU: VerletU;
fn item(wg: vec3u, t: u32) -> u32 { return (wg.x + wg.y * 65535u) * 64u + t; }
`;
const rowsHead = (c, verlet) => (verlet ? VERLET_HEAD : 'enable subgroups;\n' + GEOM_HEAD) +
  `const RC2: f32 = ${fl((c.rc + (verlet ? c.skin : 0)) ** 2)};\n`;
const rowSizes = (verlet) => (verlet ? 'let n = VU.n; let K = VU.kv;' : 'let n = UD.n; let K = UD.k;');
// atom j into the row of atom i (at hi + lo, c atoms so far) if it is within the cutoff
const keepNear = (pbc, j, pos, xl, verlet) => /* wgsl */ `
        let d = ${pbc ? `mic_hl(${pos}.xyz - hi, ${xl}.xyz - lo)` : `(${pos}.xyz - hi) + (${xl}.xyz - lo)`};
        let r2 = dot(d, d);
        if (r2 < RC2) {${verlet ? '' : '\n          if (r2 < 1e-8) { close = true; }'}
          if (c < K) { IDX[i * K + c] = i32(${j}); }
          c += 1u;${verlet ? '' : ` if (${j} < i) { below += 1u; }`}
        }`;
const endRow = (verlet) => (verlet ? 'if (live) { IDX[n * K + i] = select(-1, i32(c), c <= K); }' : /* wgsl */ `let mc = subgroupMax(select(0u, c, live));
  if (subgroupElect()) { atomicMax(&ST[0], mc); }
  if (!live) { return; }
  IDX[2u * n * K + i] = i32(min(c, K)); IDX[(2u * K + 1u) * n + i] = i32(min(below, K));
  if (c > K) { atomicOr(&ST[1], 2u); }
  if (close) { atomicOr(&ST[1], 1u); }`);

// one thread per atom over all atoms in tiles of 64
export function rowsWGSL(c, verlet = false) {
  return rowsHead(c, verlet) + PBC_MIC(c.pbc, verlet ? 7 : 5) + /* wgsl */ `
@group(0) @binding(1) var<storage, read> POS: array<vec4f>;
@group(0) @binding(2) var<storage, read> XL: array<vec4f>;
@group(0) @binding(3) var<storage, read_write> IDX: array<i32>;
@group(0) @binding(4) var<storage, ${verlet ? 'read> ST: array<u32, 8>' : 'read_write> ST: array<atomic<u32>, 8>'};
${verlet ? `@group(0) @binding(5) var<storage, read_write> POS_REF: array<vec4f>;
@group(0) @binding(6) var<storage, read_write> XL_REF: array<vec4f>;
var<workgroup> w_dirty: u32;` : ''}
var<workgroup> w_hi: array<vec4f, 64>;
var<workgroup> w_lo: array<vec4f, 64>;
@compute @workgroup_size(64)
fn main(@builtin(workgroup_id) wg: vec3u, @builtin(local_invocation_index) t: u32) {
  ${verlet ? 'if (t == 0u) { w_dirty = ST[4]; }\n  if (workgroupUniformLoad(&w_dirty) == 0u) { return; }' : ''}
  ${rowSizes(verlet)}
  let i = item(wg, t);
  let live = i < n;
  var hi = vec3f(0.0); var lo = vec3f(0.0);
  if (live) { hi = POS[i].xyz; lo = XL[i].xyz;${verlet ? ' POS_REF[i] = POS[i]; XL_REF[i] = XL[i];' : ''} }
  var c = 0u; var below = 0u; var close = false;
  for (var base = 0u; base < n; base += 64u) {
    if (base + t < n) { w_hi[t] = POS[base + t]; w_lo[t] = XL[base + t]; }
    workgroupBarrier();
    if (live) {
      let m = min(64u, n - base);
      for (var q = 0u; q < m; q++) {
        if (base + q == i) { continue; }${keepNear(c.pbc, 'base + q', 'w_hi[q]', 'w_lo[q]', verlet)}
      }
    }
    workgroupBarrier();
  }
  ${endRow(verlet)}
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
@group(0) @binding(2) var<storage, read> XL: array<vec4f>;
@group(0) @binding(3) var<storage, read> META: CellMeta;
@group(0) @binding(4) var<storage, read> CID: array<u32>;
@group(0) @binding(5) var<storage, read_write> CUR: array<atomic<u32>>;
@group(0) @binding(6) var<storage, read_write> ORD: array<u32>;
@group(0) @binding(7) var<storage, read_write> POS_S: array<vec4f>;
@group(0) @binding(8) var<storage, read_write> XL_S: array<vec4f>;
@compute @workgroup_size(64)
fn main(@builtin(workgroup_id) wg: vec3u, @builtin(local_invocation_index) t: u32) {
  let i = item(wg, t);
  if (i >= CU.n || META.ok == 2u) { return; }
  var dst = i;
  if (META.ok == 1u) { dst = atomicAdd(&CUR[CID[i]], 1u); }
  ORD[dst] = i;
  POS_S[dst] = POS[i];
  XL_S[dst] = XL[i];
}
`;
}

// from the 27 cells around the atom's, or from all atoms when the grid would take too many cells
export function rowsCellWGSL(c, verlet = false) {
  return rowsHead(c, verlet) + CELL_META + /* wgsl */ `
@group(0) @binding(1) var<storage, read> META: CellMeta;
@group(0) @binding(2) var<storage, read> OFF: array<u32>;
@group(0) @binding(3) var<storage, read> CID: array<u32>;
@group(0) @binding(4) var<storage, read> ORD: array<u32>;
@group(0) @binding(5) var<storage, read> POS_S: array<vec4f>;
@group(0) @binding(6) var<storage, read> XL_S: array<vec4f>;
@group(0) @binding(7) var<storage, read_write> IDX: array<i32>;
${verlet ? `@group(0) @binding(8) var<storage, read_write> POS_REF: array<vec4f>;
@group(0) @binding(9) var<storage, read_write> XL_REF: array<vec4f>;` : '@group(0) @binding(8) var<storage, read_write> ST: array<atomic<u32>, 8>;'}
@compute @workgroup_size(64)
fn main(@builtin(workgroup_id) wg: vec3u, @builtin(local_invocation_index) t: u32) {
  ${verlet ? 'if (META.ok == 2u) { return; }' : ''}
  let s = item(wg, t);
  ${rowSizes(verlet)}
  let live = s < n;
  var c = 0u; var below = 0u; var close = false; var i = 0u;
  if (live) {
    i = ORD[s];
    let hi = POS_S[s].xyz; let lo = XL_S[s].xyz;${verlet ? '\n    POS_REF[i] = POS_S[s]; XL_REF[i] = XL_S[s];' : ''}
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
          if (q == s) { continue; }${keepNear(false, 'ORD[q]', 'POS_S[q]', 'XL_S[q]', verlet)}
        }
      }
    }
    // ascending, for pairsWGSL's binary search (shell sort)
    if (c <= K) {
      let base = i * K;
      for (var gap = 64u; gap > 0u; gap >>= 2u) {
        for (var k = gap; k < c; k++) {
          let v = IDX[base + k];
          var p = k;
          while (p >= gap && IDX[base + p - gap] > v) {
            IDX[base + p] = IDX[base + p - gap];
            p -= gap;
          }
          IDX[base + p] = v;
        }
      }
    }
  }
  ${endRow(verlet)}
}
`;
}

// every step's exact rows from the wider ones (an atom whose wider row overflowed: from all atoms)
export function pruneVerletWGSL(c) {
  return 'enable subgroups;\n' + VERLET_HEAD + PBC_MIC(c.pbc, 6) + /* wgsl */ `
const RC2: f32 = ${fl(c.rc * c.rc)};
@group(0) @binding(1) var<storage, read> POS: array<vec4f>;
@group(0) @binding(2) var<storage, read> XL: array<vec4f>;
@group(0) @binding(3) var<storage, read> IDX_V: array<i32>;
@group(0) @binding(4) var<storage, read_write> IDX: array<i32>;
@group(0) @binding(5) var<storage, read_write> ST: array<atomic<u32>, 8>;
@compute @workgroup_size(64)
fn main(@builtin(workgroup_id) wg: vec3u, @builtin(local_invocation_index) t: u32) {
  let n = VU.n; let K = VU.k; let KV = VU.kv;
  let i = item(wg, t);
  let live = i < n;
  var c = 0u; var below = 0u; var close = false;
  if (live) {
    let hi = POS[i].xyz; let lo = XL[i].xyz;
    let cv = IDX_V[n * KV + i];
    let m = select(n, u32(cv), cv >= 0);
    for (var k = 0u; k < m; k++) {
      var j = k;
      if (cv >= 0) { j = u32(IDX_V[i * KV + k]); }
      if (j == i) { continue; }${keepNear(c.pbc, 'j', 'POS[j]', 'XL[j]')}
    }
  }
  ${endRow()}
}
`;
}

// where each row's pairs start (a prefix sum by one workgroup): IDX's last part, PL[0]
export function pairStartsWGSL() {
  return 'enable subgroups;\n' + GEOM_HEAD + /* wgsl */ `
@group(0) @binding(1) var<storage, read_write> IDX: array<i32>;
@group(0) @binding(2) var<storage, read_write> PL: array<vec2u>;
var<workgroup> w_s: array<i32, 8>;
@compute @workgroup_size(256)
fn main(@builtin(local_invocation_index) t: u32) {
  let n = UD.n; let cnt = 2u * n * UD.k; let first = cnt + n;
  let each = (n + 255u) / 256u; let lo = min(t * each, n); let hi = min(lo + each, n);
  var s = 0;
  for (var i = lo; i < hi; i++) { s += IDX[cnt + i] - IDX[first + i]; }
  var o = subgroupExclusiveAdd(s);
  if ((t & 31u) == 31u) { w_s[t >> 5u] = o + s; }
  workgroupBarrier();
  for (var g = 0u; g < (t >> 5u); g++) { o += w_s[g]; }
  for (var i = lo; i < hi; i++) { let below = IDX[first + i]; IDX[first + i] = o - below; o += IDX[cnt + i] - below; }
  if (t == 255u) { PL[0] = vec2u(u32(o), n); }
}
`;
}

// per slot (one thread each) its pair, and for j > i the pair: its atoms (PL), what the attention
// takes (GP, Y) and what the forces need (GD: dce/dr drt/dr d(repulsion)/dr, repulsion). PT per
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
@group(0) @binding(8) var<storage, read_write> GD: array<vec4f>;
@group(0) @binding(9) var<storage, read_write> Y: array<${H}>;
fn sw(x: f32, on: f32, off: f32) -> vec2f {
  if (x <= on) { return vec2f(1.0, 0.0); }
  if (x >= off) { return vec2f(0.0, 0.0); }
  let c = (x - on) / (off - on); let p = 1.0 - c;
  var sa = 0.0; var sb = 0.0; var da = 0.0; var db = 0.0;
  if (p > 0.0) { sa = exp(-1.0 / p); da = -sa / (p * p) / (off - on); }
  if (c > 0.0) { sb = exp(-1.0 / c); db = sb / (c * c) / (off - on); }
  let den = sa + sb;
  if (!(den > 0.0)) { return vec2f(0.0); }
  return vec2f(sa / den, (da * sb - sa * db) / (den * den));
}
@compute @workgroup_size(64)
fn main(@builtin(workgroup_id) wg: vec3u, @builtin(local_invocation_index) t: u32) {
  let n = UD.n; let K = UD.k;
  let a = item(wg, t);
  if (a >= n * K) { return; }
  let i = a / K; let k = a % K; let first = (2u * K + 1u) * n;
  if (k >= u32(IDX[2u * n * K + i])) { return; }
  let j = u32(IDX[a]);
  if (j < i) {
    var lo = 0u; var hi = u32(IDX[2u * n * K + j]);
    while (lo < hi) {
      let mid = (lo + hi) / 2u;
      if (u32(IDX[j * K + mid]) < i) { lo = mid + 1u; } else { hi = mid; }
    }
    IDX[n * K + a] = IDX[first + j] + i32(lo);
    return;
  }
  let p = u32(IDX[first + i]) + k;
  IDX[n * K + a] = i32(p); PL[1u + p] = vec2u(i, j);
  let d = ${c.pbc ? 'mic_hl(POS[j].xyz - POS[i].xyz, XL[j].xyz - XL[i].xyz)' : '(POS[j].xyz - POS[i].xyz) + (XL[j].xyz - XL[i].xyz)'};
  let r = length(d); let u = d / r;
  let xr = r / RC; let y = (RC - r) / RC; let y2 = y * y;
  var cut = 0.0; var dcut = 0.0;
  if (r < RC) { cut = y2 * y * (1.0 + xr * (3.0 + 6.0 * xr)); dcut = -30.0 * xr * xr * y2 / RC; }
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
    de = C * ((s.y * cut * sc + s.x * dcut * sc + s.x * cut * dsc) / r - s.x * cut * sc / (r * r));
  }
  GP[2u * p] = vec4f(cut * INV_NC, rt, 0.0, 0.0); GP[2u * p + 1u] = vec4f(u, 1.0 / r);
  GD[p] = vec4f(dcut * INV_NC, drt, 2.0 * de, erep);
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
@group(0) @binding(1) var<storage, read> IDX: array<i32>;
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
  let n = UD.n; let K = UD.k;
  let i = item(wg, t);
  if (i >= n) { return; }
  var g = vec3f(LRO[i * 8u + 5u], LRO[i * 8u + 6u], LRO[i * 8u + 7u]);
  var e = 0.0;
  ${withVir ? 'var vr = VIR[i];' : ''}
  let cnt = u32(IDX[2u * n * K + i]);
  for (var a = i * K; a < i * K + cnt; a++) {
    let p = u32(IDX[n * K + a]); let f = FP[p];
    g += select(-f.xyz, f.xyz, u32(IDX[a]) < i);
    e += f.w;${withVir ? ' let ur = GP[2u * p + 1u]; vr += 0.5 * dot(f.xyz, ur.xyz) / ur.w;' : ''}
  }
  ${withVir ? 'VIR[i] = vr;' : ''}
  let et = PA[i * 8u + 5u] * HO[i * 4u] + PA[i * 8u + 6u] + e + LRO[i * 8u] + LRO[i * 8u + 1u];
  FE[i] = vec4f(-g, et);
  if (nonfinite(g.x) || nonfinite(g.y) || nonfinite(g.z) || nonfinite(et)) { atomicOr(&ST[1], 4u); }
}
`;
}

// One half of a BAOAB Langevin step (one workgroup), as browser-simulation.mjs takes it in float64:
// 'B' ends step s = ST[2] (the second half kick with F(x_s), none at s = 0; the centre-of-mass
// velocity out; the kinetic energy, plus instantaneous pressure & cell scale when pbc=true),
// 'A' starts step s + 1 (half kick, centre-of-mass velocity out; half drift; friction and noise,
// its centre-of-mass part out; half drift; plus C-rescale isotropic barostat step when NPT is active)
// and sets ST[2] = s + 1.
export function mdWGSL(phase, skin = 0.8, pbc = false) {
  const skinHalf = 0.48 * skin;
  const skinHalf2 = skinHalf ** 2;
  return 'enable subgroups;\n' + DD('MU.zero') + (pbc ? PBC_STRUCT : '') + /* wgsl */ `
struct MD { n: u32, seed: u32, zero: u32, pad: u32, h: f32, decay: f32, ns: f32, inv_m: f32 }
const SKIN_HALF: f32 = ${fl(skinHalf)};
const SKIN_HALF2: f32 = ${fl(skinHalf2)};
@group(0) @binding(0) var<uniform> MU: MD;
@group(0) @binding(1) var<storage, read_write> POS: array<vec4f>;
@group(0) @binding(2) var<storage, read_write> XL: array<vec4f>;
@group(0) @binding(3) var<storage, read_write> V: array<vec4f>;
@group(0) @binding(4) var<storage, read> FE: array<vec4f>;
@group(0) @binding(5) var<storage, read> AM: array<vec4f>;
@group(0) @binding(6) var<storage, read_write> ST: array<atomic<u32>, 8>;
${phase === 'A' ? `@group(0) @binding(7) var<storage, read> POS_REF: array<vec4f>;
@group(0) @binding(8) var<storage, read> XL_REF: array<vec4f>;
${pbc ? '@group(0) @binding(9) var<storage, read_write> PBC: PbcState;' : ''}` : (pbc ? `@group(0) @binding(7) var<storage, read> VIR: array<f32>;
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
  ${phase === 'B' ? /* wgsl */ `let kick = atomicLoad(&ST[2]) > 0u;
  var p = vec4f(0.0);
  for (var i = t; i < n; i += 256u) {
    var v = V[i].xyz;
    if (kick) { v += MU.h * FE[i].xyz * AM[i].x; V[i] = vec4f(v, 0.0); }
    p += vec4f(AM[i].z * v, 0.0);
  }
  let ps = subgroupAdd(p);
  if (lane == 0u) { w_p[sg] = ps; }
  workgroupBarrier();
  var pTot = w_p[0];
  for (var k = 1u; k < 8u; k++) { pTot += w_p[k]; }
  var vcm = vec3f(0.0);
  if (kick) { vcm = pTot.xyz * MU.inv_m; }
  workgroupBarrier();
  var ke = 0.0;${pbc ? ' var vir = 0.0;' : ''}
  for (var i = t; i < n; i += 256u) {
    let v = V[i].xyz - vcm;
    if (kick) { V[i] = vec4f(v, 0.0); }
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
    atomicStore(&ST[4], 0u);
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
    let v = V[i].xyz + MU.h * FE[i].xyz * am.x;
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
    let dr = (x - POS_REF[i].xyz) + (xl - XL_REF[i].xyz);
    ${pbc ? `let maxDr = SKIN_HALF - boxDr;
    if (maxDr <= 0.0 || dot(dr, dr) > maxDr * maxDr) { dirty = true; }` : 'if (dot(dr, dr) > SKIN_HALF2) { dirty = true; }'}
  }
  if (subgroupAny(dirty) && lane == 0u) { atomicStore(&w_dirty, 1u); }
  workgroupBarrier();
  if (t == 0u) {
    atomicStore(&ST[2], s);
    if (atomicLoad(&w_dirty) != 0u) {
      atomicStore(&ST[4], 1u);
      ${pbc ? 'PBC.cur.w = PBC.cur.x + PBC.cur.y;' : ''}
    }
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
@group(0) @binding(6) var<storage, read> XL_REF: array<vec4f>;
@group(0) @binding(7) var<storage, read_write> WORK: array<vec4f>;
@group(0) @binding(8) var<storage, read_write> LSTATE: array<f32>;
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
    let dr = (x - POS_REF[i].xyz) + (xl - XL_REF[i].xyz);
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
