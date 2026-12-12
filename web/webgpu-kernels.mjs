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
    ['be', FE], ['cdeg', d.NH]]) { o[k] = p; p += size; }
  o.total = p;
  return o;
}

// what the post block keeps per atom for its backward
export function saveOffsets(d) {
  const o = { xn: 0, z1: d.F, x2: 2 * d.F, ev1: 3 * d.F, eu: 3 * d.F + d.M, r1: 3 * d.F + d.M + d.NH };
  o.total = (o.r1 + 1 + 3) & ~3;
  return o;
}

function common(d) {
  const moff = [0];
  for (let e = 0; e < d.NH; e++) {
    let m = moff[e];
    while (m < d.M && d.md[m] === e) m++;
    moff.push(m);
  }
  const k = Object.fromEntries(Object.entries(YC).map(([n, v]) => [n, fl(v)]));
  return /* wgsl */ `
enable subgroups;
const F = ${d.F}u; const NH = ${d.NH}u; const G = ${d.G}u; const M = ${d.M}u; const SH = ${d.SH}u;
const PB = ${d.PB}u; const NODES = ${d.nodes}u;
const SP: f32 = ${fl(d.spacing)}; const INV_SP: f32 = ${fl(1 / d.spacing)}; const RC: f32 = ${fl(d.rc)};
var<private> MDA: array<u32, ${d.M}> = array<u32, ${d.M}>(${d.md.map((v) => v + 'u').join(', ')});
var<private> MOFF: array<u32, ${moff.length}> = array<u32, ${moff.length}>(${moff.map((v) => v + 'u').join(', ')});
var<private> YCA: array<u32, ${d.M}> = array<u32, ${d.M}>(${d.yc.map((v) => v + 'u').join(', ')});
struct Dims { n: u32, k: u32, lr: f32, l0: f32 }
@group(0) @binding(0) var<uniform> UD: Dims;
fn atom_id(wg: vec3u) -> u32 { return wg.x + wg.y * 65535u; }
fn sigm(z: f32) -> f32 { return 1.0 / (1.0 + exp(-z)); }

struct D { v: f32, g: vec3f }
fn dm(a: D, b: D) -> D { return D(a.v * b.v, a.v * b.g + b.v * a.g); }
fn ds(a: D, s: f32) -> D { return D(a.v * s, a.g * s); }
fn dsu(a: D, b: D) -> D { return D(a.v - b.v, a.g - b.g); }
fn dcs(a: D, c: f32) -> D { return D(a.v + c, a.g); }

// real spherical harmonics of degrees 1-4 (so3lr/flash/engine.py _ylm_components), gradients in u
fn ylm24(ux: f32, uy: f32, uz: f32) -> array<D, 24> {
  let x = D(ux, vec3f(1.0, 0.0, 0.0)); let y = D(uy, vec3f(0.0, 1.0, 0.0)); let z = D(uz, vec3f(0.0, 0.0, 1.0));
  let xx = dm(x, x); let yy = dm(y, y); let zz = dm(z, z);
  var o: array<D, 24>;
  o[0] = ds(y, ${k.c1});
  o[1] = ds(z, ${k.c1});
  o[2] = ds(x, ${k.c1});
  o[3] = ds(dm(x, y), ${k.a2});
  o[4] = ds(dm(y, z), ${k.a2});
  o[5] = ds(dcs(ds(zz, 3.0), -1.0), ${k.b2});
  o[6] = ds(dm(x, z), ${k.a2});
  o[7] = ds(dsu(xx, yy), ${k.c2});
  o[8] = ds(dm(y, dsu(ds(xx, 3.0), yy)), ${k.d0});
  o[9] = ds(dm(dm(x, y), z), ${k.d1});
  o[10] = ds(dm(y, dcs(ds(zz, 5.0), -1.0)), ${k.d2});
  o[11] = ds(dsu(ds(dm(zz, z), 5.0), ds(z, 3.0)), ${k.d3});
  o[12] = ds(dm(x, dcs(ds(zz, 5.0), -1.0)), ${k.d2});
  o[13] = ds(dm(dsu(xx, yy), z), ${k.d5});
  o[14] = ds(dm(x, dsu(xx, ds(yy, 3.0))), ${k.d0});
  o[15] = ds(dm(dm(x, y), dsu(xx, yy)), ${k.e0});
  o[16] = ds(dm(dm(y, dsu(ds(xx, 3.0), yy)), z), ${k.e1});
  o[17] = ds(dm(dm(x, y), dcs(ds(zz, 7.0), -1.0)), ${k.e2});
  o[18] = ds(dm(y, dsu(ds(dm(zz, z), 7.0), ds(z, 3.0))), ${k.e3});
  o[19] = ds(dcs(dsu(ds(dm(zz, zz), 35.0), ds(zz, 30.0)), 3.0), ${k.e4});
  o[20] = ds(dm(x, dsu(ds(dm(zz, z), 7.0), ds(z, 3.0))), ${k.e3});
  o[21] = ds(dm(dsu(xx, yy), dcs(ds(zz, 7.0), -1.0)), ${k.e6});
  o[22] = ds(dm(dm(x, dsu(xx, ds(yy, 3.0))), z), ${k.e1});
  o[23] = ds(dsu(dm(xx, dsu(xx, ds(yy, 3.0))), dm(yy, dsu(ds(xx, 3.0), yy))), ${k.e8});
  return o;
}
fn vm(a: f32, b: f32) -> f32 { return a * b; }
fn vs(a: f32, s: f32) -> f32 { return a * s; }
fn vsu(a: f32, b: f32) -> f32 { return a - b; }
fn vcs(a: f32, c: f32) -> f32 { return a + c; }
// the same harmonics' values alone
fn ylm24v(ux: f32, uy: f32, uz: f32) -> array<f32, 24> {
  let x = ux; let y = uy; let z = uz;
  let xx = vm(x, x); let yy = vm(y, y); let zz = vm(z, z);
  var o: array<f32, 24>;
  o[0] = vs(y, ${k.c1});
  o[1] = vs(z, ${k.c1});
  o[2] = vs(x, ${k.c1});
  o[3] = vs(vm(x, y), ${k.a2});
  o[4] = vs(vm(y, z), ${k.a2});
  o[5] = vs(vcs(vs(zz, 3.0), -1.0), ${k.b2});
  o[6] = vs(vm(x, z), ${k.a2});
  o[7] = vs(vsu(xx, yy), ${k.c2});
  o[8] = vs(vm(y, vsu(vs(xx, 3.0), yy)), ${k.d0});
  o[9] = vs(vm(vm(x, y), z), ${k.d1});
  o[10] = vs(vm(y, vcs(vs(zz, 5.0), -1.0)), ${k.d2});
  o[11] = vs(vsu(vs(vm(zz, z), 5.0), vs(z, 3.0)), ${k.d3});
  o[12] = vs(vm(x, vcs(vs(zz, 5.0), -1.0)), ${k.d2});
  o[13] = vs(vm(vsu(xx, yy), z), ${k.d5});
  o[14] = vs(vm(x, vsu(xx, vs(yy, 3.0))), ${k.d0});
  o[15] = vs(vm(vm(x, y), vsu(xx, yy)), ${k.e0});
  o[16] = vs(vm(vm(y, vsu(vs(xx, 3.0), yy)), z), ${k.e1});
  o[17] = vs(vm(vm(x, y), vcs(vs(zz, 7.0), -1.0)), ${k.e2});
  o[18] = vs(vm(y, vsu(vs(vm(zz, z), 7.0), vs(z, 3.0))), ${k.e3});
  o[19] = vs(vcs(vsu(vs(vm(zz, zz), 35.0), vs(zz, 30.0)), 3.0), ${k.e4});
  o[20] = vs(vm(x, vsu(vs(vm(zz, z), 7.0), vs(z, 3.0))), ${k.e3});
  o[21] = vs(vm(vsu(xx, yy), vcs(vs(zz, 7.0), -1.0)), ${k.e6});
  o[22] = vs(vm(vm(x, vsu(xx, vs(yy, 3.0))), z), ${k.e1});
  o[23] = vs(vsu(vm(xx, vsu(xx, vs(yy, 3.0))), vm(yy, vsu(vs(xx, 3.0), yy))), ${k.e8});
  return o;
}
`;
}

// the sum over the workgroup's F threads (every thread gets it); call in uniform control flow. V: f32,
// or a vector of one value per atom (the post blocks' tiles)
const WSUMV = (V) => /* wgsl */ `
var<workgroup> w_red: array<${V}, F>;
fn wsum(v: ${V}, t: u32) -> ${V} {
  w_red[t] = v;
  workgroupBarrier();
  for (var s = F / 2u; s > 0u; s = s >> 1u) {
    if (t < s) { w_red[t] += w_red[t + s]; }
    workgroupBarrier();
  }
  let r = w_red[0];
  workgroupBarrier();
  return r;
}
`;
const WSUM = WSUMV('f32');

const ATTN_COMMON = (d) => {
  const o = attnOffsets(d);
  return /* wgsl */ `
const OWA1 = ${o.wa1}u; const OBA1 = ${o.ba1}u; const OWB1 = ${o.wb1}u; const OBB1 = ${o.bb1}u;
const OWA2 = ${o.wa2}u; const OBA2 = ${o.ba2}u; const OWB2 = ${o.wb2}u; const OBB2 = ${o.bb2}u;
const OWBT1 = ${o.wbt1}u; const OWBT2 = ${o.wbt2}u;
const OCDEG = ${o.cdeg}u;
// with d.store the layer's table buffer also keeps, after the table, each slot's two filters without
// their radial parts (the forward writes them, the backward reads them): [N K 2F] from FWO
const FWO = NODES * 4u * F;
// both filters' radial tables (cubic Hermite, [NODES, 4, F]: w1, dw1, w2, dw2) at rt for feature f:
// (w1, w2, dw1/drt, dw2/drt)
fn radial(rt: f32, f: u32) -> vec4f {
  let tt = rt * INV_SP;
  let i0 = u32(clamp(floor(tt), 0.0, f32(NODES - 2u)));
  let u = tt - f32(i0);
  let b0 = i0 * 4u * F + f; let b1 = b0 + 4u * F;
  let u2 = u * u; let u3 = u2 * u;
  let h00 = 2.0 * u3 - 3.0 * u2 + 1.0; let h01 = 3.0 * u2 - 2.0 * u3;
  let h10 = u3 - 2.0 * u2 + u; let h11 = u3 - u2;
  let g0 = (6.0 * u2 - 6.0 * u) * INV_SP; let g10 = 3.0 * u2 - 4.0 * u + 1.0; let g11 = 3.0 * u2 - 2.0 * u;
  let f10 = TAB[b0]; let d10 = TAB[b0 + F]; let f20 = TAB[b0 + 2u * F]; let d20 = TAB[b0 + 3u * F];
  let f11 = TAB[b1]; let d11 = TAB[b1 + F]; let f21 = TAB[b1 + 2u * F]; let d21 = TAB[b1 + 3u * F];
  return vec4f(h00 * f10 + h01 * f11 + SP * (h10 * d10 + h11 * d11),
               h00 * f20 + h01 * f21 + SP * (h10 * d20 + h11 * d21),
               g0 * (f10 - f11) + g10 * d10 + g11 * d11,
               g0 * (f20 - f21) + g10 * d20 + g11 * d21);
}
`;
};

// slot meta, ev differences and harmonics of PB slots from base (workgroup memory)
function stage1() {
  return /* wgsl */ `
    if (t < PB) {
      let k = base + t; let a = i * K + k; let ok = k < cnt;
      w_j[t] = select(i, u32(IDX[a]), ok);
      w_ce[t] = select(0.0, P[a * 5u], ok);
      w_rt[t] = select(RC, P[a * 5u + 1u], ok);
    }
    for (var idx = t; idx < PB * M; idx += F) {
      let q = idx / M; let m = idx % M; let k = base + q; let a = i * K + k;
      var dv = 0.0;
      if (k < cnt) { dv = EV[u32(IDX[a]) * M + m] - w_evi[m]; }
      w_diff[idx] = dv;
    }
    if (t >= F - PB) {
      let q = t - (F - PB); let a = i * K + base + q;
      if (base + q < cnt) {
        let Y = ylm24v(P[a * 5u + 2u], P[a * 5u + 3u], P[a * 5u + 4u]);
        for (var m = 0u; m < M; m++) { w_y[q * M + m] = Y[YCA[m]]; }
      } else { for (var m = 0u; m < M; m++) { w_y[q * M + m] = 0.0; } }
    }
    workgroupBarrier();`;
}


// IDX = nbr [N K] | rev [N K] | cnt [N];  P = ce rt ux uy uz per slot;  X = q1 k1 v1 q2 k2 per atom
// O = mx [N F] | mev [N M]
export function attnFwdWGSL(d) {
  const q4s = [...Array(d.PB / 4).keys()];
  return common(d) + ATTN_COMMON(d) + /* wgsl */ `
@group(0) @binding(1) var<storage, read> W: array<f32>;
@group(0) @binding(2) var<storage, ${d.store ? 'read_write' : 'read'}> TAB: array<f32>;
@group(0) @binding(3) var<storage, read> IDX: array<i32>;
@group(0) @binding(4) var<storage, read> P: array<f32>;
@group(0) @binding(5) var<storage, read> X: array<f32>;
@group(0) @binding(6) var<storage, read> EV: array<f32>;
@group(0) @binding(7) var<storage, read_write> O: array<f32>;

var<workgroup> w_evi: array<f32, M>;
var<workgroup> w_j: array<u32, PB>;
var<workgroup> w_ce: array<f32, PB>;
var<workgroup> w_rt: array<f32, PB>;
var<workgroup> w_diff: array<f32, ${d.PB * d.M}>;
var<workgroup> w_y: array<f32, ${d.PB * d.M}>;
var<workgroup> w_c: array<f32, ${d.PB * d.NH}>;
var<workgroup> w_hv: array<vec4f, ${d.PB * 2 * d.SH / 4}>;   // [filter][s][slot / 4]
var<workgroup> w_a2: array<f32, ${d.PB * d.NH}>;
var<workgroup> w_cnt: u32;
const PB4 = ${d.PB / 4}u;

@compute @workgroup_size(${d.F})
fn main(@builtin(workgroup_id) wg: vec3u, @builtin(local_invocation_index) t: u32) {
  let i = atom_id(wg);
  let N = UD.n; let K = UD.k;
  if (i >= N) { return; }
  let f = t; let h = t / G;
  let q1f = X[(i * 5u + 0u) * F + f]; let q2f = X[(i * 5u + 3u) * F + f];
  let bb1f = W[OBB1 + f]; let bb2f = W[OBB2 + f];
  if (t < M) { w_evi[t] = EV[i * M + t]; }
  if (t == 0u) { w_cnt = u32(IDX[2u * N * K + i]); }
  let cnt = workgroupUniformLoad(&w_cnt);
  var mx = 0.0; var mev = 0.0;
  for (var base = 0u; base < cnt; base += PB) {${stage1()}
    if (t < PB * NH) {
      let q = t / NH; let e = t % NH; var s = 0.0;
      for (var m = MOFF[e]; m < MOFF[e + 1u]; m++) { let dd = w_diff[q * M + m]; s += dd * dd; }
      w_c[t] = s * W[OCDEG + e];
    }
    workgroupBarrier();
    // the filters' hidden layers, four slots per vector
    for (var idx = t; idx < 2u * SH * PB4; idx += F) {
      let cs = idx / PB4; let q0 = 4u * (idx % PB4); let c = cs / SH; let s = cs % SH;
      let owa = select(OWA1, OWA2, c == 1u); let oba = select(OBA1, OBA2, c == 1u);
      var z = vec4f(W[oba + s]);
      for (var e = 0u; e < NH; e++) {
        z += vec4f(w_c[q0 * NH + e], w_c[(q0 + 1u) * NH + e], w_c[(q0 + 2u) * NH + e], w_c[(q0 + 3u) * NH + e]) * W[owa + e * SH + s];
      }
      w_hv[idx] = z / (1.0 + exp(-z));
    }
    workgroupBarrier();
    // feature f of both filters for all PB slots: four multiply-adds per workgroup read; the weights
    // come from memory (cached), so that the accumulators fit in registers
    ${q4s.map((k) => `var w1_${k} = vec4f(bb1f); var w2_${k} = vec4f(bb2f);`).join(' ')}
    for (var s = 0u; s < SH; s++) {
      let wa = W[OWB1 + s * F + f]; let wb = W[OWB2 + s * F + f];
      ${q4s.map((k) => `w1_${k} += w_hv[s * PB4 + ${k}u] * wa; w2_${k} += w_hv[(SH + s) * PB4 + ${k}u] * wb;`).join('\n      ')}
    }
    for (var q = 0u; q < PB; q++) {
      if (base + q < cnt) {
        let j = w_j[q]; let ce = w_ce[q];
        let rad = radial(w_rt[q], f);
        let w1p = ${d.PB === 4 ? 'w1_0' : 'select(w1_0, w1_1, q >= 4u)'}[q & 3u];
        let w2p = ${d.PB === 4 ? 'w2_0' : 'select(w2_0, w2_1, q >= 4u)'}[q & 3u];${d.store ? `
        let fa = FWO + (i * K + base + q) * 2u * F; TAB[fa + f] = w1p; TAB[fa + F + f] = w2p;` : ''}
        let w1 = w1p + rad.x; let w2 = w2p + rad.y;
        let k1j = X[(j * 5u + 1u) * F + f]; let v1j = X[(j * 5u + 2u) * F + f]; let k2j = X[(j * 5u + 4u) * F + f];
        let s1 = subgroupAdd(q1f * w1 * k1j);
        let s2 = subgroupAdd(q2f * w2 * k2j);
        mx += ce * s1 * v1j;
        if ((t % G) == 0u) { w_a2[q * NH + h] = ce * s2; }
      } else if ((t % G) == 0u) { w_a2[q * NH + h] = 0.0; }
    }
    workgroupBarrier();
    if (t < M) {
      let e = MDA[t];
      for (var q = 0u; q < PB; q++) { mev += w_a2[q * NH + e] * w_y[q * M + t]; }
    }
    workgroupBarrier();
  }
  O[i * F + f] = mx;
  if (t < M) { O[N * F + i * M + t] = mev; }
}
`;
}

// GI = gmx [N F] | gmev [N M];  GX = gq1 gk1 gv1 gq2 gk2 [N 5F];  GEV [N M];
// SGA (added to): gce grt and the cotangents of the M harmonics per slot (stride 2 + M)
export function attnBwdWGSL(d) {
  // the harmonics' parity per column: Y(-u) = (-1)^l Y(u) (components 0-2: l = 1, 3-7: 2, 8-14: 3, 15-23: 4)
  const deg = (c) => (c < 3 ? 1 : c < 8 ? 2 : c < 15 ? 3 : 4);
  const par = d.yc.map((c) => (deg(c) % 2 ? '-1.0' : '1.0'));
  const q4s = [...Array(d.PB / 4).keys()];
  const pick = (v) => (d.PB === 4 ? `${v}_0` : `select(${v}_0, ${v}_1, q >= 4u)`);
  return common(d) + ATTN_COMMON(d) + /* wgsl */ `
const PB4 = ${d.PB / 4}u;
// the threads that form the harmonic score cotangents: the subgroups after the PB x NH that form w_c
const OGA = ${Math.ceil((d.PB * d.NH) / 32) * 32}u;
var<private> PAR: array<f32, ${d.M}> = array<f32, ${d.M}>(${par.join(', ')});
const SGS = ${d.M + 2}u;
@group(0) @binding(1) var<storage, read> W: array<f32>;
@group(0) @binding(2) var<storage, read> TAB: array<f32>;
@group(0) @binding(3) var<storage, read> IDX: array<i32>;
@group(0) @binding(4) var<storage, read> P: array<f32>;
@group(0) @binding(5) var<storage, read> X: array<f32>;
@group(0) @binding(6) var<storage, read> EV: array<f32>;
@group(0) @binding(7) var<storage, read> GI: array<f32>;
@group(0) @binding(8) var<storage, read_write> GX: array<f32>;
@group(0) @binding(9) var<storage, read_write> GEV: array<f32>;
@group(0) @binding(10) var<storage, read_write> SG: array<f32>;

var<workgroup> w_evi: array<f32, M>;
var<workgroup> w_gmevi: array<f32, M>;
var<workgroup> w_j: array<u32, PB>;
var<workgroup> w_ce: array<f32, PB>;
var<workgroup> w_rt: array<f32, PB>;
var<workgroup> w_diff: array<f32, ${d.PB * d.M}>;
var<workgroup> w_y: array<f32, ${d.PB * d.M}>;
var<workgroup> w_c: array<f32, ${d.PB * d.NH}>;
var<workgroup> w_ga2: array<vec2f, ${d.PB * d.NH}>;   // (own, partner) harmonic score cotangents
// [filter][s][slot / 4], as the forward: the hidden units' values (without stored filters, read before
// the slots), then their cotangents (written after the pull: one array, so that blocks of eight slots
// fit 32 KB with Tauri L)
var<workgroup> w_hv: array<vec4f, ${d.PB * 2 * d.SH / 4}>;
var<workgroup> w_zv: array<vec4f, ${d.PB * 2 * d.SH / 4}>;
var<workgroup> w_gwv: array<vec4f, ${d.PB * 2 * d.F / 4}>;    // [2F][slot / 4]
var<workgroup> w_hd: array<vec4f, ${d.PB * d.NH}>;     // per slot and head: grt part, gce part, ce s2o
var<workgroup> w_gc: array<f32, ${d.PB * d.NH}>;
var<workgroup> w_cnt: u32;

@compute @workgroup_size(${d.F})
fn main(@builtin(workgroup_id) wg: vec3u, @builtin(local_invocation_index) t: u32) {
  let i = atom_id(wg);
  let N = UD.n; let K = UD.k;
  if (i >= N) { return; }
  let f = t; let h = t / G;
  let q1i = X[(i * 5u + 0u) * F + f]; let k1i = X[(i * 5u + 1u) * F + f]; let v1i = X[(i * 5u + 2u) * F + f];
  let q2i = X[(i * 5u + 3u) * F + f]; let k2i = X[(i * 5u + 4u) * F + f];
  let gmxi = GI[i * F + f];
  let bb1f = W[OBB1 + f]; let bb2f = W[OBB2 + f];
  // the pull through the filters' second layers: thread t takes filter tc, hidden unit ts, half th of F
  let tc = t / (2u * SH); let ts = (t % (2u * SH)) / 2u; let th = t % 2u;
  let owbt = select(OWBT1, OWBT2, tc == 1u) + th * (F / 2u) * SH + ts;
  if (t < M) { w_evi[t] = EV[i * M + t]; w_gmevi[t] = GI[N * F + i * M + t]; }
  if (t == 0u) { w_cnt = u32(IDX[2u * N * K + i]); }
  let cnt = workgroupUniformLoad(&w_cnt);
  var gq1 = 0.0; var gk1 = 0.0; var gv1 = 0.0; var gq2 = 0.0; var gk2 = 0.0; var gev = 0.0;
  for (var base = 0u; base < cnt; base += PB) {${stage1()}
    if (t < PB * NH) {
      let q = t / NH; let e = t % NH; var s = 0.0;
      for (var m = MOFF[e]; m < MOFF[e + 1u]; m++) { let dd = w_diff[q * M + m]; s += dd * dd; }
      w_c[t] = s * W[OCDEG + e];
    } else if (t >= OGA && t < OGA + PB * NH) {
      // the harmonic score cotangents of this slot (own: gmev_i . Y(u)) and of the partner's (gmev_p . Y(-u))
      let q = (t - OGA) / NH; let e = (t - OGA) % NH; let k = base + q;
      var go = 0.0; var gp = 0.0;
      if (k < cnt) {
        let p = w_j[q];
        for (var m = MOFF[e]; m < MOFF[e + 1u]; m++) {
          let y = w_y[q * M + m];
          go += w_gmevi[m] * y; gp += GI[N * F + p * M + m] * PAR[m] * y;
        }
      }
      w_ga2[q * NH + e] = vec2f(go, gp);
    }
    workgroupBarrier();
    for (var idx = t; idx < 2u * SH * PB4; idx += F) {
      let cs = idx / PB4; let q0 = 4u * (idx % PB4); let c = cs / SH; let s = cs % SH;
      let owa = select(OWA1, OWA2, c == 1u); let oba = select(OBA1, OBA2, c == 1u);
      var z = vec4f(W[oba + s]);
      for (var e = 0u; e < NH; e++) {
        z += vec4f(w_c[q0 * NH + e], w_c[(q0 + 1u) * NH + e], w_c[(q0 + 2u) * NH + e], w_c[(q0 + 3u) * NH + e]) * W[owa + e * SH + s];
      }
      w_zv[idx] = z;${d.store ? '' : ' w_hv[idx] = z / (1.0 + exp(-z));'}
    }
    workgroupBarrier();${d.store ? '' : `
    ${q4s.map((k) => `var w1_${k} = vec4f(bb1f); var w2_${k} = vec4f(bb2f);`).join(' ')}
    for (var s = 0u; s < SH; s++) {
      let wa = W[OWB1 + s * F + f]; let wb = W[OWB2 + s * F + f];
      ${q4s.map((k) => `w1_${k} += w_hv[s * PB4 + ${k}u] * wa; w2_${k} += w_hv[(SH + s) * PB4 + ${k}u] * wb;`).join('\n      ')}
    }`}
    for (var q = 0u; q < PB; q++) {
      if (base + q < cnt) {
        let p = w_j[q]; let ce = w_ce[q];
        let rad = radial(w_rt[q], f);
        ${d.store ? `let fa = FWO + (i * K + base + q) * 2u * F;
        let w1 = TAB[fa + f] + rad.x; let w2 = TAB[fa + F + f] + rad.y;` : `let w1 = ${pick('w1')}[q & 3u] + rad.x; let w2 = ${pick('w2')}[q & 3u] + rad.y;`}
        let q1p = X[(p * 5u + 0u) * F + f]; let k1p = X[(p * 5u + 1u) * F + f]; let v1p = X[(p * 5u + 2u) * F + f];
        let q2p = X[(p * 5u + 3u) * F + f]; let k2p = X[(p * 5u + 4u) * F + f];
        let gmxp = GI[p * F + f];
        let s1o = subgroupAdd(q1i * w1 * k1p); let s2o = subgroupAdd(q2i * w2 * k2p);
        let s1p = subgroupAdd(q1p * w1 * k1i);
        let ga1o = subgroupAdd(gmxi * v1p); let ga1p = subgroupAdd(gmxp * v1i);
        let ga2 = w_ga2[q * NH + h];
        let go1 = ce * ga1o; let go2 = ce * ga2.x; let gp1 = ce * ga1p; let gp2 = ce * ga2.y;
        gq1 += go1 * w1 * k1p; gq2 += go2 * w2 * k2p;
        gk1 += gp1 * q1p * w1; gk2 += gp2 * q2p * w2;
        gv1 += ce * s1p * gmxp;
        let gwo1 = go1 * q1i * k1p; let gwo2 = go2 * q2i * k2p;
        w_gwv[f * PB4 + q / 4u][q & 3u] = gwo1 + gp1 * q1p * k1i;
        w_gwv[(F + f) * PB4 + q / 4u][q & 3u] = gwo2 + gp2 * q2p * k2i;
        let gr = subgroupAdd(gwo1 * rad.z + gwo2 * rad.w);
        if ((t % G) == 0u) { w_hd[q * NH + h] = vec4f(gr, ga1o * s1o + ga2.x * s2o, ce * s2o, 0.0); }
      } else {
        w_gwv[f * PB4 + q / 4u][q & 3u] = 0.0; w_gwv[(F + f) * PB4 + q / 4u][q & 3u] = 0.0;
        if ((t % G) == 0u) { w_hd[q * NH + h] = vec4f(0.0); }
      }
    }
    workgroupBarrier();
    ${q4s.map((k) => `var acc_${k} = vec4f(0.0);`).join(' ')}
    for (var ff = 0u; ff < F / 2u; ff++) {
      let wv = W[owbt + ff * SH];
      let fo = tc * F + th * (F / 2u) + ff;
      ${q4s.map((k) => `acc_${k} += w_gwv[fo * PB4 + ${k}u] * wv;`).join(' ')}
    }
    ${q4s.map((k) => `{
      let tot = acc_${k} + subgroupShuffleXor(acc_${k}, 1u);
      if (th == 0u) {
        let zi = (tc * SH + ts) * PB4 + ${k}u;
        let z = w_zv[zi]; let sg = 1.0 / (1.0 + exp(-z));
        w_hv[zi] = tot * sg * (1.0 + z * (1.0 - sg));
      }
    }`).join('\n    ')}
    workgroupBarrier();
    if (t < NH * PB4) {
      let e = t / PB4; let k = t % PB4; var s = vec4f(0.0);
      for (var u = 0u; u < SH; u++) {
        s += w_hv[u * PB4 + k] * W[OWA1 + e * SH + u] + w_hv[(SH + u) * PB4 + k] * W[OWA2 + e * SH + u];
      }
      for (var c = 0u; c < 4u; c++) { w_gc[(4u * k + c) * NH + e] = s[c]; }
    } else if (t >= 64u && t < 64u + PB) {
      // this slot's own geometry cotangents, added to the other layers': gce and grt
      let q = t - 64u; let k = base + q;
      if (k < cnt) {
        let a = i * K + k;
        var grt = 0.0; var gce = 0.0;
        for (var e = 0u; e < NH; e++) { let hd = w_hd[q * NH + e]; grt += hd.x; gce += hd.y; }
        SG[a * SGS] += gce; SG[a * SGS + 1u] += grt;
      }
    }
    workgroupBarrier();
    // and the cotangents of its harmonics' values (harmonicsWGSL takes them to u)
    for (var idx = t; idx < PB * M; idx += F) {
      let q = idx / M; let m = idx % M;
      if (base + q < cnt) { SG[(i * K + base + q) * SGS + 2u + m] += w_hd[q * NH + MDA[m]].z * w_gmevi[m]; }
    }
    if (t < M) {
      let e = MDA[t]; let cd = -2.0 * W[OCDEG + e];
      for (var q = 0u; q < PB; q++) { gev += cd * w_diff[q * M + t] * w_gc[q * NH + e]; }
    }
    workgroupBarrier();
  }
  GX[(i * 5u + 0u) * F + f] = gq1; GX[(i * 5u + 1u) * F + f] = gk1; GX[(i * 5u + 2u) * F + f] = gv1;
  GX[(i * 5u + 3u) * F + f] = gq2; GX[(i * 5u + 4u) * F + f] = gk2;
  if (t < M) { GEV[i * M + t] = gev; }
}
`;
}

// Layer 0's attention. Its equivariant features are zero, so its spherical filters see zero and are
// a constant per feature, which webgpu-force.mjs folds into the radial table: the filters are the
// table's alone (no hidden layer, nothing stored for the backward). Its projections X are made per
// element on the host, and nothing reads its feature cotangents: the backward forms only the
// geometry's (gce grt and the harmonics' cotangents, added to SG) from this atom's own messages.
export function attn0FwdWGSL(d) {
  return common(d) + ATTN_COMMON(d) + /* wgsl */ `
@group(0) @binding(1) var<storage, read> TAB: array<f32>;
@group(0) @binding(2) var<storage, read> IDX: array<i32>;
@group(0) @binding(3) var<storage, read> P: array<f32>;
@group(0) @binding(4) var<storage, read> X: array<f32>;
@group(0) @binding(5) var<storage, read_write> O: array<f32>;

var<workgroup> w_j: array<u32, PB>;
var<workgroup> w_ce: array<f32, PB>;
var<workgroup> w_rt: array<f32, PB>;
var<workgroup> w_y: array<f32, ${d.PB * d.M}>;
var<workgroup> w_a2: array<f32, ${d.PB * d.NH}>;
var<workgroup> w_cnt: u32;

@compute @workgroup_size(${d.F})
fn main(@builtin(workgroup_id) wg: vec3u, @builtin(local_invocation_index) t: u32) {
  let i = atom_id(wg);
  let N = UD.n; let K = UD.k;
  if (i >= N) { return; }
  let f = t; let h = t / G;
  let q1f = X[(i * 5u + 0u) * F + f]; let q2f = X[(i * 5u + 3u) * F + f];
  if (t == 0u) { w_cnt = u32(IDX[2u * N * K + i]); }
  let cnt = workgroupUniformLoad(&w_cnt);
  var mx = 0.0; var mev = 0.0;
  for (var base = 0u; base < cnt; base += PB) {
    if (t < PB) {
      let k = base + t; let a = i * K + k; let ok = k < cnt;
      w_j[t] = select(i, u32(IDX[a]), ok);
      w_ce[t] = select(0.0, P[a * 5u], ok);
      w_rt[t] = select(RC, P[a * 5u + 1u], ok);
    }
    if (t >= F - PB) {
      let q = t - (F - PB); let a = i * K + base + q;
      if (base + q < cnt) {
        let Y = ylm24v(P[a * 5u + 2u], P[a * 5u + 3u], P[a * 5u + 4u]);
        for (var m = 0u; m < M; m++) { w_y[q * M + m] = Y[YCA[m]]; }
      } else { for (var m = 0u; m < M; m++) { w_y[q * M + m] = 0.0; } }
    }
    workgroupBarrier();
    for (var q = 0u; q < PB; q++) {
      if (base + q < cnt) {
        let j = w_j[q]; let ce = w_ce[q];
        let rad = radial(w_rt[q], f);
        let k1j = X[(j * 5u + 1u) * F + f]; let v1j = X[(j * 5u + 2u) * F + f]; let k2j = X[(j * 5u + 4u) * F + f];
        let s1 = subgroupAdd(q1f * rad.x * k1j);
        let s2 = subgroupAdd(q2f * rad.y * k2j);
        mx += ce * s1 * v1j;
        if ((t % G) == 0u) { w_a2[q * NH + h] = ce * s2; }
      } else if ((t % G) == 0u) { w_a2[q * NH + h] = 0.0; }
    }
    workgroupBarrier();
    if (t < M) {
      let e = MDA[t];
      for (var q = 0u; q < PB; q++) { mev += w_a2[q * NH + e] * w_y[q * M + t]; }
    }
    workgroupBarrier();
  }
  O[i * F + f] = mx;
  if (t < M) { O[N * F + i * M + t] = mev; }
}
`;
}

// GI = gmx [N F] | gmev [N M]; SG (added to): gce grt and the harmonics' cotangents per slot
export function attn0BwdWGSL(d) {
  return common(d) + ATTN_COMMON(d) + /* wgsl */ `
const SGS = ${d.M + 2}u;
@group(0) @binding(1) var<storage, read> TAB: array<f32>;
@group(0) @binding(2) var<storage, read> IDX: array<i32>;
@group(0) @binding(3) var<storage, read> P: array<f32>;
@group(0) @binding(4) var<storage, read> X: array<f32>;
@group(0) @binding(5) var<storage, read> GI: array<f32>;
@group(0) @binding(6) var<storage, read_write> SG: array<f32>;

var<workgroup> w_gmevi: array<f32, M>;
var<workgroup> w_j: array<u32, PB>;
var<workgroup> w_ce: array<f32, PB>;
var<workgroup> w_rt: array<f32, PB>;
var<workgroup> w_ga2: array<f32, ${d.PB * d.NH}>;   // the harmonic score cotangents, gmev_i . Y(u) per head
var<workgroup> w_hd: array<vec4f, ${d.PB * d.NH}>;   // per slot and head: grt part, gce part, ce s2
var<workgroup> w_cnt: u32;

@compute @workgroup_size(${d.F})
fn main(@builtin(workgroup_id) wg: vec3u, @builtin(local_invocation_index) t: u32) {
  let i = atom_id(wg);
  let N = UD.n; let K = UD.k;
  if (i >= N) { return; }
  let f = t; let h = t / G;
  let q1i = X[(i * 5u + 0u) * F + f]; let q2i = X[(i * 5u + 3u) * F + f];
  let gmxi = GI[i * F + f];
  if (t < M) { w_gmevi[t] = GI[N * F + i * M + t]; }
  if (t == 0u) { w_cnt = u32(IDX[2u * N * K + i]); }
  let cnt = workgroupUniformLoad(&w_cnt);
  for (var base = 0u; base < cnt; base += PB) {
    if (t < PB) {
      let k = base + t; let a = i * K + k; let ok = k < cnt;
      w_j[t] = select(i, u32(IDX[a]), ok);
      w_ce[t] = select(0.0, P[a * 5u], ok);
      w_rt[t] = select(RC, P[a * 5u + 1u], ok);
    }
    if (t >= F - PB) {
      let q = t - (F - PB); let a = i * K + base + q;
      if (base + q < cnt) {
        let Y = ylm24v(P[a * 5u + 2u], P[a * 5u + 3u], P[a * 5u + 4u]);
        for (var e = 0u; e < NH; e++) {
          var go = 0.0;
          for (var m = MOFF[e]; m < MOFF[e + 1u]; m++) { go += w_gmevi[m] * Y[YCA[m]]; }
          w_ga2[q * NH + e] = go;
        }
      } else { for (var e = 0u; e < NH; e++) { w_ga2[q * NH + e] = 0.0; } }
    }
    workgroupBarrier();
    for (var q = 0u; q < PB; q++) {
      if (base + q < cnt) {
        let p = w_j[q]; let ce = w_ce[q];
        let rad = radial(w_rt[q], f);
        let k1p = X[(p * 5u + 1u) * F + f]; let v1p = X[(p * 5u + 2u) * F + f]; let k2p = X[(p * 5u + 4u) * F + f];
        let s1o = subgroupAdd(q1i * rad.x * k1p); let s2o = subgroupAdd(q2i * rad.y * k2p);
        let ga1o = subgroupAdd(gmxi * v1p);
        let ga2 = w_ga2[q * NH + h];
        let gr = subgroupAdd(ce * (ga1o * q1i * k1p * rad.z + ga2 * q2i * k2p * rad.w));
        if ((t % G) == 0u) { w_hd[q * NH + h] = vec4f(gr, ga1o * s1o + ga2 * s2o, ce * s2o, 0.0); }
      } else if ((t % G) == 0u) { w_hd[q * NH + h] = vec4f(0.0); }
    }
    workgroupBarrier();
    if (t < PB) {
      let k = base + t;
      if (k < cnt) {
        let a = i * K + k;
        var grt = 0.0; var gce = 0.0;
        for (var e = 0u; e < NH; e++) { let hd = w_hd[t * NH + e]; grt += hd.x; gce += hd.y; }
        SG[a * SGS] += gce; SG[a * SGS + 1u] += grt;
      }
    }
    for (var idx = t; idx < PB * M; idx += F) {
      let q = idx / M; let m = idx % M;
      if (base + q < cnt) { SG[(i * K + base + q) * SGS + 2u + m] += w_hd[q * NH + MDA[m]].z * w_gmevi[m]; }
    }
    // (no barrier: the next block writes w_hd only after its first)
  }
}
`;
}

// Layer 0 by element pairs. Its projections are per element and its filters its radial table's, so
// per head the score of a pair is a function of the distance for each pair of elements: s1(rt) =
// sum over the head's features of q1(zi) k1(zj) w1(rt), s2 likewise with q2 k2 w2. PT holds them at the
// table's nodes, [zi zj][node][head] two vec4s: (s1, s1(next) - s1, s2, s2(next) - s2) and (ds1/drt,
// ds2/drt), made per system (pairTablesWGSL). The difference to the next node is summed from the
// features' differences: taken from two separately rounded sums it would lose to rounding what the
// Hermite derivative then divides by the node spacing.
// The kernels then work per slot and head: a block is F / NH = 32 slots, one thread per slot and
// head. Layer 0's uniform carries the number of elements (as lr); EL per atom: zi NT, zi.
const PAIR_COMMON = /* wgsl */ `
const B0 = F / NH;
// a pair's scores at rt for head h of element pair pz: (s1, s2, ds1/drt, ds2/drt) (cubic Hermite)
fn pairT(pz: u32, rt: f32, h: u32) -> vec4f {
  let tt = rt * INV_SP;
  let i0 = u32(clamp(floor(tt), 0.0, f32(NODES - 2u)));
  let u = tt - f32(i0);
  let u2 = u * u; let u3 = u2 * u;
  let h00 = 2.0 * u3 - 3.0 * u2 + 1.0; let h01 = 3.0 * u2 - 2.0 * u3;
  let h10 = u3 - 2.0 * u2 + u; let h11 = u3 - u2;
  let g0 = (6.0 * u2 - 6.0 * u) * INV_SP; let g10 = 3.0 * u2 - 4.0 * u + 1.0; let g11 = 3.0 * u2 - 2.0 * u;
  let o = 2u * ((pz * NODES + i0) * NH + h);
  let a = PT[o]; let d0 = PT[o + 1u]; let d1 = PT[o + 2u * NH + 1u];
  return vec4f(a.x + h01 * a.y + SP * (h10 * d0.x + h11 * d1.x),
               a.z + h01 * a.w + SP * (h10 * d0.y + h11 * d1.y),
               -g0 * a.y + g10 * d0.x + g11 * d1.x,
               -g0 * a.w + g10 * d0.y + g11 * d1.y);
}
`;

// the pair tables from layer 0's radial table (TAB [NODES 4 F]) and the per-element projections
// (XE [NT 5F]: q1 k1 v1 q2 k2); one workgroup per node and element pair
export function pairTablesWGSL(d) {
  return common(d) + /* wgsl */ `
@group(0) @binding(1) var<storage, read> TAB: array<f32>;
@group(0) @binding(2) var<storage, read> XE: array<f32>;
@group(0) @binding(3) var<storage, read_write> PT: array<vec4f>;
@compute @workgroup_size(${d.F})
fn main(@builtin(workgroup_id) wg: vec3u, @builtin(local_invocation_index) t: u32) {
  let nt = u32(UD.lr);
  let s = wg.x; let pz = wg.y; let zi = pz / nt; let zj = pz % nt;
  let f = t; let h = t / G; let b = s * 4u * F; let bn = min(s + 1u, NODES - 1u) * 4u * F;
  let qk1 = XE[(zi * 5u + 0u) * F + f] * XE[(zj * 5u + 1u) * F + f];
  let qk2 = XE[(zi * 5u + 3u) * F + f] * XE[(zj * 5u + 4u) * F + f];
  let v1 = subgroupAdd(qk1 * TAB[b + f]); let d1 = subgroupAdd(qk1 * TAB[b + F + f]);
  let v2 = subgroupAdd(qk2 * TAB[b + 2u * F + f]); let d2 = subgroupAdd(qk2 * TAB[b + 3u * F + f]);
  let n1 = subgroupAdd(qk1 * (TAB[bn + f] - TAB[b + f]));
  let n2 = subgroupAdd(qk2 * (TAB[bn + 2u * F + f] - TAB[b + 2u * F + f]));
  if ((t % G) == 0u) {
    let o = 2u * ((pz * NODES + s) * NH + h);
    PT[o] = vec4f(v1, n1, v2, n2); PT[o + 1u] = vec4f(d1, d2, 0.0, 0.0);
  }
}
`;
}

// O = mx [N F] | mev [N M]
export function attn0PairFwdWGSL(d) {
  return common(d) + PAIR_COMMON + /* wgsl */ `
@group(0) @binding(1) var<storage, read> PT: array<vec4f>;
@group(0) @binding(2) var<storage, read> IDX: array<i32>;
@group(0) @binding(3) var<storage, read> P: array<f32>;
@group(0) @binding(4) var<storage, read> XE: array<f32>;
@group(0) @binding(5) var<storage, read> EL: array<u32>;
@group(0) @binding(6) var<storage, read_write> O: array<f32>;

var<workgroup> w_c1: array<f32, F>;    // [slot][head] ce s1
var<workgroup> w_a2: array<f32, F>;    // [slot][head] ce s2
var<workgroup> w_z: array<u32, B0>;    // the partner's element
var<workgroup> w_y: array<f32, ${(d.F / d.NH) * d.M}>;
var<workgroup> w_cnt: u32;

@compute @workgroup_size(${d.F})
fn main(@builtin(workgroup_id) wg: vec3u, @builtin(local_invocation_index) t: u32) {
  let i = atom_id(wg);
  let N = UD.n; let K = UD.k;
  if (i >= N) { return; }
  let f = t; let h = t / G;
  let qs = t / NH; let hs = t % NH;      // this thread's slot in a block, and head
  let row = EL[2u * i];
  if (t == 0u) { w_cnt = u32(IDX[2u * N * K + i]); }
  let cnt = workgroupUniformLoad(&w_cnt);
  var mx = 0.0; var mev = 0.0;
  for (var base = 0u; base < cnt; base += B0) {
    let k = base + qs;
    if (k < cnt) {
      let a = i * K + k; let j = u32(IDX[a]); let ce = P[a * 5u]; let zj = EL[2u * j + 1u];
      let s = pairT(row + zj, P[a * 5u + 1u], hs);
      w_c1[t] = ce * s.x; w_a2[t] = ce * s.y;
      let Y = ylm24v(P[a * 5u + 2u], P[a * 5u + 3u], P[a * 5u + 4u]);
      for (var m = MOFF[hs]; m < MOFF[hs + 1u]; m++) { w_y[qs * M + m] = Y[YCA[m]]; }
      if (hs == 0u) { w_z[qs] = zj; }
    }
    workgroupBarrier();
    let nq = min(B0, cnt - base);
    for (var q = 0u; q < nq; q++) { mx += w_c1[q * NH + h] * XE[(w_z[q] * 5u + 2u) * F + f]; }
    if (t < M) {
      let e = MDA[t];
      for (var q = 0u; q < nq; q++) { mev += w_a2[q * NH + e] * w_y[q * M + t]; }
    }
    workgroupBarrier();
  }
  O[i * F + f] = mx;
  if (t < M) { O[N * F + i * M + t] = mev; }
}
`;
}

// GI = gmx [N F] | gmev [N M]; SG (added to): gce grt and the harmonics' cotangents per slot. Per
// atom first, for each element and head, gmx_i . v1(element) over the head's features (at most 16
// elements: webgpu-force.mjs takes the general layer-0 kernels for more)
export function attn0PairBwdWGSL(d) {
  return common(d) + PAIR_COMMON + /* wgsl */ `
const SGS = ${d.M + 2}u;
const NTMAX = 16u;
@group(0) @binding(1) var<storage, read> PT: array<vec4f>;
@group(0) @binding(2) var<storage, read> IDX: array<i32>;
@group(0) @binding(3) var<storage, read> P: array<f32>;
@group(0) @binding(4) var<storage, read> XE: array<f32>;
@group(0) @binding(5) var<storage, read> EL: array<u32>;
@group(0) @binding(6) var<storage, read> GI: array<f32>;
@group(0) @binding(7) var<storage, read_write> SG: array<f32>;

var<workgroup> w_g1: array<f32, ${16 * d.NH}>;   // [element][head]
var<workgroup> w_gmevi: array<f32, M>;
var<workgroup> w_cnt: u32;

@compute @workgroup_size(${d.F})
fn main(@builtin(workgroup_id) wg: vec3u, @builtin(local_invocation_index) t: u32) {
  let i = atom_id(wg);
  let N = UD.n; let K = UD.k; let nt = min(u32(UD.lr), NTMAX);
  if (i >= N) { return; }
  let f = t; let h = t / G;
  let gmx = GI[i * F + f];
  for (var e = 0u; e < nt; e++) {
    let s = subgroupAdd(gmx * XE[(e * 5u + 2u) * F + f]);
    if ((t % G) == 0u) { w_g1[e * NH + h] = s; }
  }
  if (t < M) { w_gmevi[t] = GI[N * F + i * M + t]; }
  if (t == 0u) { w_cnt = u32(IDX[2u * N * K + i]); }
  let cnt = workgroupUniformLoad(&w_cnt);
  let qs = t / NH; let hs = t % NH;
  let row = EL[2u * i];
  for (var base = 0u; base < cnt; base += B0) {
    let k = base + qs; let ok = k < cnt; let a = i * K + k;
    var gce = 0.0; var grt = 0.0;
    if (ok) {
      let j = u32(IDX[a]); let ce = P[a * 5u]; let zj = EL[2u * j + 1u];
      let s = pairT(row + zj, P[a * 5u + 1u], hs);
      let Y = ylm24v(P[a * 5u + 2u], P[a * 5u + 3u], P[a * 5u + 4u]);
      var ga2 = 0.0;
      for (var m = MOFF[hs]; m < MOFF[hs + 1u]; m++) { ga2 += w_gmevi[m] * Y[YCA[m]]; }
      let ga1 = w_g1[zj * NH + hs];
      gce = ga1 * s.x + ga2 * s.y;
      grt = ce * (ga1 * s.z + ga2 * s.w);
      let cs2 = ce * s.y;
      for (var m = MOFF[hs]; m < MOFF[hs + 1u]; m++) { SG[a * SGS + 2u + m] += cs2 * w_gmevi[m]; }
    }
    // the slot's heads are NH consecutive lanes
    for (var o = 1u; o < NH; o = o << 1u) { gce += subgroupShuffleXor(gce, o); grt += subgroupShuffleXor(grt, o); }
    if (ok && hs == 0u) { SG[a * SGS] += gce; SG[a * SGS + 1u] += grt; }
  }
}
`;
}

// per slot (one thread each): the gradient in u of its harmonics, contracted with the cotangents
// the attention backwards left (SGA: gce grt gY[M], stride 2 + M), giving SG's gce grt gu
export function harmonicsWGSL(d) {
  return common(d) + /* wgsl */ `
const SGS = ${d.M + 2}u;
@group(0) @binding(1) var<storage, read> IDX: array<i32>;
@group(0) @binding(2) var<storage, read> P: array<f32>;
@group(0) @binding(3) var<storage, read> SGA: array<f32>;
@group(0) @binding(4) var<storage, read_write> SG: array<f32>;
@compute @workgroup_size(64)
fn main(@builtin(workgroup_id) wg: vec3u, @builtin(local_invocation_index) t: u32) {
  let N = UD.n; let K = UD.k;
  let a = (wg.x + wg.y * 65535u) * 64u + t;
  if (a >= N * K) { return; }
  let i = a / K; let k = a % K;
  var gu = vec3f(0.0); var gce = 0.0; var grt = 0.0;
  if (k < u32(IDX[2u * N * K + i])) {
    gce = SGA[a * SGS]; grt = SGA[a * SGS + 1u];
    let Y = ylm24(P[a * 5u + 2u], P[a * 5u + 3u], P[a * 5u + 4u]);
    for (var m = 0u; m < M; m++) { gu += SGA[a * SGS + 2u + m] * Y[YCA[m]].g; }
  }
  SG[a * 5u] = gce; SG[a * 5u + 1u] = grt;
  SG[a * 5u + 2u] = gu.x; SG[a * 5u + 3u] = gu.y; SG[a * 5u + 4u] = gu.z;
}
`;
}

// Layer li's input x_in = lr x + l0 x0[elem] and its projections q1 k1 v1 q2 k2 (per head G x G;
// q and k RMS-normalized per head). PW: the five [NH, G(out), G(in)] matrices, transposed to
// [NH, G(in), G(out)] for reading along out; INV keeps each normalized one's 1/rms.
export function projFwdWGSL(d) {
  return common(d) + /* wgsl */ `
@group(0) @binding(1) var<storage, read> XP: array<f32>;
@group(0) @binding(2) var<storage, read> X0A: array<f32>;
@group(0) @binding(3) var<storage, read> PWT: array<f32>;
@group(0) @binding(4) var<storage, read_write> XIN: array<f32>;
@group(0) @binding(5) var<storage, read_write> X: array<f32>;
@group(0) @binding(6) var<storage, read_write> INV: array<f32>;
var<workgroup> w_x: array<f32, F>;
@compute @workgroup_size(${d.F})
fn main(@builtin(workgroup_id) wg: vec3u, @builtin(local_invocation_index) t: u32) {
  let i = atom_id(wg);
  if (i >= UD.n) { return; }
  let h = t / G; let o = t % G;
  let xin = UD.lr * XP[i * F + t] + UD.l0 * X0A[i * F + t];
  XIN[i * F + t] = xin;
  w_x[t] = xin;
  workgroupBarrier();
  for (var c = 0u; c < 5u; c++) {
    var s = 0.0;
    let wo = (c * NH + h) * G * G + o;
    for (var j = 0u; j < G; j++) { s += PWT[wo + j * G] * w_x[h * G + j]; }
    if (c != 2u) {
      let r = inverseSqrt(subgroupAdd(s * s) / f32(G) + 1e-6);
      s = s * r;
      let slot = select(c, c - 1u, c > 2u);
      if (o == 0u) { INV[(i * 4u + slot) * NH + h] = r; }
    }
    X[(i * 5u + c) * F + t] = s;
  }
}
`;
}

// The projections' backward: from the attention's gq1 ... gk2 (GXA) to the layer input's
// cotangent, plus the post block's input cotangent gx1 (x1 = x_in + messages), times lr: the
// previous layer's output cotangent; and its ev's: the post block's gev1 plus the attention's.
export function projBwdWGSL(d) {
  return common(d) + /* wgsl */ `
@group(0) @binding(1) var<storage, read> GXA: array<f32>;
@group(0) @binding(2) var<storage, read> X: array<f32>;
@group(0) @binding(3) var<storage, read> INV: array<f32>;
@group(0) @binding(4) var<storage, read> PW: array<f32>;
@group(0) @binding(5) var<storage, read> G1: array<f32>;
@group(0) @binding(6) var<storage, read> GEVA: array<f32>;
@group(0) @binding(7) var<storage, read_write> GXP: array<f32>;
@group(0) @binding(8) var<storage, read_write> GEVP: array<f32>;
var<workgroup> w_gp: array<f32, ${5 * d.F}>;
@compute @workgroup_size(${d.F})
fn main(@builtin(workgroup_id) wg: vec3u, @builtin(local_invocation_index) t: u32) {
  let i = atom_id(wg);
  let N = UD.n;
  if (i >= N) { return; }
  let h = t / G; let jj = t % G;
  for (var c = 0u; c < 5u; c++) {
    let g = GXA[(i * 5u + c) * F + t];
    var gp = g;
    if (c != 2u) {
      let y = X[(i * 5u + c) * F + t];
      let slot = select(c, c - 1u, c > 2u);
      let r = INV[(i * 4u + slot) * NH + h];
      gp = r * (g - y * subgroupAdd(g * y) / f32(G));
    }
    w_gp[c * F + t] = gp;
  }
  workgroupBarrier();
  var gx = G1[i * F + t];
  for (var c = 0u; c < 5u; c++) {
    let wo = (c * NH + h) * G * G + jj;
    for (var o = 0u; o < G; o++) { gx += PW[wo + o * G] * w_gp[c * F + h * G + o]; }
  }
  GXP[i * F + t] = UD.lr * gx;
  if (t < M) { GEVP[i * M + t] = G1[N * F + i * M + t] + GEVA[i * M + t]; }
}
`;
}

// The post blocks take T atoms per workgroup (T = 1, or 4: each thread then holds feature t of four
// atoms as a vector, so the workgroup reads the weights once for four atoms; worth it when the
// matrices are large, Tauri L's 256 x 256, and there are atoms enough to fill the GPU). lanes(fn):
// the WGSL value of fn(a) for atoms a = 0..T-1, as one V; perAtom(fn): of fn(index of atom a), the
// tile's missing atoms reading the last atom's (their results are not written).
function tile(T) {
  const V = T === 1 ? 'f32' : `vec${T}f`;
  const lanes = (fn) => (T === 1 ? fn(0) : `${V}(${[...Array(T).keys()].map(fn).join(', ')})`);
  const perAtom = (fn) => (T === 1 ? fn('i0') : lanes((a) => fn(`min(i0 + ${a}u, N - 1u)`)));
  const head = /* wgsl */ `
const T = ${T}u;
alias V = ${V};
fn at(v: V, a: u32) -> f32 { return ${T === 1 ? 'v' : 'v[a]'}; }
fn sigv(z: V) -> V { return 1.0 / (1.0 + exp(-z)); }
`;
  return { V, lanes, perAtom, head };
}

// The post block: x1 = x_in + mx, ev1 = ev + mev; x = rms(x1); x += mlp(silu(x)) (silu between);
// updates = [x, l0(ev1)] W_ex + b_ex; x_out = x + updates[:F]; ev_out = ev1 (1 + updates[F:] per degree)
export function postFwdWGSL(d, T = 1) {
  const o = postOffsets(d), sv = saveOffsets(d), FE = d.F + d.NH;
  const { V, lanes, perAtom, head } = tile(T);
  return common(d) + WSUMV(V) + head + /* wgsl */ `
const FE = ${FE}u; const SV = ${sv.total}u;
@group(0) @binding(1) var<storage, read> XIN: array<f32>;
@group(0) @binding(2) var<storage, read> O: array<f32>;
@group(0) @binding(3) var<storage, read> EVP: array<f32>;
@group(0) @binding(4) var<storage, read> PW: array<f32>;
@group(0) @binding(5) var<storage, read_write> XO: array<f32>;
@group(0) @binding(6) var<storage, read_write> EVO: array<f32>;
@group(0) @binding(7) var<storage, read_write> SAVE: array<f32>;
var<workgroup> w_a: array<V, F>;
var<workgroup> w_b: array<V, F>;
var<workgroup> w_ev: array<f32, ${T * d.M}>;   // [atom][M]
var<workgroup> w_l0: array<V, NH>;
var<workgroup> w_eu: array<f32, ${T * d.NH}>;  // [atom][NH]
@compute @workgroup_size(${d.F})
fn main(@builtin(workgroup_id) wg: vec3u, @builtin(local_invocation_index) t: u32) {
  let i0 = atom_id(wg) * T;
  let N = UD.n;
  if (i0 >= N) { return; }
  let x1 = ${perAtom((i) => `XIN[${i} * F + t] + O[${i} * F + t]`)};
  let r1 = inverseSqrt(wsum(x1 * x1, t) / f32(F) + 1e-6);
  let xn = x1 * r1;
  w_a[t] = xn * sigv(xn);
  if (t < M) {
    for (var a = 0u; a < T; a++) {
      let i = min(i0 + a, N - 1u);
      let ev1 = EVP[i * M + t] + O[N * F + i * M + t];
      w_ev[a * M + t] = ev1;
      if (i0 + a < N) { SAVE[i * SV + ${sv.ev1}u + t] = ev1; }
    }
  }
  workgroupBarrier();
  var z1 = V(PW[${o.b1}u + t]);
  for (var k = 0u; k < F; k++) { z1 += w_a[k] * PW[${o.w1}u + k * F + t]; }
  w_b[t] = z1 * sigv(z1);
  if (t < NH) {
    var s = V(0.0);
    for (var m = MOFF[t]; m < MOFF[t + 1u]; m++) { let e = ${lanes((a) => `w_ev[${a}u * M + m]`)}; s += e * e; }
    w_l0[t] = s * PW[${o.cdeg}u + t];
  }
  workgroupBarrier();
  var x2 = xn + PW[${o.b2}u + t];
  for (var k = 0u; k < F; k++) { x2 += w_b[k] * PW[${o.w2}u + k * F + t]; }
  workgroupBarrier();
  w_a[t] = x2;
  workgroupBarrier();
  var u = V(PW[${o.be}u + t]);
  for (var k = 0u; k < F; k++) { u += w_a[k] * PW[${o.we}u + k * FE + t]; }
  for (var e = 0u; e < NH; e++) { u += w_l0[e] * PW[${o.we}u + (F + e) * FE + t]; }
  if (t < NH) {
    var ue = V(PW[${o.be}u + F + t]);
    for (var k = 0u; k < F; k++) { ue += w_a[k] * PW[${o.we}u + k * FE + F + t]; }
    for (var e = 0u; e < NH; e++) { ue += w_l0[e] * PW[${o.we}u + (F + e) * FE + F + t]; }
    for (var a = 0u; a < T; a++) {
      w_eu[a * NH + t] = at(ue, a);
      if (i0 + a < N) { SAVE[(i0 + a) * SV + ${sv.eu}u + t] = at(ue, a); }
    }
  }
  workgroupBarrier();
  for (var a = 0u; a < T; a++) {
    let i = i0 + a;
    if (i < N) {
      let sv = i * SV;
      XO[i * F + t] = at(x2 + u, a);
      if (t < M) { EVO[i * M + t] = w_ev[a * M + t] * (1.0 + w_eu[a * NH + MDA[t]]); }
      SAVE[sv + ${sv.xn}u + t] = at(xn, a); SAVE[sv + ${sv.z1}u + t] = at(z1, a); SAVE[sv + ${sv.x2}u + t] = at(x2, a);
      if (t == 0u) { SAVE[sv + ${sv.r1}u] = at(r1, a); }
    }
  }
}
`;
}

// The post block's backward: (gx_out, gev_out) -> G1 = gx1 [N F] | gev1 [N M]. PT: the weights
// transposed ([out][in]) so each thread reads along its own input.
export function postBwdWGSL(d, T = 1) {
  const o = postOffsets(d), sv = saveOffsets(d), FE = d.F + d.NH;
  const { V, lanes, perAtom, head } = tile(T);
  return common(d) + WSUMV(V) + head + /* wgsl */ `
const FE = ${FE}u; const SV = ${sv.total}u;
@group(0) @binding(1) var<storage, read> GXO: array<f32>;
@group(0) @binding(2) var<storage, read> GEVO: array<f32>;
@group(0) @binding(3) var<storage, read> SAVE: array<f32>;
@group(0) @binding(4) var<storage, read> PT: array<f32>;
@group(0) @binding(5) var<storage, read_write> G1: array<f32>;
var<workgroup> w_gu: array<V, FE>;
var<workgroup> w_t: array<f32, ${T * d.M}>;   // [atom][M]
var<workgroup> w_gl0: array<V, NH>;
var<workgroup> w_g: array<V, F>;
@compute @workgroup_size(${d.F})
fn main(@builtin(workgroup_id) wg: vec3u, @builtin(local_invocation_index) t: u32) {
  let i0 = atom_id(wg) * T;
  let N = UD.n;
  if (i0 >= N) { return; }
  let gxo = ${perAtom((i) => `GXO[${i} * F + t]`)};
  let xn = ${perAtom((i) => `SAVE[${i} * SV + ${sv.xn}u + t]`)}; let z1 = ${perAtom((i) => `SAVE[${i} * SV + ${sv.z1}u + t]`)};
  var gev1 = V(0.0); var ev1 = V(0.0);
  if (t < M) {
    let gevo = ${perAtom((i) => `GEVO[${i} * M + t]`)};
    ev1 = ${perAtom((i) => `SAVE[${i} * SV + ${sv.ev1}u + t]`)};
    gev1 = gevo * (1.0 + ${perAtom((i) => `SAVE[${i} * SV + ${sv.eu}u + MDA[t]]`)});
    let tv = gevo * ev1;
    for (var a = 0u; a < T; a++) { w_t[a * M + t] = at(tv, a); }
  }
  w_gu[t] = gxo;
  workgroupBarrier();
  if (t < NH) {
    var s = V(0.0);
    for (var m = MOFF[t]; m < MOFF[t + 1u]; m++) { s += ${lanes((a) => `w_t[${a}u * M + m]`)}; }
    w_gu[F + t] = s;
  }
  workgroupBarrier();
  var gx2 = gxo;
  for (var c = 0u; c < FE; c++) { gx2 += PT[${o.we}u + c * FE + t] * w_gu[c]; }
  if (t < NH) {
    var s = V(0.0);
    for (var c = 0u; c < FE; c++) { s += PT[${o.we}u + c * FE + F + t] * w_gu[c]; }
    w_gl0[t] = s * PT[${o.cdeg}u + t];
  }
  w_g[t] = gx2;
  workgroupBarrier();
  if (t < M) { gev1 += 2.0 * ev1 * w_gl0[MDA[t]]; }
  var gh = V(0.0);
  for (var c = 0u; c < F; c++) { gh += PT[${o.w2}u + c * F + t] * w_g[c]; }
  let sz = sigv(z1);
  let gz = gh * sz * (1.0 + z1 * (1.0 - sz));
  workgroupBarrier();
  w_g[t] = gz;
  workgroupBarrier();
  var gs = V(0.0);
  for (var c = 0u; c < F; c++) { gs += PT[${o.w1}u + c * F + t] * w_g[c]; }
  let sx = sigv(xn);
  let gxn = gx2 + gs * sx * (1.0 + xn * (1.0 - sx));
  let r1 = ${perAtom((i) => `SAVE[${i} * SV + ${sv.r1}u]`)};
  let mg = wsum(gxn * xn, t) / f32(F);
  let g1 = r1 * (gxn - xn * mg);
  for (var a = 0u; a < T; a++) {
    let i = i0 + a;
    if (i < N) {
      G1[i * F + t] = at(g1, a);
      if (t < M) { G1[N * F + i * M + t] = at(gev1, a); }
    }
  }
}
`;
}

// The heads' hidden layer and their final dense layers without bias: per atom the energy's,
// charge's, Hirshfeld ratio's and C6 ratio's sums (HO [N 4]); webgpu-force.mjs adds the biases
// and per-element terms in float64. HW: W1 [F][HP] | b1 [HP] | w2 [HP] (w2: the final kernels).
export function headsFwdWGSL(d) {
  const HP = d.HP;
  return common(d) + WSUM + /* wgsl */ `
const HP = ${HP}u; const H1 = ${d.HE}u; const H2 = ${d.HE + d.HQ}u; const H3 = ${d.HE + d.HQ + d.HA}u;
@group(0) @binding(1) var<storage, read> XT: array<f32>;
@group(0) @binding(2) var<storage, read> HW: array<f32>;
@group(0) @binding(3) var<storage, read_write> HO: array<f32>;
@group(0) @binding(4) var<storage, read_write> HZ: array<f32>;
var<workgroup> w_x: array<f32, F>;
@compute @workgroup_size(${d.F})
fn main(@builtin(workgroup_id) wg: vec3u, @builtin(local_invocation_index) t: u32) {
  let i = atom_id(wg);
  if (i >= UD.n) { return; }
  w_x[t] = XT[i * F + t];
  workgroupBarrier();
  var part = vec4f(0.0);
  for (var c = t; c < HP; c += F) {
    var z = HW[F * HP + c];
    for (var k = 0u; k < F; k++) { z += w_x[k] * HW[k * HP + c]; }
    HZ[i * HP + c] = z;
    let v = z * sigm(z) * HW[F * HP + HP + c];
    if (c < H1) { part.x += v; } else if (c < H2) { part.y += v; } else if (c < H3) { part.z += v; } else { part.w += v; }
  }
  let se = wsum(part.x, t); let sq = wsum(part.y, t); let sa = wsum(part.z, t); let sc = wsum(part.w, t);
  if (t == 0u) { HO[i * 4u] = se; HO[i * 4u + 1u] = sq; HO[i * 4u + 2u] = sa; HO[i * 4u + 3u] = sc; }
}
`;
}

// The heads' backward: GH [N 4] (the energy's cotangents at the four sums) -> GXT [N F].
// HT: W1 transposed [HP][F] | w2 [HP].
export function headsBwdWGSL(d) {
  const HP = d.HP;
  return common(d) + /* wgsl */ `
const HP = ${HP}u; const H1 = ${d.HE}u; const H2 = ${d.HE + d.HQ}u; const H3 = ${d.HE + d.HQ + d.HA}u;
@group(0) @binding(1) var<storage, read> GH: array<f32>;
@group(0) @binding(2) var<storage, read> HZ: array<f32>;
@group(0) @binding(3) var<storage, read> HT: array<f32>;
@group(0) @binding(4) var<storage, read_write> GXT: array<f32>;
var<workgroup> w_gz: array<f32, HP>;
@compute @workgroup_size(${d.F})
fn main(@builtin(workgroup_id) wg: vec3u, @builtin(local_invocation_index) t: u32) {
  let i = atom_id(wg);
  if (i >= UD.n) { return; }
  let g = vec4f(GH[i * 4u], GH[i * 4u + 1u], GH[i * 4u + 2u], GH[i * 4u + 3u]);
  for (var c = t; c < HP; c += F) {
    let z = HZ[i * HP + c]; let s = sigm(z);
    var gc = g.w;
    if (c < H1) { gc = g.x; } else if (c < H2) { gc = g.y; } else if (c < H3) { gc = g.z; }
    w_gz[c] = gc * HT[HP * F + c] * s * (1.0 + z * (1.0 - s));
  }
  workgroupBarrier();
  var gx = 0.0;
  for (var c = 0u; c < HP; c++) { gx += HT[c * F + t] * w_gz[c]; }
  GXT[i * F + t] = gx;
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
var<workgroup> w_b: array<vec2f, ${2 * d.NB}>;
var<workgroup> w_h: array<vec2f, ${2 * d.HR}>;

${DD('TU.zero')}
fn dd_rcp(a: vec2f) -> vec2f {
  let q1 = 1.0 / a.x;
  let r = dd_add(vec2f(1.0, 0.0), -dd_mulf(a, q1));
  let q2 = r.x / a.x;
  let r2 = dd_add(r, -dd_mulf(a, q2));
  return dd_add(fast_two_sum(q1, q2), vec2f(r2.x / a.x, 0.0));
}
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
  TAB[(s * 4u + 2u * TU.col) * F + t] = v.x + v.y;
  TAB[(s * 4u + 2u * TU.col + 1u) * F + t] = dv.x + dv.y;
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
  return LR_HEAD + /* wgsl */ `
@group(0) @binding(1) var<storage, read> HO: array<f32>;
@group(0) @binding(2) var<storage, read> PA: array<f32>;
@group(0) @binding(3) var<storage, read_write> QA: array<f32>;
var<workgroup> w_s: array<f32, 256>;
@compute @workgroup_size(256)
fn main(@builtin(local_invocation_index) t: u32) {
  let n = LU.n;
  var s = 0.0;
  for (var i = t; i < n; i += 256u) { s += HO[i * 4u + 1u] + PA[i * 8u]; }
  w_s[t] = s;
  workgroupBarrier();
  for (var h = 128u; h > 0u; h = h >> 1u) { if (t < h) { w_s[t] += w_s[t + h]; } workgroupBarrier(); }
  let shift = (LU.charge - w_s[0]) / f32(n);
  for (var i = t; i < n; i += 256u) {
    QA[i * 4u] = HO[i * 4u + 1u] + PA[i * 8u] + shift;
    QA[i * 4u + 1u] = abs(HO[i * 4u + 2u] + PA[i * 8u + 1u]) * PA[i * 8u + 3u];
    QA[i * 4u + 2u] = abs(HO[i * 4u + 3u] + PA[i * 8u + 2u]) * PA[i * 8u + 4u];
    QA[i * 4u + 3u] = 0.0;
  }
}
`;
}

// Per atom i (a workgroup), over every partner j: electrostatics (tabulated phi to R_TAB, past it
// closed; the table holds per node phi, phi(next) - phi, phi', so the Hermite derivative needs no
// difference of rounded values) and dispersion, so3lr's (cpu.py _long_range). LRO per atom [N 8]:
// half its pairs' energy (double-float hi, lo), dE/dq, dE/d(polarizability), dE/dC6, dE/dR.
export function lrWGSL(c) {
  return LR_HEAD + DD('LU.zero') + /* wgsl */ `
const KE: f32 = ${fl(c.ke)}; const HARTREE: f32 = ${fl(c.hartree)}; const BOHR: f32 = ${fl(c.bohr)};
const RCL: f32 = ${fl(c.rcLr)}; const RTAB: f32 = ${fl(c.rTab)}; const PHS: f32 = ${fl(c.phs)};
const INV_PHS: f32 = ${fl(1 / c.phs)}; const NI = ${c.intervals}u;
const DSTART: f32 = ${fl(c.dstart)}; const FS: f32 = ${fl(c.fs)}; const GSC: f32 = ${fl(c.gsc)};
const B0: f32 = ${fl(c.gamma[0])}; const B1: f32 = ${fl(c.gamma[1])}; const B2: f32 = ${fl(c.gamma[2])}; const B3: f32 = ${fl(c.gamma[3])};
const ELEC = ${c.elec}; const DISP = ${c.disp};
@group(0) @binding(1) var<storage, read> POS: array<vec4f>;
@group(0) @binding(2) var<storage, read> QA: array<vec4f>;
@group(0) @binding(3) var<storage, read> PHI: array<vec4f>;
@group(0) @binding(4) var<storage, read_write> LRO: array<f32>;
var<workgroup> w_e: array<vec2f, 128>;
var<workgroup> w_g: array<vec4f, 128>;
var<workgroup> w_r: array<vec4f, 128>;

// switching_fn(x, on, off) and its derivative
fn sw(x: f32, on: f32, off: f32) -> vec2f {
  let c = (x - on) / (off - on); let p = 1.0 - c;
  var sa = 0.0; var sb = 0.0; var da = 0.0; var db = 0.0;
  if (p > 0.0) { sa = exp(-1.0 / p); da = -sa / (p * p) / (off - on); }
  if (c > 0.0) { sb = exp(-1.0 / c); db = sb / (c * c) / (off - on); }
  let den = sa + sb;
  if (!(den > 0.0)) { return vec2f(0.0); }
  return vec2f(sa / den, (da * sb - sa * db) / (den * den));
}

@compute @workgroup_size(128)
fn main(@builtin(workgroup_id) wg: vec3u, @builtin(local_invocation_index) t: u32) {
  let i = wg.x + wg.y * 65535u;
  let n = LU.n;
  if (i >= n) { return; }
  let pi = POS[i].xyz; let qi = QA[i];
  var e = vec2f(0.0);
  var g = vec4f(0.0);          // dE/dq, dE/dalpha, dE/dC6
  var gr = vec3f(0.0);
  for (var j = t; j < n; j += 128u) {
    if (j == i) { continue; }
    let d = POS[j].xyz - pi;
    let r = length(d);
    if (!(r < RCL)) { continue; }
    let qj = QA[j];
    var epair = 0.0; var dEdr = 0.0;
    if (ELEC) {
      var ph = 0.0; var dph = 0.0;
      if (r > RTAB) {
        let inv = 1.0 / r; let fc = -1.0 / (RCL * RCL);
        let f = sw(r, 0.45 * RCL, RCL);
        ph = inv - 1.0 / RCL - (1.0 - f.x) * fc * (r - RCL);
        dph = -inv * inv - (1.0 - f.x) * fc + f.y * fc * (r - RCL);
      } else {
        let tt = r * INV_PHS;
        let i0 = u32(clamp(floor(tt), 0.0, f32(NI - 1u)));
        let u = tt - f32(i0); let u2 = u * u; let u3 = u2 * u;
        let a = PHI[i0]; let d1 = PHI[i0 + 1u].z;
        ph = a.x + (3.0 * u2 - 2.0 * u3) * a.y + PHS * ((u3 - 2.0 * u2 + u) * a.z + (u3 - u2) * d1);
        dph = (6.0 * u - 6.0 * u2) * a.y * INV_PHS + (3.0 * u2 - 4.0 * u + 1.0) * a.z + (3.0 * u2 - 2.0 * u) * d1;
      }
      epair += KE * qi.x * qj.x * ph;
      g.x += KE * qj.x * ph;
      dEdr += KE * qi.x * qj.x * dph;
    }
    if (DISP) {
      let A = qi.y; let Bb = qj.y; let Ca = qi.z; let Cb = qj.z;
      let D = A * A * Cb + Bb * Bb * Ca;
      let c6p = 2.0 * Ca * Cb * A * Bb / D;
      let s = 0.5 * (A + Bb);
      let a17 = exp(log(s) / 7.0);
      let rv = FS * a17;
      let sg = ((B3 * rv + B2) * rv + B1) * rv + B0;
      let dsg = (3.0 * B3 * rv + 2.0 * B2) * rv + B1;
      let ig = 2.0 * sg * sg;
      let p = GSC * 5.08 * a17;
      let R = r / BOHR;
      let R2 = R * R; let p2 = p * p;
      let R6 = R2 * R2 * R2; let p6 = p2 * p2 * p2;
      let T6 = 1.0 / (R6 + p6); let T8 = 1.0 / (R6 * R2 + p6 * p2); let T10 = 1.0 / (R6 * R2 * R2 + p6 * p2 * p2);
      let T = T6 + 5.0 * ig * T8 + 245.0 / 8.0 * ig * ig * T10;
      let v = -c6p * T;
      var w = vec2f(1.0, 0.0);
      if (r > DSTART) { w = sw(r, DSTART, RCL); }
      epair += HARTREE * w.x * v;
      // d T / d R and d T / d p, each power over its denominator first (no float32 underflow)
      let R5 = R2 * R2 * R; let p5 = p2 * p2 * p;
      let dTdR = -6.0 * (R5 * T6) * T6 - 40.0 * ig * (R5 * R2 * T8) * T8 - 306.25 * ig * ig * (R5 * R2 * R2 * T10) * T10;
      let dTdp = -6.0 * (p5 * T6) * T6 - 40.0 * ig * (p5 * p2 * T8) * T8 - 306.25 * ig * ig * (p5 * p2 * p2 * T10) * T10;
      let dTdig = 5.0 * T8 + 245.0 / 4.0 * ig * T10;
      dEdr += HARTREE * (w.y * v - w.x * c6p * dTdR / BOHR);
      let dvda17 = -c6p * (dTdig * 4.0 * sg * dsg * FS + dTdp * GSC * 5.08);
      let k = HARTREE * w.x;
      g.y += k * (-T * c6p * (1.0 / A - 2.0 * A * Cb / D) + dvda17 * (a17 / (14.0 * s)));
      g.z += k * (-T * c6p * (1.0 / Ca - Bb * Bb / D));
    }
    e = dd_add(e, vec2f(0.5 * epair, 0.0));
    gr -= (dEdr / r) * d;
  }
  w_e[t] = e; w_g[t] = g; w_r[t] = vec4f(gr, 0.0);
  workgroupBarrier();
  for (var h = 64u; h > 0u; h = h >> 1u) {
    if (t < h) { w_e[t] = dd_add(w_e[t], w_e[t + h]); w_g[t] += w_g[t + h]; w_r[t] += w_r[t + h]; }
    workgroupBarrier();
  }
  if (t == 0u) {
    let o = i * 8u;
    LRO[o] = w_e[0].x; LRO[o + 1u] = w_e[0].y; LRO[o + 2u] = w_g[0].x; LRO[o + 3u] = w_g[0].y; LRO[o + 4u] = w_g[0].z;
    LRO[o + 5u] = w_r[0].x; LRO[o + 6u] = w_r[0].y; LRO[o + 7u] = w_r[0].z;
  }
}
`;
}

// The heads' cotangents GH [N 4] (one workgroup): the energy's per-element scale, dE/dq through the
// equilibration (minus its mean), the ratios' through their abs and free-atom values.
export function lrFinishWGSL() {
  return LR_HEAD + /* wgsl */ `
@group(0) @binding(1) var<storage, read> HO: array<f32>;
@group(0) @binding(2) var<storage, read> PA: array<f32>;
@group(0) @binding(3) var<storage, read> LRO: array<f32>;
@group(0) @binding(4) var<storage, read_write> GH: array<f32>;
var<workgroup> w_s: array<f32, 256>;
@compute @workgroup_size(256)
fn main(@builtin(local_invocation_index) t: u32) {
  let n = LU.n;
  var s = 0.0;
  for (var i = t; i < n; i += 256u) { s += LRO[i * 8u + 2u]; }
  w_s[t] = s;
  workgroupBarrier();
  for (var h = 128u; h > 0u; h = h >> 1u) { if (t < h) { w_s[t] += w_s[t + h]; } workgroupBarrier(); }
  let mean = w_s[0] / f32(n);
  for (var i = t; i < n; i += 256u) {
    GH[i * 4u] = PA[i * 8u + 5u];
    GH[i * 4u + 1u] = LRO[i * 8u + 2u] - mean;
    GH[i * 4u + 2u] = sign(HO[i * 4u + 2u] + PA[i * 8u + 1u]) * LRO[i * 8u + 3u] * PA[i * 8u + 3u];
    GH[i * 4u + 3u] = sign(HO[i * 4u + 3u] + PA[i * 8u + 2u]) * LRO[i * 8u + 4u] * PA[i * 8u + 4u];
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

// the rows (IDX nbr | rev | cnt, as the attention kernels read them): every atom within the cutoff,
// ascending, one thread per atom over all atoms in tiles of 64
export function rowsWGSL(c) {
  return GEOM_HEAD + /* wgsl */ `
const RC2: f32 = ${fl(c.rc * c.rc)};
@group(0) @binding(1) var<storage, read> POS: array<vec4f>;
@group(0) @binding(2) var<storage, read> XL: array<vec4f>;
@group(0) @binding(3) var<storage, read_write> IDX: array<i32>;
@group(0) @binding(4) var<storage, read_write> ST: array<atomic<u32>, 8>;
var<workgroup> w_hi: array<vec4f, 64>;
var<workgroup> w_lo: array<vec4f, 64>;
@compute @workgroup_size(64)
fn main(@builtin(workgroup_id) wg: vec3u, @builtin(local_invocation_index) t: u32) {
  let n = UD.n; let K = UD.k;
  let i = item(wg, t);
  let live = i < n;
  var hi = vec3f(0.0); var lo = vec3f(0.0);
  if (live) { hi = POS[i].xyz; lo = XL[i].xyz; }
  var c = 0u; var close = false;
  for (var base = 0u; base < n; base += 64u) {
    if (base + t < n) { w_hi[t] = POS[base + t]; w_lo[t] = XL[base + t]; }
    workgroupBarrier();
    if (live) {
      let m = min(64u, n - base);
      for (var q = 0u; q < m; q++) {
        let d = (w_hi[q].xyz - hi) + (w_lo[q].xyz - lo);
        let r2 = dot(d, d);
        let j = base + q;
        if (r2 < RC2 && j != i) {
          if (r2 < 1e-8) { close = true; }
          if (c < K) { IDX[i * K + c] = i32(j); }
          c += 1u;
        }
      }
    }
    workgroupBarrier();
  }
  if (live) {
    IDX[2u * n * K + i] = i32(min(c, K));
    atomicMax(&ST[0], c);
    if (c > K) { atomicOr(&ST[1], 2u); }
    if (close) { atomicOr(&ST[1], 1u); }
  }
}
`;
}

// per slot (one thread each): the reverse slot (i in j's row; -1 if none), what the attention kernels
// take (P: ce rt ux uy uz), what the force sums take (SLOT: dce/dr drt/dr d(repulsion)/dr 1/r | u
// repulsion; the repulsion half from each end), and SG zeroed for the backward to add into.
// PT per element pair (lower Z first, both from 1): r_min + floor width, a [NK], b [NK].
export function slotsWGSL(c) {
  return GEOM_HEAD + /* wgsl */ `
const RC: f32 = ${fl(c.rc)}; const INV_NC: f32 = ${fl(c.invNc)}; const W0: f32 = ${fl(c.w0)};
const KE: f32 = ${fl(c.ke)}; const NK = ${c.nk}u; const ZM = ${c.zm}u; const PS = ${c.ps}u; const SGS = ${c.sgs}u;
@group(0) @binding(1) var<storage, read> POS: array<vec4f>;
@group(0) @binding(2) var<storage, read> XL: array<vec4f>;
@group(0) @binding(3) var<storage, read_write> IDX: array<i32>;
@group(0) @binding(4) var<storage, read> Z: array<u32>;
@group(0) @binding(5) var<storage, read> PT: array<f32>;
@group(0) @binding(6) var<storage, read_write> P: array<f32>;
@group(0) @binding(7) var<storage, read_write> SLOT: array<vec4f>;
@group(0) @binding(8) var<storage, read_write> SG: array<f32>;
fn sw(x: f32, on: f32, off: f32) -> vec2f {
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
  for (var q = 0u; q < SGS; q++) { SG[a * SGS + q] = 0.0; }
  let i = a / K; let k = a % K;
  if (k >= u32(IDX[2u * n * K + i])) { return; }
  let j = u32(IDX[a]);
  let cj = u32(IDX[2u * n * K + j]);
  var lo = 0u; var hi = cj;
  while (lo < hi) {
    let mid = (lo + hi) / 2u;
    if (u32(IDX[j * K + mid]) < i) { lo = mid + 1u; } else { hi = mid; }
  }
  var rv = -1;
  if (lo < cj) { if (u32(IDX[j * K + lo]) == i) { rv = i32(lo); } }
  IDX[n * K + a] = rv;
  let d = (POS[j].xyz - POS[i].xyz) + (XL[j].xyz - XL[i].xyz);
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
  var sc = 0.0; var dsc = 0.0;
  for (var q = 0u; q < NK; q++) {
    let b = PT[o + 1u + NK + q];
    let e = PT[o + 1u + q] * exp(-b * r);
    sc += e; dsc -= b * e;
  }
  let s = sw(r, 0.0, 1.5);
  let C = 0.5 * KE * f32(za) * f32(zb);
  let erep = C * s.x * cut * sc / r;
  let de = C * ((s.y * cut * sc + s.x * dcut * sc + s.x * cut * dsc) / r - s.x * cut * sc / (r * r));
  P[a * 5u] = cut * INV_NC; P[a * 5u + 1u] = rt; P[a * 5u + 2u] = u.x; P[a * 5u + 3u] = u.y; P[a * 5u + 4u] = u.z;
  SLOT[2u * a] = vec4f(dcut * INV_NC, drt, de, 1.0 / r);
  SLOT[2u * a + 1u] = vec4f(u, erep);
}
`;
}

// per atom (one thread each): its force, gathered from its own slots and their reverse slots (no
// scatter), and its energy without the per-element offset: FE [N 4] = F, e. PA [N 8]: 5 the
// energy's scale, 6 the scale times the energy head's bias.
export function assembleWGSL() {
  return GEOM_HEAD + /* wgsl */ `
@group(0) @binding(1) var<storage, read> IDX: array<i32>;
@group(0) @binding(2) var<storage, read> SG: array<f32>;
@group(0) @binding(3) var<storage, read> SLOT: array<vec4f>;
@group(0) @binding(4) var<storage, read> HO: array<f32>;
@group(0) @binding(5) var<storage, read> LRO: array<f32>;
@group(0) @binding(6) var<storage, read> PA: array<f32>;
@group(0) @binding(7) var<storage, read_write> FE: array<vec4f>;
@group(0) @binding(8) var<storage, read_write> ST: array<atomic<u32>, 8>;
// through its bits: Metal's fast math may drop x != x
fn nonfinite(x: f32) -> bool { return (bitcast<u32>(x) & 0x7f800000u) == 0x7f800000u; }
// a slot's d E / d (R_j - R_i)
fn gd(a: u32) -> vec3f {
  let s0 = SLOT[2u * a]; let u = SLOT[2u * a + 1u].xyz;
  let gr = SG[a * 5u] * s0.x + SG[a * 5u + 1u] * s0.y + s0.z;
  let gu = vec3f(SG[a * 5u + 2u], SG[a * 5u + 3u], SG[a * 5u + 4u]);
  return gr * u + (gu - dot(gu, u) * u) * s0.w;
}
@compute @workgroup_size(64)
fn main(@builtin(workgroup_id) wg: vec3u, @builtin(local_invocation_index) t: u32) {
  let n = UD.n; let K = UD.k;
  let i = item(wg, t);
  if (i >= n) { return; }
  var g = vec3f(LRO[i * 8u + 5u], LRO[i * 8u + 6u], LRO[i * 8u + 7u]);
  var e = 0.0;
  let cnt = u32(IDX[2u * n * K + i]);
  for (var k = 0u; k < cnt; k++) {
    let a = i * K + k;
    g -= gd(a);
    e += SLOT[2u * a + 1u].w;
    let rv = IDX[n * K + a];
    if (rv >= 0) { g += gd(u32(IDX[a]) * K + u32(rv)); }
  }
  let et = PA[i * 8u + 5u] * HO[i * 4u] + PA[i * 8u + 6u] + e + LRO[i * 8u] + LRO[i * 8u + 1u];
  FE[i] = vec4f(-g, et);
  if (nonfinite(g.x) || nonfinite(g.y) || nonfinite(g.z) || nonfinite(et)) { atomicOr(&ST[1], 4u); }
}
`;
}

// One half of a BAOAB Langevin step (one workgroup), as browser-simulation.mjs takes it in float64:
// 'B' ends step s = ST[2] (the second half kick with F(x_s), none at s = 0; the centre-of-mass
// velocity out; the kinetic energy), 'A' starts step s + 1 (half kick, centre-of-mass velocity out;
// half drift; friction and noise, its centre-of-mass part out; half drift) and sets ST[2] = s + 1.
// Neither moves anything once ST[1] holds a fault, so the state stays the last good one. The noise
// is a hash of (seed, step, atom, axis): the same whatever the steps per submission.
export function mdWGSL(phase) {
  return DD('MU.zero') + /* wgsl */ `
struct MD { n: u32, seed: u32, zero: u32, pad: u32, h: f32, decay: f32, ns: f32, inv_m: f32 }
@group(0) @binding(0) var<uniform> MU: MD;
@group(0) @binding(1) var<storage, read_write> POS: array<vec4f>;
@group(0) @binding(2) var<storage, read_write> XL: array<vec4f>;
@group(0) @binding(3) var<storage, read_write> V: array<vec4f>;
@group(0) @binding(4) var<storage, read> FE: array<vec4f>;
@group(0) @binding(5) var<storage, read> AM: array<vec4f>;
@group(0) @binding(6) var<storage, read_write> ST: array<atomic<u32>, 8>;
var<workgroup> w_p: array<vec4f, 256>;
var<workgroup> w_q: array<vec4f, 256>;
var<workgroup> w_u: u32;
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
fn reduce(t: u32) {
  workgroupBarrier();
  for (var h = 128u; h > 0u; h = h >> 1u) {
    if (t < h) { w_p[t] += w_p[t + h]; w_q[t] += w_q[t + h]; }
    workgroupBarrier();
  }
}
@compute @workgroup_size(256)
fn main(@builtin(local_invocation_index) t: u32) {
  if (t == 0u) { w_u = atomicLoad(&ST[1]); }
  if (workgroupUniformLoad(&w_u) != 0u) { return; }
  let n = MU.n;
  ${phase === 'B' ? /* wgsl */ `let kick = atomicLoad(&ST[2]) > 0u;
  var p = vec4f(0.0);
  for (var i = t; i < n; i += 256u) {
    var v = V[i].xyz;
    if (kick) { v += MU.h * FE[i].xyz * AM[i].x; V[i] = vec4f(v, 0.0); }
    p += vec4f(AM[i].z * v, 0.0);
  }
  w_p[t] = p; w_q[t] = vec4f(0.0);
  reduce(t);
  var vcm = vec3f(0.0);
  if (kick) { vcm = w_p[0].xyz * MU.inv_m; }
  workgroupBarrier();
  var ke = 0.0;
  for (var i = t; i < n; i += 256u) {
    let v = V[i].xyz - vcm;
    if (kick) { V[i] = vec4f(v, 0.0); }
    ke += 0.5 * AM[i].z * dot(v, v);
  }
  w_p[t] = vec4f(ke, 0.0, 0.0, 0.0);
  reduce(t);
  if (t == 0u) { atomicStore(&ST[3], bitcast<u32>(w_p[0].x)); }` : /* wgsl */ `let s = atomicLoad(&ST[2]) + 1u;
  var p = vec4f(0.0); var q = vec4f(0.0);
  for (var i = t; i < n; i += 256u) {
    let am = AM[i];
    let v = V[i].xyz + MU.h * FE[i].xyz * am.x;
    V[i] = vec4f(v, 0.0);
    p += vec4f(am.z * v, 0.0);
    q += vec4f(am.z * am.y * gauss3(s, i), 0.0);
  }
  w_p[t] = p; w_q[t] = q;
  reduce(t);
  let vcm = w_p[0].xyz * MU.inv_m; let ncm = w_q[0].xyz * MU.inv_m;
  for (var i = t; i < n; i += 256u) {
    let am = AM[i];
    var v = V[i].xyz - vcm;
    let nz = am.y * gauss3(s, i) - ncm;
    var x = POS[i].xyz; var xl = XL[i].xyz;
    for (var c = 0u; c < 3u; c++) {
      var xd = dd_add(vec2f(x[c], xl[c]), vec2f(MU.h * v[c], 0.0));
      let vc = MU.decay * v[c] + MU.ns * nz[c];
      xd = dd_add(xd, vec2f(MU.h * vc, 0.0));
      x[c] = xd.x; xl[c] = xd.y; v[c] = vc;
    }
    POS[i] = vec4f(x, 0.0); XL[i] = vec4f(xl, 0.0); V[i] = vec4f(v, 0.0);
  }
  if (t == 0u) { atomicStore(&ST[2], s); }`}
}
`;
}
