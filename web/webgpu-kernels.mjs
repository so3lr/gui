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
`;
}

// real spherical harmonics of degrees 1-4 (values alone; used only by general layer-0 fallback)
const YLM24V_WGSL = /* wgsl */ `
fn vm(a: f32, b: f32) -> f32 { return a * b; }
fn vs(a: f32, s: f32) -> f32 { return a * s; }
fn vsu(a: f32, b: f32) -> f32 { return a - b; }
fn vcs(a: f32, c: f32) -> f32 { return a + c; }
fn ylm24v(ux: f32, uy: f32, uz: f32) -> array<f32, 24> {
  let x = ux; let y = uy; let z = uz;
  let xx = vm(x, x); let yy = vm(y, y); let zz = vm(z, z);
  var o: array<f32, 24>;
  o[0] = vs(y, ${YK.c1});
  o[1] = vs(z, ${YK.c1});
  o[2] = vs(x, ${YK.c1});
  o[3] = vs(vm(x, y), ${YK.a2});
  o[4] = vs(vm(y, z), ${YK.a2});
  o[5] = vs(vcs(vs(zz, 3.0), -1.0), ${YK.b2});
  o[6] = vs(vm(x, z), ${YK.a2});
  o[7] = vs(vsu(xx, yy), ${YK.c2});
  o[8] = vs(vm(y, vsu(vs(xx, 3.0), yy)), ${YK.d0});
  o[9] = vs(vm(vm(x, y), z), ${YK.d1});
  o[10] = vs(vm(y, vcs(vs(zz, 5.0), -1.0)), ${YK.d2});
  o[11] = vs(vsu(vs(vm(zz, z), 5.0), vs(z, 3.0)), ${YK.d3});
  o[12] = vs(vm(x, vcs(vs(zz, 5.0), -1.0)), ${YK.d2});
  o[13] = vs(vm(vsu(xx, yy), z), ${YK.d5});
  o[14] = vs(vm(x, vsu(xx, vs(yy, 3.0))), ${YK.d0});
  o[15] = vs(vm(vm(x, y), vsu(xx, yy)), ${YK.e0});
  o[16] = vs(vm(vm(y, vsu(vs(xx, 3.0), yy)), z), ${YK.e1});
  o[17] = vs(vm(vm(x, y), vcs(vs(zz, 7.0), -1.0)), ${YK.e2});
  o[18] = vs(vm(y, vsu(vs(vm(zz, z), 7.0), vs(z, 3.0))), ${YK.e3});
  o[19] = vs(vcs(vsu(vs(vm(zz, zz), 35.0), vs(zz, 30.0)), 3.0), ${YK.e4});
  o[20] = vs(vm(x, vsu(vs(vm(zz, z), 7.0), vs(z, 3.0))), ${YK.e3});
  o[21] = vs(vm(vsu(xx, yy), vcs(vs(zz, 7.0), -1.0)), ${YK.e6});
  o[22] = vs(vm(vm(x, vsu(xx, vs(yy, 3.0))), z), ${YK.e1});
  o[23] = vs(vsu(vm(xx, vsu(xx, vs(yy, 3.0))), vm(yy, vsu(vs(xx, 3.0), yy))), ${YK.e8});
  return o;
}
`;

// the sum over the workgroup's F threads (every thread gets it); call in uniform control flow. V: f32,
// or a vector of one value per atom (the post blocks' tiles). Uses subgroupAdd + 1 barrier.
const WSUMV = (V) => /* wgsl */ `
var<workgroup> w_red: array<${V}, NH>;
fn wsum(v: ${V}, t: u32) -> ${V} {
  let sg = subgroupAdd(v);
  if ((t & 31u) == 0u) { w_red[t >> 5u] = sg; }
  workgroupBarrier();
  var r = w_red[0];
  for (var h = 1u; h < NH; h++) { r += w_red[h]; }
  workgroupBarrier();
  return r;
}
`;
const WSUM = WSUMV('f32');

const ATTN_COMMON = (d, poly = true) => {
  const o = attnOffsets(d);
  const f16Tab = Boolean(d.f16);
  const f16Store = Boolean(d.f16 && d.store);
  const otab4 = Math.ceil(o.total / 8) * 2;
  return /* wgsl */ `
const OWA1 = ${o.wa1}u; const OBA1 = ${o.ba1}u; const OWB1 = ${o.wb1}u; const OBB1 = ${o.bb1}u;
const OWA2 = ${o.wa2}u; const OBA2 = ${o.ba2}u; const OWB2 = ${o.wb2}u; const OBB2 = ${o.bb2}u;
const OWBT1 = ${o.wbt1}u; const OWBT2 = ${o.wbt2}u;
const OCDEG = ${o.cdeg}u;
${poly ? (f16Store ? `// With d.f16 && d.store, the immutable radial cubic table [NODES - 1, F, 2] vec4<f16> is appended
// to the layer's attention weight buffer W at OTAB4 (2 vec4<f16> loads per lookup), while TAB holds
// only the dynamic per-slot stored filters [N K F] and scores [N K NH] as vec2<f16> from FWO2 = 0.
const OTAB4 = ${otab4}u;
const FWO2 = 0u;
fn radialPolyVal(rt: f32, f: u32) -> vec2f {
  let tt = rt * INV_SP;
  let i0 = u32(clamp(floor(tt), 0.0, f32(NODES - 2u)));
  let u = tt - f32(i0);
  let b = OTAB4 + (i0 * F + f) * 2u;
  let c1 = vec4f(R4(b)); let c2 = vec4f(R4(b + 1u));
  return vec2f(fma(u, fma(u, fma(u, c1.w * (1.0 / 4096.0), c1.z * (1.0 / 256.0)), c1.y), c1.x),
               fma(u, fma(u, fma(u, c2.w * (1.0 / 4096.0), c2.z * (1.0 / 256.0)), c2.y), c2.x));
}
fn radialPolyDeriv(rt: f32, f: u32) -> vec2f {
  let tt = rt * INV_SP;
  let i0 = u32(clamp(floor(tt), 0.0, f32(NODES - 2u)));
  let u = tt - f32(i0);
  let b = OTAB4 + (i0 * F + f) * 2u;
  let c1 = vec4f(R4(b)); let c2 = vec4f(R4(b + 1u));
  return vec2f(fma(u, fma(3.0 * u, c1.w * (1.0 / 4096.0), c1.z * (1.0 / 128.0)), c1.y),
               fma(u, fma(3.0 * u, c2.w * (1.0 / 4096.0), c2.z * (1.0 / 128.0)), c2.y)) * INV_SP;
}
fn radialPoly(rt: f32, f: u32) -> vec4f {
  let tt = rt * INV_SP;
  let i0 = u32(clamp(floor(tt), 0.0, f32(NODES - 2u)));
  let u = tt - f32(i0);
  let b = OTAB4 + (i0 * F + f) * 2u;
  let c1 = vec4f(R4(b)); let c2 = vec4f(R4(b + 1u));
  let c12 = c1.z * (1.0 / 256.0); let c13 = c1.w * (1.0 / 4096.0);
  let c22 = c2.z * (1.0 / 256.0); let c23 = c2.w * (1.0 / 4096.0);
  return vec4f(fma(u, fma(u, fma(u, c13, c12), c1.y), c1.x),
               fma(u, fma(u, fma(u, c23, c22), c2.y), c2.x),
               fma(u, fma(3.0 * u, c13, 2.0 * c12), c1.y) * INV_SP,
               fma(u, fma(3.0 * u, c23, 2.0 * c22), c2.y) * INV_SP);
}` : f16Tab ? `// Fallback when d.f16 && !d.store: radial table is bound at TAB as 4 x vec2<f16>.
const FWO2 = (NODES - 1u) * F * 4u;
fn radialPolyVal(rt: f32, f: u32) -> vec2f {
  let tt = rt * INV_SP;
  let i0 = u32(clamp(floor(tt), 0.0, f32(NODES - 2u)));
  let u = tt - f32(i0);
  let b = (i0 * F + f) * 4u;
  let c1a = vec2f(TAB[b]); let c1b = vec2f(TAB[b + 1u]);
  let c2a = vec2f(TAB[b + 2u]); let c2b = vec2f(TAB[b + 3u]);
  return vec2f(fma(u, fma(u, fma(u, c1b.y * (1.0 / 4096.0), c1b.x * (1.0 / 256.0)), c1a.y), c1a.x),
               fma(u, fma(u, fma(u, c2b.y * (1.0 / 4096.0), c2b.x * (1.0 / 256.0)), c2a.y), c2a.x));
}
fn radialPolyDeriv(rt: f32, f: u32) -> vec2f {
  let tt = rt * INV_SP;
  let i0 = u32(clamp(floor(tt), 0.0, f32(NODES - 2u)));
  let u = tt - f32(i0);
  let b = (i0 * F + f) * 4u;
  let c1y = f32(TAB[b].y); let c1b = vec2f(TAB[b + 1u]);
  let c2y = f32(TAB[b + 2u].y); let c2b = vec2f(TAB[b + 3u]);
  return vec2f(fma(u, fma(3.0 * u, c1b.y * (1.0 / 4096.0), c1b.x * (1.0 / 128.0)), c1y),
               fma(u, fma(3.0 * u, c2b.y * (1.0 / 4096.0), c2b.x * (1.0 / 128.0)), c2y)) * INV_SP;
}
fn radialPoly(rt: f32, f: u32) -> vec4f {
  let tt = rt * INV_SP;
  let i0 = u32(clamp(floor(tt), 0.0, f32(NODES - 2u)));
  let u = tt - f32(i0);
  let b = (i0 * F + f) * 4u;
  let c1a = vec2f(TAB[b]); let c1b = vec2f(TAB[b + 1u]);
  let c2a = vec2f(TAB[b + 2u]); let c2b = vec2f(TAB[b + 3u]);
  let c12 = c1b.x * (1.0 / 256.0); let c13 = c1b.y * (1.0 / 4096.0);
  let c22 = c2b.x * (1.0 / 256.0); let c23 = c2b.y * (1.0 / 4096.0);
  return vec4f(fma(u, fma(u, fma(u, c13, c12), c1a.y), c1a.x),
               fma(u, fma(u, fma(u, c23, c22), c2a.y), c2a.x),
               fma(u, fma(3.0 * u, c13, 2.0 * c12), c1a.y) * INV_SP,
               fma(u, fma(3.0 * u, c23, 2.0 * c22), c2a.y) * INV_SP);
}` : `// with d.store the layer's table buffer also keeps, after the cubic polynomial table, each slot's
// two filters without their radial parts packed as f16 pairs (pack2x16float) in [N K F/4] vec4f
// from FWO4. Layers >= 1 radial tables are [NODES - 1, F, 2] vec4f: (c10..c13), (c20..c23).
const FWO4 = (NODES - 1u) * 2u * F;
fn radialPolyVal(rt: f32, f: u32) -> vec2f {
  let tt = rt * INV_SP;
  let i0 = u32(clamp(floor(tt), 0.0, f32(NODES - 2u)));
  let u = tt - f32(i0);
  let b4 = (i0 * F + f) * 2u;
  let c1 = TAB[b4]; let c2 = TAB[b4 + 1u];
  return vec2f(fma(u, fma(u, fma(u, c1.w, c1.z), c1.y), c1.x),
               fma(u, fma(u, fma(u, c2.w, c2.z), c2.y), c2.x));
}
fn radialPoly(rt: f32, f: u32) -> vec4f {
  let tt = rt * INV_SP;
  let i0 = u32(clamp(floor(tt), 0.0, f32(NODES - 2u)));
  let u = tt - f32(i0);
  let b4 = (i0 * F + f) * 2u;
  let c1 = TAB[b4]; let c2 = TAB[b4 + 1u];
  return vec4f(fma(u, fma(u, fma(u, c1.w, c1.z), c1.y), c1.x),
               fma(u, fma(u, fma(u, c2.w, c2.z), c2.y), c2.x),
               fma(u, fma(3.0 * u, c1.w, 2.0 * c1.z), c1.y) * INV_SP,
               fma(u, fma(3.0 * u, c2.w, 2.0 * c2.z), c2.y) * INV_SP);
}`) : `// Layer 0's fallback keeps the Hermite [NODES, 4, F] layout: (w1, w2, dw1/drt, dw2/drt)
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
}`}
`;
};

// IDX = nbr [N K] | rev [N K] | cnt [N];  P = ce rt ux uy uz per slot;  X = q1 k1 v1 q2 k2 per atom
// O = mx [N F] | mev [N M]. 2D register-tiled W_b matmul: each thread computes 4 features x (4*QPT)
// slots of one filter (4x8 for PB=16, 4x4 for PB=8 or PB=4) using vec4f weight loads, parallel
// degree-specialized harmonics alongside EV->w_c, and vec4f cubic Horner radial lookups.
export function attnFwdWGSL(d) {
  const PB4 = d.PB / 4;
  const QPT = Math.max(1, d.PB / 8);
  const NSG_SLOTS = PB4 / QPT;
  const qpts = [...Array(QPT).keys()];
  const hdeg = headDegrees(d);
  const useF16 = Boolean(d.f16);
  const symHi = Boolean(d.symHi && d.store && useF16);
  const V4 = useF16 ? 'vec4<f16>' : 'vec4f';
  return (useF16 ? 'enable f16;\n' : '') + common(d) + ATTN_COMMON(d, true) + /* wgsl */ `
@group(0) @binding(1) var<storage, read> W4: array<${V4}>;
@group(0) @binding(2) var<storage, ${d.store ? 'read_write' : 'read'}> TAB: array<${useF16 ? 'vec2<f16>' : 'vec4f'}>;
@group(0) @binding(3) var<storage, read> IDX: array<i32>;
@group(0) @binding(4) var<storage, read> P: array<f32>;
@group(0) @binding(5) var<storage, read> X: array<${useF16 ? 'vec4<f16>' : 'f32'}>;
@group(0) @binding(6) var<storage, read> EV: array<${useF16 ? 'f16' : 'f32'}>;
@group(0) @binding(7) var<storage, read_write> O: array<f32>;${useF16 ? '\n@group(0) @binding(8) var<storage, read> Q2G: array<vec2<f16>>;' : ''}

fn Wf(idx: u32) -> f32 { return ${useF16 ? 'f32(W4[idx >> 2u][idx & 3u])' : 'W4[idx >> 2u][idx & 3u]'}; }
${useF16 && d.store ? 'fn R4(idx: u32) -> vec4<f16> { return W4[idx]; }' : ''}

var<private> HDEG: array<u32, ${d.NH}> = array<u32, ${d.NH}>(${hdeg.map((v) => v + 'u').join(', ')});
var<workgroup> w_evi: array<f32, M>;
var<workgroup> w_j: array<u32, PB>;
var<workgroup> w_ce: array<f32, PB>;
var<workgroup> w_rt: array<f32, PB>;
var<workgroup> w_y: array<${useF16 ? 'f16' : 'f32'}, ${d.PB * d.M}>;
var<workgroup> w_c: array<f32, ${d.PB * d.NH}>;
var<workgroup> w_hv: array<${V4}, ${d.PB * 2 * d.SH / 4}>;   // [filter][s][slot / 4]
var<workgroup> w_fw: array<${V4}, ${Math.min(d.PB, 8) * 2 * d.F / 4}>;
var<workgroup> w_a2: array<f32, ${d.PB * d.NH}>;
var<workgroup> w_cs: vec2u;
const PB4 = ${PB4}u;
const F4 = ${d.F / 4}u;

fn write_ylm_deg(deg: u32, ux: f32, uy: f32, uz: f32, dst: u32) {
  let x = ux; let y = uy; let z = uz;
  if (deg == 1u) {
    w_y[dst] = ${useF16 ? 'f16' : 'f32'}(y * ${YK.c1}); w_y[dst + 1u] = ${useF16 ? 'f16' : 'f32'}(z * ${YK.c1}); w_y[dst + 2u] = ${useF16 ? 'f16' : 'f32'}(x * ${YK.c1});
  } else if (deg == 2u) {
    let xx = x * x; let yy = y * y; let zz = z * z;
    w_y[dst] = ${useF16 ? 'f16' : 'f32'}((x * y) * ${YK.a2}); w_y[dst + 1u] = ${useF16 ? 'f16' : 'f32'}((y * z) * ${YK.a2}); w_y[dst + 2u] = ${useF16 ? 'f16' : 'f32'}((3.0 * zz - 1.0) * ${YK.b2});
    w_y[dst + 3u] = ${useF16 ? 'f16' : 'f32'}((x * z) * ${YK.a2}); w_y[dst + 4u] = ${useF16 ? 'f16' : 'f32'}((xx - yy) * ${YK.c2});
  } else if (deg == 3u) {
    let xx = x * x; let yy = y * y; let zz = z * z;
    w_y[dst] = ${useF16 ? 'f16' : 'f32'}((y * (3.0 * xx - yy)) * ${YK.d0}); w_y[dst + 1u] = ${useF16 ? 'f16' : 'f32'}((x * y * z) * ${YK.d1});
    w_y[dst + 2u] = ${useF16 ? 'f16' : 'f32'}((y * (5.0 * zz - 1.0)) * ${YK.d2}); w_y[dst + 3u] = ${useF16 ? 'f16' : 'f32'}((5.0 * zz * z - 3.0 * z) * ${YK.d3});
    w_y[dst + 4u] = ${useF16 ? 'f16' : 'f32'}((x * (5.0 * zz - 1.0)) * ${YK.d2}); w_y[dst + 5u] = ${useF16 ? 'f16' : 'f32'}(((xx - yy) * z) * ${YK.d5});
    w_y[dst + 6u] = ${useF16 ? 'f16' : 'f32'}((x * (xx - 3.0 * yy)) * ${YK.d0});
  } else {
    let xx = x * x; let yy = y * y; let zz = z * z;
    w_y[dst] = ${useF16 ? 'f16' : 'f32'}((x * y * (xx - yy)) * ${YK.e0}); w_y[dst + 1u] = ${useF16 ? 'f16' : 'f32'}((y * (3.0 * xx - yy) * z) * ${YK.e1});
    w_y[dst + 2u] = ${useF16 ? 'f16' : 'f32'}((x * y * (7.0 * zz - 1.0)) * ${YK.e2}); w_y[dst + 3u] = ${useF16 ? 'f16' : 'f32'}((y * (7.0 * zz * z - 3.0 * z)) * ${YK.e3});
    w_y[dst + 4u] = ${useF16 ? 'f16' : 'f32'}((35.0 * zz * zz - 30.0 * zz + 3.0) * ${YK.e4}); w_y[dst + 5u] = ${useF16 ? 'f16' : 'f32'}((x * (7.0 * zz * z - 3.0 * z)) * ${YK.e3});
    w_y[dst + 6u] = ${useF16 ? 'f16' : 'f32'}(((xx - yy) * (7.0 * zz - 1.0)) * ${YK.e6}); w_y[dst + 7u] = ${useF16 ? 'f16' : 'f32'}((x * (xx - 3.0 * yy) * z) * ${YK.e1});
    w_y[dst + 8u] = ${useF16 ? 'f16' : 'f32'}((xx * (xx - 3.0 * yy) - yy * (3.0 * xx - yy)) * ${YK.e8});
  }
}

@compute @workgroup_size(${d.F})
fn main(@builtin(workgroup_id) wg: vec3u, @builtin(local_invocation_index) t: u32) {
  let i = atom_id(wg);
  let N = UD.n; let K = UD.k;
  if (i >= N) { return; }
  let f = t; let h = t / G;
  if (t < M) { w_evi[t] = ${useF16 ? 'f32(EV[i * M + t])' : 'EV[i * M + t]'}; }
  if (t == 0u) {
    let c = u32(IDX[2u * N * K + i]);
    var lo = 0u;
    ${symHi ? `var hi = c;
    while (lo < hi) {
      let mid = (lo + hi) >> 1u;
      if (u32(IDX[i * K + mid]) < i) { lo = mid + 1u; } else { hi = mid; }
    }` : ''}
    w_cs = vec2u(c, lo);
  }
  let cs = workgroupUniformLoad(&w_cs);
  let cnt = cs.x;
  if (cs.y >= cnt) {
    O[i * F + f] = 0.0;
    if (t < M) { O[N * F + i * M + t] = 0.0; }
    return;
  }
  ${useF16 ? 'let q1f = f32(X[i * F + f].w); let q2f = f32(Q2G[i * F + f].x);'
    : 'let q1f = X[(i * 5u + 0u) * F + f]; let q2f = X[(i * 5u + 3u) * F + f];'}
  let fg = t % F4;
  let sg = (t / F4) % ${NSG_SLOTS}u;
  let fc = t / (F4 * ${NSG_SLOTS}u);
  let active_mm = fc < 2u;
  let obb4 = select(OBB1, OBB2, fc == 1u) >> 2u;
  let owb4 = select(OWB1, OWB2, fc == 1u) >> 2u;
  let bb4 = select(${useF16 ? 'vec4<f16>(0.0h)' : 'vec4f(0.0)'}, W4[obb4 + fg], active_mm);
  var mx = 0.0; var mev = 0.0;
  for (var base = cs.y; base < cnt; base += PB) {
    let nq_blk = min(PB, cnt - base);
    let pb4_act = (nq_blk + 3u) >> 2u;
    let pb_act = pb4_act * 4u;
    if (t < nq_blk) {
      let a = i * K + base + t;
      w_j[t] = u32(IDX[a]);
      w_ce[t] = P[a * 5u];
      w_rt[t] = P[a * 5u + 1u];
    }
    if (t < pb_act * NH) {
      let q = t / NH; let e = t % NH; let k = base + q;
      var s = 0.0;
      if (k < cnt) {
        let j = u32(IDX[i * K + k]);
        for (var m = MOFF[e]; m < MOFF[e + 1u]; m++) { let dd = ${useF16 ? 'f32(EV[j * M + m])' : 'EV[j * M + m]'} - w_evi[m]; s += dd * dd; }
      }
      w_c[t] = s * Wf(OCDEG + e);
    } else if (t >= PB * NH && t < (PB + nq_blk) * NH) {
      let idx = t - PB * NH; let q = idx / NH; let e = idx % NH;
      let a = i * K + base + q;
      write_ylm_deg(HDEG[e], P[a * 5u + 2u], P[a * 5u + 3u], P[a * 5u + 4u], q * M + MOFF[e]);
    }
    workgroupBarrier();
    // the filters' hidden layers, four slots per vector (only active 4-slot groups)
    for (var idx = t; idx < 2u * SH * pb4_act; idx += F) {
      let cs_i = idx / pb4_act; let rem4 = idx % pb4_act; let q0 = 4u * rem4;
      let c = cs_i / SH; let s = cs_i % SH;
      let owa = select(OWA1, OWA2, c == 1u); let oba = select(OBA1, OBA2, c == 1u);
      var z = vec4f(Wf(oba + s));
      for (var e = 0u; e < NH; e++) {
        z += vec4f(w_c[q0 * NH + e], w_c[(q0 + 1u) * NH + e], w_c[(q0 + 2u) * NH + e], w_c[(q0 + 3u) * NH + e]) * Wf(owa + e * SH + s);
      }
      w_hv[cs_i * PB4 + rem4] = ${useF16 ? 'vec4<f16>(z / (1.0 + exp(-z)))' : 'z / (1.0 + exp(-z))'};
    }
    workgroupBarrier();
    ${QPT === 2 ? `let twoHalf = nq_blk > 8u;
    var r0_0 = bb4; var r0_1 = bb4; var r0_2 = bb4; var r0_3 = bb4;
    var r1_0 = bb4; var r1_1 = bb4; var r1_2 = bb4; var r1_3 = bb4;
    if (active_mm) {
      if (twoHalf && (2u + sg) < pb4_act) {
        for (var s = 0u; s < SH; s++) {
          let w4 = W4[owb4 + s * F4 + fg];
          let hb = (fc * SH + s) * PB4 + sg;
          let h0 = w_hv[hb]; let h1 = w_hv[hb + 2u];
          r0_0 = fma(${V4}(h0.x), w4, r0_0); r0_1 = fma(${V4}(h0.y), w4, r0_1);
          r0_2 = fma(${V4}(h0.z), w4, r0_2); r0_3 = fma(${V4}(h0.w), w4, r0_3);
          r1_0 = fma(${V4}(h1.x), w4, r1_0); r1_1 = fma(${V4}(h1.y), w4, r1_1);
          r1_2 = fma(${V4}(h1.z), w4, r1_2); r1_3 = fma(${V4}(h1.w), w4, r1_3);
        }
      } else if (sg < pb4_act) {
        for (var s = 0u; s < SH; s++) {
          let w4 = W4[owb4 + s * F4 + fg];
          let h0 = w_hv[(fc * SH + s) * PB4 + sg];
          r0_0 = fma(${V4}(h0.x), w4, r0_0); r0_1 = fma(${V4}(h0.y), w4, r0_1);
          r0_2 = fma(${V4}(h0.z), w4, r0_2); r0_3 = fma(${V4}(h0.w), w4, r0_3);
        }
      }
      if (sg < pb4_act) {
        let qs = sg * 4u;
        w_fw[((qs + 0u) * 2u + fc) * F4 + fg] = r0_0;
        w_fw[((qs + 1u) * 2u + fc) * F4 + fg] = r0_1;
        w_fw[((qs + 2u) * 2u + fc) * F4 + fg] = r0_2;
        w_fw[((qs + 3u) * 2u + fc) * F4 + fg] = r0_3;
      }
    }
    workgroupBarrier();
    let nql0 = min(8u, nq_blk);
    for (var ql = 0u; ql < nql0; ql++) {
      let q = ql;
      let j = w_j[q]; let ce = w_ce[q];
      let rad = radialPolyVal(w_rt[q], f);
      let w1p = ${useF16 ? 'f32(w_fw[(ql * 2u + 0u) * F4 + (f >> 2u)][f & 3u])' : 'w_fw[(ql * 2u + 0u) * F4 + (f >> 2u)][f & 3u]'};
      let w2p = ${useF16 ? 'f32(w_fw[(ql * 2u + 1u) * F4 + (f >> 2u)][f & 3u])' : 'w_fw[(ql * 2u + 1u) * F4 + (f >> 2u)][f & 3u]'};
      let w1 = w1p + rad.x; let w2 = w2p + rad.y;${d.store ? (useF16 ? `
      TAB[FWO2 + (i * K + base + q) * F + f] = vec2<f16>(vec2f(${symHi ? 'w1, w2' : 'w1p, w2p'}));` : `
      let pk = bitcast<f32>(pack2x16float(vec2f(w1p, w2p)));
      let p1 = subgroupShuffleXor(pk, 1u); let p2 = subgroupShuffleXor(pk, 2u); let p3 = subgroupShuffleXor(pk, 3u);
      if ((f & 3u) == 0u) { TAB[FWO4 + (i * K + base + q) * F4 + (f >> 2u)] = vec4f(pk, p1, p2, p3); }`) : ''}
      ${useF16 ? 'let xj = vec4f(X[j * F + f]); let k1j = xj.x; let v1j = xj.y; let k2j = xj.z;'
        : 'let k1j = X[(j * 5u + 1u) * F + f]; let v1j = X[(j * 5u + 2u) * F + f]; let k2j = X[(j * 5u + 4u) * F + f];'}
      let s12 = subgroupAdd(vec2f(q1f * w1 * k1j, q2f * w2 * k2j));
      mx += ce * s12.x * v1j;
      if ((t % G) == 0u) {
        w_a2[q * NH + h] = ce * s12.y;${symHi ? `
        TAB[FWO2 + N * K * F + ((i * K + base + q) * NH + h)] = vec2<f16>(s12);` : ''}
      }
    }
    workgroupBarrier();
    if (twoHalf) {
      if (active_mm && (2u + sg) < pb4_act) {
        let qs = sg * 4u;
        w_fw[((qs + 0u) * 2u + fc) * F4 + fg] = r1_0;
        w_fw[((qs + 1u) * 2u + fc) * F4 + fg] = r1_1;
        w_fw[((qs + 2u) * 2u + fc) * F4 + fg] = r1_2;
        w_fw[((qs + 3u) * 2u + fc) * F4 + fg] = r1_3;
      }
      workgroupBarrier();
      let nql1 = nq_blk - 8u;
      for (var ql = 0u; ql < nql1; ql++) {
        let q = 8u + ql;
        let j = w_j[q]; let ce = w_ce[q];
        let rad = radialPolyVal(w_rt[q], f);
        let w1p = ${useF16 ? 'f32(w_fw[(ql * 2u + 0u) * F4 + (f >> 2u)][f & 3u])' : 'w_fw[(ql * 2u + 0u) * F4 + (f >> 2u)][f & 3u]'};
        let w2p = ${useF16 ? 'f32(w_fw[(ql * 2u + 1u) * F4 + (f >> 2u)][f & 3u])' : 'w_fw[(ql * 2u + 1u) * F4 + (f >> 2u)][f & 3u]'};
        let w1 = w1p + rad.x; let w2 = w2p + rad.y;${d.store ? (useF16 ? `
        TAB[FWO2 + (i * K + base + q) * F + f] = vec2<f16>(vec2f(${symHi ? 'w1, w2' : 'w1p, w2p'}));` : `
        let pk = bitcast<f32>(pack2x16float(vec2f(w1p, w2p)));
        let p1 = subgroupShuffleXor(pk, 1u); let p2 = subgroupShuffleXor(pk, 2u); let p3 = subgroupShuffleXor(pk, 3u);
        if ((f & 3u) == 0u) { TAB[FWO4 + (i * K + base + q) * F4 + (f >> 2u)] = vec4f(pk, p1, p2, p3); }`) : ''}
        ${useF16 ? 'let xj = vec4f(X[j * F + f]); let k1j = xj.x; let v1j = xj.y; let k2j = xj.z;'
          : 'let k1j = X[(j * 5u + 1u) * F + f]; let v1j = X[(j * 5u + 2u) * F + f]; let k2j = X[(j * 5u + 4u) * F + f];'}
        let s12 = subgroupAdd(vec2f(q1f * w1 * k1j, q2f * w2 * k2j));
        mx += ce * s12.x * v1j;
        if ((t % G) == 0u) {
          w_a2[q * NH + h] = ce * s12.y;${symHi ? `
          TAB[FWO2 + N * K * F + ((i * K + base + q) * NH + h)] = vec2<f16>(s12);` : ''}
        }
      }
      workgroupBarrier();
    }` : `var r0_0 = bb4; var r0_1 = bb4; var r0_2 = bb4; var r0_3 = bb4;
    if (active_mm && sg < pb4_act) {
      for (var s = 0u; s < SH; s++) {
        let w4 = W4[owb4 + s * F4 + fg];
        let h4 = w_hv[(fc * SH + s) * PB4 + sg];
        r0_0 = fma(${V4}(h4.x), w4, r0_0); r0_1 = fma(${V4}(h4.y), w4, r0_1);
        r0_2 = fma(${V4}(h4.z), w4, r0_2); r0_3 = fma(${V4}(h4.w), w4, r0_3);
      }
      let qs = sg * 4u;
      w_fw[((qs + 0u) * 2u + fc) * F4 + fg] = r0_0;
      w_fw[((qs + 1u) * 2u + fc) * F4 + fg] = r0_1;
      w_fw[((qs + 2u) * 2u + fc) * F4 + fg] = r0_2;
      w_fw[((qs + 3u) * 2u + fc) * F4 + fg] = r0_3;
    }
    workgroupBarrier();
    for (var ql = 0u; ql < nq_blk; ql++) {
      let q = ql;
      let j = w_j[q]; let ce = w_ce[q];
      let rad = radialPolyVal(w_rt[q], f);
      let w1p = ${useF16 ? 'f32(w_fw[(ql * 2u + 0u) * F4 + (f >> 2u)][f & 3u])' : 'w_fw[(ql * 2u + 0u) * F4 + (f >> 2u)][f & 3u]'};
      let w2p = ${useF16 ? 'f32(w_fw[(ql * 2u + 1u) * F4 + (f >> 2u)][f & 3u])' : 'w_fw[(ql * 2u + 1u) * F4 + (f >> 2u)][f & 3u]'};
      let w1 = w1p + rad.x; let w2 = w2p + rad.y;${d.store ? (useF16 ? `
      TAB[FWO2 + (i * K + base + q) * F + f] = vec2<f16>(vec2f(${symHi ? 'w1, w2' : 'w1p, w2p'}));` : `
      let pk = bitcast<f32>(pack2x16float(vec2f(w1p, w2p)));
      let p1 = subgroupShuffleXor(pk, 1u); let p2 = subgroupShuffleXor(pk, 2u); let p3 = subgroupShuffleXor(pk, 3u);
      if ((f & 3u) == 0u) { TAB[FWO4 + (i * K + base + q) * F4 + (f >> 2u)] = vec4f(pk, p1, p2, p3); }`) : ''}
      ${useF16 ? 'let xj = vec4f(X[j * F + f]); let k1j = xj.x; let v1j = xj.y; let k2j = xj.z;'
        : 'let k1j = X[(j * 5u + 1u) * F + f]; let v1j = X[(j * 5u + 2u) * F + f]; let k2j = X[(j * 5u + 4u) * F + f];'}
      let s12 = subgroupAdd(vec2f(q1f * w1 * k1j, q2f * w2 * k2j));
      mx += ce * s12.x * v1j;
      if ((t % G) == 0u) {
        w_a2[q * NH + h] = ce * s12.y;${symHi ? `
        TAB[FWO2 + N * K * F + ((i * K + base + q) * NH + h)] = vec2<f16>(s12);` : ''}
      }
    }
    workgroupBarrier();`}
    if (t < M) {
      let e = MDA[t];
      for (var q = 0u; q < nq_blk; q++) { mev += w_a2[q * NH + e] * f32(w_y[q * M + t]); }
    }
    workgroupBarrier();
  }
  O[i * F + f] = mx;
  if (t < M) { O[N * F + i * M + t] = mev; }
}
`;
}

// Lower-triangle companion to symHi attnFwdWGSL (j < i slots): reuses the symmetric full filters
// (w1, w2) already computed and stored by partner j (j < i) in TAB[FWO4 + (j * K + rev) * F4],
// completely skipping EV loads, spherical filter MLPs (W_a, W_b), and radial table lookups.
export function attnFwdLoWGSL(d) {
  const hdeg = headDegrees(d);
  const PBL = 16;
  return 'enable f16;\n' + common(d) + /* wgsl */ `
const FWO2 = 0u;
const F4 = ${d.F / 4}u;
const PBL = ${PBL}u;
@group(0) @binding(1) var<storage, read_write> TAB: array<vec2<f16>>;
@group(0) @binding(2) var<storage, read> IDX: array<i32>;
@group(0) @binding(3) var<storage, read> P: array<f32>;
@group(0) @binding(4) var<storage, read> X: array<vec4<f16>>;
@group(0) @binding(5) var<storage, read_write> O: array<f32>;
@group(0) @binding(6) var<storage, read> Q2G: array<vec2<f16>>;

var<private> HDEG: array<u32, ${d.NH}> = array<u32, ${d.NH}>(${hdeg.map((v) => v + 'u').join(', ')});
var<workgroup> w_j: array<u32, ${PBL}>;
var<workgroup> w_fslot: array<u32, ${PBL}>;
var<workgroup> w_ce: array<f32, ${PBL}>;
var<workgroup> w_y: array<f32, ${PBL * d.M}>;
var<workgroup> w_a2: array<f32, ${PBL * d.NH}>;
var<workgroup> w_s12: array<vec2<f16>, ${PBL * d.NH}>;
var<workgroup> w_split: u32;

fn write_ylm_deg(deg: u32, ux: f32, uy: f32, uz: f32, dst: u32) {
  let x = ux; let y = uy; let z = uz;
  if (deg == 1u) {
    w_y[dst] = y * ${YK.c1}; w_y[dst + 1u] = z * ${YK.c1}; w_y[dst + 2u] = x * ${YK.c1};
  } else if (deg == 2u) {
    let xx = x * x; let yy = y * y; let zz = z * z;
    w_y[dst] = (x * y) * ${YK.a2}; w_y[dst + 1u] = (y * z) * ${YK.a2}; w_y[dst + 2u] = (3.0 * zz - 1.0) * ${YK.b2};
    w_y[dst + 3u] = (x * z) * ${YK.a2}; w_y[dst + 4u] = (xx - yy) * ${YK.c2};
  } else if (deg == 3u) {
    let xx = x * x; let yy = y * y; let zz = z * z;
    w_y[dst] = (y * (3.0 * xx - yy)) * ${YK.d0}; w_y[dst + 1u] = (x * y * z) * ${YK.d1};
    w_y[dst + 2u] = (y * (5.0 * zz - 1.0)) * ${YK.d2}; w_y[dst + 3u] = (5.0 * zz * z - 3.0 * z) * ${YK.d3};
    w_y[dst + 4u] = (x * (5.0 * zz - 1.0)) * ${YK.d2}; w_y[dst + 5u] = ((xx - yy) * z) * ${YK.d5};
    w_y[dst + 6u] = (x * (xx - 3.0 * yy)) * ${YK.d0};
  } else {
    let xx = x * x; let yy = y * y; let zz = z * z;
    w_y[dst] = (x * y * (xx - yy)) * ${YK.e0}; w_y[dst + 1u] = (y * (3.0 * xx - yy) * z) * ${YK.e1};
    w_y[dst + 2u] = (x * y * (7.0 * zz - 1.0)) * ${YK.e2}; w_y[dst + 3u] = (y * (7.0 * zz * z - 3.0 * z)) * ${YK.e3};
    w_y[dst + 4u] = (35.0 * zz * zz - 30.0 * zz + 3.0) * ${YK.e4}; w_y[dst + 5u] = (x * (7.0 * zz * z - 3.0 * z)) * ${YK.e3};
    w_y[dst + 6u] = ((xx - yy) * (7.0 * zz - 1.0)) * ${YK.e6}; w_y[dst + 7u] = (x * (xx - 3.0 * yy) * z) * ${YK.e1};
    w_y[dst + 8u] = (xx * (xx - 3.0 * yy) - yy * (3.0 * xx - yy)) * ${YK.e8};
  }
}

@compute @workgroup_size(${d.F})
fn main(@builtin(workgroup_id) wg: vec3u, @builtin(local_invocation_index) t: u32) {
  let i = atom_id(wg);
  let N = UD.n; let K = UD.k;
  if (i >= N) { return; }
  if (t == 0u) {
    let c = u32(IDX[2u * N * K + i]);
    var lo = 0u; var hi = c;
    while (lo < hi) {
      let mid = (lo + hi) >> 1u;
      if (u32(IDX[i * K + mid]) < i) { lo = mid + 1u; } else { hi = mid; }
    }
    w_split = lo;
  }
  let split = workgroupUniformLoad(&w_split);
  if (split == 0u) { return; }
  let f = t; let h = t / G;
  let q1f = f32(X[i * F + f].w); let q2f = f32(Q2G[i * F + f].x);
  var mx = 0.0; var mev = 0.0;
  for (var base = 0u; base < split; base += PBL) {
    if (t < PBL) {
      let k = base + t; let ok = k < split; let a = i * K + k;
      let j = select(i, u32(IDX[a]), ok);
      let rv = select(-1, IDX[N * K + a], ok);
      w_j[t] = j;
      w_fslot[t] = select(0u, j * K + u32(max(rv, 0)), ok && rv >= 0);
      w_ce[t] = select(0.0, P[a * 5u], ok);
    } else if (t < PBL + PBL * NH) {
      let idx = t - PBL; let q = idx / NH; let e = idx % NH;
      let k = base + q; let dst = q * M + MOFF[e];
      if (k < split) {
        let a = i * K + k;
        write_ylm_deg(HDEG[e], P[a * 5u + 2u], P[a * 5u + 3u], P[a * 5u + 4u], dst);
      } else { for (var m = MOFF[e]; m < MOFF[e + 1u]; m++) { w_y[q * M + m] = 0.0; } }
    }
    workgroupBarrier();
    let nq = min(PBL, split - base);
    for (var q = 0u; q < nq; q++) {
      let j = w_j[q]; let ce = w_ce[q];
      let wp = vec2f(TAB[FWO2 + w_fslot[q] * F + f]);
      let xj = vec4f(X[j * F + f]);
      let s12 = subgroupAdd(vec2f(q1f * wp.x * xj.x, q2f * wp.y * xj.z));
      mx += ce * s12.x * xj.y;
      if ((t % G) == 0u) {
        w_a2[q * NH + h] = ce * s12.y;
        w_s12[q * NH + h] = vec2<f16>(s12);
      }
    }
    workgroupBarrier();
    if (t < M) {
      let e = MDA[t];
      for (var q = 0u; q < nq; q++) { mev += w_a2[q * NH + e] * w_y[q * M + t]; }
    } else if (t >= 64u && t < 64u + nq * NH) {
      let idx = t - 64u;
      TAB[FWO2 + N * K * F + (i * K + base) * NH + idx] = w_s12[idx];
    }
    workgroupBarrier();
  }
  O[i * F + f] += mx;
  if (t < M) { O[N * F + i * M + t] += mev; }
}
`;
}

// GI = gmx [N F] | gmev [N M];  GX = gq1 gk1 gv1 gq2 gk2 [N 5F];  GEV [N M];
// SGA (written on firstBwd, added to on earlier layers): gce grt and the M harmonics' cotangents.
// Parallel degree-specialized ga2 (PB * NH threads), parallel W_a^T across all F threads, vec4f
// cubic Horner radial lookups, and (on L with shader-f16) f16 W and w_gwv for 2x weight bandwidth.
export function attnBwdWGSL(d) {
  const PB4 = d.PB / 4;
  const q4s = [...Array(PB4).keys()];
  const F4 = d.F / 4;
  const op = d.firstBwd ? '=' : '+=';
  const useF16 = Boolean(d.f16);
  const sym = Boolean(d.sym && d.store && useF16);
  const PBL = 16;
  const maxPB = sym ? Math.max(d.PB, PBL) : d.PB;
  const use2x8 = d.F === 256 || useF16;
  const hdeg = headDegrees(d);
  const pick = (v) => (PB4 === 1 ? `${v}_0` : `select(${v}_0, ${v}_1, q >= 4u)`);
  const watShift = PB4 === 1 ? 5 : 4;
  const watLanes = 1 << watShift;
  return (useF16 ? 'enable f16;\n' : '') + common(d) + ATTN_COMMON(d, true) + /* wgsl */ `
const PB4 = ${PB4}u;
const F4 = ${F4}u;
const SGS = ${d.M + 2}u;
const M2 = ${d.M / 2}u;
var<private> HDEG: array<u32, ${d.NH}> = array<u32, ${d.NH}>(${hdeg.map((v) => v + 'u').join(', ')});
@group(0) @binding(1) var<storage, read> W: array<${useF16 ? 'vec4<f16>' : use2x8 ? 'vec2f' : 'f32'}>;
@group(0) @binding(2) var<storage, read> TAB: array<${useF16 ? 'vec2<f16>' : 'vec4f'}>;
@group(0) @binding(3) var<storage, read> IDX: array<i32>;
@group(0) @binding(4) var<storage, read> P: array<f32>;
@group(0) @binding(5) var<storage, read> X: array<${useF16 ? 'vec4<f16>' : 'f32'}>;
@group(0) @binding(6) var<storage, read> EV: array<${useF16 ? 'f16' : 'f32'}>;
@group(0) @binding(7) var<storage, read> GI: array<${useF16 ? 'vec2<f16>' : 'f32'}>;
@group(0) @binding(8) var<storage, read_write> GX: array<${useF16 ? 'f16' : 'f32'}>;
@group(0) @binding(9) var<storage, read_write> GEV: array<f32>;
@group(0) @binding(10) var<storage, read_write> SG: array<${useF16 ? 'u32' : 'f32'}>;

${useF16 ? `fn Wf(idx: u32) -> f32 { return f32(W[idx >> 2u][idx & 3u]); }
fn W4f(idx4: u32) -> vec4f { return vec4f(W[idx4]); }
${d.store ? 'fn R4(idx: u32) -> vec4<f16> { return W[idx]; }' : ''}` :
use2x8 ? `fn Wf(idx: u32) -> f32 { return W[idx >> 1u][idx & 1u]; }
fn W4f(idx4: u32) -> vec4f { return vec4f(W[idx4 * 2u], W[idx4 * 2u + 1u]); }` :
`fn Wf(idx: u32) -> f32 { return W[idx]; }
fn W4f(idx4: u32) -> vec4f { let b = idx4 * 4u; return vec4f(W[b], W[b + 1u], W[b + 2u], W[b + 3u]); }`}
fn GIm(N: u32, p: u32, m: u32) -> f32 {
  ${useF16 ? 'let idx = p * M + m; return f32(GI[N * F + (idx >> 1u)][idx & 1u]);' : 'return GI[N * F + p * M + m];'}
}

var<workgroup> w_evi: array<f32, M>;
var<workgroup> w_gmevi: array<f32, M>;
var<workgroup> w_j: array<u32, ${maxPB}>;
var<workgroup> w_ce: array<f32, ${maxPB}>;
var<workgroup> w_rt: array<f32, ${maxPB}>;
var<workgroup> w_diff: array<${useF16 && d.store ? 'f16' : 'f32'}, ${d.PB * d.M}>;
var<workgroup> w_c: array<f32, ${d.PB * d.NH}>;
var<workgroup> w_ga2: array<vec2f, ${maxPB * d.NH}>;
var<workgroup> w_zv: array<${useF16 && d.store ? 'vec4<f16>' : 'vec4f'}, ${d.PB * 2 * d.SH / 4}>;
${d.store ? '' : `var<workgroup> w_hv: array<vec4f, ${d.PB * 2 * d.SH / 4}>;`}
var<workgroup> w_gwv: array<${useF16 ? 'vec4<f16>' : 'vec4f'}, ${d.PB * 2 * d.F / 4}>;
var<workgroup> w_hd: array<vec4f, ${maxPB * d.NH}>;
${sym ? `var<workgroup> w_s: array<vec4<f16>, ${d.PB * d.NH}>;` : ''}
var<workgroup> w_gc: array<f32, ${d.PB * d.NH}>;
var<workgroup> w_cs: vec2u;

fn ga2_deg(deg: u32, ux: f32, uy: f32, uz: f32, m0: u32, p: u32, N: u32) -> vec2f {
  let x = ux; let y = uy; let z = uz;
  if (deg == 1u) {
    let y0 = y * ${YK.c1}; let y1 = z * ${YK.c1}; let y2 = x * ${YK.c1};
    return vec2f(w_gmevi[m0] * y0 + w_gmevi[m0 + 1u] * y1 + w_gmevi[m0 + 2u] * y2,
                 -(GIm(N, p, m0) * y0 + GIm(N, p, m0 + 1u) * y1 + GIm(N, p, m0 + 2u) * y2));
  } else if (deg == 2u) {
    let xx = x * x; let yy = y * y; let zz = z * z;
    let y0 = (x * y) * ${YK.a2}; let y1 = (y * z) * ${YK.a2}; let y2 = (3.0 * zz - 1.0) * ${YK.b2};
    let y3 = (x * z) * ${YK.a2}; let y4 = (xx - yy) * ${YK.c2};
    return vec2f(w_gmevi[m0] * y0 + w_gmevi[m0 + 1u] * y1 + w_gmevi[m0 + 2u] * y2 + w_gmevi[m0 + 3u] * y3 + w_gmevi[m0 + 4u] * y4,
                 GIm(N, p, m0) * y0 + GIm(N, p, m0 + 1u) * y1 + GIm(N, p, m0 + 2u) * y2 + GIm(N, p, m0 + 3u) * y3 + GIm(N, p, m0 + 4u) * y4);
  } else if (deg == 3u) {
    let xx = x * x; let yy = y * y; let zz = z * z;
    let y0 = (y * (3.0 * xx - yy)) * ${YK.d0}; let y1 = (x * y * z) * ${YK.d1};
    let y2 = (y * (5.0 * zz - 1.0)) * ${YK.d2}; let y3 = (5.0 * zz * z - 3.0 * z) * ${YK.d3};
    let y4 = (x * (5.0 * zz - 1.0)) * ${YK.d2}; let y5 = ((xx - yy) * z) * ${YK.d5};
    let y6 = (x * (xx - 3.0 * yy)) * ${YK.d0};
    return vec2f(w_gmevi[m0] * y0 + w_gmevi[m0 + 1u] * y1 + w_gmevi[m0 + 2u] * y2 + w_gmevi[m0 + 3u] * y3 + w_gmevi[m0 + 4u] * y4 + w_gmevi[m0 + 5u] * y5 + w_gmevi[m0 + 6u] * y6,
                 -(GIm(N, p, m0) * y0 + GIm(N, p, m0 + 1u) * y1 + GIm(N, p, m0 + 2u) * y2 + GIm(N, p, m0 + 3u) * y3 + GIm(N, p, m0 + 4u) * y4 + GIm(N, p, m0 + 5u) * y5 + GIm(N, p, m0 + 6u) * y6));
  }
  let xx = x * x; let yy = y * y; let zz = z * z;
  let y0 = (x * y * (xx - yy)) * ${YK.e0}; let y1 = (y * (3.0 * xx - yy) * z) * ${YK.e1};
  let y2 = (x * y * (7.0 * zz - 1.0)) * ${YK.e2}; let y3 = (y * (7.0 * zz * z - 3.0 * z)) * ${YK.e3};
  let y4 = (35.0 * zz * zz - 30.0 * zz + 3.0) * ${YK.e4}; let y5 = (x * (7.0 * zz * z - 3.0 * z)) * ${YK.e3};
  let y6 = ((xx - yy) * (7.0 * zz - 1.0)) * ${YK.e6}; let y7 = (x * (xx - 3.0 * yy) * z) * ${YK.e1};
  let y8 = (xx * (xx - 3.0 * yy) - yy * (3.0 * xx - yy)) * ${YK.e8};
  return vec2f(w_gmevi[m0] * y0 + w_gmevi[m0 + 1u] * y1 + w_gmevi[m0 + 2u] * y2 + w_gmevi[m0 + 3u] * y3 + w_gmevi[m0 + 4u] * y4 + w_gmevi[m0 + 5u] * y5 + w_gmevi[m0 + 6u] * y6 + w_gmevi[m0 + 7u] * y7 + w_gmevi[m0 + 8u] * y8,
               GIm(N, p, m0) * y0 + GIm(N, p, m0 + 1u) * y1 + GIm(N, p, m0 + 2u) * y2 + GIm(N, p, m0 + 3u) * y3 + GIm(N, p, m0 + 4u) * y4 + GIm(N, p, m0 + 5u) * y5 + GIm(N, p, m0 + 6u) * y6 + GIm(N, p, m0 + 7u) * y7 + GIm(N, p, m0 + 8u) * y8);
}

@compute @workgroup_size(${d.F})
fn main(@builtin(workgroup_id) wg: vec3u, @builtin(local_invocation_index) t: u32) {
  let i = atom_id(wg);
  let N = UD.n; let K = UD.k;
  if (i >= N) { return; }
  let f = t; let h = t / G;
  ${useF16 ? `let xi = vec4f(X[i * F + f]); let k1i = xi.x; let v1i = xi.y; let k2i = xi.z; let q1i = xi.w;
  let qgi = vec2f(GI[i * F + f]); let q2i = qgi.x; let gmxi = qgi.y;` :
  `let q1i = X[(i * 5u + 0u) * F + f]; let k1i = X[(i * 5u + 1u) * F + f]; let v1i = X[(i * 5u + 2u) * F + f];
  let q2i = X[(i * 5u + 3u) * F + f]; let k2i = X[(i * 5u + 4u) * F + f];
  let gmxi = GI[i * F + f];`}
  ${use2x8 ? `let fc = t / (2u * SH); let sh2 = t % (2u * SH); let hp = sh2 >> 2u; let kl = sh2 & 3u;
  let owbt2 = (select(OWBT1, OWBT2, fc == 1u) >> ${useF16 ? 2 : 1}u) + sh2;` :
  `let tc = t / (2u * SH); let ts = (t % (2u * SH)) / 2u; let th = t % 2u;
  let owbt = select(OWBT1, OWBT2, tc == 1u) + th * (F / 2u) * SH + ts;`}
  if (t < M) { w_evi[t] = ${useF16 ? 'f32(EV[i * M + t])' : 'EV[i * M + t]'}; w_gmevi[t] = GIm(N, i, t); }
  if (t == 0u) {
    let c = u32(IDX[2u * N * K + i]);
    var lo = 0u;
    ${sym ? `var hi = c;
    while (lo < hi) {
      let mid = (lo + hi) >> 1u;
      if (u32(IDX[i * K + mid]) < i) { lo = mid + 1u; } else { hi = mid; }
    }` : ''}
    w_cs = vec2u(c, lo);
  }
  let cs = workgroupUniformLoad(&w_cs);
  let cnt = cs.x; let split = cs.y;
  var gq1 = 0.0; var gk1 = 0.0; var gv1 = 0.0; var gq2 = 0.0; var gk2 = 0.0; var gev = 0.0;
  for (var base = split; base < cnt; base += PB) {
    if (t < PB) {
      let k = base + t; let ok = k < cnt;
      let a = i * K + k;
      w_j[t] = select(i, u32(IDX[a]), ok);
      w_ce[t] = select(0.0, P[a * 5u], ok);
      w_rt[t] = select(RC, P[a * 5u + 1u], ok);
    }
    if (t < PB * NH) {
      let q = t / NH; let e = t % NH; let k = base + q;
      var s = 0.0;
      if (k < cnt) {
        let j = u32(IDX[i * K + k]);
        for (var m = MOFF[e]; m < MOFF[e + 1u]; m++) {
          let dd = ${useF16 ? 'f32(EV[j * M + m])' : 'EV[j * M + m]'} - w_evi[m];
          w_diff[q * M + m] = ${useF16 && d.store ? 'f16(dd)' : 'dd'};
          s += dd * dd;
        }
      } else {
        for (var m = MOFF[e]; m < MOFF[e + 1u]; m++) { w_diff[q * M + m] = ${useF16 && d.store ? '0.0h' : '0.0'}; }
      }
      w_c[t] = s * Wf(OCDEG + e);
    } else if (t >= F - PB * NH) {
      let idx = t - (F - PB * NH); let q = idx / NH; let e = idx % NH;
      let k = base + q;
      if (k < cnt) {
        let a = i * K + k;
        let j = u32(IDX[a]);
        w_ga2[idx] = ga2_deg(HDEG[e], P[a * 5u + 2u], P[a * 5u + 3u], P[a * 5u + 4u], MOFF[e], j, N);${sym ? `
        let so = TAB[FWO2 + N * K * F + a * NH + e];
        let rv = IDX[N * K + a];
        let sp1 = select(0.0h, TAB[FWO2 + N * K * F + (j * K + u32(max(rv, 0))) * NH + e].x, rv >= 0);
        w_s[idx] = vec4<f16>(so.x, so.y, sp1, 0.0h);` : ''}
      } else { w_ga2[idx] = vec2f(0.0);${sym ? ' w_s[idx] = vec4<f16>(0.0h);' : ''} }
    }
    workgroupBarrier();
    for (var idx = t; idx < 2u * SH * PB4; idx += F) {
      let cs = idx / PB4; let q0 = 4u * (idx % PB4); let c = cs / SH; let s = cs % SH;
      let owa = select(OWA1, OWA2, c == 1u); let oba = select(OBA1, OBA2, c == 1u);
      var z = vec4f(Wf(oba + s));
      for (var e = 0u; e < NH; e++) {
        z += vec4f(w_c[q0 * NH + e], w_c[(q0 + 1u) * NH + e], w_c[(q0 + 2u) * NH + e], w_c[(q0 + 3u) * NH + e]) * Wf(owa + e * SH + s);
      }
      w_zv[idx] = ${useF16 && d.store ? 'vec4<f16>(z)' : 'z'};${d.store ? '' : ' w_hv[idx] = z / (1.0 + exp(-z));'}
    }
    workgroupBarrier();${d.store ? '' : `
    // 2D 4x4 recompute of w1, w2 into w_gwv when filters are not stored
    {
      let fg = t % F4;
      let sg = (t / F4) % PB4;
      let fc2 = t / (F4 * PB4);
      let active_mm = fc2 < 2u;
      let obb4 = select(OBB1, OBB2, fc2 == 1u) >> 2u;
      let owb4 = select(OWB1, OWB2, fc2 == 1u) >> 2u;
      var r0 = select(vec4f(0.0), W4f(obb4 + fg), active_mm);
      var r1 = r0; var r2 = r0; var r3 = r0;
      if (active_mm) {
        for (var s = 0u; s < SH; s++) {
          let w4 = W4f(owb4 + s * F4 + fg);
          let h4 = w_hv[(fc2 * SH + s) * PB4 + sg];
          r0 = fma(vec4f(h4.x), w4, r0); r1 = fma(vec4f(h4.y), w4, r1);
          r2 = fma(vec4f(h4.z), w4, r2); r3 = fma(vec4f(h4.w), w4, r3);
        }
        w_gwv[((sg * 4u + 0u) * 2u + fc2) * F4 + fg] = ${useF16 ? 'vec4<f16>(r0)' : 'r0'};
        w_gwv[((sg * 4u + 1u) * 2u + fc2) * F4 + fg] = ${useF16 ? 'vec4<f16>(r1)' : 'r1'};
        w_gwv[((sg * 4u + 2u) * 2u + fc2) * F4 + fg] = ${useF16 ? 'vec4<f16>(r2)' : 'r2'};
        w_gwv[((sg * 4u + 3u) * 2u + fc2) * F4 + fg] = ${useF16 ? 'vec4<f16>(r3)' : 'r3'};
      }
    }
    workgroupBarrier();
    ${q4s.map((k) => {
      const rd = (slot, filt) => {
        const ex = `w_gwv[((${slot}u)*2u${filt ? '+1u' : ''})*F4+(f>>2u)][f&3u]`;
        return useF16 ? `f32(${ex})` : ex;
      };
      return `let w1_${k} = vec4f(${rd(k * 4, 0)}, ${rd(k * 4 + 1, 0)}, ${rd(k * 4 + 2, 0)}, ${rd(k * 4 + 3, 0)});
    let w2_${k} = vec4f(${rd(k * 4, 1)}, ${rd(k * 4 + 1, 1)}, ${rd(k * 4 + 2, 1)}, ${rd(k * 4 + 3, 1)});`;
    }).join('\n    ')}
    workgroupBarrier();`}
    for (var q4 = 0u; q4 < PB4; q4++) {
      var gw1v = ${useF16 ? 'vec4<f16>(0.0h)' : 'vec4f(0.0)'}; var gw2v = ${useF16 ? 'vec4<f16>(0.0h)' : 'vec4f(0.0)'};
      for (var ql = 0u; ql < 4u; ql++) {
        let q = q4 * 4u + ql;
        if (base + q < cnt) {
          let p = w_j[q]; let ce = w_ce[q];
          ${sym ? `let drad = radialPolyDeriv(w_rt[q], f);
          let wp = vec2f(TAB[FWO2 + (i * K + base + q) * F + f]);
          let w1 = wp.x; let w2 = wp.y;` :
          `let rad = radialPoly(w_rt[q], f);
          ${d.store ? (useF16 ? `let wp = vec2f(TAB[FWO2 + (i * K + base + q) * F + f]);` : `let wp = unpack2x16float(bitcast<u32>(TAB[FWO4 + (i * K + base + q) * F4 + (f >> 2u)][f & 3u]));`) + `
          let w1 = wp.x + rad.x; let w2 = wp.y + rad.y;` :
          `let w1 = ${pick('w1')}[ql] + rad.x; let w2 = ${pick('w2')}[ql] + rad.y;`}`}
          ${useF16 ? `let xp = vec4f(X[p * F + f]); let k1p = xp.x; let v1p = xp.y; let k2p = xp.z; let q1p = xp.w;
          let qgp = vec2f(GI[p * F + f]); let q2p = qgp.x; let gmxp = qgp.y;` :
          `let q1p = X[(p * 5u + 0u) * F + f]; let k1p = X[(p * 5u + 1u) * F + f]; let v1p = X[(p * 5u + 2u) * F + f];
          let q2p = X[(p * 5u + 3u) * F + f]; let k2p = X[(p * 5u + 4u) * F + f];
          let gmxp = GI[p * F + f];`}
          ${sym ? `let sv = vec4f(w_s[q * NH + h]); let s1o = sv.x; let s2o = sv.y; let s1p = sv.z;` : ''}${sym ? `
          let ga1 = subgroupAdd(vec2f(gmxi * v1p, gmxp * v1i));
          let ga1o = ga1.x; let ga1p = ga1.y;
          let ga2 = w_ga2[q * NH + h];
          let go1 = ce * ga1o; let go2 = ce * ga2.x; let gp1 = ce * ga1p; let gp2 = ce * ga2.y;
          gq1 += go1 * w1 * k1p; gq2 += go2 * w2 * k2p;
          gk1 += gp1 * q1p * w1; gk2 += gp2 * q2p * w2;
          gv1 += ce * s1p * gmxp;
          let gw1 = go1 * q1i * k1p + gp1 * q1p * k1i; let gw2 = go2 * q2i * k2p + gp2 * q2p * k2i;
          gw1v[ql] = f16(gw1); gw2v[ql] = f16(gw2);
          let gr = subgroupAdd(gw1 * drad.x + gw2 * drad.y);
          if ((t % G) == 0u) { w_hd[q * NH + h] = vec4f(gr, ga1o * s1o + ga2.x * s2o, ce * s2o, 0.0); }` :
          `let r4 = subgroupAdd(vec4f(q1i * w1 * k1p, q2i * w2 * k2p, gmxi * v1p, gmxp * v1i));
          let s1o = r4.x; let s2o = r4.y; let ga1o = r4.z; let ga1p = r4.w;
          let ga2 = w_ga2[q * NH + h];
          let go1 = ce * ga1o; let go2 = ce * ga2.x; let gp1 = ce * ga1p; let gp2 = ce * ga2.y;
          gq1 += go1 * w1 * k1p; gq2 += go2 * w2 * k2p;
          gk1 += gp1 * q1p * w1; gk2 += gp2 * q2p * w2;
          let gwo1 = go1 * q1i * k1p; let gwo2 = go2 * q2i * k2p;
          let gw1 = gwo1 + gp1 * q1p * k1i; let gw2 = gwo2 + gp2 * q2p * k2i;
          gw1v[ql] = ${useF16 ? 'f16(gw1)' : 'gw1'};
          gw2v[ql] = ${useF16 ? 'f16(gw2)' : 'gw2'};
          let r2 = subgroupAdd(vec2f(q1p * w1 * k1i, gwo1 * rad.z + gwo2 * rad.w));
          gv1 += ce * r2.x * gmxp;
          if ((t % G) == 0u) { w_hd[q * NH + h] = vec4f(r2.y, ga1o * s1o + ga2.x * s2o, ce * s2o, 0.0); }`}
        } else if ((t % G) == 0u) { w_hd[q * NH + h] = vec4f(0.0); }
      }
      ${use2x8 ? `w_gwv[q4 * F + f] = gw1v; w_gwv[(PB4 + q4) * F + f] = gw2v;` :
      `w_gwv[f * PB4 + q4] = gw1v; w_gwv[(F + f) * PB4 + q4] = gw2v;`}
    }
    workgroupBarrier();
    ${use2x8 ? `{
      ${q4s.map((k) => useF16 ? `var a0_${k} = vec4<f16>(0.0h); var a1_${k} = vec4<f16>(0.0h);` : `var a0_${k} = vec4f(0.0); var a1_${k} = vec4f(0.0);`).join(' ')}
      let gbase = fc * PB4 * F;
      ${useF16 ? `for (var iter2 = 0u; iter2 < F / 8u; iter2++) {
        let w = W[owbt2 + iter2 * (2u * SH)];
        let ff0 = iter2 * 8u + kl; let ff1 = ff0 + 4u;
        ${q4s.map((k) => `{
          let g0 = w_gwv[gbase + ${k}u * F + ff0]; let g1 = w_gwv[gbase + ${k}u * F + ff1];
          a0_${k} = fma(g0, vec4<f16>(w.x), a0_${k}); a1_${k} = fma(g0, vec4<f16>(w.y), a1_${k});
          a0_${k} = fma(g1, vec4<f16>(w.z), a0_${k}); a1_${k} = fma(g1, vec4<f16>(w.w), a1_${k});
        }`).join('\n        ')}
      }` : `for (var iter = 0u; iter < F / 4u; iter++) {
        let w = W[owbt2 + iter * (2u * SH)];
        let ff = iter * 4u + kl;
        ${q4s.map((k) => `{ let g = w_gwv[gbase + ${k}u * F + ff]; a0_${k} = fma(g, vec4f(w.x), a0_${k}); a1_${k} = fma(g, vec4f(w.y), a1_${k}); }`).join('\n        ')}
      }`}
      ${q4s.map((k) => `a0_${k} += subgroupShuffleXor(a0_${k}, 1u); a1_${k} += subgroupShuffleXor(a1_${k}, 1u);
      a0_${k} += subgroupShuffleXor(a0_${k}, 2u); a1_${k} += subgroupShuffleXor(a1_${k}, 2u);
      if (kl == 0u) {
        let s0 = fc * SH + hp * 2u;
        { let zi = (s0 + 0u) * PB4 + ${k}u; let z = ${useF16 && d.store ? 'vec4f(w_zv[zi])' : 'w_zv[zi]'}; let sg = 1.0 / (1.0 + exp(-z)); ${d.store ? 'w_zv' : 'w_hv'}[zi] = ${useF16 && d.store ? 'vec4<f16>(' : ''}${useF16 ? 'vec4f(a0_' + k + ')' : 'a0_' + k} * sg * (1.0 + z * (1.0 - sg))${useF16 && d.store ? ')' : ''}; }
        { let zi = (s0 + 1u) * PB4 + ${k}u; let z = ${useF16 && d.store ? 'vec4f(w_zv[zi])' : 'w_zv[zi]'}; let sg = 1.0 / (1.0 + exp(-z)); ${d.store ? 'w_zv' : 'w_hv'}[zi] = ${useF16 && d.store ? 'vec4<f16>(' : ''}${useF16 ? 'vec4f(a1_' + k + ')' : 'a1_' + k} * sg * (1.0 + z * (1.0 - sg))${useF16 && d.store ? ')' : ''}; }
      }`).join('\n      ')}
    }` : `{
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
          let z = ${useF16 && d.store ? 'vec4f(w_zv[zi])' : 'w_zv[zi]'}; let sg = 1.0 / (1.0 + exp(-z));
          ${d.store ? 'w_zv' : 'w_hv'}[zi] = ${useF16 && d.store ? 'vec4<f16>(' : ''}tot * sg * (1.0 + z * (1.0 - sg))${useF16 && d.store ? ')' : ''};
        }
      }`).join('\n      ')}
    }`}
    workgroupBarrier();
    {
      let outId = t >> ${watShift}u; let laneW = t & ${watLanes - 1}u;
      let e = outId / PB4; let k = outId % PB4;
      var s = vec4f(0.0);
      for (var u = laneW; u < SH; u += ${watLanes}u) {
        s += ${d.store ? (useF16 ? 'vec4f(w_zv[u * PB4 + k])' : 'w_zv[u * PB4 + k]') : 'w_hv[u * PB4 + k]'} * Wf(OWA1 + e * SH + u) + ${d.store ? (useF16 ? 'vec4f(w_zv[(SH + u) * PB4 + k])' : 'w_zv[(SH + u) * PB4 + k]') : 'w_hv[(SH + u) * PB4 + k]'} * Wf(OWA2 + e * SH + u);
      }
      ${watLanes === 32 ? 's = subgroupAdd(s);' : 's += subgroupShuffleXor(s, 1u); s += subgroupShuffleXor(s, 2u); s += subgroupShuffleXor(s, 4u); s += subgroupShuffleXor(s, 8u);'}
      if (laneW == 0u) { for (var c = 0u; c < 4u; c++) { w_gc[(4u * k + c) * NH + e] = s[c]; } }
    }
    if (t < PB) {
      let k = base + t;
      if (k < cnt) {
        let a = i * K + k;
        var grt = 0.0; var gce = 0.0;
        for (var e = 0u; e < NH; e++) { let hd = w_hd[t * NH + e]; grt += hd.x; gce += hd.y; }
        ${useF16 ? (d.firstBwd
          ? 'SG[2u * a] = bitcast<u32>(gce); SG[2u * a + 1u] = bitcast<u32>(grt);'
          : 'SG[2u * a] = bitcast<u32>(bitcast<f32>(SG[2u * a]) + gce); SG[2u * a + 1u] = bitcast<u32>(bitcast<f32>(SG[2u * a + 1u]) + grt);')
          : `SG[a * SGS] ${op} gce; SG[a * SGS + 1u] ${op} grt;`}
      }
    }
    ${useF16 ? `for (var idx = t; idx < PB * M2; idx += F) {
      let q = idx / M2; let p = idx % M2; let m0 = 2u * p;
      if (base + q < cnt) {
        let du = vec2f(w_hd[q * NH + MDA[m0]].z * w_gmevi[m0], w_hd[q * NH + MDA[m0 + 1u]].z * w_gmevi[m0 + 1u]);
        let dst = 2u * N * K + (i * K + base + q) * M2 + p;
        SG[dst] = ${d.firstBwd ? 'pack2x16float(du)' : 'pack2x16float(unpack2x16float(SG[dst]) + du)'};
      }
    }` : `for (var idx = t; idx < PB * M; idx += F) {
      let q = idx / M; let m = idx % M;
      if (base + q < cnt) { SG[(i * K + base + q) * SGS + 2u + m] ${op} w_hd[q * NH + MDA[m]].z * w_gmevi[m]; }
    }`}
    workgroupBarrier();
    ${sym ? `if (t < PB * NH) {
      let q = t / NH; let e = t % NH;
      if (base + q < cnt) { GEV[N * M + (i * K + base + q) * NH + e] = w_gc[t]; }
    }` : ''}
    if (t < M) {
      let e = MDA[t]; let cd = -2.0 * Wf(OCDEG + e);
      for (var q = 0u; q < PB; q++) { gev += cd * ${useF16 && d.store ? 'f32(w_diff[q * M + t])' : 'w_diff[q * M + t]'} * w_gc[q * NH + e]; }
    }
    workgroupBarrier();
  }${sym ? `
  // Lower-triangle partners (j < i): reuse stored symmetric filters from (j, rev), skipping EV,
  // radial table lookups, W_a, W_b^T, and W_a^T completely (16 slots per block).
  const PBL = ${PBL}u;
  for (var base = 0u; base < split; base += PBL) {
    let nq = min(PBL, split - base);
    if (t < PBL) {
      let k = base + t; let ok = k < split; let a = i * K + k;
      let j = select(i, u32(IDX[a]), ok);
      let rv = select(-1, IDX[N * K + a], ok);
      w_j[t] = j;
      w_ce[t] = select(0.0, P[a * 5u], ok);
      w_rt[t] = bitcast<f32>(select(0u, j * K + u32(max(rv, 0)), ok && rv >= 0));
    } else if (t < PBL + PBL * NH) {
      let idx = t - PBL; let q = idx / NH; let e = idx % NH;
      let k = base + q;
      if (k < split) {
        let a = i * K + k;
        let j = u32(IDX[a]);
        w_ga2[idx] = ga2_deg(HDEG[e], P[a * 5u + 2u], P[a * 5u + 3u], P[a * 5u + 4u], MOFF[e], j, N);
        let so = TAB[FWO2 + N * K * F + a * NH + e];
        let rv = IDX[N * K + a];
        let sp1 = select(0.0h, TAB[FWO2 + N * K * F + (j * K + u32(max(rv, 0))) * NH + e].x, rv >= 0);
        w_gwv[idx] = vec4<f16>(so.x, so.y, sp1, 0.0h);
      } else { w_ga2[idx] = vec2f(0.0); w_gwv[idx] = vec4<f16>(0.0h); }
    }
    workgroupBarrier();
    for (var q = 0u; q < nq; q++) {
      let p = w_j[q]; let ce = w_ce[q]; let fslot = bitcast<u32>(w_rt[q]);
      let wp = vec2f(TAB[FWO2 + fslot * F + f]);
      let w1 = wp.x; let w2 = wp.y;
      let xp = vec4f(X[p * F + f]); let k1p = xp.x; let v1p = xp.y; let k2p = xp.z; let q1p = xp.w;
      let qgp = vec2f(GI[p * F + f]); let q2p = qgp.x; let gmxp = qgp.y;
      let sv = vec4f(w_gwv[q * NH + h]); let s1o = sv.x; let s2o = sv.y; let s1p = sv.z;
      let ga1 = subgroupAdd(vec2f(gmxi * v1p, gmxp * v1i));
      let ga1o = ga1.x; let ga1p = ga1.y;
      let ga2 = w_ga2[q * NH + h];
      let go1 = ce * ga1o; let go2 = ce * ga2.x; let gp1 = ce * ga1p; let gp2 = ce * ga2.y;
      gq1 += go1 * w1 * k1p; gq2 += go2 * w2 * k2p;
      gk1 += gp1 * q1p * w1; gk2 += gp2 * q2p * w2;
      gv1 += ce * s1p * gmxp;
      if ((t % G) == 0u) { w_hd[q * NH + h] = vec4f(0.0, ga1o * s1o + ga2.x * s2o, ce * s2o, 0.0); }
    }
    workgroupBarrier();
    if (t < nq) {
      let a = i * K + base + t;
      var gce = 0.0;
      for (var e = 0u; e < NH; e++) { gce += w_hd[t * NH + e].y; }
      ${d.firstBwd
        ? 'SG[2u * a] = bitcast<u32>(gce); SG[2u * a + 1u] = 0u;'
        : 'SG[2u * a] = bitcast<u32>(bitcast<f32>(SG[2u * a]) + gce);'}
    }
    for (var idx = t; idx < nq * M2; idx += F) {
      let q = idx / M2; let p = idx % M2; let m0 = 2u * p;
      let du = vec2f(w_hd[q * NH + MDA[m0]].z * w_gmevi[m0], w_hd[q * NH + MDA[m0 + 1u]].z * w_gmevi[m0 + 1u]);
      let dst = 2u * N * K + (i * K + base + q) * M2 + p;
      SG[dst] = ${d.firstBwd ? 'pack2x16float(du)' : 'pack2x16float(unpack2x16float(SG[dst]) + du)'};
    }
    workgroupBarrier();
  }` : ''}
  GX[(i * 5u + 0u) * F + f] = ${useF16 ? 'f16(gq1)' : 'gq1'}; GX[(i * 5u + 1u) * F + f] = ${useF16 ? 'f16(gk1)' : 'gk1'}; GX[(i * 5u + 2u) * F + f] = ${useF16 ? 'f16(gv1)' : 'gv1'};
  GX[(i * 5u + 3u) * F + f] = ${useF16 ? 'f16(gq2)' : 'gq2'}; GX[(i * 5u + 4u) * F + f] = ${useF16 ? 'f16(gk2)' : 'gk2'};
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
  return common(d) + YLM24V_WGSL + ATTN_COMMON(d, false) + /* wgsl */ `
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
  const useF16 = Boolean(d.f16);
  return (useF16 ? 'enable f16;\n' : '') + common(d) + YLM24V_WGSL + ATTN_COMMON(d, false) + /* wgsl */ `
const SGS = ${d.M + 2}u;
const M2 = ${d.M / 2}u;
@group(0) @binding(1) var<storage, read> TAB: array<f32>;
@group(0) @binding(2) var<storage, read> IDX: array<i32>;
@group(0) @binding(3) var<storage, read> P: array<f32>;
@group(0) @binding(4) var<storage, read> X: array<f32>;
@group(0) @binding(5) var<storage, read> GI: array<${useF16 ? 'f16' : 'f32'}>;
@group(0) @binding(6) var<storage, read_write> SG: array<${useF16 ? 'u32' : 'f32'}>;
fn GIf(idx: u32) -> f32 { return ${useF16 ? 'f32(GI[idx])' : 'GI[idx]'}; }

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
  let gmxi = GIf(${useF16 ? '2u * (i * F + f) + 1u' : 'i * F + f'});
  if (t < M) { w_gmevi[t] = GIf(${useF16 ? '2u * N * F' : 'N * F'} + i * M + t); }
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
        ${useF16
          ? 'SG[2u * a] = bitcast<u32>(bitcast<f32>(SG[2u * a]) + gce); SG[2u * a + 1u] = bitcast<u32>(bitcast<f32>(SG[2u * a + 1u]) + grt);'
          : 'SG[a * SGS] += gce; SG[a * SGS + 1u] += grt;'}
      }
    }
    ${useF16 ? `for (var idx = t; idx < PB * M2; idx += F) {
      let q = idx / M2; let p = idx % M2; let m0 = 2u * p;
      if (base + q < cnt) {
        let du = vec2f(w_hd[q * NH + MDA[m0]].z * w_gmevi[m0], w_hd[q * NH + MDA[m0 + 1u]].z * w_gmevi[m0 + 1u]);
        let dst = 2u * N * K + (i * K + base + q) * M2 + p;
        SG[dst] = pack2x16float(unpack2x16float(SG[dst]) + du);
      }
    }` : `for (var idx = t; idx < PB * M; idx += F) {
      let q = idx / M; let m = idx % M;
      if (base + q < cnt) { SG[(i * K + base + q) * SGS + 2u + m] += w_hd[q * NH + MDA[m]].z * w_gmevi[m]; }
    }`}
    // (no barrier: the next block writes w_hd only after its first)
  }
}
`;
}

// Layer 0 by element pairs. Per head, a pair's score is a function of distance for each pair of
// elements; PT holds per-interval cubic polynomial coefficients [zi zj][interval][head] as two
// contiguous vec4f rows: (c10..c13) and (c20..c23), evaluated via Horner (2 loads instead of 3).
// attn0PairFwd computes harmonics in parallel per degree and aggregates ce*s1 per element before
// multiplying XE (nt reads instead of cnt).
const PAIR_COMMON = /* wgsl */ `
const B0 = F / NH;
const NINT = NODES - 1u;
fn pairTVal(pz: u32, rt: f32, h: u32) -> vec2f {
  let tt = rt * INV_SP;
  let i0 = u32(clamp(floor(tt), 0.0, f32(NODES - 2u)));
  let u = tt - f32(i0);
  let o = 2u * ((pz * NINT + i0) * NH + h);
  let c1 = PT[o]; let c2 = PT[o + 1u];
  return vec2f(fma(u, fma(u, fma(u, c1.w, c1.z), c1.y), c1.x),
               fma(u, fma(u, fma(u, c2.w, c2.z), c2.y), c2.x));
}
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
  let nt = u32(UD.lr);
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

// O = mx [N F] | mev [N M]
export function attn0PairFwdWGSL(d) {
  const hdeg = headDegrees(d);
  return common(d) + PAIR_COMMON + /* wgsl */ `
var<private> HDEG: array<u32, ${d.NH}> = array<u32, ${d.NH}>(${hdeg.map((v) => v + 'u').join(', ')});
@group(0) @binding(1) var<storage, read> PT: array<vec4f>;
@group(0) @binding(2) var<storage, read> IDX: array<i32>;
@group(0) @binding(3) var<storage, read> P: array<f32>;
@group(0) @binding(4) var<storage, read> XE: array<f32>;
@group(0) @binding(5) var<storage, read> EL: array<u32>;
@group(0) @binding(6) var<storage, read_write> O: array<f32>;

var<workgroup> w_c1: array<f32, F>;
var<workgroup> w_a2: array<f32, F>;
var<workgroup> w_z: array<u32, B0>;
var<workgroup> w_el: array<f32, ${16 * d.NH}>;
var<workgroup> w_y: array<f32, ${(d.F / d.NH) * d.M}>;
var<workgroup> w_cnt: u32;

fn write_ylm_deg0(deg: u32, ux: f32, uy: f32, uz: f32, dst: u32) {
  let x = ux; let y = uy; let z = uz;
  if (deg == 1u) {
    w_y[dst] = y * ${YK.c1}; w_y[dst + 1u] = z * ${YK.c1}; w_y[dst + 2u] = x * ${YK.c1};
  } else if (deg == 2u) {
    let xx = x * x; let yy = y * y; let zz = z * z;
    w_y[dst] = (x * y) * ${YK.a2}; w_y[dst + 1u] = (y * z) * ${YK.a2}; w_y[dst + 2u] = (3.0 * zz - 1.0) * ${YK.b2};
    w_y[dst + 3u] = (x * z) * ${YK.a2}; w_y[dst + 4u] = (xx - yy) * ${YK.c2};
  } else if (deg == 3u) {
    let xx = x * x; let yy = y * y; let zz = z * z;
    w_y[dst] = (y * (3.0 * xx - yy)) * ${YK.d0}; w_y[dst + 1u] = (x * y * z) * ${YK.d1};
    w_y[dst + 2u] = (y * (5.0 * zz - 1.0)) * ${YK.d2}; w_y[dst + 3u] = (5.0 * zz * z - 3.0 * z) * ${YK.d3};
    w_y[dst + 4u] = (x * (5.0 * zz - 1.0)) * ${YK.d2}; w_y[dst + 5u] = ((xx - yy) * z) * ${YK.d5};
    w_y[dst + 6u] = (x * (xx - 3.0 * yy)) * ${YK.d0};
  } else {
    let xx = x * x; let yy = y * y; let zz = z * z;
    w_y[dst] = (x * y * (xx - yy)) * ${YK.e0}; w_y[dst + 1u] = (y * (3.0 * xx - yy) * z) * ${YK.e1};
    w_y[dst + 2u] = (x * y * (7.0 * zz - 1.0)) * ${YK.e2}; w_y[dst + 3u] = (y * (7.0 * zz * z - 3.0 * z)) * ${YK.e3};
    w_y[dst + 4u] = (35.0 * zz * zz - 30.0 * zz + 3.0) * ${YK.e4}; w_y[dst + 5u] = (x * (7.0 * zz * z - 3.0 * z)) * ${YK.e3};
    w_y[dst + 6u] = ((xx - yy) * (7.0 * zz - 1.0)) * ${YK.e6}; w_y[dst + 7u] = (x * (xx - 3.0 * yy) * z) * ${YK.e1};
    w_y[dst + 8u] = (xx * (xx - 3.0 * yy) - yy * (3.0 * xx - yy)) * ${YK.e8};
  }
}

@compute @workgroup_size(${d.F})
fn main(@builtin(workgroup_id) wg: vec3u, @builtin(local_invocation_index) t: u32) {
  let i = atom_id(wg);
  let N = UD.n; let K = UD.k; let nt = min(u32(UD.lr), 16u);
  if (i >= N) { return; }
  let f = t; let h = t / G;
  let hs = t / B0; let qs = t % B0;
  let row = EL[2u * i];
  if (t < nt * NH) { w_el[t] = 0.0; }
  if (t == 0u) { w_cnt = u32(IDX[2u * N * K + i]); }
  let cnt = workgroupUniformLoad(&w_cnt);
  var mev = 0.0;
  for (var base = 0u; base < cnt; base += B0) {
    let k = base + qs;
    if (k < cnt) {
      let a = i * K + k; let j = u32(IDX[a]); let ce = P[a * 5u]; let zj = EL[2u * j + 1u];
      let s = pairTVal(row + zj, P[a * 5u + 1u], hs);
      w_c1[t] = ce * s.x; w_a2[t] = ce * s.y;
      write_ylm_deg0(HDEG[hs], P[a * 5u + 2u], P[a * 5u + 3u], P[a * 5u + 4u], qs * M + MOFF[hs]);
      if (hs == 0u) { w_z[qs] = zj; }
    }
    workgroupBarrier();
    let nq = min(B0, cnt - base);
    if (t < nt * NH) {
      let e = t / NH; let eh = t % NH;
      var sum = 0.0;
      for (var q = 0u; q < nq; q++) { if (w_z[q] == e) { sum += w_c1[eh * B0 + q]; } }
      w_el[t] += sum;
    } else if (t >= F - M) {
      let m = t - (F - M); let e = MDA[m];
      for (var q = 0u; q < nq; q++) { mev += w_a2[e * B0 + q] * w_y[q * M + m]; }
    }
    workgroupBarrier();
  }
  var mx = 0.0;
  for (var e = 0u; e < nt; e++) { mx += w_el[e * NH + h] * XE[(e * 5u + 2u) * F + f]; }
  O[i * F + f] = mx;
  if (t >= F - M) { O[N * F + i * M + (t - (F - M))] = mev; }
}
`;
}

// GI = gmx [N F] | gmev [N M]; SG (added to): gce grt and the harmonics' cotangents per slot. Per
// atom first, for each element and head, gmx_i . v1(element) over the head's features (at most 16
// elements: webgpu-force.mjs takes the general layer-0 kernels for more)
export function attn0PairBwdWGSL(d) {
  const hdeg = headDegrees(d);
  const useF16 = Boolean(d.f16);
  return (useF16 ? 'enable f16;\n' : '') + common(d) + PAIR_COMMON + /* wgsl */ `
const SGS = ${d.M + 2}u;
const M2 = ${d.M / 2}u;
const NTMAX = 16u;
var<private> HDEG: array<u32, ${d.NH}> = array<u32, ${d.NH}>(${hdeg.map((v) => v + 'u').join(', ')});
@group(0) @binding(1) var<storage, read> PT: array<vec4f>;
@group(0) @binding(2) var<storage, read> IDX: array<i32>;
@group(0) @binding(3) var<storage, read> P: array<f32>;
@group(0) @binding(4) var<storage, read> XE: array<f32>;
@group(0) @binding(5) var<storage, read> EL: array<u32>;
@group(0) @binding(6) var<storage, read> GI: array<${useF16 ? 'f16' : 'f32'}>;
@group(0) @binding(7) var<storage, read_write> SG: array<${useF16 ? 'u32' : 'f32'}>;
fn GIf(idx: u32) -> f32 { return ${useF16 ? 'f32(GI[idx])' : 'GI[idx]'}; }

var<workgroup> w_g1: array<f32, ${16 * d.NH}>;   // [element][head]
var<workgroup> w_gmevi: array<f32, M>;
var<workgroup> w_gce: array<f32, F>;
var<workgroup> w_grt: array<f32, F>;
${useF16 ? 'var<workgroup> w_cs2: array<f32, F>;' : ''}
var<workgroup> w_cnt: u32;

fn ga2_deg0(deg: u32, ux: f32, uy: f32, uz: f32, m0: u32) -> f32 {
  let x = ux; let y = uy; let z = uz;
  if (deg == 1u) {
    return w_gmevi[m0] * (y * ${YK.c1}) + w_gmevi[m0 + 1u] * (z * ${YK.c1}) + w_gmevi[m0 + 2u] * (x * ${YK.c1});
  } else if (deg == 2u) {
    let xx = x * x; let yy = y * y; let zz = z * z;
    return w_gmevi[m0] * (x * y * ${YK.a2}) + w_gmevi[m0 + 1u] * (y * z * ${YK.a2})
         + w_gmevi[m0 + 2u] * ((3.0 * zz - 1.0) * ${YK.b2})
         + w_gmevi[m0 + 3u] * (x * z * ${YK.a2}) + w_gmevi[m0 + 4u] * ((xx - yy) * ${YK.c2});
  } else if (deg == 3u) {
    let xx = x * x; let yy = y * y; let zz = z * z;
    return w_gmevi[m0] * (y * (3.0 * xx - yy) * ${YK.d0}) + w_gmevi[m0 + 1u] * (x * y * z * ${YK.d1})
         + w_gmevi[m0 + 2u] * (y * (5.0 * zz - 1.0) * ${YK.d2}) + w_gmevi[m0 + 3u] * ((5.0 * zz * z - 3.0 * z) * ${YK.d3})
         + w_gmevi[m0 + 4u] * (x * (5.0 * zz - 1.0) * ${YK.d2}) + w_gmevi[m0 + 5u] * ((xx - yy) * z * ${YK.d5})
         + w_gmevi[m0 + 6u] * (x * (xx - 3.0 * yy) * ${YK.d0});
  }
  let xx = x * x; let yy = y * y; let zz = z * z;
  return w_gmevi[m0] * (x * y * (xx - yy) * ${YK.e0}) + w_gmevi[m0 + 1u] * (y * (3.0 * xx - yy) * z * ${YK.e1})
       + w_gmevi[m0 + 2u] * (x * y * (7.0 * zz - 1.0) * ${YK.e2}) + w_gmevi[m0 + 3u] * (y * (7.0 * zz * z - 3.0 * z) * ${YK.e3})
       + w_gmevi[m0 + 4u] * ((35.0 * zz * zz - 30.0 * zz + 3.0) * ${YK.e4}) + w_gmevi[m0 + 5u] * (x * (7.0 * zz * z - 3.0 * z) * ${YK.e3})
       + w_gmevi[m0 + 6u] * ((xx - yy) * (7.0 * zz - 1.0) * ${YK.e6}) + w_gmevi[m0 + 7u] * (x * (xx - 3.0 * yy) * z * ${YK.e1})
       + w_gmevi[m0 + 8u] * ((xx * (xx - 3.0 * yy) - yy * (3.0 * xx - yy)) * ${YK.e8});
}

@compute @workgroup_size(${d.F})
fn main(@builtin(workgroup_id) wg: vec3u, @builtin(local_invocation_index) t: u32) {
  let i = atom_id(wg);
  let N = UD.n; let K = UD.k; let nt = min(u32(UD.lr), NTMAX);
  if (i >= N) { return; }
  let f = t; let h = t / G;
  let gmx = GIf(${useF16 ? '2u * (i * F + f) + 1u' : 'i * F + f'});
  for (var e = 0u; e < nt; e++) {
    let s = subgroupAdd(gmx * XE[(e * 5u + 2u) * F + f]);
    if ((t % G) == 0u) { w_g1[e * NH + h] = s; }
  }
  if (t < M) { w_gmevi[t] = GIf(${useF16 ? '2u * N * F' : 'N * F'} + i * M + t); }
  if (t == 0u) { w_cnt = u32(IDX[2u * N * K + i]); }
  let cnt = workgroupUniformLoad(&w_cnt);
  let hs = t / B0; let qs = t % B0;
  let row = EL[2u * i];
  for (var base = 0u; base < cnt; base += B0) {
    let k = base + qs; let ok = k < cnt; let a = i * K + k;
    var gce = 0.0; var grt = 0.0;
    if (ok) {
      let j = u32(IDX[a]); let ce = P[a * 5u]; let zj = EL[2u * j + 1u];
      let s = pairT(row + zj, P[a * 5u + 1u], hs);
      let ga2 = ga2_deg0(HDEG[hs], P[a * 5u + 2u], P[a * 5u + 3u], P[a * 5u + 4u], MOFF[hs]);
      let ga1 = w_g1[zj * NH + hs];
      gce = ga1 * s.x + ga2 * s.y;
      grt = ce * (ga1 * s.z + ga2 * s.w);
      let cs2 = ce * s.y;
      ${useF16 ? 'w_cs2[t] = cs2;' : 'for (var m = MOFF[hs]; m < MOFF[hs + 1u]; m++) { SG[a * SGS + 2u + m] += cs2 * w_gmevi[m]; }'}
    }
    w_gce[t] = gce; w_grt[t] = grt;
    workgroupBarrier();
    let nq = min(B0, cnt - base);
    if (t < nq) {
      var sgce = 0.0; var sgrt = 0.0;
      for (var eh = 0u; eh < NH; eh++) { sgce += w_gce[eh * B0 + t]; sgrt += w_grt[eh * B0 + t]; }
      let aa = i * K + base + t;
      ${useF16
        ? 'SG[2u * aa] = bitcast<u32>(bitcast<f32>(SG[2u * aa]) + sgce); SG[2u * aa + 1u] = bitcast<u32>(bitcast<f32>(SG[2u * aa + 1u]) + sgrt);'
        : 'SG[aa * SGS] += sgce; SG[aa * SGS + 1u] += sgrt;'}
    }${useF16 ? `
    for (var idx = t; idx < nq * M2; idx += F) {
      let q = idx / M2; let p = idx % M2; let m0 = 2u * p;
      let du = vec2f(w_cs2[MDA[m0] * B0 + q] * w_gmevi[m0], w_cs2[MDA[m0 + 1u] * B0 + q] * w_gmevi[m0 + 1u]);
      let dst = 2u * N * K + (i * K + base + q) * M2 + p;
      SG[dst] = pack2x16float(unpack2x16float(SG[dst]) + du);
    }` : ''}
    workgroupBarrier();
  }
}
`;
}

// per slot (one thread each): direct analytic gradient in u of its harmonics contracted with the
// cotangents the attention backwards left (SGA: gce grt gY[M]), giving SG's gce grt gu with zero
// array<D, 24> register/local-memory spills.
export function harmonicsWGSL(d) {
  const useF16 = Boolean(d.f16);
  const M2 = d.M / 2;
  const byC = Array.from({ length: 24 }, () => []);
  d.yc.forEach((c, m) => byC[c].push(m));
  const degBlock = (cs, body) => {
    const usedM = cs.flatMap((c) => byC[c]);
    if (!usedM.length) return '';
    let load = '';
    if (useF16) {
      const ps = [...new Set(usedM.map((m) => m >> 1))].sort((a, b) => a - b);
      load = ps.map((p) => `let p_${p} = unpack2x16float(SGA[gb + ${p}u]);`).join(' ');
    }
    const readM = (m) => (useF16 ? `p_${m >> 1}.${m & 1 ? 'y' : 'x'}` : `SGA[a * SGS + ${2 + m}u]`);
    const gDefs = cs.map((c) => {
      const ms = byC[c];
      const expr = ms.length ? ms.map(readM).join(' + ') : '0.0';
      return `let g${c} = ${expr};`;
    }).join(' ');
    return `{ ${load}\n      ${gDefs}\n      ${body} }`;
  };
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
const SGS = ${d.M + 2}u;
const M2 = ${M2}u;
@group(0) @binding(1) var<storage, read> IDX: array<i32>;
@group(0) @binding(2) var<storage, read> P: array<f32>;
@group(0) @binding(3) var<storage, read> SGA: array<${useF16 ? 'u32' : 'f32'}>;
@group(0) @binding(4) var<storage, read_write> SG: array<f32>;
@compute @workgroup_size(64)
fn main(@builtin(workgroup_id) wg: vec3u, @builtin(local_invocation_index) t: u32) {
  let N = UD.n; let K = UD.k; let NK = N * K;
  let a = (wg.x + wg.y * 65535u) * 64u + t;
  if (a >= NK) { return; }
  let i = a / K; let k = a % K;
  var gux = 0.0; var guy = 0.0; var guz = 0.0; var gce = 0.0; var grt = 0.0;
  if (k < u32(IDX[2u * NK + i])) {
    ${useF16 ? 'gce = bitcast<f32>(SGA[2u * a]); grt = bitcast<f32>(SGA[2u * a + 1u]); let gb = 2u * NK + a * M2;' : 'gce = SGA[a * SGS]; grt = SGA[a * SGS + 1u];'}
    let x = P[a * 5u + 2u]; let y = P[a * 5u + 3u]; let z = P[a * 5u + 4u];
    let xx = x * x; let yy = y * y; let zz = z * z;
    let xy = x * y; let xz = x * z; let yz = y * z; let xmy = xx - yy;
    ${b1}
    ${b2}
    ${b3}
    ${b4}
  }
  SG[a * 5u] = gce; SG[a * 5u + 1u] = grt;
  SG[a * 5u + 2u] = gux; SG[a * 5u + 3u] = guy; SG[a * 5u + 4u] = guz;
}
`;
}

// Tiles of T atoms per workgroup (T = 1, or 4: each thread holds feature t of four atoms as a
// vector, reading weights once for four atoms). lanes(fn): the WGSL value of fn(a) for atoms
// a = 0..T-1 as one V; perAtom(fn): of fn(index of atom a), missing tail atoms reading N - 1.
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

// Layer li's input x_in = lr x + l0 x0[elem] and its projections q1 k1 v1 q2 k2 (per head G x G;
// q and k RMS-normalized per head). PW: the five [NH, G(out), G(in)] matrices, transposed to
// [NH, G(in), G(out)] for reading along out; INV keeps each normalized one's 1/rms.
export function projFwdWGSL(d, T = 1) {
  const { V, perAtom, head } = tile(T);
  const useF16 = Boolean(d.f16);
  return (useF16 ? 'enable f16;\n' : '') + common(d) + head + /* wgsl */ `
const F4 = ${d.F / 4}u;
@group(0) @binding(1) var<storage, read> XP: array<f32>;
@group(0) @binding(2) var<storage, read> X0E: array<f32>;
@group(0) @binding(3) var<storage, read> PWT: array<f32>;
@group(0) @binding(4) var<storage, read_write> X: array<${useF16 ? 'vec4<f16>' : 'f32'}>;
@group(0) @binding(5) var<storage, read_write> INV: array<f32>;
@group(0) @binding(6) var<storage, read> EL: array<u32>;${useF16 ? '\n@group(0) @binding(7) var<storage, read_write> Q2G: array<f16>;' : ''}
var<workgroup> w_x: array<V, F>;
@compute @workgroup_size(${d.F})
fn main(@builtin(workgroup_id) wg: vec3u, @builtin(local_invocation_index) t: u32) {
  let i0 = atom_id(wg) * T;
  let N = UD.n;
  if (i0 >= N) { return; }
  let h = t / G; let o = t % G;
  let xin = ${perAtom((i) => `UD.lr * XP[${i} * F + t] + UD.l0 * X0E[EL[2u * (${i}) + 1u] * F + t]`)};
  w_x[t] = xin;
  workgroupBarrier();${useF16 ? `
  var s0 = V(0.0); var s1 = V(0.0); var s2 = V(0.0); var s3 = V(0.0); var s4 = V(0.0);` : ''}
  for (var c = 0u; c < 5u; c++) {
    var s = V(0.0);
    let wo = (c * NH + h) * G * G + o;
    for (var j = 0u; j < G; j++) { s += w_x[h * G + j] * PWT[wo + j * G]; }
    if (c != 2u) {
      let r = inverseSqrt(subgroupAdd(s * s) / f32(G) + 1e-6);
      s = s * r;
      let slot = select(c, c - 1u, c > 2u);
      if (o == 0u) { for (var a = 0u; a < T; a++) { if (i0 + a < N) { INV[((i0 + a) * 4u + slot) * NH + h] = at(r, a); } } }
    }${useF16 ? `
    if (c == 0u) { s0 = s; } else if (c == 1u) { s1 = s; } else if (c == 2u) { s2 = s; } else if (c == 3u) { s3 = s; } else { s4 = s; }` : `
    for (var a = 0u; a < T; a++) { if (i0 + a < N) { X[((i0 + a) * 5u + c) * F + t] = at(s, a); } }`}
  }${useF16 ? `
  // Pack X as [N, F] vec4<f16>(k1, v1, k2, q1) (1 load in attnFwd) and store q2 in Q2G's even halfwords
  // so attnBwd reads (q2, gmx) together in a single vec2<f16> load.
  for (var a = 0u; a < T; a++) {
    let ai = i0 + a;
    if (ai < N) {
      X[ai * F + t] = vec4<f16>(vec4f(at(s1, a), at(s2, a), at(s4, a), at(s0, a)));
      Q2G[2u * (ai * F + t)] = f16(at(s3, a));
    }
  }` : ''}
}
`;
}

// The projections' backward: from the attention's gq1 ... gk2 (GXA) to the layer input's
// cotangent, plus the post block's input cotangent gx1 (x1 = x_in + messages), times lr: the
// previous layer's output cotangent; and its ev's: the post block's gev1 plus the attention's.
export function projBwdWGSL(d, T = 1) {
  const { V, perAtom, head } = tile(T);
  const useF16 = Boolean(d.f16);
  const sym = Boolean(d.sym && useF16);
  const TPA = d.F / T;
  return (useF16 ? 'enable f16;\n' : '') + common(d) + head + /* wgsl */ `
const F4 = ${d.F / 4}u;
${sym ? `var<private> CDEG: array<f32, ${d.NH}> = array<f32, ${d.NH}>(${d.cdeg.map(fl).join(', ')});` : ''}
@group(0) @binding(1) var<storage, read> GXA: array<${useF16 ? 'f16' : 'f32'}>;
@group(0) @binding(2) var<storage, read> X: array<${useF16 ? 'vec4<f16>' : 'f32'}>;
@group(0) @binding(3) var<storage, read> INV: array<f32>;
@group(0) @binding(4) var<storage, read> PW: array<f32>;
@group(0) @binding(5) var<storage, read> G1: array<${useF16 ? 'f16' : 'f32'}>;
@group(0) @binding(6) var<storage, read> GEVA: array<f32>;
@group(0) @binding(7) var<storage, read_write> GXP: array<f32>;
@group(0) @binding(8) var<storage, read_write> GEVP: array<f32>;${sym ? `
@group(0) @binding(9) var<storage, read> IDX: array<i32>;
@group(0) @binding(10) var<storage, read> EV: array<f16>;` : ''}${useF16 ? `
fn readX(a: u32, c: u32, t: u32, N: u32) -> f32 {
  if (c == 3u) { return f32(G1[2u * (a * F + t)]); }
  let v = X[a * F + t];
  if (c == 0u) { return f32(v.w); } if (c == 1u) { return f32(v.x); } if (c == 2u) { return f32(v.y); } return f32(v.z);
}` : ''}
var<workgroup> w_gp: array<V, F>;
@compute @workgroup_size(${d.F})
fn main(@builtin(workgroup_id) wg: vec3u, @builtin(local_invocation_index) t: u32) {
  let i0 = atom_id(wg) * T;
  let N = UD.n;
  if (i0 >= N) { return; }
  let h = t / G; let jj = t % G;
  var gx = ${perAtom((i) => (useF16 ? `f32(G1[2u * ((${i}) * F + t) + 1u])` : `G1[(${i}) * F + t]`))};
  for (var c = 0u; c < 5u; c++) {
    var gp = ${perAtom((i) => (useF16 ? `f32(GXA[(${i} * 5u + c) * F + t])` : `GXA[(${i} * 5u + c) * F + t]`))};
    if (c != 2u) {
      let y = ${perAtom((i) => (useF16 ? `readX(${i}, c, t, N)` : `X[(${i} * 5u + c) * F + t]`))};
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
      GXP[i * F + t] = UD.lr * at(gx, a);${sym ? '' : `
      if (t < M) { GEVP[i * M + t] = ${useF16 ? 'f32(G1[2u * N * F + i * M + t])' : 'G1[N * F + i * M + t]'} + GEVA[i * M + t]; }`}
    }
  }${sym ? `
  {
    let a = t / ${TPA}u; let m = t % ${TPA}u; let ia = i0 + a;
    if (ia < N && m < M) {
      let K = UD.k; let e = MDA[m]; let cd = -2.0 * CDEG[e];
      let evi = f32(EV[ia * M + m]);
      let cnt = u32(IDX[2u * N * K + ia]);
      var gev_lo = 0.0;
      for (var k = 0u; k < cnt; k++) {
        let j = u32(IDX[ia * K + k]);
        if (j >= ia) { break; }
        let rv = IDX[N * K + ia * K + k];
        if (rv >= 0) {
          let gc = GEVA[N * M + (j * K + u32(rv)) * NH + e];
          gev_lo += cd * (f32(EV[j * M + m]) - evi) * gc;
        }
      }
      GEVP[ia * M + m] = f32(G1[2u * N * F + ia * M + m]) + GEVA[ia * M + m] + gev_lo;
    }
  }` : ''}
}
`;
}

// The post block: x1 = x_in + mx, ev1 = ev + mev; x = rms(x1); x += mlp(silu(x)) (silu between);
// updates = [x, l0(ev1)] W_ex + b_ex; x_out = x + updates[:F]; ev_out = ev1 (1 + updates[F:] per degree).
// Each of the NH subgroups reduces one equivariant update head via PW[o.wet] in parallel.
export function postFwdWGSL(d, T = 1) {
  const o = postOffsets(d), sv = saveOffsets(d), FE = d.F + d.NH;
  const { V, lanes, perAtom, head } = tile(T);
  const useF16 = Boolean(d.f16);
  return (useF16 ? 'enable f16;\n' : '') + common(d) + WSUMV(V) + head + /* wgsl */ `
const FE = ${FE}u; const SV = ${sv.total}u;
@group(0) @binding(1) var<storage, read> XP: array<f32>;
@group(0) @binding(2) var<storage, read> O: array<f32>;
@group(0) @binding(3) var<storage, read> EVP: array<${useF16 ? 'f16' : 'f32'}>;
@group(0) @binding(4) var<storage, read> PW: array<f32>;
@group(0) @binding(5) var<storage, read_write> XO: array<f32>;
@group(0) @binding(6) var<storage, read_write> EVO: array<${useF16 ? 'f16' : 'f32'}>;
@group(0) @binding(7) var<storage, read_write> SAVE: array<f32>;
@group(0) @binding(8) var<storage, read> X0E: array<f32>;
@group(0) @binding(9) var<storage, read> EL: array<u32>;
fn xin1(ia: u32, f: u32) -> f32 {
  let el = EL[2u * ia + 1u];
  if (UD.lr == 0.0) { return X0E[(u32(UD.l0) + el) * F + f]; }
  return UD.lr * XP[ia * F + f] + UD.l0 * X0E[el * F + f];
}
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
  let x1 = ${perAtom((i) => `xin1(${i}, t) + O[${i} * F + t]`)};
  let r1 = inverseSqrt(wsum(x1 * x1, t) / f32(F) + 1e-6);
  let xn = x1 * r1;
  w_a[t] = xn * sigv(xn);
  if (t < M) {
    for (var a = 0u; a < T; a++) {
      let i = min(i0 + a, N - 1u);
      let ev1 = ${useF16 ? 'f32(EVP[i * M + t])' : 'EVP[i * M + t]'} + O[N * F + i * M + t];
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
  let eh = t / G; let lane = t % G;
  var uep = V(0.0);
  for (var k = lane; k < F; k += G) { uep += w_a[k] * PW[${o.wet}u + eh * FE + k]; }
  if (lane < NH) { uep += w_l0[lane] * PW[${o.wet}u + eh * FE + F + lane]; }
  let ue = subgroupAdd(uep) + PW[${o.be}u + F + eh];
  if (lane == 0u) {
    for (var a = 0u; a < T; a++) {
      w_eu[a * NH + eh] = at(ue, a);
      if (i0 + a < N) { SAVE[(i0 + a) * SV + ${sv.eu}u + eh] = at(ue, a); }
    }
  }
  workgroupBarrier();
  for (var a = 0u; a < T; a++) {
    let i = i0 + a;
    if (i < N) {
      let sv = i * SV;
      XO[i * F + t] = at(x2 + u, a);
      if (t < M) { EVO[i * M + t] = ${useF16 ? 'f16(' : ''}w_ev[a * M + t] * (1.0 + w_eu[a * NH + MDA[t]])${useF16 ? ')' : ''}; }
      SAVE[sv + ${sv.xn}u + t] = at(xn, a); SAVE[sv + ${sv.z1}u + t] = at(z1, a);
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
  const useF16 = Boolean(d.f16);
  const cvtG1 = (x) => (useF16 ? `f16(${x})` : x);
  return (useF16 ? 'enable f16;\n' : '') + common(d) + WSUMV(V) + head + /* wgsl */ `
const FE = ${FE}u; const SV = ${sv.total}u;
@group(0) @binding(1) var<storage, read> GXO: array<f32>;
@group(0) @binding(2) var<storage, read> GEVO: array<f32>;
@group(0) @binding(3) var<storage, read> SAVE: array<f32>;
@group(0) @binding(4) var<storage, read> PT: array<f32>;
@group(0) @binding(5) var<storage, read_write> G1: array<${useF16 ? 'f16' : 'f32'}>;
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
  let eh = t / G; let lane = t % G;
  var glp = V(0.0);
  for (var c = lane; c < FE; c += G) { glp += w_gu[c] * PT[${o.wet}u + eh * FE + c]; }
  let gl = subgroupAdd(glp) * PT[${o.cdeg}u + eh];
  if (lane == 0u) { w_gl0[eh] = gl; }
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
      G1[${useF16 ? '2u * (i * F + t) + 1u' : 'i * F + t'}] = ${cvtG1('at(g1, a)')};
      if (t < M) { G1[${useF16 ? '2u * N * F' : 'N * F'} + i * M + t] = ${cvtG1('at(gev1, a)')}; }
    }
  }
}
`;
}

// 2D 4x4 register-tiled postFwd: NAQ = 1, 2, or 4 (4, 8, or 16 atoms per workgroup), reading weights
// as vec4<f16> (or vec4f in f32 mode) with f32 accumulators.
export function postFwd2DWGSL(d, NAQ = 4) {
  const o = postOffsets(d), sv = saveOffsets(d), FE = d.F + d.NH;
  const F4 = d.F / 4, FE4 = FE / 4, T = 4 * NAQ, WG = NAQ * F4;
  const nsgPerAq = F4 / 32;
  const aqs = [...Array(NAQ).keys()];
  const useF16 = Boolean(d.f16);
  const V4 = useF16 ? 'vec4<f16>' : 'vec4f';
  return (useF16 ? 'enable f16;\n' : '') + common(d) + /* wgsl */ `
const FE = ${FE}u; const SV = ${sv.total}u;
const F4 = ${F4}u; const FE4 = ${FE4}u; const NAQ = ${NAQ}u; const T = ${T}u; const WG = ${WG}u;
const OW1_4 = ${o.w1 / 4}u; const OB1_4 = ${o.b1 / 4}u;
const OW2_4 = ${o.w2 / 4}u; const OB2_4 = ${o.b2 / 4}u;
const OWE_4 = ${o.we / 4}u; const OBE_4 = ${o.be / 4}u;
const OCDEG = ${o.cdeg}u;
@group(0) @binding(1) var<storage, read> XP: array<vec4f>;
@group(0) @binding(2) var<storage, read> O4: array<vec4f>;
@group(0) @binding(3) var<storage, read> EVP: array<${useF16 ? 'f16' : 'f32'}>;
@group(0) @binding(4) var<storage, read> PW4: array<${V4}>;
@group(0) @binding(5) var<storage, read_write> XO: array<vec4f>;
@group(0) @binding(6) var<storage, read_write> EVO: array<${useF16 ? 'f16' : 'f32'}>;
@group(0) @binding(7) var<storage, read_write> SAVE: array<f32>;
@group(0) @binding(8) var<storage, read> X0E: array<vec4f>;
@group(0) @binding(9) var<storage, read> EL: array<u32>;

fn PWf(idx: u32) -> f32 { return ${useF16 ? 'f32(PW4[idx >> 2u][idx & 3u])' : 'PW4[idx >> 2u][idx & 3u]'}; }
fn sig4(z: vec4f) -> vec4f { return 1.0 / (1.0 + exp(-z)); }
fn pk4(a: f32, b: f32, c: f32, d: f32) -> ${V4} { return ${useF16 ? 'vec4<f16>(vec4f(a, b, c, d))' : 'vec4f(a, b, c, d)'}; }
fn xin4(ia: u32, fg: u32) -> vec4f {
  let el = EL[2u * ia + 1u];
  if (UD.lr == 0.0) { return X0E[(u32(UD.l0) + el) * F4 + fg]; }
  return UD.lr * XP[ia * F4 + fg] + UD.l0 * X0E[el * F4 + fg];
}

var<workgroup> w_a4: array<${V4}, ${NAQ * d.F}>;
var<workgroup> w_ev: array<f32, ${T * d.M}>;
var<workgroup> w_l0: array<vec4f, ${NAQ * d.NH}>;
var<workgroup> w_eu: array<f32, ${T * d.NH}>;
${nsgPerAq > 1 ? `var<workgroup> w_rms: array<vec4f, ${NAQ * nsgPerAq}>;` : ''}

@compute @workgroup_size(${WG})
fn main(@builtin(workgroup_id) wg: vec3u, @builtin(local_invocation_index) t: u32) {
  let i0 = atom_id(wg) * T;
  let N = UD.n;
  if (i0 >= N) { return; }
  let fg = t % F4;
  let aq = t / F4;
  let ia0 = min(i0 + aq * 4u + 0u, N - 1u);
  let ia1 = min(i0 + aq * 4u + 1u, N - 1u);
  let ia2 = min(i0 + aq * 4u + 2u, N - 1u);
  let ia3 = min(i0 + aq * 4u + 3u, N - 1u);
  let f0 = fg * 4u;

  let x1_0 = xin4(ia0, fg) + O4[ia0 * F4 + fg];
  let x1_1 = xin4(ia1, fg) + O4[ia1 * F4 + fg];
  let x1_2 = xin4(ia2, fg) + O4[ia2 * F4 + fg];
  let x1_3 = xin4(ia3, fg) + O4[ia3 * F4 + fg];

  let s4 = vec4f(dot(x1_0, x1_0), dot(x1_1, x1_1), dot(x1_2, x1_2), dot(x1_3, x1_3));
  let sg4 = subgroupAdd(s4);
  ${nsgPerAq === 1 ? 'let rms4 = sg4;' : `if ((t & 31u) == 0u) { w_rms[aq * 2u + (fg >> 5u)] = sg4; }
  workgroupBarrier();
  let rms4 = w_rms[aq * 2u] + w_rms[aq * 2u + 1u];`}
  let r1 = inverseSqrt(rms4 / f32(F) + 1e-6);
  let xn_0 = x1_0 * r1.x; let xn_1 = x1_1 * r1.y; let xn_2 = x1_2 * r1.z; let xn_3 = x1_3 * r1.w;

  let abase = aq * F;
  let sx_0 = xn_0 * sig4(xn_0); let sx_1 = xn_1 * sig4(xn_1); let sx_2 = xn_2 * sig4(xn_2); let sx_3 = xn_3 * sig4(xn_3);
  w_a4[abase + f0 + 0u] = pk4(sx_0.x, sx_1.x, sx_2.x, sx_3.x);
  w_a4[abase + f0 + 1u] = pk4(sx_0.y, sx_1.y, sx_2.y, sx_3.y);
  w_a4[abase + f0 + 2u] = pk4(sx_0.z, sx_1.z, sx_2.z, sx_3.z);
  w_a4[abase + f0 + 3u] = pk4(sx_0.w, sx_1.w, sx_2.w, sx_3.w);

  for (var idx = t; idx < T * M; idx += WG) {
    let a = idx / M; let m = idx % M;
    let ia = min(i0 + a, N - 1u);
    let oi = N * F + ia * M + m;
    let ev1 = ${useF16 ? 'f32(EVP[ia * M + m])' : 'EVP[ia * M + m]'} + O4[oi >> 2u][oi & 3u];
    w_ev[idx] = ev1;
    if (i0 + a < N) { SAVE[ia * SV + ${sv.ev1}u + m] = ev1; }
  }
  workgroupBarrier();

  let b1 = vec4f(PW4[OB1_4 + fg]);
  var z1_0 = b1; var z1_1 = b1; var z1_2 = b1; var z1_3 = b1;
  for (var k = 0u; k < F; k++) {
    let w = vec4f(PW4[OW1_4 + k * F4 + fg]);
    let a = vec4f(w_a4[abase + k]);
    z1_0 = fma(vec4f(a.x), w, z1_0); z1_1 = fma(vec4f(a.y), w, z1_1);
    z1_2 = fma(vec4f(a.z), w, z1_2); z1_3 = fma(vec4f(a.w), w, z1_3);
  }
  if (t < NAQ * NH) {
    let aql = t / NH; let e = t % NH;
    let cd = PWf(OCDEG + e);
    var sl = vec4f(0.0);
    for (var m = MOFF[e]; m < MOFF[e + 1u]; m++) {
      let ev4 = vec4f(w_ev[(aql * 4u) * M + m], w_ev[(aql * 4u + 1u) * M + m], w_ev[(aql * 4u + 2u) * M + m], w_ev[(aql * 4u + 3u) * M + m]);
      sl = fma(ev4, ev4, sl);
    }
    w_l0[t] = sl * cd;
  }
  workgroupBarrier();

  for (var a = 0u; a < 4u; a++) {
    let gi = i0 + aq * 4u + a;
    if (gi < N) {
      let sb = gi * SV;
      var xnv = xn_0; var z1v = z1_0;
      if (a == 1u) { xnv = xn_1; z1v = z1_1; } else if (a == 2u) { xnv = xn_2; z1v = z1_2; } else if (a == 3u) { xnv = xn_3; z1v = z1_3; }
      SAVE[sb + ${sv.xn}u + f0 + 0u] = xnv.x; SAVE[sb + ${sv.xn}u + f0 + 1u] = xnv.y; SAVE[sb + ${sv.xn}u + f0 + 2u] = xnv.z; SAVE[sb + ${sv.xn}u + f0 + 3u] = xnv.w;
      SAVE[sb + ${sv.z1}u + f0 + 0u] = z1v.x; SAVE[sb + ${sv.z1}u + f0 + 1u] = z1v.y; SAVE[sb + ${sv.z1}u + f0 + 2u] = z1v.z; SAVE[sb + ${sv.z1}u + f0 + 3u] = z1v.w;
      if (fg == 0u) { SAVE[sb + ${sv.r1}u] = r1[a]; }
    }
  }
  let sz_0 = z1_0 * sig4(z1_0); let sz_1 = z1_1 * sig4(z1_1); let sz_2 = z1_2 * sig4(z1_2); let sz_3 = z1_3 * sig4(z1_3);
  w_a4[abase + f0 + 0u] = pk4(sz_0.x, sz_1.x, sz_2.x, sz_3.x);
  w_a4[abase + f0 + 1u] = pk4(sz_0.y, sz_1.y, sz_2.y, sz_3.y);
  w_a4[abase + f0 + 2u] = pk4(sz_0.z, sz_1.z, sz_2.z, sz_3.z);
  w_a4[abase + f0 + 3u] = pk4(sz_0.w, sz_1.w, sz_2.w, sz_3.w);
  workgroupBarrier();

  let b2 = vec4f(PW4[OB2_4 + fg]);
  var x2_0 = xn_0 + b2; var x2_1 = xn_1 + b2; var x2_2 = xn_2 + b2; var x2_3 = xn_3 + b2;
  for (var k = 0u; k < F; k++) {
    let w = vec4f(PW4[OW2_4 + k * F4 + fg]);
    let a = vec4f(w_a4[abase + k]);
    x2_0 = fma(vec4f(a.x), w, x2_0); x2_1 = fma(vec4f(a.y), w, x2_1);
    x2_2 = fma(vec4f(a.z), w, x2_2); x2_3 = fma(vec4f(a.w), w, x2_3);
  }
  workgroupBarrier();
  w_a4[abase + f0 + 0u] = pk4(x2_0.x, x2_1.x, x2_2.x, x2_3.x);
  w_a4[abase + f0 + 1u] = pk4(x2_0.y, x2_1.y, x2_2.y, x2_3.y);
  w_a4[abase + f0 + 2u] = pk4(x2_0.z, x2_1.z, x2_2.z, x2_3.z);
  w_a4[abase + f0 + 3u] = pk4(x2_0.w, x2_1.w, x2_2.w, x2_3.w);
  workgroupBarrier();

  let be = vec4f(PW4[OBE_4 + fg]);
  x2_0 += be; x2_1 += be; x2_2 += be; x2_3 += be;
  for (var k = 0u; k < F; k++) {
    let w = vec4f(PW4[OWE_4 + k * FE4 + fg]);
    let a = vec4f(w_a4[abase + k]);
    x2_0 = fma(vec4f(a.x), w, x2_0); x2_1 = fma(vec4f(a.y), w, x2_1);
    x2_2 = fma(vec4f(a.z), w, x2_2); x2_3 = fma(vec4f(a.w), w, x2_3);
  }
  for (var e = 0u; e < NH; e++) {
    let w = vec4f(PW4[OWE_4 + (F + e) * FE4 + fg]);
    let a = w_l0[aq * NH + e];
    x2_0 = fma(vec4f(a.x), w, x2_0); x2_1 = fma(vec4f(a.y), w, x2_1);
    x2_2 = fma(vec4f(a.z), w, x2_2); x2_3 = fma(vec4f(a.w), w, x2_3);
  }
  {
    let nsg = WG / 32u;
    let sgi = t >> 5u; let lane = t & 31u;
    for (var step = 0u; step < (NH + nsg - 1u) / nsg; step++) {
      let eh = step * nsg + sgi;
      let ok = eh < NH;
      let ehc = min(eh, NH - 1u);
      ${aqs.map((a) => `var u${a} = vec4f(0.0);`).join(' ')}
      if (ok) {
        for (var k = lane; k < F; k += 32u) {
          let w = PWf(${o.wet}u + ehc * FE + k);
          ${aqs.map((a) => `u${a} = fma(vec4f(w_a4[${a}u * F + k]), vec4f(w), u${a});`).join(' ')}
        }
        if (lane < NH) {
          let w = PWf(${o.wet}u + ehc * FE + F + lane);
          ${aqs.map((a) => `u${a} = fma(w_l0[${a}u * NH + lane], vec4f(w), u${a});`).join(' ')}
        }
      }
      let bh = PWf(${o.be}u + F + ehc);
      ${aqs.map((a) => `u${a} = subgroupAdd(u${a}) + bh;`).join(' ')}
      if (ok && lane == 0u) {
        for (var a = 0u; a < 4u; a++) {
          ${aqs.map((q) => `w_eu[(${q * 4}u + a) * NH + ehc] = u${q}[a]; if (i0 + ${q * 4}u + a < N) { SAVE[(i0 + ${q * 4}u + a) * SV + ${sv.eu}u + ehc] = u${q}[a]; }`).join('\n          ')}
        }
      }
    }
  }
  workgroupBarrier();

  if (i0 + aq * 4u + 0u < N) { XO[(i0 + aq * 4u + 0u) * F4 + fg] = x2_0; }
  if (i0 + aq * 4u + 1u < N) { XO[(i0 + aq * 4u + 1u) * F4 + fg] = x2_1; }
  if (i0 + aq * 4u + 2u < N) { XO[(i0 + aq * 4u + 2u) * F4 + fg] = x2_2; }
  if (i0 + aq * 4u + 3u < N) { XO[(i0 + aq * 4u + 3u) * F4 + fg] = x2_3; }
  for (var idx = t; idx < T * M; idx += WG) {
    let a = idx / M; let m = idx % M;
    let gi = i0 + a;
    if (gi < N) { EVO[gi * M + m] = ${useF16 ? 'f16(' : ''}w_ev[idx] * (1.0 + w_eu[a * NH + MDA[m]])${useF16 ? ')' : ''}; }
  }
}
`;
}

export function postBwd2DWGSL(d, NAQ = 4) {
  const o = postOffsets(d), sv = saveOffsets(d), FE = d.F + d.NH;
  const F4 = d.F / 4, FE4 = FE / 4, T = 4 * NAQ, WG = NAQ * F4;
  const nsgPerAq = F4 / 32;
  const aqs = [...Array(NAQ).keys()];
  const useF16 = Boolean(d.f16);
  const V4 = useF16 ? 'vec4<f16>' : 'vec4f';
  const cvtG1 = (x) => (useF16 ? `f16(${x})` : x);
  const rdSave4 = (ia, off) =>
    `vec4f(SAVE[${ia} * SV + ${off}u + f0], SAVE[${ia} * SV + ${off}u + f0 + 1u], SAVE[${ia} * SV + ${off}u + f0 + 2u], SAVE[${ia} * SV + ${off}u + f0 + 3u])`;
  return (useF16 ? 'enable f16;\n' : '') + common(d) + /* wgsl */ `
const FE = ${FE}u; const SV = ${sv.total}u;
const F4 = ${F4}u; const FE4 = ${FE4}u; const NAQ = ${NAQ}u; const T = ${T}u; const WG = ${WG}u;
const OW1_4 = ${o.w1 / 4}u; const OW2_4 = ${o.w2 / 4}u; const OWE_4 = ${o.we / 4}u;
const OCDEG = ${o.cdeg}u;
@group(0) @binding(1) var<storage, read> GXO: array<vec4f>;
@group(0) @binding(2) var<storage, read> GEVO: array<f32>;
@group(0) @binding(3) var<storage, read> SAVE: array<f32>;
@group(0) @binding(4) var<storage, read> PT4: array<${V4}>;
@group(0) @binding(5) var<storage, read_write> G1: array<${useF16 ? 'f16' : 'f32'}>;

fn PTf(idx: u32) -> f32 { return ${useF16 ? 'f32(PT4[idx >> 2u][idx & 3u])' : 'PT4[idx >> 2u][idx & 3u]'}; }
fn sig4(z: vec4f) -> vec4f { return 1.0 / (1.0 + exp(-z)); }
fn pk4(a: f32, b: f32, c: f32, d: f32) -> ${V4} { return ${useF16 ? 'vec4<f16>(vec4f(a, b, c, d))' : 'vec4f(a, b, c, d)'}; }

var<workgroup> w_gu4: array<${V4}, ${NAQ * FE}>;
var<workgroup> w_t: array<f32, ${T * d.M}>;
var<workgroup> w_gl0: array<vec4f, ${NAQ * d.NH}>;
${nsgPerAq > 1 ? `var<workgroup> w_rms: array<vec4f, ${NAQ * nsgPerAq}>;` : ''}

@compute @workgroup_size(${WG})
fn main(@builtin(workgroup_id) wg: vec3u, @builtin(local_invocation_index) t: u32) {
  let i0 = atom_id(wg) * T;
  let N = UD.n;
  if (i0 >= N) { return; }
  let fg = t % F4;
  let aq = t / F4;
  let ia0 = min(i0 + aq * 4u + 0u, N - 1u);
  let ia1 = min(i0 + aq * 4u + 1u, N - 1u);
  let ia2 = min(i0 + aq * 4u + 2u, N - 1u);
  let ia3 = min(i0 + aq * 4u + 3u, N - 1u);
  let f0 = fg * 4u;

  let gxo_0 = GXO[ia0 * F4 + fg];
  let gxo_1 = GXO[ia1 * F4 + fg];
  let gxo_2 = GXO[ia2 * F4 + fg];
  let gxo_3 = GXO[ia3 * F4 + fg];

  let gbase = aq * FE;
  w_gu4[gbase + f0 + 0u] = pk4(gxo_0.x, gxo_1.x, gxo_2.x, gxo_3.x);
  w_gu4[gbase + f0 + 1u] = pk4(gxo_0.y, gxo_1.y, gxo_2.y, gxo_3.y);
  w_gu4[gbase + f0 + 2u] = pk4(gxo_0.z, gxo_1.z, gxo_2.z, gxo_3.z);
  w_gu4[gbase + f0 + 3u] = pk4(gxo_0.w, gxo_1.w, gxo_2.w, gxo_3.w);

  for (var idx = t; idx < T * M; idx += WG) {
    let a = idx / M; let m = idx % M;
    let ia = min(i0 + a, N - 1u);
    w_t[idx] = GEVO[ia * M + m] * SAVE[ia * SV + ${sv.ev1}u + m];
  }
  workgroupBarrier();
  if (t < NAQ * NH) {
    let aql = t / NH; let e = t % NH;
    var sl = vec4f(0.0);
    for (var m = MOFF[e]; m < MOFF[e + 1u]; m++) {
      sl += vec4f(w_t[(aql * 4u) * M + m], w_t[(aql * 4u + 1u) * M + m], w_t[(aql * 4u + 2u) * M + m], w_t[(aql * 4u + 3u) * M + m]);
    }
    w_gu4[aql * FE + F + e] = ${useF16 ? 'vec4<f16>(sl)' : 'sl'};
  }
  workgroupBarrier();

  var gx2_0 = gxo_0; var gx2_1 = gxo_1; var gx2_2 = gxo_2; var gx2_3 = gxo_3;
  for (var c = 0u; c < FE; c++) {
    let w = vec4f(PT4[OWE_4 + c * FE4 + fg]);
    let a = vec4f(w_gu4[gbase + c]);
    gx2_0 = fma(vec4f(a.x), w, gx2_0); gx2_1 = fma(vec4f(a.y), w, gx2_1);
    gx2_2 = fma(vec4f(a.z), w, gx2_2); gx2_3 = fma(vec4f(a.w), w, gx2_3);
  }
  {
    let nsg = WG / 32u;
    let sgi = t >> 5u; let lane = t & 31u;
    for (var step = 0u; step < (NH + nsg - 1u) / nsg; step++) {
      let eh = step * nsg + sgi;
      let ok = eh < NH;
      let ehc = min(eh, NH - 1u);
      ${aqs.map((a) => `var u${a} = vec4f(0.0);`).join(' ')}
      if (ok) {
        for (var c = lane; c < FE; c += 32u) {
          let w = PTf(${o.wet}u + ehc * FE + c);
          ${aqs.map((a) => `u${a} = fma(vec4f(w_gu4[${a}u * FE + c]), vec4f(w), u${a});`).join(' ')}
        }
      }
      let cd = PTf(OCDEG + ehc);
      ${aqs.map((a) => `u${a} = subgroupAdd(u${a}) * cd;`).join(' ')}
      if (ok && lane == 0u) { ${aqs.map((a) => `w_gl0[${a}u * NH + ehc] = u${a};`).join(' ')} }
    }
  }
  workgroupBarrier();
  for (var idx = t; idx < T * M; idx += WG) {
    let a = idx / M; let m = idx % M;
    let gi = i0 + a;
    if (gi < N) {
      let e = MDA[m];
      let gevo = GEVO[gi * M + m];
      let ev1 = SAVE[gi * SV + ${sv.ev1}u + m];
      let eu = SAVE[gi * SV + ${sv.eu}u + e];
      G1[${useF16 ? '2u * N * F' : 'N * F'} + gi * M + m] = ${cvtG1('gevo * (1.0 + eu) + 2.0 * ev1 * w_gl0[(a >> 2u) * NH + e][a & 3u]')};
    }
  }
  w_gu4[gbase + f0 + 0u] = pk4(gx2_0.x, gx2_1.x, gx2_2.x, gx2_3.x);
  w_gu4[gbase + f0 + 1u] = pk4(gx2_0.y, gx2_1.y, gx2_2.y, gx2_3.y);
  w_gu4[gbase + f0 + 2u] = pk4(gx2_0.z, gx2_1.z, gx2_2.z, gx2_3.z);
  w_gu4[gbase + f0 + 3u] = pk4(gx2_0.w, gx2_1.w, gx2_2.w, gx2_3.w);
  workgroupBarrier();

  var gh_0 = vec4f(0.0); var gh_1 = vec4f(0.0); var gh_2 = vec4f(0.0); var gh_3 = vec4f(0.0);
  for (var c = 0u; c < F; c++) {
    let w = vec4f(PT4[OW2_4 + c * F4 + fg]);
    let a = vec4f(w_gu4[gbase + c]);
    gh_0 = fma(vec4f(a.x), w, gh_0); gh_1 = fma(vec4f(a.y), w, gh_1);
    gh_2 = fma(vec4f(a.z), w, gh_2); gh_3 = fma(vec4f(a.w), w, gh_3);
  }
  let z1_0 = ${rdSave4('ia0', sv.z1)};
  let z1_1 = ${rdSave4('ia1', sv.z1)};
  let z1_2 = ${rdSave4('ia2', sv.z1)};
  let z1_3 = ${rdSave4('ia3', sv.z1)};
  let sz0 = sig4(z1_0); let gz_0 = gh_0 * sz0 * (1.0 + z1_0 * (1.0 - sz0));
  let sz1 = sig4(z1_1); let gz_1 = gh_1 * sz1 * (1.0 + z1_1 * (1.0 - sz1));
  let sz2 = sig4(z1_2); let gz_2 = gh_2 * sz2 * (1.0 + z1_2 * (1.0 - sz2));
  let sz3 = sig4(z1_3); let gz_3 = gh_3 * sz3 * (1.0 + z1_3 * (1.0 - sz3));
  workgroupBarrier();
  w_gu4[gbase + f0 + 0u] = pk4(gz_0.x, gz_1.x, gz_2.x, gz_3.x);
  w_gu4[gbase + f0 + 1u] = pk4(gz_0.y, gz_1.y, gz_2.y, gz_3.y);
  w_gu4[gbase + f0 + 2u] = pk4(gz_0.z, gz_1.z, gz_2.z, gz_3.z);
  w_gu4[gbase + f0 + 3u] = pk4(gz_0.w, gz_1.w, gz_2.w, gz_3.w);
  workgroupBarrier();

  var gs_0 = vec4f(0.0); var gs_1 = vec4f(0.0); var gs_2 = vec4f(0.0); var gs_3 = vec4f(0.0);
  for (var c = 0u; c < F; c++) {
    let w = vec4f(PT4[OW1_4 + c * F4 + fg]);
    let a = vec4f(w_gu4[gbase + c]);
    gs_0 = fma(vec4f(a.x), w, gs_0); gs_1 = fma(vec4f(a.y), w, gs_1);
    gs_2 = fma(vec4f(a.z), w, gs_2); gs_3 = fma(vec4f(a.w), w, gs_3);
  }
  let xn_0 = ${rdSave4('ia0', sv.xn)};
  let xn_1 = ${rdSave4('ia1', sv.xn)};
  let xn_2 = ${rdSave4('ia2', sv.xn)};
  let xn_3 = ${rdSave4('ia3', sv.xn)};
  let sx0 = sig4(xn_0); let gxn_0 = gx2_0 + gs_0 * sx0 * (1.0 + xn_0 * (1.0 - sx0));
  let sx1 = sig4(xn_1); let gxn_1 = gx2_1 + gs_1 * sx1 * (1.0 + xn_1 * (1.0 - sx1));
  let sx2 = sig4(xn_2); let gxn_2 = gx2_2 + gs_2 * sx2 * (1.0 + xn_2 * (1.0 - sx2));
  let sx3 = sig4(xn_3); let gxn_3 = gx2_3 + gs_3 * sx3 * (1.0 + xn_3 * (1.0 - sx3));

  let m4 = vec4f(dot(gxn_0, xn_0), dot(gxn_1, xn_1), dot(gxn_2, xn_2), dot(gxn_3, xn_3));
  let msg4 = subgroupAdd(m4);
  ${nsgPerAq === 1 ? 'let mg = msg4 / f32(F);' : `if ((t & 31u) == 0u) { w_rms[aq * 2u + (fg >> 5u)] = msg4; }
  workgroupBarrier();
  let mg = (w_rms[aq * 2u] + w_rms[aq * 2u + 1u]) / f32(F);`}
  let r1 = vec4f(SAVE[ia0 * SV + ${sv.r1}u], SAVE[ia1 * SV + ${sv.r1}u], SAVE[ia2 * SV + ${sv.r1}u], SAVE[ia3 * SV + ${sv.r1}u]);
  let g1_0 = r1.x * (gxn_0 - xn_0 * mg.x);
  let g1_1 = r1.y * (gxn_1 - xn_1 * mg.y);
  let g1_2 = r1.z * (gxn_2 - xn_2 * mg.z);
  let g1_3 = r1.w * (gxn_3 - xn_3 * mg.w);
  for (var a = 0u; a < 4u; a++) {
    let gi = i0 + aq * 4u + a;
    if (gi < N) {
      var v = g1_0;
      if (a == 1u) { v = g1_1; } else if (a == 2u) { v = g1_2; } else if (a == 3u) { v = g1_3; }
      ${useF16 ? 'let g1b = 2u * (gi * F + f0); G1[g1b + 1u] = f16(v.x); G1[g1b + 3u] = f16(v.y); G1[g1b + 5u] = f16(v.z); G1[g1b + 7u] = f16(v.w);' :
      'G1[gi * F + f0 + 0u] = v.x; G1[gi * F + f0 + 1u] = v.y; G1[gi * F + f0 + 2u] = v.z; G1[gi * F + f0 + 3u] = v.w;'}
    }
  }
}
`;
}

// 2D 2x4 register-tiled postFwd (8 atoms per workgroup of F threads, vec2f weights): ideal at
// medium N where 16-atom tiles leave cores underoccupied while 4-atom scalar tiles read 2x more weights.
export function postFwd2x4WGSL(d) {
  const o = postOffsets(d), sv = saveOffsets(d), FE = d.F + d.NH;
  const F2 = d.F / 2, FE2 = FE / 2, nsgPerAq = F2 / 32;
  const useF16 = Boolean(d.f16);
  const V4 = useF16 ? 'vec4<f16>' : 'vec4f';
  return (useF16 ? 'enable f16;\n' : '') + common(d) + /* wgsl */ `
const FE = ${FE}u; const SV = ${sv.total}u;
const F2 = ${F2}u; const FE2 = ${FE2}u; const T = 8u; const WG = ${d.F}u;
const OW1_2 = ${o.w1 / 2}u; const OB1_2 = ${o.b1 / 2}u;
const OW2_2 = ${o.w2 / 2}u; const OB2_2 = ${o.b2 / 2}u;
const OWE_2 = ${o.we / 2}u; const OBE_2 = ${o.be / 2}u;
const OCDEG = ${o.cdeg}u;
@group(0) @binding(1) var<storage, read> XP: array<vec2f>;
@group(0) @binding(2) var<storage, read> O2: array<vec2f>;
@group(0) @binding(3) var<storage, read> EVP: array<${useF16 ? 'f16' : 'f32'}>;
@group(0) @binding(4) var<storage, read> PW2: array<${useF16 ? 'vec2<f16>' : 'vec2f'}>;
@group(0) @binding(5) var<storage, read_write> XO: array<vec2f>;
@group(0) @binding(6) var<storage, read_write> EVO: array<${useF16 ? 'f16' : 'f32'}>;
@group(0) @binding(7) var<storage, read_write> SAVE: array<f32>;
@group(0) @binding(8) var<storage, read> X0E: array<vec2f>;
@group(0) @binding(9) var<storage, read> EL: array<u32>;

fn PWf(idx: u32) -> f32 { return ${useF16 ? 'f32(PW2[idx >> 1u][idx & 1u])' : 'PW2[idx >> 1u][idx & 1u]'}; }
fn sig2(z: vec2f) -> vec2f { return 1.0 / (1.0 + exp(-z)); }
fn pk4(a: f32, b: f32, c: f32, d: f32) -> ${V4} { return ${useF16 ? 'vec4<f16>(vec4f(a, b, c, d))' : 'vec4f(a, b, c, d)'}; }
fn xin2(ia: u32, fg: u32) -> vec2f {
  let el = EL[2u * ia + 1u];
  if (UD.lr == 0.0) { return X0E[(u32(UD.l0) + el) * F2 + fg]; }
  return UD.lr * XP[ia * F2 + fg] + UD.l0 * X0E[el * F2 + fg];
}

var<workgroup> w_a4: array<${V4}, ${2 * d.F}>;
var<workgroup> w_ev: array<f32, ${8 * d.M}>;
var<workgroup> w_l0: array<vec4f, ${2 * d.NH}>;
var<workgroup> w_eu: array<f32, ${8 * d.NH}>;
var<workgroup> w_rms: array<vec4f, ${2 * nsgPerAq}>;

@compute @workgroup_size(${d.F})
fn main(@builtin(workgroup_id) wg: vec3u, @builtin(local_invocation_index) t: u32) {
  let i0 = atom_id(wg) * 8u;
  let N = UD.n;
  if (i0 >= N) { return; }
  let fg = t % F2; let aq = t / F2; let f0 = fg * 2u;
  let ia0 = min(i0 + aq * 4u + 0u, N - 1u); let ia1 = min(i0 + aq * 4u + 1u, N - 1u);
  let ia2 = min(i0 + aq * 4u + 2u, N - 1u); let ia3 = min(i0 + aq * 4u + 3u, N - 1u);

  let x1_0 = xin2(ia0, fg) + O2[ia0 * F2 + fg];
  let x1_1 = xin2(ia1, fg) + O2[ia1 * F2 + fg];
  let x1_2 = xin2(ia2, fg) + O2[ia2 * F2 + fg];
  let x1_3 = xin2(ia3, fg) + O2[ia3 * F2 + fg];
  let sg4 = subgroupAdd(vec4f(dot(x1_0, x1_0), dot(x1_1, x1_1), dot(x1_2, x1_2), dot(x1_3, x1_3)));
  if ((t & 31u) == 0u) { w_rms[aq * ${nsgPerAq}u + (fg >> 5u)] = sg4; }
  workgroupBarrier();
  var rms4 = w_rms[aq * ${nsgPerAq}u];
  for (var s = 1u; s < ${nsgPerAq}u; s++) { rms4 += w_rms[aq * ${nsgPerAq}u + s]; }
  let r1 = inverseSqrt(rms4 / f32(F) + 1e-6);
  let xn_0 = x1_0 * r1.x; let xn_1 = x1_1 * r1.y; let xn_2 = x1_2 * r1.z; let xn_3 = x1_3 * r1.w;

  let abase = aq * F;
  let sx_0 = xn_0 * sig2(xn_0); let sx_1 = xn_1 * sig2(xn_1); let sx_2 = xn_2 * sig2(xn_2); let sx_3 = xn_3 * sig2(xn_3);
  w_a4[abase + f0 + 0u] = pk4(sx_0.x, sx_1.x, sx_2.x, sx_3.x);
  w_a4[abase + f0 + 1u] = pk4(sx_0.y, sx_1.y, sx_2.y, sx_3.y);
  for (var idx = t; idx < 8u * M; idx += WG) {
    let a = idx / M; let m = idx % M; let ia = min(i0 + a, N - 1u);
    let oi = N * F + ia * M + m;
    let ev1 = ${useF16 ? 'f32(EVP[ia * M + m])' : 'EVP[ia * M + m]'} + O2[oi >> 1u][oi & 1u];
    w_ev[idx] = ev1;
    if (i0 + a < N) { SAVE[ia * SV + ${sv.ev1}u + m] = ev1; }
  }
  workgroupBarrier();

  let b1 = vec2f(PW2[OB1_2 + fg]);
  var z1_0 = b1; var z1_1 = b1; var z1_2 = b1; var z1_3 = b1;
  for (var k = 0u; k < F; k++) {
    let w = vec2f(PW2[OW1_2 + k * F2 + fg]); let a = vec4f(w_a4[abase + k]);
    z1_0 = fma(vec2f(a.x), w, z1_0); z1_1 = fma(vec2f(a.y), w, z1_1);
    z1_2 = fma(vec2f(a.z), w, z1_2); z1_3 = fma(vec2f(a.w), w, z1_3);
  }
  if (t < 2u * NH) {
    let aql = t / NH; let e = t % NH; let cd = PWf(OCDEG + e); var sl = vec4f(0.0);
    for (var m = MOFF[e]; m < MOFF[e + 1u]; m++) {
      let ev4 = vec4f(w_ev[(aql * 4u) * M + m], w_ev[(aql * 4u + 1u) * M + m], w_ev[(aql * 4u + 2u) * M + m], w_ev[(aql * 4u + 3u) * M + m]);
      sl = fma(ev4, ev4, sl);
    }
    w_l0[t] = sl * cd;
  }
  workgroupBarrier();

  for (var a = 0u; a < 4u; a++) {
    let gi = i0 + aq * 4u + a;
    if (gi < N) {
      let sb = gi * SV;
      var xnv = xn_0; var z1v = z1_0;
      if (a == 1u) { xnv = xn_1; z1v = z1_1; } else if (a == 2u) { xnv = xn_2; z1v = z1_2; } else if (a == 3u) { xnv = xn_3; z1v = z1_3; }
      ${useF16 ? `SAVE[sb + ${sv.xn}u + fg] = bitcast<f32>(pack2x16float(xnv));
      SAVE[sb + ${sv.z1}u + fg] = bitcast<f32>(pack2x16float(z1v));` : `SAVE[sb + ${sv.xn}u + f0] = xnv.x; SAVE[sb + ${sv.xn}u + f0 + 1u] = xnv.y;
      SAVE[sb + ${sv.z1}u + f0] = z1v.x; SAVE[sb + ${sv.z1}u + f0 + 1u] = z1v.y;`}
      if (fg == 0u) { SAVE[sb + ${sv.r1}u] = r1[a]; }
    }
  }
  let sz_0 = z1_0 * sig2(z1_0); let sz_1 = z1_1 * sig2(z1_1); let sz_2 = z1_2 * sig2(z1_2); let sz_3 = z1_3 * sig2(z1_3);
  w_a4[abase + f0 + 0u] = pk4(sz_0.x, sz_1.x, sz_2.x, sz_3.x);
  w_a4[abase + f0 + 1u] = pk4(sz_0.y, sz_1.y, sz_2.y, sz_3.y);
  workgroupBarrier();

  let b2 = vec2f(PW2[OB2_2 + fg]);
  var x2_0 = xn_0 + b2; var x2_1 = xn_1 + b2; var x2_2 = xn_2 + b2; var x2_3 = xn_3 + b2;
  for (var k = 0u; k < F; k++) {
    let w = vec2f(PW2[OW2_2 + k * F2 + fg]); let a = vec4f(w_a4[abase + k]);
    x2_0 = fma(vec2f(a.x), w, x2_0); x2_1 = fma(vec2f(a.y), w, x2_1);
    x2_2 = fma(vec2f(a.z), w, x2_2); x2_3 = fma(vec2f(a.w), w, x2_3);
  }
  workgroupBarrier();
  w_a4[abase + f0 + 0u] = pk4(x2_0.x, x2_1.x, x2_2.x, x2_3.x);
  w_a4[abase + f0 + 1u] = pk4(x2_0.y, x2_1.y, x2_2.y, x2_3.y);
  workgroupBarrier();

  let be = vec2f(PW2[OBE_2 + fg]);
  x2_0 += be; x2_1 += be; x2_2 += be; x2_3 += be;
  for (var k = 0u; k < F; k++) {
    let w = vec2f(PW2[OWE_2 + k * FE2 + fg]); let a = vec4f(w_a4[abase + k]);
    x2_0 = fma(vec2f(a.x), w, x2_0); x2_1 = fma(vec2f(a.y), w, x2_1);
    x2_2 = fma(vec2f(a.z), w, x2_2); x2_3 = fma(vec2f(a.w), w, x2_3);
  }
  for (var e = 0u; e < NH; e++) {
    let w = vec2f(PW2[OWE_2 + (F + e) * FE2 + fg]); let a = w_l0[aq * NH + e];
    x2_0 = fma(vec2f(a.x), w, x2_0); x2_1 = fma(vec2f(a.y), w, x2_1);
    x2_2 = fma(vec2f(a.z), w, x2_2); x2_3 = fma(vec2f(a.w), w, x2_3);
  }
  let eh = t >> 5u; let lane = t & 31u;
  var u0 = vec4f(0.0); var u1 = vec4f(0.0);
  for (var k = lane; k < F; k += 32u) {
    let w = PWf(${o.wet}u + eh * FE + k);
    u0 = fma(vec4f(w_a4[k]), vec4f(w), u0); u1 = fma(vec4f(w_a4[F + k]), vec4f(w), u1);
  }
  if (lane < NH) {
    let w = PWf(${o.wet}u + eh * FE + F + lane);
    u0 = fma(w_l0[lane], vec4f(w), u0); u1 = fma(w_l0[NH + lane], vec4f(w), u1);
  }
  let bh = PWf(${o.be}u + F + eh);
  u0 = subgroupAdd(u0) + bh; u1 = subgroupAdd(u1) + bh;
  if (lane == 0u) {
    for (var a = 0u; a < 4u; a++) {
      w_eu[a * NH + eh] = u0[a]; if (i0 + a < N) { SAVE[(i0 + a) * SV + ${sv.eu}u + eh] = u0[a]; }
      w_eu[(4u + a) * NH + eh] = u1[a]; if (i0 + 4u + a < N) { SAVE[(i0 + 4u + a) * SV + ${sv.eu}u + eh] = u1[a]; }
    }
  }
  workgroupBarrier();
  if (i0 + aq * 4u + 0u < N) { XO[(i0 + aq * 4u + 0u) * F2 + fg] = x2_0; }
  if (i0 + aq * 4u + 1u < N) { XO[(i0 + aq * 4u + 1u) * F2 + fg] = x2_1; }
  if (i0 + aq * 4u + 2u < N) { XO[(i0 + aq * 4u + 2u) * F2 + fg] = x2_2; }
  if (i0 + aq * 4u + 3u < N) { XO[(i0 + aq * 4u + 3u) * F2 + fg] = x2_3; }
  for (var idx = t; idx < 8u * M; idx += WG) {
    let a = idx / M; let m = idx % M; let gi = i0 + a;
    if (gi < N) { EVO[gi * M + m] = ${useF16 ? 'f16(' : ''}w_ev[idx] * (1.0 + w_eu[a * NH + MDA[m]])${useF16 ? ')' : ''}; }
  }
}
`;
}

export function postBwd2x4WGSL(d) {
  const o = postOffsets(d), sv = saveOffsets(d), FE = d.F + d.NH;
  const F2 = d.F / 2, FE2 = FE / 2, nsgPerAq = F2 / 32;
  const useF16 = Boolean(d.f16);
  const V4 = useF16 ? 'vec4<f16>' : 'vec4f';
  const cvtG1 = (x) => (useF16 ? `f16(${x})` : x);
  return (useF16 ? 'enable f16;\n' : '') + common(d) + /* wgsl */ `
const FE = ${FE}u; const SV = ${sv.total}u;
const F2 = ${F2}u; const FE2 = ${FE2}u; const T = 8u; const WG = ${d.F}u;
const OW1_2 = ${o.w1 / 2}u; const OW2_2 = ${o.w2 / 2}u; const OWE_2 = ${o.we / 2}u;
const OCDEG = ${o.cdeg}u;
@group(0) @binding(1) var<storage, read> GXO: array<vec2f>;
@group(0) @binding(2) var<storage, read> GEVO: array<f32>;
@group(0) @binding(3) var<storage, read> SAVE: array<f32>;
@group(0) @binding(4) var<storage, read> PT2: array<${useF16 ? 'vec2<f16>' : 'vec2f'}>;
@group(0) @binding(5) var<storage, read_write> G1: array<${useF16 ? 'f16' : 'f32'}>;

fn PTf(idx: u32) -> f32 { return ${useF16 ? 'f32(PT2[idx >> 1u][idx & 1u])' : 'PT2[idx >> 1u][idx & 1u]'}; }
fn sig2(z: vec2f) -> vec2f { return 1.0 / (1.0 + exp(-z)); }
fn pk4(a: f32, b: f32, c: f32, d: f32) -> ${V4} { return ${useF16 ? 'vec4<f16>(vec4f(a, b, c, d))' : 'vec4f(a, b, c, d)'}; }

var<workgroup> w_gu4: array<${V4}, ${2 * FE}>;
var<workgroup> w_t: array<f32, ${8 * d.M}>;
var<workgroup> w_gl0: array<vec4f, ${2 * d.NH}>;
var<workgroup> w_rms: array<vec4f, ${2 * nsgPerAq}>;

@compute @workgroup_size(${d.F})
fn main(@builtin(workgroup_id) wg: vec3u, @builtin(local_invocation_index) t: u32) {
  let i0 = atom_id(wg) * 8u;
  let N = UD.n;
  if (i0 >= N) { return; }
  let fg = t % F2; let aq = t / F2; let f0 = fg * 2u;
  let ia0 = min(i0 + aq * 4u + 0u, N - 1u); let ia1 = min(i0 + aq * 4u + 1u, N - 1u);
  let ia2 = min(i0 + aq * 4u + 2u, N - 1u); let ia3 = min(i0 + aq * 4u + 3u, N - 1u);

  let gxo_0 = GXO[ia0 * F2 + fg];
  let gxo_1 = GXO[ia1 * F2 + fg];
  let gxo_2 = GXO[ia2 * F2 + fg];
  let gxo_3 = GXO[ia3 * F2 + fg];
  let gbase = aq * FE;
  w_gu4[gbase + f0 + 0u] = pk4(gxo_0.x, gxo_1.x, gxo_2.x, gxo_3.x);
  w_gu4[gbase + f0 + 1u] = pk4(gxo_0.y, gxo_1.y, gxo_2.y, gxo_3.y);

  for (var idx = t; idx < 8u * M; idx += WG) {
    let a = idx / M; let m = idx % M; let ia = min(i0 + a, N - 1u);
    w_t[idx] = GEVO[ia * M + m] * SAVE[ia * SV + ${sv.ev1}u + m];
  }
  workgroupBarrier();
  if (t < 2u * NH) {
    let aql = t / NH; let e = t % NH; var sl = vec4f(0.0);
    for (var m = MOFF[e]; m < MOFF[e + 1u]; m++) {
      sl += vec4f(w_t[(aql * 4u) * M + m], w_t[(aql * 4u + 1u) * M + m], w_t[(aql * 4u + 2u) * M + m], w_t[(aql * 4u + 3u) * M + m]);
    }
    w_gu4[aql * FE + F + e] = ${useF16 ? 'vec4<f16>(sl)' : 'sl'};
  }
  workgroupBarrier();

  var gx2_0 = gxo_0; var gx2_1 = gxo_1; var gx2_2 = gxo_2; var gx2_3 = gxo_3;
  for (var c = 0u; c < FE; c++) {
    let w = vec2f(PT2[OWE_2 + c * FE2 + fg]); let a = vec4f(w_gu4[gbase + c]);
    gx2_0 = fma(vec2f(a.x), w, gx2_0); gx2_1 = fma(vec2f(a.y), w, gx2_1);
    gx2_2 = fma(vec2f(a.z), w, gx2_2); gx2_3 = fma(vec2f(a.w), w, gx2_3);
  }
  let eh = t >> 5u; let lane = t & 31u;
  var u0 = vec4f(0.0); var u1 = vec4f(0.0);
  for (var c = lane; c < FE; c += 32u) {
    let w = PTf(${o.wet}u + eh * FE + c);
    u0 = fma(vec4f(w_gu4[c]), vec4f(w), u0); u1 = fma(vec4f(w_gu4[FE + c]), vec4f(w), u1);
  }
  let cd = PTf(OCDEG + eh);
  u0 = subgroupAdd(u0) * cd; u1 = subgroupAdd(u1) * cd;
  if (lane == 0u) { w_gl0[eh] = u0; w_gl0[NH + eh] = u1; }
  workgroupBarrier();
  for (var idx = t; idx < 8u * M; idx += WG) {
    let a = idx / M; let m = idx % M; let gi = i0 + a;
    if (gi < N) {
      let e = MDA[m];
      G1[${useF16 ? '2u * N * F' : 'N * F'} + gi * M + m] = ${cvtG1(`GEVO[gi * M + m] * (1.0 + SAVE[gi * SV + ${sv.eu}u + e])
        + 2.0 * SAVE[gi * SV + ${sv.ev1}u + m] * w_gl0[(a >> 2u) * NH + e][a & 3u]`)};
    }
  }
  w_gu4[gbase + f0 + 0u] = pk4(gx2_0.x, gx2_1.x, gx2_2.x, gx2_3.x);
  w_gu4[gbase + f0 + 1u] = pk4(gx2_0.y, gx2_1.y, gx2_2.y, gx2_3.y);
  workgroupBarrier();

  var gh_0 = vec2f(0.0); var gh_1 = vec2f(0.0); var gh_2 = vec2f(0.0); var gh_3 = vec2f(0.0);
  for (var c = 0u; c < F; c++) {
    let w = vec2f(PT2[OW2_2 + c * F2 + fg]); let a = vec4f(w_gu4[gbase + c]);
    gh_0 = fma(vec2f(a.x), w, gh_0); gh_1 = fma(vec2f(a.y), w, gh_1);
    gh_2 = fma(vec2f(a.z), w, gh_2); gh_3 = fma(vec2f(a.w), w, gh_3);
  }
  ${useF16 ? `let z1_0 = unpack2x16float(bitcast<u32>(SAVE[ia0 * SV + ${sv.z1}u + fg]));
  let z1_1 = unpack2x16float(bitcast<u32>(SAVE[ia1 * SV + ${sv.z1}u + fg]));
  let z1_2 = unpack2x16float(bitcast<u32>(SAVE[ia2 * SV + ${sv.z1}u + fg]));
  let z1_3 = unpack2x16float(bitcast<u32>(SAVE[ia3 * SV + ${sv.z1}u + fg]));` : `let z1_0 = vec2f(SAVE[ia0 * SV + ${sv.z1}u + f0], SAVE[ia0 * SV + ${sv.z1}u + f0 + 1u]);
  let z1_1 = vec2f(SAVE[ia1 * SV + ${sv.z1}u + f0], SAVE[ia1 * SV + ${sv.z1}u + f0 + 1u]);
  let z1_2 = vec2f(SAVE[ia2 * SV + ${sv.z1}u + f0], SAVE[ia2 * SV + ${sv.z1}u + f0 + 1u]);
  let z1_3 = vec2f(SAVE[ia3 * SV + ${sv.z1}u + f0], SAVE[ia3 * SV + ${sv.z1}u + f0 + 1u]);`}
  let sz0 = sig2(z1_0); let gz_0 = gh_0 * sz0 * (1.0 + z1_0 * (1.0 - sz0));
  let sz1 = sig2(z1_1); let gz_1 = gh_1 * sz1 * (1.0 + z1_1 * (1.0 - sz1));
  let sz2 = sig2(z1_2); let gz_2 = gh_2 * sz2 * (1.0 + z1_2 * (1.0 - sz2));
  let sz3 = sig2(z1_3); let gz_3 = gh_3 * sz3 * (1.0 + z1_3 * (1.0 - sz3));
  workgroupBarrier();
  w_gu4[gbase + f0 + 0u] = pk4(gz_0.x, gz_1.x, gz_2.x, gz_3.x);
  w_gu4[gbase + f0 + 1u] = pk4(gz_0.y, gz_1.y, gz_2.y, gz_3.y);
  workgroupBarrier();

  var gs_0 = vec2f(0.0); var gs_1 = vec2f(0.0); var gs_2 = vec2f(0.0); var gs_3 = vec2f(0.0);
  for (var c = 0u; c < F; c++) {
    let w = vec2f(PT2[OW1_2 + c * F2 + fg]); let a = vec4f(w_gu4[gbase + c]);
    gs_0 = fma(vec2f(a.x), w, gs_0); gs_1 = fma(vec2f(a.y), w, gs_1);
    gs_2 = fma(vec2f(a.z), w, gs_2); gs_3 = fma(vec2f(a.w), w, gs_3);
  }
  ${useF16 ? `let xn_0 = unpack2x16float(bitcast<u32>(SAVE[ia0 * SV + ${sv.xn}u + fg]));
  let xn_1 = unpack2x16float(bitcast<u32>(SAVE[ia1 * SV + ${sv.xn}u + fg]));
  let xn_2 = unpack2x16float(bitcast<u32>(SAVE[ia2 * SV + ${sv.xn}u + fg]));
  let xn_3 = unpack2x16float(bitcast<u32>(SAVE[ia3 * SV + ${sv.xn}u + fg]));` : `let xn_0 = vec2f(SAVE[ia0 * SV + ${sv.xn}u + f0], SAVE[ia0 * SV + ${sv.xn}u + f0 + 1u]);
  let xn_1 = vec2f(SAVE[ia1 * SV + ${sv.xn}u + f0], SAVE[ia1 * SV + ${sv.xn}u + f0 + 1u]);
  let xn_2 = vec2f(SAVE[ia2 * SV + ${sv.xn}u + f0], SAVE[ia2 * SV + ${sv.xn}u + f0 + 1u]);
  let xn_3 = vec2f(SAVE[ia3 * SV + ${sv.xn}u + f0], SAVE[ia3 * SV + ${sv.xn}u + f0 + 1u]);`}
  let sx0 = sig2(xn_0); let gxn_0 = gx2_0 + gs_0 * sx0 * (1.0 + xn_0 * (1.0 - sx0));
  let sx1 = sig2(xn_1); let gxn_1 = gx2_1 + gs_1 * sx1 * (1.0 + xn_1 * (1.0 - sx1));
  let sx2 = sig2(xn_2); let gxn_2 = gx2_2 + gs_2 * sx2 * (1.0 + xn_2 * (1.0 - sx2));
  let sx3 = sig2(xn_3); let gxn_3 = gx2_3 + gs_3 * sx3 * (1.0 + xn_3 * (1.0 - sx3));

  let msg4 = subgroupAdd(vec4f(dot(gxn_0, xn_0), dot(gxn_1, xn_1), dot(gxn_2, xn_2), dot(gxn_3, xn_3)));
  if ((t & 31u) == 0u) { w_rms[aq * ${nsgPerAq}u + (fg >> 5u)] = msg4; }
  workgroupBarrier();
  var msum = w_rms[aq * ${nsgPerAq}u];
  for (var s = 1u; s < ${nsgPerAq}u; s++) { msum += w_rms[aq * ${nsgPerAq}u + s]; }
  let mg = msum / f32(F);
  let r1 = vec4f(SAVE[ia0 * SV + ${sv.r1}u], SAVE[ia1 * SV + ${sv.r1}u], SAVE[ia2 * SV + ${sv.r1}u], SAVE[ia3 * SV + ${sv.r1}u]);
  let g1_0 = r1.x * (gxn_0 - xn_0 * mg.x); let g1_1 = r1.y * (gxn_1 - xn_1 * mg.y);
  let g1_2 = r1.z * (gxn_2 - xn_2 * mg.z); let g1_3 = r1.w * (gxn_3 - xn_3 * mg.w);
  for (var a = 0u; a < 4u; a++) {
    let gi = i0 + aq * 4u + a;
    if (gi < N) {
      var v = g1_0;
      if (a == 1u) { v = g1_1; } else if (a == 2u) { v = g1_2; } else if (a == 3u) { v = g1_3; }
      ${useF16 ? 'let g1b = 2u * (gi * F + f0); G1[g1b + 1u] = f16(v.x); G1[g1b + 3u] = f16(v.y);' :
      'G1[gi * F + f0] = v.x; G1[gi * F + f0 + 1u] = v.y;'}
    }
  }
}
`;
}

// 2D 4x8 register-tiled postFwd / postBwd (16 atoms per workgroup of F/2 threads, each thread
// computing 4 features x 8 atoms per vec4f weight load -> 2x lower weight bandwidth at large N).
export function postFwd4x8WGSL(d) {
  const o = postOffsets(d), sv = saveOffsets(d), FE = d.F + d.NH;
  const F4 = d.F / 4, FE4 = FE / 4, NAQ = 2, T = 16, WG = NAQ * F4, nsgPerAq = F4 / 32;
  const useF16 = Boolean(d.f16);
  const V4 = useF16 ? 'vec4<f16>' : 'vec4f';
  return (useF16 ? 'enable f16;\n' : '') + common(d) + /* wgsl */ `
const FE = ${FE}u; const SV = ${sv.total}u;
const F4 = ${F4}u; const FE4 = ${FE4}u; const T = ${T}u; const WG = ${WG}u;
const OW1_4 = ${o.w1 / 4}u; const OB1_4 = ${o.b1 / 4}u;
const OW2_4 = ${o.w2 / 4}u; const OB2_4 = ${o.b2 / 4}u;
const OWE_4 = ${o.we / 4}u; const OBE_4 = ${o.be / 4}u;
const OCDEG = ${o.cdeg}u;
@group(0) @binding(1) var<storage, read> XP: array<vec4f>;
@group(0) @binding(2) var<storage, read> O4: array<vec4f>;
@group(0) @binding(3) var<storage, read> EVP: array<${useF16 ? 'f16' : 'f32'}>;
@group(0) @binding(4) var<storage, read> PW4: array<${V4}>;
@group(0) @binding(5) var<storage, read_write> XO: array<vec4f>;
@group(0) @binding(6) var<storage, read_write> EVO: array<${useF16 ? 'f16' : 'f32'}>;
@group(0) @binding(7) var<storage, read_write> SAVE: array<f32>;
@group(0) @binding(8) var<storage, read> X0E: array<vec4f>;
@group(0) @binding(9) var<storage, read> EL: array<u32>;

fn PWf(idx: u32) -> f32 { return ${useF16 ? 'f32(PW4[idx >> 2u][idx & 3u])' : 'PW4[idx >> 2u][idx & 3u]'}; }
fn sig4(z: vec4f) -> vec4f { return 1.0 / (1.0 + exp(-z)); }
fn pk4(a: f32, b: f32, c: f32, d: f32) -> ${V4} { return ${useF16 ? 'vec4<f16>(vec4f(a, b, c, d))' : 'vec4f(a, b, c, d)'}; }
fn xin4(ia: u32, fg: u32) -> vec4f {
  let el = EL[2u * ia + 1u];
  if (UD.lr == 0.0) { return X0E[(u32(UD.l0) + el) * F4 + fg]; }
  return UD.lr * XP[ia * F4 + fg] + UD.l0 * X0E[el * F4 + fg];
}

var<workgroup> w_a4: array<${V4}, ${4 * d.F}>;
var<workgroup> w_ev: array<f32, ${16 * d.M}>;
var<workgroup> w_l0: array<vec4f, ${4 * d.NH}>;
var<workgroup> w_eu: array<f32, ${16 * d.NH}>;
${nsgPerAq > 1 ? `var<workgroup> w_rms: array<vec4f, ${4 * nsgPerAq}>;` : ''}

@compute @workgroup_size(${WG})
fn main(@builtin(workgroup_id) wg: vec3u, @builtin(local_invocation_index) t: u32) {
  let i0 = atom_id(wg) * T;
  let N = UD.n;
  if (i0 >= N) { return; }
  let fg = t % F4; let aq = t / F4; let f0 = fg * 4u;
  ${[0, 1].map((p) => `
  let ia${p}_0 = min(i0 + (aq * 2u + ${p}u) * 4u + 0u, N - 1u); let ia${p}_1 = min(i0 + (aq * 2u + ${p}u) * 4u + 1u, N - 1u);
  let ia${p}_2 = min(i0 + (aq * 2u + ${p}u) * 4u + 2u, N - 1u); let ia${p}_3 = min(i0 + (aq * 2u + ${p}u) * 4u + 3u, N - 1u);
  let x1_${p}_0 = xin4(ia${p}_0, fg) + O4[ia${p}_0 * F4 + fg];
  let x1_${p}_1 = xin4(ia${p}_1, fg) + O4[ia${p}_1 * F4 + fg];
  let x1_${p}_2 = xin4(ia${p}_2, fg) + O4[ia${p}_2 * F4 + fg];
  let x1_${p}_3 = xin4(ia${p}_3, fg) + O4[ia${p}_3 * F4 + fg];
  let sg_${p} = subgroupAdd(vec4f(dot(x1_${p}_0, x1_${p}_0), dot(x1_${p}_1, x1_${p}_1), dot(x1_${p}_2, x1_${p}_2), dot(x1_${p}_3, x1_${p}_3)));
  ${nsgPerAq > 1 ? `if ((t & 31u) == 0u) { w_rms[(aq * 2u + ${p}u) * 2u + (fg >> 5u)] = sg_${p}; }` : ''}`).join('\n')}
  ${nsgPerAq > 1 ? 'workgroupBarrier();' : ''}
  ${[0, 1].map((p) => `
  let r1_${p} = ${nsgPerAq === 1
    ? `inverseSqrt(sg_${p} / f32(F) + 1e-6)`
    : `inverseSqrt((w_rms[(aq * 2u + ${p}u) * 2u] + w_rms[(aq * 2u + ${p}u) * 2u + 1u]) / f32(F) + 1e-6)`};
  let xn_${p}_0 = x1_${p}_0 * r1_${p}.x; let xn_${p}_1 = x1_${p}_1 * r1_${p}.y; let xn_${p}_2 = x1_${p}_2 * r1_${p}.z; let xn_${p}_3 = x1_${p}_3 * r1_${p}.w;
  let ab${p} = (aq * 2u + ${p}u) * F;
  { let s0 = xn_${p}_0 * sig4(xn_${p}_0); let s1 = xn_${p}_1 * sig4(xn_${p}_1); let s2 = xn_${p}_2 * sig4(xn_${p}_2); let s3 = xn_${p}_3 * sig4(xn_${p}_3);
    w_a4[ab${p} + f0 + 0u] = pk4(s0.x, s1.x, s2.x, s3.x); w_a4[ab${p} + f0 + 1u] = pk4(s0.y, s1.y, s2.y, s3.y);
    w_a4[ab${p} + f0 + 2u] = pk4(s0.z, s1.z, s2.z, s3.z); w_a4[ab${p} + f0 + 3u] = pk4(s0.w, s1.w, s2.w, s3.w); }`).join('\n')}

  for (var idx = t; idx < T * M; idx += WG) {
    let a = idx / M; let m = idx % M; let ia = min(i0 + a, N - 1u);
    let oi = N * F + ia * M + m;
    let ev1 = ${useF16 ? 'f32(EVP[ia * M + m])' : 'EVP[ia * M + m]'} + O4[oi >> 2u][oi & 3u];
    w_ev[idx] = ev1;
    if (i0 + a < N) { SAVE[ia * SV + ${sv.ev1}u + m] = ev1; }
  }
  workgroupBarrier();

  let b1 = vec4f(PW4[OB1_4 + fg]);
  var z1_0_0 = b1; var z1_0_1 = b1; var z1_0_2 = b1; var z1_0_3 = b1;
  var z1_1_0 = b1; var z1_1_1 = b1; var z1_1_2 = b1; var z1_1_3 = b1;
  for (var k = 0u; k < F; k++) {
    let w = vec4f(PW4[OW1_4 + k * F4 + fg]);
    let a0 = vec4f(w_a4[ab0 + k]); let a1 = vec4f(w_a4[ab1 + k]);
    z1_0_0 = fma(vec4f(a0.x), w, z1_0_0); z1_0_1 = fma(vec4f(a0.y), w, z1_0_1);
    z1_0_2 = fma(vec4f(a0.z), w, z1_0_2); z1_0_3 = fma(vec4f(a0.w), w, z1_0_3);
    z1_1_0 = fma(vec4f(a1.x), w, z1_1_0); z1_1_1 = fma(vec4f(a1.y), w, z1_1_1);
    z1_1_2 = fma(vec4f(a1.z), w, z1_1_2); z1_1_3 = fma(vec4f(a1.w), w, z1_1_3);
  }
  if (t < 4u * NH) {
    let aql = t / NH; let e = t % NH; let cd = PWf(OCDEG + e); var sl = vec4f(0.0);
    for (var m = MOFF[e]; m < MOFF[e + 1u]; m++) {
      let ev4 = vec4f(w_ev[(aql * 4u) * M + m], w_ev[(aql * 4u + 1u) * M + m], w_ev[(aql * 4u + 2u) * M + m], w_ev[(aql * 4u + 3u) * M + m]);
      sl = fma(ev4, ev4, sl);
    }
    w_l0[t] = sl * cd;
  }
  workgroupBarrier();

  ${[0, 1].map((p) => `
  for (var a = 0u; a < 4u; a++) {
    let gi = i0 + (aq * 2u + ${p}u) * 4u + a;
    if (gi < N) {
      let sb = gi * SV;
      var xnv = xn_${p}_0; var z1v = z1_${p}_0;
      if (a == 1u) { xnv = xn_${p}_1; z1v = z1_${p}_1; } else if (a == 2u) { xnv = xn_${p}_2; z1v = z1_${p}_2; } else if (a == 3u) { xnv = xn_${p}_3; z1v = z1_${p}_3; }
      ${useF16 ? `SAVE[sb + ${sv.xn}u + fg * 2u] = bitcast<f32>(pack2x16float(xnv.xy)); SAVE[sb + ${sv.xn}u + fg * 2u + 1u] = bitcast<f32>(pack2x16float(xnv.zw));
      SAVE[sb + ${sv.z1}u + fg * 2u] = bitcast<f32>(pack2x16float(z1v.xy)); SAVE[sb + ${sv.z1}u + fg * 2u + 1u] = bitcast<f32>(pack2x16float(z1v.zw));` :
      `SAVE[sb + ${sv.xn}u + f0] = xnv.x; SAVE[sb + ${sv.xn}u + f0 + 1u] = xnv.y; SAVE[sb + ${sv.xn}u + f0 + 2u] = xnv.z; SAVE[sb + ${sv.xn}u + f0 + 3u] = xnv.w;
      SAVE[sb + ${sv.z1}u + f0] = z1v.x; SAVE[sb + ${sv.z1}u + f0 + 1u] = z1v.y; SAVE[sb + ${sv.z1}u + f0 + 2u] = z1v.z; SAVE[sb + ${sv.z1}u + f0 + 3u] = z1v.w;`}
      if (fg == 0u) { SAVE[sb + ${sv.r1}u] = r1_${p}[a]; }
    }
  }
  { let s0 = z1_${p}_0 * sig4(z1_${p}_0); let s1 = z1_${p}_1 * sig4(z1_${p}_1); let s2 = z1_${p}_2 * sig4(z1_${p}_2); let s3 = z1_${p}_3 * sig4(z1_${p}_3);
    w_a4[ab${p} + f0 + 0u] = pk4(s0.x, s1.x, s2.x, s3.x); w_a4[ab${p} + f0 + 1u] = pk4(s0.y, s1.y, s2.y, s3.y);
    w_a4[ab${p} + f0 + 2u] = pk4(s0.z, s1.z, s2.z, s3.z); w_a4[ab${p} + f0 + 3u] = pk4(s0.w, s1.w, s2.w, s3.w); }`).join('\n')}
  workgroupBarrier();

  let b2 = vec4f(PW4[OB2_4 + fg]);
  var x2_0_0 = xn_0_0 + b2; var x2_0_1 = xn_0_1 + b2; var x2_0_2 = xn_0_2 + b2; var x2_0_3 = xn_0_3 + b2;
  var x2_1_0 = xn_1_0 + b2; var x2_1_1 = xn_1_1 + b2; var x2_1_2 = xn_1_2 + b2; var x2_1_3 = xn_1_3 + b2;
  for (var k = 0u; k < F; k++) {
    let w = vec4f(PW4[OW2_4 + k * F4 + fg]);
    let a0 = vec4f(w_a4[ab0 + k]); let a1 = vec4f(w_a4[ab1 + k]);
    x2_0_0 = fma(vec4f(a0.x), w, x2_0_0); x2_0_1 = fma(vec4f(a0.y), w, x2_0_1);
    x2_0_2 = fma(vec4f(a0.z), w, x2_0_2); x2_0_3 = fma(vec4f(a0.w), w, x2_0_3);
    x2_1_0 = fma(vec4f(a1.x), w, x2_1_0); x2_1_1 = fma(vec4f(a1.y), w, x2_1_1);
    x2_1_2 = fma(vec4f(a1.z), w, x2_1_2); x2_1_3 = fma(vec4f(a1.w), w, x2_1_3);
  }
  workgroupBarrier();
  ${[0, 1].map((p) => `
  w_a4[ab${p} + f0 + 0u] = pk4(x2_${p}_0.x, x2_${p}_1.x, x2_${p}_2.x, x2_${p}_3.x); w_a4[ab${p} + f0 + 1u] = pk4(x2_${p}_0.y, x2_${p}_1.y, x2_${p}_2.y, x2_${p}_3.y);
  w_a4[ab${p} + f0 + 2u] = pk4(x2_${p}_0.z, x2_${p}_1.z, x2_${p}_2.z, x2_${p}_3.z); w_a4[ab${p} + f0 + 3u] = pk4(x2_${p}_0.w, x2_${p}_1.w, x2_${p}_2.w, x2_${p}_3.w);`).join('\n')}
  workgroupBarrier();

  let be = vec4f(PW4[OBE_4 + fg]);
  x2_0_0 += be; x2_0_1 += be; x2_0_2 += be; x2_0_3 += be;
  x2_1_0 += be; x2_1_1 += be; x2_1_2 += be; x2_1_3 += be;
  for (var k = 0u; k < F; k++) {
    let w = vec4f(PW4[OWE_4 + k * FE4 + fg]);
    let a0 = vec4f(w_a4[ab0 + k]); let a1 = vec4f(w_a4[ab1 + k]);
    x2_0_0 = fma(vec4f(a0.x), w, x2_0_0); x2_0_1 = fma(vec4f(a0.y), w, x2_0_1);
    x2_0_2 = fma(vec4f(a0.z), w, x2_0_2); x2_0_3 = fma(vec4f(a0.w), w, x2_0_3);
    x2_1_0 = fma(vec4f(a1.x), w, x2_1_0); x2_1_1 = fma(vec4f(a1.y), w, x2_1_1);
    x2_1_2 = fma(vec4f(a1.z), w, x2_1_2); x2_1_3 = fma(vec4f(a1.w), w, x2_1_3);
  }
  for (var e = 0u; e < NH; e++) {
    let w = vec4f(PW4[OWE_4 + (F + e) * FE4 + fg]);
    let a0 = w_l0[(aq * 2u) * NH + e]; let a1 = w_l0[(aq * 2u + 1u) * NH + e];
    x2_0_0 = fma(vec4f(a0.x), w, x2_0_0); x2_0_1 = fma(vec4f(a0.y), w, x2_0_1);
    x2_0_2 = fma(vec4f(a0.z), w, x2_0_2); x2_0_3 = fma(vec4f(a0.w), w, x2_0_3);
    x2_1_0 = fma(vec4f(a1.x), w, x2_1_0); x2_1_1 = fma(vec4f(a1.y), w, x2_1_1);
    x2_1_2 = fma(vec4f(a1.z), w, x2_1_2); x2_1_3 = fma(vec4f(a1.w), w, x2_1_3);
  }
  {
    let nsg = WG / 32u; let sgi = t >> 5u; let lane = t & 31u;
    for (var step = 0u; step < (NH + nsg - 1u) / nsg; step++) {
      let eh = step * nsg + sgi; let ok = eh < NH; let ehc = min(eh, NH - 1u);
      var uq0 = vec4f(0.0); var uq1 = vec4f(0.0); var uq2 = vec4f(0.0); var uq3 = vec4f(0.0);
      if (ok) {
        for (var k = lane; k < F; k += 32u) {
          let w = PWf(${o.wet}u + ehc * FE + k);
          uq0 = fma(vec4f(w_a4[0u * F + k]), vec4f(w), uq0); uq1 = fma(vec4f(w_a4[1u * F + k]), vec4f(w), uq1);
          uq2 = fma(vec4f(w_a4[2u * F + k]), vec4f(w), uq2); uq3 = fma(vec4f(w_a4[3u * F + k]), vec4f(w), uq3);
        }
        if (lane < NH) {
          let w = PWf(${o.wet}u + ehc * FE + F + lane);
          uq0 = fma(w_l0[0u * NH + lane], vec4f(w), uq0); uq1 = fma(w_l0[1u * NH + lane], vec4f(w), uq1);
          uq2 = fma(w_l0[2u * NH + lane], vec4f(w), uq2); uq3 = fma(w_l0[3u * NH + lane], vec4f(w), uq3);
        }
      }
      let bh = PWf(${o.be}u + F + ehc);
      uq0 = subgroupAdd(uq0) + bh; uq1 = subgroupAdd(uq1) + bh; uq2 = subgroupAdd(uq2) + bh; uq3 = subgroupAdd(uq3) + bh;
      if (ok && lane == 0u) {
        for (var a = 0u; a < 4u; a++) {
          w_eu[(0u + a) * NH + ehc] = uq0[a]; if (i0 + a < N) { SAVE[(i0 + a) * SV + ${sv.eu}u + ehc] = uq0[a]; }
          w_eu[(4u + a) * NH + ehc] = uq1[a]; if (i0 + 4u + a < N) { SAVE[(i0 + 4u + a) * SV + ${sv.eu}u + ehc] = uq1[a]; }
          w_eu[(8u + a) * NH + ehc] = uq2[a]; if (i0 + 8u + a < N) { SAVE[(i0 + 8u + a) * SV + ${sv.eu}u + ehc] = uq2[a]; }
          w_eu[(12u + a) * NH + ehc] = uq3[a]; if (i0 + 12u + a < N) { SAVE[(i0 + 12u + a) * SV + ${sv.eu}u + ehc] = uq3[a]; }
        }
      }
    }
  }
  workgroupBarrier();
  ${[0, 1].map((p) => [0, 1, 2, 3].map((a) => `
  if (i0 + (aq * 2u + ${p}u) * 4u + ${a}u < N) { XO[(i0 + (aq * 2u + ${p}u) * 4u + ${a}u) * F4 + fg] = x2_${p}_${a}; }`).join('')).join('')}
  for (var idx = t; idx < T * M; idx += WG) {
    let a = idx / M; let m = idx % M; let gi = i0 + a;
    if (gi < N) { EVO[gi * M + m] = ${useF16 ? 'f16(' : ''}w_ev[idx] * (1.0 + w_eu[a * NH + MDA[m]])${useF16 ? ')' : ''}; }
  }
}
`;
}

export function postBwd4x8WGSL(d) {
  const o = postOffsets(d), sv = saveOffsets(d), FE = d.F + d.NH;
  const F4 = d.F / 4, FE4 = FE / 4, NAQ = 2, T = 16, WG = NAQ * F4, nsgPerAq = F4 / 32;
  const useF16 = Boolean(d.f16);
  const V4 = useF16 ? 'vec4<f16>' : 'vec4f';
  const cvtG1 = (x) => (useF16 ? `f16(${x})` : x);
  const rdSave4 = (ia, off) => (useF16
    ? `vec4f(unpack2x16float(bitcast<u32>(SAVE[${ia} * SV + ${off}u + fg * 2u])), unpack2x16float(bitcast<u32>(SAVE[${ia} * SV + ${off}u + fg * 2u + 1u])))`
    : `vec4f(SAVE[${ia} * SV + ${off}u + f0], SAVE[${ia} * SV + ${off}u + f0 + 1u], SAVE[${ia} * SV + ${off}u + f0 + 2u], SAVE[${ia} * SV + ${off}u + f0 + 3u])`);
  return (useF16 ? 'enable f16;\n' : '') + common(d) + /* wgsl */ `
const FE = ${FE}u; const SV = ${sv.total}u;
const F4 = ${F4}u; const FE4 = ${FE4}u; const T = ${T}u; const WG = ${WG}u;
const OW1_4 = ${o.w1 / 4}u; const OW2_4 = ${o.w2 / 4}u; const OWE_4 = ${o.we / 4}u;
const OCDEG = ${o.cdeg}u;
@group(0) @binding(1) var<storage, read> GXO: array<vec4f>;
@group(0) @binding(2) var<storage, read> GEVO: array<f32>;
@group(0) @binding(3) var<storage, read> SAVE: array<f32>;
@group(0) @binding(4) var<storage, read> PT4: array<${V4}>;
@group(0) @binding(5) var<storage, read_write> G1: array<${useF16 ? 'f16' : 'f32'}>;

fn PTf(idx: u32) -> f32 { return ${useF16 ? 'f32(PT4[idx >> 2u][idx & 3u])' : 'PT4[idx >> 2u][idx & 3u]'}; }
fn sig4(z: vec4f) -> vec4f { return 1.0 / (1.0 + exp(-z)); }
fn pk4(a: f32, b: f32, c: f32, d: f32) -> ${V4} { return ${useF16 ? 'vec4<f16>(vec4f(a, b, c, d))' : 'vec4f(a, b, c, d)'}; }

var<workgroup> w_gu4: array<${V4}, ${4 * FE}>;
var<workgroup> w_t: array<f32, ${16 * d.M}>;
var<workgroup> w_gl0: array<vec4f, ${4 * d.NH}>;
${nsgPerAq > 1 ? `var<workgroup> w_rms: array<vec4f, ${4 * nsgPerAq}>;` : ''}

@compute @workgroup_size(${WG})
fn main(@builtin(workgroup_id) wg: vec3u, @builtin(local_invocation_index) t: u32) {
  let i0 = atom_id(wg) * T;
  let N = UD.n;
  if (i0 >= N) { return; }
  let fg = t % F4; let aq = t / F4; let f0 = fg * 4u;
  ${[0, 1].map((p) => `
  let ia${p}_0 = min(i0 + (aq * 2u + ${p}u) * 4u + 0u, N - 1u); let ia${p}_1 = min(i0 + (aq * 2u + ${p}u) * 4u + 1u, N - 1u);
  let ia${p}_2 = min(i0 + (aq * 2u + ${p}u) * 4u + 2u, N - 1u); let ia${p}_3 = min(i0 + (aq * 2u + ${p}u) * 4u + 3u, N - 1u);
  let gxo_${p}_0 = GXO[ia${p}_0 * F4 + fg]; let gxo_${p}_1 = GXO[ia${p}_1 * F4 + fg];
  let gxo_${p}_2 = GXO[ia${p}_2 * F4 + fg]; let gxo_${p}_3 = GXO[ia${p}_3 * F4 + fg];
  let gb${p} = (aq * 2u + ${p}u) * FE;
  w_gu4[gb${p} + f0 + 0u] = pk4(gxo_${p}_0.x, gxo_${p}_1.x, gxo_${p}_2.x, gxo_${p}_3.x);
  w_gu4[gb${p} + f0 + 1u] = pk4(gxo_${p}_0.y, gxo_${p}_1.y, gxo_${p}_2.y, gxo_${p}_3.y);
  w_gu4[gb${p} + f0 + 2u] = pk4(gxo_${p}_0.z, gxo_${p}_1.z, gxo_${p}_2.z, gxo_${p}_3.z);
  w_gu4[gb${p} + f0 + 3u] = pk4(gxo_${p}_0.w, gxo_${p}_1.w, gxo_${p}_2.w, gxo_${p}_3.w);`).join('\n')}

  for (var idx = t; idx < T * M; idx += WG) {
    let a = idx / M; let m = idx % M; let ia = min(i0 + a, N - 1u);
    w_t[idx] = GEVO[ia * M + m] * SAVE[ia * SV + ${sv.ev1}u + m];
  }
  workgroupBarrier();
  if (t < 4u * NH) {
    let aql = t / NH; let e = t % NH; var sl = vec4f(0.0);
    for (var m = MOFF[e]; m < MOFF[e + 1u]; m++) {
      sl += vec4f(w_t[(aql * 4u) * M + m], w_t[(aql * 4u + 1u) * M + m], w_t[(aql * 4u + 2u) * M + m], w_t[(aql * 4u + 3u) * M + m]);
    }
    w_gu4[aql * FE + F + e] = ${useF16 ? 'vec4<f16>(sl)' : 'sl'};
  }
  workgroupBarrier();

  var gx2_0_0 = gxo_0_0; var gx2_0_1 = gxo_0_1; var gx2_0_2 = gxo_0_2; var gx2_0_3 = gxo_0_3;
  var gx2_1_0 = gxo_1_0; var gx2_1_1 = gxo_1_1; var gx2_1_2 = gxo_1_2; var gx2_1_3 = gxo_1_3;
  for (var c = 0u; c < FE; c++) {
    let w = vec4f(PT4[OWE_4 + c * FE4 + fg]);
    let a0 = vec4f(w_gu4[gb0 + c]); let a1 = vec4f(w_gu4[gb1 + c]);
    gx2_0_0 = fma(vec4f(a0.x), w, gx2_0_0); gx2_0_1 = fma(vec4f(a0.y), w, gx2_0_1);
    gx2_0_2 = fma(vec4f(a0.z), w, gx2_0_2); gx2_0_3 = fma(vec4f(a0.w), w, gx2_0_3);
    gx2_1_0 = fma(vec4f(a1.x), w, gx2_1_0); gx2_1_1 = fma(vec4f(a1.y), w, gx2_1_1);
    gx2_1_2 = fma(vec4f(a1.z), w, gx2_1_2); gx2_1_3 = fma(vec4f(a1.w), w, gx2_1_3);
  }
  {
    let nsg = WG / 32u; let sgi = t >> 5u; let lane = t & 31u;
    for (var step = 0u; step < (NH + nsg - 1u) / nsg; step++) {
      let eh = step * nsg + sgi; let ok = eh < NH; let ehc = min(eh, NH - 1u);
      var uq0 = vec4f(0.0); var uq1 = vec4f(0.0); var uq2 = vec4f(0.0); var uq3 = vec4f(0.0);
      if (ok) {
        for (var c = lane; c < FE; c += 32u) {
          let w = PTf(${o.wet}u + ehc * FE + c);
          uq0 = fma(vec4f(w_gu4[0u * FE + c]), vec4f(w), uq0); uq1 = fma(vec4f(w_gu4[1u * FE + c]), vec4f(w), uq1);
          uq2 = fma(vec4f(w_gu4[2u * FE + c]), vec4f(w), uq2); uq3 = fma(vec4f(w_gu4[3u * FE + c]), vec4f(w), uq3);
        }
      }
      let cd = PTf(OCDEG + ehc);
      uq0 = subgroupAdd(uq0) * cd; uq1 = subgroupAdd(uq1) * cd; uq2 = subgroupAdd(uq2) * cd; uq3 = subgroupAdd(uq3) * cd;
      if (ok && lane == 0u) { w_gl0[0u * NH + ehc] = uq0; w_gl0[1u * NH + ehc] = uq1; w_gl0[2u * NH + ehc] = uq2; w_gl0[3u * NH + ehc] = uq3; }
    }
  }
  workgroupBarrier();
  for (var idx = t; idx < T * M; idx += WG) {
    let a = idx / M; let m = idx % M; let gi = i0 + a;
    if (gi < N) {
      let e = MDA[m];
      G1[${useF16 ? '2u * N * F' : 'N * F'} + gi * M + m] = ${cvtG1(`GEVO[gi * M + m] * (1.0 + SAVE[gi * SV + ${sv.eu}u + e])
        + 2.0 * SAVE[gi * SV + ${sv.ev1}u + m] * w_gl0[(a >> 2u) * NH + e][a & 3u]`)};
    }
  }
  ${[0, 1].map((p) => `
  w_gu4[gb${p} + f0 + 0u] = pk4(gx2_${p}_0.x, gx2_${p}_1.x, gx2_${p}_2.x, gx2_${p}_3.x);
  w_gu4[gb${p} + f0 + 1u] = pk4(gx2_${p}_0.y, gx2_${p}_1.y, gx2_${p}_2.y, gx2_${p}_3.y);
  w_gu4[gb${p} + f0 + 2u] = pk4(gx2_${p}_0.z, gx2_${p}_1.z, gx2_${p}_2.z, gx2_${p}_3.z);
  w_gu4[gb${p} + f0 + 3u] = pk4(gx2_${p}_0.w, gx2_${p}_1.w, gx2_${p}_2.w, gx2_${p}_3.w);`).join('\n')}
  workgroupBarrier();

  var gh_0_0 = vec4f(0.0); var gh_0_1 = vec4f(0.0); var gh_0_2 = vec4f(0.0); var gh_0_3 = vec4f(0.0);
  var gh_1_0 = vec4f(0.0); var gh_1_1 = vec4f(0.0); var gh_1_2 = vec4f(0.0); var gh_1_3 = vec4f(0.0);
  for (var c = 0u; c < F; c++) {
    let w = vec4f(PT4[OW2_4 + c * F4 + fg]);
    let a0 = vec4f(w_gu4[gb0 + c]); let a1 = vec4f(w_gu4[gb1 + c]);
    gh_0_0 = fma(vec4f(a0.x), w, gh_0_0); gh_0_1 = fma(vec4f(a0.y), w, gh_0_1);
    gh_0_2 = fma(vec4f(a0.z), w, gh_0_2); gh_0_3 = fma(vec4f(a0.w), w, gh_0_3);
    gh_1_0 = fma(vec4f(a1.x), w, gh_1_0); gh_1_1 = fma(vec4f(a1.y), w, gh_1_1);
    gh_1_2 = fma(vec4f(a1.z), w, gh_1_2); gh_1_3 = fma(vec4f(a1.w), w, gh_1_3);
  }
  workgroupBarrier();
  ${[0, 1].map((p) => `{
    let z0 = ${rdSave4(`ia${p}_0`, sv.z1)}; let s0 = sig4(z0); let gz0 = gh_${p}_0 * s0 * (1.0 + z0 * (1.0 - s0));
    let z1 = ${rdSave4(`ia${p}_1`, sv.z1)}; let s1 = sig4(z1); let gz1 = gh_${p}_1 * s1 * (1.0 + z1 * (1.0 - s1));
    let z2 = ${rdSave4(`ia${p}_2`, sv.z1)}; let s2 = sig4(z2); let gz2 = gh_${p}_2 * s2 * (1.0 + z2 * (1.0 - s2));
    let z3 = ${rdSave4(`ia${p}_3`, sv.z1)}; let s3 = sig4(z3); let gz3 = gh_${p}_3 * s3 * (1.0 + z3 * (1.0 - s3));
    w_gu4[gb${p} + f0 + 0u] = pk4(gz0.x, gz1.x, gz2.x, gz3.x);
    w_gu4[gb${p} + f0 + 1u] = pk4(gz0.y, gz1.y, gz2.y, gz3.y);
    w_gu4[gb${p} + f0 + 2u] = pk4(gz0.z, gz1.z, gz2.z, gz3.z);
    w_gu4[gb${p} + f0 + 3u] = pk4(gz0.w, gz1.w, gz2.w, gz3.w);
  }`).join('\n  ')}
  workgroupBarrier();

  var gs_0_0 = vec4f(0.0); var gs_0_1 = vec4f(0.0); var gs_0_2 = vec4f(0.0); var gs_0_3 = vec4f(0.0);
  var gs_1_0 = vec4f(0.0); var gs_1_1 = vec4f(0.0); var gs_1_2 = vec4f(0.0); var gs_1_3 = vec4f(0.0);
  for (var c = 0u; c < F; c++) {
    let w = vec4f(PT4[OW1_4 + c * F4 + fg]);
    let a0 = vec4f(w_gu4[gb0 + c]); let a1 = vec4f(w_gu4[gb1 + c]);
    gs_0_0 = fma(vec4f(a0.x), w, gs_0_0); gs_0_1 = fma(vec4f(a0.y), w, gs_0_1);
    gs_0_2 = fma(vec4f(a0.z), w, gs_0_2); gs_0_3 = fma(vec4f(a0.w), w, gs_0_3);
    gs_1_0 = fma(vec4f(a1.x), w, gs_1_0); gs_1_1 = fma(vec4f(a1.y), w, gs_1_1);
    gs_1_2 = fma(vec4f(a1.z), w, gs_1_2); gs_1_3 = fma(vec4f(a1.w), w, gs_1_3);
  }
  ${[0, 1].map((p) => `{
    let xn0 = ${rdSave4(`ia${p}_0`, sv.xn)}; let sx0 = sig4(xn0); let gxn0 = gx2_${p}_0 + gs_${p}_0 * sx0 * (1.0 + xn0 * (1.0 - sx0));
    let xn1 = ${rdSave4(`ia${p}_1`, sv.xn)}; let sx1 = sig4(xn1); let gxn1 = gx2_${p}_1 + gs_${p}_1 * sx1 * (1.0 + xn1 * (1.0 - sx1));
    let xn2 = ${rdSave4(`ia${p}_2`, sv.xn)}; let sx2 = sig4(xn2); let gxn2 = gx2_${p}_2 + gs_${p}_2 * sx2 * (1.0 + xn2 * (1.0 - sx2));
    let xn3 = ${rdSave4(`ia${p}_3`, sv.xn)}; let sx3 = sig4(xn3); let gxn3 = gx2_${p}_3 + gs_${p}_3 * sx3 * (1.0 + xn3 * (1.0 - sx3));
    let msg = subgroupAdd(vec4f(dot(gxn0, xn0), dot(gxn1, xn1), dot(gxn2, xn2), dot(gxn3, xn3)));
    ${nsgPerAq === 1 ? 'let mg = msg / f32(F);' : `
    if ((t & 31u) == 0u) { w_rms[(aq * 2u + ${p}u) * 2u + (fg >> 5u)] = msg; }
    workgroupBarrier();
    let mg = (w_rms[(aq * 2u + ${p}u) * 2u] + w_rms[(aq * 2u + ${p}u) * 2u + 1u]) / f32(F);`}
    let r1 = vec4f(SAVE[ia${p}_0 * SV + ${sv.r1}u], SAVE[ia${p}_1 * SV + ${sv.r1}u], SAVE[ia${p}_2 * SV + ${sv.r1}u], SAVE[ia${p}_3 * SV + ${sv.r1}u]);
    let g1_0 = r1.x * (gxn0 - xn0 * mg.x);
    let g1_1 = r1.y * (gxn1 - xn1 * mg.y);
    let g1_2 = r1.z * (gxn2 - xn2 * mg.z);
    let g1_3 = r1.w * (gxn3 - xn3 * mg.w);
    for (var a = 0u; a < 4u; a++) {
      let gi = i0 + (aq * 2u + ${p}u) * 4u + a;
      if (gi < N) {
        var v = g1_0;
        if (a == 1u) { v = g1_1; } else if (a == 2u) { v = g1_2; } else if (a == 3u) { v = g1_3; }
        ${useF16 ? 'let g1b = 2u * (gi * F + f0); G1[g1b + 1u] = f16(v.x); G1[g1b + 3u] = f16(v.y); G1[g1b + 5u] = f16(v.z); G1[g1b + 7u] = f16(v.w);' :
        'G1[gi * F + f0] = v.x; G1[gi * F + f0 + 1u] = v.y; G1[gi * F + f0 + 2u] = v.z; G1[gi * F + f0 + 3u] = v.w;'}
      }
    }
  }`).join('\n  ')}
}
`;
}

// The heads' hidden layer and their final dense layers without bias: per atom the energy's,
// charge's, Hirshfeld ratio's and C6 ratio's sums (HO [N 4]); webgpu-force.mjs adds the biases
// and per-element terms in float64. HW: W1 [F][HP] | b1 [HP] | w2 [HP] (w2: the final kernels).
export function headsFwdWGSL(d) {
  const HP = d.HP;
  const wg = HP % 192 === 0 ? 192 : d.F;
  const nsg = wg / 32;
  return common(d) + /* wgsl */ `
const HP = ${HP}u; const H1 = ${d.HE}u; const H2 = ${d.HE + d.HQ}u; const H3 = ${d.HE + d.HQ + d.HA}u;
const NSG = ${nsg}u;
@group(0) @binding(1) var<storage, read> XT: array<f32>;
@group(0) @binding(2) var<storage, read> HW: array<f32>;
@group(0) @binding(3) var<storage, read_write> HO: array<f32>;
@group(0) @binding(4) var<storage, read_write> HZ: array<f32>;
var<workgroup> w_x: array<f32, F>;
var<workgroup> w_ho: array<vec4f, NSG>;
@compute @workgroup_size(${wg})
fn main(@builtin(workgroup_id) wg: vec3u, @builtin(local_invocation_index) t: u32) {
  let i = atom_id(wg);
  if (i >= UD.n) { return; }
  for (var k = t; k < F; k += ${wg}u) { w_x[k] = XT[i * F + k]; }
  workgroupBarrier();
  var part = vec4f(0.0);
  for (var c = t; c < HP; c += ${wg}u) {
    var z = HW[F * HP + c];
    for (var k = 0u; k < F; k++) { z += w_x[k] * HW[k * HP + c]; }
    HZ[i * HP + c] = z;
    let v = z * sigm(z) * HW[F * HP + HP + c];
    if (c < H1) { part.x += v; } else if (c < H2) { part.y += v; } else if (c < H3) { part.z += v; } else { part.w += v; }
  }
  let sp = subgroupAdd(part);
  if ((t & 31u) == 0u) { w_ho[t >> 5u] = sp; }
  workgroupBarrier();
  if (t == 0u) {
    var tot = vec4f(0.0);
    for (var k = 0u; k < NSG; k++) { tot += w_ho[k]; }
    HO[i * 4u] = tot.x; HO[i * 4u + 1u] = tot.y; HO[i * 4u + 2u] = tot.z; HO[i * 4u + 3u] = tot.w;
  }
}
`;
}

// 2D 4x4 register-tiled headsFwd (requires HP % 128 == 0 so each atom-quad spans exact subgroups).
export function headsFwd2DWGSL(d, NAQ = 2) {
  const HP = d.HP, HP4 = HP / 4, T = 4 * NAQ, WG = NAQ * HP4, nsgPerAq = HP4 / 32;
  const useF16 = Boolean(d.f16);
  return (useF16 ? 'enable f16;\n' : '') + common(d) + /* wgsl */ `
const HP = ${HP}u; const HP4 = ${HP4}u; const T = ${T}u; const WG = ${WG}u; const NSGA = ${nsgPerAq}u;
const H1_4 = ${d.HE / 4}u; const H2_4 = ${(d.HE + d.HQ) / 4}u; const H3_4 = ${(d.HE + d.HQ + d.HA) / 4}u;
@group(0) @binding(1) var<storage, read> XT: array<f32>;
@group(0) @binding(2) var<storage, read> HW4: array<${useF16 ? 'vec4<f16>' : 'vec4f'}>;
@group(0) @binding(3) var<storage, read_write> HO: array<f32>;
@group(0) @binding(4) var<storage, read_write> HZ: array<f32>;
fn sig4(z: vec4f) -> vec4f { return 1.0 / (1.0 + exp(-z)); }
var<workgroup> w_x4: array<vec4f, ${NAQ * d.F}>;
var<workgroup> w_ho: array<vec4f, ${T * nsgPerAq}>;
@compute @workgroup_size(${WG})
fn main(@builtin(workgroup_id) wg: vec3u, @builtin(local_invocation_index) t: u32) {
  let i0 = atom_id(wg) * T;
  let N = UD.n;
  if (i0 >= N) { return; }
  for (var idx = t; idx < ${NAQ}u * F; idx += WG) {
    let aq = idx / F; let k = idx % F;
    w_x4[idx] = vec4f(XT[min(i0 + aq * 4u, N - 1u) * F + k], XT[min(i0 + aq * 4u + 1u, N - 1u) * F + k],
                      XT[min(i0 + aq * 4u + 2u, N - 1u) * F + k], XT[min(i0 + aq * 4u + 3u, N - 1u) * F + k]);
  }
  workgroupBarrier();
  let aq = t / HP4;
  let cg = t % HP4;
  let c0 = cg * 4u;
  let b1 = vec4f(HW4[F * HP4 + cg]); let w2 = vec4f(HW4[(F + 1u) * HP4 + cg]);
  var z0 = b1; var z1 = b1; var z2 = b1; var z3 = b1;
  let xbase = aq * F;
  for (var k = 0u; k < F; k++) {
    let w = vec4f(HW4[k * HP4 + cg]);
    let a = w_x4[xbase + k];
    z0 = fma(vec4f(a.x), w, z0); z1 = fma(vec4f(a.y), w, z1);
    z2 = fma(vec4f(a.z), w, z2); z3 = fma(vec4f(a.w), w, z3);
  }
  for (var a = 0u; a < 4u; a++) {
    let gi = i0 + aq * 4u + a;
    if (gi < N) {
      var zv = z0;
      if (a == 1u) { zv = z1; } else if (a == 2u) { zv = z2; } else if (a == 3u) { zv = z3; }
      HZ[gi * HP + c0 + 0u] = zv.x; HZ[gi * HP + c0 + 1u] = zv.y; HZ[gi * HP + c0 + 2u] = zv.z; HZ[gi * HP + c0 + 3u] = zv.w;
    }
  }
  let v = vec4f(dot(z0 * sig4(z0), w2), dot(z1 * sig4(z1), w2), dot(z2 * sig4(z2), w2), dot(z3 * sig4(z3), w2));
  let pe = subgroupAdd(select(vec4f(0.0), v, cg < H1_4));
  let pq = subgroupAdd(select(vec4f(0.0), v, cg >= H1_4 && cg < H2_4));
  let pa = subgroupAdd(select(vec4f(0.0), v, cg >= H2_4 && cg < H3_4));
  let pc = subgroupAdd(select(vec4f(0.0), v, cg >= H3_4));
  let sgInAq = cg >> 5u;
  if ((t & 31u) == 0u) {
    for (var a = 0u; a < 4u; a++) {
      w_ho[(aq * 4u + a) * NSGA + sgInAq] = vec4f(pe[a], pq[a], pa[a], pc[a]);
    }
  }
  workgroupBarrier();
  if (t < T) {
    let gi = i0 + t;
    if (gi < N) {
      var tot = vec4f(0.0);
      for (var k = 0u; k < NSGA; k++) { tot += w_ho[t * NSGA + k]; }
      HO[gi * 4u] = tot.x; HO[gi * 4u + 1u] = tot.y; HO[gi * 4u + 2u] = tot.z; HO[gi * 4u + 3u] = tot.w;
    }
  }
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

export function headsBwd2DWGSL(d, NAQ = 4) {
  const HP = d.HP, F4 = d.F / 4, T = 4 * NAQ, WG = NAQ * F4;
  const useF16 = Boolean(d.f16);
  const V4 = useF16 ? 'vec4<f16>' : 'vec4f';
  return (useF16 ? 'enable f16;\n' : '') + common(d) + /* wgsl */ `
const HP = ${HP}u; const F4 = ${F4}u; const T = ${T}u; const WG = ${WG}u;
const H1 = ${d.HE}u; const H2 = ${d.HE + d.HQ}u; const H3 = ${d.HE + d.HQ + d.HA}u;
@group(0) @binding(1) var<storage, read> GH: array<f32>;
@group(0) @binding(2) var<storage, read> HZ: array<f32>;
@group(0) @binding(3) var<storage, read> HT4: array<${V4}>;
@group(0) @binding(4) var<storage, read_write> GXT: array<f32>;
fn sig4(z: vec4f) -> vec4f { return 1.0 / (1.0 + exp(-z)); }
fn HTf(idx: u32) -> f32 { return ${useF16 ? 'f32(HT4[idx >> 2u][idx & 3u])' : 'HT4[idx >> 2u][idx & 3u]'}; }
var<workgroup> w_gz4: array<${V4}, ${NAQ * HP}>;
@compute @workgroup_size(${WG})
fn main(@builtin(workgroup_id) wg: vec3u, @builtin(local_invocation_index) t: u32) {
  let i0 = atom_id(wg) * T;
  let N = UD.n;
  if (i0 >= N) { return; }
  for (var idx = t; idx < ${NAQ}u * HP; idx += WG) {
    let aq = idx / HP; let c = idx % HP;
    let ia0 = min(i0 + aq * 4u, N - 1u); let ia1 = min(i0 + aq * 4u + 1u, N - 1u);
    let ia2 = min(i0 + aq * 4u + 2u, N - 1u); let ia3 = min(i0 + aq * 4u + 3u, N - 1u);
    let ch = select(select(select(3u, 2u, c < H3), 1u, c < H2), 0u, c < H1);
    let gc = vec4f(GH[ia0 * 4u + ch], GH[ia1 * 4u + ch], GH[ia2 * 4u + ch], GH[ia3 * 4u + ch]);
    let z = vec4f(HZ[ia0 * HP + c], HZ[ia1 * HP + c], HZ[ia2 * HP + c], HZ[ia3 * HP + c]);
    let sg = sig4(z);
    w_gz4[idx] = ${useF16 ? 'vec4<f16>' : 'vec4f'}(gc * HTf(HP * F + c) * sg * (1.0 + z * (1.0 - sg)));
  }
  workgroupBarrier();
  let fg = t % F4; let aq = t / F4; let f0 = fg * 4u;
  var gx0 = vec4f(0.0); var gx1 = vec4f(0.0); var gx2 = vec4f(0.0); var gx3 = vec4f(0.0);
  let gbase = aq * HP;
  for (var c = 0u; c < HP; c++) {
    let w = vec4f(HT4[c * F4 + fg]);
    let a = vec4f(w_gz4[gbase + c]);
    gx0 = fma(vec4f(a.x), w, gx0); gx1 = fma(vec4f(a.y), w, gx1);
    gx2 = fma(vec4f(a.z), w, gx2); gx3 = fma(vec4f(a.w), w, gx3);
  }
  for (var a = 0u; a < 4u; a++) {
    let gi = i0 + aq * 4u + a;
    if (gi < N) {
      var v = gx0;
      if (a == 1u) { v = gx1; } else if (a == 2u) { v = gx2; } else if (a == 3u) { v = gx3; }
      GXT[gi * F + f0 + 0u] = v.x; GXT[gi * F + f0 + 1u] = v.y; GXT[gi * F + f0 + 2u] = v.z; GXT[gi * F + f0 + 3u] = v.w;
    }
  }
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
@group(0) @binding(4) var<storage, read_write> DDT: array<vec2f>;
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
  let o = (s * 4u + 2u * TU.col) * F + t;
  TAB[o] = v.x + v.y; TAB[o + F] = dv.x + dv.y;
  DDT[o] = v; DDT[o + F] = dv;
}
`;
}

// Convert double-float Hermite nodes [NODES, 4, F] into per-interval cubic polynomial coefficients
// [NODES - 1, F, 2] vec4f: (c10..c13), (c20..c23) so attention loads each filter in one vec4f read.
export function packPolyWGSL(d) {
  const hHi = Math.fround(d.spacing64);
  const hLo = d.spacing64 - hHi;
  return /* wgsl */ `
const F = ${d.F}u; const NODES = ${d.nodes}u;
const H_HI: f32 = ${fl(hHi)};
const H_LO: f32 = ${fl(hLo)};
struct TD { col: u32, zero: u32, pad1: u32, pad2: u32 }
@group(0) @binding(0) var<uniform> TU: TD;
@group(0) @binding(1) var<storage, read> DD_TAB: array<vec2f>;
@group(0) @binding(2) var<storage, read_write> POLY: array<vec4f>;
${DD('TU.zero')}
@compute @workgroup_size(${d.F})
fn main(@builtin(workgroup_id) wg: vec3u, @builtin(local_invocation_index) t: u32) {
  let s = wg.x;
  let h = vec2f(H_HI, H_LO);
  for (var c = 0u; c < 2u; c++) {
    let f0 = DD_TAB[(s * 4u + 2u * c) * F + t];
    let d0 = DD_TAB[(s * 4u + 2u * c + 1u) * F + t];
    let f1 = DD_TAB[((s + 1u) * 4u + 2u * c) * F + t];
    let d1 = DD_TAB[((s + 1u) * 4u + 2u * c + 1u) * F + t];
    let df = dd_add(f1, -f0);
    let hd0 = dd_mul(h, d0);
    let hd1 = dd_mul(h, d1);
    let c2 = dd_add(dd_mulf(df, 3.0), -dd_add(dd_mulf(hd0, 2.0), hd1));
    let c3 = dd_add(dd_mulf(df, -2.0), dd_add(hd0, hd1));
    ${d.f16 ? `let p0 = bitcast<f32>(pack2x16float(vec2f(f0.x + f0.y, hd0.x + hd0.y)));
    let p1 = bitcast<f32>(pack2x16float(vec2f((c2.x + c2.y) * 256.0, (c3.x + c3.y) * 4096.0)));
    if (c == 0u) { POLY[s * F + t].x = p0; POLY[s * F + t].y = p1; } else { POLY[s * F + t].z = p0; POLY[s * F + t].w = p1; }`
    : 'POLY[(s * F + t) * 2u + c] = vec4f(f0.x + f0.y, hd0.x + hd0.y, c2.x + c2.y, c3.x + c3.y);'}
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

// Long-range pair body shared between 1-atom/WG (lrWGSL) and 4-atoms/WG tiled (lrSg4WGSL):
// PHI holds 1-row vec4f cubic polynomial coefficients (c0, c1, c2, c3) per interval.
const makeLrPair = (fullTab, withVir = false) => /* wgsl */ `
    let invR = inverseSqrt(r2); let r = r2 * invR;
    var epair = 0.0; var dEdr = 0.0;
    if (ELEC) {
      ${fullTab ? `let tt = r * INV_PHS;
      let i0 = min(u32(tt), NI - 1u);
      let u = tt - f32(i0);
      let c = PHI[i0];
      let ph = fma(u, fma(u, fma(u, c.w, c.z), c.y), c.x);
      let dph = fma(u, fma(3.0 * u, c.w, 2.0 * c.z), c.y) * INV_PHS;` : `var ph = 0.0; var dph = 0.0;
      if (r > RTAB) {
        let f = sw(r, 0.45 * RCL, RCL);
        ph = invR - INV_RCL - (1.0 - f.x) * FC * (r - RCL);
        dph = -invR * invR - (1.0 - f.x) * FC + f.y * FC * (r - RCL);
      } else {
        let tt = r * INV_PHS;
        let i0 = u32(clamp(floor(tt), 0.0, f32(NI - 1u)));
        let u = tt - f32(i0);
        let c = PHI[i0];
        ph = fma(u, fma(u, fma(u, c.w, c.z), c.y), c.x);
        dph = fma(u, fma(3.0 * u, c.w, 2.0 * c.z), c.y) * INV_PHS;
      }`}
      let qph = KE * qj.x * ph;
      epair += qi.x * qph;
      g.x += qph;
      dEdr += KE * qi.x * qj.x * dph;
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
      let dvda17 = -c6p * (dTdig * 4.0 * sgv * dsg * FS + dTdp * (GSC * 5.08));
      let k = HARTREE * w.x;
      g.y += k * (-T * c6p * (invA - 2.0 * A * Cb * invD) + dvda17 * (a17 / (14.0 * s)));
      g.z += k * (-T * c6p * (invCa - Bb2 * invD));
    }
    ec += 0.5 * epair;
    cnt += 1u;
    if (cnt == 8u) { e = dd_add(e, vec2f(ec, 0.0)); ec = 0.0; cnt = 0u; }
    gr -= (dEdr * invR) * d;${withVir ? '\n    vr += 0.5 * r * dEdr;' : ''}`;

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
const RTAB: f32 = ${fl(c.rTab)}; const PHS: f32 = ${fl(c.phs)};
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

// Per atom i (a workgroup), over every partner j: electrostatics and dispersion.
export function lrWGSL(c) {
  const LR_PAIR = makeLrPair(c.rTab >= c.rcLr, Boolean(c.pbc));
  return LR_COMMON(c) + /* wgsl */ `
var<workgroup> w_e: array<vec2f, 4>;
var<workgroup> w_g: array<vec4f, 4>;
var<workgroup> w_r: array<vec4f, 4>;
@compute @workgroup_size(128)
fn main(@builtin(workgroup_id) wg: vec3u, @builtin(local_invocation_index) t: u32) {
  let i = wg.x + wg.y * 65535u;
  let n = LU.n;
  if (i >= n) { return; }
  let pi = POS[i].xyz; let qi = QA[i];
  let invA = select(0.0, 1.0 / qi.y, qi.y != 0.0);
  let invCa = select(0.0, 1.0 / qi.z, qi.z != 0.0);
  let A2 = qi.y * qi.y;
  var e = vec2f(0.0); var g = vec4f(0.0); var gr = vec3f(0.0);
  var ec = 0.0; var cnt = 0u;${c.pbc ? ' var vr = 0.0;' : ''}
  for (var j = t; j < n; j += 128u) {
    if (j == i) { continue; }
    let d = ${c.pbc ? 'mic(POS[j].xyz - pi)' : 'POS[j].xyz - pi'};
    let r2 = dot(d, d);
    if (!(r2 < RCL2)) { continue; }
    let qj = QA[j];
${LR_PAIR}
  }
  if (cnt > 0u) { e = dd_add(e, vec2f(ec, 0.0)); }
  for (var o = 1u; o < 32u; o = o << 1u) { e = dd_add(e, subgroupShuffleXor(e, o)); }
  let gs = subgroupAdd(g); let grs = subgroupAdd(gr);${c.pbc ? ' let vrs = subgroupAdd(vr);' : ''}
  if ((t & 31u) == 0u) { let s = t >> 5u; w_e[s] = e; w_g[s] = gs; w_r[s] = vec4f(grs, ${c.pbc ? 'vrs' : '0.0'}); }
  workgroupBarrier();
  if (t == 0u) {
    let et = dd_add(dd_add(w_e[0], w_e[1]), dd_add(w_e[2], w_e[3]));
    let gt = w_g[0] + w_g[1] + w_g[2] + w_g[3];
    let rt = w_r[0] + w_r[1] + w_r[2] + w_r[3];
    let o = i * 8u;
    LRO[o] = et.x; LRO[o + 1u] = et.y; LRO[o + 2u] = gt.x; LRO[o + 3u] = gt.y; LRO[o + 4u] = gt.z;
    LRO[o + 5u] = rt.x; LRO[o + 6u] = rt.y; LRO[o + 7u] = rt.z;
    ${c.pbc ? 'VIR[i] = rt.w;' : ''}
  }
}
`;
}

// 4 atoms per workgroup (one subgroup per atom) sharing 64-atom POS/QA tiles in workgroup memory:
// cuts POS/QA global reads 4x and needs zero workgroup barriers for final reduction at medium N.
export function lrSg4WGSL(c) {
  const LR_PAIR = makeLrPair(c.rTab >= c.rcLr, Boolean(c.pbc));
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
${LR_PAIR}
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

// Zero-barrier 16-atoms-per-workgroup (128 threads = 4 subgroups x 4 atoms/subgroup in registers):
// loads POS[j] and QA[j] once for 4 spatially-adjacent Morton atoms, issuing 4-way pipelined Horner
// lookups into the 16 KB L1-resident PHI table on pairs beyond DCUT.
export function lrTile8WGSL(c) {
  const fullTab = c.rTab >= c.rcLr;
  const LR_PAIR = makeLrPair(fullTab);
  const A = [0, 1, 2, 3];
  const pairOne = (a) => `if (live${a} && j != i${a}) {
      let d = pj - pi${a};
      let r2 = dot(d, d);
      if (r2 < RCL2) {
        ${fullTab ? `if (r2 >= DCUT2) {
          let invR = inverseSqrt(r2);
          let tt = (r2 * invR) * INV_PHS;
          let i0 = min(u32(tt), NI - 1u);
          let u = tt - f32(i0);
          let cf = PHI[i0];
          let ph = fma(u, fma(u, fma(u, cf.w, cf.z), cf.y), cf.x);
          let dph = fma(u, fma(3.0 * u, cf.w, 2.0 * cf.z), cf.y) * INV_PHS;
          g${a}.x += KE * qj.x * ph;
          ec${a} += 0.5 * qix${a} * qj.x * ph;
          gr${a} -= ((qix${a} * qj.x * dph) * invR) * d;
        } else` : ''} {
          let qi = qi${a}; let invA = invA${a}; let invCa = invCa${a}; let A2 = A2${a};
          var g = g${a}; var gr = gr${a}; var e = e${a}; var ec = ec${a}; var cnt = 0u;
${LR_PAIR}
          g${a} = g; gr${a} = gr; e${a} = e; ec${a} = ec;
        }
      }
    }`;
  return LR_COMMON(c) + /* wgsl */ `
@compute @workgroup_size(128)
fn main(@builtin(workgroup_id) wg: vec3u, @builtin(local_invocation_index) t: u32) {
  let n = LU.n;
  let sg = t >> 5u; let lane = t & 31u;
  let ibase = ((wg.x + wg.y * 65535u) * 4u + sg) * 4u;
  ${A.map((a) => `let i${a} = ibase + ${a}u; let live${a} = i${a} < n; let ic${a} = min(i${a}, n - 1u);
  let pi${a} = POS[ic${a}].xyz; let qi${a} = QA[ic${a}];
  let invA${a} = select(0.0, 1.0 / qi${a}.y, qi${a}.y != 0.0);
  let invCa${a} = select(0.0, 1.0 / qi${a}.z, qi${a}.z != 0.0);
  let A2${a} = qi${a}.y * qi${a}.y; let qix${a} = KE * qi${a}.x;
  var e${a} = vec2f(0.0); var g${a} = vec4f(0.0); var gr${a} = vec3f(0.0); var ec${a} = 0.0;`).join('\n  ')}
  var step = 0u;
  if (live0) {
    for (var j = lane; j < n; j += 32u) {
      let pj = POS[j].xyz;
      ${fullTab ? `let d0 = pj - pi0; let d1 = pj - pi1; let d2 = pj - pi2; let d3 = pj - pi3;
      let r2_0 = dot(d0, d0); let r2_1 = dot(d1, d1); let r2_2 = dot(d2, d2); let r2_3 = dot(d3, d3);
      let rmin2 = min(min(r2_0, r2_1), min(r2_2, r2_3));
      let rmax2 = max(max(r2_0, r2_1), max(r2_2, r2_3));
      if (rmin2 < RCL2) {
        if (PURE_COUL && live3 && rmin2 >= DCUT2 && rmin2 >= R_PURE_MIN2 && rmax2 <= R_PURE_MAX2) {
          let qjx = QA[j].x; let kqj = KE * qjx;
          let ir0 = inverseSqrt(r2_0); let ir1 = inverseSqrt(r2_1); let ir2 = inverseSqrt(r2_2); let ir3 = inverseSqrt(r2_3);
          let p0 = ir0 - INV_RCL; let p1 = ir1 - INV_RCL; let p2 = ir2 - INV_RCL; let p3 = ir3 - INV_RCL;
          g0.x += kqj * p0; ec0 += 0.5 * qix0 * qjx * p0; gr0 += (qix0 * qjx * (ir0 * ir0 * ir0)) * d0;
          g1.x += kqj * p1; ec1 += 0.5 * qix1 * qjx * p1; gr1 += (qix1 * qjx * (ir1 * ir1 * ir1)) * d1;
          g2.x += kqj * p2; ec2 += 0.5 * qix2 * qjx * p2; gr2 += (qix2 * qjx * (ir2 * ir2 * ir2)) * d2;
          g3.x += kqj * p3; ec3 += 0.5 * qix3 * qjx * p3; gr3 += (qix3 * qjx * (ir3 * ir3 * ir3)) * d3;
        } else if (live3 && rmin2 >= DCUT2 && rmax2 < RCL2) {
          let qjx = QA[j].x; let kqj = KE * qjx;
          let ir0 = inverseSqrt(r2_0); let ir1 = inverseSqrt(r2_1); let ir2 = inverseSqrt(r2_2); let ir3 = inverseSqrt(r2_3);
          let t0 = (r2_0 * ir0) * INV_PHS; let t1 = (r2_1 * ir1) * INV_PHS; let t2 = (r2_2 * ir2) * INV_PHS; let t3 = (r2_3 * ir3) * INV_PHS;
          let k0 = min(u32(t0), NI - 1u); let k1 = min(u32(t1), NI - 1u); let k2 = min(u32(t2), NI - 1u); let k3 = min(u32(t3), NI - 1u);
          let u0 = t0 - f32(k0); let u1 = t1 - f32(k1); let u2 = t2 - f32(k2); let u3 = t3 - f32(k3);
          let c0 = PHI[k0]; let c1 = PHI[k1]; let c2 = PHI[k2]; let c3 = PHI[k3];
          let p0 = fma(u0, fma(u0, fma(u0, c0.w, c0.z), c0.y), c0.x);
          let p1 = fma(u1, fma(u1, fma(u1, c1.w, c1.z), c1.y), c1.x);
          let p2 = fma(u2, fma(u2, fma(u2, c2.w, c2.z), c2.y), c2.x);
          let p3 = fma(u3, fma(u3, fma(u3, c3.w, c3.z), c3.y), c3.x);
          let dp0 = fma(u0, fma(3.0 * u0, c0.w, 2.0 * c0.z), c0.y) * INV_PHS;
          let dp1 = fma(u1, fma(3.0 * u1, c1.w, 2.0 * c1.z), c1.y) * INV_PHS;
          let dp2 = fma(u2, fma(3.0 * u2, c2.w, 2.0 * c2.z), c2.y) * INV_PHS;
          let dp3 = fma(u3, fma(3.0 * u3, c3.w, 2.0 * c3.z), c3.y) * INV_PHS;
          g0.x += kqj * p0; ec0 += 0.5 * qix0 * qjx * p0; gr0 -= ((qix0 * qjx * dp0) * ir0) * d0;
          g1.x += kqj * p1; ec1 += 0.5 * qix1 * qjx * p1; gr1 -= ((qix1 * qjx * dp1) * ir1) * d1;
          g2.x += kqj * p2; ec2 += 0.5 * qix2 * qjx * p2; gr2 -= ((qix2 * qjx * dp2) * ir2) * d2;
          g3.x += kqj * p3; ec3 += 0.5 * qix3 * qjx * p3; gr3 -= ((qix3 * qjx * dp3) * ir3) * d3;
        } else {
          let qj = QA[j];
          ${A.map(pairOne).join('\n        ')}
        }
      }` : `{
        let qj = QA[j];
        ${A.map(pairOne).join('\n        ')}
      }`}
      step += 1u;
      if ((step & 15u) == 0u) {
        ${A.map((a) => `e${a} = dd_add(e${a}, vec2f(ec${a}, 0.0)); ec${a} = 0.0;`).join(' ')}
      }
    }
  }
  ${A.map((a) => `if (ec${a} != 0.0) { e${a} = dd_add(e${a}, vec2f(ec${a}, 0.0)); }
  for (var o = 1u; o < 32u; o = o << 1u) { e${a} = dd_add(e${a}, subgroupShuffleXor(e${a}, o)); }
  let gs${a} = subgroupAdd(g${a}); let grs${a} = subgroupAdd(gr${a});
  if (live${a} && lane == 0u) {
    let o = i${a} * 8u;
    LRO[o] = e${a}.x; LRO[o + 1u] = e${a}.y; LRO[o + 2u] = gs${a}.x; LRO[o + 3u] = gs${a}.y; LRO[o + 4u] = gs${a}.z;
    LRO[o + 5u] = grs${a}.x; LRO[o + 6u] = grs${a}.y; LRO[o + 7u] = grs${a}.z;
  }`).join('\n  ')}
}
`;
}

// Symmetric 64x64 upper-triangular block-pair long-range kernel (bi <= bj): evaluates every pair
// {i, j} ONCE instead of twice (Newton's 3rd law) with zero atomics. Uses vectorized shared tiles
// and a workgroup-uniform analytic 1/r fast path for 16.8 <= r <= 45 Å (zero PHI reads).
export function lrSymWGSL(c) {
  const fullTab = c.rTab >= c.rcLr;
  const LR_PAIR = makeLrPair(fullTab);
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
${LR_PAIR}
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
  let fastElec = ${fullTab ? 'true' : 'false'} && full64 && noDisp && (br2max < RCL2);
  let pureCoul = PURE_COUL && fastElec && (br2min >= R_PURE_MIN2) && (br2max <= R_PURE_MAX2);
  let qix = KE * qi.x;

  for (var half = 0u; half < 2u; half++) {
    let qoff = ((sg ^ half) * 32u);
    if (br2min < RCL2) {
      if (pureCoul) {
        var ef = 0.0;
        for (var s = 0u; s < 32u; s++) {
          let q = qoff + ((lane + s) & 31u);
          let d = w_pj[q].xyz - pi;
          let r2 = dot(d, d);
          let invR = inverseSqrt(r2);
          let ph = invR - INV_RCL;
          let qjx = w_qj[q].x;
          let qph = qjx * ph;
          g.x += KE * qph;
          w_gj[q].x += qix * ph;
          ef += qix * qph;
          let fv = (-qix * qjx * (invR * invR * invR)) * d;
          gr -= fv;
          w_grj[q] += fv;
        }
        e = dd_add(e, vec2f(ef, 0.0));
      } else if (fastElec) {
        var ef = 0.0;
        for (var s = 0u; s < 32u; s++) {
          let q = qoff + ((lane + s) & 31u);
          let d = w_pj[q].xyz - pi;
          let r2 = dot(d, d);
          let invR = inverseSqrt(r2);
          let tt = (r2 * invR) * INV_PHS;
          let i0 = min(u32(tt), NI - 1u);
          let u = tt - f32(i0);
          let cf = PHI[i0];
          let ph = fma(u, fma(u, fma(u, cf.w, cf.z), cf.y), cf.x);
          let dph = fma(u, fma(3.0 * u, cf.w, 2.0 * cf.z), cf.y) * INV_PHS;
          let qjx = w_qj[q].x;
          g.x += KE * qjx * ph;
          w_gj[q].x += qix * ph;
          ef += qix * qjx * ph;
          let fv = ((qix * qjx * dph) * invR) * d;
          gr -= fv;
          w_grj[q] += fv;
        }
        e = dd_add(e, vec2f(ef, 0.0));
      }${fullTab ? ` else if (noDisp) {
        var ef = 0.0;
        for (var s = 0u; s < 32u; s++) {
          let q = qoff + ((lane + s) & 31u);
          if (liveI && (bj * 64u + q) < n) {
            let d = w_pj[q].xyz - pi;
            let r2 = dot(d, d);
            if (r2 < RCL2) {
              let invR = inverseSqrt(r2);
              let tt = (r2 * invR) * INV_PHS;
              let i0 = min(u32(tt), NI - 1u);
              let u = tt - f32(i0);
              let cf = PHI[i0];
              let ph = fma(u, fma(u, fma(u, cf.w, cf.z), cf.y), cf.x);
              let dph = fma(u, fma(3.0 * u, cf.w, 2.0 * cf.z), cf.y) * INV_PHS;
              let qjx = w_qj[q].x;
              g.x += KE * qjx * ph;
              w_gj[q].x += qix * ph;
              ef += qix * qjx * ph;
              let fv = ((qix * qjx * dph) * invR) * d;
              gr -= fv;
              w_grj[q] += fv;
            }
          }
        }
        e = dd_add(e, vec2f(ef, 0.0));
      }` : ''} else {
        for (var s = 0u; s < 32u; s++) {
          let q = qoff + ((lane + s) & 31u);
          let liveJ = (bj * 64u + q) < n;
          if (liveI && liveJ) {
            let d = w_pj[q].xyz - pi;
            let r2 = dot(d, d);
            if (r2 < RCL2) {
              let invR = inverseSqrt(r2); let r = r2 * invR;
              let qj = w_qj[q];
              var epair = 0.0; var dEdr = 0.0;
              if (ELEC) {
                ${fullTab ? `let tt = r * INV_PHS;
                let i0 = min(u32(tt), NI - 1u);
                let u = tt - f32(i0);
                let cf = PHI[i0];
                let ph = fma(u, fma(u, fma(u, cf.w, cf.z), cf.y), cf.x);
                let dph = fma(u, fma(3.0 * u, cf.w, 2.0 * cf.z), cf.y) * INV_PHS;` : `var ph = 0.0; var dph = 0.0;
                if (r > RTAB) {
                  let f = sw(r, 0.45 * RCL, RCL);
                  ph = invR - INV_RCL - (1.0 - f.x) * FC * (r - RCL);
                  dph = -invR * invR - (1.0 - f.x) * FC + f.y * FC * (r - RCL);
                } else {
                  let tt = r * INV_PHS;
                  let i0 = u32(clamp(floor(tt), 0.0, f32(NI - 1u)));
                  let u = tt - f32(i0);
                  let cf = PHI[i0];
                  ph = fma(u, fma(u, fma(u, cf.w, cf.z), cf.y), cf.x);
                  dph = fma(u, fma(3.0 * u, cf.w, 2.0 * cf.z), cf.y) * INV_PHS;
                }`}
                epair += qix * qj.x * ph;
                g.x += KE * qj.x * ph;
                w_gj[q].x += qix * ph;
                dEdr += qix * qj.x * dph;
              }
              if (DISP && r2 < DCUT2) {
                let A = qi.y; let Bb = qj.y; let Ca = qi.z; let Cb = qj.z;
                let Bb2 = Bb * Bb;
                let D = A2 * Cb + Bb2 * Ca;
                let invD = 1.0 / D;
                let c6p = 2.0 * Ca * Cb * A * Bb * invD;
                let sm = 0.5 * (A + Bb);
                let a17 = exp2(log2(sm) * (1.0 / 7.0));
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
                let R5 = R2 * R2 * R; let p5 = p2 * p2 * p;
                let dTdR = -6.0 * (R5 * T6) * T6 - 40.0 * ig * (R5 * R2 * T8) * T8 - 306.25 * ig * ig * (R5 * R2 * R2 * T10) * T10;
                let dTdp = -6.0 * (p5 * T6) * T6 - 40.0 * ig * (p5 * p2 * T8) * T8 - 306.25 * ig * ig * (p5 * p2 * p2 * T10) * T10;
                let dTdig = 5.0 * T8 + (245.0 / 4.0) * ig * T10;
                dEdr += HARTREE * (w.y * v - w.x * c6p * dTdR * INV_BOHR);
                let dv_term = -c6p * (dTdig * 4.0 * sgv * dsg * FS + dTdp * (GSC * 5.08)) * (a17 / (14.0 * sm));
                let tc = -T * c6p;
                let kw = HARTREE * w.x;
                let invJ = w_invj[q];
                g.y += kw * (tc * (invA - 2.0 * A * Cb * invD) + dv_term);
                g.z += kw * (tc * (invCa - Bb2 * invD));
                w_gj[q].y += kw * (tc * (invJ.x - 2.0 * Bb * Ca * invD) + dv_term);
                w_gj[q].z += kw * (tc * (invJ.y - A2 * invD));
              }
              ec += epair;
              cnt += 1u;
              if (cnt == 8u) { e = dd_add(e, vec2f(ec, 0.0)); ec = 0.0; cnt = 0u; }
              let fv = (dEdr * invR) * d;
              gr -= fv;
              w_grj[q] += fv;
            }
          }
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

// the rows (IDX nbr | rev | cnt, as the attention kernels read them): every atom within the cutoff,
// ascending, one thread per atom over all atoms in tiles of 64
export function rowsWGSL(c) {
  return GEOM_HEAD + PBC_MIC(c.pbc, 5) + /* wgsl */ `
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
        let d = ${c.pbc ? 'mic_hl(w_hi[q].xyz - hi, w_lo[q].xyz - lo)' : '(w_hi[q].xyz - hi) + (w_lo[q].xyz - lo)'};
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

// GPU 3D spatial cell list for large N (eliminates O(N^2) neighbour search in rows while falling
// back seamlessly to an exact O(N^2) scan if atoms span more than maxCells grid cells).
const CELL_HEAD = /* wgsl */ `
struct CellU { n: u32, maxCells: u32, invCell: f32, pad: f32 }
struct CellMeta { lo: vec3f, ok: u32, dims: vec3u, nCells: u32 }
fn item(wg: vec3u, t: u32) -> u32 { return (wg.x + wg.y * 65535u) * 64u + t; }
`;

export function cellBoundWGSL() {
  return 'enable subgroups;\n' + CELL_HEAD + /* wgsl */ `
@group(0) @binding(0) var<uniform> CU: CellU;
@group(0) @binding(1) var<storage, read> POS: array<vec4f>;
@group(0) @binding(2) var<storage, read_write> META: CellMeta;
@group(0) @binding(3) var<storage, read_write> CNT: array<u32>;
var<workgroup> w_lo: array<vec3f, 8>;
var<workgroup> w_hi: array<vec3f, 8>;
var<workgroup> w_nc: u32;
@compute @workgroup_size(256)
fn main(@builtin(local_invocation_index) t: u32) {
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

export function cellBoundVerletWGSL() {
  return 'enable subgroups;\n' + CELL_HEAD + /* wgsl */ `
@group(0) @binding(0) var<uniform> CU: CellU;
@group(0) @binding(1) var<storage, read> POS: array<vec4f>;
@group(0) @binding(2) var<storage, read_write> META: CellMeta;
@group(0) @binding(3) var<storage, read_write> CNT: array<u32>;
@group(0) @binding(4) var<storage, read> ST: array<u32, 8>;
var<workgroup> w_lo: array<vec3f, 8>;
var<workgroup> w_hi: array<vec3f, 8>;
var<workgroup> w_nc: u32;
@compute @workgroup_size(256)
fn main(@builtin(local_invocation_index) t: u32) {
  if (t == 0u) { w_nc = ST[4]; }
  if (workgroupUniformLoad(&w_nc) == 0u) {
    if (t == 0u) { META.ok = 2u; }
    return;
  }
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

export function rowsCellWGSL(c) {
  return 'enable subgroups;\n' + GEOM_HEAD + /* wgsl */ `
const RC2: f32 = ${fl(c.rc * c.rc)};
struct CellMeta { lo: vec3f, ok: u32, dims: vec3u, nCells: u32 }
@group(0) @binding(1) var<storage, read> META: CellMeta;
@group(0) @binding(2) var<storage, read> OFF: array<u32>;
@group(0) @binding(3) var<storage, read> CID: array<u32>;
@group(0) @binding(4) var<storage, read> ORD: array<u32>;
@group(0) @binding(5) var<storage, read> POS_S: array<vec4f>;
@group(0) @binding(6) var<storage, read> XL_S: array<vec4f>;
@group(0) @binding(7) var<storage, read_write> IDX: array<i32>;
@group(0) @binding(8) var<storage, read_write> ST: array<atomic<u32>, 8>;
@compute @workgroup_size(64)
fn main(@builtin(workgroup_id) wg: vec3u, @builtin(local_invocation_index) t: u32) {
  let s = item(wg, t);
  let n = UD.n; let K = UD.k;
  let live = s < n;
  var cnt = 0u; var close = false; var i = 0u;
  if (live) {
    i = ORD[s];
    let xhi = POS_S[s].xyz; let xli = XL_S[s].xyz;
    if (META.ok == 1u) {
      let cid = CID[i];
      let dy = META.dims.y; let dz = META.dims.z;
      let cz = i32(cid % dz); let cy = i32((cid / dz) % dy); let cx = i32(cid / (dy * dz));
      let x0 = max(0, cx - 1); let x1 = min(i32(META.dims.x) - 1, cx + 1);
      let y0 = max(0, cy - 1); let y1 = min(i32(dy) - 1, cy + 1);
      let z0 = max(0, cz - 1); let z1 = min(i32(dz) - 1, cz + 1);
      for (var ax = x0; ax <= x1; ax++) {
        for (var ay = y0; ay <= y1; ay++) {
          let cStart = (u32(ax) * dy + u32(ay)) * dz + u32(z0);
          let cEnd = (u32(ax) * dy + u32(ay)) * dz + u32(z1);
          let p0 = OFF[cStart]; let p1 = OFF[cEnd + 1u];
          for (var q = p0; q < p1; q++) {
            if (q == s) { continue; }
            let d = (POS_S[q].xyz - xhi) + (XL_S[q].xyz - xli);
            let r2 = dot(d, d);
            if (r2 < RC2) {
              if (r2 < 1e-8) { close = true; }
              if (cnt < K) { IDX[i * K + cnt] = i32(ORD[q]); }
              cnt += 1u;
            }
          }
        }
      }
      // Keep row sorted in ascending atom index for slotsWGSL's binary search (shell sort)
      if (cnt <= K && cnt > 1u) {
        let base = i * K;
        var gap = 16u;
        while (gap > 0u) {
          for (var k = gap; k < cnt; k++) {
            let v = IDX[base + k];
            var p = k;
            while (p >= gap && IDX[base + p - gap] > v) {
              IDX[base + p] = IDX[base + p - gap];
              p -= gap;
            }
            IDX[base + p] = v;
          }
          gap = gap >> 2u;
        }
      }
    } else {
      for (var q = 0u; q < n; q++) {
        if (q == s) { continue; }
        let d = (POS_S[q].xyz - xhi) + (XL_S[q].xyz - xli);
        let r2 = dot(d, d);
        if (r2 < RC2) {
          if (r2 < 1e-8) { close = true; }
          if (cnt < K) { IDX[i * K + cnt] = i32(q); }
          cnt += 1u;
        }
      }
    }
  }
  let mc = subgroupMax(select(0u, cnt, live));
  if (subgroupElect()) { atomicMax(&ST[0], mc); }
  if (!live) { return; }
  IDX[2u * n * K + i] = i32(min(cnt, K));
  if (cnt > K) { atomicOr(&ST[1], 2u); }
  if (close) { atomicOr(&ST[1], 1u); }
}
`;
}

// Exact Verlet neighbor-list candidate builders (rc + skin) and per-step pruner (rc) for MD:
// rebuilds IDX_V only when ST[4] != 0 (an atom moved > 0.48 * skin since the last rebuild),
// while pruneVerlet produces the exact ascending r < rc neighbor list IDX every step.
const VERLET_HEAD = /* wgsl */ `
struct VerletU { n: u32, k: u32, kv: u32, pad: u32 }
@group(0) @binding(0) var<uniform> VU: VerletU;
fn item(wg: vec3u, t: u32) -> u32 { return (wg.x + wg.y * 65535u) * 64u + t; }
`;

export function rowsVerletWGSL(c) {
  const rcV = c.rc + c.skin;
  return VERLET_HEAD + PBC_MIC(c.pbc, 7) + /* wgsl */ `
const RCV2: f32 = ${fl(rcV * rcV)};
@group(0) @binding(1) var<storage, read> POS: array<vec4f>;
@group(0) @binding(2) var<storage, read> XL: array<vec4f>;
@group(0) @binding(3) var<storage, read_write> POS_REF: array<vec4f>;
@group(0) @binding(4) var<storage, read_write> XL_REF: array<vec4f>;
@group(0) @binding(5) var<storage, read_write> IDX_V: array<i32>;
@group(0) @binding(6) var<storage, read> ST: array<u32, 8>;
var<workgroup> w_hi: array<vec4f, 64>;
var<workgroup> w_lo: array<vec4f, 64>;
var<workgroup> w_dirty: u32;
@compute @workgroup_size(64)
fn main(@builtin(workgroup_id) wg: vec3u, @builtin(local_invocation_index) t: u32) {
  if (t == 0u) { w_dirty = ST[4]; }
  if (workgroupUniformLoad(&w_dirty) == 0u) { return; }
  let n = VU.n; let KV = VU.kv;
  let i = item(wg, t);
  let live = i < n;
  var hi = vec3f(0.0); var lo = vec3f(0.0);
  if (live) {
    let p = POS[i]; let xl = XL[i];
    hi = p.xyz; lo = xl.xyz;
    POS_REF[i] = p; XL_REF[i] = xl;
  }
  var c = 0u;
  for (var base = 0u; base < n; base += 64u) {
    if (base + t < n) { w_hi[t] = POS[base + t]; w_lo[t] = XL[base + t]; }
    workgroupBarrier();
    if (live) {
      let m = min(64u, n - base);
      for (var q = 0u; q < m; q++) {
        let d = ${c.pbc ? 'mic_hl(w_hi[q].xyz - hi, w_lo[q].xyz - lo)' : '(w_hi[q].xyz - hi) + (w_lo[q].xyz - lo)'};
        let r2 = dot(d, d);
        let j = base + q;
        if (r2 < RCV2 && j != i) {
          if (c < KV) { IDX_V[i * KV + c] = i32(j); }
          c += 1u;
        }
      }
    }
    workgroupBarrier();
  }
  if (live) { IDX_V[n * KV + i] = select(-1, i32(c), c <= KV); }
}
`;
}

export function rowsCellVerletWGSL(c) {
  const rcV = c.rc + c.skin;
  return VERLET_HEAD + /* wgsl */ `
const RCV2: f32 = ${fl(rcV * rcV)};
struct CellMeta { lo: vec3f, ok: u32, dims: vec3u, nCells: u32 }
@group(0) @binding(1) var<storage, read> META: CellMeta;
@group(0) @binding(2) var<storage, read> OFF: array<u32>;
@group(0) @binding(3) var<storage, read> CID: array<u32>;
@group(0) @binding(4) var<storage, read> ORD: array<u32>;
@group(0) @binding(5) var<storage, read> POS_S: array<vec4f>;
@group(0) @binding(6) var<storage, read> XL_S: array<vec4f>;
@group(0) @binding(7) var<storage, read_write> POS_REF: array<vec4f>;
@group(0) @binding(8) var<storage, read_write> XL_REF: array<vec4f>;
@group(0) @binding(9) var<storage, read_write> IDX_V: array<i32>;
var<workgroup> w_ok: u32;
@compute @workgroup_size(64)
fn main(@builtin(workgroup_id) wg: vec3u, @builtin(local_invocation_index) t: u32) {
  if (t == 0u) { w_ok = META.ok; }
  let ok = workgroupUniformLoad(&w_ok);
  if (ok == 2u) { return; }
  let s = item(wg, t);
  let n = VU.n; let KV = VU.kv;
  if (s >= n) { return; }
  let i = ORD[s];
  let ps = POS_S[s]; let xls = XL_S[s];
  POS_REF[i] = ps; XL_REF[i] = xls;
  let xhi = ps.xyz; let xli = xls.xyz;
  var cnt = 0u;
  if (ok == 1u) {
    let cid = CID[i];
    let dy = META.dims.y; let dz = META.dims.z;
    let cz = i32(cid % dz); let cy = i32((cid / dz) % dy); let cx = i32(cid / (dy * dz));
    let x0 = max(0, cx - 1); let x1 = min(i32(META.dims.x) - 1, cx + 1);
    let y0 = max(0, cy - 1); let y1 = min(i32(dy) - 1, cy + 1);
    let z0 = max(0, cz - 1); let z1 = min(i32(dz) - 1, cz + 1);
    for (var ax = x0; ax <= x1; ax++) {
      for (var ay = y0; ay <= y1; ay++) {
        let cStart = (u32(ax) * dy + u32(ay)) * dz + u32(z0);
        let cEnd = (u32(ax) * dy + u32(ay)) * dz + u32(z1);
        let p0 = OFF[cStart]; let p1 = OFF[cEnd + 1u];
        for (var q = p0; q < p1; q++) {
          if (q == s) { continue; }
          let d = (POS_S[q].xyz - xhi) + (XL_S[q].xyz - xli);
          if (dot(d, d) < RCV2) {
            if (cnt < KV) { IDX_V[i * KV + cnt] = i32(ORD[q]); }
            cnt += 1u;
          }
        }
      }
    }
    if (cnt <= KV && cnt > 1u) {
      let base = i * KV;
      var gap = 64u;
      while (gap > 0u) {
        for (var k = gap; k < cnt; k++) {
          let v = IDX_V[base + k];
          var p = k;
          while (p >= gap && IDX_V[base + p - gap] > v) {
            IDX_V[base + p] = IDX_V[base + p - gap];
            p -= gap;
          }
          IDX_V[base + p] = v;
        }
        gap = gap >> 2u;
      }
    }
  } else {
    for (var q = 0u; q < n; q++) {
      if (q == s) { continue; }
      let d = (POS_S[q].xyz - xhi) + (XL_S[q].xyz - xli);
      if (dot(d, d) < RCV2) {
        if (cnt < KV) { IDX_V[i * KV + cnt] = i32(q); }
        cnt += 1u;
      }
    }
  }
  IDX_V[n * KV + i] = select(-1, i32(cnt), cnt <= KV);
}
`;
}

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
  var c = 0u; var close = false;
  if (live) {
    let hi = POS[i].xyz; let lo = XL[i].xyz;
    let cv = IDX_V[n * KV + i];
    let ibase = i * K;
    if (cv >= 0) {
      let ucv = u32(cv);
      let vbase = i * KV;
      for (var k = 0u; k < ucv; k++) {
        let j = u32(IDX_V[vbase + k]);
        let d = ${c.pbc ? 'mic_hl(POS[j].xyz - hi, XL[j].xyz - lo)' : '(POS[j].xyz - hi) + (XL[j].xyz - lo)'};
        let r2 = dot(d, d);
        if (r2 < RC2) {
          if (r2 < 1e-8) { close = true; }
          if (c < K) { IDX[ibase + c] = i32(j); }
          c += 1u;
        }
      }
    } else {
      for (var j = 0u; j < n; j++) {
        if (j == i) { continue; }
        let d = ${c.pbc ? 'mic_hl(POS[j].xyz - hi, XL[j].xyz - lo)' : '(POS[j].xyz - hi) + (XL[j].xyz - lo)'};
        let r2 = dot(d, d);
        if (r2 < RC2) {
          if (r2 < 1e-8) { close = true; }
          if (c < K) { IDX[ibase + c] = i32(j); }
          c += 1u;
        }
      }
    }
  }
  let mc = subgroupMax(select(0u, c, live));
  if (subgroupElect()) { atomicMax(&ST[0], mc); }
  if (!live) { return; }
  IDX[2u * n * K + i] = i32(min(c, K));
  if (c > K) { atomicOr(&ST[1], 2u); }
  if (close) { atomicOr(&ST[1], 1u); }
}
`;
}

// per slot (one thread each): the reverse slot (i in j's row; -1 if none), what the attention kernels
// take (P: ce rt ux uy uz), and what the force sums take (SLOT: dce/dr drt/dr d(repulsion)/dr 1/r | u
// repulsion; the repulsion half from each end). SGA is overwritten by the first backward layer.
// PT per element pair (lower Z first, both from 1): r_min + floor width, a [NK], b [NK].
export function slotsWGSL(c) {
  return GEOM_HEAD + PBC_MIC(c.pbc, 8) + /* wgsl */ `
const RC: f32 = ${fl(c.rc)}; const INV_NC: f32 = ${fl(c.invNc)}; const W0: f32 = ${fl(c.w0)};
const KE: f32 = ${fl(c.ke)}; const NK = ${c.nk}u; const ZM = ${c.zm}u; const PS = ${c.ps}u;
@group(0) @binding(1) var<storage, read> POS: array<vec4f>;
@group(0) @binding(2) var<storage, read> XL: array<vec4f>;
@group(0) @binding(3) var<storage, read_write> IDX: array<i32>;
@group(0) @binding(4) var<storage, read> Z: array<u32>;
@group(0) @binding(5) var<storage, read> PT: array<f32>;
@group(0) @binding(6) var<storage, read_write> P: array<f32>;
@group(0) @binding(7) var<storage, read_write> SLOT: array<vec4f>;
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
  P[a * 5u] = cut * INV_NC; P[a * 5u + 1u] = rt; P[a * 5u + 2u] = u.x; P[a * 5u + 3u] = u.y; P[a * 5u + 4u] = u.z;
  SLOT[2u * a] = vec4f(dcut * INV_NC, drt, de, 1.0 / r);
  SLOT[2u * a + 1u] = vec4f(u, erep);
}
`;
}

// per atom (one thread each): its force, gathered from its own slots and their reverse slots (no
// scatter), and its energy without the per-element offset: FE [N 4] = F, e. PA [N 8]: 5 the
// energy's scale, 6 the scale times the energy head's bias.
export function assembleWGSL(withVir = false) {
  return GEOM_HEAD + /* wgsl */ `
@group(0) @binding(1) var<storage, read> IDX: array<i32>;
@group(0) @binding(2) var<storage, read> SG: array<f32>;
@group(0) @binding(3) var<storage, read> SLOT: array<vec4f>;
@group(0) @binding(4) var<storage, read> HO: array<f32>;
@group(0) @binding(5) var<storage, read> LRO: array<f32>;
@group(0) @binding(6) var<storage, read> PA: array<f32>;
@group(0) @binding(7) var<storage, read_write> FE: array<vec4f>;
@group(0) @binding(8) var<storage, read_write> ST: array<atomic<u32>, 8>;
${withVir ? '@group(0) @binding(9) var<storage, read_write> VIR: array<f32>;' : ''}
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
  ${withVir ? 'var vr = VIR[i];' : ''}
  let cnt = u32(IDX[2u * n * K + i]);
  for (var k = 0u; k < cnt; k++) {
    let a = i * K + k;
    ${withVir ? `let s0 = SLOT[2u * a]; let u = SLOT[2u * a + 1u].xyz;
    let gr_s = SG[a * 5u] * s0.x + SG[a * 5u + 1u] * s0.y + s0.z;
    let gu = vec3f(SG[a * 5u + 2u], SG[a * 5u + 3u], SG[a * 5u + 4u]);
    g -= gr_s * u + (gu - dot(gu, u) * u) * s0.w;
    vr += gr_s / s0.w;` : 'g -= gd(a);'}
    e += SLOT[2u * a + 1u].w;
    let rv = IDX[n * K + a];
    if (rv >= 0) { g += gd(u32(IDX[a]) * K + u32(rv)); }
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
      let sa0 = dd_mul(vec2f(PBC.a0Hi.x, PBC.a0Lo.x), newSc);
      let sa1 = dd_mul(vec2f(PBC.a0Hi.y, PBC.a0Lo.y), newSc);
      let sa2 = dd_mul(vec2f(PBC.a0Hi.z, PBC.a0Lo.z), newSc);
      let sb0 = dd_mul(vec2f(PBC.b0Hi.x, PBC.b0Lo.x), newSc);
      let sb1 = dd_mul(vec2f(PBC.b0Hi.y, PBC.b0Lo.y), newSc);
      let sb2 = dd_mul(vec2f(PBC.b0Hi.z, PBC.b0Lo.z), newSc);
      let sc0 = dd_mul(vec2f(PBC.c0Hi.x, PBC.c0Lo.x), newSc);
      let sc1 = dd_mul(vec2f(PBC.c0Hi.y, PBC.c0Lo.y), newSc);
      let sc2 = dd_mul(vec2f(PBC.c0Hi.z, PBC.c0Lo.z), newSc);
      PBC.aHi = vec4f(sa0.x, sa1.x, sa2.x, 0.0); PBC.aLo = vec4f(sa0.y, sa1.y, sa2.y, 0.0);
      PBC.bHi = vec4f(sb0.x, sb1.x, sb2.x, 0.0); PBC.bLo = vec4f(sb0.y, sb1.y, sb2.y, 0.0);
      PBC.cHi = vec4f(sc0.x, sc1.x, sc2.x, 0.0); PBC.cLo = vec4f(sc0.y, sc1.y, sc2.y, 0.0);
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
export function lbfgsWGSL(phase, skin = 0.8) {
  const skinHalf = 0.48 * skin;
  const skinHalf2 = skinHalf ** 2;
  if (phase === 'check') {
    return /* wgsl */ `
enable subgroups;
struct OptU { n: u32, m: u32, zero: u32, pad: u32, fmax2: f32, maxStep: f32, invH0: f32, pad2: f32 }
@group(0) @binding(0) var<uniform> OU: OptU;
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
  return 'enable subgroups;\n' + DD('OU.zero') + /* wgsl */ `
struct OptU { n: u32, m: u32, zero: u32, pad: u32, fmax2: f32, maxStep: f32, invH0: f32, pad2: f32 }
const M_HIST: u32 = 20u;
const SKIN_HALF2: f32 = ${fl(skinHalf2)};
@group(0) @binding(0) var<uniform> OU: OptU;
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
fn dd_rcp(a: vec2f) -> vec2f {
  let q1 = 1.0 / a.x;
  let r = dd_add(vec2f(1.0, 0.0), -dd_mulf(a, q1));
  let q2 = r.x / a.x;
  let r2 = dd_add(r, -dd_mulf(a, q2));
  return dd_add(fast_two_sum(q1, q2), vec2f(r2.x / a.x, 0.0));
}
fn sg_dd_sum(v: vec2f) -> vec2f {
  var a = v;
  a = dd_add(a, vec2f(subgroupShuffleXor(a.x, 16u), subgroupShuffleXor(a.y, 16u)));
  a = dd_add(a, vec2f(subgroupShuffleXor(a.x, 8u), subgroupShuffleXor(a.y, 8u)));
  a = dd_add(a, vec2f(subgroupShuffleXor(a.x, 4u), subgroupShuffleXor(a.y, 4u)));
  a = dd_add(a, vec2f(subgroupShuffleXor(a.x, 2u), subgroupShuffleXor(a.y, 2u)));
  a = dd_add(a, vec2f(subgroupShuffleXor(a.x, 1u), subgroupShuffleXor(a.y, 1u)));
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
    var acc = vec2f(0.0);
    for (var i = t; i < n; i += 256u) {
      let s = WORK[offDisp + i].xyz;
      let y = WORK[offPrev + i].xyz - FE[i].xyz;
      acc = dd_add(acc, two_prod(s.x, y.x));
      acc = dd_add(acc, two_prod(s.y, y.y));
      acc = dd_add(acc, two_prod(s.z, y.z));
    }
    let curv = wg_dd_sum(acc, sg, lane);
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
    var acc = vec2f(0.0);
    for (var i = t; i < n; i += 256u) {
      let s = WORK[baseS + i].xyz;
      let q = WORK[offQ + i].xyz;
      acc = dd_add(acc, two_prod(s.x, q.x));
      acc = dd_add(acc, two_prod(s.y, q.y));
      acc = dd_add(acc, two_prod(s.z, q.z));
    }
    let sq = wg_dd_sum(acc, sg, lane);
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
    var acc = vec2f(0.0);
    for (var i = t; i < n; i += 256u) {
      let y = WORK[baseY + i].xyz;
      let q = WORK[offQ + i].xyz;
      acc = dd_add(acc, two_prod(y.x, q.x));
      acc = dd_add(acc, two_prod(y.y, q.y));
      acc = dd_add(acc, two_prod(y.z, q.z));
    }
    let yq = wg_dd_sum(acc, sg, lane);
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
