// SO3LR energies and forces from the so3lr CPU engine's C++ kernels, without JAX or XLA: for the
// browser (Emscripten, WebAssembly SIMD, one thread) and natively for the checks.
//
// The so3lr CPU engine (so3lr/flash/cpu.py, CpuSO3LR) differentiates a JAX energy whose parts are
// these kernels, each an XLA FFI handler with its own backward. This file runs the same program
// by hand: it fills the handlers' call frames and calls them in the order JAX's value_and_grad
// does, every cotangent from the kernel that makes it (the kernels add the ones that meet: the
// post blocks' two inputs, each layer's slot geometry). No XLA op sits between the kernels: the
// energy is (heads + repulsion) + long range and the gradient geometry + long range.
//
// What CpuSO3LR builds in Python from the model is built here from the weights file
// (export_weights.py): per model the radial filters' cubic Hermite tables (512 intervals under
// SO3LR_FLOAT32_ONLY or 4096 intervals on [0, 1.05 cutoff]), the long range's electrostatic table, the dense layers' panels; per system
// (elements, charge, unpaired electrons) the embedding per element, layer 0's element-pair
// tables, the heads' per-element table. All in double, then cast to the model's precision, as
// the engine casts its float64 numpy tables.
//
// Free space only (the GUI's isolated molecules): every long-range pair within long_range_cutoff
// (the file's, 100 A). The neighbour rows (the rows kernel) widen when an atom has more partners
// than they hold, as CpuSO3LR's do.
#include <algorithm>
#include <cerrno>
#include <climits>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <memory>
#include <string>
#include <vector>

#include "xla/ffi/api/c_api.h"

#ifdef __EMSCRIPTEN__
#include <emscripten/emscripten.h>
#define API extern "C" EMSCRIPTEN_KEEPALIVE
#else
#define API extern "C"
#endif

using Handler = XLA_FFI_Error* (*)(XLA_FFI_CallFrame*);
#define KERNELS(X)                                                                                        \
  X(RowsF32) X(RowsF64) X(GeoL0FwdF32) X(GeoL0FwdF64) X(GeoL0FwdD32)                                      \
  X(GeoXBwdF32) X(GeoXBwdF64) X(GeoXBwdD32) X(L0BwdF32) X(L0BwdF64)                                       \
  X(LrF32) X(LrF64) X(LrD32) X(RepF32) X(RepF64)                                                          \
  X(PostProjFwdF32) X(PostProjFwdF64) X(ProjPostBwdF32) X(ProjPostBwdF64)                                 \
  X(PostHeadsFwdF32) X(PostHeadsFwdF64) X(HeadsPostBwdF32) X(HeadsPostBwdF64)                             \
  X(AttnFwdF32) X(AttnFwdF64) X(AttnBwdF32) X(AttnBwdF64)
#define DECL(s) extern "C" XLA_FFI_Error* s(XLA_FFI_CallFrame*);
KERNELS(DECL)
#undef DECL
// Single-threaded stub for omp_shim.h's par::run (the browser/checker always pass threads=1,
// avoiding serial.cc's std::thread pool under Emscripten -fno-exceptions).
extern "C" void so3lr_par_run(int, void (*fn)(void*, int, int), void* ctx) { fn(ctx, 0, 1); }

namespace {

#ifdef SO3LR_FLOAT32_ONLY
constexpr int TABLE_INTERVALS = 512;       // float32 browser build: fits L2/L3 (8x smaller/faster, lower f32 Hermite rounding)
constexpr int PAIR_INTERVALS = 4096;       // float32 browser build: fits L1D (32 KB vs 128 KB)
#else
constexpr int TABLE_INTERVALS = 4096;      // engine.py's: radial filter tables on [0, 1.05 cutoff]
constexpr int PAIR_INTERVALS = 16384;      // engine.py's: long-range pair tables on [0, their end]
#endif
constexpr double ROW_HEADROOM = 1.10;      // cpu.py's: partners per row over the most found
constexpr int ROW_MULTIPLE = 4;
constexpr double KE = 14.399645351950548, HARTREE = 27.211386024367243, BOHR = 0.5291772105638411;
constexpr double GAMMA = 0.9448630629184640;    // the Bernstein basis' (engine._bernstein64)

std::string g_error;

// ---- the FFI's error API (all the kernels use of it) ----------------------------------------
struct FfiError { std::string msg; };
XLA_FFI_Error* err_create(XLA_FFI_Error_Create_Args* a) {
  return reinterpret_cast<XLA_FFI_Error*>(new FfiError{a->message ? a->message : "?"});
}
void err_destroy(XLA_FFI_Error_Destroy_Args* a) { delete reinterpret_cast<FfiError*>(a->error); }
void err_message(XLA_FFI_Error_GetMessage_Args* a) { a->message = reinterpret_cast<FfiError*>(a->error)->msg.c_str(); }
XLA_FFI_Api* ffi_api() {
  static XLA_FFI_Api api = [] {
    XLA_FFI_Api x;
    std::memset(&x, 0, sizeof(x));
    x.struct_size = XLA_FFI_Api_STRUCT_SIZE;
    x.XLA_FFI_Error_Create = err_create;
    x.XLA_FFI_Error_Destroy = err_destroy;
    x.XLA_FFI_Error_GetMessage = err_message;
    return x;
  }();
  return &api;
}

// ---- buffers ----------------------------------------------------------------------------------
enum Dt { F32 = 0, F64 = 1, S32 = 2 };
const XLA_FFI_DataType kFfi[3] = {XLA_FFI_DataType_F32, XLA_FFI_DataType_F64, XLA_FFI_DataType_S32};
const size_t kBytes[3] = {4, 8, 4};
template <typename V> constexpr Dt dt_of();
template <> constexpr Dt dt_of<float>() { return F32; }
template <> constexpr Dt dt_of<double>() { return F64; }
template <> constexpr Dt dt_of<int32_t>() { return S32; }

struct Buf {
  Dt dt = F32;
  std::vector<int64_t> dims{0};
  void* data = nullptr;
  size_t cap = 0;
  Buf() = default;
  Buf(const Buf&) = delete;
  Buf& operator=(const Buf&) = delete;
  ~Buf() { std::free(data); }
  size_t count() const {
    size_t c = 1;
    for (int64_t d : dims) c *= (size_t)d;
    return c;
  }
  // (re)shapes; memory grows (64-byte aligned, zeroed when new), never shrinks
  void shape(Dt t, std::vector<int64_t> d) {
    dt = t;
    dims = std::move(d);
    const size_t need = std::max<size_t>(64, (count() * kBytes[t] + 63) / 64 * 64);
    if (need > cap) {
      std::free(data);
      data = nullptr;
      if (posix_memalign(&data, 64, need)) std::abort();
      std::memset(data, 0, need);
      cap = need;
    }
  }
  template <typename V> V* as() { return static_cast<V*>(data); }
  template <typename V> const V* as() const { return static_cast<const V*>(data); }
};

template <typename V> void put(Buf& b, const std::vector<double>& v, std::vector<int64_t> dims) {
  b.shape(dt_of<V>(), std::move(dims));
  if (b.count() != v.size()) std::abort();
  for (size_t i = 0; i < v.size(); ++i) b.as<V>()[i] = (V)v[i];
}
void put_i(Buf& b, const std::vector<int>& v) {
  b.shape(S32, {(int64_t)v.size()});
  for (size_t i = 0; i < v.size(); ++i) b.as<int32_t>()[i] = v[i];
}
template <typename V> void none(Buf& b) { b.shape(dt_of<V>(), {0}); }

struct Attr {
  const char* name;
  bool real;
  int64_t i;
  double d;
};
Attr ai(const char* n, int64_t v) { return {n, false, v, 0.0}; }
Attr ad(const char* n, double v) { return {n, true, 0, v}; }

// One kernel call: its XLA FFI frame (buffers, attributes sorted by name, as XLA passes them),
// the handler, its error kept in g_error (later calls are skipped).
bool run(Handler h, const char* what, const std::vector<Buf*>& args, const std::vector<Buf*>& rets,
         std::vector<Attr> attrs) {
  if (!g_error.empty()) return false;
  std::vector<XLA_FFI_Buffer> ab, rb;
  auto mk = [](Buf* b) {
    XLA_FFI_Buffer x;
    std::memset(&x, 0, sizeof(x));
    x.struct_size = XLA_FFI_Buffer_STRUCT_SIZE;
    x.dtype = kFfi[b->dt];
    x.data = b->data;
    x.rank = (int64_t)b->dims.size();
    x.dims = b->dims.data();
    return x;
  };
  for (Buf* b : args) ab.push_back(mk(b));
  for (Buf* b : rets) rb.push_back(mk(b));
  std::vector<void*> ap, rp;
  for (auto& x : ab) ap.push_back(&x);
  for (auto& x : rb) rp.push_back(&x);
  std::vector<XLA_FFI_ArgType> at(ab.size(), XLA_FFI_ArgType_BUFFER);
  std::vector<XLA_FFI_RetType> rt(rb.size(), XLA_FFI_RetType_BUFFER);
  std::sort(attrs.begin(), attrs.end(), [](const Attr& a, const Attr& b) { return std::strcmp(a.name, b.name) < 0; });
  std::vector<XLA_FFI_ByteSpan> spans(attrs.size());
  std::vector<XLA_FFI_Scalar> scal(attrs.size());
  std::vector<XLA_FFI_ByteSpan*> span_p;
  std::vector<void*> attr_p;
  std::vector<XLA_FFI_AttrType> attr_t(attrs.size(), XLA_FFI_AttrType_SCALAR);
  for (size_t k = 0; k < attrs.size(); ++k) {
    spans[k] = XLA_FFI_ByteSpan{attrs[k].name, std::strlen(attrs[k].name)};
    scal[k] = attrs[k].real ? XLA_FFI_Scalar{XLA_FFI_DataType_F64, &attrs[k].d}
                            : XLA_FFI_Scalar{XLA_FFI_DataType_S64, &attrs[k].i};
    span_p.push_back(&spans[k]);
    attr_p.push_back(&scal[k]);
  }
  XLA_FFI_CallFrame fr;
  std::memset(&fr, 0, sizeof(fr));
  fr.struct_size = XLA_FFI_CallFrame_STRUCT_SIZE;
  fr.api = ffi_api();
  fr.stage = XLA_FFI_ExecutionStage_EXECUTE;
  fr.args = XLA_FFI_Args{XLA_FFI_Args_STRUCT_SIZE, nullptr, (int64_t)ab.size(), at.data(), ap.data()};
  fr.rets = XLA_FFI_Rets{XLA_FFI_Rets_STRUCT_SIZE, nullptr, (int64_t)rb.size(), rt.data(), rp.data()};
  fr.attrs = XLA_FFI_Attrs{XLA_FFI_Attrs_STRUCT_SIZE, nullptr, (int64_t)attrs.size(), attr_t.data(), span_p.data(),
                           attr_p.data()};
  if (XLA_FFI_Error* e = h(&fr)) {
    g_error = std::string(what) + ": " + reinterpret_cast<FfiError*>(e)->msg;
    delete reinterpret_cast<FfiError*>(e);
    return false;
  }
  return true;
}

// ---- the weights file -------------------------------------------------------------------------
struct Weights {
  std::vector<uint8_t> blob;
  std::map<std::string, std::string> statics;
  struct Arr { Dt dt; size_t offset, count; std::vector<int64_t> shape; };
  std::map<std::string, Arr> arrays;
  size_t data0 = 0;

  bool load(const uint8_t* p, size_t len) {
    if (!p || len < 12 || std::memcmp(p, "SO3LRW01", 8)) return fail("not an SO3LR weights file");
    uint32_t hl;
    std::memcpy(&hl, p + 8, 4);
    if ((size_t)hl > len - 12) return fail("truncated weights file");
    blob.assign(p, p + len);
    data0 = 12 + (size_t)hl;
    const char* cur = reinterpret_cast<const char*>(p + 12);
    const char* end = cur + hl;
    auto skip_ws = [](const char*& s, const char* e) {
      while (s < e && (*s == ' ' || *s == '\t' || *s == '\r')) ++s;
    };
    auto next_tok = [&](const char*& s, const char* e, std::string& out) -> bool {
      skip_ws(s, e);
      const char* t0 = s;
      while (s < e && *s != ' ' && *s != '\t' && *s != '\r' && *s != '\n') ++s;
      if (s == t0) return false;
      out.assign(t0, (size_t)(s - t0));
      return true;
    };
    auto parse_u64 = [](const std::string& s, uint64_t& out) -> bool {
      if (s.empty() || s[0] < '0' || s[0] > '9') return false;
      errno = 0;
      char* ep = nullptr;
      unsigned long long v = std::strtoull(s.c_str(), &ep, 10);
      if (errno == ERANGE || !ep || *ep != '\0') return false;
      out = (uint64_t)v;
      return true;
    };
    std::string kind, name, tok;
    while (cur < end) {
      const char* nl = static_cast<const char*>(std::memchr(cur, '\n', (size_t)(end - cur)));
      const char* le = nl ? nl : end;
      const char* ls = cur;
      cur = nl ? nl + 1 : end;
      if (!next_tok(ls, le, kind) || !next_tok(ls, le, name)) continue;
      if (kind == "s") {
        if (next_tok(ls, le, tok)) statics[name] = tok;
      } else if (kind == "a") {
        std::string t, off_s, rank_s;
        if (!next_tok(ls, le, t) || !next_tok(ls, le, off_s) || !next_tok(ls, le, rank_s)) continue;
        uint64_t off64 = 0, rank64 = 0;
        if (!parse_u64(off_s, off64) || off64 > SIZE_MAX) return fail("invalid offset for " + name);
        if (!parse_u64(rank_s, rank64) || rank64 > 8) return fail("invalid rank for " + name);
        const size_t off = (size_t)off64;
        const int rank = (int)rank64;
        Arr a{t == "f8" ? F64 : F32, off, 1, {}};
        for (int k = 0; k < rank; ++k) {
          if (!next_tok(ls, le, tok)) return fail("truncated shape for " + name);
          uint64_t d64 = 0;
          if (!parse_u64(tok, d64) || d64 > (uint64_t)INT64_MAX || d64 > SIZE_MAX)
            return fail("invalid shape for " + name);
          const size_t ds = (size_t)d64;
          if (ds > 0 && a.count > SIZE_MAX / ds) return fail("invalid shape for " + name);
          a.shape.push_back((int64_t)d64);
          a.count *= ds;
        }
        const size_t bytes_per = kBytes[a.dt];
        if (off > len - data0 || a.count > (len - data0 - off) / bytes_per)
          return fail("array " + name + " past the end of the file");
        arrays[name] = a;
      }
    }
    return true;
  }
  static bool fail(const std::string& m) {
    g_error = m;
    return false;
  }
  bool has(const std::string& n) const { return arrays.count(n) > 0; }
  std::vector<double> vec(const std::string& n) const {
    auto it = arrays.find(n);
    if (it == arrays.end()) {
      if (g_error.empty()) g_error = "weights file: no array " + n;
      return {};
    }
    const Arr& a = it->second;
    std::vector<double> v(a.count);
    const uint8_t* src = blob.data() + data0 + a.offset;
    for (size_t i = 0; i < a.count; ++i) {
      if (a.dt == F64) std::memcpy(&v[i], src + 8 * i, 8);
      else {
        float f;
        std::memcpy(&f, src + 4 * i, 4);
        v[i] = f;
      }
    }
    return v;
  }
  std::vector<int64_t> shape(const std::string& n) const {
    auto it = arrays.find(n);
    return it == arrays.end() ? std::vector<int64_t>{} : it->second.shape;
  }
  double num(const std::string& n) const {
    auto it = statics.find(n);
    if (it == statics.end()) {
      if (g_error.empty()) g_error = "weights file: no static " + n;
      return 0.0;
    }
    return std::strtod(it->second.c_str(), nullptr);
  }
  std::string str(const std::string& n) const {
    auto it = statics.find(n);
    return it == statics.end() ? std::string() : it->second;
  }
};

// ---- numerics in double (the engine's numpy tables) -------------------------------------------
// C[m, n] = A[m, k] B[k, n] (+ bias[n]), each element summed over k in order: 4 x 4 tiles held in
// registers (two-double vectors: SSE2 natively, SIMD128 in WebAssembly), the rest one at a time
typedef double v2d __attribute__((vector_size(16)));
void gemm(const double* A, int m, int k, const double* B, int n, double* C, const double* bias) {
  auto one = [&](int i, int j) {
    double s = 0.0;
    for (int kk = 0; kk < k; ++kk) s += A[(size_t)i * k + kk] * B[(size_t)kk * n + j];
    C[(size_t)i * n + j] = bias ? s + bias[j] : s;
  };
  int i = 0;
  for (; i + 4 <= m; i += 4) {
    const double* a0 = A + (size_t)i * k;
    int j = 0;
    for (; j + 4 <= n; j += 4) {
      v2d c[4][2] = {};
      for (int kk = 0; kk < k; ++kk) {
        v2d b0, b1;
        std::memcpy(&b0, B + (size_t)kk * n + j, sizeof(b0));
        std::memcpy(&b1, B + (size_t)kk * n + j + 2, sizeof(b1));
        for (int r = 0; r < 4; ++r) {
          const double a = a0[(size_t)r * k + kk];
          c[r][0] += a * b0;
          c[r][1] += a * b1;
        }
      }
      for (int r = 0; r < 4; ++r)
        for (int q = 0; q < 4; ++q) {
          const double v = c[r][q >> 1][q & 1];
          C[(size_t)(i + r) * n + j + q] = bias ? v + bias[j + q] : v;
        }
    }
    for (; j < n; ++j)
      for (int r = 0; r < 4; ++r) one(i + r, j);
  }
  for (; i < m; ++i)
    for (int j = 0; j < n; ++j) one(i, j);
}

double silu(double x) { return x / (1.0 + std::exp(-x)); }
double softplus(double x) { return std::log1p(std::exp(-std::fabs(x))) + std::max(x, 0.0); }

// np.linspace(0, end, n + 1)
std::vector<double> linspace(double end, int n) {
  std::vector<double> r(n + 1);
  const double step = end / n;
  for (int i = 0; i <= n; ++i) r[i] = i * step;
  r[n] = end;
  return r;
}

// engine._bernstein64: the Bernstein radial basis [r, nb] and d/dr
void bernstein(const std::vector<double>& r, int nb, std::vector<double>& basis, std::vector<double>& dbasis) {
  auto lsum = [](int hi) {
    double s = 0.0;
    for (int i = 1; i <= hi; ++i) s += std::log((double)i);
    return s;
  };
  const double log_fact = lsum(nb - 1);
  std::vector<double> b(nb);
  for (int k = 0; k < nb; ++k) b[k] = log_fact - lsum(k) - lsum(nb - 1 - k);
  basis.assign(r.size() * nb, 0.0);
  dbasis.assign(r.size() * nb, 0.0);
  for (size_t i = 0; i < r.size(); ++i) {
    const double x = std::exp(-GAMMA * r[i]);
    const bool ok = x != 0.0 && x != 1.0;
    if (!ok) continue;
    const double logx = std::log(x), log1mx = std::log1p(-x);
    const double invx = 1.0 / x, inv1mx = 1.0 / (1.0 - x);
    for (int k = 0; k < nb; ++k) {
      const int kr = nb - 1 - k;
      const double lx = k != 0 ? k * logx : 0.0;
      const double l1x = kr != 0 ? kr * log1mx : 0.0;
      const double v = std::exp(b[k] + lx + l1x);
      const double dlog = (k != 0 ? k * invx : 0.0) - (kr != 0 ? kr * inv1mx : 0.0);
      basis[i * nb + k] = v;
      dbasis[i * nb + k] = v * dlog * (-GAMMA * x);
    }
  }
}

// engine._phi_table: phi(r) = V(r) - V(rc) - (1 - f) V'(rc) (r - rc), V = erf(r / sigma) / r, and
// phi', on np.linspace(0, end, n + 1); the grid's spacing in *phs
void phi_table(double rc, double sigma, int n, double end, std::vector<double>& phi, std::vector<double>& dphi,
               double* phs) {
  const std::vector<double> r = linspace(end, n);
  const double sp = std::sqrt(M_PI), inv_sigma = 1.0 / sigma, inv_sp_sigma = 1.0 / (sp * sigma);
  auto VdV = [&](double x, double* vo, double* dvo) {
    if (x > 0.0) {
      const double xs = x * inv_sigma;
      const double er = std::erf(xs);
      const double inv_x = 1.0 / x;
      *vo = er * inv_x;
      *dvo = (2.0 * x * std::exp(-xs * xs) * inv_sp_sigma - er) * (inv_x * inv_x);
    } else {
      *vo = 2.0 * inv_sp_sigma;
      *dvo = 0.0;
    }
  };
  const double on = 0.45 * rc, off = rc;
  auto sw = [&](double x, double* f, double* df) {
    const double c = (x - on) / (off - on);
    const double sa = 1 - c > 0 ? std::exp(-1.0 / (1 - c)) : 0.0;
    const double sb = c > 0 ? std::exp(-1.0 / c) : 0.0;
    const double da = (1 - c > 0 ? -sa / ((1 - c) * (1 - c)) : 0.0) / (off - on);
    const double db = (c > 0 ? sb / (c * c) : 0.0) / (off - on);
    const double den = sa + sb;
    *f = sa / den;
    *df = (da * sb - sa * db) / (den * den);
  };
  double vc = 0.0, dvc = 0.0, v0 = 0.0, dv0 = 0.0;
  VdV(rc, &vc, &dvc);
  VdV(0.0, &v0, &dv0);
  phi.resize(n + 1);
  dphi.resize(n + 1);
  for (int i = 0; i <= n; ++i) {
    double f, df, vr, dvr;
    sw(r[i], &f, &df);
    if (r[i] > 0.0) {
      VdV(r[i], &vr, &dvr);
    } else {
      vr = v0;
      dvr = dv0;
    }
    phi[i] = (vr - vc) - (1.0 - f) * dvc * (r[i] - rc);
    dphi[i] = (dvr - (1.0 - f) * dvc) + df * dvc * (r[i] - rc);
  }
  *phs = r[n] / n;
}

// cpu.py's _panels: W [K, N], its columns zero-padded to whole 256-bit vectors of w8, packed into
// contiguous 2-vector (64-byte cache-line) panels plus a trailing 1-vector panel if N_pad/w8 is odd.
std::vector<double> panels(const std::vector<double>& W, int K, int N, int w8) {
  const int npad = (N + w8 - 1) / w8 * w8;
  const int b2 = 2 * w8;
  const int p2 = npad / b2;
  const int nfull = p2 * b2;
  std::vector<double> out((size_t)K * npad, 0.0);
  size_t dst = 0;
  for (int p = 0; p < p2; ++p)
    for (int k = 0; k < K; ++k)
      for (int c = 0; c < b2; ++c) {
        const int col = p * b2 + c;
        out[dst++] = col < N ? W[(size_t)k * N + col] : 0.0;
      }
  if (nfull < npad)
    for (int k = 0; k < K; ++k)
      for (int c = 0; c < w8; ++c) {
        const int col = nfull + c;
        out[dst++] = col < N ? W[(size_t)k * N + col] : 0.0;
      }
  return out;
}
std::vector<double> panels_nb(const std::vector<double>& W, int K, int N, int w8) {
  return N % (2 * w8) == 0 ? panels(W, K, N, w8) : W;
}
std::vector<double> transpose(const std::vector<double>& W, int K, int N) {
  std::vector<double> t((size_t)N * K);
  for (int k = 0; k < K; ++k)
    for (int j = 0; j < N; ++j) t[(size_t)j * K + k] = W[(size_t)k * N + j];
  return t;
}
std::vector<double> pad_cols(const std::vector<double>& W, int K, int N, int Np) {
  std::vector<double> out((size_t)K * Np, 0.0);
  for (int k = 0; k < K; ++k)
    for (int j = 0; j < N; ++j) out[(size_t)k * Np + j] = W[(size_t)k * N + j];
  return out;
}

// ---- the model --------------------------------------------------------------------------------
struct SystemBase {
  virtual ~SystemBase() = default;
  virtual int evaluate(const double* R, double* out) = 0;     // out: energy, then forces [n, 3]
  int n = 0, K = 0, types = 0;
};

struct ModelBase {
  virtual ~ModelBase() = default;
  virtual SystemBase* system(const int32_t* z, int n, double charge, double unpaired) = 0;
  Weights w;
  int L = 0, F = 0, NH = 0, G = 0, M = 0, SH = 0, NRBF = 0, NODES = TABLE_INTERVALS + 1, ZMAX = 0;
  double rc = 0, rc_lr = 0, spacing = 0, inv_nc = 0, r_tab = 0, phs = 0;
  std::vector<int> degrees, md, yc;
  double table_ms = 0;
  bool qk_norm = false;
  double ev_cap_w = 0.15;
  std::vector<double> ev_cap_pre, ev_cap_post;
};

template <typename T> struct Model : ModelBase {
  static constexpr int W8 = 32 / sizeof(T);     // dense.h's panel width
  std::vector<std::vector<T>> tab;              // per layer [nodes, 4, F]: filter 1 values, d/dr, filter 2's
  struct Attn { Buf wa1, ba1, wb1, bb1, wa2, ba2, wb2, bb2, tab, wbt1, wbt2; };
  struct Proj { Buf wf, wb; };
  struct Post { Buf w1, b1, w2, b2, we, be, w1t, w2t, wet; };
  std::vector<std::unique_ptr<Attn>> attn;
  std::vector<std::unique_ptr<Proj>> proj;
  std::vector<std::unique_ptr<Post>> post;
  Buf cdeg, mdb, ycb, scal, rmin, geoc, rep_a, rep_b, repc, phi_v, phi_d, lrc;
  Buf hw1, hb1, hw2, hw1t;
  int HE = 0, HQ = 0, HA = 0, HC = 0, HP = 0;
  double hbias[3] = {0, 0, 0};
  int64_t lr_flags = 0;
  std::vector<double> resid, x0l;

  bool init() {
    const Weights& W = w;
    L = (int)W.num("num_layers");
    F = (int)W.num("num_features");
    NH = (int)W.num("num_heads");
    NRBF = (int)W.num("num_radial_basis_fn");
    {
      const std::string ds = W.str("degrees");
      const char* s = ds.c_str();
      while (*s) {
        char* next = nullptr;
        degrees.push_back((int)std::strtol(s, &next, 10));
        if (next == s) break;
        s = *next == ',' ? next + 1 : next;
      }
    }
    if (!g_error.empty()) return false;
    if ((int)degrees.size() != NH || L < 2 || F % NH) return Weights::fail("the weights' widths are not the engine's");
    G = F / NH;
    for (size_t e = 0; e < degrees.size(); ++e)
      for (int c = 0; c < 2 * degrees[e] + 1; ++c) md.push_back((int)e);
    M = (int)md.size();
    {
      int start = 0;           // engine._ycols: column m of degree entry e reads component m - start_e + d_e^2 - 1
      std::vector<int> st, base;
      for (int d : degrees) {
        st.push_back(start);
        base.push_back(d * d - 1);
        start += 2 * d + 1;
      }
      for (int m = 0; m < M; ++m) yc.push_back(m - st[md[m]] + base[md[m]]);
    }
    SH = (int)W.shape("layers_1/attention_block/spherical_filter1_layer_1/kernel").at(1);
#ifdef VF
    if (F != VF || NH != VNH || M != VM || SH != VSH)
      return Weights::fail("this build's kernels are for other widths (features " + std::to_string(VF) + ")");
#endif
    qk_norm = W.num("qk_norm") != 0.0;
    // Per-layer radial soft-cap on ev (matches so3lr/mlff/nn/layer/so3krates_layer_sparse.py)
    ev_cap_pre.assign(L, 0.0);
    ev_cap_post.assign(L, 0.0);
    if (W.num("ln1") != 0.0 && W.num("rms_norm") != 0.0 && W.num("ln2") == 0.0) {
      if (L == 2 && F == 128) {
        ev_cap_pre = {2.00, 4.80};
        ev_cap_post = {1.10, 0.0};
      } else if (L == 3 && F == 128) {
        ev_cap_pre = {2.00, 1.85, 2.85};
        ev_cap_post = {0.60, 1.55, 0.0};
      } else if (L == 3 && F == 256) {
        ev_cap_pre = {2.00, 1.30, 3.55};
        ev_cap_post = {0.58, 0.95, 0.0};
      }
    }
    rc = W.num("cutoff");
    rc_lr = W.num("long_range_cutoff");
    const double r_max = 1.05 * rc;
    spacing = (double)(T)(r_max / TABLE_INTERVALS);
    inv_nc = (double)(T)(1.0 / W.num("avg_num_neighbors"));
    resid = W.vec("resid_lambdas");
    x0l = W.vec("x0_lambdas");
    std::vector<double> cd;
    for (int d : degrees) cd.push_back(std::pow(2.0 * d + 1.0, -0.5));
    put<T>(cdeg, cd, {(int64_t)cd.size()});
    put_i(mdb, md);
    put_i(ycb, yc);
    put<T>(scal, {spacing}, {1});

    // the radial filters' tables, every layer (layer 0's for its element-pair tables)
    {
      const std::vector<double> grid = linspace(r_max, TABLE_INTERVALS);
      std::vector<double> basis, dbasis;
      bernstein(grid, NRBF, basis, dbasis);
      tab.resize(L);
      for (int li = 0; li < L; ++li) {
        tab[li].assign((size_t)NODES * 4 * F, T(0));
        for (int f = 0; f < 2; ++f) {
          const std::string p = "layers_" + std::to_string(li) + "/attention_block/radial_filter" + std::to_string(f + 1);
          const std::vector<double> w1 = W.vec(p + "_layer_1/kernel"), c1 = W.vec(p + "_layer_1/bias");
          const std::vector<double> w2 = W.vec(p + "_layer_2/kernel"), c2 = W.vec(p + "_layer_2/bias");
          if (!g_error.empty()) return false;
          const int H = (int)c1.size();
          std::vector<double> h((size_t)NODES * H), dh((size_t)NODES * H), v((size_t)NODES * F), d((size_t)NODES * F);
          gemm(basis.data(), NODES, NRBF, w1.data(), H, h.data(), c1.data());
          gemm(dbasis.data(), NODES, NRBF, w1.data(), H, dh.data(), nullptr);
          for (size_t i = 0; i < h.size(); ++i) {
            const double sg = 1.0 / (1.0 + std::exp(-h[i]));
            const double act = h[i] * sg, dact = sg * (1.0 + h[i] * (1.0 - sg));
            h[i] = act;
            dh[i] = dh[i] * dact;
          }
          gemm(h.data(), NODES, H, w2.data(), F, v.data(), c2.data());
          gemm(dh.data(), NODES, H, w2.data(), F, d.data(), nullptr);
          for (int s = 0; s < NODES; ++s)
            for (int j = 0; j < F; ++j) {
              tab[li][((size_t)s * 4 + 2 * f) * F + j] = (T)v[(size_t)s * F + j];
              tab[li][((size_t)s * 4 + 2 * f + 1) * F + j] = (T)d[(size_t)s * F + j];
            }
        }
      }
    }

    // the attention layers' weights (cpu.py's _make_cpp_attend) and projections (_make_cpp_project)
    attn.resize(L);
    proj.resize(L);
    for (int li = 1; li < L; ++li) {
      const std::string p = "layers_" + std::to_string(li) + "/attention_block/";
      auto a = std::make_unique<Attn>();
      Buf* fl[2][4] = {{&a->wa1, &a->ba1, &a->wb1, &a->bb1}, {&a->wa2, &a->ba2, &a->wb2, &a->bb2}};
      for (int c = 0; c < 2; ++c) {
        const std::string s = p + "spherical_filter" + std::to_string(c + 1);
        put<T>(*fl[c][0], W.vec(s + "_layer_1/kernel"), {NH, SH});
        put<T>(*fl[c][1], W.vec(s + "_layer_1/bias"), {SH});
        const std::vector<double> wb = W.vec(s + "_layer_2/kernel");
        put<T>(*fl[c][2], panels_nb(wb, SH, F, W8), {SH, F});
        put<T>(*fl[c][3], W.vec(s + "_layer_2/bias"), {F});
        put<T>(c == 0 ? a->wbt1 : a->wbt2, panels_nb(transpose(wb, SH, F), F, SH, W8), {F, SH});
      }
      if (!g_error.empty()) return false;
      a->tab.shape(dt_of<T>(), {NODES, 4, F});
      std::memcpy(a->tab.data, tab[li].data(), tab[li].size() * sizeof(T));
      std::vector<T>().swap(tab[li]);               // layer 0's alone stays (element-pair tables)
      attn[li] = std::move(a);

      // per head the five projections as one dense layer: forward [G in, 5G out] (column c G + i:
      // W_c[h][i][:]), backward its transpose [5G, G]
      const char* names[5] = {"Wq1", "Wk1", "Wv1", "Wq2", "Wk2"};
      std::vector<std::vector<double>> Wc;
      for (auto nm : names) Wc.push_back(W.vec(p + nm));
      if (!g_error.empty()) return false;
      std::vector<double> wf, wb;
      for (int h = 0; h < NH; ++h) {
        std::vector<double> fwd((size_t)G * 5 * G), bwd((size_t)5 * G * G);
        for (int c = 0; c < 5; ++c)
          for (int i = 0; i < G; ++i)
            for (int j = 0; j < G; ++j) {
              const double v = Wc[c][((size_t)h * G + i) * G + j];
              fwd[(size_t)j * 5 * G + c * G + i] = v;
              bwd[((size_t)c * G + i) * G + j] = v;
            }
        const std::vector<double> pf = panels(fwd, G, 5 * G, W8), pb = panels(bwd, 5 * G, G, W8);
        wf.insert(wf.end(), pf.begin(), pf.end());
        wb.insert(wb.end(), pb.begin(), pb.end());
      }
      auto pr = std::make_unique<Proj>();
      put<T>(pr->wf, wf, {(int64_t)wf.size()});
      put<T>(pr->wb, wb, {(int64_t)wb.size()});
      proj[li] = std::move(pr);
    }

    // the post blocks (cpu.py's _post_weights)
    post.resize(L);
    const int FE = F + NH, FEp = (FE + W8 - 1) / W8 * W8;
    for (int li = 0; li < L; ++li) {
      const std::string p = "layers_" + std::to_string(li) + "/";
      auto q = std::make_unique<Post>();
      const std::vector<double> w1 = W.vec(p + "res_mlp_1_layer_1/kernel"), w2 = W.vec(p + "res_mlp_1_layer_2/kernel");
      const std::vector<double> we = W.vec(p + "exchange_block/mlp_layer_2/kernel");
      std::vector<double> b1 = W.has(p + "res_mlp_1_layer_1/bias") ? W.vec(p + "res_mlp_1_layer_1/bias")
                                                                   : std::vector<double>(F, 0.0);
      std::vector<double> b2 = W.has(p + "res_mlp_1_layer_2/bias") ? W.vec(p + "res_mlp_1_layer_2/bias")
                                                                   : std::vector<double>(F, 0.0);
      std::vector<double> be = W.has(p + "exchange_block/mlp_layer_2/bias")
                                   ? W.vec(p + "exchange_block/mlp_layer_2/bias") : std::vector<double>(FE, 0.0);
      if (!g_error.empty()) return false;
      be.resize(FEp, 0.0);
      auto P1 = panels(w1, F, F, W8), P2 = panels(w2, F, F, W8), Pe = panels(we, FE, FE, W8);
      put<T>(q->w1, P1, {(int64_t)P1.size()});
      put<T>(q->b1, b1, {F});
      put<T>(q->w2, P2, {(int64_t)P2.size()});
      put<T>(q->b2, b2, {F});
      put<T>(q->we, Pe, {(int64_t)Pe.size()});
      put<T>(q->be, be, {FEp});
      auto T1 = panels(transpose(w1, F, F), F, F, W8), T2 = panels(transpose(w2, F, F), F, F, W8);
      auto Te = panels(transpose(we, FE, FE), FE, FE, W8);
      put<T>(q->w1t, T1, {(int64_t)T1.size()});
      put<T>(q->w2t, T2, {(int64_t)T2.size()});
      put<T>(q->wet, Te, {(int64_t)Te.size()});
      post[li] = std::move(q);
    }

    // the heads (cpu.py's _make_cpp_heads): energy, charges, Hirshfeld ratios, C6 ratios
    {
      const char* hid[4] = {"observables_0/energy_dense_regression",
                            "observables_0/electrostatic_energy/partial_charges/charge_dense_regression_vec",
                            "observables_2/hirshfeld_ratios_dense_regression", "observables_3/c6_ratios_dense_regression"};
      const char* fin[4] = {"observables_0/energy_dense_final",
                            "observables_0/electrostatic_energy/partial_charges/charge_dense_final_vec",
                            "observables_2/hirshfeld_ratios_dense_final", "observables_3/c6_ratios_dense_final"};
      int sizes[4];
      for (int k = 0; k < 4; ++k) sizes[k] = (int)W.shape(std::string(hid[k]) + "/kernel").at(1);
      HE = sizes[0], HQ = sizes[1], HA = sizes[2], HC = sizes[3];
      const int hs = HE + HQ + HA + HC;
      HP = (hs + W8 - 1) / W8 * W8;
      std::vector<double> W1((size_t)F * HP, 0.0), b1(HP, 0.0), w2(HP, 0.0);
      int off = 0;
      for (int k = 0; k < 4; ++k) {
        const std::vector<double> kk = W.vec(std::string(hid[k]) + "/kernel"), bb = W.vec(std::string(hid[k]) + "/bias");
        const std::vector<double> ff = W.vec(std::string(fin[k]) + "/kernel");     // [hidden] (energy: its head)
        if (!g_error.empty()) return false;
        for (int r = 0; r < F; ++r)
          for (int c = 0; c < sizes[k]; ++c) W1[(size_t)r * HP + off + c] = kk[(size_t)r * sizes[k] + c];
        for (int c = 0; c < sizes[k]; ++c) {
          b1[off + c] = bb[c];
          w2[off + c] = ff[c];
        }
        if (k > 0) hbias[k - 1] = W.vec(std::string(fin[k]) + "/bias").at(0);
        off += sizes[k];
      }
      auto P = panels(W1, F, HP, W8), Pt = panels(transpose(W1, F, HP), HP, F, W8);
      put<T>(hw1, P, {(int64_t)P.size()});
      put<T>(hb1, b1, {HP});
      put<T>(hw2, w2, {HP});
      put<T>(hw1t, Pt, {(int64_t)Pt.size()});
    }

    // the short range: the descriptor floor's and the repulsion's element-pair tables
    {
      const std::vector<int64_t> sa = W.shape("nlh/a");
      if (sa.size() != 3) return Weights::fail("weights file: no repulsion tables");
      ZMAX = (int)sa[0];
      put<T>(rmin, W.vec("nlh/rmin"), {(int64_t)ZMAX * ZMAX});
      put<T>(geoc, {rc, inv_nc, W.num("pair_floor_width")}, {3});
      put<T>(rep_a, W.vec("nlh/a"), {(int64_t)sa[0] * sa[1] * sa[2]});
      put<T>(rep_b, W.vec("nlh/b"), {(int64_t)sa[0] * sa[1] * sa[2]});
      put<T>(repc, {KE, rc}, {2});
    }

    // the long range (engine.FlashSO3LR's lrs, phi table; free space, no PME): pair table to 8
    // sigma, past it the closed form (flags bit 3)
    {
      const double sig = W.num("electrostatic_energy_scale"), dsc = W.num("dispersion_energy_scale");
      const bool elec = sig != 0.0, disp = dsc != 0.0;
      r_tab = elec ? std::min(rc_lr, 8.0 * sig) : rc_lr;
      std::vector<double> pv, pd;
      phi_table(rc_lr, elec ? sig : 1.0, PAIR_INTERVALS, r_tab, pv, pd, &phs);
      put<T>(phi_v, pv, {PAIR_INTERVALS + 1});
      put<T>(phi_d, pd, {PAIR_INTERVALS + 1});
      const double fs = std::pow(W.num("fine_structure"), -4.0 / 21.0);
      // each as a float of the engine's model-precision lrs (T), then T again
      auto t = [](double v) { return (double)(T)v; };
      put<T>(lrc, {t(rc_lr), t(phs), t(KE), t(rc_lr - W.num("dispersion_damping")), t(dsc), t(fs), t(HARTREE),
                   t(BOHR), t(r_tab)}, {9});
      lr_flags = (int64_t)elec | (int64_t)disp << 1 | (int64_t)(r_tab < rc_lr) << 3;
    }
    return g_error.empty();
  }
};

// ---- a system: atoms of given elements, charge and unpaired electrons -------------------------
template <typename T, typename P> struct System : SystemBase {
  Model<T>& m;
  Handler rows_h, geol0_h, geox_h, lr_h, l0b_h, rep_h, ppf_h, ppb_h, phf_h, phb_h, atf_h, atb_h;
  std::vector<int> zu;
  Buf z, elem, C1, P1v, P1d, C2, P2v, P2d, tab0, v1, htab, hcst, noneT, ge;
  std::vector<std::unique_ptr<Buf>> tabx, lam;
  // evaluation
  Buf pos, box, nbr, cnt, rev, pidx, most, ce, rt, u, rr, pe, ev1;
  struct Layer {
    Buf X, EV, sp, upe, x1k, ev1k;                   // post block li
    Buf q1, k1, v1, q2, k2, inv, mx, mev, wst, S;    // attention li >= 1
    Buf G1, GEV1;                                    // post block li's input cotangents
    Buf gce, grt, gu;                                // slot geometry cotangents (layer 0: l0_bwd's)
  };
  std::vector<std::unique_ptr<Layer>> lay;
  Buf e2, q, al, c6, wdisp, pre, elr, glr, gW, gq, gal, gc6, erep, grr;
  Buf gq1, gk1, gv1, gq2, gk2, gev, GA, Gp, gR, gL;

  explicit System(Model<T>& model) : m(model) {
    constexpr bool f64 = sizeof(T) == 8, d32 = sizeof(P) == 8 && sizeof(T) == 4;
    rows_h = sizeof(P) == 8 ? RowsF64 : RowsF32;
    geol0_h = f64 ? GeoL0FwdF64 : d32 ? GeoL0FwdD32 : GeoL0FwdF32;
    geox_h = f64 ? GeoXBwdF64 : d32 ? GeoXBwdD32 : GeoXBwdF32;
    lr_h = f64 ? LrF64 : d32 ? LrD32 : LrF32;
    l0b_h = f64 ? L0BwdF64 : L0BwdF32;
    rep_h = f64 ? RepF64 : RepF32;
    ppf_h = f64 ? PostProjFwdF64 : PostProjFwdF32;
    ppb_h = f64 ? ProjPostBwdF64 : ProjPostBwdF32;
    phf_h = f64 ? PostHeadsFwdF64 : PostHeadsFwdF32;
    phb_h = f64 ? HeadsPostBwdF64 : HeadsPostBwdF32;
    atf_h = f64 ? AttnFwdF64 : AttnFwdF32;
    atb_h = f64 ? AttnBwdF64 : AttnBwdF32;
  }

  bool init(const int32_t* Z, int n_, double charge, double unpaired) {
    n = n_;
    const int F = m.F, NH = m.NH, G = m.G, L = m.L, NODES = m.NODES;
    const Weights& W = m.w;
    std::vector<int> zi(Z, Z + n);
    for (int v : zi)
      if (v < 1 || v > std::min(m.ZMAX, 86)) return Weights::fail("element " + std::to_string(v) + " is not supported");
    zu = zi;
    std::sort(zu.begin(), zu.end());
    zu.erase(std::unique(zu.begin(), zu.end()), zu.end());
    types = (int)zu.size();
    const int NT = types;
    std::vector<int> el(n), counts(NT, 0);
    for (int i = 0; i < n; ++i) {
      el[i] = (int)(std::lower_bound(zu.begin(), zu.end(), zi[i]) - zu.begin());
      counts[el[i]]++;
    }
    put_i(z, zi);
    put_i(elem, el);

    // the embedding per element (engine.FlashSO3LR._embed_table)
    std::vector<double> x0((size_t)NT * F);
    {
      const std::vector<double> E0 = W.vec("feature_embeddings_0/Embed_0/embedding");
      std::vector<double> cs[2];
      for (int c = 0; c < 2; ++c) {
        const std::string p = "feature_embeddings_" + std::to_string(c + 1) + "/ChargeSpinEmbedSparse_0/";
        const double psi = (double)(T)(c == 0 ? charge : unpaired);
        const std::vector<double> qv = W.vec(p + "Embed_0/embedding"), k = W.vec(p + "Embed_1/embedding");
        const std::vector<double> v = W.vec(p + "Embed_2/embedding");
        const std::vector<double> r0 = W.vec(p + "Residual_0/layers_0/kernel"), r1 = W.vec(p + "Residual_0/layers_1/kernel");
        if (!g_error.empty()) return false;
        const int bucket = psi < 0.0 ? 1 : 0;
        std::vector<double> y(NT);
        double S = 0.0;
        for (int t = 0; t < NT; ++t) {
          double s = 0.0;
          for (int f = 0; f < F; ++f) s += qv[(size_t)zu[t] * F + f] * k[(size_t)bucket * F + f];
          y[t] = softplus(s / std::sqrt((double)F));
        }
        for (int t = 0; t < NT; ++t) S += counts[t] * y[t];
        std::vector<double> x((size_t)NT * F), sx((size_t)NT * F), h((size_t)NT * F), o((size_t)NT * F);
        for (int t = 0; t < NT; ++t) {
          const double a = psi * y[t] / S;
          for (int f = 0; f < F; ++f) {
            x[(size_t)t * F + f] = a * v[(size_t)bucket * F + f];
            sx[(size_t)t * F + f] = silu(x[(size_t)t * F + f]);
          }
        }
        gemm(sx.data(), NT, F, r0.data(), F, h.data(), nullptr);
        for (double& e : h) e = silu(e);
        gemm(h.data(), NT, F, r1.data(), F, o.data(), nullptr);
        cs[c].resize((size_t)NT * F);
        for (size_t i = 0; i < cs[c].size(); ++i) cs[c][i] = x[i] + o[i];
      }
      for (int t = 0; t < NT; ++t)
        for (int f = 0; f < F; ++f) {
          const size_t i = (size_t)t * F + f;
          x0[i] = ((E0[(size_t)zu[t] * F + f] + cs[0][i]) + cs[1][i]) / std::sqrt(3.0);
        }
      // the engine keeps x0 in the model's precision
      for (double& v : x0) v = (double)(T)v;
    }

    // layer 0 on element-pair tables (cpu.py's _layer0_tables): its input is x0 per element and its
    // ev zero, so each head's scores are functions of the two elements and r
    std::vector<double> xe((size_t)NT * F);
    for (size_t i = 0; i < xe.size(); ++i) xe[i] = (double)(T)((double)(T)(m.resid[0] * x0[i]) + (double)(T)(m.x0l[0] * x0[i]));
    {
      const std::string p = "layers_0/attention_block/";
      const char* names[5] = {"Wq1", "Wk1", "Wv1", "Wq2", "Wk2"};
      std::vector<double> o[5];
      for (int c = 0; c < 5; ++c) {
        const std::vector<double> Wc = W.vec(p + names[c]);
        if (!g_error.empty()) return false;
        o[c].assign((size_t)NT * F, 0.0);
        for (int t = 0; t < NT; ++t)
          for (int h = 0; h < NH; ++h)
            for (int i = 0; i < G; ++i) {
              double s = 0.0;
              for (int j = 0; j < G; ++j) s += Wc[((size_t)h * G + i) * G + j] * xe[(size_t)t * F + h * G + j];
              o[c][(size_t)t * F + h * G + i] = s;
            }
        if (c != 2 && m.qk_norm)
          for (int t = 0; t < NT; ++t)
            for (int h = 0; h < NH; ++h) {
              double ms = 0.0;
              for (int i = 0; i < G; ++i) ms += o[c][(size_t)t * F + h * G + i] * o[c][(size_t)t * F + h * G + i];
              const double r = 1.0 / std::sqrt(ms / G + 1e-6);
              for (int i = 0; i < G; ++i) o[c][(size_t)t * F + h * G + i] *= r;
            }
        for (double& v : o[c]) v = (double)(T)v;
      }
      put<T>(v1, o[2], {(int64_t)NT * F});
      Buf* outs[2][3] = {{&C1, &P1v, &P1d}, {&C2, &P2v, &P2d}};
      for (int c = 0; c < 2; ++c) {
        const std::vector<double>& qq = o[c == 0 ? 0 : 3];
        const std::vector<double>& kk = o[c == 0 ? 1 : 4];
        const std::string s = p + "spherical_filter" + std::to_string(c + 1);
        const std::vector<double> b1 = W.vec(s + "_layer_1/bias"), w2 = W.vec(s + "_layer_2/kernel"),
                                  b2 = W.vec(s + "_layer_2/bias");
        if (!g_error.empty()) return false;
        std::vector<double> cst(F);
        for (int f = 0; f < F; ++f) {
          double a = 0.0;
          for (int k = 0; k < m.SH; ++k) a += silu(b1[k]) * w2[(size_t)k * F + f];
          cst[f] = (double)(T)(a + b2[f]);
        }
        const size_t nPairs = (size_t)NT * NT;
        std::vector<double> Cc(nPairs * NH), Pv(nPairs * NODES * NH), Pd(Pv.size());
        std::vector<double> qk_all(nPairs * F);
        const T* tb = m.tab[0].data();
        for (int a = 0; a < NT; ++a)
          for (int b = 0; b < NT; ++b) {
            const size_t ab = (size_t)a * NT + b;
            double* qk = qk_all.data() + ab * F;
            for (int f = 0; f < F; ++f) qk[f] = qq[(size_t)a * F + f] * kk[(size_t)b * F + f];
            for (int h = 0; h < NH; ++h) {
              double s = 0.0;
              for (int g = 0; g < G; ++g) s += qk[h * G + g] * cst[h * G + g];
              Cc[ab * NH + h] = s;
            }
          }
        // Stream m.tab[0] once sequentially (sn outer) instead of re-reading it NT^2 times.
        for (int sn = 0; sn < NODES; ++sn) {
          const T* tv = tb + ((size_t)sn * 4 + 2 * c) * F;
          const T* td = tv + F;
          for (size_t ab = 0; ab < nPairs; ++ab) {
            const double* qk = qk_all.data() + ab * F;
            double* pv = Pv.data() + (ab * NODES + sn) * NH;
            double* pd = Pd.data() + (ab * NODES + sn) * NH;
            for (int h = 0; h < NH; ++h) {
              double sv = 0.0, sd = 0.0;
              for (int g = 0; g < G; ++g) {
                const double qkg = qk[h * G + g];
                sv += qkg * (double)tv[h * G + g];
                sd += qkg * (double)td[h * G + g];
              }
              pv[h] = sv;
              pd[h] = sd;
            }
          }
        }
        put<T>(*outs[c][0], Cc, {(int64_t)NT * NT, NH});
        put<T>(*outs[c][1], Pv, {(int64_t)NT * NT, NODES, NH});
        put<T>(*outs[c][2], Pd, {(int64_t)NT * NT, NODES, NH});
      }
    }

    // the post blocks' per-element inputs (cpu.py's _make_cpp_postx)
    put<T>(tab0, xe, {(int64_t)NT * F});
    tabx.clear();
    lam.clear();
    for (int li = 0; li < L; ++li) {
      auto tx = std::make_unique<Buf>();
      auto lr = std::make_unique<Buf>();
      if (li == L - 1) {
        none<T>(*tx);
        put<T>(*lr, {1.0}, {1});
      } else {
        std::vector<double> v(x0.size());
        for (size_t i = 0; i < v.size(); ++i) v[i] = m.x0l[li + 1] * x0[i];
        put<T>(*tx, v, {(int64_t)v.size()});
        put<T>(*lr, {m.resid[li + 1]}, {1});
      }
      tabx.push_back(std::move(tx));
      lam.push_back(std::move(lr));
    }

    // the heads' per-element table (cpu.py's _make_cpp_heads)
    {
      const std::vector<double> sc = W.vec("observables_0/atomic_scales"), of = W.vec("observables_0/energy_offset");
      const std::vector<double> eq = W.vec("observables_0/electrostatic_energy/partial_charges/Embed_0/embedding");
      const std::vector<double> ea = W.vec("observables_2/Embed_0/embedding"), ec = W.vec("observables_3/Embed_0/embedding");
      const std::vector<double> alph = W.vec("dispersion/alphas"), c6t = W.vec("dispersion/c6");
      if (!g_error.empty()) return false;
      std::vector<double> t((size_t)NT * 8, 0.0);
      for (int k = 0; k < NT; ++k) {
        const int zz = zu[k];
        double* r = &t[(size_t)k * 8];
        r[0] = sc[zz], r[1] = of[zz], r[2] = eq[zz], r[3] = ea[zz], r[4] = ec[zz], r[5] = alph[zz - 1], r[6] = c6t[zz - 1];
      }
      put<T>(htab, t, {(int64_t)t.size()});
      put<T>(hcst, {m.hbias[0], m.hbias[1], m.hbias[2], charge}, {4});
    }
    none<T>(noneT);
    put<T>(ge, {1.0, 1.0}, {2});
    box.shape(dt_of<P>(), {3});
    for (int k = 0; k < 3; ++k) box.as<P>()[k] = P(0);
    pos.shape(dt_of<P>(), {n, 3});
    most.shape(S32, {1});
    lay.clear();
    for (int li = 0; li < L; ++li) lay.push_back(std::make_unique<Layer>());
    return g_error.empty();
  }

  // the buffers whose shapes follow the rows' width K
  void size_rows(int k) {
    K = k;
    const int F = m.F, NH = m.NH, M = m.M, L = m.L, NT = types;
    const Dt t = dt_of<T>();
    const int64_t pairs = (int64_t)n * K / 2 + 1;
    for (Buf* b : {&nbr, &rev, &pidx}) b->shape(S32, {n, K});
    cnt.shape(S32, {n});
    for (Buf* b : {&ce, &rt, &rr, &grr}) b->shape(t, {n, K});
    u.shape(t, {n, K, 3});
    pe.shape(t, {n, NT, NH});
    ev1.shape(t, {n, M});
    for (int li = 0; li < L; ++li) {
      Layer& y = *lay[li];
      const bool last = li == L - 1;
      y.X.shape(t, {n, F});
      y.EV.shape(t, {last ? 0 : n, M});
      y.sp.shape(t, {n, F});
      y.upe.shape(t, {n, NH});
      y.x1k.shape(t, {n, F});
      y.ev1k.shape(t, {n, M});
      if (li == 0) y.G1.shape(t, {n, NT, NH});
      else y.G1.shape(t, {n, F});
      y.GEV1.shape(t, {n, M});
      y.gce.shape(t, {n, K});
      y.grt.shape(t, {n, K});
      y.gu.shape(t, {n, K, 3});
      if (li > 0) {
        for (Buf* b : {&y.q1, &y.k1, &y.v1, &y.q2, &y.k2, &y.mx}) b->shape(t, {n, F});
        y.inv.shape(t, {m.qk_norm ? n : 0, 4 * NH});
        y.mev.shape(t, {n, M});
        y.wst.shape(t, {pairs, 2 * F});
        y.S.shape(t, {n, K, 2 * NH});
      }
    }
    e2.shape(t, {2});
    for (Buf* b : {&q, &al, &c6, &gq, &gal, &gc6}) b->shape(t, {n});
    wdisp.shape(t, {0});
    pre.shape(t, {n, m.HP});
    elr.shape(t, {});
    erep.shape(t, {});
    glr.shape(t, {n, 3});
    gW.shape(t, {3});
    for (Buf* b : {&gq1, &gk1, &gv1, &gq2, &gk2}) b->shape(t, {n, F});
    gev.shape(t, {n, M});
    GA.shape(t, {n, K, 2 * NH});
    Gp.shape(t, {pairs, NH});
    gR.shape(t, {n, 3});
    gL.shape(t, {3});
  }

  int widen(int mo) const {
    const int k = (int)std::ceil(std::max(mo, 1) * ROW_HEADROOM / ROW_MULTIPLE) * ROW_MULTIPLE;
    return std::min(k, std::max(n - 1, 1));
  }

  bool rows() {
    auto call = [&] {
      return run(rows_h, "rows", {&pos, &box}, {&nbr, &cnt, &rev, &pidx, &most},
                 {ad("cut", m.rc), ai("threads", 1)});
    };
    if (K == 0) {               // the first call: the most partners, then rows with headroom
      size_rows(1);
      if (!call()) return false;
      size_rows(widen(most.as<int32_t>()[0]));
    }
    if (!call()) return false;
    const int mo = most.as<int32_t>()[0];
    if (mo > K) {
      size_rows(widen(mo));
      return call();
    }
    return true;
  }

  int evaluate(const double* R, double* out) override {
    g_error.clear();
    const int L = m.L;
    for (int k = 0; k < 3 * n; ++k) pos.as<P>()[k] = (P)R[k];
    if (!rows()) return 1;
    const int64_t mz = m.ZMAX;
    auto th = ai("threads", 1);
    // ---- forward
    run(geol0_h, "geol0_fwd", {&pos, &box, &nbr, &cnt, &rev, &z, &m.rmin, &m.geoc, &elem, &C1, &P1v, &P1d, &C2, &P2v,
                               &P2d, &m.mdb, &m.ycb, &m.scal},
        {&ce, &rt, &u, &rr, &pe, &ev1}, {ai("zmax", mz), th});
    auto hattr = [&](int li) {
      return std::vector<Attr>{ai("ha", m.HA), ai("hc", m.HC), ai("he", m.HE), ai("hq", m.HQ), th,
                               ad("ev_cap_pre", m.ev_cap_pre[li]), ad("ev_cap_post", m.ev_cap_post[li]),
                               ad("ev_cap_w", m.ev_cap_w)};
    };
    auto ppattr = [&](int li, int64_t mode) {
      return std::vector<Attr>{ai("mode", mode), ai("norm", (int64_t)m.qk_norm), th,
                               ad("ev_cap_pre", m.ev_cap_pre[li]), ad("ev_cap_post", m.ev_cap_post[li]),
                               ad("ev_cap_w", m.ev_cap_w)};
    };
    {
      Layer& y = *lay[0];
      Layer& nxt = *lay[1];
      auto& pw = *m.post[0];
      run(ppf_h, "postproj_fwd", {&pe, &noneT, &ev1, &noneT, &tab0, &v1, &elem, tabx[0].get(), lam[0].get(), &pw.w1,
                                  &pw.b1, &pw.w2, &pw.b2, &pw.we, &pw.be, &m.cdeg, &m.mdb, &m.proj[1]->wf},
          {&y.X, &y.EV, &y.sp, &y.upe, &y.x1k, &y.ev1k, &nxt.q1, &nxt.k1, &nxt.v1, &nxt.q2, &nxt.k2, &nxt.inv},
          ppattr(0, 2));
    }
    for (int li = 1; li < L; ++li) {
      Layer& y = *lay[li];
      Layer& p = *lay[li - 1];
      auto& a = *m.attn[li];
      auto& pw = *m.post[li];
      run(atf_h, "attn_fwd", {&nbr, &rev, &pidx, &ce, &rt, &u, &y.q1, &y.k1, &y.v1, &y.q2, &y.k2, &p.EV, &a.wa1, &a.ba1,
                              &a.wb1, &a.bb1, &a.wa2, &a.ba2, &a.wb2, &a.bb2, &a.tab, &m.cdeg, &m.mdb, &m.ycb, &m.scal,
                              &a.wbt1, &a.wbt2},
          {&y.mx, &y.mev, &y.wst, &y.S}, {th});
      if (li == L - 1) {
        run(phf_h, "postheads_fwd", {&p.X, &y.mx, &p.EV, &y.mev, &elem, &pw.w1, &pw.b1, &pw.w2, &pw.b2, &pw.we, &pw.be,
                                     &m.cdeg, &m.mdb, &m.hw1, &m.hb1, &m.hw2, &htab, &hcst},
            {&y.X, &y.EV, &y.sp, &y.upe, &y.x1k, &y.ev1k, &e2, &q, &al, &c6, &wdisp, &pre}, hattr(li));
      } else {
        Layer& nxt = *lay[li + 1];
        run(ppf_h, "postproj_fwd", {&p.X, &y.mx, &p.EV, &y.mev, &noneT, &noneT, &elem, tabx[li].get(), lam[li].get(),
                                    &pw.w1, &pw.b1, &pw.w2, &pw.b2, &pw.we, &pw.be, &m.cdeg, &m.mdb, &m.proj[li + 1]->wf},
            {&y.X, &y.EV, &y.sp, &y.upe, &y.x1k, &y.ev1k, &nxt.q1, &nxt.k1, &nxt.v1, &nxt.q2, &nxt.k2, &nxt.inv},
            ppattr(li, 1));
      }
    }
    run(lr_h, "lr", {&pos, &box, &q, &al, &c6, &m.phi_v, &m.phi_d, &m.phi_v, &m.phi_d, &m.lrc},
        {&elr, &glr, &gW, &gq, &gal, &gc6}, {ai("flags", m.lr_flags), th});
    run(rep_h, "rep", {&nbr, &rr, &z, &m.rep_a, &m.rep_b, &m.repc}, {&erep, &grr}, {ai("zmax", mz), th});
    // ---- backward (the energy's cotangent 1)
    {
      Layer& top = *lay[L - 1];
      auto& pw = *m.post[L - 1];
      run(phb_h, "headspost_bwd", {&top.x1k, &top.ev1k, &top.sp, &top.upe, &pw.w1t, &pw.w2t, &pw.wet, &m.cdeg, &m.mdb,
                                   &elem, &m.hw1, &m.hb1, &m.hw2, &htab, &hcst, &m.hw1t, &pre, &ge, &gq, &noneT, &gal,
                                   &gc6, &noneT},
          {&top.G1, &top.GEV1}, hattr(L - 1));
    }
    for (int li = L - 1; li >= 1; --li) {
      Layer& y = *lay[li];
      Layer& p = *lay[li - 1];
      auto& a = *m.attn[li];
      run(atb_h, "attn_bwd", {&nbr, &rev, &pidx, &ce, &rt, &u, &y.q1, &y.k1, &y.v1, &y.q2, &y.k2, &p.EV, &a.wa1, &a.ba1,
                              &a.wb1, &a.bb1, &a.wa2, &a.ba2, &a.wb2, &a.bb2, &a.tab, &m.cdeg, &m.mdb, &m.ycb, &m.scal,
                              &a.wbt1, &a.wbt2, &y.wst, &y.S, &y.G1, &y.GEV1},
          {&y.gce, &y.grt, &y.gu, &gq1, &gk1, &gv1, &gq2, &gk2, &gev, &GA, &Gp}, {th});
      auto& pw = *m.post[li - 1];
      run(ppb_h, "projpost_bwd", {&p.x1k, &p.ev1k, &p.sp, &p.upe, &pw.w1t, &pw.w2t, &pw.wet, &m.cdeg, &m.mdb,
                                  li - 1 == 0 ? &v1 : &noneT, tabx[li - 1].get(), lam[li - 1].get(), &y.q1, &y.k1,
                                  &y.q2, &y.k2, &y.inv, &m.proj[li]->wb, &gq1, &gk1, &gv1, &gq2, &gk2, &y.G1, &gev,
                                  &y.GEV1},
          {&p.G1, &p.GEV1}, ppattr(li - 1, li - 1 == 0 ? 2 : 1));
    }
    Layer& l0 = *lay[0];
    run(l0b_h, "l0_bwd", {&nbr, &ce, &rt, &u, &elem, &C1, &P1v, &P1d, &C2, &P2v, &P2d, &m.mdb, &m.ycb, &m.scal, &l0.G1,
                          &l0.GEV1},
        {&l0.gce, &l0.grt, &l0.gu}, {th});
    {
      // geox_bwd's remaining arguments: each layer's slot cotangents (ce, rt, u), layer 0 first
      std::vector<Buf*> args = {&pos, &box, &nbr, &cnt, &rev, &z, &m.rmin, &m.geoc, &grr};
      for (int li = 0; li < L; ++li) {
        args.push_back(&lay[li]->gce);
        args.push_back(&lay[li]->grt);
        args.push_back(&lay[li]->gu);
      }
      run(geox_h, "geox_bwd", args, {&gR, &gL}, {ai("zmax", mz), th});
    }
    if (!g_error.empty()) return 2;
    using A = decltype(T() + P());
    const T* e = e2.as<T>();
    A en = (A)e[0] + (A)e[1];
    en = en + (A)erep.as<T>()[0];
    en = en + (A)elr.as<T>()[0];
    out[0] = (double)en;
    for (int k = 0; k < 3 * n; ++k) out[1 + k] = -(double)((P)gR.as<T>()[k] + (P)glr.as<T>()[k]);
    return 0;
  }

};

enum Precision { PREC_F32 = 0, PREC_F64 = 1, PREC_MIXED = 2 };

template <typename T> struct ModelP : Model<T> {
  int prec = PREC_F32;
  SystemBase* system(const int32_t* z, int n, double charge, double unpaired) override {
#ifndef SO3LR_FLOAT32_ONLY
    if (prec == PREC_MIXED) {
      auto* s = new System<T, double>(*this);
      if (!s->init(z, n, charge, unpaired)) { delete s; return nullptr; }
      return s;
    }
#endif
    auto* s = new System<T, T>(*this);
    if (!s->init(z, n, charge, unpaired)) { delete s; return nullptr; }
    return s;
  }
};

double now_ms() {
#ifdef __EMSCRIPTEN__
  return emscripten_get_now();
#else
  struct timespec ts;
  clock_gettime(CLOCK_MONOTONIC, &ts);
  return ts.tv_sec * 1e3 + ts.tv_nsec * 1e-6;
#endif
}

}  // namespace

// ---- the C interface (the browser's and the checks') --------------------------------------------
// precision: 0 float32 (model and positions), 1 float64, 2 float32 model with float64 positions
API void* so3lr_model_load(const uint8_t* data, int len, int precision) {
  g_error.clear();
  ModelBase* m = nullptr;
  const double t0 = now_ms();
  if (precision == PREC_F64) {
#ifdef SO3LR_FLOAT32_ONLY
    g_error = "this build has the float32 model only";
    return nullptr;
#else
    auto* x = new ModelP<double>();
    x->prec = precision;
    m = x;
#endif
  } else {
#ifdef SO3LR_FLOAT32_ONLY
    if (precision == PREC_MIXED) {
      g_error = "this build has float32 positions only";
      return nullptr;
    }
#endif
    auto* x = new ModelP<float>();
    x->prec = precision;
    m = x;
  }
  if (!data || len < 12) {
    g_error = "truncated weights file";
    delete m;
    return nullptr;
  }
  bool ok = m->w.load(data, (size_t)len);
#ifdef SO3LR_FLOAT32_ONLY
  if (ok) ok = static_cast<Model<float>*>(m)->init();
#else
  if (ok) ok = precision == PREC_F64 ? static_cast<Model<double>*>(m)->init() : static_cast<Model<float>*>(m)->init();
#endif
  if (!ok) {
    delete m;
    return nullptr;
  }
  m->table_ms = now_ms() - t0;
  return m;
}
API void so3lr_model_free(void* m) { delete static_cast<ModelBase*>(m); }
// 0 cutoff, 1 long-range cutoff, 2 layers, 3 features, 4 milliseconds the model's tables took
API double so3lr_model_info(void* p, int what) {
  auto* m = static_cast<ModelBase*>(p);
  switch (what) {
    case 0: return m->rc;
    case 1: return m->rc_lr;
    case 2: return m->L;
    case 3: return m->F;
    case 4: return m->table_ms;
    default: return 0.0;
  }
}
API void* so3lr_system(void* model, const int32_t* z, int n, double charge, double unpaired) {
  g_error.clear();
  if (n < 2) {
    g_error = "a system needs at least two atoms";
    return nullptr;
  }
  return static_cast<ModelBase*>(model)->system(z, n, charge, unpaired);
}
API void so3lr_system_free(void* s) { delete static_cast<SystemBase*>(s); }
// out: energy (eV), then forces [n, 3] (eV/A); 0 on success
API int so3lr_evaluate(void* s, const double* R, double* out) { return static_cast<SystemBase*>(s)->evaluate(R, out); }
// 0 the rows' width (partners per atom), 1 the element types
API int so3lr_system_info(void* s, int what) {
  auto* x = static_cast<SystemBase*>(s);
  return what == 0 ? x->K : x->types;
}
API const char* so3lr_error() { return g_error.c_str(); }
