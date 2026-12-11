// The browser engine against reference.py's energies and forces (the so3lr CPU engine), natively
// or as WebAssembly in Node (-sNODERAWFS), and its speed.
//   check <weights dir> <reference.txt> [seconds per case for timing, 0: none] [precision]
// Cases in the reference's precision (float64, float32 or mixed), or the one given (float32 against
// a float64 reference: the float32 engine's error); "then" cases reuse the system
// before them (the rows widen there). Prints each case's |dE| and max |dF| and the worst of each.
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <map>
#include <sstream>
#include <string>
#include <vector>

extern "C" {
void* so3lr_model_load(const uint8_t* data, int len, int precision);
double so3lr_model_info(void* m, int what);
void* so3lr_system(void* model, const int32_t* z, int n, double charge, double unpaired);
void so3lr_system_free(void* s);
int so3lr_evaluate(void* s, const double* R, double* out);
int so3lr_system_info(void* s, int what);
const char* so3lr_error();
}

static double now_ms() {
  return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now().time_since_epoch()).count();
}

int main(int argc, char** argv) {
  if (argc < 3) {
    std::fprintf(stderr, "usage: check <weights dir> <reference.txt> [seconds per case]\n");
    return 1;
  }
  const std::string dir = argv[1];
  const double secs = argc > 3 ? std::atof(argv[3]) : 0.0;
  const std::string force_prec = argc > 4 ? argv[4] : "";
  std::ifstream in(argv[2]);
  std::map<std::string, void*> models;
  void* sys = nullptr;
  double worst_e = 0, worst_f = 0;
  int cases = 0, failed = 0;
  std::string tag;
  while (in >> tag) {
    if (tag != "case") break;
    std::string name, key, prec;
    int n, then;
    double charge, spin;
    in >> name >> key >> prec >> n >> charge >> spin >> then;
    if (!force_prec.empty()) prec = force_prec;
    std::vector<int32_t> z(n);
    std::vector<double> R(3 * n), ref(1 + 3 * n), out(1 + 3 * n);
    for (auto& v : z) in >> v;
    for (auto& v : R) in >> v;
    for (auto& v : ref) in >> v;
    const int p = prec == "float64" ? 1 : prec == "mixed" ? 2 : 0;
    const std::string mk = key + "/" + prec;
    if (!models.count(mk)) {
      std::ifstream wf(dir + "/so3lr-tauri-" + key + ".bin", std::ios::binary);
      std::vector<char> blob((std::istreambuf_iterator<char>(wf)), std::istreambuf_iterator<char>());
      const double t0 = now_ms();
      void* m = so3lr_model_load(reinterpret_cast<const uint8_t*>(blob.data()), (int)blob.size(), p);
      if (!m) {
        std::printf("MODEL %s FAILED: %s\n", mk.c_str(), so3lr_error());
        return 2;
      }
      std::printf("MODEL %s loaded in %.1f ms (tables %.1f ms)\n", mk.c_str(), now_ms() - t0, so3lr_model_info(m, 4));
      models[mk] = m;
    }
    double t_sys = 0;
    if (!then || !sys) {
      if (sys) so3lr_system_free(sys);
      const double t0 = now_ms();
      sys = so3lr_system(models[mk], z.data(), n, charge, spin);
      t_sys = now_ms() - t0;
      if (!sys) {
        std::printf("SYSTEM %s FAILED: %s\n", name.c_str(), so3lr_error());
        ++failed;
        continue;
      }
    }
    const double t0 = now_ms();
    if (so3lr_evaluate(sys, R.data(), out.data())) {
      std::printf("EVAL %s FAILED: %s\n", name.c_str(), so3lr_error());
      ++failed;
      continue;
    }
    const double t_first = now_ms() - t0;
    double df = 0;
    for (int k = 0; k < 3 * n; ++k) df = std::max(df, std::fabs(out[1 + k] - ref[1 + k]));
    const double de = std::fabs(out[0] - ref[0]);
    worst_e = std::max(worst_e, de);
    worst_f = std::max(worst_f, df);
    ++cases;
    std::printf("CASE %-34s %s %-7s n %3d K %3d types %2d  E %.9f  dE %.2e  max dF %.2e  (system %.1f ms, first %.1f ms)",
                name.c_str(), key.c_str(), prec.c_str(), n, so3lr_system_info(sys, 0), so3lr_system_info(sys, 1),
                out[0], de, df, t_sys, t_first);
    if (secs > 0) {
      std::vector<double> ts;
      const double t_end = now_ms() + 1e3 * secs;
      while (ts.size() < 5 || (now_ms() < t_end && ts.size() < 5000)) {
        const double a = now_ms();
        so3lr_evaluate(sys, R.data(), out.data());
        ts.push_back(now_ms() - a);
      }
      std::sort(ts.begin(), ts.end());
      std::printf("  median %.3f ms min %.3f ms (%zu)", ts[ts.size() / 2], ts[0], ts.size());
    }
    std::printf("\n");
    std::fflush(stdout);
  }
  std::printf("SUMMARY %d cases, %d failed, worst dE %.3e eV, worst dF %.3e eV/A\n", cases, failed, worst_e, worst_f);
  return failed ? 3 : 0;
}
