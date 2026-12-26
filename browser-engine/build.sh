#!/bin/bash
# Build the browser engine from the so3lr CPU engine's C++ kernels (so3lr/flash/cpp at the commit
# in KERNELS_COMMIT, checked against KERNELS.sha256) and engine.cc.
#
#   SO3LR=<so3lr checkout> EMSDK=<emsdk dir, 4.0.21 activated> PYTHON=<python with jax> \
#     ./build.sh [web|check|check-f32|native|all] [build dir]
#
#   web       web/browser-engine/so3lr-engine-{sm,l}.{mjs,wasm}: ES modules (SIMD128, one thread,
#             the float32 model only: its float64 kernels are left out)
#   check     the reference checker (check.cc) as WebAssembly for Node, both widths
#   check-f32 the float32-only browser build of check.cc as WebAssembly for Node, both widths
#   native    the checker natively (g++, -march=native and the generic 128-bit paths), both widths
#
# The kernels' widths are compile-time: features, heads, degree columns and the spherical
# filters' hidden width (S and M: 128 4 24 32, one build; L: 256 8 48 64). The jaxlib XLA FFI
# headers assert 64-bit pointers in code the kernels never use; the wasm32 build takes a copy
# without those two asserts. heads.cc and proj.cc take their register tile from a macro (as
# post.cc does) and the WebAssembly builds use two rows a tile (the native ones the engine's own):
# 9-18% faster in V8, the same bits.
set -euo pipefail
HERE=$(cd "$(dirname "$0")" && pwd)
GUI=$(cd "$HERE/.." && pwd)
WHAT=${1:-all}
case "$WHAT" in
  web|check|check-f32|native|all) ;;
  *) echo "usage: $0 [web|check|check-f32|native|all] [build dir]" >&2; exit 2 ;;
esac
B=${2:-$HERE/build}
PY="${PYTHON:-python3}"
COMMIT=$(cat "$HERE/KERNELS_COMMIT")
mkdir -p "$B"
rm -f "$B"/log_*.txt

# ---- the kernels at the pinned commit -------------------------------------------------------------
K="$B/kernels"
rm -rf "$K" && mkdir -p "$K"
if [ -d "$SO3LR/.git" ] || git -C "$SO3LR" rev-parse --git-dir >/dev/null 2>&1; then
  git -C "$SO3LR" archive "$COMMIT" so3lr/flash/cpp | tar -x -C "$K" --strip-components=3
else
  cp "$SO3LR"/so3lr/flash/cpp/*.cc "$SO3LR"/so3lr/flash/cpp/*.h "$K/"
fi
if command -v sha256sum >/dev/null 2>&1; then
  (cd "$K" && sha256sum -c --quiet "$HERE/KERNELS.sha256") || { echo "the kernels are not those of $COMMIT"; exit 1; }
else
  (cd "$K" && shasum -a 256 -c --quiet "$HERE/KERNELS.sha256") || { echo "the kernels are not those of $COMMIT"; exit 1; }
fi
"$PY" - "$K" <<'EOF'
import pathlib, re, sys
k = pathlib.Path(sys.argv[1])
for fn, macro, var in (("heads.cc", "HEADS_MR", "HMR"), ("proj.cc", "PROJ_MR", "PMR")):
    p = k / fn
    pat = re.compile(rf"^([ \t]*)(constexpr int {var} = )6, ", re.MULTILINE)
    txt = p.read_text()
    new, count = pat.subn(rf"#ifndef {macro}\n#define {macro} 6\n#endif\n\1\g<2>{macro}, ", txt, count=1)
    assert count == 1, f"tile patch no longer applies to {fn}"
    p.write_text(new)
EOF
SRC=("$HERE/engine.cc" "$K/attn.cc" "$K/attn_none.cc" "$K/terms.cc" "$K/rows.cc" "$K/post.cc" "$K/proj.cc" "$K/heads.cc" "$K/serial.cc")

# ---- the XLA FFI headers (jaxlib's) -----------------------------------------------------------------
INC=${FFI_INCLUDE:-$("$PY" -c "import jax.ffi; print(jax.ffi.include_dir())")}
W32="$B/ffi_include_wasm32"
rm -rf "$W32" && mkdir -p "$W32" && cp -r "$INC/xla" "$W32/"
"$PY" - "$W32/xla/ffi/api/ffi.h" <<'EOF'
import pathlib, sys
p = pathlib.Path(sys.argv[1])
txt = p.read_text()
txt = txt.replace("static_assert(alignof(std::max_align_t) >= 8 && sizeof(Waiter*) == 8);",
                  "static_assert(alignof(std::max_align_t) >= 8);")
txt = txt.replace("static_assert(sizeof(uintptr_t) == sizeof(int64_t));", "")
p.write_text(txt)
EOF

COMMON=(-O3 -std=c++17 -DNDEBUG -fno-exceptions -fno-rtti -fno-math-errno -fno-trapping-math -Wno-unknown-pragmas -Wno-psabi -fopenmp-simd
  "-ffile-prefix-map=$B/=" "-ffile-prefix-map=$HERE/=browser-engine/" "-ffile-prefix-map=${EMSDK:-/emsdk}/=emsdk/")
WEB_MATH=(-fno-signed-zeros -freciprocal-math)
widths() { case $1 in sm) echo -DVF=128 -DVNH=4 -DVM=24 -DVSH=32;; l) echo -DVF=256 -DVNH=8 -DVM=48 -DVSH=64;; esac; }
init_mem() { case $1 in sm) echo "32MB";; l) echo "64MB";; esac; }
TILE=(-DPOST_MR=2 -DHEADS_MR=2 -DPROJ_MR=2)
EMXX="${EMSDK:-}/upstream/emscripten/em++"
EXPORTS='["_malloc","_free","_so3lr_model_load","_so3lr_model_free","_so3lr_model_info","_so3lr_system","_so3lr_system_free","_so3lr_evaluate","_so3lr_system_info","_so3lr_error"]'
pids=()
for v in sm l; do
  read -r -a WFLAGS <<< "$(widths "$v")"
  case $WHAT in web|all)
    "$EMXX" "${COMMON[@]}" "${WEB_MATH[@]}" -flto "${WFLAGS[@]}" "${TILE[@]}" -DSO3LR_FLOAT32_ONLY -I"$W32" -msimd128 "${SRC[@]}" -o "$B/so3lr-engine-$v.mjs" \
      -sMODULARIZE=1 -sEXPORT_ES6=1 -sENVIRONMENT=web,worker,node -sALLOW_MEMORY_GROWTH=1 -sINITIAL_MEMORY="$(init_mem "$v")" -sMAXIMUM_MEMORY=4GB \
      -sSTACK_SIZE=8MB -sFILESYSTEM=0 -sEXPORTED_FUNCTIONS="$EXPORTS" \
      -sEXPORTED_RUNTIME_METHODS='["HEAPU8","HEAP32","HEAPF64","UTF8ToString"]' >"$B/log_web_$v.txt" 2>&1 & pids+=($!);;
  esac
  case $WHAT in check|all)
    "$EMXX" "${COMMON[@]}" "${WFLAGS[@]}" "${TILE[@]}" -I"$W32" -msimd128 "${SRC[@]}" "$HERE/check.cc" -o "$B/check-$v.js" \
      -sNODERAWFS=1 -sALLOW_MEMORY_GROWTH=1 -sMAXIMUM_MEMORY=4GB -sSTACK_SIZE=8MB -sENVIRONMENT=node \
      >"$B/log_check_$v.txt" 2>&1 & pids+=($!);;
  esac
  case $WHAT in check-f32|all)
    "$EMXX" "${COMMON[@]}" "${WEB_MATH[@]}" "${WFLAGS[@]}" "${TILE[@]}" -DSO3LR_FLOAT32_ONLY -I"$W32" -msimd128 "${SRC[@]}" "$HERE/check.cc" -o "$B/check-f32-$v.js" \
      -sNODERAWFS=1 -sALLOW_MEMORY_GROWTH=1 -sMAXIMUM_MEMORY=4GB -sSTACK_SIZE=8MB -sENVIRONMENT=node \
      >"$B/log_check_f32_$v.txt" 2>&1 & pids+=($!);;
  esac
  case $WHAT in native|all)
    g++ "${COMMON[@]}" "${WFLAGS[@]}" -I"$INC" -march=native "${SRC[@]}" "$HERE/check.cc" -o "$B/check-$v-native" \
      >"$B/log_native_$v.txt" 2>&1 & pids+=($!)
    g++ "${COMMON[@]}" "${WFLAGS[@]}" -I"$INC" -march=native -mno-avx -mno-avx2 -mno-fma "${SRC[@]}" "$HERE/check.cc" \
      -o "$B/check-$v-generic" >"$B/log_generic_$v.txt" 2>&1 & pids+=($!);;
  esac
done
status=0
if [ "${#pids[@]}" -gt 0 ]; then
  for p in "${pids[@]}"; do wait "$p" || status=1; done
fi
for f in "$B"/log_*.txt; do
  if [ -f "$f" ] && [ -s "$f" ]; then
    if [ "$status" -ne 0 ] || grep -qiE "error" "$f"; then echo "== $f"; head -40 "$f"; fi
  fi
done
if [ "$status" -eq 0 ]; then
  case $WHAT in web|all)
    for v in sm l; do cp "$B/so3lr-engine-$v.mjs" "$B/so3lr-engine-$v.wasm" "$GUI/web/browser-engine/"; done;;
  esac
fi
ls -la "$B" | grep -E "check-|so3lr-engine" || true
exit $status
