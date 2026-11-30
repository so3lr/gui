# The browser CPU engine

`web/kernel-force.mjs` computes SO3LR energies and forces in the browser with the C++ kernels of so3lr's CPU engine (`so3lr/flash/cpp`), compiled to WebAssembly with SIMD and one thread. `engine.cc` replaces the Python half of that engine (`so3lr/flash/cpu.py`): it fills each kernel's XLA FFI call frame and calls the kernels in the order of JAX's `value_and_grad`, with no JAX or XLA at run time. It builds the tables CpuSO3LR builds in Python from the model's weights when they load: the radial filters' cubic Hermite tables, the long-range electrostatic table and the dense layers' panels per model, and per molecule the embedding per element, layer 0's element-pair tables and the heads' per-element table. The neighbour rows widen when an atom gains partners. Charge and multiplicity are inputs. The engine takes isolated molecules (no periodic cells) and runs the float32 model in the browser.

`web/browser-force.mjs` uses these kernels by default and keeps the IREE kernels (`browser-build/`) as the alternative: `createForceEvaluator(model, species, charge, {engine: 'iree'})`, or `?engine=iree` on the page. The IREE kernels also serve when the CPU kernels fail to load. Each result names the engine that computed it, and saved trajectories record it as `force_backend`.

## Rebuilding

The kernels come from a so3lr checkout at the commit in `KERNELS_COMMIT`; `build.sh` checks them against `KERNELS.sha256` and patches two register-tile constants into macros. The XLA FFI headers come from jaxlib 0.10.1 (`jax.ffi.include_dir()`). Install Emscripten 4.0.21 as in `browser-build/README.md`, then run:

```sh
SO3LR=/path/to/so3lr EMSDK=/path/to/emsdk PYTHON=/path/to/python-with-jaxlib browser-engine/build.sh web
```

This writes `web/browser-engine/so3lr-engine-sm.{mjs,wasm}` (Tauri S and M share one width) and `so3lr-engine-l.{mjs,wasm}`. Write the weights with so3lr at the same commit importable:

```sh
python browser-engine/export_weights.py so3lr-tauri-m web/browser-engine/so3lr-tauri-m.bin --tables float32
gzip -9 web/browser-engine/so3lr-tauri-m.bin
```

## Checks

`reference.py` writes energies and forces from so3lr's CPU engine (`CpuSO3LR`, C++ kernels, one thread) for the library structures, perturbed and compressed geometries, charged and open-shell variants and two-atom systems, in float64, float32 or mixed precision. `build.sh check` and `build.sh native` build `check.cc`, which compares the engine against those files as WebAssembly in Node and natively. Use weights written with float64 tables (the default) for the float64 comparison. The float64 engine agrees with CpuSO3LR to 1.3e-12 eV and 9e-12 eV/Å for S, M and L. `test_browser.cjs` checks both engines against `test_data/browser_forces.json`.

`benchmarks/engine-speed.mjs` (Node) and `benchmarks/engine-speed.cjs` (headless Chromium) time both engines on the library molecules. `benchmarks/first-forces.mjs` times a run's first forces in a fresh Node process and a second run in the same process.
