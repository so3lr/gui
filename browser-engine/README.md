# The browser force engines

`web/kernel-force.mjs` computes SO3LR energies and forces in the browser with the C++ kernels of so3lr's CPU engine (`so3lr/flash/cpp`), compiled to WebAssembly with SIMD and one thread. `engine.cc` replaces the Python half of that engine (`so3lr/flash/cpu.py`): it fills each kernel's XLA FFI call frame and calls the kernels in the order of JAX's `value_and_grad`, with no JAX or XLA at run time. It builds the tables CpuSO3LR builds in Python from the model's weights when they load: the radial filters' cubic Hermite tables, the long-range electrostatic table and the dense layers' panels per model, and per molecule the embedding per element, layer 0's element-pair tables and the heads' per-element table. The neighbour rows widen when an atom gains partners. Charge and multiplicity are inputs. The engine takes isolated molecules (no periodic cells) and runs the float32 model in the browser.

`web/browser-force.mjs` uses the WebGPU engine (below) where it can run, these kernels otherwise, and keeps the IREE kernels (`browser-build/`) as the alternative: `createForceEvaluator(model, species, charge, {engine: 'kernels'})` or `{engine: 'iree'}`, or `?engine=kernels` or `?engine=iree` on the page. Each engine serves when the one before it cannot load. Each result names the engine that computed it, and saved trajectories record it as `force_backend`.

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

## The WebGPU engine (Tauri S, M and L)

`web/webgpu-force.mjs` computes Tauri S, M and L energies and forces on the GPU with WGSL compute kernels (`web/webgpu-kernels.mjs`), forward and backward, from the same weights files. The kernels take each model's widths when they compile: S and M have 128 features in four heads of 32, L 256 in eight, and the attention takes its partners in blocks of eight slots (four for L), so that one subgroup holds a block's slots and heads. They run the attention layers (two for S, three for M and L; layer 0 through the general attention, its input per element), the projections with their per-head RMS normalization, the post blocks, the heads, the charge equilibration and the long range: electrostatics and dispersion over every pair within the 100 Å cutoff, in float32. JavaScript builds the neighbour rows and the pair geometry and short-range repulsion in float64, and assembles the energy and forces from the per-pair cotangents the backward leaves. One submission and one read per evaluation. The pipelines compile once per model; atoms and neighbour-row width are run-time sizes.

The radial filters' tables are built on the GPU when the model loads, in double-float arithmetic (two float32s per value): the Hermite derivative divides the difference of neighbouring nodes by their spacing, so float32 rounding from node to node would show in the forces. Shader compilers may reassociate float arithmetic, which would cancel the error terms, so every step passes through an opaque identity (an XOR with a run-time zero). The engine checks 16 nodes per filter against float64 and builds the tables in JavaScript (about 0.6 s) if they differ.

The engine needs WebGPU with subgroups of 32 laid out as consecutive invocations, ten storage buffers per shader stage and 24 KB of workgroup memory; it checks these when the device opens and throws otherwise, and `browser-force.mjs` falls back to the CPU kernels. It also falls back when the GPU fails mid-run (a lost device).

`webgpu_reference.py` writes float64 references from so3lr's CPU engine (`CpuSO3LR`): energies and forces for the library structures, perturbed and compressed geometries, charged and open-shell molecules, an isolated atom, fragments 40–120 Å apart at coordinates far from the origin (each branch of the long range) and 486 atoms, and for some cases every intermediate (per-layer features and their cotangents, the heads and theirs). Plain XYZ files add cases (the sixth argument). `web/webgpu-check.html?ref=<json>&stages=1` compares the engine with them. Over the 25 cases the engine agrees to 2.3e-5 eV and 1.6e-4 eV/Å with Tauri M (the CPU kernels in float32: 1.6e-4 eV and 2.8e-4 eV/Å), 3.9e-5 eV and 1.1e-4 eV/Å with S, and 5.1e-5 eV and 1.0e-4 eV/Å with L (the third argument of `webgpu_reference.py` names the model); with M, for crambin (642 atoms) to 8e-5 eV and 1.1e-4 eV/Å, and for 512 waters to 4.5e-5 eV and 6e-5 eV/Å; and to the float32 references in `test_data/browser_forces.json` within their margins. `FORCE_ENGINES=webgpu node test_browser.cjs` runs those in a browser with a GPU.

On a laptop GPU in Chrome, an evaluation takes 0.6 ms at 16 atoms, 2.1 ms at 162, 13 ms at 1,296 and 43 ms at 4,374 atoms: about even with the CPU kernels below 40 atoms, 4× faster at 162 and 11× at 4,374. Tauri S takes about 15% less than M at every size, and L about six times as long as M (14 ms at 162 atoms, where the CPU kernels take 34 ms, and 0.58 s at 8,100). Loading a model takes about 0.1 s after its download.

The workbench takes structures of 257–10,000 atoms when this engine can run: a worker opens the GPU when such a structure loads, and a run stops if another engine would serve it (the CPU kernels take about half a second per evaluation at 4,000 atoms). With M an evaluation takes 8 ms for crambin (642 atoms) and 92 ms at 9,882 atoms, so 1,000 MD steps of crambin take 8 s in the workbench; with L about 0.7 s per evaluation at 10,000 atoms. A run keeps at most a million recorded atom positions (about 100 frames at 10,000 atoms; 300 optimization steps at 9,882 atoms take 31 s and save a 58 MB trajectory). Python jobs and the local service keep 2–256 atoms. Above 256 atoms the viewer draws atoms without shadows, whose blur takes GPU time from the run (13 ms per crambin step with them). Above 2,500 atoms it offers points and, for proteins, the cartoon, which draws in about 25 ms at 9,882 atoms and costs crambin's MD no time.
