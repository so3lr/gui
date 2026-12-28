# The browser force engines

`web/kernel-force.mjs` computes SO3LR energies and forces in the browser with the C++ kernels of so3lr's CPU engine (`so3lr/flash/cpp`), compiled to WebAssembly with SIMD and one thread. `engine.cc` replaces the Python half of that engine (`so3lr/flash/cpu.py`): it fills each kernel's XLA FFI call frame and calls the kernels in the order of JAX's `value_and_grad`, with no JAX or XLA at run time. It builds the tables CpuSO3LR builds in Python from the model's weights when they load: the radial filters' cubic Hermite tables, the long-range electrostatic table and the dense layers' panels per model, and per molecule the embedding per element, layer 0's element-pair tables and the heads' per-element table. The neighbour rows widen when an atom gains partners. Charge and multiplicity are inputs. The engine takes isolated molecules (no periodic cells) and runs the float32 model in the browser.

`web/browser-force.mjs` uses the WebGPU engine (below) where it can run and falls back to these CPU kernels otherwise: `createForceEvaluator(model, species, charge, {engine: 'kernels'})` or `?engine=kernels` on the page forces the CPU kernels. Each result names the engine that computed it, and saved trajectories record it as `force_backend`.

## Rebuilding

The kernels come from a so3lr checkout at the commit in `KERNELS_COMMIT`; `build.sh` checks them against `KERNELS.sha256` and compiles the WebAssembly builds with `-DPOST_MR=2`. The XLA FFI headers come from jaxlib 0.10.1 (`jax.ffi.include_dir()`). Install Emscripten 4.0.21 (`git clone https://github.com/emscripten-core/emsdk.git && cd emsdk && ./emsdk install 4.0.21 && ./emsdk activate 4.0.21`), then run:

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

`web/webgpu-force.mjs` computes Tauri S, M and L energies and forces on the GPU, forward and backward, from the same weights files; the WGSL compute kernels are in `web/webgpu-kernels.mjs`, whose comments describe each one. The kernels take each model's widths when they compile: S and M have 128 features in four heads of 32, L 256 in eight. Atoms, neighbours and pairs are run-time sizes, so a model's pipelines compile once.

**An evaluation** is one submission and one read of four numbers per atom, whose energies JavaScript sums in float64. Positions go to the GPU as two float32s each (a high and a low part about the centroid). From 64 atoms, the atoms are ordered so that near ones stand together. The kernels are, in order:

- *Rows and pairs.* An atom's neighbours are sought only in the sets of 32 atoms whose bounding box is within reach. Each pair within the cutoff is then taken once, for both its directions: its geometry, harmonics and short-range repulsion.
- *Attention.* `pairFwd` makes a pair's two filters and the scores of both directions, and `pairBwd` their cotangents. The filters stay in memory between the two (512 bytes per pair and layer with M). The spherical filters' hidden units that training has left without effect are taken out when the model loads.
- *Post blocks.* `postFwd` sums the messages over an atom's row, then runs the post block and the next layer's projections, or the heads. `postBwd` takes the same way back. In large systems the sums over the rows backward are a kernel of their own (`rowBwd`).
- *Layer 0.* Its equivariant features are zero, so its scores depend on a pair only through the two elements and the distance. JavaScript tabulates them once per system, for up to 16 elements; with more, layer 0 runs as the other layers do.
- *Long range.* Electrostatics over every pair within 100 Å and dispersion (in free space with half precision, faded out between 17 and 20 Å) are taken by blocks of atoms, each pair once from 768 atoms. In a periodic cell the real-space sums run to 12 Å or, where longer, half the cell's narrowest width (dispersion to 12 Å), over every image within reach, and a sum over k-vectors completes the charges.

`createWebGPUEvaluator` picks the tile sizes by atoms times features. In a small system a dispatch lasts as long as one workgroup, so an atom or pair is spread over more threads there; in a large one a workgroup takes four atoms or eight pairs, which share one read of the weights.

**Half precision.** Where the device has `shader-f16`, weights, features and what a pair keeps are stored as f16, and so are the sums over the filters' hidden units; other arithmetic is float32. A dense layer's inputs share signs, so rounding errors in its weights would shift every atom's energy alike. When the model loads, a few weights per output, those nearest to a tie, are therefore rounded the other way until each output's errors cancel, and biases are stored as two f16 numbers.

**MD and relaxation.** `evaluate.md` runs whole BAOAB Langevin runs on the GPU, with a barostat if asked for, and `evaluate.optimize` whole L-BFGS relaxations (20 corrections, both loops on the pairs' coefficients). A submission holds many steps, about 28 ms of them with a live preview and 50 ms without (24 and 40 ms in a relaxation), and two are in flight; only the frames kept come back. The rows are 0.8 Å wider than the cutoff and are made again when an atom has moved too far. When a row outgrows its width, nothing moves from that step on; the run widens the rows and takes the same steps again. The noise is a hash of seed, step, atom and axis, so a run does not depend on how its steps are submitted.

**The radial filters' tables** (512 intervals with half precision, 1,024 without) are made in JavaScript in float64 when the model loads, since rounding from node to node in float32 would show in the forces. An interval holds the parabola through its two nodes with the mean of their second differences. Layer 0's scores by element pair are cubics over the same intervals, each through the four nodes around it.

**Subgroups.** The kernels write their sums over threads in a small notation (`SUM1x8(q: vec4f);`), and `forDevice` turns it into WGSL. Where the device has subgroups of 32 laid out as consecutive invocations (in workgroups of 32 to 256 threads; checked when the device opens), these are subgroup operations. Elsewhere, as in Safari, the threads leave their values in workgroup memory and add up what the others left, and loops of known length are unrolled. `&subgroups=0` on the check page runs these kernels on any device.

**Requirements.** The engine needs a hardware adapter, ten storage buffers per shader stage and workgroup memory: 16 KB, or 24 KB without `shader-f16`, and 6 KB more without subgroups. If they are missing, if the device is lost, or if the GPU refuses any work (out of memory, for instance), it throws, and `browser-force.mjs` goes on with the CPU kernels, or stops above 256 atoms or with a cell.

### Accuracy

`webgpu_reference.py` writes float64 references from `CpuSO3LR` for 25 cases: the library structures, perturbed and compressed geometries, charged and open-shell molecules, an isolated atom, fragments 40–120 Å apart, and 486 atoms; for some cases also every intermediate. Its third argument names the model, and plain XYZ files (the fifth) take the place of its cases. `web/webgpu-check.html?ref=<json>` compares the engine with them; `&f16=0` runs it in float32, `&stages=1` compares the intermediates too (in float32), `&pairs=0` without layer 0's tables, and `&fd=1` adds finite differences of the energy.

| | S | M | L |
|---|---|---|---|
| Float32: largest force error (meV/Å) | 0.33 | 0.26 | 0.37 |
| Float32: largest energy error (meV) | 0.03 | 0.11 | 0.07 |
| Half precision: rms force error (meV/Å) | 2.1 | 1.7 | 1.2 |
| Half precision: largest force error (meV/Å) | 12 | 18 | 10 |
| Half precision: mean energy error (meV/atom) | 0.20 | 0.14 | 0.11 |

Without friction or noise at 0.5 fs, Ala15 (162 atoms, M, half precision) drifts by less than 0.02 meV per atom and ps. At 300 K and 1 fs, two 500 ps runs average 299.6 and 300.0 K with spreads of 18.8 and 20.2 K (19.3 K expected).

`FORCE_ENGINES=webgpu node test_browser.cjs` compares S, M and L in float32 with `test_data/browser_forces.json` in a browser with a GPU.

### Speed

Milliseconds per MD step on a laptop GPU in Chrome; timings vary by about 20% between sessions:

| Atoms | S | M | L |
|---|---|---|---|
| 21 | 0.07 | 0.10 | 0.18 |
| 162 | 0.14 | 0.22 | 0.51 |
| 525 | 0.34 | 0.52 | 1.5 |
| 3,000 | 1.8 | 2.9 | 9.3 |
| 3,000, periodic | 2.1 | 3.4 | 10 |
| 9,450 | 6.6 | 10 | 28 |

WebKit, Safari’s engine, has no subgroups and takes 1.2–1.8 times as long on the same laptop. A relaxation step takes about 5–15% longer than an MD step. The first forces come 0.3–0.4 s after a page has the weights, most of it for compiling the kernels.

The workbench takes structures of 257–10,000 atoms, and periodic cells, when this engine can run: a worker opens the GPU when such a structure loads, and a run stops if another engine would serve it. A run keeps at most a million recorded atom positions (about 100 frames at 10,000 atoms). Python jobs and the local service keep 2–256 atoms. Above 256 atoms the viewer draws atoms without shadows, whose blur takes GPU time from the run. Above 2,500 atoms it offers points and, for proteins, the cartoon.
