"""Reference energies and forces for the browser engine's checks, from the so3lr CPU engine
(so3lr.flash.cpu.CpuSO3LR, C++ kernels, one thread) at the commit the kernels come from.

    python reference.py <gui checkout> <out.txt> [s,m,l] [float64|float32|mixed]

Cases: the GUI's library structures (2-256 atoms) for each model, some perturbed by 0.03 A,
charged and open-shell variants, the smallest systems, and a compressed geometry that widens
the neighbour rows of a system made for the uncompressed one ("then" cases follow the case
before them in the same engine system). float64: the engine's float64 model and positions;
float32: float32 model and positions; mixed: float32 model, float64 positions.

Output, one block per case:
    case <name> <model> <precision> <n> <charge> <unpaired electrons> <then: 0|1>
    <atomic numbers>
    <positions, 3n>
    <energy> <forces, 3n>
"""
import json
import os
import sys

os.environ.setdefault("JAX_PLATFORMS", "cpu")
os.environ.setdefault("SO3LR_CPU_THREADS", "1")
gui, out = sys.argv[1:3]
models = sys.argv[3].replace(":", ",").split(",") if len(sys.argv) > 3 else ["s", "m", "l"]
precision = sys.argv[4] if len(sys.argv) > 4 else "float64"
import jax  # noqa: E402

jax.config.update("jax_enable_x64", precision != "float32")
import numpy as np  # noqa: E402

from so3lr.flash.cpu import CpuSO3LR  # noqa: E402
from so3lr.flash.loader import load_params  # noqa: E402

SYMBOLS = ["X", "H", "He", "Li", "Be", "B", "C", "N", "O", "F", "Ne", "Na", "Mg", "Al", "Si", "P", "S", "Cl", "Ar",
           "K", "Ca", "Sc", "Ti", "V", "Cr", "Mn", "Fe", "Co", "Ni", "Cu", "Zn", "Ga", "Ge", "As", "Se", "Br", "Kr",
           "Rb", "Sr", "Y", "Zr", "Nb", "Mo", "Tc", "Ru", "Rh", "Pd", "Ag", "Cd", "In", "Sn", "Sb", "Te", "I", "Xe"]


def library(web):
    core = json.load(open(os.path.join(web, "molecules.json")))
    cat = json.load(open(os.path.join(web, "paper-catalog.json")))
    for s in core + cat:
        st = dict(s)
        if s.get("structure_file"):
            st.update(json.load(open(os.path.join(web, s["structure_file"]))))
        if not st.get("elements") or st.get("cell") or not 2 <= len(st["elements"]) <= 256:
            continue
        yield s["id"], np.array([SYMBOLS.index(e) for e in st["elements"]]), float(st.get("charge") or 0), \
            np.asarray(st["coordinates"], np.float64)


def cases(model):
    rng = np.random.default_rng(7)
    lib = list(library(os.path.join(gui, "web")))
    for name, z, q, R in lib:
        yield name, z, q, 0.0, R, False
    for name, z, q, R in lib[:6]:
        yield name + "+0.03", z, q, 0.0, R + rng.normal(0, 0.03, R.shape), False
    water = np.array([[0, 0, 0.1173], [0, 0.7572, -0.4692], [0, -0.7572, -0.4692]])
    yield "water", np.array([8, 1, 1]), 0.0, 0.0, water, False
    yield "water-triplet-cation", np.array([8, 1, 1]), 1.0, 2.0, water, False
    yield "h2", np.array([1, 1]), 0.0, 0.0, np.array([[0, 0, 0], [0, 0, 0.74]]), False
    yield "oh-anion", np.array([8, 1]), -1.0, 0.0, np.array([[0, 0, 0], [0, 0, 0.97]]), False
    yield "ch3-radical", np.array([6, 1, 1, 1]), 0.0, 1.0, np.array(
        [[0, 0, 0], [1.08, 0, 0], [-0.54, 0.935, 0], [-0.54, -0.935, 0]]), False
    by = {name: (z, q, R) for name, z, q, R in lib}
    z, q, R = by["ala15_folded"]
    yield "ala15_folded", z, q, 0.0, R, False
    yield "ala15_folded-compressed", z, q, 0.0, 0.9 * R, True    # rows widen in the same system
    z, q, R = by["paper-test-ion"] if "paper-test-ion" in by else by["ala4"]
    yield "ion-charge+1", z, q + 1.0, 0.0, R, False
    yield "ion-spin2", z, q, 2.0, R, False


def main():
    prec = "float64" if precision == "float64" else "float32"
    pdt = np.float32 if precision == "float32" else np.float64
    with open(out, "w") as f:
        for key in models:
            params, statics = load_params(f"so3lr-tauri-{key}", precision=prec, lr_cutoff=100.0)
            eng = None
            for name, z, q, spin, R, then in cases(key):
                if not then:
                    eng = CpuSO3LR(params, statics, z, None, total_charge=q, total_spin=spin, kernels="cpp",
                                   position_dtype=pdt)
                    assert eng.kernels == "cpp"
                e, F = eng.energy_forces(np.asarray(R, pdt).astype(np.float64))
                f.write(f"case {name} {key} {precision} {len(z)} {q:g} {spin:g} {int(then)}\n")
                f.write(" ".join(str(int(v)) for v in z) + "\n")
                f.write(" ".join(repr(float(v)) for v in np.asarray(R, pdt).astype(np.float64).ravel()) + "\n")
                f.write(repr(float(e)) + " " + " ".join(repr(float(v)) for v in np.asarray(F).ravel()) + "\n")
                print(key, name, len(z), f"E {float(e):.9f}", f"K {eng.K['sr']}", flush=True)


main()
