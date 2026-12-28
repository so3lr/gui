"""float64 references for the WebGPU engine's checks (webgpu-check.html), from so3lr's CPU engine
(CpuSO3LR, its jnp path) through the engine's own methods.

    python webgpu_reference.py <gui web dir> <out.json> [model=m] [stages=ids] [a.xyz,b.xyz]

Plain XYZ files add cases (their names; charge=q in the comment line). Every case: energy and forces. Cases named in ``stages`` also carry each stage's values and the
energy's cotangent at each: per layer the post block's input (x1, ev1: x_in + messages) and output
(x, ev), the heads' outputs (raw charges, charges, Hirshfeld and C6 ratios) and the per-atom
embedding x0. The cotangents come from zero perturbations added at each stage (their gradient is
dE/d(stage)), on a copy of CpuSO3LR._energy (checked against the engine's own energy and forces).
Layer 0 runs through the engine's element-pair tables (_attend0); the WebGPU engine runs it
through the generic attention with ev = 0, and the case records how far apart the two are.
"""
import json
import os
import sys

os.environ.setdefault("JAX_PLATFORMS", "cpu")
import jax  # noqa: E402

jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp  # noqa: E402
import numpy as np  # noqa: E402

from so3lr.flash.cpu import CpuSO3LR  # noqa: E402
from so3lr.flash.loader import load_params  # noqa: E402

SYMBOLS = ["X", "H", "He", "Li", "Be", "B", "C", "N", "O", "F", "Ne", "Na", "Mg", "Al", "Si", "P", "S", "Cl", "Ar",
           "K", "Ca", "Sc", "Ti", "V", "Cr", "Mn", "Fe", "Co", "Ni", "Cu", "Zn", "Ga", "Ge", "As", "Se", "Br", "Kr",
           "Rb", "Sr", "Y", "Zr", "Nb", "Mo", "Tc", "Ru", "Rh", "Pd", "Ag", "Cd", "In", "Sn", "Sb", "Te", "I", "Xe",
           "Cs", "Ba", "La", "Ce", "Pr", "Nd", "Pm", "Sm", "Eu", "Gd", "Tb", "Dy", "Ho", "Er", "Tm", "Yb", "Lu", "Hf",
           "Ta", "W", "Re", "Os", "Ir", "Pt", "Au", "Hg", "Tl", "Pb", "Bi", "Po", "At", "Rn"]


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


def cases(web):
    rng = np.random.default_rng(7)
    lib = list(library(web))
    for name, z, q, R in lib:
        yield name, z, q, 0.0, R
    for name, z, q, R in lib[:6]:
        yield name + "+0.03", z, q, 0.0, R + rng.normal(0, 0.03, R.shape)
    water = np.array([[0, 0, 0.1173], [0, 0.7572, -0.4692], [0, -0.7572, -0.4692]])
    yield "water", np.array([8, 1, 1]), 0.0, 0.0, water
    yield "water-triplet-cation", np.array([8, 1, 1]), 1.0, 2.0, water
    yield "h2", np.array([1, 1]), 0.0, 0.0, np.array([[0, 0, 0], [0, 0, 0.74]])
    yield "oh-anion", np.array([8, 1]), -1.0, 0.0, np.array([[0, 0, 0], [0, 0, 0.97]])
    yield "ch3-radical", np.array([6, 1, 1, 1]), 0.0, 1.0, np.array(
        [[0, 0, 0], [1.08, 0, 0], [-0.54, 0.935, 0], [-0.54, -0.935, 0]])
    # an atom with no partner within the cutoff
    yield "water+far-h", np.array([8, 1, 1, 1]), 0.0, 1.0, np.vstack([water, [[0, 0, 7.0]]])
    by = {name: (z, q, R) for name, z, q, R in lib}
    z, q, R = by["ala15_folded"]
    yield "ala15_folded-compressed", z, q, 0.0, 0.9 * R
    # the long range's far branches: pairs past the electrostatic table (40, 70 A), in the dispersion's
    # switch (99 A) and past the cutoff (107, 121 A); at PDB-like coordinates (far from the origin)
    far = np.vstack([water, [[40, 0, 0]], [[0, 99, 0]], water + [0, 0, 70]]) + [150.0, 120.0, -90.0]
    yield "far-fragments", np.array([8, 1, 1, 11, 17, 8, 1, 1]), 0.0, 0.0, far
    # more than 256 atoms: three copies of Ala15, 35 A apart
    yield "ala15x3", np.tile(z, 3), 3 * q, 0.0, np.vstack([R, R + [35.0, 0, 0], R + [0, 35.0, 0]])


def xyz_cases(paths):
    for path in paths:
        rows = open(path).read().split("\n")
        n = int(rows[0])
        comment = rows[1].split()
        charge = next((float(w.split("=")[1]) for w in comment if w.startswith("charge=")), 0.0)
        atoms = [r.split() for r in rows[2:2 + n]]
        yield os.path.splitext(os.path.basename(path))[0], np.array([SYMBOLS.index(a[0]) for a in atoms]), charge, \
            0.0, np.array([[float(v) for v in a[1:4]] for a in atoms])


def flat(a):
    return [float(f"{v:.12g}") for v in np.asarray(a, np.float64).ravel()]


def run_case(params, statics, name, z, q, spin, R, stages):
    eng = CpuSO3LR(params, statics, z, None, total_charge=q, total_spin=spin, kernels="jax")
    m = eng.m
    n, F, M, L = eng.n, eng.m.F, eng.m.M, statics["num_layers"]
    sr, lr = eng.rows(R, None)
    Rj = jnp.asarray(R)
    nbr = sr[0]
    e_ref, F_ref, _ = eng._evaluate(R, None, False)
    out = dict(name=name, n=int(n), charge=q, spin=spin, z=[int(v) for v in z], R=flat(R),
               energy=float(e_ref), forces=flat(F_ref), K=int(nbr.shape[1]))
    if not stages:
        return out

    zeros = dict(dx1=jnp.zeros((L, n, F)), dev1=jnp.zeros((L, n, M)), dx=jnp.zeros((L, n, F)),
                 dev=jnp.zeros((L, n, M)), draw=jnp.zeros(n), dq=jnp.zeros(n), da0=jnp.zeros(n), dc6=jnp.zeros(n))

    def energy(R_, dl):                      # CpuSO3LR._energy (free space, no strain) + perturbations
        d, r, ok = eng._geometry(R_, sr[0], sr[1], None, eng.rc)
        x, ev = None, jnp.zeros((n, M))
        keep = {}
        for li in range(L):
            x1, ev1 = eng._attend0(d, r, ok, nbr) if li == 0 else eng._attend(li, x, ev, d, r, ok, nbr)
            x1, ev1 = x1 + dl["dx1"][li], ev1 + dl["dev1"][li]
            x, ev = m._post(li, x1, ev1)
            x, ev = x + dl["dx"][li], ev + dl["dev"][li]
            keep[li] = (x1, ev1, x, ev)
        e_loc, raw_q, a0, c6 = m._heads(x, eng.z)
        raw_q, a0, c6 = raw_q + dl["draw"], a0 + dl["da0"], c6 + dl["dc6"]
        qq = m._equilibrated(raw_q) + dl["dq"]
        _, rl, okl = eng._geometry(R_, *lr, None, eng.rc_lr)
        e_lr = eng._long_range(rl, okl, lr[0], qq, a0, c6)
        e_rep = eng._repulsion(r, ok, nbr)
        e = e_loc.sum() + e_rep + e_lr
        return e, dict(keep=keep, e_loc=e_loc, raw_q=raw_q, q=qq, a0=a0, c6=c6, e_lr=e_lr, e_rep=e_rep)

    (e, aux), (gR, gd) = jax.value_and_grad(energy, argnums=(0, 1), has_aux=True)(Rj, zeros)
    out["mirror"] = dict(dE=float(abs(e - e_ref)), dF=float(jnp.abs(-gR - F_ref).max()))
    out["parts"] = dict(e_loc=float(aux["e_loc"].sum()), e_rep=float(aux["e_rep"]), e_lr=float(aux["e_lr"]))
    out["x0"] = flat(m.x0_table[eng.elem])
    out["layers"] = [dict(x1=flat(aux["keep"][li][0]), ev1=flat(aux["keep"][li][1]), x=flat(aux["keep"][li][2]),
                          ev=flat(aux["keep"][li][3]), gx1=flat(gd["dx1"][li]), gev1=flat(gd["dev1"][li]),
                          gx=flat(gd["dx"][li]), gev=flat(gd["dev"][li])) for li in range(L)]
    out["heads"] = dict(e_loc=flat(aux["e_loc"]), raw_q=flat(aux["raw_q"]), q=flat(aux["q"]), a0=flat(aux["a0"]),
                        c6=flat(aux["c6"]), graw_q=flat(gd["draw"]), gq=flat(gd["dq"]), ga0=flat(gd["da0"]),
                        gc6=flat(gd["dc6"]))
    # layer 0 by the generic attention (ev = 0, x = x0) against the element-pair tables
    d, r, ok = eng._geometry(Rj, sr[0], sr[1], None, eng.rc)
    a1, b1 = eng._attend0(d, r, ok, nbr)
    a2, b2 = eng._attend(0, None, jnp.zeros((n, M)), d, r, ok, nbr)
    out["l0_generic_vs_tables"] = dict(x1=float(jnp.abs(a1 - a2).max()), ev1=float(jnp.abs(b1 - b2).max()))
    return out


def main():
    web, path = sys.argv[1:3]
    model = sys.argv[3] if len(sys.argv) > 3 else "m"
    stages = set(sys.argv[4].split(",")) if len(sys.argv) > 4 else {"h2", "water-triplet-cation", "paper-test-ion",
                                                                     "aspirin", "ala15_folded", "water+far-h"}
    params, statics = load_params(f"so3lr-tauri-{model}", precision="float64", lr_cutoff=100.0)
    res = []
    extra = sys.argv[5].split(",") if len(sys.argv) > 5 else []
    for name, z, q, spin, R in (xyz_cases(extra) if extra else cases(web)):
        o = run_case(params, statics, name, z, q, spin, R, name in stages)
        o["model"] = model
        res.append(o)
        extra = f" mirror {o['mirror']} l0 {o['l0_generic_vs_tables']}" if "mirror" in o else ""
        print(name, o["n"], f"K {o['K']}", f"E {o['energy']:.9f}" + extra, flush=True)
    with open(path, "w") as f:
        json.dump(dict(model=model, cases=res), f)


main()
