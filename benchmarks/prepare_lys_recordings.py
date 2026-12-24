"""Build the two 500 ps Ala15+Lys replays, one peptide each, from their gas-phase runs.

    python benchmarks/prepare_lys_recordings.py MD_DIR START_DIR

MD_DIR holds the 1 ns SO3LR-Tauri M runs (extended XYZ with momenta, 0.5 ps per frame) and
ala15lys_ss.npz (MDTraj DSSP per frame and residue); START_DIR the relaxed starts. Writes
web/ala15-lys-last.recording.gz (Ac-(Ala)15-LysH+, whose helix holds) and
web/ala15-lys-first.recording.gz (Ac-LysH+-(Ala)15, which unfolds), packed as recording_pack.py
describes, and the entries `ala15_lys_last` and `ala15_lys_first` in web/molecules.json. Each
recorded helix's axis points along y with the acetyl cap up and its Lys side chain toward +z; the
helix that holds is fitted onto its start in every frame, the one that unfolds onto the frame
before (heavy atoms, unweighted), so playback shows its motion without jumps from a poorly
defined fit. A new run of Ac-LysH+-(Ala)15 starts from ac_lys_ala15_bonded_relaxed.xyz in START_DIR: the
same helix with the lysine side chain turned until its ammonium is hydrogen-bonded to two backbone
oxygens, then relaxed, which turns the carbonyl of residue 4 out of the helix (no script here builds it). In the start
of the recorded run the ammonium touches no oxygen, and Tauri M then sometimes lets NH3 leave within
10 ps (2 of 8 runs; a second minimum at a C-N distance of 1.93 Å, behind about 0.2 eV).
benchmarks/prepare_polyala_trio.py puts both beside Ala15 for the opening recording.
"""
import json
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import recording_pack  # noqa: E402

RUNS = [
    {"id": "ala15_lys_last", "file": "ala15-lys-last.recording.gz", "traj": "ac_ala15_lys_2606_T300_r1_1ns.xyz",
     "start": "ac_ala15_lys_relaxed.xyz", "name": "Ac-(Ala)₁₅-LysH⁺", "plain": "Ac-(Ala)15-LysH+",
     "where": "C-terminus", "fit": "start"},
    {"id": "ala15_lys_first", "file": "ala15-lys-first.recording.gz", "traj": "ac_lys_ala15_2606_T300_r1_1ns.xyz",
     "start": "ac_lys_ala15_relaxed.xyz", "example": "ac_lys_ala15_bonded_relaxed.xyz",
     "held": ", its ammonium hydrogen-bonded to two backbone oxygens", "name": "Ac-LysH⁺-(Ala)₁₅", "plain": "Ac-LysH+-(Ala)15",
     "where": "N-terminus", "fit": "previous"},
]
MASS = {"H": 1.008, "C": 12.011, "N": 14.007, "O": 15.999}
KB = 8.617333262e-5
KEEP = [0] + [2 * k - 1 for k in range(1, 501)]  # 0.5 ps, then 1, 2, ..., 500 ps
TIMES = [500] + [1000 * k for k in range(1, 501)]


def read(path, momenta):
    el, xs, ps = None, [], []
    with open(path) as f:
        while True:
            head = f.readline()
            if not head.strip():
                break
            n = int(head)
            f.readline()
            rows = [f.readline().split() for _ in range(n)]
            el = [r[0] for r in rows]
            xs.append([[float(v) for v in r[1:4]] for r in rows])
            if momenta:
                ps.append([[float(v) for v in r[4:7]] for r in rows])
    return el, np.array(xs), (np.array(ps) if momenta else None)


def kabsch(p, q):
    """Rotation R and centres so that (p - pc) @ R.T + qc best fits q."""
    pc, qc = p.mean(0), q.mean(0)
    h = (p - pc).T @ (q - qc)
    u, _, vt = np.linalg.svd(h)
    d = np.sign(np.linalg.det(vt.T @ u.T))
    return vt.T @ np.diag([1, 1, d]) @ u.T, pc, qc


def bonded(el, x):
    cov = {"H": 0.31, "C": 0.76, "N": 0.71, "O": 0.66}
    r = np.array([cov[e] for e in el])
    d = np.linalg.norm(x[:, None] - x[None], axis=-1)
    return (d < 1.15 * (r[:, None] + r[None])) & ~np.eye(len(el), dtype=bool)


def place(el, x):
    """Rotate a start so the CA axis is y with the acetyl cap up and the Lys NZ toward +z, centred on its heavy atoms."""
    b = bonded(el, x)
    nb = lambda i: np.nonzero(b[i])[0]
    heavy = np.array([e != "H" for e in el])
    carbonyl = [i for i, e in enumerate(el) if e == "C" and b[i].sum() == 3 and any(el[j] == "O" and b[j].sum() == 1 for j in nb(i))]
    ca = [i for i, e in enumerate(el) if e == "C" and b[i].sum() == 4
          and sum(el[j] == "N" for j in nb(i)) == 1 and any(j in carbonyl for j in nb(i))]
    nz = [i for i, e in enumerate(el) if e == "N" and sum(el[j] == "H" for j in nb(i)) == 3]
    assert len(ca) == 16 and len(nz) == 1, (len(ca), nz)
    cap = [i for i, e in enumerate(el) if e == "C" and sum(el[j] == "H" for j in nb(i)) == 3
           and any(j in carbonyl and any(el[k] == "N" for k in nb(j)) and not any(k in ca for k in nb(j)) for j in nb(i))]
    assert len(cap) == 1, cap
    c = x[heavy].mean(0)
    _, _, vt = np.linalg.svd(x[ca] - x[ca].mean(0))
    y = vt[0] * np.sign((x[cap[0]] - c) @ vt[0])
    side = x[nz[0]] - c
    z = side - (side @ y) * y
    z /= np.linalg.norm(z)
    r = np.array([np.cross(y, z), y, z])  # rows: new x, y, z axes
    return (x - c) @ r.T, heavy


def build(run, md, starts):
    el, xs, ps = read(f"{md}/{run['traj']}", True)
    el0, x0, _ = read(f"{starts}/{run['start']}", False)
    assert el0 == el and len(xs) == 2000, (run["start"], len(xs))
    m = np.array([MASS[e] for e in el])
    ke = ((ps ** 2).sum(-1) @ (0.5 / m))[KEEP]
    placed, heavy = place(el, x0[0])
    fitted = []
    for x in xs[KEEP]:
        target = placed if run["fit"] == "start" or not fitted else fitted[-1]
        r, pc, _ = kabsch(x[heavy], target[heavy])
        fitted.append((x - pc) @ r.T + placed[heavy].mean(0))
    fitted = np.array(fitted)
    jumps = [np.degrees(np.arccos(np.clip((np.trace(kabsch(fitted[k][heavy], fitted[k + 1][heavy])[0]) - 1) / 2, -1, 1)))
             for k in range(len(fitted) - 1)]
    print(run["id"], "frame-to-frame fit rotation: median %.1f, max %.1f deg" % (np.median(jumps), np.max(jumps)))
    ss = np.load(f"{md}/ala15lys_ss.npz")[run["traj"] + "__dssp"][KEEP]
    ss = np.where(ss == " ", "C", ss)
    assert ss.shape == (len(KEEP), 16), ss.shape
    fractions = {code: [round(float((row == code).mean()), 4) for row in ss] for code in "HGTCBEIS"}

    n = len(el)
    temps = 2 * ke / (3 * n * KB)
    r3 = lambda a: [[round(float(v), 3) for v in p] for p in a]
    fit = ("fitted to its start" if run["fit"] == "start" else "fitted to the frame before") + " on its heavy atoms"
    result = {
        "frames": [r3(f) for f in fitted],
        "coordinates": r3(placed),
        "frame_steps": [t * 2 for t in TIMES],
        "times_fs": TIMES,
        "kinetic_energies": [round(float(v), 5) for v in ke],
        "temperatures": [round(float(v), 2) for v in temps],
        "model": "so3lr-tauri-m",
        "precision": "float32",
        "device": "gpu",
        "device_name": "Cluster GPU",
        "analysis": {"peptides": [{"label": run["name"], "method": "DSSP (MDTraj)", "residue_count": 16, "fractions": fractions}]},
        "md": {"ensemble": "NVT", "thermostat": "Nosé–Hoover chain", "engine": "jax", "integrator": "JAX-MD Nosé–Hoover chain",
               "steps": 1000000, "requested_steps": 1000000, "timestep": 0.5, "temperature": 300, "seed": 42,
               "chain_length": 3, "temperature_dof": 3 * n, "lr_cutoff_A": 1000},
        "units": {"coordinates": "Å", "time": "fs", "kinetic_energy": "eV", "temperature": "K"},
        "recording": {
            "title": "Ala15 with a lysine at the " + run["where"] + " · 500 ps",
            "replica": 1,
            "checkpoint": "so3lr-tauri-m-2606",
            "production_duration_fs": 500000,
            "source_interval_fs": 500,
            "sampling": "The first thermal frame is at 0.5 ps, followed by 1 ps, 2 ps and every 1 ps through 500 ps.",
            "source": "One gas-phase run of " + run["plain"] + " (charge +1, 300 K, seed 42), the first 500 ps of 1 ns, " + fit + ".",
            "observables": "Kinetic energy and temperature use the archived momenta. DSSP (16 residues: Lys and 15 Ala) uses the "
                           "saved positions. The trajectory files contain no potential energies.",
        },
    }
    config = {"id": run["id"], "task": "md", "model": "so3lr-tauri-m", "charge": 1, "steps": 1000000, "timestep": 0.5,
              "seed": 42, "temperature": 300, "device": "gpu", "precision": "float32", "result": result}
    out = ROOT / "web" / run["file"]
    recording_pack.write(out, config)
    assert recording_pack.read(out)["result"]["frames"] == result["frames"]
    example = placed
    if "example" in run:
        el1, x1, _ = read(f"{starts}/{run['example']}", False)
        assert el1 == el
        r, pc, qc = kabsch(x1[0][heavy], placed[heavy])
        example = (x1[0] - pc) @ r.T + qc
    formula = {e: el.count(e) for e in "CHNO"}
    holds = "keeps its helix" if run["fit"] == "start" else "loses its helix"
    molecule = {
        "id": run["id"], "name": run["name"],
        "formula": "".join(f"{e}{c}" for e, c in formula.items()),
        "charge": 1, "elements": el, "coordinates": r3(example),
        "source": "Capped Ala15 helix with a protonated lysine at the " + run["where"] + ", " + run["plain"]
                  + run.get("held", "") + ", relaxed with SO3LR Tauri M; charge +1.",
        "description": "Lysine at the " + run["where"] + ", " + run["name"] + ". A 500 ps gas-phase run at 300 K with Tauri M: the "
                       "peptide " + holds + ".",
        "conformer_count": 1, "category": "SO3LR Tauri",
    }
    h = np.array(fractions["H"])
    print(run["id"], "atoms", n, "frames", len(fitted), "size %.2f MB" % (out.stat().st_size / 1e6),
          "T mean %.1f sd %.1f" % (temps.mean(), temps.std()),
          "alpha first 100 ps %.2f, last 100 ps %.2f" % (h[:101].mean(), h[-100:].mean()))
    return molecule


if __name__ == "__main__":
    md, starts = sys.argv[1:3]
    path = ROOT / "web" / "molecules.json"
    molecules = json.loads(path.read_text())
    built = [build(run, md, starts) for run in RUNS]
    ids = {m["id"] for m in built} | {"ala15_lys_pair"}
    at = next(i for i, m in enumerate(molecules) if m["id"] in ids)
    molecules = [m for m in molecules if m["id"] not in ids]
    molecules[at:at] = built
    path.write_text(json.dumps(molecules, indent=2, ensure_ascii=False) + "\n")
