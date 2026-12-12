"""Put Ala15 and the two Ala15+Lys peptides side by side: three polyalanines, one recording.

    python benchmarks/prepare_polyala_trio.py [OUT]

Writes web/polyala-trio.recording.gz (or OUT), the opening recording (packed as recording_pack.py describes), and adds the entry
`polyala_trio` to web/molecules.json. Reads web/ala15-paper.json (Ac-(Ala)15-NHMe, paper replica r2, seed 43), the two
recordings benchmarks/prepare_lys_recordings.py writes and the three structures from web/molecules.json. The lysine
peptides go side by side along x, Ac-(Ala)15-LysH+ left of Ac-LysH+-(Ala)15, at the smallest distance that keeps GAP
between them in every frame. Ala15 is turned so that its 15 CA atoms lie on the 15 Ala CA atoms of Ac-(Ala)15-LysH+,
then fitted to that start in every frame (heavy atoms), and moved left until GAP separates it from that peptide in every
frame. The entry lists the three peptides as `parts` (atoms, charge, the example of each), so a run on this page
starts on one peptide's own page, as the recording's runs were separate.
The shipped recording was built from the two lysine runs side by side before they were split; this rebuild matches
it to 0.001 A (positions), 1e-5 eV (kinetic energies) and 0.01 K.
"""
import json
import os
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import recording_pack  # noqa: E402

web = Path(__file__).resolve().parents[1] / "web"
out = Path(sys.argv[1]) if len(sys.argv) > 1 else web / "polyala-trio.recording.gz"
GAP = 6.0
KB = 8.617333262e-5

a = json.load(open(f"{web}/ala15-paper.json"))
lys = [recording_pack.read(f"{web}/{name}") for name in ("ala15-lys-last.recording.gz", "ala15-lys-first.recording.gz")]
molecules = json.load(open(f"{web}/molecules.json"))
mol_a = next(m for m in molecules if m["id"] == "ala15_folded")
mol_l, mol_f = (next(m for m in molecules if m["id"] == key) for key in ("ala15_lys_last", "ala15_lys_first"))
p = lys[0]
ra, rp = a["result"], p["result"]
for q in lys:
    rq = q["result"]
    assert ra["times_fs"] == rq["times_fs"] and ra["frame_steps"] == rq["frame_steps"]
    for key in ("timestep", "temperature", "model", "steps"):
        assert a[key] == q[key], key
    assert ra["md"]["thermostat"] == rq["md"]["thermostat"] and ra["recording"]["checkpoint"] == rq["recording"]["checkpoint"]

# the two lysine peptides side by side along x (Ac-(Ala)15-LysH+ left), GAP apart in every frame, centred on x = 0
(sl, tl), (sr, tr) = ((np.array(q["result"]["coordinates"]), np.array(q["result"]["frames"])) for q in lys)
reach_left = max(sl[:, 0].max(), tl[..., 0].max())
reach_right = -min(sr[:, 0].min(), tr[..., 0].min())
half = round((reach_left + reach_right + GAP) / 2, 3)
xp0 = np.round(np.concatenate([sl - [half, 0, 0], sr + [half, 0, 0]]), 3)
xp = np.round(np.concatenate([tl - [half, 0, 0], tr + [half, 0, 0]], axis=1), 3)
nl = len(sl)
closest = min(np.linalg.norm(f[:nl, None] - f[None, nl:], axis=-1).min() for f in xp)
print("lysine peptides %.3f A apart (centres), closest approach over all frames %.1f A" % (2 * half, closest))
assert closest >= 5

el_a, el_p = mol_a["elements"], mol_l["elements"] + mol_f["elements"]
xa0, xa = np.array(ra["coordinates"]), np.array(ra["frames"])
assert len(el_a) == xa0.shape[0] == xa.shape[1] and len(el_p) == xp0.shape[0] == xp.shape[1]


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


def alanine_cas(el, x):
    """Ala CA atoms, ordered from the acetyl cap (CA: sp3 C bonded to one N and a carbonyl C; Ala: its CB is a methyl)."""
    b = bonded(el, x)
    nb = lambda i: np.nonzero(b[i])[0]
    nh = lambda i: sum(el[j] == "H" for j in nb(i))
    carbonyl = {i for i, e in enumerate(el) if e == "C" and b[i].sum() == 3 and any(el[j] == "O" and b[j].sum() == 1 for j in nb(i))}
    ca = [i for i, e in enumerate(el) if e == "C" and b[i].sum() == 4
          and sum(el[j] == "N" for j in nb(i)) == 1 and any(j in carbonyl for j in nb(i))]
    ala = [i for i in ca if any(el[j] == "C" and j not in carbonyl and nh(j) == 3 for j in nb(i))]
    cap = [i for i, e in enumerate(el) if e == "C" and nh(i) == 3 and any(j in carbonyl for j in nb(i))]
    assert len(cap) == 1, cap
    axis = np.linalg.svd(x[ca] - x[ca].mean(0))[2][0]
    axis *= np.sign((x[cap[0]] - x[ca].mean(0)) @ axis)
    return sorted(ala, key=lambda i: -(x[i] @ axis))


ca_a, ca_l = alanine_cas(el_a, xa0), alanine_cas(el_p[:nl], xp0[:nl])
assert len(ca_a) == len(ca_l) == 15, (len(ca_a), len(ca_l))
assert all(3.5 < np.linalg.norm(x[i] - x[j]) < 4.1 for x, c in ((xa0, ca_a), (xp0, ca_l)) for i, j in zip(c, c[1:]))
r, pc, qc = kabsch(xa0[ca_a], xp0[ca_l])
placed = (xa0 - pc) @ r.T + qc
print("Ala15 CA fit onto the Ala CAs of Ac-(Ala)15-LysH+: RMSD %.2f A" % np.sqrt(((placed[ca_a] - xp0[ca_l]) ** 2).sum(-1).mean()))

# every frame fitted to the placed start on its heavy atoms (the helix holds)
heavy = np.array([e != "H" for e in el_a])
fitted = []
for x in xa:
    r, pc, qc = kabsch(x[heavy], placed[heavy])
    fitted.append((x - pc) @ r.T + qc)
fitted = np.array(fitted)
jumps = [np.degrees(np.arccos(np.clip((np.trace(kabsch(fitted[k][heavy], fitted[k + 1][heavy])[0]) - 1) / 2, -1, 1))) for k in range(len(fitted) - 1)]
print("Ala15 frame-to-frame fit rotation: median %.1f, max %.1f deg" % (np.median(jumps), np.max(jumps)))

# move Ala15 left of the pair, GAP from the middle peptide's extent over every frame, then centre the three in x
reach_a = max(placed[:, 0].max(), fitted[..., 0].max())
left_p = min(xp0[:nl, 0].min(), xp[:, :nl, 0].min())
shift = np.array([left_p - GAP - reach_a, 0, 0])
start = np.concatenate([placed + shift, xp0])
traj = np.concatenate([fitted + shift, xp], axis=1)
centre = np.array([(traj[..., 0].min() + traj[..., 0].max()) / 2, 0, 0])
start, traj = start - centre, traj - centre
na = len(el_a)
closest = min(np.linalg.norm(f[:na, None] - f[None, na:na + nl], axis=-1).min() for f in traj)
print("closest approach of Ala15 to the middle peptide over all frames %.1f A" % closest)
assert closest >= 5
print("x extent %.1f A, y extent %.1f A" % (traj[..., 0].max() - traj[..., 0].min(), traj[..., 1].max() - traj[..., 1].min()))

elements = el_a + el_p
n = len(elements)
ke = np.array(ra["kinetic_energies"]) + sum(np.array(q["result"]["kinetic_energies"]) for q in lys)
temps = 2 * ke / (3 * n * KB)
fa = ra["analysis"]["peptide"]
peptides = [{"label": "Left · Ac-(Ala)₁₅-NHMe", "method": fa["method"], "residue_count": fa["residue_count"], "fractions": fa["fractions"]}]
for q, where in zip(lys, ("Middle", "Right")):
    pep = q["result"]["analysis"]["peptides"][0]
    peptides.append({**pep, "label": where + " · " + pep["label"]})
for pep in peptides:
    assert all(len(v) == len(traj) for v in pep["fractions"].values()), pep["label"]

r3 = lambda arr: [[round(float(v), 3) for v in q] for q in arr]
md = {**rp["md"], "seed": None, "temperature_dof": 3 * n}
result = {
    "frames": [r3(f) for f in traj],
    "coordinates": r3(start),
    "frame_steps": rp["frame_steps"],
    "times_fs": rp["times_fs"],
    "kinetic_energies": [round(float(v), 5) for v in ke],
    "temperatures": [round(float(v), 2) for v in temps],
    "model": rp["model"], "precision": rp["precision"], "device": rp["device"], "device_name": rp["device_name"],
    "analysis": {"peptides": peptides},
    "md": md,
    "units": rp["units"],
    "recording": {
        "title": "Three polyalanines · 500 ps",
        "replica": 1,
        "checkpoint": rp["recording"]["checkpoint"],
        "production_duration_fs": rp["recording"]["production_duration_fs"],
        "source_interval_fs": rp["recording"]["source_interval_fs"],
        "sampling": rp["recording"]["sampling"],
        "source": "Three separate gas-phase runs at 300 K, the first 500 ps of each. Left: Ac-(Ala)15-NHMe, charge 0, seed 43 "
                  "(the paper's replica, Tauri Fig. S16). Middle: Ac-(Ala)15-LysH+ and right: Ac-LysH+-(Ala)15, charge +1 each, "
                  "seed 42. Each peptide is fitted on its heavy atoms and the three are placed side by side; they never interacted.",
        "observables": "Kinetic energy and temperature use the archived momenta of all three runs together. DSSP per peptide "
                       "uses the saved positions. The trajectory files contain no potential energies.",
    },
}
charge = mol_a["charge"] + mol_l["charge"] + mol_f["charge"]
config = {"id": "polyala_trio", "task": "md", "model": p["model"], "charge": charge, "steps": p["steps"], "timestep": p["timestep"],
          "seed": None, "temperature": p["temperature"], "device": p["device"], "precision": p["precision"], "result": result}
recording_pack.write(out, config)
assert recording_pack.read(out)["result"]["frames"] == result["frames"]

formula = {e: elements.count(e) for e in "CHNO"}
molecule = {
    "id": "polyala_trio", "default_model": "so3lr-tauri-m",
    "name": "Ala15, Ala15-LysH⁺ and LysH⁺-Ala15",
    "formula": "".join(f"{e}{c}" for e, c in formula.items()),
    "charge": charge, "elements": elements, "coordinates": r3(start),
    "source": "Three capped polyalanine helices side by side: left Ac-(Ala)15-NHMe, middle Ac-(Ala)15-LysH+ (lysine at the "
              "C-terminus), right Ac-LysH+-(Ala)15 (lysine at the N-terminus). Ala15 is the SO3LR example structure; the two "
              "lysine peptides were relaxed with SO3LR Tauri M (charge +1 each).",
    "description": "Left: Ac-(Ala)₁₅-NHMe. Middle: lysine at the C-terminus, Ac-(Ala)₁₅-LysH⁺. Right: lysine at the N-terminus, "
                   "Ac-LysH⁺-(Ala)₁₅. Three separate 500 ps gas-phase runs at 300 K with Tauri M, shown side by side.",
    "conformer_count": 1, "category": "SO3LR Tauri",
    # the three peptides and the example of each: a run on this page starts on one peptide's own page
    "parts": [{"atoms": [0, na], "charge": mol_a["charge"], "example": "ala15_folded", "name": "Ala15"},
              {"atoms": [na, na + nl], "charge": mol_l["charge"], "example": "ala15_lys_last", "name": "Ala15-LysH⁺"},
              {"atoms": [na + nl, n], "charge": mol_f["charge"], "example": "ala15_lys_first", "name": "LysH⁺-Ala15"}],
}
molecules = [m for m in molecules if m["id"] != "polyala_trio"]
molecules.insert(molecules.index(mol_f) + 1, molecule)
open(f"{web}/molecules.json", "w").write(json.dumps(molecules, indent=2, ensure_ascii=False) + "\n")
print("atoms", n, "charge", charge, "frames", len(traj), "size %.2f MB" % (os.path.getsize(out) / 1e6))
print("T mean %.1f, sd %.1f" % (temps.mean(), temps.std()))
for pep in peptides:
    h = np.array(pep["fractions"]["H"])
    print(pep["label"], "alpha first 100 ps %.2f, last 100 ps %.2f" % (h[:101].mean(), h[-100:].mean()))
