"""Write one SO3LR Tauri model's weights for the browser CPU engine.

    python export_weights.py so3lr-tauri-m <out.bin>

The file holds the parameters as the flash engine's loader reads them (so3lr.flash.loader:
the checkpoint expanded to its theory levels, the energy head's column only), the repulsion's
and the descriptor floor's element-pair tables and the free-atom dispersion tables. Arrays
stored in float32 in the checkpoint stay float32; the reference tables are float64. Every
table the engine derives from these (radial filters, layer 0, the long range) is made when
the file is loaded (engine.cc).

Layout: b"SO3LRW01", a little-endian uint32 header length, an ASCII header ("s <name>
<value>" statics, "a <name> <f4|f8> <offset> <rank> <dims...>" arrays), then the data,
each array 16-byte aligned from the end of the header. The GUI ships --tables float32 files (its
engine runs in float32, which casts the tables anyway); the float64 checks take float64 ones.
"""
import argparse
import os
import struct

os.environ.setdefault("JAX_PLATFORMS", "cpu")
import jax  # noqa: E402

jax.config.update("jax_enable_x64", True)      # the float64 reference tables kept as they are
import numpy as np  # noqa: E402

from so3lr.flash.loader import load_params  # noqa: E402
from so3lr.mlff.nn.embed.embed_sparse import PAIR_FLOOR_WIDTH, nlh_reference_distance  # noqa: E402
from so3lr.model_registry import resolve_model  # noqa: E402

LR_CUTOFF = 100.0           # the GUI's isolated-molecule long range (as its float32 fixtures)
HEADED = {"observables_0/atomic_scales", "observables_0/energy_offset", "observables_0/energy_dense_final/kernel"}


def flatten(tree, prefix=""):
    for key, value in tree.items():
        name = f"{prefix}/{key}" if prefix else str(key)
        if isinstance(value, dict):
            yield from flatten(value, name)
        else:
            yield name, np.asarray(value, np.float64)


def export(model, out, tables="float64"):
    spec = resolve_model(model)
    params, st = load_params(model, precision="float64", lr_cutoff=LR_CUTOFF)
    if st["legacy"]:
        raise SystemExit("the browser engine takes the SO3LR Tauri models only")
    head = int(st["head_index"])
    arrays = []
    for name, a in flatten(params):
        if name.startswith("observables_0/zbl") or name in ("repulsion_a", "repulsion_b"):
            continue
        if name in HEADED:
            a = a[..., head]
        arrays.append((name, a))
    arrays += [("nlh/a", np.asarray(params["repulsion_a"], np.float64)),
               ("nlh/b", np.asarray(params["repulsion_b"], np.float64)),
               ("nlh/rmin", np.asarray(nlh_reference_distance(), np.float64)),
               ("dispersion/alphas", np.asarray(st["dispersion_alphas"], np.float64)),
               ("dispersion/c6", np.asarray(st["dispersion_c6"], np.float64))]
    statics = dict(model=spec.dir.name, cutoff=st["cutoff"], long_range_cutoff=st["long_range_cutoff"],
                   dispersion_damping=st["dispersion_energy_cutoff_lr_damping"], num_layers=st["num_layers"],
                   num_features=st["num_features"], num_radial_basis_fn=st["num_radial_basis_fn"],
                   degrees=",".join(str(d) for d in st["degrees"]), avg_num_neighbors=st["avg_num_neighbors"],
                   electrostatic_energy_scale=st["electrostatic_energy_scale"],
                   dispersion_energy_scale=st["dispersion_energy_scale"], fine_structure=repr(st["fine_structure"]),
                   num_heads=st["num_heads"], qk_norm=int(st["qk_norm"]), ln1=int(st["ln1"]), ln2=int(st["ln2"]),
                   rms_norm=int(st["rms_norm"]), pair_floor_width=repr(float(PAIR_FLOOR_WIDTH)))
    lines = [f"s {k} {v}" for k, v in statics.items()]
    blobs, offset = [], 0
    for name, a in arrays:
        lossless = tables == "float32" or np.array_equal(a.astype(np.float32).astype(np.float64), a)
        b = np.ascontiguousarray(a.astype("<f4" if lossless else "<f8")).tobytes()
        offset += -offset % 16
        lines.append(f"a {name} {'f4' if lossless else 'f8'} {offset} {a.ndim} " + " ".join(str(d) for d in a.shape))
        blobs.append((offset, b))
        offset += len(b)
    header = ("\n".join(lines) + "\n").encode()
    header += b" " * (-(len(header) + 12) % 16)
    data = bytearray(offset)
    for o, b in blobs:
        data[o:o + len(b)] = b
    with open(out, "wb") as f:
        f.write(b"SO3LRW01" + struct.pack("<I", len(header)) + header + bytes(data))
    print(f"{model}: {len(arrays)} arrays, {12 + len(header) + len(data)} bytes")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("model", choices=("so3lr-tauri-s", "so3lr-tauri-m", "so3lr-tauri-l"))
    parser.add_argument("out")
    parser.add_argument("--tables", choices=("float64", "float32"), default="float64",
                        help="the reference tables' precision (float32: for a float32 engine alone, the same results)")
    args = parser.parse_args()
    export(args.model, args.out, args.tables)
