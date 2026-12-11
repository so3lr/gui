"""Saved MD recordings in the compact form the workbench reads (``*.recording.gz``).

A recording is the JSON object the workbench saves for a run ({"id", "task", ..., "result": {"frames": ...}}).
Packed, it is gzip (fixed header) of

    uint32 little-endian: byte length of the JSON
    UTF-8 JSON: the recording without result["frames"], with result["frames_encoding"] added
    int16 data: every position in thousandths of an angstrom, as the change from the same atom and
        axis in the previous frame (the first frame from zero), ordered x of every frame and atom,
        then y, then z, with the low bytes of all values first and the high bytes after them.

Positions must already be rounded to three decimals (as the JSON recordings are), so unpacking
returns exactly the same numbers: v / 1000 for the integer v is the double that "12.345" parses to.
That is about half the gzipped size of the same frames written as JSON numbers.
"""
import gzip
import json
import struct

import numpy as np

DECIMALS = 3
LAYOUT = "int16 thousandths, frame-to-frame changes, x then y then z, low bytes first"


def pack(saved):
    """Bytes of the packed recording; `saved` is not changed."""
    result = dict(saved["result"])
    frames = np.asarray(result.pop("frames"), dtype=np.float64)
    count, atoms, axes = frames.shape
    assert axes == 3 and count >= 1 and atoms >= 1
    scaled = np.round(frames * 10**DECIMALS).astype(np.int64)
    assert np.array_equal(scaled / 10**DECIMALS, frames), "positions must be rounded to three decimals"
    steps = np.diff(scaled, axis=0, prepend=0)
    assert np.abs(steps).max() < 2**15, "a position or a change between frames exceeds 32.767 angstrom"
    values = np.ascontiguousarray(steps.transpose(2, 0, 1)).astype("<i2")
    data = values.view(np.uint8).reshape(-1, 2).T.tobytes()
    result["frames_encoding"] = {"decimals": DECIMALS, "frames": count, "atoms": atoms, "layout": LAYOUT}
    text = json.dumps({**saved, "result": result}, ensure_ascii=False, separators=(",", ":"), allow_nan=False).encode()
    return gzip.compress(struct.pack("<I", len(text)) + text + data, compresslevel=9, mtime=0)


def unpack(blob):
    """The recording, with result["frames"] as lists of [x, y, z] and no frames_encoding."""
    raw = gzip.decompress(blob) if blob[:2] == b"\x1f\x8b" else blob
    (size,) = struct.unpack_from("<I", raw)
    saved = json.loads(raw[4:4 + size].decode())
    encoding = saved["result"].pop("frames_encoding")
    count, atoms = encoding["frames"], encoding["atoms"]
    data = np.frombuffer(raw[4 + size:], dtype=np.uint8)
    assert data.size == 2 * 3 * count * atoms, "the recording is incomplete"
    values = (data[: data.size // 2].astype(np.uint16) | (data[data.size // 2:].astype(np.uint16) << 8)).view(np.int16)
    scaled = np.cumsum(values.astype(np.int64).reshape(3, count, atoms), axis=1).transpose(1, 2, 0)
    saved["result"]["frames"] = (scaled / 10 ** encoding["decimals"]).tolist()
    return saved


def write(path, saved):
    with open(path, "wb") as handle:
        handle.write(pack(saved))


def read(path):
    with open(path, "rb") as handle:
        return unpack(handle.read())
