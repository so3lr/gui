"""The packed recording returns exactly the positions written."""
import json
import unittest

import numpy as np

from recording_pack import pack, unpack


class PackedRecording(unittest.TestCase):
    def test_round_trip_is_exact(self):
        rng = np.random.default_rng(0)
        start = rng.uniform(-30, 30, (7, 3))
        frames = start + np.cumsum(rng.normal(0, 0.6, (5, 7, 3)), axis=0)
        frames = [[[round(float(v), 3) for v in atom] for atom in frame] for frame in frames]
        saved = {"id": "x", "task": "md", "result": {"frames": frames, "times_fs": [0, 1, 2, 3, 4], "model": "so3lr-tauri-m"}}
        blob = pack(saved)
        self.assertEqual(pack(saved), blob, "packing is deterministic")
        self.assertIn("frames", saved["result"], "the input is not changed")
        back = unpack(blob)
        self.assertEqual(back["result"]["frames"], frames)
        self.assertEqual({k: v for k, v in back["result"].items() if k != "frames"}, {"times_fs": [0, 1, 2, 3, 4], "model": "so3lr-tauri-m"})
        # the same numbers a JSON recording gives
        self.assertEqual(back["result"]["frames"], json.loads(json.dumps(frames)))

    def test_rejects_unrounded_or_far_positions(self):
        with self.assertRaises(AssertionError):
            pack({"result": {"frames": [[[0.0001, 0, 0]]]}})
        with self.assertRaises(AssertionError):
            pack({"result": {"frames": [[[40.0, 0, 0]]]}})


if __name__ == "__main__":
    unittest.main()
