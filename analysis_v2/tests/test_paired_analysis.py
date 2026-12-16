import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from paired_analysis import match_foregrounds, paired_bootstrap, response


class TestPaired(unittest.TestCase):
    def test_centering_and_common_foreground(self):
        rng = np.random.default_rng(12)
        a, b, foreground = rng.normal(size=(3, 12, 20))
        np.testing.assert_allclose(response(a, b), response(a+foreground, b+foreground+3))
        np.testing.assert_allclose(response(a, b), 2*response(a, .5*(a+b)))

    def test_observers_are_sampled_together(self):
        boot = paired_bootstrap(["A", "A", "B"])
        means = boot(np.array([0., 4., 8.]))
        self.assertEqual(set(means), {2., 4., 8.})
        np.testing.assert_allclose(boot(np.array([0., 2., 4.])), means/2)

    def test_matching_constraints(self):
        rows = [dict(index=i, shared=0, y=i, observer_group=i) for i in range(8)]
        rows[2]["shared"] = 1
        rows[3]["observer_group"] = rows[4]["observer_group"]
        rows[5]["y"] = rows[6]["y"]
        masks = np.zeros((8, 256, 256), dtype=np.uint8)
        masks[:3, :10, :10] = 1
        masks[3:5, 100:110, :10] = 1
        masks[5:7, :10, 100:110] = 1
        masks[7, :20, :20] = 1
        with tempfile.TemporaryDirectory() as tmp:
            np.save(Path(tmp) / "masks.npy", np.packbits(masks, axis=2))
            matches = match_foregrounds(Path(tmp), rows)
        self.assertEqual([(m["index_a"], m["index_b"]) for m in matches], [(0, 1)])


if __name__ == "__main__":
    unittest.main()
