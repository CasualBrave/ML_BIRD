"""Lightweight deterministic checks; execute: python -m unittest discover -s analysis_v2/tests -v"""
import sys
from pathlib import Path
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from compute_sensitivity import sensitivity


class TestSensitivity(unittest.TestCase):
    def setUp(self):
        self.labels = np.array([0, 1, 2])
        self.same = np.array([
            [3.0, .2, -.1],
            [.1, 3.0, .7],
            [.1, .5, 3.0],
        ], dtype=np.float32)
        offsets = (0, .5, -1., .9, -.2)
        # Every foreground has an identical 3-class background effect.
        self.z = np.stack([self.same + np.array([d, -d, 0], dtype=np.float32)
                           for d in offsets])

    def test_constant_background_gives_zero_response(self):
        z = np.repeat(self.same[None], 5, axis=0)
        stats = sensitivity(z, self.labels, 1.)
        np.testing.assert_allclose(stats["bss"], 0, atol=1e-6)
        np.testing.assert_allclose(stats["centered_logit_response"], 0, atol=1e-6)
        np.testing.assert_allclose(stats["db_js"], 0, atol=1e-6)
        np.testing.assert_allclose(stats["pairwise_flip_rate"], 0, atol=1e-6)

    def test_stronger_foreground_does_not_falsely_reduce_logit_response(self):
        # Add a fixed boost to the true class at every view. This represents
        # stronger foreground evidence in an additive-score toy example.
        boosted = self.z.copy()
        boosted[:, np.arange(3), self.labels] += 5.
        a = sensitivity(self.z, self.labels, 1.)
        b = sensitivity(boosted, self.labels, 1.)
        np.testing.assert_allclose(a["bss"], b["bss"], atol=1e-6)
        np.testing.assert_allclose(a["centered_logit_response"], b["centered_logit_response"], atol=1e-6)
        # Softmax-JS is not protected against a change in foreground dominance.
        self.assertLess(b["db_js"].mean(), a["db_js"].mean())

    def test_shrink_background_reduces_centered_response(self):
        avg = self.z.mean(axis=0, keepdims=True)
        shrunk = avg + .25 * (self.z - avg)
        a = sensitivity(self.z, self.labels, 1.)
        b = sensitivity(shrunk, self.labels, 1.)
        np.testing.assert_allclose(b["centered_logit_response"], .25 * a["centered_logit_response"], atol=1e-6)


if __name__ == "__main__":
    unittest.main()
