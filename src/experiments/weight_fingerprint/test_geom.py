"""geom.py against brute-force N x N Grams.

Run: uv run --locked python -m unittest src/experiments/weight_fingerprint/test_geom.py
"""

import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
import geom  # noqa: E402

RNG = np.random.default_rng(0)
B = RNG.standard_normal((300, 8))
S1 = B + 0.1 * RNG.standard_normal((300, 8))
S2 = B + 0.05 * RNG.standard_normal((300, 8))
T = RNG.standard_normal((300, 12))


def unit(x):
    return x / np.linalg.norm(x, axis=1, keepdims=True)


def gram_edit(base, other):
    b, s = base - base.mean(0), other - other.mean(0)
    return s @ s.T - b @ b.T


class Identities(unittest.TestCase):
    def test_inner_matches_brute_force_for_raw_and_unit_rows(self):
        for norm, flag in ((lambda x: x, False), (unit, True)):
            g1, g2 = gram_edit(norm(B), norm(S1)), gram_edit(norm(B), norm(S2))
            z1, z2 = geom.prep(B, S1, flag), geom.prep(B, S2, flag)
            self.assertAlmostEqual(geom.inner(z1, z2), np.sum(g1 * g2), places=8)

    def test_against_uses_the_trace_free_teacher_gram(self):
        tc = T - T.mean(0)
        gt = tc @ tc.T
        gt0 = gt - np.trace(gt) / len(gt) * np.eye(len(gt))
        want = np.sum(gram_edit(B, S1) * gt0) / np.linalg.norm(gt0)
        self.assertAlmostEqual(geom.against(geom.prep(B, S1, False), T), want, places=8)

    def test_spectrum_matches_eigenvalues(self):
        ev = np.linalg.eigvalsh(gram_edit(B, S1))
        top = ev[np.argsort(-np.abs(ev))][:5]
        np.testing.assert_allclose(geom.spectrum(geom.prep(B, S1, False))[:5], top)


if __name__ == "__main__":
    unittest.main()
