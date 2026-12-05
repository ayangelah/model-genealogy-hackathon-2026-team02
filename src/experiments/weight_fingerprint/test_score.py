"""Planted-teacher check for score.py (plumbing only; it does not validate the
hypothesis). Run:
uv run --locked python -m unittest src/experiments/weight_fingerprint/test_score.py
"""

import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
import score  # noqa: E402

N = 1500


def world(seed: int):
    """Base and nine teachers with their own hidden sizes, sharing structure."""
    rng = np.random.default_rng(seed)
    shared = rng.standard_normal((N, 16))
    teachers = {
        f"t{i}": np.hstack([shared, rng.standard_normal((N, 16))])
        @ rng.standard_normal((32, 24 + 4 * i))
        for i in range(9)
    }
    base = np.hstack([shared, rng.standard_normal((N, 16))]) @ rng.standard_normal(
        (32, 20)
    )
    return rng, base, teachers


def nudge(rng, base, direction, signal):
    """Edit of 1% of the base: `signal` of it along `direction`, the rest noise."""
    noise = rng.standard_normal(base.shape)
    unit = direction / np.linalg.norm(direction)
    edit = signal * unit + (1 - signal) * noise / np.linalg.norm(noise)
    return base + 0.01 * np.linalg.norm(base) * edit


class PlantedTeacher(unittest.TestCase):
    def test_recovers_the_teacher_whose_pull_was_followed(self):
        rng, base, teachers = world(0)
        k = score.pulls(base, teachers)
        out = score.call(base, nudge(rng, base, k["t3"], 0.5), k)
        self.assertEqual(out["call"], "t3")

    def test_zero_edit_is_undefined(self):
        _, base, teachers = world(1)
        out = score.call(base, base.copy(), score.pulls(base, teachers))
        self.assertTrue(out["reason"].startswith("undefined"))

    def test_pure_noise_edit_is_too_weak_to_call(self):
        rng, base, teachers = world(2)
        k = score.pulls(base, teachers)
        out = score.call(base, nudge(rng, base, k["t0"], 0.0), k)
        self.assertIsNone(out["call"])

    def test_uniform_rescale_is_too_weak_to_call(self):
        _, base, teachers = world(3)
        out = score.call(base, 0.99 * base, score.pulls(base, teachers))
        self.assertIsNone(out["call"])


if __name__ == "__main__":
    unittest.main()
