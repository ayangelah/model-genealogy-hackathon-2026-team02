import unittest

from common import DATASETS, TEACHERS
from dirichlet_scores import brier, calculate, posterior


class DirichletTests(unittest.TestCase):
    def test_no_wins_and_known_update(self):
        self.assertEqual(posterior([0] * 8), ([2] * 8, [0.125] * 8))
        alpha, probabilities = posterior([20] + [0] * 7)
        self.assertEqual(alpha, [22] + [2] * 7)
        self.assertAlmostEqual(probabilities[0], 22 / 36)
        self.assertAlmostEqual(sum(probabilities), 1)

    def test_pool_prior_once_without_threshold(self):
        teachers = list(TEACHERS)
        keys = {
            "student": {
                "ground_truth": {
                    c: dict.fromkeys(teachers, 0) for c in DATASETS.values()
                }
            }
        }
        for wins in (2, 20):
            ranks = {
                "student": {
                    d: dict(
                        n=20,
                        expected=20,
                        rankings=[
                            dict(teacher=t, wins=wins if i == 0 else 0)
                            for i, t in enumerate(teachers)
                        ],
                    )
                    for d in DATASETS
                }
            }
            result = calculate(ranks, keys)
            cell = result["categories"]["student"]["math"]
            self.assertEqual(cell["posterior_alpha"][0], 2 + 2 * wins)
            if wins == 2:
                self.assertEqual(cell["probabilities"], [0.3] + [0.1] * 7)
            else:
                self.assertEqual(cell["probabilities"], [0.75] + [2 / 56] * 7)

    def test_binary_brier_keeps_absent_and_multiple_teachers(self):
        self.assertEqual(brier([0.125] * 8, [0] * 8), 1 / 64)
        self.assertEqual(brier([0.125] * 8, [1, 1] + [0] * 6), 13 / 64)
        self.assertEqual(brier([0, 1], [0, 1]), 0)
        with self.assertRaises(ValueError):
            posterior([-1])


if __name__ == "__main__":
    unittest.main()
