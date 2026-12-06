import math
import unittest

from common import DATASETS, TEACHERS
from nll_softmax import calculate, softmax


class NLLSoftmaxTests(unittest.TestCase):
    def test_uniform_stable_and_log_ratio(self):
        self.assertEqual(softmax([0] * 8), [0.125] * 8)
        p = softmax([1000, 1000 + math.log(3)])
        self.assertAlmostEqual(p[0], 0.25)
        self.assertAlmostEqual(p[1], 0.75)
        with self.assertRaises(ValueError):
            softmax([0], 0)

    def test_pool_scores_before_softmax_and_ignore_wins(self):
        teachers = list(TEACHERS)
        ranks = {"student": {}}
        keys = {
            "student": {
                "ground_truth": {
                    c: dict.fromkeys(teachers, 0) for c in DATASETS.values()
                }
            }
        }
        for i, d in enumerate(DATASETS):
            ranks["student"][d] = dict(
                n=20,
                expected=20,
                rankings=[
                    dict(teacher=t, mean_nll_drop=2.0 if i % 2 and j == 0 else 0.0)
                    for j, t in enumerate(teachers)
                ],
            )
        result = calculate(ranks, keys)
        cell = result["categories"]["student"]["reasoning"]
        self.assertEqual(cell["mean_nll_drop"], [1.0] + [0.0] * 7)
        self.assertEqual(cell["probabilities"], softmax([1.0] + [0.0] * 7))
        self.assertEqual(cell["n"], 40)
        self.assertAlmostEqual(sum(cell["probabilities"]), 1)


if __name__ == "__main__":
    unittest.main()
