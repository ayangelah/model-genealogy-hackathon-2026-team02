import unittest

from dirichlet_scores import brier, posterior


class DirichletTests(unittest.TestCase):
    def test_no_wins_and_known_update(self):
        self.assertEqual(posterior([0] * 8), ([2] * 8, [0.125] * 8))
        alpha, probabilities = posterior([20] + [0] * 7)
        self.assertEqual(alpha, [22] + [2] * 7)
        self.assertAlmostEqual(probabilities[0], 22 / 36)
        self.assertAlmostEqual(sum(probabilities), 1)

    def test_binary_brier_keeps_absent_and_multiple_teachers(self):
        self.assertEqual(brier([0.125] * 8, [0] * 8), 1 / 64)
        self.assertEqual(brier([0.125] * 8, [1, 1] + [0] * 6), 13 / 64)
        self.assertEqual(brier([0, 1], [0, 1]), 0)
        with self.assertRaises(ValueError):
            posterior([-1])


if __name__ == "__main__":
    unittest.main()
