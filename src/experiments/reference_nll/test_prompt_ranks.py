import unittest

from analyze_prompt_ranks import summarize_student


class RankTests(unittest.TestCase):
    def test_ties_do_not_choose_alphabetical_teacher(self):
        teachers = list("abcdefgh")
        rows, details = summarize_student({"p": dict.fromkeys(teachers, 0.0)}, teachers)
        self.assertTrue(all(r["mean_rank"] == 4.5 for r in rows))
        self.assertTrue(all(r["win_rate"] == 0.125 for r in rows))
        self.assertTrue(all(r["strict_win_count"] == 0 for r in rows))
        self.assertEqual(sum(r["fractional_win"] for r in details), 1)

    def test_rank_and_wins_use_same_prompt_and_ignore_outlier_size(self):
        rows, _ = summarize_student(
            {
                "x": {"a": 1, "b": 0, "c": -1},
                "y": {"a": 1, "b": 0, "c": -1},
                "z": {"a": 0, "b": 100, "c": -1},
            },
            ["a", "b", "c"],
        )
        self.assertEqual(rows[0]["teacher"], "a")
        self.assertAlmostEqual(rows[0]["mean_rank"], 4 / 3)
        self.assertEqual(rows[0]["win_count"], 2)
        with self.assertRaises(ValueError):
            summarize_student({"x": {"a": 1}}, ["a", "b"])


if __name__ == "__main__":
    unittest.main()
