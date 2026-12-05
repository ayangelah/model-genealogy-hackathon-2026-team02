import importlib.util
import unittest
from pathlib import Path

spec = importlib.util.spec_from_file_location(
    "score", Path(__file__).with_name("score.py")
)
assert spec is not None and spec.loader is not None
score = importlib.util.module_from_spec(spec)
spec.loader.exec_module(score)


class AggregationTest(unittest.TestCase):
    def test_equal_prompt_weight_and_sign(self):
        rows = [
            dict(
                student="s",
                teacher=t,
                prompt_id=p,
                reference_nll=r,
                student_nll=n,
                response_tokens=k,
            )
            for t, p, r, n, k in [
                ("a", "1", 3, 1, 1),
                ("a", "2", 2, 1, 100),
                ("b", "1", 1, 2, 1),
                ("b", "2", 1, 2, 100),
            ]
        ]
        result = score.aggregate(rows, ["s"], ["a", "b"], ["1", "2"])
        self.assertEqual(result["s"][0]["teacher"], "a")
        self.assertEqual(result["s"][0]["mean_nll_drop"], 1.5)
        with self.assertRaises(ValueError):
            score.aggregate(rows[:-1], ["s"], ["a", "b"], ["1", "2"])
        with self.assertRaises(ValueError):
            score.aggregate(rows + rows[:1], ["s"], ["a", "b"], ["1", "2"])


if __name__ == "__main__":
    unittest.main()
