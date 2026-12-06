import copy
import unittest

from baseline20_report import summarize
from common import TEACHERS


class WinChecks(unittest.TestCase):
    def test_rank_wins_ties_and_shared_coverage(self):
        reference = [
            dict(
                teacher=t,
                prompt_id=p,
                nll=2.0,
                input_ids_sha256="a",
                response_ids_sha256="b",
                response_sha256="c",
                tokenizer="x",
                response_tokens=5,
            )
            for t in TEACHERS
            for p in ["p1", "p2"]
        ]
        student = copy.deepcopy(reference)
        for r in student:
            if r["teacher"] == "large":
                r["nll"] = 1.0
            if r["teacher"] == "beam":
                r["nll"] = 0.0 if r["prompt_id"] == "p1" else 3.0
        result = summarize(student, reference, ["p1", "p2"])
        self.assertEqual(result["rankings"][0]["teacher"], "large")
        self.assertEqual([r["wins"] for r in result["rankings"][:2]], [1, 1])
        tied = summarize(reference, reference, ["p1", "p2"])
        self.assertTrue(
            all(
                r["wins"] == 0 and r["tied_wins"] == 2 and r["rank"] == 1
                for r in tied["rankings"]
            )
        )
        self.assertEqual(summarize(student[:-1], reference, ["p1", "p2"])["n"], 1)
