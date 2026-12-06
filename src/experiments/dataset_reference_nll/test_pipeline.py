"""Scientific guardrails: boundaries, pair identity, missing scores, and ties."""

import copy
import json
import tempfile
import threading
import unittest
from pathlib import Path
from unittest.mock import patch

from analyze import evaluate_ranking, paired_ranking
from common import TEACHERS
from concurrency import TeacherLimiter, worker_counts
from score_dataset import encode
from stream_scoring import completed_groups, growing_rows


class FakeTokenizer:
    def apply_chat_template(self, messages, tokenize, add_generation_prompt):
        prefix = "user:" + messages[0]["content"] + "<|start|>assistant"
        if len(messages) == 1:
            return prefix
        return prefix + "<|channel|>final<|message|>" + messages[1]["content"]

    def encode(self, text, add_special_tokens):
        return list(text.encode())


class ScientificChecks(unittest.TestCase):
    def test_stream_only_complete_groups_and_partial_record(self):
        prompts = {"bbh": {"p1", "p2"}, "gsm8k": {"p1", "p2"}}
        rows = [
            dict(dataset=d, teacher="beam", prompt_id=p)
            for d, p in [("bbh", "p1"), ("gsm8k", "p1"), ("bbh", "p2")]
        ]
        self.assertEqual(set(completed_groups(rows, prompts)), {("bbh", "beam")})
        with self.assertRaises(ValueError):
            completed_groups(rows + [rows[0]], prompts)
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "responses.jsonl"
            path.write_text("".join(json.dumps(r) + "\n" for r in rows) + '{"data')
            self.assertEqual(growing_rows(path), rows)

    def test_independent_teacher_limits(self):
        counts = worker_counts(128)
        self.assertEqual(sum(counts.values()), 128)
        self.assertEqual(counts["large3"], 8)
        self.assertTrue(all(n in (17, 18) for t, n in counts.items() if t != "large3"))
        active = worker_counts(120, {"muse", "ergo", "large3"})
        self.assertEqual(sum(active.values()), 120)
        self.assertEqual((active["muse"], active["ergo"], active["large3"]), (56, 56, 8))
        self.assertEqual(worker_counts(120, {"large3"})["large3"], 8)
        a, b = TeacherLimiter(3), TeacherLimiter()
        stop = threading.Event()
        with patch("concurrency.time.monotonic", return_value=100):
            a.rate_limited(30)
            self.assertEqual(a.blocked_until, 130)
            a.rate_limited(600)
            self.assertEqual(a.blocked_until, 700)
            self.assertTrue(b.wait(stop))
        stop.set()
        self.assertFalse(a.wait(stop))
        for invalid in [0, 8, 257, True]:
            with self.assertRaises(ValueError):
                worker_counts(invalid)

    def test_backoff_recovers_only_after_cooldown(self):
        with patch("concurrency.time.monotonic", return_value=100):
            limiter = TeacherLimiter(6, recovery_floor=1)
            limiter.rate_limited(120)
        with patch("concurrency.time.monotonic", return_value=161):
            limiter.succeeded()
            self.assertEqual(limiter.minimum_interval, 6)
        with patch("concurrency.time.monotonic", return_value=221):
            limiter.succeeded()
            self.assertAlmostEqual(limiter.minimum_interval, 4.8)
            self.assertEqual(limiter.blocked_until, 220)
            limiter.succeeded()
            self.assertAlmostEqual(limiter.minimum_interval, 4.8)

    def test_gptoss_boundary_and_response_limit(self):
        tokenizer = FakeTokenizer()
        prefix, response, total = encode(
            tokenizer, "question", "reasoning\nanswer", True, 9
        )
        self.assertTrue(bytes(prefix).endswith(b"<|channel|>final<|message|>"))
        self.assertEqual(bytes(response), b"reasoning")
        self.assertEqual(total, 16)

    def rows(self):
        return [
            dict(
                teacher=t,
                prompt_id=p,
                input_ids_sha256="prefix",
                response_ids_sha256="body",
                response_sha256="text",
                tokenizer={"repo": "x"},
                response_tokens=10,
                nll=2.0,
            )
            for t in TEACHERS
            for p in ["p1", "p2"]
        ]

    def test_known_teacher_and_strict_pairing(self):
        reference, student = self.rows(), self.rows()
        for row in student:
            if row["teacher"] == "beam":
                row["nll"] -= 0.5
        ranks = paired_ranking("student", student, reference, ["p1", "p2"])
        self.assertEqual(ranks[0]["teacher"], "beam")
        self.assertAlmostEqual(ranks[0]["mean_nll_drop"], 0.5)
        with self.assertRaises(ValueError):
            paired_ranking("student", student[:-1], reference, ["p1", "p2"])
        with self.assertRaises(ValueError):
            paired_ranking("student", student + [student[0]], reference, ["p1", "p2"])
        bad = copy.deepcopy(student)
        bad[0]["response_ids_sha256"] = "different"
        with self.assertRaises(ValueError):
            paired_ranking("student", bad, reference, ["p1", "p2"])

    def test_absence_ties_and_multiple_teachers(self):
        rows = [
            {"teacher": t, "mean_nll_drop": 1 - i / 10} for i, t in enumerate(TEACHERS)
        ]
        result = evaluate_ranking(rows, {"large", "beam"}, {"large", "beam"})
        self.assertTrue(result["category_top1_hit"])
        self.assertEqual(result["category_auroc"], 1)
        absent = evaluate_ranking(rows, set(), set())
        self.assertIsNone(absent["category_top1_hit"])
        self.assertIsNone(absent["category_auroc"])
        for row in rows:
            row["mean_nll_drop"] = 0
        tied = evaluate_ranking(rows, {"large"}, {"large"})
        self.assertFalse(tied["unique_top"])
        self.assertIsNone(tied["category_top1_hit"])
        self.assertEqual(tied["category_auroc"], 0.5)


if __name__ == "__main__":
    unittest.main()
