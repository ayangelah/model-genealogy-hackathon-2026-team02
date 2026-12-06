"""Partial results preserve exact paired identity and never fill missing data."""

import unittest

from collect_partial import pair_cell


class PartialChecks(unittest.TestCase):
    def row(self, nll):
        return dict(
            nll=nll,
            input_ids_sha256="i",
            response_ids_sha256="r",
            response_sha256="text",
            tokenizer={"repo": "r"},
            response_tokens=8,
        )

    def test_intersection_and_completion(self):
        student = {"a": self.row(1), "b": self.row(2)}
        reference = {"a": self.row(3)}
        result = pair_cell(student, reference, ["a", "b"])
        self.assertEqual(result["mean_nll_drop"], 2)
        self.assertEqual(result["paired"], 1)
        self.assertFalse(result["complete"])
        reference["b"] = self.row(3)
        self.assertEqual(
            pair_cell(student, reference, ["a", "b"])["mean_nll_drop"], 1.5
        )
        self.assertTrue(pair_cell(student, reference, ["a", "b"])["complete"])
        self.assertIsNone(pair_cell(student, {}, ["a", "b"])["mean_nll_drop"])

    def test_mismatches_and_unknown_prompts_rejected(self):
        student, reference = {"a": self.row(1)}, {"a": self.row(3)}
        reference["a"]["response_ids_sha256"] = "different"
        with self.assertRaises(ValueError):
            pair_cell(student, reference, ["a"])
        with self.assertRaises(ValueError):
            pair_cell(student, {}, ["b"])
