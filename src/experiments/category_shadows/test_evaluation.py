"""Scientific safeguards: joins, held-out separation, singular fits and nulls."""

import unittest
from typing import Any

import numpy as np

from .analysis import PUBLIC, TEACHERS, evaluate, fit, index_scores, paired_delta


class EvaluationTests(unittest.TestCase):
    def test_nonnegative_sparse_kkt_singular(self):
        a = np.array([[1.0, 1.0, 0.0], [0.0, 0.0, 1.0], [1.0, 1.0, 1.0]])
        b = a @ np.array([0.7, 0, 0.3])
        w = fit(a, b, "sparse")
        g = a.T @ (a @ w - b) + 0.01 * max(a.T @ b)
        self.assertTrue((w >= 0).all())
        self.assertGreaterEqual(g.min(), -1e-8)
        self.assertLess(np.max(abs(w * g)), 1e-8)

    def test_remote_scripts_and_frozen_inputs(self):
        import tempfile
        from pathlib import Path

        from .evaluate_laptop import COLLECT, DEPLOY
        from .pipeline import freeze

        compile(DEPLOY, "deploy", "exec")
        compile(COLLECT, "collect", "exec")
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "input.jsonl"
            first = freeze(path, [{"x": 1}])
            self.assertEqual(first, freeze(path, [{"x": 1}]))
            with self.assertRaises(ValueError):
                freeze(path, [{"x": 2}])

    def test_null_and_nearest_scale(self):
        for method in ["nearest", "nnls", "sparse"]:
            np.testing.assert_array_equal(
                fit(np.eye(8), np.zeros(8), method), np.zeros(8)
            )
        np.testing.assert_allclose(fit(np.eye(3), [0, 4, 0], "nearest"), [0, 4, 0])

    def test_reject_bad_coverage_and_token_mismatch(self):
        r = dict(
            teacher="large",
            prompt_id="p",
            nll=1.0,
            response_sha256="a",
            input_ids_sha256="b",
            response_ids_sha256="c",
            response_tokens=3,
        )
        with self.assertRaises(ValueError):
            index_scores([r, r], {("large", "p")})
        with self.assertRaises(ValueError):
            index_scores([], {("large", "p")})
        with self.assertRaises(ValueError):
            paired_delta(
                {("large", "p"): r},
                {("large", "p"): dict(r, response_ids_sha256="wrong")},
                [("large", "p")],
            )

    def test_end_to_end_calibration_only(self):
        ids = [str(i) for i in range(40)]
        scores = {}
        for name in ["base", *PUBLIC, *["shadow-" + t for t in TEACHERS]]:
            data = []
            for p in ids:
                for j, t in enumerate(TEACHERS):
                    drop = 0.0
                    if name.startswith("shadow-"):
                        drop = float(name == "shadow-" + t)
                    if name == PUBLIC[1]:
                        drop = float(j == 1) * (2 if int(p) < 20 else 3)
                    if name == PUBLIC[2]:
                        drop = float(j == 0)
                    data.append(
                        dict(
                            teacher=t,
                            prompt_id=p,
                            nll=5 - drop,
                            response_sha256=p + t,
                            input_ids_sha256=p,
                            response_ids_sha256=p + t,
                            response_tokens=1,
                        )
                    )
            scores[name] = data
        item: dict[str, Any] = dict(
            splits=dict(calibration=ids[:20], test=ids[20:]), scores=scores
        )
        result = evaluate(dict(datasets=dict(bbh=item)))["bbh"]
        fit_result = result["students"][PUBLIC[1]]["nnls"]
        self.assertEqual(fit_result["predicted"], "beam")
        self.assertEqual(fit_result["weights"]["beam"], 2)
        self.assertAlmostEqual(fit_result["test_rmse"], 1 / np.sqrt(8))
        self.assertIsNone(result["students"][PUBLIC[0]]["sparse"]["predicted"])
        item["splits"]["test"][0] = ids[0]
        with self.assertRaises(ValueError):
            evaluate(dict(datasets=dict(bbh=item)))


if __name__ == "__main__":
    unittest.main()
