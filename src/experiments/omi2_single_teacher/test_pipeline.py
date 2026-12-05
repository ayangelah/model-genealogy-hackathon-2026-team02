import ast
import unittest
from pathlib import Path

import numpy as np
from analyze import fit, relative_residual
from common import normalize_reference, split_prompts


class PipelineTests(unittest.TestCase):
    def test_embedded_remote_programs_compile(self):
        source = Path(__file__).with_name("laptop.py")
        tree = ast.parse(source.read_text())
        scripts = [
            n.value.value
            for n in ast.walk(tree)
            if isinstance(n, ast.Assign)
            and any(isinstance(t, ast.Name) and t.id == "code" for t in n.targets)
            and isinstance(n.value, ast.Constant)
            and isinstance(n.value.value, str)
        ]
        self.assertEqual(len(scripts), 4)
        for script in scripts:
            compile(script, "remote", "exec")

    def test_old_cache_token_ids_and_hashes(self):
        row = dict(input_ids=[1, 2], response_ids=[3, 4])
        normalized = normalize_reference(row)
        self.assertNotIn("input_ids_sha256", row)
        self.assertEqual(normalized, normalize_reference(normalized))
        normalized["response_ids_sha256"] = "wrong"
        with self.assertRaises(ValueError):
            normalize_reference(normalized)

    def test_disjoint_paired_prompt_splits(self):
        ids = [str(i) for i in range(200)]
        a = split_prompts(ids)
        self.assertEqual(a, split_prompts(list(reversed(ids))))
        self.assertEqual([len(a[k]) for k in a], [128, 32, 40])
        self.assertEqual(len(set(sum(a.values(), []))), 200)
        with self.assertRaises(ValueError):
            split_prompts(ids[:-1] + [ids[0]])

    def test_known_nonnegative_mixture(self):
        rng = np.random.default_rng(10)
        a = np.eye(8) + rng.uniform(-0.03, 0.03, (8, 8))
        true = np.array([0.9, 0, 0.1, 0, 0, 0, 0, 0])
        recovered = fit(a, a @ true)
        np.testing.assert_allclose(recovered, true, atol=1e-9)
        self.assertLess(relative_residual(a, recovered, a @ true), 1e-9)

    def test_null_and_signed_fingerprint(self):
        a = np.array([[1, -0.2], [-0.3, 1.0]])
        np.testing.assert_array_equal(fit(a, np.zeros(2)), np.zeros(2))
        np.testing.assert_allclose(fit(a, a[:, 0]), [1, 0], atol=1e-9)

    def test_nonidentifiable_columns_do_not_prove_weights(self):
        a = np.ones((8, 8))
        b = np.ones(8)
        w = fit(a, b)
        self.assertLess(relative_residual(a, w, b), 1e-9)
        self.assertGreater(np.linalg.cond(a), 1e10)

    def test_sparse_fit_and_invalid_scores(self):
        w = fit(np.eye(8), np.array([1, 0.0001, 0, 0, 0, 0, 0, 0]), penalty=0.01)
        self.assertGreater(w[0], 0.98)
        self.assertLess(w[1], 1e-8)
        with self.assertRaises(ValueError):
            fit(np.eye(8), np.full(8, np.nan))


if __name__ == "__main__":
    unittest.main()
