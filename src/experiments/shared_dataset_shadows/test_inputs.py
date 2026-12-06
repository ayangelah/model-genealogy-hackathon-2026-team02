import unittest
from types import SimpleNamespace

from experiments.category_shadows.model_support import assert_gpu_resident
from experiments.shared_dataset_shadows.common import normalized, select_prompts


class SharedInputTests(unittest.TestCase):
    def test_device_check_without_optional_map(self):
        def model(kind, index=0):
            return SimpleNamespace(
                parameters=lambda: iter(
                    [SimpleNamespace(device=SimpleNamespace(type=kind, index=index))]
                )
            )

        assert_gpu_resident(model("cuda"), 1)
        for kind, index in [("cpu", 0), ("meta", 0), ("cuda", 1)]:
            with self.assertRaises(ValueError):
                assert_gpu_resident(model(kind, index), 1)
        m = model("cuda")
        m.hf_device_map = {"layer": "cpu"}
        with self.assertRaises(ValueError):
            assert_gpu_resident(m, 1)

    def test_selection_is_shared_deterministic_and_disjoint(self):
        prompts = [
            dict(sample_index=i, prompt_id=str(i), prompt=f"Problem {i}")
            for i in range(200)
        ]
        selected = select_prompts(prompts, {normalized("Problem 0")})
        self.assertEqual(len(set(selected)), 80)
        self.assertNotIn("0", selected)
        self.assertEqual(
            selected,
            select_prompts(list(reversed(prompts)), {normalized("  PROBLEM  0 ")}),
        )


if __name__ == "__main__":
    unittest.main()
