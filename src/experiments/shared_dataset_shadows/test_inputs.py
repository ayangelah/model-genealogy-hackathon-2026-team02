import unittest
from types import SimpleNamespace

from experiments.category_shadows.model_support import (
    assert_gpu_resident,
    build_schedule,
)
from experiments.shared_dataset_shadows.common import normalized, select_prompts


class SharedInputTests(unittest.TestCase):
    def test_matched_baseline_comparison(self):
        import json
        from pathlib import Path

        from experiments.shared_dataset_shadows.collect import FETCH, compare

        compile(FETCH, "fetch", "exec")
        source = Path(__file__).resolve().parents[1]
        baseline = json.loads(
            (source / "category_shadows/results/attribution.json").read_text()
        )
        labels = json.loads(
            (source / "reference_nll/results_corrected9/evaluation.json").read_text()
        )["students"]
        summary = compare(baseline, baseline, labels)
        for counts in summary["totals"].values():
            self.assertEqual((counts["old"], counts["new"], counts["n"]), (3, 3, 8))
            self.assertEqual(counts["null_correct"], 4)

    def test_muse_schedule_matches_update_budget(self):
        keys = list(range(75))
        schedule = build_schedule(keys, 20261205, 3, 16, 15)
        self.assertEqual(len(schedule), 240)
        self.assertEqual(set(schedule), set(keys))
        for i in range(3):
            self.assertEqual(set(schedule[i * 75 : (i + 1) * 75]), set(keys))
        self.assertEqual(schedule, build_schedule(keys, 20261205, 3, 16, 15))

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


class CorrectedMathTests(unittest.TestCase):
    def test_heldout_excludes_every_teachers_training_and_duplicate_text(self):
        from experiments.shared_dataset_shadows.correct_math import select_heldout

        prompts = [
            dict(sample_index=i, prompt_id=str(i), prompt=f"Problem {i}")
            for i in range(200)
        ]
        prompts[101]["prompt"] = "  PROBLEM 0 "
        prompts[102]["prompt"] = prompts[103]["prompt"]
        train = [prompts[0], prompts[100]]
        held = select_heldout(prompts, train)
        self.assertEqual(len(held), 40)
        self.assertEqual(len({normalized(r["prompt"]) for r in held}), 40)
        self.assertTrue(all(r["sample_index"] >= 100 for r in held))
        self.assertFalse(
            {normalized(r["prompt"]) for r in held}
            & {normalized(r["prompt"]) for r in train}
        )
        self.assertEqual(held, select_heldout(list(reversed(prompts)), train))


class GsmSplitTests(unittest.TestCase):
    def test_disjoint_unique_shared_split(self):
        from experiments.shared_dataset_shadows.gsm8k import split_prompts

        prompts = [dict(prompt_id=str(i), prompt=f"Problem {i}") for i in range(200)]
        prompts[199]["prompt"] = " PROBLEM 0 "
        split = split_prompts(prompts)
        self.assertEqual(
            [len(split[k]) for k in ["train", "calibration", "test"]], [80, 20, 20]
        )
        selected = sum(split.values(), [])
        self.assertEqual(len(set(selected)), 120)
        by_id = {p["prompt_id"]: p for p in prompts}
        self.assertEqual(len({normalized(by_id[p]["prompt"]) for p in selected}), 120)
        self.assertEqual(split, split_prompts(list(reversed(prompts))))
