import unittest

from experiments.math_base_shadows.blend_private_math import PRIVATE, blend


class BlendTests(unittest.TestCase):
    def test_only_ready_private_math_changes_and_omissions_mean_zero(self):
        a, b = sorted(PRIVATE)[:2]
        original = {
            a: {"math": {"beam": 0.8}, "IF": {"muse": 0.6}},
            b: {"math": {"large": 1.0}},
            "public": {"math": {"ergo": 1.0}},
        }
        result, changed = blend(original, {a: {"math": {"large": 1.0}}})
        self.assertEqual(changed, [a])
        self.assertEqual(result[a]["math"]["beam"], 0.4)
        self.assertEqual(result[a]["math"]["large"], 0.5)
        self.assertEqual(result[a]["IF"], original[a]["IF"])
        self.assertEqual(result[b], original[b])
        self.assertEqual(result["public"], original["public"])
        self.assertEqual(original[a]["math"], {"beam": 0.8})

    def test_reject_public_and_respect_teacher_wide_fallback(self):
        a = sorted(PRIVATE)[0]
        r, _ = blend({a: {"beam": 0.8}}, {a: {"math": {"beam": 1.0}}})
        self.assertEqual(r[a]["math"]["beam"], 0.9)
        with self.assertRaises(ValueError):
            blend({"public": {}}, {"public": {"math": {}}})
