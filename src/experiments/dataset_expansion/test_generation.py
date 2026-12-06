import json
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from build_probes import prompt_for

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "dataset_reference_nll"))
import generate
from common import digest, read_rows


class GenerationTests(unittest.TestCase):
    def test_answers_excluded(self):
        prompt = prompt_for("xlam", dict(query="q", tools="[]", answers="SECRET"))
        self.assertNotIn("SECRET", prompt)
        prompt = prompt_for("when2call", dict(tools=[], messages=[
            dict(role="user", content="q"), dict(role="assistant", content="SECRET")]))
        self.assertNotIn("SECRET", prompt)
        self.assertEqual(prompt_for("ifbench", dict(prompt="exact constraint")), "exact constraint")

    def test_balanced_hundred_then_two_hundred(self):
        calls = []

        def post(url, *, headers, json, timeout):
            calls.append(json["messages"][0]["content"])
            raw = dict(id=str(len(calls)), choices=[dict(message=dict(reasoning="why", content="answer"), finish_reason="stop")], usage=dict(cost=0.01))
            return SimpleNamespace(status_code=200, raise_for_status=lambda: None, json=lambda: raw)

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "probes").mkdir()
            manifests = []
            for name in ("a", "b"):
                path = root / "probes" / (name + ".jsonl")
                path.write_text("".join(json.dumps(dict(dataset=name, prompt=f"{name}:{i}", prompt_id=f"{name}:{i}", sample_index=i)) + "\n" for i in range(200)))
                manifests.append(dict(dataset=name, sha256=digest(path.read_bytes())))
            (root / "probes/manifest.json").write_text(json.dumps(manifests))
            with (
                patch.object(generate, "TEACHERS", {"teacher": "model"}),
                patch.object(generate, "worker_counts", return_value={"teacher": 1}),
                patch.object(generate.TeacherLimiter, "wait", return_value=True),
                patch.object(generate.signal, "signal"),
                patch.dict(generate.os.environ, OPENROUTER_API_KEY="test"),
                patch.object(generate.requests, "Session", return_value=SimpleNamespace(post=post)),
                patch.object(generate.requests, "get", return_value=SimpleNamespace(
                    raise_for_status=lambda: None,
                    json=lambda: dict(data=[dict(id="model", pricing=dict(prompt="0", completion="0"))]))),
                patch("builtins.print"),
            ):
                self.assertTrue(generate.generate(root, 9, datasets={"a": "x", "b": "y"}, limit=100, balanced=True))
                self.assertEqual(calls, [f"{d}:{i}" for i in range(100) for d in ("a", "b")])
                self.assertFalse((root / "generation_complete.json").exists())
                self.assertTrue(generate.generate(root, 9, datasets={"a": "x", "b": "y"}, limit=200, balanced=True))
                self.assertEqual(calls, [f"{d}:{i}" for i in range(200) for d in ("a", "b")])
                responses = read_rows(root / "generation/responses.jsonl")
                self.assertEqual(len(responses), 400)
                self.assertTrue(all(x["response"] == "why\nanswer" for x in responses))
                self.assertTrue((root / "generation_complete.json").exists())


if __name__ == "__main__":
    unittest.main()
