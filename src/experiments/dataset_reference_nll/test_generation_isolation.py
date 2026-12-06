"""One provider failure must not stop later requests or another teacher."""

import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import generate as generation
from common import digest, read_rows


class IsolationChecks(unittest.TestCase):
    def test_error_is_local_and_resume_skips_only_unresolved_pair(self):
        calls = {"good": 0, "bad": 0}

        def post(url, *, headers, json, timeout):
            teacher = json["model"]
            calls[teacher] += 1
            if teacher == "bad" and calls[teacher] == 1:
                raw = {"id": "failed", "error": {"code": 504}}
            else:
                raw = {
                    "id": teacher + str(calls[teacher]),
                    "choices": [
                        {"message": {"content": "answer"}, "finish_reason": "stop"}
                    ],
                    "usage": {"cost": 0.01},
                }
            return SimpleNamespace(
                status_code=200, raise_for_status=lambda: None, json=lambda: raw
            )

        catalog = {
            "data": [
                {"id": t, "pricing": {"prompt": "0", "completion": "0"}} for t in calls
            ]
        }
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            probes = root / "probes"
            probes.mkdir()
            source = probes / "test.jsonl"
            source.write_text(
                "".join(
                    json.dumps(dict(dataset="test", prompt_id=str(i), prompt="q"))
                    + "\n"
                    for i in range(200)
                )
            )
            (probes / "manifest.json").write_text(
                json.dumps([dict(dataset="test", sha256=digest(source.read_bytes()))])
            )
            with (
                patch.object(generation, "DATASETS", {"test": "category"}),
                patch.object(generation, "TEACHERS", {t: t for t in calls}),
                patch.object(
                    generation, "worker_counts", return_value=dict.fromkeys(calls, 1)
                ),
                patch.object(generation.signal, "signal"),
                patch.object(generation.TeacherLimiter, "wait", return_value=True),
                patch.dict(generation.os.environ, OPENROUTER_API_KEY="test"),
                patch.object(
                    generation.requests,
                    "Session",
                    return_value=SimpleNamespace(post=post),
                ),
                patch.object(
                    generation.requests,
                    "get",
                    return_value=SimpleNamespace(
                        raise_for_status=lambda: None, json=lambda: catalog
                    ),
                ),
                patch("builtins.print"),
            ):
                self.assertFalse(generation.generate(root, 2))
                self.assertEqual(calls, {"good": 200, "bad": 200})
                rows = read_rows(root / "generation/responses.jsonl")
                self.assertEqual(len(rows), 399)
                self.assertEqual(sum(r["teacher"] == "bad" for r in rows), 199)
                self.assertFalse((root / "generation_complete.json").exists())
                self.assertEqual(len(read_rows(root / "generation/failures.jsonl")), 1)
                self.assertFalse(generation.generate(root, 2))
                self.assertEqual(calls, {"good": 200, "bad": 200})
                holds = json.loads((root / "generation_holds.json").read_text())
                self.assertEqual(len(holds["pairs"]), 1)
                (root / "retry_authorizations.jsonl").write_text(json.dumps(dict(
                    teacher=holds["pairs"][0][0], prompt_id=holds["pairs"][0][1],
                    reason="user_requested_completion_of_missing_responses",
                )) + "\n")
                self.assertFalse(generation.generate(root, 2))
                self.assertEqual(calls, {"good": 200, "bad": 201})
                self.assertEqual(len(read_rows(root / "generation/responses.jsonl")), 400)


if __name__ == "__main__":
    unittest.main()
