import json
import tempfile
import unittest
from pathlib import Path

from genealogy.model_cache import find_cached_snapshot


class ModelCacheTests(unittest.TestCase):
    def test_system_preference_pinning_and_incomplete_fallback(self):
        with tempfile.TemporaryDirectory() as temp:
            roots = [Path(temp) / "system", Path(temp) / "shared"]
            snapshots = [r / "models--owner--model/snapshots/pinned" for r in roots]
            for p in snapshots:
                p.mkdir(parents=True)
                (p / "model.safetensors.index.json").write_text(
                    json.dumps(
                        {"weight_map": {"a": "one.safetensors", "b": "two.safetensors"}}
                    )
                )
                (p / "one.safetensors").touch()
            (snapshots[1] / "two.safetensors").touch()
            self.assertEqual(
                find_cached_snapshot("owner/model", "pinned", roots=roots), snapshots[1]
            )
            (snapshots[0] / "two.safetensors").touch()
            self.assertEqual(
                find_cached_snapshot("owner/model", "pinned", roots=roots), snapshots[0]
            )
            self.assertIsNone(
                find_cached_snapshot("owner/model", "another-revision", roots=roots)
            )
            (snapshots[0] / "two.safetensors").unlink()
            (snapshots[0] / "two.safetensors").symlink_to(Path(temp) / "missing-blob")
            self.assertEqual(
                find_cached_snapshot("owner/model", "pinned", roots=roots), snapshots[1]
            )
