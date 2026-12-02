import io
import json
import unittest
from unittest.mock import patch

from genealogy import PRIVATE_MODELS, PUBLIC_MODELS, DistillationPrediction, submit


class SubmitTest(unittest.TestCase):
    def test_dry_run_is_the_default_and_official_entry_is_explicit(self):
        prediction = DistillationPrediction(
            {student.id: {} for student in PUBLIC_MODELS}
        )
        env = {
            "GENEALOGY_SERVER_URL": "https://eval.example/",
            "TEAM_API_KEY": "test-key",
        }
        responses = [
            io.BytesIO(b'{"public_score": 70}'),
            io.BytesIO(b'{"submission": {"public_score": 70, "private_score": 80}}'),
        ]
        with (
            patch.dict("os.environ", env),
            patch("genealogy.submissions.urlopen", side_effect=responses) as send,
        ):
            self.assertEqual(submit(prediction), {"public_score": 70})
            dry_request = send.call_args.args[0]
            self.assertEqual(
                dry_request.full_url, "https://eval.example/v1/submissions?dry_run=true"
            )
            self.assertEqual(dry_request.get_header("Authorization"), "Bearer test-key")
            self.assertEqual(json.loads(dry_request.data), prediction.predictions)

            prediction.predictions.update(
                {student.id: {} for student in PRIVATE_MODELS}
            )
            scores = submit(prediction, dry_run=False, idempotency_key="example")
            self.assertEqual(scores, {"public_score": 70, "private_score": 80})
            official_request = send.call_args.args[0]
            self.assertEqual(
                official_request.full_url, "https://eval.example/v1/submissions"
            )
            self.assertEqual(official_request.get_header("Idempotency-key"), "example")
            self.assertEqual(json.loads(official_request.data), prediction.predictions)
