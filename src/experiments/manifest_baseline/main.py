"""Compare label-free priors on one live public roster; never submit officially."""

import argparse
import json
import os
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path
from urllib.error import HTTPError
from urllib.request import Request, urlopen

from genealogy import DistillationPrediction
from genealogy.models import STUDENT_MODELS
from genealogy.submissions import StudentPrediction


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    os.environ["GENEALOGY_SERVER_URL"] = "https://llmgenealogy.com"
    if not os.environ.get("TEAM_API_KEY"):
        parser.error("Set TEAM_API_KEY in the environment or use uv --env-file .env")
    args.output.mkdir(parents=True, exist_ok=False)
    request = Request(
        "https://llmgenealogy.com/v1/challenge",
        headers={"User-Agent": "ModelGenealogyStarter/0.1.0"},
    )
    with urlopen(request, timeout=30) as response:
        manifest = json.load(response)
    students = manifest["students"]
    public = {k: v for k, v in students.items() if v["split"] == "public"}
    if not public:
        raise ValueError("Manifest has no public students")
    (args.output / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    results = {
        "fetched_at": datetime.now(timezone.utc).isoformat(),
        "public_students": sorted(public),
        "missing_local_students": sorted(set(students) - set(STUDENT_MODELS)),
        "teacher_drift": {
            k: list(STUDENT_MODELS[k].possible_teachers)
            for k, v in students.items()
            if k in STUDENT_MODELS
            and set(STUDENT_MODELS[k].possible_teachers) != set(v["teachers"])
        },
        "runs": {},
    }
    for name, probability in [("zero", 0.0), ("sparse_prior", 0.125), ("half", 0.5)]:
        predictions: dict[str, StudentPrediction] = {
            student: dict.fromkeys(metadata["teachers"], probability)
            for student, metadata in public.items()
        }
        (args.output / f"{name}.json").write_text(
            json.dumps(predictions, indent=2) + "\n"
        )
        try:
            score = DistillationPrediction(predictions).submit(dry_run=True)
        except HTTPError as error:
            # Stop instead of retrying early or exposing response credentials.
            raise SystemExit(
                f"HTTP {error.code}; Retry-After: {error.headers.get('Retry-After')}"
            ) from None
        results["runs"][name] = asdict(score)
        (args.output / "results.json").write_text(json.dumps(results, indent=2) + "\n")
        print(f"{name}: {score.public_score:.6f}", flush=True)


if __name__ == "__main__":
    main()
