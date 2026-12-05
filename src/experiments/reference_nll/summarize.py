"""Join paired scores and freeze rankings before any answer-key evaluation."""

import argparse
import hashlib
import json
from pathlib import Path

from score import aggregate


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--manifest", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    cfg = json.loads(args.manifest.read_text())
    args.output.mkdir(parents=True, exist_ok=True)
    pairs = []
    hashes = {}
    for student in cfg["students"]:
        sources = []
        for name in ["student_scores", "reference_scores"]:
            path = Path(student[name])
            hashes[str(path)] = digest(path)
            rows = {}
            for line in path.read_text().splitlines():
                r = json.loads(line)
                key = (r["teacher"], r["prompt_id"])
                if key in rows:
                    raise ValueError("Duplicate model score")
                rows[key] = r
            sources.append(rows)
        srows, rrows = sources
        if srows.keys() != rrows.keys():
            raise ValueError("Unpaired scores")
        for key, s in srows.items():
            r = rrows[key]
            for field in ["input_ids", "response_ids", "response_sha256", "tokenizer"]:
                if s[field] != r[field]:
                    raise ValueError(f"Pair disagrees on {field}")
            pairs.append(
                {
                    "student": student["id"],
                    "teacher": key[0],
                    "prompt_id": key[1],
                    "student_model": s["model"],
                    "reference_model": r["model"],
                    "student_nll": s["nll"],
                    "reference_nll": r["nll"],
                    "nll_drop": r["nll"] - s["nll"],
                    "response_tokens": s["response_tokens"],
                    "response_sha256": s["response_sha256"],
                }
            )
    rankings = aggregate(
        pairs, [s["id"] for s in cfg["students"]], cfg["teachers"], cfg["prompt_ids"]
    )
    if len(rankings) != cfg.get("expected_students", 8) or len(cfg["teachers"]) != 8:
        raise ValueError("Unexpected student or teacher count")
    pairs_path = args.output / "pairs.jsonl"
    pairs_path.write_text("".join(json.dumps(x) + "\n" for x in pairs))
    result = {
        "rankings": rankings,
        "pairs_sha256": digest(pairs_path),
        "source_sha256": hashes,
        "manifest_sha256": digest(args.manifest),
        "answer_keys_read": False,
    }
    path = args.output / "rankings.frozen.json"
    if path.exists():
        raise FileExistsError("Frozen rankings already exist")
    path.write_text(json.dumps(result, indent=2))
    print(json.dumps({"pairs": len(pairs), "frozen_sha256": digest(path)}))


if __name__ == "__main__":
    main()
