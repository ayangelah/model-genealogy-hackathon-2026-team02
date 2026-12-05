"""Correct GPT-OSS's open generation header, preserving prior prompt/body IDs.

All input text is scored as assistant final content. This intentionally preserves
our original flattened teacher response and only repairs its message boundary.
"""

import argparse
import hashlib
import json
import os
import sys
from pathlib import Path

import score

OPEN_HEADER = "<|start|>assistant"
BODY_HEADER = "<|channel|>final<|message|>"


def corrected_ids(tokenizer, old_prefix, old_response, response, limit=2048):
    suffix = tokenizer.encode(OPEN_HEADER, add_special_tokens=False)
    if old_prefix[-len(suffix) :] != suffix:
        raise ValueError("Expected the original unfinished GPT-OSS assistant header")
    body = tokenizer.encode(response, add_special_tokens=False)[:limit]
    if body != old_response:
        raise ValueError("Response token IDs changed")
    boundary = tokenizer.encode(BODY_HEADER, add_special_tokens=False)
    return old_prefix + boundary, body


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, required=True)
    args = parser.parse_args()
    job = json.loads(args.config.read_text())
    output = Path(os.environ["TASK_OUTPUT_DIR"])
    source = Path(job["original_reference_scores"])
    originals = {}
    for line in source.read_text().splitlines():
        row = json.loads(line)
        key = (row["prompt"], row["response"])
        if key in originals:
            previous = originals[key]
            if any(
                previous[field] != row[field] for field in ["input_ids", "response_ids"]
            ):
                raise ValueError("Conflicting original tokenization")
        originals[key] = row
    validated_template = False

    def encode(tokenizer, prompt, response, limit=2048):
        nonlocal validated_template
        row = originals[prompt, response]
        prefix, body = corrected_ids(
            tokenizer, row["input_ids"], row["response_ids"], response, limit
        )
        if not validated_template:
            marker = "GPTOSS_BOUNDARY_AUDIT_SENTINEL_72e6"
            rendered = tokenizer.apply_chat_template(
                [
                    {"role": "user", "content": prompt},
                    {"role": "assistant", "content": marker},
                ],
                tokenize=False,
                add_generation_prompt=False,
            )
            if rendered.count(marker) != 1:
                raise ValueError("Unexpected completed-assistant template")
            if not rendered.split(marker)[0].endswith(OPEN_HEADER + BODY_HEADER):
                raise ValueError(
                    "Correction does not match tokenizer's assistant template"
                )
            validated_template = True
        return prefix, body

    config = {
        "model": job["model"],
        "tokenizer": job["tokenizer"],
        "responses": job["responses"],
        "output": str(output / "scores.jsonl"),
        "validate_first_score": True,
        "scoring_format": "gptoss-final-body-v1",
        "original_reference_scores_sha256": hashlib.sha256(
            source.read_bytes()
        ).hexdigest(),
        "boundary_wrapper_sha256": hashlib.sha256(
            Path(__file__).read_bytes()
        ).hexdigest(),
    }
    path = output / "scientific_config.json"
    serialized = json.dumps(config, indent=2) + "\n"
    if path.exists() and path.read_text() != serialized:
        raise ValueError("Existing scientific configuration differs")
    path.write_text(serialized)
    setattr(score, "encode", encode)
    sys.argv = [sys.argv[0], "--config", str(path)]
    score.main()
    n = sum(1 for line in (output / "scores.jsonl").open() if line.strip())
    if n != 1600:
        raise ValueError(f"Expected 1600 corrected scores, got {n}")
    (output / "result.json").write_text(
        json.dumps(
            {
                "rows": n,
                "format": config["scoring_format"],
                "score_path": str(output / "scores.jsonl"),
                "answer_keys_read": False,
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
