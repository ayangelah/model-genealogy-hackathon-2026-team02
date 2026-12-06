"""Post-hoc within-prompt ranks and wins from frozen reference-normalized scores."""

import collections
import hashlib
import json
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent
DATA = ROOT.parents[2] / "outputs/reference_nll/corrected9"


def summarize_student(probes, teachers):
    totals = {t: {"rank": 0.0, "wins": 0.0, "strict_wins": 0} for t in teachers}
    details = []
    for prompt, scores in sorted(probes.items()):
        if set(scores) != set(teachers):
            raise ValueError("Each prompt must contain every candidate teacher")
        best = max(scores.values())
        winners = [t for t in teachers if scores[t] == best]
        for teacher in teachers:
            score = scores[teacher]
            tied = sum(v == score for v in scores.values())
            rank = 1 + sum(v > score for v in scores.values()) + (tied - 1) / 2
            win = 1 / len(winners) if teacher in winners else 0
            strict = int(len(winners) == 1 and teacher in winners)
            totals[teacher]["rank"] += rank
            totals[teacher]["wins"] += win
            totals[teacher]["strict_wins"] += strict
            details.append(
                {
                    "prompt_id": prompt,
                    "teacher": teacher,
                    "nll_drop": score,
                    "rank": rank,
                    "fractional_win": win,
                    "strict_win": strict,
                    "top_tie_size": len(winners),
                }
            )
    n = len(probes)
    if not n:
        raise ValueError("No prompts")
    summary = [
        {
            "teacher": t,
            "mean_rank": totals[t]["rank"] / n,
            "win_count": totals[t]["wins"],
            "win_rate": totals[t]["wins"] / n,
            "strict_win_count": int(totals[t]["strict_wins"]),
            "n": n,
        }
        for t in teachers
    ]
    summary.sort(key=lambda r: (r["mean_rank"], r["teacher"]))
    return summary, details


def main():
    frozen = json.loads((ROOT / "results_corrected9/rankings.frozen.json").read_text())
    raw = (DATA / "pairs.jsonl").read_bytes()
    assert hashlib.sha256(raw).hexdigest() == frozen["pairs_sha256"]
    manifest = json.loads((ROOT / "manifest_corrected9.json").read_text())
    grouped = collections.defaultdict(lambda: collections.defaultdict(dict))
    for line in raw.splitlines():
        row = json.loads(line)
        scores = grouped[row["student"]][row["prompt_id"]]
        if row["teacher"] in scores:
            raise ValueError("Duplicate paired score")
        scores[row["teacher"]] = row["nll_drop"]
    assert set(grouped) == set(frozen["rankings"])
    summaries: dict[str, Any] = {}
    detailed = []
    for student, probes in grouped.items():
        assert set(probes) == set(manifest["prompt_ids"])
        rows, details = summarize_student(probes, manifest["teachers"])
        detailed.extend({"student": student, **r} for r in details)
        min_rank = min(r["mean_rank"] for r in rows)
        max_wins = max(r["win_count"] for r in rows)
        old = frozen["rankings"][student]
        summaries[student] = {
            "teachers": rows,
            "predictions": {
                "mean_nll_drop": [
                    r["teacher"]
                    for r in old
                    if r["mean_nll_drop"] == old[0]["mean_nll_drop"]
                ],
                "mean_rank": [r["teacher"] for r in rows if r["mean_rank"] == min_rank],
                "most_wins": [r["teacher"] for r in rows if r["win_count"] == max_wins],
            },
        }
    # Predictions use only scores. Labels were seen in the prior analysis.
    keys = json.loads((ROOT / "results_corrected9/evaluation.json").read_text())
    comparison = {}
    for method in ["mean_nll_drop", "mean_rank", "most_wins"]:
        comparison[method] = {
            "distilled_students": 0,
            "any_hits": 0,
            "math_hits": 0,
            "ties": 0,
        }
        for student, result in summaries.items():
            truth = keys["students"][student]
            pred = result["predictions"][method]
            checks = {
                "any_hit": len(pred) == 1 and pred[0] in truth["any_teachers"],
                "math_hit": len(pred) == 1
                and pred[0] in truth["answer_key_teachers"]["math"],
            }
            result.setdefault("evaluation", {})[method] = checks
            if truth["no_teacher_control"]:
                continue
            comparison[method]["distilled_students"] += 1
            comparison[method]["any_hits"] += checks["any_hit"]
            comparison[method]["math_hits"] += checks["math_hit"]
            comparison[method]["ties"] += len(pred) != 1
    details_path = DATA / "prompt_ranks.jsonl"
    details_path.write_text("".join(json.dumps(r) + "\n" for r in detailed))
    result = {
        "analysis": "Post-hoc; keys previously seen; scoring and generation unchanged",
        "input_pairs_sha256": frozen["pairs_sha256"],
        "prompt_ranks_sha256": hashlib.sha256(details_path.read_bytes()).hexdigest(),
        "tie_policy": (
            "Exact-score midranks; split top-1 credit across tied leaders; "
            "no unique prediction for aggregate ties"
        ),
        "comparison": comparison,
        "students": summaries,
    }
    (ROOT / "results_corrected9/prompt_rank_summary.json").write_text(
        json.dumps(result, indent=2) + "\n"
    )
    print(json.dumps(comparison))
    for student, result in summaries.items():
        print(
            student.split("/")[-1][:8],
            json.dumps(result["predictions"]),
            json.dumps(result["teachers"][:3]),
        )


if __name__ == "__main__":
    main()
