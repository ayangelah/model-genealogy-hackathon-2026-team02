"""Paired teacher NLL ranking and per-prompt win counts; CPU-only and import-safe."""

from common import TEACHERS


def summarize(student_rows, reference_rows, prompts):
    def index(rows):
        result = {(r["teacher"], r["prompt_id"]): r for r in rows}
        if len(result) != len(rows):
            raise ValueError("Duplicate scores")
        return result

    student, reference = index(student_rows), index(reference_rows)
    common = [
        p
        for p in prompts
        if all((t, p) in student and (t, p) in reference for t in TEACHERS)
    ]
    if not common:
        return dict(n=0, expected=len(prompts), rankings=[])
    values = {t: [] for t in TEACHERS}
    wins = dict.fromkeys(TEACHERS, 0)
    ties = dict.fromkeys(TEACHERS, 0)
    for p in common:
        drops = {}
        for t in TEACHERS:
            s, r = student[t, p], reference[t, p]
            for key in [
                "input_ids_sha256",
                "response_ids_sha256",
                "response_sha256",
                "tokenizer",
                "response_tokens",
            ]:
                if s[key] != r[key]:
                    raise ValueError("Mismatched pair: " + key)
            drops[t] = r["nll"] - s["nll"]
            values[t].append(s["nll"])
        best = max(drops.values())
        leaders = [t for t, v in drops.items() if abs(v - best) <= 1e-8]
        for t in leaders:
            (wins if len(leaders) == 1 else ties)[t] += 1
    ranks = []
    for t in TEACHERS:
        drop = sum(reference[t, p]["nll"] - student[t, p]["nll"] for p in common) / len(
            common
        )
        ranks.append(
            dict(
                teacher=t,
                mean_nll_drop=drop,
                mean_student_nll=sum(values[t]) / len(common),
                wins=wins[t],
                tied_wins=ties[t],
            )
        )
    ranks.sort(key=lambda x: -x["mean_nll_drop"])
    for r in ranks:
        r["rank"] = 1 + sum(
            x["mean_nll_drop"] > r["mean_nll_drop"] + 1e-8 for x in ranks
        )
    return dict(n=len(common), expected=len(prompts), rankings=ranks)
