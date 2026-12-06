"""Reasoning column from the teammate's finished loss scores. CPU only; DRY RUNS ONLY.

Session 2's scripts under vector_math/bases/ are reused without editing them: their
source is read, the capability is switched from math to reasoning by exact, checked
text substitutions, the output paths are pointed at vector_math/results/reasoning/, and
the result is executed. Nothing under vector_math/bases/ or the teammate's folders is
written.

  reasoning_column.py rank    relative NLL drop per text, bbh + strategyqa pooled
                              (40 prompts) -> results/reasoning/loss_rank.json
  reasoning_column.py grid    calibration by dry run on the seven distilled public
                              students -> results/reasoning/loss_grid.json
                              (needs TEAM_API_KEY; URL is session 2's ?dry_run=true constant)
"""

import sys
from pathlib import Path

VM = Path("/home/team02/model-genealogy/vector_math")
OUT = VM / "results" / "reasoning"


def run_patched(script, subs):
    path = VM / "bases" / script
    src = path.read_text()
    for old, new in subs:
        if src.count(old) != 1:
            raise SystemExit(f"{script}: expected exactly one occurrence of {old!r}, found {src.count(old)}")
        src = src.replace(old, new)
    exec(compile(src, str(path), "exec"), {"__file__": str(path), "__name__": "__main__"})


if sys.argv[1] == "rank":
    run_patched("clay_private.py", [
        ('if r["category"] != "math": continue', 'if r["dataset"] not in ("bbh", "strategyqa"): continue'),
        ('mt = keys.get(name, {}).get("math")', 'mt = keys.get(name, {}).get("reasoning")'),
        ('f"public math={', 'f"public reasoning={'),
        ('(R / "bases/clay_private.json")', '(R / "results/reasoning/loss_rank.json")'),
    ])
elif sys.argv[1] == "grid":
    run_patched("math_column.py", [
        ('LOG = R / "bases/math_column_dryruns.jsonl"', 'LOG = R / "results/reasoning/loss_grid_dryruns.jsonl"'),
        ('(R / "bases/clay_private.json")', '(R / "results/reasoning/loss_rank.json")'),
        ('m = dict(q.get("math", {})); m[order[0]] = p1; m[order[1]] = p2; q["math"] = m',
         'm = dict(q.get("reasoning", {})); m[order[0]] = p1; m[order[1]] = p2; q["reasoning"] = m'),
        ('prior_math={s[8:16]: prior[s][0].get("math", {}) for s in studs}', 'prior_reasoning={s[8:16]: prior[s][0].get("reasoning", {}) for s in studs}'),
        ('(R / "bases/math_column.json")', '(R / "results/reasoning/loss_grid.json")'),
    ])
elif sys.argv[1] == "taught":
    # Does the size of the drop show whether a capability was taught at all? Read-only, CPU.
    import contextlib
    import io
    import json

    CAPS = ["reasoning", "math", "IF", "agentic"]
    rk = {}
    for cap in CAPS:
        with contextlib.redirect_stdout(io.StringIO()):
            run_patched("clay_private.py", [
                ('if r["category"] != "math": continue', f'if r["category"] != "{cap}": continue'),
                ('(R / "bases/clay_private.json")', f'(R / "results/reasoning/taught_rank_{cap}.json")'),
            ])
        rk[cap] = json.loads((OUT / f"taught_rank_{cap}.json").read_text())
    keys = {f.stem[:8]: json.loads(f.read_text())["ground_truth"] for f in (VM / "results/answer_keys").glob("*.json")}
    group = {k.split("/")[1][:8]: v for k, v in json.loads((VM / "results/assembly/assembly_meta.json").read_text())["group_of"].items()}
    rows = {}
    for s in rk["math"]:
        if rk["math"][s]["identical_to_base"] or not all(s in rk[c] for c in CAPS):
            continue
        top, top2 = {}, {}
        for c in CAPS:
            v = sorted(rk[c][s]["relative"].values(), reverse=True)
            top[c], top2[c] = v[0], (v[0] + v[1]) / 2
        taught = {c: sorted(t for t, y in keys[s][c].items() if y) for c in CAPS} if s in keys else None
        rows[s] = dict(private=rk["math"][s]["private"], reference=rk["math"][s]["reference"], group=group.get(s), n={c: rk[c][s]["n_prompts"] for c in CAPS},
                       top=top, top2=top2, taught=taught,
                       ratio={c: top[c] / (sum(top.values()) / 4) for c in CAPS}, ratio2={c: top2[c] / (sum(top2.values()) / 4) for c in CAPS})
    NO_TEACHER = [("397bf05a", "reasoning"), ("5ea7dcfd", "reasoning"), ("fe289b95", "agentic")]
    FULL = ["d3b3835d", "fc7a68f0", "d0f25bd6", "378bfb1c"]
    verdict = {}
    for name in ("ratio", "ratio2"):
        lowest = {s: min(rows[s][name], key=rows[s][name].get) == c for s, c in NO_TEACHER}
        thr = max(rows[s][name][c] for s, c in NO_TEACHER)
        below = [(s, c, rows[s][name][c]) for s in FULL for c in CAPS if rows[s][name][c] <= thr]
        verdict[name] = dict(lowest_in_own_student=lowest, threshold=thr, fully_taught_cells_at_or_below=below, passed=all(lowest.values()) and not below)
    (OUT / "taught_check.json").write_text(json.dumps(dict(rows=rows, verdict=verdict), indent=1))

    def line(s):
        r = rows[s]
        cells = " | ".join(f"{r['top'][c]:.3f} / {r['ratio'][c]:.2f} / {r['ratio2'][c]:.2f}" + ("" if r["taught"] is None else (" (none)" if not r["taught"][c] else "")) for c in CAPS)
        return f"| {s} | {'private ' + str(r['group']) if r['private'] else 'public'} | {r['reference']} | {cells} |"

    print("cells: top relative drop / ratio (top) / ratio (mean of top two); '(none)' = no teacher for that capability")
    print("| student | set | reference | " + " | ".join(CAPS) + " |\n|---|---|---|---|---|---|---|")
    for s in sorted(rows, key=lambda s: (rows[s]["private"], str(rows[s]["group"]), s)):
        print(line(s))
    print(json.dumps(verdict, indent=1))
