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
