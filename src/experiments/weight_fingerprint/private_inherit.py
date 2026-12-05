"""Turn private_scan.json into per-student weight-space facts for the predictors.

- untrained: mid-layer tensor byte-identical to the base -> empty key.
- twin: a public student whose edit is near-parallel (raw cosine >= 0.98) and of
  similar size (ratio 0.8-1.25); the private student inherits its key, with token
  amounts scaled by (edit ratio)^2. The residual cosine (family mean edit removed,
  computed exactly from the Gram matrix) is reported as a check.
- group: students linked by raw cosine >= 0.98 share an id (same training run).
- est_total_tokens: (rel edit)^2 times the family's public calibration; Gemma-31B
  public pair gives the clean check (1000M vs 200M, edit ratio 2.4, sqrt(5) = 2.24).
Public keys are read from outputs/weight_fingerprint/keys (opened at the user's
request). Output: private_inherit.json.
Run: uv run --locked python src/experiments/weight_fingerprint/private_inherit.py
"""

import json
from pathlib import Path

import numpy as np
import st

TWIN_COS, RATIO = 0.98, (0.8, 1.25)
HERE = Path(__file__).parent


def key(sid: str) -> dict:
    return json.loads((st.OUT / "keys" / f"{sid[:6]}.json").read_text())


def total(k: dict) -> float:
    return sum(v for cap in k["token_ground_truth"].values() for v in cap.values())


def residual_cos(cos: dict, rel: dict, ids: list[str]) -> np.ndarray:
    n = np.array([rel[s] for s in ids])
    g = np.array([[cos[a][b] for b in ids] for a in ids]) * np.outer(n, n)
    h = np.eye(len(ids)) - 1 / len(ids)
    g = h @ g @ h
    d = np.sqrt(np.clip(np.diag(g), 1e-30, None))
    return g / np.outer(d, d)


def groups(cos: dict, ids: list[str]) -> dict[str, int]:
    gid = {s: i for i, s in enumerate(ids)}
    for a in ids:
        for b in ids:
            if cos[a][b] >= TWIN_COS and gid[a] != gid[b]:
                old, new = gid[b], gid[a]
                gid = {s: new if g == old else g for s, g in gid.items()}
    names = {g: i for i, g in enumerate(sorted(set(gid.values())))}
    return {s: names[g] for s, g in gid.items()}


def main() -> None:
    scan = json.loads((HERE / "private_scan.json").read_text())
    out = {}
    for fam, f in scan.items():
        rel, cos, public = f["rel_edit"], f["cos"], set(f["public"])
        live = [s for s in rel if rel[s] > 0]
        res = residual_cos(cos, rel, live) if len(live) > 2 else None
        gid = groups(cos, live)
        calib = [total(key(s)) / rel[s] ** 2 for s in public if s in live]
        k = float(np.exp(np.mean(np.log(calib)))) if calib else None
        for s in rel:
            row: dict = {"family": fam, "public": s in public, "rel_edit": rel[s]}
            if rel[s] == 0:
                row.update(untrained=True, inherited_key={"ground_truth": {}})
                out[s] = row
                continue
            row.update(untrained=False, group=f"{fam}-{gid[s]}")
            if k:
                row["est_total_tokens_M"] = k * rel[s] ** 2
            twins = [
                (cos[s][p], p)
                for p in public
                if p != s and p in live and RATIO[0] <= rel[s] / rel[p] <= RATIO[1]
            ]
            best = max(twins, default=None)
            if best and best[0] >= TWIN_COS and not row["public"]:
                c, p = best
                scale = (rel[s] / rel[p]) ** 2
                kp = key(p)
                row.update(
                    twin=p,
                    twin_cos=c,
                    twin_residual_cos=float(res[live.index(s), live.index(p)])
                    if res is not None
                    else None,
                    inherited_key={
                        "ground_truth": kp["ground_truth"],
                        "token_ground_truth": {
                            cap: {t: v * scale for t, v in v_.items()}
                            for cap, v_ in kp["token_ground_truth"].items()
                        },
                    },
                )
            out[s] = row
    (HERE / "private_inherit.json").write_text(json.dumps(out, indent=1))
    for s, r in sorted(out.items(), key=lambda x: (x[1]["family"], -x[1]["rel_edit"])):
        if r["public"]:
            continue
        tag = (
            "UNTRAINED"
            if r["untrained"]
            else f"twin {r['twin'][:6]} cos {r['twin_cos']:.3f} "
            f"res {r['twin_residual_cos']:+.2f}"
            if "twin" in r
            else ""
        )
        est = r.get("est_total_tokens_M")
        est_s = f"est {est:6.0f}M" if est else " " * 11
        print(f"{r['family']:7s} {s[:6]} {r.get('group', ''):10s} {est_s} {tag}")


if __name__ == "__main__":
    main()
