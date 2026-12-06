"""Blind predictiveness tests (notes/predictiveness.md).

build:   write permuted, prior and pair-swap payloads under outputs/tier2_autoresearch/
run:     dry-run every payload that has no receipt yet (resumable, capped)
analyze: rank and p of the real score among permutations, prior and pair-swap scores
agree:   Spearman agreement between G, H and Tier 1 (no dry runs)

usage: blind.py build | run | analyze | agree
"""

import json
import math
import random
import subprocess
import sys
from pathlib import Path
from statistics import mean, stdev

ROOT = Path(__file__).resolve().parents[3]
PRED = ROOT / "predictions"
OUT = ROOT / "outputs" / "tier2_autoresearch" / "blind"
RECEIPTS = ROOT / "outputs" / "tier01" / "dryruns"
CAPS = ("reasoning", "math", "IF", "agentic")
NULL = ("1332faaf", "f1321ca9")
PAIRS = (("fc7a68f0", "d3b3835d"), ("378bfb1c", "d0f25bd6"), ("397bf05a", "5ea7dcfd"))
FLAT = "fe289b95"
GEMMA31 = ("13b7febb", "7713b7e2")  # the other 13 covered private are Gemma-12B
METHODS = {
    "ifgh": "ens_IF_GH",
    "Gif": "logit_kl_family_only_IF",
    "Hif": "llm_dna_only_IF",
}
# existing receipts holding each method's real score
REAL = {
    "ifgh": "2026-12-05_22:29:26_UTC_ens_IF_GH.json",
    "Gif": "2026-12-05_22:28:54_UTC_logit_kl_family_only_IF.json",
    "Hif": "2026-12-05_22:21:51_UTC_llm_dna_only_IF.json",
}
GATE = "2026-12-05_22:21:48_UTC_gate022.json"
SEEDS = range(20)
MAX_RUNS = 66


def short(sid):
    return sid.split("/")[1][:8]


def public_rows(name):
    """The 9 public students' rows of a prediction file, keyed by full id."""
    st = json.loads((PRED / f"{name}.json").read_text())["students"]
    ids = list(NULL) + [s for p in PAIRS for s in p] + [FLAT]
    rows = {s: st[s] for s in st if short(s) in ids}
    assert len(rows) == 9 and all(len(rows[s][c]) == 8 for s in rows for c in CAPS)
    return rows


def trained(rows):
    return sorted(s for s in rows if short(s) not in NULL)


def permuted(rows, seed):
    rng = random.Random(seed)
    out = json.loads(json.dumps(rows))
    for s in trained(rows):
        teachers = sorted(rows[s]["IF"])
        perm = dict(zip(teachers, rng.sample(teachers, 8)))
        for c in CAPS:
            out[s][c] = {t: rows[s][c][perm[t]] for t in teachers}
    return out


def prior(rows):
    tr = trained(rows)
    out = json.loads(json.dumps(rows))
    for c in CAPS:
        for t in rows[tr[0]][c]:
            m = mean(rows[s][c][t] for s in tr)
            for s in tr:
                out[s][c][t] = m
    return out


def pairswap(rows):
    full = {short(s): s for s in rows}
    out = json.loads(json.dumps(rows))
    for a, b in PAIRS:
        out[full[a]], out[full[b]] = rows[full[b]], rows[full[a]]
    return out


def check(orig, new, kind):
    for s in orig:
        if short(s) in NULL or (short(s) == FLAT and kind != "prior"):
            assert new[s] == orig[s], (kind, s)
        if kind == "perm":
            for c in CAPS:
                assert sorted(new[s][c].values()) == sorted(orig[s][c].values())


def payloads():
    for m, name in METHODS.items():
        rows = public_rows(name)
        for k in SEEDS:
            yield f"blind_perm_{m}_s{k:02d}", rows, permuted(rows, k), "perm"
        yield f"blind_prior_{m}", rows, prior(rows), "prior"
        yield f"blind_pairswap_{m}", rows, pairswap(rows), "swap"


def build():
    (OUT / "payloads").mkdir(parents=True, exist_ok=True)
    n = 0
    for tag, rows, new, kind in payloads():
        check(rows, new, kind)
        doc = {"method": tag, "students": new}
        (OUT / "payloads" / f"{tag}.json").write_text(json.dumps(doc, indent=1))
        n += 1
    print(f"wrote {n} payloads")


def receipt(tag):
    hits = sorted(RECEIPTS.glob(f"*_UTC_{tag}.json"))
    return json.loads(hits[-1].read_text()) if hits else None


def run():
    sent = 0
    for f in sorted((OUT / "payloads").glob("blind_*.json")):
        if receipt(f.stem):
            continue
        assert sent < MAX_RUNS
        r = subprocess.run(
            [sys.executable, ROOT / "src/experiments/tier01/dryrun.py", f]
            + ["--name", f.stem],
            capture_output=True,
            text=True,
        )
        sent += 1
        # only the aggregate is echoed; per-student lines stay in the receipt
        msg = r.stdout.splitlines()[0] if r.returncode == 0 else r.stdout + r.stderr
        print(msg, flush=True)
        if r.returncode:
            sys.exit(1)
    print(f"sent {sent}")


def scores(res):
    per = {short(s): v for s, v in res["result"]["public_student_scores"].items()}
    return res["result"]["public_score"], per


def stats(real, draws):
    return {
        "real": round(real, 4),
        "perm_mean": round(mean(draws), 4),
        "perm_sd": round(stdev(draws), 4),
        "rank": 1 + sum(d > real + 1e-9 for d in draws),
        "p": round((1 + sum(d >= real - 1e-9 for d in draws)) / (len(draws) + 1), 3),
    }


def analyze():
    gate = scores(json.loads((RECEIPTS / GATE).read_text()))
    summary = {"gate022": round(gate[0], 4)}
    for m, name in METHODS.items():
        real = json.loads((RECEIPTS / REAL[m]).read_text())
        rows = public_rows(name)
        assert {s: real["payload"][s] for s in rows} == rows, f"{m} receipt != file"
        r_all, r_per = scores(real)
        perms = [scores(receipt(f"blind_perm_{m}_s{k:02d}")) for k in SEEDS]
        for ps in [p[1] for p in perms]:
            for s in NULL + (FLAT,):
                assert abs(ps[s] - r_per[s]) < 1e-9, (m, s)
        out = {"aggregate": stats(r_all, [p[0] for p in perms])}
        out["per_student"] = {
            s: stats(r_per[s], [p[1][s] for p in perms]) for p in PAIRS for s in p
        }
        pr, swap = receipt(f"blind_prior_{m}"), receipt(f"blind_pairswap_{m}")
        out["prior"] = round(scores(pr)[0], 4)
        out["pairswap"] = round(scores(swap)[0], 4)
        out["prior_per_student"] = {
            s: round(scores(pr)[1][s] - r_per[s], 3) for p in PAIRS for s in p
        }
        out["pairswap_per_student"] = {
            s: round(scores(swap)[1][s] - r_per[s], 3) for p in PAIRS for s in p
        }
        summary[m] = out
    path = Path(__file__).with_name("blind_summary.json")
    path.write_text(json.dumps(summary, indent=1) + "\n")
    print(json.dumps(summary, indent=1))


def ranks(xs):
    order = sorted(range(len(xs)), key=xs.__getitem__)
    r = [0.0] * len(xs)
    i = 0
    while i < len(xs):
        j = i
        while j + 1 < len(xs) and xs[order[j + 1]] == xs[order[i]]:
            j += 1
        for k in range(i, j + 1):
            r[order[k]] = (i + j) / 2
        i = j + 1
    return r


def spearman(a, b):
    ra, rb = ranks(a), ranks(b)
    ma, mb = mean(ra), mean(rb)
    num = sum((x - ma) * (y - mb) for x, y in zip(ra, rb))
    den = math.sqrt(sum((x - ma) ** 2 for x in ra) * sum((y - mb) ** 2 for y in rb))
    return round(num / den, 3) if den else float("nan")


def cells(row, caps=CAPS):
    return [row[c][t] for c in caps for t in sorted(row[c])]


def top(row, k):
    return set(sorted(row["IF"], key=row["IF"].get, reverse=True)[:k])


def overlap(a, b):
    """IF top-1 match (chance 1/8) and top-2 overlap (chance 0.5 of 2)."""
    return int(top(a, 1) == top(b, 1)), len(top(a, 2) & top(b, 2))


def agree():
    G, H, T = (public_rows(n) for n in ("logit_kl_family", "llm_dna", "ens_tier1"))
    full = {short(s): s for s in G}
    gate = scores(json.loads((RECEIPTS / GATE).read_text()))[1]
    ens = scores(json.loads((RECEIPTS / REAL["ifgh"]).read_text()))[1]
    pub = {}
    for p in PAIRS:
        for s in p:
            g, h, t = G[full[s]], H[full[s]], T[full[s]]
            pub[s] = {
                "GH_32": spearman(cells(g), cells(h)),
                "GH_IF": spearman(cells(g, ["IF"]), cells(h, ["IF"])),
                "TG_32": spearman(cells(t), cells(g)),
                "TH_32": spearman(cells(t), cells(h)),
                "TG_IF": spearman(cells(t, ["IF"]), cells(g, ["IF"])),
                "TH_IF": spearman(cells(t, ["IF"]), cells(h, ["IF"])),
                "GH_IF_top1_top2": overlap(g, h),
                "ens_IF_GH_gain": round(ens[s] - gate[s], 2),
            }
    same, diff = [], []
    six = [s for p in PAIRS for s in p]
    for i in six:
        for j in six:
            if i == j:
                continue
            rho = spearman(cells(G[full[i]], ["IF"]), cells(H[full[j]], ["IF"]))
            (same if any({i, j} == set(p) for p in PAIRS) else diff).append(rho)
    Gp = json.loads((PRED / "logit_kl_family_private.json").read_text())
    Hp = json.loads((PRED / "llm_dna_private.json").read_text())["students"]
    priv, priv_top = {}, {}
    for s in sorted(Gp["students"]):
        if short(s) in Gp["covered_IF"] and s in Hp:
            g = cells(Gp["students"][s], ["IF"])
            priv[short(s)] = spearman(g, cells(Hp[s], ["IF"]))
            priv_top[short(s)] = overlap(Gp["students"][s], Hp[s])
    # private Gemma-12B students: G of i against H of j, i != j (same base)
    g12 = [s for s in Gp["students"] if short(s) in priv and short(s) not in GEMMA31]
    mis_rho, mis_top = [], []
    for i in g12:
        for j in g12:
            if i != j:
                gi = Gp["students"][i]
                mis_rho.append(spearman(cells(gi, ["IF"]), cells(Hp[j], ["IF"])))
                mis_top.append(overlap(gi, Hp[j]))
    # pairing-shuffle p for the 12B matched top-2 overlap and Spearman
    def pairing_stats(order):
        pairs = [(Gp["students"][i], Hp[j]) for i, j in zip(g12, order)]
        return (
            mean(overlap(g, h)[1] for g, h in pairs),
            mean(spearman(cells(g, ["IF"]), cells(h, ["IF"])) for g, h in pairs),
        )

    real12 = pairing_stats(g12)
    rng, hits = random.Random(0), [0, 0]
    for _ in range(2000):
        draw = pairing_stats(rng.sample(g12, len(g12)))
        hits = [h + (d >= r - 1e-12) for h, d, r in zip(hits, draw, real12)]
    matched = [pub[s]["GH_IF"] for s in six]
    gains = [pub[s]["ens_IF_GH_gain"] for s in six]
    out = {
        "public": pub,
        "agreement_vs_gain_spearman": {
            k: spearman([pub[s][k] for s in six], gains)
            for k in ("GH_32", "GH_IF", "TG_32", "TH_32", "TG_IF", "TH_IF")
        },
        "public_GH_IF_matched_mean": round(mean(matched), 3),
        "mismatched_GH_IF_same_base_mean": round(mean(same), 3),
        "mismatched_GH_IF_diff_base_mean": round(mean(diff), 3),
        "private_GH_IF": priv,
        "private_GH_IF_mean": round(mean(v for v in priv.values() if v == v), 3),
        "private_GH_IF_top1_top2": priv_top,
        "private_matched_top1_rate": round(mean(v[0] for v in priv_top.values()), 3),
        "private_matched_top2_mean": round(mean(v[1] for v in priv_top.values()), 3),
        "private12B_mismatched_GH_IF_mean": round(mean(mis_rho), 3),
        "private12B_mismatched_top1_rate": round(mean(v[0] for v in mis_top), 3),
        "private12B_mismatched_top2_mean": round(mean(v[1] for v in mis_top), 3),
        "private12B_matched_top2_mean": round(real12[0], 3),
        "private12B_shuffle_p_top2_rho": [round((1 + h) / 2001, 4) for h in hits],
        "private12B_matched_GH_IF_mean": round(
            mean(priv[short(s)] for s in g12), 3
        ),
    }
    path = Path(__file__).with_name("blind_agreement.json")
    path.write_text(json.dumps(out, indent=1) + "\n")
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    {"build": build, "run": run, "analyze": analyze, "agree": agree}[sys.argv[1]]()
