"""Score the weight-reading test against the public keys (pass rule in wsp_test.md).

Input: outputs/weight_fingerprint/wsp/reader.json, letter -> "no signal" or
{teacher: probability}. Run on the team02 server after the reader has answered.
"""

import json

import st
from corpus_fp import auc

WSP = st.OUT / "wsp"
TEACHERS = ["large", "beam", "inkling", "muse", "ergo", "maverick"]
CONTROLS = {"1332faafd21c4f19a6ed208fd74dd9dd", "random-direction"}


def used(sid: str) -> set[str]:
    k = json.loads((st.OUT / "keys" / f"{sid[:6]}.json").read_text())["ground_truth"]
    return {t for cap in k.values() for t, v in cap.items() if v}


def main() -> None:
    label = json.loads((WSP / "labels.json").read_text())
    reader = json.loads((WSP / "reader.json").read_text())
    trained = [s for s in label if s not in CONTROLS]
    truth = {s: used(s) for s in trained}
    pos: dict[str, list[float]] = {"reader": [], "prior": []}
    neg: dict[str, list[float]] = {"reader": [], "prior": []}
    for s in trained:
        r = reader[label[s]]
        others = [o for o in trained if o != s]
        for t in TEACHERS:
            prior = sum(t in truth[o] for o in others) / len(others)
            got = 0.0 if r == "no signal" else float(r.get(t, 0.0))
            side = pos if t in truth[s] else neg
            side["reader"].append(got)
            side["prior"].append(prior)
        print(s[:6], label[s], sorted(truth[s]), r)
    a_reader = auc(pos["reader"], neg["reader"])
    a_prior = auc(pos["prior"], neg["prior"])
    controls = {c: reader[label[c]] for c in CONTROLS}
    passed = a_reader > a_prior and all(v == "no signal" for v in controls.values())
    print(f"reader AUC {a_reader:.3f}  prior AUC {a_prior:.3f}")
    print("controls:", controls)
    print("PASS" if passed else "FAIL")


if __name__ == "__main__":
    main()
