"""CPU-only strict pairing and calibration-only nonnegative attribution fits."""

import argparse
import importlib
import json
from pathlib import Path
from typing import Any

import numpy as np

nnls = importlib.import_module("scipy.optimize").nnls
TEACHERS = [
    "large",
    "beam",
    "inkling",
    "muse",
    "ergo",
    "maverick",
    "large3",
    "nemotron",
]
DATASETS = {"bbh": "reasoning", "omi2": "math", "ifeval": "IF", "glaive": "agentic"}
PUBLIC = [
    "1332faafd21c4f19a6ed208fd74dd9dd",
    "378bfb1c096146f58c5224584dffc505",
    "d0f25bd646a345d3823c4b1b238c7103",
]
FIELDS = [
    "response_sha256",
    "input_ids_sha256",
    "response_ids_sha256",
    "response_tokens",
]


def fit(a, b, method):
    a, b = np.asarray(a, float), np.asarray(b, float)
    if (
        a.ndim != 2
        or b.shape != (a.shape[0],)
        or not np.isfinite(a).all()
        or not np.isfinite(b).all()
    ):
        raise ValueError("Invalid fingerprint")
    if method == "nearest":
        scales = np.maximum(0, a.T @ b / np.maximum((a * a).sum(axis=0), 1e-30))
        errors = ((a * scales - b[:, None]) ** 2).sum(axis=0)
        w = np.zeros(a.shape[1])
        j = int(np.argmin(errors))
        w[j] = scales[j]
        return w
    if method == "nnls":
        return nnls(a, b, maxiter=10000)[0]
    if method != "sparse":
        raise ValueError(method)
    lam = 0.01 * max(float(np.max(a.T @ b)), 0.0)
    # Cyclic exact coordinate minimization works even for singular dictionaries.
    w = np.zeros(a.shape[1])
    residual = b.copy()
    norms = (a * a).sum(axis=0)
    for _ in range(100000):
        for j in range(len(w)):
            if norms[j] < 1e-30:
                continue
            new = max(0.0, w[j] + (a[:, j] @ residual - lam) / norms[j])
            residual += a[:, j] * (w[j] - new)
            w[j] = new
        g = -a.T @ residual + lam
        kkt = np.max(np.abs(np.where(w > 1e-10, g, np.minimum(g, 0))))
        if kkt < 1e-9:
            return w
    raise RuntimeError("Sparse solver did not satisfy KKT tolerance")


def index_scores(rows, expected):
    indexed = {}
    for r in rows:
        k = (r["teacher"], r["prompt_id"])
        if k not in expected or k in indexed or not np.isfinite(r["nll"]):
            raise ValueError("Unexpected, duplicate or invalid score")
        indexed[k] = r
    if set(indexed) != expected:
        raise ValueError("Incomplete score coverage")
    return indexed


def paired_delta(reference, target, keys):
    values = []
    for k in keys:
        if any(reference[k][f] != target[k][f] for f in FIELDS):
            raise ValueError("Response/token provenance mismatch")
        values.append(reference[k]["nll"] - target[k]["nll"])
    return np.array(values)


def evaluate(bundle):
    output = {}
    for ds, item in bundle["datasets"].items():
        split = item["splits"]
        cal = split["calibration"]
        test = split["test"]
        if len(cal) != 20 or len(test) != 20 or len(set(cal + test)) != 40:
            raise ValueError("Invalid frozen split")
        keys = [(t, p) for p in cal + test for t in TEACHERS]
        scores = {
            name: index_scores(rows, set(keys)) for name, rows in item["scores"].items()
        }
        ref = scores["base"]
        deltas = {
            name: paired_delta(ref, rows, keys).reshape(40, 8)
            for name, rows in scores.items()
        }
        shadow = np.stack([deltas["shadow-" + t] for t in TEACHERS], axis=2)
        a, at = shadow[:20].mean(axis=0), shadow[20:].mean(axis=0)
        result: dict[str, Any] = dict(
            calibration_matrix=a.tolist(),
            test_matrix=at.tolist(),
            condition_number=(
                float(np.linalg.cond(a)) if np.isfinite(np.linalg.cond(a)) else None
            ),
            students={},
            provenance=item.get("provenance", []),
        )
        for student in PUBLIC:
            b, bt = deltas[student][:20].mean(axis=0), deltas[student][20:].mean(axis=0)
            methods = {}
            for method in ["sparse", "nnls", "nearest"]:
                w = fit(a, b, method)
                predicted = None if w.max() < 1e-8 else TEACHERS[int(w.argmax())]
                methods[method] = dict(
                    weights=dict(zip(TEACHERS, w.tolist())),
                    predicted=predicted,
                    calibration_rmse=float(np.sqrt(np.mean((a @ w - b) ** 2))),
                    test_rmse=float(np.sqrt(np.mean((at @ w - bt) ** 2))),
                )
            result["students"][student] = methods
        result["pure_recovery"] = {
            method: {
                t: (lambda w: None if w.max() < 1e-8 else TEACHERS[int(w.argmax())])(
                    fit(a, at[:, j], method)
                )
                for j, t in enumerate(TEACHERS)
            }
            for method in ["sparse", "nnls", "nearest"]
        }
        output[ds] = result
    return output


def main():
    p = argparse.ArgumentParser()
    p.add_argument("bundle", type=Path)
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    result = evaluate(json.loads(args.bundle.read_text()))
    args.output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
