"""Pure-teacher fingerprint recovery and held-out public-student reconstruction."""

import importlib
import json
import time
from typing import Any

import numpy as np
from common import ARTIFACTS, REPO, SOURCE, STUDENTS, TEACHERS, atomic, digest, rows

minimize = importlib.import_module("scipy.optimize").minimize
nnls = importlib.import_module("scipy.optimize").nnls
rankdata = importlib.import_module("scipy.stats").rankdata


def fit(a, b, penalty=0.0):
    a, b = np.asarray(a, float), np.asarray(b, float)
    if not np.isfinite(a).all() or not np.isfinite(b).all():
        raise ValueError("Nonfinite fingerprint")
    if a.ndim != 2 or b.shape != (a.shape[0],):
        raise ValueError("Incompatible fingerprint dimensions")
    if np.linalg.norm(b) < 1e-10:
        return np.zeros(a.shape[1])
    w = nnls(a, b, maxiter=1000)[0]
    if penalty:
        lam = penalty * max(np.max(a.T @ b), 0.0)
        result = minimize(
            lambda x: (
                0.5 * np.sum((a @ x - b) ** 2) + lam * np.sum(x),
                a.T @ (a @ x - b) + lam,
            ),
            w,
            jac=True,
            bounds=[(0, None)] * a.shape[1],
            method="L-BFGS-B",
            options={"ftol": 1e-13, "gtol": 1e-10, "maxiter": 1000},
        )
        if not result.success:
            raise RuntimeError(result.message)
        w = result.x
    return w


def top(values, lower=False):
    v = np.asarray(values)
    if np.max(np.abs(v)) < 1e-10:
        return None
    best = v.min() if lower else v.max()
    indices = np.flatnonzero(np.isclose(v, best, rtol=1e-8, atol=1e-10))
    return TEACHERS[int(indices[0])] if len(indices) == 1 else None


def relative_residual(a, w, b):
    denominator = float(np.linalg.norm(b))
    return (
        float(np.linalg.norm(a @ w - b) / denominator) if denominator > 1e-10 else 0.0
    )


def nearest(a, b):
    scales = np.maximum(0, a.T @ b / np.maximum(np.sum(a * a, axis=0), 1e-30))
    errors = np.linalg.norm(a * scales - b[:, None], axis=0)
    if np.linalg.norm(b) < 1e-10:
        return None
    return top(errors, lower=True)


def main():
    config = json.loads((SOURCE / "config.json").read_text())
    status = json.loads((ARTIFACTS / "status.json").read_text())
    tasks = [t for t in status["tasks"] if t["stage"] == "train"]
    if len(tasks) != 8 or any(t["status"] != "succeeded" for t in tasks):
        raise RuntimeError("Eight completed pure-teacher tasks required")
    ids = config["splits"]["calibration"] + config["splits"]["test"]
    pi, ti = {p: i for i, p in enumerate(ids)}, {t: i for i, t in enumerate(TEACHERS)}
    shadow = np.full((len(ids), 8, 8), np.nan)
    hashes = {}
    provenance = []
    for task in tasks:
        path = ARTIFACTS / "tasks" / task["id"] / "scores.jsonl"
        record = json.loads(path.with_name("result.json").read_text())
        assert digest(path.read_bytes()) == record["scores_sha256"]
        seen = set()
        for r in rows(path):
            key = (r["teacher"], r["prompt_id"])
            if key in seen or r["shadow_teacher"] != task["teacher"]:
                raise ValueError("Duplicate or wrong shadow score")
            seen.add(key)
            signature = (r["response_sha256"], r["response_tokens"])
            if key in hashes and hashes[key] != signature:
                raise ValueError("Mismatched shadow response")
            hashes[key] = signature
            shadow[pi[key[1]], ti[key[0]], ti[task["teacher"]]] = r["nll_drop"]
        assert len(seen) == 576
        provenance.append(
            dict(
                task_id=task["id"],
                teacher=task["teacher"],
                output_dir=task["output_dir"],
                scores_sha256=record["scores_sha256"],
            )
        )
    assert np.isfinite(shadow).all()
    public_path = ARTIFACTS / "public_pairs.jsonl"
    assert digest(public_path.read_bytes()) == config["public_pairs_sha256"]
    public = {s: np.full((len(ids), 8), np.nan) for s in STUDENTS}
    seen = set()
    for r in rows(public_path):
        if r["prompt_id"] not in pi:
            continue
        key = (r["teacher"], r["prompt_id"])
        assert hashes[key] == (r["response_sha256"], r["response_tokens"])
        full = (r["student"], *key)
        assert full not in seen
        seen.add(full)
        public[r["student"]][pi[key[1]], ti[key[0]]] = r["nll_drop"]
    assert all(np.isfinite(x).all() for x in public.values())
    ncal = len(config["splits"]["calibration"])
    a = shadow[:ncal].mean(axis=0)
    atest = shadow[ncal:].mean(axis=0)
    singular = np.linalg.svd(a, compute_uv=False)
    cosine = (a.T @ a) / np.maximum(
        np.outer(np.linalg.norm(a, axis=0), np.linalg.norm(a, axis=0)), 1e-30
    )
    pure = []
    for j, teacher in enumerate(TEACHERS):
        b = atest[:, j]
        w = fit(a, b)
        pure.append(
            dict(
                teacher=teacher,
                raw_nll_top=top(b),
                nearest=nearest(a, b),
                nnls_top=top(w),
                weights=w.tolist(),
                relative_residual=relative_residual(a, w, b),
            )
        )
    output: dict[str, Any] = dict(
        config_sha256=digest((SOURCE / "config.json").read_bytes()),
        teachers=TEACHERS,
        calibration_matrix=a.tolist(),
        test_matrix=atest.tolist(),
        column_cosine=cosine.tolist(),
        singular_values=singular.tolist(),
        condition_number=float(singular[0] / singular[-1])
        if singular[-1] > 0
        else None,
        pure_recovery=pure,
        public={},
        provenance=provenance,
        freeze_time=time.time(),
    )
    rng = np.random.default_rng(config["seed"])
    for student, values in public.items():
        b = values[:ncal].mean(axis=0)
        btest = values[ncal:].mean(axis=0)
        w = fit(a, b)
        sparse = fit(a, b, config["analysis"]["sparse_l1_fraction"])
        draws = []
        heldout_errors = []
        for _ in range(config["analysis"]["bootstrap"]):
            ix = rng.integers(0, ncal, ncal)
            tx = rng.integers(ncal, len(ids), len(ids) - ncal)
            aw = shadow[ix].mean(axis=0)
            bw = values[ix].mean(axis=0)
            wb = fit(aw, bw)
            draws.append(wb)
            heldout_errors.append(
                relative_residual(shadow[tx].mean(axis=0), wb, values[tx].mean(axis=0))
            )
        draws = np.asarray(draws)
        importance = []
        full_error = float(np.linalg.norm(atest @ w - btest))
        for j in range(8):
            keep = np.arange(8) != j
            excluded = fit(a[:, keep], b)
            importance.append(
                float(np.linalg.norm(atest[:, keep] @ excluded - btest)) - full_error
            )
        ranks = np.array([rankdata(-v, method="average") for v in values[ncal:]])
        wins = np.array(
            [
                np.isclose(v, v.max(), rtol=0, atol=1e-12)
                / np.isclose(v, v.max(), rtol=0, atol=1e-12).sum()
                for v in values[ncal:]
            ]
        )
        entry = dict(
            calibration_fingerprint=b.tolist(),
            test_fingerprint=btest.tolist(),
            test_reconstruction=(atest @ w).tolist(),
            weights=w.tolist(),
            weight_ci95=np.quantile(draws, [0.025, 0.975], axis=0).T.tolist(),
            normalized_weights=(w / w.sum()).tolist()
            if w.sum() > 1e-10
            else w.tolist(),
            sparse_weights=sparse.tolist(),
            nnls_top=top(w),
            sparse_top=top(sparse),
            nearest=nearest(a, b),
            raw_nll_top=top(btest),
            prompt_rank_top=top(ranks.mean(axis=0), lower=True)
            if np.linalg.norm(btest) > 1e-10
            else None,
            prompt_win_top=top(wins.mean(axis=0))
            if np.linalg.norm(btest) > 1e-10
            else None,
            test_relative_residual=relative_residual(atest, w, btest),
            test_relative_residual_ci95=np.quantile(
                heldout_errors, [0.025, 0.975]
            ).tolist(),
            test_sparse_relative_residual=relative_residual(atest, sparse, btest),
            leave_teacher_out_test_error_increase=importance,
            bootstrap_top_frequency={
                t: float(np.mean(np.array([top(x) for x in draws], object) == t))
                for t in TEACHERS
            },
        )
        output["public"][student] = entry
    # Freeze predictions before attaching previously exposed labels.
    atomic(SOURCE / "results/frozen.json", output)
    truth = json.loads(
        (
            REPO / "src/experiments/reference_nll/results_corrected9/evaluation.json"
        ).read_text()
    )["students"]
    for student, entry in output["public"].items():
        entry["math_teachers"] = truth[student]["answer_key_teachers"]["math"]
        entry["all_domain_teachers"] = truth[student]["answer_key_teachers"]
        entry["no_teacher_control"] = truth[student]["no_teacher_control"]
    output["frozen_sha256"] = digest((SOURCE / "results/frozen.json").read_bytes())
    atomic(SOURCE / "results/evaluation.json", output)
    print(
        json.dumps(
            {
                s: dict(
                    prediction=r["nnls_top"],
                    math_teachers=r["math_teachers"],
                    test_relative_residual=r["test_relative_residual"],
                )
                for s, r in output["public"].items()
            }
        )
    )


if __name__ == "__main__":
    main()
