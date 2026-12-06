"""Per-teacher CPU concurrency, durable receipts, and rate-limit-only retries."""

import argparse
import json
import os
import random
import signal
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import requests
from common import DATASETS, TEACHERS, append, atomic, digest, read_rows
from concurrency import TeacherLimiter, worker_counts, retry_delay


def generate(root, workers=64, datasets=None, limit=200, balanced=False,
             allow_subset=False, dynamic_workers=False, dataset_order=None):
    datasets = DATASETS if datasets is None else datasets
    assert 1 <= limit <= 200
    expected = len(datasets) * limit * len(TEACHERS)
    root = Path(root)
    output = root / "generation"
    output.mkdir(parents=True, exist_ok=True)
    all_probes = []
    manifests = json.loads((root / "probes/manifest.json").read_text())
    if allow_subset:
        manifests = [m for m in manifests if m["dataset"] in datasets]
    assert {m["dataset"] for m in manifests} == set(datasets)
    for manifest in manifests:
        path = root / "probes" / (manifest["dataset"] + ".jsonl")
        assert digest(path.read_bytes()) == manifest["sha256"]
        probes = read_rows(path)
        assert len(probes) == manifest.get("prompts", len(probes)) and len(probes) >= limit
        all_probes.extend(probes[:limit])
    prompt_ids = {p["prompt_id"] for p in all_probes}
    done_rows = [r for r in read_rows(output / "responses.jsonl") if r["prompt_id"] in prompt_ids]
    done = {(r["teacher"], r["prompt_id"]) for r in done_rows}
    assert len(done_rows) == len(done)
    requested = {
        (r["teacher"], r["prompt_id"]) for r in read_rows(output / "requests.jsonl")
        if r["prompt_id"] in prompt_ids
    }
    retry_allowed = {
        (r["teacher"], r["prompt_id"])
        for r in read_rows(root / "retry_authorizations.jsonl")
        if r["reason"] in {
            "all_recorded_attempts_http_429",
            "user_requested_completion_of_missing_responses",
        }
    }
    held = requested - done - retry_allowed
    # An uncertain request holds only its own pair, never unrelated generation.
    atomic(
        root / "generation_holds.json",
        dict(
            pairs=sorted(held),
            reason="Prior requests without durable usable responses",
            updated=time.time(),
        ),
    )
    if len(done) == expected:
        return True
    authorization = root / "retry_authorizations.jsonl"
    if authorization.exists():
        authorization.rename(
            root / ("retry_authorizations.consumed-" + str(time.time_ns()) + ".jsonl")
        )
    key = os.environ["OPENROUTER_API_KEY"]
    catalog_response = requests.get("https://openrouter.ai/api/v1/models", timeout=60)
    catalog_response.raise_for_status()
    catalog = catalog_response.json()
    atomic(output / "pricing.json", catalog)
    pricing = {r["id"]: r["pricing"] for r in catalog["data"]}
    for teacher in TEACHERS.values():
        assert teacher in pricing
    jobs = [
        (p, t, m)
        for p in all_probes
        for t, m in TEACHERS.items()
        if (t, p["prompt_id"]) not in done | held
    ]
    if dataset_order is not None:
        assert set(dataset_order) == set(datasets) and len(dataset_order) == len(datasets)
        priority = {name: index for index, name in enumerate(dataset_order)}
        jobs.sort(key=lambda j: (priority[j[0]["dataset"]], j[0]["sample_index"], j[1]))
    elif balanced:
        jobs.sort(key=lambda j: (j[0]["sample_index"], j[0]["dataset"], j[1]))
    else:
        random.Random(20261205).shuffle(jobs)
    worst_case = sum(
        (len(p["prompt"].encode()) + 1024) * float(pricing[m]["prompt"])
        + 4096 * float(pricing[m]["completion"])
        for p, _, m in jobs
    )
    limits = worker_counts(workers, active={t for _, t, _ in jobs})
    previous_config = output / "generation_config.json"
    if previous_config.exists():
        atomic(
            output / ("generation_config.before-" + str(time.time_ns()) + ".json"),
            json.loads(previous_config.read_text()),
        )
    atomic(
        output / "generation_config.json",
        dict(
            workers=workers,
            per_teacher_workers=limits,
            dynamic_workers=dynamic_workers,
            dataset_order=dataset_order,
            initial_minimum_interval_seconds=0.5,
            rate_control="double rate every 10 successful seconds; halve rate on 429; honor Retry-After",
            max_tokens=4096,
            temperature=0,
            include_reasoning=True,
            requests=len(jobs),
            prompt_bytes_upper_bound_cost=worst_case,
            providers_fallback=False,
            response_format=(
                "reasoning text followed by final content; separately retained"
            ),
            scoring_response_limit=2048,
        ),
    )
    spent = sum(r["usage"]["cost"] for r in done_rows)
    lock = threading.Lock()
    stop = threading.Event()
    signal.signal(signal.SIGTERM, lambda *_: stop.set())
    signal.signal(signal.SIGINT, lambda *_: stop.set())
    pending = {t: iter([j for j in jobs if j[1] == t]) for t in TEACHERS}
    shared_pending = iter(jobs)
    limiters = {t: TeacherLimiter(0.5) for t in TEACHERS}
    previous_progress = root / "generation_progress.json"
    if previous_progress.exists():
        previous_intervals = json.loads(previous_progress.read_text()).get("per_teacher_minimum_interval", {})
        for teacher, interval in previous_intervals.items():
            limiters[teacher].minimum_interval = interval
    # Preserve all outstanding provider cooldowns across restarts.
    for event in read_rows(output / "rate_limits.jsonl"):
        limiter = limiters[event["teacher"]]
        delay = retry_delay(event.get("retry_after"), now=event["time"])
        remaining = event["time"] + delay - time.time()
        if remaining > 0:
            limiter.blocked_until = max(limiter.blocked_until, time.monotonic() + remaining)
    counts = {d: sum(r["dataset"] == d for r in done_rows) for d in datasets}

    def progress():
        atomic(
            root / "generation_progress.json",
            dict(
                completed=len(done),
                expected=expected,
                target_per_dataset_teacher=limit,
                by_dataset=counts,
                api_cost=spent,
                timestamp=time.time(),
                workers=workers,
                held_requests=len(held),
                per_teacher_minimum_interval={t: limiter.minimum_interval for t, limiter in limiters.items()},
            ),
        )

    def worker(assigned_teacher):
        nonlocal spent
        session = requests.Session()
        while not stop.is_set():
            with lock:
                job = next(shared_pending if dynamic_workers else pending[assigned_teacher], None)
                if job is None:
                    return
                probe, teacher, model = job
                body = dict(
                    model=model,
                    messages=[{"role": "user", "content": probe["prompt"]}],
                    max_tokens=4096,
                    temperature=0,
                    include_reasoning=True,
                    provider={"allow_fallbacks": False},
                )
                append(
                    output / "requests.jsonl",
                    dict(
                        teacher=teacher,
                        prompt_id=probe["prompt_id"],
                        dataset=probe["dataset"],
                        body=body,
                        time=time.time(),
                    ),
                )
            try:
                for attempt in range(720):
                    if not limiters[teacher].wait(stop):
                        return
                    response = session.post(
                        "https://openrouter.ai/api/v1/chat/completions",
                        headers={"Authorization": "Bearer " + key},
                        json=body,
                        timeout=300,
                    )
                    if response.status_code != 429:
                        break
                    with lock:
                        append(
                            output / "rate_limits.jsonl",
                            dict(
                                teacher=teacher,
                                prompt_id=probe["prompt_id"],
                                attempt=attempt,
                                status=429,
                                retry_after=response.headers.get("Retry-After"),
                                time=time.time(),
                            ),
                        )
                    delay = retry_delay(response.headers.get("Retry-After"))
                    limiters[teacher].rate_limited(max(2, delay))
                response.raise_for_status()
                raw = response.json()
                with lock:
                    append(
                        output / "raw_responses.jsonl",
                        dict(
                            teacher=teacher,
                            prompt_id=probe["prompt_id"],
                            dataset=probe["dataset"],
                            raw=raw,
                        ),
                    )
                if raw.get("error") or not raw.get("choices"):
                    raise ValueError(
                        "Provider returned no usable choice; raw receipt saved"
                    )
                message = raw["choices"][0]["message"]
                reasoning = message.get("reasoning") or ""
                if not reasoning:
                    reasoning = "\n".join(
                        x.get("text", "")
                        for x in message.get("reasoning_details", [])
                        if x.get("type") == "reasoning.text"
                    )
                content = message.get("content") or ""
                text = "\n".join(x for x in (reasoning, content) if x)
                if not text or raw.get("usage", {}).get("cost") is None:
                    raise ValueError(
                        "Missing response or billed usage; raw receipt saved"
                    )
                row: dict[str, Any] = dict(
                    probe,
                    teacher=teacher,
                    model=model,
                    response=text,
                    reasoning=reasoning,
                    content=content,
                    reasoning_details=message.get("reasoning_details"),
                    response_sha256=digest(text.encode()),
                    usage=raw["usage"],
                    generation_id=raw["id"],
                    finish_reason=raw["choices"][0]["finish_reason"],
                )
                with lock:
                    append(output / "responses.jsonl", row)
                    append(output / (probe["dataset"] + ".jsonl"), row)
                    spent += row["usage"]["cost"]
                    done.add((teacher, probe["prompt_id"]))
                    counts[probe["dataset"]] += 1
                    progress()
                    limiters[teacher].succeeded()
                    if len(done) % 100 == 0:
                        print(
                            json.dumps(
                                dict(completed=len(done), cost=spent, counts=counts)
                            ),
                            flush=True,
                        )
            except Exception as exc:
                with lock:
                    held.add((teacher, probe["prompt_id"]))
                    append(
                        output / "failures.jsonl",
                        dict(
                            teacher=teacher,
                            prompt_id=probe["prompt_id"],
                            error_type=type(exc).__name__,
                            time=time.time(),
                        ),
                    )
                    atomic(
                        root / "generation_holds.json",
                        dict(
                            pairs=sorted(held),
                            reason="Requests requiring individual reconciliation",
                            updated=time.time(),
                        ),
                    )
                    progress()
                # Preserve this failed pair and keep the worker on its next job.
                continue

    progress()
    with ThreadPoolExecutor(max_workers=workers) as pool:
        futures = [pool.submit(worker, None) for _ in range(workers)] if dynamic_workers else [
            pool.submit(worker, teacher)
            for teacher, count in limits.items()
            for _ in range(count)
        ]
        for future in futures:
            future.result()
    if len(done) != expected or any(n != limit * len(TEACHERS) for n in counts.values()):
        atomic(
            root / "generation_incomplete.json",
            dict(
                completed=len(done),
                held_pairs=sorted(held),
                interrupted=stop.is_set(),
                updated=time.time(),
            ),
        )
        return False
    atomic(
        root / (f"completed/{'-'.join(sorted(datasets))}-{limit}.json" if allow_subset else
                ("generation_complete.json" if limit == 200 else f"generation_complete_{limit}.json")),
        dict(
            responses=expected,
            api_cost=spent,
            sha256=digest((output / "responses.jsonl").read_bytes()),
            datasets={
                d: digest((output / (d + ".jsonl")).read_bytes()) for d in datasets
            },
        ),
    )
    return True


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=64)
    args = parser.parse_args()
    raise SystemExit(0 if generate(args.root, args.workers) else 2)
