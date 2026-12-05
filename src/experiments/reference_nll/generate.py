"""Persist a fixed OMI-2 probe set and every paid teacher response.

Run locally with --env-file .env; keys never appear in artifacts or output.
No retries are automatic: an uncertain billed request requires reconciliation.
"""

import argparse
import hashlib
import json
import os
import shlex
import signal
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import requests

TEACHERS = dict(
    zip(
        ["large", "beam", "inkling", "muse", "ergo", "maverick", "large3", "nemotron"],
        [
            "mistralai/mistral-large-4-0",
            "reflection/beam-1.0-501b-a23b",
            "thinkingmachines/inkling-2-small",
            "meta/muse-spark-open",
            "amazon/ergo-1.0",
            "meta-llama/llama-4-maverick",
            "mistralai/mistral-large-2512",
            "nvidia/nemotron-3-ultra-550b-a55b",
        ],
    )
)


def persist(path, obj):
    with path.open("a") as f:
        f.write(json.dumps(obj) + "\n")
        f.flush()
        os.fsync(f.fileno())


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--env-file", type=Path)
    p.add_argument("--generate", action="store_true")
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--acknowledge-interrupted", action="store_true")
    args = p.parse_args()
    if not 1 <= args.workers <= 64:
        raise ValueError("workers must be between 1 and 64")
    args.output.mkdir(parents=True, exist_ok=True)
    session = requests.Session()
    prompts_path = args.output / "prompts.jsonl"
    if not prompts_path.exists():
        probes = []
        seen = set()
        offset = 0
        while len(probes) < 200:
            r = session.get(
                "https://datasets-server.huggingface.co/rows",
                params={
                    "dataset": "nvidia/OpenMathInstruct-2",
                    "config": "default",
                    "split": "train",
                    "offset": offset,
                    "length": 100,
                },
                timeout=60,
            )
            r.raise_for_status()
            rows = r.json()["rows"]
            if not rows:
                raise RuntimeError("Dataset exhausted")
            for row in rows:
                text = row["row"]["problem"]
                digest = hashlib.sha256(text.encode()).hexdigest()
                if digest in seen:
                    continue
                seen.add(digest)
                probes.append(
                    {
                        "prompt_id": digest,
                        "prompt": text,
                        "dataset": "nvidia/OpenMathInstruct-2",
                        "row_idx": row["row_idx"],
                    }
                )
                if len(probes) == 200:
                    break
            offset += len(rows)
        prompts_path.write_text("".join(json.dumps(x) + "\n" for x in probes))
    probes = [json.loads(x) for x in prompts_path.read_text().splitlines()]
    response_path = args.output / "responses.jsonl"
    done = set()
    spent = 0
    if response_path.exists():
        for line in response_path.read_text().splitlines():
            r = json.loads(line)
            done.add((r["teacher"], r["prompt_id"]))
            spent += r["usage"]["cost"]
    request_path = args.output / "requests.jsonl"
    if request_path.exists():
        requested = {
            (r["teacher"], r["prompt_id"])
            for r in map(json.loads, request_path.read_text().splitlines())
        }
        if requested - done and not args.acknowledge_interrupted:
            raise RuntimeError(
                "Unreconciled requests exist; refusing potentially billed retries"
            )
    catalog = session.get("https://openrouter.ai/api/v1/models", timeout=60).json()
    (args.output / "pricing.json").write_text(json.dumps(catalog))
    prices = {x["id"]: x["pricing"] for x in catalog["data"]}
    print(
        json.dumps({"prompts": len(probes), "completed": len(done), "spent": spent}),
        flush=True,
    )
    if not args.generate:
        return
    values = {}
    values["OPENROUTER_API_KEY"] = os.environ.get("OPENROUTER_API_KEY", "")
    env_lines = args.env_file.read_text().splitlines() if args.env_file else []
    for line in env_lines:
        if "=" in line and not line.lstrip().startswith("#"):
            k, v = line.removeprefix("export ").split("=", 1)
            if k.strip() == "OPENROUTER_API_KEY":
                values[k.strip()] = shlex.split(v)[0]
    if not values["OPENROUTER_API_KEY"]:
        raise ValueError("OPENROUTER_API_KEY is missing")
    headers = {"Authorization": "Bearer " + values["OPENROUTER_API_KEY"]}
    lock = threading.Lock()
    stop = threading.Event()
    signal.signal(signal.SIGTERM, lambda *_: stop.set())
    signal.signal(signal.SIGINT, lambda *_: stop.set())
    reserved = 0.0
    interrupted_path = args.output / "interrupted_requests.json"
    uncertain = 0.0
    if interrupted_path.exists():
        for receipt in json.loads(interrupted_path.read_text()):
            model = receipt["body"]["model"]
            prompt = receipt["body"]["messages"][0]["content"]
            uncertain += (len(prompt.encode()) + 1024) * float(
                prices[model]["prompt"]
            ) + 4096 * float(prices[model]["completion"])
    jobs = iter(
        (probe, teacher, model)
        for probe in probes
        for teacher, model in TEACHERS.items()
        if (teacher, probe["prompt_id"]) not in done
    )

    def worker():
        nonlocal spent, reserved
        while not stop.is_set():
            with lock:
                job = next(jobs, None)
                if job is None:
                    return
                probe, teacher, model = job
                reserve = (len(probe["prompt"].encode()) + 1024) * float(
                    prices[model]["prompt"]
                ) + 4096 * float(prices[model]["completion"])
                if spent + reserved + uncertain + reserve > 16:
                    stop.set()
                    raise RuntimeError("Self-imposed $16 cutoff reached")
                reserved += reserve
                body = {
                    "model": model,
                    "messages": [{"role": "user", "content": probe["prompt"]}],
                    "max_tokens": 4096,
                    "temperature": 0,
                    "include_reasoning": True,
                    "provider": {"allow_fallbacks": False},
                }
                persist(
                    args.output / "requests.jsonl",
                    {"teacher": teacher, "prompt_id": probe["prompt_id"], "body": body},
                )
            try:
                for attempt in range(5):
                    r = requests.post(
                        "https://openrouter.ai/api/v1/chat/completions",
                        headers=headers,
                        json=body,
                        timeout=240,
                    )
                    if r.status_code != 429:
                        break
                    with lock:
                        persist(
                            args.output / "rate_limit_events.jsonl",
                            {
                                "teacher": teacher,
                                "prompt_id": probe["prompt_id"],
                                "attempt": attempt,
                                "status": 429,
                                "time": time.time(),
                            },
                        )
                    delay = min(60, max(2, int(r.headers.get("Retry-After", "10"))))
                    time.sleep(delay)
                r.raise_for_status()
                raw = r.json()
                with lock:
                    persist(
                        args.output / "raw_responses.jsonl",
                        {
                            "teacher": teacher,
                            "prompt_id": probe["prompt_id"],
                            "raw": raw,
                        },
                    )
                if raw.get("error") or not raw.get("choices"):
                    raise RuntimeError(
                        f"Provider returned error {raw.get('error', {}).get('code')}; "
                        f"generation {raw.get('id')} saved for billing reconciliation"
                    )
                message = raw["choices"][0]["message"]
                response = "\n".join(
                    x for x in [message.get("reasoning"), message.get("content")] if x
                )
                if not response or raw.get("usage", {}).get("cost") is None:
                    raise RuntimeError(
                        "Missing response or billed cost; inspect raw receipt"
                    )
                with lock:
                    spent += raw["usage"]["cost"]
                    reserved -= reserve
                    persist(
                        response_path,
                        {
                            **probe,
                            "teacher": teacher,
                            "model": model,
                            "response": response,
                            "response_sha256": hashlib.sha256(
                                response.encode()
                            ).hexdigest(),
                            "usage": raw["usage"],
                            "generation_id": raw["id"],
                            "finish_reason": raw["choices"][0]["finish_reason"],
                        },
                    )
                    done.add((teacher, probe["prompt_id"]))
                    print(
                        json.dumps(
                            {
                                "completed": len(done),
                                "teacher": teacher,
                                "spent": spent,
                                "uncertain_cost_upper_bound": uncertain,
                            }
                        ),
                        flush=True,
                    )
            except BaseException:
                stop.set()
                raise

    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        futures = [pool.submit(worker) for _ in range(args.workers)]
        for future in futures:
            future.result()
    if len(done) != len(probes) * len(TEACHERS):
        raise RuntimeError("Generation incomplete")
    (args.output / "generation_complete.json").write_text(
        json.dumps(
            {
                "responses": len(done),
                "spent": spent,
                "uncertain_cost_upper_bound": uncertain,
                "responses_sha256": hashlib.sha256(
                    response_path.read_bytes()
                ).hexdigest(),
            }
        )
    )


if __name__ == "__main__":
    main()
