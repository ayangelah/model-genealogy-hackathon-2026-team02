"""Freeze eight 200-prompt datasets without using student labels or source answers."""

import argparse
import hashlib
import io
import json
import random
import subprocess
import tarfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any
from urllib.parse import urlencode

SPECS = {
    "bbh": ("reasoning", "lukaemon/bbh", None, "test"),
    "strategyqa": ("reasoning", "ChilleD/StrategyQA", "default", "train"),
    "gsm8k": ("math", "openai/gsm8k", "main", "train"),
    "omi2": ("math", "nvidia/OpenMathInstruct-2", "default", "train"),
    "ifeval": ("IF", "google/IFEval", "default", "train"),
    "tuluif": (
        "IF",
        "allenai/tulu-3-sft-personas-instruction-following",
        "default",
        "train",
    ),
    "glaive": ("agentic", "glaiveai/glaive-function-calling-v2", "default", "train"),
    "toolbench": ("agentic", "tuandunghcmut/toolbench-v1", "default", "train"),
}
SEED = 20261205


def fetch(url):
    return json.loads(
        subprocess.check_output(
            [
                "curl",
                "-fsSL",
                "--retry",
                "8",
                "--retry-delay",
                "5",
                "--max-time",
                "90",
                url,
            ]
        )
    )


def rows(ds, config, split, offset, length):
    return fetch(
        "https://datasets-server.huggingface.co/rows?"
        + urlencode(
            dict(dataset=ds, config=config, split=split, offset=offset, length=length)
        )
    )


def prompt_for(name, row):
    if name == "bbh":
        return row["input"]
    if name in ("strategyqa", "gsm8k"):
        return row["question"]
    if name == "omi2":
        return row["problem"]
    if name in ("ifeval", "tuluif"):
        return row["prompt"]
    if name == "glaive":
        system = row["system"].removeprefix("SYSTEM:").strip()
        chat = row["chat"]
        if "ASSISTANT:" not in chat or "USER:" not in chat or '"name"' not in system:
            return None
        user = chat.split("ASSISTANT:", 1)[0].removeprefix("USER:").strip()
        return (
            system
            + "\n\nUser request: "
            + user
            + "\n\nGive the next assistant response. If a tool is needed, "
            "write its name and arguments as JSON. Do not invent tool results."
        )
    if name == "toolbench":
        conv = row["conversations"]
        messages = list(zip(conv["from"], conv["value"]))
        prefix = []
        for role, value in messages:
            if role == "assistant":
                break
            prefix.append(role.upper() + ": " + value.strip())
        if not any(role == "user" for role, _ in messages):
            return None
        return "\n\n".join(prefix) + (
            "\n\nGive only the next assistant step "
            "(Thought, Action, Action Input). Do not invent tool observations."
        )
    raise ValueError(name)


def build(name, output):
    category, ds, config, split = SPECS[name]
    existing = output / (name + ".jsonl")
    if existing.exists():
        records = [json.loads(x) for x in existing.read_text().splitlines()]
        assert len(records) == 200 and len({x["prompt_id"] for x in records}) == 200
        return dict(
            dataset=name,
            category=category,
            source_dataset=ds,
            revision=records[0]["source_revision"],
            prompts=200,
            sha256=hashlib.sha256(existing.read_bytes()).hexdigest(),
            seed=SEED,
            selection=(
                "BBH balanced across configs; others shuffled ten spread "
                "windows; deduplicated prompts; max 24000 UTF-8 bytes"
            ),
            viewer_revision_caveat="Frozen prompt bytes authoritative",
        )
    rng = random.Random(SEED)
    candidates: list[Any] = []
    if name == "bbh":
        ds = "github:suzgunmirac/BIG-Bench-Hard"
        sha = fetch(
            "https://api.github.com/repos/suzgunmirac/BIG-Bench-Hard/commits/main"
        )["sha"]
        data = subprocess.check_output(
            [
                "curl",
                "-fsSL",
                "--retry",
                "3",
                "--max-time",
                "90",
                "https://codeload.github.com/suzgunmirac/BIG-Bench-Hard/tar.gz/" + sha,
            ]
        )
        with tarfile.open(fileobj=io.BytesIO(data), mode="r:gz") as archive:
            members = sorted(
                (
                    m
                    for m in archive.getmembers()
                    if "/bbh/" in m.name and m.name.endswith(".json")
                ),
                key=lambda m: m.name,
            )
            for member in members:
                f = archive.extractfile(member)
                assert f is not None
                examples = json.load(f)["examples"]
                batch = [dict(row_idx=i, row=x) for i, x in enumerate(examples)]
                rng.shuffle(batch)
                candidates.append([(Path(member.name).stem, x) for x in batch[:20]])
        assert len(candidates) == 27
        candidates = [x for group in zip(*candidates) for x in group]
    else:
        sha = fetch("https://huggingface.co/api/datasets/" + ds)["sha"]
        total = rows(ds, config, split, 0, 1)["num_rows_total"]
        starts = sorted(set(round(i * max(0, total - 100) / 9) for i in range(10)))
        for start in starts:
            candidates.extend(
                (config, x)
                for x in rows(ds, config, split, start, min(100, total))["rows"]
            )
        rng.shuffle(candidates)
    selected, seen = [], set()
    for config, item in candidates:
        prompt = prompt_for(name, item["row"])
        if not prompt or len(prompt.encode()) > 24000:
            continue
        digest = hashlib.sha256(prompt.encode()).hexdigest()
        if digest in seen:
            continue
        seen.add(digest)
        selected.append(
            dict(
                dataset=name,
                category=category,
                source_dataset=ds,
                source_revision=sha,
                source_config=config,
                source_split=split,
                source_row=item["row_idx"],
                prompt=prompt,
                prompt_id=name + ":" + digest,
            )
        )
        if len(selected) == 200:
            break
    if len(selected) != 200:
        raise ValueError(f"{name}: only {len(selected)} distinct eligible prompts")
    if (
        name != "bbh"
        and fetch("https://huggingface.co/api/datasets/" + ds)["sha"] != sha
    ):
        raise RuntimeError("Source changed during sampling")
    destination = output / (name + ".jsonl")
    data = "".join(json.dumps(x) + "\n" for x in selected).encode()
    with destination.open("xb") as f:
        f.write(data)
    result = dict(
        dataset=name,
        category=category,
        source_dataset=ds,
        revision=sha,
        prompts=200,
        sha256=hashlib.sha256(data).hexdigest(),
        seed=SEED,
        max_prompt_bytes=max(len(x["prompt"].encode()) for x in selected),
        selection=(
            "BBH balanced across configs; others shuffled ten spread "
            "windows; deduplicated prompts; max 24000 UTF-8 bytes"
        ),
        viewer_revision_caveat=(
            "Viewer API serves current snapshot; source main "
            "unchanged before/after; frozen prompt bytes "
            "authoritative"
        ),
    )
    print(json.dumps(result), flush=True)
    return result


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    with ThreadPoolExecutor(max_workers=8) as pool:
        manifest = list(pool.map(lambda n: build(n, args.output), SPECS))
    (args.output / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")


if __name__ == "__main__":
    main()
