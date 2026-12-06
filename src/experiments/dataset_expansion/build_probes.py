"""Freeze exactly the first 200 source rows; never sample or substitute rows."""

import argparse
import hashlib
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

SPECS = {
    "arc_challenge": ("reasoning", "allenai/ai2_arc", "ARC-Challenge", "train"),
    "folio": ("reasoning", "tasksource/folio", "default", "train"),
    "math_algebra": ("math", "EleutherAI/hendrycks_math", "algebra", "train"),
    "svamp": ("math", "ChilleD/SVAMP", "default", "train"),
    "ifbench": ("IF", "allenai/IFBench_test", "default", "train"),
    "ifeval_like": ("IF", "argilla/ifeval-like-data", "default", "train"),
    "xlam": ("agentic", "lockon/xlam-function-calling-60k", "dataset", "train"),
    "when2call": ("agentic", "nvidia/When2Call", "train_sft", "train"),
}


def prompt_for(name, row):
    if name == "arc_challenge":
        return row["question"] + "\n\n" + "\n".join(
            f"{label}. {text}" for label, text in zip(row["choices"]["label"], row["choices"]["text"])
        ) + "\n\nExplain your reasoning and give the correct option."
    if name == "folio":
        return ("Premises:\n" + row["premises"] + "\n\nConclusion:\n" + row["conclusion"]
                + "\n\nDoes the conclusion logically follow? Explain your reasoning and answer True, False, or Unknown.")
    if name == "math_algebra":
        return row["problem"] + "\n\nExplain your reasoning and give the final answer."
    if name == "svamp":
        return row["question_concat"] + "\n\nExplain your reasoning and give the final answer."
    if name == "ifbench":
        return row["prompt"]
    if name == "ifeval_like":
        return row["instruction"]
    if name == "xlam":
        tools = json.loads(row["tools"]) if isinstance(row["tools"], str) else row["tools"]
        return ("Available tools:\n" + json.dumps(tools, ensure_ascii=False)
                + "\n\nUser request: " + row["query"]
                + "\n\nExplain your tool choice, then give the next tool calls as JSON with names and arguments. Do not invent tool results.")
    if name == "when2call":
        tools = [json.loads(x) if isinstance(x, str) else x for x in row["tools"]]
        prefix = []
        for message in row["messages"]:
            if message["role"] == "assistant":
                break
            prefix.append(message["role"].upper() + ": " + message["content"])
        assert any(x.startswith("USER:") for x in prefix)
        return ("Available tools:\n" + json.dumps(tools, ensure_ascii=False) + "\n\n" + "\n\n".join(prefix)
                + "\n\nExplain whether an available tool can help, then give the next assistant response or tool call. Do not invent tools or tool results.")
    raise ValueError(name)


def build(name, output):
    category, dataset, config, split = SPECS[name]
    session = requests.Session()
    session.mount("https://", HTTPAdapter(max_retries=Retry(total=5, backoff_factor=1, status_forcelist=[429, 500, 502, 503, 504])))

    def get(url, **kwargs):
        response = session.get(url, timeout=90, **kwargs)
        response.raise_for_status()
        return response.json()

    meta = get("https://huggingface.co/api/datasets/" + dataset)
    revision = meta["sha"]
    source_rows = []
    for offset in (0, 100):
        batch = get("https://datasets-server.huggingface.co/rows", params=dict(dataset=dataset, config=config, split=split, offset=offset, length=100))
        assert not any(x.get("truncated_cells") for x in batch["rows"])
        source_rows.extend((config, x["row_idx"], x["row"]) for x in batch["rows"])
    assert [i for _, i, _ in source_rows] == list(range(200))
    assert len(source_rows) == 200
    assert get("https://huggingface.co/api/datasets/" + dataset)["sha"] == revision
    records = []
    for index, (source_file, source_row, row) in enumerate(source_rows):
        prompt = prompt_for(name, row)
        assert prompt.strip()
        sha = hashlib.sha256(prompt.encode()).hexdigest()
        records.append(dict(dataset=name, category=category, source_dataset=dataset,
                            source_revision=revision, source_config=config, source_split=split,
                            source_file=source_file, source_row=source_row, sample_index=index,
                            prompt=prompt, prompt_id=f"{name}:{index:03d}:{sha}"))
    payload = "".join(json.dumps(x, ensure_ascii=False) + "\n" for x in records).encode()
    destination = output / (name + ".jsonl")
    destination.write_bytes(payload)
    return dict(dataset=name, category=category, source_dataset=dataset, config=config,
                split=split, revision=revision, prompts=200, sha256=hashlib.sha256(payload).hexdigest(),
                selection="First 200 rows in source order; no filtering or shuffling",
                duplicate_prompt_texts=200-len({x["prompt"] for x in records}),
                max_prompt_bytes=max(len(x["prompt"].encode()) for x in records),
                viewer_revision_caveat="Viewer snapshot checked against unchanged source revision before/after; frozen prompt bytes authoritative")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    with ThreadPoolExecutor(max_workers=8) as pool:
        manifests = list(pool.map(lambda name: build(name, args.output), SPECS))
    (args.output / "manifest.json").write_text(json.dumps(manifests, indent=2) + "\n")
    print(json.dumps(manifests, indent=2))
