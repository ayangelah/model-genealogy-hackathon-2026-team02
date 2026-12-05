"""Embed every probe answer per model with bge-base (CPU) for LLM-DNA vectors.

usage: embed.py OUT.npz [label=path.jsonl ...]
With no label=path arguments it embeds the frozen tier01 corpus: the 8 teachers
(answer and reasoning trace) and every student/base in corpus.LABELS (gpt-oss: final
channel as answer, analysis channel as reasoning). Extra arguments embed further
generation files (e.g. private students) instead. Writes keys "<label>|<pid>|<kind>"
(kind ans or rsn) and raw (unnormalised) CLS vectors, as llm-dna keeps raw encoder
output. Run with HF_HOME=/home/team02/hf-cache and HF_HUB_CACHE unset (the
server login environment points it elsewhere).
"""

import json
import os
import sys
from pathlib import Path

os.environ["HF_HUB_OFFLINE"] = "1"
import numpy as np  # noqa: E402
import torch  # noqa: E402
from transformers import AutoModel, AutoTokenizer  # noqa: E402

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "tier01"))
sys.path.insert(0, str(HERE.parent / "tier01_style_clf"))
from corpus import model_texts, teacher_texts  # noqa: E402
from text import GPTOSS, MAXCH, answer, channel  # noqa: E402

MODEL = "BAAI/bge-base-en-v1.5"


def corpus_items():
    for t, recs in teacher_texts().items():
        for pid, r in recs.items():
            yield f"teacher_{t}", pid, "ans", r["text"]
            yield f"teacher_{t}", pid, "rsn", r.get("reasoning") or ""
    for lab, recs in model_texts().items():
        for pid, r in recs.items():
            yield lab, pid, "ans", answer(lab, r)
            if lab in GPTOSS:
                yield lab, pid, "rsn", channel(r["raw"], "analysis")


def file_items(specs):
    for spec in specs:
        lab, path = spec.split("=", 1)
        for line in Path(path).read_text().splitlines():
            r = json.loads(line)
            raw = r.get("raw", "")
            if "<|channel|>" not in raw:
                yield lab, r["pid"], "ans", r["text"]
                continue
            # gpt-oss harmony output, split as for the corpus gpt-oss labels
            rsn = channel(raw, "analysis")
            yield lab, r["pid"], "ans", channel(raw, "final") or rsn
            yield lab, r["pid"], "rsn", rsn


def main(out, specs):
    items = [
        (f"{lab}|{pid}|{kind}", txt.strip()[:MAXCH])
        for lab, pid, kind, txt in (file_items(specs) if specs else corpus_items())
        if txt and txt.strip()
    ]
    tok = AutoTokenizer.from_pretrained(MODEL)
    model = AutoModel.from_pretrained(MODEL).eval()
    torch.set_num_threads(64)
    order = sorted(range(len(items)), key=lambda i: len(items[i][1]))
    vecs = np.zeros((len(items), model.config.hidden_size), dtype=np.float32)
    with torch.no_grad():
        for i in range(0, len(order), 64):
            idx = order[i : i + 64]
            b = tok(
                [items[j][1] for j in idx],
                padding=True,
                truncation=True,
                max_length=512,
                return_tensors="pt",
            )
            vecs[idx] = model(**b).last_hidden_state[:, 0].numpy()
    np.savez(out, keys=np.array([k for k, _ in items]), vecs=vecs)
    print("embedded", len(items))


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2:])
