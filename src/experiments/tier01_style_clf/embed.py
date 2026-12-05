"""Embed every teacher/student/base answer with a small open embedding model (CPU).

Writes texts + L2-normalised CLS vectors to an npz that run.py --emb consumes.
Run with the project env and HF_HOME=/home/team02/hf-cache.
"""

import sys
from pathlib import Path

import numpy as np
import torch
from transformers import AutoModel, AutoTokenizer

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tier01"))
from corpus import LABELS, model_texts, teacher_texts  # noqa: E402
from text import MAXCH, answer  # noqa: E402

MODEL = "BAAI/bge-base-en-v1.5"


def main(out):
    T = teacher_texts()
    M = model_texts()
    texts = {r["text"].strip()[:MAXCH] for d in T.values() for r in d.values()}
    texts |= {answer(lab, r)[:MAXCH] for lab in LABELS for r in M[lab].values()}
    texts = sorted(x for x in texts if x)
    tok = AutoTokenizer.from_pretrained(MODEL)
    model = AutoModel.from_pretrained(MODEL).eval()
    torch.set_num_threads(64)
    vecs = []
    with torch.no_grad():
        for i in range(0, len(texts), 64):
            b = tok(
                texts[i : i + 64],
                padding=True,
                truncation=True,
                max_length=512,
                return_tensors="pt",
            )
            v = model(**b).last_hidden_state[:, 0]
            vecs.append(torch.nn.functional.normalize(v, dim=-1).numpy())
    np.savez(out, texts=np.array(texts, dtype=object), vecs=np.concatenate(vecs))
    print("embedded", len(texts))


if __name__ == "__main__":
    main(sys.argv[1])
