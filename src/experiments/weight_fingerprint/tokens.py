"""Build the token set shared by all 9 teacher vocabularies and the student bases.

Tokens are matched on their decoded bytes, so byte-level BPE ("Ġ") and
SentencePiece ("▁") spellings of one string line up. Writes
outputs/weight_fingerprint/shared_tokens.json: {repo: [ids...]}, one list per
repo, aligned by position.
Run: uv run --locked python src/experiments/weight_fingerprint/tokens.py
"""

import json

import st

TEACHERS = {
    "large": (
        "mistralai/Mistral-Large-4-1T-A52B",
        "6c0166e17ab8a3d504ff1553804abec9fb0993dc",
    ),
    "beam": (
        "reflection/Beam-1.0-501B-A23B",
        "c44fcf32af1019a6d7761d9bf3488dfec85d0b82",
    ),
    "inkling": (
        "thinkingmachines/Inkling-2-Small",
        "885d78bfca61a7e9a498e33cfa7ad35850533b8c",
    ),
    "muse": (
        "unsloth/Muse-Spark-Open-816B-A42B",
        "49cade7b0c6ed297f0434229ac67eea5f9ae1220",
    ),
    "ergo": ("Amazon-FMR/Ergo", "6c3135eb42c8ef2ae46eb693e1a503f57432ff26"),
    "maverick": (
        "unsloth/Llama-4-Maverick-17B-128E-Instruct",
        "86c5ecb6f2fbddf604c60120125fb202e09f2556",
    ),
    "large3": (
        "mistralai/Mistral-Large-3-675B-Instruct-2512",
        "51330c9da67945183568346369a07be224e5e1b0",
    ),
    "llama405": (
        "SillyTilly/Meta-Llama-3.1-405B-Instruct",
        "baec03fe5ef08f2540d2f68d4c0a0554a1127624",
    ),
    "nemotron": (
        "nvidia/NVIDIA-Nemotron-3-Ultra-550B-A55B-BF16",
        "77df655d5e9f8362164ed14dd8b48f8bce657498",
    ),
}
STUDENT_BASES = {
    "gptoss": ("openai/gpt-oss-20b", "6cee5e81ee83917806bbde320786a8fb61efebee"),
    "gemma": ("google/gemma-4-12B-it", "43c9d014b231474fa7212dbb48a762566c2b255d"),
}


def _byte_decoder() -> dict[str, int]:
    """Inverse of GPT-2's bytes_to_unicode table used by byte-level BPE."""
    bs = [*range(33, 127), *range(161, 173), *range(174, 256)]
    cs = bs[:]
    n = 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + n)
            n += 1
    return {chr(c): b for b, c in zip(bs, cs)}


BYTE_DEC = _byte_decoder()


def vocab_bytes(tok: dict) -> dict[bytes, int]:
    """Decoded bytes -> id for the ordinary (non-special, non-byte-fallback) tokens."""
    special = {t["content"] for t in tok.get("added_tokens", []) if t.get("special")}
    byte_level = "ByteLevel" in json.dumps(
        [tok.get("pre_tokenizer"), tok.get("decoder")]
    )
    out: dict[bytes, int] = {}
    for s, i in tok["model"]["vocab"].items():
        if s in special or (s.startswith("<0x") and s.endswith(">")):
            continue
        if byte_level:
            if any(c not in BYTE_DEC for c in s):
                continue
            b = bytes(BYTE_DEC[c] for c in s)
        else:
            b = s.replace("▁", " ").encode()
        out.setdefault(b, i)
    return out


def load(repo: str, rev: str) -> dict:
    p = st.HDR / f"{repo.replace('/', '__')}@{rev}__tokenizer.json"
    if not p.exists():
        p.write_bytes(st.read(repo, rev, "tokenizer.json"))
    return json.loads(p.read_text())


def main() -> None:
    repos = {**TEACHERS, **STUDENT_BASES}
    vocabs = {k: vocab_bytes(load(*r)) for k, r in repos.items()}
    for k, v in vocabs.items():
        print(f"{k:10s} {len(v):7d} tokens")
    shared = sorted(set.intersection(*(set(v) for v in vocabs.values())))
    # Single bytes and whitespace runs are in every vocabulary for structural
    # reasons, not because of training data; drop them.
    shared = [b for b in shared if len(b) > 1 and b.strip()]
    print("shared", len(shared))
    out = {"strings": [b.decode("utf-8", "replace") for b in shared]}
    out |= {k: [vocabs[k][b] for b in shared] for k in repos}
    (st.OUT / "shared_tokens.json").write_text(json.dumps(out))


if __name__ == "__main__":
    main()
