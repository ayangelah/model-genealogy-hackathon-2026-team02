"""Answer extraction shared by run.py and embed.py (no third-party imports)."""

import re

MAXCH = 1500  # ~ Gemma's 400-token budget; keeps length/ending cues comparable
GPTOSS = {"397bf05a", "5ea7dcfd", "base_gptoss"}


def channel(raw: str, name: str) -> str:
    m = re.search(
        rf"<\|channel\|>{name}<\|message\|>(.*?)(?:<\|end\|>|<\|return\|>|<\|start\|>|$)",
        raw,
        re.S,
    )
    return m.group(1).strip() if m else ""


def answer(label: str, rec: dict) -> str:
    if label in GPTOSS:
        return channel(rec["raw"], "final") or channel(rec["raw"], "analysis")
    return rec["text"].strip()
