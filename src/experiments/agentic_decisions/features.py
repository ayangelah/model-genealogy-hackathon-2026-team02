"""Discrete decision features of one parsed answer (parse.read output).

Each feature is a short string so a categorical model can count it. The features
describe what the model decided and how it packaged the decision, not its wording:
action, how a call is wrapped, how many calls, looping, prose around the call,
markdown habits, how a request for details is laid out, and the opening move.
"""

import re

STRUCTURED = {"api", "gemma", "oss_functions", "oss_bare"}


def wrap(record: dict) -> str:
    if not record["calls"]:
        return "none"
    env = record["calls"][0]["envelope"]
    if env in STRUCTURED:
        return "structured"
    if ">" in env:
        return "nested"
    return env.replace("+-", "+noargs")


def opener(prose: str) -> str:
    p = prose.strip().lower()
    for pattern, name in (
        (r"^(i'?d be (happy|glad)|happy to)", "happy"),
        (r"^(sure|of course|certainly|absolutely)", "sure"),
        (r"^(i'?m sorry|sorry|unfortunately|i apologi[sz]e)", "sorry"),
        (r"^(i (can'?t|cannot|don'?t|do not|am unable|'m unable))", "cannot"),
        (r"^(to |in order to )", "to"),
        (r"^(i'?ll|i will|let me|i'?m going to)", "will"),
        (r"^(the user|user )", "the_user"),
        (r"^(\d+\.|- |\* |#)", "list"),
        (r"^(\*\*|step)", "heading"),
    ):
        if re.match(pattern, p):
            return name
    return "other" if p else "none"


def length_bucket(n: int) -> str:
    for edge in (0, 80, 250, 600):
        if n <= edge:
            return f"<={edge}"
    return ">600"


def features(record: dict) -> dict[str, str]:
    prose = record["prose"]
    return {
        "action": record["action"],
        "wrap": wrap(record),
        "ncalls": str(min(len(record["calls"]), 2)),
        "loop": str(record["repeats"] > 0),
        "prose_len": length_bucket(len(prose)),
        "bold": str("**" in prose),
        "numbered": str(bool(re.search(r"(^|\s)\d\.\s", prose))),
        "opener": opener(prose),
        "question": str("?" in prose),
    }
