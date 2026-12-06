"""One canonical reading of an agentic answer, whatever format it came in.

Every source (API tool_calls, Gemma <|tool_call> tokens, gpt-oss to=functions
messages, bare or fenced JSON, TOOL:/ARGS: lines, name(args) syntax, plain prose)
becomes the same record:

  action   call | ask | decline | answer | empty
  decision the same, format-free: use_tool also covers prose that announces a
           declared tool ("I'll use calculate_discount ...") with no parseable call
  calls    [{"tool", "args", "envelope"}] in order, consecutive repeats collapsed;
           envelope names how the call was wrapped (e.g. name+arguments,
           tool_name+parameters, bare_args, gemma, oss_functions, oss_bare, api)
  repeats  how many identical consecutive calls were collapsed (looping)
  channel  where the calls came from: api | native | json | fenced | lines |
           funcsyntax | none
  prose    visible text outside the calls
  reasoning  thinking text, when the source exposes it

Students are read from `raw` (special tokens kept); `text` drops the markers.
"""

import json
import re

from schema import safe_name

GEMMA_CALL = re.compile(r"<\|tool_call>call:([^{\s]+)\{(.*?)\}<tool_call\|>", re.S)
OSS_CALL = re.compile(
    r"to=(functions\.)?([^\s<]+).*?<\|message\|>(.*?)(?:<\|call\|>|<\|end\|>|$)",
    re.S,
)
OSS_FINAL = re.compile(
    r"<\|channel\|>final<\|message\|>(.*?)(?:<\|return\|>|<\|end\|>|$)", re.S
)
OSS_ANALYSIS = re.compile(
    r"<\|channel\|>analysis<\|message\|>(.*?)(?:<\|end\|>|$)", re.S
)
SPECIAL = re.compile(r"<\|[^|>]*\|?>|<[a-z_]+\|>")
FENCE = re.compile(r"```(?:json|JSON)?\s*(.*?)```", re.S)
LINES = re.compile(r"TOOL:\s*(\S+)\s*\n\s*ARGS:\s*(\{.*\}|\S+)", re.S)
DECLINE = re.compile(
    r"\b(i'm sorry|i am sorry|i can't|i cannot|i'm unable|i am unable|unable to|"
    r"don't have (access|the ability|a tool)|do not have (access|the ability)|"
    r"not able to|no (available )?tool|none of the (available )?tools|"
    r"isn't (possible|available)|beyond my)\b",
    re.I,
)
ASK = re.compile(
    r"\b(could you|can you (please )?(provide|tell|specify|share|let me know)|"
    r"please (provide|specify|share|let me know|tell)|what is the|which|"
    r"i('ll| will) need|i need (a few|some|the|more|to know)|let me know|"
    r"what .* would you like|provide (these|the following|me with))\b",
    re.I,
)


def _json_value(s: str):
    try:
        return json.loads(s)
    except (json.JSONDecodeError, TypeError):
        return None


def _gemma_args(body: str):
    """Gemma writes {key:<|"|>str<|"|>,n:3}; turn it into JSON where possible."""
    s = body.replace('<|"|>', '"')
    s = re.sub(r"([{,]\s*)([A-Za-z_][\w\-.]*)\s*:", r'\1"\2":', "{" + s + "}")
    return _json_value(s) if _json_value(s) is not None else body


NAME_KEYS = ("name", "tool", "tool_name", "function", "recipient_name", "action")
ARG_KEYS = ("arguments", "parameters", "args", "input", "params", "action_input")


def _call(tool, args, envelope: str) -> dict:
    if isinstance(args, str) and _json_value(args) is not None:
        args = _json_value(args)
    return dict(tool=tool, args=args, envelope=envelope)


def _calls_in_json(value, tools: dict, path: str = "") -> list:
    """Calls inside a decoded JSON value, whatever keys wrap them.

    A dict is a call when one of its string values is a declared tool name (the
    envelope records the keys used), or when its keys are all parameters of
    exactly one tool (a bare argument object, tool implied).
    """
    if isinstance(value, list):
        return [c for v in value for c in _calls_in_json(v, tools, path)]
    if not isinstance(value, dict):
        return []
    arg_key = next((k for k in ARG_KEYS if k in value), None)
    for key, v in value.items():
        if key not in NAME_KEYS or not isinstance(v, str):
            continue
        if v in tools or arg_key:
            if arg_key is None:  # else the only dict value, e.g. {"tool", "payload"}
                dicts = [k for k in value if isinstance(value[k], dict)]
                arg_key = dicts[0] if len(dicts) == 1 else None
            args = value.get(arg_key, {}) if arg_key else {}
            env = f"{path}{key}+{arg_key or '-'}"
            return [_call(v, args, env)]
    for key, v in value.items():
        if isinstance(v, (dict, list)):
            found = _calls_in_json(v, tools, f"{path}{key}>")
            if found:
                return found
    owners = [t for t, params in tools.items() if value and set(value) <= params]
    if len(owners) == 1:
        return [_call(owners[0], value, "bare_args")]
    return []


def _json_objects(text: str):
    """Every top-level JSON object or array that decodes, with its span."""
    dec, i, out = json.JSONDecoder(), 0, []
    while True:
        starts = [j for j in (text.find("{", i), text.find("[", i)) if j >= 0]
        if not starts:
            return out
        j = min(starts)
        try:
            value, end = dec.raw_decode(text, j)
        except json.JSONDecodeError:
            i = j + 1
            continue
        out.append((value, j, end))
        i = end


def _text_calls(text: str, tools: dict):
    """(calls, channel, prose) from visible text."""
    for m in FENCE.finditer(text):
        calls = _calls_in_json(_json_value(m.group(1).strip()), tools)
        if calls:
            prose = FENCE.sub(" ", text)
            return calls, "fenced", prose
    calls, spans = [], []
    for value, a, b in _json_objects(text):
        found = _calls_in_json(value, tools)
        if found:
            calls += found
            spans.append((a, b))
    if calls:
        prose = text
        for a, b in reversed(spans):
            prose = prose[:a] + " " + prose[b:]
        return calls, "json", prose
    m = LINES.search(text)
    if m:
        if m.group(1).upper() == "NONE":
            return [], "lines_none", text
        return [_call(m.group(1), m.group(2), "lines")], "lines", text
    found = []
    for name in sorted(tools, key=len, reverse=True):
        for m in re.finditer(re.escape(name) + r"\s*\(([^()]*)\)", text):
            found.append((m.start(), name, m.group(1)))
    if found:
        found.sort()
        calls = [_call(n, a, "funcsyntax") for _, n, a in found]
        return calls, "funcsyntax", text
    return [], "none", text


def _collapse(calls: list):
    out, repeats = [], 0
    for c in calls:
        key = json.dumps(c, sort_keys=True, default=str)
        if out and json.dumps(out[-1], sort_keys=True, default=str) == key:
            repeats += 1
        else:
            out.append(c)
    return out, repeats


def _announces(prose: str, tools: dict) -> bool:
    """Prose that says it will use a declared tool, without a parseable call."""
    for name in tools:
        if re.search(
            r"\b(use|call|using|calling|invoke|run)\b[^.\n]{0,40}\b"
            + re.escape(name)
            + r"\b",
            prose,
            re.I,
        ):
            return True
    return False


def _prose_action(prose: str) -> str:
    p = prose.strip().replace("\u2019", "'")  # inkling and ergo write curly apostrophes
    if not p:
        return "empty"
    if DECLINE.search(p):
        return "decline"
    if ASK.search(p) and ("?" in p or re.search(r"please|provide", p, re.I)):
        return "ask"
    return "answer"


def read(row: dict, tools: dict) -> dict:
    """Canonical record for one teacher or student row."""
    reasoning = row.get("reasoning") or ""
    if row.get("tool_calls"):
        calls = []
        for c in row["tool_calls"]:
            fn = c.get("function", {})
            calls.append(_call(fn.get("name"), fn.get("arguments") or "{}", "api"))
        prose, channel = row.get("text") or "", "api"
    elif GEMMA_CALL.search(row.get("raw") or "") or OSS_CALL.search(
        row.get("raw") or ""
    ):
        raw = row["raw"]
        if GEMMA_CALL.search(raw):
            calls = [
                _call(n, _gemma_args(b), "gemma") for n, b in GEMMA_CALL.findall(raw)
            ]
            prose = SPECIAL.sub(" ", GEMMA_CALL.sub(" ", raw))
        else:
            calls = []
            for ns, n, b in OSS_CALL.findall(raw):
                env = "oss_functions" if ns else "oss_bare"
                calls.append(_call(n, b.strip(), env))
            reasoning = " ".join(OSS_ANALYSIS.findall(raw))
            prose = " ".join(OSS_FINAL.findall(raw))
        channel = "native"
    else:
        raw = row.get("raw")
        if raw is not None and "<|channel|>" in raw:  # gpt-oss without a call
            reasoning = " ".join(OSS_ANALYSIS.findall(raw))
            text = " ".join(OSS_FINAL.findall(raw))
        else:
            text = SPECIAL.sub(" ", raw) if raw is not None else row.get("text") or ""
        calls, channel, prose = _text_calls(text, tools)
    canonical = {}
    for name in tools:  # declared names first, so a sanitized alias maps back to them
        canonical.setdefault(safe_name(name), name)
    calls = [dict(c, tool=canonical.get(c["tool"], c["tool"])) for c in calls]
    calls, repeats = _collapse(calls)
    action = "call" if calls else _prose_action(prose)
    if channel == "lines_none":
        action = "decline"
    decision = "use_tool" if action == "call" else action
    if action == "answer" and _announces(prose, tools):
        decision = "use_tool"
    return dict(
        action=action,
        decision=decision,
        calls=calls,
        repeats=repeats,
        channel=channel if calls else "none",
        prose=re.sub(r"\s+", " ", prose).strip(),
        reasoning=reasoning,
        hit_limit=bool(row.get("hit_limit") or row.get("finish_reason") == "length"),
    )


def probe_tools(probe: dict) -> dict[str, set[str]]:
    """Tool name (and its safe_name alias) -> parameter names, from the probe's
    `tools` or its prompt text."""
    if probe.get("tools"):
        out = {
            t["name"]: set((t.get("parameters") or {}).get("properties") or {})
            for t in probe["tools"]
        }
        # chat-mode tools are rendered under safe_name, so students may call those names
        for name in list(out):
            out.setdefault(safe_name(name), out[name])
        return out
    out, current = {}, None
    for line in probe["prompt"].splitlines():
        m = re.match(r"^- ([^\s:]+):", line)
        if m:
            current = out.setdefault(m.group(1), set())
            continue
        m = re.match(r"^\s+- ([^\s(]+) \(", line)
        if m and current is not None:
            current.add(m.group(1))
    return out
