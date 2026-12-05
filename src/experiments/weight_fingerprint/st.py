"""Read single tensors or row blocks from Hugging Face safetensors files.

Reads files in place from the shared HF cache when a teammate has already pulled
the pinned revision there; otherwise uses HTTP Range requests. Nothing is ever
written to the cache. Headers, indexes and the transfer log are cached under
outputs/weight_fingerprint/.
"""

import json
import os
import re
import struct
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import requests
from huggingface_hub import get_token

OUT = Path(__file__).resolve().parents[3] / "outputs" / "weight_fingerprint"
HDR = OUT / "hdrcache"
HDR.mkdir(parents=True, exist_ok=True)
LOG = OUT / "xfer.log"

S = requests.Session()
_token = get_token()
if _token:
    S.headers["Authorization"] = f"Bearer {_token}"


def _pace(resp: requests.Response) -> None:
    # HF sends `ratelimit: "bucket";r=<remaining>;t=<seconds to reset>`; anonymous
    # access is ~500 requests per 5 min. Stop before running dry, not after a 429.
    m = re.search(r"r=(\d+);t=(\d+)", resp.headers.get("ratelimit", ""))
    if m and int(m.group(1)) < 25:
        time.sleep(int(m.group(2)) + 1)


def get(url: str, start: int | None = None, end: int | None = None) -> bytes:
    hd = {"Range": f"bytes={start}-{end}"} if start is not None else {}
    for i in range(12):
        try:
            r = S.get(url, headers=hd, timeout=300)
        except requests.RequestException:
            time.sleep(5 * (i + 1))
            continue
        if r.status_code in (429, 500, 502, 503, 504):
            wait = int(r.headers.get("Retry-After") or 0) or 15 * (i + 1)
            time.sleep(min(300, wait))
            continue
        r.raise_for_status()
        _pace(r)
        with open(LOG, "a") as f:
            f.write(f"{len(r.content)}\t{url}\n")
        return r.content
    raise RuntimeError(f"gave up on {url}")


def url(repo: str, rev: str, fn: str) -> str:
    return f"https://huggingface.co/{repo}/resolve/{rev}/{fn}"


def _snapshot(repo: str, rev: str) -> Path | None:
    """The shared HF cache's snapshot of repo@rev, if a teammate already pulled it.

    Read-only: files are opened in place, never copied or modified.
    """
    hub = Path(os.environ.get("HF_HOME", "/home/team02/hf-cache")) / "hub"
    d = hub / f"models--{repo.replace('/', '--')}" / "snapshots" / rev
    return d if d.is_dir() else None


def read(repo: str, rev: str, fn: str, start: int = 0, end: int | None = None) -> bytes:
    """Bytes [start, end] of a repo file: shared cache first, HTTP otherwise."""
    snap = _snapshot(repo, rev)
    if snap and (snap / fn).exists():
        with open(snap / fn, "rb") as f:
            f.seek(start)
            return f.read() if end is None else f.read(end - start + 1)
    if end is None:
        return get(url(repo, rev, fn))
    return get(url(repo, rev, fn), start, end)


def _cache(repo: str, rev: str, what: str) -> Path:
    return HDR / f"{repo.replace('/', '__')}@{rev}__{what.replace('/', '__')}.json"


def header(repo: str, rev: str, fn: str) -> tuple[int, dict]:
    """(byte offset of tensor data, {name: {dtype, shape, data_offsets}})."""
    p = _cache(repo, rev, fn)
    if p.exists():
        off, h = json.loads(p.read_text())
        return off, h
    b = read(repo, rev, fn, 0, 65535)
    n = struct.unpack("<Q", b[:8])[0]
    raw = b[8 : 8 + n] if 8 + n <= len(b) else read(repo, rev, fn, 8, 8 + n - 1)
    h = json.loads(raw)
    h.pop("__metadata__", None)
    p.write_text(json.dumps([8 + n, h]))
    return 8 + n, h


def files(repo: str, rev: str) -> list[str]:
    snap = _snapshot(repo, rev)
    if snap:
        return [str(p.relative_to(snap)) for p in snap.rglob("*") if p.is_file()]
    d = json.loads(get(f"https://huggingface.co/api/models/{repo}/revision/{rev}"))
    return [x["rfilename"] for x in d.get("siblings", [])]


def index(repo: str, rev: str) -> dict[str, str]:
    """Tensor name -> file, from an index json if present, else every header."""
    p = _cache(repo, rev, "INDEX")
    if p.exists():
        return json.loads(p.read_text())
    fs = files(repo, rev)
    for ix in ("model.safetensors.index.json", "consolidated.safetensors.index.json"):
        if ix in fs:
            m = json.loads(read(repo, rev, ix))["weight_map"]
            break
    else:
        shards = [f for f in fs if f.endswith(".safetensors")]
        m = {k: f for f in shards for k in header(repo, rev, f)[1]}
    p.write_text(json.dumps(m))
    return m


ITEM = {"BF16": 2, "F16": 2, "F32": 4}


def _decode(b: bytes, dt: str) -> np.ndarray:
    if dt == "BF16":
        return (np.frombuffer(b, np.uint16).astype(np.uint32) << 16).view(np.float32)
    if dt == "F16":
        return np.frombuffer(b, np.float16).astype(np.float32)
    if dt == "F32":
        return np.frombuffer(b, np.float32).copy()
    raise ValueError(f"cannot decode {dt}")


def meta(repo: str, rev: str, fn: str, name: str) -> dict:
    return header(repo, rev, fn)[1][name]


def read_rows(
    repo: str, rev: str, fn: str, name: str, blocks: list[tuple[int, int]] | None = None
) -> np.ndarray:
    """Whole tensor (blocks=None) or the concatenated row ranges [a, b) as float32."""
    off, h = header(repo, rev, fn)
    t = h[name]
    dt, shape = t["dtype"], t["shape"]
    a0, b0 = t["data_offsets"]
    if blocks is None:
        out = bytearray()
        for s in range(off + a0, off + b0, 64 << 20):
            out += read(repo, rev, fn, s, min(off + b0, s + (64 << 20)) - 1)
        return _decode(bytes(out), dt).reshape(shape)
    rb = int(np.prod(shape[1:])) * ITEM[dt]
    parts = [
        _decode(read(repo, rev, fn, off + a0 + a * rb, off + a0 + b * rb - 1), dt)
        for a, b in blocks
    ]
    return np.concatenate(parts).reshape(-1, *shape[1:])


def select_rows(repo: str, rev: str, fn: str, name: str, ids: list[int]) -> np.ndarray:
    """Rows `ids` (any order) of a 2D tensor, float32.

    Streams the tensor in ~64 MB pieces and keeps only the wanted rows: scattered
    rows cost one request per 64 MB instead of one per row.
    """
    off, h = header(repo, rev, fn)
    t = h[name]
    n, d = t["shape"]
    rb = d * ITEM[t["dtype"]]
    want = np.asarray(ids)
    out = np.empty((len(want), d), np.float32)
    step = max(1, (64 << 20) // rb)
    base = off + t["data_offsets"][0]

    def piece(a: int) -> None:
        b = min(n, a + step)
        hit = np.nonzero((want >= a) & (want < b))[0]
        if len(hit) == 0:
            return
        raw = read(repo, rev, fn, base + a * rb, base + b * rb - 1)
        out[hit] = _decode(raw, t["dtype"]).reshape(-1, d)[want[hit] - a]

    # Four pieces in flight: one stream was CDN-bound at ~3 MB/s.
    with ThreadPoolExecutor(4) as ex:
        list(ex.map(piece, range(0, n, step)))
    return out


def total_gb() -> float:
    if not LOG.exists():
        return 0.0
    return sum(int(line.split("\t")[0]) for line in LOG.open()) / 1e9
