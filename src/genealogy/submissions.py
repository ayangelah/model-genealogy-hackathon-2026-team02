"""Submit genealogy forecasts using the team's API key."""

import json
import os
from dataclasses import dataclass
from typing import Literal, NotRequired, TypedDict
from urllib.request import Request, urlopen

Capability = Literal["reasoning", "math", "IF", "agentic"]


class AmountPrediction(TypedDict):
    mean: float
    variance: NotRequired[float]


@dataclass
class DistillationPrediction:
    predictions: dict[str, dict[Capability, dict[str, float | AmountPrediction]]]


class Scores(TypedDict):
    public_score: float
    private_score: NotRequired[float]


def submit(
    prediction: DistillationPrediction,
    *,
    dry_run: bool = True,
    idempotency_key: str | None = None,
) -> Scores:
    """Return the public score, plus the private score for an official entry."""
    base_url = os.environ["GENEALOGY_SERVER_URL"].rstrip("/")
    url = (
        f"{base_url}/v1/submissions?dry_run=true"
        if dry_run
        else f"{base_url}/v1/submissions"
    )
    request = Request(
        url,
        data=json.dumps(prediction.predictions, allow_nan=False).encode(),
        headers={"Content-Type": "application/json"},
    )
    request.add_unredirected_header(
        "Authorization", f"Bearer {os.environ['TEAM_API_KEY']}"
    )
    if idempotency_key is not None and not dry_run:
        request.add_header("Idempotency-Key", idempotency_key)
    with urlopen(request, timeout=30) as response:
        result = json.load(response)
    if dry_run:
        return {"public_score": result["public_score"]}
    return {
        "public_score": result["submission"]["public_score"],
        "private_score": result["submission"]["private_score"],
    }
