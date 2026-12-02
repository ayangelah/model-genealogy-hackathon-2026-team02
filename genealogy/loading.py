"""Load a causal language model and its optional development ancestry label."""

from pathlib import Path
from typing import cast

from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    PreTrainedModel,
    PreTrainedTokenizerBase,
)

from .ancestry import ModelAncestry


class GenealogyModel(PreTrainedModel):
    """Type for a loaded model with the starter's ancestry attribute."""

    ancestry: ModelAncestry | None


def attach_ancestry(model: PreTrainedModel, ancestry: ModelAncestry) -> None:
    """Attach a development label in memory and in the config used on save."""
    setattr(model, "ancestry", ancestry)
    setattr(model.config, "model_ancestry", ancestry.to_dict())


def load_model(
    model_id: str | Path, *, revision: str | None = None, device: str = "cpu"
) -> tuple[GenealogyModel, PreTrainedTokenizerBase]:
    """Load a local checkpoint or a Hub model pinned to a commit."""
    tokenizer = AutoTokenizer.from_pretrained(model_id, revision=revision)
    if tokenizer is None:
        raise ValueError(f"No tokenizer found for {model_id}")
    model = AutoModelForCausalLM.from_pretrained(model_id, revision=revision)
    model.to(device).eval()
    raw = getattr(model.config, "model_ancestry", None)
    setattr(model, "ancestry", None if raw is None else ModelAncestry.from_dict(raw))
    return cast(GenealogyModel, model), tokenizer
