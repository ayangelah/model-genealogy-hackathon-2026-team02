"""Standard Hugging Face models with an optional .ancestry attribute."""

from transformers import AutoModelForCausalLM, AutoTokenizer

from .ancestry import ModelAncestry


def attach_ancestry(model, ancestry: ModelAncestry) -> None:
    """Call before save_pretrained()/push_to_hub() on a labeled dev model."""
    model.ancestry = ancestry
    model.config.model_ancestry = ancestry.to_dict()


def load_model(model_id: str, *, revision: str | None = None, device: str = "cpu"):
    """Load a Hub ID or local directory; pin revision to a commit for replay."""
    tokenizer = AutoTokenizer.from_pretrained(model_id, revision=revision)
    model = AutoModelForCausalLM.from_pretrained(model_id, revision=revision)
    model.to(device).eval()
    raw = getattr(model.config, "model_ancestry", None)
    model.ancestry = None if raw is None else ModelAncestry.from_dict(raw)
    return model, tokenizer
