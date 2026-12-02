"""Demo checkpoints and the teacher IDs accepted by the demo evaluator."""

from dataclasses import dataclass
from importlib import import_module
from typing import Any


@dataclass(frozen=True)
class StudentModelMetadata:
    id: str
    repo_id: str
    revision: str
    possible_teachers: tuple[str, ...]


DEMO_PUBLIC_A_ID = "demo-public-a"
DEMO_PUBLIC_B_ID = "demo-public-b"
DEMO_PRIVATE_A_ID = "demo-private-a"

DEMO_PUBLIC_A = StudentModelMetadata(
    id=DEMO_PUBLIC_A_ID,
    repo_id="hf-internal-testing/tiny-random-LlamaForCausalLM",
    revision="9fb191250dd56d0ba7ec9785a025ed29c03d5998",
    possible_teachers=("demo-teacher-a", "demo-teacher-b", "demo-teacher-c"),
)
DEMO_PUBLIC_B = StudentModelMetadata(
    id=DEMO_PUBLIC_B_ID,
    repo_id="peft-internal-testing/tiny-random-GPT2LMHeadModel",
    revision="3625d4842c2be15b16e0578acba9d546c7a5597f",
    possible_teachers=("demo-teacher-b", "demo-teacher-c"),
)
DEMO_PRIVATE_A = StudentModelMetadata(
    id=DEMO_PRIVATE_A_ID,
    repo_id="trl-internal-testing/tiny-Qwen3ForCausalLM",
    revision="92ee0a3c801d3ffbec16626c3b9f5fe60e778253",
    possible_teachers=("demo-teacher-a", "demo-teacher-b", "demo-teacher-c"),
)

PUBLIC_MODELS = (DEMO_PUBLIC_A, DEMO_PUBLIC_B)
PRIVATE_MODELS = (DEMO_PRIVATE_A,)
STUDENT_MODELS = {model.id: model for model in (*PUBLIC_MODELS, *PRIVATE_MODELS)}


def load_nnterp_model(model_id: str, *, dispatch: bool = True, **kwargs: Any):
    """Load the pinned checkpoint in nnterp. Loader options pass through to nnterp."""
    model = STUDENT_MODELS[model_id]
    try:
        nnterp = import_module("nnterp")
    except ModuleNotFoundError as error:
        if error.name != "nnterp":
            raise
        raise ModuleNotFoundError(
            "Install model loading with `uv sync --extra models`."
        ) from error

    return nnterp.StandardizedTransformer(
        model.repo_id, revision=model.revision, dispatch=dispatch, **kwargs
    )
