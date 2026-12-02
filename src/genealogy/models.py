"""Demo checkpoints and the teacher IDs accepted by the demo evaluator."""

from dataclasses import dataclass
from typing import Any

from nnterp import StandardizedTransformer


@dataclass(frozen=True)
class StudentModelMetadata:
    id: str
    repo_id: str
    revision: str
    possible_teachers: tuple[str, ...]

    def load_model(
        self, *, dispatch: bool = True, **kwargs: Any
    ) -> StandardizedTransformer:
        """Load the pinned checkpoint and pass loader options through to nnterp."""
        return StandardizedTransformer(
            self.repo_id, revision=self.revision, dispatch=dispatch, **kwargs
        )


DEMO_PUBLIC_A_ID = "demo-public-a"
DEMO_PUBLIC_B_ID = "demo-public-b"
DEMO_PRIVATE_A_ID = "demo-private-a"

DEMO_PUBLIC_A = StudentModelMetadata(
    id=DEMO_PUBLIC_A_ID,
    repo_id="HuggingFaceTB/SmolLM2-135M-Instruct",
    revision="12fd25f77366fa6b3b4b768ec3050bf629380bac",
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
