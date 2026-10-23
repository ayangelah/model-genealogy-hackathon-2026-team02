"""A model points to its teachers, recursively, until models with no teachers."""

from dataclasses import dataclass, replace
from math import isclose, isfinite


@dataclass(frozen=True)
class ModelAncestry:
    model_id: str
    teachers: tuple["ModelAncestry", ...] = ()
    teacher_weights: tuple[float, ...] | None = None
    data_type: str | None = None

    def __post_init__(self):
        if not isinstance(self.model_id, str) or not self.model_id.strip():
            raise ValueError("model_id must be a nonempty string")
        object.__setattr__(self, "teachers", tuple(self.teachers))
        if any(not isinstance(t, ModelAncestry) for t in self.teachers):
            raise ValueError("teachers must contain ModelAncestry objects")
        if len({t.model_id for t in self.teachers}) != len(self.teachers):
            raise ValueError("duplicate direct teacher")
        if self.teacher_weights is not None:
            weights = tuple(self.teacher_weights)
            object.__setattr__(self, "teacher_weights", weights)
            if (
                len(weights) != len(self.teachers)
                or not weights
                or any(not isfinite(w) or w < 0 for w in weights)
                or not isclose(sum(weights), 1.0, abs_tol=1e-6)
            ):
                raise ValueError("teacher_weights must match teachers and sum to 1")
        if self.data_type is not None and not isinstance(self.data_type, str):
            raise ValueError("data_type must be a string or None")

        # Shared ancestors may appear in several branches, but must agree.
        seen = {}

        def visit(node, path):
            if node.model_id in path:
                raise ValueError("ancestry contains a cycle")
            signature = (
                tuple(
                    sorted(
                        (
                            teacher.model_id,
                            None
                            if node.teacher_weights is None
                            else node.teacher_weights[i],
                        )
                        for i, teacher in enumerate(node.teachers)
                    )
                ),
                node.data_type,
            )
            if node.model_id in seen and seen[node.model_id] != signature:
                raise ValueError(f"conflicting ancestry for {node.model_id}")
            seen[node.model_id] = signature
            for teacher in node.teachers:
                visit(teacher, path | {node.model_id})

        visit(self, set())

    def edges(self) -> frozenset[tuple[str, str]]:
        """All directed (student, teacher) edges, counting shared edges once."""
        return frozenset(
            edge
            for teacher in self.teachers
            for edge in ((self.model_id, teacher.model_id), *teacher.edges())
        )

    def for_model(self, model_id: str) -> "ModelAncestry":
        """Copy a reference's predicted genealogy onto a new student."""
        return replace(self, model_id=model_id)

    def to_dict(self) -> dict:
        result = {
            "model_id": self.model_id,
            "teachers": [teacher.to_dict() for teacher in self.teachers],
        }
        if self.teacher_weights is not None:
            result["teacher_weights"] = list(self.teacher_weights)
        if self.data_type is not None:
            result["data_type"] = self.data_type
        return result

    @classmethod
    def from_dict(cls, value: dict) -> "ModelAncestry":
        allowed = {"model_id", "teachers", "teacher_weights", "data_type"}
        if not isinstance(value, dict) or set(value) - allowed:
            raise ValueError("expected an ancestry object with known fields")
        if "model_id" not in value or not isinstance(value.get("teachers", []), list):
            raise ValueError("ancestry requires model_id and a teachers list")
        return cls(
            model_id=value["model_id"],
            teachers=tuple(cls.from_dict(t) for t in value.get("teachers", [])),
            teacher_weights=value.get("teacher_weights"),
            data_type=value.get("data_type"),
        )
