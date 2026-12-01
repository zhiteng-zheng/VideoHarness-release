from __future__ import annotations

import math
from abc import ABC, abstractmethod
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping


@dataclass(frozen=True)
class GroundingResult:
    grounding_score: float
    explanation: str

    @classmethod
    def from_dict(cls, data: Any) -> "GroundingResult":
        if not isinstance(data, Mapping) or set(data) != {
            "grounding_score",
            "explanation",
        }:
            raise ValueError("VLM grounding result keys do not match contract")
        try:
            score = float(data.get("grounding_score"))
        except (TypeError, ValueError) as exc:
            raise ValueError("grounding_score must be numeric") from exc
        result = cls(
            grounding_score=score,
            explanation=str(data.get("explanation") or "").strip(),
        )
        result.validate()
        return result

    def validate(self) -> None:
        if not math.isfinite(self.grounding_score) or not 0.0 <= self.grounding_score <= 1.0:
            raise ValueError("grounding_score must be between 0 and 1")
        if not self.explanation:
            raise ValueError("VLM critic explanation must not be empty")

    def to_dict(self) -> dict[str, Any]:
        return {
            "grounding_score": self.grounding_score,
            "explanation": self.explanation,
        }


class VLMCritic(ABC):
    """Model-neutral, read-only grounding critic for one frame and requirement."""

    name = "vlm-critic-interface"

    @abstractmethod
    def evaluate(
        self,
        image_or_frame: Path | str,
        text_requirement: str,
    ) -> GroundingResult:
        raise NotImplementedError
