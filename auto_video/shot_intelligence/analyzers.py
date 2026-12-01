from __future__ import annotations

import importlib
from typing import Any, Protocol, Sequence, runtime_checkable

from .schema import FrameSample, VisualAnalysis


class ConservativeVisualExclusionError(RuntimeError):
    """Provider rejection eligible for bounded, exact-hash shot exclusion."""

    def __init__(
        self,
        message: str,
        *,
        reason_code: str,
        provider_error_code: int | None = None,
        shot_ids: Sequence[str] = (),
    ) -> None:
        super().__init__(message)
        self.reason_code = reason_code
        self.provider_error_code = provider_error_code
        self.shot_ids = tuple(dict.fromkeys(str(value) for value in shot_ids))


class FramePolicyExclusionError(ConservativeVisualExclusionError):
    """A refused batch localized to exact sampled frames in its source shots."""

    def __init__(
        self,
        rejected_frames: dict[str, tuple[int, ...]],
        *,
        provider_error_code: int | None = None,
        reason_code: str = "provider_content_policy_rejection",
    ) -> None:
        if not rejected_frames or any(
            not indices or any(index not in (0, 1, 2) for index in indices)
            for indices in rejected_frames.values()
        ):
            raise ValueError("frame policy exclusion requires sampled frame indices")
        super().__init__(
            "VLM rejected isolated sampled frames",
            reason_code=reason_code,
            provider_error_code=provider_error_code,
            shot_ids=tuple(rejected_frames),
        )
        self.rejected_frames = {
            shot_id: tuple(sorted(set(indices)))
            for shot_id, indices in rejected_frames.items()
        }


@runtime_checkable
class VisualAnalyzer(Protocol):
    """Adapter boundary for a future VLM, OCR and embedding implementation."""

    name: str

    def analyze_frames(self, frames: Sequence[FrameSample]) -> VisualAnalysis:
        """Analyze beginning/middle/ending frames as one temporal shot."""
        ...


class NullVisualAnalyzer:
    """Runnable baseline that preserves unknowns instead of inventing labels."""

    name = "none"

    def analyze_frames(self, frames: Sequence[FrameSample]) -> VisualAnalysis:
        return VisualAnalysis()


def load_analyzer(spec: str | None) -> VisualAnalyzer:
    """
    Load `module:factory` without coupling the catalog pipeline to a VLM vendor.

    The factory may return any object implementing analyze_frames(frames).
    """
    if not spec or spec.strip().lower() in {"none", "null"}:
        return NullVisualAnalyzer()

    module_name, separator, attribute = spec.partition(":")
    if not separator:
        attribute = "create_analyzer"
    module = importlib.import_module(module_name)
    factory: Any = getattr(module, attribute)
    analyzer = factory()
    if not isinstance(analyzer, VisualAnalyzer):
        raise TypeError(
            f"{spec} did not create a VisualAnalyzer-compatible object"
        )
    return analyzer
