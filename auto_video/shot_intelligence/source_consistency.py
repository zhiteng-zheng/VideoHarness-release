from __future__ import annotations

import os
from pathlib import Path
from typing import Protocol

from auto_video.audio_intelligence.transcript_schema import (
    SOURCE_DURATION_TOLERANCE_SECONDS,
)


class _TranscriptLike(Protocol):
    source_id: str | None
    source_video: str
    duration: float


class _ShotCatalogLike(Protocol):
    source_id: str | None
    source_video: str
    source_duration: float


def validate_transcript_shot_catalog_sources(
    transcript: _TranscriptLike,
    catalog: _ShotCatalogLike,
    *,
    require_resolved: bool = False,
) -> None:
    """Validate source identity where Transcript and Shot Catalog first meet.

    Two unresolved legacy artifacts remain valid for the historical single-source
    flow. Mixed resolved/unresolved identity is always ambiguous and rejected.
    Callers preparing a multi-source operation must set ``require_resolved``.
    """

    transcript_source = transcript.source_id
    catalog_source = catalog.source_id
    if transcript_source is None or catalog_source is None:
        if transcript_source != catalog_source:
            raise ValueError(
                "Transcript and ShotCatalog mix resolved and legacy unresolved source identity"
            )
        if require_resolved:
            raise ValueError(
                "multi-source validation requires resolved Transcript and ShotCatalog source_id"
            )
    elif transcript_source != catalog_source:
        raise ValueError(
            "Transcript source_id does not match ShotCatalog source_id: "
            f"{transcript_source!r} != {catalog_source!r}"
        )

    transcript_path = _canonical_runtime_path(transcript.source_video)
    catalog_path = _canonical_runtime_path(catalog.source_video)
    if transcript_path != catalog_path:
        raise ValueError("Transcript and ShotCatalog source_video values identify different inputs")
    if (
        transcript.duration
        > catalog.source_duration + SOURCE_DURATION_TOLERANCE_SECONDS
    ):
        raise ValueError(
            f"Transcript ends at {transcript.duration} beyond ShotCatalog source duration "
            f"{catalog.source_duration}"
        )


def _canonical_runtime_path(value: str) -> str:
    if not isinstance(value, str) or not value:
        raise ValueError("source_video must be a non-empty string")
    return os.path.normcase(str(Path(value).expanduser().resolve()))
