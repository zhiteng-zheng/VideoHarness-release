from __future__ import annotations

import copy
import json
from abc import ABC, abstractmethod
from pathlib import Path
from typing import Any, Mapping, Sequence

from auto_video.source_identity import DEFAULT_SINGLE_SOURCE_ID, validate_source_id

from .transcript_schema import Transcript, TranscriptSegment, build_transcript


class ASRBackend(ABC):
    """Offline-capable backend contract; implementations return timestamped speech."""

    name = "asr-backend"

    @property
    def provenance(self) -> Mapping[str, Any] | None:
        return None

    @abstractmethod
    def transcribe(
        self, source_video: Path
    ) -> Sequence[TranscriptSegment | Mapping[str, Any]]:
        raise NotImplementedError


class LocalASRBackend(ASRBackend):
    """Marker contract for local Whisper, Vosk, or future on-device adapters."""


class FixtureASRBackend(LocalASRBackend):
    name = "deterministic-fixture-asr-v1"

    def __init__(self, segments: Sequence[Mapping[str, Any]] | Path | str) -> None:
        if isinstance(segments, (Path, str)):
            payload = json.loads(
                Path(segments).expanduser().resolve().read_text(encoding="utf-8-sig")
            )
            raw_segments = payload.get("segments") if isinstance(payload, dict) else None
        else:
            raw_segments = list(segments)
        if not isinstance(raw_segments, list) or not raw_segments:
            raise ValueError("fixture ASR requires a non-empty segments array")
        self._segments = tuple(_with_segment_id(row, index) for index, row in enumerate(raw_segments, 1))
        tuple(
            TranscriptSegment.from_dict(
                row,
                allow_legacy_unresolved=True,
                require_explicit_source=False,
            )
            for row in self._segments
        )

    def transcribe(self, source_video: Path) -> Sequence[Mapping[str, Any]]:
        del source_video
        return copy.deepcopy(self._segments)


class ASRPipeline:
    def __init__(self, backend: ASRBackend, *, require_source_file: bool = True) -> None:
        self.backend = backend
        self.require_source_file = require_source_file

    def run(
        self,
        source_video: Path | str,
        *,
        source_id: str = DEFAULT_SINGLE_SOURCE_ID,
    ) -> Transcript:
        source = Path(source_video).expanduser().resolve()
        if self.require_source_file and not source.is_file():
            raise FileNotFoundError(source)
        resolved_source_id = validate_source_id(source_id)
        raw_segments = self.backend.transcribe(source)
        normalized = [
            segment.with_source_id(resolved_source_id)
            if isinstance(segment, TranscriptSegment)
            else TranscriptSegment.from_dict(
                _with_segment_id(segment, index),
                inherited_source_id=resolved_source_id,
                require_explicit_source=False,
            )
            for index, segment in enumerate(raw_segments, 1)
        ]
        return build_transcript(
            source,
            normalized,
            source_id=resolved_source_id,
            backend=self.backend.name,
            provenance=self.backend.provenance,
        )


def _with_segment_id(data: Mapping[str, Any], index: int) -> dict[str, Any]:
    if not isinstance(data, Mapping):
        raise ValueError("ASR segment must be an object")
    row = dict(data)
    row.setdefault("segment_id", f"segment_{index:04d}")
    return row
