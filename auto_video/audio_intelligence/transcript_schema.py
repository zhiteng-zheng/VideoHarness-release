from __future__ import annotations

import hashlib
import json
import math
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any, Mapping, Sequence

from auto_video.source_identity import (
    SourceRegistry,
    make_namespaced_id,
    validate_source_id,
)

TRANSCRIPT_SCHEMA_VERSION = "1.2.0"
LEGACY_TRANSCRIPT_SCHEMA_VERSIONS = frozenset({"1.0.0", "1.1.0"})
SUPPORTED_TRANSCRIPT_SCHEMA_VERSIONS = frozenset(
    {TRANSCRIPT_SCHEMA_VERSION, *LEGACY_TRANSCRIPT_SCHEMA_VERSIONS}
)
SOURCE_DURATION_TOLERANCE_SECONDS = 0.050


def transcript_source_identity_contract(source_id: str) -> dict[str, str]:
    return {
        "source_id": validate_source_id(source_id),
        "schema_version": TRANSCRIPT_SCHEMA_VERSION,
    }


@dataclass(frozen=True)
class TranscriptSegment:
    segment_id: str
    source_id: str | None
    start: float
    end: float
    text: str
    confidence: float
    speaker: str | None = None
    language: str | None = None

    @classmethod
    def from_dict(
        cls,
        data: Any,
        *,
        inherited_source_id: str | None = None,
        allow_legacy_unresolved: bool = False,
        require_explicit_source: bool = True,
    ) -> "TranscriptSegment":
        row = _mapping(data, "transcript segment")
        allowed = {
            "segment_id",
            "source_id",
            "start",
            "end",
            "text",
            "speaker",
            "language",
            "confidence",
        }
        _reject_unknown(row, allowed, "transcript segment")
        if require_explicit_source and "source_id" not in row:
            raise ValueError("transcript segment requires source_id")
        source_id = _source_id(row.get("source_id"), "segment.source_id")
        if source_id is None:
            source_id = inherited_source_id
        elif inherited_source_id is not None and source_id != inherited_source_id:
            raise ValueError("transcript segment source_id does not match Transcript source_id")
        result = cls(
            segment_id=_text(row.get("segment_id")),
            source_id=source_id,
            start=_number(row.get("start"), "segment.start"),
            end=_number(row.get("end"), "segment.end"),
            text=_text(row.get("text")),
            speaker=_optional_text(row.get("speaker")),
            language=_optional_text(row.get("language")),
            confidence=_number(row.get("confidence"), "segment.confidence"),
        )
        result.validate(allow_unresolved=allow_legacy_unresolved)
        return result

    def validate(self, *, allow_unresolved: bool = False) -> None:
        if not self.segment_id or not self.text:
            raise ValueError("transcript segment ID and text must not be empty")
        if self.source_id is None:
            if not allow_unresolved:
                raise ValueError("transcript segment requires a resolved source_id")
        else:
            validate_source_id(self.source_id)
        if self.start < 0 or self.end <= self.start:
            raise ValueError("transcript segment range must be positive and ordered")
        if not 0.0 <= self.confidence <= 1.0:
            raise ValueError("transcript segment confidence must be between 0 and 1")

    @property
    def duration(self) -> float:
        return self.end - self.start

    @property
    def qualified_segment_id(self) -> str:
        if self.source_id is None:
            raise ValueError("legacy unresolved transcript segment has no qualified ID")
        return make_namespaced_id(self.source_id, self.segment_id)

    def with_source_id(self, source_id: str) -> "TranscriptSegment":
        resolved = validate_source_id(source_id)
        if self.source_id is not None and self.source_id != resolved:
            raise ValueError("transcript segment source_id does not match Transcript source_id")
        result = self if self.source_id == resolved else replace(self, source_id=resolved)
        result.validate()
        return result

    def to_dict(self, *, allow_legacy_unresolved: bool = False) -> dict[str, Any]:
        self.validate(allow_unresolved=allow_legacy_unresolved)
        data: dict[str, Any] = {
            "segment_id": self.segment_id,
            "start": self.start,
            "end": self.end,
            "text": self.text,
            "confidence": self.confidence,
        }
        if self.source_id is not None:
            data["source_id"] = self.source_id
        if self.speaker is not None:
            data["speaker"] = self.speaker
        if self.language is not None:
            data["language"] = self.language
        return data


@dataclass(frozen=True)
class Transcript:
    transcript_id: str
    source_id: str | None
    source_video: str
    segments: tuple[TranscriptSegment, ...]
    backend: str = "unknown"
    provenance: dict[str, Any] | None = None
    schema_version: str = TRANSCRIPT_SCHEMA_VERSION

    @classmethod
    def from_dict(cls, data: Any) -> "Transcript":
        row = _mapping(data, "transcript")
        allowed = {
            "schema_version",
            "transcript_id",
            "source_id",
            "source_video",
            "backend",
            "provenance",
            "segments",
        }
        _reject_unknown(row, allowed, "transcript")
        schema_version = _text(row.get("schema_version")) or min(
            LEGACY_TRANSCRIPT_SCHEMA_VERSIONS
        )
        if schema_version not in SUPPORTED_TRANSCRIPT_SCHEMA_VERSIONS:
            raise ValueError("unsupported transcript schema_version")
        is_legacy = schema_version in LEGACY_TRANSCRIPT_SCHEMA_VERSIONS
        if not is_legacy and "source_id" not in row:
            raise ValueError("Transcript 1.2.0 requires source_id")
        source_id = _source_id(row.get("source_id"), "transcript.source_id")
        raw_segments = row.get("segments")
        if not isinstance(raw_segments, list):
            raise ValueError("transcript segments must be an array")
        provenance = row.get("provenance")
        if not raw_segments and not (
            not is_legacy
            and isinstance(provenance, Mapping)
            and provenance.get("speech_status")
            in {"no_speech_detected", "audio_decode_failed"}
            and provenance.get("visual_only_source") is True
        ):
            raise ValueError(
                "empty transcript requires current visual-only provenance"
            )
        if source_id is None and any(
            isinstance(item, Mapping) and "source_id" in item for item in raw_segments
        ):
            raise ValueError(
                "transcript segments cannot declare source_id when Transcript source_id is unresolved"
            )
        result = cls(
            schema_version=schema_version,
            transcript_id=_text(row.get("transcript_id")),
            source_id=source_id,
            source_video=_text(row.get("source_video")),
            backend=_text(row.get("backend")) or "unknown",
            provenance=(
                dict(provenance)
                if isinstance(provenance, Mapping)
                else None
            ),
            segments=tuple(
                TranscriptSegment.from_dict(
                    item,
                    inherited_source_id=source_id,
                    allow_legacy_unresolved=is_legacy and source_id is None,
                    require_explicit_source=not is_legacy,
                )
                for item in raw_segments
            ),
        )
        result.validate()
        return result

    def validate(self) -> None:
        if self.schema_version not in SUPPORTED_TRANSCRIPT_SCHEMA_VERSIONS:
            raise ValueError("unsupported transcript schema_version")
        if self.schema_version == "1.0.0" and self.provenance is not None:
            raise ValueError("Transcript 1.0.0 must not contain production provenance")
        if not self.transcript_id or not self.source_video or not self.backend:
            raise ValueError("transcript identity, source_video, and backend are required")
        is_legacy = self.schema_version in LEGACY_TRANSCRIPT_SCHEMA_VERSIONS
        if self.source_id is None:
            if not is_legacy:
                raise ValueError("current Transcript requires a resolved source_id")
            if any(segment.source_id is not None for segment in self.segments):
                raise ValueError(
                    "legacy unresolved Transcript requires unresolved segment source_id values"
                )
        else:
            validate_source_id(self.source_id)
        ids = [segment.segment_id for segment in self.segments]
        if not self.segments and not (
            self.schema_version == TRANSCRIPT_SCHEMA_VERSION
            and isinstance(self.provenance, Mapping)
            and self.provenance.get("speech_status")
            in {"no_speech_detected", "audio_decode_failed"}
            and self.provenance.get("visual_only_source") is True
        ):
            raise ValueError(
                "empty transcript requires current visual-only provenance"
            )
        if len(ids) != len(set(ids)):
            raise ValueError("transcript segment_id values must be unique")
        previous_end = 0.0
        for segment in self.segments:
            segment.validate(allow_unresolved=is_legacy and self.source_id is None)
            if self.source_id is not None and segment.source_id != self.source_id:
                raise ValueError(
                    "transcript segment source_id does not match Transcript source_id"
                )
            if segment.start < previous_end - 1e-6:
                raise ValueError("transcript segments must be ordered without overlap")
            previous_end = segment.end

    @property
    def duration(self) -> float:
        return self.segments[-1].end if self.segments else 0.0

    @property
    def has_resolved_source_identity(self) -> bool:
        return self.source_id is not None

    def validate_source_registry(self, registry: SourceRegistry) -> None:
        self.validate()
        if self.source_id is None:
            raise ValueError("legacy unresolved Transcript cannot be validated by SourceRegistry")
        source = registry.require(self.source_id)
        # Container/audio time bases and ASR chunk stitching can disagree by
        # roughly one video frame at the tail. Keep this check consistent with
        # transcript-to-catalog validation while still rejecting a real overrun.
        if (
            source.duration is not None
            and self.duration
            > source.duration + SOURCE_DURATION_TOLERANCE_SECONDS
        ):
            raise ValueError(
                f"Transcript ends at {self.duration} beyond {self.source_id} duration "
                f"{source.duration}"
            )

    def to_dict(self) -> dict[str, Any]:
        self.validate()
        allow_unresolved = (
            self.schema_version in LEGACY_TRANSCRIPT_SCHEMA_VERSIONS
            and self.source_id is None
        )
        data = {
            "schema_version": self.schema_version,
            "transcript_id": self.transcript_id,
            "source_video": self.source_video,
            "backend": self.backend,
            "segments": [
                segment.to_dict(allow_legacy_unresolved=allow_unresolved)
                for segment in self.segments
            ],
        }
        if self.source_id is not None:
            data["source_id"] = self.source_id
        if self.provenance is not None:
            data["provenance"] = self.provenance
        return data


def build_transcript(
    source_video: Path | str,
    segments: Sequence[TranscriptSegment | Mapping[str, Any]],
    *,
    source_id: str,
    backend: str,
    provenance: Mapping[str, Any] | None = None,
) -> Transcript:
    resolved_source_id = validate_source_id(source_id)
    parsed = tuple(
        segment.with_source_id(resolved_source_id)
        if isinstance(segment, TranscriptSegment)
        else TranscriptSegment.from_dict(
            segment,
            inherited_source_id=resolved_source_id,
            require_explicit_source=False,
        )
        for segment in segments
    )
    source = str(Path(source_video).expanduser().resolve())
    identity = {
        "schema_version": TRANSCRIPT_SCHEMA_VERSION,
        "source_id": resolved_source_id,
        "source_video": source,
        "backend": backend,
        "segments": [segment.to_dict() for segment in parsed],
    }
    digest = hashlib.sha256(
        json.dumps(identity, sort_keys=True, ensure_ascii=False, separators=(",", ":"))
        .encode("utf-8")
    ).hexdigest()[:16]
    transcript = Transcript(
        transcript_id=f"transcript_{digest}",
        source_id=resolved_source_id,
        source_video=source,
        backend=backend,
        provenance=dict(provenance) if provenance is not None else None,
        segments=parsed,
        schema_version=TRANSCRIPT_SCHEMA_VERSION,
    )
    transcript.validate()
    return transcript


def write_transcript(path: Path | str, transcript: Transcript) -> Path:
    transcript.validate()
    destination = Path(path).expanduser().resolve()
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_name(f".{destination.name}.tmp")
    temporary.write_text(
        json.dumps(transcript.to_dict(), ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
        newline="\n",
    )
    temporary.replace(destination)
    return destination


def _mapping(value: Any, label: str) -> Mapping[str, Any]:
    if not isinstance(value, Mapping):
        raise ValueError(f"{label} must be an object")
    return value


def _reject_unknown(row: Mapping[str, Any], allowed: set[str], label: str) -> None:
    unknown = sorted(set(row) - allowed)
    if unknown:
        raise ValueError(f"{label} contains unsupported fields: {unknown}")


def _text(value: Any) -> str:
    return str(value).strip() if value is not None else ""


def _optional_text(value: Any) -> str | None:
    result = _text(value)
    return result or None


def _source_id(value: Any, label: str) -> str | None:
    if value is None:
        return None
    return validate_source_id(value, label=label)


def _number(value: Any, label: str) -> float:
    if isinstance(value, bool) or value is None:
        raise ValueError(f"{label} must be numeric")
    try:
        result = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{label} must be numeric") from exc
    if not math.isfinite(result):
        raise ValueError(f"{label} must be finite")
    return result
