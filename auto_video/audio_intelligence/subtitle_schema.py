from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping

from .transcript_schema import Transcript


SUBTITLE_SCHEMA_VERSION = "1.0.0"


@dataclass(frozen=True)
class SubtitleCue:
    subtitle_id: str
    start: float
    end: float
    text: str

    @classmethod
    def from_dict(cls, data: Any) -> "SubtitleCue":
        if not isinstance(data, Mapping):
            raise ValueError("subtitle cue must be an object")
        allowed = {"subtitle_id", "start", "end", "text"}
        unknown = sorted(set(data) - allowed)
        if unknown:
            raise ValueError(f"subtitle cue contains unsupported fields: {unknown}")
        result = cls(
            subtitle_id=_text(data.get("subtitle_id")),
            start=_number(data.get("start"), "subtitle.start"),
            end=_number(data.get("end"), "subtitle.end"),
            text=_text(data.get("text")),
        )
        result.validate()
        return result

    def validate(self) -> None:
        if not self.subtitle_id or not self.text:
            raise ValueError("subtitle ID and text must not be empty")
        if self.start < 0 or self.end <= self.start:
            raise ValueError("subtitle timing must be positive and ordered")

    def to_dict(self) -> dict[str, Any]:
        return {
            "subtitle_id": self.subtitle_id,
            "start": self.start,
            "end": self.end,
            "text": self.text,
        }


@dataclass(frozen=True)
class SubtitleDocument:
    transcript_id: str
    subtitles: tuple[SubtitleCue, ...]
    schema_version: str = SUBTITLE_SCHEMA_VERSION

    @classmethod
    def from_dict(cls, data: Any) -> "SubtitleDocument":
        if not isinstance(data, Mapping):
            raise ValueError("subtitle document must be an object")
        allowed = {"schema_version", "transcript_id", "subtitles"}
        unknown = sorted(set(data) - allowed)
        if unknown:
            raise ValueError(f"subtitle document contains unsupported fields: {unknown}")
        rows = data.get("subtitles")
        if not isinstance(rows, list) or not rows:
            raise ValueError("subtitle document requires subtitles array")
        result = cls(
            schema_version=_text(data.get("schema_version")) or SUBTITLE_SCHEMA_VERSION,
            transcript_id=_text(data.get("transcript_id")),
            subtitles=tuple(SubtitleCue.from_dict(row) for row in rows),
        )
        result.validate()
        return result

    def validate(self) -> None:
        if self.schema_version != SUBTITLE_SCHEMA_VERSION or not self.transcript_id:
            raise ValueError("subtitle schema_version and transcript_id are required")
        ids = [cue.subtitle_id for cue in self.subtitles]
        if len(ids) != len(set(ids)):
            raise ValueError("subtitle IDs must be unique")
        previous_end = 0.0
        for cue in self.subtitles:
            cue.validate()
            if cue.start < previous_end - 1e-6:
                raise ValueError("subtitle cues must be ordered without overlap")
            previous_end = cue.end

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": self.schema_version,
            "transcript_id": self.transcript_id,
            "subtitles": [cue.to_dict() for cue in self.subtitles],
        }


def subtitles_from_transcript(transcript: Transcript) -> SubtitleDocument:
    transcript.validate()
    document = SubtitleDocument(
        transcript_id=transcript.transcript_id,
        subtitles=tuple(
            SubtitleCue(
                subtitle_id=f"subtitle_{index:04d}",
                start=segment.start,
                end=segment.end,
                text=segment.text,
            )
            for index, segment in enumerate(transcript.segments, 1)
        ),
    )
    document.validate()
    return document


def write_subtitles(path: Path | str, subtitles: SubtitleDocument) -> Path:
    subtitles.validate()
    destination = Path(path).expanduser().resolve()
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_name(f".{destination.name}.tmp")
    temporary.write_text(
        json.dumps(subtitles.to_dict(), ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
        newline="\n",
    )
    temporary.replace(destination)
    return destination


def _text(value: Any) -> str:
    return str(value).strip() if value is not None else ""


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
