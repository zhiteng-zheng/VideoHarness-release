from __future__ import annotations

import hashlib
import json
import math
from dataclasses import dataclass
from typing import Any, Mapping


AUDIO_TIMELINE_VERSION = "1.0.0"


@dataclass(frozen=True)
class AudioSegment:
    segment_id: str
    clip_id: str
    asset_id: str
    source_path: str
    source_start: float
    source_end: float
    timeline_start: float
    timeline_end: float
    source_has_audio: bool
    mode: str

    @property
    def duration(self) -> float:
        return self.timeline_end - self.timeline_start

    @classmethod
    def from_dict(cls, data: Any) -> "AudioSegment":
        if not isinstance(data, Mapping):
            raise ValueError("audio segment must be an object")
        allowed = {
            "segment_id", "clip_id", "asset_id", "source_path", "source_start",
            "source_end", "timeline_start", "timeline_end", "source_has_audio", "mode",
        }
        if set(data) != allowed:
            raise ValueError("audio segment fields do not match contract")
        result = cls(
            segment_id=_text(data["segment_id"], "segment_id"),
            clip_id=_text(data["clip_id"], "clip_id"),
            asset_id=_text(data["asset_id"], "asset_id"),
            source_path=_text(data["source_path"], "source_path"),
            source_start=_number(data["source_start"], "source_start"),
            source_end=_number(data["source_end"], "source_end"),
            timeline_start=_number(data["timeline_start"], "timeline_start"),
            timeline_end=_number(data["timeline_end"], "timeline_end"),
            source_has_audio=bool(data["source_has_audio"]),
            mode=_text(data["mode"], "mode"),
        )
        result.validate()
        return result

    def validate(self) -> None:
        if self.source_start < 0 or self.source_end <= self.source_start:
            raise ValueError("audio source range must be positive and ordered")
        if self.timeline_start < 0 or self.timeline_end <= self.timeline_start:
            raise ValueError("audio timeline range must be positive and ordered")
        if abs((self.source_end - self.source_start) - self.duration) > 1e-3:
            raise ValueError("Phase 5B supports only 1.00x source/timeline audio mapping")
        if self.mode not in {"source_audio", "silence"}:
            raise ValueError("audio segment mode must be source_audio or silence")
        if self.source_has_audio != (self.mode == "source_audio"):
            raise ValueError("audio segment mode conflicts with source_has_audio")

    def to_dict(self) -> dict[str, Any]:
        return self.__dict__.copy()


@dataclass(frozen=True)
class AudioTimeline:
    audio_timeline_id: str
    timeline_id: str
    duration: float
    sample_rate: int
    channels: int
    segments: tuple[AudioSegment, ...]
    schema_version: str = AUDIO_TIMELINE_VERSION

    @classmethod
    def create(
        cls,
        timeline_id: str,
        duration: float,
        segments: tuple[AudioSegment, ...],
        *,
        sample_rate: int = 48000,
        channels: int = 2,
    ) -> "AudioTimeline":
        identity = {
            "timeline_id": timeline_id,
            "sample_rate": sample_rate,
            "channels": channels,
            "segments": [segment.to_dict() for segment in segments],
        }
        digest = hashlib.sha256(
            json.dumps(identity, sort_keys=True, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
        ).hexdigest()[:16]
        result = cls(
            audio_timeline_id=f"audio_timeline_{digest}",
            timeline_id=timeline_id,
            duration=duration,
            sample_rate=sample_rate,
            channels=channels,
            segments=segments,
        )
        result.validate()
        return result

    @classmethod
    def from_dict(cls, data: Any) -> "AudioTimeline":
        if not isinstance(data, Mapping) or not isinstance(data.get("segments"), list):
            raise ValueError("audio timeline requires segments")
        result = cls(
            schema_version=str(data.get("schema_version") or ""),
            audio_timeline_id=str(data.get("audio_timeline_id") or ""),
            timeline_id=str(data.get("timeline_id") or ""),
            duration=_number(data.get("duration"), "duration"),
            sample_rate=int(data.get("sample_rate") or 0),
            channels=int(data.get("channels") or 0),
            segments=tuple(AudioSegment.from_dict(row) for row in data["segments"]),
        )
        result.validate()
        return result

    def validate(self) -> None:
        if self.schema_version != AUDIO_TIMELINE_VERSION or not self.audio_timeline_id or not self.timeline_id:
            raise ValueError("audio timeline identity is invalid")
        if self.duration <= 0 or self.sample_rate <= 0 or self.channels not in {1, 2} or not self.segments:
            raise ValueError("audio timeline media settings are invalid")
        cursor = 0.0
        ids: set[str] = set()
        for segment in self.segments:
            segment.validate()
            if segment.segment_id in ids or abs(segment.timeline_start - cursor) > 1e-6:
                raise ValueError("audio segments must be unique and contiguous")
            ids.add(segment.segment_id)
            cursor = segment.timeline_end
        if abs(cursor - self.duration) > 1e-6:
            raise ValueError("audio timeline duration must equal final segment end")

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": self.schema_version,
            "audio_timeline_id": self.audio_timeline_id,
            "timeline_id": self.timeline_id,
            "duration": self.duration,
            "sample_rate": self.sample_rate,
            "channels": self.channels,
            "segments": [segment.to_dict() for segment in self.segments],
        }


@dataclass(frozen=True)
class AudioManifestEntry:
    segment_id: str
    clip_id: str
    mode: str
    output_path: str
    sha256: str
    duration: float
    source_path: str
    source_start: float
    source_end: float
    timeline_start: float
    timeline_end: float

    @classmethod
    def from_dict(cls, data: Any) -> "AudioManifestEntry":
        if not isinstance(data, Mapping):
            raise ValueError("audio manifest entry must be an object")
        result = cls(
            segment_id=_text(data.get("segment_id"), "segment_id"),
            clip_id=_text(data.get("clip_id"), "clip_id"),
            mode=_text(data.get("mode"), "mode"),
            output_path=_text(data.get("output_path"), "output_path"),
            sha256=_sha(data.get("sha256"), "sha256"),
            duration=_number(data.get("duration"), "duration"),
            source_path=_text(data.get("source_path"), "source_path"),
            source_start=_number(data.get("source_start"), "source_start"),
            source_end=_number(data.get("source_end"), "source_end"),
            timeline_start=_number(data.get("timeline_start"), "timeline_start"),
            timeline_end=_number(data.get("timeline_end"), "timeline_end"),
        )
        if result.mode not in {"source_audio", "silence"} or result.duration <= 0:
            raise ValueError("audio manifest entry is invalid")
        return result

    def to_dict(self) -> dict[str, Any]:
        return self.__dict__.copy()


@dataclass(frozen=True)
class AudioManifest:
    audio_timeline_id: str
    timeline_id: str
    output_path: str
    duration: float
    sample_rate: int
    channels: int
    codec: str
    file_size: int
    sha256: str
    missing_audio_segments: tuple[str, ...]
    segments: tuple[AudioManifestEntry, ...]
    command_log: str
    schema_version: str = AUDIO_TIMELINE_VERSION

    @classmethod
    def from_dict(cls, data: Any) -> "AudioManifest":
        if not isinstance(data, Mapping) or not isinstance(data.get("segments"), list):
            raise ValueError("audio manifest requires segments")
        missing = data.get("missing_audio_segments")
        if not isinstance(missing, list) or not all(isinstance(item, str) for item in missing):
            raise ValueError("missing_audio_segments must be strings")
        result = cls(
            schema_version=str(data.get("schema_version") or ""),
            audio_timeline_id=_text(data.get("audio_timeline_id"), "audio_timeline_id"),
            timeline_id=_text(data.get("timeline_id"), "timeline_id"),
            output_path=_text(data.get("output_path"), "output_path"),
            duration=_number(data.get("duration"), "duration"),
            sample_rate=int(data.get("sample_rate") or 0),
            channels=int(data.get("channels") or 0),
            codec=_text(data.get("codec"), "codec"),
            file_size=int(data.get("file_size") or 0),
            sha256=_sha(data.get("sha256"), "sha256"),
            missing_audio_segments=tuple(missing),
            segments=tuple(AudioManifestEntry.from_dict(row) for row in data["segments"]),
            command_log=_text(data.get("command_log"), "command_log"),
        )
        result.validate()
        return result

    def validate(self) -> None:
        if self.schema_version != AUDIO_TIMELINE_VERSION or self.duration <= 0:
            raise ValueError("audio manifest identity or duration is invalid")
        if self.sample_rate <= 0 or self.channels not in {1, 2} or self.codec != "pcm_s16le":
            raise ValueError("audio manifest format is unsupported")
        if self.file_size <= 0 or not self.segments:
            raise ValueError("audio manifest output is empty")

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": self.schema_version,
            "audio_timeline_id": self.audio_timeline_id,
            "timeline_id": self.timeline_id,
            "output_path": self.output_path,
            "duration": self.duration,
            "sample_rate": self.sample_rate,
            "channels": self.channels,
            "codec": self.codec,
            "file_size": self.file_size,
            "sha256": self.sha256,
            "missing_audio_segments": list(self.missing_audio_segments),
            "segments": [segment.to_dict() for segment in self.segments],
            "command_log": self.command_log,
        }


def _text(value: Any, label: str) -> str:
    result = str(value).strip() if value is not None else ""
    if not result:
        raise ValueError(f"{label} must not be empty")
    return result


def _number(value: Any, label: str) -> float:
    if isinstance(value, bool) or value is None:
        raise ValueError(f"{label} must be numeric")
    result = float(value)
    if not math.isfinite(result):
        raise ValueError(f"{label} must be finite")
    return result


def _sha(value: Any, label: str) -> str:
    result = _text(value, label).casefold()
    if len(result) != 64 or any(char not in "0123456789abcdef" for char in result):
        raise ValueError(f"{label} must be SHA-256")
    return result
