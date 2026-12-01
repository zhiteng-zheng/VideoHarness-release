from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any


TIMELINE_BASE_VERSION = "1.0.0"
TIMELINE_SCHEMA_VERSION = "1.1.0"
TIMELINE_SUPPORTED_VERSIONS = frozenset({TIMELINE_BASE_VERSION, TIMELINE_SCHEMA_VERSION})
TIMELINE_SOURCE_TYPES = frozenset({"original", "broll"})
TIMELINE_ROLES = frozenset({"a_roll", "b_roll", "transition"})


@dataclass(frozen=True)
class AudioReference:
    transcript_segment_id: str
    start: float
    end: float
    alignment_score: float

    @classmethod
    def from_dict(cls, data: Any) -> "AudioReference":
        row = _required_mapping(data, "audio reference")
        _reject_unknown(
            row,
            {"transcript_segment_id", "start", "end", "alignment_score"},
            "audio reference",
        )
        result = cls(
            transcript_segment_id=_text(row.get("transcript_segment_id")),
            start=_number(row.get("start"), "audio_reference.start"),
            end=_number(row.get("end"), "audio_reference.end"),
            alignment_score=_number(
                row.get("alignment_score"), "audio_reference.alignment_score"
            ),
        )
        result.validate()
        return result

    def validate(self) -> None:
        if not self.transcript_segment_id:
            raise ValueError("audio reference transcript_segment_id must not be empty")
        if self.start < 0 or self.end <= self.start:
            raise ValueError("audio reference range must be positive and ordered")
        if not 0.0 <= self.alignment_score <= 1.0:
            raise ValueError("audio reference alignment_score must be between 0 and 1")

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class TimelineTracks:
    video: tuple[str, ...]
    audio: tuple[str, ...] = ()
    subtitle: tuple[str, ...] = ()

    @classmethod
    def from_dict(cls, data: Any) -> "TimelineTracks":
        row = _required_mapping(data, "timeline tracks")
        _reject_unknown(row, {"video", "audio", "subtitle"}, "timeline tracks")
        result = cls(
            video=tuple(_string_list(row.get("video"), "tracks.video")),
            audio=tuple(_string_list(row.get("audio"), "tracks.audio")),
            subtitle=tuple(_string_list(row.get("subtitle"), "tracks.subtitle")),
        )
        if result.audio or result.subtitle:
            raise ValueError("Phase 3C timeline audio and subtitle tracks must be empty")
        return result

    def to_dict(self) -> dict[str, list[str]]:
        return {
            "video": list(self.video),
            "audio": list(self.audio),
            "subtitle": list(self.subtitle),
        }


@dataclass(frozen=True)
class TimelineClip:
    clip_id: str
    beat_id: str
    asset_id: str
    source_type: str
    source_path: str
    source_in: float
    source_out: float
    timeline_start: float
    timeline_end: float
    role: str
    reason: str
    audio_reference: AudioReference | None = None

    @classmethod
    def from_dict(cls, data: Any) -> "TimelineClip":
        row = _required_mapping(data, "timeline clip")
        _reject_unknown(
            row,
            {
                "clip_id",
                "beat_id",
                "asset_id",
                "source_type",
                "source_path",
                "source_in",
                "source_out",
                "timeline_start",
                "timeline_end",
                "role",
                "reason",
                "audio_reference",
            },
            "timeline clip",
        )
        numeric = {
            key: _number(row.get(key), key)
            for key in ("source_in", "source_out", "timeline_start", "timeline_end")
        }
        result = cls(
            clip_id=_text(row.get("clip_id")),
            beat_id=_text(row.get("beat_id")),
            asset_id=_text(row.get("asset_id")),
            source_type=_text(row.get("source_type")).casefold(),
            source_path=_text(row.get("source_path")),
            source_in=numeric["source_in"],
            source_out=numeric["source_out"],
            timeline_start=numeric["timeline_start"],
            timeline_end=numeric["timeline_end"],
            role=_text(row.get("role")).casefold(),
            reason=_text(row.get("reason")),
            audio_reference=(
                AudioReference.from_dict(row["audio_reference"])
                if row.get("audio_reference") is not None
                else None
            ),
        )
        result.validate()
        return result

    def validate(self) -> None:
        if not all((self.clip_id, self.beat_id, self.asset_id, self.source_path, self.reason)):
            raise ValueError("timeline clip identity, path, and reason must not be empty")
        if self.source_type not in TIMELINE_SOURCE_TYPES:
            raise ValueError(f"unsupported timeline source_type: {self.source_type}")
        if self.role not in TIMELINE_ROLES:
            raise ValueError(f"unsupported timeline role: {self.role}")
        if min(self.source_in, self.source_out, self.timeline_start, self.timeline_end) < 0:
            raise ValueError("timeline clip times must not be negative")
        if self.source_out <= self.source_in:
            raise ValueError("timeline clip source_out must be greater than source_in")
        if self.timeline_end <= self.timeline_start:
            raise ValueError("timeline clip timeline_end must be greater than timeline_start")
        source_duration = self.source_out - self.source_in
        timeline_duration = self.timeline_end - self.timeline_start
        if abs(source_duration - timeline_duration) > 1e-6:
            raise ValueError("Phase 3C clips must use 1.0x source and timeline durations")
        if self.audio_reference is not None:
            self.audio_reference.validate()

    @property
    def duration(self) -> float:
        return self.timeline_end - self.timeline_start

    def to_dict(self) -> dict[str, Any]:
        data = {
            "clip_id": self.clip_id,
            "beat_id": self.beat_id,
            "asset_id": self.asset_id,
            "source_type": self.source_type,
            "source_path": self.source_path,
            "source_in": self.source_in,
            "source_out": self.source_out,
            "timeline_start": self.timeline_start,
            "timeline_end": self.timeline_end,
            "role": self.role,
            "reason": self.reason,
        }
        if self.audio_reference is not None:
            data["audio_reference"] = self.audio_reference.to_dict()
        return data


@dataclass(frozen=True)
class Timeline:
    timeline_id: str
    version: str
    duration: float
    tracks: TimelineTracks
    clips: tuple[TimelineClip, ...]
    provenance: dict[str, Any] | None = None

    @classmethod
    def from_dict(cls, data: Any) -> "Timeline":
        row = _required_mapping(data, "timeline")
        _reject_unknown(
            row,
            {"timeline_id", "version", "duration", "tracks", "clips", "provenance"},
            "timeline",
        )
        raw_clips = row.get("clips")
        if not isinstance(raw_clips, list) or not raw_clips:
            raise ValueError("timeline requires a non-empty clips array")
        result = cls(
            timeline_id=_text(row.get("timeline_id")),
            version=_text(row.get("version")),
            duration=_number(row.get("duration"), "duration"),
            tracks=TimelineTracks.from_dict(row.get("tracks")),
            clips=tuple(TimelineClip.from_dict(item) for item in raw_clips),
            provenance=(
                dict(row["provenance"])
                if isinstance(row.get("provenance"), dict)
                else None
            ),
        )
        result.validate()
        return result

    def validate(self) -> None:
        if not self.timeline_id:
            raise ValueError("timeline_id must not be empty")
        if self.version not in TIMELINE_SUPPORTED_VERSIONS:
            raise ValueError(f"unsupported timeline version: {self.version}")
        if self.version == TIMELINE_BASE_VERSION and self.provenance is not None:
            raise ValueError("timeline 1.0.0 must not contain repair provenance")
        if self.version == TIMELINE_SCHEMA_VERSION:
            if self.provenance is None:
                raise ValueError("timeline 1.1.0 requires repair provenance")
            validate_timeline_provenance(self.provenance)
            if self.provenance["history"][-1]["output_timeline_id"] != self.timeline_id:
                raise ValueError("repair provenance final output_timeline_id must match timeline_id")
        if self.duration <= 0:
            raise ValueError("timeline duration must be positive")
        _validate_unique(self.clips, "clip_id")
        closed_beats: set[str] = set()
        previous_beat = ""
        for clip in self.clips:
            if clip.beat_id != previous_beat:
                if clip.beat_id in closed_beats:
                    raise ValueError("compound beat clips must remain contiguous")
                if previous_beat:
                    closed_beats.add(previous_beat)
                previous_beat = clip.beat_id
        clip_ids = tuple(clip.clip_id for clip in self.clips)
        if self.tracks.video != clip_ids:
            raise ValueError("tracks.video must list every clip_id in clip order")
        if abs(self.duration - self.clips[-1].timeline_end) > 1e-6:
            raise ValueError("timeline duration must equal the final clip timeline_end")
        previous_end = 0.0
        for clip in self.clips:
            if abs(clip.timeline_start - previous_end) > 1e-6:
                raise ValueError("timeline clips must be continuous without gaps or overlaps")
            previous_end = clip.timeline_end

    def to_dict(self) -> dict[str, Any]:
        data = {
            "timeline_id": self.timeline_id,
            "version": self.version,
            "duration": self.duration,
            "tracks": self.tracks.to_dict(),
            "clips": [clip.to_dict() for clip in self.clips],
        }
        if self.provenance is not None:
            data["provenance"] = self.provenance
        return data


def validate_timeline_provenance(value: Any) -> None:
    row = _required_mapping(value, "timeline provenance")
    allowed = {
        "root_timeline_id",
        "parent_timeline_id",
        "iteration",
        "created_by",
        "repair_plan_hash",
        "history",
    }
    _reject_unknown(row, allowed, "timeline provenance")
    for key in (
        "root_timeline_id",
        "parent_timeline_id",
        "created_by",
        "repair_plan_hash",
    ):
        if not _text(row.get(key)):
            raise ValueError(f"timeline provenance requires {key}")
    iteration = row.get("iteration")
    if isinstance(iteration, bool) or not isinstance(iteration, int) or iteration <= 0:
        raise ValueError("timeline provenance iteration must be a positive integer")
    history = row.get("history")
    if not isinstance(history, list) or not history:
        raise ValueError("timeline provenance requires non-empty history")
    seen_iterations: list[int] = []
    for entry in history:
        _validate_history_entry(entry)
        seen_iterations.append(entry["iteration"])
    if seen_iterations != list(range(1, len(history) + 1)):
        raise ValueError("timeline provenance history iterations must be contiguous from 1")
    if iteration != history[-1]["iteration"]:
        raise ValueError("timeline provenance iteration must match final history entry")


def _validate_history_entry(value: Any) -> None:
    row = _required_mapping(value, "timeline provenance history entry")
    allowed = {
        "iteration",
        "input_timeline_id",
        "output_timeline_id",
        "repair_plan_hash",
        "applied_repairs",
        "rejected_repairs",
    }
    _reject_unknown(row, allowed, "timeline provenance history entry")
    if isinstance(row.get("iteration"), bool) or not isinstance(row.get("iteration"), int):
        raise ValueError("history iteration must be an integer")
    for key in ("input_timeline_id", "output_timeline_id", "repair_plan_hash"):
        if not _text(row.get(key)):
            raise ValueError(f"timeline history requires {key}")
    for key in ("applied_repairs", "rejected_repairs"):
        rows = row.get(key)
        if not isinstance(rows, list):
            raise ValueError(f"timeline history {key} must be an array")
        for repair in rows:
            _validate_repair_provenance(repair, applied=key == "applied_repairs")


def _validate_repair_provenance(value: Any, *, applied: bool) -> None:
    row = _required_mapping(value, "repair provenance")
    common = {"clip_id", "action", "candidate_asset_id", "reason"}
    applied_fields = {
        "previous_asset_id",
        "previous_source",
        "previous_source_in",
        "previous_source_out",
        "candidate_source",
        "candidate_source_in",
        "candidate_source_out",
        "candidate_license",
        "candidate_confidence",
        "candidate_provenance",
    }
    _reject_unknown(
        row,
        common | (applied_fields if applied else set()),
        "repair provenance",
    )
    for key in common:
        if not _text(row.get(key)):
            raise ValueError(f"repair provenance requires {key}")
    if applied:
        numeric_fields = {
            "previous_source_in",
            "previous_source_out",
            "candidate_source_in",
            "candidate_source_out",
            "candidate_confidence",
        }
        for key in applied_fields - numeric_fields:
            if not _text(row.get(key)):
                raise ValueError(f"applied repair provenance requires {key}")
        previous_in = _number(row.get("previous_source_in"), "previous_source_in")
        previous_out = _number(row.get("previous_source_out"), "previous_source_out")
        candidate_in = _number(row.get("candidate_source_in"), "candidate_source_in")
        candidate_out = _number(row.get("candidate_source_out"), "candidate_source_out")
        if previous_in < 0 or previous_out <= previous_in:
            raise ValueError("previous repair provenance source range is invalid")
        if candidate_in < 0 or candidate_out <= candidate_in:
            raise ValueError("candidate repair provenance source range is invalid")
        confidence = _number(row.get("candidate_confidence"), "candidate_confidence")
        if not 0.0 <= confidence <= 1.0:
            raise ValueError("candidate_confidence must be between 0 and 1")


def _required_mapping(value: Any, label: str) -> dict[str, Any]:
    if not isinstance(value, dict):
        raise ValueError(f"{label} must be an object")
    return value


def _reject_unknown(row: dict[str, Any], allowed: set[str], label: str) -> None:
    unknown = sorted(set(row) - allowed)
    if unknown:
        raise ValueError(f"{label} contains unsupported fields: {unknown}")


def _text(value: Any) -> str:
    return str(value).strip() if value is not None else ""


def _number(value: Any, label: str) -> float:
    if isinstance(value, bool) or value is None:
        raise ValueError(f"{label} must be numeric seconds")
    try:
        result = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{label} must be numeric seconds") from exc
    if result != result or result in (float("inf"), float("-inf")):
        raise ValueError(f"{label} must be finite")
    return result


def _string_list(value: Any, label: str) -> list[str]:
    if not isinstance(value, list):
        raise ValueError(f"{label} must be an array")
    result = [_text(item) for item in value]
    if any(not item for item in result) or len(set(result)) != len(result):
        raise ValueError(f"{label} requires unique non-empty strings")
    return result


def _validate_unique(rows: tuple[Any, ...], attribute: str) -> None:
    values = [getattr(row, attribute) for row in rows]
    duplicates = sorted({value for value in values if values.count(value) > 1})
    if duplicates:
        raise ValueError(f"duplicate {attribute} values: {duplicates}")
