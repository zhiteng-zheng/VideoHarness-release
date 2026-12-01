from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Mapping

from auto_video.pipeline.pipeline_state import fingerprint as canonical_fingerprint
from auto_video.source_identity import validate_source_id
from auto_video.source_identity.paths import (
    normalize_portable_source_path,
    portable_source_path_key,
)


REAL_MULTI_SOURCE_PROJECT_VERSION = "1.0.0"
MIN_REAL_PROJECT_SOURCES = 1
MIN_REAL_TARGET_DURATION = 60.0
MAX_REAL_TARGET_DURATION = 600.0


@dataclass(frozen=True)
class RealSourceInput:
    source_id: str
    display_name: str
    video_path: str

    def __post_init__(self) -> None:
        source_id = validate_source_id(self.source_id)
        display_name = _text(self.display_name, "source display_name")
        video_path = normalize_portable_source_path(
            _text(self.video_path, f"source {source_id} video_path")
        )
        object.__setattr__(self, "source_id", source_id)
        object.__setattr__(self, "display_name", display_name)
        object.__setattr__(self, "video_path", video_path)

    @classmethod
    def from_dict(cls, data: Any) -> "RealSourceInput":
        row = _mapping(data, "real project source")
        _fields(row, {"source_id", "display_name", "video_path"}, "real project source")
        return cls(
            source_id=row["source_id"],
            display_name=row["display_name"],
            video_path=row["video_path"],
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "source_id": self.source_id,
            "display_name": self.display_name,
            "video_path": self.video_path,
        }


@dataclass(frozen=True)
class RealMultiSourceProjectSpec:
    project_id: str
    title: str
    target_duration: float
    sources: tuple[RealSourceInput, ...]
    narration_script_path: str
    narration_audio_path: str
    beats_path: str
    routing_plan_path: str
    schema_version: str = REAL_MULTI_SOURCE_PROJECT_VERSION

    def __post_init__(self) -> None:
        if self.schema_version != REAL_MULTI_SOURCE_PROJECT_VERSION:
            raise ValueError("unsupported real multi-source project schema_version")
        project_id = validate_source_id(self.project_id)
        title = _text(self.title, "project title")
        duration = _number(self.target_duration, "target_duration")
        if not MIN_REAL_TARGET_DURATION <= duration <= MAX_REAL_TARGET_DURATION:
            raise ValueError(
                "real semantic production target_duration must be between "
                f"{MIN_REAL_TARGET_DURATION:.0f} and {MAX_REAL_TARGET_DURATION:.0f} seconds"
            )
        if isinstance(self.sources, (str, bytes)):
            raise ValueError("real project sources must be a sequence")
        sources = tuple(sorted(tuple(self.sources), key=lambda item: item.source_id))
        if len(sources) < MIN_REAL_PROJECT_SOURCES:
            raise ValueError("real production requires at least one source")
        if not all(isinstance(source, RealSourceInput) for source in sources):
            raise ValueError("real project sources must contain RealSourceInput values")
        ids = [source.source_id for source in sources]
        if len(ids) != len(set(ids)):
            raise ValueError("real project contains duplicate source_id values")
        path_keys = [portable_source_path_key(source.video_path) for source in sources]
        if len(path_keys) != len(set(path_keys)):
            raise ValueError("real project contains duplicate normalized source video paths")
        paths = {
            name: normalize_portable_source_path(_text(value, name))
            for name, value in (
                ("narration_script_path", self.narration_script_path),
                ("narration_audio_path", self.narration_audio_path),
                ("beats_path", self.beats_path),
                ("routing_plan_path", self.routing_plan_path),
            )
        }
        object.__setattr__(self, "project_id", project_id)
        object.__setattr__(self, "title", title)
        object.__setattr__(self, "target_duration", duration)
        object.__setattr__(self, "sources", sources)
        for name, value in paths.items():
            object.__setattr__(self, name, value)

    @classmethod
    def from_dict(cls, data: Any) -> "RealMultiSourceProjectSpec":
        row = _mapping(data, "real multi-source project")
        _fields(
            row,
            {
                "schema_version", "project_id", "title", "target_duration", "sources",
                "narration_script_path", "narration_audio_path", "beats_path",
                "routing_plan_path", "fingerprint",
            },
            "real multi-source project",
        )
        raw_sources = row["sources"]
        if not isinstance(raw_sources, list):
            raise ValueError("real project sources must be an array")
        result = cls(
            schema_version=row["schema_version"],
            project_id=row["project_id"],
            title=row["title"],
            target_duration=row["target_duration"],
            sources=tuple(RealSourceInput.from_dict(value) for value in raw_sources),
            narration_script_path=row["narration_script_path"],
            narration_audio_path=row["narration_audio_path"],
            beats_path=row["beats_path"],
            routing_plan_path=row["routing_plan_path"],
        )
        if [value.source_id for value in result.sources] != [
            str(value.get("source_id") or "") for value in raw_sources
            if isinstance(value, Mapping)
        ]:
            raise ValueError("real project sources must be sorted by source_id")
        if _sha256(row["fingerprint"], "project fingerprint") != result.fingerprint:
            raise ValueError("real multi-source project fingerprint mismatch")
        return result

    @property
    def fingerprint(self) -> str:
        return canonical_fingerprint(self._payload())

    def require_source(self, source_id: str) -> RealSourceInput:
        expected = validate_source_id(source_id)
        for source in self.sources:
            if source.source_id == expected:
                return source
        raise KeyError(f"real project source does not exist: {expected}")

    def to_dict(self) -> dict[str, Any]:
        payload = self._payload()
        payload["fingerprint"] = self.fingerprint
        return payload

    def _payload(self) -> dict[str, Any]:
        return {
            "schema_version": self.schema_version,
            "project_id": self.project_id,
            "title": self.title,
            "target_duration": self.target_duration,
            "sources": [source.to_dict() for source in self.sources],
            "narration_script_path": self.narration_script_path,
            "narration_audio_path": self.narration_audio_path,
            "beats_path": self.beats_path,
            "routing_plan_path": self.routing_plan_path,
        }


def _mapping(value: Any, label: str) -> Mapping[str, Any]:
    if not isinstance(value, Mapping):
        raise ValueError(f"{label} must be an object")
    return value


def _fields(row: Mapping[str, Any], required: set[str], label: str) -> None:
    missing = sorted(required - set(row))
    unknown = sorted(set(row) - required)
    if missing or unknown:
        raise ValueError(f"{label} fields mismatch; missing={missing}, unknown={unknown}")


def _text(value: Any, label: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{label} must be a non-empty string")
    return value.strip()


def _number(value: Any, label: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{label} must be numeric")
    number = float(value)
    if not number > 0:
        raise ValueError(f"{label} must be positive")
    return number


def _sha256(value: Any, label: str) -> str:
    if not isinstance(value, str) or len(value) != 64:
        raise ValueError(f"{label} must be a lowercase SHA-256")
    try:
        int(value, 16)
    except ValueError as exc:
        raise ValueError(f"{label} must be a lowercase SHA-256") from exc
    if value != value.casefold():
        raise ValueError(f"{label} must be a lowercase SHA-256")
    return value
