from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Mapping, Sequence

from auto_video.pipeline.pipeline_state import fingerprint as canonical_fingerprint

from .ids import validate_source_id
from .paths import normalize_portable_source_path, portable_source_path_key


SOURCE_IDENTITY_SCHEMA_VERSION = "1.0.0"


@dataclass(frozen=True)
class SourceAsset:
    source_id: str
    source_path: str
    display_name: str | None = None
    entity_id: str | None = None
    duration: float | None = None
    sha256: str | None = None

    def __post_init__(self) -> None:
        object.__setattr__(self, "source_id", validate_source_id(self.source_id))
        object.__setattr__(
            self,
            "source_path",
            normalize_portable_source_path(self.source_path),
        )
        object.__setattr__(
            self,
            "display_name",
            _optional_text(self.display_name, "display_name"),
        )
        object.__setattr__(self, "entity_id", _optional_text(self.entity_id, "entity_id"))
        object.__setattr__(
            self,
            "duration",
            _optional_positive_number(self.duration, "duration"),
        )
        object.__setattr__(self, "sha256", _optional_sha256(self.sha256))

    @classmethod
    def from_dict(cls, data: Any) -> "SourceAsset":
        row = _strict_mapping(data, "source asset")
        _require_exact_fields(
            row,
            required={"source_id", "source_path"},
            optional={"display_name", "entity_id", "duration", "sha256"},
            label="source asset",
        )
        return cls(
            source_id=row["source_id"],
            source_path=row["source_path"],
            display_name=row.get("display_name"),
            entity_id=row.get("entity_id"),
            duration=row.get("duration"),
            sha256=row.get("sha256"),
        )

    def validate(self) -> None:
        validate_source_id(self.source_id)
        if normalize_portable_source_path(self.source_path) != self.source_path:
            raise ValueError("source_path must use its canonical portable representation")
        _optional_text(self.display_name, "display_name")
        _optional_text(self.entity_id, "entity_id")
        _optional_positive_number(self.duration, "duration")
        _optional_sha256(self.sha256)

    def to_dict(self) -> dict[str, Any]:
        self.validate()
        data: dict[str, Any] = {
            "source_id": self.source_id,
            "source_path": self.source_path,
        }
        if self.display_name is not None:
            data["display_name"] = self.display_name
        if self.entity_id is not None:
            data["entity_id"] = self.entity_id
        if self.duration is not None:
            data["duration"] = self.duration
        if self.sha256 is not None:
            data["sha256"] = self.sha256
        return data


@dataclass(frozen=True)
class SourceRegistry:
    project_id: str
    sources: tuple[SourceAsset, ...]
    schema_version: str = SOURCE_IDENTITY_SCHEMA_VERSION

    def __post_init__(self) -> None:
        project_id = validate_source_id(self.project_id, label="project_id")
        if not isinstance(self.sources, (tuple, list)):
            raise ValueError("source registry sources must be an array")
        sources = tuple(self.sources)
        if not all(isinstance(source, SourceAsset) for source in sources):
            raise ValueError("source registry sources must contain SourceAsset values")
        object.__setattr__(self, "project_id", project_id)
        object.__setattr__(self, "sources", tuple(sorted(sources, key=lambda item: item.source_id)))
        self.validate()

    @classmethod
    def create(
        cls,
        project_id: str,
        sources: Sequence[SourceAsset | Mapping[str, Any]],
    ) -> "SourceRegistry":
        if isinstance(sources, (str, bytes)) or not isinstance(sources, Sequence):
            raise ValueError("source registry sources must be an array")
        return cls(
            project_id=project_id,
            sources=tuple(
                source if isinstance(source, SourceAsset) else SourceAsset.from_dict(source)
                for source in sources
            ),
        )

    @classmethod
    def from_dict(cls, data: Any) -> "SourceRegistry":
        row = _strict_mapping(data, "source registry")
        _require_exact_fields(
            row,
            required={"schema_version", "project_id", "fingerprint", "sources"},
            optional=set(),
            label="source registry",
        )
        if row["schema_version"] != SOURCE_IDENTITY_SCHEMA_VERSION:
            raise ValueError("unsupported source registry schema_version")
        raw_sources = row["sources"]
        if not isinstance(raw_sources, list):
            raise ValueError("source registry sources must be an array")
        declared_fingerprint = _sha256(row["fingerprint"], "fingerprint")
        result = cls.create(row["project_id"], raw_sources)
        if declared_fingerprint != result.fingerprint:
            raise ValueError("source registry fingerprint does not match its canonical content")
        return result

    def validate(self) -> None:
        if self.schema_version != SOURCE_IDENTITY_SCHEMA_VERSION:
            raise ValueError("unsupported source registry schema_version")
        validate_source_id(self.project_id, label="project_id")
        if not self.sources:
            raise ValueError("source registry requires at least one source")
        source_ids: set[str] = set()
        path_keys: set[str] = set()
        for source in self.sources:
            source.validate()
            if source.source_id in source_ids:
                raise ValueError(f"duplicate source_id: {source.source_id}")
            path_key = portable_source_path_key(source.source_path)
            if path_key in path_keys:
                raise ValueError(
                    "duplicate normalized source_path; one physical file may be registered "
                    "only once in a SourceRegistry"
                )
            source_ids.add(source.source_id)
            path_keys.add(path_key)

    def get(self, source_id: str) -> SourceAsset | None:
        wanted = validate_source_id(source_id)
        return next((source for source in self.sources if source.source_id == wanted), None)

    def require(self, source_id: str) -> SourceAsset:
        source = self.get(source_id)
        if source is None:
            raise ValueError(f"source registry does not contain source_id: {source_id}")
        return source

    @property
    def fingerprint(self) -> str:
        return canonical_fingerprint(self._identity_payload())

    def to_dict(self) -> dict[str, Any]:
        self.validate()
        return {
            "schema_version": self.schema_version,
            "project_id": self.project_id,
            "fingerprint": self.fingerprint,
            "sources": [source.to_dict() for source in self.sources],
        }

    def _identity_payload(self) -> dict[str, Any]:
        return {
            "schema_version": self.schema_version,
            "project_id": self.project_id,
            "sources": [source.to_dict() for source in self.sources],
        }


@dataclass(frozen=True)
class SourceRangeRef:
    source_id: str
    source_start: float
    source_end: float

    def __post_init__(self) -> None:
        object.__setattr__(self, "source_id", validate_source_id(self.source_id))
        object.__setattr__(
            self,
            "source_start",
            _number(self.source_start, "source_start"),
        )
        object.__setattr__(self, "source_end", _number(self.source_end, "source_end"))
        self.validate()

    @classmethod
    def from_dict(cls, data: Any) -> "SourceRangeRef":
        row = _strict_mapping(data, "source range reference")
        _require_exact_fields(
            row,
            required={"source_id", "source_start", "source_end"},
            optional=set(),
            label="source range reference",
        )
        return cls(
            source_id=row["source_id"],
            source_start=row["source_start"],
            source_end=row["source_end"],
        )

    def validate(self, registry: SourceRegistry | None = None) -> None:
        validate_source_id(self.source_id)
        start = _number(self.source_start, "source_start")
        end = _number(self.source_end, "source_end")
        if start < 0:
            raise ValueError("source_start must not be negative")
        if end <= start:
            raise ValueError("source_end must be greater than source_start")
        if registry is not None:
            if not isinstance(registry, SourceRegistry):
                raise ValueError("registry must be a SourceRegistry")
            source = registry.require(self.source_id)
            if source.duration is not None and end > source.duration:
                raise ValueError(
                    f"source range ends at {end} beyond {self.source_id} duration {source.duration}"
                )

    def to_dict(self) -> dict[str, Any]:
        self.validate()
        return {
            "source_id": self.source_id,
            "source_start": self.source_start,
            "source_end": self.source_end,
        }


def _strict_mapping(value: Any, label: str) -> Mapping[str, Any]:
    if not isinstance(value, Mapping):
        raise ValueError(f"{label} must be an object")
    if not all(isinstance(key, str) for key in value):
        raise ValueError(f"{label} keys must be strings")
    return value


def _require_exact_fields(
    row: Mapping[str, Any],
    *,
    required: set[str],
    optional: set[str],
    label: str,
) -> None:
    missing = sorted(required - set(row))
    unknown = sorted(set(row) - required - optional)
    if missing:
        raise ValueError(f"{label} is missing required fields: {missing}")
    if unknown:
        raise ValueError(f"{label} contains unsupported fields: {unknown}")


def _optional_text(value: Any, label: str) -> str | None:
    if value is None:
        return None
    if not isinstance(value, str):
        raise ValueError(f"{label} must be a string when present")
    text = value.strip()
    if not text:
        raise ValueError(f"{label} must not be empty when present")
    return text


def _number(value: Any, label: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{label} must be a numeric JSON value")
    result = float(value)
    if not math.isfinite(result):
        raise ValueError(f"{label} must be finite")
    return result


def _optional_positive_number(value: Any, label: str) -> float | None:
    if value is None:
        return None
    result = _number(value, label)
    if result <= 0:
        raise ValueError(f"{label} must be positive when present")
    return result


def _optional_sha256(value: Any) -> str | None:
    if value is None:
        return None
    return _sha256(value, "sha256")


def _sha256(value: Any, label: str) -> str:
    if not isinstance(value, str):
        raise ValueError(f"{label} must be a string")
    digest = value.casefold()
    if len(digest) != 64 or any(character not in "0123456789abcdef" for character in digest):
        raise ValueError(f"{label} must be a 64-character SHA-256 digest")
    return digest
