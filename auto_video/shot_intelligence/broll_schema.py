from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any


BROLL_SCHEMA_VERSION = "1.0.0"


@dataclass(frozen=True)
class BrollConstraints:
    required_entities: tuple[str, ...] = ()
    time_period: str = "unknown"
    location: str = "unknown"
    duration_needed: float = 0.0
    negative_constraints: tuple[str, ...] = ()

    @classmethod
    def from_dict(cls, data: Any) -> "BrollConstraints":
        row = _required_mapping(data, "B-roll constraints")
        _reject_unknown(
            row,
            {
                "required_entities",
                "time_period",
                "location",
                "duration_needed",
                "negative_constraints",
            },
            "B-roll constraints",
        )
        duration = row.get("duration_needed", 0.0)
        if isinstance(duration, bool):
            raise ValueError("duration_needed must be numeric seconds")
        result = cls(
            required_entities=tuple(_string_list(row.get("required_entities"))),
            time_period=_text(row.get("time_period"), "unknown"),
            location=_text(row.get("location"), "unknown"),
            duration_needed=float(duration),
            negative_constraints=tuple(_string_list(row.get("negative_constraints"))),
        )
        if result.duration_needed < 0:
            raise ValueError("duration_needed must not be negative")
        return result

    def to_dict(self) -> dict[str, Any]:
        data = asdict(self)
        data["required_entities"] = list(self.required_entities)
        data["negative_constraints"] = list(self.negative_constraints)
        return data


@dataclass(frozen=True)
class BrollRequest:
    request_id: str
    beat_id: str
    current_shot_id: str
    visual_need: str
    reason: str
    constraints: BrollConstraints

    @classmethod
    def from_dict(cls, data: Any) -> "BrollRequest":
        row = _required_mapping(data, "B-roll request")
        _reject_unknown(
            row,
            {
                "request_id",
                "beat_id",
                "current_shot_id",
                "visual_need",
                "reason",
                "constraints",
            },
            "B-roll request",
        )
        result = cls(
            request_id=_text(row.get("request_id"), ""),
            beat_id=_text(row.get("beat_id"), ""),
            current_shot_id=_text(row.get("current_shot_id"), ""),
            visual_need=_text(row.get("visual_need"), ""),
            reason=_text(row.get("reason"), ""),
            constraints=BrollConstraints.from_dict(row.get("constraints")),
        )
        if not all(
            (result.request_id, result.beat_id, result.current_shot_id, result.visual_need, result.reason)
        ):
            raise ValueError("B-roll request identity, need, and reason must not be empty")
        return result

    def to_dict(self) -> dict[str, Any]:
        return {
            "request_id": self.request_id,
            "beat_id": self.beat_id,
            "current_shot_id": self.current_shot_id,
            "visual_need": self.visual_need,
            "reason": self.reason,
            "constraints": self.constraints.to_dict(),
        }


@dataclass(frozen=True)
class BrollCandidate:
    source: str
    asset_id: str
    description: str
    duration: float
    license: str
    metadata: dict[str, Any]
    confidence: float

    @classmethod
    def from_dict(cls, data: Any) -> "BrollCandidate":
        row = _required_mapping(data, "B-roll candidate")
        _reject_unknown(
            row,
            {"source", "asset_id", "description", "duration", "license", "metadata", "confidence"},
            "B-roll candidate",
        )
        duration = row.get("duration")
        confidence = row.get("confidence")
        if isinstance(duration, bool) or isinstance(confidence, bool):
            raise ValueError("candidate duration/confidence must be numeric")
        result = cls(
            source=_text(row.get("source"), ""),
            asset_id=_text(row.get("asset_id"), ""),
            description=_text(row.get("description"), ""),
            duration=float(duration),
            license=_text(row.get("license"), "unknown"),
            metadata=dict(_mapping(row.get("metadata"))),
            confidence=float(confidence),
        )
        if not result.source or not result.asset_id or not result.description:
            raise ValueError("candidate source, asset_id, and description must not be empty")
        if result.duration <= 0 or not 0.0 <= result.confidence <= 1.0:
            raise ValueError("candidate duration must be positive and confidence in [0, 1]")
        return result

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class BrollRequestDocument:
    requests: tuple[BrollRequest, ...]
    source_edit_decisions: str = ""
    detector: dict[str, Any] = field(default_factory=dict)
    schema_version: str = BROLL_SCHEMA_VERSION

    @classmethod
    def from_dict(cls, data: Any) -> "BrollRequestDocument":
        row = _required_mapping(data, "B-roll request document")
        _reject_unknown(
            row,
            {"schema_version", "source_edit_decisions", "detector", "requests"},
            "B-roll request document",
        )
        raw = row.get("requests")
        if not isinstance(raw, list):
            raise ValueError("B-roll request document requires requests array")
        result = cls(
            requests=tuple(BrollRequest.from_dict(item) for item in raw),
            source_edit_decisions=_text(row.get("source_edit_decisions"), ""),
            detector=dict(_mapping(row.get("detector"))),
            schema_version=_text(row.get("schema_version"), BROLL_SCHEMA_VERSION),
        )
        if result.schema_version != BROLL_SCHEMA_VERSION:
            raise ValueError(f"unsupported B-roll schema_version: {result.schema_version}")
        _validate_unique(result.requests, "request_id")
        _validate_unique(result.requests, "beat_id")
        return result

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": self.schema_version,
            "source_edit_decisions": self.source_edit_decisions,
            "detector": self.detector,
            "requests": [request.to_dict() for request in self.requests],
        }


@dataclass(frozen=True)
class BrollCandidateSet:
    request_id: str
    beat_id: str
    current_shot_id: str
    visual_need: str
    reason: str
    constraints: BrollConstraints
    candidates: tuple[BrollCandidate, ...]

    @classmethod
    def from_dict(cls, data: Any) -> "BrollCandidateSet":
        row = _required_mapping(data, "B-roll candidate set")
        _reject_unknown(
            row,
            {
                "request_id",
                "beat_id",
                "current_shot_id",
                "visual_need",
                "reason",
                "constraints",
                "candidates",
            },
            "B-roll candidate set",
        )
        raw = row.get("candidates")
        if not isinstance(raw, list):
            raise ValueError("B-roll candidate set requires candidates array")
        request = BrollRequest.from_dict(
            {key: row.get(key) for key in (
                "request_id", "beat_id", "current_shot_id", "visual_need", "reason", "constraints"
            )}
        )
        return cls(
            request_id=request.request_id,
            beat_id=request.beat_id,
            current_shot_id=request.current_shot_id,
            visual_need=request.visual_need,
            reason=request.reason,
            constraints=request.constraints,
            candidates=tuple(BrollCandidate.from_dict(item) for item in raw),
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "request_id": self.request_id,
            "beat_id": self.beat_id,
            "current_shot_id": self.current_shot_id,
            "visual_need": self.visual_need,
            "reason": self.reason,
            "constraints": self.constraints.to_dict(),
            "candidates": [candidate.to_dict() for candidate in self.candidates],
        }


@dataclass(frozen=True)
class BrollCandidateDocument:
    requests: tuple[BrollCandidateSet, ...]
    source_requests: str = ""
    retriever: dict[str, Any] = field(default_factory=dict)
    schema_version: str = BROLL_SCHEMA_VERSION

    @classmethod
    def from_dict(cls, data: Any) -> "BrollCandidateDocument":
        row = _required_mapping(data, "B-roll candidate document")
        _reject_unknown(
            row,
            {"schema_version", "source_requests", "retriever", "requests"},
            "B-roll candidate document",
        )
        raw = row.get("requests")
        if not isinstance(raw, list):
            raise ValueError("B-roll candidate document requires requests array")
        result = cls(
            requests=tuple(BrollCandidateSet.from_dict(item) for item in raw),
            source_requests=_text(row.get("source_requests"), ""),
            retriever=dict(_mapping(row.get("retriever"))),
            schema_version=_text(row.get("schema_version"), BROLL_SCHEMA_VERSION),
        )
        if result.schema_version != BROLL_SCHEMA_VERSION:
            raise ValueError(f"unsupported B-roll schema_version: {result.schema_version}")
        _validate_unique(result.requests, "request_id")
        return result

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": self.schema_version,
            "source_requests": self.source_requests,
            "retriever": self.retriever,
            "requests": [request.to_dict() for request in self.requests],
        }


def _mapping(value: Any) -> dict[str, Any]:
    return value if isinstance(value, dict) else {}


def _required_mapping(value: Any, label: str) -> dict[str, Any]:
    if not isinstance(value, dict):
        raise ValueError(f"{label} must be an object")
    return value


def _reject_unknown(row: dict[str, Any], allowed: set[str], label: str) -> None:
    unknown = sorted(set(row) - allowed)
    if unknown:
        raise ValueError(f"{label} contains unsupported fields: {unknown}")


def _text(value: Any, default: str) -> str:
    text = str(value).strip() if value is not None else ""
    return text or default


def _string_list(value: Any) -> list[str]:
    if not isinstance(value, list):
        return []
    output: list[str] = []
    seen: set[str] = set()
    for item in value:
        text = str(item).strip()
        key = text.casefold()
        if text and key not in seen:
            output.append(text)
            seen.add(key)
    return output


def _validate_unique(rows: tuple[Any, ...], attribute: str) -> None:
    values = [getattr(row, attribute) for row in rows]
    duplicates = sorted({value for value in values if values.count(value) > 1})
    if duplicates:
        raise ValueError(f"duplicate {attribute} values: {duplicates}")
