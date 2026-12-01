from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any


EDIT_SCHEMA_VERSION = "1.0.0"
EDIT_SEQUENCE_SCHEMA_VERSION = "1.0.0"
EDIT_ROLES = frozenset({"a_roll", "b_roll", "establishing", "transition"})
EDIT_ACTION_TYPES = frozenset({"hold", "zoom", "cut", "overlay"})


@dataclass(frozen=True)
class DurationStrategy:
    preferred_duration: float
    reason: str

    @classmethod
    def from_dict(cls, data: Any) -> "DurationStrategy":
        row = _required_mapping(data, "duration_strategy")
        _reject_unknown(row, {"preferred_duration", "reason"}, "duration_strategy")
        duration = row.get("preferred_duration")
        if isinstance(duration, bool):
            raise ValueError("preferred_duration must be numeric seconds")
        result = cls(
            preferred_duration=float(duration),
            reason=_text(row.get("reason"), ""),
        )
        if result.preferred_duration <= 0 or not result.reason:
            raise ValueError("duration strategy requires positive duration and reason")
        return result


@dataclass(frozen=True)
class EditingAction:
    type: str
    reason: str

    @classmethod
    def from_dict(cls, data: Any) -> "EditingAction":
        row = _required_mapping(data, "editing action")
        _reject_unknown(row, {"type", "reason"}, "editing action")
        result = cls(
            type=_text(row.get("type"), "").casefold(),
            reason=_text(row.get("reason"), ""),
        )
        if result.type not in EDIT_ACTION_TYPES:
            raise ValueError(f"unsupported editing action type: {result.type}")
        if not result.reason:
            raise ValueError("editing action reason must not be empty")
        return result


@dataclass(frozen=True)
class EditDecision:
    edit_id: str
    beat_id: str
    shot_id: str
    role: str
    duration_strategy: DurationStrategy
    editing_actions: tuple[EditingAction, ...]
    transition_reason: str
    confidence: float

    @classmethod
    def from_dict(cls, data: Any) -> "EditDecision":
        row = _required_mapping(data, "edit decision")
        _reject_unknown(
            row,
            {
                "edit_id",
                "beat_id",
                "shot_id",
                "role",
                "duration_strategy",
                "editing_actions",
                "transition_reason",
                "confidence",
            },
            "edit decision",
        )
        actions = row.get("editing_actions")
        if not isinstance(actions, list) or not actions:
            raise ValueError("edit decision requires at least one editing action")
        confidence = row.get("confidence")
        if isinstance(confidence, bool):
            raise ValueError("edit confidence must be numeric")
        result = cls(
            edit_id=_text(row.get("edit_id"), ""),
            beat_id=_text(row.get("beat_id"), ""),
            shot_id=_text(row.get("shot_id"), ""),
            role=_text(row.get("role"), "").casefold(),
            duration_strategy=DurationStrategy.from_dict(row.get("duration_strategy")),
            editing_actions=tuple(EditingAction.from_dict(item) for item in actions),
            transition_reason=_text(row.get("transition_reason"), ""),
            confidence=float(confidence),
        )
        result.validate()
        return result

    def validate(self) -> None:
        if not self.edit_id or not self.beat_id or not self.shot_id:
            raise ValueError("edit_id, beat_id, and shot_id must not be empty")
        if self.role not in EDIT_ROLES:
            raise ValueError(f"unsupported edit role: {self.role}")
        if not 0.0 <= self.confidence <= 1.0:
            raise ValueError("edit confidence must be between 0 and 1")

    def to_dict(self) -> dict[str, Any]:
        data = asdict(self)
        data["editing_actions"] = [asdict(action) for action in self.editing_actions]
        return data


@dataclass(frozen=True)
class EditDecisionDocument:
    decisions: tuple[EditDecision, ...]
    source_alignment_plan: str = ""
    planner: dict[str, Any] = field(default_factory=dict)
    schema_version: str = EDIT_SCHEMA_VERSION

    @classmethod
    def from_dict(cls, data: Any) -> "EditDecisionDocument":
        row = _required_mapping(data, "edit decision document")
        _reject_unknown(
            row,
            {"schema_version", "source_alignment_plan", "planner", "decisions"},
            "edit decision document",
        )
        raw_decisions = row.get("decisions")
        if not isinstance(raw_decisions, list) or not raw_decisions:
            raise ValueError("edit decision document requires decisions")
        result = cls(
            decisions=tuple(EditDecision.from_dict(item) for item in raw_decisions),
            source_alignment_plan=_text(row.get("source_alignment_plan"), ""),
            planner=dict(_mapping(row.get("planner"))),
            schema_version=_text(row.get("schema_version"), EDIT_SCHEMA_VERSION),
        )
        if result.schema_version != EDIT_SCHEMA_VERSION:
            raise ValueError(f"unsupported edit schema_version: {result.schema_version}")
        _validate_unique(result.decisions, "edit_id")
        _validate_unique(result.decisions, "beat_id")
        return result

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": self.schema_version,
            "source_alignment_plan": self.source_alignment_plan,
            "planner": self.planner,
            "decisions": [decision.to_dict() for decision in self.decisions],
        }


@dataclass(frozen=True)
class EditSequenceItem:
    beat_id: str
    selected_shot: str
    order: int
    selection_reason: str

    @classmethod
    def from_dict(cls, data: Any) -> "EditSequenceItem":
        row = _required_mapping(data, "edit sequence item")
        _reject_unknown(
            row,
            {"beat_id", "selected_shot", "order", "selection_reason"},
            "edit sequence item",
        )
        order = row.get("order")
        if isinstance(order, bool):
            raise ValueError("edit sequence order must be an integer")
        result = cls(
            beat_id=_text(row.get("beat_id"), ""),
            selected_shot=_text(row.get("selected_shot"), ""),
            order=int(order),
            selection_reason=_text(row.get("selection_reason"), ""),
        )
        if not result.beat_id or not result.selected_shot or not result.selection_reason:
            raise ValueError("edit sequence item fields must not be empty")
        if result.order <= 0:
            raise ValueError("edit sequence order must be positive")
        return result


@dataclass(frozen=True)
class EditSequenceDocument:
    sequence: tuple[EditSequenceItem, ...]
    source_alignment_plan: str = ""
    planner: dict[str, Any] = field(default_factory=dict)
    schema_version: str = EDIT_SEQUENCE_SCHEMA_VERSION

    @classmethod
    def from_dict(cls, data: Any) -> "EditSequenceDocument":
        row = _required_mapping(data, "edit sequence document")
        _reject_unknown(
            row,
            {"schema_version", "source_alignment_plan", "planner", "sequence"},
            "edit sequence document",
        )
        raw_sequence = row.get("sequence")
        if not isinstance(raw_sequence, list) or not raw_sequence:
            raise ValueError("edit sequence document requires sequence")
        result = cls(
            sequence=tuple(EditSequenceItem.from_dict(item) for item in raw_sequence),
            source_alignment_plan=_text(row.get("source_alignment_plan"), ""),
            planner=dict(_mapping(row.get("planner"))),
            schema_version=_text(
                row.get("schema_version"), EDIT_SEQUENCE_SCHEMA_VERSION
            ),
        )
        if result.schema_version != EDIT_SEQUENCE_SCHEMA_VERSION:
            raise ValueError(
                f"unsupported edit sequence schema_version: {result.schema_version}"
            )
        _validate_unique(result.sequence, "beat_id")
        if [item.order for item in result.sequence] != list(
            range(1, len(result.sequence) + 1)
        ):
            raise ValueError("edit sequence order must be contiguous from 1")
        return result

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": self.schema_version,
            "source_alignment_plan": self.source_alignment_plan,
            "planner": self.planner,
            "sequence": [asdict(item) for item in self.sequence],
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


def _validate_unique(rows: tuple[Any, ...], attribute: str) -> None:
    values = [getattr(row, attribute) for row in rows]
    duplicates = sorted({value for value in values if values.count(value) > 1})
    if duplicates:
        raise ValueError(f"duplicate {attribute} values: {duplicates}")
