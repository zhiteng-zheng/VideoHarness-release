from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any


REPAIR_SCHEMA_VERSION = "1.0.0"
REPAIR_ACTIONS = frozenset({"replace", "extend", "shorten", "remove", "keep"})


@dataclass(frozen=True)
class RepairDecision:
    clip_id: str
    action: str
    candidate_asset: str
    reason: str
    target_duration: float | None = None

    @classmethod
    def from_dict(cls, data: Any) -> "RepairDecision":
        if not isinstance(data, dict):
            raise ValueError("repair decision must be an object")
        unknown = sorted(
            set(data) - {"clip_id", "action", "candidate_asset", "reason", "target_duration"}
        )
        if unknown:
            raise ValueError(f"repair decision contains unsupported fields: {unknown}")
        result = cls(
            clip_id=_text(data.get("clip_id")),
            action=_text(data.get("action")).casefold(),
            candidate_asset=_text(data.get("candidate_asset")),
            reason=_text(data.get("reason")),
            target_duration=(
                float(data["target_duration"])
                if data.get("target_duration") is not None
                else None
            ),
        )
        result.validate()
        return result

    def validate(self) -> None:
        if not self.clip_id or not self.reason:
            raise ValueError("repair clip_id and reason must not be empty")
        if self.action not in REPAIR_ACTIONS:
            raise ValueError(f"unsupported repair action: {self.action}")
        if self.action in {"replace", "extend"} and not self.candidate_asset:
            raise ValueError(f"repair action {self.action} requires candidate_asset")
        if self.action in {"shorten", "remove", "keep"} and self.candidate_asset:
            raise ValueError(f"repair action {self.action} must not set candidate_asset")
        if self.action == "shorten":
            if self.target_duration is None or self.target_duration <= 0:
                raise ValueError("repair action shorten requires positive target_duration")
        elif self.target_duration is not None:
            raise ValueError("target_duration is supported only for shorten")

    def to_dict(self) -> dict[str, Any]:
        payload = asdict(self)
        if self.target_duration is None:
            payload.pop("target_duration")
        return payload


@dataclass(frozen=True)
class RepairPlan:
    repairs: tuple[RepairDecision, ...]

    @classmethod
    def from_dict(cls, data: Any) -> "RepairPlan":
        if not isinstance(data, dict) or set(data) != {"repairs"}:
            raise ValueError("repair plan must contain only repairs")
        rows = data.get("repairs")
        if not isinstance(rows, list):
            raise ValueError("repair plan requires repairs array")
        result = cls(repairs=tuple(RepairDecision.from_dict(row) for row in rows))
        ids = [repair.clip_id for repair in result.repairs]
        if len(ids) != len(set(ids)):
            raise ValueError("repair plan requires unique clip_id values")
        return result

    def to_dict(self) -> dict[str, Any]:
        return {"repairs": [repair.to_dict() for repair in self.repairs]}


def _text(value: Any) -> str:
    return str(value).strip() if value is not None else ""
