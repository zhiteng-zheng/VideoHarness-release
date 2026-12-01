from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any


CRITIC_SCHEMA_VERSION = "1.0.0"
CRITIC_ISSUE_TYPES = frozenset(
    {
        "semantic_mismatch",
        "duration_shortfall",
        "visual_repetition",
        "missing_evidence",
        "quality_issue",
    }
)
CRITIC_SEVERITIES = frozenset({"low", "medium", "high"})


@dataclass(frozen=True)
class CriticIssue:
    issue_id: str
    clip_id: str
    type: str
    severity: str
    evidence: str
    suggested_action: str

    @classmethod
    def from_dict(cls, data: Any) -> "CriticIssue":
        row = _required_mapping(data, "critic issue")
        _reject_unknown(
            row,
            {
                "issue_id",
                "clip_id",
                "type",
                "severity",
                "evidence",
                "suggested_action",
            },
            "critic issue",
        )
        result = cls(
            issue_id=_text(row.get("issue_id")),
            clip_id=_text(row.get("clip_id")),
            type=_text(row.get("type")).casefold(),
            severity=_text(row.get("severity")).casefold(),
            evidence=_text(row.get("evidence")),
            suggested_action=_text(row.get("suggested_action")),
        )
        result.validate()
        return result

    def validate(self) -> None:
        if not all(
            (
                self.issue_id,
                self.clip_id,
                self.evidence,
                self.suggested_action,
            )
        ):
            raise ValueError("critic issue fields must not be empty")
        if self.type not in CRITIC_ISSUE_TYPES:
            raise ValueError(f"unsupported critic issue type: {self.type}")
        if self.severity not in CRITIC_SEVERITIES:
            raise ValueError(f"unsupported critic issue severity: {self.severity}")

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class CriticReport:
    timeline_id: str
    overall_score: float
    issues: tuple[CriticIssue, ...]

    @classmethod
    def from_dict(cls, data: Any) -> "CriticReport":
        row = _required_mapping(data, "critic report")
        _reject_unknown(row, {"timeline_id", "overall_score", "issues"}, "critic report")
        raw_issues = row.get("issues")
        if not isinstance(raw_issues, list):
            raise ValueError("critic report requires issues array")
        score = _number(row.get("overall_score"), "overall_score")
        result = cls(
            timeline_id=_text(row.get("timeline_id")),
            overall_score=score,
            issues=tuple(CriticIssue.from_dict(item) for item in raw_issues),
        )
        result.validate()
        return result

    def validate(self) -> None:
        if not self.timeline_id:
            raise ValueError("critic timeline_id must not be empty")
        if not 0.0 <= self.overall_score <= 1.0:
            raise ValueError("critic overall_score must be between 0 and 1")
        _validate_unique(self.issues, "issue_id")

    def to_dict(self) -> dict[str, Any]:
        return {
            "timeline_id": self.timeline_id,
            "overall_score": self.overall_score,
            "issues": [issue.to_dict() for issue in self.issues],
        }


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
        raise ValueError(f"{label} must be numeric")
    try:
        result = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{label} must be numeric") from exc
    if result != result or result in (float("inf"), float("-inf")):
        raise ValueError(f"{label} must be finite")
    return result


def _validate_unique(rows: tuple[Any, ...], attribute: str) -> None:
    values = [getattr(row, attribute) for row in rows]
    duplicates = sorted({value for value in values if values.count(value) > 1})
    if duplicates:
        raise ValueError(f"duplicate {attribute} values: {duplicates}")
