from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Mapping


EDITING_AGENT_SCHEMA_VERSION = "1.0.0"
EDITING_ACTIONS = frozenset({"replace", "extend", "shorten", "keep"})
EVIDENCE_SOURCES = frozenset(
    {
        "transcript",
        "narrative_beat",
        "shot_catalog",
        "critic",
        "repair",
        "vlm_critic",
        "tool",
    }
)


@dataclass(frozen=True)
class EvidenceRecord:
    source: str
    reference_id: str
    claim: str
    score: float

    @classmethod
    def from_dict(cls, data: Any) -> "EvidenceRecord":
        row = _mapping(data, "evidence")
        _exact_keys(row, {"source", "reference_id", "claim", "score"}, "evidence")
        result = cls(
            source=_text(row.get("source")).casefold(),
            reference_id=_text(row.get("reference_id")),
            claim=_text(row.get("claim")),
            score=_number(row.get("score"), "evidence.score"),
        )
        result.validate()
        return result

    def validate(self) -> None:
        if self.source not in EVIDENCE_SOURCES:
            raise ValueError(f"unsupported evidence source: {self.source}")
        if not self.reference_id or not self.claim:
            raise ValueError("evidence reference_id and claim must not be empty")
        if not 0.0 <= self.score <= 1.0:
            raise ValueError("evidence score must be between 0 and 1")

    def to_dict(self) -> dict[str, Any]:
        return {
            "source": self.source,
            "reference_id": self.reference_id,
            "claim": self.claim,
            "score": self.score,
        }


@dataclass(frozen=True)
class EditingDecision:
    decision_id: str
    action: str
    target_clip: str
    reasoning: str
    visual_requirement: str
    confidence: float
    evidence: tuple[EvidenceRecord, ...]
    candidate_asset: str | None = None
    target_duration: float | None = None

    @classmethod
    def from_dict(cls, data: Any) -> "EditingDecision":
        row = _mapping(data, "editing decision")
        _exact_keys(
            row,
            {
                "decision_id",
                "action",
                "target_clip",
                "reasoning",
                "visual_requirement",
                "confidence",
                "evidence",
                "candidate_asset",
                "target_duration",
            },
            "editing decision",
        )
        raw_evidence = row.get("evidence")
        if not isinstance(raw_evidence, list) or not raw_evidence:
            raise ValueError("editing decision requires evidence")
        result = cls(
            decision_id=_text(row.get("decision_id")),
            action=_text(row.get("action")).casefold(),
            target_clip=_text(row.get("target_clip")),
            reasoning=_text(row.get("reasoning")),
            visual_requirement=_text(row.get("visual_requirement")),
            confidence=_number(row.get("confidence"), "decision.confidence"),
            evidence=tuple(EvidenceRecord.from_dict(item) for item in raw_evidence),
            candidate_asset=_optional_text(row.get("candidate_asset")),
            target_duration=(
                _number(row["target_duration"], "decision.target_duration")
                if row.get("target_duration") is not None
                else None
            ),
        )
        result.validate()
        return result

    def validate(self) -> None:
        if not all(
            (self.decision_id, self.target_clip, self.reasoning, self.visual_requirement)
        ):
            raise ValueError("editing decision identity and reasoning must not be empty")
        if self.action not in EDITING_ACTIONS:
            raise ValueError(f"unsupported editing agent action: {self.action}")
        if not 0.0 <= self.confidence <= 1.0:
            raise ValueError("decision confidence must be between 0 and 1")
        if self.action in {"replace", "extend"} and not self.candidate_asset:
            raise ValueError(f"{self.action} decision requires candidate_asset")
        if self.action in {"keep", "shorten"} and self.candidate_asset is not None:
            raise ValueError(f"{self.action} decision must not set candidate_asset")
        if self.action == "shorten" and (
            self.target_duration is None or self.target_duration <= 0
        ):
            raise ValueError("shorten decision requires positive target_duration")
        if self.action != "shorten" and self.target_duration is not None:
            raise ValueError("target_duration is currently supported only for shorten")
        for item in self.evidence:
            item.validate()

    def to_dict(self) -> dict[str, Any]:
        return {
            "decision_id": self.decision_id,
            "action": self.action,
            "target_clip": self.target_clip,
            "reasoning": self.reasoning,
            "visual_requirement": self.visual_requirement,
            "confidence": self.confidence,
            "evidence": [item.to_dict() for item in self.evidence],
            "candidate_asset": self.candidate_asset,
            "target_duration": self.target_duration,
        }


@dataclass(frozen=True)
class EditingDecisionDocument:
    agent: str
    state_fingerprint: str
    decisions: tuple[EditingDecision, ...]
    tool_trace: tuple[dict[str, Any], ...]
    schema_version: str = EDITING_AGENT_SCHEMA_VERSION

    @classmethod
    def from_dict(cls, data: Any) -> "EditingDecisionDocument":
        row = _mapping(data, "editing decision document")
        _exact_keys(
            row,
            {"schema_version", "agent", "state_fingerprint", "decisions", "tool_trace"},
            "editing decision document",
        )
        raw_decisions = row.get("decisions")
        raw_trace = row.get("tool_trace")
        if not isinstance(raw_decisions, list) or not raw_decisions:
            raise ValueError("editing decision document requires decisions")
        if not isinstance(raw_trace, list):
            raise ValueError("editing decision document requires tool_trace")
        result = cls(
            schema_version=_text(row.get("schema_version")),
            agent=_text(row.get("agent")),
            state_fingerprint=_text(row.get("state_fingerprint")),
            decisions=tuple(EditingDecision.from_dict(item) for item in raw_decisions),
            tool_trace=tuple(dict(_mapping(item, "tool trace item")) for item in raw_trace),
        )
        result.validate()
        return result

    def validate(self) -> None:
        if self.schema_version != EDITING_AGENT_SCHEMA_VERSION:
            raise ValueError("unsupported editing decision schema_version")
        if not self.agent or not _is_sha256(self.state_fingerprint):
            raise ValueError("editing decision agent and state fingerprint are required")
        decision_ids = [decision.decision_id for decision in self.decisions]
        clip_ids = [decision.target_clip for decision in self.decisions]
        if len(decision_ids) != len(set(decision_ids)):
            raise ValueError("decision_id values must be unique")
        if len(clip_ids) != len(set(clip_ids)):
            raise ValueError("one editing decision is allowed per target clip")
        for decision in self.decisions:
            decision.validate()
        for item in self.tool_trace:
            required = {"call_id", "tool", "arguments", "result"}
            if set(item) != required:
                raise ValueError("tool trace item keys do not match contract")

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": self.schema_version,
            "agent": self.agent,
            "state_fingerprint": self.state_fingerprint,
            "decisions": [decision.to_dict() for decision in self.decisions],
            "tool_trace": [dict(item) for item in self.tool_trace],
        }


def evidence(
    source: str,
    reference_id: str,
    claim: str,
    score: float,
) -> EvidenceRecord:
    result = EvidenceRecord(source, reference_id, claim, round(float(score), 6))
    result.validate()
    return result


def _mapping(value: Any, label: str) -> Mapping[str, Any]:
    if not isinstance(value, Mapping):
        raise ValueError(f"{label} must be an object")
    return value


def _exact_keys(row: Mapping[str, Any], expected: set[str], label: str) -> None:
    if set(row) != expected:
        raise ValueError(
            f"{label} keys mismatch; missing={sorted(expected - set(row))}, "
            f"unsupported={sorted(set(row) - expected)}"
        )


def _text(value: Any) -> str:
    return str(value).strip() if value is not None else ""


def _optional_text(value: Any) -> str | None:
    result = _text(value)
    return result or None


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


def _is_sha256(value: str) -> bool:
    return len(value) == 64 and all(char in "0123456789abcdef" for char in value.casefold())
