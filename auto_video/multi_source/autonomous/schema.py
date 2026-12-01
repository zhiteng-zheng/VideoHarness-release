from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path
from types import MappingProxyType
from typing import Any, Mapping, Sequence

from auto_video.multi_source.editing.common import (
    fingerprint,
    integer,
    number,
    require_fields,
    sha256,
    strict_mapping,
    text,
)
from auto_video.multi_source.real_production.project_schema import (
    MAX_REAL_TARGET_DURATION,
    MIN_REAL_TARGET_DURATION,
)
from auto_video.source_identity import parse_namespaced_id, validate_source_id


AUTONOMOUS_REQUEST_VERSION = "1.3.0"


def narration_beat_text_matches(
    full_text: str,
    beat_texts: Sequence[str],
) -> bool:
    """Require an exact character-for-character narration segmentation."""

    return str(full_text) == "".join(str(value) for value in beat_texts)
LEGACY_AUTONOMOUS_REQUEST_VERSIONS = frozenset({"1.0.0", "1.1.0", "1.2.0"})
PRE_ADAPTIVE_REQUEST_VERSIONS = frozenset({"1.0.0", "1.1.0"})
SOURCE_EVIDENCE_VERSION = "1.0.0"
GLOBAL_STORY_PLAN_VERSION = "1.1.0"
LEGACY_GLOBAL_STORY_PLAN_VERSIONS = frozenset({"1.0.0"})
UNIFIED_SCRIPT_VERSION = "1.0.0"
PLANNING_CRITIC_VERSION = "1.0.0"
EVIDENCE_CAPACITY_REPAIR_VERSION = "1.0.0"
AGENT_MANIFEST_VERSION = "1.0.0"
CAPACITY_RELATION_EQUALITY_TOLERANCE = 1e-5
CAPACITY_RELATION_POSITIVE_TOLERANCE = 1e-6
GLOBAL_ASSIGNMENT_RESIDUAL_COMPLEXITY_PREFIX = (
    "global_unique_shot_scarcity assignment-residual"
)
GLOBAL_ASSIGNMENT_CONFLICT_COMPLEXITY_PREFIX = "global_assignment_contention"
AGENT_MODES = frozenset({"production", "fixture"})
SOURCE_USAGE_POLICIES = frozenset({"editorial_choice", "cover_all", "balanced"})
MATERIAL_FEEDBACK_POLICIES = frozenset({"locked_script", "adaptive"})


@dataclass(frozen=True)
class AutonomousSourceRequest:
    source_id: str
    source_path: str
    portable_path: str
    sha256: str
    file_size: int
    display_name: str

    def __post_init__(self) -> None:
        object.__setattr__(self, "source_id", validate_source_id(self.source_id))
        source_path = text(self.source_path, "source_path")
        if not Path(source_path).is_absolute():
            raise ValueError("autonomous request source_path must be an explicit absolute path")
        object.__setattr__(self, "source_path", str(Path(source_path).resolve()))
        portable = text(self.portable_path, "portable_path").replace("\\", "/")
        if portable != f"inputs/{self.source_id}{Path(source_path).suffix.casefold()}":
            raise ValueError("autonomous source portable_path is not deterministic")
        object.__setattr__(self, "portable_path", portable)
        object.__setattr__(self, "sha256", sha256(self.sha256, "source sha256"))
        object.__setattr__(self, "file_size", integer(self.file_size, "file_size", minimum=1))
        object.__setattr__(self, "display_name", text(self.display_name, "display_name"))

    @classmethod
    def from_dict(cls, data: Any) -> "AutonomousSourceRequest":
        row = strict_mapping(data, "autonomous source request")
        require_fields(
            row,
            required={"source_id", "source_path", "portable_path", "sha256", "file_size", "display_name"},
            label="autonomous source request",
        )
        return cls(**dict(row))

    def to_dict(self) -> dict[str, Any]:
        return {
            "source_id": self.source_id,
            "source_path": self.source_path,
            "portable_path": self.portable_path,
            "sha256": self.sha256,
            "file_size": self.file_size,
            "display_name": self.display_name,
        }


@dataclass(frozen=True)
class AutonomousEditRequest:
    project_id: str
    instruction: str
    target_duration: float
    language: str
    style: str
    mode: str
    sources: tuple[AutonomousSourceRequest, ...]
    overrides: Mapping[str, str | None]
    override_sha256s: Mapping[str, str | None]
    source_usage_policy: str | None = None
    material_feedback_policy: str = "locked_script"
    material_feedback_max_rounds: int = 5
    script_anchor_claims: tuple[str, ...] = ()
    frozen_required_source_ids: tuple[str, ...] | None = None
    schema_version: str = AUTONOMOUS_REQUEST_VERSION

    def __post_init__(self) -> None:
        if self.schema_version not in (
            {AUTONOMOUS_REQUEST_VERSION} | LEGACY_AUTONOMOUS_REQUEST_VERSIONS
        ):
            raise ValueError("unsupported autonomous request schema_version")
        object.__setattr__(self, "project_id", validate_source_id(self.project_id, label="project_id"))
        if not isinstance(self.instruction, str):
            raise ValueError("instruction must be a string")
        object.__setattr__(self, "instruction", self.instruction.strip())
        duration = number(self.target_duration, "target_duration", minimum=2.0)
        if self.mode not in AGENT_MODES:
            raise ValueError(f"agent mode must be one of {sorted(AGENT_MODES)}")
        if self.mode == "production" and not (
            MIN_REAL_TARGET_DURATION <= duration <= MAX_REAL_TARGET_DURATION
        ):
            raise ValueError(
                "production target_duration must be in "
                f"[{MIN_REAL_TARGET_DURATION:.0f}, {MAX_REAL_TARGET_DURATION:.0f}]"
            )
        if self.mode == "fixture" and duration > 90.0:
            raise ValueError("fixture target_duration must not exceed 90 seconds")
        object.__setattr__(self, "target_duration", duration)
        object.__setattr__(self, "language", text(self.language, "language"))
        object.__setattr__(self, "style", text(self.style, "style"))
        sources = tuple(self.sources)
        if not sources or not all(isinstance(value, AutonomousSourceRequest) for value in sources):
            raise ValueError("autonomous request requires at least one source video")
        if self.schema_version == "1.0.0" and len(sources) < 2:
            raise ValueError("legacy autonomous requests require at least two source videos")
        expected_ids = [f"source_{index:03d}" for index in range(1, len(sources) + 1)]
        if [value.source_id for value in sources] != expected_ids:
            raise ValueError("autonomous sources must preserve deterministic input order")
        keys = [os.path.normcase(os.path.normpath(value.source_path)) for value in sources]
        if len(keys) != len(set(keys)):
            raise ValueError("autonomous request contains duplicate source paths")
        object.__setattr__(self, "sources", sources)
        usage_policy = self.source_usage_policy
        if self.schema_version == "1.0.0":
            if usage_policy not in {None, "cover_all"}:
                raise ValueError("legacy autonomous requests use cover_all source policy")
            usage_policy = "cover_all"
        if usage_policy not in SOURCE_USAGE_POLICIES:
            raise ValueError(
                f"source_usage_policy must be one of {sorted(SOURCE_USAGE_POLICIES)}"
            )
        object.__setattr__(self, "source_usage_policy", usage_policy)
        frozen_required = self.frozen_required_source_ids
        if self.schema_version == AUTONOMOUS_REQUEST_VERSION:
            if frozen_required is None:
                raise ValueError(
                    "current autonomous requests require frozen required_source_ids"
                )
            frozen_required = tuple(
                validate_source_id(value) for value in frozen_required
            )
            if len(frozen_required) != len(set(frozen_required)):
                raise ValueError("required_source_ids must be unique")
            available_order = tuple(value.source_id for value in sources)
            if tuple(
                value for value in available_order if value in set(frozen_required)
            ) != frozen_required:
                raise ValueError(
                    "required_source_ids must be an ordered subset of request sources"
                )
            expected_required = bool(usage_policy in {"cover_all", "balanced"})
            if expected_required != bool(frozen_required):
                raise ValueError(
                    "required_source_ids must be non-empty exactly for cover_all or balanced"
                )
        elif frozen_required is not None:
            raise ValueError(
                "legacy autonomous requests cannot declare required_source_ids"
            )
        object.__setattr__(self, "frozen_required_source_ids", frozen_required)
        material_policy = self.material_feedback_policy
        if self.schema_version in PRE_ADAPTIVE_REQUEST_VERSIONS:
            material_policy = "locked_script"
        if material_policy not in MATERIAL_FEEDBACK_POLICIES:
            raise ValueError(
                "material_feedback_policy must be one of "
                f"{sorted(MATERIAL_FEEDBACK_POLICIES)}"
            )
        object.__setattr__(self, "material_feedback_policy", material_policy)
        rounds = integer(
            self.material_feedback_max_rounds,
            "material_feedback_max_rounds",
            minimum=1,
        )
        if rounds > 5:
            raise ValueError("material_feedback_max_rounds must not exceed 5")
        object.__setattr__(self, "material_feedback_max_rounds", rounds)
        anchors = tuple(text(value, "script anchor claim") for value in self.script_anchor_claims)
        if len(anchors) != len(set(anchors)):
            raise ValueError("script_anchor_claims must be unique")
        object.__setattr__(self, "script_anchor_claims", anchors)
        object.__setattr__(self, "overrides", MappingProxyType(_overrides(self.overrides)))
        hashes = _override_hashes(self.override_sha256s)
        for name, path in self.overrides.items():
            if (path is None) != (hashes[name] is None):
                raise ValueError(f"override {name} path/hash presence mismatch")
        object.__setattr__(self, "override_sha256s", MappingProxyType(hashes))

    @classmethod
    def from_dict(cls, data: Any) -> "AutonomousEditRequest":
        row = strict_mapping(data, "autonomous edit request")
        schema_version = row.get("schema_version")
        pre_adaptive = schema_version in PRE_ADAPTIVE_REQUEST_VERSIONS
        required = {
            "schema_version", "project_id", "instruction", "target_duration",
            "language", "style", "mode", "sources", "overrides", "fingerprint",
            "override_sha256s",
        }
        if schema_version != "1.0.0":
            required.add("source_usage_policy")
        if not pre_adaptive:
            required.update(
                {
                    "material_feedback_policy",
                    "material_feedback_max_rounds",
                    "script_anchor_claims",
                }
            )
        if schema_version == AUTONOMOUS_REQUEST_VERSION:
            required.add("required_source_ids")
        require_fields(
            row,
            required=required,
            label="autonomous edit request",
        )
        if not isinstance(row["sources"], list):
            raise ValueError("autonomous request sources must be an array")
        anchors = row.get("script_anchor_claims", [])
        if not isinstance(anchors, list):
            raise ValueError("script_anchor_claims must be an array")
        required_source_ids = row.get("required_source_ids")
        if required_source_ids is not None and not isinstance(required_source_ids, list):
            raise ValueError("required_source_ids must be an array")
        result = cls(
            project_id=row["project_id"],
            instruction=row["instruction"],
            target_duration=row["target_duration"],
            language=row["language"],
            style=row["style"],
            mode=row["mode"],
            sources=tuple(AutonomousSourceRequest.from_dict(value) for value in row["sources"]),
            overrides=row["overrides"],
            override_sha256s=row["override_sha256s"],
            source_usage_policy=row.get("source_usage_policy"),
            material_feedback_policy=row.get(
                "material_feedback_policy", "locked_script"
            ),
            material_feedback_max_rounds=row.get(
                "material_feedback_max_rounds", 5
            ),
            script_anchor_claims=tuple(anchors),
            frozen_required_source_ids=(
                tuple(required_source_ids)
                if required_source_ids is not None
                else None
            ),
            schema_version=row["schema_version"],
        )
        if sha256(row["fingerprint"], "request fingerprint") != result.fingerprint:
            raise ValueError("autonomous request fingerprint mismatch")
        return result

    @property
    def fingerprint(self) -> str:
        return fingerprint(self._payload())

    def to_dict(self) -> dict[str, Any]:
        payload = self._payload()
        payload["fingerprint"] = self.fingerprint
        return payload

    def _payload(self) -> dict[str, Any]:
        payload = {
            "schema_version": self.schema_version,
            "project_id": self.project_id,
            "instruction": self.instruction,
            "target_duration": self.target_duration,
            "language": self.language,
            "style": self.style,
            "mode": self.mode,
            "sources": [value.to_dict() for value in self.sources],
            "overrides": dict(self.overrides),
            "override_sha256s": dict(self.override_sha256s),
        }
        if self.schema_version != "1.0.0":
            payload["source_usage_policy"] = self.source_usage_policy
        if self.schema_version in {"1.2.0", AUTONOMOUS_REQUEST_VERSION}:
            payload.update(
                {
                    "material_feedback_policy": self.material_feedback_policy,
                    "material_feedback_max_rounds": self.material_feedback_max_rounds,
                    "script_anchor_claims": list(self.script_anchor_claims),
                }
            )
        if self.schema_version == AUTONOMOUS_REQUEST_VERSION:
            payload["required_source_ids"] = list(
                self.frozen_required_source_ids or ()
            )
        return payload

    @property
    def required_source_ids(self) -> tuple[str, ...]:
        if self.frozen_required_source_ids is not None:
            return self.frozen_required_source_ids
        if self.source_usage_policy in {"cover_all", "balanced"}:
            return tuple(value.source_id for value in self.sources)
        return ()

@dataclass(frozen=True)
class SourceEvidencePack:
    project_id: str
    corpus_fingerprint: str
    source_id: str
    display_name: str
    transcript_fingerprint: str
    shot_catalog_fingerprint: str
    duration: float
    segments: tuple[Mapping[str, Any], ...]
    shots: tuple[Mapping[str, Any], ...]
    schema_version: str = SOURCE_EVIDENCE_VERSION

    def __post_init__(self) -> None:
        if self.schema_version != SOURCE_EVIDENCE_VERSION:
            raise ValueError("unsupported source evidence schema_version")
        object.__setattr__(self, "project_id", validate_source_id(self.project_id, label="project_id"))
        object.__setattr__(self, "source_id", validate_source_id(self.source_id))
        object.__setattr__(self, "display_name", text(self.display_name, "display_name"))
        for name in ("corpus_fingerprint", "transcript_fingerprint", "shot_catalog_fingerprint"):
            object.__setattr__(self, name, sha256(getattr(self, name), name))
        object.__setattr__(self, "duration", number(self.duration, "duration", minimum=0.001))
        segments = tuple(_evidence_row(value, "segment", self.source_id) for value in self.segments)
        shots = tuple(_evidence_row(value, "shot", self.source_id) for value in self.shots)
        if not shots:
            raise ValueError("source evidence pack requires at least one shot")
        object.__setattr__(self, "segments", segments)
        object.__setattr__(self, "shots", shots)

    @classmethod
    def from_dict(cls, data: Any) -> "SourceEvidencePack":
        row = strict_mapping(data, "source evidence pack")
        require_fields(
            row,
            required={
                "schema_version", "project_id", "corpus_fingerprint", "source_id",
                "display_name", "transcript_fingerprint", "shot_catalog_fingerprint",
                "duration", "segments", "shots", "fingerprint",
            },
            label="source evidence pack",
        )
        if not isinstance(row["segments"], list) or not isinstance(row["shots"], list):
            raise ValueError("source evidence segments/shots must be arrays")
        result = cls(**{key: value for key, value in row.items() if key != "fingerprint"})
        if sha256(row["fingerprint"], "evidence fingerprint") != result.fingerprint:
            raise ValueError("source evidence fingerprint mismatch")
        return result

    @property
    def fingerprint(self) -> str:
        return fingerprint(self._payload())

    def to_dict(self) -> dict[str, Any]:
        payload = self._payload()
        payload["fingerprint"] = self.fingerprint
        return payload

    def _payload(self) -> dict[str, Any]:
        return {
            "schema_version": self.schema_version,
            "project_id": self.project_id,
            "corpus_fingerprint": self.corpus_fingerprint,
            "source_id": self.source_id,
            "display_name": self.display_name,
            "transcript_fingerprint": self.transcript_fingerprint,
            "shot_catalog_fingerprint": self.shot_catalog_fingerprint,
            "duration": self.duration,
            "segments": [dict(value) for value in self.segments],
            "shots": [dict(value) for value in self.shots],
        }


@dataclass(frozen=True)
class GlobalStoryPlan:
    project_id: str
    request_fingerprint: str
    corpus_fingerprint: str
    provider_fingerprint: str
    attempt: int
    title: str
    thesis: str
    chapters: tuple[Mapping[str, Any], ...]
    beat_evidence: tuple[Mapping[str, Any], ...]
    editorial_brief: Mapping[str, Any] | None = None
    schema_version: str = GLOBAL_STORY_PLAN_VERSION

    def __post_init__(self) -> None:
        if (
            self.schema_version != GLOBAL_STORY_PLAN_VERSION
            and self.schema_version not in LEGACY_GLOBAL_STORY_PLAN_VERSIONS
        ):
            raise ValueError("unsupported global story plan schema_version")
        object.__setattr__(self, "project_id", validate_source_id(self.project_id, label="project_id"))
        for name in ("request_fingerprint", "corpus_fingerprint", "provider_fingerprint"):
            object.__setattr__(self, name, sha256(getattr(self, name), name))
        object.__setattr__(self, "attempt", integer(self.attempt, "attempt", minimum=1))
        object.__setattr__(self, "title", text(self.title, "story title"))
        object.__setattr__(self, "thesis", text(self.thesis, "story thesis"))
        chapters = tuple(_chapter_row(value) for value in self.chapters)
        evidence = tuple(_beat_evidence_row(value) for value in self.beat_evidence)
        if not chapters or not evidence:
            raise ValueError("global story plan requires chapters and beat evidence")
        _unique_rows(chapters, "chapter_id", "global story chapters")
        _unique_rows(evidence, "beat_id", "global story beat evidence")
        object.__setattr__(self, "chapters", chapters)
        object.__setattr__(self, "beat_evidence", evidence)
        if self.schema_version == GLOBAL_STORY_PLAN_VERSION:
            if self.editorial_brief is None:
                raise ValueError("script-first global story plan requires editorial_brief")
            object.__setattr__(
                self, "editorial_brief", _editorial_brief_row(self.editorial_brief)
            )
        elif self.editorial_brief is not None:
            raise ValueError("legacy global story plan must not contain editorial_brief")

    @classmethod
    def from_dict(cls, data: Any) -> "GlobalStoryPlan":
        row = strict_mapping(data, "global story plan")
        version = row.get("schema_version")
        required = {
            "schema_version", "project_id", "request_fingerprint", "corpus_fingerprint",
            "provider_fingerprint", "attempt", "title", "thesis", "chapters",
            "beat_evidence", "fingerprint",
        }
        if version == GLOBAL_STORY_PLAN_VERSION:
            required.add("editorial_brief")
        require_fields(
            row,
            required=required,
            label="global story plan",
        )
        result = cls(**{key: value for key, value in row.items() if key != "fingerprint"})
        if sha256(row["fingerprint"], "story plan fingerprint") != result.fingerprint:
            raise ValueError("global story plan fingerprint mismatch")
        return result

    @property
    def fingerprint(self) -> str:
        return fingerprint(self._payload())

    def to_dict(self) -> dict[str, Any]:
        payload = self._payload()
        payload["fingerprint"] = self.fingerprint
        return payload

    def _payload(self) -> dict[str, Any]:
        payload = {
            "schema_version": self.schema_version,
            "project_id": self.project_id,
            "request_fingerprint": self.request_fingerprint,
            "corpus_fingerprint": self.corpus_fingerprint,
            "provider_fingerprint": self.provider_fingerprint,
            "attempt": self.attempt,
            "title": self.title,
            "thesis": self.thesis,
            "chapters": [dict(value) for value in self.chapters],
            "beat_evidence": [dict(value) for value in self.beat_evidence],
        }
        if self.editorial_brief is not None:
            payload["editorial_brief"] = dict(self.editorial_brief)
        return payload


@dataclass(frozen=True)
class UnifiedScript:
    project_id: str
    story_plan_fingerprint: str
    language: str
    target_duration: float
    full_text: str
    beats: tuple[Mapping[str, Any], ...]
    override_used: bool
    schema_version: str = UNIFIED_SCRIPT_VERSION

    def __post_init__(self) -> None:
        if self.schema_version != UNIFIED_SCRIPT_VERSION:
            raise ValueError("unsupported unified script schema_version")
        object.__setattr__(self, "project_id", validate_source_id(self.project_id, label="project_id"))
        object.__setattr__(self, "story_plan_fingerprint", sha256(self.story_plan_fingerprint, "story plan fingerprint"))
        object.__setattr__(self, "language", text(self.language, "language"))
        object.__setattr__(self, "target_duration", number(self.target_duration, "target_duration", minimum=2.0))
        object.__setattr__(self, "full_text", text(self.full_text, "unified script"))
        beats = tuple(_script_beat_row(value) for value in self.beats)
        _unique_rows(beats, "beat_id", "unified script beats")
        if not narration_beat_text_matches(
            self.full_text,
            tuple(str(value["text"]) for value in beats),
        ):
            raise ValueError("unified script text must equal ordered beat text")
        if not isinstance(self.override_used, bool):
            raise ValueError("unified script override_used must be boolean")
        object.__setattr__(self, "beats", beats)

    @property
    def fingerprint(self) -> str:
        return fingerprint(self._payload())

    def to_dict(self) -> dict[str, Any]:
        payload = self._payload()
        payload["fingerprint"] = self.fingerprint
        return payload

    def _payload(self) -> dict[str, Any]:
        return {
            "schema_version": self.schema_version,
            "project_id": self.project_id,
            "story_plan_fingerprint": self.story_plan_fingerprint,
            "language": self.language,
            "target_duration": self.target_duration,
            "full_text": self.full_text,
            "beats": [dict(value) for value in self.beats],
            "override_used": self.override_used,
        }

    @classmethod
    def from_dict(cls, data: Any) -> "UnifiedScript":
        row = strict_mapping(data, "unified script")
        require_fields(
            row,
            required={
                "schema_version", "project_id", "story_plan_fingerprint", "language",
                "target_duration", "full_text", "beats", "override_used", "fingerprint",
            },
            label="unified script",
        )
        result = cls(**{key: value for key, value in row.items() if key != "fingerprint"})
        if sha256(row["fingerprint"], "unified script fingerprint") != result.fingerprint:
            raise ValueError("unified script fingerprint mismatch")
        return result


@dataclass(frozen=True)
class PlanningCriticReport:
    project_id: str
    request_fingerprint: str
    corpus_fingerprint: str
    story_plan_fingerprint: str
    beats_fingerprint: str
    routing_fingerprint: str
    attempt: int
    gate_passed: bool
    issues: tuple[str, ...]
    metrics: Mapping[str, Any]
    provider_mode: str
    schema_version: str = PLANNING_CRITIC_VERSION

    def __post_init__(self) -> None:
        if self.schema_version != PLANNING_CRITIC_VERSION:
            raise ValueError("unsupported planning critic schema_version")
        object.__setattr__(self, "project_id", validate_source_id(self.project_id, label="project_id"))
        for name in (
            "request_fingerprint", "corpus_fingerprint", "story_plan_fingerprint",
            "beats_fingerprint", "routing_fingerprint",
        ):
            object.__setattr__(self, name, sha256(getattr(self, name), name))
        object.__setattr__(self, "attempt", integer(self.attempt, "attempt", minimum=1))
        if not isinstance(self.gate_passed, bool):
            raise ValueError("planning critic gate_passed must be boolean")
        issues = _strings(self.issues, "planning critic issues")
        if self.gate_passed == bool(issues):
            raise ValueError("planning critic gate and issues are inconsistent")
        object.__setattr__(self, "issues", issues)
        object.__setattr__(self, "metrics", MappingProxyType(dict(strict_mapping(self.metrics, "critic metrics"))))
        if self.provider_mode not in AGENT_MODES:
            raise ValueError("planning critic provider_mode is invalid")

    @property
    def fingerprint(self) -> str:
        return fingerprint(self._payload())

    def to_dict(self) -> dict[str, Any]:
        payload = self._payload()
        payload["fingerprint"] = self.fingerprint
        return payload

    def _payload(self) -> dict[str, Any]:
        return {
            "schema_version": self.schema_version,
            "project_id": self.project_id,
            "request_fingerprint": self.request_fingerprint,
            "corpus_fingerprint": self.corpus_fingerprint,
            "story_plan_fingerprint": self.story_plan_fingerprint,
            "beats_fingerprint": self.beats_fingerprint,
            "routing_fingerprint": self.routing_fingerprint,
            "attempt": self.attempt,
            "gate_passed": self.gate_passed,
            "issues": list(self.issues),
            "metrics": dict(self.metrics),
            "provider_mode": self.provider_mode,
        }

    @classmethod
    def from_dict(cls, data: Any) -> "PlanningCriticReport":
        row = strict_mapping(data, "planning critic")
        require_fields(
            row,
            required={
                "schema_version", "project_id", "request_fingerprint", "corpus_fingerprint",
                "story_plan_fingerprint", "beats_fingerprint", "routing_fingerprint",
                "attempt", "gate_passed", "issues", "metrics", "provider_mode", "fingerprint",
            },
            label="planning critic",
        )
        result = cls(**{key: value for key, value in row.items() if key != "fingerprint"})
        if sha256(row["fingerprint"], "planning critic fingerprint") != result.fingerprint:
            raise ValueError("planning critic fingerprint mismatch")
        return result


@dataclass(frozen=True)
class EvidenceCapacityRepairHistory:
    project_id: str
    request_fingerprint: str
    maximum_attempts: int
    revisions: tuple[Mapping[str, Any], ...]
    schema_version: str = EVIDENCE_CAPACITY_REPAIR_VERSION

    def __post_init__(self) -> None:
        if self.schema_version != EVIDENCE_CAPACITY_REPAIR_VERSION:
            raise ValueError("unsupported evidence capacity repair schema_version")
        object.__setattr__(
            self, "project_id", validate_source_id(self.project_id, label="project_id")
        )
        object.__setattr__(
            self,
            "request_fingerprint",
            sha256(self.request_fingerprint, "request fingerprint"),
        )
        limit = integer(self.maximum_attempts, "maximum_attempts", minimum=1)
        if limit not in {2, 3, 4, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17}:
            raise ValueError(
                "evidence capacity repair maximum_attempts must be 2 (legacy), 3, 4, 8, 9, 10, 11, 12, 13, 14, 15, 16, or 17"
            )
        revisions = tuple(
            _capacity_revision(value, expected_revision=index)
            for index, value in enumerate(self.revisions, start=1)
        )
        if len(revisions) > limit:
            raise ValueError("evidence capacity repair history exceeds its independent budget")
        object.__setattr__(self, "maximum_attempts", limit)
        object.__setattr__(self, "revisions", revisions)

    @property
    def fingerprint(self) -> str:
        return fingerprint(self._payload())

    def to_dict(self) -> dict[str, Any]:
        payload = self._payload()
        payload["fingerprint"] = self.fingerprint
        return payload

    def _payload(self) -> dict[str, Any]:
        return {
            "schema_version": self.schema_version,
            "project_id": self.project_id,
            "request_fingerprint": self.request_fingerprint,
            "maximum_attempts": self.maximum_attempts,
            "revisions": [dict(value) for value in self.revisions],
        }

    @classmethod
    def from_dict(cls, data: Any) -> "EvidenceCapacityRepairHistory":
        row = strict_mapping(data, "evidence capacity repair history")
        require_fields(
            row,
            required={
                "schema_version", "project_id", "request_fingerprint",
                "maximum_attempts", "revisions", "fingerprint",
            },
            label="evidence capacity repair history",
        )
        if not isinstance(row["revisions"], list):
            raise ValueError("evidence capacity repair revisions must be an array")
        result = cls(
            schema_version=row["schema_version"],
            project_id=row["project_id"],
            request_fingerprint=row["request_fingerprint"],
            maximum_attempts=row["maximum_attempts"],
            revisions=tuple(row["revisions"]),
        )
        if sha256(row["fingerprint"], "capacity repair fingerprint") != result.fingerprint:
            raise ValueError("evidence capacity repair history fingerprint mismatch")
        return result


@dataclass(frozen=True)
class AgentRunManifest:
    project_id: str
    request_fingerprint: str
    mode: str
    status: str
    current_stage: str
    provider_identity: Mapping[str, Any]
    stages: Mapping[str, Any]
    artifacts: Mapping[str, str]
    repair_history_fingerprint: str | None = None
    gate_summary: Mapping[str, Any] | None = None
    error: str | None = None
    schema_version: str = AGENT_MANIFEST_VERSION

    def __post_init__(self) -> None:
        if self.schema_version != AGENT_MANIFEST_VERSION:
            raise ValueError("unsupported agent manifest schema_version")
        object.__setattr__(self, "project_id", validate_source_id(self.project_id, label="project_id"))
        object.__setattr__(self, "request_fingerprint", sha256(self.request_fingerprint, "request fingerprint"))
        if self.mode not in AGENT_MODES:
            raise ValueError("agent manifest mode is invalid")
        if self.status not in {"running", "completed", "failed", "blocked"}:
            raise ValueError("agent manifest status is invalid")
        object.__setattr__(self, "current_stage", text(self.current_stage, "current_stage"))
        object.__setattr__(self, "provider_identity", MappingProxyType(dict(strict_mapping(self.provider_identity, "provider identity"))))
        object.__setattr__(self, "stages", MappingProxyType(dict(strict_mapping(self.stages, "manifest stages"))))
        artifacts = dict(strict_mapping(self.artifacts, "manifest artifacts"))
        for path, digest in artifacts.items():
            text(path, "artifact path")
            sha256(digest, f"artifact {path} sha256")
        object.__setattr__(self, "artifacts", MappingProxyType(dict(sorted(artifacts.items()))))
        if self.repair_history_fingerprint is not None:
            object.__setattr__(self, "repair_history_fingerprint", sha256(self.repair_history_fingerprint, "repair history fingerprint"))
        if self.gate_summary is not None:
            object.__setattr__(self, "gate_summary", MappingProxyType(dict(strict_mapping(self.gate_summary, "gate summary"))))
        if self.error is not None and not isinstance(self.error, str):
            raise ValueError("manifest error must be a string or null")

    @property
    def fingerprint(self) -> str:
        return fingerprint(self._payload())

    def to_dict(self) -> dict[str, Any]:
        payload = self._payload()
        payload["fingerprint"] = self.fingerprint
        return payload

    def _payload(self) -> dict[str, Any]:
        return {
            "schema_version": self.schema_version,
            "project_id": self.project_id,
            "request_fingerprint": self.request_fingerprint,
            "mode": self.mode,
            "status": self.status,
            "current_stage": self.current_stage,
            "provider_identity": dict(self.provider_identity),
            "stages": dict(self.stages),
            "artifacts": dict(self.artifacts),
            "repair_history_fingerprint": self.repair_history_fingerprint,
            "gate_summary": dict(self.gate_summary) if self.gate_summary is not None else None,
            "error": self.error,
        }

    @classmethod
    def from_dict(cls, data: Any) -> "AgentRunManifest":
        row = strict_mapping(data, "agent run manifest")
        require_fields(
            row,
            required={
                "schema_version", "project_id", "request_fingerprint", "mode", "status",
                "current_stage", "provider_identity", "stages", "artifacts",
                "repair_history_fingerprint", "gate_summary", "error", "fingerprint",
            },
            label="agent run manifest",
        )
        result = cls(**{key: value for key, value in row.items() if key != "fingerprint"})
        if sha256(row["fingerprint"], "agent manifest fingerprint") != result.fingerprint:
            raise ValueError("agent run manifest fingerprint mismatch")
        return result


def _overrides(value: Any) -> dict[str, str | None]:
    row = strict_mapping(value, "request overrides")
    expected = {"script", "beats", "routing_plan", "narration_audio"}
    if set(row) != expected:
        raise ValueError("request overrides must contain script, beats, routing_plan, narration_audio")
    result: dict[str, str | None] = {}
    for name in sorted(expected):
        raw = row[name]
        if raw is None:
            result[name] = None
            continue
        path = Path(text(raw, f"override {name}"))
        if not path.is_absolute():
            raise ValueError(f"override {name} must be an explicit absolute path")
        result[name] = str(path.resolve())
    return result


def _override_hashes(value: Any) -> dict[str, str | None]:
    row = strict_mapping(value, "request override hashes")
    expected = {"script", "beats", "routing_plan", "narration_audio"}
    if set(row) != expected:
        raise ValueError("request override hashes contain unexpected fields")
    return {
        name: sha256(row[name], f"override {name} sha256") if row[name] is not None else None
        for name in sorted(expected)
    }


def _evidence_row(value: Any, kind: str, source_id: str) -> Mapping[str, Any]:
    row = dict(strict_mapping(value, f"{kind} evidence"))
    required = (
        {"qualified_id", "local_id", "source_id", "start", "end", "text"}
        if kind == "segment"
        else {
            "qualified_id", "local_id", "source_id", "start", "end", "description",
            "scene_type", "entities", "actions", "ocr_text", "quality",
        }
    )
    if set(row) != required:
        raise ValueError(f"{kind} evidence fields mismatch")
    if row["source_id"] != source_id:
        raise ValueError(f"{kind} evidence source_id mismatch")
    validate_source_id(row["source_id"])
    row["qualified_id"] = text(row["qualified_id"], f"{kind} qualified_id")
    row["local_id"] = text(row["local_id"], f"{kind} local_id")
    qualified_source, qualified_local = parse_namespaced_id(row["qualified_id"])
    if qualified_source != source_id or qualified_local != row["local_id"]:
        raise ValueError(f"{kind} qualified identity mismatch")
    row["start"] = number(row["start"], f"{kind} start", minimum=0.0)
    row["end"] = number(row["end"], f"{kind} end", minimum=0.0)
    if row["end"] <= row["start"]:
        raise ValueError(f"{kind} evidence interval is invalid")
    if kind == "segment":
        row["text"] = text(row["text"], "segment evidence text")
    else:
        for name in ("description", "scene_type", "ocr_text"):
            if not isinstance(row[name], str):
                raise ValueError(f"shot evidence {name} must be a string")
            row[name] = row[name].strip()
        if not isinstance(row["actions"], list) or not all(
            isinstance(item, str) for item in row["actions"]
        ):
            raise ValueError("shot evidence actions must be an array of strings")
        row["entities"] = dict(strict_mapping(row["entities"], "shot evidence entities"))
        row["quality"] = dict(strict_mapping(row["quality"], "shot evidence quality"))
    return MappingProxyType(row)


def _editorial_brief_row(value: Any) -> Mapping[str, Any]:
    row = dict(strict_mapping(value, "editorial brief"))
    expected = {
        "schema_version",
        "user_instruction",
        "target_audience",
        "central_question",
        "angle",
        "desired_takeaway",
        "narrative_strategy",
        "must_cover",
        "avoid",
    }
    if set(row) != expected or row["schema_version"] != "1.0.0":
        raise ValueError("editorial brief fields or schema_version mismatch")
    if not isinstance(row["user_instruction"], str):
        raise ValueError("editorial brief user_instruction must be a string")
    row["user_instruction"] = row["user_instruction"].strip()
    for name in (
        "target_audience",
        "central_question",
        "angle",
        "desired_takeaway",
        "narrative_strategy",
    ):
        row[name] = text(row[name], f"editorial brief {name}")
    row["must_cover"] = list(_strings(row["must_cover"], "editorial brief must_cover"))
    if not row["must_cover"]:
        raise ValueError("editorial brief must_cover must not be empty")
    row["avoid"] = list(_strings(row["avoid"], "editorial brief avoid"))
    return MappingProxyType(row)


def _chapter_row(value: Any) -> Mapping[str, Any]:
    row = dict(strict_mapping(value, "story chapter"))
    if set(row) != {"chapter_id", "title", "objective", "source_ids", "evidence_refs"}:
        raise ValueError("story chapter fields mismatch")
    for name in ("chapter_id", "title", "objective"):
        row[name] = text(row[name], f"story chapter {name}")
    row["source_ids"] = list(_strings(row["source_ids"], "story chapter source_ids"))
    for source_id in row["source_ids"]:
        validate_source_id(source_id)
    row["evidence_refs"] = list(_strings(row["evidence_refs"], "story chapter evidence_refs"))
    return MappingProxyType(row)


def _beat_evidence_row(value: Any) -> Mapping[str, Any]:
    row = dict(strict_mapping(value, "story beat evidence"))
    if set(row) != {"beat_id", "claim_text", "evidence_refs", "allowed_source_ids"}:
        raise ValueError("story beat evidence fields mismatch")
    row["beat_id"] = text(row["beat_id"], "story beat_id")
    row["claim_text"] = text(row["claim_text"], "story claim_text")
    # Transcript citations and visual routing are independent authorities.  A
    # citation's source is recoverable from its qualified ID and need not be in
    # allowed_source_ids.  Empty citations are retained for visual-only routes;
    # the planning critic verifies the pending shot/VLM obligation in context.
    row["evidence_refs"] = list(_strings(row["evidence_refs"], "story evidence_refs"))
    row["allowed_source_ids"] = list(
        _strings(row["allowed_source_ids"], "story visual allowed_source_ids")
    )
    for source_id in row["allowed_source_ids"]:
        validate_source_id(source_id)
    return MappingProxyType(row)


def _script_beat_row(value: Any) -> Mapping[str, Any]:
    row = dict(strict_mapping(value, "script beat"))
    if set(row) != {"beat_id", "text"}:
        raise ValueError("script beat fields mismatch")
    row["beat_id"] = text(row["beat_id"], "script beat_id")
    raw_text = str(row["text"])
    if not raw_text.strip():
        raise ValueError("script beat text must not be empty")
    row["text"] = raw_text
    return MappingProxyType(row)


def _unique_rows(values: Sequence[Mapping[str, Any]], key: str, label: str) -> None:
    identifiers = [text(value.get(key), f"{label} {key}") for value in values]
    if len(identifiers) != len(set(identifiers)):
        raise ValueError(f"{label} contains duplicate {key} values")


def _strings(value: Any, label: str) -> tuple[str, ...]:
    if not isinstance(value, (tuple, list)):
        raise ValueError(f"{label} must be an array")
    output = tuple(text(item, label) for item in value)
    if len(output) != len(set(output)):
        raise ValueError(f"{label} contains duplicates")
    return output


def _capacity_revision(value: Any, *, expected_revision: int) -> Mapping[str, Any]:
    row = dict(strict_mapping(value, "evidence capacity revision"))
    expected = {
        "revision", "status", "trigger", "capacity_report", "planner_feedback",
        "revision_path", "prior_artifacts", "new_artifacts", "error", "fingerprint",
    }
    if set(row) != expected:
        raise ValueError("evidence capacity revision fields mismatch")
    revision = integer(row["revision"], "capacity revision", minimum=1)
    if revision != expected_revision:
        raise ValueError("evidence capacity revisions must be contiguous and ordered")
    if row["status"] not in {"pending", "completed", "failed"}:
        raise ValueError("evidence capacity revision status is invalid")
    row["trigger"] = text(row["trigger"], "capacity revision trigger")
    row["capacity_report"] = dict(_capacity_report(row["capacity_report"]))
    row["planner_feedback"] = list(
        _strings(row["planner_feedback"], "capacity planner feedback")
    )
    expected_path = f"planning_revisions/evidence_capacity_{revision:03d}"
    if row["revision_path"] != expected_path:
        raise ValueError("evidence capacity revision path is not deterministic")
    row["prior_artifacts"] = dict(_artifact_fingerprint_map(row["prior_artifacts"], "prior"))
    if row["new_artifacts"] is not None:
        row["new_artifacts"] = dict(
            _artifact_fingerprint_map(row["new_artifacts"], "new")
        )
    if row["status"] == "completed" and row["new_artifacts"] is None:
        raise ValueError("completed capacity revision requires new artifact fingerprints")
    if row["error"] is not None and not isinstance(row["error"], str):
        raise ValueError("capacity revision error must be a string or null")
    declared = sha256(row.pop("fingerprint"), "capacity revision fingerprint")
    calculated = fingerprint(row)
    if declared != calculated:
        raise ValueError("evidence capacity revision fingerprint mismatch")
    row["fingerprint"] = declared
    return MappingProxyType(row)


def _artifact_fingerprint_map(value: Any, label: str) -> Mapping[str, str]:
    row = dict(strict_mapping(value, f"{label} planning artifacts"))
    legacy = {
        "story_plan", "unified_script", "narrative_beats", "routing_plan",
        "planning_critic", "narration_artifact",
    }
    visual_projection = {
        *legacy,
        "visual_beats",
        "visual_routing_plan",
        "visual_decomposition",
    }
    if set(row) not in {frozenset(legacy), frozenset(visual_projection)}:
        raise ValueError(f"{label} planning artifact fingerprint fields mismatch")
    return MappingProxyType(
        {
            key: sha256(raw, f"{label} {key} fingerprint")
            for key, raw in sorted(row.items())
        }
    )


def _capacity_report(value: Any) -> Mapping[str, Any]:
    row = dict(strict_mapping(value, "evidence capacity report"))
    required = {
        "schema_version", "project_id", "corpus_fingerprint",
        "narrative_beats_fingerprint", "routing_plan_fingerprint",
        "production_candidate_pool_fingerprint", "narration_fingerprint",
        "narration_duration", "assignment_policy", "available_source_ids",
        "beat_capacities", "infeasible_beat_ids", "complexity", "fingerprint",
    }
    optional = {
        "beat_duration_strategy",
        "global_assignment_residual",
        "global_assignment_conflict",
    }
    if (
        not required.issubset(row)
        or set(row).difference(required, optional)
        or row["schema_version"] != "1.0.0"
    ):
        raise ValueError("evidence capacity report fields/version mismatch")
    if row.get("beat_duration_strategy") not in {
        None,
        "text-weighted-external-narration-v1",
        "known-text-audio-aligned-narration-v1",
    }:
        raise ValueError("evidence capacity report beat duration strategy is invalid")
    validate_source_id(row["project_id"], label="project_id")
    for name in (
        "corpus_fingerprint", "narrative_beats_fingerprint", "routing_plan_fingerprint",
        "production_candidate_pool_fingerprint", "narration_fingerprint",
    ):
        sha256(row[name], name)
    number(row["narration_duration"], "narration_duration", minimum=0.0)
    strict_mapping(row["assignment_policy"], "assignment policy")
    sources = _strings(row["available_source_ids"], "available source IDs")
    for source_id in sources:
        validate_source_id(source_id)
    if not isinstance(row["beat_capacities"], list):
        raise ValueError("beat capacities must be an array")
    beat_ids: list[str] = []
    empty_text_beat_ids: list[str] = []
    globally_adjusted_beat_ids: list[str] = []
    capacity_relations: dict[str, dict[str, Any]] = {}
    for capacity in row["beat_capacities"]:
        capacity_row = strict_mapping(capacity, "beat capacity")
        required = {
            "beat_id", "text", "routing_mode", "allowed_source_ids", "target_duration",
            "eligible_capacity", "shortfall", "accepted_candidate_count", "accepted_evidence",
        }
        distinct_fields = {
            "required_distinct_source_count", "eligible_distinct_source_count",
            "eligible_distinct_source_ids", "distinct_source_shortfall",
            "minimum_distinct_source_duration", "distinct_source_duration_shortfall",
        }
        global_fields = {
            "optimistic_eligible_capacity",
            "global_assignment_selected_duration",
            "globally_conflicting_qualified_shot_ids",
        }
        present_global_fields = set(capacity_row).intersection(global_fields)
        if (
            not required.issubset(capacity_row)
            or set(capacity_row).difference(required, global_fields, distinct_fields)
            or (present_global_fields and present_global_fields != global_fields)
            or (
                set(capacity_row).intersection(distinct_fields)
                and set(capacity_row).intersection(distinct_fields)
                != distinct_fields
            )
        ):
            raise ValueError("beat capacity fields mismatch")
        capacity_beat_id = text(capacity_row["beat_id"], "capacity beat_id")
        beat_ids.append(capacity_beat_id)
        if not isinstance(capacity_row["text"], str):
            raise ValueError("capacity beat text must be a string")
        if not capacity_row["text"].strip():
            # Atomic visual decomposition may emit a visual-only child which
            # shares its parent's narration and therefore has no independent
            # spoken text.  Such a row is valid while it has enough footage,
            # but an infeasible row must retain text so Writer/Sol receives an
            # actionable narration unit during capacity repair.
            empty_text_beat_ids.append(capacity_beat_id)
        if capacity_row["routing_mode"] not in {"exclusive", "multi_source"}:
            raise ValueError("capacity routing mode is invalid")
        allowed = _strings(capacity_row["allowed_source_ids"], "capacity allowed sources")
        if any(source_id not in sources for source_id in allowed):
            raise ValueError("capacity route contains an unavailable source")
        if distinct_fields.issubset(capacity_row):
            required_distinct = integer(
                capacity_row["required_distinct_source_count"],
                "required distinct source count",
                minimum=1,
            )
            eligible_distinct = integer(
                capacity_row["eligible_distinct_source_count"],
                "eligible distinct source count",
            )
            eligible_distinct_ids = _strings(
                capacity_row["eligible_distinct_source_ids"],
                "eligible distinct source IDs",
            )
            if (
                len(eligible_distinct_ids) != eligible_distinct
                or len(set(eligible_distinct_ids)) != eligible_distinct
                or any(source_id not in allowed for source_id in eligible_distinct_ids)
            ):
                raise ValueError("capacity eligible distinct-source fields mismatch")
            distinct_shortfall = integer(
                capacity_row["distinct_source_shortfall"],
                "distinct source shortfall",
            )
            if distinct_shortfall != max(
                0, required_distinct - eligible_distinct
            ):
                raise ValueError("capacity distinct source shortfall is inconsistent")
        capacity_numbers = {
            name: number(capacity_row[name], f"capacity {name}", minimum=0.0)
            for name in ("target_duration", "eligible_capacity", "shortfall")
        }
        if distinct_fields.issubset(capacity_row):
            number(
                capacity_row["minimum_distinct_source_duration"],
                "minimum distinct source duration",
                minimum=0.0,
            )
            number(
                capacity_row["distinct_source_duration_shortfall"],
                "distinct source duration shortfall",
                minimum=0.0,
            )
        integer(capacity_row["accepted_candidate_count"], "accepted candidate count")
        if not isinstance(capacity_row["accepted_evidence"], list):
            raise ValueError("accepted capacity evidence must be an array")
        accepted_evidence_ids: set[str] = set()
        for evidence in capacity_row["accepted_evidence"]:
            evidence_row = strict_mapping(evidence, "accepted capacity evidence")
            if set(evidence_row) != {
                "qualified_shot_id", "source_id", "source_start", "source_end",
                "safe_duration", "score", "shot_description",
            }:
                raise ValueError("accepted capacity evidence fields mismatch")
            qualified_shot_id = text(
                evidence_row["qualified_shot_id"], "qualified shot ID"
            )
            parse_namespaced_id(qualified_shot_id)
            accepted_evidence_ids.add(qualified_shot_id)
            validate_source_id(evidence_row["source_id"])
            for name in ("source_start", "source_end", "safe_duration", "score"):
                number(evidence_row[name], f"capacity evidence {name}", minimum=0.0)
            if not isinstance(evidence_row["shot_description"], str):
                raise ValueError("capacity shot description must be a string")
        capacity_relations[capacity_beat_id] = {
            **capacity_numbers,
            "accepted_evidence_ids": accepted_evidence_ids,
        }
        if present_global_fields:
            globally_adjusted_beat_ids.append(capacity_beat_id)
            optimistic_capacity = number(
                capacity_row["optimistic_eligible_capacity"],
                "capacity optimistic eligible capacity",
                minimum=0.0,
            )
            global_selected_duration = number(
                capacity_row["global_assignment_selected_duration"],
                "capacity global assignment selected duration",
                minimum=0.0,
            )
            conflicts = _strings(
                capacity_row["globally_conflicting_qualified_shot_ids"],
                "globally conflicting qualified shot IDs",
            )
            for qualified_shot_id in conflicts:
                parse_namespaced_id(qualified_shot_id)
            capacity_relations[capacity_beat_id].update(
                {
                    "optimistic_eligible_capacity": optimistic_capacity,
                    "global_assignment_selected_duration": (
                        global_selected_duration
                    ),
                    "globally_conflicting_qualified_shot_ids": conflicts,
                }
            )
    if len(beat_ids) != len(set(beat_ids)):
        raise ValueError("capacity report contains duplicate beats")
    infeasible = _strings(row["infeasible_beat_ids"], "infeasible beat IDs")
    if any(beat_id not in beat_ids for beat_id in infeasible):
        raise ValueError("capacity report references an unknown infeasible beat")
    if any(beat_id in infeasible for beat_id in empty_text_beat_ids):
        raise ValueError("infeasible capacity beat text must not be empty")
    complexity = text(row["complexity"], "capacity complexity")
    residual_complexity = complexity.startswith(
        GLOBAL_ASSIGNMENT_RESIDUAL_COMPLEXITY_PREFIX
    )
    conflict_complexity = complexity.startswith(
        GLOBAL_ASSIGNMENT_CONFLICT_COMPLEXITY_PREFIX
    )
    residual_value = row.get("global_assignment_residual")
    conflict_value = row.get("global_assignment_conflict")
    if residual_value is not None and conflict_value is not None:
        raise ValueError(
            "capacity report cannot declare both global residual and proven conflict"
        )
    if residual_value is not None:
        residual = strict_mapping(
            residual_value, "global assignment residual"
        )
        residual_fields = {
            "beat_id", "selected_duration", "uncovered_duration",
            "globally_conflicting_qualified_shot_ids",
            "acceptance_gates_changed", "duplicate_policy_changed",
        }
        if set(residual) != residual_fields:
            raise ValueError("global assignment residual fields mismatch")
        residual_beat_id = text(
            residual["beat_id"], "global assignment residual beat_id"
        )
        if tuple(infeasible) != (residual_beat_id,):
            raise ValueError(
                "global assignment residual requires exactly one matching "
                "infeasible beat"
            )
        if globally_adjusted_beat_ids != [residual_beat_id]:
            raise ValueError(
                "global assignment residual requires one matching adjusted beat"
            )
        selected_duration = number(
            residual["selected_duration"],
            "global assignment selected duration",
            minimum=0.0,
        )
        uncovered_duration = number(
            residual["uncovered_duration"],
            "global assignment uncovered duration",
            minimum=0.0,
        )
        if uncovered_duration <= CAPACITY_RELATION_POSITIVE_TOLERANCE:
            raise ValueError(
                "global assignment uncovered duration must exceed 1e-6"
            )
        residual_conflicts = _strings(
            residual["globally_conflicting_qualified_shot_ids"],
            "global assignment residual conflicting shot IDs",
        )
        for qualified_shot_id in residual_conflicts:
            parse_namespaced_id(qualified_shot_id)
        if any(
            residual[name] is not False
            for name in ("acceptance_gates_changed", "duplicate_policy_changed")
        ):
            raise ValueError(
                "global assignment residual policy flags must be strictly false"
            )
        if not residual_complexity:
            raise ValueError(
                "global assignment residual requires assignment-residual complexity"
            )
        failed = capacity_relations[residual_beat_id]

        def require_equal(left: float, right: float, label: str) -> None:
            if abs(left - right) > CAPACITY_RELATION_EQUALITY_TOLERANCE:
                raise ValueError(
                    f"{label} differs by more than "
                    f"{CAPACITY_RELATION_EQUALITY_TOLERANCE:g}"
                )

        require_equal(
            failed["target_duration"],
            selected_duration + uncovered_duration,
            "global assignment target versus selected plus uncovered duration",
        )
        require_equal(
            failed["eligible_capacity"],
            selected_duration,
            "residual beat eligible capacity versus selected duration",
        )
        require_equal(
            failed["global_assignment_selected_duration"],
            selected_duration,
            "residual beat global selected duration versus residual selected duration",
        )
        require_equal(
            failed["shortfall"],
            uncovered_duration,
            "residual beat shortfall versus uncovered duration",
        )
        optimistic = failed["optimistic_eligible_capacity"]
        if (
            optimistic + CAPACITY_RELATION_EQUALITY_TOLERANCE
            < failed["target_duration"]
            or optimistic + CAPACITY_RELATION_EQUALITY_TOLERANCE
            < failed["eligible_capacity"]
        ):
            raise ValueError(
                "residual beat optimistic capacity must cover both target and "
                "effective eligible capacity"
            )
        if tuple(failed["globally_conflicting_qualified_shot_ids"]) != tuple(
            residual_conflicts
        ):
            raise ValueError(
                "global assignment conflicting shot IDs differ between row and residual"
            )
        if not set(residual_conflicts).issubset(failed["accepted_evidence_ids"]):
            raise ValueError(
                "global assignment conflicting shot IDs must be accepted evidence "
                "for the residual beat"
            )
    elif globally_adjusted_beat_ids:
        raise ValueError("adjusted beat capacity requires global assignment residual")
    elif residual_complexity:
        raise ValueError(
            "assignment-residual complexity requires global assignment residual"
        )
    if conflict_value is not None:
        conflict = strict_mapping(
            conflict_value, "global assignment conflict"
        )
        conflict_fields = {
            "diagnosis_kind",
            "original_solver_status",
            "original_solver_message",
            "confirmation_solver_status",
            "confirmation_solver_message",
            "same_exact_model_confirmed_infeasible",
            "correction_solver_status",
            "correction_optimal",
            "minimum_relaxed_beat_count",
            "relief_target_beat_ids",
            "conflict_groups",
            "acceptance_gates_changed",
            "duplicate_policy_changed",
            "script_changed",
            "synthetic_material_witness_status",
            "synthetic_material_witness_validated",
            "existing_coefficients_rhs_bounds_unchanged",
            "synthetic_route_extension_applied",
            "material_repair_authorized",
        }
        if set(conflict) != conflict_fields:
            raise ValueError("global assignment conflict fields mismatch")
        if conflict["diagnosis_kind"] != "minimum_beat_relaxation_feasibility":
            raise ValueError("global assignment conflict diagnosis kind is invalid")
        if not conflict_complexity:
            raise ValueError(
                "global assignment conflict requires contention complexity"
            )
        if (
            integer(
                conflict["original_solver_status"],
                "original global assignment solver status",
            )
            != 2
            or integer(
                conflict["confirmation_solver_status"],
                "confirmation global assignment solver status",
            )
            != 2
            or integer(
                conflict["correction_solver_status"],
                "global assignment correction solver status",
            )
            != 0
        ):
            raise ValueError(
                "global assignment conflict requires two infeasibility proofs "
                "and an optimal correction solve"
            )
        text(conflict["original_solver_message"], "original solver message")
        text(
            conflict["confirmation_solver_message"],
            "confirmation solver message",
        )
        integer(
            conflict["synthetic_material_witness_status"],
            "synthetic material witness status",
            minimum=0,
        )
        strict_true_flags = (
            "same_exact_model_confirmed_infeasible",
            "correction_optimal",
            "synthetic_material_witness_validated",
            "material_repair_authorized",
        )
        strict_false_flags = (
            "acceptance_gates_changed",
            "duplicate_policy_changed",
            "script_changed",
        )
        strict_true_flags = (
            *strict_true_flags,
            "existing_coefficients_rhs_bounds_unchanged",
            "synthetic_route_extension_applied",
        )
        if any(conflict[name] is not True for name in strict_true_flags) or any(
            conflict[name] is not False for name in strict_false_flags
        ):
            raise ValueError("global assignment conflict proof flags are invalid")
        relief_targets = list(
            _strings(
                conflict["relief_target_beat_ids"],
                "global assignment relief target IDs",
            )
        )
        if (
            not relief_targets
            or len(relief_targets) != len(set(relief_targets))
            or set(relief_targets) != set(infeasible)
        ):
            raise ValueError(
                "global assignment relief targets must exactly match infeasible beats"
            )
        minimum_relaxed = integer(
            conflict["minimum_relaxed_beat_count"],
            "minimum relaxed beat count",
            minimum=1,
        )
        if minimum_relaxed != len(relief_targets):
            raise ValueError(
                "minimum relaxed beat count must match relief target count"
            )
        groups_value = conflict["conflict_groups"]
        if not isinstance(groups_value, list):
            raise ValueError("global assignment conflict groups must be an array")
        group_targets: list[str] = []
        for group_value in groups_value:
            group = strict_mapping(group_value, "global assignment conflict group")
            group_fields = {
                "relief_target_beat_id",
                "beat_ids",
                "qualified_shot_ids",
                "source_ids",
                "required_new_unique_shot_count",
                "witness_new_accepted_duration_seconds",
                "synthetic_source_count",
                "reason",
            }
            if set(group) != group_fields:
                raise ValueError("global assignment conflict group fields mismatch")
            target = text(
                group["relief_target_beat_id"],
                "global assignment conflict relief target",
            )
            beat_members = list(
                _strings(group["beat_ids"], "global assignment conflict beat IDs")
            )
            if (
                target not in relief_targets
                or target not in beat_members
                or len(beat_members) != len(set(beat_members))
                or any(beat_id not in beat_ids for beat_id in beat_members)
            ):
                raise ValueError("global assignment conflict beat membership is invalid")
            shot_ids = _strings(
                group["qualified_shot_ids"],
                "global assignment conflict qualified shot IDs",
            )
            for qualified_shot_id in shot_ids:
                parse_namespaced_id(qualified_shot_id)
            source_ids = _strings(
                group["source_ids"], "global assignment conflict source IDs"
            )
            if any(source_id not in sources for source_id in source_ids):
                raise ValueError(
                    "global assignment conflict references an unavailable source"
                )
            integer(
                group["required_new_unique_shot_count"],
                "required new unique shot count",
                minimum=1,
            )
            number(
                group["witness_new_accepted_duration_seconds"],
                "witness new accepted duration",
                minimum=CAPACITY_RELATION_POSITIVE_TOLERANCE,
            )
            integer(
                group["synthetic_source_count"],
                "synthetic source count",
                minimum=1,
            )
            text(group["reason"], "global assignment conflict reason")
            group_targets.append(target)
        if len(group_targets) != len(set(group_targets)) or set(
            group_targets
        ) != set(relief_targets):
            raise ValueError(
                "global assignment conflict groups must cover each relief target once"
            )
    elif conflict_complexity:
        raise ValueError(
            "global assignment contention complexity requires proven conflict"
        )
    declared = sha256(row.pop("fingerprint"), "capacity report fingerprint")
    if declared != fingerprint(row):
        raise ValueError("evidence capacity report fingerprint mismatch")
    row["fingerprint"] = declared
    return MappingProxyType(row)
