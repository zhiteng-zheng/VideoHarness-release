from __future__ import annotations

from dataclasses import dataclass
from types import MappingProxyType
from typing import Any, Mapping

from auto_video.multi_source import MultiSourceCorpus
from auto_video.multi_source.editing.assignment_schema import MultiSourceAssignmentPlan, MultiSourceTimeline
from auto_video.multi_source.editing.common import fingerprint, require_fields, sha256, strict_mapping
from auto_video.multi_source.editing.media_schema import MultiSourceFinalMediaArtifact, MultiSourceQCReport
from auto_video.multi_source.editing.routing_schema import BeatSourceRoutingPlan
from auto_video.shot_intelligence.narrative_schema import NarrativeBeatDocument
from auto_video.source_identity import validate_source_id

from .assignment import ProductionAssignmentPolicy
from .production_schema import ProductionBeatCandidatePoolSet


SEMANTIC_QC_VERSION = "1.0.0"
SECTION_FIELDS = {
    "beat_coverage": {"beat_count", "assigned_beat_count", "empty_candidate_beat_count", "insufficient_candidate_beat_count", "duration_coverage_ratio"},
    "semantic_quality": {"average_selected_semantic_score", "minimum_selected_semantic_score", "average_selected_vlm_evidence", "low_confidence_selected_count", "selected_rank_distribution", "policy_thresholds"},
    "entity_consistency": {"mismatch_count", "unknown_count", "identity_evidence_coverage"},
    "visual_quality": {"low_quality_selected_count", "transition_frame_selected_count", "black_selected_count", "frozen_selected_count", "frozen_signal_available", "very_short_clip_count"},
    "redundancy": {"exact_interval_duplicate_count", "overlapping_interval_count", "repeated_qualified_shot_count", "near_duplicate_visual_warning_count", "near_duplicate_signal"},
    "narrative_continuity": {"source_transition_count", "rapid_source_oscillation_warning_count", "repeated_visual_topic_warning_count", "beat_order_valid", "timeline_coverage_ratio"},
}


@dataclass(frozen=True)
class MultiSourceSemanticQCReport:
    project_id: str
    production_candidate_pool_fingerprint: str
    assignment_fingerprint: str
    timeline_fingerprint: str
    final_media_fingerprint: str
    technical_qc_fingerprint: str
    beat_coverage: Mapping[str, Any]
    semantic_quality: Mapping[str, Any]
    entity_consistency: Mapping[str, Any]
    visual_quality: Mapping[str, Any]
    redundancy: Mapping[str, Any]
    narrative_continuity: Mapping[str, Any]
    technical_gate_passed: bool
    gate_passed: bool
    gate_failures: tuple[str, ...]
    warnings: tuple[str, ...]
    schema_version: str = SEMANTIC_QC_VERSION

    def __post_init__(self) -> None:
        if self.schema_version != SEMANTIC_QC_VERSION:
            raise ValueError("unsupported multi-source semantic QC schema_version")
        object.__setattr__(
            self, "project_id", validate_source_id(self.project_id, label="project_id")
        )
        for name in (
            "production_candidate_pool_fingerprint", "assignment_fingerprint",
            "timeline_fingerprint", "final_media_fingerprint", "technical_qc_fingerprint",
        ):
            object.__setattr__(self, name, sha256(getattr(self, name), name))
        for name, fields in SECTION_FIELDS.items():
            value = getattr(self, name)
            if not isinstance(value, Mapping):
                raise ValueError(f"semantic QC {name} must be an object")
            missing = sorted(fields - set(value))
            unknown = sorted(set(value) - fields)
            if missing or unknown:
                raise ValueError(f"semantic QC {name} fields mismatch; missing={missing}, unknown={unknown}")
            object.__setattr__(self, name, MappingProxyType(dict(value)))
        if not all(isinstance(value, bool) for value in (self.technical_gate_passed, self.gate_passed)):
            raise ValueError("semantic QC gate values must be boolean")
        failures = _strings(self.gate_failures, "gate_failures")
        warnings = _strings(self.warnings, "warnings")
        if self.gate_passed == bool(failures):
            raise ValueError("semantic QC gate status and failures are inconsistent")
        object.__setattr__(self, "gate_failures", failures)
        object.__setattr__(self, "warnings", warnings)

    @classmethod
    def from_dict(cls, data: Any) -> "MultiSourceSemanticQCReport":
        row = strict_mapping(data, "multi-source semantic QC")
        require_fields(row, required={
            "schema_version", "project_id", "production_candidate_pool_fingerprint",
            "assignment_fingerprint", "timeline_fingerprint", "final_media_fingerprint",
            "technical_qc_fingerprint", "beat_coverage", "semantic_quality",
            "entity_consistency", "visual_quality", "redundancy", "narrative_continuity",
            "technical_gate_passed", "gate_passed", "gate_failures", "warnings", "fingerprint",
        }, label="multi-source semantic QC")
        if not isinstance(row["gate_failures"], list) or not isinstance(row["warnings"], list):
            raise ValueError("semantic QC failures/warnings must be arrays")
        result = cls(
            **{key: value for key, value in row.items() if key not in {"gate_failures", "warnings", "fingerprint"}},
            gate_failures=tuple(row["gate_failures"]), warnings=tuple(row["warnings"]),
        )
        if sha256(row["fingerprint"], "semantic QC fingerprint") != result.fingerprint:
            raise ValueError("multi-source semantic QC fingerprint mismatch")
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
            "schema_version": self.schema_version, "project_id": self.project_id,
            "production_candidate_pool_fingerprint": self.production_candidate_pool_fingerprint,
            "assignment_fingerprint": self.assignment_fingerprint,
            "timeline_fingerprint": self.timeline_fingerprint,
            "final_media_fingerprint": self.final_media_fingerprint,
            "technical_qc_fingerprint": self.technical_qc_fingerprint,
            "beat_coverage": dict(self.beat_coverage),
            "semantic_quality": dict(self.semantic_quality),
            "entity_consistency": dict(self.entity_consistency),
            "visual_quality": dict(self.visual_quality), "redundancy": dict(self.redundancy),
            "narrative_continuity": dict(self.narrative_continuity),
            "technical_gate_passed": self.technical_gate_passed,
            "gate_passed": self.gate_passed, "gate_failures": list(self.gate_failures),
            "warnings": list(self.warnings),
        }


def build_semantic_qc_report(
    beats: NarrativeBeatDocument,
    routing: BeatSourceRoutingPlan,
    production_pools: ProductionBeatCandidatePoolSet,
    assignment: MultiSourceAssignmentPlan,
    timeline: MultiSourceTimeline,
    corpus: MultiSourceCorpus,
    final_media: MultiSourceFinalMediaArtifact,
    technical_qc: MultiSourceQCReport,
    *,
    policy: ProductionAssignmentPolicy,
    minimum_narrative_fit: float,
    minimum_vlm_evidence: float,
    minimum_quality_score: float,
) -> MultiSourceSemanticQCReport:
    production_pools.validate_context(beats, routing, corpus)
    selected_by_id = {
        (pool.beat_id, candidate.qualified_shot_id): candidate
        for pool in production_pools.pools
        for candidate in pool.accepted_candidates
    }
    flat_items = [item for value in assignment.assignments for item in value.items]
    selected = [
        selected_by_id.get((item.beat_id, item.qualified_shot_id))
        for item in flat_items
    ]
    membership_failure_count = sum(value is None for value in selected)
    valid_selected = [value for value in selected if value is not None]
    semantic_scores = [float(value.semantic_score) for value in valid_selected]
    vlm_scores = [float(value.vlm_evidence) for value in valid_selected]
    narrative_scores = [float(value.narrative_fit) for value in valid_selected]
    quality_scores = [value.quality_score for value in valid_selected]
    entity_mismatch = sum(value.entity_consistency == "mismatch" for value in valid_selected)
    entity_unknown = sum(value.entity_consistency == "unknown" for value in valid_selected)
    low_confidence = sum(
        float(value.narrative_fit) < minimum_narrative_fit + 0.10
        or float(value.vlm_evidence) < minimum_vlm_evidence + 0.10
        for value in valid_selected
    )
    low_quality = sum(value < minimum_quality_score for value in quality_scores)
    transition_selected = 0
    black_selected = 0
    descriptions: list[str] = []
    continuous_groups: list[list[Any]] = []
    for item in flat_items:
        if (
            continuous_groups
            and continuous_groups[-1][-1].beat_id == item.beat_id
            and continuous_groups[-1][-1].source_id == item.source_id
            and abs(continuous_groups[-1][-1].source_end - item.source_start) <= 1e-6
        ):
            continuous_groups[-1].append(item)
        else:
            continuous_groups.append([item])
    for group in continuous_groups:
        first_shot = corpus.require_shot(group[0].qualified_shot_id)
        last_shot = corpus.require_shot(group[-1].qualified_shot_id)
        if (
            group[0].source_start
            < first_shot.start_time + policy.transition_buffer_seconds - 1e-6
            or group[-1].source_end
            > last_shot.end_time - policy.transition_buffer_seconds + 1e-6
        ):
            transition_selected += 1
    for item in flat_items:
        shot = corpus.require_shot(item.qualified_shot_id)
        if shot.quality.brightness < 5.0:
            black_selected += 1
        descriptions.append(" ".join(shot.visual_description.casefold().split()))
    exact_duplicates, overlaps = _interval_duplicates(flat_items)
    repeated_shots = _cross_beat_qualified_shot_reuse_count(flat_items)
    described_topics = [value for value in descriptions if value]
    repeated_topics = len(described_topics) - len(set(described_topics))
    source_sequence = [clip.source_id for clip in timeline.clips]
    transitions = sum(left != right for left, right in zip(source_sequence, source_sequence[1:]))
    oscillations = sum(
        source_sequence[index] == source_sequence[index + 2]
        and source_sequence[index] != source_sequence[index + 1]
        for index in range(max(0, len(source_sequence) - 2))
    )
    assigned_ids = {value.beat_id for value in assignment.assignments if value.items}
    empty_count = sum(not pool.accepted_candidates for pool in production_pools.pools)
    insufficient_count = sum(pool.insufficient_candidates for pool in production_pools.pools)
    total_target = sum(value.target_duration for value in assignment.assignments)
    total_selected = sum(item.assigned_duration for item in flat_items)
    failures: list[str] = []
    if len(assigned_ids) != len(beats.beats):
        failures.append("not_all_beats_assigned")
    if membership_failure_count:
        failures.append("selected_candidate_outside_production_pool")
    route_violations = _route_violations(flat_items, routing)
    if route_violations:
        failures.append("source_route_violation")
    distinct_source_route_violations = _distinct_source_route_violations(
        assignment, routing
    )
    if distinct_source_route_violations:
        failures.append("minimum_distinct_source_count_violation")
    if entity_mismatch:
        failures.append("entity_mismatch")
    if exact_duplicates:
        failures.append("exact_source_interval_duplicate")
    if overlaps:
        failures.append("overlapping_source_interval")
    if policy.unique_qualified_shot_required and repeated_shots:
        failures.append("qualified_shot_reused_across_beats")
    if low_quality:
        failures.append("low_quality_hard_rejection_selected")
    if any(value.production_gate_passed is not True for value in valid_selected):
        failures.append("selected_candidate_failed_production_gate")
    # Technical QC is linked into this report for provenance and for callers
    # that present both gates together, but it is not a semantic hard gate.
    # Keeping the two decisions independent prevents one technical defect from
    # being reported twice (as both technical_qc_failed and semantic_qc_failed)
    # by the final agent critic.
    warnings: list[str] = []
    if entity_unknown:
        warnings.append(f"entity_unknown:{entity_unknown}")
    if insufficient_count:
        warnings.append(f"insufficient_candidate_beats:{insufficient_count}")
    if low_confidence:
        warnings.append(f"low_but_passing_confidence:{low_confidence}")
    if oscillations:
        warnings.append(f"rapid_source_oscillation:{oscillations}")
    if repeated_topics > 0:
        warnings.append(f"repeated_visual_topic:{repeated_topics}")
    if repeated_shots > 0 and not policy.unique_qualified_shot_required:
        warnings.append(f"qualified_shot_reused_across_beats:{repeated_shots}")
    report = MultiSourceSemanticQCReport(
        project_id=corpus.project_id,
        production_candidate_pool_fingerprint=production_pools.fingerprint,
        assignment_fingerprint=assignment.fingerprint,
        timeline_fingerprint=timeline.fingerprint,
        final_media_fingerprint=final_media.fingerprint,
        technical_qc_fingerprint=technical_qc.fingerprint,
        beat_coverage={
            "beat_count": len(beats.beats), "assigned_beat_count": len(assigned_ids),
            "empty_candidate_beat_count": empty_count,
            "insufficient_candidate_beat_count": insufficient_count,
            "duration_coverage_ratio": round(total_selected / total_target, 6) if total_target else 0.0,
        },
        semantic_quality={
            "average_selected_semantic_score": _average(semantic_scores),
            "minimum_selected_semantic_score": round(min(semantic_scores), 6) if semantic_scores else 0.0,
            "average_selected_vlm_evidence": _average(vlm_scores),
            "low_confidence_selected_count": low_confidence,
            "selected_rank_distribution": sorted(int(value.global_rank) for value in valid_selected),
            "policy_thresholds": {
                "minimum_narrative_fit": minimum_narrative_fit,
                "minimum_vlm_evidence": minimum_vlm_evidence,
                "minimum_quality_score": minimum_quality_score,
            },
        },
        entity_consistency={
            "mismatch_count": entity_mismatch, "unknown_count": entity_unknown,
            "identity_evidence_coverage": round(
                (len(valid_selected) - entity_unknown) / len(valid_selected), 6
            ) if valid_selected else 0.0,
        },
        visual_quality={
            "low_quality_selected_count": low_quality,
            "transition_frame_selected_count": transition_selected,
            "black_selected_count": black_selected, "frozen_selected_count": 0,
            "frozen_signal_available": False,
            "very_short_clip_count": sum(item.assigned_duration < policy.minimum_clip_duration - 1e-6 for item in flat_items),
        },
        redundancy={
            "exact_interval_duplicate_count": exact_duplicates,
            "overlapping_interval_count": overlaps,
            "repeated_qualified_shot_count": repeated_shots,
            "near_duplicate_visual_warning_count": max(0, repeated_topics),
            "near_duplicate_signal": "exact_normalized_description_only",
        },
        narrative_continuity={
            "source_transition_count": transitions,
            "rapid_source_oscillation_warning_count": oscillations,
            "repeated_visual_topic_warning_count": max(0, repeated_topics),
            "beat_order_valid": [value.beat_id for value in assignment.assignments] == [value.beat_id for value in beats.beats],
            "timeline_coverage_ratio": round(timeline.duration / total_target, 6) if total_target else 0.0,
        },
        technical_gate_passed=technical_qc.gate_passed,
        gate_passed=not failures,
        gate_failures=tuple(failures), warnings=tuple(warnings),
    )
    return report


def _strings(values: Any, label: str) -> tuple[str, ...]:
    if isinstance(values, (str, bytes)):
        raise ValueError(f"semantic QC {label} must be a sequence")
    output = tuple(values)
    if not all(isinstance(value, str) and value for value in output):
        raise ValueError(f"semantic QC {label} must contain non-empty strings")
    return output


def _average(values: list[float]) -> float:
    return round(sum(values) / len(values), 6) if values else 0.0


def _cross_beat_qualified_shot_reuse_count(items) -> int:
    """Count excess beat owners, while allowing one shot to split inside a beat."""
    beat_ids_by_shot: dict[str, set[str]] = {}
    for item in items:
        beat_ids_by_shot.setdefault(item.qualified_shot_id, set()).add(
            item.beat_id
        )
    return sum(
        len(beat_ids) - 1
        for beat_ids in beat_ids_by_shot.values()
        if len(beat_ids) > 1
    )


def _interval_duplicates(items) -> tuple[int, int]:
    exact = 0
    overlap = 0
    seen: set[tuple[str, float, float]] = set()
    by_source: dict[str, list[tuple[float, float]]] = {}
    for item in items:
        key = (item.source_id, round(item.source_start, 6), round(item.source_end, 6))
        if key in seen:
            exact += 1
        seen.add(key)
        for start, end in by_source.setdefault(item.source_id, []):
            if min(end, item.source_end) - max(start, item.source_start) > 1e-6:
                overlap += 1
        by_source[item.source_id].append((item.source_start, item.source_end))
    return exact, overlap


def _route_violations(items, routing: BeatSourceRoutingPlan) -> int:
    count = 0
    for item in items:
        route = routing.require_route(item.beat_id)
        if item.source_id not in route.allowed_source_ids or item.source_id in route.forbidden_source_ids:
            count += 1
    return count


def _distinct_source_route_violations(
    assignment: MultiSourceAssignmentPlan,
    routing: BeatSourceRoutingPlan,
) -> int:
    return sum(
        len({item.source_id for item in beat_assignment.items})
        < routing.require_route(
            beat_assignment.beat_id
        ).minimum_distinct_source_count
        for beat_assignment in assignment.assignments
    )
