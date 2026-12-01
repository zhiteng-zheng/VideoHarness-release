from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Mapping

from auto_video.multi_source import MultiSourceCorpus
from auto_video.shot_intelligence.narrative_schema import NarrativeBeatDocument
from auto_video.source_identity import SourceRangeRef, make_namespaced_id, parse_namespaced_id, validate_source_id
from auto_video.source_identity.ids import validate_local_id
from auto_video.source_identity.paths import normalize_portable_source_path

from .common import fingerprint, integer, number, require_fields, sha256, strict_mapping
from .routing_schema import (
    BeatCandidatePoolSet,
    BeatSourceRoutingPlan,
    narrative_beats_fingerprint,
)


MULTI_SOURCE_ASSIGNMENT_VERSION = "1.0.0"
MULTI_SOURCE_TIMELINE_VERSION = "1.0.0"
EXTERNAL_NARRATION_BEAT_DURATION_STRATEGY = "text-weighted-external-narration-v1"
MEASURED_NARRATION_BEAT_DURATION_STRATEGY = "known-text-audio-aligned-narration-v1"
SUPPORTED_NARRATION_BEAT_DURATION_STRATEGIES = frozenset(
    {
        EXTERNAL_NARRATION_BEAT_DURATION_STRATEGY,
        MEASURED_NARRATION_BEAT_DURATION_STRATEGY,
    }
)
DEFAULT_MINIMUM_CLIP_DURATION = 0.5


@dataclass(frozen=True)
class MultiSourceAssignmentItem:
    assignment_id: str
    beat_id: str
    source_id: str
    qualified_shot_id: str
    shot_id: str
    source_start: float
    source_end: float
    assigned_duration: float
    candidate_rank: int
    candidate_score: float

    def __post_init__(self) -> None:
        assignment_id = validate_local_id(self.assignment_id, label="assignment_id")
        if not assignment_id.startswith("assignment_"):
            raise ValueError("assignment_id must use assignment_ prefix")
        beat_id = validate_local_id(self.beat_id, label="beat_id")
        source_id = validate_source_id(self.source_id)
        shot_id = validate_local_id(self.shot_id, label="shot_id")
        expected = make_namespaced_id(source_id, shot_id)
        if self.qualified_shot_id != expected or parse_namespaced_id(self.qualified_shot_id) != (source_id, shot_id):
            raise ValueError("assignment source/local/qualified shot identity mismatch")
        source_range = SourceRangeRef(source_id, self.source_start, self.source_end)
        duration = number(self.assigned_duration, "assigned_duration", minimum=0.0)
        if duration <= 0 or abs(duration - (source_range.source_end - source_range.source_start)) > 1e-6:
            raise ValueError("assigned_duration must equal the positive source interval duration")
        rank = integer(self.candidate_rank, "candidate_rank", minimum=1)
        score = number(self.candidate_score, "candidate_score")
        if not -1.0 <= score <= 1.0:
            raise ValueError("candidate_score must be in [-1, 1]")
        object.__setattr__(self, "assignment_id", assignment_id)
        object.__setattr__(self, "beat_id", beat_id)
        object.__setattr__(self, "source_id", source_id)
        object.__setattr__(self, "shot_id", shot_id)
        object.__setattr__(self, "source_start", source_range.source_start)
        object.__setattr__(self, "source_end", source_range.source_end)
        object.__setattr__(self, "assigned_duration", duration)
        object.__setattr__(self, "candidate_rank", rank)
        object.__setattr__(self, "candidate_score", score)

    @classmethod
    def from_dict(cls, data: Any) -> "MultiSourceAssignmentItem":
        row = strict_mapping(data, "multi-source assignment item")
        require_fields(row, required={
            "assignment_id", "beat_id", "source_id", "qualified_shot_id", "shot_id",
            "source_start", "source_end", "assigned_duration", "candidate_rank", "candidate_score",
        }, label="multi-source assignment item")
        return cls(**row)

    def to_dict(self) -> dict[str, Any]:
        return {
            "assignment_id": self.assignment_id, "beat_id": self.beat_id,
            "source_id": self.source_id, "qualified_shot_id": self.qualified_shot_id,
            "shot_id": self.shot_id, "source_start": self.source_start,
            "source_end": self.source_end, "assigned_duration": self.assigned_duration,
            "candidate_rank": self.candidate_rank, "candidate_score": self.candidate_score,
        }


@dataclass(frozen=True)
class MultiSourceBeatAssignment:
    beat_id: str
    target_duration: float
    items: tuple[MultiSourceAssignmentItem, ...]

    def __post_init__(self) -> None:
        beat_id = validate_local_id(self.beat_id, label="beat_id")
        target = number(self.target_duration, "target_duration", minimum=0.0)
        if target <= 0:
            raise ValueError("target_duration must be positive")
        items = tuple(self.items)
        if not items or not all(isinstance(item, MultiSourceAssignmentItem) for item in items):
            raise ValueError("beat assignment requires assignment items")
        if any(item.beat_id != beat_id for item in items):
            raise ValueError("assignment item beat_id does not match parent beat")
        if abs(sum(item.assigned_duration for item in items) - target) > 1e-6:
            raise ValueError("assignment items do not exactly cover beat target duration")
        object.__setattr__(self, "beat_id", beat_id)
        object.__setattr__(self, "target_duration", target)
        object.__setattr__(self, "items", items)

    @classmethod
    def from_dict(cls, data: Any) -> "MultiSourceBeatAssignment":
        row = strict_mapping(data, "multi-source beat assignment")
        require_fields(row, required={"beat_id", "target_duration", "items"}, label="multi-source beat assignment")
        items = row["items"]
        if not isinstance(items, list):
            raise ValueError("beat assignment items must be an array")
        return cls(row["beat_id"], row["target_duration"], tuple(MultiSourceAssignmentItem.from_dict(item) for item in items))

    def to_dict(self) -> dict[str, Any]:
        return {"beat_id": self.beat_id, "target_duration": self.target_duration, "items": [item.to_dict() for item in self.items]}


@dataclass(frozen=True)
class MultiSourceAssignmentPlan:
    project_id: str
    narrative_beats_fingerprint: str
    corpus_fingerprint: str
    routing_plan_fingerprint: str
    candidate_pool_fingerprint: str
    narration_fingerprint: str
    beat_duration_strategy: str
    minimum_clip_duration: float
    assignments: tuple[MultiSourceBeatAssignment, ...]
    prefer_source_diversity: bool = True
    schema_version: str = MULTI_SOURCE_ASSIGNMENT_VERSION

    def __post_init__(self) -> None:
        if self.schema_version != MULTI_SOURCE_ASSIGNMENT_VERSION:
            raise ValueError("unsupported multi-source assignment schema_version")
        object.__setattr__(self, "project_id", validate_local_id(self.project_id, label="project_id"))
        for name in (
            "narrative_beats_fingerprint", "corpus_fingerprint", "routing_plan_fingerprint",
            "candidate_pool_fingerprint", "narration_fingerprint",
        ):
            object.__setattr__(self, name, sha256(getattr(self, name), name))
        if self.beat_duration_strategy not in SUPPORTED_NARRATION_BEAT_DURATION_STRATEGIES:
            raise ValueError("unsupported external narration beat duration strategy")
        minimum = number(self.minimum_clip_duration, "minimum_clip_duration", minimum=0.0)
        if minimum <= 0:
            raise ValueError("minimum_clip_duration must be positive")
        if not isinstance(self.prefer_source_diversity, bool):
            raise ValueError("prefer_source_diversity must be boolean")
        assignments = tuple(self.assignments)
        if not assignments or not all(isinstance(item, MultiSourceBeatAssignment) for item in assignments):
            raise ValueError("multi-source assignment plan requires beat assignments")
        beat_ids = [item.beat_id for item in assignments]
        if len(beat_ids) != len(set(beat_ids)):
            raise ValueError("multi-source assignment plan contains duplicate beats")
        flat = [item for assignment in assignments for item in assignment.items]
        ids = [item.assignment_id for item in flat]
        expected = [f"assignment_{index:04d}" for index in range(1, len(flat) + 1)]
        if ids != expected:
            raise ValueError("assignment IDs must be deterministic and contiguous")
        _validate_no_source_overlap(flat)
        object.__setattr__(self, "minimum_clip_duration", minimum)
        object.__setattr__(self, "assignments", assignments)

    @classmethod
    def from_dict(cls, data: Any) -> "MultiSourceAssignmentPlan":
        row = strict_mapping(data, "multi-source assignment plan")
        require_fields(row, required={
            "schema_version", "project_id", "narrative_beats_fingerprint", "corpus_fingerprint",
            "routing_plan_fingerprint", "candidate_pool_fingerprint", "narration_fingerprint",
            "beat_duration_strategy", "minimum_clip_duration", "prefer_source_diversity",
            "assignments", "fingerprint",
        }, label="multi-source assignment plan")
        assignments = row["assignments"]
        if not isinstance(assignments, list):
            raise ValueError("assignment plan assignments must be an array")
        result = cls(
            schema_version=row["schema_version"], project_id=row["project_id"],
            narrative_beats_fingerprint=row["narrative_beats_fingerprint"], corpus_fingerprint=row["corpus_fingerprint"],
            routing_plan_fingerprint=row["routing_plan_fingerprint"], candidate_pool_fingerprint=row["candidate_pool_fingerprint"],
            narration_fingerprint=row["narration_fingerprint"], beat_duration_strategy=row["beat_duration_strategy"],
            minimum_clip_duration=row["minimum_clip_duration"], prefer_source_diversity=row["prefer_source_diversity"],
            assignments=tuple(MultiSourceBeatAssignment.from_dict(item) for item in assignments),
        )
        if sha256(row["fingerprint"], "assignment plan fingerprint") != result.fingerprint:
            raise ValueError("multi-source assignment plan fingerprint mismatch")
        return result

    @property
    def fingerprint(self) -> str:
        return fingerprint(self._payload())

    @property
    def duration(self) -> float:
        return round(sum(item.target_duration for item in self.assignments), 6)

    @property
    def source_ids_used(self) -> tuple[str, ...]:
        return tuple(sorted({item.source_id for beat in self.assignments for item in beat.items}))

    def require_assignment(self, assignment_id: str) -> MultiSourceAssignmentItem:
        for beat in self.assignments:
            for item in beat.items:
                if item.assignment_id == assignment_id:
                    return item
        raise KeyError(f"assignment does not exist: {assignment_id}")

    def validate_context(
        self, beats: NarrativeBeatDocument, plan: BeatSourceRoutingPlan,
        pools: BeatCandidatePoolSet, corpus: MultiSourceCorpus,
    ) -> None:
        if self.project_id != corpus.project_id or self.corpus_fingerprint != corpus.fingerprint:
            raise ValueError("assignment plan corpus context mismatch")
        if self.narrative_beats_fingerprint != narrative_beats_fingerprint(beats):
            raise ValueError("assignment plan narrative beats fingerprint mismatch")
        if self.routing_plan_fingerprint != plan.fingerprint or self.candidate_pool_fingerprint != pools.fingerprint:
            raise ValueError("assignment plan routing/candidate pool dependency mismatch")
        order = [beat.beat_id for beat in beats.beats]
        if [item.beat_id for item in self.assignments] != order:
            raise ValueError("assignment plan order must match narrative beat order")
        flat_items = [item for assignment in self.assignments for item in assignment.items]
        # A long accepted shot may serve several beats through disjoint source
        # intervals.  ``_validate_no_source_overlap`` above remains the hard
        # duplicate-image gate; qualified identity alone is not a duplicate.
        for beat_assignment in self.assignments:
            route = plan.require_route(beat_assignment.beat_id)
            pool = pools.require_pool(beat_assignment.beat_id)
            distinct_source_count = len(
                {item.source_id for item in beat_assignment.items}
            )
            if distinct_source_count < route.minimum_distinct_source_count:
                raise ValueError(
                    f"beat {beat_assignment.beat_id} assignment uses "
                    f"{distinct_source_count} distinct source(s), below route minimum "
                    f"{route.minimum_distinct_source_count}"
                )
            candidate_map = {candidate.qualified_shot_id: candidate for candidate in pool.candidates}
            for item in beat_assignment.items:
                candidate = candidate_map.get(item.qualified_shot_id)
                if candidate is None:
                    raise ValueError(f"beat {item.beat_id} assignment is outside candidate pool")
                if item.source_id not in route.allowed_source_ids or item.source_id in route.forbidden_source_ids:
                    raise ValueError(f"beat {item.beat_id} assignment violates source route")
                if item.candidate_rank != candidate.rank or abs(item.candidate_score - candidate.score) > 1e-6:
                    raise ValueError(f"beat {item.beat_id} assignment candidate provenance mismatch")
                if item.source_start < candidate.source_start - 1e-6 or item.source_end > candidate.source_end + 1e-6:
                    raise ValueError(f"beat {item.beat_id} assignment source range exceeds candidate shot")
                SourceRangeRef(item.source_id, item.source_start, item.source_end).validate(corpus.registry)
                shot = corpus.require_shot(item.qualified_shot_id)
                if item.source_start < shot.start_time - 1e-6 or item.source_end > shot.end_time + 1e-6:
                    raise ValueError(f"beat {item.beat_id} assignment source range exceeds corpus shot")
        assignments_by_beat = {
            assignment.beat_id: assignment for assignment in self.assignments
        }
        for group in plan.source_cardinality_groups:
            selected_sources = {
                item.source_id
                for beat_id in group.beat_ids
                for item in assignments_by_beat[beat_id].items
            }
            if len(selected_sources) < group.minimum_distinct_source_count:
                raise ValueError(
                    f"source cardinality group {group.group_id} assignment uses "
                    f"{len(selected_sources)} distinct source(s), below parent minimum "
                    f"{group.minimum_distinct_source_count}"
                )

    def to_dict(self) -> dict[str, Any]:
        payload = self._payload()
        payload["fingerprint"] = self.fingerprint
        return payload

    def _payload(self) -> dict[str, Any]:
        return {
            "schema_version": self.schema_version, "project_id": self.project_id,
            "narrative_beats_fingerprint": self.narrative_beats_fingerprint,
            "corpus_fingerprint": self.corpus_fingerprint, "routing_plan_fingerprint": self.routing_plan_fingerprint,
            "candidate_pool_fingerprint": self.candidate_pool_fingerprint, "narration_fingerprint": self.narration_fingerprint,
            "beat_duration_strategy": self.beat_duration_strategy, "minimum_clip_duration": self.minimum_clip_duration,
            "prefer_source_diversity": self.prefer_source_diversity,
            "assignments": [item.to_dict() for item in self.assignments],
        }


@dataclass(frozen=True)
class MultiSourceTimelineClip:
    clip_id: str
    beat_id: str
    assignment_id: str
    source_id: str
    source_path: str
    qualified_shot_id: str
    shot_id: str
    source_in: float
    source_out: float
    timeline_in: float
    timeline_out: float

    def __post_init__(self) -> None:
        clip_id = validate_local_id(self.clip_id, label="clip_id")
        if not clip_id.startswith("clip_"):
            raise ValueError("clip_id must use clip_ prefix")
        beat_id = validate_local_id(self.beat_id, label="beat_id")
        assignment_id = validate_local_id(self.assignment_id, label="assignment_id")
        source_id = validate_source_id(self.source_id)
        shot_id = validate_local_id(self.shot_id, label="shot_id")
        if self.qualified_shot_id != make_namespaced_id(source_id, shot_id):
            raise ValueError("timeline clip source/local/qualified shot identity mismatch")
        source_range = SourceRangeRef(source_id, self.source_in, self.source_out)
        timeline_in = number(self.timeline_in, "timeline_in", minimum=0.0)
        timeline_out = number(self.timeline_out, "timeline_out", minimum=0.0)
        if timeline_out <= timeline_in:
            raise ValueError("timeline clip must have positive duration")
        if abs((timeline_out - timeline_in) - (source_range.source_end - source_range.source_start)) > 1e-6:
            raise ValueError("timeline clip source and timeline durations differ")
        object.__setattr__(self, "clip_id", clip_id)
        object.__setattr__(self, "beat_id", beat_id)
        object.__setattr__(self, "assignment_id", assignment_id)
        object.__setattr__(self, "source_id", source_id)
        object.__setattr__(self, "source_path", normalize_portable_source_path(self.source_path))
        object.__setattr__(self, "shot_id", shot_id)
        object.__setattr__(self, "source_in", source_range.source_start)
        object.__setattr__(self, "source_out", source_range.source_end)
        object.__setattr__(self, "timeline_in", timeline_in)
        object.__setattr__(self, "timeline_out", timeline_out)

    @classmethod
    def from_dict(cls, data: Any) -> "MultiSourceTimelineClip":
        row = strict_mapping(data, "multi-source timeline clip")
        require_fields(row, required={
            "clip_id", "beat_id", "assignment_id", "source_id", "source_path",
            "qualified_shot_id", "shot_id", "source_in", "source_out",
            "timeline_in", "timeline_out",
        }, label="multi-source timeline clip")
        return cls(**row)

    @property
    def duration(self) -> float:
        return round(self.timeline_out - self.timeline_in, 6)

    def to_dict(self) -> dict[str, Any]:
        return {
            "clip_id": self.clip_id, "beat_id": self.beat_id,
            "assignment_id": self.assignment_id, "source_id": self.source_id,
            "source_path": self.source_path, "qualified_shot_id": self.qualified_shot_id,
            "shot_id": self.shot_id, "source_in": self.source_in,
            "source_out": self.source_out, "timeline_in": self.timeline_in,
            "timeline_out": self.timeline_out,
        }


@dataclass(frozen=True)
class MultiSourceTimeline:
    project_id: str
    corpus_fingerprint: str
    narrative_beats_fingerprint: str
    routing_plan_fingerprint: str
    candidate_pool_fingerprint: str
    assignment_fingerprint: str
    clips: tuple[MultiSourceTimelineClip, ...]
    duration: float
    source_ids_used: tuple[str, ...]
    schema_version: str = MULTI_SOURCE_TIMELINE_VERSION

    def __post_init__(self) -> None:
        if self.schema_version != MULTI_SOURCE_TIMELINE_VERSION:
            raise ValueError("unsupported multi-source timeline schema_version")
        object.__setattr__(self, "project_id", validate_local_id(self.project_id, label="project_id"))
        for name in (
            "corpus_fingerprint", "narrative_beats_fingerprint", "routing_plan_fingerprint",
            "candidate_pool_fingerprint", "assignment_fingerprint",
        ):
            object.__setattr__(self, name, sha256(getattr(self, name), name))
        clips = tuple(self.clips)
        if not clips or not all(isinstance(clip, MultiSourceTimelineClip) for clip in clips):
            raise ValueError("multi-source timeline requires clips")
        expected_clip_ids = [f"clip_{index:04d}" for index in range(1, len(clips) + 1)]
        if [clip.clip_id for clip in clips] != expected_clip_ids:
            raise ValueError("timeline clip IDs must be deterministic and contiguous")
        cursor = 0.0
        for clip in clips:
            if abs(clip.timeline_in - cursor) > 1e-6:
                raise ValueError("multi-source timeline must be continuous without gaps or overlaps")
            cursor = clip.timeline_out
        duration = number(self.duration, "timeline duration", minimum=0.0)
        if duration <= 0 or abs(duration - cursor) > 1e-6:
            raise ValueError("multi-source timeline duration does not match clips")
        used = tuple(sorted(validate_source_id(item) for item in self.source_ids_used))
        actual = tuple(sorted({clip.source_id for clip in clips}))
        if used != actual:
            raise ValueError("timeline source_ids_used does not match clips")
        if not used:
            raise ValueError("editing timeline must use at least one source")
        object.__setattr__(self, "clips", clips)
        object.__setattr__(self, "duration", duration)
        object.__setattr__(self, "source_ids_used", used)

    @classmethod
    def from_dict(cls, data: Any) -> "MultiSourceTimeline":
        row = strict_mapping(data, "multi-source timeline")
        require_fields(row, required={
            "schema_version", "project_id", "corpus_fingerprint", "narrative_beats_fingerprint",
            "routing_plan_fingerprint", "candidate_pool_fingerprint", "assignment_fingerprint",
            "clips", "duration", "source_ids_used", "fingerprint",
        }, label="multi-source timeline")
        clips = row["clips"]
        source_ids = row["source_ids_used"]
        if not isinstance(clips, list) or not isinstance(source_ids, list):
            raise ValueError("timeline clips/source_ids_used must be arrays")
        result = cls(
            schema_version=row["schema_version"], project_id=row["project_id"],
            corpus_fingerprint=row["corpus_fingerprint"], narrative_beats_fingerprint=row["narrative_beats_fingerprint"],
            routing_plan_fingerprint=row["routing_plan_fingerprint"], candidate_pool_fingerprint=row["candidate_pool_fingerprint"],
            assignment_fingerprint=row["assignment_fingerprint"],
            clips=tuple(MultiSourceTimelineClip.from_dict(item) for item in clips),
            duration=row["duration"], source_ids_used=tuple(source_ids),
        )
        if source_ids != list(result.source_ids_used):
            raise ValueError("timeline source_ids_used must use deterministic order")
        if sha256(row["fingerprint"], "timeline fingerprint") != result.fingerprint:
            raise ValueError("multi-source timeline fingerprint mismatch")
        return result

    @property
    def fingerprint(self) -> str:
        return fingerprint(self._payload())

    def validate_context(
        self, beats: NarrativeBeatDocument, routing: BeatSourceRoutingPlan,
        pools: BeatCandidatePoolSet, assignment: MultiSourceAssignmentPlan,
        corpus: MultiSourceCorpus,
    ) -> None:
        expected = (
            corpus.project_id, corpus.fingerprint, narrative_beats_fingerprint(beats),
            routing.fingerprint, pools.fingerprint, assignment.fingerprint,
        )
        actual = (
            self.project_id, self.corpus_fingerprint, self.narrative_beats_fingerprint,
            self.routing_plan_fingerprint, self.candidate_pool_fingerprint, self.assignment_fingerprint,
        )
        if actual != expected:
            raise ValueError("multi-source timeline dependency context mismatch")
        assignment_ids = {item.assignment_id for beat in assignment.assignments for item in beat.items}
        if {clip.assignment_id for clip in self.clips} != assignment_ids or len(self.clips) != len(assignment_ids):
            raise ValueError("timeline must map every assignment exactly once")
        beat_order = {beat.beat_id: index for index, beat in enumerate(beats.beats)}
        if [beat_order[clip.beat_id] for clip in self.clips] != sorted(beat_order[clip.beat_id] for clip in self.clips):
            raise ValueError("timeline clips do not follow narrative beat order")
        for clip in self.clips:
            source = corpus.registry.require(clip.source_id)
            if clip.source_path != source.source_path:
                raise ValueError(f"timeline clip {clip.clip_id} source_path does not match registry")
            item = assignment.require_assignment(clip.assignment_id)
            if (
                clip.beat_id != item.beat_id or clip.source_id != item.source_id
                or clip.qualified_shot_id != item.qualified_shot_id
                or abs(clip.source_in - item.source_start) > 1e-6
                or abs(clip.source_out - item.source_end) > 1e-6
            ):
                raise ValueError(f"timeline clip {clip.clip_id} does not match assignment")
            route = routing.require_route(clip.beat_id)
            if clip.source_id not in route.allowed_source_ids or clip.source_id in route.forbidden_source_ids:
                raise ValueError(f"timeline clip {clip.clip_id} violates source route")
            corpus.require_shot(clip.qualified_shot_id)

    def beat_ranges(self) -> dict[str, tuple[float, float]]:
        result: dict[str, tuple[float, float]] = {}
        for clip in self.clips:
            previous = result.get(clip.beat_id)
            result[clip.beat_id] = (
                previous[0] if previous else clip.timeline_in,
                clip.timeline_out,
            )
        return result

    def to_dict(self) -> dict[str, Any]:
        payload = self._payload()
        payload["fingerprint"] = self.fingerprint
        return payload

    def _payload(self) -> dict[str, Any]:
        return {
            "schema_version": self.schema_version, "project_id": self.project_id,
            "corpus_fingerprint": self.corpus_fingerprint,
            "narrative_beats_fingerprint": self.narrative_beats_fingerprint,
            "routing_plan_fingerprint": self.routing_plan_fingerprint,
            "candidate_pool_fingerprint": self.candidate_pool_fingerprint,
            "assignment_fingerprint": self.assignment_fingerprint,
            "clips": [clip.to_dict() for clip in self.clips], "duration": self.duration,
            "source_ids_used": list(self.source_ids_used),
        }


def _validate_no_source_overlap(items: list[MultiSourceAssignmentItem]) -> None:
    for index, left in enumerate(items):
        for right in items[index + 1:]:
            if left.source_id != right.source_id:
                continue
            overlap = min(left.source_end, right.source_end) - max(left.source_start, right.source_start)
            if overlap > 1e-6:
                raise ValueError(
                    f"same-source assignment intervals overlap: {left.assignment_id}, {right.assignment_id}"
                )
