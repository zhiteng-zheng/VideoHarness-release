from __future__ import annotations

import math
from typing import Iterable, Mapping

from auto_video.multi_source import MultiSourceCorpus
from auto_video.multi_source.retrieval_schema import MultiSourceRetrievalCandidate
from auto_video.shot_intelligence.narrative_schema import NarrativeBeatDocument

from .assignment_schema import (
    DEFAULT_MINIMUM_CLIP_DURATION,
    EXTERNAL_NARRATION_BEAT_DURATION_STRATEGY,
    MultiSourceAssignmentItem,
    MultiSourceAssignmentPlan,
    MultiSourceBeatAssignment,
    MultiSourceTimeline,
    MultiSourceTimelineClip,
)
from .routing_schema import BeatCandidatePoolSet, BeatSourceRoutingPlan, narrative_beats_fingerprint


def allocate_external_narration_beat_durations(
    beats: NarrativeBeatDocument,
    narration_duration: float,
    *,
    minimum_duration: float = DEFAULT_MINIMUM_CLIP_DURATION,
    measured_durations: Mapping[str, float] | None = None,
) -> dict[str, float]:
    """Use measured beat timing when present, otherwise deterministic text weight."""

    if narration_duration <= 0:
        raise ValueError("narration duration must be positive")
    if minimum_duration <= 0:
        raise ValueError("minimum beat duration must be positive")
    if measured_durations is not None:
        beat_ids = tuple(beat.beat_id for beat in beats.beats)
        if set(measured_durations) != set(beat_ids):
            raise ValueError("measured narration durations must exactly cover NarrativeBeat IDs")
        values = {
            beat_id: round(float(measured_durations[beat_id]), 6)
            for beat_id in beat_ids
        }
        floor_sliver = 1e-5
        if any(
            not math.isfinite(value) or value < minimum_duration - floor_sliver
            for value in values.values()
        ):
            raise ValueError("measured narration beat duration is below the clip minimum")
        if abs(sum(values.values()) - narration_duration) > 1e-3:
            raise ValueError("measured narration beat durations do not sum to narration duration")

        # Audio-aligned boundaries are serialized at microsecond precision. A
        # beat whose measured value is, for example, 0.999999 s is therefore
        # the same practical one-second beat as the assignment floor, but an
        # MILP equality row treats the two decimals literally and becomes
        # infeasible (allocated >= 1.0 while coverage == 0.999999). Normalize
        # only this serialization sliver to the exact floor and take the same
        # amount from the longest beat. This keeps the narration duration and
        # beat order unchanged without weakening the minimum-duration policy.
        deficits: list[tuple[str, float]] = []
        for beat_id in beat_ids:
            value = values[beat_id]
            if value < minimum_duration and minimum_duration - value <= floor_sliver:
                deficits.append((beat_id, minimum_duration - value))
                values[beat_id] = minimum_duration
        for beat_id, deficit in deficits:
            donors = [
                candidate
                for candidate in beat_ids
                if candidate != beat_id
                and values[candidate] - deficit >= minimum_duration
            ]
            if not donors:
                raise ValueError("measured narration beat duration is below the clip minimum")
            donor = max(
                donors,
                key=lambda candidate: (values[candidate], -beat_ids.index(candidate)),
            )
            values[donor] = round(values[donor] - deficit, 6)
        if abs(sum(values.values()) - narration_duration) > 1e-3:
            raise ValueError("measured narration beat durations do not sum to narration duration")
        return values
    count = len(beats.beats)
    required_floor = minimum_duration * count
    if narration_duration + 1e-6 < required_floor:
        raise ValueError(
            f"narration is too short for {count} beats at {minimum_duration:.3f}s minimum"
        )
    weights = [max(1, len("".join(beat.text.split()))) for beat in beats.beats]
    distributable = narration_duration - required_floor
    total_weight = sum(weights)
    values = [minimum_duration + distributable * weight / total_weight for weight in weights]
    rounded = [round(value, 6) for value in values]
    rounded[-1] = round(rounded[-1] + narration_duration - sum(rounded), 6)
    if any(value < minimum_duration - 1e-6 for value in rounded):
        raise ValueError("external narration allocation produced an invalid beat duration")
    return {beat.beat_id: value for beat, value in zip(beats.beats, rounded)}


def build_multi_source_assignment_plan(
    beats: NarrativeBeatDocument,
    routing: BeatSourceRoutingPlan,
    pools: BeatCandidatePoolSet,
    corpus: MultiSourceCorpus,
    *,
    narration_duration: float,
    narration_fingerprint: str,
    minimum_clip_duration: float = DEFAULT_MINIMUM_CLIP_DURATION,
    prefer_source_diversity: bool = True,
) -> MultiSourceAssignmentPlan:
    routing.validate_context(beats, corpus)
    pools.validate_context(beats, routing, corpus)
    durations = allocate_external_narration_beat_durations(
        beats, narration_duration, minimum_duration=minimum_clip_duration
    )
    used: dict[str, list[tuple[float, float]]] = {
        source.source_id: [] for source in corpus.registry.sources
    }
    assignments: list[MultiSourceBeatAssignment] = []
    item_index = 1
    sources_used: set[str] = set()
    used_qualified_shot_ids: set[str] = set()
    for beat in beats.beats:
        route = routing.require_route(beat.beat_id)
        pool = pools.require_pool(beat.beat_id)
        candidates = sorted(
            pool.candidates,
            key=lambda item: (
                -item.score,
                item.rank,
                0 if (prefer_source_diversity and item.source_id not in sources_used) else 1,
                item.source_id,
                item.source_start,
                item.qualified_shot_id,
            ),
        )
        remaining = durations[beat.beat_id]
        beat_items: list[MultiSourceAssignmentItem] = []
        for candidate in candidates:
            if remaining <= 1e-6:
                break
            if candidate.qualified_shot_id in used_qualified_shot_ids:
                continue
            if candidate.source_id not in route.allowed_source_ids or candidate.source_id in route.forbidden_source_ids:
                raise ValueError(f"beat {beat.beat_id} candidate pool violates source route")
            for free_start, free_end in _free_intervals(
                candidate.source_start, candidate.source_end, used[candidate.source_id]
            ):
                available = free_end - free_start
                if available < minimum_clip_duration - 1e-6:
                    continue
                allocated = min(available, remaining)
                tail = remaining - allocated
                if 1e-6 < tail < minimum_clip_duration:
                    adjusted = remaining - minimum_clip_duration
                    if adjusted >= minimum_clip_duration - 1e-6:
                        allocated = min(available, adjusted)
                        tail = remaining - allocated
                    elif available + 1e-6 < remaining:
                        continue
                if allocated < minimum_clip_duration - 1e-6:
                    continue
                source_end = round(free_start + allocated, 6)
                allocated = round(source_end - free_start, 6)
                item = MultiSourceAssignmentItem(
                    assignment_id=f"assignment_{item_index:04d}",
                    beat_id=beat.beat_id,
                    source_id=candidate.source_id,
                    qualified_shot_id=candidate.qualified_shot_id,
                    shot_id=candidate.shot_id,
                    source_start=round(free_start, 6),
                    source_end=source_end,
                    assigned_duration=allocated,
                    candidate_rank=candidate.rank,
                    candidate_score=candidate.score,
                )
                beat_items.append(item)
                used[candidate.source_id].append((item.source_start, item.source_end))
                used[candidate.source_id].sort()
                used_qualified_shot_ids.add(candidate.qualified_shot_id)
                sources_used.add(candidate.source_id)
                item_index += 1
                remaining = round(remaining - allocated, 6)
                # A qualified shot may contribute at most one timeline clip,
                # even when overlapping source intervals leave multiple gaps.
                break
        if remaining > 1e-6:
            raise ValueError(
                f"assignment stage beat {beat.beat_id} has {remaining:.6f}s uncovered "
                "under routing, candidate, minimum-duration, overlap, and unique-shot constraints"
            )
        assignments.append(
            MultiSourceBeatAssignment(
                beat_id=beat.beat_id,
                target_duration=durations[beat.beat_id],
                items=tuple(beat_items),
            )
        )
    result = MultiSourceAssignmentPlan(
        project_id=corpus.project_id,
        narrative_beats_fingerprint=narrative_beats_fingerprint(beats),
        corpus_fingerprint=corpus.fingerprint,
        routing_plan_fingerprint=routing.fingerprint,
        candidate_pool_fingerprint=pools.fingerprint,
        narration_fingerprint=narration_fingerprint,
        beat_duration_strategy=EXTERNAL_NARRATION_BEAT_DURATION_STRATEGY,
        minimum_clip_duration=minimum_clip_duration,
        assignments=tuple(assignments),
        prefer_source_diversity=prefer_source_diversity,
    )
    result.validate_context(beats, routing, pools, corpus)
    return result


def build_multi_source_timeline(
    beats: NarrativeBeatDocument,
    routing: BeatSourceRoutingPlan,
    pools: BeatCandidatePoolSet,
    assignment: MultiSourceAssignmentPlan,
    corpus: MultiSourceCorpus,
) -> MultiSourceTimeline:
    assignment.validate_context(beats, routing, pools, corpus)
    clips: list[MultiSourceTimelineClip] = []
    cursor = 0.0
    for beat_assignment in assignment.assignments:
        for item in beat_assignment.items:
            duration = item.assigned_duration
            source = corpus.registry.require(item.source_id)
            clips.append(
                MultiSourceTimelineClip(
                    clip_id=f"clip_{len(clips) + 1:04d}",
                    beat_id=item.beat_id,
                    assignment_id=item.assignment_id,
                    source_id=item.source_id,
                    source_path=source.source_path,
                    qualified_shot_id=item.qualified_shot_id,
                    shot_id=item.shot_id,
                    source_in=item.source_start,
                    source_out=item.source_end,
                    timeline_in=round(cursor, 6),
                    timeline_out=round(cursor + duration, 6),
                )
            )
            cursor = round(cursor + duration, 6)
    result = MultiSourceTimeline(
        project_id=corpus.project_id,
        corpus_fingerprint=corpus.fingerprint,
        narrative_beats_fingerprint=narrative_beats_fingerprint(beats),
        routing_plan_fingerprint=routing.fingerprint,
        candidate_pool_fingerprint=pools.fingerprint,
        assignment_fingerprint=assignment.fingerprint,
        clips=tuple(clips),
        duration=cursor,
        source_ids_used=tuple(sorted({clip.source_id for clip in clips})),
    )
    result.validate_context(beats, routing, pools, assignment, corpus)
    return result


def _free_intervals(
    start: float, end: float, used: Iterable[tuple[float, float]]
) -> list[tuple[float, float]]:
    cursor = start
    output: list[tuple[float, float]] = []
    for used_start, used_end in sorted(used):
        if used_end <= cursor + 1e-6 or used_start >= end - 1e-6:
            continue
        if used_start > cursor + 1e-6:
            output.append((cursor, min(used_start, end)))
        cursor = max(cursor, used_end)
        if cursor >= end - 1e-6:
            break
    if cursor < end - 1e-6:
        output.append((cursor, end))
    return output
