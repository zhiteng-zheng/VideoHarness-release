from __future__ import annotations

from dataclasses import dataclass, field
import math
from typing import Any, Mapping, Sequence

from auto_video.multi_source import MultiSourceCorpus
from auto_video.multi_source.editing.assignment import allocate_external_narration_beat_durations
from auto_video.multi_source.editing.common import fingerprint
from auto_video.multi_source.editing.assignment_schema import (
    EXTERNAL_NARRATION_BEAT_DURATION_STRATEGY,
    MEASURED_NARRATION_BEAT_DURATION_STRATEGY,
    MultiSourceAssignmentItem,
    MultiSourceAssignmentPlan,
    MultiSourceBeatAssignment,
)
from auto_video.multi_source.editing.routing_schema import (
    BeatCandidatePoolSet,
    BeatSourceRoutingPlan,
    narrative_beats_fingerprint,
)
from auto_video.shot_intelligence.narrative_schema import NarrativeBeatDocument
from auto_video.source_identity import validate_source_id

from .behavior import (
    DEFAULT_PRODUCTION_VISUAL_PROFILE,
    OPTIMIZED_VISUAL_V1,
    PRE_MOTION_VISUAL_V1,
    validate_production_visual_profile,
)
from .production_schema import ProductionBeatCandidatePoolSet


@dataclass(frozen=True)
class ProductionAssignmentPolicy:
    minimum_clip_duration: float = 1.0
    maximum_clip_duration: float = 8.0
    transition_buffer_seconds: float = 0.12
    prefer_source_diversity: bool = True
    preferred_source_ranges: Mapping[str, tuple[float, float]] = field(
        default_factory=dict
    )
    visual_profile: str = DEFAULT_PRODUCTION_VISUAL_PROFILE
    unique_qualified_shot_required: bool = True
    source_video_bounds: Mapping[str, tuple[float, float]] = field(default_factory=dict)

    def validate(self) -> None:
        if self.minimum_clip_duration <= 0:
            raise ValueError("production minimum clip duration must be positive")
        if self.maximum_clip_duration < self.minimum_clip_duration:
            raise ValueError("production maximum clip duration is below minimum")
        if self.transition_buffer_seconds < 0:
            raise ValueError("production transition buffer must not be negative")
        if not isinstance(self.prefer_source_diversity, bool):
            raise ValueError("production source diversity flag must be boolean")
        if not isinstance(self.unique_qualified_shot_required, bool):
            raise ValueError(
                "production assignment policy unique_qualified_shot_required "
                "must be boolean"
            )
        validate_production_visual_profile(self.visual_profile)
        for source_id, bounds in self.source_video_bounds.items():
            validate_source_id(source_id)
            if (not isinstance(bounds, (tuple, list)) or len(bounds) != 2 or
                not all(math.isfinite(float(value)) for value in bounds) or
                float(bounds[0]) < 0 or float(bounds[1]) <= float(bounds[0])):
                raise ValueError("source video bounds must be a finite increasing interval")
        for qualified_shot_id, value in self.preferred_source_ranges.items():
            if not isinstance(qualified_shot_id, str) or not qualified_shot_id:
                raise ValueError("preferred source range requires a qualified shot id")
            if (
                not isinstance(value, (tuple, list))
                or len(value) != 2
                or float(value[1]) <= float(value[0])
            ):
                raise ValueError("preferred source range must be an increasing pair")

    def to_dict(self) -> dict[str, object]:
        self.validate()
        payload: dict[str, object] = {
            "minimum_clip_duration": self.minimum_clip_duration,
            "maximum_clip_duration": self.maximum_clip_duration,
            "transition_buffer_seconds": self.transition_buffer_seconds,
            "prefer_source_diversity": self.prefer_source_diversity,
            "visual_profile": self.visual_profile,
            "full_safe_shot_preferred": True,
            "unique_qualified_shot_required": (
                self.unique_qualified_shot_required
            ),
        }
        # Omit the semantically empty value so existing default-policy build
        # states and capacity reports retain their historical fingerprints.
        # A non-empty override must always be persisted because it changes the
        # source windows that assignment is allowed to select.
        if self.preferred_source_ranges:
            payload["preferred_source_ranges"] = {
                qualified_shot_id: [float(value[0]), float(value[1])]
                for qualified_shot_id, value in sorted(
                    self.preferred_source_ranges.items()
                )
            }
        if self.source_video_bounds:
            payload["source_video_bounds"] = {
                key: [float(value[0]), float(value[1])]
                for key, value in sorted(self.source_video_bounds.items())}
        return payload

    @classmethod
    def from_mapping(cls, value: Mapping[str, Any]) -> "ProductionAssignmentPolicy":
        """Restore the exact assignment policy persisted in a build state.

        ``preferred_source_ranges`` was not included in historical state files,
        so its absence deliberately means the legacy empty mapping.  Historical
        mappings that predate ``unique_qualified_shot_required`` also retain the
        legacy ``False`` behavior; only a freshly constructed policy defaults to
        shot-level uniqueness.  A mapping without ``visual_profile`` is parsed as
        optimized only for low-level compatibility; build-state resume, render,
        and QC require explicit, matching state- and policy-level profiles before
        reuse.  New builds use the pre-motion profile by default.  Unknown fields
        still fail closed: silently ignoring a future policy control could make a
        resumed assignment differ from the one described by its audit.
        """

        if not isinstance(value, Mapping):
            raise TypeError("production assignment policy must be an object")
        required = {
            "minimum_clip_duration",
            "maximum_clip_duration",
            "transition_buffer_seconds",
            "prefer_source_diversity",
        }
        optional = {
            "source_video_bounds",
            "preferred_source_ranges",
            "visual_profile",
            "full_safe_shot_preferred",
            "unique_qualified_shot_required",
        }
        missing = sorted(required.difference(value))
        unknown = sorted(set(value).difference(required | optional))
        if missing:
            raise ValueError(
                "production assignment policy is missing fields: "
                + ", ".join(missing)
            )
        if unknown:
            raise ValueError(
                "production assignment policy has unknown fields: "
                + ", ".join(unknown)
            )
        if (
            "full_safe_shot_preferred" in value
            and value["full_safe_shot_preferred"] is not True
        ):
            raise ValueError(
                "production assignment policy full_safe_shot_preferred must be true"
            )
        if (
            "unique_qualified_shot_required" in value
            and not isinstance(value["unique_qualified_shot_required"], bool)
        ):
            raise ValueError(
                "production assignment policy unique_qualified_shot_required "
                "must be boolean"
            )
        diversity = value["prefer_source_diversity"]
        if not isinstance(diversity, bool):
            raise ValueError("production source diversity flag must be boolean")
        raw_ranges = value.get("preferred_source_ranges", {})
        if not isinstance(raw_ranges, Mapping):
            raise ValueError("production preferred source ranges must be an object")
        ranges: dict[str, tuple[float, float]] = {}
        for qualified_shot_id, raw_range in raw_ranges.items():
            if not isinstance(qualified_shot_id, str) or not qualified_shot_id:
                raise ValueError("preferred source range requires a qualified shot id")
            if not isinstance(raw_range, (tuple, list)) or len(raw_range) != 2:
                raise ValueError("preferred source range must be an increasing pair")
            ranges[qualified_shot_id] = (
                float(raw_range[0]),
                float(raw_range[1]),
            )
        policy = cls(
            minimum_clip_duration=float(value["minimum_clip_duration"]),
            maximum_clip_duration=float(value["maximum_clip_duration"]),
            transition_buffer_seconds=float(value["transition_buffer_seconds"]),
            prefer_source_diversity=diversity,
            unique_qualified_shot_required=bool(
                value.get("unique_qualified_shot_required", False)
            ),
            visual_profile=validate_production_visual_profile(
                value.get("visual_profile", OPTIMIZED_VISUAL_V1)
            ),
            preferred_source_ranges=ranges,
            source_video_bounds=value.get("source_video_bounds", {}),
        )
        policy.validate()
        return policy


@dataclass(frozen=True)
class _AcceptedCandidateRun:
    """One continuous source window whose every member passed production gates."""

    source_id: str
    members: tuple[Any, ...]
    member_bounds: tuple[tuple[float, float], ...]
    safe_start: float
    safe_end: float
    capacity: float

    @property
    def score(self) -> float:
        # A continuous run may be cropped anywhere inside its member shots.
        # Letting one strong member lend its score to the entire run can make
        # the solver choose an earlier/later member whose verified subject has
        # not appeared yet.  The weakest-member floor keeps the optimization
        # score valid for every provenance piece the run may actually emit;
        # individual strong members remain available as their own sub-runs.
        return min(float(value.score) for value in self.members)

    @property
    def rank(self) -> int:
        return max(
            int(
                getattr(value, "rank", None)
                or getattr(value, "global_rank", None)
            )
            for value in self.members
        )

    @property
    def run_id(self) -> str:
        """Return the historical run identity used by the 20:52 allocator."""

        return "+".join(str(value.qualified_shot_id) for value in self.members)

    @property
    def bounded_run_id(self) -> str:
        """Return the later range-sensitive identity used by the optimized profile."""

        return "+".join(
            f"{value.qualified_shot_id}@{start:.6f}-{end:.6f}"
            for value, (start, end) in zip(self.members, self.member_bounds)
        )


def _run_tie_break_id(
    run: _AcceptedCandidateRun,
    visual_profile: str,
) -> str:
    """Select the deterministic run identity belonging to one behavior profile."""

    if visual_profile == PRE_MOTION_VISUAL_V1:
        return run.run_id
    return run.bounded_run_id


def _source_cardinality_group_by_beat(
    routing: BeatSourceRoutingPlan,
) -> dict[str, Any]:
    return {
        beat_id: group
        for group in routing.source_cardinality_groups
        for beat_id in group.beat_ids
    }


def _source_cardinality_group_assignment_audit(
    plan: MultiSourceAssignmentPlan,
    routing: BeatSourceRoutingPlan,
) -> dict[str, Any]:
    assignments = {value.beat_id: value for value in plan.assignments}
    rows: list[dict[str, Any]] = []
    for group in routing.source_cardinality_groups:
        selected = sorted(
            {
                item.source_id
                for beat_id in group.beat_ids
                for item in assignments[beat_id].items
            }
        )
        rows.append(
            {
                "group_id": group.group_id,
                "beat_ids": list(group.beat_ids),
                "minimum_distinct_source_count": (
                    group.minimum_distinct_source_count
                ),
                "selected_distinct_source_count": len(selected),
                "selected_distinct_source_ids": selected,
                "gate_passed": (
                    len(selected) >= group.minimum_distinct_source_count
                ),
            }
        )
    payload = {
        "gate_passed": all(value["gate_passed"] for value in rows),
        "group_count": len(rows),
        "groups": rows,
    }
    payload["fingerprint"] = fingerprint(payload)
    return payload


class ProductionAssignmentCapacityError(ValueError):
    """The accepted evidence cannot cover one or more beat duration budgets.

    ``capacity_report`` is deliberately attached to the exception so an orchestration
    layer can ask a planner for an evidence-grounded revision.  The report contains
    only candidates that already passed the production semantic/VLM/quality gates.
    """

    def __init__(self, capacity_report: dict[str, Any]) -> None:
        self.capacity_report = capacity_report
        conflict = capacity_report.get("global_assignment_conflict")
        if isinstance(conflict, Mapping):
            targets = ",".join(
                str(value)
                for value in conflict.get("relief_target_beat_ids", ())
            )
            super().__init__(
                "production assignment global contention proven infeasible; "
                f"footage-only relief targets={targets}"
            )
            return
        shortages = "; ".join(
            f"{row['beat_id']} shortfall={row['shortfall']:.6f}s "
            f"capacity={row['eligible_capacity']:.6f}s target={row['target_duration']:.6f}s"
            for row in capacity_report["beat_capacities"]
            if row["shortfall"] > 1e-6
        )
        super().__init__(
            "production assignment evidence capacity insufficient: " + shortages
        )


class RequiredSourceUnassignableError(ValueError):
    """The explicit source-coverage contract cannot be met before rendering.

    ``required_source_report`` is a small, fingerprinted diagnostic rather than
    an unstructured final-QC message.  Callers can persist it at the edit stage
    and stop before spending time on a render that is already known to fail.
    """

    def __init__(self, required_source_report: dict[str, Any]) -> None:
        self.required_source_report = required_source_report
        self.report = required_source_report
        missing = ",".join(
            str(value)
            for value in required_source_report.get(
                "unassignable_source_ids", ()
            )
        )
        super().__init__(f"required_source_unassignable:{missing}")


def _redistribute_measured_silence_boundaries(
    beat_ids: Sequence[str],
    measured_durations: Mapping[str, float],
    boundary_audit: Sequence[Mapping[str, Any]],
    maximum_durations: Mapping[str, float],
    *,
    narration_duration: float,
    minimum_duration: float,
) -> tuple[dict[str, float], dict[str, Any]] | None:
    """Move beat cuts only inside measured inter-utterance silence.

    FunASR's known-text alignment initially places each cut between the last
    word on the left and the first word on the right.  When that midpoint gives
    a short semantic beat a few milliseconds more silence than its verified
    shot can cover, the cut may move within that same silent interval.  Audio,
    beat order, spoken-word ownership, and total timeline duration stay exact.
    """

    ordered = tuple(str(value) for value in beat_ids)
    if len(ordered) < 2 or len(boundary_audit) != len(ordered) - 1:
        return None
    if set(measured_durations) != set(ordered) or set(maximum_durations) != set(
        ordered
    ):
        return None
    current_boundaries = [0.0]
    for beat_id in ordered:
        value = float(measured_durations[beat_id])
        if not math.isfinite(value) or value < minimum_duration - 1e-6:
            return None
        current_boundaries.append(current_boundaries[-1] + value)
    if abs(current_boundaries[-1] - narration_duration) > 1e-3:
        return None

    lower = [0.0]
    upper = [0.0]
    for index, row in enumerate(boundary_audit, start=1):
        try:
            left_end = float(row["left_word_end"])
            right_start = float(row["right_word_start"])
            declared = float(row["boundary"])
        except (KeyError, TypeError, ValueError):
            return None
        if (
            not all(math.isfinite(value) for value in (left_end, right_start, declared))
            or left_end > declared + 1e-3
            or declared > right_start + 1e-3
            or abs(declared - current_boundaries[index]) > 0.02
        ):
            return None
        lower.append(left_end)
        upper.append(right_start)
    lower.append(narration_duration)
    upper.append(narration_duration)

    minima = [float(minimum_duration)] * len(ordered)
    maxima = [float(maximum_durations[beat_id]) for beat_id in ordered]
    if any(
        not math.isfinite(value) or value < minimum_duration - 1e-6
        for value in maxima
    ):
        return None

    reachable: list[tuple[float, float]] = [(0.0, 0.0)]
    for index in range(1, len(ordered) + 1):
        prior_low, prior_high = reachable[-1]
        low = max(lower[index], prior_low + minima[index - 1])
        high = min(upper[index], prior_high + maxima[index - 1])
        if low > high + 1e-6:
            return None
        reachable.append((low, high))

    selected = [0.0] * (len(ordered) + 1)
    selected[-1] = narration_duration
    for index in range(len(ordered) - 1, -1, -1):
        low = max(
            reachable[index][0],
            selected[index + 1] - maxima[index],
        )
        high = min(
            reachable[index][1],
            selected[index + 1] - minima[index],
        )
        if low > high + 1e-6:
            return None
        preferred = current_boundaries[index]
        selected[index] = min(max(preferred, low), high)

    adjusted_values = [
        round(selected[index + 1] - selected[index], 6)
        for index in range(len(ordered))
    ]
    adjusted_values[-1] = round(
        adjusted_values[-1] + narration_duration - sum(adjusted_values), 6
    )
    if any(
        value < minimum_duration - 1e-6
        or value > maxima[index] + 1e-6
        for index, value in enumerate(adjusted_values)
    ):
        return None
    if all(
        abs(adjusted_values[index] - float(measured_durations[beat_id])) <= 1e-6
        for index, beat_id in enumerate(ordered)
    ):
        return None

    adjusted = {
        beat_id: adjusted_values[index]
        for index, beat_id in enumerate(ordered)
    }
    moves = []
    for index in range(1, len(ordered)):
        if abs(selected[index] - current_boundaries[index]) <= 1e-6:
            continue
        moves.append(
            {
                "left_beat_id": ordered[index - 1],
                "right_beat_id": ordered[index],
                "original_boundary": round(current_boundaries[index], 6),
                "adjusted_boundary": round(selected[index], 6),
                "left_word_end": round(lower[index], 6),
                "right_word_start": round(upper[index], 6),
            }
        )
    audit = {
        "policy_version": "measured-inter-utterance-silence-redistribution-v1",
        "audio_duration_unchanged": True,
        "spoken_word_ownership_unchanged": True,
        "minimum_clip_duration": minimum_duration,
        "boundary_moves": moves,
        "original_durations": {
            beat_id: round(float(measured_durations[beat_id]), 6)
            for beat_id in ordered
        },
        "adjusted_durations": adjusted,
    }
    return adjusted, audit


def build_production_evidence_capacity_report(
    beats: NarrativeBeatDocument,
    routing: BeatSourceRoutingPlan,
    production_pools: ProductionBeatCandidatePoolSet,
    corpus: MultiSourceCorpus,
    *,
    narration_duration: float,
    narration_fingerprint: str,
    narration_beat_durations: Mapping[str, float] | None = None,
    policy: ProductionAssignmentPolicy | None = None,
) -> dict[str, Any]:
    """Return an optimistic, deterministic O(B*K) evidence-capacity audit.

    Capacity is an upper bound: every accepted candidate contributes at most one
    transition-safe clip capped by ``maximum_clip_duration``.  Cross-beat conflicts
    are intentionally ignored here, so a reported shortfall proves infeasibility;
    the audit never rejects a plan merely because a greedy ordering was unlucky.
    """

    active = policy or ProductionAssignmentPolicy()
    active.validate()
    production_pools.validate_context(beats, routing, corpus)
    durations = allocate_external_narration_beat_durations(
        beats,
        narration_duration,
        minimum_duration=active.minimum_clip_duration,
        measured_durations=narration_beat_durations,
    )
    rows: list[dict[str, Any]] = []
    for beat in beats.beats:
        route = routing.require_route(beat.beat_id)
        pool = production_pools.require_pool(beat.beat_id)
        evidence: list[dict[str, Any]] = []
        capacity = 0.0
        runs = _accepted_candidate_runs(pool.accepted_candidates, active)
        eligible_distinct_source_ids = tuple(
            sorted(
                {
                    run.source_id
                    for run in runs
                    if run.capacity >= active.minimum_clip_duration - 1e-6
                }
            )
        )
        contribution_by_id: dict[str, float] = {
            candidate.qualified_shot_id: 0.0
            for candidate in pool.accepted_candidates
        }
        for run in runs:
            capacity += run.capacity
            # The exact allocator selects one continuous interval from the run.
            # Project an equally legal left-most interval back to its member shots
            # so the existing evidence schema remains candidate-provenance exact.
            selected_end = run.safe_start + run.capacity
            for candidate, (raw_start, raw_end) in zip(
                run.members, run.member_bounds
            ):
                contribution_by_id[candidate.qualified_shot_id] += max(
                    0.0,
                    min(raw_end, selected_end) - max(raw_start, run.safe_start),
                )
        for candidate in pool.accepted_candidates:
            evidence.append(
                {
                    "qualified_shot_id": candidate.qualified_shot_id,
                    "source_id": candidate.source_id,
                    "source_start": candidate.source_start,
                    "source_end": candidate.source_end,
                    "safe_duration": round(
                        contribution_by_id[candidate.qualified_shot_id], 6
                    ),
                    "score": candidate.score,
                    "shot_description": candidate.shot_description,
                }
            )
        target = durations[beat.beat_id]
        capacity = round(capacity, 6)
        shortfall = round(max(0.0, target - capacity), 6)
        required_distinct_source_count = route.minimum_distinct_source_count
        distinct_source_shortfall = max(
            0,
            required_distinct_source_count - len(eligible_distinct_source_ids),
        )
        minimum_distinct_source_duration = round(
            required_distinct_source_count * active.minimum_clip_duration,
            6,
        )
        distinct_source_duration_shortfall = round(
            max(0.0, minimum_distinct_source_duration - target),
            6,
        )
        rows.append(
            {
                "beat_id": beat.beat_id,
                "text": beat.text,
                "routing_mode": route.routing_mode,
                "allowed_source_ids": list(route.allowed_source_ids),
                "required_distinct_source_count": required_distinct_source_count,
                "eligible_distinct_source_count": len(
                    eligible_distinct_source_ids
                ),
                "eligible_distinct_source_ids": list(
                    eligible_distinct_source_ids
                ),
                "distinct_source_shortfall": distinct_source_shortfall,
                "minimum_distinct_source_duration": (
                    minimum_distinct_source_duration
                ),
                "distinct_source_duration_shortfall": (
                    distinct_source_duration_shortfall
                ),
                "target_duration": target,
                "eligible_capacity": capacity,
                "shortfall": shortfall,
                "accepted_candidate_count": len(pool.accepted_candidates),
                "accepted_evidence": evidence,
            }
        )
    payload: dict[str, Any] = {
        "schema_version": "1.0.0",
        "project_id": corpus.project_id,
        "corpus_fingerprint": corpus.fingerprint,
        "narrative_beats_fingerprint": narrative_beats_fingerprint(beats),
        "routing_plan_fingerprint": routing.fingerprint,
        "production_candidate_pool_fingerprint": production_pools.fingerprint,
        "narration_fingerprint": narration_fingerprint,
        "narration_duration": narration_duration,
        "beat_duration_strategy": (
            MEASURED_NARRATION_BEAT_DURATION_STRATEGY
            if narration_beat_durations is not None
            else EXTERNAL_NARRATION_BEAT_DURATION_STRATEGY
        ),
        "assignment_policy": active.to_dict(),
        "available_source_ids": [source.source_id for source in corpus.registry.sources],
        "beat_capacities": rows,
        "infeasible_beat_ids": [
            row["beat_id"]
            for row in rows
            if row["shortfall"] > 1e-6
            or row["distinct_source_shortfall"] > 0
            or row["distinct_source_duration_shortfall"] > 1e-6
        ],
        "complexity": (
            "O(beat_count * accepted_top_k log accepted_top_k); "
            "accepted_top_k <= 20; adjacent accepted shots use outer handles only; "
            "distinct routed-source cardinality is checked per beat"
        ),
    }
    payload["fingerprint"] = fingerprint(payload)
    return payload


def normalize_required_source_ids(
    required_source_ids: Sequence[str] | None,
) -> tuple[str, ...]:
    """Return the deterministic explicit source contract; an empty value is optional."""

    if required_source_ids is None:
        return ()
    if isinstance(required_source_ids, (str, bytes)):
        raise ValueError("required_source_ids must be a sequence of source ids")
    return tuple(
        sorted({validate_source_id(str(value)) for value in required_source_ids})
    )


def _required_source_candidate_details(
    assignment_pools: BeatCandidatePoolSet,
    required_source_ids: Sequence[str],
    policy: ProductionAssignmentPolicy,
) -> tuple[dict[str, int], dict[str, list[str]]]:
    safe_counts = {source_id: 0 for source_id in required_source_ids}
    beat_ids = {source_id: [] for source_id in required_source_ids}
    required = set(required_source_ids)
    for pool in assignment_pools.pools:
        seen_in_beat: set[str] = set()
        for candidate in pool.candidates:
            if candidate.source_id not in required:
                continue
            raw_start, raw_end = _candidate_raw_bounds(candidate, policy)
            safe_duration = min(
                max(
                    0.0,
                    raw_end - raw_start
                    - 2.0 * policy.transition_buffer_seconds,
                ),
                policy.maximum_clip_duration,
            )
            if safe_duration < policy.minimum_clip_duration - 1e-6:
                continue
            safe_counts[candidate.source_id] += 1
            seen_in_beat.add(candidate.source_id)
        for source_id in sorted(seen_in_beat):
            beat_ids[source_id].append(pool.beat_id)
    return safe_counts, beat_ids


def _build_required_source_assignment_report(
    *,
    corpus: MultiSourceCorpus,
    assignment_pools: BeatCandidatePoolSet,
    policy: ProductionAssignmentPolicy,
    required_source_ids: Sequence[str],
    used_source_ids: Sequence[str] = (),
    phase: str,
    unassignable_source_ids: Sequence[str] = (),
    reason_by_source: Mapping[str, str] | None = None,
) -> dict[str, Any]:
    required = normalize_required_source_ids(required_source_ids)
    used = tuple(sorted(set(str(value) for value in used_source_ids)))
    unassignable = tuple(sorted(set(str(value) for value in unassignable_source_ids)))
    safe_counts, beat_ids = _required_source_candidate_details(
        assignment_pools,
        required,
        policy,
    )
    payload: dict[str, Any] = {
        "schema_version": "1.0.0",
        "project_id": corpus.project_id,
        "error_code": "required_source_unassignable" if unassignable else None,
        "phase": phase,
        "gate_passed": not unassignable,
        "required_source_ids": list(required),
        "used_source_ids": list(used),
        "covered_required_source_ids": sorted(set(required).intersection(used)),
        "unassignable_source_ids": list(unassignable),
        "reason_by_source": {
            source_id: str((reason_by_source or {}).get(source_id) or "")
            for source_id in unassignable
        },
        "safe_accepted_candidate_count_by_source": {
            source_id: safe_counts[source_id] for source_id in required
        },
        "candidate_beat_ids_by_source": {
            source_id: beat_ids[source_id] for source_id in required
        },
        "minimum_clip_duration": policy.minimum_clip_duration,
        "maximum_clip_duration": policy.maximum_clip_duration,
        "transition_buffer_seconds": policy.transition_buffer_seconds,
        "constraint_applied": bool(required),
    }
    payload["fingerprint"] = fingerprint(payload)
    return payload


def validate_required_source_assignment(
    assignment: MultiSourceAssignmentPlan,
    required_source_ids: Sequence[str] | None,
    *,
    corpus: MultiSourceCorpus,
    assignment_pools: BeatCandidatePoolSet,
    policy: ProductionAssignmentPolicy,
    phase: str = "assignment_result",
) -> dict[str, Any]:
    """Fail closed when a completed assignment omits an explicit required source."""

    required = normalize_required_source_ids(required_source_ids)
    used = tuple(
        sorted(
            {
                item.source_id
                for beat_assignment in assignment.assignments
                for item in beat_assignment.items
            }
        )
    )
    missing = tuple(sorted(set(required).difference(used)))
    report = _build_required_source_assignment_report(
        corpus=corpus,
        assignment_pools=assignment_pools,
        policy=policy,
        required_source_ids=required,
        used_source_ids=used,
        phase=phase,
        unassignable_source_ids=missing,
        reason_by_source={
            source_id: "global_assignment_did_not_select_safe_candidate"
            for source_id in missing
        },
    )
    if missing:
        raise RequiredSourceUnassignableError(report)
    return report


def _validate_required_source_candidate_preflight(
    required_source_ids: Sequence[str] | None,
    *,
    corpus: MultiSourceCorpus,
    assignment_pools: BeatCandidatePoolSet,
    policy: ProductionAssignmentPolicy,
) -> tuple[str, ...]:
    required = normalize_required_source_ids(required_source_ids)
    if not required:
        return required
    available = {source.source_id for source in corpus.registry.sources}
    safe_counts, _ = _required_source_candidate_details(
        assignment_pools,
        required,
        policy,
    )
    unassignable = tuple(
        source_id
        for source_id in required
        if source_id not in available or safe_counts[source_id] <= 0
    )
    if not unassignable:
        return required
    reasons = {
        source_id: (
            "required_source_outside_current_corpus"
            if source_id not in available
            else "no_safe_accepted_routed_candidate"
        )
        for source_id in unassignable
    }
    report = _build_required_source_assignment_report(
        corpus=corpus,
        assignment_pools=assignment_pools,
        policy=policy,
        required_source_ids=required,
        phase="assignment_preflight",
        unassignable_source_ids=unassignable,
        reason_by_source=reasons,
    )
    raise RequiredSourceUnassignableError(report)


def _global_unique_shot_scarcity_report(
    capacity_report: Mapping[str, Any],
) -> dict[str, Any] | None:
    """Prove cross-beat duration scarcity in shared accepted source windows.

    The ordinary O(B*K) report intentionally counts a shared qualified shot once
    for every beat.  Disjoint reuse is legal, but it cannot create more source
    time than the shot contains.  Connected
    components whose combined target exceeds the union of their unique accepted
    window capacities are therefore independently proven infeasible and can be
    handed back to the semantic planner without repeating any source interval.
    """

    original_rows = [
        dict(value) for value in capacity_report.get("beat_capacities", ())
        if isinstance(value, Mapping)
    ]
    beat_shots: dict[str, set[str]] = {}
    shot_capacity: dict[str, float] = {}
    row_by_id: dict[str, dict[str, Any]] = {}
    for row in original_rows:
        beat_id = str(row.get("beat_id") or "")
        row_by_id[beat_id] = row
        shots: set[str] = set()
        for evidence in row.get("accepted_evidence", ()):
            if not isinstance(evidence, Mapping):
                continue
            shot_id = str(evidence.get("qualified_shot_id") or "")
            if not shot_id:
                continue
            shots.add(shot_id)
            shot_capacity[shot_id] = max(
                shot_capacity.get(shot_id, 0.0),
                float(evidence.get("safe_duration") or 0.0),
            )
        beat_shots[beat_id] = shots

    remaining = {beat_id for beat_id, shots in beat_shots.items() if shots}
    scarcity_components: list[tuple[set[str], set[str], float, float]] = []
    while remaining:
        seed = min(remaining)
        component_beats = {seed}
        component_shots = set(beat_shots[seed])
        changed = True
        while changed:
            changed = False
            for beat_id in sorted(remaining.difference(component_beats)):
                if beat_shots[beat_id].intersection(component_shots):
                    component_beats.add(beat_id)
                    component_shots.update(beat_shots[beat_id])
                    changed = True
        remaining.difference_update(component_beats)
        if len(component_beats) < 2:
            continue
        combined_target = sum(
            float(row_by_id[beat_id]["target_duration"])
            for beat_id in component_beats
        )
        combined_capacity = sum(
            shot_capacity[shot_id] for shot_id in component_shots
        )
        effective_capacity = combined_capacity
        if effective_capacity + 1e-6 < combined_target:
            scarcity_components.append(
                (
                    component_beats,
                    component_shots,
                    combined_target,
                    effective_capacity,
                )
            )
    if not scarcity_components:
        return None

    rows = [dict(value) for value in original_rows]
    infeasible_ids: set[str] = set()
    for component_beats, _component_shots, combined_target, combined_capacity in (
        scarcity_components
    ):
        coverage_ratio = max(0.0, min(1.0, combined_capacity / combined_target))
        infeasible_ids.update(component_beats)
        for row in rows:
            if str(row.get("beat_id") or "") not in component_beats:
                continue
            target = float(row["target_duration"])
            eligible = round(target * coverage_ratio, 6)
            row["eligible_capacity"] = eligible
            row["shortfall"] = round(max(0.0, target - eligible), 6)

    payload = {
        key: value for key, value in capacity_report.items() if key != "fingerprint"
    }
    payload["beat_capacities"] = rows
    payload["infeasible_beat_ids"] = [
        str(row["beat_id"])
        for row in rows
        if str(row["beat_id"]) in infeasible_ids
    ]
    payload["complexity"] = (
        "global_unique_shot_scarcity connected-components O(beat_count * accepted_top_k); "
        "accepted_top_k <= 20"
    )
    payload["fingerprint"] = fingerprint(payload)
    return payload


def _global_assignment_residual_capacity_report(
    capacity_report: Mapping[str, Any],
    *,
    beat_id: str,
    selected_duration: float,
    uncovered_duration: float,
    conflicting_qualified_shot_ids: Sequence[str] = (),
) -> dict[str, Any]:
    """Attach a truthful global-allocation residual to the capacity contract.

    The optimistic O(B*K) audit deliberately ignores cross-beat ownership and
    source-interval conflicts.  When the exact allocator cannot return a plan
    and the bounded deterministic fallback subsequently exhausts every accepted
    candidate for one beat, that residual is real production evidence: the
    current globally disjoint source-time allocation covered ``selected_duration`` and left
    ``uncovered_duration`` unassignable without relaxing a gate.  Preserve the
    complete original report while replacing only the failed row's effective
    capacity so orchestration can deepen that beat and, once Top-K is exhausted,
    perform a local evidence-capacity revision.
    """

    rows = [
        dict(value)
        for value in capacity_report.get("beat_capacities", ())
        if isinstance(value, Mapping)
    ]
    failed_row = next(
        (value for value in rows if str(value.get("beat_id") or "") == beat_id),
        None,
    )
    if failed_row is None:
        raise ValueError(
            f"global assignment residual references unknown beat {beat_id}"
        )
    target_duration = float(failed_row["target_duration"])
    covered = round(
        max(0.0, min(target_duration, float(selected_duration))), 6
    )
    residual = round(target_duration - covered, 6)
    if abs(residual - float(uncovered_duration)) > 1e-5:
        raise ValueError(
            "global assignment residual does not match selected clip duration"
        )
    failed_row["optimistic_eligible_capacity"] = float(
        failed_row.get("eligible_capacity") or 0.0
    )
    failed_row["eligible_capacity"] = covered
    failed_row["shortfall"] = residual
    failed_row["global_assignment_selected_duration"] = round(
        float(selected_duration), 6
    )
    failed_row["globally_conflicting_qualified_shot_ids"] = sorted(
        {
            str(value)
            for value in conflicting_qualified_shot_ids
            if str(value).strip()
        }
    )

    payload = {
        key: value for key, value in capacity_report.items() if key != "fingerprint"
    }
    payload["beat_capacities"] = rows
    payload["infeasible_beat_ids"] = [beat_id]
    payload["complexity"] = (
        "global_unique_shot_scarcity assignment-residual after exact/fallback "
        "allocation; accepted_top_k <= 20"
    )
    payload["global_assignment_residual"] = {
        "beat_id": beat_id,
        "selected_duration": covered,
        "uncovered_duration": residual,
        "globally_conflicting_qualified_shot_ids": list(
            failed_row["globally_conflicting_qualified_shot_ids"]
        ),
        "acceptance_gates_changed": False,
        "duplicate_policy_changed": False,
    }
    payload["fingerprint"] = fingerprint(payload)
    return payload


def _proven_global_assignment_conflict_report(
    capacity_report: Mapping[str, Any],
    *,
    beats: NarrativeBeatDocument,
    routing: BeatSourceRoutingPlan,
    records: Sequence[Mapping[str, Any]],
    member_ids_by_record: Sequence[set[str]],
    durations: Mapping[str, float],
    policy: ProductionAssignmentPolicy,
    constraint_matrix: Any,
    row_lower: Any,
    row_upper: Any,
    lower_bounds: Any,
    upper_bounds: Any,
    integrality: Any,
    coverage_constraint_rows: Mapping[str, int],
    distinct_source_constraint_rows: Mapping[str, int],
    optimize: Any,
    sparse: Any,
    np: Any,
    solver_message: str,
    confirmation_solver_status: int,
    confirmation_solver_message: str,
) -> dict[str, Any] | None:
    """Turn a solver proof into a bounded, material-repairable conflict report.

    HiGHS does not expose an IIS through :func:`scipy.optimize.milp`.  A second
    feasibility model therefore adds one binary relaxation per narration beat
    and minimizes the number of beats removed from the exact assignment
    contract.  The original ownership, source-time, clip-floor, route, and
    required-source rows remain unchanged.  A successful solution is a minimum
    correction set: adding independent accepted footage for any relaxed beat
    can change the conflict graph without guessing from the deterministic
    fallback's last uncovered beat.

    This diagnostic is deliberately unavailable for time limits, solver errors,
    or a merely feasible relaxation incumbent.  Acquisition is authorized only
    after the unchanged exact model reports ``status=2`` twice, the correction
    set is proven optimal, and a synthetic independent-footage extension returns
    a validated feasible witness without changing any existing hard constraint.
    """

    ordered_beat_ids = tuple(beat.beat_id for beat in beats.beats)
    if not ordered_beat_ids or set(coverage_constraint_rows) != set(
        ordered_beat_ids
    ):
        return None

    original_variable_count = int(constraint_matrix.shape[1])
    relaxation_offset = original_variable_count
    relaxation_count = len(ordered_beat_ids)
    extra_columns = sparse.csr_matrix(
        (int(constraint_matrix.shape[0]), relaxation_count), dtype=float
    )
    augmented_matrix = sparse.hstack(
        (constraint_matrix, extra_columns), format="lil"
    )
    total_target = max(
        1e-6, sum(float(durations[beat_id]) for beat_id in ordered_beat_ids)
    )
    objective = np.zeros(original_variable_count + relaxation_count, dtype=float)
    augmented_lower_bounds = np.concatenate(
        (lower_bounds, np.zeros(relaxation_count, dtype=float))
    )
    augmented_upper_bounds = np.concatenate(
        (upper_bounds, np.ones(relaxation_count, dtype=float))
    )
    augmented_integrality = np.concatenate(
        (integrality, np.ones(relaxation_count, dtype=int))
    )
    for position, beat_id in enumerate(ordered_beat_ids):
        variable = relaxation_offset + position
        target = float(durations[beat_id])
        augmented_matrix[int(coverage_constraint_rows[beat_id]), variable] = target
        distinct_row = distinct_source_constraint_rows.get(beat_id)
        if distinct_row is not None:
            augmented_matrix[int(distinct_row), variable] = float(
                routing.require_route(beat_id).minimum_distinct_source_count
            )
        # Cardinality dominates.  The bounded secondary term makes the chosen
        # correction deterministic and favors the smaller footage obligation.
        objective[variable] = (
            1.0 + 0.001 * target / total_target + 0.000001 * position
        )

    augmented_matrix = augmented_matrix.tocsr()
    correction = optimize.milp(
        c=objective,
        integrality=augmented_integrality,
        bounds=optimize.Bounds(
            augmented_lower_bounds, augmented_upper_bounds
        ),
        constraints=optimize.LinearConstraint(
            augmented_matrix, row_lower, row_upper
        ),
        options={"time_limit": 15.0, "mip_rel_gap": 0.0, "presolve": True},
    )
    solution = _validated_milp_incumbent(
        correction.x,
        lower_bounds=augmented_lower_bounds,
        upper_bounds=augmented_upper_bounds,
        integrality=augmented_integrality,
        constraint_matrix=augmented_matrix,
        row_lower=row_lower,
        row_upper=row_upper,
    )
    if int(correction.status) != 0 or not bool(correction.success) or solution is None:
        return None
    relaxed_beat_ids = tuple(
        beat_id
        for position, beat_id in enumerate(ordered_beat_ids)
        if float(solution[relaxation_offset + position]) >= 0.5
    )
    if not relaxed_beat_ids:
        return None

    # A minimum correction set is only a candidate repair target: removing a
    # complete beat does not prove how much new footage would restore it.  Add
    # one synthetic, independent source per relaxed beat, with enough unique
    # legal clips to cover that beat, and solve the *original* exact model plus
    # only those new-source variables.  All original route/source/ownership/time
    # rows, including request-level required-source rows, remain byte-for-byte
    # unchanged.  A validated incumbent is therefore a constructive proof that
    # footage-only supplementation can repair this exact contention shape.
    synthetic_specs: dict[str, dict[str, Any]] = {}
    synthetic_variable_count = 0
    for beat_id in relaxed_beat_ids:
        target = float(durations[beat_id])
        clip_count = max(1, int(math.ceil(target / policy.maximum_clip_duration)))
        spec = {
            "selected_variables": [],
            "duration_variables": [],
            "source_usage_variable": None,
        }
        for _ in range(clip_count):
            selected_variable = original_variable_count + synthetic_variable_count
            duration_variable = selected_variable + 1
            synthetic_variable_count += 2
            spec["selected_variables"].append(selected_variable)
            spec["duration_variables"].append(duration_variable)
        if beat_id in distinct_source_constraint_rows:
            spec["source_usage_variable"] = (
                original_variable_count + synthetic_variable_count
            )
            synthetic_variable_count += 1
        synthetic_specs[beat_id] = spec

    witness_matrix = sparse.hstack(
        (
            constraint_matrix,
            sparse.csr_matrix(
                (int(constraint_matrix.shape[0]), synthetic_variable_count),
                dtype=float,
            ),
        ),
        format="lil",
    )
    witness_lower = np.concatenate(
        (lower_bounds, np.zeros(synthetic_variable_count, dtype=float))
    )
    witness_upper = np.concatenate(
        (upper_bounds, np.zeros(synthetic_variable_count, dtype=float))
    )
    witness_integrality = np.concatenate(
        (integrality, np.zeros(synthetic_variable_count, dtype=int))
    )
    extra_rows: list[dict[int, float]] = []
    extra_row_lower: list[float] = []
    extra_row_upper: list[float] = []

    def add_witness_constraint(
        coefficients: dict[int, float], lower: float, upper: float
    ) -> None:
        extra_rows.append(coefficients)
        extra_row_lower.append(lower)
        extra_row_upper.append(upper)

    for beat_id, spec in synthetic_specs.items():
        coverage_row = int(coverage_constraint_rows[beat_id])
        for selected_variable, duration_variable in zip(
            spec["selected_variables"], spec["duration_variables"]
        ):
            witness_matrix[coverage_row, duration_variable] = 1.0
            witness_upper[selected_variable] = 1.0
            witness_integrality[selected_variable] = 1
            witness_upper[duration_variable] = float(policy.maximum_clip_duration)
            add_witness_constraint(
                {
                    duration_variable: 1.0,
                    selected_variable: -float(policy.maximum_clip_duration),
                },
                -np.inf,
                0.0,
            )
            add_witness_constraint(
                {
                    selected_variable: float(policy.minimum_clip_duration),
                    duration_variable: -1.0,
                },
                -np.inf,
                0.0,
            )
        usage_variable = spec["source_usage_variable"]
        if usage_variable is not None:
            witness_upper[usage_variable] = 1.0
            witness_integrality[usage_variable] = 1
            witness_matrix[
                int(distinct_source_constraint_rows[beat_id]), usage_variable
            ] = 1.0
            for selected_variable in spec["selected_variables"]:
                add_witness_constraint(
                    {selected_variable: 1.0, usage_variable: -1.0},
                    -np.inf,
                    0.0,
                )
            add_witness_constraint(
                {
                    usage_variable: 1.0,
                    **{
                        selected_variable: -1.0
                        for selected_variable in spec["selected_variables"]
                    },
                },
                -np.inf,
                0.0,
            )

    if extra_rows:
        appended = sparse.lil_matrix(
            (
                len(extra_rows),
                original_variable_count + synthetic_variable_count,
            ),
            dtype=float,
        )
        for row_index, coefficients in enumerate(extra_rows):
            for variable, coefficient in coefficients.items():
                appended[row_index, variable] = coefficient
        witness_matrix = sparse.vstack(
            (witness_matrix.tocsr(), appended.tocsr()), format="csr"
        )
    else:
        witness_matrix = witness_matrix.tocsr()
    witness_row_lower = np.concatenate(
        (row_lower, np.asarray(extra_row_lower, dtype=float))
    )
    witness_row_upper = np.concatenate(
        (row_upper, np.asarray(extra_row_upper, dtype=float))
    )
    witness_result = optimize.milp(
        c=np.zeros(original_variable_count + synthetic_variable_count, dtype=float),
        integrality=witness_integrality,
        bounds=optimize.Bounds(witness_lower, witness_upper),
        constraints=optimize.LinearConstraint(
            witness_matrix, witness_row_lower, witness_row_upper
        ),
        options={"time_limit": 15.0, "mip_rel_gap": 1.0, "presolve": True},
    )
    witness_solution = _validated_milp_incumbent(
        witness_result.x,
        lower_bounds=witness_lower,
        upper_bounds=witness_upper,
        integrality=witness_integrality,
        constraint_matrix=witness_matrix,
        row_lower=witness_row_lower,
        row_upper=witness_row_upper,
    )
    if witness_solution is None:
        return None
    synthetic_requirements: dict[str, dict[str, Any]] = {}
    for beat_id, spec in synthetic_specs.items():
        selected_count = sum(
            float(witness_solution[variable]) >= 0.5
            for variable in spec["selected_variables"]
        )
        allocated_duration = sum(
            float(witness_solution[variable])
            for variable in spec["duration_variables"]
        )
        if (
            selected_count < 1
            or allocated_duration < policy.minimum_clip_duration - 1e-5
        ):
            return None
        synthetic_requirements[beat_id] = {
            "required_new_unique_shot_count": int(selected_count),
            "witness_new_accepted_duration_seconds": round(
                allocated_duration, 6
            ),
            "synthetic_source_count": 1,
        }

    selected_owners_by_shot: dict[str, set[str]] = {}
    selected_records: list[tuple[int, Mapping[str, Any]]] = []
    for index, record in enumerate(records):
        if float(solution[3 * index]) < 0.5:
            continue
        if float(solution[3 * index + 1]) < policy.minimum_clip_duration - 1e-5:
            continue
        selected_records.append((index, record))
        beat_id = str(record["beat_id"])
        for qualified_shot_id in member_ids_by_record[index]:
            selected_owners_by_shot.setdefault(qualified_shot_id, set()).add(
                beat_id
            )

    record_indices_by_beat: dict[str, list[int]] = {
        beat_id: [] for beat_id in ordered_beat_ids
    }
    for index, record in enumerate(records):
        record_indices_by_beat[str(record["beat_id"])].append(index)

    conflict_groups: list[dict[str, Any]] = []
    for beat_id in relaxed_beat_ids:
        target_indices = record_indices_by_beat.get(beat_id, [])
        target_shot_ids = {
            shot_id
            for index in target_indices
            for shot_id in member_ids_by_record[index]
        }
        conflicting_shot_ids = {
            shot_id
            for shot_id in target_shot_ids
            if selected_owners_by_shot.get(shot_id, set()).difference({beat_id})
        }
        partner_beat_ids = {
            owner
            for shot_id in conflicting_shot_ids
            for owner in selected_owners_by_shot.get(shot_id, set())
            if owner != beat_id
        }
        conflicting_source_ids: set[str] = set()
        for target_index in target_indices:
            target_run = records[target_index]["run"]
            for _, selected_record in selected_records:
                owner_id = str(selected_record["beat_id"])
                if owner_id == beat_id:
                    continue
                selected_run = selected_record["run"]
                if target_run.source_id != selected_run.source_id:
                    continue
                if (
                    min(target_run.safe_end, selected_run.safe_end)
                    - max(target_run.safe_start, selected_run.safe_start)
                    > 1e-6
                ):
                    partner_beat_ids.add(owner_id)
                    conflicting_source_ids.add(str(target_run.source_id))
        for shot_id in conflicting_shot_ids:
            for index in target_indices:
                if shot_id in member_ids_by_record[index]:
                    conflicting_source_ids.add(
                        str(records[index]["run"].source_id)
                    )
        conflict_groups.append(
            {
                "relief_target_beat_id": beat_id,
                "beat_ids": [beat_id, *sorted(partner_beat_ids)],
                "qualified_shot_ids": sorted(conflicting_shot_ids),
                "source_ids": sorted(conflicting_source_ids),
                **synthetic_requirements[beat_id],
                "reason": (
                    "minimum correction set under immutable qualified-shot ownership "
                    "and disjoint source-time constraints"
                ),
            }
        )

    payload = {
        key: value for key, value in capacity_report.items() if key != "fingerprint"
    }
    payload["infeasible_beat_ids"] = list(relaxed_beat_ids)
    payload["complexity"] = (
        "global_assignment_contention minimum-correction-set MILP after "
        "solver-proven infeasibility"
    )
    payload["global_assignment_conflict"] = {
        "diagnosis_kind": "minimum_beat_relaxation_feasibility",
        "original_solver_status": 2,
        "original_solver_message": solver_message,
        "confirmation_solver_status": confirmation_solver_status,
        "confirmation_solver_message": confirmation_solver_message,
        "same_exact_model_confirmed_infeasible": True,
        "correction_solver_status": int(correction.status),
        "correction_optimal": True,
        "minimum_relaxed_beat_count": len(relaxed_beat_ids),
        "relief_target_beat_ids": list(relaxed_beat_ids),
        "conflict_groups": conflict_groups,
        "acceptance_gates_changed": False,
        "duplicate_policy_changed": False,
        "script_changed": False,
        "synthetic_material_witness_status": int(witness_result.status),
        "synthetic_material_witness_validated": True,
        "existing_coefficients_rhs_bounds_unchanged": True,
        "synthetic_route_extension_applied": True,
        "material_repair_authorized": True,
    }
    payload["fingerprint"] = fingerprint(payload)
    return payload


def build_production_assignment_plan(
    beats: NarrativeBeatDocument,
    routing: BeatSourceRoutingPlan,
    production_pools: ProductionBeatCandidatePoolSet,
    assignment_pools: BeatCandidatePoolSet,
    corpus: MultiSourceCorpus,
    *,
    narration_duration: float,
    narration_fingerprint: str,
    narration_beat_durations: Mapping[str, float] | None = None,
    narration_boundary_audit: Sequence[Mapping[str, Any]] | None = None,
    policy: ProductionAssignmentPolicy | None = None,
    required_source_ids: Sequence[str] | None = None,
) -> tuple[MultiSourceAssignmentPlan, dict[str, object]]:
    active = policy or ProductionAssignmentPolicy()
    active.validate()
    production_pools.validate_context(beats, routing, corpus)
    assignment_pools.validate_context(
        beats,
        routing,
        corpus,
        expected_retrieval_config_fingerprint=production_pools.production_backend_fingerprint,
    )
    required_sources = _validate_required_source_candidate_preflight(
        required_source_ids,
        corpus=corpus,
        assignment_pools=assignment_pools,
        policy=active,
    )
    durations = allocate_external_narration_beat_durations(
        beats,
        narration_duration,
        minimum_duration=active.minimum_clip_duration,
        measured_durations=narration_beat_durations,
    )
    duration_strategy = (
        MEASURED_NARRATION_BEAT_DURATION_STRATEGY
        if narration_beat_durations is not None
        else EXTERNAL_NARRATION_BEAT_DURATION_STRATEGY
    )
    capacity_report = build_production_evidence_capacity_report(
        beats,
        routing,
        production_pools,
        corpus,
        narration_duration=narration_duration,
        narration_fingerprint=narration_fingerprint,
        narration_beat_durations=narration_beat_durations,
        policy=active,
    )
    silence_redistribution_audit: dict[str, Any] | None = None
    if (
        capacity_report["infeasible_beat_ids"]
        and narration_beat_durations is not None
        and narration_boundary_audit is not None
    ):
        capacities = {
            str(row["beat_id"]): float(row["eligible_capacity"])
            for row in capacity_report["beat_capacities"]
        }
        redistributed = _redistribute_measured_silence_boundaries(
            [beat.beat_id for beat in beats.beats],
            narration_beat_durations,
            narration_boundary_audit,
            capacities,
            narration_duration=narration_duration,
            minimum_duration=active.minimum_clip_duration,
        )
        if redistributed is not None:
            adjusted_durations, redistribution_audit = redistributed
            adjusted_report = build_production_evidence_capacity_report(
                beats,
                routing,
                production_pools,
                corpus,
                narration_duration=narration_duration,
                narration_fingerprint=narration_fingerprint,
                narration_beat_durations=adjusted_durations,
                policy=active,
            )
            if not adjusted_report["infeasible_beat_ids"]:
                durations = adjusted_durations
                capacity_report = adjusted_report
                silence_redistribution_audit = redistribution_audit
    if capacity_report["infeasible_beat_ids"]:
        raise ProductionAssignmentCapacityError(capacity_report)
    exact = _build_global_milp_assignment(
        beats,
        routing,
        production_pools,
        assignment_pools,
        corpus,
        durations=durations,
        duration_strategy=duration_strategy,
        narration_fingerprint=narration_fingerprint,
        policy=active,
        required_source_ids=required_sources,
        capacity_report=capacity_report,
    )
    if exact is not None:
        exact_plan, exact_audit = exact
        exact_audit["required_source_assignment"] = (
            validate_required_source_assignment(
                exact_plan,
                required_sources,
                corpus=corpus,
                assignment_pools=assignment_pools,
                policy=active,
            )
        )
        exact_audit["silence_boundary_redistribution"] = (
            silence_redistribution_audit
        )
        return exact_plan, exact_audit
    scarcity_report = _global_unique_shot_scarcity_report(capacity_report)
    if scarcity_report is not None:
        raise ProductionAssignmentCapacityError(scarcity_report)
    capacity_by_beat = {
        str(row["beat_id"]): row for row in capacity_report["beat_capacities"]
    }
    beat_positions = {
        beat.beat_id: index for index, beat in enumerate(beats.beats)
    }
    source_group_by_beat = _source_cardinality_group_by_beat(routing)
    selected_group_sources = {
        group.group_id: set() for group in routing.source_cardinality_groups
    }
    # Reserve scarce, hard-routed evidence before flexible beats consume it.
    # This is a deterministic polynomial heuristic, not combinatorial search:
    # sorting is O(B log B), followed by the existing bounded candidate/interval
    # scan.  Artifact order is restored to narrative order below.
    allocation_order = sorted(
        beats.beats,
        key=lambda beat: (
            1 if routing.require_route(beat.beat_id).routing_mode == "multi_source" else 0,
            round(
                (
                    float(capacity_by_beat[beat.beat_id]["eligible_capacity"])
                    - float(capacity_by_beat[beat.beat_id]["target_duration"])
                )
                / max(float(capacity_by_beat[beat.beat_id]["target_duration"]), 1e-6),
                9,
            ),
            int(capacity_by_beat[beat.beat_id]["accepted_candidate_count"]),
            beat_positions[beat.beat_id],
        ),
    )
    allocation_priority = {
        beat.beat_id: index for index, beat in enumerate(allocation_order, start=1)
    }
    used: dict[str, list[tuple[float, float]]] = {
        source.source_id: [] for source in corpus.registry.sources
    }
    qualified_shot_owners: dict[str, str] = {}
    sources_used: set[str] = set()
    assignments_by_beat: dict[str, MultiSourceBeatAssignment] = {}
    audit_by_beat: dict[str, dict[str, object]] = {}
    item_number = 1
    for beat in allocation_order:
        route = routing.require_route(beat.beat_id)
        source_group = source_group_by_beat.get(beat.beat_id)
        group_sources = (
            selected_group_sources[source_group.group_id]
            if source_group is not None
            else set()
        )
        group_still_needs_sources = bool(
            source_group is not None
            and len(group_sources) < source_group.minimum_distinct_source_count
        )
        pool = assignment_pools.require_pool(beat.beat_id)
        production_pool = production_pools.require_pool(beat.beat_id)
        candidate_runs = _accepted_candidate_runs(pool.candidates, active)
        if active.unique_qualified_shot_required:
            candidate_runs = _accepted_candidate_subruns(
                candidate_runs,
                active,
            )
        runs = sorted(
            candidate_runs,
            key=lambda value: (
                0
                if (
                    value.source_id in required_sources
                    and value.source_id not in sources_used
                )
                else 1,
                0
                if (
                    group_still_needs_sources
                    and value.source_id not in group_sources
                )
                else 1,
                -value.score,
                value.rank,
                0 if (
                    active.prefer_source_diversity
                    and route.routing_mode == "multi_source"
                    and value.source_id not in sources_used
                ) else 1,
                value.source_id,
                value.safe_start,
                _run_tie_break_id(value, active.visual_profile),
            ),
        )
        remaining = durations[beat.beat_id]
        items: list[MultiSourceAssignmentItem] = []
        reasons: list[str] = []
        selected_run_count = 0
        selected_beat_sources: set[str] = set()
        for run_index, run in enumerate(runs):
            if (
                remaining <= 1e-6
                and len(selected_beat_sources)
                >= route.minimum_distinct_source_count
            ):
                break
            safe_start, safe_end = run.safe_start, run.safe_end
            if safe_end - safe_start < active.minimum_clip_duration - 1e-6:
                continue
            blocked_intervals = list(used[run.source_id])
            if active.unique_qualified_shot_required:
                blocked_intervals.extend(
                    _owned_run_intervals(
                        run,
                        qualified_shot_owners=qualified_shot_owners,
                    )
                )
            for free_start, free_end in _free_intervals(
                safe_start, safe_end, blocked_intervals
            ):
                free_duration = free_end - free_start
                if free_duration < active.minimum_clip_duration - 1e-6:
                    continue
                candidate_capacity = min(free_duration, active.maximum_clip_duration)
                missing_before = max(
                    0,
                    route.minimum_distinct_source_count
                    - len(selected_beat_sources),
                )
                source_is_new = run.source_id not in selected_beat_sources
                missing_after = max(
                    0,
                    missing_before - (1 if source_is_new else 0),
                )
                # Do not spend the duration needed to give every still-missing
                # distinct source one legal minimum-duration clip.
                reserving_capacity = (
                    remaining
                    - missing_after * active.minimum_clip_duration
                )
                candidate_capacity = min(
                    candidate_capacity, reserving_capacity
                )
                if candidate_capacity < active.minimum_clip_duration - 1e-6:
                    continue
                future_capacities = _future_run_capacities(
                    runs[run_index + 1 :],
                    used,
                    active,
                    beat_id=beat.beat_id,
                    qualified_shot_owners=qualified_shot_owners,
                )
                allocated = _largest_feasible_current_allocation(
                    remaining,
                    candidate_capacity,
                    future_capacities,
                    active.minimum_clip_duration,
                )
                if allocated is None:
                    continue
                full_safe_shot = (
                    abs(free_start - safe_start) <= 1e-6
                    and abs(free_end - safe_end) <= 1e-6
                    and free_duration <= active.maximum_clip_duration + 1e-6
                    and abs(allocated - free_duration) <= 1e-6
                )
                if allocated < active.minimum_clip_duration - 1e-6:
                    continue
                if allocated < free_duration - 1e-6:
                    center = (free_start + free_end) / 2.0
                    clip_start = max(free_start, center - allocated / 2.0)
                    clip_start = min(clip_start, free_end - allocated)
                else:
                    clip_start = free_start
                clip_start = round(clip_start, 6)
                clip_end = round(clip_start + allocated, 6)
                allocated = round(clip_end - clip_start, 6)
                pieces = _split_run_interval(
                    run, clip_start, clip_end, active
                )
                if active.unique_qualified_shot_required and any(
                    candidate.qualified_shot_id in qualified_shot_owners
                    for candidate, _, _ in pieces
                ):
                    continue
                for candidate, piece_start, piece_end in pieces:
                    rounded_start = round(piece_start, 6)
                    rounded_end = round(piece_end, 6)
                    items.append(
                        MultiSourceAssignmentItem(
                            assignment_id=f"assignment_{item_number:04d}",
                            beat_id=beat.beat_id,
                            source_id=candidate.source_id,
                            qualified_shot_id=candidate.qualified_shot_id,
                            shot_id=candidate.shot_id,
                            source_start=rounded_start,
                            source_end=rounded_end,
                            assigned_duration=round(
                                rounded_end - rounded_start, 6
                            ),
                            candidate_rank=candidate.rank,
                            candidate_score=candidate.score,
                        )
                    )
                    item_number += 1
                used[run.source_id].append((clip_start, clip_end))
                used[run.source_id].sort()
                if active.unique_qualified_shot_required:
                    for candidate, _, _ in pieces:
                        qualified_shot_owners.setdefault(
                            candidate.qualified_shot_id,
                            beat.beat_id,
                        )
                sources_used.add(run.source_id)
                selected_beat_sources.add(run.source_id)
                if source_group is not None:
                    selected_group_sources[source_group.group_id].add(
                        run.source_id
                    )
                remaining = round(remaining - allocated, 6)
                selected_run_count += 1
                reasons.append(
                    "full continuous accepted run selected"
                    if full_safe_shot
                    else "highest eligible continuous accepted run with disjoint source time"
                )
                break
        if (
            remaining > 1e-6
            or len(selected_beat_sources)
            < route.minimum_distinct_source_count
        ):
            conflicting_ids = {
                candidate.qualified_shot_id
                for candidate in production_pool.accepted_candidates
                if (
                    active.unique_qualified_shot_required
                    and candidate.qualified_shot_id in qualified_shot_owners
                )
                or any(
                    min(
                        raw_end - active.transition_buffer_seconds,
                        used_end,
                    )
                    - max(
                        raw_start + active.transition_buffer_seconds,
                        used_start,
                    )
                    > 1e-6
                    for raw_start, raw_end in (
                        _candidate_raw_bounds(candidate, active),
                    )
                    for used_start, used_end in used[candidate.source_id]
                )
            }
            residual_report = _global_assignment_residual_capacity_report(
                capacity_report,
                beat_id=beat.beat_id,
                selected_duration=sum(item.assigned_duration for item in items),
                uncovered_duration=max(
                    remaining,
                    (
                        route.minimum_distinct_source_count
                        - len(selected_beat_sources)
                    )
                    * active.minimum_clip_duration,
                ),
                conflicting_qualified_shot_ids=tuple(sorted(conflicting_ids)),
            )
            raise ProductionAssignmentCapacityError(residual_report)
        assignments_by_beat[beat.beat_id] = MultiSourceBeatAssignment(
            beat_id=beat.beat_id,
            target_duration=durations[beat.beat_id],
            items=tuple(items),
        )
        selected_distinct_source_ids = sorted(
            {item.source_id for item in items}
        )
        audit_by_beat[beat.beat_id] = {
            "beat_id": beat.beat_id,
            "target_duration": durations[beat.beat_id],
            "selected_duration": round(sum(item.assigned_duration for item in items), 6),
            "candidate_count": len(production_pool.accepted_candidates),
            "rejected_candidate_count": len(production_pool.rejected_candidates),
            "selected_candidate_ranks": [item.candidate_rank for item in items],
            "selected_source_ids": [item.source_id for item in items],
            "selection_reasons": reasons,
            "fallback_status": "none",
            "compound_coverage": len(selected_distinct_source_ids) > 1,
            "minimum_distinct_source_count": (
                route.minimum_distinct_source_count
            ),
            "selected_distinct_source_count": len(
                selected_distinct_source_ids
            ),
            "selected_distinct_source_ids": selected_distinct_source_ids,
            "distinct_source_coverage_passed": (
                len(selected_distinct_source_ids)
                >= route.minimum_distinct_source_count
            ),
            "allocation_priority": allocation_priority[beat.beat_id],
            "continuous_accepted_run_count": selected_run_count,
        }
    ordered_assignments: list[MultiSourceBeatAssignment] = []
    chronological_item_number = 1
    for beat in beats.beats:
        selected = assignments_by_beat[beat.beat_id]
        chronological_items: list[MultiSourceAssignmentItem] = []
        for item in selected.items:
            chronological_items.append(
                MultiSourceAssignmentItem(
                    assignment_id=f"assignment_{chronological_item_number:04d}",
                    beat_id=item.beat_id,
                    source_id=item.source_id,
                    qualified_shot_id=item.qualified_shot_id,
                    shot_id=item.shot_id,
                    source_start=item.source_start,
                    source_end=item.source_end,
                    assigned_duration=item.assigned_duration,
                    candidate_rank=item.candidate_rank,
                    candidate_score=item.candidate_score,
                )
            )
            chronological_item_number += 1
        ordered_assignments.append(
            MultiSourceBeatAssignment(
                beat_id=selected.beat_id,
                target_duration=selected.target_duration,
                items=tuple(chronological_items),
            )
        )
    assignments = tuple(ordered_assignments)
    audit_beats = [audit_by_beat[beat.beat_id] for beat in beats.beats]
    plan = MultiSourceAssignmentPlan(
        project_id=corpus.project_id,
        narrative_beats_fingerprint=narrative_beats_fingerprint(beats),
        corpus_fingerprint=corpus.fingerprint,
        routing_plan_fingerprint=routing.fingerprint,
        candidate_pool_fingerprint=assignment_pools.fingerprint,
        narration_fingerprint=narration_fingerprint,
        beat_duration_strategy=duration_strategy,
        minimum_clip_duration=active.minimum_clip_duration,
        assignments=assignments,
        prefer_source_diversity=active.prefer_source_diversity,
    )
    plan.validate_context(beats, routing, assignment_pools, corpus)
    repeated_qualified_shot_ids = reused_qualified_shot_ids(plan)
    if (
        active.unique_qualified_shot_required
        and repeated_qualified_shot_ids
    ):
        raise RuntimeError(
            "deterministic assignment violated qualified-shot ownership: "
            + ", ".join(repeated_qualified_shot_ids)
        )
    required_source_assignment = validate_required_source_assignment(
        plan,
        required_sources,
        corpus=corpus,
        assignment_pools=assignment_pools,
        policy=active,
    )
    audit = {
        "schema_version": "1.0.0",
        "assignment_fingerprint": plan.fingerprint,
        "production_candidate_pool_fingerprint": production_pools.fingerprint,
        "policy": active.to_dict(),
        "allocation_strategy": (
            "hard-route continuous accepted-run scarcity first; "
            + (
                "qualified-shot ownership is exclusive across beats; "
                if active.unique_qualified_shot_required
                else "disjoint qualified-shot reuse allowed; "
            )
            + "narrative artifact order restored"
        ),
        "allocation_complexity": (
            "O(B log B + B * accepted_top_k * used_intervals); accepted_top_k <= 20; "
            "source intervals are non-overlapping"
        ),
        "unique_qualified_shot_ownership": {
            "required": active.unique_qualified_shot_required,
            "owned_qualified_shot_count": len(qualified_shot_owners),
        },
        "allocation_order": [beat.beat_id for beat in allocation_order],
        "beats": audit_beats,
        "required_source_assignment": required_source_assignment,
        "source_cardinality_group_assignment": (
            _source_cardinality_group_assignment_audit(plan, routing)
        ),
        "silence_boundary_redistribution": silence_redistribution_audit,
    }
    return plan, audit


def _validated_milp_incumbent(
    values: Any,
    *,
    lower_bounds: Any,
    upper_bounds: Any,
    integrality: Any,
    constraint_matrix: Any,
    row_lower: Any,
    row_upper: Any,
    tolerance: float = 5e-5,
) -> Any | None:
    """Return a solver incumbent only after independently checking feasibility.

    SciPy reports ``success=False`` when HiGHS reaches a time limit, even when
    ``x`` contains a perfectly feasible incumbent.  Discarding that vector and
    switching to a one-pass greedy allocator manufactured evidence shortages.
    Keep the incumbent only when bounds, integrality, and every linear row pass
    an executor-owned check; otherwise fail closed and try feasibility recovery.
    """

    if values is None:
        return None
    try:
        import numpy as np

        incumbent = np.asarray(values, dtype=float)
        lower = np.asarray(lower_bounds, dtype=float)
        upper = np.asarray(upper_bounds, dtype=float)
        integer_flags = np.asarray(integrality, dtype=int)
        if incumbent.ndim != 1 or incumbent.shape != lower.shape:
            return None
        if upper.shape != incumbent.shape or integer_flags.shape != incumbent.shape:
            return None
        if not bool(np.all(np.isfinite(incumbent))):
            return None
        if bool(np.any(incumbent < lower - tolerance)) or bool(
            np.any(incumbent > upper + tolerance)
        ):
            return None
        integer_values = incumbent[integer_flags != 0]
        if integer_values.size and bool(
            np.any(np.abs(integer_values - np.rint(integer_values)) > tolerance)
        ):
            return None
        activity = np.asarray(constraint_matrix @ incumbent, dtype=float)
        lower_rows = np.asarray(row_lower, dtype=float)
        upper_rows = np.asarray(row_upper, dtype=float)
        if activity.shape != lower_rows.shape or activity.shape != upper_rows.shape:
            return None
        finite_lower = np.isfinite(lower_rows)
        finite_upper = np.isfinite(upper_rows)
        if bool(np.any(activity[finite_lower] < lower_rows[finite_lower] - tolerance)):
            return None
        if bool(np.any(activity[finite_upper] > upper_rows[finite_upper] + tolerance)):
            return None
    except (TypeError, ValueError):
        return None
    return incumbent


def _build_global_milp_assignment(
    beats: NarrativeBeatDocument,
    routing: BeatSourceRoutingPlan,
    production_pools: ProductionBeatCandidatePoolSet,
    assignment_pools: BeatCandidatePoolSet,
    corpus: MultiSourceCorpus,
    *,
    durations: dict[str, float],
    duration_strategy: str,
    narration_fingerprint: str,
    policy: ProductionAssignmentPolicy,
    required_source_ids: Sequence[str] = (),
    capacity_report: Mapping[str, Any] | None = None,
) -> tuple[MultiSourceAssignmentPlan, dict[str, object]] | None:
    """Solve accepted-run selection, duration, and non-overlapping source time.

    Each record is a boundary-touching run whose individual member shots already
    passed every production gate.  A selected record is one continuous clip;
    source-time order binaries keep clips disjoint.  When qualified-shot
    uniqueness is enabled, cross-beat record pairs that contain any common
    qualified shot are mutually exclusive.  Records within one beat remain free
    to split a continuous selection by candidate provenance.
    """

    try:
        import numpy as np
        from scipy import optimize, sparse
    except ImportError:
        return None

    pre_motion_profile = policy.visual_profile == PRE_MOTION_VISUAL_V1
    records: list[dict[str, Any]] = []
    for beat in beats.beats:
        pool = assignment_pools.require_pool(beat.beat_id)
        candidate_runs = _accepted_candidate_runs(pool.candidates, policy)
        if policy.unique_qualified_shot_required:
            candidate_runs = _accepted_candidate_subruns(
                candidate_runs,
                policy,
            )
        elif not pre_motion_profile:
            candidate_runs = _deduplicate_equivalent_beat_runs(candidate_runs)
        for run in candidate_runs:
            records.append(
                {
                    "beat_id": beat.beat_id,
                    "run": run,
                }
            )
    if not records:
        return None

    member_ids_by_record = [
        {
            str(candidate.qualified_shot_id)
            for candidate in record["run"].members
        }
        for record in records
    ]
    ownership_exclusive_record_pairs: set[tuple[int, int]] = set()
    if policy.unique_qualified_shot_required:
        for left_index, _left in enumerate(records):
            for right_index in range(left_index + 1, len(records)):
                if member_ids_by_record[left_index].intersection(
                    member_ids_by_record[right_index]
                ):
                    ownership_exclusive_record_pairs.add(
                        (left_index, right_index)
                    )

    all_conflict_pairs: list[tuple[int, int]] = []
    for left_index, left in enumerate(records):
        left_run = left["run"]
        for right_index in range(left_index + 1, len(records)):
            if (left_index, right_index) in ownership_exclusive_record_pairs:
                # Shot ownership already makes the pair mutually exclusive, so
                # an additional source-time order binary would be pure symmetry.
                continue
            right_run = records[right_index]["run"]
            if left_run.source_id != right_run.source_id:
                continue
            if (
                min(left_run.safe_end, right_run.safe_end)
                - max(left_run.safe_start, right_run.safe_start)
                > 1e-6
            ):
                all_conflict_pairs.append((left_index, right_index))

    # A common production shape is one accepted source window projected into
    # several beats.  Pairwise disjunctions make N interchangeable consumers
    # generate N*(N-1)/2 order binaries even though their only real contract is
    # that the sum of their durations fit in the same window.  For an exact
    # window that has no partially-overlapping neighbour, replace those
    # symmetric binaries with one packing constraint.  Reconstruction below
    # lays the selected records out deterministically inside the window.
    exact_window_packing_groups: list[tuple[int, ...]] = []
    packed_pair_keys: set[tuple[int, int]] = set()
    if not pre_motion_profile:
        exact_window_records: dict[tuple[str, float, float], list[int]] = {}
        for index, record in enumerate(records):
            run = record["run"]
            exact_window_records.setdefault(
                (
                    str(run.source_id),
                    round(float(run.safe_start), 6),
                    round(float(run.safe_end), 6),
                ),
                [],
            ).append(index)
        overlap_neighbours: dict[int, set[int]] = {
            index: set() for index in range(len(records))
        }
        for left_index, right_index in all_conflict_pairs:
            overlap_neighbours[left_index].add(right_index)
            overlap_neighbours[right_index].add(left_index)
        for indices in exact_window_records.values():
            if len(indices) < 2:
                continue
            member_set = set(indices)
            if any(
                overlap_neighbours[index].difference(member_set)
                for index in indices
            ):
                # A partially-overlapping external window makes relative placement
                # observable, so retain the exact pairwise model for this group.
                continue
            group = tuple(sorted(indices))
            exact_window_packing_groups.append(group)
            packed_pair_keys.update(
                (group[left], group[right])
                for left in range(len(group))
                for right in range(left + 1, len(group))
            )
    conflict_pairs = [
        pair for pair in all_conflict_pairs if pair not in packed_pair_keys
    ]

    record_variable_count = 3 * len(records)
    qualified_shot_ownership_keys = tuple(
        sorted(
            {
                (str(record["beat_id"]), qualified_shot_id)
                for index, record in enumerate(records)
                for qualified_shot_id in member_ids_by_record[index]
            }
        )
        if policy.unique_qualified_shot_required
        else ()
    )
    ownership_offset = record_variable_count + len(conflict_pairs)
    qualified_shot_ownership_variables = {
        key: ownership_offset + index
        for index, key in enumerate(qualified_shot_ownership_keys)
    }
    source_group_by_beat = _source_cardinality_group_by_beat(routing)
    source_usage_keys = tuple(
        sorted(
            {
                (beat.beat_id, source_id)
                for beat in beats.beats
                for source_id in routing.require_route(
                    beat.beat_id
                ).allowed_source_ids
                if (
                    routing.require_route(
                        beat.beat_id
                    ).minimum_distinct_source_count > 1
                    or beat.beat_id in source_group_by_beat
                )
            }
        )
    )
    source_usage_offset = ownership_offset + len(
        qualified_shot_ownership_keys
    )
    source_usage_variables = {
        key: source_usage_offset + index
        for index, key in enumerate(source_usage_keys)
    }
    group_source_usage_keys = tuple(
        (
            group.group_id,
            source_id,
        )
        for group in routing.source_cardinality_groups
        for source_id in sorted(
            {
                source_id
                for beat_id in group.beat_ids
                for source_id in routing.require_route(beat_id).allowed_source_ids
            }
        )
    )
    group_source_usage_offset = source_usage_offset + len(source_usage_keys)
    group_source_usage_variables = {
        key: group_source_usage_offset + index
        for index, key in enumerate(group_source_usage_keys)
    }
    variable_count = group_source_usage_offset + len(group_source_usage_keys)
    objective = np.zeros(variable_count, dtype=float)
    lower_bounds = np.zeros(variable_count, dtype=float)
    upper_bounds = np.zeros(variable_count, dtype=float)
    integrality = np.zeros(variable_count, dtype=int)
    for index, record in enumerate(records):
        selected = 3 * index
        allocated = selected + 1
        clip_start = selected + 2
        run = record["run"]
        objective[selected] = 0.01 + 0.00001 * float(run.rank)
        objective[allocated] = -float(run.score)
        upper_bounds[selected] = 1.0
        upper_bounds[allocated] = float(run.capacity)
        lower_bounds[clip_start] = float(run.safe_start)
        upper_bounds[clip_start] = float(run.safe_end)
        integrality[selected] = 1
    for pair_index in range(len(conflict_pairs)):
        order = record_variable_count + pair_index
        upper_bounds[order] = 1.0
        integrality[order] = 1
    for variable in qualified_shot_ownership_variables.values():
        upper_bounds[variable] = 1.0
        integrality[variable] = 1
    for variable in source_usage_variables.values():
        upper_bounds[variable] = 1.0
        integrality[variable] = 1
    for variable in group_source_usage_variables.values():
        upper_bounds[variable] = 1.0
        integrality[variable] = 1

    rows: list[dict[int, float]] = []
    row_lower: list[float] = []
    row_upper: list[float] = []

    def add_constraint(
        coefficients: dict[int, float],
        lower: float,
        upper: float,
    ) -> int:
        row_index = len(rows)
        rows.append(coefficients)
        row_lower.append(lower)
        row_upper.append(upper)
        return row_index

    coverage_constraint_rows: dict[str, int] = {}
    for beat in beats.beats:
        coefficients = {
            3 * index + 1: 1.0
            for index, record in enumerate(records)
            if record["beat_id"] == beat.beat_id
        }
        target = float(durations[beat.beat_id])
        coverage_constraint_rows[beat.beat_id] = add_constraint(
            coefficients, target, target
        )

    for (beat_id, qualified_shot_id), variable in (
        qualified_shot_ownership_variables.items()
    ):
        indices = [
            index
            for index, record in enumerate(records)
            if record["beat_id"] == beat_id
            and qualified_shot_id in member_ids_by_record[index]
        ]
        # y=1 exactly when this beat selects one sub-run containing the shot.
        # The unit upper bound makes a detected shot consumable only once; one
        # selected continuous sub-run may still split into several provenance
        # items at internal member boundaries.
        add_constraint(
            {
                **{3 * index: 1.0 for index in indices},
                variable: -1.0,
            },
            -np.inf,
            0.0,
        )
        add_constraint(
            {
                variable: 1.0,
                **{3 * index: -1.0 for index in indices},
            },
            -np.inf,
            0.0,
        )
    for qualified_shot_id in sorted(
        {key[1] for key in qualified_shot_ownership_keys}
    ):
        add_constraint(
            {
                variable: 1.0
                for (beat_id, shot_id), variable in (
                    qualified_shot_ownership_variables.items()
                )
                if shot_id == qualified_shot_id
            },
            -np.inf,
            1.0,
        )

    # A route may expose several alternatives while requiring only one, so
    # ``routing_mode`` alone is not a coverage contract.  For an explicitly
    # higher minimum, a beat/source binary can be one only when at least one
    # accepted run from that source is selected; the per-beat lower bound then
    # guarantees the requested number of genuinely distinct visual sources.
    for (beat_id, source_id), variable in source_usage_variables.items():
        indices = [
            index
            for index, record in enumerate(records)
            if record["beat_id"] == beat_id
            and record["run"].source_id == source_id
        ]
        if not indices:
            # The route may expose more alternatives than the hard minimum.
            # An unavailable optional source contributes zero; it must not turn
            # an "at least K" contract into "every allowed source is required".
            upper_bounds[variable] = 0.0
            continue
        add_constraint(
            {
                variable: 1.0,
                **{3 * index: -1.0 for index in indices},
            },
            -np.inf,
            0.0,
        )
    distinct_source_constraint_rows: dict[str, int] = {}
    for beat in beats.beats:
        route = routing.require_route(beat.beat_id)
        if route.minimum_distinct_source_count <= 1:
            continue
        distinct_source_constraint_rows[beat.beat_id] = add_constraint(
            {
                source_usage_variables[(beat.beat_id, source_id)]: 1.0
                for source_id in route.allowed_source_ids
            },
            float(route.minimum_distinct_source_count),
            np.inf,
        )

    source_cardinality_group_constraint_rows: dict[str, int] = {}
    for group in routing.source_cardinality_groups:
        group_sources = sorted(
            {
                source_id
                for beat_id in group.beat_ids
                for source_id in routing.require_route(beat_id).allowed_source_ids
            }
        )
        for source_id in group_sources:
            group_variable = group_source_usage_variables[
                (group.group_id, source_id)
            ]
            child_variables = [
                source_usage_variables[(beat_id, source_id)]
                for beat_id in group.beat_ids
                if (beat_id, source_id) in source_usage_variables
            ]
            if not child_variables:
                upper_bounds[group_variable] = 0.0
                continue
            # A group/source bit may be one only when at least one atomic child
            # genuinely selects that source.  The group lower bound therefore
            # counts a source once even when several children use it.
            add_constraint(
                {
                    group_variable: 1.0,
                    **{variable: -1.0 for variable in child_variables},
                },
                -np.inf,
                0.0,
            )
        source_cardinality_group_constraint_rows[group.group_id] = add_constraint(
            {
                group_source_usage_variables[(group.group_id, source_id)]: 1.0
                for source_id in group_sources
            },
            float(group.minimum_distinct_source_count),
            np.inf,
        )

    # ``balanced`` and ``cover_all`` are request-level hard contracts.  When
    # orchestration passes their effective/frozen source set, enforce coverage
    # in the same exact model that owns shots; an objective preference cannot
    # guarantee that a lower-scoring but required source survives selection.
    for source_id in required_source_ids:
        indices = [
            index
            for index, record in enumerate(records)
            if record["run"].source_id == source_id
        ]
        if not indices:
            return None
        add_constraint(
            {3 * index + 1: 1.0 for index in indices},
            policy.minimum_clip_duration,
            np.inf,
        )

    for index, record in enumerate(records):
        selected = 3 * index
        allocated = selected + 1
        clip_start = selected + 2
        run = record["run"]
        capacity = float(run.capacity)
        add_constraint(
            {allocated: 1.0, selected: -capacity},
            -np.inf,
            0.0,
        )
        add_constraint(
            {selected: policy.minimum_clip_duration, allocated: -1.0},
            -np.inf,
            0.0,
        )
        add_constraint(
            {clip_start: 1.0, allocated: 1.0},
            -np.inf,
            float(run.safe_end),
        )

    for indices in exact_window_packing_groups:
        first_run = records[indices[0]]["run"]
        add_constraint(
            {3 * index + 1: 1.0 for index in indices},
            -np.inf,
            float(first_run.safe_end) - float(first_run.safe_start),
        )

    for pair_index, (left_index, right_index) in enumerate(conflict_pairs):
        left_run = records[left_index]["run"]
        right_run = records[right_index]["run"]
        left_selected = 3 * left_index
        left_duration = left_selected + 1
        left_start = left_selected + 2
        right_selected = 3 * right_index
        right_duration = right_selected + 1
        right_start = right_selected + 2
        order = record_variable_count + pair_index
        big_m = (
            max(left_run.safe_end, right_run.safe_end)
            - min(left_run.safe_start, right_run.safe_start)
            + policy.maximum_clip_duration
        )
        # order=1 means left precedes right; order=0 means right precedes left.
        # Either inequality is disabled unless both records are selected.
        add_constraint(
            {
                left_start: 1.0,
                left_duration: 1.0,
                right_start: -1.0,
                order: big_m,
                left_selected: big_m,
                right_selected: big_m,
            },
            -np.inf,
            3.0 * big_m,
        )
        add_constraint(
            {
                right_start: 1.0,
                right_duration: 1.0,
                left_start: -1.0,
                order: -big_m,
                left_selected: big_m,
                right_selected: big_m,
            },
            -np.inf,
            2.0 * big_m,
        )

    matrix = sparse.lil_matrix((len(rows), variable_count), dtype=float)
    for row_index, coefficients in enumerate(rows):
        for variable, coefficient in coefficients.items():
            matrix[row_index, variable] = coefficient
    constraint = optimize.LinearConstraint(
        matrix.tocsr(),
        np.asarray(row_lower, dtype=float),
        np.asarray(row_upper, dtype=float),
    )
    solver_options = {
        # ``pre_motion_visual_v1`` reproduces the 20:52 assignment contract:
        # a full 60-second proof-oriented solve with no relative gap.  The
        # optimized profile keeps the later bounded quality solve.
        "time_limit": 60.0 if pre_motion_profile else 30.0,
        # Assignment quality is a preference after all semantic/quality gates
        # have passed.  Requiring a mathematical proof of the last basis point
        # used to consume the whole 60-second limit despite an available plan.
        "mip_rel_gap": 0.0 if pre_motion_profile else 0.01,
        "presolve": True,
    }
    result = optimize.milp(
        c=objective,
        integrality=integrality,
        bounds=optimize.Bounds(lower_bounds, upper_bounds),
        constraints=constraint,
        options=solver_options,
    )
    solver_mode = "quality_optimization"
    initial_solver_status = int(result.status)
    initial_solver_message = str(result.message)
    infeasibility_confirmation: Any | None = None
    exact_infeasibility_confirmed = False
    if pre_motion_profile:
        # Preserve the 20:52 contract exactly: a solver-reported success owns
        # its solution vector.  The later defensive validator belongs only to
        # the optimized profile and must not perturb historical selection.
        incumbent = (
            result.x
            if bool(result.success) and result.x is not None
            else None
        )
    else:
        incumbent = _validated_milp_incumbent(
            result.x,
            lower_bounds=lower_bounds,
            upper_bounds=upper_bounds,
            integrality=integrality,
            constraint_matrix=matrix.tocsr(),
            row_lower=np.asarray(row_lower, dtype=float),
            row_upper=np.asarray(row_upper, dtype=float),
        )
    # The optimized profile may accept a validated time-limited incumbent and,
    # if none exists, retry the *same exact constraints* as a zero-objective
    # feasibility problem.  The pre-motion profile deliberately does neither:
    # its historical contract accepts only a solver-reported success.
    if (
        not pre_motion_profile
        and incumbent is None
        and int(result.status) != 2
    ):
        recovery = optimize.milp(
            c=np.zeros(variable_count, dtype=float),
            integrality=integrality,
            bounds=optimize.Bounds(lower_bounds, upper_bounds),
            constraints=constraint,
            options={"time_limit": 15.0, "mip_rel_gap": 1.0, "presolve": True},
        )
        recovered = _validated_milp_incumbent(
            recovery.x,
            lower_bounds=lower_bounds,
            upper_bounds=upper_bounds,
            integrality=integrality,
            constraint_matrix=matrix.tocsr(),
            row_lower=np.asarray(row_lower, dtype=float),
            row_upper=np.asarray(row_upper, dtype=float),
        )
        if recovered is not None:
            result = recovery
            incumbent = recovered
            solver_mode = "feasibility_recovery"
    if incumbent is None and int(result.status) == 2:
        # A download is an external side effect, so one solver termination is
        # not sufficient authority.  Re-run the unchanged exact constraint
        # system with a zero objective and presolve disabled.  A validated
        # incumbent is a feasibility witness; timeout/unknown is indeterminate;
        # only a second status=2 proof permits conflict diagnosis.
        infeasibility_confirmation = optimize.milp(
            c=np.zeros(variable_count, dtype=float),
            integrality=integrality,
            bounds=optimize.Bounds(lower_bounds, upper_bounds),
            constraints=constraint,
            options={"time_limit": 15.0, "mip_rel_gap": 0.0, "presolve": False},
        )
        confirmation_incumbent = _validated_milp_incumbent(
            infeasibility_confirmation.x,
            lower_bounds=lower_bounds,
            upper_bounds=upper_bounds,
            integrality=integrality,
            constraint_matrix=matrix.tocsr(),
            row_lower=np.asarray(row_lower, dtype=float),
            row_upper=np.asarray(row_upper, dtype=float),
        )
        if confirmation_incumbent is not None:
            # A validated feasible vector always disproves infeasibility.  The
            # historical profile still declines to consume this recovery
            # witness, but it must never fall through and authorize material.
            if not pre_motion_profile:
                result = infeasibility_confirmation
                incumbent = confirmation_incumbent
                solver_mode = "infeasibility_confirmation_recovered"
        elif int(infeasibility_confirmation.status) == 2:
            exact_infeasibility_confirmed = True
    if incumbent is None:
        print(
            "global scarcity MILP did not return a feasible assignment: "
            f"status={result.status}; message={result.message}"
        )
        if exact_infeasibility_confirmed and capacity_report is not None:
            # A shared shot can connect many otherwise healthy beats, so the
            # cheap connected-component proof is deliberately too broad to own
            # the repair target.  Prefer the exact model's minimum correction
            # set after two unchanged solves proved infeasibility.  The broad
            # component report remains a fallback when this diagnostic cannot
            # produce an optimal synthetic-material witness.
            conflict_report = _proven_global_assignment_conflict_report(
                capacity_report,
                beats=beats,
                routing=routing,
                records=records,
                member_ids_by_record=member_ids_by_record,
                durations=durations,
                policy=policy,
                constraint_matrix=matrix.tocsr(),
                row_lower=np.asarray(row_lower, dtype=float),
                row_upper=np.asarray(row_upper, dtype=float),
                lower_bounds=lower_bounds,
                upper_bounds=upper_bounds,
                integrality=integrality,
                coverage_constraint_rows=coverage_constraint_rows,
                distinct_source_constraint_rows=distinct_source_constraint_rows,
                optimize=optimize,
                sparse=sparse,
                np=np,
                solver_message=initial_solver_message,
                confirmation_solver_status=int(
                    infeasibility_confirmation.status
                ),
                confirmation_solver_message=str(
                    infeasibility_confirmation.message
                ),
            )
            if conflict_report is not None:
                raise ProductionAssignmentCapacityError(conflict_report)
        return None
    solver_reported_success = bool(result.success)
    solution = incumbent

    selected_by_beat: dict[str, list[tuple[int, dict[str, Any], float]]] = {
        beat.beat_id: [] for beat in beats.beats
    }
    for index, record in enumerate(records):
        if float(solution[3 * index]) < 0.5:
            continue
        allocated = float(solution[3 * index + 1])
        if allocated < policy.minimum_clip_duration - 1e-5:
            continue
        selected_by_beat[record["beat_id"]].append((index, record, allocated))

    normalized_by_beat: dict[
        str, list[tuple[int, dict[str, Any], float]]
    ] = {}
    for beat in beats.beats:
        selected = sorted(
            selected_by_beat[beat.beat_id],
            key=lambda value: (
                -float(value[1]["run"].score),
                int(value[1]["run"].rank),
                _run_tie_break_id(
                    value[1]["run"], policy.visual_profile
                ),
            ),
        )
        target = float(durations[beat.beat_id])
        rounded = [round(value[2], 6) for value in selected]
        if rounded:
            rounded[-1] = round(rounded[-1] + target - sum(rounded), 6)
        if not rounded or abs(sum(rounded) - target) > 1e-5:
            return None
        normalized_by_beat[beat.beat_id] = [
            (index, record, allocated)
            for (index, record, _), allocated in zip(selected, rounded)
        ]

    beat_positions = {
        beat.beat_id: index for index, beat in enumerate(beats.beats)
    }
    clip_bounds_by_record: dict[int, tuple[float, float]] = {}
    selected_by_source: dict[
        str, list[tuple[int, dict[str, Any], float]]
    ] = {}
    for selected in normalized_by_beat.values():
        for index, record, allocated in selected:
            selected_by_source.setdefault(record["run"].source_id, []).append(
                (index, record, allocated)
            )
    for source_id, selected in selected_by_source.items():
        ordered = sorted(
            selected,
            key=lambda value: (
                float(solution[3 * value[0] + 2]),
                beat_positions[str(value[1]["beat_id"])],
                int(value[1]["run"].rank),
            ),
        )
        cursor = -math.inf
        for index, record, allocated in ordered:
            run = record["run"]
            clip_start = round(max(float(run.safe_start), cursor), 6)
            clip_end = round(clip_start + allocated, 6)
            if clip_end > float(run.safe_end) + 1e-5:
                return None
            clip_bounds_by_record[index] = (clip_start, clip_end)
            cursor = clip_end

    assignments: list[MultiSourceBeatAssignment] = []
    audit_beats: list[dict[str, object]] = []
    item_number = 1
    for beat in beats.beats:
        selected = normalized_by_beat[beat.beat_id]
        target = float(durations[beat.beat_id])
        items: list[MultiSourceAssignmentItem] = []
        for record_index, record, allocated in selected:
            if allocated < policy.minimum_clip_duration - 1e-6:
                return None
            clip_start, clip_end = clip_bounds_by_record[record_index]
            run = record["run"]
            for candidate, piece_start, piece_end in _split_run_interval(
                run, clip_start, clip_end, policy
            ):
                rounded_start = round(piece_start, 6)
                rounded_end = round(piece_end, 6)
                items.append(
                    MultiSourceAssignmentItem(
                        assignment_id=f"assignment_{item_number:04d}",
                        beat_id=beat.beat_id,
                        source_id=candidate.source_id,
                        qualified_shot_id=candidate.qualified_shot_id,
                        shot_id=candidate.shot_id,
                        source_start=rounded_start,
                        source_end=rounded_end,
                        assigned_duration=round(rounded_end - rounded_start, 6),
                        candidate_rank=candidate.rank,
                        candidate_score=candidate.score,
                    )
                )
                item_number += 1
        assignments.append(
            MultiSourceBeatAssignment(
                beat_id=beat.beat_id,
                target_duration=target,
                items=tuple(items),
            )
        )
        production_pool = production_pools.require_pool(beat.beat_id)
        route = routing.require_route(beat.beat_id)
        selected_distinct_source_ids = sorted(
            {item.source_id for item in items}
        )
        audit_beats.append(
            {
                "beat_id": beat.beat_id,
                "target_duration": target,
                "selected_duration": round(sum(item.assigned_duration for item in items), 6),
                "candidate_count": len(production_pool.accepted_candidates),
                "rejected_candidate_count": len(production_pool.rejected_candidates),
                "selected_candidate_ranks": [item.candidate_rank for item in items],
                "selected_source_ids": [item.source_id for item in items],
                "selection_reasons": [
                    "globally optimized continuous accepted run under duration, outer-handle, and disjoint source-interval constraints"
                    for _ in items
                ],
                "fallback_status": "none",
                "compound_coverage": len(selected_distinct_source_ids) > 1,
                "minimum_distinct_source_count": (
                    route.minimum_distinct_source_count
                ),
                "selected_distinct_source_count": len(
                    selected_distinct_source_ids
                ),
                "selected_distinct_source_ids": selected_distinct_source_ids,
                "distinct_source_coverage_passed": (
                    len(selected_distinct_source_ids)
                    >= route.minimum_distinct_source_count
                ),
                "allocation_priority": None,
                "continuous_accepted_run_count": len(selected),
            }
        )

    plan = MultiSourceAssignmentPlan(
        project_id=corpus.project_id,
        narrative_beats_fingerprint=narrative_beats_fingerprint(beats),
        corpus_fingerprint=corpus.fingerprint,
        routing_plan_fingerprint=routing.fingerprint,
        candidate_pool_fingerprint=assignment_pools.fingerprint,
        narration_fingerprint=narration_fingerprint,
        beat_duration_strategy=duration_strategy,
        minimum_clip_duration=policy.minimum_clip_duration,
        assignments=tuple(assignments),
        prefer_source_diversity=policy.prefer_source_diversity,
    )
    plan.validate_context(beats, routing, assignment_pools, corpus)
    if (
        policy.unique_qualified_shot_required
        and reused_qualified_shot_ids(plan)
    ):
        # The ownership rows are intentionally fail-closed.  Keep this
        # executor-side check as defense against solver tolerance or future
        # reconstruction changes, then let the deterministic allocator try.
        return None
    audit: dict[str, object] = {
        "schema_version": "1.0.0",
        "assignment_fingerprint": plan.fingerprint,
        "production_candidate_pool_fingerprint": production_pools.fingerprint,
        "policy": policy.to_dict(),
        "allocation_strategy": (
            "exact global continuous-accepted-run interval MILP; "
            + (
                "qualified-shot ownership is exclusive across beats; "
                if policy.unique_qualified_shot_required
                else "qualified shots may serve disjoint beat intervals; "
            )
            + "source overlap remains forbidden"
        ),
        "allocation_complexity": (
            f"bounded MILP with {len(records)} beat-run records, "
            f"{len(conflict_pairs)} source-time ordering pairs, "
            f"{len(exact_window_packing_groups)} isolated exact-window packing "
            f"constraints, {variable_count} variables, and "
            f"{float(solver_options['time_limit']):.0f}s quality solver limit"
        ),
        "allocation_order": [beat.beat_id for beat in beats.beats],
        "beats": audit_beats,
        "source_cardinality_group_assignment": (
            _source_cardinality_group_assignment_audit(plan, routing)
        ),
        "solver": {
            "name": "scipy.optimize.milp",
            "visual_profile": policy.visual_profile,
            "success": True,
            "status": int(result.status),
            "optimal": solver_reported_success,
            "incumbent_accepted": not solver_reported_success,
            "mode": solver_mode,
            "initial_status": initial_solver_status,
            "objective": float(objective @ solution),
            "time_limit_seconds": float(solver_options["time_limit"]),
            "mip_rel_gap": float(solver_options["mip_rel_gap"]),
            "equivalent_run_deduplication_enabled": not pre_motion_profile,
            "required_source_constraint_count": len(required_source_ids),
            "distinct_source_link_constraint_count": len(
                source_usage_variables
            ),
            "minimum_distinct_source_constraint_count": sum(
                routing.require_route(beat.beat_id).minimum_distinct_source_count
                > 1
                for beat in beats.beats
            ),
            "source_cardinality_group_source_variable_count": len(
                group_source_usage_variables
            ),
            "source_cardinality_group_constraint_count": len(
                source_cardinality_group_constraint_rows
            ),
            "source_interval_order_constraint_count": len(conflict_pairs),
            "qualified_shot_ownership_variable_count": len(
                qualified_shot_ownership_variables
            ),
            "qualified_shot_ownership_constraint_count": (
                2 * len(qualified_shot_ownership_variables)
                + len({key[1] for key in qualified_shot_ownership_keys})
            ),
            "ownership_redundant_source_order_pair_count": len(
                ownership_exclusive_record_pairs
            ),
            "exact_window_packing_constraint_count": len(
                exact_window_packing_groups
            ),
            "elided_symmetric_order_binary_count": len(packed_pair_keys),
            "disjoint_qualified_shot_reuse_allowed": (
                not policy.unique_qualified_shot_required
            ),
        },
    }
    return plan, audit


def _candidate_safe_bounds(
    candidate: Any,
    policy: ProductionAssignmentPolicy,
) -> tuple[float, float]:
    start, end = _candidate_raw_bounds(candidate, policy)
    return (
        start + policy.transition_buffer_seconds,
        end - policy.transition_buffer_seconds,
    )


def _candidate_raw_bounds(
    candidate: Any,
    policy: ProductionAssignmentPolicy,
) -> tuple[float, float]:
    preferred = policy.preferred_source_ranges.get(candidate.qualified_shot_id)
    if preferred is None:
        start = float(candidate.source_start)
        end = float(candidate.source_end)
    else:
        start = float(preferred[0])
        end = float(preferred[1])
        if (
            start < float(candidate.source_start) - 1e-6
            or end > float(candidate.source_end) + 1e-6
        ):
            raise ValueError(
                f"preferred source range exceeds candidate {candidate.qualified_shot_id}"
            )
    bounds = policy.source_video_bounds.get(candidate.source_id)
    if bounds is not None:
        start, end = max(start, float(bounds[0])), min(end, float(bounds[1]))
        end = max(start, end)  # zero capacity, not an invented visual interval
    return start, end


def _accepted_candidate_runs(
    candidates: Sequence[Any],
    policy: ProductionAssignmentPolicy,
) -> tuple[_AcceptedCandidateRun, ...]:
    """Group only boundary-touching, already accepted candidates.

    There is deliberately no fuzzy gap tolerance: a rejected or merely unexamined
    source interval must split the run.  Handles are removed once at the outer
    edges, and the normal maximum clip duration still caps each selected run.
    """

    ordered = sorted(
        (
            (value, *_candidate_raw_bounds(value, policy))
            for value in candidates
        ),
        key=lambda value: (
            value[0].source_id,
            value[1],
            value[2],
            value[0].qualified_shot_id,
        ),
    )
    groups: list[list[tuple[Any, float, float]]] = []
    for candidate, start, end in ordered:
        if groups:
            previous, _, previous_end = groups[-1][-1]
            if (
                previous.source_id == candidate.source_id
                and abs(start - previous_end) <= 1e-6
            ):
                groups[-1].append((candidate, start, end))
                continue
        groups.append([(candidate, start, end)])

    runs: list[_AcceptedCandidateRun] = []
    for windows in groups:
        raw_start = windows[0][1]
        raw_end = windows[-1][2]
        safe_start = raw_start + policy.transition_buffer_seconds
        safe_end = raw_end - policy.transition_buffer_seconds
        safe_duration = max(0.0, safe_end - safe_start)
        capacity = min(safe_duration, policy.maximum_clip_duration)
        if capacity < policy.minimum_clip_duration - 1e-6:
            continue
        runs.append(
            _AcceptedCandidateRun(
                source_id=windows[0][0].source_id,
                members=tuple(value[0] for value in windows),
                member_bounds=tuple(
                    (float(value[1]), float(value[2])) for value in windows
                ),
                safe_start=safe_start,
                safe_end=safe_end,
                capacity=capacity,
            )
        )
    return tuple(runs)


def _accepted_candidate_subruns(
    runs: Sequence[_AcceptedCandidateRun],
    policy: ProductionAssignmentPolicy,
) -> tuple[_AcceptedCandidateRun, ...]:
    """Enumerate every legal contiguous member slice of accepted maximal runs.

    Under shot-level ownership a maximal run is too coarse: selecting a clip
    wholly inside its third member must not reserve the first two shots.  Each
    contiguous slice keeps the same outer-handle rule as a normal accepted run,
    while its member set is a conservative upper bound on the qualified shots
    the reconstructed clip can touch.
    """

    output: list[_AcceptedCandidateRun] = []
    seen: set[tuple[str, tuple[str, ...], float, float]] = set()
    for run in runs:
        for left in range(len(run.members)):
            for right in range(left, len(run.members)):
                members = run.members[left : right + 1]
                member_bounds = run.member_bounds[left : right + 1]
                raw_start = float(member_bounds[0][0])
                raw_end = float(member_bounds[-1][1])
                safe_start = raw_start + policy.transition_buffer_seconds
                safe_end = raw_end - policy.transition_buffer_seconds
                capacity = min(
                    max(0.0, safe_end - safe_start),
                    policy.maximum_clip_duration,
                )
                if capacity < policy.minimum_clip_duration - 1e-6:
                    continue
                key = (
                    run.source_id,
                    tuple(
                        str(candidate.qualified_shot_id)
                        for candidate in members
                    ),
                    round(safe_start, 6),
                    round(safe_end, 6),
                )
                if key in seen:
                    continue
                seen.add(key)
                output.append(
                    _AcceptedCandidateRun(
                        source_id=run.source_id,
                        members=members,
                        member_bounds=member_bounds,
                        safe_start=safe_start,
                        safe_end=safe_end,
                        capacity=capacity,
                    )
                )
    return tuple(output)


def _deduplicate_equivalent_beat_runs(
    runs: Sequence[_AcceptedCandidateRun],
) -> tuple[_AcceptedCandidateRun, ...]:
    """Keep one deterministic record for identical source windows in a beat.

    Different accepted candidates can occasionally project to the same decoded
    source range.  They are interchangeable for
    source-time feasibility, so giving each one a MILP selection variable and
    pairwise order binaries only creates symmetry.  Retain the best semantic
    representative while preserving genuinely different windows.
    """

    best: dict[tuple[str, float, float], _AcceptedCandidateRun] = {}
    for run in runs:
        key = (
            run.source_id,
            round(float(run.safe_start), 6),
            round(float(run.safe_end), 6),
        )
        current = best.get(key)
        if current is None or (
            -float(run.score),
            int(run.rank),
            run.bounded_run_id,
        ) < (
            -float(current.score),
            int(current.rank),
            current.bounded_run_id,
        ):
            best[key] = run
    return tuple(
        best[key]
        for key in sorted(best, key=lambda value: (value[0], value[1], value[2]))
    )


def _split_run_interval(
    run: _AcceptedCandidateRun,
    start: float,
    end: float,
    policy: ProductionAssignmentPolicy,
) -> tuple[tuple[Any, float, float], ...]:
    """Return candidate-provenance pieces for one continuous accepted interval."""

    pieces: list[tuple[Any, float, float]] = []
    cursor = start
    for candidate, (raw_start, raw_end) in zip(
        run.members, run.member_bounds
    ):
        piece_start = max(cursor, raw_start)
        piece_end = min(end, raw_end)
        if piece_end - piece_start > 1e-6:
            pieces.append((candidate, piece_start, piece_end))
            cursor = piece_end
        if cursor >= end - 1e-6:
            break
    if not pieces or abs(sum(right - left for _, left, right in pieces) - (end - start)) > 1e-5:
        raise ValueError("continuous accepted run could not be split by candidate provenance")
    for (_, _, left_end), (_, right_start, _) in zip(pieces, pieces[1:]):
        if abs(left_end - right_start) > 1e-6:
            raise ValueError("continuous accepted run contains an unaccepted source gap")
    return tuple(pieces)


def _free_intervals(
    start: float, end: float, used: list[tuple[float, float]]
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


def reused_qualified_shot_ids(
    plan: MultiSourceAssignmentPlan,
) -> tuple[str, ...]:
    """Return qualified shots assigned to more than one beat.

    Multiple contiguous records inside one beat are legal provenance splits;
    ownership is violated only when a second beat consumes the same shot.
    """

    owners: dict[str, str] = {}
    repeated: set[str] = set()
    for assignment in plan.assignments:
        for item in assignment.items:
            owner = owners.setdefault(
                item.qualified_shot_id,
                assignment.beat_id,
            )
            if owner != assignment.beat_id:
                repeated.add(item.qualified_shot_id)
    return tuple(sorted(repeated))


def validate_unique_qualified_shot_assignment(
    plan: MultiSourceAssignmentPlan,
    policy: ProductionAssignmentPolicy,
    *,
    phase: str,
) -> None:
    """Fail closed when a strict checkpoint has cross-beat shot reuse."""

    for beat in plan.assignments:
        for item in beat.items:
            bounds = policy.source_video_bounds.get(item.source_id)
            if bounds is not None and (
                item.source_start < float(bounds[0]) - 1e-6 or
                item.source_end > float(bounds[1]) + 1e-6
            ):
                raise ValueError(f"{phase} exceeds actual source video bounds")
    if not policy.unique_qualified_shot_required:
        return
    repeated = reused_qualified_shot_ids(plan)
    if repeated:
        raise ValueError(
            f"{phase} reuses qualified shots across beats: "
            + ", ".join(repeated)
        )


def _owned_run_intervals(
    run: _AcceptedCandidateRun,
    *,
    qualified_shot_owners: Mapping[str, str],
) -> list[tuple[float, float]]:
    """Return complete member windows already consumed by any beat."""

    return [
        (float(raw_start), float(raw_end))
        for candidate, (raw_start, raw_end) in zip(
            run.members, run.member_bounds
        )
        if candidate.qualified_shot_id in qualified_shot_owners
    ]


def _future_run_capacities(
    runs: Sequence[_AcceptedCandidateRun],
    used: dict[str, list[tuple[float, float]]],
    policy: ProductionAssignmentPolicy,
    *,
    beat_id: str | None = None,
    qualified_shot_owners: Mapping[str, str] | None = None,
) -> list[float]:
    capacities: list[float] = []
    for run in runs:
        safe_start, safe_end = run.safe_start, run.safe_end
        if safe_end - safe_start < policy.minimum_clip_duration - 1e-6:
            continue
        blocked_intervals = list(used[run.source_id])
        if (
            policy.unique_qualified_shot_required
            and beat_id is not None
            and qualified_shot_owners is not None
        ):
            blocked_intervals.extend(
                _owned_run_intervals(
                    run,
                    qualified_shot_owners=qualified_shot_owners,
                )
            )
        free = _free_intervals(safe_start, safe_end, blocked_intervals)
        capacity = max(
            (
                min(end - start, policy.maximum_clip_duration)
                for start, end in free
                if end - start >= policy.minimum_clip_duration - 1e-6
            ),
            default=0.0,
        )
        if capacity >= policy.minimum_clip_duration - 1e-6:
            capacities.append(capacity)
    return capacities


def _largest_feasible_current_allocation(
    remaining: float,
    current_capacity: float,
    future_capacities: list[float],
    minimum_clip_duration: float,
) -> float | None:
    """Choose the most high-ranked evidence that leaves a feasible bounded tail.

    A future clip may contribute any continuous duration between the minimum and
    its safe capacity.  Testing each possible future clip count is O(K log K),
    with K capped at 20 by the retrieval contract; no subset/backtracking search
    is performed.
    """

    if (
        remaining >= minimum_clip_duration - 1e-6
        and remaining <= current_capacity + 1e-6
    ):
        return min(remaining, current_capacity)
    ordered = sorted(future_capacities, reverse=True)
    cumulative = 0.0
    best: float | None = None
    for count, capacity in enumerate(ordered, start=1):
        cumulative += capacity
        lower = max(minimum_clip_duration, remaining - cumulative)
        upper = min(
            current_capacity,
            remaining - count * minimum_clip_duration,
        )
        if lower <= upper + 1e-6:
            value = min(current_capacity, max(lower, upper))
            best = value if best is None else max(best, value)
    return best
