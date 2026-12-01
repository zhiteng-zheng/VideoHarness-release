from __future__ import annotations

import itertools
import json
import math
import re
import unicodedata
from dataclasses import asdict, dataclass
from difflib import SequenceMatcher
from typing import Any, Mapping, Sequence


FACTUAL_BEAT_TYPES = frozenset(
    {"factual_event", "concrete_action", "biographical_fact"}
)
TESTIMONIAL_BEAT_TYPE = "quotation_or_testimonial"
SOURCE_ALIGNED_SUPPORT_MODE = "source_aligned_original"
DEFAULT_MINIMUM_SEMANTIC_COMPONENT_DURATION = 0.5


class GlobalCandidateAssignmentError(RuntimeError):
    """No complete assignment exists under the active retrieval constraints."""

    def __init__(self, diagnostics: Mapping[str, Any]) -> None:
        self.diagnostics = _clone(diagnostics)
        super().__init__(
            "semantic candidate global assignment failed: "
            + json.dumps(self.diagnostics, ensure_ascii=False, sort_keys=True)
        )


@dataclass(frozen=True)
class GlobalCandidateAssignmentConfig:
    max_compound_shots: int = 3
    max_search_states: int = 250_000
    source_aligned_baseline_score: float = 0.25
    minimum_semantic_component_duration: float = (
        DEFAULT_MINIMUM_SEMANTIC_COMPONENT_DURATION
    )

    def validate(self) -> None:
        if not 1 <= self.max_compound_shots <= 3:
            raise ValueError("max_compound_shots must be between 1 and 3")
        if self.max_search_states <= 0:
            raise ValueError("max_search_states must be positive")
        if not 0.0 <= self.source_aligned_baseline_score <= 1.0:
            raise ValueError("source_aligned_baseline_score must be in [0, 1]")
        if self.minimum_semantic_component_duration <= 0:
            raise ValueError("minimum_semantic_component_duration must be positive")


@dataclass(frozen=True)
class _AssignmentOption:
    beat_id: str
    components: tuple[dict[str, Any], ...]
    required_duration: float
    score: float
    option_kind: str = "semantic"
    minimum_component_duration: float = DEFAULT_MINIMUM_SEMANTIC_COMPONENT_DURATION
    preserve_existing_allocations: bool = False

    @property
    def shot_ids(self) -> tuple[str, ...]:
        return tuple(str(row["shot_id"]) for row in self.components)

    @property
    def available_duration(self) -> float:
        return sum(float(row["duration"]) for row in self.components)

    @property
    def primary_asset_id(self) -> str:
        primary = self.components[0]
        return str(primary.get("asset_id") or primary["shot_id"])

    def to_dict(self) -> dict[str, Any]:
        if self.preserve_existing_allocations:
            allocations = [
                _positive_duration(
                    row.get("allocated_duration"), "component.allocated_duration"
                )
                for row in self.components
            ]
            if any(
                allocated > _component_capacity(row) + 1e-3
                for row, allocated in zip(self.components, allocations)
            ):
                raise ValueError("preserved component allocation exceeds source bounds")
            if abs(sum(allocations) - self.required_duration) > 1e-3:
                raise ValueError("preserved component allocations do not cover beat")
        else:
            allocations = allocate_component_durations(
                self.components,
                self.required_duration,
                minimum_component_duration=self.minimum_component_duration,
                preserve_source_aligned=self.option_kind == SOURCE_ALIGNED_SUPPORT_MODE,
            )
        selected: list[dict[str, Any]] = []
        for component, allocated in zip(self.components, allocations):
            available = float(component["duration"])
            selected.append(
                {
                    **_clone(component),
                    "available_duration": round(available, 6),
                    "allocated_duration": round(allocated, 6),
                }
            )
        return {
            "beat_id": self.beat_id,
            "selected_shot": self.primary_asset_id,
            "selected_component_id": self.shot_ids[0],
            "selected_shots": selected,
            "compound": len(selected) > 1,
            "support_composition": [str(row["support_mode"]) for row in selected],
            "required_duration": round(self.required_duration, 6),
            "available_duration": round(self.available_duration, 6),
            "duration_surplus": round(self.available_duration - self.required_duration, 6),
            "assignment_score": round(self.score, 6),
            "option_kind": self.option_kind,
            "source_aligned_baseline": self.option_kind == SOURCE_ALIGNED_SUPPORT_MODE,
        }


def allocate_component_durations(
    components: Sequence[Mapping[str, Any]],
    required_duration: float,
    *,
    minimum_component_duration: float = DEFAULT_MINIMUM_SEMANTIC_COMPONENT_DURATION,
    preserve_source_aligned: bool = False,
) -> list[float]:
    """Allocate a complete beat without leaving an unwatchable compound tail."""

    required = _positive_duration(required_duration, "required_duration")
    capacities = [_component_capacity(row) for row in components]
    if not capacities:
        raise ValueError("component duration allocation requires at least one component")
    if sum(capacities) + 1e-6 < required:
        raise ValueError("component durations do not cover the required duration")
    if preserve_source_aligned:
        remaining = required
        output: list[float] = []
        for capacity in capacities:
            allocated = min(capacity, max(0.0, remaining))
            output.append(allocated)
            remaining -= allocated
        if remaining > 1e-3:
            raise ValueError("source-aligned components do not cover required duration")
        return output

    minimum = _positive_duration(
        minimum_component_duration, "minimum_component_duration"
    )
    floor = min(minimum, required / len(capacities))
    if any(capacity + 1e-6 < floor for capacity in capacities):
        raise ValueError(
            "semantic component cannot satisfy the minimum watchable duration"
        )
    allocations = [floor for _ in capacities]
    remaining = required - sum(allocations)
    for index, capacity in enumerate(capacities):
        extra = min(max(0.0, capacity - allocations[index]), max(0.0, remaining))
        allocations[index] += extra
        remaining -= extra
    if remaining > 1e-3:
        raise ValueError("semantic components do not cover required duration")
    if abs(sum(allocations) - required) > 1e-9:
        allocations[-1] += required - sum(allocations)
    return allocations


def solve_global_candidate_assignment(
    beat_specs: Sequence[Mapping[str, Any]],
    candidates_by_beat: Mapping[str, Sequence[Mapping[str, Any]]],
    minimum_durations: Mapping[str, float],
    *,
    source_overlap_ratio: float,
    transcript_duplicate_ratio: float,
    allow_source_reuse_beat_ids: Sequence[str] = (),
    source_aligned_baselines_by_beat: Mapping[
        str, Sequence[Mapping[str, Any]]
    ] | None = None,
    config: GlobalCandidateAssignmentConfig | None = None,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Assign one legal single/compound visual option to every beat deterministically."""

    settings = config or GlobalCandidateAssignmentConfig()
    settings.validate()
    beats = [_validated_beat(row) for row in beat_specs]
    beat_ids = [row["beat_id"] for row in beats]
    if len(beat_ids) != len(set(beat_ids)) or not beat_ids:
        raise ValueError("global assignment requires unique non-empty beat IDs")
    if set(minimum_durations) != set(beat_ids):
        raise ValueError("global assignment durations must cover every beat")

    candidate_rows: dict[str, list[dict[str, Any]]] = {}
    baseline_counts: dict[str, int] = {}
    options: dict[str, list[_AssignmentOption]] = {}
    duration_diagnostics: dict[str, dict[str, Any]] = {}
    for beat in beats:
        beat_id = beat["beat_id"]
        rows = _validated_candidates(candidates_by_beat.get(beat_id, ()), beat_id)
        candidate_rows[beat_id] = rows
        required = _positive_duration(minimum_durations[beat_id], f"{beat_id}.duration")
        built, duration_row = _build_options(
            beat,
            rows,
            required,
            source_overlap_ratio=source_overlap_ratio,
            transcript_duplicate_ratio=transcript_duplicate_ratio,
            max_compound_shots=settings.max_compound_shots,
            minimum_component_duration=settings.minimum_semantic_component_duration,
        )
        raw_baseline = (
            source_aligned_baselines_by_beat.get(beat_id, ())
            if source_aligned_baselines_by_beat is not None
            else ()
        )
        baseline = _build_source_aligned_baseline_option(
            beat,
            raw_baseline,
            required,
            source_overlap_ratio=source_overlap_ratio,
            transcript_duplicate_ratio=transcript_duplicate_ratio,
            score=settings.source_aligned_baseline_score,
        )
        baseline_counts[beat_id] = 1 if baseline is not None else 0
        if baseline is not None:
            built.append(baseline)
            built.sort(key=lambda row: (-row.score, len(row.components), row.shot_ids))
        options[beat_id] = built
        duration_diagnostics[beat_id] = duration_row

    legal_counts = {beat_id: len(candidate_rows[beat_id]) for beat_id in beat_ids}
    option_counts = {beat_id: len(options[beat_id]) for beat_id in beat_ids}
    scarce = [beat_id for beat_id in beat_ids if option_counts[beat_id] <= 1]
    diagnostics: dict[str, Any] = {
        "solver": "deterministic-constraint-backtracking-v1",
        "config": asdict(settings),
        "legal_candidate_count_by_beat": legal_counts,
        "semantic_candidate_count_by_beat": legal_counts,
        "source_aligned_baseline_option_count_by_beat": baseline_counts,
        "legal_option_count_by_beat": option_counts,
        "zero_semantic_candidate_beats": [
            beat_id for beat_id in beat_ids if legal_counts[beat_id] == 0
        ],
        "zero_legal_visual_option_beats": [
            beat_id for beat_id in beat_ids if option_counts[beat_id] == 0
        ],
        "scarce_beats": scarce,
        "duration_feasibility_by_beat": duration_diagnostics,
        "source_interval_conflicts": [
            conflict
            for beat_id in beat_ids
            for conflict in duration_diagnostics[beat_id][
                "candidate_source_interval_conflicts"
            ]
        ],
        "transcript_conflicts": [],
        "assignments_searched": 0,
        "search_stop_reason": "not_started",
        "search_exhausted": False,
        "global_feasible": False,
        "optimal_assignment_proven": False,
        "truly_no_global_feasible_assignment": False,
    }
    impossible = [beat_id for beat_id in beat_ids if not options[beat_id]]
    if impossible:
        diagnostics.update(
            {
                "beats_without_legal_assignment": impossible,
                "search_stop_reason": "beat_without_legal_single_or_compound_option",
                "search_exhausted": True,
                "truly_no_global_feasible_assignment": True,
            }
        )
        raise GlobalCandidateAssignmentError(diagnostics)

    return _search_assignments(
        beats,
        options,
        diagnostics,
        source_overlap_ratio=source_overlap_ratio,
        transcript_duplicate_ratio=transcript_duplicate_ratio,
        allow_source_reuse_beat_ids=frozenset(str(value) for value in allow_source_reuse_beat_ids),
        max_search_states=settings.max_search_states,
    )


def _build_options(
    beat: Mapping[str, str],
    candidates: Sequence[Mapping[str, Any]],
    required_duration: float,
    *,
    source_overlap_ratio: float,
    transcript_duplicate_ratio: float,
    max_compound_shots: int,
    minimum_component_duration: float = DEFAULT_MINIMUM_SEMANTIC_COMPONENT_DURATION,
) -> tuple[list[_AssignmentOption], dict[str, Any]]:
    options: list[_AssignmentOption] = []
    best_single = max((float(row["duration"]) for row in candidates), default=0.0)
    best_compound = 0.0
    rejection_counts = {
        "support_policy": 0,
        "source_interval_overlap": 0,
        "transcript_duplicate": 0,
        "duration_shortfall": 0,
        "component_duration_shortfall": 0,
    }
    for size in range(1, min(max_compound_shots, len(candidates)) + 1):
        for raw_group in itertools.combinations(candidates, size):
            group = _ordered_components(beat["beat_type"], raw_group)
            reason = _compound_rejection(
                beat["beat_type"],
                group,
                required_duration,
                source_overlap_ratio=source_overlap_ratio,
                transcript_duplicate_ratio=transcript_duplicate_ratio,
                minimum_component_duration=minimum_component_duration,
            )
            if reason:
                rejection_counts[reason] += 1
                continue
            available = sum(float(row["duration"]) for row in group)
            if size > 1:
                best_compound = max(best_compound, available)
            options.append(
                _AssignmentOption(
                    beat_id=beat["beat_id"],
                    components=tuple(_clone(row) for row in group),
                    required_duration=required_duration,
                    score=_option_score(
                        beat["beat_type"],
                        group,
                        required_duration,
                        minimum_component_duration=minimum_component_duration,
                    ),
                    minimum_component_duration=minimum_component_duration,
                )
            )
    options.sort(key=lambda row: (-row.score, len(row.components), row.shot_ids))
    pair_conflicts: list[dict[str, Any]] = []
    for left, right in itertools.combinations(candidates, 2):
        if str(left["source_id"]) != str(right["source_id"]):
            continue
        overlap = _source_interval_overlap_ratio(
            float(left["source_start"]),
            float(left["source_end"]),
            float(right["source_start"]),
            float(right["source_end"]),
        )
        if overlap >= source_overlap_ratio:
            pair_conflicts.append(
                {
                    "kind": "within_beat_source_interval_overlap",
                    "beat_id": beat["beat_id"],
                    "left_shot_id": str(left["shot_id"]),
                    "left_interval": [left["source_start"], left["source_end"]],
                    "right_shot_id": str(right["shot_id"]),
                    "right_interval": [right["source_start"], right["source_end"]],
                    "source_id": str(left["source_id"]),
                    "overlap_ratio": round(overlap, 6),
                }
            )
    return options, {
        "required_duration": round(required_duration, 6),
        "best_single_available_duration": round(best_single, 6),
        "single_duration_gap": round(max(0.0, required_duration - best_single), 6),
        "best_compound_available_duration": round(best_compound, 6),
        "compound_duration_gap": round(max(0.0, required_duration - best_compound), 6),
        "single_option_count": sum(len(row.components) == 1 for row in options),
        "compound_option_count": sum(len(row.components) > 1 for row in options),
        "rejected_combination_counts": rejection_counts,
        "candidate_source_interval_conflicts": pair_conflicts,
    }


def _build_source_aligned_baseline_option(
    beat: Mapping[str, str],
    raw_components: Sequence[Mapping[str, Any]],
    required_duration: float,
    *,
    source_overlap_ratio: float,
    transcript_duplicate_ratio: float,
    score: float,
) -> _AssignmentOption | None:
    if not raw_components:
        return None
    components = _validated_candidates(raw_components, beat["beat_id"])
    if any(
        str(row["support_mode"]) != SOURCE_ALIGNED_SUPPORT_MODE
        or row.get("source_aligned_baseline_component") is not True
        or row.get("direct_visual_evidence") is not False
        for row in components
    ):
        raise ValueError(
            f"{beat['beat_id']} source-aligned baseline components are not locally derived"
        )
    ordered = tuple(
        sorted(
            components,
            key=lambda row: (
                float(row["source_start"]),
                float(row["source_end"]),
                str(row["shot_id"]),
            ),
        )
    )
    for left, right in itertools.combinations(ordered, 2):
        if str(left["source_id"]) == str(right["source_id"]):
            overlap = _source_interval_overlap_ratio(
                float(left["source_start"]),
                float(left["source_end"]),
                float(right["source_start"]),
                float(right["source_end"]),
            )
            if overlap >= source_overlap_ratio:
                raise ValueError(
                    f"{beat['beat_id']} source-aligned baseline intervals overlap"
                )
        duplicate = _transcript_duplicate_score(
            str(left.get("transcript") or ""), str(right.get("transcript") or "")
        )
        if (
            left.get("transcript")
            and right.get("transcript")
            and duplicate >= transcript_duplicate_ratio
        ):
            raise ValueError(
                f"{beat['beat_id']} source-aligned baseline repeats transcript"
            )
    available = sum(float(row["duration"]) for row in ordered)
    tolerance = max(
        (float(row.get("frame_tolerance_seconds") or 0.0) for row in ordered),
        default=0.0,
    )
    if abs(available - required_duration) > max(1e-3, tolerance + 1e-6):
        raise ValueError(
            f"{beat['beat_id']} source-aligned baseline does not exactly cover beat duration"
        )
    return _AssignmentOption(
        beat_id=beat["beat_id"],
        components=tuple(_clone(row) for row in ordered),
        required_duration=required_duration,
        score=score,
        option_kind=SOURCE_ALIGNED_SUPPORT_MODE,
    )


def _search_assignments(
    beats: Sequence[Mapping[str, str]],
    options: Mapping[str, Sequence[_AssignmentOption]],
    diagnostics: dict[str, Any],
    *,
    source_overlap_ratio: float,
    transcript_duplicate_ratio: float,
    allow_source_reuse_beat_ids: frozenset[str],
    max_search_states: int,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    original_order = [row["beat_id"] for row in beats]
    search_order = sorted(
        original_order,
        key=lambda beat_id: (len(options[beat_id]), original_order.index(beat_id)),
    )
    maxima = {beat_id: max(row.score for row in options[beat_id]) for beat_id in search_order}
    best: dict[str, _AssignmentOption] | None = None
    best_score = -math.inf
    best_signature: tuple[tuple[str, ...], ...] | None = None
    selected: dict[str, _AssignmentOption] = {}
    source_conflicts: dict[tuple[Any, ...], dict[str, Any]] = {
        (
            str(row.get("beat_id") or ""),
            str(row.get("left_shot_id") or ""),
            str(row.get("right_shot_id") or ""),
            "within",
        ): dict(row)
        for row in diagnostics.get("source_interval_conflicts", [])
        if isinstance(row, Mapping)
    }
    transcript_conflicts: dict[tuple[Any, ...], dict[str, Any]] = {}
    stopped = False

    option_ids: dict[int, int] = {}
    option_by_id: dict[int, _AssignmentOption] = {}
    next_option_id = 0
    for beat_id in original_order:
        for option in options[beat_id]:
            option_ids[id(option)] = next_option_id
            option_by_id[next_option_id] = option
            next_option_id += 1
    conflict_ids: dict[int, set[int]] = {
        option_id: set() for option_id in option_by_id
    }
    conflict_details: dict[tuple[int, int], dict[str, Any]] = {}
    flat_options = list(option_by_id.items())
    for left_index, (left_id, left) in enumerate(flat_options):
        for right_id, right in flat_options[left_index + 1 :]:
            if left.beat_id == right.beat_id:
                continue
            conflict = _assignment_conflict(
                left,
                {right.beat_id: right},
                source_overlap_ratio=source_overlap_ratio,
                transcript_duplicate_ratio=transcript_duplicate_ratio,
                allow_source_reuse_beat_ids=allow_source_reuse_beat_ids,
            )
            if conflict is None:
                continue
            conflict_ids[left_id].add(right_id)
            conflict_ids[right_id].add(left_id)
            conflict_details[(min(left_id, right_id), max(left_id, right_id))] = conflict
    diagnostics["assignment_option_count"] = len(option_by_id)
    diagnostics["conflict_pairs_precomputed"] = len(conflict_details)
    selected_option_ids: set[int] = set()

    def signature(value: Mapping[str, _AssignmentOption]) -> tuple[tuple[str, ...], ...]:
        return tuple(value[beat_id].shot_ids for beat_id in original_order)

    baseline_seed: dict[str, _AssignmentOption] = {}
    for beat_id in original_order:
        baseline = next(
            (
                row
                for row in options[beat_id]
                if row.option_kind == SOURCE_ALIGNED_SUPPORT_MODE
            ),
            None,
        )
        if baseline is None:
            baseline_seed = {}
            break
        if _assignment_conflict(
            baseline,
            baseline_seed,
            source_overlap_ratio=source_overlap_ratio,
            transcript_duplicate_ratio=transcript_duplicate_ratio,
            allow_source_reuse_beat_ids=allow_source_reuse_beat_ids,
        ):
            baseline_seed = {}
            break
        baseline_seed[beat_id] = baseline
    if len(baseline_seed) == len(original_order):
        best = dict(baseline_seed)
        best_score = sum(row.score for row in baseline_seed.values())
        best_signature = signature(baseline_seed)
        diagnostics["baseline_initial_solution_used"] = True
        diagnostics["baseline_initial_solution_score"] = round(best_score, 6)
    else:
        diagnostics["baseline_initial_solution_used"] = False

    def visit(depth: int, score: float) -> None:
        nonlocal best, best_score, best_signature, stopped
        if stopped:
            return
        if depth == len(search_order):
            current_signature = signature(selected)
            if score > best_score + 1e-12 or (
                abs(score - best_score) <= 1e-12
                and (best_signature is None or current_signature < best_signature)
            ):
                best = dict(selected)
                best_score = score
                best_signature = current_signature
            return
        optimistic = score + sum(maxima[beat_id] for beat_id in search_order[depth:])
        if best is not None and optimistic < best_score - 1e-12:
            return
        beat_id = search_order[depth]
        for option in options[beat_id]:
            diagnostics["assignments_searched"] += 1
            if diagnostics["assignments_searched"] > max_search_states:
                stopped = True
                return
            option_id = option_ids[id(option)]
            conflicting_selected = conflict_ids[option_id] & selected_option_ids
            if conflicting_selected:
                prior_id = min(conflicting_selected)
                conflict = conflict_details[
                    (min(option_id, prior_id), max(option_id, prior_id))
                ]
                target = (
                    source_conflicts
                    if conflict["kind"] == "source_interval_overlap"
                    else transcript_conflicts
                )
                key = (
                    conflict["left_beat_id"],
                    conflict["left_shot_id"],
                    conflict["right_beat_id"],
                    conflict["right_shot_id"],
                )
                target.setdefault(key, conflict)
                continue
            selected[beat_id] = option
            selected_option_ids.add(option_id)
            visit(depth + 1, score + option.score)
            selected_option_ids.remove(option_id)
            selected.pop(beat_id, None)
            if stopped:
                return

    visit(0, 0.0)
    diagnostics["source_interval_conflicts"] = list(source_conflicts.values())[:200]
    diagnostics["transcript_conflicts"] = list(transcript_conflicts.values())[:200]
    diagnostics["search_order"] = search_order
    diagnostics["search_exhausted"] = not stopped
    diagnostics["search_stop_reason"] = (
        "max_search_states_reached" if stopped else "exhaustive_branch_and_bound_complete"
    )
    diagnostics["global_feasible"] = best is not None
    diagnostics["optimal_assignment_proven"] = best is not None and not stopped
    diagnostics["truly_no_global_feasible_assignment"] = best is None and not stopped
    if best is None:
        raise GlobalCandidateAssignmentError(diagnostics)
    assignments = [best[beat_id].to_dict() for beat_id in original_order]
    diagnostics["best_total_score"] = round(best_score, 6)
    diagnostics["selected_shots_by_beat"] = {
        row["beat_id"]: [item["shot_id"] for item in row["selected_shots"]]
        for row in assignments
    }
    return assignments, diagnostics


def _assignment_conflict(
    current: _AssignmentOption,
    selected: Mapping[str, _AssignmentOption],
    *,
    source_overlap_ratio: float,
    transcript_duplicate_ratio: float,
    allow_source_reuse_beat_ids: frozenset[str],
) -> dict[str, Any] | None:
    for prior_beat_id, prior_option in selected.items():
        for left in current.components:
            for right in prior_option.components:
                if (
                    current.beat_id not in allow_source_reuse_beat_ids
                    and prior_beat_id not in allow_source_reuse_beat_ids
                    and str(left["source_id"]) == str(right["source_id"])
                ):
                    overlap = _source_interval_overlap_ratio(
                        float(left["source_start"]),
                        float(left["source_end"]),
                        float(right["source_start"]),
                        float(right["source_end"]),
                    )
                    if overlap >= source_overlap_ratio:
                        return {
                            "kind": "source_interval_overlap",
                            "left_beat_id": current.beat_id,
                            "left_shot_id": str(left["shot_id"]),
                            "left_interval": [left["source_start"], left["source_end"]],
                            "right_beat_id": prior_beat_id,
                            "right_shot_id": str(right["shot_id"]),
                            "right_interval": [right["source_start"], right["source_end"]],
                            "source_id": str(left["source_id"]),
                            "overlap_ratio": round(overlap, 6),
                        }
                duplicate = _transcript_duplicate_score(
                    str(left.get("transcript") or ""),
                    str(right.get("transcript") or ""),
                )
                if (
                    left.get("transcript")
                    and right.get("transcript")
                    and duplicate >= transcript_duplicate_ratio
                ):
                    return {
                        "kind": "transcript_duplicate",
                        "left_beat_id": current.beat_id,
                        "left_shot_id": str(left["shot_id"]),
                        "right_beat_id": prior_beat_id,
                        "right_shot_id": str(right["shot_id"]),
                        "duplicate_score": round(duplicate, 6),
                    }
    return None


def _compound_rejection(
    beat_type: str,
    components: Sequence[Mapping[str, Any]],
    required_duration: float,
    *,
    source_overlap_ratio: float,
    transcript_duplicate_ratio: float,
    minimum_component_duration: float,
) -> str | None:
    modes = [str(row["support_mode"]) for row in components]
    if SOURCE_ALIGNED_SUPPORT_MODE in modes:
        return "support_policy"
    if beat_type in FACTUAL_BEAT_TYPES:
        allowed = {"direct_evidence", "contextual_illustration", "source_temporal_context"}
        if any(mode not in allowed for mode in modes):
            return "support_policy"
    if beat_type == TESTIMONIAL_BEAT_TYPE:
        allowed = {"speaker_attribution", "contextual_illustration", "direct_evidence"}
        if any(mode not in allowed for mode in modes):
            return "support_policy"
        if not ({"speaker_attribution", "direct_evidence"} & set(modes)):
            return "support_policy"
    for left, right in itertools.combinations(components, 2):
        if str(left["source_id"]) == str(right["source_id"]):
            overlap = _source_interval_overlap_ratio(
                float(left["source_start"]),
                float(left["source_end"]),
                float(right["source_start"]),
                float(right["source_end"]),
            )
            if overlap >= source_overlap_ratio:
                return "source_interval_overlap"
        duplicate = _transcript_duplicate_score(
            str(left.get("transcript") or ""), str(right.get("transcript") or "")
        )
        if (
            left.get("transcript")
            and right.get("transcript")
            and duplicate >= transcript_duplicate_ratio
        ):
            return "transcript_duplicate"
    if sum(float(row["duration"]) for row in components) + 1e-3 < required_duration:
        return "duration_shortfall"
    watchable_floor = min(
        minimum_component_duration, required_duration / len(components)
    )
    if any(float(row["duration"]) + 1e-6 < watchable_floor for row in components):
        return "component_duration_shortfall"
    return None


def _ordered_components(
    beat_type: str, components: Sequence[Mapping[str, Any]]
) -> tuple[Mapping[str, Any], ...]:
    support_order = {
        "speaker_attribution": 0 if beat_type == TESTIMONIAL_BEAT_TYPE else 1,
        "direct_evidence": 1 if beat_type == TESTIMONIAL_BEAT_TYPE else 0,
        "contextual_illustration": 2,
        "neutral_bridge": 3,
    }
    return tuple(
        sorted(
            components,
            key=lambda row: (
                support_order.get(str(row["support_mode"]), 9),
                -float(row["score"]),
                str(row["shot_id"]),
            ),
        )
    )


def _option_score(
    beat_type: str,
    components: Sequence[Mapping[str, Any]],
    required_duration: float,
    *,
    minimum_component_duration: float,
) -> float:
    allocations = allocate_component_durations(
        components,
        required_duration,
        minimum_component_duration=minimum_component_duration,
    )
    weighted = 0.0
    allocated_total = 0.0
    for row, allocated in zip(components, allocations):
        weighted += allocated * float(row["score"])
        allocated_total += allocated
    if allocated_total <= 0:
        return 0.0
    modes = {str(row["support_mode"]) for row in components}
    support_adjustment = 0.0
    if "direct_evidence" in modes:
        support_adjustment += 0.04
    if beat_type == TESTIMONIAL_BEAT_TYPE and "speaker_attribution" in modes:
        support_adjustment += 0.06
    if modes == {"contextual_illustration"}:
        support_adjustment -= 0.02
    score = (
        weighted / allocated_total
        + support_adjustment
        - 0.005 * (len(components) - 1)
    )
    return round(min(1.0, max(0.0, score)), 9)


def _validated_beat(row: Mapping[str, Any]) -> dict[str, str]:
    beat_id = str(row.get("beat_id") or "").strip()
    beat_type = str(row.get("beat_type") or row.get("type") or "").strip().casefold()
    requirement = str(row.get("visual_support_requirement") or "").strip().casefold()
    if not beat_id or not beat_type or not requirement:
        raise ValueError("global assignment beat specs require id, type, and support requirement")
    return {
        "beat_id": beat_id,
        "beat_type": beat_type,
        "visual_support_requirement": requirement,
    }


def _validated_candidates(
    rows: Sequence[Mapping[str, Any]], beat_id: str
) -> list[dict[str, Any]]:
    output: list[dict[str, Any]] = []
    seen: set[str] = set()
    required = {
        "shot_id",
        "source_id",
        "source_start",
        "source_end",
        "duration",
        "transcript",
        "support_mode",
        "score",
    }
    for raw in rows:
        if not isinstance(raw, Mapping) or not required.issubset(raw):
            raise ValueError(f"{beat_id} global assignment candidate metadata is incomplete")
        row = _clone(raw)
        shot_id = str(row["shot_id"]).strip()
        if not shot_id or shot_id in seen:
            raise ValueError(f"{beat_id} global assignment candidate IDs must be unique")
        start = _finite(row["source_start"], f"{shot_id}.source_start")
        end = _finite(row["source_end"], f"{shot_id}.source_end")
        duration = _positive_duration(row["duration"], f"{shot_id}.duration")
        score = _finite(row["score"], f"{shot_id}.score")
        if start < 0 or end <= start or abs(duration - (end - start)) > 0.01:
            raise ValueError(f"{shot_id} has invalid assignment source bounds")
        if not 0.0 <= score <= 1.0:
            raise ValueError(f"{shot_id} assignment score must be in [0, 1]")
        row.update(
            {
                "shot_id": shot_id,
                "source_id": str(row["source_id"]),
                "source_start": start,
                "source_end": end,
                "duration": duration,
                "score": score,
                "support_mode": str(row["support_mode"]).casefold(),
                "transcript": str(row.get("transcript") or ""),
            }
        )
        if row["support_mode"] == SOURCE_ALIGNED_SUPPORT_MODE:
            if (
                row.get("source_aligned_baseline_component") is not True
                or row.get("direct_visual_evidence") is not False
            ):
                raise ValueError(
                    f"{shot_id} source_aligned_original must be a locally derived baseline"
                )
        output.append(row)
        seen.add(shot_id)
    output.sort(key=lambda row: (-float(row["score"]), str(row["shot_id"])))
    return output


def _source_interval_overlap_ratio(
    left_start: float,
    left_end: float,
    right_start: float,
    right_end: float,
) -> float:
    intersection = max(0.0, min(left_end, right_end) - max(left_start, right_start))
    denominator = min(left_end - left_start, right_end - right_start)
    return intersection / denominator if denominator > 0 else 0.0


def _transcript_duplicate_score(left: str, right: str) -> float:
    left_norm = _normalize(left)
    right_norm = _normalize(right)
    if not left_norm or not right_norm:
        return 0.0
    if left_norm == right_norm:
        return 1.0
    sequence = SequenceMatcher(None, left_norm, right_norm, autojunk=False).ratio()
    left_units = set(left_norm.split())
    right_units = set(right_norm.split())
    if not left_units or not right_units:
        return sequence
    dice = 2.0 * len(left_units & right_units) / (len(left_units) + len(right_units))
    return max(sequence, dice)


def _normalize(value: str) -> str:
    text = unicodedata.normalize("NFKC", value).casefold()
    return re.sub(r"[^\w]+", " ", text, flags=re.UNICODE).strip()


def _finite(value: Any, label: str) -> float:
    if isinstance(value, bool):
        raise ValueError(f"{label} must be finite numeric")
    try:
        result = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{label} must be finite numeric") from exc
    if not math.isfinite(result):
        raise ValueError(f"{label} must be finite numeric")
    return result


def _positive_duration(value: Any, label: str) -> float:
    result = _finite(value, label)
    if result <= 0:
        raise ValueError(f"{label} must be positive")
    return result


def _component_capacity(row: Mapping[str, Any]) -> float:
    for key in ("duration", "available_duration"):
        if row.get(key) is not None:
            return _positive_duration(row[key], f"component.{key}")
    start = _finite(row.get("source_start", row.get("source_in")), "component.source_start")
    end = _finite(row.get("source_end", row.get("source_out")), "component.source_end")
    return _positive_duration(end - start, "component.duration")


def _clone(value: Any) -> Any:
    return json.loads(json.dumps(value, ensure_ascii=False))
