from __future__ import annotations

import math
from pathlib import Path
from typing import Any, Mapping, Sequence

from auto_video.multi_source.editing.assignment_schema import MultiSourceTimeline
from auto_video.multi_source.editing.common import (
    fingerprint,
    load_json,
    write_json_atomic,
)

from .foley import final_shot_rows


SLOW_MOTION_PLAN_SCHEMA_VERSION = "1.0.0"
SLOW_MOTION_POLICY_VERSION = (
    "sol-render-time-content-effect-selective-slow-motion-v1"
)
SLOW_MOTION_RENDER_POLICY_VERSION = (
    "duration-neutral-centered-motion-compensated-retime-v1"
)
SLOW_MOTION_SPEED_FACTORS = (0.5, 0.666667, 0.75)
MINIMUM_SLOW_MOTION_CLIP_SECONDS = 1.25
MAXIMUM_SLOW_MOTION_CLIP_SECONDS = 6.0


def maximum_slow_motion_events(duration_seconds: float) -> int:
    """Keep the treatment sparse while scaling gently with program length."""

    if not math.isfinite(duration_seconds) or duration_seconds <= 0:
        raise ValueError("slow-motion planning requires a positive duration")
    return min(5, max(1, math.ceil(duration_seconds / 60.0)))


def slow_motion_plan_response_schema(
    clip_ids: Sequence[str],
    *,
    maximum_events: int,
) -> dict[str, Any]:
    canonical = list(dict.fromkeys(str(value) for value in clip_ids))
    if not canonical or any(not value for value in canonical):
        raise ValueError("slow-motion planning requires final clip IDs")
    if maximum_events < 1:
        raise ValueError("slow-motion maximum_events must be positive")
    return {
        "type": "object",
        "additionalProperties": False,
        "required": ["events", "rationale"],
        "properties": {
            "events": {
                "type": "array",
                "maxItems": min(maximum_events, len(canonical)),
                "items": {
                    "type": "object",
                    "additionalProperties": False,
                    "required": [
                        "clip_id",
                        "action_label",
                        "speed_factor",
                        "purpose",
                        "confidence",
                        "rationale",
                    ],
                    "properties": {
                        "clip_id": {"type": "string", "enum": canonical},
                        "action_label": {
                            "type": "string",
                            "minLength": 1,
                            "maxLength": 160,
                        },
                        "speed_factor": {
                            "type": "number",
                            "enum": list(SLOW_MOTION_SPEED_FACTORS),
                        },
                        "purpose": {
                            "enum": [
                                "instructional_detail",
                                "action_climax",
                                "emotional_emphasis",
                            ]
                        },
                        "confidence": {
                            "type": "number",
                            "minimum": 0.75,
                            "maximum": 1.0,
                        },
                        "rationale": {
                            "type": "string",
                            "minLength": 1,
                            "maxLength": 280,
                        },
                    },
                },
            },
            "rationale": {"type": "string", "minLength": 1, "maxLength": 800},
        },
    }


def normalize_slow_motion_events(
    response: Mapping[str, Any],
    shot_rows: Sequence[Mapping[str, Any]],
    *,
    maximum_events: int,
) -> list[dict[str, Any]]:
    raw_events = response.get("events")
    if not isinstance(raw_events, list):
        raise ValueError("slow-motion response events must be an array")
    if len(raw_events) > maximum_events:
        raise ValueError("slow-motion response exceeds the sparse event limit")
    shot_by_clip = {str(value["clip_id"]): value for value in shot_rows}
    observed: set[str] = set()
    normalized: list[dict[str, Any]] = []
    for raw in raw_events:
        if not isinstance(raw, Mapping):
            raise ValueError("slow-motion event must be an object")
        clip_id = str(raw.get("clip_id") or "")
        shot = shot_by_clip.get(clip_id)
        if shot is None:
            raise ValueError(f"slow-motion event references unknown clip: {clip_id}")
        if clip_id in observed:
            raise ValueError(f"slow-motion clip is selected more than once: {clip_id}")
        observed.add(clip_id)
        duration = _finite_number(shot.get("timeline_end"), "timeline_end") - _finite_number(
            shot.get("timeline_start"), "timeline_start"
        )
        if not MINIMUM_SLOW_MOTION_CLIP_SECONDS <= duration <= MAXIMUM_SLOW_MOTION_CLIP_SECONDS:
            raise ValueError(
                f"slow-motion clip duration is outside the safe range: {clip_id}"
            )
        actions = [
            str(value).strip()
            for value in shot.get("actions", ())
            if str(value).strip()
        ]
        action_label = str(raw.get("action_label") or "").strip()
        action_by_key = {value.casefold(): value for value in actions}
        if action_label.casefold() not in action_by_key:
            raise ValueError(
                f"slow-motion action is not present in VLM evidence for {clip_id}"
            )
        visual_confidence = _finite_number(
            shot.get("visual_confidence"), "visual_confidence"
        )
        if visual_confidence < 0.7:
            raise ValueError(
                f"slow-motion clip lacks reliable visual analysis: {clip_id}"
            )
        speed = _finite_number(raw.get("speed_factor"), "speed_factor")
        speed = next(
            (
                allowed
                for allowed in SLOW_MOTION_SPEED_FACTORS
                if abs(speed - allowed) <= 1e-6
            ),
            0.0,
        )
        if speed == 0.0:
            raise ValueError("slow-motion speed_factor is not supported")
        confidence = _finite_number(raw.get("confidence"), "confidence")
        if not 0.75 <= confidence <= 1.0:
            raise ValueError("slow-motion confidence must be in [0.75, 1.0]")
        purpose = str(raw.get("purpose") or "")
        if purpose not in {
            "instructional_detail",
            "action_climax",
            "emotional_emphasis",
        }:
            raise ValueError("slow-motion purpose is unsupported")
        source_start = _finite_number(shot.get("source_in"), "source_in")
        source_end = _finite_number(shot.get("source_out"), "source_out")
        source_duration = source_end - source_start
        if source_duration <= 0 or abs(source_duration - duration) > 1e-4:
            raise ValueError("slow-motion source and timeline durations differ")
        effective_duration = source_duration * speed
        trim_each_side = (source_duration - effective_duration) / 2.0
        effective_start = source_start + trim_each_side
        effective_end = source_end - trim_each_side
        normalized.append(
            {
                "event_id": "",
                "clip_id": clip_id,
                "shot_id": str(shot["shot_id"]),
                "qualified_shot_id": str(shot["qualified_shot_id"]),
                "source_id": str(shot["source_id"]),
                "beat_id": str(shot["beat_id"]),
                "narration_unit_id": str(shot["narration_unit_id"]),
                "action_label": action_by_key[action_label.casefold()],
                "purpose": purpose,
                "speed_factor": speed,
                "confidence": round(confidence, 6),
                "rationale": str(raw.get("rationale") or "").strip(),
                "timeline_start": round(
                    _finite_number(shot.get("timeline_start"), "timeline_start"), 6
                ),
                "timeline_end": round(
                    _finite_number(shot.get("timeline_end"), "timeline_end"), 6
                ),
                "original_source_start": round(source_start, 6),
                "original_source_end": round(source_end, 6),
                "effective_source_start": round(effective_start, 6),
                "effective_source_end": round(effective_end, 6),
                "render_policy": SLOW_MOTION_RENDER_POLICY_VERSION,
            }
        )
    order = {str(value["clip_id"]): index for index, value in enumerate(shot_rows)}
    normalized.sort(key=lambda value: order[value["clip_id"]])
    for index, event in enumerate(normalized, 1):
        event["event_id"] = f"slow_motion_{index:04d}"
    return normalized


def load_or_plan_slow_motion(
    output_root: Path | str,
    *,
    timeline: MultiSourceTimeline,
    corpus: Any,
    beats: Any,
    planning_provider: Any,
    instruction: str,
    language: str,
    style: str,
    resume: bool = True,
) -> dict[str, Any]:
    """Plan sparse render-only retiming without mutating the final Timeline."""

    output = Path(output_root).expanduser().resolve()
    rows = final_shot_rows(timeline, corpus, beats)
    rows_by_clip = {clip.clip_id: clip for clip in timeline.clips}
    for row in rows:
        clip = rows_by_clip[str(row["clip_id"])]
        row["source_in"] = round(clip.source_in, 6)
        row["source_out"] = round(clip.source_out, 6)
    planner_identity = dict(planning_provider.identity())
    maximum_events = maximum_slow_motion_events(timeline.duration)
    input_fingerprint = fingerprint(
        {
            "policy_version": SLOW_MOTION_POLICY_VERSION,
            "render_policy_version": SLOW_MOTION_RENDER_POLICY_VERSION,
            "timeline_fingerprint": timeline.fingerprint,
            "final_selected_shots": rows,
            "planner": planner_identity,
            "instruction": instruction,
            "language": language,
            "style": style,
            "maximum_events": maximum_events,
        }
    )
    path = output / "slow_motion_plan.json"
    plan = (
        _load_valid_slow_motion_plan(
            path,
            expected_input_fingerprint=input_fingerprint,
            timeline=timeline,
        )
        if resume and path.is_file()
        else None
    )
    if plan is not None:
        return plan
    try:
        selected = planning_provider.plan_slow_motion_events(
            instruction=instruction,
            language=language,
            style=style,
            shots=rows,
            maximum_events=maximum_events,
        )
        events = normalize_slow_motion_events(
            selected,
            rows,
            maximum_events=maximum_events,
        )
        plan = {
            "schema_version": SLOW_MOTION_PLAN_SCHEMA_VERSION,
            "policy_version": SLOW_MOTION_POLICY_VERSION,
            "render_policy_version": SLOW_MOTION_RENDER_POLICY_VERSION,
            "status": "planned" if events else "no_events",
            "input_fingerprint": input_fingerprint,
            "timeline_fingerprint": timeline.fingerprint,
            "planner": planner_identity,
            "maximum_events": maximum_events,
            "events": events,
            "rationale": str(selected.get("rationale") or "").strip(),
            "failure": None,
            "invariants": _slow_motion_invariants(timeline, events),
        }
    except Exception as exc:  # optional render treatment fails closed
        plan = {
            "schema_version": SLOW_MOTION_PLAN_SCHEMA_VERSION,
            "policy_version": SLOW_MOTION_POLICY_VERSION,
            "render_policy_version": SLOW_MOTION_RENDER_POLICY_VERSION,
            "status": "planning_failed",
            "input_fingerprint": input_fingerprint,
            "timeline_fingerprint": timeline.fingerprint,
            "planner": planner_identity,
            "maximum_events": maximum_events,
            "events": [],
            "rationale": (
                "Slow-motion planning failed; render uses the unchanged normal-speed edit."
            ),
            "failure": {"type": type(exc).__name__, "message": str(exc)[:1000]},
            "invariants": _slow_motion_invariants(timeline, ()),
        }
    plan["fingerprint"] = fingerprint(plan)
    write_json_atomic(path, plan)
    return plan


def validate_slow_motion_plan_for_render(
    plan: Mapping[str, Any],
    timeline: MultiSourceTimeline,
) -> dict[str, dict[str, Any]]:
    if plan.get("schema_version") != SLOW_MOTION_PLAN_SCHEMA_VERSION:
        raise ValueError("unsupported slow-motion plan schema version")
    if plan.get("policy_version") != SLOW_MOTION_POLICY_VERSION:
        raise ValueError("unsupported slow-motion planning policy")
    if plan.get("render_policy_version") != SLOW_MOTION_RENDER_POLICY_VERSION:
        raise ValueError("unsupported slow-motion render policy")
    if plan.get("timeline_fingerprint") != timeline.fingerprint:
        raise ValueError("slow-motion plan Timeline fingerprint mismatch")
    declared = str(plan.get("fingerprint") or "")
    if declared != fingerprint(
        {key: value for key, value in plan.items() if key != "fingerprint"}
    ):
        raise ValueError("slow-motion plan fingerprint mismatch")
    status = str(plan.get("status") or "")
    if status not in {"planned", "no_events", "planning_failed"}:
        raise ValueError("slow-motion plan status is invalid")
    raw_events = plan.get("events")
    if not isinstance(raw_events, list):
        raise ValueError("slow-motion plan events must be an array")
    maximum_events = int(plan.get("maximum_events") or 0)
    if maximum_events != maximum_slow_motion_events(timeline.duration):
        raise ValueError("slow-motion sparse event limit mismatch")
    if len(raw_events) > maximum_events:
        raise ValueError("slow-motion plan exceeds sparse event limit")
    clip_by_id = {clip.clip_id: clip for clip in timeline.clips}
    result: dict[str, dict[str, Any]] = {}
    for raw in raw_events:
        if not isinstance(raw, Mapping):
            raise ValueError("slow-motion plan event must be an object")
        event = dict(raw)
        clip_id = str(event.get("clip_id") or "")
        clip = clip_by_id.get(clip_id)
        if clip is None or clip_id in result:
            raise ValueError("slow-motion plan has an unknown or duplicate clip")
        if (
            event.get("qualified_shot_id") != clip.qualified_shot_id
            or event.get("source_id") != clip.source_id
            or event.get("shot_id") != clip.shot_id
            or event.get("beat_id") != clip.beat_id
        ):
            raise ValueError("slow-motion event changed final shot identity")
        speed = _finite_number(event.get("speed_factor"), "speed_factor")
        if not any(abs(speed - value) <= 1e-6 for value in SLOW_MOTION_SPEED_FACTORS):
            raise ValueError("slow-motion render speed is unsupported")
        values = {
            "timeline_start": clip.timeline_in,
            "timeline_end": clip.timeline_out,
            "original_source_start": clip.source_in,
            "original_source_end": clip.source_out,
        }
        for key, expected in values.items():
            if abs(_finite_number(event.get(key), key) - expected) > 1e-5:
                raise ValueError(f"slow-motion event changed {key}")
        effective_start = _finite_number(
            event.get("effective_source_start"), "effective_source_start"
        )
        effective_end = _finite_number(
            event.get("effective_source_end"), "effective_source_end"
        )
        if (
            effective_start < clip.source_in - 1e-6
            or effective_end > clip.source_out + 1e-6
            or effective_end <= effective_start
        ):
            raise ValueError("slow-motion effective source range escapes selected shot")
        expected_duration = clip.duration * speed
        if abs((effective_end - effective_start) - expected_duration) > 2e-5:
            raise ValueError("slow-motion effective source duration is inconsistent")
        if event.get("render_policy") != SLOW_MOTION_RENDER_POLICY_VERSION:
            raise ValueError("slow-motion event render policy mismatch")
        result[clip_id] = event
    invariants = plan.get("invariants")
    if not isinstance(invariants, Mapping) or not all(
        bool(invariants.get(key))
        for key in (
            "timeline_unchanged",
            "total_duration_unchanged",
            "shot_count_unchanged",
            "shot_order_unchanged",
            "shot_identity_unchanged",
            "narration_and_subtitles_unchanged",
            "source_ranges_within_selected_shots",
        )
    ):
        raise ValueError("slow-motion plan invariants do not pass")
    return result


def _load_valid_slow_motion_plan(
    path: Path,
    *,
    expected_input_fingerprint: str,
    timeline: MultiSourceTimeline,
) -> dict[str, Any] | None:
    try:
        value = load_json(path)
        if not isinstance(value, Mapping):
            return None
        result = dict(value)
        if result.get("input_fingerprint") != expected_input_fingerprint:
            return None
        if result.get("status") == "planning_failed":
            return None
        validate_slow_motion_plan_for_render(result, timeline)
        return result
    except (OSError, TypeError, ValueError):
        return None


def _slow_motion_invariants(
    timeline: MultiSourceTimeline,
    events: Sequence[Mapping[str, Any]],
) -> dict[str, bool]:
    clip_by_id = {clip.clip_id: clip for clip in timeline.clips}
    in_range = True
    for event in events:
        clip = clip_by_id.get(str(event.get("clip_id") or ""))
        if clip is None:
            in_range = False
            break
        start = float(event.get("effective_source_start") or -1.0)
        end = float(event.get("effective_source_end") or -1.0)
        if start < clip.source_in - 1e-6 or end > clip.source_out + 1e-6:
            in_range = False
            break
    return {
        "timeline_unchanged": True,
        "total_duration_unchanged": True,
        "shot_count_unchanged": True,
        "shot_order_unchanged": True,
        "shot_identity_unchanged": True,
        "narration_and_subtitles_unchanged": True,
        "source_ranges_within_selected_shots": in_range,
    }


def _finite_number(value: Any, label: str) -> float:
    if isinstance(value, bool) or value is None:
        raise ValueError(f"{label} must be numeric")
    try:
        result = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{label} must be numeric") from exc
    if not math.isfinite(result):
        raise ValueError(f"{label} must be finite")
    return result
