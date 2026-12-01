from __future__ import annotations

import json
import os
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping

from .critic_schema import CriticIssue, CriticReport
from .editing_planner import shot_quality_score
from .narrative_schema import NarrativeBeat, NarrativeBeatDocument
from .semantic_broll import _baseline_only_context_shots
from .timeline_schema import Timeline, TimelineClip
from .visual_sequence import visual_source_repeats


_SELECTION_CONFIDENCE = re.compile(r"confidence\s+([0-9]+(?:\.[0-9]+)?)", re.IGNORECASE)


@dataclass(frozen=True)
class TimelineCriticConfig:
    low_selection_confidence: float = 0.55
    low_semantic_confidence: float = 0.65
    low_quality_score: float = 0.40
    repetition_window: int = 2


class TimelineCritic:
    name = "deterministic-timeline-critic-v1"

    def __init__(self, config: TimelineCriticConfig | None = None) -> None:
        self.config = config or TimelineCriticConfig()

    def evaluate(
        self,
        timeline: Mapping[str, Any] | Timeline,
        shot_catalog: Mapping[str, Any],
        narrative_beats: Mapping[str, Any] | NarrativeBeatDocument,
    ) -> CriticReport:
        timeline_doc = timeline if isinstance(timeline, Timeline) else Timeline.from_dict(timeline)
        beats_doc = (
            narrative_beats
            if isinstance(narrative_beats, NarrativeBeatDocument)
            else NarrativeBeatDocument.from_dict(narrative_beats)
        )
        shots = _index_shots(shot_catalog)
        beats = {beat.beat_id: beat for beat in beats_doc.beats}
        issues: list[CriticIssue] = []
        semantic_scores: list[float] = []
        duration_scores: list[float] = []
        quality_scores: list[float] = []
        repeated_clip_count = 0
        recent_clips: list[TimelineClip] = []
        beat_durations: dict[str, float] = {}
        for clip in timeline_doc.clips:
            beat_durations[clip.beat_id] = beat_durations.get(clip.beat_id, 0.0) + clip.duration
        duration_assessed: set[str] = set()

        for clip in timeline_doc.clips:
            beat = beats.get(clip.beat_id)
            shot = shots.get(clip.asset_id)
            if beat is None:
                _add_issue(
                    issues,
                    clip.clip_id,
                    "semantic_mismatch",
                    "high",
                    f"Timeline clip references unknown narrative beat {clip.beat_id}.",
                    "Remove the unexpected clip or restore a grounded beat mapping.",
                )
                continue
            if shot is None:
                _add_issue(
                    issues,
                    clip.clip_id,
                    "missing_evidence",
                    "high",
                    f"Asset {clip.asset_id} has no Shot Intelligence record.",
                    "Replace with a cataloged asset before any execution.",
                )
                semantic_scores.append(0.0)
                quality_scores.append(0.0)
            else:
                assessment = _semantic_assessment(beat, shot)
                semantic_scores.append(assessment["score"])
                self._semantic_issues(issues, clip, beat, assessment)
                quality_score = self._quality_issues(issues, clip, shot)
                quality_scores.append(quality_score)

            minimum = _minimum_duration(beat)
            beat_duration = beat_durations[clip.beat_id]
            duration_ratio = min(1.0, beat_duration / minimum)
            first_duration_assessment = clip.beat_id not in duration_assessed
            if first_duration_assessment:
                duration_scores.append(duration_ratio)
                duration_assessed.add(clip.beat_id)
            if beat_duration + 1e-6 < minimum and first_duration_assessment:
                severity = "high" if duration_ratio < 0.5 else "medium"
                _add_issue(
                    issues,
                    clip.clip_id,
                    "duration_shortfall",
                    severity,
                    f"Beat clips cover {beat_duration:.3f}s; beat type/importance requires at least "
                    f"{minimum:.3f}s for critic evaluation.",
                    "Extend within verified source bounds or replace with a longer relevant candidate.",
                )

            prior_index = next(
                (
                    index
                    for index in range(len(recent_clips) - 1, -1, -1)
                    if visual_source_repeats(recent_clips[index], clip)
                ),
                None,
            )
            if prior_index is not None:
                distance = len(recent_clips) - prior_index
                severity = "medium" if distance == 1 else "low"
                repeated_clip_count += 1
                _add_issue(
                    issues,
                    clip.clip_id,
                    "visual_repetition",
                    severity,
                    f"Clip {clip.clip_id} replays source frames used within "
                    f"{distance} prior clip(s).",
                    "Replace with a semantically valid alternative that preserves beat evidence.",
                )
            recent_clips.append(clip)
            recent_clips = recent_clips[-self.config.repetition_window :]

        actual_beats = {clip.beat_id for clip in timeline_doc.clips}
        expected_beats = {beat.beat_id for beat in beats_doc.beats}
        for beat_id in sorted(expected_beats - actual_beats):
            _add_issue(
                issues,
                "timeline",
                "missing_evidence",
                "high",
                f"Narrative beat {beat_id} has no timeline clip.",
                "Add one grounded clip for the missing beat before rendering.",
            )

        coverage = len(expected_beats & actual_beats) / len(expected_beats)
        diversity = 1.0 - repeated_clip_count / max(1, len(timeline_doc.clips))
        overall = _overall_score(
            semantic_scores, duration_scores, quality_scores, coverage, diversity
        )
        report = CriticReport(
            timeline_id=timeline_doc.timeline_id,
            overall_score=_round(overall),
            issues=tuple(issues),
        )
        report.validate()
        return report

    def _semantic_issues(
        self,
        issues: list[CriticIssue],
        clip: TimelineClip,
        beat: NarrativeBeat,
        assessment: Mapping[str, Any],
    ) -> None:
        support_mode = _assignment_support_mode(clip.reason)
        policy_covered = (
            beat.type == "quotation_or_testimonial"
            and support_mode in {"speaker_attribution", "contextual_illustration"}
        ) or (
            beat.type in {"factual_event", "biographical_fact"}
            and beat.visual_support_requirement == "contextual_support_allowed"
            and support_mode == "contextual_illustration"
        ) or (
            beat.type in {"opinion_or_evaluation", "emotional_statement", "rhetorical_statement"}
            and support_mode == "contextual_illustration"
        ) or (
            beat.type == "narrative_transition" and support_mode == "neutral_bridge"
        )
        missing_entities = [] if policy_covered else assessment["missing_entities"]
        missing_actions = [] if policy_covered else assessment["missing_actions"]
        if missing_entities or missing_actions:
            evidence: list[str] = []
            if missing_entities:
                evidence.append("entities=" + ", ".join(missing_entities))
            if missing_actions:
                evidence.append("actions=" + ", ".join(missing_actions))
            severity = "high" if missing_entities else "medium"
            _add_issue(
                issues,
                clip.clip_id,
                "missing_evidence",
                severity,
                "Required visual evidence is absent: " + "; ".join(evidence) + ".",
                "Replace with a candidate that visibly contains the missing evidence.",
            )
        scene_mismatch = bool(assessment["scene_mismatch"])
        violations = assessment["negative_violations"]
        if scene_mismatch or violations:
            details: list[str] = []
            if scene_mismatch:
                details.append(
                    "shot scene does not match preferred scenes "
                    + ", ".join(assessment["preferred_scenes"])
                )
            if violations:
                details.append("negative constraints violated: " + ", ".join(violations))
            severity = "high" if violations else "medium"
            _add_issue(
                issues,
                clip.clip_id,
                "semantic_mismatch",
                severity,
                "; ".join(details) + ".",
                "Replace with a candidate compatible with the beat scene and negative constraints.",
            )

    def _quality_issues(
        self,
        issues: list[CriticIssue],
        clip: TimelineClip,
        shot: Mapping[str, Any],
    ) -> float:
        semantic_confidence = _clamp(float(shot.get("confidence") or 0.0))
        local_quality = shot_quality_score(shot)
        selection_confidence = _selection_confidence(clip.reason)
        evidence: list[str] = []
        severity = "low"
        if semantic_confidence < self.config.low_semantic_confidence:
            evidence.append(f"shot semantic confidence={semantic_confidence:.3f}")
            severity = "high" if semantic_confidence < 0.40 else "medium"
        if local_quality < self.config.low_quality_score:
            evidence.append(f"local image quality={local_quality:.3f}")
            if local_quality < 0.25:
                severity = "high"
            elif severity == "low":
                severity = "medium"
        if (
            selection_confidence is not None
            and selection_confidence < self.config.low_selection_confidence
        ):
            evidence.append(f"B-roll selection confidence={selection_confidence:.3f}")
            if selection_confidence < 0.35:
                severity = "high"
            elif severity == "low":
                severity = "medium"
        if evidence:
            _add_issue(
                issues,
                clip.clip_id,
                "quality_issue",
                severity,
                "; ".join(evidence) + ".",
                "Prefer a higher-confidence, visually usable candidate or keep for manual review.",
            )
        selection_component = (
            selection_confidence if selection_confidence is not None else semantic_confidence
        )
        return _clamp(
            0.45 * semantic_confidence
            + 0.35 * local_quality
            + 0.20 * selection_component
        )


def write_critic_report(path: Path, report: CriticReport | Mapping[str, Any]) -> Path:
    path = path.expanduser().resolve()
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = report.to_dict() if isinstance(report, CriticReport) else dict(report)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2),
        encoding="utf-8",
        newline="\n",
    )
    os.replace(temporary, path)
    return path


def _semantic_assessment(
    beat: NarrativeBeat, shot: Mapping[str, Any]
) -> dict[str, Any]:
    requirements = beat.visual_requirements
    entities = shot.get("entities") if isinstance(shot.get("entities"), dict) else {}
    entity_blob = " ".join(
        [
            *[str(value) for value in entities.get("people", [])],
            *[str(value) for value in entities.get("objects", [])],
            *[str(value) for value in entities.get("locations", [])],
            str(shot.get("ocr_text") or ""),
            str(shot.get("visual_description") or ""),
        ]
    )
    action_blob = " ".join(
        [
            *[str(value) for value in shot.get("actions", [])],
            str(shot.get("visual_description") or ""),
            str(shot.get("scene_type") or ""),
        ]
    )
    scene_blob = " ".join(
        [
            str(shot.get("scene_type") or ""),
            str(shot.get("visual_description") or ""),
        ]
    )
    missing_entities = [
        value for value in requirements.required_entities if not _relaxed_match(value, entity_blob)
    ]
    missing_actions = [
        value for value in requirements.required_actions if not _relaxed_match(value, action_blob)
    ]
    preferred_scenes = list(requirements.preferred_scene_types)
    scene_mismatch = bool(preferred_scenes) and not any(
        _relaxed_match(value, scene_blob) for value in preferred_scenes
    )
    violations = [
        value
        for value in requirements.negative_constraints
        if _negative_constraint_violated(value, shot, entity_blob, action_blob, scene_blob)
    ]
    components: list[float] = []
    if requirements.required_entities:
        components.append(
            1.0 - len(missing_entities) / len(requirements.required_entities)
        )
    if requirements.required_actions:
        components.append(1.0 - len(missing_actions) / len(requirements.required_actions))
    if preferred_scenes:
        components.append(0.0 if scene_mismatch else 1.0)
    if requirements.negative_constraints:
        components.append(1.0 - len(violations) / len(requirements.negative_constraints))
    return {
        "score": sum(components) / len(components) if components else 1.0,
        "missing_entities": missing_entities,
        "missing_actions": missing_actions,
        "preferred_scenes": preferred_scenes,
        "scene_mismatch": scene_mismatch,
        "negative_violations": violations,
    }


def _negative_constraint_violated(
    constraint: str,
    shot: Mapping[str, Any],
    entity_blob: str,
    action_blob: str,
    scene_blob: str,
) -> bool:
    normalized = _normalize(constraint)
    forbidden = normalized[3:] if normalized.startswith("no ") else normalized
    entities = shot.get("entities") if isinstance(shot.get("entities"), dict) else {}
    if forbidden in {"stable person", "person", "people"}:
        return bool(entities.get("people"))
    return _relaxed_match(forbidden, f"{entity_blob} {action_blob} {scene_blob}")


def _assignment_support_mode(reason: str) -> str:
    match = re.search(r"support_mode=([a-z_]+)", str(reason).casefold())
    return match.group(1) if match else ""


def _relaxed_match(required: str, observed: str) -> bool:
    required_normalized = _normalize(required)
    observed_normalized = _normalize(observed)
    if not required_normalized or required_normalized == "unknown":
        return True
    if required_normalized in observed_normalized:
        return True
    required_tokens = _tokens(required_normalized)
    observed_tokens = _tokens(observed_normalized)
    if not required_tokens:
        return False
    overlap = len(required_tokens & observed_tokens) / len(required_tokens)
    return overlap >= 0.6


def _tokens(value: str) -> set[str]:
    stop = {"a", "an", "the", "in", "on", "at", "of", "to", "during", "and"}
    return {token for token in value.split() if len(token) > 1 and token not in stop}


def _normalize(value: Any) -> str:
    text = re.sub(r"[^a-z0-9]+", " ", str(value).casefold())
    return " ".join(text.split())


def _minimum_duration(beat: NarrativeBeat) -> float:
    if beat.type in {"transition", "narrative_transition"}:
        return 1.0
    if beat.importance >= 0.8:
        return 3.0
    return 2.0


def _selection_confidence(reason: str) -> float | None:
    match = _SELECTION_CONFIDENCE.search(reason)
    return _clamp(float(match.group(1))) if match else None


def _index_shots(catalog: Mapping[str, Any]) -> dict[str, Mapping[str, Any]]:
    rows = catalog.get("shots")
    if not isinstance(rows, list) or not rows:
        raise ValueError("shot catalog requires non-empty shots array")
    output: dict[str, Mapping[str, Any]] = {}
    for row in rows:
        if not isinstance(row, dict):
            raise ValueError("shot catalog entries must be objects")
        shot_id = str(row.get("shot_id") or "").strip()
        if not shot_id or shot_id in output:
            raise ValueError("shot catalog requires unique non-empty shot_id values")
        output[shot_id] = row
    for shot_id, row in _baseline_only_context_shots(catalog).items():
        if shot_id in output:
            raise ValueError(
                f"critic shot {shot_id} is both active and baseline-only"
            )
        output[shot_id] = row
    return output


def _add_issue(
    issues: list[CriticIssue],
    clip_id: str,
    issue_type: str,
    severity: str,
    evidence: str,
    suggested_action: str,
) -> None:
    issues.append(
        CriticIssue(
            issue_id=f"issue_{len(issues) + 1:04d}",
            clip_id=clip_id,
            type=issue_type,
            severity=severity,
            evidence=evidence,
            suggested_action=suggested_action,
        )
    )


def _overall_score(
    semantic: list[float],
    duration: list[float],
    quality: list[float],
    coverage: float,
    diversity: float,
) -> float:
    semantic_score = sum(semantic) / len(semantic) if semantic else 0.0
    duration_score = sum(duration) / len(duration) if duration else 0.0
    quality_score = sum(quality) / len(quality) if quality else 0.0
    return _clamp(
        0.30 * semantic_score
        + 0.20 * duration_score
        + 0.15 * diversity
        + 0.20 * coverage
        + 0.15 * quality_score
    )


def _clamp(value: float) -> float:
    return max(0.0, min(1.0, float(value)))


def _round(value: float) -> float:
    return round(float(value), 6)
