from __future__ import annotations

import json
import math
import os
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Mapping, Protocol, runtime_checkable

from .edit_schema import (
    DurationStrategy,
    EditDecision,
    EditDecisionDocument,
    EditingAction,
    EditSequenceDocument,
    EditSequenceItem,
)
from .narrative_schema import NarrativeBeat, NarrativeBeatDocument


@runtime_checkable
class EditorPlanner(Protocol):
    name: str

    def plan(self, alignment_plan: Mapping[str, Any]) -> list[EditDecision]:
        ...


@dataclass(frozen=True)
class SequencePlannerConfig:
    duplicate_penalty: float = 0.65
    recent_reuse_penalty: float = 0.25
    low_confidence_penalty: float = 0.40
    short_non_transition_penalty: float = 0.35
    low_alignment_threshold: float = 0.20
    low_alignment_penalty: float = 0.50
    continuity_bonus: float = 0.05
    recent_window: int = 2

    def validate(self) -> None:
        values = asdict(self)
        if any(not math.isfinite(float(value)) or float(value) < 0 for value in values.values()):
            raise ValueError("sequence planner config values must be finite and non-negative")
        if self.recent_window < 1:
            raise ValueError("recent_window must be positive")
        if self.low_alignment_threshold <= 0:
            raise ValueError("low_alignment_threshold must be positive")


class GlobalSequencePlanner:
    name = "deterministic-global-sequence-v1"

    def __init__(
        self,
        narrative_beats: NarrativeBeatDocument,
        shot_catalog: Mapping[str, Any],
        *,
        config: SequencePlannerConfig | None = None,
    ) -> None:
        self.narrative_beats = narrative_beats
        self.beats = {beat.beat_id: beat for beat in narrative_beats.beats}
        self.shots = _index_by_id(shot_catalog.get("shots"), "shot_id", "shot catalog")
        self.config = config or SequencePlannerConfig()
        self.config.validate()

    def plan(self, alignment_plan: Mapping[str, Any]) -> EditSequenceDocument:
        alignments = alignment_plan.get("alignments")
        if not isinstance(alignments, list) or not alignments:
            raise ValueError("alignment plan requires a non-empty alignments array")
        items: list[EditSequenceItem] = []
        recent_shots: list[str] = []
        previous_shot: Mapping[str, Any] | None = None
        for order, alignment in enumerate(alignments, start=1):
            if not isinstance(alignment, dict):
                raise ValueError("alignment entries must be objects")
            beat_id = str(alignment.get("beat_id") or "")
            if beat_id not in self.beats:
                raise ValueError(f"alignment references unknown beat {beat_id!r}")
            beat = self.beats[beat_id]
            ranked = _candidate_rows(alignment)
            scored: list[tuple[float, Mapping[str, Any], dict[str, float]]] = []
            for candidate in ranked:
                shot_id = str(candidate.get("shot_id") or "")
                if shot_id not in self.shots:
                    raise ValueError(f"candidate references unknown shot {shot_id!r}")
                shot = self.shots[shot_id]
                components = self._sequence_score(
                    beat,
                    candidate,
                    shot,
                    previous_shot=previous_shot,
                    recent_shots=recent_shots,
                )
                scored.append((components["final"], candidate, components))
            scored.sort(
                key=lambda row: (
                    -row[0],
                    -float(row[1].get("score", 0.0)),
                    str(row[1].get("shot_id") or ""),
                )
            )
            if not scored:
                raise ValueError(f"alignment beat {beat_id} has no selectable candidates")
            _, selected_candidate, components = scored[0]
            selected_id = str(selected_candidate["shot_id"])
            items.append(
                EditSequenceItem(
                    beat_id=beat_id,
                    selected_shot=selected_id,
                    order=order,
                    selection_reason=_sequence_reason(components),
                )
            )
            recent_shots.append(selected_id)
            recent_shots = recent_shots[-self.config.recent_window :]
            previous_shot = self.shots[selected_id]
        return EditSequenceDocument(
            sequence=tuple(items),
            planner={"name": self.name, "config": asdict(self.config)},
        )

    def _sequence_score(
        self,
        beat: NarrativeBeat,
        candidate: Mapping[str, Any],
        shot: Mapping[str, Any],
        *,
        previous_shot: Mapping[str, Any] | None,
        recent_shots: list[str],
    ) -> dict[str, float]:
        alignment_score = _clamp(float(candidate.get("score", 0.0)))
        quality = shot_quality_score(shot)
        semantic_confidence = _clamp(float(shot.get("confidence", 0.0)))
        base = 0.65 * alignment_score + 0.20 * quality + 0.15 * semantic_confidence
        duplicate_penalty = 0.0
        recent_penalty = 0.0
        low_confidence_penalty = 0.0
        short_penalty = 0.0
        misalignment_penalty = 0.0
        continuity_bonus = 0.0
        shot_id = str(shot.get("shot_id") or "")
        if recent_shots and shot_id == recent_shots[-1]:
            duplicate_penalty = self.config.duplicate_penalty
        elif shot_id in recent_shots:
            recent_penalty = self.config.recent_reuse_penalty
        if semantic_confidence < 0.5:
            low_confidence_penalty = (0.5 - semantic_confidence) * self.config.low_confidence_penalty
        duration = float(shot.get("duration", 0.0))
        if beat.type not in {"transition", "narrative_transition"} and duration < 0.5:
            short_penalty = self.config.short_non_transition_penalty
        if alignment_score < self.config.low_alignment_threshold:
            shortfall = (
                self.config.low_alignment_threshold - alignment_score
            ) / self.config.low_alignment_threshold
            misalignment_penalty = shortfall * self.config.low_alignment_penalty
        if previous_shot is not None and _scene_family(previous_shot) == _scene_family(shot):
            continuity_bonus = self.config.continuity_bonus
        final = _clamp(
            base
            + continuity_bonus
            - duplicate_penalty
            - recent_penalty
            - low_confidence_penalty
            - short_penalty
            - misalignment_penalty
        )
        return {
            "alignment": _round(alignment_score),
            "quality": _round(quality),
            "semantic_confidence": _round(semantic_confidence),
            "continuity_bonus": _round(continuity_bonus),
            "duplicate_penalty": _round(duplicate_penalty),
            "recent_reuse_penalty": _round(recent_penalty),
            "low_confidence_penalty": _round(low_confidence_penalty),
            "short_non_transition_penalty": _round(short_penalty),
            "misalignment_penalty": _round(misalignment_penalty),
            "final": _round(final),
        }


class RuleBasedEditorPlanner:
    name = "deterministic-editor-planner-v1"

    def __init__(
        self,
        narrative_beats: NarrativeBeatDocument,
        shot_catalog: Mapping[str, Any],
        *,
        sequence_planner: GlobalSequencePlanner | None = None,
    ) -> None:
        self.narrative_beats = narrative_beats
        self.beats = {beat.beat_id: beat for beat in narrative_beats.beats}
        self.shot_catalog = shot_catalog
        self.shots = _index_by_id(shot_catalog.get("shots"), "shot_id", "shot catalog")
        self.sequence_planner = sequence_planner or GlobalSequencePlanner(
            narrative_beats, shot_catalog
        )
        self.last_sequence: EditSequenceDocument | None = None

    def plan(self, alignment_plan: Mapping[str, Any]) -> list[EditDecision]:
        sequence = self.sequence_planner.plan(alignment_plan)
        self.last_sequence = sequence
        alignments = _index_by_id(
            alignment_plan.get("alignments"), "beat_id", "alignment plan"
        )
        decisions: list[EditDecision] = []
        previous_shot: Mapping[str, Any] | None = None
        for item in sequence.sequence:
            beat = self.beats[item.beat_id]
            shot = self.shots[item.selected_shot]
            alignment = alignments[item.beat_id]
            selected_candidate = _candidate_by_shot(alignment, item.selected_shot)
            role = _assign_role(beat, shot)
            duration = _duration_strategy(beat, shot, role)
            actions = _editing_actions(
                beat,
                shot,
                role,
                previous_shot=previous_shot,
            )
            transition_reason = _transition_reason(
                beat,
                shot,
                role,
                previous_shot=previous_shot,
            )
            confidence = _decision_confidence(
                beat,
                shot,
                alignment,
                selected_candidate,
            )
            decisions.append(
                EditDecision(
                    edit_id=f"edit_{len(decisions) + 1:04d}",
                    beat_id=beat.beat_id,
                    shot_id=item.selected_shot,
                    role=role,
                    duration_strategy=duration,
                    editing_actions=tuple(actions),
                    transition_reason=transition_reason,
                    confidence=confidence,
                )
            )
            previous_shot = shot
        return decisions

    def plan_documents(
        self,
        alignment_plan: Mapping[str, Any],
        *,
        source_alignment_plan: str = "",
    ) -> tuple[EditSequenceDocument, EditDecisionDocument]:
        decisions = self.plan(alignment_plan)
        if self.last_sequence is None:
            raise RuntimeError("sequence planner did not produce a sequence")
        sequence = EditSequenceDocument(
            sequence=self.last_sequence.sequence,
            source_alignment_plan=source_alignment_plan,
            planner=self.last_sequence.planner,
        )
        document = EditDecisionDocument(
            decisions=tuple(decisions),
            source_alignment_plan=source_alignment_plan,
            planner={
                "name": self.name,
                "sequence_planner": self.sequence_planner.name,
                "executor_status": "not_implemented",
            },
        )
        return sequence, document


def write_edit_json(path: Path, data: Mapping[str, Any]) -> Path:
    path = path.expanduser().resolve()
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(data, ensure_ascii=False, indent=2),
        encoding="utf-8",
        newline="\n",
    )
    os.replace(temporary, path)
    return path


def shot_quality_score(shot: Mapping[str, Any]) -> float:
    quality = shot.get("quality") if isinstance(shot.get("quality"), dict) else {}
    sharpness = max(0.0, float(quality.get("sharpness") or 0.0))
    brightness = _clamp(float(quality.get("brightness") or 0.0) / 255.0)
    raw_blur = quality.get("blur_score")
    blur_score = _clamp(float(raw_blur) if raw_blur is not None else 1.0)
    sharpness_score = sharpness / (sharpness + 500.0) if sharpness else 0.0
    exposure_score = 1.0 - min(1.0, abs(brightness - 0.5) / 0.5)
    clarity_score = 1.0 - blur_score
    return _clamp((sharpness_score + exposure_score + clarity_score) / 3.0)


def _assign_role(beat: NarrativeBeat, shot: Mapping[str, Any]) -> str:
    scene = str(shot.get("scene_type") or "").casefold()
    actions = " ".join(str(value) for value in shot.get("actions", [])).casefold()
    if beat.type in {"transition", "narrative_transition"}:
        return "transition"
    if any(
        token in f"{scene} {actions}"
        for token in ("speaking", "speech", "interview", "debate", "talking")
    ):
        return "a_roll"
    if "transition" in scene:
        return "transition"
    if any(
        token in scene
        for token in ("establishing", "aerial", "exterior", "cityscape", "landscape")
    ):
        return "establishing"
    return "b_roll"


def _duration_strategy(
    beat: NarrativeBeat, shot: Mapping[str, Any], role: str
) -> DurationStrategy:
    if role == "transition":
        preferred = 1.5
        rule = "transition beat uses the 1-2 second target range"
    elif beat.importance >= 0.8 or role == "a_roll":
        preferred = 4.0
        rule = "high-information beat uses the 3-5 second target range"
    else:
        preferred = 3.0
        rule = "normal beat uses the 2-4 second target range"
    source_duration = float(shot.get("duration", 0.0))
    if source_duration and source_duration < preferred:
        rule += (
            f"; source shot is only {source_duration:.3f}s, so the future executor must "
            "not overrun media and must hold, combine, or request another shot"
        )
    return DurationStrategy(preferred_duration=preferred, reason=rule)


def _editing_actions(
    beat: NarrativeBeat,
    shot: Mapping[str, Any],
    role: str,
    *,
    previous_shot: Mapping[str, Any] | None,
) -> list[EditingAction]:
    actions: list[EditingAction] = []
    if previous_shot is None:
        actions.append(EditingAction("hold", "Open on the selected shot without a preceding cut."))
    elif previous_shot.get("shot_id") != shot.get("shot_id"):
        actions.append(
            EditingAction("cut", "Change shots at the beat boundary selected by the sequence planner.")
        )
    else:
        actions.append(EditingAction("hold", "Continue the same shot because no safer alternative won."))
        actions.append(
            EditingAction("zoom", "Add restrained visual variation to an unavoidable repeated shot.")
        )
    if role == "a_roll" and not actions:
        actions.append(EditingAction("hold", "Preserve readable speaking footage."))
    if _same_people(previous_shot, shot) and _looks_static(shot) and beat.importance < 0.9:
        if not any(action.type == "zoom" for action in actions):
            actions.append(
                EditingAction(
                    "zoom",
                    "Limit prolonged static framing of the same person with a restrained push-in.",
                )
            )
    return actions


def _transition_reason(
    beat: NarrativeBeat,
    shot: Mapping[str, Any],
    role: str,
    *,
    previous_shot: Mapping[str, Any] | None,
) -> str:
    if previous_shot is None:
        return "Opening decision for the first narrative beat."
    if role == "transition":
        return "Narrative transition beat calls for a short visual bridge between topics."
    if previous_shot.get("shot_id") == shot.get("shot_id"):
        return "Same-shot continuation was retained because alternate candidates scored lower."
    if _scene_family(previous_shot) == _scene_family(shot):
        return "Cut changes the shot while preserving scene continuity."
    return "Cut introduces the visual context required by the next narrative beat."


def _decision_confidence(
    beat: NarrativeBeat,
    shot: Mapping[str, Any],
    alignment: Mapping[str, Any],
    selected_candidate: Mapping[str, Any],
) -> float:
    alignment_confidence = _clamp(float(alignment.get("confidence", 0.0)))
    candidate_score = _clamp(float(selected_candidate.get("score", 0.0)))
    semantic_confidence = _clamp(float(shot.get("confidence", 0.0)))
    quality = shot_quality_score(shot)
    confidence = (
        0.35 * alignment_confidence
        + 0.25 * candidate_score
        + 0.20 * semantic_confidence
        + 0.10 * quality
        + 0.10 * beat.importance
    )
    return _round(_clamp(confidence))


def _candidate_rows(alignment: Mapping[str, Any]) -> list[Mapping[str, Any]]:
    rows = alignment.get("ranked_candidates")
    if isinstance(rows, list) and rows:
        return [row for row in rows if isinstance(row, dict) and row.get("shot_id")]
    selected = alignment.get("selected_shot")
    if selected:
        return [
            {
                "shot_id": str(selected),
                "score": float(alignment.get("confidence", 0.0)),
                "semantic_score": 0.0,
            }
        ]
    return []


def _candidate_by_shot(
    alignment: Mapping[str, Any], shot_id: str
) -> Mapping[str, Any]:
    for candidate in _candidate_rows(alignment):
        if str(candidate.get("shot_id")) == shot_id:
            return candidate
    raise ValueError(f"selected sequence shot {shot_id} is missing from alignment candidates")


def _index_by_id(value: Any, key: str, label: str) -> dict[str, Mapping[str, Any]]:
    if not isinstance(value, list):
        raise ValueError(f"{label} must be an array")
    output: dict[str, Mapping[str, Any]] = {}
    for row in value:
        if not isinstance(row, dict):
            raise ValueError(f"{label} entries must be objects")
        identifier = str(row.get(key) or "").strip()
        if not identifier or identifier in output:
            raise ValueError(f"{label} requires unique non-empty {key} values")
        output[identifier] = row
    return output


def _sequence_reason(components: Mapping[str, float]) -> str:
    return (
        f"alignment={components['alignment']:.3f}; quality={components['quality']:.3f}; "
        f"semantic_confidence={components['semantic_confidence']:.3f}; "
        f"continuity_bonus={components['continuity_bonus']:.3f}; "
        f"duplicate_penalty={components['duplicate_penalty']:.3f}; "
        f"recent_reuse_penalty={components['recent_reuse_penalty']:.3f}; "
        f"low_confidence_penalty={components['low_confidence_penalty']:.3f}; "
        f"short_non_transition_penalty={components['short_non_transition_penalty']:.3f}; "
        f"misalignment_penalty={components['misalignment_penalty']:.3f}; "
        f"final={components['final']:.3f}"
    )


def _scene_family(shot: Mapping[str, Any]) -> str:
    scene = str(shot.get("scene_type") or "unknown").casefold()
    for family in ("transition", "debate", "interview", "campaign", "aircraft", "archival"):
        if family in scene or family in str(shot.get("visual_description") or "").casefold():
            return family
    return scene


def _same_people(
    left: Mapping[str, Any] | None, right: Mapping[str, Any]
) -> bool:
    if left is None:
        return False
    left_entities = left.get("entities") if isinstance(left.get("entities"), dict) else {}
    right_entities = right.get("entities") if isinstance(right.get("entities"), dict) else {}
    left_people = {str(value).casefold() for value in left_entities.get("people", [])}
    right_people = {str(value).casefold() for value in right_entities.get("people", [])}
    return bool(left_people & right_people)


def _looks_static(shot: Mapping[str, Any]) -> bool:
    camera = shot.get("camera") if isinstance(shot.get("camera"), dict) else {}
    motion = str(camera.get("camera_motion") or "unknown").casefold()
    actions = " ".join(str(value) for value in shot.get("actions", [])).casefold()
    moving_actions = ("walking", "running", "speaking", "turning", "moving")
    return motion in {"unknown", "static", "locked-off", "locked off"} and not any(
        token in actions for token in moving_actions
    )


def _clamp(value: float) -> float:
    return max(0.0, min(1.0, float(value)))


def _round(value: float) -> float:
    return round(float(value), 6)
