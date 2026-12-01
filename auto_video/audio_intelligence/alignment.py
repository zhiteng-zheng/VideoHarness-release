from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass
from typing import Any, Mapping, Sequence

from auto_video.shot_intelligence.narrative_schema import NarrativeBeat


@dataclass(frozen=True)
class AlignmentWeights:
    speech_semantic: float = 0.45
    visual_grounding: float = 0.35
    temporal_overlap: float = 0.20
    minimum_speech_semantic: float = 0.15

    def validate(self) -> None:
        total = self.speech_semantic + self.visual_grounding + self.temporal_overlap
        if abs(total - 1.0) > 1e-9:
            raise ValueError("alignment weights must sum to 1.0")
        if min(
            self.speech_semantic,
            self.visual_grounding,
            self.temporal_overlap,
            self.minimum_speech_semantic,
        ) < 0:
            raise ValueError("alignment weights and thresholds must not be negative")


def interval_overlap(start_a: float, end_a: float, start_b: float, end_b: float) -> float:
    return max(0.0, min(end_a, end_b) - max(start_a, start_b))


def overlap_fraction(start: float, end: float, window_start: float, window_end: float) -> float:
    duration = end - start
    return interval_overlap(start, end, window_start, window_end) / duration if duration > 0 else 0.0


def semantic_similarity(left: str, right: str) -> float:
    normalized_left = _normalize(left)
    normalized_right = _normalize(right)
    if not normalized_left or not normalized_right:
        return 0.0
    if normalized_left == normalized_right:
        return 1.0
    left_tokens = set(normalized_left.split())
    right_tokens = set(normalized_right.split())
    if not left_tokens or not right_tokens:
        return 0.0
    intersection = len(left_tokens & right_tokens)
    return 2.0 * intersection / (len(left_tokens) + len(right_tokens))


def best_beat(text: str, beats: Sequence[NarrativeBeat]) -> tuple[NarrativeBeat | None, float]:
    best: NarrativeBeat | None = None
    best_score = 0.0
    for beat in beats:
        entity_text = " ".join(
            [*beat.entities.people, *beat.entities.locations, *beat.entities.events]
        )
        text_score = semantic_similarity(text, beat.text)
        entity_score = semantic_similarity(text, entity_text) if entity_text else 0.0
        score = max(text_score, 0.8 * text_score + 0.2 * entity_score)
        if score > best_score + 1e-12:
            best, best_score = beat, score
    return best, _round(best_score)


def visual_grounding_score(beat: NarrativeBeat, shot: Mapping[str, Any] | None) -> float:
    if shot is None:
        return 0.0
    entities = shot.get("entities") if isinstance(shot.get("entities"), Mapping) else {}
    entity_blob = " ".join(
        str(value)
        for key in ("people", "objects", "locations")
        for value in (entities.get(key) if isinstance(entities.get(key), list) else [])
    )
    description = str(shot.get("visual_description") or "")
    entity_blob = f"{entity_blob} {description}"
    action_blob = " ".join(
        [
            *[str(value) for value in shot.get("actions", []) if value],
            description,
        ]
    )
    scene_blob = f"{shot.get('scene_type') or ''} {description}"
    requirements = beat.visual_requirements
    components: list[float] = []
    if requirements.required_entities:
        components.append(_recall(requirements.required_entities, entity_blob))
    if requirements.required_actions:
        components.append(_recall(requirements.required_actions, action_blob))
    if requirements.preferred_scene_types:
        components.append(
            max(
                semantic_similarity(scene, scene_blob)
                for scene in requirements.preferred_scene_types
            )
        )
    if beat.time_period.casefold() not in {"", "unknown", "unspecified"}:
        components.append(_time_match(beat.time_period, str(shot.get("time_period") or "")))
    return _round(sum(components) / len(components)) if components else 1.0


def index_shots(shot_catalog: Mapping[str, Any]) -> dict[str, Mapping[str, Any]]:
    rows = shot_catalog.get("shots")
    if not isinstance(rows, list):
        raise ValueError("shot catalog requires shots array")
    result: dict[str, Mapping[str, Any]] = {}
    for row in rows:
        if not isinstance(row, Mapping):
            raise ValueError("shot catalog entries must be objects")
        shot_id = str(row.get("shot_id") or "").strip()
        if not shot_id:
            raise ValueError("shot catalog entries require shot_id")
        result[shot_id] = row
        source_asset = row.get("source_asset")
        if isinstance(source_asset, Mapping) and source_asset.get("asset_id"):
            result[str(source_asset["asset_id"])] = row
    return result


def _recall(requirements: Sequence[str], candidate: str) -> float:
    if not requirements:
        return 1.0
    return sum(_contains(requirement, candidate) for requirement in requirements) / len(
        requirements
    )


def _contains(requirement: str, candidate: str) -> bool:
    expected = _normalize(requirement)
    actual = _normalize(candidate)
    if not expected or not actual:
        return False
    if expected in actual:
        return True
    expected_tokens = set(expected.split())
    actual_tokens = set(actual.split())
    return bool(expected_tokens) and len(expected_tokens & actual_tokens) / len(expected_tokens) >= 0.75


def _time_match(expected: str, actual: str) -> float:
    direct = semantic_similarity(expected, actual)
    if direct >= 0.75:
        return 1.0
    expected_years = _years(expected)
    actual_years = _years(actual)
    actual_decades = _decades(actual)
    expected_decades = _decades(expected)
    if expected_years and actual_years:
        low, high = min(expected_years), max(expected_years)
        if any(low <= year <= high for year in actual_years):
            return 1.0
    if expected_years and any(year // 10 * 10 in actual_decades for year in expected_years):
        return 1.0
    if actual_years and any(year // 10 * 10 in expected_decades for year in actual_years):
        return 1.0
    return _round(direct)


def _years(value: str) -> list[int]:
    return [int(item) for item in re.findall(r"\b(?:1[0-9]{3}|20[0-9]{2})\b", value)]


def _decades(value: str) -> list[int]:
    return [
        int(item)
        for item in re.findall(r"\b((?:1[0-9]{2}|20[0-9])0)s\b", value.casefold())
    ]


def _normalize(value: Any) -> str:
    text = unicodedata.normalize("NFKC", str(value or "")).casefold()
    return " ".join(re.findall(r"[\w]+", text, flags=re.UNICODE))


def _round(value: float) -> float:
    return round(float(value), 6)
