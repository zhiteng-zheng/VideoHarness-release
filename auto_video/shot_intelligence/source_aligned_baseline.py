from __future__ import annotations

import hashlib
import json
import math
import re
import unicodedata
from fractions import Fraction
from pathlib import Path
from typing import Any, Mapping, Sequence

from .narrative_schema import NarrativeBeat, NarrativeBeatDocument
from .timeline_schema import (
    TIMELINE_BASE_VERSION,
    AudioReference,
    Timeline,
    TimelineClip,
    TimelineTracks,
)


SOURCE_ALIGNED_SUPPORT_MODE = "source_aligned_original"
SOURCE_ALIGNED_BASELINE_VERSION = "1.0.0"
DEFAULT_BASELINE_SCORE = 0.25


class SourceAlignedBaselineError(ValueError):
    """The original synchronized pixels cannot legally cover a grounded beat range."""


def build_source_aligned_baseline_options(
    narrative_beats: Mapping[str, Any] | NarrativeBeatDocument,
    beat_audio_map: Mapping[str, Any],
    shot_catalog: Mapping[str, Any],
    *,
    source_path: Path | str | None = None,
    baseline_score: float = DEFAULT_BASELINE_SCORE,
) -> dict[str, Any]:
    """Build one locally derived synchronized visual option for every narrative beat."""

    beats = (
        narrative_beats
        if isinstance(narrative_beats, NarrativeBeatDocument)
        else NarrativeBeatDocument.from_dict(narrative_beats)
    )
    if not 0.0 <= baseline_score <= 1.0:
        raise ValueError("source-aligned baseline score must be in [0, 1]")
    source = Path(
        source_path or str(shot_catalog.get("source_video") or "")
    ).expanduser().resolve()
    if not source.is_file():
        raise SourceAlignedBaselineError(f"source video does not exist: {source}")
    source_duration = _finite_positive(
        shot_catalog.get("source_duration"), "shot catalog source_duration"
    )
    shots = _validated_shots(shot_catalog, source_duration)
    audio_rows = _audio_rows(beat_audio_map)
    expected_ids = [beat.beat_id for beat in beats.beats]
    if list(audio_rows) != expected_ids:
        raise SourceAlignedBaselineError(
            "beat_audio_map must cover every narrative beat in exact order"
        )
    fps = _catalog_frame_rate(shot_catalog)
    frame_tolerance = 1.0 / fps
    result_rows: list[dict[str, Any]] = []
    all_intervals: list[tuple[float, float, str, str]] = []

    for beat in beats.beats:
        audio = audio_rows[beat.beat_id]
        required_duration = _finite_positive(audio["duration"], f"{beat.beat_id}.duration")
        components = _components_for_beat(
            beat,
            audio,
            shots,
            source=str(source),
            source_duration=source_duration,
            frame_tolerance=frame_tolerance,
            baseline_score=baseline_score,
        )
        available = sum(float(row["duration"]) for row in components)
        duration_error = available - required_duration
        if abs(duration_error) > frame_tolerance + 1e-6:
            raise SourceAlignedBaselineError(
                f"{beat.beat_id} baseline duration error {duration_error:.6f}s exceeds one frame"
            )
        for component in components:
            all_intervals.append(
                (
                    float(component["source_start"]),
                    float(component["source_end"]),
                    beat.beat_id,
                    str(component["shot_id"]),
                )
            )
        result_rows.append(
            {
                "beat_id": beat.beat_id,
                "beat_type": beat.type,
                "option_kind": SOURCE_ALIGNED_SUPPORT_MODE,
                "support_mode": SOURCE_ALIGNED_SUPPORT_MODE,
                "direct_visual_evidence": False,
                "direct_visual_evidence_derived": True,
                "baseline_score": round(baseline_score, 6),
                "required_duration": round(required_duration, 6),
                "available_duration": round(available, 6),
                "duration_error": round(duration_error, 6),
                "source_audio_intervals": _audio_intervals(audio),
                "components": components,
            }
        )

    _validate_global_interval_partition(all_intervals, frame_tolerance)
    total = sum(float(row["required_duration"]) for row in result_rows)
    baseline_only_excluded_component_count = sum(
        1
        for row in result_rows
        for component in row["components"]
        if component.get("baseline_only_excluded_visual") is True
    )
    return {
        "schema_version": SOURCE_ALIGNED_BASELINE_VERSION,
        "support_mode": SOURCE_ALIGNED_SUPPORT_MODE,
        "source_video": str(source),
        "source_duration": round(source_duration, 6),
        "source_frame_rate": round(fps, 9),
        "frame_tolerance_seconds": round(frame_tolerance, 9),
        "beat_count": len(result_rows),
        "baseline_option_count": len(result_rows),
        "total_duration": round(total, 6),
        "direct_visual_evidence": False,
        "baseline_only_excluded_component_count": (
            baseline_only_excluded_component_count
        ),
        "beats": result_rows,
    }


def baseline_components_by_beat(
    document: Mapping[str, Any],
) -> dict[str, list[dict[str, Any]]]:
    if document.get("schema_version") != SOURCE_ALIGNED_BASELINE_VERSION:
        raise ValueError("unsupported source-aligned baseline schema_version")
    rows = document.get("beats")
    if not isinstance(rows, list) or not rows:
        raise ValueError("source-aligned baseline requires beats")
    output: dict[str, list[dict[str, Any]]] = {}
    for row in rows:
        if not isinstance(row, Mapping):
            raise ValueError("source-aligned baseline beat must be an object")
        beat_id = str(row.get("beat_id") or "")
        components = row.get("components")
        if not beat_id or beat_id in output or not isinstance(components, list):
            raise ValueError("source-aligned baseline beat identity/components are invalid")
        output[beat_id] = [dict(value) for value in components]
    return output


def build_source_aligned_baseline_timeline(document: Mapping[str, Any]) -> Timeline:
    components_by_beat = baseline_components_by_beat(document)
    rows = document.get("beats")
    assert isinstance(rows, list)
    cursor = 0.0
    clips: list[TimelineClip] = []
    for beat_row in rows:
        assert isinstance(beat_row, Mapping)
        beat_id = str(beat_row["beat_id"])
        for component in components_by_beat[beat_id]:
            duration = float(component["duration"])
            timeline_start = round(cursor, 6)
            timeline_end = round(timeline_start + duration, 6)
            segment_ids = component.get("transcript_segment_ids")
            if not isinstance(segment_ids, list) or not segment_ids:
                raise ValueError(f"{component['shot_id']} lacks transcript provenance")
            reference = AudioReference(
                transcript_segment_id="+".join(str(value) for value in segment_ids),
                start=float(component["source_start"]),
                end=float(component["source_end"]),
                alignment_score=1.0,
            )
            clip = TimelineClip(
                clip_id=f"baseline_clip_{len(clips) + 1:04d}",
                beat_id=beat_id,
                asset_id=str(component["asset_id"]),
                source_type="original",
                source_path=str(component["source_path"]),
                source_in=float(component["source_start"]),
                source_out=float(component["source_end"]),
                timeline_start=timeline_start,
                timeline_end=timeline_end,
                role="a_roll",
                reason=(
                    "Source-aligned original baseline; visual and audio use the same "
                    f"source interval; support_mode={SOURCE_ALIGNED_SUPPORT_MODE}; "
                    "direct_visual_evidence=false."
                ),
                audio_reference=reference,
            )
            clip.validate()
            clips.append(clip)
            cursor = timeline_end
    identity = {
        "support_mode": SOURCE_ALIGNED_SUPPORT_MODE,
        "clips": [clip.to_dict() for clip in clips],
    }
    digest = hashlib.sha256(
        json.dumps(identity, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode(
            "utf-8"
        )
    ).hexdigest()[:16]
    timeline = Timeline(
        timeline_id=f"source_aligned_baseline_{digest}",
        version=TIMELINE_BASE_VERSION,
        duration=round(cursor, 6),
        tracks=TimelineTracks(video=tuple(clip.clip_id for clip in clips)),
        clips=tuple(clips),
    )
    timeline.validate()
    return timeline


def _components_for_beat(
    beat: NarrativeBeat,
    audio: Mapping[str, Any],
    shots: Sequence[Mapping[str, Any]],
    *,
    source: str,
    source_duration: float,
    frame_tolerance: float,
    baseline_score: float,
) -> list[dict[str, Any]]:
    components: list[dict[str, Any]] = []
    segment_ids = _segment_ids(audio)
    for interval_index, interval in enumerate(_audio_intervals(audio), 1):
        range_start = float(interval["source_start"])
        range_end = float(interval["source_end"])
        if range_start < 0 or range_end > source_duration + frame_tolerance:
            raise SourceAlignedBaselineError(f"{beat.beat_id} audio range is outside source")
        cursor = range_start
        for shot in shots:
            shot_start = float(shot["start_time"])
            shot_end = float(shot["end_time"])
            start = max(cursor, range_start, shot_start)
            end = min(range_end, shot_end)
            if end <= start + 1e-9:
                continue
            if start > cursor + frame_tolerance:
                raise SourceAlignedBaselineError(
                    f"{beat.beat_id} has an uncovered visual gap before {start:.6f}s"
                )
            start = max(start, cursor)
            rejection = _baseline_shot_rejection(
                shot, beat.visual_requirements.negative_constraints
            )
            if rejection:
                raise SourceAlignedBaselineError(
                    f"{beat.beat_id}/{shot['shot_id']} baseline rejected: {rejection}"
                )
            start = round(start, 6)
            end = round(end, 6)
            duration = round(end - start, 6)
            if duration <= 0:
                continue
            component_id = (
                f"{shot['shot_id']}@{interval_index}:{start:.6f}-{end:.6f}"
            )
            components.append(
                {
                    "shot_id": component_id,
                    "asset_id": str(shot["shot_id"]),
                    "source_id": source,
                    "source_path": source,
                    "source_start": start,
                    "source_end": end,
                    "duration": duration,
                    "transcript": "",
                    "transcript_segment_ids": segment_ids,
                    "support_mode": SOURCE_ALIGNED_SUPPORT_MODE,
                    "support_explanation": (
                        "Original pixels retained at the exact grounded source-audio interval; "
                        "this is provenance-preserving coverage, not direct visual evidence."
                    ),
                    "direct_visual_evidence": False,
                    "direct_visual_evidence_derived": True,
                    "source_aligned_baseline_component": True,
                    "baseline_only_excluded_visual": (
                        shot.get("baseline_only_excluded_visual") is True
                    ),
                    "semantic_candidate_eligible": (
                        shot.get("baseline_only_excluded_visual") is not True
                    ),
                    "visual_validation_status": (
                        "transport_excluded_source_aligned_only"
                        if shot.get("baseline_only_excluded_visual") is True
                        else "validated_shot_catalog"
                    ),
                    "frame_tolerance_seconds": round(frame_tolerance, 9),
                    "score": round(baseline_score, 6),
                }
            )
            cursor = end
            if cursor >= range_end - 1e-9:
                break
        if cursor < range_end - frame_tolerance:
            raise SourceAlignedBaselineError(
                f"{beat.beat_id} baseline ends {range_end - cursor:.6f}s before its audio"
            )
    if not components:
        raise SourceAlignedBaselineError(f"{beat.beat_id} has no baseline subclips")
    return components


def _validated_shots(
    shot_catalog: Mapping[str, Any], source_duration: float
) -> list[dict[str, Any]]:
    raw = shot_catalog.get("shots")
    if not isinstance(raw, list) or not raw:
        raise SourceAlignedBaselineError("shot catalog requires a non-empty shots array")
    output: list[dict[str, Any]] = []
    seen: set[str] = set()
    for value in raw:
        if not isinstance(value, Mapping):
            raise SourceAlignedBaselineError("shot catalog entries must be objects")
        row = dict(value)
        shot_id = str(row.get("shot_id") or "")
        start = _finite_number(row.get("start_time"), f"{shot_id}.start_time")
        end = _finite_number(row.get("end_time"), f"{shot_id}.end_time")
        if not shot_id or shot_id in seen or start < 0 or end <= start:
            raise SourceAlignedBaselineError("shot catalog identity/range is invalid")
        if end > source_duration + 1e-3:
            raise SourceAlignedBaselineError(f"{shot_id} exceeds source duration")
        row.update({"shot_id": shot_id, "start_time": start, "end_time": end})
        output.append(row)
        seen.add(shot_id)
    for row in _validated_baseline_exclusion_rows(
        shot_catalog,
        source_duration,
    ):
        shot_id = str(row["shot_id"])
        if shot_id in seen:
            raise SourceAlignedBaselineError(
                f"{shot_id} is both active and baseline-only"
            )
        output.append(row)
        seen.add(shot_id)
    output.sort(key=lambda row: (float(row["start_time"]), str(row["shot_id"])))
    for left, right in zip(output, output[1:]):
        if float(right["start_time"]) < float(left["end_time"]) - 1e-6:
            raise SourceAlignedBaselineError(
                f"shot catalog ranges overlap: {left['shot_id']}/{right['shot_id']}"
            )
    return output


def _validated_baseline_exclusion_rows(
    shot_catalog: Mapping[str, Any],
    source_duration: float,
) -> list[dict[str, Any]]:
    analysis = shot_catalog.get("analysis")
    if not isinstance(analysis, Mapping):
        return []
    raw_errors = analysis.get("analysis_errors")
    if not isinstance(raw_errors, list):
        return []
    output: list[dict[str, Any]] = []
    for value in raw_errors:
        if (
            not isinstance(value, Mapping)
            or value.get("source_aligned_baseline_eligible") is not True
        ):
            continue
        shot_id = str(value.get("shot_id") or "")
        image_hash = str(value.get("image_hash") or "")
        start = _finite_number(
            value.get("source_start"),
            f"{shot_id}.source_start",
        )
        end = _finite_number(
            value.get("source_end"),
            f"{shot_id}.source_end",
        )
        if (
            not shot_id
            or len(image_hash) != 64
            or value.get("disposition") != "conservative_exclude"
            or value.get("semantic_candidate_eligible") is not False
            or value.get("direct_visual_evidence") is not False
            or start < 0
            or end <= start
            or end > source_duration + 1e-3
        ):
            raise SourceAlignedBaselineError(
                "baseline-only exclusion identity/range is invalid"
            )
        row = {
            "shot_id": shot_id,
            "start_time": start,
            "end_time": end,
            "baseline_only_excluded_visual": True,
            "semantic_candidate_eligible": False,
            "direct_visual_evidence": False,
            "analysis_disposition": "conservative_exclude",
            "analysis_error_code": str(value.get("error") or ""),
            "image_hash": image_hash,
        }
        for field in (
            "decode_error",
            "prohibited",
            "forbidden",
            "contradictory",
        ):
            if value.get(field):
                row[field] = value[field]
        output.append(row)
    return output


def _audio_rows(payload: Mapping[str, Any]) -> dict[str, Mapping[str, Any]]:
    raw = payload.get("beats")
    if not isinstance(raw, list) or not raw:
        raise SourceAlignedBaselineError("beat_audio_map requires beats")
    output: dict[str, Mapping[str, Any]] = {}
    previous_end = 0.0
    for value in raw:
        if not isinstance(value, Mapping):
            raise SourceAlignedBaselineError("beat audio row must be an object")
        beat_id = str(value.get("beat_id") or "")
        intervals = _audio_intervals(value)
        duration = _finite_positive(value.get("duration"), f"{beat_id}.duration")
        total = sum(float(row["duration"]) for row in intervals)
        if not beat_id or beat_id in output or abs(duration - total) > 1e-3:
            raise SourceAlignedBaselineError(f"invalid beat audio mapping for {beat_id}")
        if float(intervals[0]["source_start"]) < previous_end - 1e-6:
            raise SourceAlignedBaselineError("beat audio ranges overlap or regress")
        previous_end = float(intervals[-1]["source_end"])
        _segment_ids(value)
        output[beat_id] = value
    return output


def _audio_intervals(row: Mapping[str, Any]) -> list[dict[str, float]]:
    raw = row.get("source_intervals")
    values = raw if isinstance(raw, list) else [row]
    output: list[dict[str, float]] = []
    previous_end = -math.inf
    for value in values:
        if not isinstance(value, Mapping):
            raise SourceAlignedBaselineError("source audio interval must be an object")
        start = _finite_number(value.get("source_start"), "source_start")
        end = _finite_number(value.get("source_end"), "source_end")
        if start < 0 or end <= start or start < previous_end - 1e-6:
            raise SourceAlignedBaselineError("source audio intervals must be ordered/disjoint")
        output.append(
            {
                "source_start": round(start, 6),
                "source_end": round(end, 6),
                "duration": round(end - start, 6),
            }
        )
        previous_end = end
    return output


def _segment_ids(row: Mapping[str, Any]) -> list[str]:
    raw = row.get("transcript_segment_ids")
    if not isinstance(raw, list) or not raw or not all(str(value) for value in raw):
        raise SourceAlignedBaselineError("baseline audio requires transcript provenance")
    return [str(value) for value in raw]


def _baseline_shot_rejection(
    shot: Mapping[str, Any], negative_constraints: Sequence[str]
) -> str | None:
    for field in ("decode_error", "analysis_error"):
        if shot.get(field):
            return f"{field} is present"
    if shot.get("prohibited") or shot.get("forbidden"):
        return "shot is explicitly prohibited"
    if shot.get("contradictory"):
        return "shot is explicitly contradictory"
    if not negative_constraints:
        return None
    entities = shot.get("entities") if isinstance(shot.get("entities"), Mapping) else {}
    text = _normalize_text(
        " ".join(
            [
                str(shot.get("ocr_text") or ""),
                str(shot.get("visual_description") or ""),
                str(shot.get("scene_type") or ""),
                *[str(value) for value in shot.get("actions", [])],
                *[
                    str(value)
                    for key in ("people", "objects", "locations")
                    for value in entities.get(key, [])
                ],
            ]
        )
    )
    for raw in negative_constraints:
        normalized = _normalize_text(raw)
        normalized = re.sub(
            r"^(?:no|without|avoid|exclude|禁止|不得|避免)\s*", "", normalized
        )
        if normalized and normalized in text:
            return f"prohibited content constraint matched: {raw}"
    return None


def _validate_global_interval_partition(
    intervals: Sequence[tuple[float, float, str, str]], frame_tolerance: float
) -> None:
    ordered = sorted(intervals)
    for previous, current in zip(ordered, ordered[1:]):
        if current[0] < previous[1] - min(frame_tolerance, 1e-6):
            raise SourceAlignedBaselineError(
                f"baseline source interval overlap: {previous[2]}/{previous[3]} and "
                f"{current[2]}/{current[3]}"
            )


def _catalog_frame_rate(shot_catalog: Mapping[str, Any]) -> float:
    analysis = shot_catalog.get("analysis")
    raw = analysis.get("source_frame_rate") if isinstance(analysis, Mapping) else None
    if raw:
        try:
            value = float(Fraction(str(raw)))
            if value > 0:
                return value
        except (ValueError, ZeroDivisionError):
            pass
    return 30.0


def _normalize_text(value: str) -> str:
    text = unicodedata.normalize("NFKC", value).casefold()
    return " ".join(re.findall(r"[\w]+", text, flags=re.UNICODE))


def _finite_number(value: Any, label: str) -> float:
    if isinstance(value, bool) or value is None:
        raise SourceAlignedBaselineError(f"{label} must be numeric")
    try:
        result = float(value)
    except (TypeError, ValueError) as exc:
        raise SourceAlignedBaselineError(f"{label} must be numeric") from exc
    if not math.isfinite(result):
        raise SourceAlignedBaselineError(f"{label} must be finite")
    return result


def _finite_positive(value: Any, label: str) -> float:
    result = _finite_number(value, label)
    if result <= 0:
        raise SourceAlignedBaselineError(f"{label} must be positive")
    return result
