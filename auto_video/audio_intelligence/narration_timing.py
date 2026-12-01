from __future__ import annotations

import difflib
import hashlib
import math
import unicodedata
import wave
from pathlib import Path
from typing import Any, Mapping, Sequence

from auto_video.multi_source.editing.common import fingerprint, load_json, write_json_atomic
from auto_video.multi_source.editing.routing_schema import narrative_beats_fingerprint
from auto_video.shot_intelligence.narrative_schema import NarrativeBeatDocument

from .production_asr import (
    LocalFunASRBackend,
    LocalFunASRConfig,
    find_cached_funasr_models,
)


NARRATION_BEAT_TIMING_SCHEMA_VERSION = "1.0.0"
NARRATION_BEAT_TIMING_STRATEGY = "known-text-funasr-token-alignment-v1"
ENGLISH_NARRATION_BEAT_TIMING_STRATEGY = "known-text-whisper-word-alignment-v1"
NARRATION_BEAT_TIMING_STRATEGIES = frozenset({
    NARRATION_BEAT_TIMING_STRATEGY, ENGLISH_NARRATION_BEAT_TIMING_STRATEGY,
})


def build_known_text_beat_timing(
    beats: NarrativeBeatDocument,
    asr_segments: Sequence[Mapping[str, Any]],
    *,
    audio_path: Path | str,
    audio_duration: float,
    asr_provenance: Mapping[str, Any] | None = None,
    minimum_script_coverage: float = 0.88,
    minimum_asr_coverage: float = 0.80,
    strategy: str = NARRATION_BEAT_TIMING_STRATEGY,
) -> dict[str, Any]:
    """Align known narration text to measured ASR word timestamps.

    The recognizer is used only as an acoustic clock.  Beat text always comes from
    the frozen NarrativeBeat document and is never replaced with ASR text.
    """

    source = Path(audio_path).expanduser().resolve()
    if strategy not in NARRATION_BEAT_TIMING_STRATEGIES:
        raise ValueError("unsupported narration alignment strategy")
    if not source.is_file():
        raise FileNotFoundError(source)
    if not math.isfinite(audio_duration) or audio_duration <= 0:
        raise ValueError("narration alignment requires a positive audio duration")
    script_text, beat_spans = _normalized_script(beats)
    asr_text, timed_characters = _timed_asr_characters(asr_segments, audio_duration)
    matcher = difflib.SequenceMatcher(None, script_text, asr_text, autojunk=False)
    pairs: list[tuple[int, int]] = []
    for block in matcher.get_matching_blocks():
        pairs.extend((block.a + offset, block.b + offset) for offset in range(block.size))
    clock = [(script_index, timed_characters[asr_index][1], timed_characters[asr_index][2])
             for script_index, asr_index in pairs]
    script_matched = asr_matched = len(pairs)
    number_audit: list[dict[str, Any]] = []
    validation = dict(script_count=len(script_text), asr_count=len(asr_text),
                      minimum_script_coverage=minimum_script_coverage,
                      minimum_asr_coverage=minimum_asr_coverage,
                      audio_duration=audio_duration)
    try:
        boundaries, boundary_audit = _validated_boundary_clock(
            clock, beat_spans, script_matched=script_matched, asr_matched=asr_matched,
            **validation)
    except ValueError as original_error:
        # Preserve every healthy legacy clock exactly. Only a failed text-match
        # gate may attempt complete, equal numeric aliases on measured ASR edges.
        if not any(message in str(original_error) for message in (
            "coverage is too low", "two-sided beat anchor", "beat anchor is too distant"
        )):
            raise
        from .numeric_acoustic_alignment import number_equivalent_alignment
        repaired, repaired_script, repaired_asr, audit = number_equivalent_alignment(
            [beat.text for beat in beats.beats], asr_segments, timed_characters, audio_duration)
        if not audit:
            raise original_error
        boundaries, boundary_audit = _validated_boundary_clock(
            repaired, beat_spans, script_matched=repaired_script, asr_matched=repaired_asr,
            **validation)
        clock, script_matched, asr_matched, number_audit = repaired, repaired_script, repaired_asr, audit
    script_coverage = script_matched / len(script_text)
    asr_coverage = asr_matched / len(asr_text)

    timing_rows: list[dict[str, Any]] = []
    for index, (beat, span) in enumerate(zip(beats.beats, beat_spans)):
        start = boundaries[index]
        end = boundaries[index + 1]
        timing_rows.append(
            {
                "beat_id": beat.beat_id,
                "text_sha256": hashlib.sha256(beat.text.encode("utf-8")).hexdigest(),
                "normalized_character_start": span[0],
                "normalized_character_end": span[1],
                "start": start,
                "end": end,
                "duration": round(end - start, 6),
            }
        )
    duration_delta = round(audio_duration - sum(row["duration"] for row in timing_rows), 6)
    timing_rows[-1]["duration"] = round(timing_rows[-1]["duration"] + duration_delta, 6)
    payload: dict[str, Any] = {
        "schema_version": NARRATION_BEAT_TIMING_SCHEMA_VERSION,
        "strategy": strategy,
        "audio_path": source.name,
        "audio_sha256": _sha256_file(source),
        "audio_duration": round(audio_duration, 6),
        "narrative_beats_fingerprint": narrative_beats_fingerprint(beats),
        "beat_count": len(beats.beats),
        "beats": timing_rows,
        "metrics": {
            "normalized_script_character_count": len(script_text),
            "normalized_asr_character_count": len(asr_text),
            "matched_character_count": script_matched,
            "script_coverage": round(script_coverage, 6),
            "asr_coverage": round(asr_coverage, 6),
            "maximum_boundary_anchor_distance": max(
                (max(row["left_anchor_distance"], row["right_anchor_distance"])
                for row in boundary_audit), default=0,
            ),
            "timing_sum": round(sum(row["duration"] for row in timing_rows), 6),
        },
        "boundary_audit": boundary_audit,
        "asr_provenance": dict(asr_provenance or {}),
        # Keep the measured clock for later visual subdivisions.  Knowing only
        # paragraph boundaries does not authorize character-ratio cut points.
        "acoustic_alignment": {
            "version": "matched-script-acoustic-character-clock-v1",
            "script_sha256": hashlib.sha256(script_text.encode("utf-8")).hexdigest(),
            "anchors": [list(row) for row in clock],
        },
    }
    if number_audit:
        payload["acoustic_alignment"]["number_equivalence"] = {
            "policy": "complete-equal-number-measured-edges-v1",
            "interior_timestamps_invented": False, "matches": number_audit,
        }
    payload["fingerprint"] = fingerprint(payload)
    return payload


def _validated_boundary_clock(
    clock: Sequence[tuple[int, float, float]], beat_spans: Sequence[tuple[int, int]],
    *, script_matched: int, asr_matched: int, script_count: int, asr_count: int,
    minimum_script_coverage: float, minimum_asr_coverage: float, audio_duration: float,
) -> tuple[list[float], list[dict[str, Any]]]:
    previous_start = -1.0
    for _, start, end in clock:
        if (not math.isfinite(start) or not math.isfinite(end) or start < 0
                or end < start or end > audio_duration + .1 or start < previous_start - 1e-6):
            raise ValueError("known-text narration alignment acoustic clock is invalid")
        previous_start = start
    script_coverage = script_matched / script_count
    asr_coverage = asr_matched / asr_count
    if script_coverage + 1e-9 < minimum_script_coverage:
        raise ValueError(
            "known-text narration alignment script coverage is too low: "
            f"{script_coverage:.6f} < {minimum_script_coverage:.6f}"
        )
    if asr_coverage + 1e-9 < minimum_asr_coverage:
        raise ValueError(
            "known-text narration alignment ASR coverage is too low: "
            f"{asr_coverage:.6f} < {minimum_asr_coverage:.6f}"
        )

    boundaries = [0.0]
    boundary_audit: list[dict[str, Any]] = []
    for boundary_index in (span[1] for span in beat_spans[:-1]):
        left = next((pair for pair in reversed(clock) if pair[0] < boundary_index), None)
        right = next((pair for pair in clock if pair[0] >= boundary_index), None)
        if left is None or right is None:
            raise ValueError("known-text narration alignment lacks a two-sided beat anchor")
        left_distance = boundary_index - left[0]
        right_distance = right[0] - boundary_index + 1
        if max(left_distance, right_distance) > 24:
            raise ValueError(
                "known-text narration alignment beat anchor is too distant: "
                f"left={left_distance}, right={right_distance}"
            )
        left_end = left[2]
        right_start = right[1]
        measured = round((left_end + right_start) / 2.0, 6)
        if measured <= boundaries[-1] + 1e-6 or measured >= audio_duration - 1e-6:
            raise ValueError("known-text narration alignment produced non-monotonic boundaries")
        boundaries.append(measured)
        boundary_audit.append(
            {
                "script_character_boundary": boundary_index,
                "left_anchor_distance": left_distance,
                "right_anchor_distance": right_distance,
                "left_word_end": round(left_end, 6),
                "right_word_start": round(right_start, 6),
                "boundary": measured,
            }
        )
    boundaries.append(round(audio_duration, 6))
    return boundaries, boundary_audit



def _normalized_script(
    beats: NarrativeBeatDocument,
) -> tuple[str, list[tuple[int, int]]]:
    characters: list[str] = []
    spans: list[tuple[int, int]] = []
    for beat in beats.beats:
        start = len(characters)
        characters.extend(_normalized_characters(beat.text))
        end = len(characters)
        if end <= start:
            raise ValueError(f"narration beat {beat.beat_id} has no alignable characters")
        spans.append((start, end))
    return "".join(characters), spans


def _timed_asr_characters(
    segments: Sequence[Mapping[str, Any]], audio_duration: float
) -> tuple[str, list[tuple[str, float, float]]]:
    output: list[tuple[str, float, float]] = []
    for segment in segments:
        words = segment.get("words")
        if not isinstance(words, list) or not words:
            raise ValueError("narration alignment requires ASR word timestamps")
        for word in words:
            if not isinstance(word, Mapping):
                continue
            characters = _normalized_characters(str(word.get("word") or ""))
            start = float(word.get("start") or 0.0)
            end = float(word.get("end") or 0.0)
            if not characters or end <= start or start < 0 or end > audio_duration + 0.1:
                continue
            step = (end - start) / len(characters)
            for index, character in enumerate(characters):
                output.append(
                    (
                        character,
                        round(start + step * index, 6),
                        round(start + step * (index + 1), 6),
                    )
                )
    if not output:
        raise ValueError("narration alignment ASR produced no timestamped characters")
    return "".join(value[0] for value in output), output


def _normalized_characters(text: str) -> list[str]:
    normalized = unicodedata.normalize("NFKC", text).casefold()
    return [character for character in normalized if character.isalnum()]


def align_narration_with_project_funasr(
    beats: NarrativeBeatDocument,
    audio_path: Path | str,
    output_path: Path | str,
    *,
    ffmpeg_path: Path | str,
    ffprobe_path: Path | str,
    model_path: Path | str | None = None,
    work_dir: Path | str | None = None,
    device: str = "cpu",
) -> dict[str, Any]:
    """Measure a production narration track with the cached Chinese ASR model."""

    audio = Path(audio_path).expanduser().resolve()
    destination = Path(output_path).expanduser().resolve()
    resolved_model = (
        Path(model_path).expanduser().resolve()
        if model_path is not None
        else next(iter(find_cached_funasr_models()), None)
    )
    if resolved_model is None:
        raise RuntimeError("no complete cached Chinese FunASR model is available")
    backend = LocalFunASRBackend(
        LocalFunASRConfig(
            model_path=resolved_model,
            work_dir=(
                Path(work_dir).expanduser().resolve()
                if work_dir is not None
                else destination.parent / "narration_alignment_work"
            ),
            ffmpeg_path=Path(ffmpeg_path).expanduser().resolve(),
            ffprobe_path=Path(ffprobe_path).expanduser().resolve(),
            device=device,
            language="zh",
        )
    )
    segments = backend.transcribe(audio, include_token_timestamps=True)
    artifact = build_known_text_beat_timing(
        beats,
        segments,
        audio_path=audio,
        audio_duration=_wav_duration(audio),
        asr_provenance=backend.provenance,
    )
    write_json_atomic(destination, artifact)
    return artifact


def align_english_narration_with_project_whisper(
    beats: NarrativeBeatDocument,
    audio_path: Path | str,
    output_path: Path | str,
    *,
    ffmpeg_path: Path | str,
    ffprobe_path: Path | str,
) -> dict[str, Any]:
    """Use the existing offline English Whisper worker as the acoustic clock."""
    from auto_video.pipeline.production_config import _build_asr_backend

    audio = Path(audio_path).expanduser().resolve()
    destination = Path(output_path).expanduser().resolve()
    backend = _build_asr_backend(
        mode="faster-whisper",
        output_dir=destination.parent / "narration_alignment_work",
        ffmpeg_path=Path(ffmpeg_path),
        ffprobe_path=Path(ffprobe_path),
        funasr_model_path=None,
        faster_whisper_vendor_path=None,
        faster_whisper_model_path=None,
        faster_whisper_python_path=None,
        remote_fallback={},
    )
    # Source ASR may have its own language override. Narration is explicitly English.
    from dataclasses import replace
    from .production_asr import LocalFasterWhisperBackend

    if backend.config.language != "en":
        backend = LocalFasterWhisperBackend(replace(backend.config, language="en"))
    segments = backend.transcribe(audio, include_word_timestamps=True)
    artifact = build_known_text_beat_timing(
        beats, segments, audio_path=audio, audio_duration=_wav_duration(audio),
        asr_provenance=backend.provenance,
        strategy=ENGLISH_NARRATION_BEAT_TIMING_STRATEGY,
    )
    write_json_atomic(destination, artifact)
    return artifact


def load_validated_narration_beat_durations(
    path: Path | str,
    beats: NarrativeBeatDocument,
    audio_path: Path | str,
    *,
    expected_audio_duration: float | None = None,
) -> dict[str, float]:
    """Load fail-closed real beat durations for assignment and timeline building."""

    artifact_path = Path(path).expanduser().resolve()
    payload = load_json(artifact_path)
    if not isinstance(payload, Mapping):
        raise TypeError("narration beat timing artifact must be an object")
    if payload.get("schema_version") != NARRATION_BEAT_TIMING_SCHEMA_VERSION:
        raise ValueError("unsupported narration beat timing artifact")
    if payload.get("strategy") not in NARRATION_BEAT_TIMING_STRATEGIES:
        raise ValueError("narration beat timing strategy mismatch")
    declared = payload.get("fingerprint")
    if declared != fingerprint(
        {key: value for key, value in payload.items() if key != "fingerprint"}
    ):
        raise ValueError("narration beat timing fingerprint mismatch")
    audio = Path(audio_path).expanduser().resolve()
    if payload.get("audio_sha256") != _sha256_file(audio):
        raise ValueError("narration beat timing audio hash mismatch")
    if payload.get("narrative_beats_fingerprint") != narrative_beats_fingerprint(beats):
        raise ValueError("narration beat timing NarrativeBeat fingerprint mismatch")
    audio_duration = float(payload.get("audio_duration") or 0.0)
    measured_duration = (
        float(expected_audio_duration)
        if expected_audio_duration is not None
        else _wav_duration(audio)
    )
    if abs(audio_duration - measured_duration) > 1e-3:
        raise ValueError("narration beat timing audio duration mismatch")
    rows = payload.get("beats")
    if not isinstance(rows, list) or len(rows) != len(beats.beats):
        raise ValueError("narration beat timing beat count mismatch")
    durations: dict[str, float] = {}
    cursor = 0.0
    for beat, row in zip(beats.beats, rows):
        if not isinstance(row, Mapping) or row.get("beat_id") != beat.beat_id:
            raise ValueError("narration beat timing order mismatch")
        expected_text_hash = hashlib.sha256(beat.text.encode("utf-8")).hexdigest()
        if row.get("text_sha256") != expected_text_hash:
            raise ValueError(f"narration beat timing text mismatch: {beat.beat_id}")
        start = float(row.get("start") or 0.0)
        end = float(row.get("end") or 0.0)
        duration = float(row.get("duration") or 0.0)
        if abs(start - cursor) > 1e-5 or end <= start:
            raise ValueError("narration beat timing is not contiguous and increasing")
        if abs(duration - (end - start)) > 1e-5:
            raise ValueError("narration beat timing row duration mismatch")
        durations[beat.beat_id] = round(duration, 6)
        cursor = end
    if abs(cursor - measured_duration) > 1e-3:
        raise ValueError("narration beat timing does not cover the complete audio track")
    if abs(sum(durations.values()) - measured_duration) > 1e-3:
        raise ValueError("narration beat timing durations do not sum to the audio duration")
    return durations


def project_narration_timing_to_visual_beats(
    parent_timing_path: Path | str,
    parent_beats: NarrativeBeatDocument,
    visual_beats: NarrativeBeatDocument,
    audio_path: Path | str,
    output_path: Path | str,
    *,
    expected_audio_duration: float | None = None,
    minimum_visual_beat_duration: float = 0.0,
    require_acoustic_boundaries: bool = False,
) -> dict[str, Any]:
    """Project measured narration-unit timing onto ordered atomic visual beats.

    The acoustic clock and canonical narration remain owned by ``parent_beats``.
    Production spoken-child boundaries come from matched acoustic word anchors,
    not proportional character counts. No ASR transcript or prose is rewritten.
    """

    if (
        not math.isfinite(minimum_visual_beat_duration)
        or minimum_visual_beat_duration < 0.0
    ):
        raise ValueError("minimum visual beat duration must be finite and nonnegative")
    load_validated_narration_beat_durations(
        parent_timing_path,
        parent_beats,
        audio_path,
        expected_audio_duration=expected_audio_duration,
    )
    parent_payload = load_json(parent_timing_path)
    if not isinstance(parent_payload, Mapping):
        raise TypeError("parent narration timing artifact must be an object")
    parent_rows = {
        str(row.get("beat_id") or ""): dict(row)
        for row in parent_payload.get("beats", ())
        if isinstance(row, Mapping)
    }
    acoustic_clock, acoustic_clock_source = _visual_acoustic_clock(
        parent_payload, parent_beats, Path(parent_timing_path), Path(audio_path),
        required=require_acoustic_boundaries,
    )
    children_by_parent: dict[str, list[Any]] = {}
    for child in visual_beats.beats:
        children_by_parent.setdefault(child.narration_unit_id, []).append(child)

    timing_rows: list[dict[str, Any]] = []
    boundary_audit: list[dict[str, Any]] = []
    normalized_cursor = 0
    for parent in parent_beats.beats:
        parent_id = parent.narration_unit_id or parent.beat_id
        children = sorted(
            children_by_parent.pop(parent_id, ()),
            key=lambda value: (value.sequence_order, value.beat_id),
        )
        if not children:
            raise ValueError(f"visual timing lacks children for {parent_id}")
        lossless_spoken_children = (
            "".join(child.text for child in children) == parent.text
        )
        collective_shared_span_visual_only = (
            not lossless_spoken_children
            and len(children) > 1
            and all(child.visual_only for child in children)
            and [child.sequence_order for child in children]
            == list(range(1, len(children) + 1))
            and all(
                child.shared_narration_span
                == {
                    "parent_start": 0,
                    "parent_end": len(parent.text),
                    "child_start": 0,
                    "child_end": len(parent.text),
                }
                for child in children
            )
        )
        if not lossless_spoken_children and not collective_shared_span_visual_only:
            raise ValueError(
                "visual children neither losslessly reconstruct nor share the "
                f"complete collective visual-only span for {parent_id}"
            )
        parent_row = parent_rows.get(parent.beat_id)
        if parent_row is None:
            raise ValueError(f"parent timing row is missing: {parent.beat_id}")
        _append_projected_visual_timing_rows(
            timing_rows,
            boundary_audit,
            parent=parent,
            parent_row=parent_row,
            children=children,
            normalized_cursor=normalized_cursor,
            collective_shared_span_visual_only=(
                collective_shared_span_visual_only
            ),
            minimum_visual_beat_duration=minimum_visual_beat_duration,
            acoustic_clock=acoustic_clock,
        )
        normalized_cursor += len(_normalized_characters(parent.text))
    if children_by_parent:
        raise ValueError(
            "visual timing contains unknown narration parents: "
            + ",".join(sorted(children_by_parent))
        )
    audio = Path(audio_path).expanduser().resolve()
    audio_duration = float(parent_payload["audio_duration"])
    payload: dict[str, Any] = {
        "schema_version": NARRATION_BEAT_TIMING_SCHEMA_VERSION,
        "strategy": parent_payload["strategy"],
        "audio_path": audio.name,
        "audio_sha256": _sha256_file(audio),
        "audio_duration": audio_duration,
        "narrative_beats_fingerprint": narrative_beats_fingerprint(visual_beats),
        "beat_count": len(visual_beats.beats),
        "beats": timing_rows,
        "metrics": {
            "normalized_script_character_count": normalized_cursor,
            "timing_sum": round(sum(row["duration"] for row in timing_rows), 6),
            "projection_only": True,
            "minimum_visual_beat_duration": minimum_visual_beat_duration,
        },
        "boundary_audit": boundary_audit,
        "asr_provenance": dict(parent_payload.get("asr_provenance") or {}),
        "projection": {
            "policy_version": (
                "parent-acoustic-clock-atomic-visual-v4-measured-boundaries"
                if acoustic_clock is not None else
                "parent-acoustic-clock-atomic-visual-v3-clip-floor"
            ),
            "acoustic_clock_source": acoustic_clock_source,
            "parent_timing_fingerprint": parent_payload["fingerprint"],
            "parent_narrative_beats_fingerprint": narrative_beats_fingerprint(
                parent_beats
            ),
            "narration_text_changed": False,
            "minimum_visual_beat_duration": minimum_visual_beat_duration,
        },
    }
    payload["fingerprint"] = fingerprint(payload)
    write_json_atomic(output_path, payload)
    load_validated_narration_beat_durations(
        output_path,
        visual_beats,
        audio,
        expected_audio_duration=audio_duration,
    )
    return payload


def _append_projected_visual_timing_rows(
    rows: list[dict[str, Any]],
    boundary_audit: list[dict[str, Any]],
    *,
    parent: Any,
    parent_row: Mapping[str, Any],
    children: Sequence[Any],
    normalized_cursor: int,
    collective_shared_span_visual_only: bool,
    minimum_visual_beat_duration: float,
    acoustic_clock: Sequence[tuple[int, float, float]] | None = None,
) -> None:
    parent_start = float(parent_row["start"])
    parent_end = float(parent_row["end"])
    if collective_shared_span_visual_only:
        # The prose names a collection, not item-level acoustic boundaries.
        # Sequence-order equal weights are deterministic presentation timing;
        # they deliberately do not claim ASR or semantic text alignment.
        weights = [1] * len(children)
    else:
        weights = [len(_normalized_characters(child.text)) for child in children]
        if any(weight <= 0 for weight in weights):
            weights = [max(1, len(child.text)) for child in children]
    measured = acoustic_clock is not None and not collective_shared_span_visual_only
    if measured:
        boundaries = [parent_start]
        character_boundary = normalized_cursor
        for child in children[:-1]:
            character_boundary += len(_normalized_characters(child.text))
            left = next((row for row in reversed(acoustic_clock)
                         if row[0] < character_boundary), None)
            right = next((row for row in acoustic_clock
                          if row[0] >= character_boundary), None)
            if left is None or right is None or max(
                character_boundary - left[0], right[0] - character_boundary + 1
            ) > 24:
                raise ValueError("visual cut lacks close two-sided acoustic anchors")
            boundary = round((left[2] + right[1]) / 2.0, 6)
            if boundary <= boundaries[-1] or boundary >= parent_end:
                raise ValueError("visual acoustic boundaries are not monotonic within parent")
            boundaries.append(boundary)
        boundaries.append(parent_end)
        durations = [end - start for start, end in zip(boundaries, boundaries[1:])]
        if any(value < minimum_visual_beat_duration - 1e-6 for value in durations):
            raise ValueError(
                "measured visual span is shorter than the clip floor; merge only "
                "semantically compatible spans, never move an acoustic cut to fill capacity"
            )
        clip_floor_applied = False
    else:
        durations, clip_floor_applied = _projected_visual_durations(
            parent_end - parent_start, weights,
            minimum_duration=minimum_visual_beat_duration,
            parent_beat_id=str(parent.beat_id),
        )
    # Keep the serialized six-decimal clock compatible with the same clip
    # floor used by Assignment.  Rounding each intermediate boundary can
    # otherwise leave the final child at e.g. 0.999999 s even though the
    # unrounded projection allocated exactly 1.0 s.  Move only that rounding
    # residue to the longest child; parent start/end and total duration stay
    # unchanged.
    emitted_durations = [round(value, 6) for value in durations]
    emitted_durations[-1] = round(
        parent_end - parent_start - sum(emitted_durations[:-1]), 6
    )
    rounding_sliver = 1e-5
    for index, value in enumerate(emitted_durations if not measured else ()):
        if value >= minimum_visual_beat_duration:
            continue
        deficit = minimum_visual_beat_duration - value
        if deficit > rounding_sliver:
            continue
        donors = [
            candidate
            for candidate, duration in enumerate(emitted_durations)
            if candidate != index
            and duration - deficit >= minimum_visual_beat_duration
        ]
        if not donors:
            continue
        donor = max(donors, key=lambda candidate: emitted_durations[candidate])
        emitted_durations[index] = minimum_visual_beat_duration
        emitted_durations[donor] = round(
            emitted_durations[donor] - deficit, 6
        )
    cursor = parent_start
    local_normalized = normalized_cursor
    for index, (child, duration) in enumerate(
        zip(children, emitted_durations), 1
    ):
        end = (
            parent_end
            if index == len(children)
            else round(cursor + duration, 6)
        )
        if end - cursor < minimum_visual_beat_duration - 1e-6:
            raise ValueError(
                "visual timing projection fell below the requested clip minimum: "
                f"parent={parent.beat_id}, child={child.beat_id}"
            )
        normalized_end = (
            normalized_cursor + len(_normalized_characters(parent.text))
            if collective_shared_span_visual_only
            else local_normalized + len(_normalized_characters(child.text))
        )
        rows.append(
            {
                "beat_id": child.beat_id,
                "text_sha256": hashlib.sha256(
                    child.text.encode("utf-8")
                ).hexdigest(),
                "normalized_character_start": local_normalized,
                "normalized_character_end": normalized_end,
                "start": round(cursor, 6),
                "end": round(end, 6),
                "duration": round(end - cursor, 6),
            }
        )
        if index < len(children):
            boundary_audit.append(
                {
                    "projection_parent_beat_id": parent.beat_id,
                    "left_visual_beat_id": child.beat_id,
                    "boundary": round(end, 6),
                    "method": (
                        "collective_shared_span_sequence_order_equal_weight_non_asr"
                        if collective_shared_span_visual_only
                        else ("matched_script_acoustic_boundary" if measured
                              else "normalized_character_ratio_within_measured_parent")
                    ) + (
                        "_minimum_clip_floor_waterfill"
                        if clip_floor_applied
                        else ""
                    ),
                }
            )
        cursor = end
        if not collective_shared_span_visual_only:
            local_normalized = normalized_end


class MissingSubtitleAcousticAnchor(ValueError):
    """A readable text boundary needs resegmentation on the valid speech clock."""


def measured_narration_boundary_times(
    timing_path: Path | str, beats: NarrativeBeatDocument, audio_path: Path | str,
) -> dict[int, float] | None:
    """Return only text cut points supported by the unchanged measured clock."""
    path = Path(timing_path)
    payload = load_json(path)
    clock, _ = _visual_acoustic_clock(payload, beats, path, Path(audio_path), required=False)
    if clock is None:
        return None
    script, _ = _normalized_script(beats)
    duration = float(payload["audio_duration"])
    parent_edges = {int(row["normalized_character_end"]): float(row["end"])
                    for row in payload["beats"]}
    result = {0: 0.0, len(script): duration}
    right_index = 0
    for cursor in range(1, len(script)):
        if cursor in parent_edges:
            result[cursor] = parent_edges[cursor]
            continue
        while right_index < len(clock) and clock[right_index][0] < cursor:
            right_index += 1
        if right_index == 0 or right_index == len(clock):
            continue
        left, right = clock[right_index - 1], clock[right_index]
        if max(cursor - left[0], right[0] - cursor + 1) > 24:
            continue
        boundary = round((left[2] + right[1]) / 2.0, 6)
        if 0.0 < boundary < duration:
            result[cursor] = boundary
    return result


def project_measured_narration_chunks(
    timing_path: Path | str, beats: NarrativeBeatDocument,
    audio_path: Path | str, chunks: Sequence[str],
) -> list[tuple[float, float]] | None:
    """Project subtitle chunks onto the same sealed speech clock as visual cuts.

    Legacy artifacts without a sealed clock retain their explicit old interface.
    A present but invalid clock never silently becomes character-ratio timing.
    """
    path = Path(timing_path)
    payload = load_json(path)
    clock, _ = _visual_acoustic_clock(payload, beats, path, Path(audio_path), required=False)
    if clock is None:
        return None
    script, _ = _normalized_script(beats)
    normalized_chunks = [_normalized_characters(value) for value in chunks]
    if not normalized_chunks or any(not value for value in normalized_chunks) or (
        "".join("".join(value) for value in normalized_chunks) != script
    ):
        raise ValueError("subtitle chunks do not exactly cover the measured narration script")
    parent_edges = {int(row["normalized_character_end"]): float(row["end"])
                    for row in payload["beats"]}
    boundaries = [0.0]
    cursor = 0
    for chunk in normalized_chunks[:-1]:
        cursor += len(chunk)
        if cursor in parent_edges:
            boundary = parent_edges[cursor]
        else:
            left = next((row for row in reversed(clock) if row[0] < cursor), None)
            right = next((row for row in clock if row[0] >= cursor), None)
            if left is None or right is None or max(cursor - left[0], right[0] - cursor + 1) > 24:
                raise MissingSubtitleAcousticAnchor("subtitle cut lacks close two-sided acoustic anchors")
            boundary = round((left[2] + right[1]) / 2.0, 6)
        if boundary <= boundaries[-1] or boundary >= float(payload["audio_duration"]):
            raise ValueError("subtitle acoustic boundaries are not monotonic")
        boundaries.append(boundary)
    boundaries.append(float(payload["audio_duration"]))
    return list(zip(boundaries, boundaries[1:]))


def _visual_acoustic_clock(
    payload: Mapping[str, Any], beats: NarrativeBeatDocument,
    timing_path: Path, audio_path: Path, *, required: bool,
) -> tuple[list[tuple[int, float, float]] | None, dict[str, Any]]:
    """Use sealed clocks, or read a provenance-bound historical ASR cache.

    No ASR/model call and no rewrite of a historical parent artifact occurs.
    Ratio projection remains an explicitly non-production legacy interface.
    """
    script_text, _ = _normalized_script(beats)
    alignment = payload.get("acoustic_alignment")
    provenance: dict[str, Any] = {"kind": "sealed_parent_acoustic_alignment"}
    if alignment is None and required:
        asr = payload.get("asr_provenance") or {}
        for call in asr.get("calls", ()):
            key = str(call.get("cache_key") or "")
            if len(key) != 64 or any(c not in "0123456789abcdef" for c in key):
                continue
            cache = timing_path.parent / "narration_alignment_work" / "asr_work" / f"faster_whisper_{key}.json"
            if not cache.is_file():
                continue
            record = load_json(cache)
            if (record.get("source_sha256") != payload.get("audio_sha256") or
                record.get("model_sha256") != asr.get("model_sha256")):
                raise ValueError("visual timing historical ASR cache identity mismatch")
            rebuilt = build_known_text_beat_timing(
                beats, record["segments"], audio_path=audio_path,
                audio_duration=float(payload["audio_duration"]),
                strategy=str(payload["strategy"]),
            )
            if rebuilt["beats"] != payload["beats"]:
                raise ValueError("historical acoustic clock does not reproduce parent timing")
            alignment = rebuilt["acoustic_alignment"]
            provenance = {"kind": "verified_legacy_asr_cache", "sha256": _sha256_file(cache)}
            break
    if alignment is None:
        if required:
            raise ValueError("production visual timing requires measured acoustic anchors; ratio fallback forbidden")
        return None, {"kind": "legacy_ratio_projection_non_production"}
    if (not isinstance(alignment, Mapping) or
        alignment.get("version") != "matched-script-acoustic-character-clock-v1" or
        alignment.get("script_sha256") != hashlib.sha256(script_text.encode("utf-8")).hexdigest()):
        raise ValueError("visual acoustic alignment identity mismatch")
    anchors: list[tuple[int, float, float]] = []
    previous_index = -1
    previous_time = -1.0
    for row in alignment.get("anchors", ()):
        if not isinstance(row, list) or len(row) != 3:
            raise ValueError("visual acoustic anchor is malformed")
        index, start, end = row
        if (not isinstance(index, int) or isinstance(index, bool) or
            index <= previous_index or index >= len(script_text) or
            not all(isinstance(value, (float, int)) and math.isfinite(value) for value in (start, end)) or
            start < 0 or end < start or end > float(payload["audio_duration"]) + 0.1 or
            start < previous_time - 1e-6):
            raise ValueError("visual acoustic anchors are not ordered and bounded")
        anchors.append((index, float(start), float(end)))
        previous_index, previous_time = index, float(start)
    if not anchors:
        raise ValueError("visual acoustic alignment has no anchors")
    return anchors, provenance


def _projected_visual_durations(
    parent_duration: float,
    weights: Sequence[int],
    *,
    minimum_duration: float,
    parent_beat_id: str,
) -> tuple[list[float], bool]:
    """Project one parent clock while preserving a hard child clip floor.

    Character or sequence weights remain authoritative unless a proportional
    child would be shorter than the production clip minimum.  Undersized
    children are clamped to the floor and the remaining parent time is
    redistributed proportionally among the other children.  No time is added,
    removed, overlapped, or borrowed across narration-unit boundaries.
    """

    if not math.isfinite(parent_duration) or parent_duration <= 0.0:
        raise ValueError(f"visual timing parent duration is invalid: {parent_beat_id}")
    if not weights or any(weight <= 0 for weight in weights):
        raise ValueError(f"visual timing weights are invalid: {parent_beat_id}")
    count = len(weights)
    required_floor = count * minimum_duration
    if parent_duration + 1e-6 < required_floor:
        raise ValueError(
            "measured narration parent is too short for its atomic visual beats: "
            f"parent={parent_beat_id}, duration={parent_duration:.6f}, "
            f"children={count}, minimum={minimum_duration:.6f}"
        )
    if count == 1:
        return [parent_duration], False

    active = list(range(count))
    durations = [0.0] * count
    remaining = parent_duration
    floor_applied = False
    while active:
        total_weight = sum(weights[index] for index in active)
        undersized = [
            index
            for index in active
            if remaining * weights[index] / total_weight
            < minimum_duration - 1e-9
        ]
        if not undersized:
            for index in active:
                durations[index] = remaining * weights[index] / total_weight
            break
        floor_applied = True
        for index in undersized:
            durations[index] = minimum_duration
        remaining -= minimum_duration * len(undersized)
        active = [index for index in active if index not in set(undersized)]
        if active and remaining + 1e-6 < len(active) * minimum_duration:
            raise ValueError(
                "visual timing clip-floor redistribution became infeasible: "
                + parent_beat_id
            )

    # Absorb floating-point residue in the final child without changing the
    # parent clock or any ordering decision.
    durations[-1] += parent_duration - sum(durations)
    if any(value < minimum_duration - 1e-6 for value in durations):
        raise ValueError(
            "visual timing clip-floor redistribution produced an undersized child: "
            + parent_beat_id
        )
    return durations, floor_applied


def narration_beat_timing_reusable(
    path: Path | str,
    beats: NarrativeBeatDocument,
    audio_path: Path | str,
    *,
    expected_fingerprint: str | None = None,
    expected_audio_duration: float | None = None,
) -> bool:
    try:
        payload = load_json(path)
        if not isinstance(payload, Mapping):
            return False
        if expected_fingerprint is not None and payload.get("fingerprint") != expected_fingerprint:
            return False
        load_validated_narration_beat_durations(
            path,
            beats,
            audio_path,
            expected_audio_duration=expected_audio_duration,
        )
    except (OSError, TypeError, ValueError, wave.Error):
        return False
    return True


def _wav_duration(path: Path) -> float:
    with wave.open(str(path), "rb") as stream:
        frame_rate = stream.getframerate()
        if frame_rate <= 0:
            raise ValueError("narration WAV frame rate must be positive")
        duration = stream.getnframes() / frame_rate
    if not math.isfinite(duration) or duration <= 0:
        raise ValueError("narration WAV duration must be positive")
    return float(duration)


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()
