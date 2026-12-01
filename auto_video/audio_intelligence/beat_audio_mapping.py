from __future__ import annotations

import hashlib
from dataclasses import replace
from typing import Any, Mapping

from auto_video.shot_intelligence.narrative_schema import NarrativeBeatDocument
from auto_video.shot_intelligence.timeline_schema import AudioReference, Timeline

from .transcript_schema import Transcript


BEAT_AUDIO_MAP_VERSION = "1.0.0"


def build_beat_audio_map(
    transcript: Mapping[str, Any] | Transcript,
    narrative_beats: Mapping[str, Any] | NarrativeBeatDocument,
) -> dict[str, Any]:
    transcript_doc = (
        transcript if isinstance(transcript, Transcript) else Transcript.from_dict(transcript)
    )
    beats_doc = (
        narrative_beats
        if isinstance(narrative_beats, NarrativeBeatDocument)
        else NarrativeBeatDocument.from_dict(narrative_beats)
    )
    joined, spans = _transcript_character_spans(transcript_doc)
    cursor = 0
    rows: list[dict[str, Any]] = []
    for beat in beats_doc.beats:
        start_index = joined.find(beat.text, cursor)
        if start_index < 0:
            start_index = joined.find(beat.text)
        if start_index < 0:
            raise ValueError(
                f"narrative beat {beat.beat_id} is not a verbatim Transcript excerpt"
            )
        end_index = start_index + len(beat.text)
        source_start = _character_time(start_index, spans, boundary="start")
        source_end = _character_time(end_index, spans, boundary="end")
        if source_end <= source_start:
            raise ValueError(f"narrative beat {beat.beat_id} has no positive audio range")
        segment_ids = [
            span["segment_id"]
            for span in spans
            if start_index < span["char_end"] and end_index > span["char_start"]
        ]
        rows.append(
            {
                "beat_id": beat.beat_id,
                "source_start": round(source_start, 6),
                "source_end": round(source_end, 6),
                "duration": round(source_end - source_start, 6),
                "transcript_segment_ids": segment_ids,
                "text_sha256": hashlib.sha256(beat.text.encode("utf-8")).hexdigest(),
            }
        )
        cursor = end_index
    payload = {
        "schema_version": BEAT_AUDIO_MAP_VERSION,
        "transcript_id": transcript_doc.transcript_id,
        "source_video": transcript_doc.source_video,
        "mapping_policy": (
            "exact beat-text character span mapped linearly inside timestamped ASR segments"
        ),
        "beats": rows,
    }
    validate_beat_audio_map(payload, beats_doc)
    return payload


def attach_beat_audio_references(
    timeline: Mapping[str, Any] | Timeline,
    beat_audio_map: Mapping[str, Any],
    *,
    duration_tolerance_seconds: float = 0.25,
) -> Timeline:
    document = timeline if isinstance(timeline, Timeline) else Timeline.from_dict(timeline)
    if duration_tolerance_seconds < 0:
        raise ValueError("duration_tolerance_seconds must not be negative")
    rows = _audio_rows(beat_audio_map)
    clips = []
    grouped: list[tuple[str, list[Any]]] = []
    for clip in document.clips:
        if grouped and grouped[-1][0] == clip.beat_id:
            grouped[-1][1].append(clip)
        else:
            grouped.append((clip.beat_id, [clip]))
    seen_beats: set[str] = set()
    for beat_id, beat_clips in grouped:
        if beat_id in seen_beats:
            raise ValueError(f"compound Timeline beat {beat_id} is not contiguous")
        seen_beats.add(beat_id)
        row = rows.get(beat_id)
        if row is None:
            raise ValueError(f"Timeline beat {beat_id} has no source-audio mapping")
        mapped_duration = float(row["duration"])
        visual_duration = sum(clip.duration for clip in beat_clips)
        if abs(mapped_duration - visual_duration) > duration_tolerance_seconds:
            raise ValueError(
                f"beat {beat_id} visual duration {visual_duration:.3f}s differs from grounded "
                f"beat audio {mapped_duration:.3f}s"
            )
        source_start = float(row["source_start"])
        declared_end = float(row["source_end"])
        segment_ids = [str(value) for value in row["transcript_segment_ids"]]
        cursor = source_start
        for clip in beat_clips:
            source_end = cursor + clip.duration
            if source_end > declared_end + duration_tolerance_seconds:
                raise ValueError(f"clip {clip.clip_id} would overrun grounded beat audio")
            reference = AudioReference(
                transcript_segment_id="+".join(segment_ids),
                start=round(cursor, 6),
                end=round(source_end, 6),
                alignment_score=1.0,
            )
            reference.validate()
            clips.append(replace(clip, audio_reference=reference))
            cursor = source_end
    enriched = replace(document, clips=tuple(clips))
    enriched.validate()
    return enriched


def validate_beat_audio_map(
    payload: Mapping[str, Any],
    narrative_beats: NarrativeBeatDocument | None = None,
) -> None:
    if payload.get("schema_version") != BEAT_AUDIO_MAP_VERSION:
        raise ValueError("unsupported beat audio map schema_version")
    if not str(payload.get("transcript_id") or "") or not str(
        payload.get("source_video") or ""
    ):
        raise ValueError("beat audio map requires Transcript identity")
    rows = _audio_rows(payload)
    ordered = list(rows)
    if narrative_beats is not None:
        expected = [beat.beat_id for beat in narrative_beats.beats]
        if ordered != expected:
            raise ValueError("beat audio map must cover every narrative beat in order")


def beat_audio_durations(payload: Mapping[str, Any]) -> dict[str, float]:
    return {
        beat_id: float(row["duration"])
        for beat_id, row in _audio_rows(payload).items()
    }


def _transcript_character_spans(
    transcript: Transcript,
) -> tuple[str, list[dict[str, Any]]]:
    pieces: list[str] = []
    spans: list[dict[str, Any]] = []
    cursor = 0
    for index, segment in enumerate(transcript.segments):
        if index:
            pieces.append("\n")
            cursor += 1
        start = cursor
        pieces.append(segment.text)
        cursor += len(segment.text)
        spans.append(
            {
                "segment_id": segment.segment_id,
                "char_start": start,
                "char_end": cursor,
                "time_start": segment.start,
                "time_end": segment.end,
            }
        )
    return "".join(pieces), spans


def _character_time(
    character_index: int,
    spans: list[dict[str, Any]],
    *,
    boundary: str,
) -> float:
    for index, span in enumerate(spans):
        start = int(span["char_start"])
        end = int(span["char_end"])
        contains = start <= character_index < end
        if boundary == "end":
            contains = start < character_index <= end
        if contains:
            ratio = (character_index - start) / max(1, end - start)
            return float(span["time_start"]) + ratio * (
                float(span["time_end"]) - float(span["time_start"])
            )
        if character_index < start:
            return float(span["time_start"])
        if character_index == end and boundary == "start" and index + 1 < len(spans):
            return float(spans[index + 1]["time_start"])
    if not spans:
        raise ValueError("Transcript requires timestamped segments")
    return float(spans[-1]["time_end"])


def _audio_rows(payload: Mapping[str, Any]) -> dict[str, Mapping[str, Any]]:
    raw = payload.get("beats")
    if not isinstance(raw, list) or not raw:
        raise ValueError("beat audio map requires beats")
    output: dict[str, Mapping[str, Any]] = {}
    previous_end = 0.0
    for row in raw:
        if not isinstance(row, Mapping):
            raise ValueError("beat audio mapping row must be an object")
        required = {
            "beat_id",
            "source_start",
            "source_end",
            "duration",
            "transcript_segment_ids",
            "text_sha256",
        }
        if set(row) != required:
            raise ValueError("beat audio mapping row fields do not match contract")
        beat_id = str(row["beat_id"] or "")
        if not beat_id or beat_id in output:
            raise ValueError("beat audio map requires unique beat IDs")
        start = float(row["source_start"])
        end = float(row["source_end"])
        duration = float(row["duration"])
        if start < 0 or end <= start or abs(duration - (end - start)) > 1e-3:
            raise ValueError(f"invalid source audio range for {beat_id}")
        if start < previous_end - 1e-6:
            raise ValueError("beat audio ranges must preserve non-overlapping source order")
        segment_ids = row["transcript_segment_ids"]
        if not isinstance(segment_ids, list) or not segment_ids:
            raise ValueError(f"beat audio range {beat_id} requires segment provenance")
        output[beat_id] = row
        previous_end = end
    return output
