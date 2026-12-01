from __future__ import annotations

import json
import os
import re
import subprocess
import unicodedata
from pathlib import Path
from typing import Any, Mapping

from auto_video.audio_intelligence.narration_timing import (
    load_validated_narration_beat_durations,
    measured_narration_boundary_times,
    MissingSubtitleAcousticAnchor,
    project_measured_narration_chunks,
)
from auto_video.audio_intelligence.subtitle_schema import SubtitleCue, SubtitleDocument
from auto_video.media_production.final_renderer import (
    _select_subtitle_ffmpeg,
    _subtitle_ffmpeg_candidates,
)
from auto_video.media_production.subtitle_renderer import (
    DEFAULT_SUBTITLE_MAX_CHARS_PER_LINE,
    DEFAULT_SUBTITLE_MAX_LINES,
    SubtitleRenderConfig,
    SubtitleRenderer,
    split_subtitle_text,
    wrap_subtitle_text,
    _is_safe_text_break,
)
from auto_video.shot_intelligence.narrative_schema import NarrativeBeatDocument
from auto_video.shot_intelligence.render_schema import RenderConfig
from auto_video.shot_intelligence.render_tools import (
    audio_streams,
    frame_rate,
    media_duration,
    probe_media,
    resolve_executable,
    sha256_file,
    video_streams,
    video_stream_time_bounds,
    write_json_atomic,
)

from .assignment_schema import MultiSourceTimeline
from .common import fingerprint, resolve_project_path
from .foley import validate_foley_mix_for_render
from .media_schema import FFmpegInputSource, MultiSourceFinalMediaArtifact
from .section_transitions import (
    validate_resolved_section_transition_cards,
    write_section_transition_ass,
)
from .slow_motion import validate_slow_motion_plan_for_render


MIN_STREAM_SYNC_TOLERANCE_SECONDS = 0.1


def validate_external_narration(
    narration_path: Path | str,
    *,
    ffprobe_path: Path | str | None = None,
) -> dict[str, Any]:
    source = Path(narration_path).expanduser().resolve()
    if not source.is_file():
        raise FileNotFoundError(f"external narration audio does not exist: {source}")
    ffprobe = resolve_executable("ffprobe", ffprobe_path)
    if ffprobe is None:
        raise ValueError("ffprobe is required to validate external narration")
    probe = probe_media(ffprobe, source)
    streams = audio_streams(probe)
    duration = media_duration(probe)
    if not streams:
        raise ValueError("external narration must contain an audio stream")
    if duration <= 0:
        raise ValueError("external narration duration must be positive")
    stream = streams[0]
    return {
        "path": str(source),
        "sha256": sha256_file(source),
        "duration": round(duration, 6),
        "codec": str(stream.get("codec_name") or ""),
        "sample_rate": int(stream.get("sample_rate") or 0),
        "channels": int(stream.get("channels") or 0),
    }


def build_multi_source_subtitles(
    beats: NarrativeBeatDocument,
    timeline: MultiSourceTimeline,
) -> SubtitleDocument:
    ranges = timeline.beat_ranges()
    cues: list[SubtitleCue] = []
    cue_index = 1
    for beat in beats.beats:
        if beat.beat_id not in ranges:
            raise ValueError(f"subtitle stage beat has no Timeline range: {beat.beat_id}")
        start, end = ranges[beat.beat_id]
        if start < 0 or end <= start or end > timeline.duration + 1e-6:
            raise ValueError(f"subtitle stage beat range is invalid: {beat.beat_id}")
        segments = _subtitle_text_segments(beat.text)
        weights = [max(1, len(re.sub(r"\s+", "", value))) for value in segments]
        total_weight = sum(weights)
        consumed_weight = 0
        for segment_index, (segment, weight) in enumerate(
            zip(segments, weights, strict=True)
        ):
            cue_start = start + (end - start) * consumed_weight / total_weight
            consumed_weight += weight
            cue_end = (
                end
                if segment_index == len(segments) - 1
                else start + (end - start) * consumed_weight / total_weight
            )
            cues.append(
                SubtitleCue(
                    f"subtitle_{cue_index:04d}",
                    round(cue_start, 6),
                    round(cue_end, 6),
                    segment,
                )
            )
            cue_index += 1
    result = SubtitleDocument(
        transcript_id=f"external_narration_{timeline.project_id}",
        subtitles=tuple(cues),
    )
    result.validate()
    return result


def _subtitle_text_segments(text: str) -> list[str]:
    """Create sequential subtitle cues that each render in at most two lines."""

    normalized = str(text).strip()
    if not normalized:
        raise ValueError("subtitle text must not be empty")
    sentences = [
        value.strip()
        for value in re.findall(r".+?(?:[。！？!?；;]+|$)", normalized)
        if value.strip()
    ]
    return [
        chunk
        for sentence in (sentences or [normalized])
        for chunk in split_subtitle_text(
            sentence,
            DEFAULT_SUBTITLE_MAX_CHARS_PER_LINE,
            DEFAULT_SUBTITLE_MAX_LINES,
        )
    ]


def build_speech_aligned_multi_source_subtitles(
    beats: NarrativeBeatDocument,
    timeline: MultiSourceTimeline,
    timing_reference_srt: Path | str,
) -> SubtitleDocument:
    """Build exact-script subtitles from speech-synthesis sentence boundaries.

    The normal multi-source fallback allocates cue time from Timeline beat ranges.
    That is structurally valid but it is not speech alignment: pauses and speaking
    rate vary from sentence to sentence.  A TTS timing reference supplies the
    actual sentence starts and ends while the displayed text remains the frozen
    Narrative Beat script, never text copied from ASR or provider metadata.
    """

    reference_path = Path(timing_reference_srt).expanduser().resolve()
    if not reference_path.is_file():
        raise FileNotFoundError(
            f"subtitle timing reference does not exist: {reference_path}"
        )
    frozen_script = " ".join(beat.text.strip() for beat in beats.beats)
    reference = _read_srt_cues(reference_path)
    script_segments = _align_frozen_script_to_timing_reference(
        frozen_script,
        [value[2] for value in reference],
    )

    starts = [float(value[0]) for value in reference]
    ends = [float(value[1]) for value in reference]
    for index, (segment, (_, _, reference_text)) in enumerate(
        zip(script_segments, reference, strict=True),
        start=1,
    ):
        if _normalized_spoken_text(segment) != _normalized_spoken_text(reference_text):
            raise ValueError(
                "subtitle timing reference text does not match frozen narration "
                f"at cue {index}"
            )

    # Edge sentence metadata can overlap adjacent boundaries by a few tens of
    # milliseconds.  Split only that overlap at its midpoint; do not otherwise
    # replace real speech timings with a text-weighted approximation.
    for index in range(len(starts) - 1):
        if ends[index] > starts[index + 1]:
            boundary = (ends[index] + starts[index + 1]) / 2.0
            ends[index] = boundary
            starts[index + 1] = boundary

    cues: list[SubtitleCue] = []
    cue_index = 1
    for reference_index, (segment, start, end) in enumerate(
        zip(script_segments, starts, ends, strict=True), start=1
    ):
        start = max(0.0, start)
        end = min(float(timeline.duration), end)
        if end <= start:
            raise ValueError(
                "subtitle timing reference produced an invalid cue at "
                f"{reference_index}"
            )
        readable_segments = list(
            split_subtitle_text(
                segment,
                DEFAULT_SUBTITLE_MAX_CHARS_PER_LINE,
                DEFAULT_SUBTITLE_MAX_LINES,
            )
        )
        weights = [
            max(1, len(re.sub(r"\s+", "", value)))
            for value in readable_segments
        ]
        total_weight = sum(weights)
        consumed_weight = 0
        for segment_index, (readable, weight) in enumerate(
            zip(readable_segments, weights, strict=True)
        ):
            cue_start = start + (end - start) * consumed_weight / total_weight
            consumed_weight += weight
            cue_end = (
                end
                if segment_index == len(readable_segments) - 1
                else start + (end - start) * consumed_weight / total_weight
            )
            cues.append(
                SubtitleCue(
                    subtitle_id=f"subtitle_{cue_index:04d}",
                    start=round(cue_start, 6),
                    end=round(cue_end, 6),
                    text=readable,
                )
            )
            cue_index += 1
    result = SubtitleDocument(
        transcript_id=f"speech_aligned_narration_{timeline.project_id}",
        subtitles=tuple(cues),
    )
    result.validate()
    return result


def build_narration_beat_timed_multi_source_subtitles(
    beats: NarrativeBeatDocument,
    timeline: MultiSourceTimeline,
    narration_path: Path | str,
    timing_path: Path | str,
) -> SubtitleDocument:
    """Build exact-script subtitles from the measured narration-unit clock.

    Atomic visual decomposition deliberately permits one narration unit to own
    several visual-only child beats.  Those children have no spoken text and
    therefore cannot be used as a subtitle document.  The narration timing
    artifact is co-produced from the frozen script and exact WAV, so it remains
    the subtitle clock while the visual Timeline independently changes shots.
    """

    durations = load_validated_narration_beat_durations(
        timing_path,
        beats,
        narration_path,
        expected_audio_duration=float(timeline.duration),
    )
    chunks = [chunk for beat in beats.beats for chunk in _subtitle_text_segments(beat.text)]
    try:
        measured_ranges = project_measured_narration_chunks(timing_path, beats, narration_path, chunks)
    except MissingSubtitleAcousticAnchor:
        chunks = _resegment_subtitles_on_measured_boundaries(beats, timing_path, narration_path)
        measured_ranges = project_measured_narration_chunks(timing_path, beats, narration_path, chunks)
    if measured_ranges is not None:
        result = SubtitleDocument(
            transcript_id=f"measured_speech_narration_{timeline.project_id}",
            subtitles=tuple(SubtitleCue(subtitle_id=f"subtitle_{index:04d}",
                start=start, end=end, text=chunk)
                for index, (chunk, (start, end)) in enumerate(zip(chunks, measured_ranges, strict=True), 1)),
        )
        result.validate()
        return result
    # Read-only compatibility for historical artifacts without a sealed clock.
    cues: list[SubtitleCue] = []
    cue_index = 1
    cursor = 0.0
    for beat in beats.beats:
        duration = float(durations[beat.beat_id])
        start = cursor
        end = cursor + duration
        segments = _subtitle_text_segments(beat.text)
        weights = [max(1, len(re.sub(r"\s+", "", value))) for value in segments]
        total_weight = sum(weights)
        consumed_weight = 0
        for segment_index, (segment, weight) in enumerate(
            zip(segments, weights, strict=True)
        ):
            cue_start = start + duration * consumed_weight / total_weight
            consumed_weight += weight
            cue_end = (
                end
                if segment_index == len(segments) - 1
                else start + duration * consumed_weight / total_weight
            )
            cues.append(
                SubtitleCue(
                    subtitle_id=f"subtitle_{cue_index:04d}",
                    start=round(cue_start, 6),
                    end=round(cue_end, 6),
                    text=segment,
                )
            )
            cue_index += 1
        cursor = end
    if abs(cursor - float(timeline.duration)) > 1e-3:
        raise ValueError("narration beat timing does not cover the visual Timeline")
    result = SubtitleDocument(
        transcript_id=f"beat_aligned_narration_{timeline.project_id}",
        subtitles=tuple(cues),
    )
    result.validate()
    return result


def _resegment_subtitles_on_measured_boundaries(
    beats: NarrativeBeatDocument, timing_path: Path | str, narration_path: Path | str,
) -> list[str]:
    """Move display breaks, never timestamps or frozen narration characters.

    A local recognition mismatch can leave a gap inside an otherwise sound clock.
    Repartition only affected narration units at legal word/display breaks with
    the original two-sided anchor gate. Every cue must still fit two lines.
    """
    times = measured_narration_boundary_times(timing_path, beats, narration_path)
    if times is None:
        raise MissingSubtitleAcousticAnchor("subtitle resegmentation requires a measured speech clock")
    limit, lines = DEFAULT_SUBTITLE_MAX_CHARS_PER_LINE, DEFAULT_SUBTITLE_MAX_LINES
    capacity = limit * lines
    output = []
    offset = 0
    for beat in beats.beats:
        value = " ".join(beat.text.strip().split())
        original = _subtitle_text_segments(value)
        expected = []
        cursor = offset
        for chunk in original:
            cursor += len(_normalized_spoken_text(chunk))
            expected.append(cursor)
        if all(boundary in times for boundary in expected):
            output.extend(original)
            offset = cursor
            continue
        # A narration unit's measured parent edges remain fixed. Candidate text
        # boundaries are word-safe and must have valid measured timestamps.
        candidates = [(0, offset)]
        for index in range(1, len(value)):
            if _is_safe_text_break(value, index):
                boundary = offset + len(_normalized_spoken_text(value[:index]))
                if boundary in times:
                    candidates.append((index, boundary))
        candidates.append((len(value), cursor))
        # Bounded DAG over this one narration unit. Fewer cues and proximity to
        # original display cuts break ties; acoustic times are never adjusted.
        best = {0: ((0, 0, 0), [])}
        for end_index in range(1, len(candidates)):
            end, boundary = candidates[end_index]
            choices = []
            for start_index in range(end_index - 1, -1, -1):
                start, start_boundary = candidates[start_index]
                text = value[start:end].strip()
                if len(text) > capacity:
                    break
                if start_index not in best or not _normalized_spoken_text(text):
                    continue
                if times[boundary] <= times[start_boundary] + 1e-6:
                    continue
                wrapped = wrap_subtitle_text(text, limit, "\n").splitlines()
                if len(wrapped) > lines or any(len(line) > limit for line in wrapped):
                    continue
                prior_score, prior_chunks = best[start_index]
                score = (prior_score[0] + 1,
                    prior_score[1] + min(abs(boundary - point) for point in expected),
                    prior_score[2] + (capacity - len(text)) ** 2)
                choices.append((score, [*prior_chunks, text]))
            if choices:
                best[end_index] = min(choices, key=lambda item: item[0])
        if len(candidates) - 1 not in best:
            raise MissingSubtitleAcousticAnchor(
                "subtitle text cannot fit readable cues at measured acoustic boundaries")
        output.extend(best[len(candidates) - 1][1])
        offset = cursor
    if "".join(_normalized_spoken_text(chunk) for chunk in output) != "".join(
        _normalized_spoken_text(beat.text) for beat in beats.beats
    ):
        raise ValueError("acoustic subtitle resegmentation changed the frozen narration")
    if "".join(_normalized_display_text(chunk) for chunk in output) != "".join(
        _normalized_display_text(beat.text) for beat in beats.beats
    ):
        raise ValueError("acoustic subtitle resegmentation changed frozen display characters")
    return output


def _align_frozen_script_to_timing_reference(
    frozen_script: str,
    reference_texts: list[str],
) -> list[str]:
    """Split frozen narration at the boundaries emitted by the TTS engine.

    Punctuation is not a reliable sentence-boundary contract: Edge may keep a
    semicolon inside one cue while a local readability splitter treats it as two
    sentences.  The sidecar was co-produced from the same narration, so use its
    normalized character spans as timing boundaries while taking every displayed
    character from the frozen script.  Provider punctuation can therefore guide
    timing but can never replace or rewrite narration text.
    """

    script = str(frozen_script).strip()
    if not script:
        raise ValueError("frozen narration script must not be empty")
    if not reference_texts:
        raise ValueError("subtitle timing reference must contain at least one cue")
    reference_normalized = [
        _normalized_spoken_text(value) for value in reference_texts
    ]
    if any(not value for value in reference_normalized):
        raise ValueError("subtitle timing reference contains an empty spoken cue")
    normalized_script = _normalized_spoken_text(script)
    if "".join(reference_normalized) != normalized_script:
        raise ValueError(
            "subtitle timing reference text does not match frozen narration"
        )

    segments: list[str] = []
    start = 0
    cursor = 0
    consumed = 0
    target = 0
    for reference_index, normalized_reference in enumerate(reference_normalized):
        target += len(normalized_reference)
        if reference_index == len(reference_normalized) - 1:
            end = len(script)
        else:
            while cursor < len(script) and consumed < target:
                consumed += len(_normalized_spoken_text(script[cursor]))
                cursor += 1
            if consumed != target:
                raise ValueError(
                    "subtitle timing reference boundary splits a frozen narration "
                    f"character at cue {reference_index + 1}"
                )
            end = cursor
            while end < len(script) and not _normalized_spoken_text(script[end]):
                end += 1
            cursor = end
        segment = script[start:end].strip()
        if _normalized_spoken_text(segment) != normalized_reference:
            raise ValueError(
                "subtitle timing reference text does not match frozen narration "
                f"at cue {reference_index + 1}"
            )
        segments.append(segment)
        start = end
    return segments


def build_narration_aware_multi_source_subtitles(
    beats: NarrativeBeatDocument,
    timeline: MultiSourceTimeline,
    narration_path: Path | str,
) -> SubtitleDocument:
    """Prefer a proven co-produced sentence-boundary sidecar.

    Historical projects can predate ``narration_artifact.json`` and therefore
    retain the filename-based discovery behavior.  Once a narration artifact is
    present, however, it is the source of truth: an undeclared or hash-mismatched
    sidecar may belong to an earlier TTS provider and must not drive subtitles for
    the current audio.
    """

    audio = Path(narration_path).expanduser().resolve()
    timing_reference = _validated_sentence_boundary_reference(audio)
    if timing_reference is not None:
        return build_speech_aligned_multi_source_subtitles(
            beats, timeline, timing_reference
        )
    beat_timing_reference = _validated_beat_timing_reference(audio)
    if beat_timing_reference is not None:
        return build_narration_beat_timed_multi_source_subtitles(
            beats,
            timeline,
            audio,
            beat_timing_reference,
        )
    return build_multi_source_subtitles(beats, timeline)


def _validated_beat_timing_reference(audio: Path) -> Path | None:
    """Resolve the narration-unit clock declared by this exact audio artifact."""

    artifact_path = audio.with_name("narration_artifact.json")
    if not artifact_path.is_file():
        return None
    try:
        artifact = json.loads(artifact_path.read_text(encoding="utf-8"))
        synthesis = artifact.get("synthesis") if isinstance(artifact, Mapping) else None
        declared_audio = artifact.get("audio_path") if isinstance(artifact, Mapping) else None
        expected_audio_hash = (
            artifact.get("audio_sha256") if isinstance(artifact, Mapping) else None
        )
        if (
            not isinstance(synthesis, Mapping)
            or declared_audio != audio.name
            or not isinstance(expected_audio_hash, str)
            or sha256_file(audio) != expected_audio_hash
        ):
            return None
        timing_name = synthesis.get("beat_timing_path")
        expected_fingerprint = synthesis.get("beat_timing_fingerprint")
        if (
            not isinstance(timing_name, str)
            or Path(timing_name).name != timing_name
            or not isinstance(expected_fingerprint, str)
        ):
            return None
        timing_path = (audio.parent / timing_name).resolve()
        if not timing_path.is_file():
            return None
        timing = json.loads(timing_path.read_text(encoding="utf-8"))
        if (
            not isinstance(timing, Mapping)
            or timing.get("fingerprint") != expected_fingerprint
            or timing.get("audio_sha256") != expected_audio_hash
        ):
            return None
        return timing_path
    except (OSError, TypeError, ValueError):
        return None


def _validated_sentence_boundary_reference(audio: Path) -> Path | None:
    timing_reference = audio.with_name(f"{audio.stem}.sentence_boundaries.srt")
    if not timing_reference.is_file():
        return None

    artifact_path = audio.with_name("narration_artifact.json")
    if not artifact_path.is_file():
        # Backward compatibility for projects created before narration provenance
        # was recorded. Text equality is still checked by the aligned builder.
        return timing_reference

    try:
        artifact = json.loads(artifact_path.read_text(encoding="utf-8"))
        if not isinstance(artifact, Mapping):
            return None
        declared_audio = artifact.get("audio_path")
        expected_audio_hash = artifact.get("audio_sha256")
        synthesis = artifact.get("synthesis")
        if (
            not isinstance(declared_audio, str)
            or Path(declared_audio).name != declared_audio
            or declared_audio != audio.name
            or not isinstance(expected_audio_hash, str)
            or sha256_file(audio) != expected_audio_hash
            or not isinstance(synthesis, Mapping)
        ):
            return None

        boundary_name = synthesis.get("sentence_boundary_path")
        expected_boundary_hash = synthesis.get("sentence_boundary_sha256")
        if (
            not isinstance(boundary_name, str)
            or Path(boundary_name).name != boundary_name
            or not isinstance(expected_boundary_hash, str)
        ):
            return None
        declared_boundary = (audio.parent / boundary_name).resolve()
        if (
            declared_boundary != timing_reference
            or sha256_file(timing_reference) != expected_boundary_hash
        ):
            return None

        expected_count = synthesis.get("sentence_boundary_count")
        if expected_count is not None and (
            isinstance(expected_count, bool)
            or not isinstance(expected_count, int)
            or expected_count <= 0
            or timing_reference.read_text(encoding="utf-8").count(" --> ")
            != expected_count
        ):
            return None
        return timing_reference
    except (OSError, TypeError, ValueError, json.JSONDecodeError):
        # Subtitle provenance is an audit aid. A damaged/stale sidecar should
        # degrade to measured Timeline timing, not block an otherwise valid render.
        return None


def subtitle_document_matches_srt(
    subtitles: SubtitleDocument,
    path: Path | str,
    *,
    timing_tolerance: float = 0.0015,
) -> bool:
    """Check a rendered SRT against the structured cue text and timing."""

    try:
        rendered = _read_srt_cues(Path(path).expanduser().resolve())
    except (OSError, ValueError):
        return False
    if len(rendered) != len(subtitles.subtitles):
        return False
    for cue, (start, end, text) in zip(
        subtitles.subtitles, rendered, strict=True
    ):
        if (
            abs(cue.start - start) > timing_tolerance
            or abs(cue.end - end) > timing_tolerance
            or _normalized_display_text(cue.text) != _normalized_display_text(text)
        ):
            return False
    return True


def _read_srt_cues(path: Path) -> list[tuple[float, float, str]]:
    content = path.read_text(encoding="utf-8-sig").replace("\r\n", "\n")
    blocks = [value for value in re.split(r"\n{2,}", content.strip()) if value.strip()]
    cues: list[tuple[float, float, str]] = []
    for block in blocks:
        lines = [value.strip() for value in block.splitlines()]
        if len(lines) < 3 or not lines[0].isdigit() or "-->" not in lines[1]:
            raise ValueError(f"invalid subtitle timing reference block: {block[:80]!r}")
        left, right = (value.strip() for value in lines[1].split("-->", 1))
        start = _srt_timestamp_seconds(left)
        end = _srt_timestamp_seconds(right)
        text = " ".join(value for value in lines[2:] if value).strip()
        if end <= start or not text:
            raise ValueError("subtitle timing reference contains an empty or reversed cue")
        cues.append((start, end, text))
    if not cues:
        raise ValueError("subtitle timing reference contains no cues")
    if any(cues[index][0] < cues[index - 1][0] for index in range(1, len(cues))):
        raise ValueError("subtitle timing reference cues are not ordered")
    return cues


def _srt_timestamp_seconds(value: str) -> float:
    match = re.fullmatch(r"(\d+):(\d{2}):(\d{2})[,.](\d{3})", value)
    if match is None:
        raise ValueError(f"invalid SRT timestamp: {value!r}")
    hours, minutes, seconds, milliseconds = (int(item) for item in match.groups())
    if minutes >= 60 or seconds >= 60:
        raise ValueError(f"invalid SRT timestamp: {value!r}")
    return hours * 3600.0 + minutes * 60.0 + seconds + milliseconds / 1000.0


def _normalized_spoken_text(value: str) -> str:
    normalized = unicodedata.normalize("NFKC", value).casefold()
    return "".join(char for char in normalized if char.isalnum())


def _normalized_display_text(value: str) -> str:
    return re.sub(r"\s+", "", unicodedata.normalize("NFKC", value))


def _validate_background_music_plan(
    value: Mapping[str, Any],
    *,
    ffprobe: Path,
) -> dict[str, Any]:
    if not isinstance(value, Mapping):
        raise ValueError("background-music plan must be an object")
    declared = value.get("fingerprint")
    if declared != fingerprint(
        {key: item for key, item in value.items() if key != "fingerprint"}
    ):
        raise ValueError("background-music plan fingerprint mismatch")
    asset = value.get("audio_asset")
    mix = value.get("mix")
    if not isinstance(asset, Mapping) or not isinstance(mix, Mapping):
        raise ValueError("background-music plan lacks audio asset or mix settings")
    path = Path(str(asset.get("local_path") or "")).expanduser().resolve()
    if not path.is_file() or asset.get("sha256") != sha256_file(path):
        raise ValueError("background-music audio asset is missing or changed")
    probe = probe_media(ffprobe, path)
    # MP3 files may legally carry an embedded cover image.  FFprobe reports
    # that attached picture as a video stream, but it is not a playable video
    # track and the render graph already selects the first audio stream
    # explicitly (`<input>:a:0`).  Rejecting every video stream here caused
    # otherwise valid YouTube BGM downloads to fail at render time.  Keep the
    # actual safety invariant (exactly one audio stream), while allowing only
    # streams explicitly marked as attached cover art; a real video stream is
    # still rejected and no cover stream is mapped into the output.
    video = [
        stream for stream in video_streams(probe)
        if not _is_embedded_cover_art_stream(stream)
    ]
    if len(audio_streams(probe)) != 1 or video:
        raise ValueError("background-music asset must contain one audio stream only")
    if media_duration(probe) <= 0:
        raise ValueError("background-music asset duration must be positive")

    ranges = {
        "gain_db": (-30.0, -14.0),
        "ducking_strength": (0.3, 0.85),
        "fade_in_seconds": (0.5, 5.0),
        "fade_out_seconds": (1.0, 6.0),
    }
    result: dict[str, Any] = {"path": path}
    for name, (minimum, maximum) in ranges.items():
        raw = mix.get(name)
        if isinstance(raw, bool) or not isinstance(raw, (int, float)):
            raise TypeError(f"background-music {name} must be numeric")
        number = float(raw)
        if not minimum <= number <= maximum:
            raise ValueError(
                f"background-music {name} must be in [{minimum}, {maximum}]"
            )
        result[name] = number
    return result


def _is_embedded_cover_art_stream(stream: Mapping[str, Any]) -> bool:
    disposition = stream.get("disposition")
    if isinstance(disposition, Mapping):
        try:
            if int(disposition.get("attached_pic") or 0) == 1:
                return True
        except (TypeError, ValueError):
            pass
    codec = str(stream.get("codec_name") or "").casefold()
    tags = stream.get("tags")
    tag_text = ""
    if isinstance(tags, Mapping):
        tag_text = " ".join(str(value) for value in tags.values()).casefold()
    return codec in {"mjpeg", "jpeg", "png"} and "cover" in tag_text


class MultiSourceMediaRenderer:
    """Render a qualified multi-source Timeline with one external narration track."""

    name = "multi-source-filter-complex-renderer-v3-global-acoustic-cut-clock"

    def __init__(
        self,
        *,
        ffmpeg_path: Path | str | None = None,
        ffprobe_path: Path | str | None = None,
        allow_drawtext_fallback: bool = False,
    ) -> None:
        requested = resolve_executable("ffmpeg", ffmpeg_path)
        self.ffprobe = resolve_executable("ffprobe", ffprobe_path)
        if self.ffprobe is None:
            raise ValueError("ffprobe is required for multi-source rendering")
        self.ffmpeg, self.subtitle_filters = _select_subtitle_ffmpeg(
            _subtitle_ffmpeg_candidates(requested),
            allow_drawtext_fallback=allow_drawtext_fallback,
        )
        self.allow_drawtext_fallback = allow_drawtext_fallback

    def render(
        self,
        timeline: MultiSourceTimeline,
        narration_path: Path | str,
        subtitles: SubtitleDocument,
        output_root: Path | str,
        *,
        project_root: Path | str,
        render_config: Mapping[str, Any] | RenderConfig | None = None,
        subtitle_config: Mapping[str, Any] | SubtitleRenderConfig | None = None,
        section_transition_cards: Mapping[str, Any] | None = None,
        background_music: Mapping[str, Any] | None = None,
        foley_mix: Mapping[str, Any] | None = None,
        slow_motion_plan: Mapping[str, Any] | None = None,
    ) -> MultiSourceFinalMediaArtifact:
        if not isinstance(timeline, MultiSourceTimeline):
            raise ValueError("multi-source renderer requires MultiSourceTimeline")
        config = RenderConfig.from_dict(render_config)
        style = SubtitleRenderConfig.from_dict(subtitle_config or {
            "width": config.width,
            "height": config.height,
            "font_name": "Microsoft YaHei",
            "font_size": max(18, round(config.height * 0.045)),
            "outline": 2,
            "margin_v": max(24, round(config.height * 0.05)),
            "max_chars_per_line": 22,
        })
        narration = validate_external_narration(narration_path, ffprobe_path=self.ffprobe)
        sync_tolerance = max(
            config.duration_tolerance_frames / config.fps,
            MIN_STREAM_SYNC_TOLERANCE_SECONDS,
        )
        narration_delta = abs(float(narration["duration"]) - timeline.duration)
        if narration_delta > sync_tolerance + 1e-6:
            raise ValueError(
                "external narration duration differs from Timeline beyond the existing A/V "
                f"sync tolerance ({narration_delta:.6f}s > {sync_tolerance:.6f}s)"
            )
        output_root_path = Path(output_root).expanduser().resolve()
        media_dir = output_root_path / "media_production"
        media_dir.mkdir(parents=True, exist_ok=True)
        subtitle_outputs = SubtitleRenderer().render(subtitles, media_dir, style)
        output = media_dir / "final.mp4"
        partial = media_dir / ".final.partial.mp4"
        command_log = media_dir / "ffmpeg_commands.txt"
        stdout_log = media_dir / "ffmpeg_stdout.log"
        stderr_log = media_dir / "ffmpeg_stderr.log"
        duration_repair_audit_path = media_dir / "duration_repair_audit.json"
        partial.unlink(missing_ok=True)
        duration_repair_audit_path.unlink(missing_ok=True)

        source_ids = tuple(sorted(timeline.source_ids_used))
        source_paths: dict[str, Path] = {}
        source_frame_rates: dict[str, float] = {}
        input_sources: list[FFmpegInputSource] = []
        portable_by_source = {clip.source_id: clip.source_path for clip in timeline.clips}
        for source_id in source_ids:
            declared = {clip.source_path for clip in timeline.clips if clip.source_id == source_id}
            if len(declared) != 1:
                raise ValueError(f"render source {source_id} has inconsistent Timeline source paths")
        for index, source_id in enumerate(source_ids):
            portable = portable_by_source[source_id]
            source = resolve_project_path(project_root, portable)
            if not source.is_file():
                raise FileNotFoundError(f"render source {source_id} does not exist: {source}")
            probe = probe_media(self.ffprobe, source)
            if not video_streams(probe):
                raise ValueError(f"render source {source_id} has no video stream")
            video_start, source_duration = video_stream_time_bounds(probe)
            if source_duration <= 0:
                raise ValueError(f"render source {source_id} has invalid duration")
            for clip in timeline.clips:
                if clip.source_id == source_id and (
                    clip.source_in < video_start - 1e-3 or clip.source_out > source_duration + 1e-3
                ):
                    raise ValueError(f"render clip {clip.clip_id} exceeds source {source_id} media duration")
            source_paths[source_id] = source
            source_frame_rates[source_id] = frame_rate(
                video_streams(probe)[0].get("avg_frame_rate")
                or video_streams(probe)[0].get("r_frame_rate")
            )
            input_sources.append(FFmpegInputSource(source_id, index, portable))

        slow_motion_by_clip = (
            validate_slow_motion_plan_for_render(slow_motion_plan, timeline)
            if slow_motion_plan is not None
            else {}
        )

        command = [str(self.ffmpeg), "-y", "-hide_banner"]
        for source_id in source_ids:
            command.extend(["-i", str(source_paths[source_id])])
        narration_index = len(source_ids)
        command.extend(["-i", str(Path(narration_path).expanduser().resolve())])
        resolved_music = (
            _validate_background_music_plan(
                background_music,
                ffprobe=self.ffprobe,
            )
            if background_music is not None
            else None
        )
        music_index: int | None = None
        if resolved_music is not None:
            music_index = narration_index + 1
            command.extend(
                ["-stream_loop", "-1", "-i", str(resolved_music["path"])]
            )
        resolved_foley = (
            validate_foley_mix_for_render(
                foley_mix,
                ffprobe=self.ffprobe,
                timeline=timeline,
            )
            if foley_mix is not None
            else None
        )
        foley_index: int | None = None
        if resolved_foley is not None:
            foley_index = narration_index + 1 + (1 if music_index is not None else 0)
            command.extend(["-i", str(resolved_foley["path"])])
        input_index = {item.source_id: item.input_index for item in input_sources}
        filters: list[str] = []
        video_labels: list[str] = []
        frame_clock_rows: list[dict[str, Any]] = []
        for index, clip in enumerate(timeline.clips):
            label = f"vclip{index}"
            slow_motion = slow_motion_by_clip.get(clip.clip_id)
            if slow_motion is None:
                source_start = clip.source_in
                source_end = clip.source_out
                temporal_filters = "setpts=PTS-STARTPTS,"
            else:
                source_start = float(slow_motion["effective_source_start"])
                source_end = float(slow_motion["effective_source_end"])
                speed = float(slow_motion["speed_factor"])
                interpolation_fps = config.fps / speed
                if source_frame_rates[clip.source_id] + 1e-6 >= interpolation_fps:
                    interpolation = f"fps={_num(interpolation_fps)}"
                else:
                    interpolation = (
                        f"minterpolate=fps={_num(interpolation_fps)}:"
                        "mi_mode=mci:mc_mode=aobmc:me_mode=bidir:vsbmc=1"
                    )
                temporal_filters = (
                    f"setpts=PTS-STARTPTS,{interpolation},"
                    f"setpts=PTS/{_num(speed)},"
                )
            # Preserve the source's camera motion.  A long same-beat/source run
            # is not evidence of static footage.  The former 3% zoom and animated
            # integer crop held its position before jumping on the chroma grid;
            # do not manufacture camera motion to satisfy a freeze gate.  Truly
            # frozen deliveries must still fail the unchanged cadence checks.
            spatial_filters = (
                f"scale={config.width}:{config.height}:"
                "force_original_aspect_ratio=decrease:flags=lanczos,"
                f"pad={config.width}:{config.height}:(ow-iw)/2:(oh-ih)/2:color=black,"
            )
            # Allocate frames from cumulative absolute AUDIO-clock boundaries,
            # never round each clip's duration independently. Native timestamps
            # after trim can otherwise accumulate a sub-frame offset per cut.
            first_frame = round(clip.timeline_in * config.fps)
            last_frame = round(clip.timeline_out * config.fps)
            allocated_frames = last_frame - first_frame
            if allocated_frames <= 0:
                raise ValueError("timeline clip is shorter than one output frame")
            # Native video already holds a frame until the next source sample.
            # Extend only that sampling tail, then trim to the exact allocation.
            # This cannot add a long freeze or alter another clip's audio clock.
            sampling_tail = 1.0 / source_frame_rates[clip.source_id] + 1.0 / config.fps
            frame_clock_filters = (
                f"fps={_num(config.fps)},"
                f"tpad=stop_mode=clone:stop_duration={_num(sampling_tail)},"
                f"trim=end_frame={allocated_frames},setpts=N/({_num(config.fps)}*TB),"
            )
            frame_clock_rows.append({
                "clip_id": clip.clip_id, "requested_start": clip.timeline_in,
                "requested_end": clip.timeline_out, "first_frame": first_frame,
                "last_frame_exclusive": last_frame, "frame_count": allocated_frames,
                "rendered_start": first_frame / config.fps,
                "rendered_end": last_frame / config.fps,
                "maximum_source_sampling_tail_seconds": sampling_tail,
            })
            filters.append(
                f"[{input_index[clip.source_id]}:v:0]"
                f"trim=start={_num(source_start)}:end={_num(source_end)},"
                f"{temporal_filters}"
                f"{frame_clock_filters}"
                f"{spatial_filters}"
                f"setsar=1,format={config.pixel_format}[{label}]"
            )
            video_labels.append(f"[{label}]")
        filters.append(
            "".join(video_labels)
            + f"concat=n={len(video_labels)}:v=1:a=0[vconcat_raw]"
        )
        # Each clip is already allocated by absolute boundaries. This final CFR
        # is idempotent; there is no independent per-clip rounding to accumulate.
        filters.append(f"[vconcat_raw]fps={_num(config.fps)}[vconcat]")
        write_json_atomic(media_dir / "clip_frame_clock.json", {
            "schema_version": "1.0.0", "policy": "global-audio-clock-rounded-boundaries-v1",
            "narration_sha256": narration["sha256"], "timeline_fingerprint": timeline.fingerprint,
            "fps": config.fps, "frame_count": sum(row["frame_count"] for row in frame_clock_rows),
            "maximum_cut_error_seconds": max(
                abs(row[requested] - row[rendered]) for row in frame_clock_rows
                for requested, rendered in (("requested_start", "rendered_start"), ("requested_end", "rendered_end"))),
            "clips": frame_clock_rows,
        })
        transition_input_label = "vconcat"
        if section_transition_cards is not None:
            resolved = validate_resolved_section_transition_cards(
                section_transition_cards,
                timeline_duration=timeline.duration,
            )
            cards = list(resolved["cards"])
            if cards:
                if "ass" not in self.subtitle_filters:
                    raise ValueError(
                        "section transition cards require the production libass renderer"
                    )
                write_section_transition_ass(
                    media_dir / "section_transitions.ass",
                    cards,
                    width=config.width,
                    height=config.height,
                )
                current_label = "vconcat"
                for index, card in enumerate(cards):
                    next_label = f"vtransitionbg{index}"
                    design = card["design"]
                    backdrop_color = str(design["backdrop_color"]).lstrip("#")
                    backdrop_opacity = _num(float(design["backdrop_opacity"]))
                    filters.append(
                        f"[{current_label}]drawbox=x=0:y=0:w=iw:h=ih:"
                        f"color=0x{backdrop_color}@{backdrop_opacity}:t=fill:"
                        f"enable='gte(t,{_num(card['start'])})*"
                        f"lt(t,{_num(card['end'])})'[{next_label}]"
                    )
                    current_label = next_label
                filters.append(
                    f"[{current_label}]ass=filename=section_transitions.ass"
                    "[vtransitions]"
                )
                transition_input_label = "vtransitions"
        ass_path = Path(subtitle_outputs["ass_path"])
        srt_path = Path(subtitle_outputs["srt_path"])
        if "ass" in self.subtitle_filters:
            subtitle_backend = "ass"
            filters.append(
                f"[{transition_input_label}]ass=filename=subtitles.ass[vfinal]"
            )
            video_map = "[vfinal]"
        elif "drawtext" in self.subtitle_filters and self.allow_drawtext_fallback:
            subtitle_backend = "drawtext"
            drawtext = Path(subtitle_outputs["drawtext_filter_path"]).read_text(encoding="utf-8")
            filters.extend(part.strip() for part in drawtext.replace("[0:v]", "[vconcat]").split(";") if part.strip())
            video_map = "[v_subtitled]"
        else:
            raise ValueError("multi-source render requires libass unless degraded drawtext is explicitly enabled")
        narration_filter = (
            f"[{narration_index}:a:0]aresample=48000,"
            "aformat=sample_fmts=fltp:channel_layouts=stereo,"
            f"apad,atrim=duration={_num(timeline.duration)},asetpts=N/SR/TB"
        )
        master_gain = f"volume={_num(config.master_audio_gain_db)}dB"
        if resolved_foley is None or foley_index is None:
            if resolved_music is None or music_index is None:
                filters.append(
                    narration_filter + "," + master_gain + ",alimiter=limit=0.97[aout]"
                )
            else:
                fade_out_start = max(
                    0.0,
                    timeline.duration - float(resolved_music["fade_out_seconds"]),
                )
                duck_ratio = 2.0 + 10.0 * float(
                    resolved_music["ducking_strength"]
                )
                filters.append(narration_filter + "[narration_raw]")
                filters.append("[narration_raw]asplit=2[narration_mix][narration_sidechain]")
                filters.append(
                    f"[{music_index}:a:0]aresample=48000,"
                    "aformat=sample_fmts=fltp:channel_layouts=stereo,"
                    f"volume={_num(resolved_music['gain_db'])}dB,"
                    f"afade=t=in:st=0:d={_num(resolved_music['fade_in_seconds'])},"
                    f"afade=t=out:st={_num(fade_out_start)}:"
                    f"d={_num(resolved_music['fade_out_seconds'])},"
                    f"atrim=duration={_num(timeline.duration)},asetpts=N/SR/TB[music_prepared]"
                )
                filters.append(
                    "[music_prepared][narration_sidechain]"
                    "sidechaincompress=threshold=0.02:"
                    f"ratio={_num(duck_ratio)}:attack=20:release=350[music_ducked]"
                )
                filters.append(
                    "[narration_mix][music_ducked]"
                    "amix=inputs=2:duration=first:dropout_transition=0,"
                    + master_gain + ",alimiter=limit=0.97[aout]"
                )
        else:
            fade_out_start = max(
                0.0,
                timeline.duration - float(resolved_music["fade_out_seconds"]),
            ) if resolved_music is not None else 0.0
            music_duck_ratio = 2.0 + 10.0 * float(
                resolved_music["ducking_strength"]
            ) if resolved_music is not None else 0.0
            split_count = 3 if resolved_music is not None else 2
            split_labels = (
                "[narration_mix][narration_music_sidechain][narration_foley_sidechain]"
                if split_count == 3
                else "[narration_mix][narration_foley_sidechain]"
            )
            filters.append(narration_filter + "[narration_raw]")
            filters.append(
                f"[narration_raw]asplit={split_count}{split_labels}"
            )
            if resolved_music is not None and music_index is not None:
                filters.append(
                    f"[{music_index}:a:0]aresample=48000,"
                    "aformat=sample_fmts=fltp:channel_layouts=stereo,"
                    f"volume={_num(resolved_music['gain_db'])}dB,"
                    f"afade=t=in:st=0:d={_num(resolved_music['fade_in_seconds'])},"
                    f"afade=t=out:st={_num(fade_out_start)}:"
                    f"d={_num(resolved_music['fade_out_seconds'])},"
                    f"atrim=duration={_num(timeline.duration)},asetpts=N/SR/TB[music_prepared]"
                )
                filters.append(
                    "[music_prepared][narration_music_sidechain]"
                    "sidechaincompress=threshold=0.02:"
                    f"ratio={_num(music_duck_ratio)}:attack=20:release=350[music_ducked]"
                )
            filters.append(
                f"[{foley_index}:a:0]aresample=48000,"
                "aformat=sample_fmts=fltp:channel_layouts=stereo,"
                f"volume={_num(resolved_foley['gain_db'])}dB,"
                f"apad,atrim=duration={_num(timeline.duration)},"
                "asetpts=N/SR/TB[foley_prepared]"
            )
            filters.append(
                "[foley_prepared][narration_foley_sidechain]"
                "sidechaincompress=threshold=0.022:ratio=4:"
                "attack=10:release=180[foley_ducked]"
            )
            final_audio_labels = ["[narration_mix]"]
            if resolved_music is not None:
                final_audio_labels.append("[music_ducked]")
            final_audio_labels.append("[foley_ducked]")
            filters.append(
                "".join(final_audio_labels)
                + f"amix=inputs={len(final_audio_labels)}:duration=first:"
                "dropout_transition=0," + master_gain + ",alimiter=limit=0.90[aout]"
            )
        command.extend([
            "-filter_complex", ";".join(filters),
            "-map", video_map, "-map", "[aout]",
            "-c:v", config.codec, "-preset", config.preset, "-crf", str(config.crf),
            "-pix_fmt", config.pixel_format, "-c:a", "aac", "-b:a", "192k",
            "-ar", "48000", "-ac", "2", "-t", _num(timeline.duration),
            # Complex-filter outputs must not inherit stale chapters or timed-data
            # tracks from the first source.  Some players spend the whole stream
            # reconciling those unrelated timestamps, which can present as video
            # judder while the separately mapped narration remains smooth.
            "-map_metadata", "-1", "-map_chapters", "-1",
            "-movflags", "+faststart", str(partial),
        ])
        command_log.write_text(_display(command) + "\n", encoding="utf-8", newline="\n")
        result = subprocess.run(
            command, cwd=media_dir, check=False, capture_output=True, text=True,
            encoding="utf-8", errors="replace",
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        )
        stdout_log.write_text(result.stdout, encoding="utf-8", newline="\n")
        stderr_log.write_text(result.stderr, encoding="utf-8", newline="\n")
        if result.returncode != 0:
            raise ValueError(
                f"multi-source render FFmpeg failed with code {result.returncode}; see {stderr_log}"
            )
        if not partial.is_file() or partial.stat().st_size <= 0:
            raise ValueError("multi-source render did not create final MP4")
        os.replace(partial, output)
        probe = probe_media(self.ffprobe, output)
        videos = video_streams(probe)
        audios = audio_streams(probe)
        if len(videos) != 1 or len(audios) != 1:
            raise ValueError("multi-source final MP4 must contain one video and one audio stream")
        video, audio = videos[0], audios[0]
        repair_required = _stream_duration_repair_required(
            video,
            audio,
            timeline_duration=timeline.duration,
            tolerance=sync_tolerance,
        )
        repair_plan = _duration_repair_plan(
            video,
            audio,
            timeline_duration=timeline.duration,
            fps=config.fps,
            tolerance=sync_tolerance,
        )
        repair_audit: dict[str, Any] = {
            "schema_version": "1.0.0",
            "policy_version": "exact-missing-frame-duration-repair-v1",
            "applied": repair_required,
            "timeline_duration": round(timeline.duration, 6),
            "sync_tolerance": round(sync_tolerance, 6),
            "before": _stream_duration_snapshot(video, audio),
            "plan": repair_plan,
            "after": None,
        }
        repair_audit["fingerprint"] = fingerprint(repair_audit)
        write_json_atomic(duration_repair_audit_path, repair_audit)
        if repair_required:
            repair_partial = media_dir / ".final.duration-repair.partial.mp4"
            repair_partial.unlink(missing_ok=True)
            repair_command = _repair_stream_durations(
                self.ffmpeg,
                source_video=output,
                narration_path=Path(narration_path).expanduser().resolve(),
                preserve_mixed_audio=(
                    resolved_music is not None or resolved_foley is not None
                ),
                destination=repair_partial,
                timeline_duration=timeline.duration,
                config=config,
                source_frame_count=int(repair_plan["source_video_frame_count"]),
                target_frame_count=int(repair_plan["target_video_frame_count"]),
            )
            with command_log.open("a", encoding="utf-8", newline="\n") as stream:
                stream.write(_display(repair_command) + "\n")
            os.replace(repair_partial, output)
            probe = probe_media(self.ffprobe, output)
            videos = video_streams(probe)
            audios = audio_streams(probe)
            if len(videos) != 1 or len(audios) != 1:
                raise ValueError(
                    "multi-source duration repair did not preserve one video and one audio stream"
                )
            video, audio = videos[0], audios[0]
        repair_audit["after"] = _stream_duration_snapshot(video, audio)
        repair_audit.pop("fingerprint", None)
        repair_audit["fingerprint"] = fingerprint(repair_audit)
        write_json_atomic(duration_repair_audit_path, repair_audit)
        if video.get("codec_name") != "h264" or video.get("pix_fmt") != "yuv420p":
            raise ValueError("multi-source final MP4 is not H.264/yuv420p")
        if audio.get("codec_name") != "aac":
            raise ValueError("multi-source final MP4 audio is not AAC")
        duration = media_duration(probe)
        if abs(duration - timeline.duration) > sync_tolerance + 1e-6:
            raise ValueError("multi-source final MP4 duration exceeds frame tolerance")
        video_duration = float(video.get("duration") or 0.0)
        audio_duration = float(audio.get("duration") or 0.0)
        if (
            video_duration <= 0.0
            or audio_duration <= 0.0
            or abs(video_duration - timeline.duration) > sync_tolerance + 1e-6
            or abs(audio_duration - timeline.duration) > sync_tolerance + 1e-6
            or abs(video_duration - audio_duration) > sync_tolerance + 1e-6
        ):
            raise ValueError(
                "multi-source final MP4 stream durations exceed frame tolerance: "
                f"video={video_duration:.6f}s audio={audio_duration:.6f}s "
                f"timeline={timeline.duration:.6f}s"
            )
        decode_success = _decode(self.ffmpeg, output)
        if not decode_success:
            raise ValueError("multi-source final MP4 full decode failed")
        return MultiSourceFinalMediaArtifact(
            project_id=timeline.project_id,
            timeline_fingerprint=timeline.fingerprint,
            narration_sha256=narration["sha256"],
            render_config_fingerprint=config.deterministic_id,
            output_path="media_production/final.mp4",
            duration=round(duration, 6),
            width=int(video.get("width") or 0), height=int(video.get("height") or 0),
            fps=round(frame_rate(video.get("avg_frame_rate")), 6),
            video_codec=str(video.get("codec_name") or ""), audio_codec=str(audio.get("codec_name") or ""),
            sample_rate=int(audio.get("sample_rate") or 0), channels=int(audio.get("channels") or 0),
            file_size=output.stat().st_size, sha256=sha256_file(output),
            subtitle_ass_path="media_production/subtitles.ass",
            subtitle_srt_path="media_production/subtitles.srt",
            subtitle_backend=subtitle_backend, input_sources=tuple(input_sources),
            command_log="media_production/ffmpeg_commands.txt", decode_success=decode_success,
        )


def write_production_manifest(
    path: Path | str,
    *,
    artifact: MultiSourceFinalMediaArtifact,
    render_config: RenderConfig,
    narration: Mapping[str, Any],
    section_transition_plan_fingerprint: str | None = None,
    background_music_plan_fingerprint: str | None = None,
    base_timeline_fingerprint: str | None = None,
    music_timing_map_fingerprint: str | None = None,
    music_cut_alignment_fingerprint: str | None = None,
    foley_plan_fingerprint: str | None = None,
    foley_generation_manifest_fingerprint: str | None = None,
    foley_mix_manifest_fingerprint: str | None = None,
    slow_motion_plan_fingerprint: str | None = None,
) -> Path:
    payload = {
        "schema_version": "1.0.0",
        "renderer": MultiSourceMediaRenderer.name,
        "final_media_fingerprint": artifact.fingerprint,
        "timeline_fingerprint": artifact.timeline_fingerprint,
        "narration_sha256": narration["sha256"],
        "narration_duration": narration["duration"],
        "external_narration": True,
        "source_audio_mapped": False,
        "render_config": render_config.to_dict(),
        "input_sources": [item.to_dict() for item in artifact.input_sources],
        "subtitle_backend": artifact.subtitle_backend,
    }
    if section_transition_plan_fingerprint is not None:
        payload["section_transition_plan_fingerprint"] = (
            section_transition_plan_fingerprint
        )
    if background_music_plan_fingerprint is not None:
        payload["background_music_plan_fingerprint"] = (
            background_music_plan_fingerprint
        )
    if base_timeline_fingerprint is not None:
        payload["base_timeline_fingerprint"] = base_timeline_fingerprint
    if music_timing_map_fingerprint is not None:
        payload["music_timing_map_fingerprint"] = music_timing_map_fingerprint
    if music_cut_alignment_fingerprint is not None:
        payload["music_cut_alignment_fingerprint"] = (
            music_cut_alignment_fingerprint
        )
    if foley_plan_fingerprint is not None:
        payload["foley_plan_fingerprint"] = foley_plan_fingerprint
    if foley_generation_manifest_fingerprint is not None:
        payload["foley_generation_manifest_fingerprint"] = (
            foley_generation_manifest_fingerprint
        )
    if foley_mix_manifest_fingerprint is not None:
        payload["foley_mix_manifest_fingerprint"] = foley_mix_manifest_fingerprint
    if slow_motion_plan_fingerprint is not None:
        payload["slow_motion_plan_fingerprint"] = slow_motion_plan_fingerprint
    payload["fingerprint"] = fingerprint(payload)
    from auto_video.pipeline.validation import validate_json_artifact

    validate_json_artifact("multi_source_production_manifest", payload)
    destination = Path(path).expanduser().resolve()
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_name(f".{destination.name}.tmp")
    temporary.write_text(json.dumps(payload, ensure_ascii=False, sort_keys=True, indent=2) + "\n", encoding="utf-8", newline="\n")
    os.replace(temporary, destination)
    return destination


def _stream_duration_repair_required(
    video: Mapping[str, Any],
    audio: Mapping[str, Any],
    *,
    timeline_duration: float,
    tolerance: float,
) -> bool:
    video_duration = float(video.get("duration") or 0.0)
    audio_duration = float(audio.get("duration") or 0.0)
    return (
        video_duration <= 0.0
        or audio_duration <= 0.0
        or abs(video_duration - timeline_duration) > tolerance + 1e-6
        or abs(audio_duration - timeline_duration) > tolerance + 1e-6
        or abs(video_duration - audio_duration) > tolerance + 1e-6
    )


def _stream_frame_count(video: Mapping[str, Any], fps: float) -> int:
    """Return the encoded frame count without launching a second decode pass."""

    try:
        encoded = int(str(video.get("nb_frames") or "0"))
    except (TypeError, ValueError):
        encoded = 0
    if encoded > 0:
        return encoded
    duration = float(video.get("duration") or 0.0)
    return max(0, round(duration * fps))


def _duration_repair_plan(
    video: Mapping[str, Any],
    audio: Mapping[str, Any],
    *,
    timeline_duration: float,
    fps: float,
    tolerance: float,
) -> dict[str, Any]:
    """Plan a bounded repair that can clone only the exact missing CFR frames."""

    source_frames = _stream_frame_count(video, fps)
    target_frames = max(1, round(timeline_duration * fps))
    missing_frames = max(0, target_frames - source_frames)
    reasons: list[str] = []
    video_duration = float(video.get("duration") or 0.0)
    audio_duration = float(audio.get("duration") or 0.0)
    if video_duration <= 0.0:
        reasons.append("video_duration_missing")
    elif abs(video_duration - timeline_duration) > tolerance + 1e-6:
        reasons.append("video_duration_outside_tolerance")
    if audio_duration <= 0.0:
        reasons.append("audio_duration_missing")
    elif abs(audio_duration - timeline_duration) > tolerance + 1e-6:
        reasons.append("audio_duration_outside_tolerance")
    if video_duration > 0.0 and audio_duration > 0.0 and (
        abs(video_duration - audio_duration) > tolerance + 1e-6
    ):
        reasons.append("audio_video_duration_delta_outside_tolerance")
    return {
        "source_video_frame_count": source_frames,
        "target_video_frame_count": target_frames,
        "missing_video_frame_count": missing_frames,
        "cloned_video_frame_count": missing_frames,
        "trimmed_video_frame_count": max(0, source_frames - target_frames),
        "clone_duration": round(missing_frames / fps, 9),
        "reasons": reasons,
    }


def _stream_duration_snapshot(
    video: Mapping[str, Any], audio: Mapping[str, Any]
) -> dict[str, Any]:
    video_duration = float(video.get("duration") or 0.0)
    audio_duration = float(audio.get("duration") or 0.0)
    try:
        frame_count = int(str(video.get("nb_frames") or "0"))
    except (TypeError, ValueError):
        frame_count = 0
    return {
        "video_duration": round(video_duration, 6),
        "audio_duration": round(audio_duration, 6),
        "audio_video_duration_delta": round(abs(video_duration - audio_duration), 6),
        "video_frame_count": frame_count,
        "video_frame_rate": round(frame_rate(video.get("avg_frame_rate")), 6),
    }


def _repair_stream_durations(
    ffmpeg: Path,
    *,
    source_video: Path,
    narration_path: Path,
    preserve_mixed_audio: bool,
    destination: Path,
    timeline_duration: float,
    config: RenderConfig,
    source_frame_count: int,
    target_frame_count: int,
) -> list[str]:
    # The many-input concat can finish a few frames early because every source
    # has its own frame/time base. Re-encode only the already composited CFR
    # video, clone exactly the missing frame count, and preserve the already
    # mixed audio (narration plus optional BGM/Foley) from that same artifact.
    # A fixed one-second tpad hid the size of the repair and could manufacture a
    # visible tail freeze when the frame cap or target duration changed.
    missing_frames = max(0, target_frame_count - source_frame_count)
    video_filters = []
    if missing_frames:
        video_filters.append(f"tpad=stop_mode=clone:stop={missing_frames}")
    video_filters.extend(
        [
            f"trim=end_frame={target_frame_count}",
            f"setpts=N/({_num(config.fps)}*TB)",
        ]
    )
    audio_input_label = "0:a:0" if preserve_mixed_audio else "1:a:0"
    filters = (
        "[0:v:0]" + ",".join(video_filters) + "[vout];"
        f"[{audio_input_label}]aresample=48000,"
        "aformat=sample_fmts=fltp:channel_layouts=stereo,"
        f"apad,atrim=duration={_num(timeline_duration)},asetpts=N/SR/TB[aout]"
    )
    command = [
        str(ffmpeg),
        "-y",
        "-hide_banner",
        "-i",
        str(source_video),
    ]
    if not preserve_mixed_audio:
        command.extend(["-i", str(narration_path)])
    command.extend([
        "-filter_complex",
        filters,
        "-map",
        "[vout]",
        "-map",
        "[aout]",
        "-c:v",
        config.codec,
        "-preset",
        config.preset,
        "-crf",
        str(max(18, config.crf - 5)),
        "-pix_fmt",
        config.pixel_format,
        "-frames:v",
        str(target_frame_count),
        "-c:a",
        "aac",
        "-b:a",
        "192k",
        "-ar",
        "48000",
        "-ac",
        "2",
        "-movflags",
        "+faststart",
        str(destination),
    ])
    result = subprocess.run(
        command,
        check=False,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
    )
    if result.returncode != 0 or not destination.is_file() or destination.stat().st_size <= 0:
        raise ValueError(
            "multi-source duration repair failed; "
            f"ffmpeg_code={result.returncode}; stderr={result.stderr[-1200:]}"
        )
    return command


def _decode(ffmpeg: Path, output: Path) -> bool:
    result = subprocess.run(
        [str(ffmpeg), "-v", "error", "-i", str(output), "-map", "0:v:0", "-map", "0:a:0", "-f", "null", "-"],
        check=False, capture_output=True, text=True, encoding="utf-8", errors="replace",
        creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
    )
    return result.returncode == 0 and not result.stderr.strip()


def _num(value: float) -> str:
    return f"{float(value):.6f}".rstrip("0").rstrip(".")


def _display(command: list[str]) -> str:
    return " ".join(f'"{value}"' if any(char.isspace() for char in value) else value for value in command)
