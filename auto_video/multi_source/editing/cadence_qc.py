from __future__ import annotations

import math
import os
import re
import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence

from .motion_quality import MotionQualityPolicy, motion_result_from_log


_PROGRESS_FRAME = re.compile(r"(?m)^frame=(\d+)\s*$")


@dataclass(frozen=True)
class FinalVideoCadencePolicy:
    """Delivery gate for timestamp, duplicate-frame, and freeze cadence."""

    interval_tolerance_fraction: float = 0.01
    maximum_frame_count_delta: int = 2
    # Keep an absolute catastrophe guard in addition to the source-aware gate.
    # Legitimate lower-FPS CFR repetition is subtracted before the normalized
    # excess ratio is evaluated.
    maximum_duplicate_frame_ratio: float = 0.995
    maximum_normalized_excess_duplicate_ratio: float = 0.05
    minimum_freeze_duration: float = 0.35
    maximum_freeze_ratio: float = 0.12
    maximum_single_freeze: float = 0.75
    # Source-authored stillness is measured on the exact selected intervals and
    # is not blamed on the renderer.  These much wider absolute limits remain a
    # catastrophe guard for effectively broken deliveries.
    maximum_absolute_freeze_ratio: float = 0.90
    maximum_absolute_single_freeze: float = 15.0

    def validate(self) -> None:
        if not 0.0 < self.interval_tolerance_fraction < 1.0:
            raise ValueError("cadence interval tolerance must be in (0, 1)")
        if self.maximum_frame_count_delta < 0:
            raise ValueError("maximum frame count delta must be non-negative")
        if not 0.0 <= self.maximum_duplicate_frame_ratio < 1.0:
            raise ValueError("maximum duplicate frame ratio must be in [0, 1)")
        if not 0.0 <= self.maximum_normalized_excess_duplicate_ratio < 1.0:
            raise ValueError(
                "maximum normalized excess duplicate frame ratio must be in [0, 1)"
            )
        if self.minimum_freeze_duration <= 0.0:
            raise ValueError("minimum freeze duration must be positive")
        if not 0.0 <= self.maximum_freeze_ratio <= 1.0:
            raise ValueError("maximum freeze ratio must be in [0, 1]")
        if self.maximum_single_freeze < self.minimum_freeze_duration:
            raise ValueError("maximum single freeze is below detection duration")
        if not self.maximum_freeze_ratio <= self.maximum_absolute_freeze_ratio < 1.0:
            raise ValueError("absolute freeze ratio must bound renderer-added freeze ratio")
        if self.maximum_absolute_single_freeze < self.maximum_single_freeze:
            raise ValueError("absolute single freeze must bound renderer-added single freeze")


@dataclass(frozen=True)
class SourceCadenceSegment:
    """A rendered timeline segment and its native source frame rate."""

    source_id: str
    duration: float
    source_frame_rate: float | None
    source_path: str | None = None
    source_start: float | None = None
    source_end: float | None = None

    def __post_init__(self) -> None:
        source_id = str(self.source_id).strip()
        if not source_id:
            raise ValueError("source cadence segment requires source_id")
        if not math.isfinite(self.duration) or self.duration <= 0.0:
            raise ValueError("source cadence segment duration must be positive")
        if self.source_frame_rate is not None and (
            not math.isfinite(self.source_frame_rate) or self.source_frame_rate <= 0.0
        ):
            raise ValueError("source cadence segment frame rate must be positive")
        interval_values = (self.source_path, self.source_start, self.source_end)
        if any(value is not None for value in interval_values):
            if not all(value is not None for value in interval_values):
                raise ValueError(
                    "source cadence content baseline requires path, start, and end"
                )
            source_path = str(self.source_path).strip()
            start = float(self.source_start)
            end = float(self.source_end)
            if not source_path:
                raise ValueError("source cadence segment path must be non-empty")
            if not math.isfinite(start) or not math.isfinite(end) or start < 0.0 or end <= start:
                raise ValueError("source cadence segment interval is invalid")
            if abs((end - start) - self.duration) > 1e-3:
                raise ValueError("source cadence segment duration differs from source interval")
            object.__setattr__(self, "source_path", source_path)
            object.__setattr__(self, "source_start", start)
            object.__setattr__(self, "source_end", end)
        object.__setattr__(self, "source_id", source_id)


def assess_final_video_cadence(
    ffmpeg: Path | str,
    ffprobe: Path | str,
    media: Path | str,
    *,
    expected_fps: float,
    duration: float,
    source_segments: Sequence[SourceCadenceSegment],
    authored_visual_effect_ranges: Sequence[tuple[float, float]] = (),
    policy: FinalVideoCadencePolicy | None = None,
) -> dict[str, Any]:
    """Inspect display timestamps and decoded visual cadence of a final video.

    Timestamp continuity catches the metadata/time-base failure that can make an
    otherwise valid audio stream play smoothly while video visibly judders.
    The decoded pass records duplicate and freeze severity.  Native source FPS
    and timeline duration establish the expected CFR repeat baseline so a
    legitimate 30-to-60 conversion is not confused with excess stalls.
    """

    active = policy or FinalVideoCadencePolicy()
    active.validate()
    source = Path(media).expanduser().resolve()
    ffmpeg_executable = Path(ffmpeg).expanduser().resolve()
    ffprobe_executable = Path(ffprobe).expanduser().resolve()
    if not source.is_file():
        raise FileNotFoundError(source)
    if not ffmpeg_executable.is_file():
        raise FileNotFoundError(ffmpeg_executable)
    if not ffprobe_executable.is_file():
        raise FileNotFoundError(ffprobe_executable)
    if not math.isfinite(expected_fps) or expected_fps <= 0.0:
        raise ValueError("expected cadence frame rate must be positive")
    if not math.isfinite(duration) or duration <= 0.0:
        raise ValueError("cadence duration must be positive")
    segments = tuple(source_segments)
    if not segments or not all(isinstance(item, SourceCadenceSegment) for item in segments):
        raise ValueError("final video cadence requires source cadence segments")
    effect_ranges = _validate_authored_visual_effect_ranges(
        authored_visual_effect_ranges,
        duration=duration,
    )

    timestamps = _frame_timestamps(ffprobe_executable, source)
    if not timestamps:
        raise ValueError("final video cadence probe returned no frame timestamps")
    expected_interval = 1.0 / expected_fps
    interval_tolerance = max(2e-6, expected_interval * active.interval_tolerance_fraction)
    intervals = [right - left for left, right in zip(timestamps, timestamps[1:])]
    non_monotonic = sum(value <= 0.0 for value in intervals)
    interval_errors = sum(
        abs(value - expected_interval) > interval_tolerance
        for value in intervals
        if value > 0.0
    )
    expected_frame_count = max(1, round(duration * expected_fps))
    frame_count_delta = abs(len(timestamps) - expected_frame_count)
    observed_fps = (
        (len(timestamps) - 1) / (timestamps[-1] - timestamps[0])
        if len(timestamps) > 1 and timestamps[-1] > timestamps[0]
        else 0.0
    )
    observed_fps_delta = abs(observed_fps - expected_fps)

    decoded = _decoded_motion_audit(
        ffmpeg_executable,
        source,
        duration=duration,
        policy=active,
    )
    retained = decoded["retained_frame_count"]
    duplicate_count = max(0, len(timestamps) - retained)
    duplicate_ratio = duplicate_count / len(timestamps)
    content_baseline = (
        _selected_source_content_audit(
            ffmpeg_executable,
            segments,
            expected_fps=expected_fps,
            duration=duration,
            policy=active,
        )
        if all(item.source_path is not None for item in segments)
        else None
    )
    source_aware = _source_aware_duplicate_metrics(
        output_frame_count=len(timestamps),
        duplicate_frame_count=duplicate_count,
        expected_fps=expected_fps,
        duration=duration,
        source_segments=segments,
        content_baseline=content_baseline,
    )
    renderer_freeze = _renderer_added_freeze_metrics(
        decoded,
        content_baseline,
        duration=duration,
        frame_tolerance=2.0 / expected_fps,
        authored_visual_effect_ranges=effect_ranges,
    )

    failures: list[str] = []
    if non_monotonic:
        failures.append("video_frame_timestamps_non_monotonic")
    if interval_errors:
        failures.append("video_frame_cadence_variable")
    if frame_count_delta > active.maximum_frame_count_delta:
        failures.append("video_frame_count_duration_mismatch")
    if observed_fps_delta > max(0.01, expected_fps * 0.001):
        failures.append("video_observed_frame_rate_mismatch")
    if duplicate_ratio > active.maximum_duplicate_frame_ratio + 1e-9:
        failures.append("video_severe_duplicate_frame_ratio")
    if not source_aware["source_cadence_baseline_complete"]:
        failures.append("video_source_frame_rate_baseline_incomplete")
    if (
        source_aware["normalized_excess_duplicate_ratio"]
        > active.maximum_normalized_excess_duplicate_ratio + 1e-9
    ):
        failures.append("video_excess_duplicate_frame_ratio")
    if (
        renderer_freeze["freeze_ratio"]
        > active.maximum_freeze_ratio + 1e-9
    ):
        failures.append("video_excessive_freeze_ratio")
    if (
        renderer_freeze["longest_freeze"]
        > active.maximum_single_freeze + 1e-9
    ):
        failures.append("video_excessive_single_freeze")
    if decoded["freeze_ratio"] > active.maximum_absolute_freeze_ratio + 1e-9:
        failures.append("video_catastrophic_absolute_freeze_ratio")
    if decoded["longest_freeze"] > active.maximum_absolute_single_freeze + 1e-9:
        failures.append("video_catastrophic_absolute_single_freeze")

    return {
        "cadence_audit_applied": True,
        "frame_timestamp_count": len(timestamps),
        "expected_frame_count": expected_frame_count,
        "frame_count_delta": frame_count_delta,
        "non_monotonic_frame_timestamp_count": non_monotonic,
        "cadence_interval_error_count": interval_errors,
        "expected_frame_rate": round(expected_fps, 6),
        "observed_frame_rate": round(observed_fps, 6),
        "observed_frame_rate_delta": round(observed_fps_delta, 6),
        "minimum_frame_interval": round(min(intervals), 9) if intervals else 0.0,
        "maximum_frame_interval": round(max(intervals), 9) if intervals else 0.0,
        "duplicate_frame_count": duplicate_count,
        "duplicate_frame_ratio": round(duplicate_ratio, 6),
        **source_aware,
        "freeze_event_count": decoded["freeze_event_count"],
        "freeze_seconds": decoded["freeze_seconds"],
        "freeze_ratio": decoded["freeze_ratio"],
        "longest_freeze": decoded["longest_freeze"],
        "cadence_gate_passed": not failures,
        "cadence_gate_failures": failures,
    }


def _source_aware_duplicate_metrics(
    *,
    output_frame_count: int,
    duplicate_frame_count: int,
    expected_fps: float,
    duration: float,
    source_segments: Sequence[SourceCadenceSegment],
    content_baseline: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Subtract repetition already present in the exact selected source content."""

    covered_duration = sum(item.duration for item in source_segments)
    unknown_source_ids = sorted(
        {item.source_id for item in source_segments if item.source_frame_rate is None}
    )
    if content_baseline is not None:
        expected_duplicate_count = min(
            output_frame_count,
            max(0, int(content_baseline["duplicate_frame_count"])),
        )
        expected_duplicate_ratio = expected_duplicate_count / output_frame_count
        baseline_complete = bool(content_baseline.get("complete"))
        unknown_source_ids = [] if baseline_complete else unknown_source_ids
    else:
        expected_duplicate_ratio = sum(
            (item.duration / duration)
            * max(0.0, 1.0 - min(item.source_frame_rate, expected_fps) / expected_fps)
            for item in source_segments
            if item.source_frame_rate is not None
        )
        expected_duplicate_ratio = min(1.0, max(0.0, expected_duplicate_ratio))
        expected_duplicate_count = min(
            output_frame_count,
            max(0, round(output_frame_count * expected_duplicate_ratio)),
        )
        coverage_tolerance = max(0.1, 2.0 / expected_fps)
        baseline_complete = (
            not unknown_source_ids
            and abs(covered_duration - duration) <= coverage_tolerance
        )
    excess_duplicate_count = max(0, duplicate_frame_count - expected_duplicate_count)
    excess_duplicate_ratio = excess_duplicate_count / output_frame_count
    unique_frame_opportunity = max(1e-12, 1.0 - expected_duplicate_ratio)
    normalized_excess = min(1.0, excess_duplicate_ratio / unique_frame_opportunity)
    return {
        "source_cadence_baseline_applied": True,
        "source_cadence_baseline_complete": baseline_complete,
        "source_cadence_unknown_source_ids": unknown_source_ids,
        "expected_cfr_duplicate_frame_count": expected_duplicate_count,
        "expected_cfr_duplicate_frame_ratio": round(expected_duplicate_ratio, 6),
        "excess_duplicate_frame_count": excess_duplicate_count,
        "excess_duplicate_frame_ratio": round(excess_duplicate_ratio, 6),
        "normalized_excess_duplicate_ratio": round(normalized_excess, 6),
    }


def _selected_source_content_audit(
    ffmpeg: Path,
    source_segments: Sequence[SourceCadenceSegment],
    *,
    expected_fps: float,
    duration: float,
    policy: FinalVideoCadencePolicy,
) -> dict[str, Any]:
    """Measure duplicate/freeze baseline on the exact source intervals in order.

    This reconstructs the selected visual montage at audit resolution before
    subtitles and encoding.  Native low FPS, title cards, menus, and authored
    pauses therefore form the baseline; only repetition added after this point
    is a renderer cadence failure.
    """

    paths: list[str] = []
    input_index: dict[str, int] = {}
    for segment in source_segments:
        path = str(segment.source_path or "")
        if path not in input_index:
            source = Path(path).expanduser().resolve()
            if not source.is_file():
                raise FileNotFoundError(source)
            input_index[path] = len(paths)
            paths.append(path)
    command = [str(ffmpeg), "-hide_banner", "-loglevel", "info"]
    for path in paths:
        command.extend(["-i", path])
    filters: list[str] = []
    labels: list[str] = []
    timeline_position = 0.0
    for index, segment in enumerate(source_segments):
        # Match the renderer's cumulative AUDIO-clock frame allocation. Native
        # trimmed timestamps otherwise add a sampling tail at every concat cut
        # and shift legitimate source holds away from their delivered position.
        first_frame = round(timeline_position * expected_fps)
        timeline_position += segment.duration
        last_frame = round(timeline_position * expected_fps)
        allocated_frames = last_frame - first_frame
        if allocated_frames <= 0:
            raise ValueError("selected source cadence segment is shorter than one output frame")
        if segment.source_frame_rate is None:
            raise ValueError("selected source cadence baseline requires native frame rate")
        sampling_tail = 1.0 / segment.source_frame_rate + 1.0 / expected_fps
        frame_clock_filters = (
            f"fps={_number(expected_fps)},"
            f"tpad=stop_mode=clone:stop_duration={_number(sampling_tail)},"
            f"trim=end_frame={allocated_frames},"
            f"setpts=N/({_number(expected_fps)}*TB),"
        )
        label = f"baseline_clip_{index}"
        filters.append(
            f"[{input_index[str(segment.source_path)]}:v:0]"
            f"trim=start={_number(float(segment.source_start))}:"
            f"end={_number(float(segment.source_end))},"
            "settb=AVTB,setpts=PTS-STARTPTS,"
            f"{frame_clock_filters}"
            "scale=160:90:force_original_aspect_ratio=decrease:flags=bilinear,"
            "pad=160:90:(ow-iw)/2:(oh-ih)/2:color=black,"
            "setsar=1,format=yuv420p"
            f"[{label}]"
        )
        labels.append(f"[{label}]")
    filters.append(
        "".join(labels)
        + f"concat=n={len(labels)}:v=1:a=0,"
        + f"fps={_number(expected_fps)},"
        + f"freezedetect=n=0.003:d={_number(policy.minimum_freeze_duration)},"
        + "mpdecimate[baseline_out]"
    )
    command.extend(
        [
            "-filter_complex",
            ";".join(filters),
            "-map",
            "[baseline_out]",
            "-an",
            "-fps_mode",
            "vfr",
            "-f",
            "null",
            os.devnull,
            "-progress",
            "pipe:1",
            "-nostats",
        ]
    )
    completed = subprocess.run(
        command,
        check=False,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
    )
    if completed.returncode != 0:
        raise ValueError(
            "selected source cadence baseline failed: " + completed.stderr[-800:]
        )
    counts = [int(value) for value in _PROGRESS_FRAME.findall(completed.stdout)]
    if not counts:
        raise ValueError("selected source cadence baseline returned no frame count")
    output_frames = max(1, round(duration * expected_fps))
    retained = max(counts)
    motion = motion_result_from_log(
        completed.stderr,
        duration=duration,
        policy=MotionQualityPolicy(
            noise_tolerance=0.003,
            minimum_freeze_duration=policy.minimum_freeze_duration,
            maximum_freeze_ratio=0.999999,
            maximum_single_freeze=max(
                policy.maximum_absolute_single_freeze,
                duration,
            ),
        ),
    )
    return {
        "complete": True,
        "frame_count": output_frames,
        "retained_frame_count": retained,
        "duplicate_frame_count": max(0, output_frames - retained),
        "freeze_ranges": motion.freeze_ranges,
        "freeze_seconds": motion.freeze_seconds,
        "freeze_ratio": motion.freeze_ratio,
        "longest_freeze": motion.longest_freeze,
    }


def _renderer_added_freeze_metrics(
    decoded: dict[str, Any],
    content_baseline: dict[str, Any] | None,
    *,
    duration: float,
    frame_tolerance: float,
    authored_visual_effect_ranges: Sequence[tuple[float, float]] = (),
) -> dict[str, float]:
    if content_baseline is None and not authored_visual_effect_ranges:
        return {
            "freeze_seconds": float(decoded["freeze_seconds"]),
            "freeze_ratio": float(decoded["freeze_ratio"]),
            "longest_freeze": float(decoded["longest_freeze"]),
        }
    baseline_ranges = tuple(
        content_baseline.get("freeze_ranges") or ()
        if content_baseline is not None
        else ()
    )
    remaining = _subtract_freeze_ranges(
        tuple(decoded.get("freeze_ranges") or ()),
        baseline_ranges + tuple(authored_visual_effect_ranges),
        tolerance=frame_tolerance,
    )
    freeze_seconds = sum(end - start for start, end in remaining)
    return {
        "freeze_seconds": freeze_seconds,
        "freeze_ratio": min(1.0, freeze_seconds / duration),
        "longest_freeze": max((end - start for start, end in remaining), default=0.0),
    }


def _validate_authored_visual_effect_ranges(
    ranges: Sequence[tuple[float, float]],
    *,
    duration: float,
) -> tuple[tuple[float, float], ...]:
    """Validate deterministic render effects that intentionally attenuate motion.

    A dark section-title backdrop can push genuinely moving footage below
    ``freezedetect``'s perceptual threshold.  Its bounded, authored interval is
    therefore part of the visual baseline, while timestamp, duplicate-frame,
    and absolute catastrophic-freeze gates remain active.
    """

    normalized: list[tuple[float, float]] = []
    for value in ranges:
        if not isinstance(value, (tuple, list)) or len(value) != 2:
            raise ValueError("authored visual effect range must contain start and end")
        start = float(value[0])
        end = float(value[1])
        if (
            not math.isfinite(start)
            or not math.isfinite(end)
            or start < 0.0
            or end <= start
            or end > duration + 1e-6
        ):
            raise ValueError("authored visual effect range is outside final duration")
        normalized.append((max(0.0, start), min(duration, end)))
    return tuple(normalized)


def _subtract_freeze_ranges(
    observed: Sequence[tuple[float, float]],
    baseline: Sequence[tuple[float, float]],
    *,
    tolerance: float,
) -> tuple[tuple[float, float], ...]:
    remaining: list[tuple[float, float]] = []
    expanded = tuple(
        (max(0.0, start - tolerance), end + tolerance)
        for start, end in baseline
    )
    for observed_start, observed_end in observed:
        fragments = [(observed_start, observed_end)]
        for baseline_start, baseline_end in expanded:
            next_fragments: list[tuple[float, float]] = []
            for start, end in fragments:
                if baseline_end <= start or baseline_start >= end:
                    next_fragments.append((start, end))
                    continue
                if baseline_start > start:
                    next_fragments.append((start, min(end, baseline_start)))
                if baseline_end < end:
                    next_fragments.append((max(start, baseline_end), end))
            fragments = next_fragments
            if not fragments:
                break
        remaining.extend((start, end) for start, end in fragments if end > start)
    return tuple(remaining)


def _frame_timestamps(ffprobe: Path, media: Path) -> list[float]:
    command = [
        str(ffprobe),
        "-v",
        "error",
        "-select_streams",
        "v:0",
        "-show_entries",
        "frame=best_effort_timestamp_time",
        "-of",
        "csv=p=0",
        str(media),
    ]
    completed = subprocess.run(
        command,
        check=False,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
    )
    if completed.returncode != 0:
        raise ValueError(
            "final video frame timestamp probe failed: " + completed.stderr[-800:]
        )
    result: list[float] = []
    for raw in completed.stdout.splitlines():
        token = raw.strip().split(",", 1)[0].strip()
        if not token or token == "N/A":
            continue
        try:
            value = float(token)
        except ValueError:
            continue
        if math.isfinite(value):
            result.append(value)
    return result


def _decoded_motion_audit(
    ffmpeg: Path,
    media: Path,
    *,
    duration: float,
    policy: FinalVideoCadencePolicy,
) -> dict[str, Any]:
    command = [
        str(ffmpeg),
        "-hide_banner",
        "-loglevel",
        "info",
        "-i",
        str(media),
        "-map",
        "0:v:0",
        "-vf",
        (
            "scale=160:-2,"
            f"freezedetect=n=0.003:d={policy.minimum_freeze_duration},"
            "mpdecimate"
        ),
        "-an",
        "-fps_mode",
        "vfr",
        "-f",
        "null",
        os.devnull,
        "-progress",
        "pipe:1",
        "-nostats",
    ]
    completed = subprocess.run(
        command,
        check=False,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
    )
    if completed.returncode != 0:
        raise ValueError("final video decoded cadence audit failed: " + completed.stderr[-800:])
    counts = [int(value) for value in _PROGRESS_FRAME.findall(completed.stdout)]
    if not counts:
        raise ValueError("final video decoded cadence audit returned no frame count")
    motion = motion_result_from_log(
        completed.stderr,
        duration=duration,
        policy=MotionQualityPolicy(
            noise_tolerance=0.003,
            minimum_freeze_duration=policy.minimum_freeze_duration,
            # Parsing here is independent from the final delivery threshold;
            # MotionQualityPolicy intentionally reserves 1.0 as invalid.
            maximum_freeze_ratio=min(policy.maximum_freeze_ratio, 0.999999),
            maximum_single_freeze=policy.maximum_single_freeze,
        ),
    )
    return {
        "retained_frame_count": max(counts),
        "freeze_ranges": motion.freeze_ranges,
        "freeze_event_count": len(motion.freeze_ranges),
        "freeze_seconds": round(motion.freeze_seconds, 6),
        "freeze_ratio": round(motion.freeze_ratio, 6),
        "longest_freeze": round(motion.longest_freeze, 6),
    }


def _number(value: float) -> str:
    return f"{float(value):.9f}".rstrip("0").rstrip(".")
