from __future__ import annotations

import hashlib
import json
import math
import os
import shutil
import subprocess
from pathlib import Path
from typing import Any, Mapping
from .local_media_runtime import cached_media_command


_PROBE_JSON_ATTEMPTS = 3
_PROCESS_OUTPUT_SUMMARY_LIMIT = 500
VIDEO_DECODE_SAMPLE_POLICY_VERSION = "distributed-fast-seek-v1"
_VIDEO_DECODE_SAMPLE_FRACTIONS = (
    0.02,
    0.14,
    0.26,
    0.38,
    0.50,
    0.62,
    0.76,
    0.90,
    0.98,
)


class VideoDecodeCorruptionError(ValueError):
    """The selected video stream contains deterministic decode corruption."""


def is_video_decode_corruption_failure(value: Any) -> bool:
    """Fail closed: recognize codec corruption, not infrastructure failures."""

    if isinstance(value, VideoDecodeCorruptionError):
        return True
    if value is None:
        return False
    text = str(value).casefold()
    if "sampled video decode corruption" in text:
        return True
    codec_markers = (
        "h264",
        "hevc",
        "av1",
        "vp9",
        "mpeg4",
        "video decoder",
    )
    corruption_markers = (
        "invalid nal",
        "error splitting the input into nal units",
        "missing picture in access unit",
        "error while decoding stream",
        "decode error rate",
        "corrupt decoded frame",
        "invalid data found when processing input",
    )
    return any(marker in text for marker in codec_markers) and any(
        marker in text for marker in corruption_markers
    )


def verify_sampled_video_decode(
    ffmpeg: Path,
    source: Path,
    *,
    duration_seconds: float,
    sample_duration_seconds: float = 0.65,
    timeout_seconds: float = 20.0,
) -> tuple[float, ...]:
    """Decode short distributed samples so corrupt downloads are rejected early."""

    executable = ffmpeg.expanduser().resolve()
    resolved = source.expanduser().resolve()
    if not executable.is_file():
        raise FileNotFoundError(f"ffmpeg executable does not exist: {executable}")
    if not resolved.is_file():
        raise FileNotFoundError(resolved)
    if duration_seconds <= 0:
        raise ValueError("sampled video decode requires positive duration")
    latest_start = max(0.0, duration_seconds - sample_duration_seconds)
    sample_times = tuple(
        sorted(
            {
                round(min(latest_start, max(0.0, duration_seconds * fraction)), 3)
                for fraction in _VIDEO_DECODE_SAMPLE_FRACTIONS
            }
        )
    )
    for timestamp in sample_times:
        command = [
            str(executable),
            "-v",
            "error",
            "-xerror",
            "-ss",
            f"{timestamp:.3f}",
            "-i",
            str(resolved),
            "-map",
            "0:v:0",
            "-t",
            f"{sample_duration_seconds:.3f}",
            "-an",
            "-sn",
            "-dn",
            "-f",
            "null",
            os.devnull,
        ]
        try:
            result = subprocess.run(
                cached_media_command(command),
                check=False,
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                timeout=timeout_seconds,
                creationflags=_creation_flags(),
            )
        except subprocess.TimeoutExpired as exc:
            raise RuntimeError(
                f"video decode sample timed out near {timestamp:.3f}s"
            ) from exc
        if result.returncode == 0:
            continue
        detail = result.stderr.strip() or result.stdout.strip()
        summary = _process_output_summary(detail)
        if is_video_decode_corruption_failure(detail):
            digest = hashlib.sha256(
                detail.encode("utf-8", errors="replace")
            ).hexdigest()
            raise VideoDecodeCorruptionError(
                "sampled video decode corruption near "
                f"{timestamp:.3f}s; stderr_sha256={digest}; detail={summary}"
            )
        raise RuntimeError(
            f"video decode sample failed near {timestamp:.3f}s: {summary}"
        )
    return sample_times


def resolve_executable(name: str, explicit: Path | str | None = None) -> Path | None:
    candidate = Path(explicit).expanduser() if explicit is not None else None
    if candidate is not None:
        candidate = candidate.resolve()
        return candidate if candidate.is_file() else None
    discovered = shutil.which(name)
    return Path(discovered).resolve() if discovered else None


def probe_media(ffprobe: Path, source: Path) -> dict[str, Any]:
    command = [
        str(ffprobe), "-v", "error", "-show_streams", "-show_format",
        "-of", "json", str(source),
    ]
    for attempt in range(1, _PROBE_JSON_ATTEMPTS + 1):
        result = subprocess.run(
            cached_media_command(command),
            check=False,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            creationflags=_creation_flags(),
        )
        if result.returncode != 0:
            detail = result.stderr.strip() or "ffprobe returned a non-zero status"
            raise ValueError(detail)
        try:
            payload = json.loads(result.stdout)
        except json.JSONDecodeError as exc:
            if attempt < _PROBE_JSON_ATTEMPTS:
                continue
            failure = "empty stdout" if not result.stdout.strip() else "invalid JSON"
            raise ValueError(
                f"ffprobe returned {failure} after {attempt} attempts; "
                f"last stdout={_process_output_summary(result.stdout)}; "
                f"last stderr={_process_output_summary(result.stderr)}"
            ) from exc
        if not isinstance(payload, dict):
            raise ValueError("ffprobe output must be an object")
        return payload
    raise AssertionError("unreachable")


def _process_output_summary(value: str) -> str:
    text = value.strip()
    if not text:
        return "<empty>"
    if len(text) > _PROCESS_OUTPUT_SUMMARY_LIMIT:
        omitted = len(text) - _PROCESS_OUTPUT_SUMMARY_LIMIT
        text = f"{text[:_PROCESS_OUTPUT_SUMMARY_LIMIT]}... <{omitted} chars omitted>"
    return repr(text)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def write_json_atomic(path: Path | str, payload: Mapping[str, Any]) -> Path:
    destination = Path(path).expanduser().resolve()
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_name(f".{destination.name}.tmp")
    temporary.write_text(
        json.dumps(dict(payload), ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
        newline="\n",
    )
    os.replace(temporary, destination)
    return destination


def frame_rate(value: Any) -> float:
    text = str(value or "0/1")
    if "/" in text:
        numerator, denominator = text.split("/", 1)
        try:
            return float(numerator) / float(denominator)
        except (TypeError, ValueError, ZeroDivisionError):
            return 0.0
    try:
        return float(text)
    except (TypeError, ValueError):
        return 0.0


def video_streams(probe: Mapping[str, Any]) -> list[dict[str, Any]]:
    streams = probe.get("streams")
    if not isinstance(streams, list):
        return []
    return [
        dict(stream) for stream in streams
        if isinstance(stream, dict) and stream.get("codec_type") == "video"
    ]


def video_rotation_degrees(stream: Mapping[str, Any]) -> float:
    """Return the display rotation reported by FFprobe, defaulting to zero."""

    side_data = stream.get("side_data_list")
    if isinstance(side_data, list):
        for row in side_data:
            if isinstance(row, Mapping) and "rotation" in row:
                rotation = _finite_float(row.get("rotation"))
                if rotation is not None:
                    return rotation
    tags = stream.get("tags")
    if isinstance(tags, Mapping) and "rotate" in tags:
        rotation = _finite_float(tags.get("rotate"))
        if rotation is not None:
            return rotation
    return 0.0


def video_display_dimensions(stream: Mapping[str, Any]) -> tuple[int, int]:
    """Return visible dimensions after applying a cardinal rotation."""

    width = _positive_dimension(stream.get("width"), "width")
    height = _positive_dimension(stream.get("height"), "height")
    rotation = video_rotation_degrees(stream)
    quarter_turns = round(rotation / 90.0)
    if not math.isclose(rotation, quarter_turns * 90.0, abs_tol=0.01):
        raise ValueError(
            f"video rotation must be a multiple of 90 degrees, got {rotation:g}"
        )
    if quarter_turns % 2:
        return height, width
    return width, height


def require_landscape_video_stream(
    stream: Mapping[str, Any],
    *,
    source: Path | str | None = None,
) -> tuple[int, int]:
    """Enforce the footage policy using rotation-aware display dimensions."""

    display_width, display_height = video_display_dimensions(stream)
    if display_width <= display_height:
        label = f": {source}" if source is not None else ""
        encoded_width = int(stream.get("width") or 0)
        encoded_height = int(stream.get("height") or 0)
        rotation = video_rotation_degrees(stream)
        raise ValueError(
            "only landscape video footage is allowed"
            f"{label}; display={display_width}x{display_height}, "
            f"encoded={encoded_width}x{encoded_height}, rotation={rotation:g}"
        )
    return display_width, display_height


def audio_streams(probe: Mapping[str, Any]) -> list[dict[str, Any]]:
    streams = probe.get("streams")
    if not isinstance(streams, list):
        return []
    return [
        dict(stream) for stream in streams
        if isinstance(stream, dict) and stream.get("codec_type") == "audio"
    ]


def video_stream_time_bounds(probe: Mapping[str, Any]) -> tuple[float, float]:
    """Actual video availability on FFmpeg's normalized input clock.

    Container/audio duration cannot establish that visual frames exist. This is
    intentionally separate from the legacy whole-media duration helper.
    """
    streams = video_streams(probe)
    if not streams:
        raise ValueError("media has no video stream")
    stream = streams[0]
    duration = _finite_float(stream.get("duration"))
    if duration is None or duration <= 0:
        count = _finite_float(stream.get("nb_frames"))
        fps = frame_rate(stream.get("avg_frame_rate") or stream.get("r_frame_rate"))
        duration = count / fps if count is not None and count > 0 and fps > 0 else None
    if duration is None or duration <= 0:
        raise ValueError("actual video-stream duration is unavailable; container/audio duration is not visual evidence")
    format_row = probe.get("format") or {}
    origin = _finite_float(format_row.get("start_time")) or 0.0
    start = (_finite_float(stream.get("start_time")) or 0.0) - origin
    return max(0.0, start), start + duration


def media_duration(probe: Mapping[str, Any]) -> float:
    format_row = probe.get("format")
    candidates: list[Any] = []
    if isinstance(format_row, dict):
        candidates.append(format_row.get("duration"))
    candidates.extend(stream.get("duration") for stream in video_streams(probe))
    for value in candidates:
        try:
            duration = float(value)
        except (TypeError, ValueError):
            continue
        if duration > 0:
            return duration
    return 0.0


def _finite_float(value: Any) -> float | None:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return number if math.isfinite(number) else None


def _positive_dimension(value: Any, name: str) -> int:
    try:
        dimension = int(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"video stream has invalid {name}: {value!r}") from exc
    if dimension <= 0:
        raise ValueError(f"video stream has invalid {name}: {value!r}")
    return dimension


def _creation_flags() -> int:
    return getattr(subprocess, "CREATE_NO_WINDOW", 0)
