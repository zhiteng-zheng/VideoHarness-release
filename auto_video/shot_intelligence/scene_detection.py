from __future__ import annotations

import os
import re
import shutil
import subprocess
import sys
from dataclasses import dataclass
import math
from pathlib import Path
from typing import Any
from .local_media_runtime import cached_media_command, cached_media_environment

from .render_tools import (
    media_duration,
    probe_media,
    require_landscape_video_stream,
    video_display_dimensions,
    video_rotation_degrees,
    video_streams,
)


PTS_RE = re.compile(r"pts_time:\s*([0-9]+(?:\.[0-9]+)?)")
SCORE_RE = re.compile(r"lavfi\.scene_score=([0-9]+(?:\.[0-9]+)?)")


@dataclass(frozen=True)
class SceneCut:
    timestamp: float
    score: float | None = None


@dataclass(frozen=True)
class ShotBoundary:
    shot_id: str
    start_time: float
    end_time: float

    @property
    def duration(self) -> float:
        return self.end_time - self.start_time


def resolve_media_binary(name: str, explicit: str | None = None) -> str:
    if explicit:
        path = Path(explicit).expanduser()
        if path.exists():
            return str(path.resolve())
        discovered = shutil.which(explicit)
        if discovered:
            return discovered
        raise FileNotFoundError(f"{name} not found: {explicit}")

    env_name = f"{name.upper()}_BIN"
    if os.environ.get(env_name):
        return resolve_media_binary(name, os.environ[env_name])

    discovered = shutil.which(name)
    if discovered:
        return discovered

    candidates = [
        Path(sys.prefix) / "Library" / "bin" / f"{name}.exe",
        Path(rf"C:\Program Files\ffmpeg\bin\{name}.exe"),
    ]
    for candidate in candidates:
        if candidate.exists():
            return str(candidate)
    raise FileNotFoundError(
        f"Unable to find {name}; pass --{name} or set {env_name}"
    )


def probe_video(
    video_path: Path,
    ffprobe: str,
    *,
    landscape_only: bool = False,
) -> dict[str, Any]:
    data = probe_media(Path(ffprobe), video_path)
    streams = video_streams(data)
    if not streams:
        raise ValueError(f"No video stream found in {video_path}")
    duration = media_duration(data)
    if duration <= 0:
        raise ValueError(f"Unable to determine duration for {video_path}")
    stream = streams[0]
    if landscape_only:
        width, height = require_landscape_video_stream(stream, source=video_path)
    else:
        width, height = video_display_dimensions(stream)
    return {
        "duration": duration,
        "codec_name": str(stream.get("codec_name") or ""),
        "pixel_format": str(stream.get("pix_fmt") or ""),
        "width": width,
        "height": height,
        "encoded_width": int(stream.get("width") or 0),
        "encoded_height": int(stream.get("height") or 0),
        "rotation_degrees": video_rotation_degrees(stream),
        "r_frame_rate": stream.get("r_frame_rate") or "0/0",
        "avg_frame_rate": stream.get("avg_frame_rate") or "0/0",
    }


def parse_scene_log(text: str) -> list[SceneCut]:
    cuts: list[SceneCut] = []
    pending_time: float | None = None
    for line in text.splitlines():
        pts = PTS_RE.search(line)
        if pts:
            if pending_time is not None:
                cuts.append(SceneCut(timestamp=pending_time))
            pending_time = float(pts.group(1))
            continue
        score = SCORE_RE.search(line)
        if score and pending_time is not None:
            cuts.append(SceneCut(timestamp=pending_time, score=float(score.group(1))))
            pending_time = None
    if pending_time is not None:
        cuts.append(SceneCut(timestamp=pending_time))
    return _deduplicate_cuts(cuts)


def load_scene_log(path: Path) -> list[SceneCut]:
    return parse_scene_log(path.read_text(encoding="utf-8", errors="replace"))


def detect_scene_cuts(
    video_path: Path,
    *,
    ffmpeg: str,
    threshold: float = 0.30,
    log_path: Path | None = None,
) -> list[SceneCut]:
    """Run the existing FFmpeg frame-difference detector used by auto_video."""
    if not 0.0 < threshold < 1.0:
        raise ValueError("scene threshold must be between 0 and 1")
    from .frame_decode import current_frame_decode_route

    route = current_frame_decode_route()
    command = [ffmpeg, "-hide_banner", "-loglevel", "info"]
    environment = None
    filter_graph = f"select='gt(scene,{threshold:.6f})',metadata=print"
    if route.backend == "nvdec":
        assert route.library_dir is not None
        environment = os.environ.copy()
        environment["LD_LIBRARY_PATH"] = str(route.library_dir) + (
            ":" + environment["LD_LIBRARY_PATH"] if environment.get("LD_LIBRARY_PATH") else ""
        )
        command.extend(["-hwaccel", "cuda", "-hwaccel_output_format", "cuda"])
        filter_graph = "hwdownload,format=nv12," + filter_graph
    command.extend(["-i", str(video_path), "-vf", filter_graph, "-an", "-f", "null", "-"])
    result = subprocess.run(
        cached_media_command(command),
        check=True,
        capture_output=True,
        text=True,
        errors="replace",
        **({"env": cached_media_environment(command, environment)} if environment is not None else {}),
    )
    combined = f"{result.stdout}\n{result.stderr}"
    cuts = parse_scene_log(combined)
    if log_path:
        log_path.parent.mkdir(parents=True, exist_ok=True)
        lines: list[str] = []
        for index, cut in enumerate(cuts):
            lines.append(f"frame:{index} pts_time:{cut.timestamp:.6f}")
            if cut.score is not None:
                lines.append(f"lavfi.scene_score={cut.score:.6f}")
        log_path.write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")
    return cuts


def cuts_to_shots(
    cuts: list[SceneCut],
    *,
    source_duration: float,
    min_shot_duration: float = 0.0,
    max_shot_duration: float | None = None,
    max_shots: int | None = None,
    sampling_strategy: str = "head",
) -> list[ShotBoundary]:
    if source_duration <= 0:
        raise ValueError("source_duration must be positive")
    if max_shot_duration is not None and max_shot_duration <= 0:
        raise ValueError("max_shot_duration must be positive when supplied")
    if (
        max_shot_duration is not None
        and min_shot_duration > 0
        and max_shot_duration < min_shot_duration
    ):
        raise ValueError("max_shot_duration must not be below min_shot_duration")
    normalized = [
        cut.timestamp
        for cut in _deduplicate_cuts(cuts)
        if 0.0 < cut.timestamp < source_duration
    ]
    if min_shot_duration > 0:
        filtered: list[float] = []
        previous = 0.0
        for timestamp in normalized:
            if timestamp - previous >= min_shot_duration:
                filtered.append(timestamp)
                previous = timestamp
        if filtered and source_duration - filtered[-1] < min_shot_duration:
            filtered.pop()
        normalized = filtered

    boundaries = [0.0, *normalized, source_duration]
    if max_shot_duration is not None:
        bounded: list[float] = [boundaries[0]]
        for start, end in zip(boundaries, boundaries[1:]):
            part_count = max(1, math.ceil((end - start) / max_shot_duration))
            for part_index in range(1, part_count + 1):
                bounded.append(
                    end
                    if part_index == part_count
                    else start + (end - start) * part_index / part_count
                )
        boundaries = bounded
    shots = [
        ShotBoundary(
            shot_id=f"shot_{index:04d}",
            start_time=round(start, 6),
            end_time=round(end, 6),
        )
        for index, (start, end) in enumerate(zip(boundaries, boundaries[1:]), start=1)
        if end > start
    ]
    if not max_shots or len(shots) <= max_shots:
        return shots
    if sampling_strategy == "head":
        return shots[:max_shots]
    if sampling_strategy != "uniform":
        raise ValueError(f"unsupported shot sampling strategy: {sampling_strategy}")
    if max_shots == 1:
        return [shots[len(shots) // 2]]
    indices = [
        round(index * (len(shots) - 1) / (max_shots - 1))
        for index in range(max_shots)
    ]
    return [shots[index] for index in indices]


def _deduplicate_cuts(cuts: list[SceneCut]) -> list[SceneCut]:
    output: list[SceneCut] = []
    for cut in sorted(cuts, key=lambda item: item.timestamp):
        if cut.timestamp < 0:
            continue
        if output and abs(cut.timestamp - output[-1].timestamp) < 0.001:
            if output[-1].score is None and cut.score is not None:
                output[-1] = cut
            continue
        output.append(cut)
    return output
