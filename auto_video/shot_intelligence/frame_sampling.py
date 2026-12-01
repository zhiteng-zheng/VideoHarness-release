from __future__ import annotations

import os
import subprocess
import tempfile
from pathlib import Path

from PIL import Image

from .scene_detection import ShotBoundary
from .schema import FrameSample
from .frame_decode import current_frame_decode_route
from .local_media_runtime import cached_media_command, cached_media_environment


POSITIONS = ("beginning", "middle", "ending")


def sample_timestamps(shot: ShotBoundary, edge_guard: float = 0.10) -> list[float]:
    """Choose stable frames just inside both cuts plus the temporal midpoint."""
    guard = min(max(0.0, edge_guard), shot.duration * 0.10)
    beginning = shot.start_time + guard
    middle = shot.start_time + shot.duration / 2.0
    ending = shot.end_time - guard
    return [round(beginning, 6), round(middle, 6), round(ending, 6)]


def extract_shot_frames(
    video_path: Path,
    shot: ShotBoundary,
    *,
    frames_dir: Path,
    ffmpeg: str,
    max_frame_edge: int = 1280,
) -> list[FrameSample]:
    frames_dir.mkdir(parents=True, exist_ok=True)
    timestamps = sample_timestamps(shot)
    outputs = [frames_dir / f"{shot.shot_id}_{position}.jpg" for position in POSITIONS]
    grouped = _extract_single_decoder_gpu_frames(
        video_path=video_path, outputs=outputs, timestamps=timestamps, ffmpeg=ffmpeg,
    ) or _extract_grouped_gpu_frames(
        video_path=video_path, outputs=outputs, timestamps=timestamps, ffmpeg=ffmpeg,
    )
    samples: list[FrameSample] = []
    for position, timestamp, output in zip(POSITIONS, timestamps, outputs):
        actual_timestamp = timestamp if grouped else _extract_nearest_decodable_frame(
            video_path=video_path,
            output=output,
            timestamp=timestamp,
            lower_bound=shot.start_time,
            ffmpeg=ffmpeg,
        )
        _limit_image_size(output, max_frame_edge)
        samples.append(
            FrameSample(
                timestamp=round(actual_timestamp, 3),
                path=str(output.resolve()),
                position=position,
            )
        )
    return samples


def _extract_single_decoder_gpu_frames(
    *, video_path: Path, outputs: list[Path], timestamps: list[float], ffmpeg: str,
) -> bool:
    """Decode one bounded shot once, retaining the native three frame positions."""
    route = current_frame_decode_route()
    if (route.backend != "nvdec"
            or os.environ.get("AUTO_VIDEO_NVDEC_SINGLE_DECODER_SHOT") != "1"
            or len(timestamps) != 3
            or not 0 <= timestamps[-1] - timestamps[0] <= 12.0):
        return False
    assert route.library_dir is not None
    environment = os.environ.copy()
    environment["LD_LIBRARY_PATH"] = str(route.library_dir) + ":" + environment.get("LD_LIBRARY_PATH", "")
    with tempfile.TemporaryDirectory(prefix=".single-decoder-gpu-", dir=outputs[0].parent) as temp:
        staged = [Path(temp) / f"{index}.jpg" for index in range(3)]
        command = [ffmpeg, "-y", "-hide_banner", "-loglevel", "error",
                   "-hwaccel", "cuda", "-hwaccel_output_format", "cuda",
                   "-ss", f"{timestamps[0]:.6f}", "-i", str(video_path)]
        filters = ["[0:v]hwdownload,format=nv12,split=3[a][b][c]"]
        for label, timestamp in zip("abc", timestamps):
            filters.append(
                f"[{label}]select=gte(t\\,{timestamp - timestamps[0]:.6f})[{label}o]"
            )
        command.extend(["-filter_complex", ";".join(filters)])
        for label, output in zip("abc", staged):
            command.extend(["-map", f"[{label}o]", "-frames:v", "1",
                            "-strict", "unofficial", "-q:v", "2", str(output)])
        try:
            result = subprocess.run(
                cached_media_command(command), capture_output=True, text=True,
                env=cached_media_environment(command, environment), timeout=60,
            )
            if result.returncode != 0:
                return False
            for output in staged:
                with Image.open(output) as image:
                    image.verify()
        except (OSError, subprocess.TimeoutExpired):
            return False
        for staged_output, output in zip(staged, outputs):
            staged_output.replace(output)
    return True


def _extract_grouped_gpu_frames(
    *, video_path: Path, outputs: list[Path], timestamps: list[float], ffmpeg: str,
) -> bool:
    """Share one CUDA context across independent, unchanged seeks for one shot.

    The caller still owns the existing GPU and physical extraction slots.
    Failed or incomplete groups leave all final outputs untouched so the native
    individual extraction, including end-of-video backtracking, can retry.
    """
    route = current_frame_decode_route()
    if route.backend != "nvdec" or os.environ.get("AUTO_VIDEO_NVDEC_GROUP_SHOT_FRAMES") != "1":
        return False
    assert route.library_dir is not None
    environment = os.environ.copy()
    existing = environment.get("LD_LIBRARY_PATH")
    environment["LD_LIBRARY_PATH"] = str(route.library_dir) + (f":{existing}" if existing else "")
    with tempfile.TemporaryDirectory(prefix=".grouped-gpu-", dir=outputs[0].parent) as temp:
        staged = [Path(temp) / f"{index}.jpg" for index in range(len(outputs))]
        command = [ffmpeg, "-y", "-hide_banner", "-loglevel", "error",
                   "-init_hw_device", "cuda=sample_gpu:0"]
        for timestamp in timestamps:
            command.extend([
                "-hwaccel", "cuda", "-hwaccel_device", "sample_gpu",
                "-hwaccel_output_format", "cuda", "-ss", f"{timestamp:.6f}",
                "-i", str(video_path),
            ])
        for index, output in enumerate(staged):
            command.extend([
                "-map", f"{index}:v:0", "-vf", "hwdownload,format=nv12",
                "-frames:v", "1", "-strict", "unofficial", "-q:v", "2", str(output),
            ])
        result = subprocess.run(
            cached_media_command(command), capture_output=True, text=True,
            env=cached_media_environment(command, environment),
        )
        if result.returncode != 0 or not all(p.is_file() and p.stat().st_size > 0 for p in staged):
            return False
        for staged_output, output in zip(staged, outputs):
            staged_output.replace(output)
    return True


def _extract_nearest_decodable_frame(
    *,
    video_path: Path,
    output: Path,
    timestamp: float,
    lower_bound: float,
    ffmpeg: str,
) -> float:
    """Container duration may extend beyond the last decodable video frame."""
    last_error = ""
    route = current_frame_decode_route()
    environment = None
    if route.backend == "nvdec":
        assert route.library_dir is not None
        environment = os.environ.copy()
        existing = environment.get("LD_LIBRARY_PATH")
        environment["LD_LIBRARY_PATH"] = str(route.library_dir) + (
            f":{existing}" if existing else ""
        )
    # Container duration can follow a longer audio stream by several seconds.
    # Keep stepping back far enough to reach the final video frame in that
    # common case while remaining inside the current shot.
    for fallback in (0.0, 0.04, 0.10, 0.25, 0.50, 1.0, 2.0, 4.0, 8.0):
        candidate = max(lower_bound, timestamp - fallback)
        command = [ffmpeg, "-y", "-hide_banner", "-loglevel", "error"]
        if route.backend == "nvdec":
            # Requiring CUDA output plus hwdownload makes an unavailable
            # decoder fail, instead of FFmpeg silently using software decode.
            command.extend(
                ["-hwaccel", "cuda", "-hwaccel_output_format", "cuda"]
            )
        command.extend(["-ss", f"{candidate:.6f}", "-i", str(video_path)])
        if route.backend == "nvdec":
            command.extend(["-vf", "hwdownload,format=nv12"])
        # Some valid YUV sources decode to limited-range pixels. FFmpeg's MJPEG
        # encoder rejects that combination under its default strictness even
        # though writing the sampled JPEG is safe and standards-compatible in
        # practice. Permit the encoder's documented unofficial mode so one
        # such frame cannot abort the whole source analysis.
        command.extend(
            ["-frames:v", "1", "-strict", "unofficial", "-q:v", "2", str(output)]
        )
        result = subprocess.run(
            cached_media_command(command),
            capture_output=True,
            text=True,
            env=cached_media_environment(command, environment),
        )
        if result.returncode == 0 and output.exists() and output.stat().st_size > 0:
            return candidate
        last_error = result.stderr.strip()
    raise RuntimeError(
        f"Unable to extract a frame near {timestamp:.6f}s from {video_path}: {last_error}"
    )


def _limit_image_size(path: Path, max_edge: int) -> None:
    if max_edge <= 0:
        return
    with Image.open(path) as image:
        if max(image.size) <= max_edge:
            return
        image.thumbnail((max_edge, max_edge), Image.Resampling.LANCZOS)
        image.convert("RGB").save(path, format="JPEG", quality=92)
