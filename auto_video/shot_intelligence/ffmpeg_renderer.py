from __future__ import annotations

import json
import os
import subprocess
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping

from PIL import Image, ImageOps

from .render_preflight import RenderPreflightError, run_render_preflight
from .render_schema import (
    RenderArtifact,
    RenderConfig,
    RenderSourceManifestEntry,
)
from .render_tools import (
    frame_rate,
    probe_media,
    resolve_executable,
    sha256_file,
    video_streams,
)
from .renderer_adapter import RendererAdapter
from .timeline_schema import Timeline, TimelineClip


class FFmpegRenderError(RuntimeError):
    pass


class FFmpegRenderer(RendererAdapter):
    """Deterministic Phase 4A proxy renderer; never changes editing decisions."""

    name = "ffmpeg-proxy-renderer-v1"

    def __init__(
        self,
        *,
        ffmpeg_path: Path | str | None = None,
        ffprobe_path: Path | str | None = None,
    ) -> None:
        self.ffmpeg_path = resolve_executable("ffmpeg", ffmpeg_path)
        self.ffprobe_path = resolve_executable("ffprobe", ffprobe_path)
        self.last_preflight_report: dict[str, Any] | None = None

    def render(
        self,
        timeline: Mapping[str, Any] | Timeline,
        output_path: Path | str | None = None,
        render_config: Mapping[str, Any] | RenderConfig | None = None,
    ) -> RenderArtifact:
        if output_path is None:
            raise ValueError("FFmpegRenderer requires output_path")
        config = RenderConfig.from_dict(render_config)
        document = timeline if isinstance(timeline, Timeline) else Timeline.from_dict(timeline)
        before = json.dumps(document.to_dict(), sort_keys=True, ensure_ascii=False)
        output = Path(output_path).expanduser().resolve()
        if output.suffix.casefold() != ".mp4":
            raise ValueError("Phase 4A output_path must use the .mp4 extension")
        preflight = run_render_preflight(
            document,
            output,
            config,
            ffmpeg_path=self.ffmpeg_path,
            ffprobe_path=self.ffprobe_path,
        )
        self.last_preflight_report = preflight
        if not preflight["is_valid"]:
            codes = ", ".join(row["code"] for row in preflight["errors"])
            raise RenderPreflightError(f"render preflight failed: {codes}")
        if self.ffmpeg_path is None or self.ffprobe_path is None:
            raise RenderPreflightError("ffmpeg and ffprobe are required")
        output.parent.mkdir(parents=True, exist_ok=True)
        run_dir = (
            output.parent
            / "runs"
            / f"{_safe_name(document.timeline_id)}_{config.deterministic_id[:12]}"
        )
        segments_dir = run_dir / "segments"
        normalized_dir = run_dir / "normalized_images"
        segments_dir.mkdir(parents=True, exist_ok=True)
        normalized_dir.mkdir(parents=True, exist_ok=True)
        command_log = output.parent / "ffmpeg_commands.txt"
        stdout_log = run_dir / "ffmpeg_stdout.log"
        stderr_log = run_dir / "ffmpeg_stderr.log"
        for path in (command_log, stdout_log, stderr_log):
            path.write_text("", encoding="utf-8")

        source_rows = {row["clip_id"]: row for row in preflight["sources"]}
        segments: list[Path] = []
        manifest: list[RenderSourceManifestEntry] = []
        hash_cache: dict[Path, str] = {}
        for index, clip in enumerate(document.clips, start=1):
            segment = segments_dir / f"segment_{index:04d}.mp4"
            source_info = source_rows[clip.clip_id]
            frames = _clip_frame_count(clip, config.fps)
            command = self._segment_command(
                clip,
                source_info["media_kind"],
                segment,
                normalized_dir,
                frames,
                config,
            )
            _run_logged(command, index, command_log, stdout_log, stderr_log)
            segments.append(segment)
            source = Path(clip.source_path).expanduser().resolve()
            source_hash = hash_cache.setdefault(source, sha256_file(source))
            manifest.append(
                RenderSourceManifestEntry(
                    clip_id=clip.clip_id,
                    beat_id=clip.beat_id,
                    asset_id=clip.asset_id,
                    source_type=clip.source_type,
                    source_path=str(source),
                    source_in=clip.source_in,
                    source_out=clip.source_out,
                    timeline_start=clip.timeline_start,
                    timeline_end=clip.timeline_end,
                    media_kind=source_info["media_kind"],
                    source_sha256=source_hash,
                    command_index=index,
                )
            )
        concat_file = run_dir / "concat.txt"
        concat_file.write_text(
            "".join(f"file '{_concat_escape(path)}'\n" for path in segments),
            encoding="utf-8",
            newline="\n",
        )
        partial = output.with_name(f".{output.stem}.partial.mp4")
        partial.unlink(missing_ok=True)
        # Stream-copy concatenation preserves each segment's independently rounded
        # timestamps.  Across many fractional-duration clips that can produce a
        # duplicate DTS at a boundary even though every segment decodes cleanly.
        # Rebase every decoded frame onto one continuous CFR clock before muxing.
        concat_filter = (
            f"settb=AVTB,setpts=N/({_number(config.fps)}*TB),"
            f"format={config.pixel_format}"
        )
        concat_command = [
            str(self.ffmpeg_path), "-y", "-hide_banner", "-f", "concat",
            "-safe", "0", "-i", str(concat_file), "-map", "0:v:0", "-an",
            "-vf", concat_filter, "-r", _number(config.fps),
            "-c:v", config.codec, "-preset", config.preset, "-crf", str(config.crf),
            "-pix_fmt", config.pixel_format, "-video_track_timescale", "90000",
            "-movflags", "+faststart", str(partial),
        ]
        try:
            _run_logged(
                concat_command,
                len(segments) + 1,
                command_log,
                stdout_log,
                stderr_log,
            )
        except Exception:
            partial.unlink(missing_ok=True)
            raise
        if not partial.is_file() or partial.stat().st_size <= 0:
            partial.unlink(missing_ok=True)
            raise FFmpegRenderError("FFmpeg did not produce a non-empty proxy")
        os.replace(partial, output)
        probe = probe_media(self.ffprobe_path, output)
        videos = video_streams(probe)
        if len(videos) != 1:
            raise FFmpegRenderError("rendered proxy must contain exactly one video stream")
        stream = videos[0]
        format_row = probe.get("format") if isinstance(probe.get("format"), dict) else {}
        try:
            duration = float(format_row.get("duration"))
        except (TypeError, ValueError) as exc:
            raise FFmpegRenderError("rendered proxy has no valid duration") from exc
        artifact = RenderArtifact(
            timeline_id=document.timeline_id,
            output_path=str(output),
            duration=round(duration, 6),
            width=int(stream.get("width") or 0),
            height=int(stream.get("height") or 0),
            fps=round(frame_rate(stream.get("avg_frame_rate")), 6),
            codec=str(stream.get("codec_name") or "unknown"),
            file_size=output.stat().st_size,
            sha256=sha256_file(output),
            rendered_at=datetime.now(timezone.utc).isoformat(),
            warnings=tuple(row["message"] for row in preflight["warnings"]),
            source_manifest=tuple(manifest),
            render_config_id=config.deterministic_id,
            render_run_dir=str(run_dir),
            command_log=str(command_log),
            stdout_log=str(stdout_log),
            stderr_log=str(stderr_log),
        )
        after = json.dumps(document.to_dict(), sort_keys=True, ensure_ascii=False)
        if before != after:
            raise FFmpegRenderError("renderer mutated its input timeline")
        return artifact

    def _segment_command(
        self,
        clip: TimelineClip,
        media_kind: str,
        segment: Path,
        normalized_dir: Path,
        frames: int,
        config: RenderConfig,
    ) -> list[str]:
        source = Path(clip.source_path).expanduser().resolve()
        if media_kind == "image":
            normalized = normalized_dir / f"{_safe_name(clip.clip_id)}.png"
            _normalize_image(source, normalized)
            inputs = ["-loop", "1", "-framerate", _number(config.fps), "-i", str(normalized)]
        elif media_kind == "video":
            inputs = [
                "-ss", _number(clip.source_in), "-i", str(source),
            ]
        else:
            raise FFmpegRenderError(
                f"unsupported media kind {media_kind!r} for clip {clip.clip_id}"
            )
        video_filter = _video_filter(config)
        if media_kind == "video":
            # Fractional seeks across source/output frame-rate domains can expose one
            # frame fewer than the exact Timeline duration. Phase 4A supports hold,
            # so clone the final decoded frame and let -frames:v enforce the contract.
            video_filter = (
                f"trim=duration={_number(clip.duration)},setpts=PTS-STARTPTS,"
                f"{video_filter},tpad=stop_mode=clone:stop_duration=1"
            )
        return [
            str(self.ffmpeg_path), "-y", "-hide_banner", *inputs,
            "-map", "0:v:0", "-an", "-vf", video_filter,
            "-frames:v", str(frames), "-c:v", config.codec,
            "-preset", config.preset, "-crf", str(config.crf),
            "-pix_fmt", config.pixel_format, "-video_track_timescale", "90000",
            str(segment),
        ]


def _run_logged(
    command: list[str],
    command_index: int,
    command_log: Path,
    stdout_log: Path,
    stderr_log: Path,
) -> None:
    with command_log.open("a", encoding="utf-8", newline="\n") as stream:
        stream.write(f"[{command_index}] {subprocess.list2cmdline(command)}\n")
    result = subprocess.run(
        command,
        check=False,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
    )
    with stdout_log.open("a", encoding="utf-8", newline="\n") as stream:
        stream.write(f"===== command {command_index} =====\n{result.stdout}\n")
    with stderr_log.open("a", encoding="utf-8", newline="\n") as stream:
        stream.write(f"===== command {command_index} =====\n{result.stderr}\n")
    if result.returncode != 0:
        raise FFmpegRenderError(
            f"FFmpeg command {command_index} failed with exit code {result.returncode}; "
            f"see {stderr_log}"
        )


def _normalize_image(source: Path, destination: Path) -> None:
    with Image.open(source) as image:
        normalized = ImageOps.exif_transpose(image)
        if normalized.mode not in {"RGB", "RGBA"}:
            normalized = normalized.convert("RGB")
        normalized.save(destination, format="PNG")


def _video_filter(config: RenderConfig) -> str:
    return (
        f"scale={config.width}:{config.height}:force_original_aspect_ratio=decrease:"
        "flags=lanczos,"
        f"pad={config.width}:{config.height}:(ow-iw)/2:(oh-ih)/2:color=black,"
        f"setsar=1,fps={_number(config.fps)},format={config.pixel_format}"
    )


def _clip_frame_count(clip: TimelineClip, fps: float) -> int:
    start_frame = round(clip.timeline_start * fps)
    end_frame = round(clip.timeline_end * fps)
    return max(1, end_frame - start_frame)


def _concat_escape(path: Path) -> str:
    return path.resolve().as_posix().replace("'", "'\\''")


def _safe_name(value: str) -> str:
    result = "".join(char if char.isalnum() or char in "-_." else "_" for char in value)
    return result[:120] or "render"


def _number(value: float) -> str:
    return f"{float(value):.9f}".rstrip("0").rstrip(".")
