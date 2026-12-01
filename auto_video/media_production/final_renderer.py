from __future__ import annotations

import json
import os
import subprocess
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping

from auto_video.audio_intelligence.subtitle_schema import SubtitleDocument
from auto_video.shot_intelligence.ffmpeg_renderer import FFmpegRenderer
from auto_video.shot_intelligence.render_schema import RenderConfig
from auto_video.shot_intelligence.render_tools import (
    audio_streams,
    frame_rate,
    media_duration,
    probe_media,
    resolve_executable,
    sha256_file,
    video_streams,
    write_json_atomic,
)
from auto_video.shot_intelligence.timeline_schema import Timeline

from .audio_schema import AudioManifest
from .final_schema import FinalMediaArtifact
from .subtitle_renderer import SubtitleRenderConfig, SubtitleRenderer


class FinalMediaRenderer:
    name = "ffmpeg-final-media-renderer-v1"

    def __init__(
        self,
        *,
        ffmpeg_path: Path | str | None = None,
        ffprobe_path: Path | str | None = None,
        allow_drawtext_fallback: bool = False,
    ) -> None:
        requested_ffmpeg = resolve_executable("ffmpeg", ffmpeg_path)
        self.ffprobe = resolve_executable("ffprobe", ffprobe_path)
        if self.ffprobe is None:
            raise ValueError("ffprobe is required for final rendering")
        self.requested_ffmpeg = requested_ffmpeg
        self.ffmpeg, self.subtitle_filters = _select_subtitle_ffmpeg(
            _subtitle_ffmpeg_candidates(requested_ffmpeg),
            allow_drawtext_fallback=allow_drawtext_fallback,
        )
        self.allow_drawtext_fallback = allow_drawtext_fallback

    def render(
        self,
        timeline: Mapping[str, Any] | Timeline,
        audio_manifest: Mapping[str, Any] | AudioManifest,
        subtitle_timeline: Mapping[str, Any] | SubtitleDocument,
        output_path: Path | str,
        *,
        render_config: Mapping[str, Any] | RenderConfig | None = None,
        subtitle_config: Mapping[str, Any] | SubtitleRenderConfig | None = None,
        audio_manifest_path: Path | str | None = None,
    ) -> FinalMediaArtifact:
        document = timeline if isinstance(timeline, Timeline) else Timeline.from_dict(timeline)
        audio = audio_manifest if isinstance(audio_manifest, AudioManifest) else AudioManifest.from_dict(audio_manifest)
        subtitles = (
            subtitle_timeline
            if isinstance(subtitle_timeline, SubtitleDocument)
            else SubtitleDocument.from_dict(subtitle_timeline)
        )
        config = RenderConfig.from_dict(render_config)
        style = SubtitleRenderConfig.from_dict(
            subtitle_config
            or {
                "width": config.width,
                "height": config.height,
                "font_name": "Microsoft YaHei",
                "font_size": max(18, round(config.height * 0.045)),
                "outline": 2,
                "margin_v": max(24, round(config.height * 0.05)),
                "max_chars_per_line": 22,
            }
        )
        if audio.timeline_id != document.timeline_id:
            raise ValueError("AudioManifest must reference the final Timeline")
        if abs(audio.duration - document.duration) > 1.0 / audio.sample_rate + 1e-4:
            raise ValueError("AudioManifest duration does not match Timeline")
        audio_path = Path(audio.output_path).expanduser().resolve()
        if not audio_path.is_file() or sha256_file(audio_path) != audio.sha256:
            raise ValueError("AudioManifest output is missing or hash-invalid")
        output = Path(output_path).expanduser().resolve()
        if output.suffix.casefold() != ".mp4":
            raise ValueError("final media output must use MP4")
        output.parent.mkdir(parents=True, exist_ok=True)
        run_dir = output.parent / "final_run" / f"{document.timeline_id}_{config.deterministic_id[:12]}"
        run_dir.mkdir(parents=True, exist_ok=True)

        subtitle_outputs = SubtitleRenderer().render(subtitles, output.parent, style)
        ass_path = Path(subtitle_outputs["ass_path"])
        srt_path = Path(subtitle_outputs["srt_path"])
        drawtext_path = Path(subtitle_outputs["drawtext_filter_path"])
        proxy_path = run_dir / "video_proxy.mp4"
        proxy = FFmpegRenderer(
            ffmpeg_path=self.ffmpeg,
            ffprobe_path=self.ffprobe,
        ).render(document, proxy_path, config)
        command_log = output.parent / "final_ffmpeg_commands.txt"
        stdout_log = run_dir / "ffmpeg_stdout.log"
        stderr_log = run_dir / "ffmpeg_stderr.log"
        for path in (command_log, stdout_log, stderr_log):
            path.write_text("", encoding="utf-8")
        partial = output.with_name(f".{output.stem}.partial.mp4")
        partial.unlink(missing_ok=True)
        filters = self.subtitle_filters
        if "ass" in filters:
            subtitle_backend = "ass"
            subtitle_filter_path = ass_path
            filter_args = ["-vf", f"ass=filename={ass_path.name}", "-map", "0:v:0"]
        elif "drawtext" in filters:
            subtitle_backend = "drawtext"
            subtitle_filter_path = drawtext_path
            filter_args = [
                "-filter_complex_script", drawtext_path.name,
                "-map", "[v_subtitled]",
            ]
        else:
            raise ValueError("FFmpeg has neither ass nor drawtext subtitle burn-in support")
        command = [
            str(self.ffmpeg), "-y", "-hide_banner", "-i", str(proxy_path),
            "-i", str(audio_path), *filter_args, "-map", "1:a:0",
            "-af", f"volume={_number(config.master_audio_gain_db)}dB,alimiter=limit=0.97",
            "-c:v", config.codec,
            "-preset", config.preset, "-crf", str(config.crf),
            "-pix_fmt", config.pixel_format, "-c:a", "aac", "-b:a", "192k",
            "-ar", str(audio.sample_rate), "-ac", str(audio.channels),
            "-t", _number(document.duration), "-movflags", "+faststart", str(partial),
        ]
        _run_logged(
            command,
            command_log,
            stdout_log,
            stderr_log,
            cwd=output.parent,
        )
        if not partial.is_file() or partial.stat().st_size <= 0:
            raise ValueError("FFmpeg did not create final media")
        os.replace(partial, output)
        probe = probe_media(self.ffprobe, output)
        videos = video_streams(probe)
        audios = audio_streams(probe)
        if len(videos) != 1 or len(audios) != 1:
            raise ValueError("final media must contain one video and one audio stream")
        video = videos[0]
        audio_stream = audios[0]
        warnings = list(proxy.warnings)
        if self.requested_ffmpeg is not None and self.ffmpeg != self.requested_ffmpeg:
            warnings.append(
                f"Requested FFmpeg lacks libass ({self.requested_ffmpeg}); selected the "
                f"libass-capable binary {self.ffmpeg} for final rendering"
            )
        if subtitle_backend == "drawtext":
            warnings.append(
                "Explicit degraded mode: FFmpeg libass is unavailable; subtitles were burned "
                "with the deterministic drawtext fallback"
            )
        if audio.missing_audio_segments:
            warnings.append(
                f"{len(audio.missing_audio_segments)} Timeline clips use explicit silence because their source has no audio"
            )
        artifact = FinalMediaArtifact(
            timeline_id=document.timeline_id,
            audio_timeline_id=audio.audio_timeline_id,
            transcript_id=subtitles.transcript_id,
            output_path=str(output),
            duration=round(media_duration(probe), 6),
            width=int(video.get("width") or 0),
            height=int(video.get("height") or 0),
            fps=round(frame_rate(video.get("avg_frame_rate")), 6),
            video_codec=str(video.get("codec_name") or ""),
            audio_codec=str(audio_stream.get("codec_name") or ""),
            sample_rate=int(audio_stream.get("sample_rate") or 0),
            channels=int(audio_stream.get("channels") or 0),
            file_size=output.stat().st_size,
            sha256=sha256_file(output),
            rendered_at=datetime.now(timezone.utc).isoformat(),
            video_proxy_path=str(proxy_path),
            audio_manifest_path=str(
                Path(audio_manifest_path).expanduser().resolve()
                if audio_manifest_path is not None
                else output.parent / "audio_manifest.json"
            ),
            subtitle_ass_path=str(ass_path),
            subtitle_srt_path=str(srt_path),
            subtitle_backend=subtitle_backend,
            subtitle_filter_path=str(subtitle_filter_path),
            command_log=str(command_log),
            warnings=tuple(warnings),
        )
        artifact.validate()
        return artifact


def write_final_artifact(path: Path | str, artifact: FinalMediaArtifact) -> Path:
    artifact.validate()
    return write_json_atomic(path, artifact.to_dict())


def _run_logged(
    command: list[str],
    command_log: Path,
    stdout_log: Path,
    stderr_log: Path,
    *,
    cwd: Path,
) -> None:
    command_log.write_text(_display_command(command) + "\n", encoding="utf-8", newline="\n")
    result = subprocess.run(
        command,
        cwd=cwd,
        check=False,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
    )
    stdout_log.write_text(result.stdout, encoding="utf-8", newline="\n")
    stderr_log.write_text(result.stderr, encoding="utf-8", newline="\n")
    if result.returncode != 0:
        raise ValueError(f"FFmpeg final render failed with code {result.returncode}")


def _display_command(command: list[str]) -> str:
    return " ".join(
        f'"{value}"' if any(character.isspace() for character in value) else value
        for value in command
    )


def _number(value: float) -> str:
    return f"{float(value):.6f}".rstrip("0").rstrip(".")


def _available_filters(ffmpeg: Path) -> set[str]:
    result = subprocess.run(
        [str(ffmpeg), "-hide_banner", "-filters"],
        check=False,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        timeout=10,
    )
    filters: set[str] = set()
    for line in (result.stdout + "\n" + result.stderr).splitlines():
        parts = line.split()
        if len(parts) >= 2 and parts[0].strip(".TSCAVN|") == "":
            filters.add(parts[1])
    return filters


def _subtitle_ffmpeg_candidates(requested: Path | None) -> tuple[Path, ...]:
    raw_candidates: list[Path | str | None] = [
        os.getenv("AUTO_VIDEO_LIBASS_FFMPEG"),
        requested,
        os.getenv("IMAGEIO_FFMPEG_EXE"),
        os.getenv("FFMPEG_BINARY"),
    ]
    try:
        import imageio_ffmpeg

        raw_candidates.append(imageio_ffmpeg.get_ffmpeg_exe())
    except Exception:
        pass
    path_ffmpeg = resolve_executable("ffmpeg")
    raw_candidates.append(path_ffmpeg)

    candidates: list[Path] = []
    seen: set[str] = set()
    for raw in raw_candidates:
        if raw is None:
            continue
        path = Path(raw).expanduser()
        if not path.is_absolute():
            resolved = resolve_executable("ffmpeg", path)
            if resolved is None:
                resolved = resolve_executable(str(path))
            path = resolved if resolved is not None else path
        try:
            path = path.resolve()
        except OSError:
            continue
        key = os.path.normcase(str(path))
        if key in seen or not path.is_file():
            continue
        seen.add(key)
        candidates.append(path)
    return tuple(candidates)


def _select_subtitle_ffmpeg(
    candidates: tuple[Path, ...],
    *,
    allow_drawtext_fallback: bool,
) -> tuple[Path, set[str]]:
    inspected: list[tuple[Path, set[str]]] = []
    for candidate in candidates:
        try:
            filters = _available_filters(candidate)
        except (OSError, subprocess.SubprocessError):
            filters = set()
        inspected.append((candidate, filters))
        if "ass" in filters:
            return candidate, filters
    if allow_drawtext_fallback:
        for candidate, filters in inspected:
            if "drawtext" in filters:
                return candidate, filters
    checked = ", ".join(str(path) for path, _ in inspected) or "no FFmpeg candidates"
    raise ValueError(
        "a libass-capable FFmpeg with the ass filter is required for final subtitle burn-in; "
        f"checked {checked}. Set AUTO_VIDEO_LIBASS_FFMPEG to a compatible binary. "
        "Drawtext is disabled by default; allow_drawtext_fallback=True is an explicit degraded mode."
    )
