from __future__ import annotations

import subprocess
import tempfile
from pathlib import Path
from typing import Any, Mapping
from urllib.parse import urlparse

from PIL import Image

from .render_schema import RenderConfig, SUPPORTED_RENDER_ACTIONS
from .render_tools import (
    media_duration,
    probe_media,
    resolve_executable,
    video_streams,
    write_json_atomic,
)
from .timeline_schema import Timeline
from .visual_sequence import (
    contiguous_visual_runs,
    repeated_visual_pairs,
    visual_run_duration,
)


PREFLIGHT_SCHEMA_VERSION = "1.0.0"


class RenderPreflightError(RuntimeError):
    pass


def run_render_preflight(
    timeline: Mapping[str, Any] | Timeline,
    output_path: Path | str,
    render_config: Mapping[str, Any] | RenderConfig | None = None,
    *,
    ffmpeg_path: Path | str | None = None,
    ffprobe_path: Path | str | None = None,
) -> dict[str, Any]:
    config = RenderConfig.from_dict(render_config)
    output = Path(output_path).expanduser().resolve()
    errors: list[dict[str, str]] = []
    warnings: list[dict[str, str]] = []
    sources: list[dict[str, Any]] = []
    document: Timeline | None = None
    try:
        document = timeline if isinstance(timeline, Timeline) else Timeline.from_dict(timeline)
    except (TypeError, ValueError) as exc:
        _add(errors, "timeline_invalid", str(exc))

    ffmpeg = resolve_executable("ffmpeg", ffmpeg_path)
    ffprobe = resolve_executable("ffprobe", ffprobe_path)
    _check_tool(ffmpeg, "ffmpeg", errors)
    _check_tool(ffprobe, "ffprobe", errors)
    _check_output_directory(output.parent, errors)
    if document is not None:
        _check_timeline_actions(document, config, errors)
        for prior_index, current_index in repeated_visual_pairs(document.clips):
            prior = document.clips[prior_index]
            current = document.clips[current_index]
            _add(
                warnings,
                "repeated_asset",
                f"clip {current.clip_id} reuses source material already shown by "
                f"{prior.clip_id}",
            )
        for run in contiguous_visual_runs(document.clips):
            duration = visual_run_duration(run)
            if duration <= config.extremely_short_clip_seconds + 1e-6:
                _add(
                    warnings,
                    "extremely_short_clip",
                    f"visual run starting at {run[0].clip_id} is only {duration:.6f}s",
                )
        for clip in document.clips:
            sources.append(
                _inspect_source(clip, ffprobe, errors) if ffprobe is not None else {
                    "clip_id": clip.clip_id,
                    "asset_id": clip.asset_id,
                    "source_path": clip.source_path,
                    "media_kind": "unknown",
                    "decodable": False,
                    "source_duration": None,
                }
            )

    report = {
        "schema_version": PREFLIGHT_SCHEMA_VERSION,
        "timeline_id": document.timeline_id if document is not None else "",
        "is_valid": not errors,
        "estimated_output_duration": document.duration if document is not None else 0.0,
        "render_config_id": config.deterministic_id,
        "output_path": str(output),
        "toolchain": {
            "ffmpeg": str(ffmpeg) if ffmpeg is not None else "",
            "ffprobe": str(ffprobe) if ffprobe is not None else "",
        },
        "sources": sources,
        "errors": errors,
        "warnings": warnings,
        "summary": {
            "error_count": len(errors),
            "warning_count": len(warnings),
            "source_count": len(sources),
            "image_count": sum(row.get("media_kind") == "image" for row in sources),
            "video_count": sum(row.get("media_kind") == "video" for row in sources),
        },
    }
    return report


def write_render_preflight_report(
    path: Path | str, report: Mapping[str, Any]
) -> Path:
    return write_json_atomic(path, report)


def _check_tool(
    executable: Path | None,
    name: str,
    errors: list[dict[str, str]],
) -> None:
    if executable is None:
        _add(errors, f"{name}_unavailable", f"{name} executable was not found")
        return
    result = subprocess.run(
        [str(executable), "-version"],
        check=False,
        capture_output=True,
        creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
    )
    if result.returncode != 0:
        _add(errors, f"{name}_unavailable", f"{name} -version failed")


def _check_output_directory(
    directory: Path,
    errors: list[dict[str, str]],
) -> None:
    try:
        directory.mkdir(parents=True, exist_ok=True)
        with tempfile.NamedTemporaryFile(
            prefix=".render-write-test-", dir=directory, delete=True
        ):
            pass
    except OSError as exc:
        _add(errors, "output_not_writable", f"output directory is not writable: {exc}")


def _check_timeline_actions(
    timeline: Timeline,
    config: RenderConfig,
    errors: list[dict[str, str]],
) -> None:
    clip_ids = {clip.clip_id for clip in timeline.clips}
    for clip_id in config.actions:
        if clip_id not in clip_ids:
            _add(
                errors,
                "unknown_action_clip",
                f"render_config actions reference unknown clip {clip_id}",
            )
    for clip in timeline.clips:
        actions = config.actions.get(clip.clip_id, ("hold",))
        for action in actions:
            if action not in SUPPORTED_RENDER_ACTIONS:
                _add(
                    errors,
                    "unsupported_action",
                    f"clip {clip.clip_id} requests unsupported Phase 4A action {action}",
                )


def _inspect_source(
    clip: Any,
    ffprobe: Path,
    errors: list[dict[str, str]],
) -> dict[str, Any]:
    path_text = str(clip.source_path)
    if urlparse(path_text).scheme.casefold() in {"http", "https", "s3", "gs"}:
        _add(
            errors,
            "remote_source_unsupported",
            f"clip {clip.clip_id} must use a verified local source",
        )
        return _source_row(clip, "unknown", False, None)
    source = Path(path_text).expanduser().resolve()
    if not source.is_file():
        _add(errors, "missing_source", f"source file does not exist: {source}")
        return _source_row(clip, "unknown", False, None)
    image_result = _inspect_image(source)
    if image_result is not None:
        if not image_result["decodable"]:
            _add(errors, "source_not_decodable", f"image cannot be decoded: {source}")
        return _source_row(
            clip,
            "image",
            bool(image_result["decodable"]),
            None,
            width=image_result.get("width"),
            height=image_result.get("height"),
            image_format=image_result.get("format"),
            exif_orientation=image_result.get("exif_orientation"),
        )
    try:
        probe = probe_media(ffprobe, source)
    except (OSError, ValueError) as exc:
        _add(errors, "source_not_decodable", f"ffprobe failed for {source}: {exc}")
        return _source_row(clip, "unknown", False, None)
    videos = video_streams(probe)
    duration = media_duration(probe)
    if not videos or duration <= 0:
        _add(errors, "source_not_decodable", f"no decodable video stream: {source}")
        return _source_row(clip, "video", False, duration)
    if clip.source_in < -1e-6 or clip.source_out > duration + 1e-6:
        _add(
            errors,
            "source_range_invalid",
            f"clip {clip.clip_id} range [{clip.source_in:.6f}, {clip.source_out:.6f}] "
            f"exceeds decoded video duration {duration:.6f}",
        )
    stream = videos[0]
    return _source_row(
        clip,
        "video",
        True,
        duration,
        width=stream.get("width"),
        height=stream.get("height"),
        codec=stream.get("codec_name"),
    )


def _inspect_image(path: Path) -> dict[str, Any] | None:
    try:
        with Image.open(path) as image:
            orientation = image.getexif().get(274)
            width, height = image.size
            image_format = image.format or "unknown"
            frames = int(getattr(image, "n_frames", 1))
            image.verify()
        return {
            "decodable": frames == 1,
            "width": width,
            "height": height,
            "format": image_format,
            "exif_orientation": orientation,
        }
    except (OSError, SyntaxError):
        return None


def _source_row(
    clip: Any,
    media_kind: str,
    decodable: bool,
    source_duration: float | None,
    **metadata: Any,
) -> dict[str, Any]:
    return {
        "clip_id": clip.clip_id,
        "asset_id": clip.asset_id,
        "source_path": str(Path(clip.source_path).expanduser().resolve()),
        "media_kind": media_kind,
        "decodable": decodable,
        "source_duration": source_duration,
        **metadata,
    }


def _add(rows: list[dict[str, str]], code: str, message: str) -> None:
    rows.append({"code": code, "message": message})
