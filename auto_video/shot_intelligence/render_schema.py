from __future__ import annotations

import hashlib
import json
import math
from dataclasses import asdict, dataclass
from typing import Any, Mapping


RENDER_SCHEMA_VERSION = "1.0.0"
SUPPORTED_RENDER_ACTIONS = frozenset({"hold", "cut"})
DEFAULT_MASTER_AUDIO_GAIN_DB = 3.0


@dataclass(frozen=True)
class RenderConfig:
    width: int = 1920
    height: int = 1080
    fps: float = 30.0
    codec: str = "libx264"
    pixel_format: str = "yuv420p"
    crf: int = 16
    preset: str = "slow"
    playback_speed: float = 1.0
    extremely_short_clip_seconds: float = 0.25
    duration_tolerance_frames: float = 1.0
    # A small final-bus lift keeps narration, BGM, and Foley proportions intact.
    # The renderer applies its limiter after this gain so peaks remain bounded.
    master_audio_gain_db: float = DEFAULT_MASTER_AUDIO_GAIN_DB
    clip_actions: tuple[tuple[str, tuple[str, ...]], ...] = ()

    @classmethod
    def from_dict(cls, data: Any) -> "RenderConfig":
        if data is None:
            return cls()
        if isinstance(data, cls):
            return data
        if not isinstance(data, Mapping):
            raise ValueError("render_config must be an object")
        allowed = {
            "width", "height", "fps", "codec", "pixel_format", "crf", "preset",
            "playback_speed", "extremely_short_clip_seconds",
            "duration_tolerance_frames", "master_audio_gain_db", "clip_actions",
        }
        unknown = sorted(set(data) - allowed)
        if unknown:
            raise ValueError(f"render_config contains unsupported fields: {unknown}")
        raw_actions = data.get("clip_actions", {})
        if not isinstance(raw_actions, Mapping):
            raise ValueError("clip_actions must be an object keyed by clip_id")
        actions: list[tuple[str, tuple[str, ...]]] = []
        for clip_id, values in sorted(raw_actions.items(), key=lambda item: str(item[0])):
            if not isinstance(values, list) or not values:
                raise ValueError("each clip_actions value must be a non-empty array")
            actions.append((str(clip_id), tuple(str(value).casefold() for value in values)))
        result = cls(
            width=_positive_int(data.get("width", 1920), "width"),
            height=_positive_int(data.get("height", 1080), "height"),
            fps=_positive_number(data.get("fps", 30.0), "fps"),
            codec=_text(data.get("codec", "libx264"), "codec"),
            pixel_format=_text(data.get("pixel_format", "yuv420p"), "pixel_format"),
            crf=_bounded_int(data.get("crf", 16), "crf", 0, 51),
            preset=_text(data.get("preset", "slow"), "preset"),
            playback_speed=_positive_number(
                data.get("playback_speed", 1.0), "playback_speed"
            ),
            extremely_short_clip_seconds=_positive_number(
                data.get("extremely_short_clip_seconds", 0.25),
                "extremely_short_clip_seconds",
            ),
            duration_tolerance_frames=_positive_number(
                data.get("duration_tolerance_frames", 1.0),
                "duration_tolerance_frames",
            ),
            master_audio_gain_db=_number(
                data.get("master_audio_gain_db", DEFAULT_MASTER_AUDIO_GAIN_DB),
                "master_audio_gain_db",
            ),
            clip_actions=tuple(actions),
        )
        result.validate()
        return result

    def validate(self) -> None:
        if self.width % 2 or self.height % 2:
            raise ValueError("H.264 yuv420p render dimensions must be even")
        if self.codec != "libx264" or self.pixel_format != "yuv420p":
            raise ValueError("Phase 4A supports only libx264/yuv420p")
        if abs(self.playback_speed - 1.0) > 1e-9:
            raise ValueError("Phase 4A supports playback speed 1.00x only")
        if not -12.0 <= self.master_audio_gain_db <= 12.0:
            raise ValueError("master_audio_gain_db must be between -12 and 12 dB")

    @property
    def actions(self) -> dict[str, tuple[str, ...]]:
        return dict(self.clip_actions)

    @property
    def deterministic_id(self) -> str:
        payload = json.dumps(self.to_dict(), sort_keys=True, separators=(",", ":"))
        return hashlib.sha256(payload.encode("utf-8")).hexdigest()

    def to_dict(self) -> dict[str, Any]:
        data = asdict(self)
        data["clip_actions"] = {
            clip_id: list(actions) for clip_id, actions in self.clip_actions
        }
        return data


@dataclass(frozen=True)
class RenderSourceManifestEntry:
    clip_id: str
    beat_id: str
    asset_id: str
    source_type: str
    source_path: str
    source_in: float
    source_out: float
    timeline_start: float
    timeline_end: float
    media_kind: str
    source_sha256: str
    command_index: int

    @classmethod
    def from_dict(cls, data: Any) -> "RenderSourceManifestEntry":
        if not isinstance(data, Mapping):
            raise ValueError("source manifest entry must be an object")
        return cls(
            clip_id=_text(data.get("clip_id"), "clip_id"),
            beat_id=_text(data.get("beat_id"), "beat_id"),
            asset_id=_text(data.get("asset_id"), "asset_id"),
            source_type=_text(data.get("source_type"), "source_type"),
            source_path=_text(data.get("source_path"), "source_path"),
            source_in=_nonnegative(data.get("source_in"), "source_in"),
            source_out=_positive_number(data.get("source_out"), "source_out"),
            timeline_start=_nonnegative(data.get("timeline_start"), "timeline_start"),
            timeline_end=_positive_number(data.get("timeline_end"), "timeline_end"),
            media_kind=_text(data.get("media_kind"), "media_kind"),
            source_sha256=_sha256(data.get("source_sha256"), "source_sha256"),
            command_index=_positive_int(data.get("command_index"), "command_index"),
        )


@dataclass(frozen=True)
class RenderArtifact:
    timeline_id: str
    output_path: str
    duration: float
    width: int
    height: int
    fps: float
    codec: str
    file_size: int
    sha256: str
    rendered_at: str
    warnings: tuple[str, ...]
    source_manifest: tuple[RenderSourceManifestEntry, ...]
    render_config_id: str
    render_run_dir: str
    command_log: str
    stdout_log: str
    stderr_log: str
    schema_version: str = RENDER_SCHEMA_VERSION

    @classmethod
    def from_dict(cls, data: Any) -> "RenderArtifact":
        if not isinstance(data, Mapping):
            raise ValueError("render artifact must be an object")
        warnings = data.get("warnings")
        sources = data.get("source_manifest")
        if not isinstance(warnings, list) or not all(
            isinstance(item, str) for item in warnings
        ):
            raise ValueError("render artifact warnings must be an array of strings")
        if not isinstance(sources, list) or not sources:
            raise ValueError("render artifact requires source_manifest")
        result = cls(
            schema_version=_text(data.get("schema_version"), "schema_version"),
            timeline_id=_text(data.get("timeline_id"), "timeline_id"),
            output_path=_text(data.get("output_path"), "output_path"),
            duration=_positive_number(data.get("duration"), "duration"),
            width=_positive_int(data.get("width"), "width"),
            height=_positive_int(data.get("height"), "height"),
            fps=_positive_number(data.get("fps"), "fps"),
            codec=_text(data.get("codec"), "codec"),
            file_size=_positive_int(data.get("file_size"), "file_size"),
            sha256=_sha256(data.get("sha256"), "sha256"),
            rendered_at=_text(data.get("rendered_at"), "rendered_at"),
            warnings=tuple(warnings),
            source_manifest=tuple(
                RenderSourceManifestEntry.from_dict(item) for item in sources
            ),
            render_config_id=_sha256(data.get("render_config_id"), "render_config_id"),
            render_run_dir=_text(data.get("render_run_dir"), "render_run_dir"),
            command_log=_text(data.get("command_log"), "command_log"),
            stdout_log=_text(data.get("stdout_log"), "stdout_log"),
            stderr_log=_text(data.get("stderr_log"), "stderr_log"),
        )
        if result.schema_version != RENDER_SCHEMA_VERSION:
            raise ValueError("unsupported render artifact schema_version")
        return result

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": self.schema_version,
            "timeline_id": self.timeline_id,
            "output_path": self.output_path,
            "duration": self.duration,
            "width": self.width,
            "height": self.height,
            "fps": self.fps,
            "codec": self.codec,
            "file_size": self.file_size,
            "sha256": self.sha256,
            "rendered_at": self.rendered_at,
            "warnings": list(self.warnings),
            "source_manifest": [asdict(item) for item in self.source_manifest],
            "render_config_id": self.render_config_id,
            "render_run_dir": self.render_run_dir,
            "command_log": self.command_log,
            "stdout_log": self.stdout_log,
            "stderr_log": self.stderr_log,
        }


def _text(value: Any, label: str) -> str:
    result = str(value).strip() if value is not None else ""
    if not result:
        raise ValueError(f"{label} must not be empty")
    return result


def _positive_number(value: Any, label: str) -> float:
    result = _number(value, label)
    if result <= 0:
        raise ValueError(f"{label} must be positive")
    return result


def _nonnegative(value: Any, label: str) -> float:
    result = _number(value, label)
    if result < 0:
        raise ValueError(f"{label} must not be negative")
    return result


def _number(value: Any, label: str) -> float:
    if isinstance(value, bool) or value is None:
        raise ValueError(f"{label} must be numeric")
    try:
        result = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{label} must be numeric") from exc
    if not math.isfinite(result):
        raise ValueError(f"{label} must be finite")
    return result


def _positive_int(value: Any, label: str) -> int:
    result = _bounded_int(value, label, 1, 2**31 - 1)
    return result


def _bounded_int(value: Any, label: str, minimum: int, maximum: int) -> int:
    if isinstance(value, bool):
        raise ValueError(f"{label} must be an integer")
    try:
        result = int(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{label} must be an integer") from exc
    if not minimum <= result <= maximum:
        raise ValueError(f"{label} must be between {minimum} and {maximum}")
    return result


def _sha256(value: Any, label: str) -> str:
    result = _text(value, label).casefold()
    if len(result) != 64 or any(char not in "0123456789abcdef" for char in result):
        raise ValueError(f"{label} must be a SHA-256 hex digest")
    return result
