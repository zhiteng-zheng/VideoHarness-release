from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Mapping


@dataclass(frozen=True)
class FinalMediaArtifact:
    timeline_id: str
    audio_timeline_id: str
    transcript_id: str
    output_path: str
    duration: float
    width: int
    height: int
    fps: float
    video_codec: str
    audio_codec: str
    sample_rate: int
    channels: int
    file_size: int
    sha256: str
    rendered_at: str
    video_proxy_path: str
    audio_manifest_path: str
    subtitle_ass_path: str
    subtitle_srt_path: str
    subtitle_backend: str
    subtitle_filter_path: str
    command_log: str
    warnings: tuple[str, ...] = ()
    schema_version: str = "1.0.0"

    @classmethod
    def from_dict(cls, data: Any) -> "FinalMediaArtifact":
        if not isinstance(data, Mapping):
            raise ValueError("final media artifact must be an object")
        warnings = data.get("warnings")
        if not isinstance(warnings, list) or not all(isinstance(item, str) for item in warnings):
            raise ValueError("final media warnings must be strings")
        result = cls(
            schema_version=str(data.get("schema_version") or ""),
            timeline_id=_text(data.get("timeline_id"), "timeline_id"),
            audio_timeline_id=_text(data.get("audio_timeline_id"), "audio_timeline_id"),
            transcript_id=_text(data.get("transcript_id"), "transcript_id"),
            output_path=_text(data.get("output_path"), "output_path"),
            duration=float(data.get("duration") or 0),
            width=int(data.get("width") or 0),
            height=int(data.get("height") or 0),
            fps=float(data.get("fps") or 0),
            video_codec=_text(data.get("video_codec"), "video_codec"),
            audio_codec=_text(data.get("audio_codec"), "audio_codec"),
            sample_rate=int(data.get("sample_rate") or 0),
            channels=int(data.get("channels") or 0),
            file_size=int(data.get("file_size") or 0),
            sha256=_text(data.get("sha256"), "sha256"),
            rendered_at=_text(data.get("rendered_at"), "rendered_at"),
            video_proxy_path=_text(data.get("video_proxy_path"), "video_proxy_path"),
            audio_manifest_path=_text(data.get("audio_manifest_path"), "audio_manifest_path"),
            subtitle_ass_path=_text(data.get("subtitle_ass_path"), "subtitle_ass_path"),
            subtitle_srt_path=_text(data.get("subtitle_srt_path"), "subtitle_srt_path"),
            subtitle_backend=_text(data.get("subtitle_backend"), "subtitle_backend"),
            subtitle_filter_path=_text(data.get("subtitle_filter_path"), "subtitle_filter_path"),
            command_log=_text(data.get("command_log"), "command_log"),
            warnings=tuple(warnings),
        )
        result.validate()
        return result

    def validate(self) -> None:
        if self.schema_version != "1.0.0" or self.duration <= 0:
            raise ValueError("final media artifact identity or duration is invalid")
        if self.width <= 0 or self.height <= 0 or self.fps <= 0:
            raise ValueError("final media dimensions/fps are invalid")
        if self.video_codec != "h264" or self.audio_codec != "aac":
            raise ValueError("final media must contain H.264 video and AAC audio")
        if self.subtitle_backend not in {"ass", "drawtext"}:
            raise ValueError("final media subtitle backend is unsupported")
        if self.sample_rate <= 0 or self.channels not in {1, 2} or self.file_size <= 0:
            raise ValueError("final media audio/file properties are invalid")
        if len(self.sha256) != 64 or any(char not in "0123456789abcdef" for char in self.sha256):
            raise ValueError("final media SHA-256 is invalid")

    def to_dict(self) -> dict[str, Any]:
        data = self.__dict__.copy()
        data["warnings"] = list(self.warnings)
        return data


def _text(value: Any, label: str) -> str:
    result = str(value).strip() if value is not None else ""
    if not result:
        raise ValueError(f"{label} must not be empty")
    return result
