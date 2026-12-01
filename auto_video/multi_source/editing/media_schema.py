from __future__ import annotations

from dataclasses import dataclass
from types import MappingProxyType
from typing import Any, Mapping

from auto_video.source_identity import validate_source_id
from auto_video.source_identity.ids import validate_local_id
from auto_video.source_identity.paths import normalize_portable_source_path

from .common import fingerprint, integer, number, require_fields, sha256, strict_mapping, text


MULTI_SOURCE_FINAL_MEDIA_VERSION = "1.0.0"
MULTI_SOURCE_QC_VERSION = "1.0.0"
LEGACY_QC_MEDIA_FIELDS = {
    "narration_duration", "audio_video_duration_delta", "subtitle_cue_count",
    "subtitle_timing_error_count", "missing_audio_segment_count", "video_codec",
    "audio_codec", "decode_success", "subtitle_backend", "artifact_integrity",
    "source_audio_mapped",
}
CADENCE_QC_MEDIA_FIELDS = {
    "cadence_audit_applied", "frame_timestamp_count", "expected_frame_count",
    "frame_count_delta", "non_monotonic_frame_timestamp_count",
    "cadence_interval_error_count", "expected_frame_rate", "observed_frame_rate",
    "observed_frame_rate_delta", "minimum_frame_interval", "maximum_frame_interval",
    "duplicate_frame_count", "duplicate_frame_ratio", "freeze_event_count",
    "freeze_seconds", "freeze_ratio", "longest_freeze", "cadence_gate_passed",
    "cadence_gate_failures",
}
SOURCE_AWARE_CADENCE_QC_MEDIA_FIELDS = {
    "source_cadence_baseline_applied", "source_cadence_baseline_complete",
    "source_cadence_unknown_source_ids", "expected_cfr_duplicate_frame_count",
    "expected_cfr_duplicate_frame_ratio", "excess_duplicate_frame_count",
    "excess_duplicate_frame_ratio", "normalized_excess_duplicate_ratio",
}
QC_SECTION_FIELDS = {
    "source_usage": {
        "planned_source_ids", "actually_used_source_ids", "unique_source_count",
        "clip_count_by_source", "duration_by_source", "percentage_by_source",
    },
    "routing_compliance": {
        "exclusive_route_violation_count", "forbidden_source_violation_count",
        "missing_beat_assignment_count", "candidate_outside_route_count",
    },
    "identity": {
        "qualified_shot_resolution_failure_count",
        "assignment_candidate_identity_mismatch_count",
        "timeline_source_path_mismatch_count", "source_interval_out_of_range_count",
    },
    "duplicate_use": {
        "repeated_exact_source_interval_count", "overlapping_source_interval_count",
        "qualified_shot_reuse",
    },
    "timeline": {
        "total_duration", "gap_count", "overlap_count", "beat_count",
        "covered_beat_count", "assignment_coverage_missing_count",
        "source_transition_count",
    },
    "media": (
        LEGACY_QC_MEDIA_FIELDS
        | CADENCE_QC_MEDIA_FIELDS
        | SOURCE_AWARE_CADENCE_QC_MEDIA_FIELDS
    ),
}


@dataclass(frozen=True)
class FFmpegInputSource:
    source_id: str
    input_index: int
    source_path: str

    def __post_init__(self) -> None:
        object.__setattr__(self, "source_id", validate_source_id(self.source_id))
        object.__setattr__(self, "input_index", integer(self.input_index, "input_index"))
        object.__setattr__(self, "source_path", normalize_portable_source_path(self.source_path))

    @classmethod
    def from_dict(cls, data: Any) -> "FFmpegInputSource":
        row = strict_mapping(data, "FFmpeg input source")
        require_fields(row, required={"source_id", "input_index", "source_path"}, label="FFmpeg input source")
        return cls(**row)

    def to_dict(self) -> dict[str, Any]:
        return {"source_id": self.source_id, "input_index": self.input_index, "source_path": self.source_path}


@dataclass(frozen=True)
class MultiSourceFinalMediaArtifact:
    project_id: str
    timeline_fingerprint: str
    narration_sha256: str
    render_config_fingerprint: str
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
    subtitle_ass_path: str
    subtitle_srt_path: str
    subtitle_backend: str
    input_sources: tuple[FFmpegInputSource, ...]
    command_log: str
    decode_success: bool
    schema_version: str = MULTI_SOURCE_FINAL_MEDIA_VERSION

    def __post_init__(self) -> None:
        if self.schema_version != MULTI_SOURCE_FINAL_MEDIA_VERSION:
            raise ValueError("unsupported multi-source final media schema_version")
        object.__setattr__(self, "project_id", validate_local_id(self.project_id, label="project_id"))
        object.__setattr__(self, "timeline_fingerprint", sha256(self.timeline_fingerprint, "timeline_fingerprint"))
        object.__setattr__(self, "narration_sha256", sha256(self.narration_sha256, "narration_sha256"))
        object.__setattr__(self, "render_config_fingerprint", sha256(self.render_config_fingerprint, "render_config_fingerprint"))
        object.__setattr__(self, "output_path", normalize_portable_source_path(self.output_path))
        object.__setattr__(self, "subtitle_ass_path", normalize_portable_source_path(self.subtitle_ass_path))
        object.__setattr__(self, "subtitle_srt_path", normalize_portable_source_path(self.subtitle_srt_path))
        object.__setattr__(self, "command_log", normalize_portable_source_path(self.command_log))
        duration = number(self.duration, "final duration", minimum=0.0)
        fps = number(self.fps, "final fps", minimum=0.0)
        if duration <= 0 or fps <= 0:
            raise ValueError("final duration and fps must be positive")
        for name in ("width", "height", "sample_rate", "channels", "file_size"):
            object.__setattr__(self, name, integer(getattr(self, name), name, minimum=1))
        if text(self.video_codec, "video_codec") != "h264" or text(self.audio_codec, "audio_codec") != "aac":
            raise ValueError("multi-source final media must be H.264/AAC")
        if self.subtitle_backend not in {"ass", "drawtext"}:
            raise ValueError("unsupported subtitle backend")
        if not isinstance(self.decode_success, bool):
            raise ValueError("decode_success must be boolean")
        sources = tuple(self.input_sources)
        if not sources or not all(isinstance(item, FFmpegInputSource) for item in sources):
            raise ValueError("final media artifact requires at least one FFmpeg input source")
        if [item.input_index for item in sources] != list(range(len(sources))):
            raise ValueError("FFmpeg input indexes must be deterministic and contiguous")
        if [item.source_id for item in sources] != sorted(item.source_id for item in sources):
            raise ValueError("FFmpeg input sources must be sorted by source_id")
        if len({item.source_id for item in sources}) != len(sources):
            raise ValueError("final media input source IDs must be unique")
        object.__setattr__(self, "duration", duration)
        object.__setattr__(self, "fps", fps)
        object.__setattr__(self, "sha256", sha256(self.sha256, "final media sha256"))
        object.__setattr__(self, "input_sources", sources)

    @classmethod
    def from_dict(cls, data: Any) -> "MultiSourceFinalMediaArtifact":
        row = strict_mapping(data, "multi-source final media artifact")
        require_fields(row, required={
            "schema_version", "project_id", "timeline_fingerprint", "narration_sha256", "render_config_fingerprint",
            "output_path", "duration", "width", "height", "fps", "video_codec", "audio_codec",
            "sample_rate", "channels", "file_size", "sha256", "subtitle_ass_path",
            "subtitle_srt_path", "subtitle_backend", "input_sources", "command_log",
            "decode_success", "fingerprint",
        }, label="multi-source final media artifact")
        sources = row["input_sources"]
        if not isinstance(sources, list):
            raise ValueError("final media input_sources must be an array")
        result = cls(
            **{key: value for key, value in row.items() if key not in {"input_sources", "fingerprint"}},
            input_sources=tuple(FFmpegInputSource.from_dict(item) for item in sources),
        )
        if sha256(row["fingerprint"], "final media artifact fingerprint") != result.fingerprint:
            raise ValueError("multi-source final media artifact fingerprint mismatch")
        return result

    @property
    def fingerprint(self) -> str:
        return fingerprint(self._payload())

    def to_dict(self) -> dict[str, Any]:
        payload = self._payload()
        payload["fingerprint"] = self.fingerprint
        return payload

    def _payload(self) -> dict[str, Any]:
        return {
            "schema_version": self.schema_version, "project_id": self.project_id,
            "timeline_fingerprint": self.timeline_fingerprint, "narration_sha256": self.narration_sha256,
            "render_config_fingerprint": self.render_config_fingerprint,
            "output_path": self.output_path, "duration": self.duration, "width": self.width,
            "height": self.height, "fps": self.fps, "video_codec": self.video_codec,
            "audio_codec": self.audio_codec, "sample_rate": self.sample_rate, "channels": self.channels,
            "file_size": self.file_size, "sha256": self.sha256,
            "subtitle_ass_path": self.subtitle_ass_path, "subtitle_srt_path": self.subtitle_srt_path,
            "subtitle_backend": self.subtitle_backend,
            "input_sources": [item.to_dict() for item in self.input_sources],
            "command_log": self.command_log, "decode_success": self.decode_success,
        }


@dataclass(frozen=True)
class MultiSourceQCReport:
    project_id: str
    timeline_fingerprint: str
    final_media_fingerprint: str
    source_usage: Mapping[str, Any]
    routing_compliance: Mapping[str, Any]
    identity: Mapping[str, Any]
    duplicate_use: Mapping[str, Any]
    timeline: Mapping[str, Any]
    media: Mapping[str, Any]
    gate_passed: bool
    gate_failures: tuple[str, ...]
    schema_version: str = MULTI_SOURCE_QC_VERSION

    def __post_init__(self) -> None:
        if self.schema_version != MULTI_SOURCE_QC_VERSION:
            raise ValueError("unsupported multi-source QC schema_version")
        object.__setattr__(self, "project_id", validate_local_id(self.project_id, label="project_id"))
        object.__setattr__(self, "timeline_fingerprint", sha256(self.timeline_fingerprint, "timeline_fingerprint"))
        object.__setattr__(self, "final_media_fingerprint", sha256(self.final_media_fingerprint, "final_media_fingerprint"))
        for name in ("source_usage", "routing_compliance", "identity", "duplicate_use", "timeline", "media"):
            value = getattr(self, name)
            if not isinstance(value, Mapping):
                raise ValueError(f"QC {name} must be an object")
            required_fields = (
                LEGACY_QC_MEDIA_FIELDS if name == "media" else QC_SECTION_FIELDS[name]
            )
            missing = sorted(required_fields - set(value))
            unknown = sorted(set(value) - QC_SECTION_FIELDS[name])
            if missing or unknown:
                raise ValueError(f"QC {name} fields mismatch; missing={missing}, unknown={unknown}")
            if name == "media":
                cadence_fields = set(value) & CADENCE_QC_MEDIA_FIELDS
                if cadence_fields and cadence_fields != CADENCE_QC_MEDIA_FIELDS:
                    absent = sorted(CADENCE_QC_MEDIA_FIELDS - cadence_fields)
                    raise ValueError(
                        "QC media cadence fields must be all present or all absent; "
                        f"missing={absent}"
                    )
                if cadence_fields:
                    if value["cadence_audit_applied"] is not True:
                        raise ValueError("QC media cadence audit must be explicitly applied")
                    cadence_failures = value["cadence_gate_failures"]
                    if not isinstance(cadence_failures, list) or not all(
                        isinstance(item, str) and item for item in cadence_failures
                    ):
                        raise ValueError("QC media cadence_gate_failures must be an array of strings")
                    if bool(value["cadence_gate_passed"]) == bool(cadence_failures):
                        raise ValueError("QC media cadence gate status and failures are inconsistent")
                source_aware_fields = set(value) & SOURCE_AWARE_CADENCE_QC_MEDIA_FIELDS
                if source_aware_fields and source_aware_fields != SOURCE_AWARE_CADENCE_QC_MEDIA_FIELDS:
                    absent = sorted(SOURCE_AWARE_CADENCE_QC_MEDIA_FIELDS - source_aware_fields)
                    raise ValueError(
                        "QC media source-aware cadence fields must be all present or all absent; "
                        f"missing={absent}"
                    )
                if source_aware_fields:
                    if not cadence_fields:
                        raise ValueError(
                            "QC media source-aware cadence extension requires cadence audit"
                        )
                    if value["source_cadence_baseline_applied"] is not True:
                        raise ValueError(
                            "QC media source cadence baseline must be explicitly applied"
                        )
            object.__setattr__(self, name, MappingProxyType(dict(value)))
        if not isinstance(self.gate_passed, bool):
            raise ValueError("QC gate_passed must be boolean")
        failures = tuple(self.gate_failures)
        if not all(isinstance(item, str) and item for item in failures):
            raise ValueError("QC gate_failures must be non-empty strings")
        if self.gate_passed == bool(failures):
            raise ValueError("QC gate status and failures are inconsistent")
        object.__setattr__(self, "gate_failures", failures)

    @classmethod
    def from_dict(cls, data: Any) -> "MultiSourceQCReport":
        row = strict_mapping(data, "multi-source QC report")
        require_fields(row, required={
            "schema_version", "project_id", "timeline_fingerprint", "final_media_fingerprint",
            "source_usage", "routing_compliance", "identity", "duplicate_use", "timeline",
            "media", "gate_passed", "gate_failures", "fingerprint",
        }, label="multi-source QC report")
        failures = row["gate_failures"]
        if not isinstance(failures, list):
            raise ValueError("QC gate_failures must be an array")
        result = cls(
            **{key: value for key, value in row.items() if key not in {"gate_failures", "fingerprint"}},
            gate_failures=tuple(failures),
        )
        if sha256(row["fingerprint"], "QC fingerprint") != result.fingerprint:
            raise ValueError("multi-source QC fingerprint mismatch")
        return result

    @property
    def fingerprint(self) -> str:
        return fingerprint(self._payload())

    def to_dict(self) -> dict[str, Any]:
        payload = self._payload()
        payload["fingerprint"] = self.fingerprint
        return payload

    def _payload(self) -> dict[str, Any]:
        return {
            "schema_version": self.schema_version, "project_id": self.project_id,
            "timeline_fingerprint": self.timeline_fingerprint,
            "final_media_fingerprint": self.final_media_fingerprint,
            "source_usage": dict(self.source_usage), "routing_compliance": dict(self.routing_compliance),
            "identity": dict(self.identity), "duplicate_use": dict(self.duplicate_use),
            "timeline": dict(self.timeline), "media": dict(self.media),
            "gate_passed": self.gate_passed, "gate_failures": list(self.gate_failures),
        }
