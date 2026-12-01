from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any, Mapping, Sequence


PIPELINE_STATE_VERSION = "2.2.0"
LEGACY_PIPELINE_STATE_VERSIONS = frozenset({"1.0.0", "2.0.0", "2.1.0"})
CONFIG_CHANGE_REUSABLE_STAGES = frozenset(
    {
        "input",
        "asr",
        "shot_intelligence",
        "narrative_beats",
        "beat_audio_mapping",
    }
)
STAGE_STATUSES = frozenset({"pending", "running", "completed", "failed", "skipped"})


@dataclass(frozen=True)
class StageState:
    name: str
    status: str
    input_fingerprint: str
    outputs: tuple[str, ...] = ()
    validation: dict[str, Any] | None = None
    error: str | None = None

    def validate(self) -> None:
        if not self.name or self.status not in STAGE_STATUSES:
            raise ValueError("invalid pipeline stage identity or status")
        if len(self.input_fingerprint) != 64:
            raise ValueError("stage input_fingerprint must be SHA-256")
        if self.status in {"completed", "skipped"} and not self.outputs:
            raise ValueError("completed pipeline stage requires outputs")
        if self.status == "failed" and not self.error:
            raise ValueError("failed pipeline stage requires error")
        if self.status != "failed" and self.error is not None:
            raise ValueError("only failed pipeline stages may contain error")

    @classmethod
    def from_dict(cls, data: Any) -> "StageState":
        if not isinstance(data, Mapping):
            raise ValueError("pipeline stage must be an object")
        allowed = {"name", "status", "input_fingerprint", "outputs", "validation", "error"}
        if set(data) - allowed:
            raise ValueError("pipeline stage contains unsupported fields")
        outputs = data.get("outputs", [])
        validation = data.get("validation")
        if not isinstance(outputs, list) or not all(isinstance(item, str) for item in outputs):
            raise ValueError("pipeline stage outputs must be strings")
        if validation is not None and not isinstance(validation, Mapping):
            raise ValueError("pipeline stage validation must be an object")
        result = cls(
            name=str(data.get("name") or "").strip(),
            status=str(data.get("status") or "").strip(),
            input_fingerprint=str(data.get("input_fingerprint") or "").strip(),
            outputs=tuple(outputs),
            validation=dict(validation) if validation is not None else None,
            error=str(data["error"]).strip() if data.get("error") is not None else None,
        )
        result.validate()
        return result

    def to_dict(self) -> dict[str, Any]:
        data: dict[str, Any] = {
            "name": self.name,
            "status": self.status,
            "input_fingerprint": self.input_fingerprint,
            "outputs": list(self.outputs),
            "validation": self.validation,
        }
        if self.error is not None:
            data["error"] = self.error
        return data


@dataclass(frozen=True)
class PipelineState:
    pipeline_id: str
    source_video: str
    source_sha256: str
    config_fingerprint: str
    stages: tuple[StageState, ...] = ()
    status: str = "running"
    schema_version: str = PIPELINE_STATE_VERSION

    @classmethod
    def create(cls, source_video: Path, source_sha256: str, config: Mapping[str, Any]) -> "PipelineState":
        identity = {"source_sha256": source_sha256, "config": _json_clone(config)}
        digest = fingerprint(identity)
        state = cls(
            pipeline_id=f"pipeline_{digest[:16]}",
            source_video=str(source_video.expanduser().resolve()),
            source_sha256=source_sha256,
            config_fingerprint=fingerprint(config),
        )
        state.validate()
        return state

    def validate(self) -> None:
        if self.schema_version != PIPELINE_STATE_VERSION:
            raise ValueError("unsupported pipeline state schema_version")
        if not self.pipeline_id.startswith("pipeline_") or not self.source_video:
            raise ValueError("pipeline state identity must not be empty")
        for digest in (self.source_sha256, self.config_fingerprint):
            if len(digest) != 64:
                raise ValueError("pipeline state hashes must be SHA-256")
        if self.status not in {"running", "completed", "failed", "blocked", "stopped"}:
            raise ValueError("unsupported pipeline status")
        names = [stage.name for stage in self.stages]
        if len(names) != len(set(names)):
            raise ValueError("pipeline stage names must be unique")
        for stage in self.stages:
            stage.validate()

    def update_stage(self, stage: StageState) -> "PipelineState":
        stage.validate()
        rows = [item for item in self.stages if item.name != stage.name]
        rows.append(stage)
        result = replace(self, stages=tuple(rows))
        result.validate()
        return result

    def finish(
        self, *, success: bool | None = None, status: str | None = None
    ) -> "PipelineState":
        if (success is None) == (status is None):
            raise ValueError("pipeline finish requires exactly one of success or status")
        final_status = ("completed" if success else "failed") if status is None else status
        if final_status not in {"completed", "failed", "blocked", "stopped"}:
            raise ValueError("invalid final pipeline status")
        result = replace(self, status=final_status)
        result.validate()
        return result

    def rebase_for_config_change(
        self,
        expected: "PipelineState",
        *,
        reusable_stage_names: Sequence[str] = tuple(CONFIG_CHANGE_REUSABLE_STAGES),
    ) -> "PipelineState":
        """Adopt new semantics while retaining only independently compatible evidence."""
        if self.source_sha256 != expected.source_sha256:
            raise ValueError("config-change resume requires the same source content")
        allowed = {str(name) for name in reusable_stage_names}
        result = replace(
            self,
            schema_version=PIPELINE_STATE_VERSION,
            pipeline_id=expected.pipeline_id,
            source_video=expected.source_video,
            config_fingerprint=expected.config_fingerprint,
            stages=tuple(stage for stage in self.stages if stage.name in allowed),
            status="running",
        )
        result.validate()
        return result

    def stage(self, name: str) -> StageState | None:
        return next((stage for stage in self.stages if stage.name == name), None)

    @classmethod
    def from_dict(
        cls, data: Any, *, allow_legacy: bool = False
    ) -> "PipelineState":
        if not isinstance(data, Mapping):
            raise ValueError("pipeline state must be an object")
        stages = data.get("stages")
        if not isinstance(stages, list):
            raise ValueError("pipeline state requires stages")
        raw_version = str(data.get("schema_version") or "")
        if raw_version != PIPELINE_STATE_VERSION:
            if not (allow_legacy and raw_version in LEGACY_PIPELINE_STATE_VERSIONS):
                raise ValueError(
                    "unsupported pipeline state schema_version; legacy states require "
                    "explicit config-change resume"
                )
        result = cls(
            schema_version=PIPELINE_STATE_VERSION,
            pipeline_id=str(data.get("pipeline_id") or ""),
            source_video=str(data.get("source_video") or ""),
            source_sha256=str(data.get("source_sha256") or ""),
            config_fingerprint=str(data.get("config_fingerprint") or ""),
            stages=tuple(StageState.from_dict(item) for item in stages),
            status=str(data.get("status") or ""),
        )
        result.validate()
        return result

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": self.schema_version,
            "pipeline_id": self.pipeline_id,
            "source_video": self.source_video,
            "source_sha256": self.source_sha256,
            "config_fingerprint": self.config_fingerprint,
            "status": self.status,
            "stages": [stage.to_dict() for stage in self.stages],
        }


def fingerprint(value: Any) -> str:
    payload = json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def _json_clone(value: Any) -> Any:
    return json.loads(json.dumps(value, ensure_ascii=False))
