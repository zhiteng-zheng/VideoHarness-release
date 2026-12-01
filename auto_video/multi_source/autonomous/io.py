from __future__ import annotations

from pathlib import Path
from typing import Any, Callable, TypeVar

from jsonschema import Draft202012Validator

from auto_video.multi_source.editing.common import load_json, write_json_atomic

from .schema import (
    AgentRunManifest,
    AutonomousEditRequest,
    EvidenceCapacityRepairHistory,
    GlobalStoryPlan,
    PlanningCriticReport,
    SourceEvidencePack,
    UnifiedScript,
)


T = TypeVar("T")
ROOT = Path(__file__).resolve().parent
SCHEMAS: dict[type[Any], Path] = {
    AutonomousEditRequest: ROOT / "autonomous_request.schema.json",
    SourceEvidencePack: ROOT / "source_evidence_pack.schema.json",
    GlobalStoryPlan: ROOT / "global_story_plan.schema.json",
    UnifiedScript: ROOT / "unified_script.schema.json",
    PlanningCriticReport: ROOT / "planning_critic.schema.json",
    AgentRunManifest: ROOT / "agent_run_manifest.schema.json",
    EvidenceCapacityRepairHistory: ROOT / "evidence_capacity_repair.schema.json",
}


def load_autonomous_artifact(path: Path | str, artifact_type: type[T]) -> T:
    if artifact_type not in SCHEMAS:
        raise ValueError(f"unsupported autonomous artifact type: {artifact_type.__name__}")
    loader = getattr(artifact_type, "from_dict", None)
    if not callable(loader):
        raise ValueError("autonomous artifact type lacks from_dict()")
    payload = load_json(path)
    _validate(payload, SCHEMAS[artifact_type], artifact_type.__name__)
    return loader(payload)


def write_autonomous_artifact(path: Path | str, artifact: Any) -> Path:
    artifact_type = type(artifact)
    if artifact_type not in SCHEMAS:
        raise ValueError(f"unsupported autonomous artifact type: {artifact_type.__name__}")
    serializer: Callable[[], Any] | None = getattr(artifact, "to_dict", None)
    if not callable(serializer):
        raise ValueError("autonomous artifact lacks to_dict()")
    payload = serializer()
    _validate(payload, SCHEMAS[artifact_type], artifact_type.__name__)
    return write_json_atomic(path, payload)


def _validate(payload: Any, schema_path: Path, label: str) -> None:
    schema = load_json(schema_path)
    errors = sorted(
        Draft202012Validator(schema).iter_errors(payload),
        key=lambda error: tuple(str(item) for item in error.absolute_path),
    )
    if errors:
        location = ".".join(str(item) for item in errors[0].absolute_path) or "<root>"
        raise ValueError(
            f"{label} schema validation failed at {location}: {errors[0].message}"
        )
