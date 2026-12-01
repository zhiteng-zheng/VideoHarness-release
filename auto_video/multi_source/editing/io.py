from __future__ import annotations

from pathlib import Path
from typing import Any, Callable, TypeVar

from jsonschema import Draft202012Validator

from .assignment_schema import MultiSourceAssignmentPlan, MultiSourceTimeline
from .common import load_json, write_json_atomic
from .media_schema import MultiSourceFinalMediaArtifact, MultiSourceQCReport
from .routing_schema import BeatCandidatePoolSet, BeatSourceRoutingPlan


T = TypeVar("T")
ROOT = Path(__file__).resolve().parent
SCHEMAS = {
    BeatSourceRoutingPlan: ROOT / "beat_source_routing.schema.json",
    BeatCandidatePoolSet: ROOT / "beat_candidate_pools.schema.json",
    MultiSourceAssignmentPlan: ROOT / "multi_source_assignment.schema.json",
    MultiSourceTimeline: ROOT / "multi_source_timeline.schema.json",
    MultiSourceFinalMediaArtifact: ROOT / "multi_source_final_media_artifact.schema.json",
    MultiSourceQCReport: ROOT / "multi_source_qc_report.schema.json",
}


def _load(path: Path | str, loader: Callable[[Any], T], artifact_type: type[T]) -> T:
    payload = load_json(path)
    _validate_schema(payload, SCHEMAS[artifact_type], artifact_type.__name__)
    return loader(payload)


def load_beat_source_routing_plan(path: Path | str) -> BeatSourceRoutingPlan:
    return _load(path, BeatSourceRoutingPlan.from_dict, BeatSourceRoutingPlan)


def load_beat_candidate_pool_set(path: Path | str) -> BeatCandidatePoolSet:
    return _load(path, BeatCandidatePoolSet.from_dict, BeatCandidatePoolSet)


def load_multi_source_assignment_plan(path: Path | str) -> MultiSourceAssignmentPlan:
    return _load(path, MultiSourceAssignmentPlan.from_dict, MultiSourceAssignmentPlan)


def load_multi_source_timeline(path: Path | str) -> MultiSourceTimeline:
    return _load(path, MultiSourceTimeline.from_dict, MultiSourceTimeline)


def load_multi_source_final_media_artifact(path: Path | str) -> MultiSourceFinalMediaArtifact:
    return _load(path, MultiSourceFinalMediaArtifact.from_dict, MultiSourceFinalMediaArtifact)


def load_multi_source_qc_report(path: Path | str) -> MultiSourceQCReport:
    return _load(path, MultiSourceQCReport.from_dict, MultiSourceQCReport)


def write_artifact(path: Path | str, artifact: Any) -> Path:
    if not callable(getattr(artifact, "to_dict", None)):
        raise ValueError("editing artifact must provide strict to_dict()")
    artifact_type = type(artifact)
    if artifact_type not in SCHEMAS:
        raise ValueError(f"unsupported editing artifact type: {artifact_type.__name__}")
    payload = artifact.to_dict()
    _validate_schema(payload, SCHEMAS[artifact_type], artifact_type.__name__)
    return write_json_atomic(path, payload)


def _validate_schema(payload: Any, schema_path: Path, label: str) -> None:
    schema = load_json(schema_path)
    errors = sorted(
        Draft202012Validator(schema).iter_errors(payload),
        key=lambda error: tuple(str(item) for item in error.absolute_path),
    )
    if errors:
        location = ".".join(str(item) for item in errors[0].absolute_path) or "<root>"
        raise ValueError(f"{label} schema validation failed at {location}: {errors[0].message}")
