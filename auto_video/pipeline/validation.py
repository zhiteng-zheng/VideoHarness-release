from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Callable, Mapping

from jsonschema import Draft202012Validator

from auto_video.audio_intelligence.beat_audio_mapping import validate_beat_audio_map
from auto_video.audio_intelligence.transcript_schema import Transcript
from auto_video.editing_agent.schemas import EditingDecisionDocument
from auto_video.multi_source.schema import MultiSourceManifest
from auto_video.multi_source.autonomous.schema import (
    AgentRunManifest,
    AutonomousEditRequest,
    EvidenceCapacityRepairHistory,
    GlobalStoryPlan,
    PlanningCriticReport,
    SourceEvidencePack,
    UnifiedScript,
)
from auto_video.multi_source.retrieval_schema import (
    MultiSourceRetrievalQuery,
    MultiSourceRetrievalResult,
)
from auto_video.multi_source.editing.assignment_schema import (
    MultiSourceAssignmentPlan,
    MultiSourceTimeline,
)
from auto_video.multi_source.editing.media_schema import (
    MultiSourceFinalMediaArtifact,
    MultiSourceQCReport,
)
from auto_video.multi_source.editing.routing_schema import (
    BeatCandidatePoolSet,
    BeatSourceRoutingPlan,
)
from auto_video.multi_source.real_production.project_schema import RealMultiSourceProjectSpec
from auto_video.multi_source.real_production.production_schema import ProductionBeatCandidatePoolSet
from auto_video.multi_source.real_production.semantic_qc import MultiSourceSemanticQCReport
from auto_video.shot_intelligence.broll_schema import (
    BrollCandidateDocument,
    BrollRequestDocument,
)
from auto_video.shot_intelligence.critic_schema import CriticReport
from auto_video.shot_intelligence.edit_schema import EditDecisionDocument, EditSequenceDocument
from auto_video.shot_intelligence.narrative_schema import NarrativeBeatDocument
from auto_video.shot_intelligence.render_schema import RenderArtifact
from auto_video.shot_intelligence.semantic_candidate_ranker import (
    SEMANTIC_RETRIEVAL_SCHEMA_VERSION,
    validate_semantic_ranking_artifact,
)
from auto_video.shot_intelligence.repair_schema import RepairPlan
from auto_video.shot_intelligence.schema import ShotCatalog
from auto_video.shot_intelligence.timeline_schema import Timeline
from auto_video.source_identity import SourceRegistry

from .artifact_manifest import ArtifactManifest
from .pipeline_state import PipelineState, fingerprint as canonical_fingerprint


ROOT = Path(__file__).resolve().parents[1]
PIPELINE_ROOT = Path(__file__).resolve().parent

SCHEMAS: dict[str, Path] = {
    "transcript": ROOT / "audio_intelligence" / "transcript.schema.json",
    "source_registry": ROOT / "source_identity" / "source_registry.schema.json",
    "multi_source_manifest": ROOT / "multi_source" / "multi_source_manifest.schema.json",
    "multi_source_retrieval_query": ROOT
    / "multi_source"
    / "multi_source_retrieval_query.schema.json",
    "multi_source_retrieval_result": ROOT
    / "multi_source"
    / "multi_source_retrieval_result.schema.json",
    "beat_source_routing": ROOT / "multi_source" / "editing" / "beat_source_routing.schema.json",
    "beat_candidate_pools": ROOT / "multi_source" / "editing" / "beat_candidate_pools.schema.json",
    "multi_source_assignment": ROOT / "multi_source" / "editing" / "multi_source_assignment.schema.json",
    "multi_source_timeline": ROOT / "multi_source" / "editing" / "multi_source_timeline.schema.json",
    "multi_source_final_media_artifact": ROOT / "multi_source" / "editing" / "multi_source_final_media_artifact.schema.json",
    "multi_source_production_manifest": ROOT / "multi_source" / "editing" / "multi_source_production_manifest.schema.json",
    "multi_source_qc_report": ROOT / "multi_source" / "editing" / "multi_source_qc_report.schema.json",
    "real_multi_source_project": ROOT / "multi_source" / "real_production" / "real_multi_source_project.schema.json",
    "production_candidate_pools": ROOT / "multi_source" / "real_production" / "production_candidate_pools.schema.json",
    "multi_source_semantic_qc": ROOT / "multi_source" / "real_production" / "multi_source_semantic_qc.schema.json",
    "autonomous_request": ROOT / "multi_source" / "autonomous" / "autonomous_request.schema.json",
    "source_evidence_pack": ROOT / "multi_source" / "autonomous" / "source_evidence_pack.schema.json",
    "global_story_plan": ROOT / "multi_source" / "autonomous" / "global_story_plan.schema.json",
    "unified_script": ROOT / "multi_source" / "autonomous" / "unified_script.schema.json",
    "planning_critic": ROOT / "multi_source" / "autonomous" / "planning_critic.schema.json",
    "agent_run_manifest": ROOT / "multi_source" / "autonomous" / "agent_run_manifest.schema.json",
    "evidence_capacity_repair": ROOT / "multi_source" / "autonomous" / "evidence_capacity_repair.schema.json",
    "beat_audio_map": ROOT / "audio_intelligence" / "beat_audio_map.schema.json",
    "shot_catalog": ROOT / "shot_intelligence" / "shot_catalog.schema.json",
    "narrative_beats": ROOT / "shot_intelligence" / "narrative_beats.schema.json",
    "broll_requests": ROOT / "shot_intelligence" / "broll_requests.schema.json",
    "broll_candidates": ROOT / "shot_intelligence" / "broll_candidates.schema.json",
    "planner_decisions": ROOT / "shot_intelligence" / "edit_decisions.schema.json",
    "executable_decisions": ROOT / "shot_intelligence" / "edit_decisions.schema.json",
    "edit_sequence": ROOT / "shot_intelligence" / "edit_sequence.schema.json",
    "timeline": ROOT / "shot_intelligence" / "timeline.schema.json",
    "critic_report": ROOT / "shot_intelligence" / "critic_report.schema.json",
    "repair_plan": ROOT / "shot_intelligence" / "repair_plan.schema.json",
    "iteration_report": ROOT / "shot_intelligence" / "iteration_report.schema.json",
    "editing_decisions": ROOT / "editing_agent" / "schemas" / "editing_decision.schema.json",
    "speech_visual_alignment": ROOT / "audio_intelligence" / "speech_visual_alignment.schema.json",
    "render_artifact": ROOT / "shot_intelligence" / "render_artifact.schema.json",
    "pipeline_state": PIPELINE_ROOT / "pipeline_state.schema.json",
    "artifact_manifest": PIPELINE_ROOT / "artifact_manifest.schema.json",
    "final_evaluation": PIPELINE_ROOT / "final_evaluation.schema.json",
}

RUNTIME_VALIDATORS: dict[str, Callable[[Any], Any]] = {
    "transcript": Transcript.from_dict,
    "source_registry": SourceRegistry.from_dict,
    "multi_source_manifest": MultiSourceManifest.from_dict,
    "multi_source_retrieval_query": MultiSourceRetrievalQuery.from_dict,
    "multi_source_retrieval_result": MultiSourceRetrievalResult.from_dict,
    "beat_source_routing": BeatSourceRoutingPlan.from_dict,
    "beat_candidate_pools": BeatCandidatePoolSet.from_dict,
    "multi_source_assignment": MultiSourceAssignmentPlan.from_dict,
    "multi_source_timeline": MultiSourceTimeline.from_dict,
    "multi_source_final_media_artifact": MultiSourceFinalMediaArtifact.from_dict,
    "multi_source_qc_report": MultiSourceQCReport.from_dict,
    "real_multi_source_project": RealMultiSourceProjectSpec.from_dict,
    "production_candidate_pools": ProductionBeatCandidatePoolSet.from_dict,
    "multi_source_semantic_qc": MultiSourceSemanticQCReport.from_dict,
    "autonomous_request": AutonomousEditRequest.from_dict,
    "source_evidence_pack": SourceEvidencePack.from_dict,
    "global_story_plan": GlobalStoryPlan.from_dict,
    "unified_script": UnifiedScript.from_dict,
    "planning_critic": PlanningCriticReport.from_dict,
    "agent_run_manifest": AgentRunManifest.from_dict,
    "evidence_capacity_repair": EvidenceCapacityRepairHistory.from_dict,
    "shot_catalog": ShotCatalog.from_dict,
    "beat_audio_map": validate_beat_audio_map,
    "narrative_beats": NarrativeBeatDocument.from_dict,
    "broll_requests": BrollRequestDocument.from_dict,
    "broll_candidates": BrollCandidateDocument.from_dict,
    "planner_decisions": EditDecisionDocument.from_dict,
    "executable_decisions": EditDecisionDocument.from_dict,
    "edit_sequence": EditSequenceDocument.from_dict,
    "timeline": Timeline.from_dict,
    "critic_report": CriticReport.from_dict,
    "repair_plan": RepairPlan.from_dict,
    "editing_decisions": EditingDecisionDocument.from_dict,
    "render_artifact": RenderArtifact.from_dict,
    "pipeline_state": PipelineState.from_dict,
    "artifact_manifest": ArtifactManifest.from_dict,
}


def validate_json_artifact(kind: str, payload: Any) -> dict[str, Any]:
    if not isinstance(payload, Mapping):
        raise ValueError(f"{kind} artifact must contain a JSON object")
    schema_path = SCHEMAS.get(kind)
    if schema_path is not None:
        schema = json.loads(schema_path.read_text(encoding="utf-8"))
        Draft202012Validator(schema).validate(payload)
    runtime = RUNTIME_VALIDATORS.get(kind)
    if runtime is not None:
        runtime(payload)
    _validate_custom(kind, payload)
    return {
        "is_valid": True,
        "kind": kind,
        "validator": validator_name(kind),
    }


def validate_json_file(kind: str, path: Path) -> dict[str, Any]:
    payload = json.loads(path.expanduser().resolve().read_text(encoding="utf-8-sig"))
    return validate_json_artifact(kind, payload)


def validator_name(kind: str) -> str:
    parts = []
    if kind in SCHEMAS:
        parts.append(f"jsonschema:{SCHEMAS[kind].name}")
    if kind in RUNTIME_VALIDATORS:
        parts.append(f"runtime:{RUNTIME_VALIDATORS[kind].__qualname__}")
    if not parts:
        parts.append(f"runtime:phase5a-{kind}-contract")
    return "+".join(parts)


def _validate_custom(kind: str, payload: Mapping[str, Any]) -> None:
    if kind == "multi_source_production_manifest":
        identity = {key: value for key, value in payload.items() if key != "fingerprint"}
        if payload.get("fingerprint") != canonical_fingerprint(identity):
            raise ValueError("multi-source production manifest fingerprint mismatch")
    elif kind == "candidate_shots":
        if payload.get("schema_version") == SEMANTIC_RETRIEVAL_SCHEMA_VERSION:
            validate_semantic_ranking_artifact(payload)
            return
        rows = payload.get("beats")
        if not isinstance(rows, list) or not rows:
            raise ValueError("candidate shots require non-empty beats")
        for row in rows:
            if not isinstance(row, Mapping) or not isinstance(row.get("candidates"), list):
                raise ValueError("candidate shot beat requires candidates")
    elif kind == "alignment_plan":
        rows = payload.get("alignments")
        if not isinstance(rows, list) or not rows:
            raise ValueError("alignment plan requires alignments")
        if any(not isinstance(row, Mapping) or not row.get("selected_shot") for row in rows):
            raise ValueError("every alignment must select a shot")
        if payload.get("schema_version") == SEMANTIC_RETRIEVAL_SCHEMA_VERSION:
            for row in rows:
                selected = row.get("selected_shots")
                baseline = bool(row.get("source_aligned_baseline")) or str(
                    row.get("option_kind") or ""
                ) == "source_aligned_original"
                if (
                    not isinstance(selected, list)
                    or not selected
                    or (len(selected) > 3 and not baseline)
                ):
                    raise ValueError(
                        "semantic alignment exceeds the allowed component count"
                    )
                ids = [
                    str(item.get("shot_id") or "")
                    for item in selected
                    if isinstance(item, Mapping)
                ]
                if (
                    len(ids) != len(selected)
                    or len(ids) != len(set(ids))
                    or not all(ids)
                ):
                    raise ValueError("semantic alignment selected_shots are invalid")
                primary_asset = str(
                    selected[0].get("asset_id") or selected[0].get("shot_id") or ""
                )
                if primary_asset != str(row.get("selected_shot") or ""):
                    raise ValueError("semantic alignment primary asset is invalid")
                if baseline and any(
                    item.get("support_mode") != "source_aligned_original"
                    or item.get("direct_visual_evidence") is not False
                    for item in selected
                    if isinstance(item, Mapping)
                ):
                    raise ValueError("source-aligned baseline semantics are invalid")
                required = float(row.get("required_duration") or 0.0)
                covered = sum(float(item.get("allocated_duration") or 0.0) for item in selected)
                if required <= 0 or covered + 1e-3 < required:
                    raise ValueError("semantic alignment compound duration is incomplete")
    elif kind in {"render_preflight", "render_validation"}:
        if not isinstance(payload.get("is_valid"), bool):
            raise ValueError(f"{kind} requires is_valid")
    elif kind == "acquisition_manifest":
        required = {"schema_version", "provider", "source_catalog", "network_calls", "acquisition_count"}
        if not required.issubset(payload):
            raise ValueError("acquisition manifest fields are incomplete")
    elif kind == "agent_state":
        if not payload.get("state_version") or not isinstance(payload.get("tool_history"), list):
            raise ValueError("editing agent state contract is incomplete")
    elif kind == "final_evaluation":
        metrics = payload.get("metrics")
        if not isinstance(metrics, Mapping) or not isinstance(metrics.get("render_success"), bool):
            raise ValueError("final evaluation requires technical metrics")
