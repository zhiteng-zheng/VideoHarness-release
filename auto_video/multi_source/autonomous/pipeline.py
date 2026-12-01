from __future__ import annotations

import hashlib
import json
import math
import os
import re
import shutil
import stat
import time
import warnings
from dataclasses import dataclass, replace
from datetime import datetime, timedelta, timezone
from difflib import SequenceMatcher
from pathlib import Path
from typing import Any, Mapping, Sequence

from jsonschema import Draft202012Validator
from jsonschema.exceptions import ValidationError

from auto_video.audio_intelligence.narration_timing import (
    align_narration_with_project_funasr,
    align_english_narration_with_project_whisper,
    load_validated_narration_beat_durations,
    narration_beat_timing_reusable,
    project_narration_timing_to_visual_beats,
)
from auto_video.multi_source import MultiSourceCorpus
from auto_video.multi_source.editing.assignment import (
    allocate_external_narration_beat_durations,
)
from auto_video.multi_source.editing.background_music import (
    acquire_youtube_background_music,
)
from auto_video.multi_source.editing.common import fingerprint, load_json, write_json_atomic
from auto_video.multi_source.editing.io import (
    load_multi_source_assignment_plan,
    load_multi_source_final_media_artifact,
    load_multi_source_qc_report,
    load_multi_source_timeline,
)
from auto_video.multi_source.editing.media import (
    build_narration_aware_multi_source_subtitles,
)
from auto_video.multi_source.editing.music_timing import (
    MUSIC_CUT_ALIGNMENT_POLICY_VERSION,
    MUSIC_CUT_ALIGNMENT_SCHEMA_VERSION,
    MUSIC_TIMING_ANALYZER_VERSION,
    MUSIC_TIMING_SCHEMA_VERSION,
    MusicCutAlignmentConfig,
    MusicTimingAnalyzerConfig,
    load_valid_music_cut_alignment,
    music_alignment_invariants,
    music_cut_alignment_input_fingerprint,
    music_timing_input_fingerprint,
)
from auto_video.multi_source.editing.section_transitions import (
    SectionTransitionResolutionError,
)
from auto_video.multi_source.editing.slow_motion import (
    SLOW_MOTION_PLAN_SCHEMA_VERSION,
    SLOW_MOTION_POLICY_VERSION,
    SLOW_MOTION_RENDER_POLICY_VERSION,
    validate_slow_motion_plan_for_render,
)
from auto_video.multi_source.editing.routing_schema import (
    BeatSourceRoute,
    BeatSourceRoutingPlan,
    narrative_beats_fingerprint,
)
from auto_video.multi_source.io import load_multi_source_corpus
from auto_video.multi_source.real_production.ingestion import RealSourceIngestor
from auto_video.multi_source.real_production.assignment import (
    ProductionAssignmentCapacityError,
    ProductionAssignmentPolicy,
    RequiredSourceUnassignableError,
    build_production_assignment_plan,
    build_production_evidence_capacity_report,
    normalize_required_source_ids,
    validate_required_source_assignment,
    validate_unique_qualified_shot_assignment,
)
from auto_video.multi_source.real_production.behavior import (
    DEFAULT_PRODUCTION_VISUAL_PROFILE,
    OPTIMIZED_VISUAL_V1,
    validate_production_visual_profile,
)
from auto_video.multi_source.real_production.io import (
    load_production_candidate_pools,
    load_semantic_qc,
    materialize_production_candidate_pools_alias,
    write_production_candidate_pools,
)
from auto_video.multi_source.real_production.pipeline import (
    _load_spoken_subtitle_beats,
    ASSIGNMENT_SELECTION_POLICY_VERSION,
    build_music_alignment_context,
    build_real_multi_source_project,
    inspect_real_multi_source_project,
    refresh_real_multi_source_qc,
    render_real_multi_source_project,
    validate_real_production_build_state_policy,
)
from auto_video.multi_source.real_production.project import (
    load_real_project_spec,
    write_real_project_spec,
)
from auto_video.multi_source.real_production.project_schema import (
    MAX_REAL_TARGET_DURATION,
    MIN_REAL_TARGET_DURATION,
    RealMultiSourceProjectSpec,
    RealSourceInput,
)
from auto_video.multi_source.real_production.retrieval import (
    ProductionMultiSourceCandidateRetriever,
    prior_pool_contract_matches_current_beat,
    project_production_pools_for_assignment,
)
from auto_video.model_inference.openai_compatible import (
    OpenAICompatibleStructuredBackend,
)
from auto_video.model_inference.batch_cache import structured_backend_cache_identity
from auto_video.model_inference.model_failover import (
    DEFAULT_SOL_MAX_CONCURRENT_REQUESTS,
    MAX_SOL_MAX_CONCURRENT_REQUESTS,
    SharedPhysicalRequestLimiter,
)
from auto_video.narration_authority.authority import (
    NARRATION_DURATION_TOLERANCE_RATIO,
    build_canonical_binding,
    requires_writer_owned_full_document_rewrite,
    text_sha256 as canonical_text_sha256,
    validate_canonical_binding,
    validate_narration_lineage,
    validate_audience_ready,
)
from auto_video.pipeline.production_config import ProductionBackendBundle
from auto_video.shot_intelligence.narrative_schema import (
    NarrativeBeat,
    NarrativeBeatDocument,
    resolve_exact_text_contextual_reclassification,
    validate_exact_text_contextual_semantic_eligibility,
)
from auto_video.shot_intelligence.render_tools import sha256_file
from auto_video.shot_intelligence.scene_detection import probe_video
from auto_video.shot_intelligence.render_schema import RenderConfig
from auto_video.shot_intelligence.semantic_candidate_ranker import (
    SemanticCandidateRanker,
    SemanticCandidateRankerConfig,
)
from auto_video.source_identity import parse_namespaced_id
from auto_video.web_search.schema import YouTubeAcquisitionConfig

from .providers import (
    ADAPTIVE_PROGRESS_RESUME_IDENTITY_VERSION,
    ADAPTIVE_PROGRESS_SCHEMA_VERSION,
    ADAPTIVE_SCRIPT_REVISION_PROMPT_VERSION,
    ADAPTIVE_EVIDENCE_CHUNK_PROMPT_VERSION,
    ADAPTIVE_VISUAL_IDENTITY_PROJECTION_VERSION,
    AUTONOMOUS_PLANNER_VERSION,
    BACKGROUND_MUSIC_POLICY_VERSION,
    AutonomousPlanningProvider,
    CAPACITY_PATCH_PROMPT_VERSION,
    LOCKED_SOURCE_ROUTE_INVENTORY_VERSION,
    MissingVisualSourceRoute,
    MATERIAL_FEEDBACK_DECISION_POLICY_VERSION,
    MINIMAX_NARRATION_DELIVERY_POLICY_VERSION,
    SECTION_TRANSITION_CARDS_POLICY_VERSION,
    MIN_READABLE_CAPACITY_PATCH_UNITS,
    NarrationTTSProvider,
    SOURCE_ANALYSIS_BUDGET_POLICY_VERSION,
    SOURCE_ANALYSIS_MAX_SHOTS,
    SOURCE_ANALYSIS_MIN_SHOTS,
    autonomous_plan_response_schema,
    background_music_direction_response_schema,
    adaptive_progress_attempt_input_fingerprint,
    is_machine_checkable_atomic_visual_rebind_decision,
    atomic_visual_rebind_feedback_row,
    is_machine_checkable_semantic_rebind_decision,
    provider_fingerprint,
    section_transition_cards_response_schema,
    validate_section_transition_visual_bindings,
)
from .io import load_autonomous_artifact, write_autonomous_artifact
from .narrative_logic import audit_narrative_logic, narrative_logic_issues
from .pipeline_audit import record_stage_finished, record_stage_started
from .spoken_style import (
    SPOKEN_STYLE_POLICY_VERSION,
    audit_spoken_style,
    spoken_style_issues,
)
from .schema import (
    AgentRunManifest,
    AutonomousEditRequest,
    AutonomousSourceRequest,
    EvidenceCapacityRepairHistory,
    GlobalStoryPlan,
    PlanningCriticReport,
    SourceEvidencePack,
    UnifiedScript,
    narration_beat_text_matches,
)


AGENT_ORCHESTRATION_VERSION = (
    "autonomous-multi-source-agent-v3-canonical-exact-beat-spacing"
)
from auto_video.shot_intelligence.visual_decomposition import (
    VISUAL_DECOMPOSITION_VERSION,
    VisualDecompositionResult,
    decompose_visual_beats,
)
MAX_PLANNING_ATTEMPTS = 3
PLANNING_PROVIDER_RECOVERY_DELAYS_SECONDS = (30.0,)
AUTONOMOUS_UNIQUE_QUALIFIED_SHOT_REQUIRED = True
DOWNLOAD_READY_SOURCE_ANALYSIS_POLICY_VERSION = "download-ready-source-analysis-v1"
EDIT_SOURCE_TRANSACTION_LOOKAHEAD_MULTIPLIER = 2
MAX_EDIT_SOURCE_TRANSACTION_WORKERS = 32


def _edit_source_transaction_workers(sol_request_limit: int) -> int:
    """Keep ready edit work queued behind the physical Sol limiter.

    A source transaction alternates between HTTP requests, cache reads, local
    aggregation, and phase boundaries.  Limiting coordination threads to the
    physical HTTP capacity leaves request slots idle whenever several sources
    cross those local boundaries together.  A bounded lookahead keeps another
    source ready without increasing the authoritative physical-request limit.
    """

    limit = int(sol_request_limit)
    if not 1 <= limit <= MAX_SOL_MAX_CONCURRENT_REQUESTS:
        raise ValueError("Sol request limit is outside the supported range")
    return min(
        MAX_EDIT_SOURCE_TRANSACTION_WORKERS,
        limit * EDIT_SOURCE_TRANSACTION_LOOKAHEAD_MULTIPLIER,
    )


def _autonomous_assignment_policy() -> ProductionAssignmentPolicy:
    """Return the explicit assignment contract for fresh and resumed edits."""

    return ProductionAssignmentPolicy(
        unique_qualified_shot_required=(
            AUTONOMOUS_UNIQUE_QUALIFIED_SHOT_REQUIRED
        )
    )

PLANNING_CRITIC_HISTORY_SCHEMA_VERSION = "1.2.0-narration-authority"
# v1 journals may contain lexical/cadence findings that were hard failures
# under an older spoken-style policy.  Do not feed those stale advisory rows
# into a newer planner as rewrite instructions.
PLANNING_CRITIC_ISSUE_ROUTING_POLICY_VERSION = (
    "typed-planning-critic-routing-v6-no-pause-span-advisory"
)
PLANNING_ROUTING_CONTRACT_SCHEMA_VERSION = "1.0.0"
PLANNING_ROUTING_CONTRACT_POLICY_VERSION = (
    "visual-route-citation-separation-v2-locked-route-identity"
)
_PLANNING_ROUTING_CONTRACT_COMPONENT_VERSION_FIELDS = frozenset(
    {
        "adaptive_evidence_prompt_version",
        "source_visual_identity_projection_version",
        "locked_source_route_inventory_version",
    }
)
ROUTING_CONTRACT_MIGRATION_POLICY_VERSION = (
    "routing-contract-only-locked-narration-v1"
)


def _adaptive_progress_resume_identity(
    request: AutonomousEditRequest,
    corpus: MultiSourceCorpus,
    evidence: Sequence[SourceEvidencePack],
    planning_provider: AutonomousPlanningProvider,
    overrides: Mapping[str, Any],
    *,
    effective_required_source_ids: Sequence[str],
) -> dict[str, Any]:
    """Bind outer adaptive-attempt resume to every stable planning input."""

    provider_identity = dict(planning_provider.identity())
    backend = getattr(planning_provider, "backend", None)
    input_identity = {
        "request_fingerprint": request.fingerprint,
        "corpus_fingerprint": corpus.fingerprint,
        "source_evidence": [
            {
                "source_id": value.source_id,
                "fingerprint": value.fingerprint,
            }
            for value in evidence
        ],
        "reference_script_sha256": hashlib.sha256(
            str(overrides.get("reference_script_text") or "").encode("utf-8")
        ).hexdigest(),
        "script_anchor_claims": list(request.script_anchor_claims),
        "script_adaptation_authority": (
            dict(overrides["script_adaptation_authority"])
            if isinstance(overrides.get("script_adaptation_authority"), Mapping)
            else None
        ),
        "reference_beats": (
            [dict(value) for value in overrides["reference_beats"]]
            if isinstance(overrides.get("reference_beats"), list)
            else None
        ),
        "effective_required_source_ids": list(effective_required_source_ids),
    }
    identity: dict[str, Any] = {
        "schema_version": "1.0.0",
        "policy_version": ADAPTIVE_PROGRESS_RESUME_IDENTITY_VERSION,
        "planner_version": str(provider_identity.get("version") or ""),
        "planner_provider_fingerprint": provider_fingerprint(
            planning_provider
        ),
        "structured_backend": (
            structured_backend_cache_identity(backend)
            if backend is not None
            else None
        ),
        "prompt_versions": {
            "adaptive_script_revision": (
                ADAPTIVE_SCRIPT_REVISION_PROMPT_VERSION
            ),
            "adaptive_evidence_chunk": (
                ADAPTIVE_EVIDENCE_CHUNK_PROMPT_VERSION
            ),
            "spoken_style": SPOKEN_STYLE_POLICY_VERSION,
        },
        "input_fingerprint": fingerprint(input_identity),
    }
    identity["fingerprint"] = fingerprint(identity)
    return identity


def _archive_stale_adaptive_progress(
    checkpoint_dir: Path,
    progress: Mapping[str, Any],
    *,
    reason: str,
) -> None:
    """Preserve a rejected progress pointer before its safe atomic replacement."""

    stale_fingerprint = fingerprint(dict(progress))
    archive = {
        "schema_version": "1.0.0",
        "reason": reason,
        "stale_progress_fingerprint": stale_fingerprint,
        "stale_progress": dict(progress),
    }
    archive["fingerprint"] = fingerprint(archive)
    path = checkpoint_dir / (
        f"adaptive_progress.stale_{stale_fingerprint[:16]}.json"
    )
    if not path.is_file():
        write_json_atomic(path, archive)


@dataclass(frozen=True)
class _RoutingContractMigrationState:
    story: GlobalStoryPlan
    script: UnifiedScript
    beats: NarrativeBeatDocument
    routing: BeatSourceRoutingPlan
    critic: PlanningCriticReport
    existing_narration: bool


@dataclass(frozen=True)
class _FailedRunResumeCandidate:
    """Immutable view of one archived failed-generation checkpoint."""

    archive: Path
    failed_manifest: AgentRunManifest
    artifacts: Mapping[str, Path]
    artifact_hashes: Mapping[str, str]
    checkpoint_fingerprint: str | None
    archived_at: str | None


@dataclass(frozen=True)
class _ValidatedFailedRunResume:
    """A failed plan proven safe to publish over the rollback baseline."""

    candidate: _FailedRunResumeCandidate
    story: GlobalStoryPlan
    script: UnifiedScript
    beats: NarrativeBeatDocument
    routing: BeatSourceRoutingPlan
    critic: PlanningCriticReport
    contract_routing_fingerprint: str | None
    plan_artifacts: tuple[str, ...]
    synthesis_artifacts: tuple[str, ...]

_PLANNING_NARRATION_ISSUE_PREFIXES = (
    "adaptive_script_anchor_missing",
    "capacity_duration_calibration_invalid",
    "estimated_narration_duration_out_of_policy",
    "insufficient_clip_sized_beats",
    "logical_source_id_leaked_into_narration",
    "narration_",
    "narrative_",
    "script_override_not_preserved",
    "spoken_",
    "unified_script_and_beats_differ",
)
_PLANNING_EVIDENCE_ROUTING_ISSUE_PREFIXES = (
    "beat_without_evidence",
    "bounded_script_adaptation_changed_visual_support_outside_scope",
    "chapter_unknown_evidence_count",
    "evidence_outside_hard_route_count",
    "global_plan_",
    "initial_plan_uses_shot_evidence_reference_count",
    "route_capacity_preflight_",
    "unknown_evidence_reference_count",
)


def _planning_retry_target_beat_ids(issues: Sequence[str]) -> tuple[str, ...]:
    """Extract the exact beat scope named by routing/metadata feedback.

    Route-capacity findings deliberately carry their component beat IDs in the
    critic issue.  Keeping this parser at the executor boundary prevents a
    routing-only retry from silently expanding back to every narration beat.
    """

    return tuple(
        dict.fromkeys(
            match.group(0)
            for issue in issues
            for match in re.finditer(r"\bbeat_[A-Za-z0-9_-]+\b", str(issue))
        )
    )


def _planning_issue_code(issue: str) -> str:
    value = str(issue).strip()
    code, separator, remainder = value.partition(":")
    code = code.strip()
    if (
        separator
        and code in {"ValueError", "RuntimeError"}
        and remainder.strip().startswith(
            "bounded_script_adaptation_changed_visual_support_outside_scope:"
        )
    ):
        return remainder.strip().partition(":")[0].strip()
    return code


def _planning_routing_contract_payload(
    *,
    request_fingerprint: str,
    corpus_fingerprint: str,
    story_plan_fingerprint: str,
    beats_fingerprint: str,
    routing_fingerprint: str,
) -> dict[str, Any]:
    """Bind reusable plan artifacts to citation/visual-route semantics.

    This contract is intentionally independent of provider identity and the
    frozen resume runtime profile.  Prompt/validator policy upgrades invalidate
    only planning reuse, so accepted narration can still be carried forward and
    rerouted under the current contract.
    """

    payload = {
        "schema_version": PLANNING_ROUTING_CONTRACT_SCHEMA_VERSION,
        "policy_version": PLANNING_ROUTING_CONTRACT_POLICY_VERSION,
        "adaptive_evidence_prompt_version": (
            ADAPTIVE_EVIDENCE_CHUNK_PROMPT_VERSION
        ),
        "source_visual_identity_projection_version": (
            ADAPTIVE_VISUAL_IDENTITY_PROJECTION_VERSION
        ),
        "locked_source_route_inventory_version": (
            LOCKED_SOURCE_ROUTE_INVENTORY_VERSION
        ),
        "request_fingerprint": request_fingerprint,
        "corpus_fingerprint": corpus_fingerprint,
        "story_plan_fingerprint": story_plan_fingerprint,
        "beats_fingerprint": beats_fingerprint,
        "routing_fingerprint": routing_fingerprint,
        "allowed_source_ids_authority": "hard_visual_retrieval_only",
        "external_citation_expands_visual_route": False,
        "visual_only_empty_evidence_requires_shot_vlm": True,
    }
    payload["fingerprint"] = fingerprint(payload)
    return payload


def _write_planning_routing_contract(
    path: Path,
    *,
    request_fingerprint: str,
    corpus_fingerprint: str,
    story_plan_fingerprint: str,
    beats_fingerprint: str,
    routing_fingerprint: str,
) -> None:
    write_json_atomic(
        path,
        _planning_routing_contract_payload(
            request_fingerprint=request_fingerprint,
            corpus_fingerprint=corpus_fingerprint,
            story_plan_fingerprint=story_plan_fingerprint,
            beats_fingerprint=beats_fingerprint,
            routing_fingerprint=routing_fingerprint,
        ),
    )


def _planning_routing_contract_matches(
    path: Path,
    *,
    request_fingerprint: str,
    corpus_fingerprint: str,
    story_plan_fingerprint: str,
    beats_fingerprint: str,
    routing_fingerprint: str,
) -> bool:
    if not path.is_file():
        return False
    try:
        actual = load_json(path)
    except (OSError, TypeError, ValueError):
        return False
    if not isinstance(actual, Mapping):
        return False
    expected = _planning_routing_contract_payload(
        request_fingerprint=request_fingerprint,
        corpus_fingerprint=corpus_fingerprint,
        story_plan_fingerprint=story_plan_fingerprint,
        beats_fingerprint=beats_fingerprint,
        routing_fingerprint=routing_fingerprint,
    )
    return dict(actual) == expected


def _legacy_planning_routing_contract_is_bound(
    path: Path,
    *,
    request_fingerprint: str,
    corpus_fingerprint: str,
    story_plan_fingerprint: str,
    beats_fingerprint: str,
    routing_fingerprint: str,
) -> bool:
    """Accept only a structurally intact older policy bound to these artifacts."""

    if not path.is_file():
        return True
    try:
        actual = load_json(path)
    except (OSError, TypeError, ValueError):
        return False
    if not isinstance(actual, Mapping):
        return False
    declared = actual.get("fingerprint")
    if not isinstance(declared, str) or declared != fingerprint(
        {key: value for key, value in actual.items() if key != "fingerprint"}
    ):
        return False
    required_bindings = {
        "request_fingerprint": request_fingerprint,
        "corpus_fingerprint": corpus_fingerprint,
        "story_plan_fingerprint": story_plan_fingerprint,
        "beats_fingerprint": beats_fingerprint,
        "routing_fingerprint": routing_fingerprint,
    }
    if any(actual.get(key) != value for key, value in required_bindings.items()):
        return False
    expected_legacy = {
        "schema_version": "1.0.0",
        "policy_version": "visual-route-citation-separation-v1",
        "adaptive_evidence_prompt_version": (
            ADAPTIVE_EVIDENCE_CHUNK_PROMPT_VERSION
        ),
        "source_visual_identity_projection_version": (
            ADAPTIVE_VISUAL_IDENTITY_PROJECTION_VERSION
        ),
        **required_bindings,
        "allowed_source_ids_authority": "hard_visual_retrieval_only",
        "external_citation_expands_visual_route": False,
        "visual_only_empty_evidence_requires_shot_vlm": True,
    }
    expected_legacy["fingerprint"] = fingerprint(expected_legacy)
    return dict(actual) == expected_legacy


def _planning_routing_contract_bound_route(
    path: Path,
    *,
    request_fingerprint: str,
    corpus_fingerprint: str,
    story_plan_fingerprint: str,
    beats_fingerprint: str,
) -> str | None:
    """Return the route fingerprint bound by an intact known contract."""

    if not path.is_file():
        return None
    try:
        actual = load_json(path)
    except (OSError, TypeError, ValueError):
        return None
    if not isinstance(actual, Mapping):
        return None
    route_fingerprint = actual.get("routing_fingerprint")
    if not isinstance(route_fingerprint, str):
        return None
    policy = actual.get("policy_version")
    if policy == PLANNING_ROUTING_CONTRACT_POLICY_VERSION:
        expected = _planning_routing_contract_payload(
            request_fingerprint=request_fingerprint,
            corpus_fingerprint=corpus_fingerprint,
            story_plan_fingerprint=story_plan_fingerprint,
            beats_fingerprint=beats_fingerprint,
            routing_fingerprint=route_fingerprint,
        )
        if dict(actual) == expected:
            return route_fingerprint

        # The v2 policy deliberately separates immutable route/authority
        # semantics from the component versions that produced the route.  A
        # prompt or projection upgrade must therefore enter the locked-
        # narration routing-only migration path instead of forcing a complete
        # plan rewrite.  Accept only a self-consistent contract with the exact
        # known v2 envelope; unknown fields or any changed core binding remain
        # fail-closed.
        declared = actual.get("fingerprint")
        if not isinstance(declared, str) or declared != fingerprint(
            {key: value for key, value in actual.items() if key != "fingerprint"}
        ):
            return None
        if set(actual) != set(expected):
            return None
        for key, value in expected.items():
            if key == "fingerprint" or (
                key in _PLANNING_ROUTING_CONTRACT_COMPONENT_VERSION_FIELDS
            ):
                continue
            if actual.get(key) != value:
                return None
        if any(
            not isinstance(actual.get(key), str)
            or not str(actual[key]).strip()
            for key in _PLANNING_ROUTING_CONTRACT_COMPONENT_VERSION_FIELDS
        ):
            return None
        return route_fingerprint
    if policy == "visual-route-citation-separation-v1" and (
        _legacy_planning_routing_contract_is_bound(
            path,
            request_fingerprint=request_fingerprint,
            corpus_fingerprint=corpus_fingerprint,
            story_plan_fingerprint=story_plan_fingerprint,
            beats_fingerprint=beats_fingerprint,
            routing_fingerprint=route_fingerprint,
        )
    ):
        return route_fingerprint
    return None


def _planning_routing_contract_accepts_current_route(
    contract_path: Path,
    recovery_audit_path: Path,
    *,
    request_fingerprint: str,
    corpus_fingerprint: str,
    story_plan_fingerprint: str,
    beats_fingerprint: str,
    current_routing_fingerprint: str,
) -> bool:
    """Accept an intact bound route or its fully audited local successor.

    Shot-level route recovery intentionally changes only retrieval eligibility;
    it does not rewrite narration or relax acceptance gates.  A later material
    addition may therefore reuse that recovered route, but only when the
    fingerprinted recovery audit proves a complete chain from the route bound by
    the planning contract to the route currently on disk.
    """

    bound_routing_fingerprint = _planning_routing_contract_bound_route(
        contract_path,
        request_fingerprint=request_fingerprint,
        corpus_fingerprint=corpus_fingerprint,
        story_plan_fingerprint=story_plan_fingerprint,
        beats_fingerprint=beats_fingerprint,
    )
    if bound_routing_fingerprint is None:
        return False
    # Reading a route binding and reusing a plan are intentionally different
    # authorities.  Known stale component versions may expose their bound route
    # to the locked-narration migration path, but direct plan reuse requires the
    # exact current contract.  This also preserves audited successor routes:
    # the current contract is checked against its original bound route before
    # the recovery chain is evaluated below.
    if not _planning_routing_contract_matches(
        contract_path,
        request_fingerprint=request_fingerprint,
        corpus_fingerprint=corpus_fingerprint,
        story_plan_fingerprint=story_plan_fingerprint,
        beats_fingerprint=beats_fingerprint,
        routing_fingerprint=bound_routing_fingerprint,
    ):
        return False
    if bound_routing_fingerprint == current_routing_fingerprint:
        return True
    if not recovery_audit_path.is_file():
        return False
    try:
        recovery_audit = load_json(recovery_audit_path)
    except (OSError, TypeError, ValueError):
        return False
    return isinstance(recovery_audit, Mapping) and (
        _audited_route_recovery_chain_connects(
            recovery_audit,
            bound_routing_fingerprint,
            current_routing_fingerprint,
        )
    )


def _classify_planning_critic_issues(
    issues: Sequence[str],
) -> dict[str, Any]:
    """Classify critic findings by the smallest safe retry authority.

    Narration and evidence routing are deliberately separate.  A routing-only
    failure does not authorize another narration rewrite, while a narration
    failure cannot be repaired by paying for the evidence classifier again.
    Unknown findings remain fail-closed as planning-contract issues.
    """

    rows: list[dict[str, str]] = []
    counts = {
        "narration": 0,
        "evidence_routing": 0,
        "planning_contract": 0,
    }
    for raw_issue in issues:
        issue = str(raw_issue).strip()
        if not issue:
            continue
        code = _planning_issue_code(issue)
        if code.startswith(_PLANNING_NARRATION_ISSUE_PREFIXES):
            category = "narration"
        elif (
            code.startswith(_PLANNING_EVIDENCE_ROUTING_ISSUE_PREFIXES)
            or code.endswith("_uses_unknown_sources")
            or code.endswith("_uses_no_sources")
            or code.endswith("_missing_required_sources")
        ):
            category = "evidence_routing"
        else:
            category = "planning_contract"
        counts[category] += 1
        rows.append({"issue": issue, "code": code, "category": category})

    populated = {key for key, value in counts.items() if value}
    if not rows:
        mode = "passed"
    elif populated == {"narration"}:
        mode = "narration_only"
    elif populated == {"evidence_routing"}:
        mode = "evidence_routing_only"
    elif populated == {"planning_contract"}:
        mode = "planning_contract_only"
    else:
        mode = "mixed"
    return {
        "policy_version": PLANNING_CRITIC_ISSUE_ROUTING_POLICY_VERSION,
        "mode": mode,
        "counts": counts,
        "issues": rows,
    }


def _planning_retry_action(
    classification: Mapping[str, Any],
    *,
    adaptive_reference_script: bool,
    capacity_repair: bool,
) -> str:
    """Return a fail-closed retry route without weakening critic gates."""

    mode = str(classification.get("mode") or "planning_contract_only")
    route_capacity_issue = any(
        str(value.get("code") or "").startswith("route_capacity_preflight_")
        for value in classification.get("issues", ())
        if isinstance(value, Mapping)
    )
    if (
        (adaptive_reference_script or route_capacity_issue)
        and mode == "evidence_routing_only"
    ):
        return "reroute_preserving_accepted_narration"
    if (
        adaptive_reference_script
        and not capacity_repair
        and mode == "narration_only"
    ):
        # The active narration-authority path keeps prose ownership in Writer.
        # A Planning Critic speakability failure is actionable Writer feedback,
        # not proof of an unrecoverable provider invariant. Regenerate the
        # bounded plan so Planning emits a new NarrationRevisionRequest and
        # Writer receives the exact failed spoken-style diagnostic.
        return "regenerate_complete_plan"
    return "regenerate_complete_plan"


def _planning_outer_exception_retry_action(
    current_retry_action: str | None,
    exc: Exception,
) -> str:
    """Route outer exceptions without spending retries on invariant failures."""

    message = str(exc).casefold()
    non_retryable_narration_invariants = (
        "canonical candidate is not audience-ready",
        "canonical narration validation failed: factuality, editorial_readiness",
        "opening compound repetition remains after writer/finalizer",
        "bounded_script_adaptation_reordered_protected_anchors",
    )
    if any(value in message for value in non_retryable_narration_invariants):
        # A second complete Planning pass cannot repair a deterministic gate or
        # an authority/scope contradiction safely. Stop at the first audited
        # failure so the owning policy can be fixed instead of burning the
        # remaining Writer and evidence-routing attempts.
        return "fail_closed_narration_preflight_invariant"

    classification = _classify_planning_critic_issues((str(exc),))
    if (
        current_retry_action == "reroute_preserving_accepted_narration"
        and classification.get("mode") == "evidence_routing_only"
    ):
        return "reroute_preserving_accepted_narration"
    return "regenerate_complete_plan"


def _merge_route_capacity_preflight_critic(
    critic: PlanningCriticReport,
    report: Mapping[str, Any],
) -> PlanningCriticReport:
    """Bind a validated capacity audit into the typed Planning Critic."""

    payload = dict(report)
    declared = payload.pop("fingerprint", None)
    if (
        report.get("policy_version") != ROUTE_CAPACITY_PREFLIGHT_POLICY_VERSION
        or not isinstance(declared, str)
        or declared != fingerprint(payload)
        or report.get("project_id") != critic.project_id
        or report.get("corpus_fingerprint") != critic.corpus_fingerprint
        or report.get("narrative_beats_fingerprint") != critic.beats_fingerprint
        or report.get("routing_plan_fingerprint") != critic.routing_fingerprint
    ):
        raise ValueError("route capacity preflight is incompatible with Planning Critic")
    raw_issues = report.get("critic_issues")
    if not isinstance(raw_issues, list) or not all(
        isinstance(value, str) and value.strip() for value in raw_issues
    ):
        raise ValueError("route capacity preflight critic issues are malformed")
    combined_issues = tuple(dict.fromkeys((*critic.issues, *raw_issues)))
    return PlanningCriticReport(
        project_id=critic.project_id,
        request_fingerprint=critic.request_fingerprint,
        corpus_fingerprint=critic.corpus_fingerprint,
        story_plan_fingerprint=critic.story_plan_fingerprint,
        beats_fingerprint=critic.beats_fingerprint,
        routing_fingerprint=critic.routing_fingerprint,
        attempt=critic.attempt,
        gate_passed=not combined_issues,
        issues=combined_issues,
        metrics={
            **dict(critic.metrics),
            "route_capacity_preflight": {
                "policy_version": ROUTE_CAPACITY_PREFLIGHT_POLICY_VERSION,
                "fingerprint": declared,
                "gate_passed": bool(report.get("gate_passed")),
                "infeasible_beat_ids": list(
                    report.get("infeasible_beat_ids", ())
                ),
                "narration_duration_floor": float(
                    report.get("narration_duration") or 0.0
                ),
            },
        },
        provider_mode=critic.provider_mode,
    )


_PLANNING_BEAT_TRANSPORT_FIELDS = frozenset(
    {
        "beat_id",
        "text",
        "type",
        "entities",
        "time_period",
        "visual_requirements",
        "visual_support_requirement",
        "importance",
        "routing_mode",
        "allowed_source_ids",
        "minimum_distinct_source_count",
        "forbidden_source_ids",
        "routing_rationale",
        "evidence_refs",
    }
)


def _planning_routing_retry_overrides(
    overrides: Mapping[str, Any],
    *,
    script: UnifiedScript,
    beats: NarrativeBeatDocument,
    baseline_plan_beats: Sequence[Mapping[str, Any]] | None = None,
    baseline_chapters: Sequence[Mapping[str, Any]] | None = None,
    affected_beat_ids: Sequence[str] | None = None,
) -> tuple[dict[str, Any], str]:
    """Freeze accepted narration and expose only evidence/routing authority."""

    canonical_text = "".join(value.text for value in beats.beats)
    if script.full_text != canonical_text:
        raise ValueError(
            "routing-only retry cannot freeze inconsistent script and beats"
        )
    serialized_rows = [value.to_dict() for value in beats.beats]
    narration_rows = [dict(value) for value in serialized_rows]
    # NarrativeBeatDocument also transports post-planning atomic visual fields.
    # A footage-only replan must not feed those child-visual fields back into the
    # strict narrative-plan schema; visual decomposition runs again only after
    # the narrative plan has been accepted.
    rows = [
        {
            key: value
            for key, value in row.items()
            if key in _PLANNING_BEAT_TRANSPORT_FIELDS
        }
        for row in serialized_rows
    ]
    known_ids = [str(value["beat_id"]) for value in rows]
    if baseline_plan_beats is not None:
        baseline_rows = [dict(value) for value in baseline_plan_beats]
        baseline_ids = [str(value.get("beat_id") or "") for value in baseline_rows]
        if baseline_ids != known_ids:
            raise ValueError(
                "routing-only retry baseline changed beat order or identity"
            )
        for row, baseline in zip(rows, baseline_rows):
            for field in (
                "type",
                "entities",
                "time_period",
                "visual_requirements",
                "visual_support_requirement",
                "importance",
                "routing_mode",
                "allowed_source_ids",
                "minimum_distinct_source_count",
                "forbidden_source_ids",
                "routing_rationale",
                "evidence_refs",
            ):
                if field not in baseline:
                    raise ValueError(
                        "routing-only retry baseline lacks route metadata: "
                        + str(row["beat_id"])
                    )
                row[field] = baseline[field]
    affected = (
        tuple(
            value
            for value in known_ids
            if value in {str(item) for item in affected_beat_ids}
        )
        if affected_beat_ids is not None
        else None
    )
    unknown_affected = sorted(
        {str(value) for value in (affected_beat_ids or ())}.difference(known_ids)
    )
    if unknown_affected:
        raise ValueError(
            "routing-only retry references unknown beats: "
            + ", ".join(unknown_affected)
        )
    accepted_chapters: list[dict[str, Any]] | None = None
    if baseline_chapters is not None:
        accepted_chapters = []
        for value in baseline_chapters:
            if not isinstance(value, Mapping):
                raise ValueError(
                    "routing-only retry baseline contains malformed chapters"
                )
            accepted_chapters.append(dict(value))
        if not accepted_chapters:
            raise ValueError("routing-only retry baseline chapters are empty")
    narration_fingerprint = fingerprint(
        {
            "full_text": script.full_text,
            "beats": narration_rows,
        }
    )
    return (
        {
            **dict(overrides),
            "script_text": script.full_text,
            # Disable the adaptive revision entry point for the retry.  The
            # locked-beat planner receives the accepted rows and critic feedback
            # and may change only evidence_refs and hard routes.
            "reference_script_text": None,
            "script_adaptation_authority": None,
            "reference_beats": None,
            "beats": rows,
            "beats_generated_from_script": True,
            "planning_retry_authority": {
                "policy_version": PLANNING_CRITIC_ISSUE_ROUTING_POLICY_VERSION,
                "mode": "evidence_routing_only",
                "accepted_narration_fingerprint": narration_fingerprint,
                "narration_rewrite_allowed": False,
                "affected_beat_ids": (
                    list(affected) if affected is not None else None
                ),
                "accepted_chapters": accepted_chapters,
            },
        },
        narration_fingerprint,
    )


def _updated_planning_issue_ledger(
    ledger: Sequence[Mapping[str, Any]],
    issues: Sequence[str],
    *,
    attempt: int,
    origin: str,
    classification: Mapping[str, Any] | None = None,
) -> list[dict[str, Any]]:
    """Accumulate root causes; later outer errors never replace critic findings."""

    rows = [dict(value) for value in ledger]
    classified = {
        str(value.get("issue") or ""): str(value.get("category") or "")
        for value in (
            classification.get("issues", ())
            if isinstance(classification, Mapping)
            else ()
        )
        if isinstance(value, Mapping)
    }
    for raw_issue in issues:
        issue = str(raw_issue).strip()
        if not issue:
            continue
        category = classified.get(issue) or (
            "execution" if origin == "exception" else "planning_contract"
        )
        existing = next(
            (value for value in rows if value.get("issue") == issue),
            None,
        )
        if existing is None:
            rows.append(
                {
                    "issue": issue,
                    "code": _planning_issue_code(issue),
                    "category": category,
                    "first_seen_attempt": attempt,
                    "last_seen_attempt": attempt,
                    "occurrences": 1,
                    "origins": [origin],
                }
            )
            continue
        existing["last_seen_attempt"] = attempt
        existing["occurrences"] = int(existing.get("occurrences") or 0) + 1
        origins = [str(value) for value in existing.get("origins", ())]
        if origin not in origins:
            origins.append(origin)
        existing["origins"] = origins
    return rows


def _upsert_planning_attempt_history(
    history: Sequence[Mapping[str, Any]],
    row: Mapping[str, Any],
) -> list[dict[str, Any]]:
    """Keep one durable record per bounded attempt across process restarts."""

    attempt = int(row.get("attempt") or 0)
    if attempt < 1:
        raise ValueError("planning history row requires a positive attempt")
    rows = [
        dict(value)
        for value in history
        if int(value.get("attempt") or 0) != attempt
    ]
    rows.append(dict(row))
    return sorted(rows, key=lambda value: int(value.get("attempt") or 0))


def _load_planning_critic_history_checkpoint(
    path: Path,
    *,
    project_id: str,
    request_fingerprint: str,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Load only the current typed journal; stale/legacy state is not guessed."""

    if not path.is_file():
        return [], []
    payload = load_json(path)
    if not isinstance(payload, Mapping):
        raise ValueError("planning critic history checkpoint must be an object")
    if (
        payload.get("schema_version")
        != PLANNING_CRITIC_HISTORY_SCHEMA_VERSION
        or payload.get("policy_version")
        != PLANNING_CRITIC_ISSUE_ROUTING_POLICY_VERSION
        or payload.get("planner_policy_version") != AUTONOMOUS_PLANNER_VERSION
        or payload.get("project_id") != project_id
        or payload.get("request_fingerprint") != request_fingerprint
    ):
        # Legacy journals and prior request generations are audit-only.  They
        # cannot seed this run, but they also must not make an otherwise valid
        # resume impossible after a policy upgrade or source append.
        return [], []
    if (
        payload.get("fingerprint")
        != fingerprint(
            {key: value for key, value in payload.items() if key != "fingerprint"}
        )
        or not isinstance(payload.get("attempts"), list)
        or not isinstance(payload.get("issue_ledger"), list)
    ):
        raise ValueError("planning critic history checkpoint is incompatible")
    attempts = [
        dict(value) for value in payload["attempts"] if isinstance(value, Mapping)
    ]
    ledger = [
        dict(value)
        for value in payload["issue_ledger"]
        if isinstance(value, Mapping)
    ]
    if len(attempts) != len(payload["attempts"]):
        raise ValueError("planning critic history attempts are malformed")
    if len(ledger) != len(payload["issue_ledger"]):
        raise ValueError("planning critic history issue ledger is malformed")
    return attempts, ledger


def _merge_planning_feedback(
    current: Sequence[str],
    additions: Sequence[str],
) -> list[str]:
    return list(
        dict.fromkeys(
            value
            for raw in (*current, *additions)
            if (value := str(raw).strip())
        )
    )

COMPLETED_RUN_TRANSACTION_POLICY_VERSION = "completed-run-rollback-v2"
COMPLETED_RUN_TRANSACTION_DIR = ".completed_run_transaction"
COMPLETED_RUN_TRANSACTION_RETIRED_PREFIX = (
    f"{COMPLETED_RUN_TRANSACTION_DIR}.retired."
)
FAILED_RUN_ARCHIVE_DIR = "failed_run_attempts"
FAILED_RUN_RESUME_CHECKPOINT_DIR = "resume_checkpoint"
FAILED_RUN_RESUME_POLICY_VERSION = "failed-run-plan-resume-v1"
FAILED_RUN_RESUME_MARKER = "failed_run_resume.json"

_FAILED_RUN_PLAN_REQUIRED_FILES = (
    "global_story_plan.json",
    "unified_script.json",
    "narrative_beats.json",
    "beat_source_routing.json",
    "visual_beats.json",
    "visual_beat_source_routing.json",
    "visual_decomposition_report.json",
    "planning_critic.json",
    "narration.txt",
)
_FAILED_RUN_ADAPTIVE_PLAN_REQUIRED_FILES = (
    "script_adaptation_scope.json",
    "planning_routing_contract.json",
)
_FAILED_RUN_PLAN_OPTIONAL_FILES = (
    "planning_critic_history.json",
    "supplemental_route_recovery.json",
)
_FAILED_RUN_SYNTHESIS_FILES = (
    "narration.wav",
    "narration_artifact.json",
)
_FAILED_RUN_SYNTHESIS_TIMING_FILES = (
    "narration.sentence_boundaries.srt",
    "narration_beat_timing.json",
    "visual_beat_timing.json",
)
_FAILED_RUN_RESUME_ALLOWED_FILES = frozenset(
    {
        *_FAILED_RUN_PLAN_REQUIRED_FILES,
        *_FAILED_RUN_ADAPTIVE_PLAN_REQUIRED_FILES,
        *_FAILED_RUN_PLAN_OPTIONAL_FILES,
        *_FAILED_RUN_SYNTHESIS_FILES,
        *_FAILED_RUN_SYNTHESIS_TIMING_FILES,
    }
)
_FAILED_RUN_RESUME_MARKER_PLAN_FILES = frozenset(
    {
        *_FAILED_RUN_PLAN_REQUIRED_FILES,
        *_FAILED_RUN_ADAPTIVE_PLAN_REQUIRED_FILES,
        *_FAILED_RUN_PLAN_OPTIONAL_FILES,
    }
)


def _path_is_link_or_junction(path: Path) -> bool:
    """Reject filesystem indirection before trusting archive-contained bytes."""

    try:
        if path.is_symlink():
            return True
        reparse_flag = getattr(stat, "FILE_ATTRIBUTE_REPARSE_POINT", 0)
        attributes = getattr(path.lstat(), "st_file_attributes", 0)
        return bool(reparse_flag and attributes & reparse_flag)
    except OSError:
        return True

# These root files are part of one coherent generation even when they are not
# listed in ``AgentRunManifest.artifacts``.  In particular, narration.wav and
# the planning/edit build state bind the plan, TTS, assignment, and rendered
# media together.  A failed resume must never leave a newer subset next to the
# preceding completed generation.
_RUN_GENERATION_EXTRA_FILES = (
    "agent_run_manifest.json",
    "agent_repair_history.json",
    "beat_candidate_pools.json",
    "pipeline_audit.json",
    "narration.txt",
    "narration.wav",
    "planning_critic_history.json",
    "planning_routing_contract.json",
    "visual_decomposition_report.json",
    FAILED_RUN_RESUME_MARKER,
    "real_project.json",
    "real_production_build_state.json",
    "route_capacity_preflight.json",
    "required_source_assignment.json",
    "required_source_build_state_migration.json",
    "visual_timing_capacity_rebalance.json",
    "music_timing_map.json",
    "music_cut_alignment.json",
)
_RUN_GENERATION_SMALL_JSON_DIRECTORIES = ("source_evidence",)
# These trees are generation journals rather than caches.  Capacity repair may
# create a whole revision (including a copied WAV) or append retry metadata to an
# existing revision.  The transaction records their complete path inventory and
# byte-copies their small mutable documents; newly-created subtrees are removed
# on rollback, so a failed generation cannot collide with the next revision.
_RUN_GENERATION_JOURNAL_DIRECTORIES = ("planning_revisions",)
_RUN_GENERATION_JOURNAL_COPY_SUFFIXES = frozenset(
    {".json", ".txt", ".srt", ".ass", ".toml", ".yaml", ".yml"}
)
_RUN_GENERATION_JOURNAL_COPY_MAX_BYTES = 4 * 1024 * 1024
_FAILED_RUN_ARCHIVE_COPY_MAX_BYTES = 4 * 1024 * 1024
_SUCCESSOR_ROLLBACK_IDENTITY_PATHS = frozenset(
    {
        "request.json",
        "render_features.json",
        "required_source_contract.json",
        "agent_run_manifest.json",
        "agent_repair_history.json",
        "evidence_capacity_repair_history.json",
    }
)
_RUN_MANIFEST_ARTIFACT_PATHS = (
    "initial_draft.json", "initial_script.txt", "analysis_cache_seed.json",
    "request.json", "render_features.json", "required_source_contract.json", "source_staging.json",
    "source_analysis_budget.json", "source_analysis_overlap.json", "source_registry.json",
    "multi_source_manifest.json", "source_evidence_index.json",
    "global_story_plan.json", "unified_script.json", "narrative_beats.json",
    "beat_source_routing.json", "planning_critic.json",
    "visual_beats.json", "visual_beat_source_routing.json",
    "visual_decomposition_report.json",
    "planning_routing_contract.json",
    "route_capacity_preflight.json",
    "script_adaptation_scope.json", "supplemental_plan_reuse.json",
    "supplemental_route_recovery.json", "render_config_revision.json",
    "evidence_capacity_repair_history.json", "material_feedback_report.json",
    "material_feedback_history.json", "narration_artifact.json",
    "section_transition_cards.json",
    "background_music_direction.json", "background_music_plan.json",
    "slow_motion_plan.json",
    "foley_plan.json", "foley_generation_manifest.json", "foley_mix_manifest.json",
    "music_timing_map.json", "music_cut_alignment.json",
    "narration.sentence_boundaries.srt", "narration_beat_timing.json",
    "visual_beat_timing.json", "visual_timing_capacity_rebalance.json",
    "candidate_preflight.json", "candidate_preflight_assignment.json",
    "candidate_preflight_assignment_audit.json",
    "production_candidate_pools.json", "multi_source_assignment.json",
    "multi_source_timeline.json", "multi_source_qc_report.json",
    "multi_source_semantic_qc.json", "agent_critic.json",
    "agent_final_artifact.json", "media_production/final_media_artifact.json",
    "media_production/production_manifest.json",
    "media_production/clip_frame_clock.json",
    "media_production/subtitles.srt", "media_production/subtitles.ass",
    "media_production/section_transitions.ass",
    "media_production/final.mp4",
)


def _isolated_semantic_backend(
    backend: Any,
    *,
    request_limiter: SharedPhysicalRequestLimiter | None = None,
) -> Any:
    """Give one source ranker its own request hooks and request budget.

    SemanticCandidateRanker installs request-attempt guards on its backends.  Reusing
    one backend instance for every source makes those guards additive, so a request
    for one source consumes the budget of every source ranker.  A lightweight clone
    keeps sessions, hooks, and audit ownership isolated.  Stage-boundary aggregation
    copies completed audit rows into the production report; the clones must never
    share a mutable audit list because source retrieval may run concurrently.
    """

    if not isinstance(backend, OpenAICompatibleStructuredBackend):
        return backend
    session = getattr(backend, "session", None)
    isolated_session = session.clone() if callable(getattr(session, "clone", None)) else None
    isolated = OpenAICompatibleStructuredBackend(
        backend.config,
        session=isolated_session,
        request_limiter=request_limiter or backend.request_limiter,
        public_media_store=backend.public_media_store,
    )
    isolated.semantic_retrieval_four_attempts = getattr(
        backend, "semantic_retrieval_four_attempts", False
    )
    isolated.semantic_retrieval_retry_policy = getattr(
        backend, "semantic_retrieval_retry_policy", None
    )
    return isolated


def _load_semantic_usage_resume_state(
    checkpoint_path: Path,
    *,
    semantic_call_limit: int,
    allow_algorithm_budget_roll_forward: bool = False,
    semantic_budget_epoch_fingerprint: str | None = None,
) -> dict[str, Any]:
    """Restore one source's durable request budget without trusting audit length.

    Older autonomous runs shared backend audit lists across sources.  Their
    ``backend_attempts_recorded`` and token totals can therefore include calls owned
    by another source, while ``budget.used`` was maintained by the source-local
    reservation ledger before network I/O.  The latter is the fail-closed authority
    for request budget restoration.
    """

    empty = {
        "semantic_calls_already_used": 0,
        "prior_semantic_usage": {"input_tokens": 0, "output_tokens": 0},
        "semantic_budget_epoch_fingerprint": semantic_budget_epoch_fingerprint,
    }
    if semantic_budget_epoch_fingerprint is not None and (
        not isinstance(semantic_budget_epoch_fingerprint, str)
        or not semantic_budget_epoch_fingerprint.strip()
    ):
        raise ValueError("semantic budget epoch fingerprint must be nonempty")
    if not checkpoint_path.is_file():
        return empty
    payload = load_json(checkpoint_path)
    if not isinstance(payload, Mapping):
        raise ValueError(f"semantic usage checkpoint must be an object: {checkpoint_path}")
    if payload.get("schema_version") != "1.0.0":
        raise ValueError(
            f"unsupported semantic usage checkpoint schema: {checkpoint_path}"
        )
    prior_algorithm = payload.get("algorithm")
    current_algorithm = SemanticCandidateRanker.name
    algorithm_changed = prior_algorithm != current_algorithm
    if algorithm_changed:
        if not allow_algorithm_budget_roll_forward:
            raise ValueError(
                f"semantic usage checkpoint algorithm mismatch: {checkpoint_path}"
            )
        if not isinstance(prior_algorithm, str) or not prior_algorithm.strip():
            raise ValueError(
                "semantic usage checkpoint algorithm must be a nonempty string "
                f"before budget roll-forward: {checkpoint_path}"
            )
    budget = payload.get("budget")
    if not isinstance(budget, Mapping):
        raise ValueError(f"semantic usage checkpoint budget is missing: {checkpoint_path}")
    used = budget.get("used")
    if isinstance(used, bool) or not isinstance(used, int) or used < 0:
        raise ValueError(
            f"semantic usage checkpoint budget.used must be a nonnegative integer: {checkpoint_path}"
        )
    prior_budget_epoch = payload.get("budget_epoch_fingerprint")
    if prior_budget_epoch is not None and (
        not isinstance(prior_budget_epoch, str) or not prior_budget_epoch.strip()
    ):
        raise ValueError(
            f"semantic usage checkpoint budget epoch is invalid: {checkpoint_path}"
        )
    budget_epoch_changed = (
        semantic_budget_epoch_fingerprint is not None
        and prior_budget_epoch != semantic_budget_epoch_fingerprint
    )
    if used > semantic_call_limit and not budget_epoch_changed:
        raise ValueError(
            "semantic usage checkpoint exceeds the active source budget: "
            f"{used}/{semantic_call_limit} at {checkpoint_path}"
        )
    usage = payload.get("usage")
    if not isinstance(usage, Mapping):
        raise ValueError(f"semantic usage checkpoint usage is missing: {checkpoint_path}")
    tokens: dict[str, int] = {}
    for key in ("input_tokens", "output_tokens"):
        value = usage.get(key)
        if isinstance(value, bool) or not isinstance(value, int) or value < 0:
            raise ValueError(
                f"semantic usage checkpoint {key} must be a nonnegative integer: {checkpoint_path}"
            )
        tokens[key] = value
    if algorithm_changed:
        # Retrieval outputs and caches remain version-gated elsewhere.  Only the
        # monotonic request ledger and token totals are carried forward here so a
        # backend upgrade cannot either reset the budget or strand a resumable run.
        # Preserve the complete prior checkpoint before the active ranker writes
        # the new algorithm's incremental checkpoint.
        checkpoint_fingerprint = fingerprint(payload)
        archive_dir = checkpoint_path.parent / "semantic_usage_history"
        safe_algorithm = re.sub(
            r"[^A-Za-z0-9._-]+", "_", str(prior_algorithm)
        ).strip("._-") or "unknown-algorithm"
        archive_path = archive_dir / (
            f"{safe_algorithm}--{checkpoint_fingerprint[:16]}.json"
        )
        if archive_path.is_file():
            archived = load_json(archive_path)
            if fingerprint(archived) != checkpoint_fingerprint:
                raise ValueError(
                    "semantic usage history fingerprint mismatch: "
                    f"{archive_path}"
                )
        else:
            write_json_atomic(archive_path, payload)
        write_json_atomic(
            checkpoint_path.parent / "semantic_usage_algorithm_migration.json",
            {
                "schema_version": "1.0.0",
                "policy_version": "semantic-budget-roll-forward-v1",
                "prior_algorithm": prior_algorithm,
                "current_algorithm": current_algorithm,
                "prior_checkpoint_fingerprint": checkpoint_fingerprint,
                "archived_checkpoint": str(
                    archive_path.relative_to(checkpoint_path.parent)
                ).replace("\\", "/"),
                "semantic_calls_carried_forward": used,
                "usage_carried_forward": tokens,
                "retrieval_outputs_reused_by_this_migration": False,
                "gate_relaxation": False,
            },
        )
    return {
        # The 250-call bound describes one immutable source/visual-contract
        # workload. Carry it across interruption of that same workload, but do
        # not strand a legitimate capacity rewrite behind calls spent on the
        # prior narration/routing contract. Token accounting remains lifetime
        # cumulative even when the bounded request epoch changes.
        "semantic_calls_already_used": 0 if budget_epoch_changed else used,
        "prior_semantic_usage": tokens,
        "semantic_budget_epoch_fingerprint": (
            semantic_budget_epoch_fingerprint
            if semantic_budget_epoch_fingerprint is not None
            else prior_budget_epoch
        ),
    }


def _aggregate_semantic_backend_audits(
    rankers: Mapping[str, SemanticCandidateRanker],
    *,
    router_sink: Any,
    llm_sink: Any,
    vlm_sink: Any,
) -> None:
    """Copy private per-source backend audits into global report sinks in order."""

    for source_id in sorted(rankers):
        ranker = rankers[source_id]
        semantic_backends = (
            [("llm", ranker.llm_backend, llm_sink)]
            if ranker.routing_backend is ranker.llm_backend
            else [
                ("routing_llm", ranker.routing_backend, router_sink),
                ("llm", ranker.llm_backend, llm_sink),
            ]
        )
        for role, private_backend, sink in [
            *semantic_backends,
            ("vlm", ranker.vlm_backend, vlm_sink),
        ]:
            # Fixture/custom backends are not cloned and already own the report list.
            if private_backend is sink:
                continue
            private_records = getattr(private_backend, "audit_records", None)
            sink_records = getattr(sink, "audit_records", None)
            if not isinstance(private_records, list) or not isinstance(sink_records, list):
                continue
            for value in private_records:
                if not isinstance(value, Mapping):
                    continue
                row = dict(value)
                row["semantic_source_id"] = source_id
                row["semantic_backend_role"] = role
                sink_records.append(row)
MAX_EDIT_ATTEMPTS = 3
MAX_TRANSIENT_PROVIDER_RETRIES = 6
MAX_TOTAL_TRANSIENT_PROVIDER_RETRIES = 12
TRANSIENT_PROVIDER_RETRY_DELAY_SECONDS = 5.0
MAX_TRANSIENT_PROVIDER_RETRY_DELAY_SECONDS = 30.0
TRANSIENT_PROVIDER_CIRCUIT_COOLDOWN_SECONDS = 15.0 * 60.0
MAX_CROSS_STAGE_REPAIRS = 3
ROUTE_CAPACITY_PREFLIGHT_POLICY_VERSION = (
    "analyzed-route-capacity-preflight-v1"
)
# The exact global allocator can reveal a unique-shot conflict only after all
# independent beat capacities pass.  Preserve one Sol revision for that joint
# conflict: three historical failures plus eight committed revisions.
# The ninth commit covers a shortage exposed by candidate/backend migration;
# the tenth is an acoustic micro-repair; the eleventh is one joint global
# scarcity repair that also moves narration into Sol-selected capacity-rich
# beats.  The twelfth commit applies the already-audited terminal three-beat
# patch exposed only after those sink beats reached Top20. None of these slots
# relaxes a production gate.
MAX_EVIDENCE_CAPACITY_REPAIRS = 13
MAX_EVIDENCE_CAPACITY_HISTORY_ENTRIES = 17
_NARRATION_AUTHORITY_SNAPSHOT_NAMES = (
    "canonical_narration_base.json", "canonical_narration_final.json",
    "canonical_narration_binding.json", "narration_lineage.json",
    "planning_revision_request.json", "writer_patchset.json",
    "naturalness_patchset.json", "factuality_report.json",
    "duration_report.json", "audience_ready_report.json",
    "segmentation_roundtrip.json", "preservation_metrics.json",
)
MAX_CAPACITY_PROVIDER_RECOVERIES = 2
MAX_CAPACITY_CRITIC_RECOVERIES = 1
EVIDENCE_CAPACITY_REPLANNING_VERSION = (
    "post-retrieval-evidence-capacity-replanning-v2-distinct-source"
)
SCRIPT_ADAPTATION_AUTHORITY_VERSION = (
    "narration-writer-only-authority-v9-terminal-evidence-waiver"
)
# These values remain in the authority/audit payload for historical comparison
# only.  Character sequence distance is not a reliable semantic-change gate,
# especially for short Chinese narration beats, so scopes created by the
# current executor explicitly disable enforcement of both ratios.
MAX_INITIAL_ADAPTATION_CHANGE_RATIO = 0.35
MAX_EVIDENCE_ADAPTATION_TOTAL_CHANGE_RATIO = 0.15
MAX_CAPACITY_ADAPTATION_TOTAL_CHANGE_RATIO = 0.10
MAX_CAPACITY_ADAPTATION_PER_BEAT_CHANGE_RATIO = 0.70
TARGET_ESTIMATED_NARRATION_BEAT_DURATION_SECONDS = 8.0
# A production narration beat is an acoustic unit, not merely a non-empty JSON
# string.  Fragments below this floor are unreliable for TTS/ASR boundary
# alignment and sound unnatural even when their aggregate script duration passes.
BOUNDED_SCRIPT_ADAPTATION_POLICY_VERSION = (
    "local-planning-policy-v22-semantic-rebind-removal-obligations"
)
SUPPLEMENTAL_ROUTE_RECOVERY_POLICY_VERSION = (
    "supplemental-shot-level-route-recovery-v6-exact-spoken-contract-binding"
)
SUPPLEMENTAL_ROUTE_RECOVERY_POLICY_PREFIX = (
    "supplemental-shot-level-route-recovery-v"
)
VISUAL_TIMING_CAPACITY_REBALANCE_POLICY_VERSION = (
    "visual-timing-capacity-rebalance-v1-local-sibling-slack"
)
MAX_VISUAL_TIMING_CAPACITY_REBALANCE_SECONDS = 0.25
MAX_VISUAL_TIMING_CAPACITY_REBALANCE_RATIO = 0.05
CAPACITY_ROUTE_PREFLIGHT_POLICY_VERSION = (
    "capacity-route-preflight-v5-model-authorized-atomic-montage"
)
CONTEXTUAL_EXPERIENCE_RECLASSIFICATION_POLICY_VERSION = (
    "contextual-experience-support-v2-central-resolver"
)
CROSS_UNIT_DUPLICATE_VISUAL_OBLIGATION_POLICY_VERSION = (
    "cross-unit-duplicate-visual-obligation-v1-bounded-local"
)
CAPACITY_LOCAL_POLICY_RECOVERY_VERSION = (
    "capacity-local-policy-recovery-v2-nonempty-local-writer-patch|"
    + BOUNDED_SCRIPT_ADAPTATION_POLICY_VERSION
    + "|"
    + CAPACITY_ROUTE_PREFLIGHT_POLICY_VERSION
    + "|"
    + CROSS_UNIT_DUPLICATE_VISUAL_OBLIGATION_POLICY_VERSION
    + "|"
    + MATERIAL_FEEDBACK_DECISION_POLICY_VERSION
    + "|"
    + CAPACITY_PATCH_PROMPT_VERSION
)
FROZEN_CAPACITY_MERGE_POLICY_VERSION = (
    "frozen-adjacent-carrier-v2-semantic-rebind-aware"
)
JOINT_CONFLICT_REWRITE_POLICY_VERSION = (
    "joint-conflict-companion-v1-executor-derived"
)


def _capacity_row_infeasibility_kinds(
    row: Mapping[str, Any],
) -> tuple[str, ...]:
    """Return every independent hard capacity failure carried by one beat row.

    Legacy reports expose only duration ``shortfall``.  New reports can be
    duration-feasible while still lacking the required number of distinct
    routed sources, or while the beat is too short to host one legal minimum
    clip from each required source.  Every downstream repair path must use the
    same predicate so those cardinality-only failures cannot disappear.
    """

    try:
        duration_shortfall = float(row.get("shortfall") or 0.0)
        distinct_source_shortfall = int(
            row.get("distinct_source_shortfall") or 0
        )
        distinct_source_duration_shortfall = float(
            row.get("distinct_source_duration_shortfall") or 0.0
        )
    except (TypeError, ValueError) as exc:
        raise ValueError("capacity row contains malformed shortfall fields") from exc
    kinds: list[str] = []
    if duration_shortfall > 1e-6:
        kinds.append("duration_shortfall")
    if distinct_source_shortfall > 0:
        kinds.append("distinct_source_shortfall")
    if distinct_source_duration_shortfall > 1e-6:
        kinds.append("distinct_source_duration_shortfall")
    return tuple(kinds)


def _capacity_row_is_infeasible(row: Mapping[str, Any]) -> bool:
    return bool(_capacity_row_infeasibility_kinds(row))


class MaterialSupplementRequired(RuntimeError):
    """Raised when an adaptive run needs new footage before script revision."""

    def __init__(
        self,
        message: str,
        *,
        material_feedback_report: Mapping[str, Any] | None = None,
    ) -> None:
        super().__init__(message)
        self.material_feedback_report = (
            dict(material_feedback_report)
            if material_feedback_report is not None
            else None
        )


def _planning_source_gap_material_report(
    *, request_fingerprint: str, round_index: int,
    gaps: Sequence[Mapping[str, str]],
) -> dict[str, Any]:
    if round_index < 1 or not gaps:
        raise ValueError("planning source gap requires a positive round and beats")
    queries: dict[str, list[str]] = {}
    for gap in gaps:
        beat_id = str(gap.get("beat_id") or "").strip()
        query = str(gap.get("query") or "").strip()
        if not beat_id or not query:
            raise ValueError("planning source gap contains an invalid beat or query")
        # Different spoken spans in one immutable beat can request different
        # footage. Keep each query, deduplicating only identical beat/query pairs.
        beat_ids = queries.setdefault(query, [])
        if beat_id not in beat_ids:
            beat_ids.append(beat_id)
    report: dict[str, Any] = {
        "schema_version": "1.0.0",
        "policy_version": "planning-missing-source-material-v1",
        "round": round_index,
        "request_fingerprint": request_fingerprint,
        "requires_supplement": True,
        "supplement_queries": [
            {"query": query, "beat_ids": beat_ids}
            for query, beat_ids in queries.items()
        ],
        "source_gap_origin": "locked_beat_route_diagnostic",
    }
    report["fingerprint"] = fingerprint(report)
    return report


class SourceMediaReplacementRequired(RuntimeError):
    """Raised when downloaded source media is unusable and must be replaced."""

    def __init__(self, source_ids: Sequence[str]) -> None:
        resolved = tuple(str(value) for value in source_ids if str(value))
        if not resolved or len(resolved) != len(set(resolved)):
            raise ValueError("source media replacement requires unique source IDs")
        self.source_ids = resolved
        super().__init__(
            "downloaded source media requires replacement: " + ", ".join(resolved)
        )


class RouteCapacityPreflightError(ValueError):
    """A hard route cannot supply enough unique analyzed shots before retrieval.

    The attached report is deliberately optimistic: it counts every analyzed
    shot that can satisfy the local clip floor, before semantic or VLM rejection.
    A failed report therefore proves that the current hard route is impossible;
    it does not speculate about which alternate source is semantically correct.
    """

    def __init__(self, report: Mapping[str, Any]) -> None:
        self.report = dict(report)
        self.route_capacity_report = self.report
        self.refresh_beat_ids = tuple(
            str(value)
            for value in self.report.get("infeasible_beat_ids", ())
        )
        self.critic_issues = tuple(
            str(value)
            for value in self.report.get("critic_issues", ())
            if str(value).strip()
        )
        components = ",".join(
            str(value.get("component_id") or "")
            for value in self.report.get("infeasible_components", ())
            if isinstance(value, Mapping)
        )
        super().__init__(
            "route_capacity_preflight_failed:"
            + (components or ",".join(self.refresh_beat_ids))
        )


@dataclass(frozen=True)
class AutonomousAgentProviders:
    production_backends: ProductionBackendBundle
    planning_provider: AutonomousPlanningProvider
    tts_provider: NarrationTTSProvider
    render_planning_provider: AutonomousPlanningProvider | None = None
    material_feedback_planning_provider: AutonomousPlanningProvider | None = None

    @property
    def render_provider(self) -> AutonomousPlanningProvider:
        return self.render_planning_provider or self.planning_provider

    @property
    def material_feedback_provider(self) -> AutonomousPlanningProvider:
        return self.material_feedback_planning_provider or self.planning_provider

    def identity(self) -> dict[str, Any]:
        return {
            "mode": self.planning_provider.mode,
            "production_backends": self.production_backends.identity(),
            "planning": dict(self.planning_provider.identity()),
            "tts": dict(self.tts_provider.identity()),
        }

    def validate(self, mode: str) -> None:
        if not isinstance(self.production_backends, ProductionBackendBundle):
            raise ValueError("autonomous agent requires ProductionBackendBundle")
        if (
            self.planning_provider.mode != mode
            or self.material_feedback_provider.mode != mode
            or self.tts_provider.mode != mode
        ):
            raise ValueError(
                "Planner/material-feedback/TTS provider mode must match autonomous request mode"
            )
        flattened = repr(self.identity()).casefold()
        if mode == "production":
            forbidden = ("fixture", "hashing", "nullvisualanalyzer", "fake-planner")
            if any(value in flattened for value in forbidden):
                raise ValueError("production autonomous agent rejects fixture/null/fake/hash providers")

    def require_stage(self, mode: str, stage: str) -> None:
        self.validate(mode)
        if mode != "production":
            return
        identity = self.identity()
        backends = identity["production_backends"]
        if stage == "analyze":
            asr = backends.get("asr", {})
            vlm = backends.get("vlm", {})
            if asr.get("production_backend") is not True or not asr.get("model"):
                raise RuntimeError("production ASR provider/model is unavailable")
            if asr.get("endpoint_type") != "local" and asr.get("credential_present") is not True:
                raise RuntimeError("remote production ASR provider is uncredentialed")
            if not vlm.get("model") or vlm.get("credential_present") is not True:
                raise RuntimeError("production VLM provider is unavailable or uncredentialed")
        if stage == "plan" and identity["planning"].get("credential_present") is not True:
            raise RuntimeError("production autonomous planning provider is uncredentialed")
        if stage == "synthesize" and identity["tts"].get("credential_present") is not True:
            raise RuntimeError(str(identity["tts"].get("blocker") or "production TTS provider is uncredentialed"))
        if stage == "edit":
            for name in ("semantic_candidate_ranker", "semantic_candidate_vlm"):
                value = backends.get(name, {})
                if not value.get("model") or value.get("credential_present") is not True:
                    raise RuntimeError(f"production {name} provider is unavailable or uncredentialed")


def create_autonomous_request(
    source_paths: Sequence[Path | str],
    *,
    instruction: str = "",
    target_duration: float = 75.0,
    language: str = "en-US",
    style: str = "evidence-grounded documentary",
    mode: str = "production",
    source_usage_policy: str = "editorial_choice",
    material_feedback_policy: str = "locked_script",
    material_feedback_max_rounds: int = 5,
    script_anchor_claims: Sequence[str] = (),
    overrides: Mapping[str, Path | str | None] | None = None,
) -> AutonomousEditRequest:
    if isinstance(source_paths, (str, bytes)) or not source_paths:
        raise ValueError("autonomous edit requires at least one explicit video path")
    sources: list[AutonomousSourceRequest] = []
    seed_sources: list[dict[str, Any]] = []
    for index, raw in enumerate(source_paths, 1):
        path = Path(raw).expanduser().resolve()
        if not path.is_file():
            raise FileNotFoundError(f"autonomous source {index} does not exist: {path}")
        source_id = f"source_{index:03d}"
        digest = sha256_file(path)
        portable = f"inputs/{source_id}{path.suffix.casefold()}"
        sources.append(
            AutonomousSourceRequest(
                source_id=source_id,
                source_path=str(path),
                portable_path=portable,
                sha256=digest,
                file_size=path.stat().st_size,
                display_name=f"Source {index}",
            )
        )
        seed_sources.append({"source_id": source_id, "sha256": digest})
    normalized_overrides = {
        name: str(Path(value).expanduser().resolve()) if value is not None else None
        for name, value in (overrides or {}).items()
    }
    for name in ("script", "beats", "routing_plan", "narration_audio"):
        normalized_overrides.setdefault(name, None)
    override_sha256s: dict[str, str | None] = {}
    for name, value in normalized_overrides.items():
        if value is None:
            override_sha256s[name] = None
            continue
        path = Path(value)
        if not path.is_file():
            raise FileNotFoundError(f"autonomous {name} override does not exist: {path}")
        override_sha256s[name] = sha256_file(path)
    seed = fingerprint(
        {
            "sources": seed_sources,
            "instruction": instruction.strip(),
            "target_duration": float(target_duration),
            "language": language,
            "style": style,
            "mode": mode,
            "source_usage_policy": source_usage_policy,
            "material_feedback_policy": material_feedback_policy,
            "material_feedback_max_rounds": material_feedback_max_rounds,
            "script_anchor_claims": list(script_anchor_claims),
            "overrides": normalized_overrides,
            "override_sha256s": override_sha256s,
        }
    )
    return AutonomousEditRequest(
        project_id=f"agent_{seed[:16]}",
        instruction=instruction,
        target_duration=target_duration,
        language=language,
        style=style,
        mode=mode,
        sources=tuple(sources),
        overrides=normalized_overrides,
        override_sha256s=override_sha256s,
        source_usage_policy=source_usage_policy,
        material_feedback_policy=material_feedback_policy,
        material_feedback_max_rounds=material_feedback_max_rounds,
        script_anchor_claims=tuple(script_anchor_claims),
        frozen_required_source_ids=(
            tuple(value.source_id for value in sources)
            if source_usage_policy in {"cover_all", "balanced"}
            else ()
        ),
    )


SOURCE_APPEND_TRANSACTION_VERSION = "source-append-transaction-v1"


def _source_append_requested_rows(paths: Sequence[Path]) -> tuple[dict[str, Any], ...]:
    rows = tuple(
        {
            "source_path": str(path),
            "sha256": sha256_file(path),
            "file_size": path.stat().st_size,
        }
        for path in paths
    )
    keys = [
        os.path.normcase(os.path.normpath(str(row["source_path"])))
        for row in rows
    ]
    if len(keys) != len(set(keys)):
        raise ValueError("source append request contains duplicate paths")
    return rows


def _source_append_requested_key(
    rows: Sequence[Mapping[str, Any]],
) -> tuple[tuple[str, str, int], ...]:
    return tuple(
        (
            os.path.normcase(os.path.normpath(str(row.get("source_path") or ""))),
            str(row.get("sha256") or ""),
            int(row.get("file_size") or 0),
        )
        for row in rows
    )


def _validated_source_append_record(path: Path) -> dict[str, Any]:
    payload = load_json(path)
    if not isinstance(payload, Mapping):
        raise ValueError(f"source append record is malformed: {path}")
    row = dict(payload)
    declared = row.pop("fingerprint", None)
    if not isinstance(declared, str) or declared != fingerprint(row):
        raise ValueError(f"source append record fingerprint mismatch: {path}")
    row["fingerprint"] = declared
    return row


def _source_append_revision_state(
    revisions_root: Path,
    *,
    prefix: str,
    transaction_kind: str,
    requested_rows: Sequence[Mapping[str, Any]],
) -> tuple[str, Path, int, dict[str, Any] | None]:
    """Find a committed replay or the single recoverable append transaction."""

    requested_key = _source_append_requested_key(requested_rows)
    pattern = re.compile(rf"{re.escape(prefix)}(\d+)$")
    revisions: list[tuple[int, Path]] = []
    if revisions_root.is_dir():
        for path in revisions_root.iterdir():
            match = pattern.fullmatch(path.name) if path.is_dir() else None
            if match is not None:
                revisions.append((int(match.group(1)), path))
    revisions.sort()
    committed_match: tuple[Path, int, dict[str, Any]] | None = None
    incomplete: list[tuple[int, Path]] = []
    for index, root in revisions:
        addition_path = root / "addition.json"
        if not addition_path.is_file():
            incomplete.append((index, root))
            continue
        addition = _validated_source_append_record(addition_path)
        prior_requested = addition.get("requested_sources")
        if (
            isinstance(prior_requested, list)
            and _source_append_requested_key(prior_requested) == requested_key
            and str(addition.get("transaction_kind") or "") == transaction_kind
        ):
            committed_match = (root, index, addition)
    if len(incomplete) > 1:
        raise RuntimeError(
            "multiple unfinished source append transactions require manual audit: "
            + ", ".join(str(value[1]) for value in incomplete)
        )
    if incomplete:
        index, root = incomplete[0]
        transaction_path = root / "addition.transaction.json"
        if transaction_path.is_file():
            transaction = _validated_source_append_record(transaction_path)
            if (
                transaction.get("policy_version")
                != SOURCE_APPEND_TRANSACTION_VERSION
                or transaction.get("transaction_kind") != transaction_kind
                or _source_append_requested_key(
                    transaction.get("requested_sources", ())
                )
                != requested_key
            ):
                raise RuntimeError(
                    "another unfinished source append transaction owns " + str(root)
                )
            return "pending", root, index, transaction
        legacy_transaction_files = {
            "request.before.json",
            ".request.before.json.tmp",
            ".addition.transaction.json.tmp",
            "agent_run_manifest.json",
            "agent_repair_history.json",
            "evidence_capacity_repair_history.json",
        }
        unexpected = {
            value.name
            for value in root.iterdir()
            if value.name not in legacy_transaction_files
        }
        if unexpected:
            raise RuntimeError(
                "unfinished source append directory contains unknown artifacts: "
                + ", ".join(sorted(unexpected))
            )
        return "reserved", root, index, None
    if committed_match is not None:
        root, index, addition = committed_match
        return "committed", root, index, addition
    next_index = (revisions[-1][0] + 1) if revisions else 1
    return "new", revisions_root / f"{prefix}{next_index:03d}", next_index, None


def _cleanup_legacy_source_append_temps(revision_root: Path) -> None:
    """Remove only fixed-name atomic remnants from the pre-UUID writer."""

    if not revision_root.is_dir():
        return
    for name in (
        ".request.before.json.tmp",
        ".addition.transaction.json.tmp",
    ):
        path = revision_root / name
        if path.is_file():
            path.unlink()


def _request_with_appended_sources(
    request: AutonomousEditRequest,
    supplements: Sequence[AutonomousSourceRequest],
) -> AutonomousEditRequest:
    return AutonomousEditRequest(
        project_id=request.project_id,
        instruction=request.instruction,
        target_duration=request.target_duration,
        language=request.language,
        style=request.style,
        mode=request.mode,
        sources=(*request.sources, *supplements),
        overrides=request.overrides,
        override_sha256s=request.override_sha256s,
        source_usage_policy=request.source_usage_policy,
        material_feedback_policy=request.material_feedback_policy,
        material_feedback_max_rounds=request.material_feedback_max_rounds,
        script_anchor_claims=request.script_anchor_claims,
        frozen_required_source_ids=request.frozen_required_source_ids,
        schema_version=request.schema_version,
    )


REQUIRED_SOURCE_CONTRACT_VERSION = "initial-required-sources-v1"
REQUIRED_SOURCE_CONTRACT_PATH = "required_source_contract.json"


def _legacy_required_source_snapshot(
    output: Path,
    request: AutonomousEditRequest,
) -> tuple[AutonomousEditRequest, str]:
    """Recover the pre-supplement request without changing its fingerprint."""

    candidates = [
        *sorted(
            (output / "material_revisions").glob("round_*/request.before.json")
        ),
        *sorted(
            (output / "acquisition_sync").glob("handoff_*/request.before.json")
        ),
    ]
    if not candidates:
        return request, "legacy_current_request"
    snapshots: list[tuple[int, str, AutonomousEditRequest]] = []
    for path in candidates:
        snapshot = load_autonomous_artifact(path, AutonomousEditRequest)
        if snapshot.project_id != request.project_id:
            raise ValueError(
                "required source contract snapshot belongs to another project"
            )
        current_prefix = tuple(request.sources[: len(snapshot.sources)])
        if current_prefix != snapshot.sources:
            raise ValueError(
                "required source contract snapshot is not a current request prefix"
            )
        snapshots.append(
            (
                len(snapshot.sources),
                path.relative_to(output).as_posix(),
                snapshot,
            )
        )
    _, relative, earliest = min(snapshots, key=lambda value: (value[0], value[1]))
    return earliest, relative


def _effective_required_source_ids(
    output: Path | str,
    request: AutonomousEditRequest,
) -> tuple[str, ...]:
    """Return the immutable initial coverage contract and persist its audit record.

    Request schema 1.3 stores the set directly in the request fingerprint.  Older
    requests keep their original fingerprint and recover the same set from the
    earliest append snapshot; the sidecar makes that compatibility decision
    explicit and stable across later append/replay operations.
    """

    root = Path(output).expanduser().resolve()
    root.mkdir(parents=True, exist_ok=True)
    path = root / REQUIRED_SOURCE_CONTRACT_PATH
    available = tuple(value.source_id for value in request.sources)
    if request.source_usage_policy == "editorial_choice":
        derived: tuple[str, ...] = ()
        origin = "request_explicit" if request.frozen_required_source_ids is not None else "legacy_policy"
        origin_request_fingerprint = request.fingerprint
    elif request.frozen_required_source_ids is not None:
        derived = request.frozen_required_source_ids
        origin = "request_explicit"
        origin_request_fingerprint = request.fingerprint
    else:
        snapshot, origin = _legacy_required_source_snapshot(root, request)
        derived = tuple(value.source_id for value in snapshot.sources)
        origin_request_fingerprint = snapshot.fingerprint
    if tuple(value for value in available if value in set(derived)) != derived:
        raise ValueError(
            "required source contract is not an ordered subset of current sources"
        )

    if path.is_file():
        existing = load_json(path)
        if not isinstance(existing, Mapping):
            raise ValueError("required source contract is malformed")
        declared = existing.get("fingerprint")
        body = {key: value for key, value in existing.items() if key != "fingerprint"}
        if declared != fingerprint(body):
            raise ValueError("required source contract fingerprint mismatch")
        existing_ids = tuple(str(value) for value in existing.get("required_source_ids", ()))
        if (
            existing.get("policy_version") != REQUIRED_SOURCE_CONTRACT_VERSION
            or existing.get("project_id") != request.project_id
            or existing.get("source_usage_policy") != request.source_usage_policy
            or existing_ids != derived
        ):
            raise ValueError("required source contract changed")

    payload = {
        "schema_version": "1.0.0",
        "policy_version": REQUIRED_SOURCE_CONTRACT_VERSION,
        "project_id": request.project_id,
        "source_usage_policy": request.source_usage_policy,
        "required_source_ids": list(derived),
        "initial_source_count": len(derived),
        "origin": origin,
        "origin_request_fingerprint": origin_request_fingerprint,
        "current_request_fingerprint": request.fingerprint,
    }
    payload["fingerprint"] = fingerprint(payload)
    write_json_atomic(path, payload)
    return derived


def _prepare_source_append_transaction(
    *,
    output: Path,
    request: AutonomousEditRequest,
    request_path: Path,
    revision_root: Path,
    sequence: int,
    transaction_kind: str,
    requested_rows: Sequence[Mapping[str, Any]],
    additions: Sequence[tuple[Path, str]],
    rejected_near_duplicates: Sequence[Mapping[str, Any]],
    source_beat_bindings: Mapping[str, Sequence[str]] | None = None,
    material_binding_authority: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    required_source_ids = _effective_required_source_ids(output, request)
    revision_root.mkdir(parents=True, exist_ok=True)
    before_path = revision_root / "request.before.json"
    if before_path.is_file():
        prior = load_autonomous_artifact(before_path, AutonomousEditRequest)
        if prior.fingerprint != request.fingerprint:
            # Recover a legacy half-commit created before the durable transaction
            # marker existed.  Only an exact deterministic tail is admissible.
            tail = request.sources[len(prior.sources) :]
            prior_keys = {
                (
                    os.path.normcase(os.path.normpath(value.source_path)),
                    value.sha256,
                    value.file_size,
                )
                for value in prior.sources
            }
            requested_tail_key = tuple(
                value
                for value in _source_append_requested_key(requested_rows)
                if value not in prior_keys
            )
            if (
                tuple(request.sources[: len(prior.sources)]) != prior.sources
                or _source_append_requested_key(
                    [
                        {
                            "source_path": value.source_path,
                            "sha256": value.sha256,
                            "file_size": value.file_size,
                        }
                        for value in tail
                    ]
                )
                != requested_tail_key
            ):
                raise RuntimeError(
                    "unfinished source append request snapshot does not match "
                    "the current request"
                )
            supplements = tuple(tail)
            updated = request
            request = prior
        else:
            supplements = ()
            updated = request
    else:
        write_autonomous_artifact(before_path, request)
        supplements = ()
        updated = request

    if not supplements:
        supplements = tuple(
            AutonomousSourceRequest(
                source_id=f"source_{offset:03d}",
                source_path=str(path),
                portable_path=f"inputs/source_{offset:03d}{path.suffix.casefold()}",
                sha256=media_hash,
                file_size=path.stat().st_size,
                display_name=path.stem,
            )
            for offset, (path, media_hash) in enumerate(
                additions, len(request.sources) + 1
            )
        )
        updated = _request_with_appended_sources(request, supplements)
    transaction: dict[str, Any] = {
        "schema_version": "1.0.0",
        "policy_version": SOURCE_APPEND_TRANSACTION_VERSION,
        "transaction_kind": transaction_kind,
        "sequence": sequence,
        "prior_request_fingerprint": request.fingerprint,
        "request_fingerprint": updated.fingerprint,
        "required_source_ids_before": list(required_source_ids),
        "required_source_ids_after": list(required_source_ids),
        "requested_sources": [dict(value) for value in requested_rows],
        "retained_source_count": len(request.sources),
        "added_sources": [value.to_dict() for value in supplements],
        "source_beat_bindings": {
            str(source_id): [str(beat_id) for beat_id in beat_ids]
            for source_id, beat_ids in (source_beat_bindings or {}).items()
        },
        "material_binding_authority": dict(material_binding_authority or {}),
        "rejected_near_duplicate_sources": [
            dict(value) for value in rejected_near_duplicates
        ],
    }
    transaction["fingerprint"] = fingerprint(transaction)
    write_json_atomic(revision_root / "addition.transaction.json", transaction)
    return transaction


def _commit_source_append_transaction(
    *,
    output: Path,
    request_path: Path,
    revision_root: Path,
    transaction: Mapping[str, Any],
) -> tuple[AutonomousEditRequest, AutonomousEditRequest]:
    prior = load_autonomous_artifact(
        revision_root / "request.before.json", AutonomousEditRequest
    )
    if prior.fingerprint != transaction.get("prior_request_fingerprint"):
        raise RuntimeError("source append transaction prior request changed")
    supplements = tuple(
        AutonomousSourceRequest.from_dict(value)
        for value in transaction.get("added_sources", ())
    )
    updated = _request_with_appended_sources(prior, supplements)
    if updated.fingerprint != transaction.get("request_fingerprint"):
        raise RuntimeError("source append transaction target request changed")
    required_before = transaction.get("required_source_ids_before")
    required_after = transaction.get("required_source_ids_after")
    if required_before is not None or required_after is not None:
        if not isinstance(required_before, list) or not isinstance(required_after, list):
            raise RuntimeError("source append transaction required source contract is malformed")
        effective_prior = _effective_required_source_ids(output, prior)
        if tuple(required_before) != effective_prior or tuple(required_after) != effective_prior:
            raise RuntimeError("source append transaction changed required source contract")
    current = load_autonomous_artifact(request_path, AutonomousEditRequest)
    if current.fingerprint not in {prior.fingerprint, updated.fingerprint}:
        raise RuntimeError("source append transaction found a divergent request")
    _rebind_completed_run_transaction_for_request_successor(
        output,
        transaction=transaction,
    )
    for name in (
        "agent_run_manifest.json",
        "agent_repair_history.json",
        "evidence_capacity_repair_history.json",
    ):
        path = output / name
        destination = revision_root / name
        if not path.is_file():
            continue
        if not destination.is_file():
            path.replace(destination)
            continue
        # A crash may happen after the old state was archived but before the
        # request was updated.  The old-request agent can then recreate a root
        # manifest before this transaction is replayed.  Preserve that second
        # state under a content-addressed conflict name and leave no stale root
        # state next to the newly committed request.
        digest = sha256_file(path)
        conflict = revision_root / (
            f"{Path(name).stem}.recovered_conflict.{digest[:16]}"
            f"{Path(name).suffix}"
        )
        if conflict.is_file() and sha256_file(conflict) != digest:
            raise RuntimeError(
                "source append conflict archive changed: " + str(conflict)
            )
        path.replace(conflict)
    # Capacity revision snapshots belong to the same request generation as
    # their history journal. Leaving the directory at the root after a source
    # append makes the successor's first revision look like an unregistered
    # draft and blocks recovery. Archive it before publishing request.json.
    if current.fingerprint == prior.fingerprint:
        planning_root = output / "planning_revisions"
        planning_archive = revision_root / "planning_revisions"
        if planning_root.exists():
            if planning_root.is_symlink() or not planning_root.is_dir():
                raise RuntimeError("source append planning revisions are invalid")
            if planning_archive.exists():
                raise RuntimeError(
                    "source append planning revision archive already exists"
                )
            planning_root.replace(planning_archive)
    if current.fingerprint == prior.fingerprint:
        write_autonomous_artifact(request_path, updated)
    _effective_required_source_ids(output, updated)
    return prior, updated


def _rebind_completed_run_transaction_for_request_successor(
    output: Path,
    *,
    transaction: Mapping[str, Any],
) -> None:
    """Keep a completed media generation recoverable across a legal source append.

    The append transaction itself proves the old request is an immutable prefix of
    the new request.  Move the completed root state into the normal generation
    transaction before request.json and its manifest are archived, then rebind only
    request-identity files to the successor.  Planning/media remain the prior safe
    generation until a new successor generation completes.
    """

    root = output / COMPLETED_RUN_TRANSACTION_DIR
    manifest_path = output / "agent_run_manifest.json"
    if root.is_dir() or not manifest_path.is_file():
        return
    manifest = load_autonomous_artifact(manifest_path, AgentRunManifest)
    if (
        manifest.status != "completed"
        or manifest.request_fingerprint
        != transaction.get("prior_request_fingerprint")
    ):
        return
    # Constructing a lightweight fixture-free object is deliberately avoided:
    # use the same static path inventory and transaction schema as the agent.
    managed = {
        value
        for value in (*_RUN_MANIFEST_ARTIFACT_PATHS, *_RUN_GENERATION_EXTRA_FILES)
        if (output / Path(*value.split("/"))).is_file()
    }
    for directory in _RUN_GENERATION_SMALL_JSON_DIRECTORIES:
        directory_root = output / directory
        if directory_root.is_dir():
            managed.update(
                path.relative_to(output).as_posix()
                for path in directory_root.glob("*.json")
                if path.is_file()
            )
    inventory = set(managed)
    for directory in _RUN_GENERATION_JOURNAL_DIRECTORIES:
        directory_root = output / directory
        if directory_root.is_dir():
            inventory.update(
                path.relative_to(output).as_posix()
                for path in directory_root.rglob("*")
                if path.is_file()
            )
    preparing = output / f"{COMPLETED_RUN_TRANSACTION_DIR}.preparing"
    if preparing.exists():
        shutil.rmtree(preparing)
    artifact_root = preparing / "artifacts"
    artifact_hashes: dict[str, str] = {}
    inventory_hashes: dict[str, str] = {}
    for relative in sorted(inventory):
        source = output / Path(*relative.split("/"))
        digest = sha256_file(source)
        inventory_hashes[relative] = digest
        journal = any(
            relative == directory or relative.startswith(directory + "/")
            for directory in _RUN_GENERATION_JOURNAL_DIRECTORIES
        )
        if relative in managed or (
            journal
            and source.suffix.casefold() in _RUN_GENERATION_JOURNAL_COPY_SUFFIXES
            and source.stat().st_size <= _RUN_GENERATION_JOURNAL_COPY_MAX_BYTES
        ):
            destination = artifact_root / Path(*relative.split("/"))
            destination.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(source, destination)
            artifact_hashes[relative] = digest
    payload: dict[str, Any] = {
        "schema_version": "1.0.0",
        "policy_version": COMPLETED_RUN_TRANSACTION_POLICY_VERSION,
        "project_id": manifest.project_id,
        "request_fingerprint": manifest.request_fingerprint,
        "completed_manifest_fingerprint": manifest.fingerprint,
        "created_at": _utc_timestamp(),
        "artifacts": artifact_hashes,
        "inventory": inventory_hashes,
        "successor_request_fingerprint": transaction.get("request_fingerprint"),
        "successor_append_fingerprint": transaction.get("fingerprint"),
    }
    payload["fingerprint"] = fingerprint(payload)
    write_json_atomic(preparing / "transaction.json", payload)
    os.replace(preparing, root)


def _validate_committed_source_append_request(
    request: AutonomousEditRequest,
    addition: Mapping[str, Any],
    *,
    revision_root: Path,
) -> None:
    expected = str(addition.get("request_fingerprint") or "")
    if request.fingerprint == expected:
        return
    prior = load_autonomous_artifact(
        revision_root / "request.before.json", AutonomousEditRequest
    )
    supplements = tuple(
        AutonomousSourceRequest.from_dict(value)
        for value in addition.get("added_sources", ())
    )
    target = _request_with_appended_sources(prior, supplements)
    if target.fingerprint != expected:
        raise RuntimeError("committed source append target cannot be reconstructed")
    # A later legal append changes only the ordered sources tail.  Replaying an
    # older completed acquisition must remain idempotent when its exact target is
    # still the immutable prefix and every other request field is unchanged.
    request_payload = request.to_dict()
    target_payload = target.to_dict()
    for payload in (request_payload, target_payload):
        payload.pop("sources", None)
        payload.pop("fingerprint", None)
    legal_successor = (
        tuple(request.sources[: len(target.sources)]) == target.sources
        and len(request.sources) >= len(target.sources)
        and request_payload == target_payload
    )
    if not legal_successor:
        legal_successor = _audited_request_mutation_chain_connects(
            revision_root.parent.parent,
            target,
            request,
        )
    if not legal_successor:
        raise RuntimeError(
            "committed source append request fingerprint does not match the "
            "current request or a legal append-only successor"
        )
    required_before = addition.get("required_source_ids_before")
    required_after = addition.get("required_source_ids_after")
    if required_before is not None or required_after is not None:
        effective = _effective_required_source_ids(
            revision_root.parent.parent,
            request,
        )
        if (
            not isinstance(required_before, list)
            or not isinstance(required_after, list)
            or tuple(required_before) != effective
            or tuple(required_after) != effective
        ):
            raise RuntimeError("committed source append changed required source contract")


def _audited_request_mutation_chain_connects(
    output: Path,
    start: AutonomousEditRequest,
    target: AutonomousEditRequest,
) -> bool:
    """Verify an audited mix of appends and one-source replacements.

    A completed initial acquisition can later be followed by source repairs and
    material additions in either order.  Replaying that old handoff must accept
    the exact committed mutation chain instead of requiring every later change
    to be only an append or only a replacement.
    """

    transitions: dict[str, AutonomousEditRequest] = {}

    def add_transition(
        before: AutonomousEditRequest,
        after: AutonomousEditRequest,
    ) -> None:
        existing = transitions.get(before.fingerprint)
        if existing is not None and existing.fingerprint != after.fingerprint:
            raise RuntimeError("request mutation audit contains a divergent branch")
        transitions[before.fingerprint] = after

    append_roots = (
        (output / "acquisition_sync", "handoff_*"),
        (output / "material_revisions", "round_*"),
    )
    for root, pattern in append_roots:
        if not root.is_dir():
            continue
        for revision in root.glob(pattern):
            transaction_path = revision / "addition.transaction.json"
            before_path = revision / "request.before.json"
            committed_path = revision / "addition.json"
            if not all(
                path.is_file()
                for path in (transaction_path, before_path, committed_path)
            ):
                continue
            transaction = _validated_source_append_record(transaction_path)
            before = load_autonomous_artifact(
                before_path, AutonomousEditRequest
            )
            if transaction.get("prior_request_fingerprint") != before.fingerprint:
                raise RuntimeError("source append audit does not match its prior request")
            supplements = tuple(
                AutonomousSourceRequest.from_dict(value)
                for value in transaction.get("added_sources", ())
            )
            after = _request_with_appended_sources(before, supplements)
            if transaction.get("request_fingerprint") != after.fingerprint:
                raise RuntimeError("source append target cannot be reconstructed")
            add_transition(before, after)

    replacement_root = output / "source_replacements"
    if replacement_root.is_dir():
        for revision in replacement_root.iterdir():
            transaction_path = revision / "replacement.transaction.json"
            before_path = revision / "request.before.json"
            after_path = revision / "request.after.json"
            if not all(
                path.is_file()
                for path in (transaction_path, before_path, after_path)
            ):
                continue
            transaction = _validated_source_append_record(transaction_path)
            before = load_autonomous_artifact(before_path, AutonomousEditRequest)
            after = load_autonomous_artifact(after_path, AutonomousEditRequest)
            source_id = str(transaction.get("source_id") or "")
            if (
                transaction.get("schema_version") != "1.0.0"
                or transaction.get("status") != "committed"
                or not source_id
                or transaction.get("prior_request_fingerprint") != before.fingerprint
                or transaction.get("request_fingerprint") != after.fingerprint
            ):
                raise RuntimeError("source replacement audit does not match its requests")
            prior_source = AutonomousSourceRequest.from_dict(
                transaction.get("prior_source") or {}
            )
            replacement_source = AutonomousSourceRequest.from_dict(
                transaction.get("replacement_source") or {}
            )
            before_by_id = {value.source_id: value for value in before.sources}
            if (
                prior_source.source_id != source_id
                or replacement_source.source_id != source_id
                or before_by_id.get(source_id) != prior_source
            ):
                raise RuntimeError(
                    "source replacement audit has an invalid source transition"
                )
            reconstructed = replace(
                before,
                sources=tuple(
                    replacement_source if value.source_id == source_id else value
                    for value in before.sources
                ),
            )
            if reconstructed != after:
                raise RuntimeError("source replacement target cannot be reconstructed")
            add_transition(before, after)

    current = start
    seen: set[str] = set()
    while current.fingerprint != target.fingerprint:
        if current.fingerprint in seen:
            raise RuntimeError("request mutation audit contains a cycle")
        seen.add(current.fingerprint)
        successor = transitions.get(current.fingerprint)
        if successor is None:
            return False
        current = successor
    return True


def _audited_source_replacement_chain_connects(
    output: Path,
    start: AutonomousEditRequest,
    target: AutonomousEditRequest,
) -> bool:
    """Verify that committed one-source replacements connect two requests."""

    replacement_root = output / "source_replacements"
    if not replacement_root.is_dir():
        return False
    transitions: dict[str, AutonomousEditRequest] = {}
    for revision in replacement_root.iterdir():
        transaction_path = revision / "replacement.transaction.json"
        before_path = revision / "request.before.json"
        after_path = revision / "request.after.json"
        if not all(path.is_file() for path in (transaction_path, before_path, after_path)):
            continue
        transaction = _validated_source_append_record(transaction_path)
        before = load_autonomous_artifact(before_path, AutonomousEditRequest)
        after = load_autonomous_artifact(after_path, AutonomousEditRequest)
        source_id = str(transaction.get("source_id") or "")
        if (
            transaction.get("schema_version") != "1.0.0"
            or transaction.get("status") != "committed"
            or not source_id
            or transaction.get("prior_request_fingerprint") != before.fingerprint
            or transaction.get("request_fingerprint") != after.fingerprint
        ):
            raise RuntimeError("source replacement audit does not match its requests")
        prior_source = AutonomousSourceRequest.from_dict(
            transaction.get("prior_source") or {}
        )
        replacement_source = AutonomousSourceRequest.from_dict(
            transaction.get("replacement_source") or {}
        )
        before_by_id = {value.source_id: value for value in before.sources}
        if (
            prior_source.source_id != source_id
            or replacement_source.source_id != source_id
            or before_by_id.get(source_id) != prior_source
        ):
            raise RuntimeError("source replacement audit has an invalid source transition")
        reconstructed = replace(
            before,
            sources=tuple(
                replacement_source if value.source_id == source_id else value
                for value in before.sources
            ),
        )
        if reconstructed != after:
            raise RuntimeError("source replacement target cannot be reconstructed")
        prior_fingerprint = before.fingerprint
        existing = transitions.get(prior_fingerprint)
        if existing is not None and existing.fingerprint != after.fingerprint:
            raise RuntimeError("source replacement audit contains a divergent branch")
        transitions[prior_fingerprint] = after

    current = start
    seen: set[str] = set()
    while current.fingerprint != target.fingerprint:
        if current.fingerprint in seen:
            raise RuntimeError("source replacement audit contains a cycle")
        seen.add(current.fingerprint)
        successor = transitions.get(current.fingerprint)
        if successor is None:
            return False
        current = successor
    return True


def _material_append_summary(transaction: Mapping[str, Any]) -> dict[str, Any]:
    summary: dict[str, Any] = {
        "schema_version": "1.0.0",
        "transaction_kind": "material_feedback",
        "requested_sources": [
            dict(value) for value in transaction.get("requested_sources", ())
        ],
        "round": int(transaction["sequence"]),
        "prior_request_fingerprint": transaction["prior_request_fingerprint"],
        "request_fingerprint": transaction["request_fingerprint"],
        "required_source_ids_before": list(
            transaction.get("required_source_ids_before", ())
        ),
        "required_source_ids_after": list(
            transaction.get("required_source_ids_after", ())
        ),
        "retained_source_count": int(transaction["retained_source_count"]),
        "added_sources": [
            dict(value) for value in transaction.get("added_sources", ())
        ],
        "source_beat_bindings": {
            str(source_id): [str(beat_id) for beat_id in beat_ids]
            for source_id, beat_ids in dict(
                transaction.get("source_beat_bindings", {})
            ).items()
        },
        "material_binding_authority": dict(
            transaction.get("material_binding_authority", {})
        ),
        "rejected_near_duplicate_sources": [
            dict(value)
            for value in transaction.get("rejected_near_duplicate_sources", ())
        ],
        "cache_policy": "retain existing per-source analysis and semantic caches",
    }
    summary["fingerprint"] = fingerprint(summary)
    return summary


def _acquisition_append_summary(transaction: Mapping[str, Any]) -> dict[str, Any]:
    summary: dict[str, Any] = {
        "schema_version": "1.0.0",
        "transaction_kind": "acquisition_sync",
        "requested_sources": [
            dict(value) for value in transaction.get("requested_sources", ())
        ],
        "status": "synced",
        "handoff": int(transaction["sequence"]),
        "prior_request_fingerprint": transaction["prior_request_fingerprint"],
        "request_fingerprint": transaction["request_fingerprint"],
        "required_source_ids_before": list(
            transaction.get("required_source_ids_before", ())
        ),
        "required_source_ids_after": list(
            transaction.get("required_source_ids_after", ())
        ),
        "retained_source_count": int(transaction["retained_source_count"]),
        "added_sources": [
            dict(value) for value in transaction.get("added_sources", ())
        ],
        "rejected_near_duplicate_sources": [
            dict(value)
            for value in transaction.get("rejected_near_duplicate_sources", ())
        ],
        "cache_policy": "retain existing per-source analysis and semantic caches",
        "consumes_material_feedback_round": False,
    }
    summary["fingerprint"] = fingerprint(summary)
    return summary


def next_material_acquisition_round(output_root: Path | str) -> int:
    """Return the next durable source-acquisition round.

    Planner reports, local retrieval retries, script adaptations, and process
    resumes do not consume this budget. Only a validated, committed material
    append does. One unfinished successor remains recoverable at its reserved
    sequence number.
    """

    output = Path(output_root).expanduser().resolve()
    revisions_root = output / "material_revisions"
    if not revisions_root.is_dir():
        return 1
    pattern = re.compile(r"round_(\d+)$")
    committed: list[int] = []
    unfinished: list[int] = []
    for path in revisions_root.iterdir():
        match = pattern.fullmatch(path.name) if path.is_dir() else None
        if match is None:
            continue
        index = int(match.group(1))
        addition_path = path / "addition.json"
        if not addition_path.is_file():
            unfinished.append(index)
            continue
        try:
            addition = load_json(addition_path)
        except (OSError, TypeError, ValueError) as exc:
            raise RuntimeError(
                f"material feedback revision audit is unreadable: {addition_path}"
            ) from exc
        if not isinstance(addition, Mapping):
            raise RuntimeError(
                f"material feedback revision audit is malformed: {addition_path}"
            )
        declared = addition.get("fingerprint")
        body = {key: value for key, value in addition.items() if key != "fingerprint"}
        try:
            declared_round = int(addition.get("round"))
        except (TypeError, ValueError) as exc:
            raise RuntimeError(
                f"material feedback revision audit has an invalid round: {addition_path}"
            ) from exc
        if (
            addition.get("transaction_kind") != "material_feedback"
            or declared_round != index
            or not isinstance(declared, str)
            or declared != fingerprint(body)
        ):
            raise RuntimeError(
                f"material feedback revision audit failed validation: {addition_path}"
            )
        committed.append(index)
    committed.sort()
    unfinished.sort()
    if len(unfinished) > 1:
        raise RuntimeError(
            "multiple unfinished material feedback revisions require manual audit"
        )
    expected_committed = list(range(1, len(committed) + 1))
    if committed != expected_committed:
        raise RuntimeError(
            "material feedback revision journal is not a contiguous sequence"
        )
    next_index = len(committed) + 1
    if unfinished and unfinished != [next_index]:
        raise RuntimeError(
            "unfinished material feedback revision is not the next durable round"
        )
    return next_index


def append_autonomous_material_sources(
    output_root: Path | str,
    source_paths: Sequence[Path | str],
    *,
    material_feedback_report: Mapping[str, Any] | None = None,
    youtube_candidate_selection: Mapping[str, Any] | None = None,
    material_feedback_max_rounds: int | None = None,
) -> dict[str, Any]:
    """Append verified footage while retaining per-source analysis caches."""

    output = Path(output_root).expanduser().resolve()
    request_path = output / "request.json"
    request = load_autonomous_artifact(request_path, AutonomousEditRequest)
    if request.material_feedback_policy != "adaptive":
        raise ValueError("supplemental material requires adaptive material feedback")
    if (material_feedback_report is None) != (
        youtube_candidate_selection is None
    ):
        raise ValueError(
            "automatic material binding requires both the feedback report and "
            "YouTube candidate selection"
        )
    paths = tuple(Path(value).expanduser().resolve() for value in source_paths)
    if not paths:
        raise ValueError("add-material requires at least one source path")
    if any(not value.is_file() for value in paths):
        missing = [str(value) for value in paths if not value.is_file()]
        raise FileNotFoundError("supplemental source does not exist: " + ", ".join(missing))
    requested_rows = _source_append_requested_rows(paths)
    # Preserve every signed local action before source append archives its context.
    from .material_feedback_handoff import register_reports
    register_reports(output)
    revisions_root = output / "material_revisions"
    state, revision_root, round_index, prior_record = (
        _source_append_revision_state(
            revisions_root,
            prefix="round_",
            transaction_kind="material_feedback",
            requested_rows=requested_rows,
        )
    )
    _cleanup_legacy_source_append_temps(revision_root)
    if state == "committed":
        assert prior_record is not None
        _validate_committed_source_append_request(
            request, prior_record, revision_root=revision_root
        )
        return dict(prior_record)
    if state == "pending":
        assert prior_record is not None
        _commit_source_append_transaction(
            output=output,
            request_path=request_path,
            revision_root=revision_root,
            transaction=prior_record,
        )
        summary = _material_append_summary(prior_record)
        write_json_atomic(revision_root / "addition.json", summary)
        return summary
    round_limit = int(
        request.material_feedback_max_rounds
        if material_feedback_max_rounds is None
        else material_feedback_max_rounds
    )
    if not 1 <= round_limit <= 5:
        raise ValueError("material feedback source-expansion limit must be in [1, 5]")
    if round_index > round_limit:
        raise RuntimeError("material feedback source-expansion limit exhausted")

    legacy_half_commit = False
    binding_source_count = len(request.sources)
    before_path = revision_root / "request.before.json"
    if state == "reserved" and before_path.is_file():
        prior = load_autonomous_artifact(before_path, AutonomousEditRequest)
        legacy_half_commit = prior.fingerprint != request.fingerprint
        if legacy_half_commit:
            binding_source_count = len(prior.sources)
    existing_paths = {
        os.path.normcase(os.path.normpath(value.source_path)) for value in request.sources
    }
    if not legacy_half_commit and any(
        os.path.normcase(os.path.normpath(str(value))) in existing_paths
        for value in paths
    ):
        raise ValueError("supplemental source is already present in the request")
    accepted_paths, rejected_near_duplicates = (
        (paths, [])
        if legacy_half_commit
        else _exclude_near_duplicate_youtube_titles(request, paths)
    )
    if not accepted_paths:
        raise ValueError(
            "supplemental sources are near-duplicate YouTube titles already present "
            "in the request"
        )
    requested_hashes = {
        os.path.normcase(os.path.normpath(str(value["source_path"]))): str(
            value["sha256"]
        )
        for value in requested_rows
    }
    additions = tuple(
        (
            path,
            requested_hashes[
                os.path.normcase(os.path.normpath(str(path)))
            ],
        )
        for path in accepted_paths
    )
    path_bindings = _automatic_material_path_beat_bindings(
        output,
        round_index,
        accepted_paths,
        material_feedback_report=material_feedback_report,
        youtube_candidate_selection=youtube_candidate_selection,
    )
    material_binding_authority: dict[str, Any] = {}
    if material_feedback_report is not None:
        assert youtube_candidate_selection is not None
        selection_body = {
            key: value
            for key, value in youtube_candidate_selection.items()
            if key != "fingerprint"
        }
        material_binding_authority = {
            "handoff": "typed_exception_and_acquisition_result",
            "reported_material_feedback_round": int(
                material_feedback_report["round"]
            ),
            "material_feedback_report_fingerprint": str(
                material_feedback_report["fingerprint"]
            ),
            "youtube_candidate_selection_fingerprint": fingerprint(
                selection_body
            ),
        }
    source_beat_bindings = {
        f"source_{offset:03d}": list(path_bindings.get(path, ()))
        for offset, path in enumerate(accepted_paths, binding_source_count + 1)
        if path_bindings.get(path)
    }
    # IDs are positional, not semantic identities. A later decomposition may
    # reuse v02 for a different story. Seal what actually requested the footage.
    binding_contracts: dict[str, str] = {}
    for name in (("narrative_beats.json", "visual_beats.json") if source_beat_bindings else ()):
        beat_path = output / name
        if beat_path.is_file():
            document = NarrativeBeatDocument.from_dict(load_json(beat_path))
            binding_contracts.update({
                beat.beat_id: _material_beat_contract_fingerprint(beat)
                for beat in document.beats
            })
    material_binding_authority["beat_contract_fingerprints"] = {
        beat_id: binding_contracts[beat_id]
        for beat_ids in source_beat_bindings.values()
        for beat_id in beat_ids if beat_id in binding_contracts
    }
    transaction = _prepare_source_append_transaction(
        output=output,
        request=request,
        request_path=request_path,
        revision_root=revision_root,
        sequence=round_index,
        transaction_kind="material_feedback",
        requested_rows=requested_rows,
        additions=additions,
        rejected_near_duplicates=rejected_near_duplicates,
        source_beat_bindings=source_beat_bindings,
        material_binding_authority=material_binding_authority,
    )
    _commit_source_append_transaction(
        output=output,
        request_path=request_path,
        revision_root=revision_root,
        transaction=transaction,
    )
    summary = _material_append_summary(transaction)
    write_json_atomic(revision_root / "addition.json", summary)
    return summary


def _narration_synthesis_input_fingerprint(
    *,
    script_fingerprint: str,
    provider_identity: Mapping[str, Any],
    target_duration: float,
    canonical_narration_id: str | None,
    canonical_full_text_sha256: str | None,
    override_sha256: str | None,
    delivery_direction_fingerprint: str | None = None,
) -> str:
    """Bind reusable TTS bytes to the exact canonical spoken narration."""

    payload: dict[str, Any] = {
        "script_fingerprint": script_fingerprint,
        "provider": dict(provider_identity),
        "target_duration": float(target_duration),
        "canonical_narration_id": canonical_narration_id,
        "canonical_full_text_sha256": canonical_full_text_sha256,
        "override_sha256": override_sha256,
    }
    if delivery_direction_fingerprint is not None:
        payload["delivery_direction_fingerprint"] = (
            delivery_direction_fingerprint
        )
    return fingerprint(payload)


def _narration_delivery_direction_input_fingerprint(
    *,
    request_fingerprint: str,
    script_fingerprint: str,
    planning_provider_identity: Mapping[str, Any],
    tts_provider_identity: Mapping[str, Any],
    language: str,
    style: str,
    target_duration: float,
) -> str:
    return fingerprint(
        {
            "policy_version": MINIMAX_NARRATION_DELIVERY_POLICY_VERSION,
            "request_fingerprint": request_fingerprint,
            "script_fingerprint": script_fingerprint,
            "planning_provider": dict(planning_provider_identity),
            "tts_provider": dict(tts_provider_identity),
            "language": language,
            "style": style,
            "target_duration": float(target_duration),
        }
    )


def _reusable_narration_delivery_direction(
    artifact: Mapping[str, Any] | None,
    *,
    expected_input_fingerprint: str,
) -> dict[str, Any] | None:
    if not isinstance(artifact, Mapping):
        return None
    raw = artifact.get("delivery_direction")
    if not isinstance(raw, Mapping):
        return None
    direction = dict(raw)
    if (
        direction.get("schema_version") != "1.0.0"
        or direction.get("policy_version")
        != MINIMAX_NARRATION_DELIVERY_POLICY_VERSION
        or direction.get("input_fingerprint") != expected_input_fingerprint
        or not isinstance(direction.get("selection"), Mapping)
        or direction.get("fingerprint")
        != fingerprint(
            {
                key: value
                for key, value in direction.items()
                if key != "fingerprint"
            }
        )
    ):
        return None
    return direction


def sync_autonomous_acquisition_sources(
    output_root: Path | str,
    source_paths: Sequence[Path | str],
) -> dict[str, Any]:
    """Merge a completed acquisition into the request without spending a feedback round.

    This is the durable handoff between the acquisition state machine and the main
    editing pipeline.  It is intentionally idempotent so a process may crash after
    download completion and safely repeat the handoff on ``resume``.
    """

    output = Path(output_root).expanduser().resolve()
    request_path = output / "request.json"
    request = load_autonomous_artifact(request_path, AutonomousEditRequest)
    paths = tuple(Path(value).expanduser().resolve() for value in source_paths)
    if not paths:
        raise ValueError("acquisition handoff requires at least one verified source")
    missing = [str(value) for value in paths if not value.is_file()]
    if missing:
        raise FileNotFoundError(
            "acquisition source does not exist: " + ", ".join(missing)
        )
    requested_rows = _source_append_requested_rows(paths)
    revisions_root = output / "acquisition_sync"
    state, revision_root, handoff_index, prior_record = (
        _source_append_revision_state(
            revisions_root,
            prefix="handoff_",
            transaction_kind="acquisition_sync",
            requested_rows=requested_rows,
        )
    )
    _cleanup_legacy_source_append_temps(revision_root)
    if state == "committed":
        assert prior_record is not None
        _validate_committed_source_append_request(
            request, prior_record, revision_root=revision_root
        )
        return {
            "schema_version": "1.0.0",
            "status": "already_synced",
            "request_fingerprint": request.fingerprint,
            "retained_source_count": len(request.sources),
            "added_sources": [],
            "rejected_near_duplicate_sources": list(
                prior_record.get("rejected_near_duplicate_sources", ())
            ),
            "consumes_material_feedback_round": False,
        }
    if state == "pending":
        assert prior_record is not None
        _commit_source_append_transaction(
            output=output,
            request_path=request_path,
            revision_root=revision_root,
            transaction=prior_record,
        )
        summary = _acquisition_append_summary(prior_record)
        write_json_atomic(revision_root / "addition.json", summary)
        return summary

    legacy_half_commit = False
    before_path = revision_root / "request.before.json"
    if state == "reserved" and before_path.is_file():
        prior = load_autonomous_artifact(before_path, AutonomousEditRequest)
        legacy_half_commit = prior.fingerprint != request.fingerprint

    existing_paths = {
        os.path.normcase(os.path.normpath(value.source_path)) for value in request.sources
    }
    existing_hashes = {value.sha256 for value in request.sources}
    filtered_paths, rejected_near_duplicates = (
        (paths, [])
        if legacy_half_commit
        else _exclude_near_duplicate_youtube_titles(request, paths)
    )
    additions: list[tuple[Path, str]] = []
    seen_paths = set(existing_paths)
    seen_hashes = set(existing_hashes)
    requested_hashes = {
        os.path.normcase(os.path.normpath(str(value["source_path"]))): str(
            value["sha256"]
        )
        for value in requested_rows
    }
    for path in filtered_paths:
        normalized = os.path.normcase(os.path.normpath(str(path)))
        media_hash = requested_hashes[normalized]
        if not legacy_half_commit and (
            normalized in seen_paths or media_hash in seen_hashes
        ):
            continue
        additions.append((path, media_hash))
        seen_paths.add(normalized)
        seen_hashes.add(media_hash)

    if not additions:
        return {
            "schema_version": "1.0.0",
            "status": "already_synced",
            "request_fingerprint": request.fingerprint,
            "retained_source_count": len(request.sources),
            "added_sources": [],
            "rejected_near_duplicate_sources": rejected_near_duplicates,
            "consumes_material_feedback_round": False,
        }

    transaction = _prepare_source_append_transaction(
        output=output,
        request=request,
        request_path=request_path,
        revision_root=revision_root,
        sequence=handoff_index,
        transaction_kind="acquisition_sync",
        requested_rows=requested_rows,
        additions=additions,
        rejected_near_duplicates=rejected_near_duplicates,
    )
    _commit_source_append_transaction(
        output=output,
        request_path=request_path,
        revision_root=revision_root,
        transaction=transaction,
    )
    summary = _acquisition_append_summary(transaction)
    write_json_atomic(revision_root / "addition.json", summary)
    return summary


def _exclude_near_duplicate_youtube_titles(
    request: AutonomousEditRequest,
    paths: Sequence[Path],
) -> tuple[tuple[Path, ...], list[dict[str, str]]]:
    """Reject alternate uploads whose normalized YouTube title already exists.

    SHA-256 catches byte-identical files but not the common case where the same
    trailer is re-encoded by another channel.  YouTube asset names retain both
    the video ID and title, so an exact normalized-title match (ignoring only the
    non-semantic token ``official``) is a conservative pre-analysis duplicate
    signal.  Distinct trailers such as a reveal and a launch trailer remain
    distinct.
    """

    seen: dict[str, str] = {}
    for source in request.sources:
        identity = _youtube_title_identity(Path(source.source_path))
        if identity is not None:
            seen.setdefault(identity, source.source_id)
    accepted: list[Path] = []
    rejected: list[dict[str, str]] = []
    for path in paths:
        identity = _youtube_title_identity(path)
        duplicate_source_id = seen.get(identity) if identity is not None else None
        if duplicate_source_id is not None:
            rejected.append(
                {
                    "path": str(path),
                    "title_identity": identity,
                    "duplicates_source_id": duplicate_source_id,
                }
            )
            continue
        accepted.append(path)
        if identity is not None:
            seen[identity] = "same_acquisition_batch"
    return tuple(accepted), rejected


def _youtube_title_identity(path: Path) -> str | None:
    match = re.fullmatch(
        r"youtube_[A-Za-z0-9_-]{11}_(.+)",
        path.stem,
        flags=re.IGNORECASE,
    )
    if match is None:
        return None
    tokens = [
        value
        for value in re.findall(r"[a-z0-9]+", match.group(1).casefold())
        if value != "official"
    ]
    # Download providers sometimes fall back to names such as ``video.mp4``.
    # Those placeholders contain no title identity at all; treating them as a
    # match discards unrelated videos solely because both providers lost their
    # metadata. Byte hashes and YouTube IDs still protect exact duplicates.
    generic_tokens = {
        "4k",
        "8k",
        "clip",
        "download",
        "footage",
        "hd",
        "source",
        "uhd",
        "untitled",
        "video",
        "youtube",
    }
    if not tokens or set(tokens).issubset(generic_tokens):
        return None
    return " ".join(tokens) or None


def _automatic_material_path_beat_bindings(
    output: Path,
    round_index: int,
    paths: Sequence[Path],
    *,
    material_feedback_report: Mapping[str, Any] | None = None,
    youtube_candidate_selection: Mapping[str, Any] | None = None,
) -> dict[Path, tuple[str, ...]]:
    """Bind each automatic download only to beats from its matched query."""

    report_path = output / "material_feedback_report.json"
    selection_path = (
        output
        / "material_acquisition"
        / f"round_{round_index:03d}"
        / "web_acquisition"
        / "youtube_candidate_selection.json"
    )
    explicit_report = material_feedback_report is not None
    explicit_selection = youtube_candidate_selection is not None
    if explicit_report != explicit_selection:
        raise ValueError(
            "automatic material binding requires both explicit authority payloads"
        )
    if explicit_report:
        if not isinstance(material_feedback_report, Mapping):
            raise ValueError("explicit material feedback report must be an object")
        report = dict(material_feedback_report)
    else:
        if not report_path.is_file():
            return {}
        try:
            report = load_json(report_path)
        except (OSError, TypeError, ValueError):
            return {}
    if explicit_selection:
        if not isinstance(youtube_candidate_selection, Mapping):
            raise ValueError("explicit YouTube candidate selection must be an object")
        selection = dict(youtube_candidate_selection)
    else:
        if not selection_path.is_file():
            return {}
        try:
            selection = load_json(selection_path)
        except (OSError, TypeError, ValueError):
            return {}
    if (
        not isinstance(report, Mapping)
        or not isinstance(selection, Mapping)
    ):
        return {}
    # Legacy/manual callers still resolve both sidecars by append round.  The
    # automatic CLI passes the typed exception payload explicitly because a
    # completed-generation rollback may remove the root report or restore a
    # cached report whose declared round predates the durable append journal.
    if not explicit_report and int(report.get("round") or 0) != round_index:
        return {}
    if explicit_report:
        declared = report.get("fingerprint")
        report_body = {
            key: value for key, value in report.items() if key != "fingerprint"
        }
        try:
            reported_round = int(report.get("round"))
        except (TypeError, ValueError) as exc:
            raise ValueError(
                "explicit material feedback report has an invalid round"
            ) from exc
        if (
            not isinstance(declared, str)
            or declared != fingerprint(report_body)
            or reported_round < 1
            or report.get("requires_supplement") is not True
        ):
            raise ValueError(
                "explicit material feedback report failed authority validation"
            )
        selection_declared = selection.get("fingerprint")
        if selection_declared is not None:
            selection_body = {
                key: value
                for key, value in selection.items()
                if key != "fingerprint"
            }
            if (
                not isinstance(selection_declared, str)
                or selection_declared != fingerprint(selection_body)
            ):
                raise ValueError(
                    "explicit YouTube candidate selection fingerprint mismatch"
                )
    beats_by_query_sets: dict[str, set[str]] = {}
    for row in report.get("supplement_queries", ()):
        if not isinstance(row, Mapping):
            continue
        query = str(row.get("query") or "").strip()
        beat_ids = tuple(str(value) for value in row.get("beat_ids", ()) if str(value))
        if query and beat_ids:
            beats_by_query_sets.setdefault(query, set()).update(beat_ids)
    beats_by_query = {
        query: tuple(sorted(beat_ids))
        for query, beat_ids in beats_by_query_sets.items()
    }
    if explicit_report and not beats_by_query:
        raise ValueError(
            "explicit material feedback report contains no bindable queries"
        )
    # Search retries may replace a timed-out query with a shorter, model-authored
    # equivalent. Candidate rows correctly retain the effective (repaired) query,
    # while the signed material report retains the original query. Preserve the
    # audited repair edge here so downloaded media still binds to the beat that
    # requested it; never infer aliases from text similarity.
    from auto_video.web_search.acquisition_query_recovery import audited_material_query_aliases
    query_aliases = audited_material_query_aliases(tuple(beats_by_query), selection_path.parent)
    queries_by_video_id: dict[str, tuple[str, ...]] = {}
    for row in selection.get("selected", ()):
        if not isinstance(row, Mapping):
            continue
        video_id = str(row.get("video_id") or "")
        matched = tuple(
            query_aliases.get(str(value), str(value))
            for value in row.get("matched_queries", ())
            if str(value)
        )
        if video_id and matched:
            if explicit_selection and (
                video_id in queries_by_video_id
                or any(query not in beats_by_query for query in matched)
            ):
                raise ValueError(
                    "explicit YouTube candidate selection is inconsistent with "
                    "the material feedback queries"
                )
            queries_by_video_id[video_id] = matched
    if explicit_selection:
        declared_ids = tuple(
            str(value) for value in selection.get("selected_video_ids", ())
        )
        selected_ids = tuple(queries_by_video_id)
        if declared_ids and declared_ids != selected_ids:
            raise ValueError(
                "explicit YouTube candidate selection ID inventory changed"
            )
    bindings: dict[Path, tuple[str, ...]] = {}
    for path in paths:
        match = re.match(
            r"youtube_([A-Za-z0-9_-]{11})_",
            path.name,
            flags=re.IGNORECASE,
        )
        if match is None:
            continue
        beat_ids = {
            beat_id
            for query in queries_by_video_id.get(match.group(1), ())
            for beat_id in beats_by_query.get(query, ())
        }
        if beat_ids:
            bindings[path] = tuple(sorted(beat_ids))
    if explicit_selection and len(bindings) != len(paths):
        missing = [str(path) for path in paths if path not in bindings]
        raise ValueError(
            "explicit automatic material selection cannot bind downloaded paths: "
            + ", ".join(missing)
        )
    return bindings


class AutonomousMultiSourceAgent:
    def __init__(
        self,
        request: AutonomousEditRequest,
        output_root: Path | str,
        *,
        providers: AutonomousAgentProviders,
        ffmpeg_path: Path | str,
        ffprobe_path: Path | str,
        allow_drawtext_fallback: bool = False,
        render_config: Mapping[str, Any] | None = None,
        protect_completed_generation: bool = True,
        sol_max_concurrent_requests: int = DEFAULT_SOL_MAX_CONCURRENT_REQUESTS,
        structured_request_limiter: SharedPhysicalRequestLimiter | None = None,
        material_acquisition_authorized: bool = False,
        material_feedback_max_rounds: int | None = None,
        chapter_transition_cards_enabled: bool = False,
        background_music_enabled: bool = False,
        background_music_acquisition_config: YouTubeAcquisitionConfig | None = None,
        foley_enabled: bool = False,
        slow_motion_enabled: bool = False,
    ) -> None:
        if not isinstance(request, AutonomousEditRequest):
            raise ValueError("autonomous agent requires AutonomousEditRequest")
        providers.validate(request.mode)
        self.request = request
        self.output = Path(output_root).expanduser().resolve()
        self.providers = providers
        self.ffmpeg = Path(ffmpeg_path).expanduser().resolve()
        self.ffprobe = Path(ffprobe_path).expanduser().resolve()
        if not self.ffmpeg.is_file() or not self.ffprobe.is_file():
            raise FileNotFoundError("autonomous agent requires explicit FFmpeg and FFprobe")
        self.allow_drawtext_fallback = allow_drawtext_fallback
        self.render_config = dict(render_config or {"width": 1920, "height": 1080, "fps": 30.0})
        if not (
            1
            <= int(sol_max_concurrent_requests)
            <= MAX_SOL_MAX_CONCURRENT_REQUESTS
        ):
            raise ValueError(
                "Sol max_concurrent_requests must be in "
                f"[1, {MAX_SOL_MAX_CONCURRENT_REQUESTS}]"
            )
        self.sol_max_concurrent_requests = int(sol_max_concurrent_requests)
        self.structured_request_limiter = structured_request_limiter
        if not isinstance(material_acquisition_authorized, bool):
            raise ValueError("material_acquisition_authorized must be a boolean")
        self.material_acquisition_authorized = material_acquisition_authorized
        self.material_feedback_max_rounds = int(
            request.material_feedback_max_rounds
            if material_feedback_max_rounds is None
            else material_feedback_max_rounds
        )
        if not 1 <= self.material_feedback_max_rounds <= 5:
            raise ValueError("material_feedback_max_rounds must be in [1, 5]")
        if not isinstance(chapter_transition_cards_enabled, bool):
            raise ValueError("chapter_transition_cards_enabled must be a boolean")
        self.chapter_transition_cards_enabled = chapter_transition_cards_enabled
        if not isinstance(background_music_enabled, bool):
            raise ValueError("background_music_enabled must be a boolean")
        self.background_music_enabled = background_music_enabled
        if not isinstance(foley_enabled, bool):
            raise ValueError("foley_enabled must be a boolean")
        self.foley_enabled = foley_enabled
        if not isinstance(slow_motion_enabled, bool):
            raise ValueError("slow_motion_enabled must be a boolean")
        self.slow_motion_enabled = slow_motion_enabled
        self.background_music_acquisition_config = (
            background_music_acquisition_config or YouTubeAcquisitionConfig(
                max_results_per_query=8,
                max_downloads=1,
                min_duration_seconds=30.0,
                max_duration_seconds=3600.0,
                max_height=360,
                max_file_size_bytes=160 * 1024 * 1024,
                # Music queries are alternative descriptions for one track.
                # One bounded retry is enough; successful sibling queries may
                # supply the single required download without delaying render
                # through the full material-search backoff schedule.
                search_retry_delays_seconds=(10.0,),
            )
        )
        self.background_music_acquisition_config.validate()
        self.output.mkdir(parents=True, exist_ok=True)
        self.request_path = self.output / "request.json"
        self.manifest_path = self.output / "agent_run_manifest.json"
        self.repair_path = self.output / "agent_repair_history.json"
        self.capacity_repair_path = self.output / "evidence_capacity_repair_history.json"
        self.spec_path = self.output / "real_project.json"
        self._completed_run_transaction: dict[str, Any] | None = None
        self._protect_completed_generation = bool(protect_completed_generation)
        self._stages: dict[str, Any] = {}
        self._current_stage = "initialized"
        self._repair_history: list[dict[str, Any]] = []
        self._capacity_revisions: list[dict[str, Any]] = []
        self.required_source_ids: tuple[str, ...] = ()
        self._validate_override_integrity()
        self._recover_interrupted_completed_run_transaction()
        self._restore_checkpoint_state()
        self._write_or_validate_request()

    def _validate_override_integrity(self) -> None:
        for name, value in self.request.overrides.items():
            if value is None:
                continue
            path = Path(value)
            if not path.is_file():
                raise FileNotFoundError(f"autonomous {name} override does not exist: {path}")
            if sha256_file(path) != self.request.override_sha256s[name]:
                raise ValueError(f"autonomous {name} override fingerprint changed")

    def _recover_interrupted_completed_run_transaction(self) -> None:
        """Protect the last completed root generation before any resume writes.

        The output lock serializes writers, but it does not make the many plan,
        TTS, edit, and render files one filesystem transaction.  Preserve their
        preceding completed generation with independent byte copies before the
        constructor replaces the completed manifest with a running heartbeat.
        """

        self._cleanup_retired_completed_run_transactions()
        transaction_root = self.output / COMPLETED_RUN_TRANSACTION_DIR
        if transaction_root.is_dir():
            transaction = self._load_completed_run_transaction(
                transaction_root,
                allow_request_successor=True,
            )
            current = self._load_current_manifest_if_valid()
            baseline_fingerprint = str(transaction["completed_manifest_fingerprint"])
            successor = (
                transaction.get("request_fingerprint") != self.request.fingerprint
            )
            if successor:
                # A legal append deliberately archived the old manifest and request.
                # Keep the prior generation as the transaction baseline while the
                # successor request is planned; do not restore the old request into
                # the root or mistake its absent manifest for a crash.
                if current is not None and current.status == "completed":
                    self._validate_completed_generation(current)
                    self._retire_completed_run_transaction()
                    return
                if current is not None:
                    self._archive_failed_run_attempt_best_effort(
                        current,
                        transaction=transaction,
                        recovery_reason=(
                            "interrupted successor generation restored its preceding "
                            "completed media while retaining the appended request"
                        ),
                    )
                    self._restore_completed_run_transaction(
                        transaction,
                        preserve_successor_identity=True,
                    )
                self._completed_run_transaction = transaction
                return
            if current is not None and current.status == "completed":
                if current.fingerprint != baseline_fingerprint:
                    # The prior attempt committed its newer completed generation but
                    # died before deleting the rollback snapshot.  A validated
                    # completed manifest is the commit point; never roll it back.
                    self._validate_completed_generation(current)
                    self._retire_completed_run_transaction()
                else:
                    # A constructor may have crashed after mutating a managed
                    # checkpoint but before publishing the running heartbeat.
                    # The completed manifest alone is not a sufficient commit
                    # marker; compare the whole baseline inventory.
                    if not self._transaction_root_matches_baseline(transaction):
                        self._archive_failed_run_attempt_best_effort(
                            None,
                            transaction=transaction,
                            recovery_reason=(
                                "completed heartbeat survived but managed generation "
                                "files drifted before startup completed"
                            ),
                        )
                        self._restore_completed_run_transaction(transaction)
                    self._completed_run_transaction = transaction
                    return
            else:
                self._archive_failed_run_attempt_best_effort(
                    current,
                    transaction=transaction,
                    recovery_reason="interrupted process recovered at next startup",
                )
                self._restore_completed_run_transaction(transaction)
                self._completed_run_transaction = transaction
                return

    def _begin_completed_run_transaction(self) -> None:
        """Start rollback protection immediately before a full run/resume."""

        if not self._protect_completed_generation or self._completed_run_transaction is not None:
            return
        current = self._load_current_manifest_if_valid()
        if current is None or current.status != "completed":
            return
        self._validate_completed_generation(current)
        self._completed_run_transaction = self._snapshot_completed_run_transaction(current)

    def _load_current_manifest_if_valid(self) -> AgentRunManifest | None:
        if not self.manifest_path.is_file():
            return None
        manifest = load_autonomous_artifact(self.manifest_path, AgentRunManifest)
        if manifest.request_fingerprint != self.request.fingerprint:
            raise ValueError("agent manifest belongs to a different autonomous request")
        return manifest

    def _validate_completed_manifest_files(self, manifest: AgentRunManifest) -> None:
        if manifest.status != "completed":
            raise ValueError("completed run transaction requires a completed manifest")
        for relative, expected in manifest.artifacts.items():
            path = self.output / Path(*relative.split("/"))
            if not path.is_file() or sha256_file(path) != expected:
                raise ValueError(
                    "completed agent manifest artifact changed before resume: " + relative
                )

    def _validate_completed_generation(self, manifest: AgentRunManifest) -> None:
        """Reject a mixed-generation baseline before making it rollback-authoritative."""

        self._validate_completed_manifest_files(manifest)
        if manifest.gate_summary is None or not all(manifest.gate_summary.values()):
            raise ValueError("completed agent manifest does not contain passing gates")
        narration = self.output / "narration.wav"
        narration_artifact = self.output / "narration_artifact.json"
        if narration_artifact.is_file() and not narration.is_file():
            raise ValueError("completed generation has an incomplete narration binding")
        if narration.is_file() and narration_artifact.is_file():
            payload = load_json(narration_artifact)
            if (
                not isinstance(payload, Mapping)
                or payload.get("audio_sha256") != sha256_file(narration)
            ):
                raise ValueError("completed generation narration hash changed")
        media_path = self.output / "media_production" / "final.mp4"
        media_artifact_path = (
            self.output / "media_production" / "final_media_artifact.json"
        )
        if media_artifact_path.is_file() and not media_path.is_file():
            raise ValueError("completed generation has an incomplete final-media binding")
        if media_path.is_file() and media_artifact_path.is_file():
            media = load_multi_source_final_media_artifact(media_artifact_path)
            if (
                media.file_size != media_path.stat().st_size
                or media.sha256 != sha256_file(media_path)
            ):
                raise ValueError("completed generation final media hash changed")
        state_path = self.output / "real_production_build_state.json"
        if state_path.is_file() and narration.is_file():
            state = load_json(state_path)
            if (
                not isinstance(state, Mapping)
                or state.get("fingerprint")
                != fingerprint(
                    {key: value for key, value in state.items() if key != "fingerprint"}
                )
                or state.get("narration_sha256") != sha256_file(narration)
            ):
                raise ValueError("completed generation build-state binding changed")
            policy = validate_real_production_build_state_policy(
                state,
                expected_visual_profile=DEFAULT_PRODUCTION_VISUAL_PROFILE,
                allow_historical_selection_policy=True,
            )
            if policy.unique_qualified_shot_required:
                validate_unique_qualified_shot_assignment(
                    load_multi_source_assignment_plan(
                        self.output / "multi_source_assignment.json"
                    ),
                    policy,
                    phase="completed_generation",
                )

    def _managed_run_generation_paths(self) -> tuple[str, ...]:
        paths = {
            value
            for value in (*_RUN_MANIFEST_ARTIFACT_PATHS, *_RUN_GENERATION_EXTRA_FILES)
            if (self.output / Path(*value.split("/"))).is_file()
        }
        # Evidence packs are small generation-bound JSON files.  Deliberately do
        # not recurse through media_production, review, sources, or cache trees:
        # the canonical final files are listed above, while render intermediates,
        # contact-sheet images, source analysis, and semantic caches can be large.
        for directory in _RUN_GENERATION_SMALL_JSON_DIRECTORIES:
            root = self.output / directory
            if root.is_dir():
                paths.update(
                    path.relative_to(self.output).as_posix()
                    for path in root.glob("*.json")
                    if path.is_file()
                )
        return tuple(sorted(paths))

    def _managed_generation_inventory(self) -> tuple[str, ...]:
        paths = set(self._managed_run_generation_paths())
        for directory in _RUN_GENERATION_JOURNAL_DIRECTORIES:
            root = self.output / directory
            if not root.is_dir():
                continue
            paths.update(
                path.relative_to(self.output).as_posix()
                for path in root.rglob("*")
                if path.is_file()
            )
        return tuple(sorted(paths))

    @staticmethod
    def _journal_file_requires_copy(path: Path) -> bool:
        return (
            path.suffix.casefold() in _RUN_GENERATION_JOURNAL_COPY_SUFFIXES
            and path.stat().st_size <= _RUN_GENERATION_JOURNAL_COPY_MAX_BYTES
        )

    @staticmethod
    def _copy_generation_file(source: Path, destination: Path) -> None:
        destination.parent.mkdir(parents=True, exist_ok=True)
        # TTS providers are allowed to write narration.wav in place.  A hard-link
        # snapshot would therefore share the inode and silently corrupt the
        # rollback copy.  Use an independent byte copy for every generation file;
        # caches and immutable inputs are deliberately outside this transaction.
        shutil.copy2(source, destination)

    def _snapshot_completed_run_transaction(
        self, manifest: AgentRunManifest
    ) -> dict[str, Any]:
        root = self.output / COMPLETED_RUN_TRANSACTION_DIR
        preparing = self.output / f"{COMPLETED_RUN_TRANSACTION_DIR}.preparing"
        if preparing.exists():
            shutil.rmtree(preparing)
        artifact_root = preparing / "artifacts"
        artifact_hashes: dict[str, str] = {}
        inventory_hashes: dict[str, str] = {}
        for relative in self._managed_run_generation_paths():
            source = self.output / Path(*relative.split("/"))
            destination = artifact_root / Path(*relative.split("/"))
            self._copy_generation_file(source, destination)
            artifact_hashes[relative] = sha256_file(destination)
            inventory_hashes[relative] = artifact_hashes[relative]
        for relative in self._managed_generation_inventory():
            if relative in inventory_hashes:
                continue
            source = self.output / Path(*relative.split("/"))
            digest = sha256_file(source)
            inventory_hashes[relative] = digest
            if self._journal_file_requires_copy(source):
                destination = artifact_root / Path(*relative.split("/"))
                self._copy_generation_file(source, destination)
                artifact_hashes[relative] = digest
        if "agent_run_manifest.json" not in artifact_hashes:
            raise RuntimeError("completed run transaction lacks its manifest")
        transaction: dict[str, Any] = {
            "schema_version": "1.0.0",
            "policy_version": COMPLETED_RUN_TRANSACTION_POLICY_VERSION,
            "project_id": self.request.project_id,
            "request_fingerprint": self.request.fingerprint,
            "completed_manifest_fingerprint": manifest.fingerprint,
            "created_at": _utc_timestamp(),
            "artifacts": artifact_hashes,
            "inventory": inventory_hashes,
        }
        transaction["fingerprint"] = fingerprint(transaction)
        write_json_atomic(preparing / "transaction.json", transaction)
        os.replace(preparing, root)
        return transaction

    def _load_completed_run_transaction(
        self,
        root: Path,
        *,
        allow_request_successor: bool = False,
    ) -> dict[str, Any]:
        path = root / "transaction.json"
        payload = load_json(path)
        if not isinstance(payload, Mapping):
            raise ValueError("completed run transaction is malformed")
        transaction = dict(payload)
        declared = transaction.pop("fingerprint", None)
        if declared != fingerprint(transaction):
            raise ValueError("completed run transaction fingerprint mismatch")
        transaction["fingerprint"] = declared
        if (
            transaction.get("schema_version") != "1.0.0"
            or transaction.get("policy_version")
            != COMPLETED_RUN_TRANSACTION_POLICY_VERSION
            or transaction.get("project_id") != self.request.project_id
            or (
                transaction.get("request_fingerprint") != self.request.fingerprint
                and not (
                    allow_request_successor
                    and transaction.get("successor_request_fingerprint")
                    == self.request.fingerprint
                )
            )
            or not isinstance(transaction.get("artifacts"), Mapping)
            or not isinstance(transaction.get("inventory"), Mapping)
        ):
            raise ValueError("completed run transaction identity mismatch")
        for relative, expected in transaction["artifacts"].items():
            if not isinstance(relative, str) or not isinstance(expected, str):
                raise ValueError("completed run transaction artifact entry is malformed")
            source = root / "artifacts" / Path(*relative.split("/"))
            if not source.is_file() or sha256_file(source) != expected:
                raise ValueError(
                    "completed run transaction artifact hash mismatch: " + relative
                )
        for relative, expected in transaction["inventory"].items():
            if not isinstance(relative, str) or not isinstance(expected, str):
                raise ValueError("completed run transaction inventory entry is malformed")
        if not set(transaction["artifacts"]).issubset(transaction["inventory"]):
            raise ValueError("completed run transaction inventory is incomplete")
        return transaction

    def _transaction_root_matches_baseline(
        self, transaction: Mapping[str, Any]
    ) -> bool:
        inventory = dict(transaction["inventory"])
        current = set(self._managed_generation_inventory())
        if current != set(inventory):
            return False
        return all(
            sha256_file(self.output / Path(*relative.split("/"))) == expected
            for relative, expected in inventory.items()
        )

    def _restore_completed_run_transaction(
        self,
        transaction: Mapping[str, Any],
        *,
        preserve_successor_identity: bool = False,
    ) -> None:
        root = self.output / COMPLETED_RUN_TRANSACTION_DIR
        artifacts = dict(transaction["artifacts"])
        inventory = dict(transaction["inventory"])
        baseline_paths = set(inventory)
        rollback_directory_candidates: set[Path] = set()
        journal_roots = tuple(
            self.output / directory
            for directory in _RUN_GENERATION_JOURNAL_DIRECTORIES
        )
        for relative in reversed(self._managed_generation_inventory()):
            if preserve_successor_identity and relative in _SUCCESSOR_ROLLBACK_IDENTITY_PATHS:
                continue
            if relative in baseline_paths:
                continue
            target = self.output / Path(*relative.split("/"))
            target.unlink(missing_ok=True)
            for journal_root in journal_roots:
                parent = target.parent
                while parent == journal_root or journal_root in parent.parents:
                    rollback_directory_candidates.add(parent)
                    if parent == journal_root:
                        break
                    parent = parent.parent
        # The completed manifest is the commit marker, so restore every dependent
        # artifact first and publish the manifest last.
        ordered = [value for value in sorted(artifacts) if value != "agent_run_manifest.json"]
        ordered.append("agent_run_manifest.json")
        for relative in ordered:
            if preserve_successor_identity and relative in _SUCCESSOR_ROLLBACK_IDENTITY_PATHS:
                continue
            source = root / "artifacts" / Path(*relative.split("/"))
            destination = self.output / Path(*relative.split("/"))
            partial = destination.with_name(f".{destination.name}.run-rollback.partial")
            partial.unlink(missing_ok=True)
            self._copy_generation_file(source, partial)
            if sha256_file(partial) != artifacts[relative]:
                partial.unlink(missing_ok=True)
                raise ValueError("completed run rollback hash mismatch: " + relative)
            os.replace(partial, destination)
        # File inventory is the rollback authority. Remove only now-empty
        # journal directories reached through files deleted above; a directory
        # containing any baseline or unexpected file is preserved by rmdir().
        for directory in sorted(
            rollback_directory_candidates,
            key=lambda value: len(value.parts),
            reverse=True,
        ):
            try:
                if not _path_is_link_or_junction(directory):
                    directory.rmdir()
            except OSError:
                pass
        if preserve_successor_identity:
            request = load_autonomous_artifact(self.request_path, AutonomousEditRequest)
            if request.fingerprint != self.request.fingerprint:
                raise ValueError("successor rollback changed its appended request")
            return
        restored = load_autonomous_artifact(self.manifest_path, AgentRunManifest)
        if restored.fingerprint != transaction["completed_manifest_fingerprint"]:
            raise ValueError("completed run rollback restored the wrong manifest")
        if not self._transaction_root_matches_baseline(transaction):
            raise ValueError("completed run rollback did not restore its full inventory")

    @staticmethod
    def _completed_manifest_stage_fingerprint(
        manifest: AgentRunManifest,
        stage: str,
    ) -> str | None:
        row = manifest.stages.get(stage)
        if not isinstance(row, Mapping) or row.get("status") != "completed":
            return None
        declared = row.get("fingerprint")
        if not isinstance(declared, str) or declared != fingerprint(
            {key: value for key, value in row.items() if key != "fingerprint"}
        ):
            return None
        return declared

    def _snapshot_failed_run_resume_checkpoint(
        self,
        archive: Path,
        manifest: AgentRunManifest,
        *,
        archived_at: str,
    ) -> None:
        """Preserve a coherent failed plan, with audio when it is available.

        The ordinary rollback archive intentionally caps diagnostic copies at
        four MiB.  A narration WAV commonly exceeds that cap, so resumability is
        represented separately: the plan remains useful without audio and forces
        a fresh TTS call, while a complete synthesis pair is copied byte-for-byte.
        """

        plan_stage = self._completed_manifest_stage_fingerprint(manifest, "plan")
        if plan_stage is None:
            return
        required = list(_FAILED_RUN_PLAN_REQUIRED_FILES)
        if self.request.material_feedback_policy == "adaptive":
            required.extend(_FAILED_RUN_ADAPTIVE_PLAN_REQUIRED_FILES)
        if not all((self.output / name).is_file() for name in required):
            return

        names = list(required)
        names.extend(
            name
            for name in _FAILED_RUN_PLAN_OPTIONAL_FILES
            if (self.output / name).is_file()
        )
        synthesize_stage = self._completed_manifest_stage_fingerprint(
            manifest, "synthesize"
        )
        synthesis_complete = synthesize_stage is not None and all(
            (self.output / name).is_file() for name in _FAILED_RUN_SYNTHESIS_FILES
        )
        if synthesis_complete:
            names.extend(_FAILED_RUN_SYNTHESIS_FILES)
            names.extend(
                name
                for name in _FAILED_RUN_SYNTHESIS_TIMING_FILES
                if (self.output / name).is_file()
            )

        checkpoint = archive / FAILED_RUN_RESUME_CHECKPOINT_DIR
        preparing = archive / f".{FAILED_RUN_RESUME_CHECKPOINT_DIR}.preparing"
        if preparing.exists():
            shutil.rmtree(preparing)
        artifact_root = preparing / "artifacts"
        artifact_hashes: dict[str, str] = {}
        for name in dict.fromkeys(names):
            source = self.output / name
            destination = artifact_root / name
            self._copy_generation_file(source, destination)
            artifact_hashes[name] = sha256_file(destination)
        payload: dict[str, Any] = {
            "schema_version": "1.0.0",
            "policy_version": FAILED_RUN_RESUME_POLICY_VERSION,
            "project_id": self.request.project_id,
            "request_fingerprint": self.request.fingerprint,
            "failed_manifest_fingerprint": manifest.fingerprint,
            "failed_status": manifest.status,
            "plan_stage_fingerprint": plan_stage,
            "synthesize_stage_fingerprint": (
                synthesize_stage if synthesis_complete else None
            ),
            "synthesis_archived": synthesis_complete,
            "archived_at": archived_at,
            "artifacts": artifact_hashes,
        }
        payload["fingerprint"] = fingerprint(payload)
        write_json_atomic(preparing / "checkpoint.json", payload)
        if checkpoint.exists():
            shutil.rmtree(checkpoint)
        os.replace(preparing, checkpoint)

    def _archive_failed_run_attempt(
        self,
        manifest: AgentRunManifest | None,
        *,
        transaction: Mapping[str, Any],
        recovery_reason: str,
    ) -> None:
        if manifest is not None and manifest.status == "completed":
            return
        archive_key = (
            manifest.fingerprint
            if manifest is not None
            else "startup-drift-" + str(transaction["completed_manifest_fingerprint"])
        )
        archive = self.output / FAILED_RUN_ARCHIVE_DIR / archive_key
        archive.mkdir(parents=True, exist_ok=True)
        archived_at = _utc_timestamp()
        resume_checkpoint_error: str | None = None
        if manifest is not None:
            write_autonomous_artifact(archive / "agent_run_manifest.json", manifest)
            try:
                self._snapshot_failed_run_resume_checkpoint(
                    archive,
                    manifest,
                    archived_at=archived_at,
                )
            except Exception as exc:
                # Resume preservation is an optimization layered on top of the
                # safety-critical completed-generation rollback.  A full disk or
                # failed large-WAV copy must never strand the mixed generation.
                preparing = archive / f".{FAILED_RUN_RESUME_CHECKPOINT_DIR}.preparing"
                if preparing.exists():
                    shutil.rmtree(preparing, ignore_errors=True)
                resume_checkpoint_error = f"{type(exc).__name__}: {exc}"
        changed: dict[str, dict[str, Any]] = {}
        baseline = dict(transaction["inventory"])
        current_paths = set(self._managed_generation_inventory())
        for relative in sorted(set(baseline) | current_paths):
            path = self.output / Path(*relative.split("/"))
            current_hash = sha256_file(path) if path.is_file() else None
            if current_hash == baseline.get(relative):
                continue
            row: dict[str, Any] = {
                "baseline_sha256": baseline.get(relative),
                "failed_sha256": current_hash,
                "failed_size": path.stat().st_size if path.is_file() else None,
            }
            if (
                path.is_file()
                and path.stat().st_size <= _FAILED_RUN_ARCHIVE_COPY_MAX_BYTES
                and path.suffix.casefold()
                in _RUN_GENERATION_JOURNAL_COPY_SUFFIXES
            ):
                destination = archive / "changed_files" / Path(*relative.split("/"))
                self._copy_generation_file(path, destination)
                row["archived_path"] = destination.relative_to(archive).as_posix()
            changed[relative] = row
        audit: dict[str, Any] = {
            "schema_version": "1.0.0",
            "policy_version": COMPLETED_RUN_TRANSACTION_POLICY_VERSION,
            "project_id": self.request.project_id,
            "request_fingerprint": self.request.fingerprint,
            "failed_manifest_fingerprint": (
                manifest.fingerprint if manifest is not None else None
            ),
            "failed_status": manifest.status if manifest is not None else "interrupted",
            "failed_stage": manifest.current_stage if manifest is not None else "startup",
            "error": manifest.error if manifest is not None else None,
            "restored_completed_manifest_fingerprint": transaction[
                "completed_manifest_fingerprint"
            ],
            "recovery_reason": recovery_reason,
            "archived_at": archived_at,
            "resume_checkpoint_error": resume_checkpoint_error,
            "changed_files": changed,
        }
        audit["fingerprint"] = fingerprint(audit)
        write_json_atomic(archive / "rollback.json", audit)

    def _archive_failed_run_attempt_best_effort(
        self,
        manifest: AgentRunManifest | None,
        *,
        transaction: Mapping[str, Any],
        recovery_reason: str,
    ) -> None:
        try:
            self._archive_failed_run_attempt(
                manifest,
                transaction=transaction,
                recovery_reason=recovery_reason,
            )
        except Exception as exc:
            warnings.warn(
                "failed-run diagnostic archive failed; restoring the completed "
                f"baseline anyway: {type(exc).__name__}: {exc}",
                RuntimeWarning,
                stacklevel=2,
            )

    def _load_failed_run_resume_candidate(
        self, archive: Path
    ) -> _FailedRunResumeCandidate:
        transaction = self._completed_run_transaction
        if transaction is None:
            raise ValueError("failed-run resume requires an active completed baseline")
        unresolved_archive_parent = self.output / FAILED_RUN_ARCHIVE_DIR
        if _path_is_link_or_junction(unresolved_archive_parent):
            raise ValueError("failed-run archive root uses filesystem indirection")
        archive_parent = unresolved_archive_parent.resolve()
        archive_resolved = archive.resolve()
        if (
            _path_is_link_or_junction(archive)
            or archive_resolved.parent != archive_parent
            or os.path.commonpath((str(archive_parent), str(archive_resolved)))
            != str(archive_parent)
        ):
            raise ValueError("failed-run resume archive escapes its trusted root")
        manifest_path = archive / "agent_run_manifest.json"
        rollback_path = archive / "rollback.json"
        if _path_is_link_or_junction(manifest_path) or _path_is_link_or_junction(
            rollback_path
        ):
            raise ValueError("failed-run resume archive metadata uses indirection")
        manifest = load_autonomous_artifact(
            manifest_path, AgentRunManifest
        )
        if (
            manifest.project_id != self.request.project_id
            or manifest.request_fingerprint != self.request.fingerprint
            or manifest.mode != self.request.mode
            or manifest.status != "failed"
            or archive.name != manifest.fingerprint
            or self._completed_manifest_stage_fingerprint(manifest, "plan") is None
        ):
            raise ValueError("failed-run resume manifest identity or status mismatch")

        rollback = load_json(rollback_path)
        if not isinstance(rollback, Mapping):
            raise TypeError("failed-run rollback audit is malformed")
        rollback_fingerprint = rollback.get("fingerprint")
        if rollback_fingerprint != fingerprint(
            {key: value for key, value in rollback.items() if key != "fingerprint"}
        ):
            raise ValueError("failed-run rollback audit fingerprint mismatch")
        if (
            rollback.get("project_id") != self.request.project_id
            or rollback.get("request_fingerprint") != self.request.fingerprint
            or rollback.get("failed_manifest_fingerprint") != manifest.fingerprint
            or rollback.get("failed_status") != "failed"
            or rollback.get("restored_completed_manifest_fingerprint")
            != transaction.get("completed_manifest_fingerprint")
        ):
            raise ValueError("failed-run rollback audit identity mismatch")

        checkpoint_root = archive / FAILED_RUN_RESUME_CHECKPOINT_DIR
        checkpoint_path = checkpoint_root / "checkpoint.json"
        if checkpoint_path.is_file():
            checkpoint_resolved = checkpoint_root.resolve()
            artifact_root = checkpoint_root / "artifacts"
            artifact_root_resolved = artifact_root.resolve()
            if (
                _path_is_link_or_junction(checkpoint_root)
                or _path_is_link_or_junction(artifact_root)
                or _path_is_link_or_junction(checkpoint_path)
                or os.path.commonpath(
                    (str(archive_resolved), str(checkpoint_resolved))
                )
                != str(archive_resolved)
                or os.path.commonpath(
                    (str(checkpoint_resolved), str(artifact_root_resolved))
                )
                != str(checkpoint_resolved)
            ):
                raise ValueError("failed-run resume checkpoint escapes its archive")
            checkpoint = load_json(checkpoint_path)
            if not isinstance(checkpoint, Mapping):
                raise TypeError("failed-run resume checkpoint is malformed")
            checkpoint_fingerprint = checkpoint.get("fingerprint")
            if checkpoint_fingerprint != fingerprint(
                {
                    key: value
                    for key, value in checkpoint.items()
                    if key != "fingerprint"
                }
            ):
                raise ValueError("failed-run resume checkpoint fingerprint mismatch")
            if (
                checkpoint.get("schema_version") != "1.0.0"
                or checkpoint.get("policy_version")
                != FAILED_RUN_RESUME_POLICY_VERSION
                or checkpoint.get("project_id") != self.request.project_id
                or checkpoint.get("request_fingerprint")
                != self.request.fingerprint
                or checkpoint.get("failed_manifest_fingerprint")
                != manifest.fingerprint
                or checkpoint.get("failed_status") != manifest.status
                or checkpoint.get("plan_stage_fingerprint")
                != self._completed_manifest_stage_fingerprint(manifest, "plan")
            ):
                raise ValueError("failed-run resume checkpoint identity mismatch")
            artifacts = checkpoint.get("artifacts")
            if not isinstance(artifacts, Mapping) or not artifacts:
                raise ValueError("failed-run resume checkpoint has no artifacts")
            names = tuple(str(value) for value in artifacts)
            if (
                len(names) != len(artifacts)
                or any(name not in _FAILED_RUN_RESUME_ALLOWED_FILES for name in names)
            ):
                raise ValueError("failed-run resume checkpoint artifact set is invalid")
            synthesis_archived = checkpoint.get("synthesis_archived") is True
            expected_synthesize_stage = self._completed_manifest_stage_fingerprint(
                manifest, "synthesize"
            )
            if synthesis_archived:
                if (
                    checkpoint.get("synthesize_stage_fingerprint")
                    != expected_synthesize_stage
                    or expected_synthesize_stage is None
                    or not set(_FAILED_RUN_SYNTHESIS_FILES).issubset(names)
                ):
                    raise ValueError(
                        "failed-run resume synthesis checkpoint is inconsistent"
                    )
            elif checkpoint.get("synthesize_stage_fingerprint") is not None:
                raise ValueError(
                    "failed-run plan-only checkpoint declares synthesis state"
                )
            sources: dict[str, Path] = {}
            hashes: dict[str, str] = {}
            for name in names:
                expected = artifacts.get(name)
                unresolved_source = artifact_root / name
                source = unresolved_source.resolve()
                if (
                    not isinstance(expected, str)
                    or len(expected) != 64
                    or _path_is_link_or_junction(unresolved_source)
                    or os.path.commonpath(
                        (str(artifact_root_resolved), str(source))
                    )
                    != str(artifact_root_resolved)
                    or not source.is_file()
                    or sha256_file(source) != expected
                ):
                    raise ValueError(
                        "failed-run resume checkpoint hash mismatch: " + name
                    )
                manifest_hash = manifest.artifacts.get(name)
                if manifest_hash is not None and manifest_hash != expected:
                    raise ValueError(
                        "failed-run checkpoint disagrees with failed manifest: "
                        + name
                    )
                sources[name] = source
                hashes[name] = expected
            return _FailedRunResumeCandidate(
                archive=archive,
                failed_manifest=manifest,
                artifacts=sources,
                artifact_hashes=hashes,
                checkpoint_fingerprint=str(checkpoint_fingerprint),
                archived_at=(
                    str(checkpoint.get("archived_at"))
                    if isinstance(checkpoint.get("archived_at"), str)
                    else None
                ),
            )

        # Legacy rollback archives predate coherent resume checkpoints.  Their
        # changed-files rows still carry failed-generation hashes, and the failed
        # manifest covers every canonical JSON plan artifact.  Reconstruct only
        # files whose exact failed bytes remain available; a large missing WAV
        # intentionally degrades to plan-only recovery.
        changed = rollback.get("changed_files")
        if not isinstance(changed, Mapping):
            raise ValueError("failed-run rollback changed-files map is malformed")
        sources = {}
        hashes = {}
        archive_root = archive.resolve()
        for name in sorted(_FAILED_RUN_RESUME_ALLOWED_FILES):
            expected = manifest.artifacts.get(name)
            row = changed.get(name)
            if row is not None:
                if not isinstance(row, Mapping):
                    raise ValueError("failed-run changed-file row is malformed")
                failed_hash = row.get("failed_sha256")
                if failed_hash is None:
                    continue
                if not isinstance(failed_hash, str) or len(failed_hash) != 64:
                    raise ValueError("failed-run changed-file hash is malformed")
                if expected is not None and expected != failed_hash:
                    raise ValueError(
                        "failed-run archive disagrees with failed manifest: " + name
                    )
                archived_path = row.get("archived_path")
                if not isinstance(archived_path, str):
                    continue
                source = (archive / Path(*archived_path.split("/"))).resolve()
                if (
                    os.path.commonpath((str(archive_root), str(source)))
                    != str(archive_root)
                    or _path_is_link_or_junction(
                        archive / Path(*archived_path.split("/"))
                    )
                    or not source.is_file()
                    or sha256_file(source) != failed_hash
                ):
                    raise ValueError(
                        "failed-run changed-file copy is missing or corrupt: " + name
                    )
                sources[name] = source
                hashes[name] = failed_hash
                continue
            if expected is None:
                continue
            source = self.output / name
            if not source.is_file() or sha256_file(source) != expected:
                continue
            sources[name] = source
            hashes[name] = expected
        return _FailedRunResumeCandidate(
            archive=archive,
            failed_manifest=manifest,
            artifacts=sources,
            artifact_hashes=hashes,
            checkpoint_fingerprint=None,
            archived_at=(
                str(rollback.get("archived_at"))
                if isinstance(rollback.get("archived_at"), str)
                else None
            ),
        )

    @staticmethod
    def _load_intact_fingerprinted_mapping(path: Path) -> dict[str, Any]:
        payload = load_json(path)
        if not isinstance(payload, Mapping):
            raise TypeError("fingerprinted artifact must be an object")
        result = dict(payload)
        if result.get("fingerprint") != fingerprint(
            {key: value for key, value in result.items() if key != "fingerprint"}
        ):
            raise ValueError("fingerprinted artifact hash mismatch")
        return result

    def _validated_failed_run_synthesis_artifacts(
        self,
        candidate: _FailedRunResumeCandidate,
        script: UnifiedScript,
        beats: NarrativeBeatDocument,
    ) -> tuple[str, ...]:
        if (
            self._completed_manifest_stage_fingerprint(
                candidate.failed_manifest, "synthesize"
            )
            is None
            or not all(
                name in candidate.artifacts for name in _FAILED_RUN_SYNTHESIS_FILES
            )
        ):
            return ()
        try:
            artifact = self._load_intact_fingerprinted_mapping(
                candidate.artifacts["narration_artifact.json"]
            )
            audio = candidate.artifacts["narration.wav"]
            identity = (
                {
                    "name": "user-narration-override",
                    "mode": self.request.mode,
                    "credential_present": True,
                }
                if self.request.overrides["narration_audio"] is not None
                else dict(self.providers.tts_provider.identity())
            )
            delivery_direction: dict[str, Any] | None = None
            if identity.get("name") == "minimax-unified-tts":
                direction_input_fingerprint = (
                    _narration_delivery_direction_input_fingerprint(
                        request_fingerprint=self.request.fingerprint,
                        script_fingerprint=script.fingerprint,
                        planning_provider_identity=dict(
                            self.providers.planning_provider.identity()
                        ),
                        tts_provider_identity=identity,
                        language=self.request.language,
                        style=self.request.style,
                        target_duration=self.request.target_duration,
                    )
                )
                delivery_direction = _reusable_narration_delivery_direction(
                    artifact,
                    expected_input_fingerprint=direction_input_fingerprint,
                )
                if delivery_direction is None:
                    return ()
            input_fingerprint = _narration_synthesis_input_fingerprint(
                script_fingerprint=script.fingerprint,
                provider_identity=identity,
                target_duration=self.request.target_duration,
                canonical_narration_id=(
                    str(artifact.get("canonical_narration_id"))
                    if artifact.get("canonical_narration_id") is not None
                    else None
                ),
                canonical_full_text_sha256=(
                    str(artifact.get("canonical_full_text_sha256"))
                    if artifact.get("canonical_full_text_sha256") is not None
                    else None
                ),
                override_sha256=(
                    sha256_file(Path(self.request.overrides["narration_audio"]))
                    if self.request.overrides["narration_audio"] is not None
                    else None
                ),
                delivery_direction_fingerprint=(
                    str(delivery_direction["fingerprint"])
                    if delivery_direction is not None
                    else None
                ),
            )
            duration = float(artifact.get("duration") or 0.0)
            if (
                artifact.get("project_id") != self.request.project_id
                or artifact.get("mode") != self.request.mode
                or artifact.get("audio_path") != "narration.wav"
                or artifact.get("script_fingerprint") != script.fingerprint
                or artifact.get("input_fingerprint") != input_fingerprint
                or dict(artifact.get("provider_identity") or {}) != identity
                or artifact.get("audio_sha256") != sha256_file(audio)
                or not math.isfinite(duration)
                or duration <= 0.0
            ):
                return ()
            synthesis = artifact.get("synthesis")
            names = list(_FAILED_RUN_SYNTHESIS_FILES)
            if isinstance(synthesis, Mapping):
                minimax = identity.get("name") == "minimax-unified-tts"
                if minimax:
                    timing_name = "narration_beat_timing.json"
                    timing = candidate.artifacts.get(timing_name)
                    expected_timing = synthesis.get("beat_timing_fingerprint")
                    if (
                        timing is None
                        or not isinstance(expected_timing, str)
                        or not narration_beat_timing_reusable(
                            timing,
                            beats,
                            audio,
                            expected_fingerprint=expected_timing,
                            expected_audio_duration=duration,
                        )
                    ):
                        return ()
                    names.append(timing_name)
                boundary_name = synthesis.get("sentence_boundary_path")
                edge_v2 = (
                    identity.get("version")
                    == "edge-neural-unified-tts-v2-sentence-boundaries"
                )
                if boundary_name is None:
                    if edge_v2:
                        return ()
                elif (
                    not isinstance(boundary_name, str)
                    or Path(boundary_name).name != boundary_name
                ):
                    return ()
                else:
                    boundary = candidate.artifacts.get(boundary_name)
                    expected_hash = synthesis.get("sentence_boundary_sha256")
                    expected_count = synthesis.get("sentence_boundary_count")
                    if (
                        boundary is None
                        or not isinstance(expected_hash, str)
                        or sha256_file(boundary) != expected_hash
                        or isinstance(expected_count, bool)
                        or not isinstance(expected_count, int)
                        or expected_count <= 0
                        or boundary.read_text(encoding="utf-8").count(" --> ")
                        != expected_count
                    ):
                        return ()
                    names.append(boundary_name)
            return tuple(dict.fromkeys(names))
        except (OSError, TypeError, ValueError):
            return ()

    def _validate_failed_run_resume_candidate(
        self,
        candidate: _FailedRunResumeCandidate,
        corpus: MultiSourceCorpus,
    ) -> _ValidatedFailedRunResume:
        required = list(_FAILED_RUN_PLAN_REQUIRED_FILES)
        adaptive = self.request.material_feedback_policy == "adaptive"
        if adaptive:
            required.extend(_FAILED_RUN_ADAPTIVE_PLAN_REQUIRED_FILES)
        if not set(required).issubset(candidate.artifacts):
            raise ValueError("failed-run resume plan is incomplete")

        story = load_autonomous_artifact(
            candidate.artifacts["global_story_plan.json"], GlobalStoryPlan
        )
        script = load_autonomous_artifact(
            candidate.artifacts["unified_script.json"], UnifiedScript
        )
        beats = NarrativeBeatDocument.from_dict(
            load_json(candidate.artifacts["narrative_beats.json"])
        )
        routing = BeatSourceRoutingPlan.from_dict(
            load_json(candidate.artifacts["beat_source_routing.json"])
        )
        critic = load_autonomous_artifact(
            candidate.artifacts["planning_critic.json"], PlanningCriticReport
        )
        beats_fingerprint = narrative_beats_fingerprint(beats)
        planning_provider_fingerprint = provider_fingerprint(
            self.providers.planning_provider
        )
        beat_rows = tuple(
            {"beat_id": beat.beat_id, "text": beat.text} for beat in beats.beats
        )
        beat_ids = {beat.beat_id for beat in beats.beats}
        story_beat_ids = {
            str(row.get("beat_id") or "") for row in story.beat_evidence
        }
        narration_text = candidate.artifacts["narration.txt"].read_text(
            encoding="utf-8"
        )
        resume_adaptation = (
            self._load_intact_fingerprinted_mapping(
                candidate.artifacts["script_adaptation_scope.json"]
            )
            if adaptive
            else None
        )
        effective_resume_anchors = _effective_script_anchor_claims(
            self._current_script_anchor_claims(),
            (
                resume_adaptation.get("scope")
                if isinstance(resume_adaptation, Mapping)
                else None
            ),
        )
        if (
            story.project_id != self.request.project_id
            or story.request_fingerprint != self.request.fingerprint
            or story.corpus_fingerprint != corpus.fingerprint
            or story.provider_fingerprint != planning_provider_fingerprint
            or script.project_id != self.request.project_id
            or script.story_plan_fingerprint != story.fingerprint
            or script.language != self.request.language
            or script.target_duration != self.request.target_duration
            or script.beats != beat_rows
            or not narration_beat_text_matches(
                script.full_text,
                tuple(beat.text for beat in beats.beats),
            )
            or narration_text != script.full_text + "\n"
            or story_beat_ids != beat_ids
            or critic.project_id != self.request.project_id
            or critic.request_fingerprint != self.request.fingerprint
            or critic.corpus_fingerprint != corpus.fingerprint
            or critic.story_plan_fingerprint != story.fingerprint
            or critic.beats_fingerprint != beats_fingerprint
            or critic.provider_mode != self.request.mode
            or not critic.gate_passed
            or any(
                _normalized_text(anchor) not in _normalized_text(script.full_text)
                for anchor in effective_resume_anchors
            )
        ):
            raise ValueError("failed-run resume plan bindings or critic gate failed")
        routing.validate_context(beats, corpus)
        visual_beats = NarrativeBeatDocument.from_dict(
            load_json(candidate.artifacts["visual_beats.json"])
        )
        visual_routing = BeatSourceRoutingPlan.from_dict(
            load_json(candidate.artifacts["visual_beat_source_routing.json"])
        )
        visual_routing.validate_context(visual_beats, corpus)
        expected_visual = self._decompose_visual_contract(beats, routing, corpus)
        if (
            visual_beats.to_dict() != expected_visual.beats.to_dict()
            or load_json(candidate.artifacts["visual_decomposition_report.json"])
            != expected_visual.report
        ):
            raise ValueError("failed-run atomic visual decomposition is stale")
        visual_route_recovered = (
            visual_routing.fingerprint != expected_visual.routing.fingerprint
        )
        if visual_route_recovered:
            recovery_path = candidate.artifacts.get(
                "supplemental_route_recovery.json"
            )
            if recovery_path is None or not _audited_route_recovery_chain_connects(
                load_json(recovery_path),
                expected_visual.routing.fingerprint,
                visual_routing.fingerprint,
            ):
                raise ValueError(
                    "failed-run visual route is not an audited atomic successor"
                )

        contract_routing_fingerprint: str | None = None
        plan_artifacts = list(required)
        if visual_route_recovered:
            plan_artifacts.append("supplemental_route_recovery.json")
        if adaptive:
            adaptation = resume_adaptation
            assert isinstance(adaptation, Mapping)
            if (
                not _adaptation_scope_uses_current_policy(adaptation)
                or adaptation.get("gate_passed") is not True
                or adaptation.get("request_fingerprint")
                != self.request.fingerprint
                or (
                    adaptation.get("provider_fingerprint") is not None
                    and adaptation.get("provider_fingerprint")
                    != planning_provider_fingerprint
                )
            ):
                raise ValueError("failed-run adaptation scope is not reusable")
            contract_routing_fingerprint = (
                _planning_routing_contract_bound_route(
                    candidate.artifacts["planning_routing_contract.json"],
                    request_fingerprint=self.request.fingerprint,
                    corpus_fingerprint=corpus.fingerprint,
                    story_plan_fingerprint=story.fingerprint,
                    beats_fingerprint=beats_fingerprint,
                )
            )
            if contract_routing_fingerprint is None:
                raise ValueError("failed-run planning routing contract is invalid")
            if critic.routing_fingerprint != contract_routing_fingerprint:
                raise ValueError("failed-run critic does not bind the planned route")
            if routing.fingerprint != contract_routing_fingerprint:
                recovery_path = candidate.artifacts.get(
                    "supplemental_route_recovery.json"
                )
                if recovery_path is None or not _audited_route_recovery_chain_connects(
                    load_json(recovery_path),
                    contract_routing_fingerprint,
                    routing.fingerprint,
                ):
                    raise ValueError(
                        "failed-run route is not an audited successor of its critic"
                    )
                plan_artifacts.append("supplemental_route_recovery.json")
        elif critic.routing_fingerprint != routing.fingerprint:
            raise ValueError("failed-run critic routing fingerprint mismatch")

        history_path = candidate.artifacts.get("planning_critic_history.json")
        if history_path is not None:
            try:
                history = self._load_intact_fingerprinted_mapping(history_path)
            except (OSError, TypeError, ValueError):
                history = None
            if (
                history is not None
                and history.get("project_id") == self.request.project_id
                and history.get("request_fingerprint") == self.request.fingerprint
            ):
                plan_artifacts.append("planning_critic_history.json")

        synthesis_artifacts = self._validated_failed_run_synthesis_artifacts(
            candidate, script, beats
        )
        return _ValidatedFailedRunResume(
            candidate=candidate,
            story=story,
            script=script,
            beats=beats,
            routing=routing,
            critic=critic,
            contract_routing_fingerprint=contract_routing_fingerprint,
            plan_artifacts=tuple(dict.fromkeys(plan_artifacts)),
            synthesis_artifacts=synthesis_artifacts,
        )

    def _failed_run_resume_marker_accepts_plan(
        self,
        marker: Mapping[str, Any],
        *,
        corpus: MultiSourceCorpus,
        story: GlobalStoryPlan,
        script: UnifiedScript,
        beats: NarrativeBeatDocument,
        routing: BeatSourceRoutingPlan,
        critic: PlanningCriticReport,
        contract_routing_fingerprint: str | None,
    ) -> bool:
        if marker.get("fingerprint") != fingerprint(
            {key: value for key, value in marker.items() if key != "fingerprint"}
        ):
            return False
        immutable_hashes = marker.get("immutable_plan_artifacts")
        if not isinstance(immutable_hashes, Mapping) or not immutable_hashes:
            return False
        output_resolved = self.output.resolve()
        for name, expected in immutable_hashes.items():
            if (
                not isinstance(name, str)
                or name not in _FAILED_RUN_RESUME_MARKER_PLAN_FILES
                or Path(name).name != name
                or not isinstance(expected, str)
            ):
                return False
            unresolved = self.output / name
            resolved = unresolved.resolve()
            if (
                _path_is_link_or_junction(unresolved)
                or os.path.commonpath((str(output_resolved), str(resolved)))
                != str(output_resolved)
                or not resolved.is_file()
                or sha256_file(resolved) != expected
            ):
                return False
        if (
            marker.get("schema_version") != "1.0.0"
            or marker.get("policy_version") != FAILED_RUN_RESUME_POLICY_VERSION
            or marker.get("project_id") != self.request.project_id
            or marker.get("request_fingerprint") != self.request.fingerprint
            or marker.get("corpus_fingerprint") != corpus.fingerprint
            or marker.get("story_plan_fingerprint") != story.fingerprint
            or marker.get("script_fingerprint") != script.fingerprint
            or marker.get("beats_fingerprint")
            != narrative_beats_fingerprint(beats)
            or marker.get("critic_fingerprint") != critic.fingerprint
            or marker.get("contract_routing_fingerprint")
            != contract_routing_fingerprint
            or marker.get("accepted_planning_provider_fingerprint")
            != provider_fingerprint(self.providers.planning_provider)
            or marker.get("accepted_adaptive_evidence_prompt_version")
            != ADAPTIVE_EVIDENCE_CHUNK_PROMPT_VERSION
            or marker.get("accepted_planning_routing_contract_policy_version")
            != PLANNING_ROUTING_CONTRACT_POLICY_VERSION
            or marker.get("accepted_script_adaptation_policy_version")
            != SCRIPT_ADAPTATION_AUTHORITY_VERSION
        ):
            return False
        try:
            visual_beats = NarrativeBeatDocument.from_dict(
                load_json(self.output / "visual_beats.json")
            )
            visual_routing = BeatSourceRoutingPlan.from_dict(
                load_json(self.output / "visual_beat_source_routing.json")
            )
            visual_routing.validate_context(visual_beats, corpus)
        except (OSError, TypeError, ValueError):
            return False
        if marker.get("visual_beats_fingerprint") != narrative_beats_fingerprint(
            visual_beats
        ):
            return False
        accepted_visual_route = marker.get("visual_routing_fingerprint")
        if visual_routing.fingerprint != accepted_visual_route:
            audit_path = self.output / "supplemental_route_recovery.json"
            if not audit_path.is_file():
                return False
            try:
                visual_audit = load_json(audit_path)
            except (OSError, TypeError, ValueError):
                return False
            if not isinstance(
                accepted_visual_route, str
            ) or not _audited_route_recovery_chain_connects(
                visual_audit,
                accepted_visual_route,
                visual_routing.fingerprint,
            ):
                return False
        accepted_route = marker.get("routing_fingerprint")
        if routing.fingerprint == accepted_route:
            return True
        if contract_routing_fingerprint is None:
            return False
        audit_path = self.output / "supplemental_route_recovery.json"
        if not audit_path.is_file():
            return False
        try:
            audit = load_json(audit_path)
        except (OSError, TypeError, ValueError):
            return False
        return isinstance(audit, Mapping) and _audited_route_recovery_chain_connects(
            audit,
            contract_routing_fingerprint,
            routing.fingerprint,
        )

    def _write_failed_run_resume_marker(
        self, validated: _ValidatedFailedRunResume
    ) -> dict[str, Any]:
        immutable_names = tuple(
            name
            for name in validated.plan_artifacts
            if name
            not in {
                "beat_source_routing.json",
                "visual_beat_source_routing.json",
                "supplemental_route_recovery.json",
            }
        )
        contract_payload = (
            load_json(self.output / "planning_routing_contract.json")
            if validated.contract_routing_fingerprint is not None
            else None
        )
        visual_beats = NarrativeBeatDocument.from_dict(
            load_json(self.output / "visual_beats.json")
        )
        visual_routing = BeatSourceRoutingPlan.from_dict(
            load_json(self.output / "visual_beat_source_routing.json")
        )
        marker: dict[str, Any] = {
            "schema_version": "1.0.0",
            "policy_version": FAILED_RUN_RESUME_POLICY_VERSION,
            "project_id": self.request.project_id,
            "request_fingerprint": self.request.fingerprint,
            "source_archive": validated.candidate.archive.name,
            "source_failed_manifest_fingerprint": (
                validated.candidate.failed_manifest.fingerprint
            ),
            "source_checkpoint_fingerprint": (
                validated.candidate.checkpoint_fingerprint
            ),
            "source_archived_at": validated.candidate.archived_at,
            "accepted_at": _utc_timestamp(),
            "accepted_planning_provider_fingerprint": provider_fingerprint(
                self.providers.planning_provider
            ),
            "accepted_adaptive_evidence_prompt_version": (
                ADAPTIVE_EVIDENCE_CHUNK_PROMPT_VERSION
            ),
            "accepted_planning_routing_contract_policy_version": (
                PLANNING_ROUTING_CONTRACT_POLICY_VERSION
            ),
            "accepted_script_adaptation_policy_version": (
                SCRIPT_ADAPTATION_AUTHORITY_VERSION
            ),
            "archived_adaptive_evidence_prompt_version": (
                contract_payload.get("adaptive_evidence_prompt_version")
                if isinstance(contract_payload, Mapping)
                else None
            ),
            "corpus_fingerprint": validated.story.corpus_fingerprint,
            "story_plan_fingerprint": validated.story.fingerprint,
            "script_fingerprint": validated.script.fingerprint,
            "beats_fingerprint": narrative_beats_fingerprint(validated.beats),
            "contract_routing_fingerprint": (
                validated.contract_routing_fingerprint
            ),
            "routing_fingerprint": validated.routing.fingerprint,
            "visual_beats_fingerprint": narrative_beats_fingerprint(
                visual_beats
            ),
            "visual_routing_fingerprint": visual_routing.fingerprint,
            "critic_fingerprint": validated.critic.fingerprint,
            "immutable_plan_artifacts": {
                name: sha256_file(self.output / name) for name in immutable_names
            },
            "synthesis_reused": bool(validated.synthesis_artifacts),
            "synthesis_artifacts": {
                name: sha256_file(self.output / name)
                for name in validated.synthesis_artifacts
            },
        }
        marker["fingerprint"] = fingerprint(marker)
        write_json_atomic(self.output / FAILED_RUN_RESUME_MARKER, marker)
        return marker

    def _restore_recent_failed_run_resume(
        self, corpus: MultiSourceCorpus
    ) -> bool:
        """Publish the newest valid failed plan over a protected baseline."""

        if self._completed_run_transaction is None:
            return False
        archive_root = self.output / FAILED_RUN_ARCHIVE_DIR
        if not archive_root.is_dir() or _path_is_link_or_junction(archive_root):
            return False
        archive_root_resolved = archive_root.resolve()
        candidates: list[_FailedRunResumeCandidate] = []
        for archive in archive_root.iterdir():
            try:
                archive_resolved = archive.resolve()
            except OSError:
                continue
            if (
                not archive.is_dir()
                or _path_is_link_or_junction(archive)
                or archive_resolved.parent != archive_root_resolved
                or os.path.commonpath(
                    (str(archive_root_resolved), str(archive_resolved))
                )
                != str(archive_root_resolved)
            ):
                continue
            try:
                candidates.append(self._load_failed_run_resume_candidate(archive))
            except (OSError, TypeError, ValueError):
                continue

        def candidate_order(candidate: _FailedRunResumeCandidate) -> tuple[float, int, str]:
            parsed = _parse_utc_timestamp(candidate.archived_at)
            timestamp = parsed.timestamp() if parsed is not None else float("-inf")
            return (timestamp, candidate.archive.stat().st_mtime_ns, candidate.archive.name)

        for candidate in sorted(candidates, key=candidate_order, reverse=True):
            try:
                validated = self._validate_failed_run_resume_candidate(
                    candidate, corpus
                )
            except (OSError, TypeError, ValueError):
                continue
            marker_path = self.output / FAILED_RUN_RESUME_MARKER
            if marker_path.is_file():
                try:
                    marker = load_json(marker_path)
                except (OSError, TypeError, ValueError):
                    marker = None
                if (
                    isinstance(marker, Mapping)
                    and marker.get("source_archive") == candidate.archive.name
                    and marker.get("source_failed_manifest_fingerprint")
                    == candidate.failed_manifest.fingerprint
                    and self._failed_run_resume_marker_accepts_plan(
                        marker,
                        corpus=corpus,
                        story=validated.story,
                        script=validated.script,
                        beats=validated.beats,
                        routing=BeatSourceRoutingPlan.from_dict(
                            load_json(self.output / "beat_source_routing.json")
                        ),
                        critic=validated.critic,
                        contract_routing_fingerprint=(
                            validated.contract_routing_fingerprint
                        ),
                    )
                ):
                    return False

            for name in validated.plan_artifacts:
                source = candidate.artifacts[name]
                destination = self.output / name
                partial = destination.with_name(
                    f".{destination.name}.failed-resume.partial"
                )
                partial.unlink(missing_ok=True)
                self._copy_generation_file(source, partial)
                if sha256_file(partial) != candidate.artifact_hashes[name]:
                    partial.unlink(missing_ok=True)
                    raise ValueError("failed-run plan restore hash mismatch: " + name)
                os.replace(partial, destination)

            selected_plan = set(validated.plan_artifacts)
            for stale in _FAILED_RUN_PLAN_OPTIONAL_FILES:
                if stale not in selected_plan:
                    (self.output / stale).unlink(missing_ok=True)
            synthesis_names = set(validated.synthesis_artifacts)
            for name in (
                *_FAILED_RUN_SYNTHESIS_FILES,
                *_FAILED_RUN_SYNTHESIS_TIMING_FILES,
            ):
                if name not in synthesis_names:
                    (self.output / name).unlink(missing_ok=True)
            for name in validated.synthesis_artifacts:
                source = candidate.artifacts[name]
                destination = self.output / name
                partial = destination.with_name(
                    f".{destination.name}.failed-resume.partial"
                )
                partial.unlink(missing_ok=True)
                self._copy_generation_file(source, partial)
                if sha256_file(partial) != candidate.artifact_hashes[name]:
                    partial.unlink(missing_ok=True)
                    raise ValueError(
                        "failed-run synthesis restore hash mismatch: " + name
                    )
                os.replace(partial, destination)
            if validated.synthesis_artifacts and self.spec_path.is_file():
                narration = load_json(self.output / "narration_artifact.json")
                if not isinstance(narration, Mapping):
                    raise TypeError("restored narration artifact is malformed")
                self._update_spec_duration(float(narration["duration"]))
            self._write_failed_run_resume_marker(validated)
            return True
        return False

    def _retire_completed_run_transaction(self) -> None:
        root = self.output / COMPLETED_RUN_TRANSACTION_DIR
        if not root.exists():
            return
        retired = self.output / (
            COMPLETED_RUN_TRANSACTION_RETIRED_PREFIX
            + datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
        )
        os.replace(root, retired)
        shutil.rmtree(retired, ignore_errors=True)

    def _cleanup_retired_completed_run_transactions(self) -> None:
        for retired in self.output.glob(
            f"{COMPLETED_RUN_TRANSACTION_RETIRED_PREFIX}*"
        ):
            if retired.is_dir():
                shutil.rmtree(retired, ignore_errors=True)

    def _rollback_completed_run_transaction(
        self, failed_manifest: AgentRunManifest
    ) -> None:
        transaction = self._completed_run_transaction
        if transaction is None:
            return
        self._archive_failed_run_attempt_best_effort(
            failed_manifest,
            transaction=transaction,
            recovery_reason="run failed and the preceding completed generation was restored",
        )
        successor = (
            transaction.get("request_fingerprint") != self.request.fingerprint
            and transaction.get("successor_request_fingerprint")
            == self.request.fingerprint
        )
        self._restore_completed_run_transaction(
            transaction,
            preserve_successor_identity=successor,
        )
        if not successor:
            self._retire_completed_run_transaction()
            self._completed_run_transaction = None

    def _commit_completed_run_transaction(self) -> None:
        if self._completed_run_transaction is None:
            return
        manifest = load_autonomous_artifact(self.manifest_path, AgentRunManifest)
        if manifest.status != "completed":
            raise RuntimeError("cannot commit a run transaction before completion")
        self._validate_completed_generation(manifest)
        self._retire_completed_run_transaction()
        self._completed_run_transaction = None

    def _restore_checkpoint_state(self) -> None:
        if self.manifest_path.is_file():
            manifest = load_autonomous_artifact(self.manifest_path, AgentRunManifest)
            if manifest.request_fingerprint != self.request.fingerprint:
                raise ValueError("agent manifest belongs to a different autonomous request")
            self._stages = dict(manifest.stages)
            self._current_stage = manifest.current_stage
        if self.repair_path.is_file():
            payload = load_json(self.repair_path)
            if not isinstance(payload, Mapping) or not isinstance(payload.get("attempts"), list):
                raise ValueError("agent repair history is malformed")
            self._repair_history = [dict(value) for value in payload["attempts"]]
        if self.capacity_repair_path.is_file():
            history = load_autonomous_artifact(
                self.capacity_repair_path, EvidenceCapacityRepairHistory
            )
            if history.request_fingerprint != self.request.fingerprint:
                raise ValueError("evidence capacity repair history belongs to another request")
            self._capacity_revisions = [dict(value) for value in history.revisions]
            if self._capacity_revisions and self._capacity_revisions[-1]["status"] == "pending":
                interrupted = dict(self._capacity_revisions[-1])
                interrupted.update(
                    {
                        "status": "failed",
                        "error": (
                            "Interrupted before the revised plan and narration were atomically "
                            "committed; this revision remains consumed for bounded audit."
                        ),
                    }
                )
                interrupted.pop("fingerprint", None)
                interrupted["fingerprint"] = fingerprint(interrupted)
                self._capacity_revisions[-1] = interrupted
                self._write_capacity_repair_history()

    def _write_or_validate_request(self) -> None:
        if self.request_path.is_file():
            existing = load_autonomous_artifact(self.request_path, AutonomousEditRequest)
            if existing.fingerprint != self.request.fingerprint:
                raise ValueError("output directory contains a different autonomous request")
        else:
            write_autonomous_artifact(self.request_path, self.request)
        self.required_source_ids = _effective_required_source_ids(
            self.output,
            self.request,
        )
        existing_completed = (
            self.manifest_path.is_file()
            and load_autonomous_artifact(
                self.manifest_path, AgentRunManifest
            ).status
            == "completed"
        )
        if not existing_completed:
            self._checkpoint("initialized", status="running")

    def _checkpoint(
        self,
        stage: str,
        *,
        status: str,
        gate_summary: Mapping[str, Any] | None = None,
        error: str | None = None,
    ) -> AgentRunManifest:
        self._current_stage = stage
        if status in {"failed", "blocked"}:
            prior_stage = self._stages.get(stage)
            if (
                isinstance(prior_stage, Mapping)
                and prior_stage.get("status") == "running"
            ):
                failed_stage = {
                    **dict(prior_stage),
                    "status": status,
                    "finished_at": _utc_timestamp(),
                    "error": error,
                }
                failed_stage.pop("fingerprint", None)
                failed_stage["fingerprint"] = fingerprint(failed_stage)
                self._stages[stage] = failed_stage
                record_stage_finished(self.output, stage, status=status)
        artifacts = _artifact_hashes(self.output)
        repair_fp = None
        if self.repair_path.is_file():
            payload = load_json(self.repair_path)
            if isinstance(payload, Mapping):
                repair_fp = str(payload.get("fingerprint") or "") or None
        manifest = AgentRunManifest(
            project_id=self.request.project_id,
            request_fingerprint=self.request.fingerprint,
            mode=self.request.mode,
            status=status,
            current_stage=stage,
            provider_identity=self.providers.identity(),
            stages=dict(self._stages),
            artifacts=artifacts,
            repair_history_fingerprint=repair_fp,
            gate_summary=gate_summary,
            error=error,
        )
        write_autonomous_artifact(self.manifest_path, manifest)
        return manifest

    def _stage_started(self, stage: str) -> None:
        payload = {"status": "running", "started_at": _utc_timestamp()}
        payload["fingerprint"] = fingerprint(payload)
        self._stages[stage] = payload
        record_stage_started(self.output, stage)
        self._checkpoint(stage, status="running")

    def _stage_done(self, stage: str, details: Mapping[str, Any]) -> None:
        payload = {"status": "completed", **dict(details)}
        payload["fingerprint"] = fingerprint(payload)
        self._stages[stage] = payload
        record_stage_finished(self.output, stage, status="completed")
        self._checkpoint(stage, status="running")

    def prepare_sources(self, *, resume: bool = False) -> RealMultiSourceProjectSpec:
        self._stage_started("prepare")
        inputs = self.output / "inputs"
        inputs.mkdir(parents=True, exist_ok=True)
        staging: list[dict[str, Any]] = []
        for source in self.request.sources:
            original = Path(source.source_path)
            destination = self.output / Path(*source.portable_path.split("/"))
            method = _materialize_source(original, destination, source.sha256)
            staging.append(
                {
                    "source_id": source.source_id,
                    "original_path": source.source_path,
                    "portable_path": source.portable_path,
                    "sha256": source.sha256,
                    "method": method,
                }
            )
        staging_payload = {
            "schema_version": "1.0.0",
            "request_fingerprint": self.request.fingerprint,
            "sources": staging,
        }
        staging_payload["fingerprint"] = fingerprint(staging_payload)
        staging_path = self.output / "source_staging.json"
        existing_staging = (
            load_json(staging_path) if staging_path.is_file() else None
        )
        if (
            not isinstance(existing_staging, Mapping)
            or existing_staging.get("fingerprint")
            != staging_payload["fingerprint"]
        ):
            write_json_atomic(staging_path, staging_payload)
        requested_spec = RealMultiSourceProjectSpec(
            project_id=self.request.project_id,
            title=self.request.instruction or "Autonomous multi-source edit",
            target_duration=self.request.target_duration,
            sources=tuple(
                RealSourceInput(value.source_id, value.display_name, value.portable_path)
                for value in self.request.sources
            ),
            narration_script_path="narration.txt",
            narration_audio_path="narration.wav",
            beats_path="visual_beats.json",
            routing_plan_path="visual_beat_source_routing.json",
        )
        spec = requested_spec
        existing_spec: RealMultiSourceProjectSpec | None = None
        if self.spec_path.is_file():
            existing_spec = load_real_project_spec(self.spec_path)
        if (
            resume
            and existing_spec is not None
            and existing_spec.project_id == requested_spec.project_id
            and existing_spec.title == requested_spec.title
            and existing_spec.sources == requested_spec.sources
            and existing_spec.narration_script_path
            == requested_spec.narration_script_path
            and existing_spec.narration_audio_path
            == requested_spec.narration_audio_path
            and existing_spec.beats_path == requested_spec.beats_path
            and existing_spec.routing_plan_path
            == requested_spec.routing_plan_path
        ):
            # Synthesis calibrates this value to the measured narration duration.
            # Rewriting it to the requested duration during every resume, only to
            # write the measured duration back a few stages later, invalidates
            # mtimes and generation transactions without changing any decision.
            spec = existing_spec
        if existing_spec is None or existing_spec.fingerprint != spec.fingerprint:
            write_real_project_spec(self.spec_path, spec)
        self._stage_done("prepare", {"project_fingerprint": spec.fingerprint})
        return spec

    def analyze(self, *, resume: bool = True) -> dict[str, Any]:
        self.providers.require_stage(self.request.mode, "analyze")
        spec = self.prepare_sources(resume=resume)
        self._stage_started("analyze")
        download_ready_checkpoint_reused = (
            not resume
            and _download_ready_source_analysis_reusable(
                self.output,
                self.request,
                spec,
            )
        )
        analysis_resume = resume or download_ready_checkpoint_reused
        source_analysis_budgets = self._source_analysis_budgets(
            spec, resume=analysis_resume
        )
        result = RealSourceIngestor(
            spec,
            project_root=self.output,
            output_root=self.output,
            backends=self.providers.production_backends,
            ffmpeg_path=self.ffmpeg,
            ffprobe_path=self.ffprobe,
            source_analysis_budgets=source_analysis_budgets,
            source_analysis_workers=min(len(spec.sources), 1024),
        ).analyze(resume=analysis_resume)
        unavailable_source_ids = tuple(
            str(value.get("source_id") or "")
            for value in result.get("sources", ())
            if isinstance(value, Mapping) and value.get("source_unavailable") is True
        )
        if unavailable_source_ids:
            raise SourceMediaReplacementRequired(unavailable_source_ids)
        corpus = load_multi_source_corpus(
            self.output / "multi_source_manifest.json", self.output / "source_registry.json"
        )
        evidence = build_source_evidence_packs(corpus)
        evidence_dir = self.output / "source_evidence"
        evidence_dir.mkdir(parents=True, exist_ok=True)
        for pack in evidence:
            write_autonomous_artifact(evidence_dir / f"{pack.source_id}.json", pack)
        index = {
            "schema_version": "1.0.0",
            "project_id": corpus.project_id,
            "corpus_fingerprint": corpus.fingerprint,
            "evidence_packs": [
                {"source_id": value.source_id, "fingerprint": value.fingerprint, "path": f"source_evidence/{value.source_id}.json"}
                for value in evidence
            ],
        }
        index["fingerprint"] = fingerprint(index)
        write_json_atomic(self.output / "source_evidence_index.json", index)
        self._stage_done(
            "analyze",
            {
                "corpus_fingerprint": corpus.fingerprint,
                "evidence_index_fingerprint": index["fingerprint"],
                "download_ready_checkpoint_reused": download_ready_checkpoint_reused,
            },
        )
        return result

    def _source_analysis_budgets(
        self,
        spec: RealMultiSourceProjectSpec,
        *,
        resume: bool,
    ) -> dict[str, dict[str, Any]]:
        artifact_path = self.output / "source_analysis_budget.json"
        source_rows = _source_analysis_inventory(
            self.output, spec, self.request, self.ffprobe
        )
        material_context = _source_analysis_material_context(self.output)
        provider_identity = dict(self.providers.planning_provider.identity())
        input_payload = {
            "version": "backend-source-analysis-budget-v1",
            "request_fingerprint": self.request.fingerprint,
            "provider": provider_identity,
            "sources": [
                {
                    key: value
                    for key, value in row.items()
                    if key != "analysis_completed"
                }
                for row in source_rows
            ],
            "material_context": material_context,
        }
        input_fingerprint = fingerprint(input_payload)
        # A material-feedback round changes the request fingerprint and rewrites
        # this aggregate decision artifact.  The already executed budget is,
        # however, part of each completed source's own immutable checkpoint.
        # Recover it there first so additive sources cannot accidentally make
        # completed analyses look incompatible or force them to be recomputed.
        preserved_completed_plans = (
            _completed_source_analysis_plans(self.output, source_rows, spec)
            if resume
            else {}
        )
        cached_plans: dict[str, dict[str, Any]] = {}
        cached_integrity_valid = False
        if resume and artifact_path.is_file():
            cached = load_json(artifact_path)
            cached_integrity_valid = (
                isinstance(cached, Mapping)
                and cached.get("request_fingerprint") == self.request.fingerprint
                and cached.get("fingerprint")
                == fingerprint(
                    {key: value for key, value in cached.items() if key != "fingerprint"}
                )
            )
            if cached_integrity_valid:
                cached_plans = _validated_source_analysis_plans(
                    cached.get("plans"), spec
                )
                completed_ids = {
                    str(value["source_id"])
                    for value in source_rows
                    if value["analysis_completed"]
                }
                for source_id, plan in cached_plans.items():
                    if source_id in completed_ids:
                        preserved_completed_plans.setdefault(source_id, plan)
            if (
                cached_integrity_valid
                and cached.get("input_fingerprint") == input_fingerprint
            ):
                execution_plans = {
                    **cached_plans,
                    **preserved_completed_plans,
                }
                cached_plan_ids = [
                    str(value.get("source_id") or "")
                    for value in cached.get("plans", ())
                    if isinstance(value, Mapping)
                ]
                execution_plan_ids = [
                    value.source_id
                    for value in spec.sources
                    if value.source_id in execution_plans
                ]
                if (
                    not isinstance(cached.get("decision_scope"), Mapping)
                    or cached_plan_ids != execution_plan_ids
                ):
                    upgraded = dict(cached)
                    upgraded["decision_scope"] = _source_analysis_decision_scope()
                    upgraded["plans"] = [
                        execution_plans[source_id]
                        for source_id in execution_plan_ids
                    ]
                    upgraded.pop("fingerprint", None)
                    upgraded["fingerprint"] = fingerprint(upgraded)
                    write_json_atomic(artifact_path, upgraded)
                    cached = upgraded
                return execution_plans

        pending = [value for value in source_rows if not value["analysis_completed"]]
        if not pending:
            # A source can finish after the aggregate budget decision was written
            # (for example when a monitored run is interrupted between analysis
            # and evidence aggregation).  Its stage checkpoint is authoritative;
            # never let an older aggregate plan overwrite that executed budget.
            execution_plans = {
                **cached_plans,
                **preserved_completed_plans,
            }
            if cached_integrity_valid:
                upgraded = dict(cached)
                upgraded.update(
                    {
                        "input_fingerprint": input_fingerprint,
                        "decision_scope": _source_analysis_decision_scope(),
                        "sources": source_rows,
                        "plans": [
                            execution_plans[value.source_id]
                            for value in spec.sources
                            if value.source_id in execution_plans
                        ],
                    }
                )
                upgraded.pop("fingerprint", None)
                upgraded["fingerprint"] = fingerprint(upgraded)
                write_json_atomic(artifact_path, upgraded)
            else:
                recovered = {
                    "schema_version": "1.0.0",
                    "decision_owner": "completed_source_checkpoint_reuse",
                    "input_fingerprint": input_fingerprint,
                    "request_fingerprint": self.request.fingerprint,
                    "provider": provider_identity,
                    "decision_scope": _source_analysis_decision_scope(),
                    "sources": source_rows,
                    "plans": [
                        execution_plans[value.source_id]
                        for value in spec.sources
                        if value.source_id in execution_plans
                    ],
                    "monitoring_summary": (
                        "All source-analysis budgets were recovered from immutable "
                        "per-source checkpoints created while verified downloads "
                        "were still completing."
                    ),
                }
                recovered["fingerprint"] = fingerprint(recovered)
                write_json_atomic(artifact_path, recovered)
            return execution_plans
        decision = dict(
            self.providers.planning_provider.decide_source_analysis_budget(
                self.request,
                sources=pending,
                material_context=material_context,
                effective_required_source_ids=getattr(
                    self,
                    "required_source_ids",
                    (),
                ),
            )
        )
        plans = _validated_source_analysis_plans(decision.get("plans"), spec)
        if set(plans) != {str(value["source_id"]) for value in pending}:
            raise ValueError(
                "backend source analysis budget did not cover pending sources exactly"
            )
        execution_plans = {**preserved_completed_plans, **plans}
        artifact = {
            "schema_version": "1.0.0",
            "decision_owner": "backend_llm",
            "input_fingerprint": input_fingerprint,
            "request_fingerprint": self.request.fingerprint,
            "provider": provider_identity,
            "decision_scope": _source_analysis_decision_scope(),
            "sources": source_rows,
            "material_context": material_context,
            "plans": [
                execution_plans[value.source_id]
                for value in spec.sources
                if value.source_id in execution_plans
            ],
            "monitoring_summary": str(decision["monitoring_summary"]),
        }
        artifact["fingerprint"] = fingerprint(artifact)
        write_json_atomic(artifact_path, artifact)
        return execution_plans

    def plan(
        self,
        *,
        resume: bool = True,
        initial_feedback: Sequence[str] = (),
        capacity_repair_context: Mapping[str, Any] | None = None,
        editorial_gap_authority: Mapping[str, Any] | None = None,
    ) -> dict[str, Any]:
        self.providers.require_stage(self.request.mode, "plan")
        self._stage_started("plan")
        corpus = self._load_corpus()
        evidence = load_source_evidence_packs(self.output, corpus)
        seed_feedback = [
            str(value).strip() for value in initial_feedback if str(value).strip()
        ]
        routing_retry_requested = bool(seed_feedback) and (
            _classify_planning_critic_issues(seed_feedback).get("mode")
            == "evidence_routing_only"
        )
        if (
            resume
            and not initial_feedback
            and capacity_repair_context is None
            and editorial_gap_authority is None
            and self._planning_outputs_reusable(corpus)
        ):
            critic = load_autonomous_artifact(
                self.output / "planning_critic.json", PlanningCriticReport
            )
            proven_visual_beat_ids = (
                _apply_proven_candidate_routes_before_retrieval(
                    self.output,
                    corpus,
                )
            )
            bound_visual_beat_ids = (
                _apply_supplemental_binding_routes_before_retrieval(
                    self.output,
                    corpus,
                )
            )
            self._stage_done(
                "plan",
                {
                    "planning_critic_fingerprint": critic.fingerprint,
                    "resume_reused": True,
                    "retained_proven_visual_beat_ids": sorted(
                        proven_visual_beat_ids
                    ),
                    "bound_supplemental_visual_beat_ids": sorted(
                        bound_visual_beat_ids
                    ),
                },
            )
            return {
                "planning_critic": critic.to_dict(),
                "resume_reused": True,
                "retained_proven_visual_beat_ids": sorted(
                    proven_visual_beat_ids
                ),
                "bound_supplemental_visual_beat_ids": sorted(
                    bound_visual_beat_ids
                ),
            }
        if resume and not initial_feedback and capacity_repair_context is None and editorial_gap_authority is None:
            critic = self._reuse_frozen_plan_after_material_addition(
                corpus,
                evidence,
            )
            if critic is not None:
                self._stage_done(
                    "plan",
                    {
                        "planning_critic_fingerprint": critic.fingerprint,
                        "resume_reused": True,
                        "supplemental_frozen_plan": True,
                    },
                )
                return {
                    "planning_critic": critic.to_dict(),
                    "resume_reused": True,
                    "supplemental_frozen_plan": True,
                }
        routing_contract_migration = (
            self._load_routing_contract_only_migration(
                corpus,
                routing_retry=routing_retry_requested,
            )
            if ((resume and not seed_feedback) or routing_retry_requested)
            and capacity_repair_context is None
            and editorial_gap_authority is None
            else None
        )
        reference_script = _read_optional_text(self.request.overrides["script"])
        if editorial_gap_authority is not None:
            reference_script = None
        carry_forward: tuple[UnifiedScript, NarrativeBeatDocument] | None = None
        if (
            routing_contract_migration is None
            and
            self.request.material_feedback_policy == "adaptive"
            and capacity_repair_context is None
            and editorial_gap_authority is None
            and self.request.overrides["beats"] is None
        ):
            carry_forward = self._load_adaptive_carry_forward()
            if carry_forward is not None:
                # A footage-only corpus extension invalidates evidence and
                # routing, not the accepted narration.  Keep the current
                # script out of the adaptive-reference writer: the locked-beat
                # routing pass below may refresh routes/citations only.
                reference_script = None
        adaptive_reference_script = (
            reference_script is not None
            and self.request.material_feedback_policy == "adaptive"
        )
        override_script = None if adaptive_reference_script else reference_script
        override_beats = _load_optional_beats(self.request.overrides["beats"])
        if adaptive_reference_script:
            override_beats = None
        if carry_forward is not None:
            override_script = carry_forward[0].full_text
            override_beats = carry_forward[1]
        if routing_contract_migration is not None:
            # The previous plan has already passed every editorial and identity
            # gate.  Only the independent visual-route/citation contract is
            # stale, so narration and complete beat metadata are immutable.
            reference_script = None
            adaptive_reference_script = False
            override_script = routing_contract_migration.script.full_text
            override_beats = routing_contract_migration.beats
        planning_beats = override_beats
        beats_generated_from_script = (
            routing_contract_migration is not None or carry_forward is not None
        )
        if override_script is not None and planning_beats is None:
            planning_beats = _build_locked_script_beats(
                override_script,
                language=self.request.language,
            )
            beats_generated_from_script = True
        adaptation_scope: dict[str, Any] | None = None
        adaptation_baseline_beats: list[dict[str, Any]] | None = None
        adaptation_visual_baseline: NarrativeBeatDocument | None = None
        if adaptive_reference_script:
            if capacity_repair_context is not None:
                adaptation_scope, adaptation_baseline_beats = (
                    _capacity_script_adaptation_scope(capacity_repair_context)
                )
                current_beats_path = self.output / "narrative_beats.json"
                if current_beats_path.is_file():
                    adaptation_visual_baseline = NarrativeBeatDocument.from_dict(
                        load_json(current_beats_path)
                    )
            else:
                adaptation_scope = _initial_reference_adaptation_scope(
                    reference_script,
                )
        effective_script_anchor_claims = _effective_script_anchor_claims(
            self._current_script_anchor_claims(),
            adaptation_scope,
        )
        planning_request = (
            self.request
            if effective_script_anchor_claims == self.request.script_anchor_claims
            else replace(
                self.request,
                script_anchor_claims=effective_script_anchor_claims,
            )
        )
        effective_capacity_repair_context = (
            dict(capacity_repair_context)
            if capacity_repair_context is not None
            else None
        )
        if effective_capacity_repair_context is not None:
            hard_constraints = dict(
                effective_capacity_repair_context.get("hard_constraints") or {}
            )
            hard_constraints["script_anchor_claims"] = list(
                effective_script_anchor_claims
            )
            effective_capacity_repair_context["hard_constraints"] = hard_constraints
        override_payload = {
            "editorial_gap_authority": editorial_gap_authority,
            "accepted_source_gap_planning_snapshot": (
                self._accepted_source_gap_planning_snapshot(editorial_gap_authority)
                if editorial_gap_authority is not None else None
            ),
            "script_text": override_script,
            "reference_script_text": reference_script,
            "script_anchor_claims": list(effective_script_anchor_claims),
            "material_feedback_policy": self.request.material_feedback_policy,
            "script_adaptation_authority": adaptation_scope,
            "reference_beats": adaptation_baseline_beats,
            "beats": (
                [value.to_dict() for value in planning_beats.beats]
                if planning_beats
                else None
            ),
            "beats_generated_from_script": beats_generated_from_script,
            "routing_override_supplied": self.request.overrides["routing_plan"] is not None,
            "evidence_capacity_repair": (
                effective_capacity_repair_context
                if effective_capacity_repair_context is not None
                else None
            ),
            "narration_content_contract": (
                load_json(self.output / "narration_content_contract.json")
                if (self.output / "narration_content_contract.json").is_file()
                else None
            ),
            "canonical_narration_base": (
                load_json(self.output / "canonical_narration_base.json")
                if (self.output / "canonical_narration_base.json").is_file()
                else None
            ),
            "canonical_narration_final": (
                load_json(self.output / "canonical_narration_final.json")
                if (self.output / "canonical_narration_final.json").is_file()
                else None
            ),
            "narration_lineage": (
                load_json(self.output / "narration_lineage.json")
                if (self.output / "narration_lineage.json").is_file()
                else None
            ),
            "factuality_report": (
                load_json(self.output / "factuality_report.json")
                if (self.output / "factuality_report.json").is_file()
                else None
            ),
            "planning_source_gap_repair_context": {
                "consumed_rounds": next_material_acquisition_round(self.output) - 1,
                "checkpoint_dir": str(self.output / "planning_source_gap_revisions"),
            },
        }
        if adaptive_reference_script:
            # The adaptive planner consists of one bounded script review plus
            # several evidence-routing chunks.  Persist each validated substep
            # so a process interruption does not repeat the whole model chain.
            override_payload["planning_checkpoint_dir"] = str(
                self.output
                / "planning_checkpoints"
                / corpus.fingerprint
            )
            override_payload["adaptive_progress_resume_identity"] = (
                _adaptive_progress_resume_identity(
                    planning_request,
                    corpus,
                    evidence,
                    self.providers.planning_provider,
                    override_payload,
                    effective_required_source_ids=self.required_source_ids,
                )
            )
        feedback: list[str] = list(seed_feedback)
        if routing_contract_migration is not None and not feedback and resume:
            _, prior_ledger = _load_planning_critic_history_checkpoint(
                self.output / "planning_critic_history.json",
                project_id=self.request.project_id,
                request_fingerprint=self.request.fingerprint,
            )
            prior_issues = tuple(
                str(value.get("issue") or "").strip()
                for value in prior_ledger
                if str(value.get("issue") or "").strip()
            )
            if (
                prior_issues
                and _classify_planning_critic_issues(prior_issues).get("mode")
                == "evidence_routing_only"
            ):
                feedback = _merge_planning_feedback(feedback, prior_issues)
        routing_retry_target_ids: Sequence[str] | None = None
        if routing_contract_migration is not None:
            parsed_target_ids = _planning_retry_target_beat_ids(feedback)
            routing_retry_target_ids = parsed_target_ids or tuple(
                value.beat_id for value in routing_contract_migration.beats.beats
            )
            feedback.append(
                "routing_contract_only_migration: preserve accepted narration and "
                "complete beat metadata byte-for-byte; recompute only hard visual "
                "routes and transcript citations under the current contract"
            )
        history: list[dict[str, Any]] = []
        issue_ledger: list[dict[str, Any]] = []
        routing_retry_narration_fingerprint: str | None = None
        routing_retry_adaptation_audit: dict[str, Any] | None = None
        if routing_contract_migration is not None:
            (
                override_payload,
                routing_retry_narration_fingerprint,
            ) = _planning_routing_retry_overrides(
                override_payload,
                script=routing_contract_migration.script,
                beats=routing_contract_migration.beats,
                baseline_plan_beats=self._current_plan_provider_payload()[
                    "beats"
                ],
                baseline_chapters=self._current_plan_provider_payload()[
                    "chapters"
                ],
                affected_beat_ids=routing_retry_target_ids,
            )
            routing_retry_adaptation_audit = {
                "policy_version": SCRIPT_ADAPTATION_AUTHORITY_VERSION,
                "mode": "routing_contract_only_migration",
                "migration_policy_version": (
                    ROUTING_CONTRACT_MIGRATION_POLICY_VERSION
                ),
                "gate_passed": True,
                "changed_beat_ids": [],
                "script_changed": False,
                "acceptance_gates_changed": False,
                "prior_story_plan_fingerprint": (
                    routing_contract_migration.story.fingerprint
                ),
                "prior_routing_fingerprint": (
                    routing_contract_migration.routing.fingerprint
                ),
            }
        elif carry_forward is not None:
            feedback.append(
                "supplemental_carry_forward_routing_only: preserve accepted "
                "narration and complete beat metadata byte-for-byte; refresh "
                "only hard visual routes and transcript citations. A fresh "
                "capacity audit must grant any later wording authority."
            )
            (
                override_payload,
                routing_retry_narration_fingerprint,
            ) = _planning_routing_retry_overrides(
                override_payload,
                script=carry_forward[0],
                beats=carry_forward[1],
                baseline_plan_beats=self._current_plan_provider_payload()[
                    "beats"
                ],
                baseline_chapters=self._current_plan_provider_payload()[
                    "chapters"
                ],
                affected_beat_ids=None,
            )
            routing_retry_adaptation_audit = {
                "policy_version": SCRIPT_ADAPTATION_AUTHORITY_VERSION,
                "mode": "supplemental_carry_forward_routing_only",
                "gate_passed": True,
                "changed_beat_ids": [],
                "script_changed": False,
                "acceptance_gates_changed": False,
            }
        last_error: Exception | None = None
        attempt_sequence: Sequence[int] = range(1, MAX_PLANNING_ATTEMPTS + 1)
        if (
            isinstance(capacity_repair_context, Mapping)
            and capacity_repair_context.get("narration_rewrite_mode")
            == "single_pass_full_document_naturalness"
        ):
            attempt_sequence = (1,)
        if (
            resume
            and not initial_feedback
            and capacity_repair_context is None
            and routing_contract_migration is None
        ):
            journal_history, journal_ledger = (
                _load_planning_critic_history_checkpoint(
                    self.output / "planning_critic_history.json",
                    project_id=self.request.project_id,
                    request_fingerprint=self.request.fingerprint,
                )
            )
            # Durable history is audit state, not automatic authority to skip a
            # model call.  Provider checkpoints decide the exact resumable
            # attempt; the ledger only preserves root causes across restarts.
            history = journal_history
            issue_ledger = journal_ledger
            feedback = _merge_planning_feedback(
                feedback,
                tuple(str(value.get("issue") or "") for value in issue_ledger),
            )
        if (
            resume
            and adaptive_reference_script
            and not initial_feedback
            and capacity_repair_context is None
        ):
            checkpoint_resume = _completed_adaptive_checkpoint_resume(
                Path(str(override_payload.get("planning_checkpoint_dir") or "")),
                self._repair_history,
                expected_resume_identity=dict(
                    override_payload["adaptive_progress_resume_identity"]
                ),
                current_feedback=feedback,
            )
            if checkpoint_resume is not None:
                resume_attempt, resume_feedback = checkpoint_resume
                attempt_sequence = range(
                    resume_attempt, MAX_PLANNING_ATTEMPTS + 1
                )
                feedback = _merge_planning_feedback(feedback, resume_feedback)
        for attempt in attempt_sequence:
            attempt_feedback = list(feedback)
            attempt_overrides = dict(override_payload)
            row: dict[str, Any] | None = None
            narration_authority_result: Mapping[str, Any] | None = None
            provider_recovery_count = 0
            try:
                while True:
                    try:
                        raw = self.providers.planning_provider.generate(
                            planning_request,
                            evidence,
                            attempt=attempt,
                            critic_feedback=attempt_feedback,
                            overrides=attempt_overrides,
                            effective_required_source_ids=self.required_source_ids,
                        )
                        break
                    except Exception as provider_exc:
                        if (
                            not _retryable_transient_provider_failure(provider_exc)
                            or provider_recovery_count
                            >= len(PLANNING_PROVIDER_RECOVERY_DELAYS_SECONDS)
                        ):
                            raise
                        recovery_delay = (
                            PLANNING_PROVIDER_RECOVERY_DELAYS_SECONDS[
                                provider_recovery_count
                            ]
                        )
                        provider_recovery_count += 1
                        # Transport availability is not editorial feedback and
                        # must not consume one of the three semantic Plan repair
                        # attempts. The backend's bounded HTTP retries have
                        # already finished before this longer cooldown.
                        discard_authority = getattr(
                            self.providers.planning_provider,
                            "consume_narration_authority_result",
                            None,
                        )
                        if callable(discard_authority):
                            discard_authority()
                        time.sleep(recovery_delay)
                consume_authority = getattr(
                    self.providers.planning_provider,
                    "consume_narration_authority_result",
                    None,
                )
                if callable(consume_authority):
                    narration_authority_result = consume_authority()
                construct_override_script = override_script
                construct_override_unit_texts: tuple[str, ...] | None = (
                    tuple(value.text for value in override_beats.beats)
                    if override_beats is not None
                    else None
                )
                if narration_authority_result is not None:
                    authority_final = narration_authority_result.get(
                        "canonical_narration_final"
                    )
                    if not isinstance(authority_final, Mapping) or not str(
                        authority_final.get("full_text") or ""
                    ):
                        raise ValueError(
                            "narration authority result lacks canonical final text"
                        )
                    construct_override_script = str(authority_final["full_text"])
                    if authority_final.get("generation_provenance", {}).get(
                        "source_gap_requirement_projection"
                    ):
                        from .planning_gap_repair import effective_anchors
                        effective_script_anchor_claims = effective_anchors(
                            self.request, authority_final
                        )
                        if _is_current_source_gap_replacement(
                            narration_authority_result
                        ):
                            # A new editorial replacement has its own bounded
                            # Writer authority. An inherited projection only
                            # carries the accepted obligations forward; it must
                            # not disable protection of unchanged visual spans
                            # during an ordinary capacity patch.
                            override_beats = None
                            adaptation_scope = None
                            routing_retry_narration_fingerprint = None
                            routing_retry_adaptation_audit = None
                    authority_units = authority_final.get("narration_units")
                    if not isinstance(authority_units, list) or not authority_units:
                        raise ValueError(
                            "canonical narration final lacks lossless narration units"
                        )
                    construct_override_unit_texts = tuple(
                        str(value.get("text") or "")
                        for value in authority_units
                        if isinstance(value, Mapping)
                    )
                    if (
                        len(construct_override_unit_texts) != len(authority_units)
                        or "".join(construct_override_unit_texts)
                        != construct_override_script
                    ):
                        raise ValueError(
                            "canonical narration units do not round-trip exactly"
                        )
                if (
                    adaptation_scope is not None
                    and adaptation_baseline_beats is not None
                ):
                    raw = _freeze_capacity_plan_contracts(
                        raw,
                        baseline_beats=adaptation_baseline_beats,
                        scope=adaptation_scope,
                    )
                Draft202012Validator(autonomous_plan_response_schema()).validate(dict(raw))
                story, script, beats, routing = self._construct_plan(
                    dict(raw), corpus, evidence,
                    attempt=attempt,
                    override_script=construct_override_script,
                    override_beats=override_beats,
                    override_narration_unit_texts=(
                        construct_override_unit_texts
                    ),
                )
                if (
                    adaptation_scope is not None
                    and adaptation_visual_baseline is not None
                ):
                    beats, routing = _preserve_capacity_visual_contracts(
                        beats,
                        routing,
                        baseline=adaptation_visual_baseline,
                        scope=adaptation_scope,
                    )
                if routing_retry_narration_fingerprint is not None:
                    actual_fingerprint = fingerprint(
                        {
                            "full_text": script.full_text,
                            "beats": [value.to_dict() for value in beats.beats],
                        }
                    )
                    if actual_fingerprint != routing_retry_narration_fingerprint:
                        raise ValueError(
                            "routing-only retry changed accepted narration beat metadata"
                        )
                adaptation_audit = None
                if adaptation_scope is not None:
                    adaptation_audit = _validate_bounded_script_adaptation(
                        reference_script=reference_script or "",
                        baseline_beats=adaptation_baseline_beats,
                        candidate_beats=beats,
                        anchor_claims=effective_script_anchor_claims,
                        scope=adaptation_scope,
                    )
                elif routing_retry_adaptation_audit is not None:
                    adaptation_audit = dict(routing_retry_adaptation_audit)
                critic = critique_autonomous_plan(
                    self.request,
                    corpus,
                    evidence,
                    story,
                    script,
                    beats,
                    routing,
                    attempt=attempt,
                    planning_phase=(
                        "post_retrieval_capacity_repair"
                        if capacity_repair_context is not None or editorial_gap_authority is not None
                        else "initial_script_first"
                    ),
                    duration_calibration=(
                        capacity_repair_context.get("duration_calibration")
                        if isinstance(capacity_repair_context, Mapping)
                        and isinstance(
                            capacity_repair_context.get("duration_calibration"),
                            Mapping,
                        )
                        else None
                    ),
                    # Capacity repair preserves and minimally patches a plan that
                    # already routed analyzed supplemental footage.  Those visual
                    # routes remain valid planning coverage even when the spoken
                    # patch cites only the original transcript-bearing source.
                    # Shot-level retrieval/VLM gates still re-run downstream.
                    routed_visual_coverage_source_ids=(
                        _analyzed_supplemental_source_ids(
                            self.output,
                            tuple(
                                source.source_id
                                for source in corpus.registry.sources
                            ),
                        )
                        if capacity_repair_context is not None or editorial_gap_authority is not None
                        else ()
                    ),
                    required_source_ids=self.required_source_ids,
                    script_anchor_claims=effective_script_anchor_claims,
                )
                preflight_policy = _autonomous_assignment_policy()
                preflight_duration = _planning_route_capacity_duration_floor(
                    self.request,
                    beats,
                    minimum_clip_duration=preflight_policy.minimum_clip_duration,
                )
                route_capacity_preflight = build_route_capacity_preflight_report(
                    beats,
                    routing,
                    corpus,
                    narration_duration=preflight_duration,
                    narration_fingerprint=fingerprint(
                        {
                            "script_fingerprint": script.fingerprint,
                            "planning_duration_floor": preflight_duration,
                        }
                    ),
                    assignment_policy=preflight_policy,
                )
                write_json_atomic(
                    self.output / "route_capacity_preflight.json",
                    route_capacity_preflight,
                )
                critic = _merge_route_capacity_preflight_critic(
                    critic,
                    route_capacity_preflight,
                )
                try:
                    visual = (self._decompose_visual_contract(beats, routing, corpus)
                              if critic.gate_passed else decompose_visual_beats(beats, routing))
                except Exception as exc:
                    # Visual anchors are part of Plan acceptance, not a late
                    # serialization concern. Reject them inside this semantic
                    # attempt so the next Sol revision receives the exact error.
                    if narration_authority_result is not None and critic.gate_passed:
                        self._archive_offline_revision_rejection(
                            narration_authority_result,
                            critic=critic,
                            failure_stage="visual_decomposition",
                            error=exc,
                            story=story,
                            script=script,
                            beats=beats,
                            routing=routing,
                        )
                    raise
                classification = _classify_planning_critic_issues(critic.issues)
                retry_action = _planning_retry_action(
                    classification,
                    adaptive_reference_script=adaptive_reference_script,
                    capacity_repair=capacity_repair_context is not None,
                )
                row = {
                    "attempt": attempt,
                    "response_fingerprint": fingerprint(dict(raw)),
                    "story_plan_fingerprint": story.fingerprint,
                    "critic_fingerprint": critic.fingerprint,
                    "gate_passed": critic.gate_passed,
                    "issues": list(critic.issues),
                    "critic_issue_classification": classification,
                    "retry_action": "none" if critic.gate_passed else retry_action,
                    "critic_feedback_in": attempt_feedback,
                    "accepted_narration_fingerprint": (
                        routing_retry_narration_fingerprint
                    ),
                    "provider_recovery_count": provider_recovery_count,
                }
                history = _upsert_planning_attempt_history(history, row)
                issue_ledger = _updated_planning_issue_ledger(
                    issue_ledger,
                    critic.issues,
                    attempt=attempt,
                    origin="critic",
                    classification=classification,
                )
                self._write_planning_critic_history(
                    history,
                    issue_ledger,
                    terminal=False,
                )
                if critic.gate_passed:
                    self._write_plan_outputs(
                        story,
                        script,
                        beats,
                        routing,
                        critic,
                        history,
                        issue_ledger=issue_ledger,
                        narration_authority_result=narration_authority_result,
                        visual=visual,
                    )
                    # A material-feedback append carries a fingerprinted
                    # source -> visual-beat binding.  Apply that authority as
                    # soon as the visual contracts exist, before candidate
                    # retrieval starts.  A fresh SOL plan may add other legal
                    # routes, but it must not accidentally forbid the footage
                    # acquired for the exact gap that requested it.
                    _apply_proven_candidate_routes_before_retrieval(
                        self.output,
                        corpus,
                    )
                    _apply_supplemental_binding_routes_before_retrieval(
                        self.output,
                        corpus,
                    )
                    if adaptation_audit is not None:
                        adaptation_audit = {
                            **adaptation_audit,
                            "project_id": self.request.project_id,
                            "request_fingerprint": self.request.fingerprint,
                            "provider_fingerprint": provider_fingerprint(
                                self.providers.planning_provider
                            ),
                        }
                        adaptation_audit["fingerprint"] = fingerprint(
                            adaptation_audit
                        )
                        write_json_atomic(
                            self.output / "script_adaptation_scope.json",
                            adaptation_audit,
                        )
                    migration_rebind: dict[str, bool] | None = None
                    if routing_contract_migration is not None:
                        timing_reused = (
                            self._rebind_narration_timing_for_unchanged_text(
                                routing_contract_migration.beats,
                                beats,
                            )
                        )
                        narration_reused = (
                            self._rebind_narration_for_unchanged_script(
                                routing_contract_migration.script,
                                script,
                            )
                        )
                        if routing_contract_migration.existing_narration and not (
                            timing_reused and narration_reused
                        ):
                            raise RuntimeError(
                                "routing-contract-only migration could not rebind "
                                "the unchanged narration contract"
                            )
                        migration_rebind = {
                            "timing_reused": timing_reused,
                            "narration_reused": narration_reused,
                        }
                        migration_audit = {
                            "schema_version": "1.0.0",
                            "policy_version": (
                                ROUTING_CONTRACT_MIGRATION_POLICY_VERSION
                            ),
                            "request_fingerprint": self.request.fingerprint,
                            "corpus_fingerprint": corpus.fingerprint,
                            "provider_fingerprint": provider_fingerprint(
                                self.providers.planning_provider
                            ),
                            "prior_story_plan_fingerprint": (
                                routing_contract_migration.story.fingerprint
                            ),
                            "story_plan_fingerprint": story.fingerprint,
                            "prior_routing_fingerprint": (
                                routing_contract_migration.routing.fingerprint
                            ),
                            "routing_fingerprint": routing.fingerprint,
                            "script_changed": False,
                            "beat_metadata_changed": False,
                            **migration_rebind,
                        }
                        migration_audit["fingerprint"] = fingerprint(
                            migration_audit
                        )
                        write_json_atomic(
                            self.output
                            / "planning_routing_contract_migration.json",
                            migration_audit,
                        )
                    self._write_repair_history("planning", history)
                    self._stage_done(
                        "plan",
                        {
                            "story_plan_fingerprint": story.fingerprint,
                            "planning_critic_fingerprint": critic.fingerprint,
                            "attempts": attempt,
                            "resume_reused": False,
                            "routing_contract_migrated": (
                                routing_contract_migration is not None
                            ),
                        },
                    )
                    result = {
                        "story_plan": story.to_dict(),
                        "unified_script": script.to_dict(),
                        "planning_critic": critic.to_dict(),
                        "resume_reused": False,
                    }
                    if routing_contract_migration is not None:
                        result.update(
                            {
                                "routing_contract_migrated": True,
                                **(migration_rebind or {}),
                            }
                        )
                    return result
                feedback = _merge_planning_feedback(feedback, critic.issues)
                last_error = ValueError("; ".join(feedback))
                if retry_action == "reroute_preserving_accepted_narration":
                    routing_retry_adaptation_audit = (
                        dict(adaptation_audit)
                        if adaptation_audit is not None
                        else None
                    )
                    (
                        override_payload,
                        routing_retry_narration_fingerprint,
                    ) = _planning_routing_retry_overrides(
                        override_payload,
                        script=script,
                        beats=beats,
                        baseline_plan_beats=raw["beats"],
                        baseline_chapters=raw["chapters"],
                        affected_beat_ids=[
                            beat.beat_id
                            for beat in beats.beats
                            if any(
                                beat.beat_id in issue
                                for issue in critic.issues
                            )
                        ],
                    )
                    override_script = script.full_text
                    override_beats = beats
                    adaptation_scope = None
                    adaptation_baseline_beats = None
                    continue
                if retry_action == "fail_closed_narration_preflight_invariant":
                    last_error = RuntimeError(
                        "adaptive narration reached Planning Critic after its "
                        "mandatory local preflight failed: "
                        + "; ".join(critic.issues)
                    )
                    break
            except MissingVisualSourceRoute as exc:
                if (
                    self.request.material_feedback_policy != "adaptive"
                    or not self.material_acquisition_authorized
                ):
                    raise
                round_index = next_material_acquisition_round(self.output)
                if round_index > self.material_feedback_max_rounds:
                    raise RuntimeError(
                        "planning source-gap acquisition round limit exhausted"
                    ) from exc
                report = _planning_source_gap_material_report(
                    request_fingerprint=self.request.fingerprint,
                    round_index=round_index,
                    gaps=exc.gaps,
                )
                write_json_atomic(self.output / "planning_source_gap.json", report)
                raise MaterialSupplementRequired(
                    "locked narration needs supplemental source footage: "
                    + " | ".join(
                        value["query"] for value in report["supplement_queries"]
                    ),
                    material_feedback_report=report,
                ) from exc
            except Exception as exc:
                if _retryable_transient_provider_failure(exc):
                    # The provider is unavailable, so no new editorial plan
                    # exists to critique. Preserve the semantic attempt budget
                    # and its prior checkpoint for a later process resume.
                    self._write_planning_critic_history(
                        history,
                        issue_ledger,
                        terminal=False,
                    )
                    self._write_repair_history("planning", history)
                    raise RuntimeError(
                        "autonomous planning paused after transient provider "
                        f"failure (attempt {attempt}, delayed recoveries "
                        f"{provider_recovery_count}): {exc}"
                    ) from exc
                last_error = exc
                exception_issue = f"{type(exc).__name__}: {exc}"
                exception_retry_action = _planning_outer_exception_retry_action(
                    str(row.get("retry_action") or "") if row is not None else None,
                    exc,
                )
                feedback = _merge_planning_feedback(feedback, (exception_issue,))
                issue_ledger = _updated_planning_issue_ledger(
                    issue_ledger,
                    (exception_issue,),
                    attempt=attempt,
                    origin="exception",
                )
                if row is None:
                    history = _upsert_planning_attempt_history(
                        history,
                        {
                            "attempt": attempt,
                            "response_fingerprint": None,
                            "story_plan_fingerprint": None,
                            "critic_fingerprint": None,
                            "gate_passed": False,
                            "issues": [exception_issue],
                            "critic_issue_classification": None,
                            "retry_action": exception_retry_action,
                            "critic_feedback_in": attempt_feedback,
                            "accepted_narration_fingerprint": (
                                routing_retry_narration_fingerprint
                            ),
                            "provider_recovery_count": provider_recovery_count,
                        },
                    )
                else:
                    row["outer_exception"] = exception_issue
                    row["retry_action"] = exception_retry_action
                    history = _upsert_planning_attempt_history(history, row)
                self._write_planning_critic_history(
                    history,
                    issue_ledger,
                    terminal=False,
                )
                if (
                    exception_retry_action
                    == "fail_closed_narration_preflight_invariant"
                ):
                    break
        self._write_planning_critic_history(
            history,
            issue_ledger,
            terminal=True,
        )
        self._write_repair_history("planning", history)
        raise RuntimeError(
            "autonomous planning failed after "
            f"{len(history)} of {MAX_PLANNING_ATTEMPTS} bounded attempts; "
            f"root_causes={len(issue_ledger)}: {last_error}"
        ) from last_error

    def _load_adaptive_carry_forward(
        self,
    ) -> tuple[UnifiedScript, NarrativeBeatDocument] | None:
        """Load the last locally accepted narration as an immutable replan baseline.

        Adding sources invalidates evidence and routing fingerprints, not editorial
        approval of narration produced by the same planning policy.  A corpus refresh
        may therefore start by rerouting accepted beats only while the saved story is
        bound to the current planning-provider fingerprint.  Prompt/planner policy
        upgrades deliberately reject carry-forward so resume reruns the adaptive
        writer from the original reference script.
        """

        script_path = self.output / "unified_script.json"
        beats_path = self.output / "narrative_beats.json"
        critic_path = self.output / "planning_critic.json"
        story_path = self.output / "global_story_plan.json"
        if not all(
            value.is_file()
            for value in (story_path, script_path, beats_path, critic_path)
        ):
            return None
        try:
            story = load_autonomous_artifact(story_path, GlobalStoryPlan)
            script = load_autonomous_artifact(script_path, UnifiedScript)
            beats = NarrativeBeatDocument.from_dict(load_json(beats_path))
            critic = load_autonomous_artifact(critic_path, PlanningCriticReport)
            self._load_validated_canonical_narration(
                script=script,
                beats=beats,
            )
            current_provider_fingerprint = provider_fingerprint(
                self.providers.planning_provider
            )
        except Exception:
            return None
        if (
            story.project_id != self.request.project_id
            or script.project_id != self.request.project_id
            or not critic.gate_passed
            or story.provider_fingerprint != current_provider_fingerprint
        ):
            return None
        beat_text = "".join(value.text for value in beats.beats)
        if script.full_text != beat_text:
            return None
        adaptation_scope = None
        adaptation_path = self.output / "script_adaptation_scope.json"
        if adaptation_path.is_file():
            try:
                adaptation_scope = load_json(adaptation_path).get("scope")
            except (OSError, TypeError, ValueError):
                return None
        normalized = _normalized_text(script.full_text)
        if any(
            _normalized_text(anchor) not in normalized
            for anchor in _effective_script_anchor_claims(
                self._current_script_anchor_claims(),
                adaptation_scope,
            )
        ):
            return None
        return script, beats

    def _load_routing_contract_only_migration(
        self,
        corpus: MultiSourceCorpus,
        *,
        routing_retry: bool = False,
    ) -> _RoutingContractMigrationState | None:
        """Prove that only the independent planning-routing policy is stale."""

        if self.request.material_feedback_policy != "adaptive":
            return None
        paths = {
            "story": self.output / "global_story_plan.json",
            "script": self.output / "unified_script.json",
            "beats": self.output / "narrative_beats.json",
            "routing": self.output / "beat_source_routing.json",
            "critic": self.output / "planning_critic.json",
            "narration_text": self.output / "narration.txt",
            "adaptation": self.output / "script_adaptation_scope.json",
            "contract": self.output / "planning_routing_contract.json",
        }
        if not all(
            path.is_file()
            for name, path in paths.items()
            if name != "contract"
        ):
            return None
        try:
            story = load_autonomous_artifact(paths["story"], GlobalStoryPlan)
            script = load_autonomous_artifact(paths["script"], UnifiedScript)
            beats = NarrativeBeatDocument.from_dict(load_json(paths["beats"]))
            routing = BeatSourceRoutingPlan.from_dict(load_json(paths["routing"]))
            critic = load_autonomous_artifact(
                paths["critic"], PlanningCriticReport
            )
            adaptation = load_json(paths["adaptation"])
            narration_text = paths["narration_text"].read_text(encoding="utf-8")
            self._load_validated_canonical_narration(
                script=script,
                beats=beats,
            )
        except (OSError, TypeError, ValueError):
            return None
        beats_fingerprint = narrative_beats_fingerprint(beats)
        bound_routing_fingerprint = _planning_routing_contract_bound_route(
            paths["contract"],
            request_fingerprint=self.request.fingerprint,
            corpus_fingerprint=corpus.fingerprint,
            story_plan_fingerprint=story.fingerprint,
            beats_fingerprint=beats_fingerprint,
        )
        if bound_routing_fingerprint is None and not paths["contract"].is_file():
            # Preserve the historical contract-migration path for plans created
            # before the independent routing contract artifact existed.
            bound_routing_fingerprint = routing.fingerprint
        if bound_routing_fingerprint is None:
            return None
        if (
            bound_routing_fingerprint == routing.fingerprint
            and not routing_retry
            and _planning_routing_contract_matches(
                paths["contract"],
                request_fingerprint=self.request.fingerprint,
                corpus_fingerprint=corpus.fingerprint,
                story_plan_fingerprint=story.fingerprint,
                beats_fingerprint=beats_fingerprint,
                routing_fingerprint=routing.fingerprint,
            )
        ):
            return None
        if bound_routing_fingerprint != routing.fingerprint:
            audit_path = self.output / "supplemental_route_recovery.json"
            if not audit_path.is_file() or not _audited_route_recovery_chain_connects(
                load_json(audit_path),
                bound_routing_fingerprint,
                routing.fingerprint,
            ):
                return None
        if (
            story.project_id != self.request.project_id
            or story.request_fingerprint != self.request.fingerprint
            or story.corpus_fingerprint != corpus.fingerprint
            or story.provider_fingerprint
            != provider_fingerprint(self.providers.planning_provider)
            or script.project_id != self.request.project_id
            or script.story_plan_fingerprint != story.fingerprint
            or script.language != self.request.language
            or script.target_duration != self.request.target_duration
            or not critic.gate_passed
            or critic.project_id != self.request.project_id
            or critic.request_fingerprint != self.request.fingerprint
            or critic.corpus_fingerprint != corpus.fingerprint
            or critic.story_plan_fingerprint != story.fingerprint
            or critic.beats_fingerprint != beats_fingerprint
            or critic.routing_fingerprint != bound_routing_fingerprint
            or not isinstance(adaptation, Mapping)
            or not _adaptation_scope_uses_current_policy(adaptation)
            or adaptation.get("gate_passed") is not True
            or adaptation.get("request_fingerprint")
            != self.request.fingerprint
        ):
            return None
        try:
            routing.validate_context(beats, corpus)
        except (TypeError, ValueError):
            return None
        beat_rows = tuple(
            {"beat_id": beat.beat_id, "text": beat.text}
            for beat in beats.beats
        )
        if (
            script.beats != beat_rows
            or not narration_beat_text_matches(
                script.full_text,
                tuple(beat.text for beat in beats.beats),
            )
            or narration_text != script.full_text + "\n"
        ):
            return None

        narration_artifact = self.output / "narration_artifact.json"
        narration_audio = self.output / "narration.wav"
        existing_narration = narration_artifact.is_file() or narration_audio.is_file()
        if narration_artifact.is_file() != narration_audio.is_file():
            return None
        if existing_narration and not self._narration_rebindable_for_script(script, beats):
            return None
        return _RoutingContractMigrationState(
            story=story,
            script=script,
            beats=beats,
            routing=routing,
            critic=critic,
            existing_narration=existing_narration,
        )

    def _narration_rebindable_for_script(
        self,
        script: UnifiedScript,
        beats: NarrativeBeatDocument,
    ) -> bool:
        """Read-only preflight for transaction-safe narration migration."""

        artifact_path = self.output / "narration_artifact.json"
        audio_path = self.output / "narration.wav"
        if not artifact_path.is_file() or not audio_path.is_file():
            return False
        try:
            artifact = load_json(artifact_path)
            identity = (
                {
                    "name": "user-narration-override",
                    "mode": self.request.mode,
                    "credential_present": True,
                }
                if self.request.overrides["narration_audio"] is not None
                else dict(self.providers.tts_provider.identity())
            )
            if (
                not isinstance(artifact, Mapping)
                or artifact.get("fingerprint")
                != fingerprint(
                    {
                        key: value
                        for key, value in artifact.items()
                        if key != "fingerprint"
                    }
                )
                or dict(artifact.get("provider_identity") or {}) != identity
                or artifact.get("script_fingerprint") != script.fingerprint
                or artifact.get("audio_sha256") != sha256_file(audio_path)
                or not _narration_timing_artifact_reusable(artifact, self.output)
            ):
                return False
            timing_path = self.output / "narration_beat_timing.json"
            if timing_path.is_file():
                load_validated_narration_beat_durations(
                    timing_path,
                    beats,
                    audio_path,
                    expected_audio_duration=float(artifact.get("duration") or 0.0),
                )
            return True
        except (OSError, TypeError, ValueError):
            return False

    def _construct_plan(
        self,
        raw: Mapping[str, Any],
        corpus: MultiSourceCorpus,
        evidence: Sequence[SourceEvidencePack],
        *,
        attempt: int,
        override_script: str | None,
        override_beats: NarrativeBeatDocument | None,
        override_narration_unit_texts: Sequence[str] | None = None,
    ) -> tuple[GlobalStoryPlan, UnifiedScript, NarrativeBeatDocument, BeatSourceRoutingPlan]:
        raw_beats = list(raw["beats"])
        generated_rows = [_narrative_row(value) for value in raw_beats]
        if override_narration_unit_texts is not None:
            canonical_unit_texts = tuple(
                str(value) for value in override_narration_unit_texts
            )
            if len(canonical_unit_texts) != len(generated_rows):
                raise ValueError(
                    "planner beat count does not match canonical narration units"
                )
            for row, canonical_unit_text in zip(
                generated_rows, canonical_unit_texts
            ):
                if str(row["text"]).strip() != canonical_unit_text.strip():
                    raise ValueError(
                        "planner beat text changed canonical narration content"
                    )
                row["text"] = canonical_unit_text
            if (
                override_script is None
                or "".join(canonical_unit_texts) != override_script
            ):
                raise ValueError(
                    "canonical narration unit transport does not match full text"
                )
        generated = NarrativeBeatDocument.from_dict(
            {
                "schema_version": "1.1.0",
                "source_script": "".join(
                    value["text"] for value in generated_rows
                ),
                "planner": {
                    "type": "autonomous_evidence_planner",
                    "version": AGENT_ORCHESTRATION_VERSION,
                    "provider_mode": self.request.mode,
                    "attempt": attempt,
                },
                "beats": generated_rows,
            }
        )
        beats = override_beats or generated
        if override_script is not None:
            if not narration_beat_text_matches(
                override_script,
                tuple(value.text for value in beats.beats),
            ):
                raise ValueError(
                    "planner beats do not preserve the supplied script override"
                )
            if beats.source_script != override_script:
                beats_payload = beats.to_dict()
                beats_payload["source_script"] = override_script
                beats = NarrativeBeatDocument.from_dict(beats_payload)
        beat_by_id = {value.beat_id: value for value in beats.beats}
        raw_by_id = {str(value["beat_id"]): value for value in raw_beats}
        if set(beat_by_id) != set(raw_by_id):
            raise ValueError("planner beat IDs do not match the supplied beat override")
        routes = tuple(
            BeatSourceRoute(
                beat_id=beat_id,
                routing_mode=str(raw_by_id[beat_id]["routing_mode"]),
                allowed_source_ids=tuple(raw_by_id[beat_id]["allowed_source_ids"]),
                forbidden_source_ids=tuple(raw_by_id[beat_id]["forbidden_source_ids"]),
                rationale=str(raw_by_id[beat_id]["routing_rationale"]),
                minimum_distinct_source_count=int(
                    raw_by_id[beat_id].get(
                        "minimum_distinct_source_count", 1
                    )
                ),
            )
            for beat_id in beat_by_id
        )
        routing_override = self.request.overrides["routing_plan"]
        routing = (
            BeatSourceRoutingPlan.from_dict(load_json(routing_override))
            if routing_override is not None
            else BeatSourceRoutingPlan.build(corpus.project_id, beats, corpus, routes)
        )
        routing.validate_context(beats, corpus)
        provider_fp = provider_fingerprint(self.providers.planning_provider)
        story = GlobalStoryPlan(
            project_id=corpus.project_id,
            request_fingerprint=self.request.fingerprint,
            corpus_fingerprint=corpus.fingerprint,
            provider_fingerprint=provider_fp,
            attempt=attempt,
            title=raw["title"],
            thesis=raw["thesis"],
            chapters=tuple(raw["chapters"]),
            editorial_brief=raw["editorial_brief"],
            beat_evidence=tuple(
                {
                    "beat_id": beat_id,
                    "claim_text": beat_by_id[beat_id].text,
                    "evidence_refs": list(raw_by_id[beat_id]["evidence_refs"]),
                    "allowed_source_ids": list(routing.require_route(beat_id).allowed_source_ids),
                }
                for beat_id in beat_by_id
            ),
        )
        beat_transport_text = "".join(value.text for value in beats.beats)
        canonical_text = (
            override_script if override_script is not None else beat_transport_text
        )
        script = UnifiedScript(
            project_id=corpus.project_id,
            story_plan_fingerprint=story.fingerprint,
            language=self.request.language,
            target_duration=self.request.target_duration,
            full_text=canonical_text,
            beats=tuple({"beat_id": value.beat_id, "text": value.text} for value in beats.beats),
            override_used=override_script is not None,
        )
        return story, script, beats, routing

    def _decompose_visual_contract(
        self, beats: NarrativeBeatDocument, routing: BeatSourceRoutingPlan,
        corpus: MultiSourceCorpus | None = None,
    ) -> VisualDecompositionResult:
        if self.request.mode == "production" and any(
            not beat.visual_only and not beat.visual_requirements.spoken_spans
            for beat in beats.beats
        ):
            raise ValueError("production visual planning requires complete model-owned spoken spans")
        result = decompose_visual_beats(beats, routing)
        if corpus is not None:
            result.routing.validate_context(result.beats, corpus)
        return result

    def _write_plan_outputs(
        self,
        story: GlobalStoryPlan,
        script: UnifiedScript,
        beats: NarrativeBeatDocument,
        routing: BeatSourceRoutingPlan,
        critic: PlanningCriticReport,
        history: Sequence[Mapping[str, Any]],
        *,
        issue_ledger: Sequence[Mapping[str, Any]] = (),
        narration_authority_result: Mapping[str, Any] | None = None,
        visual: VisualDecompositionResult | None = None,
    ) -> None:
        if visual is None:
            try:
                visual = self._decompose_visual_contract(beats, routing)
            except Exception as exc:
                # Other callers retain this mandatory pre-commit guard. The main
                # Plan loop supplies its already validated projection above.
                if narration_authority_result is not None and critic.gate_passed:
                    self._archive_offline_revision_rejection(
                        narration_authority_result,
                        critic=critic,
                        failure_stage="visual_decomposition",
                        error=exc,
                        story=story,
                        script=script,
                        beats=beats,
                        routing=routing,
                    )
                raise
        if narration_authority_result is not None:
            # Reject stale narration lineage before any accepted plan payload is
            # replaced. A rejected replan must leave its previous script intact.
            self._write_narration_authority_outputs(
                narration_authority_result, script=script, beats=beats,
                validate_only=True,
            )
        write_autonomous_artifact(self.output / "global_story_plan.json", story)
        write_autonomous_artifact(self.output / "unified_script.json", script)
        (self.output / "narration.txt").write_text(
            script.full_text + "\n", encoding="utf-8", newline="\n"
        )
        write_json_atomic(self.output / "narrative_beats.json", beats.to_dict())
        write_json_atomic(self.output / "beat_source_routing.json", routing.to_dict())
        write_json_atomic(
            self.output / "visual_beats.json", visual.beats.to_dict()
        )
        write_json_atomic(
            self.output / "visual_beat_source_routing.json",
            visual.routing.to_dict(),
        )
        write_json_atomic(
            self.output / "visual_decomposition_report.json", visual.report
        )
        write_autonomous_artifact(self.output / "planning_critic.json", critic)
        if narration_authority_result is not None:
            self._write_narration_authority_outputs(
                narration_authority_result,
                script=script,
                beats=beats,
            )
        elif self.request.material_feedback_policy == "adaptive":
            # A route-only/corpus-only replan may change story and script object
            # fingerprints while preserving every narration character. Rebind the
            # transport identity, never the canonical narration body or lineage.
            self._rebind_canonical_binding_for_unchanged_text(
                script=script,
                beats=beats,
            )
        _write_planning_routing_contract(
            self.output / "planning_routing_contract.json",
            request_fingerprint=self.request.fingerprint,
            corpus_fingerprint=story.corpus_fingerprint,
            story_plan_fingerprint=story.fingerprint,
            beats_fingerprint=narrative_beats_fingerprint(beats),
            routing_fingerprint=routing.fingerprint,
        )
        self._write_planning_critic_history(
            history,
            issue_ledger,
            terminal=True,
        )

    def _archive_offline_revision_rejection(
        self,
        result: Mapping[str, Any],
        *,
        critic: PlanningCriticReport,
        failure_stage: str,
        error: Exception,
        story: GlobalStoryPlan,
        script: UnifiedScript,
        beats: NarrativeBeatDocument,
        routing: BeatSourceRoutingPlan,
    ) -> Path:
        """Archive a post-authority failure without committing its candidate.

        The returned authority payload is intentionally diagnostic-only.  Its
        location is content-addressed, repeated observation is idempotent, and
        no active narration/planning artifact is touched.
        """

        authority_result = {
            str(key): value for key, value in result.items()
        }
        diagnostic_payloads = {
            "global_story_plan.json": story.to_dict(),
            "unified_script.json": script.to_dict(),
            "narrative_beats.json": beats.to_dict(),
            "beat_source_routing.json": routing.to_dict(),
        }
        diagnostic_artifacts = {
            name: {
                "path": name,
                "fingerprint": fingerprint(value),
            }
            for name, value in diagnostic_payloads.items()
        }
        final = authority_result.get("canonical_narration_final")
        final_sha256 = (
            str(final.get("full_text_sha256") or "")
            if isinstance(final, Mapping)
            else ""
        )
        error_payload = {
            "type": type(error).__name__,
            "message": str(error),
        }
        payload: dict[str, Any] = {
            "schema_version": "1.0.0",
            "status": "rejected",
            "accepted_as_canonical": False,
            "material_downloaded": False,
            "failure_stage": str(failure_stage),
            "error": error_payload,
            "planning_critic_gate_passed": bool(critic.gate_passed),
            "planning_critic": critic.to_dict(),
            "authority_result": authority_result,
            "diagnostic_artifacts": diagnostic_artifacts,
        }
        payload["fingerprint"] = fingerprint(payload)
        candidate_identity = final_sha256 or fingerprint(authority_result)
        directory = (
            self.output
            / "offline_revision_rejections"
            / f"{candidate_identity[:16]}--{payload['fingerprint'][:12]}"
        )
        path = directory / "authority_result.json"
        if path.is_file():
            existing = load_json(path)
            if not isinstance(existing, Mapping) or dict(existing) != payload:
                raise ValueError(
                    "offline narration rejection archive identity collision: "
                    f"{path}"
                )
            for name, expected in diagnostic_payloads.items():
                diagnostic_path = directory / name
                if not diagnostic_path.is_file() or load_json(
                    diagnostic_path
                ) != expected:
                    raise ValueError(
                        "offline narration rejection diagnostic identity collision: "
                        f"{diagnostic_path}"
                    )
            return path
        for name, value in diagnostic_payloads.items():
            write_json_atomic(directory / name, value)
        write_json_atomic(path, payload)
        return path

    def _write_planning_critic_history(
        self,
        history: Sequence[Mapping[str, Any]],
        issue_ledger: Sequence[Mapping[str, Any]],
        *,
        terminal: bool,
    ) -> None:
        """Atomically checkpoint every planning attempt and cumulative cause."""

        planning_history = {
            "schema_version": PLANNING_CRITIC_HISTORY_SCHEMA_VERSION,
            "policy_version": PLANNING_CRITIC_ISSUE_ROUTING_POLICY_VERSION,
            "planner_policy_version": AUTONOMOUS_PLANNER_VERSION,
            "project_id": self.request.project_id,
            "request_fingerprint": self.request.fingerprint,
            "attempts": [dict(value) for value in history],
            "issue_ledger": [dict(value) for value in issue_ledger],
            "bounded_attempt_limit": MAX_PLANNING_ATTEMPTS,
            "terminal": bool(terminal),
        }
        planning_history["fingerprint"] = fingerprint(planning_history)
        write_json_atomic(self.output / "planning_critic_history.json", planning_history)

    def _migrate_accepted_narration_boundary_transport(
        self,
        corpus: MultiSourceCorpus,
    ) -> bool:
        """Bind legacy trimmed beat rows to Writer-owned lossless units.

        Older planning transport stripped trailing sentence whitespace and rebuilt
        ``source_script`` with an invented separator.  This migration is allowed to
        copy only the already accepted canonical unit text; it never authors or
        normalizes prose.  All identity-bearing dependent artifacts are rebound and
        the prior payloads are archived before replacement.
        """

        if self.request.material_feedback_policy != "adaptive":
            return False
        required = {
            "canonical": self.output / "canonical_narration_final.json",
            "story": self.output / "global_story_plan.json",
            "script": self.output / "unified_script.json",
            "beats": self.output / "narrative_beats.json",
            "routing": self.output / "beat_source_routing.json",
            "critic": self.output / "planning_critic.json",
            "binding": self.output / "canonical_narration_binding.json",
        }
        if not all(path.is_file() for path in required.values()):
            return False
        canonical = load_json(required["canonical"])
        raw_script = load_json(required["script"])
        raw_beats = load_json(required["beats"])
        if not all(
            isinstance(value, Mapping)
            for value in (canonical, raw_script, raw_beats)
        ):
            raise ValueError("narration boundary migration input is malformed")
        full_text = str(canonical.get("full_text") or "")
        units = canonical.get("narration_units")
        beat_rows = raw_beats.get("beats")
        if (
            not full_text
            or not isinstance(units, list)
            or not isinstance(beat_rows, list)
            or len(units) != len(beat_rows)
        ):
            raise ValueError(
                "narration boundary migration requires one canonical unit per parent beat"
            )
        unit_texts = tuple(
            str(value.get("text") or "")
            for value in units
            if isinstance(value, Mapping)
        )
        prior_beat_texts = tuple(
            str(value.get("text") or "")
            for value in beat_rows
            if isinstance(value, Mapping)
        )
        if (
            len(unit_texts) != len(units)
            or len(prior_beat_texts) != len(beat_rows)
            or "".join(unit_texts) != full_text
            or raw_script.get("full_text") != full_text
            or canonical.get("full_text_sha256")
            != canonical_text_sha256(full_text)
        ):
            raise ValueError("canonical narration boundary lineage is not lossless")
        already_exact = (
            prior_beat_texts == unit_texts
            and raw_beats.get("source_script") == full_text
            and narration_beat_text_matches(full_text, prior_beat_texts)
        )
        if already_exact:
            return False
        if any(
            prior.strip() != canonical_text.strip()
            for prior, canonical_text in zip(prior_beat_texts, unit_texts)
        ):
            raise ValueError(
                "legacy planning beat differs from canonical narration beyond boundary whitespace"
            )
        raw_script_beats = raw_script.get("beats")
        if not isinstance(raw_script_beats, list) or [
            str(value.get("beat_id") or "")
            for value in raw_script_beats
            if isinstance(value, Mapping)
        ] != [
            str(value.get("beat_id") or "")
            for value in beat_rows
            if isinstance(value, Mapping)
        ]:
            raise ValueError("legacy UnifiedScript beat identity is inconsistent")
        declared_script_fingerprint = raw_script.get("fingerprint")
        if declared_script_fingerprint != fingerprint(
            {
                key: value
                for key, value in raw_script.items()
                if key != "fingerprint"
            }
        ):
            raise ValueError("legacy UnifiedScript fingerprint is invalid")

        story = load_autonomous_artifact(required["story"], GlobalStoryPlan)
        prior_routing = BeatSourceRoutingPlan.from_dict(
            load_json(required["routing"])
        )
        prior_critic = load_autonomous_artifact(
            required["critic"], PlanningCriticReport
        )
        corrected_beats_payload = dict(raw_beats)
        corrected_rows: list[dict[str, Any]] = []
        for prior, canonical_text in zip(beat_rows, unit_texts):
            row = dict(prior)
            row["text"] = canonical_text
            corrected_rows.append(row)
        corrected_beats_payload["source_script"] = full_text
        corrected_beats_payload["beats"] = corrected_rows
        corrected_beats = NarrativeBeatDocument.from_dict(
            corrected_beats_payload
        )
        corrected_routing = BeatSourceRoutingPlan.build(
            corpus.project_id,
            corrected_beats,
            corpus,
            prior_routing.routes,
        )
        corrected_script = UnifiedScript(
            project_id=str(raw_script["project_id"]),
            story_plan_fingerprint=story.fingerprint,
            language=str(raw_script["language"]),
            target_duration=float(raw_script["target_duration"]),
            full_text=full_text,
            beats=tuple(
                {"beat_id": value.beat_id, "text": value.text}
                for value in corrected_beats.beats
            ),
            override_used=bool(raw_script["override_used"]),
        )
        corrected_critic = PlanningCriticReport(
            project_id=prior_critic.project_id,
            request_fingerprint=prior_critic.request_fingerprint,
            corpus_fingerprint=prior_critic.corpus_fingerprint,
            story_plan_fingerprint=story.fingerprint,
            beats_fingerprint=narrative_beats_fingerprint(corrected_beats),
            routing_fingerprint=corrected_routing.fingerprint,
            attempt=prior_critic.attempt,
            gate_passed=prior_critic.gate_passed,
            issues=prior_critic.issues,
            metrics=prior_critic.metrics,
            provider_mode=prior_critic.provider_mode,
        )
        corrected_binding = build_canonical_binding(
            canonical_narration_id=str(canonical["narration_id"]),
            canonical_full_text_sha256=str(canonical["full_text_sha256"]),
            unified_script_fingerprint=corrected_script.fingerprint,
            narrative_beats_fingerprint=narrative_beats_fingerprint(
                corrected_beats
            ),
        )

        prior_payloads = {
            name: load_json(path)
            for name, path in required.items()
            if name != "canonical"
        }
        prior_identity = fingerprint(prior_payloads)
        archive_root = (
            self.output
            / "narration_boundary_transport_history"
            / prior_identity[:16]
        )
        for name, payload in prior_payloads.items():
            archive_path = archive_root / f"{name}.json"
            if archive_path.is_file():
                if load_json(archive_path) != payload:
                    raise ValueError(
                        f"narration boundary archive collision: {archive_path}"
                    )
            else:
                write_json_atomic(archive_path, payload)

        write_json_atomic(required["beats"], corrected_beats.to_dict())
        write_json_atomic(required["routing"], corrected_routing.to_dict())
        write_json_atomic(required["critic"], corrected_critic.to_dict())
        write_json_atomic(required["binding"], corrected_binding)
        _write_planning_routing_contract(
            self.output / "planning_routing_contract.json",
            request_fingerprint=self.request.fingerprint,
            corpus_fingerprint=corpus.fingerprint,
            story_plan_fingerprint=story.fingerprint,
            beats_fingerprint=narrative_beats_fingerprint(corrected_beats),
            routing_fingerprint=corrected_routing.fingerprint,
        )
        # Write the strict UnifiedScript last.  A process interruption before this
        # point leaves the legacy script as a deterministic migration retry marker.
        write_json_atomic(required["script"], corrected_script.to_dict())
        migration = {
            "schema_version": "1.0.0",
            "policy_version": "canonical-narration-boundary-transport-v1",
            "request_fingerprint": self.request.fingerprint,
            "corpus_fingerprint": corpus.fingerprint,
            "canonical_narration_id": canonical["narration_id"],
            "canonical_full_text_sha256": canonical["full_text_sha256"],
            "prior_payload_fingerprint": prior_identity,
            "archive_directory": str(
                archive_root.relative_to(self.output)
            ).replace("\\", "/"),
            "boundary_character_count_restored": sum(
                len(canonical_text) - len(prior)
                for prior, canonical_text in zip(prior_beat_texts, unit_texts)
            ),
            "authoritative_text_source": (
                "canonical_narration_final.narration_units"
            ),
            "planning_authored_text": False,
            "narration_text_changed": False,
            "tts_reuse_permitted": True,
            "acceptance_gates_changed": False,
            "downstream_revalidation_required": [
                "visual_beats",
                "visual_beat_timing",
                "candidate_pools",
                "global_assignment",
                "timeline",
                "render",
                "qc",
            ],
        }
        migration["fingerprint"] = fingerprint(migration)
        write_json_atomic(
            self.output / "narration_boundary_transport_migration.json",
            migration,
        )
        return True

    def _planning_outputs_reusable(self, corpus: MultiSourceCorpus) -> bool:
        diagnostic_path = self.output / "planning_reuse_diagnostic.json"

        def record_decision(
            reusable: bool,
            reason: str,
            *,
            details: Mapping[str, Any] | None = None,
        ) -> bool:
            """Persist why resume reused or rejected an accepted planning result.

            Planning reuse is a fail-closed optimization, but a bare ``False`` made
            corrupt or stale checkpoints indistinguishable from a genuinely changed
            editorial request.  The report is advisory and must never make the
            underlying validation less strict or prevent a fresh plan from running.
            """

            payload: dict[str, Any] = {
                "schema_version": "1.0.0",
                "policy_version": "planning-reuse-decision-audit-v1",
                "project_id": self.request.project_id,
                "request_fingerprint": self.request.fingerprint,
                "corpus_fingerprint": corpus.fingerprint,
                "reusable": bool(reusable),
                "reason": str(reason),
                "details": dict(details or {}),
            }
            payload["fingerprint"] = fingerprint(payload)
            try:
                write_json_atomic(diagnostic_path, payload)
            except (OSError, TypeError, ValueError):
                # Diagnostics cannot relax or block the fail-closed decision.
                pass
            return bool(reusable)

        paths: tuple[Path, ...] = (
            self.output / "global_story_plan.json", self.output / "unified_script.json",
            self.output / "narrative_beats.json", self.output / "beat_source_routing.json",
            self.output / "planning_critic.json", self.output / "narration.txt",
            self.output / "visual_beats.json",
            self.output / "visual_beat_source_routing.json",
            self.output / "visual_decomposition_report.json",
        )
        if self.request.material_feedback_policy == "adaptive":
            paths = (
                *paths,
                self.output / "script_adaptation_scope.json",
                self.output / "planning_routing_contract.json",
                self.output / "canonical_narration_final.json",
                self.output / "narration_lineage.json",
                self.output / "planning_revision_request.json",
                self.output / "canonical_narration_binding.json",
            )
        missing = [value.name for value in paths if not value.is_file()]
        if missing:
            return record_decision(
                False,
                "required_artifacts_missing",
                details={"missing_artifacts": missing},
            )
        try:
            boundary_transport_migrated = (
                self._migrate_accepted_narration_boundary_transport(corpus)
            )
            story = load_autonomous_artifact(paths[0], GlobalStoryPlan)
            script = load_autonomous_artifact(paths[1], UnifiedScript)
            beats = NarrativeBeatDocument.from_dict(load_json(paths[2]))
            routing = BeatSourceRoutingPlan.from_dict(load_json(paths[3]))
            critic = load_autonomous_artifact(paths[4], PlanningCriticReport)
            visual_beats = NarrativeBeatDocument.from_dict(
                load_json(self.output / "visual_beats.json")
            )
            visual_routing = BeatSourceRoutingPlan.from_dict(
                load_json(self.output / "visual_beat_source_routing.json")
            )
            visual_routing.validate_context(visual_beats, corpus)
            expected_visual = self._decompose_visual_contract(beats, routing, corpus)
            prior_visual_report = load_json(
                self.output / "visual_decomposition_report.json"
            )
            expected_visual = _carry_forward_audited_visual_route_recovery(
                expected_visual,
                prior_beats=visual_beats,
                prior_routing=visual_routing,
                prior_report=prior_visual_report,
                audit_path=(
                    self.output / "supplemental_route_recovery.json"
                ),
                corpus=corpus,
            )
            visual_contract_changed = (
                visual_beats.to_dict() != expected_visual.beats.to_dict()
            )
            visual_routing_changed = (
                visual_routing.to_dict() != expected_visual.routing.to_dict()
            )
            visual_report_changed = prior_visual_report != expected_visual.report
            visual_projection_matches = not (
                visual_contract_changed
                or visual_routing_changed
                or visual_report_changed
            )
            beats_fingerprint = narrative_beats_fingerprint(beats)
            contract_routing_fingerprint: str | None = None
            if self.request.material_feedback_policy == "adaptive":
                self._load_validated_canonical_narration(
                    script=script,
                    beats=beats,
                )
                adaptation = self._load_intact_fingerprinted_mapping(
                    self.output / "script_adaptation_scope.json"
                )
                adaptation_checks = {
                    "current_policy": _adaptation_scope_uses_current_policy(
                        adaptation
                    ),
                    "gate_passed": adaptation.get("gate_passed") is True,
                    "request_bound": adaptation.get("request_fingerprint")
                    == self.request.fingerprint,
                    "provider_bound": (
                        adaptation.get("provider_fingerprint") is None
                        or adaptation.get("provider_fingerprint")
                        == provider_fingerprint(self.providers.planning_provider)
                    ),
                }
                failed_adaptation_checks = sorted(
                    key for key, passed in adaptation_checks.items() if not passed
                )
                if failed_adaptation_checks:
                    return record_decision(
                        False,
                        "script_adaptation_scope_rejected",
                        details={"failed_checks": failed_adaptation_checks},
                    )
                contract_path = self.output / "planning_routing_contract.json"
                recovery_path = self.output / "supplemental_route_recovery.json"
                contract_routing_fingerprint = (
                    _planning_routing_contract_bound_route(
                        contract_path,
                        request_fingerprint=self.request.fingerprint,
                        corpus_fingerprint=corpus.fingerprint,
                        story_plan_fingerprint=story.fingerprint,
                        beats_fingerprint=beats_fingerprint,
                    )
                )
                contract_accepted = (
                    contract_routing_fingerprint is not None
                    and _planning_routing_contract_accepts_current_route(
                        contract_path,
                        recovery_path,
                        request_fingerprint=self.request.fingerprint,
                        corpus_fingerprint=corpus.fingerprint,
                        story_plan_fingerprint=story.fingerprint,
                        beats_fingerprint=beats_fingerprint,
                        current_routing_fingerprint=routing.fingerprint,
                    )
                )
                if not contract_accepted:
                    return record_decision(
                        False,
                        "planning_routing_contract_rejected",
                        details={
                            "bound_routing_fingerprint": (
                                contract_routing_fingerprint
                            ),
                            "current_routing_fingerprint": routing.fingerprint,
                        },
                    )
            routing.validate_context(beats, corpus)
            expected_script_beats = tuple(
                {"beat_id": beat.beat_id, "text": beat.text}
                for beat in beats.beats
            )
            expected_critic_route = (
                contract_routing_fingerprint
                if contract_routing_fingerprint is not None
                else routing.fingerprint
            )
            plan_checks = {
                "story_project_bound": story.project_id
                == self.request.project_id,
                "story_request_bound": story.request_fingerprint
                == self.request.fingerprint,
                "story_corpus_bound": story.corpus_fingerprint
                == corpus.fingerprint,
                "story_provider_bound": story.provider_fingerprint
                == provider_fingerprint(self.providers.planning_provider),
                "script_project_bound": script.project_id
                == self.request.project_id,
                "script_story_bound": script.story_plan_fingerprint
                == story.fingerprint,
                "script_language_bound": script.language
                == self.request.language,
                "script_duration_bound": script.target_duration
                == self.request.target_duration,
                "script_beats_bound": script.beats == expected_script_beats,
                "narration_segmentation_roundtrip": narration_beat_text_matches(
                    script.full_text,
                    tuple(beat.text for beat in beats.beats),
                ),
                "critic_gate_passed": critic.gate_passed,
                "critic_project_bound": critic.project_id
                == self.request.project_id,
                "critic_request_bound": critic.request_fingerprint
                == self.request.fingerprint,
                "critic_corpus_bound": critic.corpus_fingerprint
                == corpus.fingerprint,
                "critic_story_bound": critic.story_plan_fingerprint
                == story.fingerprint,
                "critic_beats_bound": critic.beats_fingerprint
                == beats_fingerprint,
                "critic_routing_bound": critic.routing_fingerprint
                == expected_critic_route,
                "critic_mode_bound": critic.provider_mode == self.request.mode,
                "narration_transport_bound": (
                    self.output / "narration.txt"
                ).read_text(encoding="utf-8")
                == script.full_text + "\n",
                "anchor_claims_preserved": all(
                    _normalized_text(anchor)
                    in _normalized_text(script.full_text)
                    for anchor in _effective_script_anchor_claims(
                        self._current_script_anchor_claims(),
                        (
                            adaptation.get("scope")
                            if self.request.material_feedback_policy == "adaptive"
                            else None
                        ),
                    )
                ),
            }
            failed_plan_checks = sorted(
                key for key, passed in plan_checks.items() if not passed
            )
            if failed_plan_checks:
                return record_decision(
                    False,
                    "accepted_plan_binding_rejected",
                    details={"failed_checks": failed_plan_checks},
                )
            if visual_projection_matches:
                return record_decision(
                    True,
                    (
                        "accepted_narration_boundary_transport_migrated"
                        if boundary_transport_migrated
                        else "accepted_plan_exact_match"
                    ),
                    details={
                        "narration_roundtrip_exact": True,
                        "tts_reuse_permitted": True,
                    },
                )
            migration = {
                "schema_version": "1.0.0",
                "policy_version": "accepted-narration-visual-projection-refresh-v1",
                "request_fingerprint": self.request.fingerprint,
                "corpus_fingerprint": corpus.fingerprint,
                "story_plan_fingerprint": story.fingerprint,
                "parent_narrative_beats_fingerprint": (
                    expected_visual.report[
                        "parent_narrative_beats_fingerprint"
                    ]
                ),
                "prior_visual_beats_fingerprint": fingerprint(
                    visual_beats.to_dict()
                ),
                "prior_visual_routing_fingerprint": visual_routing.fingerprint,
                "prior_visual_decomposition_fingerprint": (
                    prior_visual_report.get("fingerprint")
                    if isinstance(prior_visual_report, Mapping)
                    else None
                ),
                "visual_beats_fingerprint": expected_visual.report[
                    "visual_beats_fingerprint"
                ],
                "visual_routing_fingerprint": expected_visual.routing.fingerprint,
                "visual_decomposition_fingerprint": expected_visual.report[
                    "fingerprint"
                ],
                "narration_text_changed": False,
                "tts_reuse_permitted": True,
                "acceptance_gates_changed": visual_contract_changed,
                "downstream_revalidation_required": [
                    "visual_beat_timing",
                    "candidate_pools",
                    "global_assignment",
                    "timeline",
                    "render",
                    "qc",
                ],
            }
            migration["fingerprint"] = fingerprint(migration)
            write_json_atomic(
                self.output / "visual_beats.json",
                expected_visual.beats.to_dict(),
            )
            write_json_atomic(
                self.output / "visual_beat_source_routing.json",
                expected_visual.routing.to_dict(),
            )
            write_json_atomic(
                self.output / "visual_decomposition_report.json",
                expected_visual.report,
            )
            write_json_atomic(
                self.output / "visual_projection_migration.json",
                migration,
            )
            return record_decision(
                True,
                "accepted_narration_visual_projection_migrated",
                details={
                    "visual_decomposition_fingerprint": expected_visual.report[
                        "fingerprint"
                    ],
                    "tts_reuse_permitted": True,
                },
            )
        except Exception as exc:
            return record_decision(
                False,
                "validation_exception",
                details={
                    "exception_type": type(exc).__name__,
                    "message": str(exc),
                },
            )

    def _reuse_frozen_plan_after_material_addition(
        self,
        corpus: MultiSourceCorpus,
        evidence: Sequence[SourceEvidencePack],
    ) -> PlanningCriticReport | None:
        """Carry an accepted script forward across a footage-only corpus extension.

        The previous implementation treated appended footage as a brand-new editorial
        request, which needlessly regenerated the script, TTS, and every route.  A
        material round now preserves wording and audio, widens only the beats named by
        the supplement request, and lets the normal shot-level retriever prove whether
        the new footage actually closes the gap.
        """

        if self.request.material_feedback_policy != "adaptive":
            return None
        addition_path: Path | None = None
        addition: Mapping[str, Any] | None = None
        revisions_root = self.output / "material_revisions"
        if not revisions_root.is_dir():
            return None
        for candidate in sorted(
            revisions_root.glob("round_*/addition.json"), reverse=True
        ):
            try:
                payload = load_json(candidate)
            except (OSError, TypeError, ValueError):
                continue
            if (
                isinstance(payload, Mapping)
                and payload.get("request_fingerprint") == self.request.fingerprint
            ):
                addition_path = candidate
                addition = payload
                break
        if addition_path is None or addition is None:
            return None
        required = (
            self.output / "global_story_plan.json",
            self.output / "unified_script.json",
            self.output / "narrative_beats.json",
            self.output / "beat_source_routing.json",
            self.output / "planning_critic.json",
            self.output / "narration.wav",
            self.output / "narration_artifact.json",
            self.output / "planning_routing_contract.json",
            self.output / "visual_beats.json",
        )
        if not all(path.is_file() for path in required):
            return None
        try:
            story = load_autonomous_artifact(required[0], GlobalStoryPlan)
            script = load_autonomous_artifact(required[1], UnifiedScript)
            beats = NarrativeBeatDocument.from_dict(load_json(required[2]))
            routing = BeatSourceRoutingPlan.from_dict(load_json(required[3]))
            prior_critic = load_autonomous_artifact(required[4], PlanningCriticReport)
            visual_beats = NarrativeBeatDocument.from_dict(load_json(required[8]))
        except (OSError, TypeError, ValueError):
            return None
        if (
            story.request_fingerprint
            != str(addition.get("prior_request_fingerprint") or "")
            or story.provider_fingerprint
            != provider_fingerprint(self.providers.planning_provider)
            or not prior_critic.gate_passed
            or not _planning_routing_contract_accepts_current_route(
                self.output / "planning_routing_contract.json",
                self.output / "supplemental_route_recovery.json",
                request_fingerprint=story.request_fingerprint,
                corpus_fingerprint=story.corpus_fingerprint,
                story_plan_fingerprint=story.fingerprint,
                beats_fingerprint=narrative_beats_fingerprint(beats),
                current_routing_fingerprint=routing.fingerprint,
            )
            or routing.project_id != corpus.project_id
            or routing.narrative_beats_fingerprint
            != narrative_beats_fingerprint(beats)
            or script.full_text
            != "".join(beat.text for beat in beats.beats)
        ):
            return None
        available = {source.source_id for source in corpus.registry.sources}
        added_ids = tuple(
            str(row.get("source_id") or "")
            for row in addition.get("added_sources", ())
            if isinstance(row, Mapping)
            and str(row.get("source_id") or "") in available
            and (
                self.output
                / "sources"
                / str(row.get("source_id") or "")
                / "stage_state.json"
            ).is_file()
            and (
                self.output
                / "sources"
                / str(row.get("source_id") or "")
                / "shot_catalog.json"
            ).is_file()
        )
        if not added_ids:
            return None
        # A later material round inherits the visually validated routes added by
        # every earlier round.  Passing only this round's IDs makes the planning
        # critic forget that those prior supplements were deliberately routed,
        # so it rejects the frozen plan and falls through to a global rewrite.
        # Reuse all durable supplemental analyses for evidence-coverage purposes;
        # the route expansion below remains restricted to this addition's strict
        # query-derived beat bindings.
        visually_routed_supplement_ids = _analyzed_supplemental_source_ids(
            self.output,
            tuple(sorted(available)),
        )
        source_ids_by_beat = _narration_source_ids_by_beat_from_addition(
            addition,
            added_ids,
            beats,
            visual_beats,
        )

        # The completed-generation transaction intentionally rolls the root
        # material report back before the CLI appends footage.  The committed,
        # fingerprinted addition is therefore the durable authority for both
        # route scope and frozen-plan reuse.
        affected = set(source_ids_by_beat)
        if not affected:
            return None
        rebound = BeatSourceRoutingPlan(
            project_id=routing.project_id,
            narrative_beats_fingerprint=routing.narrative_beats_fingerprint,
            corpus_fingerprint=corpus.fingerprint,
            routes=routing.routes,
            source_cardinality_groups=routing.source_cardinality_groups,
        )
        expanded, changed = _expanded_supplemental_routing_plan(
            rebound,
            corpus,
            affected,
            added_ids,
            # Automatic acquisition binds each downloaded source to the exact
            # query beat that requested it.  This widening grants retrieval
            # eligibility only; the normal semantic, VLM, and capacity gates
            # still run below.  Never broaden an unbound/legacy addition to all
            # affected beats merely because its binding map is empty.
            source_ids_by_beat=source_ids_by_beat,
        )
        if not changed:
            return None
        expanded.validate_context(beats, corpus)
        evidence_by_beat = {
            str(row["beat_id"]): dict(row) for row in story.beat_evidence
        }
        rebound_evidence = []
        for beat in beats.beats:
            row = evidence_by_beat[beat.beat_id]
            row["allowed_source_ids"] = list(
                expanded.require_route(beat.beat_id).allowed_source_ids
            )
            rebound_evidence.append(row)
        rebound_story = GlobalStoryPlan(
            project_id=story.project_id,
            request_fingerprint=self.request.fingerprint,
            corpus_fingerprint=corpus.fingerprint,
            provider_fingerprint=provider_fingerprint(
                self.providers.planning_provider
            ),
            attempt=story.attempt,
            title=story.title,
            thesis=story.thesis,
            chapters=story.chapters,
            beat_evidence=tuple(rebound_evidence),
            editorial_brief=story.editorial_brief,
        )
        rebound_script = UnifiedScript(
            project_id=script.project_id,
            story_plan_fingerprint=rebound_story.fingerprint,
            language=script.language,
            target_duration=script.target_duration,
            full_text=script.full_text,
            beats=script.beats,
            override_used=script.override_used,
        )
        critic = critique_autonomous_plan(
            self.request,
            corpus,
            evidence,
            rebound_story,
            rebound_script,
            beats,
            expanded,
            attempt=1,
            planning_phase="initial_script_first",
            routed_visual_coverage_source_ids=visually_routed_supplement_ids,
            required_source_ids=self.required_source_ids,
        )
        if not critic.gate_passed:
            return None
        history = (
            {
                "attempt": 1,
                "response_fingerprint": rebound_story.fingerprint,
                "story_plan_fingerprint": rebound_story.fingerprint,
                "critic_fingerprint": critic.fingerprint,
                "gate_passed": True,
                "issues": [],
                "supplemental_frozen_plan": True,
            },
        )
        self._write_plan_outputs(
            rebound_story,
            rebound_script,
            beats,
            expanded,
            critic,
            history,
        )
        _apply_proven_candidate_routes_before_retrieval(
            self.output,
            corpus,
        )
        bound_visual_beat_ids = _apply_supplemental_binding_routes_before_retrieval(
            self.output,
            corpus,
        )
        adaptation = {
            "policy_version": SCRIPT_ADAPTATION_AUTHORITY_VERSION,
            "mode": "supplemental_frozen_visual_reroute",
            "request_fingerprint": self.request.fingerprint,
            "provider_fingerprint": provider_fingerprint(
                self.providers.planning_provider
            ),
            "gate_passed": True,
            "changed_beat_ids": [],
            "rerouted_beat_ids": sorted(changed),
            "script_changed": False,
            "acceptance_gates_changed": False,
        }
        adaptation["fingerprint"] = fingerprint(adaptation)
        write_json_atomic(
            self.output / "script_adaptation_scope.json",
            adaptation,
        )
        narration_reused = self._rebind_narration_for_unchanged_script(
            script,
            rebound_script,
        )
        audit = {
            "schema_version": "1.0.0",
            "policy_version": SUPPLEMENTAL_ROUTE_RECOVERY_POLICY_VERSION,
            "addition_path": str(addition_path.relative_to(self.output)).replace(
                "\\", "/"
            ),
            "prior_request_fingerprint": story.request_fingerprint,
            "request_fingerprint": self.request.fingerprint,
            "added_source_ids": list(added_ids),
            "rerouted_beat_ids": sorted(changed),
            "bound_visual_beat_ids": sorted(bound_visual_beat_ids),
            "script_changed": False,
            "narration_reused": narration_reused,
            "acceptance_gates_changed": False,
        }
        audit["fingerprint"] = fingerprint(audit)
        write_json_atomic(self.output / "supplemental_plan_reuse.json", audit)
        return critic

    def _current_script_anchor_claims(self) -> tuple[str, ...]:
        from .planning_gap_repair import effective_anchors
        path = self.output / "canonical_narration_final.json"
        return effective_anchors(
            self.request, load_json(path) if path.is_file() else None
        )

    def _write_narration_authority_outputs(
        self,
        result: Mapping[str, Any],
        *,
        script: UnifiedScript,
        beats: NarrativeBeatDocument,
        validate_only: bool = False,
    ) -> None:
        required = {
            "canonical_narration_base", "planning_revision_request",
            "writer_patchset", "naturalness_patchset",
            "canonical_narration_final", "narration_lineage",
            "factuality_report", "duration_report", "audience_ready_report",
            "segmentation_roundtrip", "preservation_metrics",
            "authority_schema_version",
        }
        if set(result) != required:
            raise ValueError("narration authority result fields mismatch")
        final = dict(result["canonical_narration_final"])
        if (
            not str(final.get("narration_id") or "").startswith(
                "canonical_narration_final"
            )
            or final.get("full_text") != script.full_text
            or final.get("full_text_sha256")
            != hashlib.sha256(script.full_text.encode("utf-8")).hexdigest()
            or final.get("generation_provenance", {}).get(
                "authoritative_writer"
            ) != "Naturalness Finalizer"
            or final.get("generation_provenance", {}).get(
                "planning_authored_text"
            ) is not False
        ):
            raise ValueError(
                "UnifiedScript is not bound to the canonical narration final"
            )
        request = dict(result["planning_revision_request"])
        base = dict(result["canonical_narration_base"])
        lineage = dict(result["narration_lineage"])
        validate_narration_lineage(
            lineage,
            expected_final_id=str(final["narration_id"]),
            expected_final_sha256=str(final["full_text_sha256"]),
        )
        lineage_by_id = {
            str(value.get("version_id") or ""): value
            for value in lineage.get("versions", ())
            if isinstance(value, Mapping)
        }
        request_parent = lineage_by_id.get(
            str(request.get("parent_narration_id") or "")
        )
        base_version = lineage_by_id.get("canonical_narration_base")
        if (
            not isinstance(request_parent, Mapping)
            or request_parent.get("full_text_sha256")
            != request.get("parent_full_text_sha256")
            or not isinstance(base_version, Mapping)
            or base.get("narration_id") != "canonical_narration_base"
            or base.get("full_text_sha256")
            != base_version.get("full_text_sha256")
        ):
            raise ValueError("narration revision request/base lineage mismatch")
        existing_base_path = self.output / "canonical_narration_base.json"
        if existing_base_path.is_file():
            existing_base = load_json(existing_base_path)
            if (
                not isinstance(existing_base, Mapping)
                or existing_base.get("full_text_sha256")
                != base.get("full_text_sha256")
                or existing_base.get("full_text") != base.get("full_text")
            ):
                raise ValueError(
                    "Planning rerun attempted to replace canonical narration base"
                )
        existing_final_path = self.output / "canonical_narration_final.json"
        if existing_final_path.is_file():
            existing_final = load_json(existing_final_path)
            if (
                (
                    not isinstance(existing_final, Mapping)
                    or request.get("parent_narration_id")
                    != existing_final.get("narration_id")
                    or request.get("parent_full_text_sha256")
                    != existing_final.get("full_text_sha256")
                )
                and not _is_idempotent_visual_planning_authority_replay(
                    result,
                    existing_final,
                )
            ):
                raise ValueError(
                    "Planning rerun did not revise from the current canonical final"
                )
        proof = final.get("generation_provenance", {}).get(
            "source_gap_requirement_projection"
        )
        if proof is not None:
            from .planning_gap_repair import canonical, effective_projection, effective_anchors
            effective_projection(canonical(base, self.request.language), final)
            effective_anchors(self.request, final)
        if validate_only:
            return
        preservation = dict(result["preservation_metrics"])
        visual_path = self.output / "visual_beats.json"
        visual_count = (
            len(
                NarrativeBeatDocument.from_dict(
                    load_json(visual_path)
                ).beats
            )
            if visual_path.is_file()
            else len(beats.beats)
        )
        preservation["visual_beat_count"] = visual_count
        preservation["narration_unit_visual_beat_one_to_one"] = (
            int(preservation.get("narration_unit_count") or 0) == visual_count
        )
        artifacts = {
            "canonical_narration_base.json": base,
            "planning_revision_request.json": request,
            "writer_patchset.json": dict(result["writer_patchset"]),
            "naturalness_patchset.json": dict(result["naturalness_patchset"]),
            "canonical_narration_final.json": final,
            "narration_lineage.json": lineage,
            "factuality_report.json": dict(result["factuality_report"]),
            "duration_report.json": dict(result["duration_report"]),
            "audience_ready_report.json": dict(result["audience_ready_report"]),
            "segmentation_roundtrip.json": dict(result["segmentation_roundtrip"]),
            "preservation_metrics.json": preservation,
        }
        for name, payload in artifacts.items():
            if (name == "canonical_narration_base.json" and existing_base_path.is_file()
                    and proof is not None):
                # BASE is historical authority, including its original required
                # facts. Effective requirements live on the validated descendant.
                continue
            write_json_atomic(self.output / name, payload)
        proof = final.get("generation_provenance", {}).get(
            "source_gap_requirement_projection"
        )
        if proof is not None:
            from .planning_gap_repair import canonical, effective_projection
            effective_projection(canonical(base, self.request.language), final)
            contract_path = self.output / "narration_content_contract.json"
            if contract_path.is_file():
                contract = load_json(contract_path)
                archive = self.output / "narration_content_contract.original.json"
                if not archive.exists():
                    write_json_atomic(archive, contract)
                contract["must_preserve_facts"] = list(final["required_claims"])
                contract["spoken_required_claims"] = list(final["required_claims"])
                contract["entities_and_places"] = [
                    row for row in contract.get("entities_and_places", ())
                    if row.get("name") not in proof["released_entities"]
                ]
                contract["source_gap_requirement_projection"] = dict(proof)
                contract.pop("fingerprint", None)
                contract["fingerprint"] = fingerprint(contract)
                write_json_atomic(contract_path, contract)
        binding = build_canonical_binding(
            canonical_narration_id=str(final["narration_id"]),
            canonical_full_text_sha256=str(final["full_text_sha256"]),
            unified_script_fingerprint=script.fingerprint,
            narrative_beats_fingerprint=narrative_beats_fingerprint(beats),
        )
        write_json_atomic(
            self.output / "canonical_narration_binding.json", binding
        )

    def _load_validated_canonical_narration(
        self,
        *,
        script: UnifiedScript,
        beats: NarrativeBeatDocument,
    ) -> tuple[dict[str, Any], dict[str, Any]]:
        final_path = self.output / "canonical_narration_final.json"
        binding_path = self.output / "canonical_narration_binding.json"
        lineage_path = self.output / "narration_lineage.json"
        request_path = self.output / "planning_revision_request.json"
        if not all(
            value.is_file()
            for value in (final_path, binding_path, lineage_path, request_path)
        ):
            raise ValueError("canonical narration authority artifacts are incomplete")
        final = load_json(final_path)
        binding = load_json(binding_path)
        lineage = load_json(lineage_path)
        revision_request = load_json(request_path)
        if not all(
            isinstance(value, Mapping)
            for value in (final, binding, lineage, revision_request)
        ):
            raise ValueError("canonical narration authority artifact is not an object")
        if (
            final.get("full_text") != script.full_text
            or final.get("full_text_sha256")
            != canonical_text_sha256(script.full_text)
        ):
            raise ValueError("UnifiedScript does not preserve canonical narration final")
        audience_ready = validate_audience_ready(script.full_text)
        if not audience_ready["gate_passed"]:
            raise ValueError(
                "canonical narration failed audience-ready validation before TTS/edit: "
                + "; ".join(audience_ready["production_metadiscourse_hits"])
            )
        validate_canonical_binding(
            binding,
            canonical=final,
            unified_script_fingerprint=script.fingerprint,
            narrative_beats_fingerprint=narrative_beats_fingerprint(beats),
        )
        validate_narration_lineage(
            lineage,
            expected_final_id=str(final.get("narration_id") or ""),
            expected_final_sha256=str(final.get("full_text_sha256") or ""),
        )
        lineage_version_ids = {
            str(value.get("version_id") or "")
            for value in lineage.get("versions", ())
            if isinstance(value, Mapping)
        }
        lineage_version_hashes = {
            str(value.get("version_id") or ""): str(
                value.get("full_text_sha256") or ""
            )
            for value in lineage.get("versions", ())
            if isinstance(value, Mapping)
        }
        if (
            revision_request.get("parent_narration_id")
            not in lineage_version_ids
            or lineage_version_hashes.get(
                str(revision_request.get("parent_narration_id") or "")
            ) != revision_request.get("parent_full_text_sha256")
            or any(
                key in revision_request
                for key in (
                    "full_text", "script", "narration", "rewritten_script",
                    "revised_full_text",
                )
            )
        ):
            raise ValueError("canonical narration revision request is invalid")
        return dict(final), dict(binding)

    def _rebind_canonical_binding_for_unchanged_text(
        self,
        *,
        script: UnifiedScript,
        beats: NarrativeBeatDocument,
    ) -> None:
        final_path = self.output / "canonical_narration_final.json"
        lineage_path = self.output / "narration_lineage.json"
        if not final_path.is_file() or not lineage_path.is_file():
            raise ValueError(
                "route-only planning cannot carry forward a pre-authority narration"
            )
        final = load_json(final_path)
        lineage = load_json(lineage_path)
        if not isinstance(final, Mapping) or not isinstance(lineage, Mapping):
            raise ValueError("canonical narration carry-forward artifact is invalid")
        if (
            final.get("full_text") != script.full_text
            or final.get("full_text_sha256")
            != canonical_text_sha256(script.full_text)
        ):
            raise ValueError("route-only planning attempted to change canonical narration")
        validate_narration_lineage(
            lineage,
            expected_final_id=str(final.get("narration_id") or ""),
            expected_final_sha256=str(final.get("full_text_sha256") or ""),
        )
        binding = build_canonical_binding(
            canonical_narration_id=str(final["narration_id"]),
            canonical_full_text_sha256=str(final["full_text_sha256"]),
            unified_script_fingerprint=script.fingerprint,
            narrative_beats_fingerprint=narrative_beats_fingerprint(beats),
        )
        write_json_atomic(
            self.output / "canonical_narration_binding.json", binding
        )

    def _rebind_narration_for_unchanged_script(
        self,
        prior_script: UnifiedScript,
        current_script: UnifiedScript,
    ) -> bool:
        if prior_script.full_text != current_script.full_text:
            return False
        canonical_id: str | None = None
        canonical_hash: str | None = None
        if self.request.material_feedback_policy == "adaptive":
            try:
                current_beats = NarrativeBeatDocument.from_dict(
                    load_json(self.output / "narrative_beats.json")
                )
                canonical, _ = self._load_validated_canonical_narration(
                    script=current_script,
                    beats=current_beats,
                )
                canonical_id = str(canonical["narration_id"])
                canonical_hash = str(canonical["full_text_sha256"])
            except (OSError, TypeError, ValueError):
                return False
        artifact_path = self.output / "narration_artifact.json"
        narration_path = self.output / "narration.wav"
        if not artifact_path.is_file() or not narration_path.is_file():
            return False
        artifact = load_json(artifact_path)
        if not isinstance(artifact, Mapping):
            return False
        identity = (
            {
                "name": "user-narration-override",
                "mode": self.request.mode,
                "credential_present": True,
            }
            if self.request.overrides["narration_audio"] is not None
            else dict(self.providers.tts_provider.identity())
        )
        if dict(artifact.get("provider_identity") or {}) != identity:
            return False
        if artifact.get("audio_sha256") != sha256_file(narration_path):
            return False
        rebound = dict(artifact)
        timing_path = self.output / "narration_beat_timing.json"
        synthesis = rebound.get("synthesis")
        if timing_path.is_file() and isinstance(synthesis, Mapping):
            timing = load_json(timing_path)
            if not isinstance(timing, Mapping) or not isinstance(
                timing.get("fingerprint"), str
            ):
                return False
            rebound["synthesis"] = {
                **dict(synthesis),
                "beat_timing_fingerprint": str(timing["fingerprint"]),
            }
        if not _narration_timing_artifact_reusable(rebound, self.output):
            return False
        input_fp = fingerprint(
            {
                "script_fingerprint": current_script.fingerprint,
                "provider": identity,
                "target_duration": self.request.target_duration,
                "canonical_narration_id": canonical_id,
                "canonical_full_text_sha256": canonical_hash,
                "override_sha256": (
                    sha256_file(Path(self.request.overrides["narration_audio"]))
                    if self.request.overrides["narration_audio"] is not None
                    else None
                ),
            }
        )
        rebound["input_fingerprint"] = input_fp
        rebound["script_fingerprint"] = current_script.fingerprint
        rebound["canonical_narration_id"] = canonical_id
        rebound["canonical_full_text_sha256"] = canonical_hash
        rebound.pop("fingerprint", None)
        rebound["fingerprint"] = fingerprint(rebound)
        write_json_atomic(artifact_path, rebound)
        return True

    def _rebind_narration_timing_for_unchanged_text(
        self,
        prior_beats: NarrativeBeatDocument,
        current_beats: NarrativeBeatDocument,
    ) -> bool:
        """Rebind acoustic timings when only non-text beat metadata changed."""

        prior_rows = tuple((beat.beat_id, beat.text) for beat in prior_beats.beats)
        current_rows = tuple((beat.beat_id, beat.text) for beat in current_beats.beats)
        if prior_rows != current_rows:
            return False
        path = self.output / "narration_beat_timing.json"
        audio = self.output / "narration.wav"
        if not audio.is_file():
            return False
        if not path.is_file():
            artifact_path = self.output / "narration_artifact.json"
            if not artifact_path.is_file():
                return False
            artifact = load_json(artifact_path)
            if not isinstance(artifact, Mapping):
                return False
            synthesis = artifact.get("synthesis")
            identity = artifact.get("provider_identity")
            timing_required = (
                isinstance(identity, Mapping)
                and identity.get("name") == "minimax-unified-tts"
            ) or (
                isinstance(synthesis, Mapping)
                and any(
                    synthesis.get(key) is not None
                    for key in (
                        "beat_timing_path",
                        "beat_timing_fingerprint",
                        "beat_timing_strategy",
                    )
                )
            )
            # Fixture and providers without a measured beat-timing contract
            # have nothing to rebind.  Do not fabricate a timing artifact.
            return not timing_required
        payload = load_json(path)
        if not isinstance(payload, Mapping):
            return False
        declared = payload.get("fingerprint")
        if declared != fingerprint(
            {key: value for key, value in payload.items() if key != "fingerprint"}
        ):
            return False
        if payload.get("audio_sha256") != sha256_file(audio):
            return False
        rows = payload.get("beats")
        if not isinstance(rows, list) or len(rows) != len(current_beats.beats):
            return False
        for beat, row in zip(current_beats.beats, rows):
            if (
                not isinstance(row, Mapping)
                or row.get("beat_id") != beat.beat_id
                or row.get("text_sha256")
                != hashlib.sha256(beat.text.encode("utf-8")).hexdigest()
            ):
                return False
        rebound = dict(payload)
        rebound["narrative_beats_fingerprint"] = narrative_beats_fingerprint(
            current_beats
        )
        rebound.pop("fingerprint", None)
        rebound["fingerprint"] = fingerprint(rebound)
        write_json_atomic(path, rebound)
        return True

    def _repair_declared_narration_beat_timing(self) -> bool:
        """Rebuild a missing/invalid declared timing artifact from real audio.

        This recovery never synthesizes new narration and never estimates beat
        boundaries.  It uses the existing frozen WAV as the acoustic clock and
        the current NarrativeBeat text as the known transcript.  Providers that
        never declared a measured beat-timing contract are intentionally left
        alone; their capacity report retains its explicit text-weight strategy.
        """

        artifact_path = self.output / "narration_artifact.json"
        audio_path = self.output / "narration.wav"
        beats_path = self.output / "narrative_beats.json"
        if not artifact_path.is_file() or not audio_path.is_file() or not beats_path.is_file():
            return False
        artifact = load_json(artifact_path)
        if not isinstance(artifact, Mapping):
            raise TypeError("capacity repair narration artifact is malformed")
        if artifact.get("fingerprint") != fingerprint(
            {key: value for key, value in artifact.items() if key != "fingerprint"}
        ):
            raise ValueError("capacity repair narration artifact fingerprint mismatch")
        if artifact.get("audio_sha256") != sha256_file(audio_path):
            raise ValueError("capacity repair narration audio hash mismatch")
        beats = NarrativeBeatDocument.from_dict(load_json(beats_path))
        synthesis = artifact.get("synthesis")
        identity = artifact.get("provider_identity")
        timing_required = (
            isinstance(identity, Mapping)
            and identity.get("name") == "minimax-unified-tts"
        ) or (
            isinstance(synthesis, Mapping)
            and any(
                synthesis.get(key) is not None
                for key in (
                    "beat_timing_path",
                    "beat_timing_fingerprint",
                    "beat_timing_strategy",
                )
            )
        )
        if not timing_required:
            return False
        timing_path = self.output / "narration_beat_timing.json"
        expected_fingerprint = (
            str(synthesis.get("beat_timing_fingerprint"))
            if isinstance(synthesis, Mapping)
            and isinstance(synthesis.get("beat_timing_fingerprint"), str)
            else None
        )
        if narration_beat_timing_reusable(
            timing_path,
            beats,
            audio_path,
            expected_fingerprint=expected_fingerprint,
            expected_audio_duration=float(artifact.get("duration") or 0.0),
        ):
            return False
        if self.request.mode != "production":
            raise ValueError(
                "declared narration beat timing is missing outside production "
                "audio recovery"
            )
        aligner = (
            align_english_narration_with_project_whisper
            if self.request.language.casefold().startswith("en")
            else align_narration_with_project_funasr
        )
        rebuilt = aligner(
            beats,
            audio_path,
            timing_path,
            ffmpeg_path=self.ffmpeg,
            ffprobe_path=self.ffprobe,
        )
        # Validate the freshly written artifact against the exact audio and beat
        # document before rebinding its fingerprint into narration metadata.
        load_validated_narration_beat_durations(
            timing_path,
            beats,
            audio_path,
            expected_audio_duration=float(artifact.get("duration") or 0.0),
        )
        updated = dict(artifact)
        updated["synthesis"] = {
            **(dict(synthesis) if isinstance(synthesis, Mapping) else {}),
            "beat_timing_path": "narration_beat_timing.json",
            "beat_timing_fingerprint": str(rebuilt["fingerprint"]),
            "beat_timing_strategy": str(rebuilt["strategy"]),
            "beat_timing_rebuilt_from_existing_audio": True,
        }
        updated.pop("fingerprint", None)
        updated["fingerprint"] = fingerprint(updated)
        write_json_atomic(artifact_path, updated)
        return True

    def _capacity_repair_duration_calibration(
        self,
        current_plan: Mapping[str, Any],
        capacity_report: Mapping[str, Any],
    ) -> tuple[dict[str, Any], dict[str, float]]:
        """Bind repair bounds to validated timing or the audited capacity clock."""

        narration_path = self.output / "narration.wav"
        artifact = load_json(self.output / "narration_artifact.json")
        if not isinstance(artifact, Mapping):
            raise TypeError("capacity repair narration artifact is malformed")
        if artifact.get("fingerprint") != fingerprint(
            {key: value for key, value in artifact.items() if key != "fingerprint"}
        ):
            raise ValueError("capacity repair narration artifact fingerprint mismatch")
        if artifact.get("audio_sha256") != sha256_file(narration_path):
            raise ValueError("capacity repair narration audio hash mismatch")
        reference_duration = float(artifact.get("duration") or 0.0)
        plan_text = " ".join(
            str(value.get("text") or "")
            for value in current_plan.get("beats", ())
            if isinstance(value, Mapping)
        )
        reference_units = _narration_effective_units(
            plan_text, self.request.language
        )
        if reference_duration <= 0.0 or reference_units <= 0:
            raise ValueError("capacity repair narration calibration is invalid")
        beats = NarrativeBeatDocument.from_dict(
            load_json(self.output / "narrative_beats.json")
        )
        timing_path = self.output / "narration_beat_timing.json"
        if timing_path.is_file():
            beat_durations = load_validated_narration_beat_durations(
                timing_path,
                beats,
                narration_path,
                expected_audio_duration=reference_duration,
            )
            duration_source = "validated_known_text_audio_timing"
        else:
            # The capacity failure was computed against these exact target
            # durations.  Reuse that audited clock when the TTS provider never
            # declared measured per-beat timing; do not write an estimated
            # timing artifact or label these values as acoustic measurements.
            rows = [
                dict(value)
                for value in capacity_report.get("beat_capacities", ())
                if isinstance(value, Mapping)
            ]
            beat_durations = {
                str(value.get("beat_id") or ""): float(
                    value.get("target_duration") or 0.0
                )
                for value in rows
                if str(value.get("beat_id") or "")
            }
            beat_ids = {beat.beat_id for beat in beats.beats}
            if (
                len(beat_durations) != len(rows)
                or set(beat_durations) != beat_ids
                or any(
                    not math.isfinite(value) or value <= 0.0
                    for value in beat_durations.values()
                )
                or abs(sum(beat_durations.values()) - reference_duration) > 1e-3
            ):
                raise ValueError(
                    "capacity repair lacks a complete authoritative beat-duration clock"
                )
            duration_source = (
                "capacity_report:"
                + str(capacity_report.get("beat_duration_strategy") or "unspecified")
            )
        calibration = {
            "policy_version": "capacity-repair-duration-clock-v2-validated",
            "reference_actual_duration": reference_duration,
            "reference_effective_units": reference_units,
            "beat_actual_durations": dict(beat_durations),
            "beat_duration_source": duration_source,
        }
        return calibration, dict(beat_durations)

    def _refresh_visual_beat_timing(
        self,
        *,
        expected_audio_duration: float,
    ) -> dict[str, Any] | None:
        parent_timing = self.output / "narration_beat_timing.json"
        parent_beats_path = self.output / "narrative_beats.json"
        visual_beats_path = self.output / "visual_beats.json"
        audio_path = self.output / "narration.wav"
        if not parent_timing.is_file():
            return None
        if not all(
            path.is_file()
            for path in (parent_beats_path, visual_beats_path, audio_path)
        ):
            raise ValueError("visual timing projection inputs are incomplete")
        parent_beats = NarrativeBeatDocument.from_dict(
            load_json(parent_beats_path)
        )
        visual_beats = NarrativeBeatDocument.from_dict(
            load_json(visual_beats_path)
        )
        return project_narration_timing_to_visual_beats(
            parent_timing,
            parent_beats,
            visual_beats,
            audio_path,
            self.output / "visual_beat_timing.json",
            expected_audio_duration=expected_audio_duration,
            minimum_visual_beat_duration=(
                _autonomous_assignment_policy().minimum_clip_duration
            ),
            require_acoustic_boundaries=self.request.mode == "production",
        )

    def _select_narration_delivery_direction(
        self,
        script: UnifiedScript,
        tts_identity: Mapping[str, Any],
    ) -> dict[str, Any]:
        planning_identity = dict(self.providers.planning_provider.identity())
        input_fingerprint = _narration_delivery_direction_input_fingerprint(
            request_fingerprint=self.request.fingerprint,
            script_fingerprint=script.fingerprint,
            planning_provider_identity=planning_identity,
            tts_provider_identity=tts_identity,
            language=self.request.language,
            style=self.request.style,
            target_duration=self.request.target_duration,
        )
        artifact_path = self.output / "narration_artifact.json"
        existing: Mapping[str, Any] | None = None
        if artifact_path.is_file():
            try:
                loaded = load_json(artifact_path)
                existing = loaded if isinstance(loaded, Mapping) else None
            except (OSError, TypeError, ValueError):
                existing = None
        reusable = _reusable_narration_delivery_direction(
            existing,
            expected_input_fingerprint=input_fingerprint,
        )
        if reusable is not None:
            return reusable

        selector = getattr(
            self.providers.planning_provider,
            "select_narration_delivery",
            None,
        )
        if not callable(selector):
            raise RuntimeError(
                "production MiniMax TTS requires Sol narration-delivery direction"
            )
        self.providers.require_stage(self.request.mode, "plan")
        selection = selector(
            script=script.full_text,
            instruction=self.request.instruction,
            target_duration=self.request.target_duration,
            language=self.request.language,
            style=self.request.style,
            tts_model=str(tts_identity.get("model") or ""),
            configured_voice=str(tts_identity.get("voice") or ""),
        )
        if not isinstance(selection, Mapping):
            raise TypeError("Sol narration-delivery direction must be an object")
        direction: dict[str, Any] = {
            "schema_version": "1.0.0",
            "policy_version": MINIMAX_NARRATION_DELIVERY_POLICY_VERSION,
            "input_fingerprint": input_fingerprint,
            "request_fingerprint": self.request.fingerprint,
            "script_fingerprint": script.fingerprint,
            "planning_provider_identity": planning_identity,
            "tts_provider_identity": dict(tts_identity),
            "selection": dict(selection),
        }
        direction["fingerprint"] = fingerprint(direction)
        return direction

    def synthesize(self, *, resume: bool = True) -> dict[str, Any]:
        if self.request.overrides["narration_audio"] is None:
            self.providers.require_stage(self.request.mode, "synthesize")
        self._stage_started("synthesize")
        script = load_autonomous_artifact(self.output / "unified_script.json", UnifiedScript)
        canonical_id: str | None = None
        canonical_hash: str | None = None
        if self.request.material_feedback_policy == "adaptive":
            beats = NarrativeBeatDocument.from_dict(
                load_json(self.output / "narrative_beats.json")
            )
            canonical, _ = self._load_validated_canonical_narration(
                script=script,
                beats=beats,
            )
            canonical_id = str(canonical["narration_id"])
            canonical_hash = str(canonical["full_text_sha256"])
        narration_path = self.output / "narration.wav"
        identity = (
            {"name": "user-narration-override", "mode": self.request.mode, "credential_present": True}
            if self.request.overrides["narration_audio"] is not None
            else dict(self.providers.tts_provider.identity())
        )
        delivery_direction = (
            self._select_narration_delivery_direction(script, identity)
            if self.request.overrides["narration_audio"] is None
            and identity.get("name") == "minimax-unified-tts"
            else None
        )
        input_fp = _narration_synthesis_input_fingerprint(
            script_fingerprint=script.fingerprint,
            provider_identity=identity,
            target_duration=self.request.target_duration,
            canonical_narration_id=canonical_id,
            canonical_full_text_sha256=canonical_hash,
            override_sha256=(
                sha256_file(Path(self.request.overrides["narration_audio"]))
                if self.request.overrides["narration_audio"] is not None
                else None
            ),
            delivery_direction_fingerprint=(
                str(delivery_direction["fingerprint"])
                if delivery_direction is not None
                else None
            ),
        )
        artifact_path = self.output / "narration_artifact.json"
        if resume and artifact_path.is_file() and narration_path.is_file():
            artifact = load_json(artifact_path)
            if (
                isinstance(artifact, Mapping)
                and artifact.get("input_fingerprint") == input_fp
                and artifact.get("audio_sha256") == sha256_file(narration_path)
                and _narration_timing_artifact_reusable(artifact, self.output)
                and artifact.get("fingerprint") == fingerprint({key: value for key, value in artifact.items() if key != "fingerprint"})
            ):
                visual_timing = self._refresh_visual_beat_timing(
                    expected_audio_duration=float(artifact["duration"])
                )
                self._update_spec_duration(float(artifact["duration"]))
                self._stage_done("synthesize", {
                    "narration_artifact_fingerprint": artifact["fingerprint"],
                    "visual_beat_timing_fingerprint": (
                        visual_timing["fingerprint"] if visual_timing else None
                    ),
                    "resume_reused": True,
                })
                return dict(artifact)
        if self.request.overrides["narration_audio"] is not None:
            _materialize_source(Path(self.request.overrides["narration_audio"]), narration_path, sha256_file(Path(self.request.overrides["narration_audio"])))
            synthesis = {"provider": "user-narration-override", "mode": self.request.mode}
        else:
            synthesis_kwargs: dict[str, Any] = {
                "language": self.request.language,
                "target_duration": self.request.target_duration,
            }
            if delivery_direction is not None:
                synthesis_kwargs["delivery_direction"] = delivery_direction[
                    "selection"
                ]
            synthesis = dict(
                self.providers.tts_provider.synthesize(
                    script.full_text,
                    narration_path,
                    **synthesis_kwargs,
                )
            )
        from auto_video.multi_source.editing.media import validate_external_narration

        probe = validate_external_narration(narration_path, ffprobe_path=self.ffprobe)
        duration = float(probe["duration"])
        if self.request.mode == "production" and not (
            MIN_REAL_TARGET_DURATION <= duration <= MAX_REAL_TARGET_DURATION
        ):
            raise ValueError(
                "production TTS duration must remain within the "
                f"{MIN_REAL_TARGET_DURATION:.0f}-{MAX_REAL_TARGET_DURATION:.0f} "
                "second contract"
            )
        allowed_delta = (
            0.05
            if self.request.mode == "fixture"
            else max(
                3.0,
                self.request.target_duration
                * NARRATION_DURATION_TOLERANCE_RATIO,
            )
        )
        if abs(duration - self.request.target_duration) > allowed_delta + 1e-6:
            raise ValueError(
                f"TTS duration misses requested target beyond policy: {duration:.3f}s versus {self.request.target_duration:.3f}s"
            )
        if (
            self.request.mode == "production"
            and str(identity.get("name") or "") == "minimax-unified-tts"
        ):
            beats = NarrativeBeatDocument.from_dict(
                load_json(self.output / "narrative_beats.json")
            )
            aligner = (
                align_english_narration_with_project_whisper
                if self.request.language.casefold().startswith("en")
                else align_narration_with_project_funasr
            )
            beat_timing = aligner(
                beats,
                narration_path,
                self.output / "narration_beat_timing.json",
                ffmpeg_path=self.ffmpeg,
                ffprobe_path=self.ffprobe,
            )
            synthesis["beat_timing_path"] = "narration_beat_timing.json"
            synthesis["beat_timing_fingerprint"] = beat_timing["fingerprint"]
            synthesis["beat_timing_strategy"] = beat_timing["strategy"]
        visual_timing = self._refresh_visual_beat_timing(
            expected_audio_duration=duration
        )
        artifact = {
            "schema_version": "1.0.0",
            "project_id": self.request.project_id,
            "mode": self.request.mode,
            "input_fingerprint": input_fp,
            "script_fingerprint": script.fingerprint,
            "canonical_narration_id": canonical_id,
            "canonical_full_text_sha256": canonical_hash,
            "provider_identity": identity,
            "synthesis": synthesis,
            "audio_path": "narration.wav",
            "audio_sha256": sha256_file(narration_path),
            "duration": duration,
        }
        if delivery_direction is not None:
            artifact["delivery_direction"] = delivery_direction
        artifact["fingerprint"] = fingerprint(artifact)
        write_json_atomic(artifact_path, artifact)
        self._update_spec_duration(duration)
        self._stage_done("synthesize", {
            "narration_artifact_fingerprint": artifact["fingerprint"],
            "visual_beat_timing_fingerprint": (
                visual_timing["fingerprint"] if visual_timing else None
            ),
            "resume_reused": False,
        })
        return artifact

    def _update_spec_duration(self, duration: float) -> None:
        current = RealMultiSourceProjectSpec.from_dict(load_json(self.spec_path))
        updated = RealMultiSourceProjectSpec(
            project_id=current.project_id,
            title=current.title,
            target_duration=duration,
            sources=current.sources,
            narration_script_path=current.narration_script_path,
            narration_audio_path=current.narration_audio_path,
            beats_path=current.beats_path,
            routing_plan_path=current.routing_plan_path,
        )
        if updated.fingerprint != current.fingerprint:
            write_real_project_spec(self.spec_path, updated)

    def _load_edit_visual_contract(
        self,
    ) -> tuple[NarrativeBeatDocument, BeatSourceRoutingPlan]:
        spec = load_real_project_spec(self.spec_path)
        beats = NarrativeBeatDocument.from_dict(
            load_json(self.output / Path(spec.beats_path))
        )
        routing = BeatSourceRoutingPlan.from_dict(
            load_json(self.output / Path(spec.routing_plan_path))
        )
        return beats, routing

    def _validate_production_spoken_clock(self) -> None:
        if self.request.mode != "production":
            return
        parents = NarrativeBeatDocument.from_dict(load_json(self.output / "narrative_beats.json"))
        visuals = NarrativeBeatDocument.from_dict(load_json(self.output / "visual_beats.json"))
        report = load_json(self.output / "visual_decomposition_report.json")
        if (report.get("schema_version") != VISUAL_DECOMPOSITION_VERSION or
            report.get("fingerprint") != fingerprint({k: v for k, v in report.items() if k != "fingerprint"}) or
            report.get("parent_narrative_beats_fingerprint") != fingerprint(parents.to_dict()) or
            report.get("visual_beats_fingerprint") != fingerprint(visuals.to_dict()) or
            any(not b.visual_only and not b.visual_requirements.spoken_spans for b in parents.beats)):
            raise ValueError("production edit/render requires current complete spoken-span planning; run plan or resume")
        parent_timing = load_json(self.output / "narration_beat_timing.json")
        timing_path = self.output / "visual_beat_timing.json"
        timing = load_json(timing_path)
        projection = timing.get("projection") or {}
        if (projection.get("policy_version") != "parent-acoustic-clock-atomic-visual-v4-measured-boundaries" or
            projection.get("parent_timing_fingerprint") != parent_timing.get("fingerprint") or
            projection.get("parent_narrative_beats_fingerprint") != narrative_beats_fingerprint(parents)):
            raise ValueError("production edit/render cannot consume estimated or stale visual cut timing; run synthesize or resume")
        for path, beats in ((self.output / "narration_beat_timing.json", parents), (timing_path, visuals)):
            load_validated_narration_beat_durations(path, beats, self.output / "narration.wav")

    def _build_semantic_candidate_rankers(
        self,
        corpus: MultiSourceCorpus,
    ) -> dict[str, SemanticCandidateRanker]:
        """Build the identical ranker set used by preflight and final editing."""

        semantic_config = SemanticCandidateRankerConfig(
            chunk_size=10,
            routes_per_shot=6,
            rerank_beats_per_call=2,
            chapter_vlm_batch_size=8,
            max_concurrent_requests=self.sol_max_concurrent_requests,
        )
        runtime_semantic_call_limit = int(os.environ.get('AUTO_VIDEO_SEMANTIC_RUNTIME_CALL_LIMIT', '500'))
        if runtime_semantic_call_limit < semantic_config.semantic_call_limit:
            raise ValueError('autonomous runtime semantic budget must cover the planned workload')
        beats, routing = self._load_edit_visual_contract()
        bundles = {bundle.source_id: bundle for bundle in corpus.bundles}
        rankers: dict[str, SemanticCandidateRanker] = {}
        for source in corpus.registry.sources:
            bundle = bundles[source.source_id]
            source_artifact_root = self.output / "sources" / source.source_id
            semantic_budget_epoch_fingerprint = fingerprint(
                {
                    "policy_version": "semantic-source-budget-epoch-v1",
                    "request_fingerprint": self.request.fingerprint,
                    "source_id": source.source_id,
                    "transcript_fingerprint": bundle.transcript_fingerprint,
                    "shot_catalog_fingerprint": bundle.shot_catalog_fingerprint,
                    "narrative_beats_fingerprint": narrative_beats_fingerprint(beats),
                    "routing_plan_fingerprint": routing.fingerprint,
                }
            )
            resume_state = _load_semantic_usage_resume_state(
                source_artifact_root / "semantic_usage_incremental.json",
                semantic_call_limit=runtime_semantic_call_limit,
                allow_algorithm_budget_roll_forward=True,
                semantic_budget_epoch_fingerprint=(
                    semantic_budget_epoch_fingerprint
                ),
            )
            ranker_backend = _isolated_semantic_backend(
                self.providers.production_backends.semantic_ranker_backend,
                request_limiter=self.structured_request_limiter,
            )
            router_source = (
                self.providers.production_backends.semantic_router_backend
                or self.providers.production_backends.semantic_ranker_backend
            )
            routing_backend = (
                ranker_backend
                if router_source
                is self.providers.production_backends.semantic_ranker_backend
                else _isolated_semantic_backend(
                    router_source,
                    request_limiter=self.structured_request_limiter,
                )
            )
            rankers[source.source_id] = SemanticCandidateRanker(
                llm_backend=ranker_backend,
                routing_backend=routing_backend,
                vlm_backend=_isolated_semantic_backend(
                    self.providers.production_backends.semantic_vlm_backend,
                    request_limiter=self.structured_request_limiter,
                ),
                cache_dir=source_artifact_root / ".semantic_candidate_cache",
                config=semantic_config,
                semantic_calls_already_used=resume_state[
                    "semantic_calls_already_used"
                ],
                prior_semantic_usage=resume_state["prior_semantic_usage"],
                semantic_budget_epoch_fingerprint=resume_state[
                    "semantic_budget_epoch_fingerprint"
                ],
                runtime_semantic_call_limit=runtime_semantic_call_limit,
                audit_output_dir=source_artifact_root,
            )
        return rankers

    def preflight_candidates(
        self,
        *,
        candidates_per_beat: int = 10,
        resume: bool = True,
    ) -> dict[str, Any]:
        """Retrieve and solve against analyzed footage before TTS or rendering.

        The preflight uses the production atomic visual contracts, semantic/VLM
        thresholds, source identities, interval constraints, and global unique-shot
        solver.  It deliberately uses the canonical duration estimate instead of
        producing audio; the final edit must solve again against measured TTS timing.
        It performs one fixed-depth retrieval pass and, only when a beat has a
        proven empty accepted pool, at most one targeted maximum-shortlist recovery
        for those beats.  It never downloads material or invokes the adaptive
        material/deepening loop.
        """

        if not 1 <= int(candidates_per_beat) <= 20:
            raise ValueError("candidate preflight depth must be in [1, 20]")
        self.providers.require_stage(self.request.mode, "edit")
        # Standalone ``plan`` does not need a render spec, while both the full
        # run and this independent preflight do.  Reuse the normal idempotent
        # preparation path so the command never relies on an incidental prior
        # ``analyze`` invocation.
        self.prepare_sources(resume=True)
        self._stage_started("candidate_preflight")
        corpus = self._load_corpus()
        script = load_autonomous_artifact(
            self.output / "unified_script.json", UnifiedScript
        )
        parent_beats = NarrativeBeatDocument.from_dict(
            load_json(self.output / "narrative_beats.json")
        )
        canonical: Mapping[str, Any] | None = None
        if self.request.material_feedback_policy == "adaptive":
            canonical, _ = self._load_validated_canonical_narration(
                script=script,
                beats=parent_beats,
            )
        audience = validate_audience_ready(script.full_text)
        if not audience["gate_passed"]:
            raise ValueError(
                "candidate preflight rejects production metadiscourse before retrieval"
            )

        beats, routing = self._load_edit_visual_contract()
        routing.validate_context(beats, corpus)
        rankers = self._build_semantic_candidate_rankers(corpus)
        assignment_policy = _autonomous_assignment_policy()
        spec = load_real_project_spec(self.spec_path)
        retriever = ProductionMultiSourceCandidateRetriever(
            corpus,
            beats,
            routing,
            rankers=rankers,
            source_display_names={
                value.source_id: value.display_name for value in spec.sources
            },
            user_instruction=(
                "Produce an evidence-grounded documentary edit for: " + spec.title
            ),
            visual_profile=assignment_policy.visual_profile,
            minimum_clip_duration=assignment_policy.minimum_clip_duration,
            transition_buffer_seconds=assignment_policy.transition_buffer_seconds,
            max_concurrent_source_retrievals=_edit_source_transaction_workers(
                self.sol_max_concurrent_requests
            ),
            require_live_backends=self.request.mode == "production",
        )
        pools_path = self.output / "beat_candidate_pools.json"
        reusable_pools = None
        if resume and pools_path.is_file():
            try:
                candidate = load_production_candidate_pools(pools_path)
                candidate.validate_context(beats, routing, corpus)
                if (
                    candidate.production_backend_fingerprint
                    == retriever.backend_fingerprint
                ):
                    reusable_pools = candidate
            except (OSError, TypeError, ValueError):
                reusable_pools = None
        production_pools = retriever.build(
            candidates_per_beat=int(candidates_per_beat),
            reusable_pools=reusable_pools,
        )
        production_pools.validate_context(beats, routing, corpus)
        initial_empty_beat_ids = sorted(
            pool.beat_id
            for pool in production_pools.pools
            if not pool.accepted_candidates
        )
        maximum_shortlist_depth = min(
            ranker.config.maximum_shortlist_size
            for ranker in rankers.values()
        )
        bounded_empty_pool_recovery: dict[str, Any] = {
            "policy_version": "targeted-empty-pool-shortlist-recovery-v1",
            "attempted": False,
            "attempted_beat_ids": [],
            "initial_candidate_depth": int(candidates_per_beat),
            "recovery_candidate_depth": None,
            "bounded_pass_limit": 1,
            "same_analyzed_sources_only": True,
            "new_material_downloaded": False,
            "gate_relaxation": False,
            "initial_empty_beat_ids": initial_empty_beat_ids,
            "recovered_beat_ids": [],
            "unrecovered_beat_ids": initial_empty_beat_ids,
        }
        if (
            initial_empty_beat_ids
            and int(candidates_per_beat) < maximum_shortlist_depth
        ):
            history_root = (
                self.output
                / "candidate_preflight_history"
                / production_pools.fingerprint[:16]
            )
            history_pool_path = history_root / "beat_candidate_pools.json"
            if history_pool_path.is_file():
                archived_pools = load_production_candidate_pools(
                    history_pool_path
                )
                if archived_pools.to_dict() != production_pools.to_dict():
                    raise ValueError(
                        "candidate preflight history fingerprint collision"
                    )
            else:
                write_production_candidate_pools(
                    history_pool_path, production_pools
                )
            prior_report_path = self.output / "candidate_preflight.json"
            if prior_report_path.is_file():
                prior_report = load_json(prior_report_path)
                if (
                    isinstance(prior_report, Mapping)
                    and prior_report.get("candidate_pool_fingerprint")
                    == production_pools.fingerprint
                ):
                    history_report_path = (
                        history_root / "candidate_preflight.json"
                    )
                    if history_report_path.is_file():
                        if load_json(history_report_path) != prior_report:
                            raise ValueError(
                                "candidate preflight report history collision"
                            )
                    else:
                        write_json_atomic(history_report_path, prior_report)
            production_pools = retriever.build(
                candidates_per_beat=maximum_shortlist_depth,
                reusable_pools=production_pools,
                refresh_beat_ids=set(initial_empty_beat_ids),
            )
            production_pools.validate_context(beats, routing, corpus)
            final_empty_ids = sorted(
                pool.beat_id
                for pool in production_pools.pools
                if not pool.accepted_candidates
            )
            bounded_empty_pool_recovery.update(
                {
                    "attempted": True,
                    "attempted_beat_ids": initial_empty_beat_ids,
                    "recovery_candidate_depth": maximum_shortlist_depth,
                    "recovered_beat_ids": sorted(
                        set(initial_empty_beat_ids) - set(final_empty_ids)
                    ),
                    "unrecovered_beat_ids": sorted(
                        set(initial_empty_beat_ids) & set(final_empty_ids)
                    ),
                }
            )
        bounded_empty_pool_recovery["fingerprint"] = fingerprint(
            bounded_empty_pool_recovery
        )
        write_json_atomic(
            self.output / "candidate_preflight_empty_pool_recovery.json",
            bounded_empty_pool_recovery,
        )
        write_production_candidate_pools(pools_path, production_pools)
        _, alias_method = materialize_production_candidate_pools_alias(
            pools_path,
            self.output / "production_candidate_pools.json",
        )

        beats_by_id = {beat.beat_id: beat for beat in beats.beats}

        def summarize_candidate_pools(
            current_pools: Any,
        ) -> tuple[list[dict[str, Any]], list[str]]:
            rows: list[dict[str, Any]] = []
            empty_ids: list[str] = []
            for pool in current_pools.pools:
                reason_counts: dict[str, int] = {}
                for candidate in pool.rejected_candidates:
                    for reason in candidate.rejection_reasons:
                        reason_counts[str(reason)] = (
                            reason_counts.get(str(reason), 0) + 1
                        )
                if not pool.accepted_candidates:
                    empty_ids.append(pool.beat_id)
                beat = beats_by_id[pool.beat_id]
                rows.append(
                    {
                        "visual_beat_id": pool.beat_id,
                        "narration_unit_id": beat.narration_unit_id,
                        "visual_obligation_id": beat.visual_obligation_id,
                        "accepted_candidate_count": len(
                            pool.accepted_candidates
                        ),
                        "rejected_candidate_count": len(
                            pool.rejected_candidates
                        ),
                        "rejection_reason_counts": {
                            key: reason_counts[key]
                            for key in sorted(reason_counts)
                        },
                    }
                )
            return rows, sorted(empty_ids)

        estimated_duration = float(
            (
                canonical.get("estimated_duration_seconds")
                if canonical is not None
                else None
            )
            or self.request.target_duration
        )
        narration_fingerprint = (
            str(canonical.get("full_text_sha256"))
            if canonical is not None
            else canonical_text_sha256(script.full_text)
        )

        def attempt_preflight_assignment(
            current_pools: Any,
            current_empty_ids: Sequence[str],
        ) -> tuple[Any, dict[str, Any] | None, dict[str, Any] | None]:
            if current_empty_ids:
                return None, None, {
                    "type": "EmptyCandidatePool",
                    "message": (
                        "one or more atomic visual beats have no accepted shot"
                    ),
                    "empty_visual_beat_ids": list(current_empty_ids),
                }
            assignment_pools = project_production_pools_for_assignment(
                current_pools,
                beats,
                routing,
                corpus,
            )
            try:
                current_assignment, current_audit = (
                    build_production_assignment_plan(
                    beats,
                    routing,
                    current_pools,
                    assignment_pools,
                    corpus,
                    narration_duration=estimated_duration,
                    narration_fingerprint=narration_fingerprint,
                    policy=assignment_policy,
                    required_source_ids=self.required_source_ids,
                    script_anchor_claims=effective_script_anchor_claims,
                )
                )
                return current_assignment, current_audit, None
            except ProductionAssignmentCapacityError as exc:
                return None, None, {
                    "type": type(exc).__name__,
                    "message": str(exc),
                    "capacity_report": exc.capacity_report,
                }
            except RequiredSourceUnassignableError as exc:
                return None, None, {
                    "type": type(exc).__name__,
                    "message": str(exc),
                    "required_source_report": exc.required_source_report,
                }

        rejection_rows, empty_beat_ids = summarize_candidate_pools(
            production_pools
        )
        assignment, assignment_audit, solver_failure = (
            attempt_preflight_assignment(production_pools, empty_beat_ids)
        )
        capacity_report = (
            solver_failure.get("capacity_report")
            if isinstance(solver_failure, Mapping)
            and solver_failure.get("type")
            == "ProductionAssignmentCapacityError"
            else None
        )
        initial_capacity_ids = sorted(
            str(value)
            for value in (
                capacity_report.get("infeasible_beat_ids", ())
                if isinstance(capacity_report, Mapping)
                else ()
            )
        )
        pool_by_id = {
            pool.beat_id: pool for pool in production_pools.pools
        }
        refreshable_capacity_ids = [
            beat_id
            for beat_id in initial_capacity_ids
            if beat_id in pool_by_id
            and pool_by_id[beat_id].requested_candidate_count
            < maximum_shortlist_depth
        ]
        bounded_capacity_recovery: dict[str, Any] = {
            "policy_version": "targeted-capacity-shortfall-recovery-v1",
            "attempted": False,
            "attempted_beat_ids": [],
            "initial_infeasible_beat_ids": initial_capacity_ids,
            "recovery_candidate_depth": None,
            "bounded_pass_limit": 1,
            "same_analyzed_sources_only": True,
            "new_material_downloaded": False,
            "gate_relaxation": False,
            "initial_solver_failure_fingerprint": (
                fingerprint(solver_failure)
                if solver_failure is not None
                else None
            ),
            "recovered_beat_ids": [],
            "unrecovered_beat_ids": initial_capacity_ids,
        }
        if refreshable_capacity_ids:
            history_root = (
                self.output
                / "candidate_preflight_history"
                / production_pools.fingerprint[:16]
            )
            history_pool_path = history_root / "beat_candidate_pools.json"
            if history_pool_path.is_file():
                if (
                    load_production_candidate_pools(
                        history_pool_path
                    ).to_dict()
                    != production_pools.to_dict()
                ):
                    raise ValueError(
                        "candidate capacity history fingerprint collision"
                    )
            else:
                write_production_candidate_pools(
                    history_pool_path, production_pools
                )
            production_pools = retriever.build(
                candidates_per_beat=maximum_shortlist_depth,
                reusable_pools=production_pools,
                refresh_beat_ids=set(refreshable_capacity_ids),
            )
            production_pools.validate_context(beats, routing, corpus)
            write_production_candidate_pools(pools_path, production_pools)
            _, alias_method = materialize_production_candidate_pools_alias(
                pools_path,
                self.output / "production_candidate_pools.json",
            )
            rejection_rows, empty_beat_ids = summarize_candidate_pools(
                production_pools
            )
            assignment, assignment_audit, solver_failure = (
                attempt_preflight_assignment(
                    production_pools, empty_beat_ids
                )
            )
            final_capacity_report = (
                solver_failure.get("capacity_report")
                if isinstance(solver_failure, Mapping)
                and solver_failure.get("type")
                == "ProductionAssignmentCapacityError"
                else None
            )
            final_capacity_ids = sorted(
                str(value)
                for value in (
                    final_capacity_report.get("infeasible_beat_ids", ())
                    if isinstance(final_capacity_report, Mapping)
                    else ()
                )
            )
            bounded_capacity_recovery.update(
                {
                    "attempted": True,
                    "attempted_beat_ids": refreshable_capacity_ids,
                    "recovery_candidate_depth": maximum_shortlist_depth,
                    "recovered_beat_ids": sorted(
                        set(initial_capacity_ids) - set(final_capacity_ids)
                    ),
                    "unrecovered_beat_ids": sorted(
                        set(initial_capacity_ids) & set(final_capacity_ids)
                    ),
                }
            )
        bounded_capacity_recovery["fingerprint"] = fingerprint(
            bounded_capacity_recovery
        )
        write_json_atomic(
            self.output / "candidate_preflight_capacity_recovery.json",
            bounded_capacity_recovery,
        )
        if assignment is not None and assignment_audit is not None:
            write_json_atomic(
                self.output / "candidate_preflight_assignment.json",
                assignment.to_dict(),
            )
            assignment_audit["fingerprint"] = fingerprint(assignment_audit)
            write_json_atomic(
                self.output / "candidate_preflight_assignment_audit.json",
                assignment_audit,
            )

        report: dict[str, Any] = {
            "schema_version": "1.0.0",
            "policy_version": "atomic-candidate-preflight-v1",
            "project_id": self.request.project_id,
            "request_fingerprint": self.request.fingerprint,
            "corpus_fingerprint": corpus.fingerprint,
            "canonical_narration_id": (
                canonical.get("narration_id") if canonical is not None else None
            ),
            "canonical_full_text_sha256": narration_fingerprint,
            "estimated_narration_duration": estimated_duration,
            "measured_tts_used": False,
            "final_assignment_revalidation_required": True,
            "parent_narration_unit_count": len(parent_beats.beats),
            "atomic_visual_beat_count": len(beats.beats),
            "candidate_depth": int(candidates_per_beat),
            "bounded_empty_pool_recovery": bounded_empty_pool_recovery,
            "bounded_capacity_recovery": bounded_capacity_recovery,
            "candidate_pool_fingerprint": production_pools.fingerprint,
            "candidate_pool_alias_method": alias_method,
            "accepted_candidate_count": sum(
                len(value.accepted_candidates) for value in production_pools.pools
            ),
            "rejected_candidate_count": sum(
                len(value.rejected_candidates) for value in production_pools.pools
            ),
            "empty_visual_beat_ids": sorted(empty_beat_ids),
            "beat_results": rejection_rows,
            "solver_gate_passed": assignment is not None,
            "solver_failure": solver_failure,
            "unique_qualified_shot_required": (
                assignment_policy.unique_qualified_shot_required
            ),
            "evidence_thresholds_changed": False,
            "production_metadiscourse_beat_count": 0,
            "new_material_downloaded": False,
            "source_ids": [value.source_id for value in corpus.registry.sources],
            "gate_passed": not empty_beat_ids and assignment is not None,
        }
        report["fingerprint"] = fingerprint(report)
        write_json_atomic(self.output / "candidate_preflight.json", report)
        _aggregate_semantic_backend_audits(
            rankers,
            router_sink=(
                self.providers.production_backends.semantic_router_backend
                or self.providers.production_backends.semantic_ranker_backend
            ),
            llm_sink=self.providers.production_backends.semantic_ranker_backend,
            vlm_sink=self.providers.production_backends.semantic_vlm_backend,
        )
        self._stage_done(
            "candidate_preflight",
            {
                "candidate_pool_fingerprint": production_pools.fingerprint,
                "empty_visual_beat_ids": sorted(empty_beat_ids),
                "solver_gate_passed": assignment is not None,
                "gate_passed": report["gate_passed"],
            },
        )
        return report

    def edit(self, *, resume: bool = True) -> dict[str, Any]:
        self.providers.require_stage(self.request.mode, "edit")
        self._validate_production_spoken_clock()
        self._stage_started("edit")
        assignment_policy = _autonomous_assignment_policy()
        corpus = self._load_corpus()
        if self.request.material_feedback_policy == "adaptive":
            canonical_script = load_autonomous_artifact(
                self.output / "unified_script.json", UnifiedScript
            )
            canonical_beats = NarrativeBeatDocument.from_dict(
                load_json(self.output / "narrative_beats.json")
            )
            self._load_validated_canonical_narration(
                script=canonical_script,
                beats=canonical_beats,
            )
        rankers = self._build_semantic_candidate_rankers(corpus)
        if resume and self._edit_outputs_reusable(corpus, rankers):
            pools = load_production_candidate_pools(self.output / "beat_candidate_pools.json")
            result = inspect_real_multi_source_project(self.output)
            result.update(
                {
                    "production_candidate_pool_fingerprint": pools.fingerprint,
                    "resume_reused": True,
                }
            )
            self._stage_done(
                "edit",
                {
                    "candidate_pool_fingerprint": pools.fingerprint,
                    "assignment_path": "multi_source_assignment.json",
                    "timeline_path": "multi_source_timeline.json",
                    "resume_reused": True,
                },
            )
            return result
        attempts: list[dict[str, Any]] = []
        last_error: Exception | None = None
        depth = 10
        candidate_attempt = 1
        edit_beats, _ = self._load_edit_visual_contract()
        candidate_attempt_limit = _candidate_assignment_attempt_limit(
            len(edit_beats.beats)
        )
        semantic_cache_entries = _semantic_cache_entry_count(self.output)
        (
            transient_failures,
            transient_retry_attempts,
            circuit_retry_after_seconds,
        ) = _recent_transient_retry_state(
            self._repair_history,
            current_cache_entries=semantic_cache_entries,
        )
        if (
            transient_failures >= MAX_TRANSIENT_PROVIDER_RETRIES
            or transient_retry_attempts >= MAX_TOTAL_TRANSIENT_PROVIDER_RETRIES
        ):
            raise RuntimeError(
                "transient provider circuit open after bounded retries; "
                f"retry after approximately {math.ceil(circuit_retry_after_seconds)}s "
                "or after semantic cache progress"
            )
        refresh_beat_ids: set[str] | None = None
        if resume:
            resumed_refresh_ids = _resume_candidate_refresh_beat_ids(
                self._repair_history
            )
            if resumed_refresh_ids:
                current_beat_ids = {
                    beat.beat_id for beat in edit_beats.beats
                }
                refresh_beat_ids = resumed_refresh_ids & current_beat_ids
                if not refresh_beat_ids:
                    refresh_beat_ids = None
            if refresh_beat_ids and (
                self.output / "beat_candidate_pools.json"
            ).is_file():
                try:
                    current_beats, current_routing = (
                        self._load_edit_visual_contract()
                    )
                    prior_pools = load_production_candidate_pools(
                        self.output / "beat_candidate_pools.json"
                    )
                    prior_pools.validate_context(
                        current_beats, current_routing, corpus
                    )
                    spec = load_real_project_spec(self.spec_path)
                    current_retriever = ProductionMultiSourceCandidateRetriever(
                        corpus,
                        current_beats,
                        current_routing,
                        rankers=rankers,
                        source_display_names={
                            value.source_id: value.display_name
                            for value in spec.sources
                        },
                        user_instruction=(
                            "Produce an evidence-grounded documentary edit for: "
                            + spec.title
                        ),
                        max_concurrent_source_retrievals=(
                            _edit_source_transaction_workers(
                                self.sol_max_concurrent_requests
                            )
                        ),
                        require_live_backends=self.request.mode == "production",
                    )
                    if (
                        prior_pools.production_backend_fingerprint
                        == current_retriever.backend_fingerprint
                    ):
                        prior_by_id = {
                            value.beat_id: value for value in prior_pools.pools
                        }
                        original_refresh_ids = set(refresh_beat_ids)
                        refresh_beat_ids = {
                            beat_id
                            for beat_id in refresh_beat_ids
                            if beat_id not in prior_by_id
                            or int(
                                prior_by_id[beat_id].requested_candidate_count
                            )
                            < 20
                        }
                        if refresh_beat_ids:
                            prior_depths = [
                                int(prior_by_id[beat_id].requested_candidate_count)
                                for beat_id in refresh_beat_ids
                                if beat_id in prior_by_id
                            ]
                            depth = (
                                20
                                if any(
                                    beat_id in prior_by_id
                                    and int(
                                        prior_by_id[
                                            beat_id
                                        ].requested_candidate_count
                                    )
                                    >= 20
                                    for beat_id in original_refresh_ids
                                )
                                else min(20, max([depth, *prior_depths]) + 5)
                            )
                        else:
                            refresh_beat_ids = None
                except (KeyError, OSError, TypeError, ValueError):
                    # Fail closed: an unprovable pool identity keeps the
                    # explicit refresh request rather than reusing stale data.
                    pass
        attempt = 0
        while candidate_attempt <= candidate_attempt_limit:
            attempt += 1
            try:
                result = build_real_multi_source_project(
                    self.spec_path,
                    self.output,
                    rankers=rankers,
                    ffprobe_path=self.ffprobe,
                    candidates_per_beat=depth,
                    refresh_beat_ids=refresh_beat_ids,
                    allow_unaffected_backend_migration=(
                        resume and refresh_beat_ids is not None
                    ),
                    assignment_policy=assignment_policy,
                    require_live_backends=self.request.mode == "production",
                    required_source_ids=self.required_source_ids,
                )
                pools = load_production_candidate_pools(self.output / "beat_candidate_pools.json")
                _, alias_method = materialize_production_candidate_pools_alias(
                    self.output / "beat_candidate_pools.json",
                    self.output / "production_candidate_pools.json",
                )
                attempts.append(
                    {
                        "stage": "edit",
                        "attempt": attempt,
                        "candidate_attempt": candidate_attempt,
                        "transient_failures": transient_failures,
                        "transient_retry_attempts": transient_retry_attempts,
                        "candidate_depth": depth,
                        "refresh_beat_ids": sorted(refresh_beat_ids or ()),
                        "action": "production retrieval and deterministic assignment",
                        "gate_relaxation": False,
                        "success": True,
                        "candidate_pool_fingerprint": pools.fingerprint,
                        "candidate_pool_alias_method": alias_method,
                        "recorded_at": _utc_timestamp(),
                    }
                )
                self._write_repair_history("edit", (attempts[-1],))
                self._stage_done(
                    "edit",
                    {
                        "candidate_pool_fingerprint": pools.fingerprint,
                        "assignment_path": "multi_source_assignment.json",
                        "timeline_path": "multi_source_timeline.json",
                        "attempts": attempt,
                    },
                )
                _aggregate_semantic_backend_audits(
                    rankers,
                    router_sink=(
                        self.providers.production_backends.semantic_router_backend
                        or self.providers.production_backends.semantic_ranker_backend
                    ),
                    llm_sink=self.providers.production_backends.semantic_ranker_backend,
                    vlm_sink=self.providers.production_backends.semantic_vlm_backend,
                )
                return result
            except Exception as exc:
                last_error = exc
                retryable = _retryable_candidate_shortage(exc)
                transient_provider_failure = _retryable_transient_provider_failure(exc)
                current_cache_entries = _semantic_cache_entry_count(self.output)
                semantic_progress = current_cache_entries > semantic_cache_entries
                semantic_cache_entries = current_cache_entries
                if transient_provider_failure:
                    transient_retry_attempts += 1
                    transient_failures = _next_transient_failure_streak(
                        transient_failures,
                        semantic_progress=semantic_progress,
                    )
                transient_budget_exhausted = (
                    transient_provider_failure
                    and (
                        transient_failures >= MAX_TRANSIENT_PROVIDER_RETRIES
                        or transient_retry_attempts >= MAX_TOTAL_TRANSIENT_PROVIDER_RETRIES
                    )
                )
                shortage_beat_ids = (
                    _candidate_shortage_beat_ids(exc) if retryable else set()
                )
                edit_capacity_report = _attached_capacity_report(exc)
                global_contention = _is_global_assignment_contention_report(
                    edit_capacity_report
                )
                proven_global_contention = (
                    _is_proven_global_assignment_conflict_report(
                        edit_capacity_report
                    )
                )
                if retryable and not shortage_beat_ids:
                    shortage_beat_ids = _insufficient_candidate_pool_beat_ids(
                        self.output
                    )
                (
                    targeted_candidate_retry,
                    next_depth,
                    material_feedback_handoff,
                ) = _coordinate_candidate_and_material_repair(
                    self.output,
                    shortage_beat_ids,
                    current_depth=depth,
                    retryable=retryable,
                    adaptive_material_feedback=(
                        self.request.material_feedback_policy == "adaptive"
                    ),
                    capacity_error=isinstance(
                        exc, ProductionAssignmentCapacityError
                    ),
                    global_contention=global_contention,
                    global_contention_material_repair_authorized=(
                        proven_global_contention
                    ),
                )
                deepenable_beat_ids = _candidate_pool_beat_ids_below_ceiling(
                    self.output, shortage_beat_ids
                )
                retry_delay_seconds = (
                    min(
                        MAX_TRANSIENT_PROVIDER_RETRY_DELAY_SECONDS,
                        TRANSIENT_PROVIDER_RETRY_DELAY_SECONDS
                        * (2 ** max(0, transient_failures - 1)),
                    )
                    if transient_provider_failure and not transient_budget_exhausted
                    else 0.0
                )
                attempts.append(
                    {
                        "stage": "edit",
                        "attempt": attempt,
                        "candidate_attempt": candidate_attempt,
                        "transient_failures": transient_failures,
                        "transient_retry_attempts": transient_retry_attempts,
                        "semantic_cache_entries": semantic_cache_entries,
                        "semantic_progress_since_previous_failure": semantic_progress,
                        "candidate_depth": depth,
                        "refresh_beat_ids": sorted(shortage_beat_ids),
                        "action": (
                            "open transient provider circuit"
                            if transient_budget_exhausted
                            else "retry transient provider failure using completed caches"
                            if transient_provider_failure
                            else "hand off evidence gap to material feedback"
                            if material_feedback_handoff
                            else "increase candidate depth only for insufficient beats"
                            if targeted_candidate_retry and next_depth is not None
                            else (
                                "attempt identity-compatible analyzed route recovery "
                                "for global source-interval contention"
                            )
                            if global_contention
                            else "stop because insufficient beat scope is unknown"
                            if retryable and not shortage_beat_ids
                            else "stop because insufficient beats already reached maximum depth"
                            if targeted_candidate_retry
                            else "stop on non-repairable failure"
                        ),
                        "gate_relaxation": False,
                        "failure_class": (
                            "global_source_interval_contention"
                            if global_contention
                            else "candidate_evidence_shortage"
                            if retryable
                            else "non_repairable"
                        ),
                        "success": False,
                        "retry_delay_seconds": retry_delay_seconds,
                        "error": f"{type(exc).__name__}: {exc}",
                        "recorded_at": _utc_timestamp(),
                    }
                )
                # Persist before any retry sleep.  A killed process must not make
                # the next resume forget requests that were already sent.
                self._write_repair_history("edit", (attempts[-1],))
                if transient_provider_failure and not transient_budget_exhausted:
                    time.sleep(retry_delay_seconds)
                    continue
                timing_rebalanced_ids: set[str] = set()
                if (
                    isinstance(exc, ProductionAssignmentCapacityError)
                    and retryable
                    and shortage_beat_ids
                    and next_depth is None
                    and not global_contention
                ):
                    timing_rebalanced_ids = (
                        _apply_bounded_visual_timing_capacity_rebalance(
                            self.output,
                            exc.capacity_report,
                            minimum_clip_duration=(
                                assignment_policy.minimum_clip_duration
                            ),
                        )
                    )
                if timing_rebalanced_ids:
                    timing_row = {
                        "stage": "edit",
                        "attempt": attempt,
                        "candidate_attempt": candidate_attempt,
                        "candidate_depth": depth,
                        "refresh_beat_ids": [],
                        "rebalanced_beat_ids": sorted(
                            timing_rebalanced_ids
                        ),
                        "action": (
                            "rebalance a tiny atomic visual boundary within its "
                            "measured narration unit and retry deterministic assignment"
                        ),
                        "gate_relaxation": False,
                        "narration_changed": False,
                        "tts_reused": True,
                        "success": True,
                        "recorded_at": _utc_timestamp(),
                    }
                    attempts.append(timing_row)
                    self._write_repair_history("edit", (timing_row,))
                    transient_failures = 0
                    refresh_beat_ids = None
                    continue
                route_recovery_ids: set[str] = set()
                if (
                    isinstance(exc, ProductionAssignmentCapacityError)
                    and retryable
                    and shortage_beat_ids
                    and next_depth is None
                ):
                    # Exhaust every already-analyzed, identity-compatible route
                    # before authorizing an external material request.  The
                    # widened route still goes through a fresh target-beat
                    # semantic/VLM retrieval pass; no candidate or acceptance
                    # threshold is inherited from the validating neighbor beat.
                    route_recovery_ids = _apply_existing_analyzed_route_recovery(
                        self.output,
                        corpus,
                        shortage_beat_ids,
                        capacity_report=exc.capacity_report,
                    )
                    if not route_recovery_ids and not global_contention:
                        # Supplemental download bindings can outlive a later
                        # beat split/merge.  For global contention, fail closed
                        # on the current chapter/subject/analysis identities
                        # above instead of inheriting a historical beat id.
                        route_recovery_ids = _apply_supplemental_route_recovery(
                            self.output,
                            corpus,
                            shortage_beat_ids,
                            capacity_report=exc.capacity_report,
                        )
                if route_recovery_ids:
                    recovery_row = {
                        "stage": "edit",
                        "attempt": attempt,
                        "candidate_attempt": candidate_attempt,
                        "candidate_depth": depth,
                        "refresh_beat_ids": sorted(route_recovery_ids),
                        "action": (
                            "expand exhausted routes to strictly validated analyzed sources "
                            "and rerun shot-level semantic/VLM gates"
                        ),
                        "gate_relaxation": False,
                        "success": True,
                        "recorded_at": _utc_timestamp(),
                    }
                    attempts.append(recovery_row)
                    self._write_repair_history("edit", (recovery_row,))
                    # Route recovery happens only after the original 10/15/20
                    # depth ladder is exhausted. Re-run the newly added sources
                    # once at the same ceiling; replaying shallower depths adds
                    # latency without creating a different evidence contract.
                    candidate_attempt = candidate_attempt_limit
                    transient_failures = 0
                    refresh_beat_ids = route_recovery_ids
                    depth = 20
                    semantic_cache_entries = _semantic_cache_entry_count(self.output)
                    continue
                if (
                    not targeted_candidate_retry
                    or next_depth is None
                    or candidate_attempt >= candidate_attempt_limit
                ):
                    break
                candidate_attempt += 1
                transient_failures = 0
                refresh_beat_ids = deepenable_beat_ids
                depth = next_depth
        _aggregate_semantic_backend_audits(
            rankers,
            router_sink=(
                self.providers.production_backends.semantic_router_backend
                or self.providers.production_backends.semantic_ranker_backend
            ),
            llm_sink=self.providers.production_backends.semantic_ranker_backend,
            vlm_sink=self.providers.production_backends.semantic_vlm_backend,
        )
        raise RuntimeError(f"autonomous edit failed after bounded repair: {last_error}") from last_error

    def render(self, *, resume: bool = True) -> dict[str, Any]:
        self._validate_production_spoken_clock()
        # ``render_real_multi_source_project`` is also a controlled/historical
        # entry point, so it deliberately honors a persisted legacy policy that
        # allows disjoint reuse of one qualified shot.  The autonomous path has
        # a stricter current contract: a render-only invocation must not fall
        # through from a rejected reuse check and re-render that legacy edit.
        # Require the current edit checkpoint before recording any render-stage
        # mutation; callers with an old checkpoint must rebuild it via edit or
        # the normal full resume first.
        try:
            render_state = load_json(
                self.output / "real_production_build_state.json"
            )
            render_policy = validate_real_production_build_state_policy(
                render_state,
                expected_visual_profile=DEFAULT_PRODUCTION_VISUAL_PROFILE,
                expected_unique_qualified_shot_required=(
                    AUTONOMOUS_UNIQUE_QUALIFIED_SHOT_REQUIRED
                ),
            )
            validate_unique_qualified_shot_assignment(
                load_multi_source_assignment_plan(
                    self.output / "multi_source_assignment.json"
                ),
                render_policy,
                phase="autonomous_render",
            )
        except (OSError, TypeError, ValueError) as exc:
            raise ValueError(
                "autonomous render requires a current strict unique-qualified-"
                "shot edit checkpoint; run edit or resume before render"
            ) from exc
        render_provider = self.providers.render_provider
        if (
            self.request.mode == "production"
            and str(render_provider.identity().get("model") or "") != "gpt-6-astra"
        ):
            raise RuntimeError("production render requires the Astra planning backend")
        self._stage_started("render")
        section_transition_plan = self._load_or_create_section_transition_plan(
            resume=resume
        )
        background_music_plan = self._load_or_create_background_music_plan(
            resume=resume
        )
        if resume and self._render_outputs_reusable():
            result = inspect_real_multi_source_project(self.output)
            self._stage_done("render", {"resume_reused": True, **result})
            gates = {
                "planning": True,
                "technical": bool(result["technical_gate_passed"]),
                "semantic": bool(result["semantic_gate_passed"]),
                "agent": True,
            }
            self._checkpoint("completed", status="completed", gate_summary=gates)
            return {**result, "agent_gate_passed": True, "resume_reused": True}
        if resume and self._render_media_outputs_reusable():
            # A request-level critic contract may be repaired independently of
            # immutable media, technical QC, and semantic QC.  Rebuild only the
            # two tiny agent wrappers; never invoke FFmpeg for this path.
            result = inspect_real_multi_source_project(self.output)
            critic = build_agent_critic(
                self.request,
                self.output,
                required_source_ids=self.required_source_ids,
            )
            write_json_atomic(self.output / "agent_critic.json", critic)
            final_wrapper = {
                "schema_version": "1.0.0",
                "project_id": self.request.project_id,
                "mode": self.request.mode,
                "fixture": self.request.mode == "fixture",
                "request_fingerprint": self.request.fingerprint,
                "final_media_path": "media_production/final.mp4",
                "final_media_sha256": sha256_file(
                    self.output / "media_production" / "final.mp4"
                ),
                "agent_critic_fingerprint": critic["fingerprint"],
            }
            final_wrapper["fingerprint"] = fingerprint(final_wrapper)
            write_json_atomic(
                self.output / "agent_final_artifact.json",
                final_wrapper,
            )
            gates = {
                "planning": True,
                "technical": bool(result["technical_gate_passed"]),
                "semantic": bool(result["semantic_gate_passed"]),
                "agent": bool(critic["gate_passed"]),
            }
            self._stage_done(
                "render",
                {
                    "resume_reused": True,
                    "media_reused": True,
                    "critic_rebuilt": True,
                    **gates,
                },
            )
            status = "completed" if all(gates.values()) else "failed"
            self._checkpoint(
                "completed" if status == "completed" else "render",
                status=status,
                gate_summary=gates,
            )
            return {
                **result,
                "agent_gate_passed": critic["gate_passed"],
                "agent_final_artifact": str(
                    self.output / "agent_final_artifact.json"
                ),
                "resume_reused": True,
                "media_reused": True,
                "critic_rebuilt": True,
            }
        for transition_attempt in range(1, 4):
            try:
                result = render_real_multi_source_project(
                    self.spec_path,
                    self.output,
                    ffmpeg_path=self.ffmpeg,
                    ffprobe_path=self.ffprobe,
                    render_config=self.render_config,
                    allow_drawtext_fallback=self.allow_drawtext_fallback,
                    required_source_ids=self.required_source_ids,
                    section_transition_plan=section_transition_plan,
                    background_music_plan=background_music_plan,
                    foley_enabled=self.foley_enabled,
                    foley_planning_provider=render_provider,
                    foley_instruction=self.request.instruction,
                    foley_language=self.request.language,
                    foley_style=self.request.style,
                    slow_motion_enabled=self.slow_motion_enabled,
                    slow_motion_planning_provider=render_provider,
                    slow_motion_instruction=self.request.instruction,
                    slow_motion_language=self.request.language,
                    slow_motion_style=self.request.style,
                )
                break
            except SectionTransitionResolutionError as exc:
                if section_transition_plan is None or transition_attempt >= 3:
                    raise
                rejected_selection = section_transition_plan.get("selection")
                section_transition_plan = (
                    self._load_or_create_section_transition_plan(
                        resume=False,
                        force_regenerate=True,
                        validation_feedback=(
                            "final_timeline_validation_failed: " + str(exc),
                        ),
                        previous_rejected_selection=(
                            rejected_selection
                            if isinstance(rejected_selection, Mapping)
                            else None
                        ),
                    )
                )
        critic = build_agent_critic(
            self.request,
            self.output,
            required_source_ids=self.required_source_ids,
        )
        write_json_atomic(self.output / "agent_critic.json", critic)
        final_wrapper = {
            "schema_version": "1.0.0",
            "project_id": self.request.project_id,
            "mode": self.request.mode,
            "fixture": self.request.mode == "fixture",
            "request_fingerprint": self.request.fingerprint,
            "final_media_path": "media_production/final.mp4",
            "final_media_sha256": sha256_file(self.output / "media_production" / "final.mp4"),
            "agent_critic_fingerprint": critic["fingerprint"],
        }
        final_wrapper["fingerprint"] = fingerprint(final_wrapper)
        write_json_atomic(self.output / "agent_final_artifact.json", final_wrapper)
        gates = {
            "planning": True,
            "technical": bool(result["technical_gate_passed"]),
            "semantic": bool(result["semantic_gate_passed"]),
            "agent": bool(critic["gate_passed"]),
        }
        self._stage_done("render", {"resume_reused": False, **gates})
        status = "completed" if all(gates.values()) else "failed"
        self._checkpoint("completed" if status == "completed" else "render", status=status, gate_summary=gates)
        return {**result, "agent_gate_passed": critic["gate_passed"], "agent_final_artifact": str(self.output / "agent_final_artifact.json")}

    def _load_or_create_section_transition_plan(
        self,
        *,
        resume: bool,
        force_regenerate: bool = False,
        validation_feedback: Sequence[str] = (),
        previous_rejected_selection: Mapping[str, Any] | None = None,
    ) -> dict[str, Any] | None:
        """Run the optional Astra title-card adapter only at render time."""

        if not self.chapter_transition_cards_enabled:
            return None
        story = load_autonomous_artifact(
            self.output / "global_story_plan.json", GlobalStoryPlan
        )
        script = load_autonomous_artifact(
            self.output / "unified_script.json", UnifiedScript
        )
        beats = NarrativeBeatDocument.from_dict(
            load_json(self.output / "narrative_beats.json")
        )
        visual_beats = NarrativeBeatDocument.from_dict(
            load_json(self.output / "visual_beats.json")
        )
        beat_rows = [value.to_dict() for value in beats.beats]
        visual_beat_rows = [value.to_dict() for value in visual_beats.beats]
        provider_identity = dict(self.providers.render_provider.identity())
        input_fingerprint = fingerprint(
            {
                "policy_version": SECTION_TRANSITION_CARDS_POLICY_VERSION,
                "request_fingerprint": self.request.fingerprint,
                "story_plan_fingerprint": story.fingerprint,
                "script_fingerprint": script.fingerprint,
                "beats_fingerprint": narrative_beats_fingerprint(beats),
                "visual_beats_fingerprint": narrative_beats_fingerprint(visual_beats),
                "planning_provider_identity": provider_identity,
                "language": self.request.language,
                "style": self.request.style,
            }
        )
        path = self.output / "section_transition_cards.json"

        def validate_selection(selection: Any) -> dict[str, Any]:
            if not isinstance(selection, Mapping):
                raise ValueError("Astra section transition selection must be an object")
            result = dict(selection)
            beat_ids = [value.beat_id for value in beats.beats]
            eligible_parent_ids = set(beat_ids)
            eligible_visual_ids = [
                value.beat_id
                for value in visual_beats.beats
                if value.narration_unit_id in eligible_parent_ids
            ]
            Draft202012Validator(
                section_transition_cards_response_schema(
                    beat_ids,
                    eligible_visual_ids,
                )
            ).validate(result)
            selected = [
                str(value["incoming_beat_id"])
                for value in result["transitions"]
            ]
            if len(selected) != len(set(selected)):
                raise ValueError("section transition beat IDs must be unique")
            validate_section_transition_visual_bindings(
                result["transitions"],
                visual_beat_rows,
            )
            order = {beat_id: index for index, beat_id in enumerate(beat_ids)}
            if selected != sorted(selected, key=order.__getitem__):
                raise ValueError("section transitions must follow narration order")
            return result

        if resume and not force_regenerate and path.is_file():
            try:
                existing = load_json(path)
                if (
                    isinstance(existing, Mapping)
                    and existing.get("input_fingerprint") == input_fingerprint
                    and existing.get("fingerprint")
                    == fingerprint(
                        {
                            key: value
                            for key, value in existing.items()
                            if key != "fingerprint"
                        }
                    )
                ):
                    validate_selection(existing.get("selection"))
                    return dict(existing)
            except (OSError, TypeError, ValueError, ValidationError):
                pass

        selector = getattr(
            self.providers.render_provider,
            "select_section_transition_cards",
            None,
        )
        if not callable(selector):
            raise RuntimeError(
                "enabled chapter-transition cards require Astra render direction"
            )
        self.providers.require_stage(self.request.mode, "plan")
        selection = validate_selection(
            selector(
                instruction=self.request.instruction,
                language=self.request.language,
                style=self.request.style,
                story_plan=story.to_dict(),
                beats=beat_rows,
                visual_beats=visual_beat_rows,
                validation_feedback=validation_feedback,
                previous_rejected_plan=previous_rejected_selection,
            )
        )
        artifact: dict[str, Any] = {
            "schema_version": "1.0.0",
            "policy_version": SECTION_TRANSITION_CARDS_POLICY_VERSION,
            "input_fingerprint": input_fingerprint,
            "request_fingerprint": self.request.fingerprint,
            "story_plan_fingerprint": story.fingerprint,
            "script_fingerprint": script.fingerprint,
            "beats_fingerprint": narrative_beats_fingerprint(beats),
            "visual_beats_fingerprint": narrative_beats_fingerprint(visual_beats),
            "planning_provider_identity": provider_identity,
            "selection": selection,
        }
        if validation_feedback:
            artifact["timeline_validation_feedback"] = [
                str(value) for value in validation_feedback
            ]
        artifact["fingerprint"] = fingerprint(artifact)
        write_json_atomic(path, artifact)
        return artifact

    def _load_or_create_background_music_plan(
        self,
        *,
        resume: bool,
    ) -> dict[str, Any] | None:
        """Select and acquire optional BGM without changing editorial stages."""

        if not self.background_music_enabled:
            return None
        story = load_autonomous_artifact(
            self.output / "global_story_plan.json", GlobalStoryPlan
        )
        script = load_autonomous_artifact(
            self.output / "unified_script.json", UnifiedScript
        )
        beats = NarrativeBeatDocument.from_dict(
            load_json(self.output / "narrative_beats.json")
        )
        visual_beats = NarrativeBeatDocument.from_dict(
            load_json(self.output / "visual_beats.json")
        )
        provider_identity = dict(self.providers.render_provider.identity())
        config = self.background_music_acquisition_config
        input_fingerprint = fingerprint(
            {
                "policy_version": BACKGROUND_MUSIC_POLICY_VERSION,
                "request_fingerprint": self.request.fingerprint,
                "story_plan_fingerprint": story.fingerprint,
                "script_fingerprint": script.fingerprint,
                "beats_fingerprint": narrative_beats_fingerprint(beats),
                "visual_beats_fingerprint": narrative_beats_fingerprint(visual_beats),
                "planning_provider_identity": provider_identity,
                "acquisition": {
                    "max_results_per_query": config.max_results_per_query,
                    "min_duration_seconds": config.min_duration_seconds,
                    "max_duration_seconds": config.max_duration_seconds,
                    "max_file_size_bytes": config.max_file_size_bytes,
                    "timeout_seconds": config.timeout_seconds,
                    "max_transfer_seconds": config.max_transfer_seconds,
                },
            }
        )
        plan_path = self.output / "background_music_plan.json"
        if resume and plan_path.is_file():
            try:
                existing = load_json(plan_path)
                asset = existing.get("audio_asset")
                audio_path = (
                    Path(str(asset.get("local_path") or "")).expanduser().resolve()
                    if isinstance(asset, Mapping)
                    else Path()
                )
                if (
                    isinstance(existing, Mapping)
                    and existing.get("input_fingerprint") == input_fingerprint
                    and existing.get("fingerprint")
                    == fingerprint(
                        {key: value for key, value in existing.items() if key != "fingerprint"}
                    )
                    and audio_path.is_file()
                    and isinstance(asset, Mapping)
                    and asset.get("sha256") == sha256_file(audio_path)
                ):
                    return dict(existing)
            except (OSError, TypeError, ValueError):
                pass

        self.providers.require_stage(self.request.mode, "plan")
        direction_path = self.output / "background_music_direction.json"
        direction: dict[str, Any] | None = None
        if resume and direction_path.is_file():
            try:
                cached = load_json(direction_path)
                if (
                    isinstance(cached, Mapping)
                    and cached.get("input_fingerprint") == input_fingerprint
                    and cached.get("fingerprint")
                    == fingerprint(
                        {key: value for key, value in cached.items() if key != "fingerprint"}
                    )
                ):
                    Draft202012Validator(
                        background_music_direction_response_schema()
                    ).validate(cached.get("direction"))
                    direction = dict(cached["direction"])
            except (OSError, TypeError, ValueError, ValidationError):
                direction = None
        selector = getattr(
            self.providers.render_provider,
            "select_background_music_direction",
            None,
        )
        if direction is None:
            if not callable(selector):
                raise RuntimeError("enabled background music requires Astra music direction")
            direction = dict(
                selector(
                    instruction=self.request.instruction,
                    language=self.request.language,
                    style=self.request.style,
                    target_duration=self.request.target_duration,
                    script=script.full_text,
                    story_plan=story.to_dict(),
                    beats=[value.to_dict() for value in beats.beats],
                    visual_beats=[value.to_dict() for value in visual_beats.beats],
                )
            )
            Draft202012Validator(
                background_music_direction_response_schema()
            ).validate(direction)
            direction_artifact = {
                "schema_version": "1.0.0",
                "policy_version": BACKGROUND_MUSIC_POLICY_VERSION,
                "input_fingerprint": input_fingerprint,
                "planning_provider_identity": provider_identity,
                "direction": direction,
            }
            direction_artifact["fingerprint"] = fingerprint(direction_artifact)
            write_json_atomic(direction_path, direction_artifact)

        plan = acquire_youtube_background_music(
            output_root=self.output,
            instruction=self.request.instruction,
            direction=direction,
            planning_provider=self.providers.render_provider,
            provider_identity=provider_identity,
            ffmpeg_path=self.ffmpeg,
            ffprobe_path=self.ffprobe,
            acquisition_config=config,
        )
        plan["input_fingerprint"] = input_fingerprint
        plan["planning_provider_identity"] = provider_identity
        plan["direction_fingerprint"] = fingerprint(direction)
        plan.pop("fingerprint", None)
        plan["fingerprint"] = fingerprint(plan)
        write_json_atomic(plan_path, plan)
        return plan

    def run(self, *, resume: bool = False) -> dict[str, Any]:
        self._begin_completed_run_transaction()
        try:
            from .material_feedback_handoff import install as install_material_handoff
            install_material_handoff(self.output)
            preflight = ["analyze", "plan", "edit"]
            if self.request.overrides["narration_audio"] is None:
                preflight.append("synthesize")
            for stage in preflight:
                self.providers.require_stage(self.request.mode, stage)
            self.analyze(resume=resume)
            if resume:
                self._restore_failed_capacity_baseline_before_synthesis()
                if (self.output / FAILED_RUN_ARCHIVE_DIR).is_dir():
                    self._restore_recent_failed_run_resume(self._load_corpus())
            self.plan(resume=resume)
            self.synthesize(resume=resume)
            completed_cross_stage_repairs = sum(
                row.get("stage") == "cross_stage_planning_repair"
                for row in self._repair_history
            )
            first_edit_attempt = True
            while True:
                try:
                    self.edit(resume=resume and first_edit_attempt)
                    break
                except Exception as exc:
                    first_edit_attempt = False
                    if _retryable_transient_provider_failure(exc):
                        # Candidate pools from a prior completed depth may exist, but
                        # they must not turn a live provider interruption at the next
                        # depth into evidence-capacity replanning. Keep the locked
                        # script untouched and let resume reuse the completed semantic
                        # caches at exactly the same candidate depth.
                        raise
                    attached_capacity_report = _attached_capacity_report(exc)
                    capacity_report = (
                        dict(attached_capacity_report)
                        if isinstance(attached_capacity_report, Mapping)
                        else self._current_evidence_capacity_report()
                    )
                    capacity_failure_beat_ids = _candidate_shortage_beat_ids(exc)
                    global_contention = _is_global_assignment_contention_report(
                        capacity_report
                    )
                    proven_global_contention = (
                        _is_proven_global_assignment_conflict_report(
                            capacity_report
                        )
                    )
                    if (
                        capacity_report is not None
                        and capacity_report["infeasible_beat_ids"]
                        and capacity_failure_beat_ids
                    ):
                        if global_contention and (
                            not proven_global_contention
                            or self.request.material_feedback_policy != "adaptive"
                        ):
                            # This report says enough accepted evidence exists
                            # per beat, but globally disjoint source-time
                            # allocation failed.  Rewriting narration or asking
                            # for media would misclassify an allocator conflict
                            # as an evidence shortage and create redundant work.
                            raise RuntimeError(
                                "global source-interval contention remains after "
                                "bounded candidate deepening; keep script and material "
                                "unchanged and retry/fix global assignment"
                            ) from exc
                        # Material acquisition rounds and post-retrieval planning
                        # revisions are independent budgets.  An adaptation-only
                        # material decision must not consume a YouTube acquisition
                        # round, and an earlier locally rejected patch must not reduce
                        # the capacity planner below its own bounded repair budget.
                        capacity_revision_limit = MAX_EVIDENCE_CAPACITY_REPAIRS
                        # A failed revision has not consumed its material decision: its
                        # model output or local critic may simply have been interrupted
                        # before the revised plan was committed.  Recover that exact
                        # revision (and its original bounded authority) before asking the
                        # material planner for another round.  Otherwise an already-final
                        # material round is replaced by a synthetic "manual resolution"
                        # round and a checkpointed capacity patch becomes unreachable.
                        self._prepare_unfinished_route_preflight_narration_recovery(
                            capacity_report
                        )
                        if self._capacity_revisions:
                            recovery_report = (
                                self._material_feedback_authority_for_failed_capacity_revision()
                            )
                            failed_capacity_report = dict(
                                self._capacity_revisions[-1].get("capacity_report")
                                or capacity_report
                            )
                            # The revised plan and narration may have been committed and
                            # snapshotted just before the process was interrupted while
                            # updating its repair-history row.  Finalize that durable
                            # snapshot before spending another Sol/TTS call or consuming
                            # another bounded material decision.
                            if self._can_finalize_capacity_snapshot_revision():
                                self._finalize_capacity_snapshot_revision()
                                continue
                            if self._can_recover_capacity_local_policy_revision():
                                if (
                                    self.request.material_feedback_policy == "adaptive"
                                    and (
                                        not isinstance(recovery_report, Mapping)
                                        or not _material_feedback_report_uses_current_policy(
                                            recovery_report,
                                            capacity_report_fingerprint=str(
                                                failed_capacity_report["fingerprint"]
                                            ),
                                            material_acquisition_authorized=(
                                                self.material_acquisition_authorized
                                            ),
                                            decision_provider_identity=dict(
                                                self.providers.material_feedback_provider.identity()
                                            ),
                                        )
                                    )
                                ):
                                    recovery_report = self._build_material_feedback_report(
                                        failed_capacity_report
                                    )
                                self._perform_evidence_capacity_replan(
                                    exc,
                                    failed_capacity_report,
                                    recover_failed_revision=True,
                                    recovery_kind="local_policy",
                                    material_feedback_report=recovery_report,
                                )
                                continue
                            if self._can_recover_failed_capacity_revision():
                                self._perform_evidence_capacity_replan(
                                    exc,
                                    failed_capacity_report,
                                    recover_failed_revision=True,
                                    recovery_kind="provider",
                                    material_feedback_report=recovery_report,
                                )
                                continue
                            if self._can_recover_capacity_critic_revision():
                                self._perform_evidence_capacity_replan(
                                    exc,
                                    failed_capacity_report,
                                    recover_failed_revision=True,
                                    recovery_kind="critic",
                                    material_feedback_report=recovery_report,
                                )
                                continue
                        material_report: Mapping[str, Any] | None = None
                        if self._try_edit_example_replacement(capacity_report):
                            continue
                        if self.request.material_feedback_policy == "adaptive":
                            material_report = self._build_material_feedback_report(
                                capacity_report
                            )
                            if material_report["requires_supplement"]:
                                queries = " | ".join(
                                    value["query"]
                                    for value in material_report["supplement_queries"]
                                )
                                raise MaterialSupplementRequired(
                                    "supplemental YouTube footage required before script "
                                    f"adaptation; queries: {queries}",
                                    material_feedback_report=material_report,
                                ) from exc
                            if material_report["manual_resolution_required"]:
                                raise RuntimeError(
                                    "material feedback found no safe acquisition, script, "
                                    "support, or routing repair for the remaining infeasibility"
                                ) from exc
                        completed_capacity_revisions = (
                            _successful_capacity_revision_count(self._capacity_revisions)
                        )
                        if completed_capacity_revisions >= capacity_revision_limit:
                            raise RuntimeError(
                                "evidence-capacity replanning exhausted its independent "
                                f"{capacity_revision_limit}-successful-revision budget: "
                                + ", ".join(capacity_report["infeasible_beat_ids"])
                            ) from exc
                        if (
                            len(self._capacity_revisions)
                            >= MAX_EVIDENCE_CAPACITY_HISTORY_ENTRIES
                        ):
                            raise RuntimeError(
                                "evidence-capacity replanning exhausted its bounded "
                                f"{MAX_EVIDENCE_CAPACITY_HISTORY_ENTRIES}-attempt history: "
                                + ", ".join(capacity_report["infeasible_beat_ids"])
                            ) from exc
                        self._perform_evidence_capacity_replan(
                            exc,
                            capacity_report,
                            material_feedback_report=material_report,
                        )
                        continue
                    feedback = self._planning_repair_feedback(exc)
                    if (
                        completed_cross_stage_repairs >= MAX_CROSS_STAGE_REPAIRS
                        or not feedback
                    ):
                        raise
                    repair_row = {
                        "stage": "cross_stage_planning_repair",
                        "attempt": completed_cross_stage_repairs + 1,
                        "trigger": f"{type(exc).__name__}: {exc}",
                        "feedback": list(feedback),
                        "gate_relaxation": False,
                        "success": False,
                    }
                    repair_history_index = len(self._repair_history)
                    self._write_repair_history(
                        "cross_stage_planning_repair",
                        (repair_row,),
                    )
                    try:
                        self.plan(resume=False, initial_feedback=feedback)
                        self.synthesize(resume=False)
                    except Exception as repair_exc:
                        self._repair_history[repair_history_index]["error"] = (
                            f"{type(repair_exc).__name__}: {repair_exc}"
                        )
                        self._write_repair_history(
                            "cross_stage_planning_repair_result", ()
                        )
                        raise
                    self._repair_history[repair_history_index]["success"] = True
                    self._write_repair_history(
                        "cross_stage_planning_repair_result", ()
                    )
                    completed_cross_stage_repairs += 1
            result = self.render(resume=resume)
            if not result.get("agent_gate_passed", result.get("semantic_gate_passed", False)):
                raise RuntimeError("autonomous Agent QC gate failed; artifacts retained for audit")
            self._commit_completed_run_transaction()
            return result
        except Exception as exc:
            failed_manifest = self._checkpoint(
                self._last_stage(),
                status="blocked" if _provider_blocker(exc) else "failed",
                error=f"{type(exc).__name__}: {exc}",
            )
            self._rollback_completed_run_transaction(failed_manifest)
            raise

    def inspect(self) -> dict[str, Any]:
        manifest = load_autonomous_artifact(self.manifest_path, AgentRunManifest)
        summary = {
            "project_id": manifest.project_id,
            "mode": manifest.mode,
            "status": manifest.status,
            "current_stage": manifest.current_stage,
            "source_count": len(self.request.sources),
            "stages": dict(manifest.stages),
            "gates": dict(manifest.gate_summary) if manifest.gate_summary else None,
            "final_media_path": str(self.output / "media_production" / "final.mp4"),
            "review_path": str(self.output / "review"),
            "error": manifest.error,
        }
        return summary

    def _build_material_feedback_report(
        self, capacity_report: Mapping[str, Any]
    ) -> dict[str, Any]:
        write_json_atomic(
            self.output / "material_feedback_capacity_input.json",
            dict(capacity_report),
        )
        if self.spec_path.is_file():
            beats, _ = self._load_edit_visual_contract()
        elif self.request.mode == "fixture":
            beats = NarrativeBeatDocument.from_dict(
                load_json(self.output / "narrative_beats.json")
            )
        else:
            raise FileNotFoundError(
                "production material feedback requires the current edit contract"
            )
        beat_by_id = {value.beat_id: value for value in beats.beats}
        from .visual_gap_context import current_material_gap_context
        gap_context = current_material_gap_context(
            self.output, request_fingerprint=self.request.fingerprint,
            gaps=[{"beat_id": str(row["beat_id"])}
                  for row in capacity_report["beat_capacities"]
                  if _capacity_row_infeasibility_kinds(row)])
        gap_context_fingerprint = (
            gap_context["fingerprint"] if gap_context is not None else None)
        history_path = self.output / "material_feedback_history.json"
        history = load_json(history_path) if history_path.is_file() else None
        stored_prior_rounds = (
            list(history.get("rounds", ())) if isinstance(history, Mapping) else []
        )
        durable_acquisition_round = next_material_acquisition_round(self.output)
        superseded_index: int | None = None
        for index, prior in enumerate(stored_prior_rounds):
            if prior.get("capacity_report_fingerprint") == capacity_report["fingerprint"]:
                if (
                    prior.get("decision_policy_version")
                    == MATERIAL_FEEDBACK_DECISION_POLICY_VERSION
                    and prior.get("material_acquisition_authorized")
                    is self.material_acquisition_authorized
                    and int(prior.get("maximum_rounds") or 0)
                    == self.material_feedback_max_rounds
                    and int(prior.get("round") or 0)
                    == durable_acquisition_round
                    and prior.get("decision_provider")
                    == dict(self.providers.material_feedback_provider.identity())
                    and prior.get("source_gap_repair_context_fingerprint")
                    == gap_context_fingerprint
                    and _material_feedback_report_uses_current_policy(
                        prior,
                        capacity_report_fingerprint=str(capacity_report["fingerprint"]),
                    )
                ):
                    return dict(prior)
                if prior.get("source_gap_repair_context_fingerprint") != gap_context_fingerprint:
                    # Keep the original decision and any signed acquisition
                    # transaction; the new context is a distinct API input.
                    archive = (self.output / "material_feedback_context_reassessments"
                               / (str(prior["fingerprint"]) + ".json"))
                    if archive.exists():
                        if load_json(archive) != prior:
                            raise ValueError("material context prior-decision archive changed")
                    else:
                        write_json_atomic(archive, dict(prior))
                # Replace stale-policy, stale-provider, stale-authorization, and
                # fictitiously advanced reports in place. None committed a material append,
                # so they must not consume source-acquisition budget.
                superseded_index = index
        prior_rounds = [
            value
            for index, value in enumerate(stored_prior_rounds)
            if index != superseded_index
        ]
        round_index = durable_acquisition_round
        infeasible: list[dict[str, Any]] = []
        capacity_analysis_kind = (
            "global_assignment_contention"
            if _is_proven_global_assignment_conflict_report(capacity_report)
            else "global_unique_shot_scarcity"
            if str(capacity_report.get("complexity") or "").startswith(
                "global_unique_shot_scarcity"
            )
            else "independent_beat_capacity"
        )
        conflict_requirements_by_beat: dict[str, dict[str, Any]] = {}
        if capacity_analysis_kind == "global_assignment_contention":
            conflict = capacity_report["global_assignment_conflict"]
            conflict_requirements_by_beat = {
                str(value["relief_target_beat_id"]): dict(value)
                for value in conflict["conflict_groups"]
            }
        for raw in capacity_report["beat_capacities"]:
            row = dict(raw)
            conflict_requirement = conflict_requirements_by_beat.get(
                str(row.get("beat_id") or "")
            )
            if conflict_requirement is not None:
                target = float(row["target_duration"])
                required_new_duration = min(
                    target,
                    float(
                        conflict_requirement[
                            "witness_new_accepted_duration_seconds"
                        ]
                    ),
                )
                # Preserve the audited capacity report as an optimistic local
                # measurement.  Only this provider input projects the exact
                # synthetic-repair witness into an actionable shortfall.
                row["eligible_capacity"] = round(
                    max(0.0, target - required_new_duration), 6
                )
                row["shortfall"] = round(required_new_duration, 6)
            failure_kinds = _capacity_row_infeasibility_kinds(row)
            if not failure_kinds:
                continue
            beat = beat_by_id[str(row["beat_id"])]
            anchored = _contains_protected_anchor_claim(
                beat.text, self._current_script_anchor_claims()
            )
            infeasible.append(
                {
                    "beat_id": beat.beat_id,
                    "text": beat.text,
                    "type": beat.type,
                    "anchor_claim": anchored,
                    "visual_support_requirement": beat.visual_support_requirement,
                    "target_duration": row["target_duration"],
                    "eligible_capacity": row["eligible_capacity"],
                    "shortfall": row["shortfall"],
                    "shortfall_ratio": (
                        float(row["shortfall"])
                        / max(float(row["target_duration"]), 1e-6)
                    ),
                    "capacity_failure_kinds": list(failure_kinds),
                    "required_distinct_source_count": int(
                        row.get("required_distinct_source_count") or 1
                    ),
                    "eligible_distinct_source_count": int(
                        row.get(
                            "eligible_distinct_source_count",
                            row.get("required_distinct_source_count") or 1,
                        )
                    ),
                    "eligible_distinct_source_ids": [
                        str(value)
                        for value in row.get(
                            "eligible_distinct_source_ids", ()
                        )
                    ],
                    "distinct_source_shortfall": int(
                        row.get("distinct_source_shortfall") or 0
                    ),
                    "minimum_distinct_source_duration": float(
                        row.get("minimum_distinct_source_duration") or 0.0
                    ),
                    "distinct_source_duration_shortfall": float(
                        row.get("distinct_source_duration_shortfall") or 0.0
                    ),
                    "allowed_source_ids": [
                        str(value) for value in row["allowed_source_ids"]
                    ],
                    "capacity_analysis_kind": capacity_analysis_kind,
                    "global_assignment_conflict": (
                        conflict_requirement
                        if conflict_requirement is not None
                        else None
                    ),
                    "accepted_qualified_shot_ids": [
                        str(value.get("qualified_shot_id") or "")
                        for value in row.get("accepted_evidence", ())
                        if isinstance(value, Mapping)
                        and str(value.get("qualified_shot_id") or "")
                    ],
                }
            )
        if self.request.mode == "fixture":
            source_inventory = [
                {
                    "source_id": value.source_id,
                    "display_name": (
                        Path(value.source_path).stem
                        if re.fullmatch(r"Source \d+", value.display_name)
                        else value.display_name
                    ),
                    "duration": None,
                    "transcript_segment_count": None,
                    "shot_count": None,
                }
                for value in self.request.sources
            ]
        else:
            evidence = load_source_evidence_packs(self.output, self._load_corpus())
            request_source_by_id = {
                value.source_id: value for value in self.request.sources
            }
            source_inventory = [
                {
                    "source_id": value.source_id,
                    "display_name": (
                        Path(request_source_by_id[value.source_id].source_path).stem
                        if re.fullmatch(r"Source \d+", value.display_name)
                        else value.display_name
                    ),
                    "duration": value.duration,
                    "transcript_segment_count": len(value.segments),
                    "shot_count": len(value.shots),
                    **_material_feedback_source_previews(
                        value,
                        query_texts=tuple(
                            str(beat.get("text") or "")
                            for beat in infeasible
                        ),
                    ),
                }
                for value in evidence
            ]
        current_plan = (
            self._current_plan_provider_payload()
            if (self.output / "global_story_plan.json").is_file()
            else {
                "fixture_only": True,
                "beats": [
                    {"beat_id": value.beat_id, "text": value.text}
                    for value in beats.beats
                ],
            }
        )
        current_plan = _material_feedback_plan_with_atomic_contracts(
            current_plan,
            NarrativeBeatDocument.from_dict(
                load_json(self.output / "narrative_beats.json")
            ),
        )
        if self.request.mode == "production" and current_plan.get("fixture_only"):
            raise FileNotFoundError("production material feedback requires current story plan")
        visual_ownership, visual_projection = _material_feedback_visual_ownership(
            beats,
            current_plan,
        )
        current_plan = _material_feedback_plan_with_active_visual_routes(
            current_plan,
            ownership=visual_ownership,
            infeasible_beats=infeasible,
        )
        current_plan_rows = [
            dict(value)
            for value in current_plan.get("beats", ())
            if isinstance(value, Mapping)
        ]
        current_plan_by_id = {
            str(value.get("beat_id") or ""): value for value in current_plan_rows
        }
        for beat_input in infeasible:
            visual_id = str(beat_input.get("beat_id") or "")
            owner = visual_ownership.get(visual_id)
            if owner is None:
                raise ValueError(
                    "material feedback capacity beat lacks visual ownership: "
                    + visual_id
                )
            narration_unit_id = str(owner["narration_unit_id"])
            narration_text = str(owner["narration_text"])
            beat_input.update(
                {
                    "visual_beat_id": visual_id,
                    "narration_unit_id": narration_unit_id,
                    "writer_editable_beat_id": narration_unit_id,
                    "narration_text": narration_text,
                    "anchor_claim": _contains_protected_anchor_claim(
                        narration_text, self._current_script_anchor_claims()
                    ),
                    "shared_narration_span": dict(
                        owner.get("shared_narration_span") or {}
                    ),
                }
            )
        duration_redistribution: dict[str, Any] = {
            "required_additional_effective_units": 0,
            "required_additional_duration_seconds": 0.0,
            "seconds_per_effective_unit": 0.0,
            "candidates": [],
        }
        if capacity_analysis_kind == "global_unique_shot_scarcity":
            narration_artifact = load_json(self.output / "narration_artifact.json")
            current_audio_duration = float(
                narration_artifact.get("duration") or 0.0
            )
            current_complete_units = _narration_effective_units(
                " ".join(str(value.get("text") or "") for value in current_plan_rows),
                self.request.language,
            )
            seconds_per_unit = (
                current_audio_duration / current_complete_units
                if current_audio_duration > 0.0 and current_complete_units > 0
                else 0.0
            )
            allowed_duration_loss = max(
                0.0,
                current_audio_duration - self.request.target_duration * 0.88,
            )
            total_scarcity_shortfall = sum(
                float(value.get("shortfall") or 0.0) for value in infeasible
            )
            required_duration = max(
                0.0, total_scarcity_shortfall - allowed_duration_loss
            )
            required_units = (
                math.ceil(required_duration / seconds_per_unit)
                if seconds_per_unit > 0.0
                else 0
            )
            infeasible_ids = {str(value["beat_id"]) for value in infeasible}
            scarce_shot_ids = {
                str(value)
                for row in infeasible
                for value in row.get("accepted_qualified_shot_ids", ())
            }
            candidate_rows: list[dict[str, Any]] = []
            for capacity_row_value in capacity_report["beat_capacities"]:
                capacity_row = dict(capacity_row_value)
                beat_id = str(capacity_row.get("beat_id") or "")
                if not beat_id or beat_id in infeasible_ids:
                    continue
                beat = beat_by_id[beat_id]
                if _contains_protected_anchor_claim(
                    beat.text, self._current_script_anchor_claims()
                ):
                    continue
                accepted_evidence = [
                    dict(value)
                    for value in capacity_row.get("accepted_evidence", ())
                    if isinstance(value, Mapping)
                ]
                accepted_ids = {
                    str(value.get("qualified_shot_id") or "")
                    for value in accepted_evidence
                    if str(value.get("qualified_shot_id") or "")
                }
                if not accepted_ids or accepted_ids.intersection(scarce_shot_ids):
                    continue
                slack_seconds = max(
                    0.0,
                    float(capacity_row.get("eligible_capacity") or 0.0)
                    - float(capacity_row.get("target_duration") or 0.0),
                )
                current_units = _narration_effective_units(
                    beat.text, self.request.language
                )
                maximum_units = min(
                    max(0, 33 - current_units),
                    (
                        math.floor(slack_seconds / seconds_per_unit)
                        if seconds_per_unit > 0.0
                        else 0
                    ),
                )
                if maximum_units < 2:
                    continue
                owner = visual_ownership.get(beat_id, {})
                narration_unit_id = str(
                    owner.get("narration_unit_id") or beat_id
                )
                # A montage child's visual slack is not independently writable
                # narration capacity.  Only a one-to-one visual/narration row
                # may act as a duration-redistribution sink.
                if narration_unit_id != beat_id:
                    continue
                plan_row = current_plan_by_id.get(narration_unit_id, {})
                candidate_rows.append(
                    {
                        "beat_id": beat_id,
                        "text": beat.text,
                        "type": beat.type,
                        "visual_support_requirement": (
                            beat.visual_support_requirement
                        ),
                        "allowed_source_ids": list(
                            plan_row.get("allowed_source_ids")
                            or capacity_row.get("allowed_source_ids")
                            or ()
                        ),
                        "current_effective_units": current_units,
                        "maximum_additional_effective_units": maximum_units,
                        "eligible_capacity_slack_seconds": round(
                            slack_seconds, 6
                        ),
                        "accepted_evidence": accepted_evidence[:4],
                    }
                )
            candidate_rows.sort(
                key=lambda value: (
                    -int(value["maximum_additional_effective_units"]),
                    -float(value["eligible_capacity_slack_seconds"]),
                    str(value["beat_id"]),
                )
            )
            duration_redistribution = {
                "required_additional_effective_units": required_units,
                "required_additional_duration_seconds": round(
                    required_duration, 6
                ),
                "seconds_per_effective_unit": round(seconds_per_unit, 9),
                "selection_limit": 8,
                "candidate_policy": (
                    "non-anchor feasible beats with no qualified-shot overlap "
                    "with the global scarcity component"
                ),
                "candidates": candidate_rows[:16],
            }
        current_plan_for_decision = {
            **dict(current_plan),
            **({"source_gap_repair_context": gap_context}
               if gap_context is not None else {}),
            "visual_beats": visual_projection,
            "visual_narration_ownership_policy": (
                "atomic_visual_child_to_narration_unit_v1"
            ),
            "duration_redistribution": duration_redistribution,
        }
        candidate_pool_path = self.output / "beat_candidate_pools.json"
        candidate_pool_by_beat: dict[str, Any] = {}
        if candidate_pool_path.is_file():
            candidate_pool_by_beat = {
                value.beat_id: value
                for value in load_production_candidate_pools(candidate_pool_path).pools
            }
        for beat_input in infeasible:
            pool = candidate_pool_by_beat.get(str(beat_input["beat_id"]))
            if pool is None:
                continue
            rejection_reasons = tuple(
                dict.fromkeys(
                    reason.strip()
                    for candidate in pool.rejected_candidates
                    for reason in candidate.rejection_reasons
                    if reason.strip()
                )
            )
            beat_input["candidate_search"] = {
                "requested_top_k": int(pool.requested_candidate_count),
                "maximum_top_k": 20,
                "top_k_exhausted": int(pool.requested_candidate_count) >= 20,
                "accepted_candidate_count": len(pool.accepted_candidates),
                "rejected_candidate_count": len(pool.rejected_candidates),
                "top_rejection_reasons": list(rejection_reasons[:8]),
                "visual_support_policy": (
                    "direct evidence receives the highest score; relevant "
                    "same-subject contextual footage is an acceptable fallback; "
                    "wrong-entity, contradictory, generic, and low-quality footage "
                    "remains rejected"
                ),
            }
        decision_input = {
            "decision_policy_version": MATERIAL_FEEDBACK_DECISION_POLICY_VERSION,
            "round": round_index,
            "maximum_rounds": self.material_feedback_max_rounds,
            "material_acquisition_authorized": (
                self.material_acquisition_authorized
            ),
            "current_plan": current_plan_for_decision,
            "infeasible_beats": infeasible,
            "source_inventory": source_inventory,
            "prior_rounds": [
                {
                    "round": value.get("round"),
                    "decisions": value.get("decisions", []),
                    "revision_strategy": value.get("revision_strategy", ""),
                }
                for value in prior_rounds
            ],
        }
        decision_request = replace(
            self.request,
            material_feedback_max_rounds=self.material_feedback_max_rounds,
            script_anchor_claims=self._current_script_anchor_claims(),
        )
        raw_decision = dict(
            self.providers.material_feedback_provider.decide_material_feedback(
                decision_request,
                round_index=round_index,
                current_plan=decision_input["current_plan"],
                infeasible_beats=infeasible,
                source_inventory=source_inventory,
                prior_rounds=decision_input["prior_rounds"],
                effective_required_source_ids=self.required_source_ids,
                material_acquisition_authorized=(
                    self.material_acquisition_authorized
                ),
            )
        )
        expected_ids = [value["beat_id"] for value in infeasible]
        decision_rows = [dict(value) for value in raw_decision.get("decisions", ())]
        actual_ids = [str(value.get("beat_id", "")) for value in decision_rows]
        if len(actual_ids) != len(set(actual_ids)) or set(actual_ids) != set(expected_ids):
            raise ValueError(
                "material feedback model must decide every infeasible beat exactly once"
            )
        raw_by_id = {str(value["beat_id"]): value for value in decision_rows}
        redistribution_candidate_by_id = {
            str(value.get("beat_id") or ""): dict(value)
            for value in duration_redistribution.get("candidates", ())
            if isinstance(value, Mapping) and str(value.get("beat_id") or "")
        }
        redistribution_targets = [
            dict(value)
            for value in raw_decision.get("duration_redistribution_targets", ())
            if isinstance(value, Mapping)
        ]
        redistribution_target_ids = [
            str(value.get("beat_id") or "") for value in redistribution_targets
        ]
        if len(redistribution_target_ids) != len(set(redistribution_target_ids)):
            raise ValueError("duration redistribution target beat IDs must be unique")
        if any(
            beat_id not in redistribution_candidate_by_id
            for beat_id in redistribution_target_ids
        ):
            raise ValueError(
                "material feedback selected an unknown duration redistribution beat"
            )
        available_source_ids = {
            str(value.get("source_id") or "")
            for value in source_inventory
            if str(value.get("source_id") or "")
        }
        decisions: list[dict[str, Any]] = []
        queries: list[dict[str, Any]] = []
        for beat_input in infeasible:
            model_row = raw_by_id[str(beat_input["beat_id"])]
            action = str(model_row["action"])
            query = str(model_row.get("youtube_query", "")).strip()
            target_source_ids = [
                str(value) for value in model_row.get("target_source_ids", ())
            ]
            if capacity_analysis_kind == "global_assignment_contention":
                acquisition_round_available = (
                    self.material_acquisition_authorized
                    and round_index <= self.material_feedback_max_rounds
                )
                if acquisition_round_available and action != "acquire_material":
                    raise ValueError(
                        "solver-proven global assignment contention requires "
                        "footage-only action 'acquire_material' for "
                        f"{beat_input['beat_id']}"
                    )
                if not acquisition_round_available and action in {
                    "acquire_material",
                    "acquire_and_adapt",
                }:
                    raise ValueError(
                        "solver-proven global assignment contention exhausted its "
                        "material rounds and requires an evidence-backed adaptation "
                        f"or manual_resolution for {beat_input['beat_id']}"
                    )
            unknown_targets = sorted(
                set(target_source_ids).difference(available_source_ids)
            )
            if unknown_targets:
                raise ValueError(
                    f"material feedback decision {beat_input['beat_id']} selected "
                    f"unknown target sources {unknown_targets}"
                )
            needs_material = action in {"acquire_material", "acquire_and_adapt"}
            if needs_material != bool(query):
                raise ValueError(
                    f"material feedback decision {beat_input['beat_id']} has an invalid query"
                )
            narration_id = str(
                beat_input.get("narration_unit_id") or beat_input["beat_id"]
            )
            atomic_montage = (
                str(model_row.get("adaptation_goal") or "")
                == "atomic_montage"
            )
            atomic_montage_legal = atomic_montage and (
                is_machine_checkable_atomic_visual_rebind_decision(
                    {
                        **model_row,
                        "accepted_qualified_shot_ids": beat_input.get(
                            "accepted_qualified_shot_ids", ()
                        ),
                    },
                    atomic_visual_rebind_feedback_row(
                        decision_input["current_plan"], beat_input
                    ),
                )
            )
            if beat_input["anchor_claim"] and action == "adapt_script" and not atomic_montage_legal:
                raise ValueError(
                    f"material feedback model tried to remove protected anchor beat "
                    f"{beat_input['beat_id']}"
                )
            if atomic_montage and not atomic_montage_legal:
                raise ValueError(
                    "material feedback atomic_montage lacks separately "
                    "anchored subjects, zero accepted shots, or the frozen route: "
                    + narration_id
                )
            if action in {
                "adapt_script",
                "reclassify_support",
                "reroute_only",
            } and not target_source_ids:
                raise ValueError(
                    f"material feedback decision {beat_input['beat_id']} must declare "
                    "the existing target route"
                )
            required_distinct_source_count = int(
                beat_input.get("required_distinct_source_count") or 1
            )
            if (
                action in {
                    "adapt_script",
                    "reclassify_support",
                    "reroute_only",
                }
                and len(set(target_source_ids)) < required_distinct_source_count
            ):
                raise ValueError(
                    f"material feedback decision {beat_input['beat_id']} must preserve "
                    f"minimum_distinct_source_count={required_distinct_source_count}; "
                    f"target route contains only {len(set(target_source_ids))} source(s)"
                )
            if action in {"acquire_material", "manual_resolution"} and target_source_ids:
                raise ValueError(
                    f"material feedback decision {beat_input['beat_id']} must not declare "
                    "an existing target route for this action"
                )
            if action == "reroute_only":
                if model_row.get("preserve_text_exactly") is not True:
                    raise ValueError(
                        f"material feedback decision {beat_input['beat_id']} "
                        "must preserve text for reroute_only"
                    )
                if set(target_source_ids) == set(beat_input["allowed_source_ids"]):
                    raise ValueError(
                        f"material feedback decision {beat_input['beat_id']} "
                        "must choose a different route for reroute_only"
                    )
            if needs_material and round_index > self.material_feedback_max_rounds:
                raise RuntimeError("material feedback model requested footage after round limit")
            if needs_material and not self.material_acquisition_authorized:
                raise RuntimeError(
                    "material feedback model requested footage without explicit "
                    "material acquisition authorization"
                )
            enriched = {
                **beat_input,
                "action": action,
                "reason": str(model_row["reason"]),
                "youtube_query": query,
                "target_source_ids": target_source_ids,
                "target_beat_type": str(
                    model_row.get("target_beat_type") or ""
                ),
                "preserve_text_exactly": (
                    model_row.get("preserve_text_exactly") is True
                ),
                "adaptation_goal": str(
                    model_row.get("adaptation_goal") or ""
                ),
                "required_removed_text_fragments": [
                    str(value)
                    for value in model_row.get(
                        "required_removed_text_fragments", ()
                    )
                    if str(value)
                ],
            }
            enriched = _framework_remove_exhausted_unanchored_detail(
                enriched,
                round_index=round_index,
                maximum_rounds=self.material_feedback_max_rounds,
                anchor_claims=self._current_script_anchor_claims(),
            )
            enriched = _framework_reroute_exhausted_contextual_manual(
                enriched,
                source_inventory=source_inventory,
            )
            decisions.append(enriched)
            if str(enriched.get("action") or "") in {
                "acquire_material",
                "acquire_and_adapt",
            }:
                queries.append(
                    {
                        "beat_ids": [beat_input["beat_id"]],
                        "source_ids": list(beat_input["allowed_source_ids"]),
                        "query": query,
                    }
                )
        capacity_by_id = {
            str(value.get("beat_id") or ""): dict(value)
            for value in capacity_report["beat_capacities"]
            if isinstance(value, Mapping)
        }
        for target in redistribution_targets:
            beat_id = str(target["beat_id"])
            candidate = redistribution_candidate_by_id[beat_id]
            plan_row = current_plan_by_id[beat_id]
            capacity_row = capacity_by_id[beat_id]
            units = int(target["additional_effective_units"])
            decisions.append(
                {
                    "beat_id": beat_id,
                    "text": str(plan_row.get("text") or ""),
                    "type": str(plan_row.get("type") or ""),
                    "anchor_claim": False,
                    "visual_support_requirement": str(
                        plan_row.get("visual_support_requirement") or ""
                    ),
                    "target_duration": capacity_row["target_duration"],
                    "eligible_capacity": capacity_row["eligible_capacity"],
                    "shortfall": 0.0,
                    "shortfall_ratio": 0.0,
                    "allowed_source_ids": list(candidate["allowed_source_ids"]),
                    "capacity_analysis_kind": capacity_analysis_kind,
                    "accepted_qualified_shot_ids": [
                        str(value.get("qualified_shot_id") or "")
                        for value in candidate["accepted_evidence"]
                        if str(value.get("qualified_shot_id") or "")
                    ],
                    "action": "adapt_script",
                    "reason": (
                        str(target["reason"])
                        + f" Add at least {units} effective spoken units here so "
                        "the global repair preserves production voice duration."
                    ),
                    "youtube_query": "",
                    "target_source_ids": list(candidate["allowed_source_ids"]),
                    "target_beat_type": "",
                    "preserve_text_exactly": False,
                    "adaptation_goal": "duration_redistribution",
                    "required_removed_text_fragments": [],
                    "duration_redistribution_sink": True,
                    "minimum_additional_effective_units": units,
                    "maximum_additional_effective_units": int(
                        candidate["maximum_additional_effective_units"]
                    ),
                }
            )
        narration_adaptation_decisions = (
            _project_material_feedback_to_narration_units(
                decisions,
                ownership=visual_ownership,
                current_plan=current_plan,
            )
        )
        provider = self.providers.material_feedback_provider
        backend = getattr(provider, "backend", None)
        audits = list(getattr(backend, "audit_records", ()))
        allows_script_adaptation = any(
            value["action"]
            in {"adapt_script", "acquire_and_adapt", "reclassify_support"}
            for value in decisions
        )
        allows_capacity_repair = any(
            value["action"]
            in {
                "adapt_script",
                "acquire_and_adapt",
                "reclassify_support",
                "reroute_only",
            }
            for value in decisions
        )
        manual_beat_ids = [
            str(value["beat_id"])
            for value in decisions
            if value["action"] == "manual_resolution"
        ]
        deferred_manual_beat_ids = (
            manual_beat_ids
            if manual_beat_ids and allows_capacity_repair
            else []
        )
        report: dict[str, Any] = {
            "schema_version": "2.0.0",
            "decision_policy_version": MATERIAL_FEEDBACK_DECISION_POLICY_VERSION,
            "decision_sequence": (
                superseded_index + 1
                if superseded_index is not None
                else len(stored_prior_rounds) + 1
            ),
            "project_id": self.request.project_id,
            "request_fingerprint": self.request.fingerprint,
            "round": round_index,
            "maximum_rounds": self.material_feedback_max_rounds,
            "request_configured_maximum_rounds": (
                self.request.material_feedback_max_rounds
            ),
            "material_acquisition_authorized": (
                self.material_acquisition_authorized
            ),
            "capacity_report_fingerprint": capacity_report["fingerprint"],
            **({"source_gap_repair_context_fingerprint": gap_context_fingerprint}
               if gap_context is not None else {}),
            "capacity_analysis_kind": capacity_analysis_kind,
            "decision_provider": dict(provider.identity()),
            "decision_audit": dict(audits[-1]) if audits else None,
            "decision_input": decision_input,
            "model_response": raw_decision,
            "revision_strategy": str(raw_decision["revision_strategy"]),
            "decisions": decisions,
            "narration_adaptation_decisions": (
                narration_adaptation_decisions
            ),
            "visual_narration_ownership": [
                {
                    "visual_beat_id": str(value["visual_beat_id"]),
                    "narration_unit_id": str(value["narration_unit_id"]),
                    "writer_editable_beat_id": str(
                        value["writer_editable_beat_id"]
                    ),
                    "shared_narration_span": dict(
                        value.get("shared_narration_span") or {}
                    ),
                }
                for value in visual_projection
            ],
            "duration_redistribution": duration_redistribution,
            "duration_redistribution_targets": redistribution_targets,
            "supplement_queries": queries,
            "requires_supplement": bool(queries),
            "allows_script_adaptation": allows_script_adaptation,
            "allows_capacity_repair": allows_capacity_repair,
            "manual_resolution_required": bool(
                manual_beat_ids and not deferred_manual_beat_ids
            ),
            "deferred_manual_beat_ids": deferred_manual_beat_ids,
            "deferred_manual_policy": (
                "preserve unresolved beats while applying independently safe route, support, "
                "or wording repairs; re-audit exact remaining capacity afterward"
                if deferred_manual_beat_ids
                else None
            ),
        }
        report["fingerprint"] = fingerprint(report)
        if superseded_index is None:
            history_rounds = [*stored_prior_rounds, report]
        else:
            report["supersedes_report_fingerprint"] = stored_prior_rounds[
                superseded_index
            ].get("fingerprint")
            report.pop("fingerprint", None)
            report["fingerprint"] = fingerprint(report)
            history_rounds = list(stored_prior_rounds)
            history_rounds[superseded_index] = report
        history_payload: dict[str, Any] = {
            "schema_version": "2.0.0",
            "project_id": self.request.project_id,
            "maximum_rounds": self.material_feedback_max_rounds,
            "rounds": history_rounds,
        }
        history_payload["fingerprint"] = fingerprint(history_payload)
        write_json_atomic(history_path, history_payload)
        write_json_atomic(self.output / "material_feedback_report.json", report)
        return report

    def _try_edit_example_replacement(self, capacity_report: Mapping[str, Any]) -> bool:
        """Give API-selected missing examples the same bounded Writer authority as Plan."""
        from .planning_gap_repair import (
            PlanningGapRevisionBudgetExhausted, edit_example_gaps, repair,
        )

        if (self.request.material_feedback_policy != "adaptive"
                or any(self.request.overrides[name] is not None
                       for name in ("beats", "routing_plan", "narration_audio"))
                or _is_global_assignment_contention_report(capacity_report)
                or next_material_acquisition_round(self.output) - 1 < 2):
            return False
        provider = self.providers.planning_provider
        if not hasattr(provider, "narration_authority"):
            return False
        final_path = self.output / "canonical_narration_final.json"
        visual_path = self.output / "visual_beats.json"
        if not final_path.is_file() or not visual_path.is_file():
            return False
        current = load_json(final_path)
        gaps = edit_example_gaps(self.request, current,
                                load_json(visual_path)["beats"], capacity_report)
        if not gaps:
            return False
        overrides = {name: load_json(self.output / (name + ".json"))
                     for name in ("canonical_narration_base", "canonical_narration_final",
                                  "narration_lineage", "narration_content_contract")}
        # A previous failed routing call must not become the parent of an edit
        # repair: the on-disk accepted FINAL is the exact narration being edited.
        provider._last_narration_authority_result = None
        from .visual_gap_context import build_visual_gap_context
        visual_gap_context = build_visual_gap_context(
            self.output, request_fingerprint=self.request.fingerprint, gaps=gaps,
            parent_sha256=current.get("full_text_sha256"))
        try:
            result = repair(provider, self.request,
                            load_source_evidence_packs(self.output, self._load_corpus()),
                            gaps, {"stage": "edit",
                                   "consumed_rounds": next_material_acquisition_round(self.output) - 1,
                                   "checkpoint_dir": str(self.output / "edit_source_gap_revisions"),
                                   "visual_gap_context": visual_gap_context},
                            overrides)
        except PlanningGapRevisionBudgetExhausted:
            # Do not reset local Writer attempts or spend another one. The
            # existing material-feedback API still owns the next bounded choice.
            return False
        if result is None:
            return False  # API chose acquisition; existing bounded loop retains ownership.
        self.plan(resume=False, editorial_gap_authority=result)
        self.synthesize(resume=False)
        return True

    def _current_evidence_capacity_report(self) -> dict[str, Any] | None:
        spec = load_real_project_spec(self.spec_path)
        required = (
            self.output / "beat_candidate_pools.json",
            self.output / Path(spec.beats_path),
            self.output / Path(spec.routing_plan_path),
            self.output / "narration_artifact.json",
        )
        if not all(path.is_file() for path in required):
            return None
        corpus = self._load_corpus()
        beats = NarrativeBeatDocument.from_dict(load_json(required[1]))
        routing = BeatSourceRoutingPlan.from_dict(load_json(required[2]))
        pools = load_production_candidate_pools(required[0])
        narration = load_json(required[3])
        if not isinstance(narration, Mapping):
            raise ValueError("narration artifact must be an object for capacity audit")
        declared = narration.get("fingerprint")
        if declared != fingerprint(
            {key: value for key, value in narration.items() if key != "fingerprint"}
        ):
            raise ValueError("narration artifact fingerprint mismatch during capacity audit")
        # A resumed run may still have the candidate pools from the previous
        # planning revision.  They are a useful cache input for the retriever,
        # but they are not evidence for the newly committed beat/routing
        # contract.  Treat them as stale so the edit stage can rebuild them;
        # never let the compatibility validator mask the provider failure that
        # interrupted that rebuild.
        if (
            pools.project_id != corpus.project_id
            or pools.corpus_fingerprint != corpus.fingerprint
            or pools.narrative_beats_fingerprint != narrative_beats_fingerprint(beats)
            or pools.routing_plan_fingerprint != routing.fingerprint
        ):
            return None
        timing_path = self.output / (
            "visual_beat_timing.json"
            if Path(spec.beats_path).name == "visual_beats.json"
            else "narration_beat_timing.json"
        )
        narration_beat_durations = (
            load_validated_narration_beat_durations(
                timing_path,
                beats,
                self.output / "narration.wav",
                expected_audio_duration=float(narration["duration"]),
            )
            if timing_path.is_file()
            else None
        )
        return build_production_evidence_capacity_report(
            beats,
            routing,
            pools,
            corpus,
            narration_duration=float(narration["duration"]),
            narration_fingerprint=str(declared),
            narration_beat_durations=narration_beat_durations,
            policy=_autonomous_assignment_policy(),
        )

    def _perform_evidence_capacity_replan(
        self,
        exc: Exception,
        capacity_report: Mapping[str, Any],
        *,
        recover_failed_revision: bool = False,
        recovery_kind: str | None = None,
        material_feedback_report: Mapping[str, Any] | None = None,
    ) -> None:
        if isinstance(material_feedback_report, Mapping) and material_feedback_report.get("requires_supplement"):
            queries = " | ".join(str(row["query"]) for row in material_feedback_report["supplement_queries"])
            raise MaterialSupplementRequired(
                "supplemental YouTube footage required before script adaptation; queries: " + queries,
                material_feedback_report=material_feedback_report,
            ) from exc
        try:
            self._perform_evidence_capacity_replan_impl(
                exc,
                capacity_report,
                recover_failed_revision=recover_failed_revision,
                recovery_kind=recovery_kind,
                material_feedback_report=material_feedback_report,
            )
        except Exception as repair_exc:
            # Route preflight is itself a durable capacity-repair transaction.
            # Never strand it as ``pending`` if validation or narration rebinding
            # fails before the later model-repair try/except is entered.
            if (
                self._capacity_revisions
                and self._capacity_revisions[-1].get("status") == "pending"
            ):
                failed = dict(self._capacity_revisions[-1])
                failed.update(
                    {
                        "status": "failed",
                        "error": f"{type(repair_exc).__name__}: {repair_exc}",
                    }
                )
                failed.pop("fingerprint", None)
                failed["fingerprint"] = fingerprint(failed)
                self._capacity_revisions[-1] = failed
                self._write_capacity_repair_history()
            raise

    def _perform_evidence_capacity_replan_impl(
        self,
        exc: Exception,
        capacity_report: Mapping[str, Any],
        *,
        recover_failed_revision: bool = False,
        recovery_kind: str | None = None,
        material_feedback_report: Mapping[str, Any] | None = None,
    ) -> None:
        revision_limit = MAX_EVIDENCE_CAPACITY_REPAIRS
        locked_script_repair = (
            self.request.overrides["script"] is not None
            and self.request.overrides["beats"] is None
            and self.request.overrides["routing_plan"] is None
            and self.request.material_feedback_policy == "locked_script"
        )
        if (
            self.request.overrides["beats"] is not None
            or self.request.overrides["routing_plan"] is not None
            or (
                self.request.overrides["narration_audio"] is not None
                and not locked_script_repair
            )
        ):
            raise RuntimeError(
                "evidence-capacity replanning cannot rewrite user-supplied script, beats, "
                "routing, or narration audio overrides"
            ) from exc
        # A declared measured-timing artifact is recoverable from the existing
        # narration audio and frozen beat text.  Repair it before the new
        # transaction snapshot so rollback cannot restore an artifact that
        # points at a missing timing file.  Failed-revision recovery performs
        # the same repair after restoring its accepted baseline below.
        if not recover_failed_revision:
            self._repair_declared_narration_beat_timing()
        revision = (
            len(self._capacity_revisions)
            if recover_failed_revision
            else len(self._capacity_revisions) + 1
        )
        successful_revision = _successful_capacity_revision_count(
            self._capacity_revisions
        ) + 1
        feedback = self._evidence_capacity_feedback(
            capacity_report, revision=successful_revision
        )
        prior_repair_error = (
            str(self._capacity_revisions[-1].get("error") or "")
            if recover_failed_revision and self._capacity_revisions
            else ""
        )
        if (
            recovery_kind == "critic"
            and "bounded_script_adaptation_exceeded" not in prior_repair_error
        ):
            feedback = (*feedback, self._capacity_critic_recovery_feedback())
        revision_relative = f"planning_revisions/evidence_capacity_{revision:03d}"
        revision_root = self.output / Path(*revision_relative.split("/"))
        unregistered_draft_reused = False
        if recover_failed_revision:
            if revision_root.is_dir() is False:
                raise FileNotFoundError("failed capacity revision directory is missing")
            prior = dict(self._capacity_revisions[-1]["prior_artifacts"])
            if recovery_kind == "provider":
                self._record_capacity_provider_recovery(revision_root)
            elif recovery_kind == "critic":
                self._record_capacity_critic_recovery(revision_root)
            elif recovery_kind == "local_policy":
                self._record_capacity_local_policy_recovery(revision_root)
            else:
                raise ValueError("failed capacity revision recovery kind is required")
        else:
            prior = self._planning_artifact_fingerprints()
            if revision_root.exists():
                if self._unregistered_capacity_revision_draft_reusable(
                    revision_root, capacity_report
                ):
                    unregistered_draft_reused = True
                elif self._remove_empty_unregistered_capacity_revision(
                    revision_root
                ):
                    revision_root.mkdir(parents=True, exist_ok=False)
                else:
                    raise RuntimeError(
                        "unregistered capacity revision directory is not reusable: "
                        + str(revision_root)
                    )
            else:
                revision_root.mkdir(parents=True, exist_ok=False)
        write_json_atomic(revision_root / "capacity_report.json", dict(capacity_report))
        if not recover_failed_revision and not unregistered_draft_reused:
            self._snapshot_planning_revision(revision_root / "before")
        if (
            material_feedback_report is None
            and self.request.material_feedback_policy == "adaptive"
            and (self.output / "material_feedback_report.json").is_file()
        ):
            candidate_report = load_json(self.output / "material_feedback_report.json")
            if _material_feedback_report_uses_current_policy(
                candidate_report,
                capacity_report_fingerprint=str(capacity_report["fingerprint"]),
                material_acquisition_authorized=(
                    self.material_acquisition_authorized
                ),
                decision_provider_identity=dict(
                    self.providers.material_feedback_provider.identity()
                ),
            ):
                material_feedback_report = candidate_report
        editable_beat_ids: list[str] = []
        support_reclassification_beat_ids: list[str] = []
        if self.request.material_feedback_policy == "adaptive":
            if not isinstance(material_feedback_report, Mapping):
                raise RuntimeError(
                    "adaptive capacity repair cannot run without material-feedback authority"
                ) from exc
            editable_beat_ids = [
                str(value.get("beat_id") or "")
                for value in material_feedback_report.get(
                    "narration_adaptation_decisions", []
                )
                if isinstance(value, Mapping)
                and str(value.get("action") or "")
                in {"adapt_script", "acquire_and_adapt"}
            ]
            # Support reclassification is owned by the atomic visual preflight
            # above.  Writer authority contains narration-unit IDs only.
            support_reclassification_beat_ids = []
        revision_row: dict[str, Any] = {
            "revision": revision,
            "status": "pending",
            "trigger": _capacity_revision_trigger(exc),
            "capacity_report": dict(capacity_report),
            "planner_feedback": list(feedback),
            "revision_path": revision_relative,
            "prior_artifacts": prior,
            "new_artifacts": None,
            "error": None,
        }
        revision_row["fingerprint"] = fingerprint(revision_row)
        if recover_failed_revision:
            self._capacity_revisions[-1] = revision_row
        else:
            self._capacity_revisions.append(revision_row)
        self._write_capacity_repair_history()
        if recover_failed_revision:
            self._restore_planning_revision_snapshot(revision_root / "before")
            self._repair_declared_narration_beat_timing()
        current_plan_payload = self._current_plan_provider_payload()
        corpus = self._load_corpus()
        current_beats_document = NarrativeBeatDocument.from_dict(
            load_json(self.output / "narrative_beats.json")
        )
        anchored_current_plan = _material_feedback_plan_with_atomic_contracts(
            current_plan_payload, current_beats_document
        )
        current_routing_plan = BeatSourceRoutingPlan.from_dict(
            load_json(self.output / "beat_source_routing.json")
        )
        edit_contract_beats, edit_contract_routing = (
            self._load_edit_visual_contract()
        )
        feedback_ownership, feedback_projection = _material_feedback_visual_ownership(
            edit_contract_beats,
            anchored_current_plan,
        )
        anchored_current_plan = {**anchored_current_plan, "visual_beats": feedback_projection}
        anchored_current_plan = _material_feedback_plan_with_active_visual_routes(
            anchored_current_plan,
            ownership=feedback_ownership,
            infeasible_beats=tuple(
                value
                for value in capacity_report.get("beat_capacities", ())
                if isinstance(value, Mapping)
            ),
        )
        current_routing_plan = _parent_routing_with_active_one_to_one_visual_routes(
            current_beats_document,
            current_routing_plan,
            edit_contract_beats,
            edit_contract_routing,
            corpus,
            current_plan=anchored_current_plan,
        )
        atomic_beats, atomic_routing, atomic_audit = (
            _model_authorized_atomic_montage_plan(
                current_beats_document,
                current_routing_plan,
                anchored_current_plan,
                capacity_report,
                (
                    material_feedback_report.get("decisions", ())
                    if isinstance(material_feedback_report, Mapping)
                    else ()
                ),
                corpus,
            )
        )
        if atomic_audit["changed"]:
            story = load_autonomous_artifact(
                self.output / "global_story_plan.json", GlobalStoryPlan
            )
            script = load_autonomous_artifact(
                self.output / "unified_script.json", UnifiedScript
            )
            evidence = load_source_evidence_packs(self.output, corpus)
            atomic_critic = critique_autonomous_plan(
                self.request,
                corpus,
                evidence,
                story,
                script,
                atomic_beats,
                atomic_routing,
                attempt=1,
                planning_phase="post_retrieval_capacity_repair",
                duration_calibration=None,
                routed_visual_coverage_source_ids=(
                    _analyzed_supplemental_source_ids(
                        self.output,
                        tuple(source.source_id for source in corpus.registry.sources),
                    )
                ),
                required_source_ids=self.required_source_ids,
            )
            if not atomic_critic.gate_passed:
                raise ValueError(
                    "atomic montage planning gate failed: "
                    + ";".join(atomic_critic.issues)
                )
            self._write_plan_outputs(
                story,
                script,
                atomic_beats,
                atomic_routing,
                atomic_critic,
                ({
                    "attempt": 1,
                    "response_fingerprint": story.fingerprint,
                    "story_plan_fingerprint": story.fingerprint,
                    "critic_fingerprint": atomic_critic.fingerprint,
                    "gate_passed": True,
                    "issues": [],
                    "capacity_atomic_montage_preflight": True,
                },),
            )
            if not self._rebind_narration_timing_for_unchanged_text(
                current_beats_document, atomic_beats
            ):
                raise ValueError("atomic montage could not rebind unchanged narration timing")
            if not self._rebind_narration_for_unchanged_script(script, script):
                raise ValueError("atomic montage could not reuse unchanged narration")
            narration_artifact = load_json(self.output / "narration_artifact.json")
            visual_timing = self._refresh_visual_beat_timing(
                expected_audio_duration=float(narration_artifact.get("duration") or 0.0)
            )
            adaptation = {
                "schema_version": "1.0.0",
                "policy_version": SCRIPT_ADAPTATION_AUTHORITY_VERSION,
                "mode": "capacity_route_preflight",
                "capacity_route_preflight_policy_version": (
                    CAPACITY_ROUTE_PREFLIGHT_POLICY_VERSION
                ),
                "request_fingerprint": self.request.fingerprint,
                "provider_fingerprint": provider_fingerprint(
                    self.providers.planning_provider
                ),
                "gate_passed": True,
                "changed_beat_ids": [],
                "atomic_montage_beat_ids": atomic_audit["atomic_montage_beat_ids"],
                "script_changed": False,
                "narration_reused": True,
                "tts_reused": True,
                "acceptance_gates_changed": False,
            }
            adaptation["fingerprint"] = fingerprint(adaptation)
            write_json_atomic(self.output / "script_adaptation_scope.json", adaptation)
            audit = {
                "schema_version": "1.0.0",
                "policy_version": CAPACITY_ROUTE_PREFLIGHT_POLICY_VERSION,
                "request_fingerprint": self.request.fingerprint,
                "capacity_report_fingerprint": capacity_report["fingerprint"],
                "material_feedback_fingerprint": material_feedback_report["fingerprint"],
                **atomic_audit,
                "visual_timing_fingerprint": (
                    visual_timing.get("fingerprint")
                    if isinstance(visual_timing, Mapping) else None
                ),
                "narration_reused": True,
                "tts_reused": True,
                "acceptance_gates_changed": False,
            }
            audit["fingerprint"] = fingerprint(audit)
            write_json_atomic(revision_root / "route_preflight.json", audit)
            completed = dict(self._capacity_revisions[-1])
            completed.update({
                "status": "completed",
                "new_artifacts": self._planning_artifact_fingerprints(),
                "error": None,
            })
            completed.pop("fingerprint", None)
            completed["fingerprint"] = fingerprint(completed)
            self._capacity_revisions[-1] = completed
            self._write_capacity_repair_history()
            return
        preflight_beats, preflight_routing, preflight_audit = (
            _capacity_route_preflight_plan(
                edit_contract_beats,
                edit_contract_routing,
                corpus,
                (
                    material_feedback_report.get("decisions", ())
                    if isinstance(material_feedback_report, Mapping)
                    else ()
                ),
                anchor_claims=self._current_script_anchor_claims(),
            )
        )
        if bool(preflight_audit.get("changed")):
            spec = load_real_project_spec(self.spec_path)
            if Path(spec.beats_path).name == "visual_beats.json":
                # Atomic visual contracts are downstream projections, not
                # narration-plan rows.  Persist route/support-only decisions on
                # those visual artifacts and keep the accepted parent script,
                # story, canonical narration, and TTS byte-identical.
                write_json_atomic(
                    self.output / "visual_beats.json",
                    preflight_beats.to_dict(),
                )
                write_json_atomic(
                    self.output / "visual_beat_source_routing.json",
                    preflight_routing.to_dict(),
                )
                preflight_report = _capacity_preflight_visual_report(
                    load_json(self.output / "visual_decomposition_report.json"),
                    previous=edit_contract_beats,
                    current=preflight_beats,
                    routing=preflight_routing,
                )
                write_json_atomic(
                    self.output / "visual_decomposition_report.json", preflight_report,
                )
                narration_artifact = load_json(
                    self.output / "narration_artifact.json"
                )
                visual_timing = self._refresh_visual_beat_timing(
                    expected_audio_duration=float(
                        narration_artifact.get("duration") or 0.0
                    )
                )
                audit = {
                    "schema_version": "1.0.0",
                    "policy_version": CAPACITY_ROUTE_PREFLIGHT_POLICY_VERSION,
                    "request_fingerprint": self.request.fingerprint,
                    "capacity_report_fingerprint": capacity_report["fingerprint"],
                    "artifact_scope": "atomic_visual_contract_only",
                    **preflight_audit,
                    "narration_reused": True,
                    "tts_reused": True,
                    "visual_timing_fingerprint": (
                        visual_timing.get("fingerprint")
                        if isinstance(visual_timing, Mapping)
                        else None
                    ),
                    "acceptance_gates_changed": False,
                }
                audit["fingerprint"] = fingerprint(audit)
                write_json_atomic(revision_root / "route_preflight.json", audit)
                adaptation = {
                    "schema_version": "1.0.0",
                    "policy_version": SCRIPT_ADAPTATION_AUTHORITY_VERSION,
                    "mode": "capacity_route_preflight",
                    "capacity_route_preflight_policy_version": (
                        CAPACITY_ROUTE_PREFLIGHT_POLICY_VERSION
                    ),
                    "request_fingerprint": self.request.fingerprint,
                    "gate_passed": True,
                    "changed_beat_ids": [],
                    "rerouted_beat_ids": list(
                        preflight_audit.get("rerouted_beat_ids", ())
                    ),
                    "support_reclassified_beat_ids": list(
                        preflight_audit.get(
                            "support_reclassified_beat_ids", ()
                        )
                    ),
                    "script_changed": False,
                    "narration_reused": True,
                    "tts_reused": True,
                    "acceptance_gates_changed": False,
                }
                adaptation["fingerprint"] = fingerprint(adaptation)
                write_json_atomic(
                    self.output / "script_adaptation_scope.json",
                    adaptation,
                )
                preflight_completed = dict(self._capacity_revisions[-1])
                preflight_completed.update(
                    {
                        "status": "completed",
                        "new_artifacts": self._planning_artifact_fingerprints(),
                        "error": None,
                    }
                )
                preflight_completed.pop("fingerprint", None)
                preflight_completed["fingerprint"] = fingerprint(
                    preflight_completed
                )
                self._capacity_revisions[-1] = preflight_completed
                self._write_capacity_repair_history()
                return
            story = load_autonomous_artifact(
                self.output / "global_story_plan.json", GlobalStoryPlan
            )
            script = load_autonomous_artifact(
                self.output / "unified_script.json", UnifiedScript
            )
            prior_critic = load_autonomous_artifact(
                self.output / "planning_critic.json", PlanningCriticReport
            )
            evidence_by_beat = {
                str(value["beat_id"]): dict(value)
                for value in story.beat_evidence
            }
            rebound_evidence = []
            for beat in preflight_beats.beats:
                row = evidence_by_beat[beat.beat_id]
                row["claim_text"] = beat.text
                row["allowed_source_ids"] = list(
                    preflight_routing.require_route(
                        beat.beat_id
                    ).allowed_source_ids
                )
                rebound_evidence.append(row)
            rebound_story = GlobalStoryPlan(
                project_id=story.project_id,
                request_fingerprint=story.request_fingerprint,
                corpus_fingerprint=story.corpus_fingerprint,
                provider_fingerprint=story.provider_fingerprint,
                attempt=story.attempt,
                title=story.title,
                thesis=story.thesis,
                chapters=story.chapters,
                beat_evidence=tuple(rebound_evidence),
                editorial_brief=story.editorial_brief,
            )
            rebound_script = UnifiedScript(
                project_id=script.project_id,
                story_plan_fingerprint=rebound_story.fingerprint,
                language=script.language,
                target_duration=script.target_duration,
                full_text=script.full_text,
                beats=script.beats,
                override_used=script.override_used,
            )
            evidence = load_source_evidence_packs(self.output, corpus)
            preflight_critic = critique_autonomous_plan(
                self.request,
                corpus,
                evidence,
                rebound_story,
                rebound_script,
                preflight_beats,
                preflight_routing,
                attempt=1,
                planning_phase="post_retrieval_capacity_repair",
                duration_calibration=None,
                routed_visual_coverage_source_ids=(
                    _analyzed_supplemental_source_ids(
                        self.output,
                        tuple(
                            source.source_id
                            for source in corpus.registry.sources
                        ),
                    )
                ),
                required_source_ids=self.required_source_ids,
            )
            if not preflight_critic.gate_passed:
                raise ValueError(
                    "capacity route preflight planning gate failed: "
                    + ";".join(preflight_critic.issues)
                )
            history = (
                {
                    "attempt": 1,
                    "response_fingerprint": rebound_story.fingerprint,
                    "story_plan_fingerprint": rebound_story.fingerprint,
                    "critic_fingerprint": preflight_critic.fingerprint,
                    "gate_passed": True,
                    "issues": [],
                    "capacity_route_preflight": True,
                },
            )
            self._write_plan_outputs(
                rebound_story,
                rebound_script,
                preflight_beats,
                preflight_routing,
                preflight_critic,
                history,
            )
            adaptation = {
                "schema_version": "1.0.0",
                "policy_version": SCRIPT_ADAPTATION_AUTHORITY_VERSION,
                "mode": "capacity_route_preflight",
                "capacity_route_preflight_policy_version": (
                    CAPACITY_ROUTE_PREFLIGHT_POLICY_VERSION
                ),
                "request_fingerprint": self.request.fingerprint,
                "provider_fingerprint": provider_fingerprint(
                    self.providers.planning_provider
                ),
                "gate_passed": True,
                "changed_beat_ids": [],
                "rerouted_beat_ids": list(
                    preflight_audit.get("rerouted_beat_ids", ())
                ),
                "support_reclassified_beat_ids": list(
                    preflight_audit.get(
                        "support_reclassified_beat_ids", ()
                    )
                ),
                "contextualized_beat_ids": list(
                    preflight_audit.get("contextualized_beat_ids", ())
                ),
                "type_reclassified_beat_ids": list(
                    preflight_audit.get("type_reclassified_beat_ids", ())
                ),
                "script_changed": False,
                "narration_reused": True,
                "acceptance_gates_changed": False,
            }
            adaptation["fingerprint"] = fingerprint(adaptation)
            write_json_atomic(
                self.output / "script_adaptation_scope.json",
                adaptation,
            )
            if not self._rebind_narration_timing_for_unchanged_text(
                current_beats_document,
                preflight_beats,
            ):
                raise ValueError(
                    "capacity route preflight could not safely rebind unchanged "
                    "narration timing"
                )
            if not self._rebind_narration_for_unchanged_script(
                script,
                rebound_script,
            ):
                raise ValueError(
                    "capacity route preflight could not reuse unchanged narration"
                )
            audit = {
                "schema_version": "1.0.0",
                "policy_version": CAPACITY_ROUTE_PREFLIGHT_POLICY_VERSION,
                "request_fingerprint": self.request.fingerprint,
                "capacity_report_fingerprint": capacity_report["fingerprint"],
                **preflight_audit,
                "narration_reused": True,
                "acceptance_gates_changed": False,
            }
            audit["fingerprint"] = fingerprint(audit)
            write_json_atomic(
                revision_root / "route_preflight.json",
                audit,
            )
            # This durable transition intentionally returns to the edit loop. It
            # rebuilds candidates for the exact new route before any text bound is
            # computed, preventing stale zero-capacity reports from producing
            # one-word narration fragments.
            preflight_completed = dict(self._capacity_revisions[-1])
            preflight_completed.update(
                {
                    "status": "completed",
                    "new_artifacts": self._planning_artifact_fingerprints(),
                    "error": None,
                }
            )
            preflight_completed.pop("fingerprint", None)
            preflight_completed["fingerprint"] = fingerprint(preflight_completed)
            self._capacity_revisions[-1] = preflight_completed
            self._write_capacity_repair_history()
            return
        visual_ownership, _visual_projection = (
            _material_feedback_visual_ownership(
                edit_contract_beats,
                current_plan_payload,
            )
        )
        cross_unit_duplicate_groups: tuple[dict[str, Any], ...] = ()
        if isinstance(material_feedback_report, Mapping):
            cross_unit_duplicate_groups = (
                _derive_cross_unit_duplicate_visual_obligation_groups(
                    current_plan_payload,
                    capacity_report,
                    material_feedback_report.get("decisions", ()),
                    ownership=visual_ownership,
                    anchor_claims=self._current_script_anchor_claims(),
                )
            )
            if cross_unit_duplicate_groups:
                material_feedback_report = (
                    _augment_material_feedback_with_cross_unit_duplicate_groups(
                        material_feedback_report,
                        cross_unit_duplicate_groups,
                    )
                )
                write_json_atomic(
                    revision_root
                    / "cross_unit_duplicate_visual_obligation_groups.json",
                    {
                        "schema_version": "1.0.0",
                        "policy_version": (
                            CROSS_UNIT_DUPLICATE_VISUAL_OBLIGATION_POLICY_VERSION
                        ),
                        "capacity_report_fingerprint": capacity_report[
                            "fingerprint"
                        ],
                        "groups": [
                            dict(value) for value in cross_unit_duplicate_groups
                        ],
                        "decision_owner": "framework_executor",
                        "narration_writer_owns_prose": True,
                        "acceptance_gates_changed": False,
                        "duplicate_shot_policy_changed": False,
                    },
                )
        narration_capacity_report = (
            _project_capacity_report_to_narration_units(
                capacity_report,
                ownership=visual_ownership,
                current_plan=current_plan_payload,
                diagnostic_path=(
                    revision_root / "narration_capacity_child_shortfalls.json"
                ),
            )
        )
        write_json_atomic(
            revision_root / "narration_capacity_projection.json",
            narration_capacity_report,
        )
        duration_calibration, beat_actual_durations = (
            self._capacity_repair_duration_calibration(
                current_plan_payload,
                narration_capacity_report,
            )
        )
        material_decisions = (
            material_feedback_report.get(
                "narration_adaptation_decisions", ()
            )
            if isinstance(material_feedback_report, Mapping)
            else ()
        )
        duplicate_parent_ids = {
            str(parent_id)
            for group in cross_unit_duplicate_groups
            for parent_id in group.get("narration_unit_ids", ())
            if str(parent_id)
        }
        ordinary_material_decisions = [
            dict(value)
            for value in material_decisions
            if isinstance(value, Mapping)
            and str(value.get("beat_id") or "") not in duplicate_parent_ids
        ]
        joint_rewrite_groups: tuple[dict[str, Any], ...] = ()
        try:
            frozen_merge_windows = _derive_frozen_capacity_merge_windows(
                anchored_current_plan,
                narration_capacity_report,
                ordinary_material_decisions,
                anchor_claims=self._current_script_anchor_claims(),
                language=self.request.language,
                beat_actual_durations=beat_actual_durations,
            )
        except ValueError as frozen_exc:
            if not str(frozen_exc).startswith(
                "frozen_capacity_merge_unavailable: no safe adjacent carrier for "
            ):
                raise
            joint_rewrite_groups = _derive_joint_conflict_rewrite_groups(
                current_plan_payload,
                narration_capacity_report,
                ordinary_material_decisions,
                anchor_claims=self._current_script_anchor_claims(),
                language=self.request.language,
                beat_actual_durations=beat_actual_durations,
                visual_profile=DEFAULT_PRODUCTION_VISUAL_PROFILE,
            )
            if not joint_rewrite_groups:
                raise
            frozen_merge_windows = ()
            if not isinstance(material_feedback_report, Mapping):
                raise ValueError(
                    "joint conflict rewrite requires material-feedback authority"
                ) from frozen_exc
            material_feedback_report = (
                _augment_material_feedback_with_joint_conflict_groups(
                    material_feedback_report,
                    joint_rewrite_groups,
                )
            )
            material_decisions = material_feedback_report[
                "narration_adaptation_decisions"
            ]
            editable_beat_ids = [
                str(value.get("beat_id") or "")
                for value in material_decisions
                if isinstance(value, Mapping)
                and str(value.get("action") or "")
                in {"adapt_script", "acquire_and_adapt"}
            ]
            write_json_atomic(
                revision_root / "joint_rewrite_groups.json",
                {
                    "schema_version": "1.0.0",
                    "policy_version": JOINT_CONFLICT_REWRITE_POLICY_VERSION,
                    "capacity_report_fingerprint": capacity_report["fingerprint"],
                    "groups": [dict(value) for value in joint_rewrite_groups],
                    "decision_owner": "framework_executor",
                    "acceptance_gates_changed": False,
                    "duplicate_policy_changed": False,
                },
            )
        if frozen_merge_windows:
            write_json_atomic(
                revision_root / "frozen_merge_windows.json",
                {
                    "schema_version": "1.0.0",
                    "policy_version": FROZEN_CAPACITY_MERGE_POLICY_VERSION,
                    "capacity_report_fingerprint": capacity_report["fingerprint"],
                    "windows": [dict(value) for value in frozen_merge_windows],
                    "decision_owner": "framework_executor",
                    "model_decisions_changed": False,
                },
            )
        repair_context = {
            "version": EVIDENCE_CAPACITY_REPLANNING_VERSION,
            "patch_checkpoint_dir": str(revision_root / "patch_checkpoints"),
            "revision": revision,
            "maximum_revisions": revision_limit,
            "successful_revision": successful_revision,
            "maximum_history_entries": MAX_EVIDENCE_CAPACITY_HISTORY_ENTRIES,
            "duration_calibration": duration_calibration,
            "frozen_merge_windows": [
                dict(value) for value in frozen_merge_windows
            ],
            "joint_rewrite_groups": [
                dict(value) for value in joint_rewrite_groups
            ],
            "cross_unit_duplicate_visual_obligation_groups": [
                dict(value) for value in cross_unit_duplicate_groups
            ],
            "capacity_report_fingerprint": capacity_report["fingerprint"],
            "capacity_analysis_kind": (
                "global_unique_shot_scarcity"
                if str(capacity_report.get("complexity") or "").startswith(
                    "global_unique_shot_scarcity"
                )
                else "independent_beat_capacity"
            ),
            "available_source_ids": list(capacity_report["available_source_ids"]),
            "infeasible_beats": [
                dict(row)
                for row in narration_capacity_report["beat_capacities"]
                if _capacity_row_is_infeasible(row)
            ],
            "allowed_operations": (
                ["reclassify_infeasible_visual_support_for_contextual_broll"]
                if locked_script_repair
                else [
                    "rewrite_whitelisted_beats",
                    "reclassify_whitelisted_visual_support_for_contextual_broll",
                    "reroute",
                ]
                if self.request.material_feedback_policy == "adaptive"
                else ["shorten", "merge", "rewrite", "reroute"]
            ),
            "hard_constraints": {
                "semantic_vlm_quality_gates_unchanged": True,
                "source_routing_remains_hard": True,
                "maximum_candidate_top_k": 20,
                "total_duration_contract_unchanged": True,
                "exponential_search_forbidden": True,
                "locked_script_wording_unchanged": locked_script_repair,
                "locked_narration_audio_unchanged": (
                    locked_script_repair
                    and self.request.overrides["narration_audio"] is not None
                ),
                "material_feedback_policy": self.request.material_feedback_policy,
                "narration_voice_contract": {
                    "format": "spoken_voice_over",
                    "requested_language": self.request.language,
                    "requested_style": self.request.style,
                    "natural_complete_sentences": True,
                    "preserve_documentary_tone": True,
                    "preserve_argument_continuity": True,
                    "keyword_or_shot_label_prose_forbidden": True,
                },
                "script_anchor_claims": list(self._current_script_anchor_claims()),
                "script_adaptation_authority": (
                    _script_adaptation_scope(
                        mode="capacity_whitelisted_patch",
                        editable_beat_ids=editable_beat_ids,
                        maximum_total_change_ratio=(
                            MAX_CAPACITY_ADAPTATION_TOTAL_CHANGE_RATIO
                        ),
                        maximum_per_beat_change_ratio=(
                            MAX_CAPACITY_ADAPTATION_PER_BEAT_CHANGE_RATIO
                        ),
                        visual_support_reclassification_beat_ids=(
                            support_reclassification_beat_ids
                        ),
                        mergeable_beat_ids=[
                            value
                            for value in editable_beat_ids
                            if value not in duplicate_parent_ids
                        ],
                        joint_rewrite_groups=joint_rewrite_groups,
                        cross_unit_duplicate_visual_obligation_groups=(
                            cross_unit_duplicate_groups
                        ),
                    )
                    if self.request.material_feedback_policy == "adaptive"
                    else None
                ),
                "reference_script_text": _read_optional_text(
                    self.request.overrides["script"]
                ),
            },
            "current_plan": current_plan_payload,
            "audited_atomic_visual_contracts": {
                row["beat_id"]: row["atomic_visual_contract"]
                for row in anchored_current_plan["beats"]
            },
            "material_feedback_decision": (
                {
                    "decision_provider": material_feedback_report.get(
                        "decision_provider"
                    ),
                    "revision_strategy": material_feedback_report.get(
                        "revision_strategy"
                    ),
                    "decisions": material_feedback_report.get(
                        "narration_adaptation_decisions", []
                    ),
                    "visual_decisions": material_feedback_report.get(
                        "decisions", []
                    ),
                    "visual_narration_ownership": material_feedback_report.get(
                        "visual_narration_ownership", []
                    ),
                }
                if isinstance(material_feedback_report, Mapping)
                else None
            ),
        }
        try:
            self.plan(
                resume=False,
                initial_feedback=feedback,
                capacity_repair_context=repair_context,
            )
            # A locked-script capacity repair may only reclassify visual support;
            # its narration text and provider contract are immutable.  Reuse the
            # verified narration artifact instead of making an unnecessary TTS
            # network call.  Non-locked repairs can change wording and must still
            # synthesize a fresh track.
            self.synthesize(resume=locked_script_repair)
            after = revision_root / "after"
            if after.exists():
                self._restore_planning_revision_snapshot(after)
            else:
                self._snapshot_planning_revision(after)
            new_artifacts = self._planning_artifact_fingerprints()
        except Exception as repair_exc:
            failed = dict(self._capacity_revisions[-1])
            failed.update(
                {
                    "status": "failed",
                    "error": f"{type(repair_exc).__name__}: {repair_exc}",
                }
            )
            failed.pop("fingerprint", None)
            failed["fingerprint"] = fingerprint(failed)
            self._capacity_revisions[-1] = failed
            self._write_capacity_repair_history()
            raise
        completed = dict(self._capacity_revisions[-1])
        completed.update(
            {"status": "completed", "new_artifacts": new_artifacts, "error": None}
        )
        completed.pop("fingerprint", None)
        completed["fingerprint"] = fingerprint(completed)
        self._capacity_revisions[-1] = completed
        self._write_capacity_repair_history()

    def _can_finalize_capacity_snapshot_revision(self) -> bool:
        if not self._capacity_revisions:
            return False
        latest = self._capacity_revisions[-1]
        if latest.get("status") != "failed" or latest.get("new_artifacts") is not None:
            return False
        if "capacity revision after snapshot already exists" not in str(
            latest.get("error") or ""
        ).casefold():
            return False
        revision_root = (
            self.output
            / "planning_revisions"
            / f"evidence_capacity_{int(latest['revision']):03d}"
        )
        try:
            self._validate_planning_revision_snapshot(revision_root / "after")
        except (FileNotFoundError, TypeError, ValueError):
            return False
        return True

    def _finalize_capacity_snapshot_revision(self) -> None:
        if not self._can_finalize_capacity_snapshot_revision():
            raise RuntimeError("completed capacity revision snapshot is not recoverable")
        latest = self._capacity_revisions[-1]
        revision_root = (
            self.output
            / "planning_revisions"
            / f"evidence_capacity_{int(latest['revision']):03d}"
        )
        self._restore_planning_revision_snapshot(revision_root / "after")
        completed = dict(latest)
        completed.update(
            {
                "status": "completed",
                "new_artifacts": self._planning_artifact_fingerprints(),
                "error": None,
            }
        )
        completed.pop("fingerprint", None)
        completed["fingerprint"] = fingerprint(completed)
        self._capacity_revisions[-1] = completed
        self._write_capacity_repair_history()

    def _can_recover_failed_capacity_revision(self) -> bool:
        if not self._capacity_revisions:
            return False
        latest = self._capacity_revisions[-1]
        if latest.get("status") != "failed" or latest.get("new_artifacts") is not None:
            return False
        message = str(latest.get("error") or "").casefold()
        provider_interruption = _retryable_transient_provider_failure(
            RuntimeError(message)
        ) or any(
            marker in message
            for marker in (
                "interrupted",
                "edge neural tts synthesis failed",
                "clientconnectorerror",
            )
        )
        if not provider_interruption:
            return False
        root = self.output / "planning_revisions" / f"evidence_capacity_{int(latest['revision']):03d}"
        retry_path = root / "provider_retry_history.json"
        if not retry_path.is_file():
            return True
        payload = load_json(retry_path)
        return (
            isinstance(payload, Mapping)
            and isinstance(payload.get("attempts"), list)
            and len(payload["attempts"]) < MAX_CAPACITY_PROVIDER_RECOVERIES
        )

    def _material_feedback_authority_for_failed_capacity_revision(
        self,
    ) -> Mapping[str, Any] | None:
        """Return the bounded material decision that authorized a failed revision.

        Resuming may rebuild ``material_feedback_report.json`` for a new narration
        fingerprint.  The failed capacity patch must nevertheless retain the exact
        editable/reclassification allowlist that existed when it was requested.
        Historical reports are immutable and keyed by the failed report fingerprint.
        """

        if self.request.material_feedback_policy != "adaptive":
            return None
        if not self._capacity_revisions:
            return None
        latest = self._capacity_revisions[-1]
        expected_report_fingerprint = str(
            latest.get("material_feedback_report_fingerprint") or ""
        )
        failed_capacity = latest.get("capacity_report")
        expected_capacity_fingerprint = (
            str(failed_capacity.get("fingerprint") or "")
            if isinstance(failed_capacity, Mapping)
            else ""
        )
        history_path = self.output / "material_feedback_history.json"
        if not history_path.is_file():
            return None
        history = load_json(history_path)
        if not isinstance(history, Mapping) or not isinstance(
            history.get("rounds"), list
        ):
            raise ValueError("material feedback history is malformed")
        for row in reversed(history["rounds"]):
            if not isinstance(row, Mapping):
                continue
            if expected_report_fingerprint and str(row.get("fingerprint") or "") == (
                expected_report_fingerprint
            ):
                return row
            if (
                not expected_report_fingerprint
                and expected_capacity_fingerprint
                and str(row.get("capacity_report_fingerprint") or "")
                == expected_capacity_fingerprint
                and not bool(row.get("manual_resolution_required", False))
            ):
                return row
        return None

    def _record_capacity_provider_recovery(self, revision_root: Path) -> None:
        path = revision_root / "provider_retry_history.json"
        attempts: list[dict[str, Any]] = []
        if path.is_file():
            prior = load_json(path)
            if not isinstance(prior, Mapping) or not isinstance(prior.get("attempts"), list):
                raise ValueError("capacity provider retry history is malformed")
            attempts = [dict(value) for value in prior["attempts"]]
        if len(attempts) >= MAX_CAPACITY_PROVIDER_RECOVERIES:
            raise RuntimeError("capacity provider recovery budget is exhausted")
        latest = self._capacity_revisions[-1]
        attempts.append(
            {
                "attempt": len(attempts) + 1,
                "revision": int(latest["revision"]),
                "prior_error": str(latest.get("error") or "unknown provider interruption"),
                "request_projection": "bounded-evidence-capacity-request-v1",
                "capacity_report_fingerprint": latest["capacity_report"]["fingerprint"],
            }
        )
        payload: dict[str, Any] = {
            "schema_version": "1.0.0",
            "maximum_attempts": MAX_CAPACITY_PROVIDER_RECOVERIES,
            "attempts": attempts,
        }
        payload["fingerprint"] = fingerprint(payload)
        write_json_atomic(path, payload)

    def _prepare_unfinished_route_preflight_narration_recovery(
        self, capacity_report: Mapping[str, Any]
    ) -> bool:
        """Finish one existing route-only transaction whose Writer was preempted."""
        if not self._capacity_revisions:
            return False
        latest = self._capacity_revisions[-1]
        if latest.get("status") != "completed":
            return False
        root = self.output / str(latest["revision_path"])
        archive = root / "preempted_narration_transaction.json"
        audit_path = root / "route_preflight.json"
        if archive.exists() or not audit_path.is_file():
            return False
        audit = load_json(audit_path)
        if not isinstance(audit, Mapping) or audit.get("artifact_scope") != "atomic_visual_contract_only":
            return False
        if audit.get("fingerprint") != fingerprint({k: v for k, v in audit.items() if k != "fingerprint"}):
            return False
        if audit.get("script_changed") is not False or audit.get("acceptance_gates_changed") is not False:
            return False
        if _successful_capacity_revision_count((latest,)) != 0:
            return False
        current = self._planning_artifact_fingerprints()
        if any(current.get(key) != latest["new_artifacts"].get(key) for key in (
            "story_plan", "unified_script", "narrative_beats", "narration_artifact"
        )):
            return False
        old = latest.get("capacity_report", {})
        if set(old.get("infeasible_beat_ids", ())) != set(capacity_report.get("infeasible_beat_ids", ())):
            return False
        report = self._material_feedback_authority_for_failed_capacity_revision()
        if not isinstance(report, Mapping) or report.get("requires_supplement"):
            return False
        decisions = report.get("decisions", ())
        required = set(capacity_report.get("infeasible_beat_ids", ()))
        authorized = {str(row.get("beat_id") or "") for row in decisions
            if row.get("action") == "adapt_script"
            and row.get("preserve_text_exactly") is False
            and (
                row.get("adaptation_goal") == "reroute_or_reframe"
                or (row.get("adaptation_goal") == "fit_duration"
                    and bool(row.get("accepted_qualified_shot_ids")))
            )}
        if not required or not required.issubset(authorized):
            return False
        self._validate_planning_revision_snapshot(root / "before")
        write_json_atomic(archive, {
            "schema_version": "1.0.0", "original_revision": dict(latest),
            "material_feedback_fingerprint": report["fingerprint"],
            "reason": "route preflight returned before authorized narration Writer",
            "history_entries_added": 0, "acceptance_gates_changed": False,
        })
        pending = dict(latest)
        pending.update(status="failed", new_artifacts=None,
            error="local narration revision was preempted by route preflight")
        pending.pop("fingerprint", None)
        pending["fingerprint"] = fingerprint(pending)
        self._capacity_revisions[-1] = pending
        self._write_capacity_repair_history()
        return True

    def _can_recover_capacity_local_policy_revision(self) -> bool:
        if not self._capacity_revisions:
            return False
        latest = self._capacity_revisions[-1]
        if latest.get("status") != "failed" or latest.get("new_artifacts") is not None:
            return False
        message = str(latest.get("error") or "").casefold()
        if not any(
            marker in message
            for marker in (
                "bounded_script_adaptation_exceeded",
                "narrative_reasoning_chain_too_weak",
                "cannot use visual support requirement",
                "concrete_action beat requires direct evidence",
                "capacity route preflight cannot reclassify incompatible beat type",
                "exact-text contextual reclassification",
                "exact-text contextual semantic eligibility",
                "cited unknown transcript evidence",
                "may merge only into the immediately previous beat",
                "should be non-empty",
                "retained beat text must not be empty",
                "local narration revision requires at least one patch",
                "local narration revision was preempted by route preflight",
                "estimated_narration_duration_out_of_policy",
                "overspent cumulative narration budget",
                "outside hard real-capacity bounds",
                "below the minimum readable narration size",
                "known-text narration alignment produced non-monotonic boundaries",
                "global_plan_evidence_missing_required_sources",
                "frozen_capacity_merge_unavailable",
                "spoken span route is outside the parent allowed-source contract",
                "atomic montage requires contextual support",
                "atomic montage was already applied",
                "atomic montage did not preserve separate visual obligations",
                "measured visual span is shorter than the clip floor",
                "http 400",
            )
        ):
            return False
        root = (
            self.output
            / "planning_revisions"
            / f"evidence_capacity_{int(latest['revision']):03d}"
        )
        path = root / "local_policy_retry_history.json"
        if not path.is_file():
            return True
        payload = load_json(path)
        if not isinstance(payload, Mapping) or not isinstance(
            payload.get("attempts"), list
        ):
            raise ValueError("capacity local-policy retry history is malformed")
        return not any(
            isinstance(row, Mapping)
            and row.get("policy_version") == CAPACITY_LOCAL_POLICY_RECOVERY_VERSION
            for row in payload["attempts"]
        )

    def _record_capacity_local_policy_recovery(self, revision_root: Path) -> None:
        path = revision_root / "local_policy_retry_history.json"
        attempts: list[dict[str, Any]] = []
        if path.is_file():
            prior = load_json(path)
            if not isinstance(prior, Mapping) or not isinstance(
                prior.get("attempts"), list
            ):
                raise ValueError("capacity local-policy retry history is malformed")
            attempts = [dict(value) for value in prior["attempts"]]
        if any(
            row.get("policy_version") == CAPACITY_LOCAL_POLICY_RECOVERY_VERSION
            for row in attempts
        ):
            raise RuntimeError(
                "capacity local-policy recovery already attempted for current policy"
            )
        latest = self._capacity_revisions[-1]
        attempts.append(
            {
                "attempt": len(attempts) + 1,
                "revision": int(latest["revision"]),
                "policy_version": CAPACITY_LOCAL_POLICY_RECOVERY_VERSION,
                "bounded_script_adaptation_policy_version": (
                    BOUNDED_SCRIPT_ADAPTATION_POLICY_VERSION
                ),
                "capacity_route_preflight_policy_version": (
                    CAPACITY_ROUTE_PREFLIGHT_POLICY_VERSION
                ),
                "material_feedback_decision_policy_version": (
                    MATERIAL_FEEDBACK_DECISION_POLICY_VERSION
                ),
                "prior_error": str(latest.get("error") or "unknown local policy failure"),
                "capacity_report_fingerprint": latest["capacity_report"]["fingerprint"],
            }
        )
        payload: dict[str, Any] = {
            "schema_version": "1.0.0",
            "policy_version": CAPACITY_LOCAL_POLICY_RECOVERY_VERSION,
            "attempts": attempts,
        }
        payload["fingerprint"] = fingerprint(payload)
        write_json_atomic(path, payload)

    def _can_recover_capacity_critic_revision(self) -> bool:
        if not self._capacity_revisions:
            return False
        latest = self._capacity_revisions[-1]
        if latest.get("status") != "failed" or latest.get("new_artifacts") is not None:
            return False
        message = str(latest.get("error") or "").casefold()
        if not any(
            marker in message
            for marker in (
                "estimated_narration_duration_out_of_policy",
                "oversized_narration_beats",
                "insufficient_clip_sized_beats",
                "bounded_script_adaptation_exceeded",
            )
        ):
            return False
        root = self.output / "planning_revisions" / f"evidence_capacity_{int(latest['revision']):03d}"
        path = root / "critic_retry_history.json"
        if not path.is_file():
            return True
        payload = load_json(path)
        return (
            isinstance(payload, Mapping)
            and isinstance(payload.get("attempts"), list)
            and len(payload["attempts"]) < MAX_CAPACITY_CRITIC_RECOVERIES
        )

    def _record_capacity_critic_recovery(self, revision_root: Path) -> None:
        path = revision_root / "critic_retry_history.json"
        attempts: list[dict[str, Any]] = []
        if path.is_file():
            prior = load_json(path)
            if not isinstance(prior, Mapping) or not isinstance(prior.get("attempts"), list):
                raise ValueError("capacity critic retry history is malformed")
            attempts = [dict(value) for value in prior["attempts"]]
        if len(attempts) >= MAX_CAPACITY_CRITIC_RECOVERIES:
            raise RuntimeError("capacity critic recovery budget is exhausted")
        latest = self._capacity_revisions[-1]
        attempts.append(
            {
                "attempt": len(attempts) + 1,
                "revision": int(latest["revision"]),
                "prior_error": str(latest.get("error") or "unknown planning critic failure"),
                "capacity_report_fingerprint": latest["capacity_report"]["fingerprint"],
            }
        )
        payload: dict[str, Any] = {
            "schema_version": "1.0.0",
            "maximum_attempts": MAX_CAPACITY_CRITIC_RECOVERIES,
            "attempts": attempts,
        }
        payload["fingerprint"] = fingerprint(payload)
        write_json_atomic(path, payload)

    def _capacity_critic_recovery_feedback(self) -> str:
        prior_error = str(self._capacity_revisions[-1].get("error") or "")
        lower = self.request.target_duration * 0.88
        upper = self.request.target_duration * 1.12
        return (
            "The prior evidence-capacity candidate revision was rejected by the independent "
            f"Planning Critic: {prior_error}. Preserve its evidence-capacity corrections, "
            "but keep the complete script in the requested language inside the unchanged duration "
            f"policy (target {self.request.target_duration:.3f}s, allowed estimated range "
            f"{lower:.3f}-{upper:.3f}s). "
            "Redistribute natural evidence-grounded wording only among the authorized beats, "
            "keeping every beat at most 33 effective characters and retaining the current "
            "chunk's aggregate spoken units. Preserve the argumentative logic and do not turn "
            "accepted shot descriptions into narration."
        )

    def _accepted_source_gap_planning_snapshot(
        self, authority: Mapping[str, Any]
    ) -> dict[str, Any] | None:
        """Identify accepted parent metadata without copying media or changing it.

        The provider rechecks the small-file manifest, critic and Writer scope.
        A local source-gap rewrite does not invalidate metadata of other units.
        """
        parent_sha = str((authority.get("writer_patchset") or {}).get(
            "parent_full_text_sha256") or "")
        if not parent_sha:
            return None
        names = ("canonical_narration_final.json", "narrative_beats.json",
                 "beat_source_routing.json", "global_story_plan.json",
                 "planning_critic.json")
        candidates = [
            *sorted((self.output / "planning_revisions").glob(
                "evidence_capacity_*/before/revision_manifest.json"), reverse=True),
            *sorted((self.output / "planning_revisions").glob(
                "evidence_capacity_*/after/revision_manifest.json"), reverse=True),
            self.output / "agent_run_manifest.json",
        ]
        for path in candidates:
            if not path.is_file():
                continue
            document = load_json(path)
            if (document.get("fingerprint") != fingerprint({
                    k: v for k, v in document.items() if k != "fingerprint"})
                    or document.get("request_fingerprint") != self.request.fingerprint):
                continue
            hashes = document.get("artifacts") or {}
            if not all(name in hashes and (path.parent / name).is_file()
                       and sha256_file(path.parent / name) == hashes[name]
                       for name in names):
                continue
            parent = load_json(path.parent / names[0])
            critic = load_json(path.parent / "planning_critic.json")
            if (parent.get("full_text_sha256") != parent_sha
                    or critic.get("gate_passed") is not True):
                continue
            return {"directory": str(path.parent.resolve()),
                    "manifest_path": str(path.resolve()),
                    "manifest_sha256": sha256_file(path),
                    "writer_parent_full_text_sha256": parent_sha}
        return None

    def _current_plan_provider_payload(self) -> dict[str, Any]:
        story = load_autonomous_artifact(
            self.output / "global_story_plan.json", GlobalStoryPlan
        )
        beats = NarrativeBeatDocument.from_dict(
            load_json(self.output / "narrative_beats.json")
        )
        routing = BeatSourceRoutingPlan.from_dict(
            load_json(self.output / "beat_source_routing.json")
        )
        evidence_by_beat = {
            str(value["beat_id"]): value for value in story.beat_evidence
        }
        rows: list[dict[str, Any]] = []
        for beat in beats.beats:
            if beat.narration_unit_id != beat.beat_id:
                raise ValueError(
                    "current locked plan must contain parent narration units; "
                    f"{beat.beat_id} belongs to {beat.narration_unit_id}"
                )
            route = routing.require_route(beat.beat_id)
            evidence = evidence_by_beat[beat.beat_id]
            # ``narrative_beats.json`` uses the richer NarrativeBeat transport,
            # while the locked Planning provider deliberately accepts only the
            # stable story-plan beat contract.  Project typed fields explicitly
            # at this boundary: carrying ``beat.to_dict()`` forward would leak
            # visual-decomposition metadata into the strict provider schema.
            # The parent narration identity is retained as ``beat_id``; after
            # provider validation, ``_construct_plan`` rebuilds the richer
            # NarrativeBeat defaults (or preserves ``override_beats``).
            rows.append(
                {
                    "beat_id": beat.beat_id,
                    "text": beat.text,
                    "type": beat.type,
                    "entities": {
                        "people": list(beat.entities.people),
                        "locations": list(beat.entities.locations),
                        "events": list(beat.entities.events),
                    },
                    "time_period": beat.time_period,
                    "visual_requirements": {
                        "required_entities": list(
                            beat.visual_requirements.required_entities
                        ),
                        "required_actions": list(
                            beat.visual_requirements.required_actions
                        ),
                        "preferred_scene_types": list(
                            beat.visual_requirements.preferred_scene_types
                        ),
                        "negative_constraints": list(
                            beat.visual_requirements.negative_constraints
                        ),
                    },
                    "visual_support_requirement": (
                        beat.visual_support_requirement
                    ),
                    "importance": beat.importance,
                    "routing_mode": route.routing_mode,
                    "allowed_source_ids": list(route.allowed_source_ids),
                    "minimum_distinct_source_count": (
                        route.minimum_distinct_source_count
                    ),
                    "forbidden_source_ids": list(route.forbidden_source_ids),
                    "routing_rationale": route.rationale,
                    "evidence_refs": list(evidence["evidence_refs"]),
                }
            )
        payload = {
            "editorial_brief": dict(story.editorial_brief or {}),
            "title": story.title,
            "thesis": story.thesis,
            "chapters": [dict(value) for value in story.chapters],
            "beats": rows,
            "attempt": 1,
        }
        Draft202012Validator(autonomous_plan_response_schema()).validate(payload)
        return payload

    def _evidence_capacity_feedback(
        self, capacity_report: Mapping[str, Any], *, revision: int
    ) -> tuple[str, ...]:
        revision_limit = MAX_EVIDENCE_CAPACITY_REPAIRS
        feedback = [
            (
                f"Evidence-capacity revision {revision}/{revision_limit}: "
                "the post-retrieval audit proved that the listed beats cannot satisfy "
                "their narration-duration and/or hard distinct-source contract with "
                "candidates that passed all production gates."
            ),
            (
                "Revise the complete coherent plan using only the supplied evidence. You may "
                "shorten, merge, rewrite, or reroute an infeasible beat. Redistribute narration "
                "to evidence-rich beats so the total duration contract remains unchanged. A "
                "rerouted claim must cite directly supporting qualified evidence from the new "
                "allowed source; never relax a route or invent evidence. Preserve the thesis, "
                "causal/contrastive progression, and synthesis; do not solve capacity by "
                "rewriting narration as a list of visible objects or actions."
            ),
            (
                "Keep every semantic, VLM, entity, quality, transition-buffer, and duplicate "
                "gate unchanged. Candidate Top-K remains capped at 20. Do not request an "
                "exponential assignment search or solve a shortage by repeating footage."
            ),
        ]
        for row in capacity_report["beat_capacities"]:
            failure_kinds = _capacity_row_infeasibility_kinds(row)
            if not failure_kinds:
                continue
            evidence = "; ".join(
                f"{item['qualified_shot_id']} source={item['source_id']} "
                f"safe={item['safe_duration']:.3f}s description={item['shot_description']}"
                for item in row["accepted_evidence"]
            ) or "none"
            feedback.append(
                f"{row['beat_id']} target={row['target_duration']:.3f}s, eligible="
                f"{row['eligible_capacity']:.3f}s, shortfall={row['shortfall']:.3f}s, "
                f"capacity_failure_kinds={list(failure_kinds)}, "
                f"required_distinct_sources={int(row.get('required_distinct_source_count') or 1)}, "
                f"eligible_distinct_sources={int(row.get('eligible_distinct_source_count', row.get('required_distinct_source_count') or 1))}, "
                f"distinct_source_shortfall={int(row.get('distinct_source_shortfall') or 0)}, "
                f"distinct_source_duration_shortfall={float(row.get('distinct_source_duration_shortfall') or 0.0):.3f}s, "
                f"current_route={row['allowed_source_ids']}, accepted_evidence={evidence}"
            )
            if float(row.get("eligible_capacity") or 0.0) > 0.0:
                maximum_ratio = min(
                    1.0,
                    float(row["eligible_capacity"])
                    / max(float(row["target_duration"]), 0.001),
                )
                feedback.append(
                    f"For {row['beat_id']}, delete wording until that visual child's "
                    f"spoken text is at most {maximum_ratio:.1%} of its current spoken "
                    "length. This is a hard upper bound; do not merely paraphrase at "
                    "similar length. Preserve the required claims in fewer words."
                )
        return tuple(feedback)

    def _planning_artifact_fingerprints(self) -> dict[str, str]:
        story = load_autonomous_artifact(
            self.output / "global_story_plan.json", GlobalStoryPlan
        )
        script = load_autonomous_artifact(
            self.output / "unified_script.json", UnifiedScript
        )
        beats = NarrativeBeatDocument.from_dict(
            load_json(self.output / "narrative_beats.json")
        )
        routing = BeatSourceRoutingPlan.from_dict(
            load_json(self.output / "beat_source_routing.json")
        )
        visual_beats = NarrativeBeatDocument.from_dict(
            load_json(self.output / "visual_beats.json")
        )
        visual_routing = BeatSourceRoutingPlan.from_dict(
            load_json(self.output / "visual_beat_source_routing.json")
        )
        visual_report = load_json(
            self.output / "visual_decomposition_report.json"
        )
        if not isinstance(visual_report, Mapping) or visual_report.get(
            "fingerprint"
        ) != fingerprint(
            {
                key: value
                for key, value in visual_report.items()
                if key != "fingerprint"
            }
        ):
            raise ValueError("visual decomposition report lacks a valid fingerprint")
        critic = load_autonomous_artifact(
            self.output / "planning_critic.json", PlanningCriticReport
        )
        narration = load_json(self.output / "narration_artifact.json")
        if not isinstance(narration, Mapping) or not isinstance(
            narration.get("fingerprint"), str
        ):
            raise ValueError("narration artifact lacks a fingerprint")
        return {
            "story_plan": story.fingerprint,
            "unified_script": script.fingerprint,
            "narrative_beats": narrative_beats_fingerprint(beats),
            "routing_plan": routing.fingerprint,
            "visual_beats": narrative_beats_fingerprint(visual_beats),
            "visual_routing_plan": visual_routing.fingerprint,
            "visual_decomposition": str(visual_report["fingerprint"]),
            "planning_critic": critic.fingerprint,
            "narration_artifact": str(narration["fingerprint"]),
        }

    def _unregistered_capacity_revision_draft_reusable(
        self,
        revision_root: Path,
        capacity_report: Mapping[str, Any],
    ) -> bool:
        """Recognize a durable draft left before its history row was committed."""

        if not revision_root.is_dir():
            return False
        report_path = revision_root / "capacity_report.json"
        snapshot = revision_root / "before"
        if not report_path.is_file() or not snapshot.is_dir():
            return False
        try:
            existing_report = load_json(report_path)
            if not isinstance(existing_report, Mapping) or existing_report.get(
                "fingerprint"
            ) != capacity_report.get("fingerprint"):
                return False
            names = self._validate_planning_revision_snapshot(snapshot)
            for name in names:
                current = self.output / name
                saved = snapshot / name
                if not current.is_file() or sha256_file(current) != sha256_file(saved):
                    return False
        except (OSError, TypeError, ValueError):
            return False
        return True

    def _remove_empty_unregistered_capacity_revision(
        self, revision_root: Path
    ) -> bool:
        """Remove only a file-free revision tree left by an older rollback.

        A completed-run rollback inventories files, so older versions could
        remove a failed draft's files while leaving ``before/`` and its parent
        behind. Never discard a real draft here: the exact revision must be a
        direct child of this run's planning journal, and every descendant must
        be an ordinary empty directory.
        """

        journal_root = self.output / "planning_revisions"
        try:
            if (
                not revision_root.is_dir()
                or _path_is_link_or_junction(revision_root)
                or revision_root.resolve().parent != journal_root.resolve()
            ):
                return False
            pending = [revision_root]
            directories: list[Path] = []
            while pending:
                current = pending.pop()
                if _path_is_link_or_junction(current):
                    return False
                directories.append(current)
                for child in current.iterdir():
                    if not child.is_dir() or _path_is_link_or_junction(child):
                        return False
                    pending.append(child)
            for directory in sorted(
                directories, key=lambda value: len(value.parts), reverse=True
            ):
                directory.rmdir()
        except OSError:
            return False
        return True

    def _snapshot_planning_revision(self, destination: Path) -> None:
        destination.mkdir(parents=True, exist_ok=False)
        names = [
            "global_story_plan.json", "unified_script.json", "narration.txt",
            "narrative_beats.json", "beat_source_routing.json", "planning_critic.json",
            "visual_beats.json", "visual_beat_source_routing.json",
            "visual_decomposition_report.json",
            "planning_critic_history.json", "narration.wav", "narration_artifact.json",
        ]
        if (self.output / "planning_routing_contract.json").is_file():
            names.append("planning_routing_contract.json")
        if (self.output / "narration.sentence_boundaries.srt").is_file():
            names.append("narration.sentence_boundaries.srt")
        if (self.output / "narration_beat_timing.json").is_file():
            names.append("narration_beat_timing.json")
        if (self.output / "visual_beat_timing.json").is_file():
            names.append("visual_beat_timing.json")
        for name in _NARRATION_AUTHORITY_SNAPSHOT_NAMES:
            if (self.output / name).is_file():
                names.append(name)
        artifact_hashes: dict[str, str] = {}
        for name in names:
            source = self.output / name
            if not source.is_file():
                raise FileNotFoundError(f"planning revision source artifact is missing: {name}")
            target = destination / name
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(source, target)
            artifact_hashes[name] = sha256_file(target)
        manifest: dict[str, Any] = {
            "schema_version": "1.0.0",
            "request_fingerprint": self.request.fingerprint,
            "artifacts": artifact_hashes,
        }
        manifest["fingerprint"] = fingerprint(manifest)
        write_json_atomic(destination / "revision_manifest.json", manifest)

    def _restore_failed_capacity_baseline_before_synthesis(self) -> bool:
        """Restore the last coherent audio/text pair before resume reaches TTS.

        A failed capacity revision can leave its rejected draft in the project
        root while the immutable ``before`` snapshot still contains the last
        accepted plan and matching narration.  Recovery used to happen only
        after edit failed, which was too late: synthesize first tried to align
        the rejected text against audio and could fail forever.  Restore the
        coherent baseline early; the edit loop will then retry the same bounded
        revision under its original material authority.
        """

        if not self._capacity_revisions:
            return False
        latest = self._capacity_revisions[-1]
        if latest.get("status") != "failed" or latest.get("new_artifacts") is not None:
            return False
        snapshot = (
            self.output
            / "planning_revisions"
            / f"evidence_capacity_{int(latest['revision']):03d}"
            / "before"
        )
        if self._failed_capacity_baseline_superseded_by_canonical_plan(snapshot):
            return False
        if self._failed_capacity_baseline_superseded_by_committed_edit(
            latest,
            snapshot,
        ):
            return False
        self._restore_planning_revision_snapshot(snapshot)
        return True

    def _failed_capacity_baseline_superseded_by_canonical_plan(self, snapshot: Path) -> bool:
        """Keep a validated accepted canonical descendant of an older baseline."""
        if not (self.output / "canonical_narration_final.json").is_file():
            return False
        try:
            self._validate_planning_revision_snapshot(snapshot)
            prior = load_autonomous_artifact(snapshot / "unified_script.json", UnifiedScript)
            script = load_autonomous_artifact(self.output / "unified_script.json", UnifiedScript)
            beats = NarrativeBeatDocument.from_dict(load_json(self.output / "narrative_beats.json"))
            final, binding = self._load_validated_canonical_narration(script=script, beats=beats)
            if prior.full_text == script.full_text:
                return False
            lineage = load_json(self.output / "narration_lineage.json")
            prior_hash = canonical_text_sha256(prior.full_text)
            if prior_hash not in {row.get("full_text_sha256") for row in lineage["versions"]}:
                return False
            if not self._planning_outputs_reusable(self._load_corpus()):
                return False
            audit = {
                "snapshot": str(snapshot), "snapshot_text_sha256": prior_hash,
                "canonical_narration_id": final["narration_id"],
                "canonical_text_sha256": final["full_text_sha256"],
                "canonical_binding_fingerprint": binding["fingerprint"],
                "baseline_restored": False,
            }
            audit["fingerprint"] = fingerprint(audit)
            write_json_atomic(self.output / "capacity_baseline_supersession.json", audit)
            return True
        except (OSError, KeyError, TypeError, ValueError):
            return False

    def _failed_capacity_baseline_superseded_by_committed_edit(
        self,
        latest: Mapping[str, Any],
        snapshot: Path,
    ) -> bool:
        """Keep an audited route recovery that already reached the edit commit point.

        Supplemental footage can widen a route after a capacity revision's immutable
        ``before`` snapshot was created.  The real-production build state is written
        only after candidate pools, assignment, and timeline have all committed.  If
        that complete checkpoint is bound to an audited route-recovery descendant of
        the snapshot route, restoring the snapshot would roll a successful edit back
        into the very shortage it already repaired.

        Validation is read-only and fail-closed.  Only an already-rolled-back route
        is repaired, and only after every downstream artifact validates against the
        reconstructed route; that single publication uses the atomic writer.  Legacy
        projects with no audit, a partial edit, or any malformed dependency retain
        the historical baseline-restore behavior.
        """

        audit_path = self.output / "supplemental_route_recovery.json"
        if not audit_path.is_file():
            return False
        try:
            self._validate_planning_revision_snapshot(snapshot)
            baseline_beats_path, baseline_routing_path = _edit_contract_paths(
                snapshot
            )
            baseline_beats = NarrativeBeatDocument.from_dict(
                load_json(baseline_beats_path)
            )
            baseline_routing = BeatSourceRoutingPlan.from_dict(
                load_json(baseline_routing_path)
            )
            corpus = self._load_corpus()
            baseline_routing.validate_context(baseline_beats, corpus)
            prior_artifacts = latest.get("prior_artifacts")
            if (
                not isinstance(prior_artifacts, Mapping)
                or prior_artifacts.get(
                    "visual_routing_plan"
                    if baseline_routing_path.name
                    == "visual_beat_source_routing.json"
                    else "routing_plan"
                )
                != baseline_routing.fingerprint
            ):
                return False
            state = load_json(self.output / "real_production_build_state.json")
            if not isinstance(state, Mapping):
                return False
            committed_routing_fingerprint = state.get("routing_plan_fingerprint")
            if not isinstance(committed_routing_fingerprint, str):
                return False
            root_beats_path, root_routing_path = _edit_contract_paths(self.output)
            root_beats = NarrativeBeatDocument.from_dict(load_json(root_beats_path))
            if narrative_beats_fingerprint(root_beats) != narrative_beats_fingerprint(
                baseline_beats
            ):
                return False
            root_routing = BeatSourceRoutingPlan.from_dict(
                load_json(root_routing_path)
            )
            audit = load_json(audit_path)
            if not _audited_route_recovery_chain_connects(
                audit,
                baseline_routing.fingerprint,
                committed_routing_fingerprint,
            ):
                return False
            if root_routing.fingerprint == committed_routing_fingerprint:
                committed_routing = root_routing
            elif root_routing.fingerprint == baseline_routing.fingerprint:
                committed_routing = _replay_audited_route_recovery(
                    audit,
                    baseline_routing,
                    committed_routing_fingerprint,
                    corpus,
                )
                if committed_routing is None:
                    return False
            else:
                return False
            if not self._committed_edit_checkpoint_matches_current_context(
                corpus,
                beats=baseline_beats,
                routing=committed_routing,
            ):
                return False
            if root_routing.fingerprint != committed_routing.fingerprint:
                # All downstream artifacts already committed under this exact
                # reconstructed route.  The route is the sole stale snapshot file;
                # publish it last through the normal atomic writer.
                write_json_atomic(
                    root_routing_path,
                    committed_routing.to_dict(),
                )
            return True
        except (OSError, KeyError, TypeError, ValueError):
            return False

    def _committed_edit_checkpoint_matches_current_context(
        self,
        corpus: MultiSourceCorpus,
        *,
        beats: NarrativeBeatDocument | None = None,
        routing: BeatSourceRoutingPlan | None = None,
    ) -> bool:
        """Validate the complete, side-effect-free real-production edit commit."""

        spec = load_real_project_spec(self.spec_path)
        required = (
            self.output / "beat_candidate_pools.json",
            self.output / "production_candidate_pools.json",
            self.output / "multi_source_assignment.json",
            self.output / "multi_source_timeline.json",
            self.output / "real_production_build_state.json",
            self.output / Path(spec.beats_path),
            self.output / Path(spec.routing_plan_path),
            self.output / "narration.wav",
        )
        if not all(value.is_file() for value in required):
            return False
        try:
            acceptable_project_fingerprints = {spec.fingerprint}
            narration_artifact_path = self.output / "narration_artifact.json"
            if narration_artifact_path.is_file():
                narration_artifact = load_json(narration_artifact_path)
                if (
                    isinstance(narration_artifact, Mapping)
                    and narration_artifact.get("fingerprint")
                    == fingerprint(
                        {
                            key: value
                            for key, value in narration_artifact.items()
                            if key != "fingerprint"
                        }
                    )
                    and narration_artifact.get("audio_sha256")
                    == sha256_file(required[7])
                ):
                    narration_bound_spec = RealMultiSourceProjectSpec(
                        project_id=spec.project_id,
                        title=spec.title,
                        target_duration=float(narration_artifact["duration"]),
                        sources=spec.sources,
                        narration_script_path=spec.narration_script_path,
                        narration_audio_path=spec.narration_audio_path,
                        beats_path=spec.beats_path,
                        routing_plan_path=spec.routing_plan_path,
                    )
                    acceptable_project_fingerprints.add(
                        narration_bound_spec.fingerprint
                    )
            beats = beats or NarrativeBeatDocument.from_dict(load_json(required[5]))
            routing = routing or BeatSourceRoutingPlan.from_dict(load_json(required[6]))
            routing.validate_context(beats, corpus)
            pools = load_production_candidate_pools(required[0])
            alias = load_production_candidate_pools(required[1])
            if pools.fingerprint != alias.fingerprint:
                return False
            pools.validate_context(beats, routing, corpus)
            assignment_pools = project_production_pools_for_assignment(
                pools, beats, routing, corpus
            )
            assignment = load_multi_source_assignment_plan(required[2])
            assignment.validate_context(beats, routing, assignment_pools, corpus)
            timeline = load_multi_source_timeline(required[3])
            timeline.validate_context(
                beats, routing, assignment_pools, assignment, corpus
            )
            state = load_json(required[4])
            if not isinstance(state, Mapping):
                return False
            declared = state.get("fingerprint")
            if declared != fingerprint(
                {key: value for key, value in state.items() if key != "fingerprint"}
            ):
                return False
            try:
                validate_real_production_build_state_policy(
                    state,
                    expected_visual_profile=DEFAULT_PRODUCTION_VISUAL_PROFILE,
                    expected_unique_qualified_shot_required=(
                        AUTONOMOUS_UNIQUE_QUALIFIED_SHOT_REQUIRED
                    ),
                )
            except (TypeError, ValueError):
                return False
            if normalize_required_source_ids(
                state.get("required_source_ids", ())
            ) != normalize_required_source_ids(self.required_source_ids):
                return False
            return (
                state.get("project_fingerprint") in acceptable_project_fingerprints
                and state.get("corpus_fingerprint") == corpus.fingerprint
                and state.get("narrative_beats_fingerprint")
                == narrative_beats_fingerprint(beats)
                and state.get("routing_plan_fingerprint") == routing.fingerprint
                and state.get("production_candidate_pool_fingerprint")
                == pools.fingerprint
                and state.get("assignment_pool_fingerprint")
                in {None, assignment_pools.fingerprint}
                and state.get("assignment_fingerprint") == assignment.fingerprint
                and state.get("timeline_fingerprint") == timeline.fingerprint
                and state.get("narration_sha256") == sha256_file(required[7])
            )
        except (OSError, KeyError, TypeError, ValueError):
            return False

    def _validate_planning_revision_snapshot(self, snapshot: Path) -> tuple[str, ...]:
        manifest_path = snapshot / "revision_manifest.json"
        if not manifest_path.is_file():
            raise FileNotFoundError("planning revision snapshot manifest is missing")
        manifest = load_json(manifest_path)
        if not isinstance(manifest, Mapping):
            raise TypeError("planning revision snapshot manifest is malformed")
        if manifest.get("request_fingerprint") != self.request.fingerprint:
            raise ValueError("planning revision snapshot belongs to another request")
        artifacts = manifest.get("artifacts")
        if not isinstance(artifacts, Mapping) or not artifacts:
            raise ValueError("planning revision snapshot artifacts are missing")
        required = {
            "global_story_plan.json",
            "unified_script.json",
            "narration.txt",
            "narrative_beats.json",
            "beat_source_routing.json",
            "visual_beats.json",
            "visual_beat_source_routing.json",
            "visual_decomposition_report.json",
            "planning_critic.json",
            "planning_critic_history.json",
            "narration.wav",
            "narration_artifact.json",
        }
        names = tuple(str(value) for value in artifacts)
        if not required.issubset(names):
            raise ValueError("planning revision snapshot is incomplete")
        allowed = required | {
            "planning_routing_contract.json",
            "narration.sentence_boundaries.srt",
            "narration_beat_timing.json",
            "visual_beat_timing.json",
        } | set(_NARRATION_AUTHORITY_SNAPSHOT_NAMES)
        if any(name not in allowed for name in names):
            raise ValueError("planning revision snapshot contains an unexpected artifact")
        for name in names:
            expected = artifacts.get(name)
            source = snapshot / name
            if not isinstance(expected, str) or len(expected) != 64:
                raise ValueError("planning revision snapshot hash is malformed")
            if not source.is_file() or sha256_file(source) != expected:
                raise ValueError(f"planning revision snapshot hash mismatch: {name}")
        return names

    def _restore_planning_revision_snapshot(self, snapshot: Path) -> None:
        names = self._validate_planning_revision_snapshot(snapshot)
        if "planning_routing_contract.json" not in names:
            # A legacy snapshot predates the separable citation/visual-route
            # contract.  Do not leave a newer marker beside restored legacy
            # planning artifacts: absence must continue to invalidate reuse.
            stale_contract = self.output / "planning_routing_contract.json"
            stale_partial = stale_contract.with_name(
                f".{stale_contract.name}.capacity-recovery.partial"
            )
            stale_partial.unlink(missing_ok=True)
            stale_contract.unlink(missing_ok=True)
        for name in names:
            source = snapshot / name
            destination = self.output / name
            partial = destination.with_name(f".{destination.name}.capacity-recovery.partial")
            partial.unlink(missing_ok=True)
            shutil.copy2(source, partial)
            if sha256_file(partial) != sha256_file(source):
                partial.unlink(missing_ok=True)
                raise ValueError(f"planning revision recovery hash mismatch: {name}")
            os.replace(partial, destination)
        narration_artifact = load_json(self.output / "narration_artifact.json")
        if not isinstance(narration_artifact, Mapping):
            raise TypeError("recovered narration artifact is malformed")
        self._update_spec_duration(float(narration_artifact["duration"]))

    def _write_capacity_repair_history(self) -> None:
        history = EvidenceCapacityRepairHistory(
            project_id=self.request.project_id,
            request_fingerprint=self.request.fingerprint,
            maximum_attempts=MAX_EVIDENCE_CAPACITY_HISTORY_ENTRIES,
            revisions=tuple(self._capacity_revisions),
        )
        write_autonomous_artifact(self.capacity_repair_path, history)

    def _planning_repair_feedback(self, exc: Exception) -> tuple[str, ...]:
        if self.request.mode != "production" or not _retryable_candidate_shortage(exc):
            return ()
        if any(
            self.request.overrides[name] is not None
            for name in ("script", "beats", "routing_plan")
        ):
            return ()
        match = re.search(r"production assignment beat ([A-Za-z0-9_.-]+)", str(exc))
        pools_path = self.output / "beat_candidate_pools.json"
        spec = load_real_project_spec(self.spec_path)
        beats_path = self.output / Path(spec.beats_path)
        if match is None or not pools_path.is_file() or not beats_path.is_file():
            return ()
        beat_id = match.group(1)
        pools = load_production_candidate_pools(pools_path)
        pool = pools.require_pool(beat_id)
        beats = NarrativeBeatDocument.from_dict(load_json(beats_path))
        beat = next((value for value in beats.beats if value.beat_id == beat_id), None)
        if beat is None:
            return ()
        reasons = []
        for candidate in pool.rejected_candidates:
            reasons.extend(candidate.rejection_reasons)
        concise_reasons = tuple(dict.fromkeys(value.strip() for value in reasons if value.strip()))[:6]
        reason_text = " | ".join(concise_reasons) or "no production-gate-passing visual candidate"
        return (
            (
                f"Post-retrieval production critic found beat {beat_id} visually unassignable: "
                f"{beat.text}"
            ),
            (
                "Regenerate the plan while preserving supported beats and the duration contract. "
                f"Replace {beat_id}'s transcript-only or contradictory factual detail with a concise "
                "claim directly shown by a cited shot/OCR in the same hard-routed source."
            ),
            f"Actual production candidate rejection evidence: {reason_text}",
        )

    def _load_corpus(self) -> MultiSourceCorpus:
        return load_multi_source_corpus(
            self.output / "multi_source_manifest.json", self.output / "source_registry.json"
        )

    def _last_stage(self) -> str:
        return self._current_stage

    def _write_repair_history(self, stage: str, attempts: Sequence[Mapping[str, Any]]) -> None:
        self._repair_history.extend(dict(value) for value in attempts)
        payload = {
            "schema_version": "1.0.0",
            "project_id": self.request.project_id,
            "request_fingerprint": self.request.fingerprint,
            "maximum_planning_attempts": MAX_PLANNING_ATTEMPTS,
            "maximum_edit_attempts": MAX_EDIT_ATTEMPTS,
            "maximum_transient_provider_retries": MAX_TRANSIENT_PROVIDER_RETRIES,
            "maximum_total_transient_provider_retries": MAX_TOTAL_TRANSIENT_PROVIDER_RETRIES,
            "transient_provider_retry_delay_seconds": TRANSIENT_PROVIDER_RETRY_DELAY_SECONDS,
            "maximum_transient_provider_retry_delay_seconds": MAX_TRANSIENT_PROVIDER_RETRY_DELAY_SECONDS,
            "transient_provider_circuit_cooldown_seconds": TRANSIENT_PROVIDER_CIRCUIT_COOLDOWN_SECONDS,
            "latest_stage": stage,
            "attempts": list(self._repair_history),
        }
        payload["fingerprint"] = fingerprint(payload)
        write_json_atomic(self.repair_path, payload)

    def _edit_outputs_reusable(
        self,
        corpus: MultiSourceCorpus,
        rankers: Mapping[str, SemanticCandidateRanker],
    ) -> bool:
        spec = load_real_project_spec(self.spec_path)
        required = (
            self.output / "beat_candidate_pools.json",
            self.output / "production_candidate_pools.json",
            self.output / "multi_source_assignment.json",
            self.output / "multi_source_timeline.json",
            self.output / "real_production_build_state.json",
            self.output / Path(spec.beats_path),
            self.output / Path(spec.routing_plan_path),
            self.output / "narration.wav",
        )
        if not all(value.is_file() for value in required):
            return False
        try:
            beats = NarrativeBeatDocument.from_dict(load_json(required[5]))
            routing = BeatSourceRoutingPlan.from_dict(load_json(required[6]))
            routing.validate_context(beats, corpus)
            retriever = ProductionMultiSourceCandidateRetriever(
                corpus,
                beats,
                routing,
                rankers=rankers,
                source_display_names={
                    value.source_id: value.display_name for value in spec.sources
                },
                user_instruction=(
                    f"Produce an evidence-grounded documentary edit for: {spec.title}"
                ),
                max_concurrent_source_retrievals=(
                    _edit_source_transaction_workers(
                        self.sol_max_concurrent_requests
                    )
                ),
                require_live_backends=self.request.mode == "production",
            )
            pools = load_production_candidate_pools(required[0])
            alias = load_production_candidate_pools(required[1])
            if (
                pools.fingerprint != alias.fingerprint
                or pools.production_backend_fingerprint != retriever.backend_fingerprint
            ):
                return False
            pools.validate_context(beats, routing, corpus)
            assignment_pools = project_production_pools_for_assignment(
                pools, beats, routing, corpus
            )
            assignment = load_multi_source_assignment_plan(required[2])
            assignment.validate_context(beats, routing, assignment_pools, corpus)
            timeline = load_multi_source_timeline(required[3])
            timeline.validate_context(beats, routing, assignment_pools, assignment, corpus)
            state = load_json(required[4])
            if not isinstance(state, Mapping):
                return False
            declared = state.get("fingerprint")
            if declared != fingerprint(
                {key: value for key, value in state.items() if key != "fingerprint"}
            ):
                return False
            try:
                restored_policy = validate_real_production_build_state_policy(
                    state,
                    expected_visual_profile=DEFAULT_PRODUCTION_VISUAL_PROFILE,
                    expected_unique_qualified_shot_required=(
                        AUTONOMOUS_UNIQUE_QUALIFIED_SHOT_REQUIRED
                    ),
                )
            except (TypeError, ValueError):
                return False
            validate_unique_qualified_shot_assignment(
                assignment,
                restored_policy,
                phase="autonomous_edit_reuse",
            )
            if not self._migrate_or_validate_required_source_build_state(
                state=dict(state),
                assignment=assignment,
                assignment_pools=assignment_pools,
                corpus=corpus,
            ):
                return False
            return (
                state.get("project_fingerprint") == spec.fingerprint
                and state.get("corpus_fingerprint") == corpus.fingerprint
                and state.get("narrative_beats_fingerprint")
                == narrative_beats_fingerprint(beats)
                and state.get("routing_plan_fingerprint") == routing.fingerprint
                and state.get("production_candidate_pool_fingerprint") == pools.fingerprint
                and state.get("assignment_fingerprint") == assignment.fingerprint
                and state.get("timeline_fingerprint") == timeline.fingerprint
                and state.get("narration_sha256") == sha256_file(required[7])
                and state.get("assignment_selection_policy_version")
                == ASSIGNMENT_SELECTION_POLICY_VERSION
                and restored_policy.visual_profile
                == DEFAULT_PRODUCTION_VISUAL_PROFILE
            )
        except Exception:
            return False

    def _migrate_or_validate_required_source_build_state(
        self,
        *,
        state: dict[str, Any],
        assignment: Any,
        assignment_pools: Any,
        corpus: MultiSourceCorpus,
    ) -> bool:
        """Bind a legacy edit checkpoint to the immutable source contract.

        The assignment and timeline remain byte-for-byte unchanged.  The state
        file is the commit point: if a crash happens after the report is written,
        the same deterministic validation and writes are safe to repeat.
        """

        try:
            policy = validate_real_production_build_state_policy(
                state,
                expected_visual_profile=DEFAULT_PRODUCTION_VISUAL_PROFILE,
                expected_unique_qualified_shot_required=(
                    AUTONOMOUS_UNIQUE_QUALIFIED_SHOT_REQUIRED
                ),
            )
        except (TypeError, ValueError):
            return False

        expected = normalize_required_source_ids(self.required_source_ids)
        state_required = normalize_required_source_ids(
            state.get("required_source_ids", ())
        )
        if state_required:
            return state_required == expected
        if not expected:
            return True
        report = validate_required_source_assignment(
            assignment,
            expected,
            corpus=corpus,
            assignment_pools=assignment_pools,
            policy=policy,
            phase="legacy_build_state_migration",
        )
        write_json_atomic(
            self.output / "required_source_assignment.json",
            report,
        )
        migration = {
            "schema_version": "1.0.0",
            "policy": "legacy-required-source-build-state-migration-v1",
            "project_id": self.request.project_id,
            "request_fingerprint": self.request.fingerprint,
            "assignment_fingerprint": assignment.fingerprint,
            "required_source_ids": list(expected),
            "required_source_assignment_fingerprint": report["fingerprint"],
            "assignment_changed": False,
            "timeline_changed": False,
        }
        migration["fingerprint"] = fingerprint(migration)
        write_json_atomic(
            self.output / "required_source_build_state_migration.json",
            migration,
        )
        state["required_source_ids"] = list(expected)
        state["required_source_assignment_fingerprint"] = report["fingerprint"]
        state.pop("fingerprint", None)
        state["fingerprint"] = fingerprint(state)
        write_json_atomic(
            self.output / "real_production_build_state.json",
            state,
        )
        return True

    def _render_outputs_reusable(self) -> bool:
        required = (
            self.output / "media_production" / "final.mp4",
            self.output / "media_production" / "final_media_artifact.json",
            self.output / "multi_source_qc_report.json",
            self.output / "multi_source_semantic_qc.json",
            self.output / "agent_critic.json",
            self.output / "multi_source_timeline.json",
            self.output / "narration.wav",
            self.output / "agent_final_artifact.json",
            self.output / "media_production" / "subtitles.srt",
        )
        if not all(value.is_file() for value in required):
            return False
        try:
            state = load_json(self.output / "real_production_build_state.json")
            policy = validate_real_production_build_state_policy(
                state,
                expected_visual_profile=DEFAULT_PRODUCTION_VISUAL_PROFILE,
                expected_unique_qualified_shot_required=(
                    AUTONOMOUS_UNIQUE_QUALIFIED_SHOT_REQUIRED
                ),
            )
            validate_unique_qualified_shot_assignment(
                load_multi_source_assignment_plan(
                    self.output / "multi_source_assignment.json"
                ),
                policy,
                phase="autonomous_render_reuse",
            )
            technical = load_multi_source_qc_report(required[2])
            semantic = load_semantic_qc(required[3])
            critic = load_json(required[4])
            base_timeline = load_multi_source_timeline(required[5])
            timeline = base_timeline
            if self.background_music_enabled:
                timeline, _ = load_valid_music_cut_alignment(
                    self.output / "music_cut_alignment.json",
                    expected_base_timeline=base_timeline,
                )
            narration_sha256 = sha256_file(required[6])
            final_wrapper = load_json(required[7])
            media = load_multi_source_final_media_artifact(required[1])
            final_path = self.output / Path(*media.output_path.split("/"))
            config = RenderConfig.from_dict(self.render_config)
            beats, _ = self._load_edit_visual_contract()
            from auto_video.multi_source.editing.media import (
                build_narration_aware_multi_source_subtitles,
                subtitle_document_matches_srt,
            )

            expected_subtitles = build_narration_aware_multi_source_subtitles(
                _load_spoken_subtitle_beats(self.output, beats), base_timeline, required[6]
            )
            if not isinstance(critic, Mapping) or not isinstance(final_wrapper, Mapping):
                return False
            declared = critic.get("fingerprint")
            valid_fp = declared == fingerprint({key: value for key, value in critic.items() if key != "fingerprint"})
            wrapper_fp = final_wrapper.get("fingerprint")
            wrapper_valid = wrapper_fp == fingerprint(
                {key: value for key, value in final_wrapper.items() if key != "fingerprint"}
            )
            media_valid = (
                final_path.is_file()
                and final_path.stat().st_size == media.file_size
                and sha256_file(final_path) == media.sha256
                and media.timeline_fingerprint == timeline.fingerprint
                and media.narration_sha256 == narration_sha256
                and media.render_config_fingerprint == config.deterministic_id
                and (media.subtitle_backend == "ass" or self.allow_drawtext_fallback)
                and self._render_optional_features_manifest_reusable()
            )
            checks = {
                "technical": (
                    technical.gate_passed
                    and technical.media.get("cadence_audit_applied") is True
                    and technical.timeline_fingerprint == timeline.fingerprint
                    and technical.final_media_fingerprint == media.fingerprint
                ),
                "semantic": (
                    semantic.gate_passed
                    and semantic.timeline_fingerprint == timeline.fingerprint
                    and semantic.final_media_fingerprint == media.fingerprint
                    and semantic.technical_qc_fingerprint == technical.fingerprint
                ),
                "critic": (
                    critic.get("gate_passed") is True
                    and critic.get("technical_qc_fingerprint") == technical.fingerprint
                    and critic.get("semantic_qc_fingerprint") == semantic.fingerprint
                    and tuple(critic.get("required_source_ids", ()))
                    == self.required_source_ids
                    and critic.get("required_source_contract_fingerprint")
                    == load_json(
                        self.output / REQUIRED_SOURCE_CONTRACT_PATH
                    ).get("fingerprint")
                ),
                "critic_fingerprint": valid_fp,
                "media": media_valid,
                "subtitles": subtitle_document_matches_srt(
                    expected_subtitles, required[8]
                ),
                "final_wrapper": (
                    wrapper_valid
                    and final_wrapper.get("request_fingerprint") == self.request.fingerprint
                    and final_wrapper.get("final_media_sha256") == media.sha256
                    and final_wrapper.get("agent_critic_fingerprint") == declared
                ),
            }
            return all(checks.values())
        except Exception:
            return False

    def _render_media_outputs_reusable(self) -> bool:
        """Validate rendered media and upstream QC without trusting agent critic."""

        required = (
            self.output / "media_production" / "final.mp4",
            self.output / "media_production" / "final_media_artifact.json",
            self.output / "multi_source_timeline.json",
            self.output / "narration.wav",
            self.output / "media_production" / "subtitles.srt",
        )
        if not all(value.is_file() for value in required):
            return False
        try:
            state = load_json(self.output / "real_production_build_state.json")
            policy = validate_real_production_build_state_policy(
                state,
                expected_visual_profile=DEFAULT_PRODUCTION_VISUAL_PROFILE,
                expected_unique_qualified_shot_required=(
                    AUTONOMOUS_UNIQUE_QUALIFIED_SHOT_REQUIRED
                ),
            )
            validate_unique_qualified_shot_assignment(
                load_multi_source_assignment_plan(
                    self.output / "multi_source_assignment.json"
                ),
                policy,
                phase="autonomous_media_reuse",
            )
            base_timeline = load_multi_source_timeline(required[2])
            timeline = base_timeline
            if self.background_music_enabled:
                timeline, _ = load_valid_music_cut_alignment(
                    self.output / "music_cut_alignment.json",
                    expected_base_timeline=base_timeline,
                )
            narration_sha256 = sha256_file(required[3])
            media = load_multi_source_final_media_artifact(required[1])
            final_path = self.output / Path(*media.output_path.split("/"))
            config = RenderConfig.from_dict(self.render_config)
            beats, _ = self._load_edit_visual_contract()
            from auto_video.multi_source.editing.media import (
                build_narration_aware_multi_source_subtitles,
                subtitle_document_matches_srt,
            )

            expected_subtitles = build_narration_aware_multi_source_subtitles(
                _load_spoken_subtitle_beats(self.output, beats),
                base_timeline,
                required[3],
            )
            media_valid = (
                final_path.is_file()
                and final_path.stat().st_size == media.file_size
                and sha256_file(final_path) == media.sha256
                and media.timeline_fingerprint == timeline.fingerprint
                and media.narration_sha256 == narration_sha256
                and media.render_config_fingerprint == config.deterministic_id
                and (media.subtitle_backend == "ass" or self.allow_drawtext_fallback)
                and self._render_optional_features_manifest_reusable()
                and subtitle_document_matches_srt(
                    expected_subtitles,
                    required[4],
                )
            )
            if not media_valid:
                return False

            technical = None
            semantic = None
            refresh_required = False
            try:
                technical = load_multi_source_qc_report(
                    self.output / "multi_source_qc_report.json"
                )
                refresh_required = (
                    technical.media.get("cadence_audit_applied") is not True
                    or not technical.gate_passed
                    or technical.timeline_fingerprint != timeline.fingerprint
                    or technical.final_media_fingerprint != media.fingerprint
                )
            except (FileNotFoundError, TypeError, ValueError):
                refresh_required = True
            if not refresh_required:
                try:
                    semantic = load_semantic_qc(
                        self.output / "multi_source_semantic_qc.json"
                    )
                    refresh_required = (
                        not semantic.gate_passed
                        or semantic.timeline_fingerprint != timeline.fingerprint
                        or semantic.final_media_fingerprint != media.fingerprint
                        or semantic.technical_qc_fingerprint != technical.fingerprint
                    )
                except (FileNotFoundError, TypeError, ValueError):
                    refresh_required = True
            if refresh_required:
                refresh_real_multi_source_qc(
                    self.spec_path,
                    self.output,
                    ffmpeg_path=self.ffmpeg,
                    ffprobe_path=self.ffprobe,
                    required_source_ids=self.required_source_ids,
                )
                technical = load_multi_source_qc_report(
                    self.output / "multi_source_qc_report.json"
                )
                semantic = load_semantic_qc(
                    self.output / "multi_source_semantic_qc.json"
                )
            return all(
                (
                    technical.gate_passed,
                    technical.media.get("cadence_audit_applied") is True,
                    technical.timeline_fingerprint == timeline.fingerprint,
                    technical.final_media_fingerprint == media.fingerprint,
                    semantic.gate_passed,
                    semantic.timeline_fingerprint == timeline.fingerprint,
                    semantic.final_media_fingerprint == media.fingerprint,
                    semantic.technical_qc_fingerprint == technical.fingerprint,
                    media_valid,
                )
            )
        except Exception:
            return False

    def _render_optional_features_manifest_reusable(self) -> bool:
        """Bind reusable media to every optional detachable render plan."""

        try:
            expected: str | None = None
            section_plan: Mapping[str, Any] | None = None
            if self.chapter_transition_cards_enabled:
                plan = load_json(self.output / "section_transition_cards.json")
                if not isinstance(plan, Mapping):
                    return False
                expected = str(plan.get("fingerprint") or "")
                if expected != fingerprint(
                    {
                        key: value
                        for key, value in plan.items()
                        if key != "fingerprint"
                    }
                ):
                    return False
                section_plan = plan
            expected_music: str | None = None
            expected_timing: str | None = None
            expected_alignment: str | None = None
            expected_base_timeline: str | None = None
            if self.background_music_enabled:
                music = load_json(self.output / "background_music_plan.json")
                if not isinstance(music, Mapping):
                    return False
                expected_music = str(music.get("fingerprint") or "")
                if expected_music != fingerprint(
                    {
                        key: value
                        for key, value in music.items()
                        if key != "fingerprint"
                    }
                ):
                    return False
                asset = music.get("audio_asset")
                if not isinstance(asset, Mapping):
                    return False
                audio_path = Path(str(asset.get("local_path") or "")).expanduser().resolve()
                track_sha256 = str(asset.get("sha256") or "")
                if not audio_path.is_file() or sha256_file(audio_path) != track_sha256:
                    return False
                timing = load_json(self.output / "music_timing_map.json")
                if not isinstance(timing, Mapping):
                    return False
                expected_timing = str(timing.get("fingerprint") or "")
                timing_config = MusicTimingAnalyzerConfig()
                if (
                    timing.get("schema_version") != MUSIC_TIMING_SCHEMA_VERSION
                    or timing.get("analyzer_version") != MUSIC_TIMING_ANALYZER_VERSION
                    or timing.get("track_sha256") != track_sha256
                    or timing.get("feature_and_peak_parameters")
                    != timing_config.to_dict()
                    or timing.get("input_fingerprint")
                    != music_timing_input_fingerprint(track_sha256, timing_config)
                    or expected_timing
                    != fingerprint(
                        {
                            key: value
                            for key, value in timing.items()
                            if key != "fingerprint"
                        }
                    )
                ):
                    return False

                base_timeline = load_multi_source_timeline(
                    self.output / "multi_source_timeline.json"
                )
                aligned_timeline, alignment = load_valid_music_cut_alignment(
                    self.output / "music_cut_alignment.json",
                    expected_base_timeline=base_timeline,
                )
                expected_alignment = str(alignment.get("fingerprint") or "")
                expected_base_timeline = base_timeline.fingerprint
                if (
                    alignment.get("schema_version")
                    != MUSIC_CUT_ALIGNMENT_SCHEMA_VERSION
                    or alignment.get("policy_version")
                    != MUSIC_CUT_ALIGNMENT_POLICY_VERSION
                    or alignment.get("music_plan_fingerprint") != expected_music
                    or alignment.get("music_timing_map_fingerprint")
                    != expected_timing
                ):
                    return False
                state = load_json(self.output / "real_production_build_state.json")
                policy = validate_real_production_build_state_policy(
                    state,
                    expected_visual_profile=DEFAULT_PRODUCTION_VISUAL_PROFILE,
                    expected_unique_qualified_shot_required=(
                        AUTONOMOUS_UNIQUE_QUALIFIED_SHOT_REQUIRED
                    ),
                )
                beats, _ = self._load_edit_visual_contract()
                subtitles = build_narration_aware_multi_source_subtitles(
                    _load_spoken_subtitle_beats(self.output, beats),
                    base_timeline,
                    self.output / "narration.wav",
                )
                assignment = load_multi_source_assignment_plan(
                    self.output / "multi_source_assignment.json"
                )
                production_pools = load_production_candidate_pools(
                    self.output / "beat_candidate_pools.json"
                )
                corpus = load_multi_source_corpus(
                    self.output / "multi_source_manifest.json",
                    self.output / "source_registry.json",
                )
                context = build_music_alignment_context(
                    self.output,
                    base_timeline=base_timeline,
                    beats=beats,
                    production_pools=production_pools,
                    corpus=corpus,
                    policy=policy,
                    assignment_fingerprint=assignment.fingerprint,
                    subtitle_fingerprint=fingerprint(subtitles.to_dict()),
                    section_transition_plan=section_plan,
                )
                alignment_config = MusicCutAlignmentConfig()
                expected_alignment_input = music_cut_alignment_input_fingerprint(
                    timing_map=timing,
                    music_plan=music,
                    base_timeline=base_timeline,
                    config=alignment_config,
                    **context,
                )
                invariant_checks = music_alignment_invariants(
                    base_timeline,
                    aligned_timeline,
                    qualified_bounds=context["qualified_bounds"],
                    minimum_clip_duration=context["minimum_clip_duration"],
                    narration_unit_by_beat=context["narration_unit_by_beat"],
                )
                if (
                    alignment.get("input_fingerprint")
                    != expected_alignment_input
                    or alignment.get("alignment_parameters")
                    != alignment_config.to_dict()
                    or not invariant_checks["all_passed"]
                    or alignment.get("invariant_checks") != invariant_checks
                    or alignment.get("immutable_hashes")
                    != context["immutable_hashes"]
                ):
                    return False
            expected_foley_plan: str | None = None
            expected_foley_generation: str | None = None
            expected_foley_mix: str | None = None
            if self.foley_enabled:
                foley_artifacts = []
                for filename in (
                    "foley_plan.json",
                    "foley_generation_manifest.json",
                    "foley_mix_manifest.json",
                ):
                    value = load_json(self.output / filename)
                    if not isinstance(value, Mapping):
                        return False
                    declared = str(value.get("fingerprint") or "")
                    if declared != fingerprint(
                        {key: item for key, item in value.items() if key != "fingerprint"}
                    ):
                        return False
                    foley_artifacts.append((value, declared))
                foley_plan, expected_foley_plan = foley_artifacts[0]
                foley_generation, expected_foley_generation = foley_artifacts[1]
                foley_mix, expected_foley_mix = foley_artifacts[2]
                required_foley_invariants = {
                    "timeline_unchanged",
                    "shot_count_unchanged",
                    "shot_order_unchanged",
                    "shot_identity_unchanged",
                    "global_assignment_fingerprint_unchanged",
                    "total_duration_unchanged",
                    "narration_unchanged",
                    "subtitles_unchanged",
                    "background_music_unchanged",
                }
                foley_invariant_values = dict(foley_mix.get("invariants") or {})
                if (
                    foley_generation.get("plan_fingerprint") != expected_foley_plan
                    or foley_mix.get("plan_fingerprint") != expected_foley_plan
                    or foley_mix.get("generation_fingerprint")
                    != expected_foley_generation
                    or set(foley_invariant_values) != required_foley_invariants
                    or not all(
                        bool(value)
                        for value in foley_invariant_values.values()
                    )
                ):
                    return False
                track = foley_mix.get("foley_track")
                if track is not None:
                    if not isinstance(track, Mapping):
                        return False
                    track_path = Path(str(track.get("local_path") or "")).expanduser().resolve()
                    if (
                        not track_path.is_file()
                        or track.get("sha256") != sha256_file(track_path)
                        or foley_mix.get("post_final_mix_peak_check") != "passed"
                        or foley_mix.get("final_output_sha256")
                        != sha256_file(
                            self.output / "media_production" / "final.mp4"
                        )
                    ):
                        return False
            expected_slow_motion: str | None = None
            if self.slow_motion_enabled:
                slow_motion = load_json(self.output / "slow_motion_plan.json")
                if not isinstance(slow_motion, Mapping):
                    return False
                expected_slow_motion = str(slow_motion.get("fingerprint") or "")
                if (
                    slow_motion.get("schema_version")
                    != SLOW_MOTION_PLAN_SCHEMA_VERSION
                    or slow_motion.get("policy_version")
                    != SLOW_MOTION_POLICY_VERSION
                    or slow_motion.get("render_policy_version")
                    != SLOW_MOTION_RENDER_POLICY_VERSION
                    or slow_motion.get("status") == "planning_failed"
                    or expected_slow_motion
                    != fingerprint(
                        {
                            key: value
                            for key, value in slow_motion.items()
                            if key != "fingerprint"
                        }
                    )
                ):
                    return False
                validate_slow_motion_plan_for_render(slow_motion, timeline)
            manifest = load_json(
                self.output / "media_production" / "production_manifest.json"
            )
            if not isinstance(manifest, Mapping):
                return False
            from auto_video.multi_source.editing.media import MultiSourceMediaRenderer
            if manifest.get("renderer") != MultiSourceMediaRenderer.name:
                return False
            if manifest.get("fingerprint") != fingerprint(
                {
                    key: value
                    for key, value in manifest.items()
                    if key != "fingerprint"
                }
            ):
                return False
            return (
                manifest.get("section_transition_plan_fingerprint") == expected
                and manifest.get("background_music_plan_fingerprint")
                == expected_music
                and manifest.get("base_timeline_fingerprint")
                == expected_base_timeline
                and manifest.get("music_timing_map_fingerprint")
                == expected_timing
                and manifest.get("music_cut_alignment_fingerprint")
                == expected_alignment
                and manifest.get("foley_plan_fingerprint")
                == expected_foley_plan
                and manifest.get("foley_generation_manifest_fingerprint")
                == expected_foley_generation
                and manifest.get("foley_mix_manifest_fingerprint")
                == expected_foley_mix
                and manifest.get("slow_motion_plan_fingerprint")
                == expected_slow_motion
            )
        except (OSError, TypeError, ValueError):
            return False


def _narration_timing_artifact_reusable(
    artifact: Mapping[str, Any],
    output: Path,
) -> bool:
    synthesis = artifact.get("synthesis")
    identity = artifact.get("provider_identity")
    if not isinstance(synthesis, Mapping):
        return True
    minimax = (
        isinstance(identity, Mapping)
        and identity.get("name") == "minimax-unified-tts"
    )
    if minimax:
        beats_path = output / "narrative_beats.json"
        timing_path = output / "narration_beat_timing.json"
        audio_path = output / "narration.wav"
        if not beats_path.is_file():
            return False
        try:
            beats = NarrativeBeatDocument.from_dict(load_json(beats_path))
        except (OSError, TypeError, ValueError):
            return False
        expected_timing_fingerprint = synthesis.get("beat_timing_fingerprint")
        return narration_beat_timing_reusable(
            timing_path,
            beats,
            audio_path,
            expected_fingerprint=(
                str(expected_timing_fingerprint)
                if isinstance(expected_timing_fingerprint, str)
                else None
            ),
            expected_audio_duration=float(artifact.get("duration") or 0.0),
        )
    boundary_name = synthesis.get("sentence_boundary_path")
    edge_v2 = (
        isinstance(identity, Mapping)
        and identity.get("version") == "edge-neural-unified-tts-v2-sentence-boundaries"
    )
    if boundary_name is None:
        return not edge_v2
    if not isinstance(boundary_name, str) or Path(boundary_name).name != boundary_name:
        return False
    boundary_path = output / boundary_name
    if not boundary_path.is_file():
        return False
    expected_hash = synthesis.get("sentence_boundary_sha256")
    expected_count = synthesis.get("sentence_boundary_count")
    if (
        not isinstance(expected_hash, str)
        or sha256_file(boundary_path) != expected_hash
        or isinstance(expected_count, bool)
        or not isinstance(expected_count, int)
        or expected_count <= 0
    ):
        return False
    return boundary_path.read_text(encoding="utf-8").count(" --> ") == expected_count


def build_source_evidence_packs(corpus: MultiSourceCorpus) -> tuple[SourceEvidencePack, ...]:
    packs: list[SourceEvidencePack] = []
    for bundle in corpus.bundles:
        asset = corpus.registry.require(bundle.source_id)
        catalog_payload = bundle.shot_catalog.to_dict()
        shot_payloads = {str(value["shot_id"]): value for value in catalog_payload["shots"]}
        segments = tuple(
            {
                "qualified_id": value.qualified_segment_id,
                "local_id": value.segment_id,
                "source_id": bundle.source_id,
                "start": value.start,
                "end": value.end,
                "text": value.text,
            }
            for value in bundle.transcript.segments
        )
        shots: list[dict[str, Any]] = []
        for shot in bundle.shot_catalog.shots:
            row = shot_payloads[shot.shot_id]
            shots.append(
                {
                    "qualified_id": shot.qualified_shot_id,
                    "local_id": shot.shot_id,
                    "source_id": bundle.source_id,
                    "start": shot.start_time,
                    "end": shot.end_time,
                    "description": shot.visual_description,
                    "scene_type": shot.scene_type,
                    "entities": row["entities"],
                    "actions": row["actions"],
                    "ocr_text": row["ocr_text"],
                    "quality": row["quality"],
                }
            )
        packs.append(
            SourceEvidencePack(
                project_id=corpus.project_id,
                corpus_fingerprint=corpus.fingerprint,
                source_id=bundle.source_id,
                display_name=asset.display_name or bundle.source_id,
                transcript_fingerprint=bundle.transcript_fingerprint,
                shot_catalog_fingerprint=bundle.shot_catalog_fingerprint,
                duration=asset.duration or bundle.shot_catalog.source_duration,
                segments=segments,
                shots=tuple(shots),
            )
        )
    return tuple(sorted(packs, key=lambda value: value.source_id))


def load_source_evidence_packs(
    output: Path, corpus: MultiSourceCorpus
) -> tuple[SourceEvidencePack, ...]:
    packs = tuple(
        load_autonomous_artifact(
            output / "source_evidence" / f"{source.source_id}.json", SourceEvidencePack
        )
        for source in corpus.registry.sources
    )
    if any(value.corpus_fingerprint != corpus.fingerprint for value in packs):
        raise ValueError("source evidence pack corpus fingerprint mismatch")
    return packs


def critique_autonomous_plan(
    request: AutonomousEditRequest,
    corpus: MultiSourceCorpus,
    evidence: Sequence[SourceEvidencePack],
    story: GlobalStoryPlan,
    script: UnifiedScript,
    beats: NarrativeBeatDocument,
    routing: BeatSourceRoutingPlan,
    *,
    attempt: int,
    planning_phase: str = "initial_script_first",
    duration_calibration: Mapping[str, Any] | None = None,
    routed_visual_coverage_source_ids: Sequence[str] = (),
    required_source_ids: Sequence[str] | None = None,
    script_anchor_claims: Sequence[str] | None = None,
) -> PlanningCriticReport:
    issues: list[str] = []
    if planning_phase not in {
        "initial_script_first",
        "post_retrieval_capacity_repair",
    }:
        raise ValueError(f"unsupported planning phase: {planning_phase}")
    try:
        routing.validate_context(beats, corpus)
    except Exception as exc:
        issues.append(f"routing_context_invalid:{exc}")
    evidence_sources: dict[str, str] = {}
    evidence_kinds: dict[str, str] = {}
    source_has_transcript: dict[str, bool] = {}
    source_has_visuals: dict[str, bool] = {}
    for pack in evidence:
        source_has_transcript[pack.source_id] = bool(pack.segments)
        source_has_visuals[pack.source_id] = bool(pack.shots)
        for value in pack.segments:
            evidence_sources[str(value["qualified_id"])] = pack.source_id
            evidence_kinds[str(value["qualified_id"])] = "segment"
        for value in pack.shots:
            evidence_sources[str(value["qualified_id"])] = pack.source_id
            evidence_kinds[str(value["qualified_id"])] = "shot"
    beat_evidence = {str(value["beat_id"]): value for value in story.beat_evidence}
    beat_ids = [value.beat_id for value in beats.beats]
    if set(beat_evidence) != set(beat_ids):
        issues.append("story_beat_evidence_does_not_exactly_cover_beats")
    used_sources: set[str] = set()
    cited_sources: set[str] = set()
    unsupported_refs = 0
    citations_outside_visual_route = 0
    visual_only_route_beat_ids: list[str] = []
    pending_shot_validation_beat_ids: list[str] = []
    citationless_visual_route_source_ids: set[str] = set()
    initial_shot_refs = 0
    for beat in beats.beats:
        route = routing.require_route(beat.beat_id)
        used_sources.update(route.allowed_source_ids)
        row = beat_evidence.get(beat.beat_id)
        refs = list(row.get("evidence_refs", [])) if row is not None else []
        route_has_analyzed_visuals = bool(route.allowed_source_ids) and all(
            source_has_visuals.get(source_id, False)
            for source_id in route.allowed_source_ids
        )
        source_level_visual_only_route = route_has_analyzed_visuals and all(
            not source_has_transcript.get(source_id, False)
            for source_id in route.allowed_source_ids
        )
        # Visual-only is a role for this beat, not a permanent property of the
        # source. A transcript-bearing source can still be used only for its
        # analyzed pixels when none of its supplied segments supports the claim.
        citationless_visual_route = not refs and route_has_analyzed_visuals
        if citationless_visual_route:
            citationless_visual_route_source_ids.update(
                route.allowed_source_ids
            )
        visual_only_route = (
            source_level_visual_only_route or citationless_visual_route
        )
        if visual_only_route:
            visual_only_route_beat_ids.append(beat.beat_id)
            # A transcript citation, including a semantically valid auxiliary
            # citation outside the route, supports prose only.  It never clears
            # the downstream pixel-validation obligation.
            pending_shot_validation_beat_ids.append(beat.beat_id)
        if not refs:
            if citationless_visual_route:
                # Script-first planning cannot cite shots.  An exclusive or
                # multi-source route with analyzed visuals may therefore carry
                # an explicit pending obligation even when the source also has
                # unrelated transcript segments: retrieval and VLM must validate
                # the pixels downstream.
                pass
            else:
                issues.append(f"beat_without_evidence:{beat.beat_id}")
        for ref in refs:
            source_id = evidence_sources.get(str(ref))
            if source_id is None:
                unsupported_refs += 1
            else:
                cited_sources.add(source_id)
                if source_id not in route.allowed_source_ids:
                    # Transcript citations support narration claims.  They do
                    # not widen the hard visual retrieval domain.
                    citations_outside_visual_route += 1
            if evidence_kinds.get(str(ref)) == "shot":
                initial_shot_refs += 1
    if unsupported_refs:
        issues.append(f"unknown_evidence_reference_count:{unsupported_refs}")
    chapter_refs = [str(ref) for chapter in story.chapters for ref in chapter.get("evidence_refs", [])]
    invalid_chapter_refs = sum(ref not in evidence_sources for ref in chapter_refs)
    if invalid_chapter_refs:
        issues.append(f"chapter_unknown_evidence_count:{invalid_chapter_refs}")
    initial_shot_refs += sum(evidence_kinds.get(ref) == "shot" for ref in chapter_refs)
    if planning_phase == "initial_script_first" and initial_shot_refs:
        issues.append(
            f"initial_plan_uses_shot_evidence_reference_count:{initial_shot_refs}"
        )
    brief = story.editorial_brief or {}
    if brief.get("user_instruction") != request.instruction:
        issues.append("editorial_brief_does_not_preserve_user_instruction")
    effective_required = tuple(
        request.required_source_ids
        if required_source_ids is None
        else required_source_ids
    )
    issues.extend(
        _source_usage_issues(
            request,
            used_sources,
            stage="global_plan",
            required_source_ids=effective_required,
        )
    )
    planning_evidence_sources = _planning_evidence_source_ids(
        evidence,
        routed_source_ids=used_sources,
        cited_source_ids=cited_sources,
        citationless_visual_route_source_ids=(
            citationless_visual_route_source_ids
        ),
        explicitly_routed_visual_source_ids=routed_visual_coverage_source_ids,
    )
    issues.extend(
        _source_usage_issues(
            request,
            planning_evidence_sources,
            stage="global_plan_evidence",
            required_source_ids=effective_required,
        )
    )
    if not narration_beat_text_matches(
        script.full_text,
        tuple(value.text for value in beats.beats),
    ):
        issues.append("unified_script_and_beats_differ")
    if (
        request.overrides["script"] is not None
        and request.material_feedback_policy == "locked_script"
    ):
        supplied = Path(request.overrides["script"]).read_text(encoding="utf-8-sig")
        if _normalized_text(supplied) != _normalized_text(script.full_text):
            issues.append("script_override_not_preserved")
    if request.material_feedback_policy == "adaptive":
        normalized_script = _normalized_text(script.full_text)
        for anchor in (
            request.script_anchor_claims
            if script_anchor_claims is None
            else script_anchor_claims
        ):
            if _normalized_text(anchor) not in normalized_script:
                issues.append("adaptive_script_anchor_missing:" + anchor)
    leaked_ids = [value.source_id for value in request.sources if value.source_id in script.full_text]
    if leaked_ids:
        issues.append("logical_source_id_leaked_into_narration")
    estimated_duration = _estimated_narration_duration(script.full_text, request.language)
    duration_estimate_method = "language-default-rate"
    if (
        planning_phase == "post_retrieval_capacity_repair"
        and isinstance(duration_calibration, Mapping)
    ):
        calibrated_duration = _calibrated_narration_duration(
            script.full_text,
            request.language,
            duration_calibration,
        )
        if calibrated_duration is None:
            issues.append("capacity_duration_calibration_invalid")
        else:
            estimated_duration = calibrated_duration
            duration_estimate_method = "observed-production-voice-rate"
    allowed_duration_delta = max(
        3.0,
        request.target_duration * NARRATION_DURATION_TOLERANCE_RATIO,
    )
    if (
        request.mode == "production"
        and abs(estimated_duration - request.target_duration) > allowed_duration_delta + 1e-6
    ):
        issues.append(
            "estimated_narration_duration_out_of_policy:"
            f"{estimated_duration:.3f}s versus {request.target_duration:.3f}s"
        )
    maximum_estimated_beat_duration = (
        TARGET_ESTIMATED_NARRATION_BEAT_DURATION_SECONDS
    )
    minimum_beat_count = math.ceil(request.target_duration / maximum_estimated_beat_duration)
    oversized_beats = [
        beat.beat_id
        for beat in beats.beats
        if _estimated_narration_duration(beat.text, request.language)
        > maximum_estimated_beat_duration + 1e-6
    ]
    # Narration units are semantic/spoken ownership boundaries, not physical
    # shot slots.  Atomic visual decomposition runs immediately after this
    # critic and may map one natural narration unit to several ordered visual
    # beats, so neither unit count nor whole-unit duration is a production gate.
    # Keep the legacy pacing measurements for audit only; no prose rewrite may
    # be requested merely to manufacture one narration row per future shot.
    logic_audit = audit_narrative_logic(
        tuple((beat.beat_id, beat.text) for beat in beats.beats),
        language=request.language,
    )
    logic_gate_applied = (
        request.mode == "production"
        and (
            request.overrides["script"] is None
            or request.material_feedback_policy == "adaptive"
        )
        and request.overrides["beats"] is None
    )
    if logic_gate_applied:
        issues.extend(
            _planning_narrative_logic_issues(
                logic_audit,
                planning_phase=planning_phase,
            )
        )
    subject_structure_issues = (
        _planning_subject_structure_issues(beats, routing)
        if logic_gate_applied
        else ()
    )
    issues.extend(subject_structure_issues)
    spoken_audit = audit_spoken_style(
        tuple((beat.beat_id, beat.text) for beat in beats.beats),
        language=request.language,
    )
    # A deterministic voice-over gate is authoritative only when the planner is
    # allowed to rewrite the narration.  Exact locked-script/beat overrides remain
    # user-owned; generated and adaptive scripts receive actionable critic feedback
    # and are retried by the normal bounded planning loop before TTS can start.
    spoken_style_gate_applied = (
        request.mode == "production"
        and (
            request.overrides["script"] is None
            or request.material_feedback_policy == "adaptive"
        )
        and request.overrides["beats"] is None
    )
    if spoken_style_gate_applied:
        issues.extend(spoken_style_issues(spoken_audit))
    metrics = {
        "beat_count": len(beats.beats),
        "chapter_count": len(story.chapters),
        "routed_source_count": len(used_sources),
        "cited_source_count": len(cited_sources),
        "input_source_count": len(request.sources),
        "source_usage_policy": request.source_usage_policy,
        "required_source_count": len(effective_required),
        "evidence_reference_count": sum(len(value.get("evidence_refs", [])) for value in story.beat_evidence),
        "unsupported_evidence_reference_count": unsupported_refs,
        "citation_source_outside_visual_route_count": (
            citations_outside_visual_route
        ),
        "visual_only_route_beat_count": len(visual_only_route_beat_ids),
        "visual_only_route_beat_ids": visual_only_route_beat_ids,
        "pending_shot_validation_beat_count": len(
            pending_shot_validation_beat_ids
        ),
        "pending_shot_validation_beat_ids": pending_shot_validation_beat_ids,
        "script_character_count": len(script.full_text),
        "target_duration": request.target_duration,
        "estimated_narration_duration": estimated_duration,
        "narration_duration_estimate_method": duration_estimate_method,
        "allowed_narration_duration_delta": allowed_duration_delta,
        "minimum_clip_sized_beat_count": minimum_beat_count,
        "maximum_estimated_beat_duration": maximum_estimated_beat_duration,
        "oversized_beat_count": len(oversized_beats),
        "clip_sized_narration_unit_gate_applied": False,
        "narration_visual_cardinality_independent": True,
        "planning_phase": planning_phase,
        "initial_plan_shot_evidence_reference_count": initial_shot_refs,
        "editorial_brief_preserves_user_instruction": (
            brief.get("user_instruction") == request.instruction
        ),
        "narrative_logic_gate_applied": False,
        "narrative_reasoning_quota_gate_applied": False,
        "narrative_lexical_metrics_advisory": True,
        "subject_structure_gate_applied": logic_gate_applied,
        "descriptive_narration_beat_count": logic_audit["descriptive_beat_count"],
        "maximum_descriptive_narration_beat_count": logic_audit[
            "maximum_descriptive_beat_count"
        ],
        "reasoning_narration_beat_count": logic_audit["reasoning_beat_count"],
        "required_reasoning_narration_beat_count": logic_audit[
            "required_reasoning_beat_count"
        ],
        "reasoning_narration_beat_ratio": logic_audit["reasoning_beat_ratio"],
        "narrative_opening_has_argument": logic_audit["opening_has_argument"],
        "narrative_ending_has_synthesis": logic_audit["closing_has_synthesis"],
        "subject_structure_issue_count": len(subject_structure_issues),
        "subject_structure_issue_beat_ids": [
            value.split(":", 2)[1]
            for value in subject_structure_issues
        ],
        "spoken_style": {
            "policy_version": spoken_audit["policy_version"],
            "applicable": spoken_audit["applicable"],
            "gate_applied": spoken_style_gate_applied,
            "gate_passed": (
                spoken_audit["gate_passed"]
                if spoken_style_gate_applied
                else True
            ),
            "issue_codes": list(spoken_audit["issue_codes"]),
            "metrics": dict(spoken_audit["metrics"]),
        },
    }
    return PlanningCriticReport(
        project_id=request.project_id,
        request_fingerprint=request.fingerprint,
        corpus_fingerprint=corpus.fingerprint,
        story_plan_fingerprint=story.fingerprint,
        beats_fingerprint=narrative_beats_fingerprint(beats),
        routing_fingerprint=routing.fingerprint,
        attempt=attempt,
        gate_passed=not issues,
        issues=tuple(issues),
        metrics=metrics,
        provider_mode=request.mode,
    )


def _planning_narrative_logic_issues(
    audit: Mapping[str, Any],
    *,
    planning_phase: str,
) -> tuple[str, ...]:
    """Keep lexical narrative heuristics advisory in every planning phase."""

    issues = narrative_logic_issues(dict(audit))
    if planning_phase not in {
        "initial_script_first",
        "post_retrieval_capacity_repair",
    }:
        raise ValueError(f"unsupported planning phase: {planning_phase}")
    return issues


def _planning_subject_structure_issues(
    beats: NarrativeBeatDocument,
    routing: BeatSourceRoutingPlan,
) -> tuple[str, ...]:
    """Reject a cross-source detour embedded inside one exclusive subject run.

    A true multi-source transition between two beats routed exclusively to the
    same source is not a semantic chapter boundary.  ``multi_source`` with a
    minimum of one is only an alternatives pool (including supplemental route
    widening), so it must not authorize or trigger this structural judgment.
    The planning-contract issue is retryable by the normal complete-plan path.
    """

    issues: list[str] = []
    ordered_beats = beats.beats
    for index in range(1, len(ordered_beats) - 1):
        beat = ordered_beats[index]
        if beat.type != "narrative_transition":
            continue
        current = routing.require_route(beat.beat_id)
        previous_beat = ordered_beats[index - 1]
        next_beat = ordered_beats[index + 1]
        previous = routing.require_route(previous_beat.beat_id)
        following = routing.require_route(next_beat.beat_id)
        if (
            current.routing_mode != "multi_source"
            or getattr(current, "minimum_distinct_source_count", 1) <= 1
            or previous.routing_mode != "exclusive"
            or following.routing_mode != "exclusive"
            or frozenset(previous.allowed_source_ids)
            != frozenset(following.allowed_source_ids)
        ):
            continue
        exclusive_sources = ",".join(previous.allowed_source_ids)
        issues.append(
            "planning_structure_multi_source_transition_sandwiched_by_same_"
            f"exclusive_route:{beat.beat_id}:previous={previous_beat.beat_id};"
            f"next={next_beat.beat_id};exclusive_source_ids={exclusive_sources};"
            "move the transition to a semantic subject boundary or keep it "
            "within the surrounding subject without later-subject mechanisms"
        )
    return tuple(issues)


def build_agent_critic(
    request: AutonomousEditRequest,
    output: Path,
    *,
    required_source_ids: Sequence[str] | None = None,
) -> dict[str, Any]:
    planning = load_autonomous_artifact(
        output / "planning_critic.json", PlanningCriticReport
    )
    technical = load_multi_source_qc_report(output / "multi_source_qc_report.json")
    semantic = load_semantic_qc(output / "multi_source_semantic_qc.json")
    issues: list[str] = []
    if not planning.gate_passed:
        issues.append("planning_critic_failed")
    if not technical.gate_passed:
        issues.append("technical_qc_failed")
    if not semantic.gate_passed:
        issues.append("semantic_qc_failed")
    used = list(technical.source_usage["actually_used_source_ids"])
    audited_required = _effective_required_source_ids(output, request)
    effective_required = tuple(
        audited_required if required_source_ids is None else required_source_ids
    )
    if effective_required != audited_required:
        raise ValueError("agent critic required source contract changed")
    contract = load_json(output / REQUIRED_SOURCE_CONTRACT_PATH)
    issues.extend(
        _source_usage_issues(
            request,
            used,
            stage="final_edit",
            required_source_ids=effective_required,
        )
    )
    final_path = output / "media_production" / "final.mp4"
    if not final_path.is_file() or final_path.stat().st_size <= 0:
        issues.append("final_media_missing")
    payload = {
        "schema_version": "1.0.0",
        "project_id": request.project_id,
        "mode": request.mode,
        "fixture": request.mode == "fixture",
        "request_fingerprint": request.fingerprint,
        "planning_critic_fingerprint": planning.fingerprint,
        "technical_qc_fingerprint": technical.fingerprint,
        "semantic_qc_fingerprint": semantic.fingerprint,
        "used_source_ids": used,
        "unique_source_count": len(used),
        "source_usage_policy": request.source_usage_policy,
        "required_source_ids": list(effective_required),
        "required_source_contract_fingerprint": contract["fingerprint"],
        "gate_passed": not issues,
        "issues": issues,
        "repair_policy": {
            "planning_attempt_limit": MAX_PLANNING_ATTEMPTS,
            "edit_attempt_limit": MAX_EDIT_ATTEMPTS,
            "transient_provider_retry_limit": MAX_TRANSIENT_PROVIDER_RETRIES,
            "total_transient_provider_retry_limit": MAX_TOTAL_TRANSIENT_PROVIDER_RETRIES,
            "transient_provider_retry_delay_seconds": TRANSIENT_PROVIDER_RETRY_DELAY_SECONDS,
            "transient_provider_circuit_cooldown_seconds": TRANSIENT_PROVIDER_CIRCUIT_COOLDOWN_SECONDS,
            "evidence_capacity_revision_limit": MAX_EVIDENCE_CAPACITY_REPAIRS,
            "evidence_capacity_history_entry_limit": (
                MAX_EVIDENCE_CAPACITY_HISTORY_ENTRIES
            ),
            "quality_gate_relaxation_allowed": False,
            "route_relaxation_allowed": False,
        },
    }
    payload["fingerprint"] = fingerprint(payload)
    return payload


def _source_usage_issues(
    request: AutonomousEditRequest,
    used_source_ids: Sequence[str] | set[str],
    *,
    stage: str,
    required_source_ids: Sequence[str] | None = None,
) -> list[str]:
    """Apply the request-level source contract without forcing irrelevant footage."""

    used = set(used_source_ids)
    available = {value.source_id for value in request.sources}
    issues: list[str] = []
    unknown = sorted(used - available)
    if unknown:
        issues.append(f"{stage}_uses_unknown_sources:" + ",".join(unknown))
    if not used:
        issues.append(f"{stage}_uses_no_sources")
    required = (
        request.required_source_ids
        if required_source_ids is None
        else tuple(required_source_ids)
    )
    missing = sorted(set(required) - used)
    if missing:
        issues.append(f"{stage}_missing_required_sources:" + ",".join(missing))
    return issues


def _planning_evidence_source_ids(
    evidence: Sequence[SourceEvidencePack],
    *,
    routed_source_ids: Sequence[str] | set[str],
    cited_source_ids: Sequence[str] | set[str],
    citationless_visual_route_source_ids: Sequence[str] | set[str] = (),
    explicitly_routed_visual_source_ids: Sequence[str] | set[str] = (),
) -> set[str]:
    """Count citation or an explicit analyzed-pixel obligation as coverage.

    Initial script-first planning deliberately forbids shot references.  A source
    used visually for a beat may have no supporting supplied transcript even when
    it contains other transcript segments.  Count that route only when the caller
    has identified the beat as citationless and the source has analyzed shots.
    Shot-level semantic and capacity gates still run later.
    """

    routed = set(routed_source_ids)
    covered = set(cited_source_ids)
    visual_only = {
        pack.source_id
        for pack in evidence
        if not pack.segments and bool(pack.shots)
    }
    analyzed = {pack.source_id for pack in evidence if bool(pack.shots)}
    citationless_visual = set(citationless_visual_route_source_ids)
    explicitly_visual = set(explicitly_routed_visual_source_ids)
    covered.update(routed & visual_only)
    covered.update(routed & analyzed & citationless_visual)
    covered.update(routed & analyzed & explicitly_visual)
    return covered


def inspect_agent_run(output_root: Path | str) -> dict[str, Any]:
    output = Path(output_root).expanduser().resolve()
    request = load_autonomous_artifact(output / "request.json", AutonomousEditRequest)
    manifest = load_autonomous_artifact(output / "agent_run_manifest.json", AgentRunManifest)
    return {
        "project_id": request.project_id,
        "mode": request.mode,
        "status": manifest.status,
        "current_stage": manifest.current_stage,
        "source_count": len(request.sources),
        "source_usage_policy": request.source_usage_policy,
        "target_duration": request.target_duration,
        "language": request.language,
        "style": request.style,
        "stages": dict(manifest.stages),
        "gates": dict(manifest.gate_summary) if manifest.gate_summary else None,
        "final_media_path": str(output / "media_production" / "final.mp4"),
        "review_path": str(output / "review"),
        "error": manifest.error,
    }


def _narrative_row(value: Mapping[str, Any]) -> dict[str, Any]:
    return {
        key: value[key]
        for key in (
            "beat_id", "text", "type", "entities", "time_period",
            "visual_requirements", "visual_support_requirement", "importance",
        )
    }


def _read_optional_text(value: str | None) -> str | None:
    if value is None:
        return None
    path = Path(value)
    if not path.is_file():
        raise FileNotFoundError(f"script override does not exist: {path}")
    result = path.read_text(encoding="utf-8-sig").strip()
    if not result:
        raise ValueError("script override must not be empty")
    return result


def _load_optional_beats(value: str | None) -> NarrativeBeatDocument | None:
    if value is None:
        return None
    return NarrativeBeatDocument.from_dict(load_json(value))


def _build_locked_script_beats(
    script: str,
    *,
    language: str,
) -> NarrativeBeatDocument:
    """Split a user-authored script into immutable clip-sized planning beats.

    The planning model remains responsible for evidence, routing, and visual
    semantics. This local pass only establishes stable IDs and a hard duration
    boundary so long-form planning can be safely chunked without rewriting the
    user's narration.
    """

    text = str(script).strip()
    if not text:
        raise ValueError("locked script must not be empty")
    if language.casefold().startswith("zh"):
        parts = _split_zh_script_beats(text, maximum_units=33)
    else:
        parts = _split_word_script_beats(text, maximum_words=19)
    parts = _bind_segments_losslessly(text, parts)
    rows = [
        {
            "beat_id": f"beat_{index:04d}",
            "text": value,
            "type": "narrative_transition",
            "entities": {"people": [], "locations": [], "events": []},
            "time_period": "contemporary",
            "visual_requirements": {
                "required_entities": [],
                "required_actions": [],
                "preferred_scene_types": [],
                "negative_constraints": [],
            },
            "visual_support_requirement": "contextual_support_allowed",
            "importance": 0.85,
        }
        for index, value in enumerate(parts, start=1)
    ]
    document = NarrativeBeatDocument.from_dict(
        {
            "schema_version": "1.1.0",
            "source_script": text,
            "planner": {
                "type": "locked_script_duration_segmenter",
                "version": AGENT_ORCHESTRATION_VERSION,
                "language": language,
            },
            "beats": rows,
        }
    )
    if (
        document.source_script != text
        or "".join(value.text for value in document.beats) != text
    ):
        raise ValueError("locked script segmentation did not preserve the supplied script")
    return document


def _bind_segments_losslessly(text: str, parts: Sequence[str]) -> list[str]:
    """Restore exact boundary characters removed by a semantic splitter."""

    if not parts:
        raise ValueError("lossless segmentation requires at least one part")
    output: list[str] = []
    cursor = 0
    for raw_part in parts:
        part = str(raw_part)
        if not part:
            raise ValueError("lossless segmentation part must not be empty")
        start = text.find(part, cursor)
        if start < 0:
            raise ValueError("segmentation part is not an ordered source substring")
        boundary = text[cursor:start]
        if boundary:
            if output:
                output[-1] += boundary
            else:
                part = boundary + part
        output.append(part)
        cursor = start + len(str(raw_part))
    if cursor < len(text):
        output[-1] += text[cursor:]
    if "".join(output) != text:
        raise ValueError("segmentation boundary restoration was not exact")
    return output


def _split_zh_script_beats(value: str, *, maximum_units: int) -> list[str]:
    paragraphs = [part.strip() for part in re.split(r"[\r\n]+", value) if part.strip()]
    return [
        beat
        for paragraph in paragraphs
        for beat in _split_zh_paragraph_balanced(
            paragraph,
            maximum_units=maximum_units,
        )
    ]


def _split_zh_paragraph_balanced(
    value: str,
    *,
    maximum_units: int,
) -> list[str]:
    minimum_units = 14
    remaining = value.strip()
    remaining_parts = max(1, math.ceil(_alphanumeric_units(remaining) / 30))
    output: list[str] = []
    while remaining_parts > 1:
        units = _alphanumeric_units(remaining)
        desired = round(units / remaining_parts)
        minimum = max(minimum_units, units - maximum_units * (remaining_parts - 1))
        maximum = min(maximum_units, units - minimum_units * (remaining_parts - 1))
        boundary = _preferred_zh_boundary(
            remaining,
            desired_units=desired,
            minimum_units=minimum,
            maximum_units=maximum,
        )
        output.append(remaining[:boundary].strip())
        remaining = remaining[boundary:].strip()
        remaining_parts -= 1
    if remaining:
        output.append(remaining)
    return output


def _preferred_zh_boundary(
    value: str,
    *,
    desired_units: int,
    minimum_units: int,
    maximum_units: int,
) -> int:
    candidates: list[tuple[int, int, int]] = []
    units = 0
    for index, character in enumerate(value, start=1):
        units += int(character.isalnum())
        if (
            character in "，。！？；!?;：:、"
            and minimum_units <= units <= maximum_units
        ):
            strength = 0 if character in "。！？!?；;" else (2 if character == "、" else 1)
            candidates.append((abs(units - desired_units), strength, index))
    if candidates:
        return min(candidates)[2]

    units = 0
    for index, character in enumerate(value, start=1):
        units += int(character.isalnum())
        if units >= min(max(desired_units, minimum_units), maximum_units):
            while index < len(value) and not value[index].isalnum():
                index += 1
            return index
    raise ValueError("unable to locate a valid locked-script beat boundary")


def _split_word_script_beats(value: str, *, maximum_words: int) -> list[str]:
    words = value.split()
    return [
        " ".join(words[offset : offset + maximum_words])
        for offset in range(0, len(words), maximum_words)
    ]


def _alphanumeric_units(value: str) -> int:
    return sum(character.isalnum() for character in value)


def _materialize_source(source: Path, destination: Path, expected_sha256: str) -> str:
    source = source.expanduser().resolve()
    destination = destination.expanduser().resolve()
    if not source.is_file():
        raise FileNotFoundError(source)
    if destination.is_file() and sha256_file(destination) == expected_sha256:
        return "reused"
    destination.parent.mkdir(parents=True, exist_ok=True)
    partial = destination.with_name(f".{destination.name}.partial")
    partial.unlink(missing_ok=True)
    method = "hardlink"
    try:
        os.link(source, partial)
    except OSError:
        method = "copy"
        shutil.copy2(source, partial)
    if sha256_file(partial) != expected_sha256:
        partial.unlink(missing_ok=True)
        raise ValueError(f"materialized source hash mismatch: {source}")
    os.replace(partial, destination)
    return method


def _source_analysis_inventory(
    output: Path,
    spec: RealMultiSourceProjectSpec,
    request: AutonomousEditRequest,
    ffprobe: Path,
) -> list[dict[str, Any]]:
    request_sources = {value.source_id: value for value in request.sources}
    rows: list[dict[str, Any]] = []
    for source in spec.sources:
        requested = request_sources[source.source_id]
        video = (output / Path(*source.video_path.split("/"))).resolve()
        probe = probe_video(video, str(ffprobe), landscape_only=True)
        source_dir = output / "sources" / source.source_id
        completed = all(
            (source_dir / name).is_file()
            for name in (
                "stage_state.json",
                "transcript.json",
                "shot_catalog.json",
                "semantic_shot_catalog.json",
            )
        )
        scene_log = source_dir / "scene_changes.txt"
        estimated_shots = None
        if scene_log.is_file():
            estimated_shots = 1 + sum(
                1
                for line in scene_log.read_text(
                    encoding="utf-8", errors="replace"
                ).splitlines()
                if line.startswith("frame:")
            )
        rows.append(
            {
                "source_id": source.source_id,
                "display_name": source.display_name,
                "duration_seconds": round(float(probe["duration"]), 3),
                "file_size_bytes": int(requested.file_size),
                "sha256": requested.sha256,
                "estimated_detected_shots": estimated_shots,
                "transcript_excerpts": _source_analysis_transcript_excerpts(
                    source_dir / "transcript.json"
                ),
                "analysis_completed": completed,
            }
        )
    return rows


def _completed_source_analysis_plans(
    output: Path,
    source_rows: Sequence[Mapping[str, Any]],
    spec: RealMultiSourceProjectSpec,
) -> dict[str, dict[str, Any]]:
    """Recover the exact budgets already executed by completed sources.

    The per-source stage checkpoint is the authoritative execution record.  An
    aggregate budget artifact is request-scoped and may legitimately be
    replaced when adaptive material is appended, so it cannot be the sole
    source of truth for completed inputs.
    """

    known = {value.source_id for value in spec.sources}
    plans: dict[str, dict[str, Any]] = {}
    for row in source_rows:
        source_id = str(row.get("source_id") or "")
        if source_id not in known or not bool(row.get("analysis_completed")):
            continue
        state_path = output / "sources" / source_id / "stage_state.json"
        if not state_path.is_file():
            continue
        state = load_json(state_path)
        if not isinstance(state, Mapping):
            continue
        declared = state.get("fingerprint")
        identity = {key: value for key, value in state.items() if key != "fingerprint"}
        if declared != fingerprint(identity) or state.get("source_id") != source_id:
            continue
        config = state.get("analysis_config")
        if not isinstance(config, Mapping):
            continue
        mode = str(config.get("budget_decision") or "")
        if mode not in {"full", "bounded_uniform"}:
            # Older/default checkpoints without a backend budget still resume
            # through the ingestor's unchanged default configuration.
            continue
        try:
            max_shots = int(config.get("max_shots"))
        except (TypeError, ValueError):
            continue
        if not SOURCE_ANALYSIS_MIN_SHOTS <= max_shots <= SOURCE_ANALYSIS_MAX_SHOTS:
            continue
        plans[source_id] = {
            "source_id": source_id,
            "analysis_mode": mode,
            "max_shots": max_shots,
            "reason": "preserved executed budget from completed source checkpoint",
        }
    return plans


def _download_ready_source_analysis_reusable(
    output: Path,
    request: AutonomousEditRequest,
    spec: RealMultiSourceProjectSpec,
) -> bool:
    """Recognize a complete acquisition-overlap generation on a fresh run.

    A fresh ``run`` normally passes ``resume=False`` so unrelated stale files
    cannot silently become inputs. Download-aware acquisition is the one
    intentional exception: it finishes and binds every per-source checkpoint
    to the final request before the regular Analyze stage starts.
    """

    audit_path = output / "source_analysis_overlap.json"
    if not audit_path.is_file():
        return False
    audit = load_json(audit_path)
    if not isinstance(audit, Mapping):
        return False
    identity = {key: value for key, value in audit.items() if key != "fingerprint"}
    if (
        audit.get("fingerprint") != fingerprint(identity)
        or audit.get("policy_version")
        != DOWNLOAD_READY_SOURCE_ANALYSIS_POLICY_VERSION
        or audit.get("status") != "completed"
        or audit.get("final_request_fingerprint") != request.fingerprint
    ):
        return False

    expected_ids = [value.source_id for value in spec.sources]
    expected_set = set(expected_ids)
    if (
        set(str(value) for value in audit.get("queued_source_ids", ()))
        != expected_set
        or set(str(value) for value in audit.get("completed_source_ids", ()))
        != expected_set
    ):
        return False
    try:
        audit_plans = _validated_source_analysis_plans(audit.get("plans"), spec)
    except (TypeError, ValueError):
        return False
    if set(audit_plans) != expected_set:
        return False

    for source_id in expected_ids:
        state_path = output / "sources" / source_id / "stage_state.json"
        if not state_path.is_file():
            return False
        state = load_json(state_path)
        if not isinstance(state, Mapping):
            return False
        state_identity = {
            key: value for key, value in state.items() if key != "fingerprint"
        }
        config = state.get("analysis_config")
        plan = audit_plans[source_id]
        if (
            state.get("fingerprint") != fingerprint(state_identity)
            or state.get("source_id") != source_id
            or not isinstance(config, Mapping)
            or config.get("budget_decision") != plan["analysis_mode"]
        ):
            return False
        try:
            max_shots = int(config.get("max_shots"))
        except (TypeError, ValueError):
            return False
        if max_shots != plan["max_shots"]:
            return False
    return True


def _source_analysis_transcript_excerpts(path: Path) -> list[dict[str, Any]]:
    if not path.is_file():
        return []
    payload = load_json(path)
    segments = payload.get("segments") if isinstance(payload, Mapping) else None
    if not isinstance(segments, list) or not segments:
        return []
    count = min(5, len(segments))
    indices = (
        [len(segments) // 2]
        if count == 1
        else [round(index * (len(segments) - 1) / (count - 1)) for index in range(count)]
    )
    rows: list[dict[str, Any]] = []
    for index in indices:
        value = segments[index]
        if not isinstance(value, Mapping):
            continue
        rows.append(
            {
                "start": float(value.get("start") or 0.0),
                "end": float(value.get("end") or 0.0),
                "text": str(value.get("text") or "").strip()[:240],
            }
        )
    return rows


def _source_analysis_material_context(output: Path) -> dict[str, Any]:
    path = output / "material_feedback_report.json"
    if not path.is_file():
        return {"available": False, "supplement_queries": []}
    payload = load_json(path)
    if not isinstance(payload, Mapping):
        return {"available": False, "supplement_queries": []}
    return {
        "available": True,
        "round": int(payload.get("round") or 0),
        "report_fingerprint": str(payload.get("fingerprint") or ""),
        "revision_strategy": str(payload.get("revision_strategy") or "")[:1200],
        "supplement_queries": [
            {
                "beat_ids": [str(item) for item in value.get("beat_ids", ())],
                "query": str(value.get("query") or "")[:240],
            }
            for value in payload.get("supplement_queries", ())
            if isinstance(value, Mapping)
        ],
    }


def _validated_source_analysis_plans(
    values: Any,
    spec: RealMultiSourceProjectSpec,
) -> dict[str, dict[str, Any]]:
    if not isinstance(values, list):
        raise ValueError("source analysis budget plans must be an array")
    known = {value.source_id for value in spec.sources}
    plans: dict[str, dict[str, Any]] = {}
    for raw in values:
        if not isinstance(raw, Mapping):
            raise ValueError("source analysis budget plan must be an object")
        source_id = str(raw.get("source_id") or "")
        mode = str(raw.get("analysis_mode") or "")
        try:
            max_shots = int(raw.get("max_shots"))
        except (TypeError, ValueError) as exc:
            raise ValueError("source analysis max_shots must be an integer") from exc
        if source_id not in known or source_id in plans:
            raise ValueError(f"invalid or duplicate source analysis budget ID: {source_id}")
        if mode not in {"full", "bounded_uniform"}:
            raise ValueError(f"invalid source analysis mode for {source_id}: {mode}")
        if not 24 <= max_shots <= 240:
            raise ValueError(f"source analysis max_shots is outside [24, 240]: {source_id}")
        plans[source_id] = {
            "source_id": source_id,
            "analysis_mode": mode,
            "max_shots": max_shots,
            "reason": str(raw.get("reason") or "").strip(),
        }
        if not plans[source_id]["reason"]:
            raise ValueError(f"source analysis budget reason is empty: {source_id}")
    return plans


def _source_analysis_decision_scope() -> dict[str, Any]:
    return {
        "policy_version": SOURCE_ANALYSIS_BUDGET_POLICY_VERSION,
        "allowed_modes": ["full", "bounded_uniform"],
        "min_shots": SOURCE_ANALYSIS_MIN_SHOTS,
        "max_shots": SOURCE_ANALYSIS_MAX_SHOTS,
        "sampling_executor": "uniform-whole-source-v1",
        "may_change_sources": False,
        "may_change_script": False,
        "may_change_quality_or_evidence_gates": False,
    }


def _normalized_text(value: str) -> str:
    return "".join(character.casefold() for character in value if character.isalnum())


def _contains_protected_anchor_claim(
    text: str, anchor_claims: Sequence[str]
) -> bool:
    """Distinguish an immutable claim from a short required-entity anchor."""

    normalized_text = _normalized_text(text)
    if not normalized_text:
        return False
    return any(
        normalized_anchor in normalized_text
        and len(normalized_anchor) / len(normalized_text) >= 0.5 - 1e-9
        for normalized_anchor in (
            _normalized_text(value) for value in anchor_claims
        )
        if normalized_anchor
    )


def _framework_remove_exhausted_unanchored_detail(
    decision: Mapping[str, Any],
    *,
    round_index: int,
    maximum_rounds: int,
    anchor_claims: Sequence[str] = (),
) -> dict[str, Any]:
    """Turn a false manual blocker into a bounded, auditable clause removal.

    The model may conservatively call a visual child's subject a protected
    anchor even when the executor has proved that the owning narration unit
    contains no user/script anchor.  Once all acquisition rounds and Top-K
    search are exhausted, keeping that optional unsupported clause makes a
    production permanently impossible without protecting any user intent.

    This authority is intentionally narrow: the failed child must have zero
    accepted capacity, be a minority exact substring of a larger narration
    unit, and have no protected anchor.  The Writer still performs the edit;
    fresh visual decomposition, retrieval, VLM, and assignment gates then
    validate the revised plan normally.
    """

    result = dict(decision)
    search = result.get("candidate_search")
    fragment = str(result.get("text") or "")
    narration = str(result.get("narration_text") or "")
    normalized_fragment = _normalized_text(fragment)
    normalized_narration = _normalized_text(narration)
    allowed_source_ids = [
        str(value) for value in result.get("allowed_source_ids", ()) if str(value)
    ]
    required_distinct = int(result.get("required_distinct_source_count") or 1)
    eligible = (
        str(result.get("action") or "")
        in {"manual_resolution", "acquire_material", "acquire_and_adapt"}
        and round_index >= maximum_rounds
        and str(result.get("capacity_analysis_kind") or "")
        == "independent_beat_capacity"
        and str(result.get("visual_support_requirement") or "")
        == "contextual_support_allowed"
        and float(result.get("eligible_capacity") or 0.0) <= 1e-6
        and float(result.get("shortfall") or 0.0) > 1e-6
        and isinstance(search, Mapping)
        and search.get("top_k_exhausted") is True
        and int(search.get("accepted_candidate_count") or 0) == 0
        and bool(normalized_fragment)
        and fragment in narration
        and len(normalized_fragment) < 0.5 * len(normalized_narration)
        and len(allowed_source_ids) >= required_distinct
    )
    if not eligible:
        return result
    result.update(
        {
            "action": "adapt_script",
            "reason": (
                "Framework-authorized removal of the exact unsupported atomic "
                "fragment at the final acquisition decision after bounded candidate "
                "search still found zero legal shots. Any protected anchor wholly "
                "inside that fragment is waived only for this removal."
            ),
            "youtube_query": "",
            "target_source_ids": allowed_source_ids,
            "target_beat_type": "",
            "preserve_text_exactly": False,
            "adaptation_goal": "remove_unsupported_detail",
            "required_removed_text_fragments": [fragment],
            "framework_authority_override": (
                "terminal_unsupported_atomic_fragment_removal_v2"
            ),
        }
    )
    return result


def _material_feedback_source_previews(
    evidence: Any,
    *,
    query_texts: Sequence[str],
) -> dict[str, Any]:
    """Expose a small, relevance-sorted source preview for safe rerouting.

    Source IDs and generic filenames are not enough for the material controller
    to discover that an already analyzed source contains useful contextual
    footage. These excerpts are advisory only: the selected route still goes
    through semantic ranking, VLM validation, quality checks, and assignment.
    """

    query_terms = {
        token.casefold()
        for text in query_texts
        for token in re.findall(r"[A-Za-z0-9]{4,}", text)
    }

    def ranked(
        rows: Sequence[Mapping[str, Any]], field: str, limit: int
    ) -> list[dict[str, str]]:
        candidates: list[tuple[tuple[int, int], Mapping[str, Any]]] = []
        for index, row in enumerate(rows):
            value = str(row.get(field) or "").strip()
            if not value:
                continue
            terms = {
                token.casefold()
                for token in re.findall(r"[A-Za-z0-9]{4,}", value)
            }
            candidates.append(((-len(query_terms.intersection(terms)), index), row))
        candidates.sort(key=lambda item: item[0])
        result: list[dict[str, str]] = []
        for _, row in candidates[:limit]:
            value = " ".join(str(row.get(field) or "").split())
            result.append(
                {
                    "qualified_id": str(row.get("qualified_id") or ""),
                    field: value[:480 if field == "text" else 320],
                }
            )
        return result

    return {
        "transcript_previews": ranked(evidence.segments, "text", 2),
        "visual_previews": ranked(evidence.shots, "description", 3),
        "preview_role": (
            "routing hints only; all selected shots remain subject to semantic, "
            "VLM, quality, subtitle, duration, and duplicate gates"
        ),
    }


def _framework_reroute_exhausted_contextual_manual(
    decision: Mapping[str, Any],
    *,
    source_inventory: Sequence[Mapping[str, Any]],
) -> dict[str, Any]:
    """Try one evidence-ranked existing route before requiring manual work.

    This does not accept a shot or weaken a gate. It only exposes a previously
    untried, lexically relevant clean source to the normal semantic/VLM path
    when the visual contract explicitly permits contextual support.
    """

    result = dict(decision)
    search = result.get("candidate_search")
    if not (
        str(result.get("action") or "") == "manual_resolution"
        and str(result.get("visual_support_requirement") or "")
        == "contextual_support_allowed"
        and str(result.get("capacity_analysis_kind") or "")
        == "independent_beat_capacity"
        and float(result.get("eligible_capacity") or 0.0) <= 1e-6
        and isinstance(search, Mapping)
        and search.get("top_k_exhausted") is True
        and int(search.get("accepted_candidate_count") or 0) == 0
    ):
        return result

    stop_words = {
        "about", "after", "before", "being", "could", "from", "have",
        "into", "offered", "their", "there", "these", "they", "this",
        "those", "through", "while", "with", "would",
    }
    query_terms = {
        token.casefold()
        for token in re.findall(
            r"[A-Za-z0-9]{4,}",
            str(result.get("text") or ""),
        )
        if token.casefold() not in stop_words
    }
    if not query_terms:
        return result
    current_route = {
        str(value) for value in result.get("allowed_source_ids", ()) if str(value)
    }
    document_frequency = {term: 0 for term in query_terms}
    rows: list[tuple[Mapping[str, Any], set[str], bool]] = []
    for source in source_inventory:
        preview_text = " ".join(
            str(value.get("text") or "")
            for value in source.get("transcript_previews", ())
            if isinstance(value, Mapping)
        )
        visual_rows = [
            value
            for value in source.get("visual_previews", ())
            if isinstance(value, Mapping)
        ]
        preview_text += " " + " ".join(
            str(value.get("description") or "") for value in visual_rows
        )
        terms = {
            token.casefold()
            for token in re.findall(r"[A-Za-z0-9]{4,}", preview_text)
        }
        clean_visual = any(
            "burned-in narration subtitles"
            not in str(value.get("description") or "").casefold()
            for value in visual_rows
        )
        rows.append((source, terms, clean_visual))
        for term in query_terms.intersection(terms):
            document_frequency[term] += 1

    ranked: list[tuple[float, str]] = []
    for source, terms, clean_visual in rows:
        source_id = str(source.get("source_id") or "")
        if not source_id or source_id in current_route or not clean_visual:
            continue
        overlap = query_terms.intersection(terms)
        if not overlap:
            continue
        score = sum(
            1.0 / max(1, document_frequency[term]) for term in overlap
        )
        ranked.append((score, source_id))
    ranked.sort(key=lambda item: (-item[0], item[1]))
    if not ranked:
        return result
    required_distinct = int(result.get("required_distinct_source_count") or 1)
    selected = [source_id for _, source_id in ranked[:required_distinct]]
    if len(selected) < required_distinct:
        return result
    result.update(
        {
            "action": "reroute_only",
            "reason": (
                "Framework-selected a previously untried contextual source from "
                "the audited source previews; downstream semantic, VLM, quality, "
                "subtitle, duration, and duplicate gates remain unchanged."
            ),
            "youtube_query": "",
            "target_source_ids": selected,
            "target_beat_type": "",
            "preserve_text_exactly": True,
            "adaptation_goal": "",
            "required_removed_text_fragments": [],
            "framework_authority_override": (
                "exhausted_contextual_existing_source_reroute_v1"
            ),
            "framework_contextual_route_score": round(ranked[0][0], 6),
        }
    )
    return result


def _adaptation_scope_uses_current_policy(value: Mapping[str, Any]) -> bool:
    """Bind reusable route-only plans to the policy that produced them."""

    if value.get("policy_version") != SCRIPT_ADAPTATION_AUTHORITY_VERSION:
        return False
    return (
        value.get("mode") != "capacity_route_preflight"
        or value.get("capacity_route_preflight_policy_version")
        == CAPACITY_ROUTE_PREFLIGHT_POLICY_VERSION
    )


def _material_feedback_report_uses_current_policy(
    value: Any,
    *,
    capacity_report_fingerprint: str,
    material_acquisition_authorized: bool | None = None,
    decision_provider_identity: Mapping[str, Any] | None = None,
) -> bool:
    """Reject a root report made by an older editorial decision contract."""

    if isinstance(value, Mapping):
        decision_input = value.get("decision_input") or {}
        infeasible_by_id = {
            str(row.get("beat_id") or ""): row
            for row in decision_input.get("infeasible_beats", ())
            if isinstance(row, Mapping)
        }
        for decision in value.get("decisions", ()):
            if not isinstance(decision, Mapping) or decision.get("adaptation_goal") != "atomic_montage":
                continue
            capacity = infeasible_by_id.get(str(decision.get("beat_id") or ""), {})
            contract = atomic_visual_rebind_feedback_row(
                decision_input.get("current_plan") or {}, capacity
            )
            if not is_machine_checkable_atomic_visual_rebind_decision(
                {**decision, "accepted_qualified_shot_ids": capacity.get("accepted_qualified_shot_ids", ())},
                contract,
            ):
                return False
    return (
        isinstance(value, Mapping)
        and value.get("capacity_report_fingerprint")
        == capacity_report_fingerprint
        and value.get("decision_policy_version")
        == MATERIAL_FEEDBACK_DECISION_POLICY_VERSION
        and (
            material_acquisition_authorized is None
            or value.get("material_acquisition_authorized")
            is material_acquisition_authorized
        )
        and (
            decision_provider_identity is None
            or value.get("decision_provider") == dict(decision_provider_identity)
        )
    )


def _script_adaptation_scope(
    *,
    mode: str,
    editable_beat_ids: Sequence[str],
    maximum_total_change_ratio: float,
    maximum_per_beat_change_ratio: float,
    visual_support_reclassification_beat_ids: Sequence[str] = (),
    mergeable_beat_ids: Sequence[str] = (),
    frozen_merge_windows: Sequence[Mapping[str, Any]] = (),
    joint_rewrite_groups: Sequence[Mapping[str, Any]] = (),
    cross_unit_duplicate_visual_obligation_groups: Sequence[
        Mapping[str, Any]
    ] = (),
    enforce_character_change_limits: bool = False,
    preserve_anchor_order: bool = True,
    authorized_anchor_removal_fragments: Sequence[str] = (),
) -> dict[str, Any]:
    mergeable = [str(value) for value in mergeable_beat_ids]
    return {
        "policy_version": SCRIPT_ADAPTATION_AUTHORITY_VERSION,
        "mode": mode,
        "editable_beat_ids": [str(value) for value in editable_beat_ids],
        "maximum_total_change_ratio": float(maximum_total_change_ratio),
        "maximum_per_beat_change_ratio": float(maximum_per_beat_change_ratio),
        "enforce_character_change_limits": bool(enforce_character_change_limits),
        "character_change_metrics_role": (
            "legacy_hard_gate"
            if enforce_character_change_limits
            else "audit_only"
        ),
        "may_change_beat_order": False,
        "may_add_or_delete_beats": bool(mergeable),
        "may_merge_adjacent_beats": bool(mergeable),
        "mergeable_beat_ids": mergeable,
        "frozen_merge_windows": [dict(value) for value in frozen_merge_windows],
        "joint_rewrite_groups": [dict(value) for value in joint_rewrite_groups],
        "cross_unit_duplicate_visual_obligation_groups": [
            dict(value)
            for value in cross_unit_duplicate_visual_obligation_groups
        ],
        "must_preserve_anchor_claims": True,
        "must_preserve_anchor_order": bool(preserve_anchor_order),
        "authorized_anchor_removal_fragments": [
            str(value)
            for value in authorized_anchor_removal_fragments
            if str(value)
        ],
        # Beat type is semantic routing metadata, not narration text.  Sol may
        # reclassify it after new evidence arrives while the executor still
        # freezes anchors, beat identity/order, text budgets, and any visual-
        # support relaxation outside its explicit whitelist.
        "may_reclassify_beat_type": True,
        "may_change_routing_and_evidence_refs": True,
        "may_reclassify_visual_support": mode == "capacity_whitelisted_patch",
        "visual_support_reclassification_beat_ids": (
            [str(value) for value in visual_support_reclassification_beat_ids]
            if mode == "capacity_whitelisted_patch"
            else []
        ),
        "allowed_visual_support_reclassifications": (
            ["direct_evidence_required->contextual_support_allowed"]
            if mode == "capacity_whitelisted_patch"
            else []
        ),
        "may_change_sources": False,
        "may_change_quality_or_evidence_gates": False,
        "enforcement": "local_executor_rejects_out_of_scope_model_output",
    }


def _effective_script_anchor_claims(
    anchor_claims: Sequence[str],
    scope: Mapping[str, Any] | None,
) -> tuple[str, ...]:
    """Waive only anchors wholly contained in an authorized removed fragment."""

    fragments = (
        scope.get("authorized_anchor_removal_fragments", ())
        if isinstance(scope, Mapping)
        else ()
    )
    normalized_fragments = tuple(
        normalized
        for normalized in (_normalized_text(str(value)) for value in fragments)
        if normalized
    )
    return tuple(
        anchor
        for anchor in anchor_claims
        if not any(
            _normalized_text(anchor) in fragment
            for fragment in normalized_fragments
        )
    )


def _non_anchor_beat_ids(
    baseline_beats: Sequence[Mapping[str, Any]],
    anchor_claims: Sequence[str],
) -> list[str]:
    normalized_anchors = [
        _normalized_text(value) for value in anchor_claims if _normalized_text(value)
    ]
    editable: list[str] = []
    for row in baseline_beats:
        text = _normalized_text(str(row.get("text") or ""))
        if not any(anchor in text for anchor in normalized_anchors):
            editable.append(str(row.get("beat_id") or ""))
    return [value for value in editable if value]


def _derive_joint_conflict_rewrite_groups(
    current_plan: Mapping[str, Any],
    capacity_report: Mapping[str, Any],
    material_decisions: Sequence[Mapping[str, Any]],
    *,
    anchor_claims: Sequence[str],
    language: str,
    beat_actual_durations: Mapping[str, float],
    visual_profile: str = DEFAULT_PRODUCTION_VISUAL_PROFILE,
) -> tuple[dict[str, Any], ...]:
    """Authorize one nearby companion for a globally conflicted tiny beat.

    The allocator residual names the accepted shots that another beat already
    consumed.  It does not name their owner, so this helper deliberately derives
    a bounded local *coupled candidate*: a route-compatible beat whose accepted
    pool contains one of the residual conflict IDs.  Immediate neighbours remain
    preferred, but a one-beat semantic bridge may be crossed when its type differs
    (for example concrete action -> evaluation -> concrete action).  The resulting
    group is executor-owned, explicitly grants adaptation authority to both beats,
    and preserves every evidence/quality/duplicate gate.
    """

    profile = validate_production_visual_profile(visual_profile)
    residual = capacity_report.get("global_assignment_residual")
    if not isinstance(residual, Mapping):
        return ()
    target_id = str(residual.get("beat_id") or "")
    conflict_ids = {
        str(value)
        for value in residual.get("globally_conflicting_qualified_shot_ids", ())
        if str(value)
    }
    if not target_id or not conflict_ids:
        return ()
    rows = [
        dict(value)
        for value in current_plan.get("beats", ())
        if isinstance(value, Mapping)
    ]
    ids = [str(value.get("beat_id") or "") for value in rows]
    if target_id not in ids or any(not value for value in ids) or len(ids) != len(set(ids)):
        return ()
    row_by_id = {str(value["beat_id"]): value for value in rows}
    capacity_by_id = {
        str(value.get("beat_id") or ""): dict(value)
        for value in capacity_report.get("beat_capacities", ())
        if isinstance(value, Mapping) and str(value.get("beat_id") or "")
    }
    decision_by_id = {
        str(value.get("beat_id") or ""): dict(value)
        for value in material_decisions
        if isinstance(value, Mapping) and str(value.get("beat_id") or "")
    }
    target_decision = decision_by_id.get(target_id)
    if not isinstance(target_decision, Mapping) or str(
        target_decision.get("action") or ""
    ) not in {"adapt_script", "acquire_and_adapt"}:
        return ()
    normalized_anchors = tuple(
        value
        for value in (_normalized_text(raw) for raw in anchor_claims)
        if value
    )
    target_row = row_by_id[target_id]
    target_text = _normalized_text(str(target_row.get("text") or ""))
    if any(anchor in target_text for anchor in normalized_anchors):
        return ()

    def accepted(row: Mapping[str, Any]) -> dict[str, float]:
        result: dict[str, float] = {}
        for evidence in row.get("accepted_evidence", ()):
            if not isinstance(evidence, Mapping):
                continue
            shot_id = str(evidence.get("qualified_shot_id") or "")
            if not shot_id:
                continue
            result[shot_id] = max(
                result.get(shot_id, 0.0),
                float(evidence.get("safe_duration") or 0.0),
            )
        return result

    target_route = {
        str(value)
        for value in (
            target_decision.get("target_source_ids")
            or target_row.get("allowed_source_ids")
            or ()
        )
    }
    target_position = ids.index(target_id)
    candidates: list[tuple[tuple[Any, ...], dict[str, Any]]] = []
    nearby_positions = (
        tuple(
            candidate_position
            for distance in (1, 2)
            for candidate_position in (
                target_position - distance,
                target_position + distance,
            )
        )
        if profile == OPTIMIZED_VISUAL_V1
        else (target_position - 1, target_position + 1)
    )
    for candidate_position in nearby_positions:
        if not 0 <= candidate_position < len(ids):
            continue
        companion_id = ids[candidate_position]
        companion_row = row_by_id[companion_id]
        companion_decision = decision_by_id.get(companion_id, {})
        if str(companion_decision.get("action") or "") in {
            "manual_resolution",
            "reclassify_support",
            "reroute_only",
            "acquire_material",
        } or bool(companion_decision.get("duration_redistribution_sink", False)):
            continue
        companion_text = _normalized_text(str(companion_row.get("text") or ""))
        if any(anchor in companion_text for anchor in normalized_anchors):
            continue
        distance = abs(candidate_position - target_position)
        if profile == OPTIMIZED_VISUAL_V1 and distance > 1 and (
            not all(
                str(row_by_id[ids[bridge_position]].get("type") or "")
                in {
                    "opinion_or_evaluation",
                    "rhetorical_statement",
                    "narrative_transition",
                }
                for bridge_position in range(
                    min(candidate_position, target_position) + 1,
                    max(candidate_position, target_position),
                )
            )
        ):
            continue
        if profile != OPTIMIZED_VISUAL_V1 and (
            str(companion_row.get("type") or "")
            != str(target_row.get("type") or "")
        ):
            continue
        if profile == OPTIMIZED_VISUAL_V1 and distance == 1 and (
            str(companion_row.get("type") or "")
            != str(target_row.get("type") or "")
        ):
            continue
        companion_route = {
            str(value) for value in companion_row.get("allowed_source_ids", ())
        }
        if not target_route.intersection(companion_route):
            continue
        companion_capacity = capacity_by_id.get(companion_id, {})
        companion_evidence = accepted(companion_capacity)
        shared = sorted(conflict_ids.intersection(companion_evidence))
        if not shared:
            continue
        target_evidence = accepted(capacity_by_id.get(target_id, {}))
        union_capacity = sum(
            max(target_evidence.get(shot_id, 0.0), companion_evidence.get(shot_id, 0.0))
            for shot_id in set(target_evidence).union(companion_evidence)
        )
        target_units = _narration_effective_units(
            str(target_row.get("text") or ""), language
        )
        companion_units = _narration_effective_units(
            str(companion_row.get("text") or ""), language
        )
        target_duration = float(beat_actual_durations.get(target_id) or 0.0)
        companion_duration = float(beat_actual_durations.get(companion_id) or 0.0)
        combined_units = target_units + companion_units
        combined_duration = target_duration + companion_duration
        seconds_per_unit = (
            combined_duration / combined_units
            if combined_duration > 0.0 and combined_units > 0
            else 1.0 / (4.2 if language.casefold().startswith("zh") else 2.4)
        )
        maximum_combined_units = min(
            33,
            combined_units,
            math.floor(max(0.0, union_capacity - 0.20) / seconds_per_unit),
        )
        if maximum_combined_units < 2 * MIN_READABLE_CAPACITY_PATCH_UNITS:
            continue
        route_union = tuple(
            dict.fromkeys(
                [
                    *(str(value) for value in target_row.get("allowed_source_ids", ())),
                    *(str(value) for value in target_decision.get("target_source_ids", ())),
                    *(str(value) for value in companion_row.get("allowed_source_ids", ())),
                    *(
                        str(value)
                        for value in companion_decision.get("target_source_ids", ())
                    ),
                ]
            )
        )
        group = {
            "policy_version": JOINT_CONFLICT_REWRITE_POLICY_VERSION,
            "visual_profile": profile,
            "language": language,
            "target_beat_id": target_id,
            "companion_beat_id": companion_id,
            "retained_beat_id": companion_id,
            "merged_away_beat_id": target_id,
            "direction": (
                "target_into_previous"
                if candidate_position < target_position
                else "target_into_next"
            ),
            "authorized_beat_ids": [target_id, companion_id],
            "shared_conflicting_qualified_shot_ids": shared,
            "required_route_union": list(route_union),
            "required_visual_support_requirement": max(
                (
                    str(target_row.get("visual_support_requirement") or ""),
                    str(companion_row.get("visual_support_requirement") or ""),
                ),
                key=_visual_support_strictness,
            ),
            "required_evidence_refs": list(
                dict.fromkeys(
                    [
                        *(str(value) for value in target_row.get("evidence_refs", ())),
                        *(str(value) for value in companion_row.get("evidence_refs", ())),
                    ]
                )
            ),
            "minimum_combined_effective_units": (
                2 * MIN_READABLE_CAPACITY_PATCH_UNITS
            ),
            "maximum_combined_effective_units": maximum_combined_units,
            "verified_joint_unique_capacity_seconds": round(union_capacity, 6),
            "acceptance_gates_changed": False,
            "duplicate_policy_changed": False,
            "decision_owner": "framework_executor",
        }
        score = (
            (
                distance,
                -len(shared),
                -maximum_combined_units,
                0 if candidate_position > target_position else 1,
                companion_id,
            )
            if profile == OPTIMIZED_VISUAL_V1
            else (
                -len(shared),
                -maximum_combined_units,
                0 if candidate_position > target_position else 1,
                companion_id,
            )
        )
        candidates.append((score, group))
    return (min(candidates, key=lambda value: value[0])[1],) if candidates else ()


def _augment_material_feedback_with_joint_conflict_groups(
    report: Mapping[str, Any],
    groups: Sequence[Mapping[str, Any]],
) -> dict[str, Any]:
    """Add explicit bilateral adaptation authority without another Sol round."""

    augmented = dict(report)
    decision_field = (
        "narration_adaptation_decisions"
        if "narration_adaptation_decisions" in report
        else "decisions"
    )
    decisions = [
        dict(value)
        for value in report.get(decision_field, ())
        if isinstance(value, Mapping)
    ]
    by_id = {str(value.get("beat_id") or ""): value for value in decisions}
    for raw_group in groups:
        group = dict(raw_group)
        target_id = str(group["target_beat_id"])
        companion_id = str(group["companion_beat_id"])
        target = by_id.get(target_id)
        if target is None or str(target.get("action") or "") not in {
            "adapt_script",
            "acquire_and_adapt",
        }:
            raise ValueError("joint conflict group lacks target adaptation authority")
        companion = by_id.get(companion_id)
        if companion is None:
            companion = {
                "beat_id": companion_id,
                "action": "adapt_script",
                "reason": (
                    "Framework-derived adjacent conflict companion; jointly compress "
                    "the coupled claims without changing evidence or duplicate gates."
                ),
                "youtube_query": "",
                "target_source_ids": list(group["required_route_union"]),
                "joint_conflict_companion": True,
            }
            decisions.append(companion)
            by_id[companion_id] = companion
        elif str(companion.get("action") or "") not in {
            "adapt_script",
            "acquire_and_adapt",
        }:
            raise ValueError("joint conflict companion lacks bilateral adaptation authority")
    augmented[decision_field] = decisions
    augmented["joint_rewrite_groups"] = [dict(value) for value in groups]
    augmented["framework_authority_augmented"] = bool(groups)
    augmented["decision_policy_version"] = MATERIAL_FEEDBACK_DECISION_POLICY_VERSION
    augmented.pop("fingerprint", None)
    augmented["fingerprint"] = fingerprint(augmented)
    return augmented


def _canonical_atomic_obligation_term(value: Any) -> str:
    """Normalize only representation-level visual-contract qualifiers.

    Atomic decomposition may describe the same observable object as either
    ``district`` or ``district elements``.  Removing this small, domain-neutral
    wrapper is deliberately narrower than fuzzy prose similarity: place names,
    actions, and substantive scene labels remain byte-significant after the
    ordinary alphanumeric normalization.
    """

    normalized = _normalized_text(str(value))
    for suffix in (
        "visualelements",
        "visualelement",
        "elements",
        "element",
        "视觉元素",
        "视觉要素",
        "元素",
        "要素",
    ):
        if normalized.endswith(suffix) and len(normalized) - len(suffix) >= 2:
            return normalized[: -len(suffix)]
    return normalized


def _atomic_duplicate_obligation_signature(
    owner: Mapping[str, Any],
) -> dict[str, Any] | None:
    contract = owner.get("atomic_visual_contract")
    if not isinstance(contract, Mapping):
        contract = owner.get("visual_requirements")
    if not isinstance(contract, Mapping):
        return None

    def terms(field: str, *, canonical_entity: bool = False) -> tuple[str, ...]:
        values = []
        for raw in contract.get(field, ()):
            value = (
                _canonical_atomic_obligation_term(raw)
                if canonical_entity
                else _normalized_text(str(raw))
            )
            if value:
                values.append(value)
        return tuple(sorted(dict.fromkeys(values)))

    required_entities = terms("required_entities", canonical_entity=True)
    required_actions = terms("required_actions")
    preferred_scenes = terms("preferred_scene_types")
    if not (required_entities or required_actions or preferred_scenes):
        return None
    subject_scope = tuple(
        sorted(
            dict.fromkeys(
                value
                for value in (
                    _canonical_atomic_obligation_term(raw)
                    for raw in owner.get("entity_scope", ())
                )
                if value and value not in required_entities
            )
        )
    )
    # A cross-unit rewrite is unsafe when the contract does not expose an
    # identity-bearing parent subject independently from its atomic obligation.
    if not subject_scope:
        return None
    return {
        "subject_scope": list(subject_scope),
        "required_entities": list(required_entities),
        "required_actions": list(required_actions),
        "preferred_scene_types": list(preferred_scenes),
        "evidence_requirement": str(
            owner.get("evidence_requirement")
            or owner.get("visual_support_requirement")
            or ""
        ),
        "visual_support_mode": str(owner.get("visual_support_mode") or ""),
    }


def _initial_reference_adaptation_scope(
    reference_script: str,
) -> dict[str, Any]:
    full_document_rewrite = requires_writer_owned_full_document_rewrite(
        reference_script
    )
    return _script_adaptation_scope(
        mode="initial_reference_bounded",
        editable_beat_ids=(),
        maximum_total_change_ratio=MAX_INITIAL_ADAPTATION_CHANGE_RATIO,
        maximum_per_beat_change_ratio=MAX_INITIAL_ADAPTATION_CHANGE_RATIO,
        # A Writer-owned full-document rewrite must retain every protected
        # entity, but its natural sentence/chapter arrangement cannot be bound
        # to an auto-extracted landmark order from the mechanical parent.
        preserve_anchor_order=not full_document_rewrite,
    )


def _derive_cross_unit_duplicate_visual_obligation_groups(
    current_plan: Mapping[str, Any],
    capacity_report: Mapping[str, Any],
    visual_decisions: Sequence[Mapping[str, Any]],
    *,
    ownership: Mapping[str, Mapping[str, Any]],
    anchor_claims: Sequence[str],
    maximum_parent_distance: int = 2,
) -> tuple[dict[str, Any], ...]:
    """Find exhausted local visual duplicates that require Writer compression.

    This is intentionally a fail-closed capacity diagnosis.  It does not alter
    retrieval, evidence, duplicate-shot, or assignment policy; it only grants a
    local narration-revision context when two independently infeasible atomic
    children demonstrably ask the same routed source for the same observation.
    """

    if maximum_parent_distance < 1:
        raise ValueError("duplicate visual obligation distance must be positive")
    parent_rows = [
        dict(value)
        for value in current_plan.get("beats", ())
        if isinstance(value, Mapping)
    ]
    parent_ids = [str(value.get("beat_id") or "") for value in parent_rows]
    if (
        not parent_ids
        or any(not value for value in parent_ids)
        or len(parent_ids) != len(set(parent_ids))
    ):
        raise ValueError(
            "cross-unit duplicate visual obligation requires ordered unique parents"
        )
    parent_by_id = {
        str(value["beat_id"]): value for value in parent_rows
    }
    parent_position = {
        beat_id: index for index, beat_id in enumerate(parent_ids)
    }
    capacity_by_id = {
        str(value.get("beat_id") or ""): dict(value)
        for value in capacity_report.get("beat_capacities", ())
        if isinstance(value, Mapping) and str(value.get("beat_id") or "")
    }
    decision_by_id = {
        str(value.get("visual_beat_id") or value.get("beat_id") or ""): dict(value)
        for value in visual_decisions
        if isinstance(value, Mapping)
        and str(value.get("visual_beat_id") or value.get("beat_id") or "")
    }
    editable_parent_ids: set[str] = set()
    for visual_id, decision in decision_by_id.items():
        if str(decision.get("action") or "") not in {
            "adapt_script",
            "acquire_and_adapt",
        }:
            continue
        owner = ownership.get(visual_id)
        if isinstance(owner, Mapping):
            editable_parent_ids.add(str(owner.get("narration_unit_id") or ""))

    candidates: list[dict[str, Any]] = []
    for visual_id, owner_value in ownership.items():
        owner = dict(owner_value)
        parent_id = str(owner.get("narration_unit_id") or "")
        parent = parent_by_id.get(parent_id)
        row = capacity_by_id.get(visual_id)
        decision = decision_by_id.get(visual_id)
        signature = _atomic_duplicate_obligation_signature(owner)
        search = decision.get("candidate_search") if decision else None
        if not isinstance(search, Mapping):
            continue
        try:
            requested_top_k = int(search.get("requested_top_k"))
            maximum_top_k = int(search.get("maximum_top_k"))
        except (TypeError, ValueError):
            continue
        if (
            parent is None
            or not isinstance(row, Mapping)
            or not isinstance(decision, Mapping)
            or signature is None
            or owner.get("visual_only") is not False
            or str(decision.get("action") or "")
            not in {"adapt_script", "acquire_and_adapt"}
            or not _capacity_row_is_infeasible(row)
            or float(row.get("shortfall") or 0.0) <= 1e-6
            or search.get("top_k_exhausted") is not True
            or maximum_top_k <= 0
            or requested_top_k < maximum_top_k
        ):
            continue
        if _contains_protected_anchor_claim(
            str(parent.get("text") or ""), anchor_claims
        ):
            continue
        route = tuple(
            sorted(
                dict.fromkeys(
                    str(value)
                    for value in row.get("allowed_source_ids", ())
                    if str(value)
                )
            )
        )
        if not route:
            continue
        candidates.append(
            {
                "visual_beat_id": visual_id,
                "parent_id": parent_id,
                "parent_type": str(parent.get("type") or ""),
                "parent_position": parent_position[parent_id],
                "sequence_order": int(owner.get("sequence_order") or 0),
                "route": route,
                "signature": signature,
                "shortfall": float(row.get("shortfall") or 0.0),
                "requested_top_k": requested_top_k,
                "maximum_top_k": maximum_top_k,
                "evidence_refs": tuple(
                    sorted(
                        str(value)
                        for value in parent.get("evidence_refs", ())
                        if str(value)
                    )
                ),
            }
        )
    candidates.sort(
        key=lambda value: (
            int(value["parent_position"]),
            int(value["sequence_order"]),
            str(value["visual_beat_id"]),
        )
    )

    groups: list[dict[str, Any]] = []
    occupied_parents: set[str] = set()
    for index, left in enumerate(candidates):
        left_parent = str(left["parent_id"])
        if left_parent in occupied_parents:
            continue
        for right in candidates[index + 1 :]:
            right_parent = str(right["parent_id"])
            if right_parent == left_parent or right_parent in occupied_parents:
                continue
            distance = int(right["parent_position"]) - int(
                left["parent_position"]
            )
            if distance > maximum_parent_distance:
                break
            if distance < 1:
                continue
            bridge_ids = parent_ids[
                int(left["parent_position"]) + 1 : int(right["parent_position"])
            ]
            left_refs = set(left["evidence_refs"])
            right_refs = set(right["evidence_refs"])
            if (
                left["parent_type"] != right["parent_type"]
                or left["route"] != right["route"]
                or left["signature"] != right["signature"]
                or (left_refs and right_refs and left_refs.isdisjoint(right_refs))
                or any(beat_id in editable_parent_ids for beat_id in bridge_ids)
            ):
                continue
            identity = {
                "visual_beat_ids": [
                    str(left["visual_beat_id"]),
                    str(right["visual_beat_id"]),
                ],
                "narration_unit_ids": [left_parent, right_parent],
                "atomic_visual_obligation": dict(left["signature"]),
                "required_route_source_ids": list(left["route"]),
            }
            group = {
                "group_id": "cross_duplicate_" + fingerprint(identity)[:16],
                "policy_version": (
                    CROSS_UNIT_DUPLICATE_VISUAL_OBLIGATION_POLICY_VERSION
                ),
                **identity,
                "operation": "merge_or_compress_duplicate_visual_obligation",
                "writer_adaptation_goal": "merge_or_compress",
                "frozen_intervening_narration_units": [
                    {
                        "narration_unit_id": beat_id,
                        "text_sha256": hashlib.sha256(
                            str(parent_by_id[beat_id].get("text") or "").encode(
                                "utf-8"
                            )
                        ).hexdigest(),
                    }
                    for beat_id in bridge_ids
                ],
                "parent_distance": distance,
                "verified_shortfalls_seconds": {
                    str(left["visual_beat_id"]): round(
                        float(left["shortfall"]), 6
                    ),
                    str(right["visual_beat_id"]): round(
                        float(right["shortfall"]), 6
                    ),
                },
                "bounded_candidate_search": {
                    str(left["visual_beat_id"]): {
                        "requested_top_k": int(left["requested_top_k"]),
                        "maximum_top_k": int(left["maximum_top_k"]),
                        "top_k_exhausted": True,
                    },
                    str(right["visual_beat_id"]): {
                        "requested_top_k": int(right["requested_top_k"]),
                        "maximum_top_k": int(right["maximum_top_k"]),
                        "top_k_exhausted": True,
                    },
                },
                "narration_unit_identity_must_remain": True,
                "intervening_narration_frozen": True,
                "acceptance_gates_changed": False,
                "duplicate_shot_policy_changed": False,
                "decision_owner": "framework_executor",
            }
            groups.append(group)
            occupied_parents.update((left_parent, right_parent))
            break
    return tuple(groups)


def _augment_material_feedback_with_cross_unit_duplicate_groups(
    report: Mapping[str, Any],
    groups: Sequence[Mapping[str, Any]],
) -> dict[str, Any]:
    """Project an audited duplicate diagnosis onto existing Writer parents."""

    augmented = dict(report)
    decisions = [
        dict(value)
        for value in report.get("narration_adaptation_decisions", ())
        if isinstance(value, Mapping)
    ]
    by_id = {str(value.get("beat_id") or ""): value for value in decisions}
    for raw_group in groups:
        group = dict(raw_group)
        group_id = str(group.get("group_id") or "")
        for parent_id in group.get("narration_unit_ids", ()):
            decision = by_id.get(str(parent_id))
            if decision is None or str(decision.get("action") or "") not in {
                "adapt_script",
                "acquire_and_adapt",
            }:
                raise ValueError(
                    "cross-unit duplicate group lacks bilateral Writer authority: "
                    + str(parent_id)
                )
            decision["adaptation_goal"] = "merge_or_compress"
            decision["preserve_text_exactly"] = False
            decision["cross_unit_duplicate_visual_obligation_group_ids"] = list(
                dict.fromkeys(
                    [
                        *decision.get(
                            "cross_unit_duplicate_visual_obligation_group_ids", ()
                        ),
                        group_id,
                    ]
                )
            )
            reason = str(decision.get("reason") or "").strip()
            audit_reason = (
                "Framework-audited exhausted cross-unit duplicate visual "
                "obligation; Writer must locally merge or compress the repeated "
                "visual claim while preserving unit identity and frozen bridges."
            )
            decision["reason"] = " | ".join(
                value for value in (reason, audit_reason) if value
            )
    augmented["narration_adaptation_decisions"] = decisions
    augmented["cross_unit_duplicate_visual_obligation_groups"] = [
        dict(value) for value in groups
    ]
    augmented["framework_authority_augmented"] = bool(groups) or bool(
        report.get("framework_authority_augmented", False)
    )
    augmented.pop("fingerprint", None)
    augmented["fingerprint"] = fingerprint(augmented)
    return augmented


def _derive_frozen_capacity_merge_windows(
    current_plan: Mapping[str, Any],
    capacity_report: Mapping[str, Any],
    material_decisions: Sequence[Mapping[str, Any]],
    *,
    anchor_claims: Sequence[str],
    language: str,
    beat_actual_durations: Mapping[str, float],
) -> tuple[dict[str, Any], ...]:
    """Derive exact adjacent merge authority before asking the model to patch.

    A beat whose verified capacity cannot hold a readable utterance is not a
    meaningful text-generation problem.  The executor selects an adjacent,
    capacity-rich carrier, freezes that carrier's accepted wording, and lets the
    model produce only a small evidence-backed clause for the authorized target.
    This keeps the raw editorial decision immutable and avoids three guaranteed
    provider retries against an impossible one-character bound.
    """

    rows = [
        dict(value)
        for value in current_plan.get("beats", ())
        if isinstance(value, Mapping)
    ]
    ids = [str(value.get("beat_id") or "") for value in rows]
    if not ids or any(not value for value in ids) or len(ids) != len(set(ids)):
        raise ValueError("frozen capacity merge requires ordered unique plan beats")
    row_by_id = {str(value["beat_id"]): value for value in rows}
    position = {beat_id: index for index, beat_id in enumerate(ids)}
    capacity_by_id = {
        str(value.get("beat_id") or ""): dict(value)
        for value in capacity_report.get("beat_capacities", ())
        if isinstance(value, Mapping) and str(value.get("beat_id") or "")
    }
    decision_by_id = {
        str(value.get("beat_id") or ""): dict(value)
        for value in material_decisions
        if isinstance(value, Mapping) and str(value.get("beat_id") or "")
    }
    adaptable = {
        beat_id
        for beat_id, value in decision_by_id.items()
        if str(value.get("action") or "")
        in {"adapt_script", "acquire_and_adapt"}
    }
    def units(beat_id: str) -> int:
        return _narration_effective_units(
            str(row_by_id[beat_id].get("text") or ""), language
        )

    def seconds_per_unit(beat_id: str) -> float:
        count = units(beat_id)
        duration = float(beat_actual_durations.get(beat_id) or 0.0)
        if count > 0 and duration > 0.0:
            return duration / count
        return 1.0 / (4.2 if language.casefold().startswith("zh") else 2.4)

    def hard_maximum(beat_id: str) -> int:
        row = capacity_by_id.get(beat_id)
        if not isinstance(row, Mapping):
            return units(beat_id)
        return max(
            1,
            min(
                33,
                units(beat_id),
                math.floor(
                    max(0.0, float(row.get("eligible_capacity") or 0.0) - 0.20)
                    / seconds_per_unit(beat_id)
                ),
            ),
        )

    chapter_by_id: dict[str, str] = {}
    for chapter in current_plan.get("chapters", ()):
        if not isinstance(chapter, Mapping):
            continue
        chapter_id = str(chapter.get("chapter_id") or "")
        objective = _normalized_text(str(chapter.get("objective") or ""))
        for beat_id, row in row_by_id.items():
            text_value = _normalized_text(str(row.get("text") or ""))
            if text_value and text_value in objective:
                chapter_by_id.setdefault(beat_id, chapter_id)

    windows: list[dict[str, Any]] = []
    occupied: set[str] = set()
    for target_id in ids:
        atomic_visual_rebind = is_machine_checkable_atomic_visual_rebind_decision(
            decision_by_id.get(target_id, {}), row_by_id[target_id]
        )
        semantic_rebind = (
            is_machine_checkable_semantic_rebind_decision(
                decision_by_id.get(target_id, {})
            )
            and units(target_id) >= MIN_READABLE_CAPACITY_PATCH_UNITS
        )
        if (
            target_id not in adaptable
            or semantic_rebind
            or atomic_visual_rebind
            or hard_maximum(target_id) >= MIN_READABLE_CAPACITY_PATCH_UNITS
        ):
            continue
        target_row = row_by_id[target_id]
        if _contains_protected_anchor_claim(
            str(target_row.get("text") or ""), anchor_claims
        ):
            raise ValueError(
                "frozen_capacity_merge_unavailable: protected target " + target_id
            )
        target_route = {
            str(value)
            for value in (
                decision_by_id[target_id].get("target_source_ids")
                or target_row.get("allowed_source_ids")
                or ()
            )
        }
        candidates: list[tuple[tuple[Any, ...], dict[str, Any]]] = []
        for candidate_index in (
            position[target_id] - 1,
            position[target_id] + 1,
        ):
            if not 0 <= candidate_index < len(ids):
                continue
            carrier_id = ids[candidate_index]
            carrier = row_by_id[carrier_id]
            if (
                carrier_id in occupied
                or carrier_id in decision_by_id
                or bool(
                    decision_by_id.get(carrier_id, {}).get(
                        "duration_redistribution_sink", False
                    )
                )
            ):
                continue
            if (
                chapter_by_id.get(target_id)
                and chapter_by_id.get(carrier_id)
                and chapter_by_id[target_id] != chapter_by_id[carrier_id]
            ):
                continue
            if str(carrier.get("type") or "") != str(target_row.get("type") or ""):
                continue
            carrier_units = units(carrier_id)
            unit_room = 33 - carrier_units
            if unit_room < MIN_READABLE_CAPACITY_PATCH_UNITS:
                continue
            carrier_capacity = capacity_by_id.get(carrier_id, {})
            spare_seconds = max(
                0.0,
                float(carrier_capacity.get("eligible_capacity") or 0.0)
                - float(carrier_capacity.get("target_duration") or 0.0),
            )
            conservative_rate = max(
                seconds_per_unit(target_id), seconds_per_unit(carrier_id)
            )
            spare_units = math.floor(
                max(0.0, spare_seconds - 0.20) / conservative_rate
            )
            maximum_clause_units = min(
                units(target_id), unit_room, spare_units
            )
            if maximum_clause_units < MIN_READABLE_CAPACITY_PATCH_UNITS:
                continue
            carrier_route = {
                str(value)
                for value in carrier.get("allowed_source_ids", ())
            }
            if not target_route.intersection(carrier_route):
                continue
            carrier_has_anchor = _contains_protected_anchor_claim(
                str(carrier.get("text") or ""), anchor_claims
            )
            if carrier_has_anchor:
                continue
            direction = (
                "target_after_carrier"
                if candidate_index < position[target_id]
                else "target_before_carrier"
            )
            route_union = tuple(
                dict.fromkeys(
                    [
                        *(
                            str(value)
                            for value in carrier.get("allowed_source_ids", ())
                        ),
                        *(
                            str(value)
                            for value in target_row.get("allowed_source_ids", ())
                        ),
                        *(
                            str(value)
                            for value in decision_by_id[target_id].get(
                                "target_source_ids", ()
                            )
                        ),
                    ]
                )
            )
            support = max(
                (
                    str(carrier.get("visual_support_requirement") or ""),
                    str(target_row.get("visual_support_requirement") or ""),
                ),
                key=_visual_support_strictness,
            )
            window = {
                "policy_version": FROZEN_CAPACITY_MERGE_POLICY_VERSION,
                "language": language,
                "target_beat_id": target_id,
                "carrier_beat_id": carrier_id,
                "direction": direction,
                "minimum_clause_effective_units": (
                    MIN_READABLE_CAPACITY_PATCH_UNITS
                ),
                "maximum_clause_effective_units": maximum_clause_units,
                "carrier_text": str(carrier.get("text") or ""),
                "carrier_text_sha256": hashlib.sha256(
                    str(carrier.get("text") or "").encode("utf-8")
                ).hexdigest(),
                "carrier_text_frozen": True,
                "required_route_union": list(route_union),
                "required_visual_support_requirement": support,
                "carrier_evidence_refs": [
                    str(value) for value in carrier.get("evidence_refs", ())
                ],
                "verified_carrier_spare_seconds": round(spare_seconds, 6),
            }
            score = (
                carrier_has_anchor,
                -maximum_clause_units,
                0 if direction == "target_after_carrier" else 1,
                carrier_id,
            )
            candidates.append((score, window))
        if not candidates:
            raise ValueError(
                "frozen_capacity_merge_unavailable: no safe adjacent carrier for "
                + target_id
            )
        _, selected = min(candidates, key=lambda value: value[0])
        windows.append(selected)
        occupied.update(
            {selected["target_beat_id"], selected["carrier_beat_id"]}
        )
    return tuple(windows)


def _material_feedback_plan_with_atomic_contracts(
    current_plan: Mapping[str, Any],
    narration_beats: NarrativeBeatDocument,
) -> dict[str, Any]:
    """Expose audited visual anchors to the material-feedback controller only.

    The normal Story Plan provider uses a strict compact beat schema, so its
    payload omits atomic_visual_contract.  Feedback needs the accepted contract
    to decide whether a multi-entity beat can legally become a montage.
    """

    rows = [
        dict(value)
        for value in current_plan.get("beats", ())
        if isinstance(value, Mapping)
    ]
    if len(rows) != len(narration_beats.beats):
        raise ValueError("material feedback narration plan beat count changed")
    enriched: list[dict[str, Any]] = []
    for row, beat in zip(rows, narration_beats.beats):
        if row.get("beat_id") != beat.beat_id or row.get("text") != beat.text:
            raise ValueError(
                "material feedback narration plan diverged from audited beat: "
                + beat.beat_id
            )
        enriched.append(
            {
                **row,
                "atomic_visual_contract": beat.atomic_visual_contract.to_dict(),
                "visual_support_mode": beat.visual_support_mode,
            }
        )
    return {**current_plan, "beats": enriched}


def _material_feedback_plan_with_active_visual_routes(
    current_plan: Mapping[str, Any],
    *,
    ownership: Mapping[str, Mapping[str, Any]],
    infeasible_beats: Sequence[Mapping[str, Any]],
) -> dict[str, Any]:
    """Bind one-to-one feedback decisions to the active visual route.

    Supplemental recovery extends the visual routing contract before it is
    folded back into the parent narration plan.  A one-to-one visual beat must
    therefore expose its audited capacity route to the material controller;
    otherwise a valid API-authored atomic montage is rejected as though it had
    changed routes.  Existing montage children remain independently routed and
    are intentionally not collapsed into their narration parent here.
    """

    route_by_parent: dict[str, tuple[str, ...]] = {}
    for raw in infeasible_beats:
        visual_id = str(raw.get("beat_id") or "")
        owner = ownership.get(visual_id)
        if not isinstance(owner, Mapping):
            continue
        parent_id = str(owner.get("narration_unit_id") or "")
        if visual_id != parent_id or owner.get("visual_only") is True:
            continue
        allowed = tuple(
            dict.fromkeys(
                str(value)
                for value in raw.get("allowed_source_ids", ())
                if str(value)
            )
        )
        if allowed:
            route_by_parent[parent_id] = allowed
    if not route_by_parent:
        return dict(current_plan)

    rows: list[dict[str, Any]] = []
    for raw in current_plan.get("beats", ()):
        if not isinstance(raw, Mapping):
            continue
        row = dict(raw)
        allowed = route_by_parent.get(str(row.get("beat_id") or ""))
        if allowed is not None:
            allowed_set = set(allowed)
            row["allowed_source_ids"] = list(allowed)
            row["forbidden_source_ids"] = [
                str(value)
                for value in row.get("forbidden_source_ids", ())
                if str(value) not in allowed_set
            ]
        rows.append(row)
    return {**current_plan, "beats": rows}


def _parent_routing_with_active_one_to_one_visual_routes(
    narration_beats: NarrativeBeatDocument,
    narration_routing: BeatSourceRoutingPlan,
    visual_beats: NarrativeBeatDocument,
    visual_routing: BeatSourceRoutingPlan,
    corpus: MultiSourceCorpus,
    *,
    current_plan: Mapping[str, Any] | None = None,
) -> BeatSourceRoutingPlan:
    """Fold audited supplemental routes back into unsplit narration beats.

    Supplemental acquisition updates the active visual route first.  Before an
    API-authorized atomic montage splits a still one-to-one visual beat, that
    active route must become the parent's route as well; otherwise execution
    validates against and then republishes an older, narrower route.
    """

    parent_ids = {beat.beat_id for beat in narration_beats.beats}
    one_to_one_ids = {
        beat.beat_id
        for beat in visual_beats.beats
        if beat.beat_id in parent_ids
        and (beat.narration_unit_id or beat.beat_id) == beat.beat_id
        and not beat.visual_only
    }
    active_by_id = {
        route.beat_id: route
        for route in visual_routing.routes
        if route.beat_id in one_to_one_ids
    }
    plan_by_id = {
        str(row.get("beat_id") or ""): row
        for row in (current_plan or {}).get("beats", ())
        if isinstance(row, Mapping)
    }
    existing_by_id = {
        route.beat_id: route for route in narration_routing.routes
    }
    for beat_id in one_to_one_ids:
        row = plan_by_id.get(beat_id)
        if not isinstance(row, Mapping):
            continue
        allowed = tuple(
            dict.fromkeys(
                str(value)
                for value in row.get("allowed_source_ids", ())
                if str(value)
            )
        )
        base = active_by_id.get(beat_id) or existing_by_id.get(beat_id)
        if base is None or not allowed:
            continue
        allowed_set = set(allowed)
        # The material-feedback plan is the active routing authority here.  A
        # supplemental pass can legitimately narrow a formerly multi-source
        # route to one source (or widen an exclusive route).  Carrying the old
        # routing_mode/minimum through that cardinality change creates an
        # internally invalid BeatSourceRoute before capacity repair can run.
        routing_mode = "exclusive" if len(allowed) == 1 else "multi_source"
        requested_minimum = int(
            row.get(
                "minimum_distinct_source_count",
                base.minimum_distinct_source_count,
            )
        )
        minimum_distinct_source_count = (
            1
            if routing_mode == "exclusive"
            else min(requested_minimum, len(allowed))
        )
        active_by_id[beat_id] = BeatSourceRoute(
            beat_id=beat_id,
            routing_mode=routing_mode,
            allowed_source_ids=allowed,
            forbidden_source_ids=tuple(
                str(value)
                for value in row.get(
                    "forbidden_source_ids", base.forbidden_source_ids
                )
                if str(value) and str(value) not in allowed_set
            ),
            rationale=str(row.get("routing_rationale") or base.rationale),
            minimum_distinct_source_count=minimum_distinct_source_count,
        )
    routes = tuple(
        active_by_id.get(route.beat_id, route)
        for route in narration_routing.routes
    )
    if routes == narration_routing.routes:
        return narration_routing
    rebound = BeatSourceRoutingPlan(
        project_id=narration_routing.project_id,
        narrative_beats_fingerprint=narrative_beats_fingerprint(narration_beats),
        corpus_fingerprint=corpus.fingerprint,
        routes=routes,
        source_cardinality_groups=narration_routing.source_cardinality_groups,
    )
    rebound.validate_context(narration_beats, corpus)
    return rebound


def _material_feedback_visual_ownership(
    visual_beats: NarrativeBeatDocument,
    current_plan: Mapping[str, Any],
) -> tuple[dict[str, dict[str, Any]], list[dict[str, Any]]]:
    """Bind every retrieval beat to one accepted narration-unit owner.

    Parent narration rows and atomic visual rows deliberately remain separate.
    This prevents a montage child such as ``beat_0005_v02`` from being treated
    as though it were a Writer-editable row in ``current_plan["beats"]``.
    """

    parent_rows = [
        dict(value)
        for value in current_plan.get("beats", ())
        if isinstance(value, Mapping)
    ]
    parent_by_id = {
        str(value.get("beat_id") or ""): value for value in parent_rows
    }
    if (
        not parent_by_id
        or any(not value for value in parent_by_id)
        or len(parent_by_id) != len(parent_rows)
    ):
        raise ValueError("material feedback parent narration plan is invalid")

    ownership: dict[str, dict[str, Any]] = {}
    projection: list[dict[str, Any]] = []
    for beat in visual_beats.beats:
        visual_id = beat.visual_beat_id or beat.beat_id
        parent_id = beat.narration_unit_id or beat.beat_id
        parent = parent_by_id.get(parent_id)
        if parent is None:
            raise ValueError(
                "atomic visual beat has no accepted narration-unit owner: "
                f"{visual_id}->{parent_id}"
            )
        parent_text = str(parent.get("text") or "")
        span = dict(beat.shared_narration_span)
        if not beat.visual_only:
            child_start = int(span["child_start"])
            child_end = int(span["child_end"])
            parent_start = int(span["parent_start"])
            parent_end = int(span["parent_end"])
            if (
                parent_start != 0
                or parent_end != len(parent_text)
                or parent_text[child_start:child_end] != beat.text
            ):
                raise ValueError(
                    "atomic visual beat narration span does not match its parent: "
                    f"{visual_id}->{parent_id}"
                )
        row = {
            **beat.to_dict(),
            "beat_id": visual_id,
            "visual_beat_id": visual_id,
            "narration_unit_id": parent_id,
            "writer_editable_beat_id": parent_id,
            "narration_text": parent_text,
            "narration_type": str(parent.get("type") or ""),
            "narration_visual_support_requirement": str(
                parent.get("visual_support_requirement") or ""
            ),
        }
        ownership[visual_id] = row
        projection.append(row)
    return ownership, projection


def _project_material_feedback_to_narration_units(
    decisions: Sequence[Mapping[str, Any]],
    *,
    ownership: Mapping[str, Mapping[str, Any]],
    current_plan: Mapping[str, Any],
) -> list[dict[str, Any]]:
    """Aggregate text-changing child decisions into Writer-owned parents."""

    parent_rows = [
        dict(value)
        for value in current_plan.get("beats", ())
        if isinstance(value, Mapping)
    ]
    parent_by_id = {
        str(value.get("beat_id") or ""): value for value in parent_rows
    }
    grouped: dict[str, list[dict[str, Any]]] = {}
    for raw in decisions:
        if not isinstance(raw, Mapping):
            continue
        action = str(raw.get("action") or "")
        if action not in {"adapt_script", "acquire_and_adapt"}:
            continue
        visual_id = str(raw.get("visual_beat_id") or raw.get("beat_id") or "")
        owner = ownership.get(visual_id)
        if not isinstance(owner, Mapping):
            raise ValueError(
                "text-changing material feedback targeted an unowned visual beat: "
                + visual_id
            )
        parent_id = str(owner.get("narration_unit_id") or "")
        if parent_id not in parent_by_id:
            raise ValueError(
                "text-changing material feedback has no executable parent projection: "
                f"{visual_id}->{parent_id}"
            )
        grouped.setdefault(parent_id, []).append(dict(raw))

    projected: list[dict[str, Any]] = []
    for parent in parent_rows:
        parent_id = str(parent.get("beat_id") or "")
        children = grouped.get(parent_id, [])
        if not children:
            continue
        visual_ids = list(
            dict.fromkeys(
                str(value.get("visual_beat_id") or value.get("beat_id") or "")
                for value in children
            )
        )
        actions = {str(value.get("action") or "") for value in children}
        goals = list(
            dict.fromkeys(
                str(value.get("adaptation_goal") or "")
                for value in children
                if str(value.get("adaptation_goal") or "")
            )
        )
        target_source_ids = list(
            dict.fromkeys(
                str(source_id)
                for value in children
                for source_id in value.get("target_source_ids", ())
                if str(source_id)
            )
        )
        removed_fragments = list(
            dict.fromkeys(
                str(fragment)
                for value in children
                for fragment in value.get("required_removed_text_fragments", ())
                if str(fragment)
            )
        )
        projected.append(
            {
                **parent,
                "beat_id": parent_id,
                "narration_unit_id": parent_id,
                "visual_beat_ids": visual_ids,
                "action": (
                    "acquire_and_adapt"
                    if "acquire_and_adapt" in actions
                    else "adapt_script"
                ),
                "reason": " | ".join(
                    dict.fromkeys(
                        str(value.get("reason") or "").strip()
                        for value in children
                        if str(value.get("reason") or "").strip()
                    )
                ),
                "youtube_query": " | ".join(
                    dict.fromkeys(
                        str(value.get("youtube_query") or "").strip()
                        for value in children
                        if str(value.get("youtube_query") or "").strip()
                    )
                ),
                "target_source_ids": target_source_ids,
                "target_beat_type": "",
                "preserve_text_exactly": False,
                "adaptation_goal": (
                    goals[0] if len(goals) == 1 else "merge_or_compress"
                ),
                "required_removed_text_fragments": removed_fragments,
                "accepted_qualified_shot_ids": list(
                    dict.fromkeys(
                        str(shot_id)
                        for value in children
                        for shot_id in value.get(
                            "accepted_qualified_shot_ids", ()
                        )
                        if str(shot_id)
                    )
                ),
                "anchor_claim": any(
                    value.get("anchor_claim") is True for value in children
                ),
                "source_visual_decisions": children,
                "ownership_projection": "atomic_visual_child_to_narration_unit_v1",
            }
        )
    return projected


def _project_capacity_report_to_narration_units(
    capacity_report: Mapping[str, Any],
    *,
    ownership: Mapping[str, Mapping[str, Any]],
    current_plan: Mapping[str, Any],
    diagnostic_path: Path | None = None,
) -> dict[str, Any]:
    """Aggregate the visual timing/capacity clock onto narration parents.

    The projection is used only to bound Writer edits.  Retrieval, VLM, route,
    uniqueness, and assignment continue to consume the original visual report.
    """

    grouped: dict[str, list[dict[str, Any]]] = {}
    for raw in capacity_report.get("beat_capacities", ()):
        if not isinstance(raw, Mapping):
            continue
        visual_id = str(raw.get("beat_id") or "")
        owner = ownership.get(visual_id)
        if not isinstance(owner, Mapping):
            raise ValueError(
                "capacity report contains an unowned visual beat: " + visual_id
            )
        parent_id = str(owner.get("narration_unit_id") or "")
        grouped.setdefault(parent_id, []).append(dict(raw))

    parent_rows = [
        dict(value)
        for value in current_plan.get("beats", ())
        if isinstance(value, Mapping)
    ]
    projected_rows: list[dict[str, Any]] = []
    child_shortfall_diagnostics: list[dict[str, Any]] = []
    for parent in parent_rows:
        parent_id = str(parent.get("beat_id") or "")
        children = grouped.get(parent_id, [])
        if not children:
            raise ValueError(
                "capacity report has no visual timing rows for narration unit: "
                + parent_id
            )
        accepted: list[dict[str, Any]] = []
        seen_shots: set[str] = set()
        for child in children:
            for raw_evidence in child.get("accepted_evidence", ()):
                if not isinstance(raw_evidence, Mapping):
                    continue
                evidence = dict(raw_evidence)
                shot_id = str(evidence.get("qualified_shot_id") or "")
                key = shot_id or fingerprint(evidence)
                if key in seen_shots:
                    continue
                seen_shots.add(key)
                accepted.append(evidence)
        target = sum(float(value.get("target_duration") or 0.0) for value in children)
        eligible = sum(float(value.get("eligible_capacity") or 0.0) for value in children)
        allowed_source_ids = list(
            dict.fromkeys(
                str(source_id)
                for value in children
                for source_id in value.get("allowed_source_ids", ())
                if str(source_id)
            )
        )
        eligible_source_ids = list(
            dict.fromkeys(
                str(source_id)
                for value in children
                for source_id in value.get("eligible_distinct_source_ids", ())
                if str(source_id)
            )
        )
        required_distinct = max(
            int(value.get("required_distinct_source_count") or 1)
            for value in children
        )
        short_children = [
            {
                "visual_beat_id": str(child["beat_id"]),
                "narration_unit_id": parent_id,
                "text": str(child.get("text") or ""),
                "shared_narration_span": dict(
                    ownership[str(child["beat_id"])].get(
                        "shared_narration_span"
                    ) or {}
                ),
                "target_duration": float(child.get("target_duration") or 0.0),
                "eligible_capacity": float(child.get("eligible_capacity") or 0.0),
                "shortfall": float(child.get("shortfall") or 0.0),
                "allowed_source_ids": list(child.get("allowed_source_ids") or ()),
            }
            for child in children
            if _capacity_row_is_infeasible(child)
        ]
        child_shortfall_diagnostics.extend(short_children)
        row = {
            **children[0],
            "beat_id": parent_id,
            # The row identifies the Writer-owned parent. A child's text would
            # attribute another child's shortfall to the wrong spoken clause.
            "text": str(parent["text"]),
            "narration_unit_id": parent_id,
            "visual_beat_ids": [
                str(value.get("beat_id") or "") for value in children
            ],
            # Carried into the existing Planning diagnostics input. These
            # observations confer no new Writer or candidate authority.
            "visual_child_shortfall_diagnostics": short_children,
            "target_duration": round(target, 6),
            "eligible_capacity": round(eligible, 6),
            "shortfall": round(
                sum(float(value.get("shortfall") or 0.0) for value in children),
                6,
            ),
            "allowed_source_ids": allowed_source_ids,
            "accepted_evidence": accepted,
            "required_distinct_source_count": required_distinct,
            "eligible_distinct_source_ids": eligible_source_ids,
            "eligible_distinct_source_count": len(eligible_source_ids),
            "distinct_source_shortfall": max(
                0, required_distinct - len(eligible_source_ids)
            ),
        }
        projected_rows.append(row)

    projected = {
        **dict(capacity_report),
        "visual_capacity_report_fingerprint": str(
            capacity_report.get("fingerprint") or ""
        ),
        "capacity_projection_policy_version": (
            "atomic-visual-capacity-to-narration-unit-v2-parent-text"
        ),
        "beat_capacities": projected_rows,
        "infeasible_beat_ids": [
            str(value["beat_id"])
            for value in projected_rows
            if _capacity_row_is_infeasible(value)
        ],
    }
    projected.pop("fingerprint", None)
    projected["fingerprint"] = fingerprint(projected)
    if diagnostic_path is not None:
        # This sidecar is observational. It never changes assignment capacity,
        # Writer scope, support requirements, or the actual visual report.
        diagnostic: dict[str, Any] = {
            "schema_version": "1.0.0",
            "policy_version": "narration-capacity-child-shortfalls-v1",
            "visual_capacity_report_fingerprint": str(
                capacity_report.get("fingerprint") or ""
            ),
            "narration_capacity_projection_fingerprint": projected["fingerprint"],
            "diagnostic_only": True,
            "writer_authority_changed": False,
            "assignment_capacity_changed": False,
            "children": child_shortfall_diagnostics,
        }
        diagnostic["fingerprint"] = fingerprint(diagnostic)
        write_json_atomic(diagnostic_path, diagnostic)
    return projected


def _is_current_source_gap_replacement(
    authority_result: Mapping[str, Any],
) -> bool:
    revision = authority_result.get("planning_revision_request")
    return (
        isinstance(revision, Mapping)
        and revision.get("reason_kind")
        == "planning_source_gap_editorial_replacement"
    )


def _capacity_script_adaptation_scope(
    capacity_repair_context: Mapping[str, Any],
) -> tuple[dict[str, Any], list[dict[str, Any]] | None]:
    current = capacity_repair_context.get("current_plan")
    if not isinstance(current, Mapping) or not isinstance(current.get("beats"), list):
        raise ValueError("adaptive capacity repair requires the accepted baseline beats")
    baseline = [dict(value) for value in current["beats"]]
    baseline_ids = [str(value.get("beat_id") or "") for value in baseline]
    if not baseline_ids or any(not value for value in baseline_ids):
        raise ValueError("adaptive capacity repair baseline beat IDs are invalid")
    if len(set(baseline_ids)) != len(baseline_ids):
        raise ValueError("adaptive capacity repair baseline beat IDs are duplicated")

    if (
        capacity_repair_context.get("narration_rewrite_mode")
        == "single_pass_full_document_naturalness"
    ):
        # This is an explicit whole-manuscript reauthoring request, not a
        # capacity-local patch.  Sol still receives the accepted baseline and
        # protected anchors, but the result is reconstructed from the new
        # lossless narration units instead of being forced back into the old
        # beat identities.  Character similarity remains audit-only: preserving
        # a mechanical sentence skeleton would defeat the requested rewrite.
        return (
            _script_adaptation_scope(
                mode="single_pass_full_document_naturalness",
                editable_beat_ids=baseline_ids,
                maximum_total_change_ratio=1.0,
                maximum_per_beat_change_ratio=1.0,
                enforce_character_change_limits=False,
                preserve_anchor_order=False,
            ),
            None,
        )

    material = capacity_repair_context.get("material_feedback_decision")
    if not isinstance(material, Mapping) or not isinstance(material.get("decisions"), list):
        raise ValueError(
            "adaptive capacity repair requires a backend material-feedback decision"
        )
    editable = [
        str(value.get("beat_id") or "")
        for value in material["decisions"]
        if isinstance(value, Mapping)
        and str(value.get("action") or "") in {"adapt_script", "acquire_and_adapt"}
    ]
    support_reclassification = [
        str(value.get("beat_id") or "")
        for value in material["decisions"]
        if isinstance(value, Mapping)
        and str(value.get("action") or "") == "reclassify_support"
    ]
    if any(value not in baseline_ids for value in editable):
        raise ValueError("material feedback authorized an unknown editable beat")
    if any(value not in baseline_ids for value in support_reclassification):
        raise ValueError(
            "material feedback authorized an unknown support-reclassification beat"
        )
    raw_duplicate_groups = capacity_repair_context.get(
        "cross_unit_duplicate_visual_obligation_groups", ()
    )
    if not isinstance(raw_duplicate_groups, (list, tuple)):
        raise ValueError(
            "cross-unit duplicate visual obligation scope must be a sequence"
        )
    baseline_by_id = {
        str(value["beat_id"]): value for value in baseline
    }
    baseline_position = {
        beat_id: index for index, beat_id in enumerate(baseline_ids)
    }
    duplicate_groups: list[dict[str, Any]] = []
    duplicate_member_ids: set[str] = set()
    for raw_group in raw_duplicate_groups:
        if not isinstance(raw_group, Mapping):
            raise ValueError(
                "cross-unit duplicate visual obligation group is malformed"
            )
        group = dict(raw_group)
        member_ids = [
            str(value)
            for value in group.get("narration_unit_ids", ())
            if str(value)
        ]
        if (
            len(member_ids) != 2
            or len(set(member_ids)) != 2
            or any(value not in editable for value in member_ids)
            or duplicate_member_ids.intersection(member_ids)
            or member_ids != sorted(
                member_ids, key=lambda value: baseline_position.get(value, -1)
            )
        ):
            raise ValueError(
                "cross-unit duplicate visual obligation exceeds Writer authority"
            )
        left_position = baseline_position.get(member_ids[0], -100)
        right_position = baseline_position.get(member_ids[1], 100)
        expected_bridge_ids = baseline_ids[left_position + 1 : right_position]
        frozen_bridge_rows = group.get(
            "frozen_intervening_narration_units", ()
        )
        if not isinstance(frozen_bridge_rows, (list, tuple)):
            raise ValueError(
                "cross-unit duplicate visual obligation bridge is malformed"
            )
        frozen_bridge_ids = [
            str(value.get("narration_unit_id") or "")
            for value in frozen_bridge_rows
            if isinstance(value, Mapping)
        ]
        if (
            not (1 <= right_position - left_position <= 2)
            or frozen_bridge_ids != expected_bridge_ids
            or any(value in editable for value in expected_bridge_ids)
            or group.get("narration_unit_identity_must_remain") is not True
            or group.get("intervening_narration_frozen") is not True
        ):
            raise ValueError(
                "cross-unit duplicate visual obligation local window is invalid"
            )
        for bridge_row, bridge_id in zip(
            frozen_bridge_rows, expected_bridge_ids
        ):
            expected_hash = hashlib.sha256(
                str(baseline_by_id[bridge_id].get("text") or "").encode("utf-8")
            ).hexdigest()
            if str(bridge_row.get("text_sha256") or "") != expected_hash:
                raise ValueError(
                    "cross-unit duplicate visual obligation bridge binding changed: "
                    + bridge_id
                )
        duplicate_member_ids.update(member_ids)
        duplicate_groups.append(group)
    authorized_anchor_removal_fragments = [
        str(fragment)
        for decision in material["decisions"]
        if isinstance(decision, Mapping)
        and (
            decision.get("framework_authority_override")
            == "terminal_unsupported_atomic_fragment_removal_v2"
            or any(
                isinstance(child, Mapping)
                and child.get("framework_authority_override")
                == "terminal_unsupported_atomic_fragment_removal_v2"
                for child in decision.get("source_visual_decisions", ())
            )
        )
        for fragment in decision.get("required_removed_text_fragments", ())
        if str(fragment)
    ]
    scope = _script_adaptation_scope(
        mode="capacity_whitelisted_patch",
        editable_beat_ids=editable,
        maximum_total_change_ratio=MAX_CAPACITY_ADAPTATION_TOTAL_CHANGE_RATIO,
        maximum_per_beat_change_ratio=MAX_CAPACITY_ADAPTATION_PER_BEAT_CHANGE_RATIO,
        visual_support_reclassification_beat_ids=support_reclassification,
        mergeable_beat_ids=[
            value for value in editable if value not in duplicate_member_ids
        ],
        frozen_merge_windows=(
            [dict(value) for value in capacity_repair_context.get(
                "frozen_merge_windows", ()
            ) if isinstance(value, Mapping)]
        ),
        joint_rewrite_groups=(
            [dict(value) for value in capacity_repair_context.get(
                "joint_rewrite_groups", ()
            ) if isinstance(value, Mapping)]
        ),
        cross_unit_duplicate_visual_obligation_groups=duplicate_groups,
        authorized_anchor_removal_fragments=(
            authorized_anchor_removal_fragments
        ),
    )
    return scope, baseline


def _text_change_metrics(before: str, after: str) -> dict[str, Any]:
    left = _normalized_text(before)
    right = _normalized_text(after)
    matcher = SequenceMatcher(None, left, right, autojunk=False)
    deleted = 0
    inserted = 0
    for operation, left_start, left_end, right_start, right_end in matcher.get_opcodes():
        if operation in {"delete", "replace"}:
            deleted += left_end - left_start
        if operation in {"insert", "replace"}:
            inserted += right_end - right_start
    changed = deleted + inserted
    return {
        "before_characters": len(left),
        "after_characters": len(right),
        "deleted_characters": deleted,
        "inserted_characters": inserted,
        "changed_characters": changed,
        "change_ratio": round(changed / max(1, len(left)), 6),
        "sequence_similarity": round(matcher.ratio(), 6),
        "sequence_dissimilarity": round(1.0 - matcher.ratio(), 6),
    }


def _freeze_capacity_plan_contracts(
    raw_plan: Mapping[str, Any],
    *,
    baseline_beats: Sequence[Mapping[str, Any]],
    scope: Mapping[str, Any],
) -> dict[str, Any]:
    """Keep a local capacity patch from invalidating unrelated visual work."""

    result = dict(raw_plan)
    raw_beats = raw_plan.get("beats")
    if not isinstance(raw_beats, list):
        return result
    baseline_by_id = {
        str(value.get("beat_id") or ""): dict(value)
        for value in baseline_beats
        if str(value.get("beat_id") or "")
    }
    editable = {
        str(value) for value in scope.get("editable_beat_ids", ()) if str(value)
    }
    support_authorized = {
        str(value)
        for value in scope.get(
            "visual_support_reclassification_beat_ids", ()
        )
        if str(value)
    }
    route_authorized = (
        editable
        if scope.get("may_change_routing_and_evidence_refs") is True
        else set()
    )
    semantic_fields = (
        "type",
        "entities",
        "time_period",
        "visual_requirements",
        "atomic_visual_contract",
        "visual_support_mode",
        "visual_support_requirement",
        "evidence_requirement",
        "importance",
    )
    route_fields = (
        "routing_mode",
        "allowed_source_ids",
        "minimum_distinct_source_count",
        "forbidden_source_ids",
        "routing_rationale",
        "evidence_refs",
    )
    frozen_rows: list[dict[str, Any]] = []
    for raw in raw_beats:
        row = dict(raw)
        beat_id = str(row.get("beat_id") or "")
        baseline = baseline_by_id.get(beat_id)
        if baseline is None:
            frozen_rows.append(row)
            continue
        narration_changed = (
            beat_id in editable
            and str(row.get("text") or "") != str(baseline.get("text") or "")
        )
        if beat_id not in editable:
            for field in semantic_fields:
                if field in baseline:
                    row[field] = baseline[field]
        elif beat_id not in support_authorized:
            # A bounded Writer rewrite invalidates the old verbatim anchor
            # bindings.  StructuredAutonomousPlanningProvider has already
            # regenerated and validated the complete visual contract against
            # the new immutable text, so keep that rebound contract while
            # freezing the evidence-strength decision.  Reusing the old
            # visual_requirements here made every legitimate rewrite that
            # removed an anchor word fail later in visual decomposition.
            for field in (
                "visual_support_mode",
                "visual_support_requirement",
                "evidence_requirement",
            ):
                if field in baseline:
                    row[field] = baseline[field]
            if not narration_changed:
                for field in (
                    "visual_requirements",
                    "atomic_visual_contract",
                ):
                    if field in baseline:
                        row[field] = baseline[field]
        if beat_id not in route_authorized:
            for field in route_fields:
                if field in baseline:
                    row[field] = baseline[field]
        frozen_rows.append(row)
    result["beats"] = frozen_rows
    return result


def _preserve_capacity_visual_contracts(
    beats: NarrativeBeatDocument,
    routing: BeatSourceRoutingPlan,
    *,
    baseline: NarrativeBeatDocument,
    scope: Mapping[str, Any],
) -> tuple[NarrativeBeatDocument, BeatSourceRoutingPlan]:
    """Carry accepted post-plan visual contracts through a local text patch."""

    support_authorized = {
        str(value)
        for value in scope.get("visual_support_reclassification_beat_ids", ())
        if str(value)
    }
    editable = {
        str(value) for value in scope.get("editable_beat_ids", ()) if str(value)
    }
    baseline_by_id = {value.beat_id: value.to_dict() for value in baseline.beats}
    payload = beats.to_dict()
    changed = False
    for row in payload["beats"]:
        beat_id = str(row.get("beat_id") or "")
        prior = baseline_by_id.get(beat_id)
        if prior is None or beat_id in support_authorized:
            continue
        narration_changed = (
            beat_id in editable
            and str(row.get("text") or "") != str(prior.get("text") or "")
        )
        frozen_fields = [
            "visual_support_mode",
            "visual_support_requirement",
            "evidence_requirement",
        ]
        if not narration_changed:
            frozen_fields[:0] = [
                "atomic_visual_contract",
                "visual_requirements",
            ]
        for field in frozen_fields:
            if field in prior and row.get(field) != prior[field]:
                row[field] = prior[field]
                changed = True
    if not changed:
        return beats, routing
    rebound = NarrativeBeatDocument.from_dict(payload)
    rebound_routing = BeatSourceRoutingPlan(
        project_id=routing.project_id,
        narrative_beats_fingerprint=narrative_beats_fingerprint(rebound),
        corpus_fingerprint=routing.corpus_fingerprint,
        routes=routing.routes,
        source_cardinality_groups=routing.source_cardinality_groups,
    )
    return rebound, rebound_routing


def _validate_bounded_script_adaptation(
    *,
    reference_script: str,
    baseline_beats: Sequence[Mapping[str, Any]] | None,
    candidate_beats: NarrativeBeatDocument,
    anchor_claims: Sequence[str],
    scope: Mapping[str, Any],
) -> dict[str, Any]:
    candidate_rows = [value.to_dict() for value in candidate_beats.beats]
    candidate_text = " ".join(str(value["text"]) for value in candidate_rows)
    # Capacity patches protect the currently accepted narration. Earlier
    # authorized Writer revisions may have replaced anchors that never occurred
    # in the initial draft; that draft is no longer their ordering baseline.
    anchor_reference = (
        " ".join(str(value["text"]) for value in baseline_beats)
        if baseline_beats is not None else reference_script
    )
    normalized_reference = _normalized_text(anchor_reference)
    normalized_candidate = _normalized_text(candidate_text)
    mode = str(scope.get("mode") or "")
    anchor_positions: list[int] = []
    reference_anchor_positions: list[int] = []
    anchor_preservation: list[dict[str, Any]] = []
    for anchor in anchor_claims:
        normalized_anchor = _normalized_text(anchor)
        reference_anchor_positions.append(normalized_reference.find(normalized_anchor))
        position = normalized_candidate.find(normalized_anchor)
        if position >= 0:
            anchor_preservation.append(
                {
                    "anchor": anchor,
                    "method": "exact",
                    "character_coverage": 1.0,
                    "longest_contiguous_ratio": 1.0,
                }
            )
        elif mode == "capacity_whitelisted_patch" and normalized_anchor:
            matcher = SequenceMatcher(
                None,
                normalized_anchor,
                normalized_candidate,
                autojunk=False,
            )
            blocks = [value for value in matcher.get_matching_blocks() if value.size]
            matched = sum(value.size for value in blocks)
            longest = max((value.size for value in blocks), default=0)
            coverage = matched / len(normalized_anchor)
            longest_ratio = longest / len(normalized_anchor)
            if coverage < 0.80 - 1e-9 or longest_ratio < 0.60 - 1e-9:
                raise ValueError(
                    "bounded_script_adaptation_removed_protected_anchor"
                )
            largest = max(blocks, key=lambda value: (value.size, -value.b))
            position = largest.b
            anchor_preservation.append(
                {
                    "anchor": anchor,
                    "method": "bounded_meaning_preservation",
                    "character_coverage": round(coverage, 6),
                    "longest_contiguous_ratio": round(longest_ratio, 6),
                }
            )
        else:
            raise ValueError("bounded_script_adaptation_removed_protected_anchor")
        anchor_positions.append(position)
    preserve_anchor_order = bool(
        scope.get("must_preserve_anchor_order", True)
    )
    # ``anchor_claims`` is an identity/presence list, not a narration outline.
    # Compare candidate order with the order in the immutable reference instead
    # of assuming that the request happened to enumerate anchors in prose order.
    # This also makes a byte-/normalization-identical no-revision plan incapable
    # of failing merely because a repeated or overlapping entity was listed late.
    if normalized_candidate == normalized_reference:
        anchor_order_preserved = True
    elif all(value >= 0 for value in reference_anchor_positions):
        reference_order = sorted(
            range(len(reference_anchor_positions)),
            key=lambda index: (reference_anchor_positions[index], index),
        )
        ordered_candidate_positions = [
            anchor_positions[index] for index in reference_order
        ]
        anchor_order_preserved = ordered_candidate_positions == sorted(
            ordered_candidate_positions
        )
    else:
        # Preserve the legacy fail-closed behavior for an invalid scope whose
        # protected anchor is not present in its own reference script.
        anchor_order_preserved = anchor_positions == sorted(anchor_positions)
    if preserve_anchor_order and not anchor_order_preserved:
        raise ValueError("bounded_script_adaptation_reordered_protected_anchors")

    maximum_total = float(scope.get("maximum_total_change_ratio", 0.0))
    maximum_per_beat = float(scope.get("maximum_per_beat_change_ratio", 0.0))
    enforce_character_limits = bool(
        scope.get("enforce_character_change_limits", True)
    )
    changes: list[dict[str, Any]] = []
    type_reclassifications: list[dict[str, str]] = []
    visual_support_reclassifications: list[dict[str, str]] = []
    if baseline_beats is None:
        total = _text_change_metrics(reference_script, candidate_text)
        # The first footage-grounded pass must split prose into narration beats
        # and often shorten it substantially. change_ratio counts a replacement
        # twice (delete + insert), so it rejected a genuinely bounded revision
        # even when two thirds of the normalized sequence was preserved. Enforce
        # the same 0..1 sequence-dissimilarity metric used by the per-beat guard.
        if (
            enforce_character_limits
            and total["sequence_dissimilarity"] > maximum_total + 1e-9
        ):
            raise ValueError(
                "bounded_script_adaptation_exceeded_initial_change_budget:"
                f"{total['sequence_dissimilarity']:.6f}>{maximum_total:.6f}"
            )
        baseline_fingerprint = fingerprint({"script": reference_script})
    else:
        baseline_rows = [dict(value) for value in baseline_beats]
        baseline_ids = [str(value.get("beat_id") or "") for value in baseline_rows]
        baseline_by_id = {
            str(value.get("beat_id") or ""): value for value in baseline_rows
        }
        baseline_positions = {
            beat_id: index for index, beat_id in enumerate(baseline_ids)
        }
        editable = {str(value) for value in scope.get("editable_beat_ids", [])}
        unknown = editable.difference(baseline_ids)
        if unknown:
            raise ValueError(
                "bounded_script_adaptation_scope_has_unknown_beats:" + ",".join(sorted(unknown))
            )
        mergeable = {
            str(value) for value in scope.get("mergeable_beat_ids", [])
        }
        raw_frozen_windows = scope.get("frozen_merge_windows", [])
        if not isinstance(raw_frozen_windows, (list, tuple)):
            raise ValueError(
                "bounded_script_adaptation_invalid_frozen_merge_scope"
            )
        frozen_window_by_target: dict[str, dict[str, Any]] = {}
        frozen_window_by_carrier: dict[str, dict[str, Any]] = {}
        occupied_frozen_ids: set[str] = set()
        for raw_window in raw_frozen_windows:
            if not isinstance(raw_window, Mapping):
                raise ValueError(
                    "bounded_script_adaptation_invalid_frozen_merge_scope"
                )
            target_id = str(raw_window.get("target_beat_id") or "")
            carrier_id = str(raw_window.get("carrier_beat_id") or "")
            direction = str(raw_window.get("direction") or "")
            try:
                minimum_clause_units = int(
                    raw_window.get("minimum_clause_effective_units")
                )
                maximum_clause_units = int(
                    raw_window.get("maximum_clause_effective_units")
                )
            except (TypeError, ValueError) as exc:
                raise ValueError(
                    "bounded_script_adaptation_invalid_frozen_merge_scope"
                ) from exc
            if (
                target_id not in baseline_by_id
                or carrier_id not in baseline_by_id
                or target_id == carrier_id
                or target_id not in editable
                or target_id not in mergeable
                or carrier_id in editable
                or target_id in occupied_frozen_ids
                or carrier_id in occupied_frozen_ids
                or minimum_clause_units < 1
                or maximum_clause_units < minimum_clause_units
            ):
                raise ValueError(
                    "bounded_script_adaptation_invalid_frozen_merge_scope"
                )
            relative_position = (
                baseline_positions[carrier_id] - baseline_positions[target_id]
            )
            expected_direction = (
                "target_before_carrier"
                if relative_position == 1
                else (
                    "target_after_carrier"
                    if relative_position == -1
                    else ""
                )
            )
            if direction != expected_direction:
                raise ValueError(
                    "bounded_script_adaptation_invalid_frozen_merge_adjacency:"
                    + target_id
                )
            frozen_carrier_text = str(raw_window.get("carrier_text") or "")
            frozen_language = str(raw_window.get("language") or "")
            baseline_carrier_text = str(
                baseline_by_id[carrier_id].get("text") or ""
            )
            frozen_carrier_hash = str(
                raw_window.get("carrier_text_sha256") or ""
            )
            if (
                not frozen_carrier_text
                or not frozen_language
                or frozen_carrier_text != baseline_carrier_text
                or not frozen_carrier_hash
                or frozen_carrier_hash
                != hashlib.sha256(
                    baseline_carrier_text.encode("utf-8")
                ).hexdigest()
            ):
                raise ValueError(
                    "bounded_script_adaptation_frozen_carrier_scope_mismatch:"
                    + carrier_id
                )
            window = {
                **dict(raw_window),
                "target_beat_id": target_id,
                "carrier_beat_id": carrier_id,
                "direction": direction,
                "minimum_clause_effective_units": minimum_clause_units,
                "maximum_clause_effective_units": maximum_clause_units,
                "carrier_text": frozen_carrier_text,
                "language": frozen_language,
            }
            frozen_window_by_target[target_id] = window
            frozen_window_by_carrier[carrier_id] = window
            occupied_frozen_ids.update((target_id, carrier_id))
        raw_joint_groups = scope.get("joint_rewrite_groups", [])
        if not isinstance(raw_joint_groups, (list, tuple)):
            raise ValueError("bounded_script_adaptation_invalid_joint_rewrite_scope")
        joint_group_by_merged: dict[str, dict[str, Any]] = {}
        joint_group_by_retained: dict[str, dict[str, Any]] = {}
        occupied_joint_ids: set[str] = set()
        for raw_group in raw_joint_groups:
            if not isinstance(raw_group, Mapping):
                raise ValueError("bounded_script_adaptation_invalid_joint_rewrite_scope")
            group = dict(raw_group)
            target_id = str(group.get("target_beat_id") or "")
            companion_id = str(group.get("companion_beat_id") or "")
            retained_id = str(group.get("retained_beat_id") or "")
            merged_id = str(group.get("merged_away_beat_id") or "")
            try:
                minimum_units = int(group.get("minimum_combined_effective_units"))
                maximum_units = int(group.get("maximum_combined_effective_units"))
            except (TypeError, ValueError) as exc:
                raise ValueError(
                    "bounded_script_adaptation_invalid_joint_rewrite_scope"
                ) from exc
            member_ids = {target_id, companion_id}
            expected_direction = (
                "target_into_previous"
                if baseline_positions.get(companion_id, -100)
                == baseline_positions.get(target_id, 100) - 1
                else "target_into_next"
                if baseline_positions.get(companion_id, -100)
                == baseline_positions.get(target_id, 100) + 1
                else ""
            )
            if (
                len(member_ids) != 2
                or member_ids != {retained_id, merged_id}
                or merged_id != target_id
                or retained_id != companion_id
                or any(value not in baseline_by_id for value in member_ids)
                or any(value not in editable or value not in mergeable for value in member_ids)
                or occupied_joint_ids.intersection(member_ids)
                or occupied_frozen_ids.intersection(member_ids)
                or abs(baseline_positions[target_id] - baseline_positions[companion_id]) != 1
                or str(group.get("direction") or "") != expected_direction
                or minimum_units < 2 * MIN_READABLE_CAPACITY_PATCH_UNITS
                or maximum_units < minimum_units
                or maximum_units > 33
                or not str(group.get("language") or "")
            ):
                raise ValueError("bounded_script_adaptation_invalid_joint_rewrite_scope")
            group["minimum_combined_effective_units"] = minimum_units
            group["maximum_combined_effective_units"] = maximum_units
            joint_group_by_merged[merged_id] = group
            joint_group_by_retained[retained_id] = group
            occupied_joint_ids.update(member_ids)
        candidate_ids = [str(value.get("beat_id") or "") for value in candidate_rows]
        candidate_id_set = set(candidate_ids)
        removed_ids = [value for value in baseline_ids if value not in candidate_id_set]
        expected_candidate_ids = [
            value for value in baseline_ids if value in candidate_id_set
        ]
        if candidate_ids != expected_candidate_ids or any(
            value not in baseline_ids for value in candidate_ids
        ):
            raise ValueError(
                "bounded_script_adaptation_changed_beat_order_or_added_identity"
            )
        if removed_ids:
            if not bool(scope.get("may_merge_adjacent_beats", False)) or any(
                value not in editable or value not in mergeable
                for value in removed_ids
            ):
                raise ValueError(
                    "bounded_script_adaptation_deleted_beat_outside_merge_scope"
                )
            for beat_id in removed_ids:
                frozen_window = frozen_window_by_target.get(beat_id)
                if frozen_window is not None:
                    carrier_id = str(frozen_window["carrier_beat_id"])
                    if carrier_id not in candidate_id_set:
                        raise ValueError(
                            "bounded_script_adaptation_frozen_merge_removed_carrier:"
                            + carrier_id
                        )
                    continue
                joint_group = joint_group_by_merged.get(beat_id)
                if joint_group is not None:
                    retained_id = str(joint_group["retained_beat_id"])
                    if retained_id not in candidate_id_set:
                        raise ValueError(
                            "bounded_script_adaptation_joint_rewrite_removed_retained:"
                            + retained_id
                        )
                    continue
                position = baseline_positions[beat_id]
                if (
                    position == 0
                    or baseline_ids[position - 1] not in candidate_id_set
                    or baseline_ids[position - 1] not in editable
                ):
                    raise ValueError(
                        "bounded_script_adaptation_merge_must_retain_editable_previous_beat:"
                        + beat_id
                    )
        elif candidate_ids != baseline_ids:
            raise ValueError(
                "bounded_script_adaptation_changed_beat_count_order_or_identity"
            )
        candidate_by_id = {
            str(value["beat_id"]): value for value in candidate_rows
        }
        active_joint_by_merged = {
            beat_id: joint_group_by_merged[beat_id]
            for beat_id in removed_ids
            if beat_id in joint_group_by_merged
        }
        for merged_id, group in active_joint_by_merged.items():
            retained_id = str(group["retained_beat_id"])
            combined_units = _narration_effective_units(
                str(candidate_by_id[retained_id].get("text") or ""),
                str(group["language"]),
            )
            if not (
                int(group["minimum_combined_effective_units"])
                <= combined_units
                <= int(group["maximum_combined_effective_units"])
            ):
                raise ValueError(
                    "bounded_script_adaptation_joint_rewrite_outside_bounds:"
                    f"{merged_id}->{retained_id}:{combined_units}"
                )
        active_frozen_by_target = {
            beat_id: frozen_window_by_target[beat_id]
            for beat_id in removed_ids
            if beat_id in frozen_window_by_target
        }
        active_frozen_by_carrier = {
            str(window["carrier_beat_id"]): window
            for window in active_frozen_by_target.values()
        }
        frozen_clause_units_by_target: dict[str, int] = {}
        for target_id, window in active_frozen_by_target.items():
            carrier_id = str(window["carrier_beat_id"])
            candidate_carrier_text = str(
                candidate_by_id[carrier_id].get("text") or ""
            )
            normalized_carrier = _normalized_text(
                str(window["carrier_text"])
            )
            normalized_combined = _normalized_text(candidate_carrier_text)
            direction = str(window["direction"])
            if direction == "target_before_carrier":
                if (
                    not normalized_carrier
                    or not candidate_carrier_text.endswith(
                        str(window["carrier_text"])
                    )
                ):
                    raise ValueError(
                        "bounded_script_adaptation_changed_frozen_carrier_text:"
                        + carrier_id
                    )
                raw_clause = candidate_carrier_text[
                    : len(candidate_carrier_text) - len(str(window["carrier_text"]))
                ].strip()
                normalized_clause = _normalized_text(raw_clause)
            else:
                if (
                    not normalized_carrier
                    or not candidate_carrier_text.startswith(
                        str(window["carrier_text"])
                    )
                ):
                    raise ValueError(
                        "bounded_script_adaptation_changed_frozen_carrier_text:"
                        + carrier_id
                    )
                raw_clause = candidate_carrier_text[
                    len(str(window["carrier_text"])) :
                ].strip()
                normalized_clause = _normalized_text(raw_clause)
            clause_units = _narration_effective_units(
                raw_clause, str(window["language"])
            )
            if _normalized_text(raw_clause) != normalized_clause:
                raise ValueError(
                    "bounded_script_adaptation_invalid_frozen_merge_boundary:"
                    + target_id
                )
            minimum_clause_units = int(
                window["minimum_clause_effective_units"]
            )
            maximum_clause_units = int(
                window["maximum_clause_effective_units"]
            )
            if not minimum_clause_units <= clause_units <= maximum_clause_units:
                raise ValueError(
                    "bounded_script_adaptation_frozen_merge_clause_outside_bounds:"
                    f"{target_id}:{clause_units} not in "
                    f"[{minimum_clause_units},{maximum_clause_units}]"
                )
            frozen_clause_units_by_target[target_id] = clause_units
        for before in baseline_rows:
            beat_id = str(before["beat_id"])
            if beat_id in removed_ids:
                metrics = _text_change_metrics(str(before.get("text") or ""), "")
                frozen_window = active_frozen_by_target.get(beat_id)
                if frozen_window is not None:
                    changes.append(
                        {
                            "beat_id": beat_id,
                            **metrics,
                            "change_authority": "frozen_capacity_merge_target",
                            "merge_into_beat_id": str(
                                frozen_window["carrier_beat_id"]
                            ),
                            "merge_direction": str(
                                frozen_window["direction"]
                            ),
                            "clause_effective_units": (
                                frozen_clause_units_by_target[beat_id]
                            ),
                        }
                    )
                    continue
                joint_group = active_joint_by_merged.get(beat_id)
                if joint_group is not None:
                    changes.append(
                        {
                            "beat_id": beat_id,
                            **metrics,
                            "change_authority": "joint_conflict_companion_merge",
                            "merge_into_beat_id": str(
                                joint_group["retained_beat_id"]
                            ),
                            "merge_direction": str(joint_group["direction"]),
                        }
                    )
                    continue
                changes.append(
                    {
                        "beat_id": beat_id,
                        **metrics,
                        "change_authority": "adjacent_capacity_merge",
                        "merge_into_beat_id": baseline_ids[
                            baseline_ids.index(beat_id) - 1
                        ],
                    }
                )
                continue
            after = candidate_by_id[beat_id]
            metrics = _text_change_metrics(
                str(before.get("text") or ""), str(after.get("text") or "")
            )
            frozen_carrier_window = active_frozen_by_carrier.get(beat_id)
            if (
                beat_id not in editable
                and frozen_carrier_window is None
                and metrics["changed_characters"]
            ):
                raise ValueError(
                    "bounded_script_adaptation_changed_frozen_beat:" + beat_id
                )
            # ``change_ratio`` double-counts a replacement as both deletion and
            # insertion and can therefore exceed 1.0, especially on short Chinese
            # sentences. Use the bounded 0..1 sequence dissimilarity metric for
            # both local and whole-script guards.
            if (
                enforce_character_limits
                and
                beat_id in editable
                and metrics["sequence_dissimilarity"] > maximum_per_beat + 1e-9
            ):
                capacity_shortening = (
                    mode == "capacity_whitelisted_patch"
                    and metrics["after_characters"] <= metrics["before_characters"]
                    and metrics["sequence_dissimilarity"] <= 0.85 + 1e-9
                )
                if not capacity_shortening:
                    raise ValueError(
                        "bounded_script_adaptation_exceeded_per_beat_budget:"
                        f"{beat_id}:{metrics['sequence_dissimilarity']:.6f}>"
                        f"{maximum_per_beat:.6f}"
                    )
                metrics = {
                    **metrics,
                    "change_authority": "capacity_short_beat_shortening",
                }
            if metrics["changed_characters"]:
                change = {"beat_id": beat_id, **metrics}
                if frozen_carrier_window is not None:
                    target_id = str(
                        frozen_carrier_window["target_beat_id"]
                    )
                    change.update(
                        {
                            "change_authority": (
                                "executor_frozen_capacity_carrier_merge"
                            ),
                            "merged_from_beat_id": target_id,
                            "merge_direction": str(
                                frozen_carrier_window["direction"]
                            ),
                            "clause_effective_units": (
                                frozen_clause_units_by_target[target_id]
                            ),
                        }
                    )
                changes.append(change)
            before_type = str(before.get("type") or "")
            after_type = str(after.get("type") or "")
            if before_type != after_type:
                if not bool(scope.get("may_reclassify_beat_type", False)):
                    raise ValueError(
                        "bounded_script_adaptation_changed_beat_type:" + beat_id
                    )
                type_reclassifications.append(
                    {
                        "beat_id": beat_id,
                        "before": before_type,
                        "after": after_type,
                    }
                )
            before_support = str(before.get("visual_support_requirement") or "")
            after_support = str(after.get("visual_support_requirement") or "")
            if before_support != after_support:
                transition = f"{before_support}->{after_support}"
                before_strictness = _visual_support_strictness(before_support)
                after_strictness = _visual_support_strictness(after_support)
                if after_strictness >= before_strictness:
                    visual_support_reclassifications.append(
                        {
                            "beat_id": beat_id,
                            "before": before_support,
                            "after": after_support,
                            "authority": "monotonic_tightening",
                        }
                    )
                    continue
                if _bounded_contextual_support_relaxation_allowed(
                    before_support=before_support,
                    after_support=after_support,
                    after=after,
                ):
                    visual_support_reclassifications.append(
                        {
                            "beat_id": beat_id,
                            "before": before_support,
                            "after": after_support,
                            "authority": "bounded_contextual_fallback",
                        }
                    )
                    continue
                allowed_support_ids = {
                    str(value)
                    for value in scope.get(
                        "visual_support_reclassification_beat_ids", []
                    )
                }
                allowed_transitions = {
                    str(value)
                    for value in scope.get(
                        "allowed_visual_support_reclassifications", []
                    )
                }
                if (
                    not bool(scope.get("may_reclassify_visual_support", False))
                    or beat_id not in allowed_support_ids
                    or transition not in allowed_transitions
                ):
                    raise ValueError(
                        "bounded_script_adaptation_changed_visual_support_outside_scope:"
                        f"{beat_id}:{transition}"
                    )
                visual_support_reclassifications.append(
                    {
                        "beat_id": beat_id,
                        "before": before_support,
                        "after": after_support,
                        "authority": "explicit_scope_whitelist",
                    }
                )
        baseline_text = " ".join(str(value.get("text") or "") for value in baseline_rows)
        total = _text_change_metrics(baseline_text, candidate_text)
        if (
            enforce_character_limits
            and total["sequence_dissimilarity"] > maximum_total + 1e-9
        ):
            raise ValueError(
                "bounded_script_adaptation_exceeded_total_change_budget:"
                f"{total['sequence_dissimilarity']:.6f}>{maximum_total:.6f}"
            )
        baseline_fingerprint = fingerprint({"beats": baseline_rows})

    return {
        "schema_version": "1.0.0",
        "decision_owner": "framework_executor",
        "policy_version": SCRIPT_ADAPTATION_AUTHORITY_VERSION,
        "scope": dict(scope),
        "baseline_fingerprint": baseline_fingerprint,
        "candidate_beats_fingerprint": fingerprint({"beats": candidate_rows}),
        "total_change_metrics": total,
        "character_change_limits_enforced": enforce_character_limits,
        "changed_beats": changes,
        "beat_type_reclassifications": type_reclassifications,
        "visual_support_reclassifications": visual_support_reclassifications,
        "anchor_claim_count": len(anchor_claims),
        "anchor_preservation_policy_version": (
            "capacity-bounded-meaning-preservation-v1"
        ),
        "anchor_preservation": anchor_preservation,
        "anchor_order_preserved": anchor_order_preserved,
        "anchor_order_enforced": preserve_anchor_order,
        "gate_passed": True,
        "mode": mode,
    }


def _visual_support_strictness(value: str) -> int:
    ranks = {
        "visual_support_optional": 0,
        "neutral_bridge_allowed": 1,
        "contextual_support_allowed": 2,
        "speaker_attribution_preferred": 3,
        "direct_evidence_required": 4,
    }
    if value not in ranks:
        raise ValueError("unknown_visual_support_requirement:" + value)
    return ranks[value]


def _bounded_contextual_support_relaxation_allowed(
    *,
    before_support: str,
    after_support: str,
    after: Mapping[str, Any],
) -> bool:
    """Allow bounded related B-roll or a constrained narrative bridge.

    A mixed analytical/factual narration sentence can be inherently impossible
    to prove literally in one shot.  Sol may classify it for contextual support
    only when the beat still names concrete visual entities/actions and retains
    an explicit negative constraint.  Downstream semantic VLM, 0.5 visual-
    credibility, 0.3 narrative-match, quality, and global-capacity gates remain
    unchanged. A narrative-transition beat may similarly move from contextual
    support to a neutral bridge; factual and concrete-action beats may not.
    """

    contextual_fallback = (
        before_support == "direct_evidence_required"
        and after_support == "contextual_support_allowed"
    )
    transition_bridge = (
        before_support == "contextual_support_allowed"
        and after_support == "neutral_bridge_allowed"
        and str(after.get("type") or "") == "narrative_transition"
    )
    if not (contextual_fallback or transition_bridge):
        return False
    if contextual_fallback and str(after.get("type") or "") == "concrete_action":
        return False
    requirements = after.get("visual_requirements")
    if not isinstance(requirements, Mapping):
        return False
    positive = [
        str(value).strip()
        for key in ("required_entities", "required_actions")
        for value in requirements.get(key, ())
        if str(value).strip()
    ]
    negative = [
        str(value).strip()
        for value in requirements.get("negative_constraints", ())
        if str(value).strip()
    ]
    return bool(positive and negative)


def _completed_adaptive_checkpoint_resume(
    checkpoint_dir: Path,
    repair_history: Sequence[Mapping[str, Any]],
    *,
    expected_resume_identity: Mapping[str, Any],
    current_feedback: Sequence[str] = (),
) -> tuple[int, tuple[str, ...]] | None:
    if not str(checkpoint_dir) or not checkpoint_dir.is_dir():
        return None
    progress_path = checkpoint_dir / "adaptive_progress.json"
    if not progress_path.is_file():
        return None
    try:
        progress = load_json(progress_path)
    except (OSError, TypeError, ValueError):
        return None
    if not isinstance(progress, Mapping):
        return None

    def reject_stale(reason: str) -> None:
        _archive_stale_adaptive_progress(
            checkpoint_dir,
            progress,
            reason=reason,
        )

    expected_identity = dict(expected_resume_identity)
    expected_identity_fingerprint = str(
        expected_identity.get("fingerprint") or ""
    )
    declared_progress_fingerprint = str(progress.get("fingerprint") or "")
    stored_identity = progress.get("resume_identity")
    if (
        progress.get("schema_version") != ADAPTIVE_PROGRESS_SCHEMA_VERSION
        or not declared_progress_fingerprint
        or declared_progress_fingerprint
        != fingerprint(
            {key: value for key, value in progress.items() if key != "fingerprint"}
        )
        or not isinstance(stored_identity, Mapping)
        or not expected_identity_fingerprint
        or expected_identity_fingerprint
        != fingerprint(
            {
                key: value
                for key, value in expected_identity.items()
                if key != "fingerprint"
            }
        )
        or dict(stored_identity) != expected_identity
        or progress.get("resume_identity_fingerprint")
        != expected_identity_fingerprint
    ):
        reject_stale("adaptive progress identity or envelope changed")
        return None
    attempt = int(progress.get("attempt") or 0)
    completed = int(progress.get("completed_evidence_chunks") or 0)
    total = int(progress.get("total_evidence_chunks") or 0)
    revision_path = (
        checkpoint_dir / f"adaptive_revision_attempt_{attempt:03d}.json"
    )
    if (
        attempt < 1
        or attempt > MAX_PLANNING_ATTEMPTS
        or progress.get("revision_complete") is not True
        or total < 1
        or completed != total
        or not revision_path.is_file()
    ):
        return None
    expected_chunks = tuple(
        checkpoint_dir
        / f"adaptive_evidence_chunk_{index:03d}_attempt_{attempt:03d}.json"
        for index in range(1, total + 1)
    )
    if not all(value.is_file() for value in expected_chunks):
        return None
    resume_feedback: tuple[str, ...] = ()
    if attempt == 1:
        resume_feedback = ()
    else:
        for index in range(len(repair_history) - 1, 0, -1):
            current = repair_history[index]
            previous = repair_history[index - 1]
            if (
                int(current.get("attempt") or 0) == attempt
                and int(previous.get("attempt") or 0) == attempt - 1
                and isinstance(previous.get("issues"), list)
            ):
                resume_feedback = tuple(
                    str(value).strip()
                    for value in previous["issues"]
                    if str(value).strip()
                )
                break
        else:
            reject_stale("adaptive progress feedback history is unavailable")
            return None
    effective_feedback = _merge_planning_feedback(
        current_feedback,
        resume_feedback,
    )
    if (
        progress.get("critic_feedback_fingerprint")
        != fingerprint({"critic_feedback": list(effective_feedback)})
        or progress.get("attempt_input_fingerprint")
        != adaptive_progress_attempt_input_fingerprint(
            expected_identity,
            attempt=attempt,
            critic_feedback=effective_feedback,
        )
    ):
        reject_stale("adaptive progress attempt or feedback identity changed")
        return None
    try:
        revision = load_json(revision_path)
    except (OSError, TypeError, ValueError):
        reject_stale("adaptive revision checkpoint is unreadable")
        return None
    prompt_versions = expected_identity.get("prompt_versions")
    expected_revision_prompt = (
        prompt_versions.get("adaptive_script_revision")
        if isinstance(prompt_versions, Mapping)
        else None
    )
    if (
        not isinstance(revision, Mapping)
        or revision.get("prompt_version") != expected_revision_prompt
        or not str(progress.get("revision_input_fingerprint") or "")
        or revision.get("input_fingerprint")
        != progress.get("revision_input_fingerprint")
    ):
        reject_stale("adaptive revision input identity changed")
        return None
    return attempt, resume_feedback


def _estimated_narration_duration(value: str, language: str) -> float:
    if language.casefold().startswith("zh"):
        units = _narration_effective_units(value, language)
        return round(units / 4.2, 3)
    words = _narration_effective_units(value, language)
    return round(words / 2.4, 3)


def _narration_effective_units(value: str, language: str) -> int:
    if language.casefold().startswith("zh"):
        return sum(character.isalnum() for character in value)
    return len(value.split())


def _calibrated_narration_duration(
    value: str,
    language: str,
    calibration: Mapping[str, Any],
) -> float | None:
    reference_units = int(calibration.get("reference_effective_units") or 0)
    reference_duration = float(calibration.get("reference_actual_duration") or 0.0)
    current_units = _narration_effective_units(value, language)
    if reference_units <= 0 or reference_duration <= 0.0 or current_units <= 0:
        return None
    return round(reference_duration * current_units / reference_units, 3)


def _retryable_candidate_shortage(exc: Exception) -> bool:
    """Return whether a correctly gated allocation failure can use more evidence.

    Production candidate-pool fingerprints bind the current visual-support
    policy, so assignment sees pools re-gated under the current
    direct-evidence/contextual-fallback contract.  Once that has happened, a
    targeted global ``uncovered`` result is a valid reason to deepen that beat's
    candidate pool.
    """

    current: BaseException | None = exc
    visited: set[int] = set()
    while current is not None and id(current) not in visited:
        visited.add(id(current))
        if isinstance(current, ProductionAssignmentCapacityError):
            infeasible = current.capacity_report.get("infeasible_beat_ids")
            if isinstance(infeasible, (list, tuple, set, frozenset)) and any(
                str(value).strip() for value in infeasible
            ):
                return True
        message = str(current).casefold()
        if (
            "production assignment beat " in message
            and " uncovered" in message
        ):
            return True
        if (
            "production assignment evidence capacity insufficient" in message
            and "shortfall=" in message
        ):
            return True
        if any(
            value in message
            for value in (
                "candidate pool is empty",
                "empty candidate pool",
                "no candidate passed",
                "no candidates passed",
            )
        ):
            return True
        current = current.__cause__ or current.__context__
    return False


def _is_idempotent_visual_planning_authority_replay(
    result: Mapping[str, Any],
    existing_final: Mapping[str, Any],
) -> bool:
    """Accept a byte-identical no-prose-change authority replay.

    A source-analysis refresh may require new evidence/routing bindings while
    the already accepted narration remains byte-identical.  The narration
    authority represents that as a no-revision result parented to the immutable
    canonical base, so it cannot satisfy the normal descendant-lineage check.
    Permit only that exact idempotent case; any prose patch or identity drift
    continues to fail closed.
    """

    final = result.get("canonical_narration_final")
    base = result.get("canonical_narration_base")
    request = result.get("planning_revision_request")
    writer = result.get("writer_patchset")
    naturalness = result.get("naturalness_patchset")
    if not all(
        isinstance(value, Mapping)
        for value in (final, base, request, writer, naturalness)
    ):
        return False
    assert isinstance(final, Mapping)
    assert isinstance(base, Mapping)
    assert isinstance(request, Mapping)
    assert isinstance(writer, Mapping)
    assert isinstance(naturalness, Mapping)
    final_text = str(final.get("full_text") or "")
    final_sha256 = hashlib.sha256(final_text.encode("utf-8")).hexdigest()
    if (
        not final_text
        or final.get("narration_id") != existing_final.get("narration_id")
        or final.get("full_text_sha256") != final_sha256
        or existing_final.get("full_text") != final_text
        or existing_final.get("full_text_sha256") != final_sha256
        or request.get("reason_kind")
        != "visual_planning_only_no_narration_revision"
        or request.get("full_rewrite_requested") is not False
        or request.get("parent_narration_id") != base.get("narration_id")
        or request.get("parent_full_text_sha256")
        != base.get("full_text_sha256")
        or writer.get("parent_narration_id")
        != request.get("parent_narration_id")
        or writer.get("parent_full_text_sha256")
        != request.get("parent_full_text_sha256")
        or list(writer.get("patches") or ())
        or list(naturalness.get("patches") or ())
    ):
        return False
    for payload in (final, existing_final):
        declared = payload.get("fingerprint")
        if declared != fingerprint(
            {key: value for key, value in payload.items() if key != "fingerprint"}
        ):
            return False
    return True


def _attached_capacity_report(exc: Exception) -> Mapping[str, Any] | None:
    current: BaseException | None = exc
    visited: set[int] = set()
    while current is not None and id(current) not in visited:
        visited.add(id(current))
        capacity_report = getattr(current, "capacity_report", None)
        if isinstance(capacity_report, Mapping):
            return capacity_report
        current = current.__cause__ or current.__context__
    return None


def _capacity_revision_trigger(exc: Exception) -> str:
    """Return the normalized trigger text that is covered by the revision hash."""

    return f"{type(exc).__name__}: {exc}".strip()


def _global_contention_refresh_beat_ids(
    capacity_report: Mapping[str, Any],
) -> set[str]:
    """Expand a fallback residual to its hard-routed evidence component.

    The exact allocator can prove that a plan is infeasible while the bounded
    deterministic fallback reports only the *last* beat that found no free
    source time.  That beat is not necessarily the source of the contention.
    Use the fallback's audited conflicting shot ids to find other beats on the
    same hard route, then close transitively over their positive-capacity
    evidence.  Flexible multi-source beats are deliberately not pulled into an
    exclusive-route retry merely because they expose the same shot as an
    alternative.

    This changes only which existing pools are deepened.  Candidate gates,
    source routes, narration, and the Top-K ceiling remain unchanged.
    """

    if _is_proven_global_assignment_conflict_report(capacity_report):
        conflict = capacity_report["global_assignment_conflict"]
        affected = {
            str(value).strip()
            for value in conflict["relief_target_beat_ids"]
            if str(value).strip()
        }
        for group in conflict["conflict_groups"]:
            affected.update(
                str(value).strip()
                for value in group["beat_ids"]
                if str(value).strip()
            )
        return affected

    residual = capacity_report.get("global_assignment_residual")
    capacities = capacity_report.get("beat_capacities")
    if not isinstance(residual, Mapping) or not isinstance(capacities, list):
        return set()
    failed_beat_id = str(residual.get("beat_id") or "").strip()
    conflicting_value = residual.get("globally_conflicting_qualified_shot_ids")
    if not failed_beat_id or not isinstance(
        conflicting_value, (list, tuple, set, frozenset)
    ):
        return set()
    active_shot_ids = {
        str(value).strip() for value in conflicting_value if str(value).strip()
    }
    if not active_shot_ids:
        return {failed_beat_id}

    rows_by_id = {
        str(row.get("beat_id") or "").strip(): row
        for row in capacities
        if isinstance(row, Mapping) and str(row.get("beat_id") or "").strip()
    }
    failed_row = rows_by_id.get(failed_beat_id)
    if not isinstance(failed_row, Mapping):
        return {failed_beat_id}
    failed_mode = str(failed_row.get("routing_mode") or "").strip()
    failed_allowed_value = failed_row.get("allowed_source_ids")
    if not failed_mode or not isinstance(
        failed_allowed_value, (list, tuple, set, frozenset)
    ):
        return {failed_beat_id}
    failed_allowed = {
        str(value).strip() for value in failed_allowed_value if str(value).strip()
    }
    if not failed_allowed:
        return {failed_beat_id}

    evidence_by_beat: dict[str, set[str]] = {}
    for beat_id, row in rows_by_id.items():
        mode = str(row.get("routing_mode") or "").strip()
        allowed_value = row.get("allowed_source_ids")
        if not isinstance(allowed_value, (list, tuple, set, frozenset)):
            continue
        allowed = {
            str(value).strip() for value in allowed_value if str(value).strip()
        }
        if mode != failed_mode or allowed != failed_allowed:
            continue
        evidence_value = row.get("accepted_evidence")
        if not isinstance(evidence_value, list):
            continue
        positive_shot_ids: set[str] = set()
        for evidence in evidence_value:
            if not isinstance(evidence, Mapping):
                continue
            try:
                safe_duration = float(evidence.get("safe_duration") or 0.0)
            except (TypeError, ValueError):
                continue
            shot_id = str(evidence.get("qualified_shot_id") or "").strip()
            if safe_duration > 1e-6 and shot_id:
                positive_shot_ids.add(shot_id)
        if positive_shot_ids:
            evidence_by_beat[beat_id] = positive_shot_ids

    affected = {failed_beat_id}
    remaining = set(evidence_by_beat).difference(affected)
    changed = True
    while changed:
        changed = False
        for beat_id in sorted(tuple(remaining)):
            evidence = evidence_by_beat[beat_id]
            if not evidence.intersection(active_shot_ids):
                continue
            affected.add(beat_id)
            remaining.remove(beat_id)
            active_shot_ids.update(evidence)
            changed = True
    return affected


def _candidate_shortage_beat_ids(exc: Exception) -> set[str]:
    beat_ids: set[str] = set()
    current: BaseException | None = exc
    visited: set[int] = set()
    while current is not None and id(current) not in visited:
        visited.add(id(current))
        capacity_report = getattr(current, "capacity_report", None)
        if isinstance(capacity_report, Mapping):
            beat_ids.update(_global_contention_refresh_beat_ids(capacity_report))
            infeasible = capacity_report.get("infeasible_beat_ids")
            if isinstance(infeasible, (list, tuple, set, frozenset)):
                beat_ids.update(
                    str(value).strip()
                    for value in infeasible
                    if str(value).strip()
                )
            capacities = capacity_report.get("beat_capacities")
            if isinstance(capacities, list):
                for row in capacities:
                    if not isinstance(row, Mapping):
                        continue
                    try:
                        infeasible_row = _capacity_row_is_infeasible(row)
                    except ValueError:
                        continue
                    beat_id = str(row.get("beat_id") or "").strip()
                    if infeasible_row and beat_id:
                        beat_ids.add(beat_id)
        message = str(current)
        beat_ids.update(
            re.findall(r"production assignment beat ([A-Za-z0-9_.-]+)", message)
        )
        beat_ids.update(
            re.findall(r"\b([A-Za-z0-9_.-]+)\s+shortfall=", message)
        )
        current = current.__cause__ or current.__context__
    return beat_ids


def _retryable_transient_provider_failure(exc: Exception) -> bool:
    message = str(exc).casefold()
    return any(
        value in message
        for value in (
            "http 408",
            "408 client error",
            "http 429",
            "429 client error",
            "too many requests",
            "http 500",
            "500 server error",
            "internal server error",
            "http 502",
            "http 503",
            "http 504",
            "bad gateway",
            "service unavailable",
            "service_unavailable",
            "server_is_overloaded",
            "server is overloaded",
            "responses sse returned transient",
            "transient provider circuit open",
            "readtimeout",
            "read timed out",
            "request timeout",
            "connection reset",
            "connection aborted",
        )
    )


def _next_transient_failure_streak(
    previous: int,
    *,
    semantic_progress: bool,
) -> int:
    """Count consecutive no-progress failures, not lifetime provider turbulence."""
    return 1 if semantic_progress else max(0, int(previous)) + 1


def _utc_timestamp(now: datetime | None = None) -> str:
    value = now or datetime.now(timezone.utc)
    if value.tzinfo is None:
        value = value.replace(tzinfo=timezone.utc)
    return value.astimezone(timezone.utc).isoformat()


def _parse_utc_timestamp(value: Any) -> datetime | None:
    if not isinstance(value, str) or not value.strip():
        return None
    try:
        parsed = datetime.fromisoformat(value.strip().replace("Z", "+00:00"))
    except ValueError:
        return None
    if parsed.tzinfo is None:
        parsed = parsed.replace(tzinfo=timezone.utc)
    return parsed.astimezone(timezone.utc)


def _is_transient_retry_history_row(row: Mapping[str, Any]) -> bool:
    if row.get("stage") != "edit" or row.get("success") is True:
        return False
    action = str(row.get("action") or "").casefold()
    if "transient provider" in action:
        return True
    return _retryable_transient_provider_failure(
        RuntimeError(str(row.get("error") or ""))
    )


def _recent_transient_retry_state(
    history: Sequence[Mapping[str, Any]],
    *,
    current_cache_entries: int,
    now: datetime | None = None,
) -> tuple[int, int, float]:
    """Restore a bounded retry window across immediate process resumes.

    Older histories did not contain timestamps and are intentionally ignored so
    this policy does not permanently block existing projects.  A successful edit
    clears the window; semantic cache progress clears only the consecutive
    no-progress streak, while the total turbulence cap remains bounded.
    """

    current = now or datetime.now(timezone.utc)
    if current.tzinfo is None:
        current = current.replace(tzinfo=timezone.utc)
    current = current.astimezone(timezone.utc)
    cutoff = current - timedelta(seconds=TRANSIENT_PROVIDER_CIRCUIT_COOLDOWN_SECONDS)
    recent_rows: list[tuple[datetime, Mapping[str, Any]]] = []
    for row in history:
        timestamp = _parse_utc_timestamp(row.get("recorded_at"))
        if timestamp is not None and cutoff <= timestamp <= current:
            recent_rows.append((timestamp, row))
    recent_rows.sort(key=lambda value: value[0])

    total = 0
    consecutive = 0
    active_transient_times: list[datetime] = []
    last_transient_cache_entries: int | None = None
    for timestamp, row in recent_rows:
        if row.get("stage") != "edit":
            continue
        if row.get("success") is True:
            total = 0
            consecutive = 0
            active_transient_times.clear()
            last_transient_cache_entries = None
            continue
        if not _is_transient_retry_history_row(row):
            consecutive = 0
            continue
        total += 1
        active_transient_times.append(timestamp)
        consecutive = _next_transient_failure_streak(
            consecutive,
            semantic_progress=bool(
                row.get("semantic_progress_since_previous_failure", False)
            ),
        )
        try:
            last_transient_cache_entries = int(row.get("semantic_cache_entries"))
        except (TypeError, ValueError):
            last_transient_cache_entries = None

    if (
        last_transient_cache_entries is not None
        and current_cache_entries > last_transient_cache_entries
    ):
        consecutive = 0
    retry_after = 0.0
    if active_transient_times:
        retry_after = max(
            0.0,
            TRANSIENT_PROVIDER_CIRCUIT_COOLDOWN_SECONDS
            - (current - active_transient_times[0]).total_seconds(),
        )
    return consecutive, total, retry_after


def _resume_candidate_refresh_beat_ids(
    repair_history: Sequence[Mapping[str, Any]],
) -> set[str]:
    """Resume the latest failed edit at its audited shortage scope."""

    for row in reversed(repair_history):
        stage = str(row.get("stage") or "")
        if not stage:
            continue
        if stage != "edit" or bool(row.get("success")):
            return set()
        values = row.get("refresh_beat_ids")
        if not isinstance(values, list):
            return set()
        return {str(value) for value in values if str(value).strip()}
    return set()


def _insufficient_candidate_pool_beat_ids(output: Path) -> set[str]:
    path = output / "beat_candidate_pools.json"
    if not path.is_file():
        return set()
    try:
        pools = load_production_candidate_pools(path)
    except (OSError, TypeError, ValueError):
        return set()
    return {
        pool.beat_id
        for pool in pools.pools
        if pool.insufficient_candidates
    }


def _next_targeted_candidate_depth(
    output: Path,
    beat_ids: set[str],
    *,
    current_depth: int,
) -> int | None:
    """Return a deeper Top-K while any affected beat can still benefit."""

    if not beat_ids:
        return None
    path = output / "beat_candidate_pools.json"
    if not path.is_file():
        return None
    try:
        pools = load_production_candidate_pools(path)
        by_beat = {pool.beat_id: pool for pool in pools.pools}
        prior_depths = [
            int(by_beat[beat_id].requested_candidate_count)
            for beat_id in sorted(beat_ids)
        ]
    except (KeyError, OSError, TypeError, ValueError):
        return None
    if not prior_depths:
        return None
    deepenable = [value for value in prior_depths if value < 20]
    if not deepenable:
        return None
    if any(value >= 20 for value in prior_depths):
        return 20
    return min(20, max(int(current_depth), *deepenable) + 5)


def _candidate_assignment_attempt_limit(beat_count: int) -> int:
    """Bound global retries without spending every beat's depth budget at once.

    ``MAX_EDIT_ATTEMPTS`` is the number of meaningful candidate-depth states
    for one beat (10, 15, and 20).  Assignment is global, so repairing one
    shortage can expose a different beat that is still serialized at depth 10.
    Give each beat its own two bounded depth upgrades while retaining a finite
    project-level guard.  The per-beat Top-K ceiling and every acceptance gate
    remain unchanged.
    """

    count = int(beat_count)
    if count < 1:
        raise ValueError("candidate assignment requires at least one beat")
    return 1 + ((MAX_EDIT_ATTEMPTS - 1) * count)


def _candidate_pool_beat_ids_below_ceiling(
    output: Path,
    beat_ids: set[str],
    *,
    ceiling: int = 20,
) -> set[str]:
    """Return only shortage beats whose serialized pool can deepen."""

    if not beat_ids:
        return set()
    path = output / "beat_candidate_pools.json"
    if not path.is_file():
        return set(beat_ids)
    try:
        pools = load_production_candidate_pools(path)
        by_beat = {pool.beat_id: pool for pool in pools.pools}
        return {
            beat_id
            for beat_id in beat_ids
            if beat_id not in by_beat
            or int(by_beat[beat_id].requested_candidate_count) < ceiling
        }
    except (OSError, TypeError, ValueError):
        return set(beat_ids)


def _successful_capacity_revision_count(
    revisions: Sequence[Mapping[str, Any]],
) -> int:
    """Count only revisions whose plan and narration were durably committed."""

    semantic_artifacts = (
        "story_plan",
        "unified_script",
        "narrative_beats",
        "narration_artifact",
    )
    count = 0
    for value in revisions:
        if str(value.get("status") or "") != "completed":
            continue
        prior = value.get("prior_artifacts")
        current = value.get("new_artifacts")
        if not isinstance(prior, Mapping) or not isinstance(current, Mapping):
            # Preserve the historical interpretation for legacy rows that do
            # not carry the artifact fingerprints needed to distinguish a
            # semantic commit from an atomic-visual route preflight.
            count += 1
            continue
        has_complete_semantic_audit = all(
            prior.get(name) is not None and current.get(name) is not None
            for name in semantic_artifacts
        )
        if has_complete_semantic_audit and all(
            prior[name] == current[name] for name in semantic_artifacts
        ):
            # A route/support preflight can durably change visual children
            # while leaving the owning story, script, narration beats, and
            # voice byte-identical. It is auditable in the bounded history,
            # but it is not a successful semantic revision and must not spend
            # the independent script-rewrite budget.
            continue
        count += 1
    return count


def _coordinate_candidate_and_material_repair(
    output: Path,
    beat_ids: set[str],
    *,
    current_depth: int,
    retryable: bool,
    adaptive_material_feedback: bool,
    capacity_error: bool,
    global_contention: bool = False,
    global_contention_material_repair_authorized: bool = False,
) -> tuple[bool, int | None, bool]:
    """Coordinate pool deepening before joint footage/script intervention."""

    next_depth = (
        _next_targeted_candidate_depth(
            output,
            beat_ids,
            current_depth=current_depth,
        )
        if retryable and beat_ids
        else None
    )
    targeted_candidate_retry = next_depth is not None
    material_feedback_handoff = (
        capacity_error
        and adaptive_material_feedback
        and not targeted_candidate_retry
        and (
            not global_contention
            or global_contention_material_repair_authorized
        )
    )
    return targeted_candidate_retry, next_depth, material_feedback_handoff


def _is_global_assignment_contention_report(
    capacity_report: Mapping[str, Any] | None,
) -> bool:
    """Distinguish allocator contention from a true per-beat evidence gap."""

    if not isinstance(capacity_report, Mapping):
        return False
    if _is_proven_global_assignment_conflict_report(capacity_report):
        return True
    residual = capacity_report.get("global_assignment_residual")
    if not isinstance(residual, Mapping):
        return False
    beat_id = str(residual.get("beat_id") or "").strip()
    try:
        uncovered = float(residual.get("uncovered_duration") or 0.0)
    except (TypeError, ValueError):
        return False
    return bool(beat_id and uncovered > 1e-6)


def _is_proven_global_assignment_conflict_report(
    capacity_report: Mapping[str, Any] | None,
) -> bool:
    """Authorize footage repair only for a constructive exact-model proof."""

    if not isinstance(capacity_report, Mapping):
        return False
    conflict = capacity_report.get("global_assignment_conflict")
    if not isinstance(conflict, Mapping):
        return False
    strict_flags = {
        "same_exact_model_confirmed_infeasible": True,
        "correction_optimal": True,
        "synthetic_material_witness_validated": True,
        "existing_coefficients_rhs_bounds_unchanged": True,
        "synthetic_route_extension_applied": True,
        "acceptance_gates_changed": False,
        "duplicate_policy_changed": False,
        "script_changed": False,
        "material_repair_authorized": True,
    }
    if any(conflict.get(key) is not expected for key, expected in strict_flags.items()):
        return False
    try:
        if (
            int(conflict.get("original_solver_status")) != 2
            or int(conflict.get("confirmation_solver_status")) != 2
            or int(conflict.get("correction_solver_status")) != 0
            or int(conflict.get("minimum_relaxed_beat_count")) < 1
        ):
            return False
    except (TypeError, ValueError):
        return False
    targets = conflict.get("relief_target_beat_ids")
    groups = conflict.get("conflict_groups")
    if not isinstance(targets, list) or not isinstance(groups, list):
        return False
    target_ids = [str(value).strip() for value in targets if str(value).strip()]
    if (
        not target_ids
        or len(target_ids) != len(set(target_ids))
        or int(conflict["minimum_relaxed_beat_count"]) != len(target_ids)
        or set(target_ids) != set(capacity_report.get("infeasible_beat_ids", ()))
    ):
        return False
    group_targets: list[str] = []
    for group in groups:
        if not isinstance(group, Mapping):
            return False
        target = str(group.get("relief_target_beat_id") or "").strip()
        beat_ids = group.get("beat_ids")
        try:
            required_duration = float(
                group.get("witness_new_accepted_duration_seconds") or 0.0
            )
            required_shots = int(group.get("required_new_unique_shot_count") or 0)
            source_count = int(group.get("synthetic_source_count") or 0)
        except (TypeError, ValueError):
            return False
        if (
            not target
            or not isinstance(beat_ids, list)
            or target not in beat_ids
            or required_duration <= 1e-6
            or required_shots < 1
            or source_count < 1
        ):
            return False
        group_targets.append(target)
    return len(group_targets) == len(set(group_targets)) and set(group_targets) == set(
        target_ids
    )


def _analyzed_supplemental_source_ids(
    output: Path,
    available_source_ids: Sequence[str],
) -> tuple[str, ...]:
    """Return appended sources that have durable, shot-level analysis artifacts.

    Search titles, channel metadata, and source narration are intentionally not
    consulted here.  Widening a route only makes these analyzed shot catalogs
    eligible for the normal semantic ranker and VLM; every production gate still
    runs unchanged on the next targeted retrieval.
    """

    available = set(available_source_ids)
    discovered: set[str] = set()
    revisions_root = output / "material_revisions"
    if not revisions_root.is_dir():
        return ()
    for addition_path in sorted(revisions_root.glob("round_*/addition.json")):
        try:
            addition = load_json(addition_path)
        except (OSError, TypeError, ValueError):
            continue
        rows = addition.get("added_sources") if isinstance(addition, Mapping) else None
        if not isinstance(rows, list):
            continue
        for row in rows:
            if not isinstance(row, Mapping):
                continue
            source_id = str(row.get("source_id") or "")
            source_root = output / "sources" / source_id
            if (
                source_id in available
                and (source_root / "stage_state.json").is_file()
                and (source_root / "shot_catalog.json").is_file()
            ):
                discovered.add(source_id)
    return tuple(sorted(discovered))


def _material_beat_contract_fingerprint(beat: NarrativeBeat) -> str:
    """Bind a material request to spoken content and evidence, never just its ID."""
    row = beat.to_dict()
    return fingerprint({key: row.get(key) for key in (
        "text", "type", "narration_unit_id", "shared_narration_span",
        "visual_requirements", "visual_support_requirement", "visual_support_mode",
        "visual_obligation_id", "atomic_visual_contract", "entity_scope",
        "evidence_requirement", "visual_only",
    )})


def _source_ids_by_beat_from_addition(
    addition: Mapping[str, Any],
    allowed_source_ids: Sequence[str],
    *,
    beats: NarrativeBeatDocument | None = None,
) -> dict[str, tuple[str, ...]]:
    allowed = set(allowed_source_ids)
    raw = addition.get("source_beat_bindings")
    if not isinstance(raw, Mapping):
        return {}
    by_beat: dict[str, set[str]] = {}
    current = {beat.beat_id: _material_beat_contract_fingerprint(beat)
               for beat in beats.beats} if beats is not None else None
    authority = addition.get("material_binding_authority", {})
    sealed = authority.get("beat_contract_fingerprints", {}) if isinstance(authority, Mapping) else {}
    if not isinstance(sealed, Mapping):
        sealed = {}
    for source_id, beat_ids in raw.items():
        source = str(source_id)
        if source not in allowed or not isinstance(beat_ids, (list, tuple)):
            continue
        for beat_id in beat_ids:
            beat = str(beat_id)
            if current is not None and (
                beat not in current or sealed.get(beat) != current[beat]
            ):
                # Legacy unsealed bindings remain audit evidence. The Planner
                # can still choose their sources from the current inventory.
                continue
            if beat:
                by_beat.setdefault(beat, set()).add(source)
    return {
        beat_id: tuple(sorted(source_ids))
        for beat_id, source_ids in by_beat.items()
    }


def _narration_source_ids_by_beat_from_addition(
    addition: Mapping[str, Any],
    allowed_source_ids: Sequence[str],
    narration_beats: NarrativeBeatDocument,
    visual_beats: NarrativeBeatDocument,
) -> dict[str, tuple[str, ...]]:
    """Lift strict visual-beat bindings to their parent narration units.

    Material feedback is decided after visual decomposition, so its durable
    binding normally names an atomic child such as ``beat_0006_v02``.  The
    frozen-plan reuse path operates one level earlier on narration-unit routes.
    Comparing the two ID spaces directly made the reuse path silently miss the
    acquired source and fall back to a fresh planning call.  Keep the original
    child binding for retrieval, while projecting only its parent identity for
    the coarse planning route.
    """

    strict = _source_ids_by_beat_from_addition(
        addition, allowed_source_ids,
        beats=visual_beats if any(
            beat.visual_requirements.spoken_spans for beat in narration_beats.beats
        ) else None,
    )
    if any(beat.visual_requirements.spoken_spans for beat in narration_beats.beats):
        parent_bindings = _source_ids_by_beat_from_addition(
            addition, allowed_source_ids, beats=narration_beats,
        )
        strict.update(parent_bindings)
    narration_ids = {beat.beat_id for beat in narration_beats.beats}
    parent_by_visual_id = {
        beat.beat_id: (beat.narration_unit_id or beat.beat_id)
        for beat in visual_beats.beats
    }
    by_parent: dict[str, set[str]] = {}
    for target_id, source_ids in strict.items():
        parent_id = (
            target_id
            if target_id in narration_ids
            else parent_by_visual_id.get(target_id, "")
        )
        if parent_id not in narration_ids:
            continue
        by_parent.setdefault(parent_id, set()).update(source_ids)
    return {
        beat_id: tuple(sorted(source_ids))
        for beat_id, source_ids in by_parent.items()
    }


def _analyzed_supplemental_source_ids_by_beat(
    output: Path,
    available_source_ids: Sequence[str],
    *,
    beats: NarrativeBeatDocument,
) -> dict[str, tuple[str, ...]]:
    """Return strict query-derived beat bindings for analyzed supplements."""

    available = set(available_source_ids)
    analyzed = set(_analyzed_supplemental_source_ids(output, available_source_ids))
    by_beat: dict[str, set[str]] = {}
    revisions_root = output / "material_revisions"
    if not revisions_root.is_dir():
        return {}
    found_binding_contract = False
    for addition_path in sorted(revisions_root.glob("round_*/addition.json")):
        try:
            addition = load_json(addition_path)
        except (OSError, TypeError, ValueError):
            continue
        if not isinstance(addition, Mapping) or not isinstance(
            addition.get("source_beat_bindings"), Mapping
        ):
            continue
        found_binding_contract = True
        bindings = _source_ids_by_beat_from_addition(
            addition,
            tuple(sorted(available & analyzed)),
            beats=beats,
        )
        for beat_id, source_ids in bindings.items():
            by_beat.setdefault(beat_id, set()).update(source_ids)
    if not found_binding_contract:
        return {}
    return {
        beat_id: tuple(sorted(source_ids))
        for beat_id, source_ids in by_beat.items()
    }


def _chapter_route_derived_supplemental_sources(
    beats: NarrativeBeatDocument,
    routing: BeatSourceRoutingPlan,
    target_beat_ids: set[str],
    supplemental_source_ids: Sequence[str],
    strict_source_ids_by_beat: Mapping[str, Sequence[str]],
    chapters: Sequence[Mapping[str, Any]],
    *,
    global_residual_beat_id: str | None,
) -> tuple[dict[str, tuple[str, ...]], list[dict[str, Any]]]:
    """Derive a conservative route expansion from an adjacent strict binding.

    A rewritten beat may no longer occur byte-for-byte inside the immutable story
    chapter objective.  In that case we may inherit only an *already analyzed*
    supplement which was query-bound to an immediate neighbor, is still present
    in that neighbor's legal route, and shares at least one existing route source
    with the target.  The new source remains only a retrieval candidate: normal
    semantic and VLM gates run again after this route-only change.
    """

    supplements = set(str(value) for value in supplemental_source_ids)
    ordered_beats = list(beats.beats)
    positions = {beat.beat_id: index for index, beat in enumerate(ordered_beats)}
    chapter_objectives = {
        str(chapter.get("chapter_id") or ""): _normalized_text(
            str(chapter.get("objective") or "")
        )
        for chapter in chapters
        if isinstance(chapter, Mapping)
        and str(chapter.get("chapter_id") or "")
        and _normalized_text(str(chapter.get("objective") or ""))
    }
    def objective_matches_beat(beat_text: str, objective: str) -> bool:
        normalized = _normalized_text(beat_text)
        if not normalized:
            return False
        if normalized in objective:
            return True
        # A frozen capacity merge may prepend one neighboring clause while
        # retaining the original chapter sentence after whitespace.  Requiring
        # one readable literal clause preserves the old-plan link without
        # introducing fuzzy topic, filename, or corpus-wide matching.
        literal_clauses = {
            _normalized_text(value)
            for value in re.split(r"[\s。！？!?；;]+", beat_text)
        }
        return any(
            len(value) >= MIN_READABLE_CAPACITY_PATCH_UNITS
            and value in objective
            for value in literal_clauses
        )

    chapters_by_beat: dict[str, set[str]] = {}
    for beat in ordered_beats:
        chapters_by_beat[beat.beat_id] = {
            chapter_id
            for chapter_id, objective in chapter_objectives.items()
            if objective_matches_beat(beat.text, objective)
        }

    chapter_order = {
        chapter_id: index for index, chapter_id in enumerate(chapter_objectives)
    }

    def target_chapters_at(index: int) -> set[str]:
        direct = chapters_by_beat.get(ordered_beats[index].beat_id, set())
        if direct:
            return direct
        previous = (
            chapters_by_beat.get(ordered_beats[index - 1].beat_id, set())
            if index > 0
            else set()
        )
        following = (
            chapters_by_beat.get(ordered_beats[index + 1].beat_id, set())
            if index + 1 < len(ordered_beats)
            else set()
        )
        shared = previous.intersection(following)
        if shared:
            return shared
        # Ordered objectives define a hard boundary: a rewritten beat between a
        # retained previous-chapter clause and the literal opening of a later
        # chapter still precedes that later chapter.  Ambiguous/reversed anchors
        # deliberately produce no inferred chapter.
        preceding_chapters = {
            chapter_id
            for chapter_id in previous
            if following
            and all(
                chapter_order[chapter_id] < chapter_order[next_chapter_id]
                for next_chapter_id in following
            )
        }
        return preceding_chapters if len(preceding_chapters) == 1 else set()

    derived: dict[str, tuple[str, ...]] = {}
    derivations: list[dict[str, Any]] = []
    for target_id in sorted(target_beat_ids, key=lambda value: positions.get(value, 10**9)):
        if target_id != global_residual_beat_id or target_id not in positions:
            continue
        target_route = routing.require_route(target_id)
        target_allowed = set(target_route.allowed_source_ids)
        index = positions[target_id]
        target_chapters = target_chapters_at(index)
        if not target_chapters:
            continue
        candidates: set[str] = set()
        for neighbor_index in (index - 1, index + 1):
            if not 0 <= neighbor_index < len(ordered_beats):
                continue
            neighbor_id = ordered_beats[neighbor_index].beat_id
            neighbor_route = routing.require_route(neighbor_id)
            if not target_allowed.intersection(neighbor_route.allowed_source_ids):
                continue
            neighbor_chapters = chapters_by_beat.get(neighbor_id, set())
            if not neighbor_chapters:
                continue
            shared_chapters = target_chapters.intersection(neighbor_chapters)
            if not shared_chapters:
                continue
            for source_id in strict_source_ids_by_beat.get(neighbor_id, ()):
                source_id = str(source_id)
                if (
                    source_id not in supplements
                    or source_id in target_allowed
                    or source_id not in neighbor_route.allowed_source_ids
                ):
                    continue
                candidates.add(source_id)
                derivations.append(
                    {
                        "beat_id": target_id,
                        "source_id": source_id,
                        "derivation": "chapter-route-derived",
                        "neighbor_beat_id": neighbor_id,
                        "chapter_id": min(shared_chapters),
                    }
                )
        if candidates:
            derived[target_id] = tuple(sorted(candidates))
    return derived, derivations


def _expanded_supplemental_routing_plan(
    routing: BeatSourceRoutingPlan,
    corpus: MultiSourceCorpus,
    beat_ids: set[str],
    supplemental_source_ids: Sequence[str],
    *,
    source_ids_by_beat: Mapping[str, Sequence[str]] | None = None,
) -> tuple[BeatSourceRoutingPlan, set[str]]:
    """Widen only infeasible routes to analyzed supplemental footage.

    This is a recall repair, not an acceptance-gate relaxation.  The subsequent
    production retriever performs fresh shot-level semantic and VLM validation for
    every newly allowed source.
    """

    source_order = {
        source.source_id: index
        for index, source in enumerate(corpus.registry.sources)
    }
    supplements = tuple(
        source_id
        for source_id in supplemental_source_ids
        if source_id in source_order
    )
    if not supplements:
        return routing, set()
    changed: set[str] = set()
    routes: list[BeatSourceRoute] = []
    for route in routing.routes:
        if route.beat_id not in beat_ids:
            routes.append(route)
            continue
        allowed_set = set(route.allowed_source_ids)
        eligible = (
            tuple(source_ids_by_beat.get(route.beat_id, ()))
            if source_ids_by_beat is not None
            else supplements
        )
        added = [
            source_id
            for source_id in eligible
            if source_id in supplements and source_id not in allowed_set
        ]
        if not added:
            routes.append(route)
            continue
        allowed = tuple(
            sorted((*route.allowed_source_ids, *added), key=source_order.__getitem__)
        )
        forbidden = tuple(
            source_id
            for source_id in route.forbidden_source_ids
            if source_id not in set(allowed)
        )
        routes.append(
            BeatSourceRoute(
                beat_id=route.beat_id,
                routing_mode="multi_source",
                allowed_source_ids=allowed,
                forbidden_source_ids=forbidden,
                minimum_distinct_source_count=(
                    route.minimum_distinct_source_count
                ),
                rationale=(
                    route.rationale.rstrip("。 ")
                    + ". Added analyzed supplemental sources after capacity retrieval was exhausted, "
                    "then repeated the existing per-shot semantic and visual checks."
                ),
            )
        )
        changed.add(route.beat_id)
    if not changed:
        return routing, set()
    expanded = BeatSourceRoutingPlan(
        project_id=routing.project_id,
        narrative_beats_fingerprint=routing.narrative_beats_fingerprint,
        corpus_fingerprint=corpus.fingerprint,
        routes=tuple(routes),
        source_cardinality_groups=routing.source_cardinality_groups,
    )
    return expanded, changed


_CONTEXTUAL_EXPERIENCE_GENERALIZATION_RE = re.compile(
    r"(?:往往|通常|一般|有时|不一定|可以|可能|也得|不妨|无需|没必要|"
    r"适合|值得|重要|关键|体验|感受|感觉|更像|"
    r"\boften\b|\busually\b|\bsometimes\b|\btends?\s+to\b|"
    r"\bmay\b|\bmight\b|\bcan\b|\bworth\b|\bfeels?\b|"
    r"\bimportant\b|\bdoes(?:n['’]t| not) have to\b)",
    flags=re.IGNORECASE,
)
_CONTEXTUAL_EXPERIENCE_EXACT_FACT_RE = re.compile(
    r"(?:\d+(?:\.\d+)?\s*(?:%|％|秒|分钟|小时|点|级|次|回合|金币|元|美元|"
    r"damage|seconds?|minutes?|hours?|points?|turns?)|"
    r"百分之|每回合|每秒|冷却|伤害值|命中率|概率|数值|"
    r"界面|菜单|按钮|科技树|技能树|库存|背包|政策卡|属性栏|"
    r"interface|menu|button|skill tree|tech tree|inventory|cooldown|"
    r"damage|drop rate|probability)",
    flags=re.IGNORECASE,
)
_CONTEXTUAL_EXPERIENCE_OPERATION_CHAIN_RE = re.compile(
    r"(?:先.{0,24}(?:再|然后|接着|随后)|"
    r"打开.{0,20}(?:界面|菜单).{0,24}(?:点击|选择|确认)|"
    r"(?:点击|按下|选择).{0,24}(?:然后|再|接着|确认)|"
    r"\bfirst\b.{0,80}\b(?:then|next|after that)\b|"
    r"\bopen\b.{0,50}\b(?:menu|interface)\b.{0,50}\b(?:click|select|confirm)\b)",
    flags=re.IGNORECASE,
)


def _contextual_experience_reclassification_allowed(
    row: Mapping[str, Any],
    decision: Mapping[str, Any],
    *,
    anchor_claims: Sequence[str],
) -> bool:
    """Recognize high-level experience claims without weakening factual gates.

    This is deliberately a narrow, local fail-closed classifier.  It is used
    only after retrieval has already proved a capacity gap and the material
    controller authorized an adaptive/support repair.  Exact mechanisms,
    interfaces, operation chains, numeric claims, protected anchors, and plain
    factual/biographical assertions remain on the direct-evidence path.
    """

    if str(decision.get("action") or "") not in {
        "adapt_script",
        "acquire_and_adapt",
    }:
        return False
    text = str(row.get("text") or "").strip()
    if not text:
        return False
    normalized = _normalized_text(text)
    if any(
        anchor and anchor in normalized
        for anchor in (_normalized_text(value) for value in anchor_claims)
    ):
        return False
    if (
        _CONTEXTUAL_EXPERIENCE_EXACT_FACT_RE.search(text)
        or _CONTEXTUAL_EXPERIENCE_OPERATION_CHAIN_RE.search(text)
    ):
        return False
    beat_type = str(row.get("type") or "")
    if beat_type in {
        "opinion_or_evaluation",
        "emotional_statement",
        "rhetorical_statement",
    }:
        return True
    candidate = bool(
        beat_type == "concrete_action"
        and _CONTEXTUAL_EXPERIENCE_GENERALIZATION_RE.search(text)
    )
    if not candidate:
        return False
    try:
        validate_exact_text_contextual_semantic_eligibility(
            row,
            resolved_target_type="opinion_or_evaluation",
        )
    except ValueError:
        return False
    return True


def _contextual_subject_entities(row: Mapping[str, Any]) -> list[str]:
    """Keep only stable subject identity, never a demanded literal action."""

    visual = row.get("visual_requirements")
    visual = visual if isinstance(visual, Mapping) else {}
    structured = row.get("entities")
    structured = structured if isinstance(structured, Mapping) else {}
    candidates = [
        *(str(value) for value in visual.get("required_entities", ())),
        *(str(value) for key in ("people", "locations") for value in structured.get(key, ())),
    ]
    quoted = list(
        dict.fromkeys(
            match.group(0)
            for value in candidates
            for match in re.finditer(r"《[^》]{1,80}》", value)
        )
    )
    if quoted:
        return quoted
    # For subjects without Chinese title marks, retain one compact entity only
    # when it is not itself an interface/mechanism/action specification.
    for value in candidates:
        value = value.strip()
        if (
            value
            and len(value) <= 80
            and not _CONTEXTUAL_EXPERIENCE_EXACT_FACT_RE.search(value)
            and not _CONTEXTUAL_EXPERIENCE_OPERATION_CHAIN_RE.search(value)
        ):
            return [value]
    return []


def _contextual_negative_constraints(
    requirements: Mapping[str, Any],
) -> list[str]:
    """Preserve wrong-subject/contradiction guards, drop inverse literal demands."""

    result: list[str] = []
    inverse_literal = re.compile(
        r"(?:不得|不要|禁止).{0,8}(?:展示|使用).{0,8}没有.{0,28}"
        r"(?:变化|改变|转向|进入|完成|执行|操作)|"
        r"(?:must not|do not).{0,20}(?:without|lacking).{0,40}"
        r"(?:change|turn|enter|complete|perform)",
        flags=re.IGNORECASE,
    )
    for raw in requirements.get("negative_constraints", ()):
        value = str(raw).strip()
        if value and not inverse_literal.search(value):
            result.append(value)
    return list(dict.fromkeys(result))


def _contextual_experience_metadata(row: Mapping[str, Any]) -> dict[str, Any]:
    """Build broad same-subject contextual retrieval metadata with exact text."""

    updated = dict(row)
    subjects = _contextual_subject_entities(row)
    language_is_zh = bool(re.search(r"[\u3400-\u9fff]", str(row.get("text") or "")))
    if subjects:
        subject = "、".join(subjects)
        preferred = [
            (
                f"{subject}相关实机或主题一致的情境画面"
                if language_is_zh
                else f"same-subject contextual footage of {subject}"
            )
        ]
    else:
        preferred = [
            "主题一致且无矛盾的相关情境画面"
            if language_is_zh
            else "same-subject, non-contradictory contextual footage"
        ]
    requirements = row.get("visual_requirements")
    requirements = requirements if isinstance(requirements, Mapping) else {}
    updated["type"] = "opinion_or_evaluation"
    updated["visual_support_requirement"] = "contextual_support_allowed"
    updated["visual_requirements"] = {
        "required_entities": subjects,
        "required_actions": [],
        "preferred_scene_types": preferred,
        "negative_constraints": _contextual_negative_constraints(requirements),
    }
    return updated


def _model_authorized_atomic_montage_plan(
    beats: NarrativeBeatDocument,
    routing: BeatSourceRoutingPlan,
    current_plan: Mapping[str, Any],
    capacity_report: Mapping[str, Any],
    decisions: Sequence[Mapping[str, Any]],
    corpus: MultiSourceCorpus,
) -> tuple[NarrativeBeatDocument, BeatSourceRoutingPlan, dict[str, Any]]:
    """Execute the material API's visual split without rewriting narration.

    The API owns the choice of action. This executor only checks that its
    decision still applies to the audited zero-candidate beat and that the
    frozen route, quoted anchors, and downstream visual contracts survive.
    """

    original_rows = {beat.beat_id: beat for beat in beats.beats}
    capacity_rows = {
        str(row.get("beat_id") or ""): row
        for row in capacity_report.get("beat_capacities", ())
        if isinstance(row, Mapping)
    }
    selected: dict[str, Mapping[str, Any]] = {}
    selected_contracts: dict[str, Mapping[str, Any]] = {}
    for decision in decisions:
        if not isinstance(decision, Mapping) or str(
            decision.get("adaptation_goal") or ""
        ) != "atomic_montage":
            continue
        beat_id = str(decision.get("beat_id") or "")
        capacity = capacity_rows.get(beat_id)
        contract = atomic_visual_rebind_feedback_row(
            current_plan, capacity or {"beat_id": beat_id}
        )
        parent_id = str(contract.get("narration_unit_id") or beat_id)
        beat = original_rows.get(parent_id)
        if beat is None or capacity is None or parent_id in selected:
            raise ValueError("atomic montage decision has no unique audited beat: " + beat_id)
        if beat.visual_support_requirement != "contextual_support_allowed":
            raise ValueError("atomic montage requires contextual support: " + beat_id)
        if beat.visual_support_mode == "montage_sequence":
            raise ValueError("atomic montage was already applied: " + beat_id)
        if capacity.get("accepted_evidence") or float(
            capacity.get("eligible_capacity") or 0.0
        ) > 0.0:
            raise ValueError("atomic montage requires zero accepted capacity: " + beat_id)
        if not is_machine_checkable_atomic_visual_rebind_decision(
            {
                **decision,
                "accepted_qualified_shot_ids": [
                    str(row.get("qualified_shot_id") or "")
                    for row in capacity.get("accepted_evidence", ())
                    if isinstance(row, Mapping)
                ],
            },
            contract,
        ):
            raise ValueError("atomic montage decision changed anchors or route: " + beat_id)
        selected[parent_id] = decision
        selected_contracts[parent_id] = contract
    if not selected:
        return beats, routing, {"changed": False, "atomic_montage_beat_ids": []}

    payload = beats.to_dict()
    expanded_routes = {route.beat_id: route for route in routing.routes}
    for row in payload["beats"]:
        if row["beat_id"] in selected:
            row["visual_support_mode"] = "montage_sequence"
            contract = selected_contracts[row["beat_id"]]
            if contract.get("beat_id") != row["beat_id"]:
                allowed = tuple(contract["allowed_source_ids"])
                # Widen only the explicitly audited child span. The remaining
                # declared spans retain their exact routes and text boundaries.
                for key in ("visual_requirements", "atomic_visual_contract"):
                    requirements = dict(row[key])
                    requirements["spoken_spans"] = [
                        {**spec, "allowed_source_ids": list(allowed)}
                        if len(spec["required_entities"]) > 1 else dict(spec)
                        for spec in requirements["spoken_spans"]
                    ]
                    row[key] = requirements
                base = expanded_routes[row["beat_id"]]
                pool = tuple(dict.fromkeys((*base.allowed_source_ids, *allowed)))
                expanded_routes[row["beat_id"]] = replace(
                    base, allowed_source_ids=pool,
                    routing_mode="exclusive" if len(pool) == 1 else "multi_source",
                    forbidden_source_ids=tuple(value for value in base.forbidden_source_ids
                                               if value not in pool),
                )
    rebound_beats = NarrativeBeatDocument.from_dict(payload)
    rebound_routing = BeatSourceRoutingPlan(
        project_id=routing.project_id,
        narrative_beats_fingerprint=narrative_beats_fingerprint(rebound_beats),
        corpus_fingerprint=corpus.fingerprint,
        routes=tuple(expanded_routes[route.beat_id] for route in routing.routes),
        source_cardinality_groups=routing.source_cardinality_groups,
    )
    rebound_routing.validate_context(rebound_beats, corpus)
    visual = decompose_visual_beats(rebound_beats, rebound_routing)
    child_ids: dict[str, list[str]] = {}
    for beat_id in selected:
        parent = original_rows[beat_id]
        expected = tuple(parent.visual_requirements.required_entities)
        children = [
            child for child in visual.beats.beats
            if child.narration_unit_id == beat_id
        ]
        if (
            len(children) < 2
            or "".join(child.text for child in children if not child.visual_only)
            != parent.text
            or sorted(
                entity
                for child in children
                for entity in child.atomic_visual_contract.required_entities
            ) != sorted(expected)
            or any(
                len(child.atomic_visual_contract.required_entities) > 1
                for child in children
            )
        ):
            raise ValueError("atomic montage did not preserve separate visual obligations: " + beat_id)
        child_ids[beat_id] = [child.beat_id for child in children]
    return rebound_beats, rebound_routing, {
        "changed": True,
        "atomic_montage_beat_ids": sorted(selected),
        "visual_child_ids_by_parent": child_ids,
        "script_changed": False,
        "route_changed": rebound_routing.routes != routing.routes,
    }


def _capacity_preflight_visual_report(
    report: Mapping[str, Any],
    *,
    previous: NarrativeBeatDocument,
    current: NarrativeBeatDocument,
    routing: BeatSourceRoutingPlan,
) -> dict[str, Any]:
    """Rebind a derived report after an authorized visual-only preflight.

    Spoken spans, text and visual slot identities must stay byte-identical.
    This accompanies the existing preflight decision; it grants no new editing
    or evidence authority and never changes narration or its acoustic clock.
    """

    if (report.get("fingerprint") != fingerprint({k: v for k, v in report.items() if k != "fingerprint"})
            or report.get("visual_beats_fingerprint") != fingerprint(previous.to_dict())):
        raise ValueError("capacity preflight report is not bound to its prior visual contract")
    if tuple(b.beat_id for b in previous.beats) != tuple(b.beat_id for b in current.beats):
        raise ValueError("capacity preflight changed visual slot identities")
    permitted = {"type", "visual_support_requirement", "evidence_requirement", "visual_requirements", "atomic_visual_contract"}
    for old, new in zip(previous.beats, current.beats, strict=True):
        old_row, new_row = old.to_dict(), new.to_dict()
        if any(old_row.get(key) != new_row.get(key) for key in old_row.keys() | new_row.keys() if key not in permitted):
            raise ValueError("capacity preflight changed narration or visual span ownership")
    mappings = {str(row["visual_beat_id"]): dict(row) for row in report["mappings"]}
    if set(mappings) != {beat.beat_id for beat in current.beats}:
        raise ValueError("capacity preflight report has incomplete visual mappings")
    for beat in current.beats:
        route = routing.require_route(beat.beat_id)
        row = mappings[beat.beat_id]
        if row.get("atomic_minimum_distinct_source_count") != route.minimum_distinct_source_count:
            raise ValueError("capacity preflight changed visual source cardinality")
        row.update({
            "allowed_source_ids": list(route.allowed_source_ids),
            "atomic_visual_type": beat.type,
            "atomic_evidence_requirement": beat.visual_support_requirement,
            "evidence_requirement": beat.evidence_requirement,
            "atomic_visual_contract": beat.atomic_visual_contract.to_dict(),
        })
    result = dict(report)
    result.update({
        "visual_beats_fingerprint": fingerprint(current.to_dict()),
        "visual_routing_fingerprint": routing.fingerprint,
        "mappings": [mappings[beat.beat_id] for beat in current.beats],
        "capacity_route_preflight_projection": {
            "policy_version": CAPACITY_ROUTE_PREFLIGHT_POLICY_VERSION,
            "prior_visual_beats_fingerprint": fingerprint(previous.to_dict()),
            "narration_text_changed": False,
        },
    })
    result.pop("fingerprint", None)
    result["fingerprint"] = fingerprint(result)
    return result


def _capacity_route_preflight_plan(
    beats: NarrativeBeatDocument,
    routing: BeatSourceRoutingPlan,
    corpus: MultiSourceCorpus,
    decisions: Sequence[Mapping[str, Any]],
    *,
    anchor_claims: Sequence[str] = (),
    preserve_completed_route_preflight: bool = False,
) -> tuple[NarrativeBeatDocument, BeatSourceRoutingPlan, dict[str, Any]]:
    """Apply route/support decisions without changing one byte of narration.

    Capacity measured on an old route cannot be used as a hard text-length bound
    after the editorial controller selects different existing sources or an
    honest contextual-support classification.  This preflight creates the new
    retrieval contract first.  Only a later capacity report for that exact
    contract may authorize wording changes. ``preserve_completed_route_preflight``
    is reserved for reproducing authenticated historical execution receipts;
    live execution uses the idempotent default.
    """

    source_order = {
        source.source_id: index
        for index, source in enumerate(corpus.registry.sources)
    }
    available = set(source_order)
    decision_by_id = {
        str(value.get("beat_id") or ""): dict(value)
        for value in decisions
        if isinstance(value, Mapping) and str(value.get("beat_id") or "")
    }
    beat_rows = beats.to_dict()
    changed_support: set[str] = set()
    contextualized: set[str] = set()
    retyped: set[str] = set()
    changed_routes: set[str] = set()
    for row in beat_rows["beats"]:
        beat_id = str(row["beat_id"])
        decision = decision_by_id.get(beat_id)
        if decision is None:
            continue
        action = str(decision.get("action") or "")
        if action not in {
            "adapt_script",
            "acquire_and_adapt",
            "reclassify_support",
            "reroute_only",
        }:
            continue
        if (
            action in {"adapt_script", "acquire_and_adapt"}
            and str(decision.get("adaptation_goal") or "")
            in {"remove_unsupported_detail", "reroute_or_reframe"}
        ):
            # These goals authorize a substantive parent narration patch.
            # A source-only change cannot remove unsupported wording or change
            # a speaker-centered sentence into an attributed explanation.
            # Returning after that preflight used to silently preempt Writer
            # and repeat the unchanged visual obligation. Exact-text route
            # changes have their own reroute_only action; send these goals to
            # the whitelisted Writer and rebuild its visual projection.
            continue
        target_ids = tuple(
            sorted(
                {
                    str(value)
                    for value in decision.get("target_source_ids", ())
                    if str(value) in available
                },
                key=source_order.__getitem__,
            )
        )
        if (
            action in {"adapt_script", "acquire_and_adapt"}
            and str(decision.get("adaptation_goal") or "") == "fit_duration"
            and str(row.get("visual_support_requirement") or "")
            == "contextual_support_allowed"
            and (
                not target_ids
                or target_ids == routing.require_route(beat_id).allowed_source_ids
                or (
                    set(target_ids).issubset(
                        routing.require_route(beat_id).allowed_source_ids
                    )
                    and (
                        not preserve_completed_route_preflight
                        or (
                            bool(decision.get("accepted_qualified_shot_ids"))
                            and all(
                                str(shot_id).split("::", 1)[0] in target_ids
                                for shot_id in decision["accepted_qualified_shot_ids"]
                            )
                            and float(decision.get("eligible_capacity") or 0.0) > 0.0
                        )
                    )
                )
            )
        ):
            # A route that is already contextual and already uses the
            # controller-selected sources cannot gain duration from another
            # metadata-only preflight, including when no shot passed. Source
            # append may expand the route again, so repeatedly narrowing it to
            # an already searched subset consumes history without adding any
            # evidence. Let the explicitly authorized Writer patch proceed;
            # its scope and the subsequent capacity gates still apply.
            continue
        if target_ids:
            current_ids = routing.require_route(beat_id).allowed_source_ids
            if target_ids != current_ids:
                changed_routes.add(beat_id)
        if action == "reclassify_support":
            original_type = str(row.get("type") or "")
            original_support = str(row.get("visual_support_requirement") or "")
            original_text = str(row.get("text") or "")
            resolved_type = resolve_exact_text_contextual_reclassification(
                current_type=original_type,
                current_support=original_support,
                target_type=str(decision.get("target_beat_type") or ""),
                preserve_text_exactly=(
                    decision.get("preserve_text_exactly") is True
                ),
            )
            validate_exact_text_contextual_semantic_eligibility(
                row,
                resolved_target_type=resolved_type,
            )
            if resolved_type == "opinion_or_evaluation":
                replacement = _contextual_experience_metadata(row)
                if str(replacement.get("type") or "") != resolved_type:
                    raise RuntimeError(
                        "contextual experience metadata resolved the wrong beat type: "
                        + beat_id
                    )
                row.update(replacement)
                contextualized.add(beat_id)
            else:
                row["type"] = resolved_type
                row["visual_support_requirement"] = "contextual_support_allowed"
            row["atomic_visual_contract"] = dict(
                row.get("visual_requirements") or {}
            )
            row["evidence_requirement"] = str(
                row["visual_support_requirement"]
            )
            if str(row.get("text") or "") != original_text:
                raise RuntimeError(
                    "explicit contextual reclassification changed narration text: "
                    + beat_id
                )
            if original_type != str(row["type"]):
                retyped.add(beat_id)
            if original_support != str(row["visual_support_requirement"]):
                changed_support.add(beat_id)
            continue
        if _contextual_experience_reclassification_allowed(
            row,
            decision,
            anchor_claims=anchor_claims,
        ):
            original_type = str(row.get("type") or "")
            original_support = str(row.get("visual_support_requirement") or "")
            original_text = str(row.get("text") or "")
            replacement = _contextual_experience_metadata(row)
            if str(replacement.get("text") or "") != original_text:
                raise RuntimeError(
                    "contextual experience reclassification changed narration text: "
                    + beat_id
                )
            metadata_changed = replacement != row
            row.update(replacement)
            row["atomic_visual_contract"] = dict(
                row.get("visual_requirements") or {}
            )
            row["evidence_requirement"] = str(
                row["visual_support_requirement"]
            )
            if metadata_changed:
                contextualized.add(beat_id)
            if original_type != str(row["type"]):
                retyped.add(beat_id)
            if original_support != str(row["visual_support_requirement"]):
                changed_support.add(beat_id)
            continue
    if not changed_routes and not changed_support and not contextualized:
        return beats, routing, {
            "changed": False,
            "rerouted_beat_ids": [],
            "support_reclassified_beat_ids": [],
            "contextualized_beat_ids": [],
            "type_reclassified_beat_ids": [],
            "script_changed": False,
        }

    rebound_beats = NarrativeBeatDocument.from_dict(beat_rows)
    routes: list[BeatSourceRoute] = []
    for route in routing.routes:
        decision = decision_by_id.get(route.beat_id)
        target_ids = tuple(
            sorted(
                {
                    str(value)
                    for value in (
                        decision.get("target_source_ids", ())
                        if isinstance(decision, Mapping)
                        else ()
                    )
                    if str(value) in available
                },
                key=source_order.__getitem__,
            )
        )
        if route.beat_id not in changed_routes or not target_ids:
            routes.append(route)
            continue
        if len(target_ids) < route.minimum_distinct_source_count:
            raise ValueError(
                "capacity route repair cannot drop the hard distinct-source "
                f"minimum for {route.beat_id}"
            )
        routes.append(
            BeatSourceRoute(
                beat_id=route.beat_id,
                routing_mode=("multi_source" if len(target_ids) > 1 else "exclusive"),
                allowed_source_ids=target_ids,
                forbidden_source_ids=tuple(
                    source_id
                    for source_id in source_order
                    if source_id not in set(target_ids)
                ),
                rationale=(
                    route.rationale.rstrip("。")
                    + ". Capacity repair committed the controller-selected existing-source routes and reran per-shot retrieval before narration revision."
                ),
                minimum_distinct_source_count=(
                    route.minimum_distinct_source_count
                ),
            )
        )
    rebound_routing = BeatSourceRoutingPlan(
        project_id=routing.project_id,
        narrative_beats_fingerprint=narrative_beats_fingerprint(rebound_beats),
        corpus_fingerprint=corpus.fingerprint,
        routes=tuple(routes),
        source_cardinality_groups=routing.source_cardinality_groups,
    )
    rebound_routing.validate_context(rebound_beats, corpus)
    return rebound_beats, rebound_routing, {
        "changed": True,
        "rerouted_beat_ids": sorted(changed_routes),
        "support_reclassified_beat_ids": sorted(changed_support),
        "contextualized_beat_ids": sorted(contextualized),
        "type_reclassified_beat_ids": sorted(retyped),
        "contextual_reclassification_policy_version": (
            CONTEXTUAL_EXPERIENCE_RECLASSIFICATION_POLICY_VERSION
        ),
        "script_changed": False,
    }


def _explicit_beat_subject_keys(beat: Any) -> set[str]:
    """Return explicit positive visual subjects, excluding negative identities.

    Transition beats commonly mention the preceding title only in a negative
    constraint (for example, "do not continue using Game A" while introducing
    Game B).  Treating every quoted title as positive would leak Game B footage
    back into Game A beats, so route compatibility is owned by positive visual
    requirements and negative subjects are subtracted fail-closed.
    """

    payload = beat.to_dict() if hasattr(beat, "to_dict") else {}
    visual = payload.get("visual_requirements")
    visual = visual if isinstance(visual, Mapping) else {}
    raw_entity_scope = payload.get("entity_scope")
    entity_scope_keys = {
        _normalized_text(value)
        for value in (
            raw_entity_scope
            if isinstance(raw_entity_scope, (list, tuple))
            else ()
        )
        if _normalized_text(str(value))
    }

    def values_for(names: Sequence[str]) -> list[str]:
        values: list[str] = []
        for name in names:
            raw = visual.get(name)
            if isinstance(raw, str):
                values.append(raw)
            elif isinstance(raw, (list, tuple)):
                values.extend(str(item) for item in raw if str(item).strip())
        return values

    required_entity_texts = values_for(("required_entities",))
    supporting_positive_texts = values_for(
        ("preferred_scene_types", "required_actions")
    )
    negative_texts = values_for(("negative_constraints",))
    required_entity_keys = {
        _normalized_text(value)
        for value in re.findall(r"《([^》]{2,80})》", " ".join(required_entity_texts))
        if _normalized_text(value)
    }
    supporting_positive_keys = {
        _normalized_text(value)
        for value in re.findall(
            r"《([^》]{2,80})》", " ".join(supporting_positive_texts)
        )
        if _normalized_text(value)
    }
    negative_keys = {
        _normalized_text(value)
        for value in re.findall(r"《([^》]{2,80})》", " ".join(negative_texts))
        if _normalized_text(value)
    }
    # A legacy/hand-authored beat may omit structured positive visuals.  Its
    # narration title is a conservative fallback, still subject to the same
    # explicit negative exclusion.
    if not required_entity_keys and not supporting_positive_keys:
        supporting_positive_keys = {
            _normalized_text(value)
            for value in re.findall(
                r"《([^》]{2,80})》", str(getattr(beat, "text", ""))
            )
            if _normalized_text(value)
        }
    # ``required_entities`` is the authoritative positive identity.  A normal
    # guard such as "do not use another shooter as Counter-Strike 2" repeats
    # that same title inside a negative sentence; subtracting it used to erase
    # the target itself and prevented safe same-subject route recovery.  Purely
    # supporting/fallback mentions remain subject to negative exclusion.
    # Atomic visual decomposition owns ``entity_scope`` explicitly.  Unlike a
    # narration-text heuristic, an exact scope intersection can safely connect
    # the same named subject across editorial chapter boundaries (for example,
    # a destination section and the conclusion).  The target beat still runs a
    # fresh semantic/VLM pass, so this expands recall without accepting evidence.
    return entity_scope_keys.union(required_entity_keys).union(
        supporting_positive_keys.difference(negative_keys)
    )


def _strict_story_chapter_membership(
    beats: NarrativeBeatDocument,
    chapters: Sequence[Mapping[str, Any]],
) -> tuple[dict[str, set[str]], dict[str, set[str]]]:
    """Bind beats and declared sources to chapters without fuzzy inference."""

    beats_by_chapter: dict[str, set[str]] = {}
    sources_by_chapter: dict[str, set[str]] = {}
    for raw in chapters:
        if not isinstance(raw, Mapping):
            continue
        chapter_id = str(raw.get("chapter_id") or "")
        objective = _normalized_text(str(raw.get("objective") or ""))
        source_ids = {
            str(value) for value in raw.get("source_ids", ()) if str(value)
        }
        if not chapter_id or not objective or not source_ids:
            continue
        members = {
            beat.beat_id
            for beat in beats.beats
            if _normalized_text(beat.text)
            and _normalized_text(beat.text) in objective
        }
        if members:
            beats_by_chapter[chapter_id] = members
            sources_by_chapter[chapter_id] = source_ids
    return beats_by_chapter, sources_by_chapter


def _source_analysis_identity_is_current(
    output: Path,
    corpus: MultiSourceCorpus,
    source_id: str,
    candidates: Sequence[Any],
) -> bool:
    """Fail closed unless analysis, catalog and candidate identities still agree."""

    if not _source_catalog_identity_is_current(output, corpus, source_id):
        return False

    try:
        bundle = next(
            value for value in corpus.bundles if value.source_id == source_id
        )
        for candidate in candidates:
            if (
                candidate.source_id != source_id
                or candidate.candidate_status != "accepted"
                or candidate.production_gate_passed is not True
                or candidate.entity_consistency == "mismatch"
                or candidate.source_catalog_fingerprint
                != bundle.shot_catalog_fingerprint
                or candidate.semantic_score is None
                or candidate.vlm_evidence is None
            ):
                return False
            candidate.validate_corpus(corpus)
    except (AttributeError, OSError, StopIteration, TypeError, ValueError):
        return False
    return bool(candidates)


def _source_catalog_identity_is_current(
    output: Path,
    corpus: MultiSourceCorpus,
    source_id: str,
) -> bool:
    """Validate an analyzed source before bounded target-beat route recovery.

    A source need not already have an accepted candidate for another beat.  Its
    immutable source registration, completed semantic catalog, and checkpoint
    hashes are sufficient to admit it to a *fresh* target-beat semantic/VLM
    pass.  Candidate acceptance and every assignment gate still run afterward.
    """

    source_root = output / "sources" / source_id
    state_path = source_root / "stage_state.json"
    catalog_path = source_root / "semantic_shot_catalog.json"
    if not state_path.is_file() or not catalog_path.is_file():
        return False
    try:
        state = load_json(state_path)
        if not isinstance(state, Mapping):
            return False
        declared = state.get("fingerprint")
        if declared != fingerprint(
            {key: value for key, value in state.items() if key != "fingerprint"}
        ) or state.get("source_id") != source_id:
            return False
        artifacts = state.get("artifacts")
        if (
            not isinstance(artifacts, Mapping)
            or artifacts.get("semantic_shot_catalog_sha256")
            != sha256_file(catalog_path)
        ):
            return False
        next(
            value for value in corpus.bundles if value.source_id == source_id
        )
        catalog = load_json(catalog_path)
        shots = catalog.get("shots") if isinstance(catalog, Mapping) else None
        if (
            not isinstance(catalog, Mapping)
            or catalog.get("source_id") != source_id
            or not isinstance(shots, list)
            or not shots
            or any(
                not isinstance(shot, Mapping)
                or shot.get("source_id") != source_id
                for shot in shots
            )
        ):
            return False
    except (AttributeError, OSError, StopIteration, TypeError, ValueError):
        return False
    return True


def _edit_contract_paths(output: Path) -> tuple[Path, Path]:
    """Resolve the solver contract, preferring atomic visual artifacts."""

    visual_beats = output / "visual_beats.json"
    visual_routing = output / "visual_beat_source_routing.json"
    if visual_beats.is_file() and visual_routing.is_file():
        return visual_beats, visual_routing
    return output / "narrative_beats.json", output / "beat_source_routing.json"


def _carry_forward_audited_visual_route_recovery(
    expected: VisualDecompositionResult,
    *,
    prior_beats: NarrativeBeatDocument,
    prior_routing: BeatSourceRoutingPlan,
    prior_report: Any,
    audit_path: Path,
    corpus: MultiSourceCorpus,
) -> VisualDecompositionResult:
    """Transpose proven route expansions across a visual-policy migration.

    A decomposition policy change may alter child text alignment, evidence role,
    or timing while leaving the atomic observable obligation unchanged.  Resetting
    such a child to the original narrow route discards an already-audited discovery
    that another analyzed source contains relevant shots.  Carry only expansion
    routes whose old recovery chain is intact and whose obligation identity,
    atomic contract, and entity scope are byte-for-byte unchanged.  Every carried
    source is still re-gated under the new query/VLM contract.
    """

    if not isinstance(prior_report, Mapping) or not audit_path.is_file():
        return expected
    baseline = prior_report.get("visual_routing_fingerprint")
    if not isinstance(baseline, str) or baseline == prior_routing.fingerprint:
        return expected
    try:
        audit = load_json(audit_path)
    except (OSError, TypeError, ValueError):
        return expected
    if not _audited_route_recovery_chain_connects(
        audit,
        baseline,
        prior_routing.fingerprint,
    ):
        return expected

    prior_beat_by_id = {value.beat_id: value for value in prior_beats.beats}
    expected_beat_by_id = {
        value.beat_id: value for value in expected.beats.beats
    }
    prior_route_by_id = {
        value.beat_id: value for value in prior_routing.routes
    }
    expected_route_by_id = {
        value.beat_id: value for value in expected.routing.routes
    }
    carried_ids: set[str] = set()
    routes: list[BeatSourceRoute] = []
    for beat in expected.beats.beats:
        beat_id = beat.beat_id
        route = expected_route_by_id[beat_id]
        prior_beat = prior_beat_by_id.get(beat_id)
        prior_route = prior_route_by_id.get(beat_id)
        if prior_beat is None or prior_route is None:
            routes.append(route)
            continue
        old_contract = prior_beat.to_dict()
        new_contract = beat.to_dict()
        obligation_unchanged = all(
            old_contract.get(key) == new_contract.get(key)
            for key in (
                "visual_obligation_id",
                "atomic_visual_contract",
                "entity_scope",
                "text",
                "shared_narration_span",
                "narration_unit_id",
                "type",
                "visual_support_requirement",
            )
        )
        # v5 could widen a route using a stale positional material binding.
        # Such an expansion cannot be carried into model-owned spoken spans.
        unsealed_binding_recovery = any(
            row.get("policy_version") != SUPPLEMENTAL_ROUTE_RECOVERY_POLICY_VERSION
            and any(
                item.get("beat_id") == beat_id
                and item.get("derivation") == "binding-derived"
                for item in row.get("source_derivations", ())
                if isinstance(item, Mapping)
            )
            for row in audit.get("recoveries", ()) if isinstance(row, Mapping)
        )
        route_is_pure_expansion = (
            obligation_unchanged
            and not unsealed_binding_recovery
            and set(prior_route.allowed_source_ids).issuperset(
                route.allowed_source_ids
            )
            and set(prior_route.forbidden_source_ids).issubset(
                route.forbidden_source_ids
            )
            and prior_route.minimum_distinct_source_count
            == route.minimum_distinct_source_count
        )
        if not route_is_pure_expansion or prior_route == route:
            routes.append(route)
            continue
        routes.append(prior_route)
        carried_ids.add(beat_id)
    if not carried_ids:
        return expected

    carried_routing = BeatSourceRoutingPlan(
        project_id=expected.routing.project_id,
        narrative_beats_fingerprint=narrative_beats_fingerprint(
            expected.beats
        ),
        corpus_fingerprint=expected.routing.corpus_fingerprint,
        routes=tuple(routes),
        source_cardinality_groups=(
            expected.routing.source_cardinality_groups
        ),
    )
    carried_routing.validate_context(expected.beats, corpus)
    report = dict(expected.report)
    mappings: list[dict[str, Any]] = []
    for raw in report.get("mappings", ()):
        row = dict(raw)
        beat_id = str(row.get("visual_beat_id") or "")
        if beat_id in carried_ids:
            row["allowed_source_ids"] = list(
                carried_routing.require_route(beat_id).allowed_source_ids
            )
        mappings.append(row)
    report["mappings"] = mappings
    report["visual_routing_fingerprint"] = carried_routing.fingerprint
    report["audited_route_recovery_carried_forward"] = True
    report["audited_route_recovery_carried_beat_ids"] = sorted(carried_ids)
    report["prior_route_recovery_audit_fingerprint"] = audit.get(
        "fingerprint"
    )
    report["fingerprint"] = fingerprint(
        {key: value for key, value in report.items() if key != "fingerprint"}
    )
    return VisualDecompositionResult(
        beats=expected.beats,
        routing=carried_routing,
        report=report,
    )


def _record_audited_route_recovery(
    output: Path,
    routing: BeatSourceRoutingPlan,
    expanded: BeatSourceRoutingPlan,
    changed: set[str],
    source_derivations: Sequence[Mapping[str, Any]],
    *,
    capacity_report: Mapping[str, Any] | None,
) -> set[str]:
    if not changed:
        return set()
    audit_path = output / "supplemental_route_recovery.json"
    recoveries: list[dict[str, Any]] = []
    if audit_path.is_file():
        prior = load_json(audit_path)
        if isinstance(prior, Mapping) and isinstance(prior.get("recoveries"), list):
            recoveries = [dict(value) for value in prior["recoveries"]]
    capacity_report_fingerprint = (
        str(capacity_report.get("fingerprint") or "")
        if isinstance(capacity_report, Mapping)
        else ""
    )
    active_derivations = [
        dict(row)
        for row in source_derivations
        if str(row.get("beat_id") or "") in changed
    ]
    recovery_key = fingerprint(
        {
            "policy_version": SUPPLEMENTAL_ROUTE_RECOVERY_POLICY_VERSION,
            "prior_routing_fingerprint": routing.fingerprint,
            "capacity_report_fingerprint": capacity_report_fingerprint or None,
            "source_derivations": active_derivations,
        }
    )
    if any(
        isinstance(value, Mapping) and value.get("recovery_key") == recovery_key
        for value in recoveries
    ):
        return set()
    _, active_routing_path = _edit_contract_paths(output)
    write_json_atomic(active_routing_path, expanded.to_dict())
    derivation_kinds = sorted(
        {str(value["derivation"]) for value in active_derivations}
    )
    recoveries.append(
        {
            "attempt": len(recoveries) + 1,
            "policy_version": SUPPLEMENTAL_ROUTE_RECOVERY_POLICY_VERSION,
            "beat_ids": sorted(changed),
            # Retain this legacy field name because audited replay consumes it
            # as the complete route-source set, regardless of acquisition origin.
            "supplemental_source_ids": sorted(
                {str(value["source_id"]) for value in active_derivations}
            ),
            "derivation": (
                derivation_kinds[0] if len(derivation_kinds) == 1 else "mixed"
            ),
            "source_derivations": active_derivations,
            "prior_routing_fingerprint": routing.fingerprint,
            "routing_fingerprint": expanded.fingerprint,
            "capacity_report_fingerprint": capacity_report_fingerprint or None,
            "recovery_key": recovery_key,
            "script_changed": False,
            "acceptance_gates_changed": False,
            "next_action": "targeted_shot_level_semantic_and_vlm_retrieval",
            "recorded_at": _utc_timestamp(),
        }
    )
    audit: dict[str, Any] = {
        "schema_version": "1.0.0",
        "policy_version": SUPPLEMENTAL_ROUTE_RECOVERY_POLICY_VERSION,
        "recoveries": recoveries,
    }
    audit["fingerprint"] = fingerprint(audit)
    write_json_atomic(audit_path, audit)
    return changed


def _audited_capacity_sources_by_beat(
    output: Path,
    beats: NarrativeBeatDocument,
    corpus: MultiSourceCorpus,
) -> dict[str, dict[str, list[str]]]:
    """Load the newest fingerprinted capacity evidence for this exact beat doc."""

    history_path = output / "evidence_capacity_repair_history.json"
    if not history_path.is_file():
        return {}
    try:
        history = load_json(history_path)
    except (OSError, TypeError, ValueError):
        return {}
    if not isinstance(history, Mapping) or history.get("fingerprint") != fingerprint(
        {key: value for key, value in history.items() if key != "fingerprint"}
    ):
        return {}
    revisions = history.get("revisions")
    if not isinstance(revisions, list):
        return {}
    expected_beats_fingerprint = narrative_beats_fingerprint(beats)
    valid_source_ids = {
        source.source_id for source in corpus.registry.sources
    }
    beat_text = {beat.beat_id: beat.text for beat in beats.beats}
    for revision in reversed(revisions):
        if not isinstance(revision, Mapping):
            continue
        report = revision.get("capacity_report")
        if (
            not isinstance(report, Mapping)
            or report.get("fingerprint")
            != fingerprint(
                {key: value for key, value in report.items() if key != "fingerprint"}
            )
            or report.get("project_id") != corpus.project_id
            or report.get("corpus_fingerprint") != corpus.fingerprint
            or report.get("narrative_beats_fingerprint")
            != expected_beats_fingerprint
            or not isinstance(report.get("beat_capacities"), list)
        ):
            continue
        proven: dict[str, dict[str, list[str]]] = {}
        for raw in report["beat_capacities"]:
            if not isinstance(raw, Mapping):
                continue
            beat_id = str(raw.get("beat_id") or "")
            if beat_id not in beat_text or raw.get("text") != beat_text[beat_id]:
                continue
            evidence = raw.get("accepted_evidence")
            if not isinstance(evidence, list):
                continue
            by_source: dict[str, list[str]] = {}
            for candidate in evidence:
                if not isinstance(candidate, Mapping):
                    continue
                source_id = str(candidate.get("source_id") or "")
                shot_id = str(candidate.get("qualified_shot_id") or "")
                if source_id in valid_source_ids and shot_id:
                    by_source.setdefault(source_id, []).append(shot_id)
            if by_source:
                proven[beat_id] = by_source
        return proven
    return {}


def _apply_proven_candidate_routes_before_retrieval(
    output: Path,
    corpus: MultiSourceCorpus,
) -> set[str]:
    """Keep still-valid sources that already yielded accepted candidates.

    A fresh semantic route may discover a useful additional source, but it must
    not turn that discovery into replacement of an already proven source.  The
    old query fingerprint or a fingerprinted capacity report first has to prove
    that the atomic beat/support contract is unchanged.  Preservation is needed
    only when the replacement route contains no previously accepted source.
    All candidates still pass through the current retrieval/VLM backend and the
    global solver remains free to choose any one legal source.
    """

    beats_path, routing_path = _edit_contract_paths(output)
    if not all(path.is_file() for path in (beats_path, routing_path)):
        return set()
    try:
        beats = NarrativeBeatDocument.from_dict(load_json(beats_path))
        routing = BeatSourceRoutingPlan.from_dict(load_json(routing_path))
        routing.validate_context(beats, corpus)
    except (OSError, TypeError, ValueError):
        return set()
    pools = None
    pools_path = output / "beat_candidate_pools.json"
    if pools_path.is_file():
        try:
            candidate_pools = load_production_candidate_pools(pools_path)
            if candidate_pools.project_id == corpus.project_id:
                pools = candidate_pools
        except (OSError, TypeError, ValueError):
            pass
    pool_by_id = (
        {pool.beat_id: pool for pool in pools.pools}
        if pools is not None
        else {}
    )
    capacity_sources = _audited_capacity_sources_by_beat(
        output,
        beats,
        corpus,
    )
    source_order = {
        source.source_id: index
        for index, source in enumerate(corpus.registry.sources)
    }
    changed: set[str] = set()
    derivations: list[dict[str, Any]] = []
    routes: list[BeatSourceRoute] = []
    for beat in beats.beats:
        route = routing.require_route(beat.beat_id)
        prior_pool = pool_by_id.get(beat.beat_id)
        pool_contract_matches = bool(
            prior_pool is not None
            and prior_pool.accepted_candidates
            and prior_pool_contract_matches_current_beat(
                prior_pool,
                beat=beat,
                corpus=corpus,
            )
        )
        accepted_by_source: dict[str, list[str]] = {}
        proof_by_source: dict[str, str] = {}
        if pool_contract_matches and prior_pool is not None:
            for candidate in prior_pool.accepted_candidates:
                if candidate.source_id not in source_order:
                    continue
                accepted_by_source.setdefault(candidate.source_id, []).append(
                    candidate.qualified_shot_id
                )
                proof_by_source[candidate.source_id] = (
                    "prior-pool-accepted-exact-contract"
                )
        for source_id, shot_ids in capacity_sources.get(
            beat.beat_id, {}
        ).items():
            accepted_by_source.setdefault(source_id, []).extend(shot_ids)
            proof_by_source.setdefault(
                source_id,
                "fingerprinted-capacity-accepted-current-beat-contract",
            )
        if not accepted_by_source or set(accepted_by_source).intersection(
            route.allowed_source_ids
        ):
            routes.append(route)
            continue
        retained = tuple(
            sorted(
                set(accepted_by_source).difference(route.allowed_source_ids),
                key=source_order.__getitem__,
            )
        )
        if not retained:
            routes.append(route)
            continue
        allowed = tuple(
            sorted(
                set(route.allowed_source_ids).union(retained),
                key=source_order.__getitem__,
            )
        )
        routes.append(
            BeatSourceRoute(
                beat_id=route.beat_id,
                routing_mode="multi_source",
                allowed_source_ids=allowed,
                forbidden_source_ids=tuple(
                    source_id
                    for source_id in route.forbidden_source_ids
                    if source_id not in set(allowed)
                ),
                minimum_distinct_source_count=(
                    route.minimum_distinct_source_count
                ),
                rationale=(
                    route.rationale.rstrip()
                    + " Retained previously accepted same-contract source(s); "
                    "the current backend must revalidate their shots."
                ).strip(),
            )
        )
        changed.add(beat.beat_id)
        for source_id in retained:
            derivations.append(
                {
                    "beat_id": beat.beat_id,
                    "source_id": source_id,
                    "derivation": proof_by_source[source_id],
                    "accepted_candidate_count": len(
                        set(accepted_by_source[source_id])
                    ),
                    "accepted_qualified_shot_ids": sorted(
                        set(accepted_by_source[source_id])
                    ),
                    "prior_pool_fingerprint": (
                        prior_pool.fingerprint
                        if pool_contract_matches and prior_pool is not None
                        else None
                    ),
                    "prior_query_fingerprint": (
                        prior_pool.query_fingerprint
                        if pool_contract_matches and prior_pool is not None
                        else None
                    ),
                }
            )
    if not changed:
        return set()
    expanded = BeatSourceRoutingPlan(
        project_id=routing.project_id,
        narrative_beats_fingerprint=routing.narrative_beats_fingerprint,
        corpus_fingerprint=routing.corpus_fingerprint,
        routes=tuple(routes),
        source_cardinality_groups=routing.source_cardinality_groups,
    )
    expanded.validate_context(beats, corpus)
    return _record_audited_route_recovery(
        output,
        routing,
        expanded,
        changed,
        derivations,
        capacity_report=None,
    )


def _apply_existing_analyzed_route_recovery(
    output: Path,
    corpus: MultiSourceCorpus,
    beat_ids: set[str],
    *,
    capacity_report: Mapping[str, Any] | None = None,
) -> set[str]:
    """Try audited same-subject analyzed routes before requesting new media."""

    active_beats_path, active_routing_path = _edit_contract_paths(output)
    required = (
        active_beats_path,
        active_routing_path,
        output / "global_story_plan.json",
        output / "beat_candidate_pools.json",
    )
    if not all(path.is_file() for path in required):
        return set()
    try:
        beats = NarrativeBeatDocument.from_dict(load_json(required[0]))
        routing = BeatSourceRoutingPlan.from_dict(load_json(required[1]))
        routing.validate_context(beats, corpus)
        story = load_json(required[2])
        if not isinstance(story, Mapping) or not isinstance(
            story.get("chapters"), list
        ):
            return set()
        pools = load_production_candidate_pools(required[3])
        pools.validate_context(beats, routing, corpus)
    except (OSError, TypeError, ValueError):
        return set()
    chapters_by_id, sources_by_chapter = _strict_story_chapter_membership(
        beats, story["chapters"]
    )
    chapters_by_beat: dict[str, set[str]] = {}
    for chapter_id, members in chapters_by_id.items():
        for beat_id in members:
            chapters_by_beat.setdefault(beat_id, set()).add(chapter_id)
    beat_by_id = {beat.beat_id: beat for beat in beats.beats}
    pool_by_id = {pool.beat_id: pool for pool in pools.pools}
    source_order = {
        source.source_id: index for index, source in enumerate(corpus.registry.sources)
    }
    analyzed_supplemental_sources = set(
        _analyzed_supplemental_source_ids(output, tuple(source_order))
    )
    infeasible_capacity_beat_ids = {
        str(row.get("beat_id") or "")
        for row in (
            capacity_report.get("beat_capacities", ())
            if isinstance(capacity_report, Mapping)
            else ()
        )
        if isinstance(row, Mapping) and _capacity_row_is_infeasible(row)
    }
    if isinstance(capacity_report, Mapping):
        # A fallback residual names only the final beat that could not be
        # allocated.  Route recovery must be allowed to inspect the full
        # audited hard-route contention component; every newly exposed source
        # still has to pass the target beat's fresh semantic/VLM gates.
        infeasible_capacity_beat_ids.update(
            _global_contention_refresh_beat_ids(capacity_report)
        )
    route_sources_by_beat: dict[str, tuple[str, ...]] = {}
    derivations: list[dict[str, Any]] = []
    for beat_id in sorted(beat_ids):
        if beat_id not in beat_by_id or beat_id not in infeasible_capacity_beat_ids:
            continue
        subjects = _explicit_beat_subject_keys(beat_by_id[beat_id])
        target_chapters = chapters_by_beat.get(beat_id, set())
        if not target_chapters:
            continue
        current_allowed = set(routing.require_route(beat_id).allowed_source_ids)
        candidates_by_source: dict[str, dict[str, Any]] = {}
        if subjects:
            for donor in beats.beats:
                if donor.beat_id == beat_id:
                    continue
                shared_chapters = target_chapters.intersection(
                    chapters_by_beat.get(donor.beat_id, set())
                )
                shared_subjects = subjects.intersection(
                    _explicit_beat_subject_keys(donor)
                )
                if not shared_subjects:
                    continue
                donor_route = routing.require_route(donor.beat_id)
                donor_pool = pool_by_id.get(donor.beat_id)
                if donor_pool is None:
                    continue
                for source_id in donor_route.allowed_source_ids:
                    if source_id in current_allowed or source_id not in source_order:
                        continue
                    planned_for_shared_chapter = any(
                        source_id in sources_by_chapter.get(chapter_id, set())
                        for chapter_id in shared_chapters
                    )
                    if (
                        shared_chapters
                        and not planned_for_shared_chapter
                        and source_id not in analyzed_supplemental_sources
                    ):
                        continue
                    accepted = tuple(
                        value
                        for value in donor_pool.accepted_candidates
                        if value.source_id == source_id
                    )
                    if not _source_analysis_identity_is_current(
                        output, corpus, source_id, accepted
                    ):
                        continue
                    row = candidates_by_source.setdefault(
                        source_id,
                        {
                            "shot_durations": {},
                            "donor_beat_ids": set(),
                            "chapters": set(),
                            "catalog_only": False,
                            "cross_chapter_subject_match": False,
                            "supplemental_subject_match": False,
                        },
                    )
                    row["donor_beat_ids"].add(donor.beat_id)
                    if shared_chapters:
                        row["chapters"].update(shared_chapters)
                    else:
                        row["chapters"].update(target_chapters)
                        row["chapters"].update(
                            chapters_by_beat.get(donor.beat_id, set())
                        )
                        row["cross_chapter_subject_match"] = True
                    if (
                        source_id in analyzed_supplemental_sources
                        and not planned_for_shared_chapter
                    ):
                        row["supplemental_subject_match"] = True
                    for candidate in accepted:
                        row["shot_durations"][candidate.qualified_shot_id] = min(
                            8.0,
                            float(candidate.source_end)
                            - float(candidate.source_start),
                        )
        else:
            # Some domains have no quoted-title identity key (travel locations,
            # products, ordinary places).  Once the planned route has exhausted
            # Top-K, inspect every *already analyzed* source that Planning itself
            # placed in the same semantic chapter.  This is a candidate route,
            # not evidence acceptance: the target beat receives a fresh
            # semantic/VLM pass, so wrong entities and weak footage still fail.
            chapter_sources = {
                source_id
                for chapter_id in target_chapters
                for source_id in sources_by_chapter.get(chapter_id, set())
            }
            for source_id in sorted(
                chapter_sources.difference(current_allowed),
                key=lambda value: source_order.get(value, len(source_order)),
            ):
                if (
                    source_id not in source_order
                    or not _source_catalog_identity_is_current(
                        output, corpus, source_id
                    )
                ):
                    continue
                candidates_by_source[source_id] = {
                    "shot_durations": {},
                    "donor_beat_ids": set(),
                    "chapters": set(target_chapters),
                    "catalog_only": True,
                }
        ranked: list[tuple[str, float, dict[str, Any]]] = []
        for source_id, row in candidates_by_source.items():
            capacity = sum(float(value) for value in row["shot_durations"].values())
            if capacity > 1e-6 or row.get("catalog_only") is True:
                ranked.append((source_id, capacity, row))
        ranked.sort(key=lambda value: (-value[1], source_order[value[0]]))
        if not ranked:
            continue
        route_sources_by_beat[beat_id] = tuple(value[0] for value in ranked)
        for rank, (source_id, capacity, row) in enumerate(ranked, 1):
            derivations.append(
                {
                    "beat_id": beat_id,
                    "source_id": source_id,
                    "derivation": (
                        "existing-analyzed-chapter-catalog-candidate"
                        if row.get("catalog_only") is True
                        else "existing-analyzed-supplement-subject-validated"
                        if row.get("supplemental_subject_match") is True
                        else "existing-analyzed-cross-chapter-subject-validated"
                        if row.get("cross_chapter_subject_match") is True
                        else "existing-analyzed-chapter-subject-validated"
                    ),
                    "source_capacity_seconds": round(capacity, 6),
                    "capacity_rank": rank,
                    "donor_beat_ids": sorted(row["donor_beat_ids"]),
                    "chapter_ids": sorted(row["chapters"]),
                    "subject_keys": sorted(subjects),
                }
            )
    all_sources = tuple(
        sorted(
            {source for values in route_sources_by_beat.values() for source in values},
            key=source_order.__getitem__,
        )
    )
    expanded, changed = _expanded_supplemental_routing_plan(
        routing,
        corpus,
        set(route_sources_by_beat),
        all_sources,
        source_ids_by_beat=route_sources_by_beat,
    )
    if not changed:
        return set()
    expanded.validate_context(beats, corpus)
    return _record_audited_route_recovery(
        output,
        routing,
        expanded,
        changed,
        derivations,
        capacity_report=capacity_report,
    )


def _apply_supplemental_binding_routes_before_retrieval(
    output: Path,
    corpus: MultiSourceCorpus,
) -> set[str]:
    """Honor analyzed material-feedback bindings before candidate retrieval.

    This is a deterministic provenance projection, not a capacity-repair
    heuristic.  The acquisition decision already established which atomic
    visual beat requested each downloaded source.  SOL remains free to retain
    or add other legal routes, while the bound source is guaranteed to be in
    the target beat's retrieval domain from the first candidate pass.
    """

    beats_path, _ = _edit_contract_paths(output)
    if not beats_path.is_file():
        return set()
    beats = NarrativeBeatDocument.from_dict(load_json(beats_path))
    available = tuple(source.source_id for source in corpus.registry.sources)
    source_ids_by_beat = _analyzed_supplemental_source_ids_by_beat(
        output, available, beats=beats,
    )
    if not source_ids_by_beat:
        return set()
    active_ids = {beat.beat_id for beat in beats.beats}
    target_ids = set(source_ids_by_beat).intersection(active_ids)
    if not target_ids:
        return set()
    return _apply_supplemental_route_recovery(
        output,
        corpus,
        target_ids,
    )


def _apply_bounded_visual_timing_capacity_rebalance(
    output: Path,
    capacity_report: Mapping[str, Any],
    *,
    minimum_clip_duration: float,
) -> set[str]:
    """Legacy proportional-clock capacity adjustment; measured cuts never move.

    Historical proportional visual timings were not acoustic word boundaries.
    The current v4 production clock exits without any mutation. When a legacy
    child misses a fully qualified shot by only a few frames, failing the whole
    production or rewriting spoken prose is disproportionate.  This repair is
    deliberately narrow: duration must be the only failure, the target must
    already have accepted evidence, and an adjacent child in the same parent
    must have enough independently qualified capacity to absorb the exact
    delta.  Parent timing, narration text, TTS, evidence gates, and the global
    audio clock remain unchanged.
    """

    timing_path = output / "visual_beat_timing.json"
    beats_path = output / "visual_beats.json"
    narration_path = output / "narration.wav"
    narration_artifact_path = output / "narration_artifact.json"
    if not all(
        path.is_file()
        for path in (
            timing_path,
            beats_path,
            narration_path,
            narration_artifact_path,
        )
    ):
        return set()
    declared_report = capacity_report.get("fingerprint")
    if isinstance(declared_report, str) and declared_report != fingerprint(
        {
            key: value
            for key, value in capacity_report.items()
            if key != "fingerprint"
        }
    ):
        raise ValueError("visual timing rebalance capacity report fingerprint mismatch")
    beats = NarrativeBeatDocument.from_dict(load_json(beats_path))
    narration = load_json(narration_artifact_path)
    if not isinstance(narration, Mapping):
        return set()
    load_validated_narration_beat_durations(
        timing_path,
        beats,
        narration_path,
        expected_audio_duration=float(narration.get("duration") or 0.0),
    )
    timing = load_json(timing_path)
    if not isinstance(timing, Mapping):
        return set()
    if timing.get("projection", {}).get("policy_version") == (
        "parent-acoustic-clock-atomic-visual-v4-measured-boundaries"
    ):
        # These are spoken-word boundaries, not capacity estimates. Moving one
        # to make a shot fit would silently reintroduce narration/visual drift.
        return set()
    raw_timing_rows = timing.get("beats")
    raw_capacity_rows = capacity_report.get("beat_capacities")
    if not isinstance(raw_timing_rows, list) or not isinstance(
        raw_capacity_rows, list
    ):
        return set()
    timing_rows = [dict(value) for value in raw_timing_rows]
    timing_by_id = {
        str(value.get("beat_id") or ""): value for value in timing_rows
    }
    capacity_by_id = {
        str(value.get("beat_id") or ""): dict(value)
        for value in raw_capacity_rows
        if isinstance(value, Mapping) and str(value.get("beat_id") or "")
    }
    children_by_parent: dict[str, list[str]] = {}
    parent_by_child: dict[str, str] = {}
    for beat in beats.beats:
        parent_id = beat.narration_unit_id or beat.beat_id
        children_by_parent.setdefault(parent_id, []).append(beat.beat_id)
        parent_by_child[beat.beat_id] = parent_id
    working_durations = {
        beat_id: float(row.get("duration") or 0.0)
        for beat_id, row in timing_by_id.items()
    }
    capacity_slack = {
        beat_id: max(
            0.0,
            float(row.get("eligible_capacity") or 0.0)
            - working_durations.get(beat_id, 0.0),
        )
        for beat_id, row in capacity_by_id.items()
    }
    adjustments: list[dict[str, Any]] = []
    affected_parents: set[str] = set()
    infeasible = tuple(
        str(value)
        for value in capacity_report.get("infeasible_beat_ids", ())
        if str(value)
    )
    for beat_id in infeasible:
        row = capacity_by_id.get(beat_id)
        timing_row = timing_by_id.get(beat_id)
        parent_id = parent_by_child.get(beat_id)
        if row is None or timing_row is None or parent_id is None:
            continue
        if _capacity_row_infeasibility_kinds(row) != ("duration_shortfall",):
            continue
        target_duration = float(row.get("target_duration") or 0.0)
        current_duration = working_durations[beat_id]
        eligible_capacity = float(row.get("eligible_capacity") or 0.0)
        shortfall = max(0.0, current_duration - eligible_capacity)
        if (
            int(row.get("accepted_candidate_count") or 0) < 1
            or abs(target_duration - current_duration) > 1e-3
            or eligible_capacity < minimum_clip_duration - 1e-6
            or shortfall <= 1e-6
            or shortfall
            > MAX_VISUAL_TIMING_CAPACITY_REBALANCE_SECONDS + 1e-9
            or shortfall / current_duration
            > MAX_VISUAL_TIMING_CAPACITY_REBALANCE_RATIO + 1e-9
        ):
            continue
        delta = shortfall + 1e-4
        if current_duration - delta < minimum_clip_duration - 1e-6:
            continue
        siblings = children_by_parent[parent_id]
        target_index = siblings.index(beat_id)
        receivers = sorted(
            (value for value in siblings if value != beat_id),
            key=lambda value: (
                abs(siblings.index(value) - target_index),
                0 if siblings.index(value) > target_index else 1,
                value,
            ),
        )
        receiver_id = next(
            (
                value
                for value in receivers
                if capacity_slack.get(value, 0.0) >= delta + 1e-6
            ),
            None,
        )
        if receiver_id is None:
            continue
        before_target = working_durations[beat_id]
        before_receiver = working_durations[receiver_id]
        working_durations[beat_id] -= delta
        working_durations[receiver_id] += delta
        capacity_slack[receiver_id] -= delta
        adjustments.append(
            {
                "visual_beat_id": beat_id,
                "narration_unit_id": parent_id,
                "receiver_visual_beat_id": receiver_id,
                "prior_duration": round(before_target, 6),
                "rebalanced_duration": round(
                    working_durations[beat_id], 6
                ),
                "receiver_prior_duration": round(before_receiver, 6),
                "receiver_rebalanced_duration": round(
                    working_durations[receiver_id], 6
                ),
                "delta_seconds": round(delta, 6),
                "eligible_capacity": round(eligible_capacity, 6),
            }
        )
        affected_parents.add(parent_id)
    if not adjustments:
        return set()

    for parent_id in affected_parents:
        child_ids = children_by_parent[parent_id]
        parent_rows = [timing_by_id[value] for value in child_ids]
        parent_start = float(parent_rows[0]["start"])
        parent_end = float(parent_rows[-1]["end"])
        if abs(
            sum(working_durations[value] for value in child_ids)
            - (parent_end - parent_start)
        ) > 1e-4:
            raise ValueError("visual timing rebalance changed the parent clock")
        cursor = parent_start
        for index, child_id in enumerate(child_ids):
            row = timing_by_id[child_id]
            end = (
                parent_end
                if index == len(child_ids) - 1
                else round(cursor + working_durations[child_id], 6)
            )
            row["start"] = round(cursor, 6)
            row["end"] = round(end, 6)
            row["duration"] = round(end - cursor, 6)
            cursor = end

    boundary_audit = [
        dict(value)
        for value in timing.get("boundary_audit", ())
        if isinstance(value, Mapping)
    ]
    for row in boundary_audit:
        parent_id = str(row.get("projection_parent_beat_id") or "")
        left_id = str(row.get("left_visual_beat_id") or "")
        if parent_id in affected_parents and left_id in timing_by_id:
            row["boundary"] = round(float(timing_by_id[left_id]["end"]), 6)
            row["method"] = (
                "capacity_aware_local_visual_timing_rebalance"
            )
    updated = dict(timing)
    updated["beats"] = timing_rows
    updated["boundary_audit"] = boundary_audit
    updated["metrics"] = {
        **dict(timing.get("metrics") or {}),
        "timing_sum": round(
            sum(float(value["duration"]) for value in timing_rows), 6
        ),
        "capacity_rebalance_count": len(adjustments),
    }
    updated["projection"] = {
        **dict(timing.get("projection") or {}),
        "capacity_rebalance_policy_version": (
            VISUAL_TIMING_CAPACITY_REBALANCE_POLICY_VERSION
        ),
        "narration_text_changed": False,
        "tts_reused": True,
    }
    prior_fingerprint = str(timing.get("fingerprint") or "")
    updated.pop("fingerprint", None)
    updated["fingerprint"] = fingerprint(updated)
    pending = output / "visual_beat_timing.capacity.pending.json"
    try:
        write_json_atomic(pending, updated)
        load_validated_narration_beat_durations(
            pending,
            beats,
            narration_path,
            expected_audio_duration=float(narration.get("duration") or 0.0),
        )
        os.replace(pending, timing_path)
    finally:
        pending.unlink(missing_ok=True)

    audit_path = output / "visual_timing_capacity_rebalance.json"
    repairs: list[dict[str, Any]] = []
    if audit_path.is_file():
        prior_audit = load_json(audit_path)
        if isinstance(prior_audit, Mapping) and isinstance(
            prior_audit.get("repairs"), list
        ):
            repairs = [dict(value) for value in prior_audit["repairs"]]
    repairs.append(
        {
            "attempt": len(repairs) + 1,
            "policy_version": VISUAL_TIMING_CAPACITY_REBALANCE_POLICY_VERSION,
            "capacity_report_fingerprint": declared_report,
            "prior_visual_timing_fingerprint": prior_fingerprint,
            "visual_timing_fingerprint": updated["fingerprint"],
            "adjustments": adjustments,
            "parent_clock_changed": False,
            "narration_text_changed": False,
            "tts_reused": True,
            "evidence_threshold_changed": False,
            "recorded_at": _utc_timestamp(),
        }
    )
    audit: dict[str, Any] = {
        "schema_version": "1.0.0",
        "policy_version": VISUAL_TIMING_CAPACITY_REBALANCE_POLICY_VERSION,
        "repairs": repairs,
    }
    audit["fingerprint"] = fingerprint(audit)
    write_json_atomic(audit_path, audit)
    return {str(value["visual_beat_id"]) for value in adjustments}


def _apply_supplemental_route_recovery(
    output: Path,
    corpus: MultiSourceCorpus,
    beat_ids: set[str],
    *,
    capacity_report: Mapping[str, Any] | None = None,
) -> set[str]:
    """Persist one audited targeted route widening after Top-K is exhausted."""

    active_beats_path, active_routing_path = _edit_contract_paths(output)
    beats = NarrativeBeatDocument.from_dict(load_json(active_beats_path))
    routing = BeatSourceRoutingPlan.from_dict(load_json(active_routing_path))
    routing.validate_context(beats, corpus)
    available = tuple(source.source_id for source in corpus.registry.sources)
    supplements = _analyzed_supplemental_source_ids(output, available)
    source_ids_by_beat = _analyzed_supplemental_source_ids_by_beat(
        output,
        available,
        beats=beats,
    )
    route_sources_by_beat: dict[str, tuple[str, ...]] = {}
    source_derivations: list[dict[str, Any]] = []
    for beat_id in sorted(beat_ids):
        current_allowed = set(routing.require_route(beat_id).allowed_source_ids)
        strict_new = tuple(
            source_id
            for source_id in source_ids_by_beat.get(beat_id, ())
            if source_id in supplements and source_id not in current_allowed
        )
        if strict_new:
            route_sources_by_beat[beat_id] = strict_new
            source_derivations.extend(
                {
                    "beat_id": beat_id,
                    "source_id": source_id,
                    "derivation": "binding-derived",
                    "neighbor_beat_id": None,
                    "chapter_id": None,
                }
                for source_id in strict_new
            )

    residual = (
        capacity_report.get("global_assignment_residual")
        if isinstance(capacity_report, Mapping)
        else None
    )
    residual_is_global_assignment_scarcity = bool(
        isinstance(residual, Mapping)
        and str(capacity_report.get("complexity") or "").startswith(
            "global_unique_shot_scarcity assignment-residual"
        )
    )
    residual_beat_id = (
        str(residual.get("beat_id") or "")
        if residual_is_global_assignment_scarcity
        else ""
    )
    strict_without_new = {
        beat_id for beat_id in beat_ids if beat_id not in route_sources_by_beat
    }
    if residual_beat_id in strict_without_new:
        story_payload: Mapping[str, Any] = {}
        story_path = output / "global_story_plan.json"
        if story_path.is_file():
            loaded_story = load_json(story_path)
            if isinstance(loaded_story, Mapping):
                story_payload = loaded_story
        raw_chapters = story_payload.get("chapters", ())
        chapters = (
            [dict(value) for value in raw_chapters if isinstance(value, Mapping)]
            if isinstance(raw_chapters, (list, tuple))
            else []
        )
        chapter_derived, chapter_derivations = (
            _chapter_route_derived_supplemental_sources(
                beats,
                routing,
                strict_without_new,
                supplements,
                source_ids_by_beat,
                chapters,
                global_residual_beat_id=residual_beat_id,
            )
        )
        route_sources_by_beat.update(chapter_derived)
        source_derivations.extend(chapter_derivations)
    expanded, changed = _expanded_supplemental_routing_plan(
        routing,
        corpus,
        beat_ids,
        supplements,
        source_ids_by_beat=route_sources_by_beat,
    )
    if not changed:
        return set()
    expanded.validate_context(beats, corpus)
    audit_path = output / "supplemental_route_recovery.json"
    recoveries: list[dict[str, Any]] = []
    if audit_path.is_file():
        prior = load_json(audit_path)
        if isinstance(prior, Mapping) and isinstance(prior.get("recoveries"), list):
            recoveries = [dict(value) for value in prior["recoveries"]]
    capacity_report_fingerprint = (
        str(capacity_report.get("fingerprint") or "")
        if isinstance(capacity_report, Mapping)
        else ""
    )
    active_derivations = [
        row for row in source_derivations if str(row["beat_id"]) in changed
    ]
    recovery_key = fingerprint(
        {
            "policy_version": SUPPLEMENTAL_ROUTE_RECOVERY_POLICY_VERSION,
            "prior_routing_fingerprint": routing.fingerprint,
            "capacity_report_fingerprint": capacity_report_fingerprint or None,
            "source_derivations": active_derivations,
        }
    )
    if any(
        isinstance(value, Mapping) and value.get("recovery_key") == recovery_key
        for value in recoveries
    ):
        return set()
    write_json_atomic(active_routing_path, expanded.to_dict())
    derivation_kinds = sorted(
        {str(value["derivation"]) for value in active_derivations}
    )
    recoveries.append(
        {
            "attempt": len(recoveries) + 1,
            "policy_version": SUPPLEMENTAL_ROUTE_RECOVERY_POLICY_VERSION,
            "beat_ids": sorted(changed),
            "supplemental_source_ids": sorted(
                {str(value["source_id"]) for value in active_derivations}
            ),
            "derivation": (
                derivation_kinds[0] if len(derivation_kinds) == 1 else "mixed"
            ),
            "source_derivations": active_derivations,
            "prior_routing_fingerprint": routing.fingerprint,
            "routing_fingerprint": expanded.fingerprint,
            "capacity_report_fingerprint": capacity_report_fingerprint or None,
            "recovery_key": recovery_key,
            "script_changed": False,
            "acceptance_gates_changed": False,
            "next_action": "targeted_shot_level_semantic_and_vlm_retrieval",
            "recorded_at": _utc_timestamp(),
        }
    )
    audit: dict[str, Any] = {
        "schema_version": "1.0.0",
        "policy_version": SUPPLEMENTAL_ROUTE_RECOVERY_POLICY_VERSION,
        "recoveries": recoveries,
    }
    audit["fingerprint"] = fingerprint(audit)
    write_json_atomic(audit_path, audit)
    return changed


def _audited_route_recovery_chain_connects(
    audit: Any,
    baseline_routing_fingerprint: str,
    current_routing_fingerprint: str,
) -> bool:
    """Prove a fail-closed causal route from a capacity snapshot to an edit commit."""

    if not isinstance(audit, Mapping):
        return False
    declared = audit.get("fingerprint")
    if declared != fingerprint(
        {key: value for key, value in audit.items() if key != "fingerprint"}
    ):
        return False
    policy = audit.get("policy_version")
    recoveries = audit.get("recoveries")
    if (
        audit.get("schema_version") != "1.0.0"
        or not isinstance(policy, str)
        or not policy.startswith(SUPPLEMENTAL_ROUTE_RECOVERY_POLICY_PREFIX)
        or not isinstance(recoveries, list)
        or not recoveries
    ):
        return False
    sha256_pattern = re.compile(r"[0-9a-f]{64}")
    graph: dict[str, set[str]] = {}
    for row in recoveries:
        row_policy = row.get("policy_version") if isinstance(row, Mapping) else None
        if (
            not isinstance(row, Mapping)
            or not isinstance(row_policy, str)
            or not row_policy.startswith(SUPPLEMENTAL_ROUTE_RECOVERY_POLICY_PREFIX)
            or row.get("script_changed") is not False
            or row.get("acceptance_gates_changed") is not False
        ):
            return False
        prior = row.get("prior_routing_fingerprint")
        current = row.get("routing_fingerprint")
        if (
            not isinstance(prior, str)
            or sha256_pattern.fullmatch(prior) is None
            or not isinstance(current, str)
            or sha256_pattern.fullmatch(current) is None
        ):
            return False
        graph.setdefault(prior, set()).add(current)
    pending = [baseline_routing_fingerprint]
    visited: set[str] = set()
    while pending:
        value = pending.pop()
        if value == current_routing_fingerprint:
            return value != baseline_routing_fingerprint
        if value in visited:
            continue
        visited.add(value)
        pending.extend(sorted(graph.get(value, ()), reverse=True))
    return False


def _replay_audited_route_recovery(
    audit: Mapping[str, Any],
    baseline_routing: BeatSourceRoutingPlan,
    target_routing_fingerprint: str,
    corpus: MultiSourceCorpus,
) -> BeatSourceRoutingPlan | None:
    """Reconstruct an audited effective route without trusting a stale root file."""

    if not _audited_route_recovery_chain_connects(
        audit,
        baseline_routing.fingerprint,
        target_routing_fingerprint,
    ):
        return None
    recoveries = audit.get("recoveries")
    if not isinstance(recoveries, list):
        return None

    def replay(
        routing: BeatSourceRoutingPlan,
        visited: frozenset[str],
    ) -> BeatSourceRoutingPlan | None:
        if routing.fingerprint == target_routing_fingerprint:
            return routing
        if routing.fingerprint in visited:
            return None
        next_visited = visited | {routing.fingerprint}
        for row in recoveries:
            if (
                not isinstance(row, Mapping)
                or row.get("prior_routing_fingerprint") != routing.fingerprint
            ):
                continue
            beat_ids = {
                str(value) for value in row.get("beat_ids", ()) if str(value)
            }
            supplements = tuple(
                str(value)
                for value in row.get("supplemental_source_ids", ())
                if str(value)
            )
            derivations = row.get("source_derivations")
            sources_by_beat: dict[str, tuple[str, ...]] | None = None
            if isinstance(derivations, list):
                grouped: dict[str, set[str]] = {}
                for value in derivations:
                    if not isinstance(value, Mapping):
                        return None
                    beat_id = str(value.get("beat_id") or "")
                    source_id = str(value.get("source_id") or "")
                    if not beat_id or not source_id:
                        return None
                    grouped.setdefault(beat_id, set()).add(source_id)
                sources_by_beat = {
                    beat_id: tuple(sorted(source_ids))
                    for beat_id, source_ids in grouped.items()
                }
                supplements = tuple(
                    sorted({source for values in sources_by_beat.values() for source in values})
                )
            if not beat_ids or not supplements:
                continue
            expanded, changed = _expanded_supplemental_routing_plan(
                routing,
                corpus,
                beat_ids,
                supplements,
                source_ids_by_beat=sources_by_beat,
            )
            if (
                not changed
                or expanded.fingerprint != row.get("routing_fingerprint")
            ):
                continue
            completed = replay(expanded, next_visited)
            if completed is not None:
                return completed
        return None

    return replay(baseline_routing, frozenset())


def _planning_route_capacity_duration_floor(
    request: AutonomousEditRequest,
    beats: NarrativeBeatDocument,
    *,
    minimum_clip_duration: float = 1.0,
) -> float:
    """Return the shortest narration that synthesis policy could accept."""

    allowed_delta = (
        0.05
        if request.mode == "fixture"
        else max(
            3.0,
            float(request.target_duration)
            * NARRATION_DURATION_TOLERANCE_RATIO,
        )
    )
    floor = max(
        minimum_clip_duration * len(beats.beats),
        float(request.target_duration) - allowed_delta,
    )
    if request.mode == "production":
        floor = max(floor, MIN_REAL_TARGET_DURATION)
    return round(floor, 6)


def build_route_capacity_preflight_report(
    beats: NarrativeBeatDocument,
    routing: BeatSourceRoutingPlan,
    corpus: MultiSourceCorpus,
    *,
    narration_duration: float,
    narration_fingerprint: str,
    narration_beat_durations: Mapping[str, float] | None = None,
    assignment_policy: ProductionAssignmentPolicy | None = None,
    semantic_config: SemanticCandidateRankerConfig | None = None,
) -> dict[str, Any]:
    """Prove obvious hard-route infeasibility before semantic HTTP work.

    This is intentionally an optimistic necessary-condition audit.  Every
    analyzed shot that clears the assignment clip floor and the catalog VLM
    confidence floor is counted, even if semantic ranking will later reject it.
    Each qualified shot contributes at most once globally, matching production
    assignment.  Consequently a failure is safe to hard-stop; a pass is only
    permission to run the real semantic/VLM gates, never evidence acceptance.
    """

    if not isinstance(beats, NarrativeBeatDocument):
        raise TypeError("route capacity preflight requires NarrativeBeatDocument")
    if not isinstance(routing, BeatSourceRoutingPlan):
        raise TypeError("route capacity preflight requires BeatSourceRoutingPlan")
    if not isinstance(corpus, MultiSourceCorpus):
        raise TypeError("route capacity preflight requires MultiSourceCorpus")
    if not isinstance(narration_fingerprint, str) or not narration_fingerprint:
        raise ValueError("route capacity preflight requires narration fingerprint")
    routing.validate_context(beats, corpus)
    policy = assignment_policy or ProductionAssignmentPolicy()
    policy.validate()
    config = semantic_config or SemanticCandidateRankerConfig()
    config.validate()
    beat_durations = allocate_external_narration_beat_durations(
        beats,
        narration_duration,
        minimum_duration=policy.minimum_clip_duration,
        measured_durations=narration_beat_durations,
    )

    source_capacity: dict[str, dict[str, Any]] = {}
    for bundle in corpus.bundles:
        qualified: list[dict[str, Any]] = []
        excluded_counts = {
            "below_clip_floor": 0,
            "below_catalog_confidence_floor": 0,
        }
        for shot in bundle.shot_catalog.shots:
            safe_duration = max(
                0.0,
                float(shot.duration) - 2.0 * policy.transition_buffer_seconds,
            )
            usable_duration = min(safe_duration, policy.maximum_clip_duration)
            if usable_duration < policy.minimum_clip_duration - 1e-6:
                excluded_counts["below_clip_floor"] += 1
                continue
            if float(shot.confidence) < config.minimum_visual_confidence:
                excluded_counts["below_catalog_confidence_floor"] += 1
                continue
            qualified.append(
                {
                    "qualified_shot_id": shot.qualified_shot_id,
                    "usable_duration": round(usable_duration, 6),
                }
            )
        source_capacity[bundle.source_id] = {
            "source_id": bundle.source_id,
            "analyzed_shot_count": len(bundle.shot_catalog.shots),
            "qualified_shot_count": len(qualified),
            "qualified_duration": round(
                sum(float(value["usable_duration"]) for value in qualified),
                6,
            ),
            "qualified_shots": qualified,
            "excluded_counts": excluded_counts,
        }

    # Connected components of the beat <-> allowed-source bipartite graph keep
    # independent routes independent while exposing shared global shot pools.
    route_sources = {
        beat.beat_id: set(routing.require_route(beat.beat_id).allowed_source_ids)
        for beat in beats.beats
    }
    beat_order = {beat.beat_id: index for index, beat in enumerate(beats.beats)}
    remaining = set(route_sources)
    components: list[dict[str, Any]] = []
    while remaining:
        seed = min(remaining, key=beat_order.__getitem__)
        component_beats = {seed}
        component_sources = set(route_sources[seed])
        changed = True
        while changed:
            changed = False
            for beat_id in sorted(
                remaining.difference(component_beats),
                key=beat_order.__getitem__,
            ):
                if route_sources[beat_id].intersection(component_sources):
                    component_beats.add(beat_id)
                    component_sources.update(route_sources[beat_id])
                    changed = True
        remaining.difference_update(component_beats)
        ordered_beats = sorted(component_beats, key=beat_order.__getitem__)
        ordered_sources = sorted(component_sources)
        qualified_shots = {
            str(shot["qualified_shot_id"]): float(shot["usable_duration"])
            for source_id in ordered_sources
            for shot in source_capacity[source_id]["qualified_shots"]
        }
        required_unique_shots = len(ordered_beats)
        available_unique_shots = len(qualified_shots)
        target_duration = round(
            sum(float(beat_durations[beat_id]) for beat_id in ordered_beats),
            6,
        )
        available_duration = round(sum(qualified_shots.values()), 6)
        cardinality_shortfall = max(
            0, required_unique_shots - available_unique_shots
        )
        duration_shortfall = round(
            max(0.0, target_duration - available_duration), 6
        )
        failure_codes: list[str] = []
        if cardinality_shortfall:
            failure_codes.append("unique_shot_cardinality_insufficient")
        if duration_shortfall > 1e-6:
            failure_codes.append("usable_duration_insufficient")
        component_id = f"route_component_{len(components) + 1:03d}"
        alternatives = [
            {
                "source_id": source_id,
                "qualified_shot_count": int(row["qualified_shot_count"]),
                "qualified_duration": float(row["qualified_duration"]),
                "semantic_compatibility": "unverified",
            }
            for source_id, row in sorted(source_capacity.items())
            if source_id not in component_sources
            and int(row["qualified_shot_count"]) > 0
        ]
        components.append(
            {
                "component_id": component_id,
                "beat_ids": ordered_beats,
                "allowed_source_ids": ordered_sources,
                "required_unique_shot_count": required_unique_shots,
                "available_unique_shot_count": available_unique_shots,
                "unique_shot_cardinality_shortfall": cardinality_shortfall,
                "target_duration": target_duration,
                "available_usable_duration": available_duration,
                "usable_duration_shortfall": duration_shortfall,
                "qualified_shot_ids": sorted(qualified_shots),
                "failure_codes": failure_codes,
                "alternative_analyzed_source_capacity": alternatives,
                "alternative_source_semantics_verified": False,
            }
        )

    infeasible_components = [
        dict(value) for value in components if value["failure_codes"]
    ]
    infeasible_beat_ids = [
        beat.beat_id
        for beat in beats.beats
        if any(
            beat.beat_id in value["beat_ids"]
            for value in infeasible_components
        )
    ]
    critic_issues: list[str] = []
    for component in infeasible_components:
        common = (
            f"component={component['component_id']} "
            f"beats={','.join(component['beat_ids'])} "
            f"route_sources={','.join(component['allowed_source_ids'])}"
        )
        if component["unique_shot_cardinality_shortfall"]:
            critic_issues.append(
                "route_capacity_preflight_unique_shot_cardinality_insufficient: "
                f"{common} required={component['required_unique_shot_count']} "
                f"available={component['available_unique_shot_count']}"
            )
        if float(component["usable_duration_shortfall"]) > 1e-6:
            critic_issues.append(
                "route_capacity_preflight_usable_duration_insufficient: "
                f"{common} target={component['target_duration']:.6f}s "
                f"available={component['available_usable_duration']:.6f}s"
            )
        alternatives = component["alternative_analyzed_source_capacity"]
        alternative_summary = ",".join(
            f"{value['source_id']}[{value['qualified_shot_count']}shots/"
            f"{value['qualified_duration']:.3f}s]"
            for value in alternatives[:8]
        ) or "none"
        critic_issues.append(
            "route_capacity_preflight_reroute_required: preserve accepted narration "
            f"and reroute only {','.join(component['beat_ids'])}; choose only a "
            "semantically compatible analyzed source, then rerun unchanged semantic/VLM "
            f"gates; raw alternative capacity (semantic fit unverified)={alternative_summary}"
        )

    payload: dict[str, Any] = {
        "schema_version": "1.0.0",
        "policy_version": ROUTE_CAPACITY_PREFLIGHT_POLICY_VERSION,
        "project_id": corpus.project_id,
        "corpus_fingerprint": corpus.fingerprint,
        "narrative_beats_fingerprint": narrative_beats_fingerprint(beats),
        "routing_plan_fingerprint": routing.fingerprint,
        "narration_fingerprint": narration_fingerprint,
        "narration_duration": float(narration_duration),
        "beat_duration_strategy": (
            "measured_narration_beat_timing"
            if narration_beat_durations is not None
            else "text_weighted_optimistic_preflight"
        ),
        "assignment_policy": policy.to_dict(),
        "qualification_policy": {
            "kind": "optimistic_pre_semantic_analyzed_shot_upper_bound",
            "minimum_visual_confidence": config.minimum_visual_confidence,
            "semantic_fit_assumed": True,
            "vlm_fit_assumed": True,
            "quality_fit_assumed": True,
            "unique_qualified_shot_global_use_limit": 1,
        },
        "source_capacity": [
            source_capacity[source_id] for source_id in sorted(source_capacity)
        ],
        "components": components,
        "infeasible_components": infeasible_components,
        "infeasible_beat_ids": infeasible_beat_ids,
        "critic_issues": critic_issues,
        "gate_passed": not infeasible_components,
        "complexity": "connected beat-route components O(beats*sources + shots)",
    }
    payload["fingerprint"] = fingerprint(payload)
    return payload


def _semantic_cache_entry_count(output: Path) -> int:
    source_root = output / "sources"
    if not source_root.is_dir():
        return 0
    return sum(
        1
        for cache_root in source_root.glob("source_*/.semantic_candidate_cache")
        if cache_root.is_dir()
        for path in cache_root.rglob("*.json")
        if path.is_file()
    )


def _provider_blocker(exc: Exception) -> bool:
    if isinstance(exc, MaterialSupplementRequired):
        return True
    message = str(exc).casefold()
    return any(value in message for value in ("provider", "credential", "tts", "backend", "model"))


def _artifact_hashes(output: Path) -> dict[str, str]:
    return {
        value: sha256_file(output / Path(*value.split("/")))
        for value in _RUN_MANIFEST_ARTIFACT_PATHS
        if (output / Path(*value.split("/"))).is_file()
    }
