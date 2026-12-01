from __future__ import annotations

import base64
import hashlib
import io
import json
import math
import os
import re
import subprocess
import struct
import sys
import tempfile
import unicodedata
import wave
from dataclasses import dataclass
from difflib import SequenceMatcher
from pathlib import Path
from typing import Any, Iterable, Mapping, Protocol, Sequence, runtime_checkable
from urllib.parse import urlparse

import requests
from jsonschema import Draft202012Validator
from jsonschema.exceptions import ValidationError

from auto_video.model_inference import (
    OpenAICompatibleStructuredBackend,
    bounded_ordered_map,
)
from auto_video.model_inference.batch_cache import structured_backend_cache_identity
from auto_video.multi_source.editing.common import (
    fingerprint,
    load_json,
    write_json_atomic,
)
from auto_video.multi_source.editing.foley import (
    FOLEY_POLICY_VERSION,
    foley_plan_response_schema,
    normalize_foley_events,
)
from auto_video.multi_source.editing.slow_motion import (
    SLOW_MOTION_POLICY_VERSION,
    normalize_slow_motion_events,
    slow_motion_plan_response_schema,
)
from auto_video.narration_lab.v1 import (
    BackendStructuredGenerator,
    FullContinuousV1Author,
    FullContinuousV1Input,
)
from auto_video.narration_authority.authority import (
    AUTHORITY_SCHEMA_VERSION,
    CanonicalNarration,
    NarrationAuthorityError,
    NARRATION_DURATION_TOLERANCE_RATIO,
    NarrationPatchSet,
    NarrationRevisionRequest,
    apply_local_patchset_with_rebased_units,
    assert_planning_response_has_no_narration,
    bind_v1_authoring_narration_units,
    finalize_candidate,
    project_spoken_chapter_structure,
    requires_writer_owned_full_document_rewrite,
    split_narration_contract_claims,
    validate_bound_narration_units,
    validate_audience_ready,
    validate_narration_lineage,
)
from auto_video.narration_authority.backend import (
    StructuredNarrationAuthority,
    canonical_from_text,
    sol_authored_content_trust_fingerprint,
)
from auto_video.shot_intelligence.narrative_schema import (
    ALLOWED_SUPPORT_REQUIREMENTS_BY_BEAT_TYPE,
    BEAT_TYPES,
    spoken_visual_span_schema,
    resolve_exact_text_contextual_reclassification,
    validate_exact_text_contextual_semantic_eligibility,
)

from auto_video.web_search.realtime_research import (
    ResearchStructuredBackend, research_evidence_rows,
)

from .narrative_logic import audit_narrative_logic, narrative_logic_issues
from .schema import AutonomousEditRequest, SourceEvidencePack
from .visual_gap_context import GUIDANCE as VISUAL_GAP_CONTEXT_GUIDANCE
from .spoken_style import (
    BLOCKING_SPOKEN_STYLE_ISSUE_CODES,
    SPOKEN_STYLE_POLICY_VERSION,
    audit_spoken_style,
    effective_spoken_units,
    opening_editorial_scaffolding_families,
    spoken_style_issues,
    spoken_style_rows_from_script,
)


AUTONOMOUS_PLANNER_VERSION = (
    "autonomous-narration-authority-planner-v58-spoken-story-span-routing"
)


class MissingVisualSourceRoute(RuntimeError):
    """The locked narration names footage absent from the analyzed source set."""

    def __init__(self, gaps: Sequence[Mapping[str, str]]) -> None:
        self.gaps = tuple(dict(value) for value in gaps)
        super().__init__(
            "locked narration needs supplemental footage for "
            + ", ".join(value["beat_id"] for value in self.gaps)
        )
# The frozen resume profile describes the physical provider/runtime contract,
# not prompt or validator policy.  Keep that identity epoch stable across
# policy-only upgrades; planning checkpoint keys below bind the current planner
# and spoken-style policy versions independently.
AUTONOMOUS_PLANNER_RUNTIME_IDENTITY_VERSION = (
    "autonomous-script-material-feedback-planner-v29"
)
EDITORIAL_BRIEF_VERSION = "1.0.0"
INITIAL_PLANNING_PROJECTION_VERSION = "transcript-only-budgeted-n-source-planning-v2"
EVIDENCE_CAPACITY_REQUEST_PROJECTION_VERSION = (
    "bounded-evidence-capacity-request-v2-retain-cited-transcripts"
)
MATERIAL_FEEDBACK_DECISION_POLICY_VERSION = (
    "joint-script-footage-support-v27-complete-relational-montage-preflight"
)
CAPACITY_PATCH_PROMPT_VERSION = (
    "narration-revision-request-v2-preserve-visual-anchors"
)
VISUAL_DECOMPOSITION_AUTHORITY_REPLAY_POLICY_VERSION = (
    "content-addressed-visual-decomposition-authority-replay-v1"
)
ADAPTIVE_SCRIPT_REVISION_PROMPT_VERSION = "narration-revision-request-v1-no-prose"
MIN_READABLE_CAPACITY_PATCH_UNITS = 6
_TEXT_CHANGING_CAPACITY_ACTIONS = frozenset(
    {"adapt_script", "acquire_and_adapt"}
)


def _capacity_local_revision_authority(
    capacity_context: Mapping[str, Any],
    revision_parent: CanonicalNarration,
) -> dict[str, Any]:
    """Bind accepted plan beats to canonical parent units without guessing.

    Capacity decisions use stable ``beat_*`` identities while narration
    authority exposes ``unit_*`` identities.  The bridge is legal only when
    both ordered partitions have identical byte-for-byte text boundaries.
    """

    current = capacity_context.get("current_plan")
    material = capacity_context.get("material_feedback_decision")
    if not isinstance(current, Mapping) or not isinstance(current.get("beats"), list):
        raise NarrationAuthorityError(
            "capacity local revision requires accepted current-plan beats"
        )
    if not isinstance(material, Mapping) or not isinstance(material.get("decisions"), list):
        raise NarrationAuthorityError(
            "capacity local revision requires material-feedback decisions"
        )
    beats = [
        dict(value) for value in current["beats"] if isinstance(value, Mapping)
    ]
    if len(beats) != len(current["beats"]) or not beats:
        raise NarrationAuthorityError("capacity current-plan beats are malformed")
    units = validate_bound_narration_units(
        revision_parent.full_text, revision_parent.narration_units
    )
    if len(beats) != len(units):
        raise NarrationAuthorityError(
            "capacity beat/unit rebasing requires identical accepted partition counts"
        )
    beat_ids = [str(value.get("beat_id") or "") for value in beats]
    if any(not value for value in beat_ids) or len(set(beat_ids)) != len(beat_ids):
        raise NarrationAuthorityError("capacity beat/unit rebasing has invalid beat IDs")
    mapping_rows: list[dict[str, Any]] = []
    for beat, unit in zip(beats, units):
        beat_text = str(beat.get("text") or "")
        if not beat_text or beat_text != str(unit["text"]):
            raise NarrationAuthorityError(
                "capacity beat/unit rebasing requires exact ordered text boundaries: "
                + str(beat.get("beat_id") or "")
            )
        mapping_rows.append(
            {
                "beat_id": str(beat["beat_id"]),
                "unit_id": str(unit["unit_id"]),
                "start": int(unit["start"]),
                "end": int(unit["end"]),
            }
        )
    if "".join(str(value.get("text") or "") for value in beats) != revision_parent.full_text:
        raise NarrationAuthorityError(
            "capacity current-plan beats do not round-trip canonical parent text"
        )

    known_beats = set(beat_ids)
    authorized_beats: set[str] = set()
    seen_decisions: set[str] = set()
    for raw in material["decisions"]:
        if not isinstance(raw, Mapping):
            raise NarrationAuthorityError(
                "capacity material-feedback decision is malformed"
            )
        beat_id = str(raw.get("beat_id") or "")
        action = str(raw.get("action") or "")
        if beat_id in seen_decisions:
            raise NarrationAuthorityError(
                "capacity material-feedback decisions duplicate beat: " + beat_id
            )
        seen_decisions.add(beat_id)
        if action not in _TEXT_CHANGING_CAPACITY_ACTIONS:
            continue
        if beat_id not in known_beats:
            raise NarrationAuthorityError(
                "capacity material feedback authorizes an unknown beat: " + beat_id
            )
        authorized_beats.add(beat_id)
    authorized_rows = [
        dict(value) for value in mapping_rows if value["beat_id"] in authorized_beats
    ]
    if not authorized_rows:
        raise NarrationAuthorityError(
            "capacity local revision has no text-changing authorized beats"
        )
    return {
        "mapping_policy": "exact-ordered-beat-to-parent-unit-v1",
        "beat_to_unit": {
            str(value["beat_id"]): str(value["unit_id"])
            for value in mapping_rows
        },
        "unit_to_beat": {
            str(value["unit_id"]): str(value["beat_id"])
            for value in mapping_rows
        },
        "authorized_beat_ids": [
            str(value["beat_id"]) for value in authorized_rows
        ],
        "authorized_unit_ids": [
            str(value["unit_id"]) for value in authorized_rows
        ],
        "authorized_unit_spans": [
            {
                "unit_id": str(value["unit_id"]),
                "start": int(value["start"]),
                "end": int(value["end"]),
            }
            for value in authorized_rows
        ],
    }


def _validate_capacity_planning_revision_request(
    request: NarrationRevisionRequest,
    authority: Mapping[str, Any],
) -> None:
    expected = tuple(
        str(value) for value in authority.get("authorized_unit_ids", ())
    )
    visual_issue = request.visual_capacity_issue
    nested_target_ids = (
        tuple(str(value) for value in visual_issue.get("target_unit_ids", ()))
        if isinstance(visual_issue, Mapping)
        else ()
    )
    if (
        not expected
        or request.scope != "unit"
        or request.full_rewrite_requested
        or request.target_chapter_ids
        or tuple(request.target_unit_ids) != expected
        or any(value not in expected for value in nested_target_ids)
    ):
        raise NarrationAuthorityError(
            "capacity Planning request must target exactly the authorized parent units: "
            + ",".join(expected)
        )


def _authority_replay_evidence_rows(
    evidence: Sequence[SourceEvidencePack],
) -> list[dict[str, Any]]:
    """Rebuild the exact evidence identity used by factual assurance."""

    by_id: dict[str, dict[str, Any]] = {}
    for pack in evidence:
        for row in pack.segments:
            qualified_id = str(row.get("qualified_id") or "")
            if not qualified_id:
                continue
            normalized = {
                "evidence_id": qualified_id,
                "source_id": pack.source_id,
                "kind": "transcript_segment",
                "text": str(row.get("text") or ""),
                "start": row.get("start"),
                "end": row.get("end"),
            }
            if qualified_id in by_id and by_id[qualified_id] != normalized:
                raise NarrationAuthorityError(
                    "authority replay evidence identity collision: " + qualified_id
                )
            by_id[qualified_id] = normalized
        for row in pack.shots:
            qualified_id = str(row.get("qualified_id") or "")
            if not qualified_id:
                continue
            normalized = {
                "evidence_id": qualified_id,
                "source_id": pack.source_id,
                "kind": "verified_shot",
                "description": str(row.get("description") or ""),
                "start": row.get("start"),
                "end": row.get("end"),
            }
            if qualified_id in by_id and by_id[qualified_id] != normalized:
                raise NarrationAuthorityError(
                    "authority replay evidence identity collision: " + qualified_id
                )
            by_id[qualified_id] = normalized
    if not by_id:
        raise NarrationAuthorityError("authority replay requires analyzed evidence")
    return [by_id[value] for value in sorted(by_id)]


def _load_visual_decomposition_authority_replay(
    replay_spec: Mapping[str, Any],
    *,
    request: AutonomousEditRequest,
    evidence: Sequence[SourceEvidencePack],
    content_contract: Mapping[str, Any],
    canonical_base_artifact: Mapping[str, Any] | None,
    current_canonical_artifact: Mapping[str, Any] | None,
    existing_lineage_artifact: Mapping[str, Any] | None,
    reference_script: str,
    current_provider_fingerprint: str,
) -> dict[str, Any]:
    """Validate and load a Writer result rejected only by visual projection.

    The archive remains diagnostic until the rebuilt locked plan passes the
    normal Planning Critic and visual-decomposition pre-commit gate.  This
    loader never promotes artifacts and never calls a model.
    """

    required_spec_fields = {
        "policy_version",
        "archive_path",
        "expected_rejection_fingerprint",
        "expected_final_narration_id",
        "expected_final_full_text_sha256",
    }
    if set(replay_spec) != required_spec_fields:
        raise NarrationAuthorityError(
            "authority replay specification fields mismatch"
        )
    if replay_spec.get("policy_version") != (
        VISUAL_DECOMPOSITION_AUTHORITY_REPLAY_POLICY_VERSION
    ):
        raise NarrationAuthorityError("unsupported authority replay policy")
    raw_path = Path(str(replay_spec.get("archive_path") or ""))
    if not raw_path.is_absolute():
        raise NarrationAuthorityError(
            "authority replay archive path must be absolute"
        )
    path = raw_path.expanduser().resolve()
    if path.name != "authority_result.json" or not path.is_file():
        raise NarrationAuthorityError(
            "authority replay archive is missing or has an invalid name"
        )
    envelope = load_json(path)
    required_envelope_fields = {
        "schema_version",
        "status",
        "accepted_as_canonical",
        "material_downloaded",
        "failure_stage",
        "error",
        "planning_critic_gate_passed",
        "planning_critic",
        "authority_result",
        "fingerprint",
    }
    optional_envelope_fields = {"diagnostic_artifacts"}
    if (
        not isinstance(envelope, Mapping)
        or not required_envelope_fields.issubset(envelope)
        or set(envelope).difference(
            required_envelope_fields | optional_envelope_fields
        )
    ):
        raise NarrationAuthorityError(
            "authority replay rejection envelope fields mismatch"
        )
    declared_rejection_fingerprint = str(envelope.get("fingerprint") or "")
    actual_rejection_fingerprint = fingerprint(
        {key: value for key, value in envelope.items() if key != "fingerprint"}
    )
    if (
        declared_rejection_fingerprint != actual_rejection_fingerprint
        or declared_rejection_fingerprint
        != str(replay_spec.get("expected_rejection_fingerprint") or "")
    ):
        raise NarrationAuthorityError(
            "authority replay rejection fingerprint mismatch"
        )
    if (
        envelope.get("schema_version") != "1.0.0"
        or envelope.get("status") != "rejected"
        or envelope.get("accepted_as_canonical") is not False
        or envelope.get("material_downloaded") is not False
        or envelope.get("failure_stage") != "visual_decomposition"
        or envelope.get("planning_critic_gate_passed") is not True
        or not isinstance(envelope.get("error"), Mapping)
        or not str(envelope["error"].get("message") or "")
    ):
        raise NarrationAuthorityError(
            "authority replay is not a visual-decomposition-only rejection"
        )

    critic = envelope.get("planning_critic")
    if not isinstance(critic, Mapping):
        raise NarrationAuthorityError("authority replay lacks Planning Critic evidence")
    critic_fingerprint = str(critic.get("fingerprint") or "")
    if critic_fingerprint != fingerprint(
        {key: value for key, value in critic.items() if key != "fingerprint"}
    ):
        raise NarrationAuthorityError(
            "authority replay Planning Critic fingerprint mismatch"
        )
    corpus_fingerprints = {
        str(value.corpus_fingerprint) for value in evidence
    }
    request_source_ids = tuple(value.source_id for value in request.sources)
    evidence_source_ids = tuple(value.source_id for value in evidence)
    if (
        len(corpus_fingerprints) != 1
        or evidence_source_ids != request_source_ids
        or critic.get("project_id") != request.project_id
        or critic.get("request_fingerprint") != request.fingerprint
        or critic.get("corpus_fingerprint") != next(iter(corpus_fingerprints))
        or critic.get("provider_mode") != request.mode
        or critic.get("gate_passed") is not True
        or list(critic.get("issues") or ())
    ):
        raise NarrationAuthorityError(
            "authority replay request/corpus/critic binding mismatch"
        )

    authority_result = envelope.get("authority_result")
    required_result_fields = {
        "canonical_narration_base",
        "planning_revision_request",
        "writer_patchset",
        "naturalness_patchset",
        "canonical_narration_final",
        "narration_lineage",
        "factuality_report",
        "duration_report",
        "audience_ready_report",
        "segmentation_roundtrip",
        "preservation_metrics",
        "authority_schema_version",
    }
    if not isinstance(authority_result, Mapping) or set(authority_result) != required_result_fields:
        raise NarrationAuthorityError("authority replay result fields mismatch")
    if authority_result.get("authority_schema_version") != AUTHORITY_SCHEMA_VERSION:
        raise NarrationAuthorityError("authority replay schema version mismatch")
    final = authority_result.get("canonical_narration_final")
    if not isinstance(final, Mapping):
        raise NarrationAuthorityError("authority replay lacks canonical final")
    final_text = str(final.get("full_text") or "")
    final_sha256 = hashlib.sha256(final_text.encode("utf-8")).hexdigest()
    final_id = str(final.get("narration_id") or "")
    final_payload_fingerprint = str(final.get("fingerprint") or "")
    if (
        not final_text
        or final_id != str(replay_spec["expected_final_narration_id"])
        or final_sha256 != str(replay_spec["expected_final_full_text_sha256"])
        or final.get("full_text_sha256") != final_sha256
        or final.get("audience_ready") is not True
        or final_payload_fingerprint != fingerprint(
            {key: value for key, value in final.items() if key != "fingerprint"}
        )
    ):
        raise NarrationAuthorityError(
            "authority replay canonical final identity mismatch"
        )
    expected_directory = (
        f"{final_sha256[:16]}--{declared_rejection_fingerprint[:12]}"
    )
    if path.parent.name != expected_directory:
        raise NarrationAuthorityError(
            "authority replay path is not content-addressed"
        )
    diagnostic_artifacts = envelope.get("diagnostic_artifacts")
    if diagnostic_artifacts is not None:
        expected_diagnostic_names = {
            "global_story_plan.json",
            "unified_script.json",
            "narrative_beats.json",
            "beat_source_routing.json",
        }
        if (
            not isinstance(diagnostic_artifacts, Mapping)
            or set(diagnostic_artifacts) != expected_diagnostic_names
        ):
            raise NarrationAuthorityError(
                "authority replay diagnostic artifact manifest mismatch"
            )
        for name in sorted(expected_diagnostic_names):
            metadata = diagnostic_artifacts.get(name)
            diagnostic_path = path.parent / name
            if (
                not isinstance(metadata, Mapping)
                or set(metadata) != {"path", "fingerprint"}
                or metadata.get("path") != name
                or not diagnostic_path.is_file()
            ):
                raise NarrationAuthorityError(
                    "authority replay diagnostic artifact is missing: " + name
                )
            diagnostic_payload = load_json(diagnostic_path)
            if metadata.get("fingerprint") != fingerprint(diagnostic_payload):
                raise NarrationAuthorityError(
                    "authority replay diagnostic fingerprint mismatch: " + name
                )
    final_units = final.get("narration_units")
    if not isinstance(final_units, list) or not final_units:
        raise NarrationAuthorityError(
            "authority replay canonical final lacks narration units"
        )
    bound_units = validate_bound_narration_units(final_text, final_units)
    if "".join(str(value["text"]) for value in bound_units) != final_text:
        raise NarrationAuthorityError(
            "authority replay narration units do not round-trip"
        )
    provenance = final.get("generation_provenance")
    if (
        not isinstance(provenance, Mapping)
        or provenance.get("authoritative_writer") != "Naturalness Finalizer"
        or provenance.get("planning_authored_text") is not False
    ):
        raise NarrationAuthorityError(
            "authority replay canonical provenance mismatch"
        )
    fresh_audience = validate_audience_ready(final_text)
    if not fresh_audience["gate_passed"]:
        raise NarrationAuthorityError(
            "authority replay fails the current audience-ready gate"
        )

    if not all(
        isinstance(value, Mapping)
        for value in (
            canonical_base_artifact,
            current_canonical_artifact,
            existing_lineage_artifact,
        )
    ):
        raise NarrationAuthorityError(
            "authority replay requires current canonical authority artifacts"
        )
    assert isinstance(canonical_base_artifact, Mapping)
    assert isinstance(current_canonical_artifact, Mapping)
    assert isinstance(existing_lineage_artifact, Mapping)
    current_text = str(current_canonical_artifact.get("full_text") or "")
    current_sha256 = hashlib.sha256(current_text.encode("utf-8")).hexdigest()
    current_id = str(current_canonical_artifact.get("narration_id") or "")
    if (
        not current_id
        or current_text != reference_script
        or current_canonical_artifact.get("full_text_sha256") != current_sha256
    ):
        raise NarrationAuthorityError(
            "authority replay current canonical parent mismatch"
        )
    validate_narration_lineage(
        existing_lineage_artifact,
        expected_final_id=current_id,
        expected_final_sha256=current_sha256,
    )
    archived_base = authority_result.get("canonical_narration_base")
    revision_request = authority_result.get("planning_revision_request")
    writer_patchset = authority_result.get("writer_patchset")
    naturalness_patchset = authority_result.get("naturalness_patchset")
    archived_lineage = authority_result.get("narration_lineage")
    if not all(
        isinstance(value, Mapping)
        for value in (
            archived_base,
            revision_request,
            writer_patchset,
            naturalness_patchset,
            archived_lineage,
        )
    ):
        raise NarrationAuthorityError(
            "authority replay lineage artifacts are malformed"
        )
    assert isinstance(archived_base, Mapping)
    assert isinstance(revision_request, Mapping)
    assert isinstance(writer_patchset, Mapping)
    assert isinstance(naturalness_patchset, Mapping)
    assert isinstance(archived_lineage, Mapping)
    if (
        archived_base.get("full_text_sha256")
        != canonical_base_artifact.get("full_text_sha256")
        or archived_base.get("full_text") != canonical_base_artifact.get("full_text")
        or revision_request.get("parent_narration_id") != current_id
        or revision_request.get("parent_full_text_sha256") != current_sha256
        or revision_request.get("scope") != "full_document"
        or revision_request.get("full_rewrite_requested") is not True
        or list(revision_request.get("target_unit_ids") or ())
        or list(revision_request.get("target_chapter_ids") or ())
        or writer_patchset.get("authoritative_writer") != "Narration Writer"
        or writer_patchset.get("parent_narration_id") != current_id
        or writer_patchset.get("parent_full_text_sha256") != current_sha256
        or writer_patchset.get("triggered_by_request_id")
        != revision_request.get("request_id")
        or naturalness_patchset.get("authoritative_writer")
        != "Naturalness Finalizer"
        or naturalness_patchset.get("triggered_by_request_id")
        != revision_request.get("request_id")
        or naturalness_patchset.get("parent_full_text_sha256") != final_sha256
        or list(naturalness_patchset.get("patches") or ())
        or naturalness_patchset.get("provenance", {}).get("mode")
        != "read_only_writer_output_seal"
        or naturalness_patchset.get("provenance", {}).get(
            "prose_model_call_performed"
        )
        is not False
        or naturalness_patchset.get("provenance", {}).get(
            "writer_output_preserved_byte_exactly"
        )
        is not True
    ):
        raise NarrationAuthorityError(
            "authority replay Writer/Finalizer provenance mismatch"
        )
    writer_patches = writer_patchset.get("patches")
    if (
        not isinstance(writer_patches, list)
        or len(writer_patches) != 1
        or not isinstance(writer_patches[0], Mapping)
        or writer_patches[0].get("operation") != "replace_span"
        or writer_patches[0].get("start") != 0
        or writer_patches[0].get("end") != len(current_text)
        or writer_patches[0].get("parent_sha256") != current_sha256
        or writer_patches[0].get("text") != final_text
    ):
        raise NarrationAuthorityError(
            "authority replay is not the archived full-document Writer output"
        )
    validate_narration_lineage(
        archived_lineage,
        expected_final_id=final_id,
        expected_final_sha256=final_sha256,
    )
    current_versions = existing_lineage_artifact.get("versions")
    archived_versions = archived_lineage.get("versions")
    if (
        not isinstance(current_versions, list)
        or not isinstance(archived_versions, list)
        or archived_versions[: len(current_versions)] != current_versions
    ):
        raise NarrationAuthorityError(
            "authority replay does not extend the current lineage exactly"
        )

    audience_report = authority_result.get("audience_ready_report")
    factuality_report = authority_result.get("factuality_report")
    duration_report = authority_result.get("duration_report")
    segmentation_report = authority_result.get("segmentation_roundtrip")
    preservation_report = authority_result.get("preservation_metrics")
    if not all(
        isinstance(value, Mapping)
        for value in (
            audience_report,
            factuality_report,
            duration_report,
            segmentation_report,
            preservation_report,
        )
    ):
        raise NarrationAuthorityError("authority replay gate reports are malformed")
    assert isinstance(audience_report, Mapping)
    assert isinstance(factuality_report, Mapping)
    assert isinstance(duration_report, Mapping)
    assert isinstance(segmentation_report, Mapping)
    assert isinstance(preservation_report, Mapping)
    contract_claims, production_constraints = split_narration_contract_claims(
        tuple(
            dict(value)
            for value in content_contract.get("must_preserve_facts", ())
            if isinstance(value, Mapping)
        ),
        project_brief=request.instruction,
    )
    assurance_contract = _authority_content_contract_projection(
        content_contract,
        spoken_claims=contract_claims,
        production_constraints=production_constraints,
    )
    evidence_rows = _authority_replay_evidence_rows(evidence)
    reviewed_units = [
        {
            "unit_id": str(value["unit_id"]),
            "text_sha256": hashlib.sha256(
                str(value["text"]).encode("utf-8")
            ).hexdigest(),
        }
        for value in bound_units
    ]
    if (
        audience_report.get("gate_passed") is not True
        or list(audience_report.get("production_metadiscourse_hits") or ())
        or factuality_report.get("gate_passed") is not True
        or int(factuality_report.get("unsupported_claim_count") or 0) != 0
        or int(factuality_report.get("omitted_required_claim_count") or 0) != 0
        or factuality_report.get("final_narration_sha256") != final_sha256
        or factuality_report.get("assurance_policy_fingerprint")
        != sol_authored_content_trust_fingerprint()
        or factuality_report.get("assurance_provider_fingerprint")
        != current_provider_fingerprint
        or factuality_report.get("content_contract_fingerprint")
        != fingerprint(assurance_contract)
        or factuality_report.get("evidence_pack_fingerprint")
        != fingerprint(evidence_rows)
        or factuality_report.get("reviewed_units") != reviewed_units
        or factuality_report.get("entity_number_consistency", {}).get(
            "gate_passed"
        )
        is not True
        or duration_report.get("gate_passed") is not True
        or float(duration_report.get("target_duration_seconds") or 0.0)
        != float(request.target_duration)
        or segmentation_report.get("gate_passed") is not True
        or segmentation_report.get("full_text_sha256") != final_sha256
        or int(segmentation_report.get("unit_count") or 0) != len(bound_units)
        or int(preservation_report.get("narration_unit_count") or 0)
        != len(bound_units)
        or list(
            preservation_report.get("production_metadiscourse_diagnostics")
            or ()
        )
    ):
        raise NarrationAuthorityError(
            "authority replay accepted gate evidence mismatch"
        )
    return {str(key): value for key, value in authority_result.items()}


def _actionable_narration_feedback(values: Sequence[str]) -> list[str]:
    """Keep recent repair facts, not the unbounded historical error ledger."""

    detailed: list[str] = []
    fallback: list[str] = []
    for raw in values:
        value = " ".join(str(raw).splitlines()).strip()
        # Planning Critic is the authoritative projection of blocking spoken-style
        # findings. Preserve those exact bounded diagnostics so the next
        # NarrationRevisionRequest can send them back to Narration Writer. The
        # previous authority migration kept only factual/duration failures here,
        # which made a Writer speakability defect invisible to the next attempt.
        spoken_indexes = [
            value.find(marker)
            for marker in BLOCKING_SPOKEN_STYLE_ISSUE_CODES
            if marker in value
        ]
        if spoken_indexes:
            marker_index = min(spoken_indexes)
            compact = value[marker_index : marker_index + 2400]
            if compact not in detailed:
                detailed.append(compact)
            continue
        superseded_truth_only_failure = bool(
            "canonical narration validation failed:" in value
            and any(
                marker in value
                for marker in (
                    "factuality",
                    "unsupported_claim_check",
                    "required_claim_coverage",
                    "unsupported_claims=",
                    "omitted_required_claims=",
                )
            )
            and not any(
                marker in value
                for marker in (
                    "duration=",
                    "editorial_readiness=",
                    "audience-ready validation:",
                    "segmentation_roundtrip",
                )
            )
        )
        if superseded_truth_only_failure:
            continue
        accepted_markers = (
            "canonical narration validation failed:",
            "Naturalness Finalizer output failed audience-ready validation:",
            "Opening compound repetition remains after Writer/Finalizer:",
            "Planning request facts_to_add already exist in canonical parent",
            "Writer did not provenance every requested factual addition",
            "Writer local patch span escaped its target unit",
        )
        marker_indexes = [
            value.find(marker) for marker in accepted_markers if marker in value
        ]
        if not marker_indexes:
            continue
        marker_index = min(marker_indexes)
        compact = value[marker_index : marker_index + 2400]
        if compact not in fallback:
            fallback.append(compact)
        if any(
            detail_marker in compact
            for detail_marker in (
                "unsupported_claims=",
                "omitted_required_claims=",
                'duration={"estimated_seconds"',
                "editorial_readiness=",
                "claim_ids=",
                "audience-ready validation:",
            )
        ) and compact not in detailed:
            detailed.append(compact)
    if detailed:
        return detailed[-2:]
    return fallback[-1:]


def _authority_content_contract_projection(
    content_contract: Mapping[str, Any],
    *,
    spoken_claims: Sequence[Mapping[str, Any]],
    production_constraints: Sequence[Mapping[str, Any]],
) -> dict[str, Any]:
    """Build the only contract shape Writer and Assurance may consume.

    Historical v1 artifacts duplicated claim rows under aliases such as
    ``evidence_supported_expressions`` and stale ``spoken_required_claims``.
    Overwriting only ``must_preserve_facts`` left contradictory copies in the
    prompt, allowing a migrated silent constraint to leak back into prose.
    Reconstruct every claim-bearing collection from the current role projection
    and leave post-analysis evidence authority to the evidence pack.
    """

    safe_metadata_keys = (
        "schema_version",
        "contract_type",
        "project",
        "thesis",
        "editorial_point_of_view",
        "entities_and_places",
        "uncertain_or_forbidden_additions",
        "authoring_policy",
        "missing_field_policy",
    )
    projected = {
        key: content_contract[key]
        for key in safe_metadata_keys
        if key in content_contract
    }
    canonical_spoken_claims = [dict(value) for value in spoken_claims]
    projected.update(
        {
            "must_preserve_facts": canonical_spoken_claims,
            "spoken_required_claims": canonical_spoken_claims,
            "production_constraints": [
                dict(value) for value in production_constraints
            ],
            "required_claim_coverage_policy": "canonical_spoken_claims_only",
            "content_truth_policy": (
                "sol_authored_narration_trusted_no_secondary_fact_gate"
            ),
            "visual_evidence_policy": (
                "classified_separately_per_visual_beat"
            ),
            "claim_collection_authority": "canonical_role_projection_only",
        }
    )
    projected["fingerprint"] = fingerprint(projected)
    return projected


def _opening_compound_repetition_diagnostics(
    narration_units: Sequence[Mapping[str, Any]],
    required_entities: Sequence[str],
) -> dict[str, Any]:
    """Surface only adjacent list-shaped openings for SOL semantic review.

    This is a candidate detector, not a semantic verdict.  Entity-rich travel
    paragraphs routinely mention several landmarks and later use words such as
    ``体验``; neither fact proves that two adjacent units repeat one another.
    Require a compound entity enumeration inside one sentence and an immediate
    mapped-category list before asking Planning/Writing to review it.
    """

    opening = [dict(value) for value in narration_units[:6]]
    entity_set = {str(value) for value in required_entities if str(value)}
    candidate_ids: list[str] = []
    for index, unit in enumerate(opening[:-1]):
        text = str(unit.get("text") or "")
        sentences = [
            value
            for value in re.split(r"(?<=[。！？!?])", text)
            if value.strip()
        ]
        compound_entity_list = any(
            len({value for value in entity_set if value in sentence}) >= 3
            and len(re.findall(r"[、，,]", sentence)) >= 2
            for sentence in sentences
        )
        if not compound_entity_list:
            continue
        mapped_text = str(opening[index + 1].get("text") or "")
        if not (
            re.search(r"(?:分别|共同|路线|体验|指向|延伸|构成)", mapped_text)
            and len(re.findall(r"[、，,]", mapped_text)) >= 2
        ):
            continue
        window = opening[index : min(len(opening), index + 3)]
        candidate_ids.extend(
            str(row.get("unit_id") or "") for row in window
            if str(row.get("unit_id") or "")
        )
    return {
        "semantic_decision_required": bool(candidate_ids),
        "candidate_unit_ids": list(dict.fromkeys(candidate_ids)),
        "issue": (
            "Adjacent opening units may separately enumerate destinations and "
            "their mapped experience categories. Planning must request a bounded "
            "redundancy review; Narration Writer decides whether to merge them and "
            "authors any provenance-bearing local patch."
            if candidate_ids else None
        ),
        "planning_may_write_replacement_prose": False,
    }
ADAPTIVE_COHERENCE_REPAIR_PROMPT_VERSION = (
    "adaptive-reversion-coherence-repair-v1"
)
ADAPTIVE_COHERENCE_REVIEW_PROMPT_VERSION = (
    "adaptive-reversion-coherence-review-v1"
)
ADAPTIVE_EVIDENCE_CHUNK_PROMPT_VERSION = (
    "adaptive-beat-evidence-chunk-v7-sol-visual-anchor-binding"
)
ADAPTIVE_VISUAL_IDENTITY_PROJECTION_VERSION = (
    "locked-narration-source-visual-identity-v1"
)
LOCKED_SOURCE_ROUTE_INVENTORY_VERSION = (
    "locked-narration-source-route-inventory-v3-sufficient-relevant-source-routing"
)
LOCKED_SOURCE_ROUTE_TOPIC_HINT_LIMIT = 8
TTS_PROVIDER_VERSION = "autonomous-unified-tts-v1"
WINDOWS_SAPI_TTS_VERSION = "windows-sapi-unified-tts-v1"
EDGE_NEURAL_TTS_VERSION = "edge-neural-unified-tts-v2-sentence-boundaries"
MINIMAX_TTS_VERSION = "minimax-unified-tts-v2-sol-directed-delivery"
MINIMAX_NARRATION_DELIVERY_RUNTIME_IDENTITY_VERSION = (
    "sol-whole-narration-delivery-direction-v1"
)
MINIMAX_NARRATION_DELIVERY_POLICY_VERSION = (
    "sol-whole-narration-delivery-direction-v4-natural-youthful-balance"
)
MINIMAX_TTS_DEFAULT_ENDPOINT = "https://api.minimaxi.com/v1/t2a_v2"
MINIMAX_TTS_ALLOWED_HOSTS = frozenset(
    {
        "api.minimaxi.com",
        "api-bj.minimaxi.com",
        "api.minimax.io",
        "api-uw.minimax.io",
    }
)
MINIMAX_NARRATION_VOICE_OPTIONS: tuple[tuple[str, str], ...] = (
    ("male-qn-qingse", "Young male voice: clear, youthful, and natural"),
    ("male-qn-jingying", "Confident male voice: lively, assured, and concise"),
    ("male-qn-daxuesheng", "Young male voice: friendly, energetic, and conversational"),
    ("female-yujie", "Mature female voice: confident and powerful"),
    ("female-chengshu", "Mature female voice: steady, clear, and approachable"),
    ("Chinese (Mandarin)_Reliable_Executive", "Executive voice: credible, restrained, authoritative"),
    ("Chinese (Mandarin)_News_Anchor", "Female news voice: clear, formal, stable"),
    ("Chinese (Mandarin)_Unrestrained_Young_Man", "Young male voice: outgoing, vivid, energetic"),
    ("Chinese (Mandarin)_Gentleman", "Gentle male voice: composed, warm, textured"),
    ("Chinese (Mandarin)_Male_Announcer", "Male announcer: formal, steady, documentary style"),
    ("Chinese (Mandarin)_Southern_Young_Man", "Young male voice: relaxed, friendly, everyday"),
    ("Chinese (Mandarin)_Gentle_Youth", "Gentle young voice: natural and restrained"),
    ("Chinese (Mandarin)_Radio_Host", "Male radio host: conversational with a clear rhythm"),
    ("Chinese (Mandarin)_Lyrical_Voice", "Lyrical male voice: flowing, nuanced storytelling"),
    ("Chinese (Mandarin)_Straightforward_Boy", "Youthful male voice: direct, lively, bright"),
    (
        "Chinese (Mandarin)_Crisp_Girl",
        "Clear young female voice: bright, friendly, energetic, with a relaxed natural pitch",
    ),
    (
        "Chinese (Mandarin)_ExplorativeGirl",
        "Curious female voice: vivid and conversational without exaggerated sweetness or baby talk",
    ),
)
MINIMAX_ENGLISH_NARRATION_VOICE_OPTIONS: tuple[tuple[str, str], ...] = (
    (
        "English_radiant_girl",
        "Radiant female voice: bright, friendly, energetic, and conversational without a childlike pitch",
    ),
    (
        "English_LovelyGirl",
        "Warm female voice: approachable, gentle, and naturally engaging without exaggerated cuteness",
    ),
    (
        "English_Soft-spokenGirl",
        "Soft-spoken female voice: calm, clear, relaxed, and intimate without breathy affectation",
    ),
    (
        "English_PlayfulGirl",
        "Lively female voice: light and conversational, playful without a cartoonish or childlike delivery",
    ),
    (
        "English_WhimsicalGirl",
        "Expressive female voice: bright, imaginative, and lightly playful while retaining a natural register",
    ),
    (
        "English_Kind-heartedGirl",
        "Warm female voice: approachable, sincere, balanced, and natural",
    ),
)
MINIMAX_NARRATION_EMOTIONS = (
    "neutral",
    "happy",
    "sad",
    "angry",
    "fearful",
    "disgusted",
    "surprised",
    "calm",
    "fluent",
)
MINIMAX_NARRATION_SPEED_RANGE = (0.92, 1.12)
MINIMAX_NARRATION_VOLUME_RANGE = (0.8, 1.3)
MINIMAX_NARRATION_PITCH_RANGE = (-2, 2)
SECTION_TRANSITION_CARDS_POLICY_VERSION = (
    "sol-render-time-semantic-section-transition-cards-v9-grounded-anchor-contraction"
)
BACKGROUND_MUSIC_POLICY_VERSION = "sol-render-time-youtube-background-music-v1"

_MINIMAX_NARRATION_DELIVERY_PROMPT = """You are the voice director for one completed,
immutable narration. Return only the requested strict JSON. Read the complete narration together
with the user's requested style and choose one coherent whole-program delivery for MiniMax TTS.

Choose voice_id only from voice_options. Match the narration's subject, audience, emotional arc,
and platform style rather than mechanically choosing a formal announcer. For energetic travel,
lifestyle, entertainment, or short-form narration, prefer a voice with immediacy and forward
motion. For serious analysis, history, or sensitive material, prefer credibility and restraint.
Gender is an editorial voice characteristic, not something to infer about the user.

When the script supports it, apply a mild preference for a clear, warm, naturally youthful female
voice with an easy conversational rhythm. Do not target a specific age or manufacture cuteness.
Treat preferred_natural_voice_ids as useful starting candidates, not mandatory choices and not a
strong override of the script's subject, credibility, or emotional tone. Male, mature, restrained,
or more authoritative options remain valid whenever they fit the complete narration better.

Avoid a deliberately high or squeezed pitch, nasal or whining resonance, baby-talk articulation,
exaggerated sweetness, coyness, cartoonish youthfulness, and breathy affectation. Use natural vocal
placement and intelligible phrasing. Do not raise pitch merely to signal youth or femininity: zero
is the normal starting point, +/-1 should have a script-specific reason, and the range extremes
should be rare. Prefer neutral or fluent emotion for most narration; use happy only when the whole
script genuinely benefits from it. Speed and volume should remain comfortable and conversational,
not promotional.

emotion is a categorical MiniMax control. Use neutral when the voice itself should carry the
delivery and no explicit emotion should be sent. happy should remain audience-ready rather than
salesy; surprised is only for narration whose overall character genuinely supports it. Do not use
sad, angry, fearful, or disgusted merely to manufacture drama. fluent favors smooth continuous
delivery, and calm favors measured delivery.

speed, volume, and pitch must remain inside the supplied production ranges. These are subtle
whole-program controls: do not use extreme values to compensate for a poor voice choice. The
pipeline may make a bounded native speed correction to meet the immutable target duration. Do not
rewrite, quote, annotate, or add performance tags to the narration. rationale is a short audit
explanation of why the selected settings fit this exact script."""

_SECTION_TRANSITION_CARDS_PROMPT = """You are the title-card editor for a completed,
immutable video narration and immutable visual-beat plan. Return only the requested strict JSON.
Identify genuine semantic section changes in the ordered narration, then decide what should be
displayed when the incoming subject actually begins on the existing visual timeline.

This is a detachable render treatment. Do not rewrite narration, alter beat boundaries, request
footage, or propose timeline changes. Evaluate every beat, including the first beat, and decide
from the actual editorial structure rather than mechanically including or excluding the opening.
If the opening is a general introduction before the first named section, omit a card there and add
one when that first real section begins. If the video begins directly with its first meaningful
subject, destination, ranked item, era, argument, or narrative movement, you may place its title on
the first positively grounded visual beat. Do not mark ordinary sentence-to-sentence continuation.
In a list such as five destinations, title every destination that is actually introduced on screen,
including the first destination when there is no separate untitled introduction before it.

incoming_beat_id must be one of the supplied eligible beat IDs and cards must follow narration
order. incoming_visual_beat_id must belong to incoming_beat_id. Choose the first visual beat whose
own text, entities, and visual requirements actually introduce and support the card title. Never
bind a card to the beginning of a parent beat when its opening visual beats still belong to the
previous subject. If no clean visual boundary supports a title, omit that card rather than showing
it early. title_anchor is the deterministic narration-timing anchor: it must be a short exact
subject phrase that appears verbatim in the selected visual beat's own narration text. The renderer
will start the card when that exact phrase is spoken, not at the start of a longer visual beat.
The visible title may naturally paraphrase, abbreviate, or typographically restyle that subject; it
does not need to contain title_anchor verbatim, but it must still name the same incoming subject.
Entities, requirements, preferred scenes, and negative constraints cannot substitute for the
verbatim spoken anchor. Prefer the shortest distinctive subject phrase; never expand title_anchor
into a whole sentence merely to influence timing.

eyebrow is a very short orienting label such as the local-language equivalent of 'Next stop',
'Chapter', or 'No. 3', and may be empty when a cleaner treatment is stronger. title is the
unmistakable name of the incoming subject. subtitle is one short, useful framing phrase and may be
empty when it adds no value. All visible wording must use the requested output language, remain
grounded in the accepted narration/story, and avoid new factual claims. Keep the set sparse and
editorially useful.

You are also the visual director for every selected card. Do not choose a named local template:
there is none. For each transition, use design to express a complete, premium art direction that
fits this exact film, subject, requested style, and moment. creative_direction is your concise
visual concept; the remaining design values are direct renderer controls, not suggestions. You may
make different choices for different cards while maintaining a deliberate whole-film visual
language. Decide the composition, palette, contrast, typographic scale and spacing, line accent,
screen position, duration, and restrained entrance motion yourself. Sophistication should come
from intentional hierarchy, confident negative space, controlled contrast, and motion that feels
integrated with the footage rather than from generic spectacle. Avoid automatically defaulting to
centered white-and-gold tourist graphics, but use any palette or composition when it genuinely fits.
The renderer_numeric_limits object in the user payload gives the exact renderer and safe-display
boundaries. Check every numeric design value against those explicit limits before returning. Explore
freely inside them. Keep text readable over the existing footage and keep fade_in_seconds and
fade_out_seconds proportionate to duration_seconds. rationale is audit-only and is not rendered."""

_BACKGROUND_MUSIC_DIRECTION_PROMPT = """You are the music supervisor for a completed,
immutable narrated video. Return only strict JSON. Choose one coherent instrumental background
music direction from the full narration, story structure, requested style, and visual-beat
descriptions. Do not rewrite narration or change editing. The music must contain no lyrics,
spoken words, or prominent vocal samples and must leave speech intelligible.

Provide focused YouTube search queries likely to find a standalone instrumental track rather than
a playlist, compilation, livestream, performance, tutorial, or music video. creative_direction and
tonal_palette describe genre, instruments, texture, mood, and motion precisely enough for candidate
selection. Choose tempo and energy that support the editorial arc without overpowering it.

gain_db is the music level after loudness normalization and must remain inside the supplied range.
ducking_strength controls additional automatic attenuation while narration is present. Use stronger
ducking for dense or serious narration and lighter ducking only for spacious, energetic work.
Fades must be subtle. rationale is audit-only."""

_BACKGROUND_MUSIC_QUERY_REVISION_PROMPT = """You are repairing YouTube search terms for
instrumental background music after every scheduled search retry failed. Return only strict JSON.
Use the music direction and the per-query browser errors to write new, independent searches.
Keep each query short (roughly 4 to 10 useful words), include instrumental, and preserve the
intended mood. Do not repeat a failed query. Avoid quotes, minus/exclusion operators, playlists,
URLs, and prose. A page timeout does not prove that no matching music exists. Do not change the
approved music direction, narration, edit, or mix settings."""

_BACKGROUND_MUSIC_CANDIDATE_PROMPT = """You are selecting YouTube audio for the supplied,
already-approved music direction. Return only strict JSON. Rank up to three candidates using title,
channel, duration, description, and matched-query metadata. Prefer an instrumental track long enough
for the video, from a credible music channel, with an explicit mood/genre match. Reject likely vocals,
lyrics, live performances, compilations, playlists, tutorials, reaction videos, and unrelated popular
results. Search metadata is not proof of a license; the user separately owns responsibility for reuse
rights. Return only video IDs from the supplied candidate list, ordered best first."""

_FOLEY_PLAN_PROMPT = """You are a sparse Foley spotter for a completed, immutable video edit.
Return only the requested strict JSON. Read the final selected shot descriptions, visible actions,
entities, narration, and exact final timeline ranges. Add Foley only when an action or physical
process is visually clear enough that a restrained sound will help. Most shots should remain
without Foley; never fill every shot merely because an event is allowed.

Do not change narration, subtitles, shots, shot order, timing, background music, or music cut
alignment. Each event must stay inside its supplied clip timeline range. A clip may have at most
one continuous event and one transient event. continuous is for an actually visible sustained
process such as a turning bicycle chain and rolling tires, flowing water, or persistent wind-driven
motion. transient is for a short impact such as a door close, foot landing, or clearly visible bell
ring. Do not infer off-screen action from narration alone.

Use visible_action only when the image directly supports the sound. A tasteful transient may use
editorial_accent, but label it honestly: for example, a bicycle bell without a visible ringing
gesture is editorial_accent, never synchronized production sound. continuous events may not use
editorial_accent.
Prompts must describe one clean sound-effect layer and explicitly include both 'no speech' (or
'no voice') and 'no music'. Keep continuous and transient sounds in separate events so they are
generated as separate files. The prompt field is input to an English-only audio model, so write
every prompt in concise ASCII English regardless of the video's narration language. Name one
dominant physical source, its material and motion, camera/listener distance, and the immediate
acoustic space. Avoid packing unrelated sounds into one prompt.

Use the narrowest interval that is genuinely supported by the shot description. A continuous
event may span the selected clip only when the visible process plausibly persists throughout it.
Create a transient only when the supplied evidence localizes a discrete impact within the final
clip; when its exact moment cannot be grounded, omit it instead of guessing a timestamp.
confidence reflects visual and timing support, not whether the idea is fun.
rationale is audit-only."""

_SLOW_MOTION_PLAN_PROMPT = """You are selecting sparse slow-motion treatments for a
completed, immutable video edit. Return only the requested strict JSON. This is a final-render
content/effect matching task: choose only clips whose supplied VLM evidence names a clear,
dominant physical action that benefits from additional inspection or emphasis. The strongest use
case is instructional explanation of fast, legible actions such as a basketball crossover,
screen, pass, shot release, block, landing, or similarly precise movement in another domain.

Do not rewrite narration, move cuts, change shot identity or order, request footage, or select a
clip merely because the narration mentions an action. action_label must exactly copy one action
from that clip's supplied actions array. Static views, talking heads, maps, establishing shots,
subtle gestures, camera motion without meaningful subject motion, and uncertain action evidence
should remain at normal speed. Most clips should remain unchanged, and returning no events is
valid. Respect maximum_events and never select the same clip twice.

The renderer keeps every chosen clip's output duration fixed and applies slow motion across that
single clip by using a centered subrange of its already-approved source interval. Therefore choose
only self-contained action shots whose essential action is likely central and remains intelligible
without their outer lead-in and tail frames. Use 0.75 for mild explanatory emphasis, 0.666667 for
clear fast action, and 0.5 only for exceptionally fast motion where individual mechanics would
otherwise be hard to see. Prefer instructional_detail over spectacle when narration is explaining
technique. confidence measures both visual evidence and editorial usefulness. rationale is
audit-only."""

PLANNING_TRANSCRIPT_SEGMENT_LIMIT = 40
PLANNING_TOTAL_TRANSCRIPT_SEGMENT_LIMIT = 160
LOCKED_BEAT_PLANNING_CHUNK_SIZE = 6
ADAPTIVE_BEAT_TARGET_EFFECTIVE_CHARACTERS = 33
# The 33-character value is an editorial pacing target, not an exact physical
# clip boundary. TTS timing and multi-shot assignment happen later; this wider
# value marks a pacing outlier for audit/feedback but must not reject a plan.
ADAPTIVE_BEAT_PACING_OUTLIER_EFFECTIVE_CHARACTERS = 42
LOCKED_BEAT_LONG_FORM_THRESHOLD = 12
LOCKED_BEAT_TRANSCRIPT_SEGMENTS_PER_SOURCE = 1
LOCKED_BEAT_TRANSCRIPT_CHARACTER_LIMIT = 800
SOURCE_ANALYSIS_BUDGET_POLICY_VERSION = "bounded-source-analysis-authority-v1"
SOURCE_ANALYSIS_MIN_SHOTS = 24
SOURCE_ANALYSIS_MAX_SHOTS = 240
ADAPTIVE_SCRIPT_REVISION_MAX_ATTEMPTS = 3
ADAPTIVE_REVISION_FAILURE_CONSTRAINT_LIMIT = 12
ADAPTIVE_REVISION_FAILURE_SUMMARY_VERSION = (
    "bounded-adaptive-revision-failure-constraints-v1"
)
ADAPTIVE_PROGRESS_SCHEMA_VERSION = "2.0.0"
ADAPTIVE_PROGRESS_RESUME_IDENTITY_VERSION = (
    "adaptive-progress-resume-identity-v2-narration-authority"
)
ADAPTIVE_COHERENCE_REPAIR_MAX_ATTEMPTS = 2
INITIAL_DRAFT_SPOKEN_STYLE_MAX_ATTEMPTS = 4
INITIAL_DRAFT_PUNCTUATION_REPAIR_ISSUE_CODES = frozenset(
    {
        "spoken_beat_too_long",
        "spoken_comma_chain",
        "spoken_terminal_punctuation_coverage_low",
    }
)
_PUNCTUATION_REPAIR_PAUSE_STRENGTH = {
    ",": 1,
    "，": 1,
    "、": 1,
    ";": 2,
    "；": 2,
    ".": 3,
    "。": 3,
    "?": 3,
    "？": 3,
    "!": 3,
    "！": 3,
    "…": 3,
}


def _planning_checkpoint_input_fingerprint(
    backend: OpenAICompatibleStructuredBackend,
    *,
    task: str,
    payload: Mapping[str, Any],
) -> str:
    """Bind resumable planning work to every output-affecting contract.

    Planning checkpoints live longer than one backend process.  A model name alone
    cannot distinguish endpoints, API modes, inference settings, failover routes,
    or credentials, and prompt-local versions do not invalidate checkpoints when
    the planner-wide or spoken-style acceptance contract changes.
    """

    return fingerprint(
        {
            "planner_version": AUTONOMOUS_PLANNER_VERSION,
            "spoken_style_policy_version": SPOKEN_STYLE_POLICY_VERSION,
            "task": task,
            "structured_backend": structured_backend_cache_identity(backend),
            "payload": dict(payload),
        }
    )


def adaptive_progress_attempt_input_fingerprint(
    resume_identity: Mapping[str, Any],
    *,
    attempt: int,
    critic_feedback: Sequence[str],
) -> str:
    """Bind an outer planning attempt and its feedback to one resume identity."""

    return fingerprint(
        {
            "resume_identity_fingerprint": str(
                resume_identity.get("fingerprint") or ""
            ),
            "attempt": int(attempt),
            "critic_feedback": [str(value) for value in critic_feedback],
        }
    )


def _updated_adaptive_revision_failure_summary(
    previous: Mapping[str, Any],
    *,
    revision_try: int,
    local_validation: Mapping[str, Any],
    local_revision_contract: Mapping[str, Any],
    validation_error: BaseException | None = None,
) -> dict[str, Any]:
    """Retain bounded structured regression guards across local revision tries.

    ``validation_feedback`` deliberately remains the detailed diagnosis of only
    the latest rejected candidate.  This companion summary carries stable codes
    and scalar thresholds from earlier candidates, without copying error prose,
    beat text, or unbounded evidence lists back into every subsequent prompt.
    """

    existing = [
        dict(value)
        for value in previous.get("constraints", ())
        if isinstance(value, Mapping) and str(value.get("code") or "").strip()
    ]
    by_code = {str(value["code"]): value for value in existing}
    for constraint in _adaptive_revision_failure_constraints(
        local_validation,
        local_revision_contract=local_revision_contract,
        validation_error=validation_error,
    ):
        code = str(constraint["code"])
        current = by_code.get(code)
        if current is None:
            current = {
                "code": code,
                "first_revision_try": int(revision_try),
                "last_revision_try": int(revision_try),
                "occurrences": 1,
                "latest_observed": dict(constraint["latest_observed"]),
                "required": dict(constraint["required"]),
            }
            existing.append(current)
            by_code[code] = current
            continue
        current["last_revision_try"] = int(revision_try)
        current["occurrences"] = int(current.get("occurrences") or 0) + 1
        current["latest_observed"] = dict(constraint["latest_observed"])
        current["required"] = dict(constraint["required"])

    omitted_before = int(previous.get("omitted_constraint_count") or 0)
    if len(existing) > ADAPTIVE_REVISION_FAILURE_CONSTRAINT_LIMIT:
        ranked = sorted(
            existing,
            key=lambda value: (
                -int(value.get("last_revision_try") or 0),
                -int(value.get("occurrences") or 0),
                str(value.get("code") or ""),
            ),
        )
        retained = ranked[:ADAPTIVE_REVISION_FAILURE_CONSTRAINT_LIMIT]
        omitted_before += len(existing) - len(retained)
        existing = sorted(
            retained,
            key=lambda value: (
                int(value.get("first_revision_try") or 0),
                str(value.get("code") or ""),
            ),
        )
    return {
        "policy_version": ADAPTIVE_REVISION_FAILURE_SUMMARY_VERSION,
        "maximum_constraints": ADAPTIVE_REVISION_FAILURE_CONSTRAINT_LIMIT,
        "omitted_constraint_count": omitted_before,
        "constraints": existing,
    }


def _adaptive_revision_failure_constraints(
    local_validation: Mapping[str, Any],
    *,
    local_revision_contract: Mapping[str, Any],
    validation_error: BaseException | None = None,
) -> list[dict[str, Any]]:
    constraints: list[dict[str, Any]] = []

    def add(
        code: str,
        *,
        observed: Mapping[str, Any],
        required: Mapping[str, Any],
    ) -> None:
        constraints.append(
            {
                "code": code,
                "latest_observed": dict(observed),
                "required": dict(required),
            }
        )

    missing_anchors = tuple(local_validation.get("missing_anchor_claims") or ())
    if missing_anchors:
        add(
            "missing_protected_anchors",
            observed={"missing_count": len(missing_anchors)},
            required={"missing_count": 0},
        )
    if local_validation.get("anchor_order_preserved") is False:
        add(
            "protected_anchor_order_changed",
            observed={"anchor_order_preserved": False},
            required={"anchor_order_preserved": True},
        )

    beat_count = local_validation.get("beat_count")
    beat_range = tuple(local_validation.get("required_beat_count_range") or ())
    if len(beat_range) == 2 and isinstance(beat_count, (int, float)) and not (
        float(beat_range[0]) <= float(beat_count) <= float(beat_range[1])
    ):
        add(
            "beat_count_outside_range",
            observed={"beat_count": int(beat_count)},
            required={
                "minimum_beat_count": int(beat_range[0]),
                "maximum_beat_count": int(beat_range[1]),
            },
        )

    effective_units = local_validation.get("effective_units")
    unit_range = tuple(local_validation.get("required_effective_unit_range") or ())
    if len(unit_range) == 2 and isinstance(effective_units, (int, float)) and not (
        float(unit_range[0]) <= float(effective_units) <= float(unit_range[1])
    ):
        add(
            "effective_units_outside_range",
            observed={"effective_units": int(effective_units)},
            required={
                "minimum_effective_units": int(unit_range[0]),
                "maximum_effective_units": int(unit_range[1]),
            },
        )

    oversized = tuple(local_validation.get("oversized_beat_ids") or ())
    if oversized:
        add(
            "beat_effective_units_above_maximum",
            observed={"oversized_beat_count": len(oversized)},
            required={
                "maximum_beat_effective_units": int(
                    local_revision_contract.get("maximum_beat_effective_units")
                    or 0
                ),
                "oversized_beat_count": 0,
            },
        )
    leaked_source_ids = tuple(
        local_validation.get("logical_source_id_leaks") or ()
    )
    if leaked_source_ids:
        add(
            "logical_source_id_leak",
            observed={"leaked_source_id_count": len(leaked_source_ids)},
            required={"leaked_source_id_count": 0},
        )

    narrative_audit = local_validation.get("narrative_logic_audit")
    narrative_audit = (
        dict(narrative_audit) if isinstance(narrative_audit, Mapping) else {}
    )
    for issue in local_validation.get("narrative_logic_issues") or ():
        code = _bounded_failure_code(issue)
        observed: dict[str, Any] = {"issue_present": True}
        required: dict[str, Any] = {"issue_present": False}
        if code == "narrative_reasoning_chain_too_weak":
            observed = {
                "reasoning_beat_count": int(
                    narrative_audit.get("reasoning_beat_count") or 0
                )
            }
            required = {
                "minimum_reasoning_beat_count": int(
                    narrative_audit.get("required_reasoning_beat_count") or 0
                )
            }
        elif code == "narrative_ending_lacks_synthesis":
            observed = {"closing_has_synthesis": False}
            required = {"closing_has_synthesis": True}
        elif code == "narrative_opening_lacks_argument":
            observed = {"opening_has_argument": False}
            required = {"opening_has_argument": True}
        elif code == "narrative_description_dominates_reasoning":
            observed = {
                "descriptive_beat_count": int(
                    narrative_audit.get("descriptive_beat_count") or 0
                )
            }
            required = {
                "maximum_descriptive_beat_count": int(
                    narrative_audit.get("maximum_descriptive_beat_count") or 0
                )
            }
        add(code, observed=observed, required=required)

    cadence = local_validation.get("cadence_boundary_enforcement")
    cadence = dict(cadence) if isinstance(cadence, Mapping) else {}
    spoken_audit = cadence.get("after")
    spoken_audit = dict(spoken_audit) if isinstance(spoken_audit, Mapping) else {}
    spoken_metrics = spoken_audit.get("metrics")
    spoken_metrics = (
        dict(spoken_metrics) if isinstance(spoken_metrics, Mapping) else {}
    )
    spoken_thresholds = spoken_audit.get("thresholds")
    spoken_thresholds = (
        dict(spoken_thresholds) if isinstance(spoken_thresholds, Mapping) else {}
    )
    spoken_measurements = {
        "spoken_no_pause_span_too_long": (
            "max_no_pause_effective_units",
            "maximum_no_pause_effective_units",
        ),
        "spoken_beat_too_long": (
            "max_beat_effective_units",
            "maximum_beat_effective_units",
        ),
        "spoken_comma_chain": (
            "max_commas_in_sentence",
            "maximum_commas_per_sentence",
        ),
        "spoken_terminal_punctuation_coverage_low": (
            "terminal_punctuation_coverage",
            "minimum_terminal_punctuation_coverage",
        ),
        "spoken_written_register_density_high": (
            "written_register_density",
            "maximum_written_register_density",
        ),
        "spoken_connector_diversity_low": (
            "connector_dominant_ratio",
            "maximum_dominant_connector_ratio",
        ),
        "spoken_cadence_too_uniform": (
            "near_median_beat_ratio",
            "maximum_near_median_beat_ratio",
        ),
    }
    spoken_zero_counts = {
        "spoken_canned_phrase": "canned_phrase_match_count",
        "spoken_connector_consecutive_repeat": "connector_repeat_run_count",
        "spoken_dangling_connector_at_beat_end": (
            "dangling_connector_beat_count"
        ),
    }
    for issue in local_validation.get("spoken_style_issues") or ():
        code = _bounded_failure_code(issue)
        observed = {"issue_present": True}
        required = {"issue_present": False}
        measurement = spoken_measurements.get(code)
        if measurement is not None:
            metric_name, threshold_name = measurement
            if metric_name in spoken_metrics:
                observed = {metric_name: spoken_metrics[metric_name]}
            if threshold_name in spoken_thresholds:
                required = {threshold_name: spoken_thresholds[threshold_name]}
        elif code in spoken_zero_counts:
            metric_name = spoken_zero_counts[code]
            observed = {metric_name: int(spoken_metrics.get(metric_name) or 0)}
            required = {metric_name: 0}
        add(code, observed=observed, required=required)

    # JSON-schema failures occur before the full local audit can be built.  In
    # particular, minItems/maxItems enforce the beat-count contract.  Preserve
    # that failure as a structured regression guard as well; otherwise a later
    # candidate can fix the count, fail for another reason, and then regress the
    # count once the detailed one-try feedback has moved on.
    if not constraints and validation_error is not None:
        validator = str(getattr(validation_error, "validator", "") or "")
        absolute_path = tuple(
            str(value)
            for value in (getattr(validation_error, "absolute_path", ()) or ())
        )
        invalid_instance = getattr(validation_error, "instance", None)
        if (
            validator in {"minItems", "maxItems"}
            and "beats" in absolute_path
            and isinstance(invalid_instance, (list, tuple))
        ):
            add(
                "beat_count_outside_range",
                observed={"beat_count": len(invalid_instance)},
                required={
                    "minimum_beat_count": int(
                        local_revision_contract.get("minimum_beats") or 0
                    ),
                    "maximum_beat_count": int(
                        local_revision_contract.get("maximum_beats") or 0
                    ),
                },
            )
        elif str(validation_error).startswith("beat IDs must be sequential"):
            add(
                "beat_ids_not_sequential",
                observed={"beat_ids_sequential": False},
                required={"beat_ids_sequential": True},
            )
        else:
            add(
                (
                    "adaptive_revision_schema_validation_failed"
                    if validator
                    else "adaptive_revision_local_validation_failed"
                ),
                observed={"validation_passed": False},
                required={"validation_passed": True},
            )
    return constraints


def _bounded_failure_code(value: Any) -> str:
    raw = str(value or "").partition(":")[0].strip().casefold()
    normalized = re.sub(r"[^a-z0-9_]+", "_", raw).strip("_")
    return normalized[:80] or "adaptive_revision_local_validation_failed"


def _oversized_adaptive_beat_ids(
    beats: Sequence[Mapping[str, Any]],
    *,
    language: str = "zh-CN",
) -> list[str]:
    maximum_units = (
        ADAPTIVE_BEAT_PACING_OUTLIER_EFFECTIVE_CHARACTERS
        if str(language).casefold().startswith("zh")
        else math.floor(8.0 * 2.4)
    )
    return [
        str(value["beat_id"])
        for value in beats
        if effective_spoken_units(str(value["text"]), language) > maximum_units
    ]


def _capacity_patch_required_semantics(
    current_beat: Mapping[str, Any],
    decision: Mapping[str, Any],
) -> tuple[str, str | None, bool]:
    """Resolve the immutable type/support/text contract for one patch row."""

    current_type = str(current_beat.get("type") or "")
    current_support = str(
        current_beat.get("visual_support_requirement") or ""
    )
    action = str(decision.get("action") or "")
    if action == "reclassify_support":
        target_type = resolve_exact_text_contextual_reclassification(
            current_type=current_type,
            current_support=str(
                current_beat.get("visual_support_requirement") or ""
            ),
            target_type=str(decision.get("target_beat_type") or ""),
            preserve_text_exactly=(
                decision.get("preserve_text_exactly") is True
            ),
        )
        validate_exact_text_contextual_semantic_eligibility(
            current_beat,
            resolved_target_type=target_type,
        )
        return target_type, "contextual_support_allowed", True
    return current_type, current_support, False


def _capacity_visual_anchor_rebind_beat_ids(
    canonical_rows: Sequence[Mapping[str, Any]],
    current_rows: Sequence[Mapping[str, Any]],
) -> tuple[str, ...]:
    """Find only capacity-repair beats whose Sol visual contract must be rebound."""

    if len(canonical_rows) != len(current_rows):
        raise ValueError("capacity visual-anchor comparison requires aligned beat rows")
    rebind: list[str] = []
    for canonical, current in zip(canonical_rows, current_rows):
        beat_id = str(canonical.get("beat_id") or "")
        if beat_id != str(current.get("beat_id") or ""):
            raise ValueError("capacity visual-anchor comparison changed beat IDs or order")
        candidate = {
            **current,
            "beat_id": beat_id,
            "text": str(canonical.get("text") or ""),
        }
        try:
            _validate_capacity_patch_visual_anchors(
                candidate,
                context=f"locked capacity repair beat {beat_id}",
            )
        except ValueError:
            rebind.append(beat_id)
            continue
        if str(canonical.get("text") or "") != str(current.get("text") or ""):
            # Even a quote that happens to survive a rewrite no longer carries
            # semantic authority for the new sentence. Sol must bind the whole
            # visual contract again against the immutable revised wording.
            rebind.append(beat_id)
    return tuple(rebind)


def is_machine_checkable_semantic_rebind_decision(
    decision: Mapping[str, Any],
) -> bool:
    """Return whether old-text capacity is invalidated by a bounded rewrite.

    A decision that removes explicitly enumerated unsupported substrings changes
    the claim that retrieval and VLM capacity were measured against.  Treating
    the old zero-capacity result as a hard word bound would prevent the approved
    rewrite from ever running.  Keep this exception deliberately narrow: every
    removal must be a non-empty exact string and all other adaptation goals keep
    the existing capacity/merge fail-closed behavior.
    """

    fragments = decision.get("required_removed_text_fragments")
    return (
        str(decision.get("action") or "")
        in {"adapt_script", "acquire_and_adapt"}
        and str(decision.get("adaptation_goal") or "")
        == "remove_unsupported_detail"
        and isinstance(fragments, (list, tuple))
        and bool(fragments)
        and all(isinstance(value, str) and bool(value) for value in fragments)
    )


def atomic_visual_rebind_feedback_row(
    current_plan: Mapping[str, Any], infeasible: Mapping[str, Any]
) -> Mapping[str, Any]:
    """Expose a child's existing, uniquely anchored contract, not its siblings.

    Only one multi-entity declared span per parent is supported. Its anchors
    must already be authored in the parent contract; nothing is inferred from
    surnames, subtitles, footage, or operator input.
    """
    beat_id = str(infeasible.get("beat_id") or "")
    parents = {str(row.get("beat_id") or ""): row
               for row in current_plan.get("beats", ()) if isinstance(row, Mapping)}
    if beat_id in parents:
        return parents[beat_id]
    visual = next((row for row in current_plan.get("visual_beats", ())
                   if isinstance(row, Mapping) and row.get("beat_id") == beat_id), None)
    if not isinstance(visual, Mapping) or visual.get("visual_only"):
        return {}
    parent = parents.get(str(visual.get("narration_unit_id") or ""), {})
    if parent.get("visual_support_mode") != "single_shot":
        # The executor rejects a second montage on an already split parent.
        # Missing legacy mode cannot provide authority for that operation.
        return {}
    contract = parent.get("atomic_visual_contract", parent.get("visual_requirements", {}))
    child_contract = visual.get("atomic_visual_contract", {})
    spans = contract.get("spoken_spans", ())
    multi = [span for span in spans if len(span.get("required_entities", ())) > 1]
    entities = child_contract.get("required_entities", ())
    parent_entities = contract.get("required_entities", ())
    parent_anchors = contract.get("required_entity_anchors", ())
    if (len(multi) != 1 or list(multi[0].get("required_entities", ())) != list(entities)
            or len(parent_entities) != len(parent_anchors)
            or child_contract.get("required_actions")
            or visual.get("visual_support_requirement") != "contextual_support_allowed"
            or parent.get("visual_support_requirement") != "contextual_support_allowed"):
        return {}
    anchor_by_entity = dict(zip(parent_entities, parent_anchors))
    if any(entity not in anchor_by_entity for entity in entities):
        return {}
    text = str(visual.get("text") or "")
    span = visual.get("shared_narration_span", {})
    try:
        if str(parent.get("text") or "")[int(span["child_start"]):int(span["child_end"])] != text:
            return {}
    except (KeyError, TypeError, ValueError):
        return {}
    return {**visual,
            "allowed_source_ids": list(infeasible.get("allowed_source_ids", ())),
            "atomic_visual_contract": {**child_contract,
                "required_entity_anchors": [anchor_by_entity[entity] for entity in entities]}}


def is_machine_checkable_atomic_visual_rebind_decision(
    decision: Mapping[str, Any], current_beat: Mapping[str, Any]
) -> bool:
    """Recognize a model-authorized multi-entity visual split.

    The old single-shot capacity cannot bound a revised atomic montage.  Only
    the existing route and uniquely anchored, independently named obligations
    qualify; the rebuilt visual plan and VLM/assignment gates still decide
    whether the split actually works.
    """

    # Accepted NarrativeBeats keep verbatim anchors in the atomic contract.
    # The compact Story Plan projection deliberately omits those anchors.
    requirements = current_beat.get("atomic_visual_contract")
    if requirements is None:
        requirements = current_beat.get("visual_requirements")
    if not isinstance(requirements, Mapping):
        return False
    entities = requirements.get("required_entities")
    anchors = requirements.get("required_entity_anchors")
    if not isinstance(entities, (list, tuple)) or not isinstance(anchors, (list, tuple)):
        return False
    text = str(current_beat.get("text") or "")
    current_route = {str(value) for value in current_beat.get("allowed_source_ids", ())}
    target_route = {str(value) for value in decision.get("target_source_ids", ())}
    from auto_video.shot_intelligence.visual_decomposition import (
        _declared_span_has_separate_entity_clauses,
    )

    return (
        str(decision.get("action") or "") in {"adapt_script", "acquire_and_adapt"}
        and str(decision.get("adaptation_goal") or "") == "atomic_montage"
        and current_beat.get("visual_support_requirement") == "contextual_support_allowed"
        and current_beat.get("visual_support_mode") != "montage_sequence"
        and not decision.get("accepted_qualified_shot_ids")
        and len(entities) >= 2
        and all(isinstance(value, str) and bool(value) for value in entities)
        and len(anchors) == len(entities)
        and len({str(value).casefold() for value in entities}) == len(entities)
        and len({str(value) for value in anchors}) == len(anchors)
        and all(isinstance(value, str) and bool(value) and text.count(value) == 1 for value in anchors)
        # Apply the executor's complete-clause rule before advertising this
        # visual-only operation to the material API. Unique names inside one
        # relational claim are not separate obligations; their existing prose
        # must go through an authorized writer repair or new verified footage.
        and _declared_span_has_separate_entity_clauses(
            text, entities, dict(zip(entities, anchors))
        )
        and bool(current_route)
        and target_route == current_route
    )


def _validate_atomic_montage_anchor_preservation(
    original_beat: Mapping[str, Any],
    revised_beat: Mapping[str, Any],
) -> None:
    """Keep each accepted visual obligation while its narration is split."""

    original = original_beat.get("atomic_visual_contract")
    if original is None:
        original = original_beat.get("visual_requirements")
    revised = revised_beat.get("visual_requirements")
    if not isinstance(original, Mapping) or not isinstance(revised, Mapping):
        raise ValueError("atomic montage visual contract is missing")
    original_text = str(original_beat.get("text") or "")
    text = str(revised_beat.get("text") or "")
    positions: list[tuple[int, int]] = []
    for values_key, anchors_key in (
        ("required_entities", "required_entity_anchors"),
        ("required_actions", "required_action_anchors"),
    ):
        original_pairs = list(zip(
            original.get(values_key, ()), original.get(anchors_key, ())
        ))
        if len(original_pairs) != len(original.get(values_key, ())):
            raise ValueError("atomic montage original visual anchors are incomplete")
        revised_pairs = list(zip(
            revised.get(values_key, ()), revised.get(anchors_key, ())
        ))
        for value, anchor in original_pairs:
            if (value, anchor) not in revised_pairs or text.count(str(anchor)) != 1:
                raise ValueError(
                    "atomic montage changed an accepted visual anchor: "
                    + str(anchor)
                )
            if original_text.count(str(anchor)) != 1:
                raise ValueError("atomic montage original visual anchor is ambiguous")
            positions.append((original_text.index(str(anchor)), text.index(str(anchor))))
    if [new for _, new in sorted(positions)] != sorted(
        new for _, new in positions
    ):
        raise ValueError("atomic montage reordered accepted visual anchors")


def _audited_atomic_rows_by_id(
    current_rows: Sequence[Mapping[str, Any]],
    audited_contracts: Any,
) -> dict[str, dict[str, Any]]:
    """Bind visual anchors for repair checks without changing Story Plan rows."""

    ids = [str(row.get("beat_id") or "") for row in current_rows]
    if audited_contracts is not None and (
        not isinstance(audited_contracts, Mapping)
        or set(audited_contracts) != set(ids)
        or any(not isinstance(value, Mapping)
               for value in audited_contracts.values())
    ):
        raise ValueError(
            "locked capacity repair audited visual contracts do not "
            "match the current narration plan"
        )
    return {
        beat_id: (
            {
                **row,
                "atomic_visual_contract": dict(audited_contracts[beat_id]),
            }
            if audited_contracts is not None
            else dict(row)
        )
        for beat_id, row in zip(ids, current_rows)
    }


def _semantic_rebind_capacity_unit_bounds(
    decision: Mapping[str, Any],
    *,
    current_units: int,
) -> tuple[int, int] | None:
    """Give a non-growing provisional bound when old-claim capacity is stale."""

    if (
        not is_machine_checkable_semantic_rebind_decision(decision)
        or current_units < MIN_READABLE_CAPACITY_PATCH_UNITS
    ):
        return None
    return (
        MIN_READABLE_CAPACITY_PATCH_UNITS,
        min(ADAPTIVE_BEAT_TARGET_EFFECTIVE_CHARACTERS, current_units),
    )


def _repair_adaptive_cadence_boundaries(
    beats: Sequence[Mapping[str, Any]],
    *,
    language: str,
    reference_beats: Sequence[Mapping[str, Any]] | None,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Leave cadence diagnostics advisory without moving a beat boundary.

    Historical policy treated uniform beat lengths as an acceptance failure and
    moved punctuation boundaries solely to satisfy that ratio.  Cadence is now
    an editorial diagnostic, so it cannot authorize even a byte-preserving
    structural edit.  The compatibility hook remains to expose a stable audit
    record to existing checkpoints.
    """

    normalized = [dict(value) for value in beats]
    before_rows = tuple(
        (str(value["beat_id"]), str(value["text"])) for value in normalized
    )
    before = audit_spoken_style(before_rows, language=language)
    before_codes = tuple(str(value) for value in before.get("issue_codes", ()))
    audit: dict[str, Any] = {
        "mode": "not_applied",
        "applied": False,
        "reason": "not_initial_chinese_cadence_only_near_miss",
        "before": before,
        "after": before,
        "boundary_move": None,
        "content_byte_identical": True,
        "beat_identity_preserved": True,
        "effective_units_preserved": True,
        "quality_gate_relaxed": False,
    }
    if "spoken_cadence_too_uniform" in tuple(
        str(value) for value in before.get("advisory_issue_codes", ())
    ):
        audit["mode"] = "advisory_metrics_only"
        audit["reason"] = (
            "cadence_diagnostics_do_not_authorize_boundary_changes"
        )
        return normalized, audit
    if (
        len(normalized) < 2
        or reference_beats is not None
        or not str(language).casefold().startswith("zh")
        or before_codes != ("spoken_cadence_too_uniform",)
    ):
        return normalized, audit

    metrics = dict(before.get("metrics") or {})
    thresholds = dict(before.get("thresholds") or {})
    beat_count = int(metrics.get("nonempty_beat_count") or 0)
    near_count = int(metrics.get("near_median_beat_count") or 0)
    maximum_ratio = float(
        thresholds.get("maximum_near_median_beat_ratio") or 0.0
    )
    maximum_near_count = math.floor(maximum_ratio * beat_count + 1e-9)
    excess_near_beats = near_count - maximum_near_count
    # One boundary affects only its two adjacent beats.  Larger deficits need
    # authorial revision instead of a sequence of increasingly opaque moves.
    if excess_near_beats < 1 or excess_near_beats > 2:
        audit["reason"] = "cadence_deficit_exceeds_single_boundary_authority"
        audit["excess_near_median_beats"] = excess_near_beats
        return normalized, audit

    original_content = "".join(text for _, text in before_rows)
    original_ids = tuple(beat_id for beat_id, _ in before_rows)
    original_units = sum(
        effective_spoken_units(text, language) for _, text in before_rows
    )
    punctuation = frozenset("，,；;：:。.!！?？…")
    trailing_closers = frozenset("\"'”’」』）》】)]")
    candidates: list[
        tuple[tuple[int, int, float, int], list[dict[str, Any]], dict[str, Any]]
    ] = []
    for left_index in range(len(normalized) - 1):
        left_text = str(normalized[left_index]["text"])
        right_text = str(normalized[left_index + 1]["text"])
        combined = left_text + right_text
        original_boundary = len(left_text)
        boundary_positions: set[int] = set()
        for character_index, character in enumerate(combined):
            if character not in punctuation:
                continue
            if (
                character == "."
                and character_index > 0
                and character_index + 1 < len(combined)
                and combined[character_index - 1].isdigit()
                and combined[character_index + 1].isdigit()
            ):
                continue
            boundary = character_index + 1
            while (
                boundary < len(combined)
                and combined[boundary] in trailing_closers
            ):
                boundary += 1
            boundary_positions.add(boundary)
        for boundary in sorted(boundary_positions):
            if boundary == original_boundary:
                continue
            revised_left = combined[:boundary]
            revised_right = combined[boundary:]
            if not (
                any(character.isalnum() for character in revised_left)
                and any(character.isalnum() for character in revised_right)
            ):
                continue
            candidate = [dict(value) for value in normalized]
            candidate[left_index]["text"] = revised_left
            candidate[left_index + 1]["text"] = revised_right
            candidate_rows = tuple(
                (str(value["beat_id"]), str(value["text"]))
                for value in candidate
            )
            candidate_content = "".join(text for _, text in candidate_rows)
            candidate_ids = tuple(beat_id for beat_id, _ in candidate_rows)
            candidate_units = sum(
                effective_spoken_units(text, language)
                for _, text in candidate_rows
            )
            if (
                candidate_content != original_content
                or candidate_ids != original_ids
                or candidate_units != original_units
            ):
                continue
            after = audit_spoken_style(candidate_rows, language=language)
            if not bool(after.get("gate_passed")):
                continue
            transferred_text = (
                combined[boundary:original_boundary]
                if boundary < original_boundary
                else combined[original_boundary:boundary]
            )
            transferred_units = effective_spoken_units(
                transferred_text, language
            )
            after_ratio = float(
                dict(after.get("metrics") or {}).get("near_median_beat_ratio")
                or 0.0
            )
            # Every retained candidate already passes the full gate.  Prefer
            # the least editorial movement, then the larger cadence margin.
            score = (
                transferred_units,
                abs(boundary - original_boundary),
                after_ratio,
                left_index,
            )
            candidates.append(
                (
                    score,
                    candidate,
                    {
                        "mode": "deterministic_single_boundary_rebalance",
                        "applied": True,
                        "reason": "cadence_only_near_miss_passed_full_spoken_gate",
                        "before": before,
                        "after": after,
                        "boundary_move": {
                            "left_beat_id": original_ids[left_index],
                            "right_beat_id": original_ids[left_index + 1],
                            "direction": (
                                "left_to_right"
                                if boundary < original_boundary
                                else "right_to_left"
                            ),
                            "transferred_effective_units": transferred_units,
                            "original_character_offset": original_boundary,
                            "revised_character_offset": boundary,
                        },
                        "content_byte_identical": True,
                        "beat_identity_preserved": True,
                        "effective_units_preserved": True,
                        "quality_gate_relaxed": False,
                    },
                )
            )
    if not candidates:
        audit["reason"] = "no_single_boundary_move_passed_full_spoken_gate"
        audit["excess_near_median_beats"] = excess_near_beats
        return normalized, audit
    _, repaired, repair_audit = min(candidates, key=lambda value: value[0])
    return repaired, repair_audit


def _repair_final_adaptive_narrative_logic(
    beats: Sequence[Mapping[str, Any]],
    *,
    language: str,
    attempt: int,
    reference_beats: Sequence[Mapping[str, Any]] | None,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Report lexical narrative metrics without mutating accepted prose.

    Connector counts and lexical opening/closing heuristics are advisory.  A
    deterministic prefix such as ``最终，`` made otherwise natural scripts sound
    templated, so this compatibility hook now records the audit and leaves every
    beat byte-for-byte unchanged.
    """

    normalized = [dict(value) for value in beats]
    before = audit_narrative_logic(
        tuple((str(value["beat_id"]), str(value["text"])) for value in normalized),
        language=language,
    )
    return normalized, {
        "mode": "advisory_metrics_only",
        "applied": False,
        "reason": "lexical_narrative_metrics_do_not_authorize_text_changes",
        "before": before,
        "after": before,
        "beat_id": None,
        "outer_attempt": attempt,
        "reference_beats_present": reference_beats is not None,
    }


@runtime_checkable
class AutonomousPlanningProvider(Protocol):
    name: str
    mode: str

    def identity(self) -> Mapping[str, Any]: ...

    def generate(
        self,
        request: AutonomousEditRequest,
        evidence: Sequence[SourceEvidencePack],
        *,
        attempt: int,
        critic_feedback: Sequence[str],
        overrides: Mapping[str, Any],
        effective_required_source_ids: Sequence[str] | None = None,
    ) -> Mapping[str, Any]: ...

    def select_background_music_direction(
        self,
        *,
        instruction: str,
        language: str,
        style: str,
        target_duration: float,
        script: str,
        story_plan: Mapping[str, Any],
        beats: Sequence[Mapping[str, Any]],
        visual_beats: Sequence[Mapping[str, Any]],
    ) -> Mapping[str, Any]:
        schema = background_music_direction_response_schema()
        payload = {
            "policy_version": BACKGROUND_MUSIC_POLICY_VERSION,
            "instruction": instruction.strip(),
            "language": language.strip(),
            "style": style.strip(),
            "target_duration": float(target_duration),
            "narration": script.strip(),
            "story": {
                key: story_plan.get(key)
                for key in ("title", "thesis", "chapters")
            },
            "ordered_narration_beats": [
                {
                    "beat_id": str(value.get("beat_id") or ""),
                    "text": str(value.get("text") or ""),
                    "type": str(value.get("type") or ""),
                }
                for value in beats
            ],
            "ordered_visual_beats": [
                {
                    "visual_beat_id": str(value.get("beat_id") or ""),
                    "text": str(value.get("text") or ""),
                    "visual_requirements": dict(
                        value.get("visual_requirements") or {}
                    ),
                }
                for value in visual_beats
            ],
            "mixing_limits": {
                "gain_db": [-30.0, -14.0],
                "ducking_strength": [0.3, 0.85],
                "fade_in_seconds": [0.5, 5.0],
                "fade_out_seconds": [1.0, 6.0],
            },
        }
        feedback: list[str] = []
        previous: dict[str, Any] | None = None
        for attempt in range(1, 4):
            result = dict(
                self.backend.infer_json(
                    task="autonomous_render_background_music_direction",
                    system_prompt=_BACKGROUND_MUSIC_DIRECTION_PROMPT,
                    user_payload={
                        **payload,
                        "attempt": attempt,
                        "validation_feedback": feedback,
                        "previous_rejected_direction": previous,
                    },
                    response_schema=_provider_compatible_schema(schema),
                )
            )
            try:
                Draft202012Validator(schema).validate(result)
                queries = [value.strip() for value in result["search_queries"]]
                if len(set(value.casefold() for value in queries)) != len(queries):
                    raise ValueError("background-music search queries must be unique")
                if not all("instrumental" in value.casefold() for value in queries):
                    raise ValueError(
                        "every background-music query must explicitly request instrumental audio"
                    )
            except (ValidationError, KeyError, TypeError, ValueError) as exc:
                feedback = [f"background_music_direction_validation_failed: {exc}"]
                previous = result
                continue
            return result
        raise ValueError(
            "Astra background-music direction remained invalid after 3 attempts: "
            + feedback[-1]
        )

    def revise_background_music_search_queries(
        self,
        *,
        direction: Mapping[str, Any],
        failed_queries: Sequence[str],
        failure_diagnostics: Sequence[Mapping[str, Any]],
    ) -> Mapping[str, Any]:
        schema = background_music_query_revision_response_schema()
        previous = {str(value).strip().casefold() for value in failed_queries}
        feedback: list[str] = []
        rejected: dict[str, Any] | None = None
        for attempt in range(1, 4):
            result = dict(
                self.backend.infer_json(
                    task="autonomous_render_background_music_query_revision",
                    system_prompt=_BACKGROUND_MUSIC_QUERY_REVISION_PROMPT,
                    user_payload={
                        "policy_version": BACKGROUND_MUSIC_POLICY_VERSION,
                        "direction": dict(direction),
                        "failed_queries": list(failed_queries),
                        "failure_diagnostics": [dict(value) for value in failure_diagnostics],
                        "attempt": attempt,
                        "validation_feedback": feedback,
                        "previous_rejected_revision": rejected,
                    },
                    response_schema=_provider_compatible_schema(schema),
                )
            )
            try:
                Draft202012Validator(schema).validate(result)
                queries = [str(value).strip() for value in result["search_queries"]]
                normalized = [value.casefold() for value in queries]
                if len(set(normalized)) != len(normalized):
                    raise ValueError("revised music queries must be unique")
                if any(value in previous for value in normalized):
                    raise ValueError("revised music queries must differ from failed queries")
                if any("instrumental" not in value for value in normalized):
                    raise ValueError("each revised music query must request instrumental audio")
                if any('"' in value or re.search(r"(^|\s)-\S", value) for value in queries):
                    raise ValueError("revised music queries cannot use quotes or exclusions")
            except (ValidationError, KeyError, TypeError, ValueError) as exc:
                feedback = [f"background_music_query_revision_validation_failed: {exc}"]
                rejected = result
                continue
            result["search_queries"] = queries
            return result
        raise ValueError(
            "Astra background-music query revision remained invalid after 3 attempts: "
            + feedback[-1]
        )

    def rank_background_music_candidates(
        self,
        *,
        direction: Mapping[str, Any],
        candidates: Sequence[Mapping[str, Any]],
    ) -> Mapping[str, Any]:
        candidate_rows = [dict(value) for value in candidates]
        candidate_ids = [str(value.get("video_id") or "") for value in candidate_rows]
        if not candidate_ids or any(not value for value in candidate_ids):
            raise ValueError("background-music ranking requires candidate IDs")
        if len(set(candidate_ids)) != len(candidate_ids):
            raise ValueError("background-music candidates must be unique")
        schema = background_music_candidate_response_schema(candidate_ids)
        feedback: list[str] = []
        previous: dict[str, Any] | None = None
        for attempt in range(1, 4):
            result = dict(
                self.backend.infer_json(
                    task="autonomous_render_background_music_candidate_selection",
                    system_prompt=_BACKGROUND_MUSIC_CANDIDATE_PROMPT,
                    user_payload={
                        "policy_version": BACKGROUND_MUSIC_POLICY_VERSION,
                        "direction": dict(direction),
                        "candidates": candidate_rows,
                        "attempt": attempt,
                        "validation_feedback": feedback,
                        "previous_rejected_selection": previous,
                    },
                    response_schema=_provider_compatible_schema(schema),
                )
            )
            try:
                Draft202012Validator(schema).validate(result)
                selected = [
                    str(value["video_id"])
                    for value in result["ranked_candidates"]
                ]
                if len(selected) != len(set(selected)):
                    raise ValueError("ranked background-music IDs must be unique")
            except (ValidationError, KeyError, TypeError, ValueError) as exc:
                feedback = [f"background_music_candidate_validation_failed: {exc}"]
                previous = result
                continue
            return result
        raise ValueError(
            "Astra background-music candidate selection remained invalid after 3 attempts: "
            + feedback[-1]
        )

    def plan_foley_events(
        self,
        *,
        instruction: str,
        language: str,
        style: str,
        shots: Sequence[Mapping[str, Any]],
    ) -> Mapping[str, Any]:
        shot_rows = [dict(value) for value in shots]
        clip_ids = [str(value.get("clip_id") or "") for value in shot_rows]
        if not clip_ids or any(not value for value in clip_ids):
            raise ValueError("Foley planning requires final clip IDs")
        if len(set(clip_ids)) != len(clip_ids):
            raise ValueError("Foley planning requires unique final clip IDs")
        schema = foley_plan_response_schema(clip_ids)
        payload = {
            "policy_version": FOLEY_POLICY_VERSION,
            "instruction": instruction.strip(),
            "language": language.strip(),
            "style": style.strip(),
            "final_selected_shots": shot_rows,
            "constraints": {
                "maximum_continuous_events_per_clip": 1,
                "maximum_transient_events_per_clip": 1,
                "modify_timeline": False,
                "sparse": True,
            },
        }
        feedback: list[str] = []
        previous: dict[str, Any] | None = None
        for attempt in range(1, 4):
            result = dict(
                self.backend.infer_json(
                    task="autonomous_render_final_shot_foley_plan",
                    system_prompt=_FOLEY_PLAN_PROMPT,
                    user_payload={
                        **payload,
                        "attempt": attempt,
                        "validation_feedback": feedback,
                        "previous_rejected_plan": previous,
                    },
                    response_schema=_provider_compatible_schema(schema),
                )
            )
            try:
                Draft202012Validator(schema).validate(result)
                normalize_foley_events(result, shot_rows)
            except (ValidationError, KeyError, TypeError, ValueError) as exc:
                feedback = [f"foley_plan_validation_failed: {exc}"]
                previous = result
                continue
            return result
        raise ValueError(
            "Astra Foley plan remained invalid after 3 attempts: " + feedback[-1]
        )

    def plan_slow_motion_events(
        self,
        *,
        instruction: str,
        language: str,
        style: str,
        shots: Sequence[Mapping[str, Any]],
        maximum_events: int,
    ) -> Mapping[str, Any]:
        shot_rows = [dict(value) for value in shots]
        clip_ids = [str(value.get("clip_id") or "") for value in shot_rows]
        if not clip_ids or any(not value for value in clip_ids):
            raise ValueError("slow-motion planning requires final clip IDs")
        if len(set(clip_ids)) != len(clip_ids):
            raise ValueError("slow-motion planning requires unique final clip IDs")
        schema = slow_motion_plan_response_schema(
            clip_ids,
            maximum_events=maximum_events,
        )
        payload = {
            "policy_version": SLOW_MOTION_POLICY_VERSION,
            "instruction": instruction.strip(),
            "language": language.strip(),
            "style": style.strip(),
            "final_selected_shots": shot_rows,
            "constraints": {
                "maximum_events": maximum_events,
                "modify_timeline": False,
                "modify_shot_identity_or_order": False,
                "duration_neutral": True,
                "sparse": True,
            },
        }
        feedback: list[str] = []
        previous: dict[str, Any] | None = None
        for attempt in range(1, 4):
            result = dict(
                self.backend.infer_json(
                    task="autonomous_render_selective_slow_motion_plan",
                    system_prompt=_SLOW_MOTION_PLAN_PROMPT,
                    user_payload={
                        **payload,
                        "attempt": attempt,
                        "validation_feedback": feedback,
                        "previous_rejected_plan": previous,
                    },
                    response_schema=_provider_compatible_schema(schema),
                )
            )
            try:
                Draft202012Validator(schema).validate(result)
                normalize_slow_motion_events(
                    result,
                    shot_rows,
                    maximum_events=maximum_events,
                )
            except (ValidationError, KeyError, TypeError, ValueError) as exc:
                feedback = [f"slow_motion_plan_validation_failed: {exc}"]
                previous = result
                continue
            return result
        raise ValueError(
            "Astra slow-motion plan remained invalid after 3 attempts: "
            + feedback[-1]
        )

    def generate_initial_draft(
        self,
        *,
        instruction: str,
        target_duration: float,
        language: str,
        style: str,
        max_youtube_queries: int,
    ) -> Mapping[str, Any]: ...

    def decide_material_feedback(
        self,
        request: AutonomousEditRequest,
        *,
        round_index: int,
        current_plan: Mapping[str, Any],
        infeasible_beats: Sequence[Mapping[str, Any]],
        source_inventory: Sequence[Mapping[str, Any]],
        prior_rounds: Sequence[Mapping[str, Any]],
        effective_required_source_ids: Sequence[str] | None = None,
        material_acquisition_authorized: bool = False,
    ) -> Mapping[str, Any]: ...

    def decide_source_analysis_budget(
        self,
        request: AutonomousEditRequest,
        *,
        sources: Sequence[Mapping[str, Any]],
        material_context: Mapping[str, Any],
        effective_required_source_ids: Sequence[str] | None = None,
    ) -> Mapping[str, Any]: ...

    def select_narration_delivery(
        self,
        *,
        script: str,
        instruction: str,
        target_duration: float,
        language: str,
        style: str,
        tts_model: str,
        configured_voice: str,
    ) -> Mapping[str, Any]: ...

    def select_section_transition_cards(
        self,
        *,
        instruction: str,
        language: str,
        style: str,
        story_plan: Mapping[str, Any],
        beats: Sequence[Mapping[str, Any]],
        visual_beats: Sequence[Mapping[str, Any]],
        validation_feedback: Sequence[str] = (),
        previous_rejected_plan: Mapping[str, Any] | None = None,
    ) -> Mapping[str, Any]: ...

@runtime_checkable
class NarrationTTSProvider(Protocol):
    name: str
    mode: str

    def identity(self) -> Mapping[str, Any]: ...

    def synthesize(
        self,
        text: str,
        output_path: Path,
        *,
        language: str,
        target_duration: float,
        delivery_direction: Mapping[str, Any] | None = None,
    ) -> Mapping[str, Any]: ...


@dataclass(frozen=True)
class _AcceptedSourceGapUnchangedRows:
    request_fingerprint: str
    canonical_ids: tuple[str, ...]
    rows: Mapping[str, Mapping[str, Any]]


class StructuredAutonomousPlanningProvider:
    name = "production-structured-autonomous-planner"
    mode = "production"

    def __init__(self, backend: OpenAICompatibleStructuredBackend) -> None:
        if not isinstance(backend, OpenAICompatibleStructuredBackend):
            raise ValueError("production autonomous planner requires structured backend")
        self.backend = backend
        self.narration_authority = StructuredNarrationAuthority(backend)
        self._last_narration_authority_result: dict[str, Any] | None = None
        self._editorial_brief_cache: dict[str, dict[str, Any]] = {}
        self._research_context: dict[str, Any] | None = None
        self._writer_backend: Any = backend

    def set_research_context(self, context: Mapping[str, Any]) -> None:
        """Attach the factual path without modifying the original user instruction."""
        body = {key: value for key, value in context.items() if key != "fingerprint"}
        if context.get("fingerprint") != fingerprint(body):
            raise ValueError("research context fingerprint mismatch")
        if self._research_context is not None and self._research_context != dict(context):
            raise ValueError("research context is frozen for this writing provider")
        self._research_context = dict(context)
        self._writer_backend = ResearchStructuredBackend(self.backend, context)
        self.narration_authority = StructuredNarrationAuthority(self._writer_backend)

    def consume_narration_authority_result(self) -> Mapping[str, Any] | None:
        result = self._last_narration_authority_result
        self._last_narration_authority_result = None
        return dict(result) if result is not None else None

    def identity(self) -> Mapping[str, Any]:
        config = self.backend.config
        return {
            "name": self.name,
            "mode": self.mode,
            "version": AUTONOMOUS_PLANNER_VERSION,
            "model": config.model,
            "api_mode": self.backend.api_mode,
            "credential_present": bool(config.api_key),
            **({"realtime_research_fingerprint": self._research_context["fingerprint"]}
               if self._research_context is not None else {}),
        }

    # Keep the Astra music policy implementation shared with the planning
    # protocol's validated adapter; this render-only feature is intentionally
    # not part of the editorial planning stage.
    def select_background_music_direction(self, **kwargs: Any) -> Mapping[str, Any]:
        return AutonomousPlanningProvider.select_background_music_direction(
            self, **kwargs
        )

    def revise_background_music_search_queries(self, **kwargs: Any) -> Mapping[str, Any]:
        return AutonomousPlanningProvider.revise_background_music_search_queries(
            self, **kwargs
        )

    def rank_background_music_candidates(self, **kwargs: Any) -> Mapping[str, Any]:
        return AutonomousPlanningProvider.rank_background_music_candidates(
            self, **kwargs
        )

    def plan_foley_events(self, **kwargs: Any) -> Mapping[str, Any]:
        return AutonomousPlanningProvider.plan_foley_events(self, **kwargs)

    def plan_slow_motion_events(self, **kwargs: Any) -> Mapping[str, Any]:
        return AutonomousPlanningProvider.plan_slow_motion_events(self, **kwargs)

    def select_narration_delivery(
        self,
        *,
        script: str,
        instruction: str,
        target_duration: float,
        language: str,
        style: str,
        tts_model: str,
        configured_voice: str,
    ) -> Mapping[str, Any]:
        narration = script.strip()
        if not narration:
            raise ValueError("narration delivery selection requires a complete script")
        if target_duration <= 0:
            raise ValueError("narration delivery selection requires positive duration")
        normalized_language = language.casefold()
        if normalized_language.startswith("zh"):
            voice_options = list(MINIMAX_NARRATION_VOICE_OPTIONS)
            preferred_voice_ids = [
                "female-chengshu",
                "Chinese (Mandarin)_Crisp_Girl",
            ]
        elif normalized_language.startswith("en"):
            voice_options = list(MINIMAX_ENGLISH_NARRATION_VOICE_OPTIONS)
            preferred_voice_ids = [
                "English_Kind-heartedGirl",
                "English_Soft-spokenGirl",
                "English_radiant_girl",
            ]
        else:
            voice_options = []
            preferred_voice_ids = []
        known_system_voice_ids = {
            voice_id
            for voice_id, _description in (
                *MINIMAX_NARRATION_VOICE_OPTIONS,
                *MINIMAX_ENGLISH_NARRATION_VOICE_OPTIONS,
            )
        }
        known_voice_ids = {voice_id for voice_id, _description in voice_options}
        fallback_voice = configured_voice.strip()
        if (
            fallback_voice
            and fallback_voice not in known_voice_ids
            and (
                not voice_options
                or fallback_voice not in known_system_voice_ids
            )
        ):
            voice_options.append(
                (fallback_voice, "Voice supplied by the runtime configuration; use when it best fits the script")
            )
        if not voice_options:
            raise ValueError(
                "MiniMax narration delivery requires a configured voice for this language"
            )
        schema = minimax_narration_delivery_response_schema(
            [voice_id for voice_id, _description in voice_options]
        )
        base_payload = {
            "policy_version": MINIMAX_NARRATION_DELIVERY_POLICY_VERSION,
            "instruction": instruction.strip(),
            "style": style.strip(),
            "language": language.strip(),
            "target_duration": float(target_duration),
            "tts_model": tts_model.strip(),
            "complete_narration": narration,
            "voice_options": [
                {"voice_id": voice_id, "character": description}
                for voice_id, description in voice_options
            ],
            "preferred_natural_voice_ids": preferred_voice_ids,
            "production_ranges": {
                "speed": list(MINIMAX_NARRATION_SPEED_RANGE),
                "volume": list(MINIMAX_NARRATION_VOLUME_RANGE),
                "pitch": list(MINIMAX_NARRATION_PITCH_RANGE),
            },
        }
        validation_feedback: list[str] = []
        previous_rejected_direction: dict[str, Any] | None = None
        for direction_attempt in range(1, 4):
            generated = self.backend.infer_json(
                task="autonomous_minimax_narration_delivery_direction",
                system_prompt=_MINIMAX_NARRATION_DELIVERY_PROMPT,
                user_payload={
                    **base_payload,
                    "direction_attempt": direction_attempt,
                    "validation_feedback": validation_feedback,
                    "previous_rejected_direction": previous_rejected_direction,
                },
                response_schema=_provider_compatible_schema(schema),
            )
            result = dict(generated)
            try:
                Draft202012Validator(schema).validate(result)
            except ValidationError as exc:
                location = ".".join(str(value) for value in exc.absolute_path)
                validation_feedback = [
                    "schema_validation_failed"
                    + (f" at {location}" if location else "")
                    + ": "
                    + exc.message
                ]
                previous_rejected_direction = result
                continue
            return result
        raise ValueError(
            "Sol narration delivery direction remained invalid after 3 attempts: "
            + validation_feedback[-1]
        )

    def select_section_transition_cards(
        self,
        *,
        instruction: str,
        language: str,
        style: str,
        story_plan: Mapping[str, Any],
        beats: Sequence[Mapping[str, Any]],
        visual_beats: Sequence[Mapping[str, Any]],
        validation_feedback: Sequence[str] = (),
        previous_rejected_plan: Mapping[str, Any] | None = None,
    ) -> Mapping[str, Any]:
        ordered_beats = [dict(value) for value in beats]
        ordered_visual_beats = [dict(value) for value in visual_beats]
        if not ordered_beats:
            raise ValueError("section transition selection requires narration beats")
        beat_ids = [str(value.get("beat_id") or "") for value in ordered_beats]
        if any(not value for value in beat_ids) or len(set(beat_ids)) != len(beat_ids):
            raise ValueError("section transition selection requires unique beat IDs")
        eligible_ids = beat_ids
        eligible_set = set(eligible_ids)
        visual_ids_by_parent = {beat_id: [] for beat_id in eligible_ids}
        observed_visual_ids: set[str] = set()
        for value in ordered_visual_beats:
            visual_id = str(value.get("beat_id") or "")
            parent_id = str(value.get("narration_unit_id") or visual_id)
            if not visual_id or visual_id in observed_visual_ids:
                raise ValueError(
                    "section transition selection requires unique visual beat IDs"
                )
            observed_visual_ids.add(visual_id)
            if parent_id in eligible_set:
                visual_ids_by_parent[parent_id].append(visual_id)
        missing_visual_parents = [
            beat_id for beat_id, values in visual_ids_by_parent.items() if not values
        ]
        if missing_visual_parents:
            raise ValueError(
                "section transition selection lacks visual beats for narration beats: "
                + ",".join(missing_visual_parents)
            )
        eligible_visual_ids = [
            visual_id
            for beat_id in eligible_ids
            for visual_id in visual_ids_by_parent[beat_id]
        ]
        schema = section_transition_cards_response_schema(
            eligible_ids,
            eligible_visual_ids,
        )
        design_properties = schema["properties"]["transitions"]["items"][
            "properties"
        ]["design"]["properties"]
        renderer_numeric_limits = {
            field: {
                boundary: float(property_schema[boundary])
                for boundary in ("minimum", "maximum")
                if boundary in property_schema
            }
            for field, property_schema in design_properties.items()
            if isinstance(property_schema, Mapping)
            and any(
                boundary in property_schema
                for boundary in ("minimum", "maximum")
            )
        }
        order = {beat_id: index for index, beat_id in enumerate(beat_ids)}
        payload = {
            "policy_version": SECTION_TRANSITION_CARDS_POLICY_VERSION,
            "instruction": instruction.strip(),
            "language": language.strip(),
            "style": style.strip(),
            "story": {
                key: story_plan.get(key)
                for key in ("title", "thesis", "chapters")
            },
            "ordered_beats": [
                {
                    "beat_id": str(value["beat_id"]),
                    "text": str(value.get("text") or ""),
                    "type": str(value.get("type") or ""),
                    "entities": dict(value.get("entities") or {}),
                }
                for value in ordered_beats
            ],
            "eligible_incoming_beat_ids": eligible_ids,
            "ordered_visual_beats": [
                {
                    "visual_beat_id": str(value["beat_id"]),
                    "narration_unit_id": str(
                        value.get("narration_unit_id") or value["beat_id"]
                    ),
                    "text": str(value.get("text") or ""),
                    "entities": dict(value.get("entities") or {}),
                    "visual_requirements": dict(
                        value.get("visual_requirements") or {}
                    ),
                }
                for value in ordered_visual_beats
                if str(value.get("narration_unit_id") or value.get("beat_id") or "")
                in eligible_set
            ],
            "eligible_visual_beat_ids_by_incoming_beat_id": visual_ids_by_parent,
            "renderer_numeric_limits": renderer_numeric_limits,
        }
        feedback = [
            str(value).strip()
            for value in validation_feedback
            if str(value).strip()
        ]
        previous = (
            dict(previous_rejected_plan)
            if isinstance(previous_rejected_plan, Mapping)
            else None
        )
        for attempt in range(1, 4):
            generated = self.backend.infer_json(
                task="autonomous_render_section_transition_cards",
                system_prompt=_SECTION_TRANSITION_CARDS_PROMPT,
                user_payload={
                    **payload,
                    "attempt": attempt,
                    "validation_feedback": feedback,
                    "previous_rejected_plan": previous,
                },
                response_schema=_provider_compatible_schema(schema),
            )
            result = repair_section_transition_spoken_anchors(
                dict(generated),
                ordered_visual_beats,
            )
            try:
                schema_errors = sorted(
                    Draft202012Validator(schema).iter_errors(result),
                    key=lambda error: tuple(str(value) for value in error.absolute_path),
                )
                if (
                    schema_errors
                    and attempt == 3
                    and _only_section_transition_numeric_bound_errors(
                        schema_errors,
                        renderer_numeric_limits,
                    )
                ):
                    result = repair_section_transition_numeric_bounds(
                        result,
                        schema_errors,
                        renderer_numeric_limits,
                    )
                    schema_errors = sorted(
                        Draft202012Validator(schema).iter_errors(result),
                        key=lambda error: tuple(
                            str(value) for value in error.absolute_path
                        ),
                    )
                if schema_errors:
                    messages: list[str] = []
                    for error in schema_errors:
                        location = ".".join(
                            str(value) for value in error.absolute_path
                        )
                        messages.append(
                            "schema_validation_failed"
                            + (f" at {location}" if location else "")
                            + f": {error.message}; rejected_value={error.instance!r}"
                        )
                    raise ValueError(" | ".join(messages))
                selected = [
                    str(value["incoming_beat_id"])
                    for value in result["transitions"]
                ]
                validate_section_transition_visual_bindings(
                    result["transitions"],
                    ordered_visual_beats,
                )
                if len(selected) != len(set(selected)):
                    raise ValueError("incoming_beat_id values must be unique")
                if selected != sorted(selected, key=order.__getitem__):
                    raise ValueError("transition cards must follow narration order")
            except (ValidationError, KeyError, TypeError, ValueError) as exc:
                if isinstance(exc, ValidationError):
                    location = ".".join(
                        str(value) for value in exc.absolute_path
                    )
                    message = (
                        "schema_validation_failed"
                        + (f" at {location}" if location else "")
                        + ": "
                        + exc.message
                    )
                else:
                    message = str(exc)
                    if not message.startswith("schema_validation_failed"):
                        message = f"transition_validation_failed: {message}"
                feedback = [message]
                previous = result
                continue
            return result
        raise ValueError(
            "Astra section transition plan remained invalid after 3 attempts: "
            + feedback[-1]
        )

    def generate_initial_draft(
        self,
        *,
        instruction: str,
        target_duration: float,
        language: str,
        style: str,
        max_youtube_queries: int,
    ) -> Mapping[str, Any]:
        payload = {
            "instruction": instruction.strip(),
            "target_duration": float(target_duration),
            "language": language,
            "style": style,
            "max_youtube_queries": int(max_youtube_queries),
        }
        response_schema = initial_draft_response_schema(max_youtube_queries)
        spoken_style_feedback: tuple[str, ...] = ()
        draft_validation_feedback: tuple[str, ...] = ()
        previous_rejected_draft: dict[str, Any] | None = None
        for spoken_style_attempt in range(
            1, INITIAL_DRAFT_SPOKEN_STYLE_MAX_ATTEMPTS + 1
        ):
            user_payload = {
                **payload,
                "spoken_style_policy_version": SPOKEN_STYLE_POLICY_VERSION,
                "spoken_style_attempt": spoken_style_attempt,
                "spoken_style_feedback": list(spoken_style_feedback),
                "draft_validation_feedback": list(draft_validation_feedback),
                "previous_rejected_draft": previous_rejected_draft,
            }
            generated = self._writer_backend.infer_json(
                task="autonomous_initial_script_and_youtube_plan",
                system_prompt=_INITIAL_DRAFT_PROMPT,
                user_payload=user_payload,
                response_schema=_provider_compatible_schema(response_schema),
            )
            result = dict(generated)
            Draft202012Validator(response_schema).validate(result)
            # Opening-template signals are advisory.  Keep the prose, but do not
            # freeze a ranking disclaimer or programme roadmap as an immutable
            # anchor for later evidence-aware revision.
            result["script_anchor_claims"] = [
                claim
                for claim in result["script_anchor_claims"]
                if not {
                    "editorial_disclaimer",
                    "program_roadmap",
                }.intersection(opening_editorial_scaffolding_families(claim))
            ]
            normalized_script = _normalized_anchor_identity(result["script"])
            draft_validation_feedback = tuple(
                f"anchor_not_in_script:{claim}"
                for claim in result["script_anchor_claims"]
                if not _normalized_anchor_identity(claim)
                or _normalized_anchor_identity(claim) not in normalized_script
            )
            spoken_style_audit = audit_spoken_style(
                spoken_style_rows_from_script(str(result["script"]), language),
                language=language,
            )
            spoken_style_feedback = spoken_style_issues(spoken_style_audit)
            if (
                not draft_validation_feedback
                and bool(spoken_style_audit["gate_passed"])
            ):
                return result
            # Sentence IDs in the machine-readable feedback are actionable
            # only when the next request carries the exact rejected wording.
            # Retain one bounded prior response so Sol can repair punctuation,
            # sentence boundaries, or anchors instead of repeatedly replacing
            # the entire draft with unrelated prose.
            previous_rejected_draft = dict(result)
        punctuation_repair_attempted = False
        remaining_codes = {
            str(value)
            for value in spoken_style_audit.get("blocking_issue_codes", ())
            if str(value)
        }
        if (
            previous_rejected_draft is not None
            and not draft_validation_feedback
            and remaining_codes
            and remaining_codes.issubset(
                INITIAL_DRAFT_PUNCTUATION_REPAIR_ISSUE_CODES
            )
        ):
            punctuation_repair_attempted = True
            original_script = str(previous_rejected_draft["script"])
            repaired = self.backend.infer_json(
                task="autonomous_initial_draft_punctuation_repair",
                system_prompt=_INITIAL_DRAFT_PUNCTUATION_REPAIR_PROMPT,
                user_payload={
                    "language": language,
                    "script": original_script,
                    "script_sha256": hashlib.sha256(
                        original_script.encode("utf-8")
                    ).hexdigest(),
                    "spoken_style_feedback": list(spoken_style_feedback),
                    "allowed_changes": [
                        "add_pause_punctuation",
                        "strengthen_existing_comma_or_semicolon",
                        "whitespace_adjacent_to_changed_pause",
                    ],
                    "wording_changes_allowed": False,
                },
                response_schema=_provider_compatible_schema(
                    {
                        "type": "object",
                        "additionalProperties": False,
                        "properties": {
                            "script": {"type": "string", "minLength": 1}
                        },
                        "required": ["script"],
                    }
                ),
            )
            repaired_script = str(repaired["script"])
            if not _punctuation_only_repair_is_safe(
                original_script,
                repaired_script,
            ):
                raise ValueError(
                    "initial draft punctuation-only repair changed protected "
                    "wording, spacing, or punctuation"
                )
            repaired_result = {
                **previous_rejected_draft,
                "script": repaired_script,
            }
            spoken_style_audit = audit_spoken_style(
                spoken_style_rows_from_script(repaired_script, language),
                language=language,
            )
            spoken_style_feedback = spoken_style_issues(spoken_style_audit)
            if bool(spoken_style_audit["gate_passed"]):
                return repaired_result
        if draft_validation_feedback and not spoken_style_feedback:
            raise ValueError(
                "initial draft anchor validation failed after "
                f"{INITIAL_DRAFT_SPOKEN_STYLE_MAX_ATTEMPTS} bounded attempts: "
                + "; ".join(draft_validation_feedback)
            )
        if draft_validation_feedback:
            raise ValueError(
                "initial draft validation failed after "
                f"{INITIAL_DRAFT_SPOKEN_STYLE_MAX_ATTEMPTS} bounded attempts: "
                + "; ".join((*draft_validation_feedback, *spoken_style_feedback))
            )
        raise ValueError(
            "initial draft spoken-style audit failed after "
            f"{INITIAL_DRAFT_SPOKEN_STYLE_MAX_ATTEMPTS} bounded attempts"
            + (
                " and one punctuation-only repair: "
                if punctuation_repair_attempted
                else ": "
            )
            + "; ".join(spoken_style_feedback)
        )

    def generate_full_continuous_v1_initial_draft(
        self,
        *,
        instruction: str,
        target_duration: float,
        language: str,
        style: str,
        max_youtube_queries: int,
    ) -> Mapping[str, Any]:
        """Improve only the reference-draft stage; preserve later pipeline behavior."""

        if not 1 <= int(max_youtube_queries) <= 12:
            raise ValueError("max_youtube_queries must be between 1 and 12")
        generator = BackendStructuredGenerator(self._writer_backend)
        authored = FullContinuousV1Author(generator).author(
            FullContinuousV1Input(
                instruction=instruction,
                target_duration=target_duration,
                language=language,
                style=style,
            )
        )
        if self._research_context is not None:
            authored["realtime_research_fingerprint"] = self._research_context["fingerprint"]
        final_text = str(authored["final_text"])
        entities = [
            str(row.get("name") or "").strip()
            for row in authored["content_contract"].get(
                "entities_and_places", ()
            )
            if isinstance(row, Mapping)
        ]
        anchors = list(
            dict.fromkeys(value for value in entities if value and value in final_text)
        )
        query_schema = _v1_final_narration_query_schema(max_youtube_queries)
        query_plan = self.backend.infer_json(
            task="autonomous_v1_canonical_base_youtube_plan",
            system_prompt=_V1_FINAL_NARRATION_QUERY_PROMPT,
            user_payload={
                "instruction": instruction.strip(),
                "language": language,
                "style": style,
                "canonical_narration_base": final_text,
                "canonical_narration_base_sha256": authored[
                    "final_narration_hash"
                ],
                "content_contract": authored["content_contract"],
                "maximum_queries": int(max_youtube_queries),
            },
            response_schema=_provider_compatible_schema(query_schema),
            domain_validator=lambda result: Draft202012Validator(
                query_schema
            ).validate(dict(result)),
        )
        Draft202012Validator(query_schema).validate(dict(query_plan))
        return {
            "script": final_text,
            "script_anchor_claims": anchors,
            "youtube_queries": list(query_plan["youtube_queries"]),
            "editorial_rationale": str(query_plan["editorial_rationale"]),
            "narration_authoring": authored,
            "search_query_source": {
                "kind": "full_continuous_v1_canonical_narration_base",
                "canonical_narration_base_sha256": authored[
                    "final_narration_hash"
                ],
            },
        }

    def decide_material_feedback(
        self,
        request: AutonomousEditRequest,
        *,
        round_index: int,
        current_plan: Mapping[str, Any],
        infeasible_beats: Sequence[Mapping[str, Any]],
        source_inventory: Sequence[Mapping[str, Any]],
        prior_rounds: Sequence[Mapping[str, Any]],
        effective_required_source_ids: Sequence[str] | None = None,
        material_acquisition_authorized: bool = False,
    ) -> Mapping[str, Any]:
        acquisition_allowed = bool(material_acquisition_authorized) and (
            round_index <= request.material_feedback_max_rounds
        )
        global_assignment_contention_beat_ids = [
            str(value.get("beat_id") or "")
            for value in infeasible_beats
            if str(value.get("capacity_analysis_kind") or "")
            == "global_assignment_contention"
            and str(value.get("beat_id") or "")
        ]
        atomic_montage_eligible_beat_ids = [
            beat_id
            for infeasible in infeasible_beats
            if (beat_id := str(infeasible.get("beat_id") or ""))
            and (plan_beat := atomic_visual_rebind_feedback_row(current_plan, infeasible))
            and is_machine_checkable_atomic_visual_rebind_decision(
                {
                    "action": "adapt_script",
                    "adaptation_goal": "atomic_montage",
                    "target_source_ids": plan_beat.get("allowed_source_ids", ()),
                    "accepted_qualified_shot_ids": infeasible.get(
                        "accepted_qualified_shot_ids", ()
                    ),
                },
                plan_beat,
            )
        ]
        allowed_actions = (
            [
                "acquire_material",
                "adapt_script",
                "acquire_and_adapt",
                "reclassify_support",
                "reroute_only",
                "manual_resolution",
            ]
            if acquisition_allowed
            else [
                "adapt_script",
                "reclassify_support",
                "reroute_only",
                "manual_resolution",
            ]
        )
        response_schema = material_feedback_response_schema(
            acquisition_allowed=acquisition_allowed
        )
        validation_feedback: list[str] = []
        for decision_attempt in range(1, 4):
            generated = self.backend.infer_json(
                task="autonomous_material_feedback_decision",
                system_prompt=(_MATERIAL_FEEDBACK_PROMPT + (
                    VISUAL_GAP_CONTEXT_GUIDANCE
                    if current_plan.get('source_gap_repair_context') is not None else '')),
                user_payload={
                    "decision_policy_version": MATERIAL_FEEDBACK_DECISION_POLICY_VERSION,
                    "request": _planning_request_payload(
                        request,
                        effective_required_source_ids=effective_required_source_ids,
                    ),
                    "round": round_index,
                    "maximum_rounds": request.material_feedback_max_rounds,
                    "decision_attempt": decision_attempt,
                    "validation_feedback": list(validation_feedback),
                    "action_constraints": {
                        "acquisition_allowed": acquisition_allowed,
                        "allowed_actions": allowed_actions,
                        "atomic_montage_eligible_beat_ids": (
                            atomic_montage_eligible_beat_ids
                        ),
                        "reason": (
                            "a bounded acquisition round remains"
                            if acquisition_allowed
                            else (
                                "automatic acquisition was not explicitly authorized"
                                if not material_acquisition_authorized
                                else "the bounded acquisition round budget is exhausted"
                            )
                        ),
                        **(
                            {
                                "solver_proven_global_assignment_contention": {
                                    "beat_ids": global_assignment_contention_beat_ids,
                                    **(
                                        {"required_action": "acquire_material"}
                                        if acquisition_allowed
                                        else {
                                            "allowed_fallback_actions": [
                                                "adapt_script",
                                                "reclassify_support",
                                                "reroute_only",
                                                "manual_resolution",
                                            ]
                                        }
                                    ),
                                    "preserve_narration_and_evidence_gates": True,
                                    "allow_duration_redistribution": False,
                                }
                            }
                            if global_assignment_contention_beat_ids
                            else {}
                        ),
                    },
                    "current_plan": dict(current_plan),
                    "infeasible_beats": [dict(value) for value in infeasible_beats],
                    "source_inventory": [dict(value) for value in source_inventory],
                    "prior_rounds": [dict(value) for value in prior_rounds],
                },
                response_schema=_provider_compatible_schema(response_schema),
            )
            result = dict(generated)
            Draft202012Validator(response_schema).validate(result)
            validation_feedback = _material_feedback_compatibility_issues(
                result,
                current_plan=current_plan,
                infeasible_beats=infeasible_beats,
                acquisition_allowed=acquisition_allowed,
            )
            if not validation_feedback:
                return result
        raise ValueError(
            "material feedback action compatibility failed after 3 bounded attempts: "
            + "; ".join(validation_feedback)
        )

    def decide_source_analysis_budget(
        self,
        request: AutonomousEditRequest,
        *,
        sources: Sequence[Mapping[str, Any]],
        material_context: Mapping[str, Any],
        effective_required_source_ids: Sequence[str] | None = None,
    ) -> Mapping[str, Any]:
        source_ids = tuple(str(value["source_id"]) for value in sources)
        if not source_ids or len(set(source_ids)) != len(source_ids):
            raise ValueError("source analysis budgeting requires unique pending source IDs")
        schema = source_analysis_budget_response_schema(source_ids)
        generated = self.backend.infer_json(
            task="autonomous_source_analysis_budget",
            system_prompt=_SOURCE_ANALYSIS_BUDGET_PROMPT,
            user_payload={
                "request": _planning_request_payload(
                    request,
                    effective_required_source_ids=effective_required_source_ids,
                ),
                "pending_sources": [dict(value) for value in sources],
                "material_context": dict(material_context),
            },
            response_schema=_provider_compatible_schema(schema),
        )
        result = dict(generated)
        Draft202012Validator(schema).validate(result)
        returned = [str(value["source_id"]) for value in result["plans"]]
        if len(set(returned)) != len(returned) or set(returned) != set(source_ids):
            raise ValueError(
                "source analysis budget must cover every pending source exactly once"
            )
        return result

    def generate(self, request, evidence, **kwargs):
        from .planning_gap_repair import repair, restore_staged_planning_authority

        overrides = kwargs['overrides']
        staged = overrides.get('editorial_gap_authority')
        if isinstance(staged, Mapping):
            return self._generate_source_gap_repaired_plan(request, evidence, staged, **kwargs)
        context = overrides.get('planning_source_gap_repair_context')
        if (request.material_feedback_policy == 'adaptive'
                and isinstance(context, Mapping) and context.get('consumed_rounds', 0) >= 2
                and not any(request.overrides.get(key) is not None
                            for key in ('beats', 'routing_plan', 'narration_audio'))):
            restored = restore_staged_planning_authority(self, request, evidence, context, overrides)
            if restored is not None:
                return self._generate_source_gap_repaired_plan(request, evidence, restored, **kwargs)
        try:
            return self._generate_without_source_gap_repair(request, evidence, **kwargs)
        except MissingVisualSourceRoute as exc:
            if (request.material_feedback_policy != 'adaptive'
                    or not isinstance(context, Mapping)
                    or context.get('consumed_rounds', 0) < 2
                    or request.overrides.get('beats') is not None
                    or request.overrides.get('routing_plan') is not None
                    or request.overrides.get('narration_audio') is not None):
                raise
            result = repair(self, request, evidence, exc.gaps, context, overrides)
            if result is None:
                raise
            return self._generate_source_gap_repaired_plan(request, evidence, result, **kwargs)

    def _generate_source_gap_repaired_plan(self, request, evidence, result, **kwargs):
        from .planning_gap_repair import effective_anchors
        from .visual_gap_context import accepted_source_gap_route_context
        from dataclasses import replace
        final = result['canonical_narration_final']
        route_request = replace(request, script_anchor_claims=effective_anchors(request, final))
        units = validate_bound_narration_units(final['full_text'], final['narration_units'])
        # The staged Writer result survives interruption; it is promoted only
        # after routing, ordinary Plan Critic and visual decomposition pass.
        route_inputs = (
            route_request, _adaptive_reference_editorial_brief(route_request),
            _adaptive_evidence_planning_projections(evidence))
        route_options = dict(
            attempt=kwargs['attempt'], critic_feedback=list(kwargs['critic_feedback']),
            locked_beats=[{'beat_id': f'beat_{i:04d}', 'text': unit['text']}
                          for i, unit in enumerate(units, 1)],
            source_route_inventory=_locked_source_route_inventory(evidence,
                request_source_ids=tuple(x.source_id for x in request.sources)),
            effective_required_source_ids=kwargs.get('effective_required_source_ids'))
        accepted_prefix = self._accepted_source_gap_unchanged_rows(
            request, evidence, result, kwargs.get('overrides') or {},
            routing_request_fingerprint=route_request.fingerprint)
        if accepted_prefix is not None:
            route_options['accepted_unchanged_rows'] = accepted_prefix
        context = kwargs.get('overrides', {}).get('planning_source_gap_repair_context') or {}
        if context.get('checkpoint_dir'):
            route_context = accepted_source_gap_route_context(
                Path(context['checkpoint_dir']).parent,
                request_fingerprint=request.fingerprint, result=result,
                checkpoint_dir=context['checkpoint_dir'])
            if route_context is not None:
                route_options['source_gap_repair_context'] = route_context
        for route_attempt in range(1, 3):
            try:
                raw = self._generate_locked_beat_plan(*route_inputs, **route_options)
                break
            except MissingVisualSourceRoute as error:
                diagnostic = {
                    'final_sha256': final['full_text_sha256'],
                    'gaps': list(error.gaps), 'route_attempt': route_attempt,
                    'maximum_route_attempts': 2, 'narration_changed': False,
                    'support_grade_chosen_by_api': True,
                }
                if context.get('checkpoint_dir'):
                    write_json_atomic(Path(context['checkpoint_dir']) /
                        ('route_gap_'+fingerprint(diagnostic)+'.json'), diagnostic)
                if route_attempt == 2:
                    raise
                route_options['critic_feedback'] = [*route_options['critic_feedback'],
                    'The revised narration has passed factual and editorial review. '
                    'Reassess the following empty routes using the EXISTING evidence-grade '
                    'standard and source inventory; search does not demand stricter evidence. '
                    'Choose each visual_support_requirement yourself. A cited report or '
                    'institution need not appear as a literal page or logo when accurately '
                    'attributed speech or honest same-subject illustration is sufficient. '
                    'Do not invent identity, use unrelated footage, or rewrite narration. '
                    'Preserve an empty route if no honest permitted support exists. Gaps: '
                    + json.dumps(list(error.gaps), ensure_ascii=False) + '\n'
                    + VISUAL_SUPPORT_JUDGMENT_PROMPT]
        self._last_narration_authority_result = dict(result)
        return raw

    def _accepted_source_gap_unchanged_rows(
        self, request, evidence, result, overrides, *, routing_request_fingerprint
    ):
        """Authenticate immutable parent rows before skipping model planning.

        Rich parent contracts come from a hash-bound accepted snapshot. Merely
        presenting rows in an override is never enough to bypass planning.
        Changed units retain the normal source-gap source inventory and gates.
        """
        pointer = overrides.get('accepted_source_gap_planning_snapshot')
        if pointer is None:
            return None
        if request.overrides.get('routing_plan') is not None:
            return None
        from types import SimpleNamespace
        from . import pipeline as p
        directory, manifest_path = Path(pointer['directory']), Path(pointer['manifest_path'])
        if (manifest_path.parent.resolve() != directory.resolve()
                or hashlib.sha256(manifest_path.read_bytes()).hexdigest() != pointer['manifest_sha256']):
            raise ValueError('source-gap accepted planning snapshot identity changed')
        manifest = load_json(manifest_path)
        if (manifest.get('fingerprint') != fingerprint({
                k: v for k, v in manifest.items() if k != 'fingerprint'})
                or manifest.get('request_fingerprint') != request.fingerprint):
            raise ValueError('source-gap accepted planning snapshot request mismatch')
        names = ('canonical_narration_final.json', 'narrative_beats.json',
                 'beat_source_routing.json', 'global_story_plan.json', 'planning_critic.json')
        for name in names:
            if hashlib.sha256((directory / name).read_bytes()).hexdigest() != manifest['artifacts'].get(name):
                raise ValueError('source-gap accepted planning snapshot changed: ' + name)
        parent_data = load_json(directory / 'canonical_narration_final.json')
        parents = p.NarrativeBeatDocument.from_dict(load_json(directory / 'narrative_beats.json'))
        routes = p.BeatSourceRoutingPlan.from_dict(load_json(directory / 'beat_source_routing.json'))
        critic = load_json(directory / 'planning_critic.json')
        if (critic.get('fingerprint') != fingerprint({
                k: v for k, v in critic.items() if k != 'fingerprint'})
                or critic.get('gate_passed') is not True
                or critic.get('request_fingerprint') != request.fingerprint
                or critic.get('beats_fingerprint') != p.narrative_beats_fingerprint(parents)
                or critic.get('routing_fingerprint') != routes.fingerprint
                or any(pack.corpus_fingerprint != critic.get('corpus_fingerprint') for pack in evidence)
                or parent_data.get('full_text') != ''.join(b.text for b in parents.beats)):
            raise ValueError('source-gap parent metadata lacks compatible accepted critic')
        parent = canonical_from_text(parent_data['full_text'],
            narration_id=parent_data['narration_id'], language=request.language,
            required_claims=parent_data.get('required_claims', ()),
            required_entities=parent_data.get('required_entities', ()),
            narration_units=parent_data['narration_units'])
        if (len(parent.narration_units) != len(parents.beats)
                or any(unit['text'] != beat.text for unit, beat in
                       zip(parent.narration_units, parents.beats))):
            raise ValueError('source-gap accepted parent unit ownership is ambiguous')
        patches_data = result['writer_patchset']
        revision = result['planning_revision_request']
        if (revision.get('scope') != 'unit' or revision.get('full_rewrite_requested')
                or revision.get('parent_full_text_sha256') != parent.full_text_sha256
                or patches_data.get('parent_full_text_sha256') != parent.full_text_sha256
                or pointer['writer_parent_full_text_sha256'] != parent.full_text_sha256):
            raise ValueError('source-gap local Writer parent or scope mismatch')
        targets = tuple(revision['target_unit_ids'])
        from .planning_gap_repair import _evidence_rows
        valid_ids = tuple(str(row['evidence_id']) for row in _evidence_rows(evidence, 'edit'))
        patches = self.narration_authority._parse_patchset(patches_data, parent=parent,
            writer='Narration Writer', request_id=revision['request_id'], scope='unit')
        text, new_units = apply_local_patchset_with_rebased_units(parent, patches,
            allowed_target_unit_ids=targets, valid_evidence_ids=valid_ids)
        final = result['canonical_narration_final']
        if (text != final['full_text'] or list(new_units) != final['narration_units']
                or len(new_units) != len(parents.beats)):
            raise ValueError('source-gap Writer output changed parent identity or partition')
        current = p.AutonomousMultiSourceAgent._current_plan_provider_payload(
            SimpleNamespace(output=directory))
        old_by_unit = {u['unit_id']: u['text'] for u in parent.narration_units}
        preserved = {}
        for row, beat, unit in zip(current['beats'], parents.beats, new_units):
            unit_id = unit['unit_id']
            if unit_id in targets or old_by_unit.get(unit_id) != unit['text']:
                continue
            full = {**row, 'visual_requirements':
                    _accepted_parent_visual_contract_payload(beat.atomic_visual_contract)}
            _validate_capacity_patch_visual_anchors(full, context='accepted source-gap unchanged parent')
            preserved[beat.beat_id] = full
        return _AcceptedSourceGapUnchangedRows(
            request_fingerprint=routing_request_fingerprint,
            canonical_ids=tuple(b.beat_id for b in parents.beats), rows=preserved)

    def _generate_without_source_gap_repair(
        self,
        request: AutonomousEditRequest,
        evidence: Sequence[SourceEvidencePack],
        *,
        attempt: int,
        critic_feedback: Sequence[str],
        overrides: Mapping[str, Any],
        effective_required_source_ids: Sequence[str] | None = None,
    ) -> Mapping[str, Any]:
        capacity_context = overrides.get("evidence_capacity_repair")
        capacity_repair = isinstance(capacity_context, Mapping)
        if capacity_repair:
            current = capacity_context.get("current_plan")
            brief = dict(current.get("editorial_brief", {})) if isinstance(current, Mapping) else {}
            Draft202012Validator(editorial_brief_schema()).validate(brief)
            relevant_source_ids = {
                str(source_id)
                for beat in capacity_context.get("infeasible_beats", ())
                if isinstance(beat, Mapping)
                for source_id in beat.get("allowed_source_ids", ())
            }
            material_decision = capacity_context.get("material_feedback_decision")
            if isinstance(material_decision, Mapping):
                relevant_source_ids.update(
                    str(source_id)
                    for decision in material_decision.get("decisions", ())
                    if isinstance(decision, Mapping)
                    for source_id in decision.get("target_source_ids", ())
                )
            projection = [
                _capacity_repair_projection(value, capacity_context)
                for value in evidence
                if not relevant_source_ids or value.source_id in relevant_source_ids
            ]
        else:
            adaptive_reference = (
                request.material_feedback_policy == "adaptive"
                and bool(str(overrides.get("reference_script_text") or "").strip())
            )
            if adaptive_reference:
                brief = _adaptive_reference_editorial_brief(request)
            elif bool(overrides.get("beats_generated_from_script")):
                brief = _locked_script_editorial_brief(
                    request,
                    str(overrides.get("script_text") or ""),
                )
            else:
                brief = self._editorial_brief(
                    request,
                    evidence,
                    effective_required_source_ids=effective_required_source_ids,
                )
            projection = _planning_projections(evidence)
        locked_beats = overrides.get("beats")
        generated_from_script = bool(overrides.get("beats_generated_from_script"))
        if (
            isinstance(locked_beats, list)
            and locked_beats
            and (
                generated_from_script
                or len(locked_beats) > LOCKED_BEAT_LONG_FORM_THRESHOLD
            )
            and (not capacity_repair or generated_from_script)
        ):
            return self._generate_locked_beat_plan(
                request,
                brief,
                projection,
                attempt=attempt,
                critic_feedback=critic_feedback,
                locked_beats=locked_beats,
                capacity_context=(capacity_context if capacity_repair else None),
                source_route_inventory=_locked_source_route_inventory(
                    evidence,
                    request_source_ids=tuple(
                        value.source_id
                        for value in getattr(request, "sources", ())
                    )
                    or tuple(value.source_id for value in evidence),
                ),
                planning_retry_authority=(
                    dict(overrides["planning_retry_authority"])
                    if isinstance(
                        overrides.get("planning_retry_authority"), Mapping
                    )
                    else None
                ),
                effective_required_source_ids=effective_required_source_ids,
            )
        if not capacity_repair and adaptive_reference:
            return self._generate_authority_bounded_plan(
                request,
                brief,
                _adaptive_evidence_planning_projections(evidence),
                evidence=evidence,
                attempt=attempt,
                critic_feedback=critic_feedback,
                reference_script=str(overrides["reference_script_text"]),
                adaptation_authority=(
                    dict(overrides["script_adaptation_authority"])
                    if isinstance(overrides.get("script_adaptation_authority"), Mapping)
                    else None
                ),
                reference_beats=(
                    [dict(value) for value in overrides["reference_beats"]]
                    if isinstance(overrides.get("reference_beats"), list)
                    else None
                ),
                planning_checkpoint_dir=str(
                    overrides.get("planning_checkpoint_dir") or ""
                ),
                progress_resume_identity=(
                    dict(overrides["adaptive_progress_resume_identity"])
                    if isinstance(
                        overrides.get("adaptive_progress_resume_identity"),
                        Mapping,
                    )
                    else None
                ),
                effective_required_source_ids=effective_required_source_ids,
                content_contract=(
                    dict(overrides["narration_content_contract"])
                    if isinstance(overrides.get("narration_content_contract"), Mapping)
                    else {}
                ),
                canonical_base_artifact=(
                    dict(overrides["canonical_narration_base"])
                    if isinstance(overrides.get("canonical_narration_base"), Mapping)
                    else None
                ),
                current_canonical_artifact=(
                    dict(overrides["canonical_narration_final"])
                    if isinstance(overrides.get("canonical_narration_final"), Mapping)
                    else None
                ),
                existing_lineage_artifact=(
                    dict(overrides["narration_lineage"])
                    if isinstance(overrides.get("narration_lineage"), Mapping)
                    else None
                ),
                previous_factuality_report=(
                    dict(overrides["factuality_report"])
                    if isinstance(overrides.get("factuality_report"), Mapping)
                    else None
                ),
            )
        if capacity_repair:
            current = capacity_context.get("current_plan")
            if not isinstance(current, Mapping):
                raise NarrationAuthorityError("capacity repair requires current_plan")
            current_beats = [
                dict(value) for value in current.get("beats", ())
                if isinstance(value, Mapping)
            ]
            current_text = "".join(
                str(value.get("text") or "") for value in current_beats
            )
            if not current_text:
                raise NarrationAuthorityError("capacity repair current narration is empty")
            replay_spec = capacity_context.get("accepted_authority_replay")
            if replay_spec is not None:
                if not isinstance(replay_spec, Mapping):
                    raise NarrationAuthorityError(
                        "accepted authority replay specification must be an object"
                    )
                if capacity_context.get("narration_rewrite_mode") != (
                    "single_pass_full_document_naturalness"
                ):
                    raise NarrationAuthorityError(
                        "accepted authority replay requires single-pass full-document mode"
                    )
                replayed_authority = _load_visual_decomposition_authority_replay(
                    replay_spec,
                    request=request,
                    evidence=evidence,
                    content_contract=(
                        dict(overrides["narration_content_contract"])
                        if isinstance(
                            overrides.get("narration_content_contract"), Mapping
                        )
                        else {}
                    ),
                    canonical_base_artifact=(
                        dict(overrides["canonical_narration_base"])
                        if isinstance(
                            overrides.get("canonical_narration_base"), Mapping
                        )
                        else None
                    ),
                    current_canonical_artifact=(
                        dict(overrides["canonical_narration_final"])
                        if isinstance(
                            overrides.get("canonical_narration_final"), Mapping
                        )
                        else None
                    ),
                    existing_lineage_artifact=(
                        dict(overrides["narration_lineage"])
                        if isinstance(overrides.get("narration_lineage"), Mapping)
                        else None
                    ),
                    reference_script=current_text,
                    current_provider_fingerprint=provider_fingerprint(self),
                )
                final = replayed_authority["canonical_narration_final"]
                assert isinstance(final, Mapping)
                final_units = validate_bound_narration_units(
                    str(final["full_text"]), final["narration_units"]
                )
                locked_replay_beats = [
                    {
                        "beat_id": f"beat_{index:04d}",
                        "text": str(unit["text"]),
                    }
                    for index, unit in enumerate(final_units, start=1)
                ]
                route_plan = self._generate_locked_beat_plan(
                    request,
                    brief,
                    projection,
                    attempt=attempt,
                    critic_feedback=critic_feedback,
                    locked_beats=locked_replay_beats,
                    # The accepted full-document rewrite owns a new unit
                    # partition.  Do not reapply the superseded current-plan
                    # beat-ID constraint while rebuilding visual routing.
                    capacity_context=None,
                    source_route_inventory=_locked_source_route_inventory(
                        evidence,
                        request_source_ids=tuple(
                            value.source_id
                            for value in getattr(request, "sources", ())
                        )
                        or tuple(value.source_id for value in evidence),
                    ),
                    planning_retry_authority=None,
                    effective_required_source_ids=effective_required_source_ids,
                )
                # Publish the archived authority result only after the route
                # call succeeds.  Pipeline still runs its normal Critic and
                # visual-decomposition pre-commit gate before promotion.
                self._last_narration_authority_result = dict(
                    replayed_authority
                )
                return route_plan
            return self._generate_authority_bounded_plan(
                request,
                brief,
                projection,
                evidence=evidence,
                attempt=attempt,
                critic_feedback=critic_feedback,
                reference_script=current_text,
                adaptation_authority=None,
                reference_beats=current_beats,
                planning_checkpoint_dir=str(
                    overrides.get("planning_checkpoint_dir") or ""
                ),
                progress_resume_identity=None,
                capacity_context=capacity_context,
                effective_required_source_ids=effective_required_source_ids,
                content_contract=(
                    dict(overrides["narration_content_contract"])
                    if isinstance(overrides.get("narration_content_contract"), Mapping)
                    else {}
                ),
                canonical_base_artifact=(
                    dict(overrides["canonical_narration_base"])
                    if isinstance(overrides.get("canonical_narration_base"), Mapping)
                    else None
                ),
                current_canonical_artifact=(
                    dict(overrides["canonical_narration_final"])
                    if isinstance(overrides.get("canonical_narration_final"), Mapping)
                    else None
                ),
                existing_lineage_artifact=(
                    dict(overrides["narration_lineage"])
                    if isinstance(overrides.get("narration_lineage"), Mapping)
                    else None
                ),
                previous_factuality_report=(
                    dict(overrides["factuality_report"])
                    if isinstance(overrides.get("factuality_report"), Mapping)
                    else None
                ),
            )
        plan = self._writer_backend.infer_json(
            task="autonomous_multi_source_script_first_story_plan",
            system_prompt=_PLANNING_PROMPT,
            user_payload={
                "request": _planning_request_payload(
                    request,
                    effective_required_source_ids=effective_required_source_ids,
                ),
                "editorial_brief": brief,
                "source_transcripts": projection,
                "attempt": attempt,
                "critic_feedback": list(critic_feedback),
                "overrides": dict(overrides),
            },
            response_schema=_provider_compatible_schema(
                _story_plan_generation_response_schema()
            ),
        )
        Draft202012Validator(
            _story_plan_generation_response_schema()
        ).validate(dict(plan))
        result = {**dict(plan), "editorial_brief": brief}
        Draft202012Validator(autonomous_plan_response_schema()).validate(result)
        for row in result["beats"]:
            _validated_route_minimum_distinct_source_count(
                row, require_true_multi_source=False
            )
        return result

    def _generate_capacity_patch_plan_legacy_disabled(
        self,
        request: AutonomousEditRequest,
        brief: Mapping[str, Any],
        projection: Sequence[Mapping[str, Any]],
        *,
        attempt: int,
        critic_feedback: Sequence[str],
        capacity_context: Mapping[str, Any],
        effective_required_source_ids: Sequence[str] | None = None,
    ) -> Mapping[str, Any]:
        """Disabled legacy path retained only to audit historical checkpoints."""

        raise NarrationAuthorityError(
            "legacy Planning-authored capacity narration is permanently disabled"
        )

        current = capacity_context.get("current_plan")
        material = capacity_context.get("material_feedback_decision")
        if not isinstance(current, Mapping) or not isinstance(current.get("beats"), list):
            raise ValueError("capacity patch planning requires the accepted current plan")
        if not isinstance(material, Mapping) or not isinstance(material.get("decisions"), list):
            raise ValueError("capacity patch planning requires material-feedback decisions")
        current_rows = [
            dict(value) for value in current["beats"] if isinstance(value, Mapping)
        ]
        current_by_id = {str(value.get("beat_id") or ""): value for value in current_rows}
        decisions = [
            dict(value) for value in material["decisions"] if isinstance(value, Mapping)
        ]
        decision_by_id = {str(value.get("beat_id") or ""): value for value in decisions}
        for beat_id, decision in decision_by_id.items():
            obligation_issues = _material_adaptation_obligation_issues(
                decision,
                current_text=str(current_by_id.get(beat_id, {}).get("text") or ""),
            )
            if obligation_issues:
                raise ValueError(
                    "capacity patch has an invalid adaptation obligation: "
                    + "; ".join(obligation_issues)
                )
        target_ids = [
            str(value["beat_id"])
            for value in current_rows
            if str(value.get("beat_id") or "") in decision_by_id
        ]
        if not target_ids or set(target_ids) != set(decision_by_id):
            raise ValueError("capacity patch decisions do not match current-plan beat IDs")
        current_ids = [str(value.get("beat_id") or "") for value in current_rows]
        previous_current_id = {
            beat_id: current_ids[index - 1] if index > 0 else None
            for index, beat_id in enumerate(current_ids)
        }
        adaptation_ids = {
            beat_id
            for beat_id, decision in decision_by_id.items()
            if str(decision.get("action") or "")
            in {"adapt_script", "acquire_and_adapt"}
        }
        current_positions = {
            beat_id: index for index, beat_id in enumerate(current_ids)
        }
        frozen_merge_by_target: dict[str, dict[str, Any]] = {}
        frozen_carrier_ids: set[str] = set()
        for raw_window in capacity_context.get("frozen_merge_windows", ()):
            if not isinstance(raw_window, Mapping):
                raise ValueError("frozen capacity merge window is malformed")
            window = dict(raw_window)
            target_id = str(window.get("target_beat_id") or "")
            carrier_id = str(window.get("carrier_beat_id") or "")
            direction = str(window.get("direction") or "")
            if (
                target_id not in adaptation_ids
                or carrier_id not in current_by_id
                or carrier_id in decision_by_id
                or target_id in frozen_merge_by_target
                or carrier_id in frozen_carrier_ids
                or target_id == carrier_id
            ):
                raise ValueError(
                    "frozen capacity merge window exceeds exact executor authority: "
                    f"{target_id}->{carrier_id}"
                )
            position_delta = current_positions[carrier_id] - current_positions[target_id]
            expected_direction = (
                "target_before_carrier"
                if position_delta == 1
                else "target_after_carrier"
                if position_delta == -1
                else ""
            )
            if direction != expected_direction:
                raise ValueError(
                    "frozen capacity merge carrier must be exactly adjacent: "
                    f"{target_id}->{carrier_id}"
                )
            carrier_text = str(current_by_id[carrier_id].get("text") or "")
            expected_sha256 = hashlib.sha256(carrier_text.encode("utf-8")).hexdigest()
            if (
                not bool(window.get("carrier_text_frozen", False))
                or str(window.get("carrier_text") or "") != carrier_text
                or str(window.get("carrier_text_sha256") or "") != expected_sha256
            ):
                raise ValueError(
                    "frozen capacity merge carrier binding changed: " + carrier_id
                )
            minimum_clause_units = int(
                window.get("minimum_clause_effective_units") or 0
            )
            maximum_clause_units = int(
                window.get("maximum_clause_effective_units") or 0
            )
            if (
                minimum_clause_units < MIN_READABLE_CAPACITY_PATCH_UNITS
                or maximum_clause_units < minimum_clause_units
                or maximum_clause_units > 33
            ):
                raise ValueError(
                    "frozen capacity merge clause bounds are invalid: " + target_id
                )
            required_route = [
                str(value)
                for value in window.get("required_route_union", ())
                if str(value)
            ]
            if not required_route or any(
                value not in {source.source_id for source in request.sources}
                for value in required_route
            ):
                raise ValueError(
                    "frozen capacity merge route is invalid: " + target_id
                )
            window["required_route_union"] = list(dict.fromkeys(required_route))
            frozen_merge_by_target[target_id] = window
            frozen_carrier_ids.add(carrier_id)
        joint_group_by_member: dict[str, dict[str, Any]] = {}
        joint_group_by_merged: dict[str, dict[str, Any]] = {}
        joint_group_by_retained: dict[str, dict[str, Any]] = {}
        for raw_group in capacity_context.get("joint_rewrite_groups", ()):
            if not isinstance(raw_group, Mapping):
                raise ValueError("joint conflict rewrite group is malformed")
            group = dict(raw_group)
            target_id = str(group.get("target_beat_id") or "")
            companion_id = str(group.get("companion_beat_id") or "")
            retained_id = str(group.get("retained_beat_id") or "")
            merged_id = str(group.get("merged_away_beat_id") or "")
            member_ids = {target_id, companion_id}
            expected_direction = (
                "target_into_previous"
                if current_positions.get(companion_id, -100)
                == current_positions.get(target_id, 100) - 1
                else "target_into_next"
                if current_positions.get(companion_id, -100)
                == current_positions.get(target_id, 100) + 1
                else ""
            )
            try:
                minimum_units = int(group.get("minimum_combined_effective_units"))
                maximum_units = int(group.get("maximum_combined_effective_units"))
            except (TypeError, ValueError) as exc:
                raise ValueError("joint conflict rewrite bounds are malformed") from exc
            required_route = list(
                dict.fromkeys(
                    str(value)
                    for value in group.get("required_route_union", ())
                    if str(value)
                )
            )
            hard_member_route = {
                str(source_id)
                for member_id in member_ids
                for source_id in (
                    *current_by_id.get(member_id, {}).get(
                        "allowed_source_ids", ()
                    ),
                    *decision_by_id.get(member_id, {}).get(
                        "target_source_ids", ()
                    ),
                )
                if str(source_id)
            }
            if (
                len(member_ids) != 2
                or member_ids != {retained_id, merged_id}
                or merged_id != target_id
                or retained_id != companion_id
                or any(value not in current_by_id for value in member_ids)
                or any(value not in adaptation_ids for value in member_ids)
                or any(value in joint_group_by_member for value in member_ids)
                or any(
                    value in frozen_merge_by_target or value in frozen_carrier_ids
                    for value in member_ids
                )
                or abs(current_positions[target_id] - current_positions[companion_id]) != 1
                or str(group.get("direction") or "") != expected_direction
                or minimum_units < 2 * MIN_READABLE_CAPACITY_PATCH_UNITS
                or maximum_units < minimum_units
                or maximum_units > 33
                or not required_route
                or set(required_route) != hard_member_route
                or any(
                    source_id
                    not in {source.source_id for source in request.sources}
                    for source_id in required_route
                )
                or not group.get("required_evidence_refs")
                or group.get("acceptance_gates_changed") is not False
                or group.get("duplicate_policy_changed") is not False
            ):
                raise ValueError("joint conflict rewrite group exceeds executor authority")
            group["minimum_combined_effective_units"] = minimum_units
            group["maximum_combined_effective_units"] = maximum_units
            group["required_route_union"] = required_route
            for member_id in member_ids:
                joint_group_by_member[member_id] = group
            joint_group_by_merged[merged_id] = group
            joint_group_by_retained[retained_id] = group
        infeasible_by_id = {
            str(value.get("beat_id") or ""): dict(value)
            for value in capacity_context.get("infeasible_beats", ())
            if isinstance(value, Mapping)
        }
        # A route decision changes the candidate-pool contract.  Capacity from
        # the previous route is not a legal text bound for the new route, even
        # when the new source already has transcript evidence in ``projection``.
        # The pipeline must first commit the route-only preflight and rebuild
        # shot retrieval/capacity.  Keep this check in the provider as a
        # defense-in-depth guard for direct callers and interrupted resumes.
        for beat_id in target_ids:
            if beat_id in frozen_merge_by_target or beat_id in joint_group_by_member:
                continue
            current_route = {
                str(value)
                for value in current_by_id[beat_id].get("allowed_source_ids", ())
                if str(value)
            }
            requested_route = {
                str(value)
                for value in decision_by_id[beat_id].get("target_source_ids", ())
                if str(value)
            }
            capacity_route = {
                str(value)
                for value in infeasible_by_id.get(beat_id, {}).get(
                    "allowed_source_ids", ()
                )
                if str(value)
            }
            if requested_route and requested_route != current_route:
                raise ValueError(
                    "capacity patch requires route preflight and fresh capacity "
                    f"before rewriting: {beat_id}"
                )
            if capacity_route and capacity_route != current_route:
                raise ValueError(
                    "capacity patch received capacity measured for a different "
                    f"route: {beat_id}"
                )
        projection_by_source = {
            str(value.get("source_id") or ""): dict(value) for value in projection
        }
        evidence_owner: dict[str, str] = {}
        for source_id, source in projection_by_source.items():
            for segment in source.get("segments", ()):
                if not isinstance(segment, Mapping):
                    continue
                qualified_id = str(segment.get("qualified_id") or "")
                if qualified_id:
                    evidence_owner[qualified_id] = source_id
        all_source_ids = [value.source_id for value in request.sources]
        valid_source_ids = set(all_source_ids)
        patches: dict[str, dict[str, Any]] = {}
        all_constraint_by_id: dict[str, Mapping[str, Any]] = {}
        chunk_size = 8
        target_chunks: list[list[str]] = []
        target_offset = 0
        while target_offset < len(target_ids):
            chunk_ids: list[str] = []
            while target_offset < len(target_ids):
                beat_id = target_ids[target_offset]
                atomic_ids = [beat_id]
                joint_group = joint_group_by_member.get(beat_id)
                if joint_group is not None:
                    member_ids = {
                        str(joint_group["target_beat_id"]),
                        str(joint_group["companion_beat_id"]),
                    }
                    if (
                        target_offset + 1 >= len(target_ids)
                        or set(target_ids[target_offset : target_offset + 2])
                        != member_ids
                    ):
                        raise ValueError(
                            "joint conflict rewrite members must form one atomic "
                            "bounded patch unit"
                        )
                    atomic_ids = target_ids[target_offset : target_offset + 2]
                if chunk_ids and len(chunk_ids) + len(atomic_ids) > chunk_size:
                    break
                if len(atomic_ids) > chunk_size:
                    raise ValueError(
                        "joint conflict rewrite exceeds bounded patch chunk size"
                    )
                chunk_ids.extend(atomic_ids)
                target_offset += len(atomic_ids)
            if not chunk_ids:
                raise ValueError("capacity patch could not construct an atomic chunk")
            target_chunks.append(chunk_ids)
        checkpoint_dir_value = str(
            capacity_context.get("patch_checkpoint_dir") or ""
        ).strip()
        checkpoint_dir = (
            Path(checkpoint_dir_value).expanduser().resolve()
            if checkpoint_dir_value
            else None
        )
        current_complete_units = _spoken_units(
            " ".join(str(value.get("text") or "") for value in current_rows),
            request.language,
        )
        duration_calibration = capacity_context.get("duration_calibration")
        minimum_complete_units = current_complete_units
        default_seconds_per_effective_unit = (
            1.0 / 4.2 if request.language.casefold().startswith("zh") else 1.0 / 2.4
        )
        seconds_per_effective_unit = default_seconds_per_effective_unit
        beat_seconds_per_effective_unit: dict[str, float] = {}
        if isinstance(duration_calibration, Mapping):
            reference_units = int(
                duration_calibration.get("reference_effective_units") or 0
            )
            reference_duration = float(
                duration_calibration.get("reference_actual_duration") or 0.0
            )
            if reference_units > 0 and reference_duration > 0.0:
                seconds_per_effective_unit = reference_duration / reference_units
                minimum_complete_units = math.ceil(
                    reference_units
                    * max(0.0, request.target_duration * 0.88)
                    / reference_duration
                )
            beat_actual_durations = duration_calibration.get(
                "beat_actual_durations"
            )
            if isinstance(beat_actual_durations, Mapping):
                for beat_id, raw_duration in beat_actual_durations.items():
                    current_row = current_by_id.get(str(beat_id))
                    if not isinstance(current_row, Mapping):
                        continue
                    current_units = _spoken_units(
                        str(current_row.get("text") or ""), request.language
                    )
                    duration = float(raw_duration or 0.0)
                    if current_units > 0 and duration > 0.0:
                        beat_seconds_per_effective_unit[str(beat_id)] = (
                            duration / current_units
                        )

        # A global unique-shot result can leave protected/reclassified beats
        # short even though they are not authorized for wording changes.  Their
        # shortfall must therefore be freed by the editable beats in the same
        # scarcity component; merely capping each editable beat at its current
        # allocation cannot make the component feasible.
        capacity_analysis_kind = str(
            capacity_context.get("capacity_analysis_kind") or ""
        )
        editable_capacity_rows = [
            row
            for beat_id, row in infeasible_by_id.items()
            if beat_id in adaptation_ids
            and not bool(
                decision_by_id.get(beat_id, {}).get(
                    "duration_redistribution_sink", False
                )
            )
        ]
        protected_shortfall_seconds = (
            sum(
                max(0.0, float(row.get("shortfall") or 0.0))
                for beat_id, row in infeasible_by_id.items()
                if beat_id not in adaptation_ids
            )
            if capacity_analysis_kind == "global_unique_shot_scarcity"
            else 0.0
        )
        editable_target_seconds = sum(
            max(0.0, float(row.get("target_duration") or 0.0))
            for row in editable_capacity_rows
        )

        def capacity_patch_unit_bounds(beat_id: str) -> tuple[int, int]:
            frozen_window = frozen_merge_by_target.get(beat_id)
            if frozen_window is not None:
                return (
                    int(frozen_window["minimum_clause_effective_units"]),
                    int(frozen_window["maximum_clause_effective_units"]),
                )
            joint_group = joint_group_by_member.get(beat_id)
            if joint_group is not None:
                maximum = int(joint_group["maximum_combined_effective_units"])
                return (
                    MIN_READABLE_CAPACITY_PATCH_UNITS,
                    maximum - MIN_READABLE_CAPACITY_PATCH_UNITS,
                )
            current_units = _spoken_units(
                str(current_by_id[beat_id].get("text") or ""), request.language
            )
            decision = decision_by_id[beat_id]
            if bool(decision.get("duration_redistribution_sink", False)):
                return (
                    current_units
                    + int(decision.get("minimum_additional_effective_units") or 0),
                    current_units
                    + int(decision.get("maximum_additional_effective_units") or 0),
                )
            if beat_id not in adaptation_ids:
                # reclassify_support/manual_resolution must retain the accepted
                # narration verbatim.
                return current_units, current_units
            semantic_rebind_bounds = _semantic_rebind_capacity_unit_bounds(
                decision,
                current_units=current_units,
            )
            if semantic_rebind_bounds is not None:
                # Retrieval measured the unsupported old claim, so its capacity
                # is not a valid hard bound for the replacement claim.  Permit a
                # readable, non-growing rewrite, then rebuild retrieval/VLM and
                # enforce the normal production gates against the new semantics.
                return semantic_rebind_bounds
            capacity_row = infeasible_by_id.get(beat_id)
            if not isinstance(capacity_row, Mapping):
                return 1, min(ADAPTIVE_BEAT_TARGET_EFFECTIVE_CHARACTERS, current_units)
            available_seconds = max(
                0.0, float(capacity_row.get("eligible_capacity") or 0.0)
            )
            if protected_shortfall_seconds > 0.0 and editable_target_seconds > 0.0:
                available_seconds -= protected_shortfall_seconds * (
                    max(0.0, float(capacity_row.get("target_duration") or 0.0))
                    / editable_target_seconds
                )
            observed_rate = beat_seconds_per_effective_unit.get(
                beat_id, seconds_per_effective_unit
            )
            # Preserve a small timing reserve because punctuation and wording
            # can shift MiniMax's realized cadence even at the same unit count.
            hard_maximum = math.floor(
                max(0.0, available_seconds - 0.20) / observed_rate
            )
            return 1, max(
                1,
                min(
                    ADAPTIVE_BEAT_TARGET_EFFECTIVE_CHARACTERS,
                    current_units,
                    hard_maximum,
                ),
            )
        maximum_complete_unit_loss = max(
            0, current_complete_units - minimum_complete_units
        )
        cumulative_complete_unit_loss = 0
        revised_prior_target_units = 0
        current_target_units = sum(
            _spoken_units(
                str(current_by_id[beat_id].get("text") or ""), request.language
            )
            for beat_id in target_ids
        )
        unchanged_complete_units = current_complete_units - current_target_units
        capacity_patch_bounds_by_id = {
            beat_id: capacity_patch_unit_bounds(beat_id) for beat_id in target_ids
        }
        for chunk_index, chunk_ids in enumerate(target_chunks, start=1):
            merge_target_by_id = {
                beat_id: (
                    previous_current_id[beat_id]
                    if beat_id not in frozen_merge_by_target
                    and beat_id not in joint_group_by_member
                    and previous_current_id.get(beat_id)
                    not in joint_group_by_member
                    and previous_current_id.get(beat_id) in chunk_ids
                    and beat_id in adaptation_ids
                    and previous_current_id.get(beat_id) in adaptation_ids
                    and not bool(
                        decision_by_id[beat_id].get(
                            "duration_redistribution_sink", False
                        )
                    )
                    and not bool(
                        decision_by_id[
                            str(previous_current_id[beat_id])
                        ].get("duration_redistribution_sink", False)
                    )
                    else None
                )
                for beat_id in chunk_ids
            }
            source_ids = {
                str(source_id)
                for beat_id in chunk_ids
                for source_id in (
                    *current_by_id[beat_id].get("allowed_source_ids", ()),
                    *decision_by_id[beat_id].get("target_source_ids", ()),
                    *frozen_merge_by_target.get(beat_id, {}).get(
                        "required_route_union", ()
                    ),
                    *joint_group_by_member.get(beat_id, {}).get(
                        "required_route_union", ()
                    ),
                )
            }
            current_chunk_units = _spoken_units(
                " ".join(
                    str(current_by_id[beat_id].get("text") or "")
                    for beat_id in chunk_ids
                ),
                request.language,
            )
            minimum_revised_chunk_units = _minimum_capacity_chunk_units(
                current_chunk_units=current_chunk_units,
                maximum_complete_unit_loss=maximum_complete_unit_loss,
                cumulative_complete_unit_loss=cumulative_complete_unit_loss,
            )
            # Reserve enough narration in this chunk for the complete plan to
            # remain above its calibrated duration floor even when every later
            # chunk uses all of its hard real-capacity allowance.  Without this
            # forward check an early sink can legally under-fill, leaving a
            # later chunk unable to recover the global duration by four or five
            # units despite all of its own sinks being at their maxima.
            future_ids = [
                beat_id
                for future_chunk in target_chunks[chunk_index:]
                for beat_id in future_chunk
            ]
            future_maximum_units = sum(
                capacity_patch_bounds_by_id[beat_id][1]
                for beat_id in future_ids
            )
            minimum_revised_chunk_units = max(
                minimum_revised_chunk_units,
                minimum_complete_units
                - unchanged_complete_units
                - revised_prior_target_units
                - future_maximum_units,
            )
            patch_constraints = []
            for beat_id in chunk_ids:
                minimum_revised_units, maximum_revised_units = (
                    capacity_patch_bounds_by_id[beat_id]
                )
                current_type = str(
                    current_by_id[beat_id].get("type") or ""
                )
                decision_action = str(
                    decision_by_id[beat_id].get("action") or ""
                )
                (
                    required_type,
                    required_support,
                    preserve_text_exactly,
                ) = _capacity_patch_required_semantics(
                    current_by_id[beat_id], decision_by_id[beat_id]
                )
                patch_constraints.append(
                    {
                        "beat_id": beat_id,
                        "previous_beat_id": previous_current_id.get(beat_id),
                        "adjacent_merge_allowed": bool(merge_target_by_id[beat_id]),
                        "allowed_merge_target_id": (
                            str(merge_target_by_id[beat_id] or "")
                        ),
                        "adjacent_merge_required": False,
                        "executor_joint_merge_required": (
                            beat_id in joint_group_by_member
                        ),
                        "adjacent_merge_recommended": (
                            bool(merge_target_by_id[beat_id])
                            and float(
                                infeasible_by_id.get(beat_id, {}).get(
                                    "shortfall", 0.0
                                )
                            )
                            > 0.0
                            and float(
                                infeasible_by_id.get(
                                    str(merge_target_by_id[beat_id]), {},
                                ).get("shortfall", 0.0)
                            )
                            > 0.0
                            and (
                                _spoken_units(
                                    str(
                                        current_by_id[
                                            str(merge_target_by_id[beat_id])
                                        ].get("text")
                                        or ""
                                    )
                                    + str(current_by_id[beat_id].get("text") or ""),
                                    request.language,
                                )
                                <= 12
                                or capacity_analysis_kind
                                == "global_unique_shot_scarcity"
                            )
                        ),
                        "current_type": current_type,
                        "required_beat_type": required_type,
                        "preserve_text_exactly": preserve_text_exactly,
                        "decision_action": decision_action,
                        "duration_redistribution_sink": bool(
                            decision_by_id[beat_id].get(
                                "duration_redistribution_sink", False
                            )
                        ),
                        "minimum_additional_effective_units": int(
                            decision_by_id[beat_id].get(
                                "minimum_additional_effective_units", 0
                            )
                            or 0
                        ),
                        "minimum_revised_effective_units": minimum_revised_units,
                        "maximum_revised_effective_units": maximum_revised_units,
                        "minimum_readable_retained_effective_units": (
                            MIN_READABLE_CAPACITY_PATCH_UNITS
                        ),
                        "retention_is_acoustically_valid": (
                            maximum_revised_units
                            >= MIN_READABLE_CAPACITY_PATCH_UNITS
                        ),
                        "frozen_carrier_merge": (
                            {
                                "executor_managed": True,
                                "carrier_beat_id": frozen_merge_by_target[beat_id][
                                    "carrier_beat_id"
                                ],
                                "direction": frozen_merge_by_target[beat_id]["direction"],
                                "carrier_text": frozen_merge_by_target[beat_id][
                                    "carrier_text"
                                ],
                                "minimum_clause_effective_units": (
                                    frozen_merge_by_target[beat_id][
                                        "minimum_clause_effective_units"
                                    ]
                                ),
                                "maximum_clause_effective_units": (
                                    frozen_merge_by_target[beat_id][
                                        "maximum_clause_effective_units"
                                    ]
                                ),
                                "required_route_union": frozen_merge_by_target[beat_id][
                                    "required_route_union"
                                ],
                                "required_visual_support_requirement": (
                                    frozen_merge_by_target[beat_id][
                                        "required_visual_support_requirement"
                                    ]
                                ),
                            }
                            if beat_id in frozen_merge_by_target
                            else None
                        ),
                        "joint_conflict_rewrite": (
                            {
                                "executor_managed": True,
                                "role": (
                                    "merged_away"
                                    if beat_id in joint_group_by_merged
                                    else "retained_combined"
                                ),
                                "merged_away_beat_id": joint_group_by_member[beat_id][
                                    "merged_away_beat_id"
                                ],
                                "retained_beat_id": joint_group_by_member[beat_id][
                                    "retained_beat_id"
                                ],
                                "direction": joint_group_by_member[beat_id]["direction"],
                                "minimum_combined_effective_units": (
                                    joint_group_by_member[beat_id][
                                        "minimum_combined_effective_units"
                                    ]
                                ),
                                "maximum_combined_effective_units": (
                                    joint_group_by_member[beat_id][
                                        "maximum_combined_effective_units"
                                    ]
                                ),
                                "required_route_union": joint_group_by_member[beat_id][
                                    "required_route_union"
                                ],
                                "required_visual_support_requirement": (
                                    joint_group_by_member[beat_id][
                                        "required_visual_support_requirement"
                                    ]
                                ),
                                "required_evidence_refs": joint_group_by_member[beat_id][
                                    "required_evidence_refs"
                                ],
                            }
                            if beat_id in joint_group_by_member
                            else None
                        ),
                        "current_visual_support_requirement": str(
                            current_by_id[beat_id].get(
                                "visual_support_requirement"
                            )
                            or ""
                        ),
                        "required_visual_support_requirement": required_support,
                    }
                )
            model_payload = {
                    "prompt_version": CAPACITY_PATCH_PROMPT_VERSION,
                    "request": _planning_request_payload(
                        request,
                        effective_required_source_ids=effective_required_source_ids,
                    ),
                    "editorial_brief": dict(brief),
                    "chunk_index": chunk_index,
                    "chunk_count": len(target_chunks),
                    "critic_feedback": list(critic_feedback),
                    "narration_voice_contract": dict(
                        (capacity_context.get("hard_constraints") or {}).get(
                            "narration_voice_contract", {}
                        )
                    ),
                    "script_adaptation_authority": dict(
                        (capacity_context.get("hard_constraints") or {}).get(
                            "script_adaptation_authority", {}
                        )
                    ),
                    "material_feedback_decisions": [
                        decision_by_id[beat_id] for beat_id in chunk_ids
                    ],
                    "current_beats": [current_by_id[beat_id] for beat_id in chunk_ids],
                    "patch_constraints": patch_constraints,
                    "duration_budget": {
                        "measurement": (
                            "isalnum characters at 4.2 units/second for zh; "
                            "whitespace-delimited words at 2.4 words/second otherwise"
                        ),
                        "current_complete_plan_effective_units": current_complete_units,
                        "current_chunk_effective_units": current_chunk_units,
                        "minimum_revised_complete_plan_effective_units": (
                            minimum_complete_units
                        ),
                        "maximum_complete_plan_effective_unit_loss": (
                            maximum_complete_unit_loss
                        ),
                        "complete_plan_effective_unit_loss_spent_by_prior_chunks": (
                            cumulative_complete_unit_loss
                        ),
                        "remaining_complete_plan_effective_unit_loss": (
                            maximum_complete_unit_loss
                            - cumulative_complete_unit_loss
                        ),
                        "minimum_revised_chunk_effective_units": (
                            minimum_revised_chunk_units
                        ),
                    },
                    "capacity_rows": [
                        infeasible_by_id.get(beat_id, {"beat_id": beat_id})
                        for beat_id in chunk_ids
                    ],
                    "source_evidence_capacity": [
                        projection_by_source[source_id]
                        for source_id in sorted(source_ids)
                        if source_id in projection_by_source
                    ],
                }
            cache_input_fingerprint = _planning_checkpoint_input_fingerprint(
                self.backend,
                task="autonomous_evidence_capacity_beat_patch_chunk",
                payload=model_payload,
            )
            checkpoint_path = (
                checkpoint_dir
                / CAPACITY_PATCH_PROMPT_VERSION
                / f"patch_chunk_{chunk_index:03d}_attempt_{attempt:03d}.json"
                if checkpoint_dir is not None
                else None
            )
            generated: Mapping[str, Any] | None = None
            if checkpoint_path is not None and checkpoint_path.is_file():
                cached = load_json(checkpoint_path)
                if (
                    isinstance(cached, Mapping)
                    and cached.get("prompt_version") == CAPACITY_PATCH_PROMPT_VERSION
                    and cached.get("input_fingerprint") == cache_input_fingerprint
                    and isinstance(cached.get("response"), Mapping)
                ):
                    generated = dict(cached["response"])
            if generated is None:
                generated = self.backend.infer_json(
                    task="autonomous_evidence_capacity_beat_patch_chunk",
                    system_prompt=_CAPACITY_PATCH_PROMPT,
                    user_payload=model_payload,
                    response_schema=_provider_compatible_schema(
                        _capacity_beat_patch_response_schema()
                    ),
                )
                if checkpoint_path is not None:
                    checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
                    write_json_atomic(
                        checkpoint_path,
                        {
                            "schema_version": "1.0.0",
                            "prompt_version": CAPACITY_PATCH_PROMPT_VERSION,
                            "input_fingerprint": cache_input_fingerprint,
                            "response": dict(generated),
                        },
                    )
            Draft202012Validator(_capacity_beat_patch_response_schema()).validate(
                dict(generated)
            )
            for value in generated["patches"]:
                beat_id = str(value.get("beat_id") or "")
                _validate_capacity_patch_visual_anchors(
                    value,
                    context=f"capacity patch beat {beat_id or '<missing>'}",
                )
            returned = [str(value.get("beat_id") or "") for value in generated["patches"]]
            if returned != chunk_ids:
                raise ValueError(
                    "capacity patch chunk changed beat IDs or order: "
                    f"expected {chunk_ids}, received {returned}"
                )
            constraint_by_id = {
                str(value["beat_id"]): value for value in patch_constraints
            }
            all_constraint_by_id.update(constraint_by_id)
            for value in generated["patches"]:
                beat_id = str(value.get("beat_id") or "")
                decision = decision_by_id[beat_id]
                constraint = constraint_by_id[beat_id]
                required_type = str(constraint.get("required_beat_type") or "")
                returned_type = str(value.get("type") or required_type)
                if returned_type != required_type:
                    raise ValueError(
                        "capacity patch changed required beat type: "
                        f"{beat_id}:{returned_type!r}!={required_type!r}"
                    )
                required_support = constraint.get(
                    "required_visual_support_requirement"
                )
                if required_support is not None and str(
                    value.get("visual_support_requirement") or ""
                ) != str(required_support):
                    raise ValueError(
                        "capacity patch changed required visual support: "
                        f"{beat_id}"
                    )
                merge_target = str(value.get("merge_into_beat_id") or "").strip()
                if bool(constraint.get("preserve_text_exactly", False)):
                    if merge_target:
                        raise ValueError(
                            "exact-text semantic reclassification may not merge: "
                            + beat_id
                        )
                    if str(value.get("text") or "") != str(
                        current_by_id[beat_id].get("text") or ""
                    ):
                        raise ValueError(
                            "exact-text semantic reclassification changed narration: "
                            + beat_id
                        )
                if bool(decision.get("duration_redistribution_sink", False)) and merge_target:
                    raise ValueError(
                        "duration redistribution sink may not be merged away: "
                        + beat_id
                    )
                frozen_window = frozen_merge_by_target.get(beat_id)
                if frozen_window is not None and merge_target:
                    raise ValueError(
                        "frozen carrier merge is executor-managed; model merge target "
                        "must be empty: " + beat_id
                    )
                joint_group = joint_group_by_member.get(beat_id)
                if joint_group is not None:
                    if merge_target:
                        raise ValueError(
                            "joint conflict rewrite is executor-managed; model merge target "
                            "must be empty: " + beat_id
                        )
                    required_route = {
                        str(source_id)
                        for source_id in joint_group["required_route_union"]
                    }
                    returned_route = {
                        str(source_id)
                        for source_id in value.get("allowed_source_ids", ())
                    }
                    if returned_route != required_route:
                        raise ValueError(
                            "joint conflict rewrite must retain the exact route union: "
                            + beat_id
                        )
                    required_support = str(
                        joint_group["required_visual_support_requirement"]
                    )
                    if str(value.get("visual_support_requirement") or "") != (
                        required_support
                    ):
                        raise ValueError(
                            "joint conflict rewrite changed required visual support: "
                            + beat_id
                        )
                    required_refs = {
                        str(ref) for ref in joint_group["required_evidence_refs"]
                    }
                    returned_refs = {
                        str(ref) for ref in value.get("evidence_refs", ())
                    }
                    if not required_refs.issubset(returned_refs):
                        raise ValueError(
                            "joint conflict rewrite dropped required evidence: " + beat_id
                        )
                if bool(constraint.get("adjacent_merge_required", False)) and (
                    merge_target
                    != str(constraint.get("allowed_merge_target_id") or "")
                ):
                    raise ValueError(
                        "joint conflict rewrite did not apply its required merge: "
                        f"{beat_id}->{constraint.get('allowed_merge_target_id')}"
                    )
                if merge_target:
                    if (
                        not bool(constraint.get("adjacent_merge_allowed", False))
                        or merge_target
                        != str(constraint.get("allowed_merge_target_id") or "")
                    ):
                        raise ValueError(
                            "capacity patch used an unauthorized adjacent merge: "
                            f"{beat_id}->{merge_target}"
                        )
                    continue
                revised_units = _spoken_units(
                    str(value.get("text") or ""), request.language
                )
                minimum_units = int(
                    constraint_by_id[beat_id]["minimum_revised_effective_units"]
                )
                maximum_units = int(
                    constraint_by_id[beat_id]["maximum_revised_effective_units"]
                )
                if not minimum_units <= revised_units <= maximum_units:
                    raise ValueError(
                        "capacity patch revised units outside hard real-capacity "
                        f"bounds: beat={beat_id}, revised={revised_units}, "
                        f"minimum={minimum_units}, maximum={maximum_units}"
                    )
                if revised_units < MIN_READABLE_CAPACITY_PATCH_UNITS:
                    raise ValueError(
                        "capacity patch retained beat is below the minimum readable "
                        f"narration size: beat={beat_id}, revised={revised_units}, "
                        f"minimum_readable={MIN_READABLE_CAPACITY_PATCH_UNITS}; "
                        "reroute before rewriting or use a "
                        "structured adjacent merge"
                    )
                if frozen_window is not None:
                    required_route = {
                        str(source_id)
                        for source_id in frozen_window["required_route_union"]
                    }
                    returned_route = {
                        str(source_id)
                        for source_id in value.get("allowed_source_ids", ())
                    }
                    if required_route != returned_route:
                        raise ValueError(
                            "frozen carrier patch route must exactly match the executor union: "
                            + beat_id
                        )
                    required_support = str(
                        frozen_window["required_visual_support_requirement"]
                    )
                    if str(value.get("visual_support_requirement") or "") != (
                        required_support
                    ):
                        raise ValueError(
                            "frozen carrier patch changed required visual support: "
                            + beat_id
                        )
            revised_chunk_units = _spoken_units(
                " ".join(
                    str(value.get("text") or "")
                    for value in generated["patches"]
                ),
                request.language,
            )
            if revised_chunk_units < minimum_revised_chunk_units:
                raise ValueError(
                    "capacity patch chunk overspent cumulative narration budget: "
                    f"chunk={chunk_index}, revised_units={revised_chunk_units}, "
                    f"minimum_units={minimum_revised_chunk_units}, "
                    f"deficit={minimum_revised_chunk_units - revised_chunk_units}; "
                    "add natural evidence-grounded narration to retained beats"
                )
            cumulative_complete_unit_loss += (
                current_chunk_units - revised_chunk_units
            )
            revised_prior_target_units += revised_chunk_units
            for value in generated["patches"]:
                patch = dict(value)
                beat_id = str(patch["beat_id"])
                patch["type"] = str(
                    patch.get("type")
                    or all_constraint_by_id[beat_id]["required_beat_type"]
                )
                allowed = [str(source_id) for source_id in patch["allowed_source_ids"]]
                if not allowed or any(source_id not in valid_source_ids for source_id in allowed):
                    raise ValueError(
                        f"capacity patch beat {beat_id} selected an invalid source route"
                    )
                refs = [str(value) for value in patch["evidence_refs"]]
                if any(value not in evidence_owner for value in refs):
                    raise ValueError(
                        f"capacity patch beat {beat_id} cited unknown transcript evidence"
                    )
                if any(evidence_owner[value] not in allowed for value in refs):
                    raise ValueError(
                        f"capacity patch beat {beat_id} cited evidence outside its new route"
                    )
                patches[beat_id] = patch

        _validate_capacity_patch_retained_text(patches)
        patch_chunks = {
            beat_id: chunk_index
            for chunk_index, chunk_ids in enumerate(target_chunks)
            for beat_id in chunk_ids
        }
        merged_away: dict[str, str] = {}
        for beat_id, patch in patches.items():
            merge_target = str(patch.get("merge_into_beat_id") or "").strip()
            if not merge_target:
                continue
            constraint = all_constraint_by_id[beat_id]
            if (
                not bool(constraint.get("adjacent_merge_allowed", False))
                or merge_target
                != str(constraint.get("allowed_merge_target_id") or "")
            ):
                raise ValueError(
                    "capacity patch merge was not explicitly authorized by its "
                    f"constraint: {beat_id}->{merge_target}"
                )
            if merge_target not in patches:
                raise ValueError(
                    f"capacity patch merge target is not patched: {beat_id}->{merge_target}"
                )
            joint_group = joint_group_by_merged.get(beat_id)
            if (
                joint_group is not None
                and abs(
                    current_positions.get(merge_target, -100)
                    - current_positions.get(beat_id, 100)
                )
                != 1
            ):
                raise ValueError(
                    "joint conflict rewrite companion must remain exactly adjacent: "
                    f"{beat_id}->{merge_target}"
                )
            if (
                joint_group is None
                and current_positions.get(merge_target, -2) + 1
                != current_positions.get(beat_id, -1)
            ):
                raise ValueError(
                    f"capacity patch may merge only into the immediately previous beat: "
                    f"{beat_id}->{merge_target}"
                )
            if patch_chunks.get(merge_target) != patch_chunks.get(beat_id):
                raise ValueError(
                    f"capacity patch may not merge across bounded chunks: "
                    f"{beat_id}->{merge_target}"
                )
            if str(patches[merge_target].get("merge_into_beat_id") or "").strip():
                raise ValueError("capacity patch does not allow chained beat merges")
            if joint_group is not None and merge_target != str(
                joint_group["retained_beat_id"]
            ):
                raise ValueError(
                    "joint conflict rewrite changed its retained beat: "
                    f"{beat_id}->{merge_target}"
                )
            if any(
                str(decision_by_id[value].get("action") or "")
                not in {"adapt_script", "acquire_and_adapt"}
                for value in (merge_target, beat_id)
            ):
                raise ValueError(
                    "capacity patch merge requires adaptation authority for both beats"
                )
            required_route = {
                str(source_id)
                for value in (merge_target, beat_id)
                for source_id in (
                    *current_by_id[value].get("allowed_source_ids", ()),
                    *decision_by_id[value].get("target_source_ids", ()),
                )
            }
            target_route = {
                str(source_id)
                for source_id in patches[merge_target]["allowed_source_ids"]
            }
            if not required_route.issubset(target_route):
                raise ValueError(
                    "capacity patch merged beat must retain the union of both hard routes: "
                    f"{beat_id}->{merge_target}"
                )
            merged_away[beat_id] = merge_target

        joint_companion_updates: dict[str, dict[str, Any]] = {}
        for merged_id, group in joint_group_by_merged.items():
            retained_id = str(group["retained_beat_id"])
            if merged_id in merged_away or retained_id in merged_away:
                raise ValueError("joint conflict rewrite overlaps another merge")
            if patch_chunks.get(merged_id) != patch_chunks.get(retained_id):
                raise ValueError(
                    "joint conflict rewrite may not cross bounded chunks: "
                    f"{merged_id}->{retained_id}"
                )
            merged_patch = patches[merged_id]
            retained_patch = patches[retained_id]
            if any(
                str(value.get("merge_into_beat_id") or "").strip()
                for value in (merged_patch, retained_patch)
            ):
                raise ValueError(
                    "joint conflict rewrite model merge targets must remain empty"
                )
            direction = str(group["direction"])
            if direction == "target_into_next":
                combined_text = (
                    str(merged_patch["text"]).strip()
                    + " "
                    + str(retained_patch["text"]).strip()
                )
            elif direction == "target_into_previous":
                combined_text = (
                    str(retained_patch["text"]).strip()
                    + " "
                    + str(merged_patch["text"]).strip()
                )
            else:
                raise ValueError("joint conflict rewrite direction is invalid")
            combined_units = _spoken_units(combined_text, request.language)
            minimum_units = int(group["minimum_combined_effective_units"])
            maximum_units = int(group["maximum_combined_effective_units"])
            if not minimum_units <= combined_units <= maximum_units:
                raise ValueError(
                    "joint conflict rewrite combined units outside hard bounds: "
                    f"{merged_id}->{retained_id}:{combined_units} not in "
                    f"[{minimum_units},{maximum_units}]"
                )
            required_route = list(
                dict.fromkeys(
                    str(value) for value in group["required_route_union"]
                )
            )
            minimum_distinct_source_count = max(
                _validated_route_minimum_distinct_source_count(
                    current_by_id[member_id], require_true_multi_source=False
                )
                for member_id in (retained_id, merged_id)
            )
            if minimum_distinct_source_count > len(required_route):
                raise ValueError(
                    "joint conflict merge lost the hard distinct-source route: "
                    + retained_id
                )
            evidence_refs = list(
                dict.fromkeys(
                    [
                        *(str(value) for value in retained_patch["evidence_refs"]),
                        *(str(value) for value in merged_patch["evidence_refs"]),
                    ]
                )
            )
            visual_requirements = _merge_capacity_visual_requirements(
                (
                    retained_patch["visual_requirements"],
                    merged_patch["visual_requirements"],
                ),
                context=f"joint conflict merge {merged_id}->{retained_id}",
            )
            joint_companion_updates[retained_id] = {
                "text": combined_text,
                "entities": {
                    key: list(
                        dict.fromkeys(
                            str(value)
                            for member_id in (retained_id, merged_id)
                            for value in (
                                current_by_id[member_id].get("entities", {}).get(
                                    key, ()
                                )
                                if isinstance(
                                    current_by_id[member_id].get("entities"), Mapping
                                )
                                else ()
                            )
                            if str(value)
                        )
                    )
                    for key in ("people", "locations", "events")
                },
                "visual_requirements": visual_requirements,
                "visual_support_requirement": str(
                    group["required_visual_support_requirement"]
                ),
                "routing_mode": (
                    "multi_source" if len(required_route) > 1 else "exclusive"
                ),
                "allowed_source_ids": required_route,
                "minimum_distinct_source_count": minimum_distinct_source_count,
                "forbidden_source_ids": [
                    source_id
                    for source_id in all_source_ids
                    if source_id not in set(required_route)
                ],
                "routing_rationale": (
                    str(retained_patch["routing_rationale"])
                    + "; "
                    + str(merged_patch["routing_rationale"])
                    + "; executor applied the authorized joint conflict merge"
                ),
                "evidence_refs": evidence_refs,
            }
            merged_away[merged_id] = retained_id

        frozen_carrier_updates: dict[str, dict[str, Any]] = {}
        for target_id, window in frozen_merge_by_target.items():
            target_patch = patches[target_id]
            carrier_id = str(window["carrier_beat_id"])
            carrier_row = current_by_id[carrier_id]
            clause = str(target_patch["text"]).strip()
            carrier_text = str(carrier_row.get("text") or "")
            if str(window["direction"]) == "target_before_carrier":
                combined_text = clause + " " + carrier_text
            else:
                combined_text = carrier_text + " " + clause
            carrier_units = _spoken_units(carrier_text, request.language)
            clause_units = _spoken_units(clause, request.language)
            combined_units = _spoken_units(combined_text, request.language)
            if combined_units != carrier_units + clause_units or combined_units > 33:
                raise ValueError(
                    "frozen carrier merge exceeds the deterministic prose ceiling: "
                    f"{target_id}->{carrier_id}"
                )
            required_route = list(
                dict.fromkeys(
                    str(source_id)
                    for source_id in window["required_route_union"]
                )
            )
            carrier_refs = [
                str(value) for value in window.get("carrier_evidence_refs", ())
            ]
            evidence_refs = list(
                dict.fromkeys(
                    [*carrier_refs, *(str(value) for value in target_patch["evidence_refs"])]
                )
            )
            if not evidence_refs or any(value not in evidence_owner for value in evidence_refs):
                raise ValueError(
                    "frozen carrier merge has invalid combined evidence: " + target_id
                )
            if any(
                evidence_owner[value] not in required_route for value in evidence_refs
            ):
                raise ValueError(
                    "frozen carrier merge evidence falls outside its route: " + target_id
                )
            carrier_requirements = carrier_row.get("visual_requirements", {})
            target_requirements = target_patch.get("visual_requirements", {})
            visual_requirements = _merge_capacity_visual_requirements(
                (carrier_requirements, target_requirements),
                context=f"frozen carrier merge {target_id}->{carrier_id}",
            )
            frozen_carrier_updates[carrier_id] = {
                "text": combined_text,
                "entities": {
                    key: list(
                        dict.fromkeys(
                            [
                                *(
                                    str(value)
                                    for value in (
                                        carrier_row.get("entities", {}).get(key, ())
                                        if isinstance(
                                            carrier_row.get("entities"), Mapping
                                        )
                                        else ()
                                    )
                                    if str(value)
                                ),
                                *(
                                    str(value)
                                    for value in (
                                        current_by_id[target_id]
                                        .get("entities", {})
                                        .get(key, ())
                                        if isinstance(
                                            current_by_id[target_id].get("entities"),
                                            Mapping,
                                        )
                                        else ()
                                    )
                                    if str(value)
                                ),
                            ]
                        )
                    )
                    for key in ("people", "locations", "events")
                },
                "visual_requirements": visual_requirements,
                "visual_support_requirement": str(
                    window["required_visual_support_requirement"]
                ),
                "routing_mode": (
                    "multi_source" if len(required_route) > 1 else "exclusive"
                ),
                "allowed_source_ids": required_route,
                "minimum_distinct_source_count": max(
                    _validated_route_minimum_distinct_source_count(
                        carrier_row, require_true_multi_source=False
                    ),
                    _validated_route_minimum_distinct_source_count(
                        current_by_id[target_id],
                        require_true_multi_source=False,
                    ),
                ),
                "forbidden_source_ids": [
                    source_id
                    for source_id in all_source_ids
                    if source_id not in required_route
                ],
                "routing_rationale": (
                    str(target_patch["routing_rationale"])
                    + "; executor combined the bounded clause with the exact "
                    "accepted adjacent carrier"
                ),
                "evidence_refs": evidence_refs,
            }
            merged_away[target_id] = carrier_id

        merged: list[dict[str, Any]] = []
        for current_row in current_rows:
            beat_id = str(current_row["beat_id"])
            if beat_id in merged_away:
                continue
            frozen_update = frozen_carrier_updates.get(beat_id)
            if frozen_update is not None:
                merged.append({**current_row, **frozen_update})
                continue
            joint_update = joint_companion_updates.get(beat_id)
            if joint_update is not None:
                merged.append({**current_row, **joint_update})
                continue
            patch = patches.get(beat_id)
            if patch is None:
                merged.append(current_row)
                continue
            decision = decision_by_id[beat_id]
            action = str(decision.get("action") or "")
            if action == "reclassify_support":
                if str(patch["text"]) != str(current_row["text"]):
                    raise ValueError(
                        "support-only capacity patch changed narration text:" + beat_id
                    )
                if patch["visual_support_requirement"] != "contextual_support_allowed":
                    raise ValueError(
                        "support-only capacity patch did not select contextual support:"
                        + beat_id
                    )
            minimum_distinct_source_count = (
                _validated_route_minimum_distinct_source_count(
                    current_row, require_true_multi_source=False
                )
            )
            if minimum_distinct_source_count > len(patch["allowed_source_ids"]):
                raise ValueError(
                    "capacity patch lost the hard distinct-source route:" + beat_id
                )
            merged.append(
                {
                    **current_row,
                    "text": str(patch["text"]),
                    "type": str(patch["type"]),
                    "visual_requirements": dict(patch["visual_requirements"]),
                    "visual_support_requirement": str(
                        patch["visual_support_requirement"]
                    ),
                    "routing_mode": (
                        "multi_source"
                        if len(patch["allowed_source_ids"]) > 1
                        else "exclusive"
                    ),
                    "allowed_source_ids": list(patch["allowed_source_ids"]),
                    "minimum_distinct_source_count": (
                        minimum_distinct_source_count
                    ),
                    "forbidden_source_ids": [
                        source_id
                        for source_id in all_source_ids
                        if source_id not in patch["allowed_source_ids"]
                    ],
                    "routing_rationale": str(patch["routing_rationale"]),
                    "evidence_refs": list(patch["evidence_refs"]),
                }
            )
        for row in merged:
            requirements = row.get("visual_requirements")
            if not isinstance(requirements, Mapping) or not (
                "required_entity_anchors" in requirements
                or "required_action_anchors" in requirements
            ):
                continue
            _validate_capacity_patch_visual_anchors(
                row,
                context=f"merged capacity plan beat {row.get('beat_id') or '<missing>'}",
            )
        merged_by_id = {
            str(value.get("beat_id") or ""): value for value in merged
        }
        for row in merged:
            row.setdefault("minimum_distinct_source_count", 1)
            _validated_route_minimum_distinct_source_count(
                row, require_true_multi_source=False
            )
        for beat_id, decision in decision_by_id.items():
            resolved_id = merged_away.get(beat_id, beat_id)
            resolved = merged_by_id.get(resolved_id)
            if not isinstance(resolved, Mapping):
                raise ValueError(
                    "capacity patch adaptation obligation lost its resolved beat: "
                    f"{beat_id}->{resolved_id}"
                )
            obligation_issues = _material_adaptation_obligation_issues(
                decision,
                current_text=str(current_by_id[beat_id].get("text") or ""),
                revised_text=str(resolved.get("text") or ""),
            )
            if obligation_issues:
                raise ValueError(
                    "capacity patch did not satisfy adaptation obligation: "
                    + "; ".join(obligation_issues)
                )
        result = {
            "editorial_brief": dict(brief),
            "title": str(current.get("title") or brief["central_question"]),
            "thesis": str(current.get("thesis") or brief["desired_takeaway"]),
            "chapters": [dict(value) for value in current.get("chapters", ())],
            "beats": merged,
            "attempt": attempt,
        }
        Draft202012Validator(autonomous_plan_response_schema()).validate(result)
        return result

    def _generate_authority_bounded_plan(
        self,
        request: AutonomousEditRequest,
        brief: Mapping[str, Any],
        projection: Sequence[Mapping[str, Any]],
        *,
        evidence: Sequence[SourceEvidencePack],
        attempt: int,
        critic_feedback: Sequence[str],
        reference_script: str,
        adaptation_authority: Mapping[str, Any] | None,
        reference_beats: Sequence[Mapping[str, Any]] | None,
        planning_checkpoint_dir: str,
        progress_resume_identity: Mapping[str, Any] | None,
        capacity_context: Mapping[str, Any] | None = None,
        effective_required_source_ids: Sequence[str] | None = None,
        content_contract: Mapping[str, Any],
        canonical_base_artifact: Mapping[str, Any] | None,
        current_canonical_artifact: Mapping[str, Any] | None,
        existing_lineage_artifact: Mapping[str, Any] | None,
        previous_factuality_report: Mapping[str, Any] | None,
    ) -> Mapping[str, Any]:
        """Diagnose with Planning, revise with Writer, then align immutable text.

        The former adaptive and capacity-patch implementations remain below as
        audit-only legacy code.  Active dispatch enters only this authority
        boundary; Planning never receives a response schema containing prose.
        """

        del adaptation_authority, reference_beats, planning_checkpoint_dir
        del progress_resume_identity
        evidence_rows: list[dict[str, Any]] = []
        for pack in evidence:
            for row in pack.segments:
                qualified_id = str(row.get("qualified_id") or "")
                if qualified_id:
                    evidence_rows.append(
                        {
                            "evidence_id": qualified_id,
                            "source_id": pack.source_id,
                            "kind": "transcript_segment",
                            "text": str(row.get("text") or ""),
                            "start": row.get("start"),
                            "end": row.get("end"),
                        }
                    )
            for row in pack.shots:
                qualified_id = str(row.get("qualified_id") or "")
                if qualified_id:
                    evidence_rows.append(
                        {
                            "evidence_id": qualified_id,
                            "source_id": pack.source_id,
                            "kind": "verified_shot",
                            "description": str(row.get("description") or ""),
                            "start": row.get("start"),
                            "end": row.get("end"),
                        }
                    )
        if self._research_context is not None:
            evidence_rows.extend(research_evidence_rows(self._research_context))
        evidence_ids = tuple(row["evidence_id"] for row in evidence_rows)
        contract_claims, production_constraints = split_narration_contract_claims(
            tuple(
                dict(value)
                for value in content_contract.get("must_preserve_facts", ())
                if isinstance(value, Mapping)
            ),
            project_brief=request.instruction,
        )
        contract_entities = tuple(
            str(value.get("name") or "")
            for value in content_contract.get("entities_and_places", ())
            if isinstance(value, Mapping) and str(value.get("name") or "")
        )
        raw_base_chapters = tuple(
            dict(value)
            for value in (
                canonical_base_artifact.get("chapter_structure", ())
                if isinstance(canonical_base_artifact, Mapping)
                else ()
            )
            if isinstance(value, Mapping)
        )
        base_chapters = project_spoken_chapter_structure(
            raw_base_chapters,
            contract_claims,
        )
        base_text = (
            str(canonical_base_artifact.get("full_text") or "")
            if isinstance(canonical_base_artifact, Mapping)
            else reference_script
        )
        if not base_text:
            raise NarrationAuthorityError("canonical narration base is empty")
        base_hash = hashlib.sha256(base_text.encode("utf-8")).hexdigest()
        if (
            isinstance(canonical_base_artifact, Mapping)
            and (
                canonical_base_artifact.get("narration_id")
                != "canonical_narration_base"
                or canonical_base_artifact.get("full_text_sha256") != base_hash
            )
        ):
            raise NarrationAuthorityError(
                "canonical narration base identity/hash mismatch"
            )
        artifact_claims, _artifact_constraints = split_narration_contract_claims(
            tuple(
                dict(value)
                for value in (
                    canonical_base_artifact.get("required_claims", ())
                    if isinstance(canonical_base_artifact, Mapping)
                    else ()
                )
                if isinstance(value, Mapping)
            ),
            project_brief=request.instruction,
        )
        artifact_entities = tuple(
            str(value)
            for value in (
                canonical_base_artifact.get("required_entities", ())
                if isinstance(canonical_base_artifact, Mapping)
                else ()
            )
            if str(value)
        )
        base_narration_units: Sequence[Mapping[str, Any]] | None = None
        if (
            isinstance(canonical_base_artifact, Mapping)
            and isinstance(canonical_base_artifact.get("narration_units"), list)
        ):
            raw_base_units = canonical_base_artifact["narration_units"]
            if raw_base_units and all(
                isinstance(value, Mapping)
                and {"narration_unit_id", "start_char", "end_char", "text"}
                <= set(value)
                for value in raw_base_units
            ):
                # Compatibility for v1 sidecars emitted before the producer
                # serialized canonical authority field names. The adapter is
                # exact-span/hash validated and the successful plan rewrites
                # the base artifact in canonical form.
                base_narration_units = bind_v1_authoring_narration_units(
                    base_text,
                    raw_base_units,
                )
            else:
                base_narration_units = raw_base_units
        base = canonical_from_text(
            base_text,
            language=request.language,
            narration_id="canonical_narration_base",
            required_claims=artifact_claims or contract_claims,
            required_entities=artifact_entities or contract_entities or tuple(
                str(value) for value in request.script_anchor_claims
                if str(value).strip()
            ),
            chapter_structure=base_chapters or tuple(
                dict(value) for value in (
                    capacity_context.get("current_plan", {}).get("chapters", ())
                    if isinstance(capacity_context, Mapping)
                    and isinstance(capacity_context.get("current_plan"), Mapping)
                    else ()
                )
                if isinstance(value, Mapping)
            ),
            parent_artifact={
                **(
                    dict(canonical_base_artifact.get("parent_artifact") or {})
                    if isinstance(canonical_base_artifact, Mapping)
                    and isinstance(
                        canonical_base_artifact.get("parent_artifact"), Mapping
                    )
                    else {}
                ),
                "artifact_kind": str(
                    (
                        canonical_base_artifact.get("parent_artifact", {}).get(
                            "artifact_kind"
                        )
                        if isinstance(canonical_base_artifact, Mapping)
                        and isinstance(
                            canonical_base_artifact.get("parent_artifact"), Mapping
                        )
                        else None
                    )
                    or "global_naturalness_edit"
                ),
                "full_text_sha256": base_hash,
            },
            narration_units=base_narration_units,
        )
        from .planning_gap_repair import effective_projection, carry_projection
        validation_base = effective_projection(base, current_canonical_artifact)
        revision_parent = validation_base
        existing_lineage: Mapping[str, Any] | None = None
        capacity_unit_authority: dict[str, Any] | None = None
        single_pass_full_document_rewrite = bool(
            isinstance(capacity_context, Mapping)
            and capacity_context.get("narration_rewrite_mode")
            == "single_pass_full_document_naturalness"
        )
        unified_script_rewrite_required = (
            requires_writer_owned_full_document_rewrite(reference_script)
        )
        authority_full_document_rewrite = bool(
            single_pass_full_document_rewrite
            or unified_script_rewrite_required
        )
        resume_revised_canonical = (
            capacity_context is None
            and isinstance(current_canonical_artifact, Mapping)
            and current_canonical_artifact.get("full_text_sha256") != base.full_text_sha256
        )
        if capacity_context is not None or resume_revised_canonical:
            if (
                not isinstance(current_canonical_artifact, Mapping)
                or not isinstance(existing_lineage_artifact, Mapping)
            ):
                raise NarrationAuthorityError(
                    "capacity narration revision requires current canonical final and lineage"
                )
            current_id = str(
                current_canonical_artifact.get("narration_id") or ""
            )
            current_text = str(
                current_canonical_artifact.get("full_text") or ""
            )
            current_hash = hashlib.sha256(current_text.encode("utf-8")).hexdigest()
            current_provenance = current_canonical_artifact.get(
                "generation_provenance"
            )
            if (
                not current_id
                or (capacity_context is not None and current_text != reference_script)
                or current_canonical_artifact.get("full_text_sha256")
                != current_hash
                or not isinstance(current_provenance, Mapping)
                or current_provenance.get("authoritative_writer")
                != "Naturalness Finalizer"
                or current_provenance.get("planning_authored_text") is not False
            ):
                raise NarrationAuthorityError(
                    "capacity narration parent is not the validated canonical final"
                )
            validate_narration_lineage(
                existing_lineage_artifact,
                expected_final_id=current_id,
                expected_final_sha256=current_hash,
            )
            revision_parent = canonical_from_text(
                current_text,
                language=request.language,
                narration_id=current_id,
                required_claims=validation_base.required_claims,
                required_entities=validation_base.required_entities,
                chapter_structure=base.chapter_structure,
                parent_artifact=dict(
                    current_canonical_artifact.get("parent_artifact") or {}
                ),
                narration_units=(
                    current_canonical_artifact.get("narration_units")
                    if isinstance(
                        current_canonical_artifact.get("narration_units"), list
                    )
                    else None
                ),
            )
            existing_lineage = existing_lineage_artifact
            if capacity_context is not None and not authority_full_document_rewrite:
                capacity_unit_authority = _capacity_local_revision_authority(
                    capacity_context, revision_parent
                )
        opening_repetition_review = _opening_compound_repetition_diagnostics(
            revision_parent.narration_units,
            base.required_entities,
        )
        diagnostics = {
            "attempt": attempt,
            "critic_feedback": _actionable_narration_feedback(critic_feedback),
            "capacity_context": dict(capacity_context or {}),
            "capacity_local_revision_authority": dict(
                capacity_unit_authority or {}
            ),
            "single_pass_full_document_rewrite": (
                {
                    "enabled": True,
                    "reason": str(
                        (capacity_context or {}).get("rewrite_reason")
                        or (
                            "canonical base requires Writer-owned one-line UnifiedScript "
                            "whitespace normalization"
                            if unified_script_rewrite_required
                            else ""
                        )
                        or "accepted narration is structurally valid but not natural "
                        "enough for the requested spoken-video style"
                    ),
                    "writer_call_limit": 1,
                    "subsequent_prose_rewrite_forbidden": True,
                    "preserve_supported_facts_and_entities": True,
                }
                if authority_full_document_rewrite
                else {"enabled": False}
            ),
            "planning_projection_fingerprint": fingerprint(
                [dict(value) for value in projection]
            ),
            "narration_units": [
                dict(value) for value in revision_parent.narration_units
            ],
            "audience_ready_validation": validate_audience_ready(
                revision_parent.full_text
            ),
            "opening_compound_repetition_review": opening_repetition_review,
            "hard_boundary": "planning_must_not_return_narration_prose",
        }
        authority_content_contract = _authority_content_contract_projection(
            content_contract,
            spoken_claims=contract_claims,
            production_constraints=production_constraints,
        )
        authority_content_contract["project"] = {
            **dict(authority_content_contract.get("project") or {}),
            "language": request.language,
        }
        duration_allowed_delta = max(
            3.0,
            float(request.target_duration) * NARRATION_DURATION_TOLERANCE_RATIO,
        )
        duration_is_acceptable = (
            abs(
                float(revision_parent.estimated_duration_seconds)
                - float(request.target_duration)
            )
            <= duration_allowed_delta
        )
        narration_revision_required = bool(
            capacity_context is not None
            or authority_full_document_rewrite
            or diagnostics["critic_feedback"]
            or diagnostics["audience_ready_validation"]["gate_passed"] is not True
            or opening_repetition_review["semantic_decision_required"]
            or not duration_is_acceptable
        )
        writer_units: tuple[dict[str, Any], ...] | None = None
        if not narration_revision_required:
            request_id = (
                "no_revision_visual_planning_"
                + revision_parent.full_text_sha256[:16]
            )
            revision_request = NarrationRevisionRequest(
                request_id=request_id,
                parent_narration_id=revision_parent.narration_id,
                parent_full_text_sha256=revision_parent.full_text_sha256,
                reason_kind="visual_planning_only_no_narration_revision",
                severity="low",
                scope="full_document",
                target_chapter_ids=(),
                target_unit_ids=(),
                target_claim_ids=(),
                evidence_ids=(),
                hard_constraints=(
                    "preserve_existing_sol_writer_narration_byte_exactly",
                ),
                duration_delta_required=0.0,
                visual_capacity_issue=None,
                facts_to_preserve=tuple(validation_base.required_claims),
                facts_to_correct=(),
                facts_to_add=(),
                facts_to_remove=(),
                full_rewrite_requested=False,
                failed_local_repair_attempts=0,
                provenance={
                    "decision_owner": "pipeline_revision_need_gate",
                    "planning_model_call_performed": False,
                    "narration_writer_model_call_performed": False,
                    "canonical_source": "initial_sol_narration_writer",
                    "content_truth_policy": (
                        "sol_authored_narration_trusted"
                    ),
                    "visual_evidence_policy": (
                        "classified_separately_per_visual_beat"
                    ),
                },
            )
            writer_patchset = NarrationPatchSet(
                patchset_id="writer_existing_canonical_acceptance_" + request_id,
                parent_narration_id=revision_parent.narration_id,
                parent_full_text_sha256=revision_parent.full_text_sha256,
                authoritative_writer="Narration Writer",
                triggered_by_request_id=request_id,
                revision_scope="full_document",
                patches=(),
                provenance={
                    "mode": "accept_existing_sol_writer_output",
                    "writer_output_preserved_byte_exactly": True,
                    "additional_prose_model_call_performed": False,
                },
            )
            writer_text = revision_parent.full_text
            writer_units = tuple(
                dict(value) for value in revision_parent.narration_units
            )
        else:
            revision_request = self.narration_authority.request_revision(
                parent=revision_parent,
                diagnostics=diagnostics,
                evidence_ids=evidence_ids,
                reason_kind=(
                    "single_pass_full_document_naturalness"
                    if authority_full_document_rewrite
                    else "visual_capacity_or_mapping"
                    if capacity_context is not None
                    else "audience_duration_or_semantic_revision"
                )
                + (
                    "_and_opening_redundancy_review"
                    if opening_repetition_review["semantic_decision_required"]
                    else ""
                ),
            )
            if capacity_unit_authority is not None:
                _validate_capacity_planning_revision_request(
                    revision_request, capacity_unit_authority
                )
            if authority_full_document_rewrite and (
                revision_request.scope != "full_document"
                or not revision_request.full_rewrite_requested
                or revision_request.target_unit_ids
                or revision_request.target_chapter_ids
            ):
                raise NarrationAuthorityError(
                    "single-pass naturalness rewrite requires one full-document Writer request"
                )
            writer_patchset, writer_text = self.narration_authority.write(
                parent=revision_parent,
                request=revision_request,
                content_contract={
                    **authority_content_contract,
                    "post_analysis_editorial_brief": dict(brief),
                    "post_analysis_script_anchor_claims": list(
                        request.script_anchor_claims
                    ),
                },
                evidence_pack=evidence_rows,
                target_duration_seconds=request.target_duration,
            )
            local_target_unit_ids = (
                tuple(revision_request.target_unit_ids)
                if revision_request.scope != "full_document"
                and revision_request.target_unit_ids
                else ()
            )
            if local_target_unit_ids:
                rebound_writer_text, writer_units = (
                    apply_local_patchset_with_rebased_units(
                        revision_parent,
                        writer_patchset,
                        allowed_target_unit_ids=local_target_unit_ids,
                        valid_evidence_ids=evidence_ids,
                    )
                )
                if rebound_writer_text != writer_text:
                    raise NarrationAuthorityError(
                        "Writer text disagrees with stable parent-unit rebasing"
                    )
        prior_writer_revision_count = sum(
            str(value.get("version_id") or "").startswith("writer_revision_")
            for value in (
                existing_lineage.get("versions", ())
                if isinstance(existing_lineage, Mapping)
                else ()
            )
            if isinstance(value, Mapping)
        )
        writer_parent = canonical_from_text(
            writer_text,
            language=request.language,
            narration_id=f"writer_revision_{prior_writer_revision_count + 1:03d}",
            required_entities=validation_base.required_entities,
            chapter_structure=base.chapter_structure,
            parent_artifact={
                "narration_id": revision_parent.narration_id,
                "full_text_sha256": revision_parent.full_text_sha256,
            },
            narration_units=writer_units,
        )
        # Narration Writer already receives the complete canonical parent and
        # owns one bounded Sol prose call.  Do not chain a second generative
        # rewrite over that result: it tends to preserve or amplify a mechanical
        # skeleton while obscuring which call actually authored the spoken text.
        # The seal is byte-exact and model-free; all audience/factual/duration
        # assurance below remains read-only.
        naturalness_patchset, final_text = (
            self.narration_authority.seal_writer_output(
                writer_parent=writer_parent,
                request_id=revision_request.request_id,
            )
        )
        final_units: tuple[dict[str, Any], ...] | None = tuple(
            dict(value) for value in writer_parent.narration_units
        )
        if final_text != final_text.strip() or "\n" in final_text or "  " in final_text:
            raise NarrationAuthorityError(
                "Naturalness Finalizer must include one-line UnifiedScript "
                "whitespace normalization in its patch set"
            )
        assurance_parent = canonical_from_text(
            final_text,
            language=request.language,
            narration_id="canonical_narration_final",
            required_claims=validation_base.required_claims,
            required_entities=validation_base.required_entities,
            chapter_structure=base.chapter_structure,
            parent_artifact={
                "narration_id": writer_parent.narration_id,
                "full_text_sha256": writer_parent.full_text_sha256,
            },
            narration_units=final_units,
        )
        audience_ready = validate_audience_ready(final_text)
        if not audience_ready["gate_passed"]:
            raise NarrationAuthorityError(
                "Naturalness Finalizer output failed audience-ready validation: "
                + "; ".join(audience_ready["production_metadiscourse_hits"])
            )
        final_opening_review = _opening_compound_repetition_diagnostics(
            assurance_parent.narration_units,
            base.required_entities,
        )
        final_opening_review = {
            **final_opening_review,
            "post_writer_gate_passed": True,
            "semantic_decision_authority": (
                "planning_revision_request_then_narration_writer"
            ),
            "deterministic_candidate_is_not_a_failure": True,
            "reviewed_revision_request_id": revision_request.request_id,
        }
        factuality = self.narration_authority.accept_sol_authored_content(
            final=assurance_parent,
            content_contract=authority_content_contract,
            evidence_pack=evidence_rows,
            assurance_provider_fingerprint=provider_fingerprint(self),
        )
        final_canonical, lineage, validations = finalize_candidate(
            base=validation_base,
            language=request.language,
            candidate_text=writer_text,
            writer_patchset=writer_patchset,
            finalizer_patchset=naturalness_patchset,
            final_text=final_text,
            revision_request=revision_request,
            evidence_ids=evidence_ids,
            target_duration_seconds=request.target_duration,
            visual_beat_count=0,
            factuality_report=factuality,
            revision_parent=revision_parent,
            existing_lineage=existing_lineage,
            narration_units=final_units,
        )
        final_payload = final_canonical.to_dict()
        if isinstance(current_canonical_artifact, Mapping):
            carry_projection(current_canonical_artifact, final_payload)
        final_payload["fingerprint"] = fingerprint(final_payload)
        self._last_narration_authority_result = {
            "canonical_narration_base": base.to_dict(),
            "planning_revision_request": revision_request.to_dict(),
            "writer_patchset": writer_patchset.to_dict(),
            "naturalness_patchset": naturalness_patchset.to_dict(),
            "canonical_narration_final": final_payload,
            "narration_lineage": lineage.to_dict(),
            "factuality_report": factuality,
            "duration_report": dict(validations["duration"]),
            "audience_ready_report": {
                **dict(validations["audience_ready"]),
                "opening_compound_repetition_review": final_opening_review,
            },
            "segmentation_roundtrip": {
                "gate_passed": bool(validations["segmentation_roundtrip"]),
                "full_text_sha256": final_canonical.full_text_sha256,
                "unit_count": len(final_canonical.narration_units),
            },
            "preservation_metrics": dict(validations["preservation"]),
            "authority_schema_version": AUTHORITY_SCHEMA_VERSION,
        }
        final_bound_units = validate_bound_narration_units(
            final_canonical.full_text, final_canonical.narration_units
        )
        if capacity_unit_authority is not None:
            unit_to_beat = {
                str(key): str(value)
                for key, value in capacity_unit_authority["unit_to_beat"].items()
            }
            final_unit_ids = [str(value["unit_id"]) for value in final_bound_units]
            if (
                any(value not in unit_to_beat for value in final_unit_ids)
                or len(final_unit_ids) != len(unit_to_beat)
            ):
                raise NarrationAuthorityError(
                    "final canonical units escaped accepted capacity beat mapping"
                )
            locked_beats = [
                {
                    "beat_id": unit_to_beat[str(unit["unit_id"])],
                    "text": str(unit["text"]),
                }
                for unit in final_bound_units
            ]
        else:
            locked_beats = [
                {
                    "beat_id": f"beat_{index:04d}",
                    "text": str(unit["text"]),
                }
                for index, unit in enumerate(final_bound_units, start=1)
            ]
        if "".join(str(value["text"]) for value in locked_beats) != final_text:
            raise NarrationAuthorityError(
                "locked beats do not round-trip final canonical units"
            )
        if len(locked_beats) < 3:
            raise NarrationAuthorityError(
                "canonical narration requires at least three alignment units"
            )
        return self._generate_locked_beat_plan(
            request,
            brief,
            projection,
            attempt=attempt,
            critic_feedback=critic_feedback,
            locked_beats=locked_beats,
            capacity_context=(
                None
                if authority_full_document_rewrite
                else capacity_context
            ),
            source_route_inventory=_locked_source_route_inventory(
                evidence,
                request_source_ids=tuple(
                    value.source_id for value in getattr(request, "sources", ())
                ) or tuple(value.source_id for value in evidence),
            ),
            planning_retry_authority=None,
            effective_required_source_ids=effective_required_source_ids,
        )

    def _generate_adaptive_reference_plan_legacy_disabled(
        self,
        request: AutonomousEditRequest,
        brief: Mapping[str, Any],
        projection: Sequence[Mapping[str, Any]],
        *,
        attempt: int,
        critic_feedback: Sequence[str],
        reference_script: str,
        adaptation_authority: Mapping[str, Any] | None,
        reference_beats: Sequence[Mapping[str, Any]] | None,
        planning_checkpoint_dir: str,
        progress_resume_identity: Mapping[str, Any] | None = None,
        effective_required_source_ids: Sequence[str] | None = None,
    ) -> Mapping[str, Any]:
        raise NarrationAuthorityError(
            "legacy Planning-authored adaptive narration is permanently disabled"
        )
        # Beat boundaries are editorial breath/cut points.  The spoken contract
        # and downstream critic allow a natural 4-8 second range, so the schema must not
        # contradict it by forcing every beat into the former 6-8 second mold.
        minimum_beats = max(3, math.ceil(request.target_duration / 8.0))
        maximum_beats = max(minimum_beats, math.ceil(request.target_duration / 4.0))
        allowed_duration_delta = max(
            3.0,
            request.target_duration * NARRATION_DURATION_TOLERANCE_RATIO,
        )
        spoken_unit_rate = (
            4.2 if request.language.casefold().startswith("zh") else 2.4
        )
        maximum_beat_effective_units = (
            ADAPTIVE_BEAT_PACING_OUTLIER_EFFECTIVE_CHARACTERS
            if request.language.casefold().startswith("zh")
            else math.floor(8.0 * spoken_unit_rate)
        )
        minimum_effective_units = max(
            1,
            math.ceil(
                max(0.0, request.target_duration - allowed_duration_delta)
                * spoken_unit_rate
            ),
        )
        maximum_effective_units = max(
            minimum_effective_units,
            math.floor(
                (request.target_duration + allowed_duration_delta) * spoken_unit_rate
            ),
        )
        revision_schema = _adaptive_script_revision_schema(
            minimum_beats=minimum_beats,
            maximum_beats=maximum_beats,
        )
        checkpoint_dir = (
            Path(planning_checkpoint_dir).expanduser().resolve()
            if planning_checkpoint_dir.strip()
            else None
        )
        revision_payload = {
            "prompt_version": ADAPTIVE_SCRIPT_REVISION_PROMPT_VERSION,
            "request": _planning_request_payload(
                request,
                effective_required_source_ids=effective_required_source_ids,
            ),
            "editorial_brief": dict(brief),
            "reference_script": reference_script,
            # Source-level visual identity is deliberately withheld until the
            # narration has passed every deterministic preflight.  The revision
            # model remains transcript-only and cannot write from visual hints.
            "source_transcripts": [
                _adaptive_revision_transcript_projection(value)
                for value in projection
            ],
            "attempt": attempt,
            "critic_feedback": list(critic_feedback),
            "script_adaptation_authority": (
                dict(adaptation_authority)
                if adaptation_authority is not None
                else None
            ),
            "reference_beats": (
                [dict(value) for value in reference_beats]
                if reference_beats is not None
                else None
            ),
            "local_revision_contract": {
                "minimum_beats": minimum_beats,
                "maximum_beats": maximum_beats,
                "minimum_effective_units": minimum_effective_units,
                "maximum_effective_units": maximum_effective_units,
                "maximum_beat_effective_units": (
                    maximum_beat_effective_units
                ),
                "required_anchor_claims": list(request.script_anchor_claims),
                "spoken_style_policy_version": SPOKEN_STYLE_POLICY_VERSION,
            },
        }
        revision_input_fingerprint = _planning_checkpoint_input_fingerprint(
            self.backend,
            task="autonomous_adaptive_reference_script_revision",
            payload=revision_payload,
        )
        if progress_resume_identity is None:
            progress_static_input = {
                key: value
                for key, value in revision_payload.items()
                if key not in {"attempt", "critic_feedback"}
            }
            resolved_progress_resume_identity: dict[str, Any] = {
                "schema_version": "1.0.0",
                "policy_version": ADAPTIVE_PROGRESS_RESUME_IDENTITY_VERSION,
                "planner_version": AUTONOMOUS_PLANNER_VERSION,
                "planner_provider_fingerprint": provider_fingerprint(self),
                "structured_backend": structured_backend_cache_identity(
                    self.backend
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
                "input_fingerprint": fingerprint(progress_static_input),
            }
            resolved_progress_resume_identity["fingerprint"] = fingerprint(
                resolved_progress_resume_identity
            )
        else:
            resolved_progress_resume_identity = dict(
                progress_resume_identity
            )
        declared_progress_identity_fingerprint = str(
            resolved_progress_resume_identity.get("fingerprint") or ""
        )
        if (
            resolved_progress_resume_identity.get("policy_version")
            != ADAPTIVE_PROGRESS_RESUME_IDENTITY_VERSION
            or resolved_progress_resume_identity.get("planner_version")
            != AUTONOMOUS_PLANNER_VERSION
            or resolved_progress_resume_identity.get(
                "planner_provider_fingerprint"
            )
            != provider_fingerprint(self)
            or resolved_progress_resume_identity.get("prompt_versions")
            != {
                "adaptive_script_revision": (
                    ADAPTIVE_SCRIPT_REVISION_PROMPT_VERSION
                ),
                "adaptive_evidence_chunk": (
                    ADAPTIVE_EVIDENCE_CHUNK_PROMPT_VERSION
                ),
                "spoken_style": SPOKEN_STYLE_POLICY_VERSION,
            }
            or not str(
                resolved_progress_resume_identity.get("input_fingerprint")
                or ""
            )
            or declared_progress_identity_fingerprint
            != fingerprint(
                {
                    key: value
                    for key, value in resolved_progress_resume_identity.items()
                    if key != "fingerprint"
                }
            )
        ):
            raise ValueError(
                "adaptive progress resume identity is invalid or stale"
            )
        revision_checkpoint = (
            checkpoint_dir / f"adaptive_revision_attempt_{attempt:03d}.json"
            if checkpoint_dir is not None
            else None
        )
        cached_rewritten: Mapping[str, Any] | None = None
        revision_reused = False
        if revision_checkpoint is not None and revision_checkpoint.is_file():
            cached = load_json(revision_checkpoint)
            if (
                isinstance(cached, Mapping)
                and cached.get("prompt_version")
                == ADAPTIVE_SCRIPT_REVISION_PROMPT_VERSION
                and cached.get("input_fingerprint")
                == revision_input_fingerprint
                and isinstance(cached.get("response"), Mapping)
            ):
                try:
                    Draft202012Validator(revision_schema).validate(
                        dict(cached["response"])
                    )
                    cached_rewritten = dict(cached["response"])
                except Exception:
                    cached_rewritten = None

        rewritten: Mapping[str, Any] | None = None
        validation_feedback = ""
        previous_local_validation: dict[str, Any] = {}
        local_retry_history: list[dict[str, Any]] = []
        successful_revision_try = 0
        successful_user_payload_fingerprint = ""
        authority_reversions: tuple[dict[str, Any], ...] = ()
        coherence_enforcement: dict[str, Any] = {
            "mode": "not_required",
            "repair_attempts": [],
            "repair_window_beat_ids": [],
            "review_gate_passed": None,
        }
        narrative_logic_enforcement: dict[str, Any] = {
            "mode": "not_applied",
            "applied": False,
        }
        cadence_boundary_enforcement: dict[str, Any] = {
            "mode": "not_applied",
            "applied": False,
        }
        cumulative_failure_summary: dict[str, Any] = {
            "policy_version": ADAPTIVE_REVISION_FAILURE_SUMMARY_VERSION,
            "maximum_constraints": ADAPTIVE_REVISION_FAILURE_CONSTRAINT_LIMIT,
            "omitted_constraint_count": 0,
            "constraints": [],
        }
        for revision_try in range(1, ADAPTIVE_SCRIPT_REVISION_MAX_ATTEMPTS + 1):
            candidate_local_validation: dict[str, Any] = {}
            candidate_reused = revision_try == 1 and cached_rewritten is not None
            candidate_user_payload = {
                **revision_payload,
                "revision_try": revision_try,
                "validation_feedback": validation_feedback,
                "previous_local_validation": dict(previous_local_validation),
                "cumulative_failure_summary": dict(cumulative_failure_summary),
            }
            candidate = (
                dict(cached_rewritten)
                if candidate_reused
                else self.backend.infer_json(
                    task="autonomous_adaptive_reference_script_revision",
                    system_prompt=_ADAPTIVE_SCRIPT_REVISION_PROMPT,
                    user_payload=candidate_user_payload,
                    response_schema=_provider_compatible_schema(revision_schema),
                )
            )
            try:
                Draft202012Validator(revision_schema).validate(candidate)
                candidate_beats = [dict(value) for value in candidate["beats"]]
                expected_ids = [
                    f"beat_{index:04d}"
                    for index in range(1, len(candidate_beats) + 1)
                ]
                actual_ids = [str(value["beat_id"]) for value in candidate_beats]
                if actual_ids != expected_ids:
                    raise ValueError(
                        "beat IDs must be sequential: "
                        f"expected={expected_ids}; actual={actual_ids}"
                    )
                candidate_chapter_starts = _validate_semantic_chapter_starts(
                    actual_ids,
                    candidate["chapter_starts"],
                )
                candidate_reversions: tuple[dict[str, Any], ...] = ()
                candidate_coherence: dict[str, Any] = {
                    "mode": "not_required",
                    "repair_attempts": [],
                    "repair_window_beat_ids": [],
                    "review_gate_passed": None,
                }
                if reference_beats is not None and adaptation_authority is not None:
                    candidate_beats, candidate_reversions = (
                        _validate_adaptive_revision_authority(
                            reference_beats=reference_beats,
                            revised_beats=candidate_beats,
                            authority=adaptation_authority,
                            revert_excess=(
                                attempt >= ADAPTIVE_SCRIPT_REVISION_MAX_ATTEMPTS
                            ),
                        )
                    )
                    if candidate_reversions:
                        candidate_beats, candidate_coherence = (
                            self._repair_adaptive_reversion_coherence(
                                request=request,
                                brief=brief,
                                reference_beats=reference_beats,
                                mixed_beats=candidate_beats,
                                authority=adaptation_authority,
                                reversions=candidate_reversions,
                                effective_required_source_ids=(
                                    effective_required_source_ids
                                ),
                            )
                        )
                candidate_beats, candidate_narrative_logic = (
                    _repair_final_adaptive_narrative_logic(
                        candidate_beats,
                        language=request.language,
                        attempt=attempt,
                        reference_beats=reference_beats,
                    )
                )
                candidate_beats, candidate_cadence_boundary = (
                    _repair_adaptive_cadence_boundaries(
                        candidate_beats,
                        language=request.language,
                        reference_beats=reference_beats,
                    )
                )
                normalized_script = _normalized_anchor_identity(
                    " ".join(str(value["text"]) for value in candidate_beats)
                )
                normalized_anchors = [
                    (anchor, _normalized_anchor_identity(anchor))
                    for anchor in request.script_anchor_claims
                ]
                missing_anchors = [
                    anchor
                    for anchor, normalized_anchor in normalized_anchors
                    if normalized_anchor not in normalized_script
                ]
                anchor_positions = [
                    normalized_script.find(normalized_anchor)
                    for _, normalized_anchor in normalized_anchors
                    if normalized_anchor in normalized_script
                ]
                anchors_reordered = anchor_positions != sorted(anchor_positions)
                effective_characters = sum(
                    effective_spoken_units(str(value["text"]), request.language)
                    for value in candidate_beats
                )
                oversized = _oversized_adaptive_beat_ids(
                    candidate_beats, language=request.language
                )
                candidate_spoken_audit = audit_spoken_style(
                    tuple(
                        (str(value["beat_id"]), str(value["text"]))
                        for value in candidate_beats
                    ),
                    language=request.language,
                )
                candidate_spoken_issues = spoken_style_issues(
                    candidate_spoken_audit
                )
                candidate_narrative_logic_audit = audit_narrative_logic(
                    tuple(
                        (str(value["beat_id"]), str(value["text"]))
                        for value in candidate_beats
                    ),
                    language=request.language,
                )
                # This path is the initial adaptive rewrite, so it must apply the
                # complete initial-script narrative contract before the evidence
                # classifier can spend any requests.  Lexical reasoning/opening/
                # closing and visual-metadiscourse measurements are advisory in
                # every executor. Subject-route structure is enforced separately.
                candidate_narrative_logic_issues = (
                    narrative_logic_issues(candidate_narrative_logic_audit)
                    if request.mode == "production"
                    else ()
                )
                candidate_full_text = " ".join(
                    str(value["text"]) for value in candidate_beats
                )
                candidate_leaked_source_ids = [
                    source.source_id
                    for source in request.sources
                    if source.source_id in candidate_full_text
                ]
                candidate_local_validation = {
                    "beat_count": len(candidate_beats),
                    "required_beat_count_range": [
                        minimum_beats,
                        maximum_beats,
                    ],
                    "effective_units": effective_characters,
                    "required_effective_unit_range": [
                        minimum_effective_units,
                        maximum_effective_units,
                    ],
                    "estimated_duration_seconds": round(
                        effective_characters / spoken_unit_rate, 3
                    ),
                    "target_duration_seconds": request.target_duration,
                    "missing_anchor_claims": missing_anchors,
                    "anchor_order_preserved": not anchors_reordered,
                    "oversized_beat_ids": oversized,
                    "logical_source_id_leaks": candidate_leaked_source_ids,
                    "narrative_logic_audit": dict(
                        candidate_narrative_logic_audit
                    ),
                    "narrative_logic_issues": list(
                        candidate_narrative_logic_issues
                    ),
                    "spoken_style_issues": list(candidate_spoken_issues),
                    "cadence_boundary_enforcement": dict(
                        candidate_cadence_boundary
                    ),
                }
                previous_local_validation = dict(candidate_local_validation)
                local_issues: list[str] = []
                if missing_anchors:
                    local_issues.append(
                        "missing protected anchors=" + ", ".join(missing_anchors)
                    )
                if anchors_reordered:
                    local_issues.append("protected anchors were reordered")
                if not (
                    minimum_effective_units
                    <= effective_characters
                    <= maximum_effective_units
                ):
                    local_issues.append(
                        "effective units outside target range: "
                        f"actual={effective_characters}; required="
                        f"{minimum_effective_units}-{maximum_effective_units}"
                    )
                if oversized:
                    local_issues.append(
                        "beats exceed the maximum effective-unit pacing limit: "
                        + ", ".join(oversized)
                    )
                if candidate_leaked_source_ids:
                    local_issues.append(
                        "logical source IDs leaked into narration: "
                        + ", ".join(candidate_leaked_source_ids)
                    )
                if candidate_narrative_logic_issues:
                    local_issues.append(
                        "narrative-logic audit failed: "
                        + "; ".join(candidate_narrative_logic_issues)
                    )
                if candidate_spoken_issues:
                    local_issues.append(
                        "spoken-style audit failed: "
                        + "; ".join(candidate_spoken_issues)
                    )
                if local_issues:
                    raise ValueError("; ".join(local_issues))
                rewritten = {
                    **dict(candidate),
                    "chapter_starts": list(candidate_chapter_starts),
                    "beats": candidate_beats,
                }
                revision_reused = candidate_reused
                successful_revision_try = revision_try
                successful_user_payload_fingerprint = fingerprint(
                    candidate_user_payload
                )
                authority_reversions = candidate_reversions
                coherence_enforcement = candidate_coherence
                narrative_logic_enforcement = candidate_narrative_logic
                cadence_boundary_enforcement = candidate_cadence_boundary
                break
            except Exception as exc:
                cumulative_failure_summary = (
                    _updated_adaptive_revision_failure_summary(
                        cumulative_failure_summary,
                        revision_try=revision_try,
                        local_validation=candidate_local_validation,
                        local_revision_contract=revision_payload[
                            "local_revision_contract"
                        ],
                        validation_error=exc,
                    )
                )
                previous_local_validation = dict(candidate_local_validation)
                validation_feedback = (
                    "The previous adaptive revision failed deterministic local "
                    f"validation: {type(exc).__name__}: {exc}. Return a fresh "
                    "complete revision; preserve every required anchor, keep "
                    f"the total within {minimum_effective_units}-"
                    f"{maximum_effective_units} effective units, keep every beat "
                    f"at or below "
                    f"{maximum_beat_effective_units} "
                    "effective units, and obey the supplied beat-count range."
                )
                rejected_record = {
                    "revision_try": revision_try,
                    "candidate_reused": candidate_reused,
                    "error": f"{type(exc).__name__}: {exc}",
                    "local_validation": dict(candidate_local_validation),
                    "cumulative_failure_summary": dict(
                        cumulative_failure_summary
                    ),
                    "response_fingerprint": fingerprint(
                        dict(candidate)
                        if isinstance(candidate, Mapping)
                        else {"response": str(candidate)}
                    ),
                }
                local_retry_history.append(rejected_record)
                if checkpoint_dir is not None:
                    checkpoint_dir.mkdir(parents=True, exist_ok=True)
                    write_json_atomic(
                        checkpoint_dir
                        / (
                            f"adaptive_revision_rejected_attempt_{attempt:03d}_"
                            f"try_{revision_try:02d}.json"
                        ),
                        {
                            "schema_version": "1.0.0",
                            "prompt_version": (
                                ADAPTIVE_SCRIPT_REVISION_PROMPT_VERSION
                            ),
                            "input_fingerprint": revision_input_fingerprint,
                            "reuse_allowed": False,
                            **rejected_record,
                        },
                    )
        if rewritten is None:
            raise ValueError(
                "adaptive_script_revision_precheck_failed_after_local_retries: "
                + validation_feedback
            )
        Draft202012Validator(revision_schema).validate(rewritten)
        minimal_beats = [dict(value) for value in rewritten["beats"]]
        expected_ids = [f"beat_{index:04d}" for index in range(1, len(minimal_beats) + 1)]
        actual_ids = [str(value["beat_id"]) for value in minimal_beats]
        if actual_ids != expected_ids:
            raise ValueError("adaptive script revision beat IDs must be sequential")
        semantic_chapter_starts = _validate_semantic_chapter_starts(
            actual_ids,
            rewritten["chapter_starts"],
        )
        normalized_script = _normalized_anchor_identity(
            " ".join(str(value["text"]) for value in minimal_beats)
        )
        normalized_anchors = [
            (anchor, _normalized_anchor_identity(anchor))
            for anchor in request.script_anchor_claims
        ]
        missing_anchors = [
            anchor
            for anchor, normalized_anchor in normalized_anchors
            if normalized_anchor not in normalized_script
        ]
        anchor_positions = [
            normalized_script.find(normalized_anchor)
            for _, normalized_anchor in normalized_anchors
            if normalized_anchor in normalized_script
        ]
        if missing_anchors:
            raise ValueError(
                "adaptive script revision removed protected script anchors: "
                + ", ".join(missing_anchors)
            )
        if anchor_positions != sorted(anchor_positions):
            raise ValueError("adaptive script revision reordered protected anchors")
        effective_characters = sum(
            effective_spoken_units(str(value["text"]), request.language)
            for value in minimal_beats
        )
        estimated_duration = effective_characters / spoken_unit_rate
        oversized = _oversized_adaptive_beat_ids(
            minimal_beats, language=request.language
        )
        spoken_style_audit = audit_spoken_style(
            tuple(
                (str(value["beat_id"]), str(value["text"]))
                for value in minimal_beats
            ),
            language=request.language,
        )
        final_spoken_style_issues = spoken_style_issues(spoken_style_audit)
        narrative_logic_audit = audit_narrative_logic(
            tuple(
                (str(value["beat_id"]), str(value["text"]))
                for value in minimal_beats
            ),
            language=request.language,
        )
        final_narrative_logic_issues = (
            narrative_logic_issues(narrative_logic_audit)
            if request.mode == "production"
            else ()
        )
        final_full_text = " ".join(
            str(value["text"]) for value in minimal_beats
        )
        final_leaked_source_ids = [
            source.source_id
            for source in request.sources
            if source.source_id in final_full_text
        ]
        if (
            not minimum_effective_units
            <= effective_characters
            <= maximum_effective_units
            or oversized
            or final_leaked_source_ids
            or final_narrative_logic_issues
            or final_spoken_style_issues
        ):
            raise ValueError(
                "adaptive_script_revision_precheck_failed: "
                f"beat_count={len(minimal_beats)} required={minimum_beats}-{maximum_beats}; "
                f"effective_units={effective_characters} required_units="
                f"{minimum_effective_units}-{maximum_effective_units}; "
                f"estimated_duration={estimated_duration:.3f}s target={request.target_duration:.3f}s; "
                f"oversized_beats={oversized}; spoken_style_issues="
                f"{list(final_spoken_style_issues)}; logical_source_id_leaks="
                f"{final_leaked_source_ids}; narrative_logic_issues="
                f"{list(final_narrative_logic_issues)}"
            )
        if revision_checkpoint is not None and (
            not revision_reused
            or narrative_logic_enforcement["applied"]
            or cadence_boundary_enforcement["applied"]
        ):
            revision_checkpoint.parent.mkdir(parents=True, exist_ok=True)
            write_json_atomic(
                revision_checkpoint,
                {
                    "schema_version": "1.0.0",
                    "prompt_version": ADAPTIVE_SCRIPT_REVISION_PROMPT_VERSION,
                    "input_fingerprint": revision_input_fingerprint,
                    "successful_revision_try": successful_revision_try,
                    "successful_user_payload_fingerprint": (
                        successful_user_payload_fingerprint
                    ),
                    "response": dict(rewritten),
                    "local_retry_history": local_retry_history,
                    "cumulative_failure_summary": dict(
                        cumulative_failure_summary
                    ),
                    "spoken_style_audit": dict(spoken_style_audit),
                    "narrative_logic_audit": dict(narrative_logic_audit),
                    "cadence_boundary_enforcement": (
                        cadence_boundary_enforcement
                    ),
                    "authority_enforcement": {
                        "mode": (
                            str(coherence_enforcement["mode"])
                            if authority_reversions
                            else "model_output_within_bounds"
                        ),
                        "reverted_beats": [dict(value) for value in authority_reversions],
                        "threshold_relaxation": False,
                        "coherence_enforcement": coherence_enforcement,
                        "narrative_logic_enforcement": (
                            narrative_logic_enforcement
                        ),
                    },
                },
            )
        compact_sources = _compact_adaptive_evidence_projections(projection)
        total_chunks = math.ceil(
            len(minimal_beats) / LOCKED_BEAT_PLANNING_CHUNK_SIZE
        )
        chunk_work = list(enumerate(
            range(0, len(minimal_beats), LOCKED_BEAT_PLANNING_CHUNK_SIZE),
            start=1,
        ))
        completed_chunk_indices: set[int] = set()
        progress_prefix = 0

        def write_progress() -> None:
            if checkpoint_dir is None:
                return
            progress = {
                "schema_version": ADAPTIVE_PROGRESS_SCHEMA_VERSION,
                "resume_identity": dict(
                    resolved_progress_resume_identity
                ),
                "resume_identity_fingerprint": (
                    declared_progress_identity_fingerprint
                ),
                "attempt": attempt,
                "attempt_input_fingerprint": (
                    adaptive_progress_attempt_input_fingerprint(
                        resolved_progress_resume_identity,
                        attempt=attempt,
                        critic_feedback=critic_feedback,
                    )
                ),
                "critic_feedback_fingerprint": fingerprint(
                    {"critic_feedback": list(critic_feedback)}
                ),
                "revision_input_fingerprint": (
                    revision_input_fingerprint
                ),
                "revision_complete": True,
                "revision_reused": revision_reused,
                # Resume accepts only a contiguous ordered prefix.  A later
                # concurrent chunk may already have a reusable checkpoint,
                # but it must not make an earlier missing chunk disappear.
                "completed_evidence_chunks": progress_prefix,
                "total_evidence_chunks": total_chunks,
            }
            progress["fingerprint"] = fingerprint(progress)
            write_json_atomic(
                checkpoint_dir / "adaptive_progress.json",
                progress,
            )

        write_progress()

        def classify_chunk(work: tuple[int, int]) -> list[dict[str, Any]]:
            chunk_index, offset = work
            chunk = minimal_beats[offset : offset + LOCKED_BEAT_PLANNING_CHUNK_SIZE]
            rows: list[dict[str, Any]] | None = None
            validation_feedback = ""
            chunk_base_payload = {
                "prompt_version": ADAPTIVE_EVIDENCE_CHUNK_PROMPT_VERSION,
                "request": _planning_request_payload(
                    request,
                    effective_required_source_ids=effective_required_source_ids,
                ),
                "chunk_index": chunk_index,
                "chunk_count": total_chunks,
                "beats": chunk,
                "context_beats": minimal_beats[
                    max(0, offset - 1) : min(
                        len(minimal_beats), offset + len(chunk) + 1
                    )
                ],
                "source_transcripts": compact_sources,
            }
            chunk_input_fingerprint = _planning_checkpoint_input_fingerprint(
                self.backend,
                task="autonomous_adaptive_beat_evidence_chunk",
                payload=chunk_base_payload,
            )
            chunk_checkpoint = (
                checkpoint_dir
                / (
                    f"adaptive_evidence_chunk_{chunk_index:03d}_"
                    f"attempt_{attempt:03d}.json"
                )
                if checkpoint_dir is not None
                else None
            )
            if chunk_checkpoint is not None and chunk_checkpoint.is_file():
                cached = load_json(chunk_checkpoint)
                if (
                    isinstance(cached, Mapping)
                    and cached.get("prompt_version")
                    == ADAPTIVE_EVIDENCE_CHUNK_PROMPT_VERSION
                    and cached.get("input_fingerprint")
                    == chunk_input_fingerprint
                    and isinstance(cached.get("response"), Mapping)
                ):
                    try:
                        rows = _validate_adaptive_evidence_chunk(
                            dict(cached["response"]),
                            chunk=chunk,
                            source_transcripts=compact_sources,
                            request_source_ids=[
                                source.source_id for source in request.sources
                            ],
                        )
                    except Exception:
                        rows = None
            for chunk_attempt in range(1, 4) if rows is None else ():
                model_payload = {
                    **chunk_base_payload,
                    "chunk_attempt": chunk_attempt,
                    "validation_feedback": validation_feedback,
                }
                classified = self.backend.infer_json(
                    task="autonomous_adaptive_beat_evidence_chunk",
                    system_prompt=_ADAPTIVE_BEAT_EVIDENCE_PROMPT,
                    user_payload=model_payload,
                    response_schema=_provider_compatible_schema(
                        _adaptive_beat_chunk_schema()
                    ),
                )
                try:
                    rows = _validate_adaptive_evidence_chunk(
                        classified,
                        chunk=chunk,
                        source_transcripts=compact_sources,
                        request_source_ids=[
                            source.source_id for source in request.sources
                        ],
                    )
                    if chunk_checkpoint is not None:
                        chunk_checkpoint.parent.mkdir(parents=True, exist_ok=True)
                        write_json_atomic(
                            chunk_checkpoint,
                            {
                                "schema_version": "1.0.0",
                                "prompt_version": (
                                    ADAPTIVE_EVIDENCE_CHUNK_PROMPT_VERSION
                                ),
                                "input_fingerprint": chunk_input_fingerprint,
                                "successful_chunk_attempt": chunk_attempt,
                                "response": dict(classified),
                            },
                        )
                    break
                except Exception as exc:
                    validation_feedback = (
                        "The previous response for this chunk was invalid: "
                        f"{exc}. Repair only this chunk. Return every supplied beat "
                        "once, preserve beat_id and text exactly, and give every beat "
                        "a valid visual allowed_source_ids route. Cite only genuinely "
                        "supporting qualified transcript evidence_refs. When no supplied "
                        "segment supports the beat, an analyzed visual route may use an "
                        "empty evidence_refs array even if that source contains unrelated "
                        "transcript segments; downstream shot retrieval and VLM validation "
                        "remain mandatory."
                    )
            if rows is None:
                raise ValueError(
                    "adaptive evidence chunk failed after 3 local backend retries: "
                    f"chunk={chunk_index}; {validation_feedback}"
                )
            return rows

        def record_chunk_success(
            ordinal: int, rows: list[dict[str, Any]]
        ) -> None:
            del rows
            nonlocal progress_prefix
            completed_chunk_indices.add(ordinal + 1)
            while progress_prefix + 1 in completed_chunk_indices:
                progress_prefix += 1
            write_progress()

        request_limiter = getattr(self.backend, "request_limiter", None)
        worker_limit = int(
            getattr(request_limiter, "max_concurrent_requests", 1) or 1
        )
        planned_by_chunk = bounded_ordered_map(
            chunk_work,
            classify_chunk,
            max_workers=worker_limit,
            thread_name_prefix="sol-adaptive-evidence",
            on_success=record_chunk_success,
        )
        planned_beats = [row for chunk in planned_by_chunk for row in chunk]
        if reference_beats is not None and adaptation_authority is not None:
            planned_beats = _merge_adaptive_evidence_metadata_authority(
                planned_beats,
                reference_beats=reference_beats,
                authority=adaptation_authority,
            )
        result = {
            "editorial_brief": dict(brief),
            "title": str(rewritten["title"]),
            "thesis": str(rewritten["thesis"]),
            "chapters": _chapters_from_planned_beats(
                planned_beats,
                chapter_starts=semantic_chapter_starts,
            ),
            "beats": planned_beats,
            "attempt": attempt,
        }
        Draft202012Validator(autonomous_plan_response_schema()).validate(result)
        return result

    def _repair_adaptive_reversion_coherence(
        self,
        *,
        request: AutonomousEditRequest,
        brief: Mapping[str, Any],
        reference_beats: Sequence[Mapping[str, Any]],
        mixed_beats: Sequence[Mapping[str, Any]],
        authority: Mapping[str, Any],
        reversions: Sequence[Mapping[str, Any]],
        effective_required_source_ids: Sequence[str] | None = None,
    ) -> tuple[list[dict[str, Any]], dict[str, Any]]:
        """Repair rollback seams without granting the model whole-script authority.

        A mechanical rollback can leave a revised neighboring sentence pointing at
        wording that no longer exists.  Sol therefore receives the complete
        narration but may edit only a small window around each reverted beat.  A
        second, read-only call reviews the resulting full narration.  If bounded
        repair cannot pass, the executor restores the complete coherent reference
        script instead of accepting a mixed draft.
        """

        reference = [dict(value) for value in reference_beats]
        mixed = [dict(value) for value in mixed_beats]
        all_ids = tuple(str(value["beat_id"]) for value in reference)
        reverted_ids = tuple(
            dict.fromkeys(str(value["beat_id"]) for value in reversions)
        )
        repair_window = _adaptive_repair_window_ids(
            all_ids, reverted_ids, radius=1
        )
        validation_feedback = ""
        history: list[dict[str, Any]] = []

        for repair_attempt in range(1, ADAPTIVE_COHERENCE_REPAIR_MAX_ATTEMPTS + 1):
            repair_payload = {
                "prompt_version": ADAPTIVE_COHERENCE_REPAIR_PROMPT_VERSION,
                "request": _planning_request_payload(
                    request,
                    effective_required_source_ids=effective_required_source_ids,
                ),
                "editorial_brief": dict(brief),
                "reference_beats": reference,
                "current_mixed_beats": mixed,
                "reverted_beats": [dict(value) for value in reversions],
                "repair_window_beat_ids": list(repair_window),
                "script_adaptation_authority": dict(authority),
                "repair_attempt": repair_attempt,
                "validation_feedback": validation_feedback,
            }
            try:
                response = self.backend.infer_json(
                    task="autonomous_adaptive_reversion_coherence_repair",
                    system_prompt=_ADAPTIVE_COHERENCE_REPAIR_PROMPT,
                    user_payload=repair_payload,
                    response_schema=_provider_compatible_schema(
                        _adaptive_coherence_repair_schema(len(reference))
                    ),
                )
                candidate = _validate_adaptive_coherence_repair_candidate(
                    response,
                    reference_beats=reference,
                    mixed_beats=mixed,
                    authority=authority,
                    repair_window_beat_ids=repair_window,
                )
                candidate_text = _normalized_prose(
                    " ".join(str(value["text"]) for value in candidate)
                )
                missing_anchors = [
                    anchor
                    for anchor in request.script_anchor_claims
                    if _normalized_prose(anchor) not in candidate_text
                ]
                if missing_anchors:
                    raise ValueError(
                        "adaptive coherence repair removed protected anchors: "
                        + ", ".join(missing_anchors)
                    )

                review = self.backend.infer_json(
                    task="autonomous_adaptive_reversion_coherence_review",
                    system_prompt=_ADAPTIVE_COHERENCE_REVIEW_PROMPT,
                    user_payload={
                        "prompt_version": ADAPTIVE_COHERENCE_REVIEW_PROMPT_VERSION,
                        "request": _planning_request_payload(
                            request,
                            effective_required_source_ids=(
                                effective_required_source_ids
                            ),
                        ),
                        "beats": candidate,
                        "reverted_beat_ids": list(reverted_ids),
                        "repair_window_beat_ids": list(repair_window),
                    },
                    response_schema=_provider_compatible_schema(
                        _adaptive_coherence_review_schema()
                    ),
                )
                validated_review = _validate_adaptive_coherence_review(
                    review, beat_ids=all_ids
                )
                history.append(
                    {
                        "attempt": repair_attempt,
                        "status": (
                            "passed"
                            if validated_review["gate_passed"]
                            else "review_failed"
                        ),
                        "repair_window_beat_ids": list(repair_window),
                        "review": validated_review,
                    }
                )
                if validated_review["gate_passed"]:
                    return candidate, {
                        "mode": "bounded_window_repair_with_full_script_review",
                        "repair_attempts": history,
                        "repair_window_beat_ids": list(repair_window),
                        "review_gate_passed": True,
                    }

                issue_ids = tuple(
                    beat_id
                    for issue in validated_review["issues"]
                    for beat_id in issue["beat_ids"]
                )
                repair_window = _adaptive_repair_window_ids(
                    all_ids,
                    tuple(dict.fromkeys((*repair_window, *issue_ids))),
                    radius=1,
                )
                validation_feedback = (
                    "The read-only coherence review rejected the previous repair: "
                    + "; ".join(
                        str(value["issue"]) for value in validated_review["issues"]
                    )
                )
            except Exception as exc:
                validation_feedback = f"{type(exc).__name__}: {exc}"
                history.append(
                    {
                        "attempt": repair_attempt,
                        "status": "invalid",
                        "repair_window_beat_ids": list(repair_window),
                        "error": validation_feedback,
                    }
                )

        fallback, fallback_reversions = _validate_adaptive_revision_authority(
            reference_beats=reference,
            revised_beats=reference,
            authority=authority,
            revert_excess=False,
        )
        if fallback_reversions:
            raise AssertionError("coherent reference fallback unexpectedly changed")
        return fallback, {
            "mode": "full_reference_fallback_after_coherence_repair_failure",
            "repair_attempts": history,
            "repair_window_beat_ids": list(repair_window),
            "review_gate_passed": False,
            "fallback_reason": validation_feedback,
        }

    def _generate_locked_beat_plan(
        self,
        request: AutonomousEditRequest,
        brief: Mapping[str, Any],
        projection: Sequence[Mapping[str, Any]],
        *,
        attempt: int,
        critic_feedback: Sequence[str],
        locked_beats: Sequence[Mapping[str, Any]],
        capacity_context: Mapping[str, Any] | None = None,
        source_route_inventory: Sequence[Mapping[str, Any]],
        planning_retry_authority: Mapping[str, Any] | None = None,
        effective_required_source_ids: Sequence[str] | None = None,
        frozen_source_domains: Mapping[str, Sequence[str]] | None = None,
        accepted_unchanged_rows: _AcceptedSourceGapUnchangedRows | None = None,
        source_gap_repair_context: Mapping[str, Any] | None = None,
    ) -> Mapping[str, Any]:
        """Plan a locked script in bounded calls, then restore its exact wording.

        A long-form script can require dozens of beats. Asking one model response to
        emit the entire plan is needlessly fragile, especially through an inference
        proxy. Each call below sees the complete source transcript projection but
        only has to classify and route four immutable narration beats. The merged
        result still goes through the same strict plan schema and downstream global
        assignment gates as a one-shot plan.
        """

        canonical_rows = [dict(value) for value in locked_beats]
        canonical_ids = [str(value.get("beat_id", "")).strip() for value in canonical_rows]
        if not canonical_ids or any(not value for value in canonical_ids):
            raise ValueError("locked planning beats require non-empty beat_id values")
        if len(set(canonical_ids)) != len(canonical_ids):
            raise ValueError("locked planning beats contain duplicate beat_id values")
        if accepted_unchanged_rows is not None:
            if (not isinstance(accepted_unchanged_rows, _AcceptedSourceGapUnchangedRows)
                    or accepted_unchanged_rows.request_fingerprint != request.fingerprint
                    or accepted_unchanged_rows.canonical_ids != tuple(canonical_ids)):
                raise ValueError('source-gap unchanged-row authentication mismatch')
            for row in canonical_rows:
                accepted = accepted_unchanged_rows.rows.get(str(row['beat_id']))
                if accepted is not None and accepted['text'] != row['text']:
                    raise ValueError('source-gap unchanged parent text changed')
        route_only_retry = isinstance(planning_retry_authority, Mapping)
        route_only_affected_ids: set[str] | None = None
        route_only_chapters: list[dict[str, Any]] | None = None
        if route_only_retry:
            if (
                planning_retry_authority.get("mode")
                != "evidence_routing_only"
                or planning_retry_authority.get("narration_rewrite_allowed")
                is not False
            ):
                raise ValueError("locked planning retry authority is invalid")
            raw_affected = planning_retry_authority.get("affected_beat_ids")
            route_only_affected_ids = (
                {
                    str(value)
                    for value in raw_affected
                    if str(value)
                }
                if raw_affected is not None
                else None
            )
            unknown_affected = sorted(
                (route_only_affected_ids or set()).difference(canonical_ids)
            )
            if unknown_affected:
                raise ValueError(
                    "locked planning retry authority contains unknown beats: "
                    + ", ".join(unknown_affected)
                )
            if route_only_affected_ids is not None:
                for row in canonical_rows:
                    beat_id = str(row["beat_id"])
                    if not _complete_story_plan_route(row):
                        raise ValueError(
                            "locked route-only retry lacks baseline route metadata: "
                            + beat_id
                        )
            if planning_retry_authority.get("accepted_chapters") is not None:
                route_only_chapters = _preserved_existing_chapters(
                    planning_retry_authority["accepted_chapters"],
                    context="locked route-only retry",
                )

        compact_projection = _compact_locked_beat_projections(projection)
        evidence_reference_by_source = {
            str(value["source_id"]): str(value["segments"][0]["qualified_id"])
            for value in compact_projection
            if value.get("segments")
        }
        all_source_ids = [value.source_id for value in request.sources]
        validated_source_route_inventory = _validate_locked_source_route_inventory(
            source_route_inventory,
            request_source_ids=all_source_ids,
        )
        contextual_repair_ids = {
            str(value.get("beat_id", "")).strip()
            for value in (
                capacity_context.get("infeasible_beats", ())
                if isinstance(capacity_context, Mapping)
                else ()
            )
            if isinstance(value, Mapping) and str(value.get("beat_id", "")).strip()
        }
        current_plan = (
            capacity_context.get("current_plan")
            if isinstance(capacity_context, Mapping)
            else None
        )
        current_plan_beats = (
            current_plan.get("beats")
            if isinstance(current_plan, Mapping)
            else None
        )
        if isinstance(current_plan_beats, list) and current_plan_beats:
            current_rows = [
                dict(value) for value in current_plan_beats if isinstance(value, Mapping)
            ]
            current_ids = [str(value.get("beat_id", "")).strip() for value in current_rows]
            if current_ids != canonical_ids:
                raise ValueError(
                    "locked capacity repair current-plan beat IDs or order changed: "
                    f"expected {canonical_ids}, received {current_ids}"
                )
            audited_contracts = capacity_context.get(
                "audited_atomic_visual_contracts"
            )
            atomic_rows_by_id = _audited_atomic_rows_by_id(
                current_rows, audited_contracts
            )
            rebind_ids = set(
                _capacity_visual_anchor_rebind_beat_ids(
                    canonical_rows,
                    current_rows,
                )
            )
            material = capacity_context.get("material_feedback_decision")
            material_decisions = (
                material.get("decisions", ())
                if isinstance(material, Mapping)
                else ()
            )
            decision_by_id = {
                str(value.get("beat_id") or ""): dict(value)
                for value in material_decisions
                if isinstance(value, Mapping)
            }
            atomic_rebind_ids = {
                str(row["beat_id"])
                for row in current_rows
                if is_machine_checkable_atomic_visual_rebind_decision(
                    decision_by_id.get(str(row["beat_id"]), {}),
                    atomic_rows_by_id[str(row["beat_id"])],
                )
            }
            rebind_ids.update(atomic_rebind_ids)
            rebind_rows = [
                dict(value)
                for value in canonical_rows
                if str(value["beat_id"]) in rebind_ids
            ]
            rebound_by_id: dict[str, dict[str, Any]] = {}
            if rebind_rows:
                rebound = self._generate_locked_beat_plan(
                    request,
                    brief,
                    projection,
                    attempt=attempt,
                    critic_feedback=(
                        *critic_feedback,
                        "Regenerate complete visual metadata and unique verbatim "
                        "entity/action anchors for only these changed or unanchored "
                        "locked beats; their supplied narration text is immutable.",
                        *(
                            "Astra selected an atomic montage of separately coverable "
                            "visual obligations for " + beat_id + ": "
                            + str(decision_by_id[beat_id].get("reason") or "")
                            + " Preserve these accepted visual anchor pairs exactly "
                            "in visual_requirements; each anchor must occur once in "
                            "the locked narration text and retain its original order: "
                            + json.dumps(
                                {
                                    key: (
                                        atomic_rows_by_id[beat_id].get(
                                            "atomic_visual_contract"
                                        )
                                        or atomic_rows_by_id[beat_id][
                                            "visual_requirements"
                                        ]
                                    ).get(key, [])
                                    for key in (
                                        "required_entities",
                                        "required_entity_anchors",
                                        "required_actions",
                                        "required_action_anchors",
                                    )
                                },
                                ensure_ascii=False,
                            )
                            for beat_id in sorted(atomic_rebind_ids)
                        ),
                    ),
                    locked_beats=rebind_rows,
                    frozen_source_domains={
                        str(row["beat_id"]): tuple(row["allowed_source_ids"])
                        for row in current_rows if str(row["beat_id"]) in rebind_ids
                    },
                    capacity_context=None,
                    source_route_inventory=validated_source_route_inventory,
                    planning_retry_authority=None,
                    effective_required_source_ids=effective_required_source_ids,
                )
                rebound_by_id = {
                    str(value["beat_id"]): dict(value)
                    for value in rebound["beats"]
                }
            repaired_beats: list[dict[str, Any]] = []
            for canonical, current in zip(canonical_rows, current_rows):
                beat_id = str(canonical["beat_id"])
                allowed_source_ids = list(
                    dict.fromkeys(
                        str(source_id)
                        for source_id in current.get("allowed_source_ids", ())
                    )
                )
                if not allowed_source_ids or any(
                    source_id not in all_source_ids for source_id in allowed_source_ids
                ):
                    raise ValueError(
                        f"locked capacity repair beat {beat_id} has an invalid current route"
                    )
                multi_source = len(allowed_source_ids) > 1
                expected_routing_mode = "multi_source" if multi_source else "exclusive"
                if str(current.get("routing_mode", "")) != expected_routing_mode:
                    raise ValueError(
                        f"locked capacity repair beat {beat_id} has an inconsistent current route"
                    )
                minimum_distinct_source_count = (
                    _validated_route_minimum_distinct_source_count(
                        {
                            **current,
                            "routing_mode": expected_routing_mode,
                            "allowed_source_ids": allowed_source_ids,
                        },
                        require_true_multi_source=False,
                    )
                )
                repaired = {
                    **current,
                    "beat_id": beat_id,
                    "text": str(canonical["text"]),
                    "routing_mode": expected_routing_mode,
                    "allowed_source_ids": allowed_source_ids,
                    "minimum_distinct_source_count": (
                        minimum_distinct_source_count
                    ),
                    "forbidden_source_ids": [
                        source_id
                        for source_id in all_source_ids
                        if source_id not in allowed_source_ids
                    ],
                }
                rebound = rebound_by_id.get(beat_id)
                if rebound is not None:
                    for key in (
                        "type",
                        "entities",
                        "time_period",
                        "visual_requirements",
                        "visual_support_requirement",
                        "importance",
                    ):
                        repaired[key] = rebound[key]
                if beat_id in atomic_rebind_ids:
                    requirements = dict(repaired["visual_requirements"])
                    if len(requirements.get("required_entities", ())) < 2:
                        raise ValueError(
                            "Astra atomic montage lost independently named visual subjects: "
                            + beat_id
                        )
                    scenes = list(requirements.get("preferred_scene_types", ()))
                    scenes.append("ordered montage of separately verified subject shots")
                    requirements["preferred_scene_types"] = list(dict.fromkeys(scenes))
                    repaired["visual_requirements"] = requirements
                    _validate_atomic_montage_anchor_preservation(
                        atomic_rows_by_id[beat_id], repaired
                    )
                if beat_id in contextual_repair_ids and beat_id not in atomic_rebind_ids:
                    repaired.update(
                        {
                            "type": "opinion_or_evaluation",
                            "visual_support_requirement": "contextual_support_allowed",
                            "routing_rationale": (
                                "Post-retrieval capacity repair reclassified this immutable "
                                "voiceover beat for relevant contextual B-roll; wording, source "
                                "identity, semantic VLM, and quality gates remain unchanged."
                            ),
                        }
                    )
                _validate_capacity_patch_visual_anchors(
                    repaired,
                    context=f"locked capacity repair beat {beat_id}",
                )
                repaired_beats.append(repaired)
            result = {
                "title": str(current_plan.get("title") or brief["central_question"]),
                "thesis": str(current_plan.get("thesis") or brief["desired_takeaway"]),
                "chapters": _preserved_existing_chapters(
                    current_plan.get("chapters"),
                    context="locked capacity repair",
                ),
                "beats": repaired_beats,
                "attempt": attempt,
                "editorial_brief": dict(brief),
            }
            Draft202012Validator(autonomous_plan_response_schema()).validate(result)
            return result
        chunk_size = (1 if frozen_source_domains is not None or accepted_unchanged_rows is not None
                      else LOCKED_BEAT_PLANNING_CHUNK_SIZE)
        chunk_work = list(enumerate(range(0, len(canonical_rows), chunk_size), start=1))

        def plan_chunk(work: tuple[int, int]) -> list[dict[str, Any]]:
            chunk_index, offset = work
            planned_beats: list[dict[str, Any]] = []
            chunk = canonical_rows[offset : offset + chunk_size]
            if accepted_unchanged_rows is not None:
                accepted = accepted_unchanged_rows.rows.get(str(chunk[0]['beat_id']))
                if accepted is not None:
                    allowed = accepted['allowed_source_ids']
                    if (not allowed or any(s not in all_source_ids for s in allowed)
                            or not _complete_story_plan_route(accepted)):
                        raise ValueError('source-gap accepted parent route is invalid')
                    _validate_capacity_patch_visual_anchors(
                        accepted, context='reused source-gap unchanged parent')
                    return [dict(accepted)]
            if route_only_affected_ids is not None and not any(
                str(value["beat_id"]) in route_only_affected_ids
                for value in chunk
            ):
                # A routing-only retry carries complete accepted plan rows.  Do
                # not spend a backend call on an unrelated chunk, and do not
                # give the model authority to restate its metadata.
                return [dict(value) for value in chunk]
            immutable = [
                {
                    "beat_id": str(value["beat_id"]),
                    "text": str(value["text"]),
                }
                for value in chunk
            ]
            chunk_response_schema = _locked_beat_source_route_response_schema(
                allowed_source_ids=(
                    frozen_source_domains[str(chunk[0]["beat_id"])]
                    if frozen_source_domains is not None else None
                )
            )
            def validate_chunk_anchors(response: Mapping[str, Any]) -> None:
                text_by_id = {row["beat_id"]: row["text"] for row in immutable}
                for row in response.get("beats", ()):
                    text = text_by_id.get(str(row.get("beat_id")))
                    if text is None:
                        raise ValueError("locked planning chunk changed beat IDs")
                    requirements = row.get("visual_requirements") or {}
                    for key in ("required_entity_anchors", "required_action_anchors"):
                        for anchor in requirements.get(key, ()):
                            if not anchor or text.count(str(anchor)) != 1:
                                raise ValueError(
                                    "Sol narration anchor must be a unique verbatim substring; "
                                    f"beat_id={row['beat_id']}; anchor={anchor!r}; "
                                    "use a longer exact phrase that occurs once in the locked text"
                                )
                    cursor = 0
                    for span in requirements.get("spoken_spans", ()):
                        anchor = str(span.get("end_anchor") or "")
                        position = text.find(anchor)
                        if not anchor or text.count(anchor) != 1 or position < cursor:
                            raise ValueError("spoken span end anchor must be unique, verbatim and ordered")
                        cursor = position + len(anchor)

            generated = self.backend.infer_json(
                task="autonomous_multi_source_locked_beat_planning_chunk",
                system_prompt=(_LOCKED_BEAT_PLANNING_PROMPT + (
                    VISUAL_GAP_CONTEXT_GUIDANCE if source_gap_repair_context is not None else '')),
                user_payload={
                    "request": _planning_request_payload(
                        request,
                        effective_required_source_ids=effective_required_source_ids,
                    ),
                    "critic_feedback": list(critic_feedback),
                    **({"source_gap_repair_context": dict(source_gap_repair_context)}
                       if source_gap_repair_context is not None else {}),
                    "source_route_inventory": [
                        dict(value) for value in validated_source_route_inventory
                    ],
                    "chunk_index": chunk_index,
                    "chunk_count": math.ceil(
                        len(canonical_rows) / chunk_size
                    ),
                    **({"frozen_parent_source_domains": {
                        str(row["beat_id"]): list(frozen_source_domains[str(row["beat_id"])])
                        for row in chunk
                    }} if frozen_source_domains is not None else {}),
                    "context_beats": [
                        {
                            "beat_id": str(canonical_rows[index]["beat_id"]),
                            "text": str(canonical_rows[index]["text"]),
                        }
                        for index in range(
                            max(0, offset - 1),
                            min(len(canonical_rows), offset + len(chunk) + 1),
                        )
                    ],
                    "locked_beats": immutable,
                    "accepted_spoken_spans": {
                        str(row["beat_id"]): row["visual_requirements"]["spoken_spans"]
                        for row in chunk
                        if route_only_retry
                        and (route_only_affected_ids is None or str(row["beat_id"]) in route_only_affected_ids)
                        and row.get("visual_requirements", {}).get("spoken_spans")
                    },
                },
                response_schema=_provider_compatible_schema(
                    chunk_response_schema
                ),
                domain_validator=validate_chunk_anchors,
            )
            validate_chunk_anchors(generated)
            assert_planning_response_has_no_narration(dict(generated))
            # An empty route can mean the source set does not contain the film
            # named by the immutable narration. Diagnose that local gap once
            # before schema validation; retrying the whole Plan cannot create
            # missing footage and must never route an unrelated source.
            raw_rows = generated.get("beats")
            if isinstance(raw_rows, list) and [str(row.get("beat_id", ""))
                    for row in raw_rows if isinstance(row, Mapping)] != [row["beat_id"] for row in immutable]:
                raise ValueError("locked planning chunk changed beat IDs or order")
            # A mixed narration unit can have one supported story and one story
            # with no footage. Never let the supported half hide that gap or
            # force the missing half onto its unrelated source. Feed the exact
            # model-authored topic back to the EXISTING acquisition path.
            missing_spans = []
            for row in raw_rows if isinstance(raw_rows, list) else []:
                if not isinstance(row, Mapping):
                    continue
                if route_only_affected_ids is not None and str(row["beat_id"]) not in route_only_affected_ids:
                    continue
                requirements = row.get("visual_requirements") or {}
                for scoped in requirements.get("spoken_spans", ()):
                    if isinstance(scoped, Mapping) and scoped.get("allowed_source_ids") == []:
                        query = " ".join([
                            *scoped.get("required_entities", ())[:2],
                            *scoped.get("preferred_scene_types", ())[:1],
                        ]).strip()[:120]
                        if not query:
                            raise ValueError("missing spoken-span route lacks a model-authored topic query")
                        missing_spans.append({"beat_id": str(row["beat_id"]), "query": query})
            if missing_spans:
                raise MissingVisualSourceRoute(missing_spans)
            empty_rows = (
                [
                    row for row in raw_rows
                    if isinstance(row, Mapping)
                    and row.get("allowed_source_ids") == []
                    and (route_only_affected_ids is None or str(row["beat_id"]) in route_only_affected_ids)
                ]
                if isinstance(raw_rows, list)
                else []
            )
            if empty_rows:
                expected_ids = [value["beat_id"] for value in immutable]
                actual_ids = [
                    str(value.get("beat_id", ""))
                    for value in raw_rows
                    if isinstance(value, Mapping)
                ]
                if actual_ids != expected_ids:
                    raise ValueError(
                        "locked planning chunk changed beat IDs or order: "
                        f"expected {expected_ids}, received {actual_ids}"
                    )
                missing_ids = [str(value["beat_id"]) for value in empty_rows]
                diagnosis_schema = {
                    "type": "object",
                    "additionalProperties": False,
                    "required": ["decisions"],
                    "properties": {
                        "decisions": {
                            "type": "array",
                            "minItems": len(missing_ids),
                            "maxItems": len(missing_ids),
                            "items": {
                                "type": "object",
                                "additionalProperties": False,
                                "required": ["beat_id", "allowed_source_ids", "search_query"],
                                "properties": {
                                    "beat_id": {"enum": missing_ids},
                                    "allowed_source_ids": {
                                        "type": "array",
                                        "items": {"enum": all_source_ids},
                                        "uniqueItems": True,
                                    },
                                    "search_query": {"type": "string", "maxLength": 120},
                                },
                            },
                        }
                    },
                }
                diagnosis = self.backend.infer_json(
                    task="autonomous_locked_beat_missing_route_diagnostic",
                    system_prompt=(
                        "Diagnose only the listed immutable narration beats whose "
                        "visual source route is empty. Use the source identity map "
                        "to choose existing source IDs only when their footage "
                        "materially matches the beat's named film, subject, or event. "
                        "Never choose an unrelated source to satisfy the schema. "
                        "If matching footage is absent, return an empty ID list and "
                        "one concise YouTube search query with the exact named "
                        "subject plus film, trailer, or scene; avoid long lists of "
                        "plot details. Return one decision per beat in input order."
                    ),
                    user_payload={
                        "missing_beats": [
                            {
                                "beat_id": str(row["beat_id"]),
                                "text": next(
                                    value["text"] for value in immutable
                                    if value["beat_id"] == row["beat_id"]
                                ),
                            }
                            for row in empty_rows
                        ],
                        "source_route_inventory": [
                            dict(value) for value in validated_source_route_inventory
                        ],
                    },
                    response_schema=_provider_compatible_schema(diagnosis_schema),
                )
                Draft202012Validator(diagnosis_schema).validate(dict(diagnosis))
                decisions = list(diagnosis["decisions"])
                if [str(value["beat_id"]) for value in decisions] != missing_ids:
                    raise ValueError("missing-route diagnosis changed beat IDs or order")
                decision_by_id = {str(value["beat_id"]): value for value in decisions}
                gaps: list[dict[str, str]] = []
                repaired_rows = []
                for row in raw_rows:
                    row = dict(row)
                    decision = decision_by_id.get(str(row.get("beat_id", "")))
                    if decision is not None:
                        route = list(decision["allowed_source_ids"])
                        if route:
                            row["allowed_source_ids"] = route
                            row["minimum_distinct_source_count"] = 1
                        else:
                            query = str(decision["search_query"]).strip()
                            if not query:
                                raise ValueError(
                                    "missing-route diagnosis omitted a search query"
                                )
                            gaps.append({"beat_id": str(row["beat_id"]), "query": query})
                    repaired_rows.append(row)
                if gaps:
                    raise MissingVisualSourceRoute(gaps)
                generated = {**dict(generated), "beats": repaired_rows}
            Draft202012Validator(chunk_response_schema).validate(
                dict(generated)
            )
            generated_rows = [dict(value) for value in generated["beats"]]
            expected_ids = [value["beat_id"] for value in immutable]
            actual_ids = [str(value.get("beat_id", "")) for value in generated_rows]
            if actual_ids != expected_ids:
                raise ValueError(
                    "locked planning chunk changed beat IDs or order: "
                    f"expected {expected_ids}, received {actual_ids}"
                )
            locked_text = {value["beat_id"]: value["text"] for value in immutable}
            canonical_by_id = {str(value["beat_id"]): value for value in chunk}
            for value in generated_rows:
                # The model supplies semantic metadata, routing, and evidence. The
                # user's narration is authoritative and is restored byte-for-byte.
                beat_id = str(value["beat_id"])
                canonical = canonical_by_id[beat_id]
                route_is_affected = (
                    route_only_affected_ids is None
                    or beat_id in route_only_affected_ids
                )
                route_owner = value if route_is_affected else canonical
                allowed_source_ids = list(
                    dict.fromkeys(
                        str(source_id)
                        for source_id in route_owner["allowed_source_ids"]
                    )
                )
                if not allowed_source_ids or any(
                    source_id not in all_source_ids for source_id in allowed_source_ids
                ):
                    raise ValueError(
                        f"locked beat {beat_id} received an invalid source route"
                    )
                multi_source = len(allowed_source_ids) > 1
                minimum_distinct_source_count = (
                    _validated_route_minimum_distinct_source_count(
                        {
                            **route_owner,
                            "routing_mode": (
                                "multi_source" if multi_source else "exclusive"
                            ),
                            "allowed_source_ids": allowed_source_ids,
                        },
                        require_true_multi_source=False,
                    )
                )
                contextual = multi_source or beat_id in contextual_repair_ids
                if route_only_retry:
                    beat_type = str(canonical["type"])
                    visual_support_requirement = str(
                        canonical["visual_support_requirement"]
                    )
                    semantic_owner = canonical
                else:
                    semantic_owner = value
                    beat_type = str(value["type"])
                    visual_support_requirement = (
                        _compatible_locked_beat_support_requirement(
                            beat_type,
                            str(value["visual_support_requirement"]),
                        )
                    )
                    if beat_id in contextual_repair_ids:
                        beat_type = "opinion_or_evaluation"
                        visual_support_requirement = "contextual_support_allowed"
                scoped_requirements = dict(semantic_owner["visual_requirements"])
                if route_only_retry and route_is_affected:
                    generated_spans = value["visual_requirements"]["spoken_spans"]
                    prior_spans = scoped_requirements.get("spoken_spans")
                    if prior_spans:
                        if len(prior_spans) != len(generated_spans) or any(
                            {k: v for k, v in old.items() if k != "allowed_source_ids"} !=
                            {k: v for k, v in new.items() if k != "allowed_source_ids"}
                            for old, new in zip(prior_spans, generated_spans)
                        ):
                            raise ValueError("route-only repair changed accepted spoken span semantics")
                    scoped_requirements["spoken_spans"] = generated_spans
                planned_beats.append(
                    {
                        **canonical,
                        "type": beat_type,
                        "entities": dict(semantic_owner["entities"]),
                        "time_period": str(semantic_owner["time_period"]),
                        "visual_requirements": scoped_requirements,
                        "visual_support_requirement": visual_support_requirement,
                        "importance": float(semantic_owner["importance"]),
                        "routing_mode": "multi_source" if multi_source else "exclusive",
                        "allowed_source_ids": allowed_source_ids,
                        "minimum_distinct_source_count": (
                            minimum_distinct_source_count
                        ),
                        "forbidden_source_ids": [
                            source_id
                            for source_id in all_source_ids
                            if source_id not in allowed_source_ids
                        ],
                        "routing_rationale": (
                            str(canonical["routing_rationale"])
                            if route_only_retry
                            and not route_is_affected
                            else
                            "Post-retrieval capacity repair reclassified this immutable "
                            "voiceover beat for relevant contextual B-roll; wording, source "
                            "identity, semantic VLM, and quality gates remain unchanged."
                            if beat_id in contextual_repair_ids
                            else "Sol routed the locked narration to the identified source "
                            "files; the complete Shot Catalog remains subject to downstream "
                            "retrieval and VLM verification."
                        ),
                        "evidence_refs": [
                            str(evidence_ref)
                            for evidence_ref in canonical.get(
                                "evidence_refs", ()
                            )
                        ] if route_only_retry and not route_is_affected else [
                            evidence_reference_by_source[source_id]
                            for source_id in allowed_source_ids
                            if source_id in evidence_reference_by_source
                        ],
                        "text": locked_text[beat_id],
                    }
                )

            return planned_beats

        request_limiter = getattr(self.backend, "request_limiter", None)
        worker_limit = int(getattr(request_limiter, "max_concurrent_requests", 1) or 1)
        planned_chunks = bounded_ordered_map(
            chunk_work, plan_chunk, max_workers=worker_limit,
            thread_name_prefix="sol-locked-route",
        )
        planned_beats = [row for chunk in planned_chunks for row in chunk]
        chapters = (
            route_only_chapters
            if route_only_chapters is not None
            else _chapters_from_planned_beats(
                planned_beats,
                chapter_starts=(canonical_ids[0],),
            )
        )
        result = {
            "title": str(brief["central_question"]),
            "thesis": str(brief["desired_takeaway"]),
            "chapters": chapters,
            "beats": planned_beats,
            "attempt": attempt,
            "editorial_brief": dict(brief),
        }
        Draft202012Validator(autonomous_plan_response_schema()).validate(result)
        return result

    def _editorial_brief(
        self,
        request: AutonomousEditRequest,
        evidence: Sequence[SourceEvidencePack],
        *,
        effective_required_source_ids: Sequence[str] | None = None,
    ) -> dict[str, Any]:
        request_payload = _planning_request_payload(
            request,
            effective_required_source_ids=effective_required_source_ids,
        )
        cache_key = fingerprint(
            {
                "planner_version": AUTONOMOUS_PLANNER_VERSION,
                "request_fingerprint": request.fingerprint,
                "required_source_ids": request_payload["required_source_ids"],
                "source_inventory": [_brief_source_projection(value) for value in evidence],
            }
        )
        cached = self._editorial_brief_cache.get(cache_key)
        if cached is not None:
            return dict(cached)
        generated = self.backend.infer_json(
            task="autonomous_multi_source_editorial_brief",
            system_prompt=_EDITORIAL_BRIEF_PROMPT,
            user_payload={
                "request": request_payload,
                "source_inventory": [_brief_source_projection(value) for value in evidence],
            },
            response_schema=_provider_compatible_schema(
                _editorial_brief_generation_schema()
            ),
        )
        brief = {
            "schema_version": EDITORIAL_BRIEF_VERSION,
            "user_instruction": request.instruction,
            **dict(generated),
        }
        Draft202012Validator(editorial_brief_schema()).validate(brief)
        self._editorial_brief_cache[cache_key] = dict(brief)
        return brief


class DeterministicFixturePlanningProvider:
    """Evidence-driven deterministic planner used only by explicit fixture mode."""

    name = "deterministic-fixture-autonomous-planner"
    mode = "fixture"

    def identity(self) -> Mapping[str, Any]:
        return {
            "name": self.name,
            "mode": self.mode,
            "version": AUTONOMOUS_PLANNER_VERSION,
            "model": "fixture-evidence-rules-v1",
            "credential_present": False,
        }

    def select_narration_delivery(
        self,
        *,
        script: str,
        instruction: str,
        target_duration: float,
        language: str,
        style: str,
        tts_model: str,
        configured_voice: str,
    ) -> Mapping[str, Any]:
        del instruction, target_duration, language, style, tts_model
        if not script.strip() or not configured_voice.strip():
            raise ValueError("fixture narration delivery requires script and voice")
        return {
            "voice_id": configured_voice.strip(),
            "emotion": "neutral",
            "speed": 1.0,
            "volume": 1.0,
            "pitch": 0,
            "rationale": "Fixture-only deterministic narration delivery.",
        }

    def plan_foley_events(
        self,
        *,
        instruction: str,
        language: str,
        style: str,
        shots: Sequence[Mapping[str, Any]],
    ) -> Mapping[str, Any]:
        del instruction, language, style, shots
        return {
            "events": [],
            "rationale": "Fixture mode does not synthesize optional Foley.",
        }

    def plan_slow_motion_events(
        self,
        *,
        instruction: str,
        language: str,
        style: str,
        shots: Sequence[Mapping[str, Any]],
        maximum_events: int,
    ) -> Mapping[str, Any]:
        del instruction, language, style, shots, maximum_events
        return {
            "events": [],
            "rationale": "Fixture mode leaves optional slow motion disabled per clip.",
        }

    def select_section_transition_cards(
        self,
        *,
        instruction: str,
        language: str,
        style: str,
        story_plan: Mapping[str, Any],
        beats: Sequence[Mapping[str, Any]],
        visual_beats: Sequence[Mapping[str, Any]],
        validation_feedback: Sequence[str] = (),
        previous_rejected_plan: Mapping[str, Any] | None = None,
    ) -> Mapping[str, Any]:
        del (
            instruction,
            language,
            style,
            story_plan,
            validation_feedback,
            previous_rejected_plan,
        )
        rows = [dict(value) for value in beats]
        visual_rows = [dict(value) for value in visual_beats]
        if len(rows) < 2:
            transitions: list[dict[str, Any]] = []
        else:
            text_value = str(rows[1].get("text") or "").strip()
            parent_id = str(rows[1]["beat_id"])
            selected_visual_row = next(
                (
                    value
                    for value in visual_rows
                    if str(value.get("narration_unit_id") or value.get("beat_id"))
                    == parent_id
                ),
                None,
            )
            selected_visual = (
                str(selected_visual_row["beat_id"])
                if selected_visual_row is not None
                else parent_id
            )
            grounded_title = (
                str(selected_visual_row.get("text") or "").strip()[:24]
                if selected_visual_row is not None
                else ""
            ) or text_value[:24] or "Next section"
            transitions = [
                {
                    "incoming_beat_id": parent_id,
                    "incoming_visual_beat_id": selected_visual,
                    "eyebrow": "Next",
                    "title": grounded_title,
                    "title_anchor": grounded_title,
                    "subtitle": "",
                    "design": _fixture_section_transition_design(),
                }
            ]
        return {
            "transitions": transitions,
            "rationale": "Fixture-only deterministic transition selection.",
        }

    def generate_initial_draft(
        self,
        *,
        instruction: str,
        target_duration: float,
        language: str,
        style: str,
        max_youtube_queries: int,
    ) -> Mapping[str, Any]:
        del target_duration, language, style
        subject = instruction.strip() or "fixture subject"
        return {
            "script": f"{subject}。这是仅供测试的初始文稿。",
            "script_anchor_claims": [subject],
            "youtube_queries": [f"{subject} official footage"][:max_youtube_queries],
            "editorial_rationale": "Fixture-only deterministic draft.",
        }

    def decide_material_feedback(
        self,
        request: AutonomousEditRequest,
        *,
        round_index: int,
        current_plan: Mapping[str, Any],
        infeasible_beats: Sequence[Mapping[str, Any]],
        source_inventory: Sequence[Mapping[str, Any]],
        prior_rounds: Sequence[Mapping[str, Any]],
        effective_required_source_ids: Sequence[str] | None = None,
        material_acquisition_authorized: bool = False,
    ) -> Mapping[str, Any]:
        _planning_request_payload(
            request,
            effective_required_source_ids=effective_required_source_ids,
        )
        del current_plan, prior_rounds
        labels = {
            str(value.get("source_id", "")): str(value.get("display_name", ""))
            for value in source_inventory
        }
        decisions: list[dict[str, Any]] = []
        normalized_anchors = tuple(
            _normalized_prose(value) for value in request.script_anchor_claims
        )
        for row in infeasible_beats:
            text_value = str(row["text"])
            global_assignment_contention = (
                str(row.get("capacity_analysis_kind") or "")
                == "global_assignment_contention"
            )
            anchored = any(
                value and value in _normalized_prose(text_value)
                for value in normalized_anchors
            )
            acquisition_allowed = (
                bool(material_acquisition_authorized)
                and round_index <= request.material_feedback_max_rounds
            )
            acquire = acquisition_allowed and (
                global_assignment_contention or anchored
            )
            allowed = [str(value) for value in row.get("allowed_source_ids", ())]
            source_label = labels.get(allowed[0], "") if allowed else ""
            action = (
                "acquire_material"
                if acquire
                else "manual_resolution"
                if anchored
                else "adapt_script"
            )
            decisions.append(
                {
                    "beat_id": str(row["beat_id"]),
                    "action": action,
                    "reason": (
                        "Fixture solver-proven global contention requires independent "
                        "supplemental footage."
                        if global_assignment_contention and acquire
                        else (
                            "Fixture solver-proven global contention exhausted its "
                            "bounded acquisition rounds and uses script adaptation."
                            if global_assignment_contention and not anchored
                            else (
                                "Fixture anchor gap requests supplemental footage."
                                if acquire
                                else "Fixture non-anchor gap permits script adaptation."
                            )
                        )
                    ),
                    "youtube_query": (
                        f"{source_label} {text_value} official footage".strip()
                        if acquire
                        else ""
                    ),
                    "target_source_ids": (
                        []
                        if action in {"acquire_material", "manual_resolution"}
                        else allowed
                    ),
                    "target_beat_type": "",
                    "preserve_text_exactly": False,
                    "adaptation_goal": (
                        ""
                        if action != "adapt_script"
                        else "merge_or_compress"
                        if global_assignment_contention
                        else "fit_duration"
                    ),
                    "required_removed_text_fragments": [],
                }
            )
        return {
            "decisions": decisions,
            "duration_redistribution_targets": [],
            "revision_strategy": "Fixture-only deterministic material feedback.",
        }

    def decide_source_analysis_budget(
        self,
        request: AutonomousEditRequest,
        *,
        sources: Sequence[Mapping[str, Any]],
        material_context: Mapping[str, Any],
        effective_required_source_ids: Sequence[str] | None = None,
    ) -> Mapping[str, Any]:
        _planning_request_payload(
            request,
            effective_required_source_ids=effective_required_source_ids,
        )
        del request, material_context
        return {
            "plans": [
                {
                    "source_id": str(value["source_id"]),
                    "analysis_mode": "full",
                    "max_shots": 240,
                    "reason": "Fixture analysis remains deterministic and complete.",
                }
                for value in sources
            ],
            "monitoring_summary": "Fixture-only source analysis budget.",
        }

    def generate(
        self,
        request: AutonomousEditRequest,
        evidence: Sequence[SourceEvidencePack],
        *,
        attempt: int,
        critic_feedback: Sequence[str],
        overrides: Mapping[str, Any],
        effective_required_source_ids: Sequence[str] | None = None,
    ) -> Mapping[str, Any]:
        _planning_request_payload(
            request,
            effective_required_source_ids=effective_required_source_ids,
        )
        del critic_feedback
        evidence_by_source = {value.source_id: value for value in evidence}
        override_beats = overrides.get("beats")
        script_text = str(overrides.get("script_text") or "").strip()
        if isinstance(override_beats, list) and override_beats:
            beat_rows = [dict(value) for value in override_beats]
        else:
            beat_rows = []
            # The production assignment policy caps one clip at eight seconds.  The
            # fixture planner therefore emits a deterministic number of short beats
            # instead of asking one candidate to cover half of the narration.  This
            # is planning at the existing policy boundary, not a relaxed media gate.
            beats_per_source = max(
                1,
                math.ceil(request.target_duration / (7.5 * len(request.sources))),
            )
            beat_count = beats_per_source * len(request.sources)
            script_parts = _fixture_script_parts(script_text, beat_count)
            for offset in range(beat_count):
                index = offset + 1
                source = request.sources[offset % len(request.sources)]
                pack = evidence_by_source[source.source_id]
                first_segment = str(pack.segments[0]["text"]) if pack.segments else ""
                if not first_segment:
                    raise ValueError(
                        "script-first fixture planning requires Transcript evidence for every source"
                    )
                sequence = offset // len(request.sources) + 1
                narration = script_parts[offset] if script_parts else (
                    f"Evidence chapter {sequence} from {source.display_name} explains "
                    f"why {first_segment} matters"
                )
                beat_rows.append(
                    {
                        "beat_id": f"beat_{index:04d}",
                        "text": narration,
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
                        "importance": 0.8,
                    }
                )
        chapters: list[dict[str, Any]] = []
        planned_beats: list[dict[str, Any]] = []
        for index, beat in enumerate(beat_rows):
            source = request.sources[index % len(request.sources)]
            pack = evidence_by_source[source.source_id]
            refs = [str(value["qualified_id"]) for value in pack.segments]
            chapters.append(
                {
                    "chapter_id": f"chapter_{index + 1:04d}",
                    "title": f"Evidence from {source.display_name}",
                    "objective": str(beat["text"]),
                    "source_ids": [source.source_id],
                    "evidence_refs": refs,
                }
            )
            planned_beats.append(
                {
                    **beat,
                    "routing_mode": "exclusive",
                    "allowed_source_ids": [source.source_id],
                    "minimum_distinct_source_count": 1,
                    "forbidden_source_ids": [
                        value.source_id for value in request.sources if value.source_id != source.source_id
                    ],
                    "routing_rationale": "Fixture route is derived from the selected evidence pack.",
                    "evidence_refs": refs,
                }
            )
        return {
            "editorial_brief": _fixture_editorial_brief(request),
            "title": "Fixture transcript-led multi-source story",
            "thesis": "The user instruction determines the argument before visual retrieval.",
            "chapters": chapters,
            "beats": planned_beats,
            "attempt": attempt,
        }


@dataclass(frozen=True)
class OpenAICompatibleTTSConfig:
    base_url: str
    api_key: str
    model: str
    voice: str
    timeout_seconds: float = 300.0

    def validate(self) -> None:
        for value, label in (
            (self.base_url, "TTS base_url"), (self.api_key, "TTS api_key"),
            (self.model, "TTS model"), (self.voice, "TTS voice"),
        ):
            if not isinstance(value, str) or not value.strip():
                raise ValueError(f"{label} is required for production autonomous narration")
        if self.timeout_seconds <= 0:
            raise ValueError("TTS timeout must be positive")


class OpenAICompatibleTTSProvider:
    name = "openai-compatible-unified-tts"
    mode = "production"

    def __init__(
        self, config: OpenAICompatibleTTSConfig, *, session: requests.Session | None = None
    ) -> None:
        config.validate()
        self.config = config
        self.session = session or requests.Session()
        self.audit_records: list[dict[str, Any]] = []

    def identity(self) -> Mapping[str, Any]:
        return {
            "name": self.name,
            "mode": self.mode,
            "version": TTS_PROVIDER_VERSION,
            "model": self.config.model,
            "voice": self.config.voice,
            "credential_present": bool(self.config.api_key),
        }

    def synthesize(
        self,
        text: str,
        output_path: Path,
        *,
        language: str,
        target_duration: float,
        delivery_direction: Mapping[str, Any] | None = None,
    ) -> Mapping[str, Any]:
        if delivery_direction is not None:
            raise ValueError("OpenAI-compatible TTS does not accept MiniMax delivery direction")
        del target_duration
        script = text.strip()
        if not script:
            raise ValueError("TTS script must not be empty")
        endpoint = self.config.base_url.rstrip("/")
        if not endpoint.endswith("/audio/speech"):
            endpoint += "/audio/speech"
        request_payload = {
            "model": self.config.model,
            "voice": self.config.voice,
            "input": script,
            "response_format": "wav",
        }
        response = self.session.post(
            endpoint,
            headers={
                "Authorization": f"Bearer {self.config.api_key}",
                "Content-Type": "application/json",
                "Accept": "audio/wav",
            },
            json=request_payload,
            timeout=self.config.timeout_seconds,
        )
        response.raise_for_status()
        audio = bytes(response.content)
        if len(audio) < 44 or audio[:4] != b"RIFF" or audio[8:12] != b"WAVE":
            raise ValueError("production TTS did not return a valid WAV payload")
        output_path.parent.mkdir(parents=True, exist_ok=True)
        partial = output_path.with_name(f".{output_path.name}.partial")
        partial.write_bytes(audio)
        partial.replace(output_path)
        audit = {
            "provider": self.name,
            "mode": self.mode,
            "model": self.config.model,
            "voice": self.config.voice,
            "language": language,
            "script_sha256": hashlib.sha256(script.encode("utf-8")).hexdigest(),
            "response_sha256": hashlib.sha256(audio).hexdigest(),
            "bytes": len(audio),
        }
        self.audit_records.append(audit)
        return audit


@dataclass(frozen=True)
class MiniMaxTTSConfig:
    """Configuration for MiniMax's native synchronous text-to-audio API."""

    api_key: str
    endpoint: str = MINIMAX_TTS_DEFAULT_ENDPOINT
    model: str = "speech-2.8-hd"
    voice: str = "English_Kind-heartedGirl"
    speed: float = 1.0
    volume: float = 1.0
    pitch: int = 0
    timeout_seconds: float = 300.0
    maximum_fit_attempts: int = 2

    def validate(self) -> None:
        for value, label in (
            (self.api_key, "MiniMax API key"),
            (self.endpoint, "MiniMax TTS endpoint"),
            (self.model, "MiniMax TTS model"),
            (self.voice, "MiniMax TTS voice"),
        ):
            if not isinstance(value, str) or not value.strip():
                raise ValueError(f"{label} is required")
        parsed = urlparse(self.endpoint.strip())
        if (
            parsed.scheme.casefold() != "https"
            or parsed.hostname not in MINIMAX_TTS_ALLOWED_HOSTS
            or parsed.username is not None
            or parsed.password is not None
            or parsed.query
            or parsed.fragment
        ):
            raise ValueError("MiniMax TTS endpoint must be an approved HTTPS API endpoint")
        if parsed.path.rstrip("/") not in {"", "/v1", "/v1/t2a_v2"}:
            raise ValueError("MiniMax TTS endpoint path must resolve to /v1/t2a_v2")
        if not self.model.strip().startswith("speech-"):
            raise ValueError("MiniMax TTS model must be a speech model")
        if isinstance(self.speed, bool) or not isinstance(self.speed, (int, float)):
            raise TypeError("MiniMax TTS speed must be numeric")
        if not 0.5 <= float(self.speed) <= 2.0:
            raise ValueError("MiniMax TTS speed must be in [0.5, 2.0]")
        if isinstance(self.volume, bool) or not isinstance(self.volume, (int, float)):
            raise TypeError("MiniMax TTS volume must be numeric")
        if not 0.0 < float(self.volume) <= 10.0:
            raise ValueError("MiniMax TTS volume must be in (0, 10]")
        if isinstance(self.pitch, bool) or not isinstance(self.pitch, int):
            raise TypeError("MiniMax TTS pitch must be an integer")
        if not -12 <= self.pitch <= 12:
            raise ValueError("MiniMax TTS pitch must be in [-12, 12]")
        if self.timeout_seconds <= 0:
            raise ValueError("MiniMax TTS timeout must be positive")
        if (
            isinstance(self.maximum_fit_attempts, bool)
            or not isinstance(self.maximum_fit_attempts, int)
            or not 1 <= self.maximum_fit_attempts <= 3
        ):
            raise ValueError("MiniMax TTS maximum_fit_attempts must be an integer in [1, 3]")

    def resolved_endpoint(self) -> str:
        endpoint = self.endpoint.strip().rstrip("/")
        if endpoint.endswith("/v1/t2a_v2"):
            return endpoint
        if endpoint.endswith("/v1"):
            return endpoint + "/t2a_v2"
        return endpoint + "/v1/t2a_v2"


def _minimax_language_boost(language: str) -> str:
    normalized = str(language).strip().casefold()
    if normalized.startswith("zh"):
        return "Chinese"
    if normalized.startswith("en"):
        return "English"
    return "auto"


def _validated_minimax_delivery_direction(
    config: MiniMaxTTSConfig,
    direction: Mapping[str, Any] | None,
) -> dict[str, Any]:
    if direction is None:
        return {
            "voice_id": config.voice.strip(),
            "emotion": "neutral",
            "speed": float(config.speed),
            "volume": float(config.volume),
            "pitch": config.pitch,
            "rationale": "Configured MiniMax delivery fallback.",
        }
    allowed_voices = [
        voice_id
        for voice_id, _description in (
            *MINIMAX_NARRATION_VOICE_OPTIONS,
            *MINIMAX_ENGLISH_NARRATION_VOICE_OPTIONS,
        )
    ]
    configured_voice = config.voice.strip()
    if configured_voice not in allowed_voices:
        allowed_voices.append(configured_voice)
    result = dict(direction)
    Draft202012Validator(
        minimax_narration_delivery_response_schema(allowed_voices)
    ).validate(result)
    return result


class MiniMaxTTSProvider:
    """MiniMax neural narration with native-speed duration fitting and WAV output."""

    name = "minimax-unified-tts"
    mode = "production"

    def __init__(
        self, config: MiniMaxTTSConfig, *, session: requests.Session | None = None
    ) -> None:
        config.validate()
        self.config = config
        self.session = session or requests.Session()
        self.audit_records: list[dict[str, Any]] = []

    def identity(self) -> Mapping[str, Any]:
        return {
            "name": self.name,
            "mode": self.mode,
            "version": MINIMAX_TTS_VERSION,
            "model": self.config.model.strip(),
            "voice": self.config.voice.strip(),
            "speed": float(self.config.speed),
            "volume": float(self.config.volume),
            "pitch": self.config.pitch,
            "endpoint": self.config.resolved_endpoint(),
            "endpoint_type": "online-neural-tts",
            "credential_present": bool(self.config.api_key.strip()),
            "production_backend": True,
            "duration_fit": "bounded-native-speech-speed",
            "delivery_direction_policy": (
                MINIMAX_NARRATION_DELIVERY_POLICY_VERSION
            ),
            "maximum_fit_attempts": self.config.maximum_fit_attempts,
            "output_format": "pcm-wav-32000-mono",
        }

    def synthesize(
        self,
        text: str,
        output_path: Path,
        *,
        language: str,
        target_duration: float,
        delivery_direction: Mapping[str, Any] | None = None,
    ) -> Mapping[str, Any]:
        script = text.strip()
        if not script:
            raise ValueError("MiniMax TTS script must not be empty")
        if len(script) >= 10_000:
            raise ValueError("MiniMax synchronous TTS script must contain fewer than 10000 characters")
        if (
            isinstance(target_duration, bool)
            or not isinstance(target_duration, (int, float))
            or target_duration <= 0
        ):
            raise ValueError("MiniMax TTS target_duration must be positive")
        if not isinstance(language, str) or not language.strip():
            raise ValueError("MiniMax TTS language must not be empty")

        delivery = _validated_minimax_delivery_direction(
            self.config, delivery_direction
        )
        output_path = Path(output_path).expanduser().resolve()
        output_path.parent.mkdir(parents=True, exist_ok=True)
        allowed_delta = max(
            3.0,
            float(target_duration) * NARRATION_DURATION_TOLERANCE_RATIO,
        )
        requested_speed = float(delivery["speed"])
        speed = requested_speed
        attempts: list[dict[str, Any]] = []
        candidates: list[tuple[dict[str, Any], bytes]] = []
        for _attempt_index in range(self.config.maximum_fit_attempts):
            audio, response_metadata = self._request_audio(
                script,
                language=language,
                speed=speed,
                voice_id=str(delivery["voice_id"]),
                volume=float(delivery["volume"]),
                pitch=int(delivery["pitch"]),
                emotion=(
                    None
                    if delivery["emotion"] == "neutral"
                    else str(delivery["emotion"])
                ),
            )
            duration = _wav_bytes_duration(audio)
            attempt = {
                "speed": round(speed, 4),
                "duration": round(duration, 6),
                "api_audio_length_ms": response_metadata["audio_length_ms"],
                "trace_id": response_metadata["trace_id"],
            }
            attempts.append(attempt)
            candidates.append((attempt, audio))
            if abs(duration - float(target_duration)) <= allowed_delta + 1e-6:
                break
            adjusted = max(
                0.5,
                min(2.0, speed * duration / float(target_duration)),
            )
            adjusted = round(adjusted, 4)
            if abs(adjusted - speed) < 0.0001:
                break
            speed = adjusted

        chosen, audio = min(
            candidates,
            key=lambda item: (
                abs(float(item[0]["duration"]) - float(target_duration)),
                abs(float(item[0]["speed"]) - requested_speed),
            ),
        )
        partial = output_path.with_name(f".{output_path.name}.partial")
        partial.write_bytes(audio)
        os.replace(partial, output_path)
        audit = {
            "provider": self.name,
            "mode": self.mode,
            "model": self.config.model.strip(),
            "voice": str(delivery["voice_id"]),
            "language": language,
            "language_boost": _minimax_language_boost(language),
            "native_speed": float(chosen["speed"]),
            "requested_speed": requested_speed,
            "volume": float(delivery["volume"]),
            "pitch": int(delivery["pitch"]),
            "emotion": str(delivery["emotion"]),
            "delivery_direction": (
                dict(delivery_direction)
                if delivery_direction is not None
                else None
            ),
            "duration": float(chosen["duration"]),
            "target_duration": float(target_duration),
            "duration_fit_attempts": attempts,
            "script_sha256": hashlib.sha256(script.encode("utf-8")).hexdigest(),
            "response_sha256": hashlib.sha256(audio).hexdigest(),
            "bytes": len(audio),
            "human_speech": True,
            "neural_voice": True,
        }
        self.audit_records.append(audit)
        return audit

    def _request_audio(
        self,
        script: str,
        *,
        language: str,
        speed: float,
        voice_id: str,
        volume: float,
        pitch: int,
        emotion: str | None,
    ) -> tuple[bytes, dict[str, Any]]:
        request_payload = {
            "model": self.config.model.strip(),
            "text": script,
            "stream": False,
            "language_boost": _minimax_language_boost(language),
            "output_format": "hex",
            "voice_setting": {
                "voice_id": voice_id,
                "speed": round(speed, 4),
                "vol": volume,
                "pitch": pitch,
            },
            "audio_setting": {
                "sample_rate": 32000,
                "bitrate": 128000,
                "format": "wav",
                "channel": 1,
            },
            "subtitle_enable": False,
            "aigc_watermark": False,
        }
        if emotion is not None:
            request_payload["voice_setting"]["emotion"] = emotion
        try:
            response = self.session.post(
                self.config.resolved_endpoint(),
                headers={
                    "Authorization": f"Bearer {self.config.api_key.strip()}",
                    "Content-Type": "application/json",
                    "Accept": "application/json",
                },
                json=request_payload,
                timeout=self.config.timeout_seconds,
            )
            response.raise_for_status()
        except requests.RequestException as exc:
            status = getattr(getattr(exc, "response", None), "status_code", None)
            detail = f" (HTTP {status})" if status is not None else ""
            raise RuntimeError(f"MiniMax TTS request failed{detail}") from exc
        try:
            payload = response.json()
        except (TypeError, ValueError) as exc:
            raise RuntimeError("MiniMax TTS returned a non-JSON response") from exc
        if not isinstance(payload, Mapping):
            raise RuntimeError("MiniMax TTS response must be an object")
        base_resp = payload.get("base_resp")
        if not isinstance(base_resp, Mapping) or base_resp.get("status_code") != 0:
            status_code = base_resp.get("status_code") if isinstance(base_resp, Mapping) else None
            status_msg = base_resp.get("status_msg") if isinstance(base_resp, Mapping) else None
            raise RuntimeError(
                f"MiniMax TTS API failed: status_code={status_code}, status_msg={status_msg}"
            )
        data = payload.get("data")
        if not isinstance(data, Mapping) or data.get("status") != 2:
            raise RuntimeError("MiniMax TTS response did not complete audio synthesis")
        encoded = data.get("audio")
        if not isinstance(encoded, str) or not encoded.strip():
            raise RuntimeError("MiniMax TTS response contained no audio")
        try:
            audio = bytes.fromhex(encoded)
        except ValueError as exc:
            raise RuntimeError("MiniMax TTS response audio was not valid hexadecimal data") from exc
        _wav_bytes_duration(audio)
        extra_info = payload.get("extra_info")
        audio_length = extra_info.get("audio_length") if isinstance(extra_info, Mapping) else None
        trace_id = payload.get("trace_id")
        return audio, {
            "audio_length_ms": (
                int(audio_length)
                if isinstance(audio_length, (int, float)) and not isinstance(audio_length, bool)
                else None
            ),
            "trace_id": str(trace_id) if isinstance(trace_id, str) else None,
        }


@dataclass(frozen=True)
class EdgeNeuralTTSConfig:
    """Configuration for natural Microsoft neural narration through edge-tts."""

    ffmpeg_path: Path
    voice: str = "en-US-JennyNeural"
    rate: str = "-5%"
    pitch: str = "-2Hz"
    volume: str = "+0%"
    timeout_seconds: float = 300.0

    def validate(self) -> None:
        if not isinstance(self.voice, str) or not self.voice.strip():
            raise ValueError("Edge neural TTS voice is required")
        if re.fullmatch(r"[+-]\d+%", self.rate or "") is None:
            raise ValueError("Edge neural TTS rate must use signed percentage syntax")
        if re.fullmatch(r"[+-]\d+Hz", self.pitch or "") is None:
            raise ValueError("Edge neural TTS pitch must use signed Hz syntax")
        if re.fullmatch(r"[+-]\d+%", self.volume or "") is None:
            raise ValueError("Edge neural TTS volume must use signed percentage syntax")
        ffmpeg = Path(self.ffmpeg_path).expanduser().resolve()
        if not ffmpeg.is_file():
            raise FileNotFoundError(f"Edge neural TTS FFmpeg is unavailable: {ffmpeg}")
        if self.timeout_seconds <= 0:
            raise ValueError("Edge neural TTS timeout must be positive")


class EdgeNeuralTTSProvider:
    """Online neural narration with explicit prosody and deterministic WAV output.

    edge-tts returns compressed audio.  The provider transcodes that response to a
    mono 48 kHz PCM WAV so the existing production narration and renderer contracts
    continue to validate the same media shape as the local SAPI provider.
    """

    name = "edge-neural-unified-tts"
    mode = "production"

    def __init__(self, config: EdgeNeuralTTSConfig) -> None:
        config.validate()
        try:
            import edge_tts  # noqa: F401
        except ImportError as exc:
            raise RuntimeError("edge-tts is not installed in the active Python environment") from exc
        self.config = config
        self.audit_records: list[dict[str, Any]] = []

    def identity(self) -> Mapping[str, Any]:
        return {
            "name": self.name,
            "mode": self.mode,
            "version": EDGE_NEURAL_TTS_VERSION,
            "model": "microsoft-edge-neural-speech",
            "voice": self.config.voice,
            "rate": self.config.rate,
            "pitch": self.config.pitch,
            "volume": self.config.volume,
            "endpoint_type": "online-neural-tts",
            "credential_present": True,
            "credential_type": "not-required",
            "production_backend": True,
            "output_format": "pcm_s16le-48000-mono-wav",
        }

    def synthesize(
        self,
        text: str,
        output_path: Path,
        *,
        language: str,
        target_duration: float,
        delivery_direction: Mapping[str, Any] | None = None,
    ) -> Mapping[str, Any]:
        if delivery_direction is not None:
            raise ValueError("Edge neural TTS does not accept MiniMax delivery direction")
        script = text.strip()
        if not script:
            raise ValueError("Edge neural TTS script must not be empty")
        if language.casefold().split("-")[0] != self.config.voice.casefold().split("-")[0]:
            raise ValueError("configured Edge neural production voice does not match the requested language")
        if not isinstance(target_duration, (int, float)) or isinstance(target_duration, bool) or target_duration <= 0:
            raise ValueError("Edge neural TTS target_duration must be positive")

        output_path = Path(output_path).expanduser().resolve()
        output_path.parent.mkdir(parents=True, exist_ok=True)
        creationflags = getattr(subprocess, "CREATE_NO_WINDOW", 0)
        with tempfile.TemporaryDirectory(prefix="edge-neural-tts-", dir=output_path.parent) as directory:
            temporary = Path(directory)
            script_path = temporary / "narration.txt"
            media_path = temporary / "narration.mp3"
            wav_path = temporary / "narration.wav"
            boundary_path = temporary / "sentence_boundaries.srt"
            script_path.write_text(script, encoding="utf-8")
            synthesis = subprocess.run(
                [
                    sys.executable,
                    "-m",
                    "edge_tts",
                    "--voice",
                    self.config.voice,
                    f"--rate={self.config.rate}",
                    f"--pitch={self.config.pitch}",
                    f"--volume={self.config.volume}",
                    "--file",
                    str(script_path),
                    "--write-media",
                    str(media_path),
                    "--write-subtitles",
                    str(boundary_path),
                ],
                capture_output=True,
                text=True,
                timeout=self.config.timeout_seconds,
                creationflags=creationflags,
                check=False,
            )
            if (
                synthesis.returncode != 0
                or not media_path.is_file()
                or media_path.stat().st_size == 0
                or not boundary_path.is_file()
                or boundary_path.stat().st_size == 0
            ):
                detail = (synthesis.stderr or synthesis.stdout or "unknown edge-tts failure").strip()
                raise RuntimeError(f"Edge neural TTS synthesis failed: {detail}")
            boundary_text = boundary_path.read_text(encoding="utf-8")
            boundary_count = boundary_text.count(" --> ")
            if boundary_count <= 0:
                raise RuntimeError(
                    "Edge neural TTS synthesis returned no sentence boundaries"
                )
            transcode = subprocess.run(
                [
                    str(Path(self.config.ffmpeg_path).expanduser().resolve()),
                    "-hide_banner",
                    "-loglevel",
                    "error",
                    "-y",
                    "-i",
                    str(media_path),
                    "-ac",
                    "1",
                    "-ar",
                    "48000",
                    "-c:a",
                    "pcm_s16le",
                    str(wav_path),
                ],
                capture_output=True,
                text=True,
                timeout=self.config.timeout_seconds,
                creationflags=creationflags,
                check=False,
            )
            if transcode.returncode != 0 or not wav_path.is_file() or wav_path.stat().st_size < 44:
                detail = (transcode.stderr or transcode.stdout or "unknown FFmpeg failure").strip()
                raise RuntimeError(f"Edge neural TTS WAV transcode failed: {detail}")
            duration = _wav_duration(wav_path)
            partial = output_path.with_name(f".{output_path.name}.partial")
            partial.write_bytes(wav_path.read_bytes())
            os.replace(partial, output_path)

            sentence_boundary_path = output_path.with_name(
                f"{output_path.stem}.sentence_boundaries.srt"
            )
            boundary_partial = sentence_boundary_path.with_name(
                f".{sentence_boundary_path.name}.partial"
            )
            boundary_partial.write_text(
                boundary_text,
                encoding="utf-8",
                newline="\n",
            )
            os.replace(boundary_partial, sentence_boundary_path)

        audio = output_path.read_bytes()
        boundary_bytes = sentence_boundary_path.read_bytes()
        audit = {
            "provider": self.name,
            "mode": self.mode,
            "model": "microsoft-edge-neural-speech",
            "voice": self.config.voice,
            "language": language,
            "rate": self.config.rate,
            "pitch": self.config.pitch,
            "volume": self.config.volume,
            "duration": round(duration, 6),
            "target_duration": float(target_duration),
            "script_sha256": hashlib.sha256(script.encode("utf-8")).hexdigest(),
            "response_sha256": hashlib.sha256(audio).hexdigest(),
            "bytes": len(audio),
            "sentence_boundary_path": sentence_boundary_path.name,
            "sentence_boundary_sha256": hashlib.sha256(boundary_bytes).hexdigest(),
            "sentence_boundary_count": boundary_count,
            "sentence_boundary_source": "edge-tts SentenceBoundary metadata",
            "human_speech": True,
            "neural_voice": True,
        }
        self.audit_records.append(audit)
        return audit


@dataclass(frozen=True)
class WindowsSapiTTSConfig:
    """Configuration for the machine-local Windows production speech provider."""

    voice: str = "Microsoft Huihui Desktop"
    powershell_path: Path = Path(
        r"C:\Windows\System32\WindowsPowerShell\v1.0\powershell.exe"
    )
    maximum_absolute_rate: int = 3
    timeout_seconds: float = 300.0

    def validate(self) -> None:
        if not isinstance(self.voice, str) or not self.voice.strip():
            raise ValueError("Windows SAPI voice is required")
        powershell = Path(self.powershell_path).expanduser().resolve()
        if not powershell.is_file():
            raise FileNotFoundError(f"Windows PowerShell is unavailable: {powershell}")
        if not isinstance(self.maximum_absolute_rate, int) or not 0 <= self.maximum_absolute_rate <= 10:
            raise ValueError("Windows SAPI maximum_absolute_rate must be an integer in [0, 10]")
        if self.timeout_seconds <= 0:
            raise ValueError("Windows SAPI timeout must be positive")


class WindowsSapiTTSProvider:
    """Real local zh-CN narration through the installed Windows System.Speech voice.

    The provider performs a bounded speech-rate fit because System.Speech controls
    delivery rate rather than accepting an exact duration.  It never pads with a
    test tone, substitutes silence, or time-stretches generated speech.
    """

    name = "windows-sapi-unified-tts"
    mode = "production"

    def __init__(self, config: WindowsSapiTTSConfig | None = None) -> None:
        self.config = config or WindowsSapiTTSConfig()
        self.config.validate()
        self.script_path = Path(__file__).with_name("windows_sapi_tts.ps1").resolve()
        if not self.script_path.is_file():
            raise FileNotFoundError(f"Windows SAPI helper is unavailable: {self.script_path}")
        voices: tuple[str, ...] = ()
        failures: list[str] = []
        self.voice = None
        for _attempt in range(3):
            try:
                voices = self.available_voices()
            except RuntimeError as exc:
                failures.append(str(exc))
                continue
            self.voice = self._resolve_voice(self.config.voice, voices)
            if self.voice is not None:
                break
        if self.voice is None:
            detail = f"; discovery failures={failures}" if failures else ""
            raise RuntimeError(
                f"configured Windows SAPI voice is unavailable: {self.config.voice}; "
                f"installed voices={voices}{detail}"
            )
        self.audit_records: list[dict[str, Any]] = []

    @staticmethod
    def _resolve_voice(configured: str, installed: Sequence[str]) -> str | None:
        """Resolve stable SAPI names across Windows locale suffix variants."""

        requested = configured.strip()
        exact = [voice for voice in installed if voice.casefold() == requested.casefold()]
        if len(exact) == 1:
            return exact[0]
        qualified_prefix = f"{requested} - ".casefold()
        compatible = [
            voice for voice in installed if voice.casefold().startswith(qualified_prefix)
        ]
        return compatible[0] if len(compatible) == 1 else None

    def identity(self) -> Mapping[str, Any]:
        return {
            "name": self.name,
            "mode": self.mode,
            "version": WINDOWS_SAPI_TTS_VERSION,
            "model": "windows-system-speech",
            "voice": self.voice,
            "endpoint_type": "local",
            "credential_present": True,
            "production_backend": True,
            "duration_fit": "bounded-native-speech-rate",
            "maximum_absolute_rate": self.config.maximum_absolute_rate,
        }

    def available_voices(self) -> tuple[str, ...]:
        result = self._run_helper("-ListVoices")
        return tuple(sorted(value.strip() for value in result.stdout.splitlines() if value.strip()))

    def validate_runtime(self) -> None:
        """Verify that the installed voice can create real audio, not only enumerate."""

        encoded = base64.b64encode("语音自检".encode("utf-8")).decode("ascii")
        with tempfile.TemporaryDirectory(prefix="sapi-tts-probe-") as directory:
            self._synthesize_rate(encoded, Path(directory), 0)

    def synthesize(
        self,
        text: str,
        output_path: Path,
        *,
        language: str,
        target_duration: float,
        delivery_direction: Mapping[str, Any] | None = None,
    ) -> Mapping[str, Any]:
        if delivery_direction is not None:
            raise ValueError("Windows SAPI TTS does not accept MiniMax delivery direction")
        script = text.strip()
        if not script:
            raise ValueError("Windows SAPI script must not be empty")
        if not isinstance(target_duration, (int, float)) or isinstance(target_duration, bool) or target_duration <= 0:
            raise ValueError("Windows SAPI target_duration must be positive")
        if not language.casefold().startswith("zh"):
            raise ValueError("Microsoft Huihui Desktop production narration requires a zh language")

        output_path = Path(output_path).expanduser().resolve()
        output_path.parent.mkdir(parents=True, exist_ok=True)
        encoded = base64.b64encode(script.encode("utf-8")).decode("ascii")
        attempts: list[dict[str, Any]] = []
        maximum = self.config.maximum_absolute_rate
        with tempfile.TemporaryDirectory(prefix="sapi-tts-", dir=output_path.parent) as directory:
            temporary = Path(directory)
            first = self._synthesize_rate(encoded, temporary, 0)
            first_duration = _wav_duration(first)
            attempts.append({"rate": 0, "duration": round(first_duration, 6)})

            candidates = [0]
            if maximum:
                ratio = first_duration / float(target_duration)
                estimated = round(math.log(max(ratio, 1e-6), 1.1))
                estimated = max(-maximum, min(maximum, estimated))
                for rate in (estimated, estimated - 1, estimated + 1):
                    bounded = max(-maximum, min(maximum, rate))
                    if bounded not in candidates:
                        candidates.append(bounded)

            paths = {0: first}
            for rate in candidates[1:]:
                candidate = self._synthesize_rate(encoded, temporary, rate)
                paths[rate] = candidate
                attempts.append({"rate": rate, "duration": round(_wav_duration(candidate), 6)})
            chosen = min(
                attempts,
                key=lambda value: (
                    abs(float(value["duration"]) - float(target_duration)),
                    abs(int(value["rate"])),
                    int(value["rate"]),
                ),
            )
            chosen_path = paths[int(chosen["rate"])]
            partial = output_path.with_name(f".{output_path.name}.partial")
            partial.write_bytes(chosen_path.read_bytes())
            os.replace(partial, output_path)

        audio = output_path.read_bytes()
        audit = {
            "provider": self.name,
            "mode": self.mode,
            "model": "windows-system-speech",
            "voice": self.voice,
            "language": language,
            "native_rate": int(chosen["rate"]),
            "duration": float(chosen["duration"]),
            "target_duration": float(target_duration),
            "duration_fit_attempts": attempts,
            "script_sha256": hashlib.sha256(script.encode("utf-8")).hexdigest(),
            "response_sha256": hashlib.sha256(audio).hexdigest(),
            "bytes": len(audio),
            "human_speech": True,
        }
        self.audit_records.append(audit)
        return audit

    def _synthesize_rate(self, text_base64: str, directory: Path, rate: int) -> Path:
        output = directory / f"narration-rate-{rate:+d}.wav"
        self._run_helper(
            "-TextBase64", text_base64,
            "-OutputPath", str(output),
            "-Voice", self.voice,
            "-Rate", str(rate),
        )
        if not output.is_file() or output.stat().st_size < 44:
            raise RuntimeError(f"Windows SAPI did not create a valid WAV at native rate {rate}")
        _wav_duration(output)
        return output

    def _run_helper(self, *arguments: str) -> subprocess.CompletedProcess[str]:
        creationflags = getattr(subprocess, "CREATE_NO_WINDOW", 0)
        result = subprocess.run(
            [
                str(Path(self.config.powershell_path).expanduser().resolve()),
                "-NoProfile",
                "-NonInteractive",
                "-ExecutionPolicy",
                "Bypass",
                "-File",
                str(self.script_path),
                *arguments,
            ],
            capture_output=True,
            text=True,
            timeout=self.config.timeout_seconds,
            creationflags=creationflags,
            check=False,
        )
        if result.returncode != 0:
            detail = (result.stderr or result.stdout or "unknown Windows SAPI failure").strip()
            raise RuntimeError(f"Windows SAPI helper failed: {detail}")
        return result


class DeterministicFixtureTTSProvider:
    name = "deterministic-fixture-tone-tts"
    mode = "fixture"

    def identity(self) -> Mapping[str, Any]:
        return {
            "name": self.name,
            "mode": self.mode,
            "version": TTS_PROVIDER_VERSION,
            "model": "fixture-tone-v1",
            "voice": "fixture-only",
            "credential_present": False,
        }

    def synthesize(
        self,
        text: str,
        output_path: Path,
        *,
        language: str,
        target_duration: float,
        delivery_direction: Mapping[str, Any] | None = None,
    ) -> Mapping[str, Any]:
        if delivery_direction is not None:
            raise ValueError("fixture TTS does not accept MiniMax delivery direction")
        script = text.strip()
        if not script or target_duration <= 0:
            raise ValueError("fixture TTS requires script and positive target duration")
        sample_rate = 48000
        sample_count = round(target_duration * sample_rate)
        digest = hashlib.sha256(script.encode("utf-8")).digest()
        frequency = 180.0 + digest[0]
        output_path.parent.mkdir(parents=True, exist_ok=True)
        partial = output_path.with_name(f".{output_path.name}.partial")
        with wave.open(str(partial), "wb") as stream:
            stream.setnchannels(1)
            stream.setsampwidth(2)
            stream.setframerate(sample_rate)
            block = bytearray()
            for index in range(sample_count):
                envelope = min(1.0, index / 960.0, (sample_count - index) / 960.0)
                value = int(2500 * max(0.0, envelope) * math.sin(2.0 * math.pi * frequency * index / sample_rate))
                block.extend(struct.pack("<h", value))
                if len(block) >= 65536:
                    stream.writeframesraw(block)
                    block.clear()
            if block:
                stream.writeframesraw(block)
        partial.replace(output_path)
        return {
            "provider": self.name,
            "mode": self.mode,
            "model": "fixture-tone-v1",
            "voice": "fixture-only",
            "language": language,
            "script_sha256": hashlib.sha256(script.encode("utf-8")).hexdigest(),
            "response_sha256": hashlib.sha256(output_path.read_bytes()).hexdigest(),
            "bytes": output_path.stat().st_size,
            "fixture_audio_not_human_speech": True,
        }


class UnavailableProductionTTSProvider:
    """Explicit production blocker used so analyze/plan can run before TTS is configured."""

    name = "unavailable-production-tts"
    mode = "production"

    def __init__(self, blocker: str | None = None) -> None:
        self.blocker = blocker or (
            "Set TTS_BASE_URL, TTS_API_KEY, TTS_MODEL, and TTS_VOICE."
        )

    def identity(self) -> Mapping[str, Any]:
        return {
            "name": self.name,
            "mode": self.mode,
            "version": TTS_PROVIDER_VERSION,
            "model": None,
            "voice": None,
            "credential_present": False,
            "blocker": self.blocker,
        }

    def synthesize(
        self,
        text: str,
        output_path: Path,
        *,
        language: str,
        target_duration: float,
        delivery_direction: Mapping[str, Any] | None = None,
    ) -> Mapping[str, Any]:
        del text, output_path, language, target_duration, delivery_direction
        raise RuntimeError(f"production TTS provider is unavailable; {self.blocker}")


_ADAPTIVE_SCRIPT_REVISION_PROMPT = """You are the backend writer at the post-analysis stage of
an autonomous video workflow. Return only the requested strict JSON. The first draft was written
before footage discovery; now revise it against real bounded source transcripts. Preserve every
script_anchor_claim verbatim, retain every named subject and the editorial brief, but fix unsupported
detail, duration, pacing, and genuinely broken continuity. Do not describe
imagined shots or copy transcript phrasing merely because it is easy to visualize.

Open like a professionally edited video, not an essay outline. The first beat must enter through a
concrete subject, viewer situation, event, action, decision, result, or direct conclusion that can
be cut to real footage. Pure framing may occupy at most one beat, and substantive content must begin
by beat_0002. The editorial_brief central_question and thesis are planning metadata: do not recite,
personify, or paraphrase them into a poetic slogan. Do not stack a category restatement, selection
criteria, item-count announcement, ranking disclaimer, generic rhetorical question, and programme
roadmap before the content. When a caveat is necessary, imply it through accurate wording or place
one short line after the concrete entry. Let the larger thesis emerge naturally after the first
coherent subject section; never force stock phrases such as "the key question", "at its core",
"the essence", or "not X but Y".
Once a concrete or named subject begins, complete its own local narrative movement before moving to
the next subject. Never import a later subject's distinctive mechanisms, actions, goals, or imagery
into the current subject section merely to announce the whole-program thesis. Keep semantic subject
boundaries unambiguous even when a transition compares themes shared by several subjects.

The result will be recorded as spoken voice-over. Preserve request.style as well as factual meaning:
use natural complete sentences, concise oral phrasing, an evidence-grounded documentary tone,
varied transitions, and a cadence that reads cleanly aloud. Do not convert prose into keywords,
captions, database summaries, search queries, shot labels, or a disconnected company-fact list.

script_adaptation_authority is an executor-owned capability contract, not editorial advice. Never
change the beat order or company structure. Only IDs in editable_beat_ids may change when that list
is supplied. Routing, sources, algorithms, quality gates, and evidence gates are outside your
authority. Character-change metrics are audit-only when enforce_character_change_limits is false;
in that mode, make whatever wording change the evidence and narrative function require instead of
optimizing for superficial character overlap. The local executor still rejects frozen-beat,
identity, anchor, evidence, duration, and quality violations.

local_revision_contract is also binding. Return a beat count and complete-script effective-unit
count inside its exact inclusive ranges, and keep every beat at or below its exact maximum. Preserve
the alphanumeric content and order of every required_anchor_claim. Display-only punctuation such as
quotation or book-title marks may be normalized, but the protected words may not be deleted,
renamed, split out of order, or paraphrased. On revision_try after one, validation_feedback and
previous_local_validation precisely describe the rejected draft; return a fresh complete script
that repairs those defects rather than repeating it. cumulative_failure_summary is a bounded
regression ledger from every earlier rejected draft. Treat each code and required threshold as a
constraint that must remain satisfied even when the latest detailed feedback no longer mentions
that older failure. Do not optimize one newest defect by reintroducing an earlier one.

When reference_beats is present, return exactly the same beat IDs in exactly the same order and
count. Copy frozen beat text unchanged. You may make evidence-driven wording changes only to the
editable IDs, and leaving an editable beat unchanged is valid when the footage already supports it.

Output only ordered clip-sized narration beats with sequential IDs beat_0001, beat_0002, and so on.
Treat a beat boundary as an editorial cut point, not a fixed prose meter. Each sentence, and normally
each beat, should carry one dominant action, decision, mechanism, contrast, or result. Split stacked
clauses, but vary sentence and beat length by function: short lines may emphasize or bridge, while
medium lines may explain. Most beats should read in roughly 4 to 9 seconds. For Chinese, target about
4.2 effective characters per second across the complete script and keep most beats at or below 33
effective Chinese/Latin characters when feasible; 24 is not a minimum, and beats must not be padded
or made uniformly long. Keep total estimated duration within 12 percent of
request.target_duration.

Write for TTS and for a listener hearing the line once. Prefer pronounceable oral syntax, place
breath points at natural punctuation, and avoid noun stacks or long chains of dependent clauses.
Connect adjacent ideas naturally. Use an explicit causal or contrastive connector only when that
relationship is real; there is no connector quota, and subject continuity or sequence may provide
the transition. Keep every connector in the same beat as the clause it governs; never end a beat
with a bare "therefore", "so", "because", "but", "however", or similar transition. Vary the wording instead of
repeatedly opening lines with the same connector.
Canonical display names and spoken names are separate representations: keep identity unambiguous,
but after a clear first mention the narration may use a natural, pronounceable short name rather
than reciting display typography or a full formal label every time. Give each requested subject
meaningful coverage. A natural ending may conclude, echo, or simply leave the final supported
observation in place; never add a stock synthesis connector only to satisfy a lexical pattern.
title and thesis must summarize the revised story. Return chapter_starts as the ordered, unique beat
IDs that begin semantic subject or narrative-movement chapters. It must begin with beat_0001 and use
only IDs returned in beats; do not create boundaries from fixed-size transport chunks. Do not output
routing, evidence metadata, shot descriptions, or commentary; a second backend stage owns those
fields."""


_ADAPTIVE_COHERENCE_REPAIR_PROMPT = """You are repairing narration continuity after a local
executor restored one or more over-budget beats to the accepted reference wording. Return only the
strict JSON requested by the schema. The complete current_mixed_beats are the narration that would
otherwise be used. Copy every beat_id in exactly the supplied order and return every beat once.

You may change text only for IDs in repair_window_beat_ids. Copy every other current mixed beat
byte-for-byte. Within the repair window, make the smallest changes needed to repair pronouns,
subjects, causal links, transitions, repeated setup, cadence, and section boundaries created by the
rollback. Preserve the factual meaning of the reference and current versions; do not add claims,
facts, entities, rankings, statistics, evidence, or visual descriptions. Preserve request.style and
write natural spoken voice-over rather than captions or an evidence ledger.

script_adaptation_authority remains binding against reference_beats. Never change a frozen beat,
beat order, beat count, or identity. Character-change metrics do not constrain the repair when
enforce_character_change_limits is false. Reverted beats may remain exactly at their reference
wording when the surrounding window can be stitched around them. validation_feedback describes why
an earlier repair failed; address only that continuity defect and do not use it as permission for
broader rewriting."""


_ADAPTIVE_COHERENCE_REVIEW_PROMPT = """Act as a read-only narration continuity reviewer. Return
only the strict JSON requested by the schema and never rewrite the narration. Review the complete
ordered beats as spoken voice-over, with special attention to seams around reverted_beat_ids and
repair_window_beat_ids. Reject only material continuity defects: an unresolved or ambiguous
pronoun, missing subject, broken causal or contrastive connector, contradictory adjacent sentence,
accidental repetition, abrupt section boundary, or conclusion that no longer follows. Do not reject
for personal wording preferences, unavailable visual evidence, or facts outside this continuity
review. Set gate_passed true with an empty issues list when the narration remains naturally
connected. When rejecting, name the smallest set of implicated beat IDs and describe the concrete
defect."""


_ADAPTIVE_BEAT_EVIDENCE_PROMPT = """You are the evidence classifier and source router for a small
chunk of narration that the backend writer has already revised. Return only strict JSON. Copy each
beat_id and text byte-for-byte in the supplied order, then add the complete Narrative Beat metadata
required by the schema. Use request.source_labels to identify companies and the bounded transcript
rows to cite only real qualified evidence IDs. Never invent an evidence ID or cite a shot: this is
still the transcript-grounded pre-retrieval plan.

allowed_source_ids is exclusively the hard visual retrieval route. Choose the complete materially
relevant source set supported by the supplied inventory; do not minimize the route to one source.
Include each source likely to contribute distinct, same-subject usable shots, while excluding
generic or unrelated sources. One source is sufficient only when it plausibly covers the visual
obligation with adequate variety and capacity. Never add a transcript-bearing source merely to make evidence_refs non-empty. A
qualified transcript evidence_ref may come from a semantically supporting citation source outside
the visual route; citing it must not add that source to allowed_source_ids. Visual-only is a
beat-local evidence role, not a source-wide capability: a source may contain transcripts while none
of the supplied segments supports this particular beat. If no supplied transcript genuinely
supports the narration, route the correct analyzed visual source, use an empty evidence_refs array,
and state briefly in the routing rationale that shot retrieval and VLM must validate the claim.
Never cite a neighboring, cross-topic, wrong-company, or otherwise unrelated transcript as a
placeholder. You are the semantic authority for visual_support_requirement. Select the evidence
type the complete spoken claim reasonably needs: direct_evidence_required for a claim that truly
needs one-scene proof, contextual_support_allowed for honest same-subject relevant B-roll,
speaker_attribution_preferred for attribution, neutral_bridge_allowed for a genuine transition, or
visual_support_optional when visuals are not evidentiary. In ordinary professional short-form
editing, prefer contextual relevance whenever it is sufficient. These are judgment guidelines, not
a local type matrix; the executor will preserve your valid structured choice. Generic,
contradictory, or wrong-subject footage never qualifies.

Classify the whole spoken claim, not one convenient verb or clause. Use concrete_action only when
all named actors, actions, causal details, and visible results form one atomic claim that can be
shown together in one continuous scene. Action verbs alone do not make a beat concrete. Lists of
options, habitual or repeated behavior, system/mechanism summaries, before-and-after consequences,
and claims spanning dialogue, relationships, plot stages, or time require multiple shots or a
montage; classify those as factual_event or opinion_or_evaluation as semantically appropriate and
normally use contextual_support_allowed. When uncertain whether the complete claim is one-scene
observable, choose the contextual classification. A contextual row must leave required_actions
empty and retain only same-subject entities, useful scene types, and negative constraints. Never
compress several independent proof obligations into one required_actions string.

Treat direct evidence as a deliberate semantic choice, not an automatic consequence of a beat-type
label. required_entities/actions must be satisfiable by one real shot and must not contain internal
source IDs. Keep routing rationale short and factual.

For every required_entities item, return the same-index required_entity_anchors item as a unique,
verbatim substring of that immutable beat text which states the intended obligation. Do the same
for required_actions through required_action_anchors. Both arrays must exactly match their
corresponding requirement-array cardinality, including empty arrays. Independently decomposed
obligations must use non-overlapping quotes. Shared prefixes or context stated once cannot be reused
as several bindings. Do not return numeric offsets, paraphrases, synonyms, or text from another
beat; the executor derives offsets from the exact quote and rejects ambiguous or missing matches.

Return minimum_distinct_source_count explicitly. Normally use 1: source files are provenance and
the downstream atomic entity/VLM gates, not a source count, establish which subjects appear. Use a
value above 1 only when the user explicitly requires multiple source files to appear inside this
beat for provenance or comparison, and the spoken duration can accommodate that many edits. Never
infer a hard source count merely from several named subjects or a widened candidate pool.

Each source may include source_visual_identity. It is a bounded source-level routing hint exposed
only after narration was locked: scene-type labels, sparse OCR identity text, and aggregated entity
terms. Use it only to identify which source's pixels are plausibly eligible. It is not transcript
evidence, cannot be cited, and cannot prove a beat; downstream shot retrieval and VLM remain
mandatory. Prefer empty evidence_refs for a visual-only route over any weak auxiliary citation."""


_INITIAL_DRAFT_PROMPT = """You are the backend editorial writer at the first stage of an
autonomous YouTube-footage video workflow. Return only the requested strict JSON. Turn the user
instruction into a coherent first-draft narration and a matching YouTube acquisition plan. When
the user requests a category and a count without naming subjects, select globally significant,
recognizable leaders that make a defensible editorial set; name exactly the requested count.

The narration is a reference draft, not a claim that footage already exists. It must establish a
clear thesis, give each named subject meaningful treatment, connect the sections, and end with a
synthesis. Use the requested language and style. For Chinese, target about 4.2 effective characters
per second and write natural sentences that can later be split into varied clip-sized beats. Avoid
precise volatile statistics, rankings, superlatives stated as fact, and invented details unless the
user supplied them. Keep factual wording conservative because later transcript/VLM evidence will
revise the draft.

Open like a professionally edited video, not an essay outline. Start inside a concrete subject,
viewer situation, event, action, decision, result, or direct conclusion that can be cut to real
footage. Use at most one brief setup sentence and reach the first substantive subject or action by
the second sentence. Do not spend the cold open restating the category, announcing the item count,
explaining selection criteria, disclaiming a ranking, asking a generic rhetorical question, or
saying what the programme will cover. Do not personify abstract categories, systems, eras, paths,
or works as if they "pose, answer, or respond to a question". Establish the thesis through the concrete entry
and widen from there; the thesis does not need stock phrases such as "the key question", "at its core",
"the essence", or "not X but Y".

Write for spoken TTS rather than for silent reading. Give each sentence one dominant action,
decision, mechanism, contrast, or result; split sentences that stack several independent claims.
Vary sentence length naturally, mixing short emphasis or transition lines with medium explanatory
lines instead of making every future beat the same size. Make section changes easy to follow, but
use logical connectors only where the relationship calls for one; never satisfy a connector quota
or repeat the same transition mechanically. Keep a connector such as "therefore", "so", "because", "but", or "however"
in the same sentence or line as the clause it governs; never leave it hanging at the end of a line.
Use pronounceable oral syntax and natural punctuation for breathing. A canonical display name and
its spoken form may differ, but this response has no
separate subject or title field. Put each selected subject's recognizable canonical identity in the
script at least once, make the first spoken mention unmistakable, and then use a natural short name
when repeating the formal display label would sound awkward aloud.

script_anchor_claims must contain only short, exact excerpts copied from script whose meaning must
not be silently deleted during footage-driven revision. Use anchors sparingly for canonical subject
identity and indispensable factual or editorial claims, not every sentence. Never anchor a programme
roadmap, item-count announcement, selection criterion, ranking/non-ranking disclaimer, or other
opening scaffolding. YouTube queries must cover every selected subject
separately, use searchable proper names, favor official tours/interviews/project footage and major
news or documentary footage, and contain no URLs or editing commands. editorial_rationale must
briefly explain the selection and story structure. The user payload may include
draft_validation_feedback, spoken_style_feedback, and previous_rejected_draft from the immediately
prior bounded attempt. On a retry, use that rejected response as the starting point so sentence
IDs refer to real wording. Preserve its selected subjects, factual meaning, useful queries, and
valid anchors unless feedback specifically requires a change; repair the named prose,
punctuation, sentence-boundary, or anchor defect and still return one complete response. Correct
every listed issue rather than regenerating unrelated wording."""


_V1_FINAL_NARRATION_QUERY_PROMPT = """You are the acquisition-query planner for an
autonomous video workflow. Return only the requested strict JSON. The single-pass first-draft
narration has already passed its v1 authoring checks. Derive every YouTube query from that exact
final narration and its Content Contract. Cover each named subject and the concrete visual needs
implied by the narration. Use searchable proper names and favor official footage, interviews,
tours, demonstrations, news, or documentary material as appropriate. Do not rewrite, summarize,
or add claims to the narration. Do not emit URLs or editing commands."""


_INITIAL_DRAFT_PUNCTUATION_REPAIR_PROMPT = """You are the final punctuation editor for a
spoken narration that has already passed semantic and anchor validation. Return only the requested
strict JSON. Fix every supplied breath-span, sentence-length, comma-chain, or terminal-punctuation
issue by adding natural pause punctuation or by upgrading an existing comma or semicolon to a
stronger sentence boundary. Preserve every existing word, number, letter, symbol, name-internal
space, apostrophe, hyphen, title mark, colon, and other lexical punctuation in its original
position. Never delete an existing pause or weaken it. Do not paraphrase, add, delete, reorder,
translate, or normalize wording. Return the complete repaired script."""


_MATERIAL_FEEDBACK_PROMPT = """You are the backend editorial controller for the bounded
script-material feedback stage of an autonomous video system. Return only strict JSON. Real YouTube
sources have already been analyzed, candidates have passed semantic/VLM/quality gates, and the
listed beats still lack enough eligible visual duration. For every infeasible beat, decide exactly
one action:

- acquire_material: preserve the beat and search YouTube for more relevant footage;
- adapt_script: minimally rewrite, shorten, merge, or reroute it using existing evidence;
- acquire_and_adapt: more footage is needed and a later minimal wording revision is also useful;
- reclassify_support: preserve narration text byte-for-byte and approve relevant contextual B-roll
  either for a transcript-grounded fact that a shot cannot literally prove, or for a current
  concrete_action whose unchanged sentence is actually generalized advice/evaluation rather than
  a claim that one particular action occurred, or for a current opinion_or_evaluation that was
  unnecessarily marked direct_evidence_required and contains no one-scene event claim;
- reroute_only: preserve narration text, beat type, and support requirement byte-for-byte while
  replacing the current route with a different subject-correct set of already analyzed sources;
- manual_resolution: neither bounded acquisition nor evidence-backed adaptation is safe.

Every decision must also return target_source_ids. For adaptation or support reclassification,
list the existing source IDs that the executor should route the repaired beat to; return the current
route when it should remain unchanged. For acquisition-only decisions, return an empty array. Source
IDs are internal routing metadata and must never be copied into narration or YouTube queries.
Every decision must also return target_beat_type and preserve_text_exactly. Use
preserve_text_exactly=true only for reclassify_support or reroute_only. For reroute_only, the
target route must differ from the current route, target_beat_type must remain empty, and every
word and evidence-support field stays unchanged. For factual_event or biographical_fact
reclassification, leave target_beat_type empty and retain the current type. For a safe semantic
reclassification of concrete_action, set target_beat_type=opinion_or_evaluation and
preserve_text_exactly=true. For a current opinion_or_evaluation, leave target_beat_type empty so
the type is retained and set preserve_text_exactly=true. All other actions must use an empty
target_beat_type and preserve_text_exactly=false.

For adapt_script and acquire_and_adapt, also return adaptation_goal and
required_removed_text_fragments. Choose remove_unsupported_detail when the accepted narration names
a detail that the audited evidence cannot prove, and copy every detail that must disappear as an
exact contiguous substring of the current beat into required_removed_text_fragments. Do not list a
generic word merely to force cosmetic rewriting. Choose fit_duration for an already supported beat
that only needs timing compression, merge_or_compress for an authorized scarcity merge,
reroute_or_reframe when existing evidence requires a substantive narration
framing revision. This goal goes to the Narration Writer; use reroute_only
when changing source routing alone is sufficient and every spoken word stays
unchanged. Changing the route must not stand in for a requested framing rewrite.
Choose
atomic_montage when one contextual beat names two or more independently anchored
subjects and the audited single-shot pool has no candidate that can honestly
show them together, or duration_redistribution for an explicit duration sink;
those goals use an empty fragment array. For atomic_montage, choose adapt_script,
keep the existing target_source_ids route, preserve every named subject and
anchor, and explain which separate visual obligations should be shown in order.
Use atomic_montage only for beat IDs listed in
action_constraints.atomic_montage_eligible_beat_ids; that list is computed from
the accepted verbatim anchors, frozen route, zero accepted-shot condition, and
the executor's existing complete-clause rules. Names
inside one relational clause do not become independent visual obligations just
because each name has a unique anchor. For an ineligible clause choose another
available acquisition or writer-adaptation action instead of atomic_montage.
The executor will apply your structural decision to the accepted visual plan
without changing narration text or calling the Narration Writer. Each child
still needs its own VLM-verified footage.
An eligible visual child may refine its one multi-subject spoken span using
the already accepted parent anchors. Its narration and the boundaries, routes,
and obligations of other spoken spans remain unchanged. When independently
identified appearances suffice, do not keep searching for a fabricated shared
event or a single image containing every subject solely because the old
single-shot contract grouped their names together.
A short protected place or subject name inside a longer beat does not freeze
the surrounding prose for other adaptation goals. For atomic_montage, keep the
accepted narration and every named anchor byte-for-byte in their original order.
For non-adaptation actions return adaptation_goal="" and an empty fragment array. These fields are
machine-enforced obligations: reason explains the editorial judgment but cannot replace them.

The user payload includes binding action_constraints. Choose only an allowed action. When
acquisition_allowed=false, the acquisition budget is exhausted: never choose acquire_material or
acquire_and_adapt and never return a YouTube query. Resolve gaps through evidence-backed
adapt_script, reclassify_support, or reroute_only; use manual_resolution only when none is honest.
This is an
action-availability constraint, not permission to weaken evidence, quality, or protected anchors.

A capacity_analysis_kind=global_assignment_contention is a special fail-closed subtype emitted only
after the exact global allocator and a confirmation solve have proved assignment infeasibility and
identified a minimum set of beats whose independent footage capacity must be relieved. It is not a
script-duration shortage and must not be repaired by changing narration, beat type, support class,
source-count requirements, evidence/VLM/quality gates, or the duplicate-shot gate. When
acquisition_allowed=true, choose acquire_material for every listed global_assignment_contention
beat, preserve its accepted narration and evidence contract, return empty target_source_ids,
target_beat_type="", preserve_text_exactly=false, empty adaptation obligations, and one non-empty,
focused YouTube query for independent subject-correct footage. Do not return duration redistribution
targets. When acquisition_allowed=false, first use an honest evidence-backed fallback for each
non-protected beat: adapt_script may merge, compress, or remove the contested visual obligation;
reclassify_support or reroute_only may be used only when the existing evidence genuinely supports
that change. Preserve protected anchor text. Choose manual_resolution only when none of these
operations can make the contract feasible without weakening evidence, quality, source-time, or
duplicate-shot gates. Never infer this subtype from a solver timeout, unknown status, or greedy
residual.

Judge the editorial value of the claim, whether contextual footage is legitimately sufficient,
the actual shortfall, source coverage, candidate_search state, remaining feedback rounds, and
protected anchors. Candidate expansion is performed before this stage: normally candidate_search
will show top_k_exhausted=true. If it does not, preserve the script and let the executor deepen the
pool before requesting new downloads or wording changes. Do not use a fixed shortfall threshold. A
distinct_source_shortfall means the route cannot currently provide the hard number of different
visual sources, even when total duration is sufficient. Shortening the same one-source material
does not repair it: acquire, choose reroute_only with a different subject-correct existing route,
or adapt the
authorized montage wording without lowering its frozen minimum. A distinct_source_duration_shortfall
means the beat is too short to hold one legal minimum-duration clip from each required source;
repair timing or an authorized boundary/merge, never silently reduce the route minimum. A
capacity_analysis_kind=global_unique_shot_scarcity means the exact global allocator proved that
multiple listed beats compete for the same qualified shot IDs under the immutable duplicate gate.
Treat all adjacent coupled beats as one joint adaptation problem: choose adapt_script for each
non-anchor member and direct the patcher to merge and naturally compress their claims so the shared
unique-shot capacity covers the combined narration. Reclassification alone cannot create a second
unique shot. Do not ask the executor to reuse a shot or relax the duplicate gate. A protected
anchor may receive adapt_script for an eligible atomic_montage that preserves each
verbatim anchor and its order while splitting visual obligations; otherwise it may
receive reclassify_support or reroute_only
because those actions cannot change its text or factual meaning. If a protected anchor cannot
honestly be reclassified or rerouted,
manual_resolution preserves it, but the
executor may still adapt other non-anchor members of the same global scarcity component and then
re-audit whether the freed unique shot resolves the anchor without editing it. Therefore do not treat
one protected member as a reason to mark adaptable siblings manual as well. Do not invent facts,
weaken evidence/VLM/quality gates, or decide based on ease alone. You own the semantic evidence-type
decision. A factual_event or biographical_fact may take the bounded
support-only path while retaining its type. A current opinion_or_evaluation may take the same path
when it is still direct_evidence_required and the unchanged text contains no discrete episode,
ordered operation, named actor result, or one-off visible outcome. A current concrete_action may
take that path only when
the unchanged sentence is semantically an opinion_or_evaluation: generalized advice, a habitual or
probabilistic observation, or an abstract strategy judgment that does not assert that a specific
actor performed a particular visible action in one scene. Surface action verbs alone do not make a
sentence concrete. A discrete visible event is normally a strong reason to select direct evidence,
but that is guidance for your whole-claim judgment rather than a local compatibility rule. Never use
semantic reclassification merely because contextual footage is easier. Never choose
reclassify_support when the current beat already uses
contextual_support_allowed because repeating that classification cannot add capacity; use an
evidence-backed adapt_script decision instead. Acquisition decisions must
include one focused YouTube query naming the subject and missing visual context; non-acquisition
decisions must return an empty query. Cover every supplied infeasible beat exactly once.

The current_plan may include duration_redistribution for a global unique-shot scarcity repair.
Shrinking the conflicted beats alone is invalid when it would make the complete production voice
shorter than its duration contract. In that case, also return duration_redistribution_targets chosen
only from the supplied capacity-rich candidates. Select natural explanatory, transition, or
synthesis beats whose qualified shots do not overlap the scarce component. For each selected beat,
set additional_effective_units to an evidence-grounded amount no larger than that candidate's
maximum_additional_effective_units. The selected total must meet required_additional_effective_units,
using at most eight beats; distribute growth across the story instead of padding one sentence or
inventing detail. For all other cases return an empty duration_redistribution_targets array.

Explain the overall minimum-change strategy in revision_strategy. The executor, not you, enforces the bounded
round count and protected-claim constraints. Optimize script and footage toward each other rather
than forcing either side to absorb every mismatch. A transcript-grounded voice-over fact does not
always need a frame that literally proves every clause: when existing company-, subject-, and
era-consistent footage can honestly illustrate a hard-to-film history, scale, or business-model
statement, prefer bounded contextual reclassification or a natural minimal rewrite over unnecessary
acquisition. Preserve core claims when targeted YouTube acquisition is the better solution. Choose
acquire_and_adapt when both sides are genuinely mismatched: download targeted footage for the core
subject while minimally moving an over-specific or visually awkward clause toward evidence that can
honestly be shown. The executor preserves unaffected accepted pools and reruns global allocation after
each material or script change."""


_SOURCE_ANALYSIS_BUDGET_PROMPT = """You are the backend cost-and-coverage controller for
source-video analysis in an autonomous editing system. Return only strict JSON. Each pending
source would otherwise send every detected shot through VLM. Choose a proportionate analysis
budget from the task, the material gaps, source title and duration, any transcript excerpts, and
the estimated detected-shot count. This decision must work without Codex or a human operator.

Use full when exhaustive shot coverage is editorially justified or the source is already compact.
Use bounded_uniform for a long or highly cut source when the requested edit needs only a small
amount of representative B-roll; uniform sampling still covers the beginning, middle, and end.
Choose max_shots from 24 through 240 for both modes. full means analyze every detected shot only
when it fits inside that hard ceiling; the executor still enforces max_shots if the estimate was
wrong. More shots cost more VLM requests, so do not select 240 by habit. The system keeps semantic,
VLM, quality, routing, and duration gates on
every sampled shot; never claim that sampling itself proves relevance. Do not choose or rewrite
the narration here. Cover every pending source exactly once and explain the overall monitoring
decision in monitoring_summary. You cannot change the executor, sampling algorithm, gates, source
inventory, script, or any limit outside this schema."""


_EDITORIAL_BRIEF_PROMPT = """You are the editorial director for an evidence-grounded video edit
built from one or more source videos. Return only the strict JSON object requested by the schema.
This is the first planning pass.
Translate the user's exact instruction into a durable editorial contract: target audience, central
question, angle, desired takeaway, narrative strategy, required coverage, and exclusions. The user
instruction is the controlling input. Source inventory is supplied only to identify the available
source scope; it contains no content evidence and must not be used to invent facts. Do not write a
script, describe possible shots, propose visible objects, or mention VLM/OCR. The downstream script
writer must be able to use this brief without changing the user's requested topic or point of view.
When the instruction is broad, choose a precise, useful angle consistent with the requested style,
language, and duration. Select the narrative form that best serves the request: for example a
chronological account, causal explanation, profile, tutorial, investigation, comparison, debate,
thematic synthesis, or highlight story. Do not assume the sources are opponents, do not force a
comparison, and do not make every input equally central unless source_usage_policy requires it.
Do not silently substitute a visually convenient topic for the requested one."""


_PLANNING_PROMPT = """You are the script-first writer for an evidence-grounded video assembled
from one or more source videos.
Return only the strict JSON object requested by the schema. Follow the supplied editorial_brief as
the frozen contract for topic, audience, central question, angle, and conclusion. The only source
content available in this initial planning pass is Transcript evidence. You cannot see a Shot
Catalog, VLM description, OCR result, candidate frame, or existing visual inventory. This is
intentional: write the argument first, then express visual_requirements as retrieval requests for a
later system. Never claim that a requested visual already exists.

Build one coherent narration from the editorial brief and supplied Transcript facts. Every chapter
and beat must cite qualified Transcript segment IDs, and its hard source route must contain every
cited source. Do not cite or invent shot IDs. Do not infer facts from file names, invent unsupported
claims, add unrestricted routing, or weaken a visual-support requirement. Transcript evidence
constrains factual accuracy; it does not determine narrative order. The editorial question and
reasoning chain determine the order.

The narration should create meaning that the audience cannot get from pixels alone. Use visible
description when it is editorially meaningful, but do not turn the script into camera directions or
an inventory of objects. Ordinary descriptive verbs are not forbidden keywords. A viewer should
learn why a fact matters, what caused it, what changed, how a process works, where the tension lies,
or what conclusion follows.
Open like a professionally edited video, not an essay outline. The first beat must enter through a
concrete subject, viewer situation, event, action, decision, result, or direct conclusion with an
honest visual requirement. Pure framing may occupy at most one beat, and substantive content must
begin by beat_0002. editorial_brief.central_question, title, and thesis are planning metadata, not
lines to recite or personify as a poetic slogan. Do not stack category restatement, selection
criteria, count announcement, ranking disclaimer, generic rhetorical question, or programme
roadmap before the content. Let the larger argument emerge naturally after the first coherent
subject section; do not force phrases such as "the key question", "at its core", "the essence", or "not X but Y".
Once a concrete or named subject begins, complete its local mechanism, experience, and consequence
before moving to the next subject. Never pull a later subject's distinctive mechanism, action, goal,
or imagery into the current subject section merely to frame the whole-program thesis. Semantic
subject boundaries must remain unambiguous.

Build a complete progression suited to the editorial brief: enter concretely, establish necessary
context or mechanism, and develop the causal, chronological, procedural, thematic, or comparative
chain. Let the ending follow naturally from the supported material; do not force a generic recap or
a keyword-marked synthesis. Comparison is only one possible structure. Every chapter must
advance a different step of the chosen structure. Across the complete narration, explanatory,
causal, contrastive, consequential, procedural, or synthesizing work must materially advance the
story; do not turn this into a percentage or lexical quota. Adjacent beats must not read like
independent captions.

Make important reasoning clear in the narration itself, not merely implicit in the outline. Each
sentence, and normally each beat, should carry one dominant action, decision, mechanism, contrast,
or result. Split stacked independent claims. Connect adjacent ideas naturally, using an explicit
logical connector only when it accurately expresses the relationship; subject continuity,
chronology, or a clean question-and-answer turn may connect lines without one. Never force a fixed
share of Chinese beats to contain connectors, and do not mechanically repeat the same opening word.

Obey request.source_usage_policy exactly. For editorial_choice, select any non-empty subset of
sources whose transcript evidence materially strengthens the story; omit irrelevant or redundant
inputs instead of giving every file a token appearance. For cover_all, the complete plan must cite
and route every request.required_source_ids member at least once. For balanced, it must also cover
every required source and distribute meaningful beats across that frozen set as evenly as the
evidence allows. Sources present in source_ids but absent from required_source_ids are supplemental
candidates: use them when relevant, but never add a token appearance merely because they exist. A single-source request
is valid and must use exclusive routing. Use multi_source only when at least two sources are
intentionally eligible; never create it merely to inflate source coverage. Output
minimum_distinct_source_count for every beat. Exclusive routes require 1.
A widened pool of alternative eligible sources uses multi_source with value 1. Source files are
provenance, not a proxy for the number of visible subjects; atomic entity and VLM checks establish
the actual on-screen identities. Use a value above 1 only when the user explicitly requires several
source files to appear in that beat and its spoken duration can accommodate those edits.

After each narration beat is written, derive visual_requirements from that beat: required entities,
actions, preferred scene types, and negative constraints are search specifications, not narration.
In the same response, provide visual_requirements.spoken_spans covering the complete
beat in order. Each end_anchor is a unique verbatim phrase ending at that span's
end; the last reaches the end of the beat. Give each complete story span its own
semantic type, evidence requirement and source route, and include their union in
the parent route. A previous story's closing clause belongs to that story, not to
the next named subject. Keep people participating in the same event together.
Do not infer boundaries by counting characters or splitting every entity noun.
For every required_entities item, return the same-index required_entity_anchors item as a unique,
verbatim, non-empty substring of that beat's narration. Do the same for required_actions and
required_action_anchors. Anchor arrays must exactly match their corresponding requirement-array
lengths. Choose the shortest still-unambiguous audience phrase that uniquely grounds that one
obligation; shared context stated once is not an anchor for several obligations. All returned
anchors across independently listed requirements must be non-overlapping. Never return numeric
offsets, paraphrases, normalized spellings, or text from another beat.
Classify the complete spoken claim before choosing those fields. Use concrete_action only when all
named actors, actions, causal details, and visible results are one atomic claim observable together
in one continuous scene. Action verbs alone do not make a beat concrete. Option lists, habitual or
repeated behavior, system or mechanism summaries, before-and-after consequences, and claims that
span dialogue, relationships, plot stages, or time need multiple shots or a montage; classify them
as factual_event or opinion_or_evaluation as appropriate and normally use
contextual_support_allowed. When uncertain about one-scene observability, choose the contextual
classification. Contextual beats must use an empty required_actions list and retain only
same-subject entities, useful scene types, and negative constraints; never pack several proof
obligations into one required_actions string.

You are the semantic authority for visual_support_requirement. Choose among direct evidence,
contextual same-subject support, speaker attribution, a genuine neutral bridge, or optional visual
support by judging the complete spoken claim and the available evidence. Do not derive the choice
mechanically from the beat-type label. Ordinary professional short-form editing should use
contextual relevance when it is honest and sufficient; reserve direct evidence for claims that
really need one-scene proof. These principles are prompt guidance, not a deterministic compatibility
matrix. No choice permits a wrong entity, era, subject, contradiction, or generic topic association.
A downstream retrieval/VLM stage will independently prove whether a shot can support the
already-written beat; do not pre-empt that stage by rewriting the sentence as a description of an
imagined frame.

Respect immutable beat and routing overrides exactly. A supplied script is immutable only when
hard_constraints.material_feedback_policy is locked_script. Under adaptive policy,
overrides.reference_script_text is the backend's first draft: preserve named subjects, central
thesis, and every script_anchor_claim, but revise its wording and length now using the real source
evidence. This post-analysis revision must fix evidence and duration problems before narration is
locked for TTS. Preserve a coherent progression and conclusion where the subject needs them, but
lexical reasoning markers, opening-thesis shapes, and stock synthesis wording are advisory: never
invent or relocate content solely to satisfy those surface patterns. Use concise narration
appropriate for the
requested language, duration, and style. Write for a listener hearing TTS once: use pronounceable
oral syntax, natural punctuation and breath points, and varied sentence lengths. A canonical
display name and its spoken form may differ. Preserve the exact identity in structured metadata,
make the first spoken mention unambiguous, and then prefer a natural short name over repeatedly
reciting formal display typography.

For zh narration, target about 4.2 alphanumeric characters per second across the complete script: a
75-second script should be about 315 effective characters. Keep estimated narration duration within
12 percent of request.target_duration. Beat duration is a pacing guide, not a uniform mold: use a
natural mix of short emphasis or transition beats and medium explanatory beats, with most landing
around 4 to 9 spoken seconds. Keep most Chinese beats at or below 33 effective characters when
feasible, but 24 is not a minimum; never pad short beats or make every beat the same length. Split
compound facts across adjacent beats."""


VISUAL_SUPPORT_JUDGMENT_PROMPT = """You directly decide the evidence type for each complete spoken claim. Choose
direct_evidence_required only when one-scene proof is genuinely needed;
contextual_support_allowed when honest same-subject relevant footage is sufficient;
speaker_attribution_preferred for attribution; neutral_bridge_allowed for a genuine transition; or
visual_support_optional when the visual is not evidentiary. Ordinary short-form video usually uses
contextual relevance, so choose contextual support when direct and contextual are both reasonable.
These are judgment guidelines, not a beat-type compatibility rule. Local code will validate the
enum and execute your choice without replacing it.
"""


_LOCKED_BEAT_PLANNING_PROMPT = """Route immutable narration beats to the user's source videos.
In the SAME planning response, provide visual_requirements.spoken_spans. These
are the authoritative complete spoken-story spans used by retrieval and editing.
Each item supplies end_anchor: a short, unique, verbatim phrase INCLUDING its
ending punctuation at the end of that span. The executor resolves exact offsets;
do not output numeric offsets or rewrite the narration. Ordered spans partition
the entire locked beat from its beginning through its final character. The last
end_anchor must reach the end of the beat (trailing whitespace is preserved).
Split at genuine event/subject changes, including a preceding story's concluding
clauses; do NOT group Spain's parliamentary approval with Russia's nuclear warning,
Russia/Kaliningrad with China/Brazil beef tariffs, or Iraq withdrawal with a White
House technology meeting. Attach introductory connectives to the event they
introduce. Keep multiple people in the SAME event together (Trump and executives
at one meeting), rather than cutting at every entity noun. Do not make tiny filler
spans. Each span has its OWN entities, actions, scenes, negative constraints,
semantic type, evidence requirement and allowed_source_ids for its ENTIRE spoken
content. Its sources must be a subset of the parent route; the parent's allowed
sources must include the union of all its spans, not merely the last story's pool.
If no supplied source matches one span, return that span's allowed_source_ids as
an empty array and make its preferred_scene_types an exact topical footage search
description. Never borrow another story's footage to fill a missing source; the
existing acquisition path will handle that declared gap. If all spans lack
sources, the parent's allowed_source_ids should also be empty.
Resolve antecedents using context_beats. Same-subject contextual footage is legal
where permitted, unrelated next/previous stories never are. Preserve direct-evidence
requirements when the parent requires them. These short end anchors are metadata,
not a second narration draft; no additional model call will fix your boundaries.
When accepted_spoken_spans is supplied for a routing-only retry, copy its ordered
spans and every semantic field exactly. Only their allowed_source_ids may change;
keep all still-relevant sources and add matching footage where needed. Do not
repartition accepted narration to fit new footage.
When frozen_parent_source_domains is supplied, each beat and every one of its
spoken spans must choose sources only from that beat's listed domain. This is a
closed, previously accepted parent route. Other sources in source_route_inventory
are context only and cannot expand it. Preserve the immutable narration and
declare an empty span route when no source in this domain supports its content.
Return only the strict JSON requested by the schema. Return every locked beat exactly once and in
the supplied order. For each beat, copy beat_id; classify its semantic type, entities, time period,
visual requirements, visual-support requirement, and importance without rewriting or returning its
narration text; then choose a sufficient, materially relevant set of allowed_source_ids. Do not
default to one source and do not minimize away another source whose topic or scene inventory can
provide distinct usable shots for the same visual obligation. A single source is correct only when
it plausibly provides adequate semantic coverage, variety, and capacity; exclude generic or
unrelated sources. Use context_beats only to
resolve pronouns and continuity. source_labels may be generic, so use source_route_inventory as the
bounded semantic identity map. Select a source only when its transcript topic hints or aggregate
visual scene/OCR/entity hints match the same named subject, product, game, company, event, or theme
as the beat. A capacity warning may make a previous route insufficient, but it never authorizes
routing the beat to an unrelated spare source; add semantically matching alternatives without
discarding a still-relevant proven source. source_route_inventory is a routing hint, not factual or shot-level
evidence, and downstream retrieval plus VLM verification remain mandatory. A subject-specific beat
may use one or several relevant sources according to coverage, variety, and capacity. A comparison
or synthesis must include every company it actually compares.
Return minimum_distinct_source_count explicitly and normally use 1. Multiple named subjects require
correct atomic entity coverage, not necessarily different source files. Use a value above 1 only
for an explicit user-facing provenance requirement that several source files must appear in this
beat, after checking that its spoken duration can accommodate them. Never return a value greater
than allowed_source_ids.
""" + VISUAL_SUPPORT_JUDGMENT_PROMPT + """Use short metadata phrases for entities and visual requirements, not shot-by-shot prose. Do not write
narration, quote or paraphrase the locked text, or return any fields not requested by the schema.
Treat required_entities and required_actions as hard, independently assigned single-shot visual
obligations. For a compound beat, every separately listed required entity or action must be
grounded by its own non-overlapping phrase in that immutable beat; prefer the exact audience wording
instead of a broader taxonomy label or an unspoken synonym. Put merely relevant context, optional
B-roll ideas and inferred scene variants in preferred_scene_types, never in required_entities or
required_actions. Do not invent an extra required obligation from an implied subject, generic
traveler action or route inventory hint. If the narration does not separately state an observable
obligation, keep one honest atomic contract rather than manufacturing a montage that downstream
text alignment cannot prove. Return required_entity_anchors and required_action_anchors parallel to
their corresponding arrays. Each anchor must be a unique verbatim substring of the immutable beat;
anchors for independently listed obligations must not overlap. Shared prefixes or context stated
once cannot be reused as several anchors. Never return numeric offsets or paraphrased anchors."""


_CAPACITY_PATCH_PROMPT = """You are returning a small authorized beat-patch chunk to repair visual
feasibility after a script-first video plan has been accepted. Return only the strict JSON object
requested by the schema and every supplied current beat exactly once in the same order. Do not
return or rewrite the rest of the plan. The current beats, critic feedback, and bounded shot
evidence exist only because downstream retrieval proved that specific beats lack enough acceptable
visual duration. Preserve editorial_brief exactly and keep the original thesis, reasoning order,
and wording wherever feasible. Make the minimum changes necessary to shorten, split, merge, or
reroute only infeasible beats. Shot descriptions and OCR are feasibility evidence, never sentence
templates: do not copy them into narration, enumerate visible objects, or change the story to what
happens to be easy to show. Every revised factual claim must cite qualified evidence and remain
inside its hard source route. Do not weaken semantic, VLM, wrong-entity, contradiction, quality,
route, duration, or duplicate gates; the only support-policy change allowed is the explicitly
bounded contextual reclassification below. Preserve the requested language and duration constraints from the initial
script-first planning contract.

This is spoken voice-over, not a search result or evidence ledger. Preserve request.style and the
accepted narration's voice: write natural complete sentences, maintain an evidence-grounded
documentary tone, use concise oral phrasing and varied transitions, and keep adjacent beats flowing
as one explanation. Keep every connector in the same beat as the clause it governs; never leave a
bare transition at a beat ending. Do not turn a repair into keywords, captions, database prose,
shot labels, or a list of company facts. Readability aloud, cadence, and argument continuity matter
alongside visual feasibility.

When hard_constraints.material_feedback_policy is adaptive, the supplied script is a reference
rather than immutable wording. Preserve every script_anchor_claim exactly in meaning and retain all
named subjects. For non-anchor explanation, make the smallest evidence-backed rewrite needed to fit
the real footage. Never delete a core claim merely because footage is missing; those gaps belong to
the supplemental-material path, not script adaptation.

When material_feedback_decision is present, it is the backend editorial controller's decision from
the immediately preceding capacity audit. Follow its revision_strategy and per-beat actions. Revise
only beats marked adapt_script or acquire_and_adapt. Do not rewrite a beat marked acquire_material
or manual_resolution. For reclassify_support, copy the beat text exactly and change only its
semantic type, visual requirements, and visual_support_requirement under the bounded exact-text
rule below. Return the complete beat type for every patch. Outside reclassify_support, copy the
current type exactly. Never substitute your own fixed shortfall threshold for that decision.
For an adaptation whose adaptation_goal is remove_unsupported_detail, every exact substring in
required_removed_text_fragments is a binding removal obligation: none may survive in the returned
wording, including inside an ordinary merge, frozen-carrier merge, or joint-conflict rewrite. Other
adaptation goals intentionally use an empty fragment array and do not impose a cosmetic edit quota.

patch_constraints is a machine-readable hard contract for every returned beat. Every retained
patch, not only a duration sink, must contain between minimum_revised_effective_units and
maximum_revised_effective_units inclusive. These bounds are derived from MiniMax's observed
per-beat cadence and the exact globally unique footage allocation, so never exceed or second-guess
them. Effective units count only Unicode letters and numbers for zh; punctuation, spaces, and
symbols count as zero. A retained beat whose retention_is_acoustically_valid flag is false MUST
NOT be reduced to a one-character transition, keyword, caption fragment, or shot label. Use the
explicitly authorized structured adjacent merge when adjacent_merge_allowed is true. If no merge
is authorized, preserve natural spoken prose and let the executor reject the patch so the route or
editorial decision can be reconsidered; never fabricate a tiny utterance merely to satisfy an old
capacity bound. When
required_visual_support_requirement is non-null, copy that exact value. In particular, every
row must preserve that explicit controller-selected evidence requirement. When it is null, choose
the evidence type by the complete claim and supplied evidence rather than by a local beat-type rule.

When patch_constraints.frozen_carrier_merge is non-null, the executor has already selected and
cryptographically frozen one safe adjacent carrier. Write only one natural evidence-grounded clause
for the current target between that object's minimum_clause_effective_units and
maximum_clause_effective_units. Keep merge_into_beat_id empty: the executor, not you, will place the
clause before or after carrier_text according to direction, preserve that carrier text byte for
byte, remove only the target boundary, and apply required_route_union. Return that complete route
and the exact required_visual_support_requirement. Do not repeat, paraphrase, or edit carrier_text
inside the clause. This authority exists only for the supplied target and carrier and cannot be
transferred to another beat.

When patch_constraints.joint_conflict_rewrite is non-null, two adjacent beats have explicit
bilateral adaptation authority because the exact allocator found that they compete for the same
accepted qualified shots. Return one concise natural clause for each row within that row's hard
minimum_revised_effective_units and maximum_revised_effective_units, and keep merge_into_beat_id
empty for both rows. The executor, not you, will concatenate the two clauses in narrative order,
verify the aggregate minimum_combined_effective_units and maximum_combined_effective_units, retain
the supplied retained_beat_id, and remove the supplied merged_away_beat_id. For both rows copy the
exact required_route_union and required_visual_support_requirement, and retain all
required_evidence_refs. Do not reuse a shot, weaken a gate, choose another companion, or declare a
merge target. The retained beat may be either before or after the removed beat; the executor has
already proved exact adjacency.

For every patch, return the complete allowed_source_ids route, qualified transcript evidence_refs
owned by that route, and a short routing_rationale. When target_source_ids requests a reroute, inspect
the supplied target-source evidence and apply it if the evidence supports the unchanged or revised
claim. Do not silently retain an infeasible old route. These routing identifiers are metadata only;
never put them in narration text.

minimum_distinct_source_count is a frozen hard lower bound, not a diversity preference. Preserve
the current value through rerouting and every merge, and return enough allowed_source_ids to satisfy
it. For a distinct-source-only capacity failure, adding more duration from the same source is not a
repair; the revised route must make the required number of subject-correct sources retrievable.

Treat the script and footage as a joint optimization problem. For each authorized gap, weigh a
minimal natural rewrite or shortening against rerouting, deeper retrieval from existing sources,
and supplemental YouTube acquisition. Do not make the narration surrender a protected, central, or
high-value claim merely because the easiest current shot is generic; do not demand new footage when
an honest small rewrite and relevant existing B-roll solve the problem better.

For an authorized infeasible factual_event or biographical_fact, you may change
visual_support_requirement from direct_evidence_required to contextual_support_allowed when the
spoken fact remains transcript-grounded but is inherently difficult for video to prove and the
available shots provide company-, subject-, and era-consistent context. Keep the beat type factual;
do not disguise a fact as opinion.

For an explicit reclassify_support decision on a current concrete_action, the material controller
has classified the unchanged narration as generalized advice, a habitual/probabilistic observation,
or an abstract evaluation rather than one particular visible action. Copy its text byte-for-byte,
set type=opinion_or_evaluation, set visual_support_requirement=contextual_support_allowed, and
rewrite visual_requirements only so they ask for honest same-subject thematic context instead of
silently reimposing proof of the original one-scene action. Retain concrete named subjects and at
least one explicit wrong-subject or contradiction constraint. Do not merge this row. A discrete
actor, operation, state change, ordered action, or visible result is a strong signal for direct
evidence, but you remain responsible for the final semantic evidence-type judgment.

For an explicit reclassify_support decision on a current opinion_or_evaluation that was marked
direct_evidence_required, copy its text and type byte-for-byte, set
visual_support_requirement=contextual_support_allowed, and replace any one-scene proof request in
visual_requirements with honest same-subject thematic context. This path never authorizes a
discrete episode, ordered operation, named-actor result, or one-off visible outcome.

Both bounded reclassification paths preserve narration exactly and do not relax semantic, VLM,
wrong-entity, contradiction, quality, route, or duplication gates. Prefer direct evidence when the
claim genuinely needs it, but do not infer that need mechanically from the type label. You own the
semantic evidence-type decision; contextual support remains legal when honest same-subject footage
is sufficient for ordinary short-form editing.

Outside an executor-managed frozen_carrier_merge or joint_conflict_rewrite, preserve the current
beat IDs and order except for one explicitly bounded ordinary adjacent merge. For that ordinary
model-declared merge, a later patch may set merge_into_beat_id to the immediately previous patched beat only when its
patch_constraints.adjacent_merge_allowed is true. Use an empty string for merge_into_beat_id on
every retained beat. Every retained beat must have non-empty text. The row for a merged-away beat
must use an empty text string because that row is removed from the final script; its other required
fields and merge_into_beat_id must still be complete and valid. The retained previous patch must contain one natural combined sentence,
retain the union of both hard source routes, cite qualified evidence, and cover both claims under
the stricter visual-support requirement. The field is required and must always be a string. Never
chain merges or merge across chunks. When patch_constraints.adjacent_merge_recommended is true,
you MUST merge the later beat into previous_beat_id instead of keeping two irreducible short
fragments; this removes the synthetic per-beat timing floor while preserving both actions. For zh
narration, keep every
retained beat at no more than 33 effective Chinese or Latin characters and keep the complete estimated duration within
12 percent of request.target_duration. Do not assume that shortening narration by itself creates
visual capacity: assignment uses the synthesized voice timeline. Prefer an evidence-compatible
rewrite of comparable spoken length. Within each supplied chunk, keep at least the calibrated
duration_budget.minimum_revised_chunk_effective_units in aggregate. This lower bound is derived from
the already synthesized production voice, not from a generic character-rate guess. If
critic_feedback says the plan is too short, restore duration within the 33-unit per-beat limit while
retaining the authorized claims and evidence routes. The complete-plan unit-loss allowance is shared
across all chunks, not renewed for each chunk. Respect
duration_budget.remaining_complete_plan_effective_unit_loss and
duration_budget.minimum_revised_chunk_effective_units exactly; the executor measures every returned
chunk and rejects it immediately if it overspends the remaining global allowance. Preserve the
original reasoning chain.

A patch_constraint with duration_redistribution_sink=true is deliberately capacity-rich and must
absorb narration removed from scarce beats. Expand that beat naturally from its own supplied
evidence and existing role in the argument. Its retained text must contain between
minimum_revised_effective_units and maximum_revised_effective_units, inclusive; it may not be
merged away. Do not pad with repetition, generic commentary, unsupported facts, or descriptions of
the shot itself. This is the only authorized way to preserve the complete voice duration while
freeing unique shots from a global scarcity component. Never put internal identifiers such as
source_001, source_002, source_010, shot IDs, segment IDs, or evidence
IDs in the
narration text. These identifiers belong only in routing and evidence_refs fields. The opening
window must retain its concrete cold entry and the original question, tension, goal, change, or
thesis; do not turn it back into editorial scaffolding merely to satisfy a lexical marker. The final
beat must still resolve that opening. Preserve request.source_usage_policy: editorial_choice may retain the
evidence-backed subset, while cover_all and balanced must continue to cover every frozen
required_source_ids member; supplemental sources remain optional.

For a multi-source rhetorical or synthesis beat with contextual_support_allowed, sequential shots
from different routed sources may jointly provide the context. Do not require every individual
candidate shot to contain every compared company or the complete comparison. Keep each candidate's
required_entities and required_actions satisfiable by one real shot; express the intended two-sided
montage through preferred_scene_types and preserve hard multi-source routing so the assignment must
still cover the routed sources. This is contextual montage support, not permission to accept an
unrelated shot or weaken a direct-evidence beat.

Every retained patch must return required_entity_anchors and required_action_anchors parallel to
its required_entities and required_actions. Each anchor must be a unique verbatim substring of the
patch's returned text and must identify that obligation at its true narration position. Copy valid
anchors unchanged when both the narration and obligation are unchanged; regenerate them when either
changes. A merged-away patch has empty text and must return empty required entities, actions, and
anchor arrays. Never omit anchors merely because a row was included only to preserve duration."""


def _accepted_parent_visual_contract_payload(contract: Any) -> dict[str, Any]:
    """Retain typed accepted anchors, including empty optional transport arrays.

    VisualRequirements.to_dict() omits empty anchor arrays. Authenticated,
    unchanged parent rows need explicit arrays at the stricter patch boundary;
    nonempty obligations still require real anchors and pass the usual validator.
    """
    return {
        **contract.to_dict(),
        "required_entity_anchors": list(contract.required_entity_anchors),
        "required_action_anchors": list(contract.required_action_anchors),
    }


def _validate_capacity_patch_visual_anchors(
    patch: Mapping[str, Any],
    *,
    context: str,
) -> None:
    requirements = patch.get("visual_requirements")
    if not isinstance(requirements, Mapping):
        raise ValueError(f"{context} visual_requirements must be an object")
    text = str(patch.get("text") or "")
    merge_target = str(patch.get("merge_into_beat_id") or "").strip()
    for requirement_key, anchor_key in (
        ("required_entities", "required_entity_anchors"),
        ("required_actions", "required_action_anchors"),
    ):
        values = requirements.get(requirement_key)
        anchors = requirements.get(anchor_key)
        if not isinstance(values, list) or not isinstance(anchors, list):
            raise ValueError(
                f"{context} must return list fields {requirement_key} and {anchor_key}"
            )
        if len(values) != len(anchors):
            raise ValueError(
                f"{context} {anchor_key} must align one-to-one with {requirement_key}"
            )
        if merge_target:
            if values or anchors:
                raise ValueError(
                    f"{context} merged-away row must clear {requirement_key} and {anchor_key}"
                )
            continue
        for anchor in anchors:
            occurrence_count = text.count(str(anchor))
            if occurrence_count != 1:
                raise ValueError(
                    f"{context} Sol narration anchor must be a unique verbatim substring; "
                    f"anchor={anchor!r}; occurrence_count={occurrence_count}"
                )


def _merge_capacity_visual_requirements(
    requirement_rows: Sequence[Mapping[str, Any]],
    *,
    context: str,
) -> dict[str, list[str]]:
    """Union visual contracts without separating each obligation from its Sol anchor."""

    merged: dict[str, list[str]] = {
        "required_entities": [],
        "required_actions": [],
        "preferred_scene_types": [],
        "negative_constraints": [],
        "required_entity_anchors": [],
        "required_action_anchors": [],
    }
    for index, requirements in enumerate(requirement_rows, 1):
        if not isinstance(requirements, Mapping):
            raise ValueError(f"{context} visual requirements row {index} is malformed")
        for requirement_key, anchor_key in (
            ("required_entities", "required_entity_anchors"),
            ("required_actions", "required_action_anchors"),
        ):
            values = [str(value) for value in requirements.get(requirement_key, ())]
            anchors = [str(value) for value in requirements.get(anchor_key, ())]
            if len(values) != len(anchors):
                raise ValueError(
                    f"{context} {anchor_key} must align one-to-one with {requirement_key}"
                )
            for value, anchor in zip(values, anchors):
                if value in merged[requirement_key]:
                    continue
                merged[requirement_key].append(value)
                merged[anchor_key].append(anchor)
        for key in ("preferred_scene_types", "negative_constraints"):
            for raw in requirements.get(key, ()):
                value = str(raw)
                if value and value not in merged[key]:
                    merged[key].append(value)
    return merged


def _capacity_beat_patch_response_schema() -> dict[str, Any]:
    string_array = {
        "type": "array",
        "items": {"type": "string", "minLength": 1},
        "uniqueItems": True,
    }
    return {
        "type": "object",
        "additionalProperties": False,
        "required": ["patches"],
        "properties": {
            "patches": {
                "type": "array",
                "minItems": 1,
                "maxItems": 8,
                "items": {
                    "type": "object",
                    "additionalProperties": False,
                    "required": [
                        "beat_id",
                        "text",
                        "type",
                        "visual_requirements",
                        "visual_support_requirement",
                        "allowed_source_ids",
                        "evidence_refs",
                        "routing_rationale",
                        "merge_into_beat_id",
                    ],
                    "properties": {
                        "beat_id": {"type": "string", "minLength": 1},
                        # A merged-away row may have empty text.  Retained rows are
                        # checked fail-closed after merge targets are validated.
                        "text": {"type": "string"},
                        # The controller owns the required type and the prompt
                        # requires every patch to return it explicitly.  Keeping
                        # this field required also satisfies strict provider JSON
                        # Schema closure (every declared property is required).
                        "type": {"enum": sorted(BEAT_TYPES)},
                        "visual_requirements": {
                            "type": "object",
                            "additionalProperties": False,
                            "required": [
                                "required_entities",
                                "required_actions",
                                "preferred_scene_types",
                                "negative_constraints",
                                "required_entity_anchors",
                                "required_action_anchors",
                            ],
                            "properties": {
                                key: string_array
                                for key in (
                                    "required_entities",
                                    "required_actions",
                                    "preferred_scene_types",
                                    "negative_constraints",
                                    "required_entity_anchors",
                                    "required_action_anchors",
                                )
                            },
                        },
                        "visual_support_requirement": {
                            "enum": [
                                "direct_evidence_required",
                                "contextual_support_allowed",
                            ]
                        },
                        "allowed_source_ids": {
                            **string_array,
                            "minItems": 1,
                        },
                        "evidence_refs": {
                            **string_array,
                            "minItems": 1,
                        },
                        "routing_rationale": {"type": "string", "minLength": 1},
                        "merge_into_beat_id": {
                            "type": "string"
                        },
                    },
                },
            }
        },
    }


def _validate_capacity_patch_retained_text(
    patches: Mapping[str, Mapping[str, Any]],
) -> None:
    """Allow empty text only for rows explicitly removed by an adjacent merge."""

    for beat_id, patch in patches.items():
        merge_target = str(patch.get("merge_into_beat_id") or "").strip()
        if merge_target and str(patch.get("text") or "").strip():
            raise ValueError(
                "capacity patch merged-away beat text must be empty:" + str(beat_id)
            )
        if not merge_target and not str(patch.get("text") or "").strip():
            raise ValueError(
                "capacity patch retained beat text must not be empty:" + str(beat_id)
            )


def _minimum_capacity_chunk_units(
    *,
    current_chunk_units: int,
    maximum_complete_unit_loss: int,
    cumulative_complete_unit_loss: int,
) -> int:
    """Spend a complete-plan narration-loss budget once across all chunks."""

    remaining_loss = maximum_complete_unit_loss - cumulative_complete_unit_loss
    return max(0, current_chunk_units - remaining_loss)


def _adaptive_script_revision_schema(
    *, minimum_beats: int = 3, maximum_beats: int = 60
) -> dict[str, Any]:
    if minimum_beats < 1 or maximum_beats < minimum_beats:
        raise ValueError("adaptive script beat bounds are invalid")
    return {
        "type": "object",
        "additionalProperties": False,
        "required": ["title", "thesis", "chapter_starts", "beats"],
        "properties": {
            "title": {"type": "string", "minLength": 1},
            "thesis": {"type": "string", "minLength": 1},
            "chapter_starts": {
                "type": "array",
                "minItems": 1,
                "uniqueItems": True,
                "items": {"type": "string", "minLength": 1},
            },
            "beats": {
                "type": "array",
                "minItems": minimum_beats,
                "maxItems": maximum_beats,
                "items": {
                    "type": "object",
                    "additionalProperties": False,
                    "required": ["beat_id", "text"],
                    "properties": {
                        "beat_id": {"type": "string", "minLength": 1},
                        "text": {"type": "string", "minLength": 1},
                    },
                },
            },
        },
    }


def _validate_semantic_chapter_starts(
    beat_ids: Sequence[str],
    chapter_starts: Sequence[str],
) -> tuple[str, ...]:
    """Validate model-declared semantic boundaries against canonical beat order."""

    if not isinstance(beat_ids, (list, tuple)) or any(
        not isinstance(value, str) for value in beat_ids
    ):
        raise ValueError("semantic chapter validation requires string beat IDs")
    canonical = tuple(beat_ids)
    if not canonical or any(not value for value in canonical):
        raise ValueError("semantic chapter validation requires non-empty beat IDs")
    if len(set(canonical)) != len(canonical):
        raise ValueError("semantic chapter validation received duplicate beat IDs")
    if not isinstance(chapter_starts, (list, tuple)) or any(
        not isinstance(value, str) for value in chapter_starts
    ):
        raise ValueError("chapter_starts must be an ordered array of beat IDs")
    starts = tuple(chapter_starts)
    if not starts:
        raise ValueError("chapter_starts must contain the first beat ID")
    if len(set(starts)) != len(starts):
        raise ValueError("chapter_starts contains duplicate beat IDs")
    if starts[0] != canonical[0]:
        raise ValueError(
            "chapter_starts must begin with the first beat ID: " + canonical[0]
        )
    canonical_set = set(canonical)
    unknown = tuple(value for value in starts if value not in canonical_set)
    if unknown:
        raise ValueError(
            "chapter_starts contains unknown beat IDs: " + ", ".join(unknown)
        )
    start_set = set(starts)
    ordered = tuple(value for value in canonical if value in start_set)
    if starts != ordered:
        raise ValueError("chapter_starts must follow canonical beat order")
    return starts


def _adaptive_coherence_repair_schema(beat_count: int) -> dict[str, Any]:
    if beat_count < 1:
        raise ValueError("adaptive coherence repair requires at least one beat")
    return {
        "type": "object",
        "additionalProperties": False,
        "required": ["beats"],
        "properties": {
            "beats": {
                "type": "array",
                "minItems": beat_count,
                "maxItems": beat_count,
                "items": {
                    "type": "object",
                    "additionalProperties": False,
                    "required": ["beat_id", "text"],
                    "properties": {
                        "beat_id": {"type": "string", "minLength": 1},
                        "text": {"type": "string", "minLength": 1},
                    },
                },
            }
        },
    }


def _adaptive_coherence_review_schema() -> dict[str, Any]:
    return {
        "type": "object",
        "additionalProperties": False,
        "required": ["gate_passed", "issues"],
        "properties": {
            "gate_passed": {"type": "boolean"},
            "issues": {
                "type": "array",
                "items": {
                    "type": "object",
                    "additionalProperties": False,
                    "required": ["beat_ids", "issue"],
                    "properties": {
                        "beat_ids": {
                            "type": "array",
                            "minItems": 1,
                            "uniqueItems": True,
                            "items": {"type": "string", "minLength": 1},
                        },
                        "issue": {"type": "string", "minLength": 1},
                    },
                },
            },
        },
    }


def _adaptive_beat_chunk_schema() -> dict[str, Any]:
    return {
        "type": "object",
        "additionalProperties": False,
        "required": ["beats"],
        "properties": {
            "beats": {
                "type": "array",
                "minItems": 1,
                "maxItems": LOCKED_BEAT_PLANNING_CHUNK_SIZE,
                "items": _story_plan_beat_schema(
                    require_visual_anchors=True
                ),
            }
        },
    }


def minimax_narration_delivery_response_schema(
    voice_ids: Sequence[str],
) -> dict[str, Any]:
    allowed_voices = list(dict.fromkeys(str(value).strip() for value in voice_ids))
    if not allowed_voices or any(not value for value in allowed_voices):
        raise ValueError("MiniMax narration delivery requires non-empty voice IDs")
    return {
        "$schema": "https://json-schema.org/draft/2020-12/schema",
        "type": "object",
        "additionalProperties": False,
        "properties": {
            "voice_id": {"type": "string", "enum": allowed_voices},
            "emotion": {
                "type": "string",
                "enum": list(MINIMAX_NARRATION_EMOTIONS),
            },
            "speed": {
                "type": "number",
                "minimum": MINIMAX_NARRATION_SPEED_RANGE[0],
                "maximum": MINIMAX_NARRATION_SPEED_RANGE[1],
            },
            "volume": {
                "type": "number",
                "minimum": MINIMAX_NARRATION_VOLUME_RANGE[0],
                "maximum": MINIMAX_NARRATION_VOLUME_RANGE[1],
            },
            "pitch": {
                "type": "integer",
                "minimum": MINIMAX_NARRATION_PITCH_RANGE[0],
                "maximum": MINIMAX_NARRATION_PITCH_RANGE[1],
            },
            "rationale": {
                "type": "string",
                "minLength": 1,
                "maxLength": 240,
            },
        },
        "required": [
            "voice_id",
            "emotion",
            "speed",
            "volume",
            "pitch",
            "rationale",
        ],
    }


def background_music_direction_response_schema() -> dict[str, Any]:
    return {
        "$schema": "https://json-schema.org/draft/2020-12/schema",
        "type": "object",
        "additionalProperties": False,
        "required": [
            "search_queries",
            "creative_direction",
            "tonal_palette",
            "tempo_bpm",
            "energy",
            "gain_db",
            "ducking_strength",
            "fade_in_seconds",
            "fade_out_seconds",
            "rationale",
        ],
        "properties": {
            "search_queries": {
                "type": "array",
                "minItems": 2,
                "maxItems": 4,
                "items": {"type": "string", "minLength": 8, "maxLength": 140},
            },
            "creative_direction": {"type": "string", "minLength": 4, "maxLength": 300},
            "tonal_palette": {"type": "string", "minLength": 4, "maxLength": 240},
            "tempo_bpm": {"type": "integer", "minimum": 50, "maximum": 160},
            "energy": {
                "type": "string",
                "enum": ["restrained", "gentle", "medium", "energetic"],
            },
            "gain_db": {"type": "number", "minimum": -30.0, "maximum": -14.0},
            "ducking_strength": {"type": "number", "minimum": 0.3, "maximum": 0.85},
            "fade_in_seconds": {"type": "number", "minimum": 0.5, "maximum": 5.0},
            "fade_out_seconds": {"type": "number", "minimum": 1.0, "maximum": 6.0},
            "rationale": {"type": "string", "minLength": 1, "maxLength": 360},
        },
    }


def background_music_query_revision_response_schema() -> dict[str, Any]:
    return {
        "$schema": "https://json-schema.org/draft/2020-12/schema",
        "type": "object",
        "additionalProperties": False,
        "required": ["search_queries", "rationale"],
        "properties": {
            "search_queries": {
                "type": "array",
                "minItems": 2,
                "maxItems": 4,
                "items": {"type": "string", "minLength": 8, "maxLength": 100},
            },
            "rationale": {"type": "string", "minLength": 1, "maxLength": 360},
        },
    }


def background_music_candidate_response_schema(
    candidate_ids: Sequence[str],
) -> dict[str, Any]:
    eligible = list(dict.fromkeys(str(value).strip() for value in candidate_ids))
    if not eligible or any(not value for value in eligible):
        raise ValueError("background music requires candidate IDs")
    return {
        "$schema": "https://json-schema.org/draft/2020-12/schema",
        "type": "object",
        "additionalProperties": False,
        "required": ["ranked_candidates", "rationale"],
        "properties": {
            "ranked_candidates": {
                "type": "array",
                "minItems": 0,
                "maxItems": min(3, len(eligible)),
                "items": {
                    "type": "object",
                    "additionalProperties": False,
                    "required": ["video_id", "reason"],
                    "properties": {
                        "video_id": {"type": "string", "enum": eligible},
                        "reason": {"type": "string", "minLength": 1, "maxLength": 300},
                    },
                },
            },
            "rationale": {"type": "string", "minLength": 1, "maxLength": 360},
        },
    }


def section_transition_cards_response_schema(
    eligible_beat_ids: Sequence[str],
    eligible_visual_beat_ids: Sequence[str],
) -> dict[str, Any]:
    eligible = list(
        dict.fromkeys(str(value).strip() for value in eligible_beat_ids)
    )
    if not eligible or any(not value for value in eligible):
        raise ValueError("section transitions require eligible beat IDs")
    eligible_visual = list(
        dict.fromkeys(str(value).strip() for value in eligible_visual_beat_ids)
    )
    if not eligible_visual or any(not value for value in eligible_visual):
        raise ValueError("section transitions require eligible visual beat IDs")
    return {
        "$schema": "https://json-schema.org/draft/2020-12/schema",
        "type": "object",
        "additionalProperties": False,
        "required": ["transitions", "rationale"],
        "properties": {
            "transitions": {
                "type": "array",
                "maxItems": min(12, len(eligible)),
                "items": {
                    "type": "object",
                    "additionalProperties": False,
                    "required": [
                        "incoming_beat_id",
                        "incoming_visual_beat_id",
                        "eyebrow",
                        "title",
                        "title_anchor",
                        "subtitle",
                        "design",
                    ],
                    "properties": {
                        "incoming_beat_id": {
                            "type": "string",
                            "enum": eligible,
                        },
                        "incoming_visual_beat_id": {
                            "type": "string",
                            "enum": eligible_visual,
                        },
                        "eyebrow": {
                            "type": "string",
                            "maxLength": 12,
                        },
                        "title": {
                            "type": "string",
                            "minLength": 1,
                            "maxLength": 24,
                        },
                        "title_anchor": {
                            "type": "string",
                            "minLength": 1,
                            "maxLength": 24,
                        },
                        "subtitle": {
                            "type": "string",
                            "maxLength": 48,
                        },
                        "design": _section_transition_design_schema(),
                    },
                },
            },
            "rationale": {
                "type": "string",
                "minLength": 1,
                "maxLength": 360,
            },
        },
    }


def _section_transition_design_schema() -> dict[str, Any]:
    color = {
        "type": "string",
        "pattern": "^#[0-9A-Fa-f]{6}$",
    }
    return {
        "type": "object",
        "additionalProperties": False,
        "required": [
            "creative_direction",
            "title_color",
            "secondary_text_color",
            "accent_color",
            "backdrop_color",
            "backdrop_opacity",
            "anchor_x",
            "anchor_y",
            "text_alignment",
            "title_size_ratio",
            "letter_spacing",
            "outline_width",
            "shadow_depth",
            "accent_line_width",
            "accent_line_thickness",
            "duration_seconds",
            "fade_in_seconds",
            "fade_out_seconds",
            "entry_offset_x",
            "entry_offset_y",
            "entry_scale",
        ],
        "properties": {
            "creative_direction": {
                "type": "string",
                "minLength": 1,
                "maxLength": 240,
            },
            "title_color": dict(color),
            "secondary_text_color": dict(color),
            "accent_color": dict(color),
            "backdrop_color": dict(color),
            "backdrop_opacity": {
                "type": "number",
                "minimum": 0.0,
                "maximum": 0.75,
            },
            "anchor_x": {"type": "number", "minimum": 0.05, "maximum": 0.95},
            "anchor_y": {"type": "number", "minimum": 0.15, "maximum": 0.85},
            "text_alignment": {
                "type": "string",
                "enum": ["left", "center", "right"],
            },
            "title_size_ratio": {
                "type": "number",
                "minimum": 0.05,
                "maximum": 0.16,
            },
            "letter_spacing": {
                "type": "number",
                "minimum": -2.0,
                "maximum": 12.0,
            },
            "outline_width": {
                "type": "number",
                "minimum": 0.0,
                "maximum": 6.0,
            },
            "shadow_depth": {
                "type": "number",
                "minimum": 0.0,
                "maximum": 12.0,
            },
            "accent_line_width": {
                "type": "number",
                "minimum": 0.0,
                "maximum": 0.35,
            },
            "accent_line_thickness": {
                "type": "number",
                "minimum": 1.0,
                "maximum": 8.0,
            },
            "duration_seconds": {
                "type": "number",
                "minimum": 0.6,
                "maximum": 2.4,
            },
            "fade_in_seconds": {
                "type": "number",
                "minimum": 0.0,
                "maximum": 0.8,
            },
            "fade_out_seconds": {
                "type": "number",
                "minimum": 0.0,
                "maximum": 0.8,
            },
            "entry_offset_x": {
                "type": "number",
                "minimum": -0.15,
                "maximum": 0.15,
            },
            "entry_offset_y": {
                "type": "number",
                "minimum": -0.15,
                "maximum": 0.15,
            },
            "entry_scale": {
                "type": "number",
                "minimum": 0.8,
                "maximum": 1.2,
            },
        },
    }


def _fixture_section_transition_design() -> dict[str, Any]:
    return {
        "creative_direction": "Fixture-only restrained editorial title treatment.",
        "title_color": "#FFFFFF",
        "secondary_text_color": "#E8E8E8",
        "accent_color": "#79D7FF",
        "backdrop_color": "#081018",
        "backdrop_opacity": 0.36,
        "anchor_x": 0.5,
        "anchor_y": 0.5,
        "text_alignment": "center",
        "title_size_ratio": 0.095,
        "letter_spacing": 1.0,
        "outline_width": 1.5,
        "shadow_depth": 0.0,
        "accent_line_width": 0.08,
        "accent_line_thickness": 2.0,
        "duration_seconds": 2.2,
        "fade_in_seconds": 0.18,
        "fade_out_seconds": 0.26,
        "entry_offset_x": 0.0,
        "entry_offset_y": 0.018,
        "entry_scale": 0.96,
    }


def validate_section_transition_visual_bindings(
    transitions: Sequence[Mapping[str, Any]],
    visual_beats: Sequence[Mapping[str, Any]],
) -> None:
    """Require each visible title to start on a positively grounded visual beat."""

    visual_by_id: dict[str, dict[str, Any]] = {}
    for raw in visual_beats:
        row = dict(raw)
        visual_id = str(row.get("beat_id") or "")
        if not visual_id or visual_id in visual_by_id:
            raise ValueError(
                "section transition selection requires unique visual beat IDs"
            )
        visual_by_id[visual_id] = row

    errors: list[str] = []
    for transition_index, transition in enumerate(transitions):
        incoming = str(transition.get("incoming_beat_id") or "")
        visual_id = str(transition.get("incoming_visual_beat_id") or "")
        visual = visual_by_id.get(visual_id)
        if visual is None:
            errors.append(
                "transition "
                f"{transition_index} incoming_beat_id={incoming!r} has unknown "
                f"incoming_visual_beat_id={visual_id!r}"
            )
            continue
        parent_id = str(visual.get("narration_unit_id") or visual_id)
        if parent_id != incoming:
            errors.append(
                "transition "
                f"{transition_index} incoming_beat_id={incoming!r} cannot use "
                f"incoming_visual_beat_id={visual_id!r}; that visual beat belongs "
                f"to narration_unit_id={parent_id!r}"
            )
            continue

        anchor = str(transition.get("title_anchor") or "").strip()
        folded_anchor = anchor.casefold()
        visual_text = str(visual.get("text") or "")
        if not folded_anchor or folded_anchor not in visual_text.casefold():
            errors.append(
                "transition "
                f"{transition_index} incoming_beat_id={incoming!r} "
                f"incoming_visual_beat_id={visual_id!r} uses "
                f"title_anchor={anchor!r}, which is not positively grounded: "
                "that exact spoken anchor is not "
                f"present in the selected visual beat narration text={visual_text!r}; "
                "choose a short exact phrase from that text or bind the card to the "
                "visual beat where its subject is spoken"
            )
    if errors:
        raise ValueError(" | ".join(errors))


def repair_section_transition_spoken_anchors(
    selection: Mapping[str, Any],
    visual_beats: Sequence[Mapping[str, Any]],
) -> dict[str, Any]:
    """Contract a near-match timing anchor to verbatim selected-beat narration.

    Sol may preserve the correct subject while paraphrasing the final word of a
    timing anchor.  Only a contiguous, substantial word run is accepted here;
    unrelated anchors still fail the binding validator and return to Sol with
    actionable feedback.
    """

    result = dict(selection)
    raw_transitions = result.get("transitions")
    if not isinstance(raw_transitions, list):
        return result
    visual_text_by_id = {
        str(row.get("beat_id") or ""): str(row.get("text") or "")
        for row in visual_beats
        if str(row.get("beat_id") or "")
    }
    transitions: list[Any] = []
    for raw in raw_transitions:
        if not isinstance(raw, Mapping):
            transitions.append(raw)
            continue
        transition = dict(raw)
        anchor = str(transition.get("title_anchor") or "").strip()
        visual_text = visual_text_by_id.get(
            str(transition.get("incoming_visual_beat_id") or ""),
            "",
        )
        if anchor and visual_text and anchor.casefold() not in visual_text.casefold():
            repaired = _substantial_verbatim_anchor(anchor, visual_text)
            if repaired is not None:
                transition["title_anchor"] = repaired
        transitions.append(transition)
    result["transitions"] = transitions
    return result


def _only_section_transition_numeric_bound_errors(
    errors: Sequence[ValidationError],
    renderer_numeric_limits: Mapping[str, Mapping[str, float]],
) -> bool:
    if not errors:
        return False
    for error in errors:
        path = tuple(error.absolute_path)
        if (
            len(path) != 4
            or path[0] != "transitions"
            or not isinstance(path[1], int)
            or path[2] != "design"
            or str(path[3]) not in renderer_numeric_limits
            or error.validator not in {"minimum", "maximum"}
        ):
            return False
    return True


def repair_section_transition_numeric_bounds(
    selection: Mapping[str, Any],
    errors: Sequence[ValidationError],
    renderer_numeric_limits: Mapping[str, Mapping[str, float]],
) -> dict[str, Any]:
    """Clamp only final-attempt renderer-number violations.

    Sol receives two actionable correction attempts first.  This deterministic
    last-mile repair cannot alter selection, binding, order, text, or timing
    anchors, and the complete schema is validated again immediately afterward.
    """

    result = dict(selection)
    raw_transitions = result.get("transitions")
    if not isinstance(raw_transitions, list):
        return result
    transitions = [dict(value) if isinstance(value, Mapping) else value for value in raw_transitions]
    for error in errors:
        path = tuple(error.absolute_path)
        index = int(path[1])
        field = str(path[3])
        transition = transitions[index]
        if not isinstance(transition, dict):
            continue
        raw_design = transition.get("design")
        if not isinstance(raw_design, Mapping):
            continue
        design = dict(raw_design)
        limits = renderer_numeric_limits[field]
        boundary = float(limits[str(error.validator)])
        design[field] = boundary
        transition["design"] = design
    result["transitions"] = transitions
    return result


def _substantial_verbatim_anchor(anchor: str, visual_text: str) -> str | None:
    token_pattern = re.compile(r"[\w]+(?:['’-][\w]+)*", re.UNICODE)
    anchor_tokens = [
        (match.group(0).casefold(), match.start(), match.end())
        for match in token_pattern.finditer(anchor)
    ]
    visual_tokens = [
        (match.group(0).casefold(), match.start(), match.end())
        for match in token_pattern.finditer(visual_text)
    ]
    if not anchor_tokens or not visual_tokens:
        return None

    trailing_connectors = {"a", "an", "and", "for", "of", "or", "the", "to", "with"}
    best: tuple[int, int, int] | None = None
    for anchor_index in range(len(anchor_tokens)):
        for visual_index in range(len(visual_tokens)):
            length = 0
            while (
                anchor_index + length < len(anchor_tokens)
                and visual_index + length < len(visual_tokens)
                and anchor_tokens[anchor_index + length][0]
                == visual_tokens[visual_index + length][0]
            ):
                length += 1
            while length and anchor_tokens[anchor_index + length - 1][0] in trailing_connectors:
                length -= 1
            if length < 2 or length / len(anchor_tokens) < 0.5:
                continue
            start = visual_tokens[visual_index][1]
            end = visual_tokens[visual_index + length - 1][2]
            if end - start > 24:
                continue
            candidate = (length, end - start, visual_index)
            if best is None or candidate[:2] > best[:2]:
                best = candidate
    if best is None:
        return None
    length, _, visual_index = best
    start = visual_tokens[visual_index][1]
    end = visual_tokens[visual_index + length - 1][2]
    return visual_text[start:end]


def initial_draft_response_schema(max_youtube_queries: int) -> dict[str, Any]:
    if not 1 <= int(max_youtube_queries) <= 12:
        raise ValueError("max_youtube_queries must be between 1 and 12")
    return {
        "type": "object",
        "additionalProperties": False,
        "required": [
            "script",
            "script_anchor_claims",
            "youtube_queries",
            "editorial_rationale",
        ],
        "properties": {
            "script": {"type": "string", "minLength": 1},
            "script_anchor_claims": {
                "type": "array",
                "items": {"type": "string", "minLength": 1},
                "uniqueItems": True,
            },
            "youtube_queries": {
                "type": "array",
                "minItems": 1,
                "maxItems": int(max_youtube_queries),
                "items": {"type": "string", "minLength": 2, "maxLength": 160},
                "uniqueItems": True,
            },
            "editorial_rationale": {"type": "string", "minLength": 1},
        },
    }


def _v1_final_narration_query_schema(max_youtube_queries: int) -> dict[str, Any]:
    if not 1 <= int(max_youtube_queries) <= 12:
        raise ValueError("max_youtube_queries must be between 1 and 12")
    return {
        "type": "object",
        "additionalProperties": False,
        "properties": {
            "youtube_queries": {
                "type": "array",
                "minItems": 1,
                "maxItems": int(max_youtube_queries),
                "items": {"type": "string", "minLength": 2, "maxLength": 160},
                "uniqueItems": True,
            },
            "editorial_rationale": {"type": "string", "minLength": 1},
        },
        "required": ["youtube_queries", "editorial_rationale"],
    }


def _material_feedback_compatibility_issues(
    response: Mapping[str, Any],
    *,
    current_plan: Mapping[str, Any],
    infeasible_beats: Sequence[Mapping[str, Any]] = (),
    acquisition_allowed: bool | None = None,
) -> list[str]:
    narration_rows = {
        str(value.get("beat_id") or ""): dict(value)
        for value in current_plan.get("beats", ())
        if isinstance(value, Mapping)
    }
    visual_rows = {
        str(value.get("visual_beat_id") or value.get("beat_id") or ""): dict(value)
        for value in current_plan.get("visual_beats", ())
        if isinstance(value, Mapping)
    }
    # ``beats`` remains the accepted parent narration plan.  Atomic montage
    # children live in a separate projection so a child ID can never silently
    # masquerade as a Writer-editable narration unit.
    beat_rows = {**narration_rows, **visual_rows}
    beat_types = {
        beat_id: str(value.get("type") or "")
        for beat_id, value in beat_rows.items()
    }
    beat_support = {
        beat_id: str(value.get("visual_support_requirement") or "")
        for beat_id, value in beat_rows.items()
    }
    global_assignment_contention_ids = {
        str(value.get("beat_id") or "")
        for value in infeasible_beats
        if isinstance(value, Mapping)
        and str(value.get("capacity_analysis_kind") or "")
        == "global_assignment_contention"
        and str(value.get("beat_id") or "")
    }
    protected_anchor_ids = {
        str(value.get("beat_id") or "")
        for value in infeasible_beats
        if isinstance(value, Mapping)
        and value.get("anchor_claim") is True
        and str(value.get("beat_id") or "")
    }
    infeasible_by_id = {
        str(value.get("beat_id") or ""): value
        for value in infeasible_beats
        if isinstance(value, Mapping) and str(value.get("beat_id") or "")
    }
    issues: list[str] = []
    if global_assignment_contention_ids and acquisition_allowed is not None:
        contention_decision_ids = [
            str(value.get("beat_id") or "")
            for value in response.get("decisions", ())
            if isinstance(value, Mapping)
            and str(value.get("beat_id") or "")
            in global_assignment_contention_ids
        ]
        for beat_id in sorted(global_assignment_contention_ids):
            if contention_decision_ids.count(beat_id) != 1:
                issues.append(
                    f"{beat_id} solver-proven global_assignment_contention must "
                    "receive exactly one material-feedback decision"
                )
        if response.get("duration_redistribution_targets"):
            issues.append(
                "solver-proven global_assignment_contention forbids duration "
                "redistribution"
            )
    for decision in response.get("decisions", ()):
        if not isinstance(decision, Mapping):
            continue
        beat_id = str(decision.get("beat_id") or "")
        beat_type = beat_types.get(beat_id, "")
        action = str(decision.get("action") or "")
        target_beat_type = str(decision.get("target_beat_type") or "")
        preserve_text_exactly = decision.get("preserve_text_exactly") is True
        target_source_ids = [
            str(value) for value in decision.get("target_source_ids", ())
        ]
        atomic_montage = str(decision.get("adaptation_goal") or "") == "atomic_montage"
        atomic_montage_legal = atomic_montage and (
            is_machine_checkable_atomic_visual_rebind_decision(
                {
                    **decision,
                    "accepted_qualified_shot_ids": infeasible_by_id.get(
                        beat_id, {}
                    ).get("accepted_qualified_shot_ids", ()),
                },
                atomic_visual_rebind_feedback_row(
                    current_plan, infeasible_by_id.get(beat_id, {"beat_id": beat_id})
                ),
            )
        )
        if beat_id in protected_anchor_ids and action == "adapt_script" and not atomic_montage_legal:
            issues.append(
                f"{beat_id} protected anchor cannot use adapt_script"
            )
        if atomic_montage and not atomic_montage_legal:
            issues.append(
                f"{beat_id} atomic_montage requires a same-route, "
                "independently anchored multi-entity narration beat"
            )
        if (
            beat_id in global_assignment_contention_ids
            and acquisition_allowed is not None
        ):
            if acquisition_allowed and action != "acquire_material":
                issues.append(
                    f"{beat_id} solver-proven global_assignment_contention "
                    f"requires action acquire_material; {action or 'empty'} is forbidden"
                )
            if not acquisition_allowed and action in {
                "acquire_material",
                "acquire_and_adapt",
            }:
                issues.append(
                    f"{beat_id} exhausted global_assignment_contention must use an "
                    "evidence-backed adaptation or manual_resolution"
                )
            query = str(decision.get("youtube_query") or "").strip()
            if acquisition_allowed and not query:
                issues.append(
                    f"{beat_id} solver-proven global_assignment_contention "
                    "requires a non-empty focused acquisition query"
                )
            if not acquisition_allowed and query:
                issues.append(
                    f"{beat_id} exhausted global_assignment_contention must not "
                    "return an acquisition query"
                )
        issues.extend(
            _material_adaptation_obligation_issues(
                decision,
                current_text=str(beat_rows.get(beat_id, {}).get("text") or ""),
            )
        )
        if action in {
            "adapt_script",
            "reclassify_support",
            "reroute_only",
        } and not target_source_ids:
            issues.append(
                f"{beat_id} action {action} must retain or declare an existing target route"
            )
        if action in {"acquire_material", "manual_resolution"} and target_source_ids:
            issues.append(
                f"{beat_id} action {action} must not declare an existing target route"
            )
        if action != "reclassify_support" and target_beat_type:
            issues.append(
                f"{beat_id} action {action} must leave target_beat_type empty"
            )
        if action not in {"reclassify_support", "reroute_only"} and preserve_text_exactly:
            issues.append(
                f"{beat_id} action {action} cannot claim the support-only exact-text path"
            )
        if action == "reroute_only":
            current_route = {
                str(value)
                for value in beat_rows.get(beat_id, {}).get(
                    "allowed_source_ids", ()
                )
            }
            if not preserve_text_exactly:
                issues.append(
                    f"{beat_id} reroute_only must preserve narration text exactly"
                )
            if set(target_source_ids) == current_route:
                issues.append(
                    f"{beat_id} reroute_only must declare a different target route"
                )
        if (
            action == "reclassify_support"
            and beat_support.get(beat_id) == "contextual_support_allowed"
        ):
            issues.append(
                f"{beat_id} already uses contextual_support_allowed; "
                "reclassify_support cannot add capacity, so choose adapt_script or "
                "manual_resolution"
            )
        elif action == "reclassify_support":
            try:
                resolved_type = resolve_exact_text_contextual_reclassification(
                    current_type=beat_type,
                    current_support=beat_support.get(beat_id, ""),
                    target_type=target_beat_type,
                    preserve_text_exactly=preserve_text_exactly,
                )
                validate_exact_text_contextual_semantic_eligibility(
                    beat_rows.get(beat_id, {}),
                    resolved_target_type=resolved_type,
                )
            except ValueError as exc:
                issues.append(f"{beat_id} {exc}")
    redistribution = current_plan.get("duration_redistribution")
    candidates = (
        redistribution.get("candidates", ())
        if isinstance(redistribution, Mapping)
        else ()
    )
    candidate_by_id = {
        str(value.get("beat_id") or ""): value
        for value in candidates
        if isinstance(value, Mapping) and str(value.get("beat_id") or "")
    }
    targets = response.get("duration_redistribution_targets", ())
    target_ids = [
        str(value.get("beat_id") or "")
        for value in targets
        if isinstance(value, Mapping)
    ]
    if len(target_ids) != len(set(target_ids)):
        issues.append("duration redistribution target beat IDs must be unique")
    required_units = (
        int(redistribution.get("required_additional_effective_units") or 0)
        if isinstance(redistribution, Mapping)
        else 0
    )
    selected_units = 0
    for target in targets:
        if not isinstance(target, Mapping):
            continue
        beat_id = str(target.get("beat_id") or "")
        units = int(target.get("additional_effective_units") or 0)
        candidate = candidate_by_id.get(beat_id)
        if candidate is None:
            issues.append(
                f"duration redistribution target {beat_id!r} is not a supplied candidate"
            )
            continue
        maximum = int(candidate.get("maximum_additional_effective_units") or 0)
        if units > maximum:
            issues.append(
                f"duration redistribution target {beat_id} requested {units} units; "
                f"maximum is {maximum}"
            )
        selected_units += units
    if required_units > 0 and selected_units < required_units:
        issues.append(
            "duration redistribution targets provide "
            f"{selected_units} units but require at least {required_units}"
        )
    if required_units == 0 and target_ids:
        issues.append(
            "duration redistribution targets must be empty when no redistribution is required"
        )
    return issues


def material_feedback_response_schema(
    *, acquisition_allowed: bool = True
) -> dict[str, Any]:
    allowed_actions = (
        [
            "acquire_material",
            "adapt_script",
            "acquire_and_adapt",
            "reclassify_support",
            "reroute_only",
            "manual_resolution",
        ]
        if acquisition_allowed
        else [
            "adapt_script",
            "reclassify_support",
            "reroute_only",
            "manual_resolution",
        ]
    )
    return {
        "type": "object",
        "additionalProperties": False,
        "required": [
            "decisions",
            "duration_redistribution_targets",
            "revision_strategy",
        ],
        "properties": {
            "decisions": {
                "type": "array",
                "minItems": 1,
                "items": {
                    "type": "object",
                    "additionalProperties": False,
                    "required": [
                        "beat_id",
                        "action",
                        "reason",
                        "youtube_query",
                        "target_source_ids",
                        "target_beat_type",
                        "preserve_text_exactly",
                        "adaptation_goal",
                        "required_removed_text_fragments",
                    ],
                    "properties": {
                        "beat_id": {"type": "string", "minLength": 1},
                        "action": {"enum": allowed_actions},
                        "reason": {"type": "string", "minLength": 1},
                        "youtube_query": {"type": "string"},
                        "target_source_ids": {
                            "type": "array",
                            "items": {"type": "string", "minLength": 1},
                            "uniqueItems": True,
                        },
                        "target_beat_type": {
                            "enum": ["", "opinion_or_evaluation"]
                        },
                        "preserve_text_exactly": {"type": "boolean"},
                        # Both fields are required in fresh controller output.
                        # Persisted reports are bound to the decision-policy
                        # version before reuse, so stale reports never need to
                        # pass this response schema.
                        "adaptation_goal": {
                            "enum": [
                                "",
                                "remove_unsupported_detail",
                                "fit_duration",
                                "merge_or_compress",
                                "reroute_or_reframe",
                                "atomic_montage",
                                "duration_redistribution",
                            ]
                        },
                        "required_removed_text_fragments": {
                            "type": "array",
                            "items": {"type": "string", "minLength": 1},
                            "uniqueItems": True,
                        },
                    },
                },
            },
            "duration_redistribution_targets": {
                "type": "array",
                "maxItems": 8,
                "items": {
                    "type": "object",
                    "additionalProperties": False,
                    "required": [
                        "beat_id",
                        "additional_effective_units",
                        "reason",
                    ],
                    "properties": {
                        "beat_id": {"type": "string", "minLength": 1},
                        "additional_effective_units": {
                            "type": "integer",
                            "minimum": 1,
                        },
                        "reason": {"type": "string", "minLength": 1},
                    },
                },
            },
            "revision_strategy": {"type": "string", "minLength": 1},
        },
    }


def _material_adaptation_obligation_issues(
    decision: Mapping[str, Any],
    *,
    current_text: str,
    revised_text: str | None = None,
) -> list[str]:
    """Validate exact source-text removals without inventing a change quota.

    A small duration repair may legitimately change only a few characters, while
    an unsupported detail must disappear regardless of edit distance.  The
    material controller therefore names exact fragments from the accepted beat;
    this helper first binds them to that baseline and, when ``revised_text`` is
    supplied, fails closed if any survives the patch.
    """

    beat_id = str(decision.get("beat_id") or "")
    action = str(decision.get("action") or "")
    goal = str(decision.get("adaptation_goal") or "")
    raw_fragments = decision.get("required_removed_text_fragments", ())
    if not isinstance(raw_fragments, (list, tuple)):
        return [f"{beat_id} required_removed_text_fragments must be an array"]
    fragments = [str(value).strip() for value in raw_fragments if str(value).strip()]
    issues: list[str] = []
    adaptation_actions = {"adapt_script", "acquire_and_adapt"}
    if action not in adaptation_actions and (goal or fragments):
        issues.append(
            f"{beat_id} action {action} cannot declare a script-removal obligation"
        )
        return issues
    if goal == "remove_unsupported_detail" and not fragments:
        issues.append(
            f"{beat_id} remove_unsupported_detail requires at least one exact "
            "source-text fragment"
        )
    if fragments and goal not in {"", "remove_unsupported_detail"}:
        issues.append(
            f"{beat_id} goal {goal} cannot declare required removed fragments"
        )
    normalized_current = _normalized_anchor_identity(current_text)
    normalized_revised = (
        _normalized_anchor_identity(revised_text)
        if revised_text is not None
        else None
    )
    for fragment in fragments:
        normalized_fragment = _normalized_anchor_identity(fragment)
        if len(normalized_fragment) < 2:
            issues.append(
                f"{beat_id} required removed fragment is too short: {fragment!r}"
            )
            continue
        if normalized_fragment not in normalized_current:
            issues.append(
                f"{beat_id} required removed fragment is not in current text: "
                f"{fragment!r}"
            )
            continue
        if (
            normalized_revised is not None
            and normalized_fragment in normalized_revised
        ):
            issues.append(
                f"{beat_id} retained unsupported required-removed fragment: "
                f"{fragment!r}"
            )
    return issues


def source_analysis_budget_response_schema(
    source_ids: Sequence[str],
) -> dict[str, Any]:
    identifiers = tuple(dict.fromkeys(str(value) for value in source_ids if str(value)))
    if not identifiers:
        raise ValueError("source analysis budget schema requires source IDs")
    return {
        "type": "object",
        "additionalProperties": False,
        "required": ["plans", "monitoring_summary"],
        "properties": {
            "plans": {
                "type": "array",
                "minItems": len(identifiers),
                "maxItems": len(identifiers),
                "items": {
                    "type": "object",
                    "additionalProperties": False,
                    "required": [
                        "source_id",
                        "analysis_mode",
                        "max_shots",
                        "reason",
                    ],
                    "properties": {
                        "source_id": {"enum": list(identifiers)},
                        "analysis_mode": {"enum": ["full", "bounded_uniform"]},
                        "max_shots": {
                            "type": "integer",
                            "minimum": SOURCE_ANALYSIS_MIN_SHOTS,
                            "maximum": SOURCE_ANALYSIS_MAX_SHOTS,
                        },
                        "reason": {"type": "string", "minLength": 1},
                    },
                },
            },
            "monitoring_summary": {"type": "string", "minLength": 1},
        },
    }


def editorial_brief_schema() -> dict[str, Any]:
    string_array = {
        "type": "array",
        "items": {"type": "string", "minLength": 1},
        "uniqueItems": True,
    }
    return {
        "type": "object",
        "additionalProperties": False,
        "required": [
            "schema_version",
            "user_instruction",
            "target_audience",
            "central_question",
            "angle",
            "desired_takeaway",
            "narrative_strategy",
            "must_cover",
            "avoid",
        ],
        "properties": {
            "schema_version": {"const": EDITORIAL_BRIEF_VERSION},
            "user_instruction": {"type": "string"},
            "target_audience": {"type": "string", "minLength": 1},
            "central_question": {"type": "string", "minLength": 1},
            "angle": {"type": "string", "minLength": 1},
            "desired_takeaway": {"type": "string", "minLength": 1},
            "narrative_strategy": {"type": "string", "minLength": 1},
            "must_cover": {**string_array, "minItems": 1},
            "avoid": string_array,
        },
    }


def _editorial_brief_generation_schema() -> dict[str, Any]:
    schema = editorial_brief_schema()
    schema["required"] = [
        value
        for value in schema["required"]
        if value not in {"schema_version", "user_instruction"}
    ]
    schema["properties"] = {
        key: value
        for key, value in schema["properties"].items()
        if key not in {"schema_version", "user_instruction"}
    }
    return schema


def _story_plan_beat_schema(
    *, require_visual_anchors: bool = False, require_spoken_spans: bool = False,
) -> dict[str, Any]:
    string_array = {"type": "array", "items": {"type": "string", "minLength": 1}, "uniqueItems": True}
    return {
        "type": "object",
        "additionalProperties": False,
        "required": [
            "beat_id", "text", "type", "entities", "time_period", "visual_requirements",
            "visual_support_requirement", "importance", "routing_mode", "allowed_source_ids",
            "minimum_distinct_source_count", "forbidden_source_ids", "routing_rationale",
            "evidence_refs",
        ],
        "properties": {
            "beat_id": {"type": "string", "minLength": 1},
            "text": {"type": "string", "minLength": 1},
            "type": {"enum": [
                "factual_event", "concrete_action", "biographical_fact",
                "quotation_or_testimonial", "opinion_or_evaluation", "emotional_statement",
                "narrative_transition", "rhetorical_statement",
            ]},
            "entities": {
                "type": "object", "additionalProperties": False,
                "required": ["people", "locations", "events"],
                "properties": {key: string_array for key in ("people", "locations", "events")},
            },
            "time_period": {"type": "string", "minLength": 1},
            "visual_requirements": {
                "type": "object", "additionalProperties": False,
                "required": [
                    "required_entities", "required_actions",
                    "preferred_scene_types", "negative_constraints",
                    *(
                        ["required_entity_anchors", "required_action_anchors"]
                        if require_visual_anchors
                        else []
                    ),
                    *(["spoken_spans"] if require_spoken_spans else []),
                ],
                "properties": {**{key: string_array for key in (
                    "required_entities", "required_actions", "preferred_scene_types",
                    "negative_constraints", "required_entity_anchors",
                    "required_action_anchors",
                )}, "spoken_spans": {"type": "array", "minItems": 1,
                                       "items": spoken_visual_span_schema()}},
            },
            "visual_support_requirement": {
                "enum": [
                    "direct_evidence_required", "speaker_attribution_preferred",
                    "contextual_support_allowed", "neutral_bridge_allowed", "visual_support_optional",
                ],
                "description": (
                    "SOL selects the evidence type from the complete claim; contextual support "
                    "is appropriate when honest same-subject footage is sufficient, while direct "
                    "evidence is reserved for claims that genuinely need one-scene proof; "
                    "quotation_or_testimonial permits direct evidence or speaker attribution"
                ),
            },
            "importance": {"type": "number", "minimum": 0.0, "maximum": 1.0},
            "routing_mode": {"enum": ["exclusive", "multi_source"]},
            "allowed_source_ids": {
                **string_array,
                "minItems": 1,
                "description": (
                    "Hard visual retrieval route only; transcript citation sources do not "
                    "belong here unless their footage is also intentionally eligible."
                ),
            },
            "minimum_distinct_source_count": {
                "type": "integer",
                "minimum": 1,
                "description": (
                    "Hard lower bound on distinct sources selected for this beat; "
                    "exclusive routes require 1 and genuine cross-source montages "
                    "require at least 2."
                ),
            },
            "forbidden_source_ids": string_array,
            "routing_rationale": {"type": "string"},
            "evidence_refs": {
                **string_array,
                "description": (
                    "Qualified transcript citations, independent of the visual route. May be "
                    "empty when this beat relies on an analyzed visual route pending downstream "
                    "shot/VLM validation, even if that source has unrelated transcript rows."
                ),
            },
        },
    }


def _locked_beat_source_route_response_schema(
    *, allowed_source_ids: Sequence[str] | None = None,
) -> dict[str, Any]:
    complete = _story_plan_beat_schema(
        require_visual_anchors=True
    )["properties"]
    complete["visual_requirements"]["required"].append("spoken_spans")
    # Intermediate route responses may honestly declare missing footage. The
    # complete saved plan and Narrative schemas still require nonempty routes.
    complete["allowed_source_ids"]["minItems"] = 0
    complete["visual_requirements"]["properties"]["spoken_spans"]["items"]["properties"]["allowed_source_ids"]["minItems"] = 0
    if allowed_source_ids is not None:
        domain = list(dict.fromkeys(str(value) for value in allowed_source_ids))
        if not domain or any(not value for value in domain):
            raise ValueError("locked visual rebind requires a nonempty frozen source domain")
        # Several string-array fields share their item schema. Replace the
        # source item nodes rather than constraining unrelated text fields.
        complete["allowed_source_ids"]["items"] = {
            **complete["allowed_source_ids"]["items"], "enum": domain,
        }
        span_sources = complete["visual_requirements"]["properties"]["spoken_spans"]["items"]["properties"]["allowed_source_ids"]
        span_sources["items"] = {**span_sources["items"], "enum": domain}
    semantic_keys = (
        "type",
        "entities",
        "time_period",
        "visual_requirements",
        "visual_support_requirement",
        "importance",
    )
    return {
        "type": "object",
        "additionalProperties": False,
        "required": ["beats"],
        "properties": {
            "beats": {
                "type": "array",
                "minItems": 1,
                "items": {
                    "type": "object",
                    "additionalProperties": False,
                    "required": [
                        "beat_id", *semantic_keys, "allowed_source_ids",
                        "minimum_distinct_source_count",
                    ],
                    "properties": {
                        "beat_id": {"type": "string", "minLength": 1},
                        **{key: complete[key] for key in semantic_keys},
                        "allowed_source_ids": complete["allowed_source_ids"],
                        "minimum_distinct_source_count": {
                            "type": "integer", "minimum": 1
                        },
                    },
                },
            }
        },
    }


def _compatible_locked_beat_support_requirement(
    beat_type: str,
    requested: str,
) -> str:
    """Keep SOL's semantic choice; locally validate only the known enums."""

    if beat_type not in BEAT_TYPES:
        raise ValueError(f"locked beat has unsupported type: {beat_type}")
    allowed = ALLOWED_SUPPORT_REQUIREMENTS_BY_BEAT_TYPE[beat_type]
    if requested not in allowed:
        raise ValueError(f"locked beat has unsupported evidence type: {requested}")
    return requested


def _story_plan_generation_response_schema(
    *, require_visual_anchors: bool = True, require_spoken_spans: bool = True,
) -> dict[str, Any]:
    string_array = {"type": "array", "items": {"type": "string", "minLength": 1}, "uniqueItems": True}
    return {
        "type": "object",
        "additionalProperties": False,
        "required": ["title", "thesis", "chapters", "beats", "attempt"],
        "properties": {
            "title": {"type": "string", "minLength": 1},
            "thesis": {"type": "string", "minLength": 1},
            "attempt": {"type": "integer", "minimum": 1},
            "chapters": {
                "type": "array", "minItems": 1,
                "items": {
                    "type": "object", "additionalProperties": False,
                    "required": ["chapter_id", "title", "objective", "source_ids", "evidence_refs"],
                    "properties": {
                        "chapter_id": {"type": "string", "minLength": 1},
                        "title": {"type": "string", "minLength": 1},
                        "objective": {"type": "string", "minLength": 1},
                        "source_ids": string_array,
                        "evidence_refs": string_array,
                    },
                },
            },
            "beats": {
                "type": "array",
                "minItems": 1,
                "items": _story_plan_beat_schema(
                    require_visual_anchors=require_visual_anchors,
                    require_spoken_spans=require_spoken_spans,
                ),
            },
        },
    }


def _chapters_from_planned_beats(
    beats: Sequence[Mapping[str, Any]],
    *,
    chapter_starts: Sequence[str],
) -> list[dict[str, Any]]:
    beat_ids = tuple(str(value.get("beat_id") or "") for value in beats)
    starts = _validate_semantic_chapter_starts(beat_ids, chapter_starts)
    offset_by_id = {beat_id: index for index, beat_id in enumerate(beat_ids)}
    boundaries = tuple(offset_by_id[value] for value in starts) + (len(beats),)
    chapters: list[dict[str, Any]] = []
    for chapter_index, (offset, end) in enumerate(
        zip(boundaries, boundaries[1:]), start=1
    ):
        rows = beats[offset:end]
        source_ids = list(
            dict.fromkeys(
                str(source_id)
                for row in rows
                for source_id in row["allowed_source_ids"]
            )
        )
        evidence_refs = list(
            dict.fromkeys(
                str(reference)
                for row in rows
                for reference in row["evidence_refs"]
            )
        )
        chapters.append(
            {
                "chapter_id": f"chapter_{chapter_index:04d}",
                "title": f"Narrative movement {chapter_index}",
                "objective": " ".join(str(row["text"]) for row in rows),
                "source_ids": source_ids,
                "evidence_refs": evidence_refs,
            }
        )
    return chapters


def _preserved_existing_chapters(
    chapters: Any,
    *,
    context: str,
) -> list[dict[str, Any]]:
    """Copy an accepted chapter contract without re-chunking it for transport."""

    if not isinstance(chapters, (list, tuple)) or not chapters:
        raise ValueError(f"{context} requires existing semantic chapters")
    copied: list[dict[str, Any]] = []
    for value in chapters:
        if not isinstance(value, Mapping):
            raise ValueError(f"{context} contains a malformed chapter")
        copied.append(dict(value))
    chapter_schema = _story_plan_generation_response_schema()["properties"][
        "chapters"
    ]
    Draft202012Validator(chapter_schema).validate(copied)
    return copied


def autonomous_plan_response_schema() -> dict[str, Any]:
    # Stored autonomous plans remain backward-compatible with artifacts made
    # before SOL supplied explicit quote bindings.  Every live SOL generation
    # path uses a stricter response schema; this persisted-artifact schema only
    # keeps old resumable plans readable by the bounded legacy resolver.
    schema = _story_plan_generation_response_schema(
        require_visual_anchors=False, require_spoken_spans=False,
    )
    schema["required"] = ["editorial_brief", *schema["required"]]
    schema["properties"] = {
        "editorial_brief": editorial_brief_schema(),
        **schema["properties"],
    }
    return schema


def _provider_compatible_schema(schema: Mapping[str, Any]) -> dict[str, Any]:
    """Project Draft 2020-12 schema projected onto provider structured-output subset.

    The complete schema is still applied by ``AutonomousMultiSourceAgent.plan``
    immediately after inference.  This projection only prevents a provider HTTP
    400 for validation keywords that its strict decoder does not implement.
    """

    unsupported = {"minLength", "minimum", "maximum", "minItems", "uniqueItems"}

    def visit(value: Any) -> Any:
        if isinstance(value, Mapping):
            return {
                key: visit(item)
                for key, item in value.items()
                if key not in unsupported
            }
        if isinstance(value, list):
            return [visit(item) for item in value]
        return value

    return visit(schema)


def _planning_projection(pack: SourceEvidencePack) -> dict[str, Any]:
    return _planning_projection_with_limit(pack, PLANNING_TRANSCRIPT_SEGMENT_LIMIT)


def _planning_projections(
    evidence: Sequence[SourceEvidencePack],
) -> list[dict[str, Any]]:
    """Bound total planner context while retaining timeline coverage for every source."""

    packs = tuple(evidence)
    if not packs:
        return []
    per_source_limit = min(
        PLANNING_TRANSCRIPT_SEGMENT_LIMIT,
        max(1, PLANNING_TOTAL_TRANSCRIPT_SEGMENT_LIMIT // len(packs)),
    )
    return [_planning_projection_with_limit(pack, per_source_limit) for pack in packs]


def _adaptive_evidence_planning_projections(
    evidence: Sequence[SourceEvidencePack],
) -> list[dict[str, Any]]:
    """Add bounded source identity only for the post-narration routing pass.

    The adaptive revision request explicitly projects these rows back to the
    transcript-only shape.  The evidence classifier sees enough aggregate
    identity to route a silent source without receiving shot descriptions,
    actions, IDs, timestamps, frames, or candidate-level acceptance evidence.
    """

    packs = tuple(evidence)
    projections = _planning_projections(packs)
    pack_by_id = {pack.source_id: pack for pack in packs}
    return [
        {
            **row,
            "source_visual_identity": _adaptive_source_visual_identity(
                pack_by_id[str(row["source_id"])]
            ),
        }
        for row in projections
    ]


def _adaptive_revision_transcript_projection(
    projection: Mapping[str, Any],
) -> dict[str, Any]:
    """Fail closed to the historical transcript-only revision authority."""

    return {
        "projection_version": str(projection["projection_version"]),
        "source_id": str(projection["source_id"]),
        "display_name": str(projection["display_name"]),
        "duration": float(projection["duration"]),
        "segments": [dict(value) for value in projection.get("segments", ())],
        "transcript_fingerprint": str(projection["transcript_fingerprint"]),
    }


def _locked_source_route_inventory(
    evidence: Sequence[SourceEvidencePack],
    *,
    request_source_ids: Sequence[str],
) -> list[dict[str, Any]]:
    """Expose bounded source identity only after narration has been locked.

    A route-only capacity retry must be able to distinguish semantically relevant
    alternative files even when request labels are generic.  This projection is
    deliberately source-level: it contains a few transcript topic snippets plus
    aggregate scene/OCR/entity hints, but no shot IDs, descriptions, actions,
    timestamps, frames, or candidate-level acceptance evidence.
    """

    expected_ids = tuple(str(value) for value in request_source_ids)
    if not expected_ids or len(expected_ids) != len(set(expected_ids)):
        raise ValueError("locked source route inventory requires unique request source IDs")
    packs_by_id: dict[str, SourceEvidencePack] = {}
    for pack in evidence:
        source_id = str(pack.source_id)
        if source_id in packs_by_id:
            raise ValueError(
                f"locked source route inventory has duplicate source {source_id}"
            )
        packs_by_id[source_id] = pack
    unknown_ids = sorted(set(packs_by_id).difference(expected_ids))
    missing_ids = sorted(set(expected_ids).difference(packs_by_id))
    if unknown_ids or missing_ids:
        raise ValueError(
            "locked source route inventory must match request sources exactly: "
            f"unknown={unknown_ids}, missing={missing_ids}"
        )

    inventory: list[dict[str, Any]] = []
    for source_id in expected_ids:
        pack = packs_by_id[source_id]
        visual_identity = _adaptive_source_visual_identity(pack)
        transcript_hints = _bounded_unique_identity_text(
            (
                value.get("text")
                for value in _bounded(
                    pack.segments, LOCKED_SOURCE_ROUTE_TOPIC_HINT_LIMIT
                )
                if isinstance(value, Mapping)
            ),
            limit=LOCKED_SOURCE_ROUTE_TOPIC_HINT_LIMIT,
            maximum_characters=240,
        )
        inventory.append(
            {
                "inventory_version": LOCKED_SOURCE_ROUTE_INVENTORY_VERSION,
                "source_id": source_id,
                "display_name": str(pack.display_name),
                "transcript_identity": {
                    "available": bool(pack.segments),
                    "topic_hints": transcript_hints,
                },
                "visual_identity": {
                    key: value
                    for key, value in visual_identity.items()
                    if key not in {"projection_version", "source_id"}
                },
            }
        )
    return _validate_locked_source_route_inventory(
        inventory,
        request_source_ids=expected_ids,
    )


def _validate_locked_source_route_inventory(
    inventory: Sequence[Mapping[str, Any]],
    *,
    request_source_ids: Sequence[str],
) -> list[dict[str, Any]]:
    """Fail closed before sending any source identity map to the classifier."""

    expected_ids = [str(value) for value in request_source_ids]
    if not expected_ids or len(expected_ids) != len(set(expected_ids)):
        raise ValueError("locked route request source IDs must be non-empty and unique")
    rows = [dict(value) for value in inventory]
    actual_ids = [str(value.get("source_id") or "") for value in rows]
    if actual_ids != expected_ids:
        raise ValueError(
            "locked source route inventory IDs or order differ from request: "
            f"expected {expected_ids}, received {actual_ids}"
        )
    for row in rows:
        source_id = str(row["source_id"])
        if row.get("inventory_version") != LOCKED_SOURCE_ROUTE_INVENTORY_VERSION:
            raise ValueError(
                f"locked source route inventory {source_id} has an invalid version"
            )
        transcript_identity = row.get("transcript_identity")
        visual_identity = row.get("visual_identity")
        if not isinstance(transcript_identity, Mapping) or not isinstance(
            visual_identity, Mapping
        ):
            raise ValueError(
                f"locked source route inventory {source_id} has invalid identity data"
            )
    return rows


def _adaptive_source_visual_identity(pack: SourceEvidencePack) -> dict[str, Any]:
    shots = tuple(pack.shots)
    selected = _bounded(shots, min(8, len(shots))) if shots else ()
    scene_types = _bounded_unique_identity_text(
        (value.get("scene_type") for value in selected),
        limit=8,
        maximum_characters=100,
    )
    ocr_hints = _bounded_unique_identity_text(
        (
            value.get("ocr_text")
            for value in selected
            if str(value.get("ocr_text") or "").strip().casefold()
            not in {"", "unknown", "none", "n/a", "no text", "unreadable"}
        ),
        limit=8,
        maximum_characters=120,
    )
    entity_values: list[Any] = []
    for shot in selected:
        entities = shot.get("entities")
        if not isinstance(entities, Mapping):
            continue
        for category in ("people", "locations", "objects"):
            values = entities.get(category, ())
            if isinstance(values, Sequence) and not isinstance(values, (str, bytes)):
                entity_values.extend(values)
    entity_terms = _bounded_unique_identity_text(
        entity_values,
        limit=16,
        maximum_characters=80,
    )
    return {
        "projection_version": ADAPTIVE_VISUAL_IDENTITY_PROJECTION_VERSION,
        "source_id": pack.source_id,
        "analyzed_visual_available": bool(shots),
        "transcript_available": bool(pack.segments),
        "scene_types": scene_types,
        "ocr_identity_hints": ocr_hints,
        "entity_terms": entity_terms,
        "candidate_details_exposed": False,
    }


def _bounded_unique_identity_text(
    values: Iterable[Any],
    *,
    limit: int,
    maximum_characters: int,
) -> list[str]:
    output: list[str] = []
    seen: set[str] = set()
    for raw in values:
        value = str(raw or "").strip()[:maximum_characters]
        key = value.casefold()
        if value and key not in seen:
            seen.add(key)
            output.append(value)
        if len(output) >= limit:
            break
    return output


def _compact_locked_beat_projections(
    projections: Sequence[Mapping[str, Any]],
) -> list[dict[str, Any]]:
    """Keep every source visible while bounding repeated long-form chunk context."""

    output: list[dict[str, Any]] = []
    for projection in projections:
        row = dict(projection)
        segments = projection.get("segments", ())
        if not isinstance(segments, Sequence) or isinstance(segments, (str, bytes)):
            raise ValueError("locked planning projection segments must be an array")
        candidates = [value for value in segments if isinstance(value, Mapping)]
        selected = sorted(
            candidates,
            key=lambda value: (
                -len(str(value.get("text") or "")),
                str(value.get("qualified_id") or ""),
            ),
        )[:LOCKED_BEAT_TRANSCRIPT_SEGMENTS_PER_SOURCE]
        compact_segments: list[dict[str, Any]] = []
        for value in selected:
            segment = dict(value)
            segment["text"] = str(segment.get("text") or "")[
                :LOCKED_BEAT_TRANSCRIPT_CHARACTER_LIMIT
            ]
            compact_segments.append(segment)
        row["segments"] = compact_segments
        output.append(row)
    return output


def _compact_adaptive_evidence_projections(
    projections: Sequence[Mapping[str, Any]],
) -> list[dict[str, Any]]:
    """Retain bounded timeline coverage for evidence classification chunks."""

    output: list[dict[str, Any]] = []
    for projection in projections:
        row = dict(projection)
        segments = projection.get("segments", ())
        if not isinstance(segments, Sequence) or isinstance(segments, (str, bytes)):
            raise ValueError("adaptive evidence projection segments must be an array")
        selected = _bounded(
            [value for value in segments if isinstance(value, Mapping)],
            4,
        )
        row["segments"] = [
            {
                **dict(value),
                "text": str(value.get("text") or "")[:400],
            }
            for value in selected
        ]
        output.append(row)
    return output


def _validated_route_minimum_distinct_source_count(
    row: Mapping[str, Any],
    *,
    require_true_multi_source: bool,
) -> int:
    """Validate the planner-owned hard selected-source cardinality."""

    allowed = tuple(str(value) for value in row.get("allowed_source_ids", ()))
    mode = str(row.get("routing_mode") or "")
    raw = row.get("minimum_distinct_source_count", 1)
    if isinstance(raw, bool) or not isinstance(raw, int) or raw < 1:
        raise ValueError("minimum_distinct_source_count must be an integer >= 1")
    if mode == "exclusive" and raw != 1:
        raise ValueError(
            "exclusive route requires minimum_distinct_source_count=1"
        )
    if raw > len(allowed):
        raise ValueError(
            "minimum_distinct_source_count exceeds allowed_source_ids"
        )
    if require_true_multi_source and mode == "multi_source" and raw < 2:
        raise ValueError(
            "new planner multi_source montage requires "
            "minimum_distinct_source_count>=2"
        )
    return raw


def _validate_adaptive_evidence_chunk(
    response: Mapping[str, Any],
    *,
    chunk: Sequence[Mapping[str, Any]],
    source_transcripts: Sequence[Mapping[str, Any]],
    request_source_ids: Sequence[str],
) -> list[dict[str, Any]]:
    """Validate one backend-owned routing chunk without inventing a fallback route."""

    Draft202012Validator(_adaptive_beat_chunk_schema()).validate(response)
    rows = [dict(value) for value in response["beats"]]
    expected_ids = [str(value["beat_id"]) for value in chunk]
    actual_ids = [str(value["beat_id"]) for value in rows]
    if actual_ids != expected_ids:
        raise ValueError("beat IDs or order changed")

    expected_text = {
        str(value["beat_id"]): str(value["text"])
        for value in chunk
    }
    valid_sources = set(str(value) for value in request_source_ids)
    evidence_owner: dict[str, str] = {}
    analyzed_visual_source_ids: set[str] = set()
    for source in source_transcripts:
        source_id = str(source.get("source_id") or "")
        visual_identity = source.get("source_visual_identity")
        if (
            isinstance(visual_identity, Mapping)
            and visual_identity.get("analyzed_visual_available") is True
        ):
            analyzed_visual_source_ids.add(source_id)
        for segment in source.get("segments", ()):
            if not isinstance(segment, Mapping):
                continue
            qualified_id = str(segment.get("qualified_id") or "")
            if qualified_id:
                evidence_owner[qualified_id] = source_id

    for row in rows:
        beat_id = str(row["beat_id"])
        if str(row["text"]) != expected_text[beat_id]:
            raise ValueError(f"beat {beat_id} changed locked revised text")

        allowed = [str(value) for value in row["allowed_source_ids"]]
        if not allowed:
            raise ValueError(f"beat {beat_id} has no allowed_source_ids")
        unknown_allowed = [value for value in allowed if value not in valid_sources]
        if unknown_allowed:
            raise ValueError(
                f"beat {beat_id} cites unknown allowed sources {unknown_allowed}"
            )
        expected_mode = "multi_source" if len(allowed) > 1 else "exclusive"
        if str(row["routing_mode"]) != expected_mode:
            raise ValueError(
                f"beat {beat_id} routing_mode must be {expected_mode}"
            )
        _validated_route_minimum_distinct_source_count(
            row, require_true_multi_source=False
        )

        forbidden = [str(value) for value in row["forbidden_source_ids"]]
        unknown_forbidden = [value for value in forbidden if value not in valid_sources]
        if unknown_forbidden:
            raise ValueError(
                f"beat {beat_id} cites unknown forbidden sources {unknown_forbidden}"
            )
        overlap = sorted(set(allowed).intersection(forbidden))
        if overlap:
            raise ValueError(
                f"beat {beat_id} allows and forbids the same sources {overlap}"
            )

        evidence_refs = [str(value) for value in row["evidence_refs"]]
        if not evidence_refs:
            routes_without_analyzed_visuals = sorted(
                set(allowed).difference(analyzed_visual_source_ids)
            )
            if routes_without_analyzed_visuals:
                raise ValueError(
                    f"beat {beat_id} has no evidence_refs and routes sources without "
                    f"analyzed visuals {routes_without_analyzed_visuals}; citationless "
                    "routes require downstream-verifiable analyzed pixels"
                )
            continue
        unknown_refs = [value for value in evidence_refs if value not in evidence_owner]
        if unknown_refs:
            raise ValueError(
                f"beat {beat_id} invents or cannot see evidence refs {unknown_refs}"
            )
    return rows


_ADAPTIVE_SEMANTIC_METADATA_FIELDS = (
    "type",
    "entities",
    "time_period",
    "visual_requirements",
    "visual_support_requirement",
    "importance",
)
_ADAPTIVE_ROUTE_METADATA_FIELDS = (
    "routing_mode",
    "allowed_source_ids",
    "minimum_distinct_source_count",
    "forbidden_source_ids",
    "routing_rationale",
    "evidence_refs",
)


def _complete_story_plan_route(row: Mapping[str, Any]) -> bool:
    return all(field in row for field in _ADAPTIVE_ROUTE_METADATA_FIELDS)


def _merge_adaptive_evidence_metadata_authority(
    planned_beats: Sequence[Mapping[str, Any]],
    *,
    reference_beats: Sequence[Mapping[str, Any]],
    authority: Mapping[str, Any],
) -> list[dict[str, Any]]:
    """Keep evidence classification inside the controller-owned beat whitelist.

    The adaptive evidence backend owns evidence selection for authorized beats; it
    does not receive implicit permission to retype, relax support, or reroute every
    other beat in the complete response.  Merge frozen metadata locally so one
    over-broad chunk response cannot turn a bounded retry into a whole-plan change.
    """

    planned = [dict(value) for value in planned_beats]
    reference = [dict(value) for value in reference_beats]
    planned_ids = [str(value.get("beat_id") or "") for value in planned]
    reference_ids = [str(value.get("beat_id") or "") for value in reference]
    if planned_ids != reference_ids or any(not value for value in planned_ids):
        raise ValueError(
            "adaptive evidence metadata authority changed beat order or identity"
        )

    known = set(reference_ids)
    editable = {
        str(value) for value in authority.get("editable_beat_ids", ()) if str(value)
    }
    support_authorized = {
        str(value)
        for value in authority.get(
            "visual_support_reclassification_beat_ids", ()
        )
        if str(value)
    }
    type_authorized = (
        editable
        if authority.get("may_reclassify_beat_type") is True
        else set()
    )
    route_authorized = (
        editable
        if authority.get("may_change_routing_and_evidence_refs") is True
        else set()
    )
    unknown = sorted(
        (editable | support_authorized | type_authorized | route_authorized)
        .difference(known)
    )
    if unknown:
        raise ValueError(
            "adaptive evidence metadata authority contains unknown beats: "
            + ", ".join(unknown)
        )

    merged: list[dict[str, Any]] = []
    for baseline, generated in zip(reference, planned):
        beat_id = str(baseline["beat_id"])
        row = dict(generated)
        if beat_id not in editable:
            for field in _ADAPTIVE_SEMANTIC_METADATA_FIELDS:
                if field in baseline:
                    row[field] = baseline[field]
        else:
            if beat_id not in type_authorized and "type" in baseline:
                row["type"] = baseline["type"]
            if beat_id not in support_authorized:
                for field in (
                    "visual_requirements",
                    "visual_support_requirement",
                ):
                    if field in baseline:
                        row[field] = baseline[field]

        if beat_id not in route_authorized:
            if not _complete_story_plan_route(baseline):
                raise ValueError(
                    "adaptive evidence metadata authority lacks frozen route: "
                    + beat_id
                )
            for field in _ADAPTIVE_ROUTE_METADATA_FIELDS:
                row[field] = baseline[field]
        merged.append(row)
    return merged


def _planning_projection_with_limit(
    pack: SourceEvidencePack, segment_limit: int
) -> dict[str, Any]:
    return {
        "projection_version": INITIAL_PLANNING_PROJECTION_VERSION,
        "source_id": pack.source_id,
        "display_name": pack.display_name,
        "duration": pack.duration,
        # Initial story planning is deliberately blind to the Shot Catalog.  It
        # receives a deterministic, timeline-spanning Transcript projection only;
        # shots enter the system later through retrieval and VLM verification.
        "segments": [
            dict(value) for value in _bounded(pack.segments, segment_limit)
        ],
        "transcript_fingerprint": pack.transcript_fingerprint,
    }


def _brief_source_projection(pack: SourceEvidencePack) -> dict[str, Any]:
    """Expose source scope, but no transcript or visual content, to brief creation."""

    return {
        "source_id": pack.source_id,
        "display_name": pack.display_name,
        "duration": pack.duration,
    }


def _adaptive_reference_editorial_brief(
    request: AutonomousEditRequest,
) -> dict[str, Any]:
    """Derive an editorial contract without freezing backend draft wording.

    The autonomous initial draft is a revisable planning artifact, not a user
    script.  Treating its first sentence as ``central_question`` made the
    backend's own abstract setup feed back into the next prompt as a frozen
    contract.  The request is the durable authority; named subjects and
    explicitly selected script anchors remain protected separately.
    """

    instruction = str(request.instruction).strip()
    if not instruction:
        raise ValueError("adaptive reference planning requires a user instruction")
    brief = {
        "schema_version": EDITORIAL_BRIEF_VERSION,
        "user_instruction": instruction,
        "target_audience": "The audience specified or implied by the user's instruction.",
        "central_question": (
            "Resolve the concrete audience question, decision, change, or outcome "
            "implied by the user instruction; this is planning metadata and must "
            "not be recited as opening narration."
        ),
        "angle": request.style,
        "desired_takeaway": (
            "Deliver the useful understanding, choice, or conclusion requested by "
            "the user instruction without adding a spoken editorial disclaimer."
        ),
        "narrative_strategy": (
            "Treat the backend initial draft as revisable reference material. "
            "Preserve named subjects and protected claims, open on a concrete "
            "subject, action, scene, decision, result, or direct conclusion, use at "
            "most one brief setup beat, and enter substantive content by beat_0002."
        ),
        "must_cover": [instruction],
        "avoid": [
            "Reciting editorial-brief metadata as a poetic thesis or rhetorical slogan.",
            "Stacking category restatement, selection criteria, ranking disclaimers, or programme roadmaps in the cold open.",
            "Replacing reasoning with descriptions of available footage.",
        ],
    }
    Draft202012Validator(editorial_brief_schema()).validate(brief)
    return brief


def _locked_script_editorial_brief(
    request: AutonomousEditRequest,
    script_text: str,
) -> dict[str, Any]:
    """Derive the frozen brief from inputs when the user already supplied the script."""

    text = str(script_text).strip()
    if not text:
        raise ValueError("locked-script planning requires script_text")
    sentences = [
        value.strip()
        for value in re.split(r"(?<=[。！？.!?])|[\r\n]+", text)
        if value.strip()
    ]
    opening = sentences[0] if sentences else text
    conclusion = sentences[-1] if sentences else text
    brief = {
        "schema_version": EDITORIAL_BRIEF_VERSION,
        "user_instruction": request.instruction,
        "target_audience": "The audience specified or implied by the user's instruction.",
        "central_question": opening,
        "angle": request.style,
        "desired_takeaway": conclusion,
        "narrative_strategy": (
            "Preserve the user-authored narration order and prove each step with routed "
            "Transcript evidence before visual retrieval."
        ),
        "must_cover": [request.instruction],
        "avoid": [
            "Rewriting the locked narration.",
            "Replacing reasoning with descriptions of available footage.",
        ],
    }
    Draft202012Validator(editorial_brief_schema()).validate(brief)
    return brief


def _normalized_prose(value: Any) -> str:
    return re.sub(r"\s+", "", str(value)).casefold()


def _normalized_anchor_identity(value: Any) -> str:
    """Compare protected wording by content, independent of display punctuation."""

    return "".join(
        character.casefold() for character in str(value) if character.isalnum()
    )


def _punctuation_repair_parts(
    value: Any,
) -> tuple[tuple[str, ...], tuple[str, ...]]:
    """Split stable characters from the exact separator gap after each one."""

    core: list[str] = []
    gaps: list[str] = [""]
    for character in str(value):
        if character.isspace() or unicodedata.category(character).startswith("P"):
            gaps[-1] += character
            continue
        core.append(character)
        gaps.append("")
    return tuple(core), tuple(gaps)


def _punctuation_only_repair_is_safe(original: Any, repaired: Any) -> bool:
    """Allow added pauses without moving or deleting lexical boundaries.

    Stable characters and their gap positions are exact. Existing lexical
    punctuation (including apostrophes, hyphens, title marks, and colons) is
    immutable. Existing pauses may stay unchanged or become strictly stronger;
    they may never disappear or move. A new pause is forbidden inside an ASCII
    word or number, while Chinese narration may gain one pause at an empty gap.
    """

    original_core, original_gaps = _punctuation_repair_parts(original)
    repaired_core, repaired_gaps = _punctuation_repair_parts(repaired)
    if original_core != repaired_core or len(original_gaps) != len(repaired_gaps):
        return False

    for gap_index, (original_gap, repaired_gap) in enumerate(
        zip(original_gaps, repaired_gaps, strict=True)
    ):
        original_punctuation = "".join(
            character
            for character in original_gap
            if unicodedata.category(character).startswith("P")
        )
        repaired_punctuation = "".join(
            character
            for character in repaired_gap
            if unicodedata.category(character).startswith("P")
        )
        original_locked = "".join(
            character
            for character in original_punctuation
            if character not in _PUNCTUATION_REPAIR_PAUSE_STRENGTH
        )
        repaired_locked = "".join(
            character
            for character in repaired_punctuation
            if character not in _PUNCTUATION_REPAIR_PAUSE_STRENGTH
        )
        if original_locked or repaired_locked:
            if original_gap != repaired_gap:
                return False
            continue

        original_pauses = tuple(original_punctuation)
        repaired_pauses = tuple(repaired_punctuation)
        punctuation_unchanged = original_pauses == repaired_pauses
        if not punctuation_unchanged:
            if not original_pauses:
                if len(repaired_pauses) != 1 or gap_index == 0:
                    return False
                left = original_core[gap_index - 1]
                right = (
                    original_core[gap_index]
                    if gap_index < len(original_core)
                    else None
                )
                if (
                    right is not None
                    and left.isascii()
                    and left.isalnum()
                    and right.isascii()
                    and right.isalnum()
                ):
                    return False
            elif len(original_pauses) != len(repaired_pauses):
                return False
            else:
                for old_pause, new_pause in zip(
                    original_pauses,
                    repaired_pauses,
                    strict=True,
                ):
                    if old_pause == new_pause:
                        continue
                    if (
                        _PUNCTUATION_REPAIR_PAUSE_STRENGTH[new_pause]
                        <= _PUNCTUATION_REPAIR_PAUSE_STRENGTH[old_pause]
                    ):
                        return False

        if not original_pauses and not repaired_pauses:
            if original_gap != repaired_gap:
                return False

    return True


def _adaptive_revision_sequence_dissimilarity(before: Any, after: Any) -> float:
    left = "".join(
        character.casefold() for character in str(before) if character.isalnum()
    )
    right = "".join(
        character.casefold() for character in str(after) if character.isalnum()
    )
    return 1.0 - SequenceMatcher(None, left, right, autojunk=False).ratio()


def _validate_adaptive_revision_authority(
    *,
    reference_beats: Sequence[Mapping[str, Any]],
    revised_beats: Sequence[Mapping[str, Any]],
    authority: Mapping[str, Any],
    revert_excess: bool = False,
) -> tuple[list[dict[str, Any]], tuple[dict[str, Any], ...]]:
    reference = [dict(value) for value in reference_beats]
    revised = [dict(value) for value in revised_beats]
    reference_ids = [str(value.get("beat_id") or "") for value in reference]
    revised_ids = [str(value.get("beat_id") or "") for value in revised]
    if revised_ids != reference_ids:
        raise ValueError(
            "adaptive_revision_authority_changed_beat_count_order_or_identity"
        )
    editable = {str(value) for value in authority.get("editable_beat_ids", [])}
    if not editable.issubset(reference_ids):
        raise ValueError("adaptive_revision_authority_has_unknown_editable_beat")
    per_beat_limit = float(authority.get("maximum_per_beat_change_ratio", 0.0))
    total_limit = float(authority.get("maximum_total_change_ratio", 0.0))
    enforce_character_limits = bool(
        authority.get("enforce_character_change_limits", True)
    )
    reversions: list[dict[str, Any]] = []
    for before, after in zip(reference, revised):
        beat_id = str(before["beat_id"])
        ratio = _adaptive_revision_sequence_dissimilarity(
            before.get("text") or "", after.get("text") or ""
        )
        if beat_id not in editable and ratio > 0:
            raise ValueError(
                "adaptive_revision_authority_changed_frozen_beat:" + beat_id
            )
        if enforce_character_limits and ratio > per_beat_limit + 1e-9:
            if not revert_excess:
                raise ValueError(
                    "adaptive_revision_authority_exceeded_per_beat_budget:"
                    f"{beat_id}:{ratio:.6f}>{per_beat_limit:.6f}"
                )
            after["text"] = str(before.get("text") or "")
            reversions.append(
                {
                    "beat_id": beat_id,
                    "reason": "per_beat_sequence_dissimilarity_exceeded",
                    "observed": round(ratio, 6),
                    "limit": per_beat_limit,
                }
            )
    total_ratio = _adaptive_revision_sequence_dissimilarity(
        " ".join(str(value.get("text") or "") for value in reference),
        " ".join(str(value.get("text") or "") for value in revised),
    )
    if enforce_character_limits and total_ratio > total_limit + 1e-9:
        if not revert_excess:
            raise ValueError(
                "adaptive_revision_authority_exceeded_total_change_budget:"
                f"{total_ratio:.6f}>{total_limit:.6f}"
            )
        candidates = sorted(
            (
                (
                    _adaptive_revision_sequence_dissimilarity(
                        before.get("text") or "", after.get("text") or ""
                    ),
                    index,
                )
                for index, (before, after) in enumerate(zip(reference, revised))
                if str(before["beat_id"]) in editable
                and str(before.get("text") or "") != str(after.get("text") or "")
            ),
            reverse=True,
        )
        reverted_ids = {str(value["beat_id"]) for value in reversions}
        for ratio, index in candidates:
            before = reference[index]
            after = revised[index]
            beat_id = str(before["beat_id"])
            after["text"] = str(before.get("text") or "")
            if beat_id not in reverted_ids:
                reversions.append(
                    {
                        "beat_id": beat_id,
                        "reason": "whole_script_sequence_dissimilarity_exceeded",
                        "observed": round(ratio, 6),
                        "limit": total_limit,
                    }
                )
                reverted_ids.add(beat_id)
            total_ratio = _adaptive_revision_sequence_dissimilarity(
                " ".join(str(value.get("text") or "") for value in reference),
                " ".join(str(value.get("text") or "") for value in revised),
            )
            if total_ratio <= total_limit + 1e-9:
                break
        if total_ratio > total_limit + 1e-9:
            raise ValueError(
                "adaptive_revision_authority_cannot_enforce_total_change_budget:"
                f"{total_ratio:.6f}>{total_limit:.6f}"
            )
    return revised, tuple(reversions)


def _adaptive_repair_window_ids(
    ordered_beat_ids: Sequence[str],
    target_beat_ids: Sequence[str],
    *,
    radius: int,
) -> tuple[str, ...]:
    if radius < 0:
        raise ValueError("adaptive coherence repair radius cannot be negative")
    ordered = tuple(str(value) for value in ordered_beat_ids)
    if not ordered or len(set(ordered)) != len(ordered):
        raise ValueError("adaptive coherence repair beat IDs must be unique")
    targets = tuple(dict.fromkeys(str(value) for value in target_beat_ids))
    unknown = sorted(set(targets).difference(ordered))
    if unknown:
        raise ValueError(
            "adaptive coherence repair references unknown beats: "
            + ", ".join(unknown)
        )
    indices = {value: index for index, value in enumerate(ordered)}
    selected: set[str] = set()
    for beat_id in targets:
        center = indices[beat_id]
        for index in range(
            max(0, center - radius), min(len(ordered), center + radius + 1)
        ):
            selected.add(ordered[index])
    return tuple(value for value in ordered if value in selected)


def _validate_adaptive_coherence_repair_candidate(
    response: Mapping[str, Any],
    *,
    reference_beats: Sequence[Mapping[str, Any]],
    mixed_beats: Sequence[Mapping[str, Any]],
    authority: Mapping[str, Any],
    repair_window_beat_ids: Sequence[str],
) -> list[dict[str, Any]]:
    reference = [dict(value) for value in reference_beats]
    mixed = [dict(value) for value in mixed_beats]
    Draft202012Validator(
        _adaptive_coherence_repair_schema(len(reference))
    ).validate(dict(response))
    candidate = [dict(value) for value in response["beats"]]
    reference_ids = [str(value["beat_id"]) for value in reference]
    mixed_ids = [str(value["beat_id"]) for value in mixed]
    candidate_ids = [str(value["beat_id"]) for value in candidate]
    if candidate_ids != reference_ids or mixed_ids != reference_ids:
        raise ValueError(
            "adaptive coherence repair changed beat count, order, or identity"
        )
    repair_window = {str(value) for value in repair_window_beat_ids}
    unknown = sorted(repair_window.difference(reference_ids))
    if unknown:
        raise ValueError(
            "adaptive coherence repair window contains unknown beats: "
            + ", ".join(unknown)
        )
    for current, after in zip(mixed, candidate):
        beat_id = str(current["beat_id"])
        if (
            beat_id not in repair_window
            and str(after.get("text") or "") != str(current.get("text") or "")
        ):
            raise ValueError(
                "adaptive coherence repair changed text outside repair window: "
                + beat_id
            )
    validated, reversions = _validate_adaptive_revision_authority(
        reference_beats=reference,
        revised_beats=candidate,
        authority=authority,
        revert_excess=False,
    )
    if reversions:
        raise AssertionError("strict coherence repair validation reverted text")
    return validated


def _validate_adaptive_coherence_review(
    response: Mapping[str, Any], *, beat_ids: Sequence[str]
) -> dict[str, Any]:
    Draft202012Validator(_adaptive_coherence_review_schema()).validate(
        dict(response)
    )
    result = {
        "gate_passed": bool(response["gate_passed"]),
        "issues": [
            {
                "beat_ids": [str(value) for value in issue["beat_ids"]],
                "issue": str(issue["issue"]),
            }
            for issue in response["issues"]
        ],
    }
    if result["gate_passed"] == bool(result["issues"]):
        raise ValueError("adaptive coherence review gate and issues are inconsistent")
    known = {str(value) for value in beat_ids}
    for issue in result["issues"]:
        unknown = sorted(set(issue["beat_ids"]).difference(known))
        if unknown:
            raise ValueError(
                "adaptive coherence review references unknown beats: "
                + ", ".join(unknown)
            )
    return result


def _planning_request_payload(
    request: AutonomousEditRequest,
    *,
    effective_required_source_ids: Sequence[str] | None = None,
) -> dict[str, Any]:
    available_order = tuple(value.source_id for value in request.sources)
    required_source_ids = tuple(
        request.required_source_ids
        if effective_required_source_ids is None
        else (str(value) for value in effective_required_source_ids)
    )
    if len(required_source_ids) != len(set(required_source_ids)):
        raise ValueError("effective required_source_ids must be unique")
    if tuple(
        value for value in available_order if value in set(required_source_ids)
    ) != required_source_ids:
        raise ValueError(
            "effective required_source_ids must be an ordered subset of request sources"
        )
    return {
        "instruction": request.instruction,
        "target_duration": request.target_duration,
        "language": request.language,
        "style": request.style,
        "source_ids": [value.source_id for value in request.sources],
        "source_labels": [
            {
                "source_id": value.source_id,
                "display_name": value.display_name,
                "file_label": Path(value.source_path).stem,
            }
            for value in request.sources
        ],
        "source_usage_policy": request.source_usage_policy,
        "required_source_ids": list(required_source_ids),
        "material_feedback_policy": request.material_feedback_policy,
        "material_feedback_max_rounds": request.material_feedback_max_rounds,
        "script_anchor_claims": list(request.script_anchor_claims),
    }


def _fixture_editorial_brief(request: AutonomousEditRequest) -> dict[str, Any]:
    instruction = request.instruction or "Create one coherent multi-source documentary."
    return {
        "schema_version": EDITORIAL_BRIEF_VERSION,
        "user_instruction": request.instruction,
        "target_audience": "Viewers seeking a concise evidence-grounded explanation.",
        "central_question": instruction,
        "angle": "Answer the user instruction with the most suitable evidence-backed story form.",
        "desired_takeaway": "Understand the central idea supported by the transcripts.",
        "narrative_strategy": "Opening question, evidence-led development, and synthesis.",
        "must_cover": [instruction],
        "avoid": ["Writing narration from shot descriptions."],
    }


def _capacity_repair_projection(
    pack: SourceEvidencePack, context: Mapping[str, Any]
) -> dict[str, Any]:
    """Bound a capacity-repair request while retaining auditable real evidence."""

    required_ids: set[str] = set()
    current = context.get("current_plan")
    if isinstance(current, Mapping):
        for beat in current.get("beats", []):
            if not isinstance(beat, Mapping):
                continue
            for raw in beat.get("evidence_refs", []):
                value = str(raw)
                if value.startswith(pack.source_id + "::"):
                    required_ids.add(value)
    for beat in context.get("infeasible_beats", []):
        if not isinstance(beat, Mapping):
            continue
        for candidate in beat.get("accepted_evidence", []):
            if not isinstance(candidate, Mapping):
                continue
            value = str(candidate.get("qualified_shot_id") or "")
            if value.startswith(pack.source_id + "::"):
                required_ids.add(value)
    selected_segments: list[dict[str, Any]] = []
    seen_segments: set[str] = set()
    for value in pack.segments:
        qualified = str(value["qualified_id"])
        if qualified in required_ids:
            selected_segments.append(dict(value))
            seen_segments.add(qualified)
    for value in _bounded(pack.segments, 8):
        qualified = str(value["qualified_id"])
        if qualified not in seen_segments:
            selected_segments.append(dict(value))
            seen_segments.add(qualified)

    selected: list[dict[str, Any]] = []
    seen: set[str] = set()
    for value in pack.shots:
        qualified = str(value["qualified_id"])
        if qualified in required_ids:
            selected.append(dict(value))
            seen.add(qualified)
    for value in _bounded(pack.shots, 8):
        qualified = str(value["qualified_id"])
        if qualified not in seen:
            selected.append(dict(value))
            seen.add(qualified)
    return {
        "projection_version": EVIDENCE_CAPACITY_REQUEST_PROJECTION_VERSION,
        "source_id": pack.source_id,
        "display_name": pack.display_name,
        "duration": pack.duration,
        "segments": selected_segments,
        "shots": selected,
        "evidence_pack_fingerprint": pack.fingerprint,
    }


def _bounded(values: Sequence[Mapping[str, Any]], limit: int) -> tuple[Mapping[str, Any], ...]:
    if limit < 1:
        raise ValueError("bounded projection limit must be positive")
    if len(values) <= limit:
        return tuple(values)
    if limit == 1:
        return (values[len(values) // 2],)
    indexes = sorted({round(index * (len(values) - 1) / (limit - 1)) for index in range(limit)})
    return tuple(values[index] for index in indexes)


def _spoken_units(value: str, language: str) -> int:
    if language.casefold().startswith("zh"):
        return sum(character.isalnum() for character in value)
    return len(value.split())


def _fixture_script_parts(script: str, count: int) -> list[str]:
    if not script:
        return []
    parts = [value.strip() for value in script.replace("！", "。").replace("？", "。").split("。") if value.strip()]
    if len(parts) == count:
        return parts
    if count <= 1:
        return [script]
    width = max(1, math.ceil(len(script) / count))
    return [script[index * width:(index + 1) * width].strip() or f"Part {index + 1}" for index in range(count)]


def _wav_duration(path: Path) -> float:
    try:
        with wave.open(str(path), "rb") as stream:
            frame_rate = stream.getframerate()
            frame_count = stream.getnframes()
            if frame_rate <= 0 or frame_count <= 0:
                raise ValueError("WAV has no positive audio duration")
            return frame_count / frame_rate
    except (EOFError, wave.Error) as exc:
        raise ValueError(f"invalid WAV: {path}") from exc


def _wav_bytes_duration(audio: bytes) -> float:
    if len(audio) < 44 or audio[:4] != b"RIFF" or audio[8:12] != b"WAVE":
        raise ValueError("audio payload is not a RIFF/WAVE file")
    try:
        with wave.open(io.BytesIO(audio), "rb") as stream:
            frame_rate = stream.getframerate()
            frame_count = stream.getnframes()
            if frame_rate <= 0 or frame_count <= 0:
                raise ValueError("WAV has no positive audio duration")
            return frame_count / frame_rate
    except (EOFError, wave.Error) as exc:
        raise ValueError("invalid WAV audio payload") from exc


def provider_fingerprint(provider: AutonomousPlanningProvider | NarrationTTSProvider) -> str:
    return fingerprint(dict(provider.identity()))
