from __future__ import annotations

import hashlib
import json
import math
import os
import re
import threading
import time
import unicodedata
import uuid
from contextlib import contextmanager
from dataclasses import asdict, dataclass
from difflib import SequenceMatcher
from pathlib import Path
from typing import Any, Callable, Mapping, Protocol, Sequence, runtime_checkable

from jsonschema import Draft202012Validator
from PIL import Image

from auto_video.audio_intelligence.transcript_schema import Transcript
from auto_video.model_inference.call_budget import (
    CallBudgetExceeded,
    CallBudgetLedger,
    PlannedBudgetInfeasible,
)
from auto_video.model_inference.concurrency import (
    bounded_ordered_map as _bounded_ordered_map,
)
from auto_video.model_inference.model_failover import (
    MAX_SOL_MAX_CONCURRENT_REQUESTS,
)

from .narrative_schema import (
    ALLOWED_SUPPORT_REQUIREMENTS_BY_BEAT_TYPE,
    NarrativeBeat,
    NarrativeBeatDocument,
)
from .global_candidate_assignment import (
    GlobalCandidateAssignmentConfig,
    GlobalCandidateAssignmentError,
    solve_global_candidate_assignment,
)
from .source_aligned_baseline import (
    baseline_components_by_beat,
    build_source_aligned_baseline_options,
)


SEMANTIC_RETRIEVAL_SCHEMA_VERSION = "2.2.0"
SEMANTIC_RANKING_PROMPT_VERSION = (
    "semantic-candidate-listwise-v7-shot-aligned-context"
)
VISUAL_EVIDENCE_PROMPT_VERSION = (
    "semantic-candidate-visual-evidence-v8-shot-aligned-context"
)
SHOT_ROUTING_PROMPT_VERSION = (
    "semantic-global-shot-routing-v5-shot-aligned-context"
)
CHAPTER_RERANK_PROMPT_VERSION = (
    "semantic-chapter-listwise-rerank-v5-identity-critical-context"
)
MAX_SINGLETON_RERANK_TRANSPORT_FAILURES = 3
LEGACY_CHAPTER_VISUAL_PROMPT_VERSION = (
    "semantic-chapter-visual-evidence-v4-shot-aligned-context"
)
CHAPTER_VISUAL_PROMPT_VERSION = (
    "semantic-chapter-visual-evidence-v6-identity-critical-context"
)
CHAPTER_VISUAL_REPAIR_PROMPT_VERSION = (
    "semantic-chapter-visual-evidence-v6-identity-critical-context-repair"
)
VLM_EVIDENCE_SCHEMA_VERSION = "2.0.0"
SEMANTIC_RETRIEVAL_BACKEND = (
    "global-shot-routing-responses-v2.3-zero-route-coverage"
)
SEMANTIC_QUERY_CONTEXT_VERSION = (
    "semantic-query-context-v5-identity-critical-entities"
)
VISUAL_SUPPORT_CONTRACT_VERSION = (
    "tiered-visual-support-contract-v3-identity-critical-entities"
)

SUPPORT_MODES = frozenset(
    {
        "direct_evidence",
        "speaker_attribution",
        "contextual_illustration",
        "neutral_bridge",
        "unsupported",
        "contradictory",
    }
)
ALLOWED_SUPPORT_MODES_BY_REQUIREMENT = {
    "direct_evidence_required": frozenset({"direct_evidence"}),
    "speaker_attribution_preferred": frozenset(
        {"direct_evidence", "speaker_attribution", "contextual_illustration"}
    ),
    "contextual_support_allowed": frozenset(
        {"direct_evidence", "speaker_attribution", "contextual_illustration"}
    ),
    "neutral_bridge_allowed": frozenset(
        {
            "direct_evidence",
            "speaker_attribution",
            "contextual_illustration",
            "neutral_bridge",
        }
    ),
    "visual_support_optional": frozenset(
        {
            "direct_evidence",
            "speaker_attribution",
            "contextual_illustration",
            "neutral_bridge",
        }
    ),
}

RANKING_SYSTEM_PROMPT = (
    "You are the semantic candidate ranker in an auditable documentary editing pipeline. "
    "Rank only the supplied shot IDs. The current beat includes a beat type and a "
    "visual_support_requirement. Assign every ranked candidate one support_mode: "
    "direct_evidence visibly proves a concrete stated fact/action; speaker_attribution visibly "
    "shows the actual speaker, speech/quotation source, or clearly identified person being "
    "discussed; contextual_illustration is same-subject, identity-consistent, non-contradictory "
    "non-direct support that must never be labeled as proof. Treat the supplied support_contract "
    "as authoritative: direct_evidence_required permits only direct_evidence and its required "
    "entities/actions are hard visible requirements; contextual_support_allowed does not require "
    "each narrated or required action to appear, and its action list is context only. For that "
    "contextual tier, keep a candidate when the subject identity matches, it does not contradict "
    "the narration, and it has genuine narrative fit. An identity_critical_entity named by the "
    "support_contract is an exception at every tier: it must be visibly present in the candidate "
    "and generic same-place context is not sufficient. For contextual_support_allowed only, the "
    "candidate transcript is shot-aligned source ASR and may establish the person, place, event, "
    "or chapter identity of an otherwise generic visible scene. Treat that identity as contextual "
    "provenance, never as visible or direct proof. Shot-aligned ASR cannot override contradictory "
    "pixels or OCR, an explicitly different subject/location, unrelated imagery, or empty/vague "
    "speech; mere nearby chronology is not support. neutral_bridge "
    "preserves person/place/timeline continuity for a transition; unsupported has no legitimate "
    "support; contradictory conflicts with or materially misleads about the narration. A generic "
    "title card, funeral montage, or merely related person is not speaker attribution. Keep the "
    "existing narrative-fit, evidence, redundancy, and duration scoring standards. Return every "
    "supplied ID exactly once, either in ranked_candidates or rejected_candidates. Never invent, "
    "omit, or duplicate an ID. A candidate may be shorter than the beat because a "
    "deterministic global solver can combine one to three independently legal shots; score "
    "its individual duration contribution without rejecting it solely for not covering the "
    "full beat."
)

LEGACY_VISUAL_EVIDENCE_SYSTEM_PROMPT = (
    "You are the visual-evidence verifier in an auditable documentary editing pipeline. "
    "Inspect the supplied representative frames and independently assign the same support_mode "
    "taxonomy using visible pixels, OCR, supplied catalog facts, and the narrowly scoped "
    "shot-aligned transcript rule below. Do not trust the "
    "metadata ranker's keep decision. Treat the supplied support_contract as authoritative. "
    "For direct_evidence_required, only direct_evidence is legal and every hard required visible "
    "entity/action must be present. For contextual_support_allowed, required_actions are narration "
    "hints rather than an item-by-item visual checklist; a contextual_illustration is legal when "
    "the visible subject identity matches, the image is non-contradictory, and narrative fit is "
    "real, even if none of those narrated actions is visible. An identity_critical_entity named "
    "by the support_contract remains a hard visible requirement at every tier; reject a frame "
    "that shows only generic surrounding context or a lookalike. Contextual imagery remains "
    "non-direct and lower quality, never proof. For contextual_support_allowed only, the supplied "
    "candidate transcript is ASR aligned to the candidate interval and may establish the person, "
    "place, event, or source-chapter identity of a generic but genuinely relevant scene. It is "
    "contextual provenance, not visible evidence and not direct proof. Never use it to override "
    "contradictory pixels/OCR, an explicit different location or subject, unrelated imagery, or "
    "empty/vague speech; time proximity by itself remains insufficient. Testimony "
    "may use speaker_attribution only when the actual speaker, quotation source, speech setting, "
    "or clearly identified discussed person is visible. Abstract opinions/emotions/rhetorical "
    "beats may use contextual_illustration only when person, subject, and era are consistent and "
    "the image creates no false factual implication. Transitions may use neutral_bridge only with "
    "person, place, or timeline continuity. Generic topic association is unsupported; conflicting "
    "imagery is contradictory and must be rejected. Return every supplied shot ID exactly once. "
    "A short shot remains independently usable when its pixels provide a valid support mode; "
    "the deterministic global solver, not this verifier, enforces compound total duration. "
    "Your keep/reject decision is the primary editorial judgment of whether the visible image "
    "is sufficient for this beat. Keep honest same-subject contextual footage when it can "
    "illustrate the narration without pretending to prove it; reject generic, wrong-subject, "
    "unsupported, or misleading imagery. Numeric scores rank kept options and are not a demand "
    "for literal proof of every narrated clause."
)

VISUAL_EVIDENCE_SYSTEM_PROMPT = (
    LEGACY_VISUAL_EVIDENCE_SYSTEM_PROMPT
    + " Return support_mode as the only support relationship field. Do not return "
    "direct_visual_evidence or any equivalent boolean; all boolean quality gates are "
    "derived deterministically from support_mode by local policy code."
)

SHOT_ROUTING_SYSTEM_PROMPT = (
    "You route documentary shots to narrative beats before ranking. Each supplied shot is "
    "considered exactly once in this routing pass. Use only supplied ASR, OCR, people, event, "
    "scene, quality, and visual metadata. For each shot return at most the requested number of "
    "most relevant beat IDs, or mark it unrelated. This is a high-recall candidate-generation "
    "stage, not the final evidence verdict. Route a shot when it has a plausible direct, partial, "
    "or honest contextual relationship to a beat; downstream ranking and VLM gates will decide "
    "whether it is actually legal. Read each beat's visual_support_requirement and its "
    "machine-readable support_contract. In particular, "
    "for contextual_support_allowed, do not omit same-topic, same-stage interfaces or scenes "
    "merely because the pixels do not prove every narrated action; required_actions are context "
    "hints at this tier, not individual routing gates. Shot-aligned source ASR may establish "
    "contextual person/place/event identity for this tier when the pixels are compatible, but "
    "cannot override explicit visual/OCR contradictions or turn unrelated imagery into support. "
    "For direct_evidence_required, retain only "
    "plausible candidates for the hard visible entities/actions. For concrete actions, retain "
    "plausible same-action or partial-action variants for downstream verification instead of "
    "requiring every required entity and action at routing time. Routing only generates candidates: time "
    "proximity is not semantic proof and must not be used as a semantic ranking fallback. This "
    "does not prohibit the separate locally derived source_aligned_original baseline, which is "
    "not a model-routed semantic candidate. Never "
    "invent or omit a shot ID or return an unknown beat ID. Keep routing deterministic when "
    "evidence is tied by preferring the supplied beat order."
)

CHAPTER_RERANK_SYSTEM_PROMPT = (
    RANKING_SYSTEM_PROMPT
    + " Rank each supplied beat shortlist independently inside the batch. Return every supplied "
    "beat/shot pair exactly once and do not compare scores across unrelated beats."
)

LEGACY_CHAPTER_VISUAL_SYSTEM_PROMPT = (
    LEGACY_VISUAL_EVIDENCE_SYSTEM_PROMPT
    + " The batch can contain candidates for several beats. Judge every supplied beat/shot pair "
    "against its own beat context and return each pair exactly once."
)

CHAPTER_VISUAL_SYSTEM_PROMPT = (
    VISUAL_EVIDENCE_SYSTEM_PROMPT
    + " The batch can contain candidates for several beats. Judge every supplied beat/shot pair "
    "against its own beat context and return each pair exactly once."
)

CHAPTER_VISUAL_REPAIR_SYSTEM_PROMPT = (
    VISUAL_EVIDENCE_SYSTEM_PROMPT
    + " Repair exactly the one supplied beat/shot candidate. Return that candidate once, "
    "preserve its IDs, and do not discuss or invent any other candidate."
)


class SemanticRetrievalError(RuntimeError):
    """Production semantic retrieval failed; no alternate retriever is permitted."""


class SemanticRetrievalDomainError(ValueError):
    """A schema-valid model response violated candidate identity/domain constraints."""


@runtime_checkable
class StructuredJSONBackend(Protocol):
    name: str
    model_name: str
    api_mode: str
    audit_records: list[dict[str, Any]]

    def infer_json(
        self,
        *,
        task: str,
        system_prompt: str,
        user_payload: Mapping[str, Any],
        response_schema: Mapping[str, Any],
        images: Sequence[tuple[str, Path | str]] = (),
    ) -> dict[str, Any]:
        ...


@dataclass(frozen=True)
class SemanticCandidateRankerConfig:
    chunk_size: int = 40
    local_top_k: int = 10
    vlm_batch_size: int = 8
    final_pool_multiplier: int = 2
    domain_attempts: int = 2
    source_overlap_ratio: float = 0.20
    transcript_duplicate_ratio: float = 0.88
    minimum_quality_score: float = 0.05
    minimum_visual_confidence: float = 0.05
    # Sol owns the editorial keep/reject decision. These bounded local floors
    # provide a deterministic safety check; scores above them primarily rank
    # candidates rather than demanding literal proof of every narrated clause.
    minimum_vlm_evidence: float = 0.50
    minimum_narrative_fit: float = 0.30
    maximum_redundancy_risk: float = 0.90
    minimum_metadata_visual_evidence: float = 0.15
    sentence_boundary_tolerance_seconds: float = 0.40
    max_compound_shots: int = 3
    max_assignment_states: int = 250_000
    chapter_size: int = 8
    routes_per_shot: int = 3
    initial_shortlist_size: int = 12
    maximum_shortlist_size: int = 20
    source_anchor_limit: int = 6
    source_anchor_window_seconds: float = 8.0
    rerank_beats_per_call: int = 3
    vlm_top_k: int = 3
    chapter_vlm_batch_size: int = 12
    expansion_batch_size: int = 4
    max_expansion_rounds: int = 2
    semantic_call_limit: int = 250
    semantic_normal_call_limit: int = 180
    retry_reserve_ratio: float = 0.20
    # Execution-only bound. It is intentionally excluded from semantic/cache
    # identity: changing the number of simultaneous Sol HTTP requests cannot
    # change the meaning or deterministic ordering of a request/result.
    max_concurrent_requests: int = 4

    def validate(self) -> None:
        if self.chunk_size < 2:
            raise ValueError("semantic ranking chunk_size must be at least 2")
        if min(
            self.local_top_k,
            self.vlm_batch_size,
            self.final_pool_multiplier,
            self.domain_attempts,
        ) <= 0:
            raise ValueError("semantic ranking batch and retry settings must be positive")
        for name in (
            "source_overlap_ratio",
            "transcript_duplicate_ratio",
            "minimum_quality_score",
            "minimum_visual_confidence",
            "minimum_vlm_evidence",
            "minimum_narrative_fit",
            "maximum_redundancy_risk",
            "minimum_metadata_visual_evidence",
        ):
            value = float(getattr(self, name))
            if not 0.0 <= value <= 1.0:
                raise ValueError(f"semantic ranking {name} must be in [0, 1]")
        if self.sentence_boundary_tolerance_seconds < 0:
            raise ValueError("sentence boundary tolerance must not be negative")
        if not 5 <= self.chapter_size <= 12:
            raise ValueError("semantic routing chapter_size must be in [5, 12]")
        if not 1 <= self.routes_per_shot <= 6:
            raise ValueError("semantic routes_per_shot must be in [1, 6]")
        if not 12 <= self.initial_shortlist_size <= 20:
            raise ValueError("semantic initial shortlist size must be in [12, 20]")
        if not self.initial_shortlist_size <= self.maximum_shortlist_size <= 20:
            raise ValueError("semantic maximum shortlist size must be in [initial, 20]")
        if self.source_anchor_limit <= 0 or self.source_anchor_limit > self.initial_shortlist_size:
            raise ValueError("semantic source anchor limit must fit inside initial shortlist")
        if self.source_anchor_window_seconds < 0:
            raise ValueError("semantic source anchor window must not be negative")
        if min(
            self.rerank_beats_per_call,
            self.vlm_top_k,
            self.chapter_vlm_batch_size,
            self.expansion_batch_size,
            self.semantic_call_limit,
            self.semantic_normal_call_limit,
        ) <= 0:
            raise ValueError("semantic routing batch and budget values must be positive")
        if not 0.0 <= self.retry_reserve_ratio <= 1.0:
            raise ValueError("semantic retry reserve ratio must be in [0, 1]")
        if self.max_expansion_rounds < 0:
            raise ValueError("semantic max expansion rounds must not be negative")
        if not (
            1
            <= self.max_concurrent_requests
            <= MAX_SOL_MAX_CONCURRENT_REQUESTS
        ):
            raise ValueError(
                "semantic max_concurrent_requests must be in "
                f"[1, {MAX_SOL_MAX_CONCURRENT_REQUESTS}]"
            )
        GlobalCandidateAssignmentConfig(
            max_compound_shots=self.max_compound_shots,
            max_search_states=self.max_assignment_states,
        ).validate()


class SemanticRetrievalCache:
    """Secret-free, content-addressed cache for validated structured responses."""

    def __init__(self, root: Path | str) -> None:
        self.root = Path(root).expanduser().resolve()

    def load(self, namespace: str, key: str) -> dict[str, Any] | None:
        path = self._path(namespace, key)
        if not path.is_file():
            return None
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            return None
        if not isinstance(payload, dict) or payload.get("input_sha256") != key:
            return None
        output = payload.get("output")
        return dict(output) if isinstance(output, Mapping) else None

    def store(
        self,
        namespace: str,
        key: str,
        output: Mapping[str, Any],
        *,
        provider_identity: Mapping[str, Any],
        prompt_version: str,
    ) -> Path:
        path = self._path(namespace, key)
        path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "schema_version": SEMANTIC_RETRIEVAL_SCHEMA_VERSION,
            "input_sha256": key,
            "provider_identity": _json_clone(provider_identity),
            "prompt_version": prompt_version,
            "output": _json_clone(output),
        }
        temporary = path.with_name(
            f".{path.name}.{os.getpid()}.{uuid.uuid4().hex}.tmp"
        )
        try:
            temporary.write_text(
                json.dumps(payload, ensure_ascii=False, sort_keys=True, indent=2)
                + "\n",
                encoding="utf-8",
                newline="\n",
            )
            os.replace(temporary, path)
        finally:
            temporary.unlink(missing_ok=True)
        return path

    def _path(self, namespace: str, key: str) -> Path:
        safe = re.sub(r"[^a-z0-9_.-]+", "_", namespace.casefold())
        return self.root / safe / key[:2] / f"{key}.json"


def ranking_response_schema() -> dict[str, Any]:
    score = {"type": "number", "minimum": 0.0, "maximum": 1.0}
    return {
        "$schema": "https://json-schema.org/draft/2020-12/schema",
        "type": "object",
        "additionalProperties": False,
        "required": ["query_id", "ranked_candidates", "rejected_candidates"],
        "properties": {
            "query_id": {"type": "string", "minLength": 1},
            "ranked_candidates": {
                "type": "array",
                "items": {
                    "type": "object",
                    "additionalProperties": False,
                    "required": [
                        "shot_id",
                        "semantic_relevance",
                        "visual_evidence",
                        "narrative_fit",
                        "redundancy_risk",
                        "duration_fit",
                        "support_mode",
                        "support_explanation",
                        "decision",
                        "evidence",
                    ],
                    "properties": {
                        "shot_id": {"type": "string", "minLength": 1},
                        "semantic_relevance": score,
                        "visual_evidence": score,
                        "narrative_fit": score,
                        "redundancy_risk": score,
                        "duration_fit": score,
                        "support_mode": {"enum": sorted(SUPPORT_MODES)},
                        "support_explanation": {"type": "string", "minLength": 1},
                        "decision": {"enum": ["keep", "reject"]},
                        "evidence": {
                            "type": "array",
                            "items": {"type": "string", "minLength": 1},
                            "minItems": 1,
                        },
                    },
                },
            },
            "rejected_candidates": {
                "type": "array",
                "items": {
                    "type": "object",
                    "additionalProperties": False,
                    "required": ["shot_id", "reason"],
                    "properties": {
                        "shot_id": {"type": "string", "minLength": 1},
                        "reason": {"type": "string", "minLength": 1},
                    },
                },
            },
        },
    }


def visual_evidence_response_schema() -> dict[str, Any]:
    return {
        "$schema": "https://json-schema.org/draft/2020-12/schema",
        "type": "object",
        "additionalProperties": False,
        "required": ["query_id", "candidates"],
        "properties": {
            "query_id": {"type": "string", "minLength": 1},
            "candidates": {
                "type": "array",
                "items": {
                    "type": "object",
                    "additionalProperties": False,
                    "required": [
                        "shot_id",
                        "visual_evidence",
                        "support_mode",
                        "support_explanation",
                        "decision",
                        "evidence",
                    ],
                    "properties": {
                        "shot_id": {"type": "string", "minLength": 1},
                        "visual_evidence": {
                            "type": "number",
                            "minimum": 0.0,
                            "maximum": 1.0,
                        },
                        "support_mode": {"enum": sorted(SUPPORT_MODES)},
                        "support_explanation": {"type": "string", "minLength": 1},
                        "decision": {"enum": ["keep", "reject"]},
                        "evidence": {
                            "type": "array",
                            "items": {"type": "string", "minLength": 1},
                            "minItems": 1,
                        },
                    },
                },
            },
        },
    }


def shot_routing_response_schema() -> dict[str, Any]:
    return {
        "$schema": "https://json-schema.org/draft/2020-12/schema",
        "type": "object",
        "additionalProperties": False,
        "required": ["routing_id", "shots"],
        "properties": {
            "routing_id": {"type": "string", "minLength": 1},
            "shots": {
                "type": "array",
                "items": {
                    "type": "object",
                    "additionalProperties": False,
                    "required": ["shot_id", "unrelated", "routes"],
                    "properties": {
                        "shot_id": {"type": "string", "minLength": 1},
                        "unrelated": {"type": "boolean"},
                        "routes": {
                            "type": "array",
                            "items": {
                                "type": "object",
                                "additionalProperties": False,
                                "required": ["beat_id", "routing_score", "reason"],
                                "properties": {
                                    "beat_id": {"type": "string", "minLength": 1},
                                    "routing_score": {
                                        "type": "number",
                                        "minimum": 0.0,
                                        "maximum": 1.0,
                                    },
                                    "reason": {"type": "string", "minLength": 1},
                                },
                            },
                        },
                    },
                },
            },
        },
    }


def chapter_rerank_response_schema() -> dict[str, Any]:
    ranking = ranking_response_schema()
    return {
        "$schema": "https://json-schema.org/draft/2020-12/schema",
        "type": "object",
        "additionalProperties": False,
        "required": ["batch_id", "beats"],
        "properties": {
            "batch_id": {"type": "string", "minLength": 1},
            "beats": {
                "type": "array",
                "items": {
                    "type": "object",
                    "additionalProperties": False,
                    "required": ["beat_id", "ranked_candidates", "rejected_candidates"],
                    "properties": {
                        "beat_id": {"type": "string", "minLength": 1},
                        "ranked_candidates": _json_clone(
                            ranking["properties"]["ranked_candidates"]
                        ),
                        "rejected_candidates": _json_clone(
                            ranking["properties"]["rejected_candidates"]
                        ),
                    },
                },
            },
        },
    }


def chapter_visual_response_schema() -> dict[str, Any]:
    visual = visual_evidence_response_schema()
    item = _json_clone(visual["properties"]["candidates"]["items"])
    item["required"] = ["beat_id", *item["required"]]
    item["properties"] = {
        "beat_id": {"type": "string", "minLength": 1},
        **item["properties"],
    }
    return {
        "$schema": "https://json-schema.org/draft/2020-12/schema",
        "type": "object",
        "additionalProperties": False,
        "required": ["batch_id", "candidates"],
        "properties": {
            "batch_id": {"type": "string", "minLength": 1},
            "candidates": {"type": "array", "items": item},
        },
    }


def visual_candidate_response_schema() -> dict[str, Any]:
    """Canonical item schema used by candidate-level VLM caching and repair."""
    visual = visual_evidence_response_schema()
    item = _json_clone(visual["properties"]["candidates"]["items"])
    item["required"] = ["beat_id", *item["required"]]
    item["properties"] = {
        "beat_id": {"type": "string", "minLength": 1},
        **item["properties"],
    }
    return {
        "$schema": "https://json-schema.org/draft/2020-12/schema",
        "type": "object",
        "additionalProperties": False,
        "required": ["candidate"],
        "properties": {"candidate": item},
    }


def legacy_chapter_visual_response_schema() -> dict[str, Any]:
    """Exact v1 visual schema, retained only for conservative cache migration."""
    schema = chapter_visual_response_schema()
    item = schema["properties"]["candidates"]["items"]
    item["required"] = [
        *item["required"][:3],
        "direct_visual_evidence",
        *item["required"][3:],
    ]
    item["properties"]["direct_visual_evidence"] = {"type": "boolean"}
    return schema


def semantic_chapter_sizes(
    beat_count: int, config: SemanticCandidateRankerConfig | None = None
) -> list[int]:
    cfg = config or SemanticCandidateRankerConfig()
    cfg.validate()
    if beat_count <= 0:
        raise ValueError("semantic budget planning requires positive beat_count")
    return [
        min(cfg.chapter_size, beat_count - offset)
        for offset in range(0, beat_count, cfg.chapter_size)
    ]


def estimate_semantic_call_budget(
    *,
    shot_count: int,
    beat_count: int,
    config: SemanticCandidateRankerConfig | None = None,
    total_run_limit: int = 800,
) -> dict[str, Any]:
    cfg = config or SemanticCandidateRankerConfig()
    cfg.validate()
    if shot_count <= 0 or beat_count <= 0:
        raise ValueError("semantic budget planning requires positive shot and beat counts")
    chapter_sizes = semantic_chapter_sizes(beat_count, cfg)
    routing_calls = math.ceil(shot_count / cfg.chunk_size)
    # The initial global pass remains mandatory.  A single focused pass over the
    # same analyzed shots is permitted only when otherwise-eligible beats receive
    # zero routes.  Reserve that bounded pass in the worst-case budget so the
    # recovery cannot silently overrun the semantic ledger.
    zero_route_recovery_calls_worst = routing_calls
    rerank_calls = sum(
        math.ceil(size / cfg.rerank_beats_per_call) for size in chapter_sizes
    )
    vlm_calls = sum(
        math.ceil(size * cfg.vlm_top_k / cfg.chapter_vlm_batch_size)
        for size in chapter_sizes
    )
    initial = routing_calls + rerank_calls + vlm_calls
    normal_affected_chapters = max(1, math.ceil(len(chapter_sizes) * 0.25))
    normal_sizes = chapter_sizes[:normal_affected_chapters]
    normal_expansion = sum(
        math.ceil(size / cfg.rerank_beats_per_call)
        + math.ceil(size * cfg.vlm_top_k / cfg.chapter_vlm_batch_size)
        for size in normal_sizes
    )
    expansion_per_round = rerank_calls + vlm_calls
    planned_worst = (
        initial
        + zero_route_recovery_calls_worst
        + cfg.max_expansion_rounds * expansion_per_round
    )
    retry_reserve = math.ceil(planned_worst * cfg.retry_reserve_ratio)
    worst = planned_worst + retry_reserve
    normal = initial + (normal_expansion if cfg.max_expansion_rounds else 0)
    feasible = (
        normal <= cfg.semantic_normal_call_limit
        and worst <= cfg.semantic_call_limit
        and worst < total_run_limit
    )
    return {
        "schema_version": "1.1.0-zero-route-coverage-budget",
        "algorithm": SEMANTIC_RETRIEVAL_BACKEND,
        "production_scalability_bug": {
            "old_complexity": "beat_count * ceil(shot_count / chunk_size)",
            "old_local_ranking_calls": beat_count * routing_calls,
            "fixed_complexity": (
                "at most 2 * ceil(shot_count / chunk_size) + "
                "chapter-batched rerank/VLM"
            ),
            "shot_chunks_routed_once": True,
            "shot_chunks_routed_once_per_pass": True,
            "maximum_routing_passes": 2,
        },
        "inputs": {
            "shot_count": shot_count,
            "beat_count": beat_count,
            "chapter_count": len(chapter_sizes),
            "chapter_sizes": chapter_sizes,
            "chunk_size": cfg.chunk_size,
            "shot_chunk_count": routing_calls,
            "initial_shortlist_size": cfg.initial_shortlist_size,
            "maximum_shortlist_size": cfg.maximum_shortlist_size,
            "vlm_top_k": cfg.vlm_top_k,
            "maximum_expansion_rounds": cfg.max_expansion_rounds,
        },
        "calls": {
            "minimum": initial,
            "normal_expected": normal,
            "worst_case": worst,
            "retry_reserve": retry_reserve,
            "planned_without_retry_reserve": planned_worst,
            "stages": {
                "global_shot_routing": {
                    "minimum": routing_calls,
                    "normal": routing_calls,
                    "worst": routing_calls,
                },
                "zero_route_coverage_recovery": {
                    "minimum": 0,
                    "normal": 0,
                    "worst": zero_route_recovery_calls_worst,
                    "bounded_pass_limit": 1,
                    "gate_relaxation": False,
                },
                "initial_chapter_reranking": {
                    "minimum": rerank_calls,
                    "normal": rerank_calls,
                    "worst": rerank_calls,
                },
                "initial_vlm_verification": {
                    "minimum": vlm_calls,
                    "normal": vlm_calls,
                    "worst": vlm_calls,
                },
                "demand_driven_expansion": {
                    "minimum": 0,
                    "normal": normal_expansion if cfg.max_expansion_rounds else 0,
                    "worst": cfg.max_expansion_rounds * expansion_per_round,
                },
                "retry_reserve": {"minimum": 0, "normal": 0, "worst": retry_reserve},
            },
        },
        "limits": {
            "semantic_normal": cfg.semantic_normal_call_limit,
            "semantic_absolute": cfg.semantic_call_limit,
            "whole_run_absolute": total_run_limit,
            "whole_run_nonsemantic_reserve_after_semantic_worst": (
                total_run_limit - worst
            ),
        },
        "assumptions": [
            "each shot chunk is routed exactly once per routing pass",
            "zero-route coverage recovery performs at most one additional focused pass",
            "reranking batches at most the configured number of beats within a chapter",
            "VLM reads only reranked Top-k beat/shot pairs",
            "expansion reranks and verifies only affected chapters",
            "transport/schema retries consume the explicit retry reserve and runtime ledger",
        ],
        "feasible": feasible,
        "stop_reason": None if feasible else "planned_budget_infeasible",
    }


def _structured_logical_input(
    *,
    task: str,
    prompt_version: str,
    system_prompt: str,
    user_payload: Mapping[str, Any],
    response_schema: Mapping[str, Any],
    candidate_ids: Sequence[str],
    image_identity: Sequence[Mapping[str, Any]],
    provider: Mapping[str, Any],
) -> dict[str, Any]:
    return {
        "task": task,
        "prompt_version": prompt_version,
        "system_prompt": system_prompt,
        "user_payload": _json_clone(user_payload),
        "response_schema": _json_clone(response_schema),
        "candidate_ids": list(candidate_ids),
        "images": [_json_clone(row) for row in image_identity],
        "provider_identity": _json_clone(provider),
    }


@contextmanager
def _capture_backend_audits(backend: StructuredJSONBackend) -> Any:
    """Capture audit rows belonging to exactly one logical backend call."""

    capture = getattr(backend, "capture_audit_records", None)
    if callable(capture):
        with capture() as rows:
            yield rows
        return
    rows: list[dict[str, Any]] = []
    before = len(getattr(backend, "audit_records", []))
    try:
        yield rows
    finally:
        rows.extend(
            dict(row)
            for row in list(getattr(backend, "audit_records", []))[before:]
            if isinstance(row, Mapping)
        )


class _CachedStructuredInvoker:
    def __init__(
        self,
        cache: SemanticRetrievalCache,
        *,
        domain_attempts: int,
        audit_records: list[dict[str, Any]],
        call_budget: CallBudgetLedger | None = None,
        checkpoint: Callable[[], None] | None = None,
    ) -> None:
        self.cache = cache
        self.domain_attempts = domain_attempts
        self.audit_records = audit_records
        self.call_budget = call_budget
        self.checkpoint = checkpoint
        self.cache_hits = 0
        self.cache_misses = 0
        self._lock = threading.RLock()

    def metrics(self) -> tuple[int, int]:
        with self._lock:
            return self.cache_hits, self.cache_misses

    def _add_cache_hit_and_audit(self, row: Mapping[str, Any]) -> None:
        with self._lock:
            self.cache_hits += 1
            self.audit_records.append(dict(row))

    def _add_cache_miss(self) -> None:
        with self._lock:
            self.cache_misses += 1

    def _add_audit(self, row: Mapping[str, Any]) -> None:
        with self._lock:
            self.audit_records.append(dict(row))

    def invoke(
        self,
        *,
        backend: StructuredJSONBackend,
        namespace: str,
        task: str,
        prompt_version: str,
        system_prompt: str,
        user_payload: Mapping[str, Any],
        response_schema: Mapping[str, Any],
        candidate_ids: Sequence[str],
        domain_validator: Callable[[Mapping[str, Any]], None],
        images: Sequence[tuple[str, Path | str]] = (),
        domain_attempt_limit: int | None = None,
        cache_result: bool = True,
    ) -> dict[str, Any]:
        provider = backend_identity(backend)
        image_identity = [_image_identity(label, path) for label, path in images]
        logical_input = _structured_logical_input(
            task=task,
            prompt_version=prompt_version,
            system_prompt=system_prompt,
            user_payload=user_payload,
            response_schema=response_schema,
            candidate_ids=candidate_ids,
            image_identity=image_identity,
            provider=provider,
        )
        input_hash = _sha256_json(logical_input)
        schema_hash = _sha256_json(response_schema)
        cached = self.cache.load(namespace, input_hash) if cache_result else None
        if cached is not None:
            try:
                Draft202012Validator(dict(response_schema)).validate(cached)
                domain_validator(cached)
            except Exception as exc:
                raise SemanticRetrievalError(
                    f"validated semantic cache is corrupt for {task}: {type(exc).__name__}: {exc}"
                ) from exc
            self._add_cache_hit_and_audit(
                _call_audit(
                    task=task,
                    prompt_version=prompt_version,
                    input_hash=input_hash,
                    schema_hash=schema_hash,
                    candidate_ids=candidate_ids,
                    provider=provider,
                    cache_hit=True,
                    backend_audits=(),
                )
            )
            if self.checkpoint is not None:
                self.checkpoint()
            return cached
        self._add_cache_miss()
        return self._invoke_uncached(
            backend=backend,
            namespace=namespace,
            task=task,
            prompt_version=prompt_version,
            system_prompt=system_prompt,
            user_payload=user_payload,
            response_schema=response_schema,
            candidate_ids=candidate_ids,
            domain_validator=domain_validator,
            images=images,
            provider=provider,
            input_hash=input_hash,
            schema_hash=schema_hash,
            domain_attempt_limit=domain_attempt_limit,
            cache_result=cache_result,
        )

    def _invoke_uncached(
        self,
        *,
        backend: StructuredJSONBackend,
        namespace: str,
        task: str,
        prompt_version: str,
        system_prompt: str,
        user_payload: Mapping[str, Any],
        response_schema: Mapping[str, Any],
        candidate_ids: Sequence[str],
        domain_validator: Callable[[Mapping[str, Any]], None],
        images: Sequence[tuple[str, Path | str]],
        provider: Mapping[str, Any],
        input_hash: str,
        schema_hash: str,
        domain_attempt_limit: int | None,
        cache_result: bool,
    ) -> dict[str, Any]:
        payload = dict(user_payload)
        collected_audits: list[dict[str, Any]] = []
        four_attempt_policy = bool(
            getattr(backend, "semantic_retrieval_four_attempts", False)
        )
        attempts = (
            1 if four_attempt_policy
            else self.domain_attempts
            if domain_attempt_limit is None
            else int(domain_attempt_limit)
        )
        if attempts <= 0:
            raise ValueError("domain_attempt_limit must be positive")
        for domain_attempt in range(1, attempts + 1):
            backend_rows: list[dict[str, Any]] = []
            try:
                if (
                    self.call_budget is not None
                    and not bool(getattr(backend, "request_attempt_guarded", False))
                ):
                    self.call_budget.reserve(task)
                with _capture_backend_audits(backend) as backend_rows:
                    backend_kwargs = {
                        "task": task,
                        "system_prompt": system_prompt,
                        "user_payload": payload,
                        "response_schema": response_schema,
                        "images": images,
                    }
                    if four_attempt_policy:
                        backend_kwargs["domain_validator"] = domain_validator
                    result = backend.infer_json(**backend_kwargs)
            except CallBudgetExceeded:
                if self.checkpoint is not None:
                    self.checkpoint()
                raise
            except Exception as exc:
                collected_audits.extend(dict(row) for row in backend_rows)
                self._add_audit(
                    _call_audit(
                        task=task,
                        prompt_version=prompt_version,
                        input_hash=input_hash,
                        schema_hash=schema_hash,
                        candidate_ids=candidate_ids,
                        provider=provider,
                        cache_hit=False,
                        backend_audits=collected_audits,
                        success=False,
                        domain_attempt=domain_attempt,
                        error=_safe_error(exc),
                    )
                )
                if self.checkpoint is not None:
                    self.checkpoint()
                raise SemanticRetrievalError(
                    f"{task} Responses backend failed; no legacy retrieval fallback is "
                    f"permitted: {type(exc).__name__}: {exc}"
                ) from exc
            collected_audits.extend(dict(row) for row in backend_rows)
            try:
                Draft202012Validator(dict(response_schema)).validate(result)
                domain_validator(result)
            except Exception as exc:
                retry = domain_attempt < attempts
                _mark_domain_failure(
                    backend,
                    task=task,
                    domain_attempt=domain_attempt,
                    retry=retry,
                    error=_safe_error(exc),
                    captured_audits=backend_rows,
                )
                if backend_rows:
                    collected_audits[-len(backend_rows) :] = [
                        dict(row) for row in backend_rows
                    ]
                if retry:
                    payload = {
                        **dict(user_payload),
                        "previous_domain_validation_error": _safe_error(exc),
                        "domain_retry_instruction": (
                            "Regenerate the complete object. Preserve query_id and return "
                            "every supplied candidate ID exactly once, with no unknown or "
                            "duplicate IDs and only legal finite scores."
                        ),
                    }
                    continue
                self._add_audit(
                    _call_audit(
                        task=task,
                        prompt_version=prompt_version,
                        input_hash=input_hash,
                        schema_hash=schema_hash,
                        candidate_ids=candidate_ids,
                        provider=provider,
                        cache_hit=False,
                        backend_audits=collected_audits,
                        success=False,
                        domain_attempt=domain_attempt,
                        error=_safe_error(exc),
                    )
                )
                if self.checkpoint is not None:
                    self.checkpoint()
                raise SemanticRetrievalDomainError(
                    f"{task} output failed strict schema/domain validation after "
                    f"{domain_attempt} attempt(s): {type(exc).__name__}: {exc}"
                ) from exc
            if cache_result:
                self.cache.store(
                    namespace,
                    input_hash,
                    result,
                    provider_identity=provider,
                    prompt_version=prompt_version,
                )
            self._add_audit(
                _call_audit(
                    task=task,
                    prompt_version=prompt_version,
                    input_hash=input_hash,
                    schema_hash=schema_hash,
                    candidate_ids=candidate_ids,
                    provider=provider,
                    cache_hit=False,
                    backend_audits=collected_audits,
                    domain_attempt=domain_attempt,
                )
            )
            if self.checkpoint is not None:
                self.checkpoint()
            return dict(result)
        raise AssertionError("unreachable semantic domain retry state")


def _call_audit(
    *,
    task: str,
    prompt_version: str,
    input_hash: str,
    schema_hash: str,
    candidate_ids: Sequence[str],
    provider: Mapping[str, Any],
    cache_hit: bool,
    backend_audits: Sequence[Mapping[str, Any]],
    success: bool = True,
    domain_attempt: int = 0,
    error: str | None = None,
) -> dict[str, Any]:
    usage = [
        dict(row.get("usage") or {})
        for row in backend_audits
        if isinstance(row.get("usage"), Mapping)
    ]
    row: dict[str, Any] = {
        "schema_version": SEMANTIC_RETRIEVAL_SCHEMA_VERSION,
        "task": task,
        "prompt_version": prompt_version,
        "request_sha256": input_hash,
        "output_schema": {
            "name": task,
            "draft": "2020-12",
            "sha256": schema_hash,
        },
        "candidate_ids": list(candidate_ids),
        "provider_identity": _json_clone(provider),
        "cache_hit": cache_hit,
        "success": success,
        "domain_attempt": domain_attempt,
        "backend_attempt_count": len(backend_audits),
        "retry_count": sum(bool(item.get("retry")) for item in backend_audits),
        "usage": usage,
    }
    if error:
        row["error"] = error
    return row


def _mark_domain_failure(
    backend: StructuredJSONBackend,
    *,
    task: str,
    domain_attempt: int,
    retry: bool,
    error: str,
    captured_audits: Sequence[Mapping[str, Any]] = (),
) -> None:
    audit = captured_audits[-1] if captured_audits else None
    if audit is None:
        records = getattr(backend, "audit_records", None)
        if not isinstance(records, list) or not records:
            return
        audit = records[-1]
    if isinstance(audit, dict) and audit.get("task") == task:
        audit.update(
            {
                "success": False,
                "transport_success": True,
                "schema_validation_success": True,
                "failure_kind": "domain_validation",
                "domain_attempt": domain_attempt,
                "retry": retry,
                "error": error,
            }
        )


class SemanticCandidateRanker:
    """Hierarchical listwise LLM ranking followed by real-frame VLM verification."""

    name = SEMANTIC_RETRIEVAL_BACKEND

    def __init__(
        self,
        *,
        llm_backend: StructuredJSONBackend,
        vlm_backend: StructuredJSONBackend,
        routing_backend: StructuredJSONBackend | None = None,
        cache_dir: Path | str,
        config: SemanticCandidateRankerConfig | None = None,
        semantic_calls_already_used: int = 0,
        prior_semantic_usage: Mapping[str, Any] | None = None,
        semantic_budget_epoch_fingerprint: str | None = None,
        runtime_semantic_call_limit: int | None = None,
        audit_output_dir: Path | str | None = None,
    ) -> None:
        self.llm_backend = llm_backend
        self.vlm_backend = vlm_backend
        self.routing_backend = routing_backend or llm_backend
        self.cache_dir = Path(cache_dir).expanduser().resolve()
        self.artifact_root = (
            Path(audit_output_dir).expanduser().resolve()
            if audit_output_dir is not None
            else self.cache_dir.parent
        )
        self.artifact_root.mkdir(parents=True, exist_ok=True)
        self.config = config or SemanticCandidateRankerConfig()
        self.config.validate()
        runtime_limit = (
            self.config.semantic_call_limit
            if runtime_semantic_call_limit is None
            else runtime_semantic_call_limit
        )
        if (isinstance(runtime_limit, bool) or not isinstance(runtime_limit, int)
                or runtime_limit < self.config.semantic_call_limit):
            raise ValueError('runtime semantic call limit must cover the planned semantic budget')
        # A larger cumulative recovery allowance changes execution accounting,
        # not ranking semantics, cache identity or the single-workload estimate.
        self.runtime_semantic_call_limit = runtime_limit
        self.audit_records: list[dict[str, Any]] = []
        self.candidate_validation_audit: list[dict[str, Any]] = []
        self.validation_failed_pairs: set[str] = set()
        self.singleton_rerank_transport_failures: dict[str, int] = {}
        self.last_assignment_diagnostics: dict[str, Any] | None = None
        self._checkpoint_lock = threading.RLock()
        prior_calls = int(semantic_calls_already_used)
        if prior_calls < 0 or prior_calls > runtime_limit:
            raise ValueError("prior semantic call count is outside the active budget")
        prior_usage = dict(prior_semantic_usage or {})
        self.prior_semantic_usage = {
            "input_tokens": int(prior_usage.get("input_tokens") or 0),
            "output_tokens": int(prior_usage.get("output_tokens") or 0),
        }
        if min(self.prior_semantic_usage.values()) < 0:
            raise ValueError("prior semantic token usage must not be negative")
        if semantic_budget_epoch_fingerprint is not None and (
            not isinstance(semantic_budget_epoch_fingerprint, str)
            or not semantic_budget_epoch_fingerprint.strip()
        ):
            raise ValueError("semantic budget epoch fingerprint must be nonempty")
        self.semantic_budget_epoch_fingerprint = semantic_budget_epoch_fingerprint
        self.semantic_calls_already_used = prior_calls
        self.call_budget = CallBudgetLedger(
            limit=runtime_limit,
            scope="semantic_retrieval",
            used=prior_calls,
        )
        registered_backend_ids: set[int] = set()
        for backend in (
            self.routing_backend,
            self.llm_backend,
            self.vlm_backend,
        ):
            if id(backend) in registered_backend_ids:
                continue
            registered_backend_ids.add(id(backend))
            register = getattr(backend, "register_request_hooks", None)
            if callable(register):
                register(
                    request_guard=self.call_budget.reserve,
                    audit_callback=self._write_usage_checkpoint,
                )
        self._invoker = _CachedStructuredInvoker(
            SemanticRetrievalCache(self.cache_dir),
            domain_attempts=self.config.domain_attempts,
            audit_records=self.audit_records,
            call_budget=self.call_budget,
            checkpoint=self._write_usage_checkpoint,
        )

    @property
    def cache_hits(self) -> int:
        return self._invoker.metrics()[0]

    @property
    def cache_misses(self) -> int:
        return self._invoker.metrics()[1]

    def identity(self) -> dict[str, Any]:
        semantic_config = asdict(self.config)
        semantic_config.pop("max_concurrent_requests", None)
        identity = {
            "name": self.name,
            "schema_version": SEMANTIC_RETRIEVAL_SCHEMA_VERSION,
            "ranking_prompt_version": SEMANTIC_RANKING_PROMPT_VERSION,
            "visual_prompt_version": VISUAL_EVIDENCE_PROMPT_VERSION,
            "routing_prompt_version": SHOT_ROUTING_PROMPT_VERSION,
            "chapter_rerank_prompt_version": CHAPTER_RERANK_PROMPT_VERSION,
            "chapter_visual_prompt_version": CHAPTER_VISUAL_PROMPT_VERSION,
            "config": semantic_config,
            "llm": backend_identity(self.llm_backend),
            "vlm": backend_identity(self.vlm_backend),
        }
        if self.routing_backend is not self.llm_backend:
            identity["routing_llm"] = backend_identity(self.routing_backend)
        return identity

    def _write_usage_checkpoint(self) -> None:
        with self._checkpoint_lock:
            calls: list[dict[str, Any]] = []
            recorded_backend_ids: set[int] = set()
            for backend in (
                self.routing_backend,
                self.llm_backend,
                self.vlm_backend,
            ):
                if id(backend) in recorded_backend_ids:
                    continue
                recorded_backend_ids.add(id(backend))
                calls.extend(
                    dict(row)
                    for row in getattr(backend, "audit_records", [])
                    if isinstance(row, Mapping)
                )
            input_tokens = self.prior_semantic_usage["input_tokens"]
            output_tokens = self.prior_semantic_usage["output_tokens"]
            for row in calls:
                usage = row.get("usage") if isinstance(row.get("usage"), Mapping) else {}
                input_tokens += int(usage.get("input_tokens") or 0)
                output_tokens += int(usage.get("output_tokens") or 0)
            _write_json_atomic(
                self.artifact_root / "semantic_usage_incremental.json",
                {
                "schema_version": "1.0.0",
                "algorithm": self.name,
                "budget_epoch_fingerprint": self.semantic_budget_epoch_fingerprint,
                "budget": self.call_budget.snapshot(),
                "prior_backend_attempts": self.semantic_calls_already_used,
                "current_backend_attempts_recorded": len(calls),
                "backend_attempts_recorded": self.semantic_calls_already_used + len(calls),
                "successful_attempts_current_attempt": sum(
                    bool(row.get("success")) for row in calls
                ),
                "successful_attempts": sum(bool(row.get("success")) for row in calls),
                "usage": {
                    "input_tokens": input_tokens,
                    "output_tokens": output_tokens,
                    "total_tokens": input_tokens + output_tokens,
                },
                "cache": {"hits": self.cache_hits, "misses": self.cache_misses},
                },
            )

    def rank_query(
        self,
        *,
        query_id: str,
        query_context: Mapping[str, Any],
        candidates: Sequence[Mapping[str, Any]],
        top_k: int,
        allow_empty: bool = False,
    ) -> dict[str, Any]:
        query_id = str(query_id).strip()
        if not query_id or top_k <= 0:
            raise ValueError("semantic query_id and top_k are required")
        rows = [dict(row) for row in candidates]
        candidate_ids = [_candidate_id(row) for row in rows]
        if not rows:
            if allow_empty:
                return _empty_rank_result("single_listwise", 0)
            raise SemanticRetrievalError(
                f"semantic query {query_id} has no candidates after deterministic filters"
            )
        if len(candidate_ids) != len(set(candidate_ids)):
            raise ValueError(f"semantic query {query_id} contains duplicate candidate IDs")
        rows.sort(key=_candidate_order)
        hierarchy: dict[str, Any] = {
            "strategy": "single_listwise",
            "input_candidate_count": len(rows),
            "chunk_size": self.config.chunk_size,
            "local_top_k": self.config.local_top_k,
            "local_groups": [],
        }
        if len(rows) <= self.config.chunk_size:
            ranking = self._rank_group(
                query_id=query_id,
                query_context=query_context,
                candidates=rows,
                phase="listwise",
            )
            global_rows = rows
        else:
            hierarchy["strategy"] = "hierarchical_listwise"
            local_survivors: list[dict[str, Any]] = []
            for offset in range(0, len(rows), self.config.chunk_size):
                chunk = rows[offset : offset + self.config.chunk_size]
                group_number = offset // self.config.chunk_size + 1
                local_query_id = f"{query_id}:local:{group_number:03d}"
                local = self._rank_group(
                    query_id=local_query_id,
                    query_context={
                        **dict(query_context),
                        "parent_query_id": query_id,
                        "hierarchy_phase": "local",
                        "group_number": group_number,
                    },
                    candidates=chunk,
                    phase="local",
                )
                local_by_id = {_candidate_id(row): row for row in chunk}
                kept = _kept_ranking_rows(local)[: self.config.local_top_k]
                local_survivors.extend(local_by_id[str(row["shot_id"])] for row in kept)
                hierarchy["local_groups"].append(
                    {
                        "query_id": local_query_id,
                        "candidate_ids": [_candidate_id(row) for row in chunk],
                        "survivor_ids": [str(row["shot_id"]) for row in kept],
                    }
                )
            if not local_survivors:
                if allow_empty:
                    hierarchy["global_candidate_ids"] = []
                    return {
                        "ranked_candidates": [],
                        "llm_rejected_candidates": [],
                        "vlm_rejected_candidates": [],
                        "global_constraint_rejections": [],
                        "hierarchy": {**hierarchy, "visual_batches": []},
                    }
                raise SemanticRetrievalError(
                    f"semantic query {query_id} was rejected by every local listwise group"
                )
            global_rows = _unique_candidate_rows(local_survivors)
            ranking = self._rank_group(
                query_id=query_id,
                query_context={
                    **dict(query_context),
                    "hierarchy_phase": "global_rerank",
                    "local_group_count": len(hierarchy["local_groups"]),
                },
                candidates=global_rows,
                phase="global",
            )
        hierarchy["global_candidate_ids"] = [_candidate_id(row) for row in global_rows]
        return self._finish_with_visual_evidence(
            query_id=query_id,
            query_context=query_context,
            candidates=global_rows,
            ranking=ranking,
            top_k=top_k,
            hierarchy=hierarchy,
            allow_empty=allow_empty,
        )

    def rank_query_batch(
        self,
        *,
        beats: Sequence[NarrativeBeat],
        queries: Mapping[str, Mapping[str, Any]],
        top_k: int,
        allow_empty: bool = False,
        visual_batch_size_override: int | None = None,
    ) -> dict[str, Any]:
        """Rank several beats against one source with one global routing pass.

        This is the candidate-only counterpart of ``retrieve`` for callers that
        own their global assignment boundary (notably multi-source production).
        It reuses the same global routing, chapter reranking, real-frame VLM,
        schemas, caches, and thresholds without running single-source assignment.
        """

        ordered_beats = list(beats)
        beat_ids = [beat.beat_id for beat in ordered_beats]
        if not beat_ids or len(beat_ids) != len(set(beat_ids)):
            raise ValueError("semantic batch requires unique non-empty beat IDs")
        if set(queries) != set(beat_ids):
            raise ValueError("semantic batch queries must exactly cover supplied beats")
        if top_k <= 0:
            raise ValueError("semantic batch top_k must be positive")
        if visual_batch_size_override is not None and visual_batch_size_override <= 0:
            raise ValueError("semantic visual batch size override must be positive")

        contexts: dict[str, dict[str, Any]] = {}
        eligible_by_beat: dict[str, list[dict[str, Any]]] = {}
        eligible_lookup: dict[str, dict[str, dict[str, Any]]] = {}
        for beat_id in beat_ids:
            query = dict(queries[beat_id])
            context = query.get("query_context")
            candidates = query.get("candidates")
            if not isinstance(context, Mapping) or not isinstance(candidates, Sequence):
                raise ValueError(
                    f"semantic batch query {beat_id} requires query_context and candidates"
                )
            rows = [dict(row) for row in candidates]
            candidate_ids = [_candidate_id(row) for row in rows]
            if len(candidate_ids) != len(set(candidate_ids)):
                raise ValueError(f"semantic batch query {beat_id} has duplicate candidates")
            rows.sort(key=_candidate_order)
            contexts[beat_id] = _json_clone(context)
            eligible_by_beat[beat_id] = rows
            eligible_lookup[beat_id] = {
                _candidate_id(row): dict(row) for row in rows
            }

        chapters = _chapter_beat_ids(beat_ids, self.config.chapter_size)
        routed_by_beat, routing_audit = self._route_shots_once(
            beats=ordered_beats,
            chapters=chapters,
            eligible_by_beat=eligible_by_beat,
        )
        shortlist_depth = min(
            self.config.maximum_shortlist_size,
            max(self.config.initial_shortlist_size, top_k),
        )
        shortlist_by_beat = {
            beat_id: _routing_pool(
                eligible_lookup[beat_id],
                anchors=(),
                routed=routed_by_beat[beat_id],
                maximum_size=self.config.maximum_shortlist_size,
            )[:shortlist_depth]
            for beat_id in beat_ids
        }
        affected = {
            beat_id for beat_id in beat_ids if shortlist_by_beat[beat_id]
        }
        metadata, llm_rejected, rerank_audit = self._rerank_beat_batches(
            chapters=chapters,
            affected_beat_ids=affected,
            contexts=contexts,
            shortlist_by_beat=shortlist_by_beat,
            expansion_round=0,
        )
        verified, vlm_rejected, visual_audit = self._verify_chapter_top_k(
            chapters=chapters,
            affected_beat_ids=affected,
            contexts=contexts,
            candidates_by_beat=eligible_lookup,
            metadata_by_beat=metadata,
            already_verified={beat_id: {} for beat_id in beat_ids},
            expansion_round=0,
            vlm_top_k=min(top_k, self.config.maximum_shortlist_size),
            visual_batch_size_override=visual_batch_size_override,
        )

        results: dict[str, Any] = {}
        for beat_id in beat_ids:
            ranked = list(verified.get(beat_id, ()))
            ranked.sort(key=lambda row: (-float(row["score"]), str(row["shot_id"])))
            if not ranked and not allow_empty:
                raise SemanticRetrievalError(
                    f"semantic batch query {beat_id} has no production-gate-passing candidates"
                )
            results[beat_id] = {
                "ranked_candidates": ranked[:top_k],
                "llm_rejected_candidates": list(llm_rejected.get(beat_id, ())),
                "vlm_rejected_candidates": list(vlm_rejected.get(beat_id, ())),
                "global_constraint_rejections": [],
                "hierarchy": {
                    "strategy": "global_shot_routing_then_chapter_rerank",
                    "routing_candidate_ids": [
                        _candidate_id(row) for row in shortlist_by_beat[beat_id]
                    ],
                    "rerank_batches": [
                        row for row in rerank_audit if beat_id in row["beat_ids"]
                    ],
                    "visual_batches": [
                        row
                        for row in visual_audit
                        if any(
                            value.startswith(f"{beat_id}::")
                            for value in row["candidate_pair_ids"]
                        )
                    ],
                },
            }
        self._write_usage_checkpoint()
        return {
            "schema_version": SEMANTIC_RETRIEVAL_SCHEMA_VERSION,
            "strategy": "global_shot_routing_then_chapter_rerank_candidate_only",
            "routing": routing_audit,
            "beats": results,
        }

    def _rank_group(
        self,
        *,
        query_id: str,
        query_context: Mapping[str, Any],
        candidates: Sequence[Mapping[str, Any]],
        phase: str,
    ) -> dict[str, Any]:
        ids = [_candidate_id(row) for row in candidates]
        payload = {
            "schema_version": SEMANTIC_RETRIEVAL_SCHEMA_VERSION,
            "prompt_version": SEMANTIC_RANKING_PROMPT_VERSION,
            "query_id": query_id,
            "phase": phase,
            "query_context": _json_clone(query_context),
            "candidate_ids": ids,
            "candidates": [_model_candidate(row) for row in candidates],
            "output_contract": {
                "complete_candidate_partition_required": True,
                "unknown_ids_forbidden": True,
                "duplicate_ids_forbidden": True,
                "scores_are_unit_interval": True,
                "support_mode_and_explanation_required": True,
                "contradictory_must_be_rejected": True,
            },
        }
        schema = ranking_response_schema()
        return self._invoker.invoke(
            backend=self.llm_backend,
            namespace="llm-ranking",
            task="semantic_candidate_ranking",
            prompt_version=SEMANTIC_RANKING_PROMPT_VERSION,
            system_prompt=RANKING_SYSTEM_PROMPT,
            user_payload=payload,
            response_schema=schema,
            candidate_ids=ids,
            domain_validator=lambda result: validate_ranking_domain(
                result,
                query_id=query_id,
                candidate_ids=ids,
            ),
        )

    def _finish_with_visual_evidence(
        self,
        *,
        query_id: str,
        query_context: Mapping[str, Any],
        candidates: Sequence[Mapping[str, Any]],
        ranking: Mapping[str, Any],
        top_k: int,
        hierarchy: Mapping[str, Any],
        allow_empty: bool = False,
    ) -> dict[str, Any]:
        by_id = {_candidate_id(row): dict(row) for row in candidates}
        beat_type, support_requirement, allowed_support_modes = _support_policy(
            query_context
        )
        kept: list[dict[str, Any]] = []
        policy_rejected: list[dict[str, str]] = []
        for row in _kept_ranking_rows(ranking):
            reason: str | None = None
            if float(row["narrative_fit"]) < self.config.minimum_narrative_fit:
                reason = "LLM narrative_fit is below the hard progression threshold"
            elif float(row["redundancy_risk"]) > self.config.maximum_redundancy_risk:
                reason = "LLM redundancy_risk exceeds the completed-beat threshold"
            elif (
                float(row["visual_evidence"])
                < self.config.minimum_metadata_visual_evidence
            ):
                reason = "metadata visual evidence is only topic-adjacent"
            elif str(row["support_mode"]) not in allowed_support_modes:
                reason = (
                    f"metadata support_mode {row['support_mode']!r} is not allowed for "
                    f"{beat_type}/{support_requirement}"
                )
            if reason:
                policy_rejected.append(
                    {"shot_id": str(row["shot_id"]), "reason": reason}
                )
            else:
                kept.append(row)
        if not kept:
            if allow_empty:
                return {
                    "ranked_candidates": [],
                    "llm_rejected_candidates": [
                        *[dict(row) for row in ranking["rejected_candidates"]],
                        *policy_rejected,
                    ],
                    "vlm_rejected_candidates": [],
                    "global_constraint_rejections": [],
                    "hierarchy": {**dict(hierarchy), "visual_batches": []},
                }
            raise SemanticRetrievalError(
                f"semantic query {query_id} has no candidates passing LLM narrative, "
                "redundancy, and evidence gates; no fallback is permitted"
            )
        pool_size = max(top_k, top_k * self.config.final_pool_multiplier)
        pool = kept[:pool_size]
        visual_rows: dict[str, dict[str, Any]] = {}
        visual_batches: list[dict[str, Any]] = []
        for offset in range(0, len(pool), self.config.vlm_batch_size):
            batch = pool[offset : offset + self.config.vlm_batch_size]
            batch_number = offset // self.config.vlm_batch_size + 1
            batch_ids = [str(row["shot_id"]) for row in batch]
            batch_candidates = []
            for llm_row in batch:
                shot_id = str(llm_row["shot_id"])
                candidate = dict(by_id[shot_id])
                candidate["_metadata_support_mode"] = str(llm_row["support_mode"])
                candidate["_metadata_support_explanation"] = str(
                    llm_row["support_explanation"]
                )
                batch_candidates.append(candidate)
            visual_query_id = f"{query_id}:visual:{batch_number:03d}"
            verified = self._verify_visual_group(
                query_id=visual_query_id,
                parent_query_id=query_id,
                query_context=query_context,
                candidates=batch_candidates,
            )
            for row in verified["candidates"]:
                visual_rows[str(row["shot_id"])] = dict(row)
            visual_batches.append(
                {"query_id": visual_query_id, "candidate_ids": batch_ids}
            )
        final: list[dict[str, Any]] = []
        vlm_rejected: list[dict[str, str]] = []
        for llm_row in pool:
            shot_id = str(llm_row["shot_id"])
            candidate = by_id[shot_id]
            visual = visual_rows[shot_id]
            evidence_score = float(visual["visual_evidence"])
            visual_support_mode = str(visual["support_mode"])
            direct = direct_visual_evidence_from_support_mode(visual_support_mode)
            if not _visual_support_passes(
                visual,
                allowed_support_modes=allowed_support_modes,
                config=self.config,
            ):
                vlm_rejected.append(
                    {
                        "shot_id": shot_id,
                        "reason": (
                            f"VLM support rejected for {beat_type}/{support_requirement} "
                            f"with mode {visual_support_mode!r}: "
                            + "; ".join(str(value) for value in visual["evidence"])
                        ),
                    }
                )
                continue
            score = _combined_score(
                llm_row,
                evidence_score,
                support_mode=visual_support_mode,
            )
            final.append(
                {
                    "shot_id": shot_id,
                    "source_id": candidate["source_id"],
                    "source_start": round(float(candidate["source_start"]), 6),
                    "source_end": round(float(candidate["source_end"]), 6),
                    "duration": round(float(candidate["duration"]), 6),
                    "transcript": str(candidate.get("transcript") or ""),
                    "score": score,
                    "semantic_relevance": _round_score(llm_row["semantic_relevance"]),
                    "visual_evidence": _round_score(evidence_score),
                    "metadata_visual_evidence": _round_score(llm_row["visual_evidence"]),
                    "narrative_fit": _round_score(llm_row["narrative_fit"]),
                    "redundancy_risk": _round_score(llm_row["redundancy_risk"]),
                    "duration_fit": _round_score(llm_row["duration_fit"]),
                    "decision": "keep",
                    "support_mode": visual_support_mode,
                    "support_explanation": str(visual["support_explanation"]),
                    "metadata_support_mode": str(llm_row["support_mode"]),
                    "metadata_support_explanation": str(
                        llm_row["support_explanation"]
                    ),
                    "direct_visual_evidence": direct,
                    "direct_visual_evidence_derived": True,
                    "evidence": [
                        str(llm_row["support_explanation"]),
                        str(visual["support_explanation"]),
                        *[str(value) for value in llm_row["evidence"]],
                        *[str(value) for value in visual["evidence"]],
                    ],
                }
            )
        final.sort(key=lambda row: (-float(row["score"]), str(row["shot_id"])))
        final, global_rejected = _deduplicate_final_rows(
            final,
            by_id,
            overlap_threshold=self.config.source_overlap_ratio,
            transcript_threshold=self.config.transcript_duplicate_ratio,
        )
        if not final:
            if allow_empty:
                return {
                    "ranked_candidates": [],
                    "llm_rejected_candidates": [
                        *[dict(row) for row in ranking["rejected_candidates"]],
                        *policy_rejected,
                    ],
                    "vlm_rejected_candidates": vlm_rejected,
                    "global_constraint_rejections": global_rejected,
                    "hierarchy": {**dict(hierarchy), "visual_batches": visual_batches},
                }
            raise SemanticRetrievalError(
                f"semantic query {query_id} has no VLM-verified support allowed by "
                f"{beat_type}/{support_requirement}; "
                "no embedding, keyword, temporal, or fixture fallback is permitted"
            )
        return {
            "ranked_candidates": final[:top_k],
            "llm_rejected_candidates": [
                *[dict(row) for row in ranking["rejected_candidates"]],
                *policy_rejected,
            ],
            "vlm_rejected_candidates": vlm_rejected,
            "global_constraint_rejections": global_rejected,
            "hierarchy": {**dict(hierarchy), "visual_batches": visual_batches},
        }

    def _verify_visual_group(
        self,
        *,
        query_id: str,
        parent_query_id: str,
        query_context: Mapping[str, Any],
        candidates: Sequence[Mapping[str, Any]],
    ) -> dict[str, Any]:
        ids = [_candidate_id(row) for row in candidates]
        images: list[tuple[str, Path | str]] = []
        for row in candidates:
            frame = str(row.get("_representative_frame") or "").strip()
            if not frame:
                raise SemanticRetrievalError(
                    f"candidate {_candidate_id(row)} has no representative frame for VLM evidence"
                )
            images.append((_candidate_id(row), Path(frame)))
        payload = {
            "schema_version": SEMANTIC_RETRIEVAL_SCHEMA_VERSION,
            "prompt_version": VISUAL_EVIDENCE_PROMPT_VERSION,
            "query_id": query_id,
            "parent_query_id": parent_query_id,
            "query_context": _json_clone(query_context),
            "candidate_ids": ids,
            "candidates": [_visual_candidate(row) for row in candidates],
        }
        schema = visual_evidence_response_schema()
        return self._invoker.invoke(
            backend=self.vlm_backend,
            namespace="vlm-evidence",
            task="semantic_visual_evidence",
            prompt_version=VISUAL_EVIDENCE_PROMPT_VERSION,
            system_prompt=VISUAL_EVIDENCE_SYSTEM_PROMPT,
            user_payload=payload,
            response_schema=schema,
            candidate_ids=ids,
            domain_validator=lambda result: validate_visual_evidence_domain(
                result,
                query_id=query_id,
                candidate_ids=ids,
            ),
            images=images,
        )

    def _route_shots_once(
        self,
        *,
        beats: Sequence[NarrativeBeat],
        chapters: Sequence[Sequence[str]],
        eligible_by_beat: Mapping[str, Sequence[Mapping[str, Any]]],
    ) -> tuple[dict[str, list[dict[str, Any]]], dict[str, Any]]:
        beat_ids = [beat.beat_id for beat in beats]
        eligible_ids = {
            beat_id: {_candidate_id(row) for row in rows}
            for beat_id, rows in eligible_by_beat.items()
        }
        union: dict[str, dict[str, Any]] = {}
        for rows in eligible_by_beat.values():
            for row in rows:
                union.setdefault(_candidate_id(row), dict(row))
        shots = sorted(union.values(), key=_candidate_order)
        routed: dict[str, list[dict[str, Any]]] = {beat_id: [] for beat_id in beat_ids}
        chunk_audit: list[dict[str, Any]] = []
        ignored_illegal_routes: list[dict[str, str]] = []
        compact_beats = [_routing_beat_summary(beat) for beat in beats]
        chapter_rows = [
            {"chapter_id": f"chapter_{index + 1:03d}", "beat_ids": list(ids)}
            for index, ids in enumerate(chapters)
        ]

        def invoke_routing_chunk(
            chunk: Sequence[Mapping[str, Any]],
            routing_id: str,
            *,
            split_depth: int = 0,
            active_beat_ids: Sequence[str] | None = None,
            active_compact_beats: Sequence[Mapping[str, Any]] | None = None,
            active_chapter_rows: Sequence[Mapping[str, Any]] | None = None,
        ) -> list[tuple[dict[str, Any], dict[str, Any], list[str], int]]:
            scoped_beat_ids = list(active_beat_ids or beat_ids)
            shot_ids = [_candidate_id(row) for row in chunk]
            payload = {
                "schema_version": SEMANTIC_RETRIEVAL_SCHEMA_VERSION,
                "prompt_version": SHOT_ROUTING_PROMPT_VERSION,
                "routing_id": routing_id,
                "maximum_routes_per_shot": self.config.routes_per_shot,
                "chapters": list(active_chapter_rows or chapter_rows),
                "beats": list(active_compact_beats or compact_beats),
                "shot_ids": shot_ids,
                "shots": [_routing_candidate(row) for row in chunk],
                "output_contract": {
                    "complete_shot_partition_required": True,
                    "unrelated_requires_empty_routes": True,
                    "unknown_beat_ids_forbidden": True,
                    "time_order_is_not_a_semantic_fallback": True,
                },
            }
            try:
                result = self._invoker.invoke(
                    backend=self.routing_backend,
                    namespace="global-shot-routing",
                    task="semantic_shot_routing",
                    prompt_version=SHOT_ROUTING_PROMPT_VERSION,
                    system_prompt=SHOT_ROUTING_SYSTEM_PROMPT,
                    user_payload=payload,
                    response_schema=shot_routing_response_schema(),
                    candidate_ids=shot_ids,
                    domain_validator=lambda output, expected=routing_id, ids=shot_ids: (
                        validate_shot_routing_domain(
                            output,
                            routing_id=expected,
                            shot_ids=ids,
                            beat_ids=scoped_beat_ids,
                            maximum_routes_per_shot=self.config.routes_per_shot,
                        )
                    ),
                )
                return [(result, payload, shot_ids, split_depth)]
            except SemanticRetrievalError as exc:
                message = str(exc).casefold()
                transient = any(
                    value in message
                    for value in (
                        "http 408",
                        "408 client error",
                        "http 502",
                        "http 503",
                        "http 504",
                        "bad gateway",
                        "service unavailable",
                        "service_unavailable",
                        "server_is_overloaded",
                        "server is overloaded",
                        "responses sse returned transient",
                        "timed out",
                        "read timeout",
                        "connect timeout",
                    )
                )
                if not transient or len(chunk) <= 1:
                    raise
                midpoint = len(chunk) // 2
                return [
                    *invoke_routing_chunk(
                        chunk[:midpoint],
                        f"{routing_id}:split:{split_depth + 1}:a",
                        split_depth=split_depth + 1,
                        active_beat_ids=scoped_beat_ids,
                        active_compact_beats=active_compact_beats,
                        active_chapter_rows=active_chapter_rows,
                    ),
                    *invoke_routing_chunk(
                        chunk[midpoint:],
                        f"{routing_id}:split:{split_depth + 1}:b",
                        split_depth=split_depth + 1,
                        active_beat_ids=scoped_beat_ids,
                        active_compact_beats=active_compact_beats,
                        active_chapter_rows=active_chapter_rows,
                    ),
                ]

        routing_work: list[tuple[list[dict[str, Any]], str]] = []
        for offset in range(0, len(shots), self.config.chunk_size):
            chunk_number = offset // self.config.chunk_size + 1
            routing_work.append(
                (
                    shots[offset : offset + self.config.chunk_size],
                    f"global-routing:chunk:{chunk_number:03d}",
                )
            )
        routing_results = _bounded_ordered_map(
            routing_work,
            lambda value: invoke_routing_chunk(value[0], value[1]),
            max_workers=self.config.max_concurrent_requests,
            thread_name_prefix="sol-global-routing",
        )
        for (_, routing_id), routed_chunks in zip(routing_work, routing_results):
            for result, payload, shot_ids, split_depth in routed_chunks:
                for shot_row in result["shots"]:
                    shot_id = str(shot_row["shot_id"])
                    for route in shot_row["routes"]:
                        beat_id = str(route["beat_id"])
                        if shot_id not in eligible_ids[beat_id]:
                            ignored_illegal_routes.append(
                                {
                                    "beat_id": beat_id,
                                    "shot_id": shot_id,
                                    "reason": "routing suggestion failed beat-specific hard filters",
                                }
                            )
                            continue
                        routed[beat_id].append(
                            {
                                "shot_id": shot_id,
                                "routing_score": _round_score(route["routing_score"]),
                                "routing_reason": str(route["reason"]),
                                "candidate_origin": "global_model_routing",
                            }
                        )
                chunk_audit.append(
                    {
                        "routing_id": str(payload["routing_id"]),
                        "parent_routing_id": routing_id,
                        "split_depth": split_depth,
                        "shot_ids": shot_ids,
                        "shot_count": len(shot_ids),
                        "input_sha256": _sha256_json(payload),
                        "phase": "initial",
                    }
                )
        zero_route_beat_ids = [
            beat_id
            for beat_id in beat_ids
            if eligible_by_beat[beat_id] and not routed[beat_id]
        ]
        recovered_beat_ids: set[str] = set()
        if zero_route_beat_ids:
            recovery_id_set = set(zero_route_beat_ids)
            recovery_compact_beats = [
                row
                for row in compact_beats
                if str(row["beat_id"]) in recovery_id_set
            ]
            recovery_chapter_rows = []
            for row in chapter_rows:
                scoped_ids = [
                    beat_id
                    for beat_id in row["beat_ids"]
                    if beat_id in recovery_id_set
                ]
                if scoped_ids:
                    recovery_chapter_rows.append(
                        {
                            "chapter_id": str(row["chapter_id"])
                            + ":zero-route-recovery",
                            "beat_ids": scoped_ids,
                        }
                    )
            recovery_work = [
                (
                    shots[offset : offset + self.config.chunk_size],
                    "zero-route-recovery:chunk:"
                    f"{offset // self.config.chunk_size + 1:03d}",
                )
                for offset in range(0, len(shots), self.config.chunk_size)
            ]
            recovery_results = _bounded_ordered_map(
                recovery_work,
                lambda value: invoke_routing_chunk(
                    value[0],
                    value[1],
                    active_beat_ids=zero_route_beat_ids,
                    active_compact_beats=recovery_compact_beats,
                    active_chapter_rows=recovery_chapter_rows,
                ),
                max_workers=self.config.max_concurrent_requests,
                thread_name_prefix="sol-zero-route-recovery",
            )
            for (_, routing_id), routed_chunks in zip(
                recovery_work, recovery_results
            ):
                for result, payload, shot_ids, split_depth in routed_chunks:
                    for shot_row in result["shots"]:
                        shot_id = str(shot_row["shot_id"])
                        for route in shot_row["routes"]:
                            beat_id = str(route["beat_id"])
                            if shot_id not in eligible_ids[beat_id]:
                                ignored_illegal_routes.append(
                                    {
                                        "beat_id": beat_id,
                                        "shot_id": shot_id,
                                        "reason": (
                                            "zero-route recovery suggestion failed "
                                            "beat-specific hard filters"
                                        ),
                                    }
                                )
                                continue
                            routed[beat_id].append(
                                {
                                    "shot_id": shot_id,
                                    "routing_score": _round_score(
                                        route["routing_score"]
                                    ),
                                    "routing_reason": str(route["reason"]),
                                    "candidate_origin": (
                                        "global_model_zero_route_recovery"
                                    ),
                                }
                            )
                            recovered_beat_ids.add(beat_id)
                    chunk_audit.append(
                        {
                            "routing_id": str(payload["routing_id"]),
                            "parent_routing_id": routing_id,
                            "split_depth": split_depth,
                            "shot_ids": shot_ids,
                            "shot_count": len(shot_ids),
                            "input_sha256": _sha256_json(payload),
                            "phase": "zero_route_coverage_recovery",
                        }
                    )
        for beat_id in routed:
            routed[beat_id].sort(
                key=lambda row: (-float(row["routing_score"]), str(row["shot_id"]))
            )
        audit = {
            "schema_version": "1.0.0",
            "algorithm": SEMANTIC_RETRIEVAL_BACKEND,
            "prompt_version": SHOT_ROUTING_PROMPT_VERSION,
            "shot_count_routed": len(shots),
            "chunk_count": len(chunk_audit),
            "each_shot_chunk_routed_once": True,
            "each_shot_chunk_routed_once_per_pass": True,
            "routing_pass_count": 1 + int(bool(zero_route_beat_ids)),
            "zero_route_coverage_recovery": {
                "bounded_pass_limit": 1,
                "attempted_beat_ids": zero_route_beat_ids,
                "recovered_beat_ids": sorted(recovered_beat_ids),
                "unrecovered_beat_ids": sorted(
                    set(zero_route_beat_ids) - recovered_beat_ids
                ),
                "gate_relaxation": False,
            },
            "request_concurrency": {
                "mode": "bounded_ordered_http",
                "maximum_workers": self.config.max_concurrent_requests,
            },
            "chunks": chunk_audit,
            "ignored_illegal_routes": ignored_illegal_routes,
            "routes_by_beat": {
                beat_id: _json_clone(rows) for beat_id, rows in routed.items()
            },
        }
        _write_json_atomic(self.artifact_root / "semantic_routing_audit.json", audit)
        return routed, audit

    def _rerank_beat_batches(
        self,
        *,
        chapters: Sequence[Sequence[str]],
        affected_beat_ids: set[str],
        contexts: Mapping[str, Mapping[str, Any]],
        shortlist_by_beat: Mapping[str, Sequence[Mapping[str, Any]]],
        expansion_round: int,
    ) -> tuple[
        dict[str, list[dict[str, Any]]],
        dict[str, list[dict[str, str]]],
        list[dict[str, Any]],
    ]:
        kept_by_beat: dict[str, list[dict[str, Any]]] = {}
        rejected_by_beat: dict[str, list[dict[str, str]]] = {}
        batch_audit: list[dict[str, Any]] = []

        def invoke_rerank_batch(
            batch_beats: Sequence[str],
            batch_id: str,
            chapter_id: str,
            *,
            split_depth: int = 0,
            candidate_rows_by_beat: Mapping[
                str, Sequence[Mapping[str, Any]]
            ] | None = None,
        ) -> list[tuple[dict[str, Any], dict[str, Any], list[str], list[str], int]]:
            active_rows = {
                beat_id: list(
                    (candidate_rows_by_beat or {}).get(
                        beat_id, shortlist_by_beat[beat_id]
                    )
                )
                for beat_id in batch_beats
            }
            pairs = [
                _pair_id(beat_id, _candidate_id(row))
                for beat_id in batch_beats
                for row in active_rows[beat_id]
            ]
            payload = {
                "schema_version": SEMANTIC_RETRIEVAL_SCHEMA_VERSION,
                "prompt_version": CHAPTER_RERANK_PROMPT_VERSION,
                "batch_id": batch_id,
                "chapter_id": chapter_id,
                "expansion_round": expansion_round,
                "beats": [
                    {
                        "beat_id": beat_id,
                        "query_context": _json_clone(contexts[beat_id]),
                        "candidate_ids": [
                            _candidate_id(row) for row in active_rows[beat_id]
                        ],
                        "candidates": [
                            _model_candidate(row) for row in active_rows[beat_id]
                        ],
                    }
                    for beat_id in batch_beats
                ],
                "output_contract": {
                    "complete_beat_and_candidate_partition_required": True,
                    "support_mode_and_explanation_required": True,
                    "contradictory_must_be_rejected": True,
                },
            }
            try:
                result = self._invoker.invoke(
                    backend=self.llm_backend,
                    namespace="chapter-rerank",
                    task="semantic_chapter_reranking",
                    prompt_version=CHAPTER_RERANK_PROMPT_VERSION,
                    system_prompt=CHAPTER_RERANK_SYSTEM_PROMPT,
                    user_payload=payload,
                    response_schema=chapter_rerank_response_schema(),
                    candidate_ids=pairs,
                    domain_validator=lambda output, expected=batch_id, ids={
                        beat_id: [
                            _candidate_id(row) for row in active_rows[beat_id]
                        ]
                        for beat_id in batch_beats
                    }: validate_chapter_rerank_domain(
                        output, batch_id=expected, candidate_ids_by_beat=ids
                    ),
                )
                return [(result, payload, list(batch_beats), pairs, split_depth)]
            except (SemanticRetrievalError, SemanticRetrievalDomainError) as exc:
                message = str(exc).casefold()
                transient = any(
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
                        "timed out",
                        "read timeout",
                        "connect timeout",
                    )
                )
                domain_failure = isinstance(exc, SemanticRetrievalDomainError)
                if not transient and not domain_failure:
                    raise
                if len(batch_beats) > 1:
                    midpoint = len(batch_beats) // 2
                    return [
                        *invoke_rerank_batch(
                            batch_beats[:midpoint],
                            f"{batch_id}:split:{split_depth + 1}:a",
                            chapter_id,
                            split_depth=split_depth + 1,
                            candidate_rows_by_beat=active_rows,
                        ),
                        *invoke_rerank_batch(
                            batch_beats[midpoint:],
                            f"{batch_id}:split:{split_depth + 1}:b",
                            chapter_id,
                            split_depth=split_depth + 1,
                            candidate_rows_by_beat=active_rows,
                        ),
                    ]
                beat_id = batch_beats[0]
                candidate_rows = active_rows[beat_id]
                if len(candidate_rows) <= 1:
                    candidate_id = _candidate_id(candidate_rows[0])
                    failure_key = _sha256_json(
                        {
                            "task": "semantic_chapter_reranking",
                            "prompt_version": CHAPTER_RERANK_PROMPT_VERSION,
                            "beat_id": beat_id,
                            "candidate_id": candidate_id,
                            "query_context": contexts[beat_id],
                        }
                    )
                    with self._checkpoint_lock:
                        failure_count = (
                            self.singleton_rerank_transport_failures.get(
                                failure_key, 0
                            )
                            + 1
                        )
                        self.singleton_rerank_transport_failures[
                            failure_key
                        ] = failure_count
                    failure_threshold = (
                        1
                        if domain_failure
                        else MAX_SINGLETON_RERANK_TRANSPORT_FAILURES
                    )
                    if failure_count < failure_threshold:
                        raise
                    failure_kind = (
                        "schema/domain-unverifiable"
                        if domain_failure
                        else "transport-unverifiable"
                    )
                    reason = (
                        f"{failure_kind} after {failure_count} bounded singleton "
                        "rerank failures; conservatively excluded without semantic "
                        "acceptance"
                    )
                    quarantined = {
                        "batch_id": batch_id,
                        "beats": [
                            {
                                "beat_id": beat_id,
                                "ranked_candidates": [],
                                "rejected_candidates": [
                                    {"shot_id": candidate_id, "reason": reason}
                                ],
                            }
                        ],
                    }
                    validate_chapter_rerank_domain(
                        quarantined,
                        batch_id=batch_id,
                        candidate_ids_by_beat={beat_id: [candidate_id]},
                    )
                    with self._checkpoint_lock:
                        _write_json_atomic(
                            self.artifact_root
                            / "semantic_transport_quarantine_latest.json",
                            {
                            "schema_version": "1.0.0",
                            "status": (
                                "conservative_domain_quarantine"
                                if domain_failure
                                else "conservative_transport_quarantine"
                            ),
                            "task": "semantic_chapter_reranking",
                            "prompt_version": CHAPTER_RERANK_PROMPT_VERSION,
                            "beat_id": beat_id,
                            "candidate_id": candidate_id,
                            "failure_key": failure_key,
                            "failure_count": failure_count,
                            "threshold": failure_threshold,
                            "reason": reason,
                            "gate_relaxation": False,
                            },
                        )
                    return [
                        (
                            quarantined,
                            payload,
                            list(batch_beats),
                            pairs,
                            split_depth,
                        )
                    ]
                midpoint = len(candidate_rows) // 2
                return [
                    *invoke_rerank_batch(
                        batch_beats,
                        f"{batch_id}:candidates:{split_depth + 1}:a",
                        chapter_id,
                        split_depth=split_depth + 1,
                        candidate_rows_by_beat={beat_id: candidate_rows[:midpoint]},
                    ),
                    *invoke_rerank_batch(
                        batch_beats,
                        f"{batch_id}:candidates:{split_depth + 1}:b",
                        chapter_id,
                        split_depth=split_depth + 1,
                        candidate_rows_by_beat={beat_id: candidate_rows[midpoint:]},
                    ),
                ]

        work: list[tuple[list[str], str, str]] = []
        for chapter_index, chapter in enumerate(chapters, start=1):
            chapter_beats = [
                beat_id
                for beat_id in chapter
                if beat_id in affected_beat_ids and shortlist_by_beat.get(beat_id)
            ]
            for offset in range(0, len(chapter_beats), self.config.rerank_beats_per_call):
                batch_beats = chapter_beats[
                    offset : offset + self.config.rerank_beats_per_call
                ]
                if not batch_beats:
                    continue
                batch_number = offset // self.config.rerank_beats_per_call + 1
                batch_id = (
                    f"chapter_{chapter_index:03d}:rerank:r{expansion_round:02d}:"
                    f"b{batch_number:03d}"
                )
                work.append(
                    (batch_beats, batch_id, f"chapter_{chapter_index:03d}")
                )

        def invoke_work(
            item: tuple[list[str], str, str],
        ) -> list[tuple[dict[str, Any], dict[str, Any], list[str], list[str], int]]:
            batch_beats, batch_id, chapter_id = item
            return invoke_rerank_batch(batch_beats, batch_id, chapter_id)

        outcomes = _bounded_ordered_map(
            work,
            invoke_work,
            max_workers=self.config.max_concurrent_requests,
            thread_name_prefix="sol-rerank-batch",
        )
        for (_batch_beats, batch_id, _chapter_id), outcome in zip(work, outcomes):
            for result, payload, accepted_beats, pairs, split_depth in outcome:
                for beat_result in result["beats"]:
                    beat_id = str(beat_result["beat_id"])
                    kept, rejected = _metadata_gate_rows(
                        beat_result,
                        query_context=contexts[beat_id],
                        config=self.config,
                    )
                    kept_by_beat.setdefault(beat_id, []).extend(kept)
                    rejected_by_beat.setdefault(beat_id, []).extend(rejected)
                batch_audit.append(
                    {
                        "batch_id": str(payload["batch_id"]),
                        "parent_batch_id": batch_id,
                        "split_depth": split_depth,
                        "beat_ids": accepted_beats,
                        "candidate_pair_count": len(pairs),
                        "input_sha256": _sha256_json(payload),
                    }
                )
        return kept_by_beat, rejected_by_beat, batch_audit

    def _visual_item_identity(
        self,
        *,
        beat_id: str,
        llm_row: Mapping[str, Any],
        candidate: Mapping[str, Any],
        query_context: Mapping[str, Any],
    ) -> tuple[str, dict[str, Any], tuple[str, Path], dict[str, Any]]:
        shot_id = str(llm_row["shot_id"])
        pair_id = _pair_id(beat_id, shot_id)
        pair_payload = {
            "beat_id": beat_id,
            "shot_id": shot_id,
            "frame_label": pair_id,
            "query_context": _compact_visual_context(query_context),
            "candidate": _visual_candidate(candidate),
        }
        payload = {
            "vlm_schema_version": VLM_EVIDENCE_SCHEMA_VERSION,
            "prompt_version": CHAPTER_VISUAL_PROMPT_VERSION,
            "candidate_pair": pair_payload,
        }
        image = (pair_id, Path(str(candidate["_representative_frame"])))
        provider = backend_identity(self.vlm_backend)
        logical = _structured_logical_input(
            task="semantic_chapter_visual_evidence_item",
            prompt_version=CHAPTER_VISUAL_PROMPT_VERSION,
            system_prompt=CHAPTER_VISUAL_SYSTEM_PROMPT,
            user_payload=payload,
            response_schema=visual_candidate_response_schema(),
            candidate_ids=[pair_id],
            image_identity=[_image_identity(*image)],
            provider=provider,
        )
        return _sha256_json(logical), payload, image, provider

    def _load_visual_item(
        self,
        *,
        beat_id: str,
        llm_row: Mapping[str, Any],
        candidate: Mapping[str, Any],
        query_context: Mapping[str, Any],
    ) -> dict[str, Any] | None:
        key, payload, image, provider = self._visual_item_identity(
            beat_id=beat_id,
            llm_row=llm_row,
            candidate=candidate,
            query_context=query_context,
        )
        cached = self._invoker.cache.load("chapter-vlm-evidence-item-v2", key)
        if cached is None:
            self._invoker._add_cache_miss()
            return None
        try:
            Draft202012Validator(visual_candidate_response_schema()).validate(cached)
            row = cached["candidate"]
            validate_visual_candidate_domain(
                row,
                beat_id=beat_id,
                shot_id=str(llm_row["shot_id"]),
            )
        except Exception:
            self._invoker._add_cache_miss()
            return None
        with self._invoker._lock:
            self._invoker.cache_hits += 1
        return dict(row)

    def _store_visual_item(
        self,
        *,
        row: Mapping[str, Any],
        beat_id: str,
        llm_row: Mapping[str, Any],
        candidate: Mapping[str, Any],
        query_context: Mapping[str, Any],
    ) -> str:
        key, payload, image, provider = self._visual_item_identity(
            beat_id=beat_id,
            llm_row=llm_row,
            candidate=candidate,
            query_context=query_context,
        )
        canonical = dict(row)
        validate_visual_candidate_domain(
            canonical,
            beat_id=beat_id,
            shot_id=str(llm_row["shot_id"]),
        )
        self._invoker.cache.store(
            "chapter-vlm-evidence-item-v2",
            key,
            {"candidate": canonical},
            provider_identity=provider,
            prompt_version=CHAPTER_VISUAL_PROMPT_VERSION,
        )
        return key

    def _migrate_legacy_visual_batch(
        self,
        *,
        batch_id: str,
        chapter_id: str,
        expansion_round: int,
        batch: Sequence[tuple[str, Mapping[str, Any], Mapping[str, Any]]],
        contexts: Mapping[str, Mapping[str, Any]],
        audit_sink: list[dict[str, Any]] | None = None,
    ) -> dict[str, dict[str, Any]]:
        validation_audit = (
            self.candidate_validation_audit if audit_sink is None else audit_sink
        )
        pair_ids = [
            _pair_id(beat_id, str(llm_row["shot_id"]))
            for beat_id, llm_row, candidate in batch
        ]
        images = [
            (
                _pair_id(beat_id, str(llm_row["shot_id"])),
                Path(str(candidate["_representative_frame"])),
            )
            for beat_id, llm_row, candidate in batch
        ]
        legacy_payload = {
            "schema_version": SEMANTIC_RETRIEVAL_SCHEMA_VERSION,
            "prompt_version": LEGACY_CHAPTER_VISUAL_PROMPT_VERSION,
            "batch_id": batch_id,
            "chapter_id": chapter_id,
            "expansion_round": expansion_round,
            "candidate_pairs": [
                {
                    "beat_id": beat_id,
                    "shot_id": str(llm_row["shot_id"]),
                    "frame_label": _pair_id(beat_id, str(llm_row["shot_id"])),
                    "query_context": _compact_visual_context(contexts[beat_id]),
                    "candidate": _visual_candidate(candidate),
                }
                for beat_id, llm_row, candidate in batch
            ],
        }
        provider = backend_identity(self.vlm_backend)
        legacy_schema = legacy_chapter_visual_response_schema()
        logical = _structured_logical_input(
            task="semantic_chapter_visual_evidence",
            prompt_version=LEGACY_CHAPTER_VISUAL_PROMPT_VERSION,
            system_prompt=LEGACY_CHAPTER_VISUAL_SYSTEM_PROMPT,
            user_payload=legacy_payload,
            response_schema=legacy_schema,
            candidate_ids=pair_ids,
            image_identity=[_image_identity(label, path) for label, path in images],
            provider=provider,
        )
        legacy_key = _sha256_json(logical)
        cached = self._invoker.cache.load("chapter-vlm-evidence", legacy_key)
        if cached is None:
            return {}
        try:
            Draft202012Validator(legacy_schema).validate(cached)
            validate_legacy_chapter_visual_domain(
                cached, batch_id=batch_id, pair_ids=pair_ids
            )
        except Exception as exc:
            validation_audit.append(
                {
                    "candidate_id": None,
                    "beat_id": None,
                    "batch_id": batch_id,
                    "initial_failure": _safe_error(exc),
                    "targeted_repair_count": 0,
                    "final_disposition": "legacy_cache_rejected",
                    "legacy_input_sha256": legacy_key,
                    "excluded": True,
                }
            )
            return {}
        by_pair = {
            _pair_id(str(row["beat_id"]), str(row["shot_id"])): (
                str(row["beat_id"]),
                canonicalize_legacy_visual_candidate(row),
            )
            for row in cached["candidates"]
        }
        migrated: dict[str, dict[str, Any]] = {}
        batch_by_pair = {
            _pair_id(beat_id, str(llm_row["shot_id"])): (beat_id, llm_row, candidate)
            for beat_id, llm_row, candidate in batch
        }
        for pair_id in pair_ids:
            beat_id, row = by_pair[pair_id]
            _, llm_row, candidate = batch_by_pair[pair_id]
            canonical_key = self._store_visual_item(
                row=row,
                beat_id=beat_id,
                llm_row=llm_row,
                candidate=candidate,
                query_context=contexts[beat_id],
            )
            migrated[pair_id] = row
            validation_audit.append(
                {
                    "candidate_id": str(row["shot_id"]),
                    "beat_id": beat_id,
                    "batch_id": batch_id,
                    "initial_failure": None,
                    "targeted_repair_count": 0,
                    "final_disposition": "legacy_cache_migrated",
                    "legacy_input_sha256": legacy_key,
                    "canonical_input_sha256": canonical_key,
                    "request_sha256": None,
                    "response_sha256": None,
                    "excluded": False,
                }
            )
        return migrated

    @staticmethod
    def _backend_hashes(rows: Sequence[Mapping[str, Any]]) -> dict[str, list[str]]:
        return {
            "request_sha256": [
                str(row["request_sha256"])
                for row in rows
                if row.get("request_sha256")
            ],
            "response_sha256": [
                str(row["response_sha256"])
                for row in rows
                if row.get("response_sha256")
            ],
        }

    def _write_candidate_validation_audit(self) -> None:
        _write_json_atomic(
            self.artifact_root / "semantic_vlm_candidate_validation_audit.json",
            {
                "schema_version": "1.0.0",
                "vlm_schema_version": VLM_EVIDENCE_SCHEMA_VERSION,
                "prompt_version": CHAPTER_VISUAL_PROMPT_VERSION,
                "support_relationship_source": "support_mode",
                "direct_visual_evidence": {
                    "derived": True,
                    "rule": "support_mode == direct_evidence",
                },
                "records": self.candidate_validation_audit,
            },
        )

    def _verify_one_chapter_visual_batch(
        self,
        work: tuple[
            str,
            str,
            int,
            Sequence[tuple[str, Mapping[str, Any], Mapping[str, Any]]],
            Mapping[str, Mapping[str, Any]],
        ],
    ) -> dict[str, Any]:
        """Resolve one independent VLM batch without mutating ordered outputs."""

        batch_id, chapter_id, expansion_round, batch, contexts = work
        by_pair = {
            _pair_id(beat_id, str(llm_row["shot_id"])): (
                beat_id,
                llm_row,
                candidate,
            )
            for beat_id, llm_row, candidate in batch
        }
        pair_ids = list(by_pair)
        resolved: dict[str, dict[str, Any]] = {}
        validation_audit: list[dict[str, Any]] = []
        failed_pairs: set[str] = set()
        rejected: dict[str, list[dict[str, str]]] = {}
        verified: dict[str, list[dict[str, Any]]] = {}
        for pair_id, (beat_id, llm_row, candidate) in by_pair.items():
            cached = self._load_visual_item(
                beat_id=beat_id,
                llm_row=llm_row,
                candidate=candidate,
                query_context=contexts[beat_id],
            )
            if cached is not None:
                resolved[pair_id] = cached
                validation_audit.append(
                    {
                        "candidate_id": str(llm_row["shot_id"]),
                        "beat_id": beat_id,
                        "pair_id": pair_id,
                        "batch_id": batch_id,
                        "initial_failure": None,
                        "targeted_repair_count": 0,
                        "final_disposition": "canonical_cache_hit",
                        "request_sha256": None,
                        "response_sha256": None,
                        "excluded": False,
                    }
                )
        if len(resolved) < len(pair_ids):
            resolved.update(
                self._migrate_legacy_visual_batch(
                    batch_id=batch_id,
                    chapter_id=chapter_id,
                    expansion_round=expansion_round,
                    batch=batch,
                    contexts=contexts,
                    audit_sink=validation_audit,
                )
            )
        remaining = [
            by_pair[pair_id] for pair_id in pair_ids if pair_id not in resolved
        ]
        initial_hashes = {"request_sha256": [], "response_sha256": []}
        initial_rows: dict[str, list[dict[str, Any]]] = {}
        transport_splits: list[dict[str, Any]] = []
        frame_fallbacks: list[dict[str, Any]] = []
        transport_exhausted_pairs: set[str] = set()
        transport_audit_lock = threading.Lock()

        def invoke_subbatch(
            rows: Sequence[tuple[str, Mapping[str, Any], Mapping[str, Any]]],
            *,
            request_batch_id: str,
            split_path: str,
            frame_index: int = 0,
        ) -> tuple[list[dict[str, Any]], dict[str, list[str]]]:
            sub_pair_ids = [
                _pair_id(beat_id, str(llm_row["shot_id"]))
                for beat_id, llm_row, candidate in rows
            ]
            images: list[tuple[str, Path]] = []
            for beat_id, llm_row, candidate in rows:
                frame_paths = [
                    Path(str(value))
                    for value in (candidate.get("_representative_frames") or [])
                    if str(value).strip()
                ] or [Path(str(candidate["_representative_frame"]))]
                images.append(
                    (
                        _pair_id(beat_id, str(llm_row["shot_id"])),
                        frame_paths[min(frame_index, len(frame_paths) - 1)],
                    )
                )
            payload = {
                "schema_version": SEMANTIC_RETRIEVAL_SCHEMA_VERSION,
                "vlm_schema_version": VLM_EVIDENCE_SCHEMA_VERSION,
                "prompt_version": CHAPTER_VISUAL_PROMPT_VERSION,
                "batch_id": request_batch_id,
                "chapter_id": chapter_id,
                "expansion_round": expansion_round,
                "candidate_pairs": [
                    {
                        "beat_id": beat_id,
                        "shot_id": str(llm_row["shot_id"]),
                        "frame_label": _pair_id(beat_id, str(llm_row["shot_id"])),
                        "query_context": _compact_visual_context(contexts[beat_id]),
                        "candidate": _visual_candidate(candidate),
                    }
                    for beat_id, llm_row, candidate in rows
                ],
                "output_contract": {
                    "support_mode_is_the_only_support_relationship": True,
                    "direct_visual_evidence_must_not_be_returned": True,
                },
            }
            with _capture_backend_audits(self.vlm_backend) as backend_rows:
                try:
                    result = self._invoker.invoke(
                        backend=self.vlm_backend,
                        namespace="chapter-vlm-raw-batch-v2",
                        task="semantic_chapter_visual_evidence",
                        prompt_version=CHAPTER_VISUAL_PROMPT_VERSION,
                        system_prompt=CHAPTER_VISUAL_SYSTEM_PROMPT,
                        user_payload=payload,
                        response_schema=chapter_visual_response_schema(),
                        candidate_ids=sub_pair_ids,
                        domain_validator=lambda output, expected=request_batch_id: (
                            validate_chapter_visual_batch_envelope(
                                output, batch_id=expected
                            )
                        ),
                        images=images,
                        cache_result=False,
                    )
                except (SemanticRetrievalError, SemanticRetrievalDomainError) as exc:
                    failed_hashes = self._backend_hashes(backend_rows)
                    if len(rows) <= 1:
                        beat_id, llm_row, candidate = rows[0]
                        frame_paths = [
                            Path(str(value))
                            for value in (
                                candidate.get("_representative_frames") or []
                            )
                            if str(value).strip()
                        ] or [Path(str(candidate["_representative_frame"]))]
                        next_frame = frame_index + 1
                        if next_frame >= len(frame_paths):
                            if not getattr(
                                self.vlm_backend,
                                "semantic_retrieval_four_attempts",
                                False,
                            ):
                                raise
                            pair_id = _pair_id(beat_id, str(llm_row["shot_id"]))
                            with transport_audit_lock:
                                transport_exhausted_pairs.add(pair_id)
                            return [], failed_hashes
                        pair_id = _pair_id(beat_id, str(llm_row["shot_id"]))
                        with transport_audit_lock:
                            frame_fallbacks.append(
                                {
                                    "pair_id": pair_id,
                                    "failed_frame_sha256": _image_identity(
                                        pair_id, frame_paths[frame_index]
                                    )["sha256"],
                                    "fallback_frame_sha256": _image_identity(
                                        pair_id, frame_paths[next_frame]
                                    )["sha256"],
                                    "fallback_frame_index": next_frame,
                                    "reason": _safe_error(exc),
                                }
                            )
                        fallback, fallback_hashes = invoke_subbatch(
                            rows,
                            request_batch_id=(
                                f"{batch_id}:transport:{split_path}F{next_frame}"
                            ),
                            split_path=f"{split_path}F{next_frame}",
                            frame_index=next_frame,
                        )
                        return fallback, {
                            name: list(failed_hashes[name])
                            + list(fallback_hashes[name])
                            for name in failed_hashes
                        }
                    midpoint = (len(rows) + 1) // 2
                    left_rows = rows[:midpoint]
                    right_rows = rows[midpoint:]
                    with transport_audit_lock:
                        transport_splits.append(
                            {
                                "request_batch_id": request_batch_id,
                                "split_path": split_path or "root",
                                "candidate_pair_ids": sub_pair_ids,
                                "left_count": len(left_rows),
                                "right_count": len(right_rows),
                                "reason": _safe_error(exc),
                            }
                        )
                    split_work = (
                        (left_rows, f"{batch_id}:transport:{split_path}L", f"{split_path}L"),
                        (right_rows, f"{batch_id}:transport:{split_path}R", f"{split_path}R"),
                    )
                    (left, left_hashes), (right, right_hashes) = _bounded_ordered_map(
                        split_work,
                        lambda item: invoke_subbatch(
                            item[0], request_batch_id=item[1], split_path=item[2]
                        ),
                        max_workers=2,
                        thread_name_prefix="sol-vlm-transport-split",
                    )
                    return left + right, {
                        name: list(failed_hashes[name])
                        + list(left_hashes[name])
                        + list(right_hashes[name])
                        for name in failed_hashes
                    }
            return (
                [dict(row) for row in result["candidates"]],
                self._backend_hashes(backend_rows),
            )

        if remaining:
            initial_candidates, initial_hashes = invoke_subbatch(
                remaining,
                request_batch_id=batch_id,
                split_path="",
            )
            for row in initial_candidates:
                pair_id = _pair_id(str(row["beat_id"]), str(row["shot_id"]))
                initial_rows.setdefault(pair_id, []).append(dict(row))
        for beat_id, llm_row, candidate in remaining:
            shot_id = str(llm_row["shot_id"])
            pair_id = _pair_id(beat_id, shot_id)
            if pair_id in transport_exhausted_pairs:
                failed_pairs.add(pair_id)
                rejected.setdefault(beat_id, []).append({
                    "shot_id": shot_id,
                    "reason": "VLM requests exhausted for every representative frame",
                })
                validation_audit.append({
                    "candidate_id": pair_id,
                    "beat_id": beat_id,
                    "batch_id": batch_id,
                    "initial_failure": "VLM transport or domain validation exhausted",
                    "targeted_repair_count": 0,
                    "final_disposition": "transport_exhausted_excluded",
                    "excluded": True,
                })
                continue
            observed = initial_rows.get(pair_id, [])
            initial_failure: str | None = None
            visual: dict[str, Any] | None = None
            if len(observed) != 1:
                initial_failure = (
                    "candidate missing from VLM batch"
                    if not observed
                    else "candidate duplicated in VLM batch"
                )
            else:
                try:
                    validate_visual_candidate_domain(
                        observed[0], beat_id=beat_id, shot_id=shot_id
                    )
                    visual = dict(observed[0])
                except Exception as exc:
                    initial_failure = _safe_error(exc)
            repair_hashes = {"request_sha256": [], "response_sha256": []}
            repair_count = 0
            disposition = "initial_valid"
            if visual is None:
                repair_count = 1
                repair_payload = {
                    "schema_version": SEMANTIC_RETRIEVAL_SCHEMA_VERSION,
                    "vlm_schema_version": VLM_EVIDENCE_SCHEMA_VERSION,
                    "prompt_version": CHAPTER_VISUAL_REPAIR_PROMPT_VERSION,
                    "candidate_pair": {
                        "beat_id": beat_id,
                        "shot_id": shot_id,
                        "frame_label": pair_id,
                        "query_context": _compact_visual_context(contexts[beat_id]),
                        "candidate": _visual_candidate(candidate),
                    },
                    "initial_validation_error": initial_failure,
                }
                repair_image = (
                    pair_id,
                    Path(str(candidate["_representative_frame"])),
                )
                with _capture_backend_audits(self.vlm_backend) as repair_rows:
                    try:
                        repair_result = self._invoker.invoke(
                            backend=self.vlm_backend,
                            namespace="chapter-vlm-candidate-repair-v2",
                            task="semantic_chapter_visual_evidence_repair",
                            prompt_version=CHAPTER_VISUAL_REPAIR_PROMPT_VERSION,
                            system_prompt=CHAPTER_VISUAL_REPAIR_SYSTEM_PROMPT,
                            user_payload=repair_payload,
                            response_schema=visual_candidate_response_schema(),
                            candidate_ids=[pair_id],
                            domain_validator=lambda output, b=beat_id, s=shot_id: (
                                validate_visual_candidate_domain(
                                    output["candidate"], beat_id=b, shot_id=s
                                )
                            ),
                            images=[repair_image],
                            domain_attempt_limit=1,
                            cache_result=False,
                        )
                        visual = dict(repair_result["candidate"])
                        disposition = "targeted_repair_valid"
                    except SemanticRetrievalDomainError:
                        disposition = "validation_failed_excluded"
                    except SemanticRetrievalError:
                        if not getattr(
                            self.vlm_backend,
                            "semantic_retrieval_four_attempts",
                            False,
                        ):
                            raise
                        disposition = "validation_failed_excluded"
                repair_hashes = self._backend_hashes(repair_rows)
            canonical_key = None
            excluded = visual is None
            if excluded:
                failed_pairs.add(pair_id)
                rejected.setdefault(beat_id, []).append(
                    {
                        "shot_id": shot_id,
                        "reason": (
                            "VLM candidate validation_failed after one targeted "
                            "repair; conservatively excluded"
                        ),
                    }
                )
            else:
                canonical_key = self._store_visual_item(
                    row=visual,
                    beat_id=beat_id,
                    llm_row=llm_row,
                    candidate=candidate,
                    query_context=contexts[beat_id],
                )
                resolved[pair_id] = visual
            validation_audit.append(
                {
                    "candidate_id": shot_id,
                    "beat_id": beat_id,
                    "pair_id": pair_id,
                    "batch_id": batch_id,
                    "initial_failure": initial_failure,
                    "targeted_repair_count": repair_count,
                    "final_disposition": disposition,
                    "request_sha256": initial_hashes["request_sha256"],
                    "response_sha256": initial_hashes["response_sha256"],
                    "repair_request_sha256": repair_hashes["request_sha256"],
                    "repair_response_sha256": repair_hashes["response_sha256"],
                    "canonical_input_sha256": canonical_key,
                    "excluded": excluded,
                }
            )

        transport_splits.sort(key=lambda row: str(row["split_path"]))
        frame_fallbacks.sort(
            key=lambda row: (str(row["pair_id"]), int(row["fallback_frame_index"]))
        )
        for pair_id, visual in resolved.items():
            beat_id, llm_row, candidate = by_pair[pair_id]
            shot_id = str(llm_row["shot_id"])
            beat_type, requirement, allowed = _support_policy(contexts[beat_id])
            support_mode = str(visual["support_mode"])
            if not _visual_support_passes(
                visual,
                allowed_support_modes=allowed,
                config=self.config,
            ):
                rejected.setdefault(beat_id, []).append(
                    {
                        "shot_id": shot_id,
                        "reason": (
                            f"VLM support rejected for {beat_type}/{requirement} "
                            f"with mode {support_mode!r}: "
                            + "; ".join(str(value) for value in visual["evidence"])
                        ),
                    }
                )
                continue
            verified.setdefault(beat_id, []).append(
                _verified_candidate(
                    candidate=candidate,
                    llm_row=llm_row,
                    visual=visual,
                )
            )
        return {
            "verified": verified,
            "rejected": rejected,
            "validation_audit": validation_audit,
            "failed_pairs": failed_pairs,
            "batch_audit": {
                "batch_id": batch_id,
                "candidate_pair_ids": pair_ids,
                "canonical_item_count": len(resolved),
                "validation_failed_count": len(pair_ids) - len(resolved),
                "initial_request_sha256": initial_hashes["request_sha256"],
                "initial_response_sha256": initial_hashes["response_sha256"],
                "transport_split_count": len(transport_splits),
                "transport_splits": transport_splits,
                "transport_frame_fallback_count": len(frame_fallbacks),
                "transport_frame_fallbacks": frame_fallbacks,
                "transport_exhausted_pair_ids": sorted(transport_exhausted_pairs),
                "request_concurrency": {
                    "mode": "bounded_ordered_http",
                    "maximum_workers": self.config.max_concurrent_requests,
                },
            },
        }

    def _verify_chapter_top_k(
        self,
        *,
        chapters: Sequence[Sequence[str]],
        affected_beat_ids: set[str],
        contexts: Mapping[str, Mapping[str, Any]],
        candidates_by_beat: Mapping[str, Mapping[str, Mapping[str, Any]]],
        metadata_by_beat: Mapping[str, Sequence[Mapping[str, Any]]],
        already_verified: Mapping[str, Mapping[str, Mapping[str, Any]]],
        expansion_round: int,
        vlm_top_k: int | None = None,
        visual_batch_size_override: int | None = None,
    ) -> tuple[
        dict[str, list[dict[str, Any]]],
        dict[str, list[dict[str, str]]],
        list[dict[str, Any]],
    ]:
        active_top_k = self.config.vlm_top_k if vlm_top_k is None else vlm_top_k
        if active_top_k <= 0:
            raise ValueError("semantic VLM top-k must be positive")
        batch_size = (
            self.config.chapter_vlm_batch_size
            if visual_batch_size_override is None
            else visual_batch_size_override
        )
        work: list[
            tuple[
                str,
                str,
                int,
                Sequence[tuple[str, Mapping[str, Any], Mapping[str, Any]]],
                Mapping[str, Mapping[str, Any]],
            ]
        ] = []
        for chapter_index, chapter in enumerate(chapters, start=1):
            pairs: list[tuple[str, Mapping[str, Any], Mapping[str, Any]]] = []
            for beat_id in chapter:
                if beat_id not in affected_beat_ids:
                    continue
                prior_ids = set(already_verified.get(beat_id, {}))
                unseen = [
                    dict(row)
                    for row in metadata_by_beat.get(beat_id, [])
                    if str(row["shot_id"]) not in prior_ids
                    and _pair_id(beat_id, str(row["shot_id"]))
                    not in self.validation_failed_pairs
                ][:active_top_k]
                for llm_row in unseen:
                    candidate = dict(
                        candidates_by_beat[beat_id][str(llm_row["shot_id"])]
                    )
                    candidate["_metadata_support_mode"] = str(
                        llm_row["support_mode"]
                    )
                    candidate["_metadata_support_explanation"] = str(
                        llm_row["support_explanation"]
                    )
                    pairs.append((beat_id, llm_row, candidate))
            chapter_id = f"chapter_{chapter_index:03d}"
            for offset in range(0, len(pairs), batch_size):
                batch = pairs[offset : offset + batch_size]
                if not batch:
                    continue
                number = offset // batch_size + 1
                work.append(
                    (
                        f"{chapter_id}:visual:r{expansion_round:02d}:b{number:03d}",
                        chapter_id,
                        expansion_round,
                        batch,
                        contexts,
                    )
                )
        outcomes = _bounded_ordered_map(
            work,
            self._verify_one_chapter_visual_batch,
            max_workers=self.config.max_concurrent_requests,
            thread_name_prefix="sol-vlm-candidate-batch",
        )
        verified = {beat_id: [] for beat_id in affected_beat_ids}
        rejected = {beat_id: [] for beat_id in affected_beat_ids}
        audits: list[dict[str, Any]] = []
        for outcome in outcomes:
            self.validation_failed_pairs.update(outcome["failed_pairs"])
            self.candidate_validation_audit.extend(outcome["validation_audit"])
            for beat_id, rows in outcome["verified"].items():
                verified.setdefault(beat_id, []).extend(rows)
            for beat_id, rows in outcome["rejected"].items():
                rejected.setdefault(beat_id, []).extend(rows)
            batch_row = dict(outcome["batch_audit"])
            audits.append(batch_row)
            if (
                int(batch_row["transport_split_count"]) > 0
                or int(batch_row["transport_frame_fallback_count"]) > 0
            ):
                recovered = {
                    "schema_version": "1.0.0",
                    "status": "recovered_by_transport_adaptation",
                    "task": "semantic_chapter_visual_evidence",
                    "batch_id": batch_row["batch_id"],
                    "candidate_pair_ids": batch_row["candidate_pair_ids"],
                    "transport_splits": batch_row["transport_splits"],
                    "transport_frame_fallbacks": batch_row[
                        "transport_frame_fallbacks"
                    ],
                    "budget": self.call_budget.snapshot(),
                }
                recovered["fingerprint"] = _sha256_json(recovered)
                _write_json_atomic(
                    self.artifact_root / "semantic_transport_failure_latest.json",
                    recovered,
                )
            self._write_candidate_validation_audit()
        for rows in verified.values():
            rows.sort(key=lambda row: (-float(row["score"]), str(row["shot_id"])))
        return verified, rejected, audits

    def retrieve(
        self,
        transcript: Mapping[str, Any] | Transcript,
        narrative_beats: Mapping[str, Any] | NarrativeBeatDocument,
        shot_catalog: Mapping[str, Any],
        *,
        user_instruction: str,
        beat_audio_map: Mapping[str, Any],
        top_k: int,
        source_catalog: str,
    ) -> tuple[dict[str, Any], dict[str, Any]]:
        transcript_doc = (
            transcript if isinstance(transcript, Transcript) else Transcript.from_dict(transcript)
        )
        beats_doc = (
            narrative_beats
            if isinstance(narrative_beats, NarrativeBeatDocument)
            else NarrativeBeatDocument.from_dict(narrative_beats)
        )
        instruction = str(user_instruction).strip()
        if not instruction:
            raise ValueError("semantic production retrieval requires user_instruction")
        if top_k <= 0:
            raise ValueError("semantic production retrieval top_k must be positive")
        minimum_durations = _minimum_durations(beat_audio_map, beats_doc)
        validate_sentence_boundaries(
            transcript_doc,
            beats_doc,
            beat_audio_map,
            tolerance_seconds=self.config.sentence_boundary_tolerance_seconds,
        )
        catalog_rows = _catalog_rows(shot_catalog)
        source_aligned_baseline = build_source_aligned_baseline_options(
            beats_doc,
            beat_audio_map,
            shot_catalog,
        )
        source_aligned_baselines_by_beat = baseline_components_by_beat(
            source_aligned_baseline
        )
        all_beats = list(beats_doc.beats)
        beat_ids = [beat.beat_id for beat in all_beats]
        if len(beat_ids) != len(set(beat_ids)):
            raise SemanticRetrievalError("narrative beat IDs must be unique before ranking")
        budget_estimate = estimate_semantic_call_budget(
            shot_count=len(catalog_rows), beat_count=len(all_beats), config=self.config
        )
        if not budget_estimate["feasible"]:
            raise PlannedBudgetInfeasible(
                planned=int(budget_estimate["calls"]["worst_case"]),
                limit=self.config.semantic_call_limit,
                scope="semantic_retrieval",
            )
        chapters = _chapter_beat_ids(beat_ids, self.config.chapter_size)
        audio_rows = _beat_audio_rows(beat_audio_map, beat_ids)
        accepted_by_beat: dict[str, list[dict[str, Any]]] = {}
        accepted_lookup: dict[str, dict[str, dict[str, Any]]] = {}
        hard_rejected_by_beat: dict[str, list[dict[str, str]]] = {}
        contexts: dict[str, dict[str, Any]] = {}
        for index, beat in enumerate(all_beats):
            accepted, hard_rejected = _filter_shot_candidates(
                catalog_rows,
                shot_catalog=shot_catalog,
                transcript=transcript_doc,
                beat=beat,
                minimum_duration=0.0,
                selected=(),
                config=self.config,
                allow_source_reuse=_source_reuse_allowed(beats_doc, beat.beat_id),
                allow_empty=True,
            )
            _attach_candidate_overlap_information(accepted)
            accepted_by_beat[beat.beat_id] = accepted
            accepted_lookup[beat.beat_id] = {
                _candidate_id(row): dict(row) for row in accepted
            }
            hard_rejected_by_beat[beat.beat_id] = hard_rejected
            contexts[beat.beat_id] = _query_context(
                instruction=instruction,
                beats=beats_doc,
                beat=beat,
                beat_index=index,
                minimum_duration=minimum_durations[beat.beat_id],
                selected=(),
            )
        routed_by_beat, routing_audit = self._route_shots_once(
            beats=all_beats,
            chapters=chapters,
            eligible_by_beat=accepted_by_beat,
        )
        pools_by_beat: dict[str, list[dict[str, Any]]] = {}
        anchor_audit: dict[str, list[dict[str, Any]]] = {}
        for beat_id in beat_ids:
            anchors = _source_asr_anchors(
                accepted_by_beat[beat_id],
                audio_row=audio_rows[beat_id],
                window_seconds=self.config.source_anchor_window_seconds,
                limit=self.config.source_anchor_limit,
            )
            anchor_audit[beat_id] = [
                {
                    "shot_id": str(row["shot_id"]),
                    "anchor_kind": str(row["anchor_kind"]),
                    "overlap_seconds": row["overlap_seconds"],
                    "distance_seconds": row["distance_seconds"],
                }
                for row in anchors
            ]
            pools_by_beat[beat_id] = _routing_pool(
                accepted_lookup[beat_id],
                anchors=anchors,
                routed=routed_by_beat[beat_id],
                maximum_size=self.config.maximum_shortlist_size,
            )
        shortlist_history: dict[str, list[dict[str, Any]]] = {
            beat_id: [] for beat_id in beat_ids
        }
        llm_rejected_by_beat: dict[str, list[dict[str, str]]] = {
            beat_id: [] for beat_id in beat_ids
        }
        vlm_rejected_by_beat: dict[str, list[dict[str, str]]] = {
            beat_id: [] for beat_id in beat_ids
        }
        rerank_batches: list[dict[str, Any]] = []
        visual_batches: list[dict[str, Any]] = []
        verified_by_beat: dict[str, dict[str, dict[str, Any]]] = {
            beat_id: {} for beat_id in beat_ids
        }

        def evaluate_round(affected: set[str], expansion_round: int) -> None:
            shortlist_size = min(
                self.config.maximum_shortlist_size,
                self.config.initial_shortlist_size
                + expansion_round * self.config.expansion_batch_size,
            )
            shortlists = {
                beat_id: pools_by_beat[beat_id][:shortlist_size]
                for beat_id in affected
            }
            for beat_id in sorted(affected):
                shortlist_history[beat_id].append(
                    {
                        "expansion_round": expansion_round,
                        "limit": shortlist_size,
                        "candidate_ids": [
                            _candidate_id(row) for row in shortlists[beat_id]
                        ],
                    }
                )
            metadata, rejected, rerank_audit = self._rerank_beat_batches(
                chapters=chapters,
                affected_beat_ids=affected,
                contexts=contexts,
                shortlist_by_beat=shortlists,
                expansion_round=expansion_round,
            )
            rerank_batches.extend(rerank_audit)
            for beat_id, rows in rejected.items():
                llm_rejected_by_beat[beat_id].extend(rows)
            new_verified, visual_rejected, visual_audit = self._verify_chapter_top_k(
                chapters=chapters,
                affected_beat_ids=affected,
                contexts=contexts,
                candidates_by_beat=accepted_lookup,
                metadata_by_beat=metadata,
                already_verified=verified_by_beat,
                expansion_round=expansion_round,
            )
            visual_batches.extend(visual_audit)
            for beat_id, rows in visual_rejected.items():
                vlm_rejected_by_beat[beat_id].extend(rows)
            for beat_id, rows in new_verified.items():
                for row in rows:
                    verified_by_beat[beat_id][str(row["shot_id"])] = dict(row)

        evaluate_round(set(beat_ids), 0)
        candidates_by_beat: dict[str, list[dict[str, Any]]] = {}

        def refresh_candidates() -> None:
            for beat_id in beat_ids:
                rows = list(verified_by_beat[beat_id].values())
                rows.sort(key=lambda row: (-float(row["score"]), str(row["shot_id"])))
                candidates_by_beat[beat_id] = rows

        refresh_candidates()
        allow_reuse = beats_doc.planner.get("allow_source_reuse_beat_ids")
        beat_contract = [
            {
                "beat_id": beat.beat_id,
                "beat_type": beat.type,
                "visual_support_requirement": beat.visual_support_requirement,
            }
            for beat in all_beats
        ]
        expansion_history: list[dict[str, Any]] = []
        last_error: GlobalCandidateAssignmentError | None = None
        for expansion_round in range(0, self.config.max_expansion_rounds + 1):
            try:
                assignments, assignment_diagnostics = solve_global_candidate_assignment(
                    beat_contract,
                    candidates_by_beat,
                    minimum_durations,
                    source_overlap_ratio=self.config.source_overlap_ratio,
                    transcript_duplicate_ratio=self.config.transcript_duplicate_ratio,
                    allow_source_reuse_beat_ids=(
                        [str(value) for value in allow_reuse]
                        if isinstance(allow_reuse, list)
                        else ()
                    ),
                    source_aligned_baselines_by_beat=(
                        source_aligned_baselines_by_beat
                    ),
                    config=GlobalCandidateAssignmentConfig(
                        max_compound_shots=self.config.max_compound_shots,
                        max_search_states=self.config.max_assignment_states,
                    ),
                )
                assignment_diagnostics["expansion_history"] = _json_clone(
                    expansion_history
                )
                assignment_diagnostics["routing_rescan_count"] = 0
                break
            except GlobalCandidateAssignmentError as exc:
                last_error = exc
                affected = _affected_beats_from_assignment_failure(
                    exc.diagnostics, beat_ids
                )
                next_limit = min(
                    self.config.maximum_shortlist_size,
                    self.config.initial_shortlist_size
                    + (expansion_round + 1) * self.config.expansion_batch_size,
                )
                expandable = {
                    beat_id
                    for beat_id in affected
                    if len(shortlist_history[beat_id][-1]["candidate_ids"])
                    < min(next_limit, len(pools_by_beat[beat_id]))
                }
                expansion_history.append(
                    {
                        "after_assignment_attempt": expansion_round + 1,
                        "affected_beat_ids": sorted(affected),
                        "expanded_beat_ids": sorted(expandable),
                        "next_shortlist_limit": next_limit,
                        "routing_rescanned": False,
                    }
                )
                if expansion_round >= self.config.max_expansion_rounds or not expandable:
                    diagnostics = _json_clone(exc.diagnostics)
                    diagnostics.update(
                        {
                            "expansion_history": _json_clone(expansion_history),
                            "maximum_expansion_rounds": self.config.max_expansion_rounds,
                            "routing_rescan_count": 0,
                            "stop_reason": (
                                "maximum_demand_expansion_rounds_reached"
                                if expansion_round >= self.config.max_expansion_rounds
                                else "affected_beats_have_no_unseen_routed_candidates"
                            ),
                        }
                    )
                    self.last_assignment_diagnostics = diagnostics
                    self._write_usage_checkpoint()
                    raise GlobalCandidateAssignmentError(diagnostics) from exc
                evaluate_round(expandable, expansion_round + 1)
                refresh_candidates()
        else:
            assert last_error is not None
            raise last_error
        self.last_assignment_diagnostics = _json_clone(assignment_diagnostics)
        candidate_beats: list[dict[str, Any]] = []
        rerank_by_beat = {
            beat_id: [row for row in rerank_batches if beat_id in row["beat_ids"]]
            for beat_id in beat_ids
        }
        visual_by_beat = {
            beat_id: [
                row
                for row in visual_batches
                if any(value.startswith(f"{beat_id}::") for value in row["candidate_pair_ids"])
            ]
            for beat_id in beat_ids
        }
        for beat in all_beats:
            beat_id = beat.beat_id
            candidate_beats.append(
                {
                    "beat_id": beat_id,
                    "beat_type": beat.type,
                    "visual_support_requirement": beat.visual_support_requirement,
                    "query_id": f"semantic:{beat_id}",
                    "query": beat.text,
                    "minimum_duration": minimum_durations[beat_id],
                    "hard_filter": {
                        "input_candidate_count": len(catalog_rows),
                        "accepted_candidate_ids": [
                            _candidate_id(row) for row in accepted_by_beat[beat_id]
                        ],
                        "rejected_candidates": hard_rejected_by_beat[beat_id],
                    },
                    "source_asr_anchors": anchor_audit[beat_id],
                    "routing_candidate_ids": [
                        _candidate_id(row) for row in pools_by_beat[beat_id]
                    ],
                    "hierarchy": {
                        "strategy": "global_shot_routing_then_chapter_rerank",
                        "shot_chunks_routed_once": True,
                        "shortlist_history": shortlist_history[beat_id],
                        "rerank_batches": rerank_by_beat[beat_id],
                        "visual_batches": visual_by_beat[beat_id],
                    },
                    "llm_rejected_candidates": llm_rejected_by_beat[beat_id],
                    "vlm_rejected_candidates": vlm_rejected_by_beat[beat_id],
                    "global_constraint_rejections": [],
                    "candidates": candidates_by_beat[beat_id][:top_k],
                }
            )
        assignment_by_beat = {row["beat_id"]: row for row in assignments}
        alignments: list[dict[str, Any]] = []
        for beat, candidate_beat in zip(all_beats, candidate_beats):
            assignment = assignment_by_beat[beat.beat_id]
            candidate_beat["global_assignment"] = _json_clone(assignment)
            evidence = [
                str(item.get("support_explanation") or "")
                for item in assignment["selected_shots"]
            ]
            alignments.append(
                {
                    "beat_id": beat.beat_id,
                    "query": beat.text,
                    "selected_shot": assignment["selected_shot"],
                    "selected_component_id": assignment.get("selected_component_id"),
                    "selected_shots": _json_clone(assignment["selected_shots"]),
                    "compound": assignment["compound"],
                    "option_kind": assignment["option_kind"],
                    "source_aligned_baseline": assignment[
                        "source_aligned_baseline"
                    ],
                    "support_composition": list(assignment["support_composition"]),
                    "required_duration": assignment["required_duration"],
                    "available_duration": assignment["available_duration"],
                    "confidence": assignment["assignment_score"],
                    "explanation": "; ".join(value for value in evidence if value),
                    "ranked_candidates": candidate_beat["candidates"],
                }
            )
        candidates_document = {
            "schema_version": SEMANTIC_RETRIEVAL_SCHEMA_VERSION,
            "retrieval_backend": self.name,
            "source_catalog": source_catalog,
            "top_k": top_k,
            "provider_identity": self.identity(),
            "cache": {"hits": self.cache_hits, "misses": self.cache_misses},
            "call_budget_estimate": _json_clone(budget_estimate),
            "call_budget_runtime": self.call_budget.snapshot(),
            "routing": {
                "prompt_version": SHOT_ROUTING_PROMPT_VERSION,
                "chunk_count": routing_audit["chunk_count"],
                "shot_count_routed": routing_audit["shot_count_routed"],
                "each_shot_chunk_routed_once": True,
                "routing_rescan_count": 0,
            },
            "audit_records": [_json_clone(row) for row in self.audit_records],
            "embedding_call_count": 0,
            "legacy_retrieval_artifacts_reused": False,
            "source_aligned_baseline": _json_clone(source_aligned_baseline),
            "global_assignment": _json_clone(assignment_diagnostics),
            "beats": candidate_beats,
        }
        alignment_document = {
            "schema_version": SEMANTIC_RETRIEVAL_SCHEMA_VERSION,
            "source_beats": "narrative_beats.json",
            "source_candidates": "candidate_shots.json",
            "source_catalog": source_catalog,
            "planner": {
                "name": self.name,
                "global_constraints": [
                    "no_significant_source_interval_overlap",
                    "no_highly_duplicate_transcript",
                    "no_repeated_completed_beat",
                    "conditional_visual_support_policy_required",
                    "direct_evidence_and_speaker_attribution_are_quality_preferences",
                    "source_aligned_original_is_a_local_provenance_baseline",
                    "compound_duration_coverage_required",
                    "sentence_boundary_validated",
                ],
                "embedding_similarity_used": False,
                "assignment": _json_clone(assignment_diagnostics),
            },
            "alignments": alignments,
        }
        validate_semantic_ranking_artifact(candidates_document)
        self._write_usage_checkpoint()
        return candidates_document, alignment_document


def prepare_production_semantic_query(
    transcript: Mapping[str, Any] | Transcript,
    narrative_beats: Mapping[str, Any] | NarrativeBeatDocument,
    shot_catalog: Mapping[str, Any],
    *,
    beat_id: str,
    user_instruction: str,
    minimum_duration: float = 0.0,
    selected: Sequence[Mapping[str, Any]] = (),
    config: SemanticCandidateRankerConfig | None = None,
    allow_source_reuse: bool = True,
) -> tuple[dict[str, Any], list[dict[str, Any]], list[dict[str, str]]]:
    """Expose the production hard-filter/query projection without running assignment.

    Multi-source production calls this once per resolved source, then delegates the
    unchanged LLM/VLM listwise work to ``SemanticCandidateRanker.rank_query``.  The
    single-source ``retrieve`` API and its assignment behavior remain unchanged.
    """

    transcript_doc = (
        transcript if isinstance(transcript, Transcript) else Transcript.from_dict(transcript)
    )
    beats_doc = (
        narrative_beats
        if isinstance(narrative_beats, NarrativeBeatDocument)
        else NarrativeBeatDocument.from_dict(narrative_beats)
    )
    instruction = str(user_instruction).strip()
    if not instruction:
        raise ValueError("semantic production query preparation requires user_instruction")
    if minimum_duration < 0:
        raise ValueError("semantic production minimum_duration must not be negative")
    matches = [
        (index, beat)
        for index, beat in enumerate(beats_doc.beats)
        if beat.beat_id == beat_id
    ]
    if len(matches) != 1:
        raise ValueError(f"semantic production beat_id must resolve exactly once: {beat_id}")
    index, beat = matches[0]
    active_config = config or SemanticCandidateRankerConfig()
    active_config.validate()
    accepted, rejected = _filter_shot_candidates(
        _catalog_rows(shot_catalog),
        shot_catalog=shot_catalog,
        transcript=transcript_doc,
        beat=beat,
        minimum_duration=minimum_duration,
        selected=selected,
        config=active_config,
        allow_source_reuse=allow_source_reuse,
        allow_empty=True,
    )
    _attach_candidate_overlap_information(accepted)
    context = _query_context(
        instruction=instruction,
        beats=beats_doc,
        beat=beat,
        beat_index=index,
        minimum_duration=minimum_duration,
        selected=selected,
    )
    return context, accepted, rejected


def validate_shot_routing_domain(
    result: Mapping[str, Any],
    *,
    routing_id: str,
    shot_ids: Sequence[str],
    beat_ids: Sequence[str],
    maximum_routes_per_shot: int,
) -> None:
    if str(result.get("routing_id") or "") != routing_id:
        raise SemanticRetrievalDomainError("routing_id mismatch")
    rows = result.get("shots")
    if not isinstance(rows, list):
        raise SemanticRetrievalDomainError("routing shots array is required")
    observed = [str(row.get("shot_id") or "") for row in rows if isinstance(row, Mapping)]
    if len(observed) != len(shot_ids) or len(observed) != len(set(observed)):
        raise SemanticRetrievalDomainError("routing shot identity coverage is not exact")
    if set(observed) != set(shot_ids):
        raise SemanticRetrievalDomainError("routing contains unknown or missing shot IDs")
    allowed_beats = set(beat_ids)
    for row in rows:
        if not isinstance(row, Mapping):
            raise SemanticRetrievalDomainError("routing shot entries must be objects")
        routes = row.get("routes")
        if not isinstance(routes, list) or len(routes) > maximum_routes_per_shot:
            raise SemanticRetrievalDomainError("routing route count exceeds the configured limit")
        unrelated = row.get("unrelated")
        if not isinstance(unrelated, bool) or unrelated != (len(routes) == 0):
            raise SemanticRetrievalDomainError("routing unrelated flag is inconsistent")
        routed_beats = [
            str(route.get("beat_id") or "")
            for route in routes
            if isinstance(route, Mapping)
        ]
        if len(routed_beats) != len(routes) or len(routed_beats) != len(set(routed_beats)):
            raise SemanticRetrievalDomainError("routing beat IDs must be unique per shot")
        if not set(routed_beats) <= allowed_beats:
            raise SemanticRetrievalDomainError("routing contains unknown beat IDs")
        for route in routes:
            score = route.get("routing_score")
            if (
                isinstance(score, bool)
                or not isinstance(score, (int, float))
                or not math.isfinite(float(score))
                or not 0.0 <= float(score) <= 1.0
            ):
                raise SemanticRetrievalDomainError("routing_score must be finite in [0, 1]")


def validate_chapter_rerank_domain(
    result: Mapping[str, Any],
    *,
    batch_id: str,
    candidate_ids_by_beat: Mapping[str, Sequence[str]],
) -> None:
    if str(result.get("batch_id") or "") != batch_id:
        raise SemanticRetrievalDomainError("chapter rerank batch_id mismatch")
    rows = result.get("beats")
    if not isinstance(rows, list):
        raise SemanticRetrievalDomainError("chapter rerank beats array is required")
    observed = [str(row.get("beat_id") or "") for row in rows if isinstance(row, Mapping)]
    if len(observed) != len(candidate_ids_by_beat) or len(observed) != len(set(observed)):
        raise SemanticRetrievalDomainError("chapter rerank beat coverage is not exact")
    if set(observed) != set(candidate_ids_by_beat):
        raise SemanticRetrievalDomainError("chapter rerank contains unknown or missing beats")
    for row in rows:
        beat_id = str(row["beat_id"])
        validate_ranking_domain(
            {"query_id": beat_id, **dict(row)},
            query_id=beat_id,
            candidate_ids=candidate_ids_by_beat[beat_id],
        )


def validate_chapter_visual_domain(
    result: Mapping[str, Any], *, batch_id: str, pair_ids: Sequence[str]
) -> None:
    if str(result.get("batch_id") or "") != batch_id:
        raise SemanticRetrievalDomainError("chapter visual batch_id mismatch")
    rows = result.get("candidates")
    if not isinstance(rows, list):
        raise SemanticRetrievalDomainError("chapter visual candidates are required")
    observed: list[str] = []
    for row in rows:
        if not isinstance(row, Mapping):
            raise SemanticRetrievalDomainError("chapter visual rows must be objects")
        observed.append(_pair_id(str(row.get("beat_id") or ""), str(row.get("shot_id") or "")))
    if len(observed) != len(pair_ids) or len(observed) != len(set(observed)):
        raise SemanticRetrievalDomainError("chapter visual pair coverage is not exact")
    if set(observed) != set(pair_ids):
        raise SemanticRetrievalDomainError("chapter visual contains unknown or missing pairs")
    for row in rows:
        validate_visual_evidence_domain(
            {"query_id": batch_id, "candidates": [{k: v for k, v in row.items() if k != "beat_id"}]},
            query_id=batch_id,
            candidate_ids=[str(row["shot_id"])],
        )


def validate_chapter_visual_batch_envelope(
    result: Mapping[str, Any], *, batch_id: str
) -> None:
    """Validate only the strict batch envelope; candidate semantics are isolated later."""
    if str(result.get("batch_id") or "") != batch_id:
        raise SemanticRetrievalDomainError("chapter visual batch_id mismatch")
    rows = result.get("candidates")
    if not isinstance(rows, list):
        raise SemanticRetrievalDomainError("chapter visual candidates are required")


def validate_legacy_chapter_visual_domain(
    result: Mapping[str, Any], *, batch_id: str, pair_ids: Sequence[str]
) -> None:
    if str(result.get("batch_id") or "") != batch_id:
        raise SemanticRetrievalDomainError("legacy chapter visual batch_id mismatch")
    rows = result.get("candidates")
    if not isinstance(rows, list):
        raise SemanticRetrievalDomainError("legacy chapter visual candidates are required")
    observed = [
        _pair_id(str(row.get("beat_id") or ""), str(row.get("shot_id") or ""))
        for row in rows
        if isinstance(row, Mapping)
    ]
    if len(observed) != len(pair_ids) or len(observed) != len(set(observed)):
        raise SemanticRetrievalDomainError("legacy chapter visual pair coverage is not exact")
    if set(observed) != set(pair_ids):
        raise SemanticRetrievalDomainError(
            "legacy chapter visual contains unknown or missing pairs"
        )
    for row in rows:
        if not isinstance(row, Mapping):
            raise SemanticRetrievalDomainError("legacy chapter visual row must be an object")
        canonical = canonicalize_legacy_visual_candidate(row)
        validate_visual_candidate_domain(
            canonical,
            beat_id=str(row["beat_id"]),
            shot_id=str(row["shot_id"]),
        )


def direct_visual_evidence_from_support_mode(support_mode: str) -> bool:
    """Derive the legacy direct-evidence boolean from the sole support relationship."""
    mode = str(support_mode).strip()
    if mode not in SUPPORT_MODES:
        raise SemanticRetrievalDomainError(f"illegal visual support_mode: {mode!r}")
    return mode == "direct_evidence"


def canonicalize_legacy_visual_candidate(
    row: Mapping[str, Any],
) -> dict[str, Any]:
    """Migrate only a v1 row whose redundant boolean agrees with support_mode."""
    result = dict(row)
    support_mode = str(result.get("support_mode") or "")
    expected = direct_visual_evidence_from_support_mode(support_mode)
    legacy = result.get("direct_visual_evidence")
    if not isinstance(legacy, bool) or legacy != expected:
        raise SemanticRetrievalDomainError(
            f"legacy direct_visual_evidence is inconsistent with support_mode for "
            f"{result.get('shot_id') or 'unknown'}"
        )
    result.pop("direct_visual_evidence", None)
    return result


def validate_visual_candidate_domain(
    row: Mapping[str, Any], *, beat_id: str, shot_id: str
) -> None:
    if str(row.get("beat_id") or "") != beat_id or str(row.get("shot_id") or "") != shot_id:
        raise SemanticRetrievalDomainError(
            f"visual candidate identity mismatch for {beat_id}::{shot_id}"
        )
    validate_visual_evidence_domain(
        {
            "query_id": beat_id,
            "candidates": [{k: v for k, v in row.items() if k != "beat_id"}],
        },
        query_id=beat_id,
        candidate_ids=[shot_id],
    )


def validate_ranking_domain(
    result: Mapping[str, Any],
    *,
    query_id: str,
    candidate_ids: Sequence[str],
) -> None:
    if str(result.get("query_id") or "") != query_id:
        raise SemanticRetrievalDomainError(
            f"ranking query_id mismatch: expected {query_id!r}"
        )
    expected = list(candidate_ids)
    if len(expected) != len(set(expected)):
        raise ValueError("domain validator received duplicate input candidate IDs")
    observed: list[str] = []
    ranked = result.get("ranked_candidates")
    rejected = result.get("rejected_candidates")
    if not isinstance(ranked, list) or not isinstance(rejected, list):
        raise SemanticRetrievalDomainError("ranking arrays are required")
    for row in [*ranked, *rejected]:
        if not isinstance(row, Mapping):
            raise SemanticRetrievalDomainError("ranking entries must be objects")
        observed.append(str(row.get("shot_id") or ""))
    duplicates = sorted({shot_id for shot_id in observed if observed.count(shot_id) > 1})
    unknown = sorted(set(observed) - set(expected))
    missing = sorted(set(expected) - set(observed))
    if duplicates:
        raise SemanticRetrievalDomainError(f"duplicate shot_id values: {duplicates}")
    if unknown:
        raise SemanticRetrievalDomainError(f"unknown shot_id values: {unknown}")
    if missing:
        raise SemanticRetrievalDomainError(f"missing candidate shot_id values: {missing}")
    if len(observed) != len(expected):
        raise SemanticRetrievalDomainError("candidate identity coverage is not exact")
    for row in ranked:
        for name in (
            "semantic_relevance",
            "visual_evidence",
            "narrative_fit",
            "redundancy_risk",
            "duration_fit",
        ):
            value = row.get(name)
            if isinstance(value, bool) or not isinstance(value, (int, float)):
                raise SemanticRetrievalDomainError(f"{name} must be numeric")
            if not math.isfinite(float(value)) or not 0.0 <= float(value) <= 1.0:
                raise SemanticRetrievalDomainError(f"illegal {name} score for {row['shot_id']}")
        support_mode = str(row.get("support_mode") or "")
        if support_mode not in SUPPORT_MODES:
            raise SemanticRetrievalDomainError(
                f"illegal support_mode for {row['shot_id']}: {support_mode!r}"
            )
        if support_mode in {"unsupported", "contradictory"} and row.get("decision") != "reject":
            raise SemanticRetrievalDomainError(
                f"{support_mode} candidate {row['shot_id']} must be rejected"
            )


def validate_visual_evidence_domain(
    result: Mapping[str, Any],
    *,
    query_id: str,
    candidate_ids: Sequence[str],
) -> None:
    if str(result.get("query_id") or "") != query_id:
        raise SemanticRetrievalDomainError(
            f"visual evidence query_id mismatch: expected {query_id!r}"
        )
    rows = result.get("candidates")
    if not isinstance(rows, list):
        raise SemanticRetrievalDomainError("visual evidence candidates are required")
    observed = [str(row.get("shot_id") or "") for row in rows if isinstance(row, Mapping)]
    duplicates = sorted({shot_id for shot_id in observed if observed.count(shot_id) > 1})
    unknown = sorted(set(observed) - set(candidate_ids))
    missing = sorted(set(candidate_ids) - set(observed))
    if duplicates:
        raise SemanticRetrievalDomainError(f"duplicate visual shot_id values: {duplicates}")
    if unknown:
        raise SemanticRetrievalDomainError(f"unknown visual shot_id values: {unknown}")
    if missing or len(observed) != len(candidate_ids):
        raise SemanticRetrievalDomainError(
            f"missing visual candidate shot_id values: {missing}"
        )
    for row in rows:
        if not isinstance(row, Mapping):
            raise SemanticRetrievalDomainError("visual evidence entries must be objects")
        shot_id = str(row.get("shot_id") or "")
        score = row.get("visual_evidence")
        if isinstance(score, bool) or not isinstance(score, (int, float)):
            raise SemanticRetrievalDomainError(
                f"visual_evidence must be numeric for {shot_id}"
            )
        if not math.isfinite(float(score)) or not 0.0 <= float(score) <= 1.0:
            raise SemanticRetrievalDomainError(
                f"illegal visual_evidence score for {shot_id}"
            )
        support_mode = str(row.get("support_mode") or "")
        if support_mode not in SUPPORT_MODES:
            raise SemanticRetrievalDomainError(
                f"illegal visual support_mode for {shot_id}: {support_mode!r}"
            )
        if support_mode in {"unsupported", "contradictory"} and row.get("decision") != "reject":
            raise SemanticRetrievalDomainError(
                f"visual {support_mode} candidate {shot_id} must be rejected"
            )


def validate_semantic_ranking_artifact(payload: Mapping[str, Any]) -> None:
    if payload.get("schema_version") != SEMANTIC_RETRIEVAL_SCHEMA_VERSION:
        raise ValueError("unsupported semantic retrieval schema_version")
    if payload.get("retrieval_backend") != SEMANTIC_RETRIEVAL_BACKEND:
        raise ValueError("semantic retrieval backend identity is missing")
    if payload.get("embedding_call_count") != 0:
        raise ValueError("active semantic retrieval must record zero embedding calls")
    if payload.get("legacy_retrieval_artifacts_reused") is not False:
        raise ValueError("active semantic retrieval must not reuse legacy artifacts")
    assignment = payload.get("global_assignment")
    if not isinstance(assignment, Mapping) or assignment.get("global_feasible") is not True:
        raise ValueError("semantic retrieval requires a feasible audited global assignment")
    if assignment.get("zero_legal_visual_option_beats"):
        raise ValueError("semantic retrieval contains beats without legal visual options")
    if int(assignment.get("assignments_searched", 0)) <= 0:
        raise ValueError("semantic retrieval global assignment search was not audited")
    beats = payload.get("beats")
    if not isinstance(beats, list) or not beats:
        raise ValueError("semantic retrieval artifact requires non-empty beats")
    beat_ids: list[str] = []
    for row in beats:
        if not isinstance(row, Mapping):
            raise ValueError("semantic retrieval beat entries must be objects")
        beat_id = str(row.get("beat_id") or "")
        candidates = row.get("candidates")
        if not beat_id or not isinstance(candidates, list):
            raise ValueError("every semantic retrieval beat requires a candidate list")
        ids = [
            str(candidate.get("shot_id") or "")
            for candidate in candidates
            if isinstance(candidate, Mapping)
        ]
        if len(ids) != len(candidates) or len(ids) != len(set(ids)) or not all(ids):
            raise ValueError("semantic retrieval artifact candidate IDs must be unique")
        for candidate in candidates:
            support_mode = str(candidate.get("support_mode") or "")
            if support_mode not in SUPPORT_MODES - {"unsupported", "contradictory"}:
                raise ValueError(
                    f"semantic retrieval artifact has invalid delivered support_mode: {support_mode!r}"
                )
            if not str(candidate.get("support_explanation") or "").strip():
                raise ValueError(
                    "semantic retrieval artifact candidates require support_explanation"
                )
        beat_ids.append(beat_id)
    if len(beat_ids) != len(set(beat_ids)):
        raise ValueError("semantic retrieval artifact beat IDs must be unique")


def validate_sentence_boundaries(
    transcript: Transcript,
    beats: NarrativeBeatDocument,
    beat_audio_map: Mapping[str, Any],
    *,
    tolerance_seconds: float,
) -> None:
    rows = beat_audio_map.get("beats")
    if not isinstance(rows, list) or len(rows) != len(beats.beats):
        raise ValueError("sentence-boundary validator requires every beat audio range")
    segment_by_id = {segment.segment_id: segment for segment in transcript.segments}
    first = rows[0]
    last = rows[-1]
    if not isinstance(first, Mapping) or not isinstance(last, Mapping):
        raise ValueError("sentence-boundary audio rows must be objects")
    first_ids = first.get("transcript_segment_ids")
    last_ids = last.get("transcript_segment_ids")
    if not isinstance(first_ids, list) or not first_ids or not isinstance(last_ids, list) or not last_ids:
        raise ValueError("sentence-boundary rows require transcript segment provenance")
    if str(first_ids[0]) not in segment_by_id or str(last_ids[-1]) not in segment_by_id:
        raise ValueError("sentence-boundary rows reference unknown transcript segments")
    first_segment = segment_by_id[str(first_ids[0])]
    last_segment = segment_by_id[str(last_ids[-1])]
    first_start = float(first.get("source_start", -1.0))
    last_end = float(last.get("source_end", -1.0))
    if abs(first_start - first_segment.start) > tolerance_seconds:
        raise SemanticRetrievalError(
            "opening narration does not start at a validated sentence/ASR boundary"
        )
    if abs(last_end - last_segment.end) > tolerance_seconds:
        raise SemanticRetrievalError(
            "closing narration does not end at a validated sentence/ASR boundary"
        )
    if not _ends_sentence(beats.beats[-1].text):
        raise SemanticRetrievalError(
            "closing narrative beat does not end with sentence punctuation"
        )


def _minimum_durations(
    beat_audio_map: Mapping[str, Any],
    beats: NarrativeBeatDocument,
) -> dict[str, float]:
    rows = beat_audio_map.get("beats")
    if not isinstance(rows, list):
        raise ValueError("semantic retrieval requires beat_audio_map beats")
    output: dict[str, float] = {}
    for row in rows:
        if not isinstance(row, Mapping):
            raise ValueError("beat audio duration rows must be objects")
        beat_id = str(row.get("beat_id") or "")
        duration = row.get("duration")
        if (
            not beat_id
            or beat_id in output
            or isinstance(duration, bool)
            or not isinstance(duration, (int, float))
            or not math.isfinite(float(duration))
            or float(duration) <= 0
        ):
            raise ValueError("beat audio durations require unique positive finite values")
        output[beat_id] = float(duration)
    expected = [beat.beat_id for beat in beats.beats]
    if list(output) != expected:
        raise ValueError("beat audio durations must cover narrative beats in order")
    return output


def _beat_audio_rows(
    beat_audio_map: Mapping[str, Any], beat_ids: Sequence[str]
) -> dict[str, dict[str, Any]]:
    rows = beat_audio_map.get("beats")
    if not isinstance(rows, list):
        raise ValueError("semantic retrieval requires beat_audio_map beats")
    output = {
        str(row.get("beat_id") or ""): dict(row)
        for row in rows
        if isinstance(row, Mapping)
    }
    if list(output) != list(beat_ids):
        raise ValueError("beat audio rows must cover narrative beats in order")
    for beat_id, row in output.items():
        start = _finite_number(row.get("source_start"), f"{beat_id}.source_start")
        end = _finite_number(row.get("source_end"), f"{beat_id}.source_end")
        if start < 0 or end <= start:
            raise ValueError(f"invalid beat audio interval for {beat_id}")
    return output


def _chapter_beat_ids(beat_ids: Sequence[str], chapter_size: int) -> list[list[str]]:
    if chapter_size <= 0:
        raise ValueError("chapter_size must be positive")
    return [
        list(beat_ids[offset : offset + chapter_size])
        for offset in range(0, len(beat_ids), chapter_size)
    ]


def _source_asr_anchors(
    candidates: Sequence[Mapping[str, Any]],
    *,
    audio_row: Mapping[str, Any],
    window_seconds: float,
    limit: int,
) -> list[dict[str, Any]]:
    source_start = float(audio_row["source_start"])
    source_end = float(audio_row["source_end"])
    exact: list[dict[str, Any]] = []
    nearby: list[dict[str, Any]] = []
    for raw in candidates:
        row = dict(raw)
        start = float(row["source_start"])
        end = float(row["source_end"])
        overlap = max(0.0, min(end, source_end) - max(start, source_start))
        distance = 0.0 if overlap > 0 else min(abs(end - source_start), abs(start - source_end))
        if overlap > 0:
            row.update(
                {
                    "anchor_kind": "source_asr_overlap",
                    "overlap_seconds": round(overlap, 6),
                    "distance_seconds": 0.0,
                    "candidate_origin": "source_asr_anchor",
                    "routing_score": 1.0,
                    "routing_reason": "shot overlaps the beat's grounded source ASR interval",
                }
            )
            exact.append(row)
        elif distance <= window_seconds:
            row.update(
                {
                    "anchor_kind": "source_asr_nearby_window",
                    "overlap_seconds": 0.0,
                    "distance_seconds": round(distance, 6),
                    "candidate_origin": "source_asr_anchor",
                    "routing_score": round(
                        max(0.0, 1.0 - distance / max(window_seconds, 1e-6)), 6
                    ),
                    "routing_reason": (
                        "shot is inside the bounded source-ASR candidate-generation window; "
                        "time alone is not semantic evidence"
                    ),
                }
            )
            nearby.append(row)
    exact.sort(
        key=lambda row: (
            -float(row["overlap_seconds"]),
            float(row["source_start"]),
            str(row["shot_id"]),
        )
    )
    nearby.sort(
        key=lambda row: (
            float(row["distance_seconds"]),
            float(row["source_start"]),
            str(row["shot_id"]),
        )
    )
    return [*exact, *nearby][:limit]


def _routing_pool(
    candidates: Mapping[str, Mapping[str, Any]],
    *,
    anchors: Sequence[Mapping[str, Any]],
    routed: Sequence[Mapping[str, Any]],
    maximum_size: int,
) -> list[dict[str, Any]]:
    output: list[dict[str, Any]] = []
    seen: set[str] = set()
    for raw in anchors:
        shot_id = _candidate_id(raw)
        if shot_id in candidates and shot_id not in seen:
            output.append(dict(raw))
            seen.add(shot_id)
    for route in routed:
        shot_id = str(route["shot_id"])
        if shot_id not in candidates or shot_id in seen:
            continue
        row = dict(candidates[shot_id])
        row.update(
            {
                "candidate_origin": str(
                    route.get("candidate_origin") or "global_model_routing"
                ),
                "routing_score": _round_score(route["routing_score"]),
                "routing_reason": str(route["routing_reason"]),
            }
        )
        output.append(row)
        seen.add(shot_id)
        if len(output) >= maximum_size:
            break
    return output[:maximum_size]


def _routing_beat_summary(beat: NarrativeBeat) -> dict[str, Any]:
    return {
        "beat_id": beat.beat_id,
        "text": beat.text,
        "beat_type": beat.type,
        "visual_support_requirement": beat.visual_support_requirement,
        "required_entities": list(beat.visual_requirements.required_entities),
        "required_actions": list(beat.visual_requirements.required_actions),
        "preferred_scene_types": list(beat.visual_requirements.preferred_scene_types),
        "negative_constraints": list(beat.visual_requirements.negative_constraints),
        "support_contract": _visual_support_contract(
            beat.type,
            beat.visual_support_requirement,
            required_entities=beat.visual_requirements.required_entities,
            negative_constraints=beat.visual_requirements.negative_constraints,
        ),
    }


def _routing_candidate(candidate: Mapping[str, Any]) -> dict[str, Any]:
    return {
        "shot_id": candidate["shot_id"],
        "source_start": candidate["source_start"],
        "source_end": candidate["source_end"],
        "duration": candidate["duration"],
        "transcript": candidate.get("transcript", ""),
        "ocr": candidate.get("ocr", ""),
        "vlm_description": candidate.get("vlm_description", ""),
        "people": candidate.get("people", []),
        "objects": candidate.get("objects", []),
        "actions": candidate.get("actions", []),
        "location": candidate.get("location", []),
        "scene_type": candidate.get("scene_type", "unknown"),
        "quality_score": candidate.get("quality_score", 0.0),
        "visual_confidence": candidate.get("visual_confidence", 0.0),
    }


def _compact_visual_context(context: Mapping[str, Any]) -> dict[str, Any]:
    current = context.get("current_section_or_beat")
    required = context.get("required_visual_evidence")
    return {
        "current_section_or_beat": _json_clone(
            current if isinstance(current, Mapping) else {}
        ),
        "required_visual_evidence": _json_clone(
            required if isinstance(required, Mapping) else {}
        ),
        "support_contract": _json_clone(context.get("support_contract") or {}),
        "minimum_duration": context.get("minimum_duration"),
        "prohibited_content": _json_clone(context.get("prohibited_content") or []),
    }


def _metadata_gate_rows(
    result: Mapping[str, Any],
    *,
    query_context: Mapping[str, Any],
    config: SemanticCandidateRankerConfig,
) -> tuple[list[dict[str, Any]], list[dict[str, str]]]:
    beat_type, support_requirement, allowed = _support_policy(query_context)
    kept: list[dict[str, Any]] = []
    rejected = [
        dict(row)
        for row in result.get("rejected_candidates", [])
        if isinstance(row, Mapping)
    ]
    for row in _kept_ranking_rows(result):
        reason: str | None = None
        if float(row["narrative_fit"]) < config.minimum_narrative_fit:
            reason = "LLM narrative_fit is below the hard progression threshold"
        elif float(row["redundancy_risk"]) > config.maximum_redundancy_risk:
            reason = "LLM redundancy_risk exceeds the completed-beat threshold"
        elif float(row["visual_evidence"]) < config.minimum_metadata_visual_evidence:
            reason = "metadata visual evidence is only topic-adjacent"
        elif str(row["support_mode"]) not in allowed:
            reason = (
                f"metadata support_mode {row['support_mode']!r} is not allowed for "
                f"{beat_type}/{support_requirement}"
            )
        if reason is None:
            kept.append(dict(row))
        else:
            rejected.append({"shot_id": str(row["shot_id"]), "reason": reason})
    kept.sort(key=lambda row: (-_llm_score(row), str(row["shot_id"])))
    return kept, rejected


def _verified_candidate(
    *,
    candidate: Mapping[str, Any],
    llm_row: Mapping[str, Any],
    visual: Mapping[str, Any],
) -> dict[str, Any]:
    evidence_score = float(visual["visual_evidence"])
    return {
        "shot_id": str(candidate["shot_id"]),
        "source_id": candidate["source_id"],
        "source_start": round(float(candidate["source_start"]), 6),
        "source_end": round(float(candidate["source_end"]), 6),
        "duration": round(float(candidate["duration"]), 6),
        "transcript": str(candidate.get("transcript") or ""),
        "score": _combined_score(
            llm_row,
            evidence_score,
            support_mode=str(visual["support_mode"]),
        ),
        "semantic_relevance": _round_score(llm_row["semantic_relevance"]),
        "visual_evidence": _round_score(evidence_score),
        "metadata_visual_evidence": _round_score(llm_row["visual_evidence"]),
        "narrative_fit": _round_score(llm_row["narrative_fit"]),
        "redundancy_risk": _round_score(llm_row["redundancy_risk"]),
        "duration_fit": _round_score(llm_row["duration_fit"]),
        "decision": "keep",
        "support_mode": str(visual["support_mode"]),
        "support_explanation": str(visual["support_explanation"]),
        "metadata_support_mode": str(llm_row["support_mode"]),
        "metadata_support_explanation": str(llm_row["support_explanation"]),
        "direct_visual_evidence": direct_visual_evidence_from_support_mode(
            str(visual["support_mode"])
        ),
        "direct_visual_evidence_derived": True,
        "evidence": [
            str(llm_row["support_explanation"]),
            str(visual["support_explanation"]),
            *[str(value) for value in llm_row["evidence"]],
            *[str(value) for value in visual["evidence"]],
        ],
        "candidate_origin": str(candidate.get("candidate_origin") or "global_model_routing"),
        "routing_score": _round_score(candidate.get("routing_score", 0.0)),
        "routing_reason": str(candidate.get("routing_reason") or "not recorded"),
    }


def _affected_beats_from_assignment_failure(
    diagnostics: Mapping[str, Any], beat_ids: Sequence[str]
) -> set[str]:
    affected: set[str] = set()
    affected.update(
        str(value) for value in diagnostics.get("beats_without_legal_assignment", [])
    )
    candidate_counts = diagnostics.get("legal_candidate_count_by_beat")
    if isinstance(candidate_counts, Mapping):
        affected.update(
            str(beat_id)
            for beat_id, count in candidate_counts.items()
            if int(count) == 0
        )
    option_counts = diagnostics.get("legal_option_count_by_beat")
    if isinstance(option_counts, Mapping):
        affected.update(
            str(beat_id)
            for beat_id, count in option_counts.items()
            if int(count) == 0
        )
    for key in ("source_interval_conflicts", "transcript_conflicts"):
        rows = diagnostics.get(key)
        if not isinstance(rows, list):
            continue
        for row in rows:
            if isinstance(row, Mapping):
                for field in ("left_beat_id", "right_beat_id"):
                    if row.get(field):
                        affected.add(str(row[field]))
    if not affected:
        affected.update(str(value) for value in diagnostics.get("scarce_beats", []))
    allowed = set(beat_ids)
    affected &= allowed
    return affected or allowed


def _pair_id(beat_id: str, shot_id: str) -> str:
    if not beat_id or not shot_id:
        raise SemanticRetrievalDomainError("beat/shot pair identity must not be empty")
    return f"{beat_id}::{shot_id}"


def _catalog_rows(shot_catalog: Mapping[str, Any]) -> list[dict[str, Any]]:
    rows = shot_catalog.get("shots")
    if not isinstance(rows, list) or not rows:
        raise ValueError("semantic retrieval requires a non-empty shot catalog")
    output: list[dict[str, Any]] = []
    ids: list[str] = []
    for row in rows:
        if not isinstance(row, Mapping):
            raise ValueError("shot catalog entries must be objects")
        clone = dict(row)
        shot_id = str(clone.get("shot_id") or "").strip()
        if not shot_id:
            raise ValueError("shot catalog entries require shot_id")
        ids.append(shot_id)
        output.append(clone)
    if len(ids) != len(set(ids)):
        raise ValueError("shot catalog shot_id values must be unique")
    return output


def _filter_shot_candidates(
    shots: Sequence[Mapping[str, Any]],
    *,
    shot_catalog: Mapping[str, Any],
    transcript: Transcript,
    beat: NarrativeBeat,
    minimum_duration: float,
    selected: Sequence[Mapping[str, Any]],
    config: SemanticCandidateRankerConfig,
    allow_source_reuse: bool,
    allow_empty: bool = False,
) -> tuple[list[dict[str, Any]], list[dict[str, str]]]:
    source_duration = _finite_number(
        shot_catalog.get("source_duration"), "shot catalog source_duration"
    )
    if source_duration <= 0:
        raise ValueError("shot catalog source_duration must be positive")
    accepted: list[dict[str, Any]] = []
    rejected: list[dict[str, str]] = []
    exact_windows: set[tuple[str, float, float]] = set()
    usage_counts: dict[str, int] = {}
    for item in selected:
        shot_id = str(item.get("shot_id") or "")
        usage_counts[shot_id] = usage_counts.get(shot_id, 0) + 1
    for shot in shots:
        shot_id = str(shot.get("shot_id") or "")
        try:
            candidate = _structured_shot_candidate(
                shot,
                shot_catalog=shot_catalog,
                transcript=transcript,
                previous_usage=usage_counts.get(shot_id, 0),
            )
            reason = _shot_hard_rejection(
                candidate,
                source_duration=source_duration,
                minimum_duration=minimum_duration,
                negative_constraints=beat.visual_requirements.negative_constraints,
                selected=selected,
                config=config,
                allow_source_reuse=allow_source_reuse,
            )
            window = (
                str(candidate["source_id"]),
                round(float(candidate["source_start"]), 6),
                round(float(candidate["source_end"]), 6),
            )
            if reason is None and window in exact_windows:
                reason = "exact duplicate source interval"
            if reason is not None:
                rejected.append({"shot_id": shot_id, "reason": reason})
                continue
            exact_windows.add(window)
            accepted.append(candidate)
        except (TypeError, ValueError, OSError) as exc:
            rejected.append(
                {
                    "shot_id": shot_id,
                    "reason": f"invalid/decode-quality metadata: {_safe_error(exc)}",
                }
            )
    if not accepted and not allow_empty:
        reasons = "; ".join(
            f"{row['shot_id']}={row['reason']}" for row in rejected[:8]
        )
        raise SemanticRetrievalError(
            f"beat {beat.beat_id} has no candidates after hard constraints: {reasons}"
        )
    return accepted, rejected


def _structured_shot_candidate(
    shot: Mapping[str, Any],
    *,
    shot_catalog: Mapping[str, Any],
    transcript: Transcript,
    previous_usage: int,
) -> dict[str, Any]:
    shot_id = str(shot.get("shot_id") or "").strip()
    start = _finite_number(shot.get("start_time"), f"{shot_id}.start_time")
    end = _finite_number(shot.get("end_time"), f"{shot_id}.end_time")
    duration = _finite_number(
        shot.get("duration", end - start), f"{shot_id}.duration"
    )
    if start < 0 or end <= start or abs(duration - (end - start)) > 0.01:
        raise ValueError("invalid source interval or duration")
    source_asset = shot.get("source_asset")
    if isinstance(source_asset, Mapping):
        source_id = str(source_asset.get("asset_id") or source_asset.get("source_path") or "")
    else:
        source_id = str(shot_catalog.get("source_video") or "")
    if not source_id:
        raise ValueError("source_id is missing")
    frames = shot.get("frames")
    if not isinstance(frames, list) or not frames:
        raise ValueError("representative frames are missing")
    frame = next(
        (row for row in frames if isinstance(row, Mapping) and row.get("position") == "middle"),
        next((row for row in frames if isinstance(row, Mapping)), None),
    )
    if not isinstance(frame, Mapping) or not str(frame.get("path") or "").strip():
        raise ValueError("middle representative frame is missing")
    frame_path = Path(str(frame["path"])).expanduser().resolve()
    validate_representative_frame(frame_path)
    alternate_frame_paths: list[Path] = [frame_path]
    for raw_frame in frames:
        if not isinstance(raw_frame, Mapping):
            continue
        raw_path = str(raw_frame.get("path") or "").strip()
        if not raw_path:
            continue
        candidate_frame_path = Path(raw_path).expanduser().resolve()
        if candidate_frame_path in alternate_frame_paths:
            continue
        validate_representative_frame(candidate_frame_path)
        alternate_frame_paths.append(candidate_frame_path)
    transcript_text, segment_ids = _shot_transcript(transcript, start, end)
    entities = shot.get("entities") if isinstance(shot.get("entities"), Mapping) else {}
    quality = shot.get("quality") if isinstance(shot.get("quality"), Mapping) else {}
    return {
        "shot_id": shot_id,
        "source_id": source_id,
        "source_start": start,
        "source_end": end,
        "duration": duration,
        "transcript": transcript_text,
        "transcript_segment_ids": segment_ids,
        "ocr": str(shot.get("ocr_text") or ""),
        "vlm_description": str(shot.get("visual_description") or ""),
        "people": _string_values(entities.get("people")),
        "entities": {
            "people": _string_values(entities.get("people")),
            "objects": _string_values(entities.get("objects")),
            "locations": _string_values(entities.get("locations")),
        },
        "objects": _string_values(entities.get("objects")),
        "actions": _string_values(shot.get("actions")),
        "location": _string_values(entities.get("locations")),
        "scene_type": str(shot.get("scene_type") or "unknown"),
        "quality": _json_clone(quality),
        "quality_score": _quality_score(quality),
        "visual_confidence": _finite_number(
            shot.get("confidence", 0.0), f"{shot_id}.confidence"
        ),
        # This is derived only from the source-shot VLM's visual fields. OCR text
        # itself is deliberately excluded: a readable sign, title, watermark, or
        # lower third must not become a subtitle rejection merely because it
        # contains words.
        "burned_in_narration_subtitle_evidence": (
            _burned_in_narration_subtitle_evidence(shot)
        ),
        "previous_usage": previous_usage,
        "candidate_source_overlap": [],
        "_representative_frame": str(frame_path),
        "_representative_frames": [
            str(value) for value in alternate_frame_paths
        ],
    }


def _shot_hard_rejection(
    candidate: Mapping[str, Any],
    *,
    source_duration: float,
    minimum_duration: float,
    negative_constraints: Sequence[str],
    selected: Sequence[Mapping[str, Any]],
    config: SemanticCandidateRankerConfig,
    allow_source_reuse: bool,
) -> str | None:
    start = float(candidate["source_start"])
    end = float(candidate["source_end"])
    duration = float(candidate["duration"])
    if start < 0 or end > source_duration + 1e-3 or end <= start:
        return "source interval is outside catalog bounds"
    if duration + 1e-3 < minimum_duration:
        return f"duration {duration:.3f}s is below hard minimum {minimum_duration:.3f}s"
    subtitle_evidence = candidate.get(
        "burned_in_narration_subtitle_evidence"
    )
    if (
        isinstance(subtitle_evidence, list)
        and subtitle_evidence
    ):
        return (
            "source shot contains burned-in original narration subtitles: "
            + "; ".join(str(value) for value in subtitle_evidence[:3])
        )
    if float(candidate["quality_score"]) < config.minimum_quality_score:
        return "decode/quality score is below the hard threshold"
    confidence = float(candidate["visual_confidence"])
    if not 0.0 <= confidence <= 1.0 or confidence < config.minimum_visual_confidence:
        return "VLM catalog confidence is below the hard threshold"
    violation = _prohibited_content_violation(candidate, negative_constraints)
    if violation:
        return f"prohibited content constraint matched: {violation}"
    for previous in selected:
        if (
            not allow_source_reuse
            and str(previous.get("source_id") or "") == str(candidate["source_id"])
        ):
            overlap = source_interval_overlap_ratio(
                start,
                end,
                float(previous["source_start"]),
                float(previous["source_end"]),
            )
            if overlap >= config.source_overlap_ratio:
                return (
                    f"source interval significantly overlaps selected {previous['shot_id']} "
                    f"({overlap:.3f})"
                )
        transcript = str(candidate.get("transcript") or "")
        previous_transcript = str(previous.get("transcript") or "")
        duplicate = transcript_duplicate_score(transcript, previous_transcript)
        if transcript and previous_transcript and duplicate >= config.transcript_duplicate_ratio:
            return (
                f"ASR transcript duplicates selected {previous['shot_id']} ({duplicate:.3f})"
            )
    return None


def _burned_in_narration_subtitle_evidence(
    shot: Mapping[str, Any],
) -> list[str]:
    """Find positive source-subtitle evidence already reported by shot VLM.

    The VLM sees the beginning, middle, and ending frames together, so it can
    distinguish changing speech subtitles from ordinary readable scene text.
    Explicit speech/narration qualification is required, while authored labels,
    subtitle-styled titles, explicit negations, and OCR-only text remain eligible.
    """

    entities = shot.get("entities")
    objects = entities.get("objects") if isinstance(entities, Mapping) else ()
    camera = shot.get("camera")
    fields: tuple[tuple[str, Any], ...] = (
        ("visual_description", shot.get("visual_description")),
        ("scene_type", shot.get("scene_type")),
        ("camera.composition", (
            camera.get("composition") if isinstance(camera, Mapping) else ""
        )),
        ("actions", shot.get("actions")),
        ("entities.objects", objects),
    )
    evidence: list[str] = []
    for label, raw in fields:
        values = raw if isinstance(raw, (list, tuple)) else (raw,)
        for value in values:
            text = re.sub(r"\s+", " ", str(value or "")).strip()
            if not text or not _is_positive_narration_subtitle_text(text):
                continue
            evidence.append(f"{label}={text}")
            if len(evidence) >= 3:
                return evidence
    return evidence


def _is_positive_narration_subtitle_text(value: str) -> bool:
    normalized = unicodedata.normalize("NFKC", value).casefold()
    spoken_subject = r"(?:speech|dialogue|narration|voice[- ]?over)"
    # Avoid treating an explicit absence report as positive evidence. The
    # patterns are intentionally narrow and local to the subtitle term.
    normalized = re.sub(
        rf"\b(?:no|without)\s+(?:visible\s+)?"
        rf"(?:(?:burned[- ]in|embedded|original)\s+)?"
        rf"(?:(?:source|original)\s+)?{spoken_subject}\s+"
        rf"(?:subtitles?|captions?)\b",
        " ",
        normalized,
    )
    normalized = re.sub(
        rf"\b{spoken_subject}\s+(?:subtitles?|captions?)\s+"
        r"(?:is|are|was|were)?\s*"
        r"(?:absent|missing|not\s+visible)\b",
        " ",
        normalized,
    )
    # Generic words such as "subtitle text", "subtitle box", "with
    # subtitles", or "closed captions" are deliberately insufficient. They
    # can describe a title design, a location card, or a settings UI. Reject
    # only when the visual analysis explicitly ties the text to source speech,
    # dialogue, narration, or voice-over.
    spoken_subtitle_patterns = (
        r"\b(?:burned[- ]in|embedded|original)\s+"
        r"(?:(?:source|original)\s+)?"
        r"(?:speech|dialogue|narration|voice[- ]?over)\s+"
        r"(?:subtitles?|captions?)\b",
        r"\b(?:speech|dialogue|narration|voice[- ]?over)\s+"
        r"(?:subtitles?|captions?)\b",
    )
    return any(re.search(pattern, normalized) for pattern in spoken_subtitle_patterns)


def _attach_candidate_overlap_information(candidates: list[dict[str, Any]]) -> None:
    for candidate in candidates:
        overlaps: list[dict[str, Any]] = []
        for other in candidates:
            if candidate is other or candidate["source_id"] != other["source_id"]:
                continue
            ratio = source_interval_overlap_ratio(
                float(candidate["source_start"]),
                float(candidate["source_end"]),
                float(other["source_start"]),
                float(other["source_end"]),
            )
            if ratio > 0:
                overlaps.append(
                    {"shot_id": other["shot_id"], "overlap_ratio": round(ratio, 6)}
                )
        candidate["candidate_source_overlap"] = sorted(
            overlaps, key=lambda row: (-float(row["overlap_ratio"]), str(row["shot_id"]))
        )


def source_interval_overlap_ratio(
    left_start: float,
    left_end: float,
    right_start: float,
    right_end: float,
) -> float:
    left_duration = max(0.0, left_end - left_start)
    right_duration = max(0.0, right_end - right_start)
    if left_duration <= 0 or right_duration <= 0:
        return 0.0
    intersection = max(0.0, min(left_end, right_end) - max(left_start, right_start))
    return intersection / min(left_duration, right_duration)


def transcript_duplicate_score(left: str, right: str) -> float:
    left_norm = _normalize_text(left)
    right_norm = _normalize_text(right)
    if not left_norm or not right_norm:
        return 0.0
    if left_norm == right_norm:
        return 1.0
    sequence = SequenceMatcher(None, left_norm, right_norm, autojunk=False).ratio()
    left_units = _text_units(left_norm)
    right_units = _text_units(right_norm)
    if not left_units or not right_units:
        return sequence
    dice = 2.0 * len(left_units & right_units) / (len(left_units) + len(right_units))
    return max(sequence, dice)


def _prohibited_content_violation(
    candidate: Mapping[str, Any], constraints: Sequence[str]
) -> str | None:
    if not constraints:
        return None
    text = _normalize_text(
        " ".join(
            [
                str(candidate.get("transcript") or ""),
                str(candidate.get("ocr") or ""),
                str(candidate.get("vlm_description") or ""),
                str(candidate.get("scene_type") or ""),
                *[str(value) for value in candidate.get("actions", [])],
                *[str(value) for value in candidate.get("objects", [])],
            ]
        )
    )
    for raw in constraints:
        normalized = _normalize_text(raw)
        normalized = re.sub(r"^(?:no|without|avoid|exclude|禁止|不得|避免)\s*", "", normalized)
        if normalized and normalized in text:
            return str(raw)
    return None


def _query_context(
    *,
    instruction: str,
    beats: NarrativeBeatDocument,
    beat: NarrativeBeat,
    beat_index: int,
    minimum_duration: float,
    selected: Sequence[Mapping[str, Any]],
) -> dict[str, Any]:
    ordered = list(beats.beats)
    previous = ordered[beat_index - 1] if beat_index > 0 else None
    following = ordered[beat_index + 1] if beat_index + 1 < len(ordered) else None
    support_contract = _visual_support_contract(
        beat.type,
        beat.visual_support_requirement,
        required_entities=beat.visual_requirements.required_entities,
        negative_constraints=beat.visual_requirements.negative_constraints,
    )
    return {
        "user_instruction": instruction,
        "global_narrative_plan": {
            "context_contract": SEMANTIC_QUERY_CONTEXT_VERSION,
            "ordered_beats": [
                {
                    "beat_id": row.beat_id,
                    "summary": row.text,
                }
                for row in ordered
            ],
        },
        "current_section_or_beat": beat.to_dict(),
        "required_visual_evidence": {
            "beat_type": beat.type,
            "visual_support_requirement": beat.visual_support_requirement,
            "entities": list(beat.visual_requirements.required_entities),
            "actions": list(beat.visual_requirements.required_actions),
            "preferred_scene_types": list(
                beat.visual_requirements.preferred_scene_types
            ),
            "required_action_match": support_contract["required_action_match"],
            "required_entity_match": support_contract["required_entity_match"],
        },
        "support_contract": support_contract,
        "minimum_duration": minimum_duration,
        "compound_visual_policy": {
            "enabled": True,
            "maximum_shots": 3,
            "candidate_evaluation_is_independent": True,
            "short_candidate_may_be_kept": True,
            "total_duration_is_enforced_by_global_assignment": True,
        },
        "prohibited_content": list(beat.visual_requirements.negative_constraints),
        "already_selected_shots": [_json_clone(row) for row in selected],
        "completed_beat_ids": [str(row["beat_id"]) for row in selected],
        "previous_beat_summary": previous.text if previous else None,
        "next_beat_summary": following.text if following else None,
        "narrative_progress_policy": (
            "Advance the current beat; reject topic-only shots, completed-beat repetition, "
            "source/transcript repetition, and obvious chronological regression."
        ),
    }


def _support_policy(
    query_context: Mapping[str, Any],
) -> tuple[str, str, frozenset[str]]:
    current = query_context.get("current_section_or_beat")
    row = current if isinstance(current, Mapping) else {}
    beat_type = str(row.get("type") or "factual_event").strip().casefold()
    requirement = str(
        row.get("visual_support_requirement") or "direct_evidence_required"
    ).strip().casefold()
    allowed = ALLOWED_SUPPORT_MODES_BY_REQUIREMENT.get(requirement)
    if allowed is None:
        raise SemanticRetrievalError(
            f"unsupported visual support requirement for {beat_type}: {requirement!r}"
        )
    if not allowed:
        raise SemanticRetrievalError(
            f"beat support policy has no permitted modes: {beat_type}/{requirement}"
        )
    return beat_type, requirement, allowed


def _visual_support_contract(
    beat_type: str,
    visual_support_requirement: str,
    *,
    required_entities: Sequence[str] = (),
    negative_constraints: Sequence[str] = (),
) -> dict[str, Any]:
    """Return the machine-readable semantics for one visual support tier.

    Direct evidence treats declared actions and entities as hard visible
    requirements. Contextual support instead requires honest same-subject
    identity, non-contradiction, and narrative fit; its action list describes
    the narration but is never an item-by-item image checklist.
    """

    normalized_type = str(beat_type).strip().casefold()
    requirement = str(visual_support_requirement).strip().casefold()
    allowed = ALLOWED_SUPPORT_MODES_BY_REQUIREMENT.get(requirement)
    if allowed is None:
        raise SemanticRetrievalError(
            f"unsupported visual support requirement for {normalized_type}: "
            f"{requirement!r}"
        )
    direct = requirement == "direct_evidence_required"
    contextual = requirement == "contextual_support_allowed"
    identity_critical_entities = _identity_critical_entities(
        required_entities,
        negative_constraints,
    )
    return {
        "policy_version": VISUAL_SUPPORT_CONTRACT_VERSION,
        "beat_type": normalized_type,
        "visual_support_requirement": requirement,
        "evidence_tier": (
            "direct_visible_proof"
            if direct
            else "same_subject_context"
            if contextual
            else "continuity_or_optional_support"
        ),
        "allowed_support_modes": sorted(allowed),
        "required_action_match": direct,
        "required_entity_match": direct or bool(identity_critical_entities),
        "identity_critical_entities": list(identity_critical_entities),
        "identity_critical_entity_match_required": bool(
            identity_critical_entities
        ),
        "required_actions_are_context_only": contextual,
        "same_subject_identity_required": direct or contextual,
        "noncontradiction_required": True,
        "narrative_fit_required": True,
    }


def _identity_critical_entities(
    required_entities: Sequence[str],
    negative_constraints: Sequence[str],
) -> tuple[str, ...]:
    """Return entities explicitly protected by an anti-substitution constraint.

    Sol can keep an opinion or transition at the contextual tier while still
    declaring that a named person, place, landmark, or object must not be
    replaced by a generic lookalike.  Repeating that entity in a negative
    constraint is the machine-readable signal that its identity is hard.
    """

    normalized_constraints = tuple(
        _normalize_text(value) for value in negative_constraints if str(value).strip()
    )
    output: list[str] = []
    seen: set[str] = set()
    for raw_entity in required_entities:
        entity = str(raw_entity).strip()
        normalized_entity = _normalize_text(entity)
        if (
            not normalized_entity
            or normalized_entity in seen
            or not any(
                normalized_entity in constraint
                for constraint in normalized_constraints
            )
        ):
            continue
        output.append(entity)
        seen.add(normalized_entity)
    return tuple(output)


def _visual_support_passes(
    visual: Mapping[str, Any],
    *,
    allowed_support_modes: frozenset[str],
    config: SemanticCandidateRankerConfig,
) -> bool:
    """Respect Sol's keep/reject judgment plus bounded local safety floors."""

    support_mode = str(visual.get("support_mode") or "")
    if support_mode not in allowed_support_modes:
        return False
    if support_mode in {"unsupported", "contradictory"}:
        return False
    if str(visual.get("decision") or "") != "keep":
        return False
    evidence_score = float(visual.get("visual_evidence") or 0.0)
    return evidence_score >= config.minimum_vlm_evidence


def _model_candidate(candidate: Mapping[str, Any]) -> dict[str, Any]:
    return {
        "shot_id": candidate["shot_id"],
        "source_id": candidate["source_id"],
        "source_start": candidate["source_start"],
        "source_end": candidate["source_end"],
        "duration": candidate["duration"],
        "transcript": candidate.get("transcript", ""),
        "ocr": candidate.get("ocr", ""),
        "vlm_description": candidate.get("vlm_description", ""),
        "people": candidate.get("people", []),
        "entities": candidate.get("entities", {}),
        "objects": candidate.get("objects", []),
        "actions": candidate.get("actions", []),
        "location": candidate.get("location", []),
        "scene_type": candidate.get("scene_type", "unknown"),
        "quality": candidate.get("quality", {}),
        "quality_score": candidate.get("quality_score", 0.0),
        "previous_usage": candidate.get("previous_usage", 0),
        "candidate_source_overlap": candidate.get("candidate_source_overlap", []),
    }


def _visual_candidate(candidate: Mapping[str, Any]) -> dict[str, Any]:
    return {
        "shot_id": candidate["shot_id"],
        "frame_label": candidate["shot_id"],
        "source_id": candidate["source_id"],
        "source_start": candidate["source_start"],
        "source_end": candidate["source_end"],
        "duration": candidate["duration"],
        "transcript": candidate.get("transcript", ""),
        "ocr": candidate.get("ocr", ""),
        "vlm_catalog_description": candidate.get("vlm_description", ""),
        "scene_type": candidate.get("scene_type", "unknown"),
        "metadata_support_mode": candidate.get(
            "_metadata_support_mode", "unsupported"
        ),
        "metadata_support_explanation": candidate.get(
            "_metadata_support_explanation", "not provided"
        ),
    }


def _source_reuse_allowed(beats: NarrativeBeatDocument, beat_id: str) -> bool:
    raw = beats.planner.get("allow_source_reuse_beat_ids")
    return isinstance(raw, list) and beat_id in {str(value) for value in raw}


def _shot_transcript(
    transcript: Transcript, start: float, end: float
) -> tuple[str, list[str]]:
    rows = [
        segment
        for segment in transcript.segments
        if segment.start < end - 1e-6 and segment.end > start + 1e-6
    ]
    return " ".join(segment.text for segment in rows), [segment.segment_id for segment in rows]


def _kept_ranking_rows(result: Mapping[str, Any]) -> list[dict[str, Any]]:
    raw = result.get("ranked_candidates")
    if not isinstance(raw, list):
        return []
    rows = [
        dict(row)
        for row in raw
        if isinstance(row, Mapping) and row.get("decision") == "keep"
    ]
    rows.sort(key=lambda row: (-_llm_score(row), str(row.get("shot_id") or "")))
    return rows


def _llm_score(row: Mapping[str, Any]) -> float:
    return (
        0.28 * float(row["semantic_relevance"])
        + 0.24 * float(row["visual_evidence"])
        + 0.24 * float(row["narrative_fit"])
        + 0.14 * float(row["duration_fit"])
        + 0.10 * (1.0 - float(row["redundancy_risk"]))
    )


def _combined_score(
    row: Mapping[str, Any],
    vlm_evidence: float,
    *,
    support_mode: str = "contextual_illustration",
) -> float:
    base = 0.55 * _llm_score(row) + 0.45 * float(vlm_evidence)
    # Preserve the raw relevance/evidence ordering while making the requested
    # preference explicit: direct proof gets a modest deterministic advantage,
    # speaker attribution a smaller one, and contextual fallback no bonus.
    support_bonus = {
        "direct_evidence": 0.05,
        "speaker_attribution": 0.025,
    }.get(str(support_mode), 0.0)
    return round(min(1.0, base + support_bonus), 6)


def _deduplicate_final_rows(
    rows: Sequence[Mapping[str, Any]],
    candidates: Mapping[str, Mapping[str, Any]],
    *,
    overlap_threshold: float,
    transcript_threshold: float,
) -> tuple[list[dict[str, Any]], list[dict[str, str]]]:
    accepted: list[dict[str, Any]] = []
    rejected: list[dict[str, str]] = []
    for row in rows:
        shot_id = str(row["shot_id"])
        candidate = candidates[shot_id]
        reason: str | None = None
        for prior_row in accepted:
            prior_id = str(prior_row["shot_id"])
            prior = candidates[prior_id]
            if candidate["source_id"] == prior["source_id"]:
                overlap = source_interval_overlap_ratio(
                    float(candidate["source_start"]),
                    float(candidate["source_end"]),
                    float(prior["source_start"]),
                    float(prior["source_end"]),
                )
                if overlap >= overlap_threshold:
                    reason = (
                        f"global source interval overlap with {prior_id} ({overlap:.3f})"
                    )
                    break
            duplicate = transcript_duplicate_score(
                str(candidate.get("transcript") or ""),
                str(prior.get("transcript") or ""),
            )
            if (
                candidate.get("transcript")
                and prior.get("transcript")
                and duplicate >= transcript_threshold
            ):
                reason = f"global transcript duplication with {prior_id} ({duplicate:.3f})"
                break
        if reason:
            rejected.append({"shot_id": shot_id, "reason": reason})
        else:
            accepted.append(dict(row))
    return accepted, rejected


def _unique_candidate_rows(rows: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    output: list[dict[str, Any]] = []
    seen: set[str] = set()
    for row in rows:
        shot_id = _candidate_id(row)
        if shot_id not in seen:
            output.append(dict(row))
            seen.add(shot_id)
    output.sort(key=_candidate_order)
    return output


def _empty_rank_result(strategy: str, input_candidate_count: int) -> dict[str, Any]:
    return {
        "ranked_candidates": [],
        "llm_rejected_candidates": [],
        "vlm_rejected_candidates": [],
        "global_constraint_rejections": [],
        "hierarchy": {
            "strategy": strategy,
            "input_candidate_count": input_candidate_count,
            "local_groups": [],
            "global_candidate_ids": [],
            "visual_batches": [],
        },
    }


def _candidate_id(candidate: Mapping[str, Any]) -> str:
    shot_id = str(candidate.get("shot_id") or "").strip()
    if not shot_id:
        raise ValueError("semantic candidates require non-empty shot_id")
    return shot_id


def _candidate_order(candidate: Mapping[str, Any]) -> tuple[str, float, float, str]:
    return (
        str(candidate.get("source_id") or ""),
        float(candidate.get("source_start") or 0.0),
        float(candidate.get("source_end") or 0.0),
        _candidate_id(candidate),
    )


def _quality_score(value: Mapping[str, Any]) -> float:
    sharpness = max(0.0, _optional_finite_number(value.get("sharpness"), 0.0))
    brightness = _optional_finite_number(value.get("brightness"), 127.5)
    blur = _optional_finite_number(value.get("blur_score"), 1.0)
    sharpness_score = sharpness / (sharpness + 500.0) if sharpness else 0.0
    exposure = 1.0 - min(1.0, abs(brightness / 255.0 - 0.5) / 0.5)
    clarity = 1.0 - min(1.0, max(0.0, blur))
    return max(0.0, min(1.0, (sharpness_score + exposure + clarity) / 3.0))


def backend_identity(backend: StructuredJSONBackend) -> dict[str, Any]:
    config = getattr(backend, "config", None)
    base_url = str(getattr(config, "base_url", "") or "")
    endpoint = str(getattr(backend, "endpoint", "") or "")
    identity = {
        "class": f"{type(backend).__module__}.{type(backend).__qualname__}",
        "name": str(getattr(backend, "name", type(backend).__name__)),
        "model": str(
            getattr(backend, "model_name", "")
            or getattr(config, "model", "")
            or ""
        ),
        "api_mode": str(
            getattr(backend, "api_mode", "")
            or getattr(config, "api_mode", "")
            or ""
        ),
        "base_url": base_url or None,
        "endpoint": endpoint or None,
        "credential_present": bool(getattr(config, "api_key", "")),
    }
    retry_policy = getattr(backend, "semantic_retrieval_retry_policy", None)
    if retry_policy:
        identity["semantic_retrieval_retry_policy"] = retry_policy
    return identity


def _image_identity(label: str, raw_path: Path | str) -> dict[str, Any]:
    path = Path(raw_path).expanduser().resolve()
    validate_representative_frame(path)
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return {
        "label": str(label),
        "sha256": digest.hexdigest(),
        "byte_size": path.stat().st_size,
    }


def validate_representative_frame(path: Path | str) -> None:
    resolved = Path(path).expanduser().resolve()
    if not resolved.is_file() or resolved.stat().st_size <= 0:
        raise FileNotFoundError(resolved)
    try:
        with Image.open(resolved) as image:
            width, height = image.size
            image.verify()
    except Exception as exc:
        raise ValueError(f"representative frame failed image decode: {resolved}") from exc
    if width <= 0 or height <= 0:
        raise ValueError(f"representative frame has invalid dimensions: {resolved}")


def _sha256_json(value: Any) -> str:
    return hashlib.sha256(
        json.dumps(
            value,
            ensure_ascii=False,
            sort_keys=True,
            separators=(",", ":"),
        ).encode("utf-8")
    ).hexdigest()


def _write_json_atomic(path: Path, payload: Mapping[str, Any]) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(
        f".{path.name}.{os.getpid()}.{uuid.uuid4().hex}.tmp"
    )
    try:
        temporary.write_text(
            json.dumps(dict(payload), ensure_ascii=False, sort_keys=True, indent=2)
            + "\n",
            encoding="utf-8",
            newline="\n",
        )
        for attempt in range(6):
            try:
                os.replace(temporary, path)
                break
            except PermissionError:
                if attempt >= 5:
                    raise
                time.sleep(0.02 * (attempt + 1))
    finally:
        try:
            temporary.unlink(missing_ok=True)
        except PermissionError:
            pass
    return path


def _json_clone(value: Any) -> Any:
    return json.loads(json.dumps(value, ensure_ascii=False))


def _safe_error(exc: Exception, limit: int = 800) -> str:
    text = f"{type(exc).__name__}: {exc}".replace("\r", " ").replace("\n", " ")
    return text if len(text) <= limit else text[: limit - 3] + "..."


def _finite_number(value: Any, label: str) -> float:
    if isinstance(value, bool) or value is None:
        raise ValueError(f"{label} must be numeric")
    try:
        result = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{label} must be numeric") from exc
    if not math.isfinite(result):
        raise ValueError(f"{label} must be finite")
    return result


def _optional_finite_number(value: Any, default: float) -> float:
    if value is None:
        return default
    try:
        result = float(value)
    except (TypeError, ValueError):
        return default
    return result if math.isfinite(result) else default


def _round_score(value: Any) -> float:
    return round(float(value), 6)


def _string_values(value: Any) -> list[str]:
    if not isinstance(value, (list, tuple)):
        return []
    output: list[str] = []
    seen: set[str] = set()
    for raw in value:
        text = str(raw).strip()
        key = text.casefold()
        if text and key not in seen:
            output.append(text)
            seen.add(key)
    return output


def _normalize_text(value: Any) -> str:
    return re.sub(
        r"\s+",
        " ",
        unicodedata.normalize("NFKC", str(value)).casefold().strip(),
    )


def _text_units(value: str) -> set[str]:
    words = re.findall(r"[^\W_]+", value, flags=re.UNICODE)
    if len(words) > 1:
        return set(words)
    compact = re.sub(r"\s+", "", value)
    return {compact[index : index + 2] for index in range(max(0, len(compact) - 1))}


def _ends_sentence(value: str) -> bool:
    return bool(re.search(r"[.!?。！？…][\"'’”）)】》]*\s*$", value))
