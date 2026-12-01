from __future__ import annotations

import math
from dataclasses import dataclass, field
from types import MappingProxyType
from typing import Any, Mapping

from auto_video.multi_source import MultiSourceCorpus
from auto_video.multi_source.editing.common import fingerprint, integer, require_fields, sha256, strict_mapping
from auto_video.multi_source.editing.routing_schema import (
    BeatSourceRoutingPlan,
    narrative_beats_fingerprint,
)
from auto_video.shot_intelligence.narrative_schema import NarrativeBeatDocument
from auto_video.source_identity import make_namespaced_id, validate_source_id
from auto_video.source_identity.ids import validate_local_id


PRODUCTION_CANDIDATE_POOL_VERSION = "1.0.0"
PRODUCTION_MULTI_SOURCE_RETRIEVAL_VERSION = (
    "per-source-global-routing-chapter-rerank-v3-duration-aware-vlm-depth"
)
ENTITY_CONSISTENCY_VALUES = frozenset({"match", "unknown", "mismatch"})
CANDIDATE_STATUS_VALUES = frozenset({"accepted", "not_selected", "rejected"})


@dataclass(frozen=True)
class ProductionSemanticCandidate:
    candidate_id: str
    qualified_shot_id: str
    source_id: str
    shot_id: str
    source_start: float
    source_end: float
    shot_description: str
    score: float | None
    semantic_score: float | None
    narrative_fit: float | None
    vlm_evidence: float | None
    quality_score: float
    entity_consistency: str
    expected_entity: str
    observed_entity_evidence: tuple[str, ...]
    candidate_status: str
    production_gate_passed: bool
    rejection_reasons: tuple[str, ...]
    source_catalog_fingerprint: str
    vlm_cache_identity: str
    per_source_rank: int | None
    global_rank: int | None
    support_mode: str
    selection_reason: str

    def __post_init__(self) -> None:
        source_id = validate_source_id(self.source_id)
        shot_id = validate_local_id(self.shot_id, label="shot_id")
        expected = make_namespaced_id(source_id, shot_id)
        if self.candidate_id != expected or self.qualified_shot_id != expected:
            raise ValueError("production candidate qualified identity mismatch")
        start = _number(self.source_start, "candidate source_start")
        end = _number(self.source_end, "candidate source_end")
        if start < 0 or end <= start:
            raise ValueError("production candidate source range is invalid")
        status = _enum(self.candidate_status, CANDIDATE_STATUS_VALUES, "candidate_status")
        entity = _enum(self.entity_consistency, ENTITY_CONSISTENCY_VALUES, "entity_consistency")
        score = _optional_score(self.score, "candidate score")
        semantic = _optional_score(self.semantic_score, "candidate semantic_score")
        narrative = _optional_score(self.narrative_fit, "candidate narrative_fit")
        vlm = _optional_score(self.vlm_evidence, "candidate vlm_evidence")
        quality = _score(self.quality_score, "candidate quality_score")
        reasons = _texts(self.rejection_reasons, "candidate rejection_reasons")
        if status == "accepted":
            if None in (score, semantic, narrative, vlm):
                raise ValueError("accepted production candidate requires all computed scores")
            if reasons or self.production_gate_passed is not True or entity == "mismatch":
                raise ValueError("accepted production candidate has failed audit gates")
            if self.per_source_rank is None or self.global_rank is None:
                raise ValueError("accepted production candidate requires source/global ranks")
        elif status == "not_selected":
            if not reasons or self.production_gate_passed is not True:
                raise ValueError("not-selected candidate requires an audit reason and passed gate")
            if None in (score, semantic, narrative, vlm) or self.per_source_rank is None:
                raise ValueError("not-selected candidate requires computed production scores")
            if self.global_rank is not None:
                raise ValueError("not-selected production candidate cannot have a global rank")
        else:
            if not reasons or self.production_gate_passed is not False:
                raise ValueError("rejected production candidate requires reasons and failed gate")
            if self.global_rank is not None:
                raise ValueError("rejected production candidate cannot have a global rank")
        per_source_rank = _optional_positive_int(self.per_source_rank, "per_source_rank")
        global_rank = _optional_positive_int(self.global_rank, "global_rank")
        if not isinstance(self.production_gate_passed, bool):
            raise ValueError("production_gate_passed must be boolean")
        object.__setattr__(self, "source_id", source_id)
        object.__setattr__(self, "shot_id", shot_id)
        object.__setattr__(self, "source_start", start)
        object.__setattr__(self, "source_end", end)
        object.__setattr__(self, "shot_description", _plain_text(self.shot_description))
        object.__setattr__(self, "score", score)
        object.__setattr__(self, "semantic_score", semantic)
        object.__setattr__(self, "narrative_fit", narrative)
        object.__setattr__(self, "vlm_evidence", vlm)
        object.__setattr__(self, "quality_score", quality)
        object.__setattr__(self, "entity_consistency", entity)
        object.__setattr__(self, "expected_entity", _required_text(self.expected_entity, "expected_entity"))
        object.__setattr__(self, "observed_entity_evidence", _texts(self.observed_entity_evidence, "observed_entity_evidence"))
        object.__setattr__(self, "candidate_status", status)
        object.__setattr__(self, "rejection_reasons", reasons)
        object.__setattr__(self, "source_catalog_fingerprint", sha256(self.source_catalog_fingerprint, "source catalog fingerprint"))
        object.__setattr__(self, "vlm_cache_identity", sha256(self.vlm_cache_identity, "VLM cache identity"))
        object.__setattr__(self, "per_source_rank", per_source_rank)
        object.__setattr__(self, "global_rank", global_rank)
        object.__setattr__(self, "support_mode", _plain_text(self.support_mode) or "unknown")
        object.__setattr__(self, "selection_reason", _plain_text(self.selection_reason))

    @classmethod
    def from_dict(cls, data: Any) -> "ProductionSemanticCandidate":
        row = strict_mapping(data, "production semantic candidate")
        required = {
            "candidate_id", "qualified_shot_id", "source_id", "shot_id", "source_start",
            "source_end", "shot_description", "score", "semantic_score", "narrative_fit",
            "vlm_evidence", "quality_score", "entity_consistency", "expected_entity",
            "observed_entity_evidence", "candidate_status", "production_gate_passed",
            "rejection_reasons", "source_catalog_fingerprint", "vlm_cache_identity",
            "per_source_rank", "global_rank", "support_mode", "selection_reason",
        }
        require_fields(row, required=required, label="production semantic candidate")
        values = dict(row)
        values["observed_entity_evidence"] = _raw_texts(row["observed_entity_evidence"], "observed_entity_evidence")
        values["rejection_reasons"] = _raw_texts(row["rejection_reasons"], "rejection_reasons")
        return cls(**values)

    def validate_corpus(self, corpus: MultiSourceCorpus) -> None:
        shot = corpus.require_shot(self.qualified_shot_id)
        if shot.source_id != self.source_id or shot.shot_id != self.shot_id:
            raise ValueError("production candidate does not resolve to its corpus shot")
        if self.source_start < shot.start_time - 1e-6 or self.source_end > shot.end_time + 1e-6:
            raise ValueError("production candidate source range exceeds original shot")
        corpus.registry.require(self.source_id)

    def to_dict(self) -> dict[str, Any]:
        return {
            "candidate_id": self.candidate_id, "qualified_shot_id": self.qualified_shot_id,
            "source_id": self.source_id, "shot_id": self.shot_id,
            "source_start": self.source_start, "source_end": self.source_end,
            "shot_description": self.shot_description, "score": self.score,
            "semantic_score": self.semantic_score, "narrative_fit": self.narrative_fit,
            "vlm_evidence": self.vlm_evidence, "quality_score": self.quality_score,
            "entity_consistency": self.entity_consistency, "expected_entity": self.expected_entity,
            "observed_entity_evidence": list(self.observed_entity_evidence),
            "candidate_status": self.candidate_status,
            "production_gate_passed": self.production_gate_passed,
            "rejection_reasons": list(self.rejection_reasons),
            "source_catalog_fingerprint": self.source_catalog_fingerprint,
            "vlm_cache_identity": self.vlm_cache_identity,
            "per_source_rank": self.per_source_rank, "global_rank": self.global_rank,
            "support_mode": self.support_mode, "selection_reason": self.selection_reason,
        }


@dataclass(frozen=True)
class ProductionBeatCandidatePool:
    beat_id: str
    route_fingerprint: str
    query_fingerprint: str
    requested_candidate_count: int
    searched_source_ids: tuple[str, ...]
    source_candidate_counts: Mapping[str, int]
    candidates: tuple[ProductionSemanticCandidate, ...]
    insufficient_candidates: bool
    _counts: Mapping[str, int] = field(init=False, repr=False, compare=False)

    def __post_init__(self) -> None:
        beat_id = validate_local_id(self.beat_id, label="beat_id")
        route_fp = sha256(self.route_fingerprint, "route fingerprint")
        query_fp = sha256(self.query_fingerprint, "query fingerprint")
        requested = integer(self.requested_candidate_count, "requested_candidate_count", minimum=1)
        sources = tuple(sorted(validate_source_id(value) for value in self.searched_source_ids))
        if not sources or len(sources) != len(set(sources)):
            raise ValueError("production pool searched sources must be unique and non-empty")
        if not isinstance(self.source_candidate_counts, Mapping):
            raise ValueError("production pool source_candidate_counts must be an object")
        counts = {validate_source_id(key): integer(value, f"source count {key}") for key, value in self.source_candidate_counts.items()}
        if set(counts) != set(sources):
            raise ValueError("production pool source counts must cover searched sources")
        candidates = tuple(self.candidates)
        if not all(isinstance(value, ProductionSemanticCandidate) for value in candidates):
            raise ValueError("production pool candidates have invalid types")
        accepted = [value for value in candidates if value.candidate_status == "accepted"]
        if [value.global_rank for value in accepted] != list(range(1, len(accepted) + 1)):
            raise ValueError("production candidate global ranks must be contiguous")
        if len(accepted) > requested:
            raise ValueError("production candidate pool exceeds requested accepted count")
        ids = [value.candidate_id for value in candidates]
        if len(ids) != len(set(ids)):
            raise ValueError("production pool contains duplicate qualified candidates")
        if any(value.source_id not in sources for value in candidates):
            raise ValueError("production candidate is outside searched source domain")
        if not isinstance(self.insufficient_candidates, bool):
            raise ValueError("insufficient_candidates must be boolean")
        if self.insufficient_candidates != (len(accepted) < requested):
            raise ValueError("insufficient_candidates does not match accepted candidate count")
        object.__setattr__(self, "beat_id", beat_id)
        object.__setattr__(self, "route_fingerprint", route_fp)
        object.__setattr__(self, "query_fingerprint", query_fp)
        object.__setattr__(self, "requested_candidate_count", requested)
        object.__setattr__(self, "searched_source_ids", sources)
        object.__setattr__(self, "source_candidate_counts", MappingProxyType(counts))
        object.__setattr__(self, "_counts", MappingProxyType(counts))
        object.__setattr__(self, "candidates", candidates)

    @property
    def accepted_candidates(self) -> tuple[ProductionSemanticCandidate, ...]:
        return tuple(value for value in self.candidates if value.candidate_status == "accepted")

    @property
    def rejected_candidates(self) -> tuple[ProductionSemanticCandidate, ...]:
        return tuple(value for value in self.candidates if value.candidate_status != "accepted")

    @property
    def fingerprint(self) -> str:
        return fingerprint(self._payload())

    @classmethod
    def from_dict(cls, data: Any) -> "ProductionBeatCandidatePool":
        row = strict_mapping(data, "production beat candidate pool")
        require_fields(row, required={
            "beat_id", "route_fingerprint", "query_fingerprint", "requested_candidate_count",
            "accepted_candidate_count", "rejected_candidate_count", "searched_source_ids",
            "source_candidate_counts", "candidates", "insufficient_candidates", "fingerprint",
        }, label="production beat candidate pool")
        if not isinstance(row["candidates"], list):
            raise ValueError("production pool candidates must be an array")
        result = cls(
            beat_id=row["beat_id"], route_fingerprint=row["route_fingerprint"],
            query_fingerprint=row["query_fingerprint"],
            requested_candidate_count=row["requested_candidate_count"],
            searched_source_ids=_raw_texts(row["searched_source_ids"], "searched_source_ids"),
            source_candidate_counts=row["source_candidate_counts"],
            candidates=tuple(ProductionSemanticCandidate.from_dict(value) for value in row["candidates"]),
            insufficient_candidates=row["insufficient_candidates"],
        )
        if row["accepted_candidate_count"] != len(result.accepted_candidates) or row["rejected_candidate_count"] != len(result.rejected_candidates):
            raise ValueError("production pool candidate counts do not match content")
        if sha256(row["fingerprint"], "production pool fingerprint") != result.fingerprint:
            raise ValueError("production beat candidate pool fingerprint mismatch")
        return result

    def to_dict(self) -> dict[str, Any]:
        payload = self._payload()
        payload["fingerprint"] = self.fingerprint
        return payload

    def _payload(self) -> dict[str, Any]:
        return {
            "beat_id": self.beat_id, "route_fingerprint": self.route_fingerprint,
            "query_fingerprint": self.query_fingerprint,
            "requested_candidate_count": self.requested_candidate_count,
            "accepted_candidate_count": len(self.accepted_candidates),
            "rejected_candidate_count": len(self.rejected_candidates),
            "searched_source_ids": list(self.searched_source_ids),
            "source_candidate_counts": {key: self._counts[key] for key in sorted(self._counts)},
            "candidates": [value.to_dict() for value in self.candidates],
            "insufficient_candidates": self.insufficient_candidates,
        }


@dataclass(frozen=True)
class ProductionBeatCandidatePoolSet:
    project_id: str
    narrative_beats_fingerprint: str
    corpus_fingerprint: str
    routing_plan_fingerprint: str
    production_backend_fingerprint: str
    pools: tuple[ProductionBeatCandidatePool, ...]
    schema_version: str = PRODUCTION_CANDIDATE_POOL_VERSION

    def __post_init__(self) -> None:
        if self.schema_version != PRODUCTION_CANDIDATE_POOL_VERSION:
            raise ValueError("unsupported production candidate pool schema_version")
        project_id = validate_source_id(self.project_id)
        for name in (
            "narrative_beats_fingerprint", "corpus_fingerprint",
            "routing_plan_fingerprint", "production_backend_fingerprint",
        ):
            object.__setattr__(self, name, sha256(getattr(self, name), name))
        pools = tuple(self.pools)
        if not pools or not all(isinstance(value, ProductionBeatCandidatePool) for value in pools):
            raise ValueError("production candidate pool set requires typed pools")
        ids = [value.beat_id for value in pools]
        if len(ids) != len(set(ids)):
            raise ValueError("production candidate pool set contains duplicate beats")
        object.__setattr__(self, "project_id", project_id)
        object.__setattr__(self, "pools", pools)

    @classmethod
    def from_dict(cls, data: Any) -> "ProductionBeatCandidatePoolSet":
        row = strict_mapping(data, "production candidate pool set")
        require_fields(row, required={
            "schema_version", "project_id", "narrative_beats_fingerprint",
            "corpus_fingerprint", "routing_plan_fingerprint",
            "production_backend_fingerprint", "pools", "fingerprint",
        }, label="production candidate pool set")
        if not isinstance(row["pools"], list):
            raise ValueError("production candidate pools must be an array")
        result = cls(
            schema_version=row["schema_version"], project_id=row["project_id"],
            narrative_beats_fingerprint=row["narrative_beats_fingerprint"],
            corpus_fingerprint=row["corpus_fingerprint"],
            routing_plan_fingerprint=row["routing_plan_fingerprint"],
            production_backend_fingerprint=row["production_backend_fingerprint"],
            pools=tuple(ProductionBeatCandidatePool.from_dict(value) for value in row["pools"]),
        )
        if sha256(row["fingerprint"], "production pool set fingerprint") != result.fingerprint:
            raise ValueError("production candidate pool set fingerprint mismatch")
        return result

    @property
    def fingerprint(self) -> str:
        return fingerprint(self._payload())

    def require_pool(self, beat_id: str) -> ProductionBeatCandidatePool:
        expected = validate_local_id(beat_id, label="beat_id")
        for pool in self.pools:
            if pool.beat_id == expected:
                return pool
        raise KeyError(f"production candidate pool does not exist: {expected}")

    def validate_context(
        self,
        beats: NarrativeBeatDocument,
        routing: BeatSourceRoutingPlan,
        corpus: MultiSourceCorpus,
    ) -> None:
        if self.project_id != corpus.project_id or self.corpus_fingerprint != corpus.fingerprint:
            raise ValueError("production candidate pool set corpus mismatch")
        if self.narrative_beats_fingerprint != narrative_beats_fingerprint(beats):
            raise ValueError("production candidate pool set beats mismatch")
        if self.routing_plan_fingerprint != routing.fingerprint:
            raise ValueError("production candidate pool set routing mismatch")
        expected = [beat.beat_id for beat in beats.beats]
        if [pool.beat_id for pool in self.pools] != expected:
            raise ValueError("production candidate pools must follow Narrative Beat order")
        for pool in self.pools:
            route = routing.require_route(pool.beat_id)
            if pool.route_fingerprint != route.fingerprint or pool.searched_source_ids != route.allowed_source_ids:
                raise ValueError(f"production pool {pool.beat_id} violates source routing")
            for candidate in pool.candidates:
                if candidate.source_id not in route.allowed_source_ids or candidate.source_id in route.forbidden_source_ids:
                    raise ValueError(f"production candidate {candidate.candidate_id} violates route")
                candidate.validate_corpus(corpus)

    def to_dict(self) -> dict[str, Any]:
        payload = self._payload()
        payload["fingerprint"] = self.fingerprint
        return payload

    def _payload(self) -> dict[str, Any]:
        return {
            "schema_version": self.schema_version, "project_id": self.project_id,
            "narrative_beats_fingerprint": self.narrative_beats_fingerprint,
            "corpus_fingerprint": self.corpus_fingerprint,
            "routing_plan_fingerprint": self.routing_plan_fingerprint,
            "production_backend_fingerprint": self.production_backend_fingerprint,
            "pools": [pool.to_dict() for pool in self.pools],
        }


def _required_text(value: Any, label: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{label} must be a non-empty string")
    return value.strip()


def _plain_text(value: Any) -> str:
    if not isinstance(value, str):
        raise ValueError("text fields must be strings")
    return value.strip()


def _enum(value: Any, allowed: frozenset[str], label: str) -> str:
    if not isinstance(value, str) or value not in allowed:
        raise ValueError(f"{label} must be one of {sorted(allowed)}")
    return value


def _number(value: Any, label: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{label} must be numeric")
    result = float(value)
    if not math.isfinite(result):
        raise ValueError(f"{label} must be finite")
    return result


def _score(value: Any, label: str) -> float:
    result = _number(value, label)
    if not 0.0 <= result <= 1.0:
        raise ValueError(f"{label} must be in [0, 1]")
    return result


def _optional_score(value: Any, label: str) -> float | None:
    return None if value is None else _score(value, label)


def _optional_positive_int(value: Any, label: str) -> int | None:
    if value is None:
        return None
    return integer(value, label, minimum=1)


def _raw_texts(value: Any, label: str) -> tuple[str, ...]:
    if not isinstance(value, list):
        raise ValueError(f"{label} must be an array")
    return tuple(value)


def _texts(value: Any, label: str) -> tuple[str, ...]:
    if isinstance(value, (str, bytes)):
        raise ValueError(f"{label} must be a string sequence")
    output: list[str] = []
    for item in tuple(value):
        output.append(_required_text(item, label))
    return tuple(output)
