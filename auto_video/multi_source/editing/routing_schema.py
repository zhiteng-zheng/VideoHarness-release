from __future__ import annotations

from dataclasses import dataclass, field
from types import MappingProxyType
from typing import Any, Mapping

from auto_video.multi_source import MultiSourceCorpus
from auto_video.multi_source.retrieval_schema import MultiSourceRetrievalCandidate
from auto_video.shot_intelligence.narrative_schema import NarrativeBeatDocument
from auto_video.source_identity import validate_source_id
from auto_video.source_identity.ids import validate_local_id

from .common import (
    fingerprint,
    integer,
    require_fields,
    sha256,
    strict_mapping,
    text,
)


BEAT_SOURCE_ROUTING_VERSION = "1.1.0"
LEGACY_BEAT_SOURCE_ROUTING_VERSIONS = frozenset({"1.0.0"})
BEAT_CANDIDATE_POOL_VERSION = "1.0.0"
MULTI_SOURCE_BEAT_RETRIEVAL_PROJECTION_VERSION = "1.0.0"
ROUTING_MODES = frozenset({"exclusive", "multi_source"})


def narrative_beats_fingerprint(beats: NarrativeBeatDocument) -> str:
    if not isinstance(beats, NarrativeBeatDocument):
        raise ValueError("narrative beats fingerprint requires NarrativeBeatDocument")
    beats.validate()
    return fingerprint(beats.to_dict())


@dataclass(frozen=True)
class BeatSourceRoute:
    beat_id: str
    routing_mode: str
    allowed_source_ids: tuple[str, ...]
    forbidden_source_ids: tuple[str, ...] = ()
    rationale: str = ""
    minimum_distinct_source_count: int = 1

    def __post_init__(self) -> None:
        beat_id = validate_local_id(self.beat_id, label="beat_id")
        if not isinstance(self.routing_mode, str) or self.routing_mode not in ROUTING_MODES:
            raise ValueError(f"routing_mode must be one of {sorted(ROUTING_MODES)}")
        allowed = _source_ids(self.allowed_source_ids, "allowed_source_ids", True)
        forbidden = _source_ids(self.forbidden_source_ids, "forbidden_source_ids", False)
        if set(allowed) & set(forbidden):
            raise ValueError("route allowed_source_ids and forbidden_source_ids overlap")
        expected_count = 1 if self.routing_mode == "exclusive" else 2
        if self.routing_mode == "exclusive" and len(allowed) != expected_count:
            raise ValueError("exclusive route requires exactly one allowed source")
        if self.routing_mode == "multi_source" and len(allowed) < expected_count:
            raise ValueError("multi_source route requires at least two allowed sources")
        minimum_distinct = integer(
            self.minimum_distinct_source_count,
            "minimum_distinct_source_count",
            minimum=1,
        )
        if self.routing_mode == "exclusive" and minimum_distinct != 1:
            raise ValueError(
                "exclusive route requires minimum_distinct_source_count=1"
            )
        if minimum_distinct > len(allowed):
            raise ValueError(
                "minimum_distinct_source_count exceeds allowed_source_ids"
            )
        if not isinstance(self.rationale, str):
            raise ValueError("route rationale must be a string")
        object.__setattr__(self, "beat_id", beat_id)
        object.__setattr__(self, "allowed_source_ids", allowed)
        object.__setattr__(self, "forbidden_source_ids", forbidden)
        object.__setattr__(self, "rationale", self.rationale.strip())
        object.__setattr__(self, "minimum_distinct_source_count", minimum_distinct)

    @classmethod
    def from_dict(cls, data: Any) -> "BeatSourceRoute":
        row = strict_mapping(data, "beat source route")
        require_fields(
            row,
            required={
                "beat_id", "routing_mode", "allowed_source_ids",
                "forbidden_source_ids", "rationale",
            },
            optional={"minimum_distinct_source_count"},
            label="beat source route",
        )
        return cls(
            beat_id=row["beat_id"],
            routing_mode=row["routing_mode"],
            allowed_source_ids=_raw_strings(row["allowed_source_ids"], "allowed_source_ids"),
            forbidden_source_ids=_raw_strings(row["forbidden_source_ids"], "forbidden_source_ids"),
            rationale=row["rationale"],
            minimum_distinct_source_count=row.get(
                "minimum_distinct_source_count", 1
            ),
        )

    @property
    def fingerprint(self) -> str:
        return fingerprint(self.to_dict())

    def to_dict(self) -> dict[str, Any]:
        payload = {
            "beat_id": self.beat_id,
            "routing_mode": self.routing_mode,
            "allowed_source_ids": list(self.allowed_source_ids),
            "forbidden_source_ids": list(self.forbidden_source_ids),
            "rationale": self.rationale,
        }
        # The absent legacy field means one.  Omitting that default preserves
        # historical route fingerprints while a real cross-source requirement
        # is always explicit and fingerprinted.
        if self.minimum_distinct_source_count != 1:
            payload["minimum_distinct_source_count"] = (
                self.minimum_distinct_source_count
            )
        return payload


@dataclass(frozen=True)
class SourceCardinalityGroup:
    """Require distinct routed sources across a set of atomic visual beats.

    A compound narration beat may be projected into several one-shot visual
    children.  Its original per-beat source-cardinality contract then belongs to
    the parent group, not to every child independently.  This typed, fingerprinted
    row transports that hard contract into global assignment without inventing an
    entity/source positional pairing.
    """

    group_id: str
    beat_ids: tuple[str, ...]
    minimum_distinct_source_count: int
    rationale: str = ""

    def __post_init__(self) -> None:
        group_id = validate_local_id(self.group_id, label="source cardinality group_id")
        beat_ids = tuple(
            validate_local_id(value, label="source cardinality group beat_id")
            for value in self.beat_ids
        )
        if len(beat_ids) < 2 or len(set(beat_ids)) != len(beat_ids):
            raise ValueError(
                "source cardinality group requires at least two unique beat_ids"
            )
        minimum = integer(
            self.minimum_distinct_source_count,
            "source cardinality group minimum_distinct_source_count",
            minimum=2,
        )
        if minimum > len(beat_ids):
            raise ValueError(
                "source cardinality group minimum_distinct_source_count exceeds "
                "atomic child count"
            )
        if not isinstance(self.rationale, str):
            raise ValueError("source cardinality group rationale must be a string")
        object.__setattr__(self, "group_id", group_id)
        object.__setattr__(self, "beat_ids", beat_ids)
        object.__setattr__(self, "minimum_distinct_source_count", minimum)
        object.__setattr__(self, "rationale", self.rationale.strip())

    @classmethod
    def from_dict(cls, data: Any) -> "SourceCardinalityGroup":
        row = strict_mapping(data, "source cardinality group")
        require_fields(
            row,
            required={
                "group_id",
                "beat_ids",
                "minimum_distinct_source_count",
                "rationale",
            },
            label="source cardinality group",
        )
        return cls(
            group_id=row["group_id"],
            beat_ids=_raw_strings(row["beat_ids"], "source cardinality group beat_ids"),
            minimum_distinct_source_count=row["minimum_distinct_source_count"],
            rationale=row["rationale"],
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "group_id": self.group_id,
            "beat_ids": list(self.beat_ids),
            "minimum_distinct_source_count": self.minimum_distinct_source_count,
            "rationale": self.rationale,
        }


@dataclass(frozen=True)
class BeatSourceRoutingPlan:
    project_id: str
    narrative_beats_fingerprint: str
    corpus_fingerprint: str
    routes: tuple[BeatSourceRoute, ...]
    source_cardinality_groups: tuple[SourceCardinalityGroup, ...] = ()
    schema_version: str = BEAT_SOURCE_ROUTING_VERSION

    def __post_init__(self) -> None:
        if self.schema_version not in (
            {BEAT_SOURCE_ROUTING_VERSION} | LEGACY_BEAT_SOURCE_ROUTING_VERSIONS
        ):
            raise ValueError("unsupported beat source routing schema_version")
        project_id = validate_local_id(self.project_id, label="project_id")
        beats_fp = sha256(self.narrative_beats_fingerprint, "narrative beats fingerprint")
        corpus_fp = sha256(self.corpus_fingerprint, "corpus fingerprint")
        routes = tuple(sorted(self.routes, key=lambda route: route.beat_id))
        if not routes or not all(isinstance(route, BeatSourceRoute) for route in routes):
            raise ValueError("routing plan requires BeatSourceRoute values")
        beat_ids = [route.beat_id for route in routes]
        if len(beat_ids) != len(set(beat_ids)):
            raise ValueError("routing plan contains duplicate beat routes")
        groups = tuple(
            sorted(self.source_cardinality_groups, key=lambda value: value.group_id)
        )
        if not all(isinstance(value, SourceCardinalityGroup) for value in groups):
            raise ValueError(
                "routing plan source_cardinality_groups require typed rows"
            )
        group_ids = [value.group_id for value in groups]
        if len(group_ids) != len(set(group_ids)):
            raise ValueError("routing plan contains duplicate source cardinality groups")
        grouped_beat_ids = [beat_id for group in groups for beat_id in group.beat_ids]
        if len(grouped_beat_ids) != len(set(grouped_beat_ids)):
            raise ValueError(
                "one visual beat cannot belong to multiple source cardinality groups"
            )
        route_by_id = {route.beat_id: route for route in routes}
        for group in groups:
            missing = sorted(set(group.beat_ids) - set(route_by_id))
            if missing:
                raise ValueError(
                    f"source cardinality group {group.group_id} uses unknown beats: "
                    f"{missing}"
                )
            eligible_sources = {
                source_id
                for beat_id in group.beat_ids
                for source_id in route_by_id[beat_id].allowed_source_ids
            }
            if len(eligible_sources) < group.minimum_distinct_source_count:
                raise ValueError(
                    f"source cardinality group {group.group_id} minimum exceeds "
                    "its routed source domain"
                )
        object.__setattr__(self, "project_id", project_id)
        object.__setattr__(self, "narrative_beats_fingerprint", beats_fp)
        object.__setattr__(self, "corpus_fingerprint", corpus_fp)
        object.__setattr__(self, "routes", routes)
        object.__setattr__(self, "source_cardinality_groups", groups)

    @classmethod
    def build(
        cls, project_id: str, beats: NarrativeBeatDocument, corpus: MultiSourceCorpus,
        routes: tuple[BeatSourceRoute, ...],
    ) -> "BeatSourceRoutingPlan":
        result = cls(
            project_id=project_id,
            narrative_beats_fingerprint=narrative_beats_fingerprint(beats),
            corpus_fingerprint=corpus.fingerprint,
            routes=routes,
        )
        result.validate_context(beats, corpus)
        return result

    @classmethod
    def from_dict(cls, data: Any) -> "BeatSourceRoutingPlan":
        row = strict_mapping(data, "beat source routing plan")
        require_fields(
            row,
            required={
                "schema_version", "project_id", "narrative_beats_fingerprint",
                "corpus_fingerprint", "routes", "fingerprint",
            },
            optional={"source_cardinality_groups"},
            label="beat source routing plan",
        )
        routes = row["routes"]
        if not isinstance(routes, list):
            raise ValueError("routing plan routes must be an array")
        groups = row.get("source_cardinality_groups", [])
        if not isinstance(groups, list):
            raise ValueError("routing plan source_cardinality_groups must be an array")
        result = cls(
            schema_version=row["schema_version"],
            project_id=row["project_id"],
            narrative_beats_fingerprint=row["narrative_beats_fingerprint"],
            corpus_fingerprint=row["corpus_fingerprint"],
            routes=tuple(BeatSourceRoute.from_dict(item) for item in routes),
            source_cardinality_groups=tuple(
                SourceCardinalityGroup.from_dict(item) for item in groups
            ),
        )
        if [item["beat_id"] for item in routes] != [route.beat_id for route in result.routes]:
            raise ValueError("routing plan routes must use deterministic beat_id order")
        if [item["group_id"] for item in groups] != [
            group.group_id for group in result.source_cardinality_groups
        ]:
            raise ValueError(
                "routing plan source cardinality groups must use deterministic group_id order"
            )
        if sha256(row["fingerprint"], "routing plan fingerprint") != result.fingerprint:
            raise ValueError("beat source routing plan fingerprint mismatch")
        return result

    @property
    def fingerprint(self) -> str:
        return fingerprint(self._payload())

    def require_route(self, beat_id: str) -> BeatSourceRoute:
        for route in self.routes:
            if route.beat_id == beat_id:
                return route
        raise KeyError(f"beat route does not exist: {beat_id}")

    def validate_context(self, beats: NarrativeBeatDocument, corpus: MultiSourceCorpus) -> None:
        if narrative_beats_fingerprint(beats) != self.narrative_beats_fingerprint:
            raise ValueError("routing plan narrative beats fingerprint mismatch")
        if corpus.fingerprint != self.corpus_fingerprint:
            raise ValueError("routing plan corpus fingerprint mismatch")
        if corpus.project_id != self.project_id:
            raise ValueError("routing plan project_id does not match corpus")
        expected = {beat.beat_id for beat in beats.beats}
        actual = {route.beat_id for route in self.routes}
        if expected != actual:
            raise ValueError(
                f"routing plan must exactly cover narrative beats; missing={sorted(expected-actual)}, "
                f"extra={sorted(actual-expected)}"
            )
        corpus_ids = {source.source_id for source in corpus.registry.sources}
        for route in self.routes:
            unknown = (set(route.allowed_source_ids) | set(route.forbidden_source_ids)) - corpus_ids
            if unknown:
                raise ValueError(f"beat {route.beat_id} route uses sources outside corpus: {sorted(unknown)}")

    def to_dict(self) -> dict[str, Any]:
        payload = self._payload()
        payload["fingerprint"] = self.fingerprint
        return payload

    def _payload(self) -> dict[str, Any]:
        payload = {
            "schema_version": self.schema_version,
            "project_id": self.project_id,
            "narrative_beats_fingerprint": self.narrative_beats_fingerprint,
            "corpus_fingerprint": self.corpus_fingerprint,
            "routes": [route.to_dict() for route in self.routes],
        }
        # An absent field is the legacy/no-group contract.  Omitting the empty
        # default preserves ordinary atomic routing fingerprints while every
        # projected parent constraint remains explicit and fingerprinted.
        if self.source_cardinality_groups:
            payload["source_cardinality_groups"] = [
                value.to_dict() for value in self.source_cardinality_groups
            ]
        return payload


@dataclass(frozen=True)
class BeatCandidatePool:
    beat_id: str
    route_fingerprint: str
    query_fingerprint: str
    retrieval_result_fingerprint: str
    requested_candidate_count: int
    candidates: tuple[MultiSourceRetrievalCandidate, ...]
    searched_source_ids: tuple[str, ...]
    source_candidate_counts: Mapping[str, int]
    _counts: Mapping[str, int] = field(init=False, repr=False, compare=False)

    def __post_init__(self) -> None:
        beat_id = validate_local_id(self.beat_id, label="beat_id")
        route_fp = sha256(self.route_fingerprint, "route fingerprint")
        query_fp = sha256(self.query_fingerprint, "query fingerprint")
        result_fp = sha256(self.retrieval_result_fingerprint, "retrieval result fingerprint")
        requested = integer(self.requested_candidate_count, "requested_candidate_count", minimum=1)
        candidates = tuple(self.candidates)
        if not all(isinstance(item, MultiSourceRetrievalCandidate) for item in candidates):
            raise ValueError("candidate pool requires multi-source retrieval candidates")
        if len(candidates) > requested:
            raise ValueError("candidate pool exceeds requested candidate count")
        searched = _source_ids(self.searched_source_ids, "searched_source_ids", True)
        if not isinstance(self.source_candidate_counts, Mapping):
            raise ValueError("source_candidate_counts must be an object")
        counts = {validate_source_id(key): integer(value, f"source_candidate_counts.{key}") for key, value in self.source_candidate_counts.items()}
        if set(counts) != set(searched):
            raise ValueError("source_candidate_counts must exactly cover searched sources")
        qualified = [item.qualified_shot_id for item in candidates]
        if len(qualified) != len(set(qualified)):
            raise ValueError("candidate pool contains duplicate qualified candidates")
        for item in candidates:
            if item.query_fingerprint != query_fp or item.source_id not in searched:
                raise ValueError("candidate pool candidate provenance is inconsistent")
        object.__setattr__(self, "beat_id", beat_id)
        object.__setattr__(self, "route_fingerprint", route_fp)
        object.__setattr__(self, "query_fingerprint", query_fp)
        object.__setattr__(self, "retrieval_result_fingerprint", result_fp)
        object.__setattr__(self, "requested_candidate_count", requested)
        object.__setattr__(self, "candidates", candidates)
        object.__setattr__(self, "searched_source_ids", searched)
        object.__setattr__(self, "source_candidate_counts", MappingProxyType(counts))
        object.__setattr__(self, "_counts", MappingProxyType(counts))

    @classmethod
    def from_dict(cls, data: Any) -> "BeatCandidatePool":
        row = strict_mapping(data, "beat candidate pool")
        require_fields(row, required={
            "beat_id", "route_fingerprint", "query_fingerprint",
            "retrieval_result_fingerprint", "requested_candidate_count",
            "returned_candidate_count", "searched_source_ids",
            "source_candidate_counts", "candidates", "fingerprint",
        }, label="beat candidate pool")
        candidates = row["candidates"]
        if not isinstance(candidates, list):
            raise ValueError("candidate pool candidates must be an array")
        result = cls(
            beat_id=row["beat_id"], route_fingerprint=row["route_fingerprint"],
            query_fingerprint=row["query_fingerprint"],
            retrieval_result_fingerprint=row["retrieval_result_fingerprint"],
            requested_candidate_count=row["requested_candidate_count"],
            candidates=tuple(MultiSourceRetrievalCandidate.from_dict(item) for item in candidates),
            searched_source_ids=_raw_strings(row["searched_source_ids"], "searched_source_ids"),
            source_candidate_counts=row["source_candidate_counts"],
        )
        if row["returned_candidate_count"] != len(result.candidates):
            raise ValueError("returned_candidate_count does not match candidates")
        if sha256(row["fingerprint"], "candidate pool fingerprint") != result.fingerprint:
            raise ValueError("beat candidate pool fingerprint mismatch")
        return result

    @property
    def fingerprint(self) -> str:
        return fingerprint(self._payload())

    def validate_context(self, route: BeatSourceRoute, corpus: MultiSourceCorpus) -> None:
        if route.beat_id != self.beat_id or route.fingerprint != self.route_fingerprint:
            raise ValueError(f"beat {self.beat_id} candidate pool route mismatch")
        if self.searched_source_ids != route.allowed_source_ids:
            raise ValueError(f"beat {self.beat_id} candidate pool violates source routing")
        for candidate in self.candidates:
            if candidate.source_id not in route.allowed_source_ids or candidate.source_id in route.forbidden_source_ids:
                raise ValueError(f"beat {self.beat_id} candidate is outside route")
            candidate.validate_corpus(corpus)

    def to_dict(self) -> dict[str, Any]:
        payload = self._payload()
        payload["fingerprint"] = self.fingerprint
        return payload

    def _payload(self) -> dict[str, Any]:
        return {
            "beat_id": self.beat_id,
            "route_fingerprint": self.route_fingerprint,
            "query_fingerprint": self.query_fingerprint,
            "retrieval_result_fingerprint": self.retrieval_result_fingerprint,
            "requested_candidate_count": self.requested_candidate_count,
            "returned_candidate_count": len(self.candidates),
            "searched_source_ids": list(self.searched_source_ids),
            "source_candidate_counts": {key: self._counts[key] for key in sorted(self._counts)},
            "candidates": [candidate.to_dict() for candidate in self.candidates],
        }


@dataclass(frozen=True)
class BeatCandidatePoolSet:
    project_id: str
    narrative_beats_fingerprint: str
    corpus_fingerprint: str
    routing_plan_fingerprint: str
    retrieval_config_fingerprint: str
    pools: tuple[BeatCandidatePool, ...]
    projection_version: str = MULTI_SOURCE_BEAT_RETRIEVAL_PROJECTION_VERSION
    schema_version: str = BEAT_CANDIDATE_POOL_VERSION

    def __post_init__(self) -> None:
        if self.schema_version != BEAT_CANDIDATE_POOL_VERSION:
            raise ValueError("unsupported beat candidate pool set schema_version")
        if self.projection_version != MULTI_SOURCE_BEAT_RETRIEVAL_PROJECTION_VERSION:
            raise ValueError("unsupported multi-source beat retrieval projection version")
        object.__setattr__(self, "project_id", validate_local_id(self.project_id, label="project_id"))
        for field_name in ("narrative_beats_fingerprint", "corpus_fingerprint", "routing_plan_fingerprint", "retrieval_config_fingerprint"):
            object.__setattr__(self, field_name, sha256(getattr(self, field_name), field_name))
        pools = tuple(self.pools)
        if not pools or not all(isinstance(pool, BeatCandidatePool) for pool in pools):
            raise ValueError("candidate pool set requires pools")
        ids = [pool.beat_id for pool in pools]
        if len(ids) != len(set(ids)):
            raise ValueError("candidate pool set contains duplicate beat pools")
        object.__setattr__(self, "pools", pools)

    @classmethod
    def from_dict(cls, data: Any) -> "BeatCandidatePoolSet":
        row = strict_mapping(data, "beat candidate pool set")
        require_fields(row, required={
            "schema_version", "projection_version", "project_id",
            "narrative_beats_fingerprint", "corpus_fingerprint",
            "routing_plan_fingerprint", "retrieval_config_fingerprint", "pools", "fingerprint",
        }, label="beat candidate pool set")
        pools = row["pools"]
        if not isinstance(pools, list):
            raise ValueError("candidate pool set pools must be an array")
        result = cls(
            schema_version=row["schema_version"], projection_version=row["projection_version"],
            project_id=row["project_id"], narrative_beats_fingerprint=row["narrative_beats_fingerprint"],
            corpus_fingerprint=row["corpus_fingerprint"], routing_plan_fingerprint=row["routing_plan_fingerprint"],
            retrieval_config_fingerprint=row["retrieval_config_fingerprint"],
            pools=tuple(BeatCandidatePool.from_dict(item) for item in pools),
        )
        if sha256(row["fingerprint"], "candidate pool set fingerprint") != result.fingerprint:
            raise ValueError("beat candidate pool set fingerprint mismatch")
        return result

    @property
    def fingerprint(self) -> str:
        return fingerprint(self._payload())

    def require_pool(self, beat_id: str) -> BeatCandidatePool:
        for pool in self.pools:
            if pool.beat_id == beat_id:
                return pool
        raise KeyError(f"beat candidate pool does not exist: {beat_id}")

    def validate_context(
        self, beats: NarrativeBeatDocument, plan: BeatSourceRoutingPlan,
        corpus: MultiSourceCorpus, *, expected_retrieval_config_fingerprint: str | None = None,
    ) -> None:
        if self.project_id != corpus.project_id or self.corpus_fingerprint != corpus.fingerprint:
            raise ValueError("candidate pool set corpus context mismatch")
        if self.narrative_beats_fingerprint != narrative_beats_fingerprint(beats):
            raise ValueError("candidate pool set narrative beats fingerprint mismatch")
        if self.routing_plan_fingerprint != plan.fingerprint:
            raise ValueError("candidate pool set routing plan fingerprint mismatch")
        if (
            expected_retrieval_config_fingerprint is not None
            and self.retrieval_config_fingerprint != expected_retrieval_config_fingerprint
        ):
            raise ValueError("candidate pool set retrieval config fingerprint mismatch")
        expected_order = [beat.beat_id for beat in beats.beats]
        if [pool.beat_id for pool in self.pools] != expected_order:
            raise ValueError("candidate pool order must exactly match narrative beat order")
        for pool in self.pools:
            pool.validate_context(plan.require_route(pool.beat_id), corpus)

    def to_dict(self) -> dict[str, Any]:
        payload = self._payload()
        payload["fingerprint"] = self.fingerprint
        return payload

    def _payload(self) -> dict[str, Any]:
        return {
            "schema_version": self.schema_version, "projection_version": self.projection_version,
            "project_id": self.project_id, "narrative_beats_fingerprint": self.narrative_beats_fingerprint,
            "corpus_fingerprint": self.corpus_fingerprint,
            "routing_plan_fingerprint": self.routing_plan_fingerprint,
            "retrieval_config_fingerprint": self.retrieval_config_fingerprint,
            "pools": [pool.to_dict() for pool in self.pools],
        }


def _raw_strings(value: Any, label: str) -> tuple[str, ...]:
    if not isinstance(value, list) or not all(isinstance(item, str) for item in value):
        raise ValueError(f"{label} must be an array of strings")
    return tuple(value)


def _source_ids(values: Any, label: str, require_non_empty: bool) -> tuple[str, ...]:
    if isinstance(values, (str, bytes)) or not isinstance(values, (tuple, list)):
        raise ValueError(f"{label} must be a source ID sequence")
    result = tuple(sorted(validate_source_id(value) for value in values))
    if require_non_empty and not result:
        raise ValueError(f"{label} must not be empty")
    if len(result) != len(set(result)):
        raise ValueError(f"{label} contains duplicate source IDs")
    return result
