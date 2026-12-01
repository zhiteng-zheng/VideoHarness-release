from __future__ import annotations

import math
from dataclasses import dataclass, field
from types import MappingProxyType
from typing import Any, Mapping, Sequence

from auto_video.pipeline.pipeline_state import fingerprint as canonical_fingerprint
from auto_video.source_identity import (
    SourceRangeRef,
    make_namespaced_id,
    parse_namespaced_id,
    validate_source_id,
)
from auto_video.source_identity.ids import validate_local_id

from .schema import MultiSourceCorpus


MULTI_SOURCE_RETRIEVAL_QUERY_VERSION = "1.0.0"
MULTI_SOURCE_RETRIEVAL_RESULT_VERSION = "1.0.0"
MULTI_SOURCE_RETRIEVAL_CONFIG_VERSION = "1.0.0"
MULTI_SOURCE_RETRIEVAL_ALGORITHM_VERSION = "per-source-faiss-cosine-v1"
MULTI_SOURCE_RETRIEVAL_METHOD = "single-source-faiss-cosine"
MAX_RETRIEVAL_TOP_K = 100
MAX_PER_SOURCE_POOL_SIZE = 100


@dataclass(frozen=True)
class MultiSourceRetrievalQuery:
    query_id: str
    text: str
    top_k: int
    allowed_source_ids: tuple[str, ...]
    forbidden_source_ids: tuple[str, ...] = ()
    schema_version: str = MULTI_SOURCE_RETRIEVAL_QUERY_VERSION

    def __post_init__(self) -> None:
        if self.schema_version != MULTI_SOURCE_RETRIEVAL_QUERY_VERSION:
            raise ValueError("unsupported multi-source retrieval query schema_version")
        query_id = validate_local_id(self.query_id, label="query_id")
        if not isinstance(self.text, str):
            raise ValueError("retrieval query text must be a string")
        text = self.text.strip()
        if not text:
            raise ValueError("retrieval query text must not be empty")
        if isinstance(self.top_k, bool) or not isinstance(self.top_k, int):
            raise ValueError("retrieval query top_k must be an integer")
        if not 1 <= self.top_k <= MAX_RETRIEVAL_TOP_K:
            raise ValueError(
                f"retrieval query top_k must be in [1, {MAX_RETRIEVAL_TOP_K}]"
            )
        allowed = _source_id_tuple(
            self.allowed_source_ids,
            label="allowed_source_ids",
            require_non_empty=True,
        )
        forbidden = _source_id_tuple(
            self.forbidden_source_ids,
            label="forbidden_source_ids",
            require_non_empty=False,
        )
        overlap = sorted(set(allowed) & set(forbidden))
        if overlap:
            raise ValueError(
                f"allowed_source_ids and forbidden_source_ids overlap: {overlap}"
            )
        object.__setattr__(self, "query_id", query_id)
        object.__setattr__(self, "text", text)
        object.__setattr__(self, "allowed_source_ids", allowed)
        object.__setattr__(self, "forbidden_source_ids", forbidden)

    @classmethod
    def from_dict(cls, data: Any) -> "MultiSourceRetrievalQuery":
        row = _strict_mapping(data, "multi-source retrieval query")
        _require_exact_fields(
            row,
            required={
                "schema_version",
                "query_id",
                "text",
                "top_k",
                "allowed_source_ids",
                "forbidden_source_ids",
                "fingerprint",
            },
            label="multi-source retrieval query",
        )
        result = cls(
            schema_version=row["schema_version"],
            query_id=row["query_id"],
            text=row["text"],
            top_k=row["top_k"],
            allowed_source_ids=_raw_string_tuple(
                row["allowed_source_ids"], "allowed_source_ids"
            ),
            forbidden_source_ids=_raw_string_tuple(
                row["forbidden_source_ids"], "forbidden_source_ids"
            ),
        )
        declared = _sha256(row["fingerprint"], "query fingerprint")
        if declared != result.fingerprint:
            raise ValueError("multi-source retrieval query fingerprint mismatch")
        if list(row["allowed_source_ids"]) != list(result.allowed_source_ids):
            raise ValueError("allowed_source_ids must use deterministic sorted order")
        if list(row["forbidden_source_ids"]) != list(result.forbidden_source_ids):
            raise ValueError("forbidden_source_ids must use deterministic sorted order")
        return result

    def validate_corpus(self, corpus: MultiSourceCorpus) -> tuple[str, ...]:
        if not isinstance(corpus, MultiSourceCorpus):
            raise ValueError("retrieval query requires a MultiSourceCorpus")
        registry_ids = {source.source_id for source in corpus.registry.sources}
        unknown_allowed = sorted(set(self.allowed_source_ids) - registry_ids)
        unknown_forbidden = sorted(set(self.forbidden_source_ids) - registry_ids)
        if unknown_allowed:
            raise ValueError(f"allowed sources are outside corpus: {unknown_allowed}")
        if unknown_forbidden:
            raise ValueError(f"forbidden sources are outside corpus: {unknown_forbidden}")
        searched = tuple(
            source_id
            for source_id in self.allowed_source_ids
            if source_id not in set(self.forbidden_source_ids)
        )
        if not searched:
            raise ValueError("source routing produced an empty retrieval domain")
        return searched

    @property
    def fingerprint(self) -> str:
        return canonical_fingerprint(self._identity_payload())

    def to_dict(self) -> dict[str, Any]:
        payload = self._identity_payload()
        payload["fingerprint"] = self.fingerprint
        return payload

    def _identity_payload(self) -> dict[str, Any]:
        return {
            "schema_version": self.schema_version,
            "query_id": self.query_id,
            "text": self.text,
            "top_k": self.top_k,
            "allowed_source_ids": list(self.allowed_source_ids),
            "forbidden_source_ids": list(self.forbidden_source_ids),
        }


@dataclass(frozen=True)
class MultiSourceRetrievalConfig:
    per_source_pool_size: int = 20
    min_score: float | None = None
    schema_version: str = MULTI_SOURCE_RETRIEVAL_CONFIG_VERSION
    algorithm_version: str = MULTI_SOURCE_RETRIEVAL_ALGORITHM_VERSION

    def __post_init__(self) -> None:
        if self.schema_version != MULTI_SOURCE_RETRIEVAL_CONFIG_VERSION:
            raise ValueError("unsupported multi-source retrieval config schema_version")
        if self.algorithm_version != MULTI_SOURCE_RETRIEVAL_ALGORITHM_VERSION:
            raise ValueError("unsupported multi-source retrieval algorithm_version")
        if (
            isinstance(self.per_source_pool_size, bool)
            or not isinstance(self.per_source_pool_size, int)
            or not 1 <= self.per_source_pool_size <= MAX_PER_SOURCE_POOL_SIZE
        ):
            raise ValueError(
                "per_source_pool_size must be an integer in "
                f"[1, {MAX_PER_SOURCE_POOL_SIZE}]"
            )
        if self.min_score is not None:
            score = _number(self.min_score, "min_score")
            if not -1.0 <= score <= 1.0:
                raise ValueError("min_score must be in [-1, 1]")
            object.__setattr__(self, "min_score", score)

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": self.schema_version,
            "algorithm_version": self.algorithm_version,
            "per_source_pool_size": self.per_source_pool_size,
            "min_score": self.min_score,
        }


@dataclass(frozen=True)
class MultiSourceRetrievalCandidate:
    candidate_id: str
    qualified_shot_id: str
    source_id: str
    shot_id: str
    source_start: float
    source_end: float
    score: float
    semantic_score: float
    rank: int
    per_source_rank: int
    retrieval_method: str
    source_catalog_fingerprint: str
    query_fingerprint: str

    def __post_init__(self) -> None:
        source_id = validate_source_id(self.source_id)
        shot_id = validate_local_id(self.shot_id, label="shot_id")
        expected = make_namespaced_id(source_id, shot_id)
        if not isinstance(self.qualified_shot_id, str):
            raise ValueError("qualified_shot_id must be a string")
        parsed_source, parsed_local = parse_namespaced_id(self.qualified_shot_id)
        if (parsed_source, parsed_local) != (source_id, shot_id):
            raise ValueError("candidate source/local/qualified shot identity mismatch")
        if self.qualified_shot_id != expected:
            raise ValueError("qualified_shot_id is not canonical")
        if self.candidate_id != expected:
            raise ValueError("candidate_id must equal the qualified shot ID")
        source_range = SourceRangeRef(
            source_id=source_id,
            source_start=self.source_start,
            source_end=self.source_end,
        )
        score = _score(self.score, "candidate score")
        semantic_score = _score(self.semantic_score, "candidate semantic_score")
        if abs(score - semantic_score) > 1e-9:
            raise ValueError(
                "semantic_score must equal score for the single-source cosine retriever"
            )
        rank = _positive_integer(self.rank, "candidate rank")
        per_source_rank = _positive_integer(
            self.per_source_rank, "candidate per_source_rank"
        )
        if not isinstance(self.retrieval_method, str) or not self.retrieval_method.strip():
            raise ValueError("candidate retrieval_method must not be empty")
        object.__setattr__(self, "source_id", source_id)
        object.__setattr__(self, "shot_id", shot_id)
        object.__setattr__(self, "source_start", source_range.source_start)
        object.__setattr__(self, "source_end", source_range.source_end)
        object.__setattr__(self, "score", score)
        object.__setattr__(self, "semantic_score", semantic_score)
        object.__setattr__(self, "rank", rank)
        object.__setattr__(self, "per_source_rank", per_source_rank)
        object.__setattr__(self, "retrieval_method", self.retrieval_method.strip())
        object.__setattr__(
            self,
            "source_catalog_fingerprint",
            _sha256(self.source_catalog_fingerprint, "source catalog fingerprint"),
        )
        object.__setattr__(
            self,
            "query_fingerprint",
            _sha256(self.query_fingerprint, "candidate query fingerprint"),
        )

    @classmethod
    def from_dict(cls, data: Any) -> "MultiSourceRetrievalCandidate":
        row = _strict_mapping(data, "multi-source retrieval candidate")
        _require_exact_fields(
            row,
            required={
                "candidate_id",
                "qualified_shot_id",
                "source_id",
                "shot_id",
                "source_start",
                "source_end",
                "score",
                "semantic_score",
                "rank",
                "per_source_rank",
                "retrieval_method",
                "source_catalog_fingerprint",
                "query_fingerprint",
            },
            label="multi-source retrieval candidate",
        )
        return cls(
            candidate_id=row["candidate_id"],
            qualified_shot_id=row["qualified_shot_id"],
            source_id=row["source_id"],
            shot_id=row["shot_id"],
            source_start=row["source_start"],
            source_end=row["source_end"],
            score=row["score"],
            semantic_score=row["semantic_score"],
            rank=row["rank"],
            per_source_rank=row["per_source_rank"],
            retrieval_method=row["retrieval_method"],
            source_catalog_fingerprint=row["source_catalog_fingerprint"],
            query_fingerprint=row["query_fingerprint"],
        )

    @property
    def source_range(self) -> SourceRangeRef:
        return SourceRangeRef(
            source_id=self.source_id,
            source_start=self.source_start,
            source_end=self.source_end,
        )

    def validate_corpus(self, corpus: MultiSourceCorpus) -> None:
        if not isinstance(corpus, MultiSourceCorpus):
            raise ValueError("candidate validation requires a MultiSourceCorpus")
        self.source_range.validate(corpus.registry)
        shot = corpus.require_shot(self.qualified_shot_id)
        if shot.source_id != self.source_id or shot.shot_id != self.shot_id:
            raise ValueError("candidate identity does not match corpus shot")
        tolerance = 1e-6
        if abs(self.source_start - shot.start_time) > tolerance:
            raise ValueError("whole-shot candidate source_start must equal its shot start")
        if abs(self.source_end - shot.end_time) > tolerance:
            raise ValueError("whole-shot candidate source_end must equal its shot end")
        bundle = _require_bundle(corpus, self.source_id)
        if self.source_catalog_fingerprint != bundle.shot_catalog_fingerprint:
            raise ValueError("candidate source catalog fingerprint mismatch")

    def to_dict(self) -> dict[str, Any]:
        return {
            "candidate_id": self.candidate_id,
            "qualified_shot_id": self.qualified_shot_id,
            "source_id": self.source_id,
            "shot_id": self.shot_id,
            "source_start": self.source_start,
            "source_end": self.source_end,
            "score": self.score,
            "semantic_score": self.semantic_score,
            "rank": self.rank,
            "per_source_rank": self.per_source_rank,
            "retrieval_method": self.retrieval_method,
            "source_catalog_fingerprint": self.source_catalog_fingerprint,
            "query_fingerprint": self.query_fingerprint,
        }


@dataclass(frozen=True)
class MultiSourceRetrievalResult:
    query: MultiSourceRetrievalQuery
    corpus_fingerprint: str
    retrieval_config_fingerprint: str
    candidates: tuple[MultiSourceRetrievalCandidate, ...]
    searched_source_ids: tuple[str, ...]
    source_candidate_counts: Mapping[str, int]
    source_catalog_fingerprints: Mapping[str, str]
    per_source_retrieval_depth: int
    global_return_count: int
    schema_version: str = MULTI_SOURCE_RETRIEVAL_RESULT_VERSION
    _source_candidate_counts: Mapping[str, int] = field(
        init=False, repr=False, compare=False
    )
    _source_catalog_fingerprints: Mapping[str, str] = field(
        init=False, repr=False, compare=False
    )

    def __post_init__(self) -> None:
        if self.schema_version != MULTI_SOURCE_RETRIEVAL_RESULT_VERSION:
            raise ValueError("unsupported multi-source retrieval result schema_version")
        if not isinstance(self.query, MultiSourceRetrievalQuery):
            raise ValueError("retrieval result query must be a MultiSourceRetrievalQuery")
        corpus_fingerprint = _sha256(
            self.corpus_fingerprint, "retrieval result corpus fingerprint"
        )
        config_fingerprint = _sha256(
            self.retrieval_config_fingerprint,
            "retrieval result config fingerprint",
        )
        searched = _source_id_tuple(
            self.searched_source_ids,
            label="searched_source_ids",
            require_non_empty=True,
        )
        if searched != self.query.allowed_source_ids:
            raise ValueError(
                "searched_source_ids must equal the explicit allowed source routing domain"
            )
        candidates = _candidate_tuple(self.candidates)
        if len(candidates) > self.query.top_k:
            raise ValueError("retrieval result exceeds global query top_k")
        if self.global_return_count != len(candidates):
            raise ValueError("global_return_count does not match candidates")
        _positive_integer(
            self.per_source_retrieval_depth, "per_source_retrieval_depth"
        )
        if self.per_source_retrieval_depth < self.query.top_k:
            raise ValueError("per_source_retrieval_depth must be at least global top_k")
        expected_ranks = list(range(1, len(candidates) + 1))
        if [candidate.rank for candidate in candidates] != expected_ranks:
            raise ValueError("candidate global ranks must be contiguous and ordered")
        if tuple(sorted(candidates, key=candidate_sort_key)) != candidates:
            raise ValueError("retrieval candidates are not deterministically ordered")
        qualified_ids = [candidate.qualified_shot_id for candidate in candidates]
        if len(qualified_ids) != len(set(qualified_ids)):
            raise ValueError("retrieval result has duplicate qualified candidate IDs")
        for candidate in candidates:
            if candidate.source_id not in searched:
                raise ValueError("candidate source is outside searched_source_ids")
            if candidate.query_fingerprint != self.query.fingerprint:
                raise ValueError("candidate query fingerprint mismatch")
        counts = _source_int_map(
            self.source_candidate_counts,
            expected_keys=searched,
            label="source_candidate_counts",
        )
        catalog_fingerprints = _source_sha_map(
            self.source_catalog_fingerprints,
            expected_keys=searched,
            label="source_catalog_fingerprints",
        )
        for candidate in candidates:
            if (
                candidate.source_catalog_fingerprint
                != catalog_fingerprints[candidate.source_id]
            ):
                raise ValueError("candidate/result source catalog fingerprint mismatch")
        object.__setattr__(self, "corpus_fingerprint", corpus_fingerprint)
        object.__setattr__(self, "retrieval_config_fingerprint", config_fingerprint)
        object.__setattr__(self, "candidates", candidates)
        object.__setattr__(self, "searched_source_ids", searched)
        object.__setattr__(self, "source_candidate_counts", MappingProxyType(counts))
        object.__setattr__(
            self,
            "source_catalog_fingerprints",
            MappingProxyType(catalog_fingerprints),
        )
        object.__setattr__(self, "_source_candidate_counts", MappingProxyType(counts))
        object.__setattr__(
            self,
            "_source_catalog_fingerprints",
            MappingProxyType(catalog_fingerprints),
        )

    @classmethod
    def from_dict(
        cls,
        data: Any,
        *,
        corpus: MultiSourceCorpus | None = None,
        expected_config_fingerprint: str | None = None,
    ) -> "MultiSourceRetrievalResult":
        row = _strict_mapping(data, "multi-source retrieval result")
        _require_exact_fields(
            row,
            required={
                "schema_version",
                "query",
                "corpus_fingerprint",
                "retrieval_config_fingerprint",
                "candidates",
                "searched_source_ids",
                "source_candidate_counts",
                "source_catalog_fingerprints",
                "per_source_retrieval_depth",
                "global_return_count",
                "fingerprint",
            },
            label="multi-source retrieval result",
        )
        searched_raw = _raw_string_tuple(
            row["searched_source_ids"], "searched_source_ids"
        )
        if list(searched_raw) != sorted(searched_raw):
            raise ValueError("searched_source_ids must use deterministic sorted order")
        raw_candidates = row["candidates"]
        if not isinstance(raw_candidates, list):
            raise ValueError("retrieval result candidates must be an array")
        result = cls(
            schema_version=row["schema_version"],
            query=MultiSourceRetrievalQuery.from_dict(row["query"]),
            corpus_fingerprint=row["corpus_fingerprint"],
            retrieval_config_fingerprint=row["retrieval_config_fingerprint"],
            candidates=tuple(
                MultiSourceRetrievalCandidate.from_dict(candidate)
                for candidate in raw_candidates
            ),
            searched_source_ids=searched_raw,
            source_candidate_counts=row["source_candidate_counts"],
            source_catalog_fingerprints=row["source_catalog_fingerprints"],
            per_source_retrieval_depth=row["per_source_retrieval_depth"],
            global_return_count=row["global_return_count"],
        )
        declared = _sha256(row["fingerprint"], "retrieval result fingerprint")
        if declared != result.fingerprint:
            raise ValueError("multi-source retrieval result fingerprint mismatch")
        result.validate_corpus(
            corpus,
            expected_config_fingerprint=expected_config_fingerprint,
        ) if corpus is not None else None
        return result

    @property
    def fingerprint(self) -> str:
        return canonical_fingerprint(self._identity_payload())

    def validate_corpus(
        self,
        corpus: MultiSourceCorpus,
        *,
        expected_config_fingerprint: str | None = None,
        expected_query: MultiSourceRetrievalQuery | None = None,
    ) -> None:
        if not isinstance(corpus, MultiSourceCorpus):
            raise ValueError("retrieval result validation requires a MultiSourceCorpus")
        if self.corpus_fingerprint != corpus.fingerprint:
            raise ValueError("retrieval result corpus fingerprint mismatch")
        searched = self.query.validate_corpus(corpus)
        if searched != self.searched_source_ids:
            raise ValueError("retrieval result searched sources do not match corpus routing")
        if expected_config_fingerprint is not None:
            expected = _sha256(
                expected_config_fingerprint, "expected retrieval config fingerprint"
            )
            if self.retrieval_config_fingerprint != expected:
                raise ValueError("retrieval result config fingerprint mismatch")
        if expected_query is not None:
            if not isinstance(expected_query, MultiSourceRetrievalQuery):
                raise ValueError("expected_query must be a MultiSourceRetrievalQuery")
            if self.query.fingerprint != expected_query.fingerprint:
                raise ValueError("retrieval result query fingerprint mismatch")
        for source_id in searched:
            bundle = _require_bundle(corpus, source_id)
            if (
                self.source_catalog_fingerprints[source_id]
                != bundle.shot_catalog_fingerprint
            ):
                raise ValueError(
                    f"source {source_id} catalog fingerprint changed since retrieval"
                )
        for candidate in self.candidates:
            candidate.validate_corpus(corpus)

    def to_dict(self) -> dict[str, Any]:
        payload = self._identity_payload()
        payload["fingerprint"] = self.fingerprint
        return payload

    def summary(self) -> dict[str, Any]:
        return {
            "schema_version": self.schema_version,
            "query_id": self.query.query_id,
            "query_fingerprint": self.query.fingerprint,
            "searched_source_ids": list(self.searched_source_ids),
            "source_candidate_counts": dict(self.source_candidate_counts),
            "per_source_retrieval_depth": self.per_source_retrieval_depth,
            "global_return_count": self.global_return_count,
            "corpus_fingerprint": self.corpus_fingerprint,
            "retrieval_config_fingerprint": self.retrieval_config_fingerprint,
            "result_fingerprint": self.fingerprint,
        }

    def _identity_payload(self) -> dict[str, Any]:
        return {
            "schema_version": self.schema_version,
            "query": self.query.to_dict(),
            "corpus_fingerprint": self.corpus_fingerprint,
            "retrieval_config_fingerprint": self.retrieval_config_fingerprint,
            "candidates": [candidate.to_dict() for candidate in self.candidates],
            "searched_source_ids": list(self.searched_source_ids),
            "source_candidate_counts": {
                source_id: self.source_candidate_counts[source_id]
                for source_id in sorted(self.source_candidate_counts)
            },
            "source_catalog_fingerprints": {
                source_id: self.source_catalog_fingerprints[source_id]
                for source_id in sorted(self.source_catalog_fingerprints)
            },
            "per_source_retrieval_depth": self.per_source_retrieval_depth,
            "global_return_count": self.global_return_count,
        }


def candidate_sort_key(
    candidate: MultiSourceRetrievalCandidate,
) -> tuple[float, str, float, str]:
    return (
        -candidate.score,
        candidate.source_id,
        candidate.source_start,
        candidate.qualified_shot_id,
    )


def retrieval_config_fingerprint(
    config: MultiSourceRetrievalConfig,
    *,
    provider_name: str,
    provider_model: str,
    provider_cache_namespace: str,
    canonical_text_version: str,
    single_source_index_schema_version: str,
) -> str:
    if not isinstance(config, MultiSourceRetrievalConfig):
        raise ValueError("config must be a MultiSourceRetrievalConfig")
    provider = {
        "name": _non_empty_text(provider_name, "provider name"),
        "model": _non_empty_text(provider_model, "provider model"),
        "cache_namespace": _non_empty_text(
            provider_cache_namespace, "provider cache namespace"
        ),
    }
    return canonical_fingerprint(
        {
            "config": config.to_dict(),
            "provider": provider,
            "canonical_text_version": _non_empty_text(
                canonical_text_version, "canonical text version"
            ),
            "single_source_index_schema_version": _non_empty_text(
                single_source_index_schema_version,
                "single-source index schema version",
            ),
        }
    )


def _source_id_tuple(
    values: Sequence[str],
    *,
    label: str,
    require_non_empty: bool,
) -> tuple[str, ...]:
    if isinstance(values, (str, bytes)) or not isinstance(values, (tuple, list)):
        raise ValueError(f"{label} must be an array of source IDs")
    validated = tuple(validate_source_id(value, label=label) for value in values)
    if require_non_empty and not validated:
        raise ValueError(f"{label} must be explicitly provided and non-empty")
    if len(validated) != len(set(validated)):
        raise ValueError(f"{label} contains duplicate source IDs")
    return tuple(sorted(validated))


def _candidate_tuple(
    values: Sequence[MultiSourceRetrievalCandidate],
) -> tuple[MultiSourceRetrievalCandidate, ...]:
    if isinstance(values, (str, bytes)) or not isinstance(values, (tuple, list)):
        raise ValueError("retrieval result candidates must be an array")
    if not all(isinstance(value, MultiSourceRetrievalCandidate) for value in values):
        raise ValueError(
            "retrieval result candidates must contain MultiSourceRetrievalCandidate values"
        )
    return tuple(values)


def _source_int_map(
    value: Mapping[str, Any],
    *,
    expected_keys: tuple[str, ...],
    label: str,
) -> dict[str, int]:
    row = _strict_mapping(value, label)
    if set(row) != set(expected_keys):
        raise ValueError(f"{label} keys must equal searched_source_ids")
    output: dict[str, int] = {}
    for source_id in sorted(row):
        validate_source_id(source_id)
        count = row[source_id]
        if isinstance(count, bool) or not isinstance(count, int) or count < 0:
            raise ValueError(f"{label}.{source_id} must be a non-negative integer")
        output[source_id] = count
    return output


def _source_sha_map(
    value: Mapping[str, Any],
    *,
    expected_keys: tuple[str, ...],
    label: str,
) -> dict[str, str]:
    row = _strict_mapping(value, label)
    if set(row) != set(expected_keys):
        raise ValueError(f"{label} keys must equal searched_source_ids")
    return {
        source_id: _sha256(row[source_id], f"{label}.{source_id}")
        for source_id in sorted(row)
    }


def _require_bundle(corpus: MultiSourceCorpus, source_id: str):
    for bundle in corpus.bundles:
        if bundle.source_id == source_id:
            return bundle
    raise ValueError(f"corpus does not contain source bundle: {source_id}")


def _strict_mapping(value: Any, label: str) -> Mapping[str, Any]:
    if not isinstance(value, Mapping):
        raise ValueError(f"{label} must be an object")
    if not all(isinstance(key, str) for key in value):
        raise ValueError(f"{label} keys must be strings")
    return value


def _require_exact_fields(
    row: Mapping[str, Any], *, required: set[str], label: str
) -> None:
    missing = sorted(required - set(row))
    unknown = sorted(set(row) - required)
    if missing:
        raise ValueError(f"{label} is missing required fields: {missing}")
    if unknown:
        raise ValueError(f"{label} contains unsupported fields: {unknown}")


def _raw_string_tuple(value: Any, label: str) -> tuple[str, ...]:
    if not isinstance(value, list) or not all(isinstance(item, str) for item in value):
        raise ValueError(f"{label} must be an array of strings")
    return tuple(value)


def _positive_integer(value: Any, label: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        raise ValueError(f"{label} must be a positive integer")
    return value


def _number(value: Any, label: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{label} must be numeric")
    number = float(value)
    if not math.isfinite(number):
        raise ValueError(f"{label} must be finite")
    return number


def _score(value: Any, label: str) -> float:
    score = _number(value, label)
    if not -1.0 <= score <= 1.0:
        raise ValueError(f"{label} must be in [-1, 1]")
    return score


def _sha256(value: Any, label: str) -> str:
    if not isinstance(value, str):
        raise ValueError(f"{label} must be a SHA-256 string")
    if len(value) != 64 or any(character not in "0123456789abcdef" for character in value):
        raise ValueError(f"{label} must be lowercase SHA-256")
    return value


def _non_empty_text(value: Any, label: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{label} must not be empty")
    return value.strip()
