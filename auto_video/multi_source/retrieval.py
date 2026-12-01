from __future__ import annotations

import json
import os
from dataclasses import replace
from pathlib import Path
from types import MappingProxyType
from typing import Any, Mapping

from auto_video.shot_intelligence.embedding import (
    CANONICAL_TEXT_VERSION,
    EmbeddingProvider,
)
from auto_video.shot_intelligence.retrieval import (
    INDEX_SCHEMA_VERSION,
    build_shot_index,
    load_index_config,
    search_shot_index,
)
from auto_video.source_identity import make_namespaced_id

from .retrieval_schema import (
    MULTI_SOURCE_RETRIEVAL_METHOD,
    MultiSourceRetrievalCandidate,
    MultiSourceRetrievalConfig,
    MultiSourceRetrievalQuery,
    MultiSourceRetrievalResult,
    candidate_sort_key,
    retrieval_config_fingerprint,
)
from .schema import MultiSourceCorpus, SourceDocumentBundle


class MultiSourceCandidateRetriever:
    """Route strictly, reuse one independent existing single-source index per source."""

    def __init__(
        self,
        corpus: MultiSourceCorpus,
        *,
        provider: EmbeddingProvider,
        cache_root: Path | str,
        config: MultiSourceRetrievalConfig | None = None,
    ) -> None:
        if not isinstance(corpus, MultiSourceCorpus):
            raise ValueError("multi-source retrieval requires a MultiSourceCorpus")
        _validate_provider(provider)
        resolved_config = config or MultiSourceRetrievalConfig()
        if not isinstance(resolved_config, MultiSourceRetrievalConfig):
            raise ValueError("config must be a MultiSourceRetrievalConfig")
        for bundle in corpus.bundles:
            bundle.validate(corpus.registry)
        root = Path(cache_root).expanduser().resolve()
        root.mkdir(parents=True, exist_ok=True)
        self.corpus = corpus
        self.provider = provider
        self.cache_root = root
        self.config = resolved_config
        self._last_cache_audit: Mapping[str, Mapping[str, Any]] = MappingProxyType({})

    @property
    def retrieval_config_fingerprint(self) -> str:
        return retrieval_config_fingerprint(
            self.config,
            provider_name=str(self.provider.name),
            provider_model=str(self.provider.model_name),
            provider_cache_namespace=str(self.provider.cache_namespace),
            canonical_text_version=CANONICAL_TEXT_VERSION,
            single_source_index_schema_version=INDEX_SCHEMA_VERSION,
        )

    @property
    def last_cache_audit(self) -> Mapping[str, Mapping[str, Any]]:
        return self._last_cache_audit

    def retrieve(
        self,
        query: MultiSourceRetrievalQuery,
    ) -> MultiSourceRetrievalResult:
        if not isinstance(query, MultiSourceRetrievalQuery):
            raise ValueError("retrieve() requires a MultiSourceRetrievalQuery")
        searched_source_ids = query.validate_corpus(self.corpus)
        per_source_depth = max(query.top_k, self.config.per_source_pool_size)
        bundles = {bundle.source_id: bundle for bundle in self.corpus.bundles}
        source_candidate_counts: dict[str, int] = {}
        source_catalog_fingerprints: dict[str, str] = {}
        cache_audit: dict[str, Mapping[str, Any]] = {}
        candidates: list[MultiSourceRetrievalCandidate] = []

        for source_id in searched_source_ids:
            bundle = bundles[source_id]
            bundle.validate(self.corpus.registry)
            source_catalog_fingerprints[source_id] = bundle.shot_catalog_fingerprint
            source_candidates, audit = self._retrieve_source(
                bundle,
                query=query,
                top_k=per_source_depth,
            )
            source_candidate_counts[source_id] = len(source_candidates)
            cache_audit[source_id] = MappingProxyType(dict(audit))
            candidates.extend(source_candidates)

        deduplicated: dict[str, MultiSourceRetrievalCandidate] = {}
        for candidate in sorted(candidates, key=candidate_sort_key):
            if candidate.qualified_shot_id in deduplicated:
                raise ValueError(
                    "duplicate qualified candidate returned across source retrievers: "
                    f"{candidate.qualified_shot_id}"
                )
            deduplicated[candidate.qualified_shot_id] = candidate
        globally_ranked = sorted(deduplicated.values(), key=candidate_sort_key)[
            : query.top_k
        ]
        globally_ranked = [
            replace(candidate, rank=rank)
            for rank, candidate in enumerate(globally_ranked, start=1)
        ]
        result = MultiSourceRetrievalResult(
            query=query,
            corpus_fingerprint=self.corpus.fingerprint,
            retrieval_config_fingerprint=self.retrieval_config_fingerprint,
            candidates=tuple(globally_ranked),
            searched_source_ids=searched_source_ids,
            source_candidate_counts=source_candidate_counts,
            source_catalog_fingerprints=source_catalog_fingerprints,
            per_source_retrieval_depth=per_source_depth,
            global_return_count=len(globally_ranked),
        )
        result.validate_corpus(
            self.corpus,
            expected_config_fingerprint=self.retrieval_config_fingerprint,
            expected_query=query,
        )
        self._last_cache_audit = MappingProxyType(cache_audit)
        return result

    def _retrieve_source(
        self,
        bundle: SourceDocumentBundle,
        *,
        query: MultiSourceRetrievalQuery,
        top_k: int,
    ) -> tuple[list[MultiSourceRetrievalCandidate], dict[str, Any]]:
        source_id = bundle.source_id
        catalog_fingerprint = bundle.shot_catalog_fingerprint
        source_root = self.cache_root / "sources" / source_id
        catalog_root = source_root / catalog_fingerprint
        if not bundle.shot_catalog.shots:
            return [], {
                "source_id": source_id,
                "catalog_fingerprint": catalog_fingerprint,
                "index_reused": False,
                "embedding_cache_hits": 0,
                "embedding_cache_misses": 0,
                "index_fingerprint": None,
            }

        catalog_path = catalog_root / "shot_catalog.json"
        _write_cached_catalog(catalog_path, bundle.shot_catalog.to_dict())
        index_dir = catalog_root / "index"
        build = build_shot_index(
            catalog_path,
            index_dir=index_dir,
            provider=self.provider,
            output_catalog=catalog_root / "shot_catalog_embedded.json",
            cache_dir=source_root / "embedding_cache",
        )
        rows = search_shot_index(
            query.text,
            index_dir=index_dir,
            provider=self.provider,
            top_k=top_k,
            cache_dir=source_root / "query_embedding_cache",
            min_score=self.config.min_score,
        )
        candidates: list[MultiSourceRetrievalCandidate] = []
        for per_source_rank, row in enumerate(rows, start=1):
            shot_id = str(row.get("shot_id") or "")
            qualified = make_namespaced_id(source_id, shot_id)
            shot = self.corpus.require_shot(qualified)
            start = float(row["start_time"])
            end = float(row["end_time"])
            if abs(start - shot.start_time) > 1e-6 or abs(end - shot.end_time) > 1e-6:
                raise ValueError(
                    f"source {source_id} retrieval metadata disagrees with {qualified}"
                )
            score = float(row["score"])
            candidate = MultiSourceRetrievalCandidate(
                candidate_id=qualified,
                qualified_shot_id=qualified,
                source_id=source_id,
                shot_id=shot_id,
                source_start=start,
                source_end=end,
                score=score,
                semantic_score=score,
                rank=per_source_rank,
                per_source_rank=per_source_rank,
                retrieval_method=MULTI_SOURCE_RETRIEVAL_METHOD,
                source_catalog_fingerprint=catalog_fingerprint,
                query_fingerprint=query.fingerprint,
            )
            candidate.validate_corpus(self.corpus)
            candidates.append(candidate)

        index_config = load_index_config(index_dir)
        return candidates, {
            "source_id": source_id,
            "catalog_fingerprint": catalog_fingerprint,
            "index_reused": build.index_reused,
            "embedding_cache_hits": build.cache_hits,
            "embedding_cache_misses": build.cache_misses,
            "index_fingerprint": index_config.get("fingerprint"),
        }


def _validate_provider(provider: Any) -> None:
    for attribute in ("name", "model_name", "cache_namespace"):
        value = getattr(provider, attribute, None)
        if not isinstance(value, str) or not value.strip():
            raise ValueError(f"embedding provider requires non-empty {attribute}")
    if not callable(getattr(provider, "embed", None)):
        raise ValueError("embedding provider requires embed(texts)")


def _write_cached_catalog(path: Path, payload: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.is_file():
        try:
            existing = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            existing = None
        if existing == payload:
            return
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(payload, ensure_ascii=False, sort_keys=True, indent=2) + "\n",
        encoding="utf-8",
        newline="\n",
    )
    os.replace(temporary, path)
