from __future__ import annotations

"""LEGACY index experiments; active production v2 never builds or reads these artifacts."""

import copy
import hashlib
import json
import os
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping

import numpy as np

from .embedding import (
    CANONICAL_TEXT_VERSION,
    EmbeddingCache,
    EmbeddingProvider,
    OpenAICompatibleEmbeddingProvider,
    canonical_shot_text,
)
from .schema import SUPPORTED_SCHEMA_VERSIONS


INDEX_SCHEMA_VERSION = "1.0.0"


@dataclass(frozen=True)
class IndexBuildResult:
    index_dir: Path
    embedded_catalog: Path
    shot_count: int
    dimension: int
    cache_hits: int
    cache_misses: int
    index_reused: bool


def build_shot_index(
    catalog_path: Path,
    *,
    index_dir: Path,
    provider: EmbeddingProvider,
    output_catalog: Path | None = None,
    cache_dir: Path | None = None,
    provider_spec: str | None = None,
    force_embeddings: bool = False,
) -> IndexBuildResult:
    """Embed all shots and build a local cosine-similarity FAISS index."""

    catalog_path = catalog_path.expanduser().resolve()
    index_dir = index_dir.expanduser().resolve()
    output_catalog = (
        output_catalog.expanduser().resolve()
        if output_catalog is not None
        else catalog_path.with_name("shot_catalog_embedded.json")
    )
    cache_dir = (
        cache_dir.expanduser().resolve()
        if cache_dir is not None
        else index_dir.parent / ".shot_embedding_cache"
    )
    if not catalog_path.is_file():
        raise FileNotFoundError(catalog_path)
    catalog = json.loads(catalog_path.read_text(encoding="utf-8"))
    shots = catalog.get("shots") if isinstance(catalog, dict) else None
    if not isinstance(shots, list) or not shots:
        raise ValueError("shot catalog must contain a non-empty shots array")
    shot_ids = [str(shot.get("shot_id") or "").strip() for shot in shots]
    if any(not shot_id for shot_id in shot_ids):
        raise ValueError("every shot requires a non-empty shot_id")
    if len(set(shot_ids)) != len(shot_ids):
        raise ValueError("shot_id values must be unique")

    canonical_texts = [canonical_shot_text(shot) for shot in shots]
    cached = EmbeddingCache(cache_dir).embed(
        canonical_texts,
        provider,
        force=force_embeddings,
    )
    matrix = _normalized_matrix(cached.vectors)
    dimension = int(matrix.shape[1])
    source_catalog_version = str(catalog.get("schema_version") or "unknown")
    embedded_catalog_version = (
        source_catalog_version
        if source_catalog_version in SUPPORTED_SCHEMA_VERSIONS
        else "1.2.0"
    )
    generated_at = datetime.now(timezone.utc).isoformat()

    embedded_catalog = copy.deepcopy(catalog)
    embedded_catalog["schema_version"] = embedded_catalog_version
    for index, shot in enumerate(embedded_catalog["shots"]):
        shot["embedding"] = {
            "model": provider.model_name,
            "dimension": dimension,
            "vector": [float(value) for value in matrix[index].tolist()],
            "generated_at": generated_at,
            "source_catalog_version": source_catalog_version,
            "canonical_text_hash": cached.text_hashes[index],
        }
    analysis = embedded_catalog.setdefault("analysis", {})
    analysis["embedding"] = {
        "provider": provider.name,
        "model": provider.model_name,
        "dimension": dimension,
        "generated_at": generated_at,
        "source_catalog": str(catalog_path),
        "source_catalog_version": source_catalog_version,
        "canonical_text_version": CANONICAL_TEXT_VERSION,
        "cache_dir": str(cache_dir),
        "cache_hits": cached.cache_hits,
        "cache_misses": cached.cache_misses,
    }
    _atomic_write_json(output_catalog, embedded_catalog)

    metadata = {
        "schema_version": INDEX_SCHEMA_VERSION,
        "items": [
            {
                "row": index,
                "shot_id": shot_ids[index],
                "start_time": float(shot.get("start_time", 0.0)),
                "end_time": float(shot.get("end_time", 0.0)),
                "description": str(shot.get("visual_description") or ""),
            }
            for index, shot in enumerate(shots)
        ],
    }
    fingerprint = _index_fingerprint(
        cached.text_hashes,
        provider.cache_namespace,
        dimension,
        metadata["items"],
    )
    config = {
        "schema_version": INDEX_SCHEMA_VERSION,
        "index_type": "IndexFlatIP",
        "metric": "cosine",
        "dimension": dimension,
        "shot_count": len(shots),
        "embedding_provider": provider.name,
        "embedding_model": provider.model_name,
        "provider_spec": provider_spec or _provider_spec(provider),
        "provider_config": _safe_provider_config(provider),
        "cache_namespace": provider.cache_namespace,
        "canonical_text_version": CANONICAL_TEXT_VERSION,
        "source_catalog": str(catalog_path),
        "source_catalog_version": source_catalog_version,
        "embedded_catalog": str(output_catalog),
        "embedded_catalog_version": embedded_catalog_version,
        "fingerprint": fingerprint,
        "built_at": generated_at,
    }

    index_dir.mkdir(parents=True, exist_ok=True)
    index_path = index_dir / "index.faiss"
    metadata_path = index_dir / "metadata.json"
    config_path = index_dir / "config.json"
    index_reused = _can_reuse_index(
        index_path,
        metadata_path,
        config_path,
        expected_fingerprint=fingerprint,
    )
    if not index_reused:
        faiss = _import_faiss()
        index = faiss.IndexFlatIP(dimension)
        index.add(matrix)
        temporary_index = index_path.with_suffix(".faiss.tmp")
        serialized = faiss.serialize_index(index)
        temporary_index.write_bytes(bytes(serialized))
        os.replace(temporary_index, index_path)
        _atomic_write_json(metadata_path, metadata)
        _atomic_write_json(config_path, config)

    return IndexBuildResult(
        index_dir=index_dir,
        embedded_catalog=output_catalog,
        shot_count=len(shots),
        dimension=dimension,
        cache_hits=cached.cache_hits,
        cache_misses=cached.cache_misses,
        index_reused=index_reused,
    )


def search_shot_index(
    query: str,
    *,
    index_dir: Path,
    provider: EmbeddingProvider,
    top_k: int = 5,
    cache_dir: Path | None = None,
    min_score: float | None = None,
) -> list[dict[str, Any]]:
    query = query.strip()
    if not query:
        raise ValueError("search query must not be empty")
    if top_k <= 0:
        raise ValueError("top_k must be positive")
    index_dir = index_dir.expanduser().resolve()
    config = _read_json(index_dir / "config.json")
    metadata = _read_json(index_dir / "metadata.json")
    items = metadata.get("items") if isinstance(metadata, dict) else None
    if not isinstance(items, list):
        raise ValueError("index metadata must contain an items array")
    if provider.model_name != config.get("embedding_model"):
        raise ValueError(
            f"query provider model {provider.model_name!r} does not match index model "
            f"{config.get('embedding_model')!r}"
        )
    if provider.cache_namespace != config.get("cache_namespace"):
        raise ValueError("query provider configuration does not match index configuration")

    query_cache = EmbeddingCache(
        cache_dir.expanduser().resolve()
        if cache_dir is not None
        else index_dir / ".query_embedding_cache"
    )
    cached = query_cache.embed([query], provider)
    query_matrix = _normalized_matrix(cached.vectors)
    expected_dimension = int(config.get("dimension", 0))
    if query_matrix.shape[1] != expected_dimension:
        raise ValueError(
            f"query dimension {query_matrix.shape[1]} does not match index "
            f"dimension {expected_dimension}"
        )

    faiss = _import_faiss()
    serialized = np.frombuffer((index_dir / "index.faiss").read_bytes(), dtype="uint8")
    index = faiss.deserialize_index(serialized)
    limit = min(top_k, int(index.ntotal))
    scores, rows = index.search(query_matrix, limit)
    results: list[dict[str, Any]] = []
    for score, row_index in zip(scores[0].tolist(), rows[0].tolist()):
        if row_index < 0:
            continue
        if min_score is not None and score < min_score:
            continue
        item = items[row_index]
        results.append(
            {
                "shot_id": str(item["shot_id"]),
                "score": round(float(score), 6),
                "start_time": float(item["start_time"]),
                "end_time": float(item["end_time"]),
                "description": str(item.get("description") or ""),
            }
        )
    return results


def load_index_config(index_dir: Path) -> dict[str, Any]:
    return _read_json(index_dir.expanduser().resolve() / "config.json")


def write_search_results(path: Path, data: Any) -> Path:
    path = path.expanduser().resolve()
    _atomic_write_json(path, data)
    return path


def _normalized_matrix(vectors: list[list[float]]) -> np.ndarray:
    if not vectors:
        raise ValueError("cannot build an index without embeddings")
    matrix = np.asarray(vectors, dtype="float32")
    if matrix.ndim != 2 or matrix.shape[1] <= 0:
        raise ValueError("embeddings must form a non-empty two-dimensional matrix")
    if not np.isfinite(matrix).all():
        raise ValueError("embeddings must contain only finite values")
    norms = np.linalg.norm(matrix, axis=1)
    if np.any(norms == 0):
        raise ValueError("zero-length embeddings cannot be indexed with cosine similarity")
    matrix /= norms[:, np.newaxis]
    return np.ascontiguousarray(matrix, dtype="float32")


def _index_fingerprint(
    text_hashes: list[str],
    cache_namespace: str,
    dimension: int,
    metadata_items: list[dict[str, Any]],
) -> str:
    payload = {
        "text_hashes": text_hashes,
        "cache_namespace": cache_namespace,
        "dimension": dimension,
        "metadata_items": metadata_items,
        "canonical_text_version": CANONICAL_TEXT_VERSION,
    }
    return hashlib.sha256(
        json.dumps(payload, sort_keys=True).encode("utf-8")
    ).hexdigest()


def _can_reuse_index(
    index_path: Path,
    metadata_path: Path,
    config_path: Path,
    *,
    expected_fingerprint: str,
) -> bool:
    if not index_path.is_file() or not metadata_path.is_file() or not config_path.is_file():
        return False
    try:
        config = _read_json(config_path)
        metadata = _read_json(metadata_path)
        return (
            config.get("fingerprint") == expected_fingerprint
            and isinstance(metadata.get("items"), list)
            and len(metadata["items"]) == int(config.get("shot_count", -1))
        )
    except (OSError, ValueError, json.JSONDecodeError):
        return False


def _provider_spec(provider: EmbeddingProvider) -> str:
    if provider.name == "local-hashing-embedding":
        return "hashing"
    if provider.name == "openai-compatible-embedding":
        return "openai-compatible"
    return provider.name


def _safe_provider_config(provider: EmbeddingProvider) -> dict[str, Any]:
    if provider.name == "local-hashing-embedding":
        return {"dimensions": getattr(provider, "dimensions", None)}
    if isinstance(provider, OpenAICompatibleEmbeddingProvider):
        return {
            "base_url": provider.config.base_url,
            "dimensions": provider.config.dimensions,
            "timeout": provider.config.timeout,
            "batch_size": provider.config.batch_size,
        }
    return {}


def _import_faiss() -> Any:
    try:
        import faiss
    except ImportError as exc:
        raise RuntimeError(
            "FAISS is required for shot retrieval; install faiss-cpu in this environment"
        ) from exc
    return faiss


def _read_json(path: Path) -> dict[str, Any]:
    if not path.is_file():
        raise FileNotFoundError(path)
    data = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ValueError(f"{path.name} must contain a JSON object")
    return data


def _atomic_write_json(path: Path, data: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(data, ensure_ascii=False, indent=2),
        encoding="utf-8",
        newline="\n",
    )
    os.replace(temporary, path)
