from __future__ import annotations

"""LEGACY experiment/compatibility adapters; not reachable from production pipeline v2."""

import hashlib
import importlib
import json
import math
import os
import re
import unicodedata
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Protocol, Sequence, runtime_checkable

import requests


CANONICAL_TEXT_VERSION = "shot-canonical-text-v1"


@runtime_checkable
class EmbeddingProvider(Protocol):
    """Model-neutral contract for remote, local-text, and multimodal adapters."""

    name: str
    model_name: str
    cache_namespace: str

    def embed(self, texts: list[str]) -> list[list[float]]:
        ...


@dataclass(frozen=True)
class OpenAICompatibleEmbeddingConfig:
    base_url: str
    api_key: str
    model: str
    dimensions: int | None = None
    timeout: float = 60.0
    batch_size: int = 64

    def validate(self) -> None:
        if not self.base_url.strip():
            raise ValueError("embedding base_url must not be empty")
        if not self.api_key.strip():
            raise ValueError("embedding api_key must not be empty")
        if not self.model.strip():
            raise ValueError("embedding model must not be empty")
        if self.dimensions is not None and self.dimensions <= 0:
            raise ValueError("embedding dimensions must be positive")
        if self.batch_size <= 0:
            raise ValueError("embedding batch_size must be positive")


class OpenAICompatibleEmbeddingProvider:
    name = "openai-compatible-embedding"

    def __init__(
        self,
        config: OpenAICompatibleEmbeddingConfig,
        *,
        session: requests.Session | Any | None = None,
    ) -> None:
        config.validate()
        self.config = config
        self.session = session or requests.Session()
        self.model_name = config.model
        self.audit_records: list[dict[str, Any]] = []
        namespace_payload = {
            "adapter": self.name,
            "base_url": config.base_url.rstrip("/"),
            "model": config.model,
            "dimensions": config.dimensions,
        }
        digest = hashlib.sha256(
            json.dumps(namespace_payload, sort_keys=True).encode("utf-8")
        ).hexdigest()[:16]
        self.cache_namespace = f"{self.name}:{digest}"

    def embed(self, texts: list[str]) -> list[list[float]]:
        if not texts:
            return []
        output: list[list[float]] = []
        for offset in range(0, len(texts), self.config.batch_size):
            output.extend(self._embed_batch(texts[offset : offset + self.config.batch_size]))
        return _validate_vectors(output, expected_count=len(texts))

    def _embed_batch(self, texts: list[str]) -> list[list[float]]:
        body: dict[str, Any] = {"model": self.config.model, "input": texts}
        if self.config.dimensions is not None:
            body["dimensions"] = self.config.dimensions
        started_at = datetime.now(timezone.utc).isoformat()
        response = self.session.post(
            _embedding_endpoint(self.config.base_url),
            headers={
                "Authorization": f"Bearer {self.config.api_key}",
                "Content-Type": "application/json",
            },
            json=body,
            timeout=self.config.timeout,
        )
        response.raise_for_status()
        payload = response.json()
        rows = payload.get("data") if isinstance(payload, dict) else None
        if not isinstance(rows, list):
            raise ValueError("embedding response must contain a data array")
        ordered = sorted(rows, key=lambda row: int(row.get("index", 0)))
        vectors = [row.get("embedding") for row in ordered if isinstance(row, dict)]
        validated = _validate_vectors(vectors, expected_count=len(texts))
        self.audit_records.append(
            {
                "task": "embedding",
                "backend": self.name,
                "model": self.config.model,
                "endpoint_type": "v1/embeddings",
                "started_at": started_at,
                "finished_at": datetime.now(timezone.utc).isoformat(),
                "input_count": len(texts),
                "input_sha256": hashlib.sha256(
                    json.dumps(texts, ensure_ascii=False).encode("utf-8")
                ).hexdigest(),
                "response_sha256": hashlib.sha256(
                    getattr(response, "content", b"")
                    or json.dumps(
                        payload, ensure_ascii=False, sort_keys=True
                    ).encode("utf-8")
                ).hexdigest(),
                "usage": dict(payload.get("usage") or {}),
                "dimension": len(validated[0]),
                "success": True,
            }
        )
        return validated


class HashingEmbeddingProvider:
    """Deterministic offline fixture/demo provider; not a semantic production model."""

    name = "local-hashing-embedding"

    def __init__(
        self,
        *,
        dimensions: int = 384,
        model_name: str = "local-hashing-demo-v1",
    ) -> None:
        if dimensions <= 0:
            raise ValueError("hashing embedding dimensions must be positive")
        self.dimensions = dimensions
        self.model_name = model_name
        self.cache_namespace = f"{self.name}:{model_name}:{dimensions}"

    def embed(self, texts: list[str]) -> list[list[float]]:
        return [self._embed_one(text) for text in texts]

    def _embed_one(self, text: str) -> list[float]:
        tokens = _tokens(text)
        features = [(token, 1.0) for token in tokens]
        features.extend(
            (f"{left}_{right}", 0.5) for left, right in zip(tokens, tokens[1:])
        )
        vector = [0.0] * self.dimensions
        for feature, weight in features:
            digest = hashlib.blake2b(feature.encode("utf-8"), digest_size=8).digest()
            index = int.from_bytes(digest, "little") % self.dimensions
            vector[index] += weight
        return _l2_normalize(vector)


@dataclass(frozen=True)
class CachedEmbeddingResult:
    vectors: list[list[float]]
    cache_hits: int
    cache_misses: int
    text_hashes: list[str]


class EmbeddingCache:
    def __init__(self, cache_dir: Path) -> None:
        self.cache_dir = cache_dir.expanduser().resolve()
        self.cache_dir.mkdir(parents=True, exist_ok=True)

    def embed(
        self,
        texts: Sequence[str],
        provider: EmbeddingProvider,
        *,
        force: bool = False,
    ) -> CachedEmbeddingResult:
        if not texts:
            return CachedEmbeddingResult([], 0, 0, [])
        normalized_texts = [str(text).strip() for text in texts]
        if any(not text for text in normalized_texts):
            raise ValueError("embedding text must not be empty")
        text_hashes = [hashlib.sha256(text.encode("utf-8")).hexdigest() for text in normalized_texts]
        keys = [self._key(provider, text_hash) for text_hash in text_hashes]
        vectors_by_key: dict[str, list[float]] = {}
        missing_by_key: dict[str, str] = {}
        cache_hits = 0

        for key, text in zip(keys, normalized_texts):
            if key in vectors_by_key or key in missing_by_key:
                cache_hits += 1
                continue
            cached = None if force else self._read(key, provider)
            if cached is None:
                missing_by_key[key] = text
            else:
                vectors_by_key[key] = cached
                cache_hits += 1

        if missing_by_key:
            missing_keys = list(missing_by_key)
            generated = provider.embed([missing_by_key[key] for key in missing_keys])
            generated = _validate_vectors(generated, expected_count=len(missing_keys))
            for key, vector in zip(missing_keys, generated):
                vectors_by_key[key] = vector
                self._write(key, provider, vector)

        vectors = [vectors_by_key[key] for key in keys]
        vectors = _validate_vectors(vectors, expected_count=len(normalized_texts))
        return CachedEmbeddingResult(
            vectors=vectors,
            cache_hits=cache_hits,
            cache_misses=len(missing_by_key),
            text_hashes=text_hashes,
        )

    def _key(self, provider: EmbeddingProvider, text_hash: str) -> str:
        payload = f"{provider.cache_namespace}\0{CANONICAL_TEXT_VERSION}\0{text_hash}"
        return hashlib.sha256(payload.encode("utf-8")).hexdigest()

    def _read(
        self, key: str, provider: EmbeddingProvider
    ) -> list[float] | None:
        path = self.cache_dir / f"{key}.json"
        if not path.is_file():
            return None
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
            if data.get("cache_namespace") != provider.cache_namespace:
                return None
            vectors = _validate_vectors([data.get("vector")], expected_count=1)
            return vectors[0]
        except (OSError, ValueError, TypeError, json.JSONDecodeError):
            return None

    def _write(
        self, key: str, provider: EmbeddingProvider, vector: list[float]
    ) -> None:
        path = self.cache_dir / f"{key}.json"
        temporary = path.with_suffix(".json.tmp")
        payload = {
            "cache_key": key,
            "provider": provider.name,
            "model": provider.model_name,
            "cache_namespace": provider.cache_namespace,
            "canonical_text_version": CANONICAL_TEXT_VERSION,
            "dimension": len(vector),
            "created_at": datetime.now(timezone.utc).isoformat(),
            "vector": vector,
        }
        temporary.write_text(
            json.dumps(payload, ensure_ascii=False, separators=(",", ":")),
            encoding="utf-8",
            newline="\n",
        )
        os.replace(temporary, path)


def canonical_shot_text(shot: dict[str, Any]) -> str:
    """Build stable searchable text from every semantic field in a shot."""

    entities = shot.get("entities") if isinstance(shot.get("entities"), dict) else {}
    fields = [
        ("Description", _text_value(shot.get("visual_description"))),
        ("People", _list_value(entities.get("people"))),
        ("Objects", _list_value(entities.get("objects"))),
        ("Locations", _list_value(entities.get("locations"))),
        ("Actions", _list_value(shot.get("actions"))),
        ("Scene", _text_value(shot.get("scene_type"))),
        ("Time", _text_value(shot.get("time_period"))),
        ("OCR", _text_value(shot.get("ocr_text"))),
    ]
    rows = [f"{label}: {value}" for label, value in fields if value]
    if not rows:
        shot_id = str(shot.get("shot_id") or "unknown_shot")
        return f"Shot: {shot_id}"
    return "\n".join(rows)


def embed_text(text: str, provider: EmbeddingProvider) -> list[float]:
    vectors = provider.embed([text])
    return _validate_vectors(vectors, expected_count=1)[0]


def load_local_embedding_provider(spec: str) -> EmbeddingProvider:
    """Load sentence-transformers, CLIP/SigLIP, or another local adapter factory."""

    if ":" not in spec:
        raise ValueError("local embedding provider must use module:factory")
    module_name, factory_name = spec.split(":", 1)
    factory = getattr(importlib.import_module(module_name), factory_name)
    provider = factory()
    _validate_provider(provider)
    return provider


def create_embedding_provider(
    spec: str,
    *,
    base_url: str | None = None,
    api_key: str | None = None,
    model: str | None = None,
    dimensions: int | None = None,
    timeout: float = 60.0,
    batch_size: int = 64,
) -> EmbeddingProvider:
    normalized = spec.strip().casefold()
    if normalized == "hashing":
        return HashingEmbeddingProvider(
            dimensions=dimensions or 384,
            model_name=model or "local-hashing-demo-v1",
        )
    if normalized == "openai-compatible":
        resolved_base_url = base_url or os.environ.get("EMBEDDING_BASE_URL", "")
        resolved_api_key = api_key or os.environ.get("EMBEDDING_API_KEY", "")
        resolved_model = model or os.environ.get("EMBEDDING_MODEL", "")
        return OpenAICompatibleEmbeddingProvider(
            OpenAICompatibleEmbeddingConfig(
                base_url=resolved_base_url,
                api_key=resolved_api_key,
                model=resolved_model,
                dimensions=dimensions,
                timeout=timeout,
                batch_size=batch_size,
            )
        )
    return load_local_embedding_provider(spec)


def _validate_provider(provider: Any) -> None:
    for attribute in ("name", "model_name", "cache_namespace"):
        if not str(getattr(provider, attribute, "")).strip():
            raise TypeError(f"embedding provider requires {attribute}")
    if not callable(getattr(provider, "embed", None)):
        raise TypeError("embedding provider requires embed(texts)")


def _embedding_endpoint(base_url: str) -> str:
    url = base_url.rstrip("/")
    return url if url.endswith("/embeddings") else f"{url}/embeddings"


def _validate_vectors(
    vectors: Any, *, expected_count: int
) -> list[list[float]]:
    if not isinstance(vectors, list) or len(vectors) != expected_count:
        raise ValueError(
            f"embedding provider returned {len(vectors) if isinstance(vectors, list) else 'invalid'} "
            f"vectors for {expected_count} texts"
        )
    output: list[list[float]] = []
    dimension: int | None = None
    for vector in vectors:
        if not isinstance(vector, list) or not vector:
            raise ValueError("embedding vector must be a non-empty array")
        converted: list[float] = []
        for value in vector:
            if isinstance(value, bool):
                raise ValueError("embedding vector values must be finite numbers")
            number = float(value)
            if not math.isfinite(number):
                raise ValueError("embedding vector values must be finite numbers")
            converted.append(number)
        if dimension is None:
            dimension = len(converted)
        elif len(converted) != dimension:
            raise ValueError("all embedding vectors must have the same dimension")
        output.append(converted)
    return output


def _l2_normalize(vector: Sequence[float]) -> list[float]:
    norm = math.sqrt(sum(value * value for value in vector))
    if norm == 0.0:
        return [0.0 for _ in vector]
    return [float(value / norm) for value in vector]


def _tokens(text: str) -> list[str]:
    normalized = unicodedata.normalize("NFKC", str(text)).casefold()
    return re.findall(r"[^\W_]+", normalized, flags=re.UNICODE)


def _text_value(value: Any) -> str:
    text = str(value).strip() if value is not None else ""
    return "" if text.casefold() in {"", "unknown", "none", "null"} else text


def _list_value(value: Any) -> str:
    if not isinstance(value, list):
        return ""
    rows: list[str] = []
    seen: set[str] = set()
    for item in value:
        text = _text_value(item)
        key = text.casefold()
        if text and key not in seen:
            rows.append(text)
            seen.add(key)
    return ", ".join(rows)
