from __future__ import annotations

import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Mapping

from auto_video.language import PIPELINE_LANGUAGE_POLICY_VERSION

CACHE_SCHEMA_VERSION = "1.0.0"


def canonical_sha256(value: Any) -> str:
    return hashlib.sha256(
        json.dumps(
            value,
            ensure_ascii=False,
            sort_keys=True,
            separators=(",", ":"),
        ).encode("utf-8")
    ).hexdigest()


def structured_backend_cache_identity(backend: Any) -> dict[str, Any]:
    config = getattr(backend, "config", None)
    api_key = str(getattr(config, "api_key", ""))
    failover_identity = getattr(
        getattr(backend, "session", None),
        "failover_identity",
        None,
    )
    return {
        "language_policy": PIPELINE_LANGUAGE_POLICY_VERSION,
        "backend_class": f"{type(backend).__module__}.{type(backend).__qualname__}",
        "backend_name": str(getattr(backend, "name", type(backend).__name__)),
        "model": str(getattr(backend, "model_name", "")),
        "api_mode": str(getattr(backend, "api_mode", "")),
        "endpoint": str(getattr(backend, "endpoint", "")),
        "image_detail": str(getattr(config, "image_detail", "")),
        "max_tokens": getattr(config, "max_tokens", None),
        "temperature": getattr(config, "temperature", None),
        "model_failover": (
            dict(failover_identity)
            if isinstance(failover_identity, Mapping)
            else None
        ),
        "credential_fingerprint": (
            hashlib.sha256(api_key.encode("utf-8")).hexdigest() if api_key else None
        ),
    }


class CanonicalBatchCache:
    """Crash-safe exact-input cache for structured model batches."""

    def __init__(self, root: Path | str, *, namespace: str) -> None:
        self.root = Path(root).expanduser().resolve()
        self.namespace = namespace.strip()
        if not self.namespace:
            raise ValueError("batch cache namespace must not be empty")
        self.audit_records: list[dict[str, Any]] = []

    def load_or_compute(
        self,
        *,
        identity: Mapping[str, Any],
        request: Mapping[str, Any],
        compute: Callable[[], dict[str, Any]],
        validate: Callable[[Mapping[str, Any]], None],
    ) -> dict[str, Any]:
        identity_sha256 = canonical_sha256(dict(identity))
        request_sha256 = canonical_sha256(dict(request))
        cache_key = canonical_sha256(
            {
                "schema_version": CACHE_SCHEMA_VERSION,
                "namespace": self.namespace,
                "identity_sha256": identity_sha256,
                "request_sha256": request_sha256,
            }
        )
        path = self.root / self.namespace / cache_key[:2] / f"{cache_key}.json"
        if path.is_file():
            payload = json.loads(path.read_text(encoding="utf-8"))
            self._validate_envelope(
                payload,
                cache_key=cache_key,
                identity_sha256=identity_sha256,
                request_sha256=request_sha256,
            )
            result = payload["result"]
            validate(result)
            if canonical_sha256(result) != payload["result_sha256"]:
                raise ValueError("batch cache result hash mismatch")
            self.audit_records.append(
                {
                    "namespace": self.namespace,
                    "cache_key": cache_key,
                    "status": "hit",
                    "result_sha256": payload["result_sha256"],
                }
            )
            return dict(result)

        result = compute()
        if not isinstance(result, Mapping):
            raise ValueError("batch cache compute result must be an object")
        validate(result)
        normalized = dict(result)
        envelope = {
            "schema_version": CACHE_SCHEMA_VERSION,
            "namespace": self.namespace,
            "cache_key": cache_key,
            "identity_sha256": identity_sha256,
            "request_sha256": request_sha256,
            "result_sha256": canonical_sha256(normalized),
            "created_at": datetime.now(timezone.utc).isoformat(),
            "result": normalized,
        }
        path.parent.mkdir(parents=True, exist_ok=True)
        temporary = path.with_suffix(".tmp")
        temporary.write_text(
            json.dumps(envelope, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
            newline="\n",
        )
        temporary.replace(path)
        self.audit_records.append(
            {
                "namespace": self.namespace,
                "cache_key": cache_key,
                "status": "miss_written",
                "result_sha256": envelope["result_sha256"],
            }
        )
        return normalized

    def _validate_envelope(
        self,
        payload: Any,
        *,
        cache_key: str,
        identity_sha256: str,
        request_sha256: str,
    ) -> None:
        if not isinstance(payload, Mapping):
            raise ValueError("batch cache entry must be an object")
        expected = {
            "schema_version": CACHE_SCHEMA_VERSION,
            "namespace": self.namespace,
            "cache_key": cache_key,
            "identity_sha256": identity_sha256,
            "request_sha256": request_sha256,
        }
        for field, value in expected.items():
            if payload.get(field) != value:
                raise ValueError(f"batch cache identity mismatch: {field}")
        if not isinstance(payload.get("result"), Mapping):
            raise ValueError("batch cache entry lacks a structured result")
        if not isinstance(payload.get("result_sha256"), str):
            raise ValueError("batch cache entry lacks a result hash")
