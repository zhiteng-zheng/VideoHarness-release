from __future__ import annotations

import base64
import copy
import hashlib
import json
import mimetypes
import re
import threading
import time
from contextlib import nullcontext
from dataclasses import dataclass
from datetime import datetime, timezone
from email.utils import parsedate_to_datetime
from pathlib import Path
from typing import Any, Callable, Mapping, NoReturn, Sequence

import requests

from auto_video.model_inference.model_failover import (
    SOL_ASTRA_SHOT_VLM_POLICY_VERSION,
    SharedPhysicalRequestLimiter,
    failover_retry_exhausted,
    routed_model,
    routed_role,
)
from auto_video.model_inference.openai_api import (
    build_generation_payload,
    clear_request_error,
    endpoint_type,
    generation_endpoint,
    has_structured_format,
    is_codex_oauth_model,
    is_tailscale_relay_base_url,
    normalize_api_mode,
    requests_session_for_base_url,
    resolve_api_mode,
    response_text,
    set_structured_format,
    structured_format_type,
    validate_generation_backend,
)
from auto_video.model_inference.public_media import (
    PublicMediaStore,
    public_media_transport_label,
)
from auto_video.model_inference.media_prefetch import MediaPrefetchError

from .analyzers import ConservativeVisualExclusionError, FramePolicyExclusionError
from .schema import FrameSample, VisualAnalysis
from .semantic_schema import VISUAL_ANALYSIS_JSON_SCHEMA, visual_analysis_from_dict


PROMPT_PATH = Path(__file__).resolve().parent / "prompts" / "shot_semantic_analysis.txt"
SHOT_BATCH_PROMPT_VERSION = "shot-visual-analysis-batch-v1"


@dataclass(frozen=True)
class OpenAICompatibleConfig:
    base_url: str
    model: str
    api_key: str = ""
    timeout_seconds: float = 120.0
    max_tokens: int | None = None
    temperature: float | None = 0.0
    image_detail: str = "low"
    response_format: str = "auto"
    max_retries: int = 3
    api_mode: str = "auto"

    def validate(self) -> None:
        if not self.base_url.strip():
            raise ValueError("VLM base_url is required")
        if not self.model.strip():
            raise ValueError("VLM model is required")
        if self.response_format not in {"auto", "json_schema", "json_object", "none"}:
            raise ValueError("invalid response_format")
        if self.image_detail not in {"low", "high", "auto"}:
            raise ValueError("image_detail must be low, high, or auto")
        if self.max_retries <= 0:
            raise ValueError("max_retries must be positive")
        if self.max_tokens is not None and self.max_tokens <= 0:
            raise ValueError("max_tokens must be positive when configured")
        normalize_api_mode(self.api_mode)
        validate_generation_backend(base_url=self.base_url, model=self.model)


class OpenAICompatibleVLMAnalyzer:
    """Three-frame adapter using inline data or configured public image URLs."""

    def __init__(
        self,
        config: OpenAICompatibleConfig,
        *,
        prompt_path: Path | None = None,
        session: requests.Session | None = None,
        request_limiter: SharedPhysicalRequestLimiter | None = None,
        public_media_store: PublicMediaStore | None = None,
    ) -> None:
        config.validate()
        self.config = config
        self.prompt_path = (prompt_path or PROMPT_PATH).resolve()
        self.prompt = self.prompt_path.read_text(encoding="utf-8").strip()
        self.public_media_store = public_media_store
        self.public_media_identity = (
            dict(public_media_store.identity)
            if public_media_store is not None
            else None
        )
        self.prompt_hash = hashlib.sha256(self.prompt.encode("utf-8")).hexdigest()
        self.session = (
            session
            if session is not None
            else requests_session_for_base_url(config.base_url)
        )
        self.request_limiter = request_limiter
        self.api_mode = resolve_api_mode(
            api_mode=config.api_mode,
            base_url=config.base_url,
            model=config.model,
        )
        self.endpoint = generation_endpoint(config.base_url, self.api_mode)
        self.name = f"openai_compatible:{config.model}"
        failover_identity = getattr(self.session, "failover_identity", None)
        self.source_shot_retry_policy = (
            isinstance(failover_identity, Mapping)
            and (
                failover_identity.get("policy_version")
                == SOL_ASTRA_SHOT_VLM_POLICY_VERSION
                or failover_identity.get("model_four_attempts") is True
            )
        )
        if isinstance(failover_identity, Mapping):
            self.name = (
                f"openai_compatible:{config.model}->"
                f"{failover_identity.get('fallback_model')}"
            )
        self.audit_records: list[dict[str, Any]] = []
        self._last_request_model = config.model
        self._last_model_route: str | None = None
        self.analysis_exclusions: dict[str, dict[str, Any]] = {}
        self.analysis_exclusion_fingerprint: str | None = None
        self.analysis_exclusion_catalog_version = (
            "exact-hash-exclusion-with-catalog-aligned-source-range-v3"
        )
        namespace_source = (
            f"{config.base_url}|{config.model}|{config.image_detail}|"
            f"{config.response_format}|{self.api_mode}|{self.prompt_hash}|"
            f"public_media={json.dumps(self.public_media_identity, sort_keys=True) if self.public_media_identity else 'inline'}|"
            f"failover={json.dumps(failover_identity, sort_keys=True) if isinstance(failover_identity, Mapping) else 'none'}"
        )
        self.cache_namespace = hashlib.sha256(
            namespace_source.encode("utf-8")
        ).hexdigest()

    def inline_transport_cache_namespace(self, previous_media: Mapping[str, Any]) -> str:
        """Derive an old URL namespace using this exact prompt/model/policy."""
        if self.public_media_store is not None:
            raise ValueError("inline cache reuse requires direct image transport")
        failover = getattr(self.session, "failover_identity", None)
        source = (
            f"{self.config.base_url}|{self.config.model}|{self.config.image_detail}|"
            f"{self.config.response_format}|{self.api_mode}|{self.prompt_hash}|"
            f"public_media={json.dumps(dict(previous_media), sort_keys=True)}|"
            f"failover={json.dumps(failover, sort_keys=True) if isinstance(failover, Mapping) else 'none'}"
        )
        namespace = hashlib.sha256(source.encode("utf-8")).hexdigest()
        if hasattr(self, "_unbatched_cache_namespace"):
            namespace = hashlib.sha256(
                f"{namespace}|{SHOT_BATCH_PROMPT_VERSION}|batch_size={self.batch_size}".encode("utf-8")
            ).hexdigest()
        return namespace

    def set_analysis_exclusions(self, manifest: Mapping[str, Any]) -> None:
        if manifest.get("schema_version") != "1.0.0":
            raise ValueError("unsupported shot analysis exclusion schema")
        if manifest.get("analyzer_namespace") != self.cache_namespace:
            raise ValueError("shot analysis exclusion analyzer mismatch")
        items = manifest.get("items")
        if not isinstance(items, list):
            raise ValueError("shot analysis exclusion items must be a list")
        maximum = int(manifest.get("max_exclusions") or 0)
        if maximum < 0 or len(items) > maximum:
            raise ValueError("shot analysis exclusion count exceeds its limit")
        exclusions: dict[str, dict[str, Any]] = {}
        for raw in items:
            if not isinstance(raw, Mapping):
                raise ValueError("shot analysis exclusion item must be an object")
            shot_id = str(raw.get("shot_id") or "")
            image_hash = str(raw.get("image_hash") or "")
            if (
                not shot_id
                or len(image_hash) != 64
                or raw.get("active_candidate") is not False
                or raw.get("direct_visual_evidence") is not False
                or shot_id in exclusions
            ):
                raise ValueError("invalid shot analysis exclusion item")
            exclusions[shot_id] = dict(raw)
        self.analysis_exclusions = exclusions
        self.analysis_exclusion_fingerprint = hashlib.sha256(
            json.dumps(
                manifest,
                ensure_ascii=False,
                sort_keys=True,
                separators=(",", ":"),
            ).encode("utf-8")
        ).hexdigest()

    def analyze_frames(self, frames: Sequence[FrameSample]) -> VisualAnalysis:
        if len(frames) != 3:
            raise ValueError("OpenAICompatibleVLMAnalyzer requires exactly three frames")
        payload = self._build_payload(frames)
        frame_sha256 = [
            hashlib.sha256(Path(frame.path).read_bytes()).hexdigest()
            for frame in frames
        ]
        for semantic_attempt in range(1, self.config.max_retries + 1):
            started_at = datetime.now(timezone.utc).isoformat()
            response = self._request_with_format_fallback(
                payload,
                frame_sha256=frame_sha256,
            )
            response_sha256 = hashlib.sha256(
                json.dumps(response, ensure_ascii=False, sort_keys=True).encode("utf-8")
            ).hexdigest()
            try:
                content = self._extract_message_content(response)
                parsed = self._parse_json_content(content)
                visual = visual_analysis_from_dict(parsed)
            except (TypeError, ValueError) as exc:
                retry = semantic_attempt < self.config.max_retries
                self.audit_records.append(
                    self._failure_audit(
                        started_at=started_at,
                        frame_sha256=frame_sha256,
                        response_sha256=response_sha256,
                        error=f"{type(exc).__name__}: {exc}",
                        retry=retry,
                        attempt=semantic_attempt,
                        usage=response.get("usage"),
                    )
                )
                if retry:
                    time.sleep(min(2 ** (semantic_attempt - 1), 8))
                    continue
                raise
            self.audit_records.append(
                {
                    "task": "shot_visual_analysis",
                    "backend": self.name,
                    "model": self._last_request_model,
                    "model_route": self._last_model_route,
                    "api_mode": self.api_mode,
                    "endpoint_type": endpoint_type(self.api_mode),
                    "started_at": started_at,
                    "finished_at": datetime.now(timezone.utc).isoformat(),
                    "frame_sha256": frame_sha256,
                    "response_sha256": response_sha256,
                    "parsed_output_sha256": hashlib.sha256(
                        json.dumps(parsed, ensure_ascii=False, sort_keys=True).encode("utf-8")
                    ).hexdigest(),
                    "media_transport": (
                        public_media_transport_label(
                            self.public_media_store, batch=True
                        )
                        if self.public_media_store is not None
                        else "inline_image_data_urls"
                    ),
                    "usage": dict(response.get("usage") or {}),
                    "attempt": semantic_attempt,
                    "success": True,
                }
            )
            return visual
        raise RuntimeError("VLM semantic response failed after retries")

    def _build_payload(self, frames: Sequence[FrameSample]) -> dict[str, Any]:
        user_content: list[dict[str, Any]] = [
            {
                "type": "text",
                "text": (
                    "Analyze this one video shot. The available sampled frames "
                    "are ordered as beginning, middle, and ending."
                ),
            }
        ]
        public_references = (
            self.public_media_store.publish_many(
                tuple(Path(frame.path) for frame in frames)
            )
            if self.public_media_store is not None
            else ()
        )
        failed_urls: set[str] = set()
        if self.public_media_store is not None and self.public_media_store.prefetcher is not None:
            failed_urls = set(self.public_media_store.prefetcher.wait_for(
                tuple(row.url for row in public_references)
            ))
            if failed_urls:
                raise MediaPrefetchError(
                    "Relay did not confirm all sampled frames are cached"
                )
        for index, frame in enumerate(frames):
            user_content.append(
                {
                    "type": "text",
                    "text": f"{frame.position} frame at {frame.timestamp:.3f} seconds",
                }
            )
            user_content.append(
                {
                    "type": "image_url",
                    "image_url": {
                        "url": (
                            public_references[index].url
                            if self.public_media_store is not None
                            else _image_data_url(Path(frame.path))
                        ),
                        "detail": self.config.image_detail,
                    },
                }
            )
        chat_payload = {
            "model": self.config.model,
            "messages": [
                {"role": "system", "content": self.prompt},
                {"role": "user", "content": user_content},
            ],
        }
        if self.config.temperature is not None:
            chat_payload["temperature"] = self.config.temperature
        if self.config.max_tokens is not None:
            chat_payload[_token_limit_field(self.config.model)] = self.config.max_tokens
        return build_generation_payload(
            chat_payload,
            api_mode=self.api_mode,
            base_url=self.config.base_url,
        )

    def _request_with_format_fallback(
        self,
        base_payload: dict[str, Any],
        *,
        frame_sha256: list[str],
    ) -> dict[str, Any]:
        modes = {
            "auto": ["json_schema", "json_object", "none"],
            "json_schema": ["json_schema"],
            "json_object": ["json_object"],
            "none": ["none"],
        }[self.config.response_format]
        last_error: Exception | None = None
        for mode in modes:
            payload = dict(base_payload)
            if mode == "json_schema":
                response_format = {
                    "type": "json_schema",
                    "json_schema": {
                        "name": "shot_visual_analysis",
                        "strict": True,
                        "schema": VISUAL_ANALYSIS_JSON_SCHEMA,
                    },
                }
                set_structured_format(
                    payload,
                    api_mode=self.api_mode,
                    response_format=response_format,
                )
            elif mode == "json_object":
                set_structured_format(
                    payload,
                    api_mode=self.api_mode,
                    response_format={"type": "json_object"},
                )
            else:
                set_structured_format(
                    payload,
                    api_mode=self.api_mode,
                    response_format=None,
                )
            try:
                return self._post(payload, frame_sha256=frame_sha256)
            except UnsupportedResponseFormatError as exc:
                last_error = exc
                continue
        if last_error:
            raise last_error
        raise RuntimeError("No response format mode was attempted")

    def _post(
        self,
        payload: dict[str, Any],
        *,
        frame_sha256: list[str],
        response_validator: Callable[[Any], None] | None = None,
    ) -> dict[str, Any]:
        headers = {
            "Content-Type": "application/json",
            "User-Agent": "auto-video-shot-intelligence/1.1",
        }
        if self.config.api_key:
            headers["Authorization"] = f"Bearer {self.config.api_key}"
        endpoint = self.endpoint
        for attempt in range(self.config.max_retries):
            started_at = datetime.now(timezone.utc).isoformat()
            try:
                request_options: dict[str, Any] = {
                    "headers": headers,
                    "json": payload,
                    "timeout": self.config.timeout_seconds,
                }
                limiter_supported = bool(
                    getattr(
                        self.session, "supports_physical_attempt_limiter", False
                    )
                )
                if limiter_supported and self.request_limiter is not None:
                    request_options["_auto_video_request_limiter"] = (
                        self.request_limiter
                    )
                if limiter_supported:
                    request_options["_auto_video_logical_operation"] = (
                        "shot_visual_analysis"
                    )
                    if response_validator is not None:
                        request_options["_auto_video_response_validator"] = (
                            response_validator
                        )
                slot = (
                    nullcontext()
                    if limiter_supported or self.request_limiter is None
                    else self.request_limiter.slot()
                )
                with slot:
                    response = self.session.post(endpoint, **request_options)
            except (requests.Timeout, requests.ConnectionError) as exc:
                self._last_request_model = routed_model(exc, self.config.model)
                self._last_model_route = routed_role(exc)
                transport_retry_limit = min(self.config.max_retries, 3)
                provider_retry_exhausted = failover_retry_exhausted(exc)
                retry = (
                    attempt + 1 < transport_retry_limit
                    and not provider_retry_exhausted
                )
                retry_delay = (
                    _retry_delay_seconds(None, attempt + 1) if retry else None
                )
                self.audit_records.append(
                    self._failure_audit(
                        started_at=started_at,
                        frame_sha256=frame_sha256,
                        response_sha256=hashlib.sha256(b"").hexdigest(),
                        error=f"{type(exc).__name__}: transient provider transport failure",
                        retry=retry,
                        attempt=attempt + 1,
                        retry_delay_seconds=retry_delay,
                        billing_uncertain=True,
                        provider_retry_exhausted=provider_retry_exhausted,
                    )
                )
                if retry:
                    time.sleep(retry_delay or 0.0)
                    continue
                error = clear_request_error(
                    api_mode=self.api_mode,
                    model=self.config.model,
                    endpoint=endpoint,
                    error=exc,
                )
                raise TransientProviderExhaustedError(
                    str(error),
                    status_code=None,
                    provider_retry_exhausted=provider_retry_exhausted,
                ) from exc
            self._last_request_model = routed_model(response, self.config.model)
            self._last_model_route = routed_role(response)
            if response.status_code in {400, 404, 415, 422} and has_structured_format(
                payload,
                api_mode=self.api_mode,
            ) and not _provider_content_policy_rejection(response):
                error_text = response.text.lower()
                if any(
                    term in error_text
                    for term in ("response_format", "text.format", "json_schema", "structured")
                ):
                    self.audit_records.append(
                        self._failure_audit(
                            started_at=started_at,
                            frame_sha256=frame_sha256,
                            response_sha256=_raw_response_sha256(response),
                            error=f"HTTP {response.status_code}: unsupported response format",
                            retry=True,
                            attempt=attempt + 1,
                            http_status=response.status_code,
                            request_id=_response_request_id(response),
                        )
                    )
                    raise UnsupportedResponseFormatError(
                        f"Provider rejected {structured_format_type(payload, api_mode=self.api_mode)} "
                        f"on {self.api_mode} endpoint {endpoint}: HTTP {response.status_code}"
                    )
            if (
                response.status_code in {408, 429}
                or response.status_code >= 500
            ):
                transient_retry_limit = min(self.config.max_retries, 3)
                provider_retry_exhausted = failover_retry_exhausted(response)
                retry = (
                    attempt + 1 < transient_retry_limit
                    and not provider_retry_exhausted
                )
                recommended_retry_delay = _retry_delay_seconds(
                    response,
                    attempt + 1,
                )
                retry_delay = recommended_retry_delay if retry else None
                self.audit_records.append(
                    self._failure_audit(
                        started_at=started_at,
                        frame_sha256=frame_sha256,
                        response_sha256=_raw_response_sha256(response),
                        error=f"HTTP {response.status_code}: transient provider response",
                        retry=retry,
                        attempt=attempt + 1,
                        http_status=response.status_code,
                        request_id=_response_request_id(response),
                        retry_delay_seconds=retry_delay,
                        rate_limit_headers=_safe_rate_limit_headers(response),
                        provider_retry_exhausted=provider_retry_exhausted,
                    )
                )
                if retry:
                    time.sleep(retry_delay or 0.0)
                    continue
                try:
                    response.raise_for_status()
                except requests.HTTPError as exc:
                    error = clear_request_error(
                        api_mode=self.api_mode,
                        model=self.config.model,
                        endpoint=endpoint,
                        error=exc,
                        status_code=response.status_code,
                    )
                    raise TransientProviderExhaustedError(
                        str(error),
                        status_code=response.status_code,
                        retry_after_seconds=recommended_retry_delay,
                        provider_retry_exhausted=provider_retry_exhausted,
                    ) from exc
            if response.status_code >= 400:
                self.audit_records.append(
                    self._failure_audit(
                        started_at=started_at,
                        frame_sha256=frame_sha256,
                        response_sha256=_raw_response_sha256(response),
                        error=f"HTTP {response.status_code}: provider request failed",
                        retry=False,
                        attempt=attempt + 1,
                        http_status=response.status_code,
                        request_id=_response_request_id(response),
                    )
                )
                if _provider_content_policy_rejection(response):
                    raise ConservativeVisualExclusionError(
                        "VLM provider rejected the supplied images under its content policy",
                        reason_code="provider_content_policy_rejection",
                        provider_error_code=response.status_code,
                    )
            try:
                response.raise_for_status()
            except requests.HTTPError as exc:
                error = clear_request_error(
                    api_mode=self.api_mode,
                    model=self.config.model,
                    endpoint=endpoint,
                    error=exc,
                    status_code=response.status_code,
                )
                provider_detail = _provider_rejection_summary(response)
                if provider_detail:
                    raise RuntimeError(f"{error}; provider_error={provider_detail}") from exc
                raise error from exc
            try:
                data = response.json()
                if not isinstance(data, dict):
                    raise ValueError("VLM response must be a JSON object")
            except ValueError as exc:
                retry = attempt + 1 < self.config.max_retries
                self.audit_records.append(
                    self._failure_audit(
                        started_at=started_at,
                        frame_sha256=frame_sha256,
                        response_sha256=_raw_response_sha256(response),
                        error=f"{type(exc).__name__}: non-JSON provider response",
                        retry=retry,
                        attempt=attempt + 1,
                        http_status=response.status_code,
                        request_id=_response_request_id(response),
                    )
                )
                if retry:
                    time.sleep(min(2 ** attempt, 8))
                    continue
                raise ValueError("VLM HTTP response body must be a JSON object") from exc
            if _model_content_policy_refusal(data):
                self.audit_records.append(
                    self._failure_audit(
                        started_at=started_at,
                        frame_sha256=frame_sha256,
                        response_sha256=_raw_response_sha256(response),
                        error="VLM model returned a content policy refusal",
                        retry=False,
                        attempt=attempt + 1,
                        http_status=response.status_code,
                        request_id=_response_request_id(response),
                        usage=data.get("usage"),
                    )
                )
                raise ConservativeVisualExclusionError(
                    "VLM model refused the supplied images under its content policy",
                    reason_code="provider_content_policy_rejection",
                )
            return data
        raise RuntimeError("VLM request failed after retries")

    def _failure_audit(
        self,
        *,
        started_at: str,
        frame_sha256: list[str],
        response_sha256: str,
        error: str,
        retry: bool,
        attempt: int,
        http_status: int | None = None,
        request_id: str | None = None,
        usage: Any = None,
        retry_delay_seconds: float | None = None,
        rate_limit_headers: dict[str, str] | None = None,
        billing_uncertain: bool = False,
        provider_retry_exhausted: bool = False,
        provider_error_code: int | None = None,
    ) -> dict[str, Any]:
        row: dict[str, Any] = {
            "task": "shot_visual_analysis",
            "backend": self.name,
            "model": self._last_request_model,
            "model_route": self._last_model_route,
            "api_mode": self.api_mode,
            "endpoint_type": endpoint_type(self.api_mode),
            "started_at": started_at,
            "finished_at": datetime.now(timezone.utc).isoformat(),
            "frame_sha256": list(frame_sha256),
            "response_sha256": response_sha256,
            "usage": dict(usage or {}) if isinstance(usage, dict) else {},
            "attempt": attempt,
            "retry": retry,
            "success": False,
            "error": error,
        }
        if http_status is not None:
            row["http_status"] = http_status
        if request_id:
            row["request_id"] = request_id
        if retry_delay_seconds is not None:
            row["retry_delay_seconds"] = retry_delay_seconds
        if rate_limit_headers:
            row["rate_limit_headers"] = dict(rate_limit_headers)
        if billing_uncertain:
            row["billing_uncertain"] = True
        if provider_retry_exhausted:
            row["provider_retry_exhausted"] = True
        if provider_error_code is not None:
            row["provider_error_code"] = provider_error_code
        return row

    def _extract_message_content(self, response: dict[str, Any]) -> str:
        return response_text(response, api_mode=self.api_mode)

    @staticmethod
    def _parse_json_content(content: str) -> dict[str, Any]:
        text = content.strip()
        if text.startswith("```"):
            lines = text.splitlines()
            if lines and lines[0].startswith("```"):
                lines = lines[1:]
            if lines and lines[-1].strip() == "```":
                lines = lines[:-1]
            text = "\n".join(lines).strip()
        data = json.loads(text)
        if not isinstance(data, dict):
            raise ValueError("VLM semantic output must be a JSON object")
        return data


class TransientProviderExhaustedError(RuntimeError):
    def __init__(
        self,
        message: str,
        *,
        status_code: int | None,
        retry_after_seconds: float | None = None,
        provider_retry_exhausted: bool = False,
        provider_error_code: int | None = None,
    ) -> None:
        super().__init__(message)
        self.status_code = status_code
        self.retry_after_seconds = retry_after_seconds
        self.provider_retry_exhausted = provider_retry_exhausted
        self.provider_error_code = provider_error_code


class BatchedOpenAICompatibleVLMAnalyzer(OpenAICompatibleVLMAnalyzer):
    """Analyze independent shots in bounded multimodal batches with per-shot outputs."""

    batch_size = 6
    batch_semantic_attempts = 2

    def __init__(
        self,
        config: OpenAICompatibleConfig,
        *,
        prompt_path: Path | None = None,
        session: requests.Session | None = None,
        request_limiter: SharedPhysicalRequestLimiter | None = None,
        public_media_store: PublicMediaStore | None = None,
    ) -> None:
        super().__init__(
            config,
            prompt_path=prompt_path,
            session=session,
            request_limiter=request_limiter,
            public_media_store=public_media_store,
        )
        # The deployed relay rejects more than ten media items per request.
        # Each shot contributes exactly three frames, so six-shot batches sent
        # 18 images and failed with HTTP 400 before model inference began.
        if is_tailscale_relay_base_url(config.base_url):
            self.batch_size = min(self.batch_size, 10 // 3)
        # One analyzer can be shared by concurrent source pipelines.  A plain
        # instance field lets a single-chunk source overwrite another source's
        # checkpoint callback, sending valid shot IDs to the wrong pipeline.
        # Recursive batch splitting stays on the calling thread, so thread-local
        # callback ownership preserves partial checkpoints without cross-source
        # contamination.
        self._batch_result_callback_state = threading.local()
        self._batch_result_callback: Any = None
        self._unbatched_cache_namespace = self.cache_namespace
        self.cache_namespace = self._batch_cache_namespace(self.batch_size)

    def _batch_cache_namespace(self, batch_size: int) -> str:
        namespace_source = (
            f"{self._unbatched_cache_namespace}|{SHOT_BATCH_PROMPT_VERSION}|"
            f"batch_size={batch_size}"
        )
        return hashlib.sha256(namespace_source.encode("utf-8")).hexdigest()

    def set_batch_result_callback(self, callback: Any) -> None:
        self._batch_result_callback = callback

    @property
    def _batch_result_callback(self) -> Any:
        return getattr(self._batch_result_callback_state, "callback", None)

    @_batch_result_callback.setter
    def _batch_result_callback(self, callback: Any) -> None:
        self._batch_result_callback_state.callback = callback

    def clone_for_worker(self) -> BatchedOpenAICompatibleVLMAnalyzer:
        """Create one concurrency-safe worker with isolated mutable request state.

        A model-failover session owns its underlying HTTP session, while its circuit
        breaker and physical-request limiter are deliberately shared process-wide.
        ``ModelFailoverSession.clone`` preserves exactly that ownership boundary.  A
        plain requests-compatible session has no clone contract, so create a fresh
        provider session instead of sharing a potentially non-thread-safe object.

        Batch callbacks, audit rows, and last-route fields are initialized by the
        constructor and intentionally remain worker-local.  Cache identity and exact
        analysis exclusions are semantic configuration, so workers retain them.
        """

        clone_session = getattr(self.session, "clone", None)
        worker_session = (
            clone_session()
            if callable(clone_session)
            else requests_session_for_base_url(self.config.base_url)
        )
        worker = type(self)(
            self.config,
            prompt_path=self.prompt_path,
            session=worker_session,
            request_limiter=self.request_limiter,
            public_media_store=self.public_media_store,
        )
        # The parent may carry a deployment-specific safety cap (for example,
        # three shots for a Relay that accepts at most ten images). Preserve
        # that instance-level cap even when the cloned transport no longer
        # identifies as the original Relay host.
        if worker.batch_size != self.batch_size:
            worker.batch_size = self.batch_size
            worker.cache_namespace = worker._batch_cache_namespace(
                worker.batch_size
            )
        if worker.cache_namespace != self.cache_namespace:
            raise RuntimeError(
                "worker clone changed batched VLM cache namespace: "
                f"parent={self.cache_namespace} worker={worker.cache_namespace} "
                f"parent_batch_size={self.batch_size} "
                f"worker_batch_size={worker.batch_size} "
                f"base_url={self.config.base_url}"
            )
        worker.analysis_exclusions = copy.deepcopy(self.analysis_exclusions)
        worker.inline_transport_previous_namespaces = tuple(getattr(self, "inline_transport_previous_namespaces", ()))
        worker.analysis_exclusion_fingerprint = self.analysis_exclusion_fingerprint
        worker.analysis_exclusion_catalog_version = (
            self.analysis_exclusion_catalog_version
        )
        return worker

    def _checkpoint_batch_result(
        self,
        output: Mapping[str, VisualAnalysis],
    ) -> None:
        if self._batch_result_callback is not None:
            self._batch_result_callback(dict(output))

    def analyze_shot_batch(
        self,
        shots: Sequence[tuple[str, Sequence[FrameSample]]],
    ) -> dict[str, VisualAnalysis]:
        try:
            return self._analyze_shot_batch_impl(shots)
        except MediaPrefetchError as exc:
            unavailable_shots = set(exc.failed_labels)
            if unavailable_shots:
                available_shots = [
                    (shot_id, frames) for shot_id, frames in shots
                    if shot_id not in unavailable_shots
                ]
                if available_shots and len(available_shots) < len(shots):
                    self.analyze_shot_batch(available_shots)
            raise

    def _analyze_shot_batch_impl(
        self,
        shots: Sequence[tuple[str, Sequence[FrameSample]]],
    ) -> dict[str, VisualAnalysis]:
        if not 1 <= len(shots) <= self.batch_size:
            raise ValueError(
                f"shot VLM batch size must be between 1 and {self.batch_size}"
            )
        shot_ids = [str(shot_id).strip() for shot_id, _frames in shots]
        if any(not shot_id for shot_id in shot_ids) or len(set(shot_ids)) != len(shot_ids):
            raise ValueError("shot VLM batch requires unique non-empty shot IDs")
        for shot_id, frames in shots:
            if len(frames) != 3:
                raise ValueError(f"{shot_id} requires exactly three ordered frames")
        if self.config.response_format != "json_schema":
            raise ValueError("batched shot VLM requires strict json_schema response format")

        payload = self._build_batch_payload(shots)
        schema = _batch_visual_analysis_schema(shot_ids)
        set_structured_format(
            payload,
            api_mode=self.api_mode,
            response_format={
                "type": "json_schema",
                "json_schema": {
                    "name": "shot_visual_analysis_batch",
                    "strict": True,
                    "schema": schema,
                },
            },
        )
        hashes_by_shot = {
            shot_id: [
                hashlib.sha256(Path(frame.path).read_bytes()).hexdigest()
                for frame in frames
            ]
            for shot_id, frames in shots
        }
        flat_hashes = [
            digest
            for shot_id in shot_ids
            for digest in hashes_by_shot[shot_id]
        ]
        semantic_attempt_limit = min(
            self.batch_semantic_attempts,
            self.config.max_retries,
        )
        def validate_batch_response(raw_response: Any) -> None:
            body = raw_response.json()
            if not isinstance(body, dict):
                raise ValueError("VLM response must be a JSON object")
            if _model_content_policy_refusal(body):
                return
            parsed = self._parse_json_content(self._extract_message_content(body))
            _visual_analyses_from_batch(parsed, expected_ids=shot_ids)

        for semantic_attempt in range(1, semantic_attempt_limit + 1):
            started_at = datetime.now(timezone.utc).isoformat()
            try:
                response = self._post(
                    payload,
                    frame_sha256=flat_hashes,
                    response_validator=(
                        validate_batch_response
                        if self.source_shot_retry_policy else None
                    ),
                )
            except ConservativeVisualExclusionError as exc:
                self._recover_content_policy_batch(shots, exc)
            except (TransientProviderExhaustedError, RuntimeError, ValueError) as exc:
                if self.source_shot_retry_policy:
                    self._recover_content_policy_batch(
                        shots,
                        ConservativeVisualExclusionError(
                            "VLM Sol/Astra attempts exhausted for sampled frames",
                            reason_code="provider_vlm_retry_exhausted",
                            provider_error_code=getattr(exc, "status_code", None),
                        ),
                    )
                if not isinstance(exc, TransientProviderExhaustedError):
                    raise
                if (
                    len(shots) <= 1
                    or exc.status_code == 429
                    or exc.provider_retry_exhausted
                ):
                    raise
                if exc.retry_after_seconds is not None:
                    time.sleep(exc.retry_after_seconds)
                return self._split_batch_after_failure(
                    shots,
                    started_at=started_at,
                    trigger="transient_transport_retries_exhausted",
                    http_status=exc.status_code,
                    provider_error_code=getattr(exc, "provider_error_code", None),
                    cooldown_wait_seconds=exc.retry_after_seconds,
                )
            response_sha256 = hashlib.sha256(
                json.dumps(response, ensure_ascii=False, sort_keys=True).encode("utf-8")
            ).hexdigest()
            try:
                content = self._extract_message_content(response)
                parsed = self._parse_json_content(content)
                output = _visual_analyses_from_batch(parsed, expected_ids=shot_ids)
            except (TypeError, ValueError) as exc:
                retry = semantic_attempt < semantic_attempt_limit
                retry_delay = (
                    min(2 ** (semantic_attempt - 1), 8) if retry else None
                )
                audit = self._failure_audit(
                    started_at=started_at,
                    frame_sha256=flat_hashes,
                    response_sha256=response_sha256,
                    error=f"{type(exc).__name__}: {exc}",
                    retry=retry,
                    attempt=semantic_attempt,
                    usage=response.get("usage"),
                    retry_delay_seconds=retry_delay,
                )
                audit.update(
                    {
                        "task": "shot_visual_analysis_batch",
                        "shot_ids": shot_ids,
                        "frame_sha256_by_shot": hashes_by_shot,
                        "prompt_version": SHOT_BATCH_PROMPT_VERSION,
                    }
                )
                self.audit_records.append(audit)
                if retry:
                    time.sleep(retry_delay or 0.0)
                    continue
                if self.source_shot_retry_policy:
                    self._recover_content_policy_batch(
                        shots,
                        ConservativeVisualExclusionError(
                            "VLM Sol/Astra response validation exhausted",
                            reason_code="provider_vlm_retry_exhausted",
                        ),
                    )
                raise
            self.audit_records.append(
                {
                    "task": "shot_visual_analysis_batch",
                    "backend": self.name,
                    "model": self._last_request_model,
                    "model_route": self._last_model_route,
                    "api_mode": self.api_mode,
                    "endpoint_type": endpoint_type(self.api_mode),
                    "started_at": started_at,
                    "finished_at": datetime.now(timezone.utc).isoformat(),
                    "shot_ids": shot_ids,
                    "frame_sha256_by_shot": hashes_by_shot,
                    "response_sha256": response_sha256,
                    "parsed_output_sha256": hashlib.sha256(
                        json.dumps(parsed, ensure_ascii=False, sort_keys=True).encode("utf-8")
                    ).hexdigest(),
                    "prompt_version": SHOT_BATCH_PROMPT_VERSION,
                    "media_transport": (
                        public_media_transport_label(
                            self.public_media_store, batch=True
                        )
                        if self.public_media_store is not None
                        else "inline_image_data_urls"
                    ),
                    "usage": dict(response.get("usage") or {}),
                    "attempt": semantic_attempt,
                    "success": True,
                }
            )
            self._checkpoint_batch_result(output)
            return output
        raise RuntimeError("batched VLM semantic response failed after retries")

    def _recover_content_policy_batch(
        self,
        shots: Sequence[tuple[str, Sequence[FrameSample]]],
        rejection: ConservativeVisualExclusionError,
    ) -> NoReturn:
        """Locate refused images without repeating the rejected analysis request."""

        frames = [
            (shot_id, index, frame)
            for shot_id, shot_frames in shots
            for index, frame in enumerate(shot_frames)
        ]
        rejected: dict[str, list[int]] = {}

        def probe(group: list[tuple[str, int, FrameSample]]) -> None:
            payload = self._build_policy_probe_payload(group)
            hashes = [
                hashlib.sha256(Path(frame.path).read_bytes()).hexdigest()
                for _shot_id, _index, frame in group
            ]
            started_at = datetime.now(timezone.utc).isoformat()
            def validate_probe(raw_response: Any) -> None:
                body = raw_response.json()
                if not isinstance(body, dict):
                    raise ValueError("VLM probe response must be a JSON object")
                if _model_content_policy_refusal(body):
                    return
                if not self._extract_message_content(body).strip():
                    raise ValueError("VLM probe response is empty")

            try:
                result = self._post(
                    payload,
                    frame_sha256=hashes,
                    response_validator=(
                        validate_probe if self.source_shot_retry_policy else None
                    ),
                )
            except (ConservativeVisualExclusionError, TransientProviderExhaustedError, RuntimeError, ValueError) as exc:
                if (
                    not isinstance(exc, ConservativeVisualExclusionError)
                    and not self.source_shot_retry_policy
                ):
                    raise
                if len(group) == 1:
                    shot_id, index, _frame = group[0]
                    rejected.setdefault(shot_id, []).append(index)
                    return
                midpoint = len(group) // 2
                probe(group[:midpoint])
                probe(group[midpoint:])
                return
            self.audit_records.append(
                {
                    "task": "shot_visual_policy_probe",
                    "backend": self.name,
                    "model": self._last_request_model,
                    "model_route": self._last_model_route,
                    "api_mode": self.api_mode,
                    "endpoint_type": endpoint_type(self.api_mode),
                    "started_at": started_at,
                    "finished_at": datetime.now(timezone.utc).isoformat(),
                    "frame_sha256": hashes,
                    "usage": dict(result.get("usage") or {}),
                    "success": True,
                }
            )

        midpoint = len(frames) // 2
        probe(frames[:midpoint])
        probe(frames[midpoint:])
        if not rejected:
            raise ConservativeVisualExclusionError(
                "VLM rejected a frame combination without identifying one image",
                reason_code=rejection.reason_code,
                provider_error_code=rejection.provider_error_code,
                shot_ids=[shot_id for shot_id, _frames in shots],
            ) from rejection

        raise FramePolicyExclusionError(
            {shot_id: tuple(indices) for shot_id, indices in rejected.items()},
            provider_error_code=rejection.provider_error_code,
            reason_code=rejection.reason_code,
        ) from rejection

    def _build_policy_probe_payload(
        self,
        group: Sequence[tuple[str, int, FrameSample]],
    ) -> dict[str, Any]:
        references = (
            self.public_media_store.publish_many(
                tuple(Path(frame.path) for _shot_id, _index, frame in group)
            )
            if self.public_media_store is not None
            else ()
        )
        if self.public_media_store is not None and self.public_media_store.prefetcher is not None:
            failed_urls = set(self.public_media_store.prefetcher.wait_for(
                tuple(row.url for row in references)
            ))
            if failed_urls:
                failed_shots = tuple(dict.fromkeys(
                    shot_id for index, (shot_id, _frame_index, _frame)
                    in enumerate(group)
                    if references[index].url in failed_urls
                ))
                raise MediaPrefetchError(
                    "Relay did not confirm all policy-probe frames are cached",
                    failed_labels=failed_shots,
                )
        content: list[dict[str, Any]] = [
            {"type": "text", "text": "Inspect these images and reply OK."}
        ]
        for index, (shot_id, frame_index, frame) in enumerate(group):
            content.append(
                {
                    "type": "text",
                    "text": f"SHOT {shot_id} FRAME {frame_index}",
                }
            )
            content.append(
                {
                    "type": "image_url",
                    "image_url": {
                        "url": (
                            references[index].url
                            if self.public_media_store is not None
                            else _image_data_url(Path(frame.path))
                        ),
                        "detail": self.config.image_detail,
                    },
                }
            )
        payload = {
            "model": self.config.model,
            "messages": [{"role": "user", "content": content}],
            _token_limit_field(self.config.model): 16,
        }
        return build_generation_payload(
            payload,
            api_mode=self.api_mode,
            base_url=self.config.base_url,
        )

    def analyze_video_shot_batch(
        self,
        video_path: Path | str,
        shots: Sequence[tuple[str, Sequence[FrameSample]]],
    ) -> dict[str, VisualAnalysis]:
        """Analyze sampled frames without ever publishing the source video."""

        del video_path
        return self.analyze_shot_batch(shots)

    def stage_public_media(
        self,
        shots: Sequence[Sequence[FrameSample]],
    ) -> None:
        """Upload every extracted JPEG frame before VLM fan-out."""

        if self.public_media_store is None:
            return
        frame_paths = tuple(Path(frame.path) for frames in shots for frame in frames)
        if frame_paths:
            self.public_media_store.publish_many(frame_paths)

    def _split_batch_after_failure(
        self,
        shots: Sequence[tuple[str, Sequence[FrameSample]]],
        *,
        started_at: str,
        trigger: str,
        http_status: int | None,
        provider_error_code: int | None,
        cooldown_wait_seconds: float | None,
    ) -> dict[str, VisualAnalysis]:
        if len(shots) <= 1:
            raise ValueError("cannot split a single-shot VLM batch")
        shot_ids = [str(shot_id) for shot_id, _frames in shots]
        midpoint = len(shots) // 2
        sub_batches = (shots[:midpoint], shots[midpoint:])
        audit: dict[str, Any] = {
            "task": "shot_visual_analysis_batch_split",
            "backend": self.name,
            "model": self._last_request_model,
            "model_route": self._last_model_route,
            "api_mode": self.api_mode,
            "endpoint_type": endpoint_type(self.api_mode),
            "started_at": started_at,
            "finished_at": datetime.now(timezone.utc).isoformat(),
            "parent_shot_ids": shot_ids,
            "sub_batch_shot_ids": [
                [str(shot_id) for shot_id, _frames in batch]
                for batch in sub_batches
            ],
            "trigger": trigger,
            "model_requests_added_by_split_record": 0,
            "deterministic": True,
            "success": True,
        }
        if http_status is not None:
            audit["http_status"] = http_status
        if provider_error_code is not None:
            audit["provider_error_code"] = provider_error_code
        if cooldown_wait_seconds is not None:
            audit["cooldown_wait_seconds"] = cooldown_wait_seconds
        self.audit_records.append(audit)

        merged: dict[str, VisualAnalysis] = {}
        split_errors: list[Exception] = []
        for batch in sub_batches:
            try:
                merged.update(self.analyze_shot_batch(batch))
            except ConservativeVisualExclusionError as sub_error:
                split_errors.append(sub_error)
            except TransientProviderExhaustedError as sub_error:
                split_errors.append(sub_error)
                retry_after_seconds = getattr(
                    sub_error,
                    "retry_after_seconds",
                    None,
                )
                if retry_after_seconds is not None:
                    time.sleep(retry_after_seconds)
        if split_errors:
            exclusions = [
                error for error in split_errors
                if isinstance(error, ConservativeVisualExclusionError)
            ]
            if len(exclusions) == len(split_errors):
                if all(
                    isinstance(error, FramePolicyExclusionError)
                    for error in exclusions
                ):
                    raise FramePolicyExclusionError(
                        {
                            shot_id: indices
                            for error in exclusions
                            for shot_id, indices in error.rejected_frames.items()
                        },
                        provider_error_code=exclusions[0].provider_error_code,
                    )
                raise ConservativeVisualExclusionError(
                    "VLM provider rejected isolated shots under its content policy",
                    reason_code="provider_content_policy_rejection",
                    provider_error_code=exclusions[0].provider_error_code,
                    shot_ids=[
                        shot_id
                        for error in exclusions
                        for shot_id in error.shot_ids
                    ],
                )
            raise split_errors[0]
        if set(merged) != set(shot_ids):
            raise ValueError("split batch output identity mismatch")
        return merged

    def _build_batch_payload(
        self,
        shots: Sequence[tuple[str, Sequence[FrameSample]]],
    ) -> dict[str, Any]:
        user_content: list[dict[str, Any]] = [
            {
                "type": "text",
                "text": (
                    f"Analyze {len(shots)} independent video shots. Apply the system rules "
                    "independently to each shot and return every supplied shot_id exactly once. "
                    "Each shot has beginning, middle, and ending frames."
                ),
            }
        ]
        ordered_frames = [frame for _shot_id, frames in shots for frame in frames]
        public_references = (
            self.public_media_store.publish_many(
                tuple(Path(frame.path) for frame in ordered_frames)
            )
            if self.public_media_store is not None
            else ()
        )
        failed_urls: set[str] = set()
        if self.public_media_store is not None and self.public_media_store.prefetcher is not None:
            failed_urls = set(self.public_media_store.prefetcher.wait_for(
                tuple(row.url for row in public_references)
            ))
            if failed_urls:
                unavailable: dict[str, list[int]] = {}
                public_index = 0
                for shot_id, frames in shots:
                    for frame_index, _frame in enumerate(frames):
                        if public_references[public_index].url in failed_urls:
                            unavailable.setdefault(shot_id, []).append(frame_index)
                        public_index += 1
                raise MediaPrefetchError(
                    "Relay did not confirm all frames for some shots",
                    failed_labels=tuple(unavailable),
                )
        public_index = 0
        for shot_id, frames in shots:
            user_content.append(
                {
                    "type": "text",
                    "text": f"SHOT {shot_id}",
                }
            )
            for frame in frames:
                user_content.append(
                    {
                        "type": "text",
                        "text": (
                            f"{shot_id} {frame.position} frame at "
                            f"{frame.timestamp:.3f} seconds"
                        ),
                    }
                )
                user_content.append(
                    {
                        "type": "image_url",
                        "image_url": {
                            "url": (
                                public_references[public_index].url
                                if self.public_media_store is not None
                                else _image_data_url(Path(frame.path))
                            ),
                            "detail": self.config.image_detail,
                        },
                    }
                )
                public_index += 1
        chat_payload = {
            "model": self.config.model,
            "messages": [
                {
                    "role": "system",
                    "content": (
                        self.prompt
                        + "\nFor this request, return an analyses array keyed by the exact "
                        "shot IDs. Do not transfer evidence between shots."
                    ),
                },
                {"role": "user", "content": user_content},
            ],
        }
        if self.config.temperature is not None:
            chat_payload["temperature"] = self.config.temperature
        if self.config.max_tokens is not None:
            chat_payload[_token_limit_field(self.config.model)] = min(
                self.config.max_tokens * len(shots),
                8_000,
            )
        return build_generation_payload(
            chat_payload,
            api_mode=self.api_mode,
            base_url=self.config.base_url,
        )


class UnsupportedResponseFormatError(RuntimeError):
    pass


def _batch_visual_analysis_schema(shot_ids: Sequence[str]) -> dict[str, Any]:
    return {
        "type": "object",
        "additionalProperties": False,
        "required": ["analyses"],
        "properties": {
            "analyses": {
                "type": "array",
                "minItems": len(shot_ids),
                "maxItems": len(shot_ids),
                "items": {
                    "type": "object",
                    "additionalProperties": False,
                    "required": ["shot_id", "analysis"],
                    "properties": {
                        "shot_id": {
                            "type": "string",
                            "enum": list(shot_ids),
                        },
                        "analysis": VISUAL_ANALYSIS_JSON_SCHEMA,
                    },
                },
            }
        },
    }


def _visual_analyses_from_batch(
    payload: Mapping[str, Any],
    *,
    expected_ids: Sequence[str],
) -> dict[str, VisualAnalysis]:
    rows = payload.get("analyses")
    if not isinstance(rows, list) or len(rows) != len(expected_ids):
        raise ValueError("shot VLM batch must return one analysis per supplied shot")
    output: dict[str, VisualAnalysis] = {}
    for row in rows:
        if not isinstance(row, Mapping):
            raise ValueError("shot VLM batch item must be an object")
        shot_id = str(row.get("shot_id") or "").strip()
        analysis = row.get("analysis")
        if (
            shot_id not in expected_ids
            or shot_id in output
            or not isinstance(analysis, dict)
        ):
            raise ValueError("shot VLM batch returned invalid or duplicate shot identity")
        output[shot_id] = visual_analysis_from_dict(analysis)
    if set(output) != set(expected_ids):
        raise ValueError("shot VLM batch omitted or invented shot identities")
    return output


def _token_limit_field(model: str) -> str:
    return "max_completion_tokens" if is_codex_oauth_model(model) else "max_tokens"


def _provider_rejection_summary(response: Any) -> str:
    """Keep a bounded provider error while excluding URLs and credentials."""
    try:
        payload = response.json()
    except (TypeError, ValueError):
        return ""
    if not isinstance(payload, Mapping):
        return ""
    error = payload.get("error")
    if isinstance(error, Mapping):
        parts = [str(error.get(key) or "") for key in ("type", "code", "message")]
    elif isinstance(error, str):
        parts = [error]
    else:
        return ""
    detail = ": ".join(part.strip() for part in parts if part.strip())
    detail = re.sub(r"https?://\S+", "<url>", detail)
    detail = re.sub(
        r"(?i)\b(?:bearer\s+|sk-)[a-z0-9._-]+", "<redacted>", detail
    )
    detail = re.sub(
        r"(?i)\b(api[_-]?key|token|authorization)\s*[:=]\s*[^,;\s]+",
        r"\1=<redacted>",
        detail,
    )
    return " ".join(detail.split())[:350]


def _provider_content_policy_rejection(response: Any) -> bool:
    try:
        payload = response.json()
    except (TypeError, ValueError):
        payload = None
    error = payload.get("error") if isinstance(payload, Mapping) else None
    if isinstance(error, Mapping):
        code = " ".join(
            str(error.get(key) or "") for key in ("type", "code", "message")
        ).casefold()
    elif isinstance(error, str):
        # LiteLLM relays may put the complete provider error in a string.
        code = error.casefold()
    else:
        code = str(getattr(response, "text", "") or "").casefold()
    return any(
        marker in code
        for marker in (
            "contentpolicyviolation",
            "content_policy_violation",
            "content policy violation",
            "content_filter",
            "input image may contain content that is not allowed",
        )
    )


def _model_content_policy_refusal(payload: Mapping[str, Any]) -> bool:
    choices = payload.get("choices")
    if isinstance(choices, list):
        for choice in choices:
            if not isinstance(choice, Mapping):
                continue
            if str(choice.get("finish_reason") or "").casefold() == "content_filter":
                return True
            message = choice.get("message")
            if isinstance(message, Mapping) and message.get("refusal"):
                return True
    output = payload.get("output")
    if isinstance(output, list):
        for item in output:
            if not isinstance(item, Mapping):
                continue
            content = item.get("content")
            if isinstance(content, list) and any(
                isinstance(block, Mapping) and block.get("type") == "refusal"
                for block in content
            ):
                return True
    incomplete = payload.get("incomplete_details")
    return (
        isinstance(incomplete, Mapping)
        and str(incomplete.get("reason") or "").casefold() == "content_filter"
    )


def _raw_response_sha256(response: Any) -> str:
    content = getattr(response, "content", b"")
    if isinstance(content, str):
        content = content.encode("utf-8", errors="replace")
    if not isinstance(content, bytes):
        content = str(content).encode("utf-8", errors="replace")
    return hashlib.sha256(content).hexdigest()


def _response_request_id(response: Any) -> str | None:
    headers = getattr(response, "headers", None)
    if hasattr(headers, "get"):
        return headers.get("x-request-id")
    return None


def _safe_rate_limit_headers(response: Any) -> dict[str, str]:
    headers = getattr(response, "headers", None)
    if not hasattr(headers, "get"):
        return {}
    names = (
        "retry-after",
        "x-ratelimit-limit-requests",
        "x-ratelimit-limit-tokens",
        "x-ratelimit-remaining-requests",
        "x-ratelimit-remaining-tokens",
        "x-ratelimit-reset-requests",
        "x-ratelimit-reset-tokens",
    )
    return {
        name: str(value)
        for name in names
        if (value := headers.get(name)) is not None
    }


def _retry_delay_seconds(response: Any, attempt: int) -> float:
    """Return a bounded delay using provider hints and conservative backoff."""
    fallback = min(5.0 * (2 ** max(attempt - 1, 0)), 120.0)
    status_code = getattr(response, "status_code", None)
    if status_code in {408, 500, 502, 503, 504}:
        # CLIProxyAPI's documented legacy transient-error cooldown is 60
        # seconds. Retrying earlier only consumes another call while its sole
        # credential is unavailable, so leave a small scheduling margin.
        fallback = max(fallback, 65.0)
    headers = getattr(response, "headers", None)
    if not hasattr(headers, "get"):
        return fallback

    delays = [fallback]
    retry_after = headers.get("retry-after")
    parsed_retry_after = _retry_after_seconds(retry_after)
    if parsed_retry_after is not None:
        delays.append(parsed_retry_after)
    for name in ("x-ratelimit-reset-requests", "x-ratelimit-reset-tokens"):
        parsed = _duration_seconds(headers.get(name))
        if parsed is not None:
            delays.append(parsed)
    return round(min(max(delays), 120.0), 3)


def _retry_after_seconds(value: Any) -> float | None:
    if value is None:
        return None
    text = str(value).strip()
    try:
        return max(float(text), 0.0)
    except ValueError:
        pass
    try:
        retry_at = parsedate_to_datetime(text)
        if retry_at.tzinfo is None:
            retry_at = retry_at.replace(tzinfo=timezone.utc)
        return max((retry_at - datetime.now(timezone.utc)).total_seconds(), 0.0)
    except (TypeError, ValueError, OverflowError):
        return None


def _duration_seconds(value: Any) -> float | None:
    if value is None:
        return None
    text = str(value).strip().casefold()
    if not text:
        return None
    matches = list(re.finditer(r"(\d+(?:\.\d+)?)(ms|s|m|h)", text))
    if not matches or "".join(match.group(0) for match in matches) != text:
        return None
    multipliers = {"ms": 0.001, "s": 1.0, "m": 60.0, "h": 3600.0}
    return sum(float(match.group(1)) * multipliers[match.group(2)] for match in matches)


def _image_data_url(path: Path) -> str:
    if not path.is_file():
        raise FileNotFoundError(path)
    mime = mimetypes.guess_type(path.name)[0] or "image/jpeg"
    encoded = base64.b64encode(path.read_bytes()).decode("ascii")
    return f"data:{mime};base64,{encoded}"
