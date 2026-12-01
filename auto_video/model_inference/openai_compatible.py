from __future__ import annotations

import base64
import hashlib
import json
import mimetypes
import threading
import time
from contextlib import contextmanager, nullcontext
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

import requests
from jsonschema import Draft202012Validator, ValidationError

from auto_video.language import PIPELINE_LANGUAGE_PROMPT
from .public_media import PublicMediaStore, public_media_transport_label
from .media_prefetch import MediaPrefetchError
from .model_failover import (
    SharedPhysicalRequestLimiter,
    failover_retry_exhausted,
    routed_model,
    routed_role,
)
from .openai_api import (
    API_MODE_RESPONSES,
    append_user_feedback,
    build_generation_payload,
    clear_request_error,
    endpoint_type,
    generation_endpoint,
    is_codex_oauth_model,
    normalize_api_mode,
    requests_session_for_base_url,
    resolve_api_mode,
    response_text,
    validate_generation_backend,
)


LONG_FORM_STRUCTURED_TASKS = frozenset(
    {
        "autonomous_adaptive_reference_script_revision",
        "autonomous_multi_source_script_first_story_plan",
        "autonomous_multi_source_evidence_capacity_revision",
        "autonomous_initial_script_and_youtube_plan",
        "production_narration_v1_full_draft",
        "production_narration_v1_global_naturalness_edit",
        "production_narration_v1_single_pass_audience_ready_full_text",
        "production_narration_v1_assurance_repair_1",
        "production_narration_v1_assurance_repair_2",
    }
)
CHUNKED_STRUCTURED_TASKS = frozenset(
    {
        "autonomous_adaptive_beat_evidence_chunk",
        "autonomous_multi_source_locked_beat_planning_chunk",
        "semantic_chapter_reranking",
    }
)


@dataclass(frozen=True)
class OpenAICompatibleInferenceConfig:
    base_url: str
    api_key: str
    model: str
    timeout_seconds: float = 180.0
    max_tokens: int | None = None
    temperature: float = 0.0
    image_detail: str = "low"
    max_retries: int = 3
    api_mode: str = "auto"

    def validate(self) -> None:
        if not self.base_url.strip() or not self.api_key.strip() or not self.model.strip():
            raise ValueError("inference base_url, api_key, and model are required")
        if self.timeout_seconds <= 0:
            raise ValueError("inference timeout must be positive")
        if self.max_tokens is not None and self.max_tokens <= 0:
            raise ValueError("inference max_tokens must be positive when configured")
        if self.image_detail not in {"low", "high", "auto"}:
            raise ValueError("image_detail must be low, high, or auto")
        if self.max_retries <= 0:
            raise ValueError("inference max_retries must be positive")
        normalize_api_mode(self.api_mode)
        validate_generation_backend(base_url=self.base_url, model=self.model)


class OpenAICompatibleStructuredBackend:
    """Strict structured-output LLM/VLM backend with secret-safe request auditing."""

    name = "openai-compatible-structured-reasoning"

    def __init__(
        self,
        config: OpenAICompatibleInferenceConfig,
        *,
        session: requests.Session | Any | None = None,
        request_limiter: SharedPhysicalRequestLimiter | None = None,
        public_media_store: PublicMediaStore | None = None,
    ) -> None:
        config.validate()
        self.config = config
        self.model_name = config.model
        self.session = (
            session
            if session is not None
            else requests_session_for_base_url(config.base_url)
        )
        self.model_four_attempts = bool(
            getattr(getattr(self.session, "circuit", None), "model_four_attempts", False)
        )
        self._session_owner_thread_id = threading.get_ident()
        self._session_local = threading.local()
        self.api_mode = resolve_api_mode(
            api_mode=config.api_mode,
            base_url=config.base_url,
            model=config.model,
        )
        self.endpoint = generation_endpoint(config.base_url, self.api_mode)
        self.audit_records: list[dict[str, Any]] = []
        self._audit_lock = threading.RLock()
        self._audit_capture = threading.local()
        self._request_guards: list[Callable[[str], Any]] = []
        self._audit_callbacks: list[Callable[[], Any]] = []
        self._codex_prompt_schema_only = False
        self.request_limiter = request_limiter
        self.public_media_store = public_media_store
        self.public_media_identity = (
            dict(public_media_store.identity)
            if public_media_store is not None
            else None
        )

    def _active_session(self) -> Any:
        """Use an isolated clone per worker thread when the transport supports it."""

        if threading.get_ident() == self._session_owner_thread_id:
            return self.session
        active = getattr(self._session_local, "session", None)
        if active is not None:
            return active
        clone = getattr(self.session, "clone", None)
        if callable(clone):
            active = clone()
            self._session_local.session = active
            return active
        # Test/custom sessions are allowed to opt out of cloning. Production
        # ModelFailoverSession implements clone(), so concurrent Sol calls never
        # share a mutable requests.Session connection/cookie container.
        return self.session

    @contextmanager
    def capture_audit_records(self) -> Any:
        """Return only audit rows emitted by this thread's logical call."""

        rows: list[dict[str, Any]] = []
        stack = getattr(self._audit_capture, "stack", None)
        if stack is None:
            stack = []
            self._audit_capture.stack = stack
        stack.append(rows)
        try:
            yield rows
        finally:
            stack.pop()

    def _record_audit(self, audit: dict[str, Any]) -> None:
        with self._audit_lock:
            self.audit_records.append(audit)
        for capture in list(getattr(self._audit_capture, "stack", ())):
            capture.append(audit)

    def register_request_hooks(
        self,
        *,
        request_guard: Callable[[str], Any] | None = None,
        audit_callback: Callable[[], Any] | None = None,
    ) -> None:
        """Install additive request guards/checkpoints without changing provider identity."""
        if request_guard is not None and request_guard not in self._request_guards:
            self._request_guards.append(request_guard)
        if audit_callback is not None and audit_callback not in self._audit_callbacks:
            self._audit_callbacks.append(audit_callback)

    @property
    def request_attempt_guarded(self) -> bool:
        return bool(self._request_guards)

    def _notify_audit_callbacks(self) -> None:
        for callback in self._audit_callbacks:
            callback()

    def infer_json(
        self,
        *,
        task: str,
        system_prompt: str,
        user_payload: Mapping[str, Any],
        response_schema: Mapping[str, Any],
        images: Sequence[tuple[str, Path | str]] = (),
        domain_validator: Callable[[Mapping[str, Any]], None] | None = None,
    ) -> dict[str, Any]:
        if not task.strip() or not system_prompt.strip():
            raise ValueError("structured inference task and system prompt are required")
        system_prompt = system_prompt + "\n\n" + PIPELINE_LANGUAGE_PROMPT
        image_rows = _prepare_images(
            images,
            detail=self.config.image_detail,
            public_media_store=self.public_media_store,
        )
        if self.public_media_store is not None and self.public_media_store.prefetcher is not None:
            failed_urls = self.public_media_store.prefetcher.wait_for(
                tuple(row["url"] for row in image_rows)
            )
            if failed_urls:
                failed = set(failed_urls)
                raise MediaPrefetchError(
                    f"Relay could not cache {len(failed)} image(s); visual request skipped",
                    failed_labels=tuple(
                        row["label"] for row in image_rows if row["url"] in failed
                    ),
                )
        user_content: list[dict[str, Any]] = [
            {
                "type": "text",
                "text": json.dumps(dict(user_payload), ensure_ascii=False, separators=(",", ":")),
            }
        ]
        for row in image_rows:
            user_content.extend(
                [
                    {"type": "text", "text": row["label"]},
                    {
                        "type": "image_url",
                        "image_url": {
                            "url": row["url"],
                            "detail": self.config.image_detail,
                        },
                    },
                ]
            )
        chat_body = {
            "model": self.config.model,
            "temperature": self.config.temperature,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_content},
            ],
            "response_format": {
                "type": "json_schema",
                "json_schema": {
                    "name": task,
                    "strict": True,
                    "schema": dict(response_schema),
                },
            },
        }
        if self.config.max_tokens is not None:
            chat_body[_token_limit_field(self.config.model)] = self.config.max_tokens
        body = build_generation_payload(
            chat_body,
            api_mode=self.api_mode,
            base_url=self.config.base_url,
        )
        stream_responses = (
            self.api_mode == API_MODE_RESPONSES
            and is_codex_oauth_model(self.config.model)
        )
        if stream_responses:
            # Codex OAuth is natively an SSE Responses transport.  Asking
            # CLIProxyAPI to collapse that stream into a non-streaming JSON
            # response can lose the terminal response.completed event and
            # incorrectly surface a 408.  Consume the native stream here and
            # recover the final Responses object instead.
            body["stream"] = True
            if self._codex_prompt_schema_only:
                body = _responses_prompt_schema_fallback(body)
        absolute_timeout_seconds = _structured_task_absolute_timeout_seconds(
            task,
            base_timeout_seconds=self.config.timeout_seconds,
        )
        idle_timeout_seconds = self.config.timeout_seconds
        if task == "youtube_material_candidate_selection":
            # Metadata replacement can wait behind slow provider inference.
            # Keep that wait bounded, but do not abandon an otherwise valid
            # selection before the observed provider latency window closes.
            idle_timeout_seconds = max(idle_timeout_seconds, 600.0)
        active_session = self._active_session()
        max_attempts = 1 if self.model_four_attempts else self.config.max_retries
        for attempt in range(1, max_attempts + 1):
            physical_guard_supported = bool(
                getattr(active_session, "supports_physical_attempt_guard", False)
            )
            physical_limiter_supported = bool(
                getattr(active_session, "supports_physical_attempt_limiter", False)
            )
            if not physical_guard_supported:
                for guard in self._request_guards:
                    guard(task)
            audit = {
                "task": task,
                "backend": self.name,
                "model": self.config.model,
                "api_mode": self.api_mode,
                "endpoint_type": endpoint_type(self.api_mode),
                "started_at": datetime.now(timezone.utc).isoformat(),
                "request_sha256": _request_hash(body),
                "streaming": stream_responses,
                "idle_timeout_seconds": idle_timeout_seconds,
                "absolute_timeout_seconds": absolute_timeout_seconds,
                "structured_output_transport": (
                    "prompt_schema_local_validation"
                    if stream_responses and "text" not in body
                    else "provider_json_schema"
                ),
                "images": [
                    {
                        "label": row["label"],
                        "path": row["path"],
                        "sha256": row["sha256"],
                        "transport": row["transport"],
                    }
                    for row in image_rows
                ],
                "attempt": attempt,
            }
            response: Any = None
            raw: Any = None
            response_body: bytes | None = None
            try:
                request_deadline = time.monotonic() + absolute_timeout_seconds
                headers = {
                    "Authorization": f"Bearer {self.config.api_key}",
                    "Content-Type": "application/json",
                    "User-Agent": "auto-video-production-models/1.0",
                }
                if stream_responses:
                    headers["Accept"] = "text/event-stream"
                    headers["Originator"] = "codex_cli_rs"
                request_options: dict[str, Any] = {
                    "headers": headers,
                    "json": body,
                    "timeout": idle_timeout_seconds,
                    "stream": stream_responses,
                }
                if physical_guard_supported:
                    request_options["_auto_video_logical_operation"] = task
                    request_options["_auto_video_request_fingerprint"] = audit[
                        "request_sha256"
                    ]
                    if self.model_four_attempts:
                        def validate_retrieval_response(raw_response: Any) -> None:
                            payload, _ = _decode_response_payload(
                                raw_response,
                                stream_responses=stream_responses,
                            )
                            parsed_response = _json_object(
                                response_text(payload, api_mode=self.api_mode)
                            )
                            Draft202012Validator(dict(response_schema)).validate(
                                parsed_response
                            )
                            if domain_validator is not None:
                                domain_validator(parsed_response)

                        request_options["_auto_video_response_validator"] = (
                            validate_retrieval_response
                        )
                    def guard_physical_request() -> None:
                        for guard in self._request_guards:
                            guard(task)

                    request_options["_auto_video_request_guard"] = (
                        guard_physical_request
                    )
                    if stream_responses:
                        # A failover session buffers each physical SSE response so
                        # that it can inspect provider-side overload events.  Give
                        # that layer the same absolute budget; otherwise a decode
                        # timeout is only discovered after the circuit has already
                        # treated the physical request as available.
                        request_options[
                            "_auto_video_stream_absolute_timeout_seconds"
                        ] = absolute_timeout_seconds
                if physical_limiter_supported and self.request_limiter is not None:
                    request_options["_auto_video_request_limiter"] = (
                        self.request_limiter
                    )
                physical_slot = (
                    nullcontext()
                    if physical_limiter_supported or self.request_limiter is None
                    else self.request_limiter.slot()
                )
                with physical_slot:
                    response = active_session.post(self.endpoint, **request_options)
                    actual_model = routed_model(response, self.config.model)
                    audit["model"] = actual_model
                    audit["model_route"] = routed_role(response)
                    if actual_model != self.config.model:
                        routed_body = dict(body)
                        routed_body["model"] = actual_model
                        audit["request_sha256"] = _request_hash(routed_body)
                    response.raise_for_status()
                    raw, response_body = _decode_response_payload(
                        response,
                        stream_responses=stream_responses,
                        deadline_monotonic=(
                            None
                            if bool(
                                getattr(
                                    response,
                                    "_auto_video_stream_deadline_enforced",
                                    False,
                                )
                            )
                            else request_deadline
                        ),
                    )
                content = response_text(raw, api_mode=self.api_mode)
                parsed = _json_object(content)
                Draft202012Validator(dict(response_schema)).validate(parsed)
                if domain_validator is not None:
                    domain_validator(parsed)
            except Exception as exc:
                if response is None:
                    audit["model"] = routed_model(exc, self.config.model)
                    audit["model_route"] = routed_role(exc)
                status = getattr(response, "status_code", None)
                semantic_failure = isinstance(
                    exc, (TypeError, ValueError, KeyError, ValidationError)
                ) and not isinstance(exc, requests.HTTPError)
                transport_failure = isinstance(
                    exc, (requests.Timeout, requests.ConnectionError)
                )
                transient_http = isinstance(exc, requests.HTTPError) and (
                    status in {408, 429}
                    or (status is not None and status >= 500)
                )
                provider_retry_exhausted = failover_retry_exhausted(
                    response if response is not None else exc
                )
                retry = attempt < max_attempts and (
                    semantic_failure
                    or (
                        not provider_retry_exhausted
                        and (transport_failure or transient_http)
                    )
                )
                retry_delay = (
                    min(5.0 * (2 ** (attempt - 1)), 30.0)
                    if retry and (transport_failure or transient_http)
                    else None
                )
                audit.update(
                    {
                        "finished_at": datetime.now(timezone.utc).isoformat(),
                        "success": False,
                        "retry": retry,
                        "error": _safe_error(exc),
                        "failure_kind": (
                            "semantic_output"
                            if semantic_failure
                            else "transport"
                            if transport_failure
                            else "http_response"
                        ),
                        "provider_retry_exhausted": provider_retry_exhausted,
                    }
                )
                if status is not None:
                    audit["http_status"] = status
                if retry_delay is not None:
                    audit["retry_delay_seconds"] = retry_delay
                if transport_failure:
                    audit["billing_uncertain"] = True
                if response is not None:
                    audit["request_id"] = _request_id(response)
                    audit["response_sha256"] = _response_sha256(
                        response,
                        raw,
                        response_body=response_body,
                    )
                if isinstance(raw, Mapping):
                    audit["usage"] = dict(raw.get("usage") or {})
                self._record_audit(audit)
                self._notify_audit_callbacks()
                if retry:
                    if _should_adapt_codex_schema_transport(
                        exc,
                        body=body,
                        stream_responses=stream_responses,
                    ):
                        self._codex_prompt_schema_only = True
                        body = _responses_prompt_schema_fallback(body)
                        audit["retry_adaptation"] = "prompt_schema_local_validation"
                        if retry_delay is not None:
                            time.sleep(retry_delay)
                    elif semantic_failure:
                        body = dict(body)
                        append_user_feedback(
                            body,
                            api_mode=self.api_mode,
                            text=(
                                "The previous response was unusable. Regenerate the entire "
                                "strict JSON object and satisfy every schema constraint. "
                                f"Local error: {_safe_error(exc, 600)}"
                            ),
                        )
                    elif retry_delay is not None:
                        time.sleep(retry_delay)
                    continue
                if not semantic_failure:
                    raise clear_request_error(
                        api_mode=self.api_mode,
                        model=self.config.model,
                        endpoint=self.endpoint,
                        error=exc,
                        status_code=status,
                    ) from exc
                raise
            audit.update(
                {
                    "finished_at": datetime.now(timezone.utc).isoformat(),
                    "success": True,
                    "request_id": _request_id(response),
                    "response_sha256": _response_sha256(
                        response,
                        raw,
                        response_body=response_body,
                    ),
                    "parsed_output_sha256": hashlib.sha256(
                        json.dumps(parsed, ensure_ascii=False, sort_keys=True).encode("utf-8")
                    ).hexdigest(),
                    "usage": dict(raw.get("usage") or {}) if isinstance(raw, Mapping) else {},
                }
            )
            self._record_audit(audit)
            self._notify_audit_callbacks()
            return parsed
        raise RuntimeError("structured model inference failed after retries")


def _prepare_images(
    images: Sequence[tuple[str, Path | str]],
    *,
    detail: str,
    public_media_store: PublicMediaStore | None = None,
) -> list[dict[str, str]]:
    del detail
    output: list[dict[str, str]] = []
    resolved: list[tuple[str, Path, bytes, str, str]] = []
    for label, raw_path in images:
        path = Path(raw_path).expanduser().resolve()
        if not path.is_file():
            raise FileNotFoundError(path)
        data = path.read_bytes()
        mime = mimetypes.guess_type(path.name)[0] or "image/jpeg"
        if not mime.startswith("image/"):
            raise ValueError(f"multimodal input must be an image: {path}")
        resolved.append(
            (
                str(label).strip() or path.name,
                path,
                data,
                mime,
                hashlib.sha256(data).hexdigest(),
            )
        )
    public_references = (
        public_media_store.publish_many(tuple(row[1] for row in resolved))
        if public_media_store is not None
        else ()
    )
    for index, (label, path, data, mime, digest) in enumerate(resolved):
        url = (
            public_references[index].url
            if public_media_store is not None
            else f"data:{mime};base64,{base64.b64encode(data).decode('ascii')}"
        )
        output.append(
            {
                "label": label,
                "path": str(path),
                "sha256": digest,
                "url": url,
                "transport": (
                    public_media_transport_label(public_media_store, batch=False)
                    if public_media_store is not None
                    else "inline_data_url"
                ),
            }
        )
    return output


def _request_hash(body: Mapping[str, Any]) -> str:
    sanitized = json.loads(json.dumps(body, ensure_ascii=False))
    messages = sanitized.get("messages") or sanitized.get("input")
    if isinstance(messages, list):
        for message in messages:
            content = message.get("content") if isinstance(message, dict) else None
            if not isinstance(content, list):
                continue
            for item in content:
                if not isinstance(item, dict) or item.get("type") not in {
                    "image_url",
                    "input_image",
                }:
                    continue
                image = item.get("image_url")
                if isinstance(image, dict) and isinstance(image.get("url"), str):
                    image["url"] = "media-url:<redacted>;sha256=" + hashlib.sha256(
                        image["url"].encode("utf-8")
                    ).hexdigest()
                elif isinstance(image, str):
                    item["image_url"] = "media-url:<redacted>;sha256=" + hashlib.sha256(
                        image.encode("utf-8")
                    ).hexdigest()
    return hashlib.sha256(
        json.dumps(sanitized, ensure_ascii=False, sort_keys=True).encode("utf-8")
    ).hexdigest()


def _token_limit_field(model: str) -> str:
    return "max_completion_tokens" if is_codex_oauth_model(model) else "max_tokens"


def _request_id(response: Any) -> str | None:
    headers = getattr(response, "headers", None)
    return headers.get("x-request-id") if hasattr(headers, "get") else None


def _decode_response_payload(
    response: Any,
    *,
    stream_responses: bool,
    deadline_monotonic: float | None = None,
) -> tuple[Any, bytes | None]:
    headers = getattr(response, "headers", None)
    content_type = str(headers.get("content-type") or "") if hasattr(headers, "get") else ""
    if not stream_responses or "text/event-stream" not in content_type.casefold():
        return response.json(), None

    completed: Mapping[str, Any] | None = None
    body_chunks: list[bytes] = []
    for raw_line in response.iter_lines():
        line = raw_line if isinstance(raw_line, bytes) else str(raw_line).encode(
            "utf-8", errors="replace"
        )
        body_chunks.append(line + b"\n")
        if not line.startswith(b"data:"):
            _enforce_sse_deadline(response, deadline_monotonic)
            continue
        data = line[5:].strip()
        if not data or data == b"[DONE]":
            _enforce_sse_deadline(response, deadline_monotonic)
            continue
        event = json.loads(data.decode("utf-8"))
        if not isinstance(event, Mapping):
            _enforce_sse_deadline(response, deadline_monotonic)
            continue
        event_type = str(event.get("type") or "")
        if event_type == "response.completed":
            response_payload = event.get("response")
            if not isinstance(response_payload, Mapping):
                raise ValueError("Responses SSE completed event is missing response payload")
            completed = response_payload
            break
        if event_type in {"error", "response.failed", "response.incomplete"}:
            detail = event.get("error") or event.get("response") or event
            if _transient_sse_error(detail):
                raise requests.ConnectionError(
                    f"Responses SSE returned transient {event_type}: "
                    f"{_safe_sse_shape(detail)}"
                )
            raise ValueError(f"Responses SSE returned {event_type}: {_safe_sse_shape(detail)}")
        _enforce_sse_deadline(response, deadline_monotonic)

    response_body = b"".join(body_chunks)
    if completed is None:
        raise requests.ConnectionError(
            "Responses SSE stream disconnected before response.completed"
        )
    return dict(completed), response_body


def _enforce_sse_deadline(
    response: Any,
    deadline_monotonic: float | None,
) -> None:
    if deadline_monotonic is None or time.monotonic() < deadline_monotonic:
        return
    close = getattr(response, "close", None)
    if callable(close):
        close()
    raise requests.Timeout("Responses SSE exceeded the absolute request deadline")


def _structured_task_absolute_timeout_seconds(
    task: str,
    *,
    base_timeout_seconds: float,
) -> float:
    base = float(base_timeout_seconds)
    if task == "youtube_material_candidate_selection":
        return max(base, 660.0)
    if task in LONG_FORM_STRUCTURED_TASKS:
        return max(base, 300.0)
    if task in CHUNKED_STRUCTURED_TASKS:
        return max(base, 180.0)
    return base


def _safe_sse_shape(value: Any, limit: int = 600) -> str:
    try:
        text = json.dumps(value, ensure_ascii=False, sort_keys=True)
    except Exception:
        text = str(value)
    text = text.replace("\r", " ").replace("\n", " ")
    return text if len(text) <= limit else text[: limit - 3] + "..."


def _should_adapt_codex_schema_transport(
    exc: Exception,
    *,
    body: Mapping[str, Any],
    stream_responses: bool,
) -> bool:
    if not stream_responses or "text" not in body:
        return False
    if not isinstance(exc, requests.ConnectionError):
        return False
    message = str(exc).casefold()
    return "overload" in message or "service_unavailable" in message


def _responses_prompt_schema_fallback(body: Mapping[str, Any]) -> dict[str, Any]:
    adapted = json.loads(json.dumps(dict(body), ensure_ascii=False))
    # The Codex subscription backend owns its output-token policy.  Some SOL
    # routes surface a misleading server_is_overloaded event when this field is
    # supplied through a compatibility proxy.
    adapted.pop("max_output_tokens", None)
    text_config = adapted.get("text")
    response_format = (
        text_config.get("format") if isinstance(text_config, Mapping) else None
    )
    if isinstance(text_config, dict):
        text_config.pop("format", None)
        if not text_config:
            adapted.pop("text", None)
    if not isinstance(response_format, Mapping):
        return adapted

    schema = response_format.get("schema")
    contract = {
        "name": response_format.get("name"),
        "strict": True,
        "schema": schema if isinstance(schema, Mapping) else response_format,
    }
    instruction = (
        "\n\nReturn exactly one JSON object with no Markdown or commentary. "
        "It must satisfy this JSON Schema exactly; the client will reject any "
        "non-conforming output: "
        + json.dumps(contract, ensure_ascii=False, separators=(",", ":"))
    )
    rows = adapted.get("input")
    if not isinstance(rows, list):
        raise ValueError("Responses payload is missing input for schema transport fallback")
    instruction_parts: list[str] = []
    retained_rows: list[Any] = []
    for row in rows:
        if not isinstance(row, dict) or row.get("role") not in {"system", "developer"}:
            retained_rows.append(row)
            continue
        content = row.get("content")
        if isinstance(content, str):
            instruction_parts.append(content)
        elif isinstance(content, list):
            instruction_parts.extend(
                str(block.get("text") or "")
                for block in content
                if isinstance(block, Mapping)
                and block.get("type") in {"text", "input_text"}
            )
    adapted["input"] = retained_rows
    existing_instructions = str(adapted.get("instructions") or "").strip()
    adapted["instructions"] = "\n\n".join(
        value.strip()
        for value in [existing_instructions, *instruction_parts, instruction.strip()]
        if value.strip()
    )
    return adapted


def _transient_sse_error(value: Any) -> bool:
    if isinstance(value, Mapping):
        fields = [
            str(value.get(name) or "")
            for name in ("code", "type", "message", "status")
        ]
        nested = value.get("error")
        if isinstance(nested, Mapping):
            fields.extend(
                str(nested.get(name) or "")
                for name in ("code", "type", "message", "status")
            )
        text = " ".join(fields).casefold()
    else:
        text = str(value).casefold()
    return any(
        marker in text
        for marker in (
            "overload",
            "service_unavailable",
            "server_error",
            "internal_server",
            "temporarily unavailable",
            "timeout",
            "rate_limit",
            "rate limit",
        )
    )


def _response_sha256(
    response: Any,
    raw: Any,
    *,
    response_body: bytes | None = None,
) -> str:
    content = response_body or b""
    if not content:
        try:
            content = getattr(response, "content", b"")
        except RuntimeError:
            content = b""
    if isinstance(content, str):
        content = content.encode("utf-8", errors="replace")
    if not content and raw is not None:
        content = json.dumps(raw, ensure_ascii=False, sort_keys=True).encode("utf-8")
    if not isinstance(content, bytes):
        content = str(content).encode("utf-8", errors="replace")
    return hashlib.sha256(content).hexdigest()


def _safe_error(exc: Exception, limit: int = 1000) -> str:
    text = f"{type(exc).__name__}: {exc}".replace("\r", " ").replace("\n", " ")
    return text if len(text) <= limit else text[: limit - 3] + "..."


def _json_object(content: str) -> dict[str, Any]:
    text = content.strip()
    if text.startswith("```"):
        lines = text.splitlines()[1:]
        if lines and lines[-1].strip() == "```":
            lines.pop()
        text = "\n".join(lines).strip()
    parsed = json.loads(text)
    if not isinstance(parsed, dict):
        raise ValueError("structured model response must be a JSON object")
    return parsed
