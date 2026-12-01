from __future__ import annotations

import copy
import os
import re
from typing import Any, Mapping, MutableMapping, Sequence
from urllib.parse import urlparse, urlsplit, urlunsplit

import requests
from requests.adapters import HTTPAdapter


API_MODE_AUTO = "auto"
API_MODE_RESPONSES = "responses"
API_MODE_CHAT_COMPLETIONS = "chat_completions"
VALID_API_MODES = {
    API_MODE_AUTO,
    API_MODE_RESPONSES,
    API_MODE_CHAT_COMPLETIONS,
}

# Versioned GPT aliases exposed by the local OAuth proxy use this shape.  Keep
# capability detection generic so runtime model names remain configuration data.
_CODEX_OAUTH_MODEL_RE = re.compile(r"^gpt-\d+(?:\.\d+)*(?:$|[-.])", re.IGNORECASE)
_LOOPBACK_HOSTS = {"localhost", "127.0.0.1", "::1"}
_TTS_ONLY_API_HOSTS = {"api.minimaxi.com", "api.minimax.io"}
_DEFAULT_TAILSCALE_RELAY_MODEL_PREFIX = "api_azure_openai_"
_TAILSCALE_RELAY_PROXY_ENV = "TAILSCALE_RELAY_PROXY"
_HF_IMAGE_READ_MIRROR_ENV = "AUTO_VIDEO_HF_IMAGE_READ_MIRROR"
_HTTP_POOL_SIZE_ENV = "AUTO_VIDEO_HTTP_POOL_SIZE"
_DEFAULT_HTTP_POOL_SIZE = 32
_MAX_HTTP_POOL_SIZE = 256


def normalize_api_mode(value: Any) -> str:
    mode = str(value or API_MODE_AUTO).strip().casefold()
    if mode not in VALID_API_MODES:
        choices = ", ".join(sorted(VALID_API_MODES))
        raise ValueError(f"api_mode must be one of: {choices}; got {value!r}")
    return mode


def is_codex_oauth_model(model: str) -> bool:
    return bool(_CODEX_OAUTH_MODEL_RE.match(model.strip()))


def is_loopback_base_url(base_url: str) -> bool:
    parsed = urlparse(base_url.strip())
    return (parsed.hostname or "").casefold() in _LOOPBACK_HOSTS


def is_tailscale_relay_base_url(base_url: str) -> bool:
    parsed = urlparse(base_url.strip())
    configured_host = (
        os.environ.get("TAILSCALE_RELAY_HOST")
        or urlparse(os.environ.get("TAILSCALE_RELAY_BASE_URL", "")).hostname
        or ""
    ).strip().casefold()
    return bool(configured_host) and (parsed.hostname or "").casefold() == configured_host


def _outbound_model_prefix(base_url: str) -> str:
    if not is_tailscale_relay_base_url(base_url):
        return ""
    configured = os.environ.get("TAILSCALE_RELAY_MODEL_PREFIX")
    return (
        _DEFAULT_TAILSCALE_RELAY_MODEL_PREFIX
        if configured is None
        else configured.strip()
    )


def _tailscale_relay_proxy(base_url: str) -> str:
    if not is_tailscale_relay_base_url(base_url):
        return ""
    proxy = (os.environ.get(_TAILSCALE_RELAY_PROXY_ENV) or "").strip()
    if not proxy:
        return ""
    parsed = urlparse(proxy)
    if parsed.scheme not in {"http", "https"} or not parsed.hostname:
        raise ValueError(
            f"{_TAILSCALE_RELAY_PROXY_ENV} must be an HTTP(S) proxy URL"
        )
    return proxy


def _hf_image_read_mirror(base_url: str) -> str:
    if not is_tailscale_relay_base_url(base_url):
        return ""
    mirror = (os.environ.get(_HF_IMAGE_READ_MIRROR_ENV) or "").strip()
    if not mirror:
        return ""
    parsed = urlsplit(mirror)
    if (
        parsed.scheme != "https"
        or not parsed.hostname
        or parsed.username
        or parsed.password
        or parsed.path not in {"", "/"}
        or parsed.query
        or parsed.fragment
    ):
        raise ValueError(f"{_HF_IMAGE_READ_MIRROR_ENV} must be an HTTPS origin")
    return f"https://{parsed.netloc}"


def _rewrite_hf_image_url(url: str, mirror: str) -> str:
    parsed = urlsplit(url)
    if (
        parsed.scheme != "https"
        or parsed.hostname != "huggingface.co"
        or not parsed.path.startswith("/datasets/")
        or "/resolve/" not in parsed.path
    ):
        return url
    target = urlsplit(mirror)
    return urlunsplit((target.scheme, target.netloc, parsed.path, parsed.query, parsed.fragment))


def routed_public_media_url(base_url: str, url: str, *, mirror: str | None = None) -> str:
    """Return the exact media URL that a Relay model request will carry."""
    if mirror is None:
        mirror = _hf_image_read_mirror(base_url)
    return _rewrite_hf_image_url(url, mirror) if mirror else url


def _rewrite_hf_image_urls(payload: Any, mirror: str) -> None:
    if isinstance(payload, MutableMapping):
        value = payload.get("image_url")
        if isinstance(value, str):
            payload["image_url"] = _rewrite_hf_image_url(value, mirror)
        elif isinstance(value, MutableMapping) and isinstance(value.get("url"), str):
            value["url"] = _rewrite_hf_image_url(value["url"], mirror)
        for child in payload.values():
            _rewrite_hf_image_urls(child, mirror)
    elif isinstance(payload, list):
        for child in payload:
            _rewrite_hf_image_urls(child, mirror)


def _http_pool_size() -> int:
    raw = os.environ.get(_HTTP_POOL_SIZE_ENV)
    if raw is None or not raw.strip():
        return _DEFAULT_HTTP_POOL_SIZE
    try:
        size = int(raw)
    except ValueError as exc:
        raise ValueError(
            f"{_HTTP_POOL_SIZE_ENV} must be an integer between 1 and "
            f"{_MAX_HTTP_POOL_SIZE}"
        ) from exc
    if not 1 <= size <= _MAX_HTTP_POOL_SIZE:
        raise ValueError(
            f"{_HTTP_POOL_SIZE_ENV} must be between 1 and "
            f"{_MAX_HTTP_POOL_SIZE}; got {size}"
        )
    return size


class _ProviderRoutedSession(requests.Session):
    """Apply transport-only model aliases at the final HTTP boundary."""

    def __init__(self, *, base_url: str) -> None:
        super().__init__()
        self._base_url = base_url
        self._model_prefix = _outbound_model_prefix(base_url)
        self._hf_image_read_mirror = _hf_image_read_mirror(base_url)

    def clone(self) -> _ProviderRoutedSession:
        cloned = requests_session_for_base_url(self._base_url)
        cloned._model_prefix = self._model_prefix
        cloned._hf_image_read_mirror = self._hf_image_read_mirror
        cloned.trust_env = self.trust_env
        cloned.proxies.clear()
        cloned.proxies.update(self.proxies)
        return cloned

    def request(self, method: str, url: str, **kwargs: Any) -> requests.Response:
        payload = kwargs.get("json")
        if (self._model_prefix or self._hf_image_read_mirror) and isinstance(payload, Mapping):
            routed_payload = copy.deepcopy(dict(payload))
            logical_model = str(payload.get("model") or "").strip()
            if self._model_prefix and is_codex_oauth_model(logical_model):
                routed_payload["model"] = f"{self._model_prefix}{logical_model}"
            if self._hf_image_read_mirror:
                _rewrite_hf_image_urls(routed_payload, self._hf_image_read_mirror)
            kwargs["json"] = routed_payload
        return super().request(method, url, **kwargs)


def validate_generation_backend(*, base_url: str, model: str) -> None:
    """Reject providers that are reserved for non-inference project features."""
    parsed = urlparse(base_url.strip())
    model_name = model.strip().casefold()
    if (
        (parsed.hostname or "").casefold() in _TTS_ONLY_API_HOSTS
        or "minimax" in model_name
    ):
        raise ValueError(
            "MiniMax is TTS-only in auto_video and cannot be used as an "
            "LLM, VLM, or Planner inference backend"
        )


def requests_session_for_base_url(base_url: str) -> Any:
    """Create a provider session with isolated loopback/tailnet proxy routing."""
    session = _ProviderRoutedSession(base_url=base_url)
    pool_size = _http_pool_size()
    adapter = HTTPAdapter(
        pool_connections=pool_size,
        pool_maxsize=pool_size,
        max_retries=0,
        pool_block=True,
    )
    session.mount("http://", adapter)
    session.mount("https://", adapter)
    if is_loopback_base_url(base_url):
        session.trust_env = False
    elif is_tailscale_relay_base_url(base_url):
        session.trust_env = False
        relay_proxy = _tailscale_relay_proxy(base_url)
        if relay_proxy:
            session.proxies.update({"http": relay_proxy, "https": relay_proxy})
    return session


def resolve_api_mode(*, api_mode: Any, base_url: str, model: str) -> str:
    """Resolve an explicit provider capability or conservatively detect CLIProxyAPI."""
    configured = normalize_api_mode(api_mode)
    if configured != API_MODE_AUTO:
        return configured
    if is_loopback_base_url(base_url) and is_codex_oauth_model(model):
        return API_MODE_RESPONSES
    return API_MODE_CHAT_COMPLETIONS


def generation_endpoint(base_url: str, api_mode: str) -> str:
    mode = normalize_api_mode(api_mode)
    if mode == API_MODE_AUTO:
        raise ValueError("generation_endpoint requires a resolved api_mode")
    root = base_url.strip().rstrip("/")
    for suffix in ("/chat/completions", "/responses"):
        if root.casefold().endswith(suffix):
            root = root[: -len(suffix)].rstrip("/")
            break
    path = "/responses" if mode == API_MODE_RESPONSES else "/chat/completions"
    return f"{root}{path}" if root.casefold().endswith("/v1") else f"{root}/v1{path}"


def endpoint_type(api_mode: str) -> str:
    mode = normalize_api_mode(api_mode)
    if mode == API_MODE_AUTO:
        raise ValueError("endpoint_type requires a resolved api_mode")
    return "v1/responses" if mode == API_MODE_RESPONSES else "v1/chat/completions"


def build_generation_payload(
    chat_payload: Mapping[str, Any],
    *,
    api_mode: str,
    base_url: str = "",
) -> dict[str, Any]:
    """Convert the small Chat payload surface used by auto_video to Responses."""
    mode = normalize_api_mode(api_mode)
    payload = copy.deepcopy(dict(chat_payload))
    if mode == API_MODE_CHAT_COMPLETIONS:
        return payload
    if mode != API_MODE_RESPONSES:
        raise ValueError("build_generation_payload requires a resolved api_mode")

    messages = payload.pop("messages", None)
    if not isinstance(messages, Sequence) or isinstance(messages, (str, bytes)):
        raise ValueError("Responses conversion requires a messages array")
    payload["input"] = messages_to_responses_input(messages)

    response_format = payload.pop("response_format", None)
    if response_format is not None:
        set_structured_format(payload, api_mode=mode, response_format=response_format)

    token_limit = payload.pop("max_completion_tokens", None)
    if token_limit is None:
        token_limit = payload.pop("max_tokens", None)
    if token_limit is not None:
        payload["max_output_tokens"] = token_limit

    # Codex OAuth reasoning models accept only their default sampling behavior.
    # Keep these fields for other explicitly configured Responses providers.
    if is_codex_oauth_model(str(payload.get("model") or "")):
        payload.pop("temperature", None)
        payload.pop("top_p", None)

    payload.setdefault("store", False)
    return payload


def messages_to_responses_input(messages: Sequence[Any]) -> list[dict[str, Any]]:
    converted: list[dict[str, Any]] = []
    for index, raw_message in enumerate(messages):
        if not isinstance(raw_message, Mapping):
            raise ValueError(f"messages[{index}] must be an object")
        role = str(raw_message.get("role") or "").strip()
        if role not in {"system", "developer", "user", "assistant"}:
            raise ValueError(f"messages[{index}] has unsupported Responses role: {role!r}")
        content = raw_message.get("content")
        if isinstance(content, str):
            converted_content: Any = content
        elif isinstance(content, Sequence) and not isinstance(content, (str, bytes)):
            converted_content = [
                _content_block_to_responses(block, message_index=index, block_index=block_index)
                for block_index, block in enumerate(content)
            ]
        else:
            raise ValueError(f"messages[{index}].content must be text or an array")
        converted.append({"role": role, "content": converted_content})
    return converted


def append_user_feedback(
    payload: MutableMapping[str, Any],
    *,
    api_mode: str,
    text: str,
    chat_content_blocks: bool = True,
) -> None:
    mode = normalize_api_mode(api_mode)
    if mode == API_MODE_RESPONSES:
        rows = payload.get("input")
        if not isinstance(rows, list):
            raise ValueError("Responses payload is missing input while appending retry feedback")
        rows.append(
            {
                "role": "user",
                "content": [{"type": "input_text", "text": text}],
            }
        )
        return
    if mode == API_MODE_CHAT_COMPLETIONS:
        rows = payload.get("messages")
        if not isinstance(rows, list):
            raise ValueError("Chat payload is missing messages while appending retry feedback")
        rows.append(
            {
                "role": "user",
                "content": (
                    [{"type": "text", "text": text}]
                    if chat_content_blocks
                    else text
                ),
            }
        )
        return
    raise ValueError("append_user_feedback requires a resolved api_mode")


def set_structured_format(
    payload: MutableMapping[str, Any],
    *,
    api_mode: str,
    response_format: Mapping[str, Any] | None,
) -> None:
    mode = normalize_api_mode(api_mode)
    payload.pop("response_format", None)
    payload.pop("text", None)
    if response_format is None:
        return
    format_copy = copy.deepcopy(dict(response_format))
    if mode == API_MODE_CHAT_COMPLETIONS:
        payload["response_format"] = format_copy
        return
    if mode != API_MODE_RESPONSES:
        raise ValueError("set_structured_format requires a resolved api_mode")
    if format_copy.get("type") == "json_schema":
        schema = format_copy.get("json_schema")
        if not isinstance(schema, Mapping):
            raise ValueError("json_schema response_format must contain json_schema")
        format_copy = {"type": "json_schema", **copy.deepcopy(dict(schema))}
    payload["text"] = {"format": format_copy}


def has_structured_format(payload: Mapping[str, Any], *, api_mode: str) -> bool:
    mode = normalize_api_mode(api_mode)
    if mode == API_MODE_RESPONSES:
        text = payload.get("text")
        return isinstance(text, Mapping) and isinstance(text.get("format"), Mapping)
    if mode == API_MODE_CHAT_COMPLETIONS:
        return isinstance(payload.get("response_format"), Mapping)
    raise ValueError("has_structured_format requires a resolved api_mode")


def structured_format_type(payload: Mapping[str, Any], *, api_mode: str) -> str:
    mode = normalize_api_mode(api_mode)
    if mode == API_MODE_RESPONSES:
        text = payload.get("text")
        value = text.get("format") if isinstance(text, Mapping) else None
    elif mode == API_MODE_CHAT_COMPLETIONS:
        value = payload.get("response_format")
    else:
        raise ValueError("structured_format_type requires a resolved api_mode")
    return str(value.get("type") or "") if isinstance(value, Mapping) else ""


def response_text(payload: Any, *, api_mode: str) -> str:
    mode = normalize_api_mode(api_mode)
    if not isinstance(payload, Mapping):
        raise ValueError(f"{mode} response body must be a JSON object")
    if mode == API_MODE_CHAT_COMPLETIONS:
        return _chat_response_text(payload)
    if mode != API_MODE_RESPONSES:
        raise ValueError("response_text requires a resolved api_mode")

    error = payload.get("error")
    if error:
        raise ValueError(f"Responses returned an error object: {_safe_shape(error)}")
    refusal: str | None = None
    parts: list[str] = []
    output_text = payload.get("output_text")
    if isinstance(output_text, str) and output_text.strip():
        return output_text.strip()
    output = payload.get("output")
    output_types: list[str] = []
    if isinstance(output, Sequence) and not isinstance(output, (str, bytes)):
        for item in output:
            if not isinstance(item, Mapping):
                continue
            output_types.append(str(item.get("type") or "unknown"))
            content = item.get("content")
            if not isinstance(content, Sequence) or isinstance(content, (str, bytes)):
                continue
            for block in content:
                if not isinstance(block, Mapping):
                    continue
                block_type = str(block.get("type") or "")
                if block_type in {"output_text", "text"} and isinstance(block.get("text"), str):
                    parts.append(str(block["text"]))
                elif block_type == "refusal":
                    refusal = str(block.get("refusal") or "model refused the request")
    text = "".join(parts).strip()
    if text:
        return text
    if refusal:
        raise ValueError(f"Responses model refused the request: {refusal}")
    status = str(payload.get("status") or "unknown")
    types = ",".join(output_types) if output_types else "none"
    raise ValueError(
        "Responses response is missing output text; "
        f"status={status}, output_types={types}"
    )


def clear_request_error(
    *,
    api_mode: str,
    model: str,
    endpoint: str,
    error: BaseException,
    status_code: int | None = None,
) -> RuntimeError:
    status = f", HTTP {status_code}" if status_code is not None else ""
    detail = str(error).replace("\r", " ").replace("\n", " ").strip()
    if len(detail) > 600:
        detail = detail[:597] + "..."
    return RuntimeError(
        f"OpenAI-compatible {api_mode} request failed for model {model!r} "
        f"at {endpoint}{status}: {type(error).__name__}: {detail or '<no detail>'}"
    )


def _content_block_to_responses(
    raw_block: Any,
    *,
    message_index: int,
    block_index: int,
) -> dict[str, Any]:
    if not isinstance(raw_block, Mapping):
        raise ValueError(f"messages[{message_index}].content[{block_index}] must be an object")
    block = copy.deepcopy(dict(raw_block))
    block_type = str(block.get("type") or "")
    if block_type in {"text", "input_text"}:
        text = block.get("text")
        if not isinstance(text, str):
            raise ValueError(
                f"messages[{message_index}].content[{block_index}].text must be text"
            )
        return {"type": "input_text", "text": text}
    if block_type in {"image_url", "input_image"}:
        image = block.get("image_url")
        detail = block.get("detail")
        if isinstance(image, Mapping):
            detail = image.get("detail", detail)
            image = image.get("url")
        if not isinstance(image, str) or not image.strip():
            raise ValueError(
                f"messages[{message_index}].content[{block_index}] is missing image_url"
            )
        converted = {"type": "input_image", "image_url": image}
        if detail is not None:
            converted["detail"] = detail
        return converted
    raise ValueError(
        f"messages[{message_index}].content[{block_index}] has unsupported block type: "
        f"{block_type!r}"
    )


def _chat_response_text(payload: Mapping[str, Any]) -> str:
    try:
        message = payload["choices"][0]["message"]
        content = message["content"]
    except (KeyError, IndexError, TypeError) as exc:
        raise ValueError("Chat Completions response is missing choices[0].message.content") from exc
    if isinstance(message, Mapping) and message.get("refusal"):
        raise ValueError("Chat Completions model refused the request")
    if isinstance(content, str) and content.strip():
        return content.strip()
    if isinstance(content, Sequence) and not isinstance(content, (str, bytes)):
        text = "".join(
            str(item.get("text") or "")
            for item in content
            if isinstance(item, Mapping) and item.get("type") in {"text", "output_text"}
        ).strip()
        if text:
            return text
    choice = payload.get("choices", [{}])[0]
    finish_reason = (
        str(choice.get("finish_reason") or "unknown")
        if isinstance(choice, Mapping)
        else "unknown"
    )
    fields = (
        ",".join(sorted(str(key) for key in message.keys()))
        if isinstance(message, Mapping)
        else "none"
    )
    raise ValueError(
        "Chat Completions response content must contain text; "
        f"finish_reason={finish_reason}, message_fields={fields}"
    )


def _safe_shape(value: Any) -> str:
    if isinstance(value, Mapping):
        return "{" + ",".join(sorted(str(key) for key in value.keys())) + "}"
    return type(value).__name__
