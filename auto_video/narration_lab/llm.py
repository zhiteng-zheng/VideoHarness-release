from __future__ import annotations

import copy
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping, Protocol

from auto_video.model_inference.openai_compatible import (
    OpenAICompatibleInferenceConfig,
    OpenAICompatibleStructuredBackend,
)


TEXT_RESPONSE_SCHEMA: dict[str, Any] = {
    "type": "object",
    "additionalProperties": False,
    "properties": {
        "text": {"type": "string", "minLength": 1},
        "changes": {
            "type": "array",
            "items": {
                "type": "object",
                "additionalProperties": False,
                "properties": {
                    "before": {"type": "string"},
                    "after": {"type": "string"},
                    "reason": {"type": "string"},
                },
                "required": ["before", "after", "reason"],
            },
        },
    },
    "required": ["text", "changes"],
}


FACTUALITY_RESPONSE_SCHEMA: dict[str, Any] = {
    "type": "object",
    "additionalProperties": False,
    "properties": {
        "variants": {
            "type": "array",
            "items": {
                "type": "object",
                "additionalProperties": False,
                "properties": {
                    "variant_id": {"type": "string", "enum": ["A", "B", "C"]},
                    "claims": {
                        "type": "array",
                        "items": {
                            "type": "object",
                            "additionalProperties": False,
                            "properties": {
                                "claim": {"type": "string"},
                                "status": {
                                    "type": "string",
                                    "enum": ["supported", "unsupported", "uncertain"],
                                },
                                "evidence_refs": {
                                    "type": "array",
                                    "items": {"type": "string"},
                                },
                                "reason": {"type": "string"},
                            },
                            "required": ["claim", "status", "evidence_refs", "reason"],
                        },
                    },
                },
                "required": ["variant_id", "claims"],
            },
        }
    },
    "required": ["variants"],
}


GENERALIZATION_FACTUALITY_SCHEMA: dict[str, Any] = {
    "type": "object",
    "additionalProperties": False,
    "properties": {
        "claims": {
            "type": "array",
            "items": {
                "type": "object",
                "additionalProperties": False,
                "properties": {
                    "claim": {"type": "string"},
                    "status": {
                        "type": "string",
                        "enum": ["supported", "unsupported", "uncertain"],
                    },
                    "evidence_refs": {"type": "array", "items": {"type": "string"}},
                    "reason": {"type": "string"},
                },
                "required": ["claim", "status", "evidence_refs", "reason"],
            },
        },
        "fact_coverage": {
            "type": "array",
            "items": {
                "type": "object",
                "additionalProperties": False,
                "properties": {
                    "fact_id": {"type": "string"},
                    "status": {
                        "type": "string",
                        "enum": ["preserved", "omitted", "uncertain"],
                    },
                    "evidence_refs": {"type": "array", "items": {"type": "string"}},
                    "reason": {"type": "string"},
                },
                "required": ["fact_id", "status", "evidence_refs", "reason"],
            },
        },
    },
    "required": ["claims", "fact_coverage"],
}


class StructuredGenerator(Protocol):
    model: str
    temperature: float
    calls: list[dict[str, Any]]

    def generate(
        self,
        *,
        task: str,
        system_prompt: str,
        user_payload: Mapping[str, Any],
        response_schema: Mapping[str, Any],
    ) -> dict[str, Any]: ...


@dataclass(frozen=True)
class CLIProxyConnection:
    base_url: str
    api_key: str
    config_path: Path


def load_cliproxy_connection(config_path: Path) -> CLIProxyConnection:
    import yaml

    resolved = config_path.expanduser().resolve()
    if not resolved.is_file():
        raise FileNotFoundError(f"CLIProxy configuration does not exist: {resolved}")
    payload = yaml.safe_load(resolved.read_text(encoding="utf-8"))
    if not isinstance(payload, Mapping):
        raise ValueError("CLIProxy configuration must contain an object")
    host = str(payload.get("host") or "").strip().casefold()
    if host not in {"", "127.0.0.1", "localhost", "::1"}:
        raise ValueError("Narration Lab only accepts a loopback CLIProxy host")
    port = payload.get("port")
    if not isinstance(port, int) or isinstance(port, bool) or not 1 <= port <= 65535:
        raise ValueError("CLIProxy configuration requires a valid port")
    keys = payload.get("api-keys")
    if (
        not isinstance(keys, list)
        or len(keys) != 1
        or not isinstance(keys[0], str)
        or not keys[0].strip()
    ):
        raise ValueError("CLIProxy configuration requires one unambiguous inbound API key")
    tls = payload.get("tls")
    scheme = "https" if isinstance(tls, Mapping) and tls.get("enable") is True else "http"
    return CLIProxyConnection(
        base_url=f"{scheme}://127.0.0.1:{port}/v1",
        api_key=keys[0].strip(),
        config_path=resolved,
    )


class RecordedLLMGenerator:
    def __init__(
        self,
        *,
        connection: CLIProxyConnection,
        model: str,
        temperature: float,
        timeout_seconds: float = 180.0,
    ) -> None:
        self.model = model.strip()
        self.temperature = float(temperature)
        self.connection = connection
        self.backend = OpenAICompatibleStructuredBackend(
            OpenAICompatibleInferenceConfig(
                base_url=connection.base_url,
                api_key=connection.api_key,
                model=self.model,
                timeout_seconds=float(timeout_seconds),
                max_tokens=8000,
                temperature=self.temperature,
                max_retries=1,
                api_mode="responses",
            )
        )
        self.calls: list[dict[str, Any]] = []

    def generate(
        self,
        *,
        task: str,
        system_prompt: str,
        user_payload: Mapping[str, Any],
        response_schema: Mapping[str, Any],
    ) -> dict[str, Any]:
        record: dict[str, Any] = {
            "call_index": len(self.calls) + 1,
            "task": task,
            "model": self.model,
            "temperature": self.temperature,
            "system_prompt": system_prompt,
            "user_payload": copy.deepcopy(dict(user_payload)),
            "response_schema": copy.deepcopy(dict(response_schema)),
            "provider": "cliproxy_openai_compatible",
            "endpoint": self.connection.base_url,
            "config_path": str(self.connection.config_path),
        }
        self.calls.append(record)
        try:
            with self.backend.capture_audit_records() as audits:
                response = self.backend.infer_json(
                    task=task,
                    system_prompt=system_prompt,
                    user_payload=user_payload,
                    response_schema=response_schema,
                )
            record["status"] = "success"
            record["response"] = copy.deepcopy(response)
            record["transport_audit"] = copy.deepcopy(audits)
            return dict(response)
        except Exception as exc:
            record["status"] = "failed"
            record["error_type"] = type(exc).__name__
            record["error"] = str(exc)
            raise


class FixtureGenerator:
    """Deterministic test generator keyed by task name."""

    def __init__(self, responses: Mapping[str, Mapping[str, Any]]) -> None:
        self.model = "fixture-model"
        self.temperature = 0.0
        self.responses = {key: copy.deepcopy(dict(value)) for key, value in responses.items()}
        self.calls: list[dict[str, Any]] = []

    def generate(
        self,
        *,
        task: str,
        system_prompt: str,
        user_payload: Mapping[str, Any],
        response_schema: Mapping[str, Any],
    ) -> dict[str, Any]:
        if task not in self.responses:
            raise KeyError(f"fixture response not available for {task}")
        response = copy.deepcopy(self.responses[task])
        self.calls.append(
            {
                "call_index": len(self.calls) + 1,
                "task": task,
                "model": self.model,
                "temperature": self.temperature,
                "system_prompt": system_prompt,
                "user_payload": copy.deepcopy(dict(user_payload)),
                "response_schema": copy.deepcopy(dict(response_schema)),
                "provider": "deterministic_fixture",
                "status": "success",
                "response": copy.deepcopy(response),
            }
        )
        return response


def redacted_calls(calls: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Round-trip JSON to prevent adapter-specific objects entering artifacts."""

    return json.loads(json.dumps(calls, ensure_ascii=False, default=str))
