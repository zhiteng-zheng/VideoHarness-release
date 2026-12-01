from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Any, Mapping, Protocol, runtime_checkable

from jsonschema import Draft202012Validator

from auto_video.model_inference import OpenAICompatibleStructuredBackend
from auto_video.model_inference.batch_cache import (
    CanonicalBatchCache,
    canonical_sha256,
    structured_backend_cache_identity,
)


EDITING_AGENT_SYSTEM_PROMPT = (
    "Make one conservative evidence-backed editing decision for the target clip. "
    "Use exactly this mutation-field contract: replace requires a listed candidate_asset "
    "and target_duration=null; extend requires candidate_asset equal to the current clip "
    "asset_id and target_duration=null; shorten requires candidate_asset=null and a positive "
    "target_duration shorter than the clip; keep requires both candidate_asset=null and "
    "target_duration=null. When the clip carries an audio_reference, preserve its duration "
    "so narration is not truncated or padded; prefer replace or keep over duration changes. "
    "Do not claim the edit was executed. RepairExecutor and Timeline Validator remain "
    "authoritative."
)

EDITING_AGENT_BATCH_SYSTEM_PROMPT = (
    EDITING_AGENT_SYSTEM_PROMPT
    + " Return exactly one decision for every supplied target_clip, in the "
    "same order. Decisions are independent; never merge clips."
)
EDITING_AGENT_REASONING_CACHE_NAMESPACE = "editing-agent-reasoning-batch-v1"

ACTION_FIELD_CONTRACT = {
    "replace": {"candidate_asset": "one listed candidate asset", "target_duration": None},
    "extend": {"candidate_asset": "current clip asset_id", "target_duration": None},
    "shorten": {
        "candidate_asset": None,
        "target_duration": "positive number shorter than clip.duration",
    },
    "keep": {"candidate_asset": None, "target_duration": None},
}


CLIP_DECISION_SCHEMA: dict[str, Any] = {
    "type": "object",
    "additionalProperties": False,
    "required": [
        "action",
        "candidate_asset",
        "target_duration",
        "reasoning",
        "confidence",
    ],
    "properties": {
        "action": {"type": "string", "enum": ["replace", "extend", "shorten", "keep"]},
        "candidate_asset": {
            "type": ["string", "null"],
            "description": (
                "Non-null only for replace (a listed candidate) or extend "
                "(the current clip asset_id); null for shorten and keep."
            ),
        },
        "target_duration": {
            "type": ["number", "null"],
            "exclusiveMinimum": 0,
            "description": (
                "A positive number only for shorten; must be null for replace, extend, and keep."
            ),
        },
        "reasoning": {"type": "string", "minLength": 1},
        "confidence": {"type": "number", "minimum": 0, "maximum": 1},
    },
}


def _batch_decision_schema(count: int) -> dict[str, Any]:
    item = {
        "type": "object",
        "additionalProperties": False,
        "required": ["target_clip", *CLIP_DECISION_SCHEMA["required"]],
        "properties": {
            "target_clip": {"type": "string", "minLength": 1},
            **CLIP_DECISION_SCHEMA["properties"],
        },
    }
    return {
        "type": "object",
        "additionalProperties": False,
        "required": ["decisions"],
        "properties": {
            "decisions": {
                "type": "array",
                "minItems": count,
                "maxItems": count,
                "items": item,
            }
        },
    }


@runtime_checkable
class ClipReasoningBackend(Protocol):
    name: str
    model_name: str

    def decide(self, payload: Mapping[str, Any]) -> dict[str, Any]:
        ...


class OpenAICompatibleClipReasoningBackend:
    """Production LLM decision backend; feasibility remains with RepairExecutor."""

    prompt_fingerprint = hashlib.sha256(
        EDITING_AGENT_SYSTEM_PROMPT.encode("utf-8")
    ).hexdigest()

    def __init__(
        self,
        backend: OpenAICompatibleStructuredBackend,
        *,
        user_instruction: str,
        cache_dir: Path | str | None = None,
    ) -> None:
        self.backend = backend
        self.model_name = backend.model_name
        self.name = f"openai-compatible-editing-agent-reasoning:{backend.model_name}"
        self.user_instruction = user_instruction.strip()
        if not self.user_instruction:
            raise ValueError("editing agent reasoning requires the user instruction")
        self._batch_cache = (
            CanonicalBatchCache(
                cache_dir,
                namespace=EDITING_AGENT_REASONING_CACHE_NAMESPACE,
            )
            if cache_dir is not None
            else None
        )

    @property
    def audit_records(self) -> list[dict[str, Any]]:
        return self.backend.audit_records

    @property
    def cache_audit_records(self) -> list[dict[str, Any]]:
        return list(self._batch_cache.audit_records) if self._batch_cache else []

    def decide(self, payload: Mapping[str, Any]) -> dict[str, Any]:
        return self.backend.infer_json(
            task="editing_agent_clip_decision",
            system_prompt=EDITING_AGENT_SYSTEM_PROMPT,
            user_payload={
                "user_instruction": self.user_instruction,
                "action_field_contract": ACTION_FIELD_CONTRACT,
                **dict(payload),
            },
            response_schema=CLIP_DECISION_SCHEMA,
        )

    def decide_batch(
        self,
        payloads: list[Mapping[str, Any]],
        *,
        batch_size: int = 12,
    ) -> list[dict[str, Any]]:
        if batch_size <= 0 or not payloads:
            raise ValueError("editing agent batch requires positive size and payloads")
        output: list[dict[str, Any]] = []
        for offset in range(0, len(payloads), batch_size):
            batch = payloads[offset : offset + batch_size]
            target_ids = [str(row.get("target_clip") or "") for row in batch]
            if not all(target_ids) or len(target_ids) != len(set(target_ids)):
                raise ValueError("editing agent batch target clip IDs are invalid")
            payload = {
                "user_instruction": self.user_instruction,
                "action_field_contract": ACTION_FIELD_CONTRACT,
                "target_clip_order": target_ids,
                "clips": [dict(row) for row in batch],
            }
            schema = _batch_decision_schema(len(batch))

            def compute() -> dict[str, Any]:
                return self.backend.infer_json(
                    task="editing_agent_clip_decision_batch",
                    system_prompt=EDITING_AGENT_BATCH_SYSTEM_PROMPT,
                    user_payload=payload,
                    response_schema=schema,
                )

            def validate(parsed: Mapping[str, Any]) -> None:
                Draft202012Validator(schema).validate(parsed)
                rows = parsed.get("decisions")
                observed = [
                    str(row.get("target_clip") or "")
                    for row in rows
                    if isinstance(row, Mapping)
                ] if isinstance(rows, list) else []
                if observed != target_ids:
                    raise ValueError(
                        "editing agent batch response clip identity/order mismatch"
                    )

            if self._batch_cache is None:
                parsed = compute()
                validate(parsed)
            else:
                parsed = self._batch_cache.load_or_compute(
                    identity={
                        "provider": structured_backend_cache_identity(self.backend),
                        "system_prompt_sha256": hashlib.sha256(
                            EDITING_AGENT_BATCH_SYSTEM_PROMPT.encode("utf-8")
                        ).hexdigest(),
                        "response_schema_sha256": canonical_sha256(schema),
                        "user_instruction_sha256": hashlib.sha256(
                            self.user_instruction.encode("utf-8")
                        ).hexdigest(),
                    },
                    request=payload,
                    compute=compute,
                    validate=validate,
                )
            rows = parsed["decisions"]
            output.extend(dict(row) for row in rows)
        return output
