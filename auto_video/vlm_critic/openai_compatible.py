from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Any, Mapping

from jsonschema import Draft202012Validator

from auto_video.model_inference import OpenAICompatibleStructuredBackend
from auto_video.model_inference.media_prefetch import MediaPrefetchError
from auto_video.model_inference.openai_api import is_tailscale_relay_base_url
from auto_video.model_inference.batch_cache import (
    CanonicalBatchCache,
    canonical_sha256,
    structured_backend_cache_identity,
)

from .interface import GroundingResult, VLMCritic


GROUNDING_SCHEMA: dict[str, Any] = {
    "type": "object",
    "additionalProperties": False,
    "required": ["grounding_score", "explanation"],
    "properties": {
        "grounding_score": {"type": "number", "minimum": 0, "maximum": 1},
        "explanation": {"type": "string", "minLength": 1},
    },
}

GROUNDING_BATCH_CACHE_NAMESPACE = "editing-agent-vlm-grounding-batch-v1"
GROUNDING_BATCH_SYSTEM_PROMPT = (
    "Evaluate each supplied image independently and only from visible pixels. "
    "Do not infer identity, place, date, or event from requirement text. Return "
    "exactly one result per request_id in the supplied order."
)


class OpenAICompatibleVLMCritic(VLMCritic):
    """Read-only production VLM grounding check for an actual image and requirement."""

    def __init__(
        self,
        backend: OpenAICompatibleStructuredBackend,
        *,
        cache_dir: Path | str | None = None,
    ) -> None:
        self.backend = backend
        self.name = f"openai-compatible-vlm-critic:{backend.model_name}"
        self._batch_cache = (
            CanonicalBatchCache(
                cache_dir,
                namespace=GROUNDING_BATCH_CACHE_NAMESPACE,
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

    def evaluate(
        self,
        image_or_frame: Path | str,
        text_requirement: str,
    ) -> GroundingResult:
        frame = Path(image_or_frame).expanduser().resolve()
        requirement = text_requirement.strip()
        if not frame.is_file():
            raise FileNotFoundError(frame)
        if not requirement:
            raise ValueError("VLM grounding requirement must not be empty")
        try:
            parsed = self.backend.infer_json(
                task="vlm_grounding",
                system_prompt=(
                    "Evaluate only what is visibly supported by the supplied image. "
                    "Do not infer identity, place, date, or event from the requirement text. "
                    "Return a calibrated 0-1 grounding score and a concise visual explanation."
                ),
                user_payload={"text_requirement": requirement},
                response_schema=GROUNDING_SCHEMA,
                images=(("candidate frame", frame),),
            )
        except MediaPrefetchError as exc:
            if not exc.failed_labels:
                raise
            return GroundingResult(0.0, "Candidate frame unavailable after Relay prefetch")
        return GroundingResult.from_dict(parsed)

    def evaluate_batch(
        self,
        requests: list[Mapping[str, Any]],
        *,
        batch_size: int = 12,
    ) -> dict[str, GroundingResult]:
        if batch_size <= 0 or not requests:
            raise ValueError("VLM grounding batch requires positive size and requests")
        if is_tailscale_relay_base_url(self.backend.config.base_url):
            batch_size = min(batch_size, 10)
        output: dict[str, GroundingResult] = {}
        for offset in range(0, len(requests), batch_size):
            batch = requests[offset : offset + batch_size]
            request_ids = [str(row.get("request_id") or "") for row in batch]
            if not all(request_ids) or len(request_ids) != len(set(request_ids)):
                raise ValueError("VLM grounding batch request IDs are invalid")
            images = []
            rows = []
            for row in batch:
                request_id = str(row["request_id"])
                frame = Path(str(row.get("image_or_frame") or "")).expanduser().resolve()
                requirement = str(row.get("text_requirement") or "").strip()
                if not frame.is_file() or not requirement:
                    raise ValueError(f"VLM grounding batch input is invalid: {request_id}")
                label = f"request_id={request_id}"
                images.append((label, frame))
                rows.append(
                    {
                        "request_id": request_id,
                        "text_requirement": requirement,
                        "image_label": label,
                    }
                )
            schema = _grounding_batch_schema(len(batch))
            payload = {"request_id_order": request_ids, "requests": rows}

            def compute() -> dict[str, Any]:
                return self.backend.infer_json(
                    task="vlm_grounding_batch",
                    system_prompt=GROUNDING_BATCH_SYSTEM_PROMPT,
                    user_payload=payload,
                    response_schema=schema,
                    images=tuple(images),
                )

            def validate(parsed: Mapping[str, Any]) -> None:
                Draft202012Validator(schema).validate(parsed)
                _validate_grounding_batch(parsed, request_ids)

            try:
                if self._batch_cache is None:
                    parsed = compute()
                    validate(parsed)
                else:
                    parsed = self._batch_cache.load_or_compute(
                        identity={
                            "provider": structured_backend_cache_identity(self.backend),
                            "system_prompt_sha256": hashlib.sha256(
                                GROUNDING_BATCH_SYSTEM_PROMPT.encode("utf-8")
                            ).hexdigest(),
                            "response_schema_sha256": canonical_sha256(schema),
                        },
                        request={
                            "payload": payload,
                            "images": [
                                {
                                    "label": label,
                                    "sha256": _file_sha256(path),
                                }
                                for label, path in images
                            ],
                        },
                        compute=compute,
                        validate=validate,
                    )
            except MediaPrefetchError as exc:
                if not exc.failed_labels:
                    raise
                failed_ids = {
                    label.removeprefix("request_id=")
                    for label in exc.failed_labels
                    if label.startswith("request_id=")
                }
                if not failed_ids or not failed_ids.issubset(request_ids):
                    raise
                for request_id in failed_ids:
                    output[request_id] = GroundingResult(
                        0.0, "Candidate frame unavailable after Relay prefetch"
                    )
                remaining = [
                    row for row in batch
                    if str(row["request_id"]) not in failed_ids
                ]
                if remaining:
                    output.update(self.evaluate_batch(remaining, batch_size=batch_size))
                continue
            results = parsed["results"]
            for row in results:
                request_id = str(row["request_id"])
                output[request_id] = GroundingResult.from_dict(
                    {
                        "grounding_score": row["grounding_score"],
                        "explanation": row["explanation"],
                    }
                )
        return output


def _validate_grounding_batch(
    parsed: Mapping[str, Any], request_ids: list[str]
) -> None:
    results = parsed.get("results")
    observed = [
        str(row.get("request_id") or "")
        for row in results
        if isinstance(row, Mapping)
    ] if isinstance(results, list) else []
    if observed != request_ids:
        raise ValueError("VLM grounding batch response identity/order mismatch")
    for row in results:
        GroundingResult.from_dict(
            {
                "grounding_score": row["grounding_score"],
                "explanation": row["explanation"],
            }
        ).validate()


def _file_sha256(path: Path | str) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _grounding_batch_schema(count: int) -> dict[str, Any]:
    return {
        "type": "object",
        "additionalProperties": False,
        "required": ["results"],
        "properties": {
            "results": {
                "type": "array",
                "minItems": count,
                "maxItems": count,
                "items": {
                    "type": "object",
                    "additionalProperties": False,
                    "required": ["request_id", "grounding_score", "explanation"],
                    "properties": {
                        "request_id": {"type": "string", "minLength": 1},
                        "grounding_score": {
                            "type": "number",
                            "minimum": 0,
                            "maximum": 1,
                        },
                        "explanation": {"type": "string", "minLength": 1},
                    },
                },
            }
        },
    }
