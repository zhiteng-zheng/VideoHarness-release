from __future__ import annotations

import importlib
import hashlib
import json
import os
import time
from contextlib import nullcontext
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping, Protocol, runtime_checkable

import requests

from auto_video.audio_intelligence.transcript_schema import Transcript
from auto_video.model_inference.model_failover import (
    SharedPhysicalRequestLimiter,
    failover_retry_exhausted,
    routed_model,
    routed_role,
)
from auto_video.model_inference.openai_api import (
    append_user_feedback,
    build_generation_payload,
    clear_request_error,
    endpoint_type,
    generation_endpoint,
    normalize_api_mode,
    requests_session_for_base_url,
    resolve_api_mode,
    response_text,
    validate_generation_backend,
)

from .narrative_schema import (
    NarrativeBeat,
    NarrativeBeatDocument,
    narrative_beats_from_dict,
)


PROMPT_PATH = Path(__file__).with_name("prompts") / "narrative_beat_planner.txt"
SCHEMA_PATH = Path(__file__).with_name("narrative_beats.schema.json")


@runtime_checkable
class NarrativeBeatPlanner(Protocol):
    name: str

    def plan(
        self,
        script: str,
        *,
        transcript_context: Mapping[str, Any] | None = None,
        target_duration_seconds: float | None = None,
        target_duration_tolerance_seconds: float = 0.0,
    ) -> list[NarrativeBeat]:
        ...


@dataclass(frozen=True)
class OpenAICompatiblePlannerConfig:
    base_url: str
    api_key: str
    model: str
    timeout: float = 90.0
    temperature: float = 0.0
    max_retries: int = 2
    api_mode: str = "auto"

    def validate(self) -> None:
        if not self.base_url.strip():
            raise ValueError("planner base_url must not be empty")
        if not self.api_key.strip():
            raise ValueError("planner api_key must not be empty")
        if not self.model.strip():
            raise ValueError("planner model must not be empty")
        if self.timeout <= 0:
            raise ValueError("planner timeout must be positive")
        if self.max_retries <= 0:
            raise ValueError("planner max_retries must be positive")
        normalize_api_mode(self.api_mode)
        validate_generation_backend(base_url=self.base_url, model=self.model)


class OpenAICompatibleNarrativeBeatPlanner:
    name = "openai-compatible-narrative-planner"

    def __init__(
        self,
        config: OpenAICompatiblePlannerConfig,
        *,
        session: requests.Session | Any | None = None,
        prompt: str | None = None,
        user_instruction: str = "",
        request_limiter: SharedPhysicalRequestLimiter | None = None,
    ) -> None:
        config.validate()
        self.config = config
        self.session = (
            session
            if session is not None
            else requests_session_for_base_url(config.base_url)
        )
        self.model_four_attempts = bool(
            getattr(getattr(self.session, "circuit", None), "model_four_attempts", False)
        )
        self.request_limiter = request_limiter
        self.prompt = prompt or PROMPT_PATH.read_text(encoding="utf-8")
        self.user_instruction = user_instruction.strip()
        self.api_mode = resolve_api_mode(
            api_mode=config.api_mode,
            base_url=config.base_url,
            model=config.model,
        )
        self.endpoint = generation_endpoint(config.base_url, self.api_mode)
        self.audit_records: list[dict[str, Any]] = []
        self.initial_validation_feedback = ""
        self.repair_source_response_sha256: str | None = None
        self.repair_max_attempts: int | None = None
        self.request_context_fingerprint: str | None = None

    def configure_targeted_repair(
        self,
        *,
        feedback: str,
        source_response_sha256: str,
        max_attempts: int = 1,
    ) -> None:
        normalized_feedback = feedback.strip()
        normalized_source_hash = source_response_sha256.strip().casefold()
        if not normalized_feedback:
            raise ValueError("targeted narrative repair feedback must not be empty")
        if (
            len(normalized_source_hash) != 64
            or any(character not in "0123456789abcdef" for character in normalized_source_hash)
        ):
            raise ValueError("targeted narrative repair source hash must be SHA-256")
        if max_attempts <= 0:
            raise ValueError("targeted narrative repair max_attempts must be positive")
        context = {
            "mode": "targeted_narrative_domain_repair_v1",
            "feedback_sha256": hashlib.sha256(
                normalized_feedback.encode("utf-8")
            ).hexdigest(),
            "source_response_sha256": normalized_source_hash,
            "max_attempts": int(max_attempts),
        }
        self.initial_validation_feedback = normalized_feedback
        self.repair_source_response_sha256 = normalized_source_hash
        self.repair_max_attempts = int(max_attempts)
        self.request_context_fingerprint = hashlib.sha256(
            json.dumps(
                context,
                ensure_ascii=False,
                sort_keys=True,
                separators=(",", ":"),
            ).encode("utf-8")
        ).hexdigest()

    def plan(
        self,
        script: str,
        *,
        transcript_context: Mapping[str, Any] | None = None,
        target_duration_seconds: float | None = None,
        target_duration_tolerance_seconds: float = 0.0,
    ) -> list[NarrativeBeat]:
        script = script.strip()
        if not script:
            raise ValueError("script must not be empty")
        duration_constraint = _duration_constraint(
            target_duration_seconds,
            target_duration_tolerance_seconds,
        )
        chat_payload = {
            "model": self.config.model,
            "temperature": self.config.temperature,
            "messages": [
                {"role": "system", "content": self.prompt},
                {
                    "role": "user",
                    "content": json.dumps(
                        {
                            "editing_goal": self.user_instruction,
                            "source_script": script,
                            "timestamped_transcript": (
                                dict(transcript_context)
                                if transcript_context is not None
                                else None
                            ),
                            "duration_constraint": duration_constraint,
                        },
                        ensure_ascii=False,
                    ),
                },
            ],
            "response_format": {
                "type": "json_schema",
                "json_schema": {
                    "name": "narrative_beats",
                    "strict": True,
                    "schema": planner_response_json_schema(),
                },
            },
        }
        payload = build_generation_payload(
            chat_payload,
            api_mode=self.api_mode,
            base_url=self.config.base_url,
        )
        if self.initial_validation_feedback:
            payload = dict(payload)
            append_user_feedback(
                payload,
                api_mode=self.api_mode,
                text=self.initial_validation_feedback,
                chat_content_blocks=False,
            )
        script_sha256 = hashlib.sha256(script.encode("utf-8")).hexdigest()
        max_attempts = (
            1 if self.model_four_attempts
            else self.repair_max_attempts or self.config.max_retries
        )
        def validate_model_response(raw_response: Any) -> None:
            raw = raw_response.json()
            beats = narrative_beats_from_dict(
                json.loads(response_text(raw, api_mode=self.api_mode))
            )
            _validate_script_grounding(script, beats)
            if duration_constraint is not None:
                if transcript_context is None:
                    raise ValueError(
                        "target duration validation requires timestamped_transcript"
                    )
                _validate_selected_duration(
                    _selected_audio_duration(transcript_context, beats),
                    duration_constraint,
                )

        for attempt in range(1, max_attempts + 1):
            started_at = datetime.now(timezone.utc).isoformat()
            try:
                request_options: dict[str, Any] = {
                    "headers": {
                        "Authorization": f"Bearer {self.config.api_key}",
                        "Content-Type": "application/json",
                    },
                    "json": payload,
                    "timeout": self.config.timeout,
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
                        "narrative_beat_planning"
                    )
                    if self.model_four_attempts:
                        request_options["_auto_video_response_validator"] = (
                            validate_model_response
                        )
                slot = (
                    nullcontext()
                    if limiter_supported or self.request_limiter is None
                    else self.request_limiter.slot()
                )
                with slot:
                    response = self.session.post(self.endpoint, **request_options)
                request_model = routed_model(response, self.config.model)
                model_route = routed_role(response)
            except (requests.Timeout, requests.ConnectionError) as exc:
                request_model = routed_model(exc, self.config.model)
                model_route = routed_role(exc)
                provider_retry_exhausted = failover_retry_exhausted(exc)
                retry = attempt < max_attempts and not provider_retry_exhausted
                retry_delay = min(5.0 * (2 ** (attempt - 1)), 30.0) if retry else None
                self.audit_records.append(
                    {
                        "task": "narrative_beat_planning",
                        "backend": self.name,
                        "model": request_model,
                        "model_route": model_route,
                        "api_mode": self.api_mode,
                        "endpoint_type": endpoint_type(self.api_mode),
                        "started_at": started_at,
                        "finished_at": datetime.now(timezone.utc).isoformat(),
                        "script_sha256": script_sha256,
                        "response_sha256": hashlib.sha256(b"").hexdigest(),
                        "usage": {},
                        "attempt": attempt,
                        "retry": retry,
                        "retry_delay_seconds": retry_delay,
                        "billing_uncertain": True,
                        "provider_retry_exhausted": provider_retry_exhausted,
                        "success": False,
                        "error": (
                            f"{type(exc).__name__}: transient provider transport failure"
                        ),
                    }
                )
                if retry:
                    time.sleep(retry_delay or 0.0)
                    continue
                raise clear_request_error(
                    api_mode=self.api_mode,
                    model=request_model,
                    endpoint=self.endpoint,
                    error=exc,
                ) from exc
            raw_response: Any = None
            try:
                response.raise_for_status()
                raw_response = response.json()
                content = response_text(raw_response, api_mode=self.api_mode)
                data = json.loads(content)
                beats = narrative_beats_from_dict(data)
                _validate_script_grounding(script, beats)
                selected_audio_duration = None
                if duration_constraint is not None:
                    if transcript_context is None:
                        raise ValueError(
                            "target duration validation requires timestamped_transcript"
                        )
                    selected_audio_duration = _selected_audio_duration(
                        transcript_context,
                        beats,
                    )
                    _validate_selected_duration(
                        selected_audio_duration,
                        duration_constraint,
                    )
            except (requests.HTTPError, TypeError, ValueError, KeyError) as exc:
                status = getattr(response, "status_code", None)
                semantic_failure = not isinstance(exc, requests.HTTPError)
                provider_retry_exhausted = failover_retry_exhausted(response)
                retry = attempt < max_attempts and (
                    semantic_failure
                    or (
                        not provider_retry_exhausted
                        and (
                            status == 429
                            or (status is not None and status >= 500)
                        )
                    )
                )
                response_sha256 = _planner_response_sha256(response, raw_response)
                audit = {
                        "task": "narrative_beat_planning",
                        "backend": self.name,
                        "model": request_model,
                        "model_route": model_route,
                        "api_mode": self.api_mode,
                        "endpoint_type": endpoint_type(self.api_mode),
                        "started_at": started_at,
                        "finished_at": datetime.now(timezone.utc).isoformat(),
                        "script_sha256": script_sha256,
                        "response_sha256": response_sha256,
                        "usage": dict(raw_response.get("usage") or {})
                        if isinstance(raw_response, dict)
                        else {},
                        "attempt": attempt,
                        "retry": retry,
                        "success": False,
                        "http_status": status,
                        "error": f"{type(exc).__name__}: {exc}",
                        "failure_kind": (
                            "semantic_validation" if semantic_failure else "http_response"
                        ),
                        "provider_retry_exhausted": provider_retry_exhausted,
                        "selected_audio_duration_seconds": (
                            exc.actual_duration
                            if isinstance(exc, NarrativeTargetDurationError)
                            else None
                        ),
                        "request_context_fingerprint": self.request_context_fingerprint,
                        "repair_source_response_sha256": (
                            self.repair_source_response_sha256
                        ),
                    }
                self.audit_records.append(audit)
                if retry:
                    if semantic_failure:
                        if isinstance(exc, NarrativeTargetDurationError):
                            feedback = (
                                "The previous JSON selected "
                                f"{exc.actual_duration:.3f} seconds of timestamped source audio, "
                                "which violates the hard duration constraint. Regenerate the "
                                "entire JSON document using fewer or more verbatim excerpts as "
                                f"needed. The total selected spoken duration must be between "
                                f"{exc.minimum_duration:.3f} and {exc.maximum_duration:.3f} "
                                f"seconds, targeting {exc.target_duration:.3f} seconds. Preserve "
                                "chronological order, complete phrases, and the key events."
                            )
                        else:
                            feedback = (
                                "The previous JSON failed local grounding validation. "
                                f"Validation error: {type(exc).__name__}: {exc}. "
                                "Regenerate the entire JSON document. In every beat, each "
                                "people/location/event entity, non-unknown time_period, and "
                                "required_entity must be a case-insensitive exact substring "
                                "of that same beat's verbatim text. Do not use aliases, full "
                                "names, expansions, translations, or inferred facts."
                                " Use one of the eight current beat types and include a compatible "
                                "visual_support_requirement for every beat. Concrete facts/actions "
                                "require direct evidence; testimony prefers speaker attribution; "
                                "abstract evaluation may use contextual support; transitions may "
                                "use a neutral bridge."
                            )
                        payload = dict(payload)
                        append_user_feedback(
                            payload,
                            api_mode=self.api_mode,
                            text=feedback,
                            chat_content_blocks=False,
                        )
                    else:
                        time.sleep(min(5.0 * (2 ** (attempt - 1)), 30.0))
                    continue
                if not semantic_failure:
                    raise clear_request_error(
                        api_mode=self.api_mode,
                        model=request_model,
                        endpoint=self.endpoint,
                        error=exc,
                        status_code=status,
                    ) from exc
                raise
            self.audit_records.append(
                {
                    "task": "narrative_beat_planning",
                    "backend": self.name,
                    "model": request_model,
                    "model_route": model_route,
                    "api_mode": self.api_mode,
                    "endpoint_type": endpoint_type(self.api_mode),
                    "started_at": started_at,
                    "finished_at": datetime.now(timezone.utc).isoformat(),
                    "script_sha256": script_sha256,
                    "user_instruction_sha256": (
                        hashlib.sha256(self.user_instruction.encode("utf-8")).hexdigest()
                        if self.user_instruction
                        else None
                    ),
                    "response_sha256": _planner_response_sha256(
                        response, raw_response
                    ),
                    "usage": dict(raw_response.get("usage") or {})
                    if isinstance(raw_response, dict)
                    else {},
                    "beat_count": len(beats),
                    "timestamped_transcript_used": transcript_context is not None,
                    "selected_audio_duration_seconds": selected_audio_duration,
                    "duration_constraint": duration_constraint,
                    "attempt": attempt,
                    "success": True,
                    "request_context_fingerprint": self.request_context_fingerprint,
                    "repair_source_response_sha256": (
                        self.repair_source_response_sha256
                    ),
                }
            )
            return beats
        raise RuntimeError("narrative planner request failed after retries")

    def plan_transcript(
        self,
        transcript: Mapping[str, Any] | Transcript,
        *,
        target_duration_seconds: float | None = None,
        target_duration_tolerance_seconds: float = 0.0,
    ) -> list[NarrativeBeat]:
        document = (
            transcript if isinstance(transcript, Transcript) else Transcript.from_dict(transcript)
        )
        script = "\n".join(segment.text for segment in document.segments)
        return self.plan(
            script,
            transcript_context={
                "transcript_id": document.transcript_id,
                "source_duration_seconds": document.segments[-1].end,
                # Stable Narrative Planner prompt projection: source identity remains
                # on the Transcript artifact until a later downstream phase adopts it.
                "segments": [
                    _planner_transcript_segment(document, index)
                    for index in range(len(document.segments))
                ],
            },
            target_duration_seconds=target_duration_seconds,
            target_duration_tolerance_seconds=target_duration_tolerance_seconds,
        )


def _planner_transcript_segment(document: Transcript, index: int) -> dict[str, Any]:
    row = document.segments[index].to_dict(
        allow_legacy_unresolved=document.source_id is None
    )
    row.pop("source_id", None)
    return row


def planner_response_json_schema() -> dict[str, Any]:
    schema = json.loads(SCHEMA_PATH.read_text(encoding="utf-8"))
    return {
        "type": "object",
        "required": ["beats"],
        "properties": {
            "beats": {
                "type": "array",
                "minItems": 1,
                "items": {"$ref": "#/$defs/beat"},
            }
        },
        "additionalProperties": False,
        "$defs": schema["$defs"],
    }


def plan_narrative_document(
    script: str, planner: NarrativeBeatPlanner
) -> NarrativeBeatDocument:
    script = script.strip()
    beats = planner.plan(script)
    planner_metadata: dict[str, Any] = {"name": planner.name}
    config = getattr(planner, "config", None)
    if config is not None:
        planner_metadata.update(
            {
                "backend": type(planner).__name__,
                "model": str(getattr(config, "model", "")),
                "api_mode": str(getattr(planner, "api_mode", "chat_completions")),
                "endpoint_type": endpoint_type(
                    str(getattr(planner, "api_mode", "chat_completions"))
                ),
                "request_count": len(getattr(planner, "audit_records", [])),
            }
        )
    document = NarrativeBeatDocument(
        source_script=script,
        planner=planner_metadata,
        beats=tuple(beats),
    )
    document.validate()
    return document


def plan_narrative_transcript_document(
    transcript: Mapping[str, Any] | Transcript,
    planner: OpenAICompatibleNarrativeBeatPlanner,
    *,
    target_duration_seconds: float | None = None,
    target_duration_tolerance_seconds: float = 0.0,
) -> NarrativeBeatDocument:
    document = (
        transcript if isinstance(transcript, Transcript) else Transcript.from_dict(transcript)
    )
    script = "\n".join(segment.text for segment in document.segments)
    beats = planner.plan_transcript(
        document,
        target_duration_seconds=target_duration_seconds,
        target_duration_tolerance_seconds=target_duration_tolerance_seconds,
    )
    successful_audit = next(
        (row for row in reversed(planner.audit_records) if row.get("success")),
        {},
    )
    result = NarrativeBeatDocument(
        source_script=script,
        planner={
            "name": planner.name,
            "backend": type(planner).__name__,
            "model": planner.config.model,
            "api_mode": planner.api_mode,
            "endpoint_type": endpoint_type(planner.api_mode),
            "request_count": len(planner.audit_records),
            "timestamped_transcript_used": True,
            "target_duration_seconds": target_duration_seconds,
            "target_duration_tolerance_seconds": target_duration_tolerance_seconds,
            "selected_audio_duration_seconds": successful_audit.get(
                "selected_audio_duration_seconds"
            ),
        },
        beats=tuple(beats),
    )
    result.validate()
    return result


def load_narrative_planner(spec: str) -> NarrativeBeatPlanner:
    if ":" not in spec:
        raise ValueError("custom narrative planner must use module:factory")
    module_name, factory_name = spec.split(":", 1)
    planner = getattr(importlib.import_module(module_name), factory_name)()
    if not str(getattr(planner, "name", "")).strip():
        raise TypeError("narrative planner requires name")
    if not callable(getattr(planner, "plan", None)):
        raise TypeError("narrative planner requires plan(script)")
    return planner


def create_openai_compatible_planner(
    *,
    base_url: str | None = None,
    api_key: str | None = None,
    model: str | None = None,
    timeout: float = 90.0,
) -> OpenAICompatibleNarrativeBeatPlanner:
    return OpenAICompatibleNarrativeBeatPlanner(
        OpenAICompatiblePlannerConfig(
            base_url=base_url or os.environ.get("PLANNER_BASE_URL", ""),
            api_key=api_key or os.environ.get("PLANNER_API_KEY", ""),
            model=model or os.environ.get("PLANNER_MODEL", ""),
            timeout=timeout,
            api_mode=os.environ.get("PLANNER_API_MODE", "auto"),
        )
    )


def load_narrative_document(path: Path) -> NarrativeBeatDocument:
    path = path.expanduser().resolve()
    if not path.is_file():
        raise FileNotFoundError(path)
    return NarrativeBeatDocument.from_dict(
        json.loads(path.read_text(encoding="utf-8"))
    )


def write_narrative_document(path: Path, document: NarrativeBeatDocument) -> Path:
    path = path.expanduser().resolve()
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(document.to_dict(), ensure_ascii=False, indent=2),
        encoding="utf-8",
        newline="\n",
    )
    os.replace(temporary, path)
    return path


def _validate_script_grounding(script: str, beats: list[NarrativeBeat]) -> None:
    for beat in beats:
        if beat.text not in script:
            raise ValueError(
                f"planner beat {beat.beat_id} text is not a verbatim script excerpt"
            )
        narrative_facts = (
            *beat.entities.people,
            *beat.entities.locations,
            *beat.entities.events,
        )
        for fact in narrative_facts:
            if fact.casefold() not in beat.text.casefold():
                raise ValueError(
                    f"narrative fact {fact!r} is not grounded in beat {beat.beat_id}"
                )
        if (
            beat.time_period.casefold() not in {"", "unknown", "unspecified"}
            and beat.time_period.casefold() not in beat.text.casefold()
        ):
            raise ValueError(
                f"time period {beat.time_period!r} is not grounded in beat {beat.beat_id}"
            )
        for entity in beat.visual_requirements.required_entities:
            if entity.casefold() not in beat.text.casefold():
                raise ValueError(
                    f"required entity {entity!r} is not grounded in beat {beat.beat_id}"
                )


class NarrativeTargetDurationError(ValueError):
    def __init__(
        self,
        actual_duration: float,
        target_duration: float,
        minimum_duration: float,
        maximum_duration: float,
    ) -> None:
        self.actual_duration = actual_duration
        self.target_duration = target_duration
        self.minimum_duration = minimum_duration
        self.maximum_duration = maximum_duration
        super().__init__(
            f"selected audio duration {actual_duration:.3f}s is outside hard range "
            f"[{minimum_duration:.3f}, {maximum_duration:.3f}]s"
        )


def _duration_constraint(
    target_duration_seconds: float | None,
    tolerance_seconds: float,
) -> dict[str, float] | None:
    if target_duration_seconds is None:
        return None
    target = float(target_duration_seconds)
    tolerance = float(tolerance_seconds)
    if target <= 0:
        raise ValueError("target_duration_seconds must be positive")
    if tolerance < 0:
        raise ValueError("target_duration_tolerance_seconds must not be negative")
    return {
        "target_seconds": target,
        "minimum_seconds": max(0.001, target - tolerance),
        "maximum_seconds": target + tolerance,
    }


def _selected_audio_duration(
    transcript_context: Mapping[str, Any],
    beats: list[NarrativeBeat],
) -> float:
    raw_segments = transcript_context.get("segments")
    if not isinstance(raw_segments, list) or not raw_segments:
        raise ValueError("timestamped_transcript requires non-empty segments")
    pieces: list[str] = []
    spans: list[dict[str, Any]] = []
    cursor = 0
    for index, raw in enumerate(raw_segments):
        if not isinstance(raw, Mapping):
            raise ValueError("timestamped_transcript segment must be an object")
        text = str(raw.get("text") or "")
        start = float(raw.get("start"))
        end = float(raw.get("end"))
        if not text or start < 0 or end <= start:
            raise ValueError("timestamped_transcript segment has invalid text or timing")
        if index:
            pieces.append("\n")
            cursor += 1
        char_start = cursor
        pieces.append(text)
        cursor += len(text)
        spans.append(
            {
                "char_start": char_start,
                "char_end": cursor,
                "time_start": start,
                "time_end": end,
            }
        )
    joined = "".join(pieces)
    search_cursor = 0
    total = 0.0
    for beat in beats:
        start_index = joined.find(beat.text, search_cursor)
        if start_index < 0:
            start_index = joined.find(beat.text)
        if start_index < 0:
            raise ValueError(f"narrative beat {beat.beat_id} is absent from Transcript")
        end_index = start_index + len(beat.text)
        overlapping = [
            span
            for span in spans
            if start_index < int(span["char_end"])
            and end_index > int(span["char_start"])
        ]
        if len(overlapping) != 1:
            raise ValueError(
                f"narrative beat {beat.beat_id} must come from exactly one Transcript segment"
            )
        span = overlapping[0]
        span_chars = int(span["char_end"]) - int(span["char_start"])
        span_seconds = float(span["time_end"]) - float(span["time_start"])
        total += (len(beat.text) / max(1, span_chars)) * span_seconds
        search_cursor = end_index
    return round(total, 6)


def _validate_selected_duration(
    actual_duration: float,
    constraint: Mapping[str, float],
) -> None:
    target = float(constraint["target_seconds"])
    minimum = float(constraint["minimum_seconds"])
    maximum = float(constraint["maximum_seconds"])
    if actual_duration < minimum - 1e-6 or actual_duration > maximum + 1e-6:
        raise NarrativeTargetDurationError(actual_duration, target, minimum, maximum)


def _planner_response_sha256(response: Any, raw_response: Any) -> str:
    content = getattr(response, "content", b"")
    if isinstance(content, str):
        content = content.encode("utf-8", errors="replace")
    if not content and raw_response is not None:
        content = json.dumps(
            raw_response, ensure_ascii=False, sort_keys=True
        ).encode("utf-8")
    if not isinstance(content, bytes):
        content = str(content).encode("utf-8", errors="replace")
    return hashlib.sha256(content).hexdigest()
