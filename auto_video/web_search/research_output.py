"""Search-internal selection of factual output; no Writer or editing policy."""
from __future__ import annotations

import hashlib
import copy
from dataclasses import is_dataclass, replace
from typing import Any, Mapping, Sequence

import requests
from jsonschema import Draft202012Validator


OUTPUT_SELECTION_VERSION = "topic-preserving-research-output-v1"
OUTPUT_SELECTION_RETRY_POLICY = "astra-twice-then-sol-on-timeout-v1"
OUTPUT_SELECTION_MODELS = ("gpt-6-astra", "gpt-6-astra", "gpt-5.6-sol")
OUTPUT_SELECTION_PROMPT = """Select what this search module exports AFTER its existing
Gen-Searcher research and metadata precheck have finished. You receive verified factual
subjects/claims. Return only the requested selection of their IDs and audit reasons.
Do not write, rewrite or generalize facts, narration, a scene plan, Writer instructions,
sentence templates, an editorial checklist or footage demands. Only choose existing IDs.
Treat user_instruction as the topic/scope authority, not as a demand to include every detail
found in the sources. Prioritize facts necessary to answer it, corrections that prevent a
misleading account, and corroborated mechanisms/relationships that deepen its explanation.
Source richness is not a reason to expand the topic or multiply named subjects/cases.
Prefer a coherent, useful factual account over an inventory of interesting source details.
Select only the specificity that adds material value to THIS brief: incidental people,
addresses, secondary events, equipment/model identifiers, anecdotes and exact numbers can
be omitted when the answer stays accurate and complete without them. Do not turn a source's
author, quoted incidental witness or experimental apparatus into a new research subject.
Keep precise names, dates, figures, cases or studies when the user asks for them, when they
are central to the topic, or when removing them would conceal a correction or change meaning.
Never use rarity, the presence of numbers, or guessed footage difficulty as a blanket filter.
The same topic may have limited footage with or without search; do not erase its core facts
to pretend otherwise. You do not know pixel-verified footage capacity. Do not assert that
every exported claim has a matching video, or choose unrelated facts because videos exist.
Explain with supported factual meaning; do not replace omitted specifics with invented
generalizations, unproved causal links, vague filler or an altered user topic. Preserve
qualifications, uncertainty, attribution and all distinctions needed to avoid misleading
the audience. Preserve EACH supplied subject and select at least one existing claim per
subject. Do not change the user topic, requested count or temporal scope. Retain core facts,
essential corrections and explicit user requirements; remove only genuinely subordinate
details whose absence does not impair the requested answer. Keeping all claims is valid
when all are useful. Source-backed names/numbers must not be stripped merely for rarity.
The consumer sees original selected facts and citations only; audit reasons stay internal.
"""


def output_selection_identity() -> dict[str, str]:
    return {"version": OUTPUT_SELECTION_VERSION,
            "prompt_sha256": hashlib.sha256(OUTPUT_SELECTION_PROMPT.encode()).hexdigest()}


def validate_output_selection_identity(value: Mapping[str, Any]) -> None:
    if dict(value) != output_selection_identity():
        raise ValueError("frozen research output selection policy changed")


def _selection_schema(events: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    event_ids = [event["event_id"] for event in events]
    claim_ids = [claim["claim_id"] for event in events for claim in event["claims"]]
    if not event_ids or len(event_ids) != len(set(event_ids)) or len(claim_ids) != len(set(claim_ids)):
        raise ValueError("research output selection needs unique nonempty subjects/claims")
    return {"type": "object", "additionalProperties": False, "required": ["subjects"],
            "properties": {"subjects": {"type": "array", "minItems": len(events), "maxItems": len(events),
                "items": {"type": "object", "additionalProperties": False,
                    "required": ["event_id", "retained_claim_ids", "reason"], "properties": {
                        "event_id": {"type": "string", "enum": event_ids},
                        "retained_claim_ids": {"type": "array", "minItems": 1, "maxItems": 6,
                                               "items": {"type": "string", "enum": claim_ids}},
                        "reason": {"type": "string", "minLength": 1, "maxLength": 500}}}}}}


def apply_output_selection(events: Sequence[Mapping[str, Any]], decision: Mapping[str, Any]) -> list[dict[str, Any]]:
    """Only project API-chosen original claims; never rewrite or use local topic heuristics."""
    Draft202012Validator(_selection_schema(events)).validate(decision)
    rows = decision["subjects"]
    ids = [row["event_id"] for row in rows]
    if len(ids) != len(set(ids)) or set(ids) != {event["event_id"] for event in events}:
        raise ValueError("research output selection omitted/duplicated a subject")
    by_id = {row["event_id"]: row for row in rows}
    selected = []
    for event in events:
        kept = by_id[event["event_id"]]["retained_claim_ids"]
        allowed = {claim["claim_id"] for claim in event["claims"]}
        if len(kept) != len(set(kept)) or not set(kept).issubset(allowed):
            raise ValueError("research output selection used duplicate or wrong-subject claim IDs")
        row = copy.deepcopy(dict(event))
        row["claims"] = [claim for claim in row["claims"] if claim["claim_id"] in kept]
        selected.append(row)
    return selected


def _selection_call_once(backend: Any, model: str, arguments: Mapping[str, Any]) -> dict[str, Any]:
    """Use the dedicated research backend once; preserve its guards and audit hooks.

    Collection workers have already joined before the tail step. Only this
    sequential selection temporarily changes its backend's model/retry limit;
    finally restores them before any other research operation can run.
    """
    original_config = getattr(backend, "config", None)
    original_model = getattr(backend, "model_name", None)
    if getattr(backend, "model_four_attempts", False):
        raise ValueError("search output selection needs its own bounded model attempts")
    try:
        if original_config is not None:
            if is_dataclass(original_config):
                backend.config = replace(original_config, model=model, max_retries=1)
            else:
                backend.config = copy.copy(original_config)
                backend.config.model = model
                backend.config.max_retries = 1
        backend.model_name = model
        return dict(backend.infer_json(**copy.deepcopy(dict(arguments))))
    finally:
        if original_config is not None:
            backend.config = original_config
        if original_model is not None:
            backend.model_name = original_model
        else:
            del backend.model_name


def _selection_timeout(error: Exception, attempts: Sequence[Mapping[str, Any]]) -> bool:
    # Check exception chains and this call's transport audit. Never let a
    # previous operation's timeout reclassify a current validation failure.
    visited: set[int] = set()
    pending: list[Any] = [error]
    while pending:
        item = pending.pop()
        if id(item) in visited:
            continue
        visited.add(id(item))
        if isinstance(item, (requests.Timeout, TimeoutError)):
            return True
        if isinstance(item, BaseException):
            pending.extend([item.__cause__, item.__context__, *item.args])
    if not attempts:
        return False
    last = attempts[-1]
    if last.get("http_status") in {408, 504}:
        return True
    detail = str(last.get("error") or "")
    return last.get("failure_kind") == "transport" and (
        detail.startswith(("Timeout:", "ReadTimeout:", "ConnectTimeout:"))
        or (detail.startswith("ConnectionError:") and
            ("ReadTimeoutError(" in detail or "Read timed out" in detail)))


def select_output_claims(backend: Any, events: Sequence[Mapping[str, Any]], *, instruction: str,
                         research_scope: str, as_of: str) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    arguments = {"task": "research_output_selection", "system_prompt": OUTPUT_SELECTION_PROMPT,
        "user_payload": {"user_instruction": instruction, "research_scope": research_scope,
                         "as_of": as_of, "verified_subjects": copy.deepcopy(list(events))},
        "response_schema": _selection_schema(events)}
    for index, model in enumerate(OUTPUT_SELECTION_MODELS, 1):
        audit = getattr(backend, "audit_records", [])
        start = len(audit)
        retry = False
        try:
            decision = _selection_call_once(backend, model, arguments)
            return apply_output_selection(events, decision), decision
        except Exception as error:
            retry = index < len(OUTPUT_SELECTION_MODELS) and _selection_timeout(error, audit[start:])
            if not retry:
                raise
        finally:
            for row in audit[start:]:
                row.update(selection_attempt=index, selection_retry=retry,
                           selection_retry_policy=OUTPUT_SELECTION_RETRY_POLICY)
            checkpoint = getattr(backend, "_notify_audit_callbacks", None)
            if audit[start:] and callable(checkpoint):
                checkpoint()
    raise AssertionError("unreachable search output selection attempt")
