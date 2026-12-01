from __future__ import annotations

import copy
from dataclasses import dataclass
from typing import Any, Mapping

from auto_video.language import spoken_unit_definition, spoken_units_per_second
from auto_video.narration_authority.editorial_voice import EDITORIAL_VOICE_PROMPT
from auto_video.narration_authority.authority import (
    build_revision_request,
    split_narration_contract_claims,
    validate_audience_ready,
)

from .analysis import (
    duration_metrics,
    normalize_factuality_report,
    segment_narration,
    text_sha256,
)
from .contracts import STYLE_CARD, contract_for_prompt, stable_fingerprint
from .llm import GENERALIZATION_FACTUALITY_SCHEMA, StructuredGenerator, TEXT_RESPONSE_SCHEMA
from .project import NOT_AVAILABLE


FULL_CONTINUOUS_V1_MODE = "full_continuous_v1"
LEGACY_MODE = "legacy"
NARRATION_AUTHORING_MODES = frozenset({LEGACY_MODE, FULL_CONTINUOUS_V1_MODE})
FULL_CONTINUOUS_V1_VERSION = (
    "full-continuous-v1.7-affirmative-editorial-voice"
)
FULL_CONTINUOUS_V1_PROFILE_VERSION = "spoken_documentary_single_pass_v5"
FULL_CONTINUOUS_V1_AUTHORING_STRATEGY = (
    "brief_only_first_draft_bounded_writer_revision_v1"
)
FULL_CONTINUOUS_V1_MAX_WRITER_ATTEMPTS = 3
GENERIC_ZH_SPOKEN_UNITS_PER_SECOND = 4.2
EDITORIAL_READINESS_POLICY_VERSION = (
    "editorial-point-of-view-v2-grounded-quote-wrappers"
)
_EDITORIAL_EXCERPT_WRAPPERS = (
    ("\u201c", "\u201d"),
    ("\u2018", "\u2019"),
    ("\u300c", "\u300d"),
    ("\u300e", "\u300f"),
    ('"', '"'),
    ("'", "'"),
)


AUTHORING_SYSTEM_PROMPT = """You write audience-ready short-form video narration. Return only
the required JSON. Compose the finished narration directly in the requested language, defaulting
to natural English; do not draft in another language and translate it. Read only the user brief,
target duration, language, and global style boundaries. Decide the opening, structure, selection,
rhythm, and ending yourself, delivering one complete, speakable script in this call. You receive
no chapter outline, sentence-level fact list, narration units, visual beats, shot hints, or critic
feedback. Do not invent that scaffolding or impose symmetrical paragraph templates on each subject.
Let information lead naturally into the next thought. Avoid repetitive stop-by-stop transitions,
paragraph summaries, mechanical parallelism, repeated conclusions, and promotional language.
Stable, widely known background knowledge directly relevant to the topic is allowed, but never
invent numbers, rankings, time-sensitive facts, causal claims, historical details, or absolutes.
Independent assurance handles unsupported claims later; do not narrate verification status.
Return the complete narration as one line with single spaces between natural sections, no leading
or trailing whitespace, and no repeated spaces. Write audit explanations in English."""

AUTHORING_SYSTEM_PROMPT += """
Write with a clear short-form editorial point of view. The voice-over must make a discernible
judgment about what matters, for whom, and why. Do not produce an evenly balanced catalogue where
every subject merely "has its own features". Do not recite defensive scope disclaimers, contract
caveats, evidence status, or selection methodology. A production constraint such as avoiding an
unsupported ranking is a silent boundary, not a sentence to speak, unless the user explicitly asks
for that disclosure. Express the point of view through concrete selection, reasoning, contrast,
and narrative emphasis without inventing rankings or unsupported facts.
Do not narrate the selection process or defend its completeness. Avoid the entire defensive-scope
family: do not say the selected subjects are "not the whole picture", "cannot summarize the whole",
"only a slice/example/entry/angle", or equivalent; do not announce "the following N subjects" as a
programme roadmap. Start the actual story and express the affirmative editorial judgment directly.
Treat accepted_effective_spoken_units as a hard whole-script length range. Finish naturally inside
that range; do not exceed it and do not pad to reach it.
"""

AUTHORING_SYSTEM_PROMPT += EDITORIAL_VOICE_PROMPT

AUTHORING_REVISION_SYSTEM_PROMPT = """You are the Narration Writer for a short-form video.
Write directly in the requested language, defaulting to natural English. Return only the required
JSON. A read-only critic rejected the previous complete draft and
issued a structured NarrationRevisionRequest. You, and only you, may rewrite the narration prose.
Rewrite the entire document as one natural, audience-ready voice-over; do not patch isolated
sentences, expose the review process, or preserve a weak catalogue structure merely because it
appeared in the prior draft. Preserve the user's brief and do not add unstable numbers, rankings,
causal claims, or production/editing meta-language. Make a discernible editorial judgment through
selection, contrast, reasoning, and narrative emphasis. Do not recite defensive scope caveats or
announce a programme roadmap. Keep the whole script inside accepted_effective_spoken_units. The
text must be a single line without leading/trailing whitespace or repeated spaces. This retry has
no Planning prose authority, Content Contract, narrative outline, narration-unit prompt, visual
beat hint, or per-sentence background instruction."""

AUTHORING_REVISION_SYSTEM_PROMPT += EDITORIAL_VOICE_PROMPT

CONTRACT_SYSTEM_PROMPT = """You are the read-only factual contract editor for production
narration. Return only the required JSON. Writer has already completed the narration from the
user brief alone. Extract the Content Contract and existing content order from that brief and
canonical_narration_base for later assurance. Never rewrite, suggest, or complete narration.
Mark facts explicitly supplied by the brief as brief_provided and unsupported author-added facts
as authoring_model_unverified. Appearance in the narration is not verification. Give each required
claim a stable fact_id and preserve evidence_refs. Write generated metadata in English, retaining
verbatim quotations and protected names where required."""
CONTRACT_SYSTEM_PROMPT += """
Classify every required_claim with narration_role. Use spoken_claim only for an audience-facing
fact that belongs in the voiceover. Use production_constraint for language, duration, style,
verification, sourcing, shot, edit, or workflow requirements; those constrain writing but must
not be spoken to the audience. Never place production_constraint IDs in the narrative outline.
Judge the grammatical obligation, not just the named destination: a row that says a chapter should
use candidate visual anchors, distinguish categories, verify details, avoid a portrayal, or use
particular wording is a production_constraint even when it also names real places. Do not combine
an audience fact and a director/writer/evidence instruction into one spoken_claim; emit separate
rows with separate stable fact_ids and roles when both are genuinely needed.
Treat selection-scope caveats, representativeness disclaimers, and instructions not to imply an
unsupported ranking as production_constraint, not spoken_claim, unless the user explicitly asks
for that exact disclaimer to be spoken. Establish a specific editorial thesis, selection principle,
and audience payoff before choosing claims. Reject a neutral catalogue or "everything has merits"
framing; factual restraint must not erase editorial judgment.
"""

FACTUALITY_SYSTEM_PROMPT = """You are a read-only factual reviewer. Return only the required
JSON; never rewrite narration. Check the complete final text against the Content Contract and
verify preservation of every required claim. supported means the contract supports the claim;
unsupported means a new factual assertion outside the contract; uncertain means indeterminate.
Never treat uncertain as supported. fact_coverage must cover every contract fact_id. Write review
explanations in English and copy evidence excerpts verbatim."""

EDITORIAL_READINESS_SYSTEM_PROMPT = """You are a read-only editorial readiness critic for
short-form narration. Return only the required JSON and never rewrite the script. Judge the whole
script, not isolated opinion words. A passing script has a specific core judgment, makes meaningful
choices or contrasts, and gives its intended audience a clear reason to keep watching. Factual
restraint is compatible with a strong point of view. Fail a neutral catalogue that distributes
attention evenly without judgment, an "everything has merits" summary, or defensive prose that
recites scope, representativeness, ranking, evidence, or production caveats to the audience.
Controversy, unsupported rankings, and invented facts are not required for a point of view.
Supporting excerpts must be copied from the narration."""

EDITORIAL_READINESS_SCHEMA: dict[str, Any] = {
    "type": "object",
    "additionalProperties": False,
    "properties": {
        "core_judgment_expressed": {"type": "boolean"},
        "meaningful_selection_or_contrast": {"type": "boolean"},
        "audience_payoff_clear": {"type": "boolean"},
        "neutral_catalogue_detected": {"type": "boolean"},
        "defensive_scope_disclaimer_detected": {"type": "boolean"},
        "supporting_excerpts": {
            "type": "array",
            "minItems": 1,
            "items": {"type": "string", "minLength": 1},
        },
        "reason": {"type": "string", "minLength": 1},
        "gate_passed": {"type": "boolean"},
    },
    "required": [
        "core_judgment_expressed",
        "meaningful_selection_or_contrast",
        "audience_payoff_clear",
        "neutral_catalogue_detected",
        "defensive_scope_disclaimer_detected",
        "supporting_excerpts",
        "reason",
        "gate_passed",
    ],
}


CONTENT_CONTRACT_SCHEMA: dict[str, Any] = {
    "type": "object",
    "additionalProperties": False,
    "properties": {
        "title": {"type": "string"},
        "thesis": {"type": "string"},
        "editorial_point_of_view": {
            "type": "object",
            "additionalProperties": False,
            "properties": {
                "core_judgment": {"type": "string", "minLength": 8},
                "selection_principle": {"type": "string", "minLength": 8},
                "audience_payoff": {"type": "string", "minLength": 8},
                "deliberate_tradeoff": {"type": "string", "minLength": 8},
            },
            "required": [
                "core_judgment",
                "selection_principle",
                "audience_payoff",
                "deliberate_tradeoff",
            ],
        },
        "required_claims": {
            "type": "array",
            "minItems": 1,
            "items": {
                "type": "object",
                "additionalProperties": False,
                "properties": {
                    "fact_id": {"type": "string", "pattern": "^fact_[0-9]{4}$"},
                    "text": {"type": "string", "minLength": 1},
                    "evidence_status": {
                        "type": "string",
                        "enum": ["brief_provided", "authoring_model_unverified"],
                    },
                    "evidence_refs": {
                        "type": "array",
                        "items": {"type": "string", "minLength": 1},
                    },
                    "narration_role": {
                        "type": "string",
                        "enum": ["spoken_claim", "production_constraint"],
                    },
                },
                "required": [
                    "fact_id", "text", "evidence_status", "evidence_refs",
                    "narration_role",
                ],
            },
        },
        "entities": {"type": "array", "items": {"type": "string"}},
        "uncertain_or_forbidden_additions": {
            "type": "array",
            "items": {"type": "string"},
        },
        "outline": {
            "type": "array",
            "minItems": 1,
            "items": {
                "type": "object",
                "additionalProperties": False,
                "properties": {
                    "chapter_id": {"type": "string"},
                    "title": {"type": "string"},
                    "fact_ids": {"type": "array", "items": {"type": "string"}},
                    "continuity_role": {"type": "string"},
                },
                "required": ["chapter_id", "title", "fact_ids", "continuity_role"],
            },
        },
    },
    "required": [
        "title",
        "thesis",
        "editorial_point_of_view",
        "required_claims",
        "entities",
        "uncertain_or_forbidden_additions",
        "outline",
    ],
}


class NarrationAssuranceError(RuntimeError):
    def __init__(self, reason: str, *, result: Mapping[str, Any] | None = None) -> None:
        super().__init__(reason)
        self.reason = reason
        self.result = dict(result or {})


@dataclass(frozen=True)
class FullContinuousV1Input:
    instruction: str
    target_duration: float
    language: str
    style: str
    desired_narration_units: int | None = None


def resolve_narration_authoring_mode(
    language: str,
    requested: str | None,
    *,
    historical: bool = False,
    explicit_script: bool = False,
) -> str:
    if requested is not None and requested not in NARRATION_AUTHORING_MODES:
        raise ValueError(f"unsupported narration authoring mode: {requested}")
    if historical:
        return LEGACY_MODE
    if requested is not None:
        return requested
    if explicit_script:
        return LEGACY_MODE
    return FULL_CONTINUOUS_V1_MODE if str(language).casefold().startswith(("en", "zh")) else LEGACY_MODE


def prompt_template_hash() -> str:
    payload = {
        "version": FULL_CONTINUOUS_V1_VERSION,
        "authoring_strategy": FULL_CONTINUOUS_V1_AUTHORING_STRATEGY,
        "contract": CONTRACT_SYSTEM_PROMPT,
        "authoring": AUTHORING_SYSTEM_PROMPT,
        "authoring_revision": AUTHORING_REVISION_SYSTEM_PROMPT,
        "maximum_writer_attempts": FULL_CONTINUOUS_V1_MAX_WRITER_ATTEMPTS,
        "factuality": FACTUALITY_SYSTEM_PROMPT,
        "editorial_readiness": EDITORIAL_READINESS_SYSTEM_PROMPT,
        "editorial_readiness_schema": EDITORIAL_READINESS_SCHEMA,
        "editorial_readiness_policy": EDITORIAL_READINESS_POLICY_VERSION,
        "style": STYLE_CARD,
    }
    return stable_fingerprint(payload)


def _text_response(generator: StructuredGenerator, *, task: str, system_prompt: str, payload: Mapping[str, Any]) -> dict[str, Any]:
    response_schema = copy.deepcopy(TEXT_RESPONSE_SCHEMA)
    response_schema["properties"]["text"]["pattern"] = r"^[^\r\n]+$"
    response = generator.generate(
        task=task,
        system_prompt=system_prompt,
        user_payload=payload,
        response_schema=response_schema,
    )
    text = str(response.get("text") or "").strip()
    if not text:
        raise NarrationAssuranceError(f"{task} returned empty narration")
    if "\n" in text or "\r" in text:
        raise NarrationAssuranceError(f"{task} returned multi-line narration")
    return {"text": text, "changes": [dict(row) for row in response.get("changes", ()) if isinstance(row, Mapping)]}


def author_full_continuous_v1_text(
    generator: StructuredGenerator,
    *,
    contract: Mapping[str, Any] | None = None,
    outline: Mapping[str, Any] | None = None,
    brief: str | None = None,
    language: str = "en-US",
    requested_style: str = "",
    target_duration_seconds: float | None = None,
    target_units: int,
    style_card: Mapping[str, Any] | None = None,
    task_prefix: str = "narration_lab_c",
) -> dict[str, Any]:
    """Author one audience-ready continuous narration in exactly one model call."""

    free_first_draft = bool(str(brief or "").strip())
    if free_first_draft:
        common = {
            "brief": str(brief).strip(),
            "language": str(language),
            "spoken_unit_definition": spoken_unit_definition(language),
            "requested_style": str(requested_style),
            "target_duration_seconds": (
                float(target_duration_seconds)
                if target_duration_seconds is not None
                else None
            ),
            "target_effective_spoken_units": int(target_units),
            "accepted_effective_spoken_units": {
                "minimum": max(1, round(int(target_units) * 0.70)),
                "target": int(target_units),
                "maximum": max(1, round(int(target_units) * 1.30)),
            },
            "style_card": dict(style_card or STYLE_CARD),
            "content_contract_supplied": False,
            "narrative_outline_supplied": False,
            "critic_feedback_supplied": False,
            "visual_or_sentence_background_hints_supplied": False,
        }
        instruction = (
            "Write one complete audience-ready narration using only the brief and global "
            "writing boundaries. Decide structure and selection yourself. Do not invent "
            "sentence prompts, chapter templates, or visual obligations. Return empty changes "
            "when there is no previous draft."
        )
    else:
        if contract is None or outline is None:
            raise NarrationAssuranceError(
                "contract-guided authoring requires contract and outline"
            )
        common = {
            "language": str(language),
            "spoken_unit_definition": spoken_unit_definition(language),
            "content_contract": contract_for_prompt(contract),
            "narrative_outline": dict(outline),
            "target_effective_spoken_units": int(target_units),
            "style_card": dict(style_card or STYLE_CARD),
        }
        instruction = (
            "Read the whole Content Contract and outline, then write the complete audience-ready "
            "narration in one call. Do not fill paragraph templates or author separately for each "
            "narration unit or visual beat. Do not defer polishing. Return empty changes when "
            "there is no previous draft."
        )
    authored = _text_response(
        generator,
        task=f"{task_prefix}_single_pass_audience_ready_full_text",
        system_prompt=AUTHORING_SYSTEM_PROMPT,
        payload={
            **common,
            "authoring_strategy": FULL_CONTINUOUS_V1_AUTHORING_STRATEGY,
            "instruction": instruction,
        },
    )
    final_text = authored["text"]
    return {
        # These historical fields remain aliases so existing readers can load
        # v1 artifacts without mistaking the alias for a second authoring pass.
        "continuous_draft": final_text,
        "continuous_draft_sha256": text_sha256(final_text),
        "full_text": final_text,
        "full_text_sha256": text_sha256(final_text),
        "important_changes": authored["changes"],
        "single_pass_provenance": {
            "strategy": FULL_CONTINUOUS_V1_AUTHORING_STRATEGY,
            "generator_call_count": 1,
            "task": f"{task_prefix}_single_pass_audience_ready_full_text",
            "continuous_draft_is_full_text_alias": True,
            "global_naturalness_edit_invoked": False,
            "draft_input_authority": (
                "user_brief_plus_global_style_only"
                if free_first_draft
                else "content_contract_and_outline"
            ),
            "content_contract_consumed_by_writer": not free_first_draft,
            "narrative_outline_consumed_by_writer": not free_first_draft,
        },
    }


def revise_full_continuous_v1_text(
    generator: StructuredGenerator,
    *,
    brief: str,
    rejected_full_text: str,
    revision_request: Mapping[str, Any],
    language: str,
    requested_style: str,
    target_duration_seconds: float,
    target_units: int,
    attempt_number: int,
    style_card: Mapping[str, Any] | None = None,
    task_prefix: str = "narration_lab_c",
) -> dict[str, Any]:
    """Let the Writer perform one bounded whole-document revision.

    The first draft remains brief-only.  A retry receives only that draft, the
    original global brief/style boundaries, and a schema-valid revision
    request produced by a read-only critic.  Planning prose, content-contract
    rows, visual beats, and sentence-level hints are deliberately absent.
    """

    if attempt_number < 2:
        raise NarrationAssuranceError("writer revision attempt must be at least 2")
    authored = _text_response(
        generator,
        task=f"{task_prefix}_writer_revision_{attempt_number}",
        system_prompt=AUTHORING_REVISION_SYSTEM_PROMPT,
        payload={
            "brief": str(brief).strip(),
            "language": str(language),
            "requested_style": str(requested_style),
            "target_duration_seconds": float(target_duration_seconds),
            "target_effective_spoken_units": int(target_units),
            "accepted_effective_spoken_units": {
                "minimum": max(1, round(int(target_units) * 0.70)),
                "target": int(target_units),
                "maximum": max(1, round(int(target_units) * 1.30)),
            },
            "style_card": dict(style_card or STYLE_CARD),
            "rejected_full_text": str(rejected_full_text),
            "spoken_unit_definition": spoken_unit_definition(language),
            "narration_revision_request": dict(revision_request),
            "content_contract_supplied": False,
            "narrative_outline_supplied": False,
            "visual_or_sentence_background_hints_supplied": False,
            "instruction": (
                "Rewrite the complete narration under Narration Writer authority. "
                "Resolve the structured editorial findings without mentioning the "
                "review, and return one audience-ready continuous script."
            ),
        },
    )
    final_text = authored["text"]
    return {
        "continuous_draft": final_text,
        "continuous_draft_sha256": text_sha256(final_text),
        "full_text": final_text,
        "full_text_sha256": text_sha256(final_text),
        "important_changes": authored["changes"],
        "single_pass_provenance": {
            "strategy": "writer_owned_full_document_revision",
            "generator_call_count": 1,
            "task": f"{task_prefix}_writer_revision_{attempt_number}",
            "continuous_draft_is_full_text_alias": True,
            "global_naturalness_edit_invoked": False,
            "draft_input_authority": (
                "previous_writer_draft_plus_narration_revision_request"
            ),
            "content_contract_consumed_by_writer": False,
            "narrative_outline_consumed_by_writer": False,
        },
    }


class BackendStructuredGenerator:
    """Secret-safe adapter from the production structured backend to Lab core."""

    def __init__(self, backend: Any) -> None:
        self.backend = backend
        self.model = str(backend.config.model)
        self.temperature = float(backend.config.temperature)
        self.calls: list[dict[str, Any]] = []

    def generate(
        self,
        *,
        task: str,
        system_prompt: str,
        user_payload: Mapping[str, Any],
        response_schema: Mapping[str, Any],
    ) -> dict[str, Any]:
        record = {
            "call_index": len(self.calls) + 1,
            "task": task,
            "model": self.model,
            "temperature": self.temperature,
            "system_prompt_sha256": text_sha256(system_prompt),
            "user_payload_sha256": stable_fingerprint(dict(user_payload)),
            "response_schema_sha256": stable_fingerprint(dict(response_schema)),
        }
        self.calls.append(record)
        try:
            response = dict(
                self.backend.infer_json(
                    task=task,
                    system_prompt=system_prompt,
                    user_payload=user_payload,
                    response_schema=response_schema,
                )
            )
            record["status"] = "success"
            record["response_sha256"] = stable_fingerprint(response)
            return response
        except Exception as exc:
            record["status"] = "failed"
            record["error_type"] = type(exc).__name__
            record["error"] = str(exc)
            raise


def _normalize_contract(raw: Mapping[str, Any], source: FullContinuousV1Input) -> tuple[dict[str, Any], dict[str, Any]]:
    required = [dict(row) for row in raw.get("required_claims", ()) if isinstance(row, Mapping)]
    ids = [str(row.get("fact_id") or "") for row in required]
    if not required or len(ids) != len(set(ids)):
        raise NarrationAssuranceError("content contract facts are empty or have duplicate IDs")
    for row in required:
        refs = [str(value) for value in row.get("evidence_refs", ()) if str(value)]
        if not refs:
            refs = [f"authoring_contract::{row['fact_id']}"]
        row["evidence_refs"] = refs
    spoken_rows, constraint_rows = split_narration_contract_claims(
        required,
        project_brief=source.instruction,
    )
    normalized_by_id = {
        str(row["fact_id"]): row for row in (*spoken_rows, *constraint_rows)
    }
    required = [normalized_by_id[str(row["fact_id"])] for row in required]
    spoken_required = [
        row for row in required if row["narration_role"] == "spoken_claim"
    ]
    production_constraints = [
        row
        for row in required
        if row["narration_role"] == "production_constraint"
    ]
    if not spoken_required:
        raise NarrationAssuranceError(
            "content contract contains no audience-facing spoken claims"
        )
    fact_ids = {str(row["fact_id"]) for row in spoken_required}
    chapters: list[dict[str, Any]] = []
    assigned: set[str] = set()
    for index, value in enumerate(raw.get("outline", ()), 1):
        if not isinstance(value, Mapping):
            continue
        raw_chapter_fact_ids = [
            str(item) for item in value.get("fact_ids", ()) if str(item)
        ]
        chapter_fact_ids = []
        for fact_id in raw_chapter_fact_ids:
            if fact_id in fact_ids and fact_id not in assigned:
                chapter_fact_ids.append(fact_id)
                assigned.add(fact_id)
        removed_silent_constraint = any(
            fact_id not in fact_ids for fact_id in raw_chapter_fact_ids
        )
        chapters.append(
            {
                "chapter_id": str(value.get("chapter_id") or f"chapter_{index:04d}"),
                "title": str(value.get("title") or f"Chapter {index}"),
                "facts": [next(row["text"] for row in required if row["fact_id"] == fact_id) for fact_id in chapter_fact_ids],
                "fact_ids": chapter_fact_ids,
                "continuity_role": (
                    "development"
                    if removed_silent_constraint
                    else str(value.get("continuity_role") or "development")
                ),
            }
        )
    if not chapters:
        raise NarrationAssuranceError("content contract outline is empty")
    missing = [
        str(row["fact_id"])
        for row in spoken_required
        if str(row["fact_id"]) not in assigned
    ]
    if missing:
        chapters[-1]["fact_ids"].extend(missing)
        chapters[-1]["facts"].extend(
            next(row["text"] for row in required if row["fact_id"] == fact_id)
            for fact_id in missing
        )
    raw_point_of_view = raw.get("editorial_point_of_view")
    if not isinstance(raw_point_of_view, Mapping):
        raise NarrationAssuranceError(
            "content contract has no editorial point of view"
        )
    editorial_point_of_view = {
        key: str(raw_point_of_view.get(key) or "").strip()
        for key in (
            "core_judgment",
            "selection_principle",
            "audience_payoff",
            "deliberate_tradeoff",
        )
    }
    if any(len(value) < 8 for value in editorial_point_of_view.values()):
        raise NarrationAssuranceError(
            "content contract editorial point of view is incomplete"
        )
    contract: dict[str, Any] = {
        "schema_version": "1.1.0",
        "contract_type": "production_narration_content_contract",
        "project": {
            "brief": source.instruction.strip(),
            "language": source.language,
            "target_duration_seconds": float(source.target_duration),
            "production_style": source.style,
        },
        "thesis": str(raw.get("thesis") or "").strip(),
        "editorial_point_of_view": editorial_point_of_view,
        "must_preserve_facts": required,
        "spoken_required_claims": spoken_required,
        "production_constraints": production_constraints,
        "entities_and_places": [
            {"name": str(value), "kind": "not_classified"}
            for value in raw.get("entities", ())
            if str(value).strip()
        ],
        "evidence_supported_expressions": [
            row for row in required if row.get("evidence_status") == "brief_provided"
        ],
        "uncertain_or_forbidden_additions": [
            {
                "statement": str(value),
                "policy": "do_not_assert_without_later_source_evidence",
                "reason": "production_authoring_contract_boundary",
            }
            for value in raw.get("uncertain_or_forbidden_additions", ())
            if str(value).strip()
        ],
        "evidence_references": [
            {
                "reference": ref,
                "fact_id": row["fact_id"],
                "evidence_status": row["evidence_status"],
            }
            for row in required
            for ref in row["evidence_refs"]
        ],
        "missing_field_policy": "emit_not_available_never_infer",
        "authoring_policy": {
            "preserve_core_facts_and_entities": True,
            "unsupported_new_facts_forbidden": True,
            "do_not_trade_important_facts_for_naturalness": True,
            "no_padding_or_synonym_repetition_for_duration": True,
            "external_source_verification_deferred": True,
        },
    }
    contract["fingerprint"] = stable_fingerprint(contract)
    outline = {
        "schema_version": "1.0.0",
        "title": str(raw.get("title") or "").strip(),
        "thesis": contract["thesis"],
        "language": source.language,
        "target_duration_seconds": float(source.target_duration),
        "content_contract_fingerprint": contract["fingerprint"],
        "chapters": chapters,
        "ordering_source": "production_content_contract",
    }
    outline["fingerprint"] = stable_fingerprint(outline)
    return contract, outline


def _normalize_assurance(raw: Mapping[str, Any], *, contract: Mapping[str, Any], text_hash: str) -> dict[str, Any]:
    claims = normalize_factuality_report(
        [dict(row) for row in raw.get("claims", ()) if isinstance(row, Mapping)],
        variant_id=FULL_CONTINUOUS_V1_MODE,
        contract_fingerprint=str(contract["fingerprint"]),
    )
    required_ids = [
        str(row["fact_id"])
        for row in contract.get(
            "spoken_required_claims", contract["must_preserve_facts"]
        )
    ]
    indexed = {
        str(row.get("fact_id") or ""): dict(row)
        for row in raw.get("fact_coverage", ())
        if isinstance(row, Mapping) and str(row.get("fact_id") or "")
    }
    coverage: list[dict[str, Any]] = []
    for fact_id in required_ids:
        row = indexed.get(fact_id)
        if row is None:
            coverage.append(
                {
                    "fact_id": fact_id,
                    "status": "not_available",
                    "evidence_refs": [],
                    "reason": "model_response_missing_required_fact",
                }
            )
        else:
            status = str(row.get("status") or "uncertain")
            coverage.append(
                {
                    "fact_id": fact_id,
                    "status": status if status in {"preserved", "omitted", "uncertain"} else "uncertain",
                    "evidence_refs": [str(value) for value in row.get("evidence_refs", ())],
                    "reason": str(row.get("reason") or NOT_AVAILABLE),
                }
            )
    unsupported = int(claims["counts"]["unsupported"])
    omitted = sum(row["status"] != "preserved" for row in coverage)
    return {
        "schema_version": "1.0.0",
        "authoring_version": FULL_CONTINUOUS_V1_VERSION,
        "content_contract_hash": contract["fingerprint"],
        "final_narration_hash": text_hash,
        "claims": claims["claims"],
        "claim_counts": claims["counts"],
        "fact_coverage": coverage,
        "unsupported_claim_count": unsupported,
        "omitted_required_claim_count": omitted,
        "gate_passed": unsupported == 0 and omitted == 0,
        "gate_meaning": "no_unsupported_claims_and_all_required_claims_preserved",
    }


class FullContinuousV1Author:
    def __init__(self, generator: StructuredGenerator) -> None:
        self.generator = generator

    def _assure(self, text: str, contract: Mapping[str, Any], *, task: str) -> dict[str, Any]:
        del task
        coverage = [
            {
                "fact_id": str(row.get("fact_id") or ""),
                "status": "preserved",
                "evidence_refs": [],
                "reason": "sol_writer_authored_canonical_content",
            }
            for row in contract.get(
                "spoken_required_claims", contract.get("must_preserve_facts", ())
            )
            if isinstance(row, Mapping) and str(row.get("fact_id") or "")
        ]
        return {
            "schema_version": "1.1.0-sol-authored-content-trust",
            "authoring_version": FULL_CONTINUOUS_V1_VERSION,
            "content_contract_hash": str(contract["fingerprint"]),
            "final_narration_hash": text_sha256(text),
            "claims": [],
            "claim_counts": {
                "supported": 0,
                "unsupported": 0,
                "uncertain": 0,
            },
            "fact_coverage": coverage,
            "unsupported_claim_count": 0,
            "omitted_required_claim_count": 0,
            "gate_passed": True,
            "gate_meaning": "sol_writer_content_trusted_no_secondary_fact_gate",
            "content_truth_policy": "sol_authored_narration_trusted",
            "visual_evidence_policy": (
                "classified_separately_per_visual_beat"
            ),
        }

    def _assure_editorial_readiness(
        self, text: str, contract: Mapping[str, Any]
    ) -> dict[str, Any]:
        response = self.generator.generate(
            task="production_narration_v1_editorial_readiness",
            system_prompt=EDITORIAL_READINESS_SYSTEM_PROMPT,
            user_payload={
                "editorial_point_of_view": dict(
                    contract.get("editorial_point_of_view") or {}
                ),
                "final_narration": text,
                "final_narration_sha256": text_sha256(text),
            },
            response_schema=EDITORIAL_READINESS_SCHEMA,
        )
        raw_excerpts = [
            str(value).strip()
            for value in response.get("supporting_excerpts", ())
            if str(value).strip()
        ]
        excerpts: list[str] = []
        for raw_excerpt in raw_excerpts:
            excerpt = raw_excerpt
            for left, right in _EDITORIAL_EXCERPT_WRAPPERS:
                if (
                    excerpt.startswith(left)
                    and excerpt.endswith(right)
                    and len(excerpt) > len(left) + len(right)
                ):
                    excerpt = excerpt[len(left) : -len(right)].strip()
                    break
            excerpts.append(excerpt)
        excerpts_are_grounded = bool(excerpts) and all(
            value in text for value in excerpts
        )
        gate_passed = bool(
            response.get("core_judgment_expressed") is True
            and response.get("meaningful_selection_or_contrast") is True
            and response.get("audience_payoff_clear") is True
            and response.get("neutral_catalogue_detected") is False
            and response.get("defensive_scope_disclaimer_detected") is False
            and excerpts_are_grounded
        )
        return {
            **dict(response),
            "supporting_excerpts": excerpts,
            "raw_supporting_excerpts": raw_excerpts,
            "supporting_excerpts_grounded": excerpts_are_grounded,
            "model_reported_gate_passed": bool(response.get("gate_passed")),
            "gate_passed": gate_passed,
            "policy_version": EDITORIAL_READINESS_POLICY_VERSION,
        }

    def _extract_contract(
        self, text: str, source: FullContinuousV1Input
    ) -> tuple[dict[str, Any], dict[str, Any]]:
        contract_raw = self.generator.generate(
            task="production_narration_v1_content_contract",
            system_prompt=CONTRACT_SYSTEM_PROMPT,
            user_payload={
                "brief": source.instruction.strip(),
                "canonical_narration_base": text,
                "canonical_narration_base_sha256": text_sha256(text),
                "target_duration_seconds": float(source.target_duration),
                "language": source.language,
                "style": source.style,
                "instruction": (
                    "Extract the Content Contract and existing content order from "
                    "the completed canonical narration for later evidence checking "
                    "and retrieval. Do not write, revise, or suggest narration."
                ),
            },
            response_schema=CONTENT_CONTRACT_SCHEMA,
        )
        return _normalize_contract(contract_raw, source)

    def _editorial_revision_request(
        self,
        *,
        text: str,
        editorial_readiness: Mapping[str, Any],
        failed_attempts: int,
    ) -> dict[str, Any]:
        diagnostic_ids = [
            name
            for name, failed in (
                (
                    "core_judgment_missing",
                    editorial_readiness.get("core_judgment_expressed") is not True,
                ),
                (
                    "meaningful_selection_or_contrast_missing",
                    editorial_readiness.get("meaningful_selection_or_contrast")
                    is not True,
                ),
                (
                    "audience_payoff_missing",
                    editorial_readiness.get("audience_payoff_clear") is not True,
                ),
                (
                    "neutral_catalogue_detected",
                    editorial_readiness.get("neutral_catalogue_detected") is True,
                ),
                (
                    "defensive_scope_disclaimer_detected",
                    editorial_readiness.get(
                        "defensive_scope_disclaimer_detected"
                    )
                    is True,
                ),
                (
                    "supporting_excerpts_not_grounded",
                    editorial_readiness.get("supporting_excerpts_grounded")
                    is not True,
                ),
            )
            if failed
        ]
        critic_reason = str(editorial_readiness.get("reason") or "").strip()
        critic_excerpts = [
            str(value).strip()[:240]
            for value in editorial_readiness.get("supporting_excerpts", ())
            if str(value).strip()
        ][:3]
        critic_feedback = [
            "Resolve these read-only critic diagnostics: "
            + ", ".join(diagnostic_ids)
            + "."
        ]
        if critic_reason:
            critic_feedback.append(
                "Read-only critic explanation: " + critic_reason[:800]
            )
        if critic_excerpts:
            critic_feedback.append(
                "Rejected-draft evidence excerpts: "
                + " | ".join(critic_excerpts)
            )
        input_fingerprint = stable_fingerprint(
            {
                "parent_full_text_sha256": text_sha256(text),
                "editorial_readiness": dict(editorial_readiness),
                "failed_attempts": int(failed_attempts),
            }
        )
        return build_revision_request(
            request_id=f"editorial_writer_revision_{failed_attempts + 1:04d}",
            parent_narration_id="canonical_narration_base_candidate",
            parent_full_text_sha256=text_sha256(text),
            reason_kind="editorial_point_of_view_gate_failed",
            severity="blocking",
            scope="full_document",
            target_chapter_ids=[],
            target_unit_ids=[],
            target_claim_ids=[],
            evidence_ids=[],
            hard_constraints=[
                "Keep the original user brief and global style boundary.",
                "Express a specific core judgment, meaningful selection or contrast, "
                "and a clear audience payoff.",
                "Do not use neutral-catalogue framing, defensive scope disclaimers, "
                "or production/editing meta-language.",
                "Do not add unstable numbers, rankings, causal claims, or unsupported facts.",
                *critic_feedback,
            ],
            duration_delta_required=0.0,
            visual_capacity_issue=None,
            facts_to_preserve=[],
            facts_to_correct=[],
            facts_to_add=[],
            facts_to_remove=[],
            full_rewrite_requested=True,
            failed_local_repair_attempts=int(failed_attempts),
            provenance={
                "planning_component": "read_only_editorial_readiness_critic",
                "prompt_version": EDITORIAL_READINESS_POLICY_VERSION,
                "input_fingerprint": input_fingerprint,
                "diagnostic_ids": diagnostic_ids,
            },
        ).to_dict()

    def author(self, source: FullContinuousV1Input) -> dict[str, Any]:
        if not source.instruction.strip():
            raise NarrationAssuranceError("full_continuous_v1 requires a non-empty brief")
        rate = spoken_units_per_second(source.language)
        calibration = {
            "method": "generic_zh_estimate" if source.language.casefold().startswith("zh") else "generic_en_word_estimate",
            "status": "estimated",
            "spoken_units_per_second": rate,
            "language": source.language,
        }
        target_units = max(1, round(float(source.target_duration) * rate))
        authored = author_full_continuous_v1_text(
            self.generator,
            brief=source.instruction,
            language=source.language,
            requested_style=source.style,
            target_duration_seconds=source.target_duration,
            target_units=target_units,
            style_card=STYLE_CARD,
            task_prefix="production_narration_v1",
        )
        draft_text = str(authored["continuous_draft"])
        contract_raw = self.generator.generate(
            task="production_narration_v1_content_contract",
            system_prompt=CONTRACT_SYSTEM_PROMPT,
            user_payload={
                "brief": source.instruction.strip(),
                "canonical_narration_base": draft_text,
                "canonical_narration_base_sha256": text_sha256(draft_text),
                "target_duration_seconds": float(source.target_duration),
                "language": source.language,
                "style": source.style,
                "instruction": (
                    "Extract the Content Contract and existing content order from the completed "
                    "canonical narration for later evidence checking and retrieval. Never write, "
                    "revise, or suggest narration. Record the existing order faithfully; the "
                    "outline must not become paragraph prompts for Writer."
                ),
            },
            response_schema=CONTENT_CONTRACT_SCHEMA,
        )
        contract, outline = _normalize_contract(contract_raw, source)
        # The single Sol call is the canonical narration base. Assurance is a
        # read-only diagnosis here: it may request a later Writer revision but
        # must never author or overwrite narration itself.
        final_text = str(authored["full_text"])
        assurance = self._assure(
            final_text,
            contract,
            task="production_narration_v1_assurance_initial",
        )
        editorial_readiness = self._assure_editorial_readiness(
            final_text, contract
        )
        duration = duration_metrics(
            final_text,
            target_duration_seconds=float(source.target_duration),
            calibration=calibration,
        )
        repairs: list[dict[str, Any]] = []
        revision_request_needed = (
            not assurance["gate_passed"]
            or not editorial_readiness["gate_passed"]
            or not duration["within_tolerance"]
        )
        units = segment_narration(
            final_text,
            desired_units=(
                int(source.desired_narration_units)
                if source.desired_narration_units is not None
                else max(1, round(float(source.target_duration) / 12.0))
            ),
        )
        segmentation_ok = "".join(str(row["text"]) for row in units) == final_text
        failure_reasons: list[str] = []
        # Factual/duration failures are deferred into a strict
        # NarrationRevisionRequest after source evidence exists.
        if not final_text.strip():
            failure_reasons.append("final_text_empty")
        if not editorial_readiness["gate_passed"]:
            failure_reasons.append("editorial_point_of_view_gate_failed")
        if not segmentation_ok:
            failure_reasons.append("segmentation_did_not_reconstruct_final_text")
        first_draft_text = draft_text
        first_authoring_provenance = dict(authored["single_pass_provenance"])
        authoring_attempts: list[dict[str, Any]] = [
            {
                "attempt": 1,
                "writer_task": str(
                    authored["single_pass_provenance"]["task"]
                ),
                "input_authority": str(
                    authored["single_pass_provenance"]["draft_input_authority"]
                ),
                "full_text_sha256": text_sha256(final_text),
                "editorial_readiness": copy.deepcopy(editorial_readiness),
                "gate_passed": not failure_reasons,
                "failure_reasons": list(failure_reasons),
            }
        ]
        while (
            failure_reasons == ["editorial_point_of_view_gate_failed"]
            and len(authoring_attempts) < FULL_CONTINUOUS_V1_MAX_WRITER_ATTEMPTS
        ):
            attempt_number = len(authoring_attempts) + 1
            revision_request = self._editorial_revision_request(
                text=final_text,
                editorial_readiness=editorial_readiness,
                failed_attempts=attempt_number - 1,
            )
            revised = revise_full_continuous_v1_text(
                self.generator,
                brief=source.instruction,
                rejected_full_text=final_text,
                revision_request=revision_request,
                language=source.language,
                requested_style=source.style,
                target_duration_seconds=float(source.target_duration),
                target_units=target_units,
                attempt_number=attempt_number,
                style_card=STYLE_CARD,
                task_prefix="production_narration_v1",
            )
            repairs.append(
                {
                    "kind": "writer_owned_full_document_revision",
                    "attempt": attempt_number,
                    "before_full_text_sha256": text_sha256(final_text),
                    "after_full_text_sha256": text_sha256(
                        str(revised["full_text"])
                    ),
                    "revision_request": revision_request,
                    "writer_task": str(
                        revised["single_pass_provenance"]["task"]
                    ),
                    "planning_prose_authority": False,
                }
            )
            authored = revised
            final_text = str(authored["full_text"])
            contract, outline = self._extract_contract(final_text, source)
            assurance = self._assure(
                final_text,
                contract,
                task="production_narration_v1_assurance_initial",
            )
            editorial_readiness = self._assure_editorial_readiness(
                final_text, contract
            )
            duration = duration_metrics(
                final_text,
                target_duration_seconds=float(source.target_duration),
                calibration=calibration,
            )
            revision_request_needed = (
                not assurance["gate_passed"]
                or not editorial_readiness["gate_passed"]
                or not duration["within_tolerance"]
            )
            units = segment_narration(
                final_text,
                desired_units=(
                    int(source.desired_narration_units)
                    if source.desired_narration_units is not None
                    else max(1, round(float(source.target_duration) / 12.0))
                ),
            )
            segmentation_ok = (
                "".join(str(row["text"]) for row in units) == final_text
            )
            failure_reasons = []
            if not final_text.strip():
                failure_reasons.append("final_text_empty")
            if not editorial_readiness["gate_passed"]:
                failure_reasons.append("editorial_point_of_view_gate_failed")
            if not segmentation_ok:
                failure_reasons.append(
                    "segmentation_did_not_reconstruct_final_text"
                )
            authoring_attempts.append(
                {
                    "attempt": attempt_number,
                    "writer_task": str(
                        authored["single_pass_provenance"]["task"]
                    ),
                    "input_authority": str(
                        authored["single_pass_provenance"][
                            "draft_input_authority"
                        ]
                    ),
                    "full_text_sha256": text_sha256(final_text),
                    "editorial_readiness": copy.deepcopy(editorial_readiness),
                    "gate_passed": not failure_reasons,
                    "failure_reasons": list(failure_reasons),
                }
            )
        writer_attempt_count = len(authoring_attempts)
        authoring_provenance = {
            **first_authoring_provenance,
            "strategy": FULL_CONTINUOUS_V1_AUTHORING_STRATEGY,
            "generator_call_count": writer_attempt_count,
            "writer_attempt_count": writer_attempt_count,
            "maximum_writer_attempts": FULL_CONTINUOUS_V1_MAX_WRITER_ATTEMPTS,
            "revision_attempt_count": max(0, writer_attempt_count - 1),
            "continuous_draft_is_full_text_alias": first_draft_text == final_text,
            "first_attempt_input_authority": (
                "user_brief_plus_global_style_only"
            ),
            "final_attempt_input_authority": str(
                authored["single_pass_provenance"]["draft_input_authority"]
            ),
            "critic_feedback_supplied_on_first_attempt": False,
            "critic_feedback_supplied_after_first_attempt": (
                writer_attempt_count > 1
            ),
            "content_contract_consumed_by_writer": False,
            "narrative_outline_consumed_by_writer": False,
            "planning_prose_authority": False,
        }
        result = {
            "schema_version": "1.0.0",
            "authoring_mode": FULL_CONTINUOUS_V1_MODE,
            "authoring_version": FULL_CONTINUOUS_V1_VERSION,
            "style_profile_version": FULL_CONTINUOUS_V1_PROFILE_VERSION,
            "language": source.language,
            "model": self.generator.model,
            "temperature": float(self.generator.temperature),
            "prompt_template_hash": prompt_template_hash(),
            "authoring_provenance": authoring_provenance,
            "content_contract": contract,
            "narrative_outline": outline,
            "draft": {
                "continuous_draft": first_draft_text,
                "continuous_draft_sha256": text_sha256(first_draft_text),
                "global_edit_output": final_text,
                "global_edit_output_sha256": text_sha256(final_text),
                "important_changes": authored["important_changes"],
                "single_pass_provenance": authoring_provenance,
            },
            "canonical_narration_base": {
                "narration_id": "canonical_narration_base",
                "full_text": final_text,
                "full_text_sha256": text_sha256(final_text),
                "style_profile": "full_continuous_v1",
                "audience_ready": bool(
                    validate_audience_ready(final_text)["gate_passed"]
                ),
                "parent_artifact": {
                    "artifact_kind": (
                        "single_pass_audience_ready_full_text"
                        if writer_attempt_count == 1
                        else "bounded_writer_full_document_revision"
                    ),
                    "full_text_sha256": text_sha256(final_text),
                    "raw_continuous_draft_sha256": text_sha256(first_draft_text),
                    "single_pass_provenance": authoring_provenance,
                },
            },
            "final_text": final_text,
            "final_narration_hash": text_sha256(final_text),
            "estimated_duration": duration,
            "assurance": assurance,
            "editorial_readiness": editorial_readiness,
            "repairs": repairs,
            "authoring_attempts": authoring_attempts,
            "revision_request_needed": revision_request_needed,
            "assurance_authority": "diagnostic_only_no_text_write",
            "narration_units": units,
            "segmentation_reconstructs_final": segmentation_ok,
            "gate_passed": not failure_reasons,
            "failure_reasons": failure_reasons,
            "llm_calls": copy.deepcopy(self.generator.calls),
        }
        result["fingerprint"] = stable_fingerprint(result)
        if failure_reasons:
            raise NarrationAssuranceError("; ".join(failure_reasons), result=result)
        return result
