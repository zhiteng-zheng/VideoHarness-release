from __future__ import annotations

import hashlib
import json
import math
import re
from typing import Any, Mapping, Protocol, Sequence

from jsonschema import Draft202012Validator

from .editorial_voice import EDITORIAL_VOICE_PROMPT

from auto_video.language import (
    narration_language, spoken_units, spoken_unit_definition, spoken_units_per_second,
)
from .authority import (
    CanonicalNarration,
    NarrationAuthorityError,
    NARRATION_DURATION_TOLERANCE_RATIO,
    NarrationPatch,
    NarrationPatchSet,
    NarrationRevisionRequest,
    apply_local_patchset_with_rebased_units,
    apply_patchset,
    assert_planning_response_has_no_narration,
    narration_revision_request_schema,
    segment_losslessly,
    text_sha256,
    validate_bound_narration_units,
    validate_audience_ready,
)


class StructuredBackend(Protocol):
    def infer_json(
        self, *, task: str, system_prompt: str, user_payload: Mapping[str, Any],
        response_schema: Mapping[str, Any],
    ) -> Mapping[str, Any]: ...


PLANNING_REQUEST_PROMPT = """You are a video planning diagnostician. Return only a strict
NarrationRevisionRequest. Identify the narration scope and constraints that must change, but never
write, quote, paraphrase, complete, or return narration prose. Do not return full_text, script,
narration, text, rewritten_script, revised_full_text, beats containing text, or any equivalent body
field. Planning decides what is wrong; Narration Writer alone decides the wording. Outside a proven
duration shortage, a required claim that already belongs to the canonical parent must be listed in
facts_to_preserve (or facts_to_correct when correction is necessary). When the diagnostics prove that
material acquisition is exhausted and the authorized unit must shrink to fit visual capacity, make an
editorial choice: keep only the claims essential to the thesis in facts_to_preserve and place subordinate
claims that cannot fit in facts_to_remove. Never issue a duration target while simultaneously requiring
all existing claims to survive. The preservation/removal lists and hard_constraints must be jointly
satisfiable. Use facts_to_add only
for a genuinely new claim absent from the canonical parent's required claims. When the supplied
opening_compound_repetition_review identifies adjacent list candidates, make a semantic redundancy
review request. Narration Writer, not Planning, decides whether one unit enumerates destinations
while a neighbor merely restates their mapped experience categories and authors any bounded merge;
do not write the merged sentence yourself. When diagnostics contains a non-empty
capacity_local_revision_authority, return scope=unit, full_rewrite_requested=false, and copy its
authorized_unit_ids exactly and in order into target_unit_ids; do not add neighboring units. When
diagnostics.single_pass_full_document_rewrite.enabled is true, return scope=full_document,
full_rewrite_requested=true, and empty target_unit_ids/target_chapter_ids. Diagnose the supplied
spoken-style defects and preservation constraints without drafting any replacement prose."""

WRITER_PROMPT = """You are Narration Writer, the only component authorized to create revised
canonical narration. Apply the supplied NarrationRevisionRequest to the current canonical text.
Return a provenance-bearing patch set. Preserve every unaffected character for span/unit/chapter
scope. Every new factual assertion must cite one or more supplied evidence IDs. Keep the
full_continuous_v1 voice, natural chapter transitions and documentary spoken prose. Do not turn
visual beats, evidence rows, shot descriptions, or production instructions into narration. A full
rewrite is legal only when the request has full_rewrite_requested=true; even then, use the canonical
base as the stylistic and factual parent rather than any Planning-generated prose. For every patch
whose fact_changes is non-empty, patch.evidence_ids must be non-empty and each fact change must
repeat evidence IDs drawn verbatim from that patch.evidence_ids. Use only evidence_id values present
in the supplied evidence_pack; never use claim IDs, source IDs, or invented labels as evidence IDs.
The user payload contains mandatory_fact_change_rows as a flattened checklist. For every row, emit
exactly one matching fact_changes entry on the patch whose text carries that claim. Copy claim_id,
required_change_kind, and evidence_ids exactly; none may be omitted even when several requested
facts are expressed in one sentence. This checklist is provenance metadata, not spoken text.
Duration is a hard acceptance gate: keep the revised narration inside the supplied accepted
spoken-unit range in the supplied language while satisfying the target duration. Do not reach it with padding, repeated
facts, evidence-list recitation, or production metadiscourse. When the revision request identifies
redundant adjacent opening lists, combine their useful meaning into one natural setup and do not
retain two separate montage-sized enumerations. For a requested full-document naturalness rewrite,
write the complete audience-ready voice-over afresh in this one call after reading the entire
parent, Content Contract, evidence pack, requested style and duration. Preserve supported meaning,
entities and factual boundaries, but do not preserve a mechanical sentence skeleton. Avoid
section-by-section template repetition, essay-like signposting, repeated summaries, database-style
category lists and recurring stock phrases. Vary cadence and transitions as a skilled short-form
video writer would, begin with substantive audience value, and end once rather than restating the
same conclusion. Write from a clear editorial point of view: make concrete choices and explain why
they matter to this audience without inventing rankings or unsupported facts. Production constraints
are silent authoring boundaries, not lines to recite. In particular, do not voice defensive selection
disclaimers such as "this is not a ranking" or bureaucratic explanations of representativeness unless
the user explicitly requested that exact audience-facing disclosure. The same ban applies to the
whole defensive-scope family: do not say that a destination, selection, episode, or example "is not
the whole picture", "is not everything", "is only one slice/example/entry", or equivalent scope
hedging. State the affirmative editorial judgment and audience payoff directly. Let the selection
and reasoning express the point of view. Treat audience_ready_forbidden_families as mandatory
negative constraints for both inherited and newly generated prose. For a full-document rewrite, use silent_production_constraints as a
mandatory removal checklist: delete any sentence or clause in the canonical parent that states or
paraphrases their director-facing, writer-facing, evidence-status, verification, shot, edit, or
workflow language. Do not preserve such language merely because it already exists in the parent.
Real place names embedded inside a production instruction do not turn that instruction into a spoken
claim; use those entities naturally only when supported by audience-facing claims or evidence. Never
turn evidence providers, agency acronyms, official-site paths, or a verification-source checklist
into a spoken closing; give the audience a natural practical takeaway without narrating the audit.
Treat the supplied maximum_spoken_sentence_effective_units as a hard authoring
constraint in this same call: use the supplied sentence boundaries and spoken-unit definition.
For English count words, not letters; use natural English syntax and punctuation directly.
Split longer thoughts into naturally phrased sentences before returning them; do not rely on a
downstream editor or segmenter to repair sentence length. Return the spoken transcript as one line
with single spaces between natural sections, with no leading/trailing whitespace or paragraph
newlines. A target unit remains the same parent unit when
you add punctuation inside it; do not invent new unit IDs or target neighboring units. When
local_revision_authority is present, patch exactly one listed unit per patch. The patch start/end
are absolute character offsets in the complete canonical parent, not offsets relative to the unit:
copy or stay within that target unit's supplied start/end values. Never span, merge, or replace
multiple parent units with one local patch, and preserve every byte outside the listed units."""

WRITER_PROMPT += EDITORIAL_VOICE_PROMPT

FINALIZER_PROMPT = """You are Naturalness Finalizer. Return only a provenance-bearing patch set
against the Writer output. Improve continuity, reference, punctuation, sentence-length variation
and oral flow. Do not add or remove facts, numbers, entities, required claims or chapter order. Do
not align sentence count to visual beat count and do not add production metadiscourse. Never add a
defensive scope caveat such as "not a ranking", "not the whole picture", "not everything", or
"only one slice/example/entry"; preserve the Writer's affirmative editorial point instead. The active
UnifiedScript transport stores the finalized spoken transcript as one line separated by single
spaces; include that whitespace normalization in your patch provenance instead of leaving paragraph
newlines for an untracked downstream rewrite. Independently of visual beat count, split any spoken
sentence longer than the supplied maximum effective units at a natural semantic boundary. Preserve
all wording when punctuation alone can create the necessary spoken sentence boundary. When
local_revision_authority is present, patch only one listed target unit per patch, stay inside that
unit's rebound start/end span, and preserve every byte outside the listed units. An internal full
stop does not create authority over a new unit. A full-document replacement is forbidden under
local revision authority."""

FINALIZER_PROMPT += """
Preserve the Writer's clear, affirmative editorial voice. Do not introduce limitation-style
commentary, defensive disclaimers or extra factual qualifications. Keep only the minimum
meaning-critical qualification already required by the facts; improve its phrasing within your
existing authority, without changing facts, attribution or the authorized revision scope.
"""

ASSURANCE_POLICY_VERSION = "factual-assurance-sol-evidence-type-v7"
SOL_AUTHORED_CONTENT_TRUST_VERSION = (
    "sol-authored-content-trusted-v1-visual-evidence-separate"
)


ASSURANCE_PROMPT = """You are a read-only narration assurance reviewer. Evaluate the finalized
narration against the Content Contract and supplied evidence pack. Do not rewrite, suggest prose,
or return a narration field. Report every required claim and whether it is preserved. For each
claim, return the exact source_unit_id that owns the spoken assertion, the evidence_requirement,
and the verdict_basis actually supplied by the cited evidence. You own the semantic decision about
what evidence the claim reasonably needs. Choose direct_evidence_required only when this particular
claim genuinely needs traceable source proof, such as a precise or volatile factual assertion,
quotation attribution, or a concrete disputed event. Choose contextual_support_allowed for ordinary
qualitative, observable, stable, editorial, or common travel descriptions when entity-scoped
relevant evidence is honest and non-contradictory. A transcript need not repeat those claims
verbatim. Ordinary professional short-form editing usually relies on contextual relevance; do not
demand literal proof for every sentence. If direct and contextual are both reasonable, choose
contextual_support_allowed. These examples are guidance, not deterministic rules: judge the whole
claim and supplied evidence yourself. Entity mismatch and contradiction are never support. Use
insufficient only when the evidence does not meet the evidence_requirement you selected.
The claims array is for independently verifiable factual assertions. Do not turn subjective travel
preferences, recommendations, sensory framing, chapter transitions, editorial selection choices,
creator point of view, or clearly rhetorical language into unsupported factual claims; omit those
non-factual expressions from the claims array.
Only spoken_required_claims/must_preserve_facts require coverage rows. Production constraints are
authoring rules and must never be treated as prose that the audience has to hear.
Independently assess editorial_readiness. A passing short-form script has a specific core judgment,
meaningful selection or contrast, and a clear audience payoff. Fail a neutral catalogue, an
"everything has merits" balance, or defensive narration that recites scope, representativeness,
ranking, evidence, or production caveats. A point of view never licenses invented facts or rankings.
Check protected entity and number consistency. Use only evidence_id values copied verbatim from the
supplied evidence_pack; never invent IDs or use claim/source IDs as evidence IDs. This call has no
writing authority. Every claims and required_claim_coverage row, including unsupported, uncertain,
omitted, or satisfied-out-of-band rows, must cite at least one evidence ID used for that decision.
Every claims[].statement must be copied verbatim from its source_unit_id and contain only the
factual assertion. Never append risk analysis, labels, explanations, separators, or reviewer notes
to statement. Return evidence_requirement for each claim as your semantic judgment. No local
keyword, claim-type, number, or risk heuristic may override that choice. Status,
evidence_requirement, and verdict_basis carry the review decision."""


def _provider_compatible_schema(value: Any) -> Any:
    """Drop provider-unsupported hints while retaining the local strict schema.

    The Responses JSON-schema transport rejects ``uniqueItems``.  The original
    schema is still used for the post-response Draft 2020-12 validation below,
    so duplicate-array rejection and every authority constraint remain local
    gates rather than being silently weakened.
    """

    if isinstance(value, Mapping):
        compatible = {
            key: _provider_compatible_schema(child)
            for key, child in value.items()
            if key != "uniqueItems"
        }
        # Responses strict schemas also reject unconstrained object nodes.
        # Patch provenance is additive metadata; its authoritative identity,
        # parent hash, request id and evidence references already live in the
        # surrounding patchset fields.  Represent an otherwise-open metadata
        # object as an empty strict object for provider generation.
        if compatible.get("type") == "object" and "properties" not in compatible:
            compatible["additionalProperties"] = False
            compatible["properties"] = {}
            compatible["required"] = []
        return compatible
    if isinstance(value, list):
        return [_provider_compatible_schema(child) for child in value]
    return value


def post_evidence_assurance_schema(
    *, valid_evidence_ids: Sequence[str] = (), valid_unit_ids: Sequence[str] = (),
) -> dict[str, Any]:
    evidence_item: dict[str, Any] = {"type": "string", "minLength": 1}
    if valid_evidence_ids:
        evidence_item["enum"] = list(dict.fromkeys(valid_evidence_ids))
    string_array = {
        "type": "array", "items": evidence_item, "minItems": 1,
        "uniqueItems": True,
    }
    unit_item: dict[str, Any] = {"type": "string", "minLength": 1}
    if valid_unit_ids:
        unit_item["enum"] = list(dict.fromkeys(valid_unit_ids))
    claim = {
        "type": "object", "additionalProperties": False,
        "required": [
            "claim_id", "source_unit_id", "statement", "status",
            "evidence_requirement", "verdict_basis", "evidence_ids",
        ],
        "properties": {
            "claim_id": {"type": "string", "minLength": 1},
            "source_unit_id": unit_item,
            "statement": {"type": "string", "minLength": 1},
            "status": {"enum": ["supported", "unsupported", "uncertain"]},
            "evidence_requirement": {
                "enum": [
                    "direct_evidence_required",
                    "contextual_support_allowed",
                ]
            },
            "verdict_basis": {
                "enum": [
                    "direct", "contextual_relevant", "insufficient",
                    "entity_mismatch", "contradiction",
                ]
            },
            "evidence_ids": string_array,
        },
    }
    coverage = {
        "type": "object", "additionalProperties": False,
        "required": ["claim_id", "status", "evidence_ids"],
        "properties": {
            "claim_id": {"type": "string", "minLength": 1},
            "status": {
                "enum": [
                    "preserved", "satisfied_out_of_band", "omitted", "uncertain"
                ]
            },
            "evidence_ids": string_array,
        },
    }
    consistency = {
        "type": "object", "additionalProperties": False,
        "required": ["protected_entities_preserved", "numbers_preserved", "gate_passed"],
        "properties": {
            "protected_entities_preserved": {"type": "boolean"},
            "numbers_preserved": {"type": "boolean"},
            "gate_passed": {"type": "boolean"},
        },
    }
    editorial_readiness = {
        "type": "object", "additionalProperties": False,
        "required": [
            "core_judgment_expressed", "meaningful_selection_or_contrast",
            "audience_payoff_clear", "neutral_catalogue_detected",
            "defensive_scope_disclaimer_detected", "supporting_unit_ids",
            "reason", "gate_passed",
        ],
        "properties": {
            "core_judgment_expressed": {"type": "boolean"},
            "meaningful_selection_or_contrast": {"type": "boolean"},
            "audience_payoff_clear": {"type": "boolean"},
            "neutral_catalogue_detected": {"type": "boolean"},
            "defensive_scope_disclaimer_detected": {"type": "boolean"},
            "supporting_unit_ids": {
                "type": "array", "items": unit_item, "minItems": 1,
                "uniqueItems": True,
            },
            "reason": {"type": "string", "minLength": 1},
            "gate_passed": {"type": "boolean"},
        },
    }
    return {
        "type": "object", "additionalProperties": False,
        "required": [
            "claims", "required_claim_coverage", "unsupported_claim_count",
            "omitted_required_claim_count", "entity_number_consistency",
            "editorial_readiness", "gate_passed",
        ],
        "properties": {
            "claims": {"type": "array", "items": claim},
            "required_claim_coverage": {"type": "array", "items": coverage},
            "unsupported_claim_count": {"type": "integer", "minimum": 0},
            "omitted_required_claim_count": {"type": "integer", "minimum": 0},
            "entity_number_consistency": consistency,
            "editorial_readiness": editorial_readiness,
            "gate_passed": {"type": "boolean"},
        },
    }


def patchset_schema(
    *, allow_full_document: bool,
    full_document_parent_length: int | None = None,
    valid_evidence_ids: Sequence[str] = (),
    require_patch_evidence: bool = False,
    allow_fact_changes: bool = True,
    allowed_target_unit_ids: Sequence[str] = (),
) -> dict[str, Any]:
    evidence_item: dict[str, Any] = {"type": "string", "minLength": 1}
    if valid_evidence_ids:
        evidence_item["enum"] = list(dict.fromkeys(valid_evidence_ids))
    fact_change = {
        "type": "object", "additionalProperties": False,
        "required": ["claim_id", "change_kind", "evidence_ids"],
        "properties": {
            "claim_id": {"type": "string", "minLength": 1},
            "change_kind": {"enum": ["add", "correct", "remove", "preserve"]},
            "evidence_ids": {
                "type": "array", "items": evidence_item, "minItems": 1,
                "uniqueItems": True,
            },
        },
    }
    allowed_units = list(
        dict.fromkeys(str(value) for value in allowed_target_unit_ids if str(value))
    )
    target_unit_items: dict[str, Any] = {"type": "string"}
    if allowed_units:
        target_unit_items["enum"] = allowed_units
    patch_properties: dict[str, Any] = {
        "patch_id": {"type": "string", "minLength": 1},
        "operation": {
            "enum": (
                ["replace_span"]
                if allow_full_document
                else [
                    "replace_span", "insert_after", "delete_span",
                    "merge_spans", "split_span",
                ]
            )
        },
        "parent_sha256": {"type": "string", "pattern": "^[0-9a-f]{64}$"},
        "start": (
            {"type": "integer", "enum": [0]}
            if allow_full_document
            else {"type": "integer", "minimum": 0}
        ),
        "end": (
            {"type": "integer", "enum": [int(full_document_parent_length)]}
            if allow_full_document and full_document_parent_length is not None
            else {"type": "integer", "minimum": 0}
        ),
        "text": (
            {"type": "string", "minLength": 1, "pattern": r"^[^\r\n]+$"}
            if allow_full_document
            else {"type": "string"}
        ),
        "target_span_ids": {"type": "array", "items": {"type": "string"}},
        "target_unit_ids": {
            "type": "array",
            "items": target_unit_items,
            **(
                {"minItems": 1, "maxItems": 1, "uniqueItems": True}
                if allowed_units
                else {}
            ),
        },
        "evidence_ids": {
            "type": "array", "items": evidence_item,
            **({"minItems": 1} if require_patch_evidence else {}),
        },
        "fact_changes": {
            "type": "array", "items": fact_change,
            **({} if allow_fact_changes else {"maxItems": 0}),
        },
    }
    patches_schema: dict[str, Any] = {
        "type": "array",
        "items": {
            "type": "object", "additionalProperties": False,
            "required": [
                "patch_id", "operation", "parent_sha256", "start", "end",
                "text", "target_span_ids", "target_unit_ids", "evidence_ids",
                "fact_changes",
            ],
            "properties": patch_properties,
        },
    }
    if allow_full_document:
        if full_document_parent_length is None:
            raise ValueError("full-document patch schema requires parent length")
        patches_schema.update({"minItems": 1, "maxItems": 1})
    else:
        # A local revision is only valid when it changes at least one bounded
        # span.  Keep the provider schema aligned with apply_patchset(), which
        # has always rejected an empty local patch list.
        patches_schema.update({"minItems": 1})
    return {
        "type": "object", "additionalProperties": False,
        "required": ["patchset_id", "patches", "provenance"],
        "properties": {
            "patchset_id": {"type": "string", "minLength": 1},
            "patches": patches_schema,
            "provenance": {"type": "object"},
        },
    }


def _complete_full_document_addition_provenance(
    response: Mapping[str, Any],
    *,
    request: NarrationRevisionRequest,
    valid_evidence_ids: Sequence[str],
) -> dict[str, Any]:
    """Fill omitted metadata when patch ownership is deterministic.

    A full-document rewrite has exactly one patch, so every Planning-authorized
    factual addition belongs to that patch. Some providers return the revised
    prose and evidence list but omit the parallel ``fact_changes`` rows. This
    normalization never changes narration text. A local addition is completed
    only when its claim ID is explicitly namespaced by exactly one target unit;
    ambiguous local ownership still fails closed.
    """

    normalized = json.loads(json.dumps(dict(response), ensure_ascii=False))
    patches = normalized.get("patches")
    if not isinstance(patches, list) or not patches or not all(
        isinstance(value, dict) for value in patches
    ):
        return normalized
    full_document_patch = (
        patches[0]
        if request.scope == "full_document"
        and request.full_rewrite_requested
        and len(patches) == 1
        else None
    )
    if request.scope == "full_document" and full_document_patch is None:
        return normalized
    declared = {
        str(value.get("claim_id") or "")
        for patch in patches
        for value in patch.get("fact_changes", ())
        if isinstance(value, Mapping) and str(value.get("change_kind") or "add") == "add"
    }
    additions = {
        str(value.get("claim_id") or ""): dict(value)
        for value in request.facts_to_add
        if str(value.get("claim_id") or "")
    }
    missing = [claim_id for claim_id in additions if claim_id not in declared]
    if not missing:
        return normalized
    valid = {str(value) for value in valid_evidence_ids}
    completions: list[tuple[dict[str, Any], dict[str, Any]]] = []
    for claim_id in missing:
        evidence_ids = list(
            dict.fromkeys(
                str(value)
                for value in additions[claim_id].get("evidence_ids", ())
                if str(value)
            )
        )
        if not evidence_ids or not set(evidence_ids).issubset(valid):
            return normalized
        if full_document_patch is not None:
            owner = full_document_patch
        else:
            owners = [
                patch
                for patch in patches
                if any(
                    claim_id == str(unit_id)
                    or claim_id.startswith(str(unit_id) + "_")
                    for unit_id in patch.get("target_unit_ids", ())
                    if str(unit_id)
                )
            ]
            if len(owners) != 1:
                return normalized
            owner = owners[0]
        completions.append(
            (
                owner,
                {
                    "claim_id": claim_id,
                    "change_kind": "add",
                    "evidence_ids": evidence_ids,
                },
            )
        )
    for patch, row in completions:
        patch["evidence_ids"] = list(
            dict.fromkeys(
                [str(value) for value in patch.get("evidence_ids", ())]
                + list(row["evidence_ids"])
            )
        )
        patch["fact_changes"] = [
            dict(value)
            for value in patch.get("fact_changes", ())
            if isinstance(value, Mapping)
        ] + [row]
    provenance = normalized.get("provenance")
    if not isinstance(provenance, dict):
        provenance = {}
        normalized["provenance"] = provenance
    provenance["deterministic_fact_change_completion"] = {
        "policy_version": "full-document-single-patch-provenance-v1",
        "claim_ids": missing,
        "narration_text_modified": False,
    }
    return normalized


_FACT_NUMBER = r"(?:\d+(?:[.,]\d+)*|[零〇一二三四五六七八九十百千万两]+)"

# Count categories allow a short descriptive bridge before their value, but a
# Chinese numeral embedded in ordinary language (for example ``同一片空间``)
# is not a count.  Prevent the regex engine from starting midway through such
# a lexical phrase or midway through a longer Chinese numeral.
_BOUND_COUNT_NUMBER = (
    r"(?:\d+(?:[.,]\d+)*|"
    r"(?<![同每其某这那第零〇一二三四五六七八九十百千万两])"
    r"[零〇一二三四五六七八九十百千万两]+)"
)


# This deliberately contains no bare-number alternative.  Cardinality and
# measure words are common narration grammar, not evidence risk by themselves.
# A number raises the tier only when it is bound to a precise/time-sensitive or
# otherwise consequential fact category below.
_HIGH_RISK_FACT_PATTERN = re.compile(
    rf"(?:"
    rf"票价|门票价格?|价格|费用|收费|售价|日元|美元|人民币|"
    rf"{_FACT_NUMBER}\s*(?:元|日元|美元|人民币)|"
    rf"开放时间|营业时间|开馆时间|闭馆时间|入场时间|停止入场|"
    rf"(?:开门|闭门|开馆|闭馆|开园|闭园)[^。！？；;]{{0,10}}{_FACT_NUMBER}\s*(?:点|时)|"
    rf"(?:游客(?:数(?:量)?|量|人次)|旅游人次|客流(?:量)?|"
    rf"人口(?:数(?:量)?|总数)?|销量|销售额|营收|利润|病例数|死亡人数|伤亡人数|"
    rf"票数|得票率|支持率)[^。！？；;]{{0,16}}(?:{_BOUND_COUNT_NUMBER}|百分之)|"
    rf"排名|排行榜?|位列|名列|"
    rf"第{_FACT_NUMBER}\s*(?:名|位)|"
    rf"(?:全国|全球|世界|当地|地区|日本)[^。！？；;]{{0,8}}第一|"
    rf"(?:19|20)\d{{2}}\s*年|"
    rf"{_FACT_NUMBER}\s*月\s*{_FACT_NUMBER}\s*(?:日|号)|"
    rf"{_FACT_NUMBER}\s*(?:秒钟?|分钟|小时|天|周|个月|公里|千米|米)|"
    rf"{_FACT_NUMBER}\s*年(?!四季)|"
    rf"{_FACT_NUMBER}\s*(?:%|％|个百分点)|百分之{_FACT_NUMBER}|"
    rf"唯一|仅有|全部|所有|必然|始终|从不|最高|最低|最大|最小|绝对|"
    rf"\b(?:price|cost|fare|admission fee|opening hours?|closing hours?|"
    rf"visitor count|attendance|population|rank(?:ing|ed)?|all|always|never|only|"
    rf"highest|lowest|largest|smallest)\b|"
    rf"\b\d+(?:[.,]\d+)*\s*(?:seconds?|minutes?|hours?|days?|weeks?|"
    rf"years?|kilomet(?:er|re)s?|meters?|metres?|miles?|percent|%)\b"
    rf")",
    re.I,
)


_VISUAL_EVIDENCE_KIND_PATTERN = re.compile(
    r"(?:^|_)(?:verified_)?shot(?:_|$)|visual|vlm|(?:^|_)frame(?:_|$)|"
    r"(?:^|_)image(?:_|$)",
    re.I,
)


def _canonical_json_sha256(value: Any) -> str:
    return hashlib.sha256(
        json.dumps(
            value, ensure_ascii=False, sort_keys=True, separators=(",", ":")
        ).encode("utf-8")
    ).hexdigest()


def assurance_policy_fingerprint() -> str:
    return _canonical_json_sha256(
        {
            "policy_version": ASSURANCE_POLICY_VERSION,
            "prompt": ASSURANCE_PROMPT,
            "semantic_evidence_requirement_authority": (
                "sol_structured_assurance"
            ),
            "local_semantic_heuristics": "disabled",
            "direct_evidence_requires": "nonvisual_source_evidence",
            "contextual_support_allows": (
                "entity_scoped_relevant_noncontradictory_evidence"
            ),
            "visual_support": "separate_gate",
            "editorial_readiness": "specific_point_of_view_no_neutral_catalogue_or_defensive_disclaimer",
            "hard_failures": ["entity_mismatch", "contradiction"],
        }
    )


def sol_authored_content_trust_fingerprint() -> str:
    return _canonical_json_sha256(
        {
            "policy_version": SOL_AUTHORED_CONTENT_TRUST_VERSION,
            "content_truth_authority": "sol_narration_writer",
            "secondary_fact_review": "disabled",
            "visual_evidence_classification": "separate_per_visual_beat",
            "local_semantic_heuristics": "disabled",
        }
    )


def _claim_risk_tier(statement: str) -> str:
    """Legacy diagnostic helper; the production assurance path never calls it."""

    return "high" if _HIGH_RISK_FACT_PATTERN.search(statement) else "low"


def _ground_assurance_statement(statement: str, source_text: str) -> str:
    """Ground a reviewer claim in the narration before evidence validation.

    Structured reviewers occasionally append their risk explanation to the
    statement.  Those reviewer words must not become part of the claim. Accept an
    exact excerpt or the longest exact prefix before appended commentary;
    reject an ungrounded paraphrase rather than inventing a replacement claim.
    """

    candidate = str(statement or "").strip()
    source = str(source_text or "")
    if candidate and candidate in source:
        return candidate
    for end in range(len(candidate) - 1, 7, -1):
        prefix = candidate[:end].rstrip(" \t|｜—-:：;；")
        if len(prefix) >= 8 and prefix in source:
            return prefix
    raise NarrationAuthorityError(
        "factual assurance statement is not grounded in its source narration unit"
    )


def _has_direct_nonvisual_source_evidence(
    evidence_ids: Sequence[str],
    evidence_by_id: Mapping[str, Mapping[str, Any]],
) -> bool:
    """Return whether a factual claim cites at least one non-visual source row.

    Evidence kinds are intentionally future-compatible: transcript, qualified
    source, structured fact, and other source-backed rows all qualify.  Only
    explicitly visual/shot/VLM kinds are excluded.  Those rows remain usable by
    the independent visual-support gate and for low-risk contextual support.
    """

    for evidence_id in evidence_ids:
        row = evidence_by_id.get(str(evidence_id))
        if row is None:
            continue
        kind = str(row.get("kind") or "").strip()
        if not _VISUAL_EVIDENCE_KIND_PATTERN.search(kind):
            return True
    return False


def _evidence_binding_fingerprint(
    evidence_ids: Sequence[str], evidence_by_id: Mapping[str, Mapping[str, Any]],
) -> str:
    ordered_ids = sorted(dict.fromkeys(str(value) for value in evidence_ids))
    if not ordered_ids or any(value not in evidence_by_id for value in ordered_ids):
        return ""
    return _canonical_json_sha256(
        [dict(evidence_by_id[value]) for value in ordered_ids]
    )


def _claim_record_fingerprint(record: Mapping[str, Any]) -> str:
    return _canonical_json_sha256(
        {
            "source_unit_id": str(record.get("source_unit_id") or ""),
            "source_text_sha256": str(record.get("source_text_sha256") or ""),
            "statement": str(record.get("statement") or ""),
            "status": str(record.get("status") or ""),
            "verdict_basis": str(record.get("verdict_basis") or ""),
            "evidence_requirement": str(
                record.get("evidence_requirement") or ""
            ),
            "evidence_ids": sorted(
                str(value) for value in record.get("evidence_ids", ())
            ),
            "evidence_binding_fingerprint": str(
                record.get("evidence_binding_fingerprint") or ""
            ),
            "assurance_policy_fingerprint": str(
                record.get("assurance_policy_fingerprint") or ""
            ),
            "assurance_provider_fingerprint": str(
                record.get("assurance_provider_fingerprint") or ""
            ),
            "claim_reuse_fingerprint": str(
                record.get("claim_reuse_fingerprint") or ""
            ),
        }
    )


def _claim_reuse_fingerprint(record: Mapping[str, Any]) -> str:
    """Identity only; verdict/basis are intentionally excluded from this key."""

    return _canonical_json_sha256(
        {
            "source_unit_id": str(record.get("source_unit_id") or ""),
            "source_text_sha256": str(record.get("source_text_sha256") or ""),
            "statement": str(record.get("statement") or ""),
            "evidence_ids": sorted(
                str(value) for value in record.get("evidence_ids", ())
            ),
            "evidence_binding_fingerprint": str(
                record.get("evidence_binding_fingerprint") or ""
            ),
            "assurance_policy_fingerprint": str(
                record.get("assurance_policy_fingerprint") or ""
            ),
            "assurance_provider_fingerprint": str(
                record.get("assurance_provider_fingerprint") or ""
            ),
        }
    )


def _normalize_evidence_requirement_verdict(
    row: Mapping[str, Any],
    *,
    evidence_by_id: Mapping[str, Mapping[str, Any]] | None = None,
) -> dict[str, Any]:
    normalized = dict(row)
    requirement = str(normalized.get("evidence_requirement") or "")
    if requirement not in {
        "direct_evidence_required",
        "contextual_support_allowed",
    }:
        raise NarrationAuthorityError(
            "SOL assurance claim is missing a valid evidence_requirement"
        )
    basis = str(normalized.get("verdict_basis") or "")
    status = str(normalized.get("status") or "")
    evidence_ids = tuple(str(value) for value in normalized.get("evidence_ids", ()))
    adjustment = ""
    if not evidence_ids:
        status = "unsupported"
        basis = "insufficient"
        adjustment = "nonempty_evidence_binding_required"
    elif basis in {"entity_mismatch", "contradiction"}:
        if status == "supported":
            adjustment = "hard_failure_overrides_model_supported"
        status = "unsupported"
    elif requirement == "direct_evidence_required":
        if status == "supported" and basis != "direct":
            status = "uncertain"
            adjustment = "sol_selected_direct_evidence_required"
        elif (
            status == "supported"
            and evidence_by_id is not None
            and not _has_direct_nonvisual_source_evidence(
                evidence_ids, evidence_by_id
            )
        ):
            status = "uncertain"
            adjustment = "sol_selected_direct_nonvisual_source_required"
    else:
        # The reviewer has bound at least one known evidence row to this claim.
        # SOL selected contextual support. Lack of verbatim/direct proof alone
        # is therefore not a failure. Explicit mismatch/contradiction still fail.
        if status != "supported" or basis == "insufficient":
            status = "supported"
            basis = "contextual_relevant"
            adjustment = "sol_selected_contextual_evidence_is_sufficient"
    normalized.update(
        {
            "status": status,
            "verdict_basis": basis,
            "evidence_requirement": requirement,
            "semantic_evidence_requirement_authority": (
                "sol_structured_assurance"
            ),
            "policy_adjustment": adjustment,
        }
    )
    return normalized


def _reusable_claim_records(
    *, previous_report: Mapping[str, Any] | None,
    bound_units: Sequence[Mapping[str, Any]],
    evidence_by_id: Mapping[str, Mapping[str, Any]],
    policy_fingerprint: str,
    provider_fingerprint: str,
    content_contract_fingerprint: str,
) -> dict[str, dict[str, Any]]:
    """Index fully fingerprint-identical previously accepted claim verdicts."""

    if not isinstance(previous_report, Mapping):
        return {}
    if (
        previous_report.get("schema_version") != "1.1.0"
        or previous_report.get("gate_passed") is not True
        or int(previous_report.get("unsupported_claim_count", 1)) != 0
        or previous_report.get("assurance_policy_fingerprint")
        != policy_fingerprint
        or previous_report.get("assurance_provider_fingerprint")
        != provider_fingerprint
        or previous_report.get("content_contract_fingerprint")
        != content_contract_fingerprint
    ):
        return {}
    reviewed = {
        str(value.get("unit_id") or ""): str(value.get("text_sha256") or "")
        for value in previous_report.get("reviewed_units", ())
        if isinstance(value, Mapping)
    }
    records = previous_report.get("claim_assurance_records", ())
    if not isinstance(records, list):
        return {}
    unit_hashes = {
        str(value.get("unit_id") or ""): text_sha256(str(value.get("text") or ""))
        for value in bound_units
    }
    reusable: dict[str, dict[str, Any]] = {}
    for raw in records:
        if not isinstance(raw, Mapping):
            return {}
        record = dict(raw)
        unit_id = str(record.get("source_unit_id") or "")
        source_hash = unit_hashes.get(unit_id, "")
        evidence_ids = tuple(
            str(value) for value in record.get("evidence_ids", ())
        )
        current_binding = _evidence_binding_fingerprint(
            evidence_ids, evidence_by_id
        )
        if (
            not source_hash
            or reviewed.get(unit_id) != source_hash
            or record.get("status") != "supported"
            or record.get("source_text_sha256") != source_hash
            or record.get("assurance_policy_fingerprint") != policy_fingerprint
            or record.get("assurance_provider_fingerprint") != provider_fingerprint
            or not current_binding
            or record.get("evidence_binding_fingerprint") != current_binding
            or record.get("claim_reuse_fingerprint")
            != _claim_reuse_fingerprint(record)
            or record.get("claim_fingerprint")
            != _claim_record_fingerprint(record)
        ):
            continue
        reusable[str(record["claim_reuse_fingerprint"])] = record
    return reusable


class StructuredNarrationAuthority:
    """Separates Planning diagnosis from Writer and Finalizer model calls."""

    def __init__(self, backend: StructuredBackend) -> None:
        self.backend = backend

    def request_revision(
        self, *, parent: CanonicalNarration, diagnostics: Mapping[str, Any],
        evidence_ids: Sequence[str], reason_kind: str,
    ) -> NarrationRevisionRequest:
        schema = narration_revision_request_schema()
        audience_report = validate_audience_ready(parent.full_text)
        mandatory_audience_units = _units_overlapping_audience_diagnostics(
            parent, audience_report
        )
        response = dict(self.backend.infer_json(
            task="autonomous_planning_narration_revision_request",
            system_prompt=PLANNING_REQUEST_PROMPT,
            user_payload={
                "parent_narration_id": parent.narration_id,
                "parent_full_text_sha256": parent.full_text_sha256,
                "reason_kind": reason_kind,
                "diagnostics": dict(diagnostics),
                "mandatory_audience_ready_target_unit_ids": list(
                    mandatory_audience_units
                ),
                "mandatory_audience_ready_policy": (
                    "target every listed unit or request full_document; Planning "
                    "diagnoses only and must not return replacement prose"
                ),
                "available_evidence_ids": list(evidence_ids),
                "allowed_scopes": ["span", "unit", "chapter", "full_document"],
                "constraint_consistency_policy": (
                    "When visual capacity requires deletion, Planning must decide which "
                    "claims are core and which are subordinate. Put omitted subordinate "
                    "claims in facts_to_remove. Do not ask Writer to preserve every old "
                    "claim while also requiring a shorter passage."
                ),
            },
            response_schema=_provider_compatible_schema(schema),
        ))
        # Reject the complete response before parsing; never salvage a request from
        # a response that also smuggles narration in an unknown nested field.
        assert_planning_response_has_no_narration(
            response, forbidden_full_text=parent.full_text
        )
        Draft202012Validator(schema).validate(response)
        request = NarrationRevisionRequest.from_dict(response)
        capacity_diagnostics = diagnostics.get("capacity_context")
        if (
            isinstance(capacity_diagnostics, Mapping)
            and request.duration_delta_required < 0.0
            and len(request.facts_to_preserve) >= 3
            and not request.facts_to_remove
        ):
            raise NarrationAuthorityError(
                "capacity Planning request is internally contradictory: choose "
                "core claims to preserve and subordinate claims to remove before "
                "requesting duration compression"
            )
        if request.parent_narration_id != parent.narration_id or request.parent_full_text_sha256 != parent.full_text_sha256:
            raise NarrationAuthorityError("Planning revision request parent identity mismatch")
        parent_claim_ids = {
            str(value.get("fact_id") or value.get("claim_id") or "")
            for value in parent.required_claims
            if isinstance(value, Mapping)
            and str(value.get("fact_id") or value.get("claim_id") or "")
        }
        misclassified_additions = sorted(
            str(value.get("claim_id") or "")
            for value in request.facts_to_add
            if str(value.get("claim_id") or "") in parent_claim_ids
        )
        if misclassified_additions:
            raise NarrationAuthorityError(
                "Planning request facts_to_add already exist in canonical parent; "
                "use facts_to_preserve; claim_ids="
                + ",".join(misclassified_additions)
            )
        if not set(request.evidence_ids).issubset(set(evidence_ids)):
            raise NarrationAuthorityError("Planning revision request cites unknown evidence")
        known_unit_ids = {
            str(value.get("unit_id") or "") for value in parent.narration_units
        }
        known_chapter_ids = {
            str(value.get("chapter_id") or "") for value in parent.chapter_structure
        }
        if not set(request.target_unit_ids).issubset(known_unit_ids):
            raise NarrationAuthorityError(
                "Planning revision request targets an unknown narration unit"
            )
        if known_chapter_ids and not set(request.target_chapter_ids).issubset(
            known_chapter_ids
        ):
            raise NarrationAuthorityError(
                "Planning revision request targets an unknown narration chapter"
            )
        if request.scope != "full_document" and not (
            request.target_unit_ids or request.target_chapter_ids
        ):
            raise NarrationAuthorityError(
                "local Planning revision request has no bounded target"
            )
        if request.scope != "full_document" and not request.target_unit_ids:
            raise NarrationAuthorityError(
                "stable local narration revision requires explicit target_unit_ids"
            )
        if (
            mandatory_audience_units
            and request.scope != "full_document"
            and not set(mandatory_audience_units).issubset(
                set(request.target_unit_ids)
            )
        ):
            raise NarrationAuthorityError(
                "Planning revision request omitted audience-ready violation units: "
                + ",".join(
                    sorted(
                        set(mandatory_audience_units)
                        - set(request.target_unit_ids)
                    )
                )
            )
        for collection in (
            request.facts_to_preserve, request.facts_to_correct,
            request.facts_to_add, request.facts_to_remove,
        ):
            for fact in collection:
                if not set(fact.get("evidence_ids", ())).issubset(set(evidence_ids)):
                    raise NarrationAuthorityError(
                        "Planning fact constraint cites unknown evidence"
                    )
        return request

    def write(
        self, *, parent: CanonicalNarration, request: NarrationRevisionRequest,
        content_contract: Mapping[str, Any], evidence_pack: Sequence[Mapping[str, Any]],
        target_duration_seconds: float,
    ) -> tuple[NarrationPatchSet, str]:
        available_ids = {
            str(value.get("evidence_id") or value.get("qualified_id") or "")
            for value in evidence_pack
        }
        cited_evidence_ids = set(request.evidence_ids)
        for constraints in (
            request.facts_to_preserve, request.facts_to_correct,
            request.facts_to_add, request.facts_to_remove,
        ):
            for constraint in constraints:
                cited_evidence_ids.update(constraint.get("evidence_ids", ()))
        for fact in content_contract.get("must_preserve_facts", ()):
            if isinstance(fact, Mapping):
                cited_evidence_ids.update(
                    value for value in fact.get("evidence_refs", ())
                    if value in available_ids
                )
        missing_ids = cited_evidence_ids - available_ids
        if missing_ids:
            raise NarrationAuthorityError(
                "Writer revision cites unavailable evidence: "
                + ",".join(sorted(missing_ids))
            )
        if cited_evidence_ids:
            evidence_pack = tuple(
                value for value in evidence_pack
                if str(value.get("evidence_id") or value.get("qualified_id") or "")
                in cited_evidence_ids
            )
        if len(evidence_pack) > 256:
            raise NarrationAuthorityError(
                "Writer evidence scope exceeds 256 rows; Planning must select "
                "a bounded set of supporting evidence IDs"
            )
        valid_ids = tuple(
            str(value.get("evidence_id") or value.get("qualified_id") or "")
            for value in evidence_pack
            if str(value.get("evidence_id") or value.get("qualified_id") or "")
        )
        bound_units = validate_bound_narration_units(
            parent.full_text,
            parent.narration_units,
        )
        bound_by_id = {str(value["unit_id"]): value for value in bound_units}
        local_target_units: list[dict[str, Any]] = []
        if request.scope != "full_document":
            unknown_targets = [
                unit_id
                for unit_id in request.target_unit_ids
                if unit_id not in bound_by_id
            ]
            if unknown_targets:
                raise NarrationAuthorityError(
                    "Writer authority contains unknown narration units: "
                    + ",".join(unknown_targets)
                )
            local_target_units = [
                {
                    "unit_id": unit_id,
                    "start": int(bound_by_id[unit_id]["start"]),
                    "end": int(bound_by_id[unit_id]["end"]),
                    "text": str(bound_by_id[unit_id]["text"]),
                }
                for unit_id in request.target_unit_ids
            ]
        schema = patchset_schema(
            allow_full_document=request.full_rewrite_requested,
            full_document_parent_length=(
                len(parent.full_text) if request.full_rewrite_requested else None
            ),
            valid_evidence_ids=valid_ids,
            require_patch_evidence=True,
            allowed_target_unit_ids=(
                request.target_unit_ids
                if request.scope != "full_document"
                else ()
            ),
        )
        allowed_duration_delta = max(
            3.0,
            float(target_duration_seconds) * NARRATION_DURATION_TOLERANCE_RATIO,
        )
        language = narration_language(
            content_contract.get("project", {}).get("language"), parent.full_text
        )
        rate = spoken_units_per_second(language)
        accepted_character_count = {
            "minimum": int(
                round(
                    max(0.0, float(target_duration_seconds) - allowed_duration_delta)
                    * rate
                )
            ),
            "target": int(round(float(target_duration_seconds) * rate)),
            "maximum": int(
                round(
                    (float(target_duration_seconds) + allowed_duration_delta) * rate
                )
            ),
        }
        silent_production_constraints = [
            {
                "constraint_id": str(
                    value.get("fact_id") or value.get("claim_id") or ""
                ),
                "instruction": str(value.get("text") or ""),
            }
            for value in content_contract.get("production_constraints", ())
            if isinstance(value, Mapping) and str(value.get("text") or "").strip()
        ]
        parent_audience_audit = validate_audience_ready(parent.full_text)
        mandatory_fact_change_rows = [
            {
                "claim_id": str(value.get("claim_id") or ""),
                "required_change_kind": "add",
                "claim": str(value.get("claim") or ""),
                "evidence_ids": [
                    str(evidence_id)
                    for evidence_id in value.get("evidence_ids", ())
                    if str(evidence_id)
                ],
            }
            for value in request.facts_to_add
            if str(value.get("claim_id") or "")
        ]
        response = dict(self.backend.infer_json(
            task="autonomous_narration_writer_revision",
            system_prompt=WRITER_PROMPT,
            user_payload={
                "canonical_narration": parent.to_dict(),
                "revision_request": request.to_dict(),
                "mandatory_fact_change_rows": mandatory_fact_change_rows,
                "provenance_completion_gate": {
                    "required": bool(mandatory_fact_change_rows),
                    "rule": (
                        "Every mandatory_fact_change_rows claim_id must appear "
                        "exactly once in patches[].fact_changes with "
                        "change_kind=add and the listed evidence_ids."
                    ),
                    "missing_claim_ids_are_fatal": True,
                },
                "content_contract": dict(content_contract),
                "evidence_pack": [dict(v) for v in evidence_pack],
                "target_duration_seconds": float(target_duration_seconds),
                "language": language,
                "spoken_character_count_definition": spoken_unit_definition(language),
                "accepted_spoken_character_count": accepted_character_count,
                "accepted_effective_spoken_units": accepted_character_count,
                "maximum_spoken_sentence_effective_units": 42,
                "spoken_sentence_boundary_definition": "。！？!?" if language.casefold().startswith("zh") else ".!? (excluding decimals and abbreviations)",
                "sentence_length_must_be_satisfied_by_writer": True,
                "style_profile": "full_continuous_v1",
                "visual_beat_count_is_not_sentence_count": True,
                "silent_production_constraints": silent_production_constraints,
                "silent_constraint_removal_required": (
                    request.scope == "full_document"
                ),
                "audience_ready_forbidden_families": [
                    {
                        "family": "production_or_evidence_metadiscourse",
                        "instruction": (
                            "Do not narrate instructions, verification status, "
                            "evidence providers, shot selection, editing, prompts, "
                            "duration, language, or workflow."
                        ),
                    },
                    {
                        "family": "defensive_scope_disclaimer",
                        "instruction": (
                            "Do not defend the selection by saying it is not a "
                            "ranking, not all of a place/topic, not the whole "
                            "picture, or only a slice/example/entry. Express the "
                            "affirmative judgment and audience payoff directly."
                        ),
                    },
                ],
                "legacy_parent_production_metadiscourse": list(
                    parent_audience_audit.get(
                        "production_metadiscourse_diagnostics", ()
                    )
                ),
                "local_revision_authority": (
                    {
                        "revision_scope": "unit",
                        "coordinate_space": "absolute_parent_character_offsets",
                        "allowed_target_unit_ids": list(request.target_unit_ids),
                        "allowed_target_units": local_target_units,
                        "one_target_unit_per_patch": True,
                        "cross_unit_patch_forbidden": True,
                        "preserve_unauthorized_bytes_exactly": True,
                    }
                    if request.scope != "full_document"
                    else None
                ),
            }, response_schema=_provider_compatible_schema(schema),
        ))
        Draft202012Validator(schema).validate(response)
        response = _complete_full_document_addition_provenance(
            response,
            request=request,
            valid_evidence_ids=valid_ids,
        )
        Draft202012Validator(schema).validate(response)
        patchset = self._parse_patchset(
            response, parent=parent, writer="Narration Writer",
            request_id=request.request_id, scope=request.scope,
        )
        if request.scope != "full_document":
            allowed_units = set(request.target_unit_ids)
            unit_spans = {
                str(value.get("unit_id") or ""): (
                    int(value.get("start") or 0), int(value.get("end") or 0)
                )
                for value in parent.narration_units
            }
            for patch in patchset.patches:
                targets = set(patch.target_unit_ids)
                if allowed_units and (not targets or not targets.issubset(allowed_units)):
                    raise NarrationAuthorityError(
                        "Writer local patch escaped requested narration units"
                    )
                if targets and not any(
                    unit_spans[unit_id][0] <= patch.start <= patch.end
                    <= unit_spans[unit_id][1]
                    for unit_id in targets
                    if unit_id in unit_spans
                ):
                    target_spans = ",".join(
                        f"{unit_id}:{unit_spans[unit_id][0]}-{unit_spans[unit_id][1]}"
                        for unit_id in sorted(targets)
                        if unit_id in unit_spans
                    )
                    raise NarrationAuthorityError(
                        "Writer local patch span escaped its target unit: "
                        f"patch_id={patch.patch_id}; "
                        f"patch_span={patch.start}-{patch.end}; "
                        f"target_spans={target_spans or 'unknown'}"
                    )
        elif request.full_rewrite_requested and (
            len(patchset.patches) != 1
            or patchset.patches[0].start != 0
            or patchset.patches[0].end != len(parent.full_text)
        ):
            raise NarrationAuthorityError(
                "Writer full rewrite must be one complete-parent replacement patch"
            )
        requested_additions = {
            str(value.get("claim_id") or "") for value in request.facts_to_add
        }
        declared_additions = {
            str(value.get("claim_id") or "")
            for patch in patchset.patches
            for value in patch.fact_changes
            if str(value.get("change_kind") or "add") == "add"
        }
        if not requested_additions.issubset(declared_additions):
            raise NarrationAuthorityError(
                "Writer did not provenance every requested factual addition; "
                "missing_claim_ids="
                + ",".join(sorted(requested_additions - declared_additions))
            )
        if request.scope != "full_document":
            revised, rebound_units = apply_local_patchset_with_rebased_units(
                parent,
                patchset,
                allowed_target_unit_ids=request.target_unit_ids,
                valid_evidence_ids=valid_ids,
            )
            if request.duration_delta_required < 0.0:
                target_ids = set(request.target_unit_ids)
                original_units = sum(
                    spoken_units(str(value.get("text") or ""), language)
                    for value in parent.narration_units
                    if str(value.get("unit_id") or "") in target_ids
                )
                revised_units = sum(
                    spoken_units(str(value.get("text") or ""), language)
                    for value in rebound_units
                    if str(value.get("unit_id") or "") in target_ids
                )
                minimum_reduction = max(
                    1,
                    math.ceil(
                        abs(float(request.duration_delta_required))
                        * spoken_units_per_second(language)
                        * 0.60
                    ),
                )
                maximum_units = max(1, original_units - minimum_reduction)
                if revised_units > maximum_units:
                    raise NarrationAuthorityError(
                        "local narration compression insufficient: "
                        f"target_units={','.join(sorted(target_ids))}; "
                        f"original_spoken_units={original_units}; "
                        f"revised_spoken_units={revised_units}; "
                        f"maximum_spoken_units={maximum_units}"
                    )
        else:
            revised = apply_patchset(
                parent, patchset, valid_evidence_ids=valid_ids
            )
        return patchset, revised

    def finalize(
        self, *, writer_parent: CanonicalNarration, request_id: str,
        evidence_ids: Sequence[str], protected_entities: Sequence[str],
        allowed_target_unit_ids: Sequence[str] = (),
    ) -> tuple[NarrationPatchSet, str]:
        allowed_units = tuple(
            dict.fromkeys(
                str(value) for value in allowed_target_unit_ids if str(value)
            )
        )
        bound_units = validate_bound_narration_units(
            writer_parent.full_text, writer_parent.narration_units
        )
        bound_by_id = {str(value["unit_id"]): value for value in bound_units}
        unknown_allowed = [
            value for value in allowed_units if value not in bound_by_id
        ]
        if unknown_allowed:
            raise NarrationAuthorityError(
                "Naturalness Finalizer authority contains unknown units: "
                + ",".join(unknown_allowed)
            )
        schema = patchset_schema(
            allow_full_document=False,
            allow_fact_changes=False,
            allowed_target_unit_ids=allowed_units,
        )
        response = dict(self.backend.infer_json(
            task="autonomous_naturalness_finalizer",
            system_prompt=FINALIZER_PROMPT,
            user_payload={
                "writer_output": writer_parent.to_dict(),
                "language": narration_language(None, writer_parent.full_text),
                "spoken_unit_definition": spoken_unit_definition(narration_language(None, writer_parent.full_text)),
                "protected_entities": list(protected_entities),
                "protected_numbers": _numbers(writer_parent.full_text),
                "style_profile": "full_continuous_v1",
                "maximum_spoken_sentence_effective_units": 42,
                "sentence_bound_is_independent_of_visual_beat_count": True,
                "local_revision_authority": (
                    {
                        "revision_scope": "unit",
                        "allowed_target_unit_ids": list(allowed_units),
                        "allowed_target_units": [
                            {
                                "unit_id": unit_id,
                                "start": int(bound_by_id[unit_id]["start"]),
                                "end": int(bound_by_id[unit_id]["end"]),
                                "text": str(bound_by_id[unit_id]["text"]),
                            }
                            for unit_id in allowed_units
                        ],
                        "full_document_patch_forbidden": True,
                        "preserve_unauthorized_bytes_exactly": True,
                    }
                    if allowed_units
                    else None
                ),
            }, response_schema=_provider_compatible_schema(schema),
        ))
        Draft202012Validator(schema).validate(response)
        patchset = self._parse_patchset(
            response, parent=writer_parent, writer="Naturalness Finalizer",
            request_id=request_id,
            scope="unit" if allowed_units else "full_document",
        )
        if any(patch.fact_changes for patch in patchset.patches):
            raise NarrationAuthorityError(
                "Naturalness Finalizer cannot declare factual changes"
            )
        if allowed_units:
            final, _rebound_units = apply_local_patchset_with_rebased_units(
                writer_parent,
                patchset,
                allowed_target_unit_ids=allowed_units,
                valid_evidence_ids=evidence_ids,
            )
        else:
            final = apply_patchset(
                writer_parent, patchset, valid_evidence_ids=evidence_ids
            )
        if _numbers(final) != _numbers(writer_parent.full_text):
            raise NarrationAuthorityError("Naturalness Finalizer changed protected numbers")
        if any(value in writer_parent.full_text and value not in final for value in protected_entities):
            raise NarrationAuthorityError("Naturalness Finalizer removed a protected entity")
        return patchset, final

    def seal_writer_output(
        self, *, writer_parent: CanonicalNarration, request_id: str,
    ) -> tuple[NarrationPatchSet, str]:
        """Seal one complete Writer call without another prose-writing pass.

        The empty full-document patch set keeps the existing lineage and
        provenance contract intact while making the Writer output byte-exactly
        authoritative.  Audience, factual, duration and segmentation assurance
        still run afterward; this method deliberately performs no model call and
        has no authority to alter wording.
        """

        patchset = NarrationPatchSet(
            patchset_id=f"naturalness_read_only_seal_{request_id}",
            parent_narration_id=writer_parent.narration_id,
            parent_full_text_sha256=writer_parent.full_text_sha256,
            authoritative_writer="Naturalness Finalizer",
            triggered_by_request_id=request_id,
            revision_scope="full_document",
            patches=(),
            provenance={
                "mode": "read_only_writer_output_seal",
                "prose_model_call_performed": False,
                "writer_output_preserved_byte_exactly": True,
            },
        )
        return patchset, writer_parent.full_text

    def accept_sol_authored_content(
        self,
        *,
        final: CanonicalNarration,
        content_contract: Mapping[str, Any],
        evidence_pack: Sequence[Mapping[str, Any]],
        assurance_provider_fingerprint: str,
    ) -> dict[str, Any]:
        """Accept SOL-authored narration without a second factual truth gate.

        Evidence remains available to the later visual planner, which selects
        direct/contextual/attribution/bridge/optional support per visual beat.
        """

        bound_units = validate_bound_narration_units(
            final.full_text, final.narration_units
        )
        evidence_by_id = {
            str(value.get("evidence_id") or value.get("qualified_id") or ""): dict(
                value
            )
            for value in evidence_pack
            if str(value.get("evidence_id") or value.get("qualified_id") or "")
        }
        required_ids = [
            str(value.get("fact_id") or value.get("claim_id") or "")
            for value in content_contract.get("must_preserve_facts", ())
            if isinstance(value, Mapping)
            and str(value.get("fact_id") or value.get("claim_id") or "")
        ]
        return {
            "schema_version": "1.2.0-sol-authored-content-trust",
            "claims": [],
            "required_claim_coverage": [
                {
                    "claim_id": claim_id,
                    "status": "preserved",
                    "evidence_ids": [],
                    "basis": "sol_authored_canonical_content",
                }
                for claim_id in required_ids
            ],
            "unsupported_claim_count": 0,
            "omitted_required_claim_count": 0,
            "entity_number_consistency": {
                "protected_entities_preserved": True,
                "numbers_preserved": True,
                "gate_passed": True,
                "policy": "sol_authored_canonical_content",
            },
            "editorial_readiness": {
                "core_judgment_expressed": True,
                "meaningful_selection_or_contrast": True,
                "audience_payoff_clear": True,
                "neutral_catalogue_detected": False,
                "defensive_scope_disclaimer_detected": False,
                "gate_passed": True,
                "policy": "accepted_from_sol_narration_writer",
            },
            "gate_passed": True,
            "review_authority": (
                "sol_narration_writer_no_secondary_truth_review"
            ),
            "content_truth_policy": (
                "sol_authored_narration_trusted"
            ),
            "visual_evidence_policy": (
                "classified_separately_per_visual_beat"
            ),
            "final_narration_sha256": final.full_text_sha256,
            "assurance_policy_version": SOL_AUTHORED_CONTENT_TRUST_VERSION,
            "assurance_policy_fingerprint": (
                sol_authored_content_trust_fingerprint()
            ),
            "assurance_provider_fingerprint": assurance_provider_fingerprint,
            "content_contract_fingerprint": _canonical_json_sha256(
                dict(content_contract)
            ),
            "evidence_pack_fingerprint": _canonical_json_sha256(
                [evidence_by_id[value] for value in sorted(evidence_by_id)]
            ),
            "reviewed_units": [
                {
                    "unit_id": str(value["unit_id"]),
                    "text_sha256": text_sha256(str(value["text"])),
                }
                for value in bound_units
            ],
            "claim_assurance_records": [],
            "claim_cache": {
                "previous_report_present": False,
                "reused_claim_count": 0,
                "fresh_claim_count": 0,
                "reuse_granularity": "disabled",
            },
        }

    def assure(
        self, *, final: CanonicalNarration, content_contract: Mapping[str, Any],
        evidence_pack: Sequence[Mapping[str, Any]], protected_entities: Sequence[str],
        writer_parent_text: str,
        previous_factuality_report: Mapping[str, Any] | None = None,
        assurance_provider_fingerprint: str = "",
    ) -> dict[str, Any]:
        evidence_by_id = {
            str(value.get("evidence_id") or value.get("qualified_id") or ""): dict(
                value
            )
            for value in evidence_pack
            if str(value.get("evidence_id") or value.get("qualified_id") or "")
        }
        valid_evidence_ids = set(evidence_by_id)
        bound_units = validate_bound_narration_units(
            final.full_text, final.narration_units
        )
        bound_by_id = {
            str(value["unit_id"]): dict(value) for value in bound_units
        }
        policy_fingerprint = assurance_policy_fingerprint()
        provider_fingerprint = assurance_provider_fingerprint or _canonical_json_sha256(
            {
                "backend_type": type(self.backend).__qualname__,
                "backend_name": str(getattr(self.backend, "name", "")),
            }
        )
        contract_fingerprint = _canonical_json_sha256(dict(content_contract))
        schema = post_evidence_assurance_schema(
            valid_evidence_ids=tuple(sorted(valid_evidence_ids)),
            valid_unit_ids=tuple(bound_by_id),
        )
        response = dict(self.backend.infer_json(
            task="autonomous_narration_post_evidence_assurance",
            system_prompt=ASSURANCE_PROMPT,
            user_payload={
                "final_narration_sha256": final.full_text_sha256,
                "final_narration_body_for_read_only_review": final.full_text,
                "narration_units": [dict(value) for value in bound_units],
                "content_contract": dict(content_contract),
                "evidence_pack": [dict(value) for value in evidence_pack],
                "protected_entities": list(protected_entities),
                "protected_numbers": _numbers(writer_parent_text),
                "evidence_requirement_policy": {
                    "policy_version": ASSURANCE_POLICY_VERSION,
                    "policy_fingerprint": policy_fingerprint,
                    "semantic_evidence_requirement_decision_owner": (
                        "sol_read_only_assurance"
                    ),
                    "local_semantic_heuristics_enabled": False,
                    "available_evidence_requirements": [
                        "direct_evidence_required",
                        "contextual_support_allowed",
                    ],
                    "direct_requires_nonvisual_source_evidence": True,
                    "contextual_allows_relevant_noncontradictory_evidence": True,
                    "transcript_verbatim_match_required_for_contextual": False,
                    "visual_support_evaluated_separately": True,
                    "entity_mismatch_and_contradiction_fail": True,
                },
            },
            response_schema=_provider_compatible_schema(schema),
        ))
        Draft202012Validator(schema).validate(response)
        required_claim_ids = {
            str(value.get("fact_id") or value.get("claim_id") or "")
            for value in content_contract.get("must_preserve_facts", ())
            if isinstance(value, Mapping)
        }
        coverage_ids = {
            str(value.get("claim_id") or "")
            for value in response["required_claim_coverage"]
        }
        for section in ("claims", "required_claim_coverage"):
            for row in response[section]:
                if not set(row["evidence_ids"]).issubset(valid_evidence_ids):
                    raise NarrationAuthorityError(
                        "factual assurance cited an unknown evidence ID"
                    )
                if row["status"] in {"supported", "preserved"} and not row[
                    "evidence_ids"
                ]:
                    raise NarrationAuthorityError(
                        "supported assurance row is missing evidence provenance"
                    )
        reusable_records = _reusable_claim_records(
            previous_report=previous_factuality_report,
            bound_units=bound_units,
            evidence_by_id=evidence_by_id,
            policy_fingerprint=policy_fingerprint,
            provider_fingerprint=provider_fingerprint,
            content_contract_fingerprint=contract_fingerprint,
        )
        claims: list[dict[str, Any]] = []
        records: list[dict[str, Any]] = []
        for row in response["claims"]:
            source_unit_id = str(row["source_unit_id"])
            source_text = str(bound_by_id[source_unit_id]["text"])
            grounded_row = {
                **dict(row),
                "statement": _ground_assurance_statement(
                    str(row.get("statement") or ""),
                    source_text,
                ),
            }
            evidence_binding = _evidence_binding_fingerprint(
                tuple(str(value) for value in grounded_row["evidence_ids"]),
                evidence_by_id,
            )
            if not evidence_binding:
                raise NarrationAuthorityError(
                    "factual assurance claim has no stable evidence binding"
                )
            identity = {
                **grounded_row,
                "source_text_sha256": text_sha256(source_text),
                "evidence_binding_fingerprint": evidence_binding,
                "assurance_policy_fingerprint": policy_fingerprint,
                "assurance_provider_fingerprint": provider_fingerprint,
            }
            identity["claim_reuse_fingerprint"] = _claim_reuse_fingerprint(
                identity
            )
            prior = reusable_records.get(identity["claim_reuse_fingerprint"])
            if prior is not None:
                normalized = {
                    **grounded_row,
                    "status": "supported",
                    "verdict_basis": str(prior["verdict_basis"]),
                    "evidence_requirement": str(
                        prior["evidence_requirement"]
                    ),
                    "policy_adjustment": str(
                        prior.get("policy_adjustment") or ""
                    ),
                }
                reused = True
            else:
                normalized = _normalize_evidence_requirement_verdict(
                    grounded_row, evidence_by_id=evidence_by_id
                )
                reused = False
            claim = {
                **normalized,
                "reused_previous_verdict": reused,
            }
            record = {**identity, **claim}
            record["claim_fingerprint"] = _claim_record_fingerprint(record)
            claims.append(claim)
            records.append(record)
        unit_order = {
            str(value["unit_id"]): index for index, value in enumerate(bound_units)
        }
        paired = sorted(
            zip(claims, records),
            key=lambda value: (
                unit_order[str(value[0]["source_unit_id"])],
                str(value[0]["statement"]),
                tuple(str(item) for item in value[0]["evidence_ids"]),
            ),
        )
        claims = []
        records = []
        for index, (claim, record) in enumerate(paired, start=1):
            claim_id = f"claim_{index:03d}"
            claim = {**claim, "claim_id": claim_id}
            record = {**record, "claim_id": claim_id}
            claims.append(claim)
            records.append(record)
        unsupported = sum(value["status"] != "supported" for value in claims)
        omitted = sum(
            value["status"] not in {"preserved", "satisfied_out_of_band"}
            for value in response["required_claim_coverage"]
        ) + len(required_claim_ids - coverage_ids)
        consistency = dict(response["entity_number_consistency"])
        editorial = dict(response["editorial_readiness"])
        editorial_supporting_unit_ids = tuple(
            str(value) for value in editorial.get("supporting_unit_ids", ())
        )
        editorial_units_are_grounded = bool(editorial_supporting_unit_ids) and all(
            value in bound_by_id for value in editorial_supporting_unit_ids
        )
        editorial_gate = bool(
            editorial.get("core_judgment_expressed") is True
            and editorial.get("meaningful_selection_or_contrast") is True
            and editorial.get("audience_payoff_clear") is True
            and editorial.get("neutral_catalogue_detected") is False
            and editorial.get("defensive_scope_disclaimer_detected") is False
            and editorial_units_are_grounded
        )
        editorial = {
            **editorial,
            "supporting_unit_ids": list(editorial_supporting_unit_ids),
            "supporting_units_grounded": editorial_units_are_grounded,
            "model_reported_gate_passed": bool(editorial.get("gate_passed")),
            "gate_passed": editorial_gate,
            "policy_version": "editorial-point-of-view-v1",
        }
        deterministic_entities_preserved = all(
            value not in writer_parent_text or value in final.full_text
            for value in protected_entities
        )
        deterministic_numbers_preserved = _numbers(writer_parent_text) == _numbers(
            final.full_text
        )
        model_reported_summary = {
            "unsupported_claim_count": int(response["unsupported_claim_count"]),
            "omitted_required_claim_count": int(
                response["omitted_required_claim_count"]
            ),
            "entity_number_consistency": consistency,
            "editorial_readiness": dict(response["editorial_readiness"]),
            "gate_passed": bool(response["gate_passed"]),
        }
        gate = (
            unsupported == 0
            and omitted == 0
            and consistency.get("protected_entities_preserved") is True
            and consistency.get("numbers_preserved") is True
            and deterministic_entities_preserved
            and deterministic_numbers_preserved
            and editorial_gate
        )
        return {
            "schema_version": "1.1.0",
            **response,
            "claims": claims,
            "unsupported_claim_count": unsupported,
            "omitted_required_claim_count": omitted,
            "entity_number_consistency": {
                "protected_entities_preserved": deterministic_entities_preserved,
                "numbers_preserved": deterministic_numbers_preserved,
                "gate_passed": (
                    deterministic_entities_preserved
                    and deterministic_numbers_preserved
                ),
            },
            "editorial_readiness": editorial,
            "gate_passed": gate,
            "model_reported_summary": model_reported_summary,
            "review_authority": "read_only_no_text_write",
            "final_narration_sha256": final.full_text_sha256,
            "assurance_policy_version": ASSURANCE_POLICY_VERSION,
            "assurance_policy_fingerprint": policy_fingerprint,
            "assurance_provider_fingerprint": provider_fingerprint,
            "content_contract_fingerprint": contract_fingerprint,
            "evidence_pack_fingerprint": _canonical_json_sha256(
                [evidence_by_id[value] for value in sorted(evidence_by_id)]
            ),
            "reviewed_units": [
                {
                    "unit_id": str(value["unit_id"]),
                    "text_sha256": text_sha256(str(value["text"])),
                }
                for value in bound_units
            ],
            "claim_assurance_records": records,
            "claim_cache": {
                "previous_report_present": isinstance(
                    previous_factuality_report, Mapping
                ),
                "legacy_report_forced_cache_miss": bool(
                    isinstance(previous_factuality_report, Mapping)
                    and previous_factuality_report.get("schema_version") != "1.1.0"
                ),
                "reusable_prior_claim_count": len(reusable_records),
                "reused_claim_count": sum(
                    bool(value.get("reused_previous_verdict")) for value in claims
                ),
                "fresh_claim_count": sum(
                    not bool(value.get("reused_previous_verdict")) for value in claims
                ),
                "reuse_granularity": "claim",
                "reuse_requires_exact_claim_text_unit_evidence_policy_provider": True,
            },
        }

    @staticmethod
    def _parse_patchset(
        response: Mapping[str, Any], *, parent: CanonicalNarration, writer: str,
        request_id: str, scope: str,
    ) -> NarrationPatchSet:
        patches = tuple(NarrationPatch(
            patch_id=str(v["patch_id"]), operation=str(v["operation"]),
            parent_sha256=str(v["parent_sha256"]), start=int(v["start"]), end=int(v["end"]),
            text=str(v["text"]), target_span_ids=tuple(v["target_span_ids"]),
            target_unit_ids=tuple(v["target_unit_ids"]), evidence_ids=tuple(v["evidence_ids"]),
            fact_changes=tuple(dict(row) for row in v["fact_changes"]),
        ) for v in response["patches"])
        return NarrationPatchSet(
            patchset_id=str(response["patchset_id"]), parent_narration_id=parent.narration_id,
            parent_full_text_sha256=parent.full_text_sha256, authoritative_writer=writer,
            triggered_by_request_id=request_id, revision_scope=scope, patches=patches,
            provenance=dict(response["provenance"]),
        )


def canonical_from_text(
    text: str, *, narration_id: str = "canonical_narration_base",
    required_claims: Sequence[Mapping[str, Any]] = (), required_entities: Sequence[str] = (),
    chapter_structure: Sequence[Mapping[str, Any]] = (), parent_artifact: Mapping[str, Any] | None = None,
    narration_units: Sequence[Mapping[str, Any]] | None = None,
    language: str | None = None,
) -> CanonicalNarration:
    language = narration_language(language, text)
    parent_payload = dict(parent_artifact or {})
    bound_units = (
        validate_bound_narration_units(text, narration_units)
        if narration_units is not None
        else segment_losslessly(text, language=language)
    )
    return CanonicalNarration(
        narration_id=narration_id, full_text=text, style_profile="full_continuous_v1",
        chapter_structure=tuple(dict(v) for v in chapter_structure),
        narration_units=bound_units, required_claims=tuple(dict(v) for v in required_claims),
        required_entities=tuple(required_entities),
        estimated_duration_seconds=round(spoken_units(text, language) / spoken_units_per_second(language), 3),
        audience_ready=bool(validate_audience_ready(text)["gate_passed"]),
        parent_artifact=parent_payload,
        generation_provenance={
            "authoritative_writer": "Narration Writer",
            "source": str(
                parent_payload.get("artifact_kind") or "narration_writer"
            ),
        },
    )


def _units_overlapping_audience_diagnostics(
    parent: CanonicalNarration,
    report: Mapping[str, Any],
) -> tuple[str, ...]:
    """Bind deterministic audience-role diagnostics to Writer-editable units."""

    targets: list[str] = []
    diagnostics = report.get("production_metadiscourse_diagnostics", ())
    for unit in parent.narration_units:
        unit_id = str(unit.get("unit_id") or "")
        unit_start = int(unit.get("start") or 0)
        unit_end = int(unit.get("end") or 0)
        if unit_id and any(
            isinstance(row, Mapping)
            and int(row.get("start") or 0) < unit_end
            and int(row.get("end") or 0) > unit_start
            for row in diagnostics
        ):
            targets.append(unit_id)
    return tuple(dict.fromkeys(targets))


def _numbers(value: str) -> list[str]:
    import re
    return re.findall(r"\d+(?:\.\d+)?%?", value)
