from __future__ import annotations

import hashlib
import json
from typing import Any, Mapping, Sequence

from .project import NOT_AVAILABLE, ProjectSnapshot, iter_source_evidence, map_beats_to_chapters


STYLE_CARD = {
    "style_id": "spoken_documentary",
    "instruction": (
        "Restrained, concrete, coherent spoken documentary prose in the requested language. "
        "Use vivid detail and natural transitions, avoiding tourism advertising, standalone "
        "slogans, and repeated summaries. Write sentences that are comfortable to read aloud."
    ),
    "watch_phrases": [
        "it is worth mentioning",
        "the most unique experience",
        "as if",
        "set the stage",
        "not only ... but also",
        "whether ... or",
        "let us",
        "gradually understand",
        "where ancient meets modern",
        "unique charm",
        "unforgettable experience",
    ],
    "diagnostic_labels": [
        "cliche",
        "abstract",
        "list_like",
        "repetitive_pattern",
        "hard_transition",
        "written_not_spoken",
        "redundant_conclusion",
        "unsupported_claim",
        "sentence_fragment",
        "excessive_parallelism",
    ],
    "diagnostics_are": "advisory_signals_not_human_naturalness",
}


def stable_fingerprint(value: Any) -> str:
    payload = json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def _rows(value: Any) -> list[dict[str, Any]]:
    if not isinstance(value, list):
        return []
    return [dict(row) for row in value if isinstance(row, Mapping)]


def _beat_map(snapshot: ProjectSnapshot) -> dict[str, dict[str, Any]]:
    result = {str(row["beat_id"]): dict(row) for row in snapshot.beats}
    for row in _rows(snapshot.narrative_beats.get("beats")):
        beat_id = str(row.get("beat_id") or "")
        if beat_id:
            result.setdefault(beat_id, {}).update(row)
    return result


def _evidence_text_index(snapshot: ProjectSnapshot) -> dict[str, dict[str, Any]]:
    result: dict[str, dict[str, Any]] = {}
    for pack in iter_source_evidence(snapshot.project_dir):
        source_id = str(pack.get("source_id") or "")
        for segment in _rows(pack.get("segments")):
            segment_id = str(segment.get("segment_id") or "")
            if source_id and segment_id:
                result[f"{source_id}::{segment_id}"] = {
                    "reference": f"{source_id}::{segment_id}",
                    "source_id": source_id,
                    "kind": "source_transcript",
                    "text": str(segment.get("text") or segment.get("transcript") or "").strip()
                    or NOT_AVAILABLE,
                }
    return result


def _review_index(snapshot: ProjectSnapshot) -> dict[str, dict[str, Any]]:
    return {
        str(row.get("beat_id")): row
        for row in _rows(snapshot.beat_review.get("beats"))
        if row.get("beat_id")
    }


def build_content_contract(snapshot: ProjectSnapshot) -> dict[str, Any]:
    beat_rows = _beat_map(snapshot)
    evidence_rows = {
        str(row.get("beat_id")): row
        for row in _rows(snapshot.story_plan.get("beat_evidence"))
        if row.get("beat_id")
    }
    transcript_index = _evidence_text_index(snapshot)
    review_index = _review_index(snapshot)
    chapters = map_beats_to_chapters(snapshot)
    beat_to_chapter = {
        beat_id: chapter["chapter_id"]
        for chapter in chapters
        for beat_id in chapter["beat_ids"]
    }
    must_preserve: list[dict[str, Any]] = []
    evidence_references: list[dict[str, Any]] = []
    uncertain: list[dict[str, Any]] = []
    entities: dict[tuple[str, str], dict[str, Any]] = {}
    for ordered_beat in snapshot.beats:
        beat_id = str(ordered_beat["beat_id"])
        beat = beat_rows.get(beat_id, ordered_beat)
        routing = evidence_rows.get(beat_id, {})
        refs = [str(value) for value in routing.get("evidence_refs", ()) if str(value)]
        selected = _rows(review_index.get(beat_id, {}).get("selected_clips"))
        evidence_status = "evidence_not_available"
        if refs:
            evidence_status = "source_transcript_supported"
            for reference in refs:
                row = transcript_index.get(reference, {
                    "reference": reference,
                    "source_id": reference.split("::", 1)[0],
                    "kind": "source_transcript",
                    "text": NOT_AVAILABLE,
                })
                evidence_references.append({**row, "beat_id": beat_id})
        if selected:
            if evidence_status == "evidence_not_available":
                evidence_status = "visual_support_available"
            for clip in selected:
                evidence_references.append(
                    {
                        "reference": str(clip.get("qualified_shot_id") or NOT_AVAILABLE),
                        "source_id": str(clip.get("source_id") or NOT_AVAILABLE),
                        "kind": "selected_visual_shot",
                        "beat_id": beat_id,
                        "description": str(clip.get("shot_description") or NOT_AVAILABLE),
                        "semantic_score": clip.get("semantic_score", NOT_AVAILABLE),
                        "vlm_evidence": clip.get("vlm_evidence", NOT_AVAILABLE),
                        "entity_consistency": str(
                            clip.get("entity_consistency") or NOT_AVAILABLE
                        ),
                    }
                )
        must_preserve.append(
            {
                "fact_id": f"fact_{len(must_preserve) + 1:04d}",
                "beat_id": beat_id,
                "chapter_id": beat_to_chapter.get(beat_id, NOT_AVAILABLE),
                "text": str(ordered_beat["text"]),
                "claim_kind": str(beat.get("type") or NOT_AVAILABLE),
                "evidence_status": evidence_status,
                "evidence_refs": refs,
            }
        )
        if evidence_status == "evidence_not_available":
            uncertain.append(
                {
                    "beat_id": beat_id,
                    "statement": str(ordered_beat["text"]),
                    "policy": "preserve_existing_wording_but_do_not_add_specific_details",
                    "reason": "positive_evidence_not_available",
                }
            )
        entity_groups = beat.get("entities", {})
        if isinstance(entity_groups, Mapping):
            for kind in ("people", "locations", "events"):
                for value in entity_groups.get(kind, ()):
                    name = str(value).strip()
                    if name:
                        entities[(kind, name)] = {"name": name, "kind": kind}
        visual = beat.get("visual_requirements", {})
        if isinstance(visual, Mapping):
            for value in visual.get("required_entities", ()):
                name = str(value).strip()
                if name:
                    entities.setdefault(
                        ("visual_required", name),
                        {"name": name, "kind": "visual_required"},
                    )
            for value in visual.get("negative_constraints", ()):
                text = str(value).strip()
                if text:
                    uncertain.append(
                        {
                            "beat_id": beat_id,
                            "statement": text,
                            "policy": "forbidden_visual_or_identity_substitution",
                            "reason": "original_negative_constraint",
                        }
                    )
    editorial = snapshot.story_plan.get("editorial_brief")
    editorial_value = dict(editorial) if isinstance(editorial, Mapping) else NOT_AVAILABLE
    contract: dict[str, Any] = {
        "schema_version": "1.0.0",
        "contract_type": "narration_lab_content_contract",
        "project": {
            "folder_id": snapshot.folder_id,
            "project_id": snapshot.project_id,
            "brief": snapshot.brief or NOT_AVAILABLE,
            "language": snapshot.language,
            "target_duration_seconds": snapshot.target_duration_seconds,
            "production_style": snapshot.style,
        },
        "editorial_brief": editorial_value,
        "thesis": str(snapshot.story_plan.get("thesis") or NOT_AVAILABLE),
        "must_preserve_facts": must_preserve,
        "entities_and_places": sorted(entities.values(), key=lambda row: (row["kind"], row["name"])),
        "evidence_supported_expressions": [
            row for row in must_preserve if row["evidence_status"] != "evidence_not_available"
        ],
        "uncertain_or_forbidden_additions": uncertain,
        "evidence_references": evidence_references,
        "missing_field_policy": "emit_not_available_never_infer",
        "authoring_policy": {
            "preserve_core_facts_and_entities": True,
            "unsupported_new_facts_forbidden": True,
            "do_not_trade_important_facts_for_naturalness": True,
            "no_padding_or_synonym_repetition_for_duration": True,
        },
    }
    contract["fingerprint"] = stable_fingerprint(contract)
    return contract


def build_narrative_outline(snapshot: ProjectSnapshot, contract: Mapping[str, Any]) -> dict[str, Any]:
    beat_text = {str(row["beat_id"]): str(row["text"]) for row in snapshot.beats}
    chapters: list[dict[str, Any]] = []
    for row in map_beats_to_chapters(snapshot):
        chapters.append(
            {
                **row,
                "facts": [beat_text[beat_id] for beat_id in row["beat_ids"] if beat_id in beat_text],
                "continuity_role": (
                    "opening" if not chapters else "closing" if len(chapters) + 1 == len(snapshot.chapters) else "development"
                ),
            }
        )
    outline = {
        "schema_version": "1.0.0",
        "title": str(snapshot.story_plan.get("title") or NOT_AVAILABLE),
        "thesis": str(snapshot.story_plan.get("thesis") or NOT_AVAILABLE),
        "language": snapshot.language,
        "target_duration_seconds": snapshot.target_duration_seconds,
        "content_contract_fingerprint": contract["fingerprint"],
        "chapters": chapters,
        "ordering_source": "original_global_story_plan",
    }
    outline["fingerprint"] = stable_fingerprint(outline)
    return outline


def contract_for_prompt(contract: Mapping[str, Any]) -> dict[str, Any]:
    """Expose spoken claims and production constraints without visual bulk."""

    spoken = contract.get(
        "spoken_required_claims", contract["must_preserve_facts"]
    )
    constraints = contract.get("production_constraints", ())
    return {
        "fingerprint": contract["fingerprint"],
        "project": contract["project"],
        "thesis": contract["thesis"],
        "editorial_point_of_view": dict(
            contract.get("editorial_point_of_view") or {}
        ),
        "must_preserve_facts": spoken,
        "spoken_required_claims": spoken,
        "production_constraints": constraints,
        "entities_and_places": contract["entities_and_places"],
        "uncertain_or_forbidden_additions": contract["uncertain_or_forbidden_additions"],
        "authoring_policy": contract["authoring_policy"],
    }
