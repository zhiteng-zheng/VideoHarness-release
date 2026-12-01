"""Traceable execution diagnostics for the existing editorial/planning APIs.

These observations are not factual or visual evidence. No action, support grade,
model, response contract, or budget is selected by this module.
"""
from __future__ import annotations

import copy
import hashlib
import re
from pathlib import Path
from typing import Any, Mapping, Sequence

from auto_video.multi_source.editing.common import fingerprint, load_json
from auto_video.shot_intelligence.narrative_schema import NarrativeBeatDocument

POLICY = "source-gap-visual-diagnostic-handoff-v1"
GUIDANCE = (
    "\nSource-gap visual context contains current execution diagnostics, not "
    "factual sources or permission to accept footage. Read the actual visual "
    "contract and exact candidate rejection reasons together with the accepted "
    "editorial intent. A fact supported by a transcript does not establish the "
    "visible identity of an artifact. Conversely, a factual narration does not "
    "automatically require literal footage of its evidence source. Decide the "
    "appropriate existing support grade from the user request and narration; "
    "do not impose universal direct proof, invent identities, or treat a rejected "
    "candidate as accepted. Preserve all existing gates and budgets. Only Writer "
    "may change prose under its existing authority; locked planning must keep "
    "the accepted narration exact and change only its authorized visual plan.\n"
)


def build_visual_gap_context(
    output: Path | str, *, request_fingerprint: str,
    gaps: Sequence[Mapping[str, Any]], parent_sha256: str | None = None,
) -> dict[str, Any] | None:
    """Bind bounded, beat-specific rejects to one complete current pool."""
    root = Path(output)
    names = ("visual_beats.json", "visual_beat_source_routing.json",
             "multi_source_manifest.json", "beat_candidate_pools.json",
             "canonical_narration_final.json", "request.json")
    if not all((root / name).is_file() for name in names):
        return None
    raw_visual, routing, corpus, pool, canonical, request = (
        load_json(root / name) for name in names)
    visual = NarrativeBeatDocument.from_dict(raw_visual)
    visual_fp = fingerprint(visual.to_dict())
    if (pool.get("fingerprint") != fingerprint({
            k: v for k, v in pool.items() if k != "fingerprint"})
            or routing.get("fingerprint") != fingerprint({
                k: v for k, v in routing.items() if k != "fingerprint"})
            or corpus.get("fingerprint") != fingerprint({
                k: v for k, v in corpus.items() if k != "fingerprint"})
            or canonical.get("full_text_sha256") != hashlib.sha256(
                canonical["full_text"].encode("utf-8")).hexdigest()
            or pool.get("narrative_beats_fingerprint") != visual_fp
            or pool.get("routing_plan_fingerprint") != routing.get("fingerprint")
            or pool.get("corpus_fingerprint") != corpus.get("corpus_fingerprint")
            or (parent_sha256 is not None
                and canonical.get("full_text_sha256") != parent_sha256)):
        return None
    from .schema import AutonomousEditRequest
    if AutonomousEditRequest.from_dict(request).fingerprint != request_fingerprint:
        return None
    by_pool = {row["beat_id"]: row for row in pool["pools"]}
    wanted: dict[str, set[str] | None] = {}
    for gap in gaps:
        parent = str(gap.get("beat_id") or "")
        if not parent:
            continue
        ids = gap.get("visual_beat_ids")
        wanted[parent] = {str(x) for x in ids} if ids else None
    rows = []
    for beat, raw in zip(visual.beats, raw_visual["beats"]):
        parent = beat.narration_unit_id
        if parent not in wanted and beat.beat_id not in wanted:
            continue
        allowed = wanted.get(parent, wanted.get(beat.beat_id))
        if allowed is not None and beat.beat_id not in allowed:
            continue
        candidate_pool = by_pool.get(beat.beat_id)
        if candidate_pool is None:
            continue
        rejects, counts = [], {}
        for candidate in candidate_pool["candidates"]:
            if (candidate.get("candidate_status") != "rejected"
                    or not candidate.get("rejection_reasons")):
                continue
            source = candidate["source_id"]
            if counts.get(source, 0) >= 2:
                continue
            counts[source] = counts.get(source, 0) + 1
            rejects.append({key: copy.deepcopy(candidate.get(key)) for key in (
                "qualified_shot_id", "source_id", "source_start", "source_end",
                "candidate_status", "rejection_reasons")})
            if len(rejects) == 12:
                break
        rows.append({
            "beat_id": beat.beat_id, "narration_unit_id": parent,
            "current_visual_contract": {key: copy.deepcopy(raw.get(key)) for key in (
                "text", "type", "visual_support_requirement", "visual_requirements",
                "atomic_visual_contract", "evidence_requirement")},
            "accepted_candidate_count": candidate_pool["accepted_candidate_count"],
            "rejected_candidate_count": candidate_pool["rejected_candidate_count"],
            "sampled_candidate_rejections": rejects,
            "sampling": "native order; at most two per source and twelve per beat",
        })
    if not rows:
        return None
    result = {
        "policy": POLICY, "request_fingerprint": request_fingerprint,
        "parent_full_text_sha256": canonical["full_text_sha256"],
        "candidate_pool_fingerprint": pool["fingerprint"],
        "visual_beats_fingerprint": visual_fp,
        "routing_plan_fingerprint": pool["routing_plan_fingerprint"],
        "corpus_fingerprint": pool["corpus_fingerprint"],
        "diagnostics_are_factual_or_visual_evidence": False,
        "affected_visual_beats": rows,
    }
    result["fingerprint"] = fingerprint(result)
    return result


def accepted_source_gap_route_context(
    output: Path | str, *, request_fingerprint: str,
    result: Mapping[str, Any], checkpoint_dir: Path | str | None = None,
) -> dict[str, Any] | None:
    """Forward the exact authenticated decision behind a reviewed Writer result."""
    root = Path(output)
    revision = result["planning_revision_request"]
    key = str((revision.get("provenance") or {}).get("input_fingerprint") or "")
    if not re.fullmatch(r"[0-9a-f]{64}", key):
        return None
    directories = [root / "edit_source_gap_revisions", root / "planning_source_gap_revisions"]
    if checkpoint_dir is not None:
        directories.insert(0, Path(checkpoint_dir))
    for directory in directories:
        path = directory / key / "authority.json"
        if not path.is_file():
            continue
        saved = load_json(path)
        if (saved.get("fingerprint") != fingerprint({
                k: v for k, v in saved.items() if k != "fingerprint"})
                or saved.get("result") != result
                or saved["input_identity"].get("request") != request_fingerprint
                or saved["input_identity"].get("parent_sha256")
                != revision["parent_full_text_sha256"]
                or saved["decision"]["target_unit_ids"] != revision["target_unit_ids"]):
            raise ValueError("source-gap route context authority identity mismatch")
        current = load_json(root / "canonical_narration_final.json")
        current_sha = current.get("full_text_sha256")
        accepted_sha = result["canonical_narration_final"]["full_text_sha256"]
        gaps = saved["input_identity"]["gaps"]
        # Accepted Writer output can have a new visual decomposition. Its parent
        # scope stays exact, while historical child IDs no longer identify it.
        if current_sha == accepted_sha:
            gaps = [{k: v for k, v in gap.items() if k != "visual_beat_ids"}
                    for gap in gaps]
        diagnosis = (build_visual_gap_context(root,
            request_fingerprint=request_fingerprint,
            gaps=gaps, parent_sha256=current_sha)
            if current_sha in {revision["parent_full_text_sha256"], accepted_sha}
            else None)
        payload = {
            "policy": POLICY, "request_fingerprint": request_fingerprint,
            "authority_fingerprint": saved["fingerprint"],
            "accepted_decision": copy.deepcopy(saved["decision"]),
            "writer_parent_full_text_sha256": revision["parent_full_text_sha256"],
            "accepted_narration_sha256": result["canonical_narration_final"]["full_text_sha256"],
            "current_visual_gap_diagnosis": diagnosis,
            "diagnostics_are_factual_or_visual_evidence": False,
        }
        payload["fingerprint"] = fingerprint(payload)
        return payload
    return None


def current_material_gap_context(
    output: Path | str, *, request_fingerprint: str,
    gaps: Sequence[Mapping[str, Any]],
) -> dict[str, Any] | None:
    """Pair the current rejection with the intent of its accepted narration.

    Ordinary material feedback may use this new input while preserving its own
    existing action schema, validation, request ledger, and reassessment budget.
    """
    root = Path(output)
    diagnosis = build_visual_gap_context(root,
        request_fingerprint=request_fingerprint, gaps=gaps)
    if diagnosis is None:
        return None
    revision_path = root / "planning_revision_request.json"
    if not revision_path.is_file():
        return None
    revision = load_json(revision_path)
    key = str((revision.get("provenance") or {}).get("input_fingerprint") or "")
    if not re.fullmatch(r"[0-9a-f]{64}", key):
        return None
    current = load_json(root / "canonical_narration_final.json")
    for folder in ("edit_source_gap_revisions", "planning_source_gap_revisions"):
        path = root / folder / key / "authority.json"
        if not path.is_file():
            continue
        saved = load_json(path)
        if saved.get("result", {}).get("canonical_narration_final") != current:
            continue
        accepted = accepted_source_gap_route_context(root,
            request_fingerprint=request_fingerprint, result=saved["result"])
        if accepted is None:
            continue
        payload = {**accepted, "current_visual_gap_diagnosis": diagnosis}
        payload.pop("fingerprint", None)
        payload["fingerprint"] = fingerprint(payload)
        return payload
    return None
