from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any, Mapping, Sequence

from auto_video.audio_intelligence.transcript_schema import Transcript

from .broll_schema import (
    BrollCandidate,
    BrollCandidateDocument,
    BrollCandidateSet,
    BrollRequestDocument,
)
from .edit_schema import EditDecisionDocument
from .narrative_schema import NarrativeBeatDocument
from .semantic_candidate_ranker import (
    SEMANTIC_RETRIEVAL_SCHEMA_VERSION,
    SemanticCandidateRanker,
    SemanticRetrievalCache,
    SemanticRetrievalDomainError,
    SemanticRetrievalError,
    StructuredJSONBackend,
    _CachedStructuredInvoker,
    _json_clone,
    _quality_score,
    _shot_transcript,
    _string_values,
    source_interval_overlap_ratio,
    transcript_duplicate_score,
    validate_representative_frame,
)


LOCAL_MEDIA_CATALOG_VERSION = "2.0.0"
BROLL_NEED_PROMPT_VERSION = "broll-need-generator-v4-hybrid-baseline"
BROLL_NEED_REQUEST_CONTRACT_VERSION = "broll-need-responses-chapter-batch-v2"
BROLL_RETRIEVER_NAME = "hierarchical-responses-broll-llm-vlm-v2.2"
MAX_BROLL_IMPROVEMENT_REQUESTS = 4
BROLL_NEED_CHAPTER_SIZE = 8
MAX_BROLL_NEED_USER_PAYLOAD_BYTES = 128 * 1024

BROLL_NEED_SYSTEM_PROMPT = (
    "You generate structured B-roll needs for an auditable documentary editing pipeline. "
    "Use only supplied beat and selected-shot evidence. Emit a request only when another "
    "visual is necessary to provide direct evidence, cover a duration gap, or avoid harmful "
    "repetition. A semantic assignment already passing support, quality, overlap, repetition, "
    "and total-duration constraints is complete and must not produce a B-roll request. A "
    "source_aligned_original baseline already provides complete safe duration coverage, but it "
    "may produce a quality-improvement request for relevant direct/contextual B-roll; its "
    "duration_needed must reflect only the proposed replacement span and may be zero when the "
    "request is evidentiary. Never imply that baseline is direct evidence. Use only supplied "
    "beat_id/current_shot_id pairs. Return at most four requests, prioritizing the largest "
    "evidence or repetition improvements. Never invent IDs."
)


def broll_need_response_schema() -> dict[str, Any]:
    return {
        "$schema": "https://json-schema.org/draft/2020-12/schema",
        "type": "object",
        "additionalProperties": False,
        "required": ["requests"],
        "properties": {
            "requests": {
                "type": "array",
                "maxItems": MAX_BROLL_IMPROVEMENT_REQUESTS,
                "items": {
                    "type": "object",
                    "additionalProperties": False,
                    "required": [
                        "request_id",
                        "beat_id",
                        "current_shot_id",
                        "visual_need",
                        "reason",
                        "constraints",
                    ],
                    "properties": {
                        "request_id": {"type": "string", "minLength": 1},
                        "beat_id": {"type": "string", "minLength": 1},
                        "current_shot_id": {"type": "string", "minLength": 1},
                        "visual_need": {"type": "string", "minLength": 1},
                        "reason": {"type": "string", "minLength": 1},
                        "constraints": {
                            "type": "object",
                            "additionalProperties": False,
                            "required": [
                                "required_entities",
                                "time_period",
                                "location",
                                "duration_needed",
                                "negative_constraints",
                            ],
                            "properties": {
                                "required_entities": {
                                    "type": "array",
                                    "items": {"type": "string", "minLength": 1},
                                },
                                "time_period": {"type": "string", "minLength": 1},
                                "location": {"type": "string", "minLength": 1},
                                "duration_needed": {"type": "number", "minimum": 0.0},
                                "negative_constraints": {
                                    "type": "array",
                                    "items": {"type": "string", "minLength": 1},
                                },
                            },
                        },
                    },
                },
            }
        },
    }


class LLMBrollNeedGenerator:
    name = "responses-broll-need-generator-v2"

    def __init__(
        self,
        *,
        backend: StructuredJSONBackend,
        cache_dir: Path | str,
        domain_attempts: int = 2,
    ) -> None:
        self.backend = backend
        self.audit_records: list[dict[str, Any]] = []
        self._invoker = _CachedStructuredInvoker(
            SemanticRetrievalCache(cache_dir),
            domain_attempts=domain_attempts,
            audit_records=self.audit_records,
        )

    def generate(
        self,
        narrative_beats: Mapping[str, Any] | NarrativeBeatDocument,
        shot_catalog: Mapping[str, Any],
        edit_decisions: Mapping[str, Any],
        *,
        user_instruction: str,
        source_edit_decisions: str,
    ) -> BrollRequestDocument:
        beats = (
            narrative_beats
            if isinstance(narrative_beats, NarrativeBeatDocument)
            else NarrativeBeatDocument.from_dict(narrative_beats)
        )
        decisions = EditDecisionDocument.from_dict(dict(edit_decisions))
        beat_by_id = {beat.beat_id: beat for beat in beats.beats}
        shot_by_id = _broll_context_shot_index(shot_catalog)
        allowed: dict[str, str] = {}
        assignments = _global_assignment_index(decisions.planner)
        fully_covered: set[str] = set()
        legally_covered: set[str] = set()
        decision_rows: list[dict[str, Any]] = []
        for decision in decisions.decisions:
            if decision.beat_id not in beat_by_id or decision.shot_id not in shot_by_id:
                raise ValueError("B-roll need input references unknown beat or shot")
            allowed[decision.beat_id] = decision.shot_id
            assignment = assignments.get(decision.beat_id)
            assigned_visuals = (
                assignment.get("selected_shots")
                if isinstance(assignment, Mapping)
                else None
            )
            allocated = sum(
                float(row.get("allocated_duration") or 0.0)
                for row in assigned_visuals
                if isinstance(row, Mapping)
            ) if isinstance(assigned_visuals, list) else 0.0
            baseline = bool(
                isinstance(assignment, Mapping)
                and (
                    assignment.get("source_aligned_baseline")
                    or assignment.get("option_kind") == "source_aligned_original"
                )
            )
            if (
                isinstance(assigned_visuals, list)
                and bool(assigned_visuals)
                and allocated + 1e-3 >= decision.duration_strategy.preferred_duration
            ):
                legally_covered.add(decision.beat_id)
            if (
                not baseline
                and allocated + 1e-3 >= decision.duration_strategy.preferred_duration
            ):
                fully_covered.add(decision.beat_id)
            decision_rows.append(
                {
                    "decision": decision.to_dict(),
                    "beat": beat_by_id[decision.beat_id].to_dict(),
                    "selected_shot": _compact_shot(shot_by_id[decision.shot_id]),
                    "global_visual_assignment": _json_clone(assignment) if assignment else None,
                    "source_aligned_baseline": baseline,
                }
            )
        beat_order = [beat.beat_id for beat in beats.beats]
        decision_by_beat = {
            str(row["decision"]["beat_id"]): row for row in decision_rows
        }
        chapter_ids = [
            beat_order[offset : offset + BROLL_NEED_CHAPTER_SIZE]
            for offset in range(0, len(beat_order), BROLL_NEED_CHAPTER_SIZE)
        ]
        narrative_plan = beats.to_dict()
        all_requests: list[dict[str, Any]] = []
        for chapter_index, chapter_beat_ids in enumerate(chapter_ids, start=1):
            chapter_rows = [
                decision_by_beat[beat_id]
                for beat_id in chapter_beat_ids
                if beat_id in decision_by_beat
            ]
            if not chapter_rows:
                continue
            chapter_set = set(chapter_beat_ids)
            chapter_allowed = {
                beat_id: shot_id
                for beat_id, shot_id in allowed.items()
                if beat_id in chapter_set
            }
            chapter_complete = fully_covered & chapter_set
            chapter_plan = _json_clone(narrative_plan)
            chapter_plan["beats"] = [
                _json_clone(row["beat"]) for row in chapter_rows
            ]
            payload = {
                "schema_version": SEMANTIC_RETRIEVAL_SCHEMA_VERSION,
                "prompt_version": BROLL_NEED_PROMPT_VERSION,
                "request_contract_version": BROLL_NEED_REQUEST_CONTRACT_VERSION,
                "chapter_id": f"chapter_{chapter_index:03d}",
                "chapter_count": len(chapter_ids),
                "user_instruction": str(user_instruction).strip(),
                "global_narrative_plan": chapter_plan,
                "allowed_current_shots_by_beat": chapter_allowed,
                "globally_complete_beat_ids": sorted(chapter_complete),
                "editing_decisions": chapter_rows,
            }
            _validate_broll_need_payload_size(payload)
            result = self._invoker.invoke(
                backend=self.backend,
                namespace="broll-needs-chapter-v2",
                task="broll_need_generation",
                prompt_version=BROLL_NEED_PROMPT_VERSION,
                system_prompt=BROLL_NEED_SYSTEM_PROMPT,
                user_payload=payload,
                response_schema=broll_need_response_schema(),
                candidate_ids=list(chapter_allowed.values()),
                domain_validator=lambda row, allowed=chapter_allowed, complete=chapter_complete: (
                    _validate_broll_need_domain(row, allowed, complete)
                ),
            )
            all_requests.extend(_json_clone(result["requests"]))
        merged_requests = _merge_broll_need_requests(
            all_requests,
            beat_order=beat_order,
            importance_by_beat={beat.beat_id: beat.importance for beat in beats.beats},
        )
        coverage_requirements = {
            str(row["request_id"]): (
                "optional_improvement"
                if str(row["beat_id"]) in legally_covered
                else "required_coverage"
            )
            for row in merged_requests
        }
        document = BrollRequestDocument.from_dict(
            {
                "schema_version": "1.0.0",
                "source_edit_decisions": source_edit_decisions,
                "detector": {
                    "name": self.name,
                    "prompt_version": BROLL_NEED_PROMPT_VERSION,
                    "request_contract_version": BROLL_NEED_REQUEST_CONTRACT_VERSION,
                    "chapter_size": BROLL_NEED_CHAPTER_SIZE,
                    "chapter_count": len(chapter_ids),
                    "coverage_requirement_policy": "hybrid-coverage-aware-v1",
                    "coverage_requirements": coverage_requirements,
                    "cache_hits": self._invoker.cache_hits,
                    "cache_misses": self._invoker.cache_misses,
                    "audit_records": [_json_clone(row) for row in self.audit_records],
                    "fallback_used": False,
                },
                "requests": merged_requests,
            }
        )
        return document


def _validate_broll_need_payload_size(payload: Mapping[str, Any]) -> int:
    byte_count = len(
        json.dumps(
            dict(payload),
            ensure_ascii=False,
            sort_keys=True,
            separators=(",", ":"),
        ).encode("utf-8")
    )
    if byte_count > MAX_BROLL_NEED_USER_PAYLOAD_BYTES:
        raise ValueError(
            "B-roll need Responses user payload exceeds the chapter contract: "
            f"{byte_count}>{MAX_BROLL_NEED_USER_PAYLOAD_BYTES}"
        )
    return byte_count


def _merge_broll_need_requests(
    requests: Sequence[Mapping[str, Any]],
    *,
    beat_order: Sequence[str],
    importance_by_beat: Mapping[str, float],
) -> list[dict[str, Any]]:
    """Deterministically deduplicate chapter results and retain four global needs."""

    position = {beat_id: index for index, beat_id in enumerate(beat_order)}
    unique: dict[tuple[str, str, str], dict[str, Any]] = {}
    for raw in requests:
        row = _json_clone(raw)
        beat_id = str(row.get("beat_id") or "")
        current_shot_id = str(row.get("current_shot_id") or "")
        visual_need = " ".join(str(row.get("visual_need") or "").casefold().split())
        key = (beat_id, current_shot_id, visual_need)
        unique.setdefault(key, row)

    def priority(row: Mapping[str, Any]) -> tuple[float, float, int, str]:
        constraints = row.get("constraints")
        duration = (
            float(constraints.get("duration_needed", 0.0))
            if isinstance(constraints, Mapping)
            else 0.0
        )
        beat_id = str(row.get("beat_id") or "")
        return (
            -duration,
            -float(importance_by_beat.get(beat_id, 0.0)),
            position.get(beat_id, len(position)),
            str(row.get("request_id") or ""),
        )

    selected = sorted(unique.values(), key=priority)[:MAX_BROLL_IMPROVEMENT_REQUESTS]
    for index, row in enumerate(selected, start=1):
        row["request_id"] = f"broll_request_{index:04d}"
    return selected


def build_semantic_local_media_catalog(
    shot_catalog: Mapping[str, Any],
    transcript: Mapping[str, Any] | Transcript,
) -> dict[str, Any]:
    transcript_doc = (
        transcript if isinstance(transcript, Transcript) else Transcript.from_dict(transcript)
    )
    source_video = str(shot_catalog.get("source_video") or "").strip()
    source_duration = _number(shot_catalog.get("source_duration"), "source_duration")
    if not source_video or source_duration <= 0:
        raise ValueError("semantic local media catalog requires source identity and duration")
    assets: list[dict[str, Any]] = []
    for shot_id, shot in _shot_index(shot_catalog).items():
        start = _number(shot.get("start_time"), f"{shot_id}.start_time")
        end = _number(shot.get("end_time"), f"{shot_id}.end_time")
        if start < 0 or end <= start or end > source_duration + 1e-3:
            raise ValueError(f"semantic local media asset {shot_id} has invalid bounds")
        frames = shot.get("frames")
        if not isinstance(frames, list):
            raise ValueError(f"semantic local media asset {shot_id} requires frames")
        representative = next(
            (
                row
                for row in frames
                if isinstance(row, Mapping) and row.get("position") == "middle"
            ),
            next((row for row in frames if isinstance(row, Mapping)), None),
        )
        if not isinstance(representative, Mapping):
            raise ValueError(f"semantic local media asset {shot_id} has no frame")
        frame_path = Path(str(representative.get("path") or "")).expanduser().resolve()
        validate_representative_frame(frame_path)
        transcript_text, segment_ids = _shot_transcript(transcript_doc, start, end)
        entities = shot.get("entities") if isinstance(shot.get("entities"), Mapping) else {}
        quality = shot.get("quality") if isinstance(shot.get("quality"), Mapping) else {}
        assets.append(
            {
                "source": source_video,
                "asset_id": shot_id,
                "description": str(
                    shot.get("visual_description") or shot.get("scene_type") or shot_id
                ),
                "duration": round(end - start, 6),
                "license": "unknown",
                "metadata": {
                    "source_id": source_video,
                    "start_time": start,
                    "end_time": end,
                    "transcript": transcript_text,
                    "transcript_segment_ids": segment_ids,
                    "entities": _json_clone(entities),
                    "actions": _string_values(shot.get("actions")),
                    "scene_type": str(shot.get("scene_type") or "unknown"),
                    "time_period": str(shot.get("time_period") or "unknown"),
                    "ocr_text": str(shot.get("ocr_text") or ""),
                    "quality": _json_clone(quality),
                    "quality_score": _quality_score(quality),
                    "visual_confidence": _number(
                        shot.get("confidence", 0.0), f"{shot_id}.confidence"
                    ),
                    "representative_frame": str(frame_path),
                    "source_kind": "active_shot_catalog",
                    "semantic_candidate_eligible": True,
                },
            }
        )
    for shot_id, shot in _baseline_only_context_shots(shot_catalog).items():
        start = _number(shot.get("start_time"), f"{shot_id}.start_time")
        end = _number(shot.get("end_time"), f"{shot_id}.end_time")
        transcript_text, segment_ids = _shot_transcript(
            transcript_doc,
            start,
            end,
        )
        assets.append(
            {
                "source": source_video,
                "asset_id": shot_id,
                "description": (
                    "Unverified source-aligned original visual retained only as "
                    "synchronized baseline context."
                ),
                "duration": round(end - start, 6),
                "license": "unknown",
                "metadata": {
                    "source_id": source_video,
                    "start_time": start,
                    "end_time": end,
                    "transcript": transcript_text,
                    "transcript_segment_ids": segment_ids,
                    "entities": {},
                    "actions": [],
                    "scene_type": "unknown",
                    "time_period": "unknown",
                    "ocr_text": "",
                    "quality": {},
                    "quality_score": 0.0,
                    "visual_confidence": 0.0,
                    "representative_frame": "",
                    "source_kind": "baseline_only_excluded_visual",
                    "context_only": True,
                    "semantic_candidate_eligible": False,
                    "direct_visual_evidence": False,
                },
            }
        )
    return {
        "schema_version": LOCAL_MEDIA_CATALOG_VERSION,
        "source_catalog_version": str(shot_catalog.get("schema_version") or "unknown"),
        "source_video": source_video,
        "source_duration": source_duration,
        "assets": assets,
    }


class SemanticBrollRetriever:
    name = BROLL_RETRIEVER_NAME

    def __init__(self, ranker: SemanticCandidateRanker) -> None:
        self.ranker = ranker

    def retrieve(
        self,
        requests: BrollRequestDocument,
        media_catalog: Mapping[str, Any],
        *,
        user_instruction: str,
        narrative_beats: Mapping[str, Any] | NarrativeBeatDocument,
        selected_shot_ids: Sequence[str],
        top_k: int,
        source_requests: str,
    ) -> BrollCandidateDocument:
        if top_k <= 0:
            raise ValueError("semantic B-roll top_k must be positive")
        beats = (
            narrative_beats
            if isinstance(narrative_beats, NarrativeBeatDocument)
            else NarrativeBeatDocument.from_dict(narrative_beats)
        )
        beat_by_id = {beat.beat_id: beat for beat in beats.beats}
        assets = _asset_index(media_catalog)
        selected = _selected_asset_evidence(selected_shot_ids, assets)
        candidate_sets: list[BrollCandidateSet] = []
        dispositions: list[dict[str, Any]] = []
        requirements = _broll_coverage_requirements(requests)
        for request in requests.requests:
            if request.beat_id not in beat_by_id:
                raise ValueError(f"B-roll request references unknown beat {request.beat_id}")
            candidates, hard_rejected = _filter_broll_assets(
                assets,
                request=request,
                selected=selected,
                source_duration=float(media_catalog["source_duration"]),
                ranker=self.ranker,
            )
            requirement = requirements[request.request_id]
            result = self.ranker.rank_query(
                query_id=f"broll:{request.request_id}",
                query_context={
                    "user_instruction": str(user_instruction).strip(),
                    "global_narrative_plan": beats.to_dict(),
                    "current_section_or_beat": beat_by_id[request.beat_id].to_dict(),
                    "structured_broll_need": request.to_dict(),
                    "already_selected_shots": [_json_clone(row) for row in selected],
                    "hard_filter_rejections": hard_rejected,
                },
                candidates=candidates,
                top_k=top_k,
                allow_empty=requirement == "optional_improvement",
            )
            rows: list[BrollCandidate] = []
            for ranking in result["ranked_candidates"]:
                asset_id = str(ranking["shot_id"])
                asset = assets[asset_id]
                metadata = dict(asset["metadata"])
                metadata["semantic_ranking"] = _json_clone(ranking)
                rows.append(
                    BrollCandidate(
                        source=str(asset["source"]),
                        asset_id=asset_id,
                        description=str(asset["description"]),
                        duration=float(asset["duration"]),
                        license=str(asset["license"]),
                        metadata=metadata,
                        confidence=float(ranking["score"]),
                    )
                )
            if not rows:
                dispositions.append(
                    {
                        "request_id": request.request_id,
                        "beat_id": request.beat_id,
                        "coverage_requirement": requirement,
                        "status": "skipped_no_match",
                        "retained_hybrid_option": True,
                        "retained_current_shot_id": request.current_shot_id,
                        "candidate_count": 0,
                        "rejections": {
                            "llm": _json_clone(
                                result.get("llm_rejected_candidates", [])
                            ),
                            "vlm": _json_clone(
                                result.get("vlm_rejected_candidates", [])
                            ),
                            "global_constraints": _json_clone(
                                result.get("global_constraint_rejections", [])
                            ),
                        },
                    }
                )
                continue
            primary = assets[rows[0].asset_id]
            selected.append(_asset_evidence(primary))
            dispositions.append(
                {
                    "request_id": request.request_id,
                    "beat_id": request.beat_id,
                    "coverage_requirement": requirement,
                    "status": "matched",
                    "retained_hybrid_option": True,
                    "retained_current_shot_id": request.current_shot_id,
                    "candidate_count": len(rows),
                }
            )
            candidate_sets.append(
                BrollCandidateSet(
                    request_id=request.request_id,
                    beat_id=request.beat_id,
                    current_shot_id=request.current_shot_id,
                    visual_need=request.visual_need,
                    reason=request.reason,
                    constraints=request.constraints,
                    candidates=tuple(rows),
                )
            )
        return BrollCandidateDocument(
            requests=tuple(candidate_sets),
            source_requests=source_requests,
            retriever={
                "name": self.name,
                "schema_version": SEMANTIC_RETRIEVAL_SCHEMA_VERSION,
                "ranker": self.ranker.identity(),
                "top_k": top_k,
                "cache_hits": self.ranker.cache_hits,
                "cache_misses": self.ranker.cache_misses,
                "audit_records": [_json_clone(row) for row in self.ranker.audit_records],
                "request_dispositions": dispositions,
                "optional_improvement_skipped_no_match_count": sum(
                    row["status"] == "skipped_no_match"
                    and row["coverage_requirement"] == "optional_improvement"
                    for row in dispositions
                ),
                "required_coverage_request_count": sum(
                    row["coverage_requirement"] == "required_coverage"
                    for row in dispositions
                ),
                "embedding_call_count": 0,
                "fallback_used": False,
            },
        )


def _broll_coverage_requirements(
    requests: BrollRequestDocument,
) -> dict[str, str]:
    raw = requests.detector.get("coverage_requirements")
    mapping = raw if isinstance(raw, Mapping) else {}
    output: dict[str, str] = {}
    for request in requests.requests:
        value = str(mapping.get(request.request_id) or "required_coverage")
        if value not in {"optional_improvement", "required_coverage"}:
            raise ValueError(
                f"unsupported B-roll coverage requirement for {request.request_id}: {value}"
            )
        output[request.request_id] = value
    return output


def _global_assignment_index(
    planner: Mapping[str, Any],
) -> dict[str, dict[str, Any]]:
    rows = planner.get("global_visual_assignments")
    if not isinstance(rows, list):
        return {}
    output: dict[str, dict[str, Any]] = {}
    for row in rows:
        if not isinstance(row, Mapping):
            continue
        beat_id = str(row.get("beat_id") or "")
        if beat_id and beat_id not in output:
            output[beat_id] = dict(row)
    return output


def _validate_broll_need_domain(
    payload: Mapping[str, Any],
    allowed: Mapping[str, str],
    fully_covered: set[str] | frozenset[str] = frozenset(),
) -> None:
    rows = payload.get("requests")
    if not isinstance(rows, list):
        raise SemanticRetrievalDomainError("B-roll needs require requests")
    if len(rows) > MAX_BROLL_IMPROVEMENT_REQUESTS:
        raise SemanticRetrievalDomainError("B-roll improvement request cap exceeded")
    request_ids: list[str] = []
    beat_ids: list[str] = []
    for row in rows:
        if not isinstance(row, Mapping):
            raise SemanticRetrievalDomainError("B-roll need entries must be objects")
        request_id = str(row.get("request_id") or "")
        beat_id = str(row.get("beat_id") or "")
        shot_id = str(row.get("current_shot_id") or "")
        if beat_id not in allowed:
            raise SemanticRetrievalDomainError(f"unknown B-roll beat_id: {beat_id}")
        if shot_id != allowed[beat_id]:
            raise SemanticRetrievalDomainError(
                f"B-roll current_shot_id mismatch for {beat_id}: {shot_id}"
            )
        if beat_id in fully_covered:
            raise SemanticRetrievalDomainError(
                f"B-roll request is forbidden for globally complete beat {beat_id}"
            )
        constraints = row.get("constraints")
        if not isinstance(constraints, Mapping):
            raise SemanticRetrievalDomainError("B-roll constraints must be an object")
        for field_name in ("required_entities", "negative_constraints"):
            values = constraints.get(field_name)
            if not isinstance(values, list):
                raise SemanticRetrievalDomainError(
                    f"B-roll {field_name} must be an array"
                )
            normalized = [str(value) for value in values]
            if len(normalized) != len(set(normalized)):
                raise SemanticRetrievalDomainError(
                    f"duplicate B-roll {field_name} values"
                )
        request_ids.append(request_id)
        beat_ids.append(beat_id)
    if len(request_ids) != len(set(request_ids)):
        raise SemanticRetrievalDomainError("duplicate B-roll request_id values")
    if len(beat_ids) != len(set(beat_ids)):
        raise SemanticRetrievalDomainError("duplicate B-roll beat_id values")


def _filter_broll_assets(
    assets: Mapping[str, Mapping[str, Any]],
    *,
    request: Any,
    selected: Sequence[Mapping[str, Any]],
    source_duration: float,
    ranker: SemanticCandidateRanker,
) -> tuple[list[dict[str, Any]], list[dict[str, str]]]:
    accepted: list[dict[str, Any]] = []
    rejected: list[dict[str, str]] = []
    for asset_id, asset in assets.items():
        metadata = asset["metadata"]
        reason: str | None = None
        start = float(metadata["start_time"])
        end = float(metadata["end_time"])
        duration = float(asset["duration"])
        if metadata.get("semantic_candidate_eligible") is False:
            reason = "context-only baseline visual is not a semantic B-roll candidate"
        elif asset_id == request.current_shot_id:
            reason = "candidate is the current shot"
        elif start < 0 or end <= start or end > source_duration + 1e-3:
            reason = "candidate source interval is out of bounds"
        elif duration + 1e-3 < float(request.constraints.duration_needed):
            reason = "candidate is shorter than the required B-roll duration"
        elif float(metadata.get("quality_score", 0.0)) < ranker.config.minimum_quality_score:
            reason = "candidate quality is below the hard threshold"
        elif float(metadata.get("visual_confidence", 0.0)) < ranker.config.minimum_visual_confidence:
            reason = "candidate catalog visual confidence is below the hard threshold"
        elif _violates_negative_constraints(asset, request.constraints.negative_constraints):
            reason = "candidate matches a prohibited B-roll constraint"
        if reason is None:
            evidence = _asset_evidence(asset)
            for prior in selected:
                if evidence["source_id"] == prior["source_id"]:
                    overlap = source_interval_overlap_ratio(
                        evidence["source_start"],
                        evidence["source_end"],
                        float(prior["source_start"]),
                        float(prior["source_end"]),
                    )
                    if overlap >= ranker.config.source_overlap_ratio:
                        reason = (
                            f"candidate overlaps selected source interval {prior['shot_id']}"
                        )
                        break
                duplicate = transcript_duplicate_score(
                    str(evidence.get("transcript") or ""),
                    str(prior.get("transcript") or ""),
                )
                if (
                    evidence.get("transcript")
                    and prior.get("transcript")
                    and duplicate >= ranker.config.transcript_duplicate_ratio
                ):
                    reason = f"candidate transcript duplicates selected {prior['shot_id']}"
                    break
        if reason:
            rejected.append({"shot_id": asset_id, "reason": reason})
        else:
            accepted.append(_ranker_asset_candidate(asset))
    if not accepted:
        raise SemanticRetrievalError(
            f"B-roll request {request.request_id} has no candidates after hard constraints; "
            "no legacy retrieval fallback is permitted"
        )
    accepted.sort(
        key=lambda row: (
            str(row["source_id"]),
            float(row["source_start"]),
            str(row["shot_id"]),
        )
    )
    _attach_asset_overlap(accepted)
    return accepted, rejected


def _ranker_asset_candidate(asset: Mapping[str, Any]) -> dict[str, Any]:
    metadata = asset["metadata"]
    entities = metadata.get("entities") if isinstance(metadata.get("entities"), Mapping) else {}
    return {
        "shot_id": str(asset["asset_id"]),
        "source_id": str(metadata["source_id"]),
        "source_start": float(metadata["start_time"]),
        "source_end": float(metadata["end_time"]),
        "duration": float(asset["duration"]),
        "transcript": str(metadata.get("transcript") or ""),
        "ocr": str(metadata.get("ocr_text") or ""),
        "vlm_description": str(asset["description"]),
        "people": _string_values(entities.get("people")),
        "entities": _json_clone(entities),
        "objects": _string_values(entities.get("objects")),
        "actions": _string_values(metadata.get("actions")),
        "location": _string_values(entities.get("locations")),
        "scene_type": str(metadata.get("scene_type") or "unknown"),
        "quality": _json_clone(metadata.get("quality") or {}),
        "quality_score": float(metadata.get("quality_score", 0.0)),
        "visual_confidence": float(metadata.get("visual_confidence", 0.0)),
        "previous_usage": 0,
        "candidate_source_overlap": [],
        "_representative_frame": str(metadata["representative_frame"]),
    }


def _attach_asset_overlap(rows: list[dict[str, Any]]) -> None:
    for row in rows:
        overlaps: list[dict[str, Any]] = []
        for other in rows:
            if row is other or row["source_id"] != other["source_id"]:
                continue
            ratio = source_interval_overlap_ratio(
                float(row["source_start"]),
                float(row["source_end"]),
                float(other["source_start"]),
                float(other["source_end"]),
            )
            if ratio > 0:
                overlaps.append(
                    {"shot_id": other["shot_id"], "overlap_ratio": round(ratio, 6)}
                )
        row["candidate_source_overlap"] = overlaps


def _selected_asset_evidence(
    selected_shot_ids: Sequence[str], assets: Mapping[str, Mapping[str, Any]]
) -> list[dict[str, Any]]:
    output: list[dict[str, Any]] = []
    seen: set[str] = set()
    for raw in selected_shot_ids:
        shot_id = str(raw)
        if shot_id in seen:
            continue
        if shot_id not in assets:
            raise ValueError(f"selected B-roll context references unknown shot {shot_id}")
        output.append(_asset_evidence(assets[shot_id]))
        seen.add(shot_id)
    return output


def _asset_evidence(asset: Mapping[str, Any]) -> dict[str, Any]:
    metadata = asset["metadata"]
    return {
        "shot_id": str(asset["asset_id"]),
        "source_id": str(metadata["source_id"]),
        "source_start": float(metadata["start_time"]),
        "source_end": float(metadata["end_time"]),
        "transcript": str(metadata.get("transcript") or ""),
    }


def _violates_negative_constraints(
    asset: Mapping[str, Any], constraints: Sequence[str]
) -> bool:
    if not constraints:
        return False
    metadata = asset["metadata"]
    text = " ".join(
        [
            str(asset.get("description") or ""),
            str(metadata.get("transcript") or ""),
            str(metadata.get("ocr_text") or ""),
            str(metadata.get("scene_type") or ""),
            *[str(value) for value in metadata.get("actions", [])],
        ]
    ).casefold()
    return any(str(value).strip().casefold() in text for value in constraints if str(value).strip())


def _asset_index(catalog: Mapping[str, Any]) -> dict[str, Mapping[str, Any]]:
    if catalog.get("schema_version") != LOCAL_MEDIA_CATALOG_VERSION:
        raise ValueError("unsupported semantic local media catalog schema_version")
    rows = catalog.get("assets")
    if not isinstance(rows, list):
        raise ValueError("semantic local media catalog requires assets")
    output: dict[str, Mapping[str, Any]] = {}
    for row in rows:
        if not isinstance(row, Mapping):
            raise ValueError("semantic local media assets must be objects")
        asset_id = str(row.get("asset_id") or "")
        metadata = row.get("metadata")
        if not asset_id or asset_id in output or not isinstance(metadata, Mapping):
            raise ValueError("semantic local media assets require unique IDs and metadata")
        output[asset_id] = row
    return output


def _shot_index(catalog: Mapping[str, Any]) -> dict[str, Mapping[str, Any]]:
    rows = catalog.get("shots")
    if not isinstance(rows, list):
        raise ValueError("shot catalog requires shots")
    output: dict[str, Mapping[str, Any]] = {}
    for row in rows:
        if not isinstance(row, Mapping):
            raise ValueError("shot catalog entries must be objects")
        shot_id = str(row.get("shot_id") or "")
        if not shot_id or shot_id in output:
            raise ValueError("shot catalog requires unique shot IDs")
        output[shot_id] = row
    return output


def _broll_context_shot_index(
    catalog: Mapping[str, Any],
) -> dict[str, Mapping[str, Any]]:
    output = _shot_index(catalog)
    for shot_id, row in _baseline_only_context_shots(catalog).items():
        if shot_id in output:
            raise ValueError(
                f"B-roll context shot {shot_id} is both active and baseline-only"
            )
        output[shot_id] = row
    return output


def _baseline_only_context_shots(
    catalog: Mapping[str, Any],
) -> dict[str, Mapping[str, Any]]:
    analysis = catalog.get("analysis")
    errors = (
        analysis.get("analysis_errors")
        if isinstance(analysis, Mapping)
        else None
    )
    if not isinstance(errors, list):
        return {}
    source_duration = _number(
        catalog.get("source_duration"),
        "source_duration",
    )
    output: dict[str, Mapping[str, Any]] = {}
    for value in errors:
        if (
            not isinstance(value, Mapping)
            or value.get("source_aligned_baseline_eligible") is not True
        ):
            continue
        shot_id = str(value.get("shot_id") or "")
        start = _number(value.get("source_start"), f"{shot_id}.source_start")
        end = _number(value.get("source_end"), f"{shot_id}.source_end")
        image_hash = str(value.get("image_hash") or "")
        if (
            not shot_id
            or shot_id in output
            or len(image_hash) != 64
            or value.get("disposition") != "conservative_exclude"
            or value.get("semantic_candidate_eligible") is not False
            or value.get("direct_visual_evidence") is not False
            or start < 0
            or end <= start
            or end > source_duration + 1e-3
        ):
            raise ValueError("B-roll baseline-only context identity is invalid")
        output[shot_id] = {
            "shot_id": shot_id,
            "start_time": start,
            "end_time": end,
            "duration": round(end - start, 6),
            "visual_description": (
                "Unverified source-aligned original visual retained only as "
                "synchronized baseline context."
            ),
            "entities": {},
            "actions": [],
            "scene_type": "unknown",
            "ocr_text": "",
            "time_period": "unknown",
            "confidence": 0.0,
            "quality": {},
            "baseline_only_excluded_visual": True,
            "semantic_candidate_eligible": False,
            "direct_visual_evidence": False,
            "image_hash": image_hash,
        }
        frames = _baseline_only_context_frames(
            catalog,
            shot_id,
            start=start,
            end=end,
        )
        if frames:
            output[shot_id]["frames"] = frames
    return output


def _baseline_only_context_frames(
    catalog: Mapping[str, Any],
    shot_id: str,
    *,
    start: float,
    end: float,
) -> list[dict[str, Any]]:
    frame_directories: set[Path] = set()
    for shot in catalog.get("shots", []):
        if not isinstance(shot, Mapping):
            continue
        for frame in shot.get("frames", []):
            if not isinstance(frame, Mapping) or not frame.get("path"):
                continue
            frame_directories.add(
                Path(str(frame["path"])).expanduser().resolve().parent
            )
    for directory in sorted(frame_directories, key=str):
        rows = [
            {
                "position": position,
                "timestamp": round(timestamp, 3),
                "path": str(
                    (directory / f"{shot_id}_{position}.jpg").resolve()
                ),
            }
            for position, timestamp in (
                ("beginning", start),
                ("middle", start + (end - start) / 2.0),
                ("ending", end),
            )
        ]
        if all(Path(str(row["path"])).is_file() for row in rows):
            return rows
    return []


def _compact_shot(shot: Mapping[str, Any]) -> dict[str, Any]:
    return {
        key: _json_clone(shot.get(key))
        for key in (
            "shot_id",
            "start_time",
            "end_time",
            "duration",
            "visual_description",
            "entities",
            "actions",
            "scene_type",
            "ocr_text",
            "time_period",
            "confidence",
            "quality",
            "baseline_only_excluded_visual",
            "semantic_candidate_eligible",
            "direct_visual_evidence",
        )
    }


def _number(value: Any, label: str) -> float:
    if isinstance(value, bool) or value is None:
        raise ValueError(f"{label} must be numeric")
    try:
        result = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{label} must be numeric") from exc
    if not math.isfinite(result):
        raise ValueError(f"{label} must be finite")
    return result
