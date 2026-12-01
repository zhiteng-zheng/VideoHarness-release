from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from typing import Any, Mapping

from auto_video.audio_intelligence.alignment import visual_grounding_score
from auto_video.shot_intelligence.narrative_schema import NarrativeBeat
from auto_video.vlm_critic.interface import VLMCritic

from .production_reasoning import ClipReasoningBackend
from .schemas.models import (
    EditingDecision,
    EditingDecisionDocument,
    EvidenceRecord,
    evidence,
)
from .state import EditingAgentState
from .tools import EditingAgentTools


@dataclass(frozen=True)
class PlannerConfig:
    minimum_replacement_improvement: float = 0.05
    minimum_candidate_score: float = 0.20


class MultimodalEditingPlanner:
    """Auditable deterministic reasoning baseline over multimodal agent evidence."""

    name = "multimodal-editing-planner-v1"

    def __init__(
        self,
        config: PlannerConfig | None = None,
        *,
        reasoning_backend: ClipReasoningBackend | None = None,
    ) -> None:
        self.config = config or PlannerConfig()
        self.reasoning_backend = reasoning_backend
        if reasoning_backend is not None:
            self.name = f"multimodal-editing-planner-production:{reasoning_backend.model_name}"

    def plan(
        self,
        state: EditingAgentState,
        *,
        vlm_critic: VLMCritic | None = None,
    ) -> tuple[EditingDecisionDocument, EditingAgentState]:
        state.validate()
        if (
            self.reasoning_backend is not None
            and vlm_critic is not None
            and callable(getattr(self.reasoning_backend, "decide_batch", None))
            and callable(getattr(vlm_critic, "evaluate_batch", None))
        ):
            return self._plan_production_batched(state, vlm_critic)
        tools = EditingAgentTools(state)
        beats = {beat.beat_id: beat for beat in state.narrative_beats.beats}
        repairs = {repair.clip_id: repair for repair in state.repair_report.repairs}
        decisions: list[EditingDecision] = []
        for clip in state.timeline.clips:
            beat = beats.get(clip.beat_id)
            if beat is None:
                raise ValueError(f"timeline clip references unknown beat {clip.beat_id}")
            critic_result = tools.query_critic(clip.clip_id)
            issues = critic_result["issues"]
            requirement = _visual_requirement(beat)
            records = _base_evidence(state, clip, beat, issues)
            current_shot = _try_inspect(tools, clip.asset_id)
            current_grounding = visual_grounding_score(beat, current_shot)
            if current_shot is not None:
                records.append(
                    evidence(
                        "shot_catalog",
                        clip.asset_id,
                        "current clip visual grounding against the beat requirement",
                        current_grounding,
                    )
                )
            current_grounding, records = _apply_vlm_if_available(
                tools,
                vlm_critic,
                current_shot,
                requirement,
                clip.asset_id,
                current_grounding,
                records,
            )
            repair = repairs.get(clip.clip_id)
            action, candidate, target_duration, reasoning, confidence = self._reason_clip(
                tools,
                clip,
                beat,
                issues,
                repair,
                requirement,
                current_grounding,
                records,
                vlm_critic,
            )
            decision = EditingDecision(
                decision_id=_decision_id(
                    state.fingerprint,
                    clip.clip_id,
                    action,
                    candidate,
                    target_duration,
                    records,
                ),
                action=action,
                target_clip=clip.clip_id,
                reasoning=reasoning,
                visual_requirement=requirement,
                confidence=round(confidence, 6),
                evidence=tuple(records),
                candidate_asset=candidate,
                target_duration=target_duration,
            )
            decision.validate()
            tools.request_repair(
                clip.clip_id,
                decision.action,
                candidate_asset=decision.candidate_asset,
                reason=decision.reasoning,
            )
            tools.propose_timeline_update(decision)
            decisions.append(decision)
        final_state = tools.state
        document = EditingDecisionDocument(
            agent=self.name,
            state_fingerprint=state.fingerprint,
            decisions=tuple(decisions),
            tool_trace=tuple(item.to_dict() for item in final_state.tool_history),
        )
        document.validate()
        return document, final_state

    def _plan_production_batched(
        self,
        state: EditingAgentState,
        vlm_critic: VLMCritic,
    ) -> tuple[EditingDecisionDocument, EditingAgentState]:
        tools = EditingAgentTools(state)
        beats = {beat.beat_id: beat for beat in state.narrative_beats.beats}
        repairs = {repair.clip_id: repair for repair in state.repair_report.repairs}
        contexts: list[dict[str, Any]] = []
        vlm_requests: list[dict[str, Any]] = []
        for clip in state.timeline.clips:
            beat = beats.get(clip.beat_id)
            if beat is None:
                raise ValueError(f"timeline clip references unknown beat {clip.beat_id}")
            issues = tools.query_critic(clip.clip_id)["issues"]
            requirement = _visual_requirement(beat)
            records = _base_evidence(state, clip, beat, issues)
            current_shot = _try_inspect(tools, clip.asset_id)
            current_grounding = visual_grounding_score(beat, current_shot)
            if current_shot is not None:
                records.append(
                    evidence(
                        "shot_catalog",
                        clip.asset_id,
                        "current clip visual grounding against the beat requirement",
                        current_grounding,
                    )
                )
            repair = repairs.get(clip.clip_id)
            search = tools.search_visual_evidence(
                requirement,
                exclude_assets=[clip.asset_id],
                top_k=3,
            )
            candidate_rows = list(search.get("candidates") or [])
            if repair is not None and repair.action == "replace" and repair.candidate_asset:
                candidate_rows.insert(
                    0,
                    {
                        "asset_id": repair.candidate_asset,
                        "score": 1.0,
                        "source": "repair_plan",
                    },
                )
            candidates: list[dict[str, Any]] = []
            seen: set[str] = set()
            for raw in candidate_rows:
                asset_id = str(raw.get("asset_id") or "")
                if not asset_id or asset_id in seen or asset_id == clip.asset_id:
                    continue
                seen.add(asset_id)
                shot = _try_inspect(tools, asset_id)
                if shot is None:
                    continue
                candidates.append(
                    {
                        "asset_id": asset_id,
                        "retrieval_score": float(raw.get("score") or 0.0),
                        "shot": shot,
                        "fallback_grounding": visual_grounding_score(beat, shot),
                    }
                )
                if len(candidates) >= 3:
                    break
            visual_items = [
                {
                    "asset_id": clip.asset_id,
                    "shot": current_shot,
                    "fallback_grounding": current_grounding,
                    "kind": "current",
                },
                *[{**row, "kind": "candidate"} for row in candidates],
            ]
            for visual in visual_items:
                shot = visual.get("shot")
                frame = _representative_frame(shot) if isinstance(shot, Mapping) else ""
                if not frame:
                    continue
                request_id = f"{clip.clip_id}::{visual['asset_id']}"
                visual["vlm_request_id"] = request_id
                vlm_requests.append(
                    {
                        "request_id": request_id,
                        "image_or_frame": frame,
                        "text_requirement": requirement,
                    }
                )
            contexts.append(
                {
                    "clip": clip,
                    "beat": beat,
                    "issues": issues,
                    "repair": repair,
                    "requirement": requirement,
                    "records": records,
                    "visual_items": visual_items,
                }
            )
        if not vlm_requests:
            raise ValueError("production Editing Agent has no real frames for batch VLM")
        vlm_results = vlm_critic.evaluate_batch(vlm_requests, batch_size=12)
        reasoning_payloads: list[dict[str, Any]] = []
        for context in contexts:
            clip = context["clip"]
            records = context["records"]
            grounded_candidates: list[dict[str, Any]] = []
            current_grounding = 0.0
            for visual in context["visual_items"]:
                score = float(visual["fallback_grounding"])
                request_id = visual.get("vlm_request_id")
                if request_id:
                    result = vlm_results[str(request_id)]
                    result.validate()
                    tools.record_vlm_critic(
                        _representative_frame(visual["shot"]),
                        context["requirement"],
                        result.to_dict(),
                        backend=vlm_critic.name,
                    )
                    score = result.grounding_score
                    records.append(
                        evidence(
                            "vlm_critic",
                            str(visual["asset_id"]),
                            result.explanation,
                            score,
                        )
                    )
                if visual["kind"] == "current":
                    current_grounding = score
                else:
                    records.append(
                        evidence(
                            "shot_catalog",
                            str(visual["asset_id"]),
                            "production candidate grounding against the beat requirement",
                            score,
                        )
                    )
                    grounded_candidates.append(
                        {
                            "asset_id": str(visual["asset_id"]),
                            "retrieval_score": float(
                                visual.get("retrieval_score") or 0.0
                            ),
                            "vlm_grounding_score": score,
                        }
                    )
            context["current_grounding"] = current_grounding
            context["grounded_candidates"] = grounded_candidates
            reasoning_payloads.append(
                {
                    "target_clip": clip.clip_id,
                    "clip": clip.to_dict(),
                    "beat": context["beat"].to_dict(),
                    "visual_requirement": context["requirement"],
                    "critic_issues": context["issues"],
                    "repair_proposal": (
                        context["repair"].to_dict()
                        if context["repair"] is not None
                        else None
                    ),
                    "current_vlm_grounding_score": current_grounding,
                    "candidate_assets": grounded_candidates,
                    "evidence": [item.to_dict() for item in records],
                }
            )
        model_rows = self.reasoning_backend.decide_batch(
            reasoning_payloads,
            batch_size=12,
        )
        return self._finalize_batched_decisions(
            state,
            tools,
            contexts,
            model_rows,
        )

    def _finalize_batched_decisions(
        self,
        state: EditingAgentState,
        tools: EditingAgentTools,
        contexts: list[dict[str, Any]],
        model_rows: list[Mapping[str, Any]],
    ) -> tuple[EditingDecisionDocument, EditingAgentState]:
        if len(model_rows) != len(contexts):
            raise ValueError("Editing Agent batch decision coverage is incomplete")
        decisions: list[EditingDecision] = []
        for context, model_result in zip(contexts, model_rows):
            clip = context["clip"]
            if str(model_result.get("target_clip") or "") != clip.clip_id:
                raise ValueError("Editing Agent batch decision target mismatch")
            action = str(model_result.get("action") or "").casefold()
            candidate = str(model_result.get("candidate_asset") or "").strip() or None
            target = model_result.get("target_duration")
            target_duration = float(target) if target is not None else None
            reasoning = str(model_result.get("reasoning") or "").strip()
            confidence = float(model_result.get("confidence"))
            allowed_candidates = {
                row["asset_id"] for row in context["grounded_candidates"]
            }
            if action == "replace" and candidate not in allowed_candidates:
                raise ValueError(
                    "production Editing Agent selected a non-inspected candidate"
                )
            if action == "extend" and candidate != clip.asset_id:
                raise ValueError(
                    "production Editing Agent extension must use the current asset"
                )
            if action == "shorten" and (
                candidate is not None
                or target_duration is None
                or target_duration >= clip.duration
            ):
                raise ValueError("production Editing Agent emitted an invalid shorten decision")
            if action == "keep" and (
                candidate is not None or target_duration is not None
            ):
                raise ValueError(
                    "production Editing Agent keep must not carry mutation fields"
                )
            if action in {"replace", "extend"} and target_duration is not None:
                raise ValueError("target_duration is allowed only for shorten")
            if action not in {"replace", "extend", "shorten", "keep"}:
                raise ValueError(
                    f"production Editing Agent emitted unsupported action {action}"
                )
            records = context["records"]
            records.append(
                evidence(
                    "tool",
                    self.reasoning_backend.name,
                    reasoning,
                    confidence,
                )
            )
            decision = EditingDecision(
                decision_id=_decision_id(
                    state.fingerprint,
                    clip.clip_id,
                    action,
                    candidate,
                    target_duration,
                    records,
                ),
                action=action,
                target_clip=clip.clip_id,
                reasoning=reasoning,
                visual_requirement=context["requirement"],
                confidence=round(confidence, 6),
                evidence=tuple(records),
                candidate_asset=candidate,
                target_duration=target_duration,
            )
            decision.validate()
            tools.request_repair(
                clip.clip_id,
                decision.action,
                candidate_asset=decision.candidate_asset,
                reason=decision.reasoning,
            )
            tools.propose_timeline_update(decision)
            decisions.append(decision)
        final_state = tools.state
        document = EditingDecisionDocument(
            agent=f"{self.name}:chapter-batched-v1",
            state_fingerprint=state.fingerprint,
            decisions=tuple(decisions),
            tool_trace=tuple(item.to_dict() for item in final_state.tool_history),
        )
        document.validate()
        return document, final_state

    def _reason_clip(
        self,
        tools: EditingAgentTools,
        clip: Any,
        beat: NarrativeBeat,
        issues: list[dict[str, Any]],
        repair: Any,
        requirement: str,
        current_grounding: float,
        records: list[EvidenceRecord],
        vlm_critic: VLMCritic | None,
    ) -> tuple[str, str | None, float | None, str, float]:
        if self.reasoning_backend is not None:
            return self._reason_clip_with_model(
                tools,
                clip,
                beat,
                issues,
                repair,
                requirement,
                current_grounding,
                records,
                vlm_critic,
            )
        issue_types = {str(issue.get("type") or "") for issue in issues}
        replacement_issue = bool(
            issue_types
            & {"semantic_mismatch", "missing_evidence", "quality_issue", "visual_repetition"}
        )
        if replacement_issue:
            preferred_asset = (
                repair.candidate_asset
                if repair is not None and repair.action == "replace"
                else None
            )
            candidate = self._candidate(
                tools,
                beat,
                requirement,
                clip.asset_id,
                preferred_asset,
                records,
                vlm_critic,
            )
            if candidate is not None:
                asset_id, candidate_grounding = candidate
                improvement = candidate_grounding - current_grounding
                if (
                    candidate_grounding >= self.config.minimum_candidate_score
                    and improvement >= self.config.minimum_replacement_improvement
                ):
                    reasoning = (
                        f"Replace {clip.asset_id} with {asset_id}: critic issue types "
                        f"{sorted(issue_types)} are grounded by a candidate improvement of "
                        f"{improvement:.3f}. RepairExecutor must validate the proposal."
                    )
                    confidence = min(1.0, 0.55 + 0.35 * candidate_grounding + 0.10 * improvement)
                    return "replace", asset_id, None, reasoning, confidence
            return (
                "keep",
                None,
                None,
                "Keep the current clip because no inspected candidate demonstrated a safe "
                "grounding improvement; unresolved critic evidence remains explicit.",
                max(0.25, 0.65 * current_grounding),
            )
        if "duration_shortfall" in issue_types:
            candidate_asset = (
                repair.candidate_asset
                if repair is not None and repair.action == "extend"
                else clip.asset_id
            )
            if candidate_asset == clip.asset_id:
                records.append(
                    evidence(
                        "repair",
                        clip.clip_id,
                        "duration shortfall can be proposed as a same-asset extension",
                        0.75,
                    )
                )
                return (
                    "extend",
                    clip.asset_id,
                    None,
                    "Extend the current asset to address critic duration_shortfall; "
                    "RepairExecutor must validate unused source bounds.",
                    0.75,
                )
        return (
            "keep",
            None,
            None,
            "Keep the clip: critic and inspected evidence do not justify a material edit.",
            min(1.0, 0.55 + 0.35 * current_grounding),
        )

    def _reason_clip_with_model(
        self,
        tools: EditingAgentTools,
        clip: Any,
        beat: NarrativeBeat,
        issues: list[dict[str, Any]],
        repair: Any,
        requirement: str,
        current_grounding: float,
        records: list[EvidenceRecord],
        vlm_critic: VLMCritic | None,
    ) -> tuple[str, str | None, float | None, str, float]:
        if vlm_critic is None:
            raise ValueError("production Editing Agent requires a real VLM critic")
        search = tools.search_visual_evidence(
            requirement,
            exclude_assets=[clip.asset_id],
            top_k=3,
        )
        candidates: list[dict[str, Any]] = []
        seen: set[str] = set()
        candidate_rows = list(search.get("candidates") or [])
        if repair is not None and repair.action == "replace" and repair.candidate_asset:
            candidate_rows.insert(
                0,
                {"asset_id": repair.candidate_asset, "score": 1.0, "source": "repair_plan"},
            )
        for row in candidate_rows:
            asset_id = str(row.get("asset_id") or "")
            if not asset_id or asset_id in seen or asset_id == clip.asset_id:
                continue
            seen.add(asset_id)
            shot = _try_inspect(tools, asset_id)
            if shot is None:
                continue
            grounding = visual_grounding_score(beat, shot)
            grounding, records = _apply_vlm_if_available(
                tools,
                vlm_critic,
                shot,
                requirement,
                asset_id,
                grounding,
                records,
            )
            records.append(
                evidence(
                    "shot_catalog",
                    asset_id,
                    "production candidate grounding against the beat requirement",
                    grounding,
                )
            )
            candidates.append(
                {
                    "asset_id": asset_id,
                    "retrieval_score": float(row.get("score") or 0.0),
                    "vlm_grounding_score": grounding,
                }
            )
            if len(candidates) >= 3:
                break
        model_result = self.reasoning_backend.decide(
            {
                "clip": clip.to_dict(),
                "beat": beat.to_dict(),
                "visual_requirement": requirement,
                "critic_issues": issues,
                "repair_proposal": repair.to_dict() if repair is not None else None,
                "current_vlm_grounding_score": current_grounding,
                "candidate_assets": candidates,
                "evidence": [item.to_dict() for item in records],
            }
        )
        action = str(model_result.get("action") or "").casefold()
        candidate = str(model_result.get("candidate_asset") or "").strip() or None
        target = model_result.get("target_duration")
        target_duration = float(target) if target is not None else None
        reasoning = str(model_result.get("reasoning") or "").strip()
        confidence = float(model_result.get("confidence"))
        allowed_candidates = {row["asset_id"] for row in candidates}
        if action == "replace" and candidate not in allowed_candidates:
            raise ValueError("production Editing Agent selected a non-inspected candidate")
        if action == "extend" and candidate != clip.asset_id:
            raise ValueError("production Editing Agent extension must use the current asset")
        if action == "shorten" and (
            candidate is not None
            or target_duration is None
            or target_duration >= clip.duration
        ):
            raise ValueError("production Editing Agent emitted an invalid shorten decision")
        if action == "keep" and (candidate is not None or target_duration is not None):
            raise ValueError("production Editing Agent keep must not carry mutation fields")
        if action in {"replace", "extend"} and target_duration is not None:
            raise ValueError("target_duration is allowed only for shorten")
        if action not in {"replace", "extend", "shorten", "keep"}:
            raise ValueError(f"production Editing Agent emitted unsupported action {action}")
        records.append(
            evidence(
                "tool",
                self.reasoning_backend.name,
                reasoning,
                confidence,
            )
        )
        return action, candidate, target_duration, reasoning, confidence

    def _candidate(
        self,
        tools: EditingAgentTools,
        beat: NarrativeBeat,
        requirement: str,
        current_asset: str,
        preferred_asset: str | None,
        records: list[EvidenceRecord],
        vlm_critic: VLMCritic | None,
    ) -> tuple[str, float] | None:
        search = tools.search_visual_evidence(
            requirement,
            exclude_assets=[current_asset],
            top_k=5,
        )
        candidates = list(search["candidates"])
        if preferred_asset:
            candidates.sort(
                key=lambda row: (row["asset_id"] != preferred_asset, -row["score"], row["asset_id"])
            )
        for row in candidates:
            if row["score"] < self.config.minimum_candidate_score:
                continue
            asset_id = str(row["asset_id"])
            shot = _try_inspect(tools, asset_id)
            if shot is None:
                continue
            grounding = visual_grounding_score(beat, shot)
            grounding, records = _apply_vlm_if_available(
                tools,
                vlm_critic,
                shot,
                requirement,
                asset_id,
                grounding,
                records,
            )
            records.append(
                evidence(
                    "shot_catalog",
                    asset_id,
                    "candidate visual grounding against the beat requirement",
                    grounding,
                )
            )
            return asset_id, grounding
        return None


def _base_evidence(
    state: EditingAgentState,
    clip: Any,
    beat: NarrativeBeat,
    issues: list[dict[str, Any]],
) -> list[EvidenceRecord]:
    records = [
        evidence(
            "narrative_beat",
            beat.beat_id,
            f"beat visual requirement derived from: {beat.text}",
            beat.importance,
        )
    ]
    severity_score = {"low": 0.35, "medium": 0.65, "high": 0.9}
    for issue in issues:
        records.append(
            evidence(
                "critic",
                str(issue.get("issue_id") or clip.clip_id),
                str(issue.get("evidence") or issue.get("type") or "critic issue"),
                severity_score.get(str(issue.get("severity") or "").casefold(), 0.5),
            )
        )
    repair = next(
        (item for item in state.repair_report.repairs if item.clip_id == clip.clip_id),
        None,
    )
    if repair is not None:
        records.append(
            evidence(
                "repair",
                clip.clip_id,
                f"existing repair proposal: {repair.action}; {repair.reason}",
                0.7 if repair.action != "keep" else 0.4,
            )
        )
    if clip.audio_reference is not None:
        segment = next(
            (
                item
                for item in state.transcript.segments
                if item.segment_id == clip.audio_reference.transcript_segment_id
            ),
            None,
        )
        if segment is not None:
            records.append(
                evidence(
                    "transcript",
                    segment.segment_id,
                    segment.text,
                    min(segment.confidence, clip.audio_reference.alignment_score),
                )
            )
    return records


def _visual_requirement(beat: NarrativeBeat) -> str:
    requirements = beat.visual_requirements
    parts = [
        beat.text,
        *requirements.required_entities,
        *requirements.required_actions,
        *requirements.preferred_scene_types,
    ]
    return "; ".join(part for part in parts if part)


def _try_inspect(
    tools: EditingAgentTools,
    shot_or_asset_id: str,
) -> Mapping[str, Any] | None:
    try:
        return tools.inspect_shot(shot_or_asset_id)["shot"]
    except KeyError:
        return None


def _apply_vlm_if_available(
    tools: EditingAgentTools,
    critic: VLMCritic | None,
    shot: Mapping[str, Any] | None,
    requirement: str,
    reference_id: str,
    fallback_score: float,
    records: list[EvidenceRecord],
) -> tuple[float, list[EvidenceRecord]]:
    if critic is None or shot is None:
        return fallback_score, records
    frame = _representative_frame(shot)
    if not frame:
        return fallback_score, records
    try:
        result = critic.evaluate(frame, requirement)
    except KeyError:
        return fallback_score, records
    result.validate()
    tools.record_vlm_critic(
        frame,
        requirement,
        result.to_dict(),
        backend=critic.name,
    )
    records.append(
        evidence(
            "vlm_critic",
            reference_id,
            result.explanation,
            result.grounding_score,
        )
    )
    return result.grounding_score, records


def _representative_frame(shot: Mapping[str, Any]) -> str:
    frames = shot.get("frames")
    if isinstance(frames, list) and frames:
        middle = frames[1] if len(frames) >= 2 else frames[0]
        if isinstance(middle, Mapping) and middle.get("path"):
            return str(middle["path"])
    source = shot.get("source_asset")
    if isinstance(source, Mapping) and source.get("source_path"):
        return str(source["source_path"])
    return ""


def _decision_id(
    fingerprint: str,
    clip_id: str,
    action: str,
    candidate: str | None,
    target_duration: float | None,
    records: list[EvidenceRecord],
) -> str:
    payload = {
        "state": fingerprint,
        "clip": clip_id,
        "action": action,
        "candidate": candidate,
        "target_duration": target_duration,
        "evidence": [item.to_dict() for item in records],
    }
    digest = hashlib.sha256(
        json.dumps(payload, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
        .encode("utf-8")
    ).hexdigest()[:16]
    return f"decision_{digest}"
