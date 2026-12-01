from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Mapping

from auto_video.shot_intelligence.repair_schema import RepairDecision, RepairPlan
from auto_video.vlm_critic.interface import VLMCritic

from .planner import MultimodalEditingPlanner
from .schemas.models import EditingDecisionDocument
from .state import EditingAgentState


@dataclass(frozen=True)
class EditingAgentRun:
    decisions: EditingDecisionDocument
    final_state: EditingAgentState


class MultimodalEditingAgent:
    """Model-neutral orchestration layer. It reasons and proposes; it never executes edits."""

    name = "multimodal-editing-agent-v1"

    def __init__(
        self,
        *,
        planner: MultimodalEditingPlanner | None = None,
        vlm_critic: VLMCritic | None = None,
    ) -> None:
        self.planner = planner or MultimodalEditingPlanner()
        self.vlm_critic = vlm_critic
        if getattr(self.planner, "reasoning_backend", None) is not None:
            self.name = f"multimodal-editing-agent-production:{self.planner.name}"

    def run(
        self,
        transcript: Mapping[str, Any] | Any,
        narrative_beats: Mapping[str, Any] | Any,
        shot_catalog: Mapping[str, Any],
        timeline: Mapping[str, Any] | Any,
        critic_report: Mapping[str, Any] | Any,
        repair_report: Mapping[str, Any] | Any,
    ) -> EditingAgentRun:
        state = EditingAgentState.from_inputs(
            transcript,
            narrative_beats,
            shot_catalog,
            timeline,
            critic_report,
            repair_report,
        )
        decisions, final_state = self.planner.plan(
            state, vlm_critic=self.vlm_critic
        )
        return EditingAgentRun(decisions=decisions, final_state=final_state)

    def replay(self, state: EditingAgentState) -> EditingAgentRun:
        state.validate()
        pristine = EditingAgentState.from_inputs(
            state.transcript,
            state.narrative_beats,
            state.shot_catalog,
            state.timeline,
            state.critic_report,
            state.repair_report,
        )
        decisions, final_state = self.planner.plan(
            pristine, vlm_critic=self.vlm_critic
        )
        return EditingAgentRun(decisions=decisions, final_state=final_state)


def decisions_to_repair_plan(
    document: EditingDecisionDocument,
    *,
    minimum_confidence: float = 0.70,
) -> RepairPlan:
    document.validate()
    repairs: list[RepairDecision] = []
    for decision in document.decisions:
        if decision.action in {"replace", "extend"} and decision.confidence >= minimum_confidence:
            action = decision.action
            candidate = decision.candidate_asset or ""
            target_duration = None
            reason = (
                f"Editing Agent decision {decision.decision_id}: {decision.reasoning}"
            )
        elif decision.action == "shorten" and decision.confidence >= minimum_confidence:
            action = "shorten"
            candidate = ""
            target_duration = decision.target_duration
            reason = (
                f"Editing Agent decision {decision.decision_id}: {decision.reasoning}"
            )
        else:
            action = "keep"
            candidate = ""
            target_duration = None
            reason = (
                f"Editing Agent decision {decision.decision_id} is not directly executable "
                f"at confidence threshold {minimum_confidence:.2f}; keep for RepairExecutor audit."
            )
        repairs.append(
            RepairDecision(
                clip_id=decision.target_clip,
                action=action,
                candidate_asset=candidate,
                reason=reason,
                target_duration=target_duration,
            )
        )
    plan = RepairPlan(repairs=tuple(repairs))
    RepairPlan.from_dict(plan.to_dict())
    return plan
