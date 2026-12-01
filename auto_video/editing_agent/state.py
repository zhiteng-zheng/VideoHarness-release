from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, replace
from typing import Any, Mapping

from auto_video.audio_intelligence.transcript_schema import Transcript
from auto_video.shot_intelligence.critic_schema import CriticReport
from auto_video.shot_intelligence.narrative_schema import NarrativeBeatDocument
from auto_video.shot_intelligence.repair_schema import RepairPlan
from auto_video.shot_intelligence.timeline_schema import Timeline


AGENT_STATE_VERSION = "1.0.0"


@dataclass(frozen=True)
class ToolInvocation:
    call_id: str
    tool: str
    arguments: dict[str, Any]
    result: dict[str, Any]

    @classmethod
    def create(
        cls,
        index: int,
        tool: str,
        arguments: Mapping[str, Any],
        result: Mapping[str, Any],
    ) -> "ToolInvocation":
        args = _json_clone(arguments)
        output = _json_clone(result)
        payload = {"tool": tool, "arguments": args, "result": output}
        digest = hashlib.sha256(_canonical(payload).encode("utf-8")).hexdigest()[:12]
        return cls(
            call_id=f"call_{index:04d}_{digest}",
            tool=tool,
            arguments=args,
            result=output,
        )

    @classmethod
    def from_dict(cls, data: Any) -> "ToolInvocation":
        if not isinstance(data, Mapping):
            raise ValueError("tool invocation must be an object")
        if set(data) != {"call_id", "tool", "arguments", "result"}:
            raise ValueError("tool invocation keys do not match contract")
        if not isinstance(data.get("arguments"), Mapping) or not isinstance(
            data.get("result"), Mapping
        ):
            raise ValueError("tool invocation arguments and result must be objects")
        result = cls(
            call_id=str(data.get("call_id") or "").strip(),
            tool=str(data.get("tool") or "").strip(),
            arguments=_json_clone(data.get("arguments")),
            result=_json_clone(data.get("result")),
        )
        if not result.call_id or not result.tool:
            raise ValueError("tool invocation identity must not be empty")
        return result

    def to_dict(self) -> dict[str, Any]:
        return {
            "call_id": self.call_id,
            "tool": self.tool,
            "arguments": _json_clone(self.arguments),
            "result": _json_clone(self.result),
        }


@dataclass(frozen=True)
class EditingAgentState:
    transcript: Transcript
    narrative_beats: NarrativeBeatDocument
    shot_catalog: dict[str, Any]
    timeline: Timeline
    critic_report: CriticReport
    repair_report: RepairPlan
    tool_history: tuple[ToolInvocation, ...] = ()
    state_version: str = AGENT_STATE_VERSION

    @classmethod
    def from_inputs(
        cls,
        transcript: Mapping[str, Any] | Transcript,
        narrative_beats: Mapping[str, Any] | NarrativeBeatDocument,
        shot_catalog: Mapping[str, Any],
        timeline: Mapping[str, Any] | Timeline,
        critic_report: Mapping[str, Any] | CriticReport,
        repair_report: Mapping[str, Any] | RepairPlan,
    ) -> "EditingAgentState":
        if not isinstance(shot_catalog, Mapping):
            raise ValueError("editing agent shot_catalog must be an object")
        state = cls(
            transcript=(
                transcript if isinstance(transcript, Transcript) else Transcript.from_dict(transcript)
            ),
            narrative_beats=(
                narrative_beats
                if isinstance(narrative_beats, NarrativeBeatDocument)
                else NarrativeBeatDocument.from_dict(narrative_beats)
            ),
            shot_catalog=_json_clone(shot_catalog),
            timeline=timeline if isinstance(timeline, Timeline) else Timeline.from_dict(timeline),
            critic_report=(
                critic_report
                if isinstance(critic_report, CriticReport)
                else CriticReport.from_dict(critic_report)
            ),
            repair_report=(
                repair_report
                if isinstance(repair_report, RepairPlan)
                else RepairPlan.from_dict(repair_report)
            ),
        )
        state.validate()
        return state

    def validate(self) -> None:
        if self.state_version != AGENT_STATE_VERSION:
            raise ValueError("unsupported editing agent state version")
        self.transcript.validate()
        self.narrative_beats.validate()
        self.timeline.validate()
        self.critic_report.validate()
        if self.critic_report.timeline_id != self.timeline.timeline_id:
            raise ValueError("critic report must reference the agent timeline")
        rows = self.shot_catalog.get("shots")
        if not isinstance(rows, list) or not rows:
            raise ValueError("agent shot catalog requires non-empty shots")

    @property
    def fingerprint(self) -> str:
        return hashlib.sha256(_canonical(self._input_payload()).encode("utf-8")).hexdigest()

    def record_tool_call(
        self,
        tool: str,
        arguments: Mapping[str, Any],
        result: Mapping[str, Any],
    ) -> "EditingAgentState":
        invocation = ToolInvocation.create(
            len(self.tool_history) + 1, tool, arguments, result
        )
        return replace(self, tool_history=(*self.tool_history, invocation))

    def to_dict(self) -> dict[str, Any]:
        return {
            "state_version": self.state_version,
            "fingerprint": self.fingerprint,
            **self._input_payload(),
            "tool_history": [item.to_dict() for item in self.tool_history],
        }

    @classmethod
    def from_dict(cls, data: Any) -> "EditingAgentState":
        if not isinstance(data, Mapping):
            raise ValueError("editing agent state must be an object")
        required = {
            "state_version",
            "fingerprint",
            "transcript",
            "narrative_beats",
            "shot_catalog",
            "timeline",
            "critic_report",
            "repair_report",
            "tool_history",
        }
        if set(data) != required:
            raise ValueError("editing agent state keys do not match contract")
        state = cls.from_inputs(
            data["transcript"],
            data["narrative_beats"],
            data["shot_catalog"],
            data["timeline"],
            data["critic_report"],
            data["repair_report"],
        )
        history = data.get("tool_history")
        if not isinstance(history, list):
            raise ValueError("editing agent tool_history must be an array")
        state = replace(
            state,
            state_version=str(data.get("state_version") or ""),
            tool_history=tuple(ToolInvocation.from_dict(item) for item in history),
        )
        state.validate()
        if str(data.get("fingerprint") or "") != state.fingerprint:
            raise ValueError("editing agent state fingerprint mismatch")
        expected_ids = [
            ToolInvocation.create(index, item.tool, item.arguments, item.result).call_id
            for index, item in enumerate(state.tool_history, 1)
        ]
        if expected_ids != [item.call_id for item in state.tool_history]:
            raise ValueError("editing agent tool history is not deterministically replayable")
        return state

    def _input_payload(self) -> dict[str, Any]:
        return {
            "transcript": self.transcript.to_dict(),
            "narrative_beats": self.narrative_beats.to_dict(),
            "shot_catalog": _json_clone(self.shot_catalog),
            "timeline": self.timeline.to_dict(),
            "critic_report": self.critic_report.to_dict(),
            "repair_report": self.repair_report.to_dict(),
        }


def _canonical(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def _json_clone(value: Any) -> Any:
    try:
        return json.loads(json.dumps(value, ensure_ascii=False))
    except (TypeError, ValueError) as exc:
        raise ValueError("editing agent state/tool payload must be JSON serializable") from exc
