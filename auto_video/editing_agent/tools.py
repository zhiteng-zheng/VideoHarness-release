from __future__ import annotations

from typing import Any, Mapping, Sequence

from auto_video.audio_intelligence.alignment import semantic_similarity
from auto_video.shot_intelligence.semantic_broll import (
    _baseline_only_context_shots,
)

from .schemas.models import EditingDecision
from .state import EditingAgentState


class EditingAgentTools:
    """Deterministic, in-memory tools. Calls record state; none mutate project files."""

    def __init__(self, state: EditingAgentState) -> None:
        state.validate()
        self.state = state
        self._shots = _index_shots(state.shot_catalog)
        self._clips = {clip.clip_id: clip for clip in state.timeline.clips}

    def search_visual_evidence(
        self,
        query: str,
        *,
        exclude_assets: Sequence[str] = (),
        top_k: int = 5,
    ) -> dict[str, Any]:
        if not query.strip() or top_k <= 0:
            raise ValueError("visual evidence search requires query and positive top_k")
        excluded = {str(value) for value in exclude_assets}
        ranked: list[dict[str, Any]] = []
        seen_rows: set[int] = set()
        for shot_id, shot in self._shots.items():
            identity = id(shot)
            if identity in seen_rows:
                continue
            seen_rows.add(identity)
            asset_ids = _shot_asset_ids(shot)
            if asset_ids & excluded:
                continue
            if shot.get("semantic_candidate_eligible") is False:
                continue
            score = semantic_similarity(query, _canonical_shot_text(shot))
            ranked.append(
                {
                    "shot_id": str(shot.get("shot_id") or shot_id),
                    "asset_id": sorted(asset_ids)[0],
                    "score": round(score, 6),
                    "description": str(shot.get("visual_description") or ""),
                }
            )
        ranked.sort(key=lambda row: (-row["score"], row["shot_id"], row["asset_id"]))
        result = {"query": query, "candidates": ranked[:top_k]}
        return self._record(
            "search_visual_evidence",
            {"query": query, "exclude_assets": sorted(excluded), "top_k": top_k},
            result,
        )

    def inspect_shot(self, shot_id: str) -> dict[str, Any]:
        identity = str(shot_id).strip()
        if identity not in self._shots:
            raise KeyError(f"shot/asset not present in catalog: {identity}")
        shot = _json_object(self._shots[identity])
        return self._record("inspect_shot", {"shot_id": identity}, {"shot": shot})

    def query_critic(self, clip_id: str) -> dict[str, Any]:
        identity = str(clip_id).strip()
        if identity not in self._clips:
            raise KeyError(f"timeline clip not found: {identity}")
        issues = [
            issue.to_dict()
            for issue in self.state.critic_report.issues
            if issue.clip_id == identity
        ]
        return self._record(
            "query_critic", {"clip_id": identity}, {"clip_id": identity, "issues": issues}
        )

    def record_vlm_critic(
        self,
        frame: str,
        requirement: str,
        grounding_result: Mapping[str, Any],
        *,
        backend: str,
    ) -> dict[str, Any]:
        return self._record(
            "vlm_critic",
            {"frame": frame, "requirement": requirement, "backend": backend},
            {"grounding": _json_object(grounding_result)},
        )

    def request_repair(
        self,
        target_clip: str,
        action: str,
        *,
        candidate_asset: str | None,
        reason: str,
    ) -> dict[str, Any]:
        clip_id = str(target_clip).strip()
        normalized_action = str(action).strip().casefold()
        if clip_id not in self._clips:
            raise KeyError(f"timeline clip not found: {clip_id}")
        if normalized_action not in {"replace", "extend", "shorten", "keep"}:
            raise ValueError(f"unsupported editing action: {normalized_action}")
        if normalized_action in {"replace", "extend"} and not candidate_asset:
            raise ValueError(f"{normalized_action} repair request requires candidate_asset")
        executor_supported = normalized_action in {"replace", "extend", "keep"}
        result = {
            "target_clip": clip_id,
            "editing_action": normalized_action,
            "repair_executor_action": normalized_action if executor_supported else None,
            "candidate_asset": candidate_asset,
            "reason": str(reason).strip(),
            "executor_supported": executor_supported,
            "mutation_applied": False,
        }
        return self._record(
            "request_repair",
            {
                "target_clip": clip_id,
                "action": normalized_action,
                "candidate_asset": candidate_asset,
                "reason": str(reason).strip(),
            },
            result,
        )

    def propose_timeline_update(self, decision: EditingDecision) -> dict[str, Any]:
        decision.validate()
        clip = self._clips.get(decision.target_clip)
        if clip is None:
            raise KeyError(f"timeline clip not found: {decision.target_clip}")
        result = {
            "decision_id": decision.decision_id,
            "target_clip": decision.target_clip,
            "current_asset": clip.asset_id,
            "proposed_action": decision.action,
            "candidate_asset": decision.candidate_asset,
            "target_duration": decision.target_duration,
            "timeline_id": self.state.timeline.timeline_id,
            "mutation_applied": False,
        }
        return self._record(
            "propose_timeline_update",
            {"decision": decision.to_dict()},
            result,
        )

    def _record(
        self,
        tool: str,
        arguments: Mapping[str, Any],
        result: Mapping[str, Any],
    ) -> dict[str, Any]:
        self.state = self.state.record_tool_call(tool, arguments, result)
        return _json_object(result)


def _index_shots(catalog: Mapping[str, Any]) -> dict[str, Mapping[str, Any]]:
    rows = catalog.get("shots")
    if not isinstance(rows, list):
        raise ValueError("shot catalog requires shots array")
    result: dict[str, Mapping[str, Any]] = {}
    for shot in rows:
        if not isinstance(shot, Mapping):
            raise ValueError("shot catalog entries must be objects")
        shot_id = str(shot.get("shot_id") or "").strip()
        if not shot_id:
            raise ValueError("shot catalog entry requires shot_id")
        result[shot_id] = shot
        source_asset = shot.get("source_asset")
        if isinstance(source_asset, Mapping) and source_asset.get("asset_id"):
            result[str(source_asset["asset_id"])] = shot
    for shot_id, shot in _baseline_only_context_shots(catalog).items():
        if shot_id in result:
            raise ValueError(
                f"editing agent shot {shot_id} is both active and baseline-only"
            )
        result[shot_id] = shot
    return result


def _shot_asset_ids(shot: Mapping[str, Any]) -> set[str]:
    values = {str(shot.get("shot_id") or "").strip()}
    source_asset = shot.get("source_asset")
    if isinstance(source_asset, Mapping):
        values.add(str(source_asset.get("asset_id") or "").strip())
    return {value for value in values if value}


def _canonical_shot_text(shot: Mapping[str, Any]) -> str:
    entities = shot.get("entities") if isinstance(shot.get("entities"), Mapping) else {}
    values = [
        str(shot.get("visual_description") or ""),
        str(shot.get("scene_type") or ""),
        str(shot.get("time_period") or ""),
        str(shot.get("ocr_text") or ""),
        *[str(value) for value in shot.get("actions", []) if value],
    ]
    for key in ("people", "objects", "locations"):
        values.extend(str(value) for value in entities.get(key, []) if value)
    return " ".join(values)


def _json_object(value: Any) -> dict[str, Any]:
    import json

    cloned = json.loads(json.dumps(value, ensure_ascii=False))
    if not isinstance(cloned, dict):
        raise ValueError("tool result must be a JSON object")
    return cloned
