from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any, Mapping

from auto_video.model_inference import OpenAICompatibleStructuredBackend
from auto_video.model_inference.media_prefetch import MediaPrefetchError
from auto_video.model_inference.openai_api import is_tailscale_relay_base_url

from .critic_schema import CRITIC_ISSUE_TYPES, CRITIC_SEVERITIES, CriticIssue, CriticReport
from .narrative_schema import NarrativeBeatDocument
from .semantic_broll import _baseline_only_context_shots
from .timeline_critic import TimelineCritic
from .timeline_schema import Timeline


SEMANTIC_CRITIC_SCHEMA: dict[str, Any] = {
    "type": "object",
    "additionalProperties": False,
    "required": ["overall_score", "issues"],
    "properties": {
        "overall_score": {"type": "number", "minimum": 0, "maximum": 1},
        "issues": {
            "type": "array",
            "items": {
                "type": "object",
                "additionalProperties": False,
                "required": [
                    "clip_id", "type", "severity", "evidence", "suggested_action"
                ],
                "properties": {
                    "clip_id": {"type": "string", "minLength": 1},
                    "type": {"type": "string", "enum": sorted(CRITIC_ISSUE_TYPES)},
                    "severity": {"type": "string", "enum": sorted(CRITIC_SEVERITIES)},
                    "evidence": {"type": "string", "minLength": 1},
                    "suggested_action": {"type": "string", "minLength": 1},
                },
            },
        },
    },
}


class SemanticTimelineCritic:
    """Hybrid deterministic + production VLM critic over actual representative frames."""

    def __init__(
        self,
        backend: OpenAICompatibleStructuredBackend,
        *,
        deterministic_critic: TimelineCritic | None = None,
        batch_size: int = 8,
        frame_overrides: Mapping[str, Path | str] | None = None,
    ) -> None:
        if batch_size <= 0:
            raise ValueError("semantic critic batch_size must be positive")
        self.backend = backend
        self.deterministic = deterministic_critic or TimelineCritic()
        self.batch_size = (
            min(batch_size, 10)
            if is_tailscale_relay_base_url(backend.config.base_url)
            else batch_size
        )
        self.frame_overrides = {
            str(key): Path(value).expanduser().resolve()
            for key, value in (frame_overrides or {}).items()
        }
        self.name = f"hybrid-semantic-timeline-critic:{backend.model_name}"

    @property
    def audit_records(self) -> list[dict[str, Any]]:
        return self.backend.audit_records

    def evaluate(
        self,
        timeline: Mapping[str, Any] | Timeline,
        shot_catalog: Mapping[str, Any],
        narrative_beats: Mapping[str, Any] | NarrativeBeatDocument,
    ) -> CriticReport:
        timeline_doc = timeline if isinstance(timeline, Timeline) else Timeline.from_dict(timeline)
        beats_doc = (
            narrative_beats
            if isinstance(narrative_beats, NarrativeBeatDocument)
            else NarrativeBeatDocument.from_dict(narrative_beats)
        )
        deterministic = self.deterministic.evaluate(timeline_doc, shot_catalog, beats_doc)
        shots = _index_shots(shot_catalog)
        beats = {beat.beat_id: beat.to_dict() for beat in beats_doc.beats}
        semantic_issues: list[CriticIssue] = []
        semantic_scores: list[float] = []
        clips = list(timeline_doc.clips)
        def inspect_batch(batch: list[Any]) -> None:
            if not batch:
                return
            clip_rows, images = self._batch_inputs(batch, shots, beats)
            allowed_clips = {clip.clip_id for clip in batch}
            model_user_payload = {
                "timeline_id": timeline_doc.timeline_id,
                "allowed_clip_ids": sorted(allowed_clips),
                "clip_id_contract": (
                    "Each issue must reference exactly one ID from allowed_clip_ids. "
                    "Never join multiple IDs in one clip_id field."
                ),
                "clips": clip_rows,
            }
            for domain_attempt in range(1, 3):
                try:
                    parsed = self.backend.infer_json(
                        task="timeline_semantic_critic",
                        system_prompt=(
                            "Act as a conservative documentary timeline critic. Inspect the supplied real "
                            "frames and structured evidence. Check beat-shot semantic match, missing key "
                            "evidence, adjacent or near visual repetition, identity/place/time conflicts, "
                            "and visible quality problems. Never infer a visual fact from narration alone. "
                            "Report only issues supported by the pixels or supplied metadata. Each issue "
                            "must reference exactly one supplied clip ID."
                        ),
                        user_payload=model_user_payload,
                        response_schema=SEMANTIC_CRITIC_SCHEMA,
                        images=images,
                    )
                except MediaPrefetchError as exc:
                    if not exc.failed_labels:
                        raise
                    failed_ids = {
                        label.split(";", 1)[0].removeprefix("clip_id=")
                        for label in exc.failed_labels
                        if label.startswith("clip_id=")
                    }
                    if not failed_ids or not failed_ids.issubset(allowed_clips):
                        raise
                    inspect_batch([
                        clip for clip in batch if clip.clip_id not in failed_ids
                    ])
                    return
                try:
                    batch_score = float(parsed.get("overall_score"))
                    batch_issues = _parse_issues(parsed, allowed_clips)
                except (TypeError, ValueError) as exc:
                    retry = domain_attempt < 2
                    error = _safe_domain_error(exc)
                    if self.backend.audit_records:
                        audit = self.backend.audit_records[-1]
                        if (
                            audit.get("task") == "timeline_semantic_critic"
                            and audit.get("success")
                        ):
                            audit.update(
                                {
                                    "success": False,
                                    "transport_success": True,
                                    "schema_validation_success": True,
                                    "failure_kind": "domain_validation",
                                    "domain_attempt": domain_attempt,
                                    "retry": retry,
                                    "error": error,
                                }
                            )
                    if retry:
                        model_user_payload = {
                            **model_user_payload,
                            "previous_domain_validation_error": error,
                            "domain_retry_instruction": (
                                "Regenerate the entire critic response. Every issue must use "
                                "exactly one unchanged clip ID from allowed_clip_ids. Emit "
                                "separate issue objects when multiple clips are affected."
                            ),
                        }
                        continue
                    raise
                break
            semantic_scores.append(batch_score)
            semantic_issues.extend(batch_issues)

        for offset in range(0, len(clips), self.batch_size):
            inspect_batch(clips[offset : offset + self.batch_size])
        merged = _merge_issues(deterministic.issues, semantic_issues)
        semantic_score = (
            sum(semantic_scores) / len(semantic_scores)
            if semantic_scores
            else deterministic.overall_score
        )
        report = CriticReport(
            timeline_id=timeline_doc.timeline_id,
            overall_score=round(0.55 * deterministic.overall_score + 0.45 * semantic_score, 6),
            issues=tuple(merged),
        )
        report.validate()
        return report

    def with_frame_overrides(
        self,
        frame_overrides: Mapping[str, Path | str],
    ) -> "SemanticTimelineCritic":
        return SemanticTimelineCritic(
            self.backend,
            deterministic_critic=self.deterministic,
            batch_size=self.batch_size,
            frame_overrides=frame_overrides,
        )

    def _batch_inputs(
        self,
        clips: list[Any],
        shots: Mapping[str, Mapping[str, Any]],
        beats: Mapping[str, Mapping[str, Any]],
    ) -> tuple[list[dict[str, Any]], list[tuple[str, Path]]]:
        rows: list[dict[str, Any]] = []
        images: list[tuple[str, Path]] = []
        for clip in clips:
            shot = shots.get(clip.asset_id)
            frame = self.frame_overrides.get(clip.clip_id) or _representative_frame(shot)
            if frame is None or not frame.is_file():
                raise FileNotFoundError(
                    f"semantic critic has no real frame for {clip.clip_id}/{clip.asset_id}"
                )
            label = f"clip_id={clip.clip_id}; asset_id={clip.asset_id}; beat_id={clip.beat_id}"
            images.append((label, frame))
            rows.append(
                {
                    "clip": clip.to_dict(),
                    "beat": beats.get(clip.beat_id),
                    "shot_evidence": _critic_shot(shot),
                    "image_label": label,
                    "image_sha256": _sha256(frame),
                }
            )
        return rows, images


def _index_shots(catalog: Mapping[str, Any]) -> dict[str, Mapping[str, Any]]:
    rows = catalog.get("shots")
    if not isinstance(rows, list):
        raise ValueError("semantic critic requires shot catalog entries")
    output: dict[str, Mapping[str, Any]] = {}
    for row in rows:
        if isinstance(row, Mapping) and str(row.get("shot_id") or ""):
            output[str(row["shot_id"])] = row
        source = row.get("source_asset") if isinstance(row, Mapping) else None
        if isinstance(source, Mapping) and str(source.get("asset_id") or ""):
            output[str(source["asset_id"])] = row
    for shot_id, row in _baseline_only_context_shots(catalog).items():
        if shot_id in output:
            raise ValueError(
                f"semantic critic shot {shot_id} is both active and baseline-only"
            )
        output[shot_id] = row
    return output


def _representative_frame(shot: Mapping[str, Any] | None) -> Path | None:
    if not isinstance(shot, Mapping):
        return None
    frames = shot.get("frames")
    if isinstance(frames, list) and frames:
        row = frames[1] if len(frames) >= 2 else frames[0]
        if isinstance(row, Mapping) and row.get("path"):
            return Path(str(row["path"])).expanduser().resolve()
    source = shot.get("source_asset")
    if isinstance(source, Mapping) and source.get("source_path"):
        return Path(str(source["source_path"])).expanduser().resolve()
    return None


def _critic_shot(shot: Mapping[str, Any] | None) -> dict[str, Any] | None:
    if not isinstance(shot, Mapping):
        return None
    return {
        "shot_id": shot.get("shot_id"),
        "visual_description": shot.get("visual_description"),
        "entities": shot.get("entities"),
        "actions": shot.get("actions"),
        "scene_type": shot.get("scene_type"),
        "ocr_text": shot.get("ocr_text"),
        "time_period": shot.get("time_period"),
        "confidence": shot.get("confidence"),
        "quality": shot.get("quality"),
    }


def _parse_issues(
    payload: Mapping[str, Any],
    allowed_clips: set[str],
) -> list[CriticIssue]:
    rows = payload.get("issues")
    if not isinstance(rows, list):
        raise ValueError("semantic critic response requires issues")
    output: list[CriticIssue] = []
    for row in rows:
        if not isinstance(row, Mapping):
            raise ValueError("semantic critic issue must be an object")
        clip_id = str(row.get("clip_id") or "")
        if clip_id not in allowed_clips:
            raise ValueError(f"semantic critic referenced unknown clip {clip_id}")
        issue_type = str(row.get("type") or "").casefold()
        severity = str(row.get("severity") or "").casefold()
        identity = json.dumps(
            {
                "clip_id": clip_id,
                "type": issue_type,
                "evidence": str(row.get("evidence") or ""),
            },
            ensure_ascii=False,
            sort_keys=True,
        )
        issue = CriticIssue(
            issue_id="semantic_issue_" + hashlib.sha256(identity.encode("utf-8")).hexdigest()[:16],
            clip_id=clip_id,
            type=issue_type,
            severity=severity,
            evidence=str(row.get("evidence") or "").strip(),
            suggested_action=str(row.get("suggested_action") or "").strip(),
        )
        issue.validate()
        output.append(issue)
    return output


def _merge_issues(
    deterministic: tuple[CriticIssue, ...],
    semantic: list[CriticIssue],
) -> list[CriticIssue]:
    severity_rank = {"low": 0, "medium": 1, "high": 2}
    merged: dict[tuple[str, str], CriticIssue] = {
        (issue.clip_id, issue.type): issue for issue in deterministic
    }
    for issue in semantic:
        key = (issue.clip_id, issue.type)
        existing = merged.get(key)
        if existing is None:
            merged[key] = issue
            continue
        severity = (
            issue.severity
            if severity_rank[issue.severity] >= severity_rank[existing.severity]
            else existing.severity
        )
        identity = f"{existing.issue_id}|{issue.issue_id}"
        merged[key] = CriticIssue(
            issue_id="hybrid_issue_" + hashlib.sha256(identity.encode("utf-8")).hexdigest()[:16],
            clip_id=issue.clip_id,
            type=issue.type,
            severity=severity,
            evidence=f"Deterministic evidence: {existing.evidence} Semantic VLM evidence: {issue.evidence}",
            suggested_action=issue.suggested_action,
        )
    return sorted(merged.values(), key=lambda item: (item.clip_id, item.type, item.issue_id))


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _safe_domain_error(exc: Exception, limit: int = 800) -> str:
    text = f"{type(exc).__name__}: {exc}".replace("\r", " ").replace("\n", " ")
    return text if len(text) <= limit else text[: limit - 3] + "..."
