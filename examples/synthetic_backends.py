"""Deterministic adapters for the generated test-pattern example."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Mapping, Sequence

from auto_video.audio_intelligence.asr_pipeline import ASRBackend
from auto_video.multi_source.autonomous.pipeline import AutonomousAgentProviders
from auto_video.multi_source.autonomous.providers import (
    DeterministicFixturePlanningProvider,
    DeterministicFixtureTTSProvider,
)
from auto_video.pipeline.production_config import ProductionBackendBundle
from auto_video.shot_intelligence.schema import CameraDescriptor, Entities, VisualAnalysis


class _AutomaticBackend:
    name = "offline-structured-backend"

    def __init__(
        self,
        *,
        model: str,
        visual: bool = False,
        transform: Any = None,
        failure: Exception | None = None,
        api_key: str = "OFFLINE_SECRET_MUST_NOT_LEAK",
    ) -> None:
        self.model_name = model
        self.api_mode = "responses"
        self.endpoint = "http://offline.invalid/v1/responses"
        self.config = SimpleNamespace(
            model=model,
            api_mode="responses",
            base_url="http://offline.invalid/v1",
            api_key=api_key,
        )
        self.visual = visual
        self.transform = transform
        self.failure = failure
        self.audit_records: list[dict[str, Any]] = []
        self.calls: list[dict[str, Any]] = []

    def infer_json(
        self,
        *,
        task: str,
        system_prompt: str,
        user_payload: Mapping[str, Any],
        response_schema: Mapping[str, Any],
        images: Sequence[tuple[str, Path | str]] = (),
    ) -> dict[str, Any]:
        self.calls.append(
            {
                "task": task,
                "payload": json.loads(json.dumps(user_payload)),
                "images": [(label, str(path)) for label, path in images],
                "schema": json.loads(json.dumps(response_schema)),
                "system_prompt": system_prompt,
            }
        )
        if self.failure is not None:
            raise self.failure
        if task == "broll_need_generation":
            result = {"requests": []}
        elif task == "semantic_shot_routing":
            beat_ids = [str(row["beat_id"]) for row in user_payload["beats"]]
            maximum = int(user_payload["maximum_routes_per_shot"])
            result = {
                "routing_id": user_payload["routing_id"],
                "shots": [
                    {
                        "shot_id": shot_id,
                        "unrelated": not beat_ids,
                        "routes": [
                            {
                                "beat_id": beat_id,
                                "routing_score": 0.9 - index * 0.01,
                                "reason": f"offline global route to {beat_id}",
                            }
                            for index, beat_id in enumerate(beat_ids[:maximum])
                        ],
                    }
                    for shot_id in user_payload["shot_ids"]
                ],
            }
        elif task == "semantic_chapter_reranking":
            result = {
                "batch_id": user_payload["batch_id"],
                "beats": [
                    {
                        "beat_id": row["beat_id"],
                        **{
                            key: value
                            for key, value in _ranking_result(
                                {
                                    "query_id": row["beat_id"],
                                    "candidate_ids": row["candidate_ids"],
                                }
                            ).items()
                            if key != "query_id"
                        },
                    }
                    for row in user_payload["beats"]
                ],
            }
        elif task == "semantic_chapter_visual_evidence":
            result = {
                "batch_id": user_payload["batch_id"],
                "candidates": [
                    {
                        "beat_id": row["beat_id"],
                        "shot_id": row["shot_id"],
                        "visual_evidence": 0.92,
                        "support_mode": "direct_evidence",
                        "support_explanation": (
                            f"direct visible support for {row['beat_id']}/{row['shot_id']}"
                        ),
                        "decision": "keep",
                        "evidence": [f"visible evidence for {row['shot_id']}"],
                    }
                    for row in user_payload["candidate_pairs"]
                ],
            }
        elif task == "semantic_chapter_visual_evidence_repair":
            row = user_payload["candidate_pair"]
            result = {
                "candidate": {
                    "beat_id": row["beat_id"],
                    "shot_id": row["shot_id"],
                    "visual_evidence": 0.92,
                    "support_mode": "direct_evidence",
                    "support_explanation": (
                        f"repaired direct support for {row['beat_id']}/{row['shot_id']}"
                    ),
                    "decision": "keep",
                    "evidence": [f"repaired visible evidence for {row['shot_id']}"],
                }
            }
        elif self.visual:
            result: dict[str, Any] = {
                "query_id": user_payload["query_id"],
                "candidates": [
                    {
                        "shot_id": shot_id,
                        "visual_evidence": 0.92,
                        "support_mode": "direct_evidence",
                        "support_explanation": f"direct visible support for {shot_id}",
                        "decision": "keep",
                        "evidence": [f"visible evidence for {shot_id}"],
                    }
                    for shot_id in user_payload["candidate_ids"]
                ],
            }
        else:
            result = _ranking_result(user_payload)
        if self.transform is not None:
            result = self.transform(result, user_payload)
        self.audit_records.append(
            {
                "task": task,
                "success": True,
                "retry": False,
                "usage": {"input_tokens": 20, "output_tokens": 10},
                "request_sha256": "a" * 64,
                "response_sha256": "b" * 64,
            }
        )
        return result


def _ranking_result(payload: Mapping[str, Any]) -> dict[str, Any]:
    rows = []
    total = len(payload["candidate_ids"])
    for index, shot_id in enumerate(payload["candidate_ids"]):
        relevance = 0.95 - index / max(20.0, total * 2.0)
        rows.append(
            {
                "shot_id": shot_id,
                "semantic_relevance": max(0.0, relevance),
                "visual_evidence": 0.85,
                "narrative_fit": 0.88,
                "redundancy_risk": 0.05,
                "duration_fit": 0.90,
                "support_mode": "direct_evidence",
                "support_explanation": f"direct metadata support for {shot_id}",
                "decision": "keep",
                "evidence": [f"metadata evidence for {shot_id}"],
            }
        )
    return {
        "query_id": payload["query_id"],
        "ranked_candidates": rows,
        "rejected_candidates": [],
    }


class _FixtureAgentASR(ASRBackend):
    name = "explicit-fixture-agent-asr"
    model_name = "fixture-transcript-v1"

    @property
    def provenance(self):
        return {"model": self.model_name, "fixture": True}

    def transcribe(self, source_video: Path):
        evidence = [
            "Warehouse teams unload pallets beside loading docks.",
            "Automated conveyors sort parcels for regional delivery.",
            "Storefront staff prepare shelves and assist customers.",
            "Managers review inventory dashboards in an operations room.",
        ]
        if "single_source" in source_video.name:
            evidence.extend(
                [
                    "Packaging crews seal orders for scheduled dispatch.",
                    "Delivery drivers organize routes before leaving the depot.",
                    "Tracking systems connect inventory status with customer orders.",
                    "Operations teams coordinate the final handoff across the network.",
                ]
            )
        return [
            {
                "segment_id": f"segment_{index:04d}",
                "start": float((index - 1) * 10),
                "end": float(index * 10),
                "text": value,
                "confidence": 0.99,
            }
            for index, value in enumerate(evidence, 1)
        ]


class _FixtureAgentVLM:
    def clone_for_worker(self):
        return type(self)()

    name = "explicit-fixture-agent-vlm"
    model_name = "fixture-visual-evidence-v1"
    config = SimpleNamespace(
        model=model_name,
        api_mode="responses",
        base_url="offline://fixture",
        api_key="fixture-key",
    )

    def analyze_frames(self, frames):
        first = Path(frames[0].path if hasattr(frames[0], "path") else frames[0])
        source_name = "Source 1" if "source_001" in str(first) else "Source 2"
        shot_marker = first.stem
        return VisualAnalysis(
            visual_description=(
                f"{source_name} {shot_marker} shows detailed warehouse and logistics operations."
            ),
            entities=Entities(
                objects=[source_name, shot_marker, "warehouse"],
                locations=["distribution center"],
            ),
            actions=["handling packages", "logistics operations"],
            scene_type="warehouse operations",
            camera=CameraDescriptor(shot_scale="wide", camera_motion="static", composition="centered"),
            ocr_text=f"{source_name} {shot_marker}",
            time_period="contemporary",
            confidence=0.99,
        )


def _rotate_fixture_rankings(result, payload):
    """Make the explicit fixture backend choose successive analyzed shots per beat."""

    def rotate(rows, beat_id):
        if not rows:
            return rows
        number = int(str(beat_id).rsplit("_", 1)[-1])
        offset = ((number - 1) // 2) % len(rows)
        ordered = list(rows[offset:]) + list(rows[:offset])
        for index, row in enumerate(ordered):
            row["semantic_relevance"] = 0.95 - index / max(20.0, len(ordered) * 2.0)
        return ordered

    if "ranked_candidates" in result:
        result["ranked_candidates"] = rotate(
            result["ranked_candidates"], payload.get("query_id", "beat_0001")
        )
    for beat in result.get("beats", []):
        beat["ranked_candidates"] = rotate(beat["ranked_candidates"], beat["beat_id"])
    return result


def _fixture_providers(*, ranking_transform=None) -> AutonomousAgentProviders:
    ranking_transform = ranking_transform or _rotate_fixture_rankings
    semantic_llm = _AutomaticBackend(
        model="fixture-production-llm",
        transform=ranking_transform,
    )
    semantic_vlm = _AutomaticBackend(model="fixture-production-vlm", visual=True)
    marker = SimpleNamespace(
        name="explicit-fixture-marker",
        model_name="fixture-marker-v1",
        config=SimpleNamespace(
            model="fixture-marker-v1",
            api_mode="responses",
            base_url="offline://fixture",
            api_key="fixture-key",
        ),
    )
    bundle = ProductionBackendBundle(
        asr_backend=_FixtureAgentASR(),
        visual_analyzer=_FixtureAgentVLM(),
        narrative_planner=marker,
        semantic_ranker_backend=semantic_llm,
        semantic_vlm_backend=semantic_vlm,
        broll_need_backend=marker,
        broll_ranker_backend=marker,
        broll_vlm_backend=marker,
        editing_planner_backend=marker,
        timeline_critic=marker,
        editing_agent=marker,
        user_instruction="explicit fixture autonomous E2E",
    )
    return AutonomousAgentProviders(
        production_backends=bundle,
        planning_provider=DeterministicFixturePlanningProvider(),
        tts_provider=DeterministicFixtureTTSProvider(),
    )
