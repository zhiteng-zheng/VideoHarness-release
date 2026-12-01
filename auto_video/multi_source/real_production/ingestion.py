from __future__ import annotations

import hashlib
import json
import shutil
from contextlib import nullcontext
from threading import Lock
from datetime import datetime, timezone
from dataclasses import dataclass
from pathlib import Path
from typing import Any, ContextManager, Mapping

from auto_video.audio_intelligence.asr_pipeline import ASRPipeline, FixtureASRBackend
from auto_video.audio_intelligence.transcript_schema import (
    Transcript,
    build_transcript,
    write_transcript,
)
from auto_video.model_inference.concurrency import bounded_ordered_map
from auto_video.model_inference.model_failover import (
    hf_to_hybrid_public_media_upgrade_allowed,
    public_media_to_inline_transport_allowed,
    legacy_relay_hybrid_backend_upgrade_allowed,
    sol_only_backend_identity,
)
from auto_video.multi_source import SourceDocumentBundle, build_multi_source_corpus
from auto_video.multi_source.editing.common import fingerprint, resolve_project_path, write_json_atomic
from auto_video.multi_source.io import (
    build_multi_source_manifest,
    load_multi_source_corpus,
    write_multi_source_manifest,
    write_source_registry,
)
from auto_video.pipeline.production_config import ProductionBackendBundle
from auto_video.shot_intelligence.analyzers import (
    ConservativeVisualExclusionError,
    NullVisualAnalyzer,
)
from auto_video.shot_intelligence.pipeline import PipelineConfig, ShotIntelligencePipeline
from auto_video.shot_intelligence.render_tools import (
    is_video_decode_corruption_failure,
    sha256_file,
)
from auto_video.shot_intelligence.scene_detection import probe_video
from auto_video.shot_intelligence.schema import ShotCatalog
from auto_video.source_identity import SourceAsset, SourceRegistry

from .project_schema import RealMultiSourceProjectSpec, RealSourceInput


REAL_SOURCE_ANALYSIS_VERSION = "real-source-analysis-v1"
PRODUCTION_MAX_CONCURRENT_FRAME_EXTRACTIONS = 64


@dataclass(frozen=True)
class RealSourceAnalysisConfig:
    scene_threshold: float = 0.35
    min_shot_duration: float = 0.20
    max_shot_duration: float = 12.0
    max_frame_edge: int = 960
    max_shots: int | None = None

    def validate(self) -> None:
        if not 0.0 < self.scene_threshold < 1.0:
            raise ValueError("real analysis scene_threshold must be in (0, 1)")
        if (
            self.min_shot_duration < 0
            or self.max_shot_duration <= 0
            or self.max_shot_duration < self.min_shot_duration
            or self.max_frame_edge <= 0
        ):
            raise ValueError("real analysis duration/edge settings are invalid")
        if self.max_shots is not None and self.max_shots <= 0:
            raise ValueError("real analysis max_shots must be positive")

    def to_dict(self) -> dict[str, Any]:
        return {
            "scene_threshold": self.scene_threshold,
            "min_shot_duration": self.min_shot_duration,
            "max_shot_duration": self.max_shot_duration,
            "max_frame_edge": self.max_frame_edge,
            "max_shots": self.max_shots,
        }


class RealSourceIngestor:
    def __init__(
        self,
        spec: RealMultiSourceProjectSpec,
        *,
        project_root: Path | str,
        output_root: Path | str,
        backends: ProductionBackendBundle,
        ffmpeg_path: Path | str,
        ffprobe_path: Path | str,
        config: RealSourceAnalysisConfig | None = None,
        source_analysis_budgets: Mapping[str, Mapping[str, Any]] | None = None,
        asr_execution_lock: ContextManager[Any] | None = None,
        source_analysis_workers: int = 1,
    ) -> None:
        if not isinstance(spec, RealMultiSourceProjectSpec):
            raise ValueError("real source ingestor requires RealMultiSourceProjectSpec")
        if not isinstance(backends, ProductionBackendBundle):
            raise ValueError("real source ingestor requires ProductionBackendBundle")
        if isinstance(backends.asr_backend, FixtureASRBackend):
            raise ValueError("real source ingestion cannot use fixture ASR")
        if isinstance(backends.visual_analyzer, NullVisualAnalyzer):
            raise ValueError("real source ingestion cannot use Null VLM analysis")
        self.spec = spec
        self.project_root = Path(project_root).expanduser().resolve()
        self.output_root = Path(output_root).expanduser().resolve()
        self.backends = backends
        self.ffmpeg = Path(ffmpeg_path).expanduser().resolve()
        self.ffprobe = Path(ffprobe_path).expanduser().resolve()
        if not self.ffmpeg.is_file() or not self.ffprobe.is_file():
            raise FileNotFoundError("real source ingestion requires explicit FFmpeg and FFprobe")
        self.config = config or RealSourceAnalysisConfig()
        self.config.validate()
        self.source_analysis_budgets = {
            str(source_id): dict(value)
            for source_id, value in (source_analysis_budgets or {}).items()
        }
        self.source_analysis_workers = int(source_analysis_workers)
        if self.source_analysis_workers <= 0:
            raise ValueError("source analysis workers must be positive")
        self.asr_execution_lock = asr_execution_lock
        if self.asr_execution_lock is None and self.source_analysis_workers > 1:
            if not getattr(self.backends.asr_backend, "supports_concurrent_transcription", False):
                self.asr_execution_lock = Lock()
        known_ids = {value.source_id for value in self.spec.sources}
        unknown = sorted(set(self.source_analysis_budgets) - known_ids)
        if unknown:
            raise ValueError(f"source analysis budgets contain unknown IDs: {unknown}")

    def analyze(self, *, resume: bool = True) -> dict[str, Any]:
        self.output_root.mkdir(parents=True, exist_ok=True)
        analyses = self._analyze_sources(resume=resume)
        registry = SourceRegistry.create(
            self.spec.project_id,
            [
                SourceAsset(
                    source_id=row["source_id"],
                    source_path=self.spec.require_source(row["source_id"]).video_path,
                    display_name=self.spec.require_source(row["source_id"]).display_name,
                    entity_id=row["source_id"],
                    duration=row["duration"],
                    sha256=row["video_sha256"],
                )
                for row in analyses
            ],
        )
        registry_path = self.output_root / "source_registry.json"
        write_source_registry(registry_path, registry)
        bundles: list[SourceDocumentBundle] = []
        artifact_paths: dict[str, tuple[Path, Path]] = {}
        for row in analyses:
            source_id = row["source_id"]
            transcript_path = Path(row["transcript_path"])
            catalog_path = Path(row["shot_catalog_path"])
            transcript = Transcript.from_dict(_read_json(transcript_path))
            catalog = ShotCatalog.from_dict(_read_json(catalog_path))
            bundles.append(
                SourceDocumentBundle(
                    source_id=source_id,
                    transcript=transcript,
                    shot_catalog=catalog,
                    registry=registry,
                )
            )
            artifact_paths[source_id] = (transcript_path, catalog_path)
        corpus = build_multi_source_corpus(registry, bundles)
        manifest = build_multi_source_manifest(
            corpus, artifact_paths, root=self.output_root
        )
        manifest_path = self.output_root / "multi_source_manifest.json"
        write_multi_source_manifest(manifest_path, manifest)
        load_multi_source_corpus(manifest_path, registry_path)
        return {
            "project_id": self.spec.project_id,
            "project_fingerprint": self.spec.fingerprint,
            "registry_path": str(registry_path),
            "registry_fingerprint": registry.fingerprint,
            "manifest_path": str(manifest_path),
            "corpus_fingerprint": corpus.fingerprint,
            "sources": analyses,
        }

    def _analyze_sources(self, *, resume: bool) -> list[dict[str, Any]]:
        def analyze_one(source: RealSourceInput) -> dict[str, Any]:
            try:
                analyzer = self.backends.visual_analyzer
                if self.source_analysis_workers > 1:
                    clone = getattr(analyzer, "clone_for_worker", None)
                    if not callable(clone):
                        raise RuntimeError(
                            "concurrent source analysis requires a cloneable VLM analyzer"
                        )
                    analyzer = clone()
                return self._analyze_source(
                    source, resume=resume, visual_analyzer=analyzer
                )
            except Exception as exc:
                raise RuntimeError(
                    f"source {source.source_id} stage source_analysis failed: "
                    f"{type(exc).__name__}: {exc}"
                ) from exc
        return bounded_ordered_map(
            self.spec.sources,
            analyze_one,
            max_workers=self.source_analysis_workers,
            thread_name_prefix="source-analysis",
        )

    def analyze_source(
        self,
        source_id: str,
        *,
        resume: bool = True,
    ) -> dict[str, Any]:
        """Analyze one source without committing a partial corpus manifest.

        Download-aware orchestration uses this boundary as soon as one verified
        media file is ready. The regular ``analyze`` call later revalidates the
        immutable per-source checkpoint and commits the complete registry and
        manifest only after the full selected source set exists.
        """

        self.output_root.mkdir(parents=True, exist_ok=True)
        source = self.spec.require_source(source_id)
        try:
            return self._analyze_source(source, resume=resume)
        except Exception as exc:
            raise RuntimeError(
                f"source {source.source_id} stage source_analysis failed: "
                f"{type(exc).__name__}: {exc}"
            ) from exc

    def prepare_source_frames(self, source_id: str) -> dict[str, Any]:
        """Extract and publish one source's frames before its serial ASR turn."""

        self.output_root.mkdir(parents=True, exist_ok=True)
        source = self.spec.require_source(source_id)
        video_path = resolve_project_path(self.project_root, source.video_path)
        if not video_path.is_file():
            raise FileNotFoundError(video_path)
        effective_max_shots = self.config.max_shots
        shot_sampling_strategy = "head"
        budget = self.source_analysis_budgets.get(source.source_id)
        if budget is not None:
            mode = str(budget.get("analysis_mode") or "")
            if mode not in {"full", "bounded_uniform"}:
                raise ValueError(
                    f"source {source.source_id} has invalid analysis budget mode: {mode}"
                )
            effective_max_shots = int(budget.get("max_shots") or 0)
            if not 24 <= effective_max_shots <= 240:
                raise ValueError(
                    f"source {source.source_id} analysis budget is outside [24, 240]"
                )
            shot_sampling_strategy = "uniform"
        request_limiter = getattr(
            self.backends.visual_analyzer,
            "request_limiter",
            None,
        )
        concurrent_vlm_batches = int(
            getattr(request_limiter, "max_concurrent_requests", 1) or 1
        )
        preparation = ShotIntelligencePipeline(
            analyzer=self.backends.visual_analyzer,
            ffmpeg=str(self.ffmpeg),
            ffprobe=str(self.ffprobe),
            config=PipelineConfig(
                scene_threshold=self.config.scene_threshold,
                min_shot_duration=self.config.min_shot_duration,
                max_shot_duration=self.config.max_shot_duration,
                max_frame_edge=self.config.max_frame_edge,
                max_shots=effective_max_shots,
                shot_sampling_strategy=shot_sampling_strategy,
                continue_on_analysis_error=False,
                max_concurrent_vlm_batches=concurrent_vlm_batches,
                max_concurrent_frame_extractions=(
                    PRODUCTION_MAX_CONCURRENT_FRAME_EXTRACTIONS
                ),
                frame_decode_policy="hybrid_nvdec",
            ),
        ).prepare_frames(
            video_path,
            output_dir=self.output_root / "sources" / source.source_id,
            warm_vlm=True,
        )
        return {
            "source_id": source.source_id,
            "shot_count": len(preparation["prepared"]),
            "frame_count": sum(
                len(item["frames"]) for item in preparation["prepared"]
            ),
            "decode_summary": dict(preparation.get("decode_summary") or {}),
            "checkpoint_path": str(
                self.output_root
                / "sources"
                / source.source_id
                / "frame_preparation.json"
            ),
        }

    def _analyze_source(
        self,
        source: RealSourceInput,
        *,
        resume: bool,
        visual_analyzer: Any = None,
    ) -> dict[str, Any]:
        progress_path = self.output_root / "sources" / source.source_id / "analysis_progress.json"

        def report(status):
            # Observability must not change production success/failure semantics.
            try:
                progress_path.parent.mkdir(parents=True, exist_ok=True)
                write_json_atomic(progress_path, {"source_id": source.source_id,
                    "status": status, "at": datetime.now(timezone.utc).isoformat()})
                print(f"[source-progress] {source.source_id} {status}", flush=True)
            except OSError:
                pass

        report("running")
        try:
            result = self._analyze_source_impl(
                source, resume=resume, visual_analyzer=visual_analyzer
            )
        except Exception:
            report("failed")
            raise
        report("completed")
        return result

    def _analyze_source_impl(
        self,
        source: RealSourceInput,
        *,
        resume: bool,
        visual_analyzer: Any = None,
    ) -> dict[str, Any]:
        visual_analyzer = visual_analyzer or self.backends.visual_analyzer
        video_path = resolve_project_path(self.project_root, source.video_path)
        if not video_path.is_file():
            raise FileNotFoundError(video_path)
        source_dir = self.output_root / "sources" / source.source_id
        source_dir.mkdir(parents=True, exist_ok=True)
        transcript_path = source_dir / "transcript.json"
        catalog_path = source_dir / "shot_catalog.json"
        semantic_path = source_dir / "semantic_shot_catalog.json"
        state_path = source_dir / "stage_state.json"
        source_probe = probe_video(video_path, str(self.ffprobe))
        video_sha = sha256_file(video_path)
        backend_identity = self.backends.identity()
        effective_max_shots = self.config.max_shots
        shot_sampling_strategy = "head"
        analysis_config = self.config.to_dict()
        budget = self.source_analysis_budgets.get(source.source_id)
        if budget is not None:
            mode = str(budget.get("analysis_mode") or "")
            if mode not in {"full", "bounded_uniform"}:
                raise ValueError(
                    f"source {source.source_id} has invalid analysis budget mode: {mode}"
                )
            effective_max_shots = int(budget.get("max_shots") or 0)
            if not 24 <= effective_max_shots <= 240:
                raise ValueError(
                    f"source {source.source_id} analysis budget is outside [24, 240]"
                )
            # Both modes remain inside the framework ceiling.  A `full` plan
            # covers every shot only when the source fits below max_shots;
            # an underestimated source is safely spread across the whole file.
            shot_sampling_strategy = "uniform"
            analysis_config = {
                **analysis_config,
                "max_shots": effective_max_shots,
                "shot_sampling_strategy": shot_sampling_strategy,
                "budget_decision": mode,
            }
        request_limiter = getattr(
            visual_analyzer,
            "request_limiter",
            None,
        )
        concurrent_vlm_batches = int(
            getattr(request_limiter, "max_concurrent_requests", 1) or 1
        )
        asr_visual_parallel_used = False
        input_fingerprint = fingerprint(
            {
                "version": REAL_SOURCE_ANALYSIS_VERSION,
                "source_id": source.source_id,
                "video_sha256": video_sha,
                "asr": backend_identity["asr"],
                "vlm": backend_identity["vlm"],
                "config": analysis_config,
            }
        )
        def persist_stage_state() -> None:
            state_payload = {
                "schema_version": "1.0.0",
                "source_id": source.source_id,
                "input_fingerprint": input_fingerprint,
                "production_backend_identity": {
                    "asr": backend_identity["asr"], "vlm": backend_identity["vlm"]
                },
                "analysis_config": analysis_config,
                "execution": {
                    # Execution-only scheduling does not alter the semantic
                    # stage fingerprint.  Recording it here keeps new runs
                    # auditable while old completed checkpoints remain valid.
                    "asr_visual_parallel_enabled": True,
                    "asr_visual_parallel_used": asr_visual_parallel_used,
                    "source_analysis_workers": self.source_analysis_workers,
                    "asr_execution_serialized": self.asr_execution_lock is not None,
                    "max_concurrent_frame_extractions": (
                        PRODUCTION_MAX_CONCURRENT_FRAME_EXTRACTIONS
                    ),
                    "max_concurrent_vlm_batches": concurrent_vlm_batches,
                },
                "artifacts": {
                    "transcript_sha256": sha256_file(transcript_path),
                    "shot_catalog_sha256": sha256_file(catalog_path),
                    "semantic_shot_catalog_sha256": sha256_file(semantic_path),
                },
            }
            state_payload["fingerprint"] = fingerprint(state_payload)
            write_json_atomic(state_path, state_payload)

        checkpoint_reused = False
        legacy_checkpoint = False
        failover_cooldown_migrated = False
        public_media_transport_migrated = False
        zero_shot_transport_reanalysis = False
        historical_model_reused = False
        effective_backend_identity = {
            "asr": backend_identity["asr"],
            "vlm": backend_identity["vlm"],
        }
        effective_stage_fingerprint = input_fingerprint
        analysis_policy_upgrade_deferred = False
        if resume and state_path.is_file():
            checkpoint_reused = self._can_resume(
                state_path,
                input_fingerprint=input_fingerprint,
                source_id=source.source_id,
                transcript_path=transcript_path,
                catalog_path=catalog_path,
                semantic_path=semantic_path,
            )
            if not checkpoint_reused:
                prior_state = _read_json(state_path)
                prior_backends = prior_state.get("production_backend_identity")
                current_backends = {
                    "asr": backend_identity["asr"],
                    "vlm": backend_identity["vlm"],
                }
                cooldown_only_change = isinstance(prior_backends, Mapping) and (
                    _failover_cooldown_only_change(prior_backends, current_backends)
                )
                retry_policy_only_change = isinstance(prior_backends, Mapping) and (
                    _failover_retry_policy_only_change(prior_backends, current_backends)
                )
                if cooldown_only_change or retry_policy_only_change:
                    prior_input_fingerprint = fingerprint(
                        {
                            "version": REAL_SOURCE_ANALYSIS_VERSION,
                            "source_id": source.source_id,
                            "video_sha256": video_sha,
                            "asr": prior_backends.get("asr"),
                            "vlm": prior_backends.get("vlm"),
                            "config": analysis_config,
                        }
                    )
                    checkpoint_reused = (
                        prior_state.get("input_fingerprint")
                        == prior_input_fingerprint
                        and self._can_resume(
                            state_path,
                            input_fingerprint=prior_input_fingerprint,
                            source_id=source.source_id,
                            transcript_path=transcript_path,
                            catalog_path=catalog_path,
                            semantic_path=semantic_path,
                        )
                    )
                    if checkpoint_reused:
                        migrated_state = dict(prior_state)
                        migrated_state.update(
                            {
                                "input_fingerprint": input_fingerprint,
                                "production_backend_identity": current_backends,
                            }
                        )
                        migrated_state.pop("fingerprint", None)
                        migrated_state["fingerprint"] = fingerprint(
                            migrated_state
                        )
                        write_json_atomic(state_path, migrated_state)
                        migration_reason = (
                            "execution-only-model-failover-cooldown-change"
                            if cooldown_only_change
                            else "execution-only-sol-astra-four-attempt-policy"
                        )
                        migration = {
                            "schema_version": "1.0.0",
                            "reason": migration_reason,
                            "source_id": source.source_id,
                            "prior_stage_fingerprint": prior_input_fingerprint,
                            "migrated_stage_fingerprint": input_fingerprint,
                            "prior_backend_identity": prior_backends,
                            "migrated_backend_identity": current_backends,
                            "analysis_recomputed": False,
                            "artifact_hashes_revalidated": True,
                        }
                        migration["fingerprint"] = fingerprint(migration)
                        write_json_atomic(
                            source_dir / (
                                "failover_cooldown_migration.json"
                                if cooldown_only_change
                                else "failover_retry_policy_migration.json"
                            ),
                            migration,
                        )
                        failover_cooldown_migrated = cooldown_only_change
                        effective_stage_fingerprint = input_fingerprint
            if not checkpoint_reused:
                prior_vlm = (
                    prior_backends.get("vlm")
                    if isinstance(prior_backends, Mapping)
                    else None
                )
                current_vlm = current_backends.get("vlm")
                if (
                    isinstance(prior_vlm, Mapping)
                    and isinstance(current_vlm, Mapping)
                    and prior_backends.get("asr") == current_backends["asr"]
                    and _transport_endpoint_only_change(prior_vlm, current_vlm)
                    and (
                        _validated_transport_endpoint_profile_migration(
                            self.output_root, prior_vlm, current_vlm
                        )
                        or _validated_transport_endpoint_profile_restoration(
                            self.output_root, prior_vlm, current_vlm
                        )
                    )
                ):
                    prior_input_fingerprint = fingerprint(
                        {
                            "version": REAL_SOURCE_ANALYSIS_VERSION,
                            "source_id": source.source_id,
                            "video_sha256": video_sha,
                            "asr": prior_backends["asr"],
                            "vlm": prior_vlm,
                            "config": analysis_config,
                        }
                    )
                    checkpoint_reused = self._can_resume(
                        state_path,
                        input_fingerprint=prior_input_fingerprint,
                        source_id=source.source_id,
                        transcript_path=transcript_path,
                        catalog_path=catalog_path,
                        semantic_path=semantic_path,
                    )
                    if checkpoint_reused:
                        migrated_state = dict(prior_state)
                        migrated_state.update(
                            {
                                "input_fingerprint": input_fingerprint,
                                "production_backend_identity": current_backends,
                            }
                        )
                        migrated_state.pop("fingerprint", None)
                        migrated_state["fingerprint"] = fingerprint(migrated_state)
                        restored_to_relay = _validated_transport_endpoint_profile_restoration(
                            self.output_root, prior_vlm, current_vlm
                        )
                        migration = {
                            "schema_version": "1.0.0",
                            "reason": (
                                "loopback-to-relay-transport-restoration"
                                if restored_to_relay
                                else "relay-to-loopback-transport-recovery"
                            ),
                            "migrated_at": datetime.now(timezone.utc).isoformat(),
                            "source_id": source.source_id,
                            "prior_stage_fingerprint": prior_input_fingerprint,
                            "migrated_stage_fingerprint": input_fingerprint,
                            "prior_backend_identity": prior_backends,
                            "migrated_backend_identity": current_backends,
                            "artifact_hashes": dict(prior_state.get("artifacts") or {}),
                            "analysis_recomputed": False,
                            "artifact_hashes_revalidated": True,
                            "semantic_gate_relaxation": False,
                            "secrets_recorded": False,
                        }
                        migration["fingerprint"] = fingerprint(migration)
                        write_json_atomic(
                            source_dir
                            / (
                                "transport_endpoint_restoration.json"
                                if restored_to_relay
                                else "transport_endpoint_migration.json"
                            ),
                            migration,
                        )
                        write_json_atomic(state_path, migrated_state)
                        effective_stage_fingerprint = input_fingerprint
                        effective_backend_identity = current_backends
            if not checkpoint_reused:
                prior_vlm = (
                    prior_backends.get("vlm")
                    if isinstance(prior_backends, Mapping)
                    else None
                )
                migrated_sol_vlm = (
                    sol_only_backend_identity(prior_vlm)
                    if isinstance(prior_vlm, Mapping)
                    else None
                )
                if (
                    isinstance(prior_vlm, Mapping)
                    and prior_backends.get("asr") == current_backends["asr"]
                    and (
                        migrated_sol_vlm == current_backends["vlm"]
                        or _failover_retry_policy_only_change(
                            {"asr": prior_backends["asr"], "vlm": migrated_sol_vlm},
                            current_backends,
                        )
                    )
                    and _validated_terra_to_sol_profile_migration(
                        self.output_root,
                        prior_vlm,
                        migrated_sol_vlm,
                        current_backends["vlm"],
                    )
                ):
                    prior_input_fingerprint = fingerprint(
                        {
                            "version": REAL_SOURCE_ANALYSIS_VERSION,
                            "source_id": source.source_id,
                            "video_sha256": video_sha,
                            "asr": prior_backends["asr"],
                            "vlm": prior_vlm,
                            "config": analysis_config,
                        }
                    )
                    checkpoint_reused = self._can_resume(
                        state_path,
                        input_fingerprint=prior_input_fingerprint,
                        source_id=source.source_id,
                        transcript_path=transcript_path,
                        catalog_path=catalog_path,
                        semantic_path=semantic_path,
                    )
                    if checkpoint_reused:
                        effective_stage_fingerprint = prior_input_fingerprint
                        effective_backend_identity = dict(prior_backends)
                        historical_model_reused = True
            if not checkpoint_reused:
                prior_vlm = (
                    prior_backends.get("vlm")
                    if isinstance(prior_backends, Mapping)
                    else None
                )
                current_vlm = current_backends.get("vlm")
                if (
                    isinstance(prior_vlm, Mapping)
                    and isinstance(current_vlm, Mapping)
                    and prior_backends.get("asr") == current_backends["asr"]
                    and (hf_to_hybrid_public_media_upgrade_allowed(prior_vlm, current_vlm)
                         or public_media_to_inline_transport_allowed(prior_vlm, current_vlm))
                    and _validated_current_hybrid_profile(
                        self.output_root, current_vlm
                    )
                ):
                    prior_input_fingerprint = fingerprint(
                        {
                            "version": REAL_SOURCE_ANALYSIS_VERSION,
                            "source_id": source.source_id,
                            "video_sha256": video_sha,
                            "asr": prior_backends["asr"],
                            "vlm": prior_vlm,
                            "config": analysis_config,
                        }
                    )
                    checkpoint_reused = self._can_resume(
                        state_path,
                        input_fingerprint=prior_input_fingerprint,
                        source_id=source.source_id,
                        transcript_path=transcript_path,
                        catalog_path=catalog_path,
                        semantic_path=semantic_path,
                    )
                    if checkpoint_reused:
                        migrated_state = dict(prior_state)
                        migrated_state.update(
                            {
                                "input_fingerprint": input_fingerprint,
                                "production_backend_identity": current_backends,
                            }
                        )
                        migrated_state.pop("fingerprint", None)
                        migrated_state["fingerprint"] = fingerprint(
                            migrated_state
                        )
                        migration = {
                            "schema_version": "1.0.0",
                            "reason": ("cliproxy-public-urls-to-inline-image-bytes"
                                       if public_media_to_inline_transport_allowed(prior_vlm, current_vlm)
                                       else "hf-to-hybrid-public-media-transport"),
                            "migrated_at": datetime.now(timezone.utc).isoformat(),
                            "source_id": source.source_id,
                            "prior_stage_fingerprint": prior_input_fingerprint,
                            "migrated_stage_fingerprint": input_fingerprint,
                            "prior_backend_identity": prior_backends,
                            "migrated_backend_identity": current_backends,
                            "artifact_hashes": dict(
                                prior_state.get("artifacts") or {}
                            ),
                            "analysis_recomputed": False,
                            "artifact_hashes_revalidated": True,
                            "semantic_gate_relaxation": False,
                            "secrets_recorded": False,
                        }
                        migration["fingerprint"] = fingerprint(migration)
                        write_json_atomic(
                            source_dir / "public_media_transport_migration.json",
                            migration,
                        )
                        write_json_atomic(state_path, migrated_state)
                        public_media_transport_migrated = True
                        effective_stage_fingerprint = input_fingerprint
                        effective_backend_identity = current_backends
            if not checkpoint_reused:
                prior_vlm = (
                    prior_backends.get("vlm")
                    if isinstance(prior_backends, Mapping)
                    else None
                )
                current_vlm = current_backends.get("vlm")
                if (
                    isinstance(prior_vlm, Mapping)
                    and isinstance(current_vlm, Mapping)
                    and prior_backends.get("asr") == current_backends["asr"]
                    and legacy_relay_hybrid_backend_upgrade_allowed(
                        "vlm", prior_vlm, current_vlm
                    )
                    and _validated_legacy_relay_hybrid_profile_migration(
                        self.output_root,
                        prior_vlm,
                        current_vlm,
                    )
                ):
                    prior_input_fingerprint = fingerprint(
                        {
                            "version": REAL_SOURCE_ANALYSIS_VERSION,
                            "source_id": source.source_id,
                            "video_sha256": video_sha,
                            "asr": prior_backends["asr"],
                            "vlm": prior_vlm,
                            "config": analysis_config,
                        }
                    )
                    checkpoint_reused = self._can_resume(
                        state_path,
                        input_fingerprint=prior_input_fingerprint,
                        source_id=source.source_id,
                        transcript_path=transcript_path,
                        catalog_path=catalog_path,
                        semantic_path=semantic_path,
                    )
                    if checkpoint_reused:
                        effective_stage_fingerprint = prior_input_fingerprint
                        effective_backend_identity = dict(prior_backends)
                        historical_model_reused = True
            if not checkpoint_reused:
                # The maximum-shot-duration safeguard was added after earlier
                # production checkpoints existed. Prove that this is the only
                # config delta before either migrating an already-compliant
                # catalog or re-running just Shot Intelligence. Any unrelated
                # input/backend/config change remains fail-closed.
                legacy_analysis_config = dict(analysis_config)
                legacy_analysis_config.pop("max_shot_duration", None)
                legacy_input_fingerprint = fingerprint(
                    {
                        "version": REAL_SOURCE_ANALYSIS_VERSION,
                        "source_id": source.source_id,
                        "video_sha256": video_sha,
                        "asr": backend_identity["asr"],
                        "vlm": backend_identity["vlm"],
                        "config": legacy_analysis_config,
                    }
                )
                legacy_checkpoint = self._can_resume(
                    state_path,
                    input_fingerprint=legacy_input_fingerprint,
                    source_id=source.source_id,
                    transcript_path=transcript_path,
                    catalog_path=catalog_path,
                    semantic_path=semantic_path,
                )
                if legacy_checkpoint:
                    existing_catalog = ShotCatalog.from_dict(
                        _read_json(catalog_path)
                    )
                    analysis_policy_upgrade_deferred = any(
                        shot.end_time - shot.start_time
                        > self.config.max_shot_duration + 1e-6
                        for shot in existing_catalog.shots
                    )
                    # Source trees are intentionally outside the completed-run
                    # rollback transaction. Reusing the fully validated legacy
                    # generation is safe; overwriting it in place during resume
                    # is not. New sources use the bounded-shot policy
                    # immediately, while an older oversized catalog remains
                    # intact until a dedicated staged source-generation swap is
                    # available or a same-subject analyzed route replaces it.
                    checkpoint_reused = True
                    effective_stage_fingerprint = legacy_input_fingerprint
                    transcript = Transcript.from_dict(
                        _read_json(transcript_path)
                    )
                    catalog = existing_catalog
                else:
                    checkpoint_reused = False
            if not checkpoint_reused and not legacy_checkpoint:
                prior_vlm = (
                    prior_backends.get("vlm")
                    if isinstance(prior_backends, Mapping)
                    else None
                )
                current_vlm = current_backends.get("vlm")
                prior_input_fingerprint = (
                    fingerprint(
                        {
                            "version": REAL_SOURCE_ANALYSIS_VERSION,
                            "source_id": source.source_id,
                            "video_sha256": video_sha,
                            "asr": prior_backends.get("asr"),
                            "vlm": prior_vlm,
                            "config": analysis_config,
                        }
                    )
                    if isinstance(prior_backends, Mapping)
                    and isinstance(prior_vlm, Mapping)
                    else ""
                )
                same_current_identity = (
                    prior_state.get("input_fingerprint") == input_fingerprint
                )
                exact_hf_to_hybrid_identity = bool(
                    isinstance(prior_vlm, Mapping)
                    and isinstance(current_vlm, Mapping)
                    and prior_backends.get("asr") == current_backends["asr"]
                    and prior_state.get("input_fingerprint")
                    == prior_input_fingerprint
                    and hf_to_hybrid_public_media_upgrade_allowed(
                        prior_vlm, current_vlm
                    )
                    and _validated_current_hybrid_profile(
                        self.output_root, current_vlm
                    )
                )
                stored_fingerprint = str(
                    prior_state.get("input_fingerprint") or ""
                )
                zero_shot_transport_reanalysis = bool(
                    (same_current_identity or exact_hf_to_hybrid_identity)
                    and self._can_resume(
                        state_path,
                        input_fingerprint=stored_fingerprint,
                        source_id=source.source_id,
                        transcript_path=transcript_path,
                        catalog_path=catalog_path,
                        semantic_path=semantic_path,
                        require_nonempty_shots=False,
                    )
                    and _zero_shot_media_prefetch_checkpoint(catalog_path)
                )
                if zero_shot_transport_reanalysis:
                    _archive_zero_shot_transport_checkpoint(
                        source_dir=source_dir,
                        state_path=state_path,
                        transcript_path=transcript_path,
                        catalog_path=catalog_path,
                        semantic_path=semantic_path,
                        prior_state=prior_state,
                        current_input_fingerprint=input_fingerprint,
                    )
                else:
                    raise RuntimeError(
                        f"source {source.source_id} completed checkpoint is incompatible with "
                        "the frozen resume inputs; refusing to overwrite completed analysis. "
                        "Repair or explicitly reset this source checkpoint before rerunning."
                    )
            if checkpoint_reused:
                transcript = Transcript.from_dict(_read_json(transcript_path))
                catalog = ShotCatalog.from_dict(_read_json(catalog_path))
                reused = True
        if not checkpoint_reused:
            transcript = (
                _load_reusable_partial_transcript(
                    transcript_path,
                    source_id=source.source_id,
                    video_path=video_path,
                    backend_name=self.backends.asr_backend.name,
                    source_duration=float(source_probe["duration"]),
                )
                if resume
                else None
            )

            def run_asr() -> Transcript:
                lock = self.asr_execution_lock or nullcontext()
                with lock:
                    try:
                        value = ASRPipeline(self.backends.asr_backend).run(
                            video_path, source_id=source.source_id
                        )
                        write_transcript(transcript_path, value)
                        return value
                    except Exception as exc:
                        no_speech = _is_no_speech_result(exc)
                        undecodable_audio = _is_undecodable_audio_result(exc)
                        if no_speech or undecodable_audio:
                            failure_summary = _bounded_failure_summary(exc)
                            value = build_transcript(
                                video_path,
                                (),
                                source_id=source.source_id,
                                backend=self.backends.asr_backend.name,
                                provenance={
                                    **dict(self.backends.asr_backend.provenance or {}),
                                    "speech_status": (
                                        "audio_decode_failed"
                                        if undecodable_audio
                                        else "no_speech_detected"
                                    ),
                                    "segment_count": 0,
                                    "visual_only_source": True,
                                    **(
                                        {
                                            "asr_failure_class": "undecodable_audio_stream",
                                            "asr_failure_summary": failure_summary,
                                            "asr_failure_sha256": hashlib.sha256(
                                                str(exc).encode(
                                                    "utf-8", errors="replace"
                                                )
                                            ).hexdigest(),
                                        }
                                        if undecodable_audio
                                        else {}
                                    ),
                                },
                            )
                            write_transcript(transcript_path, value)
                            return value
                        raise RuntimeError(
                            f"source {source.source_id} stage ASR failed: {exc}"
                        ) from exc

            def run_visual_analysis() -> ShotCatalog:
                try:
                    pipeline = ShotIntelligencePipeline(
                        analyzer=visual_analyzer,
                        ffmpeg=str(self.ffmpeg),
                        ffprobe=str(self.ffprobe),
                        config=PipelineConfig(
                            scene_threshold=self.config.scene_threshold,
                            min_shot_duration=self.config.min_shot_duration,
                            max_shot_duration=self.config.max_shot_duration,
                            max_frame_edge=self.config.max_frame_edge,
                            max_shots=effective_max_shots,
                            shot_sampling_strategy=shot_sampling_strategy,
                            continue_on_analysis_error=False,
                            max_concurrent_vlm_batches=concurrent_vlm_batches,
                            max_concurrent_frame_extractions=(
                                PRODUCTION_MAX_CONCURRENT_FRAME_EXTRACTIONS
                            ),
                            frame_decode_policy="hybrid_nvdec",
                        ),
                    )
                    pipeline.run(
                        video_path,
                        output_dir=source_dir,
                        source_id=source.source_id,
                    )
                    completed_catalog = ShotCatalog.from_dict(
                        _read_json(catalog_path)
                    )
                    if not completed_catalog.shots:
                        raise RuntimeError(
                            "source visual analysis produced zero eligible shots; "
                            "the transport-failed result was not committed"
                        )
                    return completed_catalog
                except Exception as exc:
                    decode_failure = is_video_decode_corruption_failure(exc)
                    vlm_policy_failure = isinstance(
                        exc, ConservativeVisualExclusionError
                    )
                    if decode_failure or vlm_policy_failure:
                        reason = (
                            "undecodable_video_stream"
                            if decode_failure
                            else "vlm_content_policy_exhausted"
                        )
                        failure_summary = _bounded_failure_summary(exc)
                        failure_sha256 = hashlib.sha256(
                            str(exc).encode("utf-8", errors="replace")
                        ).hexdigest()
                        catalog = ShotCatalog(
                            source_id=source.source_id,
                            source_video=str(video_path),
                            source_duration=round(float(source_probe["duration"]), 3),
                            detection={
                                "method": (
                                    "source-level-decode-failure"
                                    if decode_failure
                                    else "source-level-vlm-policy-failure"
                                ),
                                "source": (
                                    "ffmpeg-frame-extraction"
                                    if decode_failure else "vlm-analysis"
                                ),
                                "threshold": self.config.scene_threshold,
                                "scene_change_count": 0,
                                "maximum_shot_duration": self.config.max_shot_duration,
                                "shot_count": 0,
                                "detected_shot_count": 0,
                                "partial": False,
                                "shot_sampling_strategy": shot_sampling_strategy,
                                "source_unavailable": True,
                            },
                            analysis={
                                "analyzer": visual_analyzer.name,
                                "frame_sampling": ["beginning", "middle", "ending"],
                                "analysis_error_count": 1,
                                "analysis_errors": [
                                    {
                                        "source_id": source.source_id,
                                        "error_class": reason,
                                        "error": failure_summary,
                                        "error_sha256": failure_sha256,
                                    }
                                ],
                                "source_unavailable": True,
                                "semantic_candidate_eligible": False,
                                "replacement_required": True,
                            },
                            shots=[],
                        )
                        write_json_atomic(catalog_path, catalog.to_dict())
                        write_json_atomic(
                            source_dir / "source_unavailable.json",
                            {
                                "schema_version": "1.0.0",
                                "source_id": source.source_id,
                                "video_sha256": video_sha,
                                "reason": reason,
                                "failure_summary": failure_summary,
                                "failure_sha256": failure_sha256,
                                "semantic_candidate_eligible": False,
                                "replacement_required": True,
                                "pipeline_action": (
                                    "continue-with-zero-candidate-source-and-request-"
                                    "replacement-through-capacity-recovery"
                                ),
                            },
                        )
                        return catalog
                    raise RuntimeError(
                        f"source {source.source_id} stage "
                        f"Shot Intelligence/VLM failed: {exc}"
                    ) from exc

            if transcript is None:
                # ASR and visual preparation depend only on the immutable source
                # file.  Run those two branches together, then join before any
                # source manifest or stage checkpoint is committed. The shared
                # ASR lock serializes one local model across concurrent sources.
                asr_visual_parallel_used = True

                def run_branch(name: str) -> Transcript | ShotCatalog:
                    if name == "asr":
                        return run_asr()
                    if name == "visual":
                        return run_visual_analysis()
                    raise ValueError(f"unknown source analysis branch: {name}")

                branch_results = bounded_ordered_map(
                    ("asr", "visual"),
                    run_branch,
                    max_workers=2,
                    thread_name_prefix="source-analysis-branch",
                )
                transcript = branch_results[0]
                catalog = branch_results[1]
                if not isinstance(transcript, Transcript):
                    raise TypeError("ASR branch did not return a Transcript")
                if not isinstance(catalog, ShotCatalog):
                    raise TypeError("visual branch did not return a ShotCatalog")
            else:
                catalog = run_visual_analysis()
            write_json_atomic(semantic_path, catalog.to_dict())
            persist_stage_state()
            reused = False
        if transcript.source_id != source.source_id or catalog.source_id != source.source_id:
            raise ValueError(f"source {source.source_id} identity did not propagate through analysis")
        return {
            "source_id": source.source_id,
            "video_path": str(video_path),
            "video_sha256": video_sha,
            # Shot Catalog owns the canonical millisecond media boundary.  Use
            # that exact serialized value in the registry so a probe value such
            # as 943.297551 cannot conflict with the catalog's 943.298 endpoint.
            # This is precision normalization, not an out-of-range tolerance.
            "duration": catalog.source_duration,
            "transcript_path": str(transcript_path),
            "shot_catalog_path": str(catalog_path),
            "semantic_shot_catalog_path": str(semantic_path),
            "segment_count": len(transcript.segments),
            "shot_count": len(catalog.shots),
            "source_unavailable": bool(
                catalog.analysis.get("source_unavailable", False)
            ),
            "stage_fingerprint": effective_stage_fingerprint,
            "cache_reused": reused,
            "analysis_policy_upgrade_deferred": analysis_policy_upgrade_deferred,
            "failover_cooldown_migrated": failover_cooldown_migrated,
            "public_media_transport_migrated": public_media_transport_migrated,
            "zero_shot_transport_reanalysis": zero_shot_transport_reanalysis,
            "historical_model_reused": historical_model_reused,
            "backend_identity": effective_backend_identity,
        }

    @staticmethod
    def _can_resume(
        state_path: Path,
        *,
        input_fingerprint: str,
        source_id: str,
        transcript_path: Path,
        catalog_path: Path,
        semantic_path: Path,
        require_nonempty_shots: bool = True,
    ) -> bool:
        if not all(path.is_file() for path in (state_path, transcript_path, catalog_path, semantic_path)):
            return False
        try:
            state = _read_json(state_path)
            declared = state.get("fingerprint")
            identity = {key: value for key, value in state.items() if key != "fingerprint"}
            if declared != fingerprint(identity):
                return False
            if state.get("source_id") != source_id or state.get("input_fingerprint") != input_fingerprint:
                return False
            artifacts = state.get("artifacts")
            if not isinstance(artifacts, Mapping):
                return False
            if artifacts.get("transcript_sha256") != sha256_file(transcript_path):
                return False
            if artifacts.get("shot_catalog_sha256") != sha256_file(catalog_path):
                return False
            if artifacts.get("semantic_shot_catalog_sha256") != sha256_file(semantic_path):
                return False
            transcript = Transcript.from_dict(_read_json(transcript_path))
            catalog = ShotCatalog.from_dict(_read_json(catalog_path))
            semantic = ShotCatalog.from_dict(_read_json(semantic_path))
            return (
                transcript.source_id == source_id
                and catalog.source_id == source_id
                and semantic.to_dict() == catalog.to_dict()
                and (
                    not require_nonempty_shots
                    or bool(catalog.shots)
                    or catalog.detection.get("source_unavailable") is True
                )
            )
        except Exception:
            return False


def _zero_shot_media_prefetch_checkpoint(catalog_path: Path) -> bool:
    try:
        catalog = _read_json(catalog_path)
        analysis = catalog.get("analysis")
        errors = analysis.get("analysis_errors") if isinstance(analysis, Mapping) else None
        return bool(
            isinstance(catalog.get("shots"), list)
            and not catalog["shots"]
            and isinstance(errors, list)
            and errors
            and all(
                isinstance(row, Mapping)
                and row.get("error") == "media_prefetch_failed"
                and row.get("disposition") == "exclude_shot_before_vlm"
                for row in errors
            )
        )
    except (OSError, TypeError, ValueError):
        return False


def _archive_zero_shot_transport_checkpoint(
    *,
    source_dir: Path,
    state_path: Path,
    transcript_path: Path,
    catalog_path: Path,
    semantic_path: Path,
    prior_state: Mapping[str, Any],
    current_input_fingerprint: str,
) -> None:
    """Preserve a transport-failed catalog before bounded visual reanalysis."""

    prior_fingerprint = str(prior_state.get("fingerprint") or "")
    if len(prior_fingerprint) != 64:
        raise ValueError("zero-shot checkpoint has no valid fingerprint")
    archive = (
        source_dir
        / "checkpoint_repairs"
        / f"zero_shot_public_media_{prior_fingerprint[:16]}"
    )
    archive.mkdir(parents=True, exist_ok=True)
    files = {
        "stage_state.json": state_path,
        "shot_catalog.json": catalog_path,
        "semantic_shot_catalog.json": semantic_path,
    }
    archived_hashes: dict[str, str] = {}
    for name, source in files.items():
        expected = sha256_file(source)
        destination = archive / name
        if destination.exists():
            if sha256_file(destination) != expected:
                raise RuntimeError(
                    f"zero-shot checkpoint archive changed: {destination}"
                )
        else:
            shutil.copy2(source, destination)
        archived_hashes[name] = expected
    audit = {
        "schema_version": "1.0.0",
        "reason": "zero-shot-public-media-prefetch-reanalysis",
        "source_id": str(prior_state.get("source_id") or ""),
        "prior_stage_fingerprint": str(
            prior_state.get("input_fingerprint") or ""
        ),
        "current_stage_fingerprint": current_input_fingerprint,
        "archive": str(archive.relative_to(source_dir)),
        "archived_hashes": archived_hashes,
        "transcript_sha256": sha256_file(transcript_path),
        "analysis_recomputed": True,
        "transcript_recomputed": False,
        "semantic_gate_relaxation": False,
        "secrets_recorded": False,
    }
    audit["fingerprint"] = fingerprint(audit)
    write_json_atomic(
        source_dir / "zero_shot_transport_reanalysis.json", audit
    )


def _validated_current_hybrid_profile(
    output_root: Path,
    current_vlm: Mapping[str, Any],
) -> bool:
    """Bind a source-only transport migration to the frozen root profile."""

    try:
        profile_path = output_root / "resume_runtime_profile.json"
        if not profile_path.is_file() and current_vlm.get("public_media") is None:
            # Download/analysis overlap precedes root profile creation. Its
            # audited selection and the caller's exact source/backend/artifact
            # checks bind this transport-only migration before request creation.
            from auto_video.web_search.recovery import is_in_progress_pre_request_acquisition
            return is_in_progress_pre_request_acquisition(output_root)
        profile = _read_json(output_root / "resume_runtime_profile.json")
        if profile.get("fingerprint") != fingerprint(
            {key: value for key, value in profile.items() if key != "fingerprint"}
        ):
            return False
        profile_vlm = profile["provider_identity"]["production_backends"]["vlm"]
        stage_vlm = dict(current_vlm)
        stage_vlm.pop("analysis_prompt_sha256", None)
        if current_vlm.get("public_media") is None:
            audit_path = output_root / "resume_runtime_profile_inline_image_transport.json"
            previous_path = output_root / "resume_runtime_profile.before_inline_image_transport.json"
            if not audit_path.exists() and not previous_path.exists():
                return (profile["arguments"].get("inference_provider") == "cliproxy"
                        and stage_vlm == profile_vlm)
            audit = _read_json(output_root / "resume_runtime_profile_inline_image_transport.json")
            previous = _read_json(output_root / "resume_runtime_profile.before_inline_image_transport.json")
            for payload in (audit, previous):
                if payload.get("fingerprint") != fingerprint({k: v for k, v in payload.items() if k != "fingerprint"}):
                    return False
            if (audit.get("reason") != "cliproxy-public-urls-to-inline-image-bytes"
                    or audit.get("prior_profile_fingerprint") != previous.get("fingerprint")
                    or audit.get("activated_profile_fingerprint") != profile.get("fingerprint")
                    or audit.get("semantic_gate_relaxation") is not False
                    or profile["arguments"].get("inference_provider") != "cliproxy"):
                return False
        return stage_vlm == profile_vlm
    except (OSError, KeyError, TypeError, ValueError):
        return False


def _without_transport_endpoint(value: Any) -> Any:
    if isinstance(value, Mapping):
        return {
            key: _without_transport_endpoint(item)
            for key, item in value.items()
            if key not in {"base_url", "base_url_sha256"}
        }
    if isinstance(value, list):
        return [_without_transport_endpoint(item) for item in value]
    return value


def _identity_base_urls(value: Any) -> set[str]:
    urls: set[str] = set()
    if isinstance(value, Mapping):
        for key, item in value.items():
            if key == "base_url" and isinstance(item, str) and item:
                urls.add(item.rstrip("/"))
            else:
                urls.update(_identity_base_urls(item))
    elif isinstance(value, list):
        for item in value:
            urls.update(_identity_base_urls(item))
    return urls


def _transport_endpoint_only_change(
    previous: Mapping[str, Any], current: Mapping[str, Any]
) -> bool:
    return previous != current and _without_transport_endpoint(
        previous
    ) == _without_transport_endpoint(current)


def _validated_transport_endpoint_profile_migration(
    output_root: Path,
    previous_vlm: Mapping[str, Any],
    current_vlm: Mapping[str, Any],
) -> bool:
    try:
        audit = _read_json(
            output_root / "resume_runtime_profile_transport_recovery.json"
        )
        previous = _read_json(
            output_root / "resume_runtime_profile.before_transport_recovery.json"
        )
        current = _read_json(output_root / "resume_runtime_profile.json")
        for payload in (audit, previous, current):
            if payload.get("fingerprint") != fingerprint(
                {key: value for key, value in payload.items() if key != "fingerprint"}
            ):
                return False
        if (
            audit.get("reason")
            != "tailscale-relay-http-402-to-local-cliproxy-transport-recovery"
            or audit.get("prior_profile_fingerprint") != previous.get("fingerprint")
            or audit.get("activated_profile_fingerprint") != current.get("fingerprint")
            or audit.get("models_and_policies_unchanged") is not True
            or audit.get("semantic_gate_relaxation") is not False
            or audit.get("secrets_recorded") is not False
        ):
            return False
        previous_profile_vlm = previous["provider_identity"]["production_backends"][
            "vlm"
        ]
        current_profile_vlm = current["provider_identity"]["production_backends"][
            "vlm"
        ]
        prior_stage_vlm = dict(previous_vlm)
        next_stage_vlm = dict(current_vlm)
        prior_stage_vlm.pop("analysis_prompt_sha256", None)
        next_stage_vlm.pop("analysis_prompt_sha256", None)
        return (
            prior_stage_vlm == previous_profile_vlm
            and next_stage_vlm == current_profile_vlm
            and _transport_endpoint_only_change(
                previous_profile_vlm, current_profile_vlm
            )
        )
    except (OSError, KeyError, TypeError, ValueError):
        return False


def _validated_transport_endpoint_profile_restoration(
    output_root: Path,
    previous_vlm: Mapping[str, Any],
    current_vlm: Mapping[str, Any],
) -> bool:
    """Validate an audited return from loopback transport to the exact Relay profile."""

    try:
        recovery = _read_json(
            output_root / "resume_runtime_profile_transport_recovery.json"
        )
        restoration = _read_json(
            output_root / "resume_runtime_profile_transport_restoration.json"
        )
        restored_profile = _read_json(output_root / "resume_runtime_profile.json")
        relay_backup = _read_json(
            output_root / "resume_runtime_profile.before_transport_recovery.json"
        )
        for payload in (recovery, restoration, restored_profile, relay_backup):
            if payload.get("fingerprint") != fingerprint(
                {key: value for key, value in payload.items() if key != "fingerprint"}
            ):
                return False
        if (
            recovery.get("reason")
            != "tailscale-relay-http-402-to-local-cliproxy-transport-recovery"
            or restoration.get("reason")
            != "user-required-tailscale-relay-restoration"
            or recovery.get("prior_profile_fingerprint")
            != relay_backup.get("fingerprint")
            or restoration.get("local_profile_fingerprint")
            != recovery.get("activated_profile_fingerprint")
            or restoration.get("restored_profile_fingerprint")
            != restored_profile.get("fingerprint")
            or restored_profile != relay_backup
            or restoration.get("models_and_policies_unchanged") is not True
            or restoration.get("semantic_gate_relaxation") is not False
            or restoration.get("secrets_recorded") is not False
        ):
            return False
        restored_profile_vlm = restored_profile["provider_identity"][
            "production_backends"
        ]["vlm"]
        prior_stage_vlm = dict(previous_vlm)
        current_stage_vlm = dict(current_vlm)
        prior_stage_vlm.pop("analysis_prompt_sha256", None)
        current_stage_vlm.pop("analysis_prompt_sha256", None)
        prior_urls = _identity_base_urls(prior_stage_vlm)
        current_urls = _identity_base_urls(current_stage_vlm)
        return (
            current_stage_vlm == restored_profile_vlm
            and _transport_endpoint_only_change(prior_stage_vlm, current_stage_vlm)
            and prior_urls
            and prior_urls
            <= set(str(value).rstrip("/") for value in recovery["activated_base_urls"])
            and current_urls
            <= set(str(value).rstrip("/") for value in restoration["restored_base_urls"])
        )
    except (OSError, KeyError, TypeError, ValueError):
        return False


def _validated_terra_to_sol_profile_migration(
    output_root: Path,
    previous_vlm: Mapping[str, Any],
    migrated_sol_vlm: Mapping[str, Any],
    current_vlm: Mapping[str, Any],
) -> bool:
    """Require the frozen profile audit before reusing Terra-era source evidence."""

    try:
        audit = _read_json(output_root / "resume_runtime_profile_terra_to_sol_migration.json")
        previous = _read_json(
            output_root / "resume_runtime_profile.before_terra_to_sol_migration.json"
        )
        current = _read_json(output_root / "resume_runtime_profile.json")
        if audit.get("fingerprint") != fingerprint(
            {key: value for key, value in audit.items() if key != "fingerprint"}
        ):
            return False
        if (
            audit.get("reason") != "user-requested-terra-to-sol-model-routes"
            or audit.get("prior_profile_fingerprint") != previous.get("fingerprint")
        ):
            return False
        activated = current
        if audit.get("activated_profile_fingerprint") != current.get("fingerprint"):
            activated = _read_json(
                output_root / "resume_runtime_profile.before_four_attempt_retry_migration.json"
            )
            retry_audit = _read_json(
                output_root / "resume_runtime_profile_four_attempt_retry_migration.json"
            )
            if (
                audit.get("activated_profile_fingerprint") != activated.get("fingerprint")
                or retry_audit.get("fingerprint") != fingerprint(
                    {key: value for key, value in retry_audit.items() if key != "fingerprint"}
                )
                or retry_audit.get("reason") != "sol-astra-two-attempts-per-model"
                or retry_audit.get("prior_profile_fingerprint") != activated.get("fingerprint")
                or retry_audit.get("activated_profile_fingerprint") != current.get("fingerprint")
            ):
                return False
        for profile in (previous, activated, current):
            if profile.get("fingerprint") != fingerprint(
                {key: value for key, value in profile.items() if key != "fingerprint"}
            ):
                return False
        prior_profile_vlm = previous["provider_identity"]["production_backends"]["vlm"]
        next_profile_vlm = activated["provider_identity"]["production_backends"]["vlm"]
        current_profile_vlm = current["provider_identity"]["production_backends"]["vlm"]
        prior_stage_vlm = dict(previous_vlm)
        next_stage_vlm = dict(migrated_sol_vlm)
        current_stage_vlm = dict(current_vlm)
        prior_stage_vlm.pop("analysis_prompt_sha256", None)
        next_stage_vlm.pop("analysis_prompt_sha256", None)
        current_stage_vlm.pop("analysis_prompt_sha256", None)
        return (
            prior_stage_vlm == prior_profile_vlm == audit.get("previous_vlm_identity")
            and next_stage_vlm == next_profile_vlm == audit.get("activated_vlm_identity")
            and current_stage_vlm == current_profile_vlm
            and (
                activated is current
                or _failover_retry_policy_only_change(
                    {"asr": None, "vlm": next_profile_vlm},
                    {"asr": None, "vlm": current_profile_vlm},
                )
            )
        )
    except (OSError, KeyError, TypeError, ValueError):
        return False


def _validated_legacy_relay_hybrid_profile_migration(
    output_root: Path,
    previous_vlm: Mapping[str, Any],
    current_vlm: Mapping[str, Any],
) -> bool:
    """Require the composite profile audit before reusing HF/Terra evidence."""

    try:
        audit = _read_json(
            output_root / "resume_runtime_profile_legacy_relay_hybrid_migration.json"
        )
        previous = _read_json(
            output_root
            / "resume_runtime_profile.before_legacy_relay_hybrid_migration.json"
        )
        current = _read_json(output_root / "resume_runtime_profile.json")
        for payload in (audit, previous, current):
            if payload.get("fingerprint") != fingerprint(
                {key: value for key, value in payload.items() if key != "fingerprint"}
            ):
                return False
        if (
            audit.get("reason")
            != "legacy-hf-terra-to-sol-astra-hybrid-runtime"
            or audit.get("prior_profile_fingerprint") != previous.get("fingerprint")
            or audit.get("activated_profile_fingerprint")
            != current.get("fingerprint")
            or audit.get("semantic_gate_relaxation") is not False
            or audit.get("secrets_recorded") is not False
        ):
            return False
        previous_profile_vlm = previous["provider_identity"]["production_backends"][
            "vlm"
        ]
        current_profile_vlm = current["provider_identity"]["production_backends"][
            "vlm"
        ]
        prior_stage_vlm = dict(previous_vlm)
        next_stage_vlm = dict(current_vlm)
        prior_stage_vlm.pop("analysis_prompt_sha256", None)
        next_stage_vlm.pop("analysis_prompt_sha256", None)
        return (
            prior_stage_vlm
            == previous_profile_vlm
            == audit.get("previous_vlm_identity")
            and next_stage_vlm
            == current_profile_vlm
            == audit.get("activated_vlm_identity")
            and legacy_relay_hybrid_backend_upgrade_allowed(
                "vlm", previous_profile_vlm, current_profile_vlm
            )
        )
    except (OSError, KeyError, TypeError, ValueError):
        return False


def _failover_cooldown_only_change(
    previous: Mapping[str, Any],
    current: Mapping[str, Any],
) -> bool:
    if previous == current:
        return False
    previous_without = _without_failover_cooldown(previous)
    current_without = _without_failover_cooldown(current)
    if previous_without != current_without:
        return False
    return bool(_failover_cooldown_values(previous)) and (
        _failover_cooldown_values(previous) != _failover_cooldown_values(current)
    )


def _failover_retry_policy_only_change(
    previous: Mapping[str, Any],
    current: Mapping[str, Any],
) -> bool:
    if previous.get("asr") != current.get("asr"):
        return False
    prior_vlm = previous.get("vlm")
    next_vlm = current.get("vlm")
    if not isinstance(prior_vlm, Mapping) or not isinstance(next_vlm, Mapping):
        return False
    if {key: value for key, value in prior_vlm.items() if key != "fallback"} != {
        key: value for key, value in next_vlm.items() if key != "fallback"
    }:
        return False
    prior_route = prior_vlm.get("fallback")
    next_route = next_vlm.get("fallback")
    if not isinstance(prior_route, Mapping) or not isinstance(next_route, Mapping):
        return False
    if {prior_route.get("primary_model"), prior_route.get("fallback_model")} != {
        "gpt-5.6-sol", "gpt-6-astra"
    }:
        return False
    if prior_route.get("model_four_attempts") or next_route.get("model_four_attempts") is not True:
        return False
    if tuple(next_route.get("primary_retry_delays_seconds") or ()) != (5.0,):
        return False
    if tuple(next_route.get("fallback_retry_delays_seconds") or ()) != (5.0,):
        return False
    retry_fields = {
        "policy_version", "model_four_attempts",
        "primary_retry_delays_seconds", "fallback_retry_delays_seconds",
    }
    return {
        key: value for key, value in prior_route.items() if key not in retry_fields
    } == {
        key: value for key, value in next_route.items() if key not in retry_fields
    }


def _without_failover_cooldown(value: Any) -> Any:
    if isinstance(value, Mapping):
        is_failover_identity = {
            "policy_version",
            "primary_model",
            "fallback_model",
            "cooldown_seconds",
        }.issubset(value)
        return {
            str(key): _without_failover_cooldown(item)
            for key, item in value.items()
            if not (is_failover_identity and key == "cooldown_seconds")
        }
    if isinstance(value, list):
        return [_without_failover_cooldown(item) for item in value]
    return value


def _failover_cooldown_values(value: Any) -> tuple[float, ...]:
    values: list[float] = []
    if isinstance(value, Mapping):
        if {
            "policy_version",
            "primary_model",
            "fallback_model",
            "cooldown_seconds",
        }.issubset(value):
            try:
                values.append(float(value["cooldown_seconds"]))
            except (TypeError, ValueError):
                return ()
        for item in value.values():
            values.extend(_failover_cooldown_values(item))
    elif isinstance(value, list):
        for item in value:
            values.extend(_failover_cooldown_values(item))
    return tuple(values)


def _load_reusable_partial_transcript(
    path: Path,
    *,
    source_id: str,
    video_path: Path,
    backend_name: str,
    source_duration: float,
) -> Transcript | None:
    if not path.is_file():
        return None
    try:
        transcript = Transcript.from_dict(_read_json(path))
        if transcript.source_id != source_id or transcript.backend != backend_name:
            return None
        if Path(transcript.source_video).expanduser().resolve() != video_path.resolve():
            return None
        if any(
            segment.start < 0
            or segment.end <= segment.start
            or segment.end > source_duration + 0.05
            for segment in transcript.segments
        ):
            return None
        return transcript
    except (OSError, TypeError, ValueError):
        return None


def _read_json(path: Path) -> Mapping[str, Any]:
    try:
        value = json.loads(path.read_text(encoding="utf-8-sig"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ValueError(f"JSON artifact is unreadable at {path}: {exc}") from exc
    if not isinstance(value, Mapping):
        raise ValueError(f"JSON artifact must be an object: {path}")
    return value


def _is_no_speech_result(exc: Exception) -> bool:
    message = str(exc).casefold()
    return any(
        signature in message
        for signature in (
            "no non-empty timestamped speech segments",
            "no non-empty speech segments",
        )
    )


def _is_undecodable_audio_result(exc: Exception) -> bool:
    """Recognize deterministic corrupt audio streams, not transient ASR failures."""
    message = str(exc).casefold()
    if "command failed with code" not in message:
        return False
    codec_context = any(
        marker in message
        for marker in (
            "[aac @",
            "/aac @",
            "aac-lc",
            "[mp3 @",
            "[mp3float @",
            "/mp3 @",
            "[opus @",
            "/opus @",
            "[vorbis @",
            "/vorbis @",
            "[flac @",
            "/flac @",
            "[ac3 @",
            "/ac3 @",
        )
    )
    decoder_failure = any(
        signature in message
        for signature in (
            "error submitting packet to decoder",
            "invalid data found when processing input",
            "invalid band type",
            "input buffer exhausted before end element",
            "failed to configure output pad",
            "error while decoding stream",
        )
    )
    return codec_context and decoder_failure


def _bounded_failure_summary(exc: Exception, *, max_chars: int = 600) -> str:
    message = str(exc).strip()
    if len(message) <= max_chars:
        return message
    return f"{message[:max_chars].rstrip()} ...[truncated]"
