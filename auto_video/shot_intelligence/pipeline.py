from __future__ import annotations

import hashlib
import json
import os
import queue
import shutil
import sys
import tempfile
import threading
from contextlib import contextmanager
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterator, Mapping

from auto_video.model_inference.concurrency import bounded_ordered_map
from auto_video.model_inference.media_prefetch import MediaPrefetchError
from auto_video.source_identity import DEFAULT_SINGLE_SOURCE_ID, validate_source_id

from .analyzers import (
    ConservativeVisualExclusionError,
    FramePolicyExclusionError,
    VisualAnalyzer,
)
from .cache import AnalysisCache
from .frame_sampling import extract_shot_frames
from .frame_decode import (
    frame_decode_route,
    global_frame_extraction_slot,
    persistent_nvdec_runtime,
)
from .quality import aggregate_shot_quality
from .scene_detection import (
    ShotBoundary,
    cuts_to_shots,
    detect_scene_cuts,
    load_scene_log,
    probe_video,
    resolve_media_binary,
)
from .schema import FrameSample, QualityDescriptor, ShotCatalog, VisualAnalysis, merge_analysis


FRAME_PREPARATION_VERSION = "shot-frame-preparation-v1"
HYBRID_NVDEC_FRAME_PREPARATION_VERSION = "shot-frame-preparation-hybrid-nvdec-v1"
# Each production job runs in its own process. Bound the total number of
# simultaneous FFmpeg shot extractions across all sources in that job.
MAX_CONCURRENT_FRAME_EXTRACTIONS_PER_JOB = 64
_GLOBAL_FRAME_EXTRACTION_LIMITER = threading.BoundedSemaphore(
    MAX_CONCURRENT_FRAME_EXTRACTIONS_PER_JOB
)
# Production shot batches may park in a model-specific retry backoff. Keep
# enough logical workers to submit independent batches while the shared HTTP
# limiter continues to cap physical requests at its configured capacity.
MAX_LOGICAL_VLM_BATCH_WORKERS = 80
# Bound commit churn by publishing 24 completed shots per logical upload.  A
# normal three-frame packet produces 72 URLs; the prefetcher safely sends those
# as one 64-URL request plus one 8-URL request as soon as upload completes.
PUBLIC_MEDIA_SHOT_PACKET_SIZE = 24


def _public_media_shot_packet_size() -> int:
    raw = os.environ.get("AUTO_VIDEO_PUBLIC_MEDIA_SHOT_PACKET_SIZE", "").strip()
    if not raw:
        return PUBLIC_MEDIA_SHOT_PACKET_SIZE
    try:
        size = int(raw)
    except ValueError as exc:
        raise ValueError("AUTO_VIDEO_PUBLIC_MEDIA_SHOT_PACKET_SIZE must be an integer from 1 to 24") from exc
    if not 1 <= size <= PUBLIC_MEDIA_SHOT_PACKET_SIZE:
        raise ValueError("AUTO_VIDEO_PUBLIC_MEDIA_SHOT_PACKET_SIZE must be an integer from 1 to 24")
    return size


def _reclaim_orphan_frame_scratch(root: Path) -> None:
    for candidate in root.iterdir():
        if not candidate.is_dir():
            continue
        parts = candidate.name.split("-", 2)
        if len(parts) != 3 or parts[0] != "pid" or not parts[1].isdigit():
            continue
        pid = int(parts[1])
        if pid == os.getpid():
            continue
        try:
            os.kill(pid, 0)
        except ProcessLookupError:
            shutil.rmtree(candidate, ignore_errors=True)
        except PermissionError:
            continue


@contextmanager
def _frame_scratch_workspace(
    video_path: Path,
    persistent_frames_dir: Path,
    source_sha256: str,
) -> Iterator[tuple[Path, Path]]:
    """Use RAM for repeated video seeks and JPEG processing; retain durable frames."""

    configured = os.environ.get("AUTO_VIDEO_FRAME_SCRATCH_ROOT", "").strip()
    if not configured:
        yield video_path, persistent_frames_dir
        return
    root = Path(configured).expanduser()
    temporary: tempfile.TemporaryDirectory[str] | None = None
    try:
        root.mkdir(parents=True, exist_ok=True)
        _reclaim_orphan_frame_scratch(root)
        available = os.statvfs(root)
        free_bytes = available.f_bavail * available.f_frsize
        if free_bytes < video_path.stat().st_size + 2 * 1024**3:
            raise OSError("frame scratch has less than 2 GiB of headroom")
        temporary = tempfile.TemporaryDirectory(
            prefix=f"pid-{os.getpid()}-", dir=root
        )
        scratch_dir = Path(temporary.name)
        scratch_video = scratch_dir / video_path.name
        shutil.copyfile(video_path, scratch_video)
    except OSError as exc:
        if temporary is not None:
            temporary.cleanup()
        print(
            f"[frame-scratch] unavailable for {video_path.name}: "
            f"{type(exc).__name__}; using persistent storage",
            file=sys.stderr,
            flush=True,
        )
        yield video_path, persistent_frames_dir
        return
    try:
        if _sha256_file(scratch_video) != source_sha256:
            raise ValueError("frame scratch copy does not match the source video")
        print(
            f"[frame-scratch] {video_path.name} staged in {root}",
            file=sys.stderr,
            flush=True,
        )
        yield scratch_video, scratch_dir / "frames"
    finally:
        temporary.cleanup()


def _persist_scratch_frames(
    frames: list[FrameSample], persistent_frames_dir: Path
) -> list[FrameSample]:
    persistent_frames_dir.mkdir(parents=True, exist_ok=True)
    result: list[FrameSample] = []
    for frame in frames:
        destination = persistent_frames_dir / Path(frame.path).name
        partial = destination.with_name(destination.name + ".partial")
        try:
            shutil.copyfile(frame.path, partial)
            os.replace(partial, destination)
        finally:
            partial.unlink(missing_ok=True)
        result.append(
            FrameSample(
                timestamp=frame.timestamp,
                path=str(destination.resolve()),
                position=frame.position,
            )
        )
    return result


@dataclass(frozen=True)
class PipelineConfig:
    scene_threshold: float = 0.30
    min_shot_duration: float = 0.0
    max_shot_duration: float | None = None
    max_frame_edge: int = 1280
    max_shots: int | None = None
    shot_sampling_strategy: str = "head"
    continue_on_analysis_error: bool = True
    # Logical shot batches are independent.  Keep the library default serial;
    # production explicitly supplies the shared Sol transport capacity.
    max_concurrent_vlm_batches: int = 1
    # Frame outputs are independent and content-identical regardless of
    # completion order.  Keep the reusable library default serial; production
    # opts into a bounded FFmpeg worker pool.
    max_concurrent_frame_extractions: int = 1
    frame_decode_policy: str = "cpu"


@dataclass(frozen=True)
class _BatchExecution:
    output: Mapping[str, VisualAnalysis]
    partial_output: Mapping[str, VisualAnalysis]
    audit_records: tuple[dict[str, Any], ...]
    error: Exception | None
    used_worker_clone: bool


class ShotIntelligencePipeline:
    def __init__(
        self,
        *,
        analyzer: VisualAnalyzer,
        ffmpeg: str | None = None,
        ffprobe: str | None = None,
        config: PipelineConfig | None = None,
    ) -> None:
        self.analyzer = analyzer
        self.ffmpeg = resolve_media_binary("ffmpeg", ffmpeg)
        self.ffprobe = resolve_media_binary("ffprobe", ffprobe)
        self.config = config or PipelineConfig()
        if not 1 <= int(self.config.max_concurrent_vlm_batches) <= 32:
            raise ValueError("max_concurrent_vlm_batches must be in [1, 32]")
        if not (
            1
            <= int(self.config.max_concurrent_frame_extractions)
            <= MAX_CONCURRENT_FRAME_EXTRACTIONS_PER_JOB
        ):
            raise ValueError(
                "max_concurrent_frame_extractions must be in [1, 64]"
            )
        if self.config.frame_decode_policy not in {"cpu", "hybrid_nvdec"}:
            raise ValueError("frame_decode_policy must be cpu or hybrid_nvdec")

    def run(
        self,
        video_path: Path,
        *,
        output_dir: Path,
        scene_log: Path | None = None,
        source_id: str = DEFAULT_SINGLE_SOURCE_ID,
    ) -> Path:
        video_path = video_path.expanduser().resolve()
        output_dir = output_dir.expanduser().resolve()
        if not video_path.is_file():
            raise FileNotFoundError(video_path)
        resolved_source_id = validate_source_id(source_id)
        output_dir.mkdir(parents=True, exist_ok=True)
        preparation = self.prepare_frames(
            video_path,
            output_dir=output_dir,
            scene_log=scene_log,
        )
        source = preparation["source"]
        cuts = preparation["cuts"]
        boundaries = [item["boundary"] for item in preparation["prepared"]]
        prepared = preparation["prepared"]
        detection_source = preparation["detection_source"]
        detection_log = preparation["detection_log"]
        descriptors = []
        analysis_errors: list[dict[str, str]] = []
        excluded_analysis_shots: set[str] = set()
        prefetch_excluded_shots: set[str] = set()
        recovered_segments: dict[str, list[Any]] = {}
        analysis_cache = AnalysisCache(output_dir / ".vlm_analysis_cache")
        policy_cache_path = analysis_cache.cache_dir / "policy_frame_exclusions.json"
        policy_namespace = str(
            getattr(self.analyzer, "cache_namespace", self.analyzer.name)
        )
        policy_cache: dict[str, dict[str, Any]] = {}
        if policy_cache_path.is_file():
            persisted = json.loads(policy_cache_path.read_text(encoding="utf-8"))
            if (
                not isinstance(persisted, dict)
                or persisted.get("schema_version") != "1.0.0"
            ):
                raise ValueError("invalid VLM frame policy exclusion cache")
            if persisted.get("analyzer_namespace") == policy_namespace:
                rows = persisted.get("shots")
                if not isinstance(rows, dict):
                    raise ValueError("invalid VLM frame policy exclusion rows")
                # Older runs recorded Relay prefetch failures as frame policy
                # refusals. They contain no evidence that the VLM saw a frame.
                policy_cache = {
                    shot_id: row for shot_id, row in rows.items()
                    if not (
                        isinstance(row, dict)
                        and row.get("reason_code") == "media_prefetch_failed"
                    )
                }
        cache_hits = 0
        cache_misses = 0
        policy_cache_hits = 0
        batch_method = getattr(self.analyzer, "analyze_shot_batch", None)
        if callable(batch_method):
            analyses: dict[str, VisualAnalysis] = {}
            strict_batch_errors: list[dict[str, str]] = []
            misses = []
            cached_policy_recoveries = []
            for item in prepared:
                boundary = item["boundary"]
                frames = item["frames"]
                cached, image_hash = analysis_cache.lookup(frames, self.analyzer)
                exclusions = getattr(
                    self.analyzer,
                    "analysis_exclusions",
                    {},
                )
                exclusion = (
                    exclusions.get(boundary.shot_id)
                    if isinstance(exclusions, Mapping)
                    else None
                )
                if exclusion is not None:
                    if (
                        not isinstance(exclusion, Mapping)
                        or exclusion.get("image_hash") != image_hash
                        or exclusion.get("active_candidate") is not False
                    ):
                        raise RuntimeError(
                            "shot analysis exclusion identity mismatch"
                        )
                    excluded_analysis_shots.add(boundary.shot_id)
                    catalog_start = round(boundary.start_time, 3)
                    catalog_end = round(boundary.end_time, 3)
                    analysis_errors.append(
                        {
                            "shot_id": boundary.shot_id,
                            "error": str(
                                exclusion.get("reason_code")
                                or "conservative_analysis_exclusion"
                            ),
                            "disposition": "conservative_exclude",
                            "image_hash": image_hash,
                            # Active ShotDescriptor ranges are canonicalized to
                            # millisecond precision by merge_analysis(). Keep
                            # baseline-only exclusions on the same partition.
                            "source_start": catalog_start,
                            "source_end": catalog_end,
                            "duration": round(catalog_end - catalog_start, 3),
                            "source_aligned_baseline_eligible": (
                                exclusion.get(
                                    "source_aligned_baseline_eligible"
                                )
                                is True
                            ),
                            "semantic_candidate_eligible": False,
                            "direct_visual_evidence": False,
                        }
                    )
                    continue
                if (
                    isinstance(policy_cache.get(boundary.shot_id), dict)
                    and policy_cache[boundary.shot_id].get("image_hash") == image_hash
                ):
                    indices = policy_cache[boundary.shot_id].get("rejected_indices")
                    if (
                        not isinstance(indices, list)
                        or not indices
                        or any(index not in (0, 1, 2) for index in indices)
                    ):
                        raise ValueError("invalid cached VLM frame policy indices")
                    cached_policy_recoveries.append((
                        item,
                        tuple(indices),
                        policy_cache[boundary.shot_id].get("provider_error_code"),
                        policy_cache[boundary.shot_id].get("reason_code")
                        or "provider_content_policy_rejection",
                    ))
                    policy_cache_hits += 1
                elif cached is not None:
                    analyses[boundary.shot_id] = cached
                    cache_hits += 1
                else:
                    misses.append((item, image_hash))
                    cache_misses += 1

            def persist_policy_rejections(
                shot_id: str,
                image_hash: str,
                indices: tuple[int, ...],
                provider_error_code: int | None,
                reason_code: str,
            ) -> None:
                policy_cache[shot_id] = {
                    "image_hash": image_hash,
                    "rejected_indices": list(indices),
                    "provider_error_code": provider_error_code,
                    "reason_code": reason_code,
                }
                _atomic_write_json(
                    policy_cache_path,
                    {
                        "schema_version": "1.0.0",
                        "analyzer_namespace": policy_namespace,
                        "shots": policy_cache,
                    },
                )
            batch_size = int(getattr(self.analyzer, "batch_size", 1))
            if batch_size <= 0:
                raise ValueError("visual analyzer batch_size must be positive")
            chunks = [
                misses[offset : offset + batch_size]
                for offset in range(0, len(misses), batch_size)
            ]
            max_batch_workers = min(
                int(self.config.max_concurrent_vlm_batches),
                max(len(chunks), 1),
            )
            request_limiter = getattr(self.analyzer, "request_limiter", None)
            if (
                max_batch_workers > 1
                and request_limiter is not None
                and callable(getattr(request_limiter, "slot", None))
            ):
                max_batch_workers = min(
                    max(len(chunks), 1), MAX_LOGICAL_VLM_BATCH_WORKERS
                )
            completed_executions: dict[int, _BatchExecution] = {}

            def execute_chunk(indexed_chunk: tuple[int, list]) -> _BatchExecution:
                _ordinal, chunk = indexed_chunk
                worker_analyzer = self.analyzer
                used_worker_clone = False
                clone_method = getattr(self.analyzer, "clone_for_worker", None)
                parent_checkpoint_method = getattr(
                    self.analyzer,
                    "set_batch_result_callback",
                    None,
                )
                if max_batch_workers > 1 and callable(clone_method):
                    worker_analyzer = clone_method()
                    used_worker_clone = True
                elif max_batch_workers > 1 and callable(parent_checkpoint_method):
                    raise RuntimeError(
                        "concurrent VLM batch analysis requires clone_for_worker "
                        "when the analyzer owns a mutable result callback"
                    )
                worker_batch_method = getattr(
                    worker_analyzer,
                    "analyze_shot_batch",
                    None,
                )
                if not callable(worker_batch_method):
                    raise TypeError("worker analyzer does not support batch analysis")
                chunk_by_shot = {
                    item["boundary"].shot_id: (item, image_hash)
                    for item, image_hash in chunk
                }
                partial_output: dict[str, VisualAnalysis] = {}

                def capture_partial(
                    values: dict[str, VisualAnalysis],
                ) -> None:
                    if not set(values).issubset(chunk_by_shot):
                        raise ValueError("partial batch output identity mismatch")
                    if any(
                        not isinstance(visual, VisualAnalysis)
                        for visual in values.values()
                    ):
                        raise TypeError(
                            "partial batch analysis must return VisualAnalysis values"
                        )
                    partial_output.update(values)

                checkpoint_method = getattr(
                    worker_analyzer,
                    "set_batch_result_callback",
                    None,
                )
                if callable(checkpoint_method):
                    checkpoint_method(capture_partial)
                audit_start = len(getattr(worker_analyzer, "audit_records", ()))
                request = [
                    (item["boundary"].shot_id, item["frames"])
                    for item, _image_hash in chunk
                ]
                output: Mapping[str, VisualAnalysis] = {}
                error: Exception | None = None
                try:
                    video_batch_method = getattr(
                        worker_analyzer,
                        "analyze_video_shot_batch",
                        None,
                    )
                    output = (
                        video_batch_method(video_path, request)
                        if callable(video_batch_method)
                        else worker_batch_method(request)
                    )
                except Exception as exc:
                    error = exc
                finally:
                    if callable(checkpoint_method):
                        checkpoint_method(None)
                worker_audits = tuple(
                    dict(row)
                    for row in getattr(worker_analyzer, "audit_records", ())[audit_start:]
                )
                return _BatchExecution(
                    output=dict(output),
                    partial_output=dict(partial_output),
                    audit_records=worker_audits,
                    error=error,
                    used_worker_clone=used_worker_clone,
                )

            def recover_safe_segments(
                boundary: ShotBoundary,
                frames: list[FrameSample],
                rejected_indices: tuple[int, ...],
                *,
                original_shot_id: str,
                depth: int,
                provider_error_code: int | None,
                reason_code: str,
            ) -> list[Any]:
                if len(frames) != 3 or not set(rejected_indices).issubset({0, 1, 2}):
                    raise ValueError("invalid localized frame policy rejection")
                cuts = [
                    round(boundary.start_time, 3),
                    round((frames[0].timestamp + frames[1].timestamp) / 2, 3),
                    round((frames[1].timestamp + frames[2].timestamp) / 2, 3),
                    round(boundary.end_time, 3),
                ]
                cuts[1] = max(cuts[0], min(cuts[1], cuts[3]))
                cuts[2] = max(cuts[1], min(cuts[2], cuts[3]))
                rejected = set(rejected_indices)
                for index in sorted(rejected):
                    analysis_errors.append(
                        {
                            "shot_id": original_shot_id,
                            "derived_shot_id": boundary.shot_id,
                            "error": reason_code,
                            "disposition": "conservative_exclude_frame_interval",
                            "frame_position": frames[index].position,
                            "frame_sha256": hashlib.sha256(
                                Path(frames[index].path).read_bytes()
                            ).hexdigest(),
                            "source_start": cuts[index],
                            "source_end": cuts[index + 1],
                            "duration": round(cuts[index + 1] - cuts[index], 3),
                            "semantic_candidate_eligible": False,
                            "direct_visual_evidence": False,
                            **(
                                {"provider_error_code": provider_error_code}
                                if provider_error_code is not None else {}
                            ),
                        }
                    )
                safe_runs: list[tuple[int, int]] = []
                index = 0
                while index < 3:
                    if index in rejected:
                        index += 1
                        continue
                    first = index
                    while index < 3 and index not in rejected:
                        index += 1
                    safe_runs.append((first, index))

                recovered: list[Any] = []
                for part_index, (first, after_last) in enumerate(safe_runs, 1):
                    start, end = cuts[first], cuts[after_last]
                    if end - start < 0.25:
                        analysis_errors.append(
                            {
                                "shot_id": original_shot_id,
                                "error": "policy_safe_interval_too_short",
                                "disposition": "conservative_exclude_frame_interval",
                                "source_start": start,
                                "source_end": end,
                                "duration": round(end - start, 3),
                                "semantic_candidate_eligible": False,
                                "direct_visual_evidence": False,
                            }
                        )
                        continue
                    part = ShotBoundary(
                        f"{boundary.shot_id}_safe_{part_index:02d}", start, end
                    )
                    with _GLOBAL_FRAME_EXTRACTION_LIMITER, global_frame_extraction_slot():
                        with frame_decode_route(
                            codec_name=str(source.get("codec_name") or ""),
                            pixel_format=str(source.get("pixel_format") or ""),
                            requested=self.config.frame_decode_policy,
                        ):
                            part_frames = extract_shot_frames(
                                video_path,
                                part,
                                frames_dir=output_dir / "frames",
                                ffmpeg=self.ffmpeg,
                                max_frame_edge=self.config.max_frame_edge,
                            )
                    visual, image_hash = analysis_cache.lookup(
                        part_frames, self.analyzer
                    )
                    if visual is None:
                        audit_start = len(getattr(self.analyzer, "audit_records", ()))
                        try:
                            result = self.analyzer.analyze_shot_batch(
                                [(part.shot_id, part_frames)]
                            )
                        except FramePolicyExclusionError as sub_error:
                            if depth >= 2:
                                analysis_errors.append(
                                    {
                                        "shot_id": original_shot_id,
                                        "derived_shot_id": part.shot_id,
                                        "error": sub_error.reason_code,
                                        "disposition": "conservative_exclude_frame_interval",
                                        "source_start": start,
                                        "source_end": end,
                                        "duration": round(end - start, 3),
                                        "semantic_candidate_eligible": False,
                                        "direct_visual_evidence": False,
                                    }
                                )
                                continue
                            recovered.extend(
                                recover_safe_segments(
                                    part,
                                    part_frames,
                                    sub_error.rejected_frames[part.shot_id],
                                    original_shot_id=original_shot_id,
                                    depth=depth + 1,
                                    provider_error_code=sub_error.provider_error_code,
                                    reason_code=sub_error.reason_code,
                                )
                            )
                            continue
                        except ConservativeVisualExclusionError as sub_error:
                            analysis_errors.append(
                                {
                                    "shot_id": original_shot_id,
                                    "derived_shot_id": part.shot_id,
                                    "error": sub_error.reason_code,
                                    "disposition": "conservative_exclude_frame_interval",
                                    "source_start": start,
                                    "source_end": end,
                                    "duration": round(end - start, 3),
                                    "semantic_candidate_eligible": False,
                                    "direct_visual_evidence": False,
                                }
                            )
                            continue
                        if set(result) != {part.shot_id}:
                            raise ValueError("safe segment VLM output identity mismatch")
                        visual = result[part.shot_id]
                        skipped_frame = any(
                            row.get("task") == "shot_media_prefetch_frame_skip"
                            and row.get("shot_id") == part.shot_id
                            for row in getattr(self.analyzer, "audit_records", ())[audit_start:]
                        )
                        if not skipped_frame:
                            analysis_cache.store(
                                part_frames,
                                self.analyzer,
                                visual,
                                image_hash=image_hash,
                            )
                    recovered.append(
                        merge_analysis(
                            shot_id=part.shot_id,
                            source_id=resolved_source_id,
                            start_time=start,
                            end_time=end,
                            frames=part_frames,
                            visual=visual,
                            quality=aggregate_shot_quality(part_frames),
                        )
                    )
                return recovered

            for item, indices, provider_error_code, reason_code in cached_policy_recoveries:
                boundary = item["boundary"]
                shot_id = boundary.shot_id
                if (len(excluded_analysis_shots) + 1) / max(len(prepared), 1) > 0.05:
                    raise ConservativeVisualExclusionError(
                        "cached VLM frame policy exclusions exceed the 5% shot cap",
                        reason_code=reason_code,
                        shot_ids=[shot_id],
                    )
                recovered_segments[shot_id] = recover_safe_segments(
                    boundary,
                    item["frames"],
                    indices,
                    original_shot_id=shot_id,
                    depth=0,
                    provider_error_code=provider_error_code,
                    reason_code=reason_code,
                )
                excluded_analysis_shots.add(shot_id)

            def checkpoint_execution(
                ordinal: int,
                execution: _BatchExecution,
            ) -> None:
                completed_executions[ordinal] = execution
                chunk = chunks[ordinal]
                chunk_by_shot = {
                    item["boundary"].shot_id: (item, image_hash)
                    for item, image_hash in chunk
                }
                uncached_shots = {
                    str(row.get("shot_id"))
                    for row in execution.audit_records
                    if row.get("task") == "shot_media_prefetch_frame_skip"
                }
                for shot_id, visual in execution.partial_output.items():
                    item, image_hash = chunk_by_shot[shot_id]
                    if shot_id not in uncached_shots:
                        analysis_cache.store(
                            item["frames"],
                            self.analyzer,
                            visual,
                            image_hash=image_hash,
                        )
                    analyses[shot_id] = visual
                if execution.error is None:
                    expected = set(chunk_by_shot)
                    if set(execution.output) != expected:
                        raise ValueError(
                            "visual analyzer batch output identity mismatch"
                        )
                    for shot_id, visual in execution.output.items():
                        if not isinstance(visual, VisualAnalysis):
                            raise TypeError(
                                "batch analysis must return VisualAnalysis values"
                            )
                        item, image_hash = chunk_by_shot[shot_id]
                        if shot_id not in uncached_shots:
                            analysis_cache.store(
                                item["frames"],
                                self.analyzer,
                                visual,
                                image_hash=image_hash,
                            )
                        analyses[shot_id] = visual
                    return
                exc = execution.error
                if isinstance(exc, MediaPrefetchError):
                    unavailable_ids = set(exc.failed_labels)
                    if (
                        not unavailable_ids
                        or not unavailable_ids.issubset(chunk_by_shot)
                        or unavailable_ids & analyses.keys()
                        or set(chunk_by_shot) - unavailable_ids != set(chunk_by_shot) & analyses.keys()
                    ):
                        raise RuntimeError("media prefetch exclusion identity mismatch") from exc
                    for shot_id in sorted(unavailable_ids):
                        item, image_hash = chunk_by_shot[shot_id]
                        boundary = item["boundary"]
                        prefetch_excluded_shots.add(shot_id)
                        analysis_errors.append({
                            "shot_id": shot_id,
                            "error": "media_prefetch_failed",
                            "disposition": "exclude_shot_before_vlm",
                            "image_hash": image_hash,
                            "source_start": round(boundary.start_time, 3),
                            "source_end": round(boundary.end_time, 3),
                            "semantic_candidate_eligible": False,
                            "direct_visual_evidence": False,
                        })
                    return
                if isinstance(exc, FramePolicyExclusionError):
                    rejected_by_shot = dict(exc.rejected_frames)
                    reasons_by_shot = {
                        shot_id: exc.reason_code for shot_id in rejected_by_shot
                    }
                    affected_ids = set(rejected_by_shot)
                    if (
                        not affected_ids.issubset(chunk_by_shot)
                        or any(shot_id in analyses for shot_id in affected_ids)
                    ):
                        raise ValueError("frame policy recovery identity mismatch")
                    for shot_id in sorted(affected_ids):
                        _item, image_hash = chunk_by_shot[shot_id]
                        persist_policy_rejections(
                            shot_id,
                            image_hash,
                            rejected_by_shot[shot_id],
                            exc.provider_error_code,
                            exc.reason_code,
                        )
                    if (
                        len(excluded_analysis_shots | affected_ids)
                        / max(len(prepared), 1)
                        > 0.05
                    ):
                        raise exc
                    for shot_id, (item, image_hash) in chunk_by_shot.items():
                        if shot_id in analyses or shot_id in affected_ids:
                            continue
                        try:
                            result = self.analyzer.analyze_shot_batch(
                                [(shot_id, item["frames"])]
                            )
                        except FramePolicyExclusionError as sibling_error:
                            affected_ids.add(shot_id)
                            rejected_by_shot[shot_id] = (
                                sibling_error.rejected_frames[shot_id]
                            )
                            reasons_by_shot[shot_id] = sibling_error.reason_code
                            persist_policy_rejections(
                                shot_id,
                                image_hash,
                                sibling_error.rejected_frames[shot_id],
                                sibling_error.provider_error_code,
                                sibling_error.reason_code,
                            )
                            continue
                        if set(result) != {shot_id}:
                            raise ValueError(
                                "policy sibling VLM output identity mismatch"
                            )
                        visual = result[shot_id]
                        analysis_cache.store(
                            item["frames"],
                            self.analyzer,
                            visual,
                            image_hash=image_hash,
                        )
                        analyses[shot_id] = visual
                    if (
                        len(excluded_analysis_shots | affected_ids)
                        / max(len(prepared), 1)
                        > 0.05
                    ):
                        raise exc
                    for shot_id in sorted(affected_ids):
                        item, _image_hash = chunk_by_shot[shot_id]
                        recovered_segments[shot_id] = recover_safe_segments(
                            item["boundary"],
                            item["frames"],
                            rejected_by_shot[shot_id],
                            original_shot_id=shot_id,
                            depth=0,
                            provider_error_code=exc.provider_error_code,
                            reason_code=reasons_by_shot[shot_id],
                        )
                        excluded_analysis_shots.add(shot_id)
                    return
                exclusion_ids = (
                    tuple(exc.shot_ids)
                    if isinstance(exc, ConservativeVisualExclusionError)
                    and exc.shot_ids
                    else tuple(chunk_by_shot)
                    if isinstance(exc, ConservativeVisualExclusionError)
                    and len(chunk) == 1
                    else ()
                )
                if (
                    isinstance(exc, ConservativeVisualExclusionError)
                    and exclusion_ids
                    and all(
                        shot_id in chunk_by_shot and shot_id not in analyses
                        for shot_id in exclusion_ids
                    )
                    and all(
                        shot_id in analyses or shot_id in exclusion_ids
                        for shot_id in chunk_by_shot
                    )
                    and (
                        analyses
                        or exc.reason_code == "provider_content_policy_rejection"
                    )
                    and (len(excluded_analysis_shots) + len(exclusion_ids))
                    / max(len(prepared), 1)
                    <= 0.05
                ):
                    for shot_id in exclusion_ids:
                        item, image_hash = chunk_by_shot[shot_id]
                        boundary = item["boundary"]
                        excluded_analysis_shots.add(shot_id)
                        catalog_start = round(boundary.start_time, 3)
                        catalog_end = round(boundary.end_time, 3)
                        exclusion_row = {
                            "shot_id": shot_id,
                            "error": exc.reason_code,
                            "disposition": "conservative_exclude",
                            "image_hash": image_hash,
                            "source_start": catalog_start,
                            "source_end": catalog_end,
                            "duration": round(catalog_end - catalog_start, 3),
                            "source_aligned_baseline_eligible": False,
                            "semantic_candidate_eligible": False,
                            "direct_visual_evidence": False,
                        }
                        if exc.provider_error_code is not None:
                            exclusion_row["provider_error_code"] = (
                                exc.provider_error_code
                            )
                        analysis_errors.append(exclusion_row)
                    return
                if not self.config.continue_on_analysis_error:
                    for item, _image_hash in chunk:
                        shot_id = item["boundary"].shot_id
                        if shot_id not in analyses:
                            strict_batch_errors.append(
                                {
                                    "shot_id": shot_id,
                                    "error": f"{type(exc).__name__}: {exc}",
                                }
                            )
                    # Preserve the historical serial behavior: finish unrelated
                    # chunks so their content caches survive.  With concurrency,
                    # stop replenishing the bounded window after this failure.
                    if max_batch_workers > 1:
                        raise exc
                    return
                for item, _image_hash in chunk:
                    shot_id = item["boundary"].shot_id
                    if shot_id in analyses:
                        continue
                    analyses[shot_id] = VisualAnalysis()
                    analysis_errors.append(
                        {
                            "shot_id": shot_id,
                            "error": f"{type(exc).__name__}: {exc}",
                        }
                    )

            try:
                bounded_ordered_map(
                    list(enumerate(chunks)),
                    execute_chunk,
                    max_workers=max_batch_workers,
                    thread_name_prefix="shot-vlm-batch",
                    on_success=checkpoint_execution,
                )
            finally:
                parent_audits = getattr(self.analyzer, "audit_records", None)
                if isinstance(parent_audits, list):
                    for ordinal in sorted(completed_executions):
                        execution = completed_executions[ordinal]
                        if execution.used_worker_clone:
                            parent_audits.extend(execution.audit_records)
            if strict_batch_errors:
                first = strict_batch_errors[0]
                raise RuntimeError(
                    "strict shot analysis retained valid partial caches but failed "
                    f"{len(strict_batch_errors)} shot(s); first={first['shot_id']}: "
                    f"{first['error']}"
                )
            for item in prepared:
                boundary = item["boundary"]
                if boundary.shot_id in recovered_segments:
                    descriptors.extend(recovered_segments[boundary.shot_id])
                    continue
                if boundary.shot_id in excluded_analysis_shots | prefetch_excluded_shots:
                    continue
                descriptors.append(
                    merge_analysis(
                        shot_id=boundary.shot_id,
                        source_id=resolved_source_id,
                        start_time=boundary.start_time,
                        end_time=boundary.end_time,
                        frames=item["frames"],
                        visual=analyses[boundary.shot_id],
                        quality=item["quality"],
                    )
                )
        else:
            for item in prepared:
                boundary = item["boundary"]
                frames = item["frames"]
                quality = item["quality"]
                try:
                    visual, was_cached, _image_hash = analysis_cache.analyze(
                        frames,
                        self.analyzer,
                    )
                    cache_hits += int(was_cached)
                    cache_misses += int(not was_cached)
                    if not isinstance(visual, VisualAnalysis):
                        raise TypeError("analyze_frames must return VisualAnalysis")
                except Exception as exc:
                    if not self.config.continue_on_analysis_error:
                        raise
                    visual = VisualAnalysis()
                    analysis_errors.append(
                        {"shot_id": boundary.shot_id, "error": f"{type(exc).__name__}: {exc}"}
                    )
                descriptors.append(
                    merge_analysis(
                        shot_id=boundary.shot_id,
                        source_id=resolved_source_id,
                        start_time=boundary.start_time,
                        end_time=boundary.end_time,
                        frames=frames,
                        visual=visual,
                        quality=quality,
                    )
                )

        prepared_shot_ids = {
            item["boundary"].shot_id for item in prepared
        }
        if (
            prepared_shot_ids
            and not descriptors
            and prefetch_excluded_shots == prepared_shot_ids
        ):
            raise MediaPrefetchError(
                "Relay media prefetch failed for every sampled shot; "
                "refusing to commit a completed zero-shot catalog",
                failed_labels=tuple(sorted(prefetch_excluded_shots)),
            )

        catalog = ShotCatalog(
            source_id=resolved_source_id,
            source_video=str(video_path),
            source_duration=round(source["duration"], 3),
            detection={
                "method": "ffmpeg select='gt(scene,threshold)' frame-difference score",
                "source": detection_source,
                "threshold": self.config.scene_threshold,
                "scene_change_count": len(cuts),
                "maximum_shot_duration": self.config.max_shot_duration,
                "shot_count": len(descriptors),
                "detected_shot_count": len(boundaries),
                "scene_log": str(detection_log),
                "partial": self.config.max_shots is not None,
                "shot_sampling_strategy": self.config.shot_sampling_strategy,
            },
            analysis={
                "analyzer": self.analyzer.name,
                "frame_sampling": ["beginning", "middle", "ending"],
                "quality_analyzer": "local_luma_and_laplacian_v1",
                "analysis_error_count": len(analysis_errors),
                "analysis_errors": analysis_errors,
                "excluded_shot_count": len(excluded_analysis_shots | prefetch_excluded_shots),
                "excluded_shot_ids": sorted(excluded_analysis_shots | prefetch_excluded_shots),
                "analysis_exclusion_catalog_version": str(
                    getattr(
                        self.analyzer,
                        "analysis_exclusion_catalog_version",
                        "legacy",
                    )
                ),
                "analysis_cache": {
                    "strategy": "ordered-frame-content-hash-v1",
                    "directory": str(analysis_cache.cache_dir),
                    "hits": cache_hits,
                    "misses": cache_misses,
                    "policy_exclusion_hits": policy_cache_hits,
                },
                "batch_size": int(getattr(self.analyzer, "batch_size", 1)),
                "generated_at": datetime.now(timezone.utc).isoformat(),
                "source_width": source["width"],
                "source_height": source["height"],
                "source_frame_rate": source["avg_frame_rate"],
            },
            shots=descriptors,
        )
        output_path = output_dir / "shot_catalog.json"
        _atomic_write_json(output_path, catalog.to_dict())
        return output_path

    def prepare_frames(
        self,
        video_path: Path,
        *,
        output_dir: Path,
        scene_log: Path | None = None,
        warm_vlm: bool = False,
    ) -> dict[str, Any]:
        """Extract and publicly stage every sampled frame for one ready video.

        This is a resumable pre-VLM boundary. Download-aware orchestration calls
        it as soon as each individual video is verified, so later downloads do
        not delay frame extraction. Completed shot packets are published while
        subsequent shots are still being extracted. When ``warm_vlm`` is true,
        each successfully published packet is immediately split into provider
        batches and analyzed into the normal content cache; the source-level
        catalog pass later reuses those exact entries. Only JPEG frames are
        staged; the source video is never passed to the public media store.
        """

        video_path = video_path.expanduser().resolve()
        output_dir = output_dir.expanduser().resolve()
        if not video_path.is_file():
            raise FileNotFoundError(video_path)
        output_dir.mkdir(parents=True, exist_ok=True)
        checkpoint_path = output_dir / "frame_preparation.json"
        source_sha256 = _sha256_file(video_path)
        scene_log = scene_log.expanduser().resolve() if scene_log else None
        decode_identity = None
        if self.config.frame_decode_policy == "hybrid_nvdec":
            runtime = persistent_nvdec_runtime()
            decode_identity = runtime.identity(requested="hybrid_nvdec")
            print(
                "[frame-decode] "
                f"source={video_path.name} policy=hybrid_nvdec "
                f"effective={decode_identity['effective']} "
                f"gpu_slots={decode_identity['nvdec_slots']} "
                f"reason={runtime.reason}",
                file=sys.stderr,
                flush=True,
            )
        identity = {
            "version": (
                HYBRID_NVDEC_FRAME_PREPARATION_VERSION
                if decode_identity is not None
                else FRAME_PREPARATION_VERSION
            ),
            "source_video_sha256": source_sha256,
            "scene_log_sha256": _sha256_file(scene_log) if scene_log else None,
            "config": {
                "scene_threshold": self.config.scene_threshold,
                "min_shot_duration": self.config.min_shot_duration,
                "max_shot_duration": self.config.max_shot_duration,
                "max_frame_edge": self.config.max_frame_edge,
                "max_shots": self.config.max_shots,
                "shot_sampling_strategy": self.config.shot_sampling_strategy,
                **({"frame_decode": decode_identity} if decode_identity is not None else {}),
            },
        }
        prepared = self._load_frame_preparation(
            checkpoint_path,
            identity=identity,
        )
        stage_method = getattr(self.analyzer, "stage_public_media", None)
        public_media_packet_size = _public_media_shot_packet_size()
        batch_method = getattr(self.analyzer, "analyze_shot_batch", None)
        inline_images = hasattr(self.analyzer, "public_media_store") and self.analyzer.public_media_store is None
        if inline_images:
            stage_method = None
            public_media_packet_size = int(getattr(self.analyzer, "batch_size", 1))
        warm_enabled = bool(
            warm_vlm and callable(batch_method)
        )
        warm_futures: list[Future[None]] = []
        warm_finished = False
        warm_executor = (
            ThreadPoolExecutor(
                max_workers=int(self.config.max_concurrent_vlm_batches),
                thread_name_prefix="shot-vlm-warm",
            )
            if warm_enabled
            else None
        )
        warm_cache = (
            AnalysisCache(output_dir / ".vlm_analysis_cache")
            if warm_enabled
            else None
        )
        audit_lock = threading.Lock()

        def warm_chunk(
            chunk: tuple[tuple[str, list[FrameSample], str], ...],
        ) -> None:
            assert warm_cache is not None
            worker_analyzer = self.analyzer
            used_worker_clone = False
            clone_method = getattr(self.analyzer, "clone_for_worker", None)
            if callable(clone_method):
                worker_analyzer = clone_method()
                used_worker_clone = True
            worker_batch_method = getattr(worker_analyzer, "analyze_shot_batch", None)
            if not callable(worker_batch_method):
                raise TypeError("VLM warm worker does not support batch analysis")
            by_shot = {
                shot_id: (frames, image_hash)
                for shot_id, frames, image_hash in chunk
            }
            stored: set[str] = set()

            def checkpoint(values: Mapping[str, VisualAnalysis]) -> None:
                if not set(values).issubset(by_shot):
                    raise ValueError("warm VLM partial output identity mismatch")
                for shot_id, visual in values.items():
                    if shot_id in stored:
                        continue
                    if not isinstance(visual, VisualAnalysis):
                        raise TypeError(
                            "warm VLM partial output must contain VisualAnalysis values"
                        )
                    frames, image_hash = by_shot[shot_id]
                    warm_cache.store(
                        frames,
                        self.analyzer,
                        visual,
                        image_hash=image_hash,
                    )
                    stored.add(shot_id)

            checkpoint_method = getattr(
                worker_analyzer, "set_batch_result_callback", None
            )
            if callable(checkpoint_method):
                checkpoint_method(checkpoint)
            audit_start = len(getattr(worker_analyzer, "audit_records", ()))
            try:
                output = worker_batch_method(
                    [(shot_id, frames) for shot_id, frames, _hash in chunk]
                )
                if set(output) != set(by_shot):
                    raise ValueError("warm VLM batch output identity mismatch")
                checkpoint(output)
            except (
                MediaPrefetchError,
                FramePolicyExclusionError,
                ConservativeVisualExclusionError,
            ):
                # The normal catalog pass owns conservative exclusion and
                # recovery policy. Keep any valid partial cache entries, then
                # let that pass retry or split only the unresolved shots.
                pass
            finally:
                if callable(checkpoint_method):
                    checkpoint_method(None)
                if used_worker_clone:
                    parent_audits = getattr(self.analyzer, "audit_records", None)
                    worker_audits = tuple(
                        dict(row)
                        for row in getattr(worker_analyzer, "audit_records", ())[
                            audit_start:
                        ]
                    )
                    if isinstance(parent_audits, list) and worker_audits:
                        with audit_lock:
                            parent_audits.extend(worker_audits)

        def schedule_warm_packet(packet: list[dict[str, Any]]) -> None:
            if warm_executor is None or warm_cache is None:
                return
            misses: list[tuple[str, list[FrameSample], str]] = []
            for item in packet:
                shot_id = str(item["boundary"].shot_id)
                frames = list(item["upload_frames"])
                cached, image_hash = warm_cache.lookup(frames, self.analyzer)
                if cached is None:
                    misses.append((shot_id, frames, image_hash))
            batch_size = int(getattr(self.analyzer, "batch_size", 1))
            if batch_size <= 0:
                raise ValueError("visual analyzer batch_size must be positive")
            submitted = 0
            for offset in range(0, len(misses), batch_size):
                chunk = tuple(misses[offset : offset + batch_size])
                warm_futures.append(warm_executor.submit(warm_chunk, chunk))
                submitted += 1
            print(
                ("[visual-warm] inline frame batch submitted immediately: " if inline_images
                 else "[visual-warm] staged packet submitted immediately: ") +
                f"shots={len(packet)} cache_hits={len(packet) - len(misses)} "
                f"model_batches={submitted}",
                file=sys.stderr,
                flush=True,
            )

        def finish_warm_futures() -> None:
            nonlocal warm_finished
            if warm_finished:
                return
            try:
                for future in warm_futures:
                    future.result()
            finally:
                if warm_executor is not None:
                    warm_executor.shutdown(wait=True, cancel_futures=True)
                warm_finished = True

        staged_incrementally = False
        try:
            if prepared is None:
                with _frame_scratch_workspace(
                    video_path, output_dir / "frames", source_sha256
                ) as (working_video_path, working_frames_dir):
                    source = probe_video(working_video_path, self.ffprobe)
                    generated_scene_log = output_dir / "scene_changes.txt"
                    if scene_log:
                        cuts = load_scene_log(scene_log)
                        detection_source = "existing_scene_log"
                        detection_log = scene_log
                    else:
                        with global_frame_extraction_slot(), frame_decode_route(
                            codec_name=str(source.get("codec_name") or ""),
                            pixel_format=str(source.get("pixel_format") or ""),
                            requested=self.config.frame_decode_policy,
                        ):
                            cuts = detect_scene_cuts(
                                working_video_path,
                                ffmpeg=self.ffmpeg,
                                threshold=self.config.scene_threshold,
                                log_path=generated_scene_log,
                            )
                        detection_source = "ffmpeg_scene_difference"
                        detection_log = generated_scene_log
                    boundaries = cuts_to_shots(
                        cuts,
                        source_duration=source["duration"],
                        min_shot_duration=self.config.min_shot_duration,
                        max_shot_duration=self.config.max_shot_duration,
                        max_shots=self.config.max_shots,
                        sampling_strategy=self.config.shot_sampling_strategy,
                    )

                    def prepare_boundary(boundary: Any) -> dict[str, Any]:
                        with (
                            _GLOBAL_FRAME_EXTRACTION_LIMITER,
                            global_frame_extraction_slot(),
                        ):
                            with frame_decode_route(
                                codec_name=str(source.get("codec_name") or ""),
                                pixel_format=str(source.get("pixel_format") or ""),
                                requested=self.config.frame_decode_policy,
                            ) as route:
                                frames = extract_shot_frames(
                                    working_video_path,
                                    boundary,
                                    frames_dir=working_frames_dir,
                                    ffmpeg=self.ffmpeg,
                                    max_frame_edge=self.config.max_frame_edge,
                                )
                        quality = aggregate_shot_quality(frames)
                        return {
                            "boundary": boundary,
                            "frames": frames,
                            "upload_frames": frames,
                            "quality": quality,
                            "decode_backend": route.backend,
                        }

                    upload_queue: queue.Queue[object] = queue.Queue()
                    upload_stop = object()

                    def upload_ready_packets() -> None:
                        while True:
                            first = upload_queue.get()
                            if first is upload_stop:
                                return
                            packet = [first]
                            stop_after_packet = False
                            while len(packet) < public_media_packet_size:
                                item = upload_queue.get()
                                if item is upload_stop:
                                    stop_after_packet = True
                                    break
                                packet.append(item)
                            if callable(stage_method):
                                stage_method(
                                    tuple(item["upload_frames"] for item in packet)
                                )
                            schedule_warm_packet(packet)
                            if stop_after_packet:
                                return

                    with (
                        ThreadPoolExecutor(
                            max_workers=1,
                            thread_name_prefix=("shot-inline-vlm-dispatch" if inline_images else "shot-hf-upload"),
                        ) as upload_executor,
                        ThreadPoolExecutor(
                            max_workers=2,
                            thread_name_prefix="shot-frame-persist",
                        ) as persist_executor,
                    ):
                        upload_future = upload_executor.submit(upload_ready_packets)

                        def on_frame_ready(_ordinal: int, item: dict[str, Any]) -> None:
                            if callable(stage_method) or warm_enabled:
                                upload_queue.put(item)
                            if working_frames_dir != output_dir / "frames":
                                item["persist_future"] = persist_executor.submit(
                                    _persist_scratch_frames,
                                    item["frames"],
                                    output_dir / "frames",
                                )

                        try:
                            frame_rows = bounded_ordered_map(
                                boundaries,
                                prepare_boundary,
                                max_workers=int(
                                    self.config.max_concurrent_frame_extractions
                                ),
                                thread_name_prefix="shot-frame-extraction",
                                on_success=on_frame_ready,
                            )
                        finally:
                            upload_queue.put(upload_stop)
                        for item in frame_rows:
                            future = item.pop("persist_future", None)
                            if future is not None:
                                item["frames"] = future.result()
                        payload = {
                            "schema_version": "1.0.0",
                            "identity": identity,
                            "decode_summary": {
                                "cpu_shots": sum(
                                    item["decode_backend"] == "cpu"
                                    for item in frame_rows
                                ),
                                "nvdec_shots": sum(
                                    item["decode_backend"] == "nvdec"
                                    for item in frame_rows
                                ),
                                "cpu_frames": sum(
                                    len(item["frames"])
                                    for item in frame_rows
                                    if item["decode_backend"] == "cpu"
                                ),
                                "nvdec_frames": sum(
                                    len(item["frames"])
                                    for item in frame_rows
                                    if item["decode_backend"] == "nvdec"
                                ),
                            },
                            "source": source,
                            "cuts": [asdict(cut) for cut in cuts],
                            "detection_source": detection_source,
                            "detection_log": str(detection_log),
                            "prepared": [
                                {
                                    "boundary": asdict(item["boundary"]),
                                    "decode_backend": item["decode_backend"],
                                    "frames": [
                                        {
                                            **asdict(frame),
                                            "sha256": _sha256_file(Path(frame.path)),
                                        }
                                        for frame in item["frames"]
                                    ],
                                    "quality": asdict(item["quality"]),
                                }
                                for item in frame_rows
                            ],
                        }
                        payload["fingerprint"] = _json_fingerprint(payload)
                        _atomic_write_json(checkpoint_path, payload)
                        upload_future.result()
                        # Warm requests reference scratch-frame paths.  Join
                        # them before the scratch workspace is reclaimed; the
                        # resulting content cache remains valid for the byte-
                        # identical persistent frame copies.
                        finish_warm_futures()
                        staged_incrementally = callable(stage_method) or warm_enabled
                prepared = self._deserialize_frame_preparation(payload)

            if (callable(stage_method) or warm_enabled) and not staged_incrementally:
                prepared_items = list(prepared["prepared"])
                for offset in range(
                    0, len(prepared_items), public_media_packet_size
                ):
                    packet = prepared_items[
                        offset : offset + public_media_packet_size
                    ]
                    if callable(stage_method):
                        stage_method(tuple(item["frames"] for item in packet))
                    for item in packet:
                        item["upload_frames"] = item["frames"]
                    schedule_warm_packet(packet)
            finish_warm_futures()
            return prepared
        except Exception:
            if warm_executor is not None and not warm_finished:
                warm_executor.shutdown(wait=True, cancel_futures=True)
            raise

    @staticmethod
    def _load_frame_preparation(
        checkpoint_path: Path,
        *,
        identity: Mapping[str, Any],
    ) -> dict[str, Any] | None:
        if not checkpoint_path.is_file():
            return None
        try:
            payload = json.loads(checkpoint_path.read_text(encoding="utf-8-sig"))
            if not isinstance(payload, dict) or (
                ShotIntelligencePipeline._frame_preparation_content_identity(payload.get("identity"))
                != ShotIntelligencePipeline._frame_preparation_content_identity(identity)
            ):
                return None
            declared = payload.get("fingerprint")
            unsigned = dict(payload)
            unsigned.pop("fingerprint", None)
            if declared != _json_fingerprint(unsigned):
                return None
            prepared = ShotIntelligencePipeline._deserialize_frame_preparation(payload)
            for item in prepared["prepared"]:
                for frame in item["frames"]:
                    path = Path(frame.path)
                    if not path.is_file():
                        return None
                serialized = next(
                    row
                    for row in payload["prepared"]
                    if row["boundary"]["shot_id"] == item["boundary"].shot_id
                )
                for frame, row in zip(item["frames"], serialized["frames"], strict=True):
                    if _sha256_file(Path(frame.path)) != row.get("sha256"):
                        return None
            return prepared
        except (KeyError, OSError, TypeError, ValueError, json.JSONDecodeError):
            return None

    @staticmethod
    def _frame_preparation_content_identity(identity: Any) -> Any:
        """Scheduling choices do not invalidate hash-verified sampled pixels."""
        if not isinstance(identity, Mapping):
            return identity
        config = identity.get("config")
        if not isinstance(config, Mapping) or not isinstance(config.get("frame_decode"), Mapping):
            return identity
        decode = dict(config["frame_decode"])
        decode.pop("nvdec_slots", None)
        decode.pop("nvdec_wait_for_slot", None)
        return {**identity, "config": {**config, "frame_decode": decode}}

    @staticmethod
    def _deserialize_frame_preparation(payload: Mapping[str, Any]) -> dict[str, Any]:
        from .scene_detection import SceneCut, ShotBoundary

        prepared: list[dict[str, Any]] = []
        for row in payload["prepared"]:
            boundary = row["boundary"]
            frames = row["frames"]
            quality = row["quality"]
            prepared.append(
                {
                    "boundary": ShotBoundary(
                        shot_id=str(boundary["shot_id"]),
                        start_time=float(boundary["start_time"]),
                        end_time=float(boundary["end_time"]),
                    ),
                    "frames": [
                        FrameSample(
                            timestamp=float(frame["timestamp"]),
                            path=str(frame["path"]),
                            position=str(frame["position"]),
                        )
                        for frame in frames
                    ],
                    "quality": QualityDescriptor(
                        sharpness=quality.get("sharpness"),
                        brightness=quality.get("brightness"),
                        blur_score=quality.get("blur_score"),
                    ),
                    "decode_backend": str(row.get("decode_backend") or "cpu"),
                }
            )
        return {
            "source": dict(payload["source"]),
            "cuts": [
                SceneCut(
                    timestamp=float(row["timestamp"]),
                    score=(None if row.get("score") is None else float(row["score"])),
                )
                for row in payload["cuts"]
            ],
            "detection_source": str(payload["detection_source"]),
            "detection_log": Path(str(payload["detection_log"])),
            "prepared": prepared,
            "decode_summary": dict(payload.get("decode_summary") or {}),
        }


def _atomic_write_json(path: Path, data: dict) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(data, ensure_ascii=False, indent=2),
        encoding="utf-8",
        newline="\n",
    )
    os.replace(temporary, path)


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _json_fingerprint(value: Mapping[str, Any]) -> str:
    return hashlib.sha256(
        json.dumps(value, ensure_ascii=False, sort_keys=True).encode("utf-8")
    ).hexdigest()
