from __future__ import annotations

import hashlib
import json
import re
import threading
import time
from dataclasses import dataclass, field, replace
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Mapping, Protocol, Sequence
from urllib.parse import parse_qs, urlparse

from auto_video.shot_intelligence.render_tools import write_json_atomic

from .playwright_backends import (
    CLIPTO_YOUTUBE_URL,
    PlaywrightYouTubeSearchBackend,
    stable_file_identity,
)
from .provider_backends import ParallelYouTubeDownloadBackend
from .recovery import audited_active_acquisition_selection, audited_replaced_acquisition_video_ids
from .acquisition_query_recovery import bind_query_origins, next_repair_plan, query_origin_map
from .query_planner import (
    DeterministicYouTubeQueryPlanner,
    StructuredInferenceBackend,
    YouTubeQueryPlanner,
    YouTubeQueryRepairer,
    explicit_or_planned_queries,
)
from .schema import (
    DownloadedYouTubeAsset,
    YOUTUBE_ACQUISITION_SCHEMA_VERSION,
    YouTubeAcquisitionConfig,
    YouTubeAcquisitionResult,
    YouTubeCandidate,
    is_download_size_limit_failure,
    is_download_video_decode_failure,
    is_download_video_orientation_failure,
)


class YouTubeSearchBackend(Protocol):
    name: str

    def search(
        self,
        queries: Sequence[str],
        *,
        max_results_per_query: int,
    ) -> Sequence[Mapping[str, Any]]: ...


class YouTubeDownloadBackend(Protocol):
    name: str

    def download(
        self,
        candidates: Sequence[YouTubeCandidate],
        *,
        assets_dir: Path,
        ffmpeg_path: Path,
        ffprobe_path: Path,
    ) -> Sequence[DownloadedYouTubeAsset]: ...


class AssetReadyCandidateRejected(RuntimeError):
    """A verified download became unusable before its source slot was bound."""


class YouTubeCandidateSelector(Protocol):
    def select(
        self,
        candidates: Sequence[YouTubeCandidate],
        *,
        instruction: str,
        queries: Sequence[str],
        limit: int,
    ) -> tuple[YouTubeCandidate, ...]: ...

    def identity(self) -> dict[str, Any]: ...


@dataclass
class LLMYouTubeCandidateSelector:
    """Let the production backend choose relevant metadata candidates pre-download."""

    backend: StructuredInferenceBackend
    minimum_selection_count: int = 1
    last_decision: dict[str, Any] = field(default_factory=dict, init=False)

    def select(
        self,
        candidates: Sequence[YouTubeCandidate],
        *,
        instruction: str,
        queries: Sequence[str],
        limit: int,
    ) -> tuple[YouTubeCandidate, ...]:
        if not candidates:
            return ()
        if limit <= 0:
            raise ValueError("candidate selection limit must be positive")
        if self.minimum_selection_count <= 0:
            raise ValueError("candidate selection minimum must be positive")
        by_id = {value.video_id: value for value in candidates}
        required_count = min(
            int(self.minimum_selection_count),
            int(limit),
            len(candidates),
        )
        response = self.backend.infer_json(
            task="youtube_material_candidate_selection",
            system_prompt=(
                "Select YouTube search candidates that materially address the supplied "
                "footage-gap queries. Judge relevance from title, channel, description, "
                "duration, and matched query metadata. For an initial multi-subject or "
                "long-form acquisition, optimize for downstream editing capacity rather "
                "than the smallest possible source set: cover every named subject, prefer "
                "at least two materially different useful videos per subject when the "
                "search results allow it, and vary channels, scene types, seasons, and "
                "camera coverage. Select at least minimum_downloads_if_available candidates "
                "when that many candidates are available; never reduce the count merely "
                "because one apparently comprehensive video exists. Prefer explicit named-"
                "subject attribution. Reject unrelated popular results. Return only IDs "
                "from the candidate list. This is a pre-download metadata decision; "
                "downstream VLM will still verify the actual frames."
            ),
            user_payload={
                "instruction": instruction.strip(),
                "queries": list(queries),
                "max_downloads": int(limit),
                "minimum_downloads_if_available": required_count,
                "candidates": [value.to_dict() for value in candidates],
            },
            response_schema={
                "type": "object",
                "additionalProperties": False,
                "required": ["selected", "selection_summary"],
                "properties": {
                    "selected": {
                        "type": "array",
                        "minItems": required_count,
                        "maxItems": min(int(limit), len(candidates)),
                        "items": {
                            "type": "object",
                            "additionalProperties": False,
                            "required": ["video_id", "reason"],
                            "properties": {
                                "video_id": {"enum": list(by_id)},
                                "reason": {"type": "string", "minLength": 1},
                            },
                        },
                    },
                    "selection_summary": {"type": "string", "minLength": 1},
                },
            },
        )
        rows = list(response.get("selected") or ())
        selected_ids = [str(value.get("video_id") or "") for value in rows]
        if not required_count <= len(selected_ids) <= limit:
            raise ValueError("LLM YouTube selector returned an invalid selection count")
        if len(set(selected_ids)) != len(selected_ids):
            raise ValueError("LLM YouTube selector returned duplicate video IDs")
        unknown = [value for value in selected_ids if value not in by_id]
        if unknown:
            raise ValueError(f"LLM YouTube selector invented candidate IDs: {unknown}")
        self.last_decision = {
            "response": dict(response),
            "selected_video_ids": selected_ids,
        }
        return tuple(by_id[value] for value in selected_ids)

    def identity(self) -> dict[str, Any]:
        value: dict[str, Any] = {
            "name": "structured-llm-youtube-candidate-selector-v2-capacity-aware",
            "type": "llm",
            "model": str(getattr(self.backend, "model_name", "")),
            "minimum_selection_count": int(self.minimum_selection_count),
            "fallback_used": False,
        }
        if self.last_decision:
            value["decision"] = dict(self.last_decision)
        return value


def _retryable_youtube_search_failure(exc: BaseException) -> bool:
    text = f"{type(exc).__name__}: {exc}".casefold()
    return any(
        marker in text
        for marker in (
            "err_connection_timed_out",
            "err_internet_disconnected",
            "err_network_changed",
            "err_connection_reset",
            "err_connection_closed",
            "err_tunnel_connection_failed",
            "err_proxy_connection_failed",
            "err_name_not_resolved",
            "timed out",
            "timeout",
            "http 408",
            "http 429",
            "http 500",
            "http 502",
            "http 503",
            "http 504",
            "bad gateway",
            "service unavailable",
            "youtube_search_challenge",
            "youtube_search_results_unavailable",
            "network",
        )
    )


def _search_with_transient_retries(
    searcher: YouTubeSearchBackend,
    queries: Sequence[str],
    *,
    instruction: str,
    query_repairer: YouTubeQueryRepairer | None,
    max_results_per_query: int,
    retry_delays_seconds: Sequence[float],
    audit_path: Path,
) -> Sequence[Mapping[str, Any]]:
    attempts: list[dict[str, Any]] = []
    delays = tuple(float(value) for value in retry_delays_seconds)
    active_queries = tuple(str(value) for value in queries)
    accumulated_rows: list[Mapping[str, Any]] = []
    successful_queries: list[str] = []
    audit: dict[str, Any] = {
        "schema_version": "1.1.0",
        "search_backend": str(searcher.name),
        "queries": list(queries),
        "query_repairer": (
            query_repairer.identity() if query_repairer is not None else None
        ),
        "max_results_per_query": int(max_results_per_query),
        "retry_delays_seconds": list(delays),
        "attempts": attempts,
        "complete": False,
    }
    for attempt_index in range(len(delays) + 1):
        started_at = datetime.now(timezone.utc).isoformat()
        search_error: Exception | None = None
        try:
            rows = tuple(
                searcher.search(
                    active_queries,
                    max_results_per_query=max_results_per_query,
                )
            )
        except Exception as exc:
            rows = ()
            search_error = exc
        accumulated_rows.extend(rows)
        diagnostics_value = getattr(searcher, "last_search_diagnostics", None)
        diagnostics = (
            [dict(value) for value in diagnostics_value if isinstance(value, Mapping)]
            if isinstance(diagnostics_value, list)
            else []
        )
        failed_queries = [
            value for value in diagnostics if value.get("status") == "failed"
        ]
        succeeded_now = [
            str(value.get("effective_query") or "")
            for value in diagnostics
            if value.get("status") == "succeeded"
            and str(value.get("effective_query") or "")
        ]
        if not diagnostics and rows:
            succeeded_now = list(active_queries)
        for query in succeeded_now:
            if query not in successful_queries:
                successful_queries.append(query)
        retryable = search_error is None or _retryable_youtube_search_failure(search_error)
        has_retry = retryable and attempt_index < len(delays)
        attempt: dict[str, Any] = {
            "attempt": attempt_index + 1,
            "started_at": started_at,
            "finished_at": datetime.now(timezone.utc).isoformat(),
            "status": (
                "partial" if rows and failed_queries else
                "failed" if search_error is not None else
                "succeeded"
            ),
            "active_queries": list(active_queries),
            "candidate_row_count": len(rows),
            "accumulated_candidate_row_count": len(accumulated_rows),
            "query_diagnostics": diagnostics,
            "retryable": retryable,
            "next_retry_delay_seconds": delays[attempt_index] if has_retry else None,
        }
        if search_error is not None:
            attempt.update(
                {
                    "error_type": type(search_error).__name__,
                    "error": str(search_error),
                }
            )

        if search_error is None and not failed_queries:
            attempts.append(attempt)
            audit["complete"] = True
            audit["successful_queries"] = successful_queries
            write_json_atomic(audit_path, audit)
            return tuple(accumulated_rows)

        repairable_failures = [
            value
            for value in failed_queries
            if "youtube_search_results_unavailable" in str(value.get("error") or "").casefold()
        ]
        repair_by_index: dict[int, dict[str, Any]] = {}
        if repairable_failures and query_repairer is not None:
            try:
                repairs = query_repairer.repair_failed_queries(
                    instruction,
                    failures=repairable_failures,
                    successful_queries=successful_queries,
                )
                repair_by_index = {
                    int(value["query_index"]): dict(value) for value in repairs
                }
                attempt["query_repair"] = {
                    "status": "succeeded",
                    "owner": "sol",
                    "repairs": [dict(value) for value in repairs],
                }
            except Exception as exc:
                attempt["query_repair"] = {
                    "status": "failed",
                    "owner": "sol",
                    "error_type": type(exc).__name__,
                    "error": str(exc),
                }

        next_queries: list[str] = []
        if search_error is not None and not repairable_failures:
            next_queries.extend(active_queries)
        elif failed_queries:
            for failure in failed_queries:
                query_index = int(failure.get("query_index", -1))
                repair = repair_by_index.get(query_index)
                query = (
                    str(repair["repaired_query"])
                    if repair is not None
                    else str(failure.get("effective_query") or "")
                )
                if query and query not in next_queries:
                    next_queries.append(query)
        elif search_error is not None:
            next_queries.extend(active_queries)

        attempts.append(attempt)
        if not has_retry:
            if accumulated_rows:
                audit["complete"] = True
                audit["partial_query_failures"] = True
                audit["successful_queries"] = successful_queries
                audit["unresolved_queries"] = next_queries
                write_json_atomic(audit_path, audit)
                return tuple(accumulated_rows)
            write_json_atomic(audit_path, audit)
            if search_error is not None:
                raise search_error
            raise RuntimeError("YouTube search returned no candidate rows")
        if next_queries:
            active_queries = tuple(next_queries)
        write_json_atomic(audit_path, audit)
        time.sleep(delays[attempt_index])
    raise AssertionError("unreachable YouTube search retry state")


def acquire_youtube_materials(
    instruction: str,
    *,
    output_dir: Path,
    assets_dir: Path,
    config: YouTubeAcquisitionConfig | None = None,
    explicit_queries: Sequence[str] = (),
    query_planner: YouTubeQueryPlanner | None = None,
    candidate_selector: YouTubeCandidateSelector | None = None,
    search_backend: YouTubeSearchBackend | None = None,
    download_backend: YouTubeDownloadBackend | None = None,
    download: bool = False,
    ffmpeg_path: Path | None = None,
    ffprobe_path: Path | None = None,
    max_queries: int = 6,
    excluded_video_ids: Sequence[str] = (),
    selection_ready_callback: Callable[
        [tuple[YouTubeCandidate, ...]], None
    ]
    | None = None,
    asset_ready_callback: Callable[
        [YouTubeCandidate, DownloadedYouTubeAsset],
        DownloadedYouTubeAsset | None,
    ]
    | None = None,
    asset_rejection_reason: Callable[
        [YouTubeCandidate, DownloadedYouTubeAsset], str | None
    ]
    | None = None,
    asset_rejection_identity: Mapping[str, Any] | None = None,
) -> YouTubeAcquisitionResult:
    config = config or YouTubeAcquisitionConfig()
    config.validate()
    planner = query_planner or DeterministicYouTubeQueryPlanner()
    queries = explicit_or_planned_queries(
        instruction,
        explicit_queries,
        planner=planner,
        max_queries=max_queries,
    )
    if not queries:
        raise ValueError("YouTube acquisition requires at least one search query")
    searcher = search_backend or PlaywrightYouTubeSearchBackend(config)
    excluded = tuple(dict.fromkeys(str(value) for value in excluded_video_ids if value))
    acquisition_dir = output_dir.expanduser().resolve() / "web_acquisition"
    acquisition_dir.mkdir(parents=True, exist_ok=True)
    search_cache_path = acquisition_dir / "youtube_search_candidates.json"
    search_cache_key = _stable_hash(
        {
            "version": "youtube-search-candidates-cache-v1",
            "instruction": instruction.strip(),
            "queries": list(queries),
            "search_backend": searcher.name,
            "max_results_per_query": config.max_results_per_query,
            "min_duration_seconds": config.min_duration_seconds,
            "max_duration_seconds": config.max_duration_seconds,
            "excluded_video_ids": list(excluded),
        }
    )
    search_cache = _load_json_object(search_cache_path)
    search_reused = bool(search_cache.get("cache_key") == search_cache_key)
    if search_reused:
        candidates = tuple(
            _candidate_from_dict(value)
            for value in search_cache.get("candidates", ())
            if isinstance(value, Mapping)
        )
    else:
        query_repairer = (
            planner
            if callable(getattr(planner, "repair_failed_queries", None))
            else None
        )
        raw = _search_with_transient_retries(
            searcher,
            queries,
            instruction=instruction,
            query_repairer=query_repairer,
            max_results_per_query=config.max_results_per_query,
            retry_delays_seconds=config.search_retry_delays_seconds,
            audit_path=acquisition_dir / "youtube_search_attempts.json",
        )
        excluded_set = set(excluded)
        candidates = tuple(
            value
            for value in rank_youtube_candidates(
                raw, instruction=instruction, config=config
            )
            if value.video_id not in excluded_set
        )
        write_json_atomic(
            search_cache_path,
            {
                "schema_version": "1.0.0",
                "cache_key": search_cache_key,
                "queries": list(queries),
                "excluded_video_ids": list(excluded),
                "candidates": [value.to_dict() for value in candidates],
            },
        )
    if not candidates:
        raise RuntimeError("YouTube search returned no new eligible video candidates")

    # Keep deeper search results separate from the first-page cache.  A failed
    # acquisition can resume its exact selection while still seeing candidates
    # discovered after the original pool was exhausted.
    expansion_path = acquisition_dir / "youtube_search_expansion.json"
    expansion = _load_json_object(expansion_path)
    if expansion.get("search_cache_key") != search_cache_key:
        expansion = {
            "schema_version": "1.0.0",
            "search_cache_key": search_cache_key,
            "attempts": [],
            "candidates": [],
        }
    expansion_candidates = tuple(
        _candidate_from_dict(value)
        for value in expansion.get("candidates", ())
        if isinstance(value, Mapping)
    )
    known_ids = {value.video_id for value in candidates}
    candidates += tuple(
        value for value in expansion_candidates
        if value.video_id not in known_ids
        and value.video_id not in excluded
    )
    candidates = tuple(bind_query_origins(value, query_origin_map(expansion, queries))
                       for value in candidates)

    selector_static = (
        candidate_selector.identity()
        if candidate_selector is not None
        else {
            "name": "query-diverse-ranked-selection-v1",
            "type": "deterministic",
            "fallback_used": False,
        }
    )
    selector_static.pop("decision", None)
    selection_cache_path = acquisition_dir / "youtube_candidate_selection.json"
    selection_cache_input = {
        "version": "youtube-candidate-selection-cache-v1",
        "search_cache_key": search_cache_key,
        "max_downloads": config.max_downloads,
        "selector": selector_static,
    }
    if asset_rejection_identity is not None:
        selection_cache_input["asset_rejection_identity"] = dict(
            asset_rejection_identity
        )
    selection_cache_key = _stable_hash(selection_cache_input)
    selection_cache = _load_json_object(selection_cache_path)
    by_id = {value.video_id: value for value in candidates}
    completeness_cache_path = (
        acquisition_dir / "youtube_download_completeness.json"
    )
    prior_completeness = _load_json_object(completeness_cache_path)
    resumable_ids = [
        str(value)
        for value in prior_completeness.get("final_selected_video_ids", ())
    ]
    completeness_resume_reused = bool(
        prior_completeness.get("selection_cache_key") == selection_cache_key
        and not bool(prior_completeness.get("complete"))
        and resumable_ids
        and len(set(resumable_ids)) == len(resumable_ids)
        and all(value in by_id for value in resumable_ids)
    )
    cached_ids = [
        str(value)
        for value in selection_cache.get("selected_video_ids", ())
    ]
    if completeness_resume_reused:
        cached_ids = resumable_ids
    selection_reused = bool(
        selection_cache.get("cache_key") == selection_cache_key
        and cached_ids
        and len(set(cached_ids)) == len(cached_ids)
        and all(value in by_id for value in cached_ids)
    )
    if selection_reused:
        # A failed replacement inference can leave the cache at its original
        # decision while the overlap journal contains later model choices.
        # Replay only an audited selection; never replace a bound source slot.
        replayed_ids = audited_active_acquisition_selection(output_dir)
        if replayed_ids and all(value in by_id for value in replayed_ids):
            cached_ids = list(replayed_ids)
        selected = tuple(by_id[value] for value in cached_ids)
        selector_identity = dict(
            selection_cache.get("candidate_selector") or selector_static
        )
    else:
        selected = (
            candidate_selector.select(
                candidates,
                instruction=instruction,
                queries=queries,
                limit=config.max_downloads,
            )
            if candidate_selector is not None
            else select_diverse_candidates(
                candidates,
                queries=queries,
                limit=config.max_downloads,
            )
        )
        selector_identity = (
            candidate_selector.identity()
            if candidate_selector is not None
            else selector_static
        )
        write_json_atomic(
            selection_cache_path,
            {
                "schema_version": "1.0.0",
                "cache_key": selection_cache_key,
                "search_cache_key": search_cache_key,
                "search_reused": search_reused,
                "candidate_selector": selector_identity,
                "selected_video_ids": [value.video_id for value in selected],
                "selected": [value.to_dict() for value in selected],
            },
        )
    if not selected:
        raise RuntimeError("YouTube search returned no eligible video candidates")
    if selection_ready_callback is not None:
        selection_ready_callback(tuple(selected))

    downloads: tuple[DownloadedYouTubeAsset, ...] = ()
    download_failures: tuple[dict[str, Any], ...] = ()
    download_provider_races: tuple[dict[str, Any], ...] = ()
    download_backend_name: str | None = None
    if download:
        if ffmpeg_path is None or ffprobe_path is None:
            raise ValueError(
                "YouTube download verification and audio repair require FFmpeg and FFprobe"
            )
        default_downloader = download_backend is None
        def validate_asset(
            asset: DownloadedYouTubeAsset,
            *, identity_retry_delays: tuple[float, ...] = (0.05,),
        ) -> tuple[DownloadedYouTubeAsset | None, str | None]:
            # A provider race can atomically replace a shared path with the
            # same verified bytes while this read is in progress.  Let that
            # single transient settle; persistent mutation is still rejected
            # and the acquisition loop advances to the next candidate.
            for identity_attempt in range(len(identity_retry_delays) + 1):
                try:
                    actual_size, actual_hash = stable_file_identity(
                        Path(asset.local_path), max_bytes=config.max_file_size_bytes
                    )
                    break
                except (OSError, ValueError) as exc:
                    changed_during_read = (
                        "changed during verification" in str(exc).casefold()
                    )
                    if identity_attempt < len(identity_retry_delays) and changed_during_read:
                        time.sleep(identity_retry_delays[identity_attempt])
                        continue
                    return None, (
                        "downloaded file verification failed: "
                        f"{type(exc).__name__}: {exc}"
                    )
            if actual_hash != asset.sha256:
                return None, "downloaded file SHA-256 differs from its verified download record"
            if actual_size != asset.byte_size:
                asset = replace(asset, byte_size=actual_size)
            return asset, None

        # The default downloader can report a verified winner before all
        # competing provider futures have drained.  A late loser may replace
        # the shared destination inode before the acquisition loop performs
        # its second identity check.  Preserve a content-addressed asset
        # returned by the ready callback so completion accounting validates
        # the same immutable bytes that source analysis already consumed.
        stabilized_assets: dict[
            tuple[str, str], DownloadedYouTubeAsset
        ] = {}
        callback_rejections: dict[tuple[str, str], str] = {}
        stabilized_assets_lock = threading.Lock()

        def forward_accepted_asset(
            candidate: YouTubeCandidate, asset: DownloadedYouTubeAsset
        ) -> None:
            asset, validation_error = validate_asset(asset)
            if validation_error is not None or asset is None:
                return
            if (
                asset_rejection_reason is None
                or asset_rejection_reason(candidate, asset) is None
            ) and asset_ready_callback is not None:
                try:
                    stabilized = asset_ready_callback(candidate, asset)
                except AssetReadyCandidateRejected as exc:
                    with stabilized_assets_lock:
                        callback_rejections[(asset.video_id, asset.sha256)] = str(exc)
                    return
                if stabilized is None:
                    return
                if not isinstance(stabilized, DownloadedYouTubeAsset):
                    raise TypeError(
                        "asset-ready callback must return DownloadedYouTubeAsset or None"
                    )
                if (
                    stabilized.video_id != asset.video_id
                    or stabilized.sha256 != asset.sha256
                ):
                    raise ValueError(
                        "asset-ready callback changed verified media identity"
                    )
                # Analysis may create hard links to the frozen inode immediately
                # after this callback returns. Link metadata/cache propagation
                # can change ctime while all bytes remain identical. Retry the
                # exact same strict identity/SHA check over a bounded settle window.
                stabilized, stabilized_error = validate_asset(
                    stabilized, identity_retry_delays=(0.05, 0.2, 0.5, 1.0)
                )
                if stabilized_error is not None or stabilized is None:
                    raise RuntimeError(
                        "asset-ready callback returned an invalid stabilized asset: "
                        + str(stabilized_error)
                    )
                key = (stabilized.video_id, stabilized.sha256)
                with stabilized_assets_lock:
                    previous = stabilized_assets.get(key)
                    if previous is not None and (
                        Path(previous.local_path).expanduser().resolve()
                        != Path(stabilized.local_path).expanduser().resolve()
                    ):
                        raise RuntimeError(
                            "asset-ready callback returned two stabilized paths for "
                            "one verified asset"
                        )
                    stabilized_assets[key] = stabilized

        downloader = download_backend or ParallelYouTubeDownloadBackend(
            config,
            on_asset_ready=forward_accepted_asset,
        )
        download_backend_name = str(getattr(downloader, "name", type(downloader).__name__))
        target_download_count = len(selected)
        active_selection = list(selected)
        downloaded_by_id: dict[str, DownloadedYouTubeAsset] = {}
        prior_downloaded_ids = {
            str(value)
            for value in prior_completeness.get("final_downloaded_video_ids", ())
        }
        prior_requested_ids = {
            str(video_id)
            for row in prior_completeness.get("rounds", ())
            if isinstance(row, Mapping)
            for video_id in row.get("requested_video_ids", ())
        }
        attempted_failed_ids: set[str] = (
            prior_requested_ids - prior_downloaded_ids
            if completeness_resume_reused
            else set()
        )
        if selection_reused:
            attempted_failed_ids.update(audited_replaced_acquisition_video_ids(output_dir))
        prior_failures = _load_json_object(acquisition_dir / "youtube_download_attempt_failures.json")
        historical_failures: list[dict[str, Any]] = (
            [dict(row) for row in prior_failures.get("failures", ()) if isinstance(row, Mapping)]
            if completeness_resume_reused and prior_failures.get("selection_cache_key") == selection_cache_key
            else []
        )
        completeness_rounds: list[dict[str, Any]] = (
            [
                dict(value)
                for value in prior_completeness.get("rounds", ())
                if isinstance(value, Mapping)
            ]
            if completeness_resume_reused
            else []
        )
        failure_offset = 0
        race_offset = 0
        races: list[dict[str, Any]] = []
        # Every replacement round consumes previously unattempted candidate
        # IDs, so the candidate pool itself is the finite termination bound.
        # A fixed three-round cap used to stop recoverable 7/8 acquisitions.
        maximum_completeness_rounds = max(3, len(candidates) + 2)
        first_round_index = len(completeness_rounds) + 1
        round_index = first_round_index - 1
        while round_index < maximum_completeness_rounds:
            round_index += 1
            pending = tuple(
                value
                for value in active_selection
                if value.video_id not in downloaded_by_id
            )
            if not pending:
                break
            returned = tuple(
                downloader.download(
                    pending,
                    assets_dir=assets_dir,
                    ffmpeg_path=ffmpeg_path,
                    ffprobe_path=ffprobe_path,
                )
            )
            if not default_downloader and asset_ready_callback is not None:
                pending_by_id = {value.video_id: value for value in pending}
                for asset in returned:
                    candidate = pending_by_id.get(asset.video_id)
                    if candidate is not None:
                        forward_accepted_asset(candidate, asset)
            pending_by_id = {value.video_id: value for value in pending}
            # A provider race can deliver and freeze a verified winner through
            # ``on_asset_ready`` before the aggregate downloader later reports
            # that candidate as failed (for example, a late EPIPE while draining
            # another provider).  The immutable callback asset is already the
            # exact media consumed by source analysis, so include it in final
            # download accounting even when it is absent from ``returned``.
            returned_by_id = {asset.video_id: asset for asset in returned}
            with stabilized_assets_lock:
                for (video_id, _sha256), asset in stabilized_assets.items():
                    if video_id in pending_by_id:
                        returned_by_id[video_id] = asset
            returned = tuple(
                returned_by_id[video_id]
                for video_id in pending_by_id
                if video_id in returned_by_id
            )
            rejected_assets: list[dict[str, Any]] = []
            size_corrections: list[dict[str, Any]] = []
            for asset in returned:
                with stabilized_assets_lock:
                    callback_rejection = callback_rejections.get(
                        (asset.video_id, asset.sha256)
                    )
                    asset = stabilized_assets.get(
                        (asset.video_id, asset.sha256), asset
                    )
                candidate = pending_by_id.get(asset.video_id)
                if candidate is None:
                    raise RuntimeError(
                        "YouTube download backend returned an unselected video id: "
                        f"{asset.video_id}"
                    )
                if callback_rejection is not None:
                    rejected_assets.append(
                        {
                            "video_id": asset.video_id,
                            "title": candidate.title,
                            "error_type": "AssetReadyCandidateRejected",
                            "error": callback_rejection[:240],
                        }
                    )
                    continue
                verified_asset, validation_error = validate_asset(asset)
                if validation_error is not None or verified_asset is None:
                    rejected_assets.append(
                        {
                            "video_id": asset.video_id,
                            "title": candidate.title,
                            "error_type": "DownloadedAssetValidationFailed",
                            "error": str(validation_error)[:240],
                        }
                    )
                    continue
                if verified_asset.byte_size != asset.byte_size:
                    size_corrections.append(
                        {
                            "video_id": asset.video_id,
                            "recorded_byte_size": asset.byte_size,
                            "verified_byte_size": verified_asset.byte_size,
                            "sha256": verified_asset.sha256,
                        }
                    )
                reason = (
                    asset_rejection_reason(candidate, verified_asset)
                    if asset_rejection_reason is not None
                    else None
                )
                if reason is not None:
                    rejected_assets.append(
                        {
                            "video_id": asset.video_id,
                            "title": candidate.title,
                            "error_type": "RejectedVerifiedAsset",
                            "error": str(reason)[:240],
                        }
                    )
                    continue
                downloaded_by_id[verified_asset.video_id] = verified_asset
            all_failure_rows = [
                dict(value)
                for value in getattr(downloader, "failure_records", ())
                if isinstance(value, Mapping)
            ]
            round_failure_rows = all_failure_rows[failure_offset:] + rejected_assets
            failure_offset = len(all_failure_rows)
            all_race_rows = [
                dict(value)
                for value in getattr(downloader, "provider_attempt_records", ())
                if isinstance(value, Mapping)
            ]
            races.extend(all_race_rows[race_offset:])
            race_offset = len(all_race_rows)
            # Reconcile once more at the replacement boundary.  A streaming
            # consumer may already have accepted and frozen a verified asset
            # even when a late provider/drain result causes the aggregate
            # downloader bookkeeping to omit that candidate.  Such a bound
            # callback winner is authoritative for this acquisition round and
            # must never be replaced with a different video ID.
            with stabilized_assets_lock:
                stabilized_by_video_id: dict[str, DownloadedYouTubeAsset] = {}
                for (video_id, _sha256), asset in stabilized_assets.items():
                    if video_id not in pending_by_id:
                        continue
                    previous = stabilized_by_video_id.get(video_id)
                    if previous is not None and previous.sha256 != asset.sha256:
                        raise RuntimeError(
                            "asset-ready callback accepted conflicting verified "
                            f"media identities for {video_id}"
                        )
                    stabilized_by_video_id[video_id] = asset
            for video_id, asset in stabilized_by_video_id.items():
                if video_id in downloaded_by_id:
                    continue
                verified_asset, validation_error = validate_asset(asset)
                if validation_error is not None or verified_asset is None:
                    raise RuntimeError(
                        "bound asset-ready callback winner became invalid before "
                        f"completion accounting for {video_id}: {validation_error}"
                    )
                candidate = pending_by_id[video_id]
                reason = (
                    asset_rejection_reason(candidate, verified_asset)
                    if asset_rejection_reason is not None
                    else None
                )
                if reason is not None:
                    raise RuntimeError(
                        "bound asset-ready callback winner failed the final asset "
                        f"policy for {video_id}: {reason}"
                    )
                downloaded_by_id[video_id] = verified_asset
            missing = [
                value
                for value in pending
                if value.video_id not in downloaded_by_id
            ]
            reported_ids = {
                str(value.get("video_id") or "") for value in round_failure_rows
            }
            for value in missing:
                if value.video_id not in reported_ids:
                    round_failure_rows.append(
                        {
                            "video_id": value.video_id,
                            "title": value.title,
                            "error_type": "MissingDownloadResult",
                            "error": "download backend returned no verified asset",
                        }
                    )
            historical_failures.extend(
                {**value, "completeness_round": round_index}
                for value in round_failure_rows
            )
            completeness_row: dict[str, Any] = {
                "round": round_index,
                "requested_video_ids": [value.video_id for value in pending],
                "downloaded_video_ids": [
                    value.video_id
                    for value in pending
                    if value.video_id in downloaded_by_id
                ],
                "missing_video_ids": [value.video_id for value in missing],
                "replacement_video_ids": [],
                "time_budget_exceeded_video_ids": [
                    str(value.get("video_id") or "")
                    for value in round_failure_rows
                    if "progress-time-budget-exceeded"
                    in str(value.get("error") or "")
                ],
                "size_limit_exceeded_video_ids": [
                    str(value.get("video_id") or "")
                    for value in round_failure_rows
                    if is_download_size_limit_failure(value)
                ],
                "orientation_rejected_video_ids": [
                    str(value.get("video_id") or "")
                    for value in round_failure_rows
                    if is_download_video_orientation_failure(value)
                ],
                "decode_rejected_video_ids": [
                    str(value.get("video_id") or "")
                    for value in round_failure_rows
                    if is_download_video_decode_failure(value)
                ],
                "asset_rejected_video_ids": [
                    str(value.get("video_id") or "") for value in rejected_assets
                ],
                "asset_size_corrections": size_corrections,
            }
            completeness_rounds.append(completeness_row)
            if not missing:
                continue
            attempted_failed_ids.update(value.video_id for value in missing)
            if (
                round_index == 1
                and not completeness_row["time_budget_exceeded_video_ids"]
                and not completeness_row["size_limit_exceeded_video_ids"]
                and not completeness_row["orientation_rejected_video_ids"]
                and not completeness_row["decode_rejected_video_ids"]
                and not completeness_row["asset_rejected_video_ids"]
            ):
                # Retry the exact Sol selection once. Existing verified assets
                # are reused, so only missing IDs incur work.
                continue
            if round_index >= maximum_completeness_rounds:
                break
            unavailable = {
                *downloaded_by_id,
                *attempted_failed_ids,
                *(value.video_id for value in active_selection),
            }
            focused_query_set = {
                query
                for value in missing
                for query in value.matched_queries
            } or set(queries)
            focused_queries = tuple(
                query for query in queries if query in focused_query_set
            ) or queries
            replacement_pool = tuple(
                value
                for value in candidates
                if value.video_id not in unavailable
                and bool(focused_query_set.intersection(value.matched_queries))
            )
            replacement_count = len(missing)
            if len(replacement_pool) < replacement_count:
                # The first search page can be dominated by long videos whose
                # available encodings exceed the media cap.  Search deeper,
                # then try a bounded shorter-footage query before declaring
                # the exact-N acquisition impossible.
                search_plans = (
                    (tuple(queries), max(16, config.max_results_per_query * 2)),
                    (tuple(queries), max(32, config.max_results_per_query * 4)),
                    (
                        tuple(
                            re.sub(r"\b4k\b", "720p", query, flags=re.I)
                            + " short footage"
                            for query in focused_queries
                        ),
                        max(16, config.max_results_per_query * 2),
                    ),
                )
                tried = {
                    (tuple(value.get("queries", ())), int(value.get("max_results_per_query", 0)))
                    for value in expansion.get("attempts", ())
                    if isinstance(value, Mapping) and not value.get("error_type")
                    and value.get("status") != "started"
                }
                for search_queries, result_limit in search_plans:
                    key = (search_queries, result_limit)
                    if key in tried:
                        continue
                    attempt_number = len(expansion["attempts"]) + 1
                    attempt: dict[str, Any] = {
                        "queries": list(search_queries),
                        "max_results_per_query": result_limit,
                    }
                    try:
                        raw_more = _search_with_transient_retries(
                            searcher,
                            search_queries,
                            instruction=instruction,
                            query_repairer=None,
                            max_results_per_query=result_limit,
                            retry_delays_seconds=config.search_retry_delays_seconds,
                            audit_path=acquisition_dir
                            / f"youtube_search_expansion_attempt_{attempt_number:02d}.json",
                        )
                        deeper = rank_youtube_candidates(
                            raw_more, instruction=instruction, config=config
                        )
                        legacy_origins = {
                            re.sub(r"\b4k\b", "720p", query, flags=re.I) + " short footage": query
                            for query in focused_queries
                        }
                        attempt["query_origins"] = {q: legacy_origins[q] for q in search_queries
                                                   if q in legacy_origins}
                        deeper = tuple(bind_query_origins(value, attempt["query_origins"])
                                       for value in deeper)
                        existing_ids = {value.video_id for value in candidates}
                        new_candidates = tuple(
                            value for value in deeper
                            if value.video_id not in existing_ids
                            and value.video_id not in excluded
                        )
                        candidates += new_candidates
                        maximum_completeness_rounds = max(maximum_completeness_rounds, len(candidates) + 2)
                        attempt["new_video_ids"] = [
                            value.video_id for value in new_candidates
                        ]
                    except Exception as exc:
                        attempt["error_type"] = type(exc).__name__
                        attempt["error"] = str(exc)[:1200]
                    expansion["attempts"].append(attempt)
                    expansion["candidates"] = [
                        value.to_dict()
                        for value in candidates
                        if value.video_id not in known_ids
                    ]
                    write_json_atomic(expansion_path, expansion)
                    replacement_pool = tuple(
                        value for value in candidates
                        if value.video_id not in unavailable
                        and bool(focused_query_set.intersection(value.matched_queries))
                    )
                    if len(replacement_pool) >= replacement_count:
                        break
                # Ordinary replacement/deepening is exhausted. The configured
                # API can repair the search wording for the SAME failed needs;
                # counts survive restart and accepted sources are never reset.
                tried = {
                    (tuple(value.get("queries", ())), int(value.get("max_results_per_query", 0)))
                    for value in expansion.get("attempts", ())
                    if isinstance(value, Mapping) and not value.get("error_type")
                    and value.get("status") != "started"
                }
                while len(replacement_pool) < replacement_count:
                    repairs = next_repair_plan(
                        planner, instruction=instruction, original_queries=queries,
                        focused_queries=focused_queries,
                        failed_candidates=historical_failures,
                        tried=tried, result_limit=max(16, config.max_results_per_query * 2),
                        checkpoint_path=acquisition_dir / "youtube_acquisition_query_recovery.json",
                    )
                    if not repairs:
                        break
                    search_queries = tuple(row["repaired_query"] for row in repairs)
                    result_limit = max(16, config.max_results_per_query * 2)
                    origins = {row["repaired_query"]: row["original_query"] for row in repairs}
                    attempt = {"queries": list(search_queries), "max_results_per_query": result_limit,
                               "query_origins": origins, "owner": "pipeline_query_planner",
                               "status": "started"}
                    expansion["attempts"].append(attempt)
                    write_json_atomic(expansion_path, expansion)
                    try:
                        raw_more = _search_with_transient_retries(
                            searcher, search_queries, instruction=instruction, query_repairer=None,
                            max_results_per_query=result_limit,
                            retry_delays_seconds=config.search_retry_delays_seconds,
                            audit_path=acquisition_dir /
                                f"youtube_search_expansion_attempt_{len(expansion['attempts']):02d}.json",
                        )
                        deeper = tuple(bind_query_origins(value, origins) for value in
                            rank_youtube_candidates(raw_more, instruction=instruction, config=config))
                        existing_ids = {value.video_id for value in candidates}
                        new_candidates = tuple(value for value in deeper
                            if value.video_id not in existing_ids and value.video_id not in excluded)
                        candidates += new_candidates
                        maximum_completeness_rounds = max(maximum_completeness_rounds, len(candidates) + 2)
                        attempt.update(status="succeeded",
                                       new_video_ids=[value.video_id for value in new_candidates])
                    except Exception as error:
                        attempt.update(status="failed", error_type=type(error).__name__)
                        write_json_atomic(expansion_path, expansion)
                        raise
                    expansion["candidates"] = [value.to_dict() for value in candidates
                                               if value.video_id not in known_ids]
                    write_json_atomic(expansion_path, expansion)
                    tried.add((search_queries, result_limit))
                    replacement_pool = tuple(value for value in candidates
                        if value.video_id not in unavailable
                        and focused_query_set.intersection(value.matched_queries))
            replacements = (
                candidate_selector.select(
                    replacement_pool,
                    instruction=(
                        instruction
                        + "\nReplace only failed YouTube downloads with equally relevant "
                        "footage for the same subjects; do not reduce company coverage. "
                        + (
                            "The failed candidate exceeded the configured download size "
                            f"limit ({config.max_file_size_bytes} bytes) and must not be "
                            "selected again. "
                            if completeness_row["size_limit_exceeded_video_ids"]
                            else ""
                        )
                        + (
                            "The failed candidate was FFprobe-verified as portrait or "
                            "otherwise non-landscape footage and must not be selected "
                            "again."
                            if completeness_row["orientation_rejected_video_ids"]
                            else ""
                        )
                        + (
                            "The failed candidate had a deterministically corrupt video "
                            "stream and must be replaced rather than retried."
                            if completeness_row["decode_rejected_video_ids"]
                            else ""
                        )
                    ),
                    queries=focused_queries,
                    limit=replacement_count,
                )
                if candidate_selector is not None and replacement_pool
                else select_diverse_candidates(
                    replacement_pool,
                    queries=focused_queries,
                    limit=replacement_count,
                )
            )
            if len(replacements) != replacement_count:
                break
            replacement_iter = iter(replacements)
            missing_ids = {value.video_id for value in missing}
            active_selection = [
                next(replacement_iter) if value.video_id in missing_ids else value
                for value in active_selection
            ]
            completeness_row["replacement_video_ids"] = [
                value.video_id for value in replacements
            ]
            if selection_ready_callback is not None:
                selection_ready_callback(tuple(active_selection))

        selected = tuple(active_selection)
        missing_final = [
            value.video_id
            for value in selected
            if value.video_id not in downloaded_by_id
        ]
        download_provider_races = tuple(races)
        completeness_audit = {
            "schema_version": "1.0.0",
            "selection_cache_key": selection_cache_key,
            "target_download_count": target_download_count,
            "maximum_rounds": maximum_completeness_rounds,
            "rounds": completeness_rounds,
            "final_selected_video_ids": [value.video_id for value in selected],
            "final_downloaded_video_ids": [
                value.video_id
                for value in selected
                if value.video_id in downloaded_by_id
            ],
            "complete": not missing_final and len(selected) == target_download_count,
        }
        write_json_atomic(completeness_cache_path, completeness_audit)
        if historical_failures:
            write_json_atomic(
                acquisition_dir / "youtube_download_attempt_failures.json",
                {
                    "schema_version": "1.0.0",
                    "selection_cache_key": selection_cache_key,
                    "failures": historical_failures,
                },
            )
        if missing_final or len(selected) != target_download_count:
            write_json_atomic(
                acquisition_dir / "youtube_download_failures.json",
                {
                    "schema_version": "1.0.0",
                    "selection_cache_key": selection_cache_key,
                    "failures": historical_failures,
                    "missing_final_video_ids": missing_final,
                },
            )
            raise RuntimeError(
                "YouTube acquisition completeness gate failed before source analysis; "
                f"selected={len(selected)} downloaded={len(downloaded_by_id)} "
                f"missing_video_ids={missing_final}"
            )
        downloads = tuple(
            downloaded_by_id[value.video_id] for value in selected
        )
        download_failures = ()
        # Commit replacement choices only after every final Sol-selected video
        # has a verified local asset. A resume never treats a partial set as a
        # completed acquisition module.
        selector_identity = (
            candidate_selector.identity()
            if candidate_selector is not None
            else selector_identity
        )
        write_json_atomic(
            selection_cache_path,
            {
                "schema_version": "1.0.0",
                "cache_key": selection_cache_key,
                "search_cache_key": search_cache_key,
                "search_reused": search_reused,
                "candidate_selector": selector_identity,
                "selected_video_ids": [value.video_id for value in selected],
                "selected": [value.to_dict() for value in selected],
                "download_completeness_rounds": completeness_rounds,
            },
        )
        if download_provider_races:
            write_json_atomic(
                acquisition_dir / "youtube_download_provider_races.json",
                {
                    "schema_version": "1.0.0",
                    "selection_cache_key": selection_cache_key,
                    "providers": ["clipto", "ssyou", "yt1s", "loader"],
                    "races": list(download_provider_races),
                },
            )

    manifest_path = acquisition_dir / "youtube_clipto_manifest.json"
    result = YouTubeAcquisitionResult(
        manifest_path=manifest_path,
        queries=queries,
        candidates=candidates,
        selected=selected,
        downloads=downloads,
        query_planner=(
            {"name": "explicit-query-list", "type": "explicit", "fallback_used": False}
            if explicit_queries
            else planner.identity()
        ),
        candidate_selector={
            **selector_identity,
            "search_reused": search_reused,
            "selection_reused": selection_reused,
        },
        download_failures=download_failures,
        download_provider_races=download_provider_races,
    )
    write_json_atomic(
        manifest_path,
        _manifest_payload(
            result,
            instruction=instruction,
            search_backend=searcher.name,
            download_backend=(
                download_backend_name if download else None
            ),
            assets_dir=assets_dir,
            config=config,
        ),
    )
    return result


def rank_youtube_candidates(
    rows: Sequence[Mapping[str, Any]],
    *,
    instruction: str,
    config: YouTubeAcquisitionConfig,
) -> tuple[YouTubeCandidate, ...]:
    by_id: dict[str, YouTubeCandidate] = {}
    for row in rows:
        canonical = canonical_youtube_url(str(row.get("url") or ""))
        if canonical is None:
            continue
        video_id, url = canonical
        title = re.sub(r"\s+", " ", str(row.get("title") or "")).strip()
        query = re.sub(r"\s+", " ", str(row.get("query") or "")).strip()
        if not title or not query:
            continue
        badges = str(row.get("badges") or "").casefold()
        if any(value in badges for value in ("live", "直播", "premiere", "首播")):
            continue
        duration_text = str(row.get("duration_text") or "").strip()
        duration = parse_duration_text(duration_text)
        if duration is not None and not (
            config.min_duration_seconds <= duration <= config.max_duration_seconds
        ):
            continue
        try:
            rank = max(1, int(row.get("rank") or 1))
        except (TypeError, ValueError):
            rank = 1
        searchable = " ".join(
            [title, str(row.get("channel") or ""), str(row.get("description") or "")]
        )
        overlap = _token_recall(f"{instruction} {query}", searchable)
        score = round(0.62 / rank + 0.33 * overlap + (0.05 if duration else 0.0), 6)
        candidate = YouTubeCandidate(
            video_id=video_id,
            title=title,
            url=url,
            channel=re.sub(r"\s+", " ", str(row.get("channel") or "")).strip(),
            duration_seconds=duration,
            duration_text=duration_text,
            thumbnail_url=str(row.get("thumbnail_url") or "").strip(),
            matched_queries=(query,),
            search_ranks=(rank,),
            score=score,
        )
        previous = by_id.get(video_id)
        if previous is None:
            by_id[video_id] = candidate
            continue
        matched = tuple(dict.fromkeys(previous.matched_queries + (query,)))
        ranks = previous.search_ranks + (rank,)
        by_id[video_id] = YouTubeCandidate(
            video_id=previous.video_id,
            title=previous.title,
            url=previous.url,
            channel=previous.channel or candidate.channel,
            duration_seconds=(previous.duration_seconds or candidate.duration_seconds),
            duration_text=previous.duration_text or candidate.duration_text,
            thumbnail_url=previous.thumbnail_url or candidate.thumbnail_url,
            matched_queries=matched,
            search_ranks=ranks,
            score=round(max(previous.score, candidate.score) + 0.025 * (len(matched) - 1), 6),
        )
    return tuple(sorted(by_id.values(), key=lambda value: (-value.score, value.video_id)))


def select_diverse_candidates(
    candidates: Sequence[YouTubeCandidate],
    *,
    queries: Sequence[str],
    limit: int,
) -> tuple[YouTubeCandidate, ...]:
    if limit <= 0:
        raise ValueError("candidate selection limit must be positive")
    selected: list[YouTubeCandidate] = []
    selected_ids: set[str] = set()
    for query in queries:
        matches = [
            value
            for value in candidates
            if query in value.matched_queries and value.video_id not in selected_ids
        ]
        if not matches:
            continue
        chosen = matches[0]
        selected.append(chosen)
        selected_ids.add(chosen.video_id)
        if len(selected) >= limit:
            return tuple(selected)
    for candidate in candidates:
        if candidate.video_id in selected_ids:
            continue
        selected.append(candidate)
        selected_ids.add(candidate.video_id)
        if len(selected) >= limit:
            break
    return tuple(selected)


def canonical_youtube_url(value: str) -> tuple[str, str] | None:
    try:
        parsed = urlparse(value.strip())
    except ValueError:
        return None
    host = (parsed.hostname or "").casefold()
    video_id = ""
    if host in {"youtube.com", "www.youtube.com", "m.youtube.com"}:
        if parsed.path == "/watch":
            video_id = str((parse_qs(parsed.query).get("v") or [""])[0])
        elif parsed.path.startswith(("/shorts/", "/embed/")):
            video_id = parsed.path.rstrip("/").rsplit("/", 1)[-1]
    elif host == "youtu.be":
        video_id = parsed.path.strip("/").split("/", 1)[0]
    if not re.fullmatch(r"[A-Za-z0-9_-]{6,20}", video_id):
        return None
    return video_id, f"https://www.youtube.com/watch?v={video_id}"


def parse_duration_text(value: str) -> float | None:
    normalized = re.sub(r"\s+", "", value)
    if not re.fullmatch(r"\d{1,3}(?::\d{1,2}){1,2}", normalized):
        return None
    pieces = [int(part) for part in normalized.split(":")]
    if any(part >= 60 for part in pieces[1:]):
        return None
    total = 0
    for piece in pieces:
        total = total * 60 + piece
    return float(total) if total > 0 else None


def _manifest_payload(
    result: YouTubeAcquisitionResult,
    *,
    instruction: str,
    search_backend: str,
    download_backend: str | None,
    assets_dir: Path,
    config: YouTubeAcquisitionConfig,
) -> dict[str, Any]:
    return {
        "schema_version": YOUTUBE_ACQUISITION_SCHEMA_VERSION,
        "created_at": datetime.now(timezone.utc).isoformat(),
        "instruction": instruction.strip(),
        "query_planner": result.query_planner,
        "search": {
            "provider": "youtube",
            "backend": search_backend,
            "queries": list(result.queries),
            "max_results_per_query": config.max_results_per_query,
            "candidate_count": len(result.candidates),
        },
        "selection": {
            "policy": result.candidate_selector["name"],
            "provider": result.candidate_selector,
            "max_downloads": config.max_downloads,
            "min_duration_seconds": config.min_duration_seconds,
            "max_duration_seconds": config.max_duration_seconds,
            "selected_video_ids": [value.video_id for value in result.selected],
        },
        "candidates": [value.to_dict() for value in result.candidates],
        "selected": [value.to_dict() for value in result.selected],
        "download": {
            "enabled": download_backend is not None,
            "provider": download_backend,
            "clipto_page": CLIPTO_YOUTUBE_URL,
            "assets_dir": str(assets_dir.expanduser().resolve()),
            "max_height": config.max_height,
            "max_file_size_bytes": config.max_file_size_bytes,
            "max_transfer_seconds": config.max_transfer_seconds,
            "assets": [value.to_dict() for value in result.downloads],
            "failures": [dict(value) for value in result.download_failures],
            "partial_success": False,
            "completeness_required": bool(download_backend is not None),
            "completeness_passed": (
                not download_backend
                or (
                    len(result.downloads) == len(result.selected)
                    and {
                        value.video_id for value in result.downloads
                    }
                    == {
                        value.video_id for value in result.selected
                    }
                )
            ),
            "provider_races": [
                dict(value) for value in result.download_provider_races
            ],
        },
        "rights": {
            "license_verified": False,
            "notice": (
                "YouTube search metadata does not prove reuse rights. Download only material "
                "you own, that is public-domain or Creative Commons, or for which you have "
                "permission; review YouTube and Clipto terms before publication."
            ),
        },
    }


def _token_recall(query: str, text: str) -> float:
    query_tokens = _tokens(query)
    if not query_tokens:
        return 0.0
    text_tokens = _tokens(text)
    return len(query_tokens & text_tokens) / len(query_tokens)


def _stable_hash(value: Mapping[str, Any]) -> str:
    payload = json.dumps(
        dict(value), ensure_ascii=False, sort_keys=True, separators=(",", ":")
    ).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def _load_json_object(path: Path) -> dict[str, Any]:
    if not path.is_file():
        return {}
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, json.JSONDecodeError):
        return {}
    return dict(value) if isinstance(value, Mapping) else {}


def _candidate_from_dict(value: Mapping[str, Any]) -> YouTubeCandidate:
    duration = value.get("duration_seconds")
    return YouTubeCandidate(
        video_id=str(value["video_id"]),
        title=str(value["title"]),
        url=str(value["url"]),
        channel=str(value.get("channel") or ""),
        duration_seconds=(float(duration) if duration is not None else None),
        duration_text=str(value.get("duration_text") or ""),
        thumbnail_url=str(value.get("thumbnail_url") or ""),
        matched_queries=tuple(str(item) for item in value.get("matched_queries", ())),
        search_ranks=tuple(int(item) for item in value.get("search_ranks", ())),
        score=float(value.get("score") or 0.0),
    )


def _tokens(value: str) -> set[str]:
    normalized = value.casefold()
    latin = set(re.findall(r"[a-z0-9][a-z0-9&.'’-]*", normalized))
    chinese_runs = re.findall(r"[\u3400-\u9fff]+", normalized)
    chinese: set[str] = set()
    for run in chinese_runs:
        if len(run) == 1:
            chinese.add(run)
        else:
            chinese.update(run[index : index + 2] for index in range(len(run) - 1))
    return latin | chinese
