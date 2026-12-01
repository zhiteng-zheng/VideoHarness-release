from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import shutil
import sys
import tempfile
import threading
from concurrent.futures import Future, ThreadPoolExecutor
from contextlib import AbstractContextManager, contextmanager
from dataclasses import replace
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterator, Mapping, Sequence
from urllib.parse import urlparse

from auto_video.multi_source.autonomous.pipeline import (
    AutonomousAgentProviders,
    AutonomousMultiSourceAgent,
    MaterialSupplementRequired,
    SourceMediaReplacementRequired,
    _exclude_near_duplicate_youtube_titles,
    _youtube_title_identity,
    append_autonomous_material_sources,
    create_autonomous_request,
    inspect_agent_run,
    _materialize_source as _materialize_analysis_source,
    next_material_acquisition_round as _next_material_acquisition_round,
    sync_autonomous_acquisition_sources,
)
from auto_video.multi_source.autonomous.io import (
    load_autonomous_artifact,
    write_autonomous_artifact,
)
from auto_video.multi_source.autonomous.providers import (
    AUTONOMOUS_PLANNER_RUNTIME_IDENTITY_VERSION,
    EdgeNeuralTTSConfig,
    EdgeNeuralTTSProvider,
    MINIMAX_NARRATION_DELIVERY_RUNTIME_IDENTITY_VERSION,
    MINIMAX_TTS_DEFAULT_ENDPOINT,
    MiniMaxTTSConfig,
    MiniMaxTTSProvider,
    OpenAICompatibleTTSConfig,
    OpenAICompatibleTTSProvider,
    StructuredAutonomousPlanningProvider,
    UnavailableProductionTTSProvider,
    WindowsSapiTTSConfig,
    WindowsSapiTTSProvider,
)
from auto_video.multi_source.autonomous.spoken_style import (
    SPOKEN_STYLE_POLICY_VERSION,
    audit_spoken_style,
    opening_editorial_scaffolding_families,
    spoken_style_issues,
    spoken_style_rows_from_script,
)
from auto_video.multi_source.editing.common import fingerprint, load_json, write_json_atomic
from auto_video.multi_source.autonomous.schema import (
    AgentRunManifest,
    AutonomousEditRequest,
    AutonomousSourceRequest,
)
from auto_video.multi_source.real_production.ingestion import RealSourceIngestor
from auto_video.multi_source.real_production.project_schema import (
    RealMultiSourceProjectSpec,
    RealSourceInput,
)
from auto_video.model_inference.model_failover import (
    ASTRA_SOL_FAILOVER_POLICY_VERSION,
    EDIT_RETRIEVAL_RETRY_POLICY_VERSION,
    DEFAULT_SOL_MAX_CONCURRENT_REQUESTS,
    MAX_SOL_MAX_CONCURRENT_REQUESTS,
    PersistentModelCircuitBreaker,
    SharedPhysicalRequestLimiter,
    create_failover_session,
    hf_to_hybrid_public_media_upgrade_allowed,
    public_media_to_inline_transport_allowed,
    legacy_relay_hybrid_backend_upgrade_allowed,
    sol_only_backend_identity,
)
from auto_video.model_inference import OpenAICompatibleStructuredBackend
from auto_video.model_inference.openai_compatible import OpenAICompatibleInferenceConfig
from auto_video.narration_authority.authority import (
    bind_v1_authoring_narration_units,
)
from auto_video.narration_lab.v1 import (
    FULL_CONTINUOUS_V1_MODE,
    LEGACY_MODE,
    NarrationAssuranceError,
    resolve_narration_authoring_mode,
)
from auto_video.pipeline.production_config import (
    EDITORIAL_MODEL_ROUTES_VERSION,
    load_production_backends,
)
from auto_video.shot_intelligence.render_tools import resolve_executable
from auto_video.shot_intelligence.render_tools import sha256_file
from auto_video.shot_intelligence.scene_detection import probe_video
from auto_video.web_search import (
    DeterministicYouTubeQueryPlanner,
    FallbackYouTubeQueryPlanner,
    LLMYouTubeCandidateSelector,
    LLMYouTubeQueryPlanner,
    YouTubeAcquisitionConfig,
    acquire_youtube_materials,
)
from auto_video.web_search.recovery import (
    completed_source_analysis_paths_after_failed_acquisition,
    is_in_progress_pre_request_acquisition,
    is_interrupted_source_analysis_resume,
    source_analysis_paths_after_failed_acquisition,
)
from auto_video.web_search.pipeline import (
    AssetReadyCandidateRejected,
    select_diverse_candidates,
)
from auto_video.web_search.playwright_backends import _asset_filename
from auto_video.web_search.schema import (
    DownloadedYouTubeAsset,
    YouTubeCandidate,
)
from auto_video.web_search.realtime_research import (
    DIRECTORY as REALTIME_RESEARCH_DIRECTORY,
    ResearchConfig,
    ROUTER_MODEL,
    load_research_context,
    prepare_realtime_research,
    research_retry_directory_safe,
)


COMMANDS = (
    "run",
    "analyze",
    "plan",
    "preflight-candidates",
    "synthesize",
    "edit",
    "render",
    "inspect",
    "resume",
    "search-youtube",
    "add-material",
)

RESUME_RUNTIME_PROFILE_SCHEMA_VERSION = "1.0.0"
RESUME_RUNTIME_PROFILE_NAME = "resume_runtime_profile.json"
MODEL_ROUTES_MARKER_NAME = "model_routes.json"
STREAMING_SOURCE_ANALYSIS_POLICY_VERSION = "download-ready-source-analysis-v1"
FROZEN_STREAMING_SOURCE_BUDGET_VERSION = "frozen-streaming-source-budget-v1"
SOURCE_ANALYSIS_WORKERS_ENV = "AUTO_VIDEO_SOURCE_ANALYSIS_WORKERS"
DEFAULT_SOURCE_ANALYSIS_WORKERS = 1
MAX_SOURCE_ANALYSIS_WORKERS = 12
FRAME_PREPARE_WORKERS_ENV = "AUTO_VIDEO_FRAME_PREPARE_WORKERS"
DEFAULT_FRAME_PREPARE_WORKERS = 4
MAX_FRAME_PREPARE_WORKERS = 12
DEFAULT_INITIAL_YOUTUBE_MIN_DOWNLOADS = 12
OFFICIAL_OPENAI_BASE_URL = "https://api.openai.com/v1"
DEFAULT_TAILSCALE_RELAY_MODEL = "gpt-5.6-sol"
DEFAULT_TAILSCALE_RELAY_FALLBACK_MODEL = "gpt-6-astra"
DEFAULT_TAILSCALE_RELAY_SECONDARY_FALLBACK_MODEL = ""
INFERENCE_PROVIDERS = ("auto", "cliproxy", "tailscale_relay", "openai")


def _source_analysis_workers_from_environment() -> int:
    raw = os.environ.get(SOURCE_ANALYSIS_WORKERS_ENV)
    if raw is None or not raw.strip():
        return DEFAULT_SOURCE_ANALYSIS_WORKERS
    try:
        workers = int(raw)
    except ValueError as exc:
        raise ValueError(
            f"{SOURCE_ANALYSIS_WORKERS_ENV} must be an integer between 1 and "
            f"{MAX_SOURCE_ANALYSIS_WORKERS}"
        ) from exc
    if not 1 <= workers <= MAX_SOURCE_ANALYSIS_WORKERS:
        raise ValueError(
            f"{SOURCE_ANALYSIS_WORKERS_ENV} must be between 1 and "
            f"{MAX_SOURCE_ANALYSIS_WORKERS}; got {workers}"
        )
    return workers


def _frame_prepare_workers_from_environment() -> int:
    raw = os.environ.get(FRAME_PREPARE_WORKERS_ENV)
    if raw is None or not raw.strip():
        return DEFAULT_FRAME_PREPARE_WORKERS
    try:
        workers = int(raw)
    except ValueError as exc:
        raise ValueError(
            f"{FRAME_PREPARE_WORKERS_ENV} must be an integer between 1 and "
            f"{MAX_FRAME_PREPARE_WORKERS}"
        ) from exc
    if not 1 <= workers <= MAX_FRAME_PREPARE_WORKERS:
        raise ValueError(
            f"{FRAME_PREPARE_WORKERS_ENV} must be between 1 and "
            f"{MAX_FRAME_PREPARE_WORKERS}; got {workers}"
        )
    return workers


_RESUME_FROZEN_ARGUMENTS = (
    "realtime_research",
    "realtime_search_provider",
    "realtime_search_api_key_env",
    "realtime_search_api_key_file",
    "ffmpeg",
    "ffprobe",
    "width",
    "height",
    "fps",
    "config_toml",
    "llm_section",
    "vlm_section",
    "asr_mode",
    "funasr_model_path",
    "faster_whisper_vendor_path",
    "faster_whisper_model_path",
    "faster_whisper_python_path",
    "tts_base_url",
    "tts_model",
    "tts_voice",
    "tts_api_key_env",
    "tts_backend",
    "edge_tts_voice",
    "edge_tts_rate",
    "edge_tts_pitch",
    "edge_tts_volume",
    "minimax_api_key_env",
    "minimax_api_key_file",
    "minimax_tts_speed",
    "minimax_tts_volume",
    "minimax_tts_pitch",
    "sapi_voice",
    "inference_provider",
    "openai_api_key_env",
    "openai_model",
    "openai_timeout_seconds",
    "cliproxy_config",
    "cliproxy_model",
    "cliproxy_vlm_model",
    "cliproxy_routing_model",
    "cliproxy_timeout_seconds",
    "cliproxy_retrieval_model",
    "sol_max_concurrent_requests",
    "narration_authoring_mode",
    "material_auto_download",
    "youtube_search",
    "youtube_download",
    "youtube_query",
    "youtube_query_planner",
    "youtube_candidate_selector",
    "youtube_max_queries",
    "youtube_max_results",
    "youtube_max_downloads",
    "youtube_initial_min_downloads",
    "youtube_min_duration",
    "youtube_max_duration",
    "youtube_max_height",
    "youtube_max_file_size_mb",
    "youtube_timeout_seconds",
    "youtube_max_transfer_seconds",
    "youtube_assets_dir",
    "youtube_browser_executable",
    "youtube_browser_visible",
)
_RESUME_PATH_ARGUMENTS = {
    "realtime_search_api_key_file",
    "ffmpeg",
    "ffprobe",
    "config_toml",
    "funasr_model_path",
    "faster_whisper_vendor_path",
    "faster_whisper_model_path",
    "faster_whisper_python_path",
    "cliproxy_config",
    "youtube_assets_dir",
    "youtube_browser_executable",
    "minimax_api_key_file",
}
_RESUME_BACKWARD_COMPATIBLE_ARGUMENTS = {
    "realtime_research",
    "realtime_search_provider",
    "realtime_search_api_key_env",
    "realtime_search_api_key_file",
    "inference_provider",
    "openai_api_key_env",
    "openai_model",
    "openai_timeout_seconds",
    "cliproxy_vlm_model",
    "cliproxy_routing_model",
    "sol_max_concurrent_requests",
    "narration_authoring_mode",
    "minimax_api_key_env",
    "minimax_api_key_file",
    "minimax_tts_speed",
    "minimax_tts_volume",
    "minimax_tts_pitch",
    "youtube_initial_min_downloads",
}
_RESUME_ONE_SHOT_AUTHORIZATION_ARGUMENTS = frozenset(
    {
        "material_auto_download",
        "youtube_download",
    }
)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Evidence-grounded autonomous multi-source editing Agent."
    )
    subparsers = parser.add_subparsers(dest="command", required=True)
    for name in COMMANDS:
        command = subparsers.add_parser(name)
        command.add_argument("--output-dir", type=Path, required=True)
        if name == "inspect":
            continue
        if name == "add-material":
            command.add_argument("--source", action="append", type=Path, default=[])
            continue
        command.add_argument("--ffmpeg", type=Path)
        command.add_argument("--ffprobe", type=Path)
        if name == "search-youtube":
            command.add_argument("--instruction", default="")
            _add_provider_arguments(command)
            _add_youtube_arguments(command, include_enable=False)
            continue
        command.add_argument("--width", type=int, default=1920)
        command.add_argument("--height", type=int, default=1080)
        command.add_argument("--fps", type=float, default=30.0)
        _add_provider_arguments(command)
        if name in {"run", "analyze"}:
            command.add_argument("--source", action="append", type=Path, default=[])
            command.add_argument(
                "--reuse-analysis-from",
                action="append",
                type=Path,
                default=[],
                help=(
                    "Seed exact source-id/media-hash analysis artifacts from a prior "
                    "audited run; provider fingerprints are revalidated before reuse."
                ),
            )
            command.add_argument(
                "--source-usage-policy",
                choices=("editorial_choice", "cover_all", "balanced"),
                default="editorial_choice",
                help=(
                    "editorial_choice lets the story select relevant sources; cover_all "
                    "requires every input; balanced also asks for even representation."
                ),
            )
            command.add_argument(
                "--required-source-id",
                action="append",
                default=None,
                metavar="SOURCE_ID",
                help=(
                    "Freeze an ordered required subset of the source inventory (for "
                    "example source_001); repeat for each source. Valid only with "
                    "cover_all or balanced. Omit to preserve the policy default."
                ),
            )
            command.add_argument("--instruction", default="")
            command.add_argument("--target-duration", type=float, default=75.0)
            command.add_argument("--language", default="en-US")
            command.add_argument("--style", default="evidence-grounded documentary")
            command.add_argument(
                "--narration-authoring-mode",
                choices=(LEGACY_MODE, FULL_CONTINUOUS_V1_MODE),
                default=None,
                help=(
                    "First-draft authoring only. New English and Chinese tasks default "
                    "to full_continuous_v1; historical runs preserve their frozen mode."
                ),
            )
            command.add_argument("--script", type=Path)
            command.add_argument("--beats", type=Path)
            command.add_argument("--routing-plan", type=Path)
            command.add_argument("--narration-audio", type=Path)
            command.add_argument(
                "--material-feedback-policy",
                choices=("locked_script", "adaptive"),
                default="adaptive",
                help=(
                    "adaptive is the default joint Sol script/footage loop; locked_script "
                    "is an explicit opt-out that preserves supplied wording."
                ),
            )
            command.add_argument(
                "--material-feedback-max-rounds",
                type=int,
                choices=(1, 2, 3, 4, 5),
                default=5,
            )
            command.add_argument(
                "--chapter-transition-cards",
                action="store_true",
                help=(
                    "Enable the detachable render-time Sol section-transition "
                    "title overlay feature."
                ),
            )
            command.add_argument(
                "--background-music",
                action="store_true",
                help=(
                    "Enable the detachable render-time Sol-directed YouTube "
                    "background-music feature. Audio-only acquisition is used."
                ),
            )
            command.add_argument(
                "--foley",
                action="store_true",
                help=(
                    "Enable the detachable render-time Sol-planned Foley "
                    "sound-effects module."
                ),
            )
            command.add_argument(
                "--slow-motion",
                action="store_true",
                help=(
                    "Enable the detachable render-time Sol-selected "
                    "slow-motion treatment for clear action shots."
                ),
            )
            command.add_argument(
                "--script-anchor",
                action="append",
                default=[],
                help="Claim that adaptive material feedback must preserve; repeat as needed.",
            )
            command.add_argument(
                "--material-auto-download",
                action="store_true",
                help=(
                    "Authorize adaptive feedback rounds to search and download only the "
                    "supplemental YouTube footage requested by the backend LLM."
                ),
            )
            _add_youtube_arguments(command, include_enable=True)
        elif name == "resume":
            command.add_argument(
                "--narration-authoring-mode",
                choices=(LEGACY_MODE, FULL_CONTINUOUS_V1_MODE),
                default=None,
            )
            command.add_argument("--material-auto-download", action="store_true")
            command.add_argument(
                "--material-feedback-max-rounds",
                type=int,
                choices=(1, 2, 3, 4, 5),
                default=5,
            )
            command.add_argument("--chapter-transition-cards", action="store_true")
            command.add_argument("--background-music", action="store_true")
            command.add_argument("--foley", action="store_true")
            command.add_argument("--slow-motion", action="store_true")
            _add_youtube_arguments(command, include_enable=True)
        elif name == "preflight-candidates":
            command.add_argument(
                "--candidates-per-beat",
                type=int,
                choices=range(1, 21),
                default=10,
                help=(
                    "Run one fixed-depth production retrieval/solver preflight "
                    "without TTS, rendering, material download, or auto-deepening."
                ),
            )
        if name == "render":
            command.add_argument("--allow-drawtext-fallback", action="store_true")
    return parser


def _apply_resume_runtime_profile(
    args: argparse.Namespace,
    *,
    output: Path,
    raw_argv: Sequence[str],
) -> None:
    """Restore the exact non-secret runtime contract before building providers."""

    path = output / RESUME_RUNTIME_PROFILE_NAME
    if not path.is_file():
        _apply_legacy_resume_identity_defaults(
            args,
            output=output,
            raw_argv=raw_argv,
        )
        return
    profile = _load_resume_runtime_profile(path)
    arguments = profile.get("arguments")
    if not isinstance(arguments, Mapping):
        raise ValueError("resume runtime profile has no arguments object")
    for name in _RESUME_FROZEN_ARGUMENTS:
        if name in _RESUME_ONE_SHOT_AUTHORIZATION_ARGUMENTS:
            # Download consent belongs to this invocation, not to the frozen
            # model/runtime identity.  argparse store_true provides the safe
            # false default when the user did not explicitly re-authorize it.
            setattr(
                args,
                name,
                bool(getattr(args, name, False))
                if _resume_argument_was_explicit(raw_argv, name)
                else False,
            )
            continue
        if name not in arguments:
            if name in _RESUME_BACKWARD_COMPATIBLE_ARGUMENTS:
                continue
            raise ValueError(f"resume runtime profile is missing {name}")
        stored = arguments[name]
        if _resume_argument_was_explicit(raw_argv, name):
            current = _serialize_resume_argument(name, getattr(args, name, None))
            if current != stored:
                raise ValueError(
                    f"resume argument --{name.replace('_', '-')} differs from the "
                    "frozen runtime profile"
                )
        setattr(args, name, _deserialize_resume_argument(name, stored))
    if "sol_max_concurrent_requests" not in arguments:
        if (
            _resume_argument_was_explicit(
                raw_argv, "sol_max_concurrent_requests"
            )
            and int(getattr(args, "sol_max_concurrent_requests", 4)) != 4
        ):
            raise ValueError(
                "legacy resume profile freezes --sol-max-concurrent-requests at 4"
            )
        args.sol_max_concurrent_requests = 4
    if "realtime_research" not in arguments:
        args.realtime_research = "off"  # Historical runs never acquire a new knowledge branch.
    if "inference_provider" not in arguments:
        args.inference_provider = (
            "cliproxy" if arguments.get("cliproxy_config") is not None else "auto"
        )
    if "cliproxy_vlm_model" not in arguments:
        # Profiles created before the split used the planning model for every
        # visual call. Preserve that identity on historical resumes.
        args.cliproxy_vlm_model = str(
            arguments.get("cliproxy_model") or args.cliproxy_model
        )
    if "cliproxy_routing_model" not in arguments:
        # Before routing and reranking were split, both used the optional
        # retrieval model (or the planning model when no override existed).
        args.cliproxy_routing_model = str(
            arguments.get("cliproxy_retrieval_model")
            or arguments.get("cliproxy_model")
            or args.cliproxy_model
        )
    if "narration_authoring_mode" not in arguments:
        args.narration_authoring_mode = LEGACY_MODE
    _validate_profile_config_files(profile)


def _apply_legacy_resume_identity_defaults(
    args: argparse.Namespace,
    *,
    output: Path,
    raw_argv: Sequence[str],
) -> None:
    """Safely infer reconstructable provider choices for pre-profile runs."""

    args.realtime_research = "off"

    if not _resume_argument_was_explicit(raw_argv, "narration_authoring_mode"):
        args.narration_authoring_mode = LEGACY_MODE

    manifest_path = output / "agent_run_manifest.json"
    if not manifest_path.is_file():
        return
    manifest = json.loads(manifest_path.read_text(encoding="utf-8-sig"))
    identity = manifest.get("provider_identity")
    if not isinstance(identity, Mapping):
        return
    production = identity.get("production_backends")
    production = production if isinstance(production, Mapping) else {}
    asr = production.get("asr")
    asr = asr if isinstance(asr, Mapping) else {}
    asr_class = str(asr.get("class") or "")
    if not _resume_argument_was_explicit(raw_argv, "asr_mode"):
        if asr_class.endswith(".LocalFasterWhisperBackend"):
            args.asr_mode = "faster-whisper"
        elif asr_class.endswith(".LocalFunASRBackend"):
            args.asr_mode = "funasr"
        elif asr_class:
            args.asr_mode = "remote"
    tts = identity.get("tts")
    tts = tts if isinstance(tts, Mapping) else {}
    tts_name = str(tts.get("name") or "")
    if not _resume_argument_was_explicit(raw_argv, "tts_backend"):
        if tts_name.startswith("edge-neural-"):
            args.tts_backend = "edge-neural"
        elif tts_name.startswith("minimax-"):
            args.tts_backend = "minimax"
        elif tts_name.startswith("windows-sapi-"):
            args.tts_backend = "sapi"


def _freeze_or_validate_resume_runtime_profile(
    args: argparse.Namespace,
    *,
    output: Path,
    ffmpeg: Path,
    ffprobe: Path,
    providers: AutonomousAgentProviders,
) -> None:
    path = output / RESUME_RUNTIME_PROFILE_NAME
    frozen_names = _RESUME_FROZEN_ARGUMENTS
    existing: dict[str, Any] | None = None
    if path.is_file():
        existing = _load_resume_runtime_profile(path)
        existing_arguments = existing.get("arguments")
        if not isinstance(existing_arguments, Mapping):
            raise ValueError("resume runtime profile has no arguments object")
        frozen_names = tuple(
            name for name in _RESUME_FROZEN_ARGUMENTS if name in existing_arguments
        )
    arguments = {
        name: (
            existing_arguments[name]
            if existing is not None
            and name in _RESUME_ONE_SHOT_AUTHORIZATION_ARGUMENTS
            else False
            if name in _RESUME_ONE_SHOT_AUTHORIZATION_ARGUMENTS
            else _serialize_resume_argument(
                name,
                ffmpeg
                if name == "ffmpeg"
                else ffprobe
                if name == "ffprobe"
                else getattr(args, name, None),
            )
        )
        for name in frozen_names
    }
    payload: dict[str, Any] = {
        "schema_version": RESUME_RUNTIME_PROFILE_SCHEMA_VERSION,
        "arguments": arguments,
        "provider_identity": _resume_runtime_provider_identity(providers),
        "config_files": _resume_config_file_hashes(arguments),
    }
    payload["fingerprint"] = fingerprint(payload)
    if existing is not None:
        if existing != payload:
            if _activate_public_media_transport_migration(
                existing,
                payload,
                output=output,
                profile_path=path,
            ):
                return
            if _activate_legacy_relay_hybrid_runtime_migration(
                existing,
                payload,
                output=output,
                profile_path=path,
            ):
                return
            if _activate_local_to_relay_transport_restoration(
                existing,
                payload,
                output=output,
                profile_path=path,
            ):
                return
            if _activate_relay_transport_endpoint_migration(
                existing,
                payload,
                output=output,
                profile_path=path,
            ):
                return
            if _activate_relay_terra_to_sol_migration(
                existing,
                payload,
                output=output,
                profile_path=path,
            ):
                return
            if _activate_failover_cooldown_migration(
                existing,
                payload,
                output=output,
                profile_path=path,
            ):
                return
            if _activate_four_attempt_retry_migration(
                existing,
                payload,
                output=output,
                profile_path=path,
            ):
                return
            if _activate_astra_planning_model_migration(
                existing,
                payload,
                output=output,
                profile_path=path,
            ):
                return
            if _activate_selected_tts_before_first_stage(
                existing,
                payload,
                output=output,
                profile_path=path,
            ):
                return
            write_json_atomic(
                output / "resume_runtime_profile_mismatch.json",
                {
                    "schema_version": "1.0.0",
                    "existing_fingerprint": existing.get("fingerprint"),
                    "candidate_fingerprint": payload.get("fingerprint"),
                    "changed_paths": _resume_profile_changed_paths(
                        existing, payload
                    ),
                    "secrets_recorded": False,
                },
            )
            raise ValueError(
                "resume runtime contract changed; refusing to overwrite the frozen "
                "profile or start with different providers"
            )
        return
    if args.command == "resume":
        _validate_legacy_resume_analysis_identity(output, providers)
    write_json_atomic(path, payload)


def _without_transport_endpoint(value: Any) -> Any:
    """Remove only physical endpoint fields for a transport-only comparison."""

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


def _activate_relay_transport_endpoint_migration(
    existing: Mapping[str, Any],
    activated: Mapping[str, Any],
    *,
    output: Path,
    profile_path: Path,
) -> bool:
    """Audit a model-identical Relay-to-local CLIProxy transport recovery.

    This migration changes no model, prompt policy, media provider, concurrency,
    or production option.  It is intentionally limited to a failed private
    Relay endpoint and a loopback CLIProxy endpoint using the already frozen
    CLIProxy configuration.
    """

    if any(
        existing.get(name) != activated.get(name)
        for name in ("schema_version", "arguments", "config_files")
    ):
        return False
    arguments = existing.get("arguments")
    if (
        not isinstance(arguments, Mapping)
        or arguments.get("inference_provider") != "tailscale_relay"
    ):
        return False
    previous_identity = existing.get("provider_identity")
    next_identity = activated.get("provider_identity")
    if not isinstance(previous_identity, Mapping) or not isinstance(
        next_identity, Mapping
    ):
        return False
    previous_urls = _identity_base_urls(previous_identity)
    next_urls = _identity_base_urls(next_identity)
    if not previous_urls or not next_urls:
        return False
    if not all(".ts.net" in url for url in previous_urls):
        return False
    if not all(
        url.startswith("http://127.0.0.1:") or url.startswith("http://localhost:")
        for url in next_urls
    ):
        return False
    if _without_transport_endpoint(previous_identity) != _without_transport_endpoint(
        next_identity
    ):
        return False
    manifest_path = output / "agent_run_manifest.json"
    if manifest_path.is_file():
        manifest = load_autonomous_artifact(manifest_path, AgentRunManifest)
        if manifest.status == "completed":
            return False
    backup_path = output / "resume_runtime_profile.before_transport_recovery.json"
    audit_path = output / "resume_runtime_profile_transport_recovery.json"
    if backup_path.exists() or audit_path.exists():
        raise ValueError("Relay transport recovery audit already exists")
    audit = {
        "schema_version": "1.0.0",
        "reason": "tailscale-relay-http-402-to-local-cliproxy-transport-recovery",
        "migrated_at": datetime.now(timezone.utc).isoformat(),
        "prior_profile_fingerprint": existing.get("fingerprint"),
        "activated_profile_fingerprint": activated.get("fingerprint"),
        "previous_base_urls": sorted(previous_urls),
        "activated_base_urls": sorted(next_urls),
        "models_and_policies_unchanged": True,
        "semantic_gate_relaxation": False,
        "secrets_recorded": False,
    }
    audit["fingerprint"] = fingerprint(audit)
    write_json_atomic(backup_path, dict(existing))
    write_json_atomic(audit_path, audit)
    write_json_atomic(profile_path, dict(activated))
    return True


def _activate_local_to_relay_transport_restoration(
    existing: Mapping[str, Any],
    activated: Mapping[str, Any],
    *,
    output: Path,
    profile_path: Path,
) -> bool:
    """Restore the exact Relay profile saved before a local transport recovery.

    This is deliberately narrower than a generic endpoint migration: the
    candidate profile must byte-for-byte match the audited pre-recovery
    profile.  Models, prompts, policies, media providers, and command options
    therefore cannot change while returning an unfinished run to Tailscale.
    """

    backup_path = output / "resume_runtime_profile.before_transport_recovery.json"
    recovery_path = output / "resume_runtime_profile_transport_recovery.json"
    restoration_path = output / "resume_runtime_profile_transport_restoration.json"
    if not backup_path.is_file() or not recovery_path.is_file():
        return False
    backup = load_json(backup_path)
    if not isinstance(backup, Mapping) or dict(activated) != dict(backup):
        return False
    previous_urls = _identity_base_urls(existing.get("provider_identity"))
    restored_urls = _identity_base_urls(activated.get("provider_identity"))
    if not previous_urls or not restored_urls:
        return False
    if not all(
        url.startswith("http://127.0.0.1:") or url.startswith("http://localhost:")
        for url in previous_urls
    ):
        return False
    if not all(".ts.net" in url for url in restored_urls):
        return False
    if _without_transport_endpoint(existing.get("provider_identity")) != (
        _without_transport_endpoint(activated.get("provider_identity"))
    ):
        return False
    manifest_path = output / "agent_run_manifest.json"
    if manifest_path.is_file():
        manifest = load_autonomous_artifact(manifest_path, AgentRunManifest)
        if manifest.status == "completed":
            return False
    if restoration_path.exists():
        prior = load_json(restoration_path)
        if prior.get("restored_profile_fingerprint") != activated.get("fingerprint"):
            raise ValueError("Relay transport restoration audit conflicts with candidate")
    else:
        audit = {
            "schema_version": "1.0.0",
            "reason": "user-required-tailscale-relay-restoration",
            "restored_at": datetime.now(timezone.utc).isoformat(),
            "local_profile_fingerprint": existing.get("fingerprint"),
            "restored_profile_fingerprint": activated.get("fingerprint"),
            "previous_base_urls": sorted(previous_urls),
            "restored_base_urls": sorted(restored_urls),
            "models_and_policies_unchanged": True,
            "semantic_gate_relaxation": False,
            "secrets_recorded": False,
        }
        audit["fingerprint"] = fingerprint(audit)
        write_json_atomic(restoration_path, audit)
    write_json_atomic(profile_path, dict(activated))
    return True


def _resume_profile_changed_paths(
    existing: Any,
    candidate: Any,
    *,
    prefix: str = "",
) -> list[str]:
    """Return only mismatch paths so resume diagnostics never persist secrets."""

    if isinstance(existing, Mapping) and isinstance(candidate, Mapping):
        paths: list[str] = []
        for key in sorted(set(existing) | set(candidate)):
            if key == "fingerprint" and not prefix:
                continue
            path = f"{prefix}.{key}" if prefix else str(key)
            if key not in existing or key not in candidate:
                paths.append(path)
            else:
                paths.extend(
                    _resume_profile_changed_paths(
                        existing[key], candidate[key], prefix=path
                    )
                )
        return paths
    if isinstance(existing, list) and isinstance(candidate, list):
        if len(existing) != len(candidate):
            return [prefix]
        paths = []
        for index, (left, right) in enumerate(zip(existing, candidate, strict=True)):
            paths.extend(
                _resume_profile_changed_paths(
                    left, right, prefix=f"{prefix}[{index}]"
                )
            )
        return paths
    return [] if existing == candidate else [prefix]


def _activate_public_media_transport_migration(
    existing: Mapping[str, Any],
    activated: Mapping[str, Any],
    *,
    output: Path,
    profile_path: Path,
) -> bool:
    """Audit a bounded public-media transport change on an unfinished run."""

    if any(
        existing.get(name) != activated.get(name)
        for name in ("schema_version", "arguments", "config_files")
    ):
        return False
    previous_identity = existing.get("provider_identity")
    next_identity = activated.get("provider_identity")
    if not isinstance(previous_identity, Mapping) or not isinstance(
        next_identity, Mapping
    ):
        return False
    if {
        key: value
        for key, value in previous_identity.items()
        if key != "production_backends"
    } != {
        key: value
        for key, value in next_identity.items()
        if key != "production_backends"
    }:
        return False
    previous_backends = previous_identity.get("production_backends")
    next_backends = next_identity.get("production_backends")
    if (
        not isinstance(previous_backends, Mapping)
        or not isinstance(next_backends, Mapping)
        or previous_backends.keys() != next_backends.keys()
    ):
        return False

    public_media_backends = {
        "broll_candidate_vlm",
        "semantic_candidate_vlm",
        "vlm",
    }
    changed: set[str] = set()
    for name, previous_backend in previous_backends.items():
        next_backend = next_backends[name]
        if previous_backend == next_backend:
            continue
        if (
            name not in public_media_backends
            or not isinstance(previous_backend, Mapping)
            or not isinstance(next_backend, Mapping)
            or not (hf_to_hybrid_public_media_upgrade_allowed(previous_backend, next_backend)
                    or (existing["arguments"].get("inference_provider") == "cliproxy"
                        and public_media_to_inline_transport_allowed(previous_backend, next_backend)))
        ):
            return False
        changed.add(str(name))
    if changed != public_media_backends:
        return False

    manifest_path = output / "agent_run_manifest.json"
    if manifest_path.is_file():
        manifest = load_autonomous_artifact(manifest_path, AgentRunManifest)
        if manifest.status == "completed":
            return False
    inline = all(public_media_to_inline_transport_allowed(previous_backends[name], next_backends[name]) for name in changed)
    migration_name = "inline_image_transport" if inline else "public_media_hybrid_migration"
    backup_path = output / f"resume_runtime_profile.before_{migration_name}.json"
    audit_path = output / f"resume_runtime_profile_{migration_name}.json"
    if backup_path.exists() or audit_path.exists():
        raise ValueError("public-media transport migration audit already exists")
    audit = {
        "schema_version": "1.0.0",
        "reason": "cliproxy-public-urls-to-inline-image-bytes" if inline else "hf-to-sha256-load-balanced-public-media-transport",
        "migrated_at": datetime.now(timezone.utc).isoformat(),
        "prior_profile_fingerprint": existing.get("fingerprint"),
        "activated_profile_fingerprint": activated.get("fingerprint"),
        "changed_backends": sorted(changed),
        "completed_source_analysis_reanalysis_required": not inline,
        "semantic_gate_relaxation": False,
        "secrets_recorded": False,
    }
    audit["fingerprint"] = fingerprint(audit)
    write_json_atomic(backup_path, dict(existing))
    write_json_atomic(audit_path, audit)
    write_json_atomic(profile_path, dict(activated))
    return True


_LEGACY_RELAY_RUNTIME_BACKENDS = frozenset(
    {
        "broll_candidate_ranker",
        "broll_candidate_vlm",
        "broll_need_generator",
        "critic",
        "editing_agent",
        "editing_planner",
        "narrative_planner",
        "semantic_candidate_ranker",
        "semantic_candidate_vlm",
        "vlm",
    }
)
_LEGACY_RELAY_RUNTIME_STABLE_BACKENDS = frozenset(
    {"asr", "mode", "user_instruction_sha256"}
)


def _activate_legacy_relay_hybrid_runtime_migration(
    existing: Mapping[str, Any],
    activated: Mapping[str, Any],
    *,
    output: Path,
    profile_path: Path,
) -> bool:
    """Audit the bounded HF/Terra-era to Sol/Astra/Hybrid migration.

    The interrupted runs covered by this migration predate several coordinated
    operational changes. Treating each delta as an independent migration cannot
    work because every narrow migrator compares against the final provider
    identity. This validator therefore recognizes the complete known transition
    in one transaction while keeping all non-route identities immutable.
    """

    if any(
        existing.get(name) != activated.get(name)
        for name in ("schema_version", "arguments", "config_files")
    ):
        return False
    arguments = existing.get("arguments")
    if (
        not isinstance(arguments, Mapping)
        or arguments.get("inference_provider") != "tailscale_relay"
    ):
        return False
    previous_identity = existing.get("provider_identity")
    next_identity = activated.get("provider_identity")
    if not isinstance(previous_identity, Mapping) or not isinstance(
        next_identity, Mapping
    ):
        return False
    if {
        key: value
        for key, value in previous_identity.items()
        if key != "production_backends"
    } != {
        key: value
        for key, value in next_identity.items()
        if key != "production_backends"
    }:
        return False
    previous_backends = previous_identity.get("production_backends")
    next_backends = next_identity.get("production_backends")
    if not isinstance(previous_backends, Mapping) or not isinstance(
        next_backends, Mapping
    ):
        return False
    expected_previous_names = (
        _LEGACY_RELAY_RUNTIME_BACKENDS | _LEGACY_RELAY_RUNTIME_STABLE_BACKENDS
    )
    if set(previous_backends) != expected_previous_names:
        return False
    added_router = "semantic_shot_router" in next_backends
    if frozenset(next_backends) not in {
        frozenset(expected_previous_names),
        frozenset(expected_previous_names | {"semantic_shot_router"}),
    }:
        return False
    if any(
        previous_backends.get(name) != next_backends.get(name)
        for name in _LEGACY_RELAY_RUNTIME_STABLE_BACKENDS
    ):
        return False
    for name in _LEGACY_RELAY_RUNTIME_BACKENDS:
        previous_backend = previous_backends.get(name)
        next_backend = next_backends.get(name)
        if not isinstance(previous_backend, Mapping) or not isinstance(
            next_backend, Mapping
        ):
            return False
        if not legacy_relay_hybrid_backend_upgrade_allowed(
            name, previous_backend, next_backend
        ):
            return False
    if added_router and next_backends.get("semantic_shot_router") != next_backends.get(
        "semantic_candidate_ranker"
    ):
        return False

    manifest_path = output / "agent_run_manifest.json"
    if manifest_path.is_file():
        manifest = load_autonomous_artifact(manifest_path, AgentRunManifest)
        if manifest.status == "completed":
            return False
    backup_path = (
        output / "resume_runtime_profile.before_legacy_relay_hybrid_migration.json"
    )
    audit_path = output / "resume_runtime_profile_legacy_relay_hybrid_migration.json"
    if backup_path.exists() or audit_path.exists():
        raise ValueError("legacy Relay Hybrid resume migration audit already exists")
    audit = {
        "schema_version": "1.0.0",
        "reason": "legacy-hf-terra-to-sol-astra-hybrid-runtime",
        "migrated_at": datetime.now(timezone.utc).isoformat(),
        "prior_profile_fingerprint": existing.get("fingerprint"),
        "activated_profile_fingerprint": activated.get("fingerprint"),
        "changed_backends": sorted(
            _LEGACY_RELAY_RUNTIME_BACKENDS
            | ({"semantic_shot_router"} if added_router else set())
        ),
        "previous_vlm_identity": previous_backends.get("vlm"),
        "activated_vlm_identity": next_backends.get("vlm"),
        "public_media_transition": {
            "previous_provider": "huggingface_dataset",
            "activated_provider": "sha256_load_balanced",
            "historical_hf_identity_preserved": True,
        },
        "completed_source_analysis_reuse_requires_original_provenance": True,
        "semantic_gate_relaxation": False,
        "secrets_recorded": False,
    }
    audit["fingerprint"] = fingerprint(audit)
    write_json_atomic(backup_path, dict(existing))
    write_json_atomic(audit_path, audit)
    write_json_atomic(profile_path, dict(activated))
    return True


def _activate_relay_terra_to_sol_migration(
    existing: Mapping[str, Any],
    activated: Mapping[str, Any],
    *,
    output: Path,
    profile_path: Path,
) -> bool:
    """Audit the user-requested Sol route without rewriting historical evidence."""

    if any(
        existing.get(name) != activated.get(name)
        for name in ("schema_version", "arguments", "config_files")
    ):
        return False
    arguments = existing.get("arguments")
    if not isinstance(arguments, Mapping) or arguments.get("inference_provider") != "tailscale_relay":
        return False
    previous_identity = existing.get("provider_identity")
    next_identity = activated.get("provider_identity")
    if not isinstance(previous_identity, Mapping) or not isinstance(next_identity, Mapping):
        return False
    previous_backends = previous_identity.get("production_backends")
    if not isinstance(previous_backends, Mapping):
        return False
    expected_backends = {
        name: sol_only_backend_identity(value) if isinstance(value, Mapping) else value
        for name, value in previous_backends.items()
    }
    if expected_backends == dict(previous_backends):
        return False
    expected_identity = {**previous_identity, "production_backends": expected_backends}
    if expected_identity != next_identity:
        return False
    manifest_path = output / "agent_run_manifest.json"
    if manifest_path.is_file():
        manifest = load_autonomous_artifact(manifest_path, AgentRunManifest)
        if manifest.status == "completed":
            return False
    backup_path = output / "resume_runtime_profile.before_terra_to_sol_migration.json"
    audit_path = output / "resume_runtime_profile_terra_to_sol_migration.json"
    if backup_path.exists() or audit_path.exists():
        raise ValueError("Terra-to-Sol resume migration audit already exists")
    audit = {
        "schema_version": "1.0.0",
        "reason": "user-requested-terra-to-sol-model-routes",
        "migrated_at": datetime.now(timezone.utc).isoformat(),
        "prior_profile_fingerprint": existing.get("fingerprint"),
        "activated_profile_fingerprint": activated.get("fingerprint"),
        "previous_vlm_identity": previous_backends.get("vlm"),
        "activated_vlm_identity": expected_backends.get("vlm"),
        "completed_source_analysis_reuse_requires_original_provenance": True,
        "semantic_gate_relaxation": False,
    }
    audit["fingerprint"] = fingerprint(audit)
    write_json_atomic(backup_path, dict(existing))
    write_json_atomic(audit_path, audit)
    write_json_atomic(profile_path, dict(activated))
    return True


def _activate_astra_planning_model_migration(
    existing: Mapping[str, Any],
    activated: Mapping[str, Any],
    *,
    output: Path,
    profile_path: Path,
) -> bool:
    """Audit the explicitly selected Astra planning route on an old run.

    Source-analysis providers and frozen command arguments must be identical.
    Planning artifacts carry their own provider fingerprint and are revalidated
    by the regular resume path; completed per-source analysis remains reusable.
    """

    if any(
        existing.get(name) != activated.get(name)
        for name in ("schema_version", "arguments", "config_files")
    ):
        return False
    previous_identity = existing.get("provider_identity")
    next_identity = activated.get("provider_identity")
    if not isinstance(previous_identity, Mapping) or not isinstance(
        next_identity, Mapping
    ):
        return False
    previous_planning = previous_identity.get("planning")
    next_planning = next_identity.get("planning")
    if not isinstance(previous_planning, Mapping) or not isinstance(
        next_planning, Mapping
    ):
        return False
    previous_model = str(previous_planning.get("model") or "")
    if (
        previous_model not in {"gpt-5.6-sol", "gpt-5.6-terra"}
        or next_planning.get("model") != "gpt-6-astra"
    ):
        return False
    expected_identity = dict(previous_identity)
    expected_identity["planning"] = {
        **dict(previous_planning),
        "model": "gpt-6-astra",
    }
    if expected_identity != next_identity:
        return False
    manifest_path = output / "agent_run_manifest.json"
    if manifest_path.is_file():
        manifest = load_autonomous_artifact(manifest_path, AgentRunManifest)
        if manifest.status == "completed":
            return False
    audit: dict[str, Any] = {
        "schema_version": "1.0.0",
        "reason": "autonomous-planning-model-to-astra",
        "migrated_at": datetime.now(timezone.utc).isoformat(),
        "prior_profile_fingerprint": existing.get("fingerprint"),
        "activated_profile_fingerprint": activated.get("fingerprint"),
        "previous_model": previous_model,
        "activated_model": "gpt-6-astra",
        "source_analysis_provider_changed": False,
        "planning_artifact_revalidation_required": True,
    }
    audit["fingerprint"] = fingerprint(audit)
    write_json_atomic(
        output / "resume_runtime_profile_planning_astra_migration.json",
        audit,
    )
    write_json_atomic(profile_path, dict(activated))
    return True


def _activate_failover_cooldown_migration(
    existing: Mapping[str, Any],
    activated: Mapping[str, Any],
    *,
    output: Path,
    profile_path: Path,
) -> bool:
    """Audit an execution-only failover cooldown change on resume.

    This is deliberately narrower than a general provider/config migration:
    every frozen argument, config-file hash, model, endpoint and credential
    identity must remain byte-equivalent after removing only the circuit's
    ``cooldown_seconds`` field.
    """

    for name in ("schema_version", "arguments", "config_files"):
        if existing.get(name) != activated.get(name):
            return False
    previous_identity = existing.get("provider_identity")
    next_identity = activated.get("provider_identity")
    if not isinstance(previous_identity, Mapping) or not isinstance(
        next_identity, Mapping
    ):
        return False
    if previous_identity == next_identity:
        return False
    if _without_failover_cooldown(previous_identity) != _without_failover_cooldown(
        next_identity
    ):
        return False
    previous_values = _failover_cooldown_values(previous_identity)
    next_values = _failover_cooldown_values(next_identity)
    if not previous_values or previous_values.keys() != next_values.keys():
        return False
    if any(previous_values[key] == next_values[key] for key in previous_values):
        return False

    audit: dict[str, Any] = {
        "schema_version": "1.0.0",
        "reason": "execution-only-model-failover-cooldown-change",
        "migrated_at": datetime.now(timezone.utc).isoformat(),
        "prior_profile_fingerprint": existing.get("fingerprint"),
        "activated_profile_fingerprint": activated.get("fingerprint"),
        "cooldown_changes": [
            {
                "path": path,
                "previous_seconds": previous_values[path],
                "next_seconds": next_values[path],
            }
            for path in sorted(previous_values)
        ],
        "completed_analysis_recompute_required": False,
        "semantic_gate_relaxation": False,
    }
    audit["fingerprint"] = fingerprint(audit)
    write_json_atomic(
        output / "resume_runtime_profile_failover_cooldown_migration.json",
        audit,
    )
    write_json_atomic(profile_path, dict(activated))
    return True


def _activate_four_attempt_retry_migration(
    existing: Mapping[str, Any],
    activated: Mapping[str, Any],
    *,
    output: Path,
    profile_path: Path,
) -> bool:
    """Accept only the Sol/Astra retry-policy change on an unfinished run."""

    if any(
        existing.get(name) != activated.get(name)
        for name in ("schema_version", "arguments", "config_files")
    ):
        return False
    previous = existing.get("provider_identity")
    current = activated.get("provider_identity")
    if not isinstance(previous, Mapping) or not isinstance(current, Mapping):
        return False
    previous_backends = previous.get("production_backends")
    current_backends = current.get("production_backends")
    if not isinstance(previous_backends, Mapping) or not isinstance(current_backends, Mapping):
        return False
    if {key: value for key, value in previous.items() if key != "production_backends"} != {
        key: value for key, value in current.items() if key != "production_backends"
    }:
        return False
    if previous_backends.keys() != current_backends.keys():
        return False
    changed: list[str] = []
    for name, old_backend in previous_backends.items():
        new_backend = current_backends[name]
        if old_backend == new_backend:
            continue
        if not isinstance(old_backend, Mapping) or not isinstance(new_backend, Mapping):
            return False
        old_route = old_backend.get("fallback")
        new_route = new_backend.get("fallback")
        if not isinstance(old_route, Mapping) or not isinstance(new_route, Mapping):
            return False
        models = {old_route.get("primary_model"), old_route.get("fallback_model")}
        if models != {"gpt-5.6-sol", "gpt-6-astra"}:
            return False
        if old_route.get("model_four_attempts") or new_route.get("model_four_attempts") is not True:
            return False
        if tuple(new_route.get("primary_retry_delays_seconds") or ()) != (5.0,):
            return False
        if tuple(new_route.get("fallback_retry_delays_seconds") or ()) != (5.0,):
            return False
        route_policy_keys = {
            "policy_version", "model_four_attempts",
            "primary_retry_delays_seconds", "fallback_retry_delays_seconds",
        }
        if {
            key: value for key, value in old_route.items() if key not in route_policy_keys
        } != {
            key: value for key, value in new_route.items() if key not in route_policy_keys
        }:
            return False
        backend_policy_keys = {"fallback", "semantic_retrieval_retry_policy"}
        if {
            key: value for key, value in old_backend.items() if key not in backend_policy_keys
        } != {
            key: value for key, value in new_backend.items() if key not in backend_policy_keys
        }:
            return False
        if old_backend.get("semantic_retrieval_retry_policy") not in {
            None, EDIT_RETRIEVAL_RETRY_POLICY_VERSION
        } or new_backend.get("semantic_retrieval_retry_policy") not in {
            None, EDIT_RETRIEVAL_RETRY_POLICY_VERSION
        }:
            return False
        changed.append(str(name))
    if not changed:
        return False
    manifest_path = output / "agent_run_manifest.json"
    if manifest_path.is_file():
        manifest = load_autonomous_artifact(manifest_path, AgentRunManifest)
        if manifest.status == "completed":
            return False
    backup_path = output / "resume_runtime_profile.before_four_attempt_retry_migration.json"
    audit_path = output / "resume_runtime_profile_four_attempt_retry_migration.json"
    if backup_path.exists() or audit_path.exists():
        raise ValueError("four-attempt retry migration audit already exists")
    audit = {
        "schema_version": "1.0.0",
        "reason": "sol-astra-two-attempts-per-model",
        "migrated_at": datetime.now(timezone.utc).isoformat(),
        "prior_profile_fingerprint": existing.get("fingerprint"),
        "activated_profile_fingerprint": activated.get("fingerprint"),
        "changed_backends": changed,
        "completed_analysis_reuse_requires_original_provenance": True,
    }
    audit["fingerprint"] = fingerprint(audit)
    write_json_atomic(backup_path, dict(existing))
    write_json_atomic(audit_path, audit)
    write_json_atomic(profile_path, dict(activated))
    return True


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


def _failover_cooldown_values(
    value: Any,
    *,
    prefix: str = "provider_identity",
) -> dict[str, float]:
    values: dict[str, float] = {}
    if isinstance(value, Mapping):
        if {
            "policy_version",
            "primary_model",
            "fallback_model",
            "cooldown_seconds",
        }.issubset(value):
            try:
                values[prefix + ".cooldown_seconds"] = float(
                    value["cooldown_seconds"]
                )
            except (TypeError, ValueError):
                return {}
        for key, item in value.items():
            values.update(
                _failover_cooldown_values(
                    item,
                    prefix=f"{prefix}.{key}",
                )
            )
    elif isinstance(value, list):
        for index, item in enumerate(value):
            values.update(
                _failover_cooldown_values(
                    item,
                    prefix=f"{prefix}[{index}]",
                )
            )
    return values


def _resume_runtime_provider_identity(
    providers: AutonomousAgentProviders,
) -> dict[str, Any]:
    """Project provider identity onto the physical frozen resume contract.

    Planner prompt and validator policy versions belong to planning/cache
    fingerprints, where upgrades must invalidate reuse.  They must not make an
    otherwise identical model, endpoint, TTS, ASR, or VLM runtime impossible to
    resume.  The legacy v29 value is the established runtime identity epoch for
    this physical provider contract.
    """

    return _resume_runtime_identity_projection(providers.identity())


def _resume_runtime_identity_projection(
    identity: Mapping[str, Any],
) -> dict[str, Any]:
    """Normalize policy-local versions for physical runtime comparison."""

    projected = dict(identity)
    production = projected.get("production_backends")
    if isinstance(production, Mapping):
        production_identity = dict(production)
        vlm = production_identity.get("vlm")
        if isinstance(vlm, Mapping):
            vlm_identity = dict(vlm)
            # The analysis prompt hash belongs to each source-analysis cache
            # fingerprint.  It must force VLM recomputation, but it does not
            # represent a different physical provider for resume purposes.
            vlm_identity.pop("analysis_prompt_sha256", None)
            production_identity["vlm"] = vlm_identity
        projected["production_backends"] = production_identity
    planning = projected.get("planning")
    if isinstance(planning, Mapping):
        planning_identity = dict(planning)
        planning_identity["version"] = AUTONOMOUS_PLANNER_RUNTIME_IDENTITY_VERSION
        projected["planning"] = planning_identity
    tts = projected.get("tts")
    if (
        isinstance(tts, Mapping)
        and str(tts.get("name") or "") == "minimax-unified-tts"
        and "delivery_direction_policy" in tts
    ):
        tts_identity = dict(tts)
        # The direction policy is already part of narration synthesis/cache
        # identity.  It must invalidate and regenerate narration, but it does
        # not change the physical MiniMax endpoint, model, or credentials.
        tts_identity["delivery_direction_policy"] = (
            MINIMAX_NARRATION_DELIVERY_RUNTIME_IDENTITY_VERSION
        )
        projected["tts"] = tts_identity
    return projected


def _activate_selected_tts_before_first_stage(
    existing: Mapping[str, Any],
    activated: Mapping[str, Any],
    *,
    output: Path,
    profile_path: Path,
) -> bool:
    """Recover the selected production TTS before any pipeline stage ran.

    This covers a MiniMax credential becoming available and a transient Windows
    SAPI discovery failure for ``auto``/``sapi``.  The original run must have
    stopped at ``initialized`` with zero completed stages.  Every frozen argument,
    config hash, and non-TTS provider identity remains immutable.  This is not a
    general provider-change escape hatch.
    """

    for name in ("schema_version", "arguments", "config_files"):
        if existing.get(name) != activated.get(name):
            return False
    arguments = existing.get("arguments")
    if not isinstance(arguments, Mapping):
        return False
    selected_backend = arguments.get("tts_backend")
    if selected_backend not in {"auto", "sapi", "minimax"}:
        return False
    prior_identity = existing.get("provider_identity")
    next_identity = activated.get("provider_identity")
    if not isinstance(prior_identity, Mapping) or not isinstance(next_identity, Mapping):
        return False
    prior_tts = prior_identity.get("tts")
    next_tts = next_identity.get("tts")
    if not isinstance(prior_tts, Mapping) or not isinstance(next_tts, Mapping):
        return False
    prior_tts_name = str(prior_tts.get("name") or "")
    next_tts_name = str(next_tts.get("name") or "")
    initial_activation = (
        prior_tts_name == "unavailable-production-tts"
        and prior_tts.get("credential_present") is False
        and next_tts.get("credential_present") is True
        and (
        selected_backend == "minimax" and next_tts_name.startswith("minimax-")
        or (
            selected_backend in {"auto", "sapi"}
            and next_tts_name == "windows-sapi-unified-tts"
        )
        or (
            selected_backend == "auto"
            and next_tts_name == "edge-neural-unified-tts"
        )
        )
    )
    auto_fallback = (
        selected_backend == "auto"
        and prior_tts_name == "windows-sapi-unified-tts"
        and prior_tts.get("credential_present") is True
        and next_tts_name == "edge-neural-unified-tts"
        and next_tts.get("credential_present") is True
    )
    if not (initial_activation or auto_fallback):
        return False
    if (
        {key: value for key, value in prior_identity.items() if key != "tts"}
        != {key: value for key, value in next_identity.items() if key != "tts"}
    ):
        return False

    manifest_path = output / "agent_run_manifest.json"
    if not manifest_path.is_file():
        return False
    manifest = load_autonomous_artifact(manifest_path, AgentRunManifest)
    manifest_ready = (
        manifest.status != "blocked"
        or manifest.current_stage != "initialized"
        or manifest.stages
    )
    if manifest_ready:
        return False

    manifest_identity = _resume_runtime_identity_projection(manifest.provider_identity)
    if initial_activation and manifest_identity != dict(prior_identity):
        return False
    prior_activation_path = output / "resume_runtime_profile_activation.json"
    if auto_fallback:
        if not prior_activation_path.is_file():
            return False
        prior_activation = load_json(prior_activation_path)
        if (
            prior_activation.get("reason")
            != "selected-windows-sapi-activated-before-first-stage"
            or prior_activation.get("activated_profile_fingerprint")
            != existing.get("fingerprint")
            or prior_activation.get("blocked_manifest_fingerprint")
            != manifest.fingerprint
            or prior_activation.get("activated_tts_identity") != dict(prior_tts)
            or prior_activation.get("prior_tts_identity")
            != dict(manifest_identity.get("tts") or {})
            or {
                key: value for key, value in manifest_identity.items() if key != "tts"
            }
            != {key: value for key, value in prior_identity.items() if key != "tts"}
        ):
            return False

    if selected_backend == "minimax" and "MINIMAX_API_KEY" not in str(
        manifest.error or ""
    ):
        return False

    activation = {
        "schema_version": "1.0.0",
        "reason": (
            "selected-minimax-credential-activated-before-first-stage"
            if selected_backend == "minimax"
            else "auto-windows-sapi-to-edge-neural-fallback-before-first-stage"
            if auto_fallback
            else "selected-windows-sapi-activated-before-first-stage"
            if next_tts_name == "windows-sapi-unified-tts"
            else "selected-edge-neural-activated-before-first-stage"
        ),
        "blocked_manifest_fingerprint": manifest.fingerprint,
        "prior_profile_fingerprint": existing.get("fingerprint"),
        "activated_profile_fingerprint": activated.get("fingerprint"),
        "prior_tts_identity": dict(prior_tts),
        "activated_tts_identity": dict(next_tts),
        "completed_stage_count": 0,
        "gate_relaxation": False,
    }
    activation["fingerprint"] = fingerprint(activation)
    audit_path = output / (
        "resume_runtime_profile_tts_fallback.json"
        if auto_fallback
        else "resume_runtime_profile_activation.json"
    )
    if audit_path.is_file():
        if load_json(audit_path) != activation:
            raise ValueError("resume TTS credential activation audit changed")
    else:
        write_json_atomic(audit_path, activation)
    write_json_atomic(profile_path, dict(activated))
    return True


def _validate_legacy_resume_analysis_identity(
    output: Path, providers: AutonomousAgentProviders
) -> None:
    expected: dict[str, Mapping[str, Any]] = {}
    sources_root = output / "sources"
    if sources_root.is_dir():
        for state_path in sorted(sources_root.glob("source_*/stage_state.json")):
            state = json.loads(state_path.read_text(encoding="utf-8-sig"))
            identity = state.get("production_backend_identity")
            if not isinstance(identity, Mapping):
                continue
            for name in ("asr", "vlm"):
                value = identity.get(name)
                if not isinstance(value, Mapping):
                    continue
                prior = expected.get(name)
                if prior is not None and dict(prior) != dict(value):
                    raise ValueError(
                        f"legacy resume has inconsistent completed {name} identities"
                    )
                expected[name] = value
    actual = providers.identity().get("production_backends")
    actual = actual if isinstance(actual, Mapping) else {}
    for name, value in expected.items():
        current = actual.get(name)
        if not isinstance(current, Mapping) or dict(current) != dict(value):
            raise ValueError(
                f"legacy resume {name} provider differs from completed source "
                "checkpoints; explicit original configuration is required"
            )


def _load_resume_runtime_profile(path: Path) -> dict[str, Any]:
    payload = json.loads(path.read_text(encoding="utf-8-sig"))
    if not isinstance(payload, dict):
        raise ValueError("resume runtime profile must be an object")
    if payload.get("schema_version") != RESUME_RUNTIME_PROFILE_SCHEMA_VERSION:
        raise ValueError("unsupported resume runtime profile schema")
    declared = payload.get("fingerprint")
    identity = {key: value for key, value in payload.items() if key != "fingerprint"}
    if not isinstance(declared, str) or declared != fingerprint(identity):
        raise ValueError("resume runtime profile fingerprint mismatch")
    return payload


def _resume_argument_was_explicit(raw_argv: Sequence[str], name: str) -> bool:
    flag = "--" + name.replace("_", "-")
    return any(value == flag or value.startswith(flag + "=") for value in raw_argv)


def _serialize_resume_argument(name: str, value: Any) -> Any:
    if value is None:
        return None
    if name in _RESUME_PATH_ARGUMENTS:
        return str(Path(value).expanduser().resolve())
    if isinstance(value, Path):
        return str(value.expanduser().resolve())
    if isinstance(value, (list, tuple)):
        return [str(item) for item in value]
    if isinstance(value, (str, int, float, bool)):
        return value
    raise TypeError(f"resume argument {name} has unsupported type {type(value).__name__}")


def _deserialize_resume_argument(name: str, value: Any) -> Any:
    if value is None:
        return None
    if name in _RESUME_PATH_ARGUMENTS:
        return Path(str(value))
    if name == "youtube_query":
        if not isinstance(value, list):
            raise ValueError("resume runtime youtube_query must be a list")
        return [str(item) for item in value]
    return value


def _resume_config_file_hashes(arguments: Mapping[str, Any]) -> dict[str, str]:
    rows: dict[str, str] = {}
    for name in ("config_toml", "cliproxy_config"):
        value = arguments.get(name)
        if value is None:
            continue
        path = Path(str(value))
        if not path.is_file():
            raise FileNotFoundError(f"resume runtime config does not exist: {path}")
        rows[name] = sha256_file(path)
    return rows


def _validate_profile_config_files(profile: Mapping[str, Any]) -> None:
    arguments = profile.get("arguments")
    declared = profile.get("config_files")
    if not isinstance(arguments, Mapping) or not isinstance(declared, Mapping):
        raise ValueError("resume runtime profile has invalid config-file audit")
    current = _resume_config_file_hashes(arguments)
    if current != dict(declared):
        raise ValueError(
            "resume runtime config file changed since the original run"
        )


def main(argv: list[str] | None = None) -> int:
    _configure_utf8_stdio()
    raw_argv = list(sys.argv[1:] if argv is None else argv)
    args = build_parser().parse_args(raw_argv)
    output = args.output_dir.expanduser().resolve()
    if args.command == "resume":
        _apply_resume_runtime_profile(args, output=output, raw_argv=raw_argv)
    if args.command == "inspect":
        result = inspect_agent_run(output)
        print(json.dumps(result, ensure_ascii=False, indent=2))
        return 0 if result["status"] == "completed" else 4
    with _exclusive_output_run_lock(output):
        return _run_mutating_command(args, output)


def _configure_utf8_stdio() -> None:
    """Keep valid UTF-8 audit JSON printable on legacy Windows consoles."""

    for stream in (sys.stdout, sys.stderr):
        reconfigure = getattr(stream, "reconfigure", None)
        if not callable(reconfigure):
            continue
        try:
            reconfigure(encoding="utf-8", errors="backslashreplace")
        except (AttributeError, OSError, ValueError):
            # Test doubles and already-detached streams may not be configurable;
            # JSON artifacts remain the source of truth in that case.
            continue


def _shared_structured_request_limiter(
    args: argparse.Namespace,
) -> SharedPhysicalRequestLimiter:
    """Return the single physical-attempt limiter owned by this CLI invocation."""

    current = getattr(args, "_shared_structured_request_limiter", None)
    if current is not None:
        return current
    capacity = int(
        getattr(
            args,
            "sol_max_concurrent_requests",
            DEFAULT_SOL_MAX_CONCURRENT_REQUESTS,
        )
    )
    relay_url = str(os.environ.get("TAILSCALE_RELAY_BASE_URL") or "").strip()
    relay_host = (urlparse(relay_url).hostname or "").casefold()
    cliproxy_override = False
    if _resolved_inference_provider(args) == "cliproxy":
        config_path = Path(args.cliproxy_config).expanduser().resolve()
        control_path = Path(os.environ.get(
            "AUTO_VIDEO_CLIPROXY_CONCURRENCY_FILE",
            str(config_path.parent.parent / "runtime" / "cliproxy" / "client_limits.json"),
        ))
        if control_path.is_file():
            control = json.loads(control_path.read_text(encoding="utf-8"))
            if (not isinstance(control, dict)
                    or set(control) != {"schema_version", "per_pipeline_max_concurrent_requests"}
                    or control["schema_version"] != "1.0.0"
                    or isinstance(control["per_pipeline_max_concurrent_requests"], bool)
                    or not isinstance(control["per_pipeline_max_concurrent_requests"], int)
                    or not 1 <= control["per_pipeline_max_concurrent_requests"] <= MAX_SOL_MAX_CONCURRENT_REQUESTS):
                raise ValueError("invalid CLIProxy execution concurrency control")
            capacity = control["per_pipeline_max_concurrent_requests"]
            cliproxy_override = True
    if not cliproxy_override and relay_host in {"127.0.0.1", "localhost", "::1"}:
        # The persistent local CLIProxy is stable at four concurrent physical
        # requests; higher bursts are rejected upstream with HTTP 502.
        capacity = min(capacity, 4)
    current = SharedPhysicalRequestLimiter(capacity)
    setattr(args, "_shared_structured_request_limiter", current)
    return current


RENDER_FEATURES_VERSION = "1.3.0"
RENDER_FEATURES_PATH = "render_features.json"


def _load_or_create_render_features(
    args: argparse.Namespace,
    output: Path,
) -> dict[str, Any]:
    """Persist optional presentation adapters outside the editorial request.

    This intentionally does not alter request, narration, Plan, beat, routing,
    or Timeline fingerprints. A UI resume may recreate the sidecar when a new
    run stopped after request creation but before the Agent was constructed.
    """

    path = output / RENDER_FEATURES_PATH
    requested = bool(getattr(args, "chapter_transition_cards", False))
    requested_music = bool(getattr(args, "background_music", False))
    requested_foley = bool(getattr(args, "foley", False))
    requested_slow_motion = bool(getattr(args, "slow_motion", False))
    if path.is_file():
        payload = load_json(path)
        current_fields = {
            "schema_version",
            "chapter_transition_cards",
            "background_music",
            "foley",
            "slow_motion",
            "fingerprint",
        }
        foley_fields = {
            "schema_version",
            "chapter_transition_cards",
            "background_music",
            "foley",
            "fingerprint",
        }
        music_fields = {
            "schema_version",
            "chapter_transition_cards",
            "background_music",
            "fingerprint",
        }
        legacy_fields = {
            "schema_version",
            "chapter_transition_cards",
            "fingerprint",
        }
        if not isinstance(payload, Mapping) or frozenset(payload) not in {
            frozenset(current_fields),
            frozenset(foley_fields),
            frozenset(music_fields),
            frozenset(legacy_fields),
        }:
            raise ValueError("render feature sidecar fields mismatch")
        if payload.get("schema_version") not in {
            "1.0.0", "1.1.0", "1.2.0", RENDER_FEATURES_VERSION
        }:
            raise ValueError("unsupported render feature sidecar version")
        if (
            frozenset(payload) == frozenset(legacy_fields)
            and payload.get("schema_version") != "1.0.0"
        ):
            raise ValueError("legacy render feature sidecar version mismatch")
        if (
            frozenset(payload) == frozenset(music_fields)
            and payload.get("schema_version") != "1.1.0"
        ):
            raise ValueError("background-music render feature sidecar version mismatch")
        if (
            frozenset(payload) == frozenset(foley_fields)
            and payload.get("schema_version") != "1.2.0"
        ):
            raise ValueError("Foley render feature sidecar version mismatch")
        if (
            frozenset(payload) == frozenset(current_fields)
            and payload.get("schema_version") != RENDER_FEATURES_VERSION
        ):
            raise ValueError("current render feature sidecar version mismatch")
        if not isinstance(payload.get("chapter_transition_cards"), bool):
            raise ValueError("chapter transition render feature must be boolean")
        if "background_music" in payload and not isinstance(
            payload.get("background_music"), bool
        ):
            raise ValueError("background music render feature must be boolean")
        if "foley" in payload and not isinstance(payload.get("foley"), bool):
            raise ValueError("Foley render feature must be boolean")
        if "slow_motion" in payload and not isinstance(
            payload.get("slow_motion"), bool
        ):
            raise ValueError("slow-motion render feature must be boolean")
        declared = payload.get("fingerprint")
        actual = fingerprint(
            {key: value for key, value in payload.items() if key != "fingerprint"}
        )
        if declared != actual:
            raise ValueError("render feature sidecar fingerprint mismatch")
        if requested and payload["chapter_transition_cards"] is not True:
            raise ValueError(
                "resume cannot change the frozen chapter-transition feature"
            )
        if requested_music and payload.get("background_music") is not True:
            raise ValueError("resume cannot change the frozen background-music feature")
        if requested_foley and payload.get("foley") is not True:
            raise ValueError("resume cannot change the frozen Foley feature")
        if requested_slow_motion and payload.get("slow_motion") is not True:
            raise ValueError("resume cannot change the frozen slow-motion feature")
        result = {
            "schema_version": RENDER_FEATURES_VERSION,
            "chapter_transition_cards": bool(payload["chapter_transition_cards"]),
            "background_music": bool(payload.get("background_music", False)),
            "foley": bool(payload.get("foley", False)),
            "slow_motion": bool(payload.get("slow_motion", False)),
        }
        result["fingerprint"] = fingerprint(result)
        if result != payload:
            write_json_atomic(path, result)
    else:
        enabled = requested if args.command in {"run", "analyze", "resume"} else False
        music_enabled = (
            requested_music if args.command in {"run", "analyze", "resume"} else False
        )
        foley_enabled = (
            requested_foley if args.command in {"run", "analyze", "resume"} else False
        )
        slow_motion_enabled = (
            requested_slow_motion
            if args.command in {"run", "analyze", "resume"}
            else False
        )
        result = {
            "schema_version": RENDER_FEATURES_VERSION,
            "chapter_transition_cards": enabled,
            "background_music": music_enabled,
            "foley": foley_enabled,
            "slow_motion": slow_motion_enabled,
        }
        result["fingerprint"] = fingerprint(result)
        if (
            args.command in {"run", "analyze"}
            or requested
            or requested_music
            or requested_foley
            or requested_slow_motion
        ):
            write_json_atomic(path, result)
    setattr(
        args,
        "chapter_transition_cards",
        bool(result["chapter_transition_cards"]),
    )
    setattr(args, "background_music", bool(result["background_music"]))
    setattr(args, "foley", bool(result["foley"]))
    setattr(args, "slow_motion", bool(result["slow_motion"]))
    return result


def _background_music_acquisition_config(
    args: argparse.Namespace,
) -> YouTubeAcquisitionConfig:
    return YouTubeAcquisitionConfig(
        max_results_per_query=int(getattr(args, "youtube_max_results", 8)),
        max_downloads=1,
        min_duration_seconds=30.0,
        max_duration_seconds=max(
            600.0, float(getattr(args, "youtube_max_duration", 3600.0))
        ),
        max_height=360,
        max_file_size_bytes=min(
            160 * 1024 * 1024,
            int(getattr(args, "youtube_max_file_size_mb", 800)) * 1024 * 1024,
        ),
        search_page_timeout_seconds=min(
            60.0, float(getattr(args, "youtube_timeout_seconds", 600.0))
        ),
        timeout_seconds=float(getattr(args, "youtube_timeout_seconds", 600.0)),
        max_transfer_seconds=float(
            getattr(args, "youtube_max_transfer_seconds", 1800.0)
        ),
        # The BGM queries are alternative descriptions for one required track.
        # Keep one quick retry for an intermittent search-page miss; successful
        # sibling queries already provide a usable candidate pool and render
        # must not inherit the full footage-search backoff schedule.
        search_retry_delays_seconds=(10.0,),
        headless=not bool(getattr(args, "youtube_browser_visible", False)),
        browser_executable=getattr(args, "youtube_browser_executable", None),
    )


def _run_mutating_command(args: argparse.Namespace, output: Path) -> int:
    _bind_youtube_assets_dir(args, output)
    request_limiter = _shared_structured_request_limiter(args)
    # An interrupted or failed download-overlap analysis may have valid source
    # checkpoints before request.json was created. Capture this state before
    # _load_or_create_request writes the request; the regular run path must
    # validate and reuse those checkpoints instead of treating them as fresh.
    pre_request_analysis_resume = args.command == "run" and (
        _is_pre_request_analysis_resume(output)
        or _is_interrupted_pre_request_analysis_resume(output)
        or is_in_progress_pre_request_acquisition(output)
        or bool(source_analysis_paths_after_failed_acquisition(output))
        or bool(completed_source_analysis_paths_after_failed_acquisition(output))
    )
    if args.command == "search-youtube":
        result = _run_youtube_acquisition_command(args, output)
        print(json.dumps(result, ensure_ascii=False, indent=2))
        return 0
    if args.command == "add-material":
        result = append_autonomous_material_sources(output, args.source)
        print(json.dumps(result, ensure_ascii=False, indent=2))
        return 0
    _initialize_model_routes(args, output)
    if args.command in {"run", "resume", "analyze"}:
        _sync_completed_youtube_acquisition(output)
    ffmpeg, ffprobe = _media_tools(args.ffmpeg, args.ffprobe)
    request = _load_or_create_request(args, output, ffmpeg=ffmpeg, ffprobe=ffprobe)
    render_features = _load_or_create_render_features(args, output)
    providers = _production_providers(args, request, output, ffmpeg, ffprobe)
    if args.command in {"run", "analyze", "resume"}:
        _freeze_or_validate_resume_runtime_profile(
            args,
            output=output,
            ffmpeg=ffmpeg,
            ffprobe=ffprobe,
            providers=providers,
        )
    reuse_roots = tuple(getattr(args, "reuse_analysis_from", ()))
    if reuse_roots:
        _seed_analysis_cache(output, request, reuse_roots)
    agent = AutonomousMultiSourceAgent(
        request,
        output,
        providers=providers,
        ffmpeg_path=ffmpeg,
        ffprobe_path=ffprobe,
        allow_drawtext_fallback=bool(getattr(args, "allow_drawtext_fallback", False)),
        render_config={"width": args.width, "height": args.height, "fps": args.fps},
        protect_completed_generation=False,
        sol_max_concurrent_requests=request_limiter.max_concurrent_requests,
        structured_request_limiter=request_limiter,
        material_acquisition_authorized=(
            bool(getattr(args, "youtube_download", False))
            or bool(getattr(args, "material_auto_download", False))
        ),
        material_feedback_max_rounds=int(args.material_feedback_max_rounds),
        chapter_transition_cards_enabled=bool(
            render_features["chapter_transition_cards"]
        ),
        background_music_enabled=bool(render_features["background_music"]),
        foley_enabled=bool(render_features["foley"]),
        slow_motion_enabled=bool(render_features["slow_motion"]),
        background_music_acquisition_config=(
            _background_music_acquisition_config(args)
        ),
    )
    if args.command == "run":
        result = _run_with_automatic_material_feedback(
            args,
            request,
            agent,
            output=output,
            ffmpeg=ffmpeg,
            ffprobe=ffprobe,
            initial_resume=bool(reuse_roots) or pre_request_analysis_resume,
        )
    elif args.command == "resume":
        result = _run_with_automatic_material_feedback(
            args,
            request,
            agent,
            output=output,
            ffmpeg=ffmpeg,
            ffprobe=ffprobe,
            initial_resume=True,
        )
    elif args.command == "analyze":
        result = agent.analyze(resume=True)
    elif args.command == "plan":
        result = agent.plan(resume=True)
    elif args.command == "preflight-candidates":
        result = agent.preflight_candidates(
            candidates_per_beat=int(args.candidates_per_beat),
            resume=True,
        )
    elif args.command == "synthesize":
        result = agent.synthesize(resume=True)
    elif args.command == "edit":
        result = agent.edit()
    elif args.command == "render":
        result = agent.render(resume=True)
    else:
        raise AssertionError(args.command)
    print(json.dumps(result, ensure_ascii=False, indent=2))
    if args.command in {"run", "render", "resume", "preflight-candidates"}:
        passed = result.get(
            "agent_gate_passed",
            result.get("semantic_gate_passed", result.get("gate_passed", False)),
        )
        return 0 if passed else 4
    return 0


def _bind_youtube_assets_dir(args: argparse.Namespace, output: Path) -> None:
    """Keep new downloads inside one run while preserving legacy resume paths."""

    configured = getattr(args, "youtube_assets_dir", None)
    if configured is not None:
        args.youtube_assets_dir = Path(configured).expanduser().resolve()
        return
    scoped = (output / "web_acquisition" / "assets").resolve()
    if is_in_progress_pre_request_acquisition(output):
        # Each accepted download lives in its own content-addressed directory.
        # Reusing the first directory as a batch cache redownloaded all other
        # sources and could replace their frozen rendition on resume.
        overlap_path = output / "source_analysis_overlap.json"
        overlap = json.loads(overlap_path.read_text(encoding="utf-8-sig"))
        verified: dict[str, tuple[Path, str]] = {}
        for event in overlap.get("events", ()):
            if event.get("event") != "source_ready":
                continue
            source_id = str(event["source_id"])
            source = Path(str(event["path"])).resolve()
            budget = json.loads((output / "sources" / source_id / "analysis_budget.json").read_text())
            expected = str(budget["source_sha256"])
            inputs = tuple((output / "inputs").glob(f"{source_id}.*"))
            if (budget.get("fingerprint") != fingerprint({key: value for key, value in budget.items() if key != "fingerprint"})
                    or len(inputs) != 1 or sha256_file(inputs[0]) != expected
                    or not source.is_file() or sha256_file(source) != expected):
                raise ValueError(f"partial acquisition frozen bytes failed validation: {source_id}")
            verified[source_id] = (source, expected)
        resume_assets = output / "web_acquisition" / "verified_resume_assets"
        resume_assets.mkdir(parents=True, exist_ok=True)
        receipt = []
        for source_id, (source, expected) in verified.items():
            destination = resume_assets / source.name
            if destination.exists():
                if sha256_file(destination) != expected:
                    raise ValueError(f"partial acquisition resume cache conflict: {source_id}")
            else:
                try:
                    os.link(source, destination)
                except OSError:
                    shutil.copy2(source, destination)
            receipt.append({"source_id": source_id, "source": str(source), "cached_path": str(destination), "sha256": expected})
        receipt_path = output / "web_acquisition" / "partial_acquisition_resume.json"
        selection_history = list(overlap.get("events", ()))
        initial = json.loads((output / "web_acquisition" / "youtube_candidate_selection.json").read_text())["selected_video_ids"]
        first = next((row for row in selection_history if row.get("event") == "selection_ready"), {})
        if first.get("selected_video_ids") != initial:
            previous_receipt = json.loads(receipt_path.read_text())
            selection_history = list(previous_receipt["selection_history"]) + selection_history
        resume_receipt = {
            "schema_version": "1.0.0", "prior_overlap": overlap,
            "verified_assets": receipt, "missing_sources_must_be_acquired": True,
            "selection_history": selection_history,
        }
        resume_receipt["fingerprint"] = fingerprint(resume_receipt)
        write_json_atomic(receipt_path, resume_receipt)
        args.youtube_assets_dir = resume_assets.resolve()
        return
    manifest_path = output / "web_acquisition" / "youtube_clipto_manifest.json"
    if manifest_path.is_file():
        manifest = json.loads(manifest_path.read_text(encoding="utf-8-sig"))
        assets = manifest.get("download", {}).get("assets", ())
        if assets:
            recorded = Path(str(assets[0].get("local_path", ""))).expanduser().resolve()
            args.youtube_assets_dir = recorded.parent
            return
    overlap_path = output / "source_analysis_overlap.json"
    if overlap_path.is_file():
        overlap = json.loads(overlap_path.read_text(encoding="utf-8-sig"))
        for event in overlap.get("events", ()):
            if isinstance(event, Mapping) and event.get("event") == "source_ready":
                recorded = Path(str(event.get("path", ""))).expanduser().resolve()
                args.youtube_assets_dir = recorded.parent
                return
    args.youtube_assets_dir = scoped


@contextmanager
def _exclusive_output_run_lock(output: Path) -> Iterator[Path]:
    """Reject concurrent writers for one pipeline output directory.

    The lock lives beside the output directory so acquiring it cannot make a
    brand-new output directory look non-empty.  The operating-system lock is
    released automatically when a process crashes, while the harmless lock
    file can remain and be reused by every later invocation.
    """

    output.parent.mkdir(parents=True, exist_ok=True)
    lock_path = output.parent / f".{output.name}.pipeline.lock"
    handle = lock_path.open("a+b")
    if handle.tell() == 0:
        handle.write(b"0")
        handle.flush()
        os.fsync(handle.fileno())
    handle.seek(0)
    windows_lock = os.name == "nt"
    try:
        if windows_lock:
            import msvcrt

            msvcrt.locking(handle.fileno(), msvcrt.LK_NBLCK, 1)
        else:
            import fcntl

            fcntl.flock(handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
    except OSError as exc:
        handle.close()
        raise RuntimeError(
            "another pipeline process is already writing this output directory: "
            + str(output)
        ) from exc
    try:
        yield lock_path
    finally:
        handle.seek(0)
        if windows_lock:
            import msvcrt

            msvcrt.locking(handle.fileno(), msvcrt.LK_UNLCK, 1)
        else:
            import fcntl

            fcntl.flock(handle.fileno(), fcntl.LOCK_UN)
        handle.close()


def _apply_required_source_selection(
    request: AutonomousEditRequest,
    required_source_ids: Sequence[str] | None,
) -> AutonomousEditRequest:
    """Apply an explicit CLI coverage contract after source IDs are assigned.

    Keeping this at the request boundary lets explicit files and acquired files
    share the same deterministic inventory.  An omitted selection returns the
    original request unchanged, including its legacy-compatible project ID and
    fingerprint.
    """

    if required_source_ids is None:
        return request
    if isinstance(required_source_ids, (str, bytes)):
        raise ValueError(
            "--required-source-id must be repeated, not passed as one list"
        )
    selected = tuple(str(value).strip() for value in required_source_ids)
    if not selected or any(not value for value in selected):
        raise ValueError("--required-source-id values must be non-empty")

    seen: set[str] = set()
    duplicates: list[str] = []
    for value in selected:
        if value in seen and value not in duplicates:
            duplicates.append(value)
        seen.add(value)
    if duplicates:
        raise ValueError(
            "duplicate --required-source-id values: " + ", ".join(duplicates)
        )
    if request.source_usage_policy not in {"cover_all", "balanced"}:
        raise ValueError(
            "--required-source-id is valid only with --source-usage-policy "
            "cover_all or balanced"
        )

    available = tuple(source.source_id for source in request.sources)
    available_set = set(available)
    selected_set = set(selected)
    unknown = tuple(value for value in selected if value not in available_set)
    if unknown:
        raise ValueError(
            "unknown --required-source-id values: "
            + ", ".join(unknown)
            + "; available source IDs: "
            + ", ".join(available)
        )
    ordered_selection = tuple(value for value in available if value in selected_set)
    if selected != ordered_selection:
        raise ValueError(
            "--required-source-id values must follow source inventory order: "
            + ", ".join(available)
        )

    if selected == request.required_source_ids:
        return request
    subset_seed = fingerprint(
        {
            "base_project_id": request.project_id,
            "required_source_ids": list(selected),
        }
    )
    return replace(
        request,
        project_id=f"agent_{subset_seed[:16]}",
        frozen_required_source_ids=selected,
    )


def _generate_initial_draft_with_mode(
    provider: Any,
    provider_input: Mapping[str, Any],
    *,
    requested_mode: str,
) -> tuple[dict[str, Any], str, str | None]:
    if requested_mode == LEGACY_MODE:
        return dict(provider.generate_initial_draft(**provider_input)), LEGACY_MODE, None
    if requested_mode != FULL_CONTINUOUS_V1_MODE:
        raise ValueError(f"unsupported narration authoring mode: {requested_mode}")
    try:
        return (
            dict(
                provider.generate_full_continuous_v1_initial_draft(
                    **provider_input
                )
            ),
            FULL_CONTINUOUS_V1_MODE,
            None,
        )
    except Exception as exc:
        reason = (
            exc.reason
            if isinstance(exc, NarrationAssuranceError)
            else f"{type(exc).__name__}: {exc}"
        )
        raise NarrationAssuranceError(
            "full_continuous_v1 authoring failed closed; legacy Planning prose "
            f"fallback is forbidden: {reason}",
            result=(
                exc.result
                if isinstance(exc, NarrationAssuranceError)
                else None
            ),
        ) from exc


def _bounded_exception_text(exc: Exception, *, max_chars: int = 1200) -> str:
    message = str(exc).strip()
    if len(message) <= max_chars:
        return message
    digest = hashlib.sha256(message.encode("utf-8", errors="replace")).hexdigest()
    return (
        f"{message[:max_chars].rstrip()} "
        f"...[truncated; exception_sha256={digest}]"
    )


def _archive_stale_supplemental_source_slot(
    output: Path,
    audit_path: Path,
    source_id: str,
    source_sha256: str,
    *,
    committed_source_count: int,
) -> Path | None:
    """Preserve an uncommitted source slot before binding it to new footage."""

    match = re.fullmatch(r"source_(\d+)", source_id)
    if match is None or int(match.group(1)) <= committed_source_count:
        raise ValueError("only uncommitted supplemental source slots may be archived")
    source_dir = output / "sources" / source_id
    budget_path = source_dir / "analysis_budget.json"
    input_paths = sorted(
        path for path in (output / "inputs").glob(f"{source_id}.*")
        if path.is_file()
    )
    if not source_dir.exists() and not input_paths:
        return None

    prior_sha256 = ""
    if budget_path.is_file():
        budget = load_json(budget_path)
        if not isinstance(budget, Mapping):
            raise RuntimeError(f"frozen source-analysis budget is invalid: {source_id}")
        identity = {key: value for key, value in budget.items() if key != "fingerprint"}
        if (
            budget.get("fingerprint") != fingerprint(identity)
            or budget.get("source_id") != source_id
            or budget.get("policy_version") != FROZEN_STREAMING_SOURCE_BUDGET_VERSION
        ):
            raise RuntimeError(f"frozen source-analysis budget integrity failed: {source_id}")
        prior_sha256 = str(budget.get("source_sha256") or "")
        if prior_sha256 == source_sha256 and all(
            sha256_file(path) == source_sha256 for path in input_paths
        ):
            return None

    archive_root = audit_path.parent / "superseded_source_slots"
    archive_root.mkdir(parents=True, exist_ok=True)
    archive = Path(tempfile.mkdtemp(prefix=f"{source_id}-", dir=archive_root))
    archived: list[str] = []
    if source_dir.exists():
        source_dir.replace(archive / "source")
        archived.append(str(source_dir.relative_to(output)))
    for path in input_paths:
        input_archive = archive / "inputs"
        input_archive.mkdir(exist_ok=True)
        path.replace(input_archive / path.name)
        archived.append(str(path.relative_to(output)))
    record = {
        "schema_version": "1.0.0",
        "source_id": source_id,
        "prior_source_sha256": prior_sha256 or None,
        "replacement_source_sha256": source_sha256,
        "archived_paths": archived,
        "reason": "uncommitted supplemental slot belongs to earlier footage",
    }
    record["fingerprint"] = fingerprint(record)
    write_json_atomic(archive / "archive.json", record)
    return archive


def _freeze_verified_download(
    source: Path,
    destination: Path,
    expected_sha256: str,
) -> None:
    """Copy verified bytes to a separate inode before delayed analysis."""

    source = source.expanduser().resolve()
    destination = destination.expanduser().resolve()
    destination.parent.mkdir(parents=True, exist_ok=True)
    if destination.is_file() and sha256_file(destination) == expected_sha256:
        try:
            if not os.path.samefile(source, destination):
                return
        except OSError:
            return
    descriptor, temporary_name = tempfile.mkstemp(
        prefix=f".{destination.name}.",
        suffix=".partial",
        dir=destination.parent,
    )
    os.close(descriptor)
    temporary = Path(temporary_name)
    try:
        shutil.copy2(source, temporary)
        actual_sha256 = sha256_file(temporary)
        if actual_sha256 != expected_sha256:
            raise ValueError(
                "verified download changed while being frozen: "
                f"expected {expected_sha256}, got {actual_sha256}"
            )
        os.replace(temporary, destination)
    finally:
        temporary.unlink(missing_ok=True)


class _DownloadReadySourceAnalysis:
    """Run immutable per-source analysis while later assets are downloading."""

    def __init__(
        self,
        args: argparse.Namespace,
        *,
        output: Path,
        ffmpeg: Path,
        ffprobe: Path,
        local_sources: Sequence[Path],
        script_anchor_claims: Sequence[str],
        base_request: AutonomousEditRequest | None = None,
        audit_path: Path | None = None,
        material_context: Mapping[str, Any] | None = None,
    ) -> None:
        if base_request is not None and local_sources:
            raise ValueError(
                "supplemental streaming analysis cannot requeue existing local sources"
            )
        self.args = args
        self.output = output
        self.ffmpeg = ffmpeg
        self.ffprobe = ffprobe
        self.local_sources = tuple(Path(value).expanduser().resolve() for value in local_sources)
        self.script_anchor_claims = tuple(script_anchor_claims)
        self.base_request = base_request
        self.source_id_offset = len(base_request.sources) if base_request else 0
        self.audit_path = (
            Path(audit_path).expanduser().resolve()
            if audit_path is not None
            else output / "source_analysis_overlap.json"
        )
        self.material_context = dict(
            material_context
            or {"available": False, "supplement_queries": []}
        )
        self._lock = threading.RLock()
        # Frame preparation and source analysis intentionally overlap, but
        # both paths resolve the same immutable per-source budget.  Serialize
        # that tiny identity/freeze transaction per source so two workers
        # cannot both observe a missing sidecar and race to persist different
        # model-authored plans for the same verified footage.
        self._budget_resolution_locks: dict[str, threading.Lock] = {}
        self.source_analysis_workers = _source_analysis_workers_from_environment()
        self.frame_prepare_workers = _frame_prepare_workers_from_environment()
        # A production ASR backend may own one local model instance. Multiple
        # sources may overlap frame/VLM work, while this lock keeps model access
        # serialized inside one pipeline process.
        self._asr_execution_lock = threading.Lock()
        self._executor = ThreadPoolExecutor(
            max_workers=self.source_analysis_workers,
            thread_name_prefix="download-ready-source-analysis",
        )
        self._frame_prepare_executor = ThreadPoolExecutor(
            max_workers=self.frame_prepare_workers,
            thread_name_prefix="download-ready-frame-prepare",
        )
        self._started = False
        self._closed = False
        self._created_at = datetime.now(timezone.utc).isoformat()
        self._selection: tuple[YouTubeCandidate, ...] = ()
        self._initial_video_id_by_source: dict[str, str] = {}
        self._slot_by_video_id: dict[str, int] = {}
        self._providers: AutonomousAgentProviders | None = None
        self._provisional_request: AutonomousEditRequest | None = None
        self._budget_future: Future[dict[str, dict[str, Any]]] | None = None
        self._futures: dict[str, Future[dict[str, Any]]] = {}
        self._frame_prepare_futures: dict[str, Future[Any]] = {}
        self._queued_media: dict[str, tuple[str, str]] = {}
        self._ready_downloads_by_slot: dict[
            int, tuple[YouTubeCandidate, DownloadedYouTubeAsset]
        ] = {}
        self._processed_supplemental_slots: set[int] = set()
        self._accepted_downloads: list[
            tuple[YouTubeCandidate, DownloadedYouTubeAsset]
        ] = []
        self._completed_source_ids: set[str] = set()
        self._plans: dict[str, dict[str, Any]] = {}
        self._monitoring_summary = ""
        self._events: list[dict[str, Any]] = []
        self._final_request_fingerprint: str | None = None
        self._resumed_overlap = self._load_unfinished_overlap()
        self._resumed_source_order = tuple(
            self._resumed_overlap.get("resumed_ready_sources", ())
        ) if self._resumed_overlap else ()
        if self._resumed_overlap:
            self._events = [dict(row) for row in self._resumed_overlap["events"]]
            self._created_at = self._resumed_overlap["created_at"]
            self._plans = {
                row["source_id"]: dict(row) for row in self._resumed_overlap.get("plans", ())
            }
            self._monitoring_summary = str(self._resumed_overlap.get("monitoring_summary") or "")

    def _load_unfinished_overlap(self) -> dict[str, Any] | None:
        """Keep the accepted source order and native budget after interruption."""
        if self.base_request is None or not self.audit_path.is_file():
            return None
        authority = _load_supplemental_feedback_authority(
            self.audit_path.parent / "material_feedback_authority.json",
            self.base_request,
        )
        if authority is None:
            return None
        payload = load_json(self.audit_path)
        if not isinstance(payload, Mapping):
            raise ValueError("unfinished source analysis overlap is not an object")
        if payload.get("final_request_fingerprint") is not None:
            return None
        body = {key: value for key, value in payload.items() if key != "fingerprint"}
        selected = payload.get("selected_video_ids")
        events = payload.get("events")
        if (payload.get("fingerprint") != fingerprint(body)
                or payload.get("supplemental") is not True
                or payload.get("source_id_offset") != self.source_id_offset
                or not isinstance(selected, list) or not selected
                or len(set(selected)) != len(selected)
                or not isinstance(events, list)
                or not all(isinstance(row, Mapping) for row in events)
                or (self.material_context.get("report_fingerprint")
                    and self.material_context["report_fingerprint"] != authority["fingerprint"])):
            raise ValueError("unfinished source analysis overlap identity changed")
        expected = [f"source_{index:03d}" for index in range(
            self.source_id_offset + 1, self.source_id_offset + len(selected) + 1
        )]
        if payload.get("plans"):
            self._validate_plans(payload["plans"], [{"source_id": sid} for sid in expected])
        elif payload.get("plans") != []:
            raise ValueError("unfinished source analysis plans are malformed")
        ready = {str(row["source_id"]): dict(row) for row in events
                 if row.get("event") == "source_ready" and row.get("source_id")}
        queued = list(payload.get("queued_source_ids", ()))
        if queued != expected[:len(queued)] or sorted(ready) != queued:
            raise ValueError("unfinished source analysis has inconsistent accepted slots")
        frozen = {str(row["video_id"]): row for row in events
                  if row.get("event") == "verified_download_frozen" and row.get("video_id")}
        ordered = []
        for sid in queued:
            row = ready[sid]
            video_id = str(row.get("video_id") or "")
            asset = frozen.get(video_id, {})
            if (video_id not in selected or not asset.get("sha256")
                    or row.get("path") != asset.get("frozen_path")):
                raise ValueError("unfinished source analysis lost verified media identity")
            ordered.append({"source_id": sid, "video_id": video_id, "sha256": asset["sha256"]})
        if len({row["video_id"] for row in ordered}) != len(ordered):
            raise ValueError("unfinished source analysis repeats a verified video")
        return {**dict(payload), "resumed_ready_sources": ordered}

    def selection_ready(self, selected: tuple[YouTubeCandidate, ...]) -> None:
        if not selected or len({value.video_id for value in selected}) != len(selected):
            raise ValueError("streaming source analysis requires a unique non-empty selection")
        with self._lock:
            if self._closed:
                raise RuntimeError("streaming source analysis is already closed")
            previous = tuple(value.video_id for value in self._selection)
            if self._started and len(selected) != len(self._selection):
                raise ValueError("YouTube replacement changed the frozen source-slot count")
            if self._started:
                current = tuple(value.video_id for value in selected)
                bound_slots = self._processed_supplemental_slots | set(self._ready_downloads_by_slot)
                if self.base_request is not None and any(
                    current[index] != previous[index] for index in bound_slots
                ):
                    changed_bound_slots = [
                        {
                            "slot": index + 1,
                            "previous_video_id": previous[index],
                            "replacement_video_id": current[index],
                        }
                        for index in sorted(bound_slots)
                        if current[index] != previous[index]
                    ]
                    raise ValueError(
                        "YouTube replacement changed an already-bound supplemental "
                        f"source slot: {changed_bound_slots}"
                    )
                self._selection = tuple(selected)
                self._slot_by_video_id = {
                    value.video_id: index for index, value in enumerate(self._selection)
                }
                if current != previous:
                    self._append_event_locked(
                        "selection_replaced",
                        selected_video_ids=list(current),
                    )
                return

            self._selection = tuple(selected)
            if (self._resumed_overlap is not None
                    and tuple(value.video_id for value in selected)
                    != tuple(self._resumed_overlap["selected_video_ids"])):
                raise ValueError("resumed supplemental selection changed")
            self._slot_by_video_id = {
                value.video_id: index for index, value in enumerate(self._selection)
            }
            self._started = True
            self._provisional_request = self._build_provisional_request(self._selection)
            self._providers = _production_providers(
                self.args,
                self._provisional_request,
                self.output,
                self.ffmpeg,
                self.ffprobe,
            )
            for index, candidate in enumerate(
                self._selection,
                self.source_id_offset + len(self.local_sources) + 1,
            ):
                self._initial_video_id_by_source[f"source_{index:03d}"] = (
                    candidate.video_id
                )
            self._append_event_locked(
                "selection_ready",
                selected_video_ids=[value.video_id for value in self._selection],
            )
            self._initial_video_id_by_source.update({
                row["source_id"]: row["video_id"] for row in self._resumed_source_order
            })
            if self._resumed_overlap is None or not self._resumed_overlap.get("plans"):
                self._budget_future = self._executor.submit(self._plan_initial_budgets)
            else:
                plans = self._validate_plans(self._resumed_overlap["plans"], [
                    {"source_id": f"source_{index:03d}"} for index in range(
                        self.source_id_offset + 1,
                        self.source_id_offset + len(self._selection) + 1,
                    )
                ])
                self._plans.update(plans)
                self._monitoring_summary = str(self._resumed_overlap.get("monitoring_summary") or "")
                self._initial_video_id_by_source.update({
                    row["source_id"]: row["video_id"] for row in self._resumed_source_order
                })
                self._budget_future = Future()
                self._budget_future.set_result(plans)
                self._append_event_locked(
                    "analysis_budget_resumed",
                    source_ids=list(plans),
                    original_overlap_fingerprint=self._resumed_overlap["fingerprint"],
                )
            for index, source_path in enumerate(self.local_sources, 1):
                self._queue_source_locked(
                    source_id=f"source_{index:03d}",
                    source_path=source_path,
                    expected_sha256=None,
                    candidate=None,
                    ready_reason="local_source_available",
                )

    def asset_ready(
        self,
        candidate: YouTubeCandidate,
        asset: DownloadedYouTubeAsset,
    ) -> DownloadedYouTubeAsset:
        with self._lock:
            if not self._started or self._closed:
                raise RuntimeError(
                    "download completed outside the streaming analysis lifetime"
                )
            slot = self._slot_by_video_id.get(candidate.video_id)
            if slot is None or asset.video_id != candidate.video_id:
                raise ValueError(
                    "verified YouTube asset does not belong to the current source selection"
                )
            resumed = next((row for row in self._resumed_source_order
                            if row["video_id"] == candidate.video_id), None)
            if resumed is not None and resumed["sha256"] != asset.sha256:
                raise ValueError("resumed supplemental asset changed its verified identity")
            # Downloader races may later replace their shared filename while
            # another source waits for a frame-preparation worker. Freeze the
            # verified inode now, before queuing any delayed source work.
            original_path = Path(asset.local_path).expanduser().resolve()
            frozen_path = (
                self.output / "verified_downloads" / asset.sha256 / original_path.name
            )
            try:
                _freeze_verified_download(original_path, frozen_path, asset.sha256)
            except (OSError, ValueError) as exc:
                raise AssetReadyCandidateRejected(
                    f"verified asset could not be frozen: {type(exc).__name__}: {exc}"
                ) from exc
            asset = replace(asset, local_path=frozen_path)
            self._append_event_locked(
                "verified_download_frozen",
                video_id=asset.video_id,
                original_path=str(original_path),
                frozen_path=str(frozen_path),
                sha256=asset.sha256,
            )
            if self.base_request is not None:
                previous = self._ready_downloads_by_slot.get(slot)
                if previous is not None and (
                    previous[0].video_id != candidate.video_id
                    or previous[1].sha256 != asset.sha256
                ):
                    raise RuntimeError(
                        "supplemental source slot received two different verified assets"
                    )
                self._ready_downloads_by_slot[slot] = (candidate, asset)
                self._flush_supplemental_downloads_locked()
                return asset
            source_id = f"source_{len(self.local_sources) + slot + 1:03d}"
            self._queue_source_locked(
                source_id=source_id,
                source_path=asset.local_path,
                expected_sha256=asset.sha256,
                candidate=candidate,
                asset=asset,
                ready_reason="verified_download_ready",
            )
            return asset

    def finish(self, *, expected_download_count: int) -> None:
        with self._lock:
            if not self._started:
                raise RuntimeError("streaming source analysis never received a selection")
            if self.base_request is not None:
                if int(expected_download_count) != len(self._selection):
                    raise RuntimeError(
                        "supplemental streaming analysis download count changed"
                    )
                unresolved_slots = sorted(
                    set(range(len(self._selection)))
                    - set(self._ready_downloads_by_slot)
                )
                expected_ids = {
                    f"source_{index:03d}"
                    for index in range(
                        self.source_id_offset + 1,
                        self.source_id_offset + len(self._accepted_downloads) + 1,
                    )
                }
            else:
                unresolved_slots = []
                expected_total = len(self.local_sources) + int(expected_download_count)
                expected_ids = {
                    f"source_{index:03d}" for index in range(1, expected_total + 1)
                }
            queued_ids = set(self._futures)
            missing = sorted(expected_ids - queued_ids)
            self._closed = True
        self._executor.shutdown(wait=True)
        self._frame_prepare_executor.shutdown(wait=True)
        failures: list[str] = [
            "verified downloads were not queued for source analysis: "
            + ", ".join(missing)
        ] if missing else []
        if unresolved_slots:
            failures.append(
                "verified supplemental downloads never became ready for slots: "
                + ", ".join(str(value + 1) for value in unresolved_slots)
            )
        for source_id, future in self._futures.items():
            try:
                future.result()
            except Exception as exc:
                failures.append(
                    f"{source_id}: {type(exc).__name__}: "
                    f"{_bounded_exception_text(exc)}"
                )
        with self._lock:
            self._append_event_locked(
                "overlap_finished" if not failures else "overlap_failed",
                completed_source_ids=sorted(self._completed_source_ids),
                failures=failures,
            )
        if failures:
            raise RuntimeError(
                "download-overlapped source analysis failed: " + "; ".join(failures)
            )

    def abort(self) -> None:
        with self._lock:
            if self._closed:
                return
            self._closed = True
        self._executor.shutdown(wait=True)
        self._frame_prepare_executor.shutdown(wait=True)
        with self._lock:
            failures = []
            for source_id, future in self._futures.items():
                try:
                    future.result()
                except Exception as exc:
                    failures.append(
                        f"{source_id}: {type(exc).__name__}: "
                        f"{_bounded_exception_text(exc)}"
                    )
            self._append_event_locked(
                "acquisition_failed_after_partial_analysis",
                completed_source_ids=sorted(self._completed_source_ids),
                failures=failures,
            )

    def bind_final_request(self, request: AutonomousEditRequest) -> None:
        with self._lock:
            expected = [
                f"source_{index:03d}" for index in range(1, len(request.sources) + 1)
            ]
            if expected != [value.source_id for value in request.sources]:
                raise ValueError("final request source order changed after streaming analysis")
            if self.base_request is None:
                if set(expected) != set(self._completed_source_ids):
                    raise ValueError("final request does not match completed streaming analyses")
            else:
                if tuple(request.sources[: self.source_id_offset]) != self.base_request.sources:
                    raise ValueError(
                        "supplemental streaming analysis request prefix changed"
                    )
                tail = request.sources[self.source_id_offset :]
                if len(tail) != len(self._accepted_downloads):
                    raise ValueError(
                        "final request supplemental count changed after streaming analysis"
                    )
                completed = {
                    f"source_{index:03d}"
                    for index in range(
                        self.source_id_offset + 1,
                        len(request.sources) + 1,
                    )
                }
                if completed != set(self._completed_source_ids):
                    raise ValueError(
                        "final request does not match completed supplemental analyses"
                    )
                for source, (_candidate, asset) in zip(
                    tail, self._accepted_downloads, strict=True
                ):
                    if (
                        os.path.normcase(os.path.normpath(source.source_path))
                        != os.path.normcase(os.path.normpath(str(asset.local_path)))
                        or source.sha256 != asset.sha256
                    ):
                        raise ValueError(
                            "final request changed a streamed supplemental asset"
                        )
            self._final_request_fingerprint = request.fingerprint
            self._write_audit_locked("completed")

    @property
    def accepted_download_paths(self) -> tuple[Path, ...]:
        with self._lock:
            return tuple(
                Path(asset.local_path).expanduser().resolve()
                for _candidate, asset in self._accepted_downloads
            )

    def _flush_supplemental_downloads_locked(self) -> None:
        if self.base_request is None:
            return
        existing_paths = {
            os.path.normcase(os.path.normpath(value.source_path))
            for value in self.base_request.sources
        }
        existing_hashes = {value.sha256 for value in self.base_request.sources}
        existing_paths.update(os.path.normcase(os.path.normpath(str(asset.local_path)))
                              for _candidate, asset in self._accepted_downloads)
        existing_hashes.update(asset.sha256 for _candidate, asset in self._accepted_downloads)
        # A completed tail download must not wait for a slow/replaced first
        # selection slot. Stable contiguous source IDs follow the audited
        # acceptance order; accepted_download_paths owns that same final append
        # order, and bind_final_request checks every path/hash correspondence.
        resumed_sources = getattr(self, "_resumed_source_order", ())
        resumed_order = {row["video_id"]: index
                         for index, row in enumerate(resumed_sources)}
        ready_slots = list(self._ready_downloads_by_slot)
        if resumed_order:
            ready_slots.sort(key=lambda slot: resumed_order.get(
                self._ready_downloads_by_slot[slot][0].video_id,
                len(resumed_order) + slot,
            ))
        for slot in ready_slots:
            if slot in self._processed_supplemental_slots:
                continue
            candidate, asset = self._ready_downloads_by_slot[slot]
            if (len(self._accepted_downloads) < len(resumed_sources)
                    and candidate.video_id != resumed_sources[
                        len(self._accepted_downloads)
                    ]["video_id"]):
                # Preserve already analyzed source IDs even if cached assets
                # arrive in a different order after the process restarts.
                return
            if self._selection[slot].video_id != candidate.video_id:
                raise RuntimeError(
                    "supplemental verified asset no longer matches its selection slot"
                )
            path = Path(asset.local_path).expanduser().resolve()
            title_candidates = tuple(
                Path(value.local_path).expanduser().resolve()
                for _value, value in self._accepted_downloads
            ) + (path,)
            accepted_by_title, rejected = _exclude_near_duplicate_youtube_titles(
                self.base_request,
                title_candidates,
            )
            accepted = (
                len(accepted_by_title) == len(title_candidates)
                and os.path.normcase(os.path.normpath(str(path))) not in existing_paths
                and asset.sha256 not in existing_hashes
            )
            if accepted:
                source_id = (
                    f"source_{self.source_id_offset + len(self._accepted_downloads) + 1:03d}"
                )
                self._accepted_downloads.append((candidate, asset))
                existing_paths.add(os.path.normcase(os.path.normpath(str(path))))
                existing_hashes.add(asset.sha256)
                self._queue_source_locked(
                    source_id=source_id,
                    source_path=path,
                    expected_sha256=asset.sha256,
                    candidate=candidate,
                    asset=asset,
                    ready_reason="verified_supplemental_download_ready",
                )
            else:
                self._append_event_locked(
                    "supplemental_download_skipped",
                    slot=slot + 1,
                    video_id=candidate.video_id,
                    path=str(path),
                    reason=(
                        "near_duplicate_title"
                        if rejected
                        else "existing_path_or_sha256"
                    ),
                )
            self._processed_supplemental_slots.add(slot)

    def _queue_source_locked(
        self,
        *,
        source_id: str,
        source_path: Path,
        expected_sha256: str | None,
        candidate: YouTubeCandidate | None,
        ready_reason: str,
        asset: DownloadedYouTubeAsset | None = None,
    ) -> None:
        source_path = Path(source_path).expanduser().resolve()
        identity = (str(source_path), expected_sha256 or "")
        previous = self._queued_media.get(source_id)
        if previous is not None:
            if previous != identity:
                raise RuntimeError(
                    f"source slot {source_id} received two different verified assets"
                )
            return
        if self.base_request is not None:
            if expected_sha256 is None:
                raise RuntimeError("supplemental source lacks a verified media hash")
            archive = _archive_stale_supplemental_source_slot(
                self.output,
                self.audit_path,
                source_id,
                expected_sha256,
                committed_source_count=self.source_id_offset,
            )
            if archive is not None:
                self._append_event_locked(
                    "stale_supplemental_slot_archived",
                    source_id=source_id,
                    archive_path=str(archive),
                )
        self._queued_media[source_id] = identity
        event: dict[str, Any] = {
            "source_id": source_id,
            "reason": ready_reason,
            "path": str(source_path),
        }
        if candidate is not None:
            event.update(
                {
                    "video_id": candidate.video_id,
                    "title": candidate.title,
                    "download_provider": asset.download_provider if asset else None,
                }
            )
        self._append_event_locked("source_ready", **event)
        production_backends = (
            self._providers.production_backends
            if self._providers is not None
            else None
        )
        public_media_store = getattr(
            production_backends,
            "public_media_store",
            None,
        )
        if public_media_store is not None:
            self._frame_prepare_futures[source_id] = (
                self._frame_prepare_executor.submit(
                    self._prepare_public_source_frames,
                    source_id,
                    source_path,
                    expected_sha256,
                    candidate,
                    asset,
                )
            )
        self._futures[source_id] = self._executor.submit(
            self._analyze_source,
            source_id,
            source_path,
            expected_sha256,
            candidate,
            asset,
        )

    def _prepare_public_source_frames(
        self,
        source_id: str,
        source_path: Path,
        expected_sha256: str | None,
        candidate: YouTubeCandidate | None,
        asset: DownloadedYouTubeAsset | None,
    ) -> dict[str, Any]:
        if self._providers is None:
            raise RuntimeError("frame preparation started before providers were initialized")
        store = self._providers.production_backends.public_media_store
        if store is None:
            raise RuntimeError("frame preparation requires public media transport")
        digest = expected_sha256 or sha256_file(source_path)
        if expected_sha256 and sha256_file(source_path) != expected_sha256:
            raise RuntimeError(f"source {source_id} changed before frame extraction")
        plan = self._resolve_source_plan(
            source_id,
            digest,
            candidate=candidate,
            asset=asset,
        )
        suffix = source_path.suffix.casefold()
        destination = self.output / "inputs" / f"{source_id}{suffix}"
        _materialize_analysis_source(source_path, destination, digest)
        with self._lock:
            self._append_event_locked(
                "frame_extraction_started",
                source_id=source_id,
                path=str(source_path),
                analysis_mode=plan["analysis_mode"],
                max_shots=plan["max_shots"],
            )
        try:
            result = self._source_ingestor(
                source_id,
                destination,
                plan,
            ).prepare_source_frames(source_id)
        except Exception as exc:
            with self._lock:
                self._append_event_locked(
                    "frame_preparation_failed",
                    source_id=source_id,
                    error_type=type(exc).__name__,
                    error=_bounded_exception_text(exc),
                )
            raise
        with self._lock:
            decode_summary = result.get("decode_summary") or {}
            self._append_event_locked(
                "frames_public_ready",
                source_id=source_id,
                source_sha256=digest,
                shot_count=int(result["shot_count"]),
                frame_count=int(result["frame_count"]),
                decode_summary=decode_summary,
                provider=str(
                    getattr(store, "identity", {}).get("provider")
                    or "public_media"
                ),
                source_video_uploaded=False,
                checkpoint_path=str(result["checkpoint_path"]),
            )
        return result

    def _analyze_source(
        self,
        source_id: str,
        source_path: Path,
        expected_sha256: str | None,
        candidate: YouTubeCandidate | None,
        asset: DownloadedYouTubeAsset | None,
    ) -> dict[str, Any]:
        if self._budget_future is None or self._providers is None:
            raise RuntimeError("source analysis budget/provider was not initialized")
        digest = expected_sha256 or sha256_file(source_path)
        frame_preparation = self._frame_prepare_futures.get(source_id)
        if frame_preparation is not None:
            prepared = frame_preparation.result()
            if prepared.get("source_id") != source_id:
                raise RuntimeError(f"source {source_id} frame preparation identity mismatch")
        # A source-analysis budget becomes immutable as soon as analysis of the
        # verified asset starts.  Supplemental acquisition can be resumed while
        # its aggregate/request-scoped budget is replanned, but that must never
        # change the execution fingerprint of an already started source.
        plan = self._resolve_source_plan(
            source_id,
            digest,
            candidate=candidate,
            asset=asset,
        )
        suffix = source_path.suffix.casefold()
        destination = self.output / "inputs" / f"{source_id}{suffix}"
        _materialize_analysis_source(source_path, destination, digest)
        with self._lock:
            self._append_event_locked(
                "analysis_started",
                source_id=source_id,
                analysis_mode=plan["analysis_mode"],
                max_shots=plan["max_shots"],
            )
        print(
            f"[source-analysis-overlap] {source_id} ASR+VLM started",
            file=sys.stderr,
            flush=True,
        )
        try:
            result = self._source_ingestor(
                source_id,
                destination,
                plan,
            ).analyze_source(source_id, resume=True)
        except Exception as exc:
            error_text = _bounded_exception_text(exc)
            with self._lock:
                self._append_event_locked(
                    "analysis_failed",
                    source_id=source_id,
                    error_type=type(exc).__name__,
                    error=error_text,
                )
            print(
                f"[source-analysis-overlap] {source_id} failed: "
                f"{type(exc).__name__}: {error_text}",
                file=sys.stderr,
                flush=True,
            )
            raise
        with self._lock:
            self._completed_source_ids.add(source_id)
            self._append_event_locked(
                "analysis_completed",
                source_id=source_id,
                cache_reused=bool(result.get("cache_reused")),
                segment_count=int(result.get("segment_count") or 0),
                shot_count=int(result.get("shot_count") or 0),
            )
        print(
            f"[source-analysis-overlap] {source_id} ASR+VLM completed",
            file=sys.stderr,
            flush=True,
        )
        return result

    def _resolve_source_plan(
        self,
        source_id: str,
        source_sha256: str,
        *,
        candidate: YouTubeCandidate | None,
        asset: DownloadedYouTubeAsset | None,
    ) -> dict[str, Any]:
        with self._lock:
            resolution_lock = self._budget_resolution_locks.setdefault(
                source_id, threading.Lock()
            )
        with resolution_lock:
            return self._resolve_source_plan_serialized(
                source_id,
                source_sha256,
                candidate=candidate,
                asset=asset,
            )

    def _resolve_source_plan_serialized(
        self,
        source_id: str,
        source_sha256: str,
        *,
        candidate: YouTubeCandidate | None,
        asset: DownloadedYouTubeAsset | None,
    ) -> dict[str, Any]:
        if self._budget_future is None:
            raise RuntimeError("source analysis budget was not initialized")
        plan = self._load_frozen_source_budget(source_id, source_sha256)
        if plan is None:
            plans = self._budget_future.result()
            plan = dict(plans[source_id])
            if candidate is not None and asset is not None:
                initial_id = self._initial_video_id_by_source.get(source_id)
                expected_duration = candidate.duration_seconds
                duration_drift = (
                    expected_duration is None
                    or abs(float(asset.duration_seconds) - float(expected_duration))
                    > max(30.0, float(asset.duration_seconds) * 0.10)
                )
                if initial_id != candidate.video_id or duration_drift:
                    plan = self._refresh_download_budget(
                        source_id,
                        candidate=candidate,
                        asset=asset,
                    )
            self._persist_frozen_source_budget(
                source_id,
                source_sha256,
                plan,
                origin="backend_budget_decision",
            )
            return plan
        with self._lock:
            self._plans[source_id] = dict(plan)
            self._append_event_locked(
                "analysis_budget_reused",
                source_id=source_id,
                source_sha256=source_sha256,
                analysis_mode=plan["analysis_mode"],
                max_shots=plan["max_shots"],
            )
        return plan

    def _source_ingestor(
        self,
        source_id: str,
        destination: Path,
        plan: Mapping[str, Any],
    ) -> RealSourceIngestor:
        if self._providers is None:
            raise RuntimeError("source analysis provider was not initialized")
        source = RealSourceInput(
            source_id,
            f"Source {int(source_id[-3:])}",
            f"inputs/{destination.name}",
        )
        target_duration = (
            self.base_request.target_duration
            if self.base_request is not None
            else self.args.target_duration
        )
        spec = RealMultiSourceProjectSpec(
            project_id="streaming-source-analysis",
            title=str(self.args.instruction).strip() or "Streaming source analysis",
            target_duration=float(target_duration),
            sources=(source,),
            narration_script_path="narration.txt",
            narration_audio_path="narration.wav",
            beats_path="visual_beats.json",
            routing_plan_path="visual_beat_source_routing.json",
        )
        return RealSourceIngestor(
            spec,
            project_root=self.output,
            output_root=self.output,
            backends=self._providers.production_backends,
            ffmpeg_path=self.ffmpeg,
            ffprobe_path=self.ffprobe,
            source_analysis_budgets={source_id: plan},
            asr_execution_lock=(
                None
                if getattr(self._providers.production_backends.asr_backend,
                           "supports_concurrent_transcription", False)
                else self._asr_execution_lock
            ),
        )

    def _frozen_source_budget_path(self, source_id: str) -> Path:
        return self.output / "sources" / source_id / "analysis_budget.json"

    def _load_frozen_source_budget(
        self,
        source_id: str,
        source_sha256: str,
    ) -> dict[str, Any] | None:
        """Load the budget bound to this exact verified source asset.

        Completed checkpoints created before the per-source budget sidecar was
        introduced are migrated from their integrity-checked stage state.  The
        materialized input hash prevents a reused source slot from borrowing a
        budget that belonged to different footage.
        """

        budget_path = self._frozen_source_budget_path(source_id)
        if budget_path.is_file():
            payload = load_json(budget_path)
            if not isinstance(payload, Mapping):
                raise RuntimeError(
                    f"frozen source-analysis budget is invalid: {source_id}"
                )
            identity = {
                key: value for key, value in payload.items() if key != "fingerprint"
            }
            if payload.get("fingerprint") != fingerprint(identity):
                raise RuntimeError(
                    f"frozen source-analysis budget integrity failed: {source_id}"
                )
            if payload.get("source_id") != source_id:
                raise RuntimeError(
                    f"frozen source-analysis budget identity failed: {source_id}"
                )
            if (
                payload.get("policy_version")
                != FROZEN_STREAMING_SOURCE_BUDGET_VERSION
            ):
                raise RuntimeError(
                    f"frozen source-analysis budget policy is unsupported: {source_id}"
                )
            if payload.get("source_sha256") != source_sha256:
                return None
            return self._validate_plans(
                [payload.get("plan")], [{"source_id": source_id}]
            )[source_id]

        state_path = self.output / "sources" / source_id / "stage_state.json"
        if not state_path.is_file():
            return None
        materialized = tuple(
            value
            for value in (self.output / "inputs").glob(f"{source_id}.*")
            if value.is_file()
        )
        if len(materialized) != 1 or sha256_file(materialized[0]) != source_sha256:
            return None
        state = load_json(state_path)
        if not isinstance(state, Mapping):
            return None
        state_identity = {
            key: value for key, value in state.items() if key != "fingerprint"
        }
        if (
            state.get("fingerprint") != fingerprint(state_identity)
            or state.get("source_id") != source_id
        ):
            return None
        config = state.get("analysis_config")
        if not isinstance(config, Mapping):
            return None
        legacy_plan = {
            "source_id": source_id,
            "analysis_mode": str(config.get("budget_decision") or ""),
            "max_shots": config.get("max_shots"),
            "reason": "preserved executed budget from completed source checkpoint",
        }
        try:
            plan = self._validate_plans(
                [legacy_plan], [{"source_id": source_id}]
            )[source_id]
        except (TypeError, ValueError):
            return None
        self._persist_frozen_source_budget(
            source_id,
            source_sha256,
            plan,
            origin="completed_checkpoint_migration",
        )
        return plan

    def _persist_frozen_source_budget(
        self,
        source_id: str,
        source_sha256: str,
        plan: Mapping[str, Any],
        *,
        origin: str,
    ) -> None:
        validated = self._validate_plans(
            [plan], [{"source_id": source_id}]
        )[source_id]
        path = self._frozen_source_budget_path(source_id)
        if path.is_file():
            existing = self._load_frozen_source_budget(source_id, source_sha256)
            if existing is None or existing != validated:
                raise RuntimeError(
                    f"source {source_id} analysis budget was already frozen for "
                    "different footage or execution settings"
                )
            return
        payload = {
            "schema_version": "1.0.0",
            "policy_version": FROZEN_STREAMING_SOURCE_BUDGET_VERSION,
            "source_id": source_id,
            "source_sha256": source_sha256,
            "plan": validated,
            "origin": origin,
        }
        payload["fingerprint"] = fingerprint(payload)
        write_json_atomic(path, payload)

    def _plan_initial_budgets(self) -> dict[str, dict[str, Any]]:
        if self._providers is None or self._provisional_request is None:
            raise RuntimeError("streaming source analysis provider is unavailable")
        self._providers.require_stage("production", "analyze")
        rows: list[dict[str, Any]] = []
        analysis_sources = self._provisional_request.sources[self.source_id_offset :]
        for analysis_index, source in enumerate(analysis_sources):
            if analysis_index < len(self.local_sources):
                path = self.local_sources[analysis_index]
                media = probe_video(path, str(self.ffprobe), landscape_only=True)
                duration: float | None = round(float(media["duration"]), 3)
                size = path.stat().st_size
            else:
                candidate = self._selection[
                    analysis_index - len(self.local_sources)
                ]
                duration = candidate.duration_seconds
                size = 1
            rows.append(
                {
                    "source_id": source.source_id,
                    "display_name": source.display_name,
                    "duration_seconds": duration,
                    "file_size_bytes": size,
                    "sha256": source.sha256,
                    "estimated_detected_shots": None,
                    "transcript_excerpts": [],
                    "analysis_completed": False,
                }
            )
        decision = dict(
            self._providers.planning_provider.decide_source_analysis_budget(
                self._provisional_request,
                sources=rows,
                material_context=self.material_context,
                effective_required_source_ids=(
                    self._provisional_request.required_source_ids
                ),
            )
        )
        plans = self._validate_plans(decision.get("plans"), rows)
        with self._lock:
            self._plans.update(plans)
            self._monitoring_summary = str(decision.get("monitoring_summary") or "")
            self._append_event_locked(
                "analysis_budget_ready",
                source_ids=list(plans),
            )
        return plans

    def _refresh_download_budget(
        self,
        source_id: str,
        *,
        candidate: YouTubeCandidate,
        asset: DownloadedYouTubeAsset,
    ) -> dict[str, Any]:
        if self._providers is None or self._provisional_request is None:
            raise RuntimeError("streaming source analysis provider is unavailable")
        row = {
            "source_id": source_id,
            "display_name": candidate.title,
            "duration_seconds": round(float(asset.duration_seconds), 3),
            "file_size_bytes": int(asset.byte_size),
            "sha256": asset.sha256,
            "estimated_detected_shots": None,
            "transcript_excerpts": [],
            "analysis_completed": False,
        }
        decision = dict(
            self._providers.planning_provider.decide_source_analysis_budget(
                self._provisional_request,
                sources=[row],
                material_context=self.material_context,
                effective_required_source_ids=(
                    self._provisional_request.required_source_ids
                ),
            )
        )
        plan = self._validate_plans(decision.get("plans"), [row])[source_id]
        with self._lock:
            self._plans[source_id] = plan
            self._append_event_locked(
                "analysis_budget_refreshed",
                source_id=source_id,
                video_id=candidate.video_id,
                reason="replacement_or_material_duration_drift",
            )
        return plan

    @staticmethod
    def _validate_plans(
        values: Any,
        source_rows: Sequence[Mapping[str, Any]],
    ) -> dict[str, dict[str, Any]]:
        if not isinstance(values, list):
            raise ValueError("streaming source analysis plans must be an array")
        expected = {str(value["source_id"]) for value in source_rows}
        plans: dict[str, dict[str, Any]] = {}
        for raw in values:
            if not isinstance(raw, Mapping):
                raise ValueError("streaming source analysis plan must be an object")
            source_id = str(raw.get("source_id") or "")
            mode = str(raw.get("analysis_mode") or "")
            max_shots = int(raw.get("max_shots") or 0)
            reason = str(raw.get("reason") or "").strip()
            if (
                source_id not in expected
                or source_id in plans
                or mode not in {"full", "bounded_uniform"}
                or not 24 <= max_shots <= 240
                or not reason
            ):
                raise ValueError(f"invalid streaming source analysis plan: {source_id}")
            plans[source_id] = {
                "source_id": source_id,
                "analysis_mode": mode,
                "max_shots": max_shots,
                "reason": reason,
            }
        if set(plans) != expected:
            raise ValueError("streaming source analysis plans do not cover every slot")
        return plans

    def _build_provisional_request(
        self,
        selected: Sequence[YouTubeCandidate],
    ) -> AutonomousEditRequest:
        if self.base_request is not None:
            sources = list(self.base_request.sources)
            for index, candidate in enumerate(
                selected, self.source_id_offset + 1
            ):
                source_id = f"source_{index:03d}"
                path = (
                    self.args.youtube_assets_dir
                    / f"pending_{candidate.video_id}.mp4"
                ).resolve()
                placeholder = hashlib.sha256(
                    f"{source_id}|{path}".encode("utf-8")
                ).hexdigest()
                sources.append(
                    AutonomousSourceRequest(
                        source_id=source_id,
                        source_path=str(path),
                        portable_path=f"inputs/{source_id}.mp4",
                        sha256=placeholder,
                        file_size=1,
                        display_name=candidate.title or f"Source {index}",
                    )
                )
            return replace(self.base_request, sources=tuple(sources))

        sources: list[AutonomousSourceRequest] = []
        descriptors: list[tuple[Path, str]] = [
            (path, path.stem) for path in self.local_sources
        ]
        descriptors.extend(
            (
                (self.args.youtube_assets_dir / f"pending_{candidate.video_id}.mp4").resolve(),
                candidate.title,
            )
            for candidate in selected
        )
        for index, (path, display_name) in enumerate(descriptors, 1):
            source_id = f"source_{index:03d}"
            placeholder = hashlib.sha256(
                f"{source_id}|{path}".encode("utf-8")
            ).hexdigest()
            sources.append(
                AutonomousSourceRequest(
                    source_id=source_id,
                    source_path=str(path),
                    portable_path=f"inputs/{source_id}{path.suffix.casefold()}",
                    sha256=placeholder,
                    file_size=(path.stat().st_size if path.is_file() else 1),
                    display_name=display_name or f"Source {index}",
                )
            )
        required = (
            tuple(value.source_id for value in sources)
            if self.args.source_usage_policy in {"cover_all", "balanced"}
            else ()
        )
        return AutonomousEditRequest(
            project_id="streaming-source-analysis",
            instruction=self.args.instruction,
            target_duration=float(self.args.target_duration),
            language=self.args.language,
            style=self.args.style,
            mode="production",
            sources=tuple(sources),
            overrides={
                "script": None,
                "beats": None,
                "routing_plan": None,
                "narration_audio": None,
            },
            override_sha256s={
                "script": None,
                "beats": None,
                "routing_plan": None,
                "narration_audio": None,
            },
            source_usage_policy=self.args.source_usage_policy,
            material_feedback_policy=self.args.material_feedback_policy,
            material_feedback_max_rounds=self.args.material_feedback_max_rounds,
            script_anchor_claims=self.script_anchor_claims,
            frozen_required_source_ids=required,
        )

    def _append_event_locked(self, event: str, **details: Any) -> None:
        self._events.append(
            {
                "event": event,
                "at": datetime.now(timezone.utc).isoformat(),
                **details,
            }
        )
        self._write_audit_locked("running" if not self._closed else "finishing")

    def _write_audit_locked(self, status: str) -> None:
        payload: dict[str, Any] = {
            "schema_version": "1.0.0",
            "policy_version": STREAMING_SOURCE_ANALYSIS_POLICY_VERSION,
            "created_at": self._created_at,
            "status": status,
            "source_serial_execution": self.source_analysis_workers == 1,
            "source_analysis_workers": self.source_analysis_workers,
            "frame_prepare_workers": self.frame_prepare_workers,
            "asr_serialized_across_sources": True,
            "per_source_asr_vlm_parallel": True,
            "source_id_offset": self.source_id_offset,
            "supplemental": self.base_request is not None,
            "selected_video_ids": [value.video_id for value in self._selection],
            "queued_source_ids": sorted(
                set(self._futures) | {row["source_id"] for row in self._resumed_source_order}
            ),
            "completed_source_ids": sorted(self._completed_source_ids),
            "plans": [self._plans[key] for key in sorted(self._plans)],
            "monitoring_summary": self._monitoring_summary,
            "final_request_fingerprint": self._final_request_fingerprint,
            "events": list(self._events),
        }
        payload["fingerprint"] = fingerprint(payload)
        write_json_atomic(self.audit_path, payload)


def _load_or_create_request(
    args: argparse.Namespace,
    output: Path,
    *,
    ffmpeg: Path,
    ffprobe: Path,
) -> AutonomousEditRequest:
    path = output / "request.json"
    if path.is_file():
        existing = load_autonomous_artifact(path, AutonomousEditRequest)
        selected = getattr(args, "required_source_id", None)
        if selected is None:
            return existing
        validated = _apply_required_source_selection(existing, selected)
        if validated.fingerprint != existing.fingerprint:
            raise ValueError(
                "existing autonomous request required source contract differs "
                "from --required-source-id"
            )
        return existing
    if args.command not in {"run", "analyze"}:
        raise FileNotFoundError(f"autonomous request does not exist: {path}")
    requested_authoring_mode = getattr(args, "narration_authoring_mode", None)
    setattr(
        args,
        "_narration_authoring_mode_explicit",
        requested_authoring_mode is not None,
    )
    authoring_mode = resolve_narration_authoring_mode(
        str(args.language),
        requested_authoring_mode,
        explicit_script=args.script is not None,
    )
    args.narration_authoring_mode = authoring_mode
    resumable_draft = _load_resumable_youtube_draft(args, output)
    if (
        output.exists()
        and resumable_draft is None
        and not _new_output_is_request_retry_safe(output)
    ):
        raise ValueError("new autonomous output directory must be empty")
    script_override = args.script
    script_anchors = list(args.script_anchor)
    draft_queries: tuple[str, ...] = ()
    if args.material_feedback_policy == "adaptive" and script_override is None:
        if not args.instruction.strip():
            raise ValueError("adaptive initial drafting requires a non-empty instruction")
        if resumable_draft is not None:
            script_override, resumed_anchors, draft_queries = resumable_draft
            script_anchors.extend(resumed_anchors)
            script_anchors = list(
                dict.fromkeys(
                    value.strip() for value in script_anchors if value.strip()
                )
            )
        else:
            output.mkdir(parents=True, exist_ok=True)
            backend = _youtube_query_backend(args, output, ffmpeg, ffprobe)
            draft_provider = StructuredAutonomousPlanningProvider(backend)
            research_context = _prepare_realtime_knowledge(args, output, backend)
            if research_context is not None:
                draft_provider.set_research_context(research_context)
            draft_input = {
                "instruction": args.instruction,
                "target_duration": args.target_duration,
                "language": args.language,
                "style": args.style,
                "max_youtube_queries": args.youtube_max_queries,
                "narration_authoring_mode": authoring_mode,
            }
            if research_context is not None:
                draft_input["external_research_context"] = research_context
            provider_input = {
                key: value
                for key, value in draft_input.items()
                if key not in {"narration_authoring_mode", "external_research_context"}
            }
            try:
                draft, used_authoring_mode, fallback_reason = (
                    _generate_initial_draft_with_mode(
                        draft_provider,
                        provider_input,
                        requested_mode=authoring_mode,
                    )
                )
            except NarrationAssuranceError as exc:
                failure_artifact = {
                    "schema_version": "1.0.0",
                    "stage": "initial_narration_authoring",
                    "status": "failed",
                    "failure_reason": exc.reason,
                    "authoring_mode_requested": authoring_mode,
                    "model_input": draft_input,
                    "provider": dict(draft_provider.identity()),
                    "failed_result": dict(exc.result),
                }
                failure_artifact["fingerprint"] = fingerprint(failure_artifact)
                write_json_atomic(
                    output / "initial_narration_failure.json",
                    failure_artifact,
                )
                raise
            script_override = output / "initial_script.txt"
            _write_text_atomic(script_override, str(draft["script"]).strip() + "\n")
            script_anchors.extend(str(value) for value in draft["script_anchor_claims"])
            script_anchors = list(dict.fromkeys(value.strip() for value in script_anchors if value.strip()))
            draft_queries = tuple(str(value) for value in draft["youtube_queries"])
            audits = list(getattr(backend, "audit_records", ()))
            draft_artifact = {
                "schema_version": "1.0.0",
                "stage": "initial_draft",
                "decision_owner": "backend_llm",
                "provider": dict(draft_provider.identity()),
                "spoken_style_policy_version": SPOKEN_STYLE_POLICY_VERSION,
                "model_input": draft_input,
                "model_response": draft,
                "authoring_mode_requested": authoring_mode,
                "authoring_mode_used": used_authoring_mode,
                "fallback_used": fallback_reason is not None,
                "fallback_reason": fallback_reason,
                "decision_audit": dict(audits[-1]) if audits else None,
                "script_path": str(script_override),
            }
            draft_artifact["fingerprint"] = fingerprint(draft_artifact)
            write_json_atomic(output / "initial_draft.json", draft_artifact)
            if isinstance(draft.get("narration_authoring"), Mapping):
                _write_v1_narration_sidecars(
                    output,
                    dict(draft["narration_authoring"]),
                )
    elif script_override is None and getattr(args, "realtime_research", "auto") != "off":
        # The transcript-led path also branches before its later first writing call.
        backend = _youtube_query_backend(args, output, ffmpeg, ffprobe)
        _prepare_realtime_knowledge(args, output, backend)
    sources = list(args.source)
    youtube_enabled = bool(args.youtube_search or args.youtube_download)
    analysis_overlap: _DownloadReadySourceAnalysis | None = None
    if youtube_enabled:
        explicit_acquisition_queries = tuple(args.youtube_query or draft_queries)
        initial_acquisition_args = _args_with_initial_acquisition_capacity(
            args,
            explicit_acquisition_queries,
        )
        recovered_analysis_paths = (
            source_analysis_paths_after_failed_acquisition(output)
            if args.youtube_download and not (output / "request.json").is_file()
            else ()
        )
        completed_handoff = None
        if recovered_analysis_paths:
            completed_handoff = {
                "status": "recovered_frozen_source_analysis",
                "verified_paths": [str(value) for value in recovered_analysis_paths],
            }
            write_json_atomic(
                output / "web_acquisition" / "youtube_pipeline_handoff.json",
                {
                    "schema_version": "1.0.0",
                    "status": "recovered_frozen_source_analysis",
                    "decision_owner": "pipeline",
                    "verified_paths": [str(value) for value in recovered_analysis_paths],
                    "codex_required": False,
                    "next_stage": "request_creation",
                },
            )
        elif (
            args.youtube_download
            and not (output / "request.json").is_file()
            and (
                _is_pre_request_analysis_resume(output)
                or _is_interrupted_pre_request_analysis_resume(output)
            )
        ):
            completed_handoff = _sync_completed_youtube_acquisition(output)
        if completed_handoff is not None:
            # Download completion is already integrity checked by the handoff.
            # Re-freeze the request around those exact files, then let a normal
            # ``resume`` reuse every completed per-source analysis checkpoint.
            sources.extend(
                Path(value)
                for value in completed_handoff.get("verified_paths", ())
            )
        elif args.youtube_download:
            analysis_overlap = _DownloadReadySourceAnalysis(
                initial_acquisition_args,
                output=output,
                ffmpeg=ffmpeg,
                ffprobe=ffprobe,
                local_sources=tuple(Path(value) for value in sources),
                script_anchor_claims=script_anchors,
            )
        if completed_handoff is None:
            try:
                acquisition = _acquire_youtube_for_args(
                    initial_acquisition_args,
                    output=output,
                    ffmpeg=ffmpeg,
                    ffprobe=ffprobe,
                    download=bool(args.youtube_download),
                    explicit_queries=explicit_acquisition_queries,
                    minimum_selection_count=int(
                        initial_acquisition_args.youtube_initial_min_downloads
                    ),
                    selection_ready_callback=(
                        analysis_overlap.selection_ready if analysis_overlap else None
                    ),
                    asset_ready_callback=(
                        analysis_overlap.asset_ready if analysis_overlap else None
                    ),
                )
            except Exception:
                if analysis_overlap is not None:
                    analysis_overlap.abort()
                raise
            if analysis_overlap is not None:
                analysis_overlap.finish(
                    expected_download_count=len(acquisition.downloads)
                )
            sources.extend(acquisition.downloaded_paths)
        elif not sources:
            raise RuntimeError(
                "completed pre-request acquisition contains no verified source paths"
            )
    if not sources:
        if youtube_enabled and not args.youtube_download:
            raise ValueError(
                "run/analyze YouTube search found candidates but --youtube-download was not set; "
                "add --youtube-download or provide at least one --source"
            )
        raise ValueError(
            "run/analyze requires at least one --source or --youtube-download"
        )
    request = create_autonomous_request(
        sources,
        instruction=args.instruction,
        target_duration=args.target_duration,
        language=args.language,
        style=args.style,
        mode="production",
        source_usage_policy=args.source_usage_policy,
        material_feedback_policy=args.material_feedback_policy,
        material_feedback_max_rounds=args.material_feedback_max_rounds,
        script_anchor_claims=script_anchors,
        overrides={
            "script": script_override,
            "beats": args.beats,
            "routing_plan": args.routing_plan,
            "narration_audio": args.narration_audio,
        },
    )
    request = _apply_required_source_selection(
        request,
        getattr(args, "required_source_id", None),
    )
    if analysis_overlap is not None:
        analysis_overlap.bind_final_request(request)
    return request


def _realtime_search_key_file(args: argparse.Namespace) -> str | None:
    from auto_video.web_search.gen_searcher import default_serper_key_file
    path = getattr(args, "realtime_search_api_key_file", None) or default_serper_key_file()
    return str(path) if path is not None else None


def _realtime_search_browser(args: argparse.Namespace) -> Path | None:
    explicit = getattr(args, "youtube_browser_executable", None)
    if explicit:
        return Path(explicit)
    configured = os.environ.get("PLAYWRIGHT_CHROMIUM_EXECUTABLE", "").strip()
    if configured:
        return Path(configured)
    return None


def _prepare_realtime_knowledge(
    args: argparse.Namespace, output: Path, backend: Any,
) -> Mapping[str, Any] | None:
    mode = getattr(args, "realtime_research", "auto")
    if mode == "off":
        return None
    config_path = getattr(args, "cliproxy_config", None) or _runtime_cliproxy_config()
    if config_path is None:
        raise ValueError("real-time knowledge routing requires a local CLIProxy config for Astra")
    # This branch is deliberately independent of the main pipeline's transport.
    # Never spend Tailscale quota, or let the writer's Sol fallback choose the route.
    with _cliproxy_provider_environment(config_path, ROUTER_MODEL):
        research_backend = OpenAICompatibleStructuredBackend(
            OpenAICompatibleInferenceConfig(
                base_url=os.environ["LLM_BASE_URL"],
                api_key=os.environ["LLM_API_KEY"],
                model=ROUTER_MODEL,
                api_mode="responses",
                max_retries=3,
                timeout_seconds=float(getattr(args, "cliproxy_timeout_seconds", 200.0)),
            ),
            request_limiter=getattr(backend, "request_limiter", None),
        )
    # Research must tolerate the same transient transport failures as the main
    # writer. Persist every actual attempt (including failures) across resumes.
    if callable(getattr(research_backend, "register_request_hooks", None)):
        from auto_video.web_search.realtime_research import _read_checked, _seal
        audit_path = output / REALTIME_RESEARCH_DIRECTORY / "api_calls.json"
        previous = _read_checked(audit_path)["attempts"] if audit_path.exists() else []
        audit_lock = threading.RLock()
        def checkpoint_research_calls() -> None:
            with audit_lock:
                write_json_atomic(audit_path, _seal({"schema_version": "1.0.0",
                    "model": ROUTER_MODEL,
                    "attempts": [*previous, *list(research_backend.audit_records)]}))
        research_backend.register_request_hooks(audit_callback=checkpoint_research_calls)
    deadline = getattr(args, "realtime_deadline_control", None)
    if deadline:
        from auto_video.web_search.research_deadline import assert_before_deadline
        original_infer = research_backend.infer_json
        def guarded_infer(**kwargs: Any) -> Any:
            assert_before_deadline(deadline)
            return original_infer(**kwargs)
        research_backend.infer_json = guarded_infer
    return prepare_realtime_research(
        output_dir=output,
        instruction=args.instruction,
        language=args.language,
        style=args.style,
        backend=research_backend,
        route_backend=research_backend,
        mode=mode,
        youtube_config=YouTubeAcquisitionConfig(browser_executable=_realtime_search_browser(args),
                                               search_page_timeout_seconds=40.0, timeout_seconds=40.0),
        config=ResearchConfig(
            search_provider=getattr(args, "realtime_search_provider", "gen-searcher"),
            api_key_env=getattr(args, "realtime_search_api_key_env", "SERPER_API_KEY"),
            api_key_file=_realtime_search_key_file(args),
        ),
    )


def _new_output_is_request_retry_safe(output: Path) -> bool:
    """Allow only the empty ASR bootstrap directory left before request creation.

    Initial adaptive drafting asks the production backend bundle for its semantic
    inference backend.  Building that bundle also constructs the selected ASR
    backend, whose work directory is created eagerly.  If Sol drafting then
    fails before either draft artifact is committed, a retry must not mistake
    that empty, pipeline-owned directory for an existing autonomous run.

    This exception is intentionally narrow: unknown entries, symlinks, files,
    and even a non-empty ``asr_work`` directory remain fail-closed so request
    creation can never overwrite meaningful or unaudited state.
    """

    try:
        entries = tuple(output.iterdir())
    except OSError:
        return False
    if not entries:
        return True
    marker = output / MODEL_ROUTES_MARKER_NAME
    if marker in entries:
        _active_model_routes(output)
        entries = tuple(entry for entry in entries if entry != marker)
    if not entries:
        return True
    research_root = output / REALTIME_RESEARCH_DIRECTORY
    if research_root in entries:
        if not research_retry_directory_safe(research_root):
            return False
        entries = tuple(entry for entry in entries if entry != research_root)
    if not entries:
        return True
    if len(entries) != 1:
        return False
    asr_work = entries[0]
    if (
        asr_work.name != "asr_work"
        or asr_work.is_symlink()
        or not asr_work.is_dir()
    ):
        return False
    try:
        return not any(asr_work.iterdir())
    except OSError:
        return False


def _active_model_routes(output: Path) -> str | None:
    path = output / MODEL_ROUTES_MARKER_NAME
    if not path.is_file():
        return None
    payload = json.loads(path.read_text(encoding="utf-8-sig"))
    if payload != {
        "schema_version": "1.0.0",
        "policy_version": EDITORIAL_MODEL_ROUTES_VERSION,
    }:
        raise ValueError("unsupported or changed model routes marker")
    return EDITORIAL_MODEL_ROUTES_VERSION


def _initialize_model_routes(args: argparse.Namespace, output: Path) -> None:
    if _active_model_routes(output) is not None or args.command not in {"run", "analyze"}:
        return
    if output.exists() and any(output.iterdir()):
        return  # Existing runs retain their frozen provider routes.
    if _resolved_inference_provider(args) not in {"cliproxy", "tailscale_relay"}:
        return
    write_json_atomic(
        output / MODEL_ROUTES_MARKER_NAME,
        {"schema_version": "1.0.0", "policy_version": EDITORIAL_MODEL_ROUTES_VERSION},
    )


def _load_resumable_youtube_draft(
    args: argparse.Namespace, output: Path
) -> tuple[Path, tuple[str, ...], tuple[str, ...]] | None:
    """Recover an initial draft only for the same incomplete acquisition.

    Search can fail before the download-completeness checkpoint exists. The
    search-attempt audit is therefore also a valid, fail-closed indication that
    the persisted Sol draft belongs to an interrupted acquisition.
    """

    completeness_path = (
        output / "web_acquisition" / "youtube_download_completeness.json"
    )
    search_attempts_path = (
        output / "web_acquisition" / "youtube_search_attempts.json"
    )
    draft_path = output / "initial_draft.json"
    script_path = output / "initial_script.txt"
    if not (draft_path.is_file() and script_path.is_file()):
        return None
    incomplete_acquisition = False
    if completeness_path.is_file():
        completeness = json.loads(
            completeness_path.read_text(encoding="utf-8-sig")
        )
        incomplete_acquisition = (
            completeness.get("complete") is False
            or _is_pre_request_analysis_resume(output)
            or _is_interrupted_pre_request_analysis_resume(output)
        )
    elif search_attempts_path.is_file():
        search_attempts = json.loads(
            search_attempts_path.read_text(encoding="utf-8-sig")
        )
        from auto_video.web_search.recovery import is_pre_download_initialization_failure

        incomplete_acquisition = (
            search_attempts.get("complete") is False
            or is_pre_download_initialization_failure(output)
            or _is_in_progress_pre_request_acquisition(output)
        )
    if not incomplete_acquisition:
        return None
    artifact = json.loads(draft_path.read_text(encoding="utf-8-sig"))
    model_input = dict(artifact.get("model_input") or {})
    model_response = dict(artifact.get("model_response") or {})
    if isinstance(model_input.get("external_research_context"), Mapping):
        if model_input["external_research_context"] != load_research_context(
            output, instruction=args.instruction,
        ):
            raise ValueError("resumable narration research context changed")
    persisted_authoring_mode = str(
        artifact.get("authoring_mode_requested")
        or model_input.get("narration_authoring_mode")
        or LEGACY_MODE
    )
    current_authoring_mode = str(
        getattr(args, "narration_authoring_mode", LEGACY_MODE) or LEGACY_MODE
    )
    if persisted_authoring_mode != current_authoring_mode:
        if bool(getattr(args, "_narration_authoring_mode_explicit", False)):
            raise ValueError(
                "incomplete YouTube acquisition uses a different narration "
                "authoring mode; initial draft reuse refused"
            )
        args.narration_authoring_mode = persisted_authoring_mode
    expected = {
        "instruction": str(args.instruction).strip(),
        "target_duration": int(args.target_duration),
        "language": str(args.language),
        "style": str(args.style),
        "narration_authoring_mode": persisted_authoring_mode,
    }
    actual = {
        "instruction": str(model_input.get("instruction") or "").strip(),
        "target_duration": int(model_input.get("target_duration") or 0),
        "language": str(model_input.get("language") or ""),
        "style": str(model_input.get("style") or ""),
        "narration_authoring_mode": str(
            model_input.get("narration_authoring_mode") or LEGACY_MODE
        ),
    }
    if actual != expected:
        raise ValueError(
            "incomplete YouTube acquisition belongs to a different task; "
            "initial draft reuse refused"
        )
    script_text = script_path.read_text(encoding="utf-8-sig").strip()
    if not script_text:
        raise ValueError("resumable initial script is empty")
    spoken_audit = audit_spoken_style(
        spoken_style_rows_from_script(script_text, str(args.language)),
        language=str(args.language),
    )
    if not bool(spoken_audit["gate_passed"]):
        raise ValueError(
            "resumable initial draft fails the current spoken-style policy; "
            "old draft reuse refused: "
            + "; ".join(spoken_style_issues(spoken_audit))
        )
    anchors = tuple(
        str(value).strip()
        for value in model_response.get("script_anchor_claims", ())
        if str(value).strip()
    )
    scaffold_anchors = tuple(
        value
        for value in anchors
        if {
            "editorial_disclaimer",
            "program_roadmap",
        }.intersection(opening_editorial_scaffolding_families(value))
    )
    # Template-like opening language is an advisory signal, not authority to
    # reject or rewrite a persisted draft.  It may, however, be omitted from the
    # immutable anchor contract so the evidence-aware planner remains free to
    # improve that wording later.
    scaffold_anchor_set = set(scaffold_anchors)
    anchors = tuple(value for value in anchors if value not in scaffold_anchor_set)
    queries = tuple(
        str(value).strip()
        for value in model_response.get("youtube_queries", ())
        if str(value).strip()
    )
    if not queries:
        raise ValueError("resumable initial draft contains no YouTube queries")
    return script_path, anchors, queries


def _is_in_progress_pre_request_acquisition(output: Path) -> bool:
    """Recognize an interrupted download after selection but before completeness.

    The completeness artifact is written when a bounded download round returns.
    A process can therefore be interrupted while verified assets are already
    arriving and source analysis is running, before that artifact exists.  The
    exact cached selection and matching overlap audit provide a fail-closed
    identity for resuming the same acquisition in the same output directory.
    """

    return is_in_progress_pre_request_acquisition(output)


def _is_interrupted_pre_request_analysis_resume(output: Path) -> bool:
    """Recognize complete downloads interrupted before overlap analysis finished."""
    return is_interrupted_source_analysis_resume(output)


def _is_pre_request_analysis_resume(output: Path) -> bool:
    """Recognize an audited source-analysis failure after complete acquisition."""
    if (output / "request.json").exists():
        return False
    completeness_path = (
        output / "web_acquisition" / "youtube_download_completeness.json"
    )
    overlap_path = output / "source_analysis_overlap.json"
    if not completeness_path.is_file() or not overlap_path.is_file():
        return False
    try:
        completeness = json.loads(
            completeness_path.read_text(encoding="utf-8-sig")
        )
        overlap = json.loads(overlap_path.read_text(encoding="utf-8-sig"))
    except (OSError, TypeError, json.JSONDecodeError):
        return False
    selected = tuple(
        str(value)
        for value in completeness.get("final_selected_video_ids", ())
        if str(value)
    )
    downloaded = tuple(
        str(value)
        for value in completeness.get("final_downloaded_video_ids", ())
        if str(value)
    )
    queued = {
        str(value) for value in overlap.get("queued_source_ids", ()) if str(value)
    }
    completed = {
        str(value) for value in overlap.get("completed_source_ids", ()) if str(value)
    }
    failed_event = any(
        isinstance(row, Mapping) and row.get("event") == "overlap_failed"
        for row in overlap.get("events", ())
    )
    return bool(
        completeness.get("complete") is True
        and selected
        and selected == downloaded
        and len(queued) == len(selected)
        and completed < queued
        and failed_event
    )


SOURCE_MEDIA_REPLACEMENT_MAX_ROUNDS = 32
_GENERIC_SOURCE_REPLACEMENT_QUERY = re.compile(
    r"^source\s+\d+\s+(?:documentary\s+)?footage$",
    flags=re.IGNORECASE,
)


def _pending_source_media_replacements(
    output: Path,
    request: AutonomousEditRequest,
) -> tuple[str, ...]:
    pending: list[str] = []
    for source in request.sources:
        path = output / "sources" / source.source_id / "source_unavailable.json"
        if not path.is_file():
            continue
        try:
            row = load_json(path)
        except Exception:
            continue
        if (
            isinstance(row, Mapping)
            and row.get("replacement_required") is True
            and row.get("reason") in {
                "undecodable_video_stream",
                "vlm_content_policy_exhausted",
            }
            and row.get("source_id") == source.source_id
            and row.get("video_sha256") == source.sha256
        ):
            pending.append(source.source_id)
    return tuple(pending)


def _source_replacement_query_context(
    output: Path,
    source: AutonomousSourceRequest,
) -> tuple[tuple[str, ...], str]:
    video_id = _youtube_video_id_from_path(source.source_path)
    manifests = [
        *output.rglob("youtube_candidate_selection.json"),
        *output.rglob("youtube_clipto_manifest.json"),
    ]
    for manifest_path in sorted(
        manifests,
        key=lambda value: value.stat().st_mtime,
        reverse=True,
    ):
        try:
            manifest = load_json(manifest_path)
        except Exception:
            continue
        if not isinstance(manifest, Mapping):
            continue
        for key in ("selected", "candidates"):
            rows = manifest.get(key, ())
            if not isinstance(rows, list):
                continue
            for row in rows:
                if not isinstance(row, Mapping) or row.get("video_id") != video_id:
                    continue
                queries = tuple(
                    str(value).strip()
                    for value in row.get("matched_queries", ())
                    if str(value).strip()
                    and not _GENERIC_SOURCE_REPLACEMENT_QUERY.fullmatch(
                        str(value).strip()
                    )
                )
                title = str(row.get("title") or source.display_name).strip()
                if queries:
                    return queries, title
    # A generic source slot is not a semantic description. Feeding “Source 6
    # documentary footage” back into search preserves the subject of whatever
    # unrelated asset happened to occupy that slot. An empty query set delegates
    # the replacement to the configured LLM query planner using the project brief.
    return (), source.display_name


def _commit_source_media_replacement(
    output: Path,
    request: AutonomousEditRequest,
    *,
    source_id: str,
    replacement_path: Path,
    acquisition_output: Path,
    selected: Sequence[YouTubeCandidate],
) -> AutonomousEditRequest:
    source_by_id = {value.source_id: value for value in request.sources}
    if source_id not in source_by_id:
        raise ValueError(f"replacement source is not in request: {source_id}")
    replacement = replacement_path.expanduser().resolve()
    if not replacement.is_file():
        raise FileNotFoundError(replacement)
    digest = sha256_file(replacement)
    if any(
        value.source_id != source_id
        and (
            value.sha256 == digest
            or os.path.normcase(value.source_path)
            == os.path.normcase(str(replacement))
        )
        for value in request.sources
    ):
        raise RuntimeError("source replacement duplicated another request source")

    prior_rounds = tuple(
        (output / "source_replacements").glob(f"round_*_{source_id}")
    )
    if len(prior_rounds) >= SOURCE_MEDIA_REPLACEMENT_MAX_ROUNDS:
        raise RuntimeError(
            f"source media replacement exhausted for {source_id}"
        )
    revision = (
        output
        / "source_replacements"
        / f"round_{len(prior_rounds) + 1:03d}_{source_id}"
    )
    failure_audit = load_json(
        output / "sources" / source_id / "source_unavailable.json"
    )
    replacement_reason = str(failure_audit.get("reason") or "")
    if replacement_reason not in {
        "undecodable_video_stream",
        "vlm_content_policy_exhausted",
    }:
        raise RuntimeError("source replacement lacks an accepted failure reason")
    revision.mkdir(parents=True, exist_ok=False)
    write_autonomous_artifact(revision / "request.before.json", request)
    old_source = source_by_id[source_id]
    new_source = AutonomousSourceRequest(
        source_id=source_id,
        source_path=str(replacement),
        portable_path=old_source.portable_path,
        sha256=digest,
        file_size=replacement.stat().st_size,
        display_name=old_source.display_name,
    )
    updated = replace(
        request,
        sources=tuple(
            new_source if value.source_id == source_id else value
            for value in request.sources
        ),
    )
    write_autonomous_artifact(revision / "request.after.json", updated)

    source_root = output / "sources" / source_id
    if source_root.is_dir():
        source_root.replace(revision / "source_checkpoint.before")
    for staged in (output / "inputs").glob(f"{source_id}.*"):
        if staged.is_file():
            staged.replace(revision / f"input.before{staged.suffix.casefold()}")
    evidence_path = output / "source_evidence" / f"{source_id}.json"
    if evidence_path.is_file():
        evidence_path.replace(revision / "source_evidence.before.json")
    for name in (
        "agent_run_manifest.json",
        "agent_repair_history.json",
        "evidence_capacity_repair_history.json",
    ):
        path = output / name
        if path.is_file():
            path.replace(revision / name)

    transaction = {
        "schema_version": "1.0.0",
        "status": "committed",
        "source_id": source_id,
        "reason": replacement_reason,
        "prior_source": old_source.to_dict(),
        "replacement_source": new_source.to_dict(),
        "prior_request_fingerprint": request.fingerprint,
        "request_fingerprint": updated.fingerprint,
        "acquisition_output": str(acquisition_output),
        "selected": [value.to_dict() for value in selected],
        "consumes_material_feedback_round": False,
    }
    transaction["fingerprint"] = fingerprint(transaction)
    write_json_atomic(revision / "replacement.transaction.json", transaction)
    write_autonomous_artifact(output / "request.json", updated)
    return updated


def _resume_agent_after_request_change(
    args: argparse.Namespace,
    request: AutonomousEditRequest,
    *,
    output: Path,
    ffmpeg: Path,
    ffprobe: Path,
    previous: AutonomousMultiSourceAgent,
) -> AutonomousMultiSourceAgent:
    return AutonomousMultiSourceAgent(
        request,
        output,
        providers=_production_providers(args, request, output, ffmpeg, ffprobe),
        ffmpeg_path=ffmpeg,
        ffprobe_path=ffprobe,
        allow_drawtext_fallback=bool(
            getattr(args, "allow_drawtext_fallback", False)
        ),
        render_config={"width": args.width, "height": args.height, "fps": args.fps},
        protect_completed_generation=False,
        sol_max_concurrent_requests=_shared_structured_request_limiter(args).max_concurrent_requests,
        structured_request_limiter=_shared_structured_request_limiter(args),
        material_acquisition_authorized=(
            bool(getattr(args, "youtube_download", False))
            or bool(getattr(args, "material_auto_download", False))
        ),
        material_feedback_max_rounds=previous.material_feedback_max_rounds,
        chapter_transition_cards_enabled=bool(
            getattr(previous, "chapter_transition_cards_enabled", False)
        ),
        background_music_enabled=bool(
            getattr(previous, "background_music_enabled", False)
        ),
        background_music_acquisition_config=getattr(
            previous, "background_music_acquisition_config", None
        ),
        foley_enabled=bool(getattr(previous, "foley_enabled", False)),
        slow_motion_enabled=bool(
            getattr(previous, "slow_motion_enabled", False)
        ),
    )


def _acquire_source_media_replacement(
    args: argparse.Namespace,
    request: AutonomousEditRequest,
    *,
    source_id: str,
    output: Path,
    ffmpeg: Path,
    ffprobe: Path,
) -> AutonomousEditRequest:
    if not bool(getattr(args, "youtube_download", False)):
        raise RuntimeError(
            "unusable downloaded source requires --youtube-download authorization"
        )
    source = next(value for value in request.sources if value.source_id == source_id)
    failure_audit = load_json(output / "sources" / source_id / "source_unavailable.json")
    replacement_reason = str(failure_audit.get("reason") or "")
    queries, original_title = _source_replacement_query_context(output, source)
    # Reusing the rejected asset's narrow query after a content-policy failure
    # can alternate forever among near-identical uploads of the same scene.
    # Delegate back to the project brief in that case; the selector still has
    # to satisfy the normal visual relevance and verification gates.
    explicit_queries = () if replacement_reason == "vlm_content_policy_exhausted" else queries[:1]
    sequence = 1 + len(
        tuple((output / "source_replacements").glob(f"round_*_{source_id}"))
    )
    acquisition_output = (
        output / "source_replacement_acquisition" / f"round_{sequence:03d}_{source_id}"
    )
    replacement_args = argparse.Namespace(**vars(args))
    if explicit_queries:
        replacement_args.instruction = (
            request.instruction
            + "\nReplace the unusable download with one equally relevant video for: "
            + original_title
        )
    else:
        anchors = ", ".join(request.script_anchor_claims)
        replacement_args.instruction = (
            request.instruction
            + "\nFind one replacement source whose visuals directly support this "
            "project. Ignore the unusable source's old subject when it conflicts "
            "with the project. Choose policy-safe, non-sensitive documentary "
            "coverage when the prior source was rejected by visual safety checks."
            + ("\nVisual anchors: " + anchors if anchors else "")
        )
    replacement_args.youtube_query = list(explicit_queries)
    replacement_args.youtube_max_queries = 1
    replacement_args.youtube_max_downloads = 1
    replacement_args.youtube_initial_min_downloads = 1
    retired_video_ids, retired_hashes = _audited_source_replacement_exclusions(output)
    current_video_ids = tuple(
        value
        for value in (
            _youtube_video_id_from_path(item.source_path) for item in request.sources
        )
        if value
    )
    excluded_ids = tuple(
        dict.fromkeys(current_video_ids + tuple(sorted(retired_video_ids)))
    )
    acquisition = _acquire_youtube_for_args(
        replacement_args,
        output=acquisition_output,
        ffmpeg=ffmpeg,
        ffprobe=ffprobe,
        download=True,
        explicit_queries=explicit_queries,
        excluded_video_ids=excluded_ids,
        deduplicate_against_source_paths=tuple(
            value.source_path for value in request.sources
        ),
        deduplicate_against_source_sha256s=tuple(
            value.sha256 for value in request.sources
        ) + tuple(sorted(retired_hashes)),
        minimum_selection_count=1,
    )
    if len(acquisition.downloaded_paths) != 1:
        raise RuntimeError("source replacement did not return exactly one verified video")
    return _commit_source_media_replacement(
        output,
        request,
        source_id=source_id,
        replacement_path=acquisition.downloaded_paths[0],
        acquisition_output=acquisition_output,
        selected=acquisition.selected,
    )


def _audited_source_replacement_exclusions(
    output: Path,
) -> tuple[frozenset[str], frozenset[str]]:
    """Return every signed historical replacement video ID and media hash.

    Replacement acquisition must not oscillate between previously rejected
    uploads. Only committed, internally consistent transaction records are
    accepted as exclusion authority.
    """

    video_ids: set[str] = set()
    media_hashes: set[str] = set()
    for path in sorted(
        (output / "source_replacements").glob(
            "round_*_source_*/replacement.transaction.json"
        )
    ):
        try:
            transaction = load_json(path)
            declared = str(transaction.get("fingerprint") or "")
            body = {
                key: value
                for key, value in transaction.items()
                if key != "fingerprint"
            }
            prior = transaction.get("prior_source")
            replacement = transaction.get("replacement_source")
            source_id = str(transaction.get("source_id") or "")
            if not (
                transaction.get("status") == "committed"
                and declared
                and declared == fingerprint(body)
                and isinstance(prior, Mapping)
                and isinstance(replacement, Mapping)
                and source_id
                and source_id == str(prior.get("source_id") or "")
                and source_id == str(replacement.get("source_id") or "")
            ):
                continue
            for row in (prior, replacement):
                media_hash = str(row.get("sha256") or "")
                if media_hash:
                    media_hashes.add(media_hash)
                video_id = _youtube_video_id_from_path(str(row.get("source_path") or ""))
                if video_id:
                    video_ids.add(video_id)
        except (OSError, TypeError, ValueError, json.JSONDecodeError):
            continue
    return frozenset(video_ids), frozenset(media_hashes)


def _verified_frozen_material_additions(
    downloads: Sequence[DownloadedYouTubeAsset],
    accepted_originals: Sequence[Path],
    frozen_paths: Sequence[Path],
) -> tuple[Path, ...]:
    acquired_by_path = {
        Path(value.local_path).expanduser().resolve(): value
        for value in downloads
    }
    accepted = tuple(Path(value).expanduser().resolve() for value in accepted_originals)
    valid = len(frozen_paths) == len(accepted) == len(set(accepted))
    identities: dict[tuple[str, str], Path] = {}
    if valid:
        for original in accepted:
            asset = acquired_by_path.get(original)
            if asset is None or (original.name, asset.sha256) in identities:
                valid = False
                break
            identities[(original.name, asset.sha256)] = original
    if valid:
        # Supplemental source IDs follow verified callback arrival order.
        # Manifest rows follow model selection order. Compare the exact set of
        # identities while retaining the already-frozen source/append order.
        for frozen in frozen_paths:
            frozen = Path(frozen).expanduser().resolve()
            if not frozen.is_file() or identities.pop((frozen.name, sha256_file(frozen)), None) is None:
                valid = False
                break
    if not valid:
        raise RuntimeError(
            "download-overlapped supplemental analysis did not preserve "
            "the final verified material identity and append order"
        )
    return tuple(frozen_paths)


def _recover_completed_supplemental_acquisition(
    output: Path,
    acquisition_output: Path,
    request: AutonomousEditRequest,
) -> tuple[tuple[Path, ...], dict[str, Any]] | None:
    """Recover exact analyzed supplemental media after download closure failed."""

    overlap_path = acquisition_output / "source_analysis_overlap.json"
    selection_path = (
        acquisition_output / "web_acquisition" / "youtube_candidate_selection.json"
    )
    if not overlap_path.is_file() or not selection_path.is_file():
        return None
    try:
        overlap = load_json(overlap_path)
        selection = load_json(selection_path)
        selected_ids = tuple(
            str(value) for value in selection.get("selected_video_ids", ()) if str(value)
        )
        selected_rows = tuple(
            value for value in selection.get("selected", ()) if isinstance(value, Mapping)
        )
        queued = tuple(str(value) for value in overlap.get("queued_source_ids", ()))
        completed = tuple(
            str(value) for value in overlap.get("completed_source_ids", ())
        )
        expected_sources = tuple(
            f"source_{index:03d}"
            for index in range(len(request.sources) + 1, len(request.sources) + len(selected_ids) + 1)
        )
        events = tuple(
            value for value in overlap.get("events", ()) if isinstance(value, Mapping)
        )
        completeness_path = acquisition_output / "web_acquisition" / "youtube_download_completeness.json"
        complete_closure = False
        if completeness_path.is_file():
            closure = load_json(completeness_path)
            complete_closure = bool(
                closure.get("complete") is True
                and tuple(closure.get("final_selected_video_ids", ())) == selected_ids
                and tuple(closure.get("final_downloaded_video_ids", ())) == selected_ids
                and int(closure.get("target_download_count", 0)) == len(selected_ids)
            )
        if not (
            overlap.get("supplemental") is True
            and overlap.get("final_request_fingerprint") is None
            and selected_ids
            and len(selected_ids) == len(set(selected_ids))
            and tuple(str(value.get("video_id") or "") for value in selected_rows)
            == selected_ids
            and queued == expected_sources
            and completed == expected_sources
            and any(
                value.get("event") in {"selection_ready", "selection_replaced"}
                and tuple(str(item) for item in value.get("selected_video_ids", ()))
                == selected_ids
                for value in events
            )
            and (complete_closure or any(
                value.get("event") == "acquisition_failed_after_partial_analysis"
                and not value.get("failures")
                for value in events
            ))
        ):
            return None
        ready = {
            str(value.get("source_id")): value
            for value in events
            if value.get("event") == "source_ready" and value.get("source_id")
        }
        frozen = {
            str(value.get("video_id")): value
            for value in events
            if value.get("event") == "verified_download_frozen" and value.get("video_id")
        }
        ready_video_ids = tuple(str(ready.get(source_id, {}).get("video_id") or "") for source_id in expected_sources)
        if len(set(ready_video_ids)) != len(selected_ids) or set(ready_video_ids) != set(selected_ids):
            return None
        verified_root = (output / "verified_downloads").resolve()
        recovered: list[Path] = []
        for source_id, video_id in zip(expected_sources, ready_video_ids, strict=True):
            ready_event = ready.get(source_id)
            frozen_event = frozen.get(video_id)
            if (
                ready_event is None
                or frozen_event is None
                or str(ready_event.get("video_id") or "") != video_id
            ):
                return None
            source_path = Path(str(ready_event.get("path") or "")).expanduser().resolve()
            frozen_path = Path(str(frozen_event.get("frozen_path") or "")).expanduser().resolve()
            if source_path != frozen_path or not source_path.is_relative_to(verified_root):
                return None
            expected_hash = str(frozen_event.get("sha256") or "")
            input_paths = tuple(
                value.resolve()
                for value in (output / "inputs").glob(f"{source_id}.*")
                if value.is_file()
            )
            if (
                not expected_hash
                or not source_path.is_file()
                or sha256_file(source_path) != expected_hash
                or len(input_paths) != 1
                or sha256_file(input_paths[0]) != expected_hash
            ):
                return None
            source_root = output / "sources" / source_id
            budget = load_json(source_root / "analysis_budget.json")
            budget_body = {
                key: value for key, value in budget.items() if key != "fingerprint"
            }
            progress = load_json(source_root / "analysis_progress.json")
            state = load_json(source_root / "stage_state.json")
            state_body = {
                key: value for key, value in state.items() if key != "fingerprint"
            }
            if not (
                budget.get("fingerprint") == fingerprint(budget_body)
                and budget.get("source_id") == source_id
                and budget.get("source_sha256") == expected_hash
                and progress.get("source_id") == source_id
                and progress.get("status") == "completed"
                and state.get("source_id") == source_id
                and state.get("fingerprint") == fingerprint(state_body)
            ):
                return None
            artifacts = state.get("artifacts")
            if not isinstance(artifacts, Mapping):
                return None
            for hash_key, filename in (
                ("shot_catalog_sha256", "shot_catalog.json"),
                ("semantic_shot_catalog_sha256", "semantic_shot_catalog.json"),
                ("transcript_sha256", "transcript.json"),
            ):
                artifact = source_root / filename
                if (
                    not artifact.is_file()
                    or artifacts.get(hash_key) != sha256_file(artifact)
                ):
                    return None
            recovered.append(source_path)
        selection_payload = {
            "selected_video_ids": list(selected_ids),
            "selected": [dict(value) for value in selected_rows],
        }
        selection_payload["fingerprint"] = fingerprint(selection_payload)
        return tuple(recovered), selection_payload
    except (OSError, TypeError, ValueError, AttributeError, json.JSONDecodeError):
        return None


def _bind_recovered_supplemental_overlap(
    acquisition_output: Path,
    request: AutonomousEditRequest,
) -> None:
    path = acquisition_output / "source_analysis_overlap.json"
    payload = load_json(path)
    payload["status"] = "complete"
    payload["final_request_fingerprint"] = request.fingerprint
    events = list(payload.get("events", ()))
    events.append(
        {
            "at": datetime.now(timezone.utc).isoformat(),
            "event": "completed_acquisition_recovered",
            "final_request_fingerprint": request.fingerprint,
        }
    )
    payload["events"] = events
    body = {key: value for key, value in payload.items() if key != "fingerprint"}
    payload["fingerprint"] = fingerprint(body)
    write_json_atomic(path, payload)


def _load_supplemental_feedback_authority(
    path: Path, request: AutonomousEditRequest,
) -> dict[str, Any] | None:
    if not path.is_file():
        return None
    report = load_json(path)
    if not isinstance(report, Mapping):
        raise ValueError("saved supplemental authority must be an object")
    body = {key: value for key, value in report.items() if key != "fingerprint"}
    if (report.get("fingerprint") != fingerprint(body)
            or report.get("request_fingerprint") != request.fingerprint
            or report.get("requires_supplement") is not True
            or not isinstance(report.get("round"), int) or report["round"] < 1
            or not report.get("supplement_queries")):
        raise ValueError("saved supplemental authority failed identity validation")
    return dict(report)


def _recovered_supplemental_binding_report(
    output: Path,
    request: AutonomousEditRequest,
    candidate_selection: Mapping[str, Any],
    current_report: Mapping[str, Any],
    *, acquisition_output: Path | None = None,
) -> dict[str, Any] | None:
    """Match recovered candidates to the signed feedback that requested them."""

    from auto_video.web_search.query_planner import normalize_youtube_search_query
    selected_queries = {
        normalize_youtube_search_query(query)
        for row in candidate_selection.get("selected", ())
        if isinstance(row, Mapping)
        for query in row.get("matched_queries", ())
        if str(query)
    }
    if not selected_queries:
        return None
    candidates: list[Mapping[str, Any]] = [current_report]
    history_path = output / "material_feedback_history.json"
    if history_path.is_file():
        try:
            history = load_json(history_path)
            candidates.extend(
                reversed(
                    tuple(
                        value
                        for value in history.get("rounds", ())
                        if isinstance(value, Mapping)
                    )
                )
            )
        except (OSError, TypeError, ValueError, json.JSONDecodeError):
            pass
    seen: set[str] = set()
    for raw in candidates:
        report = dict(raw)
        declared = str(report.get("fingerprint") or "")
        if not declared or declared in seen:
            continue
        seen.add(declared)
        body = {key: value for key, value in report.items() if key != "fingerprint"}
        report_queries = {
            normalize_youtube_search_query(value.get("query"))
            for value in report.get("supplement_queries", ())
            if isinstance(value, Mapping) and str(value.get("query") or "")
        }
        if acquisition_output is not None:
            from auto_video.web_search.acquisition_query_recovery import audited_material_query_aliases
            original_queries = tuple(str(row["query"]) for row in report.get("supplement_queries", ()))
            aliases = audited_material_query_aliases(original_queries, acquisition_output / "web_acquisition")
            effective_queries = {normalize_youtube_search_query(aliases.get(str(query), str(query)))
                for row in candidate_selection.get("selected", ())
                for query in row.get("matched_queries", ())}
        else:
            effective_queries = selected_queries
        if (
            declared == fingerprint(body)
            and report.get("requires_supplement") is True
            and report.get("request_fingerprint") == request.fingerprint
            and report_queries == effective_queries
        ):
            return report
    return None



def _pending_supplemental_material_report(
    output: Path, request: AutonomousEditRequest,
) -> dict[str, Any] | None:
    """Resume a signed, uncommitted acquisition before asking the agent again.

    Download/source analysis may finish newer work than the accepted root
    checkpoint.  The durable acquisition authority, rather than a fresh edit
    failure, owns that transaction until material append commits it.
    """
    if request.material_feedback_policy != "adaptive":
        return None
    round_index = _next_material_acquisition_round(output)
    acquisition_output = output / "material_acquisition" / f"round_{round_index:03d}"
    report = _load_supplemental_feedback_authority(
        acquisition_output / "material_feedback_authority.json", request
    )
    if report is None:
        return None
    plan = report.get("decision_input", {}).get("current_plan")
    if not isinstance(plan, Mapping):
        # Legacy planning-gap authorities do not contain an accepted narrative
        # snapshot. Keep their existing recovery path rather than guessing.
        return None
    audit = report.get("decision_audit")
    if not isinstance(audit, Mapping) or audit.get("success") is not True:
        raise ValueError("pending supplemental transaction has no successful decision audit")
    parent_rows = plan.get("beats")
    if not isinstance(parent_rows, list) or not parent_rows:
        raise ValueError("pending supplemental transaction has no narration snapshot")
    current_parents = load_json(output / "narrative_beats.json").get("beats")
    canonical = load_json(output / "canonical_narration_final.json")
    if not isinstance(current_parents, list) or len(current_parents) != len(parent_rows):
        raise ValueError("pending supplemental narration units changed")
    for saved, current in zip(parent_rows, current_parents, strict=True):
        if (not isinstance(saved, Mapping) or not isinstance(current, Mapping)
                or not saved.get("beat_id") or not isinstance(saved.get("text"), str)
                or any(current.get(key) != value for key, value in saved.items()
                       if key in current)):
            raise ValueError("pending supplemental narration scope changed")
    if "".join(row["text"] for row in parent_rows) != canonical.get("full_text"):
        raise ValueError("pending supplemental canonical narration changed")
    saved_visuals = plan.get("visual_beats")
    if saved_visuals is not None:
        current_visuals = load_json(output / "visual_beats.json").get("beats")
        if (not isinstance(saved_visuals, list)
                or not isinstance(current_visuals, list)
                or len(saved_visuals) != len(current_visuals)):
            raise ValueError("pending supplemental visual ownership changed")
        for saved, current in zip(saved_visuals, current_visuals, strict=True):
            if (not isinstance(saved, Mapping) or not isinstance(current, Mapping)
                    or any(saved.get(key) != value for key, value in current.items())):
                raise ValueError("pending supplemental visual contract changed")
    return report


def _run_with_automatic_material_feedback(
    args: argparse.Namespace,
    request: AutonomousEditRequest,
    agent: AutonomousMultiSourceAgent,
    *,
    output: Path,
    ffmpeg: Path,
    ffprobe: Path,
    initial_resume: bool,
) -> dict:
    resume = initial_resume
    current_request = request
    current_agent = agent
    while True:
        pending_replacements = _pending_source_media_replacements(
            output, current_request
        )
        if pending_replacements:
            current_request = _acquire_source_media_replacement(
                args,
                current_request,
                source_id=pending_replacements[0],
                output=output,
                ffmpeg=ffmpeg,
                ffprobe=ffprobe,
            )
            current_agent = _resume_agent_after_request_change(
                args,
                current_request,
                output=output,
                ffmpeg=ffmpeg,
                ffprobe=ffprobe,
                previous=current_agent,
            )
            resume = True
            continue
        try:
            pending_material = (
                _pending_supplemental_material_report(output, current_request)
                if resume else None
            )
            if pending_material is not None:
                raise MaterialSupplementRequired(
                    "resume the existing signed supplemental acquisition transaction",
                    material_feedback_report=pending_material,
                )
            return current_agent.run(resume=resume)
        except SourceMediaReplacementRequired as replacement_required:
            audited = set(
                _pending_source_media_replacements(output, current_request)
            )
            missing_audit = sorted(set(replacement_required.source_ids) - audited)
            if missing_audit:
                raise RuntimeError(
                    "source replacement request lacks matching failure audit: "
                    + ", ".join(missing_audit)
                ) from replacement_required
            continue
        except MaterialSupplementRequired as supplement_required:
            if current_request.material_feedback_policy != "adaptive":
                raise
            if not (
                bool(getattr(args, "youtube_download", False))
                or bool(getattr(args, "material_auto_download", False))
            ):
                raise RuntimeError(
                    "backend LLM requested supplemental YouTube footage, but automatic "
                    "acquisition requires explicit --material-auto-download or "
                    "--youtube-download authorization"
                )
            # The generation transaction restores the last completed root before
            # control reaches this loop.  Carry the exact, fingerprinted planner
            # decision on the typed exception instead of reading a rolled-back
            # or deleted material_feedback_report.json.
            report = supplement_required.material_feedback_report
            if not isinstance(report, Mapping):
                raise RuntimeError(
                    "backend LLM requested supplemental material without a durable "
                    "material feedback report"
                ) from supplement_required
            queries = tuple(
                str(value.get("query", "")).strip()
                for value in report.get("supplement_queries", ())
                if str(value.get("query", "")).strip()
            )
            if not queries:
                raise RuntimeError(
                    "backend LLM requested supplemental material without usable queries"
                )
            try:
                reported_round_index = int(report["round"])
            except (KeyError, TypeError, ValueError) as exc:
                raise RuntimeError(
                    "backend LLM requested supplemental material with an invalid round"
                ) from exc
            if reported_round_index < 1:
                raise RuntimeError(
                    "backend LLM requested supplemental material with an invalid round"
                )
            # A generation rollback can restore the same cached planner report,
            # including its old ``round`` value, after a successful append.  The
            # durable material revision journal is the authority for how many
            # acquisition rounds were actually consumed.  Derive the next
            # directory from that journal and enforce the bound before invoking
            # any network/downloader work.
            round_index = _next_material_acquisition_round(output)
            if round_index > current_agent.material_feedback_max_rounds:
                raise RuntimeError("automatic material feedback round limit exhausted")
            acquisition_output = (
                output / "material_acquisition" / f"round_{round_index:03d}"
            )
            authority_path = acquisition_output / "material_feedback_authority.json"
            saved_authority = _load_supplemental_feedback_authority(
                authority_path, current_request
            )
            if saved_authority is not None:
                # A resumed model may describe the same gap differently. The
                # already-started acquisition retains the signed decision that
                # requested its actual footage, not a newly worded query.
                report = saved_authority
                queries = tuple(str(row.get("query") or "").strip()
                                for row in report["supplement_queries"]
                                if str(row.get("query") or "").strip())
                if not queries:
                    raise ValueError("saved supplemental authority has no usable queries")
            supplement_args = argparse.Namespace(**vars(args))
            supplement_args.instruction = current_request.instruction
            supplement_args.youtube_query = list(queries)
            supplement_args = _args_with_explicit_query_capacity(
                supplement_args, queries
            )
            recovered_acquisition = _recover_completed_supplemental_acquisition(
                output, acquisition_output, current_request
            )
            if recovered_acquisition is not None:
                recovered_paths, candidate_selection = recovered_acquisition
                binding_report = _recovered_supplemental_binding_report(
                    output, current_request, candidate_selection, report,
                    acquisition_output=acquisition_output,
                )
                if binding_report is None:
                    raise RuntimeError(
                        "recovered supplemental candidates have no matching signed "
                        "material feedback report"
                    )
                existing_hashes = {value.sha256 for value in current_request.sources}
                additions = tuple(
                    value
                    for value in recovered_paths
                    if sha256_file(value) not in existing_hashes
                )
                accepted_additions, _rejected_near_duplicates = (
                    _exclude_near_duplicate_youtube_titles(current_request, additions)
                )
                if not accepted_additions:
                    raise RuntimeError(
                        "recovered supplemental acquisition returned no new verified videos"
                    )
                append_autonomous_material_sources(
                    output,
                    accepted_additions,
                    material_feedback_report=binding_report,
                    youtube_candidate_selection=candidate_selection,
                    material_feedback_max_rounds=(
                        current_agent.material_feedback_max_rounds
                    ),
                )
                current_request = load_autonomous_artifact(
                    output / "request.json", AutonomousEditRequest
                )
                _bind_recovered_supplemental_overlap(
                    acquisition_output, current_request
                )
                current_agent = _resume_agent_after_request_change(
                    args,
                    current_request,
                    output=output,
                    ffmpeg=ffmpeg,
                    ffprobe=ffprobe,
                    previous=current_agent,
                )
                resume = True
                continue
            if saved_authority is None:
                write_json_atomic(authority_path, report)
            analysis_overlap = _DownloadReadySourceAnalysis(
                supplement_args,
                output=output,
                ffmpeg=ffmpeg,
                ffprobe=ffprobe,
                local_sources=(),
                script_anchor_claims=current_request.script_anchor_claims,
                base_request=current_request,
                audit_path=acquisition_output / "source_analysis_overlap.json",
                material_context={
                    "available": True,
                    "round": round_index,
                    "report_fingerprint": str(report.get("fingerprint") or ""),
                    "revision_strategy": str(
                        report.get("revision_strategy") or ""
                    )[:1200],
                    "supplement_queries": [
                        {
                            "beat_ids": [
                                str(item) for item in value.get("beat_ids", ())
                            ],
                            "query": str(value.get("query") or "")[:240],
                        }
                        for value in report.get("supplement_queries", ())
                        if isinstance(value, Mapping)
                    ],
                },
            )
            try:
                acquisition = _acquire_youtube_for_args(
                    supplement_args,
                    output=acquisition_output,
                    ffmpeg=ffmpeg,
                    ffprobe=ffprobe,
                    download=True,
                    explicit_queries=queries,
                    excluded_video_ids=tuple(
                        value
                        for value in (
                            _youtube_video_id_from_path(source.source_path)
                            for source in current_request.sources
                        )
                        if value
                    ),
                    deduplicate_against_source_paths=tuple(
                        source.source_path for source in current_request.sources
                    ),
                    deduplicate_against_source_sha256s=tuple(
                        source.sha256 for source in current_request.sources
                    ),
                    selection_ready_callback=analysis_overlap.selection_ready,
                    asset_ready_callback=analysis_overlap.asset_ready,
                )
            except Exception:
                analysis_overlap.abort()
                raise
            existing = {
                os.path.normcase(os.path.normpath(value.source_path))
                for value in current_request.sources
            }
            existing_hashes = {value.sha256 for value in current_request.sources}
            additions = tuple(
                value
                for value in acquisition.downloaded_paths
                if os.path.normcase(os.path.normpath(str(value))) not in existing
                and sha256_file(value) not in existing_hashes
            )
            if not additions:
                analysis_overlap.finish(
                    expected_download_count=len(acquisition.downloads)
                )
                raise RuntimeError(
                    "automatic YouTube material acquisition returned no new verified videos"
                )
            accepted_additions, _rejected_near_duplicates = (
                _exclude_near_duplicate_youtube_titles(
                    current_request,
                    additions,
                )
            )
            analysis_overlap.finish(
                expected_download_count=len(acquisition.downloads)
            )
            frozen_additions = _verified_frozen_material_additions(
                acquisition.downloads,
                accepted_additions,
                analysis_overlap.accepted_download_paths,
            )
            candidate_selection = {
                "selected_video_ids": [
                    str(value.video_id) for value in acquisition.selected
                ],
                "selected": [dict(value.to_dict()) for value in acquisition.selected],
            }
            candidate_selection["fingerprint"] = fingerprint(candidate_selection)
            append_autonomous_material_sources(
                output,
                frozen_additions,
                material_feedback_report=report,
                youtube_candidate_selection=candidate_selection,
                material_feedback_max_rounds=(
                    current_agent.material_feedback_max_rounds
                ),
            )
            current_request = load_autonomous_artifact(
                output / "request.json", AutonomousEditRequest
            )
            analysis_overlap.bind_final_request(current_request)
            current_agent = _resume_agent_after_request_change(
                args,
                current_request,
                output=output,
                ffmpeg=ffmpeg,
                ffprobe=ffprobe,
                previous=current_agent,
            )
            resume = True


def _seed_analysis_cache(
    output: Path,
    request: AutonomousEditRequest,
    prior_roots: tuple[Path, ...],
) -> dict:
    """Copy only exact-ID, exact-media analysis artifacts; ingestion revalidates providers."""

    source_by_id = {value.source_id: value for value in request.sources}
    seeded: list[dict] = []
    skipped: list[dict] = []
    for raw_root in prior_roots:
        root = raw_root.expanduser().resolve()
        prior_request_path = root / "request.json"
        if not prior_request_path.is_file():
            skipped.append({"root": str(root), "reason": "request_missing"})
            continue
        prior_request = load_autonomous_artifact(
            prior_request_path, AutonomousEditRequest
        )
        for old_source in prior_request.sources:
            current = source_by_id.get(old_source.source_id)
            if current is None or current.sha256 != old_source.sha256:
                continue
            source_id = current.source_id
            old_dir = root / "sources" / source_id
            new_dir = output / "sources" / source_id
            if new_dir.exists() and any(new_dir.iterdir()):
                skipped.append(
                    {
                        "root": str(root),
                        "source_id": source_id,
                        "reason": "destination_nonempty",
                    }
                )
                continue
            required_names = (
                "transcript.json",
                "shot_catalog.json",
                "semantic_shot_catalog.json",
                "stage_state.json",
            )
            if not all((old_dir / value).is_file() for value in required_names):
                skipped.append(
                    {
                        "root": str(root),
                        "source_id": source_id,
                        "reason": "required_artifact_missing",
                    }
                )
                continue
            state = json.loads(
                (old_dir / "stage_state.json").read_text(encoding="utf-8-sig")
            )
            declared = state.get("fingerprint")
            state_identity = {
                key: value for key, value in state.items() if key != "fingerprint"
            }
            artifacts = state.get("artifacts")
            valid_state = (
                declared == fingerprint(state_identity)
                and state.get("source_id") == source_id
                and isinstance(artifacts, dict)
                and artifacts.get("transcript_sha256")
                == sha256_file(old_dir / "transcript.json")
                and artifacts.get("shot_catalog_sha256")
                == sha256_file(old_dir / "shot_catalog.json")
                and artifacts.get("semantic_shot_catalog_sha256")
                == sha256_file(old_dir / "semantic_shot_catalog.json")
            )
            if not valid_state:
                skipped.append(
                    {
                        "root": str(root),
                        "source_id": source_id,
                        "reason": "state_or_hash_invalid",
                    }
                )
                continue
            new_dir.mkdir(parents=True, exist_ok=True)
            old_frames = old_dir / "frames"
            if old_frames.is_dir():
                new_frames = new_dir / "frames"
                new_frames.mkdir(parents=True, exist_ok=True)
                for frame in old_frames.iterdir():
                    if frame.is_file():
                        _link_or_copy(frame, new_frames / frame.name)
            scene_changes = old_dir / "scene_changes.txt"
            if scene_changes.is_file():
                _link_or_copy(scene_changes, new_dir / scene_changes.name)
            for name in required_names[:-1]:
                payload = json.loads((old_dir / name).read_text(encoding="utf-8-sig"))
                rebased = _rebase_cached_paths(payload, old_root=root, new_root=output)
                write_json_atomic(new_dir / name, rebased)
            state["artifacts"] = {
                "transcript_sha256": sha256_file(new_dir / "transcript.json"),
                "shot_catalog_sha256": sha256_file(new_dir / "shot_catalog.json"),
                "semantic_shot_catalog_sha256": sha256_file(
                    new_dir / "semantic_shot_catalog.json"
                ),
            }
            state.pop("fingerprint", None)
            state["fingerprint"] = fingerprint(state)
            write_json_atomic(new_dir / "stage_state.json", state)
            seeded.append(
                {
                    "source_id": source_id,
                    "media_sha256": current.sha256,
                    "from_root": str(root),
                    "destination": str(new_dir),
                    "provider_revalidation_deferred_to_ingestion": True,
                }
            )
    report = {
        "schema_version": "1.0.0",
        "request_fingerprint": request.fingerprint,
        "seeded": seeded,
        "skipped": skipped,
    }
    report["fingerprint"] = fingerprint(report)
    write_json_atomic(output / "analysis_cache_seed.json", report)
    return report


def _rebase_cached_paths(value, *, old_root: Path, new_root: Path):
    if isinstance(value, dict):
        return {
            key: _rebase_cached_paths(item, old_root=old_root, new_root=new_root)
            for key, item in value.items()
        }
    if isinstance(value, list):
        return [
            _rebase_cached_paths(item, old_root=old_root, new_root=new_root)
            for item in value
        ]
    if isinstance(value, str):
        return value.replace(str(old_root), str(new_root))
    return value


def _link_or_copy(source: Path, destination: Path) -> None:
    if destination.exists():
        return
    try:
        os.link(source, destination)
    except OSError:
        shutil.copy2(source, destination)


def _add_youtube_arguments(
    parser: argparse.ArgumentParser,
    *,
    include_enable: bool,
) -> None:
    if include_enable:
        parser.add_argument(
            "--youtube-search",
            action="store_true",
            help="Search YouTube from the creation instruction before source analysis.",
        )
    parser.add_argument(
        "--youtube-download",
        action="store_true",
        help=(
            "Explicitly authorize downloading selected links through the Clipto web page. "
            "Use only material you have the right to download and reuse."
        ),
    )
    parser.add_argument(
        "--youtube-query",
        action="append",
        default=[],
        help="Explicit YouTube query; repeat to override automatic query planning.",
    )
    parser.add_argument(
        "--youtube-query-planner",
        choices=("auto", "llm", "deterministic"),
        default="auto",
    )
    parser.add_argument(
        "--youtube-candidate-selector",
        choices=("auto", "llm", "deterministic"),
        default="auto",
        help=(
            "Choose search-result metadata before download. In production auto mode, "
            "a configured backend performs this relevance decision."
        ),
    )
    parser.add_argument("--youtube-max-queries", type=int, default=6)
    parser.add_argument("--youtube-max-results", type=int, default=8)
    parser.add_argument("--youtube-max-downloads", type=int, default=3)
    parser.add_argument(
        "--youtube-initial-min-downloads",
        type=int,
        choices=range(1, 21),
        default=DEFAULT_INITIAL_YOUTUBE_MIN_DOWNLOADS,
        help=(
            "Minimum initial source-selection capacity when enough search candidates "
            "exist. Supplemental rounds remain gap-scoped and do not inherit this floor."
        ),
    )
    parser.add_argument("--youtube-min-duration", type=float, default=8.0)
    parser.add_argument("--youtube-max-duration", type=float, default=3600.0)
    parser.add_argument(
        "--youtube-max-height",
        type=int,
        choices=(360, 480, 720, 1080, 1440, 2160, 4320),
        default=720,
    )
    parser.add_argument("--youtube-max-file-size-mb", type=int, default=800)
    parser.add_argument(
        "--youtube-timeout-seconds",
        type=float,
        default=float(os.environ.get("AUTO_VIDEO_YOUTUBE_TIMEOUT_SECONDS", "600")),
    )
    parser.add_argument(
        "--youtube-max-transfer-seconds",
        type=float,
        default=float(
            os.environ.get("AUTO_VIDEO_YOUTUBE_MAX_TRANSFER_SECONDS", "1800")
        ),
        help=(
            "Per-candidate transfer opportunity-cost budget. Exceeding it causes "
            "a controlled Sol replacement instead of killing the acquisition module."
        ),
    )
    parser.add_argument(
        "--youtube-assets-dir",
        type=Path,
        default=None,
    )
    parser.add_argument("--youtube-browser-executable", type=Path)
    parser.add_argument(
        "--youtube-browser-visible",
        action="store_true",
        help="Show the controlled Edge/Chrome window for troubleshooting.",
    )


def _add_provider_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--realtime-research", choices=("auto", "off"),
        default=os.environ.get("AUTO_VIDEO_REALTIME_RESEARCH", "off"),
        help="For new tasks only: let the API choose web research before writing when it confirms definite content benefit, including non-time-sensitive subjects.",
    )
    parser.add_argument(
        "--realtime-search-provider", choices=("gen-searcher", "bing-web", "bing-browser", "serper"),
        default=os.environ.get("AUTO_VIDEO_REALTIME_SEARCH_PROVIDER", "gen-searcher"),
        help="Default: Gen-Searcher public Serper search + Jina browse + CLIProxy Astra multi-hop controller.",
    )
    parser.add_argument("--realtime-search-api-key-env", default="SERPER_API_KEY")
    parser.add_argument("--realtime-search-api-key-file", type=Path,
                        help="Private 0600 Serper credential file; never included in writer context.")
    parser.add_argument("--config-toml", type=Path)
    parser.add_argument("--llm-section", default="llm")
    parser.add_argument("--vlm-section", default="vlm")
    parser.add_argument(
        "--sol-max-concurrent-requests",
        type=int,
        choices=range(1, MAX_SOL_MAX_CONCURRENT_REQUESTS + 1),
        default=DEFAULT_SOL_MAX_CONCURRENT_REQUESTS,
        metavar="N",
        help=(
            "Global cap for simultaneous physical Sol/OpenAI-compatible HTTP "
            "attempts in one pipeline process (1-32; default: 16)."
        ),
    )
    parser.add_argument("--asr-mode", choices=("auto", "funasr", "faster-whisper", "remote"), default="auto")
    parser.add_argument("--funasr-model-path", type=Path)
    parser.add_argument("--faster-whisper-vendor-path", type=Path)
    parser.add_argument("--faster-whisper-model-path", type=Path)
    parser.add_argument("--faster-whisper-python-path", type=Path)
    parser.add_argument("--tts-base-url")
    parser.add_argument("--tts-model")
    parser.add_argument("--tts-voice")
    parser.add_argument("--tts-api-key-env", default="TTS_API_KEY")
    parser.add_argument(
        "--tts-backend",
        choices=("auto", "minimax", "edge-neural", "sapi"),
        default=os.environ.get("AUTONOMOUS_TTS_BACKEND", "auto"),
    )
    parser.add_argument("--edge-tts-voice", default=os.environ.get("EDGE_TTS_VOICE", "en-US-JennyNeural"))
    parser.add_argument("--edge-tts-rate", default=os.environ.get("EDGE_TTS_RATE", "-5%"))
    parser.add_argument("--edge-tts-pitch", default=os.environ.get("EDGE_TTS_PITCH", "-2Hz"))
    parser.add_argument("--edge-tts-volume", default=os.environ.get("EDGE_TTS_VOLUME", "+0%"))
    parser.add_argument("--minimax-api-key-env", default="MINIMAX_API_KEY")
    parser.add_argument(
        "--minimax-api-key-file",
        type=Path,
        default=(
            Path(os.environ["MINIMAX_API_KEY_FILE"])
            if os.environ.get("MINIMAX_API_KEY_FILE")
            else Path(__file__).resolve().parents[1] / ".secrets" / "minimax_api_key"
        ),
        help=(
            "Local one-line MiniMax API key file used only when the configured "
            "environment variable is empty."
        ),
    )
    parser.add_argument(
        "--minimax-tts-speed",
        type=float,
        default=float(os.environ.get("MINIMAX_TTS_SPEED", "1.0")),
    )
    parser.add_argument(
        "--minimax-tts-volume",
        type=float,
        default=float(os.environ.get("MINIMAX_TTS_VOLUME", "1.0")),
    )
    parser.add_argument(
        "--minimax-tts-pitch",
        type=int,
        default=int(os.environ.get("MINIMAX_TTS_PITCH", "0")),
    )
    parser.add_argument("--sapi-voice", default=os.environ.get("SAPI_TTS_VOICE", "Microsoft Huihui Desktop"))
    parser.add_argument(
        "--inference-provider",
        choices=INFERENCE_PROVIDERS,
        default="cliproxy",
        help=(
            "Select the LLM/VLM/Planner route. 'openai' uses the official "
            "Responses API, 'cliproxy' is the default and requires a CLIProxy config, and "
            "'tailscale_relay' uses the configured private-tailnet relay. "
            "'auto' preserves the legacy config/env behavior."
        ),
    )
    parser.add_argument(
        "--openai-api-key-env",
        default="OPENAI_API_KEY",
        help=(
            "Environment variable containing the official OpenAI API key; the "
            "secret value is never stored in run artifacts."
        ),
    )
    parser.add_argument(
        "--openai-model",
        default=os.environ.get("OPENAI_MODEL", "gpt-5.6-sol"),
        help="Official OpenAI model used by LLM, VLM, and Planner stages.",
    )
    parser.add_argument(
        "--openai-timeout-seconds",
        type=float,
        default=180.0,
        help="Per-request timeout for direct official OpenAI structured inference.",
    )
    parser.add_argument(
        "--cliproxy-config",
        type=Path,
        default=(
            Path(os.environ["CLIPROXY_CONFIG"])
            if os.environ.get("CLIPROXY_CONFIG")
            else None
        ),
        help=(
            "CLIProxy YAML configuration. Defaults to the CLIPROXY_CONFIG "
            "environment variable when set."
        ),
    )
    parser.add_argument("--cliproxy-model", default="gpt-5.6-sol")
    parser.add_argument(
        "--cliproxy-vlm-model",
        default="gpt-5.6-sol",
        help=(
            "CLIProxy model used by visual understanding and visual evidence "
            "stages. It uses the planning model as its fallback."
        ),
    )
    parser.add_argument(
        "--cliproxy-routing-model",
        default="gpt-5.6-sol",
        help=(
            "CLIProxy model used only for semantic shot coarse routing. "
            "It falls back to --cliproxy-model."
        ),
    )
    parser.add_argument(
        "--cliproxy-timeout-seconds",
        type=float,
        default=200.0,
        help=(
            "Per-request Agent timeout for CLIProxy structured inference. CLIProxy "
            "owns upstream retries, so the Agent does not multiply them."
        ),
    )
    parser.add_argument(
        "--cliproxy-retrieval-model",
        help=(
            "Optional CLIProxy model dedicated to semantic chapter reranking; planning "
            "remains --cliproxy-model, coarse routing remains --cliproxy-routing-model, "
            "and visual evidence remains --cliproxy-vlm-model."
        ),
    )


def _run_youtube_acquisition_command(args: argparse.Namespace, output: Path) -> dict:
    if not args.instruction.strip() and not args.youtube_query:
        raise ValueError("search-youtube requires --instruction or --youtube-query")
    ffmpeg = resolve_executable("ffmpeg", args.ffmpeg or os.environ.get("FFMPEG_BINARY"))
    ffprobe = resolve_executable("ffprobe", args.ffprobe or os.environ.get("FFPROBE_BINARY"))
    if args.youtube_download and (ffmpeg is None or ffprobe is None):
        raise ValueError(
            "--youtube-download requires FFmpeg and FFprobe for audio repair and verification"
        )
    acquisition = _acquire_youtube_for_args(
        args,
        output=output,
        ffmpeg=ffmpeg,
        ffprobe=ffprobe,
        download=bool(args.youtube_download),
    )
    handoff = (
        _sync_completed_youtube_acquisition(output)
        if args.youtube_download
        else None
    )
    return {
        "status": "downloaded" if acquisition.downloads else "search_completed",
        "manifest": str(acquisition.manifest_path),
        "queries": list(acquisition.queries),
        "candidate_count": len(acquisition.candidates),
        "selected": [value.to_dict() for value in acquisition.selected],
        "downloaded_paths": [str(value) for value in acquisition.downloaded_paths],
        "query_planner": acquisition.query_planner,
        "candidate_selector": acquisition.candidate_selector,
        "pipeline_handoff": handoff,
    }


def _audited_replaced_source_hashes(
    output: Path,
    request_sources: Sequence[Mapping[str, Any]],
) -> frozenset[str]:
    """Return original hashes that a committed source replacement retired."""

    current_by_id = {
        str(row.get("source_id") or ""): str(row.get("sha256") or "")
        for row in request_sources
        if isinstance(row, Mapping) and row.get("source_id") and row.get("sha256")
    }
    retired: set[str] = set()
    for path in sorted(
        (output / "source_replacements").glob(
            "round_*_source_*/replacement.transaction.json"
        )
    ):
        try:
            transaction = load_json(path)
            declared = str(transaction.get("fingerprint") or "")
            body = {
                key: value
                for key, value in transaction.items()
                if key != "fingerprint"
            }
            prior = transaction.get("prior_source")
            replacement = transaction.get("replacement_source")
            if not (
                declared
                and declared == fingerprint(body)
                and isinstance(prior, Mapping)
                and isinstance(replacement, Mapping)
            ):
                continue
            source_id = str(transaction.get("source_id") or "")
            prior_hash = str(prior.get("sha256") or "")
            replacement_hash = str(replacement.get("sha256") or "")
            if (
                source_id
                and source_id == str(prior.get("source_id") or "")
                and source_id == str(replacement.get("source_id") or "")
                and prior_hash
                and replacement_hash
                and prior_hash != replacement_hash
                and current_by_id.get(source_id) == replacement_hash
            ):
                retired.add(prior_hash)
        except (OSError, TypeError, ValueError, json.JSONDecodeError):
            continue
    return frozenset(retired)


def _sync_completed_youtube_acquisition(output: Path) -> dict | None:
    """Idempotently hand complete media off and leave partial work resumable."""

    acquisition_dir = output / "web_acquisition"
    completeness_path = acquisition_dir / "youtube_download_completeness.json"
    manifest_path = acquisition_dir / "youtube_clipto_manifest.json"
    if not completeness_path.is_file() and not manifest_path.is_file():
        return None
    if completeness_path.is_file() and not manifest_path.is_file():
        completeness = json.loads(
            completeness_path.read_text(encoding="utf-8-sig")
        )
        if completeness.get("complete") is not True:
            # A failed-closed acquisition deliberately writes completeness
            # state before a manifest. The next run must be allowed to enter
            # the download closure and resume that exact final selection.
            return None
        raise RuntimeError(
            "YouTube acquisition is marked complete but its manifest is missing"
        )
    if not completeness_path.is_file() or not manifest_path.is_file():
        raise RuntimeError(
            "YouTube acquisition artifacts are incomplete; main pipeline handoff refused"
        )

    completeness = json.loads(completeness_path.read_text(encoding="utf-8-sig"))
    if completeness.get("complete") is not True:
        return None
    selected_ids = tuple(
        str(value) for value in completeness.get("final_selected_video_ids", ())
    )
    downloaded_ids = tuple(
        str(value) for value in completeness.get("final_downloaded_video_ids", ())
    )
    target_count = int(completeness.get("target_download_count", 0))
    if (
        not selected_ids
        or selected_ids != downloaded_ids
        or len(selected_ids) != target_count
        or len(set(selected_ids)) != len(selected_ids)
    ):
        raise RuntimeError(
            "YouTube completeness artifact does not prove an exact N/N download set"
        )

    manifest = json.loads(manifest_path.read_text(encoding="utf-8-sig"))
    manifest_selected_ids = tuple(
        str(value) for value in manifest.get("selection", {}).get("selected_video_ids", ())
    )
    download = manifest.get("download", {})
    if (
        manifest_selected_ids != selected_ids
        or download.get("enabled") is not True
        or download.get("completeness_passed") is not True
    ):
        raise RuntimeError(
            "YouTube download manifest does not match the completed selection"
        )
    assets = tuple(download.get("assets", ()))
    assets_by_id = {str(value.get("video_id", "")): value for value in assets}
    if len(assets) != len(assets_by_id) or set(assets_by_id) != set(selected_ids):
        raise RuntimeError(
            "YouTube download manifest asset set does not match the completed selection"
        )

    overlap_path = output / "source_analysis_overlap.json"
    overlap = (
        json.loads(overlap_path.read_text(encoding="utf-8-sig"))
        if overlap_path.is_file()
        else None
    )
    overlap_matches = (
        isinstance(overlap, Mapping)
        and tuple(str(value) for value in overlap.get("selected_video_ids", ()))
        == selected_ids
        and isinstance(overlap.get("source_id_offset"), int)
        and int(overlap["source_id_offset"]) >= 0
    )
    request_path = output / "request.json"
    request_sources = (
        json.loads(request_path.read_text(encoding="utf-8-sig")).get("sources", ())
        if request_path.is_file()
        else ()
    )
    verified_paths: list[Path] = []
    task_local_recoveries: list[dict[str, Any]] = []
    asset_size_corrections: list[dict[str, Any]] = []
    for ordinal, video_id in enumerate(selected_ids, 1):
        asset = assets_by_id[video_id]
        path = Path(str(asset.get("local_path", ""))).expanduser().resolve()
        expected_size = int(asset.get("byte_size", -1))
        expected_hash = str(asset.get("sha256", ""))
        local_candidates: list[Path] = []
        if overlap_matches:
            source_number = int(overlap["source_id_offset"]) + ordinal
            local_candidates.append(
                output / "inputs" / f"source_{source_number:03d}{path.suffix.casefold()}"
            )
        for row in request_sources:
            if (
                isinstance(row, Mapping)
                and row.get("sha256") == expected_hash
                and row.get("file_size") == expected_size
            ):
                portable = str(row.get("portable_path") or "")
                if portable.startswith("inputs/") and ".." not in Path(portable).parts:
                    local_candidates.append(output / portable)
        verified = None
        for candidate in (*local_candidates, path):
            candidate = candidate.expanduser().resolve()
            if (
                candidate.is_file()
                and candidate.stat().st_size == expected_size
                and sha256_file(candidate) == expected_hash
            ):
                verified = candidate
                break
        if verified is None:
            # A completed transfer can report a stale byte count while its
            # recorded SHA-256 still identifies the exact task-local bytes.
            # Keep the original manifest intact and audit that discrepancy.
            for candidate in (*local_candidates, path):
                candidate = candidate.expanduser().resolve()
                if candidate.is_file() and sha256_file(candidate) == expected_hash:
                    verified = candidate
                    asset_size_corrections.append(
                        {
                            "video_id": video_id,
                            "recorded_byte_size": expected_size,
                            "verified_byte_size": candidate.stat().st_size,
                            "verified_path": str(candidate),
                            "recorded_sha256": expected_hash,
                        }
                    )
                    break
        if verified is None:
            raise RuntimeError(
                "completed YouTube asset has no task-local or original copy "
                f"matching its recorded size and SHA-256: {video_id}"
            )
        if verified != path and not (
            path.is_file()
            and sha256_file(path) == expected_hash
        ):
            task_local_recoveries.append(
                {
                    "video_id": video_id,
                    "recorded_path": str(path),
                    "verified_task_local_path": str(verified),
                    "recorded_sha256": expected_hash,
                    "recorded_byte_size": expected_size,
                    "global_path_matches_record": False,
                }
            )
        verified_paths.append(verified)

    excluded_replaced_assets: list[dict[str, str]] = []
    if request_path.is_file():
        retired_hashes = _audited_replaced_source_hashes(output, request_sources)
        sync_paths: list[Path] = []
        for path in verified_paths:
            media_hash = sha256_file(path)
            if media_hash in retired_hashes:
                excluded_replaced_assets.append(
                    {
                        "path": str(path),
                        "sha256": media_hash,
                        "reason": "retired_by_committed_source_replacement",
                    }
                )
            else:
                sync_paths.append(path)
        if sync_paths:
            sync = sync_autonomous_acquisition_sources(output, sync_paths)
        else:
            sync = {
                "schema_version": "1.0.0",
                "status": "already_synced",
                "request_fingerprint": str(
                    json.loads(request_path.read_text(encoding="utf-8-sig")).get(
                        "fingerprint", ""
                    )
                ),
                "retained_source_count": len(request_sources),
                "added_sources": [],
                "rejected_near_duplicate_sources": [],
                "consumes_material_feedback_round": False,
            }
        status = str(sync["status"])
    else:
        sync = None
        status = "awaiting_request_creation"
    report: dict = {
        "schema_version": "1.0.0",
        "status": status,
        "decision_owner": "pipeline",
        "selected_count": len(selected_ids),
        "verified_count": len(verified_paths),
        "completeness_path": str(completeness_path),
        "download_manifest_path": str(manifest_path),
        "verified_paths": [str(value) for value in verified_paths],
        "task_local_recoveries": task_local_recoveries,
        "asset_size_corrections": asset_size_corrections,
        "excluded_replaced_assets": excluded_replaced_assets,
        "request_sync": sync,
        "codex_required": False,
        "next_stage": "main_pipeline" if request_path.is_file() else "request_creation",
    }
    report["fingerprint"] = fingerprint(report)
    write_json_atomic(acquisition_dir / "youtube_pipeline_handoff.json", report)
    return report


def _acquire_youtube_for_args(
    args: argparse.Namespace,
    *,
    output: Path,
    ffmpeg: Path | None,
    ffprobe: Path | None,
    download: bool,
    explicit_queries: tuple[str, ...] | list[str] | None = None,
    excluded_video_ids: tuple[str, ...] | list[str] = (),
    deduplicate_against_source_paths: Sequence[Path | str] = (),
    deduplicate_against_source_sha256s: Sequence[str] = (),
    minimum_selection_count: int = 1,
    selection_ready_callback: Any = None,
    asset_ready_callback: Any = None,
):
    _bind_youtube_assets_dir(args, output)
    config = YouTubeAcquisitionConfig(
        max_results_per_query=args.youtube_max_results,
        max_downloads=args.youtube_max_downloads,
        min_duration_seconds=args.youtube_min_duration,
        max_duration_seconds=args.youtube_max_duration,
        max_height=args.youtube_max_height,
        max_file_size_bytes=args.youtube_max_file_size_mb * 1024 * 1024,
        timeout_seconds=args.youtube_timeout_seconds,
        max_transfer_seconds=args.youtube_max_transfer_seconds,
        headless=not args.youtube_browser_visible,
        browser_executable=args.youtube_browser_executable,
    )
    planner = _youtube_query_planner(
        args,
        output=output,
        ffmpeg=ffmpeg,
        ffprobe=ffprobe,
    )
    selector = _youtube_candidate_selector(
        args,
        output=output,
        ffmpeg=ffmpeg,
        ffprobe=ffprobe,
        minimum_selection_count=minimum_selection_count,
    )
    existing_title_identities = frozenset(
        identity
        for path in deduplicate_against_source_paths
        if (identity := _youtube_title_identity(Path(path))) is not None
    )
    existing_paths = frozenset(
        os.path.normcase(os.path.normpath(str(path)))
        for path in deduplicate_against_source_paths
    )
    existing_hashes = frozenset(deduplicate_against_source_sha256s)
    if deduplicate_against_source_paths:
        selector = _DistinctYouTubeTitleSelector(
            selector,
            existing_source_paths=deduplicate_against_source_paths,
        )

    def reject_duplicate_asset(
        _candidate: YouTubeCandidate, asset: DownloadedYouTubeAsset
    ) -> str | None:
        if os.path.normcase(os.path.normpath(str(asset.local_path))) in existing_paths:
            return "asset path already belongs to a frozen source"
        if asset.sha256 in existing_hashes:
            return "asset SHA-256 already belongs to a frozen source"
        if _youtube_title_identity(Path(asset.local_path)) in existing_title_identities:
            return "asset title duplicates a frozen source"
        return None

    dedup_identity = (
        {
            "policy": "supplement-verified-asset-dedup-v1",
            "source_paths": sorted(existing_paths),
            "source_sha256s": sorted(existing_hashes),
            "source_title_identities": sorted(existing_title_identities),
        }
        if deduplicate_against_source_paths
        else None
    )
    return acquire_youtube_materials(
        args.instruction,
        output_dir=output,
        assets_dir=args.youtube_assets_dir,
        config=config,
        explicit_queries=(
            args.youtube_query if explicit_queries is None else explicit_queries
        ),
        query_planner=planner,
        candidate_selector=selector,
        download=download,
        ffmpeg_path=ffmpeg,
        ffprobe_path=ffprobe,
        max_queries=args.youtube_max_queries,
        excluded_video_ids=excluded_video_ids,
        selection_ready_callback=selection_ready_callback,
        asset_ready_callback=asset_ready_callback,
        asset_rejection_reason=(
            reject_duplicate_asset if dedup_identity is not None else None
        ),
        asset_rejection_identity=dedup_identity,
    )


class _DistinctYouTubeTitleSelector:
    """Exclude known and same-batch title duplicates before downloading."""

    def __init__(
        self,
        delegate: Any,
        *,
        existing_source_paths: Sequence[Path | str],
    ) -> None:
        self.delegate = delegate
        self.existing_title_identities = frozenset(
            identity
            for path in existing_source_paths
            if (identity := _youtube_title_identity(Path(path))) is not None
        )

    def identity(self) -> dict[str, Any]:
        base = (
            self.delegate.identity()
            if self.delegate is not None
            else {"name": "query-diverse-ranked-selection-v1", "type": "deterministic"}
        )
        return {
            "name": "distinct-youtube-title-selection-v1",
            "delegate": base,
            "existing_title_identities": sorted(self.existing_title_identities),
        }

    def select(
        self,
        candidates: Sequence[YouTubeCandidate],
        *,
        instruction: str,
        queries: Sequence[str],
        limit: int,
    ) -> tuple[YouTubeCandidate, ...]:
        seen = set(self.existing_title_identities)
        eligible: list[YouTubeCandidate] = []
        for candidate in candidates:
            identity = _youtube_title_identity(Path(_asset_filename(candidate)))
            if identity is not None and identity in seen:
                continue
            eligible.append(candidate)
            if identity is not None:
                seen.add(identity)
        if self.delegate is not None:
            return self.delegate.select(
                eligible,
                instruction=instruction,
                queries=queries,
                limit=limit,
            )
        return select_diverse_candidates(eligible, queries=queries, limit=limit)


def _args_with_explicit_query_capacity(
    args: argparse.Namespace,
    queries: Sequence[str],
) -> argparse.Namespace:
    """Give every explicit backend/user query a real selection slot.

    Explicit queries are already the bounded output of the drafting or material
    feedback decision.  Silently applying the generic discovery defaults (six
    searches and three downloads) discards requested subjects and guarantees a
    later repair round.
    """

    adjusted = argparse.Namespace(**vars(args))
    required = len(tuple(value for value in queries if str(value).strip()))
    if required:
        adjusted.youtube_max_queries = max(
            int(args.youtube_max_queries), min(required, 12)
        )
        adjusted.youtube_max_downloads = max(
            int(args.youtube_max_downloads), min(required, 20)
        )
    return adjusted


def _args_with_initial_acquisition_capacity(
    args: argparse.Namespace,
    queries: Sequence[str],
) -> argparse.Namespace:
    """Reserve broad initial footage capacity without inflating gap repairs."""

    adjusted = _args_with_explicit_query_capacity(args, queries)
    minimum = int(
        getattr(
            adjusted,
            "youtube_initial_min_downloads",
            DEFAULT_INITIAL_YOUTUBE_MIN_DOWNLOADS,
        )
    )
    if not 1 <= minimum <= 20:
        raise ValueError("initial YouTube download minimum must be between 1 and 20")
    adjusted.youtube_max_downloads = max(
        int(adjusted.youtube_max_downloads),
        minimum,
    )
    return adjusted


def _youtube_video_id_from_path(value: Path | str) -> str:
    name = Path(value).name
    match = re.match(r"^youtube_([A-Za-z0-9_-]{11})(?:_|\.)", name)
    return match.group(1) if match else ""


def _resolved_inference_provider(args: argparse.Namespace) -> str:
    selected = str(getattr(args, "inference_provider", "auto") or "auto").strip().casefold()
    if selected not in INFERENCE_PROVIDERS:
        raise ValueError(
            f"inference provider must be one of {', '.join(INFERENCE_PROVIDERS)}"
        )
    cliproxy_config = getattr(args, "cliproxy_config", None)
    if selected in {"auto", "cliproxy"} and cliproxy_config is None:
        cliproxy_config = _runtime_cliproxy_config()
        if cliproxy_config is not None:
            args.cliproxy_config = cliproxy_config
    if selected == "openai" and cliproxy_config is not None:
        raise ValueError(
            f"--inference-provider {selected} cannot be combined with --cliproxy-config"
        )
    if selected == "cliproxy" and cliproxy_config is None:
        raise ValueError(
            "--inference-provider cliproxy requires --cliproxy-config"
        )
    if selected == "auto" and cliproxy_config is not None:
        return "cliproxy"
    return selected


def _runtime_cliproxy_config() -> Path | None:
    configured = os.environ.get("CLIPROXY_CONFIG")
    if configured:
        path = Path(configured).expanduser().resolve()
        if path.is_file():
            return path
    return None


def _inference_backend_configured(args: argparse.Namespace) -> bool:
    try:
        selected = _resolved_inference_provider(args)
    except ValueError:
        if (
            str(getattr(args, "inference_provider", "") or "").strip().casefold()
            == "cliproxy"
            and getattr(args, "cliproxy_config", None) is None
        ):
            return False
        raise
    if selected == "cliproxy":
        return True
    if selected == "tailscale_relay":
        try:
            return bool(_tailscale_relay_api_key())
        except ValueError:
            return False
    if selected == "openai":
        key_env = str(getattr(args, "openai_api_key_env", "") or "").strip()
        model = str(getattr(args, "openai_model", "") or "").strip()
        return bool(key_env and os.environ.get(key_env) and model)
    return bool(
        getattr(args, "config_toml", None)
        or all(
            os.environ.get(name)
            for name in ("LLM_BASE_URL", "LLM_API_KEY", "LLM_MODEL")
        )
        or all(
            os.environ.get(name)
            for name in ("OPENAI_BASE_URL", "OPENAI_API_KEY", "OPENAI_MODEL")
        )
    )


def _youtube_candidate_selector(
    args: argparse.Namespace,
    *,
    output: Path,
    ffmpeg: Path | None,
    ffprobe: Path | None,
    minimum_selection_count: int = 1,
):
    mode = str(getattr(args, "youtube_candidate_selector", "auto"))
    if mode == "deterministic":
        return None
    configured = _inference_backend_configured(args)
    if not configured:
        if mode == "llm":
            raise ValueError(
                "LLM YouTube candidate selection requires a configured backend"
            )
        return None
    if ffmpeg is None or ffprobe is None:
        raise ValueError(
            "LLM YouTube candidate selection requires FFmpeg and FFprobe backend setup"
        )
    backend = _youtube_query_backend(args, output, ffmpeg, ffprobe)
    return LLMYouTubeCandidateSelector(
        backend,
        minimum_selection_count=minimum_selection_count,
    )


def _youtube_query_planner(
    args: argparse.Namespace,
    *,
    output: Path,
    ffmpeg: Path | None,
    ffprobe: Path | None,
):
    if args.youtube_query_planner == "deterministic":
        return DeterministicYouTubeQueryPlanner()
    configured = _inference_backend_configured(args)
    if args.youtube_query_planner == "auto" and not configured:
        return DeterministicYouTubeQueryPlanner()
    if ffmpeg is None or ffprobe is None:
        message = "LLM YouTube query planning requires FFmpeg and FFprobe backend setup"
        if args.youtube_query_planner == "llm":
            raise ValueError(message)
        return DeterministicYouTubeQueryPlanner(fallback_reason=message)
    try:
        backend = _youtube_query_backend(args, output, ffmpeg, ffprobe)
    except Exception as exc:
        if args.youtube_query_planner == "llm":
            raise
        return DeterministicYouTubeQueryPlanner(
            fallback_reason=f"{type(exc).__name__}: {exc}"
        )
    llm = LLMYouTubeQueryPlanner(backend)
    if args.youtube_query_planner == "llm":
        return llm
    return FallbackYouTubeQueryPlanner(primary=llm)


def _youtube_query_backend(
    args: argparse.Namespace,
    output: Path,
    ffmpeg: Path,
    ffprobe: Path,
):
    kwargs = {
        "output_dir": output,
        "ffmpeg_path": ffmpeg,
        "ffprobe_path": ffprobe,
        "user_instruction": args.instruction or "YouTube source-footage discovery",
        "config_toml": args.config_toml,
        "llm_section": args.llm_section,
        "vlm_section": args.vlm_section,
        "funasr_model_path": args.funasr_model_path,
        "faster_whisper_vendor_path": args.faster_whisper_vendor_path,
        "faster_whisper_model_path": args.faster_whisper_model_path,
        "faster_whisper_python_path": args.faster_whisper_python_path,
        "asr_mode": args.asr_mode,
        "structured_request_limiter": _shared_structured_request_limiter(args),
    }
    inference_provider = _resolved_inference_provider(args)
    model_routes = _active_model_routes(output)
    kwargs["model_routes"] = model_routes
    if inference_provider == "auto":
        bundle = load_production_backends(**kwargs)
        return bundle.broll_need_backend if model_routes else bundle.semantic_ranker_backend
    if inference_provider in {"cliproxy", "tailscale_relay"}:
        with _selected_reasoning_provider_environment(
            args,
            args.cliproxy_model,
            vlm_model=args.cliproxy_vlm_model,
            timeout_seconds=args.cliproxy_timeout_seconds,
        ):
            bundle = load_production_backends(**kwargs)
            return bundle.broll_need_backend if model_routes else bundle.semantic_ranker_backend
    with _official_openai_provider_environment(
        api_key_env=args.openai_api_key_env,
        model=args.openai_model,
        timeout_seconds=args.openai_timeout_seconds,
    ):
        bundle = load_production_backends(**kwargs)
        return bundle.broll_need_backend if model_routes else bundle.semantic_ranker_backend


def _production_providers(
    args: argparse.Namespace,
    request: AutonomousEditRequest,
    output: Path,
    ffmpeg: Path,
    ffprobe: Path,
) -> AutonomousAgentProviders:
    bundle_kwargs = {
        "output_dir": output,
        "ffmpeg_path": ffmpeg,
        "ffprobe_path": ffprobe,
        "user_instruction": request.instruction
        or "Autonomous evidence-grounded multi-source edit",
        "config_toml": args.config_toml,
        "llm_section": args.llm_section,
        "vlm_section": args.vlm_section,
        "funasr_model_path": args.funasr_model_path,
        "faster_whisper_vendor_path": args.faster_whisper_vendor_path,
        "faster_whisper_model_path": args.faster_whisper_model_path,
        "faster_whisper_python_path": args.faster_whisper_python_path,
        "asr_mode": args.asr_mode,
        "structured_request_limiter": _shared_structured_request_limiter(args),
        "model_routes": _active_model_routes(output),
    }
    inference_provider = _resolved_inference_provider(args)
    if inference_provider == "openai":
        with _official_openai_provider_environment(
            api_key_env=args.openai_api_key_env,
            model=args.openai_model,
            timeout_seconds=args.openai_timeout_seconds,
        ):
            analysis_bundle = load_production_backends(**bundle_kwargs)
    elif inference_provider in {"cliproxy", "tailscale_relay"}:
        with _selected_reasoning_provider_environment(
            args,
            args.cliproxy_model,
            vlm_model=args.cliproxy_vlm_model,
            routing_model=args.cliproxy_routing_model,
            timeout_seconds=args.cliproxy_timeout_seconds,
        ):
            analysis_bundle = load_production_backends(**bundle_kwargs)
    else:
        analysis_bundle = load_production_backends(**bundle_kwargs)
    bundle = analysis_bundle
    planning_backend = None
    if inference_provider in {"cliproxy", "tailscale_relay"}:
        with _selected_reasoning_provider_environment(
            args,
            args.cliproxy_model,
            vlm_model=args.cliproxy_vlm_model,
            routing_model=args.cliproxy_routing_model,
            timeout_seconds=args.cliproxy_timeout_seconds,
        ):
            downstream_bundle = load_production_backends(**bundle_kwargs)
        planning_backend = (
            downstream_bundle.broll_need_backend
            if bundle_kwargs["model_routes"]
            else downstream_bundle.semantic_ranker_backend
        )
        retrieval_model = (args.cliproxy_retrieval_model or "").strip()
        if (
            not bundle_kwargs["model_routes"]
            and retrieval_model
            and retrieval_model != args.cliproxy_model.strip()
        ):
            with _selected_reasoning_provider_environment(
                args,
                retrieval_model,
                timeout_seconds=args.cliproxy_timeout_seconds,
            ):
                retrieval_bundle = load_production_backends(**bundle_kwargs)
            downstream_bundle = replace(
                downstream_bundle,
                semantic_ranker_backend=retrieval_bundle.semantic_ranker_backend,
            )
        # ASR is local and independent of the reasoning route. Every visual
        # backend uses the explicitly selected CLIProxy VLM model;
        # semantic ranking retains its independently selected model.
        # Cache reuse remains fail-closed through the VLM provider fingerprint.
        bundle = replace(
            downstream_bundle,
            asr_backend=analysis_bundle.asr_backend,
        )
    selected_planning_backend = planning_backend or bundle.semantic_ranker_backend
    astra_config = replace(selected_planning_backend.config, model="gpt-6-astra")
    def astra_failover_session(scope: str):
        circuit = PersistentModelCircuitBreaker(
            primary_model="gpt-6-astra",
            fallback_model="gpt-5.6-sol",
            secondary_fallback_model=None,
            base_url=astra_config.base_url,
            state_path=output / ".model_failover" / f"{scope}.json",
            model_four_attempts=True,
            primary_retry_delays_seconds=(5.0,),
            fallback_retry_delays_seconds=(5.0,),
            policy_version=ASTRA_SOL_FAILOVER_POLICY_VERSION,
        )
        return create_failover_session(
            circuit,
            request_limiter=selected_planning_backend.request_limiter,
        )
    planner = StructuredAutonomousPlanningProvider(
        OpenAICompatibleStructuredBackend(
            astra_config,
            session=astra_failover_session("planning"),
            request_limiter=selected_planning_backend.request_limiter,
        )
    )
    if (output / REALTIME_RESEARCH_DIRECTORY / "research_context.json").is_file():
        planner.set_research_context(load_research_context(output, instruction=request.instruction))
    # Keep independent audits for planning, render, and material decisions.
    # All three routes use Astra on the selected transport and credential.
    render_backend = OpenAICompatibleStructuredBackend(
        astra_config,
        session=astra_failover_session("render_planning"),
        request_limiter=selected_planning_backend.request_limiter,
    )
    render_planner = StructuredAutonomousPlanningProvider(render_backend)
    material_feedback_backend = OpenAICompatibleStructuredBackend(
        astra_config,
        session=astra_failover_session("material_feedback"),
        request_limiter=selected_planning_backend.request_limiter,
    )
    material_feedback_planner = StructuredAutonomousPlanningProvider(
        material_feedback_backend
    )
    selected_tts_backend = str(args.tts_backend or "auto").strip().casefold()
    key_env = str(args.minimax_api_key_env or "").strip()
    minimax_api_key = ""
    if selected_tts_backend in {"auto", "minimax"} and key_env:
        minimax_api_key = (os.environ.get(key_env) or "").strip()
        if not minimax_api_key:
            minimax_api_key = _read_minimax_api_key_file(
                args.minimax_api_key_file
            )
    if selected_tts_backend == "auto" and minimax_api_key:
        selected_tts_backend = "minimax"
    if selected_tts_backend == "minimax":
        if not key_env:
            tts = UnavailableProductionTTSProvider(
                "set --minimax-api-key-env to the environment variable containing the API key"
            )
        else:
            if not minimax_api_key:
                tts = UnavailableProductionTTSProvider(
                    f"set the {key_env} environment variable or populate the local "
                    f"MiniMax key file at {Path(args.minimax_api_key_file).expanduser().resolve()}"
                )
            else:
                tts = MiniMaxTTSProvider(
                    MiniMaxTTSConfig(
                        api_key=minimax_api_key,
                        endpoint=(
                            args.tts_base_url
                            or os.environ.get("MINIMAX_TTS_BASE_URL")
                            or MINIMAX_TTS_DEFAULT_ENDPOINT
                        ),
                        model=(
                            args.tts_model
                            or os.environ.get("MINIMAX_TTS_MODEL")
                            or "speech-2.8-hd"
                        ),
                        voice=(
                            args.tts_voice
                            or os.environ.get("MINIMAX_TTS_VOICE")
                            or "English_Kind-heartedGirl"
                        ),
                        speed=args.minimax_tts_speed,
                        volume=args.minimax_tts_volume,
                        pitch=args.minimax_tts_pitch,
                    )
                )
    else:
        base_url = (args.tts_base_url or os.environ.get("TTS_BASE_URL") or "").strip()
        api_key = (os.environ.get(args.tts_api_key_env) or "").strip()
        model = (args.tts_model or os.environ.get("TTS_MODEL") or "").strip()
        voice = (args.tts_voice or os.environ.get("TTS_VOICE") or "").strip()
        tts = None
    if selected_tts_backend != "minimax" and all((base_url, api_key, model, voice)):
        tts = OpenAICompatibleTTSProvider(
            OpenAICompatibleTTSConfig(
                base_url=base_url,
                api_key=api_key,
                model=model,
                voice=voice,
            )
        )
    elif selected_tts_backend != "minimax" and selected_tts_backend in {"auto", "edge-neural"}:
        try:
            tts = EdgeNeuralTTSProvider(
                EdgeNeuralTTSConfig(
                    ffmpeg_path=ffmpeg,
                    voice=args.edge_tts_voice,
                    rate=args.edge_tts_rate,
                    pitch=args.edge_tts_pitch,
                    volume=args.edge_tts_volume,
                )
            )
        except (FileNotFoundError, RuntimeError, ValueError) as exc:
            if selected_tts_backend == "auto" and os.name == "nt":
                try:
                    sapi_tts = WindowsSapiTTSProvider(
                        WindowsSapiTTSConfig(voice=args.sapi_voice)
                    )
                    sapi_tts.validate_runtime()
                    tts = sapi_tts
                except (FileNotFoundError, RuntimeError, ValueError) as sapi_exc:
                    tts = UnavailableProductionTTSProvider(
                        "Automatic TTS initialization failed; "
                        f"Edge Neural: {type(exc).__name__}: {exc}; "
                        f"Windows SAPI: {type(sapi_exc).__name__}: {sapi_exc}"
                    )
            else:
                tts = UnavailableProductionTTSProvider(
                    f"Edge Neural TTS initialization failed: {type(exc).__name__}: {exc}"
                )
    elif selected_tts_backend != "minimax" and os.name == "nt" and selected_tts_backend == "sapi":
        try:
            sapi_tts = WindowsSapiTTSProvider(
                WindowsSapiTTSConfig(voice=args.sapi_voice)
            )
            sapi_tts.validate_runtime()
            tts = sapi_tts
        except (FileNotFoundError, RuntimeError, ValueError) as exc:
            tts = UnavailableProductionTTSProvider(
                f"Windows SAPI TTS initialization failed: {type(exc).__name__}: {exc}"
            )
    elif selected_tts_backend != "minimax":
        tts = UnavailableProductionTTSProvider()
    return AutonomousAgentProviders(
        bundle,
        planner,
        tts,
        render_planner,
        material_feedback_planner,
    )


def _read_minimax_api_key_file(path: Path | str | None) -> str:
    if path is None:
        return ""
    resolved = Path(path).expanduser().resolve()
    if not resolved.exists():
        return ""
    if not resolved.is_file():
        raise ValueError(f"MiniMax API key path is not a file: {resolved}")
    raw = resolved.read_text(encoding="utf-8-sig")
    key = raw.strip()
    if not key:
        return ""
    if len(raw.splitlines()) != 1 or any(character.isspace() for character in key):
        raise ValueError("MiniMax API key file must contain exactly one non-whitespace line")
    return key


def _tailscale_relay_api_key() -> str:
    from_environment = (os.environ.get("TAILSCALE_RELAY_API_KEY") or "").strip()
    if from_environment:
        return from_environment
    configured_path = os.environ.get("TAILSCALE_RELAY_API_KEY_FILE")
    path = (
        Path(configured_path).expanduser()
        if configured_path
        else Path(__file__).resolve().parents[1] / ".secrets" / "tailscale_relay_api_key"
    )
    if not path.is_file():
        raise ValueError(
            "Tailscale Relay requires TAILSCALE_RELAY_API_KEY or the local key file "
            f"{path.resolve()}"
        )
    raw = path.read_text(encoding="utf-8-sig")
    key = raw.strip()
    if not key or len(raw.splitlines()) != 1 or any(character.isspace() for character in key):
        raise ValueError("Tailscale Relay API key file must contain one non-whitespace line")
    return key


def _selected_reasoning_provider_environment(
    args: argparse.Namespace,
    model: str,
    *,
    vlm_model: str | None = None,
    routing_model: str | None = None,
    timeout_seconds: float = 200.0,
) -> AbstractContextManager[None]:
    provider = _resolved_inference_provider(args)
    if provider == "cliproxy":
        return _cliproxy_provider_environment(
            args.cliproxy_config,
            model,
            vlm_model=vlm_model,
            routing_model=routing_model,
            timeout_seconds=timeout_seconds,
        )
    if provider == "tailscale_relay":
        return _tailscale_relay_provider_environment(
            model,
            vlm_model=vlm_model,
            routing_model=routing_model,
            timeout_seconds=timeout_seconds,
        )
    raise ValueError(f"unsupported reasoning transport: {provider}")


@contextmanager
def _official_openai_provider_environment(
    *,
    api_key_env: str,
    model: str,
    timeout_seconds: float = 180.0,
) -> Iterator[None]:
    key_env = str(api_key_env or "").strip()
    if not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", key_env):
        raise ValueError("OpenAI API key environment variable name is invalid")
    api_key = (os.environ.get(key_env) or "").strip()
    if not api_key:
        raise ValueError(f"official OpenAI inference requires the {key_env} environment variable")
    resolved_model = str(model or "").strip()
    if not resolved_model:
        raise ValueError("official OpenAI model is required")
    if not isinstance(timeout_seconds, (int, float)) or isinstance(timeout_seconds, bool):
        raise TypeError("OpenAI timeout must be numeric")
    if float(timeout_seconds) <= 0:
        raise ValueError("OpenAI timeout must be positive")
    overrides = {}
    for prefix in ("LLM", "VLM", "PLANNER"):
        overrides.update(
            {
                f"{prefix}_BASE_URL": OFFICIAL_OPENAI_BASE_URL,
                f"{prefix}_API_KEY": api_key,
                f"{prefix}_MODEL": resolved_model,
                f"{prefix}_API_MODE": "responses",
            }
        )
    overrides.update(
        {
            "AUTO_VIDEO_STRUCTURED_TIMEOUT_SECONDS": str(float(timeout_seconds)),
            "AUTO_VIDEO_STRUCTURED_MAX_RETRIES": "3",
        }
    )
    previous = {name: os.environ.get(name) for name in overrides}
    try:
        os.environ.update(overrides)
        yield
    finally:
        for name, value in previous.items():
            if value is None:
                os.environ.pop(name, None)
            else:
                os.environ[name] = value


@contextmanager
def _tailscale_relay_provider_environment(
    model: str,
    *,
    vlm_model: str | None = None,
    routing_model: str | None = None,
    timeout_seconds: float = 200.0,
) -> Iterator[None]:
    del model, vlm_model, routing_model
    base_url = (
        os.environ.get("TAILSCALE_RELAY_BASE_URL", "")
    ).strip().rstrip("/")
    parsed = urlparse(base_url)
    scheme = parsed.scheme.casefold()
    loopback_http = scheme == "http" and parsed.hostname in {
        "127.0.0.1",
        "localhost",
        "::1",
    }
    if not parsed.hostname or (scheme != "https" and not loopback_http):
        raise ValueError(
            "Tailscale Relay base URL must use HTTPS unless it is an HTTP "
            "loopback endpoint"
        )
    api_key = _tailscale_relay_api_key()
    resolved_model = str(
        os.environ.get("TAILSCALE_RELAY_PRIMARY_MODEL")
        or DEFAULT_TAILSCALE_RELAY_MODEL
    ).strip()
    resolved_vlm_model = str(
        os.environ.get("TAILSCALE_RELAY_VLM_MODEL")
        or resolved_model
    ).strip()
    resolved_routing_model = str(
        os.environ.get("TAILSCALE_RELAY_ROUTING_MODEL")
        or resolved_model
    ).strip()
    fallback_model = str(
        os.environ.get("TAILSCALE_RELAY_FALLBACK_MODEL")
        or DEFAULT_TAILSCALE_RELAY_FALLBACK_MODEL
    ).strip()
    secondary_fallback_model = str(
        os.environ.get("TAILSCALE_RELAY_SECONDARY_FALLBACK_MODEL")
        or DEFAULT_TAILSCALE_RELAY_SECONDARY_FALLBACK_MODEL
    ).strip()
    if not all(
        (
            resolved_model,
            resolved_vlm_model,
            resolved_routing_model,
            fallback_model,
        )
    ):
        raise ValueError("Tailscale Relay requires non-empty logical model names")
    if not isinstance(timeout_seconds, (int, float)) or isinstance(timeout_seconds, bool):
        raise TypeError("Tailscale Relay timeout must be numeric")
    if float(timeout_seconds) <= 0:
        raise ValueError("Tailscale Relay timeout must be positive")

    overrides: dict[str, str] = {
        "TAILSCALE_RELAY_HOST": parsed.hostname,
        "TAILSCALE_RELAY_MODEL_PREFIX": (
            ""
            if loopback_http
            else (
                os.environ.get("TAILSCALE_RELAY_MODEL_PREFIX")
                or "api_azure_openai_"
            ).strip()
        ),
        # Existing resume profiles retain the old 200s CLI value. The Relay's
        # measured tail latency needs a 400s per-attempt floor at transport time.
        "AUTO_VIDEO_STRUCTURED_TIMEOUT_SECONDS": str(max(400.0, float(timeout_seconds))),
        "AUTO_VIDEO_STRUCTURED_MAX_RETRIES": "1",
        "AUTO_VIDEO_OMIT_GENERATION_TOKEN_LIMIT": "true",
        "AUTO_VIDEO_MODEL_FAILOVER_ENABLED": "true",
        "AUTO_VIDEO_MODEL_FAILOVER_FALLBACK": fallback_model,
        "AUTO_VIDEO_MODEL_FAILOVER_SECONDARY_FALLBACK": (
            secondary_fallback_model
        ),
        "AUTO_VIDEO_PUBLIC_MEDIA_PROVIDER": (
            os.environ.get("AUTO_VIDEO_PUBLIC_MEDIA_PROVIDER") or "huggingface"
        ).strip(),
        "AUTO_VIDEO_HF_MEDIA_REPO_ID": (
            os.environ.get("AUTO_VIDEO_HF_MEDIA_REPO_ID", "")
        ).strip(),
        "AUTO_VIDEO_HF_MEDIA_REVISION": (
            os.environ.get("AUTO_VIDEO_HF_MEDIA_REVISION") or "main"
        ).strip(),
        "AUTO_VIDEO_HF_IMAGE_READ_MIRROR": os.environ.get(
            "AUTO_VIDEO_HF_IMAGE_READ_MIRROR", ""
        ).strip(),
    }
    for prefix in ("LLM", "PLANNER"):
        overrides.update(
            {
                f"{prefix}_BASE_URL": base_url,
                f"{prefix}_API_KEY": api_key,
                f"{prefix}_MODEL": resolved_model,
                f"{prefix}_API_MODE": "chat_completions",
            }
        )
    overrides.update(
        {
            "VLM_BASE_URL": base_url,
            "VLM_API_KEY": api_key,
            "VLM_MODEL": resolved_vlm_model,
            "VLM_API_MODE": "chat_completions",
            "ROUTER_BASE_URL": base_url,
            "ROUTER_API_KEY": api_key,
            "ROUTER_MODEL": resolved_routing_model,
            "ROUTER_API_MODE": "chat_completions",
            "ROUTER_MODEL_FAILOVER_ENABLED": "true",
            "ROUTER_MODEL_FAILOVER_FALLBACK": fallback_model,
            "ROUTER_MODEL_FAILOVER_SECONDARY_FALLBACK": (
                secondary_fallback_model
            ),
            "VLM_MODEL_FAILOVER_ENABLED": "true",
            "VLM_MODEL_FAILOVER_FALLBACK": fallback_model,
            "VLM_MODEL_FAILOVER_SECONDARY_FALLBACK": secondary_fallback_model,
        }
    )
    previous = {name: os.environ.get(name) for name in overrides}
    try:
        os.environ.update(overrides)
        yield
    finally:
        for name, value in previous.items():
            if value is None:
                os.environ.pop(name, None)
            else:
                os.environ[name] = value


@contextmanager
def _cliproxy_provider_environment(
    config_path: Path,
    model: str,
    *,
    vlm_model: str | None = None,
    routing_model: str | None = None,
    timeout_seconds: float = 200.0,
) -> Iterator[None]:
    import yaml

    resolved = Path(config_path).expanduser().resolve()
    if not resolved.is_file():
        raise FileNotFoundError(f"CLIProxy configuration does not exist: {resolved}")
    payload = yaml.safe_load(resolved.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise ValueError("CLIProxy configuration must contain an object")
    host = str(payload.get("host") or "").strip().casefold()
    if host not in {"", "127.0.0.1", "localhost", "::1"}:
        raise ValueError("autonomous Agent only accepts a loopback CLIProxy host")
    port = payload.get("port")
    if not isinstance(port, int) or isinstance(port, bool) or not 1 <= port <= 65535:
        raise ValueError("CLIProxy configuration requires a valid port")
    keys = payload.get("api-keys")
    if not isinstance(keys, list) or len(keys) != 1 or not isinstance(keys[0], str) or not keys[0].strip():
        raise ValueError("CLIProxy configuration requires one unambiguous inbound API key")
    if not isinstance(model, str) or not model.strip():
        raise ValueError("CLIProxy model is required")
    resolved_vlm_model = str(vlm_model or model).strip()
    if not resolved_vlm_model:
        raise ValueError("CLIProxy VLM model is required")
    resolved_routing_model = str(routing_model or model).strip()
    if not resolved_routing_model:
        raise ValueError("CLIProxy routing model is required")
    if not isinstance(timeout_seconds, (int, float)) or isinstance(timeout_seconds, bool):
        raise TypeError("CLIProxy timeout must be numeric")
    if float(timeout_seconds) <= 0:
        raise ValueError("CLIProxy timeout must be positive")
    tls = payload.get("tls")
    tls_enabled = isinstance(tls, dict) and tls.get("enable") is True
    scheme = "https" if tls_enabled else "http"
    base_url = f"{scheme}://127.0.0.1:{port}/v1"
    overrides = {}
    for prefix in ("LLM", "PLANNER"):
        overrides.update(
            {
                f"{prefix}_BASE_URL": base_url,
                f"{prefix}_API_KEY": keys[0].strip(),
                f"{prefix}_MODEL": model.strip(),
                f"{prefix}_API_MODE": "responses",
            }
        )
    overrides.update(
        {
            "VLM_BASE_URL": base_url,
            "VLM_API_KEY": keys[0].strip(),
            "VLM_MODEL": resolved_vlm_model,
            "VLM_API_MODE": "responses",
        }
    )
    overrides.update(
        {
            "ROUTER_BASE_URL": base_url,
            "ROUTER_API_KEY": keys[0].strip(),
            "ROUTER_MODEL": resolved_routing_model,
            "ROUTER_API_MODE": "responses",
            "ROUTER_MODEL_FAILOVER_ENABLED": "true",
            "ROUTER_MODEL_FAILOVER_FALLBACK": (
                "gpt-6-astra"
                if resolved_routing_model.casefold() == model.strip().casefold()
                else model.strip()
            ),
        }
    )
    overrides.update(
        {
            "VLM_MODEL_FAILOVER_ENABLED": "true",
            "VLM_MODEL_FAILOVER_FALLBACK": (
                "gpt-6-astra"
                if resolved_vlm_model.casefold() == model.strip().casefold()
                else model.strip()
            ),
        }
    )
    # CLIProxy already owns a bounded upstream retry policy.  One structured
    # client attempt avoids multiplicative 3x3 retries; semantic routing then
    # handles transient failures by deterministically splitting only the
    # affected shot batch, without weakening any content gate.
    overrides.update(
        {
            "AUTO_VIDEO_STRUCTURED_TIMEOUT_SECONDS": str(float(timeout_seconds)),
            "AUTO_VIDEO_STRUCTURED_MAX_RETRIES": "1",
        }
    )
    previous = {name: os.environ.get(name) for name in overrides}
    try:
        os.environ.update(overrides)
        yield
    finally:
        for name, value in previous.items():
            if value is None:
                os.environ.pop(name, None)
            else:
                os.environ[name] = value


def _media_tools(ffmpeg_arg: Path | None, ffprobe_arg: Path | None) -> tuple[Path, Path]:
    ffmpeg = _runtime_media_tool(
        "ffmpeg", ffmpeg_arg or os.environ.get("FFMPEG_BINARY")
    )
    ffprobe = _runtime_media_tool(
        "ffprobe", ffprobe_arg or os.environ.get("FFPROBE_BINARY")
    )
    if ffmpeg is None or ffprobe is None:
        raise ValueError("autonomous multi-source Agent requires FFmpeg and FFprobe")
    return ffmpeg, ffprobe


def _runtime_media_tool(name: str, explicit: Path | str | None) -> Path | None:
    resolved = resolve_executable(name, explicit)
    if resolved is not None:
        return resolved
    environment_root = Path(sys.executable).resolve().parent
    executable_names = (f"{name}.exe", name) if os.name == "nt" else (name,)
    for directory in (
        environment_root / "Library" / "bin",
        environment_root / "bin",
        environment_root,
    ):
        for executable_name in executable_names:
            candidate = directory / executable_name
            if candidate.is_file():
                return candidate.resolve()
    return None


def _write_v1_narration_sidecars(
    output: Path,
    authored: Mapping[str, Any],
) -> None:
    """Persist audit-only v1 authoring outputs without changing downstream inputs."""

    final_text = str(authored["final_text"])
    authority_units = bind_v1_authoring_narration_units(
        final_text,
        authored["narration_units"],
    )
    artifacts = {
        "narration_content_contract.json": dict(authored["content_contract"]),
        "canonical_narration_base.json": {
            "schema_version": "1.0.0",
            **dict(authored["canonical_narration_base"]),
            "chapter_structure": list(
                authored.get("narrative_outline", {}).get("chapters", ())
            ),
            "narration_units": [dict(value) for value in authority_units],
            "required_claims": list(
                authored.get("content_contract", {}).get(
                    "spoken_required_claims",
                    authored.get("content_contract", {}).get(
                        "must_preserve_facts", ()
                    ),
                )
            ),
            "required_entities": [
                str(row.get("name") or "")
                for row in authored.get("content_contract", {}).get(
                    "entities_and_places", ()
                )
                if isinstance(row, Mapping) and str(row.get("name") or "")
            ],
            "estimated_duration_seconds": float(
                authored["estimated_duration"]["estimated_duration_seconds"]
            ),
            "generation_provenance": {
                "authoritative_writer": "Narration Writer",
                "authoring_version": authored["authoring_version"],
                "source_stage": str(
                    authored.get("authoring_provenance", {}).get("strategy")
                    or "single_pass_audience_ready_full_text_v1"
                ),
            },
        },
        "narration_draft.json": {
            "schema_version": "1.0.0",
            "authoring_mode": FULL_CONTINUOUS_V1_MODE,
            "authoring_version": authored["authoring_version"],
            **dict(authored["draft"]),
        },
        "narration_final.json": {
            "schema_version": "1.0.0",
            "authoring_mode": FULL_CONTINUOUS_V1_MODE,
            "authoring_version": authored["authoring_version"],
            "language": authored["language"],
            "full_text": final_text,
            "final_narration_hash": authored["final_narration_hash"],
            "estimated_duration": dict(authored["estimated_duration"]),
        },
        "narration_assurance.json": {
            "schema_version": "1.0.0",
            "authoring_mode": FULL_CONTINUOUS_V1_MODE,
            "authoring_version": authored["authoring_version"],
            "assurance": dict(authored["assurance"]),
            "repairs": list(authored["repairs"]),
            "segmentation_reconstructs_final": authored[
                "segmentation_reconstructs_final"
            ],
        },
        "narration_units.json": {
            "schema_version": "1.0.0",
            "authoring_mode": FULL_CONTINUOUS_V1_MODE,
            "final_narration_hash": authored["final_narration_hash"],
            "units": list(authored["narration_units"]),
            "reconstructed_text_matches_final": (
                "".join(str(row["text"]) for row in authored["narration_units"])
                == final_text
            ),
        },
    }
    for name, payload in artifacts.items():
        payload["fingerprint"] = fingerprint(payload)
        write_json_atomic(output / name, payload)


def _write_text_atomic(path: Path, value: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            newline="\n",
            dir=path.parent,
            prefix=f".{path.name}.",
            suffix=".tmp",
            delete=False,
        ) as handle:
            handle.write(value)
            handle.flush()
            os.fsync(handle.fileno())
            temporary = Path(handle.name)
        os.replace(temporary, path)
    finally:
        if temporary is not None and temporary.exists():
            temporary.unlink()


if __name__ == "__main__":
    raise SystemExit(main())
