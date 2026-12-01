from __future__ import annotations

import hashlib
import os
import sys
import tomllib
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Mapping

from auto_video.audio_intelligence.asr_pipeline import ASRBackend
from auto_video.audio_intelligence.production_asr import (
    LocalFasterWhisperBackend,
    LocalFasterWhisperConfig,
    LocalFunASRConfig,
    LocalFunASRBackend,
    OpenAICompatibleASRBackend,
    RemoteTranscriptionConfig,
    find_cached_funasr_models,
)
from auto_video.editing_agent import (
    MultimodalEditingAgent,
    MultimodalEditingPlanner,
    OpenAICompatibleClipReasoningBackend,
)
from auto_video.model_inference import (
    OpenAICompatibleInferenceConfig,
    OpenAICompatibleStructuredBackend,
)
from auto_video.model_inference.model_failover import (
    EDIT_RETRIEVAL_RETRY_POLICY_VERSION,
    ASTRA_SOL_FAILOVER_POLICY_VERSION,
    ASTRA_SOL_TERRA_FAILOVER_POLICY_VERSION,
    ASTRA_TERRA_SOL_FAILOVER_POLICY_VERSION,
    SOL_ASTRA_TERRA_FAILOVER_POLICY_VERSION,
    TERRA_SOL_ASTRA_FAILOVER_POLICY_VERSION,
    MODEL_FAILOVER_POLICY_VERSION,
    ModelFailoverSession,
    PersistentModelCircuitBreaker,
    SharedPhysicalRequestLimiter,
    SOL_ASTRA_FAILOVER_POLICY_VERSION,
    SOL_ASTRA_SHOT_VLM_POLICY_VERSION,
    TERRA_SOL_ROUTING_FAILOVER_POLICY_VERSION,
    TERRA_SOL_VLM_FAILOVER_POLICY_VERSION,
    create_failover_session,
)
from auto_video.model_inference.openai_api import (
    is_codex_oauth_model,
    is_loopback_base_url,
    is_tailscale_relay_base_url,
    normalize_api_mode,
)
from auto_video.model_inference.media_prefetch import RelayMediaPrefetcher
from auto_video.model_inference.public_media import (
    PublicMediaStore,
    public_media_store_from_environment,
)
from auto_video.shot_intelligence.beat_planner import (
    OpenAICompatibleNarrativeBeatPlanner,
    OpenAICompatiblePlannerConfig,
)
from auto_video.shot_intelligence.openai_compatible import (
    BatchedOpenAICompatibleVLMAnalyzer,
    OpenAICompatibleConfig,
)
from auto_video.shot_intelligence.semantic_timeline_critic import SemanticTimelineCritic
from auto_video.vlm_critic import OpenAICompatibleVLMCritic

EDITORIAL_MODEL_ROUTES_VERSION = "editorial-model-routes-v1"


@dataclass(frozen=True)
class ProductionBackendBundle:
    asr_backend: ASRBackend
    visual_analyzer: BatchedOpenAICompatibleVLMAnalyzer
    narrative_planner: OpenAICompatibleNarrativeBeatPlanner
    semantic_ranker_backend: OpenAICompatibleStructuredBackend
    semantic_vlm_backend: OpenAICompatibleStructuredBackend
    broll_need_backend: OpenAICompatibleStructuredBackend
    broll_ranker_backend: OpenAICompatibleStructuredBackend
    broll_vlm_backend: OpenAICompatibleStructuredBackend
    editing_planner_backend: OpenAICompatibleStructuredBackend
    timeline_critic: SemanticTimelineCritic
    editing_agent: MultimodalEditingAgent
    user_instruction: str
    semantic_router_backend: OpenAICompatibleStructuredBackend | None = None
    model_failover_circuits: Mapping[str, PersistentModelCircuitBreaker] = field(
        default_factory=dict
    )
    public_media_store: PublicMediaStore | None = None

    def identity(self) -> dict[str, Any]:
        identity = {
            "mode": "production",
            "user_instruction_sha256": hashlib.sha256(
                self.user_instruction.encode("utf-8")
            ).hexdigest(),
            "asr": _backend_identity(self.asr_backend),
            "vlm": _backend_identity(self.visual_analyzer),
            "narrative_planner": _backend_identity(self.narrative_planner),
            "semantic_candidate_ranker": _backend_identity(
                self.semantic_ranker_backend
            ),
            "semantic_candidate_vlm": _backend_identity(self.semantic_vlm_backend),
            "broll_need_generator": _backend_identity(self.broll_need_backend),
            "broll_candidate_ranker": _backend_identity(self.broll_ranker_backend),
            "broll_candidate_vlm": _backend_identity(self.broll_vlm_backend),
            "editing_planner": _backend_identity(self.editing_planner_backend),
            "critic": _backend_identity(self.timeline_critic),
            "editing_agent": _backend_identity(self.editing_agent),
        }
        if (
            self.semantic_router_backend is not None
            and self.semantic_router_backend is not self.semantic_ranker_backend
        ):
            identity["semantic_shot_router"] = _backend_identity(
                self.semantic_router_backend
            )
        return identity

    def report(self) -> dict[str, Any]:
        failover = {
            scope: {
                "identity": circuit.cache_identity,
                "state": circuit.state_snapshot(),
                "events": list(circuit.audit_records),
                "fallback_dispatch_count": circuit.fallback_dispatch_count,
            }
            for scope, circuit in self.model_failover_circuits.items()
        }
        calls = {
            "asr": list((self.asr_backend.provenance or {}).get("calls") or []),
            "vlm": list(self.visual_analyzer.audit_records),
            "narrative_planner": list(self.narrative_planner.audit_records),
            "semantic_candidate_ranker": list(
                self.semantic_ranker_backend.audit_records
            ),
            "semantic_candidate_vlm": list(self.semantic_vlm_backend.audit_records),
            "broll_need_generator": list(self.broll_need_backend.audit_records),
            "broll_candidate_ranker": list(self.broll_ranker_backend.audit_records),
            "broll_candidate_vlm": list(self.broll_vlm_backend.audit_records),
            "editing_planner": list(self.editing_planner_backend.audit_records),
            "critic": list(self.timeline_critic.audit_records),
            "editing_agent": list(
                getattr(
                    getattr(self.editing_agent.planner, "reasoning_backend", None),
                    "audit_records",
                    [],
                )
            ),
            "editing_agent_vlm": list(
                getattr(self.editing_agent.vlm_critic, "audit_records", [])
            ),
        }
        if (
            self.semantic_router_backend is not None
            and self.semantic_router_backend is not self.semantic_ranker_backend
        ):
            calls["semantic_shot_router"] = list(
                self.semantic_router_backend.audit_records
            )
        return {
            "schema_version": "2.0.0",
            "mode": "production",
            "fallback_used": any(
                circuit.fallback_dispatch_count > 0
                for circuit in self.model_failover_circuits.values()
            ),
            "embedding_call_count": 0,
            "legacy_retrieval_artifacts_reused": False,
            "backends": self.identity(),
            "calls": calls,
            "batch_cache": {
                "editing_agent_reasoning": list(
                    getattr(
                        getattr(
                            self.editing_agent.planner,
                            "reasoning_backend",
                            None,
                        ),
                        "cache_audit_records",
                        [],
                    )
                ),
                "editing_agent_vlm": list(
                    getattr(
                        self.editing_agent.vlm_critic,
                        "cache_audit_records",
                        [],
                    )
                ),
            },
            "model_failover": failover,
            "public_media": {
                "identity": (
                    dict(self.public_media_store.identity)
                    if self.public_media_store is not None
                    else None
                ),
                "calls": (
                    list(self.public_media_store.audit_records)
                    if self.public_media_store is not None
                    else []
                ),
                "prefetch": (
                    list(self.public_media_store.prefetcher.audit_records)
                    if self.public_media_store is not None
                    and self.public_media_store.prefetcher is not None
                    else []
                ),
            },
            "credentials": {
                "llm_present": bool(self.editing_planner_backend.config.api_key),
                "vlm_present": bool(self.visual_analyzer.config.api_key),
                "asr_remote_credential_present": bool(
                    getattr(getattr(self.asr_backend, "config", None), "api_key", "")
                ),
            },
            "secrets_recorded": False,
        }


def load_production_backends(
    *,
    output_dir: Path,
    ffmpeg_path: Path,
    ffprobe_path: Path,
    user_instruction: str,
    config_toml: Path | None = None,
    llm_section: str = "llm",
    vlm_section: str = "vlm",
    funasr_model_path: Path | None = None,
    faster_whisper_vendor_path: Path | None = None,
    faster_whisper_model_path: Path | None = None,
    faster_whisper_python_path: Path | None = None,
    asr_mode: str = "auto",
    structured_request_limiter: SharedPhysicalRequestLimiter | None = None,
    model_routes: str | None = None,
) -> ProductionBackendBundle:
    if model_routes not in {None, EDITORIAL_MODEL_ROUTES_VERSION}:
        raise ValueError(f"unsupported production model routes: {model_routes}")
    root_config = _load_toml(config_toml) if config_toml is not None else {}
    llm = _provider_config(
        root_config,
        llm_section,
        "LLM",
        fallback_prefix="OPENAI",
        alias_prefixes=("PLANNER",),
    )
    vlm = _provider_config(root_config, vlm_section, "VLM", fallback_prefix="OPENAI")
    public_media_store = public_media_store_from_environment(
        manifest_dir=output_dir / "public_media", base_url=vlm["base_url"],
    )
    if is_tailscale_relay_base_url(vlm["base_url"]) and public_media_store is None:
        raise ValueError("Relay image inference requires public URL transport")
    if (
        public_media_store is not None
        and is_tailscale_relay_base_url(vlm["base_url"])
        and not is_loopback_base_url(vlm["base_url"])
    ):
        public_media_store.prefetcher = RelayMediaPrefetcher(
            base_url=vlm["base_url"],
            api_key=vlm["api_key"],
        )
    router = _provider_config(
        root_config,
        llm_section,
        "ROUTER",
        fallback=llm,
    )
    base_llm = llm
    if model_routes == EDITORIAL_MODEL_ROUTES_VERSION:
        llm = {**llm, "model": "gpt-6-astra"}
    llm_failover = _model_failover_circuit(
        config=llm,
        scope="llm",
        output_dir=output_dir,
        enabled_override=True if model_routes else None,
        fallback_override="gpt-5.6-sol" if model_routes else None,
    )
    vlm_failover = _model_failover_circuit(
        config=vlm,
        scope="vlm",
        output_dir=output_dir,
    )
    router_is_llm = router == llm
    router_failover = (
        llm_failover
        if router_is_llm
        else _model_failover_circuit(
            config=router,
            scope="router",
            output_dir=output_dir,
        )
    )
    asr = _build_asr_backend(
        mode=asr_mode,
        output_dir=output_dir,
        ffmpeg_path=ffmpeg_path,
        ffprobe_path=ffprobe_path,
        funasr_model_path=funasr_model_path,
        faster_whisper_vendor_path=faster_whisper_vendor_path,
        faster_whisper_model_path=faster_whisper_model_path,
        faster_whisper_python_path=faster_whisper_python_path,
        remote_fallback=base_llm,
    )
    visual_analyzer = BatchedOpenAICompatibleVLMAnalyzer(
        OpenAICompatibleConfig(
            base_url=vlm["base_url"],
            api_key=vlm["api_key"],
            model=vlm["model"],
            max_tokens=None,
            timeout_seconds=float(
                os.environ.get("AUTO_VIDEO_STRUCTURED_TIMEOUT_SECONDS", "200.0")
            ),
            temperature=(
                None
                if is_tailscale_relay_base_url(vlm["base_url"])
                else _chat_temperature(vlm["model"])
            ),
            response_format="json_schema",
            image_detail="low",
            max_retries=(
                1
                if vlm_failover is not None
                and vlm_failover.model_four_attempts
                else 6
            ),
            api_mode=vlm["api_mode"],
        ),
        session=_failover_session(
            vlm_failover,
            request_limiter=structured_request_limiter,
        ),
        request_limiter=structured_request_limiter,
        public_media_store=public_media_store,
    )
    if public_media_store is None:
        import json
        from auto_video.model_inference.model_failover import public_media_to_inline_transport_allowed
        from auto_video.multi_source.editing.common import fingerprint
        profile_paths = [output_dir / "resume_runtime_profile.json"]
        archived_profile = output_dir / "resume_runtime_profile.before_inline_image_transport.json"
        migration_audit = output_dir / "resume_runtime_profile_inline_image_transport.json"
        if archived_profile.is_file() and migration_audit.is_file():
            profile_paths.append(archived_profile)
        for profile_path in profile_paths:
            if not profile_path.is_file():
                continue
            import json
            from auto_video.model_inference.model_failover import public_media_to_inline_transport_allowed
            from auto_video.multi_source.editing.common import fingerprint
            profile = json.loads(profile_path.read_text(encoding="utf-8"))
            if profile.get("fingerprint") == fingerprint({k: v for k, v in profile.items() if k != "fingerprint"}):
                previous = profile.get("provider_identity", {}).get("production_backends", {}).get("vlm", {})
                active = _backend_identity(visual_analyzer)
                active.pop("analysis_prompt_sha256", None)
                if profile.get("arguments", {}).get("inference_provider") == "cliproxy" and public_media_to_inline_transport_allowed(previous, active):
                    visual_analyzer.inline_transport_previous_namespaces = (
                        visual_analyzer.inline_transport_cache_namespace(previous["public_media"]),
                    )
                    break
        if not getattr(visual_analyzer, "inline_transport_previous_namespaces", ()):
            # Streaming acquisition can checkpoint source analysis before a
            # root runtime profile exists. Sealed source identities still bind
            # the exact model and analysis prompt for old frame-cache lookup.
            for state_path in sorted((output_dir / "sources").glob("*/stage_state.json")):
                state = json.loads(state_path.read_text(encoding="utf-8"))
                if state.get("fingerprint") != fingerprint({k: v for k, v in state.items() if k != "fingerprint"}):
                    continue
                previous = state.get("production_backend_identity", {}).get("vlm", {})
                if public_media_to_inline_transport_allowed(previous, _backend_identity(visual_analyzer)):
                    visual_analyzer.inline_transport_previous_namespaces = (
                        visual_analyzer.inline_transport_cache_namespace(previous["public_media"]),
                    )
                    break
    narrative_planner = OpenAICompatibleNarrativeBeatPlanner(
        OpenAICompatiblePlannerConfig(
            base_url=llm["base_url"],
            api_key=llm["api_key"],
            model=llm["model"],
            timeout=300.0,
            temperature=_chat_temperature(llm["model"]),
            max_retries=(
                1 if llm_failover is not None and llm_failover.model_four_attempts
                else 2
            ),
            api_mode=llm["api_mode"],
        ),
        user_instruction=user_instruction,
        session=_failover_session(
            llm_failover,
            request_limiter=structured_request_limiter,
        ),
        request_limiter=structured_request_limiter,
    )
    def structured(
        config: Mapping[str, str],
        failover: PersistentModelCircuitBreaker | None,
        *,
        public_media: bool = False,
        edit_retrieval: bool = False,
    ) -> OpenAICompatibleStructuredBackend:
        return _structured_backend(
            config,
            failover=failover,
            request_limiter=structured_request_limiter,
            public_media_store=(public_media_store if public_media else None),
            edit_retrieval_four_attempts=(
                edit_retrieval
                and failover is not None
                and failover.model_four_attempts
            ),
        )

    ranker_config = (
        {**llm, "model": "gpt-5.6-sol"}
        if model_routes == EDITORIAL_MODEL_ROUTES_VERSION
        else llm
    )
    ranker_failover = (
        _model_failover_circuit(
            config=ranker_config,
            scope="ranker",
            output_dir=output_dir,
            enabled_override=True,
            fallback_override="gpt-6-astra",
        )
        if model_routes == EDITORIAL_MODEL_ROUTES_VERSION
        else llm_failover
    )
    semantic_ranker_backend = structured(
        ranker_config, ranker_failover, edit_retrieval=True
    )
    semantic_router_backend = (
        semantic_ranker_backend
        if router_is_llm
        else structured(router, router_failover, edit_retrieval=True)
    )
    semantic_vlm_backend = structured(
        vlm, vlm_failover, public_media=True, edit_retrieval=True
    )
    broll_need_backend = structured(llm, llm_failover)
    broll_ranker_backend = structured(ranker_config, ranker_failover)
    broll_vlm_backend = structured(vlm, vlm_failover, public_media=True)
    editing_planner_backend = structured(llm, llm_failover)
    critic_backend = structured(vlm, vlm_failover, public_media=True)
    timeline_critic = SemanticTimelineCritic(critic_backend, batch_size=12)
    agent_reasoning = OpenAICompatibleClipReasoningBackend(
        structured(llm, llm_failover),
        user_instruction=user_instruction,
        cache_dir=output_dir / ".editing_agent_checkpoint",
    )
    agent_vlm = OpenAICompatibleVLMCritic(
        structured(vlm, vlm_failover, public_media=True),
        cache_dir=output_dir / ".editing_agent_checkpoint",
    )
    editing_agent = MultimodalEditingAgent(
        planner=MultimodalEditingPlanner(reasoning_backend=agent_reasoning),
        vlm_critic=agent_vlm,
    )
    return ProductionBackendBundle(
        asr_backend=asr,
        visual_analyzer=visual_analyzer,
        narrative_planner=narrative_planner,
        semantic_ranker_backend=semantic_ranker_backend,
        semantic_router_backend=semantic_router_backend,
        semantic_vlm_backend=semantic_vlm_backend,
        broll_need_backend=broll_need_backend,
        broll_ranker_backend=broll_ranker_backend,
        broll_vlm_backend=broll_vlm_backend,
        editing_planner_backend=editing_planner_backend,
        timeline_critic=timeline_critic,
        editing_agent=editing_agent,
        model_failover_circuits={
            scope: circuit
            for scope, circuit in (
                ("llm", llm_failover),
                ("ranker", ranker_failover if model_routes else None),
                ("vlm", vlm_failover),
                ("router", router_failover if not router_is_llm else None),
            )
            if circuit is not None
        },
        public_media_store=public_media_store,
        user_instruction=user_instruction.strip(),
    )


def _build_asr_backend(
    *,
    mode: str,
    output_dir: Path,
    ffmpeg_path: Path,
    ffprobe_path: Path,
    funasr_model_path: Path | None,
    faster_whisper_vendor_path: Path | None,
    faster_whisper_model_path: Path | None,
    faster_whisper_python_path: Path | None,
    remote_fallback: Mapping[str, str],
) -> ASRBackend:
    normalized = mode.strip().casefold()
    if normalized not in {"auto", "funasr", "faster-whisper", "remote"}:
        raise ValueError("ASR mode must be auto, funasr, faster-whisper, or remote")
    if normalized == "faster-whisper":
        auto_video_root = Path(__file__).resolve().parents[1]
        vendor_path = (
            faster_whisper_vendor_path.expanduser().resolve()
            if faster_whisper_vendor_path is not None
            else auto_video_root / "vendor" / "faster_whisper_1_2_1"
        )
        faster_model_path = (
            faster_whisper_model_path.expanduser().resolve()
            if faster_whisper_model_path is not None
            else auto_video_root / "models" / "faster-distil-whisper-large-v3"
        )
        python_path = (
            faster_whisper_python_path.expanduser().resolve()
            if faster_whisper_python_path is not None
            else Path(sys.executable).resolve()
        )
        return LocalFasterWhisperBackend(
            LocalFasterWhisperConfig(
                vendor_path=vendor_path,
                model_path=faster_model_path,
                work_dir=output_dir / "asr_work",
                worker_path=auto_video_root
                / "audio_intelligence"
                / "faster_whisper_worker.py",
                python_path=python_path,
                device=os.environ.get("ASR_DEVICE", "cuda"),
                compute_type=os.environ.get("ASR_COMPUTE_TYPE", "int8_float16"),
                language=os.environ.get("ASR_LANGUAGE", "en"),
            )
        )
    model_path = funasr_model_path.expanduser().resolve() if funasr_model_path else None
    if model_path is None and normalized in {"auto", "funasr"}:
        models = find_cached_funasr_models()
        model_path = models[0] if models else None
    if model_path is not None and normalized in {"auto", "funasr"}:
        return LocalFunASRBackend(
            LocalFunASRConfig(
                model_path=model_path,
                work_dir=output_dir / "asr_work",
                ffmpeg_path=ffmpeg_path,
                ffprobe_path=ffprobe_path,
                device="cuda" if os.environ.get("AUTO_VIDEO_FUNASR_CUDA_WORKER_URL") else "cpu",
                language=os.environ.get("ASR_LANGUAGE", "auto"),
                cuda_worker_url=os.environ.get("AUTO_VIDEO_FUNASR_CUDA_WORKER_URL") or None,
            )
        )
    if normalized == "funasr":
        raise RuntimeError("no complete cached FunASR model is available")
    base_url = _first(os.environ.get("ASR_BASE_URL"), remote_fallback.get("base_url"))
    api_key = _first(os.environ.get("ASR_API_KEY"), remote_fallback.get("api_key"))
    model = _first(os.environ.get("ASR_MODEL"), "gpt-4o-transcribe-diarize")
    return OpenAICompatibleASRBackend(
        RemoteTranscriptionConfig(
            base_url=base_url,
            api_key=api_key,
            model=model,
            work_dir=output_dir / "asr_work",
            ffmpeg_path=ffmpeg_path,
            ffprobe_path=ffprobe_path,
            language=os.environ.get("ASR_LANGUAGE", ""),
        )
    )


def _structured_backend(
    config: Mapping[str, str],
    *,
    failover: PersistentModelCircuitBreaker | None = None,
    request_limiter: SharedPhysicalRequestLimiter | None = None,
    public_media_store: PublicMediaStore | None = None,
    edit_retrieval_four_attempts: bool = False,
) -> OpenAICompatibleStructuredBackend:
    timeout_seconds = float(
        os.environ.get("AUTO_VIDEO_STRUCTURED_TIMEOUT_SECONDS", "180.0")
    )
    max_retries = (
        1 if edit_retrieval_four_attempts
        or failover is not None and failover.model_four_attempts
        else int(os.environ.get("AUTO_VIDEO_STRUCTURED_MAX_RETRIES", "3"))
    )
    backend = OpenAICompatibleStructuredBackend(
        OpenAICompatibleInferenceConfig(
            base_url=config["base_url"],
            api_key=config["api_key"],
            model=config["model"],
            timeout_seconds=timeout_seconds,
            max_retries=max_retries,
            temperature=_chat_temperature(config["model"]),
            api_mode=config["api_mode"],
        ),
        session=_failover_session(failover, request_limiter=request_limiter),
        request_limiter=request_limiter,
        public_media_store=public_media_store,
    )
    backend.semantic_retrieval_four_attempts = edit_retrieval_four_attempts
    backend.semantic_retrieval_retry_policy = (
        EDIT_RETRIEVAL_RETRY_POLICY_VERSION
        if edit_retrieval_four_attempts else None
    )
    return backend


def _failover_session(
    circuit: PersistentModelCircuitBreaker | None,
    *,
    request_limiter: SharedPhysicalRequestLimiter | None = None,
) -> ModelFailoverSession | None:
    return (
        create_failover_session(circuit, request_limiter=request_limiter)
        if circuit is not None
        else None
    )


def _model_failover_circuit(
    *,
    config: Mapping[str, str],
    scope: str,
    output_dir: Path,
    enabled_override: bool | None = None,
    fallback_override: str | None = None,
    secondary_fallback_override: str | None = None,
) -> PersistentModelCircuitBreaker | None:
    enabled_setting = os.environ.get(
        f"{scope.upper()}_MODEL_FAILOVER_ENABLED",
        os.environ.get("AUTO_VIDEO_MODEL_FAILOVER_ENABLED", "auto"),
    ).strip().casefold()
    if enabled_setting not in {"auto", "1", "true", "yes", "on", "0", "false", "no", "off"}:
        raise ValueError(
            "AUTO_VIDEO_MODEL_FAILOVER_ENABLED must be auto, true, or false"
        )
    primary_model = config["model"].strip()
    fallback_model = _first(
        fallback_override,
        os.environ.get(f"{scope.upper()}_MODEL_FAILOVER_FALLBACK"),
        os.environ.get("AUTO_VIDEO_MODEL_FAILOVER_FALLBACK"),
        "gpt-5.6-sol" if _is_astra_model(primary_model) else "gpt-6-astra",
    )
    secondary_fallback_model = _first(
        secondary_fallback_override,
        os.environ.get(
            f"{scope.upper()}_MODEL_FAILOVER_SECONDARY_FALLBACK"
        ),
        os.environ.get("AUTO_VIDEO_MODEL_FAILOVER_SECONDARY_FALLBACK"),
    )
    terra_to_sol = (
        scope in {"vlm", "router"}
        and _is_terra_model(primary_model)
        and _is_sol_model(fallback_model)
    )
    enabled = enabled_override if enabled_override is not None else (
        _is_sol_model(primary_model) or _is_astra_model(primary_model) or terra_to_sol
        if enabled_setting == "auto"
        else enabled_setting in {"1", "true", "yes", "on"}
    )
    if not enabled:
        return None
    if primary_model.casefold() == fallback_model.casefold():
        return None
    if secondary_fallback_model.casefold() in {
        primary_model.casefold(),
        fallback_model.casefold(),
    }:
        secondary_fallback_model = ""
    cooldown_seconds = float(
        os.environ.get("AUTO_VIDEO_MODEL_FAILOVER_COOLDOWN_SECONDS", "300")
    )
    if cooldown_seconds <= 0:
        raise ValueError(
            "AUTO_VIDEO_MODEL_FAILOVER_COOLDOWN_SECONDS must be positive"
        )
    shot_vlm_retry = (
        scope == "vlm"
        and is_tailscale_relay_base_url(config["base_url"])
        and _is_sol_model(primary_model)
        and _is_astra_model(fallback_model)
        and not secondary_fallback_model
    )
    model_four_retry = (
        _is_sol_model(primary_model) and _is_astra_model(fallback_model)
    ) or (
        _is_astra_model(primary_model) and _is_sol_model(fallback_model)
    )
    if model_four_retry:
        secondary_fallback_model = ""
    return PersistentModelCircuitBreaker(
        primary_model=primary_model,
        fallback_model=fallback_model,
        secondary_fallback_model=secondary_fallback_model or None,
        base_url=config["base_url"],
        state_path=output_dir / ".model_failover" / f"{scope}.json",
        cooldown_seconds=cooldown_seconds,
        model_four_attempts=model_four_retry,
        primary_retry_delays_seconds=(5.0,) if model_four_retry else (10.0, 20.0, 30.0),
        fallback_retry_delays_seconds=(5.0,) if model_four_retry else (10.0, 20.0, 30.0),
        policy_version=(
            SOL_ASTRA_SHOT_VLM_POLICY_VERSION
            if shot_vlm_retry
            else ASTRA_SOL_TERRA_FAILOVER_POLICY_VERSION
            if (
                secondary_fallback_model
                and _is_astra_model(primary_model)
                and _is_sol_model(fallback_model)
                and _is_terra_model(secondary_fallback_model)
            )
            else SOL_ASTRA_TERRA_FAILOVER_POLICY_VERSION
            if (
                secondary_fallback_model
                and _is_sol_model(primary_model)
                and _is_astra_model(fallback_model)
                and _is_terra_model(secondary_fallback_model)
            )
            else TERRA_SOL_ASTRA_FAILOVER_POLICY_VERSION
            if (
                secondary_fallback_model
                and _is_terra_model(primary_model)
                and _is_sol_model(fallback_model)
            )
            else ASTRA_TERRA_SOL_FAILOVER_POLICY_VERSION
            if secondary_fallback_model
            else TERRA_SOL_VLM_FAILOVER_POLICY_VERSION
            if terra_to_sol and scope == "vlm"
            else TERRA_SOL_ROUTING_FAILOVER_POLICY_VERSION
            if terra_to_sol and scope == "router"
            else SOL_ASTRA_FAILOVER_POLICY_VERSION
            if _is_sol_model(primary_model) and _is_astra_model(fallback_model)
            else ASTRA_SOL_FAILOVER_POLICY_VERSION
            if _is_astra_model(primary_model) and _is_sol_model(fallback_model)
            else MODEL_FAILOVER_POLICY_VERSION
        ),
    )


def _is_sol_model(model: str) -> bool:
    normalized = model.strip().casefold()
    return normalized == "sol" or normalized.endswith("-sol")


def _is_terra_model(model: str) -> bool:
    normalized = model.strip().casefold()
    return normalized == "terra" or normalized.endswith("-terra")


def _is_astra_model(model: str) -> bool:
    normalized = model.strip().casefold()
    return normalized == "astra" or normalized.endswith("-astra")


def _chat_temperature(model: str) -> float:
    return 1.0 if is_codex_oauth_model(model) else 0.0


def _provider_config(
    root: Mapping[str, Any],
    section_path: str,
    prefix: str,
    *,
    fallback_prefix: str | None = None,
    fallback: Mapping[str, str] | None = None,
    default_model: str = "",
    alias_prefixes: tuple[str, ...] = (),
) -> dict[str, str]:
    section = _section(root, section_path)
    other = fallback or {}
    fallback_base = os.environ.get(f"{fallback_prefix}_BASE_URL") if fallback_prefix else None
    fallback_key = os.environ.get(f"{fallback_prefix}_API_KEY") if fallback_prefix else None
    fallback_model = os.environ.get(f"{fallback_prefix}_MODEL") if fallback_prefix else None
    fallback_api_mode = (
        os.environ.get(f"{fallback_prefix}_API_MODE") if fallback_prefix else None
    )
    base_url = _first(
        os.environ.get(f"{prefix}_BASE_URL"),
        *(os.environ.get(f"{alias}_BASE_URL") for alias in alias_prefixes),
        fallback_base,
        section.get("base_url"),
        other.get("base_url"),
    )
    api_key = _first(
        os.environ.get(f"{prefix}_API_KEY"),
        *(os.environ.get(f"{alias}_API_KEY") for alias in alias_prefixes),
        fallback_key,
        section.get("api_key"),
        other.get("api_key"),
    )
    model = _first(
        os.environ.get(f"{prefix}_MODEL"),
        *(os.environ.get(f"{alias}_MODEL") for alias in alias_prefixes),
        fallback_model,
        section.get("model"),
        default_model,
        other.get("model"),
    )
    api_mode = _first(
        os.environ.get(f"{prefix}_API_MODE"),
        *(os.environ.get(f"{alias}_API_MODE") for alias in alias_prefixes),
        fallback_api_mode,
        section.get("api_mode"),
        other.get("api_mode"),
        "auto",
    )
    missing = [name for name, value in (("base_url", base_url), ("api_key", api_key), ("model", model)) if not value]
    if missing:
        raise ValueError(f"missing {prefix} production configuration: {', '.join(missing)}")
    return {
        "base_url": base_url,
        "api_key": api_key,
        "model": model,
        "api_mode": normalize_api_mode(api_mode),
    }


def _load_toml(path: Path) -> dict[str, Any]:
    resolved = path.expanduser().resolve()
    if not resolved.is_file():
        raise FileNotFoundError(resolved)
    payload = tomllib.loads(resolved.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise ValueError("TOML configuration must contain an object")
    return payload


def _section(root: Mapping[str, Any], path: str) -> Mapping[str, Any]:
    value: Any = root
    for part in path.split("."):
        if not isinstance(value, Mapping) or part not in value:
            return {}
        value = value[part]
    return value if isinstance(value, Mapping) else {}


def _first(*values: Any) -> str:
    for value in values:
        if value is not None and str(value).strip():
            return str(value).strip()
    return ""


def _backend_identity(backend: Any) -> dict[str, Any]:
    config = getattr(backend, "config", None)
    if config is None and hasattr(backend, "backend"):
        config = getattr(backend.backend, "config", None)
    reasoning = getattr(getattr(backend, "planner", None), "reasoning_backend", None)
    if config is None and reasoning is not None:
        config = getattr(getattr(reasoning, "backend", None), "config", None)
    provenance = getattr(backend, "provenance", None)
    provenance = provenance if isinstance(provenance, Mapping) else {}
    base_url = str(getattr(config, "base_url", "")) if config is not None else ""
    model = _first(
        getattr(backend, "model_name", None),
        getattr(config, "model", None) if config is not None else None,
        getattr(getattr(backend, "backend", None), "model_name", None),
        getattr(reasoning, "model_name", None),
        provenance.get("model"),
    )
    api_mode = _first(
        getattr(backend, "api_mode", None),
        getattr(getattr(backend, "backend", None), "api_mode", None),
        getattr(reasoning, "api_mode", None),
        getattr(getattr(reasoning, "backend", None), "api_mode", None),
        getattr(config, "api_mode", None) if config is not None else None,
    )
    sessions = (
        getattr(backend, "session", None),
        getattr(getattr(backend, "backend", None), "session", None),
        getattr(getattr(reasoning, "backend", None), "session", None),
    )
    failover_identity = next(
        (
            dict(session.failover_identity)
            for session in sessions
            if isinstance(getattr(session, "failover_identity", None), Mapping)
        ),
        None,
    )
    identity = {
        "class": f"{type(backend).__module__}.{type(backend).__qualname__}",
        "name": str(getattr(backend, "name", type(backend).__name__)),
        "model": model or None,
        "api_mode": api_mode or None,
        "endpoint_type": (
            "local"
            if isinstance(backend, (LocalFunASRBackend, LocalFasterWhisperBackend))
            else "openai-compatible" if base_url else "composite"
        ),
        "base_url": base_url or None,
        "credential_present": bool(getattr(config, "api_key", "")) if config is not None else False,
        "production_backend": True,
        "fallback": failover_identity,
    }
    retry_policy = getattr(backend, "semantic_retrieval_retry_policy", None)
    if retry_policy:
        identity["semantic_retrieval_retry_policy"] = retry_policy
    request_context_fingerprint = getattr(
        backend, "request_context_fingerprint", None
    )
    if request_context_fingerprint:
        identity["request_context_fingerprint"] = str(
            request_context_fingerprint
        )
    analysis_prompt_sha256 = getattr(backend, "prompt_hash", None)
    if analysis_prompt_sha256:
        # A source-analysis checkpoint is semantic output, so changing the
        # prompt that produced it must invalidate reuse even when the physical
        # VLM model and endpoint are unchanged.
        identity["analysis_prompt_sha256"] = str(analysis_prompt_sha256)
    public_media_identity = getattr(backend, "public_media_identity", None)
    if isinstance(public_media_identity, Mapping):
        identity["public_media"] = dict(public_media_identity)
    return identity
