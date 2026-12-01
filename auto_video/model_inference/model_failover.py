from __future__ import annotations

import copy
import hashlib
import json
import os
import threading
import time
import uuid
from collections import deque
from contextlib import contextmanager, nullcontext
from dataclasses import dataclass
from datetime import datetime, timezone
from email.utils import parsedate_to_datetime
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence
from urllib.parse import urlsplit

import requests

from .openai_api import requests_session_for_base_url


MODEL_FAILOVER_POLICY_VERSION = "sol-terra-primary-backoff-circuit-v2"
SOL_ASTRA_FAILOVER_POLICY_VERSION = "sol-astra-primary-backoff-circuit-v1"
SOL_ASTRA_SHOT_VLM_POLICY_VERSION = "sol-astra-shot-vlm-2x2-five-second-v1"
EDIT_RETRIEVAL_RETRY_POLICY_VERSION = "sol-astra-edit-retrieval-2x2-five-second-v1"
ASTRA_SOL_FAILOVER_POLICY_VERSION = "astra-sol-primary-backoff-circuit-v1"
TERRA_SOL_VLM_FAILOVER_POLICY_VERSION = (
    "terra-sol-vlm-primary-backoff-circuit-v1"
)
TERRA_SOL_ROUTING_FAILOVER_POLICY_VERSION = (
    "terra-sol-semantic-routing-primary-backoff-circuit-v1"
)
ASTRA_TERRA_SOL_FAILOVER_POLICY_VERSION = (
    "astra-terra-sol-primary-backoff-circuit-v1"
)
TERRA_SOL_ASTRA_FAILOVER_POLICY_VERSION = (
    "terra-sol-astra-primary-backoff-circuit-v1"
)
ASTRA_SOL_TERRA_FAILOVER_POLICY_VERSION = (
    "astra-sol-terra-primary-backoff-circuit-v1"
)
SOL_ASTRA_TERRA_FAILOVER_POLICY_VERSION = (
    "sol-astra-terra-primary-backoff-circuit-v1"
)


def sol_only_backend_identity(previous: Mapping[str, Any]) -> dict[str, Any]:
    """Project the three established Relay routes onto Terra-free successors.

    Only the model route and its policy version may change. Other provider
    identity fields are preserved for an audited resume comparison.
    """

    result = copy.deepcopy(dict(previous))
    route = result.get("fallback")
    if not isinstance(route, dict):
        return result
    primary = route.get("primary_model")
    fallback = route.get("fallback_model")
    secondary = route.get("secondary_fallback_model")
    if (
        result.get("model") == primary == "gpt-5.6-terra"
        and fallback == "gpt-5.6-sol"
        and secondary == "gpt-6-astra"
        and route.get("policy_version")
        in {
            TERRA_SOL_VLM_FAILOVER_POLICY_VERSION,
            TERRA_SOL_ROUTING_FAILOVER_POLICY_VERSION,
            TERRA_SOL_ASTRA_FAILOVER_POLICY_VERSION,
        }
    ):
        result["model"] = "gpt-5.6-sol"
        route["primary_model"] = "gpt-5.6-sol"
        route["fallback_model"] = "gpt-6-astra"
        route.pop("secondary_fallback_model", None)
        route["policy_version"] = SOL_ASTRA_FAILOVER_POLICY_VERSION
        if result.get("name") == "openai_compatible:gpt-5.6-terra->gpt-5.6-sol":
            result["name"] = "openai_compatible:gpt-5.6-sol->gpt-6-astra"
        elif result.get("name") == "hybrid-semantic-timeline-critic:gpt-5.6-terra":
            result["name"] = "hybrid-semantic-timeline-critic:gpt-5.6-sol"
    elif (
        result.get("model") == primary == "gpt-5.6-sol"
        and fallback == "gpt-6-astra"
        and secondary == "gpt-5.6-terra"
        and route.get("policy_version") == SOL_ASTRA_TERRA_FAILOVER_POLICY_VERSION
    ):
        route.pop("secondary_fallback_model", None)
        route["policy_version"] = SOL_ASTRA_FAILOVER_POLICY_VERSION
    elif (
        result.get("model") == primary == "gpt-6-astra"
        and fallback == "gpt-5.6-sol"
        and secondary == "gpt-5.6-terra"
        and route.get("policy_version") == ASTRA_SOL_TERRA_FAILOVER_POLICY_VERSION
    ):
        route.pop("secondary_fallback_model", None)
        route["policy_version"] = ASTRA_SOL_FAILOVER_POLICY_VERSION
    return result


_LEGACY_RELAY_ASTRA_LED_BACKENDS = frozenset(
    {
        "broll_need_generator",
        "editing_agent",
        "editing_planner",
        "narrative_planner",
    }
)
_LEGACY_RELAY_SOL_LED_BACKENDS = frozenset(
    {
        "broll_candidate_ranker",
        "broll_candidate_vlm",
        "critic",
        "semantic_candidate_ranker",
        "semantic_candidate_vlm",
        "vlm",
    }
)
_LEGACY_RELAY_SHOT_VLM_BACKENDS = frozenset(
    {"broll_candidate_vlm", "critic", "semantic_candidate_vlm", "vlm"}
)
_LEGACY_RELAY_PUBLIC_MEDIA_BACKENDS = frozenset(
    {"broll_candidate_vlm", "semantic_candidate_vlm", "vlm"}
)
_LEGACY_RELAY_EDIT_RETRIEVAL_BACKENDS = frozenset(
    {"semantic_candidate_ranker", "semantic_candidate_vlm"}
)


def legacy_relay_hybrid_backend_upgrade_allowed(
    backend_name: str,
    previous: Mapping[str, Any],
    current: Mapping[str, Any],
) -> bool:
    """Recognize the bounded legacy Relay route plus public-media upgrade.

    This is intentionally narrower than generic provider-identity compatibility.
    It accepts only the historical Astra/Terra/Sol backend shape used by the
    interrupted September production runs and the current audited Sol/Astra
    successor. Endpoint, API mode, class, credential presence, and every other
    semantic identity field must remain byte-equivalent.
    """

    name = str(backend_name)
    roles = _LEGACY_RELAY_ASTRA_LED_BACKENDS | _LEGACY_RELAY_SOL_LED_BACKENDS
    if name not in roles:
        return dict(previous) == dict(current)

    previous_backend = copy.deepcopy(dict(previous))
    current_backend = copy.deepcopy(dict(current))
    previous_route = previous_backend.pop("fallback", None)
    current_route = current_backend.pop("fallback", None)
    if not isinstance(previous_route, Mapping) or not isinstance(
        current_route, Mapping
    ):
        return False

    previous_model = previous_backend.pop("model", None)
    current_model = current_backend.pop("model", None)
    previous_name = previous_backend.pop("name", None)
    current_name = current_backend.pop("name", None)
    previous_media = previous_backend.pop("public_media", None)
    current_media = current_backend.pop("public_media", None)
    previous_retry_policy = previous_backend.pop(
        "semantic_retrieval_retry_policy", None
    )
    current_retry_policy = current_backend.pop(
        "semantic_retrieval_retry_policy", None
    )
    if previous_backend != current_backend:
        return False

    remains_astra_led = (
        name in _LEGACY_RELAY_ASTRA_LED_BACKENDS
        and current_model == "gpt-6-astra"
    )
    if remains_astra_led:
        if previous_model != "gpt-6-astra" or current_model != "gpt-6-astra":
            return False
        if previous_name != current_name:
            return False
        expected_policy = ASTRA_SOL_FAILOVER_POLICY_VERSION
        expected_primary = "gpt-6-astra"
        expected_fallback = "gpt-5.6-sol"
    else:
        if previous_model != "gpt-6-astra" or current_model != "gpt-5.6-sol":
            return False
        expected_names = {
            "critic": (
                "hybrid-semantic-timeline-critic:gpt-6-astra",
                "hybrid-semantic-timeline-critic:gpt-5.6-sol",
            ),
            "editing_agent": (
                "multimodal-editing-agent-production:"
                "multimodal-editing-planner-production:gpt-6-astra",
                "multimodal-editing-agent-production:"
                "multimodal-editing-planner-production:gpt-5.6-sol",
            ),
            "vlm": (
                "openai_compatible:gpt-6-astra->gpt-5.6-terra",
                "openai_compatible:gpt-5.6-sol->gpt-6-astra",
            ),
        }
        if name in expected_names:
            if (previous_name, current_name) != expected_names[name]:
                return False
        elif previous_name != current_name:
            return False
        expected_policy = (
            SOL_ASTRA_SHOT_VLM_POLICY_VERSION
            if name in _LEGACY_RELAY_SHOT_VLM_BACKENDS
            else SOL_ASTRA_FAILOVER_POLICY_VERSION
        )
        expected_primary = "gpt-5.6-sol"
        expected_fallback = "gpt-6-astra"

    route_fields = {
        "primary_model",
        "fallback_model",
        "secondary_fallback_model",
        "policy_version",
        "model_four_attempts",
        "primary_retry_delays_seconds",
        "fallback_retry_delays_seconds",
    }
    if {
        key: value for key, value in previous_route.items() if key not in route_fields
    } != {
        key: value for key, value in current_route.items() if key not in route_fields
    }:
        return False
    if (
        previous_route.get("primary_model") != "gpt-6-astra"
        or previous_route.get("fallback_model") != "gpt-5.6-terra"
        or previous_route.get("secondary_fallback_model") != "gpt-5.6-sol"
        or previous_route.get("policy_version")
        != ASTRA_TERRA_SOL_FAILOVER_POLICY_VERSION
        or bool(previous_route.get("model_four_attempts"))
        or tuple(previous_route.get("primary_retry_delays_seconds") or ())
        != (10.0, 20.0, 30.0)
        or tuple(previous_route.get("fallback_retry_delays_seconds") or ())
        != (10.0, 20.0, 30.0)
    ):
        return False
    if (
        current_route.get("primary_model") != expected_primary
        or current_route.get("fallback_model") != expected_fallback
        or current_route.get("secondary_fallback_model") is not None
        or current_route.get("policy_version") != expected_policy
        or current_route.get("model_four_attempts") is not True
        or tuple(current_route.get("primary_retry_delays_seconds") or ()) != (5.0,)
        or tuple(current_route.get("fallback_retry_delays_seconds") or ()) != (5.0,)
    ):
        return False

    if name in _LEGACY_RELAY_PUBLIC_MEDIA_BACKENDS:
        if not _legacy_hf_to_hybrid_public_media_allowed(
            previous_media, current_media
        ):
            return False
    elif previous_media != current_media:
        return False

    if name in _LEGACY_RELAY_EDIT_RETRIEVAL_BACKENDS:
        if (
            previous_retry_policy is not None
            or current_retry_policy != EDIT_RETRIEVAL_RETRY_POLICY_VERSION
        ):
            return False
    elif previous_retry_policy != current_retry_policy:
        return False
    return True


def hf_to_hybrid_public_media_upgrade_allowed(
    previous: Mapping[str, Any],
    current: Mapping[str, Any],
) -> bool:
    """Allow only the transport wrapper around an unchanged VLM identity."""

    previous_backend = copy.deepcopy(dict(previous))
    current_backend = copy.deepcopy(dict(current))
    previous_media = previous_backend.pop("public_media", None)
    current_media = current_backend.pop("public_media", None)
    return (
        previous_backend == current_backend
        and _legacy_hf_to_hybrid_public_media_allowed(
            previous_media, current_media
        )
    )


def public_media_to_inline_transport_allowed(
    previous: Mapping[str, Any], current: Mapping[str, Any],
) -> bool:
    """Accept only unchanged local-model identity with URL wrapping removed."""
    from .openai_api import is_loopback_base_url, is_tailscale_relay_base_url
    prior = dict(previous)
    active = dict(current)
    media = prior.pop("public_media", None)
    active_media = active.pop("public_media", None)
    base_url = str(active.get("base_url") or "")
    return bool(
        prior == active and active_media is None
        and isinstance(media, Mapping) and media.get("public_required") is True
        and (media.get("provider"), media.get("version")) in {
            ("huggingface_dataset", "huggingface-dataset-content-addressed-v1"),
            ("github_repository", "github-repository-content-addressed-v1"),
            ("sha256_load_balanced", "sha256-public-media-split-v1"),
        }
        and is_loopback_base_url(base_url) and not is_tailscale_relay_base_url(base_url)
    )


def _legacy_hf_to_hybrid_public_media_allowed(
    previous: Any,
    current: Any,
) -> bool:
    if not isinstance(previous, Mapping) or not isinstance(current, Mapping):
        return False
    previous_identity = dict(previous)
    if (
        previous_identity.get("provider") != "huggingface_dataset"
        or previous_identity.get("version")
        != "huggingface-dataset-content-addressed-v1"
        or previous_identity.get("public_required") is not True
    ):
        return False
    if set(current) != {
        "version",
        "provider",
        "allocation",
        "backends",
        "public_required",
    }:
        return False
    if (
        current.get("version") != "sha256-public-media-split-v1"
        or current.get("provider") != "sha256_load_balanced"
        or current.get("public_required") is not True
    ):
        return False
    allocation = current.get("allocation")
    if not isinstance(allocation, Mapping) or set(allocation) != {
        "algorithm",
        "github_percent",
    }:
        return False
    percent = allocation.get("github_percent")
    if (
        allocation.get("algorithm") != "sha256-prefix-modulo-100"
        or isinstance(percent, bool)
        or not isinstance(percent, int)
        or not 1 <= percent <= 99
    ):
        return False
    backends = current.get("backends")
    if not isinstance(backends, Mapping) or set(backends) != {
        "huggingface",
        "github",
    }:
        return False
    if backends.get("huggingface") != previous_identity:
        return False
    github = backends.get("github")
    if not isinstance(github, Mapping) or set(github) != {
        "version",
        "provider",
        "repo_id",
        "revision",
        "path_prefix",
        "raw_base_url",
        "public_required",
    }:
        return False
    repo_id = str(github.get("repo_id") or "")
    return (
        github.get("version") == "github-repository-content-addressed-v1"
        and github.get("provider") == "github_repository"
        and repo_id.count("/") == 1
        and bool(str(github.get("revision") or "").strip())
        and github.get("path_prefix") == previous_identity.get("path_prefix")
        and str(github.get("raw_base_url") or "").startswith("https://")
        and github.get("public_required") is True
    )
MODEL_FAILOVER_STATE_SCHEMA_VERSION = "1.0.0"
MODEL_FAILOVER_EVENT_SCHEMA_VERSION = "1.0.0"
DEFAULT_SOL_MAX_CONCURRENT_REQUESTS = 16
MAX_SOL_MAX_CONCURRENT_REQUESTS = 32
TRANSIENT_HTTP_STATUSES = {408, 429}
CLIENT_HTTP_ERROR_RETRY_DELAY_SECONDS = 2.0
_TRANSIENT_SSE_MARKERS = (
    b"server_is_overloaded",
    b"service_unavailable",
    b"service unavailable",
    b"internal_server",
    b"internal server",
    b"internal_error",
    b"internal error",
    b"overloaded",
    b"rate_limit",
    b"rate limit",
    b"temporarily unavailable",
)


class _PhysicalRequestWaiter:
    """One FIFO admission ticket for the shared physical-request limiter."""

    __slots__ = ("event", "granted")

    def __init__(self) -> None:
        self.event = threading.Event()
        self.granted = False


class SharedPhysicalRequestLimiter:
    """One cache-neutral concurrency cap shared by every Sol HTTP transport.

    A slot represents one physical provider attempt, not one logical model call.
    Callers deliberately release the slot before failover/backoff so a sleeping
    retry never starves unrelated useful work. Waiting attempts are admitted in
    FIFO order so an incumbent source cannot repeatedly reacquire released slots
    while a later source waits indefinitely.
    """

    def __init__(
        self,
        max_concurrent_requests: int = DEFAULT_SOL_MAX_CONCURRENT_REQUESTS,
    ) -> None:
        if not 1 <= int(max_concurrent_requests) <= MAX_SOL_MAX_CONCURRENT_REQUESTS:
            raise ValueError(
                "Sol max_concurrent_requests must be in "
                f"[1, {MAX_SOL_MAX_CONCURRENT_REQUESTS}]"
            )
        self.max_concurrent_requests = int(max_concurrent_requests)
        self._state_lock = threading.Lock()
        self._waiters: deque[_PhysicalRequestWaiter] = deque()
        self._active_requests = 0
        self._peak_active_requests = 0

    def _grant_waiters_locked(self) -> None:
        """Reserve every free slot for the oldest queued waiter.

        The reservation is counted before waking the worker. This prevents a new
        arrival from barging into a slot whose rightful FIFO waiter has not been
        scheduled by the operating system yet.
        """

        while (
            self._active_requests < self.max_concurrent_requests
            and self._waiters
        ):
            waiter = self._waiters.popleft()
            waiter.granted = True
            self._active_requests += 1
            self._peak_active_requests = max(
                self._peak_active_requests, self._active_requests
            )
            waiter.event.set()

    @contextmanager
    def slot(self) -> Any:
        waiter = _PhysicalRequestWaiter()
        with self._state_lock:
            self._waiters.append(waiter)
            self._grant_waiters_locked()
        try:
            waiter.event.wait()
        except BaseException:
            # A cancellation or KeyboardInterrupt while waiting must not leave a
            # dead FIFO head or leak a slot which was granted just before the
            # interruption was delivered.
            with self._state_lock:
                if waiter.granted:
                    waiter.granted = False
                    self._active_requests -= 1
                else:
                    try:
                        self._waiters.remove(waiter)
                    except ValueError:
                        pass
                self._grant_waiters_locked()
            raise
        try:
            yield
        finally:
            with self._state_lock:
                waiter.granted = False
                self._active_requests -= 1
                self._grant_waiters_locked()

    @property
    def active_requests(self) -> int:
        with self._state_lock:
            return self._active_requests

    @property
    def peak_active_requests(self) -> int:
        with self._state_lock:
            return self._peak_active_requests

    @property
    def waiting_requests(self) -> int:
        """Return the number of physical attempts awaiting FIFO admission."""

        with self._state_lock:
            return len(self._waiters)


@dataclass(frozen=True)
class ModelRoute:
    model: str
    role: str

    @property
    def is_primary(self) -> bool:
        return self.role in {"primary", "half_open_probe"}

    @property
    def is_fallback(self) -> bool:
        return self.role in {"fallback", "secondary_fallback"}


class PersistentModelCircuitBreaker:
    """Persistent primary/fallback model circuit with one half-open probe."""

    def __init__(
        self,
        *,
        primary_model: str,
        fallback_model: str,
        secondary_fallback_model: str | None = None,
        base_url: str,
        state_path: Path | str,
        cooldown_seconds: float = 5.0 * 60.0,
        primary_retry_delays_seconds: Sequence[float] = (10.0, 20.0, 30.0),
        fallback_retry_delays_seconds: Sequence[float] = (10.0, 20.0, 30.0),
        model_four_attempts: bool = False,
        policy_version: str = MODEL_FAILOVER_POLICY_VERSION,
        clock: Callable[[], float] = time.time,
        sleeper: Callable[[float], None] = time.sleep,
    ) -> None:
        self.primary_model = primary_model.strip()
        self.fallback_model = fallback_model.strip()
        self.secondary_fallback_model = str(
            secondary_fallback_model or ""
        ).strip()
        self.base_url = base_url.strip().rstrip("/")
        self.state_path = Path(state_path).expanduser().resolve()
        self.event_log_path = self.state_path.with_name(
            f"{self.state_path.stem}.events.jsonl"
        )
        self.cooldown_seconds = float(cooldown_seconds)
        self.primary_retry_delays_seconds = tuple(
            float(value) for value in primary_retry_delays_seconds
        )
        self.fallback_retry_delays_seconds = tuple(
            float(value) for value in fallback_retry_delays_seconds
        )
        self.model_four_attempts = bool(model_four_attempts)
        self.policy_version = str(policy_version).strip()
        self._clock = clock
        self._sleeper = sleeper
        self._lock = threading.RLock()
        self.audit_records: list[dict[str, Any]] = []
        self.fallback_dispatch_count = 0
        if not self.primary_model or not self.fallback_model:
            raise ValueError("model failover requires primary and fallback models")
        if self.primary_model.casefold() == self.fallback_model.casefold():
            raise ValueError("model failover primary and fallback must differ")
        if self.secondary_fallback_model and self.secondary_fallback_model.casefold() in {
            self.primary_model.casefold(),
            self.fallback_model.casefold(),
        }:
            raise ValueError("model failover routes must use distinct models")
        if not self.policy_version:
            raise ValueError("model failover policy version is required")
        if not self.base_url:
            raise ValueError("model failover base_url is required")
        if self.cooldown_seconds <= 0:
            raise ValueError("model failover cooldown must be positive")
        if (
            not self.primary_retry_delays_seconds
            or any(value <= 0 for value in self.primary_retry_delays_seconds)
        ):
            raise ValueError("model failover primary retry delays must be positive")
        if (
            not self.fallback_retry_delays_seconds
            or any(value <= 0 for value in self.fallback_retry_delays_seconds)
        ):
            raise ValueError("model failover fallback retry delays must be positive")

    @property
    def cache_identity(self) -> dict[str, Any]:
        identity = {
            "policy_version": self.policy_version,
            "primary_model": self.primary_model,
            "fallback_model": self.fallback_model,
            "cooldown_seconds": self.cooldown_seconds,
            "primary_retry_delays_seconds": list(
                self.primary_retry_delays_seconds
            ),
            "fallback_retry_delays_seconds": list(
                self.fallback_retry_delays_seconds
            ),
            "base_url_sha256": hashlib.sha256(
                self.base_url.encode("utf-8")
            ).hexdigest(),
        }
        if self.secondary_fallback_model:
            identity["secondary_fallback_model"] = self.secondary_fallback_model
        if self.model_four_attempts:
            identity["model_four_attempts"] = True
        return identity

    def next_fallback_route(self, route: ModelRoute) -> ModelRoute | None:
        if route.is_primary:
            return ModelRoute(self.fallback_model, "fallback")
        if route.role == "fallback" and self.secondary_fallback_model:
            return ModelRoute(
                self.secondary_fallback_model,
                "secondary_fallback",
            )
        return None

    def select_route(self) -> ModelRoute:
        with self._lock:
            state = self._read_state()
            now = self._clock()
            status = str(state.get("status") or "closed")
            if status == "closed":
                return ModelRoute(self.primary_model, "primary")
            if status == "half_open":
                lease_until = float(state.get("probe_lease_until_epoch") or 0.0)
                if now < lease_until:
                    return ModelRoute(self.fallback_model, "fallback")
                status = "open"
            retry_at = float(state.get("retry_primary_after_epoch") or 0.0)
            if status == "open" and now < retry_at:
                return ModelRoute(self.fallback_model, "fallback")

            probe_lease_seconds = max(60.0, min(self.cooldown_seconds, 300.0))
            state.update(
                {
                    "status": "half_open",
                    "probe_started_at": _iso_timestamp(now),
                    "probe_lease_until_epoch": now + probe_lease_seconds,
                    "updated_at": _iso_timestamp(now),
                }
            )
            self._write_state(state)
            self._append_event("half_open_probe_started", route="half_open_probe")
            return ModelRoute(self.primary_model, "half_open_probe")

    def record_dispatch(self, route: ModelRoute) -> None:
        if route.is_fallback:
            with self._lock:
                self.fallback_dispatch_count += 1
                self._append_event("fallback_dispatched", route=route.role)

    def record_primary_retry(
        self,
        route: ModelRoute,
        *,
        retry_number: int,
        delay_seconds: float,
        error: str,
        status_code: int | None = None,
        retry_after_seconds: float | None = None,
        logical_request_id: str | None = None,
        logical_operation: str | None = None,
        physical_attempt: int | None = None,
    ) -> None:
        with self._lock:
            self._append_event(
                "primary_retry_scheduled",
                route=route.role,
                retry_number=retry_number,
                delay_seconds=delay_seconds,
                configured_delay_seconds=self.primary_retry_delays_seconds[
                    retry_number - 1
                ],
                status_code=status_code,
                retry_after_seconds=retry_after_seconds,
                error=_safe_text(error),
                logical_request_id=logical_request_id,
                logical_operation=logical_operation,
                physical_attempt=physical_attempt,
            )

    def record_fallback_retry(
        self,
        route: ModelRoute,
        *,
        retry_number: int,
        delay_seconds: float,
        error: str,
        status_code: int | None = None,
        retry_after_seconds: float | None = None,
        logical_request_id: str | None = None,
        logical_operation: str | None = None,
        physical_attempt: int | None = None,
    ) -> None:
        with self._lock:
            self._append_event(
                "fallback_retry_scheduled",
                route=route.role,
                retry_number=retry_number,
                delay_seconds=delay_seconds,
                configured_delay_seconds=self.fallback_retry_delays_seconds[
                    retry_number - 1
                ],
                status_code=status_code,
                retry_after_seconds=retry_after_seconds,
                error=_safe_text(error),
                logical_request_id=logical_request_id,
                logical_operation=logical_operation,
                physical_attempt=physical_attempt,
            )

    def wait(self, delay_seconds: float) -> None:
        self._sleeper(delay_seconds)

    def record_available(self, route: ModelRoute) -> None:
        # A primary request may already be in flight when a concurrent request
        # opens the circuit. Only the deliberately admitted half-open probe may
        # close it; a late ordinary Sol success must not cancel the cooldown.
        if route.role != "half_open_probe":
            return
        with self._lock:
            state = self._read_state()
            was_open = str(state.get("status") or "closed") != "closed"
            if not was_open:
                return
            now = self._clock()
            self._write_state(self._closed_state(now))
            self._append_event(
                "primary_recovered",
                route=route.role,
                previous_status=str(state.get("status") or "unknown"),
            )

    def record_transient_failure(
        self,
        route: ModelRoute,
        *,
        error: str,
        status_code: int | None = None,
        retry_after_seconds: float | None = None,
    ) -> bool:
        """Open/reopen the circuit and return whether Terra should take over now."""

        with self._lock:
            if route.is_fallback:
                self._append_event(
                    "fallback_transient_failure",
                    route=route.role,
                    status_code=status_code,
                    error=_safe_text(error),
                )
                return False
            now = self._clock()
            delay = max(
                self.cooldown_seconds,
                float(retry_after_seconds or 0.0),
            )
            previous = self._read_state()
            failure_count = int(previous.get("failure_count") or 0) + 1
            state = self._base_state()
            state.update(
                {
                    "status": "open",
                    "opened_at": _iso_timestamp(now),
                    "retry_primary_after": _iso_timestamp(now + delay),
                    "retry_primary_after_epoch": now + delay,
                    "failure_count": failure_count,
                    "last_status_code": status_code,
                    "last_error": _safe_text(error),
                    "updated_at": _iso_timestamp(now),
                }
            )
            self._write_state(state)
            self._append_event(
                (
                    "half_open_probe_failed"
                    if route.role == "half_open_probe"
                    else "fallback_activated"
                ),
                route=route.role,
                status_code=status_code,
                retry_primary_after=state["retry_primary_after"],
                error=state["last_error"],
            )
            return True

    def state_snapshot(self) -> dict[str, Any]:
        with self._lock:
            return dict(self._read_state())

    def _base_state(self) -> dict[str, Any]:
        return {
            "schema_version": MODEL_FAILOVER_STATE_SCHEMA_VERSION,
            **self.cache_identity,
        }

    def _closed_state(self, now: float) -> dict[str, Any]:
        return {
            **self._base_state(),
            "status": "closed",
            "failure_count": 0,
            "updated_at": _iso_timestamp(now),
        }

    def _read_state(self) -> dict[str, Any]:
        if not self.state_path.is_file():
            return self._closed_state(self._clock())
        try:
            payload = json.loads(self.state_path.read_text(encoding="utf-8"))
        except (OSError, ValueError, TypeError):
            return self._closed_state(self._clock())
        if not isinstance(payload, Mapping):
            return self._closed_state(self._clock())
        expected = self.cache_identity
        if (
            payload.get("schema_version") != MODEL_FAILOVER_STATE_SCHEMA_VERSION
            or any(payload.get(key) != value for key, value in expected.items())
        ):
            return self._closed_state(self._clock())
        return dict(payload)

    def _write_state(self, state: Mapping[str, Any]) -> None:
        self.state_path.parent.mkdir(parents=True, exist_ok=True)
        temporary = self.state_path.with_name(
            f".{self.state_path.name}.{os.getpid()}.{uuid.uuid4().hex}.tmp"
        )
        temporary.write_text(
            json.dumps(
                dict(state),
                ensure_ascii=False,
                sort_keys=True,
                indent=2,
            )
            + "\n",
            encoding="utf-8",
        )
        os.replace(temporary, self.state_path)

    def _append_event(self, event: str, **details: Any) -> None:
        record = {
            "schema_version": MODEL_FAILOVER_EVENT_SCHEMA_VERSION,
            "event": event,
            "policy_version": self.policy_version,
            "primary_model": self.primary_model,
            "fallback_model": self.fallback_model,
            "secondary_fallback_model": self.secondary_fallback_model or None,
            "at": _iso_timestamp(self._clock()),
            "process_id": os.getpid(),
            "thread_name": threading.current_thread().name,
            **details,
        }
        self.audit_records.append(record)
        self.event_log_path.parent.mkdir(parents=True, exist_ok=True)
        with self.event_log_path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(record, ensure_ascii=False, sort_keys=True) + "\n")

    def record_event(self, event: str, **details: Any) -> None:
        """Persist a prompt-free physical transport audit event."""

        with self._lock:
            self._append_event(event, **details)


class ModelFailoverSession:
    """Requests-compatible session that routes one logical call through the circuit."""

    supports_physical_attempt_guard = True
    supports_physical_attempt_limiter = True

    def __init__(
        self,
        session: Any,
        circuit: PersistentModelCircuitBreaker,
        *,
        request_limiter: SharedPhysicalRequestLimiter | None = None,
    ) -> None:
        self._session = session
        self.circuit = circuit
        self.failover_identity = circuit.cache_identity
        self.request_limiter = request_limiter

    def clone(self) -> ModelFailoverSession:
        clone_transport = getattr(self._session, "clone", None)
        return ModelFailoverSession(
            (
                clone_transport()
                if callable(clone_transport)
                else requests_session_for_base_url(self.circuit.base_url)
            ),
            self.circuit,
            request_limiter=self.request_limiter,
        )

    def post(self, url: str, **kwargs: Any) -> Any:
        call_kwargs = dict(kwargs)
        logical_operation = str(
            call_kwargs.pop("_auto_video_logical_operation", "") or "unspecified"
        )
        response_validator = call_kwargs.pop(
            "_auto_video_response_validator", None
        )
        request_fingerprint = str(
            call_kwargs.pop("_auto_video_request_fingerprint", "") or ""
        )
        source_vlm = (
            logical_operation == "shot_visual_analysis"
            and self.circuit.policy_version == SOL_ASTRA_SHOT_VLM_POLICY_VERSION
        )
        if source_vlm or self.circuit.model_four_attempts:
            return self._post_four_attempts(
                url,
                call_kwargs,
                logical_operation=logical_operation,
                response_validator=response_validator,
                request_fingerprint=request_fingerprint,
            )
        route = self.circuit.select_route()
        return self._send(
            url,
            route=route,
            allow_handoff=True,
            primary_retry_index=0,
            fallback_retry_index=0,
            kwargs=call_kwargs,
            logical_request_id=uuid.uuid4().hex,
            logical_operation=logical_operation,
            request_fingerprint=request_fingerprint,
            physical_attempt=1,
        )

    def _post_four_attempts(
        self,
        url: str,
        kwargs: Mapping[str, Any],
        *,
        logical_operation: str,
        response_validator: Callable[[Any], None] | None,
        request_fingerprint: str,
    ) -> Any:
        """Try the primary twice, then the fallback twice, per request."""

        call_kwargs = dict(kwargs)
        limiter = call_kwargs.pop(
            "_auto_video_request_limiter", self.request_limiter
        )
        request_guard = call_kwargs.pop("_auto_video_request_guard", None)
        stream_absolute_timeout = call_kwargs.pop(
            "_auto_video_stream_absolute_timeout_seconds", None
        )
        logical_request_id = uuid.uuid4().hex
        routes = (
            ModelRoute(self.circuit.primary_model, "primary"),
            ModelRoute(self.circuit.primary_model, "primary"),
            ModelRoute(self.circuit.fallback_model, "fallback"),
            ModelRoute(self.circuit.fallback_model, "fallback"),
        )
        for index, route in enumerate(routes):
            routed_kwargs = dict(call_kwargs)
            if logical_operation == "semantic_chapter_visual_evidence":
                routed_kwargs["timeout"] = _cap_transport_timeout(
                    routed_kwargs.get("timeout"),
                    120.0,
                )
            payload = routed_kwargs.get("json")
            if isinstance(payload, Mapping):
                routed_kwargs["json"] = {**payload, "model": route.model}
            started = 0.0
            response = None
            transient_sse = False
            try:
                with limiter.slot() if limiter is not None else nullcontext():
                    self.circuit.record_dispatch(route)
                    if callable(request_guard):
                        request_guard()
                    started = time.perf_counter()
                    request_started = time.monotonic()
                    self.circuit.record_event(
                        "physical_request_started",
                        logical_request_id=logical_request_id,
                        logical_operation=logical_operation,
                        request_fingerprint=request_fingerprint or None,
                        physical_attempt=index + 1,
                        route=route.role,
                        model=route.model,
                        endpoint=_safe_endpoint(url),
                        stream=bool(routed_kwargs.get("stream")),
                        timeout=_json_safe_timeout(routed_kwargs.get("timeout")),
                        **_limiter_snapshot(limiter),
                    )
                    response = self._session.post(url, **routed_kwargs)
                    if bool(routed_kwargs.get("stream")) and int(
                        getattr(response, "status_code", 0) or 0
                    ) < 400:
                        response, transient_sse = _buffer_stream(
                            response,
                            deadline_monotonic=(
                                request_started + float(stream_absolute_timeout)
                                if stream_absolute_timeout is not None else None
                            ),
                        )
                        _set_stream_deadline_enforced(response)
            except (requests.Timeout, requests.ConnectionError) as exc:
                if response is not None:
                    _close_response(response)
                _set_route_metadata(exc, route)
                self.circuit.record_event(
                    "four_attempt_request_failed",
                    logical_request_id=logical_request_id,
                    logical_operation=logical_operation,
                    request_fingerprint=request_fingerprint or None,
                    physical_attempt=index + 1,
                    route=route.role,
                    model=route.model,
                    endpoint=_safe_endpoint(url),
                    error_type=type(exc).__name__,
                    duration_seconds=round(time.perf_counter() - started, 6),
                    **_limiter_snapshot(limiter),
                )
                if index == len(routes) - 1:
                    _set_retry_exhausted(exc)
                    raise
            else:
                response = _set_route_metadata(response, route)
                status = int(getattr(response, "status_code", 0) or 0)
                if _model_content_refusal(response):
                    self.circuit.record_event(
                        "four_attempt_content_refusal",
                        logical_request_id=logical_request_id,
                        logical_operation=logical_operation,
                        request_fingerprint=request_fingerprint or None,
                        physical_attempt=index + 1,
                        route=route.role,
                        model=route.model,
                        endpoint=_safe_endpoint(url),
                        status_code=status,
                        duration_seconds=round(time.perf_counter() - started, 6),
                        response_ids=_response_trace_headers(response),
                        **_limiter_snapshot(limiter),
                    )
                    return response
                validation_error = "transient_sse" if transient_sse else None
                if (
                    status < 400
                    and not transient_sse
                    and callable(response_validator)
                ):
                    try:
                        response_validator(response)
                    except Exception as exc:
                        validation_error = type(exc).__name__
                if status < 400 and validation_error is None:
                    self.circuit.record_event(
                        "four_attempt_request_succeeded",
                        logical_request_id=logical_request_id,
                        logical_operation=logical_operation,
                        request_fingerprint=request_fingerprint or None,
                        physical_attempt=index + 1,
                        route=route.role,
                        model=route.model,
                        endpoint=_safe_endpoint(url),
                        status_code=status,
                        outcome="success",
                        duration_seconds=round(time.perf_counter() - started, 6),
                        response_ids=_response_trace_headers(response),
                        **_limiter_snapshot(limiter),
                    )
                    return response
                self.circuit.record_event(
                    "four_attempt_request_failed",
                    logical_request_id=logical_request_id,
                    logical_operation=logical_operation,
                    request_fingerprint=request_fingerprint or None,
                    physical_attempt=index + 1,
                    route=route.role,
                    model=route.model,
                    endpoint=_safe_endpoint(url),
                    status_code=status,
                    outcome=(
                        "transient_sse"
                        if transient_sse
                        else "transient_http"
                        if status in TRANSIENT_HTTP_STATUSES or status >= 500
                        else "http_error"
                        if status >= 400
                        else "invalid_response"
                    ),
                    error_type=validation_error or "http_error",
                    duration_seconds=round(time.perf_counter() - started, 6),
                    response_ids=_response_trace_headers(response),
                    **_loopback_response_error(response, url, status),
                    **_limiter_snapshot(limiter),
                )
                if index == len(routes) - 1:
                    _set_retry_exhausted(response)
                    return response
                _close_response(response)
            if index in (0, 2):
                self.circuit.wait(5.0)
        raise AssertionError("unreachable source VLM retry state")

    def _send(
        self,
        url: str,
        *,
        route: ModelRoute,
        allow_handoff: bool,
        primary_retry_index: int,
        fallback_retry_index: int,
        kwargs: Mapping[str, Any],
        logical_request_id: str,
        logical_operation: str,
        request_fingerprint: str,
        physical_attempt: int,
    ) -> Any:
        call_kwargs = dict(kwargs)
        request_guard = call_kwargs.pop("_auto_video_request_guard", None)
        request_limiter = call_kwargs.pop(
            "_auto_video_request_limiter", self.request_limiter
        )
        stream_absolute_timeout_seconds = call_kwargs.pop(
            "_auto_video_stream_absolute_timeout_seconds",
            None,
        )
        payload = call_kwargs.get("json")
        if isinstance(payload, Mapping):
            routed_payload = copy.deepcopy(dict(payload))
            routed_payload["model"] = route.model
            call_kwargs["json"] = routed_payload
        slot = (
            request_limiter.slot()
            if request_limiter is not None
            else nullcontext()
        )
        try:
            with slot:
                self.circuit.record_dispatch(route)
                if callable(request_guard):
                    request_guard()
                physical_request_started = time.monotonic()
                audit_started = time.perf_counter()
                self.circuit.record_event(
                    "physical_request_started",
                    logical_request_id=logical_request_id,
                    logical_operation=logical_operation,
                    request_fingerprint=request_fingerprint or None,
                    physical_attempt=physical_attempt,
                    route=route.role,
                    model=route.model,
                    endpoint=_safe_endpoint(url),
                    stream=bool(call_kwargs.get("stream")),
                    timeout=_json_safe_timeout(call_kwargs.get("timeout")),
                    **_limiter_snapshot(request_limiter),
                )
                try:
                    response = self._session.post(url, **call_kwargs)
                except (requests.Timeout, requests.ConnectionError) as exc:
                    self.circuit.record_event(
                        "physical_request_failed",
                        logical_request_id=logical_request_id,
                        logical_operation=logical_operation,
                        request_fingerprint=request_fingerprint or None,
                        physical_attempt=physical_attempt,
                        route=route.role,
                        model=route.model,
                        endpoint=_safe_endpoint(url),
                        duration_seconds=round(time.perf_counter() - audit_started, 6),
                        error_type=type(exc).__name__,
                        error=_safe_text(str(exc)),
                        **_limiter_snapshot(request_limiter),
                    )
                    raise
                response = _set_route_metadata(response, route)
                status = int(getattr(response, "status_code", 0) or 0)
                if bool(call_kwargs.get("stream")) and status < 400:
                    deadline_monotonic = (
                        physical_request_started
                        + float(stream_absolute_timeout_seconds)
                        if stream_absolute_timeout_seconds is not None
                        else None
                    )
                    try:
                        response, transient_sse = _buffer_stream(
                            response,
                            deadline_monotonic=deadline_monotonic,
                        )
                    except (requests.Timeout, requests.ConnectionError) as exc:
                        _set_route_metadata(exc, route)
                        _close_response(response)
                        setattr(exc, "_auto_video_stream_transport_failure", True)
                        self.circuit.record_event(
                            "physical_request_failed",
                            logical_request_id=logical_request_id,
                            logical_operation=logical_operation,
                            request_fingerprint=request_fingerprint or None,
                            physical_attempt=physical_attempt,
                            route=route.role,
                            model=route.model,
                            endpoint=_safe_endpoint(url),
                            duration_seconds=round(
                                time.perf_counter() - audit_started, 6
                            ),
                            error_type=type(exc).__name__,
                            error=_safe_text(str(exc)),
                            stream_transport_failure=True,
                            **_limiter_snapshot(request_limiter),
                        )
                        raise
                    response = _set_route_metadata(response, route)
                    _set_stream_deadline_enforced(response)
                else:
                    transient_sse = False
                    if bool(call_kwargs.get("stream")):
                        if status in TRANSIENT_HTTP_STATUSES or status >= 500:
                            _close_response(response)
                        else:
                            # requests normally buffers non-streaming responses before
                            # returning. Preserve that physical-attempt boundary when a
                            # caller explicitly asks for a stream but the provider sends
                            # ordinary JSON (including a non-transient error body).
                            getattr(response, "content", None)
                            _close_response(response)
                self.circuit.record_event(
                    "physical_request_finished",
                    logical_request_id=logical_request_id,
                    logical_operation=logical_operation,
                    request_fingerprint=request_fingerprint or None,
                    physical_attempt=physical_attempt,
                    route=route.role,
                    model=route.model,
                    endpoint=_safe_endpoint(url),
                    status_code=status,
                    outcome=(
                        "transient_sse"
                        if transient_sse
                        else "transient_http"
                        if status in TRANSIENT_HTTP_STATUSES or status >= 500
                        else "http_error"
                        if status >= 400
                        else "success"
                    ),
                    duration_seconds=round(time.perf_counter() - audit_started, 6),
                    response_ids=_response_trace_headers(response),
                    **_limiter_snapshot(request_limiter),
                )
        except (requests.Timeout, requests.ConnectionError) as exc:
            _set_route_metadata(exc, route)
            if bool(getattr(exc, "_auto_video_stream_transport_failure", False)):
                retried = self._retry_route(
                    url,
                    route,
                    primary_retry_index=primary_retry_index,
                    fallback_retry_index=fallback_retry_index,
                    retry_after_seconds=None,
                    error=(
                        f"{type(exc).__name__}: transient Responses SSE "
                        "transport failure"
                    ),
                    kwargs=kwargs,
                    logical_request_id=logical_request_id,
                    logical_operation=logical_operation,
                    request_fingerprint=request_fingerprint,
                    physical_attempt=physical_attempt,
                )
                if retried is not None:
                    return retried
                should_handoff = self.circuit.record_transient_failure(
                    route,
                    error=(
                        f"{type(exc).__name__}: transient Responses SSE "
                        "transport failure"
                    ),
                )
                next_route = self._next_handoff_route(
                    route,
                    primary_failed=should_handoff,
                )
                if allow_handoff and next_route is not None:
                    return self._send(
                        url,
                        route=next_route,
                        allow_handoff=True,
                        primary_retry_index=0,
                        fallback_retry_index=fallback_retry_index,
                        kwargs=kwargs,
                        logical_request_id=logical_request_id,
                        logical_operation=logical_operation,
                        request_fingerprint=request_fingerprint,
                        physical_attempt=physical_attempt + 1,
                    )
                if route.is_fallback:
                    _set_retry_exhausted(exc)
                raise
            retried = self._retry_route(
                url,
                route,
                primary_retry_index=primary_retry_index,
                fallback_retry_index=fallback_retry_index,
                retry_after_seconds=None,
                error=f"{type(exc).__name__}: transient provider transport failure",
                kwargs=kwargs,
                logical_request_id=logical_request_id,
                logical_operation=logical_operation,
                request_fingerprint=request_fingerprint,
                physical_attempt=physical_attempt,
            )
            if retried is not None:
                return retried
            should_handoff = self.circuit.record_transient_failure(
                route,
                error=f"{type(exc).__name__}: transient provider transport failure",
            )
            next_route = self._next_handoff_route(
                route,
                primary_failed=should_handoff,
            )
            if allow_handoff and next_route is not None:
                return self._send(
                    url,
                    route=next_route,
                    allow_handoff=True,
                    primary_retry_index=0,
                    fallback_retry_index=fallback_retry_index,
                    kwargs=kwargs,
                    logical_request_id=logical_request_id,
                    logical_operation=logical_operation,
                    request_fingerprint=request_fingerprint,
                    physical_attempt=physical_attempt + 1,
                )
            if route.is_fallback:
                _set_retry_exhausted(exc)
            raise

        if _model_route_unavailable_response(response):
            error = f"HTTP {status}: model route unavailable"
            self.circuit.record_event(
                "model_route_unavailable",
                logical_request_id=logical_request_id,
                logical_operation=logical_operation,
                request_fingerprint=request_fingerprint or None,
                physical_attempt=physical_attempt,
                route=route.role,
                model=route.model,
                endpoint=_safe_endpoint(url),
                status_code=status,
            )
            primary_failed = self.circuit.record_transient_failure(
                route,
                error=error,
                status_code=status,
            )
            next_route = self._next_handoff_route(
                route,
                primary_failed=primary_failed,
            )
            # Route-unavailable 4xx also releases the physical slot before
            # waiting; otherwise this error class would bypass HTTP backoff.
            _close_response(response)
            self.circuit.wait(CLIENT_HTTP_ERROR_RETRY_DELAY_SECONDS)
            if allow_handoff and next_route is not None:
                return self._send(
                    url,
                    route=next_route,
                    allow_handoff=True,
                    primary_retry_index=0,
                    fallback_retry_index=0,
                    kwargs=kwargs,
                    logical_request_id=logical_request_id,
                    logical_operation=logical_operation,
                    request_fingerprint=request_fingerprint,
                    physical_attempt=physical_attempt + 1,
                )
            if route.is_fallback:
                _set_retry_exhausted(response)
            return response

        transient_status = status in TRANSIENT_HTTP_STATUSES or status >= 500
        if transient_status:
            retry_after = retry_after_seconds(response)
            retried = self._retry_route(
                url,
                route,
                primary_retry_index=primary_retry_index,
                fallback_retry_index=fallback_retry_index,
                retry_after_seconds=retry_after,
                error=f"HTTP {status}: transient provider response",
                status_code=status,
                response_to_close=response,
                kwargs=kwargs,
                logical_request_id=logical_request_id,
                logical_operation=logical_operation,
                request_fingerprint=request_fingerprint,
                physical_attempt=physical_attempt,
            )
            if retried is not None:
                return retried
            should_handoff = self.circuit.record_transient_failure(
                route,
                error=f"HTTP {status}: transient provider response",
                status_code=status,
                retry_after_seconds=retry_after,
            )
            next_route = self._next_handoff_route(
                route,
                primary_failed=should_handoff,
            )
            if allow_handoff and next_route is not None:
                _close_response(response)
                return self._send(
                    url,
                    route=next_route,
                    allow_handoff=True,
                    primary_retry_index=0,
                    fallback_retry_index=fallback_retry_index,
                    kwargs=kwargs,
                    logical_request_id=logical_request_id,
                    logical_operation=logical_operation,
                    request_fingerprint=request_fingerprint,
                    physical_attempt=physical_attempt + 1,
                )
            if route.is_fallback:
                _set_retry_exhausted(response)
            return response

        if bool(call_kwargs.get("stream")) and status < 400:
            if transient_sse:
                retried = self._retry_route(
                    url,
                    route,
                    primary_retry_index=primary_retry_index,
                    fallback_retry_index=fallback_retry_index,
                    retry_after_seconds=None,
                    error="Responses SSE returned transient provider overload",
                    response_to_close=response,
                    kwargs=kwargs,
                    logical_request_id=logical_request_id,
                    logical_operation=logical_operation,
                    request_fingerprint=request_fingerprint,
                    physical_attempt=physical_attempt,
                )
                if retried is not None:
                    return retried
                should_handoff = self.circuit.record_transient_failure(
                    route,
                    error="Responses SSE returned transient provider overload",
                )
                next_route = self._next_handoff_route(
                    route,
                    primary_failed=should_handoff,
                )
                if allow_handoff and next_route is not None:
                    _close_response(response)
                    return self._send(
                        url,
                        route=next_route,
                        allow_handoff=True,
                        primary_retry_index=0,
                        fallback_retry_index=fallback_retry_index,
                        kwargs=kwargs,
                        logical_request_id=logical_request_id,
                        logical_operation=logical_operation,
                        request_fingerprint=request_fingerprint,
                        physical_attempt=physical_attempt + 1,
                    )
                if route.is_fallback:
                    _set_retry_exhausted(response)
                return response

        # A source-shot VLM 4xx can depend on the particular images or on one
        # model's policy. Exhaust the frozen three-step delay schedule on each
        # model before trying the next route. Do not open the shared circuit:
        # other image batches may be valid.
        if status >= 400 and logical_operation == "shot_visual_analysis":
            retry_index = (
                primary_retry_index if route.is_primary else fallback_retry_index
            )
            retry_delays = (
                self.circuit.primary_retry_delays_seconds
                if route.is_primary
                else self.circuit.fallback_retry_delays_seconds
            )
            if retry_index < len(retry_delays):
                delay_seconds = retry_delays[retry_index]
                self.circuit.record_event(
                    "vlm_http_error_retry_scheduled",
                    logical_request_id=logical_request_id,
                    logical_operation=logical_operation,
                    request_fingerprint=request_fingerprint or None,
                    physical_attempt=physical_attempt,
                    route=route.role,
                    model=route.model,
                    status_code=status,
                    delay_seconds=delay_seconds,
                )
                _close_response(response)
                self.circuit.wait(delay_seconds)
                return self._send(
                    url,
                    route=route,
                    allow_handoff=allow_handoff,
                    primary_retry_index=(
                        primary_retry_index + 1
                        if route.is_primary else primary_retry_index
                    ),
                    fallback_retry_index=(
                        fallback_retry_index + 1
                        if route.is_fallback else fallback_retry_index
                    ),
                    kwargs=kwargs,
                    logical_request_id=logical_request_id,
                    logical_operation=logical_operation,
                    request_fingerprint=request_fingerprint,
                    physical_attempt=physical_attempt + 1,
                )
            next_route = self.circuit.next_fallback_route(route)
            if allow_handoff and next_route is not None:
                self.circuit.record_event(
                    "vlm_http_error_model_handoff",
                    logical_request_id=logical_request_id,
                    logical_operation=logical_operation,
                    request_fingerprint=request_fingerprint or None,
                    physical_attempt=physical_attempt,
                    route=route.role,
                    model=route.model,
                    next_route=next_route.role,
                    next_model=next_route.model,
                    status_code=status,
                )
                _close_response(response)
                return self._send(
                    url,
                    route=next_route,
                    allow_handoff=True,
                    primary_retry_index=0,
                    fallback_retry_index=0,
                    kwargs=kwargs,
                    logical_request_id=logical_request_id,
                    logical_operation=logical_operation,
                    request_fingerprint=request_fingerprint,
                    physical_attempt=physical_attempt + 1,
                )
            _set_retry_exhausted(response)
            return response

        # Every remaining HTTP error gets a bounded, request-local backoff.
        # Transient statuses took their configured path above; source-shot VLM
        # errors use their own schedule. Physical slots are already released.
        if status >= 400:
            retry_index = (
                primary_retry_index if route.is_primary else fallback_retry_index
            )
            if retry_index == 0:
                delay_seconds = CLIENT_HTTP_ERROR_RETRY_DELAY_SECONDS
                self.circuit.record_event(
                    "client_http_error_retry_scheduled",
                    logical_request_id=logical_request_id,
                    logical_operation=logical_operation,
                    request_fingerprint=request_fingerprint or None,
                    physical_attempt=physical_attempt,
                    route=route.role,
                    model=route.model,
                    status_code=status,
                    delay_seconds=delay_seconds,
                )
                _close_response(response)
                self.circuit.wait(delay_seconds)
                return self._send(
                    url,
                    route=route,
                    allow_handoff=allow_handoff,
                    primary_retry_index=(
                        primary_retry_index + 1
                        if route.is_primary else primary_retry_index
                    ),
                    fallback_retry_index=(
                        fallback_retry_index + 1
                        if route.is_fallback else fallback_retry_index
                    ),
                    kwargs=kwargs,
                    logical_request_id=logical_request_id,
                    logical_operation=logical_operation,
                    request_fingerprint=request_fingerprint,
                    physical_attempt=physical_attempt + 1,
                )
            next_route = self.circuit.next_fallback_route(route)
            if allow_handoff and next_route is not None:
                self.circuit.record_event(
                    "client_http_error_model_handoff",
                    logical_request_id=logical_request_id,
                    logical_operation=logical_operation,
                    request_fingerprint=request_fingerprint or None,
                    physical_attempt=physical_attempt,
                    route=route.role,
                    model=route.model,
                    next_route=next_route.role,
                    next_model=next_route.model,
                    status_code=status,
                )
                _close_response(response)
                return self._send(
                    url,
                    route=next_route,
                    allow_handoff=True,
                    primary_retry_index=0,
                    fallback_retry_index=0,
                    kwargs=kwargs,
                    logical_request_id=logical_request_id,
                    logical_operation=logical_operation,
                    request_fingerprint=request_fingerprint,
                    physical_attempt=physical_attempt + 1,
                )
            _set_retry_exhausted(response)
            return response

        if route.is_primary:
            self.circuit.record_available(route)
        return response

    def _next_handoff_route(
        self,
        route: ModelRoute,
        *,
        primary_failed: bool,
    ) -> ModelRoute | None:
        if route.is_primary and not primary_failed:
            return None
        return self.circuit.next_fallback_route(route)

    def _retry_route(
        self,
        url: str,
        route: ModelRoute,
        *,
        primary_retry_index: int,
        fallback_retry_index: int,
        retry_after_seconds: float | None,
        error: str,
        kwargs: Mapping[str, Any],
        status_code: int | None = None,
        response_to_close: Any = None,
        logical_request_id: str,
        logical_operation: str,
        request_fingerprint: str,
        physical_attempt: int,
    ) -> Any | None:
        if route.is_primary:
            retry_index = primary_retry_index
            schedule = self.circuit.primary_retry_delays_seconds
        elif route.is_fallback:
            retry_index = fallback_retry_index
            schedule = self.circuit.fallback_retry_delays_seconds
        else:
            return None
        if retry_index >= len(schedule):
            return None
        delay_seconds = max(
            schedule[retry_index],
            float(retry_after_seconds or 0.0),
        )
        record_retry = (
            self.circuit.record_primary_retry
            if route.is_primary
            else self.circuit.record_fallback_retry
        )
        record_retry(
            route,
            retry_number=retry_index + 1,
            delay_seconds=delay_seconds,
            error=error,
            status_code=status_code,
            retry_after_seconds=retry_after_seconds,
            logical_request_id=logical_request_id,
            logical_operation=logical_operation,
            physical_attempt=physical_attempt,
        )
        if response_to_close is not None:
            _close_response(response_to_close)
        self.circuit.wait(delay_seconds)
        # Finish the selected route's bounded retry schedule before advancing
        # through the fallback chain. The first fallback may still admit a
        # recovered primary half-open probe after the shared cooldown; the last
        # fallback stays on itself until its own retry schedule is exhausted.
        next_route = (
            route
            if route.is_primary or route.role == "secondary_fallback"
            else self.circuit.select_route()
        )
        return self._send(
            url,
            route=next_route,
            allow_handoff=True,
            primary_retry_index=(
                primary_retry_index + 1
                if route.is_primary
                else primary_retry_index
            ),
            fallback_retry_index=(
                fallback_retry_index + 1
                if route.is_fallback
                else fallback_retry_index
            ),
            kwargs=kwargs,
            logical_request_id=logical_request_id,
            logical_operation=logical_operation,
            request_fingerprint=request_fingerprint,
            physical_attempt=physical_attempt + 1,
        )

    def __getattr__(self, name: str) -> Any:
        return getattr(self._session, name)


class _BufferedStreamingResponse:
    def __init__(self, response: Any, lines: list[bytes]) -> None:
        self._response = response
        self._lines = list(lines)

    def iter_lines(self, *args: Any, **kwargs: Any) -> Any:
        decode_unicode = bool(kwargs.get("decode_unicode"))
        for line in self._lines:
            yield line.decode("utf-8", errors="replace") if decode_unicode else line

    def __getattr__(self, name: str) -> Any:
        return getattr(self._response, name)


def create_failover_session(
    circuit: PersistentModelCircuitBreaker,
    *,
    request_limiter: SharedPhysicalRequestLimiter | None = None,
) -> ModelFailoverSession:
    return ModelFailoverSession(
        requests_session_for_base_url(circuit.base_url),
        circuit,
        request_limiter=request_limiter,
    )


def routed_model(value: Any, default: str) -> str:
    return str(getattr(value, "_auto_video_model", "") or default)


def routed_role(value: Any) -> str | None:
    role = str(getattr(value, "_auto_video_model_route", "") or "")
    return role or None


def failover_retry_exhausted(value: Any) -> bool:
    return bool(getattr(value, "_auto_video_failover_retry_exhausted", False))


def retry_after_seconds(response: Any) -> float | None:
    headers = getattr(response, "headers", {}) or {}
    raw = headers.get("Retry-After") or headers.get("retry-after")
    if raw is None:
        return None
    try:
        return max(0.0, float(raw))
    except (TypeError, ValueError):
        try:
            parsed = parsedate_to_datetime(str(raw))
        except (TypeError, ValueError, OverflowError):
            return None
        if parsed.tzinfo is None:
            parsed = parsed.replace(tzinfo=timezone.utc)
        return max(0.0, parsed.timestamp() - time.time())


def _model_route_unavailable_response(response: Any) -> bool:
    status = int(getattr(response, "status_code", 0) or 0)
    if status < 400:
        return False
    try:
        body = str(getattr(response, "text", "") or "").casefold()
    except Exception:
        return False
    return any(
        marker in body
        for marker in (
            "could not find an existing deployment",
            "no healthy deployments for this model",
            "no available account selected",
            "platformnoavailableaccount",
        )
    )


def _model_content_refusal(response: Any) -> bool:
    """Keep image-policy refusals outside the four-attempt retry sequence."""

    stream_lines = getattr(response, "_lines", None)
    if stream_lines is not None and "text/event-stream" in str(
        (getattr(response, "headers", {}) or {}).get("content-type") or ""
    ).casefold():
        stream_text = b"\n".join(stream_lines).decode(
            "utf-8", errors="replace"
        ).casefold()
        if any(marker in stream_text for marker in (
            "contentpolicyviolation", "content_policy_violation",
            "content policy violation", '"content_filter"',
            "input image may contain content that is not allowed",
        )):
            return True
        for line in stream_lines:
            if not line.startswith(b"data:"):
                continue
            try:
                event = json.loads(line[5:].strip())
            except (TypeError, ValueError):
                continue
            if not isinstance(event, Mapping):
                continue
            completed = event.get("response")
            if not isinstance(completed, Mapping):
                continue
            for item in completed.get("output") or ():
                if not isinstance(item, Mapping):
                    continue
                for block in item.get("content") or ():
                    if isinstance(block, Mapping) and block.get("type") == "refusal":
                        return True
        return False
    try:
        payload = response.json()
    except (TypeError, ValueError):
        payload = None
    if isinstance(payload, Mapping):
        error = payload.get("error")
        if isinstance(error, Mapping):
            detail = " ".join(
                str(error.get(key) or "") for key in ("type", "code", "message")
            )
        else:
            detail = str(error or "")
        choices = payload.get("choices")
        if isinstance(choices, list):
            for choice in choices:
                if isinstance(choice, Mapping) and (
                    str(choice.get("finish_reason") or "").casefold()
                    == "content_filter"
                    or isinstance(choice.get("message"), Mapping)
                    and bool(choice["message"].get("refusal"))
                ):
                    return True
    else:
        detail = str(getattr(response, "text", "") or "")
    detail = detail.casefold()
    return any(marker in detail for marker in (
        "contentpolicyviolation", "content_policy_violation",
        "content policy violation", "content_filter",
        "input image may contain content that is not allowed",
    ))


def _safe_endpoint(url: str) -> str:
    """Return a query-free endpoint suitable for persistent transport logs."""

    parsed = urlsplit(str(url))
    if parsed.scheme and parsed.netloc:
        return f"{parsed.scheme}://{parsed.netloc}{parsed.path}"
    return parsed.path or str(url).split("?", 1)[0]


def _cap_transport_timeout(value: Any, maximum_seconds: float) -> Any:
    """Bound a slow edit-VLM attempt without changing connect semantics."""

    if isinstance(value, bool) or value is None:
        return maximum_seconds
    if isinstance(value, (int, float)):
        return min(float(value), maximum_seconds)
    if isinstance(value, tuple) and len(value) == 2:
        connect, read = value
        if isinstance(read, (int, float)) and not isinstance(read, bool):
            return (connect, min(float(read), maximum_seconds))
    return value


def _json_safe_timeout(value: Any) -> Any:
    if value is None or isinstance(value, (int, float, str)):
        return value
    if isinstance(value, Sequence):
        return [
            item if isinstance(item, (int, float, str)) else str(item)
            for item in value
        ]
    return str(value)


def _limiter_snapshot(
    limiter: SharedPhysicalRequestLimiter | None,
) -> dict[str, int]:
    if limiter is None:
        return {}
    return {
        "limiter_active": limiter.active_requests,
        "limiter_waiting": limiter.waiting_requests,
        "limiter_peak": limiter.peak_active_requests,
        "limiter_capacity": limiter.max_concurrent_requests,
    }


def _response_trace_headers(response: Any) -> dict[str, str]:
    headers = getattr(response, "headers", {}) or {}
    lowered = {str(key).casefold(): value for key, value in headers.items()}
    selected: dict[str, str] = {}
    for name in ("x-request-id", "request-id", "cf-ray", "retry-after"):
        value = lowered.get(name)
        if value is not None:
            selected[name] = _safe_text(str(value), limit=256)
    return selected


def _buffer_stream(
    response: Any,
    *,
    deadline_monotonic: float | None = None,
) -> tuple[Any, bool]:
    content_type = str((getattr(response, "headers", {}) or {}).get("content-type") or "")
    if "text/event-stream" not in content_type.casefold():
        # The caller requested a streaming transport, so requests may not have
        # downloaded the JSON body yet. Force buffering while the physical request
        # limiter is still held; later decoding is then local-only.
        getattr(response, "content", None)
        return response, False
    lines: list[bytes] = []
    for raw_line in response.iter_lines():
        line = (
            raw_line
            if isinstance(raw_line, bytes)
            else str(raw_line).encode("utf-8", errors="replace")
        )
        lines.append(line)
        if deadline_monotonic is not None and time.monotonic() >= deadline_monotonic:
            _close_response(response)
            raise requests.Timeout(
                "Responses SSE exceeded the per-attempt absolute request deadline"
            )
    lowered = b"\n".join(lines).lower()
    transient = any(marker in lowered for marker in _TRANSIENT_SSE_MARKERS)
    return _BufferedStreamingResponse(response, lines), transient


def _set_route_metadata(value: Any, route: ModelRoute) -> Any:
    try:
        setattr(value, "_auto_video_model", route.model)
        setattr(value, "_auto_video_model_route", route.role)
    except Exception:
        pass
    return value


def _set_retry_exhausted(value: Any) -> Any:
    try:
        setattr(value, "_auto_video_failover_retry_exhausted", True)
    except Exception:
        pass
    return value


def _set_stream_deadline_enforced(value: Any) -> Any:
    try:
        setattr(value, "_auto_video_stream_deadline_enforced", True)
    except Exception:
        pass
    return value


def _close_response(response: Any) -> None:
    try:
        response.close()
    except Exception:
        pass


def _safe_text(value: Any, limit: int = 500) -> str:
    return " ".join(str(value).split())[:limit]


def _loopback_response_error(
    response: Any, url: str, status: int
) -> dict[str, str]:
    """Record only a bounded provider error body for trusted loopback 5xx."""

    host = (urlsplit(url).hostname or "").casefold()
    if status < 500 or host not in {"127.0.0.1", "localhost", "::1"}:
        return {}
    try:
        detail = _safe_text(getattr(response, "text", ""), limit=500)
    except Exception:
        detail = ""
    return {"provider_error": detail} if detail else {}


def _iso_timestamp(epoch: float) -> str:
    return datetime.fromtimestamp(epoch, tz=timezone.utc).isoformat()
