from __future__ import annotations

import threading
from dataclasses import dataclass, field
from typing import Any


class PlannedBudgetInfeasible(RuntimeError):
    """Static planning proved that an online call budget cannot be respected."""

    def __init__(self, *, planned: int, limit: int, scope: str) -> None:
        self.planned = int(planned)
        self.limit = int(limit)
        self.scope = str(scope)
        super().__init__(
            f"planned_budget_infeasible: {self.scope} worst-case call plan "
            f"{self.planned} exceeds limit {self.limit}"
        )


class CallBudgetExceeded(RuntimeError):
    """Raised before issuing a request that would exceed an active call budget."""

    def __init__(self, *, used: int, limit: int, scope: str, task: str) -> None:
        self.used = int(used)
        self.limit = int(limit)
        self.scope = str(scope)
        self.task = str(task)
        super().__init__(
            f"call_budget_exceeded: {self.scope} used {self.used}/{self.limit}; "
            f"refusing new request for {self.task}"
        )


@dataclass
class CallBudgetLedger:
    """Deterministic request-attempt ledger; reserve happens before network I/O."""

    limit: int
    scope: str
    used: int = 0
    stopped: bool = False
    stop_reason: str | None = None
    _lock: threading.RLock = field(
        default_factory=threading.RLock,
        init=False,
        repr=False,
        compare=False,
    )

    def __post_init__(self) -> None:
        if self.limit <= 0:
            raise ValueError("call budget limit must be positive")
        if not self.scope.strip():
            raise ValueError("call budget scope is required")

    def reserve(self, task: str) -> int:
        # Bounded semantic/VLM workers may reserve requests in parallel.  Keep
        # the limit check and increment atomic so the final slot cannot be spent
        # by more than one physical request.
        with self._lock:
            if self.used >= self.limit:
                self.stopped = True
                self.stop_reason = "runtime_call_budget_exhausted"
                raise CallBudgetExceeded(
                    used=self.used,
                    limit=self.limit,
                    scope=self.scope,
                    task=task,
                )
            self.used += 1
            return self.used

    def snapshot(self) -> dict[str, Any]:
        with self._lock:
            return {
                "scope": self.scope,
                "limit": self.limit,
                "used": self.used,
                "remaining": max(0, self.limit - self.used),
                "stopped": self.stopped,
                "stop_reason": self.stop_reason,
            }
