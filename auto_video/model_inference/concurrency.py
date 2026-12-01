from __future__ import annotations

from concurrent.futures import (
    FIRST_COMPLETED,
    CancelledError,
    Future,
    ThreadPoolExecutor,
    wait,
)
from typing import Any, Callable, Sequence, TypeVar


_Input = TypeVar("_Input")
_Output = TypeVar("_Output")


def bounded_ordered_map(
    values: Sequence[_Input],
    worker: Callable[[_Input], _Output],
    *,
    max_workers: int,
    thread_name_prefix: str,
    on_success: Callable[[int, _Output], None] | None = None,
) -> list[_Output]:
    """Map independent work with a bounded window and deterministic outcomes.

    Returned values always follow input order.  After the first observed failure,
    no replacement work is submitted; already-running calls are allowed to settle
    and the lowest submitted input-ordinal failure is raised.  ``on_success`` runs
    only on the coordinating thread, including for work which finishes while a
    sibling is failing, so callers can update durable progress without locks or
    worker-thread write races.
    """

    items = list(values)
    worker_limit = int(max_workers)
    if worker_limit <= 0:
        raise ValueError("bounded ordered map max_workers must be positive")
    if len(items) <= 1 or worker_limit == 1:
        completed: list[_Output] = []
        for ordinal, value in enumerate(items):
            result = worker(value)
            completed.append(result)
            if on_success is not None:
                on_success(ordinal, result)
        return completed

    worker_limit = min(worker_limit, len(items))
    completed_by_ordinal: dict[int, _Output] = {}
    failures: dict[int, Exception] = {}
    in_flight: dict[Future[_Output], int] = {}
    next_ordinal = 0

    def record_success(ordinal: int, result: _Output) -> None:
        completed_by_ordinal[ordinal] = result
        if on_success is not None:
            on_success(ordinal, result)

    def collect(future: Future[_Output], ordinal: int) -> None:
        try:
            record_success(ordinal, future.result())
        except CancelledError:
            return
        except Exception as exc:
            failures[ordinal] = exc

    def submit_one(executor: ThreadPoolExecutor, ordinal: int) -> None:
        in_flight[executor.submit(worker, items[ordinal])] = ordinal

    with ThreadPoolExecutor(
        max_workers=worker_limit,
        thread_name_prefix=thread_name_prefix,
    ) as executor:
        while next_ordinal < worker_limit:
            submit_one(executor, next_ordinal)
            next_ordinal += 1

        while in_flight and not failures:
            newly_done, _ = wait(tuple(in_flight), return_when=FIRST_COMPLETED)
            # Drain every completion visible at this boundary before deciding
            # whether the rolling window may submit more work.
            done = set(newly_done)
            done.update(future for future in in_flight if future.done())
            for future in sorted(done, key=lambda item: in_flight[item]):
                ordinal = in_flight.pop(future)
                collect(future, ordinal)
            if failures:
                break
            while next_ordinal < len(items) and len(in_flight) < worker_limit:
                submit_one(executor, next_ordinal)
                next_ordinal += 1

        if failures:
            # Pending calls are never needed after a known failure.  Active calls
            # settle so their content-addressed checkpoints remain reusable.
            for future in in_flight:
                future.cancel()
            for future in sorted(tuple(in_flight), key=lambda item: in_flight[item]):
                collect(future, in_flight[future])
            raise failures[min(failures)]

    return [completed_by_ordinal[index] for index in range(len(items))]


__all__ = ["bounded_ordered_map"]
