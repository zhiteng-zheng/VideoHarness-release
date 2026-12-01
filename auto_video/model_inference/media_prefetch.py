from __future__ import annotations

import os
import queue
import threading
import time
from concurrent.futures import Future
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Callable, Iterator, Sequence

try:
    import fcntl
except ImportError:  # Windows test environments do not provide flock.
    fcntl = None  # type: ignore[assignment]

from .openai_api import (
    _hf_image_read_mirror,
    requests_session_for_base_url,
    routed_public_media_url,
)


_GLOBAL_PREFETCH_REQUESTS_ENV = "AUTO_VIDEO_GLOBAL_MEDIA_PREFETCH_REQUESTS"
_GLOBAL_PREFETCH_LOCK_ROOT_ENV = "AUTO_VIDEO_MEDIA_PREFETCH_LOCK_ROOT"
_DEFAULT_GLOBAL_PREFETCH_REQUESTS = 8


def global_media_prefetch_request_count() -> int:
    raw = os.environ.get(
        _GLOBAL_PREFETCH_REQUESTS_ENV,
        str(_DEFAULT_GLOBAL_PREFETCH_REQUESTS),
    )
    try:
        requests = int(raw)
    except ValueError as exc:
        raise ValueError(
            f"{_GLOBAL_PREFETCH_REQUESTS_ENV} must be an integer"
        ) from exc
    if not 1 <= requests <= 32:
        raise ValueError(
            f"{_GLOBAL_PREFETCH_REQUESTS_ENV} must be between 1 and 32"
        )
    return requests

@contextmanager
def global_media_prefetch_request_slot() -> Iterator[int]:
    """Limit Relay prefetch HTTP requests across all pipeline processes."""

    slots = global_media_prefetch_request_count()
    if fcntl is None:
        yield 0
        return
    lock_root = Path(
        os.environ.get(
            _GLOBAL_PREFETCH_LOCK_ROOT_ENV,
            "/dev/shm/auto_video_media_prefetch_slots",
        )
    )
    lock_root.mkdir(parents=True, exist_ok=True)
    descriptor: int | None = None
    acquired_slot: int | None = None
    start = (os.getpid() + threading.get_ident()) % slots
    while descriptor is None:
        for offset in range(slots):
            slot = (start + offset) % slots
            candidate = os.open(
                lock_root / f"slot_{slot:02d}.lock",
                os.O_CREAT | os.O_RDWR,
                0o666,
            )
            try:
                fcntl.flock(candidate, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                os.close(candidate)
                continue
            descriptor = candidate
            acquired_slot = slot
            break
        if descriptor is None:
            time.sleep(0.02)
    try:
        assert acquired_slot is not None
        yield acquired_slot
    finally:
        fcntl.flock(descriptor, fcntl.LOCK_UN)
        os.close(descriptor)


class MediaPrefetchError(RuntimeError):
    """The Relay did not confirm that all requested media are cached."""

    def __init__(self, message: str, *, failed_labels: Sequence[str] = ()) -> None:
        super().__init__(message)
        self.failed_labels = tuple(failed_labels)


class MediaPrefetchTransportError(RuntimeError):
    """The prefetch request failed before Relay returned per-URL results."""

    def __init__(
        self,
        message: str,
        *,
        status_code: int | None = None,
    ) -> None:
        super().__init__(message)
        self.status_code = status_code


class RelayMediaPrefetcher:
    """Warm the Relay's media cache without using a model request slot."""

    def __init__(
        self,
        *,
        base_url: str,
        api_key: str,
        batch_size: int = 64,
        workers: int = 8,
        timeout_seconds: float = 400.0,
        retry_delay_seconds: float = 5.0,
        coalesce_seconds: float = 0.2,
        session_factory: Callable[[], Any] | None = None,
    ) -> None:
        if (
            not 1 <= batch_size <= 64
            or workers < 0
            or timeout_seconds <= 0
            or retry_delay_seconds < 0
            or not 0 <= coalesce_seconds <= 2
        ):
            raise ValueError("invalid Relay media prefetch limits")
        self.endpoint = base_url.rstrip("/") + "/media/prefetch"
        self.api_key = api_key
        self.batch_size = batch_size
        self.workers = workers
        self.timeout_seconds = timeout_seconds
        self.retry_delay_seconds = retry_delay_seconds
        self.coalesce_seconds = coalesce_seconds
        mirror = _hf_image_read_mirror(base_url)
        self._route_url = lambda url: routed_public_media_url(
            base_url, url, mirror=mirror
        )
        create_session = session_factory or (
            lambda: requests_session_for_base_url(base_url)
        )
        self._session_factory = create_session
        self._queue: queue.Queue[tuple[tuple[str, ...], Future[dict[str, str]]]] = queue.Queue()
        self._futures: dict[str, Future[dict[str, str]]] = {}
        self._lock = threading.Lock()
        self.audit_records: list[dict[str, Any]] = []
        for index in range(workers):
            session = create_session()
            threading.Thread(
                target=self._worker,
                args=(session,),
                name=f"relay-media-prefetch-{index}",
                daemon=True,
            ).start()

    def stage(self, urls: Sequence[str]) -> None:
        """Queue newly published URLs immediately, in Relay-sized batches."""
        with self._lock:
            new_urls = tuple(
                dict.fromkeys(
                    routed for url in urls
                    if (routed := self._route_url(url)) not in self._futures
                )
            )
            for offset in range(0, len(new_urls), self.batch_size):
                batch = new_urls[offset:offset + self.batch_size]
                future: Future[dict[str, str]] = Future()
                for url in batch:
                    self._futures[url] = future
                if self.workers:
                    self._queue.put((batch, future))
                else:
                    session = self._session_factory()
                    threading.Thread(
                        target=self._run_unbounded_batch,
                        args=(session, batch, future),
                        name="relay-media-prefetch-unbounded",
                        daemon=True,
                    ).start()

    def wait_for(self, urls: Sequence[str]) -> tuple[str, ...]:
        """Return unconfirmed URLs; only confirmed URLs may be sent onward."""
        originals = tuple(dict.fromkeys(urls))
        pending = tuple(dict.fromkeys(self._route_url(url) for url in originals))
        for attempt in range(2):
            if not pending:
                return ()
            self.stage(pending)
            with self._lock:
                assignments = {url: self._futures[url] for url in pending}
            results: dict[Future[dict[str, str]], dict[str, str]] = {}
            request_errors: dict[Future[dict[str, str]], Exception] = {}
            for future in dict.fromkeys(assignments.values()):
                # _fetch applies the configured timeout once the request starts.
                try:
                    results[future] = future.result()
                except Exception as exc:
                    request_errors[future] = exc
            failed = tuple(
                url for url, future in assignments.items()
                if future in request_errors
                or results[future].get(url) not in {"hit", "miss"}
            )
            if not failed:
                return ()
            if attempt == 0:
                with self._lock:
                    for url in failed:
                        if self._futures.get(url) is assignments[url]:
                            self._futures.pop(url)
                pending = failed
                if request_errors and self.retry_delay_seconds:
                    time.sleep(self.retry_delay_seconds)
        with self._lock:
            for url in pending:
                if self._futures.get(url) is assignments[url]:
                    self._futures.pop(url)
        if request_errors:
            # A request-level failure cannot identify one bad URL, but it also
            # must not escape the media boundary and fail the whole source.
            # Treat only this caller's still-unconfirmed URLs as unavailable;
            # visual callers can then exclude the affected shot(s) while
            # independent packages continue.
            cause = next(iter(request_errors.values()))
            with self._lock:
                self.audit_records.append(
                    {
                        "count": len(pending),
                        "hit": 0,
                        "miss": 0,
                        "error": 0,
                        "unconfirmed": len(pending),
                        "request_error": True,
                        "terminal_unconfirmed": True,
                        "error_type": type(cause).__name__,
                        "status_code": getattr(
                            getattr(cause, "response", None), "status_code", None
                        ),
                        "error_detail": str(cause)[:500],
                    }
                )
        return tuple(url for url in originals if self._route_url(url) in pending)

    def _worker(self, session: Any) -> None:
        while True:
            items = [self._queue.get()]
            url_count = len(items[0][0])
            deadline = time.monotonic() + self.coalesce_seconds
            while url_count < self.batch_size:
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    break
                try:
                    candidate = self._queue.get(timeout=remaining)
                except queue.Empty:
                    break
                if url_count + len(candidate[0]) > self.batch_size:
                    self._queue.put(candidate)
                    self._queue.task_done()
                    break
                items.append(candidate)
                url_count += len(candidate[0])
            self._complete_items(session, items)
            for _item in items:
                self._queue.task_done()

    def _run_unbounded_batch(
        self,
        session: Any,
        urls: tuple[str, ...],
        future: Future[dict[str, str]],
    ) -> None:
        try:
            self._complete_batch(session, urls, future)
        finally:
            close = getattr(session, "close", None)
            if callable(close):
                close()

    def _complete_batch(
        self,
        session: Any,
        urls: tuple[str, ...],
        future: Future[dict[str, str]],
    ) -> None:
        self._complete_items(session, [(urls, future)])

    def _complete_items(
        self,
        session: Any,
        items: Sequence[tuple[tuple[str, ...], Future[dict[str, str]]]],
    ) -> None:
        active = [
            (urls, future)
            for urls, future in items
            if future.set_running_or_notify_cancel()
        ]
        if not active:
            return
        combined_urls = tuple(
            url for urls, _future in active for url in urls
        )
        try:
            statuses = self._fetch(session, combined_urls)
        except Exception as exc:
            with self._lock:
                self.audit_records.append({
                    "count": len(combined_urls),
                    "logical_batch_count": len(active),
                    "hit": 0,
                    "miss": 0,
                    "error": 0,
                    "unconfirmed": len(combined_urls),
                    "request_error": True,
                    "error_type": type(exc).__name__,
                    "status_code": getattr(
                        getattr(exc, "response", None), "status_code", None
                    ),
                    "error_detail": str(exc)[:500],
                })
            for _urls, future in active:
                future.set_exception(exc)
            return
        for urls, future in active:
            future.set_result({url: statuses[url] for url in urls})

    def _fetch(self, session: Any, urls: tuple[str, ...]) -> dict[str, str]:
        with global_media_prefetch_request_slot():
            response = session.post(
                self.endpoint,
                headers={
                    "Authorization": f"Bearer {self.api_key}",
                    "Content-Type": "application/json",
                },
                json={"urls": list(urls)},
                timeout=self.timeout_seconds,
            )
            response.raise_for_status()
            data = response.json()
        if not isinstance(data, dict) or data.get("prefetch") is not True:
            raise ValueError("Relay media prefetch returned an invalid response")
        items = data.get("items")
        if not isinstance(items, list):
            raise ValueError("Relay media prefetch omitted items")
        statuses: dict[str, str] = {}
        for item in items:
            if not isinstance(item, dict) or item.get("url") not in urls:
                raise ValueError("Relay media prefetch returned an unknown item")
            url = item["url"]
            if url in statuses:
                raise ValueError("Relay media prefetch returned a duplicate item")
            status = item.get("status")
            if status not in {"hit", "miss", "error"}:
                raise ValueError("Relay media prefetch returned an invalid item status")
            statuses[url] = status
        if set(statuses) != set(urls):
            raise ValueError("Relay media prefetch returned incomplete per-URL results")
        with self._lock:
            self.audit_records.append({
                "count": len(urls),
                "hit": sum(value == "hit" for value in statuses.values()),
                "miss": sum(value == "miss" for value in statuses.values()),
                "error": sum(value == "error" for value in statuses.values()),
            })
        return statuses
