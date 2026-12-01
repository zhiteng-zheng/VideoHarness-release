"""Own and reap browser/transfer descendants of a download worker."""

from __future__ import annotations

import functools
import ctypes
import multiprocessing
import os
import signal
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Callable


def _processes() -> dict[int, tuple[int, int, int, int, str]]:
    """Read PID, parent/group/session, birth tick and state without a ps binary."""
    result: dict[int, tuple[int, int, int, int, str]] = {}
    try:
        entries = tuple(Path("/proc").iterdir())
    except OSError:
        return result
    for entry in entries:
        if not entry.name.isdigit():
            continue
        try:
            raw = (entry / "stat").read_text()
            fields = raw[raw.rindex(")") + 2 :].split()
            result[int(entry.name)] = (
                int(fields[1]), int(fields[2]), int(fields[3]),
                int(fields[19]), fields[0],
            )
        except (OSError, ValueError, IndexError):
            continue
    return result


def _children(pid: int) -> dict[int, tuple[int, int, int, int, str]]:
    rows = _processes()
    owned = {pid}
    while True:
        additions = {child for child, row in rows.items() if row[0] in owned}
        additions -= owned
        if not additions:
            break
        owned.update(additions)
    # An isolated worker also owns children reparented before its cleanup.
    root = rows.get(pid)
    if root is not None and root[1] == root[2] == pid:
        owned.update(child for child, row in rows.items() if row[2] == pid)
    owned.discard(pid)
    owned.discard(os.getpid())
    return {child: rows[child] for child in owned if child in rows}


def _signal_children(
    children: dict[int, tuple[int, int, int, int, str]], signum: int,
) -> None:
    for pid, identity in children.items():
        try:
            raw = Path(f"/proc/{pid}/stat").read_text()
            fields = raw[raw.rindex(")") + 2 :].split()
            if int(fields[19]) != identity[3] or fields[0] == "Z":
                continue
            os.kill(pid, signum)
        except (OSError, ValueError, IndexError):
            continue


def _reap_children(pid: int) -> None:
    children = _children(pid)
    if not children:
        return
    _signal_children(children, signal.SIGTERM)
    deadline = time.monotonic() + 0.5
    while time.monotonic() < deadline:
        live = _processes()
        if not any(
            child in live and live[child][3] == row[3] and live[child][4] != "Z"
            for child, row in children.items()
        ):
            return
        time.sleep(0.025)
    _signal_children(children, signal.SIGKILL)


def _on_worker_termination(signum: int, _frame: Any) -> None:
    # This handler also protects workers spawned by an already-running parent
    # whose old cleanup code still calls Process.terminate() on the worker alone.
    signal.signal(signal.SIGTERM, signal.SIG_DFL)
    _reap_children(os.getpid())
    os.killpg(os.getpgrp(), signum)


def managed_download_worker(function: Callable[..., Any]) -> Callable[..., Any]:
    """Give spawned POSIX workers a private session and bounded child cleanup."""
    @functools.wraps(function)
    def wrapped(*args: Any, **kwargs: Any) -> Any:
        if sys.platform != "linux" or multiprocessing.current_process().name == "MainProcess":
            return function(*args, **kwargs)
        parent = os.getppid()
        os.setsid()
        signal.signal(signal.SIGTERM, _on_worker_termination)
        # Private sessions must still follow cancellation/death of the pipeline
        # that launched them. Set this before creating any browser descendants.
        libc = ctypes.CDLL(None, use_errno=True)
        if libc.prctl(1, signal.SIGTERM, 0, 0, 0) != 0:  # PR_SET_PDEATHSIG
            errno = ctypes.get_errno()
            raise OSError(errno, "cannot arm download-worker parent-death cleanup")
        if parent == 1 or os.getppid() != parent:
            _on_worker_termination(signal.SIGTERM, None)
        try:
            return function(*args, **kwargs)
        finally:
            _reap_children(os.getpid())
    return wrapped


def terminate_download_process_tree(process: multiprocessing.Process) -> None:
    """Cancel a worker and its descendants, keeping the caller's group intact."""
    if process.pid is None:
        return
    children = _children(process.pid) if os.name == "posix" else {}
    if process.is_alive() and os.name == "nt":
        subprocess.run(
            ["taskkill.exe", "/PID", str(process.pid), "/T", "/F"],
            check=False, capture_output=True,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        )
    elif process.is_alive():
        _signal_children(children, signal.SIGTERM)
        process.terminate()
    process.join(timeout=5.0)
    if process.is_alive():
        process.kill()
        process.join(timeout=2.0)
    # The worker can already have exited after reporting its result. Children
    # recorded while it was live still need cleanup even when is_alive is false.
    _signal_children(children, signal.SIGKILL)
