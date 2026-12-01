"""One-shot deadline watchdog scoped to explicitly registered research smoke groups.

Never registers or stops CLIProxy, Codex, or arbitrary existing process groups.
Registered run leaders must own a private session/process group (PID == PGID).
"""
from __future__ import annotations

import argparse
import fcntl
import json
import os
import signal
import subprocess
import sys
import tempfile
import time
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

SCOPE = "gen-searcher-realtime-smoke-01-only"


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _identity(pid: int) -> dict[str, Any] | None:
    try:
        text = Path(f"/proc/{int(pid)}/stat").read_text()
        fields = text[text.rfind(")") + 2:].split()
        if fields[0] in {"Z", "X"}:
            return None
        return {"pid": int(pid), "pgid": int(fields[2]), "start_ticks": int(fields[19])}
    except (OSError, ValueError, IndexError):
        return None


def _matches(target: dict[str, Any]) -> bool:
    pid = int(target.get("pid", 0))
    if pid <= 1 or int(target.get("pgid", 0)) != pid:
        return False
    actual = _identity(pid)
    return actual is not None and all(actual[key] == target.get(key) for key in ("pid", "pgid", "start_ticks"))


def _atomic(path: Path, data: dict[str, Any]) -> None:
    descriptor, name = tempfile.mkstemp(prefix=".deadline-", dir=path.parent)
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8") as stream:
            json.dump(data, stream, ensure_ascii=False, indent=2)
            stream.write("\n")
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(name, path)
    finally:
        if os.path.exists(name):
            os.unlink(name)


@contextmanager
def _locked(control_path: Path):
    path = control_path.resolve()
    with path.with_suffix(".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        data = json.loads(path.read_text())
        if data.get("scope") != SCOPE:
            raise RuntimeError("deadline control belongs to another task")
        yield path, data


def assert_before_deadline(control_path: Path | str) -> None:
    with _locked(Path(control_path)) as (_, data):
        if data.get("stop_requested") or datetime.now(timezone.utc) >= datetime.fromisoformat(data["deadline_utc"]):
            raise RuntimeError("research deadline reached; no further task execution permitted")


def register_current_run(control_path: Path | str) -> dict[str, Any]:
    """Call only inside a newly launched dedicated-session smoke subprocess."""
    pid = os.getpid()
    identity = _identity(pid)
    if identity is None or identity["pgid"] != pid or os.getsid(pid) != pid:
        raise RuntimeError("research run must have its own new session/process group")
    with _locked(Path(control_path)) as (path, data):
        if data.get("stop_requested") or datetime.now(timezone.utc) >= datetime.fromisoformat(data["deadline_utc"]):
            raise RuntimeError("research deadline reached; refusing registration")
        if pid == data.get("timer_pid"):
            raise RuntimeError("watchdog cannot register itself")
        target = {**identity, "registered_at": _now(), "scope": SCOPE}
        targets = data.setdefault("targets", [])
        if not any(row.get("pid") == pid and row.get("start_ticks") == identity["start_ticks"] for row in targets):
            targets.append(target)
        _atomic(path, data)
        return target


def _signal_targets(targets: list[dict[str, Any]], signum: int) -> list[dict[str, Any]]:
    sent = []
    for target in targets:
        if target.get("scope") != SCOPE or not _matches(target):
            continue
        try:
            os.killpg(int(target["pid"]), signum)
            sent.append({"pid": target["pid"], "start_ticks": target["start_ticks"], "signal": signum})
        except ProcessLookupError:
            pass
    return sent


def watchdog(control_path: Path | str) -> None:
    control = Path(control_path)
    while True:
        with _locked(control) as (path, data):
            remaining = (datetime.fromisoformat(data["deadline_utc"]) - datetime.now(timezone.utc)).total_seconds()
            if remaining <= 0 or data.get("stop_requested"):
                data.update({"stop_requested": True, "state": "stopping", "stop_requested_at": _now()})
                targets = list(data.get("targets", []))
                _atomic(path, data)
                _atomic(path.parent / "STOP.deadline.json", {"scope": SCOPE, "deadline_utc": data["deadline_utc"], "stopped_at": _now()})
                break
            data["timer_heartbeat_at"] = _now()
            _atomic(path, data)
        time.sleep(min(30.0, remaining))
    sent = _signal_targets(targets, signal.SIGTERM)
    time.sleep(5.0)
    sent.extend(_signal_targets(targets, signal.SIGKILL))
    with _locked(control) as (path, data):
        data.update({"state": "stopped", "completed_at": _now(), "signals_sent": sent})
        _atomic(path, data)


def start(control_path: Path | str) -> dict[str, Any]:
    control = Path(control_path).resolve()
    with _locked(control) as (path, data):
        if data.get("stop_requested") or datetime.now(timezone.utc) >= datetime.fromisoformat(data["deadline_utc"]):
            raise RuntimeError("deadline already reached")
        timer = data.get("timer_identity")
        if timer and _matches(timer):
            return data
        # A still-live recorded PID with mismatched identity is not adopted or killed.
        process = subprocess.Popen([sys.executable, str(Path(__file__).resolve()), "watch", str(control)],
                                   stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL,
                                   stderr=subprocess.DEVNULL, start_new_session=True, close_fds=True)
        identity = _identity(process.pid)
        data.update({"timer_pid": process.pid, "timer_identity": identity, "timer_started_at": _now(), "state": "armed"})
        _atomic(path, data)
        return data


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=("start", "status", "watch"))
    parser.add_argument("control_path", type=Path)
    args = parser.parse_args()
    if args.action == "watch":
        watchdog(args.control_path)
    elif args.action == "start":
        print(json.dumps(start(args.control_path), ensure_ascii=False))
    else:
        with _locked(args.control_path) as (_, data):
            print(json.dumps(data, ensure_ascii=False))


if __name__ == "__main__":
    main()
