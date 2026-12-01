"""Route independent shot extraction to CPU and the persistent NVDEC runtime."""

from __future__ import annotations

import ctypes
import hashlib
import json
import os
import re
import subprocess
import threading
import time
import uuid
from contextlib import contextmanager, nullcontext
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Iterator

try:
    import fcntl
except ImportError:  # Windows fixture runs have no NVDEC runtime.
    fcntl = None  # type: ignore[assignment]


_SUPPORTED_GPU_CODECS = frozenset(
    {"h264", "hevc", "vp8", "vp9", "mpeg2video", "mpeg4", "mjpeg"}
)
_SUPPORTED_NV12_PIXEL_FORMATS = frozenset({"yuv420p", "yuvj420p", "nv12"})
_PERSISTENT_RUNTIME_ROOT = Path(__file__).resolve().parents[1] / ".runtime" / "nvdec"
_ROUTE = threading.local()
_FRAME_SLOT_WAIT_COORDINATOR = threading.Lock()
_NVDEC_WAIT_COORDINATOR = threading.Lock()
_GLOBAL_EXTRACTION_SLOT_ENV = "AUTO_VIDEO_GLOBAL_FRAME_EXTRACTION_SLOTS"
_GLOBAL_EXTRACTION_LOCK_ROOT_ENV = "AUTO_VIDEO_FRAME_EXTRACTION_LOCK_ROOT"
_DEFAULT_GLOBAL_EXTRACTION_SLOTS = 16


@dataclass(frozen=True)
class FrameDecodeRuntime:
    available: bool
    driver_version: str
    library_dir: Path | None
    library_sha256: str
    gpu_identity: str
    slots: int
    reason: str

    def identity(self, *, requested: str) -> dict[str, object]:
        return {
            "requested": requested,
            "effective": "hybrid_nvdec_v1" if requested == "hybrid_nvdec" and self.available else "cpu_only",
            "driver_version": self.driver_version if self.available else None,
            "library_sha256": self.library_sha256 if self.available else None,
            "gpu_identity": self.gpu_identity if self.available else None,
            "nvdec_slots": self.slots if self.available else 0,
            **({"nvdec_wait_for_slot": True} if nvdec_wait_for_slot() else {}),
        }


@dataclass(frozen=True)
class FrameDecodeRoute:
    backend: str
    library_dir: Path | None = None
    slot: int | None = None


_CPU_ROUTE = FrameDecodeRoute("cpu")


def nvdec_wait_for_slot() -> bool:
    value = os.environ.get("AUTO_VIDEO_NVDEC_WAIT_FOR_SLOT", "0")
    if value not in {"0", "1"}:
        raise ValueError("AUTO_VIDEO_NVDEC_WAIT_FOR_SLOT must be 0 or 1")
    return value == "1"


def current_frame_decode_route() -> FrameDecodeRoute:
    return getattr(_ROUTE, "current", _CPU_ROUTE)


def global_frame_extraction_slot_count() -> int:
    raw = os.environ.get(
        _GLOBAL_EXTRACTION_SLOT_ENV, str(_DEFAULT_GLOBAL_EXTRACTION_SLOTS)
    )
    try:
        slots = int(raw)
    except ValueError as exc:
        raise ValueError(f"{_GLOBAL_EXTRACTION_SLOT_ENV} must be an integer") from exc
    if not 1 <= slots <= 64:
        raise ValueError(f"{_GLOBAL_EXTRACTION_SLOT_ENV} must be between 1 and 64")
    return slots


def _first_live_frame_waiter(lock_root: Path) -> Path | None:
    """Discard crash-released tickets and return the oldest live waiter."""
    assert fcntl is not None
    for ticket in sorted(lock_root.glob("wait_*.lock")):
        try:
            descriptor = os.open(ticket, os.O_RDWR)
        except FileNotFoundError:
            continue
        try:
            try:
                fcntl.flock(descriptor, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                return ticket
            # Tickets are published only after their owner locks the inode.
            # An unlocked ticket therefore belongs to an exited waiter.
            ticket.unlink(missing_ok=True)
        finally:
            os.close(descriptor)
    return None


@contextmanager
def _frame_slot_fifo_turn(lock_root: Path) -> Iterator[None]:
    """One crash-released ticket per process makes acquisition fair."""
    assert fcntl is not None
    token = f"{os.getpid()}_{uuid.uuid4().hex}"
    pending = lock_root / f"pending_{token}.lock"
    descriptor = os.open(pending, os.O_CREAT | os.O_EXCL | os.O_RDWR, 0o666)
    ticket = None
    try:
        fcntl.flock(descriptor, fcntl.LOCK_EX | fcntl.LOCK_NB)
        ticket = lock_root / f"wait_{time.monotonic_ns():020d}_{token}.lock"
        pending.rename(ticket)
        while _first_live_frame_waiter(lock_root) != ticket:
            time.sleep(0.05)
        yield
    finally:
        if ticket is not None:
            ticket.unlink(missing_ok=True)
        pending.unlink(missing_ok=True)
        os.close(descriptor)


@contextmanager
def global_frame_extraction_slot() -> Iterator[int]:
    """Limit physical FFmpeg extraction across every pipeline process."""

    slots = global_frame_extraction_slot_count()
    if fcntl is None:
        yield 0
        return
    lock_root = Path(
        os.environ.get(
            _GLOBAL_EXTRACTION_LOCK_ROOT_ENV,
            "/dev/shm/auto_video_frame_extraction_slots",
        )
    )
    lock_root.mkdir(parents=True, exist_ok=True)
    descriptor: int | None = None
    acquired_slot: int | None = None
    start = (os.getpid() + threading.get_ident()) % slots
    # One waiter per process competes for a cross-process scan gate. Only its
    # owner polls the physical slots; sibling threads block on the local lock.
    # Nonblocking flock also works on filesystems without blocking-flock support.
    # All file locks are crash-released; no semaphore count can leak.
    gate = os.open(lock_root / "acquire.lock", os.O_CREAT | os.O_RDWR, 0o666)
    try:
        with _FRAME_SLOT_WAIT_COORDINATOR, _frame_slot_fifo_turn(lock_root):
            while True:
                try:
                    fcntl.flock(gate, fcntl.LOCK_EX | fcntl.LOCK_NB)
                    break
                except BlockingIOError:
                    time.sleep(0.05)
            while descriptor is None:
                for offset in range(slots):
                    slot = (start + offset) % slots
                    candidate = os.open(
                        lock_root / f"slot_{slot:02d}.lock", os.O_CREAT | os.O_RDWR, 0o666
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
    finally:
        os.close(gate)
    try:
        assert acquired_slot is not None
        yield acquired_slot
    finally:
        fcntl.flock(descriptor, fcntl.LOCK_UN)
        os.close(descriptor)


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _decoder_gpu_identity(listing: str) -> tuple[str, int]:
    mig = re.search(r"MIG\s+(\d+)g\.[^\n]*UUID:\s*(MIG-[^)]+)", listing)
    if mig is not None:
        assigned = min(7, max(1, int(mig.group(1))))
        return mig.group(2), _configured_nvdec_slots(assigned, allow_increase=False)
    # H100 has seven NVDEC engines according to NVIDIA's encode/decode
    # support matrix. Unknown whole GPUs retain the conservative single slot.
    # Refuse ambiguous multi-GPU listings because FFmpeg uses device zero.
    devices = re.findall(r"^GPU\s+\d+:[^\n]*UUID:\s*(GPU-[^)]+)", listing, re.MULTILINE)
    if len(devices) == 1:
        h100 = re.search(r"^GPU\s+\d+:\s*NVIDIA H100\b", listing, re.MULTILINE)
        detected = 7 if h100 is not None else 1
        return devices[0], _configured_nvdec_slots(detected, allow_increase=h100 is not None)
    raise ValueError("assigned video decoder device is unavailable or ambiguous")


def _configured_nvdec_slots(default: int, *, allow_increase: bool) -> int:
    raw = os.environ.get("AUTO_VIDEO_NVDEC_SLOTS", str(default))
    try:
        configured = int(raw)
    except ValueError as exc:
        raise ValueError("AUTO_VIDEO_NVDEC_SLOTS must be an integer") from exc
    if not 1 <= configured <= 64:
        raise ValueError("AUTO_VIDEO_NVDEC_SLOTS must be between 1 and 64")
    return configured if allow_increase else min(default, configured)


@lru_cache(maxsize=1)
def persistent_nvdec_runtime() -> FrameDecodeRuntime:
    if fcntl is None:
        return FrameDecodeRuntime(False, "", None, "", "", 0, "file locks unavailable")
    try:
        version_result = subprocess.run(
            ["nvidia-smi", "--query-gpu=driver_version", "--format=csv,noheader"],
            capture_output=True,
            text=True,
            timeout=8,
            check=True,
        )
        version = version_result.stdout.splitlines()[0].strip()
        if not re.fullmatch(r"\d+\.\d+\.\d+", version):
            raise ValueError("NVIDIA driver version is unavailable")
        root = _PERSISTENT_RUNTIME_ROOT / version
        library = root / "libnvcuvid.so.1"
        manifest = json.loads((root / "manifest.json").read_text(encoding="utf-8"))
        if manifest.get("driver_version") != version or not library.is_file():
            raise ValueError("persistent NVDEC library does not match the driver")
        digest = _sha256_file(library)
        if digest != manifest.get("library_sha256"):
            raise ValueError("persistent NVDEC library hash mismatch")
        ctypes.CDLL(str(library))
        listing = subprocess.run(
            ["nvidia-smi", "-L"], capture_output=True, text=True,
            timeout=8, check=True,
        ).stdout
        gpu_identity, slots = _decoder_gpu_identity(listing)
        return FrameDecodeRuntime(
            True, version, root, digest, gpu_identity, slots, "ready"
        )
    except (OSError, IndexError, ValueError, json.JSONDecodeError,
            subprocess.CalledProcessError, subprocess.TimeoutExpired) as exc:
        return FrameDecodeRuntime(
            False, "", None, "", "", 0, f"{type(exc).__name__}: {exc}"
        )


@contextmanager
def frame_decode_route(
    *, codec_name: str, requested: str, pixel_format: str = ""
) -> Iterator[FrameDecodeRoute]:
    runtime = persistent_nvdec_runtime() if requested == "hybrid_nvdec" else None
    selected = _CPU_ROUTE
    descriptor: int | None = None
    if (
        runtime is not None
        and runtime.available
        and codec_name.casefold() in _SUPPORTED_GPU_CODECS
        and (not pixel_format or pixel_format.casefold() in _SUPPORTED_NV12_PIXEL_FORMATS)
        and runtime.library_dir is not None
    ):
        lock_root = Path("/dev/shm/auto_video_nvdec")
        lock_root.mkdir(parents=True, exist_ok=True)
        gpu_key = hashlib.sha256(runtime.gpu_identity.encode("utf-8")).hexdigest()[:16]
        wait_for_gpu = nvdec_wait_for_slot()
        # Supported streams may wait for a GPU slot instead of falling back to
        # CPU merely because a decoder is occupied. Serialize waiting scans
        # locally so large frame pools do not create another polling storm.
        coordinator = _NVDEC_WAIT_COORDINATOR if wait_for_gpu else nullcontext()
        with coordinator:
            while descriptor is None:
                for slot in range(runtime.slots):
                    candidate = os.open(
                        lock_root / f"{gpu_key}_{slot}.lock", os.O_CREAT | os.O_RDWR, 0o666
                    )
                    try:
                        assert fcntl is not None
                        fcntl.flock(candidate, fcntl.LOCK_EX | fcntl.LOCK_NB)
                    except BlockingIOError:
                        os.close(candidate)
                        continue
                    descriptor = candidate
                    selected = FrameDecodeRoute("nvdec", runtime.library_dir, slot)
                    break
                if descriptor is None:
                    if not wait_for_gpu:
                        break
                    time.sleep(0.05)
    previous = getattr(_ROUTE, "current", _CPU_ROUTE)
    _ROUTE.current = selected
    try:
        yield selected
    finally:
        _ROUTE.current = previous
        if descriptor is not None:
            assert fcntl is not None
            fcntl.flock(descriptor, fcntl.LOCK_UN)
            os.close(descriptor)
