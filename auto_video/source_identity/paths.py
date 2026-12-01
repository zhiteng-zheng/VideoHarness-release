from __future__ import annotations

from pathlib import PurePosixPath, PureWindowsPath


def normalize_portable_source_path(value: str) -> str:
    """Return a project-relative, slash-normalized path suitable for JSON artifacts."""

    if not isinstance(value, str):
        raise ValueError("source_path must be a string")
    text = value.strip()
    if not text or "\x00" in text:
        raise ValueError("source_path must be a non-empty path")
    windows_path = PureWindowsPath(text)
    if windows_path.drive or windows_path.root:
        raise ValueError("source_path must be project-relative, not a Windows absolute path")
    portable = PurePosixPath(text.replace("\\", "/"))
    if portable.is_absolute():
        raise ValueError("source_path must be project-relative, not an absolute path")
    if ".." in portable.parts:
        raise ValueError("source_path must not traverse outside the project root")
    if portable.parts and portable.parts[0] == "~":
        raise ValueError("source_path must not depend on a machine-specific home directory")
    normalized = portable.as_posix()
    if normalized in {"", "."}:
        raise ValueError("source_path must identify a file below the project root")
    return normalized


def portable_source_path_key(value: str) -> str:
    """Return the Windows-equivalent comparison key for one portable source path."""

    return normalize_portable_source_path(value).casefold()
