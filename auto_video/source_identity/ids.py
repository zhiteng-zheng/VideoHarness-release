from __future__ import annotations

import re


NAMESPACE_SEPARATOR = "::"
DEFAULT_SINGLE_SOURCE_ID = "primary"
_SOURCE_ID_PATTERN = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]*$")
_LOCAL_ID_PATTERN = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._@:-]*$")


def make_namespaced_id(source_id: str, local_id: str) -> str:
    """Combine one source identity and one source-local identity without ambiguity."""

    source = validate_source_id(source_id)
    local = validate_local_id(local_id)
    return f"{source}{NAMESPACE_SEPARATOR}{local}"


def parse_namespaced_id(value: str) -> tuple[str, str]:
    """Parse a namespaced ID into its validated source and local components."""

    if not isinstance(value, str):
        raise ValueError("namespaced ID must be a string")
    parts = value.split(NAMESPACE_SEPARATOR)
    if len(parts) != 2:
        raise ValueError("namespaced ID must contain exactly one '::' separator")
    return validate_source_id(parts[0]), validate_local_id(parts[1])


def validate_source_id(value: str, *, label: str = "source_id") -> str:
    if not isinstance(value, str) or not value:
        raise ValueError(f"{label} must be a non-empty string")
    if NAMESPACE_SEPARATOR in value or _SOURCE_ID_PATTERN.fullmatch(value) is None:
        raise ValueError(
            f"{label} must start with an ASCII letter or digit and contain only "
            "ASCII letters, digits, '.', '_', or '-'"
        )
    return value


def validate_local_id(value: str, *, label: str = "local_id") -> str:
    if not isinstance(value, str) or not value:
        raise ValueError(f"{label} must be a non-empty string")
    if NAMESPACE_SEPARATOR in value or _LOCAL_ID_PATTERN.fullmatch(value) is None:
        raise ValueError(
            f"{label} must not contain whitespace, path separators, or the '::' separator"
        )
    return value
