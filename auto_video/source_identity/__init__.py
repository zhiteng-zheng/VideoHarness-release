"""Portable source identity contracts for future multi-video inputs."""

from .ids import (
    DEFAULT_SINGLE_SOURCE_ID,
    NAMESPACE_SEPARATOR,
    make_namespaced_id,
    parse_namespaced_id,
    validate_source_id,
)
from .schema import (
    SOURCE_IDENTITY_SCHEMA_VERSION,
    SourceAsset,
    SourceRangeRef,
    SourceRegistry,
)

__all__ = [
    "DEFAULT_SINGLE_SOURCE_ID",
    "NAMESPACE_SEPARATOR",
    "SOURCE_IDENTITY_SCHEMA_VERSION",
    "SourceAsset",
    "SourceRangeRef",
    "SourceRegistry",
    "make_namespaced_id",
    "parse_namespaced_id",
    "validate_source_id",
]
