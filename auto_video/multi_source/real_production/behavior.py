from __future__ import annotations


PRE_MOTION_VISUAL_V1 = "pre_motion_visual_v1"
OPTIMIZED_VISUAL_V1 = "optimized_visual_v1"
DEFAULT_PRODUCTION_VISUAL_PROFILE = PRE_MOTION_VISUAL_V1
PRODUCTION_VISUAL_PROFILES = frozenset(
    {
        PRE_MOTION_VISUAL_V1,
        OPTIMIZED_VISUAL_V1,
    }
)


def validate_production_visual_profile(value: object) -> str:
    """Return a supported, explicit production-visual behavior profile."""

    if not isinstance(value, str) or value not in PRODUCTION_VISUAL_PROFILES:
        supported = ", ".join(sorted(PRODUCTION_VISUAL_PROFILES))
        raise ValueError(
            "production visual profile must be one of: " + supported
        )
    return value


def is_pre_motion_visual_profile(value: object) -> bool:
    return (
        validate_production_visual_profile(value)
        == PRE_MOTION_VISUAL_V1
    )
