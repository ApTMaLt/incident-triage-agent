"""SRE-Jev calibrated CPU cascade router and continual learning package."""

from typing import Any

__all__ = ["RouteDecision", "SREJevArbiter", "jev_arbiter"]


def __getattr__(name: str) -> Any:
    if name in __all__:
        from src.jev import arbiter

        return getattr(arbiter, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
