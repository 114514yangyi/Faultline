"""Domain modules. Each one owns its state builder, tools and tasks."""

from . import airline, retail, support  # noqa: F401  (import registers tools)

__all__ = ["airline", "retail", "support"]
