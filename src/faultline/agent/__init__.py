"""The product agent built on the benchmark's tools and environment.

The agent reuses the tool registry, simulated environments and scoring rules of the
evaluation framework: the same tools a model is graded on are the ones the product agent
calls, and the check vocabulary that grades episodes also gates answers at runtime.
"""

from .domains import DOMAINS, DomainConfig, get_domain
from .engine import AgentEngine, TurnResult
from .guard import GateResult, evaluate
from .service import create_app
from .store import Store, User

__all__ = [
    "DOMAINS",
    "DomainConfig",
    "get_domain",
    "AgentEngine",
    "TurnResult",
    "GateResult",
    "evaluate",
    "create_app",
    "Store",
    "User",
]
