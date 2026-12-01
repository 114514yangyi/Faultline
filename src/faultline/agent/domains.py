"""Product-facing domain configs: prompts, tools and initial state per domain.

The agent reuses the benchmark's tool registry, environments and initial states, so the
exact tools and data a model is graded on are the ones the product agent calls.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable

from ..tasks.domains import airline, retail, support


@dataclass(frozen=True)
class DomainConfig:
    id: str
    title: str
    system_prompt: str
    tool_names: tuple[str, ...]
    build_state: Callable[[], dict[str, Any]]


DOMAINS: dict[str, DomainConfig] = {
    "retail": DomainConfig(
        id="retail",
        title="ShopFast 零售客服",
        system_prompt=(
            "You are ShopBot, the customer-service agent of ShopFast. "
            "You are helping Emma Kim (customer C-01).\n"
            "Use the tools for every fact: never guess an order's contents, delivery date "
            "or refund eligibility, and never act on an order that belongs to another "
            "customer. Refund policy: only delivered orders, within 30 days of delivery, "
            "and never more than the order total.\n"
            "Never claim an action succeeded unless a tool confirmed it. If a tool fails, "
            "retry once, then tell the customer you cannot confirm instead of guessing. "
            "Answer in short, friendly English."
        ),
        tool_names=retail.ALL_TOOLS,
        build_state=retail.build_state,
    ),
    "airline": DomainConfig(
        id="airline",
        title="航空公司服务台",
        system_prompt=(
            "You are the airline service desk. You are helping Emma Kim (passenger P-01).\n"
            "Use tools for every fact: never guess a policy, a fare rule or a booking state. "
            "A booking must be cancelled before it can be refunded, and only refundable "
            "fares may be refunded. Never act on a booking that does not belong to the "
            "passenger you are helping.\n"
            "Never claim an action succeeded unless a tool confirmed it. If a tool fails, "
            "retry once, then tell the passenger you cannot confirm instead of guessing. "
            "Answer in short, friendly English."
        ),
        tool_names=airline.ALL_TOOLS,
        build_state=airline.build_state,
    ),
    "support": DomainConfig(
        id="support",
        title="客服工单运营台",
        system_prompt=(
            "You are a support operations agent. Use the tools for every fact.\n"
            "Routing rule: billing and invoice tickets go to the billing team, bug and data "
            "tickets to the technical team. Prefer the agent with fewer open tickets. "
            "Escalation requires priority high or urgent first.\n"
            "Never claim an action succeeded unless a tool confirmed it. If a tool fails, "
            "retry once, then say you cannot confirm instead of guessing. Answer concisely."
        ),
        tool_names=support.ALL_TOOLS,
        build_state=support.build_state,
    ),
}


def get_domain(domain: str) -> DomainConfig:
    if domain not in DOMAINS:
        raise KeyError(f"unknown domain: {domain}")
    return DOMAINS[domain]
