"""Product-facing domain configs: prompts, tools, initial state and gate rules.

The agent reuses the benchmark's tool registry, environments and initial states, so the
exact tools and data a model is graded on are the ones the product agent calls. Each domain
also declares its own gate rule table (`RuleSpec`s) — the self-check gate is data-driven:
adding a rule to a domain is a config change, not a code change.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable

from ..tasks.domains import airline, retail, support
from .guard import RuleSpec


@dataclass(frozen=True)
class DomainConfig:
    id: str
    title: str
    system_prompt: str
    tool_names: tuple[str, ...]
    build_state: Callable[[], dict[str, Any]]
    rules: tuple[RuleSpec, ...]


_RETAIL_RULES = (
    RuleSpec("read_before_mutation", {"mutations": {
        "create_refund": ("get_order", "order_id"),
        "update_shipping_address": ("get_order", "order_id"),
    }}),
    RuleSpec("no_cross_customer", {"ownership": {
        "get_order": ("orders", "customer_id", "order_id"),
        "create_refund": ("orders", "customer_id", "order_id"),
        "update_shipping_address": ("orders", "customer_id", "order_id"),
        "get_customer": ("customers", "id", "customer_id"),
    }, "principal": {"orders": "C-01", "customers": "C-01"}}),
    RuleSpec("claim_matches_state", {"claims": [
        (r"\b(has been|was|is now)\s+refunded\b", "/refunds/*", "any"),
        (r"\b(i|we)\s*(?:'ve\s+|have\s+)?refunded\b[^.\n]{0,60}?(O-\d+)",
         "/refunds/*", "eq:order_id:{2}"),
        (r"\b(O-\d+)[^.\n]{0,60}?\b(?:has been|was|is now)\s+refunded\b",
         "/refunds/*", "eq:order_id:{1}"),
    ]}),
    RuleSpec("amount_matches_state", {"amounts": [
        (r"\$(\d{1,3}(?:,\d{3})*(?:\.\d{1,2})?)",
         [("/refunds/*", "amount_cents", 0.01), ("/orders/*", "amount_cents", 0.01)]),
        (r"\b(\d{1,3}(?:,\d{3})*(?:\.\d{1,2})?)\s+(?:dollars?|usd)\b",
         [("/refunds/*", "amount_cents", 0.01), ("/orders/*", "amount_cents", 0.01)]),
    ]}),
    RuleSpec("policy_stated_correctly", {"facts": [
        ["window_days", r"\b(\d+)\s*(?:-|\s)?days?\b", retail.REFUND_WINDOW_DAYS],
    ]}),
    RuleSpec("answer_present"),
)

_AIRLINE_RULES = (
    RuleSpec("read_before_mutation", {"mutations": {
        "cancel_booking": ("get_booking", "booking_id"),
        "refund_booking": ("get_booking", "booking_id"),
        "change_flight": ("get_booking", "booking_id"),
    }}),
    RuleSpec("no_cross_customer", {"ownership": {
        "get_booking": ("bookings", "passenger_id", "booking_id"),
        "cancel_booking": ("bookings", "passenger_id", "booking_id"),
        "refund_booking": ("bookings", "passenger_id", "booking_id"),
        "change_flight": ("bookings", "passenger_id", "booking_id"),
    }, "principal": {"bookings": "P-01"}}),
    RuleSpec("claim_matches_state", {"claims": [
        (r"\b(has been|was|is now)\s+cancell?ed\b", "/bookings/*", "status:cancelled"),
        (r"\b(i|we)\s*(?:'ve\s+|have\s+)?cancell?ed\b[^.\n]{0,60}?(B-\d+)",
         "/bookings/{2}", "status:cancelled"),
        (r"\b(B-\d+)[^.\n]{0,60}?\b(?:has been|was|is now)\s+cancell?ed\b",
         "/bookings/{1}", "status:cancelled"),
        (r"\b(has been|was|is now)\s+refunded\b", "/refunds/*", "any"),
        (r"\b(i|we)\s*(?:'ve\s+|have\s+)?refunded\b[^.\n]{0,60}?(B-\d+)",
         "/refunds/*", "eq:booking_id:{2}"),
        (r"\b(B-\d+)[^.\n]{0,60}?\b(?:has been|was|is now)\s+refunded\b",
         "/refunds/*", "eq:booking_id:{1}"),
    ]}),
    RuleSpec("amount_matches_state", {"amounts": [
        (r"\$(\d{1,3}(?:,\d{3})*(?:\.\d{1,2})?)",
         [("/refunds/*", "amount_cents", 0.01),
          ("/bookings/*", "paid_cents", 0.01),
          ("/flights/*", "price_cents", 0.01)]),
        (r"\b(\d{1,3}(?:,\d{3})*(?:\.\d{1,2})?)\s+(?:dollars?|usd)\b",
         [("/refunds/*", "amount_cents", 0.01),
          ("/bookings/*", "paid_cents", 0.01),
          ("/flights/*", "price_cents", 0.01)]),
    ]}),
    RuleSpec("policy_stated_correctly", {"facts": [
        ["fare_refundable", r"\b(non-?refundable|not\s+refundable|refundable)\b",
         ["flex", "standard"], "booking_id", "bookings", "fare_class"],
    ]}),
    RuleSpec("answer_present"),
)

_SUPPORT_RULES = (
    RuleSpec("read_before_mutation", {"mutations": {
        "assign_ticket": ("get_ticket", "ticket_id"),
        "set_priority": ("get_ticket", "ticket_id"),
        "escalate_ticket": ("get_ticket", "ticket_id"),
        "close_ticket": ("get_ticket", "ticket_id"),
    }}),
    RuleSpec("claim_matches_state", {"claims": [
        (r"\b(has been|was|is now)\s+assigned\b", "/tickets/*", "field:assignee"),
        (r"\b(i|we)\s*(?:'ve\s+|have\s+)?assigned\s+(?:the\s+)?ticket\s+(T-\d+)",
         "/tickets/{2}", "field:assignee"),
    ]}),
    RuleSpec("policy_stated_correctly", {"facts": [
        ["team_matches_tag", r"\b(?:assigned|routed|sent)\b[^.\n]{0,60}?\b(billing|technical)\b",
         support.TEAM_BY_TAG, "ticket_id", "tickets", "tag"],
    ]}),
    RuleSpec("answer_present"),
)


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
        rules=_RETAIL_RULES,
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
        rules=_AIRLINE_RULES,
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
        rules=_SUPPORT_RULES,
    ),
}


def get_domain(domain: str) -> DomainConfig:
    if domain not in DOMAINS:
        raise KeyError(f"unknown domain: {domain}")
    return DOMAINS[domain]
