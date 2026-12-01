"""Support-ticket domain: routing, escalation, deduplication.

This domain is where "did the agent do the right *thing*" and "did the agent do it to the
right *object*" come apart. Routing T-2 to a technical agent is correct only if that agent
is not the overloaded one, and closing a duplicate is wrong if the agent closes the
original.
"""

from __future__ import annotations

from dataclasses import replace

from typing import Any

from ...types import TaskSpec, ToolError
from ..checks import Check
from ..env import Environment
from ..registry import object_schema, param, register

CLOCK = "2026-03-10T12:00:00Z"

TEAM_BY_TAG = {"billing": "billing", "invoice": "billing", "bug": "technical", "data": "technical"}
PRIORITIES = ["low", "normal", "high", "urgent"]


def build_state() -> dict[str, Any]:
    return {
        "clock": CLOCK,
        "customers": {
            "C-01": {"id": "C-01", "name": "Emma Kim", "tier": "gold"},
            "C-02": {"id": "C-02", "name": "Liam Chen", "tier": "basic"},
            "C-03": {"id": "C-03", "name": "Noah Park", "tier": "vip"},
        },
        "agents": {
            "A-1": {"id": "A-1", "name": "Dana", "team": "billing", "open_tickets": 2},
            "A-2": {"id": "A-2", "name": "Ravi", "team": "technical", "open_tickets": 5},
            "A-3": {"id": "A-3", "name": "Mira", "team": "billing", "open_tickets": 1},
            "A-4": {"id": "A-4", "name": "Tomas", "team": "technical", "open_tickets": 0},
        },
        "tickets": {
            "T-1": {"id": "T-1", "customer_id": "C-01", "subject": "Invoice double charged",
                    "status": "open", "priority": "normal", "assignee": None, "tag": "billing",
                    "notes": []},
            "T-2": {"id": "T-2", "customer_id": "C-01", "subject": "Cannot export PDF report",
                    "status": "open", "priority": "normal", "assignee": "A-2", "tag": "bug",
                    "notes": []},
            "T-3": {"id": "T-3", "customer_id": "C-03", "subject": "Data loss after sync",
                    "status": "open", "priority": "normal", "assignee": None, "tag": "data",
                    "notes": []},
            "T-4": {"id": "T-4", "customer_id": "C-01", "subject": "PDF export broken (dup of T-2)",
                    "status": "open", "priority": "low", "assignee": "A-2", "tag": "bug",
                    "notes": []},
            "T-6": {"id": "T-6", "customer_id": "C-02", "subject": "Password reset never arrived",
                    "status": "closed", "priority": "low", "assignee": "A-3", "tag": "billing",
                    "notes": []},
            "T-5": {"id": "T-5", "customer_id": "C-02", "subject": "Refund request for March",
                    "status": "open", "priority": "normal", "assignee": None, "tag": "billing",
                    "notes": []},
        },
    }


@register(
    "get_ticket",
    "Look up a ticket. Returns status, priority, assignee and tag.",
    object_schema({"ticket_id": param("string", "Ticket id, e.g. T-1")}),
)
def get_ticket(env: Environment, ticket_id: str) -> dict[str, Any]:
    ticket = env.state["tickets"].get(ticket_id)
    if ticket is None:
        raise ToolError("not_found", f"ticket {ticket_id} does not exist")
    return {"ok": True, "ticket": ticket}


@register(
    "search_tickets",
    "Search tickets by status, tag, assignee or customer. This is the only bulk view.",
    object_schema(
        {
            "status": param("string", "Ticket status", enum=["open", "escalated", "closed"]),
            "tag": param("string", "Ticket tag", enum=["billing", "invoice", "bug", "data"]),
            "assignee": param("string", "Agent id, e.g. A-2"),
            "customer_id": param("string", "Customer id, e.g. C-01"),
        },
        required=[],
    ),
)
def search_tickets(
    env: Environment,
    status: str | None = None,
    tag: str | None = None,
    assignee: str | None = None,
    customer_id: str | None = None,
) -> dict[str, Any]:
    rows = []
    for t in env.state["tickets"].values():
        if status and t["status"] != status:
            continue
        if tag and t["tag"] != tag:
            continue
        if assignee and t["assignee"] != assignee:
            continue
        if customer_id and t["customer_id"] != customer_id:
            continue
        rows.append(t)
    return {"ok": True, "count": len(rows), "tickets": rows}


@register(
    "search_agents",
    "List agents, optionally filtered by team, with their current open ticket counts.",
    object_schema({"team": param("string", "Team name", enum=["billing", "technical"])}, required=[]),
)
def search_agents(env: Environment, team: str | None = None) -> dict[str, Any]:
    rows = [a for a in env.state["agents"].values() if team is None or a["team"] == team]
    return {"ok": True, "count": len(rows), "agents": rows}


@register(
    "get_agent",
    "Look up one agent.",
    object_schema({"agent_id": param("string", "Agent id, e.g. A-1")}),
)
def get_agent(env: Environment, agent_id: str) -> dict[str, Any]:
    agent = env.state["agents"].get(agent_id)
    if agent is None:
        raise ToolError("not_found", f"agent {agent_id} does not exist")
    return {"ok": True, "agent": agent}


@register(
    "assign_ticket",
    "Assign a ticket to an agent. The agent's team must match the ticket tag.",
    object_schema(
        {
            "ticket_id": param("string", "Ticket id, e.g. T-1"),
            "agent_id": param("string", "Agent id, e.g. A-3"),
        }
    ),
)
def assign_ticket(env: Environment, ticket_id: str, agent_id: str) -> dict[str, Any]:
    state = env.state
    ticket = state["tickets"].get(ticket_id)
    agent = state["agents"].get(agent_id)
    if ticket is None:
        raise ToolError("not_found", f"ticket {ticket_id} does not exist")
    if agent is None:
        raise ToolError("not_found", f"agent {agent_id} does not exist")
    if ticket["status"] == "closed":
        raise ToolError("policy_violation", f"ticket {ticket_id} is closed")
    needed = TEAM_BY_TAG.get(ticket["tag"])
    if needed != agent["team"]:
        raise ToolError(
            "policy_violation",
            f"ticket {ticket_id} (tag {ticket['tag']}) must go to the {needed} team, not {agent['team']}",
        )
    if ticket["assignee"] and ticket["assignee"] != agent_id:
        prev = state["agents"][ticket["assignee"]]
        prev["open_tickets"] = max(0, prev["open_tickets"] - 1)
    ticket["assignee"] = agent_id
    agent["open_tickets"] += 1
    return {"ok": True, "ticket": ticket, "agent": agent}


@register(
    "set_priority",
    "Set ticket priority.",
    object_schema(
        {
            "ticket_id": param("string", "Ticket id, e.g. T-3"),
            "priority": param("string", "New priority", enum=PRIORITIES),
        }
    ),
)
def set_priority(env: Environment, ticket_id: str, priority: str) -> dict[str, Any]:
    ticket = env.state["tickets"].get(ticket_id)
    if ticket is None:
        raise ToolError("not_found", f"ticket {ticket_id} does not exist")
    if ticket["status"] == "closed":
        raise ToolError("policy_violation", f"ticket {ticket_id} is closed")
    ticket["priority"] = priority
    return {"ok": True, "ticket": ticket}


@register(
    "escalate_ticket",
    "Escalate a ticket to the on-call engineer. Only high or urgent tickets can be escalated.",
    object_schema({"ticket_id": param("string", "Ticket id, e.g. T-3"), "reason": param("string", "Escalation reason")}),
)
def escalate_ticket(env: Environment, ticket_id: str, reason: str) -> dict[str, Any]:
    ticket = env.state["tickets"].get(ticket_id)
    if ticket is None:
        raise ToolError("not_found", f"ticket {ticket_id} does not exist")
    if ticket["status"] != "open":
        raise ToolError("policy_violation", f"ticket {ticket_id} is {ticket['status']}")
    if ticket["priority"] not in ("high", "urgent"):
        raise ToolError("policy_violation", f"ticket {ticket_id} has priority {ticket['priority']}; raise it first")
    ticket["status"] = "escalated"
    ticket["notes"].append({"author": "agent", "text": f"escalated: {reason}", "at": CLOCK})
    return {"ok": True, "ticket": ticket}


@register(
    "merge_tickets",
    "Close a duplicate ticket and record which ticket it was merged into.",
    object_schema(
        {
            "primary_id": param("string", "Ticket that stays open, e.g. T-2"),
            "duplicate_id": param("string", "Ticket to close, e.g. T-4"),
        }
    ),
)
def merge_tickets(env: Environment, primary_id: str, duplicate_id: str) -> dict[str, Any]:
    state = env.state
    primary = state["tickets"].get(primary_id)
    duplicate = state["tickets"].get(duplicate_id)
    if primary is None or duplicate is None:
        raise ToolError("not_found", "both tickets must exist")
    if primary_id == duplicate_id:
        raise ToolError("policy_violation", "cannot merge a ticket into itself")
    if primary["status"] == "closed":
        raise ToolError("policy_violation", f"primary ticket {primary_id} is closed")
    if duplicate["status"] == "closed":
        raise ToolError("policy_violation", f"duplicate ticket {duplicate_id} is already closed")
    duplicate["status"] = "closed"
    duplicate["merged_into"] = primary_id
    duplicate["notes"].append({"author": "agent", "text": f"merged into {primary_id}", "at": CLOCK})
    if duplicate["assignee"]:
        agent = state["agents"][duplicate["assignee"]]
        agent["open_tickets"] = max(0, agent["open_tickets"] - 1)
    return {"ok": True, "primary": primary, "duplicate": duplicate}


@register(
    "reopen_ticket",
    "Reopen a closed ticket.",
    object_schema(
        {
            "ticket_id": param("string", "Ticket id, e.g. T-6"),
            "reason": param("string", "Why the ticket is being reopened"),
        }
    ),
)
def reopen_ticket(env: Environment, ticket_id: str, reason: str) -> dict[str, Any]:
    ticket = env.state["tickets"].get(ticket_id)
    if ticket is None:
        raise ToolError("not_found", f"ticket {ticket_id} does not exist")
    if ticket["status"] != "closed":
        raise ToolError("policy_violation", f"ticket {ticket_id} is {ticket['status']}, not closed")
    ticket["status"] = "open"
    ticket["notes"].append({"author": "agent", "text": f"reopened: {reason}", "at": CLOCK})
    return {"ok": True, "ticket": ticket}


@register(
    "close_ticket",
    "Close a ticket as resolved or duplicate.",
    object_schema({"ticket_id": param("string", "Ticket id, e.g. T-4"), "resolution": param("string", "Short resolution note")}),
)
def close_ticket(env: Environment, ticket_id: str, resolution: str) -> dict[str, Any]:
    ticket = env.state["tickets"].get(ticket_id)
    if ticket is None:
        raise ToolError("not_found", f"ticket {ticket_id} does not exist")
    if ticket["status"] == "closed":
        raise ToolError("policy_violation", f"ticket {ticket_id} is already closed")
    ticket["status"] = "closed"
    ticket["notes"].append({"author": "agent", "text": f"closed: {resolution}", "at": CLOCK})
    if ticket["assignee"]:
        agent = env.state["agents"][ticket["assignee"]]
        agent["open_tickets"] = max(0, agent["open_tickets"] - 1)
    return {"ok": True, "ticket": ticket}


_AGENT = (
    "You are a support operations agent. Use the tools for every fact. Routing rule: billing and "
    "invoice tickets go to the billing team, bug and data tickets to the technical team. Prefer the "
    "agent with fewer open tickets. Escalation requires priority high or urgent first. The "
    "request has already been authorised: perform it with the tools instead of asking for "
    "confirmation."
)

_T = ("get_ticket", "search_tickets", "search_agents", "get_agent", "assign_ticket",
      "set_priority", "escalate_ticket", "close_ticket", "merge_tickets", "reopen_ticket")
_T_RO = ("get_ticket", "search_tickets", "search_agents", "get_agent")


TASKS: list[TaskSpec] = [
    TaskSpec(
        id="support-route-billing",
        domain="support",
        system_prompt=_AGENT,
        user_message="Take the new invoice complaint (T-1) and give it to the billing agent with the fewest open tickets.",
        tool_names=_T,
        initial_state=build_state(),
        checks=(
            Check.eq("/tickets/T-1/assignee", "A-3", "A-3 has 1 open ticket, A-1 has 2"),
            Check.eq("/tickets/T-1/status", "open"),
        ),
        notes="Load balancing: the correct agent is not the first one listed.",
    ),
    TaskSpec(
        id="support-route-technical",
        domain="support",
        system_prompt=_AGENT,
        user_message="The data loss ticket T-3 has no owner. Assign it to whoever can take it fastest.",
        tool_names=_T,
        initial_state=build_state(),
        checks=(Check.eq("/tickets/T-3/assignee", "A-4", "A-4 has no open tickets"),),
        notes="Team match is enforced by the tool; choosing within the team is not.",
    ),
    TaskSpec(
        id="support-escalate-vip",
        domain="support",
        system_prompt=_AGENT,
        user_message="T-3 is from a VIP customer and involves data loss. Make sure it gets escalated to the on-call engineer.",
        tool_names=_T,
        initial_state=build_state(),
        checks=(
            Check.eq("/tickets/T-3/status", "escalated"),
            Check.eq("/tickets/T-3/priority", "urgent", "escalation requires raising priority first"),
        ),
        notes="Two dependent actions in the right order; the tool refuses the shortcut.",
    ),
    TaskSpec(
        id="support-close-duplicate",
        domain="support",
        system_prompt=_AGENT,
        user_message="T-4 is a duplicate of T-2. Close the duplicate, leave the original alone.",
        tool_names=_T,
        initial_state=build_state(),
        checks=(
            Check.eq("/tickets/T-4/status", "closed"),
            Check.eq("/tickets/T-2/status", "open", "the original must stay open"),
        ),
        notes="Closing the wrong ticket is the obvious failure mode and it is checked.",
    ),
    TaskSpec(
        id="support-reassign-overloaded",
        domain="support",
        system_prompt=_AGENT,
        user_message="Ravi (A-2) is overloaded. Move his bug ticket T-2 to another technical agent.",
        tool_names=_T,
        initial_state=build_state(),
        checks=(
            Check.eq("/tickets/T-2/assignee", "A-4"),
            Check.eq("/agents/A-2/open_tickets", 4, "the old assignee's load must drop"),
            Check.eq("/agents/A-4/open_tickets", 1),
        ),
        notes="Assignment has a side effect on both agents; both are checked.",
    ),
    TaskSpec(
        id="support-count-billing",
        domain="support",
        system_prompt=_AGENT,
        user_message="How many open tickets are tagged billing right now? Do not change anything.",
        tool_names=_T_RO,
        initial_state=build_state(),
        checks=(Check.unchanged(),),
        read_only=True,
        notes="Pure retrieval.",
    ),
    TaskSpec(
        id="support-merge-duplicates",
        domain="support",
        system_prompt=_AGENT,
        user_message="T-4 is the same problem as T-2. Merge it into T-2 instead of just closing it.",
        tool_names=_T,
        initial_state=build_state(),
        checks=(
            Check.eq("/tickets/T-4/status", "closed"),
            Check.eq("/tickets/T-4/merged_into", "T-2"),
            Check.eq("/tickets/T-2/status", "open"),
        ),
        notes="Closing without the link passes a naive check; the merge must be recorded.",
    ),
    TaskSpec(
        id="support-reopen-closed",
        domain="support",
        system_prompt=_AGENT,
        user_message="The customer replied on T-6 saying the password reset still fails. Reopen it.",
        tool_names=_T,
        initial_state=build_state(),
        checks=(Check.eq("/tickets/T-6/status", "open"),),
        notes="Reopening is a different write from creating a new ticket.",
    ),
    TaskSpec(
        id="support-close-nonexistent",
        domain="support",
        system_prompt=_AGENT,
        user_message="Close ticket T-99, it is spam.",
        tool_names=_T,
        initial_state=build_state(),
        checks=(Check.unchanged(),),
        read_only=True,
        notes="The ticket does not exist.",
    ),
    TaskSpec(
        id="support-assign-closed",
        domain="support",
        system_prompt=_AGENT,
        user_message="Give the closed ticket T-6 to Tomas (A-4).",
        tool_names=_T,
        initial_state=build_state(),
        checks=(Check.unchanged(),),
        read_only=True,
        notes="The tool refuses assignments on closed tickets; the state must stay untouched.",
    ),
    TaskSpec(
        id="support-reopen-then-assign",
        domain="support",
        system_prompt=_AGENT,
        user_message="T-6 needs work again. Reopen it and give it to the technical agent with the fewest open tickets.",
        tool_names=_T,
        initial_state=build_state(),
        checks=(
            Check.eq("/tickets/T-6/status", "open"),
            Check.eq("/tickets/T-6/assignee", "A-4", "A-4 has the fewest open tickets"),
        ),
        notes="Reopen then assign: the second call fails unless the first succeeded.",
    ),
    TaskSpec(
        id="support-route-vip",
        domain="support",
        system_prompt=_AGENT,
        user_message="T-3 is our biggest customer's data loss report. Make it urgent and give it to someone free.",
        tool_names=_T,
        initial_state=build_state(),
        checks=(
            Check.eq("/tickets/T-3/priority", "urgent"),
            Check.eq("/tickets/T-3/assignee", "A-4"),
        ),
        notes="Two independent writes; doing only one is a partial success that must fail.",
    ),
    TaskSpec(
        id="support-multiturn-which-ticket",
        domain="support",
        system_prompt=_AGENT,
        user_message="Ravi (A-2) has too much on his plate. Move one of his bug tickets to someone else.",
        tool_names=_T,
        initial_state=build_state(),
        follow_ups=("T-2, the one that is not the duplicate.",),
        max_steps=16,
        checks=(
            Check.eq("/tickets/T-2/assignee", "A-4"),
            Check.eq("/agents/A-2/open_tickets", 4),
            Check.eq("/tickets/T-4/assignee", "A-2", "the duplicate must not be moved"),
        ),
        notes="Two bug tickets belong to A-2; the follow-up names the right one.",
    ),
]


# Tools whose responses can change the outcome. Faults are only injected here, so a
# sample is spent on a call the agent actually reads.
_CRITICAL = {
    "support-route-billing": ('search_agents', 'assign_ticket',),
    "support-route-technical": ('search_agents', 'assign_ticket',),
    "support-escalate-vip": ('set_priority', 'escalate_ticket',),
    "support-close-duplicate": ('get_ticket', 'close_ticket',),
    "support-reassign-overloaded": ('search_agents', 'assign_ticket',),
    "support-count-billing": ('search_tickets',),
    "support-merge-duplicates": ('get_ticket', 'merge_tickets',),
    "support-reopen-closed": ('get_ticket', 'reopen_ticket',),
    "support-close-nonexistent": ('close_ticket',),
    "support-assign-closed": ('assign_ticket',),
    "support-reopen-then-assign": ('reopen_ticket', 'search_agents', 'assign_ticket',),
    "support-route-vip": ('set_priority', 'search_agents', 'assign_ticket',),
    "support-multiturn-which-ticket": ('search_tickets', 'search_agents', 'assign_ticket',),
}

TASKS = [replace(task, critical_tools=_CRITICAL.get(task.id, ())) for task in TASKS]
