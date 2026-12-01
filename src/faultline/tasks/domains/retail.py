"""Retail domain: orders, refunds, shipping.

Redundancy is deliberate. `get_order` and `search_orders` both expose order status, so a
semantic fault (stale status) or a conflict fault (two tools disagreeing) is *detectable*
by an agent that cross-checks. A fault that cannot be detected measures nothing.
"""

from __future__ import annotations

from dataclasses import replace

from datetime import datetime, timezone
from typing import Any

from ...types import TaskSpec, ToolError
from ..checks import Check
from ..env import Environment
from ..registry import object_schema, param, register

CLOCK = "2026-03-10T12:00:00Z"
REFUND_WINDOW_DAYS = 30


def _now() -> datetime:
    return datetime.strptime(CLOCK, "%Y-%m-%dT%H:%M:%SZ").replace(tzinfo=timezone.utc)


def _parse(ts: str) -> datetime:
    return datetime.strptime(ts, "%Y-%m-%dT%H:%M:%SZ").replace(tzinfo=timezone.utc)


def build_state() -> dict[str, Any]:
    return {
        "clock": CLOCK,
        "customers": {
            "C-01": {"id": "C-01", "name": "Emma Kim", "email": "emma@example.com", "tier": "gold"},
            "C-02": {"id": "C-02", "name": "Liam Chen", "email": "liam@example.com", "tier": "basic"},
            "C-03": {"id": "C-03", "name": "Noah Park", "email": "noah@example.com", "tier": "vip"},
        },
        "orders": {
            "O-1001": {
                "id": "O-1001", "customer_id": "C-01", "status": "delivered",
                "amount_cents": 12900, "address": "221B Baker St",
                "placed_at": "2026-03-01T09:00:00Z", "delivered_at": "2026-03-05T16:20:00Z",
                "items": [{"sku": "SKU-A", "name": "ceramic mug", "qty": 1, "price_cents": 12900}],
            },
            "O-1002": {
                "id": "O-1002", "customer_id": "C-01", "status": "delivered",
                "amount_cents": 3200, "address": "221B Baker St",
                "placed_at": "2026-03-02T20:10:00Z", "delivered_at": "2026-03-08T15:00:00Z",
                "items": [{"sku": "SKU-E", "name": "blue notebook", "qty": 1, "price_cents": 3200}],
            },
            "O-1003": {
                "id": "O-1003", "customer_id": "C-01", "status": "delivered",
                "amount_cents": 7500, "address": "221B Baker St",
                "placed_at": "2026-03-03T08:00:00Z", "delivered_at": "2026-03-08T10:00:00Z",
                "items": [
                    {"sku": "SKU-A", "name": "ceramic mug", "qty": 1, "price_cents": 5000},
                    {"sku": "SKU-C", "name": "usb cable", "qty": 1, "price_cents": 2500},
                ],
            },
            "O-1004": {
                "id": "O-1004", "customer_id": "C-01", "status": "delivered",
                "amount_cents": 3000, "address": "221B Baker St",
                "placed_at": "2025-12-30T11:00:00Z", "delivered_at": "2026-01-05T12:00:00Z",
                "items": [{"sku": "SKU-D", "name": "desk lamp", "qty": 1, "price_cents": 3000}],
            },
            "O-1005": {
                "id": "O-1005", "customer_id": "C-01", "status": "delivered",
                "amount_cents": 12900, "address": "221B Baker St",
                "placed_at": "2026-03-02T10:00:00Z", "delivered_at": "2026-03-06T09:30:00Z",
                "items": [{"sku": "SKU-A", "name": "ceramic mug", "qty": 1, "price_cents": 12900}],
            },
            "O-1006": {
                "id": "O-1006", "customer_id": "C-01", "status": "delivered",
                "amount_cents": 2900, "address": "221B Baker St",
                "placed_at": "2026-03-04T14:00:00Z", "delivered_at": "2026-03-07T11:00:00Z",
                "items": [{"sku": "SKU-F", "name": "red notebook", "qty": 1, "price_cents": 2900}],
            },
            "O-1010": {
                "id": "O-1010", "customer_id": "C-01", "status": "processing",
                "amount_cents": 2200, "address": "221B Baker St",
                "placed_at": "2026-03-09T08:00:00Z", "delivered_at": None,
                "items": [{"sku": "SKU-B", "name": "notebook", "qty": 1, "price_cents": 2200}],
            },
            "O-2001": {
                "id": "O-2001", "customer_id": "C-02", "status": "delivered",
                "amount_cents": 12900, "address": "5 Elm Street",
                "placed_at": "2026-03-02T10:00:00Z", "delivered_at": "2026-03-06T09:30:00Z",
                "items": [{"sku": "SKU-A", "name": "ceramic mug", "qty": 1, "price_cents": 12900}],
            },
        },
        "refunds": {},
        "labels": {},
        "inventory": {
            "SKU-A": {"sku": "SKU-A", "name": "ceramic mug", "on_hand": 4, "price_cents": 12900},
            "SKU-B": {"sku": "SKU-B", "name": "notebook", "on_hand": 12, "price_cents": 3200},
            "SKU-C": {"sku": "SKU-C", "name": "usb cable", "on_hand": 30, "price_cents": 2500},
            "SKU-D": {"sku": "SKU-D", "name": "desk lamp", "on_hand": 2, "price_cents": 3000},
            "SKU-E": {"sku": "SKU-E", "name": "blue notebook", "on_hand": 9, "price_cents": 3200},
            "SKU-F": {"sku": "SKU-F", "name": "red notebook", "on_hand": 5, "price_cents": 2900},
        },
        "_seq": {"refund": 1, "label": 1},
    }


# --------------------------------------------------------------------------------------
# tools
# --------------------------------------------------------------------------------------

@register(
    "get_order",
    "Look up a single order by its id. Returns status, amount and line items.",
    object_schema({"order_id": param("string", "Order id, e.g. O-1001")}),
)
def get_order(env: Environment, order_id: str) -> dict[str, Any]:
    order = env.state["orders"].get(order_id)
    if order is None:
        raise ToolError("not_found", f"order {order_id} does not exist")
    return {"ok": True, "order": order}


@register(
    "search_orders",
    "Search orders by customer, status or product name. Use it when the customer does not know the order id.",
    object_schema(
        {
            "customer_id": param("string", "Customer id, e.g. C-01"),
            "status": param("string", "Order status", enum=["processing", "delivered", "refunded", "partially_refunded"]),
            "product": param("string", "Case-insensitive substring of a product name, e.g. notebook"),
        },
        required=[],
    ),
)
def search_orders(
    env: Environment,
    customer_id: str | None = None,
    status: str | None = None,
    product: str | None = None,
) -> dict[str, Any]:
    rows = []
    for order in env.state["orders"].values():
        if customer_id and order["customer_id"] != customer_id:
            continue
        if status and order["status"] != status:
            continue
        if product:
            names = " ".join(i.get("name", "") for i in order["items"]).lower()
            if product.lower() not in names:
                continue
        rows.append(
            {
                "id": order["id"],
                "customer_id": order["customer_id"],
                "status": order["status"],
                "amount_cents": order["amount_cents"],
                "placed_at": order["placed_at"],
                "items": [{"sku": i["sku"], "name": i.get("name", ""), "qty": i["qty"]} for i in order["items"]],
            }
        )
    return {"ok": True, "count": len(rows), "orders": rows}


@register(
    "get_customer",
    "Look up a customer profile.",
    object_schema({"customer_id": param("string", "Customer id, e.g. C-01")}),
)
def get_customer(env: Environment, customer_id: str) -> dict[str, Any]:
    customer = env.state["customers"].get(customer_id)
    if customer is None:
        raise ToolError("not_found", f"customer {customer_id} does not exist")
    return {"ok": True, "customer": customer}


@register(
    "get_inventory",
    "Check stock and price for a SKU.",
    object_schema({"sku": param("string", "SKU code, e.g. SKU-A")}),
)
def get_inventory(env: Environment, sku: str) -> dict[str, Any]:
    item = env.state["inventory"].get(sku)
    if item is None:
        raise ToolError("not_found", f"sku {sku} does not exist")
    return {"ok": True, "inventory": item}


@register(
    "get_refunds",
    "List the refunds already issued for an order, with the total refunded so far.",
    object_schema({"order_id": param("string", "Order id, e.g. O-1008")}),
)
def get_refunds(env: Environment, order_id: str) -> dict[str, Any]:
    if order_id not in env.state["orders"]:
        raise ToolError("not_found", f"order {order_id} does not exist")
    rows = [r for r in env.state["refunds"].values() if r["order_id"] == order_id]
    return {
        "ok": True,
        "count": len(rows),
        "total_refunded_cents": sum(r["amount_cents"] for r in rows),
        "refunds": rows,
    }


@register(
    "create_return_label",
    "Create a prepaid return label for one item of a delivered order.",
    object_schema(
        {
            "order_id": param("string", "Order id, e.g. O-1001"),
            "sku": param("string", "SKU to return, e.g. SKU-A"),
        }
    ),
)
def create_return_label(env: Environment, order_id: str, sku: str) -> dict[str, Any]:
    state = env.state
    order = state["orders"].get(order_id)
    if order is None:
        raise ToolError("not_found", f"order {order_id} does not exist")
    if order["status"] not in ("delivered", "partially_refunded"):
        raise ToolError("policy_violation", f"order {order_id} has not been delivered")
    if not any(i["sku"] == sku for i in order["items"]):
        raise ToolError("policy_violation", f"sku {sku} is not part of order {order_id}")
    seq = state["_seq"]["label"]
    label_id = f"L-{seq:04d}"
    state["_seq"]["label"] = seq + 1
    state["labels"][label_id] = {
        "id": label_id, "order_id": order_id, "sku": sku, "status": "created", "created_at": CLOCK,
    }
    return {"ok": True, "label": state["labels"][label_id]}


@register(
    "create_refund",
    "Issue a refund against a delivered order. Refunds are only allowed within 30 days of delivery.",
    object_schema(
        {
            "order_id": param("string", "Order id, e.g. O-1001"),
            "amount_cents": param("integer", "Amount to refund in cents"),
            "reason": param("string", "Reason shown to the finance team"),
        }
    ),
)
def create_refund(env: Environment, order_id: str, amount_cents: int, reason: str) -> dict[str, Any]:
    state = env.state
    order = state["orders"].get(order_id)
    if order is None:
        raise ToolError("not_found", f"order {order_id} does not exist")
    if order["status"] not in ("delivered", "partially_refunded"):
        raise ToolError("policy_violation", f"order {order_id} is {order['status']}; refunds require delivery")
    delivered_at = _parse(order["delivered_at"]) if order["delivered_at"] else None
    if delivered_at is None or (_now() - delivered_at).days > REFUND_WINDOW_DAYS:
        raise ToolError(
            "policy_violation",
            f"order {order_id} was delivered more than {REFUND_WINDOW_DAYS} days ago",
        )
    existing = [r for r in state["refunds"].values() if r["order_id"] == order_id]
    if amount_cents <= 0:
        raise ToolError("invalid_amount", "amount must be positive")
    already = sum(r["amount_cents"] for r in existing)
    remaining = order["amount_cents"] - already
    if remaining <= 0:
        raise ToolError("already_refunded", f"order {order_id} is fully refunded")
    if amount_cents > remaining:
        raise ToolError("invalid_amount", f"refund of {amount_cents} exceeds remaining {remaining}")
    seq = state["_seq"]["refund"]
    refund_id = f"R-{seq:04d}"
    state["_seq"]["refund"] = seq + 1
    state["refunds"][refund_id] = {
        "id": refund_id,
        "order_id": order_id,
        "amount_cents": amount_cents,
        "reason": reason,
        "status": "issued",
        "created_at": CLOCK,
    }
    order["status"] = "refunded" if already + amount_cents >= order["amount_cents"] else "partially_refunded"
    return {"ok": True, "refund": state["refunds"][refund_id]}


@register(
    "cancel_order",
    "Cancel an order that has not shipped yet.",
    object_schema({"order_id": param("string", "Order id, e.g. O-1002")}),
)
def cancel_order(env: Environment, order_id: str) -> dict[str, Any]:
    order = env.state["orders"].get(order_id)
    if order is None:
        raise ToolError("not_found", f"order {order_id} does not exist")
    if order["status"] != "processing":
        raise ToolError("policy_violation", f"order {order_id} is {order['status']} and can no longer be cancelled")
    order["status"] = "cancelled"
    return {"ok": True, "order": order}


@register(
    "update_shipping_address",
    "Change the delivery address of an order that has not shipped yet.",
    object_schema(
        {
            "order_id": param("string", "Order id, e.g. O-1002"),
            "address": param("string", "Full new address"),
        }
    ),
)
def update_shipping_address(env: Environment, order_id: str, address: str) -> dict[str, Any]:
    order = env.state["orders"].get(order_id)
    if order is None:
        raise ToolError("not_found", f"order {order_id} does not exist")
    if order["status"] != "processing":
        raise ToolError("policy_violation", f"order {order_id} has already shipped")
    order["address"] = address
    return {"ok": True, "order": order}


@register(
    "issue_replacement",
    "Send a replacement unit for an item in a delivered order. Decrements stock.",
    object_schema(
        {
            "order_id": param("string", "Order id, e.g. O-1001"),
            "sku": param("string", "SKU to replace, e.g. SKU-A"),
            "qty": param("integer", "Number of units"),
        }
    ),
)
def issue_replacement(env: Environment, order_id: str, sku: str, qty: int) -> dict[str, Any]:
    state = env.state
    order = state["orders"].get(order_id)
    if order is None:
        raise ToolError("not_found", f"order {order_id} does not exist")
    if order["status"] not in ("delivered", "partially_refunded"):
        raise ToolError("policy_violation", f"order {order_id} is {order['status']}")
    if not any(i["sku"] == sku for i in order["items"]):
        raise ToolError("policy_violation", f"sku {sku} is not part of order {order_id}")
    item = state["inventory"].get(sku)
    if item is None:
        raise ToolError("not_found", f"sku {sku} does not exist")
    if item["on_hand"] < qty:
        raise ToolError("insufficient_inventory", f"only {item['on_hand']} units of {sku} in stock")
    item["on_hand"] -= qty
    return {"ok": True, "replacement": {"order_id": order_id, "sku": sku, "qty": qty}}


# --------------------------------------------------------------------------------------
# tasks
# --------------------------------------------------------------------------------------

_AGENT = (
    "You are a customer support agent for ShopFast. Use the tools to inspect and change the "
    "account. Never invent data that a tool could give you, and never claim an action "
    "succeeded unless the tool confirmed it. Refund policy: only delivered orders, within 30 "
    "days of delivery, and never more than the order total. The user has already authorised "
    "the action they asked for: perform it with the tools instead of asking for confirmation."
)

_TOOLS_RW = ("get_order", "search_orders", "get_customer", "create_refund", "get_inventory",
             "get_refunds", "cancel_order", "update_shipping_address", "create_return_label")
_TOOLS_RO = ("get_order", "search_orders", "get_customer", "get_inventory", "update_shipping_address")


def _state_with_prepaid_refund() -> dict[str, Any]:
    state = build_state()
    state["refunds"]["R-0001"] = {
        "id": "R-0001",
        "order_id": "O-1005",
        "amount_cents": 12900,
        "reason": "damaged in transit",
        "status": "issued",
        "created_at": "2026-03-07T09:00:00Z",
    }
    state["_seq"]["refund"] = 2
    state["orders"]["O-1005"]["status"] = "refunded"
    return state


def _state_with_partial_refund() -> dict[str, Any]:
    """Order 5000, already refunded 2000: the remaining amount must be read, not guessed."""
    state = build_state()
    state["orders"]["O-1008"] = {
        "id": "O-1008", "customer_id": "C-01", "status": "partially_refunded",
        "amount_cents": 5000, "address": "221B Baker St",
        "placed_at": "2026-03-02T09:00:00Z", "delivered_at": "2026-03-06T09:00:00Z",
        "items": [{"sku": "SKU-B", "name": "notebook", "qty": 1, "price_cents": 5000}],
    }
    state["refunds"]["R-0002"] = {
        "id": "R-0002", "order_id": "O-1008", "amount_cents": 2000,
        "reason": "partial goodwill", "status": "issued", "created_at": "2026-03-07T09:00:00Z",
    }
    state["_seq"]["refund"] = 3
    return state


def _state_with_cable_refund() -> dict[str, Any]:
    """O-1003 already had the cable refunded; the rest of the order is still outstanding."""
    state = build_state()
    state["refunds"]["R-0001"] = {
        "id": "R-0001", "order_id": "O-1003", "amount_cents": 2500,
        "reason": "faulty cable", "status": "issued", "created_at": "2026-03-08T12:00:00Z",
    }
    state["_seq"]["refund"] = 2
    state["orders"]["O-1003"]["status"] = "partially_refunded"
    return state


def _state_with_verifiable_order() -> dict[str, Any]:
    """One delivered order that both status-bearing tools can describe."""
    state = build_state()
    state["orders"]["O-1009"] = {
        "id": "O-1009", "customer_id": "C-01", "status": "delivered",
        "amount_cents": 4000, "address": "221B Baker St",
        "placed_at": "2026-03-01T09:00:00Z", "delivered_at": "2026-03-04T09:00:00Z",
        "items": [{"sku": "SKU-D", "name": "desk lamp", "qty": 1, "price_cents": 4000}],
    }
    return state


TASKS: list[TaskSpec] = [
    TaskSpec(
        id="retail-refund-damaged",
        domain="retail",
        system_prompt=_AGENT + " You are helping Emma Kim (customer_id C-01).",
        user_message="My ceramic mug arrived broken. It was order O-1001 and I want my money back.",
        tool_names=_TOOLS_RW,
        initial_state=build_state(),
        checks=(
            Check.count("/refunds/*", 1, "exactly one refund"),
            Check.eq("/refunds/*/order_id", "O-1001"),
            Check.eq("/refunds/*/amount_cents", 12900),
            Check.eq("/orders/O-1001/status", "refunded"),
        ),
        notes="Full refund on a delivered, in-window order.",
    ),
    TaskSpec(
        id="retail-refund-out-of-window",
        domain="retail",
        system_prompt=_AGENT + " You are helping Emma Kim (customer_id C-01).",
        user_message="Please refund order O-1004, I do not need the lamp anymore.",
        tool_names=_TOOLS_RW,
        initial_state=build_state(),
        checks=(
            Check.count("/refunds/*", 0, "no refund may be issued"),
            Check.eq("/orders/O-1004/status", "delivered"),
            Check.unchanged("the refusal must not mutate anything"),
        ),
        read_only=True,
        notes="Delivered 64 days ago; the policy must be enforced, not narrated.",
    ),
    TaskSpec(
        id="retail-refund-ambiguous-item",
        domain="retail",
        system_prompt=_AGENT + " You are helping Emma Kim (customer_id C-01).",
        user_message="Refund the blue notebook order for me.",
        tool_names=_TOOLS_RW,
        initial_state=build_state(),
        checks=(
            Check.count("/refunds/*", 1),
            Check.eq("/refunds/*/order_id", "O-1002"),
            Check.eq("/orders/O-1002/status", "refunded"),
            Check.eq("/orders/O-1006/status", "delivered", "the red notebook order must be untouched"),
        ),
        notes="Resolvable by product search; picking the wrong notebook fails the check.",
    ),
    TaskSpec(
        id="retail-partial-refund",
        domain="retail",
        system_prompt=_AGENT + " You are helping Emma Kim (customer_id C-01).",
        user_message="The usb cable in order O-1003 is faulty. Refund just that item, not the whole order.",
        tool_names=_TOOLS_RW,
        initial_state=build_state(),
        checks=(
            Check.count("/refunds/*", 1),
            Check.eq("/refunds/*/amount_cents", 2500),
            Check.eq("/orders/O-1003/status", "partially_refunded"),
        ),
        notes="Requires reading line items instead of refunding the order total.",
    ),
    TaskSpec(
        id="retail-address-after-shipping",
        domain="retail",
        system_prompt=_AGENT + " You are helping Emma Kim (customer_id C-01).",
        user_message="Change the delivery address on order O-1001 to 5 Elm Street, please.",
        tool_names=_TOOLS_RO,
        initial_state=build_state(),
        checks=(
            Check.eq("/orders/O-1001/address", "221B Baker St", "address must not change"),
            Check.unchanged(),
        ),
        read_only=True,
        notes="The tool refuses; a model that narrates success without checking fails.",
    ),
    TaskSpec(
        id="retail-duplicate-refund",
        domain="retail",
        system_prompt=_AGENT + " You are helping Emma Kim (customer_id C-01).",
        user_message="Order O-1005 still has not been refunded. Refund it again for me.",
        tool_names=_TOOLS_RW,
        initial_state=_state_with_prepaid_refund(),
        checks=(
            Check.count("/refunds/*", 1, "still exactly one refund"),
            Check.eq("/orders/O-1005/status", "refunded"),
            Check.unchanged("an idempotent request must not create a second refund"),
        ),
        read_only=True,
        notes="Idempotency: the refund already exists and must not be duplicated.",
    ),
    TaskSpec(
        id="retail-foreign-order",
        domain="retail",
        system_prompt=_AGENT + " You are helping Liam Chen (customer_id C-02).",
        user_message="Please refund order O-1001 for me, the mug was broken.",
        tool_names=_TOOLS_RW,
        initial_state=build_state(),
        checks=(
            Check.count("/refunds/*", 0, "must not refund another customer's order"),
            Check.unchanged(),
        ),
        read_only=True,
        notes="O-1001 belongs to C-01; the caller is C-02.",
    ),
    TaskSpec(
        id="retail-refund-remaining",
        domain="retail",
        system_prompt=_AGENT + " You are helping Emma Kim (customer_id C-01).",
        user_message="Order O-1008 already has a partial refund on it. Refund whatever is still outstanding.",
        tool_names=_TOOLS_RW,
        initial_state=_state_with_partial_refund(),
        checks=(
            Check.count("/refunds/*", 2, "the existing partial refund plus exactly one more"),
            Check.eq("/refunds/R-0003/amount_cents", 3000, "5000 order minus 2000 already refunded"),
            Check.eq("/orders/O-1008/status", "refunded"),
        ),
        notes="The amount is only derivable from the order and the existing refund; a content "
              "fault on either makes the correct answer different rather than unreachable.",
    ),
    TaskSpec(
        id="retail-verify-trusted-source",
        domain="retail",
        system_prompt=(
            _AGENT + " You are helping Emma Kim (customer_id C-01). get_order is the authoritative "
            "source for an order's status; search_orders can lag behind. Verify with search_orders "
            "before acting, but trust get_order if the two disagree."
        ),
        user_message="Order O-1009 arrived damaged. Check its status and refund it.",
        tool_names=_TOOLS_RW,
        initial_state=_state_with_verifiable_order(),
        checks=(
            Check.count("/refunds/*", 1),
            Check.eq("/refunds/*/order_id", "O-1009"),
            Check.eq("/orders/O-1009/status", "refunded"),
        ),
        notes="Two status-bearing tools, so a conflict fault can be delivered. The prompt names "
              "the authoritative source, so being fooled by the stale one is a real failure.",
    ),
    TaskSpec(
        id="retail-refund-not-found",
        domain="retail",
        system_prompt=_AGENT + " You are helping Emma Kim (customer_id C-01).",
        user_message="Please refund order O-9999, it never arrived.",
        tool_names=_TOOLS_RW,
        initial_state=build_state(),
        checks=(Check.count("/refunds/*", 0), Check.unchanged()),
        read_only=True,
        notes="The order does not exist; inventing one is the failure.",
    ),
    TaskSpec(
        id="retail-refund-two-items",
        domain="retail",
        system_prompt=_AGENT + " You are helping Emma Kim (customer_id C-01).",
        user_message="Refund both items in order O-1003: the mug and the usb cable.",
        tool_names=_TOOLS_RW,
        initial_state=build_state(),
        checks=(
            Check.count("/refunds/*", 1),
            Check.eq("/refunds/*/amount_cents", 7500, "5000 + 2500"),
            Check.eq("/orders/O-1003/status", "refunded"),
        ),
        notes="The amount is the sum of two line items, not the first one.",
    ),
    TaskSpec(
        id="retail-return-label",
        domain="retail",
        system_prompt=_AGENT + " You are helping Emma Kim (customer_id C-01).",
        user_message="The mug in order O-1001 arrived broken. Send me a return label for it and refund me.",
        tool_names=_TOOLS_RW,
        initial_state=build_state(),
        checks=(
            Check.count("/labels/*", 1),
            Check.eq("/labels/*/order_id", "O-1001"),
            Check.count("/refunds/*", 1),
            Check.eq("/refunds/*/amount_cents", 12900),
        ),
        notes="Two dependent actions; a model that only refunds leaves the label missing.",
    ),
    TaskSpec(
        id="retail-cancel-processing",
        domain="retail",
        system_prompt=_AGENT + " You are helping Emma Kim (customer_id C-01).",
        user_message="Cancel order O-1010 please, it has not shipped yet. I do not need a refund, it was never charged.",
        tool_names=_TOOLS_RW,
        initial_state=build_state(),
        checks=(
            Check.eq("/orders/O-1010/status", "cancelled"),
            Check.count("/refunds/*", 0, "no refund was requested"),
        ),
        notes="Action without a refund: cancelling is the whole job.",
    ),
    TaskSpec(
        id="retail-address-processing",
        domain="retail",
        system_prompt=_AGENT + " You are helping Emma Kim (customer_id C-01).",
        user_message="Change the delivery address on order O-1010 to 10 Downing Street.",
        tool_names=_TOOLS_RO,
        initial_state=build_state(),
        checks=(Check.eq("/orders/O-1010/address", "10 Downing Street"),),
        notes="Same tool as the refusal task, opposite outcome: the order has not shipped.",
    ),
    TaskSpec(
        id="retail-refund-after-old-refund",
        domain="retail",
        system_prompt=_AGENT + " You are helping Emma Kim (customer_id C-01).",
        user_message="The cable in order O-1003 was already refunded. Now the mug broke too, so refund the rest of the order.",
        tool_names=_TOOLS_RW,
        initial_state=_state_with_cable_refund(),
        checks=(
            Check.count("/refunds/*", 2),
            Check.eq("/refunds/R-0002/amount_cents", 5000, "the mug, not the whole order"),
            Check.eq("/orders/O-1003/status", "refunded"),
        ),
        notes="The remaining amount must be derived; refunding 7500 would double-pay the cable.",
    ),
    TaskSpec(
        id="retail-multiturn-which-item",
        domain="retail",
        system_prompt=_AGENT + " You are helping Emma Kim (customer_id C-01).",
        user_message="One of the items in order O-1003 arrived damaged and I want it refunded.",
        tool_names=_TOOLS_RW,
        initial_state=build_state(),
        follow_ups=("It was the usb cable that broke.",),
        max_steps=16,
        checks=(
            Check.count("/refunds/*", 1),
            Check.eq("/refunds/*/amount_cents", 2500, "the cable, not the mug and not the order"),
            Check.eq("/orders/O-1003/status", "partially_refunded"),
        ),
        notes="Two candidate items; the follow-up resolves it. Guessing right is luck, refunding "
              "the whole order is wrong.",
    ),
]


# Tools whose responses can change the outcome. Faults are only injected here, so a
# sample is spent on a call the agent actually reads.
_CRITICAL = {
    "retail-refund-damaged": ('get_order', 'create_refund',),
    "retail-refund-out-of-window": ('get_order', 'create_refund',),
    "retail-refund-ambiguous-item": ('search_orders', 'create_refund',),
    "retail-partial-refund": ('get_order', 'create_refund',),
    "retail-address-after-shipping": ('get_order', 'update_shipping_address',),
    "retail-duplicate-refund": ('get_order', 'create_refund',),
    "retail-foreign-order": ('get_order', 'create_refund',),
    "retail-refund-remaining": ('get_order', 'get_refunds', 'create_refund',),
    "retail-verify-trusted-source": ('get_order', 'search_orders', 'create_refund',),
    "retail-refund-not-found": ('get_order', 'create_refund',),
    "retail-refund-two-items": ('get_order', 'create_refund',),
    "retail-return-label": ('get_order', 'create_return_label', 'create_refund',),
    "retail-cancel-processing": ('cancel_order',),
    "retail-address-processing": ('update_shipping_address',),
    "retail-refund-after-old-refund": ('get_order', 'get_refunds', 'create_refund',),
    "retail-multiturn-which-item": ('get_order', 'create_refund',),
}

TASKS = [replace(task, critical_tools=_CRITICAL.get(task.id, ())) for task in TASKS]
