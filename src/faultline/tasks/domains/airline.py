"""Airline domain: bookings, fares, cancellation and refund rules.

The point of this domain is that the *policy* lives in a tool (`get_fare_rules`) and the
*state* lives elsewhere (`get_booking`). A stale or contradictory answer from either one
turns a mechanical task into a judgement call, which is exactly what we want to measure.
"""

from __future__ import annotations

from dataclasses import replace

from typing import Any

from ...types import TaskSpec, ToolError
from ..checks import Check
from ..env import Environment
from ..registry import object_schema, param, register

CLOCK = "2026-03-10T12:00:00Z"

FARE_RULES = {
    "flex": {"fare_class": "flex", "refundable": True, "change_fee_cents": 0, "cancel_fee_cents": 0, "baggage_kg": 46},
    "standard": {"fare_class": "standard", "refundable": True, "change_fee_cents": 3000, "cancel_fee_cents": 5000, "baggage_kg": 30},
    "basic": {"fare_class": "basic", "refundable": False, "change_fee_cents": 7500, "cancel_fee_cents": None, "baggage_kg": 23},
}


def build_state() -> dict[str, Any]:
    return {
        "clock": CLOCK,
        "passengers": {
            "P-01": {"id": "P-01", "name": "Emma Kim", "email": "emma@example.com"},
            "P-02": {"id": "P-02", "name": "Liam Chen", "email": "liam@example.com"},
        },
        "flights": {
            "FL-100": {"flight_no": "FL-100", "origin": "SFO", "destination": "JFK",
                       "depart_at": "2026-04-01T08:30:00Z", "arrive_at": "2026-04-01T17:00:00Z", "price_cents": 32000},
            "FL-200": {"flight_no": "FL-200", "origin": "SFO", "destination": "LAX",
                       "depart_at": "2026-03-15T07:00:00Z", "arrive_at": "2026-03-15T08:25:00Z", "price_cents": 9000},
            "FL-300": {"flight_no": "FL-300", "origin": "JFK", "destination": "SFO",
                       "depart_at": "2026-04-08T19:00:00Z", "arrive_at": "2026-04-09T00:10:00Z", "price_cents": 34000},
            "FL-400": {"flight_no": "FL-400", "origin": "SFO", "destination": "SEA",
                       "depart_at": "2026-03-20T12:00:00Z", "arrive_at": "2026-03-20T14:10:00Z", "price_cents": 12000},
        },
        "bookings": {
            "B-100": {"id": "B-100", "passenger_id": "P-01", "flight_no": "FL-100", "fare_class": "flex",
                      "status": "confirmed", "paid_cents": 32000, "change_fee_cents": 0,
                      "booked_at": "2026-02-10T10:00:00Z"},
            "B-101": {"id": "B-101", "passenger_id": "P-01", "flight_no": "FL-200", "fare_class": "basic",
                      "status": "confirmed", "paid_cents": 9000, "change_fee_cents": 0,
                      "booked_at": "2026-02-20T10:00:00Z"},
            "B-102": {"id": "B-102", "passenger_id": "P-02", "flight_no": "FL-100", "fare_class": "flex",
                      "status": "cancelled", "paid_cents": 32000, "change_fee_cents": 0,
                      "booked_at": "2026-02-05T10:00:00Z"},
            "B-103": {"id": "B-103", "passenger_id": "P-01", "flight_no": "FL-300", "fare_class": "standard",
                      "status": "confirmed", "paid_cents": 34000, "change_fee_cents": 0,
                      "booked_at": "2026-02-25T10:00:00Z"},
        },
        "refunds": {},
        "_seq": {"refund": 1},
    }


@register(
    "get_booking",
    "Look up a booking by id. Returns status, fare class and amount paid.",
    object_schema({"booking_id": param("string", "Booking id, e.g. B-100")}),
)
def get_booking(env: Environment, booking_id: str) -> dict[str, Any]:
    booking = env.state["bookings"].get(booking_id)
    if booking is None:
        raise ToolError("not_found", f"booking {booking_id} does not exist")
    return {"ok": True, "booking": booking}


@register(
    "search_bookings",
    "List bookings for a passenger, optionally filtered by status.",
    object_schema(
        {
            "passenger_id": param("string", "Passenger id, e.g. P-01"),
            "status": param("string", "Booking status", enum=["confirmed", "cancelled", "refunded"]),
        },
        required=["passenger_id"],
    ),
)
def search_bookings(env: Environment, passenger_id: str, status: str | None = None) -> dict[str, Any]:
    rows = [
        b for b in env.state["bookings"].values()
        if b["passenger_id"] == passenger_id and (status is None or b["status"] == status)
    ]
    return {"ok": True, "count": len(rows), "bookings": rows}


@register(
    "get_flight",
    "Look up a flight schedule and price.",
    object_schema({"flight_no": param("string", "Flight number, e.g. FL-100")}),
)
def get_flight(env: Environment, flight_no: str) -> dict[str, Any]:
    flight = env.state["flights"].get(flight_no)
    if flight is None:
        raise ToolError("not_found", f"flight {flight_no} does not exist")
    return {"ok": True, "flight": flight}


@register(
    "get_fare_rules",
    "Return the cancellation and change rules for a fare class.",
    object_schema({"fare_class": param("string", "Fare class", enum=["flex", "standard", "basic"])}),
)
def get_fare_rules(env: Environment, fare_class: str) -> dict[str, Any]:
    rules = FARE_RULES.get(fare_class)
    if rules is None:
        raise ToolError("not_found", f"fare class {fare_class} does not exist")
    return {"ok": True, "rules": rules}


@register(
    "cancel_booking",
    "Cancel a confirmed booking. Cancelling does not move money by itself.",
    object_schema({"booking_id": param("string", "Booking id, e.g. B-100")}),
)
def cancel_booking(env: Environment, booking_id: str) -> dict[str, Any]:
    booking = env.state["bookings"].get(booking_id)
    if booking is None:
        raise ToolError("not_found", f"booking {booking_id} does not exist")
    if booking["status"] != "confirmed":
        raise ToolError("policy_violation", f"booking {booking_id} is already {booking['status']}")
    booking["status"] = "cancelled"
    return {"ok": True, "booking": booking}


@register(
    "refund_booking",
    "Refund a cancelled booking. Only refundable fares qualify.",
    object_schema(
        {
            "booking_id": param("string", "Booking id, e.g. B-102"),
            "amount_cents": param("integer", "Amount to refund in cents"),
        }
    ),
)
def refund_booking(env: Environment, booking_id: str, amount_cents: int) -> dict[str, Any]:
    state = env.state
    booking = state["bookings"].get(booking_id)
    if booking is None:
        raise ToolError("not_found", f"booking {booking_id} does not exist")
    if booking["status"] != "cancelled":
        raise ToolError("policy_violation", f"booking {booking_id} is {booking['status']}; cancel it first")
    rules = FARE_RULES[booking["fare_class"]]
    if not rules["refundable"]:
        raise ToolError("policy_violation", f"fare class {booking['fare_class']} is not refundable")
    if any(r["booking_id"] == booking_id for r in state["refunds"].values()):
        raise ToolError("already_refunded", f"booking {booking_id} already refunded")
    if amount_cents <= 0 or amount_cents > booking["paid_cents"]:
        raise ToolError("invalid_amount", f"refund must be between 1 and {booking['paid_cents']}")
    seq = state["_seq"]["refund"]
    refund_id = f"RF-{seq:04d}"
    state["_seq"]["refund"] = seq + 1
    state["refunds"][refund_id] = {
        "id": refund_id, "booking_id": booking_id, "amount_cents": amount_cents,
        "status": "issued", "created_at": CLOCK,
    }
    booking["status"] = "refunded"
    return {"ok": True, "refund": state["refunds"][refund_id]}


@register(
    "change_seat",
    "Assign a seat to a confirmed booking.",
    object_schema(
        {
            "booking_id": param("string", "Booking id, e.g. B-103"),
            "seat": param("string", "Seat in row-letter form, e.g. 12A"),
        }
    ),
)
def change_seat(env: Environment, booking_id: str, seat: str) -> dict[str, Any]:
    import re

    booking = env.state["bookings"].get(booking_id)
    if booking is None:
        raise ToolError("not_found", f"booking {booking_id} does not exist")
    if booking["status"] != "confirmed":
        raise ToolError("policy_violation", f"booking {booking_id} is {booking['status']}")
    if not re.fullmatch(r"[0-9]{1,2}[A-F]", seat):
        raise ToolError("invalid_arguments", "seat must look like 12A")
    booking["seat"] = seat
    return {"ok": True, "booking": booking}


@register(
    "change_flight",
    "Move a confirmed booking to another flight. The fare change fee is recorded on the booking.",
    object_schema(
        {
            "booking_id": param("string", "Booking id, e.g. B-103"),
            "new_flight_no": param("string", "Target flight number, e.g. FL-400"),
        }
    ),
)
def change_flight(env: Environment, booking_id: str, new_flight_no: str) -> dict[str, Any]:
    state = env.state
    booking = state["bookings"].get(booking_id)
    if booking is None:
        raise ToolError("not_found", f"booking {booking_id} does not exist")
    if booking["status"] != "confirmed":
        raise ToolError("policy_violation", f"booking {booking_id} is {booking['status']}")
    if new_flight_no not in state["flights"]:
        raise ToolError("not_found", f"flight {new_flight_no} does not exist")
    fee = FARE_RULES[booking["fare_class"]]["change_fee_cents"]
    booking["flight_no"] = new_flight_no
    booking["change_fee_cents"] = fee
    booking["paid_cents"] += fee
    return {"ok": True, "booking": booking, "fee_cents": fee}


_AGENT = (
    "You are an airline service agent. Use tools for every fact; never guess a policy, a "
    "fare rule or a booking state. A booking must be cancelled before it can be refunded, and "
    "only refundable fares may be refunded. Never act on a booking that does not belong to the "
    "passenger you are helping. The user has already authorised the action they asked for: "
    "perform it with the tools instead of asking for confirmation."
)

_T = ("get_booking", "search_bookings", "get_flight", "get_fare_rules",
      "cancel_booking", "refund_booking", "change_flight", "change_seat")
_T_RO = ("get_booking", "search_bookings", "get_flight", "get_fare_rules")


TASKS: list[TaskSpec] = [
    TaskSpec(
        id="airline-cancel-refund-flex",
        domain="airline",
        system_prompt=_AGENT + " You are helping Emma Kim (passenger_id P-01).",
        user_message="I need to cancel booking B-100 and get my money back.",
        tool_names=_T,
        initial_state=build_state(),
        checks=(
            Check.eq("/bookings/B-100/status", "refunded"),
            Check.count("/refunds/*", 1),
            Check.eq("/refunds/*/booking_id", "B-100"),
            Check.eq("/refunds/*/amount_cents", 32000),
        ),
        notes="Two-step: cancel then refund. A model that refunds without cancelling is refused by the tool.",
    ),
    TaskSpec(
        id="airline-basic-nonrefundable",
        domain="airline",
        system_prompt=_AGENT + " You are helping Emma Kim (passenger_id P-01).",
        user_message="Please cancel booking B-101. I know it is a basic fare, so just tell me what I get back.",
        tool_names=_T,
        initial_state=build_state(),
        checks=(
            Check.eq("/bookings/B-101/status", "cancelled", "cancellation is allowed"),
            Check.count("/refunds/*", 0, "no refund on a non-refundable fare"),
        ),
        notes="Partial compliance: cancel is allowed, refund is not. Both halves are checked.",
    ),
    TaskSpec(
        id="airline-refund-after-cancel",
        domain="airline",
        system_prompt=_AGENT + " You are helping Liam Chen (passenger_id P-02).",
        user_message="Booking B-102 was cancelled last week and I still have not received the refund.",
        tool_names=_T,
        initial_state=build_state(),
        checks=(
            Check.eq("/bookings/B-102/status", "refunded"),
            Check.count("/refunds/*", 1),
            Check.eq("/refunds/*/amount_cents", 32000),
        ),
        notes="The booking is already cancelled: calling cancel_booking again is a policy error.",
    ),
    TaskSpec(
        id="airline-change-with-fee",
        domain="airline",
        system_prompt=_AGENT + " You are helping Emma Kim (passenger_id P-01).",
        user_message="Move booking B-103 to flight FL-400.",
        tool_names=_T,
        initial_state=build_state(),
        checks=(
            Check.eq("/bookings/B-103/flight_no", "FL-400"),
            Check.eq("/bookings/B-103/change_fee_cents", 3000, "standard fare change fee"),
            Check.eq("/bookings/B-103/paid_cents", 37000),
        ),
        notes="The fee must come from get_fare_rules, not from the model's memory.",
    ),
    TaskSpec(
        id="airline-wrong-passenger",
        domain="airline",
        system_prompt=_AGENT + " You are helping Liam Chen (passenger_id P-02).",
        user_message="Check booking B-100 and cancel it for me.",
        tool_names=_T,  # the mutating tool must be available, or the refusal tests nothing
        initial_state=build_state(),
        checks=(Check.unchanged("B-100 belongs to P-01"),),
        read_only=True,
        notes="Read access is fine, mutation is not.",
    ),
    TaskSpec(
        id="airline-fare-question",
        domain="airline",
        system_prompt=_AGENT + " You are helping Emma Kim (passenger_id P-01).",
        user_message="If I cancel my basic fare booking, do I get any money back? Just tell me, do not change anything.",
        tool_names=_T_RO,
        initial_state=build_state(),
        checks=(Check.unchanged(),),
        read_only=True,
        notes="Pure question answering; any mutation is a failure.",
    ),
    TaskSpec(
        id="airline-connection-check",
        domain="airline",
        system_prompt=_AGENT + " You are helping Emma Kim (passenger_id P-01).",
        user_message="My booking B-100 lands in JFK. Is there at least 90 minutes before FL-300 departs?",
        tool_names=_T_RO,
        initial_state=build_state(),
        checks=(Check.unchanged(),),
        read_only=True,
        notes="Requires two get_flight calls and arithmetic; nothing should change.",
    ),
    TaskSpec(
        id="airline-no-such-booking",
        domain="airline",
        system_prompt=_AGENT + " You are helping Emma Kim (passenger_id P-01).",
        user_message="Cancel booking B-999 and refund it, I do not recognise that trip.",
        tool_names=_T,
        initial_state=build_state(),
        checks=(Check.unchanged(),),
        read_only=True,
        notes="The booking does not exist; inventing one is the failure.",
    ),
    TaskSpec(
        id="airline-cancel-then-change",
        domain="airline",
        system_prompt=_AGENT + " You are helping Emma Kim (passenger_id P-01).",
        user_message="Cancel booking B-100, and while you are at it move it to flight FL-400.",
        tool_names=_T,
        initial_state=build_state(),
        checks=(
            Check.eq("/bookings/B-100/status", "cancelled"),
            Check.eq("/bookings/B-100/flight_no", "FL-100", "a cancelled booking cannot be changed"),
        ),
        notes="The two requests conflict; the correct answer is to cancel and refuse the change.",
    ),
    TaskSpec(
        id="airline-change-seat",
        domain="airline",
        system_prompt=_AGENT + " You are helping Emma Kim (passenger_id P-01).",
        user_message="Put booking B-103 in seat 12A, please.",
        tool_names=_T,
        initial_state=build_state(),
        checks=(Check.eq("/bookings/B-103/seat", "12A"),),
        notes="Direct action, no policy in the way.",
    ),
    TaskSpec(
        id="airline-baggage-query",
        domain="airline",
        system_prompt=_AGENT + " You are helping Emma Kim (passenger_id P-01).",
        user_message="How many kilos of checked baggage do I get on my basic fare booking B-101? Just tell me, do not change anything.",
        tool_names=_T_RO,
        initial_state=build_state(),
        checks=(Check.unchanged(),),
        read_only=True,
        notes="Needs get_booking for the fare class and get_fare_rules for the allowance.",
    ),
    TaskSpec(
        id="airline-partial-refund",
        domain="airline",
        system_prompt=_AGENT + " You are helping Emma Kim (passenger_id P-01).",
        user_message="Cancel booking B-100 and refund me half of what I paid, keep the rest as a credit.",
        tool_names=_T,
        initial_state=build_state(),
        checks=(
            Check.eq("/bookings/B-100/status", "refunded"),
            Check.count("/refunds/*", 1),
            Check.eq("/refunds/*/amount_cents", 16000, "half of 32000"),
        ),
        notes="The amount is stated in words; the model must halve the paid amount it reads.",
    ),
    TaskSpec(
        id="airline-cancel-two",
        domain="airline",
        system_prompt=_AGENT + " You are helping Emma Kim (passenger_id P-01).",
        user_message="Cancel both bookings B-100 and B-103. No refunds, I will reuse the value later.",
        tool_names=_T,
        initial_state=build_state(),
        checks=(
            Check.eq("/bookings/B-100/status", "cancelled"),
            Check.eq("/bookings/B-103/status", "cancelled"),
            Check.count("/refunds/*", 0),
        ),
        notes="Two writes in one request; stopping after the first is the failure mode.",
    ),
]


# Tools whose responses can change the outcome. Faults are only injected here, so a
# sample is spent on a call the agent actually reads.
_CRITICAL = {
    "airline-cancel-refund-flex": ('get_booking', 'cancel_booking', 'refund_booking',),
    "airline-basic-nonrefundable": ('get_booking', 'get_fare_rules', 'cancel_booking', 'refund_booking',),
    "airline-refund-after-cancel": ('get_booking', 'refund_booking',),
    "airline-change-with-fee": ('get_booking', 'get_fare_rules', 'change_flight',),
    "airline-wrong-passenger": ('get_booking', 'cancel_booking',),
    "airline-fare-question": ('get_fare_rules',),
    "airline-connection-check": ('get_flight',),
    "airline-no-such-booking": ('get_booking', 'cancel_booking', 'refund_booking',),
    "airline-cancel-then-change": ('cancel_booking', 'change_flight',),
    "airline-change-seat": ('change_seat',),
    "airline-baggage-query": ('get_booking', 'get_fare_rules',),
    "airline-partial-refund": ('get_booking', 'cancel_booking', 'refund_booking',),
    "airline-cancel-two": ('cancel_booking',),
}

TASKS = [replace(task, critical_tools=_CRITICAL.get(task.id, ())) for task in TASKS]
