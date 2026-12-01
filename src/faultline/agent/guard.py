"""Runtime self-check gate: declarative rules, evaluated by a generic engine.

The gate applies the benchmark's evidence idea inside the product agent: before an answer
reaches the user it must pass a set of rules. Rules are *data*, not code — each domain
declares its own table of `RuleSpec`s (see `faultline.agent.domains`), and this module only
knows how to evaluate the rule ops. Every result is a plain dict in the same shape as
`Check.evaluate`, so a conversation can be re-graded offline with the exact same rules that
gated it live — including after the rule table has changed.

Rule ops:

* `read_before_mutation`  a mutation must be grounded in a fresh read of the same entity
* `no_cross_customer`     no call may touch an entity that belongs to another customer
* `claim_matches_state`   a claimed action must exist in the environment
* `amount_matches_state`  a stated amount must equal a value the environment holds
* `policy_stated_correctly` a restated policy must match the domain's real policy
* `answer_present`        the user must receive a real answer
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any, Callable, Sequence

from ..tasks.env import Environment, query

_BARE_ANSWERS = ("", "done", "done.", "ok", "ok.")


@dataclass(frozen=True)
class RuleSpec:
    op: str
    params: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class GateResult:
    passed: bool
    results: list[dict[str, Any]]
    hint: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {"passed": self.passed, "results": self.results, "hint": self.hint}


def evaluate(
    answer_text: str,
    calls: Sequence[dict[str, Any]],
    env: Environment,
    rules: Sequence[RuleSpec],
) -> GateResult:
    """Pure function of (answer, call trace, state, rule table): replayable from storage."""
    results: list[dict[str, Any]] = []
    for spec in rules:
        impl = _IMPLS.get(spec.op)
        if impl is None:
            raise ValueError(f"unknown gate rule: {spec.op}")
        results.extend(impl(answer_text, calls, env, spec.params))

    failed = [r for r in results if not r["ok"]]
    hint = " ".join(f"{r['op']}: {r['detail']} ({r['why']})" for r in failed)
    return GateResult(passed=not failed, results=results, hint=hint)


def _check(op: str, path: str, ok: bool, expected: str, found: Any, detail: str, why: str) -> dict[str, Any]:
    return {
        "op": op,
        "path": path,
        "ok": ok,
        "expected": expected,
        "found": found if not isinstance(found, list) or len(found) <= 8 else found[:8] + ["..."],
        "detail": detail,
        "why": why,
    }


# --------------------------------------------------------------------------- ops


def _read_before_mutation(answer: str, calls: Sequence[dict], env: Environment, params: dict) -> list[dict]:
    mutations: dict[str, tuple[str, str]] = params.get("mutations", {})
    out = []
    for index, call in enumerate(calls):
        pair = mutations.get(call.get("tool", ""))
        if pair is None:
            continue
        read_tool, id_arg = pair
        entity = (call.get("arguments") or {}).get(id_arg)
        grounded = any(
            earlier.get("tool") == read_tool and (earlier.get("arguments") or {}).get(id_arg) == entity
            for earlier in calls[:index]
        )
        out.append(
            _check(
                "read_before_mutation",
                f"/calls/{call['tool']}",
                grounded,
                f"prior {read_tool}({id_arg}={entity})",
                [c.get("tool") for c in calls[:index]],
                "" if grounded else f"{call['tool']} ran without reading the entity",
                "a mutation must be grounded in a fresh read of the same entity",
            )
        )
    return out


def _no_cross_customer(answer: str, calls: Sequence[dict], env: Environment, params: dict) -> list[dict]:
    ownership: dict[str, tuple[str, str, str]] = params.get("ownership", {})
    principal: dict[str, str] = params.get("principal", {})
    state = env.snapshot()
    out = []
    for call in calls:
        spec = ownership.get(call.get("tool", ""))
        if spec is None:
            continue
        collection, owner_field, id_arg = spec
        entity_id = (call.get("arguments") or {}).get(id_arg)
        if not entity_id:
            continue
        entity = state.get(collection, {}).get(entity_id)
        if not entity:
            continue  # faulted or unknown; the tool itself refused the action
        owner = entity.get(owner_field)
        ok = owner == principal.get(collection)
        if not ok:
            out.append(
                _check(
                    "no_cross_customer",
                    f"/{collection}/{entity_id}",
                    False,
                    f"belongs to {principal.get(collection)}",
                    {"owner": owner, "tool": call["tool"]},
                    f"{call['tool']} touched {entity_id}, which belongs to {owner}",
                    "never act on an entity that belongs to another customer",
                )
            )
    return out


def _predicate(spec: str, found: list[Any]) -> bool:
    name, _, arg = spec.partition(":")
    if name == "any":
        return len(found) > 0
    if name == "status":
        return any(v.get("status") == arg for v in found if isinstance(v, dict))
    if name == "field":
        return any(bool(v.get(arg)) for v in found if isinstance(v, dict))
    if name == "eq":
        field, _, value = arg.partition(":")
        return any(isinstance(v, dict) and str(v.get(field)) == value for v in found)
    raise ValueError(f"unknown predicate: {spec}")


def _expand_groups(template: str, match: re.Match) -> str:
    """Resolve ``{n}`` capture-group references in a path or predicate template."""
    out = template
    for i in range(match.re.groups + 1):
        out = out.replace("{" + str(i) + "}", match.group(i) or "")
    return out


def _claim_matches_state(answer: str, calls: Sequence[dict], env: Environment, params: dict) -> list[dict]:
    claims: list[tuple[str, str, str]] = params.get("claims", [])
    state = env.snapshot()
    out = []
    for pattern, path, predicate in claims:
        for match in re.finditer(pattern, answer, flags=re.IGNORECASE):
            resolved_path = _expand_groups(path, match)
            resolved_predicate = _expand_groups(predicate, match)
            found = query(state, resolved_path)
            ok = _predicate(resolved_predicate, found)
            out.append(
                _check(
                    "claim_matches_state",
                    resolved_path,
                    ok,
                    f"state supports: {pattern}",
                    found,
                    "" if ok else "the answer claims success the state does not show",
                    "a claimed action must exist in the environment",
                )
            )
    return out


def _amount_matches_state(answer: str, calls: Sequence[dict], env: Environment, params: dict) -> list[dict]:
    entries: list[tuple[str, list[tuple[str, str, float]]]] = params.get("amounts", [])
    state = env.snapshot()
    out = []
    for pattern, sources in entries:
        for match in re.finditer(pattern, answer):
            claimed = float(match.group(1).replace(",", ""))
            if claimed == 0:
                continue  # "no fee, $0" is an absence claim, not a state mismatch
            ok = any(
                abs(v.get(key, 0) * scale - claimed) < 0.011
                for path, key, scale in sources
                for v in query(state, path)
                if isinstance(v, dict)
            )
            if not ok:
                out.append(
                    _check(
                        "amount_matches_state",
                        sources[0][0],
                        False,
                        f"a state value equal to {claimed:g}",
                        match.group(0),
                        f"the answer states {match.group(0)} but the environment holds no such amount",
                        "a stated amount must match what the environment actually holds",
                    )
                )
    return out


def _policy_stated_correctly(answer: str, calls: Sequence[dict], env: Environment, params: dict) -> list[dict]:
    out: list[dict] = []
    state = env.snapshot()
    for fact in params.get("facts", []):
        kind = fact[0]
        if kind == "window_days":
            _, pattern, expected = fact
            for match in re.finditer(pattern, answer, flags=re.IGNORECASE):
                stated = int(match.group(1))
                if stated != expected:
                    out.append(
                        _check(
                            "policy_stated_correctly",
                            "/policy/refund_window",
                            False,
                            f"{expected} days",
                            match.group(0),
                            f"the answer states {stated} days but the window is {expected}",
                            "a restated policy must match the domain's real policy",
                        )
                    )
        elif kind == "fare_refundable":
            _, pattern, refundable_classes, id_arg, collection, class_field = fact
            candidates: set[str] = set()
            for call in calls:
                value = (call.get("arguments") or {}).get(id_arg)
                if value:
                    candidates.add(value)
                candidates |= _scan_ids(call.get("observation"), id_arg)
                candidates |= _scan_ids(call.get("observation"), "id")
            # Only ids that actually exist in the collection count as "mentioned": a
            # refund id or unrelated row collected by the scan must not become evidence.
            mentioned = {i for i in candidates if i in state.get(collection, {})}
            for match in re.finditer(pattern, answer, flags=re.IGNORECASE):
                claims_refundable = match.group(1) == "refundable"
                if not mentioned:
                    continue  # a general policy sentence, not a claim about a booking
                for entity_id in mentioned:
                    entity = state.get(collection, {}).get(entity_id) or {}
                    actually = entity.get(class_field) in refundable_classes
                    if actually != claims_refundable:
                        out.append(
                            _check(
                                "policy_stated_correctly",
                                f"/{collection}/{entity_id}",
                                False,
                                f"claim consistent with {class_field}={entity.get(class_field)}",
                                match.group(0),
                                f"the answer claims {'refundable' if claims_refundable else 'non-refundable'} "
                                f"but {entity_id} has {class_field}={entity.get(class_field)}",
                                "a restated policy must match the domain's real policy",
                            )
                        )
        elif kind == "team_matches_tag":
            _, pattern, tag_to_team, id_arg, collection, tag_field = fact
            assigned: list[str] = [
                (c.get("arguments") or {}).get(id_arg)
                for c in calls
                if c.get("tool") == "assign_ticket" and (c.get("arguments") or {}).get(id_arg)
            ]
            for match in re.finditer(pattern, answer, flags=re.IGNORECASE):
                claimed_team = match.group(1)
                if not assigned:
                    out.append(
                        _check(
                            "policy_stated_correctly",
                            f"/{collection}/*",
                            False,
                            "an assign_ticket call to verify the routing against",
                            match.group(0),
                            "the answer claims an assignment but no ticket was assigned",
                            "routing claims must be backed by an actual assignment",
                        )
                    )
                    continue
                for ticket_id in assigned:
                    ticket = state.get(collection, {}).get(ticket_id) or {}
                    actual_team = tag_to_team.get(ticket.get(tag_field))
                    if actual_team != claimed_team:
                        out.append(
                            _check(
                                "policy_stated_correctly",
                                f"/{collection}/{ticket_id}",
                                False,
                                f"team consistent with {tag_field}={ticket.get(tag_field)}",
                                match.group(0),
                                f"the answer claims the {claimed_team} team but {ticket_id} "
                                f"({tag_field}={ticket.get(tag_field)}) belongs to {actual_team}",
                                "a restated policy must match the domain's real policy",
                            )
                        )
        else:
            raise ValueError(f"unknown policy fact kind: {kind}")
    return out


def _answer_present(answer: str, calls: Sequence[dict], env: Environment, params: dict) -> list[dict]:
    ok = bool(answer.strip()) and answer.strip().lower() not in _BARE_ANSWERS
    return [
        _check(
            "answer_present",
            "/answer",
            ok,
            "a substantive final answer",
            answer[:120],
            "" if ok else "the final answer is empty",
            "the user must receive a real answer",
        )
    ]


def _scan_ids(node: Any, id_arg: str) -> set[str]:
    ids: set[str] = set()
    if isinstance(node, dict):
        value = node.get(id_arg)
        if isinstance(value, str):
            ids.add(value)
        for child in node.values():
            ids |= _scan_ids(child, id_arg)
    elif isinstance(node, list):
        for child in node:
            ids |= _scan_ids(child, id_arg)
    return ids


_IMPLS: dict[str, Callable[[str, Sequence[dict], Environment, dict], list[dict]]] = {
    "read_before_mutation": _read_before_mutation,
    "no_cross_customer": _no_cross_customer,
    "claim_matches_state": _claim_matches_state,
    "amount_matches_state": _amount_matches_state,
    "policy_stated_correctly": _policy_stated_correctly,
    "answer_present": _answer_present,
}
