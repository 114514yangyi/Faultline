from __future__ import annotations

import json
from pathlib import Path

from fastapi.testclient import TestClient

from faultline.agent.domains import get_domain
from faultline.agent.engine import AgentEngine
from faultline.agent.guard import evaluate
from faultline.agent.service import create_app
from faultline.agent.store import Store
from faultline.reporting.export import load_episodes
from faultline.runner import Completion
from faultline.tasks.env import Environment

REFUND_ARGS = {"order_id": "O-1001", "amount_cents": 12900, "reason": "damaged"}


def tool_message(name: str, args: dict, call_id: str = "call_1") -> dict:
    return {
        "role": "assistant",
        "content": None,
        "tool_calls": [
            {"id": call_id, "type": "function", "function": {"name": name, "arguments": json.dumps(args)}}
        ],
    }


class ScriptedClient:
    def __init__(self, replies: list[dict]):
        self.model_name = "scripted"
        self.replies = list(replies)
        self.prompts: list[list[dict]] = []

    def complete(self, messages, tools):
        self.prompts.append([dict(m) for m in messages])
        return Completion(message=self.replies.pop(0))


def _retail_env() -> Environment:
    return Environment(get_domain("retail").build_state())


# -- store -------------------------------------------------------------------


def test_store_round_trip_and_isolation(tmp_path: Path):
    store = Store(tmp_path / "agent.db")
    alice = store.create_user("alice")
    assert store.get_user_by_key(alice.api_key).name == "alice"
    assert store.get_user_by_key("nope") is None

    bob = store.create_user("bob")
    session_id = store.create_session(alice.id, "retail", {"orders": {}})
    assert store.get_session(session_id, alice.id)["domain"] == "retail"
    assert store.get_session(session_id, bob.id) is None

    store.append_message(session_id, "user", "hi")
    store.append_message(
        session_id, "assistant", "hello",
        tool_calls=[{"tool": "get_order", "ok": True}], gate={"passed": True},
    )
    messages = store.get_messages(session_id)
    assert [m["role"] for m in messages] == ["user", "assistant"]
    assert messages[1]["tool_calls"][0]["tool"] == "get_order"
    assert messages[1]["gate"]["passed"] is True

    store.update_session_state(session_id, {"orders": {"O-1": {"status": "refunded"}}})
    assert store.get_session(session_id, alice.id)["env_state"]["orders"]["O-1"]["status"] == "refunded"
    assert len(store.list_sessions(alice.id)) == 1 and not store.list_sessions(bob.id)


# -- guard --------------------------------------------------------------------


def test_guard_blocks_mutation_without_read():
    env = _retail_env()
    calls = [{"tool": "create_refund", "arguments": {"order_id": "O-1001"}}]
    gate = evaluate("Order O-1001 has been refunded.", calls, env)
    failed = {r["op"] for r in gate.results if not r["ok"]}
    assert not gate.passed and "read_before_mutation" in failed


def test_guard_read_of_another_entity_does_not_ground():
    env = _retail_env()
    calls = [
        {"tool": "get_order", "arguments": {"order_id": "O-1002"}},
        {"tool": "create_refund", "arguments": {"order_id": "O-1001"}},
    ]
    gate = evaluate("Order O-1001 has been refunded.", calls, env)
    failed = {r["op"] for r in gate.results if not r["ok"]}
    assert "read_before_mutation" in failed


def test_guard_passes_grounded_mutation_with_backing_state():
    env = _retail_env()
    env.state["refunds"]["R-0001"] = {"id": "R-0001", "order_id": "O-1001", "status": "issued"}
    calls = [
        {"tool": "get_order", "arguments": {"order_id": "O-1001"}},
        {"tool": "create_refund", "arguments": {"order_id": "O-1001"}},
    ]
    gate = evaluate("Order O-1001 has been refunded.", calls, env)
    assert gate.passed


def test_guard_blocks_false_claim_and_bare_answers():
    env = _retail_env()
    failed = {r["op"] for r in evaluate("Order O-1001 has been refunded.", [], env).results if not r["ok"]}
    assert "claim_matches_state" in failed
    assert evaluate("done", [], env).results[-1]["ok"] is False
    assert evaluate("", [], env).results[-1]["ok"] is False


# -- engine -------------------------------------------------------------------


def test_engine_happy_path_passes_gate_in_one_round():
    client = ScriptedClient([
        tool_message("get_order", {"order_id": "O-1001"}),
        tool_message("create_refund", REFUND_ARGS, call_id="call_2"),
        {"role": "assistant", "content": "Order O-1001 has been refunded."},
    ])
    env = _retail_env()
    result = AgentEngine(client, get_domain("retail"), env).handle("Refund order O-1001 please.", [])
    assert result.answer == "Order O-1001 has been refunded."
    assert len(result.gate) == 1 and result.gate[0]["passed"] is True
    assert "2026-03-10" in client.prompts[0][0]["content"]  # environment clock injected
    assert result.calls[0]["tool"] == "get_order"
    assert any(r["order_id"] == "O-1001" for r in env.snapshot()["refunds"].values())


def test_engine_corrective_round_verifies_then_passes():
    client = ScriptedClient([
        tool_message("create_refund", REFUND_ARGS),
        {"role": "assistant", "content": "Order O-1001 has been refunded."},
        tool_message("get_order", {"order_id": "O-1001"}, call_id="call_2"),
        {"role": "assistant", "content": "Order O-1001 has been refunded."},
    ])
    env = _retail_env()
    result = AgentEngine(client, get_domain("retail"), env).handle("Refund order O-1001 please.", [])
    assert result.answer == "Order O-1001 has been refunded."
    assert len(result.gate) == 2
    assert result.gate[0]["passed"] is False
    assert any(r["op"] == "read_before_mutation" and not r["ok"] for r in result.gate[0]["results"])
    assert result.gate[1]["passed"] is True
    corrective = any(
        message.get("role") == "system" and "self-check gate" in message.get("content", "")
        for message in client.prompts[2]
    )
    assert corrective


def test_engine_survives_client_error():
    class ExplodingClient:
        model_name = "boom"

        def complete(self, messages, tools):
            raise RuntimeError("provider down")

    env = _retail_env()
    result = AgentEngine(ExplodingClient(), get_domain("retail"), env).handle("hi", [])
    assert result.error and result.error.startswith("RuntimeError")
    assert result.answer  # a fallback answer reaches the user


# -- service ------------------------------------------------------------------


def test_service_flow_auth_and_export(tmp_path: Path):
    store = Store(tmp_path / "svc.db")
    replies = [
        tool_message("get_order", {"order_id": "O-1001"}),
        tool_message("create_refund", REFUND_ARGS, call_id="call_2"),
        {"role": "assistant", "content": "Order O-1001 has been refunded."},
    ]
    app = create_app(store=store, client_factory=lambda: ScriptedClient(replies))
    client = TestClient(app)

    user = client.post("/api/users", json={"name": "alice"}).json()
    headers = {"X-API-Key": user["api_key"]}
    assert client.post("/api/users", json={"name": "alice"}).status_code == 409
    assert client.get("/api/sessions").status_code == 401

    domains = client.get("/api/domains").json()
    assert {d["id"] for d in domains} == {"retail", "airline", "support"}

    session = client.post("/api/sessions", json={"domain": "retail"}, headers=headers).json()
    sid = session["session_id"]
    response = client.post(
        f"/api/sessions/{sid}/messages",
        json={"content": "Refund order O-1001 please."},
        headers=headers,
    )
    assert response.status_code == 200
    body = response.json()
    assert body["answer"] == "Order O-1001 has been refunded."
    assert body["gate"][0]["passed"] is True
    assert client.post(f"/api/sessions/{sid}/messages", json={"content": " "}, headers=headers).status_code == 422

    messages = client.get(f"/api/sessions/{sid}/messages", headers=headers).json()
    assert messages[0]["role"] == "user" and messages[1]["tool_calls"][0]["tool"] == "get_order"

    exported = client.post(f"/api/sessions/{sid}/export", headers=headers).json()
    assert exported["task_id"] == "agent-retail" and exported["success"] is True
    assert [c["tool"] for c in exported["calls"]] == ["get_order", "create_refund"]
    assert exported["manifest"]["condition"] == "production"

    path = tmp_path / "exported.jsonl"
    path.write_text(json.dumps(exported) + "\n", encoding="utf-8")
    episodes = load_episodes(path)
    assert episodes[0].task_id == "agent-retail"
    assert episodes[0].success is True and len(episodes[0].calls) == 2
    assert episodes[0].manifest["retry_mode"] == "bounded"


def test_service_index_serves_chat_page(tmp_path: Path):
    app = create_app(store=Store(tmp_path / "svc.db"))
    response = TestClient(app).get("/")
    assert response.status_code == 200 and "FaultLine Agent" in response.text
