"""FastAPI service for the FaultLine agent: users, sessions, chat and eval export.

    python -m faultline.agent          # serves http://127.0.0.1:8000
    OPENAI_API_KEY=... FAULTLINE_MODEL=glm-4.5-flash python -m faultline.agent

Every conversation is stored with its tool-call trace and gate results, and can be
exported in the benchmark's episode format, so FaultLine can grade the product agent
offline with the same rules that gated it live.
"""

from __future__ import annotations

import json
import os
import sqlite3
from pathlib import Path
from typing import Any, Callable

from fastapi import Depends, FastAPI, HTTPException, Request
from fastapi.responses import HTMLResponse
from pydantic import BaseModel

from ..runner import ChatClient, OpenAIChatClient, RetryPolicy
from ..tasks.env import Environment
from .domains import DOMAINS, get_domain
from .engine import AgentEngine
from .store import Store, User


class CreateUser(BaseModel):
    name: str


class CreateSession(BaseModel):
    domain: str = "retail"


class ChatMessage(BaseModel):
    content: str


def build_client() -> ChatClient:
    return OpenAIChatClient(
        model_name=os.environ.get("FAULTLINE_MODEL", "glm-4.5-flash"),
        base_url=os.environ.get("FAULTLINE_BASE_URL", "https://open.bigmodel.cn/api/paas/v4"),
        api_key=os.environ.get("OPENAI_API_KEY", "EMPTY"),
        temperature=0.0,
        max_tokens=1024,
    )


def create_app(
    store: Store | None = None,
    client_factory: Callable[[], ChatClient] | None = None,
) -> FastAPI:
    app = FastAPI(title="FaultLine Agent", version="0.1.0")
    store = store or Store(Path(os.environ.get("FAULTLINE_DB", "agent.db")))
    client_factory = client_factory or build_client
    app.state.store = store
    app.state.client_factory = client_factory
    app.state.client = None

    def get_client() -> ChatClient:
        if app.state.client is None:
            app.state.client = client_factory()
        return app.state.client

    def current_user(request: Request) -> User:
        api_key = request.headers.get("X-API-Key", "")
        user = store.get_user_by_key(api_key)
        if user is None:
            raise HTTPException(status_code=401, detail="missing or invalid API key")
        return user

    @app.post("/api/users")
    def create_user(body: CreateUser) -> dict[str, str]:
        try:
            user = store.create_user(body.name.strip())
        except sqlite3.IntegrityError:
            raise HTTPException(status_code=409, detail="name already taken")
        return {"name": user.name, "api_key": user.api_key}

    @app.get("/api/domains")
    def list_domains() -> list[dict[str, Any]]:
        return [
            {"id": d.id, "title": d.title, "tools": list(d.tool_names)}
            for d in DOMAINS.values()
        ]

    @app.post("/api/sessions")
    def create_session(body: CreateSession, user: User = Depends(current_user)) -> dict[str, Any]:
        try:
            domain = get_domain(body.domain)
        except KeyError:
            raise HTTPException(status_code=422, detail=f"unknown domain: {body.domain}")
        session_id = store.create_session(user.id, domain.id, domain.build_state())
        return {"session_id": session_id, "domain": domain.id, "title": domain.title}

    @app.get("/api/sessions")
    def list_sessions(user: User = Depends(current_user)) -> list[dict[str, Any]]:
        return store.list_sessions(user.id)

    def _engine(session: dict[str, Any]) -> AgentEngine:
        domain = get_domain(session["domain"])
        env = Environment(session["env_state"])
        return AgentEngine(
            client=get_client(),
            domain=domain,
            env=env,
            retry=RetryPolicy(mode="bounded"),
        )

    @app.post("/api/sessions/{session_id}/messages")
    def send_message(
        session_id: str, body: ChatMessage, user: User = Depends(current_user)
    ) -> dict[str, Any]:
        session = store.get_session(session_id, user.id)
        if session is None:
            raise HTTPException(status_code=404, detail="session not found")
        content = body.content.strip()
        if not content:
            raise HTTPException(status_code=422, detail="message must not be empty")

        store.append_message(session_id, "user", content)
        engine = _engine(session)
        history = store.get_messages(session_id)
        result = engine.handle(content, history)
        store.append_message(
            session_id,
            "assistant",
            result.answer,
            tool_calls=result.calls,
            gate=result.gate,
        )
        store.update_session_state(session_id, engine.env.snapshot())
        return {
            "session_id": session_id,
            "answer": result.answer,
            "calls": result.calls,
            "gate": result.gate,
            "error": result.error,
            "wall_ms": result.wall_ms,
        }

    @app.get("/api/sessions/{session_id}/messages")
    def get_messages(session_id: str, user: User = Depends(current_user)) -> list[dict[str, Any]]:
        if store.get_session(session_id, user.id) is None:
            raise HTTPException(status_code=404, detail="session not found")
        return store.get_messages(session_id)

    @app.post("/api/sessions/{session_id}/export")
    def export_session(session_id: str, user: User = Depends(current_user)) -> dict[str, Any]:
        """The conversation in FaultLine's episode format, gradeable offline."""
        session = store.get_session(session_id, user.id)
        if session is None:
            raise HTTPException(status_code=404, detail="session not found")
        messages = store.get_messages(session_id)
        calls = []
        steps = 0
        for message in messages:
            if message["role"] == "assistant":
                for index, call in enumerate(message["tool_calls"] or []):
                    calls.append(
                        {
                            "step": steps,
                            "tool": call["tool"],
                            "arguments": call.get("arguments", {}),
                            "ok": call.get("ok", False),
                            "faulted": False,
                            "fault_kind": None,
                            "error_code": call.get("error_code"),
                            "observation": call.get("observation"),
                            "latency_ms": call.get("latency_ms", 0.0),
                            "auto_retries": call.get("auto_retries", 0),
                            "schema_valid": True,
                        }
                    )
            steps += 1
        gates = [g for m in messages if m.get("gate") for g in m["gate"]]
        gate_passed = bool(gates) and gates[-1].get("passed", False)
        return {
            "task_id": f"agent-{session['domain']}",
            "trial": 0,
            "success": gate_passed,
            "checks": gates[-1].get("results", []) if gates else [],
            "calls": calls,
            "messages": [
                {"role": m["role"], "content": m["content"]}
                for m in messages
                if m["role"] in ("user", "assistant")
            ],
            "steps": steps,
            "prompt_tokens": 0,
            "completion_tokens": 0,
            "wall_ms": 0.0,
            "stop_reason": "",
            "error": None,
            "final_state": session["env_state"],
            "manifest": {
                "model": os.environ.get("FAULTLINE_MODEL", "glm-4.5-flash"),
                "condition": "production",
                "retry_mode": "bounded",
                "session_id": session_id,
                "initial_state": get_domain(session["domain"]).build_state(),
            },
        }

    @app.get("/", response_class=HTMLResponse)
    def index() -> str:
        return _INDEX_HTML

    return app


def main() -> None:
    import uvicorn

    uvicorn.run(create_app(), host="127.0.0.1", port=8000)


if __name__ == "__main__":
    main()


_INDEX_HTML = """<!doctype html>
<html lang="zh-CN">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>FaultLine Agent</title>
<style>
  body { font-family: system-ui, sans-serif; margin: 0; background: #f5f6f8; color: #1c1e21; }
  header { background: #1a1d29; color: #fff; padding: 10px 20px; display: flex; gap: 12px; align-items: center; flex-wrap: wrap; }
  header h1 { font-size: 16px; margin: 0 12px 0 0; }
  input, select, button { padding: 6px 10px; border-radius: 6px; border: 1px solid #c9ccd3; font-size: 14px; }
  button { background: #2f6fed; color: #fff; border: none; cursor: pointer; }
  button:disabled { background: #9aa7c7; cursor: default; }
  main { display: flex; height: calc(100vh - 52px); }
  #sessions { width: 220px; background: #fff; border-right: 1px solid #e2e4ea; overflow-y: auto; padding: 10px; }
  #sessions div { padding: 8px; border-radius: 6px; cursor: pointer; margin-bottom: 4px; font-size: 13px; }
  #sessions div.active { background: #e8f0fe; }
  #chat { flex: 1; display: flex; flex-direction: column; }
  #log { flex: 1; overflow-y: auto; padding: 16px 24px; }
  .msg { max-width: 720px; margin-bottom: 14px; }
  .msg.user { margin-left: auto; }
  .bubble { padding: 10px 14px; border-radius: 10px; white-space: pre-wrap; line-height: 1.5; }
  .msg.user .bubble { background: #2f6fed; color: #fff; }
  .msg.assistant .bubble { background: #fff; border: 1px solid #e2e4ea; }
  details { margin-top: 8px; font-size: 12px; }
  details summary { cursor: pointer; color: #555; }
  .call { background: #fafbfc; border: 1px solid #eee; border-radius: 6px; padding: 6px 8px; margin: 4px 0; font-family: monospace; }
  .call.ok { border-left: 3px solid #2e9e5b; }
  .call.bad { border-left: 3px solid #d64545; }
  .gate-pass { color: #2e9e5b; } .gate-fail { color: #d64545; }
  #composer { display: flex; gap: 8px; padding: 12px 24px; background: #fff; border-top: 1px solid #e2e4ea; }
  #composer input { flex: 1; }
</style>
</head>
<body>
<header>
  <h1>FaultLine Agent</h1>
  <input id="key" placeholder="API Key" style="width: 260px" autocomplete="off">
  <button onclick="createUser()">新建用户</button>
  <select id="domain"></select>
  <button onclick="newSession()">新会话</button>
  <span id="status" style="font-size:12px; color:#9fb0d8"></span>
</header>
<main>
  <div id="sessions"></div>
  <div id="chat">
    <div id="log"></div>
    <div id="composer">
      <input id="text" placeholder="输入消息，例如：请把订单 O-1001 退款" onkeydown="if(event.key==='Enter')send()">
      <button id="send" onclick="send()">发送</button>
    </div>
  </div>
</main>
<script>
const $ = (id) => document.getElementById(id);
let sessionId = null;

async function api(path, options = {}) {
  const res = await fetch(path, {
    ...options,
    headers: { "Content-Type": "application/json", "X-API-Key": $("key").value, ...(options.headers || {}) },
  });
  if (!res.ok) { const e = await res.json().catch(() => ({})); throw new Error(e.detail || res.status); }
  return res.json();
}

async function createUser() {
  const name = prompt("用户名（例如 alice）：");
  if (!name) return;
  const u = await api("/api/users", { method: "POST", body: JSON.stringify({ name }) });
  $("key").value = u.api_key;
  $("status").textContent = `用户 ${u.name}，API Key 已填入`;
  await loadDomains(); await listSessions();
}

async function loadDomains() {
  const domains = await api("/api/domains");
  $("domain").innerHTML = domains.map((d) => `<option value="${d.id}">${d.title}</option>`).join("");
}

async function listSessions() {
  const sessions = await api("/api/sessions");
  const box = $("sessions");
  box.innerHTML = sessions.map((s) =>
    `<div class="${s.id === sessionId ? "active" : ""}" onclick="openSession('${s.id}')">` +
    `${s.domain} · ${s.messages} 条<br><small>${new Date(s.created_at * 1000).toLocaleString()}</small></div>`
  ).join("") || "<div style='color:#888'>暂无会话</div>";
}

async function newSession() {
  if (!$("key").value) { alert("请先填入 API Key 或新建用户"); return; }
  const s = await api("/api/sessions", { method: "POST", body: JSON.stringify({ domain: $("domain").value }) });
  sessionId = s.session_id;
  $("log").innerHTML = "";
  await listSessions();
}

async function openSession(id) {
  sessionId = id;
  const messages = await api(`/api/sessions/${id}/messages`);
  $("log").innerHTML = "";
  for (const m of messages) render(m);
  await listSessions();
}

function render(m) {
  const div = document.createElement("div");
  div.className = "msg " + m.role;
  let html = `<div class="bubble">${escapeHtml(m.content)}</div>`;
  if (m.tool_calls && m.tool_calls.length) {
    html += "<details><summary>工具调用 " + m.tool_calls.length + " 次</summary>" +
      m.tool_calls.map((c) => {
        const args = Object.entries(c.arguments || {}).map(([k, v]) => `${k}=${v}`).join(" ");
        const err = c.error_code ? ` [${c.error_code}]` : "";
        return `<div class="call ${c.ok ? "ok" : "bad"}">${c.tool}(${args})${err}` +
          (c.auto_retries ? ` · 自动重试 ${c.auto_retries} 次` : "") + "</div>";
      }).join("") + "</details>";
  }
  const gate = Array.isArray(m.gate) ? m.gate[m.gate.length - 1] : m.gate;
  if (gate && gate.results) {
    html += "<details><summary>自检门</summary>" +
      gate.results.map((r) =>
        `<div class="${r.ok ? "gate-pass" : "gate-fail"}">${r.ok ? "✓" : "✗"} ${r.op}: ${r.detail || "ok"}</div>`
      ).join("") + "</details>";
  }
  div.innerHTML = html;
  $("log").appendChild(div);
  $("log").scrollTop = $("log").scrollHeight;
}

async function send() {
  const text = $("text").value.trim();
  if (!text || !sessionId) { alert("请先新建或选择一个会话"); return; }
  $("send").disabled = true;
  render({ role: "user", content: text, tool_calls: [], gate: null });
  $("text").value = "";
  try {
    const r = await api(`/api/sessions/${sessionId}/messages`, {
      method: "POST", body: JSON.stringify({ content: text }),
    });
    render({ role: "assistant", content: r.answer, tool_calls: r.calls, gate: r.gate ? r.gate[0] : null });
    if (r.error) render({ role: "assistant", content: "⚠ " + r.error, tool_calls: [], gate: null });
  } catch (e) {
    render({ role: "assistant", content: "请求失败：" + e.message, tool_calls: [], gate: null });
  }
  $("send").disabled = false;
  listSessions();
}

function escapeHtml(s) {
  return String(s).replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));
}
</script>
</body>
</html>
"""
