"""SQLite persistence for the agent service: users, sessions, messages.

One database file, WAL mode, JSON columns for anything structured. Sessions own a private
copy of the domain environment state, so each conversation mutates its own world and the
full conversation (messages + tool calls + gate results) is replayable offline.
"""

from __future__ import annotations

import json
import secrets
import sqlite3
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

_SCHEMA = """
CREATE TABLE IF NOT EXISTS users (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    name TEXT NOT NULL UNIQUE,
    api_key TEXT NOT NULL UNIQUE,
    created_at REAL NOT NULL
);
CREATE TABLE IF NOT EXISTS sessions (
    id TEXT PRIMARY KEY,
    user_id INTEGER NOT NULL REFERENCES users(id),
    domain TEXT NOT NULL,
    env_state TEXT NOT NULL,
    created_at REAL NOT NULL,
    updated_at REAL NOT NULL
);
CREATE TABLE IF NOT EXISTS messages (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    session_id TEXT NOT NULL REFERENCES sessions(id),
    role TEXT NOT NULL,
    content TEXT NOT NULL,
    tool_calls TEXT NOT NULL DEFAULT '[]',
    gate TEXT NOT NULL DEFAULT 'null',
    created_at REAL NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_messages_session ON messages(session_id, id);
"""


@dataclass(frozen=True)
class User:
    id: int
    name: str
    api_key: str


class Store:
    def __init__(self, path: str | Path):
        self._lock = threading.Lock()
        self._db = sqlite3.connect(str(path), check_same_thread=False)
        self._db.row_factory = sqlite3.Row
        with self._lock:
            self._db.execute("PRAGMA journal_mode=WAL")
            self._db.executescript(_SCHEMA)
            self._db.commit()

    def close(self) -> None:
        with self._lock:
            self._db.close()

    # -- users ---------------------------------------------------------------

    def create_user(self, name: str) -> User:
        api_key = secrets.token_hex(16)
        with self._lock:
            self._db.execute(
                "INSERT INTO users (name, api_key, created_at) VALUES (?, ?, ?)",
                (name, api_key, time.time()),
            )
            self._db.commit()
        return User(self._lookup_user_id(name), name, api_key)

    def get_user_by_key(self, api_key: str) -> User | None:
        row = self._fetchone("SELECT * FROM users WHERE api_key = ?", (api_key,))
        return User(row["id"], row["name"], row["api_key"]) if row else None

    def _lookup_user_id(self, name: str) -> int:
        row = self._fetchone("SELECT id FROM users WHERE name = ?", (name,))
        if row is None:
            raise KeyError(f"unknown user: {name}")
        return int(row["id"])

    # -- sessions ------------------------------------------------------------

    def create_session(self, user_id: int, domain: str, initial_state: dict[str, Any]) -> str:
        session_id = secrets.token_hex(8)
        now = time.time()
        with self._lock:
            self._db.execute(
                "INSERT INTO sessions (id, user_id, domain, env_state, created_at, updated_at)"
                " VALUES (?, ?, ?, ?, ?, ?)",
                (session_id, user_id, domain, json.dumps(initial_state), now, now),
            )
            self._db.commit()
        return session_id

    def get_session(self, session_id: str, user_id: int) -> dict[str, Any] | None:
        row = self._fetchone(
            "SELECT * FROM sessions WHERE id = ? AND user_id = ?", (session_id, user_id)
        )
        if row is None:
            return None
        return {
            "id": row["id"],
            "domain": row["domain"],
            "env_state": json.loads(row["env_state"]),
            "created_at": row["created_at"],
        }

    def update_session_state(self, session_id: str, state: dict[str, Any]) -> None:
        with self._lock:
            self._db.execute(
                "UPDATE sessions SET env_state = ?, updated_at = ? WHERE id = ?",
                (json.dumps(state), time.time(), session_id),
            )
            self._db.commit()

    def list_sessions(self, user_id: int) -> list[dict[str, Any]]:
        rows = self._fetchall(
            "SELECT s.id, s.domain, s.created_at, s.updated_at,"
            " (SELECT COUNT(*) FROM messages m WHERE m.session_id = s.id) AS messages"
            " FROM sessions s WHERE s.user_id = ? ORDER BY s.updated_at DESC",
            (user_id,),
        )
        return [dict(row) for row in rows]

    def list_all_sessions(self, user_id: int | None = None) -> list[dict[str, Any]]:
        """Every session with its env_state and owner name, for offline review."""
        sql = (
            "SELECT s.id, s.user_id, u.name AS user_name, s.domain, s.env_state,"
            " s.created_at, s.updated_at"
            " FROM sessions s JOIN users u ON u.id = s.user_id"
        )
        params: tuple = ()
        if user_id is not None:
            sql += " WHERE s.user_id = ?"
            params = (user_id,)
        sql += " ORDER BY s.updated_at DESC"
        sessions = []
        for row in self._fetchall(sql, params):
            entry = dict(row)
            entry["env_state"] = json.loads(entry["env_state"])
            sessions.append(entry)
        return sessions

    # -- messages ------------------------------------------------------------

    def append_message(
        self,
        session_id: str,
        role: str,
        content: str,
        tool_calls: list[dict[str, Any]] | None = None,
        gate: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        now = time.time()
        with self._lock:
            cursor = self._db.execute(
                "INSERT INTO messages (session_id, role, content, tool_calls, gate, created_at)"
                " VALUES (?, ?, ?, ?, ?, ?)",
                (
                    session_id,
                    role,
                    content,
                    json.dumps(tool_calls or []),
                    json.dumps(gate) if gate is not None else "null",
                    now,
                ),
            )
            self._db.execute("UPDATE sessions SET updated_at = ? WHERE id = ?", (now, session_id))
            self._db.commit()
            message_id = int(cursor.lastrowid)
        return {
            "id": message_id,
            "session_id": session_id,
            "role": role,
            "content": content,
            "tool_calls": tool_calls or [],
            "gate": gate,
            "created_at": now,
        }

    def get_messages(self, session_id: str) -> list[dict[str, Any]]:
        rows = self._fetchall(
            "SELECT * FROM messages WHERE session_id = ? ORDER BY id", (session_id,)
        )
        messages = []
        for row in rows:
            messages.append(
                {
                    "id": row["id"],
                    "role": row["role"],
                    "content": row["content"],
                    "tool_calls": json.loads(row["tool_calls"]),
                    "gate": json.loads(row["gate"]) if row["gate"] != "null" else None,
                    "created_at": row["created_at"],
                }
            )
        return messages

    # -- helpers -------------------------------------------------------------

    def _fetchone(self, sql: str, params: tuple = ()) -> sqlite3.Row | None:
        with self._lock:
            return self._db.execute(sql, params).fetchone()

    def _fetchall(self, sql: str, params: tuple = ()) -> list[sqlite3.Row]:
        with self._lock:
            return self._db.execute(sql, params).fetchall()
