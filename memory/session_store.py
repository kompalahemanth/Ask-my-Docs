"""
session_store.py — SQLite (dev) / Redis (prod) session store.
Keyed by session_id. Each session holds a list of conversation turns.

Turn schema:
    {
        "turn_id": str,
        "question": str,        # original user question
        "rewritten": str,       # query after rewriting
        "answer": str,          # LLM answer
        "chunk_ids": List[str], # IDs of chunks used to generate answer
    }
"""

from __future__ import annotations

import json
import os
import sqlite3
import uuid
from pathlib import Path
from typing import List

BACKEND = os.getenv("SESSION_BACKEND", "sqlite")  # "sqlite" | "redis"
SQLITE_DB = Path(os.getenv("SQLITE_DB_PATH", "data/sessions.db"))
MAX_HISTORY_TURNS = int(os.getenv("MAX_HISTORY_TURNS", "5"))

# ── SQLite backend ──────────────────────────────────────────────────────────

def _get_sqlite_conn() -> sqlite3.Connection:
    SQLITE_DB.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(SQLITE_DB), check_same_thread=False)
    conn.execute(
        """CREATE TABLE IF NOT EXISTS sessions (
            session_id TEXT NOT NULL,
            turn_id    TEXT NOT NULL PRIMARY KEY,
            turn_order INTEGER NOT NULL,
            data       TEXT NOT NULL
        )"""
    )
    conn.execute(
        "CREATE INDEX IF NOT EXISTS idx_session ON sessions(session_id, turn_order)"
    )
    conn.commit()
    return conn


_sqlite_conn: sqlite3.Connection | None = None


def _conn() -> sqlite3.Connection:
    global _sqlite_conn
    if _sqlite_conn is None:
        _sqlite_conn = _get_sqlite_conn()
    return _sqlite_conn


# ── Redis backend ───────────────────────────────────────────────────────────

def _get_redis():
    import redis

    return redis.Redis(
        host=os.getenv("REDIS_HOST", "localhost"),
        port=int(os.getenv("REDIS_PORT", 6379)),
        db=0,
        decode_responses=True,
    )


# ── Public API ───────────────────────────────────────────────────────────────

def save_turn(session_id: str, turn: dict) -> None:
    """Append a turn to the session history."""
    if "turn_id" not in turn:
        turn["turn_id"] = str(uuid.uuid4())

    if BACKEND == "redis":
        r = _get_redis()
        r.rpush(f"session:{session_id}", json.dumps(turn))
        r.expire(f"session:{session_id}", 86400 * 7)  # 7-day TTL
    else:
        c = _conn()
        row_count = c.execute(
            "SELECT COUNT(*) FROM sessions WHERE session_id=?", (session_id,)
        ).fetchone()[0]
        c.execute(
            "INSERT INTO sessions(session_id, turn_id, turn_order, data) VALUES (?,?,?,?)",
            (session_id, turn["turn_id"], row_count, json.dumps(turn)),
        )
        c.commit()


def get_history(session_id: str, last_n: int = MAX_HISTORY_TURNS) -> List[dict]:
    """Return the last N turns for a session (oldest first)."""
    if BACKEND == "redis":
        r = _get_redis()
        raw = r.lrange(f"session:{session_id}", -last_n, -1)
        return [json.loads(t) for t in raw]
    else:
        rows = _conn().execute(
            "SELECT data FROM sessions WHERE session_id=? ORDER BY turn_order DESC LIMIT ?",
            (session_id, last_n),
        ).fetchall()
        return [json.loads(r[0]) for r in reversed(rows)]


def clear_session(session_id: str) -> None:
    if BACKEND == "redis":
        _get_redis().delete(f"session:{session_id}")
    else:
        c = _conn()
        c.execute("DELETE FROM sessions WHERE session_id=?", (session_id,))
        c.commit()
