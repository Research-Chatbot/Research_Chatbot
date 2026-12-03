"""
SQLite chat history, isolated per user.

Every row carries a user_id and every query filters on it, so one visitor
can never list, open or delete another visitor's chats.
"""
import json
import sqlite3
from contextlib import closing
from datetime import datetime
from pathlib import Path

from config.config import CHAT_HISTORY_DB_PATH

DB_PATH = Path(CHAT_HISTORY_DB_PATH)


def _connect() -> sqlite3.Connection:
    db_path = Path(DB_PATH)
    db_path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(db_path)
    conn.execute("""
        CREATE TABLE IF NOT EXISTS sessions (
            id        INTEGER PRIMARY KEY AUTOINCREMENT,
            user_id   TEXT NOT NULL DEFAULT '',
            title     TEXT,
            timestamp TEXT,
            messages  TEXT
        )
    """)
    # Migrate databases created by the old version (no user_id column).
    # Old rows get user_id '' and are therefore visible to nobody.
    columns = {row[1] for row in conn.execute("PRAGMA table_info(sessions)")}
    if "user_id" not in columns:
        conn.execute("ALTER TABLE sessions ADD COLUMN user_id TEXT NOT NULL DEFAULT ''")
    conn.execute("CREATE INDEX IF NOT EXISTS idx_sessions_user ON sessions(user_id)")
    conn.commit()
    return conn


def _title(messages: list[dict]) -> str:
    first_user = next((m["content"] for m in messages if m["role"] == "user"), "Untitled")
    first_user = " ".join(first_user.split())
    return first_user[:50] + "..." if len(first_user) > 50 else first_user


def save_session(user_id: str, messages: list[dict], session_id: int | None = None) -> int | None:
    """
    session_id is None → INSERT a new row and return its id.
    session_id given   → UPDATE that row (only if it belongs to user_id) and return the same id.
    Sources are saved too, so they still show after a chat is reloaded.
    """
    if not messages:
        return session_id

    payload = json.dumps([
        {"role": m["role"], "content": m["content"], "sources": m.get("sources")}
        for m in messages
    ])
    timestamp = datetime.now().strftime("%d %b %Y, %I:%M %p")
    title = _title(messages)

    with closing(_connect()) as conn, conn:
        if session_id is not None:
            updated = conn.execute(
                "UPDATE sessions SET messages=?, timestamp=?, title=? WHERE id=? AND user_id=?",
                (payload, timestamp, title, session_id, user_id),
            ).rowcount
            if updated:
                return session_id
        # new chat, or the old row was deleted in the meantime
        cursor = conn.execute(
            "INSERT INTO sessions (user_id, title, timestamp, messages) VALUES (?,?,?,?)",
            (user_id, title, timestamp, payload),
        )
        return cursor.lastrowid


def load_all_sessions(user_id: str) -> list[dict]:
    with closing(_connect()) as conn:
        rows = conn.execute(
            "SELECT id, title, timestamp FROM sessions WHERE user_id=? ORDER BY id DESC",
            (user_id,),
        ).fetchall()
    return [{"id": r[0], "title": r[1], "timestamp": r[2]} for r in rows]


def load_session_messages(user_id: str, session_id: int) -> list[dict]:
    with closing(_connect()) as conn:
        row = conn.execute(
            "SELECT messages FROM sessions WHERE id=? AND user_id=?",
            (session_id, user_id),
        ).fetchone()
    if not row:
        return []
    return [{k: v for k, v in m.items() if v is not None} for m in json.loads(row[0])]


def delete_session(user_id: str, session_id: int) -> None:
    with closing(_connect()) as conn, conn:
        conn.execute("DELETE FROM sessions WHERE id=? AND user_id=?", (session_id, user_id))


def delete_all_sessions(user_id: str) -> None:
    with closing(_connect()) as conn, conn:
        conn.execute("DELETE FROM sessions WHERE user_id=?", (user_id,))
