import json
import sqlite3

import pytest

import utils.chat_history as h


@pytest.fixture(autouse=True)
def temp_db(tmp_path, monkeypatch):
    monkeypatch.setattr(h, "DB_PATH", tmp_path / "test.db")
    return tmp_path / "test.db"


MSGS = [
    {"role": "user", "content": "What is multi-head attention?"},
    {"role": "assistant", "content": "It runs several attention heads in parallel.",
     "sources": {"rag": [{"source": "a.pdf", "page": 3, "text": "...", "relevance": 0.8}], "web": []}},
]


def test_users_cannot_see_each_others_chats():
    h.save_session("alice", MSGS)
    assert len(h.load_all_sessions("alice")) == 1
    assert h.load_all_sessions("bob") == []


def test_users_cannot_load_or_delete_each_others_chats():
    sid = h.save_session("alice", MSGS)
    assert h.load_session_messages("bob", sid) == []
    h.delete_session("bob", sid)
    h.delete_all_sessions("bob")
    assert len(h.load_all_sessions("alice")) == 1


def test_update_reuses_row_and_sources_survive_reload():
    sid = h.save_session("alice", MSGS[:1])
    assert h.save_session("alice", MSGS, session_id=sid) == sid
    assert len(h.load_all_sessions("alice")) == 1
    loaded = h.load_session_messages("alice", sid)
    assert loaded[1]["sources"]["rag"][0]["page"] == 3
    assert "sources" not in loaded[0]


def test_updating_someone_elses_session_creates_a_new_one_instead():
    sid = h.save_session("alice", MSGS)
    new_id = h.save_session("bob", MSGS, session_id=sid)
    assert new_id != sid
    assert h.load_session_messages("alice", sid)[0]["content"] == MSGS[0]["content"]


def test_old_database_without_user_id_is_migrated(temp_db):
    conn = sqlite3.connect(temp_db)
    conn.execute("CREATE TABLE sessions (id INTEGER PRIMARY KEY AUTOINCREMENT, title TEXT, timestamp TEXT, messages TEXT)")
    conn.execute("INSERT INTO sessions (title, timestamp, messages) VALUES ('old','t',?)", (json.dumps(MSGS),))
    conn.commit()
    conn.close()

    assert h.load_all_sessions("alice") == []     # old shared rows are hidden from everyone
    h.save_session("alice", MSGS)
    assert len(h.load_all_sessions("alice")) == 1


def test_long_titles_are_truncated():
    h.save_session("alice", [{"role": "user", "content": "x" * 80}])
    assert h.load_all_sessions("alice")[0]["title"] == "x" * 50 + "..."
