import importlib

import pytest

import config.config as cfg
import utils.chat_history as history


def test_config_helpers_parse_env_and_fallback(monkeypatch):
    monkeypatch.setenv("TEST_INT_VALID", "42")
    monkeypatch.setenv("TEST_INT_BAD", "not-an-int")
    monkeypatch.setenv("TEST_FLOAT_VALID", "0.75")
    monkeypatch.setenv("TEST_FLOAT_BAD", "bad")

    assert cfg._get_int("TEST_INT_VALID", 10) == 42
    assert cfg._get_int("TEST_INT_BAD", 10) == 10
    assert cfg._get_int("TEST_INT_MISSING", 10) == 10

    assert cfg._get_float("TEST_FLOAT_VALID", 0.5) == pytest.approx(0.75)
    assert cfg._get_float("TEST_FLOAT_BAD", 0.5) == pytest.approx(0.5)
    assert cfg._get_float("TEST_FLOAT_MISSING", 0.5) == pytest.approx(0.5)


def test_config_env_overrides_on_reload(monkeypatch):
    monkeypatch.setenv("APP_ENV", "production")
    monkeypatch.setenv("LOG_LEVEL", "debug")
    monkeypatch.setenv("TOP_K_RESULTS", "6")
    monkeypatch.setenv("MIN_RELEVANCE", "0.72")
    monkeypatch.setenv("CHAT_HISTORY_DB_PATH", "/tmp/custom_chat.db")

    try:
        reloaded = importlib.reload(cfg)
        assert reloaded.APP_ENV == "production"
        assert reloaded.LOG_LEVEL == "DEBUG"
        assert reloaded.TOP_K_RESULTS == 6
        assert reloaded.MIN_RELEVANCE == pytest.approx(0.72)
        assert reloaded.CHAT_HISTORY_DB_PATH == "/tmp/custom_chat.db"
    finally:
        monkeypatch.delenv("APP_ENV", raising=False)
        monkeypatch.delenv("LOG_LEVEL", raising=False)
        monkeypatch.delenv("TOP_K_RESULTS", raising=False)
        monkeypatch.delenv("MIN_RELEVANCE", raising=False)
        monkeypatch.delenv("CHAT_HISTORY_DB_PATH", raising=False)
        importlib.reload(cfg)


def test_chat_history_creates_missing_parent_directory(tmp_path, monkeypatch):
    nested_db = tmp_path / "nested" / "data" / "chat_history.db"
    monkeypatch.setattr(history, "DB_PATH", nested_db)

    sid = history.save_session("u1", [{"role": "user", "content": "Hello"}])
    assert sid is not None
    assert nested_db.exists()
