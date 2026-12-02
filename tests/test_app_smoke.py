"""Renders the Streamlit app headlessly and checks the main paths don't crash."""
from pathlib import Path

import pytest

from tests.conftest import fake_embed

APP = str(Path(__file__).resolve().parent.parent / "app.py")


@pytest.fixture(autouse=True)
def isolate(tmp_path, monkeypatch):
    import models.embeddings
    import utils.chat_history
    import utils.rag_pipeline
    monkeypatch.setattr(utils.chat_history, "DB_PATH", tmp_path / "app.db")
    monkeypatch.setattr(utils.rag_pipeline, "embed_texts", fake_embed)
    monkeypatch.setattr(models.embeddings, "embed_texts", fake_embed)


def _app():
    from streamlit.testing.v1 import AppTest
    return AppTest.from_file(APP, default_timeout=30)


def test_chat_page_renders():
    at = _app().run()
    assert not at.exception
    uid = at.query_params.get("uid", "")
    if isinstance(uid, list):                  # some Streamlit versions return a list here
        uid = uid[0] if uid else ""
    assert len(uid) == 32                      # per-user id assigned


def test_instructions_page_renders():
    at = _app().run()
    at.sidebar.radio[0].set_value("Instructions").run()
    assert not at.exception


def test_full_chat_turn_with_mocked_llm(monkeypatch):
    import app as app_module  # noqa: F401  (ensures modules are importable)
    import models.llm
    import utils.query

    class FakeModel:
        def invoke(self, messages):
            return type("R", (), {"content": "Self-attention relates every token to every other token."})()

    monkeypatch.setattr(models.llm, "get_chatgroq_model", lambda mode="detailed": FakeModel())
    monkeypatch.setattr(utils.query, "get_rewrite_model", lambda: FakeModel())
    monkeypatch.setattr("utils.web_search.DDGS", lambda: type("D", (), {
        "text": lambda self, q, max_results=3: [
            {"title": "<b>Attention</b>", "body": "Web snippet", "href": "https://example.org/a"},
            {"title": "bad", "body": "x", "href": "javascript:alert(1)"},
        ]})())

    at = _app().run()
    at.chat_input[0].set_value("What is self-attention?").run()
    assert not at.exception
    rendered = " ".join(m.value for m in at.markdown)
    assert "Self-attention relates every token" in rendered
    assert "&lt;b&gt;Attention&lt;/b&gt;" in rendered          # web title is escaped
    assert "javascript:" not in rendered                     # unsafe link dropped

def test_no_sources_means_no_llm_call(monkeypatch):
    """Web search off + no matching paper → fixed message; the model is never asked (no made-up answers)."""
    import models.llm
    import utils.query

    def must_not_call(*args, **kwargs):
        raise AssertionError("the answer model must not be called without sources")

    monkeypatch.setattr(models.llm, "get_chatgroq_model", lambda mode="detailed": type("M", (), {"invoke": must_not_call})())
    monkeypatch.setattr(utils.query, "get_rewrite_model", lambda: pytest.fail("no history, so no rewrite"))

    at = _app().run()
    at.sidebar.toggle[0].set_value(False).run()
    at.chat_input[0].set_value("what is the stock market?").run()
    assert not at.exception
    rendered = " ".join(m.value for m in at.markdown)
    assert "don't cover this, so I won't guess" in rendered