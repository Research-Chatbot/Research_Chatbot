"""Renders the Streamlit app headlessly and checks the main paths don't crash."""
from pathlib import Path

import pytest

from tests.conftest import fake_embed

APP = str(Path(__file__).resolve().parent.parent / "app.py")

PAPER_CHUNK = {"text": "Self-attention relates every token to every other token.",
               "source": "paper.pdf", "page": 3, "relevance": 0.71}


class FakeStore:
    """Stands in for VectorStore: one 'uploaded' paper, and search returns whatever the test sets."""

    def __init__(self, chunks):
        self.files = {"f1": {"name": "paper.pdf", "chunks": 1}}
        self._chunks = chunks

    def search(self, query):
        return list(self._chunks)

    def remove_file(self, file_id):
        pass        # the test has no real uploader, so keep the fake paper

    def indexed_files(self):
        return ["paper.pdf"]


def _must_not_call(*args, **kwargs):
    raise AssertionError("this must not be called")


@pytest.fixture(autouse=True)
def isolate(tmp_path, monkeypatch):
    import models.embeddings
    import utils.chat_history
    import utils.rag_pipeline
    monkeypatch.setattr(utils.chat_history, "DB_PATH", tmp_path / "app.db")
    monkeypatch.setattr(utils.rag_pipeline, "embed_texts", fake_embed)
    monkeypatch.setattr(models.embeddings, "embed_texts", fake_embed)


@pytest.fixture
def fake_llm(monkeypatch):
    """Answer model returns a fixed reply; no history means no rewrite call."""
    import models.llm
    import utils.query

    class FakeModel:
        calls = 0

        def invoke(self, messages):
            FakeModel.calls += 1
            return type("R", (), {"content": "Self-attention relates every token to every other token."})()

    monkeypatch.setattr(models.llm, "get_chatgroq_model", lambda mode="detailed": FakeModel())
    monkeypatch.setattr(utils.query, "get_rewrite_model", lambda: FakeModel())
    return FakeModel


@pytest.fixture
def no_llm(monkeypatch):
    """Fails the test if the answer model is asked anything."""
    import models.llm
    import utils.query
    monkeypatch.setattr(models.llm, "get_chatgroq_model",
                        lambda mode="detailed": type("M", (), {"invoke": _must_not_call})())
    monkeypatch.setattr(utils.query, "get_rewrite_model", _must_not_call)


def _app():
    from streamlit.testing.v1 import AppTest
    return AppTest.from_file(APP, default_timeout=30)


def _rendered(at) -> str:
    return " ".join(m.value for m in at.markdown)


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


def test_on_topic_question_uses_paper_and_web(monkeypatch, fake_llm):
    monkeypatch.setattr("utils.web_search.DDGS", lambda: type("D", (), {
        "text": lambda self, q, max_results=3: [
            {"title": "<b>Attention</b>", "body": "Web snippet", "href": "https://example.org/a"},
            {"title": "bad", "body": "x", "href": "javascript:alert(1)"},
        ]})())

    at = _app()
    at.session_state["vector_store"] = FakeStore([PAPER_CHUNK])
    at.run()
    at.chat_input[0].set_value("What is self-attention?").run()

    assert not at.exception
    assert fake_llm.calls == 1
    rendered = _rendered(at)
    assert "Self-attention relates every token" in rendered
    assert "paper.pdf" in rendered and "p. 3" in rendered     # paper source shown with page
    assert "&lt;b&gt;Attention&lt;/b&gt;" in rendered          # web title is escaped
    assert "javascript:" not in rendered                     # unsafe link dropped


def test_no_papers_asks_for_upload_even_with_web_on(monkeypatch, no_llm):
    monkeypatch.setattr("utils.web_search.DDGS", _must_not_call)

    at = _app().run()                                        # web search is on by default
    at.chat_input[0].set_value("what is the stock market?").run()

    assert not at.exception
    assert "Please upload a research paper first" in _rendered(at)


def test_off_topic_question_refused_even_with_web_on(monkeypatch, no_llm):
    """The papers decide what is answerable: no matching chunk → no web search, no model call."""
    monkeypatch.setattr("utils.web_search.DDGS", _must_not_call)

    at = _app()
    at.session_state["vector_store"] = FakeStore([])        # paper uploaded, nothing relevant
    at.run()
    at.chat_input[0].set_value("what is the stock market?").run()

    assert not at.exception
    assert "isn't covered by your uploaded papers" in _rendered(at)


def test_web_off_answers_from_paper_only(monkeypatch, fake_llm):
    monkeypatch.setattr("utils.web_search.DDGS", _must_not_call)

    at = _app()
    at.session_state["vector_store"] = FakeStore([PAPER_CHUNK])
    at.run()
    at.sidebar.toggle[0].set_value(False).run()
    at.chat_input[0].set_value("What is self-attention?").run()

    assert not at.exception
    assert fake_llm.calls == 1
    assert "FROM LIVE WEB SEARCH" not in _rendered(at).upper()      # no web section shown


def test_small_talk_needs_no_paper(fake_llm, monkeypatch):
    monkeypatch.setattr("utils.web_search.DDGS", _must_not_call)

    at = _app().run()
    at.chat_input[0].set_value("hi").run()

    assert not at.exception
    assert fake_llm.calls == 1
    assert "Please upload" not in _rendered(at)


def test_overview_question_uses_overview_chunks_without_web_or_refusal(monkeypatch, fake_llm):
    monkeypatch.setattr("utils.web_search.DDGS", _must_not_call)

    store = FakeStore([])  # normal vector search would return [] (would have triggered refusal)
    store.get_overview_chunks = lambda max_chunks=8: [
        {"text": "Resume summary for Wivin.", "source": "resume.pdf", "page": 1, "relevance": None}
    ]

    at = _app()
    at.session_state["vector_store"] = store
    at.run()
    at.chat_input[0].set_value("what is the uploaded document about?").run()

    assert not at.exception
    assert fake_llm.calls == 1
    rendered = _rendered(at)
    assert "isn't covered by your uploaded papers" not in rendered
    assert "resume.pdf" in rendered
    assert "overview" in rendered
