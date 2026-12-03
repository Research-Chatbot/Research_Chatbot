import pytest

import utils.query as q
from utils.prompt import build_system_prompt


@pytest.mark.parametrize("text", ["hi", "Hello!", "heyyy", "thanks", "Thank you so much!", "bye", "ok", "good morning"])
def test_small_talk_is_detected(text):
    assert q.is_small_talk(text)


@pytest.mark.parametrize("text", ["hi, what is BERT?", "thanks — now explain dropout", "What does the paper conclude?"])
def test_real_questions_are_not_small_talk(text):
    assert not q.is_small_talk(text)


def test_rewrite_skipped_without_history(monkeypatch):
    monkeypatch.setattr(q, "get_rewrite_model", lambda: pytest.fail("should not call the LLM"))
    assert q.rewrite_followup("explain that", []) == "explain that"


def test_rewrite_falls_back_to_original_on_error(monkeypatch):
    def broken():
        raise RuntimeError("no key")
    monkeypatch.setattr(q, "get_rewrite_model", broken)
    history = [{"role": "user", "content": "What is BERT?"}, {"role": "assistant", "content": "A model."}]
    assert q.rewrite_followup("how was it trained?", history) == "how was it trained?"


def test_rewrite_uses_model_output(monkeypatch):
    class Fake:
        def invoke(self, messages):
            assert "What is BERT?" in messages[1].content
            return type("R", (), {"content": '"How was BERT pre-trained?"'})()
    monkeypatch.setattr(q, "get_rewrite_model", lambda: Fake())
    history = [{"role": "user", "content": "What is BERT?"}, {"role": "assistant", "content": "A model."}]
    assert q.rewrite_followup("how was it trained?", history) == "How was BERT pre-trained?"


def test_prompt_includes_page_numbers_and_web_titles():
    prompt = build_system_prompt(
        "detailed",
        [{"source": "bert.pdf", "page": 4, "text": "BERT uses masked language modelling."}],
        [{"title": "BERT explained", "content": "An article.", "url": "https://x.org"}],
    )
    assert "[Source: bert.pdf, p. 4]" in prompt
    assert "[Web: BERT explained]" in prompt
    assert "RESPONSE MODE: DETAILED" in prompt


def test_prompt_without_sources_says_so():
    assert "No sources are available" in build_system_prompt("concise", [], [])


def test_llm_clients_build_with_current_models(monkeypatch):
    """Builds the Groq clients offline (no request is sent) to catch bad parameters early."""
    import models.llm as llm
    monkeypatch.setattr(llm, "GROQ_API_KEY", "test-key")
    main, rewrite = llm.get_chatgroq_model("concise"), llm.get_rewrite_model()
    assert main.model_name == "openai/gpt-oss-120b" and main.reasoning_effort == "low"
    assert rewrite.model_name == "openai/gpt-oss-20b"
    assert "llama" not in main.model_name


def test_missing_api_key_gives_clear_error(monkeypatch):
    import models.llm as llm
    monkeypatch.setattr(llm, "GROQ_API_KEY", "")
    with pytest.raises(RuntimeError, match="GROQ_API_KEY"):
        llm.get_chatgroq_model()


@pytest.mark.parametrize("text", [
    "what is the uploaded document about?",
    "What is this paper about?",
    "summarize the uploaded pdf",
    "give me a brief overview of this document",
    "key takeaways",
    "what does this resume cover?",
    "tell me about the uploaded files",
])
def test_overview_queries_are_detected(text):
    assert q.is_overview_query(text)


@pytest.mark.parametrize("text", [
    "what is the stock market?",
    "What is self-attention?",
    "What does the paper say about BERT?",
    "who is wivin?",
])
def test_specific_or_offtopic_queries_are_not_overview(text):
    assert not q.is_overview_query(text)
