from langchain_groq import ChatGroq

from config.config import GROQ_API_KEY, GROQ_MODEL, GROQ_REASONING_EFFORT, GROQ_REWRITE_MODEL


def _require_key() -> None:
    if not GROQ_API_KEY:
        raise RuntimeError(
            "GROQ_API_KEY is not set. Add it to a .env file locally "
            "or to Streamlit secrets when deployed."
        )


def _reasoning_kwargs(model: str) -> dict:
    # reasoning_effort is only accepted by Groq's gpt-oss models
    return {"reasoning_effort": GROQ_REASONING_EFFORT} if model.startswith("openai/gpt-oss") else {}


def get_chatgroq_model(mode: str = "detailed") -> ChatGroq:
    """
    Main answering model. Temperature is low in both modes because the bot must
    stay grounded in the sources. Answer LENGTH is controlled by the prompt
    (2–3 sentences vs. detailed); max_tokens is only a safety cap and is set
    generously because reasoning tokens count toward it.
    """
    _require_key()
    return ChatGroq(
        api_key=GROQ_API_KEY,
        model=GROQ_MODEL,
        temperature=0.2 if mode == "concise" else 0.4,
        max_tokens=1024 if mode == "concise" else 3072,
        max_retries=2,
        **_reasoning_kwargs(GROQ_MODEL),
    )


def get_rewrite_model() -> ChatGroq:
    """Small, deterministic model used to turn follow-up questions into standalone search queries."""
    _require_key()
    return ChatGroq(
        api_key=GROQ_API_KEY,
        model=GROQ_REWRITE_MODEL,
        temperature=0,
        max_tokens=512,
        max_retries=1,
        **_reasoning_kwargs(GROQ_REWRITE_MODEL),
    )
