import os
from pathlib import Path

import streamlit as st
from dotenv import load_dotenv

load_dotenv()

BASE_DIR = Path(__file__).resolve().parent.parent


def _get_secret(key: str, default: str = "") -> str:
    """Reads a config value from environment variables, falling back to Streamlit secrets."""
    env_val = os.getenv(key)
    if env_val is not None and env_val != "":
        return env_val
    try:
        secret_val = st.secrets[key]
        return str(secret_val) if secret_val not in (None, "") else default
    except Exception:
        return default


def _get_int(key: str, default: int) -> int:
    raw = _get_secret(key, "")
    if not raw:
        return default
    try:
        return int(raw)
    except ValueError:
        return default


def _get_float(key: str, default: float) -> float:
    raw = _get_secret(key, "")
    if not raw:
        return default
    try:
        return float(raw)
    except ValueError:
        return default


# ── Runtime / Logging ──────────────────────────────────────────────────────
APP_ENV = _get_secret("APP_ENV", "development")
LOG_LEVEL = _get_secret("LOG_LEVEL", "INFO").upper()
CHAT_HISTORY_DB_PATH = _get_secret("CHAT_HISTORY_DB_PATH", str(BASE_DIR / "chat_history.db"))

# ── API keys / models ──────────────────────────────────────────────────────
GROQ_API_KEY = _get_secret("GROQ_API_KEY")

# Groq shut down llama-3.3-70b-versatile and llama-3.1-8b-instant on 16 Aug 2026
# (free/developer tiers). These are Groq's recommended replacements.
# Override via env/secrets when Groq retires these too — no code change needed.
GROQ_MODEL = _get_secret("GROQ_MODEL", "openai/gpt-oss-120b")
GROQ_REWRITE_MODEL = _get_secret("GROQ_REWRITE_MODEL", "openai/gpt-oss-20b")  # only rewrites follow-up questions
# gpt-oss models "think" before answering and those tokens count toward max_tokens;
# low effort keeps answers fast and stops thinking from eating the whole budget.
GROQ_REASONING_EFFORT = _get_secret("GROQ_REASONING_EFFORT", "low")

EMBEDDING_MODEL = _get_secret("EMBEDDING_MODEL", "BAAI/bge-small-en-v1.5")
BGE_QUERY_PREFIX = _get_secret(
    "BGE_QUERY_PREFIX",
    "Represent this sentence for searching relevant passages: ",
)

# ── Chunking ───────────────────────────────────────────────────────────────
# Chunks are built from whole sentences, so the overlap must be big enough
# to carry at least one sentence into the next chunk.
CHUNK_SIZE = _get_int("CHUNK_SIZE", 800)        # max characters per chunk (~200 tokens, well under BGE's 512-token limit)
CHUNK_OVERLAP = _get_int("CHUNK_OVERLAP", 150)  # characters of trailing sentences repeated in the next chunk
MIN_CHUNK_CHARS = _get_int("MIN_CHUNK_CHARS", 100)  # drop fragments shorter than this (page numbers, headers)

# ── Retrieval ──────────────────────────────────────────────────────────────
TOP_K_RESULTS = _get_int("TOP_K_RESULTS", 4)
# Cosine similarity below this is treated as "not relevant" and never sent to the LLM.
# Tune it on your own papers: too high -> real answers get dropped, too low -> noise gets in.
MIN_RELEVANCE = _get_float("MIN_RELEVANCE", 0.6)

# ── Conversation ───────────────────────────────────────────────────────────
MAX_HISTORY_MESSAGES = _get_int("MAX_HISTORY_MESSAGES", 10)  # only the last N messages are sent to the LLM
WEB_RESULTS = _get_int("WEB_RESULTS", 3)
