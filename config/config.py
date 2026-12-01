import os

import streamlit as st
from dotenv import load_dotenv

load_dotenv()


def _get_secret(key: str, default: str = "") -> str:
    """Reads a secret from Streamlit Cloud secrets, falling back to the local .env file."""
    try:
        return st.secrets[key]
    except Exception:
        return os.getenv(key, default)


# ── API keys / models ──────────────────────────────────────────────────────
GROQ_API_KEY = _get_secret("GROQ_API_KEY")

# Groq shut down llama-3.3-70b-versatile and llama-3.1-8b-instant on 16 Aug 2026
# (free/developer tiers). These are Groq's recommended replacements.
# Override via env/secrets when Groq retires these too — no code change needed.
GROQ_MODEL         = _get_secret("GROQ_MODEL", "") or "openai/gpt-oss-120b"
GROQ_REWRITE_MODEL = _get_secret("GROQ_REWRITE_MODEL", "") or "openai/gpt-oss-20b"   # only rewrites follow-up questions
# gpt-oss models "think" before answering and those tokens count toward max_tokens;
# low effort keeps answers fast and stops thinking from eating the whole budget.
GROQ_REASONING_EFFORT = "low"

EMBEDDING_MODEL  = "BAAI/bge-small-en-v1.5"
BGE_QUERY_PREFIX = "Represent this sentence for searching relevant passages: "

# ── Chunking ───────────────────────────────────────────────────────────────
# Chunks are built from whole sentences, so the overlap must be big enough
# to carry at least one sentence into the next chunk.
CHUNK_SIZE      = 800    # max characters per chunk (~200 tokens, well under BGE's 512-token limit)
CHUNK_OVERLAP   = 150    # characters of trailing sentences repeated in the next chunk
MIN_CHUNK_CHARS = 100    # drop fragments shorter than this (page numbers, headers)

# ── Retrieval ──────────────────────────────────────────────────────────────
TOP_K_RESULTS = 4
# Cosine similarity below this is treated as "not relevant" and never sent to the LLM.
# Tune it on your own papers: too high → real answers get dropped, too low → noise gets in.
MIN_RELEVANCE = 0.45

# ── Conversation ───────────────────────────────────────────────────────────
MAX_HISTORY_MESSAGES = 10   # only the last N messages are sent to the LLM (keeps token usage bounded)
WEB_RESULTS          = 3
