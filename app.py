import html
import logging
import re
import uuid
from urllib.parse import urlparse

import streamlit as st
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage

from config.config import LOG_LEVEL, MAX_HISTORY_MESSAGES
from models.llm import get_chatgroq_model
from utils import chat_history as history
from utils.prompt import build_system_prompt
from utils.query import is_overview_query, is_small_talk, rewrite_followup
from utils.rag_pipeline import VectorStore, file_fingerprint
from utils.web_search import WebSearchError, web_search

logging.basicConfig(
    level=getattr(logging, LOG_LEVEL, logging.INFO),
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
logger = logging.getLogger("researchmind")

UPLOAD_FIRST_MESSAGE = (
    "Please upload a research paper first. I only answer questions about the papers you upload."
)
OFF_TOPIC_MESSAGE = (
    "That isn't covered by your uploaded papers, so I can't answer it. "
    "I only answer questions about your papers; Live Web Search adds extra context "
    "to those topics, it doesn't answer unrelated questions."
)
SEARCH_FAILED_MESSAGE = (
    "I couldn't search your papers just now, so I won't guess. Please try again."
)

# Minimal Lucide-style stroke SVG paths for crisp icons inside HTML cards
_ICON_PATHS = {
    "brain": (
        '<path d="M12 5a3 3 0 1 0-5.997.125 4 4 0 0 0-2.526 5.77 4 4 0 0 0 .556 6.588'
        'A4 4 0 1 0 12 18Z"/><path d="M12 5a3 3 0 1 1 5.997.125 4 4 0 0 1 2.526 5.77'
        ' 4 4 0 0 1-.556 6.588A4 4 0 1 1 12 18Z"/><path d="M12 5v13"/>'
    ),
    "file": (
        '<path d="M15 2H6a2 2 0 0 0-2 2v16a2 2 0 0 0 2 2h12a2 2 0 0 0 2-2V7Z"/>'
        '<path d="M14 2v4a2 2 0 0 0 2 2h4"/><path d="M10 9H8"/><path d="M16 13H8"/>'
        '<path d="M16 17H8"/>'
    ),
    "shield": (
        '<path d="M20 13c0 5-3.5 7.5-7.66 8.95a1 1 0 0 1-.67-.01C7.5 20.5 4 18 4 13V6'
        'a1 1 0 0 1 1-1c2 0 4.5-1.2 6.24-2.72a1.17 1.17 0 0 1 1.52 0C14.51 3.81 17 5'
        ' 19 5a1 1 0 0 1 1 1z"/><path d="m9 12 2 2 4-4"/>'
    ),
    "bookmark": (
        '<path d="m19 21-7-4-7 4V5a2 2 0 0 1 2-2h10a2 2 0 0 1 2 2v16z"/>'
    ),
    "globe": (
        '<circle cx="12" cy="12" r="10"/><path d="M12 2a14.5 14.5 0 0 0 0 20'
        ' 14.5 14.5 0 0 0 0-20"/><path d="M2 12h20"/>'
    ),
    "search": (
        '<circle cx="11" cy="11" r="8"/><path d="m21 21-4.3-4.3"/>'
    ),
    "link": (
        '<path d="M10 13a5 5 0 0 0 7.54.54l3-3a5 5 0 0 0-7.07-7.07l-1.72 1.71"/>'
        '<path d="M14 11a5 5 0 0 0-7.54-.54l-3 3a5 5 0 0 0 7.07 7.07l1.71-1.71"/>'
    ),
    "external": (
        '<path d="M15 3h6v6"/><path d="M10 14 21 3"/>'
        '<path d="M18 13v6a2 2 0 0 1-2 2H5a2 2 0 0 1-2-2V8a2 2 0 0 1 2-2h6"/>'
    ),
    "book": (
        '<path d="M4 19.5v-15A2.5 2.5 0 0 1 6.5 2H19a1 1 0 0 1 1 1v18a1 1 0 0 1-1 1'
        'H6.5a1 1 0 0 1 0-5H20"/>'
    ),
}


def _svg(name: str, color: str = "currentColor", size: int = 16) -> str:
    paths = _ICON_PATHS.get(name, "")
    return (
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{size}" height="{size}" '
        f'viewBox="0 0 24 24" fill="none" stroke="{color}" stroke-width="2" '
        f'stroke-linecap="round" stroke-linejoin="round" '
        f'style="flex-shrink:0;vertical-align:middle;">{paths}</svg>'
    )


def apply_custom_css():
    st.markdown("""
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&family=JetBrains+Mono:wght@400;500&display=swap');

    html, body, [class*="css"] {
        font-family: 'Inter', -apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif;
    }

    .stApp {
        background-color: #0B1120;
        background-image:
            radial-gradient(at 15% 0%, rgba(16, 185, 129, 0.08) 0px, transparent 50%),
            radial-gradient(at 85% 0%, rgba(56, 189, 248, 0.07) 0px, transparent 45%);
        color: #E2E8F0;
    }

    /* Keep header minimal and transparent while preserving sidebar toggle control */
    header[data-testid="stHeader"] {
        background: transparent !important;
    }

    [data-testid="stDecoration"],
    #MainMenu,
    footer {
        display: none !important;
    }

    /* Preserve Streamlit Material icon font */
    [data-testid="stIconMaterial"] {
        font-family: 'Material Symbols Rounded' !important;
    }

    [data-testid="stSidebar"] {
        background: #0F172A !important;
        border-right: 1px solid rgba(148, 163, 184, 0.14);
        min-width: 300px !important;
        max-width: 330px !important;
    }

    [data-testid="stSidebar"] h1,
    [data-testid="stSidebar"] h2,
    [data-testid="stSidebar"] h3,
    [data-testid="stSidebar"] h4 {
        color: #F8FAFC !important;
        font-weight: 600 !important;
        letter-spacing: -0.01em;
    }

    .brand-card {
        display: flex;
        align-items: center;
        gap: 11px;
        padding: 11px 12px;
        margin-bottom: 12px;
        border-radius: 10px;
        background: linear-gradient(135deg, rgba(16, 185, 129, 0.12), rgba(56, 189, 248, 0.08));
        border: 1px solid rgba(16, 185, 129, 0.25);
    }

    .brand-icon-wrap {
        width: 34px;
        height: 34px;
        border-radius: 8px;
        display: flex;
        align-items: center;
        justify-content: center;
        background: rgba(16, 185, 129, 0.15);
        border: 1px solid rgba(16, 185, 129, 0.3);
        flex-shrink: 0;
    }

    .brand-title {
        font-size: 1.02rem;
        font-weight: 700;
        color: #F8FAFC;
        margin: 0;
        line-height: 1.2;
    }

    .brand-subtitle {
        font-size: 0.72rem;
        color: #94A3B8;
        margin: 2px 0 0 0;
    }

    .hero-banner {
        display: flex;
        align-items: center;
        justify-content: space-between;
        flex-wrap: wrap;
        gap: 12px;
        padding: 16px 20px;
        margin-bottom: 18px;
        border-radius: 12px;
        background: rgba(15, 23, 42, 0.85);
        border: 1px solid rgba(148, 163, 184, 0.16);
        box-shadow: 0 4px 20px rgba(0, 0, 0, 0.22);
    }

    .hero-left {
        display: flex;
        align-items: center;
        gap: 12px;
    }

    .hero-icon-wrap {
        width: 40px;
        height: 40px;
        border-radius: 10px;
        display: flex;
        align-items: center;
        justify-content: center;
        background: rgba(16, 185, 129, 0.12);
        border: 1px solid rgba(16, 185, 129, 0.28);
        flex-shrink: 0;
    }

    .hero-title {
        font-size: 1.4rem;
        font-weight: 700;
        color: #F8FAFC;
        margin: 0;
        letter-spacing: -0.02em;
    }

    .hero-subtitle {
        font-size: 0.84rem;
        color: #94A3B8;
        margin: 3px 0 0 0;
    }

    .status-pill {
        display: inline-flex;
        align-items: center;
        gap: 7px;
        padding: 5px 12px;
        border-radius: 999px;
        font-size: 0.75rem;
        font-weight: 500;
        color: #E2E8F0;
        background: rgba(30, 41, 59, 0.85);
        border: 1px solid rgba(148, 163, 184, 0.24);
        white-space: nowrap;
    }

    .status-dot {
        width: 7px;
        height: 7px;
        border-radius: 50%;
        display: inline-block;
    }

    .feature-card {
        background: rgba(15, 23, 42, 0.78);
        border: 1px solid rgba(148, 163, 184, 0.15);
        border-radius: 10px;
        padding: 16px;
        height: 100%;
    }

    .feature-card-head {
        display: flex;
        align-items: center;
        gap: 9px;
        margin-bottom: 8px;
    }

    .feature-card-icon {
        width: 28px;
        height: 28px;
        border-radius: 7px;
        display: flex;
        align-items: center;
        justify-content: center;
        background: rgba(16, 185, 129, 0.12);
        border: 1px solid rgba(16, 185, 129, 0.24);
        flex-shrink: 0;
    }

    .feature-card-title {
        font-size: 0.9rem;
        font-weight: 600;
        color: #F1F5F9;
        margin: 0;
    }

    .feature-card-desc {
        font-size: 0.82rem;
        color: #94A3B8;
        margin: 0;
        line-height: 1.48;
    }

    .doc-pill {
        display: flex;
        align-items: center;
        justify-content: space-between;
        gap: 8px;
        background: rgba(16, 185, 129, 0.08);
        border: 1px solid rgba(16, 185, 129, 0.22);
        border-radius: 8px;
        padding: 7px 10px;
        margin: 4px 0;
        font-size: 0.8rem;
        color: #E2E8F0;
    }

    .doc-pill-left {
        display: flex;
        align-items: center;
        gap: 7px;
        min-width: 0;
    }

    .doc-pill-name {
        overflow: hidden;
        text-overflow: ellipsis;
        white-space: nowrap;
        font-weight: 500;
    }

    .doc-pill-badge {
        font-family: 'JetBrains Mono', monospace;
        font-size: 0.7rem;
        color: #34D399;
        background: rgba(16, 185, 129, 0.14);
        padding: 2px 6px;
        border-radius: 999px;
        flex-shrink: 0;
    }

    [data-testid="stChatMessage"] {
        background: rgba(15, 23, 42, 0.75) !important;
        border: 1px solid rgba(148, 163, 184, 0.14);
        border-radius: 10px !important;
        padding: 14px 16px !important;
        margin-bottom: 10px !important;
    }

    [data-testid="stChatMessage"]:has([data-testid="stChatMessageAvatarUser"]) {
        border-left: 3px solid #38BDF8;
        background: rgba(30, 41, 59, 0.55) !important;
    }

    [data-testid="stChatMessage"]:has([data-testid="stChatMessageAvatarAssistant"]) {
        border-left: 3px solid #10B981;
    }

    [data-testid="stChatInput"] {
        background: #0F172A !important;
        border: 1px solid rgba(148, 163, 184, 0.24) !important;
        border-radius: 10px !important;
    }

    [data-testid="stChatInput"]:focus-within {
        border-color: #10B981 !important;
        box-shadow: 0 0 0 2px rgba(16, 185, 129, 0.2) !important;
    }

    .stButton > button {
        border-radius: 8px !important;
        font-weight: 500 !important;
        transition: all 0.15s ease !important;
    }

    [data-testid="stSidebar"] .stButton > button {
        justify-content: flex-start !important;
        text-align: left !important;
        font-size: 0.82rem !important;
        border-color: rgba(148, 163, 184, 0.16) !important;
        background: rgba(30, 41, 59, 0.45) !important;
        color: #E2E8F0 !important;
    }

    [data-testid="stSidebar"] .stButton > button:hover {
        border-color: rgba(16, 185, 129, 0.45) !important;
        background: rgba(16, 185, 129, 0.1) !important;
        color: #FFFFFF !important;
    }

    [data-testid="stFileUploader"] {
        background: rgba(15, 23, 42, 0.6) !important;
        border: 1px dashed rgba(148, 163, 184, 0.3) !important;
        border-radius: 10px !important;
    }

    [data-testid="stExpander"] {
        background: rgba(15, 23, 42, 0.65) !important;
        border: 1px solid rgba(148, 163, 184, 0.16) !important;
        border-radius: 8px !important;
    }

    code {
        font-family: 'JetBrains Mono', monospace !important;
        background: rgba(148, 163, 184, 0.14) !important;
        color: #34D399 !important;
        border-radius: 4px;
        padding: 1px 5px;
    }

    hr {
        border-top: 1px solid rgba(148, 163, 184, 0.14) !important;
    }
    </style>
    """, unsafe_allow_html=True)


# ── Helpers ────────────────────────────────────────────────────────────────

def _esc(value) -> str:
    """Escapes text before it goes into raw HTML (filenames and web titles are untrusted)."""
    return html.escape(str(value), quote=True)


def _safe_url(url: str) -> str:
    return url if isinstance(url, str) and url.startswith(("http://", "https://")) else ""


def get_user_id() -> str:
    """
    Anonymous per-browser identity. Stored in the URL (?uid=...) so chat history
    survives a page refresh; anyone without the link can't see it.
    """
    if "user_id" not in st.session_state:
        uid = st.query_params.get("uid", "")
        if not re.fullmatch(r"[0-9a-f]{32}", uid or ""):
            uid = uuid.uuid4().hex
            st.query_params["uid"] = uid
        st.session_state.user_id = uid
    return st.session_state.user_id


def init_state() -> None:
    defaults = {
        "messages": [],
        "active_session_id": None,
        "vector_store": VectorStore(),   # per-user index — never shared between visitors
        "failed_files": {},              # file_id -> error message (so a bad PDF isn't retried every rerun)
    }
    for key, value in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = value


def get_chat_response(chat_model, messages, system_prompt) -> str:
    """Sends the system prompt + the most recent turns. Raises on failure (caller shows the error)."""
    formatted = [SystemMessage(content=system_prompt)]
    for msg in messages[-MAX_HISTORY_MESSAGES:]:
        if msg["role"] == "user":
            formatted.append(HumanMessage(content=msg["content"]))
        else:
            formatted.append(AIMessage(content=msg["content"]))
    content = (chat_model.invoke(formatted).content or "").strip()
    if not content:
        raise RuntimeError("The model returned an empty answer. Please try again.")
    return content


def _feature_card(icon_name: str, title: str, description: str, accent: str = "#10B981") -> None:
    st.markdown(
        f"""
        <div class="feature-card">
            <div class="feature-card-head">
                <div class="feature-card-icon">{_svg(icon_name, accent, 15)}</div>
                <div class="feature-card-title">{_esc(title)}</div>
            </div>
            <p class="feature-card-desc">{description}</p>
        </div>
        """,
        unsafe_allow_html=True,
    )


def _render_sources(sources: dict):
    if sources.get("query"):
        st.markdown(
            f"<div style='display:flex;align-items:center;gap:6px;"
            f"font-family:JetBrains Mono,monospace;color:#94A3B8;font-size:0.75rem;"
            f"margin-bottom:10px;'>{_svg('search', '#94A3B8', 13)}"
            f"<span>Search query: <span style='color:#E2E8F0;'>{_esc(sources['query'])}</span></span></div>",
            unsafe_allow_html=True,
        )

    if sources.get("rag"):
        st.markdown(
            f"<div style='display:flex;align-items:center;gap:6px;font-size:0.76rem;"
            f"font-weight:600;color:#34D399;letter-spacing:0.04em;text-transform:uppercase;"
            f"margin-bottom:6px;'>{_svg('file', '#34D399', 14)}"
            "<span>From Uploaded Papers</span></div>",
            unsafe_allow_html=True,
        )
        for c in sources["rag"]:
            page = f" · p. {_esc(c['page'])}" if c.get("page") else ""
            if c.get("relevance") is not None:
                badge_text = f"{round(float(c['relevance']) * 100)}% match"
            else:
                badge_text = "overview"
            st.markdown(
                f"""<div style="display:flex;align-items:center;justify-content:space-between;
                gap:10px;background:rgba(16,185,129,0.08);
                border:1px solid rgba(16,185,129,0.22);border-left:3px solid #10B981;
                border-radius:6px;padding:7px 12px;margin:4px 0;font-size:0.8rem;color:#E2E8F0;">
                <span style="display:flex;align-items:center;gap:7px;">
                    {_svg('file', '#34D399', 14)}
                    <span><strong>{_esc(c['source'])}</strong>{page}</span>
                </span>
                <span style="font-family:'JetBrains Mono',monospace;font-size:0.72rem;
                color:#34D399;background:rgba(16,185,129,0.14);padding:2px 8px;border-radius:999px;">
                {_esc(badge_text)}</span></div>""",
                unsafe_allow_html=True,
            )

    if sources.get("web"):
        st.markdown(
            f"<div style='display:flex;align-items:center;gap:6px;font-size:0.76rem;"
            f"font-weight:600;color:#38BDF8;letter-spacing:0.04em;text-transform:uppercase;"
            f"margin:12px 0 6px 0;'>{_svg('globe', '#38BDF8', 14)}"
            "<span>From Live Web Search</span></div>",
            unsafe_allow_html=True,
        )
        for r in sources["web"]:
            url = _safe_url(r.get("url", ""))
            if not url:
                continue
            domain = urlparse(url).netloc or url
            st.markdown(
                f"""<div style="display:flex;align-items:center;justify-content:space-between;
                gap:10px;background:rgba(56,189,248,0.07);
                border:1px solid rgba(56,189,248,0.2);border-left:3px solid #38BDF8;
                border-radius:6px;padding:7px 12px;margin:4px 0;font-size:0.82rem;">
                <a href="{_esc(url)}" target="_blank" rel="noopener noreferrer"
                style="display:flex;align-items:center;gap:7px;color:#7DD3FC;
                text-decoration:none;font-weight:500;">
                {_svg('link', '#38BDF8', 13)}
                <span>{_esc(r['title'])}</span>
                {_svg('external', '#7DD3FC', 12)}</a>
                <span style="font-family:'JetBrains Mono',monospace;font-size:0.7rem;
                color:#94A3B8;flex-shrink:0;">{_esc(domain)}</span></div>""",
                unsafe_allow_html=True,
            )


def sync_uploaded_files(uploaded_files) -> None:
    """
    Keeps the user's index in step with the uploader:
    new files are indexed, files removed from the uploader are removed from the index.
    Files are identified by content hash, so two different PDFs with the same name both work.
    """
    store: VectorStore = st.session_state.vector_store
    failed: dict = st.session_state.failed_files

    current = {}
    for f in uploaded_files or []:
        data = f.getvalue()
        current[file_fingerprint(data)] = (f.name, data)

    for file_id in list(store.files):
        if file_id not in current:
            store.remove_file(file_id)

    for file_id, (name, data) in current.items():
        if file_id in store.files:
            continue
        if file_id in failed:
            st.error(f"{name}: {failed[file_id]}", icon=":material/error:")
            continue
        with st.spinner(f"Indexing {name}…"):
            try:
                n = store.add_pdf(name, data, file_id=file_id)
                st.success(f"{name} — {n} chunks indexed", icon=":material/check_circle:")
            except Exception as e:
                logger.exception("Indexing failed for %s", name)
                failed[file_id] = str(e)
                st.error(f"{name}: {e}", icon=":material/error:")


def answer(prompt: str, mode: str, use_web: bool):
    """
    Runs retrieval + generation. Returns (response, sources, notes). Raises if the LLM call fails.

    Scope rule: the uploaded papers decide what can be answered. A question must match
    at least one paper chunk; web search only adds context to those topics. Off-topic
    questions are refused in code, before any web search or model call.
    """
    store: VectorStore = st.session_state.vector_store
    previous = st.session_state.messages[:-1]       # everything before the current question
    rag_chunks, web_results, notes = [], [], []
    search_query = None

    chat_model = get_chatgroq_model(mode)           # fails fast if the API key is missing

    if not is_small_talk(prompt):
        sources = {"rag": [], "web": [], "query": None}
        if not store.files:
            return UPLOAD_FIRST_MESSAGE, sources, notes

        if is_overview_query(prompt):
            search_query = "document overview"
            sources["query"] = search_query
            rag_chunks = (
                store.get_overview_chunks()
                if hasattr(store, "get_overview_chunks")
                else store.search(prompt)
            )
            if not rag_chunks:
                return OFF_TOPIC_MESSAGE, sources, notes
        else:
            search_query = rewrite_followup(prompt, previous)
            sources["query"] = search_query

            try:
                rag_chunks = store.search(search_query)
            except Exception:
                logger.exception("Paper retrieval failed")
                return SEARCH_FAILED_MESSAGE, sources, notes

            if not rag_chunks:                          # not about the uploaded papers -> refuse
                return OFF_TOPIC_MESSAGE, sources, notes

            if use_web:                                 # only for on-topic questions
                try:
                    web_results = web_search(search_query)
                except WebSearchError:
                    notes.append(":material/warning: Live web search is unavailable right now — answered from your papers only.")

    sources = {"rag": rag_chunks, "web": web_results, "query": search_query}
    system_prompt = build_system_prompt(mode, rag_chunks, web_results)
    response = get_chat_response(chat_model, st.session_state.messages, system_prompt)
    return response, sources, notes


def instructions_page():
    st.markdown(
        f"""
        <div class="hero-banner">
            <div class="hero-left">
                <div class="hero-icon-wrap">{_svg('book', '#10B981', 20)}</div>
                <div>
                    <div class="hero-title">ResearchMind Guide</div>
                    <div class="hero-subtitle">How grounded retrieval, citations, and session isolation work</div>
                </div>
            </div>
            <div class="status-pill">{_svg('shield', '#10B981', 14)}<span>Grounded RAG</span></div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    col1, col2, col3 = st.columns(3)
    with col1:
        _feature_card(
            "file",
            "1. Upload Documents",
            "Upload one or more PDF files in the sidebar. Pages are chunked along sentence boundaries "
            "and indexed per user in memory.",
        )
    with col2:
        _feature_card(
            "globe",
            "2. Configure Retrieval",
            "Choose <b>Concise</b> or <b>Detailed</b> answers and toggle <b>Live Web Search</b> to add "
            "supporting external context to paper topics.",
            accent="#38BDF8",
        )
    with col3:
        _feature_card(
            "bookmark",
            "3. Verify Citations",
            "Every response lists exact document page matches and web links inside the "
            "<b>Sources Used</b> panel. Off-topic queries are refused automatically.",
        )

    st.markdown("### :material/rocket_launch: Quick Start")
    st.markdown(
        """
        1. Switch to **Chat** in the sidebar.
        2. Upload your PDF documents under **Knowledge Base**.
        3. Select **Concise** or **Detailed** mode and toggle **Live Web Search**.
        4. Ask questions or follow-ups — bookmark the page URL (`?uid=...`) to retain private chat history.
        """
    )


def _render_indexed_docs(store: VectorStore) -> None:
    indexed = store.indexed_files()
    if not indexed:
        return

    chunk_counts = {
        meta["name"]: meta.get("chunks")
        for meta in (store.files or {}).values()
        if isinstance(meta, dict) and "name" in meta
    }
    st.markdown("**Indexed Documents**")
    for name in indexed:
        chunks = chunk_counts.get(name)
        badge = f"<span class='doc-pill-badge'>{_esc(chunks)} chunks</span>" if chunks else ""
        st.markdown(
            f"<div class='doc-pill'>"
            f"<span class='doc-pill-left'>{_svg('file', '#34D399', 14)}"
            f"<span class='doc-pill-name'>{_esc(name)}</span></span>{badge}</div>",
            unsafe_allow_html=True,
        )


def chat_page():
    user_id = get_user_id()
    store: VectorStore = st.session_state.vector_store

    # ── Sidebar ────────────────────────────────────────────────────────────
    with st.sidebar:
        st.markdown("#### :material/tune: Settings")

        mode = st.radio(
            "Response Mode",
            ["concise", "detailed"],
            format_func=lambda x: "Concise (2–3 sentences)" if x == "concise" else "Detailed (Cited)",
        )

        use_web = st.toggle(":material/public: Live Web Search", value=True)
        st.caption("Supplements your uploaded papers with live web context.")

        st.divider()
        if st.button("New Chat", icon=":material/add_comment:", use_container_width=True, type="primary"):
            st.session_state.messages = []
            st.session_state.active_session_id = None
            st.rerun()

        st.divider()
        st.markdown("#### :material/library_books: Knowledge Base")

        uploaded_files = st.file_uploader(
            "Upload PDF documents", type=["pdf"], accept_multiple_files=True
        )
        sync_uploaded_files(uploaded_files)
        _render_indexed_docs(store)

        st.divider()
        st.markdown("#### :material/history: Chat History")
        st.caption("Isolated to this URL — bookmark to preserve access.")

        try:
            sessions = history.load_all_sessions(user_id)
        except Exception:
            logger.exception("Loading chat history failed")
            sessions = []
            st.warning("Couldn't load chat history.", icon=":material/warning:")

        if sessions:
            for s in sessions:
                col1, col2 = st.columns([5, 1])
                with col1:
                    if st.button(
                        f"{s['title']}\n{s['timestamp']}",
                        icon=":material/chat_bubble_outline:",
                        key=f"load_{s['id']}",
                        use_container_width=True,
                    ):
                        st.session_state.messages = history.load_session_messages(user_id, s["id"])
                        st.session_state.active_session_id = s["id"]
                        st.rerun()
                with col2:
                    if st.button(
                        "",
                        icon=":material/delete_outline:",
                        key=f"del_{s['id']}",
                        help="Delete chat",
                    ):
                        history.delete_session(user_id, s["id"])
                        if st.session_state.active_session_id == s["id"]:
                            st.session_state.active_session_id = None
                        st.rerun()

            st.divider()
            if st.button("Clear All History", icon=":material/delete_sweep:", use_container_width=True):
                history.delete_all_sessions(user_id)
                st.session_state.active_session_id = None
                st.rerun()
        else:
            st.caption("No saved conversations yet.")

    # ── Workspace Header ───────────────────────────────────────────────────
    doc_count = len(store.indexed_files())
    dot_color = "#10B981" if doc_count else "#F59E0B"
    status_label = (
        f"{doc_count} document{'s' if doc_count != 1 else ''} indexed"
        if doc_count
        else "Awaiting PDF upload"
    )

    st.markdown(
        f"""
        <div class="hero-banner">
            <div class="hero-left">
                <div class="hero-icon-wrap">{_svg('brain', '#10B981', 21)}</div>
                <div>
                    <div class="hero-title">ResearchMind</div>
                    <div class="hero-subtitle">Grounded Document Intelligence · Page-Cited RAG &amp; Web Context</div>
                </div>
            </div>
            <div class="status-pill">
                <span class="status-dot" style="background:{dot_color};"></span>
                <span>{_esc(status_label)}</span>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    # ── Render conversation ────────────────────────────────────────────────
    for message in st.session_state.messages:
        avatar = ":material/person:" if message["role"] == "user" else ":material/psychology:"
        with st.chat_message(message["role"], avatar=avatar):
            st.markdown(message["content"])
            sources = message.get("sources") or {}
            if sources.get("rag") or sources.get("web"):
                with st.expander("Sources Used", icon=":material/library_books:"):
                    _render_sources(sources)

    # ── Empty state ────────────────────────────────────────────────────────
    if not st.session_state.messages:
        c1, c2, c3 = st.columns(3)
        with c1:
            _feature_card(
                "file",
                "Paper-First Grounding",
                "Upload research PDFs in the sidebar. Answers are synthesized strictly from retrieved document passages.",
            )
        with c2:
            _feature_card(
                "shield",
                "Zero-Guessing Guardrails",
                "Follow-ups are rewritten automatically, and questions outside your documents are safely declined.",
                accent="#38BDF8",
            )
        with c3:
            _feature_card(
                "bookmark",
                "Transparent Provenance",
                "Inspect exact PDF page citations, similarity scores, and supporting web links under every reply.",
            )

    # ── Chat input ─────────────────────────────────────────────────────────
    if prompt := st.chat_input("Ask a question about your uploaded documents…"):
        st.session_state.messages.append({"role": "user", "content": prompt})
        with st.chat_message("user", avatar=":material/person:"):
            st.markdown(prompt)

        with st.chat_message("assistant", avatar=":material/psychology:"):
            try:
                with st.spinner("Retrieving context and generating cited answer…"):
                    response, sources, notes = answer(prompt, mode, use_web)
            except Exception as e:
                logger.exception("Answer generation failed")
                # don't keep a question with no answer, and never store the error as an AI reply
                st.session_state.messages.pop()
                st.error(f"Sorry, I couldn't generate an answer: {e}", icon=":material/error:")
                st.stop()

            st.markdown(response)
            for note in notes:
                st.caption(note)
            if sources["rag"] or sources["web"]:
                with st.expander("Sources Used", icon=":material/library_books:"):
                    _render_sources(sources)

        st.session_state.messages.append({
            "role": "assistant",
            "content": response,
            "sources": sources,
        })

        # Single save point — UPDATE the active session or INSERT a new one
        try:
            st.session_state.active_session_id = history.save_session(
                user_id,
                st.session_state.messages,
                session_id=st.session_state.active_session_id,
            )
        except Exception:
            logger.exception("Saving chat failed")
            st.caption(":material/warning: This chat couldn't be saved to history.")


def main():
    st.set_page_config(
        page_title="ResearchMind | AI Research Assistant",
        page_icon=":material/psychology:",
        layout="wide",
        initial_sidebar_state="expanded",
        menu_items={},
    )

    apply_custom_css()
    init_state()

    with st.sidebar:
        st.markdown(
            f"""
            <div class="brand-card">
                <div class="brand-icon-wrap">{_svg('brain', '#10B981', 18)}</div>
                <div>
                    <div class="brand-title">ResearchMind</div>
                    <div class="brand-subtitle">Enterprise RAG Workspace</div>
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )
        page = st.radio("Navigate", ["Chat", "Instructions"], index=0, horizontal=True)

    if page == "Instructions":
        instructions_page()
    else:
        chat_page()


if __name__ == "__main__":
    main()
