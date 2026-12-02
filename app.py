import html
import logging
import re
import uuid

import streamlit as st
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage

from config.config import MAX_HISTORY_MESSAGES
from models.llm import get_chatgroq_model
from utils import chat_history as history
from utils.prompt import build_system_prompt
from utils.query import is_small_talk, rewrite_followup
from utils.rag_pipeline import VectorStore, file_fingerprint
from utils.web_search import WebSearchError, web_search

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
logger = logging.getLogger("researchmind")


def apply_custom_css():
    st.markdown("""
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Orbitron:wght@400;500;600;700;900&family=Share+Tech+Mono&family=Exo+2:wght@300;400;500;600&display=swap');

    html, body, [class*="css"] {
        font-family: 'Exo 2', sans-serif;
    }

    .stApp {
        background-color: #010408;
        background-image:
            linear-gradient(rgba(0, 255, 170, 0.03) 1px, transparent 1px),
            linear-gradient(90deg, rgba(0, 255, 170, 0.03) 1px, transparent 1px);
        background-size: 40px 40px;
        color: #c8d6e5;
    }

    header[data-testid="stHeader"],
    [data-testid="stDecoration"],
    [data-testid="stStatusWidget"],
    [data-testid="stToolbar"],
    [data-testid="stSidebarCollapseButton"],
    [data-testid="stSidebarCollapsedControl"],
    [data-testid="collapsedControl"],
    button[kind="header"],
    .stAppHeader,
    #MainMenu,
    footer {
        display: none !important;
        visibility: hidden !important;
        height: 0 !important;
        width: 0 !important;
        position: fixed !important;
        top: -9999px !important;
    }

    [data-testid="stSidebar"] > div > div:first-child > button,
    [data-testid="stSidebar"] > div:first-child > button,
    section[data-testid="stSidebar"] button[kind="header"] {
        display: none !important;
    }

    [data-testid="stSidebar"] {
        background: #010408 !important;
        border-right: 1px solid rgba(0, 255, 170, 0.15);
        box-shadow: 4px 0 30px rgba(0, 255, 170, 0.05);
        min-width: 300px !important;
        max-width: 320px !important;
    }

    
    [data-testid="stSidebar"] * {
        font-family: 'Exo 2', sans-serif;
    }

    
    /* Keep Streamlit's icon font — otherwise icons show as words like "upload" */
    [data-testid="stIconMaterial"] {
        font-family: 'Material Symbols Rounded' !important;
    }
    
    [data-testid="stSidebar"] h1 {
        font-family: 'Orbitron', monospace !important;
        font-size: 1.2rem !important;
        background: linear-gradient(90deg, #00ffaa, #00bfff);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        letter-spacing: 2px;
        text-transform: uppercase;
    }

    h1 {
        font-family: 'Orbitron', monospace !important;
        background: linear-gradient(90deg, #00ffaa 0%, #00bfff 50%, #00ffaa 100%);
        background-size: 200% auto;
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        animation: shimmer 3s linear infinite;
        font-weight: 900 !important;
        letter-spacing: 3px !important;
        text-transform: uppercase;
    }

    @keyframes shimmer {
        0%   { background-position: 0% center; }
        100% { background-position: 200% center; }
    }

    h2, h3 {
        font-family: 'Orbitron', monospace !important;
        color: #00ffaa !important;
        font-size: 0.85rem !important;
        letter-spacing: 2px;
        text-transform: uppercase;
    }

    [data-testid="stChatMessage"] {
        background: rgba(0, 8, 20, 0.9) !important;
        border: 1px solid rgba(0, 191, 255, 0.12);
        border-radius: 4px !important;
        padding: 16px !important;
        margin-bottom: 10px !important;
        transition: border-color 0.3s ease, box-shadow 0.3s ease;
    }

    [data-testid="stChatMessage"]:hover {
        border-color: rgba(0, 255, 170, 0.3);
        box-shadow: 0 0 20px rgba(0, 255, 170, 0.06);
    }

    [data-testid="stChatMessage"]:has([data-testid="stChatMessageAvatarUser"]) {
        border-left: 2px solid #00bfff;
        background: rgba(0, 191, 255, 0.04) !important;
    }

    [data-testid="stChatMessage"]:has([data-testid="stChatMessageAvatarAssistant"]) {
        border-left: 2px solid #00ffaa;
        background: rgba(0, 255, 170, 0.03) !important;
    }

    [data-testid="stChatInput"] {
        background: rgba(0, 8, 20, 0.95) !important;
        border: 1px solid rgba(0, 255, 170, 0.25) !important;
        border-radius: 4px !important;
        color: #00ffaa !important;
        font-family: 'Share Tech Mono', monospace !important;
    }

    [data-testid="stChatInput"]:focus-within {
        border-color: #00ffaa !important;
        box-shadow:
            0 0 0 1px rgba(0, 255, 170, 0.3),
            0 0 20px rgba(0, 255, 170, 0.1),
            0 0 40px rgba(0, 255, 170, 0.05) !important;
    }

    .stButton > button {
        background: transparent !important;
        border: 1px solid rgba(0, 255, 170, 0.3) !important;
        border-radius: 3px !important;
        color: #00ffaa !important;
        font-family: 'Orbitron', monospace !important;
        font-size: 0.7rem !important;
        font-weight: 600 !important;
        letter-spacing: 1.5px !important;
        text-transform: uppercase !important;
        transition: all 0.2s ease !important;
        position: relative;
        overflow: hidden;
    }

    .stButton > button:hover {
        background: rgba(0, 255, 170, 0.08) !important;
        border-color: #00ffaa !important;
        box-shadow: 0 0 10px rgba(0, 255, 170, 0.2),
                    0 0 30px rgba(0, 255, 170, 0.08) !important;
        transform: translateY(-1px);
        color: #ffffff !important;
    }

    [data-testid="stSidebar"] .stButton > button {
        font-size: 0.68rem !important;
        text-align: left !important;
        letter-spacing: 0.5px !important;
        border-color: rgba(0, 255, 170, 0.08) !important;
        color: #7ec8e3 !important;
        padding: 6px 10px !important;
    }

    [data-testid="stSidebar"] .stButton > button:hover {
        border-color: rgba(0, 255, 170, 0.3) !important;
        color: #00ffaa !important;
        background: rgba(0, 255, 170, 0.05) !important;
    }

    [data-testid="stFileUploader"] {
        background: rgba(0, 8, 20, 0.8) !important;
        border: 1px dashed rgba(0, 255, 170, 0.25) !important;
        border-radius: 4px !important;
    }

    [data-testid="stExpander"] {
        background: rgba(0, 8, 20, 0.8) !important;
        border: 1px solid rgba(0, 191, 255, 0.15) !important;
        border-radius: 4px !important;
    }

    [data-testid="stExpander"]:hover {
        border-color: rgba(0, 191, 255, 0.3) !important;
    }

    [data-testid="stRadio"] label {
        color: #7ec8e3 !important;
        font-family: 'Exo 2', sans-serif !important;
        font-size: 0.9rem !important;
    }

    [data-testid="stToggle"] label {
        color: #7ec8e3 !important;
        font-family: 'Exo 2', sans-serif !important;
    }

    hr {
        border: none !important;
        border-top: 1px solid rgba(0, 255, 170, 0.1) !important;
        box-shadow: 0 1px 8px rgba(0, 255, 170, 0.05);
    }

    code {
        font-family: 'Share Tech Mono', monospace !important;
        background: rgba(0, 255, 170, 0.08) !important;
        color: #00ffaa !important;
        border: 1px solid rgba(0, 255, 170, 0.2);
        border-radius: 2px;
        padding: 2px 6px;
    }

    [data-testid="stCaptionContainer"] p {
        color: #2a5a6a !important;
        font-family: 'Share Tech Mono', monospace !important;
        font-size: 0.75rem !important;
        letter-spacing: 1px;
    }

    ::-webkit-scrollbar       { width: 3px; }
    ::-webkit-scrollbar-track { background: transparent; }
    ::-webkit-scrollbar-thumb { background: rgba(0, 255, 170, 0.2); border-radius: 2px; }
    ::-webkit-scrollbar-thumb:hover { background: rgba(0, 255, 170, 0.5); }

    input, textarea { caret-color: #00ffaa !important; }
    ::selection     { background: rgba(0, 255, 170, 0.2); color: #ffffff; }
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
        "failed_files": {},              # file_id → error message (so a bad PDF isn't retried every rerun)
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


def _render_sources(sources: dict):
    if sources.get("query"):
        st.markdown(
            "<p style='font-family:Share Tech Mono,monospace;color:#2a5a6a;"
            "font-size:0.72rem;margin-bottom:8px;'>searched for: "
            f"{_esc(sources['query'])}</p>",
            unsafe_allow_html=True
        )

    if sources.get("rag"):
        st.markdown(
            "<p style='font-family:Share Tech Mono,monospace;color:#00ffaa;"
            "font-size:0.75rem;letter-spacing:2px;text-transform:uppercase;"
            "margin-bottom:6px;'>◈ From Uploaded Papers</p>",
            unsafe_allow_html=True
        )
        for c in sources["rag"]:
            page = f" · p. {_esc(c['page'])}" if c.get("page") else ""
            st.markdown(
                f"""<div style="background:rgba(0,255,170,0.05);
                border:1px solid rgba(0,255,170,0.2);
                border-left:2px solid #00ffaa;border-radius:3px;
                padding:6px 12px;margin:4px 0;
                font-family:'Share Tech Mono',monospace;
                font-size:0.78rem;color:#00ffaa;">
                📄 {_esc(c['source'])}{page}
                <span style="color:#1a5a4a;margin-left:12px;">
                    relevance: {_esc(c['relevance'])}
                </span></div>""",
                unsafe_allow_html=True
            )

    if sources.get("web"):
        st.markdown(
            "<p style='font-family:Share Tech Mono,monospace;color:#00bfff;"
            "font-size:0.75rem;letter-spacing:2px;text-transform:uppercase;"
            "margin:10px 0 6px 0;'>◈ From Live Web Search</p>",
            unsafe_allow_html=True
        )
        for r in sources["web"]:
            url = _safe_url(r.get("url", ""))
            if not url:
                continue
            st.markdown(
                f"""<div style="background:rgba(0,191,255,0.04);
                border:1px solid rgba(0,191,255,0.15);
                border-left:2px solid #00bfff;border-radius:3px;
                padding:6px 12px;margin:4px 0;font-size:0.82rem;">
                🔗 <a href="{_esc(url)}" target="_blank" rel="noopener noreferrer"
                style="color:#00bfff;text-decoration:none;
                font-family:'Exo 2',sans-serif;font-weight:500;">
                {_esc(r['title'])}</a></div>""",
                unsafe_allow_html=True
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
            st.error(f"❌ {name}: {failed[file_id]}")
            continue
        with st.spinner(f"Indexing {name}…"):
            try:
                n = store.add_pdf(name, data, file_id=file_id)
                st.success(f"✅ {name} — {n} chunks indexed")
            except Exception as e:
                logger.exception("Indexing failed for %s", name)
                failed[file_id] = str(e)
                st.error(f"❌ {name}: {e}")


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

        search_query = rewrite_followup(prompt, previous)
        sources["query"] = search_query

        try:
            rag_chunks = store.search(search_query)
        except Exception:
            logger.exception("Paper retrieval failed")
            return SEARCH_FAILED_MESSAGE, sources, notes

        if not rag_chunks:                          # not about the uploaded papers → refuse
            return OFF_TOPIC_MESSAGE, sources, notes

        if use_web:                                 # only for on-topic questions
            try:
                web_results = web_search(search_query)
            except WebSearchError:
                notes.append("⚠️ Live web search is unavailable right now — answered from your papers only.")

    sources = {"rag": rag_chunks, "web": web_results, "query": search_query}
    system_prompt = build_system_prompt(mode, rag_chunks, web_results)
    response = get_chat_response(chat_model, st.session_state.messages, system_prompt)
    return response, sources, notes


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


def instructions_page():
    st.title("🧠 ResearchMind — Setup Guide")
    st.markdown("""
## What is ResearchMind?
An AI research assistant that:
- Lets you upload multiple research PDFs and chat across all of them
- Adds live web context to questions about your papers (it never answers unrelated questions)
- Switches between Concise and Detailed response modes
- Shows exactly which paper (and page) or web page answered your question

## How to Use
1. Go to the **Chat** page
2. Upload research PDFs in the sidebar
3. Toggle **Live Web Search** on/off
4. Pick **Concise** or **Detailed** mode
5. Ask your research questions!

Your uploaded papers and chats are private to you. Chat history is tied to this page's link —
bookmark it to come back to your chats.

---
Ready? → Navigate to **Chat** in the sidebar!
""")


def chat_page():
    user_id = get_user_id()
    store: VectorStore = st.session_state.vector_store

    # ── Sidebar ────────────────────────────────────────────────────────────
    with st.sidebar:
        st.header("⚙️ Settings")

        mode = st.radio(
            "Response Mode",
            ["concise", "detailed"],
            format_func=lambda x: "Concise" if x == "concise" else "Detailed",
        )

        use_web = st.toggle("🌐 Live Web Search", value=True)
        st.caption("Adds web context to questions about your papers.")

        st.divider()
        if st.button("New Chat", use_container_width=True):
            # every turn is already saved, so starting fresh just clears the screen
            st.session_state.messages = []
            st.session_state.active_session_id = None
            st.rerun()

        st.divider()
        st.header("📄 Upload Documents")

        uploaded_files = st.file_uploader(
            "Drop PDFs here", type=["pdf"], accept_multiple_files=True
        )
        sync_uploaded_files(uploaded_files)

        indexed = store.indexed_files()
        if indexed:
            st.divider()
            st.markdown("**Indexed Papers:**")
            for name in indexed:
                st.markdown(
                    f"""<div style="background:rgba(0,255,170,0.05);
                    border:1px solid rgba(0,255,170,0.2);
                    border-left:2px solid #00ffaa;border-radius:3px;
                    padding:6px 10px;margin:3px 0;font-size:0.78rem;
                    color:#00ffaa;font-family:'Share Tech Mono',monospace;">
                    📄 {_esc(name)}</div>""",
                    unsafe_allow_html=True
                )

        st.divider()
        st.header("🕘 Chat History")
        st.caption("Private to this link — bookmark it to keep your chats.")

        try:
            sessions = history.load_all_sessions(user_id)
        except Exception:
            logger.exception("Loading chat history failed")
            sessions = []
            st.warning("Couldn't load chat history.")

        if sessions:
            for s in sessions:
                col1, col2 = st.columns([5, 1])
                with col1:
                    if st.button(
                        f"💬 {s['title']}\n_{s['timestamp']}_",
                        key=f"load_{s['id']}",
                        use_container_width=True
                    ):
                        st.session_state.messages = history.load_session_messages(user_id, s["id"])
                        st.session_state.active_session_id = s["id"]
                        st.rerun()
                with col2:
                    if st.button("🗑", key=f"del_{s['id']}"):
                        history.delete_session(user_id, s["id"])
                        if st.session_state.active_session_id == s["id"]:
                            st.session_state.active_session_id = None
                        st.rerun()

            st.divider()
            if st.button("Clear All History", use_container_width=True):
                history.delete_all_sessions(user_id)
                st.session_state.active_session_id = None
                st.rerun()
        else:
            st.caption("No saved chats yet.")

    # ── Hero Header ────────────────────────────────────────────────────────
    st.markdown("""
        <div style="text-align:center;padding:2.5rem 0 1rem 0;">
            <div style="font-family:'Orbitron',monospace;font-size:0.75rem;
                letter-spacing:6px;color:#00ffaa;text-transform:uppercase;
                margin-bottom:1rem;opacity:0.7;">
                ◈ AI RESEARCH ASSISTANT ◈
            </div>
            <h1 style="margin:0;font-size:3.2rem;letter-spacing:6px;">
                RESEARCHMIND
            </h1>
            <p style="color:#2a5a6a;font-size:0.85rem;margin-top:0.8rem;
                font-family:'Share Tech Mono',monospace;letter-spacing:2px;">
                UPLOAD · RETRIEVE · SYNTHESIZE · CITE
            </p>
        </div>
        <div style="height:1px;
            background:linear-gradient(90deg,transparent,#00ffaa,#00bfff,transparent);
            margin-bottom:1.5rem;box-shadow:0 0 10px rgba(0,255,170,0.3);">
        </div>
    """, unsafe_allow_html=True)

    # ── Render conversation ────────────────────────────────────────────────
    for message in st.session_state.messages:
        with st.chat_message(message["role"]):
            st.markdown(message["content"])
            sources = message.get("sources") or {}
            if sources.get("rag") or sources.get("web"):
                with st.expander("📚 Sources Used"):
                    _render_sources(sources)

    # ── Empty state ────────────────────────────────────────────────────────
    if not st.session_state.messages:
        st.markdown("""
            <div style="text-align:center;padding:5rem 2rem;
                font-family:'Share Tech Mono',monospace;">
                <div style="font-size:2.5rem;margin-bottom:1.5rem;
                    filter:drop-shadow(0 0 12px rgba(0,255,170,0.4));">◈</div>
                <p style="font-size:0.9rem;color:#00ffaa;letter-spacing:3px;
                    text-transform:uppercase;margin-bottom:0.5rem;">
                    System Ready
                </p>
                <p style="font-size:0.75rem;color:#1a3a4a;letter-spacing:2px;
                    text-transform:uppercase;">
                    Upload a paper or ask a question to initialize
                </p>
            </div>
        """, unsafe_allow_html=True)

    # ── Chat input ─────────────────────────────────────────────────────────
    if prompt := st.chat_input("Hi! Ask anything about your research…"):
        st.session_state.messages.append({"role": "user", "content": prompt})
        with st.chat_message("user"):
            st.markdown(prompt)

        with st.chat_message("assistant"):
            try:
                with st.spinner("🔍 Researching…"):
                    response, sources, notes = answer(prompt, mode, use_web)
            except Exception as e:
                logger.exception("Answer generation failed")
                # don't keep a question with no answer, and never store the error as an AI reply
                st.session_state.messages.pop()
                st.error(f"Sorry, I couldn't generate an answer: {e}")
                st.stop()

            st.markdown(response)
            for note in notes:
                st.caption(note)
            if sources["rag"] or sources["web"]:
                with st.expander("📚 Sources Used"):
                    _render_sources(sources)

        st.session_state.messages.append({
            "role":    "assistant",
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
            st.caption("⚠️ This chat couldn't be saved to history.")


def main():
    st.set_page_config(
        page_title="ResearchMind",
        page_icon="🧠",
        layout="wide",
        initial_sidebar_state="expanded",
        menu_items={}
    )

    apply_custom_css()
    init_state()

    with st.sidebar:
        st.title("🧠 ResearchMind")
        page = st.radio("Navigate", ["Chat", "Instructions"], index=0)

    if page == "Instructions":
        instructions_page()
    else:
        chat_page()


if __name__ == "__main__":
    main()