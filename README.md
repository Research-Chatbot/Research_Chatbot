# 🧠 ResearchMind — AI Research Assistant

> An intelligent research chatbot that lets you upload academic papers and get cited, accurate answers powered by RAG and live web search.

🔗 **Live Demo**: [research-chatbot-toshima2612.streamlit.app](https://research-chatbot-toshima2612.streamlit.app)

---

## Features

- **Upload any PDF** — research papers, textbooks, reports, legal docs
- **RAG-powered answers** — retrieves the most relevant chunks from your documents
- **Live Web Search** — DuckDuckGo integration for real-time results
- **Concise mode** — 2-3 sentence sharp answers
- **Detailed mode** — in-depth paragraph explanations with citations
- **Source transparency** — see exactly which paper (and page) or URL answered your question
- **Follow-up aware** — follow-ups like "explain that more" are rewritten into standalone search queries
- **Private per user** — your uploaded papers and chat history are visible only to you
- **Chat history** — saved automatically, reload any past conversation (with its sources)

---

## 🛠 Tech Stack

| Component | Tool |
|---|---|
| LLM | Groq `openai/gpt-oss-120b` (answers) + `openai/gpt-oss-20b` (query rewriting) |
| Embeddings | `BAAI/bge-small-en-v1.5` |
| Vector DB | FAISS |
| PDF Parsing | PyMuPDF|
| Web Search | DuckDuckGo (no API key needed) |
| Frontend | Streamlit |
| Chat History | SQLite |

---

## Run Locally

**1. Clone the repository**
```bash
git clone https://github.com/toshimajaiswal/Research_Chatbot.git
cd Research_Chatbot
```

**2. Create virtual environment**
```bash
python -m venv venv
venv\Scripts\activate      # Windows
source venv/bin/activate   # Mac/Linux
```

**3. Install dependencies**
```bash
pip install -r requirements.txt
```

**4. Add your API key**

Create a `.env` file in the project root:
```
GROQ_API_KEY=your_groq_key_here
```
Get a free key at [console.groq.com/keys](https://console.groq.com/keys)

**5. Run the app**
```bash
streamlit run app.py
```

---

## Project Structure
```
Research_Chatbot/
├── app.py                  # Main Streamlit application
├── requirements.txt
├── .gitignore
├── config/
│   └── config.py           # API keys and model settings
├── models/
│   ├── llm.py              # Groq LLM setup (answer + rewrite models)
│   └── embeddings.py       # BGE embedding model
└── utils/
    ├── rag_pipeline.py     # PDF parsing, chunking, per-user FAISS VectorStore
    ├── query.py            # Small-talk detection + follow-up query rewriting
    ├── web_search.py       # DuckDuckGo search
    ├── prompt.py           # System prompt builder
    ├── chat_history.py     # SQLite chat history (isolated per user)
    └── __init__.py
tests/                      # pytest suite (no API key or model download needed)
```

---

## API Keys Required

| Key | Source | Free? |
|---|---|---|
| `GROQ_API_KEY` | [console.groq.com/keys](https://console.groq.com/keys) |  Yes |

---

## ⚙️ How It Works
```
User uploads PDF
      ↓
PyMuPDF extracts text page by page → sentence-aware chunks (with page numbers)
      → BGE embeddings → the user's own FAISS index
      ↓
User asks a question
      ↓
Small talk? → answer directly, no search
Follow-up?  → rewritten into a standalone query
      ↓
Query embedded (BGE query prefix) → FAISS returns top-4 chunks above a relevance threshold
      ↓
DuckDuckGo fetches live web results (if enabled)
      ↓
Groq LLM generates a grounded, cited answer
      ↓
Sources displayed to user
```

---

## Run the tests

```bash
pytest
```
The tests use a stand-in embedder and mocked LLM, so they run offline in a few seconds.

---

## Notes

- Works with **any PDF** in any domain — not limited to AI/research papers
- For best results, upload text-based PDFs (downloaded from arXiv, not scanned)
- The free Groq tier has daily token limits — use concise mode for longer sessions
- Chat history is private to your link (`?uid=...` in the URL) — bookmark it to come back to your chats
- Chat history resets if the app is restarted on Streamlit Cloud
- If Groq retires a model, set `GROQ_MODEL` / `GROQ_REWRITE_MODEL` in `.env` or Streamlit secrets — no code change needed
- Scanned PDFs need OCR: `pip install pytesseract` plus the Tesseract program (on Streamlit Cloud add `tesseract-ocr` to `packages.txt`)

---

## Author

**Toshima Jaiswal**
