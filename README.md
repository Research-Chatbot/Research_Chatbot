# ResearchMind — Grounded AI Research Assistant

> An enterprise-ready, citation-verified RAG assistant that lets users upload PDF documents and receive grounded, page-cited answers backed by per-user vector search and optional live web context.
**Live demo:** https://research-assistant-lmspmjzzoa-el.a.run.app
---

## Features

- **Multi-PDF Ingestion** — Parses text-based PDFs page-by-page with [PyMuPDF](https://pymupdf.readthedocs.io/) (with block extraction and optional Tesseract OCR fallback for scanned pages) and deduplicates uploads by SHA-256 content hash.
- **Sentence-Aware RAG Pipeline** — Splits documents into overlapping sentence-boundary chunks, embeds them with `BAAI/bge-small-en-v1.5`, and indexes them in a per-user in-memory FAISS (`IndexFlatIP`) store.
- **Hallucination & Scope Guardrails** — Enforces a cosine similarity threshold (`MIN_RELEVANCE`); off-topic questions are refused before calling the LLM or web search, and system prompts prevent prompt injection from document text.
- **Follow-Up & Overview Routing** — Detects small talk (bypassing search), routes document-overview/summary questions directly to representative opening chunks (`get_overview_chunks`), and rewrites conversational follow-ups into standalone search queries using `openai/gpt-oss-20b`.
- **Hybrid Live Web Context** — Optionally enriches on-topic answers with DuckDuckGo (`ddgs`) results while keeping uploaded documents as the primary source of truth.
- **Concise & Detailed Modes** — Switch between sharp 2–3 sentence answers and thorough explanations with inline `(Source: filename.pdf, p. X)` citations and expandable provenance cards.
- **Per-User Isolation & Persistence** — Isolates both in-memory vector indexes and SQLite chat history (`?uid=...`) per user session.
- **Production & Cloud Run Ready** — Non-root Docker image with CPU-only PyTorch, pre-cached embeddings, `/_stcore/health` readiness checks, Secret Manager integration, and keyless GitHub Actions CI/CD via Workload Identity Federation.

---

## Architecture

```mermaid
flowchart TD
    U["User Browser (Streamlit UI)"] -->|"Upload PDFs"| P["PyMuPDF + Optional OCR"]
    P -->|"Sentence Chunks"| E["BGE-small Embeddings"]
    E -->|"L2-Normalized Vectors"| F["Per-User FAISS Index"]

    U -->|"Ask Question"| Q{"Small Talk?"}
    Q -->|"Yes"| L["Groq LLM (openai/gpt-oss-120b)"]
    Q -->|"No"| O{"Overview Query?"}
    O -->|"Yes"| OC["Sample Opening/Overview Chunks"]
    OC --> L
    O -->|"No"| R["Follow-Up Rewriter (openai/gpt-oss-20b)"]
    R -->|"Query + BGE Prefix"| F
    F -->|"Top-K Chunks >= MIN_RELEVANCE"| G{"Relevant Chunks Found?"}
    G -->|"No"| X["Refuse Off-Topic Query"]
    G -->|"Yes & Web Enabled"| W["DuckDuckGo Live Search"]
    G -->|"Yes & Web Disabled"| L
    W --> L
    L -->|"Grounded Answer + Citations"| U
    U <-->|"Isolated by uid"| S[("SQLite Chat History")]
```

---

## Tech Stack

| Component | Technology |
|---|---|
| **Frontend / App Server** | Streamlit (`>=1.40`) |
| **Primary Answer LLM** | Groq `openai/gpt-oss-120b` via `langchain-groq` |
| **Query Rewrite LLM** | Groq `openai/gpt-oss-20b` |
| **Embeddings** | `BAAI/bge-small-en-v1.5` (`sentence-transformers`) |
| **Vector Store** | FAISS (`faiss-cpu`, `IndexFlatIP`) |
| **PDF Parsing** | PyMuPDF (`pymupdf`) + optional `pytesseract` OCR |
| **Web Search** | DuckDuckGo (`ddgs`, no API key required) |
| **Persistence** | SQLite (isolated per `user_id`) |
| **Container & Cloud** | Docker (non-root, CPU PyTorch) + Google Cloud Run |
| **CI/CD** | GitHub Actions (`ruff`, `pytest`, Workload Identity Federation) |

---

## Project Structure

```text
Research_Chatbot/
├── .github/
│   └── workflows/
│       ├── ci.yml                # Lint (ruff), unit/smoke tests (pytest), PR Docker check
│       └── deploy.yml            # Build via Cloud Build, push to Artifact Registry, deploy & verify Cloud Run
├── .streamlit/
│   └── config.toml               # Streamlit server, XSRF/CORS, upload limits, and dark theme
├── config/
│   └── config.py                 # Env & Streamlit secret configuration loader
├── docs/
│   └── GCP_DEPLOYMENT_GUIDE.md   # Beginner-friendly GCP Cloud Run guide (what & why)
├── models/
│   ├── embeddings.py             # Cached BGE embedding loader and query-prefixed encoder
│   └── llm.py                    # Groq answer & query-rewrite model factories
├── tests/                        # Offline pytest suite (mocked LLMs & fake embeddings)
├── utils/
│   ├── chat_history.py           # User-isolated SQLite session persistence
│   ├── prompt.py                 # Grounded system prompt builder
│   ├── query.py                  # Small-talk detector & follow-up query rewriter
│   ├── rag_pipeline.py           # PDF parsing, sentence chunking, per-user FAISS store
│   └── web_search.py             # DuckDuckGo wrapper with safe URL filtering
├── app.py                        # Main Streamlit application
├── Dockerfile                    # Non-root Cloud Run container image
├── .dockerignore
├── .env.example                  # Documented environment variable template
├── .gitignore
├── .python-version
├── pyproject.toml                # Project metadata, pytest, and ruff configuration
└── requirements.txt
```

---

## Local Development Setup

### 1. Clone and create a virtual environment

```bash
git clone <your-repo-url>
cd Research_Chatbot

python -m venv .venv
# Windows (PowerShell)
.venv\Scripts\Activate.ps1
# macOS / Linux
source .venv/bin/activate
```

### 2. Install dependencies

```bash
pip install --upgrade pip
pip install -r requirements.txt
```

*(Optional for scanned PDFs)* Install `pytesseract>=0.3.10` and the system `tesseract` binary.

### 3. Configure environment variables

Copy `.env.example` to `.env` and add your Groq API key (free keys are available at [console.groq.com/keys](https://console.groq.com/keys)):

```bash
cp .env.example .env
```

```env
GROQ_API_KEY=your_groq_api_key_here
```

### 4. Run the application

```bash
streamlit run app.py
```

The app will start on `http://localhost:8080` (configured in `.streamlit/config.toml`).

---

## Testing & Linting

Run the offline test suite (uses a deterministic bag-of-words stand-in embedder and mocked LLMs — no API key or model download required):

```bash
pytest -v
```

Run linting with Ruff:

```bash
pip install "ruff>=0.8.0"
ruff check .
```

---

## Deploying to Google Cloud Run (CI/CD)

> **New to Google Cloud?** Follow the step-by-step **[GCP Deployment Guide](docs/GCP_DEPLOYMENT_GUIDE.md)** — it walks through setting up GCP in the **Google Cloud Console** (plus optional `gcloud` terminal commands), explains every GCP service and why each step is required, and shows how to deploy directly from **GitHub Actions**.

This repository includes portable GitHub Actions workflows (`.github/workflows/ci.yml` and `.github/workflows/deploy.yml`) that build images with **Google Cloud Build**, store them in **Artifact Registry**, and deploy to **Google Cloud Run** using **Workload Identity Federation (keyless OIDC authentication)** and **Secret Manager**.

### 1. One-Time GCP Setup

Complete the one-time setup in the **Google Cloud Console** (or optionally via `gcloud` terminal) following **[docs/GCP_DEPLOYMENT_GUIDE.md](docs/GCP_DEPLOYMENT_GUIDE.md)**:
1. Enable `run.googleapis.com`, `cloudbuild.googleapis.com`, `artifactregistry.googleapis.com`, `secretmanager.googleapis.com`, `iam.googleapis.com`, `iamcredentials.googleapis.com`, and `sts.googleapis.com`.
2. Create an **Artifact Registry** Docker repository (with a cleanup policy).
3. Store `GROQ_API_KEY` in **Secret Manager** (`groq-api-key`) and grant `roles/secretmanager.secretAccessor` to a dedicated runtime service account.
4. Create a deployer service account (`roles/run.admin`, `roles/artifactregistry.repoAdmin`, `roles/cloudbuild.builds.editor`, `roles/cloudbuild.builds.builder`, `roles/storage.admin`, `roles/serviceusage.serviceUsageConsumer`, `roles/iam.serviceAccountUser`) and bind it to your GitHub repository via **Workload Identity Federation**.

### 2. Configure GitHub Repository Variables & Secrets

In your GitHub repository go to **Settings -> Secrets and variables -> Actions**:

#### Repository Variables (Required & Optional)

| Variable | Required | Default | Description |
|---|---|---|---|
| `GCP_PROJECT_ID` | **Yes** | — | Target GCP Project ID |
| `GCP_WORKLOAD_IDENTITY_PROVIDER` | **Yes** | — | Full WIF provider resource path (`projects/.../providers/github-actions-provider`) |
| `GCP_SERVICE_ACCOUNT` | **Yes** | — | Deployer SA email (`sa-github-deployer@<PROJECT_ID>.iam.gserviceaccount.com`) |
| `GCP_REGION` | No | `us-central1` | Cloud Run & Artifact Registry region |
| `GCP_REPOSITORY` | No | `research-assistant` | Artifact Registry repository ID |
| `GCP_SERVICE_NAME` | No | `research-assistant` | Cloud Run service name |
| `GCP_RUNTIME_SERVICE_ACCOUNT` | No | Cloud Run default | Dedicated runtime SA (`sa-research-runtime@<PROJECT_ID>.iam.gserviceaccount.com`) |
| `GCP_GROQ_SECRET_NAME` | No | `groq-api-key` | Secret Manager secret name holding `GROQ_API_KEY` |
| `GCP_ALLOW_UNAUTHENTICATED` | No | `true` | Set to `false` to require IAM authentication |

#### Repository Secrets (Fallback Only)

- `GROQ_API_KEY`: Only needed if you skip GCP Secret Manager and do not set `GCP_GROQ_SECRET_NAME`. Using GCP Secret Manager is strongly recommended.

### 3. Deploy

Push to `main` or manually trigger **Actions -> Deploy to Cloud Run -> Run workflow**. The pipeline runs `ruff` + `pytest`, builds and pushes the image to Artifact Registry via Google Cloud Build (`gcloud builds submit`), deploys to Cloud Run with `--cpu-boost` and `--session-affinity`, checks `/_stcore/health`, and outputs the live URL in the workflow summary.

---

## Cloud Run Production Notes

- **Session Affinity:** `deploy.yml` enables `--session-affinity` so Streamlit WebSocket connections and per-session `st.session_state` (`VectorStore`) stay pinned to the same container instance during active sessions.
- **Ephemeral State:** Cloud Run container filesystems are ephemeral. SQLite chat history (`/app/data/chat_history.db`) and in-memory FAISS indexes reset when an instance scales to zero or is replaced. For durable multi-instance persistence in larger deployments, back chat history with Cloud SQL / Firestore and vectors with pgvector / Qdrant / Vertex AI Vector Search.
- **Cost Controls:** Configured with `--min-instances 0` (scale to zero when idle) and `--max-instances 2` (`2Gi` RAM, `1 vCPU`, `--cpu-boost`).

---

## Environment Variables Reference

| Variable | Default | Description |
|---|---|---|
| `GROQ_API_KEY` | *(required)* | Groq API key for LLM inference |
| `APP_ENV` | `development` | Runtime environment (`development` / `production`) |
| `LOG_LEVEL` | `INFO` | Logging verbosity (`DEBUG`, `INFO`, `WARNING`, `ERROR`) |
| `CHAT_HISTORY_DB_PATH` | `./chat_history.db` | SQLite database file path (`/app/data/chat_history.db` in Docker) |
| `GROQ_MODEL` | `openai/gpt-oss-120b` | Primary Groq model for grounded answers |
| `GROQ_REWRITE_MODEL` | `openai/gpt-oss-20b` | Groq model for rewriting follow-up queries |
| `GROQ_REASONING_EFFORT` | `low` | Reasoning effort for `openai/gpt-oss-*` models |
| `EMBEDDING_MODEL` | `BAAI/bge-small-en-v1.5` | HuggingFace embedding model ID |
| `BGE_QUERY_PREFIX` | `Represent this sentence for searching relevant passages: ` | Query instruction prefix for asymmetric BGE retrieval |
| `CHUNK_SIZE` | `800` | Maximum characters per sentence-aware chunk |
| `CHUNK_OVERLAP` | `150` | Trailing characters carried across adjacent chunks |
| `MIN_CHUNK_CHARS` | `100` | Minimum chunk size retained after filtering |
| `TOP_K_RESULTS` | `4` | Maximum chunks retrieved per query |
| `MIN_RELEVANCE` | `0.6` | Cosine similarity threshold for accepting retrieved chunks |
| `MAX_HISTORY_MESSAGES` | `10` | Maximum recent turns passed to the answer model |
| `WEB_RESULTS` | `3` | Maximum DuckDuckGo results fetched per on-topic query |

---

## Author

**Toshima Jaiswal**
