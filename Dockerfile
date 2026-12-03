# syntax=docker/dockerfile:1

FROM python:3.11-slim

ARG PRELOAD_EMBEDDING_MODEL=true
ARG EMBEDDING_MODEL=BAAI/bge-small-en-v1.5

WORKDIR /app

ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    HF_HOME=/app/.cache/huggingface \
    STREAMLIT_BROWSER_GATHER_USAGE_STATS=false \
    APP_ENV=production \
    CHAT_HISTORY_DB_PATH=/app/data/chat_history.db \
    PORT=8080

# libgomp1 is required by faiss-cpu / PyTorch OpenMP runtime on Debian slim.
# To enable OCR for scanned PDFs, add `tesseract-ocr` to apt-get install
# and uncomment `pytesseract` in requirements.txt.
RUN apt-get update && apt-get install -y --no-install-recommends \
    libgomp1 \
    && rm -rf /var/lib/apt/lists/*

# Install CPU-only PyTorch first so sentence-transformers does not pull multi-GB CUDA wheels
COPY requirements.txt .
RUN pip install --no-cache-dir --index-url https://download.pytorch.org/whl/cpu torch && \
    pip install --no-cache-dir -r requirements.txt

# Create non-root user and writable directories for runtime state and model cache
RUN groupadd --gid 1000 appuser && \
    useradd --uid 1000 --gid 1000 --create-home --shell /bin/bash appuser && \
    mkdir -p /app/data /app/.cache/huggingface && \
    chown -R appuser:appuser /app

USER appuser

# Pre-bake the default embedding model so Cloud Run cold starts avoid HuggingFace downloads
RUN if [ "$PRELOAD_EMBEDDING_MODEL" = "true" ]; then \
      python -c "from sentence_transformers import SentenceTransformer; SentenceTransformer('${EMBEDDING_MODEL}')"; \
    fi

COPY --chown=appuser:appuser .streamlit ./.streamlit
COPY --chown=appuser:appuser config ./config
COPY --chown=appuser:appuser models ./models
COPY --chown=appuser:appuser utils ./utils
COPY --chown=appuser:appuser app.py .

EXPOSE 8080

HEALTHCHECK --interval=30s --timeout=10s --start-period=30s --retries=3 \
    CMD python -c "import os, urllib.request; port = os.getenv('PORT', '8080'); urllib.request.urlopen(f'http://127.0.0.1:{port}/_stcore/health', timeout=5)" || exit 1

CMD ["sh", "-c", "exec streamlit run app.py --server.port=${PORT:-8080} --server.address=0.0.0.0 --server.headless=true --server.fileWatcherType=none"]
