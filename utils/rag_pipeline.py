"""
RAG pipeline: PDF → pages → sentence-aware chunks → BGE embeddings → FAISS.

Each user gets their own VectorStore (kept in st.session_state by app.py),
so one visitor's papers are never searchable by another visitor.
"""
import hashlib
import io
import logging
import re

import faiss
import numpy as np
import pymupdf  # PyMuPDF

from config.config import (
    CHUNK_OVERLAP,
    CHUNK_SIZE,
    MIN_CHUNK_CHARS,
    MIN_RELEVANCE,
    TOP_K_RESULTS,
)
from models.embeddings import embed_texts

logger = logging.getLogger(__name__)


# ── PDF extraction ─────────────────────────────────────────────────────────

def file_fingerprint(data: bytes) -> str:
    """Content hash — identifies a file by its bytes, not its name."""
    return hashlib.sha256(data).hexdigest()


def _ocr_page(page) -> str:
    """OCR fallback for scanned pages. Needs `pytesseract` + the Tesseract binary; skipped if missing."""
    try:
        import pytesseract
        from PIL import Image
    except ImportError:
        return ""
    try:
        pix = page.get_pixmap(dpi=200)
        img = Image.open(io.BytesIO(pix.tobytes("png")))
        return pytesseract.image_to_string(img)
    except Exception as e:
        logger.warning("OCR failed on page %s: %s", page.number + 1, e)
        return ""


def _clean(text: str) -> str:
    """Undo PDF line-wrapping so sentences are continuous."""
    text = re.sub(r"(\w)-\n(\w)", r"\1\2", text)        # re-join words hyphenated across lines
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{2,}", "\n\n", text)              # keep paragraph breaks
    text = re.sub(r"(?<!\n)\n(?!\n)", " ", text)        # single line breaks → spaces
    return text.strip()


def extract_pages(data: bytes) -> list[tuple[int, str]]:
    """
    Returns [(page_number, text), ...] with 1-based page numbers.
    Per page: normal text layer → block-level text → OCR.
    """
    try:
        doc = pymupdf.open(stream=data, filetype="pdf")
    except Exception as e:
        raise ValueError(f"Could not open PDF: {e}") from e

    pages = []
    with doc:
        for page_no, page in enumerate(doc, start=1):
            text = page.get_text("text").strip()
            if not text:
                blocks = page.get_text("blocks")
                text = " ".join(b[4] for b in blocks if b[6] == 0).strip()   # b[6] == 0 → text block
            if not text:
                text = _ocr_page(page).strip()
            if text:
                pages.append((page_no, _clean(text)))

    if not pages:
        raise ValueError(
            "No text could be extracted — the PDF looks scanned/image-only. "
            "Use a text-based PDF (e.g. from arXiv) or install Tesseract for OCR."
        )
    return pages


# ── Chunking ───────────────────────────────────────────────────────────────

_SENTENCE_END = re.compile(r"(?<=[.!?])\s+|\n\n+")


def _split_long(sentence: str, limit: int) -> list[str]:
    """Hard-splits a sentence longer than `limit` at word boundaries."""
    pieces = []
    while len(sentence) > limit:
        cut = sentence.rfind(" ", 0, limit)
        if cut <= 0:
            cut = limit
        pieces.append(sentence[:cut].strip())
        sentence = sentence[cut:].strip()
    if sentence:
        pieces.append(sentence)
    return pieces


def chunk_text(text: str, chunk_size: int = CHUNK_SIZE, overlap: int = CHUNK_OVERLAP) -> list[str]:
    """
    Packs whole sentences into chunks of at most `chunk_size` characters.
    The last sentences of each chunk (up to `overlap` characters) are repeated
    at the start of the next one, so context at the boundary isn't lost.
    Unlike fixed character windows, this never cuts a word or sentence in half.
    """
    sentences = []
    for s in _SENTENCE_END.split(text):
        s = s.strip()
        if s:
            sentences.extend(_split_long(s, chunk_size))

    chunks, current, current_len = [], [], 0
    for sentence in sentences:
        if current and current_len + len(sentence) + 1 > chunk_size:
            chunks.append(" ".join(current))
            # carry trailing sentences into the next chunk as overlap
            carry, carry_len = [], 0
            for prev in reversed(current):
                if carry_len + len(prev) + 1 > overlap:
                    break
                carry.insert(0, prev)
                carry_len += len(prev) + 1
            current, current_len = carry, carry_len
        current.append(sentence)
        current_len += len(sentence) + 1

    if current:
        chunks.append(" ".join(current))

    return [c for c in chunks if len(c) >= MIN_CHUNK_CHARS]


# ── Vector store ───────────────────────────────────────────────────────────

class VectorStore:
    """
    In-memory FAISS index for ONE user.

    FAISS only stores vectors, so `entries[i]` holds the text/source/page for
    FAISS row i. The raw vectors are kept too, so a removed file can be
    dropped by rebuilding the index from the remaining rows.
    """

    def __init__(self):
        self.index: faiss.IndexFlatIP | None = None   # exact search; inner product == cosine on unit vectors
        self.entries: list[dict] = []
        self.files: dict[str, dict] = {}             # file_id → {"name", "chunks"}
        self._vectors: np.ndarray | None = None

    # -- indexing --
    def add_pdf(self, name: str, data: bytes, file_id: str | None = None) -> int:
        """Indexes a PDF. Returns the number of chunks added (0 if this exact file is already indexed)."""
        file_id = file_id or file_fingerprint(data)
        if file_id in self.files:
            return 0

        entries = [
            {"text": chunk, "source": name, "page": page_no, "file_id": file_id}
            for page_no, page_text in extract_pages(data)
            for chunk in chunk_text(page_text)
        ]
        if not entries:
            raise ValueError("The PDF has text, but none of it formed a usable chunk.")

        vectors = embed_texts([e["text"] for e in entries])
        self._append(vectors, entries)
        self.files[file_id] = {"name": name, "chunks": len(entries)}
        logger.info("Indexed %s: %d chunks", name, len(entries))
        return len(entries)

    def _append(self, vectors: np.ndarray, entries: list[dict]) -> None:
        if self.index is None:
            self.index = faiss.IndexFlatIP(vectors.shape[1])   # dimension taken from the real embeddings
        self.index.add(vectors)
        self._vectors = vectors if self._vectors is None else np.vstack([self._vectors, vectors])
        self.entries.extend(entries)

    def remove_file(self, file_id: str) -> None:
        """Removes every chunk of a file and rebuilds the index from what's left."""
        if file_id not in self.files:
            return
        keep = [i for i, e in enumerate(self.entries) if e["file_id"] != file_id]
        del self.files[file_id]
        self.entries = [self.entries[i] for i in keep]
        if keep:
            self._vectors = self._vectors[keep]
            self.index = faiss.IndexFlatIP(self._vectors.shape[1])
            self.index.add(self._vectors)
        else:
            self.index, self._vectors = None, None

    # -- retrieval --
    def search(self, query: str, k: int = TOP_K_RESULTS, min_score: float = MIN_RELEVANCE) -> list[dict]:
        """
        Returns up to k chunks with cosine similarity ≥ min_score, best first.
        An empty list means "the papers don't cover this" — that is intended,
        it stops irrelevant text from being forced into the prompt.
        """
        if self.index is None or self.index.ntotal == 0:
            return []

        query_vector = embed_texts([query], is_query=True)
        scores, ids = self.index.search(query_vector, min(k, self.index.ntotal))

        results = []
        for score, i in zip(scores[0], ids[0], strict=True):
            if i < 0 or score < min_score:      # -1 = empty FAISS slot
                continue
            e = self.entries[i]
            results.append({
                "text":      e["text"],
                "source":    e["source"],
                "page":      e["page"],
                "relevance": round(float(score), 3),
            })
        return results

    def get_overview_chunks(self, max_chunks: int = 8) -> list[dict]:
        """
        Returns representative chunks across uploaded files for document-level
        overview/summary questions (or all chunks when total chunks <= max_chunks).
        """
        if not self.entries or max_chunks <= 0:
            return []

        if len(self.entries) <= max_chunks:
            selected = self.entries
        else:
            by_file: dict[str, list[dict]] = {}
            for entry in self.entries:
                by_file.setdefault(entry["file_id"], []).append(entry)

            # Take chunks in round-robin order starting from page 1 of each file
            selected = []
            queues = [list(chunks) for chunks in by_file.values()]
            while len(selected) < max_chunks and any(queues):
                for q in queues:
                    if q and len(selected) < max_chunks:
                        selected.append(q.pop(0))

        return [
            {
                "text": e["text"],
                "source": e["source"],
                "page": e["page"],
                "relevance": None,
            }
            for e in selected
        ]

    def indexed_files(self) -> list[str]:
        return [f["name"] for f in self.files.values()]
