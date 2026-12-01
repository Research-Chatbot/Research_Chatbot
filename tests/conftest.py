import hashlib
import re
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))


def fake_embed(texts, is_query=False):
    """
    Deterministic stand-in for BGE so tests run without downloading the model:
    a hashed bag-of-words vector, L2-normalised like the real embeddings.
    """
    dim = 256
    out = np.zeros((len(texts), dim), dtype="float32")
    for i, text in enumerate(texts):
        for word in re.findall(r"[a-z]{3,}", text.lower()):
            out[i, int(hashlib.md5(word.encode()).hexdigest(), 16) % dim] += 1.0
    norms = np.linalg.norm(out, axis=1, keepdims=True)
    norms[norms == 0] = 1.0
    return out / norms


@pytest.fixture
def fake_embeddings(monkeypatch):
    import utils.rag_pipeline as rp
    monkeypatch.setattr(rp, "embed_texts", fake_embed)
    return fake_embed


def make_pdf(pages: list[str]) -> bytes:
    """Builds a real text-based PDF in memory, one string per page."""
    import pymupdf
    doc = pymupdf.open()
    for text in pages:
        page = doc.new_page()
        page.insert_textbox(pymupdf.Rect(50, 50, 550, 800), text, fontsize=10)
    data = doc.tobytes()
    doc.close()
    return data
