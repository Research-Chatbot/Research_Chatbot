import numpy as np

import models.embeddings as emb
from config.config import BGE_QUERY_PREFIX


class RecordingModel:
    def __init__(self):
        self.seen = []

    def encode(self, texts, **kwargs):
        self.seen.append(list(texts))
        v = np.ones((len(texts), 4))
        return v / np.linalg.norm(v, axis=1, keepdims=True)


def test_is_query_argument_is_accepted_and_adds_prefix(monkeypatch):
    """Regression test for the original bug: search called embed_texts(..., is_query=True) → TypeError."""
    model = RecordingModel()
    monkeypatch.setattr(emb, "get_embedding_model", lambda: model)

    out = emb.embed_texts(["what is attention?"], is_query=True)

    assert model.seen[-1] == [BGE_QUERY_PREFIX + "what is attention?"]
    assert out.dtype == np.float32 and out.shape == (1, 4)


def test_documents_never_get_the_query_prefix(monkeypatch):
    """Old code prefixed ANY single-item list, so a one-chunk PDF was embedded as a query."""
    model = RecordingModel()
    monkeypatch.setattr(emb, "get_embedding_model", lambda: model)

    emb.embed_texts(["the only chunk of a short PDF"])

    assert model.seen[-1] == ["the only chunk of a short PDF"]
