import numpy as np
import streamlit as st

from config.config import BGE_QUERY_PREFIX, EMBEDDING_MODEL


@st.cache_resource(show_spinner="Loading embedding model…")
def get_embedding_model():
    """
    Loads BGE-small once per server process and shares it between all users.
    The model itself holds no user data, so sharing it is safe.
    Imported lazily because sentence-transformers/torch are slow to import.
    """
    from sentence_transformers import SentenceTransformer
    return SentenceTransformer(EMBEDDING_MODEL)


def embed_texts(texts: list[str], is_query: bool = False) -> np.ndarray:
    """
    Embeds texts into L2-normalised float32 vectors (shape: [len(texts), dim]).

    BGE is trained for asymmetric retrieval: search queries get an instruction
    prefix, document chunks do not. Set is_query=True only for user questions.
    """
    if not texts:
        raise ValueError("embed_texts received an empty list")

    if is_query:
        texts = [BGE_QUERY_PREFIX + t for t in texts]

    vectors = get_embedding_model().encode(
        texts,
        normalize_embeddings=True,   # unit length → inner product == cosine similarity
        show_progress_bar=False,
        batch_size=32,
    )
    vectors = np.asarray(vectors, dtype="float32")   # FAISS requires float32

    if vectors.ndim != 2 or vectors.shape[0] != len(texts):
        raise RuntimeError(f"Embedding model returned unexpected shape {vectors.shape}")
    return vectors
