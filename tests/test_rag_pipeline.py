import pytest

from tests.conftest import make_pdf
from utils.rag_pipeline import VectorStore, chunk_text, extract_pages

ATTENTION = (
    "The Transformer relies entirely on self attention to compute representations of its input and output. "
    "Multi head attention lets the model jointly attend to information from different representation subspaces. "
    "Scaled dot product attention divides the dot products by the square root of the key dimension. "
) * 4
BIOLOGY = (
    "Mitochondria are membrane bound organelles that generate most of the chemical energy for the cell. "
    "Photosynthesis in chloroplasts converts light energy into glucose using carbon dioxide and water. "
) * 4


# ── chunking ───────────────────────────────────────────────────────────────

def test_chunks_respect_size_and_keep_sentences_whole():
    text = " ".join(f"Sentence number {i} talks about attention heads and layers." for i in range(60))
    chunks = chunk_text(text, chunk_size=300, overlap=80)
    assert len(chunks) > 1
    for c in chunks:
        assert len(c) <= 300
        assert c.startswith("Sentence number") and c.endswith(".")   # never cut mid-sentence


def test_chunks_overlap_by_whole_sentences():
    text = " ".join(f"Fact {i} is stated here clearly." for i in range(40))
    chunks = chunk_text(text, chunk_size=200, overlap=70)
    last_sentence_of_first = chunks[0].split(". ")[-1].rstrip(".")
    assert last_sentence_of_first in chunks[1]


def test_overlong_sentence_is_split_at_word_boundaries():
    text = "word " * 400
    chunks = chunk_text(text, chunk_size=200, overlap=50)
    assert all(len(c) <= 200 for c in chunks)
    assert all(not c.startswith("ord") for c in chunks)


def test_tiny_fragments_are_dropped():
    assert chunk_text("12") == []


# ── PDF extraction ─────────────────────────────────────────────────────────

def test_extract_pages_keeps_page_numbers():
    pages = extract_pages(make_pdf([ATTENTION, BIOLOGY]))
    assert [p for p, _ in pages] == [1, 2]
    assert "self attention" in pages[0][1]
    assert "Mitochondria" in pages[1][1]


def test_extract_pages_rejects_empty_pdf():
    with pytest.raises(ValueError):
        extract_pages(make_pdf([""]))


def test_extract_pages_rejects_non_pdf():
    with pytest.raises(ValueError):
        extract_pages(b"this is not a pdf")


# ── vector store ───────────────────────────────────────────────────────────

def test_search_returns_relevant_chunk_with_page(fake_embeddings):
    store = VectorStore()
    n = store.add_pdf("paper.pdf", make_pdf([ATTENTION, BIOLOGY]))
    assert n > 0

    hits = store.search("how does scaled dot product attention work", min_score=0.1)
    assert hits, "retrieval must return results once a paper is indexed"
    assert hits[0]["source"] == "paper.pdf"
    assert hits[0]["page"] == 1
    assert "attention" in hits[0]["text"].lower()
    scores = [h["relevance"] for h in hits]
    assert scores == sorted(scores, reverse=True)


def test_irrelevant_question_returns_nothing(fake_embeddings):
    store = VectorStore()
    store.add_pdf("paper.pdf", make_pdf([ATTENTION]))
    assert store.search("best cricket batsman in the world", min_score=0.3) == []


def test_same_file_is_not_indexed_twice(fake_embeddings):
    store = VectorStore()
    data = make_pdf([ATTENTION])
    first = store.add_pdf("a.pdf", data)
    assert store.add_pdf("renamed.pdf", data) == 0
    assert store.index.ntotal == first


def test_different_files_with_same_name_are_both_indexed(fake_embeddings):
    store = VectorStore()
    store.add_pdf("paper.pdf", make_pdf([ATTENTION]))
    store.add_pdf("paper.pdf", make_pdf([BIOLOGY]))
    assert len(store.files) == 2


def test_remove_file_drops_its_chunks_and_keeps_index_aligned(fake_embeddings):
    store = VectorStore()
    a, b = make_pdf([ATTENTION]), make_pdf([BIOLOGY])
    store.add_pdf("attention.pdf", a)
    store.add_pdf("biology.pdf", b)

    from utils.rag_pipeline import file_fingerprint
    store.remove_file(file_fingerprint(a))

    assert store.indexed_files() == ["biology.pdf"]
    assert store.index.ntotal == len(store.entries)
    hits = store.search("mitochondria energy for the cell", min_score=0.1)
    assert hits and all(h["source"] == "biology.pdf" for h in hits)
    assert store.search("scaled dot product attention", min_score=0.5) == []

    store.remove_file(file_fingerprint(b))
    assert store.index is None and store.search("anything") == []


def test_search_on_empty_store_returns_empty_list(fake_embeddings):
    assert VectorStore().search("anything") == []


def test_search_errors_are_not_swallowed(monkeypatch, fake_embeddings):
    """The original bug: an exception during search was hidden and looked like 'no results'."""
    import utils.rag_pipeline as rp
    store = VectorStore()
    store.add_pdf("paper.pdf", make_pdf([ATTENTION]))

    def broken(*args, **kwargs):
        raise TypeError("boom")
    monkeypatch.setattr(rp, "embed_texts", broken)
    with pytest.raises(TypeError):
        store.search("attention")


def test_stores_are_independent_per_user(fake_embeddings):
    alice, bob = VectorStore(), VectorStore()
    alice.add_pdf("private.pdf", make_pdf([ATTENTION]))
    assert bob.search("self attention", min_score=0.0) == []


def test_get_overview_chunks_returns_all_for_small_docs_and_samples_large_docs(fake_embeddings):
    store = VectorStore()
    assert store.get_overview_chunks() == []

    store.add_pdf("paper.pdf", make_pdf([ATTENTION, BIOLOGY]))
    all_chunks = store.get_overview_chunks(max_chunks=10)
    assert len(all_chunks) == len(store.entries)
    assert all(c["relevance"] is None for c in all_chunks)

    long_pages = [" ".join(f"Page {p} sentence {i} covers distinct details." for i in range(25)) for p in range(1, 5)]
    store.add_pdf("long.pdf", make_pdf(long_pages))
    sampled = store.get_overview_chunks(max_chunks=4)
    assert len(sampled) == 4
    assert {c["source"] for c in sampled} == {"paper.pdf", "long.pdf"}
