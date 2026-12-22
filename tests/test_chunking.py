from pathlib import Path

import pytest

from mrag.chunking import Document, chunk_document, parse_document


def test_parse_front_matter(tmp_path: Path):
    p = tmp_path / "doc.md"
    p.write_text("---\ntitle: Ferie\nlang: it\n---\n# Ferie\n\nTesto.", encoding="utf-8")
    doc = parse_document(p)
    assert (doc.doc_id, doc.title, doc.lang) == ("doc", "Ferie", "it")
    assert doc.text.startswith("# Ferie")


def test_chunks_respect_size_and_drop_headings():
    text = "# Title\n\n" + "\n\n".join(" ".join(f"w{p}_{i}" for i in range(40)) for p in range(5))
    chunks = chunk_document(Document("d", "T", "en", text), max_words=90, overlap=20)
    assert all(len(c.text.split()) <= 90 for c in chunks)
    assert not any("#" in c.text for c in chunks)
    assert [c.chunk_id for c in chunks] == [f"d#{i}" for i in range(len(chunks))]


def test_long_paragraph_is_split_with_overlap():
    words = [f"w{i}" for i in range(200)]
    chunks = chunk_document(Document("d", "T", "en", " ".join(words)), max_words=90, overlap=20)
    assert len(chunks) >= 3
    first, second = chunks[0].text.split(), chunks[1].text.split()
    assert first[-20:] == second[:20]


def test_invalid_overlap():
    with pytest.raises(ValueError):
        chunk_document(Document("d", "T", "en", "x"), max_words=10, overlap=10)


def test_corpus_has_both_languages(chunks):
    assert {c.lang for c in chunks} == {"en", "it"}
