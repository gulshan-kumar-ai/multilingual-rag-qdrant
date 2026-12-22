import pytest


@pytest.mark.parametrize("mode", ["dense", "sparse", "hybrid"])
def test_finds_the_right_document(pipeline, mode):
    hits = pipeline.retrieve("What is the hotel limit per night in Italy?", k=3, mode=mode)
    assert hits[0].chunk.doc_id == "en_travel_expenses"


def test_italian_question_same_language(pipeline):
    hits = pipeline.retrieve("Quanti giorni di ferie matura un dipendente?", k=3)
    assert hits[0].chunk.doc_id == "it_ferie_permessi"


def test_hybrid_returns_k_results_with_payload(pipeline):
    hits = pipeline.retrieve("multi-factor authentication", k=4)
    assert len(hits) == 4
    assert all(h.chunk.text and h.chunk.title for h in hits)


def test_reindex_is_idempotent(pipeline, chunks):
    pipeline.index(chunks)
    assert pipeline.store.count() == len(chunks)


def test_unknown_mode(pipeline):
    with pytest.raises(ValueError):
        pipeline.retrieve("x", mode="fuzzy")
