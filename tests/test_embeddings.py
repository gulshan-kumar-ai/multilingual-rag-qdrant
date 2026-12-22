import math

import pytest

from mrag.embeddings import HashingEmbedder, make_embedder


def test_dense_is_deterministic_and_normalised():
    e = HashingEmbedder()
    a, b = e.embed_query("Quanti giorni di ferie?"), e.embed_query("Quanti giorni di ferie?")
    assert a.dense == b.dense
    assert len(a.dense) == e.dim
    assert math.isclose(sum(v * v for v in a.dense), 1.0, rel_tol=1e-6)


def test_sparse_is_sorted_and_positive():
    emb = HashingEmbedder().embed_query("travel travel policy")
    assert emb.sparse_indices == sorted(emb.sparse_indices)
    assert len(emb.sparse_indices) == 2  # "travel" counted once with higher weight
    assert all(v > 0 for v in emb.sparse_values)


def test_accents_are_normalised():
    e = HashingEmbedder()
    assert e.embed_query("qualità").sparse_indices == e.embed_query("qualita").sparse_indices


def test_similar_texts_are_closer():
    e = HashingEmbedder()
    q = e.embed_query("meal allowance abroad")
    near = e.embed_query("the daily meal allowance is 60 euros abroad")
    far = e.embed_query("passwords must be 14 characters")
    dot = lambda x, y: sum(a * b for a, b in zip(x.dense, y.dense))
    assert dot(q, near) > dot(q, far)


def test_unknown_embedder():
    with pytest.raises(ValueError):
        make_embedder("nope")
