from __future__ import annotations

import pytest

from mrag.chunking import chunk_corpus, load_corpus
from mrag.config import PROJECT_ROOT
from mrag.embeddings import HashingEmbedder
from mrag.llm import ExtractiveGenerator
from mrag.pipeline import RAGPipeline
from mrag.store import VectorStore, make_client


@pytest.fixture(scope="session")
def chunks():
    return chunk_corpus(load_corpus(PROJECT_ROOT / "data" / "corpus"))


@pytest.fixture()
def pipeline(chunks):
    embedder = HashingEmbedder()
    store = VectorStore(make_client(":memory:"), "test", embedder.dim)
    p = RAGPipeline(embedder, store, ExtractiveGenerator(), top_k=4)
    p.index(chunks)
    return p
