"""Qdrant collection with a named dense vector and a named sparse vector, queried with RRF fusion."""

from __future__ import annotations

import uuid
from dataclasses import dataclass
from typing import Literal

from qdrant_client import QdrantClient, models

from .chunking import Chunk
from .embeddings import Embedding

DENSE = "dense"
SPARSE = "sparse"
SearchMode = Literal["hybrid", "dense", "sparse"]


@dataclass(frozen=True)
class Hit:
    chunk: Chunk
    score: float


def make_client(url: str) -> QdrantClient:
    return QdrantClient(":memory:") if url == ":memory:" else QdrantClient(url=url)


class VectorStore:
    def __init__(self, client: QdrantClient, collection: str, dim: int) -> None:
        self.client = client
        self.collection = collection
        self.dim = dim

    def recreate(self) -> None:
        if self.client.collection_exists(self.collection):
            self.client.delete_collection(self.collection)
        self.client.create_collection(
            self.collection,
            vectors_config={DENSE: models.VectorParams(size=self.dim, distance=models.Distance.COSINE)},
            sparse_vectors_config={SPARSE: models.SparseVectorParams(modifier=models.Modifier.IDF)},
        )

    def count(self) -> int:
        if not self.client.collection_exists(self.collection):
            return 0
        return self.client.count(self.collection, exact=True).count

    def upsert(self, chunks: list[Chunk], embeddings: list[Embedding]) -> None:
        if len(chunks) != len(embeddings):
            raise ValueError("chunks and embeddings must have the same length")
        points = [
            models.PointStruct(
                id=str(uuid.uuid5(uuid.NAMESPACE_URL, c.chunk_id)),
                vector={
                    DENSE: e.dense,
                    SPARSE: models.SparseVector(indices=e.sparse_indices, values=e.sparse_values),
                },
                payload={"chunk_id": c.chunk_id, "doc_id": c.doc_id, "title": c.title, "lang": c.lang, "text": c.text},
            )
            for c, e in zip(chunks, embeddings)
        ]
        self.client.upsert(self.collection, points=points, wait=True)

    def search(self, query: Embedding, limit: int = 4, mode: SearchMode = "hybrid") -> list[Hit]:
        sparse = models.SparseVector(indices=query.sparse_indices, values=query.sparse_values)
        if mode == "dense":
            res = self.client.query_points(self.collection, query=query.dense, using=DENSE, limit=limit)
        elif mode == "sparse":
            res = self.client.query_points(self.collection, query=sparse, using=SPARSE, limit=limit)
        elif mode == "hybrid":
            # Each retriever proposes candidates; Reciprocal Rank Fusion merges the two rankings.
            prefetch_limit = max(limit * 4, 20)
            res = self.client.query_points(
                self.collection,
                prefetch=[
                    models.Prefetch(query=query.dense, using=DENSE, limit=prefetch_limit),
                    models.Prefetch(query=sparse, using=SPARSE, limit=prefetch_limit),
                ],
                query=models.FusionQuery(fusion=models.Fusion.RRF),
                limit=limit,
            )
        else:
            raise ValueError(f"Unknown search mode: {mode!r}")
        return [
            Hit(
                chunk=Chunk(
                    chunk_id=p.payload["chunk_id"],
                    doc_id=p.payload["doc_id"],
                    title=p.payload["title"],
                    lang=p.payload["lang"],
                    text=p.payload["text"],
                ),
                score=float(p.score),
            )
            for p in res.points
        ]
