"""Embedders that produce a dense vector and a sparse (lexical) vector for each text.

* ``BGEM3Embedder`` uses BAAI/bge-m3, which returns multilingual dense embeddings and
  learned sparse lexical weights from one model, so one encoder serves both sides of hybrid search.
* ``HashingEmbedder`` needs no model download. It is a transparent baseline for tests, CI and
  offline runs: character n-gram hashing for the dense side and hashed word counts for the sparse side.
  It is not multilingual, which the evaluation makes visible on the cross-lingual questions.
"""

from __future__ import annotations

import hashlib
import math
import re
import unicodedata
from collections import Counter
from dataclasses import dataclass
from typing import Protocol

_WORD = re.compile(r"\w+", re.UNICODE)
SPARSE_SPACE = 2**20


@dataclass(frozen=True)
class Embedding:
    dense: list[float]
    sparse_indices: list[int]
    sparse_values: list[float]


class Embedder(Protocol):
    name: str
    dim: int

    def embed_documents(self, texts: list[str]) -> list[Embedding]: ...

    def embed_query(self, text: str) -> Embedding: ...


def _normalise(text: str) -> str:
    text = unicodedata.normalize("NFKD", text.lower())
    return "".join(ch for ch in text if not unicodedata.combining(ch))


def _stable_hash(token: str) -> int:
    return int.from_bytes(hashlib.blake2b(token.encode("utf-8"), digest_size=8).digest(), "big")


class HashingEmbedder:
    name = "hashing"

    def __init__(self, dim: int = 512, ngram: int = 3) -> None:
        self.dim = dim
        self.ngram = ngram

    def _dense(self, text: str) -> list[float]:
        vec = [0.0] * self.dim
        for word in _WORD.findall(_normalise(text)):
            padded = f"#{word}#"
            for i in range(max(1, len(padded) - self.ngram + 1)):
                h = _stable_hash(padded[i:i + self.ngram])
                vec[h % self.dim] += 1.0 if (h >> 63) & 1 else -1.0
        norm = math.sqrt(sum(v * v for v in vec)) or 1.0
        return [v / norm for v in vec]

    @staticmethod
    def _sparse(text: str) -> tuple[list[int], list[float]]:
        counts: Counter[int] = Counter()
        for word in _WORD.findall(_normalise(text)):
            if len(word) > 1:
                counts[_stable_hash(word) % SPARSE_SPACE] += 1
        indices = sorted(counts)
        # Sub-linear term frequency; Qdrant applies IDF at query time (Modifier.IDF).
        return indices, [1.0 + math.log(counts[i]) for i in indices]

    def _embed(self, text: str) -> Embedding:
        idx, val = self._sparse(text)
        return Embedding(dense=self._dense(text), sparse_indices=idx, sparse_values=val)

    def embed_documents(self, texts: list[str]) -> list[Embedding]:
        return [self._embed(t) for t in texts]

    def embed_query(self, text: str) -> Embedding:
        return self._embed(text)


class BGEM3Embedder:
    name = "bge-m3"
    dim = 1024

    def __init__(self, model_name: str = "BAAI/bge-m3", use_fp16: bool = False, batch_size: int = 16) -> None:
        try:
            from FlagEmbedding import BGEM3FlagModel  # imported lazily: heavy optional dependency
        except ImportError as exc:  # pragma: no cover - depends on optional install
            raise RuntimeError("Install the optional dependencies: pip install -r requirements-bge.txt") from exc
        self._model = BGEM3FlagModel(model_name, use_fp16=use_fp16)
        self._batch_size = batch_size

    def _encode(self, texts: list[str]) -> list[Embedding]:  # pragma: no cover - needs the model
        out = self._model.encode(
            texts, batch_size=self._batch_size, return_dense=True, return_sparse=True, return_colbert_vecs=False
        )
        result = []
        for dense, weights in zip(out["dense_vecs"], out["lexical_weights"]):
            pairs = sorted((int(token_id), float(w)) for token_id, w in weights.items() if float(w) > 0)
            result.append(
                Embedding(
                    dense=[float(x) for x in dense],
                    sparse_indices=[p[0] for p in pairs],
                    sparse_values=[p[1] for p in pairs],
                )
            )
        return result

    def embed_documents(self, texts: list[str]) -> list[Embedding]:  # pragma: no cover
        return self._encode(texts)

    def embed_query(self, text: str) -> Embedding:  # pragma: no cover
        return self._encode([text])[0]


def make_embedder(name: str) -> Embedder:
    if name == "hashing":
        return HashingEmbedder()
    if name == "bge-m3":
        return BGEM3Embedder()
    raise ValueError(f"Unknown embedder: {name!r} (use 'bge-m3' or 'hashing')")
