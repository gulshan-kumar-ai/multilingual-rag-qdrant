"""Index the corpus into Qdrant: python -m mrag.ingest"""

from __future__ import annotations

from .chunking import chunk_corpus, load_corpus
from .config import Settings
from .pipeline import build_pipeline


def main() -> None:
    settings = Settings()
    pipeline = build_pipeline(settings, index=False)
    docs = load_corpus(settings.corpus_dir)
    chunks = chunk_corpus(docs, settings.chunk_words, settings.chunk_overlap)
    n = pipeline.index(chunks)
    print(f"Indexed {n} chunks from {len(docs)} documents into '{settings.collection}' "
          f"({settings.embedder} embeddings, Qdrant at {settings.qdrant_url}).")


if __name__ == "__main__":
    main()
