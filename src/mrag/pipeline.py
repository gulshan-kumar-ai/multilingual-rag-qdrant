"""Retrieve, build a grounded prompt, generate an answer with citations, and time each stage."""

from __future__ import annotations

import re
import time
from dataclasses import dataclass, field

from .chunking import Chunk, chunk_corpus, load_corpus
from .config import Settings
from .embeddings import Embedder, make_embedder
from .llm import Generator, make_generator
from .store import Hit, SearchMode, VectorStore, make_client

_IT_MARKERS = {
    "il", "lo", "la", "gli", "le", "di", "che", "per", "quanti", "quanto", "quale", "qual", "devo",
    "posso", "entro", "sono", "della", "del", "giorni", "anno", "è",
}
_WORD = re.compile(r"\w+", re.UNICODE)


def detect_language(text: str) -> str:
    """Tiny heuristic for the two supported languages; good enough to pick the answer language."""
    words = _WORD.findall(text.lower())
    it_hits = sum(w in _IT_MARKERS for w in words)
    return "it" if it_hits >= 2 or (words and it_hits / len(words) > 0.2) else "en"


PROMPT_TEMPLATE = """You are an internal company assistant. Answer the question using ONLY the numbered sources below.
Rules:
- Answer in {language}, even if the sources are in another language.
- Cite the sources you used with their numbers, e.g. [1] or [1][3].
- If the sources do not contain the answer, say you don't know. Do not guess.
- Be concise: one to three sentences.

Sources:
{sources}

Question: {question}
Answer:"""


def build_prompt(question: str, hits: list[Hit]) -> str:
    language = "Italian" if detect_language(question) == "it" else "English"
    sources = "\n\n".join(
        f"[{i}] ({h.chunk.title}, {h.chunk.lang}) {h.chunk.text}" for i, h in enumerate(hits, start=1)
    )
    return PROMPT_TEMPLATE.format(language=language, sources=sources, question=question)


@dataclass
class Answer:
    question: str
    answer: str
    citations: list[dict]
    timings_ms: dict[str, float] = field(default_factory=dict)


class RAGPipeline:
    def __init__(self, embedder: Embedder, store: VectorStore, generator: Generator, top_k: int = 4) -> None:
        self.embedder = embedder
        self.store = store
        self.generator = generator
        self.top_k = top_k

    def index(self, chunks: list[Chunk], batch_size: int = 32) -> int:
        self.store.recreate()
        for start in range(0, len(chunks), batch_size):
            batch = chunks[start:start + batch_size]
            self.store.upsert(batch, self.embedder.embed_documents([c.text for c in batch]))
        return len(chunks)

    def retrieve(self, question: str, k: int | None = None, mode: SearchMode = "hybrid") -> list[Hit]:
        return self.store.search(self.embedder.embed_query(question), limit=k or self.top_k, mode=mode)

    def ask(self, question: str, k: int | None = None, mode: SearchMode = "hybrid") -> Answer:
        t0 = time.perf_counter()
        query = self.embedder.embed_query(question)
        t1 = time.perf_counter()
        hits = self.store.search(query, limit=k or self.top_k, mode=mode)
        t2 = time.perf_counter()
        prompt = build_prompt(question, hits)
        text = self.generator.generate(prompt, question, [h.chunk for h in hits])
        t3 = time.perf_counter()
        return Answer(
            question=question,
            answer=text,
            citations=[
                {"n": i, "doc_id": h.chunk.doc_id, "title": h.chunk.title, "chunk_id": h.chunk.chunk_id,
                 "lang": h.chunk.lang, "score": round(h.score, 4)}
                for i, h in enumerate(hits, start=1)
            ],
            timings_ms={
                "embed": round((t1 - t0) * 1000, 2),
                "retrieve": round((t2 - t1) * 1000, 2),
                "generate": round((t3 - t2) * 1000, 2),
                "total": round((t3 - t0) * 1000, 2),
            },
        )


def build_pipeline(settings: Settings | None = None, index: bool = True) -> RAGPipeline:
    settings = settings or Settings()
    embedder = make_embedder(settings.embedder)
    store = VectorStore(make_client(settings.qdrant_url), settings.collection, embedder.dim)
    generator = make_generator(settings.generator, settings.ollama_url, settings.ollama_model, settings.ollama_keep_alive)
    pipeline = RAGPipeline(embedder, store, generator, settings.top_k)
    if index and store.count() == 0:
        chunks = chunk_corpus(load_corpus(settings.corpus_dir), settings.chunk_words, settings.chunk_overlap)
        pipeline.index(chunks)
    return pipeline
