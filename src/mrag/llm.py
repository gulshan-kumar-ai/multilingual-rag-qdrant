"""Answer generators: a local LLM through Ollama, and an extractive fallback that needs no model."""

from __future__ import annotations

import re
from typing import Protocol

import httpx

from .chunking import Chunk

_SENTENCE = re.compile(r"(?<=[.!?])\s+")
_WORD = re.compile(r"\w+", re.UNICODE)

_STOPWORDS = {
    "the", "a", "an", "is", "are", "of", "to", "in", "for", "and", "or", "how", "what", "which", "who",
    "do", "does", "i", "my", "can", "many", "much", "per", "il", "la", "lo", "le", "gli", "di", "da",
    "e", "un", "una", "che", "quanti", "quanto", "quale", "qual", "quali", "devo", "posso",
    "del", "della", "dei", "al", "alla", "entro", "con", "come",
}


class Generator(Protocol):
    name: str

    def generate(self, prompt: str, question: str, context: list[Chunk]) -> str: ...


def _terms(text: str) -> set[str]:
    return {w for w in _WORD.findall(text.lower()) if w not in _STOPWORDS and len(w) > 1}


class ExtractiveGenerator:
    """Returns the source sentence that overlaps most with the question, with its citation number.

    It cannot translate, so for a cross-lingual question it answers in the source document's language.
    """

    name = "extractive"

    def generate(self, prompt: str, question: str, context: list[Chunk]) -> str:
        q = _terms(question)
        best: tuple[float, int, str] | None = None
        for rank, chunk in enumerate(context):
            for sentence in _SENTENCE.split(chunk.text):
                overlap = len(q & _terms(sentence))
                score = overlap - 0.01 * rank  # prefer higher-ranked chunks on ties
                if best is None or score > best[0]:
                    best = (score, rank, sentence.strip())
        if best is None or best[0] <= 0:
            return "I don't know: the retrieved documents don't answer this question."
        return f"{best[2]} [{best[1] + 1}]"


class OllamaGenerator:
    name = "ollama"

    def __init__(self, base_url: str, model: str, keep_alive: str = "30m", timeout: float = 120.0) -> None:
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.keep_alive = keep_alive  # keeps the model loaded between requests to avoid cold starts
        self._client = httpx.Client(timeout=timeout)

    def generate(self, prompt: str, question: str, context: list[Chunk]) -> str:
        resp = self._client.post(
            f"{self.base_url}/api/generate",
            json={
                "model": self.model,
                "prompt": prompt,
                "stream": False,
                "keep_alive": self.keep_alive,
                "options": {"temperature": 0.1},
            },
        )
        resp.raise_for_status()
        return resp.json()["response"].strip()


def make_generator(name: str, ollama_url: str, ollama_model: str, keep_alive: str) -> Generator:
    if name == "extractive":
        return ExtractiveGenerator()
    if name == "ollama":
        return OllamaGenerator(ollama_url, ollama_model, keep_alive)
    raise ValueError(f"Unknown generator: {name!r} (use 'ollama' or 'extractive')")
