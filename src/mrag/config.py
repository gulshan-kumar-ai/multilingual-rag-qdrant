"""Runtime settings, read from environment variables."""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]


def _env(name: str, default: str) -> str:
    return os.environ.get(name, default)


@dataclass(frozen=True)
class Settings:
    # ":memory:" runs Qdrant in-process (tests, CI); a URL such as http://qdrant:6333 uses a server.
    qdrant_url: str = field(default_factory=lambda: _env("QDRANT_URL", ":memory:"))
    collection: str = field(default_factory=lambda: _env("QDRANT_COLLECTION", "handbook"))
    # "bge-m3" (dense + sparse from one multilingual model) or "hashing" (offline baseline, no download).
    embedder: str = field(default_factory=lambda: _env("EMBEDDER", "hashing"))
    # "ollama" (local LLM) or "extractive" (no LLM; returns the best-matching source sentence).
    generator: str = field(default_factory=lambda: _env("GENERATOR", "extractive"))
    ollama_url: str = field(default_factory=lambda: _env("OLLAMA_URL", "http://localhost:11434"))
    ollama_model: str = field(default_factory=lambda: _env("OLLAMA_MODEL", "qwen2.5:7b-instruct"))
    ollama_keep_alive: str = field(default_factory=lambda: _env("OLLAMA_KEEP_ALIVE", "30m"))
    top_k: int = field(default_factory=lambda: int(_env("TOP_K", "4")))
    chunk_words: int = field(default_factory=lambda: int(_env("CHUNK_WORDS", "90")))
    chunk_overlap: int = field(default_factory=lambda: int(_env("CHUNK_OVERLAP", "20")))
    corpus_dir: Path = field(default_factory=lambda: Path(_env("CORPUS_DIR", str(PROJECT_ROOT / "data" / "corpus"))))
