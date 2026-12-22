"""Load Markdown documents with a small front-matter header and split them into overlapping chunks."""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path

_FRONT_MATTER = re.compile(r"^---\n(.*?)\n---\n", re.DOTALL)


@dataclass(frozen=True)
class Document:
    doc_id: str
    title: str
    lang: str
    text: str


@dataclass(frozen=True)
class Chunk:
    chunk_id: str
    doc_id: str
    title: str
    lang: str
    text: str


def parse_document(path: Path) -> Document:
    raw = path.read_text(encoding="utf-8")
    meta: dict[str, str] = {}
    match = _FRONT_MATTER.match(raw)
    if match:
        for line in match.group(1).splitlines():
            if ":" in line:
                key, value = line.split(":", 1)
                meta[key.strip()] = value.strip()
        raw = raw[match.end():]
    return Document(
        doc_id=path.stem,
        title=meta.get("title", path.stem),
        lang=meta.get("lang", "und"),
        text=raw.strip(),
    )


def load_corpus(directory: Path) -> list[Document]:
    docs = [parse_document(p) for p in sorted(directory.glob("*.md"))]
    if not docs:
        raise FileNotFoundError(f"No .md documents found in {directory}")
    return docs


def chunk_document(doc: Document, max_words: int = 90, overlap: int = 20) -> list[Chunk]:
    """Pack whole paragraphs into chunks of up to ``max_words``; split long paragraphs with word overlap.

    Headings are dropped from the body because the title is stored with every chunk.
    """
    if overlap >= max_words:
        raise ValueError("overlap must be smaller than max_words")
    paragraphs = [p.strip() for p in doc.text.split("\n\n") if p.strip() and not p.strip().startswith("#")]

    pieces: list[str] = []
    for para in paragraphs:
        words = para.split()
        if len(words) <= max_words:
            pieces.append(para)
            continue
        step = max_words - overlap
        for start in range(0, len(words), step):
            pieces.append(" ".join(words[start:start + max_words]))
            if start + max_words >= len(words):
                break

    chunks: list[str] = []
    current: list[str] = []
    for piece in pieces:
        if current and len(" ".join(current + [piece]).split()) > max_words:
            chunks.append(" ".join(current))
            current = []
        current.append(piece)
    if current:
        chunks.append(" ".join(current))

    return [
        Chunk(chunk_id=f"{doc.doc_id}#{i}", doc_id=doc.doc_id, title=doc.title, lang=doc.lang, text=text)
        for i, text in enumerate(chunks)
    ]


def chunk_corpus(docs: list[Document], max_words: int = 90, overlap: int = 20) -> list[Chunk]:
    return [c for d in docs for c in chunk_document(d, max_words, overlap)]
