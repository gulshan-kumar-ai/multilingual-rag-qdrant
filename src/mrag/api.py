"""HTTP API: POST /ask returns an answer with citations and per-stage timings."""

from __future__ import annotations

from dataclasses import asdict

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from . import __version__
from .pipeline import RAGPipeline, build_pipeline


class AskRequest(BaseModel):
    question: str = Field(min_length=3, max_length=1000)
    top_k: int | None = Field(default=None, ge=1, le=20)
    mode: str = Field(default="hybrid", pattern="^(hybrid|dense|sparse)$")


def create_app(pipeline: RAGPipeline | None = None) -> FastAPI:
    app = FastAPI(title="Multilingual RAG (Qdrant + BGE-M3)", version=__version__)
    state: dict[str, RAGPipeline] = {}

    def get_pipeline() -> RAGPipeline:
        if "p" not in state:
            state["p"] = pipeline or build_pipeline()
        return state["p"]

    @app.get("/health")
    def health() -> dict:
        p = get_pipeline()
        return {
            "status": "ok",
            "embedder": p.embedder.name,
            "generator": p.generator.name,
            "indexed_chunks": p.store.count(),
        }

    @app.post("/ask")
    def ask(req: AskRequest) -> dict:
        try:
            return asdict(get_pipeline().ask(req.question, k=req.top_k, mode=req.mode))  # type: ignore[arg-type]
        except Exception as exc:  # surfaced as a clean API error instead of a stack trace
            raise HTTPException(status_code=502, detail=f"Answer generation failed: {exc}") from exc

    return app


app = create_app()
