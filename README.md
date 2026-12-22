# Multilingual RAG with Qdrant hybrid search

An Italian/English question-answering service over internal documents. It uses **Qdrant hybrid search** (dense + sparse vectors fused with Reciprocal Rank Fusion), **BGE-M3** embeddings, a **local LLM through Ollama** so documents never leave your infrastructure, and a **reproducible evaluation** that reports retrieval quality, answer correctness and per-stage latency.

> The corpus in `data/corpus` is a **synthetic employee handbook** for a fictional company, "Northwind", written for this demo: three policies in English and three in Italian. It contains no real company data.

## Architecture

```mermaid
flowchart LR
    Q[Question IT/EN] --> E[BGE-M3 encoder]
    E -->|dense 1024-d| D[(Qdrant: dense)]
    E -->|sparse lexical weights| S[(Qdrant: sparse + IDF)]
    D --> F[RRF fusion]
    S --> F
    F --> P[Grounded prompt with numbered sources]
    P --> L[Local LLM via Ollama]
    L --> A[Answer with citations + timings]
```

| Component | Choice | Why |
|---|---|---|
| Embeddings | `BAAI/bge-m3` | One multilingual model gives both dense and sparse vectors, so a query in Italian can match an English document |
| Vector DB | Qdrant (named `dense` + `sparse` vectors, sparse uses the IDF modifier) | Native hybrid queries with `prefetch` + `FusionQuery(RRF)`; runs in-process for tests |
| Generator | Ollama (default `qwen2.5:7b-instruct`), `keep_alive` to avoid cold starts | Fully on-premises; no external API |
| Prompt | Numbered sources, answer in the question's language, cite `[n]`, say "I don't know" when unsupported | Grounding and traceability |
| Fallbacks | `HashingEmbedder` + `ExtractiveGenerator` | Tests and CI run with no model download |

## Quick start

```bash
# 1) Offline, no models needed: tests + baseline evaluation
make install && make test && make eval

# 2) Full stack: Qdrant + Ollama + API with BGE-M3
make up
make pull-model                      # downloads the LLM into the Ollama container
curl -s localhost:8000/ask -H 'content-type: application/json' \
  -d '{"question": "Per quanti giorni all\u0027anno posso lavorare da un altro paese UE?"}' | jq
```

Example response shape:

```json
{
  "question": "...",
  "answer": "... [1]",
  "citations": [{"n": 1, "doc_id": "en_remote_work", "title": "Hybrid and Remote Work Policy", "lang": "en", "score": 0.5}],
  "timings_ms": {"embed": 0.0, "retrieve": 0.0, "generate": 0.0, "total": 0.0}
}
```

Configuration is through environment variables (see `src/mrag/config.py`): `QDRANT_URL`, `EMBEDDER` (`bge-m3` | `hashing`), `GENERATOR` (`ollama` | `extractive`), `OLLAMA_MODEL`, `TOP_K`, `CHUNK_WORDS`, `CHUNK_OVERLAP`.

## Evaluation

`data/eval/questions.jsonl` holds 24 questions with the expected source document and the fact the answer must contain. 19 are same-language; **5 are cross-lingual** (an Italian question whose answer is in an English document, or the reverse).

`python -m mrag.evaluate` compares dense, sparse and hybrid retrieval (hit@1, hit@3, MRR@5, overall and per subset), checks the answers, and records p50/p95 latency per stage. Reports are written to `reports/`.

### Baseline: offline hashing embedder + extractive answers (run in CI)

Full report: [`reports/eval_hashing_extractive.md`](reports/eval_hashing_extractive.md)

| Retrieval mode | Same-language hit@1 | Cross-lingual hit@1 | All MRR@5 |
|---|---|---|---|
| dense (char n-grams) | 0.947 | 0.2 | 0.826 |
| sparse (word counts + IDF) | 1.0 | 0.0 | 0.802 |
| **hybrid (RRF)** | **1.0** | 0.2 | **0.854** |

Answers contain the expected fact in 79.2% of cases. Retrieval takes about 0.6 ms at p50 (in-memory Qdrant, 12 chunks).

**What this shows:** hybrid fusion is at least as good as either retriever alone. A non-multilingual embedder **fails on cross-lingual questions** (1 in 5), which is the gap a multilingual model like BGE-M3 is meant to close.

### BGE-M3 + Ollama

```bash
make install-bge
EMBEDDER=bge-m3 GENERATOR=ollama QDRANT_URL=http://localhost:6333 make eval
```

This writes `reports/eval_bge-m3_ollama.md`. *Results will be added here after running on real hardware; no numbers are claimed until then.*

## Project layout

```
src/mrag/
  chunking.py    # front-matter parsing, paragraph-packing chunker with overlap
  embeddings.py  # BGE-M3 (dense + sparse) and an offline hashing baseline
  store.py       # Qdrant collection, dense / sparse / hybrid (RRF) search
  llm.py         # Ollama generator (keep-alive) + extractive fallback
  pipeline.py    # retrieve -> prompt -> generate, with per-stage timings
  api.py         # FastAPI: GET /health, POST /ask
  evaluate.py    # retrieval + answer metrics, Markdown/JSON report
tests/           # 27 tests; in-memory Qdrant, no network
```

## Next steps

- Cross-encoder reranking (e.g. `bge-reranker-v2-m3`) after fusion, measured against the same eval set
- Faithfulness check: verify that each cited source supports the answer
- Per-document access control through Qdrant payload filters
- A larger, real public corpus (e.g. EU regulations available in both Italian and English)

## License

MIT
