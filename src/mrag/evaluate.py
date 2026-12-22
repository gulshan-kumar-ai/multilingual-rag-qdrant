"""Evaluate retrieval (hit@k, MRR) per search mode and answer correctness, and write a Markdown report.

Usage:
    python -m mrag.evaluate                      # uses EMBEDDER / GENERATOR from the environment
    EMBEDDER=bge-m3 GENERATOR=ollama python -m mrag.evaluate
"""

from __future__ import annotations

import argparse
import json
import statistics
from dataclasses import replace
from datetime import UTC, datetime
from pathlib import Path

from .config import PROJECT_ROOT, Settings
from .pipeline import RAGPipeline, build_pipeline

MODES = ("dense", "sparse", "hybrid")


def load_questions(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def reciprocal_rank(ranked_docs: list[str], expected: str) -> float:
    for i, doc in enumerate(ranked_docs, start=1):
        if doc == expected:
            return 1.0 / i
    return 0.0


def _doc_ranking(pipeline: RAGPipeline, question: str, mode: str, k: int) -> list[str]:
    seen: list[str] = []
    for hit in pipeline.retrieve(question, k=k, mode=mode):  # type: ignore[arg-type]
        if hit.chunk.doc_id not in seen:
            seen.append(hit.chunk.doc_id)
    return seen


def retrieval_metrics(pipeline: RAGPipeline, questions: list[dict], k: int = 5) -> dict:
    results: dict = {}
    for mode in MODES:
        rows = []
        for q in questions:
            ranking = _doc_ranking(pipeline, q["question"], mode, k)
            rows.append({
                "cross": q["cross_lingual"],
                "hit1": float(ranking[:1] == [q["expected_doc"]]),
                "hit3": float(q["expected_doc"] in ranking[:3]),
                "rr": reciprocal_rank(ranking, q["expected_doc"]),
            })
        def agg(subset: list[dict]) -> dict:
            n = len(subset) or 1
            return {
                "n": len(subset),
                "hit@1": round(sum(r["hit1"] for r in subset) / n, 3),
                "hit@3": round(sum(r["hit3"] for r in subset) / n, 3),
                "mrr@5": round(sum(r["rr"] for r in subset) / n, 3),
            }
        results[mode] = {
            "all": agg(rows),
            "same_language": agg([r for r in rows if not r["cross"]]),
            "cross_lingual": agg([r for r in rows if r["cross"]]),
        }
    return results


def answer_metrics(pipeline: RAGPipeline, questions: list[dict]) -> dict:
    correct, timings, failures = 0, {"embed": [], "retrieve": [], "generate": [], "total": []}, []
    for q in questions:
        ans = pipeline.ask(q["question"])
        ok = all(s.lower() in ans.answer.lower() for s in q["answer_contains"])
        correct += ok
        if not ok:
            failures.append({"id": q["id"], "question": q["question"], "answer": ans.answer})
        for stage, ms in ans.timings_ms.items():
            timings[stage].append(ms)

    def pct(values: list[float], p: float) -> float:
        ordered = sorted(values)
        return round(ordered[min(len(ordered) - 1, round(p * (len(ordered) - 1)))], 2)

    return {
        "answer_contains_rate": round(correct / len(questions), 3),
        "latency_ms": {s: {"p50": round(statistics.median(v), 2), "p95": pct(v, 0.95)} for s, v in timings.items()},
        "failures": failures,
    }


def render_markdown(settings: Settings, retrieval: dict, answers: dict, n_questions: int) -> str:
    lines = [
        f"# Evaluation report: embedder `{settings.embedder}`, generator `{settings.generator}`",
        "",
        f"Date: {datetime.now(UTC).date().isoformat()} · Questions: {n_questions} · Corpus: `data/corpus` (synthetic handbook, EN + IT)",
        "",
        "## Retrieval (document level)",
        "",
        "| Mode | Subset | n | hit@1 | hit@3 | MRR@5 |",
        "|---|---|---|---|---|---|",
    ]
    for mode in MODES:
        for subset in ("all", "same_language", "cross_lingual"):
            m = retrieval[mode][subset]
            lines.append(f"| {mode} | {subset} | {m['n']} | {m['hit@1']} | {m['hit@3']} | {m['mrr@5']} |")
    lines += [
        "",
        "## Answers (hybrid retrieval)",
        "",
        f"Answer contains the expected fact: **{answers['answer_contains_rate']:.1%}**",
        "",
        "| Stage | p50 ms | p95 ms |",
        "|---|---|---|",
    ]
    for stage, v in answers["latency_ms"].items():
        lines.append(f"| {stage} | {v['p50']} | {v['p95']} |")
    if answers["failures"]:
        lines += ["", "### Failed answers", ""]
        for f in answers["failures"]:
            lines.append(f"- `{f['id']}` {f['question']} → {f['answer']}")
    return "\n".join(lines) + "\n"


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--questions", type=Path, default=PROJECT_ROOT / "data" / "eval" / "questions.jsonl")
    parser.add_argument("--out", type=Path, default=PROJECT_ROOT / "reports")
    args = parser.parse_args(argv)

    settings = Settings()
    if settings.qdrant_url != ":memory:":
        settings = replace(settings, collection=f"{settings.collection}_eval_{settings.embedder}")
    pipeline = build_pipeline(settings)
    questions = load_questions(args.questions)
    retrieval = retrieval_metrics(pipeline, questions)
    answers = answer_metrics(pipeline, questions)

    args.out.mkdir(parents=True, exist_ok=True)
    stem = f"eval_{settings.embedder}_{settings.generator}"
    (args.out / f"{stem}.json").write_text(json.dumps({"retrieval": retrieval, "answers": answers}, indent=2), encoding="utf-8")
    report = render_markdown(settings, retrieval, answers, len(questions))
    (args.out / f"{stem}.md").write_text(report, encoding="utf-8")
    print(report)


if __name__ == "__main__":
    main()
