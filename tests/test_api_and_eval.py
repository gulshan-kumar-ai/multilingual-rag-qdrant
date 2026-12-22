from fastapi.testclient import TestClient

from mrag.api import create_app
from mrag.config import PROJECT_ROOT
from mrag.evaluate import load_questions, reciprocal_rank, retrieval_metrics


def test_health_and_ask(pipeline):
    client = TestClient(create_app(pipeline))
    health = client.get("/health").json()
    assert health["status"] == "ok" and health["indexed_chunks"] > 0

    res = client.post("/ask", json={"question": "How long must a company password be?"})
    assert res.status_code == 200
    body = res.json()
    assert "14" in body["answer"]
    assert body["citations"][0]["doc_id"] == "en_it_security"


def test_ask_validates_input(pipeline):
    client = TestClient(create_app(pipeline))
    assert client.post("/ask", json={"question": "x"}).status_code == 422
    assert client.post("/ask", json={"question": "valid question", "mode": "fuzzy"}).status_code == 422


def test_reciprocal_rank():
    assert reciprocal_rank(["a", "b", "c"], "b") == 0.5
    assert reciprocal_rank(["a"], "z") == 0.0


def test_eval_set_is_well_formed():
    qs = load_questions(PROJECT_ROOT / "data" / "eval" / "questions.jsonl")
    assert len(qs) == 24 and len({q["id"] for q in qs}) == 24
    docs = {p.stem for p in (PROJECT_ROOT / "data" / "corpus").glob("*.md")}
    assert all(q["expected_doc"] in docs for q in qs)


def test_retrieval_metrics_shape(pipeline):
    qs = load_questions(PROJECT_ROOT / "data" / "eval" / "questions.jsonl")[:4]
    m = retrieval_metrics(pipeline, qs)
    assert set(m) == {"dense", "sparse", "hybrid"}
    assert 0.0 <= m["hybrid"]["all"]["mrr@5"] <= 1.0
