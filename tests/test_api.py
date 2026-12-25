from __future__ import annotations

from fastapi.testclient import TestClient

from rag_agent.api import create_app


def test_health_endpoint(client: TestClient) -> None:
    response = client.get("/health")
    assert response.status_code == 200
    payload = response.json()
    assert payload["status"] == "ok"
    assert payload["service"] == "hybrid-rag-agent-eval"
    assert payload["documents"] == 18
    assert "BM25" in payload["retrieval_mode"]
    assert "TF-IDF" in payload["retrieval_mode"]
    assert payload["offline_capable"] is True
    assert isinstance(payload["llm_rewrite_enabled"], bool)
    assert isinstance(payload["llm_api_key_present"], bool)
    assert payload["confidence_threshold"] == 0.4


def test_search_endpoint_hybrid_english(client: TestClient) -> None:
    response = client.post(
        "/search",
        json={"query": "What do k1 and b control in Okapi BM25?", "top_k": 4},
    )
    assert response.status_code == 200
    payload = response.json()
    assert payload["mode"] == "hybrid"
    assert payload["query"] == "What do k1 and b control in Okapi BM25?"
    assert payload["abstain_recommended"] is False
    assert payload["confidence"] > payload["confidence_threshold"]
    hits = payload["hits"]
    assert 1 <= len(hits) <= 4
    assert hits[0]["doc_id"] == "bm25"
    assert hits[0]["chunk_id"] == "bm25"
    assert hits[0]["rank"] == 1
    assert hits[0]["source"]
    assert hits[0]["title"]["fa"]
    assert hits[0]["text"]["en"]
    assert hits[0]["scores"]["rrf"] == hits[0]["score"]
    assert [hit["rank"] for hit in hits] == list(range(1, len(hits) + 1))


def test_search_endpoint_persian_and_modes(client: TestClient) -> None:
    response = client.post(
        "/search",
        json={"query": "ادغام رتبه معکوس RRF", "top_k": 3, "mode": "bm25"},
    )
    assert response.status_code == 200
    payload = response.json()
    assert payload["mode"] == "bm25"
    assert payload["hits"][0]["doc_id"] == "rrf"
    assert payload["hits"][0]["scores"]["rrf"] is None
    assert "‌" not in payload["normalized_query"]

    tfidf_response = client.post(
        "/search", json={"query": "Persian normalization", "top_k": 3, "mode": "tfidf"}
    )
    assert tfidf_response.status_code == 200
    assert tfidf_response.json()["hits"][0]["doc_id"] == "persian-normalization"


def test_search_endpoint_out_of_scope_returns_empty_hits(client: TestClient) -> None:
    response = client.post("/search", json={"query": "What is the capital of France?"})
    assert response.status_code == 200
    payload = response.json()
    assert payload["hits"] == []
    assert payload["confidence"] == 0.0
    assert payload["abstain_recommended"] is True


def test_search_endpoint_validation_errors(client: TestClient) -> None:
    assert client.post("/search", json={"query": "BM25", "mode": "dense"}).status_code == 422
    assert client.post("/search", json={"query": "BM25", "top_k": 0}).status_code == 422
    assert client.post("/search", json={"query": "BM25", "top_k": 21}).status_code == 422
    assert client.post("/search", json={"query": "   "}).status_code == 422
    assert client.post("/search", json={}).status_code == 422


def test_ask_endpoint_english_answer(client: TestClient) -> None:
    response = client.post(
        "/ask",
        json={"question": "What do k1 and b control in Okapi BM25?", "use_llm": False},
    )
    assert response.status_code == 200
    payload = response.json()
    assert payload["answered"] is True
    assert payload["abstained"] is False
    assert payload["language"] == "en"
    assert payload["citations"] == ["bm25"]
    assert "[bm25]" in payload["answer"]
    assert payload["mode"] == "extractive"
    assert payload["notes"] == []
    assert payload["confidence"] >= 0.4
    tools = [entry["tool"] for entry in payload["trace"] if entry["action"] == "tool_call"]
    assert tools == ["search_docs", "get_doc_by_id", "calculate_summary"]
    assert payload["trace"][-1]["decision"] == "answer"


def test_ask_endpoint_persian_answer(client: TestClient) -> None:
    response = client.post(
        "/ask",
        json={"question": "پارامتر b در BM25 چه نقشی در نرمال‌سازی طول سند دارد؟"},
    )
    assert response.status_code == 200
    payload = response.json()
    assert payload["language"] == "fa"
    assert payload["answered"] is True
    assert payload["citations"] == ["bm25"]
    assert "[bm25]" in payload["answer"]
    assert "نرمال" in payload["answer"]


def test_ask_endpoint_abstains_out_of_scope(client: TestClient) -> None:
    english = client.post("/ask", json={"question": "Who won the 2022 FIFA World Cup?"})
    assert english.status_code == 200
    payload = english.json()
    assert payload["answered"] is False
    assert payload["abstained"] is True
    assert payload["citations"] == []
    assert payload["mode"] == "abstain"
    assert payload["trace"][-1]["decision"] == "abstain"

    persian = client.post("/ask", json={"question": "نویسنده کتاب صد سال تنهایی کیست؟"})
    assert persian.status_code == 200
    assert persian.json()["language"] == "fa"
    assert persian.json()["abstained"] is True
    assert "[" not in persian.json()["answer"]


def test_ask_endpoint_validation_errors(client: TestClient) -> None:
    assert client.post("/ask", json={"question": "  "}).status_code == 422
    assert client.post("/ask", json={}).status_code == 422
    assert client.post("/ask", json={"question": "BM25", "language": "de"}).status_code == 422
    assert client.post("/ask", json={"question": "BM25", "top_k": 0}).status_code == 422


def test_eval_endpoint_matches_runner(client: TestClient) -> None:
    response = client.get("/eval", params={"include_details": "false"})
    assert response.status_code == 200
    payload = response.json()
    assert payload["dataset"]["evaluation_questions"] == 16
    assert payload["metrics"]["recall_at_3"] == 1.0
    assert payload["metrics"]["mrr"] == 1.0
    assert payload["metrics"]["citation_accuracy"] == 1.0
    assert payload["metrics"]["abstention_accuracy"] == 1.0
    assert payload["metrics"]["false_answer_rate"] == 0.0
    assert payload.get("questions") is None

    with_details = client.get("/eval")
    assert with_details.status_code == 200
    assert len(with_details.json()["questions"]) == 16


def test_openapi_and_docs_are_exposed(client: TestClient) -> None:
    schema = client.get("/openapi.json")
    assert schema.status_code == 200
    paths = schema.json()["paths"]
    for path in ("/health", "/search", "/ask", "/eval"):
        assert path in paths
    docs = client.get("/docs")
    assert docs.status_code == 200
    assert "text/html" in docs.headers["content-type"]


def test_create_app_can_build_default_components(retriever) -> None:
    app = create_app(retriever=retriever)
    client = TestClient(app)
    assert client.get("/health").status_code == 200
    assert app.state.agent.retriever is retriever
