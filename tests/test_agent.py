from __future__ import annotations

import pytest

from rag_agent import Agent, HybridRetriever
from rag_agent.agent import (
    ABSTAIN_MESSAGE,
    TOOL_SPECS,
    extract_citation_ids,
    split_sentences,
)


def _tool_calls(response) -> list[dict]:
    return [entry for entry in response.trace if entry["action"] == "tool_call"]


def test_extractive_answer_has_valid_inline_citation(agent: Agent) -> None:
    response = agent.answer("What do k1 and b control in Okapi BM25?", language="en")
    assert response.answered is True
    assert response.abstained is False
    assert response.citations == ("bm25",)
    assert response.mode == "extractive"
    assert "[bm25]" in response.answer
    assert extract_citation_ids(response.answer) == ["bm25"]
    assert response.confidence >= agent.confidence_threshold
    assert response.language == "en"
    assert "k1" in response.answer
    payload = response.to_dict()
    assert payload["citations"] == ["bm25"]
    assert payload["answered"] is True
    assert len(payload["trace"]) == len(response.trace)


def test_trace_is_bounded_and_ordered(agent: Agent) -> None:
    response = agent.answer("How should Persian text be normalized before indexing?")
    actions = [entry["action"] for entry in response.trace]
    assert actions == ["tool_call", "tool_call", "tool_call", "final"]
    tools = [entry["tool"] for entry in _tool_calls(response)]
    assert tools == ["search_docs", "get_doc_by_id", "calculate_summary"]
    assert len(_tool_calls(response)) <= agent.max_steps
    assert [entry["step"] for entry in response.trace] == [1, 2, 3, 4]
    assert response.trace[-1]["decision"] == "answer"
    assert response.trace[-1]["citations"] == ["persian-normalization"]
    assert response.trace[-1]["llm"]["requested"] is False
    assert response.trace[-1]["llm"]["used"] is False

    search_obs = response.trace[0]["observation"]
    assert search_obs["hit_count"] >= 1
    assert search_obs["top_doc_ids"][0] == "persian-normalization"
    assert response.trace[1]["arguments"]["doc_id"] == "persian-normalization"
    assert response.trace[1]["observation"]["found"] is True
    summary_obs = response.trace[2]["observation"]
    assert summary_obs["found"] is True
    assert summary_obs["selected_count"] >= 1
    assert summary_obs["language"] == "en"


def test_persian_question_returns_persian_extract_and_citation(agent: Agent) -> None:
    response = agent.answer("پارامتر b در BM25 چه نقشی در نرمال‌سازی طول سند دارد؟")
    assert response.language == "fa"
    assert response.answered is True
    assert response.citations == ("bm25",)
    assert "[bm25]" in response.answer
    assert "نرمال" in response.answer
    # The quoted sentence should come from the Persian half of the document.
    assert any("نرمال‌سازی" in sentence for sentence in split_sentences(response.answer))


def test_auto_language_detection_for_persian(agent: Agent) -> None:
    response = agent.answer("معیارهای Recall@k و MRR چه چیزی را در ارزیابی بازیابی می‌سنجند؟")
    assert response.language == "fa"
    assert response.answered is True
    assert response.citations == ("retrieval-metrics",)


@pytest.mark.parametrize(
    ("question", "language"),
    [
        ("Who won the 2022 FIFA World Cup?", "en"),
        ("What is the boiling point of mercury in Celsius?", "en"),
        ("What is the capital of France?", "en"),
        ("پایتخت کشور استرالیا کدام شهر است؟", "fa"),
        ("نویسنده کتاب صد سال تنهایی کیست؟", "fa"),
        ("بهترین رستوران تهران کجاست؟", "fa"),
    ],
)
def test_out_of_scope_questions_abstain_honestly(
    agent: Agent, question: str, language: str
) -> None:
    response = agent.answer(question)
    assert response.language == language
    assert response.abstained is True
    assert response.answered is False
    assert response.citations == ()
    assert response.mode == "abstain"
    assert response.confidence < agent.confidence_threshold
    assert response.answer == ABSTAIN_MESSAGE[language]
    assert "[" not in response.answer
    assert len(_tool_calls(response)) == 1
    assert response.trace[0]["tool"] == "search_docs"
    assert response.trace[-1]["decision"] == "abstain"
    assert response.trace[-1]["reason"] in {"no_hits", "low_confidence"}


def test_low_confidence_with_hits_abstains(retriever: HybridRetriever) -> None:
    strict_agent = Agent(retriever, confidence_threshold=0.99)
    response = strict_agent.answer("What do k1 and b control in Okapi BM25?")
    assert response.abstained is True
    assert response.confidence < 0.99
    assert response.trace[-1]["reason"] == "low_confidence"
    assert len(_tool_calls(response)) == 1


def test_empty_question_abstains_without_tool_calls(agent: Agent) -> None:
    response = agent.answer("   ")
    assert response.abstained is True
    assert response.citations == ()
    assert _tool_calls(response) == []
    assert response.trace[-1]["reason"] == "empty_question"
    assert response.trace[-1]["decision"] == "abstain"


def test_step_budget_is_enforced(retriever: HybridRetriever) -> None:
    one_step_agent = Agent(retriever, max_steps=1)
    response = one_step_agent.answer("What do k1 and b control in Okapi BM25?")
    assert response.answered is True
    assert response.citations == ("bm25",)
    assert "[bm25]" in response.answer
    assert len(_tool_calls(response)) == 1
    assert [entry["tool"] for entry in _tool_calls(response)] == ["search_docs"]
    assert "budget_exhausted_fallback" in response.notes
    assert len(response.trace) == 2

    two_step_agent = Agent(retriever, max_steps=2)
    response = two_step_agent.answer("What do k1 and b control in Okapi BM25?")
    assert response.answered is True
    assert response.citations == ("bm25",)
    assert [entry["tool"] for entry in _tool_calls(response)] == [
        "search_docs",
        "get_doc_by_id",
    ]
    assert "budget_exhausted_fallback" in response.notes

    with pytest.raises(ValueError):
        Agent(retriever, max_steps=0)


def test_tool_specs_expose_required_tools() -> None:
    names = {spec["function"]["name"] for spec in TOOL_SPECS}
    assert names == {"search_docs", "get_doc_by_id", "calculate_summary"}
    for spec in TOOL_SPECS:
        assert spec["type"] == "function"
        assert "parameters" in spec["function"]


def test_get_doc_by_id_tool(agent: Agent) -> None:
    found = agent.get_doc_by_id("rrf")
    assert found["found"] is True
    assert found["doc_id"] == "rrf"
    assert "Reciprocal Rank Fusion" in found["title"]["en"]
    assert found["text"]["fa"]
    assert found["tags"]

    missing = agent.get_doc_by_id("does-not-exist")
    assert missing == {
        "found": False,
        "error": "document_not_found",
        "doc_id": "does-not-exist",
    }


def test_calculate_summary_tool(agent: Agent) -> None:
    english = agent.calculate_summary(
        "bm25", query="What do k1 and b control?", language="en", max_sentences=3
    )
    assert english["found"] is True
    assert english["language"] == "en"
    assert english["selected_sentences"]
    assert "k1" in english["summary"]
    assert "parameter b" in english["summary"]
    assert english["sentence_count"] >= 2
    assert english["word_count"] > 20
    assert english["character_count"] == len(agent.corpus["bm25"].text_en)
    scores = [item["score"] for item in english["selected_sentences"]]
    assert scores == sorted(scores, reverse=True) or len(scores) > 1

    persian = agent.calculate_summary("rrf", query="ادغام رتبه معکوس", language="fa")
    assert persian["language"] == "fa"
    assert "ادغام رتبه معکوس" in persian["summary"]
    assert any("\u0600" <= char <= "\u06ff" for char in persian["summary"])

    inferred = agent.calculate_summary("rrf", query="ادغام رتبه معکوس")
    assert inferred["language"] == "fa"

    missing = agent.calculate_summary("missing", query="anything")
    assert missing["found"] is False
    assert missing["error"] == "document_not_found"


def test_search_docs_tool_shape(agent: Agent) -> None:
    payload = agent.search_docs("What is Okapi BM25?", top_k=3)
    assert payload["mode"] == "hybrid"
    assert payload["hits"][0]["doc_id"] == "bm25"
    assert "confidence" in payload
    assert "abstain_recommended" in payload
    assert len(payload["hits"]) <= 3


def test_extract_citation_ids_and_sentence_split() -> None:
    assert extract_citation_ids("A [rrf] and B [bm25] and again [rrf].") == ["rrf", "bm25"]
    assert extract_citation_ids("no citations here") == []
    sentences = split_sentences("The original paper by Lewis et al. (2020) paired two models. RAG grounds answers. BM25 is sparse.")
    assert len(sentences) == 3
    assert sentences[0].endswith("models.")
    assert sentences[-1] == "BM25 is sparse."


def test_agent_validation(retriever: HybridRetriever) -> None:
    with pytest.raises(TypeError):
        Agent("not a retriever")  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        Agent(retriever, confidence_threshold=1.5)
    with pytest.raises(ValueError):
        Agent(retriever, top_k=0)
    with pytest.raises(ValueError):
        Agent(retriever, max_sentences=0)
