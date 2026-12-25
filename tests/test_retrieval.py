from __future__ import annotations

import math

import pytest

from rag_agent import Corpus, HybridRetriever, load_eval_questions
from rag_agent.normalization import tokenize
from rag_agent.retrieval import BM25Retriever, RetrievalError, TfidfRetriever, reciprocal_rank_fusion


@pytest.mark.parametrize(
    ("query", "expected_doc"),
    [
        ("What is Retrieval-Augmented Generation?", "rag-overview"),
        ("What do k1 and b control in Okapi BM25?", "bm25"),
        ("How does Reciprocal Rank Fusion combine ranked lists?", "rrf"),
        ("Why does combining lexical and semantic retrieval help search?", "hybrid-retrieval"),
        ("How should Persian text be normalized before indexing?", "persian-normalization"),
        ("How does a RAG agent decide to abstain when evidence is weak?", "abstention"),
        ("ادغام رتبه معکوس (RRF) چگونه رتبه‌ها را ترکیب می‌کند؟", "rrf"),
        ("پارامتر b در BM25 چه نقشی در نرمال‌سازی طول سند دارد؟", "bm25"),
        ("چرا پاسخ‌های RAG باید به منابع ارجاع دهند؟", "citations"),
        ("معیارهای Recall@k و MRR چه چیزی را در ارزیابی بازیابی می‌سنجند؟", "retrieval-metrics"),
    ],
)
def test_bm25_and_tfidf_rank_expected_document_first(
    retriever: HybridRetriever, query: str, expected_doc: str
) -> None:
    doc_ids = retriever._doc_ids
    bm25_scores = retriever.bm25.get_scores(query)
    tfidf_scores = retriever.tfidf.get_scores(query)
    best_bm25 = doc_ids[max(range(len(doc_ids)), key=lambda index: bm25_scores[index])]
    best_tfidf = doc_ids[max(range(len(doc_ids)), key=lambda index: tfidf_scores[index])]
    assert best_bm25 == expected_doc
    assert best_tfidf == expected_doc


def test_rrf_formula_and_ordering() -> None:
    fused = reciprocal_rank_fusion([["a", "b", "c"], ["c", "a", "b"]], k=60)
    assert list(fused) == ["a", "c", "b"]
    assert math.isclose(fused["a"], 1 / 61 + 1 / 62, rel_tol=1e-12)
    assert math.isclose(fused["b"], 1 / 62 + 1 / 63, rel_tol=1e-12)
    assert math.isclose(fused["c"], 1 / 63 + 1 / 61, rel_tol=1e-12)
    assert fused["a"] > fused["c"] > fused["b"]


def test_rrf_k_constant_and_validation() -> None:
    fused = reciprocal_rank_fusion([["a", "b"]], k=0)
    assert fused == {"a": 1.0, "b": 0.5}
    with pytest.raises(RetrievalError):
        reciprocal_rank_fusion([["a"]], k=-1)
    assert reciprocal_rank_fusion([]) == {}


def test_rrf_deduplicates_within_a_single_ranking() -> None:
    fused = reciprocal_rank_fusion([["a", "a", "b"]], k=1)
    assert math.isclose(fused["a"], 1 / 2, rel_tol=1e-12)
    # "b" keeps its original position (3) even though "a" was repeated.
    assert math.isclose(fused["b"], 1 / 4, rel_tol=1e-12)


def test_hybrid_search_returns_ranked_chunks_with_scores(retriever: HybridRetriever) -> None:
    result = retriever.search_with_metadata("What is Okapi BM25?", top_k=5)
    assert result.mode == "hybrid"
    assert result.hits
    assert len(result.hits) <= 5
    assert result.hits[0].doc_id == "bm25"
    assert result.hits[0].rank == 1
    assert [hit.rank for hit in result.hits] == list(range(1, len(result.hits) + 1))
    scores = [hit.score for hit in result.hits]
    assert scores == sorted(scores, reverse=True)
    assert all(score > 0 for score in scores)
    for hit in result.hits:
        assert hit.doc_id in retriever.corpus
        assert hit.chunk_id == hit.doc_id
        assert set(hit.scores) == {"bm25", "tfidf", "rrf"}
        assert hit.scores["rrf"] == hit.score
        assert hit.scores["bm25"] is not None and hit.scores["bm25"] >= 0
        assert hit.scores["tfidf"] is not None and 0 <= hit.scores["tfidf"] <= 1
        payload = hit.to_dict()
        assert payload["doc_id"] == hit.doc_id
        assert payload["title"]["fa"]
        assert payload["source"]
        assert payload["scores"]["rrf"] == hit.score


def test_hybrid_uses_rank_fusion_of_both_retrievers(retriever: HybridRetriever) -> None:
    query = "RRF BM25 TF-IDF hybrid retrieval"
    hits = retriever.search(query, top_k=5, mode="hybrid")
    bm25_ranking = [
        hit.doc_id for hit in retriever.search(query, top_k=5, mode="bm25")
    ]
    tfidf_ranking = [
        hit.doc_id for hit in retriever.search(query, top_k=5, mode="tfidf")
    ]
    expected = reciprocal_rank_fusion([bm25_ranking, tfidf_ranking], k=retriever.rrf_k)
    assert hits
    # The fused order should agree with recomputing RRF on the visible rankings
    # for the documents present in both lists, and the top document must be one
    # of the two retrievers' top-ranked documents.
    top_from_either = {bm25_ranking[0], tfidf_ranking[0]}
    assert hits[0].doc_id in top_from_either
    assert hits[0].doc_id == next(iter(expected))
    assert hits[0].scores["rrf"] == pytest.approx(expected[hits[0].doc_id], abs=1e-6)


@pytest.mark.parametrize("mode", ["bm25", "tfidf"])
def test_single_retriever_modes(retriever: HybridRetriever, mode: str) -> None:
    hits = retriever.search("Reciprocal Rank Fusion RRF", top_k=4, mode=mode)
    assert hits
    assert hits[0].doc_id == "rrf"
    scores = [hit.score for hit in hits]
    assert scores == sorted(scores, reverse=True)
    for hit in hits:
        assert hit.scores["rrf"] is None
        assert hit.score == pytest.approx(hit.scores[mode], abs=1e-6)


def test_persian_query_retrieval_and_normalized_query(retriever: HybridRetriever) -> None:
    result = retriever.search_with_metadata("نرمال‌سازی متن فارسی", top_k=3)
    assert result.hits[0].doc_id == "persian-normalization"
    assert "‌" not in result.normalized_query
    assert "نرمال سازی" in result.normalized_query
    assert result.abstain_recommended is False
    assert result.confidence > result.confidence_threshold


def test_confidence_gate_signals(retriever: HybridRetriever) -> None:
    in_scope = retriever.search_with_metadata("What is Okapi BM25?", top_k=5)
    assert in_scope.confidence > 0.6
    assert in_scope.abstain_recommended is False

    out_of_scope = retriever.search_with_metadata("Who won the 2022 FIFA World Cup?", top_k=5)
    assert out_of_scope.hits == ()
    assert out_of_scope.confidence == 0.0
    assert out_of_scope.abstain_recommended is True

    partial_overlap = retriever.search_with_metadata("Explain quantum entanglement in simple terms")
    assert partial_overlap.abstain_recommended is True

    payload = in_scope.to_dict()
    assert payload["abstain_recommended"] is False
    assert payload["confidence_threshold"] == retriever.confidence_threshold


def test_empty_and_stopword_queries_return_no_hits(retriever: HybridRetriever) -> None:
    for query in ["", "   ", "the and of", "و در به از"]:
        result = retriever.search_with_metadata(query, top_k=5)
        assert result.hits == ()
        assert result.confidence == 0.0
        assert result.abstain_recommended is True


def test_invalid_search_arguments(retriever: HybridRetriever) -> None:
    with pytest.raises(RetrievalError):
        retriever.search("BM25", top_k=0)
    with pytest.raises(RetrievalError):
        retriever.search("BM25", top_k=-3)
    with pytest.raises(RetrievalError):
        retriever.search("BM25", top_k=True)  # type: ignore[arg-type]
    with pytest.raises(RetrievalError):
        retriever.search("BM25", mode="dense")
    with pytest.raises(RetrievalError):
        BM25Retriever(retriever.corpus, b=1.5)
    with pytest.raises(RetrievalError):
        BM25Retriever(retriever.corpus, k1=-1)
    with pytest.raises(RetrievalError):
        HybridRetriever(retriever.corpus, confidence_threshold=1.5)


def test_top_k_larger_than_corpus_is_capped(retriever: HybridRetriever) -> None:
    hits = retriever.search("RAG retrieval BM25 TF-IDF", top_k=100)
    assert 0 < len(hits) <= len(retriever)
    assert len({hit.doc_id for hit in hits}) == len(hits)


def test_bm25_tfidf_classes_match_hybrid_components(corpus: Corpus) -> None:
    bm25 = BM25Retriever(corpus)
    tfidf = TfidfRetriever(corpus)
    query = "Persian normalization ZWNJ digits"
    bm25_scores = bm25.get_scores(query)
    tfidf_scores = tfidf.get_scores(query)
    assert len(bm25_scores) == len(corpus)
    assert len(tfidf_scores) == len(corpus)
    assert all(score >= 0 for score in bm25_scores)
    assert all(0.0 <= score <= 1.0000001 for score in tfidf_scores)
    # Passing pre-tokenized input should give the same result as raw text.
    assert tfidf.get_scores(tokenize(query)) == pytest.approx(tfidf_scores, abs=1e-9)
    assert bm25.get_scores(tokenize(query)) == pytest.approx(bm25_scores, abs=1e-9)


def test_all_eval_answerable_queries_have_relevant_doc_in_top3(retriever: HybridRetriever) -> None:
    for question in load_eval_questions():
        if not question.answerable:
            continue
        top3 = [hit.doc_id for hit in retriever.search(question.question, top_k=3)]
        assert any(doc_id in question.expected_doc_ids for doc_id in top3)
