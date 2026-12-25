from __future__ import annotations

import json
from pathlib import Path

import pytest

from rag_agent.corpus import (
    Corpus,
    CorpusError,
    load_eval_questions,
    resolve_data_dir,
)
from rag_agent.normalization import detect_language


REQUIRED_TOPICS = {
    "rag-overview",
    "hybrid-retrieval",
    "bm25",
    "tfidf",
    "rrf",
    "persian-normalization",
    "chunking",
    "citations",
    "abstention",
    "retrieval-metrics",
    "extractive-vs-abstractive",
    "tool-calling-agent",
    "fastapi",
    "docker",
    "pytest",
    "openai-compatible-api",
}


def test_corpus_size_and_ids(corpus: Corpus) -> None:
    assert 15 <= len(corpus) <= 20
    assert len(corpus) == 18
    assert len(set(corpus.ids)) == len(corpus)
    assert REQUIRED_TOPICS.issubset(set(corpus.ids))


def test_every_document_is_bilingual_and_nonempty(corpus: Corpus) -> None:
    for doc in corpus:
        assert doc.id == doc.chunk_id == doc.doc_id
        assert doc.title_en.strip() and doc.title_fa.strip()
        assert doc.text_en.strip() and doc.text_fa.strip()
        assert detect_language(doc.title_fa) == "fa"
        assert detect_language(doc.title_en) == "en"
        assert doc.tags
        assert doc.source
        assert doc.title("en") == doc.title_en
        assert doc.title("fa") == doc.title_fa
        assert doc.text("en") == doc.text_en
        assert doc.text("fa") == doc.text_fa
        payload = doc.to_dict()
        assert payload["title"]["en"] == doc.title_en
        assert payload["text"]["fa"] == doc.text_fa


def test_corpus_lookup(corpus: Corpus) -> None:
    assert corpus.get("bm25") is not None
    assert corpus["rrf"].title_en.startswith("Reciprocal")
    assert "missing-doc" not in corpus
    assert corpus.get("missing-doc") is None
    with pytest.raises(KeyError):
        _ = corpus["missing-doc"]


def test_eval_questions_are_balanced_and_valid(corpus: Corpus) -> None:
    questions = load_eval_questions()
    assert len(questions) == 16
    answerable = [q for q in questions if q.answerable]
    unanswerable = [q for q in questions if not q.answerable]
    assert len(answerable) == 12
    assert len(unanswerable) == 4
    assert sum(q.language == "en" for q in questions) == 8
    assert sum(q.language == "fa" for q in questions) == 8

    ids = [q.id for q in questions]
    assert len(ids) == len(set(ids))
    for q in questions:
        assert q.question.strip()
        assert q.language in {"en", "fa"}
        assert detect_language(q.question) == q.language
        if q.answerable:
            assert q.expected_doc_ids
            assert all(doc_id in corpus for doc_id in q.expected_doc_ids)
        else:
            assert q.expected_doc_ids == ()


def test_corpus_errors_for_missing_or_malformed_files(tmp_path: Path) -> None:
    with pytest.raises(CorpusError, match="not found"):
        Corpus.from_jsonl(tmp_path / "missing.jsonl")

    bad_json = tmp_path / "docs.jsonl"
    bad_json.write_text("{not json}\n", encoding="utf-8")
    with pytest.raises(CorpusError, match="invalid JSON"):
        Corpus.from_jsonl(bad_json)

    incomplete = tmp_path / "incomplete.jsonl"
    incomplete.write_text(json.dumps({"id": "x", "title_en": "X"}) + "\n", encoding="utf-8")
    with pytest.raises(CorpusError, match="title_fa"):
        Corpus.from_jsonl(incomplete)

    duplicate = tmp_path / "duplicate.jsonl"
    doc = {
        "id": "same",
        "title_en": "T",
        "title_fa": "ت",
        "text_en": "Body",
        "text_fa": "متن",
        "tags": ["x"],
        "source": "s",
    }
    duplicate.write_text(json.dumps(doc) + "\n" + json.dumps(doc) + "\n", encoding="utf-8")
    with pytest.raises(CorpusError, match="Duplicate"):
        Corpus.from_jsonl(duplicate)

    bad_eval = tmp_path / "eval_qa.jsonl"
    bad_eval.write_text(
        json.dumps(
            {"id": "q", "question": "Q?", "language": "en", "answerable": True, "expected_doc_ids": []}
        )
        + "\n",
        encoding="utf-8",
    )
    with pytest.raises(CorpusError, match="expected_doc_ids"):
        load_eval_questions(bad_eval)


def test_resolve_data_dir_prefers_argument_and_env(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    assert resolve_data_dir(tmp_path) == tmp_path
    monkeypatch.setenv("RAG_AGENT_DATA_DIR", str(tmp_path))
    assert resolve_data_dir() == tmp_path
    monkeypatch.delenv("RAG_AGENT_DATA_DIR")
    resolved = resolve_data_dir()
    assert (resolved / "docs.jsonl").exists()
