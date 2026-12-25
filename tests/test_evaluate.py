from __future__ import annotations

import json
from pathlib import Path

import pytest

from rag_agent import Agent, HybridRetriever, load_eval_questions
from rag_agent.corpus import resolve_data_dir
from rag_agent.evaluate import (
    METRIC_DEFINITIONS,
    format_summary,
    main,
    run_evaluation,
    save_report,
)


def test_run_evaluation_returns_real_metrics(agent: Agent, retriever: HybridRetriever) -> None:
    report = run_evaluation(agent=agent, retriever=retriever)
    assert report["dataset"]["documents"] == 18
    assert report["dataset"]["evaluation_questions"] == 16
    assert report["dataset"]["answerable"] == 12
    assert report["dataset"]["unanswerable"] == 4
    assert report["dataset"]["languages"] == {"en": 8, "fa": 8}
    assert report["configuration"]["rrf_k"] == retriever.rrf_k
    assert report["configuration"]["confidence_threshold"] == agent.confidence_threshold
    assert report["configuration"]["llm_used_for_eval"] is False
    assert report["configuration"]["offline_by_default"] is True

    metrics = report["metrics"]
    assert metrics == {
        "recall_at_3": 1.0,
        "mrr": 1.0,
        "citation_accuracy": 1.0,
        "answer_coverage": 1.0,
        "abstention_accuracy": 1.0,
        "false_answer_rate": 0.0,
        "overall_decision_accuracy": 1.0,
    }
    for key in METRIC_DEFINITIONS:
        assert key in metrics
        assert 0.0 <= metrics[key] <= 1.0
    assert set(report["definitions"]) == set(METRIC_DEFINITIONS)

    for language in ("en", "fa"):
        assert report["by_language"][language]["questions"] == 8
        assert report["by_language"][language]["recall_at_3"] == 1.0
        assert report["by_language"][language]["false_answer_rate"] == 0.0


def test_evaluation_details_are_consistent(agent: Agent, retriever: HybridRetriever) -> None:
    report = run_evaluation(agent=agent, retriever=retriever)
    details = report["questions"]
    assert len(details) == 16
    by_id = {item["id"]: item for item in details}

    for item in details:
        assert 0.0 <= item["confidence"] <= 1.0
        assert item["trace_steps"] >= 2
        assert set(item["citations"]) == set(item["inline_citation_ids"])
        if item["answerable"]:
            assert item["recall_at_3"] is True
            assert item["reciprocal_rank"] == 1.0
            assert item["answered"] is True
            assert item["citation_correct"] is True
            assert item["citations"]
            assert all(cid in retriever.corpus for cid in item["citations"])
            assert set(item["citations"]).issubset(item["expected_doc_ids"])
        else:
            assert item["recall_at_3"] is None
            assert item["reciprocal_rank"] is None
            assert item["citation_correct"] is None
            assert item["answered"] is False
            assert item["abstained"] is True
            assert item["citations"] == []

    assert by_id["q02"]["citations"] == ["bm25"]
    assert by_id["q08"]["citations"] == ["bm25"]
    assert by_id["q13"]["abstained"] is True


def test_report_is_json_serializable_and_utf8_preserving(
    agent: Agent, retriever: HybridRetriever, tmp_path: Path
) -> None:
    report = run_evaluation(agent=agent, retriever=retriever)
    output = tmp_path / "nested" / "eval_report.json"
    saved = save_report(report, output)
    assert saved == output
    raw = output.read_text(encoding="utf-8")
    assert "ادغام رتبه" in raw  # Persian answers are stored as UTF-8, not escaped
    loaded = json.loads(raw)
    assert loaded["metrics"] == report["metrics"]
    assert len(loaded["questions"]) == 16


def test_cli_writes_report_and_prints_summary(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    output = tmp_path / "report.json"
    exit_code = main(["--output", str(output), "--no-details"])
    assert exit_code == 0
    assert output.exists()
    report = json.loads(output.read_text(encoding="utf-8"))
    assert "questions" not in report
    assert report["metrics"]["recall_at_3"] == 1.0
    captured = capsys.readouterr().out
    assert "Recall@3:" in captured
    assert "False-Answer Rate:" in captured
    assert "Report saved to:" in captured


def test_threshold_override_changes_abstention_behavior() -> None:
    strict = run_evaluation(
        data_dir=str(resolve_data_dir()),
        confidence_threshold=0.99,
        include_details=False,
    )
    metrics = strict["metrics"]
    assert metrics["answer_coverage"] == 0.0
    assert metrics["citation_accuracy"] == 0.0
    assert metrics["abstention_accuracy"] == 1.0
    assert metrics["false_answer_rate"] == 0.0
    # Only the four unanswerable questions have the desired outcome.
    assert metrics["overall_decision_accuracy"] == 0.25
    assert strict["configuration"]["confidence_threshold"] == 0.99


def test_custom_question_subset(agent: Agent, retriever: HybridRetriever) -> None:
    all_questions = load_eval_questions()
    subset = [q for q in all_questions if q.id in {"q02", "q15"}]
    report = run_evaluation(agent=agent, retriever=retriever, questions=subset)
    assert report["dataset"]["evaluation_questions"] == 2
    assert report["dataset"]["answerable"] == 1
    assert report["dataset"]["unanswerable"] == 1
    assert report["metrics"]["citation_accuracy"] == 1.0
    assert report["metrics"]["abstention_accuracy"] == 1.0
    with pytest.raises(ValueError):
        run_evaluation(agent=agent, retriever=retriever, questions=[])


def test_format_summary_contains_all_defined_metrics(agent: Agent, retriever: HybridRetriever) -> None:
    text = format_summary(run_evaluation(agent=agent, retriever=retriever))
    for label in [
        "corpus documents",
        "answerable",
        "Recall@3",
        "MRR",
        "Citation Accuracy",
        "Answer Coverage",
        "Abstention Accuracy",
        "False-Answer Rate",
        "Overall Decision Accuracy",
    ]:
        assert label in text
