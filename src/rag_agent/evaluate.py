"""Automated evaluation runner for the hybrid RAG agent.

Run from the repository root after installing the package::

    python -m rag_agent.evaluate --output eval_report.json

The report contains real measurements from the bundled bilingual evaluation
set.  No LLM or paid API is used by default: deterministic hybrid retrieval and
extractive synthesis make every number reproducible offline.
"""

from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable, Sequence

from .agent import Agent, extract_citation_ids
from .corpus import Corpus, EvalQuestion, load_eval_questions, resolve_data_dir
from .retrieval import HybridRetriever

METRIC_DEFINITIONS: dict[str, str] = {
    "recall_at_3": (
        "Share of answerable questions whose expected source document appears in "
        "the top 3 hybrid retrieval results (document-level recall)."
    ),
    "mrr": (
        "Mean Reciprocal Rank over answerable questions: mean of 1/rank of the "
        "first expected document in the full hybrid ranking (0 if not retrieved)."
    ),
    "citation_accuracy": (
        "Share of answerable questions whose final answer cites at least one "
        "existing, expected source document, cites no non-expected or unknown ID, "
        "and includes the matching inline [doc_id] marker."
    ),
    "answer_coverage": (
        "Share of answerable questions for which the agent returned an answer "
        "instead of abstaining."
    ),
    "abstention_accuracy": (
        "Share of unanswerable questions on which the agent correctly abstained "
        "(higher is better)."
    ),
    "false_answer_rate": (
        "Share of unanswerable questions on which the agent answered instead of "
        "abstaining (1 - abstention_accuracy; lower is better)."
    ),
    "overall_decision_accuracy": (
        "Share of all questions with the desired outcome: an answered answerable "
        "question with a correct citation, or a correctly abstained unanswerable "
        "question."
    ),
}


def _round(value: float) -> float:
    return round(float(value), 4)


def _question_detail(
    question: EvalQuestion,
    retrieved_doc_ids: Sequence[str],
    retrieval_hits: Sequence[dict[str, Any]],
    agent_response: dict[str, Any],
    corpus: Corpus,
) -> dict[str, Any]:
    expected = list(question.expected_doc_ids)
    expected_set = set(expected)
    retrieved_list = list(retrieved_doc_ids)
    first_rank: int | None = None
    if expected_set:
        for position, doc_id in enumerate(retrieved_list, start=1):
            if doc_id in expected_set:
                first_rank = position
                break
    recall = None
    reciprocal_rank = None
    if question.answerable:
        recall = any(doc_id in expected_set for doc_id in retrieved_list[:3])
        reciprocal_rank = (1.0 / first_rank) if first_rank else 0.0

    citations = list(agent_response.get("citations", []))
    inline_ids = extract_citation_ids(agent_response.get("answer", ""))
    citations_exist = all(doc_id in corpus for doc_id in citations)
    all_citations_relevant = bool(citations) and all(doc_id in expected_set for doc_id in citations)
    inline_matches = set(inline_ids) == set(citations) and len(inline_ids) == len(citations)
    citation_correct: bool | None = None
    if question.answerable:
        citation_correct = bool(
            agent_response.get("answered")
            and citations
            and citations_exist
            and all_citations_relevant
            and inline_matches
        )

    return {
        "id": question.id,
        "question": question.question,
        "language": question.language,
        "answerable": question.answerable,
        "category": question.category,
        "expected_doc_ids": expected,
        "retrieved_doc_ids": retrieved_list,
        "retrieved_top3": [
            {
                "rank": hit.get("rank"),
                "doc_id": hit.get("doc_id"),
                "score": hit.get("score"),
            }
            for hit in retrieval_hits[:3]
        ],
        "first_relevant_rank": first_rank,
        "recall_at_3": recall,
        "reciprocal_rank": reciprocal_rank,
        "confidence": agent_response.get("confidence", 0.0),
        "answered": bool(agent_response.get("answered")),
        "abstained": bool(agent_response.get("abstained")),
        "citations": citations,
        "inline_citation_ids": inline_ids,
        "citation_correct": citation_correct,
        "answer": agent_response.get("answer", ""),
        "mode": agent_response.get("mode", ""),
        "trace_steps": len(agent_response.get("trace", [])),
    }


def _mean(values: Iterable[float]) -> float:
    values = list(values)
    return _round(sum(values) / len(values)) if values else 0.0


def run_evaluation(
    *,
    agent: Agent | None = None,
    retriever: HybridRetriever | None = None,
    questions: Sequence[EvalQuestion] | None = None,
    data_dir: str | None = None,
    confidence_threshold: float | None = None,
    include_details: bool = True,
) -> dict[str, Any]:
    """Evaluate retrieval and the full agent on the bilingual QA dataset."""

    resolved_data_dir = resolve_data_dir(data_dir)
    if retriever is None:
        corpus = Corpus.from_jsonl(data_dir=resolved_data_dir)
        retriever = HybridRetriever(corpus, confidence_threshold=confidence_threshold if confidence_threshold is not None else 0.40)
    else:
        corpus = retriever.corpus
    if agent is None:
        agent = Agent(
            retriever,
            confidence_threshold=confidence_threshold
            if confidence_threshold is not None
            else retriever.confidence_threshold,
        )
    if questions is None:
        questions = load_eval_questions(data_dir=resolved_data_dir)
    questions = list(questions)
    if not questions:
        raise ValueError("Evaluation requires at least one question")

    # Retrieve the full ranking for retrieval metrics (MRR uses all ranks).
    full_depth = max(1, len(retriever.documents))
    details: list[dict[str, Any]] = []
    for question in questions:
        ranking = retriever.search(question.question, top_k=full_depth, mode="hybrid")
        ranking_dicts = [hit.to_dict() for hit in ranking]
        retrieved_ids = [hit.doc_id for hit in ranking]
        response = agent.answer(question.question, language=question.language)
        details.append(
            _question_detail(
                question,
                retrieved_ids,
                ranking_dicts,
                response.to_dict(),
                corpus,
            )
        )

    answerable_details = [item for item in details if item["answerable"]]
    unanswerable_details = [item for item in details if not item["answerable"]]

    recall_at_3 = _mean(
        1.0 if item["recall_at_3"] else 0.0 for item in answerable_details
    )
    mrr = _mean(item["reciprocal_rank"] or 0.0 for item in answerable_details)
    answer_coverage = _mean(
        1.0 if item["answered"] else 0.0 for item in answerable_details
    )
    citation_accuracy = _mean(
        1.0 if item["citation_correct"] else 0.0 for item in answerable_details
    )
    abstention_accuracy = _mean(
        1.0 if item["abstained"] else 0.0 for item in unanswerable_details
    )
    false_answer_rate = _mean(
        1.0 if item["answered"] else 0.0 for item in unanswerable_details
    )
    correct_decisions = sum(
        1
        for item in details
        if (
            item["answerable"]
            and item["citation_correct"]
            or (not item["answerable"] and item["abstained"])
        )
    )
    overall_decision_accuracy = _round(correct_decisions / len(details))

    metrics = {
        "recall_at_3": recall_at_3,
        "mrr": mrr,
        "citation_accuracy": citation_accuracy,
        "answer_coverage": answer_coverage,
        "abstention_accuracy": abstention_accuracy,
        "false_answer_rate": false_answer_rate,
        "overall_decision_accuracy": overall_decision_accuracy,
    }

    by_language: dict[str, Any] = {}
    for language in ("en", "fa"):
        subset = [item for item in details if item["language"] == language]
        ans = [item for item in subset if item["answerable"]]
        unans = [item for item in subset if not item["answerable"]]
        by_language[language] = {
            "questions": len(subset),
            "answerable": len(ans),
            "unanswerable": len(unans),
            "recall_at_3": _mean(1.0 if item["recall_at_3"] else 0.0 for item in ans),
            "mrr": _mean(item["reciprocal_rank"] or 0.0 for item in ans),
            "citation_accuracy": _mean(
                1.0 if item["citation_correct"] else 0.0 for item in ans
            ),
            "abstention_accuracy": _mean(
                1.0 if item["abstained"] else 0.0 for item in unans
            ),
            "false_answer_rate": _mean(
                1.0 if item["answered"] else 0.0 for item in unans
            ),
        }

    report: dict[str, Any] = {
        "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "dataset": {
            "documents": len(corpus),
            "evaluation_questions": len(questions),
            "answerable": len(answerable_details),
            "unanswerable": len(unanswerable_details),
            "languages": {
                "en": sum(1 for q in questions if q.language == "en"),
                "fa": sum(1 for q in questions if q.language == "fa"),
            },
        },
        "configuration": {
            "retrieval": "hybrid: BM25 + TF-IDF fused with Reciprocal Rank Fusion",
            "rrf_k": retriever.rrf_k,
            "confidence_threshold": agent.confidence_threshold,
            "top_k_search": agent.top_k,
            "max_steps": agent.max_steps,
            "llm_rewrite": bool(agent.use_llm),
            "llm_used_for_eval": any(item.get("mode") == "llm_rewrite" for item in details),
            "offline_by_default": True,
        },
        "metrics": metrics,
        "definitions": METRIC_DEFINITIONS,
        "by_language": by_language,
    }
    if include_details:
        report["questions"] = details
    return report


def save_report(report: dict[str, Any], output_path: str | Path) -> Path:
    path = Path(output_path)
    if path.parent and str(path.parent) not in ("", "."):
        path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        json.dump(report, handle, ensure_ascii=False, indent=2)
        handle.write("\n")
    return path


def format_summary(report: dict[str, Any]) -> str:
    metrics = report["metrics"]
    dataset = report["dataset"]
    lines = [
        "Hybrid RAG Agent Evaluation",
        f"  corpus documents: {dataset['documents']}",
        f"  questions: {dataset['evaluation_questions']} "
        f"({dataset['answerable']} answerable, {dataset['unanswerable']} unanswerable)",
        f"  Recall@3:                  {metrics['recall_at_3']:.4f}",
        f"  MRR:                       {metrics['mrr']:.4f}",
        f"  Citation Accuracy:         {metrics['citation_accuracy']:.4f}",
        f"  Answer Coverage:           {metrics['answer_coverage']:.4f}",
        f"  Abstention Accuracy:       {metrics['abstention_accuracy']:.4f}",
        f"  False-Answer Rate:         {metrics['false_answer_rate']:.4f}",
        f"  Overall Decision Accuracy: {metrics['overall_decision_accuracy']:.4f}",
    ]
    return "\n".join(lines)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Run the offline bilingual RAG evaluation and save eval_report.json"
    )
    parser.add_argument(
        "--output",
        default="eval_report.json",
        help="Path of the JSON report to write (default: ./eval_report.json)",
    )
    parser.add_argument(
        "--data-dir",
        default=None,
        help="Directory containing docs.jsonl and eval_qa.jsonl",
    )
    parser.add_argument(
        "--threshold",
        type=float,
        default=None,
        help="Override the abstention confidence threshold",
    )
    parser.add_argument(
        "--no-details",
        action="store_true",
        help="Omit per-question details from the JSON report",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    report = run_evaluation(
        data_dir=args.data_dir,
        confidence_threshold=args.threshold,
        include_details=not args.no_details,
    )
    saved = save_report(report, args.output)
    print(format_summary(report))
    print(f"Report saved to: {saved}")
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
