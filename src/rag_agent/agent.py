"""Deterministic tool-calling agent with extractive citations and abstention.

The default controller runs fully offline.  It calls three tools in a bounded
trace -- ``search_docs``, ``get_doc_by_id``, and ``calculate_summary`` -- and
synthesizes an answer by quoting complete sentences from the top document with
an inline ``[doc_id]`` citation.  When retrieval confidence is below the
configured threshold it abstains instead of guessing.  An optional
OpenAI-compatible rewrite can be enabled explicitly; it never changes the
citation set and falls back to the extractive answer on any problem.
"""

from __future__ import annotations

import os
import re
from dataclasses import dataclass, field
from typing import Any, Mapping, Sequence

from .llm import LLMAdapterError, OpenAICompatibleClient
from .normalization import detect_language, tokenize
from .retrieval import HybridRetriever, RetrievalError

CITATION_RE = re.compile(r"\[([A-Za-z0-9][A-Za-z0-9_.-]*)\]")
_SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?؟])\s+(?=[A-Za-z\u0600-\u06FF])")
_WHITESPACE_RE = re.compile(r"\s+")

ABSTAIN_MESSAGE = {
    "en": "I do not have enough evidence in the knowledge base to answer this question confidently.",
    "fa": "شواهد کافی در پایگاه دانش برای پاسخ مطمئن به این پرسش وجود ندارد.",
}

TOOL_SPECS: list[dict[str, Any]] = [
    {
        "type": "function",
        "function": {
            "name": "search_docs",
            "description": "Hybrid BM25 + TF-IDF + RRF search over the knowledge base.",
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {"type": "string"},
                    "top_k": {"type": "integer", "minimum": 1, "maximum": 10, "default": 5},
                    "mode": {"type": "string", "enum": ["hybrid", "bm25", "tfidf"], "default": "hybrid"},
                },
                "required": ["query"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "get_doc_by_id",
            "description": "Fetch one full bilingual document by its stable document ID.",
            "parameters": {
                "type": "object",
                "properties": {"doc_id": {"type": "string"}},
                "required": ["doc_id"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "calculate_summary",
            "description": (
                "Select the most query-relevant complete sentences from a document "
                "and return extractive summary statistics."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "doc_id": {"type": "string"},
                    "query": {"type": "string", "default": ""},
                    "language": {"type": "string", "enum": ["en", "fa"]},
                    "max_sentences": {"type": "integer", "minimum": 1, "maximum": 4, "default": 3},
                },
                "required": ["doc_id"],
            },
        },
    },
]


def extract_citation_ids(text: str) -> list[str]:
    """Return citation IDs in order of first appearance (deduplicated)."""

    seen: set[str] = set()
    ordered: list[str] = []
    for match in CITATION_RE.findall(text or ""):
        if match not in seen:
            seen.add(match)
            ordered.append(match)
    return ordered


def split_sentences(text: str) -> list[str]:
    """Split English/Persian text into sentence-like spans without dropping text."""

    cleaned = (text or "").strip()
    if not cleaned:
        return []
    parts = [part.strip() for part in _SENTENCE_SPLIT_RE.split(cleaned)]
    return [part for part in parts if part]


@dataclass(frozen=True)
class AgentResponse:
    """Final answer plus the complete bounded execution trace."""

    question: str
    language: str
    answer: str
    answered: bool
    abstained: bool
    citations: tuple[str, ...] = ()
    confidence: float = 0.0
    mode: str = "abstain"
    trace: tuple[dict[str, Any], ...] = ()
    notes: tuple[str, ...] = field(default_factory=tuple)

    def to_dict(self) -> dict[str, Any]:
        return {
            "question": self.question,
            "language": self.language,
            "answer": self.answer,
            "answered": self.answered,
            "abstained": self.abstained,
            "citations": list(self.citations),
            "confidence": self.confidence,
            "mode": self.mode,
            "trace": list(self.trace),
            "notes": list(self.notes),
        }


class Agent:
    """Bounded tool-calling controller over a :class:`HybridRetriever`."""

    def __init__(
        self,
        retriever: HybridRetriever,
        *,
        confidence_threshold: float | None = None,
        top_k: int = 5,
        max_steps: int = 6,
        max_sentences: int = 3,
        use_llm: bool | None = None,
        llm_client: OpenAICompatibleClient | None = None,
    ) -> None:
        if not isinstance(retriever, HybridRetriever):
            raise TypeError("Agent requires a HybridRetriever")
        if confidence_threshold is None:
            confidence_threshold = retriever.confidence_threshold
        if not 0.0 <= confidence_threshold <= 1.0:
            raise RetrievalError("confidence_threshold must be within [0, 1]")
        if not isinstance(max_steps, int) or max_steps < 1:
            raise ValueError("max_steps must be a positive integer")
        if not isinstance(top_k, int) or top_k < 1:
            raise ValueError("top_k must be a positive integer")
        if not isinstance(max_sentences, int) or max_sentences < 1:
            raise ValueError("max_sentences must be a positive integer")
        self.retriever = retriever
        self.corpus = retriever.corpus
        self.confidence_threshold = float(confidence_threshold)
        self.top_k = top_k
        self.max_steps = max_steps
        self.max_sentences = max_sentences
        if use_llm is None:
            use_llm = (os.getenv("RAG_AGENT_USE_LLM", "") or "").strip().lower() in {
                "1",
                "true",
                "yes",
                "on",
            }
        self.use_llm = bool(use_llm)
        self.llm_client = llm_client

    # ------------------------------------------------------------------
    # Tools (public so they can be unit-tested and reused by an LLM planner)
    # ------------------------------------------------------------------
    def search_docs(self, query: str, top_k: int = 5, mode: str = "hybrid") -> dict[str, Any]:
        result = self.retriever.search_with_metadata(query, top_k=top_k, mode=mode)
        return result.to_dict()

    def get_doc_by_id(self, doc_id: str) -> dict[str, Any]:
        doc = self.corpus.get(doc_id)
        if doc is None:
            return {"found": False, "error": "document_not_found", "doc_id": doc_id}
        return {"found": True, **doc.to_dict()}

    def calculate_summary(
        self,
        doc_id: str,
        query: str = "",
        language: str | None = None,
        max_sentences: int | None = None,
    ) -> dict[str, Any]:
        doc = self.corpus.get(doc_id)
        if doc is None:
            return {"found": False, "error": "document_not_found", "doc_id": doc_id}
        if language not in ("en", "fa"):
            language = detect_language(query) if query else "en"
        if max_sentences is None:
            max_sentences = self.max_sentences
        try:
            max_sentences = max(1, min(int(max_sentences), 4))
        except (TypeError, ValueError):
            max_sentences = self.max_sentences
        text = doc.text(language)
        selected = self._select_sentences(text, query, max_sentences)
        summary = " ".join(item["text"] for item in selected).strip()
        return {
            "found": True,
            "doc_id": doc_id,
            "language": language,
            "summary": summary,
            "selected_sentences": selected,
            "sentence_count": len(split_sentences(text)),
            "word_count": len(_WHITESPACE_RE.findall(text)),
            "character_count": len(text),
        }

    # ------------------------------------------------------------------
    # Public answer API
    # ------------------------------------------------------------------
    def answer(
        self,
        question: str,
        *,
        language: str | None = None,
        top_k: int | None = None,
        use_llm: bool | None = None,
    ) -> AgentResponse:
        raw_question = question if isinstance(question, str) else ""
        requested_language = language if language in ("en", "fa") else None
        answer_language = requested_language or detect_language(raw_question)
        trace: list[dict[str, Any]] = []
        notes: list[str] = []

        if not raw_question.strip():
            self._append_final(
                trace,
                decision="abstain",
                reason="empty_question",
                confidence=0.0,
                citations=[],
                threshold=self.confidence_threshold,
            )
            return AgentResponse(
                question=raw_question,
                language=answer_language,
                answer=ABSTAIN_MESSAGE[answer_language],
                answered=False,
                abstained=True,
                confidence=0.0,
                mode="abstain",
                trace=tuple(trace),
            )

        # Step 1: retrieve candidates with the hybrid retriever.
        search_args = {
            "query": raw_question,
            "top_k": self.top_k if top_k is None else top_k,
            "mode": "hybrid",
        }
        search_result = self._call_tool(trace, "search_docs", search_args)
        hits = search_result.get("hits", [])
        confidence = float(search_result.get("confidence", 0.0))

        # Confidence gate: abstain instead of answering from weak evidence.
        if not hits or confidence < self.confidence_threshold:
            reason = "no_hits" if not hits else "low_confidence"
            self._append_final(
                trace,
                decision="abstain",
                reason=reason,
                confidence=confidence,
                citations=[],
                threshold=self.confidence_threshold,
            )
            return AgentResponse(
                question=raw_question,
                language=answer_language,
                answer=ABSTAIN_MESSAGE[answer_language],
                answered=False,
                abstained=True,
                confidence=confidence,
                mode="abstain",
                trace=tuple(trace),
            )

        top_hit = hits[0]
        doc_id = top_hit["doc_id"]
        doc_text: str | None = None

        # Step 2: fetch the authoritative document (if budget allows).
        if self._can_call(trace):
            doc_result = self._call_tool(trace, "get_doc_by_id", {"doc_id": doc_id})
            if doc_result.get("found"):
                doc_text = doc_result["text"][answer_language]
            else:  # defensive: a retriever hit should always exist in the corpus
                notes.append("document_lookup_failed")
        if doc_text is None:
            doc_text = top_hit["text"][answer_language]

        # Step 3: extractive sentence selection (if budget allows).
        summary_text = ""
        budget_fallback = False
        if self._can_call(trace):
            summary_args = {
                "doc_id": doc_id,
                "query": raw_question,
                "language": answer_language,
                "max_sentences": self.max_sentences,
            }
            summary_result = self._call_tool(trace, "calculate_summary", summary_args)
            if summary_result.get("found"):
                summary_text = str(summary_result.get("summary", "")).strip()
            else:
                notes.append("summary_lookup_failed")
        else:
            budget_fallback = True

        if not summary_text:
            local = self._select_sentences(doc_text, raw_question, self.max_sentences)
            summary_text = " ".join(item["text"] for item in local).strip()
            if budget_fallback:
                notes.append("budget_exhausted_fallback")

        if not summary_text:
            self._append_final(
                trace,
                decision="abstain",
                reason="no_extractable_sentence",
                confidence=confidence,
                citations=[],
                threshold=self.confidence_threshold,
            )
            return AgentResponse(
                question=raw_question,
                language=answer_language,
                answer=ABSTAIN_MESSAGE[answer_language],
                answered=False,
                abstained=True,
                confidence=confidence,
                mode="abstain",
                trace=tuple(trace),
                notes=tuple(notes),
            )

        # Extractive synthesis: quoted sentence(s) + inline [doc_id] citation.
        extractive_answer = f"{summary_text} [{doc_id}]"
        final_answer = extractive_answer
        mode = "extractive"
        citations: tuple[str, ...] = (doc_id,)

        # Optional LLM rewrite. Disabled by default; requires OPENAI_API_KEY.
        resolved_use_llm = self.use_llm if use_llm is None else bool(use_llm)
        llm_used = False
        if resolved_use_llm:
            client = self.llm_client or OpenAICompatibleClient.from_env()
            if client is None:
                notes.append("llm_skipped_no_api_key")
            else:
                try:
                    rewritten = client.rewrite_answer(
                        question=raw_question,
                        draft_answer=extractive_answer,
                        citations=[doc_id],
                        language=answer_language,
                    )
                    cited_ids = CITATION_RE.findall(rewritten)
                    if (
                        doc_id in self.corpus
                        and cited_ids == [doc_id]
                    ):
                        final_answer = rewritten
                        mode = "llm_rewrite"
                        llm_used = True
                    else:
                        notes.append("llm_rewrite_rejected_citations")
                except LLMAdapterError:
                    notes.append("llm_rewrite_failed")

        self._append_final(
            trace,
            decision="answer",
            confidence=confidence,
            citations=list(citations),
            threshold=self.confidence_threshold,
            mode=mode,
            llm={
                "requested": resolved_use_llm,
                "used": llm_used,
                "notes": [note for note in notes if note.startswith("llm_")],
            },
        )
        return AgentResponse(
            question=raw_question,
            language=answer_language,
            answer=final_answer,
            answered=True,
            abstained=False,
            citations=citations,
            confidence=confidence,
            mode=mode,
            trace=tuple(trace),
            notes=tuple(notes),
        )

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------
    def _select_sentences(self, text: str, query: str, max_sentences: int) -> list[dict[str, Any]]:
        """Pick extractive sentences with greedy query-term coverage.

        The first sentence is the highest weighted-overlap sentence.  Each
        further sentence is chosen only if it covers query terms that no
        selected sentence covers yet (for example ``k1`` and ``b`` in the same
        question); this keeps answers short while covering multi-part queries.
        """

        sentences = split_sentences(text)
        if not sentences:
            return []
        query_tokens = set(tokenize(query))
        weights = {term: self.retriever.bm25.term_weight(term) for term in query_tokens}
        total_weight = sum(weights.values())
        rows: list[dict[str, Any]] = []
        for index, sentence in enumerate(sentences):
            sentence_tokens = set(tokenize(sentence))
            matched_terms = {term for term in weights if term in sentence_tokens}
            matched_weight = sum(weights[term] for term in matched_terms)
            score = matched_weight / total_weight if total_weight > 0 else 0.0
            rows.append(
                {
                    "index": index,
                    "text": sentence,
                    "score": round(score, 6),
                    "_matched_terms": matched_terms,
                }
            )
        if not weights or not any(row["score"] > 0.0 for row in rows):
            return [{"index": rows[0]["index"], "text": rows[0]["text"], "score": 0.0}]

        first = max(rows, key=lambda row: (row["score"], -row["index"]))
        chosen = [first]
        covered: set[str] = set(first["_matched_terms"])
        while len(chosen) < max_sentences:
            uncovered = set(weights) - covered
            if not uncovered:
                break
            candidates = [row for row in rows if row not in chosen]
            best: dict[str, Any] | None = None
            best_key: tuple[float, float, int] | None = None
            for row in candidates:
                marginal = sum(
                    weights[term] for term in row["_matched_terms"] if term in uncovered
                )
                if marginal <= 0.0:
                    continue
                key = (marginal, row["score"], -row["index"])
                if best_key is None or key > best_key:
                    best_key = key
                    best = row
            if best is None:
                break
            chosen.append(best)
            covered |= set(best["_matched_terms"])

        chosen.sort(key=lambda row: row["index"])
        return [
            {"index": row["index"], "text": row["text"], "score": row["score"]}
            for row in chosen
        ]

    def _tool_call_count(self, trace: Sequence[Mapping[str, Any]]) -> int:
        return sum(1 for entry in trace if entry.get("action") == "tool_call")

    def _can_call(self, trace: Sequence[Mapping[str, Any]]) -> bool:
        return self._tool_call_count(trace) < self.max_steps

    def _call_tool(
        self,
        trace: list[dict[str, Any]],
        tool: str,
        arguments: dict[str, Any],
    ) -> dict[str, Any]:
        if not self._can_call(trace):
            raise RuntimeError(f"step budget exhausted before calling {tool}")
        handlers = {
            "search_docs": self.search_docs,
            "get_doc_by_id": self.get_doc_by_id,
            "calculate_summary": self.calculate_summary,
        }
        if tool not in handlers:
            raise ValueError(f"Unknown tool: {tool}")
        result = handlers[tool](**arguments)
        observation = self._observe(tool, arguments, result)
        trace.append(
            {
                "step": len(trace) + 1,
                "action": "tool_call",
                "tool": tool,
                "arguments": dict(arguments),
                "observation": observation,
            }
        )
        return result

    @staticmethod
    def _observe(tool: str, arguments: Mapping[str, Any], result: Mapping[str, Any]) -> dict[str, Any]:
        if tool == "search_docs":
            hits = result.get("hits", [])
            return {
                "hit_count": len(hits),
                "confidence": result.get("confidence", 0.0),
                "abstain_recommended": result.get("abstain_recommended", True),
                "top_doc_ids": [hit.get("doc_id") for hit in hits[:3]],
                "top_score": hits[0].get("score") if hits else None,
            }
        if tool == "get_doc_by_id":
            if not result.get("found"):
                return {"found": False, "error": result.get("error")}
            return {
                "found": True,
                "doc_id": result.get("doc_id"),
                "title_en": (result.get("title") or {}).get("en"),
                "tags": result.get("tags", []),
            }
        if tool == "calculate_summary":
            if not result.get("found"):
                return {"found": False, "error": result.get("error")}
            selected = result.get("selected_sentences", [])
            return {
                "found": True,
                "language": result.get("language"),
                "sentence_count": result.get("sentence_count", 0),
                "selected_count": len(selected),
                "word_count": result.get("word_count", 0),
                "summary_chars": len(result.get("summary", "")),
            }
        return {"keys": sorted(result.keys())}

    @staticmethod
    def _append_final(trace: list[dict[str, Any]], **fields: Any) -> None:
        trace.append({"step": len(trace) + 1, "action": "final", **fields})
