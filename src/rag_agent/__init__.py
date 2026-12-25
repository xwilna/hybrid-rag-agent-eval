"""Hybrid RAG + tool-calling agent + automated evaluation (offline by default)."""

from .agent import Agent, AgentResponse, TOOL_SPECS, extract_citation_ids
from .corpus import Corpus, Document, EvalQuestion, load_documents, load_eval_questions
from .normalization import detect_language, normalize_text, tokenize
from .retrieval import (
    BM25Retriever,
    HybridRetriever,
    ScoredChunk,
    SearchResult,
    TfidfRetriever,
    reciprocal_rank_fusion,
)

__all__ = [
    "Agent",
    "AgentResponse",
    "BM25Retriever",
    "Corpus",
    "Document",
    "EvalQuestion",
    "HybridRetriever",
    "ScoredChunk",
    "SearchResult",
    "TOOL_SPECS",
    "TfidfRetriever",
    "detect_language",
    "extract_citation_ids",
    "load_documents",
    "load_eval_questions",
    "normalize_text",
    "reciprocal_rank_fusion",
    "tokenize",
]

__version__ = "1.0.0"
