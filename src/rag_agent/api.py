"""FastAPI service exposing health, search, ask, and evaluation endpoints."""

from __future__ import annotations

import os
from typing import Any, Literal

from fastapi import FastAPI, Query
from pydantic import BaseModel, Field, field_validator

from .agent import Agent
from .corpus import Corpus, load_eval_questions
from .evaluate import run_evaluation
from .retrieval import HybridRetriever

SERVICE_NAME = "hybrid-rag-agent-eval"
SERVICE_VERSION = "1.0.0"


class SearchRequest(BaseModel):
    query: str = Field(..., min_length=1, max_length=2000, description="Search query in English or Persian")
    top_k: int = Field(default=5, ge=1, le=20)
    mode: Literal["hybrid", "bm25", "tfidf"] = "hybrid"

    @field_validator("query")
    @classmethod
    def query_must_not_be_blank(cls, value: str) -> str:
        if not value or not value.strip():
            raise ValueError("query must not be blank")
        return value.strip()


class AskRequest(BaseModel):
    question: str = Field(..., min_length=1, max_length=2000, description="Question in English or Persian")
    top_k: int = Field(default=5, ge=1, le=20)
    language: Literal["en", "fa"] | None = Field(
        default=None, description="Optional language override; auto-detected when omitted"
    )
    use_llm: bool | None = Field(
        default=None,
        description="Optional rewrite flag; requires OPENAI_API_KEY and RAG_AGENT_USE_LLM=1 by default",
    )

    @field_validator("question")
    @classmethod
    def question_must_not_be_blank(cls, value: str) -> str:
        if not value or not value.strip():
            raise ValueError("question must not be blank")
        return value.strip()


class AskResponse(BaseModel):
    question: str
    language: str
    answer: str
    answered: bool
    abstained: bool
    citations: list[str]
    confidence: float
    mode: str
    trace: list[dict[str, Any]]
    notes: list[str]


class SearchResponse(BaseModel):
    query: str
    normalized_query: str
    mode: str
    confidence: float
    confidence_threshold: float
    abstain_recommended: bool
    hits: list[dict[str, Any]]


class HealthResponse(BaseModel):
    status: str
    service: str
    version: str
    documents: int
    retrieval_mode: str
    confidence_threshold: float
    llm_rewrite_enabled: bool
    llm_api_key_present: bool
    offline_capable: bool


class EvalResponse(BaseModel):
    generated_at: str
    dataset: dict[str, Any]
    configuration: dict[str, Any]
    metrics: dict[str, float]
    definitions: dict[str, str]
    by_language: dict[str, Any]
    questions: list[dict[str, Any]] | None = None


def create_app(
    *,
    retriever: HybridRetriever | None = None,
    agent: Agent | None = None,
    data_dir: str | None = None,
    confidence_threshold: float | None = None,
) -> FastAPI:
    """Build the FastAPI application.

    Tests can inject a retriever/agent; the module-level ``app`` uses the
    bundled corpus and works offline with no configuration.
    """

    if retriever is None:
        corpus = Corpus.from_jsonl(data_dir=data_dir)
        retriever = HybridRetriever(
            corpus,
            confidence_threshold=(
                confidence_threshold if confidence_threshold is not None else 0.40
            ),
        )
    if agent is None:
        agent = Agent(
            retriever,
            confidence_threshold=(
                confidence_threshold
                if confidence_threshold is not None
                else retriever.confidence_threshold
            ),
        )

    application = FastAPI(
        title="Hybrid RAG Agent Evaluation API",
        version=SERVICE_VERSION,
        description=(
            "Offline hybrid BM25 + TF-IDF + RRF retrieval, bounded tool-calling "
            "agent with extractive citations and honest abstention, and automated "
            "evaluation."
        ),
    )
    application.state.retriever = retriever
    application.state.agent = agent
    application.state.data_dir = data_dir

    @application.get("/health", response_model=HealthResponse, tags=["ops"])
    def health() -> HealthResponse:
        key_present = bool(os.getenv("OPENAI_API_KEY", "").strip())
        llm_enabled = bool(agent.use_llm and (agent.llm_client is not None or key_present))
        return HealthResponse(
            status="ok",
            service=SERVICE_NAME,
            version=SERVICE_VERSION,
            documents=len(retriever.documents),
            retrieval_mode="hybrid: BM25 + TF-IDF + RRF",
            confidence_threshold=agent.confidence_threshold,
            llm_rewrite_enabled=llm_enabled,
            llm_api_key_present=key_present,
            offline_capable=True,
        )

    @application.post("/search", response_model=SearchResponse, tags=["retrieval"])
    def search(request: SearchRequest) -> dict[str, Any]:
        result = retriever.search_with_metadata(
            request.query, top_k=request.top_k, mode=request.mode
        )
        return result.to_dict()

    @application.post("/ask", response_model=AskResponse, tags=["agent"])
    def ask(request: AskRequest) -> dict[str, Any]:
        response = agent.answer(
            request.question,
            language=request.language,
            top_k=request.top_k,
            use_llm=request.use_llm,
        )
        return response.to_dict()

    @application.get("/eval", response_model=EvalResponse, tags=["evaluation"])
    def evaluate(include_details: bool = Query(default=True)) -> dict[str, Any]:
        questions = load_eval_questions(data_dir=data_dir)
        report = run_evaluation(
            agent=agent,
            retriever=retriever,
            questions=questions,
            data_dir=data_dir,
            include_details=include_details,
        )
        return report

    return application


app = create_app()
