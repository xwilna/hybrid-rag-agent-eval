from __future__ import annotations

import pytest
from fastapi.testclient import TestClient

from rag_agent import Agent, Corpus, HybridRetriever
from rag_agent.api import create_app


@pytest.fixture(scope="session")
def corpus() -> Corpus:
    return Corpus.from_jsonl()


@pytest.fixture(scope="session")
def retriever(corpus: Corpus) -> HybridRetriever:
    return HybridRetriever(corpus)


@pytest.fixture(scope="session")
def agent(retriever: HybridRetriever) -> Agent:
    return Agent(retriever)


@pytest.fixture()
def client(retriever: HybridRetriever, agent: Agent) -> TestClient:
    app = create_app(retriever=retriever, agent=agent)
    return TestClient(app)
