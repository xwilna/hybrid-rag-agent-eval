from __future__ import annotations

from typing import Any

import pytest

from rag_agent import Agent, HybridRetriever
from rag_agent.llm import LLMAdapterError, OpenAICompatibleClient


def _response(content: str) -> dict[str, Any]:
    return {"choices": [{"message": {"role": "assistant", "content": content}}]}


def _fake_transport(content: str, calls: list[dict[str, Any]] | None = None):
    def transport(url: str, headers: dict[str, str], payload: dict[str, Any], timeout: float) -> dict[str, Any]:
        if calls is not None:
            calls.append({"url": url, "headers": headers, "payload": payload, "timeout": timeout})
        return _response(content)

    return transport


def test_from_env_requires_api_key() -> None:
    assert OpenAICompatibleClient.from_env(env={}) is None
    assert OpenAICompatibleClient.from_env(env={"OPENAI_API_KEY": "   "}) is None


def test_from_env_reads_configuration() -> None:
    client = OpenAICompatibleClient.from_env(
        env={
            "OPENAI_API_KEY": "test-key",
            "OPENAI_BASE_URL": "https://example.invalid/v1/",
            "OPENAI_MODEL": "custom-model",
            "OPENAI_TIMEOUT_SECONDS": "7.5",
        }
    )
    assert client is not None
    assert client.api_key == "test-key"
    assert client.base_url == "https://example.invalid/v1"
    assert client.model == "custom-model"
    assert client.timeout_s == 7.5
    assert client.endpoint == "https://example.invalid/v1/chat/completions"


def test_chat_request_shape_and_response_parsing() -> None:
    calls: list[dict[str, Any]] = []
    client = OpenAICompatibleClient(
        api_key="test-key",
        base_url="https://example.invalid/v1",
        model="test-model",
        timeout_s=3.0,
        transport=_fake_transport("  hello world  ", calls),
    )
    content = client.chat([{"role": "user", "content": "hi"}], temperature=0.2, max_tokens=12)
    assert content == "hello world"
    assert len(calls) == 1
    call = calls[0]
    assert call["url"] == "https://example.invalid/v1/chat/completions"
    assert call["timeout"] == 3.0
    assert call["headers"]["Authorization"] == "Bearer test-key"
    assert call["headers"]["Content-Type"] == "application/json"
    assert call["payload"]["model"] == "test-model"
    assert call["payload"]["temperature"] == 0.2
    assert call["payload"]["max_tokens"] == 12
    assert call["payload"]["messages"] == [{"role": "user", "content": "hi"}]


def test_chat_normalizes_transport_and_response_errors() -> None:
    def broken_transport(url, headers, payload, timeout):
        raise TimeoutError("timed out")

    client = OpenAICompatibleClient(api_key="k", transport=broken_transport)
    with pytest.raises(LLMAdapterError, match="LLM transport failed"):
        client.chat([{"role": "user", "content": "hi"}])

    malformed = OpenAICompatibleClient(
        api_key="k", transport=lambda *args: {"unexpected": True}
    )
    with pytest.raises(LLMAdapterError, match="Unexpected"):
        malformed.chat([{"role": "user", "content": "hi"}])

    empty = OpenAICompatibleClient(api_key="k", transport=_fake_transport("   "))
    with pytest.raises(LLMAdapterError, match="empty"):
        empty.chat([{"role": "user", "content": "hi"}])


def test_rewrite_prompt_preserves_citations_and_language() -> None:
    calls: list[dict[str, Any]] = []
    client = OpenAICompatibleClient(
        api_key="k", transport=_fake_transport("پاسخ بازنویسی‌شده [bm25]", calls)
    )
    result = client.rewrite_answer(
        question="سؤال",
        draft_answer="متن پیش‌نویس [bm25]",
        citations=["bm25"],
        language="fa",
    )
    assert result == "پاسخ بازنویسی‌شده [bm25]"
    messages = calls[0]["payload"]["messages"]
    assert messages[0]["role"] == "system"
    assert "Persian (Farsi)" in messages[0]["content"]
    assert "[doc_id]" in messages[0]["content"]
    assert "Draft answer: متن پیش‌نویس [bm25]" in messages[1]["content"]
    assert "Required citation markers: [bm25]" in messages[1]["content"]


def test_agent_llm_rewrite_success_keeps_citation(
    retriever: HybridRetriever, monkeypatch: pytest.MonkeyPatch
) -> None:
    calls: list[dict[str, Any]] = []
    client = OpenAICompatibleClient(
        api_key="k",
        transport=_fake_transport("BM25 saturates term frequency with k1 [bm25]", calls),
    )
    agent = Agent(retriever, use_llm=True, llm_client=client)
    response = agent.answer("What do k1 and b control in Okapi BM25?", use_llm=True)
    assert response.answered is True
    assert response.mode == "llm_rewrite"
    assert response.citations == ("bm25",)
    assert response.answer.endswith("[bm25]")
    assert len(calls) == 1
    assert response.trace[-1]["llm"]["requested"] is True
    assert response.trace[-1]["llm"]["used"] is True


@pytest.mark.parametrize(
    "rewritten",
    [
        "BM25 uses k1 and b but forgot the citation.",
        "BM25 uses k1 and b [bm25] [made-up-doc]",
        "BM25 uses k1 and b [bm25] [bm25]",
        "BM25 uses k1 and b [bm25] and also [rrf]",
    ],
)
def test_agent_rejects_rewrite_with_wrong_citations(
    retriever: HybridRetriever, rewritten: str
) -> None:
    client = OpenAICompatibleClient(api_key="k", transport=_fake_transport(rewritten))
    agent = Agent(retriever, use_llm=True, llm_client=client)
    response = agent.answer("What do k1 and b control in Okapi BM25?", use_llm=True)
    assert response.mode == "extractive"
    assert response.citations == ("bm25",)
    assert response.answer == response.answer.strip()
    assert response.answer.endswith("[bm25]")
    assert "llm_rewrite_rejected_citations" in response.notes
    assert response.trace[-1]["llm"]["used"] is False


def test_agent_falls_back_when_llm_request_fails(retriever: HybridRetriever) -> None:
    def failing_transport(url, headers, payload, timeout):
        raise ConnectionError("network down")

    client = OpenAICompatibleClient(api_key="k", transport=failing_transport)
    agent = Agent(retriever, use_llm=True, llm_client=client)
    response = agent.answer("What do k1 and b control in Okapi BM25?", use_llm=True)
    assert response.answered is True
    assert response.mode == "extractive"
    assert response.citations == ("bm25",)
    assert "llm_rewrite_failed" in response.notes
    assert response.trace[-1]["llm"]["used"] is False


def test_agent_skips_llm_without_api_key(
    retriever: HybridRetriever, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    agent = Agent(retriever, use_llm=True)
    response = agent.answer("What do k1 and b control in Okapi BM25?", use_llm=True)
    assert response.answered is True
    assert response.mode == "extractive"
    assert "llm_skipped_no_api_key" in response.notes
    assert response.trace[-1]["llm"]["requested"] is True
    assert response.trace[-1]["llm"]["used"] is False


def test_agent_is_offline_by_default(
    retriever: HybridRetriever, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    monkeypatch.delenv("RAG_AGENT_USE_LLM", raising=False)
    agent = Agent(retriever)
    assert agent.use_llm is False
    response = agent.answer("What do k1 and b control in Okapi BM25?")
    assert response.mode == "extractive"
    assert response.notes == ()


def test_agent_reads_use_llm_env_flag_with_key(
    retriever: HybridRetriever, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("RAG_AGENT_USE_LLM", "1")
    monkeypatch.setenv("OPENAI_API_KEY", "env-test-key")
    agent = Agent(retriever)
    assert agent.use_llm is True
    # No client is created until an answer actually runs, and the client uses
    # the real transport only when an answer triggers a rewrite. To keep this
    # test offline we replace the environment right before answering.
    monkeypatch.delenv("OPENAI_API_KEY")
    response = agent.answer("What do k1 and b control in Okapi BM25?", use_llm=True)
    assert response.mode == "extractive"
    assert "llm_skipped_no_api_key" in response.notes
