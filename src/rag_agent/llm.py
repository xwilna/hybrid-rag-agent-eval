"""Optional OpenAI-compatible HTTP adapter.

The service is fully functional offline.  This module exists only for users who
explicitly opt in to an LLM rewrite by providing ``OPENAI_API_KEY`` and enabling
the LLM path (see :class:`rag_agent.agent.Agent`).  No request is ever sent
unless a key is configured.  Without a live key the adapter is exercised in
unit tests only through an injected fake transport, so live provider behavior is
documented as unverified.
"""

from __future__ import annotations

import json
import os
import urllib.error
import urllib.request
from dataclasses import dataclass
from typing import Any, Callable, Mapping, Sequence

Transport = Callable[[str, dict[str, str], dict[str, Any], float], dict[str, Any]]

DEFAULT_BASE_URL = "https://api.openai.com/v1"
DEFAULT_MODEL = "gpt-4o-mini"
DEFAULT_TIMEOUT_SECONDS = 20.0


class LLMAdapterError(RuntimeError):
    """Raised when the optional LLM request fails or returns unusable output."""


def _urllib_transport(
    url: str,
    headers: dict[str, str],
    payload: dict[str, Any],
    timeout: float,
) -> dict[str, Any]:
    body = json.dumps(payload).encode("utf-8")
    request = urllib.request.Request(url, data=body, headers=headers, method="POST")
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:  # noqa: S310
            raw = response.read().decode("utf-8")
    except urllib.error.HTTPError as exc:  # pragma: no cover - network path
        detail = ""
        try:
            detail = exc.read().decode("utf-8", errors="replace")[:300]
        except Exception:  # pragma: no cover - defensive
            detail = ""
        raise LLMAdapterError(f"LLM request failed with HTTP {exc.code}: {detail}") from exc
    except urllib.error.URLError as exc:  # pragma: no cover - network path
        raise LLMAdapterError(f"LLM request failed: {exc.reason}") from exc
    try:
        parsed = json.loads(raw)
    except json.JSONDecodeError as exc:  # pragma: no cover - defensive
        raise LLMAdapterError("LLM endpoint returned invalid JSON") from exc
    if not isinstance(parsed, dict):  # pragma: no cover - defensive
        raise LLMAdapterError("LLM endpoint returned a non-object JSON payload")
    return parsed


@dataclass
class OpenAICompatibleClient:
    """Small, dependency-free client for the OpenAI chat completions shape."""

    api_key: str
    base_url: str = DEFAULT_BASE_URL
    model: str = DEFAULT_MODEL
    timeout_s: float = DEFAULT_TIMEOUT_SECONDS
    transport: Transport | None = None

    @classmethod
    def from_env(
        cls,
        env: Mapping[str, str] | None = None,
        *,
        transport: Transport | None = None,
    ) -> "OpenAICompatibleClient | None":
        """Build a client from environment variables, or ``None`` without a key."""

        values = os.environ if env is None else env
        api_key = (values.get("OPENAI_API_KEY") or "").strip()
        if not api_key:
            return None
        base_url = (values.get("OPENAI_BASE_URL") or DEFAULT_BASE_URL).strip().rstrip("/")
        model = (values.get("OPENAI_MODEL") or DEFAULT_MODEL).strip()
        timeout_raw = values.get("OPENAI_TIMEOUT_SECONDS", "")
        try:
            timeout_s = float(timeout_raw) if timeout_raw else DEFAULT_TIMEOUT_SECONDS
        except ValueError:
            timeout_s = DEFAULT_TIMEOUT_SECONDS
        return cls(
            api_key=api_key,
            base_url=base_url,
            model=model or DEFAULT_MODEL,
            timeout_s=timeout_s,
            transport=transport,
        )

    @property
    def endpoint(self) -> str:
        return f"{self.base_url.rstrip('/')}/chat/completions"

    def chat(
        self,
        messages: Sequence[Mapping[str, str]],
        *,
        temperature: float = 0.0,
        max_tokens: int = 300,
    ) -> str:
        payload: dict[str, Any] = {
            "model": self.model,
            "messages": [dict(message) for message in messages],
            "temperature": temperature,
            "max_tokens": max_tokens,
        }
        headers = {
            "Content-Type": "application/json",
            "Authorization": f"Bearer {self.api_key}",
        }
        transport = self.transport or _urllib_transport
        try:
            data = transport(self.endpoint, headers, payload, self.timeout_s)
        except LLMAdapterError:
            raise
        except Exception as exc:  # transport errors are normalized
            raise LLMAdapterError(f"LLM transport failed: {type(exc).__name__}") from exc
        try:
            content = data["choices"][0]["message"]["content"]
        except (KeyError, IndexError, TypeError) as exc:
            raise LLMAdapterError("Unexpected chat-completions response shape") from exc
        if not isinstance(content, str) or not content.strip():
            raise LLMAdapterError("LLM returned an empty message")
        return content.strip()

    def rewrite_answer(
        self,
        *,
        question: str,
        draft_answer: str,
        citations: Sequence[str],
        language: str = "en",
    ) -> str:
        """Ask the LLM to rewrite an extractive draft without changing citations."""

        language_name = "Persian (Farsi)" if language == "fa" else "English"
        citation_list = ", ".join(f"[{doc_id}]" for doc_id in citations)
        system = (
            "You rewrite an extractive answer produced by a retrieval-augmented "
            "system. Use only facts already present in the draft answer. Do not "
            "add, remove, or alter any citation marker such as [doc_id]. Every "
            "citation from the draft must appear exactly once. Write the answer in "
            f"{language_name}. Return only the final answer with no preamble."
        )
        user = (
            f"Question: {question}\n"
            f"Draft answer: {draft_answer}\n"
            f"Required citation markers: {citation_list}"
        )
        return self.chat(
            [
                {"role": "system", "content": system},
                {"role": "user", "content": user},
            ],
            temperature=0.0,
            max_tokens=300,
        )
