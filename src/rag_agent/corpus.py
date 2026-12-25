"""Bilingual knowledge-base loader for the offline RAG service.

The corpus lives in ``data/docs.jsonl`` at the repository root.  Each line is one
bilingual document with stable identifiers and a source note.  Keeping the
corpus as plain JSONL makes the knowledge base auditable and easy to replace.
"""

from __future__ import annotations

import json
import os
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Any, Iterator, Mapping, Sequence

DOCS_FILENAME = "docs.jsonl"
EVAL_FILENAME = "eval_qa.jsonl"
REQUIRED_LANGUAGES = ("en", "fa")


class CorpusError(ValueError):
    """Raised when a knowledge-base or evaluation file is malformed."""


def _repository_root() -> Path:
    """Return the project root for the editable/src layout.

    ``corpus.py`` sits at ``<root>/src/rag_agent/corpus.py`` so ``parents[2]`` is
    the repository root.  When the package is installed as a wheel this path
    does not exist; callers then rely on ``RAG_AGENT_DATA_DIR`` or ``./data``.
    """

    return Path(__file__).resolve().parents[2]


def resolve_data_dir(data_dir: str | os.PathLike[str] | None = None) -> Path:
    """Resolve the directory that holds ``docs.jsonl`` and ``eval_qa.jsonl``.

    Priority: explicit argument, ``RAG_AGENT_DATA_DIR``, the repository's
    ``data/`` directory, then ``./data`` in the current working directory.
    """

    if data_dir is not None:
        return Path(data_dir)
    env_dir = os.getenv("RAG_AGENT_DATA_DIR")
    if env_dir:
        return Path(env_dir)
    candidates = [_repository_root() / "data", Path.cwd() / "data"]
    for candidate in candidates:
        if (candidate / DOCS_FILENAME).exists():
            return candidate
    return candidates[0]


def _resolve_file(
    path: str | os.PathLike[str] | None,
    filename: str,
    data_dir: str | os.PathLike[str] | None = None,
) -> Path:
    if path is not None:
        resolved = Path(path)
        return resolved / filename if resolved.is_dir() else resolved
    return resolve_data_dir(data_dir) / filename


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        raise CorpusError(f"Data file not found: {path}")
    records: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as handle:
        for line_number, raw_line in enumerate(handle, start=1):
            line = raw_line.strip()
            if not line:
                continue
            try:
                item = json.loads(line)
            except json.JSONDecodeError as exc:
                raise CorpusError(f"{path}:{line_number}: invalid JSON ({exc.msg})") from exc
            if not isinstance(item, dict):
                raise CorpusError(f"{path}:{line_number}: expected a JSON object")
            records.append(item)
    if not records:
        raise CorpusError(f"Data file is empty: {path}")
    return records


def _require_text(item: Mapping[str, Any], field: str, *, context: str) -> str:
    value = item.get(field)
    if not isinstance(value, str) or not value.strip():
        raise CorpusError(f"{context}: field '{field}' must be a non-empty string")
    return value.strip()


@dataclass(frozen=True)
class Document:
    """A single bilingual knowledge-base entry (also one retrievable chunk)."""

    id: str
    title_en: str
    title_fa: str
    text_en: str
    text_fa: str
    tags: tuple[str, ...] = ()
    source: str = ""

    @property
    def chunk_id(self) -> str:
        return self.id

    @property
    def doc_id(self) -> str:
        return self.id

    def title(self, language: str = "en") -> str:
        return self.title_fa if language == "fa" else self.title_en

    def text(self, language: str = "en") -> str:
        return self.text_fa if language == "fa" else self.text_en

    @property
    def searchable_text(self) -> str:
        """Text indexed by the sparse retrievers (both languages at once)."""

        return " ".join(
            part
            for part in (
                self.title_en,
                self.title_fa,
                self.text_en,
                self.text_fa,
                " ".join(self.tags),
            )
            if part
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "chunk_id": self.chunk_id,
            "doc_id": self.doc_id,
            "title": {"en": self.title_en, "fa": self.title_fa},
            "text": {"en": self.text_en, "fa": self.text_fa},
            "tags": list(self.tags),
            "source": self.source,
        }


@dataclass(frozen=True)
class EvalQuestion:
    """One labelled evaluation query."""

    id: str
    question: str
    language: str
    answerable: bool
    expected_doc_ids: tuple[str, ...] = ()
    category: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "question": self.question,
            "language": self.language,
            "answerable": self.answerable,
            "expected_doc_ids": list(self.expected_doc_ids),
            "category": self.category,
        }


class Corpus:
    """An immutable collection of documents with ID lookup."""

    def __init__(self, documents: Sequence[Document]) -> None:
        if not documents:
            raise CorpusError("A corpus needs at least one document")
        self._documents: tuple[Document, ...] = tuple(documents)
        ids = [doc.id for doc in self._documents]
        if len(ids) != len(set(ids)):
            duplicates = sorted({doc_id for doc_id in ids if ids.count(doc_id) > 1})
            raise CorpusError(f"Duplicate document IDs: {', '.join(duplicates)}")
        self._by_id: dict[str, Document] = {doc.id: doc for doc in self._documents}

    @classmethod
    def from_jsonl(
        cls,
        path: str | os.PathLike[str] | None = None,
        *,
        data_dir: str | os.PathLike[str] | None = None,
    ) -> "Corpus":
        docs_path = _resolve_file(path, DOCS_FILENAME, data_dir)
        documents = [
            _parse_document(item, context=f"{docs_path}:{index}")
            for index, item in enumerate(_read_jsonl(docs_path), start=1)
        ]
        return cls(documents)

    @property
    def documents(self) -> tuple[Document, ...]:
        return self._documents

    @property
    def ids(self) -> tuple[str, ...]:
        return tuple(self._by_id)

    def get(self, doc_id: str) -> Document | None:
        return self._by_id.get(doc_id)

    def __getitem__(self, doc_id: str) -> Document:
        return self._by_id[doc_id]

    def __contains__(self, doc_id: object) -> bool:
        return doc_id in self._by_id

    def __len__(self) -> int:
        return len(self._documents)

    def __iter__(self) -> Iterator[Document]:
        return iter(self._documents)


def _parse_document(item: Mapping[str, Any], *, context: str) -> Document:
    doc_id = _require_text(item, "id", context=context)
    for field in ("title_en", "title_fa", "text_en", "text_fa"):
        _require_text(item, field, context=f"{context} ({doc_id})")
    raw_tags = item.get("tags", [])
    if not isinstance(raw_tags, list) or not all(isinstance(tag, str) for tag in raw_tags):
        raise CorpusError(f"{context} ({doc_id}): field 'tags' must be a list of strings")
    source = item.get("source", "")
    if not isinstance(source, str):
        raise CorpusError(f"{context} ({doc_id}): field 'source' must be a string")
    return Document(
        id=doc_id,
        title_en=item["title_en"].strip(),
        title_fa=item["title_fa"].strip(),
        text_en=item["text_en"].strip(),
        text_fa=item["text_fa"].strip(),
        tags=tuple(tag.strip() for tag in raw_tags if tag.strip()),
        source=source.strip(),
    )


def load_documents(
    path: str | os.PathLike[str] | None = None,
    *,
    data_dir: str | os.PathLike[str] | None = None,
) -> list[Document]:
    """Load documents from ``data/docs.jsonl`` (or an explicit file/dir)."""

    docs_path = _resolve_file(path, DOCS_FILENAME, data_dir)
    return [
        _parse_document(item, context=f"{docs_path}:{index}")
        for index, item in enumerate(_read_jsonl(docs_path), start=1)
    ]


def load_eval_questions(
    path: str | os.PathLike[str] | None = None,
    *,
    data_dir: str | os.PathLike[str] | None = None,
) -> list[EvalQuestion]:
    """Load the labelled evaluation questions from ``data/eval_qa.jsonl``."""

    eval_path = _resolve_file(path, EVAL_FILENAME, data_dir)
    questions: list[EvalQuestion] = []
    seen: set[str] = set()
    for index, item in enumerate(_read_jsonl(eval_path), start=1):
        context = f"{eval_path}:{index}"
        question_id = _require_text(item, "id", context=context)
        if question_id in seen:
            raise CorpusError(f"{context}: duplicate question id '{question_id}'")
        seen.add(question_id)
        question = _require_text(item, "question", context=context)
        language = item.get("language", "en")
        if language not in REQUIRED_LANGUAGES:
            raise CorpusError(f"{context}: language must be one of {REQUIRED_LANGUAGES}")
        answerable = item.get("answerable")
        if not isinstance(answerable, bool):
            raise CorpusError(f"{context}: field 'answerable' must be a boolean")
        expected_raw = item.get("expected_doc_ids", [])
        if not isinstance(expected_raw, list) or not all(
            isinstance(doc_id, str) and doc_id.strip() for doc_id in expected_raw
        ):
            raise CorpusError(f"{context}: field 'expected_doc_ids' must be a list of strings")
        expected = tuple(doc_id.strip() for doc_id in expected_raw)
        if answerable and not expected:
            raise CorpusError(f"{context}: answerable questions need expected_doc_ids")
        if not answerable and expected:
            raise CorpusError(f"{context}: unanswerable questions must not have expected_doc_ids")
        category = item.get("category", "")
        if not isinstance(category, str):
            raise CorpusError(f"{context}: field 'category' must be a string")
        questions.append(
            EvalQuestion(
                id=question_id,
                question=question,
                language=language,
                answerable=answerable,
                expected_doc_ids=expected,
                category=category.strip(),
            )
        )
    return questions


@lru_cache(maxsize=4)
def get_default_corpus() -> Corpus:
    """Return a cached corpus loaded from the default data directory."""

    return Corpus.from_jsonl()


def clear_caches() -> None:
    """Clear cached default corpus/retriever objects (used by tests)."""

    get_default_corpus.cache_clear()
