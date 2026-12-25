"""Sparse and hybrid retrieval: BM25, TF-IDF, and Reciprocal Rank Fusion.

Everything here runs offline with no model downloads and no paid API calls.
BM25 is implemented in pure Python; TF-IDF uses scikit-learn's
``TfidfVectorizer`` with the same Persian-aware tokenizer; RRF fuses the two
ranked lists by rank only, so their incomparable score scales never need to be
calibrated against each other.
"""

from __future__ import annotations

import math
from collections import Counter
from dataclasses import dataclass
from typing import Any, Iterable, Mapping, Sequence

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import linear_kernel

from .corpus import Corpus, Document
from .normalization import normalize_text, tokenize

VALID_MODES = ("hybrid", "bm25", "tfidf")


class RetrievalError(ValueError):
    """Raised for invalid retrieval arguments."""


@dataclass(frozen=True)
class ScoredChunk:
    """A ranked chunk (one knowledge-base document) with its component scores."""

    rank: int
    chunk_id: str
    doc_id: str
    title: dict[str, str]
    text: dict[str, str]
    tags: tuple[str, ...]
    source: str
    score: float
    scores: dict[str, float | None]

    def to_dict(self) -> dict[str, Any]:
        return {
            "rank": self.rank,
            "chunk_id": self.chunk_id,
            "doc_id": self.doc_id,
            "title": self.title,
            "text": self.text,
            "tags": list(self.tags),
            "source": self.source,
            "score": self.score,
            "scores": self.scores,
        }


@dataclass(frozen=True)
class SearchResult:
    """Retrieval hits plus the confidence signal used by the abstention gate."""

    query: str
    normalized_query: str
    mode: str
    confidence: float
    confidence_threshold: float
    hits: tuple[ScoredChunk, ...] = ()

    @property
    def abstain_recommended(self) -> bool:
        return not self.hits or self.confidence < self.confidence_threshold

    def to_dict(self) -> dict[str, Any]:
        return {
            "query": self.query,
            "normalized_query": self.normalized_query,
            "mode": self.mode,
            "confidence": self.confidence,
            "confidence_threshold": self.confidence_threshold,
            "abstain_recommended": self.abstain_recommended,
            "hits": [hit.to_dict() for hit in self.hits],
        }


def reciprocal_rank_fusion(
    rankings: Sequence[Sequence[str]],
    k: int = 60,
) -> dict[str, float]:
    """Fuse ranked lists of document IDs using Reciprocal Rank Fusion.

    ``score(d) = sum over lists of 1 / (k + rank(d))`` where ``rank`` is the
    1-based position in each list.  The returned mapping is ordered by
    descending fused score with document ID as a deterministic tie-breaker.
    """

    if k < 0:
        raise RetrievalError("RRF constant k must be non-negative")
    fused: dict[str, float] = {}
    for ranking in rankings:
        seen: set[str] = set()
        for position, doc_id in enumerate(ranking, start=1):
            if doc_id in seen:
                continue
            seen.add(doc_id)
            fused[doc_id] = fused.get(doc_id, 0.0) + 1.0 / (k + position)
    return dict(sorted(fused.items(), key=lambda item: (-item[1], item[0])))


class BM25Retriever:
    """Okapi BM25 (Robertson & Zaragoza, 2009) over normalized tokens."""

    def __init__(
        self,
        corpus: Corpus | Sequence[Document],
        *,
        k1: float = 1.5,
        b: float = 0.75,
    ) -> None:
        if k1 < 0:
            raise RetrievalError("BM25 k1 must be non-negative")
        if not 0.0 <= b <= 1.0:
            raise RetrievalError("BM25 b must be between 0 and 1")
        self.corpus = corpus if isinstance(corpus, Corpus) else Corpus(corpus)
        self.documents = self.corpus.documents
        self.k1 = float(k1)
        self.b = float(b)
        self.doc_tokens: tuple[tuple[str, ...], ...] = tuple(
            tuple(tokenize(doc.searchable_text)) for doc in self.documents
        )
        self._term_frequencies: tuple[Counter[str], ...] = tuple(
            Counter(tokens) for tokens in self.doc_tokens
        )
        self.doc_lengths: tuple[int, ...] = tuple(len(tokens) for tokens in self.doc_tokens)
        self.n_docs = len(self.documents)
        self.avgdl = sum(self.doc_lengths) / self.n_docs if self.n_docs else 1.0
        doc_frequency: Counter[str] = Counter()
        for tokens in self.doc_tokens:
            doc_frequency.update(set(tokens))
        self.doc_frequency: dict[str, int] = dict(doc_frequency)
        self.idf: dict[str, float] = {
            term: math.log(1.0 + (self.n_docs - df + 0.5) / (df + 0.5))
            for term, df in self.doc_frequency.items()
        }
        # Weight assigned to a query term that never occurs in the corpus.
        self.unseen_idf = math.log(1.0 + (self.n_docs + 0.5) / 0.5)

    def term_weight(self, term: str) -> float:
        """IDF weight of a term, with a high weight for unseen terms."""

        return self.idf.get(term, self.unseen_idf)

    def get_scores(self, query: str | Sequence[str]) -> list[float]:
        tokens = tokenize(query) if isinstance(query, str) else list(query)
        if not tokens:
            return [0.0] * self.n_docs
        scores = [0.0] * self.n_docs
        for index, tf_counter in enumerate(self._term_frequencies):
            length = self.doc_lengths[index]
            normalization = self.k1 * (1.0 - self.b + self.b * length / self.avgdl)
            total = 0.0
            for term in tokens:
                tf = tf_counter.get(term, 0)
                if not tf:
                    continue
                idf = self.idf.get(term, 0.0)
                total += idf * (tf * (self.k1 + 1.0)) / (tf + normalization)
            scores[index] = total
        return scores


class TfidfRetriever:
    """L2-normalized TF-IDF cosine similarity using scikit-learn."""

    def __init__(self, corpus: Corpus | Sequence[Document]) -> None:
        self.corpus = corpus if isinstance(corpus, Corpus) else Corpus(corpus)
        self.documents = self.corpus.documents
        self.vectorizer = TfidfVectorizer(
            analyzer=tokenize,
            lowercase=False,
            sublinear_tf=True,
            norm="l2",
            token_pattern=None,
        )
        self.matrix = self.vectorizer.fit_transform(
            [doc.searchable_text for doc in self.documents]
        )

    def get_scores(self, query: str | Sequence[str]) -> list[float]:
        if isinstance(query, str):
            tokens = tokenize(query)
            if not tokens:
                return [0.0] * len(self.documents)
            query_text = query
        else:
            tokens = list(query)
            if not tokens:
                return [0.0] * len(self.documents)
            # The vectorizer expects raw text; joining normalized tokens keeps
            # the exact same analysis path without re-stemming surprises.
            query_text = " ".join(tokens)
        query_vector = self.vectorizer.transform([query_text])
        similarities = linear_kernel(query_vector, self.matrix).ravel()
        return [float(score) for score in similarities]


class HybridRetriever:
    """BM25 + TF-IDF retriever fused with Reciprocal Rank Fusion."""

    def __init__(
        self,
        corpus: Corpus | Sequence[Document],
        *,
        rrf_k: int = 60,
        bm25_k1: float = 1.5,
        bm25_b: float = 0.75,
        confidence_threshold: float = 0.40,
    ) -> None:
        if rrf_k < 0:
            raise RetrievalError("RRF k must be non-negative")
        if not 0.0 <= confidence_threshold <= 1.0:
            raise RetrievalError("confidence_threshold must be within [0, 1]")
        self.corpus = corpus if isinstance(corpus, Corpus) else Corpus(corpus)
        self.documents = self.corpus.documents
        self.rrf_k = int(rrf_k)
        self.confidence_threshold = float(confidence_threshold)
        self.bm25 = BM25Retriever(self.corpus, k1=bm25_k1, b=bm25_b)
        self.tfidf = TfidfRetriever(self.corpus)
        self._doc_token_sets: tuple[frozenset[str], ...] = tuple(
            frozenset(tokens) for tokens in self.bm25.doc_tokens
        )
        self._doc_ids: tuple[str, ...] = tuple(doc.id for doc in self.documents)

    # ------------------------------------------------------------------
    # Ranking helpers
    # ------------------------------------------------------------------
    def _positive_ranking(self, scores: Sequence[float]) -> list[int]:
        candidates = [index for index, score in enumerate(scores) if score > 0.0]
        return sorted(
            candidates,
            key=lambda index: (-scores[index], self._doc_ids[index]),
        )

    def compute_confidence(
        self,
        query_tokens: Sequence[str],
        doc_index: int,
        tfidf_similarity: float,
    ) -> float:
        """Blend IDF-weighted query coverage with TF-IDF cosine similarity.

        Query coverage measures how much (rarity-weighted) query evidence is
        present in the top document.  Unseen query terms receive a high weight,
        so out-of-scope questions score near zero.  The final value is in
        ``[0, 1]`` and is compared with ``confidence_threshold``.
        """

        if doc_index < 0 or doc_index >= len(self.documents):
            return 0.0
        query_set = set(query_tokens)
        if not query_set:
            return 0.0
        doc_set = self._doc_token_sets[doc_index]
        if not (query_set & doc_set):
            return 0.0
        total_weight = sum(self.bm25.term_weight(term) for term in query_set)
        if total_weight <= 0.0:
            return 0.0
        matched_weight = sum(
            self.bm25.term_weight(term) for term in query_set if term in doc_set
        )
        coverage = matched_weight / total_weight
        similarity = max(0.0, min(1.0, float(tfidf_similarity)))
        confidence = 0.65 * coverage + 0.35 * similarity
        return round(max(0.0, min(1.0, confidence)), 6)

    def _build_hit(
        self,
        *,
        rank: int,
        doc_index: int,
        selected_score: float,
        bm25_score: float,
        tfidf_score: float,
        rrf_score: float | None,
    ) -> ScoredChunk:
        doc = self.documents[doc_index]
        return ScoredChunk(
            rank=rank,
            chunk_id=doc.chunk_id,
            doc_id=doc.doc_id,
            title={"en": doc.title_en, "fa": doc.title_fa},
            text={"en": doc.text_en, "fa": doc.text_fa},
            tags=doc.tags,
            source=doc.source,
            score=round(float(selected_score), 6),
            scores={
                "bm25": round(float(bm25_score), 6),
                "tfidf": round(float(tfidf_score), 6),
                "rrf": None if rrf_score is None else round(float(rrf_score), 6),
            },
        )

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------
    def search(
        self,
        query: str,
        top_k: int = 5,
        mode: str = "hybrid",
    ) -> list[ScoredChunk]:
        """Return up to ``top_k`` ranked chunks for ``query``."""

        if not isinstance(top_k, int) or isinstance(top_k, bool) or top_k <= 0:
            raise RetrievalError("top_k must be a positive integer")
        normalized_mode = (mode or "").lower()
        if normalized_mode not in VALID_MODES:
            raise RetrievalError(f"mode must be one of {', '.join(VALID_MODES)}")
        if not isinstance(query, str) or not query.strip():
            return []

        query_tokens = tokenize(query)
        if not query_tokens:
            return []

        bm25_scores = self.bm25.get_scores(query_tokens)
        tfidf_scores = self.tfidf.get_scores(query)
        bm25_ranking = self._positive_ranking(bm25_scores)
        tfidf_ranking = self._positive_ranking(tfidf_scores)

        if normalized_mode in ("bm25", "tfidf"):
            raw_scores = bm25_scores if normalized_mode == "bm25" else tfidf_scores
            ranking = bm25_ranking if normalized_mode == "bm25" else tfidf_ranking
            hits = [
                self._build_hit(
                    rank=rank,
                    doc_index=index,
                    selected_score=raw_scores[index],
                    bm25_score=bm25_scores[index],
                    tfidf_score=tfidf_scores[index],
                    rrf_score=None,
                )
                for rank, index in enumerate(ranking[:top_k], start=1)
            ]
            return hits

        rankings_as_ids = [
            [self._doc_ids[index] for index in bm25_ranking],
            [self._doc_ids[index] for index in tfidf_ranking],
        ]
        fused = reciprocal_rank_fusion(rankings_as_ids, k=self.rrf_k)
        if not fused:
            return []
        id_to_index = {doc_id: index for index, doc_id in enumerate(self._doc_ids)}
        # Sort by fused RRF score, then by the underlying signals, then ID.
        fused_items = sorted(
            fused.items(),
            key=lambda item: (
                -item[1],
                -bm25_scores[id_to_index[item[0]]],
                -tfidf_scores[id_to_index[item[0]]],
                item[0],
            ),
        )
        hits = [
            self._build_hit(
                rank=rank,
                doc_index=id_to_index[doc_id],
                selected_score=rrf_score,
                bm25_score=bm25_scores[id_to_index[doc_id]],
                tfidf_score=tfidf_scores[id_to_index[doc_id]],
                rrf_score=rrf_score,
            )
            for rank, (doc_id, rrf_score) in enumerate(fused_items[:top_k], start=1)
        ]
        return hits

    def search_with_metadata(
        self,
        query: str,
        top_k: int = 5,
        mode: str = "hybrid",
    ) -> SearchResult:
        """Run :meth:`search` and include confidence / abstention metadata."""

        hits = self.search(query, top_k=top_k, mode=mode)
        normalized_query = normalize_text(query) if isinstance(query, str) else ""
        query_tokens = tokenize(query) if isinstance(query, str) else []
        confidence = 0.0
        if hits:
            top_index = self._doc_ids.index(hits[0].doc_id)
            top_tfidf = hits[0].scores.get("tfidf") or 0.0
            confidence = self.compute_confidence(query_tokens, top_index, top_tfidf)
        return SearchResult(
            query=query if isinstance(query, str) else "",
            normalized_query=normalized_query,
            mode=(mode or "").lower(),
            confidence=confidence,
            confidence_threshold=self.confidence_threshold,
            hits=tuple(hits),
        )

    def __len__(self) -> int:
        return len(self.documents)


def build_retriever(
    docs_path: str | None = None,
    *,
    data_dir: str | None = None,
    confidence_threshold: float = 0.40,
) -> HybridRetriever:
    """Convenience factory used by the API and CLI."""

    corpus = Corpus.from_jsonl(docs_path, data_dir=data_dir)
    return HybridRetriever(corpus, confidence_threshold=confidence_threshold)
