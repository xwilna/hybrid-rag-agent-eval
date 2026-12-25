from __future__ import annotations

import pytest

from rag_agent.normalization import detect_language, normalize_text, tokenize


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("كتاب عربي", "کتاب عربی"),  # Arabic kaf and yeh -> Persian forms
        ("مدرسة", "مدرسه"),  # teh marbuta -> heh
        ("أحمد إسلام آرش", "احمد اسلام ارش"),  # alef variants unified
        ("سَلامٌ عليكم", "سلام علیکم"),  # diacritics removed; yeh/kaf unified
        ("مـــتن", "متن"),  # tatweel removed
        ("۱۲۳٤٥٦۷۸۹۰", "1234567890"),  # Persian and Arabic digits -> ASCII
        ("  HELLO   World! ", "hello world"),  # lowercase + whitespace collapse
        ("Recall@3 (MRR)", "recall 3 mrr"),  # punctuation -> spaces
    ],
)
def test_normalize_persian_and_latin_variants(raw: str, expected: str) -> None:
    assert normalize_text(raw) == expected


def test_zwnj_and_space_normalize_identically() -> None:
    assert normalize_text("نرمال‌سازی") == "نرمال سازی"
    assert normalize_text("نرمال‌سازی") == normalize_text("نرمال سازی")
    assert "‌" not in normalize_text("می‌سازد")


def test_normalize_empty_and_none_like() -> None:
    assert normalize_text("") == ""
    assert normalize_text("   \n\t ") == ""
    assert normalize_text(None) == ""  # type: ignore[arg-type]


def test_tokenize_removes_english_and_persian_stopwords() -> None:
    english = tokenize("What is the BM25 algorithm for retrieval?")
    assert "bm25" in english
    assert "algorithm" in english
    assert "the" not in english
    assert "what" not in english

    persian = tokenize("چگونه RRF رتبه‌ها را ترکیب می‌کند؟")
    assert "rrf" in persian
    assert "چگونه" not in persian
    assert "را" not in persian
    assert "می" not in persian


def test_tokenize_light_english_stemming() -> None:
    assert tokenize("ranking ranked ranks rank") == ["rank", "rank", "rank", "rank"]
    assert tokenize("chunks chunking") == ["chunk", "chunk"]


def test_tokenize_persian_digits_and_zwnj() -> None:
    tokens = tokenize("نرمال‌سازی متن فارسی ۱۲۳")
    assert tokens[:2] == ["نرمال", "سازی"]
    assert "123" in tokens


def test_tokenize_can_keep_stopwords_and_disable_stemming() -> None:
    tokens = tokenize("What is ranking?", remove_stopwords=False, stem=False)
    assert tokens == ["what", "is", "ranking"]


def test_detect_language() -> None:
    assert detect_language("What is BM25?") == "en"
    assert detect_language("متن فارسی") == "fa"
    assert detect_language("RAG و بازیابی") == "fa"
    assert detect_language("") == "en"
