"""Text normalization and tokenization shared by BM25, TF-IDF, and the agent."""

from __future__ import annotations

import re
import unicodedata

# Characters that commonly cause a Persian word to be indexed under two
# different spellings.  Mapping them to the Persian forms keeps documents and
# queries aligned without changing the meaning of words.
_CHAR_MAP = str.maketrans(
    {
        "\u064a": "\u06cc",  # Arabic yeh -> Persian yeh
        "\u0649": "\u06cc",  # Alef maqsura -> Persian yeh
        "\u0643": "\u06a9",  # Arabic kaf -> Persian kaf
        "\u0629": "\u0647",  # Teh marbuta -> heh
        "\u0623": "\u0627",  # Alef with hamza above -> alef
        "\u0625": "\u0627",  # Alef with hamza below -> alef
        "\u0622": "\u0627",  # Alef with madda -> alef
        "\u0671": "\u0627",  # Alef wasla -> alef
        "\u0624": "\u0648",  # Waw with hamza -> waw
        "\u0626": "\u06cc",  # Yeh with hamza -> Persian yeh
    }
)

_DIGIT_MAP = str.maketrans(
    {
        **{chr(0x06F0 + offset): str(offset) for offset in range(10)},  # Persian digits
        **{chr(0x0660 + offset): str(offset) for offset in range(10)},  # Arabic-Indic digits
    }
)

# Diacritics (harakat), Qur'anic marks, tatweel, superscript alef.
_DIACRITICS_RE = re.compile(r"[\u0610-\u061a\u064b-\u065f\u0670\u06d6-\u06ed]")
_TATWEEL_RE = re.compile("\u0640")
# Zero-width and directional formatting characters.  ZWNJ (U+200C) becomes a
# space so that "نرمال‌سازی" and "نرمال سازی" tokenize identically.
_INVISIBLE_RE = re.compile(r"[\u00ad\u061c\u200b-\u200f\u202a-\u202e\u2066-\u2069\ufeff]")

# Letters and digits we keep in normalized text: ASCII Latin/digits and Arabic
# script letters (including Persian-specific letters such as پ چ ژ گ ک ی).
_KEEP_RE = re.compile(r"[^0-9a-z\u0621-\u063a\u0641-\u064a\u066e-\u06d3\u06fa-\u06ff\s]")
_TOKEN_RE = re.compile(r"[a-z0-9]+|[\u0621-\u063a\u0641-\u064a\u066e-\u06d3\u06fa-\u06ff]+")

ENGLISH_STOPWORDS = frozenset(
    """
    a about above after again against all am an and any are aren't as at be because been
    before being below between both but by can cannot could couldn't did didn't do does
    doesn't doing don't down during each few for from further had hadn't has hasn't have
    haven't having he he'd he'll he's her here here's hers herself him himself his how
    how's i i'd i'll i'm i've if in into is isn't it it's its itself let's me more most
    mustn't my myself no nor not of off on once only or other ought our ours ourselves out
    over own same shan't she she'd she'll she's should shouldn't so some such than that
    that's the their theirs them themselves then there there's these they they'd they'll
    they're they've this those through to too under until up very was wasn't we we'd we'll
    we're we've were weren't what what's when when's where where's which while who who's
    whom why why's will with won't would wouldn't you you'd you'll you're you've your
    yours yourself yourselves s t d ll m o re ve y
    """.split()
)

PERSIAN_STOPWORDS = frozenset(
    """
    از به با که این آن را در بر تا برای و یا اما اگر چون هم نیز نه یک یکی می نمی
    چه چی چیست چرا چگونه چطور کجا آیا کدام کدامند چند کی کیست کیستند
    است هست نیست بود بوده باشد باشند شد شده شدند شود میشوند میشود
    کرد کند کنند میکند میکنند داریم دارد دارند داشت داشتند
    باید دهد دهند میتوانم میتواند میتوانند تواند توانند
    من تو او ما شما آنها آنان ایشان
    های ها ای ی‌ها بعد قبل بین روی زیر بدون توسط پیش پس دیگر
    همین همان چنین طور مثل مانند حتی فقط خیلی بسیار همه هر بعضی برخی کسی چیزی
    اینها آنها اینان آن‌ها
    """.split()
)

STOPWORDS = ENGLISH_STOPWORDS | PERSIAN_STOPWORDS


def normalize_text(text: str) -> str:
    """Normalize English and Persian text for indexing and matching.

    The function is deterministic and language-aware:

    * NFKC Unicode normalization and lowercasing of Latin letters;
    * unification of Arabic/Persian yeh, kaf, alef variants, and digits;
    * removal of diacritics, tatweel, and invisible formatting marks;
    * replacement of ZWNJ (half-space) and punctuation with spaces;
    * collapsing repeated whitespace.
    """

    if text is None:
        return ""
    value = unicodedata.normalize("NFKC", str(text)).lower()
    value = value.translate(_CHAR_MAP)
    value = _DIACRITICS_RE.sub("", value)
    value = _TATWEEL_RE.sub("", value)
    value = value.translate(_DIGIT_MAP)
    value = _INVISIBLE_RE.sub(" ", value)
    value = _KEEP_RE.sub(" ", value)
    return re.sub(r"\s+", " ", value).strip()


def _stem_ascii(token: str) -> str:
    """Apply a tiny, conservative suffix stripper to ASCII alphabetic tokens.

    This is deliberately much lighter than a full Porter stemmer: it only
    aligns common English inflections (plural, -ing, -ed, trailing -e) so that
    ``ranked``, ``ranking`` and ``ranks`` share one token.
    """

    if not token.isascii() or not token.isalpha() or len(token) <= 3:
        return token
    if token.endswith("ies") and len(token) > 4:
        token = token[:-3] + "y"
    elif token.endswith("es") and len(token) > 4:
        token = token[:-2]
    elif token.endswith("s") and not token.endswith("ss"):
        token = token[:-1]
    if token.endswith("ing") and len(token) > 5:
        token = token[:-3]
    elif token.endswith("ed") and len(token) > 4:
        token = token[:-2]
    if token.endswith("e") and len(token) > 4:
        token = token[:-1]
    return token


def tokenize(
    text: str,
    *,
    remove_stopwords: bool = True,
    stem: bool = True,
) -> list[str]:
    """Normalize, split, filter stopwords, and lightly stem a string."""

    normalized = normalize_text(text)
    tokens: list[str] = []
    for raw_token in _TOKEN_RE.findall(normalized):
        if remove_stopwords and raw_token in STOPWORDS:
            continue
        token = _stem_ascii(raw_token) if stem else raw_token
        if token:
            tokens.append(token)
    return tokens


def detect_language(text: str) -> str:
    """Return ``"fa"`` when the text contains Persian/Arabic letters, else ``"en"``."""

    return "fa" if re.search(r"[\u0600-\u06FF]", text or "") else "en"


def is_persian(text: str) -> bool:
    return detect_language(text) == "fa"
