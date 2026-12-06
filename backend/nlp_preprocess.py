"""NLP preprocessing utilities shared between training and inference."""

from __future__ import annotations

import re
from functools import lru_cache
from typing import List

from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS

_URL_RE = re.compile(r"https?://\S+|www\.\S+", re.IGNORECASE)
_HTML_RE = re.compile(r"<.*?>")
_NON_ALPHA_RE = re.compile(r"[^a-z\s]")
_WHITESPACE_RE = re.compile(r"\s+")


@lru_cache(maxsize=1)
def _get_stopwords() -> frozenset[str]:
    """Load English stopwords from NLTK with scikit-learn fallback."""
    try:
        from nltk.corpus import stopwords

        return frozenset(stopwords.words("english"))
    except LookupError:
        return frozenset(ENGLISH_STOP_WORDS)


@lru_cache(maxsize=1)
def _get_normalizer():
    """Return a WordNetLemmatizer if corpora exist, else PorterStemmer."""
    try:
        import nltk
        from nltk.stem import WordNetLemmatizer

        nltk.data.find("corpora/wordnet")
        lemmatizer = WordNetLemmatizer()
        return lambda token: lemmatizer.lemmatize(token)
    except LookupError:
        from nltk.stem import PorterStemmer

        stemmer = PorterStemmer()
        return lambda token: stemmer.stem(token)


def preprocess_tokens(text: str) -> List[str]:
    """Clean, tokenize, remove stopwords, and lemmatize raw news text."""
    if not isinstance(text, str):
        return []

    cleaned = text.lower()
    cleaned = _URL_RE.sub(" ", cleaned)
    cleaned = _HTML_RE.sub(" ", cleaned)
    cleaned = _NON_ALPHA_RE.sub(" ", cleaned)
    cleaned = _WHITESPACE_RE.sub(" ", cleaned).strip()

    if not cleaned:
        return []

    stop_words = _get_stopwords()
    normalize = _get_normalizer()

    tokens: List[str] = []
    for raw_token in cleaned.split():
        if len(raw_token) <= 2 or raw_token in stop_words:
            continue
        lemma = normalize(raw_token)
        if len(lemma) > 2 and lemma not in stop_words:
            tokens.append(lemma)
    return tokens


def preprocess_text(text: str) -> str:
    """Return normalized whitespace-joined text ready for TF-IDF vectorization."""
    return " ".join(preprocess_tokens(text))
