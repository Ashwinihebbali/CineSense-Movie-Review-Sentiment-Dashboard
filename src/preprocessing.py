"""Deterministic text preprocessing utilities for movie review sentiment analysis."""

import re
import string
from typing import List

from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS

# Preserve negation words so phrases like "not good" or "no sense" keep polarity.
NEGATION_WORDS = frozenset(
    {
        "no",
        "not",
        "nor",
        "neither",
        "never",
        "none",
        "nothing",
        "nowhere",
        "hardly",
        "scarcely",
        "barely",
        "without",
    }
)

STOP_WORDS = frozenset(ENGLISH_STOP_WORDS) - NEGATION_WORDS
_PUNCT_PATTERN = re.compile(r"[%s]" % re.escape(string.punctuation))
_HTML_PATTERN = re.compile(r"<.*?>")
_NON_ALPHA_PATTERN = re.compile(r"[^a-z\s]")


def normalize_token(token: str) -> str:
    """Apply lightweight plural normalization without external NLTK downloads."""
    if len(token) > 4 and token.endswith("ies"):
        return token[:-3] + "y"
    if len(token) > 3 and token.endswith("s") and not token.endswith(("ss", "us", "is", "as", "os", "es")):
        return token[:-1]
    return token


def clean_text(text: str) -> str:
    """Clean a raw movie review into normalized, stopword-filtered text."""
    if text is None:
        return ""
    cleaned = str(text).lower()
    cleaned = _HTML_PATTERN.sub(" ", cleaned)
    cleaned = re.sub(r"\bcan't\b", "can not", cleaned)
    cleaned = re.sub(r"\bwon't\b", "will not", cleaned)
    cleaned = re.sub(r"\bshan't\b", "shall not", cleaned)
    cleaned = re.sub(r"n't\b", " not", cleaned)
    cleaned = _PUNCT_PATTERN.sub(" ", cleaned)
    cleaned = _NON_ALPHA_PATTERN.sub(" ", cleaned)

    tokens: List[str] = []
    for raw_token in cleaned.split():
        if raw_token in STOP_WORDS:
            continue
        norm_token = normalize_token(raw_token)
        if norm_token and norm_token not in STOP_WORDS:
            tokens.append(norm_token)
    return " ".join(tokens)


def tokenize_cleaned(text: str) -> List[str]:
    """Clean text and return its individual normalized tokens."""
    cleaned = clean_text(text)
    return cleaned.split() if cleaned else []

