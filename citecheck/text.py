"""Small text helpers shared by retrieval, passage extraction, and verification."""

from __future__ import annotations

import re

TOKEN_RE = re.compile(r"[a-z0-9]+")
SENTENCE_RE = re.compile(r"(?<=[.!?])\s+|\n+")
NUMBER_RE = re.compile(r"\b\d+(?:\.\d+)?\b")

STOPWORDS = {
    "a", "about", "after", "all", "an", "and", "any", "are", "as", "at",
    "be", "been", "before", "being", "between", "both", "by", "can", "could",
    "did", "do", "does", "during", "each", "for", "from", "how", "i", "if",
    "in", "into", "is", "it", "its", "many", "more", "most", "much", "my",
    "no", "not", "of", "on", "one", "or", "our", "over", "should", "some",
    "than", "that", "the", "their", "then", "there", "these", "they", "this",
    "those", "to", "under", "us", "use", "used", "uses", "was", "we", "were",
    "what", "when", "where", "which", "who", "why", "with", "would", "you",
    "your", "does", "here", "project",
}

NEGATIONS = {"no", "not", "never", "none", "cannot", "neither", "nor", "without"}


def stem(token: str) -> str:
    """A deliberately light suffix strip so plurals and tenses line up."""
    for suffix in ("ing", "ed", "es", "s"):
        base_length = len(token) - len(suffix)
        if token.endswith(suffix) and base_length >= 3:
            if suffix == "s" and token.endswith("ss"):
                return token
            if suffix == "es" and base_length < 4:
                continue
            return token[:base_length]
    return token


def tokenize(text: str) -> list[str]:
    """Lowercase alphanumeric tokens, stopwords and single characters removed, lightly stemmed."""
    return [
        stem(token)
        for token in TOKEN_RE.findall(text.lower())
        if len(token) > 1 and token not in STOPWORDS
    ]


def all_tokens(text: str) -> list[str]:
    """Every lowercase alphanumeric token, stopwords included."""
    return TOKEN_RE.findall(text.lower())


def split_sentences(text: str) -> list[str]:
    return [part.strip() for part in SENTENCE_RE.split(text) if part.strip()]


def normalize_for_quote(text: str) -> str:
    """Collapse whitespace, case, and punctuation so quote matching is robust."""
    return " ".join(all_tokens(text))


def quote_exists(quote: str, source_text: str) -> bool:
    """True when ``quote`` appears verbatim in ``source_text`` modulo formatting."""
    normalized_quote = normalize_for_quote(quote)
    if not normalized_quote:
        return False
    return normalized_quote in normalize_for_quote(source_text)


def numbers(text: str) -> set[str]:
    return {match.group(0) for match in NUMBER_RE.finditer(text)}


def has_negation(text: str) -> bool:
    lowered = text.lower()
    return any(
        re.search(rf"\b{re.escape(word)}\b", lowered) for word in NEGATIONS
    )
