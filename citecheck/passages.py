"""Splitting sources into passages and selecting the ones a query needs."""

from __future__ import annotations

from .models import Passage
from .text import split_sentences, tokenize


def extract_passages(doc_id: str, text: str, query: str = "", top_k: int = 3) -> list[Passage]:
    """Return up to ``top_k`` passages, best overlap with ``query`` first.

    ``start`` is the offset of the passage inside ``text`` so a UI can
    highlight the exact span a claim cites.
    """
    query_tokens = set(tokenize(query))
    scored: list[tuple[float, int, str]] = []
    cursor = 0
    for sentence in split_sentences(text):
        start = text.find(sentence, cursor)
        if start < 0:
            start = cursor
        cursor = start + len(sentence)
        overlap = len(query_tokens & set(tokenize(sentence)))
        length_penalty = 1.0 / (1.0 + len(sentence) / 400.0)
        score = overlap * length_penalty
        scored.append((score, start, sentence))
    scored.sort(key=lambda item: item[0], reverse=True)
    return [
        Passage(doc_id=doc_id, text=sentence, start=start)
        for score, start, sentence in scored[:top_k]
        if score > 0
    ]


def best_passage(doc_id: str, text: str, query: str) -> Passage | None:
    passages = extract_passages(doc_id, text, query, top_k=1)
    return passages[0] if passages else None
