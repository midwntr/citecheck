"""Search backends: a local BM25 index and an optional live adapter.

The local index is the default and runs fully offline. The live adapter is
configured from environment variables and is never used by the tests.
"""

from __future__ import annotations

import json
import math
import os
import urllib.parse
import urllib.request
from collections import Counter
from dataclasses import dataclass
from typing import Protocol

from .models import SourceDocument
from .text import tokenize


@dataclass(frozen=True)
class SearchHit:
    doc_id: str
    score: float
    url: str = ""


class SearchBackend(Protocol):
    def search(self, query: str, top_k: int = 5) -> list[SearchHit]: ...


class BM25Index:
    """A compact BM25 index over whole documents."""

    def __init__(self, documents: list[SourceDocument], k1: float = 1.5, b: float = 0.75):
        self.k1 = k1
        self.b = b
        self.documents = {document.doc_id: document for document in documents}
        self.doc_tokens = {
            document.doc_id: tokenize(document.full_text) for document in documents
        }
        self.doc_lengths = {doc_id: len(tokens) for doc_id, tokens in self.doc_tokens.items()}
        self.avg_length = (
            sum(self.doc_lengths.values()) / len(self.doc_lengths) if self.doc_lengths else 0.0
        )
        self.term_frequencies = {
            doc_id: Counter(tokens) for doc_id, tokens in self.doc_tokens.items()
        }
        document_frequency: Counter[str] = Counter()
        for tokens in self.doc_tokens.values():
            document_frequency.update(set(tokens))
        total = len(self.doc_tokens)
        self.idf = {
            term: math.log(1 + (total - frequency + 0.5) / (frequency + 0.5))
            for term, frequency in document_frequency.items()
        }

    def search(self, query: str, top_k: int = 5) -> list[SearchHit]:
        query_tokens = tokenize(query)
        scores: dict[str, float] = {}
        for doc_id, frequencies in self.term_frequencies.items():
            length = self.doc_lengths[doc_id]
            score = 0.0
            for token in query_tokens:
                frequency = frequencies.get(token, 0)
                if frequency == 0:
                    continue
                denominator = frequency + self.k1 * (
                    1 - self.b + self.b * length / (self.avg_length or 1)
                )
                score += self.idf.get(token, 0.0) * (frequency * (self.k1 + 1) / denominator)
            if score > 0:
                scores[doc_id] = score
        ranked = sorted(scores.items(), key=lambda item: item[1], reverse=True)
        return [
            SearchHit(doc_id=doc_id, score=score, url=self.documents[doc_id].url)
            for doc_id, score in ranked[:top_k]
        ]


class LocalCorpusSearch:
    """Search over the saved corpus. This is the offline default."""

    name = "local-corpus"

    def __init__(self, documents: list[SourceDocument]):
        self.index = BM25Index(documents)

    def search(self, query: str, top_k: int = 5) -> list[SearchHit]:
        return self.index.search(query, top_k=top_k)


class LiveSearch:
    """Optional HTTP search adapter, configured from the environment.

    It speaks to any endpoint that accepts ``?q=...`` and returns JSON with a
    ``results`` list of ``{"title", "url", "content"}`` objects, mirroring a
    SearXNG-style JSON response. It is clearly labelled and unused offline.
    """

    name = "live-search"

    def __init__(self, endpoint: str | None = None, timeout: float = 10.0):
        self.endpoint = endpoint or os.environ.get("CITECHECK_SEARCH_URL", "")
        self.timeout = timeout

    @property
    def configured(self) -> bool:
        return bool(self.endpoint)

    def search(self, query: str, top_k: int = 5) -> list[SearchHit]:
        if not self.configured:
            raise RuntimeError(
                "live search is not configured; set CITECHECK_SEARCH_URL or use LocalCorpusSearch"
            )
        url = f"{self.endpoint}{'&' if '?' in self.endpoint else '?'}q={urllib.parse.quote(query)}"
        with urllib.request.urlopen(url, timeout=self.timeout) as response:  # nosec - operator supplied
            payload = json.loads(response.read().decode("utf-8"))
        hits: list[SearchHit] = []
        for rank, item in enumerate(payload.get("results", [])[:top_k]):
            hits.append(
                SearchHit(
                    doc_id=item.get("url", f"live-{rank}"),
                    score=float(item.get("score", 1.0 / (rank + 1))),
                    url=item.get("url", ""),
                )
            )
        return hits


def build_search_backend(documents: list[SourceDocument]) -> SearchBackend:
    """Use live search only when explicitly configured, else the local corpus."""
    live = LiveSearch()
    if live.configured:
        return live
    return LocalCorpusSearch(documents)
