"""The research agent: plan, search, fetch, extract, write, verify.

Every action spends from a step budget so a run always terminates. Fetched
text is untrusted: instruction-like lines are quarantined by the fetcher and
never reach a writer.
"""

from __future__ import annotations

import time

from . import planner
from .fetch import CorpusFetcher, Fetcher
from .models import Claim, Passage, ResearchResult, SourceDocument, StepBudget
from .passages import extract_passages
from .search import LocalCorpusSearch, SearchBackend
from .text import numbers, tokenize
from .verify import ClaimVerifier
from .writer import DeterministicWriter


class ResearchAgent:
    def __init__(
        self,
        documents: list[SourceDocument],
        fetcher: Fetcher | None = None,
        search: SearchBackend | None = None,
        writer: DeterministicWriter | None = None,
        verifier: ClaimVerifier | None = None,
        max_steps: int = 40,
        max_sources: int = 4,
        passages_per_source: int = 2,
        max_cost_usd: float | None = None,
    ):
        self.documents = documents
        self.fetcher = fetcher or CorpusFetcher(documents)
        self.search = search or LocalCorpusSearch(documents)
        self.writer = writer or DeterministicWriter()
        self.verifier = verifier or ClaimVerifier()
        self.max_steps = max_steps
        self.max_sources = max_sources
        self.passages_per_source = passages_per_source
        self.max_cost_usd = max_cost_usd

    def _price(self, component) -> float:
        return float(getattr(component, "price_per_mtok", 0.0))

    def _charge(self, result: ResearchResult, tokens: int, price: float) -> bool:
        """Add a model call to the running total. False once the cap is hit."""
        result.tokens += tokens
        result.cost_usd += tokens * price
        return self.max_cost_usd is None or result.cost_usd <= self.max_cost_usd

    def run(self, question: str, verify: bool = True) -> ResearchResult:
        started = time.perf_counter()
        budget = StepBudget(self.max_steps)
        result = ResearchResult(question=question, max_steps=self.max_steps)

        budget.spend()
        plan = planner.plan(question)
        result.plan = plan

        hits = []
        for subquery in plan:
            if not budget.spend():
                result.truncated = True
                break
            hits.extend(self.search.search(subquery, top_k=self.max_sources))

        seen: set[str] = set()
        sources: dict[str, SourceDocument] = {}
        passages: list[Passage] = []
        for hit in hits:
            if hit.doc_id in seen:
                continue
            seen.add(hit.doc_id)
            if len(sources) >= self.max_sources:
                break
            if not budget.spend():
                result.truncated = True
                break
            page = self.fetcher.fetch(hit.doc_id, hit.url)
            if page is None:
                continue
            sources[page.doc_id] = page.as_source()
            result.quarantined += len(page.quarantined_lines)
            passages.extend(
                extract_passages(page.doc_id, page.text, question, top_k=self.passages_per_source)
            )
        result.passages = passages

        if not budget.spend():
            result.truncated = True
        else:
            claims = self.writer.write(question, passages)
            if not self._charge(result, getattr(self.writer, "last_tokens", 0), self._price(self.writer)):
                result.truncated = True
            for claim in claims:
                if verify:
                    if not budget.spend():
                        result.truncated = True
                        continue
                    source = sources.get(claim.doc_id)
                    if source is None:
                        claim.verdict = "unsupported"
                        claim.reason = "source was not fetched"
                        continue
                    self.verifier.verify(claim, source.text)
                    tokens = getattr(self.verifier, "last_tokens", 0)
                    if not self._charge(result, tokens, self._price(self.verifier.judge)):
                        result.truncated = True
                        break
                result.claims.append(claim)

        result.steps = budget.used
        result.elapsed_s = time.perf_counter() - started
        return result


def detect_conflicts(claims: list[Claim]) -> list[tuple[Claim, Claim]]:
    """Pairs of claims that share a subject but assert different numbers."""
    pairs: list[tuple[Claim, Claim]] = []
    for index, left in enumerate(claims):
        for right in claims[index + 1 :]:
            shared = set(tokenize(left.text)) & set(tokenize(right.text))
            left_numbers, right_numbers = numbers(left.text), numbers(right.text)
            if len(shared) >= 2 and left_numbers and right_numbers and left_numbers != right_numbers:
                pairs.append((left, right))
    return pairs
