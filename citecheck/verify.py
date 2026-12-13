"""Claim verification.

Two stages, in this order:

1. A code check: the exact quote must exist in the cited source. A model never
   sees a claim whose quote cannot be found, so fabricated quotes are rejected
   without spending a token.
2. A support judgement: does the quote actually entail the claim? The
   deterministic judge is a documented heuristic stand-in for an NLI model.
   An LLM judge can be plugged in behind the same interface.
"""

from __future__ import annotations

from dataclasses import dataclass

from .llm import ModelClient
from .models import Claim, Verdict
from .text import NUMBER_RE, has_negation, quote_exists, tokenize


@dataclass(frozen=True)
class SupportJudgement:
    verdict: Verdict
    score: float
    reason: str


class DeterministicJudge:
    """Token-level entailment heuristic.

    It rejects claims that introduce a number or negation the quote lacks, then
    grades the rest by how much of the claim's content the quote covers. It is
    a baseline, not a truth oracle: it cannot understand paraphrase, so a
    supported claim phrased with synonyms can be scored too low.
    """

    name = "deterministic-judge"
    price_per_mtok = 0.0

    def __init__(self, supported_at: float = 0.85, partial_at: float = 0.3):
        self.supported_at = supported_at
        self.partial_at = partial_at
        self.last_tokens = 0

    def judge(self, claim: Claim) -> SupportJudgement:
        claim_text, quote = claim.text, claim.quote
        self.last_tokens = len(tokenize(claim_text)) + len(tokenize(quote))

        claim_numbers = set(NUMBER_RE.findall(claim_text))
        quote_numbers = set(NUMBER_RE.findall(quote))
        missing_numbers = claim_numbers - quote_numbers
        if missing_numbers:
            return SupportJudgement(
                "unsupported", 0.0, f"number(s) not in quote: {sorted(missing_numbers)}"
            )

        if has_negation(claim_text) != has_negation(quote):
            return SupportJudgement("unsupported", 0.0, "negation mismatch")

        claim_tokens = set(tokenize(claim_text))
        if not claim_tokens:
            return SupportJudgement("partial", 0.0, "claim has no content tokens")
        quote_tokens = set(tokenize(quote))
        ratio = len(claim_tokens & quote_tokens) / len(claim_tokens)

        if ratio >= self.supported_at:
            return SupportJudgement("supported", round(ratio, 4), "quote covers the claim")
        if ratio >= self.partial_at:
            return SupportJudgement(
                "partial", round(ratio, 4), "quote covers only part of the claim"
            )
        return SupportJudgement("unsupported", round(ratio, 4), "quote barely overlaps claim")


JUDGE_PROMPT = """Decide whether the quote supports the claim.
Answer with one word: supported, partial, or unsupported.

Claim: {claim}
Quote: {quote}
"""


class LLMJudge:
    """Optional judge backed by a real OpenAI-compatible model."""

    name = "llm-judge"

    def __init__(self, client: ModelClient, price_per_mtok: float = 0.0):
        self.client = client
        self.price_per_mtok = price_per_mtok
        self.last_tokens = 0

    def judge(self, claim: Claim) -> SupportJudgement:
        completion = self.client.complete(
            JUDGE_PROMPT.format(claim=claim.text, quote=claim.quote)
        )
        self.last_tokens = completion.input_tokens + completion.output_tokens
        word = completion.text.strip().lower().split()[0] if completion.text.strip() else ""
        if word in ("supported", "partial", "unsupported"):
            return SupportJudgement(word, 1.0, "llm judge")  # type: ignore[arg-type]
        return SupportJudgement("partial", 0.5, "unparseable judge output")


class QuoteOnlyJudge:
    """Ablation judge: accepts anything whose quote exists. Judges nothing."""

    name = "quote-only"
    price_per_mtok = 0.0

    def __init__(self) -> None:
        self.last_tokens = 0

    def judge(self, claim: Claim) -> SupportJudgement:
        self.last_tokens = 0
        return SupportJudgement("supported", 1.0, "quote exists; support not judged")


class ClaimVerifier:
    """Runs the quote check, then the support judge."""

    def __init__(self, judge: DeterministicJudge | LLMJudge | QuoteOnlyJudge | None = None):
        self.judge = judge or DeterministicJudge()
        self.last_tokens = 0

    def verify(self, claim: Claim, source_text: str) -> Claim:
        if not quote_exists(claim.quote, source_text):
            self.last_tokens = 0
            claim.verdict = "unsupported"
            claim.score = 0.0
            claim.reason = "quote not found in the cited source"
            return claim
        judgement = self.judge.judge(claim)
        self.last_tokens = self.judge.last_tokens
        claim.verdict = judgement.verdict
        claim.score = judgement.score
        claim.reason = judgement.reason
        return claim
