"""Core data types for CiteCheck."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Literal

Verdict = Literal["supported", "partial", "unsupported"]

VERDICTS: tuple[Verdict, ...] = ("supported", "partial", "unsupported")


@dataclass(frozen=True)
class SourceDocument:
    """A saved document snapshot. ``url`` is where the snapshot came from."""

    doc_id: str
    title: str
    text: str
    url: str = ""
    license: str = "CC-BY-4.0"

    @property
    def full_text(self) -> str:
        return f"{self.title}\n{self.text}"


@dataclass(frozen=True)
class Passage:
    """A contiguous span of a source document."""

    doc_id: str
    text: str
    start: int = 0

    @property
    def end(self) -> int:
        return self.start + len(self.text)


@dataclass
class Claim:
    """A claim, its source, the exact quote it relies on, and a verdict.

    ``gold`` is evaluation-only provenance. The deterministic writer records
    whether it grounded the claim in the quote by construction; production
    claims leave it ``None`` and the UI never reads it.
    """

    text: str
    doc_id: str
    quote: str
    verdict: Verdict | str = "pending"
    score: float = 0.0
    reason: str = ""
    gold: Verdict | None = None

    @property
    def accepted(self) -> bool:
        return self.verdict == "supported"


@dataclass
class ResearchResult:
    """Everything produced for one question."""

    question: str
    plan: list[str] = field(default_factory=list)
    claims: list[Claim] = field(default_factory=list)
    passages: list[Passage] = field(default_factory=list)
    steps: int = 0
    max_steps: int = 0
    truncated: bool = False
    quarantined: int = 0
    cost_usd: float = 0.0
    tokens: int = 0
    elapsed_s: float = 0.0

    @property
    def final_claims(self) -> list[Claim]:
        """Claims kept in the answer: supported, plus partials marked as such."""
        return [claim for claim in self.claims if claim.verdict in ("supported", "partial")]

    @property
    def supported_claims(self) -> list[Claim]:
        return [claim for claim in self.claims if claim.verdict == "supported"]

    @property
    def refused(self) -> bool:
        return not self.supported_claims


class StepBudget:
    """A hard cap on agent steps."""

    def __init__(self, max_steps: int = 40) -> None:
        if max_steps < 1:
            raise ValueError("max_steps must be positive")
        self.max_steps = max_steps
        self.used = 0

    def spend(self, n: int = 1) -> bool:
        """Spend ``n`` steps if they fit. Return ``True`` when they did."""
        if self.used + n > self.max_steps:
            return False
        self.used += n
        return True

    @property
    def remaining(self) -> int:
        return max(0, self.max_steps - self.used)

    @property
    def exhausted(self) -> bool:
        return self.remaining == 0
