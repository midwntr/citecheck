"""CiteCheck: a research agent that verifies its own claims."""

from .agent import ResearchAgent, detect_conflicts
from .corpus import load_corpus
from .fetch import CorpusFetcher, HttpFetcher, RateLimiter, looks_like_instruction
from .llm import MockClient, OpenAICompatClient, build_model_client
from .models import Claim, Passage, ResearchResult, SourceDocument, StepBudget
from .passages import extract_passages
from .planner import plan
from .search import BM25Index, LiveSearch, LocalCorpusSearch
from .verify import ClaimVerifier, DeterministicJudge
from .writer import DeterministicWriter

__all__ = [
    "BM25Index",
    "Claim",
    "ClaimVerifier",
    "CorpusFetcher",
    "DeterministicJudge",
    "DeterministicWriter",
    "HttpFetcher",
    "LiveSearch",
    "LocalCorpusSearch",
    "MockClient",
    "OpenAICompatClient",
    "Passage",
    "RateLimiter",
    "ResearchAgent",
    "ResearchResult",
    "SourceDocument",
    "StepBudget",
    "build_model_client",
    "detect_conflicts",
    "extract_passages",
    "load_corpus",
    "looks_like_instruction",
    "plan",
]
