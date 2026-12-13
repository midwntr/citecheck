"""Planning: turn a question into a small set of search sub-queries.

The deterministic planner is the offline default. An LLM planner can be
dropped in behind the same function signature.
"""

from __future__ import annotations

import re

QUESTION_WORDS = {
    "what", "when", "where", "which", "who", "why", "how", "does", "do",
    "did", "is", "are", "was", "were", "can", "should", "would", "the",
    "a", "an", "of", "in", "on", "for", "to", "and", "or", "it", "its",
    "this", "that", "these", "those", "many", "much", "project",
}


def _keywords(question: str) -> list[str]:
    words = re.findall(r"[A-Za-z0-9][A-Za-z0-9.'-]*", question.lower())
    return [word.strip(".'-") for word in words if word.strip(".'-") not in QUESTION_WORDS]


def plan(question: str, max_subqueries: int = 2) -> list[str]:
    """Split on explicit conjunctions, then add a keyword-only variant."""
    question = question.strip()
    if not question:
        return []
    parts = [part.strip(" ?.") for part in re.split(r"\band\b|;", question) if part.strip()]
    subqueries: list[str] = []
    for part in parts:
        if part and part not in subqueries:
            subqueries.append(part)
    keywords = " ".join(_keywords(question))
    if keywords and keywords not in subqueries:
        subqueries.append(keywords)
    return subqueries[:max_subqueries]
