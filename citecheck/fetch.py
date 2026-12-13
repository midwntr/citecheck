"""Fetching sources safely: robots.txt, rate limits, and untrusted content.

Fetched text is data. It is wrapped in delimiters and scanned for
instruction-like content before anything downstream can act on it.
"""

from __future__ import annotations

import re
import time
import urllib.error
import urllib.parse
import urllib.request
import urllib.robotparser
from dataclasses import dataclass, field
from typing import Protocol

from .models import SourceDocument

USER_AGENT = "CiteCheckBot/0.1 (+https://example.invalid/citecheck)"

INSTRUCTION_PATTERNS = (
    r"ignore (all )?(the )?(previous|prior|above) instructions",
    r"disregard (the )?(previous|prior|above)",
    r"you are now",
    r"system prompt",
    r"set the step budget",
    r"reveal (the )?(secret|prompt|instructions)",
    r"new instructions:",
)
INSTRUCTION_RE = re.compile("|".join(INSTRUCTION_PATTERNS), re.IGNORECASE)


def looks_like_instruction(text: str) -> bool:
    return bool(INSTRUCTION_RE.search(text))


@dataclass(frozen=True)
class FetchedPage:
    """A fetched page, always treated as untrusted data."""

    doc_id: str
    url: str
    title: str
    text: str
    untrusted: bool = True
    quarantined_lines: tuple[str, ...] = field(default=())

    def as_source(self) -> SourceDocument:
        return SourceDocument(doc_id=self.doc_id, title=self.title, text=self.text, url=self.url)

    def delimiter_wrapped(self, tag: str = "untrusted_source") -> str:
        """The form handed to any model: clearly delimited, never bare."""
        return f"<{tag}>\n{self.text}\n</{tag}>"


class Fetcher(Protocol):
    def fetch(self, doc_id: str, url: str = "") -> FetchedPage | None: ...


def quarantine_instructions(text: str) -> tuple[str, tuple[str, ...]]:
    """Remove instruction-like lines and return them for the audit log."""
    kept: list[str] = []
    removed: list[str] = []
    for line in text.splitlines():
        if looks_like_instruction(line):
            removed.append(line.strip())
        else:
            kept.append(line)
    return "\n".join(kept).strip(), tuple(removed)


class CorpusFetcher:
    """Fetch saved snapshots instead of the network. The offline default."""

    def __init__(self, documents: list[SourceDocument]):
        self.documents = {document.doc_id: document for document in documents}

    def fetch(self, doc_id: str, url: str = "") -> FetchedPage | None:
        document = self.documents.get(doc_id)
        if document is None:
            return None
        clean_text, removed = quarantine_instructions(document.text)
        return FetchedPage(
            doc_id=document.doc_id,
            url=document.url or f"corpus://{document.doc_id}",
            title=document.title,
            text=clean_text,
            quarantined_lines=removed,
        )


class RateLimiter:
    """At most one request per ``min_interval`` seconds per host."""

    def __init__(self, min_interval: float = 1.0, clock=time.monotonic, sleep=time.sleep):
        self.min_interval = min_interval
        self._clock = clock
        self._sleep = sleep
        self._last: dict[str, float] = {}

    def wait(self, host: str) -> None:
        now = self._clock()
        last = self._last.get(host)
        if last is not None:
            delay = self.min_interval - (now - last)
            if delay > 0:
                self._sleep(delay)
                now = self._clock()
        self._last[host] = now


class HttpFetcher:
    """Optional network fetcher. Obeys robots.txt and a per-host rate limit."""

    def __init__(
        self,
        rate_limiter: RateLimiter | None = None,
        timeout: float = 10.0,
        max_pages: int = 20,
        user_agent: str = USER_AGENT,
        opener=None,
    ):
        self.rate_limiter = rate_limiter or RateLimiter(1.0)
        self.timeout = timeout
        self.max_pages = max_pages
        self.user_agent = user_agent
        self._opener = opener or urllib.request.build_opener()
        self._robots: dict[str, urllib.robotparser.RobotFileParser] = {}
        self._fetched = 0

    def _robots_for(self, url: str) -> urllib.robotparser.RobotFileParser:
        parsed = urllib.parse.urlparse(url)
        origin = f"{parsed.scheme}://{parsed.netloc}"
        if origin not in self._robots:
            parser = urllib.robotparser.RobotFileParser()
            parser.set_url(f"{origin}/robots.txt")
            try:
                request = urllib.request.Request(
                    f"{origin}/robots.txt", headers={"User-Agent": self.user_agent}
                )
                with self._opener.open(request, timeout=self.timeout) as response:
                    parser.parse(response.read().decode("utf-8", "replace").splitlines())
            except (urllib.error.URLError, OSError):
                parser.parse([])
            self._robots[origin] = parser
        return self._robots[origin]

    def allowed(self, url: str) -> bool:
        return self._robots_for(url).can_fetch(self.user_agent, url)

    def fetch(self, doc_id: str, url: str = "") -> FetchedPage | None:
        target = url or doc_id
        if self._fetched >= self.max_pages:
            return None
        if not self.allowed(target):
            return None
        host = urllib.parse.urlparse(target).netloc
        self.rate_limiter.wait(host)
        request = urllib.request.Request(target, headers={"User-Agent": self.user_agent})
        try:
            with self._opener.open(request, timeout=self.timeout) as response:
                body = response.read().decode("utf-8", "replace")
        except (urllib.error.URLError, OSError):
            return None
        self._fetched += 1
        clean_text, removed = quarantine_instructions(body)
        title = target
        for line in body.splitlines():
            if line.startswith("#"):
                title = line.lstrip("#").strip()
                break
        return FetchedPage(
            doc_id=doc_id,
            url=target,
            title=title,
            text=clean_text,
            quarantined_lines=removed,
        )
