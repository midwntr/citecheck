"""Loading the saved document corpus."""

from __future__ import annotations

from pathlib import Path

from .models import SourceDocument


def load_document(path: str | Path) -> SourceDocument:
    path = Path(path)
    raw = path.read_text(encoding="utf-8").strip()
    lines = raw.splitlines()
    title = path.stem.replace("-", " ").title()
    body = raw
    if lines and lines[0].startswith("#"):
        title = lines[0].lstrip("#").strip()
        body = "\n".join(lines[1:]).strip()
    return SourceDocument(doc_id=path.stem, title=title, text=body)


def load_corpus(directory: str | Path) -> list[SourceDocument]:
    directory = Path(directory)
    if not directory.is_dir():
        raise FileNotFoundError(f"corpus directory not found: {directory}")
    return [load_document(path) for path in sorted(directory.glob("*.md"))]
