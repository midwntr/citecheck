"""Command line entry points: ask a question, run a demo, or serve the UI."""

from __future__ import annotations

import argparse
import json
from dataclasses import asdict
from pathlib import Path

from .agent import ResearchAgent, detect_conflicts
from .corpus import load_corpus
from .ui import serve

ROOT = Path(__file__).resolve().parent.parent
CORPUS_PATH = ROOT / "data" / "corpus"


def build_agent() -> ResearchAgent:
    return ResearchAgent(load_corpus(CORPUS_PATH))


def _summary(question: str) -> dict:
    result = build_agent().run(question)
    return {
        "question": question,
        "plan": result.plan,
        "steps": result.steps,
        "max_steps": result.max_steps,
        "truncated": result.truncated,
        "quarantined": result.quarantined,
        "cost_usd": round(result.cost_usd, 6),
        "tokens": result.tokens,
        "elapsed_ms": round(result.elapsed_s * 1000, 2),
        "refused": result.refused,
        "claims": [asdict(claim) for claim in result.claims],
        "conflicts": [
            [left.text, right.text] for left, right in detect_conflicts(result.supported_claims)
        ],
    }


def ask_command(question: str) -> int:
    print(json.dumps(_summary(question), indent=2))
    return 0


def demo_command(question: str) -> int:
    result = build_agent().run(question)
    print(f"Question: {question}")
    print(f"Plan: {result.plan}")
    print(
        f"Steps: {result.steps}/{result.max_steps}  cost: ${result.cost_usd:.6f}  "
        f"tokens: {result.tokens}  elapsed: {result.elapsed_s * 1000:.1f} ms"
    )
    print()
    if not result.claims:
        print("No claims. The agent refused.")
    for index, claim in enumerate(result.claims, start=1):
        print(f"[{index}] {claim.verdict.upper()}  ({claim.doc_id})")
        print(f"    claim: {claim.text}")
        print(f"    quote: {claim.quote}")
        if claim.reason:
            print(f"    why:   {claim.reason}")
    conflicts = detect_conflicts(result.supported_claims)
    if conflicts:
        print()
        print("Conflicting sources:")
        for left, right in conflicts:
            print(f"  - {left.text}  vs  {right.text}")
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(prog="citecheck", description="A citing research agent")
    subparsers = parser.add_subparsers(dest="command", required=True)

    ask_parser = subparsers.add_parser("ask", help="answer one question as JSON")
    ask_parser.add_argument("question")

    demo_parser = subparsers.add_parser("demo", help="answer one question as a readable report")
    demo_parser.add_argument(
        "question", nargs="?", default="What chunk size is used, and what do the sources disagree on?"
    )

    serve_parser = subparsers.add_parser("serve", help="serve the report UI")
    serve_parser.add_argument("--port", type=int, default=8000)
    serve_parser.add_argument("--question", default="How does hybrid retrieval merge ranked lists?")

    args = parser.parse_args()
    if args.command == "ask":
        return ask_command(args.question)
    if args.command == "demo":
        return demo_command(args.question)
    serve(build_agent, port=args.port, question=args.question)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
