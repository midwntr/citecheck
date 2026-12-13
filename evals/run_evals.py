"""The CiteCheck benchmark and CI gate.

Runs the question set in three configurations (no verification, quote check
only, quote check plus the support judge) and scores the verifier on the
labelled pairs. Every number it prints is computed here; the README copies
this output and never invents a value.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from citecheck.agent import ResearchAgent, detect_conflicts  # noqa: E402
from citecheck.corpus import load_corpus  # noqa: E402
from citecheck.models import Claim  # noqa: E402
from citecheck.verify import ClaimVerifier, DeterministicJudge, QuoteOnlyJudge  # noqa: E402

CORPUS_PATH = ROOT / "data" / "corpus"
QUESTIONS_PATH = ROOT / "data" / "questions.json"
PAIRS_PATH = ROOT / "data" / "verifier_pairs.json"


def load_json(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def _ratio(numerator: int, denominator: int) -> float:
    return round(numerator / denominator, 4) if denominator else 0.0


def evaluate_pairs(pairs: list[dict], corpus_text: dict[str, str], judge_name: str) -> dict:
    judge = DeterministicJudge() if judge_name == "deterministic" else QuoteOnlyJudge()
    def score(subset: list[dict]) -> dict:
        tp = fp = fn = 0
        correct = 0
        confusion = {
            label: {pred: 0 for pred in ("supported", "partial", "unsupported")}
            for label in ("supported", "partial", "unsupported")
        }
        verifier_local = ClaimVerifier(judge)
        for pair in subset:
            claim = Claim(text=pair["claim"], doc_id=pair["source_doc"], quote=pair["quote"])
            verifier_local.verify(claim, corpus_text[pair["source_doc"]])
            confusion[pair["label"]][str(claim.verdict)] += 1
            positive = pair["label"] == "supported"
            accepted = claim.verdict == "supported"
            correct += int(claim.verdict == pair["label"])
            if positive and accepted:
                tp += 1
            elif not positive and accepted:
                fp += 1
            elif positive and not accepted:
                fn += 1
        precision = _ratio(tp, tp + fp)
        recall = _ratio(tp, tp + fn)
        return {
            "pairs": len(subset),
            "accuracy": _ratio(correct, len(subset)),
            "precision": precision,
            "recall": recall,
            "f1": _ratio(2 * precision * recall, precision + recall) if precision + recall else 0.0,
            "confusion": confusion,
        }

    return {
        "all": score(pairs),
        "dev": score([pair for pair in pairs if pair["split"] == "dev"]),
        "test": score([pair for pair in pairs if pair["split"] == "test"]),
    }


def _kept(claims: list[Claim], mode: str) -> list[Claim]:
    if mode == "no-verification":
        return claims
    return [claim for claim in claims if claim.verdict in ("supported", "partial")]


def evaluate_questions(questions: list[dict], documents, mode: str) -> dict:
    if mode == "no-verification":
        agent = ResearchAgent(documents)
        verify = False
    elif mode == "quote-only":
        agent = ResearchAgent(documents, verifier=ClaimVerifier(QuoteOnlyJudge()))
        verify = True
    else:
        agent = ResearchAgent(documents, verifier=ClaimVerifier(DeterministicJudge()))
        verify = True

    results = [(entry, agent.run(entry["question"], verify=verify)) for entry in questions]
    claims = [claim for _, result in results for claim in result.claims]
    gold = [claim for claim in claims if claim.gold is not None]
    kept = [claim for _, result in results for claim in _kept(result.claims, mode)]

    tp = sum(1 for claim in gold if claim.gold == "supported" and claim.verdict == "supported")
    fp = sum(1 for claim in gold if claim.gold != "supported" and claim.verdict == "supported")
    fn = sum(1 for claim in gold if claim.gold == "supported" and claim.verdict != "supported")

    coverage_scores: list[float] = []
    unanswerable_hits: list[int] = []
    conflict_hits: list[int] = []
    for entry, result in results:
        kept_for_entry = _kept(result.claims, mode)
        if not entry.get("answerable", True):
            unanswerable_hits.append(int(not kept_for_entry))
            continue
        required = entry.get("required_facts", [])
        if required:
            text = " ".join(f"{claim.text} {claim.quote}" for claim in kept_for_entry).lower()
            coverage_scores.append(sum(1 for fact in required if fact.lower() in text) / len(required))
            if entry.get("conflict"):
                docs = {claim.doc_id for claim in kept_for_entry}
                conflict_hits.append(int(set(entry["expected_doc_ids"]) <= docs))

    return {
        "mode": mode,
        "questions": len(questions),
        "claims": len(claims),
        "gold_unsupported_rate": _ratio(
            sum(1 for claim in gold if claim.gold == "unsupported"), len(gold)
        ),
        "gold_unsupported_or_partial_rate": _ratio(
            sum(1 for claim in gold if claim.gold != "supported"), len(gold)
        ),
        "kept_claims": len(kept),
        "kept_unsupported_rate": _ratio(
            sum(1 for claim in kept if claim.gold == "unsupported"), len(kept)
        ),
        "kept_unsupported_or_partial_rate": _ratio(
            sum(1 for claim in kept if claim.gold != "supported"), len(kept)
        ),
        "verifier_precision": _ratio(tp, tp + fp),
        "verifier_recall": _ratio(tp, tp + fn),
        "coverage": round(sum(coverage_scores) / len(coverage_scores), 4) if coverage_scores else 0.0,
        "unanswerable_accuracy": _ratio(sum(unanswerable_hits), len(unanswerable_hits)),
        "conflict_coverage": _ratio(sum(conflict_hits), len(conflict_hits)),
        "cost_usd": round(sum(result.cost_usd for _, result in results), 6),
        "cost_per_question_usd": round(
            sum(result.cost_usd for _, result in results) / max(1, len(results)), 6
        ),
        "tokens": sum(result.tokens for _, result in results),
        "mean_ms": round(
            1000 * sum(result.elapsed_s for _, result in results) / max(1, len(results)), 2
        ),
        "truncated_runs": sum(1 for _, result in results if result.truncated),
        "quarantined_lines": sum(result.quarantined for _, result in results),
        "conflict_pairs": sum(len(detect_conflicts(result.supported_claims)) for _, result in results),
    }


TABLE_COLUMNS = [
    ("mode", "mode", 20),
    ("claims", "claims", 7),
    ("gold_unsupported_rate", "unsup%", 7),
    ("gold_unsupported_or_partial_rate", "unsup+part%", 11),
    ("kept_unsupported_rate", "kept unsup%", 12),
    ("kept_unsupported_or_partial_rate", "kept u+p%", 10),
    ("verifier_precision", "prec", 7),
    ("verifier_recall", "recall", 7),
    ("coverage", "coverage", 9),
    ("unanswerable_accuracy", "unans", 7),
    ("conflict_coverage", "conflict", 9),
    ("cost_per_question_usd", "usd/q", 8),
    ("mean_ms", "ms/q", 8),
]


def print_table(rows: list[dict]) -> None:
    header = "".join(name.ljust(width) for _, name, width in TABLE_COLUMNS)
    print(header)
    print("-" * len(header))
    for row in rows:
        line = ""
        for key, _, width in TABLE_COLUMNS:
            value = row[key]
            if isinstance(value, float):
                cell = f"{value:.3f}"
            else:
                cell = str(value)
            line += cell.ljust(width)
        print(line)


def main() -> int:
    parser = argparse.ArgumentParser(description="Run the CiteCheck benchmark")
    parser.add_argument("--questions", type=Path, default=QUESTIONS_PATH)
    parser.add_argument("--corpus", type=Path, default=CORPUS_PATH)
    parser.add_argument("--pairs", type=Path, default=PAIRS_PATH)
    parser.add_argument("--json", action="store_true", help="print the full report as JSON")
    parser.add_argument("--max-unsupported", type=float, default=0.05)
    parser.add_argument("--min-coverage", type=float, default=0.6)
    parser.add_argument("--min-verifier-precision", type=float, default=0.8)
    parser.add_argument("--min-verifier-recall", type=float, default=0.8)
    parser.add_argument("--min-unanswerable", type=float, default=0.9)
    parser.add_argument("--min-conflict", type=float, default=0.8)
    args = parser.parse_args()

    documents = load_corpus(args.corpus)
    questions = load_json(args.questions)
    pairs = load_json(args.pairs)
    corpus_text = {document.doc_id: document.text for document in documents}

    modes = ["no-verification", "quote-only", "full"]
    ablations = {mode: evaluate_questions(questions, documents, mode) for mode in modes}
    pair_report = evaluate_pairs(pairs, corpus_text, "deterministic")

    print_table([ablations[mode] for mode in modes])
    print()
    print("Verifier on labelled pairs (deterministic judge):")
    for split in ("dev", "test", "all"):
        scores = pair_report[split]
        print(
            f"  {split:4s} n={scores['pairs']:3d}  accuracy={scores['accuracy']:.3f}  "
            f"precision={scores['precision']:.3f}  recall={scores['recall']:.3f}  "
            f"f1={scores['f1']:.3f}"
        )
    print("  test confusion (label -> predicted):")
    for label, row in pair_report["test"]["confusion"].items():
        print(f"    {label:11s} {row}")

    full = ablations["full"]
    baseline = ablations["no-verification"]
    print()
    print(
        f"unsupported claims: {baseline['gold_unsupported_rate']:.1%} -> "
        f"{full['kept_unsupported_rate']:.1%} across {full['questions']} questions"
    )

    if args.json:
        print(json.dumps({"ablations": ablations, "pairs": pair_report}, indent=2))

    failures: list[str] = []
    if full["kept_unsupported_rate"] > args.max_unsupported:
        failures.append(f"kept unsupported rate {full['kept_unsupported_rate']} > {args.max_unsupported}")
    if full["coverage"] < args.min_coverage:
        failures.append(f"coverage {full['coverage']} < {args.min_coverage}")
    if pair_report["test"]["precision"] < args.min_verifier_precision:
        failures.append(f"verifier precision {pair_report['test']['precision']} < {args.min_verifier_precision}")
    if pair_report["test"]["recall"] < args.min_verifier_recall:
        failures.append(f"verifier recall {pair_report['test']['recall']} < {args.min_verifier_recall}")
    if full["unanswerable_accuracy"] < args.min_unanswerable:
        failures.append(f"unanswerable accuracy {full['unanswerable_accuracy']} < {args.min_unanswerable}")
    if full["conflict_coverage"] < args.min_conflict:
        failures.append(f"conflict coverage {full['conflict_coverage']} < {args.min_conflict}")

    if failures:
        for failure in failures:
            print(f"eval gate failed: {failure}", file=sys.stderr)
        return 1
    print("eval gate passed", file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
