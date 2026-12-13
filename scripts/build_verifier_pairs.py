"""Build the 200 labelled claim-and-passage pairs for the verifier.

Labels are assigned by construction, not by a model: each transformation has a
known effect on support.

    supported    the quote entails the claim
    partial      the quote supports part of the claim
    unsupported  the quote does not support the claim

Half of each label bucket goes to the dev split (used to choose thresholds) and
half to the test split (reported and gated in CI). Nothing here reads the
verifier's output. Run: python3 scripts/build_verifier_pairs.py
"""

from __future__ import annotations

import json
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from citecheck.corpus import load_corpus  # noqa: E402
from citecheck.text import NUMBER_RE, split_sentences, tokenize  # noqa: E402

OUT = ROOT / "data" / "verifier_pairs.json"
QUOTAS = {"supported": 70, "partial": 60, "unsupported": 70}
TARGETS = {
    "exact": 35,
    "synonym": 35,
    "append-clause": 60,
    "number-swap": 25,
    "negate": 20,
    "wrong-quote": 15,
    "unit-swap": 5,
    "fabricated-quote": 5,
}

SYNONYMS = {
    "recommends": "suggests",
    "uses": "employs",
    "requires": "needs",
    "improves": "increases",
    "reports": "finds",
    "controls": "governs",
    "combines": "merges",
}


def eligible(sentence: str) -> bool:
    return 40 <= len(sentence) <= 240 and len(set(tokenize(sentence))) >= 4


def _synonym(sentence: str) -> str | None:
    for original, replacement in SYNONYMS.items():
        if original in sentence.lower():
            index = sentence.lower().index(original)
            return sentence[:index] + replacement + sentence[index + len(original):]
    return None


def _first_number(sentence: str) -> str | None:
    match = NUMBER_RE.search(sentence)
    return match.group(0) if match else None


def options_for(sentence: str, other: str) -> dict[str, tuple[str, str, str]]:
    """Map transform name to (label, claim, quote) for one sentence."""
    options: dict[str, tuple[str, str, str]] = {
        "exact": ("supported", sentence, sentence)
    }
    synonym = _synonym(sentence)
    if synonym:
        options["synonym"] = ("supported", synonym, sentence)
    if other:
        clause = other.split(",")[0].strip()
        options["append-clause"] = ("partial", f"{sentence} {clause}", sentence)
    number = _first_number(sentence)
    if number:
        try:
            swapped = sentence.replace(number, str(int(float(number)) + 7), 1)
        except ValueError:
            swapped = sentence.replace(number, "999", 1)
        options["number-swap"] = ("unsupported", swapped, sentence)
    options["negate"] = ("unsupported", f"It is not true that {sentence}", sentence)
    if other:
        options["wrong-quote"] = ("unsupported", sentence, other)
    if "tokens" in sentence:
        options["unit-swap"] = (
            "unsupported",
            sentence.replace("tokens", "words", 1),
            sentence,
        )
    words = sentence.split()
    if len(words) >= 6:
        options["fabricated-quote"] = (
            "unsupported",
            sentence,
            " ".join(words[:2] + words[3:]),
        )
    return options


def build() -> list[dict]:
    corpus = {doc.doc_id: doc for doc in load_corpus(ROOT / "data" / "corpus")}
    pools: dict[str, list[tuple[str, str, str, str]]] = defaultdict(list)
    for doc_id in sorted(corpus):
        lines = [line for line in split_sentences(corpus[doc_id].text) if eligible(line)]
        for index, sentence in enumerate(lines):
            other = lines[(index + 1) % len(lines)] if len(lines) > 1 else ""
            for transform, (label, claim, quote) in options_for(sentence, other).items():
                pools[transform].append((label, claim, quote, doc_id))

    counts = {label: 0 for label in QUOTAS}
    seen: set[tuple[str, str]] = set()
    chosen: list[tuple[str, str, str, str]] = []
    for transform, target in TARGETS.items():
        taken = 0
        for label, claim, quote, doc_id in pools[transform]:
            if taken >= target or counts[label] >= QUOTAS[label]:
                break
            if (claim, quote) in seen or not quote:
                continue
            seen.add((claim, quote))
            chosen.append((label, claim, quote, doc_id))
            counts[label] += 1
            taken += 1

    for label, quota in QUOTAS.items():
        if counts[label] >= quota:
            continue
        for transform in ("exact", "append-clause", "number-swap", "negate", "wrong-quote"):
            for item_label, claim, quote, doc_id in pools[transform]:
                if counts[label] >= quota:
                    break
                if item_label != label or (claim, quote) in seen or not quote:
                    continue
                seen.add((claim, quote))
                chosen.append((label, claim, quote, doc_id))
                counts[label] += 1

    chosen.sort(key=lambda item: (item[0], item[3], item[1]))
    pairs: list[dict] = []
    bucket = defaultdict(int)
    for label, claim, quote, doc_id in chosen:
        index = bucket[label]
        bucket[label] += 1
        pairs.append(
            {
                "id": f"pair-{len(pairs) + 1:03d}",
                "claim": claim,
                "quote": quote,
                "source_doc": doc_id,
                "label": label,
                "split": "dev" if index % 2 == 0 else "test",
            }
        )
    return pairs


def main() -> int:
    pairs = build()
    OUT.write_text(json.dumps(pairs, indent=2) + "\n", encoding="utf-8")
    counts: dict[str, int] = defaultdict(int)
    for pair in pairs:
        counts[pair["label"]] += 1
    print(f"wrote {len(pairs)} pairs to {OUT.relative_to(ROOT)}: {dict(counts)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
