#!/usr/bin/env python3
"""Retrieval evaluation for EcoMind AI.

Runs a fixed set of realistic questions against the knowledge base and reports
how often the correct document is retrieved. Two views are measured:

* **Document ranking** — is the expected file the first (and in the top three)
  document returned by ``KnowledgeBase.search_documents``? This is what a user
  experiences as "did it look in the right place?".
* **Chunk grounding** — does at least one of the top-three retrieved chunks
  contain a term the answer must mention? A right document with the wrong
  passage still produces a weak answer, so this is measured separately.

Usage
-----
    python scripts/evaluate_retrieval.py
    python scripts/evaluate_retrieval.py --verbose
    python scripts/evaluate_retrieval.py --json
    python scripts/evaluate_retrieval.py --min-hit1 0.8 --min-hit3 0.95

Exit code is 0 when the thresholds are met and 1 otherwise, so the script can
gate a build or a submission checklist.
"""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import dataclass
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from app.rag import KnowledgeBase  # noqa: E402


@dataclass(frozen=True)
class Case:
    """One evaluation question and what a correct retrieval looks like."""

    question: str
    expected_document: str
    keywords: tuple[str, ...]


#: Questions written the way a user would ask them, spread over the five
#: documents. They are deliberately independent from the unit tests so that
#: tuning on one set does not silently inflate the other.
CASES: tuple[Case, ...] = (
    # --- energy.md ---------------------------------------------------------
    Case("How can I reduce my electricity use at home?", "energy.md",
         ("kwh", "electricity", "appliance", "led")),
    Case("How do I cut standby power consumption?", "energy.md",
         ("standby", "power strip", "wall")),
    Case("What is the best way to insulate a water heater?", "energy.md",
         ("water heater", "insulat", "timer")),
    Case("How can I lower my air conditioning bill?", "energy.md",
         ("air condition", "25", "filter", "thermostat")),
    Case("Do LED bulbs really save energy?", "energy.md",
         ("led", "bulb", "lighting")),
    Case("Why does my fridge use so much electricity?", "energy.md",
         ("fridge", "refriger", "freezer")),
    # --- transport.md ------------------------------------------------------
    Case("How much CO2 does a flight produce?", "transport.md",
         ("flight", "short-haul", "train")),
    Case("Should I buy an electric car?", "transport.md",
         ("electric", "car", "grid")),
    Case("What is the most efficient way to drive and save fuel?", "transport.md",
         ("eco-driving", "fuel", "tyre", "accelerat")),
    Case("Is public transport better than driving?", "transport.md",
         ("public transport", "bus", "metro", "passenger")),
    Case("Does eco-driving actually reduce fuel consumption?", "transport.md",
         ("eco-driving", "fuel", "5-15")),
    # --- waste.md ----------------------------------------------------------
    Case("How do I start composting food scraps?", "waste.md",
         ("compost", "green", "brown", "scrap")),
    Case("Is recycling plastic actually useful?", "waste.md",
         ("plastic", "recycl", "packaging")),
    Case("What can I put in the recycling bin?", "waste.md",
         ("recycl", "paper", "glass", "metal")),
    Case("How should I dispose of old batteries and electronics?", "waste.md",
         ("batter", "electronic", "collection")),
    Case("Why does food waste in landfill matter?", "waste.md",
         ("methane", "landfill", "food")),
    # --- water.md ----------------------------------------------------------
    Case("How can I save water in the bathroom?", "water.md",
         ("shower", "toilet", "water")),
    Case("How do I fix a leaking toilet?", "water.md",
         ("leak", "toilet", "flapper", "meter")),
    Case("How do I reduce shower water use?", "water.md",
         ("shower", "water", "litre")),
    Case("Can I reuse greywater for plants?", "water.md",
         ("greywater", "plants", "reuse")),
    # --- food.md -----------------------------------------------------------
    Case("Which foods have the lowest carbon footprint?", "food.md",
         ("legume", "lentil", "bean", "vegetable")),
    Case("Is a plant-based diet better for the environment?", "food.md",
         ("plant", "meat", "beef", "legume")),
    Case("How can I reduce food waste at home?", "food.md",
         ("food waste", "plan", "leftover", "compost")),
    Case("Is local food always better than imported food?", "food.md",
         ("local", "season", "transport", "produce")),
)


def evaluate(knowledge_base: KnowledgeBase, cases: tuple[Case, ...]) -> dict:
    """Compute hit rates, MRR and chunk grounding for the given cases."""
    rows = []
    reciprocal_ranks = []
    hits_at_1 = 0
    hits_at_3 = 0
    chunk_hits = 0

    for case in cases:
        ranked = knowledge_base.search_documents(case.question, top_k=5)
        documents = [item.document for item in ranked]
        rank = (
            documents.index(case.expected_document) + 1
            if case.expected_document in documents
            else None
        )

        hits_at_1 += rank == 1
        hits_at_3 += rank is not None and rank <= 3
        reciprocal_ranks.append(1.0 / rank if rank else 0.0)

        chunks = knowledge_base.search(case.question, top_k=3)
        joined = " ".join(result.chunk.text.lower() for result in chunks)
        matched_keywords = [word for word in case.keywords if word in joined]
        grounded = bool(matched_keywords)
        chunk_hits += grounded

        rows.append(
            {
                "question": case.question,
                "expected": case.expected_document,
                "rank": rank,
                "top_document": documents[0] if documents else None,
                "top_score": round(ranked[0].score, 4) if ranked else 0.0,
                "chunk_keywords": matched_keywords,
                "chunks": [
                    {
                        "document": result.document,
                        "heading": result.chunk.heading,
                        "score": round(result.score, 4),
                    }
                    for result in chunks
                ],
            }
        )

    total = len(cases)
    return {
        "total": total,
        "hit_at_1": hits_at_1,
        "hit_at_3": hits_at_3,
        "mrr": round(sum(reciprocal_ranks) / total, 4) if total else 0.0,
        "chunk_keyword_hits": chunk_hits,
        "hit_at_1_rate": round(hits_at_1 / total, 4) if total else 0.0,
        "hit_at_3_rate": round(hits_at_3 / total, 4) if total else 0.0,
        "chunk_hit_rate": round(chunk_hits / total, 4) if total else 0.0,
        "rows": rows,
    }


def print_report(result: dict, verbose: bool) -> None:
    print("EcoMind AI — retrieval evaluation")
    print("=" * 78)
    print(f"{'#':>2}  {'hit':<4}{'rank':<5}{'question':<52}{'expected':<13}")
    print("-" * 78)

    for index, row in enumerate(result["rows"], start=1):
        rank = row["rank"]
        mark = "OK" if rank == 1 else ("ok" if rank else "MISS")
        print(
            f"{index:>2}  {mark:<4}{str(rank or '-'):<5}"
            f"{row['question'][:50]:<52}{row['expected']:<13}"
        )
        if verbose:
            print(f"      top-1 document: {row['top_document']} "
                  f"(score {row['top_score']})")
            for chunk in row["chunks"]:
                print(f"      - {chunk['document']} [{chunk['heading']}] "
                      f"{chunk['score']}")
            print(f"      keywords found in top-3 chunks: "
                  f"{row['chunk_keywords'] or 'none'}")
            print()

    print("-" * 78)
    print(f"Questions evaluated : {result['total']}")
    print(f"Document hit@1      : {result['hit_at_1']}/{result['total']} "
          f"({result['hit_at_1_rate'] * 100:.1f}%)")
    print(f"Document hit@3      : {result['hit_at_3']}/{result['total']} "
          f"({result['hit_at_3_rate'] * 100:.1f}%)")
    print(f"MRR (documents)     : {result['mrr']:.3f}")
    print(f"Chunk keyword hit@3 : {result['chunk_keyword_hits']}/{result['total']} "
          f"({result['chunk_hit_rate'] * 100:.1f}%)")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verbose", "-v", action="store_true",
                        help="show the retrieved chunks for every question")
    parser.add_argument("--json", action="store_true",
                        help="print the full result as JSON instead of a table")
    parser.add_argument("--min-hit1", type=float, default=0.75,
                        help="minimum acceptable document hit@1 (default 0.75)")
    parser.add_argument("--min-hit3", type=float, default=0.90,
                        help="minimum acceptable document hit@3 (default 0.90)")
    args = parser.parse_args()

    knowledge_base = KnowledgeBase.from_directory(
        PROJECT_ROOT / "data" / "knowledge_base"
    )
    result = evaluate(knowledge_base, CASES)

    if args.json:
        print(json.dumps(result, indent=2))
    else:
        print(f"Knowledge base: {knowledge_base.summary()['documents']} documents, "
              f"{knowledge_base.chunk_count} chunks\n")
        print_report(result, args.verbose)

    passed = (
        result["hit_at_1_rate"] >= args.min_hit1
        and result["hit_at_3_rate"] >= args.min_hit3
    )
    if not args.json:
        print()
        print("RESULT:", "PASS" if passed else "FAIL",
              f"(thresholds hit@1>={args.min_hit1:.2f}, "
              f"hit@3>={args.min_hit3:.2f})")
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
