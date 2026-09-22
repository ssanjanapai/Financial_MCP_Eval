#!/usr/bin/env python3
"""CLI evaluation harness for FinQA predictions.

Usage:
    python evaluation/run_eval.py --predictions preds.json --split dev
    python evaluation/run_eval.py --predictions preds.json --split test --out report.json

Predictions file format -- a JSON list of objects:
    [
      {"id": "ADI/2009/page_49.pdf-1", "predicted_answer": "3.8"},
      {"id": "PKG/2004/page_23.pdf-4", "predicted_program": "divide(145.3, 1735.9)"},
      ...
    ]

Give predicted_program when you have one (it's scored for both execution
accuracy and program accuracy); predicted_answer alone still gets scored for
execution accuracy. Ids not present in the file count as missing/incorrect,
matching how the FinQA leaderboard scores unanswered questions.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from evaluation.metrics import evaluate_predictions
from finqa_mcp.data import FinQADataset


def load_predictions(path: Path) -> dict[str, dict]:
    with open(path) as f:
        raw = json.load(f)
    if isinstance(raw, dict):
        # also accept {"id": {...}} form directly
        return raw
    by_id = {}
    for item in raw:
        if "id" not in item:
            raise ValueError(f"prediction entry missing 'id': {item!r}")
        by_id[item["id"]] = item
    return by_id


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--predictions", required=True, type=Path, help="Path to predictions JSON")
    parser.add_argument("--split", default="dev", choices=["train", "dev", "test"], help="Split to evaluate against (private_test has no gold labels)")
    parser.add_argument("--dataset-dir", default=None, type=Path, help="Override dataset directory (default: <repo>/dataset)")
    parser.add_argument("--tolerance", default=0.015, type=float, help="Relative numeric tolerance for a match (default 0.015 = 1.5%%)")
    parser.add_argument("--max-failures", default=50, type=int, help="Max failure examples to include in the report")
    parser.add_argument("--out", default=None, type=Path, help="Write the full JSON report here")
    args = parser.parse_args()

    dataset = FinQADataset(args.dataset_dir) if args.dataset_dir else FinQADataset()
    predictions = load_predictions(args.predictions)

    report = evaluate_predictions(
        dataset,
        args.split,
        predictions,
        tolerance=args.tolerance,
        max_failures=args.max_failures,
    )
    report.print_summary()

    if args.out:
        with open(args.out, "w") as f:
            json.dump(report.as_dict(), f, indent=2)
        print(f"\nFull report written to {args.out}")


if __name__ == "__main__":
    main()
