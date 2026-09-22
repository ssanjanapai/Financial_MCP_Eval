#!/usr/bin/env python3
"""Generate a predictions file straight from gold labels, for sanity-testing
the eval harness itself (run_eval.py should then report ~100% accuracy --
the ~0.15% shortfall documented in the README is known dataset annotation
noise, not a harness bug).

Usage:
    python evaluation/make_gold_predictions.py --split dev --out gold_preds.json
    python evaluation/run_eval.py --predictions gold_preds.json --split dev
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from finqa_mcp.data import FinQADataset


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--split", default="dev", choices=["train", "dev", "test"])
    parser.add_argument("--dataset-dir", default=None, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()

    dataset = FinQADataset(args.dataset_dir) if args.dataset_dir else FinQADataset()
    predictions = []
    for record in dataset.iter_records(args.split):
        qa = record.get("qa") or {}
        predictions.append(
            {
                "id": record["id"],
                "predicted_answer": qa.get("exe_ans"),
                "predicted_program": qa.get("program"),
            }
        )

    with open(args.out, "w") as f:
        json.dump(predictions, f, indent=2)
    print(f"Wrote {len(predictions)} gold-copy predictions to {args.out}")


if __name__ == "__main__":
    main()
