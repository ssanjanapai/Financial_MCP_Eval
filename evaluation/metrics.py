"""Aggregate scoring over a full predictions file, built on top of
finqa_mcp.executor / finqa_mcp.metrics (the same code the MCP server's
verify_answer/verify_program tools use, so eval numbers here always agree
with what those tools would report for a single example)."""
from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
from typing import Any

from finqa_mcp.data import FinQADataset, program_ops
from finqa_mcp.executor import ProgramError, execute, values_match
from finqa_mcp.metrics import program_match


@dataclass
class EvalReport:
    split: str
    n_gold: int
    n_predicted: int
    n_missing: int
    execution_accuracy: float
    program_accuracy: float | None
    n_execution_correct: int
    n_program_correct: int
    n_program_evaluated: int
    accuracy_by_operator: dict[str, dict[str, float]]
    accuracy_by_step_count: dict[int, dict[str, float]]
    failures: list[dict[str, Any]]

    def as_dict(self) -> dict:
        return {
            "split": self.split,
            "n_gold": self.n_gold,
            "n_predicted": self.n_predicted,
            "n_missing_predictions": self.n_missing,
            "execution_accuracy": round(self.execution_accuracy, 4),
            "program_accuracy": round(self.program_accuracy, 4) if self.program_accuracy is not None else None,
            "n_execution_correct": self.n_execution_correct,
            "n_program_correct": self.n_program_correct,
            "n_program_evaluated": self.n_program_evaluated,
            "accuracy_by_operator": self.accuracy_by_operator,
            "accuracy_by_step_count": self.accuracy_by_step_count,
            "failures": self.failures,
        }

    def print_summary(self) -> None:
        print(f"Split: {self.split}")
        print(f"  Gold examples:        {self.n_gold}")
        print(f"  Predictions provided: {self.n_predicted} ({self.n_missing} missing)")
        print(f"  Execution accuracy:   {self.execution_accuracy:.2%}  "
              f"({self.n_execution_correct}/{self.n_predicted})")
        if self.program_accuracy is not None:
            print(f"  Program accuracy:     {self.program_accuracy:.2%}  "
                  f"({self.n_program_correct}/{self.n_program_evaluated})")
        else:
            print("  Program accuracy:     n/a (no predicted_program values given)")
        print()
        print("  Execution accuracy by operator (questions whose gold program uses that op):")
        for op, d in sorted(self.accuracy_by_operator.items(), key=lambda kv: -kv[1]["n"]):
            print(f"    {op:16s} {d['accuracy']:.2%}  ({d['correct']}/{d['n']})")
        print()
        print("  Execution accuracy by reasoning-chain length:")
        for steps, d in sorted(self.accuracy_by_step_count.items()):
            print(f"    {steps} step(s): {d['accuracy']:.2%}  ({d['correct']}/{d['n']})")


def evaluate_predictions(
    dataset: FinQADataset,
    split: str,
    predictions: dict[str, dict],
    tolerance: float = 0.015,
    max_failures: int = 50,
) -> EvalReport:
    """Score `predictions` (id -> {"predicted_answer": ..., "predicted_program": ...})
    against the gold labels for `split`.

    For each gold example:
      - If predicted_program is given, it is executed against that record's
        table and the result is compared to gold exe_ans (execution
        accuracy), and the program's structure is compared to gold's
        (program accuracy).
      - Else if only predicted_answer is given, it is compared directly to
        gold exe_ans (execution accuracy only; program accuracy is skipped
        for that example).
      - Examples with no prediction at all count as wrong for execution
        accuracy (consistent with standard leaderboard scoring) and are
        reported separately as "missing".
    """
    dataset._load_split(split)
    gold_ids = dataset.list_ids(split)

    n_gold = len(gold_ids)
    n_predicted = 0
    n_missing = 0
    n_execution_correct = 0
    n_program_correct = 0
    n_program_evaluated = 0

    op_stats: dict[str, Counter] = {}
    step_stats: dict[int, Counter] = {}
    failures: list[dict[str, Any]] = []

    for rid in gold_ids:
        _, record = dataset.get(rid, split)
        qa = record.get("qa") or {}
        gold_exe_ans = qa.get("exe_ans")
        gold_program = qa.get("program", "")
        ops = program_ops(qa)
        n_steps = len(ops)

        pred = predictions.get(rid)
        if pred is None:
            n_missing += 1
            correct = False
            pred_answer = None
            pred_program = None
            pred_error = "no prediction provided"
        else:
            n_predicted += 1
            pred_answer = pred.get("predicted_answer")
            pred_program = pred.get("predicted_program")
            pred_error = None

            if pred_program:
                try:
                    result = execute(pred_program, record.get("table"))
                    correct = values_match(result.final_result, gold_exe_ans, tolerance=tolerance)
                except ProgramError as e:
                    correct = False
                    pred_error = str(e)

                n_program_evaluated += 1
                if program_match(pred_program, gold_program):
                    n_program_correct += 1
            elif pred_answer is not None:
                correct = values_match(pred_answer, gold_exe_ans, tolerance=tolerance)
            else:
                correct = False
                pred_error = "prediction had neither predicted_answer nor predicted_program"

        if correct:
            n_execution_correct += 1

        for op in ops or ["(no gold program)"]:
            c = op_stats.setdefault(op, Counter())
            c["n"] += 1
            c["correct"] += int(correct)

        c = step_stats.setdefault(n_steps, Counter())
        c["n"] += 1
        c["correct"] += int(correct)

        if not correct and len(failures) < max_failures:
            failures.append(
                {
                    "id": rid,
                    "question": qa.get("question"),
                    "gold_exe_ans": gold_exe_ans,
                    "gold_program": gold_program,
                    "predicted_answer": pred_answer,
                    "predicted_program": pred_program,
                    "error": pred_error,
                }
            )

    accuracy_by_operator = {
        op: {"n": c["n"], "correct": c["correct"], "accuracy": c["correct"] / c["n"]}
        for op, c in op_stats.items()
    }
    accuracy_by_step_count = {
        steps: {"n": c["n"], "correct": c["correct"], "accuracy": c["correct"] / c["n"]}
        for steps, c in step_stats.items()
    }

    return EvalReport(
        split=split,
        n_gold=n_gold,
        n_predicted=n_predicted,
        n_missing=n_missing,
        execution_accuracy=n_execution_correct / n_gold if n_gold else 0.0,
        program_accuracy=(n_program_correct / n_program_evaluated) if n_program_evaluated else None,
        n_execution_correct=n_execution_correct,
        n_program_correct=n_program_correct,
        n_program_evaluated=n_program_evaluated,
        accuracy_by_operator=accuracy_by_operator,
        accuracy_by_step_count=accuracy_by_step_count,
        failures=failures,
    )
