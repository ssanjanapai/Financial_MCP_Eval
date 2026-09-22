#!/usr/bin/env python3
"""Golden-dataset agent evaluation harness.

For each entry in golden_dataset.json:
  1. Runs the question through a live OpenAI <-> finqa-MCP tool-use loop
     (agent_runner.run_agent) to get the actual tool-call trace, the tool
     outputs (evidence), and the final answer.
  2. Grades the tool-call trace structurally against expected_tool /
     expected_arguments (tool_call_grading.grade_tool_calls) -- no LLM
     involved in this step, it's exact/numeric-aware comparison.
  3. Grades the final answer with an LLM judge on three axes -- correctness
     (matches reference_answer/judge_criteria), groundedness (is every claim
     actually supported by the tool outputs it retrieved), and relevance
     (does it address what was asked) -- see judge.judge_answer.

Requires OPENAI_API_KEY (read automatically by the OpenAI SDK from the
environment). Each run makes real, billed API calls: one live agent
conversation (possibly several tool-use turns) plus one judge call per
golden example.

Usage:
    python evaluation/run_golden_eval.py
    python evaluation/run_golden_eval.py --golden evaluation/golden_dataset.json --out golden_report.json
    python evaluation/run_golden_eval.py --agent-model gpt-4o-mini --limit 5
"""
from __future__ import annotations

import argparse
import asyncio
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from openai import OpenAI

from evaluation.agent_runner import DEFAULT_AGENT_MODEL, run_agent
from evaluation.judge import AXES, DEFAULT_JUDGE_MODEL, judge_answer
from evaluation.tool_call_grading import grade_tool_calls

DEFAULT_GOLDEN_PATH = Path(__file__).resolve().parent / "golden_dataset.json"


async def evaluate_one(entry: dict, agent_model: str, judge_client: OpenAI, judge_model: str) -> dict:
    try:
        agent_result = await run_agent(entry["question"], model=agent_model)
    except Exception as e:
        return {
            "id": entry["id"],
            "question": entry["question"],
            "error": f"agent run failed: {e}",
            "tool_grade": None,
            "judge_grade": None,
            "overall_pass": False,
        }

    tool_grade = grade_tool_calls(
        agent_result["tool_calls"], entry["expected_tool"], entry["expected_arguments"]
    )

    judge_grade = None
    judge_error = None
    if entry.get("reference_answer") or entry.get("judge_criteria"):
        try:
            judge_grade = judge_answer(
                entry["question"],
                agent_result["final_answer"],
                reference_answer=entry.get("reference_answer"),
                criteria=entry.get("judge_criteria"),
                tool_results=agent_result.get("tool_results"),
                model=judge_model,
                client=judge_client,
            )
        except Exception as e:
            judge_error = f"judge failed: {e}"

    tool_pass = tool_grade["tool_called"] and tool_grade["arguments_match"]
    judge_pass = judge_grade["verdict"] == "PASS" if judge_grade else True
    overall_pass = tool_pass and judge_pass

    return {
        "id": entry["id"],
        "question": entry["question"],
        "expected_tool": entry["expected_tool"],
        "expected_arguments": entry["expected_arguments"],
        "actual_tool_calls": agent_result["tool_calls"],
        "actual_tool_results": agent_result.get("tool_results"),
        "final_answer": agent_result["final_answer"],
        "tool_grade": tool_grade,
        "judge_grade": judge_grade,
        "judge_error": judge_error,
        "overall_pass": overall_pass,
    }


async def run(golden: list[dict], agent_model: str, judge_model: str) -> list[dict]:
    judge_client = OpenAI()
    results = []
    for i, entry in enumerate(golden, 1):
        print(f"[{i}/{len(golden)}] {entry['id']}: {entry['question'][:70]}...", file=sys.stderr)
        results.append(await evaluate_one(entry, agent_model, judge_client, judge_model))
    return results


def print_summary(results: list[dict]) -> None:
    n = len(results)
    n_tool_called = sum(1 for r in results if r.get("tool_grade") and r["tool_grade"]["tool_called"])
    n_first_call = sum(1 for r in results if r.get("tool_grade") and r["tool_grade"]["first_call_is_expected_tool"])
    n_args_match = sum(1 for r in results if r.get("tool_grade") and r["tool_grade"]["arguments_match"])
    judged = [r for r in results if r.get("judge_grade")]
    n_overall_pass = sum(1 for r in results if r["overall_pass"])
    n_errors = sum(1 for r in results if r.get("error"))

    print(f"\nGolden dataset: {n} questions")
    print(f"  Errors (agent run failed):        {n_errors}")
    print(f"  Correct tool called (any turn):   {n_tool_called}/{n} ({n_tool_called/n:.0%})")
    print(f"  Correct tool on FIRST call:       {n_first_call}/{n} ({n_first_call/n:.0%})")
    print(f"  Correct tool + arguments match:   {n_args_match}/{n} ({n_args_match/n:.0%})")
    if judged:
        for axis in AXES:
            n_axis_pass = sum(1 for r in judged if r["judge_grade"][axis] == "PASS")
            print(f"  {axis.capitalize():<18} (LLM judge PASS): {n_axis_pass}/{len(judged)} ({n_axis_pass/len(judged):.0%})")
    print(f"  Overall pass (tool+args+all axes): {n_overall_pass}/{n} ({n_overall_pass/n:.0%})")

    print("\nPer-example:")
    for r in results:
        if r.get("error"):
            print(f"  [ERROR] {r['id']}: {r['error']}")
            continue
        tg = r["tool_grade"]
        jg = r["judge_grade"]
        status = "PASS" if r["overall_pass"] else "FAIL"
        tool_note = "ok" if tg["tool_called"] and tg["arguments_match"] else f"tool={tg['tools_called']} mismatches={tg['argument_mismatches']}"
        if jg:
            axis_note = " ".join(f"{axis[:5]}={jg[axis]}" for axis in AXES)
        else:
            axis_note = "n/a"
        print(f"  [{status}] {r['id']}: tool_call={tool_note} | {axis_note}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--golden", default=DEFAULT_GOLDEN_PATH, type=Path)
    parser.add_argument("--agent-model", default=DEFAULT_AGENT_MODEL)
    parser.add_argument("--judge-model", default=DEFAULT_JUDGE_MODEL)
    parser.add_argument("--limit", type=int, default=None, help="Only run the first N golden examples")
    parser.add_argument("--out", type=Path, default=None, help="Write the full JSON report here")
    args = parser.parse_args()

    with open(args.golden) as f:
        golden = json.load(f)
    if args.limit:
        golden = golden[: args.limit]

    results = asyncio.run(run(golden, args.agent_model, args.judge_model))
    print_summary(results)

    if args.out:
        with open(args.out, "w") as f:
            json.dump(results, f, indent=2)
        print(f"\nFull report written to {args.out}")


if __name__ == "__main__":
    main()
