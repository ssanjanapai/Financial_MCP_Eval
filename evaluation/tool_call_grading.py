"""Deterministic grading of an agent's tool-call trace against a golden
dataset entry's expected_tool/expected_arguments. No LLM involved here --
this is exact/numeric-aware structural comparison, kept separate from the
LLM-as-judge grading of the final answer's quality (see judge.py)."""
from __future__ import annotations

from typing import Any

from finqa_mcp.executor import values_match


def _args_equal(expected: Any, actual: Any) -> bool:
    """True if two argument values are 'the same' for grading purposes.

    Exact equality first; falls back to values_match's numeric-aware/percent-
    aware comparison so e.g. expected "8.37%" matches an agent that passed
    0.0837, or expected 380 matches "380.0".
    """
    if expected == actual:
        return True
    try:
        return values_match(actual, expected, tolerance=0.02)
    except Exception:
        return False


def grade_tool_calls(
    actual_calls: list[dict[str, Any]],
    expected_tool: str,
    expected_arguments: dict[str, Any],
) -> dict[str, Any]:
    """Grade an agent's tool-call trace against one golden expectation.

    actual_calls: [{"tool": name, "arguments": {...}}, ...] in call order,
    as produced by agent_runner.run_agent.

    Only argument keys present in expected_arguments are checked (e.g. a
    free-text 'query' argument to search_questions is intentionally left
    unconstrained) -- extra arguments the agent passed are ignored.
    """
    matching_calls = [c for c in actual_calls if c["tool"] == expected_tool]
    tool_called = len(matching_calls) > 0
    first_call_is_expected = bool(actual_calls) and actual_calls[0]["tool"] == expected_tool

    # Best (fewest-mismatch) call among all calls to the expected tool, if any.
    args_match = False
    best_mismatches = list(expected_arguments.keys())
    for call in matching_calls:
        mismatches = [
            k
            for k, v in expected_arguments.items()
            if k not in call["arguments"] or not _args_equal(v, call["arguments"][k])
        ]
        if not mismatches:
            args_match = True
            best_mismatches = []
            break
        if len(mismatches) < len(best_mismatches):
            best_mismatches = mismatches
    if not expected_arguments and tool_called:
        args_match = True  # nothing was required beyond calling the right tool

    return {
        "tool_called": tool_called,
        "first_call_is_expected_tool": first_call_is_expected,
        "arguments_match": args_match,
        "argument_mismatches": best_mismatches if tool_called else list(expected_arguments.keys()),
        "n_tool_calls_total": len(actual_calls),
        "tools_called": [c["tool"] for c in actual_calls],
    }
