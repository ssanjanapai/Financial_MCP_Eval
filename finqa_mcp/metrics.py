"""Scoring utilities shared by the MCP server's verify_* tools and the
standalone evaluation harness in evaluation/run_eval.py."""
from __future__ import annotations

import re

from finqa_mcp.executor import ProgramError, parse_program

COMMUTATIVE_OPS = {"add", "multiply"}
_NUMERIC_ARG_RE = re.compile(r"-?(?:\d+\.\d*|\.\d+|\d+)%?")


def _normalize_arg(arg: str) -> str:
    arg = arg.strip()
    if arg.startswith("#") or arg.startswith("const_") or arg.lower() == "none":
        return arg.lower()
    if _NUMERIC_ARG_RE.fullmatch(arg):
        is_pct = arg.endswith("%")
        num = float(arg[:-1] if is_pct else arg)
        if is_pct:
            num /= 100.0
        return f"{num:.6g}"
    return arg.lower()


def canonical_steps(program: str) -> list[tuple[str, tuple[str, ...]]] | None:
    """Parse + normalize a program into a comparable form, or None if it
    doesn't parse. Numeric literals are normalized (so '3.80' == '3.8' and
    '23%' == '0.23'); commutative ops (add/multiply) have their two
    arguments sorted so argument order doesn't matter."""
    try:
        steps = parse_program(program)
    except ProgramError:
        return None
    canon = []
    for op, args in steps:
        norm_args = [_normalize_arg(a) for a in args]
        if op in COMMUTATIVE_OPS:
            norm_args = sorted(norm_args)
        canon.append((op, tuple(norm_args)))
    return canon


def program_match(predicted_program: str, gold_program: str) -> bool:
    """Structural equivalence check between two FinQA programs: same
    operator sequence, same arguments (normalized for numeric formatting,
    order-insensitive for commutative ops).

    This approximates the FinQA paper's "program accuracy" metric. It is
    NOT full semantic equivalence -- e.g. an algebraically equivalent but
    differently-ordered derivation using subtract/divide in a different
    sequence than gold will not match even though execution_match might
    still agree. Use execution accuracy as the primary correctness signal
    and program accuracy as a secondary "reasoned the way gold did" signal.
    """
    if not predicted_program or not gold_program:
        return False
    pred_canon = canonical_steps(predicted_program)
    gold_canon = canonical_steps(gold_program)
    if pred_canon is None or gold_canon is None:
        return False
    return pred_canon == gold_canon
