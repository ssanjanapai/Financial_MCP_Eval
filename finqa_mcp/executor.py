"""Interpreter for the FinQA reasoning-program DSL.

A FinQA "program" is a comma-separated sequence of operator calls, e.g.:

    divide(100, 100), divide(3.8, #0)

Rules learned from the dataset (see FinQA paper / czyssrs/FinQA repo):
  - Every operator takes exactly two arguments.
  - An argument is one of:
      * a literal number, e.g. "3.8", "-23158"
      * a back-reference to an earlier step's result, e.g. "#0"
      * a named constant, e.g. "const_100", "const_1000000", "const_m1"
        (the "m" prefix on the numeric part means negative: const_m1 == -1)
      * the literal "none" (only used as the second arg of table_* ops)
  - table_sum / table_max / table_min / table_average take a table ROW LABEL
    as the first argument and "none" as the second, and operate over every
    numeric cell in that row.
  - greater(a, b) evaluates to the string "yes" or "no".

Ground truth notes (verified empirically against train/dev/test):
  - qa["exe_ans"] is always the literal result of executing qa["program"].
  - qa["answer"] is a separate human-authored string and can be blank or
    (rarely) inconsistent with exe_ans -- prefer exe_ans as ground truth.
"""
from __future__ import annotations

import math
import re
from dataclasses import dataclass, field
from typing import Any

BINARY_OPS = {"add", "subtract", "multiply", "divide", "exp", "greater"}
TABLE_OPS = {"table_sum", "table_max", "table_min", "table_average"}
ALL_OPS = BINARY_OPS | TABLE_OPS

_STEP_RE = re.compile(r"\A([a-z_]+)\((.*)\)\Z")
_NUMBER_RE = re.compile(r"-?(?:\d+\.\d*|\.\d+|\d+)")
_REFERENCE_RE = re.compile(r"#\d+")
# A whole string that is just one number: optional sign and '$', optional
# thousands separators, optional exponent, optional '%'.
_NUMERIC_TEXT_RE = re.compile(
    r"([+-]?)\s*\$?\s*([+-]?)\s*"
    r"((?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d*)?|\.\d+)"
    r"(e[+-]?\d+)?\s*(%?)",
    re.IGNORECASE,
)


class ProgramError(ValueError):
    """Raised when a program string is malformed or fails to execute."""


@dataclass
class Step:
    op: str
    raw_args: list[str]
    resolved_args: list[Any] = field(default_factory=list)
    result: Any = None


@dataclass
class ExecutionResult:
    steps: list[Step]
    final_result: Any

    def as_dict(self) -> dict:
        return {
            "steps": [
                {
                    "op": s.op,
                    "raw_args": s.raw_args,
                    "resolved_args": s.resolved_args,
                    "result": s.result,
                }
                for s in self.steps
            ],
            "final_result": self.final_result,
        }


def _split_top_level(program: str) -> list[str]:
    """Split 'op(a, b), op(a, b)' into top-level 'op(a, b)' segments,
    respecting paren depth so args are never split on an inner comma."""
    segments = []
    depth = 0
    current: list[str] = []
    for ch in program:
        if ch == "(":
            depth += 1
            current.append(ch)
        elif ch == ")":
            depth -= 1
            if depth < 0:
                raise ProgramError(f"unbalanced ')' in program: {program!r}")
            current.append(ch)
            if depth == 0:
                segments.append("".join(current).strip())
                current = []
        elif ch == "," and depth == 0:
            continue  # separator between top-level steps
        else:
            current.append(ch)
    if depth != 0:
        raise ProgramError(f"unbalanced '(' in program: {program!r}")
    leftover = "".join(current).strip()
    if leftover:
        raise ProgramError(f"unexpected trailing content in program: {leftover!r}")
    return segments


def parse_program(program: str) -> list[tuple[str, list[str]]]:
    """Parse 'divide(100, 100), divide(3.8, #0)' into
    [("divide", ["100", "100"]), ("divide", ["3.8", "#0"])].

    Raises ProgramError on anything that isn't a flat, comma-separated chain
    of two-argument op(arg1, arg2) calls -- notably, nested calls like
    'divide(3.8, divide(100, 100))' are not valid FinQA-DSL syntax (use
    '#i' back-references instead: 'divide(100, 100), divide(3.8, #0)').
    """
    program = program.strip()
    if not program:
        raise ProgramError("empty program")
    steps = []
    for segment in _split_top_level(program):
        m = _STEP_RE.match(segment)
        if not m:
            raise ProgramError(f"could not parse step: {segment!r}")
        op, args_str = m.group(1), m.group(2)
        if op not in ALL_OPS:
            raise ProgramError(f"unknown operator '{op}'")
        if "(" in args_str or ")" in args_str:
            raise ProgramError(
                f"nested function calls are not supported in FinQA programs: {segment!r}; "
                f"use '#i' to reference an earlier step's result instead"
            )
        args = [a.strip() for a in args_str.split(",")]
        if len(args) != 2:
            raise ProgramError(f"operator '{op}' expects 2 args, got {args} in {segment!r}")
        steps.append((op, args))
    if not steps:
        raise ProgramError(f"could not parse any steps from program: {program!r}")
    return steps


def parse_cell_number(cell: str) -> float | None:
    """Extract a float from a table cell like '$ -23158 ( 23158 )' or '22% ( 22 % )'.

    A '%' anywhere in the cell means the value is a fraction (FinQA's convention
    throughout both table cells and program literals: "23.6%" -> 0.236), so the
    parsed number is divided by 100 in that case.

    Returns None if no number could be found (e.g. the cell is a text label).
    """
    if cell is None:
        return None
    cleaned = str(cell).replace(",", "")
    m = _NUMBER_RE.search(cleaned)
    if not m:
        return None
    try:
        value = float(m.group())
    except ValueError:
        return None
    if "%" in cleaned:
        value /= 100.0
    return value


def parse_numeric_text(value: Any) -> float | None:
    """Convert a value that is entirely one number to a float, else None.

    Accepts real numbers and strings like '3.8', '$3.8', '-$1,234', '2e-05'
    and '8.37%' (-> 0.0837). Unlike parse_cell_number, surrounding text is
    rejected ('3.8 million' -> None) so that prose is never half-parsed.
    """
    if isinstance(value, (int, float)):
        try:
            number = float(value)
        except OverflowError:
            return None
    else:
        m = _NUMERIC_TEXT_RE.fullmatch(str(value).strip())
        if not m:
            return None
        sign_before, sign_after, digits, exponent, percent = m.groups()
        if sign_before and sign_after:
            return None
        number = float(digits.replace(",", "") + (exponent or ""))
        if "-" in (sign_before, sign_after):
            number = -number
        if percent:
            number /= 100.0
    return number if math.isfinite(number) else None


def _resolve_const(token: str) -> float:
    body = token[len("const_"):]
    negative = body.startswith("m")
    if negative:
        body = body[1:]
    try:
        value = float(body)
    except ValueError as e:
        raise ProgramError(f"cannot parse constant '{token}'") from e
    return -value if negative else value


def _find_table_row(table: list[list[str]], label: str) -> list[str] | None:
    label_norm = label.strip().lower()
    # exact match first
    for row in table[1:]:
        if row and row[0].strip().lower() == label_norm:
            return row
    # fallback: substring match either direction
    for row in table[1:]:
        if not row:
            continue
        row_label = row[0].strip().lower()
        if label_norm in row_label or row_label in label_norm:
            return row
    return None


def _resolve_binary_arg(token: str, results: list[Any]) -> float:
    if token.startswith("#"):
        if not _REFERENCE_RE.fullmatch(token):
            raise ProgramError(f"invalid step reference {token!r}; expected '#0', '#1', ...")
        idx = int(token[1:])
        if idx >= len(results):
            raise ProgramError(f"reference '{token}' out of range (have {len(results)} prior results)")
        val = results[idx]
        if isinstance(val, str):
            raise ProgramError(f"reference '{token}' points to non-numeric result {val!r}")
        return val
    if token.startswith("const_"):
        return _resolve_const(token)
    num = parse_numeric_text(token)
    if num is None:
        num = parse_cell_number(token)
    if num is None:
        raise ProgramError(f"cannot resolve argument {token!r} to a number")
    return num


def execute(program: str, table: list[list[str]] | None = None) -> ExecutionResult:
    """Execute a FinQA program string, returning every intermediate step."""
    parsed = parse_program(program)
    results: list[Any] = []
    steps: list[Step] = []

    for op, raw_args in parsed:
        step = Step(op=op, raw_args=raw_args)

        if op in TABLE_OPS:
            if table is None:
                raise ProgramError(f"operator '{op}' needs a table but none was provided")
            row_label = raw_args[0]
            row = _find_table_row(table, row_label)
            if row is None:
                raise ProgramError(f"no table row matching label '{row_label}'")
            values = [v for v in (parse_cell_number(c) for c in row[1:]) if v is not None]
            if not values:
                raise ProgramError(f"table row '{row_label}' has no numeric cells")
            step.resolved_args = [row_label, values]
            if op == "table_sum":
                step.result = sum(values)
            elif op == "table_max":
                step.result = max(values)
            elif op == "table_min":
                step.result = min(values)
            elif op == "table_average":
                step.result = sum(values) / len(values)

        else:  # binary op
            a = _resolve_binary_arg(raw_args[0], results)
            b = _resolve_binary_arg(raw_args[1], results)
            step.resolved_args = [a, b]
            if op == "add":
                step.result = a + b
            elif op == "subtract":
                step.result = a - b
            elif op == "multiply":
                step.result = a * b
            elif op == "divide":
                if b == 0:
                    raise ProgramError("division by zero")
                step.result = a / b
            elif op == "exp":
                try:
                    step.result = a ** b
                except (OverflowError, ZeroDivisionError) as e:
                    raise ProgramError(f"cannot compute exp({a}, {b}): {e}") from e
            elif op == "greater":
                step.result = "yes" if a > b else "no"

        # e.g. a negative base with a fractional exponent gives a complex number
        if not isinstance(step.result, str) and (
            isinstance(step.result, complex) or not math.isfinite(step.result)
        ):
            raise ProgramError(f"operator '{op}' did not produce a finite real number")

        results.append(step.result)
        steps.append(step)

    return ExecutionResult(steps=steps, final_result=steps[-1].result)


def values_match(predicted: Any, gold: Any, tolerance: float = 0.01) -> bool:
    """Compare a predicted value to gold, numeric-aware with a relative tolerance.

    - "yes"/"no" (and other strings) are compared case-insensitively as text.
    - Numbers (or numeric strings, including '$3.8' and '1,234') are compared with relative tolerance,
      falling back to absolute tolerance near zero.
    """
    if predicted is None or gold is None:
        return predicted == gold

    gold_num = parse_numeric_text(gold)
    pred_num = parse_numeric_text(predicted)
    if gold_num is not None and pred_num is not None:
        if gold_num == 0:
            return abs(pred_num) <= tolerance
        return abs(pred_num - gold_num) <= tolerance * max(abs(gold_num), abs(pred_num))

    # Either side isn't numeric ("yes"/"no" answers, free text).
    return str(predicted).strip().lower() == str(gold).strip().lower()
