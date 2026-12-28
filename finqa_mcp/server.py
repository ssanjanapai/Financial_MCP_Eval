"""MCP server exposing tools to browse, search, and reason over the FinQA
dataset (financial-report QA with numeric-reasoning programs).

Run directly for local stdio use (e.g. from a Claude Desktop / Claude Code
MCP config):

    python -m finqa_mcp.server

See README.md in the project root for the full tool list and example config.
"""
from __future__ import annotations

from mcp.server.mcpserver import MCPServer

from finqa_mcp.data import FinQADataset, RecordNotFound
from finqa_mcp.executor import ProgramError, execute, values_match
from finqa_mcp.metrics import program_match

mcp = MCPServer(
    name="finqa",
    title="FinQA Dataset Tools",
    instructions=(
        "Tools for exploring the FinQA dataset: financial-report excerpts "
        "(narrative text + a table) paired with questions that require "
        "numeric reasoning. Use search_questions/list_filings/sample_questions "
        "to find examples, get_record/get_table/get_context/get_evidence to "
        "read one closely, execute_program to run FinQA-DSL arithmetic "
        "programs (op(a,b) chains referencing #i and table rows), and "
        "verify_answer/verify_program to grade a candidate answer against "
        "gold. list_operators documents the DSL syntax."
    ),
)

_ds = FinQADataset()


def _split_hint(split: str | None) -> str:
    return split if split else "any loaded split"


def _record_or_error(record_id: str, split: str | None) -> dict:
    try:
        found_split, record = _ds.get(record_id, split)
    except RecordNotFound as e:
        raise ValueError(
            f"No record found for id={record_id!r} in {_split_hint(split)}. "
            f"Use list_filings or search_questions to find valid ids."
        ) from e
    return found_split, record


@mcp.tool()
def list_splits() -> dict:
    """List which FinQA dataset splits are available on disk and how many
    records each has. private_test (if present) has no gold answers/programs
    -- it's a held-out leaderboard split."""
    _ds.ensure_loaded()
    out = {}
    for s in _ds.available_splits():
        ids = _ds.list_ids(s)
        has_gold = bool(ids) and bool((_ds.get(ids[0], s)[1].get("qa") or {}).get("program"))
        out[s] = {"n_records": len(ids), "has_gold_labels": has_gold}
    return out


@mcp.tool()
def list_filings(
    split: str = "train",
    limit: int = 20,
    offset: int = 0,
    company: str | None = None,
) -> dict:
    """Browse filings/questions in a split, paginated. Each FinQA record id
    looks like '<TICKER>/<year>/page_<n>.pdf-<qa_index>'; pass company to
    filter by ticker (case-insensitive prefix match on the filename)."""
    ids = _ds.list_ids(split)
    if company:
        company_lower = company.lower()
        ids = [i for i in ids if i.lower().startswith(company_lower + "/")]
    page = ids[offset: offset + limit]
    items = []
    for rid in page:
        _, record = _ds.get(rid, split)
        qa = record.get("qa", {}) or {}
        items.append(
            {
                "id": rid,
                "filename": record.get("filename"),
                "question": qa.get("question"),
            }
        )
    return {"split": split, "total_matching": len(ids), "offset": offset, "items": items}


@mcp.tool()
def get_record(
    record_id: str,
    split: str | None = None,
    include_retrieved: bool = False,
) -> dict:
    """Fetch the full FinQA record for record_id: narrative text (pre_text,
    post_text), the financial table, and the qa block (question, answer,
    gold program, evidence). Set include_retrieved=True to also include the
    bulky TF-IDF retrieval-baseline fields (table_retrieved*, text_retrieved*)."""
    found_split, record = _record_or_error(record_id, split)
    out = record if include_retrieved else _ds.strip_retrieval_fields(record)
    return {"split": found_split, **out}


@mcp.tool()
def get_table(record_id: str, split: str | None = None) -> dict:
    """Get just the financial table for a record, both the original
    (as printed in the filing) and cleaned (numbers normalized, usable
    directly by execute_program) forms."""
    found_split, record = _record_or_error(record_id, split)
    return {
        "split": found_split,
        "id": record_id,
        "table_original": record.get("table_ori"),
        "table_cleaned": record.get("table"),
    }


@mcp.tool()
def get_context(record_id: str, split: str | None = None) -> dict:
    """Get the narrative text surrounding the table (pre_text and post_text,
    as lists of sentences) for a record, without the table or qa fields."""
    found_split, record = _record_or_error(record_id, split)
    return {
        "split": found_split,
        "id": record_id,
        "pre_text": record.get("pre_text"),
        "post_text": record.get("post_text"),
    }


@mcp.tool()
def get_evidence(record_id: str, split: str | None = None) -> dict:
    """Get the gold evidence annotation for a question: which table rows
    and which sentences of pre_text/post_text were actually needed to derive
    the answer (ann_table_rows/ann_text_rows are index-based; gold_inds
    quotes the exact supporting lines)."""
    found_split, record = _record_or_error(record_id, split)
    qa = record.get("qa", {}) or {}
    return {
        "split": found_split,
        "id": record_id,
        "question": qa.get("question"),
        "ann_table_rows": qa.get("ann_table_rows"),
        "ann_text_rows": qa.get("ann_text_rows"),
        "gold_inds": qa.get("gold_inds"),
    }


@mcp.tool()
def search_questions(query: str, split: str = "train", top_k: int = 10) -> dict:
    """Keyword search over question text within a split (TF-IDF-style
    scoring over overlapping words). Good for finding examples about a
    topic, e.g. 'operating margin' or 'net cash from financing'."""
    results = _ds.search_questions(query, split, top_k)
    return {"split": split, "query": query, "results": results}


@mcp.tool()
def sample_questions(
    n: int = 5,
    split: str = "train",
    operator: str | None = None,
    seed: int | None = None,
) -> dict:
    """Randomly sample n questions from a split, optionally restricted to
    ones whose gold program uses a given operator (add, subtract, multiply,
    divide, exp, greater, table_sum, table_max, table_min, table_average).
    Useful for building a quick eval subset or spot-checking a category."""
    items = _ds.sample(split, n=n, operator=operator, seed=seed)
    return {"split": split, "operator_filter": operator, "items": items}


@mcp.tool()
def get_stats(split: str = "train", group_by: str = "operator") -> dict:
    """Aggregate statistics over a split. group_by one of: 'operator'
    (DSL operator usage counts), 'step_count' (reasoning-chain length
    distribution), 'company' (questions per ticker, top 20), 'answer_type'
    (numeric vs yes/no vs empty), 'table_size' (rows-per-table distribution)."""
    return _ds.stats(split, group_by)


@mcp.tool()
def list_operators() -> dict:
    """Reference documentation for the FinQA program DSL: every operator,
    its argument shape, and an example -- use this to construct a syntactically
    valid program for execute_program/verify_program."""
    return {
        "syntax": (
            "A program is a comma-separated chain of op(arg1, arg2) calls, "
            "executed left to right. arg1/arg2 can be a literal number "
            "('3.8', '-23158', '23.6%' [%% means /100]), a back-reference to "
            "an earlier step's result ('#0' = result of first step), or a "
            "named constant ('const_100', 'const_1000000', 'const_m1' = -1). "
            "The final step's result is the program's answer."
        ),
        "operators": {
            "add(a, b)": "a + b",
            "subtract(a, b)": "a - b",
            "multiply(a, b)": "a * b",
            "divide(a, b)": "a / b",
            "exp(a, b)": "a ** b",
            "greater(a, b)": "'yes' if a > b else 'no'",
            "table_sum(row_label, none)": "sum of all numeric cells in the table row named row_label",
            "table_max(row_label, none)": "max of numeric cells in that row",
            "table_min(row_label, none)": "min of numeric cells in that row",
            "table_average(row_label, none)": "mean of numeric cells in that row",
        },
        "example": "divide(100, 100), divide(3.8, #0)  ->  resolves 3.8 / (100/100) = 3.8",
    }


@mcp.tool()
def execute_program(
    program: str,
    record_id: str | None = None,
    split: str | None = None,
    table: list[list[str]] | None = None,
) -> dict:
    """Execute a FinQA-DSL program (see list_operators for syntax) and return
    every intermediate step plus the final result. Provide either record_id
    (to pull that record's table, for table_sum/max/min/average row lookups)
    or an explicit table (list of rows, first row = header, first cell of
    each row = row label) if the program doesn't need one or you're testing
    a hypothetical table."""
    resolved_table = table
    if resolved_table is None and record_id is not None:
        _, record = _record_or_error(record_id, split)
        resolved_table = record.get("table")
    try:
        result = execute(program, resolved_table)
    except ProgramError as e:
        return {"program": program, "error": str(e)}
    return {"program": program, **result.as_dict()}


@mcp.tool()
def verify_answer(
    record_id: str,
    predicted_answer: str,
    split: str | None = None,
    tolerance: float = 0.015,
) -> dict:
    """Check a candidate final answer against gold for one question.
    Compares against qa['exe_ans'] (the authoritative executed gold value --
    qa['answer'] is a separate free-text annotation that is occasionally
    blank or slightly inconsistent) using a relative numeric tolerance, or
    exact case-insensitive text match for non-numeric answers like yes/no.
    match is null when the record has no gold label (private_test)."""
    found_split, record = _record_or_error(record_id, split)
    qa = record.get("qa", {}) or {}
    gold = qa.get("exe_ans", qa.get("answer"))
    # None (not False) when there is no gold label to compare with, e.g. private_test
    match = values_match(predicted_answer, gold, tolerance=tolerance) if gold is not None else None
    return {
        "split": found_split,
        "id": record_id,
        "question": qa.get("question"),
        "predicted_answer": predicted_answer,
        "gold_answer": gold,
        "gold_answer_raw": qa.get("answer"),
        "match": match,
        "tolerance": tolerance,
    }


@mcp.tool()
def verify_program(
    record_id: str,
    predicted_program: str,
    split: str | None = None,
    tolerance: float = 0.015,
) -> dict:
    """Execute a candidate program against a record's table and check both
    (a) execution accuracy -- does it compute the same final value as gold
    exe_ans -- and (b) program accuracy -- does the operator sequence match
    the gold program structurally (argument order-insensitive for
    commutative ops: add/multiply). Returns both the candidate's execution
    result and the gold program for comparison. The match fields are null
    when the record has no gold label (private_test)."""
    found_split, record = _record_or_error(record_id, split)
    qa = record.get("qa", {}) or {}
    gold_program = qa.get("program", "")
    gold_exe_ans = qa.get("exe_ans")

    try:
        pred_result = execute(predicted_program, record.get("table"))
        pred_error = None
        pred_final = pred_result.final_result
    except ProgramError as e:
        pred_result = None
        pred_error = str(e)
        pred_final = None

    # None (not False) when there is no gold label to compare with, e.g. private_test
    execution_match = None
    if gold_exe_ans is not None:
        execution_match = pred_error is None and values_match(
            pred_final, gold_exe_ans, tolerance=tolerance
        )
    prog_match = program_match(predicted_program, gold_program) if gold_program else None

    return {
        "split": found_split,
        "id": record_id,
        "question": qa.get("question"),
        "predicted_program": predicted_program,
        "predicted_result": pred_final,
        "predicted_error": pred_error,
        "gold_program": gold_program,
        "gold_exe_ans": gold_exe_ans,
        "execution_match": execution_match,
        "program_match": prog_match,
    }


def main() -> None:
    mcp.run(transport="stdio")


if __name__ == "__main__":
    main()
