"""Checks that use the real dataset files in dataset/."""
import asyncio
import json
from pathlib import Path

import pytest

from evaluation.metrics import evaluate_predictions
from finqa_mcp import server

RECORD = "ADI/2009/page_49.pdf-1"
GOLDEN = Path(__file__).resolve().parent.parent / "evaluation" / "golden_dataset.json"


def test_golden_dataset_covers_every_registered_tool():
    tools = {t.name for t in asyncio.run(server.mcp.list_tools())}
    golden = json.loads(GOLDEN.read_text())
    assert len(tools) == 13
    assert {entry["expected_tool"] for entry in golden} == tools


def test_verify_answer():
    assert server.verify_answer(RECORD, "$3.8")["match"] is True
    assert server.verify_answer(RECORD, "999")["match"] is False


def test_verify_program_separates_execution_from_structure():
    result = server.verify_program(RECORD, "divide(3.8, 1)")
    assert result["execution_match"] is True
    assert result["program_match"] is False


def test_unlabelled_split_gives_no_verdict():
    rid = server.list_filings("private_test", limit=1)["items"][0]["id"]
    assert server.verify_answer(rid, "5", "private_test")["match"] is None
    result = server.verify_program(rid, "add(1, 2)", "private_test")
    assert result["execution_match"] is None
    assert result["program_match"] is None


def test_unknown_record_has_a_helpful_error():
    with pytest.raises(ValueError, match="No record found"):
        server.get_table("NOPE/2000/page_1.pdf-1")


def test_execute_program_returns_errors_to_the_agent():
    assert "error" in server.execute_program("divide(1, #x)")


def test_search_finds_relevant_questions():
    results = server.search_questions("operating margin", top_k=3)["results"]
    assert len(results) == 3
    assert all("margin" in r["question"].lower() for r in results)


@pytest.mark.parametrize("split, n_wrong", [("train", 7), ("dev", 2), ("test", 2)])
def test_gold_programs_reproduce_gold_answers(split, n_wrong):
    """The few mismatches come from the dataset; see the README."""
    predictions = {
        r["id"]: {"predicted_program": r["qa"]["program"]} for r in server._ds.iter_records(split)
    }
    report = evaluate_predictions(server._ds, split, predictions)
    assert report.n_gold - report.n_execution_correct == n_wrong
    assert report.program_accuracy == 1.0
