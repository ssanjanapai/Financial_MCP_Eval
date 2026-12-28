import json

import pytest

from evaluation.metrics import evaluate_predictions
from evaluation.tool_call_grading import grade_tool_calls
from finqa_mcp.data import FinQADataset


def _record(rid, program, answer):
    return {
        "id": rid,
        "filename": rid.split("-")[0],
        "table": [["", "2015"], ["sales", "10"]],
        "qa": {"question": f"question {rid}", "program": program, "exe_ans": answer},
    }


@pytest.fixture
def dataset(tmp_path):
    records = [
        _record("A/2015/page_1.pdf-1", "add(1, 2)", 3.0),
        _record("A/2015/page_1.pdf-2", "divide(10, 4)", 2.5),
        _record("B/2015/page_2.pdf-1", "greater(2, 1)", "yes"),
        _record("B/2015/page_2.pdf-2", "table_sum(sales, none)", 10.0),
    ]
    (tmp_path / "dev.json").write_text(json.dumps(records))
    return FinQADataset(tmp_path)


def test_scoring_counts_missing_and_malformed_as_wrong(dataset):
    report = evaluate_predictions(
        dataset,
        "dev",
        {
            "A/2015/page_1.pdf-1": {"predicted_program": "add(2, 1)"},
            "A/2015/page_1.pdf-2": {"predicted_program": "divide(1, #x)"},
            "B/2015/page_2.pdf-1": {"predicted_answer": "Yes"},
        },
    )
    assert report.n_predicted == 3
    assert report.n_missing == 1
    assert report.n_execution_correct == 2
    assert report.execution_accuracy == 0.5
    assert report.program_accuracy == 0.5
    assert len(report.failures) == 2


def test_overflowing_program_does_not_stop_the_run(dataset):
    report = evaluate_predictions(
        dataset, "dev", {"A/2015/page_1.pdf-1": {"predicted_program": "exp(10, 1000)"}}
    )
    assert report.n_execution_correct == 0
    assert report.failures[0]["error"]


def test_summary_count_agrees_with_percentage(dataset, capsys):
    evaluate_predictions(
        dataset, "dev", {"A/2015/page_1.pdf-1": {"predicted_answer": "3"}}
    ).print_summary()
    assert "25.00%  (1/4)" in capsys.readouterr().out


def test_tool_grading_finds_expected_call_on_a_later_turn():
    grade = grade_tool_calls(
        [
            {"tool": "get_record", "arguments": {"record_id": "x"}},
            {"tool": "verify_answer", "arguments": {"predicted_answer": "0.0837"}},
        ],
        "verify_answer",
        {"predicted_answer": "8.37%"},
    )
    assert grade["tool_called"] and grade["arguments_match"]
    assert not grade["first_call_is_expected_tool"]


def test_tool_grading_reports_mismatched_and_missing_calls():
    wrong_args = grade_tool_calls(
        [{"tool": "get_stats", "arguments": {"split": "dev"}}], "get_stats", {"split": "train"}
    )
    assert wrong_args["tool_called"] and not wrong_args["arguments_match"]
    assert wrong_args["argument_mismatches"] == ["split"]

    not_called = grade_tool_calls([], "get_stats", {})
    assert not not_called["tool_called"] and not not_called["arguments_match"]
