import pytest

from finqa_mcp.metrics import program_match


@pytest.mark.parametrize(
    "predicted, gold, expected",
    [
        ("add(1, 2)", "add(2, 1)", True),
        ("multiply(3.80, 2)", "multiply(2, 3.8)", True),
        ("add(23%, 1)", "add(0.23, 1)", True),
        ("subtract(1, 2)", "subtract(2, 1)", False),
        ("divide(3.8, 1)", "divide(100, 100), divide(3.8, #0)", False),
        ("not a program", "add(1, 2)", False),
        ("", "add(1, 2)", False),
    ],
)
def test_program_match(predicted, gold, expected):
    assert program_match(predicted, gold) is expected
