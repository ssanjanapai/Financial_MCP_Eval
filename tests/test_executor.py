import pytest

from finqa_mcp.executor import ProgramError, execute, parse_program, values_match

TABLE = [
    ["", "2015", "2014"],
    ["net sales", "$ 1,200", "$ 800"],
    ["margin", "10%", "20%"],
    ["notes", "n/a", "-"],
]


@pytest.mark.parametrize(
    "program, expected",
    [
        ("add(1, 2)", 3),
        ("subtract(5, 7)", -2),
        ("multiply(4, 2.5)", 10),
        ("divide(100, 100), divide(3.8, #0)", 3.8),
        ("exp(2, 3)", 8),
        ("add(23.6%, 0)", 0.236),
        ("multiply(const_m1, const_100)", -100),
        ("multiply(2e-05, 100000)", 2),
        ("table_sum(net sales, none)", 2000),
        ("table_average(net sales, none)", 1000),
        ("table_max(margin, none)", 0.2),
        ("table_min(margin, none)", 0.1),
    ],
)
def test_execute(program, expected):
    assert execute(program, TABLE).final_result == pytest.approx(expected)


def test_greater_returns_yes_or_no():
    assert execute("greater(2, 1)").final_result == "yes"
    assert execute("greater(1, 2)").final_result == "no"


@pytest.mark.parametrize(
    "program",
    [
        "",
        "add(1, 2",
        "add(1)",
        "modulo(5, 2)",
        "divide(3.8, divide(100, 100))",
        "divide(1, 0)",
        "divide(1, #0)",
        "divide(1, #x)",
        "add(1, 2), divide(1, #-1)",
        "greater(2, 1), add(#0, 1)",
        "exp(10, 1000)",
        "exp(0, -1)",
        "exp(-8, 0.5)",
        "multiply(const_inf, 1)",
        "table_sum(missing row, none)",
        "table_sum(notes, none)",
    ],
)
def test_bad_programs_raise_program_error(program):
    with pytest.raises(ProgramError):
        execute(program, TABLE)


def test_table_operator_requires_a_table():
    with pytest.raises(ProgramError):
        execute("table_sum(net sales, none)")


def test_parse_program():
    assert parse_program("add(1, 2), divide(#0, 3)") == [
        ("add", ["1", "2"]),
        ("divide", ["#0", "3"]),
    ]


@pytest.mark.parametrize(
    "predicted, gold",
    [
        ("3.8", 3.8),
        ("$3.8", 3.8),
        ("-$1,234.50", -1234.5),
        ("$ -5", -5),
        ("1,234", 1234),
        ("1,234,567", 1234567),
        ("8.37%", 0.0837),
        ("0.00002", 2e-05),
        (2.001e-05, 2e-05),
        ("YES", "yes"),
        (0.001, 0),
    ],
)
def test_values_match(predicted, gold):
    assert values_match(predicted, gold)


@pytest.mark.parametrize(
    "predicted, gold",
    [
        ("999", 3.8),
        ("-3.8", 3.8),
        ("8.37", 0.0837),
        ("12,34", 1234),
        ("3.8 or 5", 3.8),
        ("yes", "no"),
        ("yes", 1),
        ("inf", 5),
        (float("inf"), 5),
        (float("nan"), 5),
        (None, 5),
        ("", 0),
    ],
)
def test_values_do_not_match(predicted, gold):
    assert not values_match(predicted, gold)
