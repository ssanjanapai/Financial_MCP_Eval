"""LLM-as-judge grading of a live agent's final natural-language answer,
on three independent axes:

  - correctness   -- does the answer substantively match reference_answer /
                      judge_criteria?
  - groundedness  -- is every claim in the answer actually supported by the
                      tool outputs the agent retrieved during the run,
                      rather than invented/assumed? (An answer can be
                      ungrounded even if it happens to land on the right
                      number, if it asserts things the tools never returned.)
  - relevance     -- does the answer actually address what was asked,
                      independent of whether it's correct?

Separate from tool_call_grading.py (which is deterministic/structural) --
this is for judging answer *quality* along axes exact string matching can't
capture.

Requires OPENAI_API_KEY (read automatically by the OpenAI SDK from the
environment).
"""
from __future__ import annotations

import json

from openai import OpenAI

# User-selected default: gpt-4o-mini is cheap/fast and sufficient for
# grading factual financial Q&A against a reference answer.
DEFAULT_JUDGE_MODEL = "gpt-4o-mini"

MAX_EVIDENCE_CHARS_PER_RESULT = 2000
AXES = ("correctness", "groundedness", "relevance")

_JUDGE_SCHEMA = {
    "type": "json_schema",
    "json_schema": {
        "name": "judge_grade",
        "schema": {
            "type": "object",
            "properties": {
                "correctness": {"type": "string", "enum": ["PASS", "FAIL"]},
                "correctness_reason": {"type": "string"},
                "groundedness": {"type": "string", "enum": ["PASS", "FAIL"]},
                "groundedness_reason": {"type": "string"},
                "relevance": {"type": "string", "enum": ["PASS", "FAIL"]},
                "relevance_reason": {"type": "string"},
            },
            "required": [
                "correctness",
                "correctness_reason",
                "groundedness",
                "groundedness_reason",
                "relevance",
                "relevance_reason",
            ],
            "additionalProperties": False,
        },
        "strict": True,
    },
}


def _format_evidence(tool_results: list[dict] | None) -> str:
    if not tool_results:
        return "(no tools were called)"
    lines = []
    for i, tr in enumerate(tool_results, 1):
        text = tr.get("result", "")
        if len(text) > MAX_EVIDENCE_CHARS_PER_RESULT:
            text = text[:MAX_EVIDENCE_CHARS_PER_RESULT] + "... (truncated)"
        lines.append(f"[{i}] {tr['tool']}({tr.get('arguments', {})}) ->\n{text}")
    return "\n\n".join(lines)


def _build_prompt(
    question: str,
    agent_answer: str,
    reference_answer: str | None,
    criteria: str | None,
    tool_results: list[dict] | None,
) -> str:
    parts = [
        f"Question asked to the assistant:\n{question}",
        f"\nAssistant's final answer:\n{agent_answer or '(no answer given)'}",
        f"\nTool outputs the assistant retrieved while answering (its evidence):\n{_format_evidence(tool_results)}",
    ]
    if reference_answer:
        parts.append(f"\nReference (gold) answer:\n{reference_answer}")
    if criteria:
        parts.append(f"\nGrading notes:\n{criteria}")
    parts.append(
        "\nGrade the assistant's answer on three independent axes:\n"
        "1. correctness -- is it substantively correct and consistent with the "
        "reference answer/grading notes above? Minor differences in wording, "
        "rounding, sign-convention explanation, or units are fine as long as the "
        "substance and key number(s)/conclusion are right.\n"
        "2. groundedness -- is every factual claim or number in the answer actually "
        "supported by the tool outputs shown above, rather than invented or assumed? "
        "(This is about faithfulness to the evidence, not correctness -- an answer "
        "can be grounded even if it turns out wrong, if it's accurately reporting "
        "what the tools returned; it's ungrounded if it states things the tool "
        "outputs don't support, or if no tools were called but specific facts/numbers "
        "are asserted anyway.)\n"
        "3. relevance -- does the answer actually address what was asked, regardless "
        "of whether it's correct?\n"
        "Return PASS or FAIL for each axis, each with its own one-sentence reason."
    )
    return "\n".join(parts)


def judge_answer(
    question: str,
    agent_answer: str,
    reference_answer: str | None = None,
    criteria: str | None = None,
    tool_results: list[dict] | None = None,
    model: str = DEFAULT_JUDGE_MODEL,
    client: OpenAI | None = None,
) -> dict:
    """Grade one agent answer on correctness, groundedness, and relevance.

    Returns {
      "correctness": "PASS"|"FAIL", "correctness_reason": str,
      "groundedness": "PASS"|"FAIL", "groundedness_reason": str,
      "relevance": "PASS"|"FAIL", "relevance_reason": str,
      "verdict": "PASS"|"FAIL",   # PASS only if all three axes PASS
    }
    """
    if not reference_answer and not criteria:
        raise ValueError("judge_answer needs at least one of reference_answer or criteria to grade against")

    client = client or OpenAI()
    prompt = _build_prompt(question, agent_answer, reference_answer, criteria, tool_results)

    response = client.chat.completions.create(
        model=model,
        messages=[{"role": "user", "content": prompt}],
        response_format=_JUDGE_SCHEMA,
    )
    grade = json.loads(response.choices[0].message.content)
    grade["verdict"] = "PASS" if all(grade[axis] == "PASS" for axis in AXES) else "FAIL"
    return grade
