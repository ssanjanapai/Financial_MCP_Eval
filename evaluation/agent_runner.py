"""Drives a live OpenAI <-> finqa MCP tool-use loop for one question.

The OpenAI SDK has no built-in MCP bridge (unlike Anthropic's beta
tool_runner + async_mcp_tool helper), so this hand-writes the loop: convert
our MCP server's tool schemas into OpenAI's function-calling format, call
the model, execute whichever tool(s) it picks via the MCP client, feed the
results back, and repeat until it stops calling tools.

Requires OPENAI_API_KEY (read automatically by the OpenAI SDK from the
environment).
"""
from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client
from openai import AsyncOpenAI

PROJECT_ROOT = Path(__file__).resolve().parent.parent

DEFAULT_AGENT_MODEL = "gpt-4o"
MAX_TURNS = 8

SYSTEM_PROMPT = (
    "You are a financial-data assistant with tools for browsing and reasoning "
    "over the FinQA dataset (financial-report excerpts paired with "
    "numeric-reasoning questions). Use the tools to look up and compute "
    "answers precisely -- never guess a number you haven't retrieved or "
    "computed via a tool."
)


def _mcp_tools_to_openai(mcp_tools) -> list[dict]:
    return [
        {
            "type": "function",
            "function": {
                "name": t.name,
                "description": t.description or "",
                "parameters": t.input_schema or {"type": "object", "properties": {}},
            },
        }
        for t in mcp_tools
    ]


def _mcp_result_to_text(result) -> str:
    text = "\n".join(c.text for c in result.content if getattr(c, "type", None) == "text")
    return f"ERROR: {text}" if result.is_error else text


async def run_agent(
    question: str,
    model: str = DEFAULT_AGENT_MODEL,
    client: AsyncOpenAI | None = None,
    max_turns: int = MAX_TURNS,
) -> dict[str, Any]:
    """Run one question through a live OpenAI <-> finqa MCP tool-use loop.

    Returns {"tool_calls": [{"tool": str, "arguments": dict}, ...] (in call
    order), "final_answer": str}.
    """
    client = client or AsyncOpenAI()
    params = StdioServerParameters(
        command=sys.executable,
        args=["-m", "finqa_mcp.server"],
        cwd=str(PROJECT_ROOT),
    )

    tool_calls: list[dict[str, Any]] = []
    tool_results: list[dict[str, Any]] = []
    final_answer = ""

    async with stdio_client(params) as (read, write):
        async with ClientSession(read, write) as session:
            await session.initialize()
            tools_result = await session.list_tools()
            openai_tools = _mcp_tools_to_openai(tools_result.tools)

            messages: list[dict[str, Any]] = [
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": question},
            ]

            for _ in range(max_turns):
                response = await client.chat.completions.create(
                    model=model,
                    messages=messages,
                    tools=openai_tools,
                )
                msg = response.choices[0].message
                messages.append(msg.model_dump(exclude_none=True))

                if not msg.tool_calls:
                    final_answer = msg.content or ""
                    break

                for tc in msg.tool_calls:
                    try:
                        args = json.loads(tc.function.arguments) if tc.function.arguments else {}
                    except json.JSONDecodeError:
                        args = {}
                    tool_calls.append({"tool": tc.function.name, "arguments": args})
                    result = await session.call_tool(tc.function.name, args)
                    result_text = _mcp_result_to_text(result)
                    tool_results.append({"tool": tc.function.name, "arguments": args, "result": result_text})
                    messages.append(
                        {
                            "role": "tool",
                            "tool_call_id": tc.id,
                            "content": result_text,
                        }
                    )

    return {"tool_calls": tool_calls, "tool_results": tool_results, "final_answer": final_answer}
