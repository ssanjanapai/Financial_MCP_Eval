# FinQA MCP Tools + Evaluation Framework

Personal-project tooling around [FinQA](https://github.com/czyssrs/FinQA) —
"FinQA: A Dataset of Numerical Reasoning over Financial Data" (EMNLP 2021,
[arXiv:2109.00122](https://arxiv.org/abs/2109.00122)), a dataset of
financial-report excerpts (narrative text + a table) paired with questions
that require executable numeric reasoning to answer. This repo does not
include the original FinQA retriever/generator code — only the dataset
itself plus new tooling built on top of it. (The upstream repo's own
README is still recoverable here via `git show HEAD:README.md`, or see the
[original repo](https://github.com/czyssrs/FinQA) directly.)

## What's in this repo

```
dataset/                    FinQA data (pulled from upstream, see below)
  train.json / dev.json / test.json / private_test.json

finqa_mcp/                  MCP server: 13 tools for browsing/reasoning over FinQA
  executor.py                 Interpreter for the FinQA program DSL
  data.py                     Loads + indexes the dataset splits, search, stats
  metrics.py                  Program-structure comparison (program accuracy)
  server.py                   The MCP server itself (tool definitions)

evaluation/                 Two independent eval frameworks, see below
  metrics.py, run_eval.py, make_gold_predictions.py      Dataset-accuracy harness
  golden_dataset.json                                     Hand-curated agent-eval set
  agent_runner.py, tool_call_grading.py, judge.py,
  run_golden_eval.py                                      Agent tool-use eval harness

requirements.txt            Python dependencies
mcp_config_example.json     Example MCP client config (Claude Code/Desktop)
.env                        OPENAI_API_KEY for the golden-eval harness (gitignored, you create this)
```

Two things you can do with it:

1. **Query the dataset through an MCP client** (Claude Code, Claude Desktop,
   or any MCP-compatible tool) instead of writing one-off scripts.
2. **Evaluate a model** two different ways: batch-score its predicted
   answers/programs against gold labels (`evaluation/run_eval.py`), or run a
   live agent against the MCP tools and grade both its tool-use *and* its
   final answers (`evaluation/run_golden_eval.py`).

All three share the same core (`finqa_mcp/executor.py`, `finqa_mcp/metrics.py`),
so a `verify_program` call from an MCP client and a `run_eval.py` batch run
always agree on what counts as correct.

---

## Reproduce from scratch

Starting point: a machine with git and Python 3.10+ available (the `mcp`
SDK requires 3.10+; check what you have with `python3 --version`, and if
it's older, install a newer Python — e.g. via [pyenv](https://github.com/pyenv/pyenv)
or your OS package manager — before continuing).

### 1. Get the dataset

Only the `dataset/` folder is needed, not the FinQA repo's retriever/
generator code, so pull it with git sparse-checkout instead of a full clone:

```bash
mkdir Financial_mcok && cd Financial_mcok
git init
git remote add origin https://github.com/czyssrs/FinQA.git
git config core.sparseCheckout true
echo "dataset/*" > .git/info/sparse-checkout
git pull --depth=1 origin main
```

This gives you `dataset/{train,dev,test,private_test}.json`.

### 2. Add this project's code

Everything under `finqa_mcp/`, `evaluation/`, plus `requirements.txt`,
`mcp_config_example.json`, and this `README.md`, layered on top of that
`dataset/` folder in the same directory.

### 3. Create a virtualenv and install dependencies

```bash
python3.11 -m venv .venv        # any Python 3.10+ works; 3.11 used here
source .venv/bin/activate
pip install --upgrade pip
pip install -r requirements.txt
```

`requirements.txt` pulls in `mcp` (the MCP Python SDK) and `openai` (only
needed for the golden agent-eval harness, see below).

### 4. Verify the install

```bash
python -c "
from finqa_mcp.server import mcp
import asyncio
tools = asyncio.run(mcp.list_tools())
print(len(tools), 'tools registered')
"
```

Should print `13 tools registered`. Then sanity-check the executor against
the real dataset (should land at ~99.8%, see *Known dataset quirks* below):

```bash
python evaluation/make_gold_predictions.py --split dev --out /tmp/gold_preds_dev.json
python evaluation/run_eval.py --predictions /tmp/gold_preds_dev.json --split dev
```

### 5. (Optional) Set up OPENAI_API_KEY for the golden agent-eval harness

Only needed for `evaluation/run_golden_eval.py` (see that section below).
Create a `.env` file in the project root yourself (don't paste the key into
a chat/terminal command that gets logged):

```
OPENAI_API_KEY=sk-...
```

`.env` is gitignored. Load it before running the harness:

```bash
set -a && source .env && set +a
```

You're now set up to use any of the pieces below.

---

## Using the MCP server

Run directly (stdio transport):

```bash
python -m finqa_mcp.server
```

To wire it into an MCP client, see `mcp_config_example.json`. For Claude
Code:

```bash
claude mcp add finqa /path/to/Financial_mcok/.venv/bin/python -- -m finqa_mcp.server
```

(run from the project root so the module resolves, or set `cwd` explicitly
as in `mcp_config_example.json`).

### Tools

| Tool | Purpose |
|---|---|
| `list_splits` | Which splits exist and whether they have gold labels (private_test doesn't — it's the leaderboard holdout). |
| `list_filings` | Paginated browse of a split, optionally filtered by company ticker. |
| `get_record` | Full record: narrative text, table, question, gold program/answer/evidence. |
| `get_table` | Just the table (original + cleaned/normalized forms). |
| `get_context` | Just the narrative text (pre_text/post_text). |
| `get_evidence` | Which table rows / text sentences were annotated as necessary to answer. |
| `search_questions` | TF-IDF-style keyword search over question text. |
| `sample_questions` | Random sample, optionally filtered to a specific DSL operator. |
| `get_stats` | Aggregate stats: operator usage, reasoning-chain length, per-company counts, answer type, table size. |
| `list_operators` | DSL syntax reference (what execute_program accepts). |
| `execute_program` | Run a FinQA-DSL program against a record's table (or an explicit table) and get the full execution trace. |
| `verify_answer` | Compare a candidate final answer to gold for one question. |
| `verify_program` | Execute a candidate program and check both execution accuracy and program-structure accuracy against gold. |

### The FinQA program DSL

A program is a comma-separated chain of `op(arg1, arg2)` calls, evaluated
left to right; the last step's result is the answer.

```
divide(100, 100), divide(3.8, #0)
```

- Arguments: a literal number (`3.8`, `-23158`), a percentage literal
  (`23.6%`, meaning `0.236`), a back-reference to an earlier step
  (`#0` = first step's result), or a named constant (`const_100`,
  `const_1000000`, `const_m1` = `-1`).
- Ops: `add`, `subtract`, `multiply`, `divide`, `exp`, `greater` (→ `"yes"`/
  `"no"`), and `table_sum`/`table_max`/`table_min`/`table_average`
  (`row_label, none` — reduces over every numeric cell in that table row).
- **Nested calls are not valid syntax** — `divide(3.8, divide(100,100))`
  raises a clear `ProgramError`; use a `#i` back-reference instead.

Full reference: call `list_operators`.

---

## Evaluation framework #1: dataset accuracy (batch predictions vs. gold)

```bash
python evaluation/run_eval.py --predictions preds.json --split dev --out report.json
```

Predictions file — a JSON list, `predicted_program` preferred when you have
one (scored for both execution accuracy and program accuracy),
`predicted_answer` alone still scores execution accuracy:

```json
[
  {"id": "ADI/2009/page_49.pdf-1", "predicted_answer": "3.8"},
  {"id": "PKG/2004/page_23.pdf-4", "predicted_program": "divide(145.3, 1735.9)"}
]
```

Ids missing from the file count as wrong (leaderboard-style scoring). The
report includes overall execution/program accuracy plus breakdowns by DSL
operator and by reasoning-chain length, and a capped list of failing
examples for inspection.

Sanity-check the harness itself (should score ~99.8%, see below):

```bash
python evaluation/make_gold_predictions.py --split dev --out gold_preds.json
python evaluation/run_eval.py --predictions gold_preds.json --split dev
```

---

## Evaluation framework #2: golden dataset (live agent tool-use + answer quality)

`evaluation/golden_dataset.json` is a hand-curated set of 15 questions —
one per MCP tool — each mapping a natural-language question to:

- `expected_tool` — which tool should be called
- `expected_arguments` — the required argument values (only keys that
  matter are listed; e.g. a free-text `query` argument is left
  unconstrained, but `record_id`/`split` are checked)
- `reference_answer` and/or `judge_criteria` — what a correct final answer
  should say, for LLM-as-judge grading

Run it with:

```bash
python evaluation/run_golden_eval.py
python evaluation/run_golden_eval.py --agent-model gpt-4o-mini --limit 5   # cheaper/partial run
python evaluation/run_golden_eval.py --out golden_report.json
```

**Requires `OPENAI_API_KEY`** (see step 5 of *Reproduce from scratch*
above). Each run makes real, billed API calls: a live OpenAI ↔ MCP
tool-use conversation per question (agent model defaults to `gpt-4o`,
overridable), plus one grading call per question to an LLM judge (defaults
to `gpt-4o-mini`, cheap).

Three independently-built pieces make this up:

- **`evaluation/agent_runner.py`** — starts our MCP server as a subprocess
  and drives a real OpenAI function-calling loop against it (the OpenAI SDK
  has no built-in MCP bridge, so this hand-converts MCP tool schemas to
  OpenAI's function-calling format and hand-writes the
  request → execute-tool → feed-result-back loop), returning the full
  tool-call trace (tool name + arguments, in call order), the raw tool
  *outputs* (evidence, for groundedness grading), and the final text answer.
- **`evaluation/tool_call_grading.py`** — deterministic, no LLM: did the
  agent call the expected tool (on any turn, and specifically on the first
  turn), and did the required arguments match (numeric-aware, so `"8.37%"`
  matches `0.0837`)?
- **`evaluation/judge.py`** — LLM-as-judge, grading the final answer on
  three independent axes via one structured-output call:
  - **correctness** — does it substantively match `reference_answer`/
    `judge_criteria`? (tolerant of wording/rounding/unit differences)
  - **groundedness** — is every claim in the answer actually supported by
    the tool outputs the agent retrieved (passed in as evidence), rather
    than invented? An answer can be marked ungrounded even if it happens to
    be numerically right, if it asserts things the tools never returned.
  - **relevance** — does the answer address what was actually asked,
    independent of whether it's correct?

`run_golden_eval.py` ties these together per question and reports, both to
stdout and in the full JSON report (`--out`): tool called (any turn) / tool
called first / arguments matched / correctness / groundedness / relevance
(each as an aggregate % across the run) / overall pass. Per-question, the
JSON report (e.g. `golden_report.json`) also records the full tool-call
trace, the tool outputs/evidence, the final answer, and each axis's PASS/
FAIL plus the judge's one-sentence reasoning for that axis — so a failure
is inspectable, not just a number. `overall_pass` requires the correct tool
+ correct arguments + all three judge axes to PASS.

Last real run (`gpt-4o` agent, `gpt-4o-mini` judge): 15/15 correctness,
groundedness, and relevance; 15/15 tool+arguments; 14/15 correct on the
*first* tool call (one question looked up the record before verifying it —
a reasonable extra step, not an error, which is why "first call" is
tracked separately from "correct tool eventually called").

---

## Known dataset quirks (learned empirically, not in the FinQA docs)

- **`qa["exe_ans"]` is the authoritative gold value, not `qa["answer"]`.**
  `answer` is a separate free-text annotation and is occasionally blank or
  inconsistent with what the gold program actually computes (wrong sign,
  10x/100x scale). All tools here compare against `exe_ans`.
- **Record ids are not globally unique.** ~700 ids are reused between `test`
  and `private_test` (same filing page, different — or absent — `qa`). Pass
  `split` explicitly when you need a specific one; omitted, lookups prefer
  `train` > `dev` > `test` > `private_test`.
- **`qa["steps"][*]["op"]` uses a different naming scheme than
  `qa["program"]`** (e.g. `"minus"`/`"average"`/`"compare_larger"` vs. the
  executable DSL's `subtract`/`table_average`/`greater`). All operator-name
  tooling here (`get_stats`, `sample_questions`, `execute_program`) derives
  names from `program`, since that's what's actually executable.
- **Executing every gold program reproduces `exe_ans` for 99.84%** of
  train+dev+test (8268/8281). The remaining ~0.16% are dataset annotation
  noise, mostly stacked tables with duplicate row labels across years (e.g.
  a "fourth quarter" row appearing once under a 2014 sub-table and again
  under 2013) where `exe_ans` was computed against a different row than the
  one the row-label lookup naturally resolves to. Not a bug in the executor
  — verified case by case against `gold_inds`.
- **`private_test.json` has no `qa.answer`/`qa.program`** — it's the
  held-out leaderboard split; only usable for generating predictions to
  submit, not for local evaluation.

---

## Security note

Never paste API keys directly into a chat/terminal session that gets
logged — use a local `.env` file (gitignored here) instead. If a key ever
does get echoed into a terminal/tool output by mistake, treat it as
compromised and rotate it immediately.
