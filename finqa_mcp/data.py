"""Loading, indexing, and querying the FinQA dataset splits."""
from __future__ import annotations

import json
import math
import re
from collections import Counter, defaultdict
from pathlib import Path
from typing import Iterable

from finqa_mcp.executor import ProgramError, parse_program

SPLITS = ["train", "dev", "test", "private_test"]
DEFAULT_DATASET_DIR = Path(__file__).resolve().parent.parent / "dataset"

# These fields are large baseline-pipeline retrieval artifacts (candidate
# sentences a TF-IDF retriever surfaced) that are rarely needed and bloat
# tool responses, so callers must opt in with include_retrieved=True.
_RETRIEVAL_FIELDS = (
    "table_retrieved",
    "text_retrieved",
    "table_retrieved_all",
    "text_retrieved_all",
)

_TOKEN_RE = re.compile(r"[a-z0-9]+")


def _tokenize(text: str) -> list[str]:
    return _TOKEN_RE.findall(text.lower())


def program_ops(qa: dict) -> list[str]:
    """Canonical DSL operator names used by a question's gold program.

    Note: qa['steps'][*]['op'] uses a *different*, annotator-facing naming
    scheme (e.g. 'minus1-1', 'average2-1', 'compare_larger') that does not
    match the executable DSL in qa['program'] (subtract, table_average,
    greater, ...). Always derive operator names from qa['program'] via the
    executor's parser so they line up with execute_program/list_operators.
    """
    program = (qa or {}).get("program") or ""
    if not program:
        return []
    try:
        return [op for op, _args in parse_program(program)]
    except ProgramError:
        return []


class RecordNotFound(KeyError):
    pass


class FinQADataset:
    """In-memory index over one or more FinQA JSON splits.

    Splits are loaded lazily on first access and cached for the process
    lifetime (this is meant to back a long-lived MCP server process).
    """

    # Preference order when a bare record_id (no split given) matches more
    # than one split -- e.g. FinQA reuses ~700 ids across test/private_test.
    _SPLIT_PREFERENCE = ["train", "dev", "test", "private_test"]

    def __init__(self, dataset_dir: str | Path = DEFAULT_DATASET_DIR):
        self.dataset_dir = Path(dataset_dir)
        self._records: dict[str, list[dict]] = {}
        # id -> record, scoped per split (ids are NOT globally unique: the
        # same id can appear in both test and private_test).
        self._by_split_id: dict[str, dict[str, dict]] = {}
        self._by_filename: dict[str, list[str]] = defaultdict(list)
        self._question_tokens: dict[tuple[str, str], list[str]] = {}
        self._doc_freq: dict[str, Counter[str]] = defaultdict(Counter)
        self._loaded: set[str] = set()

    # -- loading -----------------------------------------------------
    def _load_split(self, split: str) -> None:
        if split in self._loaded:
            return
        path = self.dataset_dir / f"{split}.json"
        if not path.exists():
            raise FileNotFoundError(
                f"{path} not found. Expected FinQA split files under {self.dataset_dir}"
            )
        with open(path) as f:
            data = json.load(f)
        self._records[split] = data
        by_id: dict[str, dict] = {}
        for r in data:
            rid = r["id"]
            by_id[rid] = r
            self._by_filename[r["filename"]].append(rid)
            question = r.get("qa", {}).get("question", "") if r.get("qa") else ""
            toks = _tokenize(question)
            self._question_tokens[(split, rid)] = toks
            for t in set(toks):
                self._doc_freq[split][t] += 1
        self._by_split_id[split] = by_id
        self._loaded.add(split)

    def ensure_loaded(self, splits: Iterable[str] | None = None) -> None:
        for s in splits or SPLITS:
            try:
                self._load_split(s)
            except FileNotFoundError:
                # private_test etc. may legitimately be absent; skip quietly
                # for the "load everything" case, but re-raise for an
                # explicit single-split request (handled by callers).
                if splits is not None and len(list(splits)) == 1:
                    raise

    def available_splits(self) -> list[str]:
        found = []
        for s in SPLITS:
            if (self.dataset_dir / f"{s}.json").exists():
                found.append(s)
        return found

    # -- record access -------------------------------------------------
    def get(self, record_id: str, split: str | None = None) -> tuple[str, dict]:
        """Return (split, record) for record_id.

        If split is given, look up only there. If split is omitted, search
        splits in preference order (train, dev, test, private_test) and
        return the first match -- note that ~700 ids are reused between
        test and private_test with different qa content, so pass split
        explicitly when you need a specific one of those two.
        """
        if split:
            self._load_split(split)
            record = self._by_split_id[split].get(record_id)
            if record is None:
                raise RecordNotFound(f"{record_id!r} not found in split {split!r}")
            return split, record

        self.ensure_loaded()
        for s in self._SPLIT_PREFERENCE:
            record = self._by_split_id.get(s, {}).get(record_id)
            if record is not None:
                return s, record
        raise RecordNotFound(record_id)

    @staticmethod
    def strip_retrieval_fields(record: dict) -> dict:
        return {k: v for k, v in record.items() if k not in _RETRIEVAL_FIELDS}

    def list_ids(self, split: str) -> list[str]:
        self._load_split(split)
        return [r["id"] for r in self._records[split]]

    def iter_records(self, split: str) -> Iterable[dict]:
        self._load_split(split)
        return iter(self._records[split])

    # -- search ----------------------------------------------------------
    def search_questions(self, query: str, split: str, top_k: int = 10) -> list[dict]:
        self._load_split(split)
        q_tokens = set(_tokenize(query))
        if not q_tokens:
            return []
        n_docs = len(self._records[split])
        doc_freq = self._doc_freq[split]
        scored: list[tuple[float, str]] = []
        for rid in self.list_ids(split):
            doc_tokens = set(self._question_tokens.get((split, rid), []))
            overlap = q_tokens & doc_tokens
            if not overlap:
                continue
            score = sum(math.log(n_docs / doc_freq[t]) + 1 for t in overlap)
            scored.append((score, rid))
        scored.sort(key=lambda x: x[0], reverse=True)
        results = []
        for score, rid in scored[:top_k]:
            record = self._by_split_id[split][rid]
            qa = record.get("qa", {})
            results.append(
                {
                    "id": rid,
                    "score": round(score, 3),
                    "question": qa.get("question"),
                    "answer": qa.get("answer") or qa.get("exe_ans"),
                    "filename": record.get("filename"),
                }
            )
        return results

    # -- stats -------------------------------------------------------
    def stats(self, split: str, group_by: str = "operator") -> dict:
        self._load_split(split)
        records = self._records[split]
        n = len(records)

        if group_by == "operator":
            counter: Counter[str] = Counter()
            for r in records:
                for op in program_ops(r.get("qa")):
                    counter[op] += 1
            return {"split": split, "group_by": group_by, "counts": dict(counter.most_common())}

        if group_by == "step_count":
            counter = Counter()
            for r in records:
                counter[len(program_ops(r.get("qa")))] += 1
            return {"split": split, "group_by": group_by, "counts": dict(sorted(counter.items()))}

        if group_by == "company":
            counter = Counter()
            for r in records:
                company = r.get("filename", "?").split("/")[0]
                counter[company] += 1
            return {
                "split": split,
                "group_by": group_by,
                "n_companies": len(counter),
                "top_20": dict(counter.most_common(20)),
            }

        if group_by == "answer_type":
            counter = Counter()
            for r in records:
                qa = r.get("qa") or {}
                ans = qa.get("exe_ans", qa.get("answer"))
                if isinstance(ans, str) and ans.lower() in ("yes", "no"):
                    counter["yes_no"] += 1
                elif ans is None or ans == "":
                    counter["empty"] += 1
                else:
                    counter["numeric"] += 1
            return {"split": split, "group_by": group_by, "counts": dict(counter)}

        if group_by == "table_size":
            sizes = [len(r.get("table", [])) for r in records]
            sizes.sort()
            return {
                "split": split,
                "group_by": group_by,
                "n": n,
                "min_rows": sizes[0] if sizes else 0,
                "max_rows": sizes[-1] if sizes else 0,
                "avg_rows": round(sum(sizes) / n, 2) if n else 0,
                "median_rows": sizes[n // 2] if sizes else 0,
            }

        raise ValueError(
            f"unknown group_by={group_by!r}; expected one of "
            "operator, step_count, company, answer_type, table_size"
        )

    def sample(
        self,
        split: str,
        n: int = 5,
        operator: str | None = None,
        seed: int | None = None,
    ) -> list[dict]:
        import random

        self._load_split(split)
        records = self._records[split]
        if operator:
            records = [r for r in records if operator in program_ops(r.get("qa"))]
        rng = random.Random(seed)
        chosen = rng.sample(records, min(n, len(records)))
        out = []
        for r in chosen:
            qa = r.get("qa", {})
            out.append(
                {
                    "id": r["id"],
                    "question": qa.get("question"),
                    "answer": qa.get("answer") or qa.get("exe_ans"),
                    "program": qa.get("program"),
                    "filename": r.get("filename"),
                }
            )
        return out
