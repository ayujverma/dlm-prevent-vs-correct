"""GSM8K loading, the fixed measure/reserve split, and grading.

Prompt and answer extraction match llada-span-repair (sv_t2m.data.gsm8k, sv_t2m.eval.verifiers).
"""

from __future__ import annotations

import json
import random
import re
from dataclasses import dataclass
from decimal import Decimal, InvalidOperation
from pathlib import Path

from pvc.config import MEASURE_PROBLEMS

_HASH = re.compile(r"####\s*\$?\s*([-+]?[\d,]+(?:\.\d+)?)")
_BOXED = re.compile(r"\\boxed\{([^}]+)\}")
_ANSWER = re.compile(r"(?:Answer|Final Answer)\s*:\s*(.+)", re.IGNORECASE)
_NUM = re.compile(r"[-+]?\d[\d,]*(?:\.\d+)?")


@dataclass(frozen=True)
class Problem:
    index: int  # line number in the official test.jsonl
    question: str
    gold: str

    @property
    def prompt(self) -> str:
        return f"{self.question.strip()}\n\nSolve step by step and end your final line with `#### <number>`."


def load(path: str | Path) -> list[Problem]:
    rows = [json.loads(line) for line in Path(path).read_text(encoding="utf-8").splitlines() if line.strip()]
    return [Problem(i, r["question"], _clean(_HASH.search(r["answer"]).group(1))) for i, r in enumerate(rows)]


def split(problems: list[Problem], pool: str) -> list[Problem]:
    """`measure`: the 600 problems this study may use. `reserve`: the rest, for smoke tests and later rules."""
    order = sorted(problems, key=lambda p: p.index)
    random.Random("pvc-gsm8k-split-v1").shuffle(order)
    if pool == "measure":
        return order[:MEASURE_PROBLEMS]
    if pool == "reserve":
        return order[MEASURE_PROBLEMS:]
    raise ValueError(f"unknown pool {pool!r}: use measure or reserve")


def _clean(s: str) -> str:
    return s.replace(",", "").strip()


def extract(text: str) -> str | None:
    """Canonical numeric answer: `#### n`, else \\boxed{n}, else "Answer: n", else the last number."""
    found = _HASH.findall(text)
    if not found:
        for pattern in (_BOXED, _ANSWER):
            spans = pattern.findall(text)
            if spans and (found := _NUM.findall(spans[-1])):
                break
        else:
            found = _NUM.findall(text)
    if not found:
        return None
    try:
        value = Decimal(_clean(found[-1])).normalize()
    except InvalidOperation:
        return None
    return format(value, "f")


def is_correct(answer: str | None, gold: str) -> bool:
    return answer is not None and Decimal(answer) == Decimal(gold)
