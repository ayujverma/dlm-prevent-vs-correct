"""GSM8K. Prompt and answer extraction match llada-span-repair (sv_t2m.data.gsm8k, sv_t2m.eval.verifiers)."""

from __future__ import annotations

import json
import re
from decimal import Decimal, InvalidOperation
from pathlib import Path

from pvc.tasks.base import Problem, Task

_HASH = re.compile(r"####\s*\$?\s*([-+]?[\d,]+(?:\.\d+)?)")
_BOXED = re.compile(r"\\boxed\{([^}]+)\}")
_ANSWER = re.compile(r"(?:Answer|Final Answer)\s*:\s*(.+)", re.IGNORECASE)
_NUM = re.compile(r"[-+]?\d[\d,]*(?:\.\d+)?")


class GSM8K(Task):
    name = "gsm8k"

    def __init__(self, path: str | Path):
        rows = [json.loads(line) for line in Path(path).read_text(encoding="utf-8").splitlines() if line.strip()]
        self.problems = [Problem(f"gsm8k/{i}", i, _prompt(r["question"]), _clean(_HASH.search(r["answer"]).group(1)))
                         for i, r in enumerate(rows)]
        self._worked = [r["answer"] for r in rows]

    def extract(self, text: str, problem: Problem) -> str | None:
        return extract(text)

    def grade(self, answers: list[str | None], problem: Problem) -> list[bool]:
        return [a is not None and Decimal(a) == Decimal(problem.gold) for a in answers]

    def solution(self, problem: Problem) -> str:
        return self._worked[problem.index]

    def corrupted(self, problem: Problem) -> str:
        return f"{self._worked[problem.index]}\n#### {Decimal(problem.gold) + 1}"


def _prompt(question: str) -> str:
    return f"{question.strip()}\n\nSolve step by step and end your final line with `#### <number>`."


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
