"""The three problem sets behind one interface: prompts, answer extraction, grading and fixed splits."""

from __future__ import annotations

import random
from pathlib import Path

from pvc.config import MEASURE_PROBLEMS, PILOT_PROBLEMS, SMOKE_PROBLEMS
from pvc.tasks.base import Problem, Task
from pvc.tasks.gsm8k import GSM8K
from pvc.tasks.mbpp import MBPP
from pvc.tasks.sudoku import Sudoku

NAMES = ("gsm8k", "mbpp", "sudoku")

__all__ = ["NAMES", "Problem", "Task", "load_task", "pool"]


def load_task(name: str, data_dir: str | Path) -> Task:
    """`data_dir` holds gsm8k_test.jsonl and MbppPlus.jsonl.gz. Sudoku puzzles are generated."""
    if name == "gsm8k":
        return GSM8K(Path(data_dir) / "gsm8k_test.jsonl")
    if name == "mbpp":
        return MBPP(Path(data_dir) / "MbppPlus.jsonl.gz")
    if name == "sudoku":
        return Sudoku()
    raise ValueError(f"unknown task {name!r}: use one of {NAMES}")


def pool(task: Task, name: str) -> list[Problem]:
    """`measure`: the problems the experiment may use. `smoke` and `pilot`: disjoint slices of the reserve."""
    order = sorted(task.problems, key=lambda p: p.index)
    random.Random(f"pvc-{task.name}-split-v1").shuffle(order)
    n = MEASURE_PROBLEMS[task.name]
    slices = {"measure": slice(0, n), "smoke": slice(n, n + SMOKE_PROBLEMS),
              "pilot": slice(n + SMOKE_PROBLEMS, n + SMOKE_PROBLEMS + PILOT_PROBLEMS)}
    if name not in slices:
        raise ValueError(f"unknown pool {name!r}: use one of {sorted(slices)}")
    return order[slices[name]]
