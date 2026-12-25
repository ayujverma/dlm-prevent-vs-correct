"""4x4 Sudoku as a diagnostic: every blank is one token, and the rules say exactly which tokens must agree.

Puzzles are generated because the public 4x4 test set (from the d1 repository) has many puzzles with more than
one solution. Here each puzzle has exactly one, and difficulty (the number of blanks) is spread evenly so that
some puzzles land where the model is sometimes right. The model writes the grid directly, without reasoning.
"""

from __future__ import annotations

import random
import re
from functools import cache
from itertools import permutations

from pvc.config import MEASURE_PROBLEMS, PILOT_PROBLEMS, SMOKE_PROBLEMS
from pvc.tasks.base import Problem, Task

BLANKS = range(2, 10)
_GRID = re.compile(r"(?:[1-4][\s,|]*){16}")
_RULES = ("Solve this 4x4 Sudoku. Replace every 0 so that each row, each column and each 2x2 box contains 1, 2, 3 "
          "and 4 exactly once. Reply with only the four completed rows.")


class Sudoku(Task):
    name = "sudoku"

    def __init__(self, n: int = MEASURE_PROBLEMS["sudoku"] + SMOKE_PROBLEMS + PILOT_PROBLEMS):
        rng = random.Random("pvc-sudoku-v1")
        examples = [_puzzle(rng, b, set()) for b in (4, 6, 8)]
        shown = {solution for _, solution in examples}
        shots = "\n\n".join(f"Puzzle:\n{_rows(p)}\nAnswer:\n{_rows(s)}" for p, s in examples)
        made: dict[str, str] = {}
        while len(made) < n:
            puzzle, solution = _puzzle(rng, BLANKS[len(made) % len(BLANKS)], shown)
            made.setdefault(puzzle, solution)
        self.problems = [Problem(f"sudoku/{i}", i, f"{_RULES}\n\n{shots}\n\nPuzzle:\n{_rows(p)}\nAnswer:", p)
                         for i, p in enumerate(made)]
        self._solutions = list(made.values())

    def extract(self, text: str, problem: Problem) -> str | None:
        """The last complete grid in the output, as 16 digits."""
        found = _GRID.findall(text)
        return re.sub(r"\D", "", found[-1]) if found else None

    def grade(self, answers: list[str | None], problem: Problem) -> list[bool]:
        return [a in _all_grids() and _fits(problem.gold, a) for a in answers]

    def solution(self, problem: Problem) -> str:
        return _rows(self._solutions[problem.index])

    def corrupted(self, problem: Problem) -> str:
        s = self._solutions[problem.index]
        return _rows(s[1] + s[0] + s[2:])


def _rows(cells: str) -> str:
    return "\n".join(cells[i : i + 4] for i in range(0, 16, 4))


@cache
def _all_grids() -> dict[str, None]:
    """All 288 completed grids, in a fixed order."""
    def ok(rows: tuple[str, ...]) -> bool:
        grid = "".join(rows)
        columns = [grid[c::4] for c in range(4)]
        boxes = [grid[b : b + 2] + grid[b + 4 : b + 6] for b in (0, 2, 8, 10) if b + 6 <= len(grid)]
        return all(len(set(unit)) == len(unit) for unit in columns + boxes)

    partial: list[tuple[str, ...]] = [()]
    for _ in range(4):
        partial = [p + ("".join(r),) for p in partial for r in permutations("1234") if ok(p + ("".join(r),))]
    return dict.fromkeys("".join(p) for p in partial)


def _fits(puzzle: str, grid: str) -> bool:
    return all(p in ("0", g) for p, g in zip(puzzle, grid))


def _puzzle(rng: random.Random, blanks: int, exclude: set[str]) -> tuple[str, str]:
    """A random puzzle with `blanks` empty cells and exactly one solution."""
    grids = [g for g in _all_grids() if g not in exclude]
    while True:
        solution = rng.choice(grids)
        empty = set(rng.sample(range(16), blanks))
        puzzle = "".join("0" if i in empty else c for i, c in enumerate(solution))
        if sum(_fits(puzzle, g) for g in _all_grids()) == 1:
            return puzzle, solution
