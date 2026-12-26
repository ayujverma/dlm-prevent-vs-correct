from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class Problem:
    key: str  # e.g. "gsm8k/17"
    index: int  # position in the official file (GSM8K), task number (MBPP) or puzzle number (Sudoku)
    prompt: str
    gold: Any  # whatever the grader needs


class Task(ABC):
    name: str
    problems: list[Problem]

    @abstractmethod
    def extract(self, text: str, problem: Problem) -> str | None:
        """The part of an output that is graded."""

    @abstractmethod
    def grade(self, answers: list[str | None], problem: Problem) -> list[bool]: ...

    @abstractmethod
    def solution(self, problem: Problem) -> str:
        """An output that must be graded right, to check the grader."""

    @abstractmethod
    def corrupted(self, problem: Problem) -> str:
        """An output that must be graded wrong, to check the grader."""
