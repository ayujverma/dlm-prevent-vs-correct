"""Published LLaDA-8B-Instruct answers to the same problems, as an outside check on the model, prompts and grading.

They ship with the official Measured Coupling repository (outputs/, one row per lm-eval question): LLaDA's own
decoder, 256 passes, blocks of 32, greedy, with few-shot prompts.
"""

from __future__ import annotations

import gzip
import json
from pathlib import Path

from pvc.tasks import Problem, Task, load_task
from pvc.tasks.mbpp import run_tests

# lm-eval question numbers start at 0. GSM8K's follow the official test file; MBPP's test split starts at task 11.
RUNS = {"gsm8k": ("llada_gsm8k__full__baseline_b32.jsonl.gz", 0, "5 worked examples and 256 passes"),
        "mbpp": ("llada_mbpp__speed_all4__baseline_b32.jsonl.gz", 11, "3 worked examples and 256 passes")}


def load(task: Task, official: Path) -> dict[str, dict]:
    """{problem key: published row} for the problems both sides have."""
    name, first, _ = RUNS[task.name]
    with gzip.open(official / "measured-coupling" / "outputs" / name, "rt", encoding="utf-8") as f:
        rows = {json.loads(line)["doc_id"] + first: json.loads(line) for line in f}
    return {p.key: rows[p.index] for p in task.problems if p.index in rows}


def _answer(task: Task, problem: Problem, row: dict) -> str | None:
    text = row["output"]
    if task.name == "mbpp" and not text.lstrip().startswith("```"):
        text = f"```python\n{text.split('[DONE]')[0]}"  # the few-shot prompt already opened the block
    return task.extract(text, problem)


def regrade(task: Task, problem: Problem, row: dict) -> bool:
    """The published answer under this repo's grader."""
    return bool(task.grade([_answer(task, problem, row)], problem)[0])


def verdict(task: Task, problem: Problem, row: dict) -> bool:
    """Our verdict by the published run's own standard: for MBPP, the original tests without EvalPlus's."""
    if task.name == "mbpp":
        return run_tests(_answer(task, problem, row), problem.gold)[0]
    return regrade(task, problem, row)


def compare(name: str, records: list[dict], data_dir: str | Path, official: Path) -> dict | None:
    """Our greedy accuracy and the published one on the problems both sides answered."""
    if name not in RUNS:
        return None
    task = load_task(name, data_dir)
    rows, problems = load(task, official), {p.key: p for p in task.problems}
    shared = [r for r in records if r["problem"] in rows]
    if not shared:
        return None
    theirs = [regrade(task, problems[r["problem"]], rows[r["problem"]]) for r in shared]
    return {"problems": len(shared), "published": sum(theirs) / len(shared),
            "ours": sum(r["greedy_correct"] for r in shared) / len(shared), "setting": RUNS[name][2]}
