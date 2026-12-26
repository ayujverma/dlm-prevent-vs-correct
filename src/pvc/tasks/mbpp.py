"""MBPP+ (EvalPlus): Python functions, graded by running them.

A program is right if its function returns what the reference solution returns on every base and EvalPlus test
input (floats within the task's tolerance), in a separate Python process with CPU, memory and time limits. The
loader, prompt and comparison come from dlm-cw's verifier. On 220 published LLaDA-8B programs the verdict is the same
as that of EvalPlus's own evaluator (evalplus 0.3.1) on all but one, where EvalPlus rejects a correct integer because
its reference returns a rounded float.

EvalPlus stores inputs as JSON, so tuples arrive as lists and complex numbers as strings. For the 10 tasks in
BROKEN the reference solution fails this harness against itself (type errors on such inputs, timeouts, or
re.Match results that only compare by identity), so they are dropped: 368 tasks remain.
"""

from __future__ import annotations

import gzip
import json
import math
import os
import re
import secrets
import signal
import subprocess
import sys
import tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from pvc.tasks.base import Problem, Task

BROKEN = {106, 124, 252, 255, 580, 599, 720, 737, 787, 794}
_FENCE = re.compile(r"```(?:python|py)?\s*\n(.*?)(?:```|\Z)", re.DOTALL | re.IGNORECASE)


class MBPP(Task):
    name = "mbpp"

    def __init__(self, path: str | Path, timeout_s: float = 20.0, threads: int = 8):
        self.timeout_s, self.threads = timeout_s, threads
        self.problems = []
        with gzip.open(path, "rt", encoding="utf-8") as f:
            for raw in map(json.loads, filter(str.strip, f)):
                number = int(raw["task_id"].split("/")[1])
                if number in BROKEN:
                    continue
                entry = raw["entry_point"]
                prompt = (f"{raw['prompt'].strip()}\nDefine a Python function `{entry}`. "
                          f"Return it in a ```python``` block.")
                gold = {"entry_point": entry, "reference": raw["canonical_solution"],
                        "inputs": list(raw["base_input"]) + list(raw["plus_input"]), "n_base": len(raw["base_input"]),
                        "atol": float(raw.get("atol") or 0)}
                self.problems.append(Problem(f"mbpp/{number}", number, prompt, gold))

    def extract(self, text: str, problem: Problem) -> str | None:
        return extract_code(text, problem.gold["entry_point"])

    def grade(self, answers: list[str | None], problem: Problem) -> list[bool]:
        """Identical programs are run once."""
        unique = list(dict.fromkeys(a for a in answers if a is not None))
        with ThreadPoolExecutor(self.threads) as run:
            passed = dict(zip(unique, run.map(lambda code: run_tests(code, problem.gold, self.timeout_s)[1], unique)))
        return [a is not None and passed[a] for a in answers]

    def solution(self, problem: Problem) -> str:
        return f"```python\n{problem.gold['reference']}\n```"

    def corrupted(self, problem: Problem) -> str:
        return f"```python\ndef {problem.gold['entry_point']}(*args):\n    return 'wrong answer'\n```"


def extract_code(text: str, entry_point: str) -> str:
    """The fenced block that defines `entry_point`, else the first fenced block, else the whole text.

    A block without its closing fence counts, because the answer may end exactly at the length limit.
    """
    blocks = _FENCE.findall(text)
    return next((b for b in blocks if f"def {entry_point}" in b), blocks[0] if blocks else text)


# Results go to a private copy of stdout, and whatever the program prints is discarded.
_HARNESS = r"""
import copy, json, math, os, resource, sys

results = os.fdopen(os.dup(1), "w")
null = os.open(os.devnull, os.O_WRONLY)
os.dup2(null, 1); os.dup2(null, 2)

def equal(a, b, atol):
    if isinstance(a, bool) or isinstance(b, bool):
        return type(a) is type(b) and a == b
    if isinstance(a, float) or isinstance(b, float):
        if not isinstance(a, (int, float)) or not isinstance(b, (int, float)):
            return False
        if math.isnan(a) and math.isnan(b):
            return True
        if math.isinf(a) or math.isinf(b):
            return a == b
        return abs(a - b) <= max(atol, 1e-6)
    if isinstance(a, (list, tuple)) and isinstance(b, (list, tuple)):
        return type(a) is type(b) and len(a) == len(b) and all(equal(x, y, atol) for x, y in zip(a, b))
    if isinstance(a, dict) and isinstance(b, dict):
        return a.keys() == b.keys() and all(equal(a[k], b[k], atol) for k in a)
    return a == b

p = json.loads(sys.stdin.read())
def report(**kw):
    print(json.dumps({"nonce": p["nonce"], **kw}), file=results, flush=True)

resource.setrlimit(resource.RLIMIT_CPU, (p["cpu_s"], p["cpu_s"]))
resource.setrlimit(resource.RLIMIT_FSIZE, (10 << 20, 10 << 20))
try:
    resource.setrlimit(resource.RLIMIT_AS, (4 << 30, 4 << 30))
except (ValueError, OSError):
    pass  # macOS does not support RLIMIT_AS
cand, ref = {}, {}
try:
    exec(compile(p["candidate"], "<candidate>", "exec"), cand)
    fn = cand[p["entry_point"]]
except BaseException as e:
    report(passed=False, reason="load:" + type(e).__name__); sys.exit()
exec(compile(p["reference"], "<reference>", "exec"), ref)
for i, args in enumerate(p["inputs"]):
    if i == p["n_base"]:
        report(base_passed=True)
    try:
        expected = ref[p["entry_point"]](*copy.deepcopy(args))
        got = fn(*copy.deepcopy(args))
        same = equal(got, expected, p["atol"])
    except BaseException as e:
        report(passed=False, reason=f"error@{i}:" + type(e).__name__); sys.exit()
    if not same:
        report(passed=False, reason=f"wrong@{i}"); sys.exit()
report(passed=True, reason="ok")
"""


# A fixed hash seed gives programs that depend on the order of a set the same verdict every time. One thread, because
# on a node with many cores numpy's thread pools alone would exceed the memory limit.
_CHILD_ENV = {"PYTHONHASHSEED": "0", "OMP_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1", "MKL_NUM_THREADS": "1"}


def run_tests(code: str, gold: dict, timeout_s: float = 20.0) -> tuple[bool, bool, str]:
    """(passes the original MBPP tests, passes those and EvalPlus's, reason)."""
    nonce = secrets.token_hex(8)  # so the program's own output cannot pose as a result
    payload = json.dumps({"candidate": code, **gold, "cpu_s": math.ceil(timeout_s), "nonce": nonce})
    with tempfile.TemporaryDirectory() as tmp:
        try:
            proc = subprocess.run([sys.executable, "-s", "-P", "-c", _HARNESS], input=payload, capture_output=True,
                                  text=True, errors="replace", timeout=timeout_s, cwd=tmp,
                                  env={"PATH": os.environ.get("PATH", ""), **_CHILD_ENV})
            out = proc.stdout
            killed = proc.returncode in (-signal.SIGXCPU, -signal.SIGKILL)  # CPU limit
            reason = "timeout" if killed else f"exit{proc.returncode}"
        except subprocess.TimeoutExpired as e:
            out, reason = e.stdout or "", "timeout"
    if isinstance(out, bytes):
        out = out.decode(errors="replace")
    results = []
    for line in out.splitlines():
        try:
            r = json.loads(line)
        except json.JSONDecodeError:
            continue
        if isinstance(r, dict) and r.get("nonce") == nonce:
            results.append(r)
    final = next((r for r in reversed(results) if "passed" in r), None)
    if final is None:
        return any(r.get("base_passed") for r in results), False, reason
    return final["passed"] or any(r.get("base_passed") for r in results), final["passed"], final["reason"]
