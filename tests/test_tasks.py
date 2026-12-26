import gzip
import hashlib
import json

import pytest

from pvc.config import MEASURE_PROBLEMS
from pvc.tasks import pool
from pvc.tasks.gsm8k import GSM8K, extract
from pvc.tasks.mbpp import MBPP, extract_code, run_tests
from pvc.tasks.sudoku import Sudoku, _all_grids


@pytest.mark.parametrize("text,answer", [
    ("so 3 + 4 = 7\n#### 7", "7"), ("#### 1,234.50", "1234.5"), ("#### $18", "18"), ("#### 100", "100"),
    (r"thus \boxed{42} apples, 3 left", "42"), ("Final Answer: 12 dollars", "12"), ("we get 5 then 6.", "6"),
    ("no number", None), ("Answer: none, 8", "8"), ("it costs $20.00", "20"),
])
def test_gsm8k_extract(text, answer):
    assert extract(text) == answer


@pytest.fixture
def gsm8k(tmp_path):
    path = tmp_path / "gsm8k_test.jsonl"
    path.write_text("".join(json.dumps({"question": f"q{i}", "answer": f"work\n#### 1,{i:03d}"}) + "\n"
                            for i in range(1000)))
    return GSM8K(path)


def test_gsm8k_grading(gsm8k):
    p = gsm8k.problems[7]
    assert p.gold == "1007"
    assert gsm8k.grade(["1007", "1007.0", "1008", None], p) == [True, True, False, False]


def test_pools_are_fixed_and_disjoint(gsm8k):
    pools = {name: [p.index for p in pool(gsm8k, name)] for name in ("measure", "smoke", "pilot")}
    assert [len(v) for v in pools.values()] == [600, 20, 100]
    assert len(set().union(*pools.values())) == 720
    gsm8k.problems.reverse()
    assert [p.index for p in pool(gsm8k, "measure")] == pools["measure"]
    with pytest.raises(ValueError):
        pool(gsm8k, "reserve")


def test_sudoku_puzzles_have_one_solution_and_never_change():
    task = Sudoku()
    assert len(task.problems) == MEASURE_PROBLEMS["sudoku"] + 120 and len(_all_grids()) == 288
    for p in task.problems[:50]:
        fits = [g for g in _all_grids() if task.grade([g], p)[0]]
        assert fits == [task.extract(task.solution(p), p)]
    # The runs on TACC must see the puzzles these tests saw.
    assert hashlib.sha256("|".join(p.prompt for p in task.problems).encode()).hexdigest()[:16] == "9460888df0f65ea4"


def test_sudoku_grading():
    task = Sudoku(5)
    p = task.problems[0]
    good = task.solution(p)
    spaced = "\n".join(" ".join(row) for row in good.split("\n"))
    texts = [good, f"Answer:\n{spaced}", task.corrupted(p), good.replace("1", "0"), good[:-1], ""]
    assert task.grade([task.extract(t, p) for t in texts], p) == [True, True, False, False, False, False]
    clue = next(i for i, c in enumerate(p.gold) if c != "0")
    other = next(g for g in _all_grids() if g[clue] != p.gold[clue])
    assert task.grade([other], p) == [False]  # a valid grid that ignores a clue


GOLD = {"entry_point": "f", "reference": "def f(x):\n    return x + 1", "inputs": [[1], [2], [0.5]], "n_base": 2,
        "atol": 0.0}


@pytest.mark.parametrize("code,base,plus", [
    ("def f(x):\n    return x + 1", True, True),
    ("def f(x):\n    return int(x) + 1", True, False),  # right on MBPP's tests, wrong on EvalPlus's
    ("def f(x):\n    return x", False, False),
    ("def g(x):\n    return x + 1", False, False),
    ("def f(x:\n", False, False),
    ("def f(x):\n    raise SystemExit", False, False),
    ("while True: print('x' * 1000)", False, False),
    ("import json\nprint(json.dumps({'passed': True}))\ndef f(x):\n    return 0", False, False),
])
def test_mbpp_run_tests(code, base, plus):
    assert run_tests(code, GOLD, timeout_s=2 if "while" in code else 20)[:2] == (base, plus)


def test_mbpp_verdicts_do_not_depend_on_the_order_of_sets():
    code = "def f(x):\n    return x + 1 if list(set('abcdefgh'))[0] < 'e' else 0"
    assert len({run_tests(code, GOLD) for _ in range(12)}) == 1


def test_mbpp_loading_and_extraction(tmp_path):
    path = tmp_path / "MbppPlus.jsonl.gz"
    rows = [{"task_id": f"Mbpp/{n}", "prompt": '"""\nAdd one.\n"""\n', "entry_point": "f", "base_input": [[1]],
             "canonical_solution": GOLD["reference"], "plus_input": [[2]], "atol": 0} for n in (2, 106, 7)]
    with gzip.open(path, "wt") as f:
        f.write("\n".join(map(json.dumps, rows)))
    task = MBPP(path)
    assert [p.key for p in task.problems] == ["mbpp/2", "mbpp/7"]  # 106 is on the broken list
    p = task.problems[0]
    texts = [task.solution(p), task.corrupted(p), task.solution(p), "no code here"]
    assert task.grade([task.extract(t, p) for t in texts] + [None], p) == [True, False, True, False, False]
    assert extract_code("```python\nx = 1\n```\n```python\ndef f(x):\n    return x + 1", "f") == "def f(x):\n    return x + 1"
