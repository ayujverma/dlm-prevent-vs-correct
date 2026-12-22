import json

import pytest

from pvc.gsm8k import extract, is_correct, load, split


@pytest.mark.parametrize("text,answer", [
    ("so 3 + 4 = 7\n#### 7", "7"), ("#### 1,234.50", "1234.5"), ("#### $18", "18"), ("#### 100", "100"),
    (r"thus \boxed{42} apples, 3 left", "42"), ("Final Answer: 12 dollars", "12"), ("we get 5 then 6.", "6"),
    ("no number", None), ("Answer: none, 8", "8"),
])
def test_extract(text, answer):
    assert extract(text) == answer


def test_is_correct():
    assert is_correct("7", "7") and is_correct("7", "7.0")
    assert not is_correct("8", "7") and not is_correct(None, "7")


def test_split_is_fixed_and_disjoint(tmp_path):
    path = tmp_path / "test.jsonl"
    path.write_text("".join(json.dumps({"question": f"q{i}", "answer": f"work\n#### 1,{i:03d}"}) + "\n"
                            for i in range(1000)))
    problems = load(path)
    assert problems[7].gold == "1007"
    measure, reserve = split(problems, "measure"), split(problems[::-1], "reserve")
    assert len(measure) == 600 and len(reserve) == 400
    assert not {p.index for p in measure} & {p.index for p in reserve}
