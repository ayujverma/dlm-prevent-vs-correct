import copy
import json

import numpy as np
import pytest

import pvc.run
from conftest import ToyTask
from pvc import smoke
from pvc.config import RunConfig
from pvc.tasks import Problem
from test_branch import config

SMALL = dict(n_reference=4, n_select=2, n_heldout=2)


@pytest.fixture
def records(toy, monkeypatch):
    monkeypatch.setattr(smoke, "config_for", lambda name, mode: config(**SMALL))
    task = ToyTask(4)
    return [pvc.run.run_problem(toy, p, task, config(**SMALL), True, 64) for p in task.problems]


def results(checks):
    return [ok for _, ok, _ in checks]


def test_two_runs_must_match_exactly_but_not_in_time(records):
    again = copy.deepcopy(records)
    again[0]["seconds"] = again[0]["states"][0]["seconds"]["arms"] = 99.0
    assert results(smoke.check_runs("toy", records, again, 4)) == [True, True, True]
    again[0]["states"][0]["targets"][0]["signals"]["influence"] += 1e-9
    assert results(smoke.check_runs("toy", records, again, 4)) == [True, False, True]
    assert results(smoke.check_runs("toy", records, records[:3], 4)) == [False, False, True]


def test_arms_that_leak_are_caught(records):
    broken = copy.deepcopy(records)
    t = broken[0]["states"][0]["targets"][0]
    t["arms"]["keep"]["final_value"][0] = -1  # the kept token was changed
    assert results(smoke.check_runs("toy", broken, broken, 4)) == [True, True, False]


def test_our_greedy_decoder_matches_llada_generate(official, random_net, monkeypatch, tmp_path):
    """The released generate.py itself, on a random transformer."""
    task = ToyTask(0)
    task.problems = [Problem(f"p/{i}", i, " ".join(str((7 * i + j) % 29) for j in range(5 + i)), None) for i in range(6)]
    cfg = RunConfig(gen_length=96)
    monkeypatch.setattr(smoke, "load_task", lambda name, data_dir: task)
    monkeypatch.setattr(smoke, "pool", lambda task, name: task.problems)
    monkeypatch.setattr(smoke, "PROTOCOL", {"gsm8k": cfg})
    smoke.run_official_decoder(random_net, "x", official, tmp_path, tasks=["gsm8k"])
    ours = [pvc.run.run_problem(random_net, p, task, RunConfig(gen_length=96, states_per_problem=1, targets_per_state=1,
                                                               **SMALL), False, 64) for p in task.problems]
    (name, ok, detail), = smoke.check_official_decoder("gsm8k", ours, tmp_path / "gsm8k.json")
    assert ok and detail == "6 of 6 outputs identical, same verdict on 6"
    ours[0]["greedy_ids"] = ours[1]["greedy_ids"] = [0]
    assert smoke.check_official_decoder("gsm8k", ours, tmp_path / "gsm8k.json")[0][1] is False


def test_baselines_are_compared_with_direct_measurements(records, tmp_path):
    rng = np.random.default_rng(0)
    records = [copy.deepcopy(r) | {"problem": f"{r['problem']}-{k}"} for r in records for k in range(10)]
    rows = []
    for n, r in enumerate(records):
        state = r["states"][0]
        state["key"] = f"s{n}"
        state["targets"][0]["checks"] = {"margin_drop": (drop := rng.normal()), "entropy_drop": -drop, "same_guess": True}
        rows.append({"key": state["key"], "targets": {str(state["targets"][0]["offset"]): {
            "mc_out": drop + 0.1 * rng.normal(), "pig_out": -drop + rng.normal()}}})
    (tmp_path / "toy").mkdir()
    path = tmp_path / "toy" / "baselines-0of1.jsonl"
    path.write_text("".join(json.dumps(r) + "\n" for r in rows))
    assert results(smoke.check_baselines({"toy": records}, tmp_path)) == [True, True, None]
    for r in rows:
        r["targets"] = {k: v | {"mc_out": -v["mc_out"]} for k, v in r["targets"].items()}
    path.write_text("".join(json.dumps(r) + "\n" for r in rows[1:]))
    assert results(smoke.check_baselines({"toy": records}, tmp_path)) == [False, False, None]  # one missing, sign flipped
