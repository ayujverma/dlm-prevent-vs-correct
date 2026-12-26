import json
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

import pvc.run
from conftest import HELPFUL, MISLEADING, ToyTask
from pvc import analyze, pilot
from pvc.config import MEASURE_PROBLEMS, PROTOCOL, Thresholds
from test_branch import config

sys.path.insert(0, str(Path(__file__).parent.parent / "scripts"))
from power import simulate  # noqa: E402


@pytest.fixture
def toy_run(tmp_path, monkeypatch, toy):
    """`pvc.run` wired to the toy world. Returns the run's directory."""
    monkeypatch.setattr("pvc.run.load_task", lambda name, data_dir: ToyTask())
    monkeypatch.setattr("pvc.run.pool", lambda task, name: task.problems)
    monkeypatch.setattr("pvc.run.config_for", lambda name, mode: config(n_reference=4, n_select=2, n_heldout=2))
    monkeypatch.setattr("pvc.llada.LLaDA", lambda *a, **k: toy)

    def go(*extra, mode="smoke"):
        pvc.run.main(["--model-dir", "x", "--data-dir", "x", "--tasks", "gsm8k", "--out-dir", str(tmp_path), "--mode", mode,
                      *extra])
        return tmp_path / "gsm8k"

    return go


def without_times(records):
    return [{k: v for k, v in r.items() if k != "seconds"}
            | {"states": [{k: v for k, v in s.items() if k != "seconds"} for s in r["states"]]} for r in records]


def test_shards_cover_every_problem_once_and_resume_after_a_kill(toy_run):
    for i in range(2):
        out = toy_run("--shard", f"{i}/2")
    first = pvc.run.read_records(out)
    assert len({r["problem"] for r in first}) == len(first) == 5
    path = out / "problems-0of2.jsonl"
    path.write_text(path.read_text()[:-200])  # killed mid-write
    assert len(pvc.run.read_records(out)) == 4
    toy_run("--shard", "0/2")
    assert without_times(pvc.run.read_records(out)) == without_times(first)


def test_out_of_memory_halves_the_batch_until_it_fits(toy_run, toy, monkeypatch, capsys):
    real, fits = toy.logits, 4

    def small_gpu(x, start, end):
        if len(x) > fits:
            raise torch.OutOfMemoryError("CUDA out of memory")
        return real(x, start, end)

    monkeypatch.setattr(toy, "logits", small_gpu)
    out = toy_run("--max-rows", "16", "--limit", "2")
    assert "going on with 8 rows" in (said := capsys.readouterr().out) and "going on with 4 rows" in said
    monkeypatch.setattr(toy, "logits", real)
    small = without_times(pvc.run.read_records(out))
    (out / "problems-0of1.jsonl").unlink()
    toy_run("--limit", "2")
    assert small == without_times(pvc.run.read_records(out))
    fits = 3
    monkeypatch.setattr(toy, "logits", small_gpu)
    (out / "problems-0of1.jsonl").unlink()
    with pytest.raises(torch.OutOfMemoryError):
        toy_run("--limit", "2")


def test_refuses_to_mix_settings(toy_run):
    toy_run("--limit", "1")
    with pytest.raises(SystemExit, match="n_problems"):
        toy_run("--limit", "2")


def test_stops_at_the_time_limit_and_finishes_later(toy_run):
    out = toy_run("--max-minutes", "-1")
    assert pvc.run.read_records(out) == []
    toy_run()
    assert len(pvc.run.read_records(out)) == 5


def test_only_branch_mode_uses_measurement_problems():
    assert pvc.run.POOLS == {"smoke": "smoke", "timing": "smoke", "pilot": "pilot", "branch": "measure"}


def test_smoke_runs_are_never_analysed_as_results(toy_run):
    report = analyze.main([str(toy_run())])
    assert report["verdict"].startswith("NOT A RESULT") and "comparisons" not in report
    assert report["bookkeeping"]["states"] == {"branched": 5}


def as_protocol_run(out, n_problems):
    meta = json.loads((out / "meta.json").read_text())
    (out / "meta.json").write_text(json.dumps(meta | {"mode": "branch", "fingerprint": PROTOCOL["gsm8k"].fingerprint(),
                                                      "n_problems": n_problems}))


def test_unfinished_runs_are_not_analysed(toy_run):
    out = toy_run()
    as_protocol_run(out, MEASURE_PROBLEMS["gsm8k"])
    assert analyze.main([str(out)])["verdict"].startswith("NOT YET: 5 of 600")
    as_protocol_run(out, 5)  # a finished run on a subset is not the protocol's run either
    assert analyze.main([str(out)])["verdict"].startswith("NOT A RESULT")


def test_pipeline_finds_both_winners_in_the_toy_world(toy):
    task, cfg = ToyTask(60), config(n_reference=16, n_select=16, n_heldout=16)
    records = [pvc.run.run_problem(toy, p, task, cfg, True, 64) for p in task.problems]
    t = analyze.collect(records, cfg.n_select)
    effect = t.diff("redo").mean(1)
    favours_hold = np.array([p.prompt == str(MISLEADING) for p in task.problems])
    assert (effect[favours_hold] > 0).all() and (effect[~favours_hold] < 0).all()
    out = analyze.evaluate(t, "redo", Thresholds(min_tokens=60), n_boot=200)
    assert out["step1"]["passed"]
    # In the toy the guess is surer where committing helps, so uncertainty already names the winner.
    assert out["step2"]["models"]["uncertainty"]["winner_called"] > 0.8
    assert out["verdict"].startswith("STOP at step 2")
    text = analyze.summary("toy", {"verdict": out["verdict"], "bookkeeping": analyze.bookkeeping(records),
                                   "comparisons": {"redo": out}})
    assert "Not scored: + PIG (official code), + Measured Coupling (official code)." in text and "nan" not in text


@pytest.mark.parametrize("world,verdict", [
    ("chance", "STOP at step 1: which choice wins does not repeat"),
    ("one rule", "STOP at step 1: only the tokens that favour hold repeat"),
    ("sign unseen", "STOP at step 2"), ("reliability", "STOP at step 2"),
    ("hypothesis", "GO"), ("hypothesis, weak", "GO"),
])
def test_verdicts_in_worlds_with_a_known_truth(world, verdict):
    assert analyze.evaluate(simulate(np.random.default_rng(1), 900, world), n_boot=300)["verdict"].startswith(verdict)


def test_arms_that_rarely_differ_stop_the_study():
    t = simulate(np.random.default_rng(1), 900, "hypothesis")
    same = np.random.default_rng(0).random(t.arms["hold"].shape) < 0.8
    t.arms["redo"] = np.where(same, t.arms["hold"], t.arms["redo"])
    out = analyze.evaluate(t, n_boot=300)
    assert out["verdict"].startswith("STOP at step 1: the two choices end differently in only") and "step2" not in out


def test_too_little_data_is_inconclusive():
    assert analyze.evaluate(simulate(np.random.default_rng(1), 100, "hypothesis"))["verdict"].startswith("INCONCLUSIVE")


def test_baselines_join_the_comparison_only_when_every_token_is_scored(toy):
    task, cfg = ToyTask(6), config(n_reference=16, n_select=4, n_heldout=4)
    records = [pvc.run.run_problem(toy, p, task, cfg, True, 64) for p in task.problems]
    names = [f for m in ("pig", "measured_coupling") for f in analyze.MODELS[m] if f not in analyze.UNCERTAINTY]
    scored = {f"{s['key']}@{t['offset']}": dict.fromkeys(names, 1.0)
              for r in records for s in r["states"] for t in s["targets"]}
    assert set(names) <= set(analyze.collect(records, 4, scored).signals)
    scored.popitem()
    assert not set(names) & set(analyze.collect(records, 4, scored).signals)


def test_pair_auroc():
    score, h, c = np.array([1.0, 1.0, 2.0]), np.array([1.0, 0.0, 1.0]), np.array([0.0, 1.0, 0.0])
    assert analyze.pair_auroc(score, h, c) == 0.75  # ties count half
    rng = np.random.default_rng(0)
    score, h, c = rng.normal(size=30).round(1), rng.integers(0, 4, 30).astype(float), rng.integers(0, 4, 30).astype(float)
    a, b = np.repeat(score, h.astype(int)), np.repeat(score, c.astype(int))
    want = ((a[:, None] > b).mean() + (a[:, None] == b).mean() / 2)
    assert analyze.pair_auroc(score, h, c) == pytest.approx(want)
    twice = analyze.pair_auroc(score, h, c, np.vstack([np.ones(30), np.full(30, 2)]))
    assert twice == pytest.approx([want, want])


def test_fit_logistic_recovers_known_weights():
    rng = np.random.default_rng(0)
    X = np.column_stack([np.ones(4000), rng.normal(size=(4000, 2))])
    p = 1 / (1 + np.exp(-X @ [0.3, 1.0, -0.5]))
    h = rng.binomial(10, p).astype(float)
    assert analyze.fit_logistic(X, h, 10 - h, 1.0) == pytest.approx([0.3, 1.0, -0.5], abs=0.05)


def pilot_records(n, rate, n_uncertain, states=2):
    state = {"reference": {"rate": rate}, "n_uncertain": n_uncertain, "status": "in_band", "seconds": {"reference": 9.0}}
    return [{"problem": f"p{i}", "greedy_correct": i % 2 == 0, "seconds": 20.0, "states": [state] * states} for i in range(n)]


def test_pilot_predicts_tokens_and_drops_small_sets():
    s = pilot.summarize("gsm8k", pilot_records(40, 0.5, 5) + pilot_records(60, 1.0, 5), seconds_per_token=10.0)
    assert (s["open_states"], s["states"], s["always_right"]) == (80, 200, 120)
    assert s["predicted_tokens"] == 40 * 2 * 3 / 100 * 600 and s["keep"]  # at most 3 tokens per state
    assert s["predicted_gpu_hours"] == pytest.approx((600 * 20 + 1440 * 10) / 3600)
    assert not pilot.summarize("mbpp", pilot_records(20, 0.5, 5) + pilot_records(80, 0.0, 5))["keep"]


def test_pilot_writes_the_sets_the_main_run_follows(tmp_path):
    for name in ("gsm8k", "mbpp", "sudoku"):
        (tmp_path / name).mkdir()
        (tmp_path / name / "meta.json").write_text(json.dumps({"mode": "pilot", "fingerprint": PROTOCOL[name].fingerprint()}))
        rows = pilot_records(100, 0.5 if name != "mbpp" else 0.0, 3)
        (tmp_path / name / "problems-0of1.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    pilot.main([str(tmp_path)])
    assert json.loads((tmp_path / "sets.json").read_text())["kept"] == ["gsm8k", "sudoku"]
    path = tmp_path / "sudoku" / "problems-0of1.jsonl"
    path.write_text(path.read_text()[:-5])
    with pytest.raises(SystemExit, match="99 of 100"):
        pilot.main([str(tmp_path)])
