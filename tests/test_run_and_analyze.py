import json
import sys
from pathlib import Path

import numpy as np
import pytest

import pvc.run
from conftest import HELPFUL, MISLEADING
from pvc import analyze
from pvc.config import RunConfig, Thresholds
from test_branch import config

sys.path.insert(0, str(Path(__file__).parent.parent / "scripts"))
from power import simulate  # noqa: E402


@pytest.fixture
def toy_run(tmp_path, monkeypatch, toy):
    """`pvc.run` wired to the toy world: question = world id, so half the problems favour each arm."""
    data = tmp_path / "test.jsonl"
    data.write_text("".join(json.dumps({"question": str([MISLEADING, HELPFUL][i % 2]), "answer": "#### 1"}) + "\n"
                            for i in range(610)))
    monkeypatch.setattr("pvc.gsm8k.Problem.prompt", property(lambda self: self.question))
    monkeypatch.setattr("pvc.llada.LLaDA", lambda *a, **k: toy)
    monkeypatch.setitem(pvc.run.MODES, "smoke",
                        (config(n_reference=4, n_select=2, n_heldout=2, n_keep=2), "reserve", 5))
    out = tmp_path / "out"

    def go(*extra):
        pvc.run.main(["--model-dir", "x", "--gsm8k", str(data), "--out-dir", str(out), "--mode", "smoke", *extra])
        return out

    return go


def lines(out):
    return [json.loads(line) for p in sorted(out.glob("problems-*.jsonl")) for line in p.read_text().splitlines()]


def test_shards_cover_every_problem_once_and_resume_after_a_kill(toy_run):
    for i in range(2):
        out = toy_run("--shard", f"{i}/2")
    first = lines(out)
    assert len({r["problem"] for r in first}) == len(first) == 5
    path = out / "problems-0of2.jsonl"
    path.write_text(path.read_text()[:-200])  # killed mid-write
    toy_run("--shard", "0/2")
    again = lines(out)
    strip = lambda rs: [{k: v for k, v in r.items() if k != "seconds"} for r in rs]  # noqa: E731
    assert strip(again) == strip(first)


def test_refuses_to_mix_settings(toy_run):
    toy_run("--n-problems", "1")
    with pytest.raises(SystemExit, match="n_problems"):
        toy_run("--n-problems", "2")


def test_smoke_runs_are_never_analysed_as_results(toy_run):
    out = toy_run()
    analyze.main([str(out)])
    report = json.loads((out / "report.json").read_text())
    assert report["verdict"].startswith("NOT A RESULT") and "step1" not in report
    assert report["bookkeeping"]["states"] == {"branched": 5}


def test_unfinished_runs_are_not_analysed(toy_run):
    out = toy_run()
    meta = json.loads((out / "meta.json").read_text())
    meta |= {"fingerprint": RunConfig().fingerprint(), "pool": "measure", "n_problems": 6}
    (out / "meta.json").write_text(json.dumps(meta))
    analyze.main([str(out)])
    report = json.loads((out / "report.json").read_text())
    assert report["verdict"].startswith("NOT YET: 5 of 6") and "step1" not in report


def test_pipeline_finds_both_winners_in_the_toy_world(toy):
    from pvc.gsm8k import Problem

    cfg = config(n_reference=16, n_select=16, n_heldout=16, n_keep=8)
    records = []
    for n in range(40):
        p = Problem(n, str([MISLEADING, HELPFUL][n % 2]), "1")
        states = pvc.run.snapshot(toy, [int(p.question)], cfg, f"p{n}")[1]
        records.append({"problem": n, "states": [pvc.run.run_state(toy, s, "1", cfg) for s in states]})
    t = analyze.collect(records, cfg.n_select)
    assert (t.select[::2] > 0).all() and (t.select[1::2] < 0).all()
    out = analyze.evaluate(t, Thresholds(min_tokens=40, min_decided_tokens=40), n_boot=200)
    assert out["step2"]["passed"] and out["step3"]["auroc"]["signed_gold"] == 1.0


@pytest.mark.parametrize("kw,verdict", [
    (dict(sd=0.0), "STOP at step 1"),
    (dict(sd=0.0, shift=0.2), "STOP at step 1"),  # one arm wins everywhere: no choice to make
    (dict(sd=0.15), "Steps 1-2 PASS. Step 3 FAIL"),
    (dict(sd=0.15, signal=0.7), "Steps 1-3 PASS"),
])
def test_verdicts_on_simulated_effects(kw, verdict):
    t = simulate(np.random.default_rng(1), 800, **kw)
    assert analyze.evaluate(t, n_boot=300)["verdict"].startswith(verdict)


def test_too_little_data_is_inconclusive():
    t = simulate(np.random.default_rng(1), 100, sd=0.2)
    assert analyze.evaluate(t)["verdict"].startswith("INCONCLUSIVE")


def test_only_measure_mode_uses_measurement_problems():
    assert {m: pool for m, (_, pool, _) in pvc.run.MODES.items()} == {
        "smoke": "reserve", "timing": "reserve", "measure": "measure"}


def test_auroc_counts_ties_as_half():
    assert analyze.auroc(np.array([1.0, 1.0, 2.0]), np.array([True, False, True])) == 0.75
