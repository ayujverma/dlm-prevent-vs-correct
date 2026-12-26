import math
import random
from itertools import product

import pytest
import torch

import pvc.branch as branch
from conftest import BAD, DEAF, GOOD, HELPFUL, MASK, MISLEADING, NEIGHBOURS, T, TARGET, W, ToyTask, p_neighbour, p_target
from pvc.branch import choose_targets, nearest, run_state, snapshot, token_values
from pvc.config import RunConfig
from pvc.tasks import Problem


def config(**kw):
    base = dict(gen_length=32, block_length=W, temperature=T, states_per_problem=1, max_snapshot_step=0,
                targets_per_state=1, n_reference=64, n_select=300, n_heldout=300, screen_lo=0.0, screen_hi=1.0)
    return RunConfig(**(base | kw))


def run(toy, world, arms=True, **kw):
    cfg = config(**kw)
    problem = Problem(f"toy/{world}", world, str(world), None)
    _, (state,) = snapshot(toy, [world], cfg, problem.key)
    return run_state(toy, state, problem, ToyTask(), cfg, arms)


def exact_success(world, seen_by_neighbours):
    """P(answer right) when i is redone last and neighbours saw `seen_by_neighbours` at i."""
    p = p_neighbour(world, seen_by_neighbours)
    total = 0.0
    for vals in product([0, 1], repeat=4):
        g = sum(vals)
        if g >= 3:
            total += p**g * (1 - p) ** (4 - g) * p_target(world, g, 4)
    return total


def bernoulli_kl(p, q):
    return p * math.log(p / q) + (1 - p) * math.log((1 - p) / (1 - q))


@pytest.mark.parametrize("world,early,winner", [(MISLEADING, BAD, "hold"), (HELPFUL, GOOD, "redo")])
def test_arms_match_exact_probabilities_and_oracle_influence_names_the_winner(toy, world, early, winner):
    t = run(toy, world)["targets"][0]
    assert t["value"] == early and t["neighbours"] == NEIGHBOURS
    rate = {}
    for arm, seen in (("hold", MASK), ("redo", early)):
        got = t["arms"][arm]["correct"]
        rate[arm], p = sum(got) / len(got), exact_success(world, seen)
        assert abs(rate[arm] - p) < 4 * (p * (1 - p) / len(got)) ** 0.5 + 1e-9
    assert max(rate, key=rate.get) == winner
    assert (t["signals"]["oracle_influence"] > 0) == (winner == "redo")


@pytest.mark.parametrize("world,early", [(MISLEADING, BAD), (HELPFUL, GOOD)])
def test_blind_influence_is_the_kl_shift_of_the_neighbours(toy, world, early):
    """At the sampling temperature the toy's probabilities are known exactly."""
    s = run(toy, world, n_select=2, n_heldout=2)["targets"][0]["signals"]
    want = 4 * bernoulli_kl(p_neighbour(world, early), p_neighbour(world, MASK))
    assert s["influence_sampled"] == pytest.approx(want, rel=1e-3)
    assert 0 < s["influence"] == pytest.approx(s["influence_block"], rel=1e-3)  # nobody else listens to i
    p = p_target(world, 0, 0)  # at temperature 1 the toy's p becomes p^T / (p^T + (1-p)^T)
    p = max(p, 1 - p) ** T / (p**T + (1 - p) ** T)
    assert s["reliability"] == pytest.approx(p, rel=1e-3) and s["early_confidence"] == pytest.approx(p, rel=1e-3)
    assert s["entropy"] == pytest.approx(-p * math.log(p) - (1 - p) * math.log(1 - p), rel=1e-3)
    assert s["margin"] == pytest.approx(math.log(p / (1 - p)), rel=1e-3)
    assert (s["offset"], s["position"], s["gap"]) == (TARGET, TARGET, TARGET - 3)  # 0..3 are the easy set


def test_blind_influence_never_uses_the_gold_answer(toy, monkeypatch):
    kw = dict(n_select=2, n_heldout=2, n_reference=16)
    a = run(toy, HELPFUL, **kw)["targets"][0]["signals"]
    monkeypatch.setattr(ToyTask, "grade", lambda self, answers, problem: [x == "wrong" for x in answers])
    b = run(toy, HELPFUL, **kw)["targets"][0]["signals"]
    assert a.pop("oracle_influence") * b.pop("oracle_influence") < 0  # the oracle flips with the answer key
    assert a == b


def test_arms_are_identical_when_neighbours_ignore_the_target(toy):
    t = run(toy, DEAF)["targets"][0]
    assert all(t["same_neighbours"]) and t["arms"]["hold"] == t["arms"]["redo"]
    assert t["greedy"]["hold"] == t["greedy"]["redo"]
    assert t["signals"]["influence"] < 1e-6 and abs(t["signals"]["oracle_influence"]) < 1e-6


def test_keep_arm_never_redoes_and_shares_the_redo_arms_neighbours(toy):
    t = run(toy, HELPFUL)["targets"][0]
    keep, redo = t["arms"]["keep"], t["arms"]["redo"]
    assert set(keep["final_value"]) == {t["value"]}
    assert set(redo["final_value"]) == {GOOD, BAD}
    assert keep["neighbours"] == redo["neighbours"]


def test_greedy_run_takes_the_likeliest_token_everywhere(toy):
    t = run(toy, HELPFUL, n_select=2, n_heldout=2)["targets"][0]
    # Alone the neighbours lean to BAD (0.4), and after seeing GOOD at i they are GOOD.
    assert t["greedy"]["hold"]["neighbours"] == [BAD] * 4 and not t["greedy"]["hold"]["correct"]
    assert t["greedy"]["redo"]["neighbours"] == [GOOD] * 4 and t["greedy"]["redo"]["correct"]


def test_arms_enter_the_continuation_with_equal_compute(toy, monkeypatch):
    seen = []
    real = branch.finish

    def spy(model, x, **kw):
        seen.append(((x[:, 1 : 1 + W] == MASK).sum(-1).tolist(), kw["steps"]))
        return real(model, x, **kw)

    monkeypatch.setattr(branch, "finish", spy)
    t = run(toy, MISLEADING, n_select=20, n_heldout=20)["targets"][0]
    masks, steps = seen[-1]  # one call, so one pass count for every row
    n_keep = 41  # 40 seeds and the greedy run
    assert set(masks[:-n_keep]) == {W - 4 - 4 - 1}  # hold and redo: easy set, neighbours and i are filled
    assert set(masks[-n_keep:]) == {W - 4 - 4 - 2}  # keep: one more token, committed in the pass others spend on i
    assert steps == 2 and t["block_passes"] == 5
    greedy_differs = t["greedy"]["hold"]["neighbours"] != t["greedy"]["redo"]["neighbours"]
    assert len(masks) == 41 + 40 - sum(t["same_neighbours"]) + greedy_differs + n_keep


def test_same_input_same_record(toy):
    def go():
        record = run(toy, HELPFUL, n_select=10, n_heldout=10)
        record.pop("seconds")
        return record

    assert go() == go()


def test_screening_uses_reference_rollouts_only(toy):
    record = run(toy, MISLEADING, screen_lo=0.99)
    assert record["status"] == "screened_out" and "targets" not in record


def test_pilot_stops_before_the_arms(toy):
    record = run(toy, MISLEADING, arms=False)
    assert record["status"] == "in_band" and record["n_uncertain"] == 5 and "targets" not in record


def test_a_state_without_uncertain_tokens_is_not_branched(toy):
    assert run(toy, MISLEADING, uncertain_below=0.1)["status"] == "no_uncertain_token"


def test_snapshot_replays_the_greedy_run(random_net):
    cfg = RunConfig(gen_length=64, block_length=32, states_per_problem=2)
    prompt = [1, 2, 3]
    ids, states = snapshot(random_net, prompt, cfg, "p0")
    assert states and len({s.block for s in states}) == len(states)
    for s in states:
        again = branch.finish(random_net, s.x[None], prompt_len=3, block=s.block, steps=8 - s.step, block_length=32,
                              tokens_per_step=4)
        assert again == [ids]


def test_choose_targets_covers_confidence_strata():
    conf = [j / 10 for j in range(10)]
    for seed in range(20):
        a, b, c = choose_targets(conf, list(range(10)), 3, random.Random(seed))
        assert a <= 2 and 3 <= b <= 6 and c >= 7
    assert choose_targets(conf, [4], 3, random.Random(0)) == [4]


def test_nearest_and_token_values():
    assert nearest(8, [0, 6, 7, 8, 9, 10, 15], 4) == [6, 7, 9, 10]
    v = token_values([[1], [1], [2], [2]], [True, True, False, False], 0)
    assert v == {1: pytest.approx(0.25), 2: pytest.approx(-0.25)}


def test_measured_drops_are_signed_from_before_to_after():
    old, new = torch.tensor([[2.0, 0.0, -torch.inf]]), torch.tensor([[5.0, 0.0, -torch.inf]])
    drops = branch.measured_drops(old, new, [0])
    assert drops["margin_drop"] == pytest.approx(-3.0) and drops["entropy_drop"] > 0  # i supports its neighbour
