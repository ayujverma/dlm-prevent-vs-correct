from itertools import product

import pytest
import torch

import pvc.branch as branch
from conftest import BAD, DEAF, GOOD, HELPFUL, MASK, MISLEADING, NEIGHBOURS, T, TARGET, W, p_neighbour, p_target
from pvc.branch import choose_targets, nearest, run_state, snapshot, token_values
from pvc.config import RunConfig


def config(**kw):
    base = dict(gen_length=32, block_length=W, temperature=T, states_per_problem=1, max_snapshot_step=0,
                targets_per_state=1, n_reference=64, n_select=300, n_heldout=300, n_keep=100, screen_lo=0.0,
                screen_hi=1.0)
    return RunConfig(**(base | kw))


def run(toy, world, **kw):
    cfg = config(**kw)
    _, (state,) = snapshot(toy, [world], cfg, f"toy/{world}")
    record = run_state(toy, state, "1", cfg)
    return record, record["targets"][0]


def exact_success(world, seen_by_neighbours):
    """P(answer right) when i is redone last and neighbours saw `seen_by_neighbours` at i."""
    p = p_neighbour(world, seen_by_neighbours)
    total = 0.0
    for vals in product([0, 1], repeat=4):
        g = sum(vals)
        if g >= 3:
            total += p**g * (1 - p) ** (4 - g) * p_target(world, g, 4)
    return total


@pytest.mark.parametrize("world,early,winner", [(MISLEADING, BAD, "hold"), (HELPFUL, GOOD, "commit")])
def test_arms_match_exact_probabilities_and_signed_influence_names_the_winner(toy, world, early, winner):
    _, t = run(toy, world)
    assert t["early"] == early and t["neighbours"] == NEIGHBOURS
    rate = {}
    for arm, seen in (("hold", MASK), ("commit", early)):
        got = t["arms"][arm]["correct"]
        rate[arm], p = sum(got) / len(got), exact_success(world, seen)
        assert abs(rate[arm] - p) < 4 * (p * (1 - p) / len(got)) ** 0.5 + 1e-9
    assert max(rate, key=rate.get) == winner
    s = t["signals"]
    assert (s["signed_influence_gold"] > 0) == (winner == "commit")
    assert s["resolvability"] > 0 and s["shift"] > 0


def test_arms_are_identical_when_neighbours_ignore_the_target(toy):
    _, t = run(toy, DEAF)
    assert not any(t["diverged"])
    assert t["arms"]["hold"] == t["arms"]["commit"]
    assert abs(t["signals"]["signed_influence_gold"]) < 1e-6 and abs(t["signals"]["pig_out"]) < 1e-5


def test_keep_arm_never_redoes_and_shares_the_commit_arms_neighbours(toy):
    _, t = run(toy, HELPFUL)
    keep, commit = t["arms"]["keep"], t["arms"]["commit"]
    assert set(keep["final_value"]) == {t["early"]}
    assert set(commit["final_value"]) == {GOOD, BAD}
    assert keep["neighbours"] == commit["neighbours"][: len(keep["neighbours"])]


def test_arms_enter_the_continuation_with_equal_compute(toy, monkeypatch):
    seen = []
    real = branch.finish

    def spy(model, x, **kw):
        seen.append(((x[:, 1 : 1 + W] == MASK).sum(-1).tolist(), kw["steps"]))
        return real(model, x, **kw)

    monkeypatch.setattr(branch, "finish", spy)
    cfg = config(n_select=20, n_heldout=20, n_keep=10)
    _, t = run(toy, MISLEADING, n_select=20, n_heldout=20, n_keep=10)
    masks, steps = seen[-1]  # one call, so one pass count for every row
    n_keep = cfg.n_keep
    assert set(masks[:-n_keep]) == {W - 4 - 4 - 1}  # hold and commit: easy set, neighbours and i are filled
    assert set(masks[-n_keep:]) == {W - 4 - 4 - 2}  # keep: one more token, committed in the pass others spend on i
    assert steps == 2 and t["block_passes"] == 5
    assert len(masks) == 40 + sum(t["diverged"]) + n_keep


def test_same_input_same_record(toy):
    assert run(toy, HELPFUL, n_select=10, n_heldout=10, n_keep=5) == run(toy, HELPFUL, n_select=10, n_heldout=10,
                                                                        n_keep=5)


def test_screening_uses_reference_rollouts_only(toy):
    cfg = config(screen_lo=0.99)
    _, (state,) = snapshot(toy, [MISLEADING], cfg, "toy")
    record = run_state(toy, state, "1", cfg)
    assert record["status"] == "screened_out" and "targets" not in record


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
    import random

    conf = [j / 10 for j in range(10)]
    for seed in range(20):
        a, b, c = choose_targets(conf, list(range(10)), 3, random.Random(seed))
        assert a <= 2 and 3 <= b <= 6 and c >= 7
    assert choose_targets(conf, [4], 3, random.Random(0)) == [4]


def test_nearest_and_token_values():
    assert nearest(8, [0, 6, 7, 8, 9, 10, 15], 4) == [6, 7, 9, 10]
    v = token_values([[1], [1], [2], [2]], [True, True, False, False], 0)
    assert v == {1: pytest.approx(0.25), 2: pytest.approx(-0.25)}
