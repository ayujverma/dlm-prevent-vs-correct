"""From one saved state: pick uncertain tokens, measure signals, and run the arms.

Pass 1 is shared and greedy: commit the `tokens_per_step` most confident tokens (the easy set E). Then, for an
uncertain position i with early value v (the model's top guess in pass 1) and its nearest masked neighbours N:

  pass   hold                       redo (commit, then redo)      keep (commit and keep)
  1      commit E                   commit E and i = v            commit E and i = v
  2      sample N (i is masked)     sample N (sees v)             same as redo
  3      sample i given N           remask i, sample i given N    keep v, commit one other token
  4+     decode to the end with the same number of passes in every arm

Hold and redo differ in one thing only: whether N saw v. If N comes out identical in both, they are in the same
state with the same noise, so the continuation is run once and used for both.
"""

from __future__ import annotations

import random
import time
from collections import Counter
from dataclasses import dataclass

import torch

from pvc.config import RunConfig
from pvc.decode import Model, Step, block_logits, commit_top, finish, noise_rows, pick, stable_seed, steps_for
from pvc.tasks.base import Problem, Task

ARMS = ("hold", "redo", "keep")


@dataclass(frozen=True)
class State:
    key: str
    block: int
    step: int
    prompt_len: int
    content_end: int  # absolute index of the first EOS in the greedy trajectory
    x: torch.Tensor  # [L]


def snapshot(model: Model, prompt_ids: list[int], cfg: RunConfig, key: str) -> tuple[list[int], list[State]]:
    """Greedy decode, then pick `states_per_problem` states from different blocks at random."""
    x = torch.full((1, len(prompt_ids) + cfg.gen_length), model.mask_id, dtype=torch.long, device=model.device)
    x[0, : len(prompt_ids)] = torch.tensor(prompt_ids, device=model.device)
    trace: list[Step] = []
    ids = finish(model, x, prompt_len=len(prompt_ids), block=0, block_length=cfg.block_length,
                 steps=steps_for(cfg.block_length, cfg.tokens_per_step), tokens_per_step=cfg.tokens_per_step,
                 on_step=trace.append)[0]
    content_end = len(prompt_ids) + len(ids)
    by_block: dict[int, list[Step]] = {}
    for t in trace:
        if t.step > cfg.max_snapshot_step:
            continue
        start = len(prompt_ids) + t.block * cfg.block_length
        window = t.x[start : min(start + cfg.block_length, content_end)]
        if int((window == model.mask_id).sum()) >= cfg.min_masked:
            by_block.setdefault(t.block, []).append(t)
    rng = random.Random(stable_seed(cfg.master_seed, key, "snapshot"))
    blocks = sorted(rng.sample(sorted(by_block), min(cfg.states_per_problem, len(by_block))))
    chosen = [rng.choice(by_block[b]) for b in blocks]
    return ids, [State(f"{key}/b{t.block}s{t.step}", t.block, t.step, len(prompt_ids), content_end, t.x)
                 for t in chosen]


def choose_targets(conf: list[float], candidates: list[int], n: int, rng: random.Random) -> list[int]:
    """One random position from each confidence stratum, so confidence itself varies across targets."""
    ranked = sorted(candidates, key=lambda i: (conf[i], i))
    n = min(n, len(ranked))
    edges = [round(j * len(ranked) / n) for j in range(n + 1)] if n else [0]
    return [rng.choice(ranked[lo:hi]) for lo, hi in zip(edges, edges[1:])]


def nearest(target: int, pool: list[int], n: int) -> list[int]:
    return sorted(sorted((j for j in pool if j != target), key=lambda j: (abs(j - target), j))[:n])


def token_values(rollouts: list[list[int]], good: list[bool], position: int, prior: float = 2.0) -> dict[int, float]:
    """For each token seen at `position`: P(good | token) - P(good), shrunk to 0 by `prior` pseudo-rollouts."""
    base = sum(good) / len(good)
    seen: Counter[int] = Counter()
    wins: Counter[int] = Counter()
    for ids, g in zip(rollouts, good):
        seen[ids[position]] += 1
        wins[ids[position]] += g
    return {t: (wins[t] + prior * base) / (seen[t] + prior) - base for t in seen}


def _entropy(logits: torch.Tensor) -> torch.Tensor:
    logp = logits.log_softmax(-1)
    return -(logp.exp() * logp.masked_fill(logp.isinf(), 0)).sum(-1)


def _kl(new: torch.Tensor, old: torch.Tensor, temperature: float = 1.0) -> torch.Tensor:
    """KL(new || old) in nats per row, from logits. The mask token is ruled out in both and adds nothing."""
    p, q = (new / temperature).log_softmax(-1), (old / temperature).log_softmax(-1)
    return (p.exp() * (p - q).masked_fill(p.isinf(), 0)).sum(-1).clamp_min(0)


def measure_signals(early: torch.Tensor, base: torch.Tensor, seen: torch.Tensor, i: int, value: int,
                    neighbours: list[int], masked: list[int], temperature: float,
                    values: list[dict[int, float]]) -> dict[str, float]:
    """Signals for target i from three sets of [W, V] block logits.

    early: pass 1. base: the easy set is committed. seen: the easy set and i = value are committed.
    values[k] scores each token at neighbour k by how often rollouts with it end right (see `token_values`).
    """
    n = torch.tensor(neighbours, device=base.device)
    others = torch.tensor([j for j in masked if j != i], device=base.device)
    top2 = base[i].log_softmax(-1).topk(2).values
    committed = [j for j in range(-1, len(base)) if j not in masked]  # -1: the token before the block
    out = {
        "entropy": float(_entropy(base[i])),
        "margin": float(top2[0] - top2[1]),
        "reliability": float(base[i].softmax(-1)[value]),  # probability of the early value v
        "early_entropy": float(_entropy(early[i])),
        "early_confidence": float(early[i].softmax(-1)[value]),
        "offset": float(i),
        "gap": float(min(abs(j - i) for j in committed)),
        # Blind influence: how far one look at i = v moves the predictions of the tokens filled next.
        "influence": float(_kl(seen[n], base[n]).sum()),
        "influence_block": float(_kl(seen[others], base[others]).sum()),
        "influence_sampled": float(_kl(seen[n], base[n], temperature).sum()),
    }
    # Oracle influence: does that look move them toward tokens of rollouts that end right? Uses the gold answer.
    p0, p1 = (base[n] / temperature).softmax(-1), (seen[n] / temperature).softmax(-1)
    out["oracle_influence"] = sum(w * float(p1[k, t] - p0[k, t]) for k, tokens in enumerate(values)
                                  for t, w in tokens.items())
    return out


def measured_drops(base: torch.Tensor, seen: torch.Tensor, neighbours: list[int]) -> dict[str, float]:
    """How much i = v lowers the neighbours' entropy and top-token log-odds, summed.

    PIG estimates the first and Measured Coupling measures the second. The baselines use their authors' code
    (see pvc.baselines); these two numbers only check that it is wired up right.
    """
    old, new = base[neighbours], seen[neighbours]
    top = old.argmax(-1, keepdim=True)

    def log_odds(logits: torch.Tensor) -> torch.Tensor:
        return logits.gather(-1, top)[:, 0] - logits.scatter(-1, top, -torch.inf).amax(-1)

    return {"entropy_drop": float((_entropy(old) - _entropy(new)).sum()),
            "margin_drop": float((log_odds(old) - log_odds(new)).sum())}


@torch.no_grad()
def run_state(model: Model, state: State, problem: Problem, task: Task, cfg: RunConfig, arms: bool = True,
              max_rows: int = 64) -> dict:
    """Reference rollouts and screening, then signals and all arms. `arms=False` stops after the screening."""
    W, k = cfg.block_length, cfg.tokens_per_step
    start = state.prompt_len + state.block * W
    end = start + W

    def decode_rows(x: torch.Tensor, steps: int, keys: list[tuple | None]) -> tuple[list, list, list]:
        ids = finish(model, x, prompt_len=state.prompt_len, block=state.block, steps=steps, block_length=W,
                     tokens_per_step=k, temperature=cfg.temperature, noise_keys=keys, max_rows=max_rows)
        answers = [task.extract(model.decode(r), problem) for r in ids]
        return ids, answers, [bool(g) for g in task.grade(answers, problem)]

    # Pass 1: the easy set, shared by every arm.
    clock = time.perf_counter()
    early = block_logits(model, state.x[None], start, end)
    tok, conf = pick(early, 1.0, None)
    x_easy = commit_top(state.x[None], start, tok, conf, torch.tensor([k], device=model.device), model.mask_id)[0]
    top, top_conf = tok[0].tolist(), conf[0].tolist()
    masked = [j for j in range(W) if x_easy[start + j] == model.mask_id]
    easy = [j for j in range(W) if state.x[start + j] == model.mask_id and j not in masked]
    content = [j for j in masked if start + j < state.content_end]
    uncertain = [j for j in content if top_conf[j] < cfg.uncertain_below and top[j] not in model.eos_ids]
    record: dict = {"key": state.key, "block": state.block, "step": state.step, "prompt_len": state.prompt_len,
                    "content_end": state.content_end, "x": state.x.tolist(), "easy": [[j, top[j]] for j in easy],
                    "n_uncertain": len(uncertain)}

    # Reference rollouts: ordinary decoding from here. Used for screening and for right/wrong token values.
    keys = [(cfg.master_seed, state.key, "reference", s) for s in range(cfg.n_reference)]
    ref_ids, answers, correct = decode_rows(x_easy.expand(cfg.n_reference, -1), steps_for(len(masked), k), keys)
    rate = sum(correct) / len(correct)
    offset = start - state.prompt_len
    ref_block = [(r + [model.eos_ids[0]] * (offset + W))[offset : offset + W] for r in ref_ids]
    record["reference"] = {"answers": answers, "correct": correct, "rate": rate, "block_ids": ref_block}
    record["seconds"] = {"reference": time.perf_counter() - clock}
    if not cfg.screen_lo <= rate <= cfg.screen_hi:
        return record | {"status": "screened_out"}
    if not uncertain:
        return record | {"status": "no_uncertain_token"}
    if not arms:
        return record | {"status": "in_band"}

    # The first forward passes of the arms also give the signals: x_easy (hold) and x_easy with i = v (redo, keep).
    clock = time.perf_counter()
    targets = choose_targets(top_conf, uncertain, cfg.targets_per_state,
                             random.Random(stable_seed(cfg.master_seed, state.key, "targets")))
    probes = x_easy.repeat(len(targets) + 1, 1)
    for t, i in enumerate(targets):
        probes[t + 1, start + i] = top[i]
    base, *seen = block_logits(model, probes, start, end, max_rows)
    record["targets"] = []
    for i, after_i in zip(targets, seen):
        hood = nearest(i, content, cfg.n_neighbours)
        values = [token_values(ref_block, correct, j) for j in hood]
        signals = measure_signals(early[0], base, after_i, i, top[i], hood, masked, cfg.temperature, values)
        signals["position"] = float(offset + i)
        n_after = len(masked) - cfg.n_neighbours - 1  # masks left in the block after pass 3 (hold and redo)
        target = {"offset": i, "value": top[i], "neighbours": hood, "signals": signals,
                  "checks": measured_drops(base, after_i, hood) | {"same_guess": int(base[i].argmax()) == top[i]}}
        record["targets"].append(target | _run_arms(model, state.key, x_easy, start, i, top[i], hood, base, after_i,
                                                    n_after, cfg, max_rows, decode_rows))
    record["seconds"]["arms"] = time.perf_counter() - clock
    return record | {"status": "branched"}


def _run_arms(model, state_key, x_easy, start, i, value, hood, base, seen, n_after, cfg, max_rows, decode_rows) -> dict:
    """Every arm on every seed, plus one greedy run per arm (seed None)."""
    W, T = cfg.block_length, cfg.temperature
    idx = torch.tensor(hood, device=model.device)
    keys = [(cfg.master_seed, state_key, "branch", i, s) for s in range(cfg.n_seeds)] + [None]
    R = len(keys)

    # Pass 2. An arm's input is the same for every seed, so its one forward pass above serves them all.
    noise = noise_rows(model, W, keys, "pass2")[:, idx]
    fill = {"hold": pick(base[idx].expand(R, -1, -1), T, noise)[0], "redo": pick(seen[idx].expand(R, -1, -1), T, noise)[0]}
    fill["keep"] = fill["redo"]
    same = (fill["hold"] == fill["redo"]).all(-1).tolist()

    # Pass 3. Redo is only run where its neighbours differ from hold's.
    plan = [(arm, r) for arm in ARMS for r in range(R) if not (arm == "redo" and same[r])]
    x = x_easy.repeat(len(plan), 1)
    keep = torch.tensor([arm == "keep" for arm, _ in plan], device=model.device)
    for q, (arm, r) in enumerate(plan):
        x[q, start + idx] = fill[arm][r]
    x[keep, start + i] = value
    after = []
    for rows in torch.arange(len(plan), device=model.device).split(max_rows):
        noise = noise_rows(model, W, [keys[plan[q][1]] for q in rows.tolist()], "pass3")
        tokens, conf = pick(block_logits(model, x[rows], start, start + W, max_rows), T, noise)
        part = commit_top(x[rows], start, tokens, conf, keep[rows].long(), model.mask_id)  # keep: one other token
        redo = ~keep[rows]
        part[redo, start + i] = tokens[redo, i]
        after.append(part)
    x = torch.cat(after)

    # Pass 4 onward: the same number of passes left for every row.
    steps = steps_for(n_after, cfg.tokens_per_step)
    _, answers, correct = decode_rows(x, steps, [keys[r] for _, r in plan])
    row_of = {arm_seed: q for q, arm_seed in enumerate(plan)}
    out: dict = {"block_passes": 3 + steps, "same_neighbours": same[:-1], "arms": {}, "greedy": {}}
    for arm in ARMS:
        rows = [row_of.get((arm, r), row_of[("hold", r)]) for r in range(R)]
        final = x[rows, start + i].tolist()
        out["arms"][arm] = {"correct": [correct[q] for q in rows[:-1]], "answers": [answers[q] for q in rows[:-1]],
                            "final_value": final[:-1], "neighbours": fill[arm][:-1].tolist()}
        out["greedy"][arm] = {"correct": correct[rows[-1]], "answer": answers[rows[-1]], "final_value": final[-1],
                              "neighbours": fill[arm][-1].tolist()}
    return out
