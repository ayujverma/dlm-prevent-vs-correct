"""From one saved state: pick tokens, measure signals, and run the arms.

Pass 1 is shared and greedy: commit the `tokens_per_step` most confident tokens (the easy set E). Then, for a
target position i with early value v (the model's argmax) and its nearest masked neighbours N:

  pass   hold                       commit (then redo)            keep
  1      commit E                   commit E and i = v            commit E and i = v
  2      sample N (i is masked)     sample N (sees v)             same as commit
  3      sample i given N           remask i, sample i given N    keep v, commit one other token
  4+     decode to the end with the same number of passes in every arm

If N comes out identical in hold and commit, both arms are in the same state with the same noise, so the
continuation is run once and used for both.
"""

from __future__ import annotations

import random
from collections import Counter
from dataclasses import dataclass

import torch

from pvc.config import RunConfig
from pvc.decode import Model, Step, block_logits, commit_top, finish, gumbel, pick, stable_seed, steps_for
from pvc.gsm8k import extract, is_correct


@dataclass(frozen=True)
class State:
    key: str
    block: int
    step: int
    prompt_len: int
    content_end: int  # absolute index of the first EOS in the greedy trajectory
    x: torch.Tensor  # [L]


def _start(state: State, cfg: RunConfig) -> int:
    return state.prompt_len + state.block * cfg.block_length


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


def _margin(logits: torch.Tensor, token: torch.Tensor) -> torch.Tensor:
    """Log-odds of `token` against the best other token (Measured Coupling's c)."""
    own = logits.gather(-1, token[..., None])[..., 0]
    return own - logits.scatter(-1, token[..., None], -torch.inf).amax(-1)


def measure_signals(masked: torch.Tensor, with_target: torch.Tensor, with_neighbours: torch.Tensor, i: int,
                    neighbours: list[int], temperature: float, values: dict[str, list[dict[int, float]]]) -> dict:
    """Signals for target i from three sets of [W, V] block logits, each after the easy set is committed.

    masked: nothing else revealed. with_target: i = v revealed. with_neighbours: N at their argmax revealed.
    values[name][k] scores each token at neighbour k (see `token_values`).
    """
    top = masked.argmax(-1)
    n = torch.tensor(neighbours, device=masked.device)
    h0, h1, h2 = _entropy(masked), _entropy(with_target), _entropy(with_neighbours)
    c0, c1, c2 = _margin(masked, top), _margin(with_target, top), _margin(with_neighbours, top)
    p0 = (masked[n] / temperature).softmax(-1)
    p1 = (with_target[n] / temperature).softmax(-1)
    out = {
        "confidence": float(masked[i].softmax(-1).max()),
        "margin": float(c0[i]),
        "entropy": float(h0[i]),
        "resolvability": float(h0[i] - h2[i]),
        "pig_out": float((h0[n] - h1[n]).sum()),
        "coupling_out": float((c0[n] - c1[n]).sum()),
        "coupling_in": float(c0[i] - c2[i]),
        "shift": float((p1 - p0).abs().sum() / 2),  # unsigned influence, for reference
    }
    for name, per_neighbour in values.items():
        out[name] = sum(w * float(p1[k, t] - p0[k, t]) for k, tokens in enumerate(per_neighbour)
                        for t, w in tokens.items())
    return out


@torch.no_grad()
def run_state(model: Model, state: State, gold: str, cfg: RunConfig, max_rows: int = 64) -> dict:
    """Reference rollouts, screening, signals and all arms for one state."""
    start, W = _start(state, cfg), cfg.block_length
    end, k = start + W, cfg.tokens_per_step
    record: dict = {"key": state.key, "block": state.block, "step": state.step, "prompt_len": state.prompt_len,
                    "content_end": state.content_end, "x": state.x.tolist()}

    def decode_rows(x: torch.Tensor, steps: int, keys: list[tuple]) -> tuple[list[list[int]], list[str | None]]:
        ids = finish(model, x, prompt_len=state.prompt_len, block=state.block, steps=steps, block_length=W,
                     tokens_per_step=k, temperature=cfg.temperature, noise_keys=keys, max_rows=max_rows)
        return ids, [extract(model.decode(r)) for r in ids]

    # Pass 1: the easy set, shared by every arm.
    first = block_logits(model, state.x[None], start, end)
    tok, conf = pick(first, 1.0, None)
    x_easy = commit_top(state.x[None], start, tok, conf, torch.tensor([k], device=model.device), model.mask_id)[0]
    masked = [j for j in range(W) if x_easy[start + j] == model.mask_id]
    n_after = len(masked) - cfg.n_neighbours - 1  # masks left in the block after pass 3 (hold and commit)
    early, early_conf = tok[0].tolist(), conf[0].tolist()

    # Reference rollouts: ordinary decoding from here. Used for screening and for right/wrong token values.
    refs_x = x_easy.expand(cfg.n_reference, -1)
    ref_keys = [(cfg.master_seed, state.key, "reference", s) for s in range(cfg.n_reference)]
    ref_ids, ref_answers = decode_rows(refs_x, steps_for(len(masked), k), ref_keys)
    correct = [is_correct(a, gold) for a in ref_answers]
    rate = sum(correct) / len(correct)
    record["reference"] = {"answers": ref_answers, "correct": correct, "rate": rate}
    if not cfg.screen_lo <= rate <= cfg.screen_hi:
        record["status"] = "screened_out"
        return record

    content = [j for j in masked if start + j < state.content_end]
    candidates = [j for j in content if early[j] not in model.eos_ids]
    rng = random.Random(stable_seed(cfg.master_seed, state.key, "targets"))
    targets = choose_targets(early_conf, candidates, cfg.targets_per_state, rng)
    if not targets:
        record["status"] = "no_targets"
        return record

    # Pass-2 inputs double as the signal measurements: x_easy (hold), x_easy + i (commit), x_easy + N (signal only).
    base = block_logits(model, x_easy[None], start, end)[0]
    base_top = base.argmax(-1)
    hoods = [nearest(i, content, cfg.n_neighbours) for i in targets]
    probes = x_easy.repeat(2 * len(targets), 1)
    for t, (i, hood) in enumerate(zip(targets, hoods)):
        probes[2 * t, start + i] = early[i]
        idx = torch.tensor(hood, device=model.device)
        probes[2 * t + 1, start + idx] = base_top[idx]
    probe_logits = block_logits(model, probes, start, end, max_rows)

    # "Right" has two definitions: matches the gold answer, or matches the rollouts' majority answer (label-free).
    majority = Counter(a for a in ref_answers if a is not None).most_common(1)
    goods = {"signed_influence_gold": correct,
             "signed_influence_free": [bool(majority) and a == majority[0][0] for a in ref_answers]}
    offset = start - state.prompt_len
    ref_block = [(r + [model.eos_ids[0]] * (offset + W))[offset : offset + W] for r in ref_ids]
    record["reference"]["block_ids"] = ref_block

    record["status"] = "branched"
    record["targets"] = []
    for t, (i, hood) in enumerate(zip(targets, hoods)):
        values = {name: [token_values(ref_block, good, j) for j in hood] for name, good in goods.items()}
        signals = measure_signals(base, probe_logits[2 * t], probe_logits[2 * t + 1], i, hood, cfg.temperature, values)
        signals["early_confidence"] = early_conf[i]
        arms = _run_arms(model, state, x_easy, i, early[i], hood, base, probe_logits[2 * t], n_after, cfg, max_rows,
                         decode_rows, gold)
        record["targets"].append({"position": i, "early": early[i], "neighbours": hood, "signals": signals, **arms})
    return record


def _run_arms(model, state, x_easy, i, value, hood, hold_logits, commit_logits, n_after, cfg, max_rows, decode_rows,
              gold) -> dict:
    start, W = _start(state, cfg), cfg.block_length
    end = start + W
    idx = torch.tensor(hood, device=model.device)
    n_seeds = cfg.n_select + cfg.n_heldout
    keys = [(cfg.master_seed, state.key, "branch", i, s) for s in range(n_seeds)]

    # Pass 2. Each arm's input is the same for all seeds, so one forward per arm serves every seed.
    filled = {"hold": [], "commit": []}
    for key in keys:
        noise = gumbel(model, W, *key, "pass2")[idx]
        for arm, logits in (("hold", hold_logits), ("commit", commit_logits)):
            filled[arm].append(pick(logits[idx], cfg.temperature, noise)[0])
    diverged = [not torch.equal(h, c) for h, c in zip(filled["hold"], filled["commit"])]

    # Pass 3. Rows: hold for every seed, commit where it diverged, keep for the first n_keep seeds.
    plan = ([("hold", s) for s in range(n_seeds)] + [("commit", s) for s in range(n_seeds) if diverged[s]]
            + [("keep", s) for s in range(cfg.n_keep)])
    x = x_easy.repeat(len(plan), 1)
    for r, (arm, s) in enumerate(plan):
        x[r, start + idx] = filled["hold" if arm == "hold" else "commit"][s]
        if arm == "keep":
            x[r, start + i] = value
    after = []
    for rows in torch.arange(len(plan), device=model.device).split(max_rows):
        logits = block_logits(model, x[rows], start, end, max_rows)
        noise = torch.stack([gumbel(model, W, *keys[plan[r][1]], "pass3") for r in rows.tolist()])
        tokens, conf = pick(logits, cfg.temperature, noise)
        part = x[rows].clone()
        for q, r in enumerate(rows.tolist()):
            if plan[r][0] == "keep":
                one = torch.ones(1, dtype=torch.long, device=model.device)
                part[q] = commit_top(part[q : q + 1], start, tokens[q : q + 1], conf[q : q + 1], one, model.mask_id)[0]
            else:
                part[q, start + i] = tokens[q, i]
        after.append(part)
    x = torch.cat(after)

    # Pass 4 onward: same number of passes left for every row.
    steps = steps_for(n_after, cfg.tokens_per_step)
    _, answers = decode_rows(x, steps, [keys[s] for _, s in plan])
    result = {(arm, s): (answers[r], int(x[r, start + i])) for r, (arm, s) in enumerate(plan)}
    out: dict = {"diverged": diverged, "block_passes": 3 + steps, "arms": {}}
    for arm, seeds in (("hold", n_seeds), ("commit", n_seeds), ("keep", cfg.n_keep)):
        got = [result[(arm, s)] if (arm, s) in result else result[("hold", s)] for s in range(seeds)]
        fill = filled["hold" if arm == "hold" else "commit"]
        out["arms"][arm] = {"correct": [is_correct(a, gold) for a, _ in got], "answers": [a for a, _ in got],
                            "final_value": [v for _, v in got], "neighbours": [fill[s].tolist() for s in range(seeds)]}
    return out
