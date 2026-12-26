"""How often the protocol says GO, and where it stops, on simulated data with a known truth (no model involved).

Each simulated token has a first guess that is right or wrong, and four neighbours that follow it more or less
strongly. Worlds where the protocol must stop:

  chance       the arms often end differently, but neither is really better for any token
  one rule     holding back is better for every token
  sign unseen  each token has a real winner, and influence shows how much is at stake but not who wins
  reliability  the winner depends only on how sure the first guess is, so influence adds nothing

and where it should go on, with the neighbours following the guess (influence x reliability decides the winner):

  hypothesis   the model's confidence is calibrated, or only half as informative (weak)
"""

from __future__ import annotations

import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from pvc.analyze import INFLUENCE, UNCERTAINTY, Tokens, evaluate
from pvc.config import PROTOCOL

WORLDS = ("chance", "one rule", "sign unseen", "reliability", "hypothesis", "hypothesis, weak")


def simulate(rng: np.random.Generator, n_tokens: int, world: str, damage: float = 0.6) -> Tokens:
    cfg = PROTOCOL["gsm8k"]
    T, S = n_tokens, cfg.n_seeds
    problem = np.arange(T) // 4
    sure = rng.uniform(0.25, 0.9, T)  # probability of the first guess
    base = rng.uniform(0.3, 1.0, (problem.max() + 1))[problem]
    noise = rng.random((T, S))
    if world.startswith("hypothesis"):
        calibration = 0.5 if "weak" in world else 1.0
        right = rng.random(T) < calibration * sure + (1 - calibration) * rng.permutation(sure)
        follow, slip = rng.beta(0.6, 1.2, (T, 4)), rng.beta(1.2, 8, (T, 4))
        if_right, if_wrong = 1 - slip, (1 - slip) * (1 - follow)
        belief = np.where(right, sure, 0.6 * (1 - sure))[:, None]
        p_hold = belief * if_right + (1 - belief) * if_wrong
        p_commit = np.where(right[:, None], if_right, if_wrong)
        a, b = np.clip(p_commit, 1e-6, 1 - 1e-6), np.clip(p_hold, 1e-6, 1 - 1e-6)
        kl = (a * np.log(a / b) + (1 - a) * np.log((1 - a) / (1 - b))).sum(1)
        u = rng.random((T, S, 4))
        n_hold, n_commit = u < p_hold[:, None], u < p_commit[:, None]
        same = (n_hold == n_commit).all(-1)

        def success(n):
            return base[:, None] * (1 - damage) ** (4 - n.sum(-1))
        success_hold, success_commit = success(n_hold), success(n_commit)
    else:
        kl = rng.gamma(0.5, 0.5, T)
        same = rng.random((T, S)) >= np.clip(2 * kl, 0.02, 0.9)[:, None]
        z = (rng.normal(size=problem.max() + 1)[problem] + rng.normal(size=T)) / np.sqrt(2)
        effect = {"chance": 0 * z, "one rule": 0.25 + 0 * z, "sign unseen": 0.35 * z,
                  "reliability": 1.2 * (0.575 - sure)}[world]
        success_hold = np.clip(base / 1.3 + effect / 2, 0, 1)[:, None] * np.ones(S)
        success_commit = np.clip(base / 1.3 - effect / 2, 0, 1)[:, None] * np.ones(S)
        success_commit = np.where(same, success_hold, success_commit)
    hold = noise < success_hold
    commit = np.where(same, noise, rng.random((T, S))) < success_commit
    signals = {name: rng.normal(size=T) for name in UNCERTAINTY}
    signals["reliability"] = signals["early_confidence"] = sure
    signals["entropy"] = signals["early_entropy"] = -(sure * np.log(sure) + (1 - sure) * np.log((1 - sure) / 3))
    signals["margin"] = np.log(sure / (1 - sure))
    signals |= {"influence": kl, INFLUENCE[0]: np.sqrt(kl), INFLUENCE[1]: np.sqrt(kl) * sure}
    return Tokens(problem, {"hold": hold.astype(float), "redo": commit.astype(float), "keep": commit.astype(float)},
                  cfg.n_select, signals)


def _one(job: tuple) -> tuple[str, float]:
    world, n_tokens, damage, rep, n_boot = job
    rng = np.random.default_rng([rep, n_tokens, WORLDS.index(world), int(100 * damage)])
    out = evaluate(simulate(rng, n_tokens, world, damage), seed=rep, n_boot=n_boot)
    return out["verdict"].split(":")[0], out["step1"]["effect_sd"]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--reps", type=int, default=100)
    ap.add_argument("--boot", type=int, default=400)
    ap.add_argument("--jobs", type=int, default=4)
    args = ap.parse_args()
    # `damage` is what one wrong neighbour takes off the chance of a right answer, so it sets the effect size.
    cases = [(w, 0.6) for w in WORLDS] + [("hypothesis", 0.3), ("hypothesis", 0.15)]
    print("| World | Spread of true effects (SD) | Tokens | Stops at step 1 | Stops at step 2 | Go |")
    print("| --- | ---: | ---: | ---: | ---: | ---: |")
    with ProcessPoolExecutor(args.jobs) as run:
        for world, damage in cases:
            for n in (300, 600, 1200):
                got = list(run.map(_one, [(world, n, damage, r, args.boot) for r in range(args.reps)], chunksize=5))
                count = Counter(verdict for verdict, _ in got)
                share = [count[v] / args.reps for v in ("STOP at step 1", "STOP at step 2", "GO")]
                print(f"| {world} | {np.mean([sd for _, sd in got]):.2f} | {n} | "
                      + " | ".join(f"{s:.2f}" for s in share) + " |", flush=True)


if __name__ == "__main__":
    main()
