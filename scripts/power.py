"""How often the protocol passes on simulated data with a known effect (no model involved).

True hold - commit effects are drawn per token as N(shift, sd^2), with half of the variance shared within a
problem. In a seed the arms are identical unless the neighbours diverged.
"""

import argparse

import numpy as np

from pvc.analyze import MODELS, Tokens, evaluate
from pvc.config import RunConfig, Thresholds


def simulate(rng, n_tokens: int, sd: float, shift: float = 0.0, diverge: float = 0.5, signal: float = 0.0) -> Tokens:
    """`signal` is the correlation between signed influence and the true commit advantage."""
    cfg = RunConfig()
    S = cfg.n_select + cfg.n_heldout
    problem = np.arange(n_tokens) // 4
    z = (rng.normal(size=problem.max() + 1)[problem] + rng.normal(size=n_tokens)) / np.sqrt(2)
    effect = np.clip(shift + sd * z, -diverge, diverge)
    base = rng.uniform(0.25, 0.75, n_tokens)
    p_hold = np.clip(base + effect / (2 * diverge), 0, 1)
    p_commit = np.clip(base - effect / (2 * diverge), 0, 1)
    split = rng.random((n_tokens, S)) < diverge
    shared = rng.random((n_tokens, S)) < base[:, None]
    hold = np.where(split, rng.random((n_tokens, S)) < p_hold[:, None], shared)
    commit = np.where(split, rng.random((n_tokens, S)) < p_commit[:, None], shared)
    signals = {f: rng.normal(size=n_tokens) for feats in MODELS.values() for f in feats}
    for f in ("signed_influence_gold", "signed_influence_free"):
        signals[f] = -signal * z + np.sqrt(1 - signal**2) * rng.normal(size=n_tokens)
    return Tokens(problem, hold, commit, cfg.n_select, signals)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--reps", type=int, default=100)
    ap.add_argument("--boot", type=int, default=400)
    args = ap.parse_args()
    th = Thresholds()
    print("tokens  effect_sd  shift  signal | step1  step2  step3")
    for n_tokens in (300, 600, 1200):
        for sd, shift, signal in ((0, 0, 0), (0, 0.10, 0), (0.05, 0, 0.5), (0.10, 0, 0), (0.10, 0, 0.5), (0.15, 0, 0.5)):
            got = np.zeros(3)
            for r in range(args.reps):
                rng = np.random.default_rng([r, n_tokens, int(1000 * sd), int(1000 * shift), int(10 * signal)])
                out = evaluate(simulate(rng, n_tokens, sd, shift, signal=signal), th, seed=r, n_boot=args.boot)
                got += [out["step1"]["passed"], out.get("step2", {}).get("passed", False),
                        out.get("step3", {}).get("passed_free", False)]
            s1, s2, s3 = got / args.reps
            print(f"{n_tokens:6d}  {sd:9.2f}  {shift:5.2f}  {signal:6.1f} | {s1:5.2f}  {s2:5.2f}  {s3:5.2f}", flush=True)


if __name__ == "__main__":
    main()
