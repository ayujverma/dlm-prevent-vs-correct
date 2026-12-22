"""The three pre-registered tests, in order, stopping at the first that does not pass. See PROTOCOL.md.

  python -m pvc.analyze runs/main
"""

from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from pvc.config import RunConfig, Thresholds

CONFIDENCE = ["confidence", "margin", "entropy"]
MODELS = {
    "confidence": CONFIDENCE,
    # Exact counterfactual entropy changes, the quantity PIG's adapter estimates. Its row sum is our resolvability.
    "pig": CONFIDENCE + ["pig_out", "resolvability"],
    "measured_coupling": CONFIDENCE + ["coupling_out", "coupling_in"],
    "signed_gold": CONFIDENCE + ["signed_influence_gold", "resolvability"],
    "signed_free": CONFIDENCE + ["signed_influence_free", "resolvability"],
}
BASELINES = ["confidence", "pig", "measured_coupling"]


@dataclass
class Tokens:
    """One row per branched token. Seed outcomes are 0/1; the first n_select columns are the selection half."""

    problem: np.ndarray  # [T]
    hold: np.ndarray  # [T, S]
    commit: np.ndarray  # [T, S]
    n_select: int
    signals: dict[str, np.ndarray]
    keep: np.ndarray | None = None  # [T, n_keep]
    diverged: np.ndarray | None = None  # [T, S]

    @property
    def diff(self) -> np.ndarray:
        return self.hold.astype(float) - self.commit.astype(float)

    @property
    def select(self) -> np.ndarray:
        return self.diff[:, : self.n_select].mean(1)

    @property
    def heldout(self) -> np.ndarray:
        return self.diff[:, self.n_select :].mean(1)


def load_records(run_dir: Path) -> list[dict]:
    seen: dict[int, dict] = {}
    for path in sorted(run_dir.glob("problems-*.jsonl")):
        for line in path.read_bytes().split(b"\n")[:-1]:
            r = json.loads(line)
            seen.setdefault(r["problem"], r)
    return [seen[k] for k in sorted(seen)]


def collect(records: list[dict], n_select: int) -> Tokens:
    rows = [(r["problem"], t) for r in records for s in r["states"] if s["status"] == "branched" for t in s["targets"]]
    if not rows:
        raise SystemExit("no branched tokens in this run")

    def arm(name: str) -> np.ndarray:
        return np.array([t["arms"][name]["correct"] for _, t in rows], dtype=float)

    names = rows[0][1]["signals"].keys()
    return Tokens(np.array([p for p, _ in rows]), arm("hold"), arm("commit"), n_select,
                  {k: np.array([t["signals"][k] for _, t in rows], dtype=float) for k in names},
                  arm("keep"), np.array([t["diverged"] for _, t in rows]))


def cluster_means(values: np.ndarray, problem: np.ndarray, rng: np.random.Generator, n_boot: int) -> np.ndarray:
    """Bootstrap means of `values`, resampling whole problems."""
    _, inv = np.unique(problem, return_inverse=True)
    n = inv.max() + 1
    total, count = np.bincount(inv, values, n), np.bincount(inv, minlength=n)
    draw = rng.multinomial(n, np.full(n, 1 / n), size=n_boot)
    return (draw @ total) / (draw @ count)


def step1(t: Tokens, th: Thresholds, rng: np.random.Generator, n_perm: int = 2000) -> dict:
    """Does the winner vary by token? Selection seeds only."""
    d = t.select
    hold, commit = d >= th.decided_margin, d <= -th.decided_margin
    decided = int(hold.sum() + commit.sum())
    minority = min(hold.sum(), commit.sum()) / decided if decided else 0.0
    # Null: within a seed the two arm labels are exchangeable, so each seed's difference has a random sign.
    half = t.diff[:, : t.n_select]
    observed = float((d**2).mean())
    null = np.array([((half * rng.choice([-1.0, 1.0], half.shape)).mean(1) ** 2).mean() for _ in range(n_perm)])
    p = float((1 + (null >= observed).sum()) / (1 + n_perm))
    out = {"tokens": len(d), "hold_wins": int(hold.sum()), "commit_wins": int(commit.sum()),
           "decided_share": decided / len(d), "minority_share": float(minority), "spread": observed,
           "spread_null": float(null.mean()), "signflip_p": p}
    out["passed"] = bool(out["decided_share"] >= th.min_decided_share and minority >= th.min_minority_share
                         and p < th.signflip_alpha)
    return out


def step2(t: Tokens, th: Thresholds, rng: np.random.Generator, n_boot: int = 4000) -> dict:
    """Do tokens picked on the selection seeds keep their winner, in both directions, on the held-out seeds?"""
    out: dict = {}
    ok = True
    for name, sign in (("hold", 1.0), ("commit", -1.0)):
        rows = sign * t.select >= th.decided_margin
        gap = sign * t.heldout[rows]
        lower = float(np.quantile(cluster_means(gap, t.problem[rows], rng, n_boot), 0.05)) if rows.any() else np.nan
        mean = float(gap.mean()) if rows.any() else np.nan
        out[f"{name}_group"] = {"tokens": int(rows.sum()), "heldout_gap": mean, "lower95": lower}
        ok &= bool(mean >= th.min_replicated_gap and lower > 0)
    # Descriptive: choosing per token on selection seeds vs the better single arm, both scored on held-out seeds.
    choice = np.where(t.select >= 0, 1.0, 0.0)
    policy = choice * t.heldout
    best_fixed = max(t.heldout.mean(), 0.0)
    out["switching_gain"] = float(policy.mean() - best_fixed)
    out["true_effect_sd"] = float(np.sqrt(max(np.cov(t.select, t.heldout)[0, 1], 0.0)))
    out["passed"] = ok
    return out


def auroc(score: np.ndarray, label: np.ndarray) -> float:
    pos, neg = score[label], np.sort(score[~label])
    if not len(pos) or not len(neg):
        return float("nan")
    below = np.searchsorted(neg, pos, "left") + np.searchsorted(neg, pos, "right")
    return float(below.mean() / (2 * len(neg)))


def cross_fit(X: np.ndarray, y: np.ndarray, problem: np.ndarray, folds: int = 10, ridge: float = 10.0) -> np.ndarray:
    """Out-of-fold ridge predictions of hold - commit. Problems never straddle folds."""
    ids = np.unique(problem)
    fold_of = dict(zip(ids, np.random.default_rng(0).permutation(len(ids)) % folds))
    fold = np.array([fold_of[p] for p in problem])
    pred = np.empty(len(y))
    for f in np.unique(fold):
        train, test = fold != f, fold == f
        mu, sd = X[train].mean(0), X[train].std(0) + 1e-9
        Z = (X[train] - mu) / sd
        w = np.linalg.solve(Z.T @ Z + ridge * np.eye(Z.shape[1]), Z.T @ (y[train] - y[train].mean()))
        pred[test] = (X[test] - mu) / sd @ w + y[train].mean()
    return pred


def step3(t: Tokens, th: Thresholds, rng: np.random.Generator, n_boot: int = 2000) -> dict:
    """Does influence signed by correctness, with resolvability, predict the winner better than each baseline?"""
    y = t.diff.mean(1)
    decided = np.abs(y) >= th.decided_margin
    label = y[decided] > 0
    pred = {m: cross_fit(np.column_stack([t.signals[f] for f in feats]), y, t.problem)[decided]
            for m, feats in MODELS.items()}
    out: dict = {"decided_tokens": int(decided.sum()), "hold_share": float(label.mean()) if len(label) else np.nan,
                 "auroc": {m: auroc(p, label) for m, p in pred.items()}}
    out["enough_tokens"] = bool(decided.sum() >= th.min_decided_tokens
                                and min(label.sum(), (~label).sum()) >= th.min_decided_tokens // 4)
    if not out["enough_tokens"]:
        return out | {"passed_gold": False, "passed_free": False}
    groups = [np.flatnonzero(t.problem[decided] == p) for p in np.unique(t.problem[decided])]
    boot: dict[str, list[float]] = {m: [] for m in MODELS}
    for _ in range(n_boot):
        rows = np.concatenate([groups[g] for g in rng.integers(len(groups), size=len(groups))])
        for m in MODELS:
            boot[m].append(auroc(pred[m][rows], label[rows]))
    for ours in ("signed_gold", "signed_free"):
        gains = {}
        for b in BASELINES:
            diff = np.array(boot[ours]) - np.array(boot[b])
            gains[b] = {"gain": out["auroc"][ours] - out["auroc"][b], "lower95": float(np.nanquantile(diff, 0.05))}
        out[f"{ours}_vs"] = gains
        out["passed_" + ours.split("_")[1]] = bool(
            out["auroc"][ours] >= th.min_auroc
            and all(g["gain"] >= th.min_auroc_gain and g["lower95"] > 0 for g in gains.values()))
    return out


def evaluate(t: Tokens, th: Thresholds = Thresholds(), seed: int = 0, n_boot: int = 2000) -> dict:
    """Run the tests in order. Later steps are not computed once one fails, so nobody can go fishing in them."""
    rng = np.random.default_rng(seed)
    if len(t.problem) < th.min_tokens:
        return {"verdict": f"INCONCLUSIVE: {len(t.problem)} branched tokens, the protocol needs {th.min_tokens}"}
    out: dict = {"step1": step1(t, th, rng, n_boot)}
    if not out["step1"]["passed"]:
        return out | {"verdict": "STOP at step 1: the winner does not vary enough by token"}
    out["step2"] = step2(t, th, rng, n_boot)
    if not out["step2"]["passed"]:
        return out | {"verdict": "STOP at step 2: the variation does not replicate on held-out seeds"}
    out["step3"] = s3 = step3(t, th, rng, n_boot)
    if not s3["enough_tokens"]:
        verdict = "Steps 1-2 PASS. Step 3 INCONCLUSIVE: too few decided tokens"
    elif s3["passed_free"]:
        verdict = "Steps 1-3 PASS: signed influence predicts the winner without gold answers"
    elif s3["passed_gold"]:
        verdict = "Steps 1-2 PASS. Step 3 PARTIAL: signed influence explains the winner only when given gold answers"
    else:
        verdict = "Steps 1-2 PASS. Step 3 FAIL: signed influence does not beat the existing predictors"
    return out | {"verdict": verdict}


def describe(records: list[dict], t: Tokens) -> dict:
    """Bookkeeping that is safe to look at for any run: no comparison of hold with commit."""
    states = [s for r in records for s in r["states"]]
    return {"problems": len(records), "greedy_accuracy": float(np.mean([r["greedy_correct"] for r in records])),
            "states": {k: sum(s["status"] == k for s in states) for k in sorted({s["status"] for s in states})},
            "tokens": len(t.problem), "diverged_share": float(t.diverged.mean()),
            "seconds_per_problem": float(np.mean([r["seconds"] for r in records]))}


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("run_dir", type=Path)
    args = ap.parse_args(argv)
    meta = json.loads((args.run_dir / "meta.json").read_text())
    records = load_records(args.run_dir)
    tokens = collect(records, meta["config"]["n_select"])
    out: dict = {"commit": meta["commit"], "bookkeeping": describe(records, tokens)}
    if meta["fingerprint"] != RunConfig().fingerprint() or meta["pool"] != "measure":
        out["verdict"] = "NOT A RESULT: smoke test or non-protocol settings, so the tests were not run"
    elif len(records) < meta["n_problems"]:
        out["verdict"] = f"NOT YET: {len(records)} of {meta['n_problems']} problems done, so the tests were not run"
    else:
        arms = {"hold": tokens.hold, "commit": tokens.commit, "keep": tokens.keep}
        k = tokens.keep.shape[1]
        out |= evaluate(tokens)
        out["success_on_keep_seeds"] = {name: float(a[:, :k].mean()) for name, a in arms.items()}
    text = json.dumps(out, indent=2)
    (args.run_dir / "report.json").write_text(text + "\n")
    print(text)


if __name__ == "__main__":
    main()
