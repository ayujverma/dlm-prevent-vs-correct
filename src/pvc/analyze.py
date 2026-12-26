"""Step 1 (does the choice matter?) and step 2 (does influence predict the winner?). See PROTOCOL.md.

  python -m pvc.analyze runs/main/gsm8k

Writes report.json and summary.md into the run's directory. Step 2 is computed only if step 1 passes.
"""

from __future__ import annotations

import argparse
import json
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from pvc.config import HEADLINE, MEASURE_PROBLEMS, PROTOCOL, Thresholds
from pvc.run import read_records

ARM_NAMES = {"redo": "commit, then redo", "keep": "commit and keep"}
UNCERTAINTY = ["entropy", "margin", "reliability", "early_entropy", "early_confidence", "offset", "position", "gap"]
INFLUENCE = ["sqrt_influence", "influence_x_reliability"]
# Every model but the first gets all the uncertainty signals, so a difference is what the added signal is worth.
MODELS = {
    "entropy": ["entropy"],
    "uncertainty": UNCERTAINTY,
    "influence": UNCERTAINTY + INFLUENCE,
    "oracle": UNCERTAINTY + INFLUENCE + ["oracle_influence"],
    "pig": UNCERTAINTY + ["pig_price", "pig_gain_hold", "pig_gain_commit", "pig_out", "pig_in"],
    "measured_coupling": UNCERTAINTY + ["mc_score", "mc_out", "mc_in"],
}
MODEL_NAMES = {
    "entropy": "Entropy alone", "uncertainty": "All uncertainty signals and position",
    "influence": "+ blind influence, and influence × reliability", "pig": "+ PIG (official code)",
    "measured_coupling": "+ Measured Coupling (official code)", "oracle": "Ceiling: blind + oracle influence",
}


@dataclass
class Tokens:
    """One row per branched token. Outcomes are 0/1; the first n_select seed columns are the selection half."""

    problem: np.ndarray  # [T]
    arms: dict[str, np.ndarray]  # hold, redo, keep: [T, S]
    n_select: int
    signals: dict[str, np.ndarray]
    greedy: dict[str, np.ndarray] = field(default_factory=dict)  # one greedy run per arm: [T]

    def diff(self, arm: str) -> np.ndarray:
        """hold - commit, per token and seed."""
        return self.arms["hold"] - self.arms[arm]


def collect(records: list[dict], n_select: int, baselines: dict[str, dict] | None = None) -> Tokens:
    """`baselines` maps "state key@offset" to the signals that `pvc.baselines` computed with the official code."""
    rows = [(r["problem"], s["key"], t) for r in records for s in r["states"] if s["status"] == "branched"
            for t in s["targets"]]
    signals = {}
    for name in rows[0][2]["signals"] if rows else ():
        signals[name] = np.array([t["signals"][name] for *_, t in rows], dtype=float)
    if rows:
        signals["sqrt_influence"] = np.sqrt(signals["influence"])
        signals["influence_x_reliability"] = signals["sqrt_influence"] * signals["reliability"]
    if rows and baselines and all(f"{key}@{t['offset']}" in baselines for _, key, t in rows):
        scored = [baselines[f"{key}@{t['offset']}"] for _, key, t in rows]
        signals |= {name: np.array([s[name] for s in scored], dtype=float) for name in scored[0]}
    return Tokens(np.array([p for p, *_ in rows]),
                  {a: np.array([t["arms"][a]["correct"] for *_, t in rows], dtype=float) for a in ("hold", "redo", "keep")},
                  n_select, signals,
                  {a: np.array([t["greedy"][a]["correct"] for *_, t in rows], dtype=float) for a in ("hold", "redo", "keep")})


def problem_weights(problem: np.ndarray, rng: np.random.Generator, n_boot: int) -> np.ndarray:
    """[n_boot, T] how often each token's problem is drawn when whole problems are resampled."""
    _, inv = np.unique(problem, return_inverse=True)
    n = inv.max() + 1
    return rng.multinomial(n, np.full(n, 1 / n), size=n_boot)[:, inv]


def mean_and_bound(values: np.ndarray, weights: np.ndarray) -> dict:
    """Mean and one-sided 95% lower bound, resampling problems. `weights` comes from `problem_weights`."""
    if not len(values):
        return {"mean": float("nan"), "lower95": float("nan")}
    total = weights.sum(1)
    boot = (weights @ values)[total > 0] / total[total > 0]
    return {"mean": float(values.mean()), "lower95": float(np.quantile(boot, 0.05))}


def step1(t: Tokens, arm: str, th: Thresholds, rng: np.random.Generator, n_boot: int = 4000) -> dict:
    """Do hold and commit often end differently, and does the winner repeat on fresh seeds, in both directions?"""
    d = t.diff(arm)
    select, heldout = d[:, : t.n_select].mean(1), d[:, t.n_select :].mean(1)
    weights = problem_weights(t.problem, rng, n_boot)
    out: dict = {"tokens": len(d), "differ_share": float((d != 0).mean()),
                 "hold_success": float(t.arms["hold"].mean()), "commit_success": float(t.arms[arm].mean())}
    if t.greedy:
        out["greedy_differ_share"] = float((t.greedy["hold"] != t.greedy[arm]).mean())
    out["often_enough"] = out["differ_share"] >= th.min_differ_share
    for name, sign in (("hold", 1.0), ("commit", -1.0)):
        rows = sign * select >= th.decided_margin
        gap = mean_and_bound(sign * heldout[rows], weights[:, rows])
        out[f"{name}_winners"] = {"tokens": int(rows.sum()), "heldout_gap": gap["mean"], "lower95": gap["lower95"],
                                  "repeats": bool(gap["lower95"] > 0)}
    # Descriptive: the spread of true effects, and what choosing per token gains over the better single arm.
    out["effect_sd"] = float(np.sqrt(max(np.cov(select, heldout)[0, 1], 0.0)))
    out["switching_gain"] = float(np.where(select >= 0, heldout, 0).mean() - max(heldout.mean(), 0.0))
    out["passed"] = out["often_enough"] and out["hold_winners"]["repeats"] and out["commit_winners"]["repeats"]
    return out


def pair_auroc(score: np.ndarray, h: np.ndarray, c: np.ndarray, weights: np.ndarray | None = None):
    """Chance that a seed pair won by hold scores above a pair won by commit. Ties count half.

    h and c count each token's pairs of either kind. With `weights` [B, T] it returns B bootstrap replicates.
    """
    order = np.argsort(score, kind="stable")
    _, first = np.unique(score[order], return_index=True)
    w = np.ones((1, len(score))) if weights is None else weights[:, order]
    hs, cs = (np.add.reduceat(w * k[order], first, axis=1) for k in (h, c))
    below = np.cumsum(cs, axis=1) - cs
    with np.errstate(invalid="ignore"):
        out = (hs * (below + cs / 2)).sum(1) / (hs.sum(1) * cs.sum(1))
    return float(out[0]) if weights is None else out


def fit_logistic(X: np.ndarray, h: np.ndarray, c: np.ndarray, ridge: float) -> np.ndarray:
    """Weights of P(hold wins | the pair differs) = sigmoid(X w), with no penalty on the first column."""
    n, w = h + c, np.zeros(X.shape[1])
    penalty = np.diag([1e-6] + [ridge] * (X.shape[1] - 1))
    for _ in range(50):
        p = 1 / (1 + np.exp(-np.clip(X @ w, -30, 30)))
        hessian = (X * (n * p * (1 - p))[:, None]).T @ X + penalty
        step = np.linalg.solve(hessian, X.T @ (h - n * p) - penalty @ w)
        w += step
        if np.abs(step).max() < 1e-8:
            break
    return w


def cross_fit(X: np.ndarray, h: np.ndarray, c: np.ndarray, problem: np.ndarray, folds: int = 10,
              ridge: float = 10.0) -> tuple[np.ndarray, np.ndarray]:
    """Out-of-fold (score, log-odds that hold wins). Problems never straddle folds.

    The score leaves out each fold's intercept. Fitted without the fold's own tokens, the intercept leans away
    from them, which pushes the AUROC of an uninformative signal below 0.5.
    """
    ids, inv = np.unique(problem, return_inverse=True)
    fold = (np.random.default_rng(0).permutation(len(ids)) % folds)[inv]
    score, log_odds = np.empty(len(h)), np.empty(len(h))
    for f in np.unique(fold):
        train = fold != f
        mu, sd = X[train].mean(0), X[train].std(0) + 1e-9
        Z = np.column_stack([np.ones(len(X)), np.clip((X - mu) / sd, -5, 5)])
        w = fit_logistic(Z[train], h[train], c[train], ridge)
        score[~train], log_odds[~train] = Z[~train, 1:] @ w[1:], Z[~train] @ w
    return score, log_odds


def step2(t: Tokens, arm: str, th: Thresholds, rng: np.random.Generator, n_boot: int = 2000) -> dict:
    """Does blind influence say who wins, beyond entropy and every other uncertainty signal?"""
    hold, commit = t.arms["hold"], t.arms[arm]
    h, c = ((hold > commit).sum(1).astype(float), (hold < commit).sum(1).astype(float))
    effect = t.diff(arm).mean(1)
    models = {m: feats for m, feats in MODELS.items() if all(f in t.signals for f in feats)}
    fits = {m: cross_fit(np.column_stack([t.signals[f] for f in feats]), h, c, t.problem)
            for m, feats in models.items()}
    weights = problem_weights(t.problem, rng, n_boot)
    boot = {m: pair_auroc(score, h, c, weights) for m, (score, _) in fits.items()}
    pairs = (h + c).sum()
    out: dict = {"differing_pairs": int(pairs), "hold_wins_share": float(h.sum() / pairs), "models": {}}
    for m, (score, log_odds) in fits.items():
        hold_back = log_odds > 0
        out["models"][m] = {
            "auroc": pair_auroc(score, h, c),
            "winner_called": float((h * hold_back + c * ~hold_back).sum() / pairs),
            "gain_over_one_rule": float(np.where(hold_back, effect, 0).mean() - max(effect.mean(), 0.0)),
        }
    # Beating a model that does worse than a coin flip proves nothing, so 0.5 is the least it counts for.
    out["influence_vs"] = {}
    for m in models:
        if m in ("influence", "oracle"):
            continue
        gain = out["models"]["influence"]["auroc"] - max(out["models"][m]["auroc"], 0.5)
        lower = float(np.nanquantile(boot["influence"] - np.maximum(boot[m], 0.5), 0.05))
        out["influence_vs"][m] = {"gain": gain, "lower95": lower}
    # Descriptive: how well a second measurement of the same token predicts it, and the effect by quadrant.
    d, S = t.diff(arm), t.n_select
    out["repeat_auroc"] = pair_auroc(d[:, :S].mean(1), (d[:, S:] > 0).sum(1).astype(float),
                                     (d[:, S:] < 0).sum(1).astype(float))
    strong = t.signals["influence"] >= np.median(t.signals["influence"])
    sure = t.signals["reliability"] >= np.median(t.signals["reliability"])
    out["quadrants"] = {f"{a}_influence_{b}_guess": {"tokens": int(rows.sum()),
                                                     "hold_minus_commit": float(effect[rows].mean()) if rows.any() else None}
                        for a, x in (("low", ~strong), ("high", strong)) for b, y in (("weak", ~sure), ("strong", sure))
                        for rows in [x & y]}
    out["passed"] = all(out["influence_vs"][m]["gain"] >= th.min_auroc_gain and out["influence_vs"][m]["lower95"] > 0
                        for m in ("entropy", "uncertainty"))
    return out


def evaluate(t: Tokens, arm: str = HEADLINE, th: Thresholds = Thresholds(), seed: int = 0, n_boot: int = 2000) -> dict:
    """Both steps, in order. Step 2 is not computed once step 1 fails, so nobody can go fishing in it."""
    rng = np.random.default_rng(seed)
    if len(t.problem) < th.min_tokens:
        return {"verdict": f"INCONCLUSIVE: {len(t.problem)} branched tokens, the protocol needs {th.min_tokens}"}
    out: dict = {"step1": step1(t, arm, th, rng, n_boot)}
    s1 = out["step1"]
    if not s1["often_enough"]:
        return out | {"verdict": f"STOP at step 1: the two choices end differently in only {s1['differ_share']:.1%} of runs"}
    if not s1["passed"]:
        kept = [k for k in ("hold", "commit") if s1[f"{k}_winners"]["repeats"]]
        why = (f"only the tokens that favour {kept[0]} repeat on fresh seeds, so one fixed rule is enough" if kept
               else "which choice wins does not repeat on fresh seeds, so the differences are chance")
        return out | {"verdict": f"STOP at step 1: {why}"}
    out["step2"] = step2(t, arm, th, rng, n_boot)
    if out["step2"]["passed"]:
        return out | {"verdict": "GO: the choice matters, and blind influence predicts the winner beyond entropy"}
    return out | {"verdict": "STOP at step 2: the choice matters, but blind influence adds nothing to the "
                             "uncertainty signals"}


def bookkeeping(records: list[dict]) -> dict:
    """Facts that are safe to look at for any run: no comparison of hold with commit."""
    states = [s for r in records for s in r["states"]]
    tokens = [t for s in states for t in s.get("targets", ())]
    return {"problems": len(records), "greedy_accuracy": float(np.mean([r["greedy_correct"] for r in records])),
            "states": {k: sum(s["status"] == k for s in states) for k in sorted({s["status"] for s in states})},
            "tokens": len(tokens), "gpu_hours": sum(r["seconds"] for r in records) / 3600}


def read_baselines(run_dir: Path) -> dict[str, dict]:
    out = {}
    for path in sorted(run_dir.glob("baselines-*.jsonl")):
        for line in path.read_bytes().split(b"\n")[:-1]:
            r = json.loads(line)
            out |= {f"{r['key']}@{offset}": signals for offset, signals in r["targets"].items()}
    return out


def summary(task: str, report: dict) -> str:
    """The report in words and tables, for people."""
    b = report["bookkeeping"]
    lines = [f"# {task}: hold a token back, or commit it?", "", f"**{report['verdict']}**", "",
             f"{b['problems']} problems, greedy accuracy {b['greedy_accuracy']:.1%}. "
             + ", ".join(f"{n} states {k.replace('_', ' ')}" for k, n in b["states"].items())
             + f". {b['tokens']} uncertain tokens branched, {b['gpu_hours']:.1f} GPU hours."]
    if report.get("published"):
        p = report["published"]
        lines.append(f"Published LLaDA-8B answers to {p['problems']} of the same problems score {p['published']:.1%} with "
                     f"our grader; ours score {p['ours']:.1%} on those (they used {p['setting']}).")
    for arm, r in report.get("comparisons", {}).items():
        lines += ["", f"## Hold back vs {ARM_NAMES[arm]}{' (headline)' if arm == HEADLINE else ''}", "", r["verdict"]]
        if "step1" in r:
            s = r["step1"]
            lines += ["", f"- Right in the end: hold {s['hold_success']:.1%}, commit {s['commit_success']:.1%}.",
                      f"- The two end differently in {s['differ_share']:.1%} of runs with the same randomness"
                      + (f", and in {s['greedy_differ_share']:.1%} of greedy runs." if "greedy_differ_share" in s else "."),
                      *(f"- {w['tokens']} tokens favoured {k} on the first half of the seeds"
                        + (f". On the other half the gap was {w['heldout_gap']:+.3f} (95% bound {w['lower95']:+.3f})."
                           if w["tokens"] else ".") for k in ("hold", "commit") for w in [s[f"{k}_winners"]]),
                      f"- Spread of true effects (SD) {s['effect_sd']:.3f}. Choosing per token beats the better single "
                      f"rule by {s['switching_gain']:+.3f}."]
        if "step2" in r:
            s = r["step2"]
            lines += ["", "| Predictor of the winner | AUROC | Winner called right | Influence model is better by (95% bound) |",
                      "| --- | ---: | ---: | ---: |"]
            for m, name in MODEL_NAMES.items():
                if m in s["models"]:
                    v = s["influence_vs"].get(m)
                    lines.append(f"| {name} | {s['models'][m]['auroc']:.3f} | {s['models'][m]['winner_called']:.1%} | "
                                 + (f"{v['gain']:+.3f} ({v['lower95']:+.3f}) |" if v else "|"))
            q = s["quadrants"]
            lines += ["", f"{s['differing_pairs']} runs ended differently; hold won {s['hold_wins_share']:.1%} of them. A second "
                          f"measurement of the same token reaches AUROC {s['repeat_auroc']:.3f}.", "",
                      "| Hold minus commit, in success rate | Weak first guess | Strong first guess |",
                      "| --- | ---: | ---: |",
                      *(f"| {a.capitalize()} influence | " + " | ".join(
                          "n/a" if q[f"{a}_influence_{g}_guess"]["hold_minus_commit"] is None
                          else f"{q[f'{a}_influence_{g}_guess']['hold_minus_commit']:+.3f}" for g in ("weak", "strong"))
                        + " |" for a in ("low", "high"))]
            missing = [MODEL_NAMES[m] for m in ("pig", "measured_coupling") if m not in s["models"]]
            if missing:
                lines += ["", f"Not scored: {', '.join(missing)}."]
    return "\n".join(lines) + "\n"


def main(argv: list[str] | None = None) -> dict:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("run_dir", type=Path)
    ap.add_argument("--data-dir", help="with --official: compare greedy accuracy with published answers")
    ap.add_argument("--official", type=Path, help="folder with the official repositories")
    args = ap.parse_args(argv)
    meta = json.loads((args.run_dir / "meta.json").read_text())
    records = read_records(args.run_dir)
    if not records:
        raise SystemExit(f"no finished problems in {args.run_dir}")
    report: dict = {"commit": meta["commit"], "bookkeeping": bookkeeping(records)}
    if args.official and args.data_dir:
        from pvc.published import compare

        report["published"] = compare(meta["task"], records, args.data_dir, args.official)
    task = meta["task"]
    if (meta["mode"], meta["fingerprint"], meta["n_problems"]) != ("branch", PROTOCOL[task].fingerprint(),
                                                                   MEASURE_PROBLEMS[task]):
        report["verdict"] = "NOT A RESULT: smoke test or non-protocol settings, so the tests were not run"
    elif len(records) < meta["n_problems"]:
        report["verdict"] = f"NOT YET: {len(records)} of {meta['n_problems']} problems done, so the tests were not run"
    else:
        tokens = collect(records, meta["config"]["n_select"], read_baselines(args.run_dir))
        arms = [HEADLINE] + [a for a in ARM_NAMES if a != HEADLINE]
        report["comparisons"] = {arm: evaluate(tokens, arm) for arm in arms}
        report["verdict"] = report["comparisons"][HEADLINE]["verdict"]
        report["step1_passed"] = report["comparisons"][HEADLINE].get("step1", {}).get("passed", False)
    (args.run_dir / "report.json").write_text(json.dumps(report, indent=2) + "\n")
    text = summary(task, report)
    (args.run_dir / "summary.md").write_text(text)
    print(text)
    return report


if __name__ == "__main__":
    main()
