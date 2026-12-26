"""Step 0: does every part work, is branching deterministic, and is grading right?

  python -m pvc.smoke decoder --out-dir runs/smoke ...   LLaDA's own generate.py on the smoke problems (GPU)
  python -m pvc.smoke report --out-dir runs/smoke ...    every check, with PASS or FAIL (CPU)

`report` expects two runs of `pvc.run --mode smoke` in out-dir/a and out-dir/b, made on different GPUs, with
`pvc.baselines` run on the first.
"""

from __future__ import annotations

import argparse
import json
import math
import os
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

from pvc import published
from pvc.analyze import read_baselines
from pvc.baselines import _load_file
from pvc.branch import ARMS
from pvc.config import PROTOCOL, SMOKE_PROBLEMS, config_for
from pvc.decode import cut_at_eos, steps_for
from pvc.run import commit_hash, read_records
from pvc.tasks import NAMES, load_task, pool

MIN_GSM8K_RIGHT = 8  # of 20; published LLaDA-8B runs get about 16


def run_official_decoder(model, data_dir: str, official: Path, out_dir: Path, tasks=NAMES, limit: int | None = None) -> None:
    """LLaDA's released sampler with our schedule: greedy, blocks of 32, 4 tokens per pass."""
    generate = _load_file("llada_generate", official / "llada" / "generate.py").generate
    wrapped = _OfficialInterface(model)
    out_dir.mkdir(parents=True, exist_ok=True)
    for name in tasks:
        task, cfg = load_task(name, data_dir), PROTOCOL[name]
        rows = {}
        for p in pool(task, "smoke")[:limit]:
            prompt = torch.tensor([model.encode_prompt(p.prompt)], device=model.device)
            x = generate(wrapped, prompt, steps=steps_for(cfg.gen_length, cfg.tokens_per_step), gen_length=cfg.gen_length,
                         block_length=cfg.block_length, temperature=0.0, cfg_scale=0.0, remasking="low_confidence",
                         mask_id=model.mask_id)
            ids = cut_at_eos(x[0, prompt.shape[1] :].tolist(), model.eos_ids)
            rows[p.key] = {"ids": ids, "correct": bool(task.grade([task.extract(model.decode(ids), p)], p)[0])}
        (out_dir / f"{name}.json").write_text(json.dumps(rows) + "\n")
        print(f"{name}: official decoder done on {len(rows)} problems", flush=True)


class _OfficialInterface:
    """What generate.py needs from a model."""

    def __init__(self, model):
        self.device, self._model = model.device, model

    def __call__(self, x, attention_mask=None):
        return SimpleNamespace(logits=self._model.all_logits(x))


def check_graders(data_dir: str, official: Path) -> list[tuple]:
    out = []
    for name in NAMES:
        task = load_task(name, data_dir)

        def both(p):
            return task.grade([task.extract(task.solution(p), p), task.extract(task.corrupted(p), p)], p) == [True, False]
        with ThreadPoolExecutor(8) as run:
            good = sum(run.map(both, task.problems))
        n = len(task.problems)
        out.append((f"{name}: grader accepts every reference answer and rejects a corrupted one", good == n, f"{good} of {n}"))
        if name in published.RUNS:
            rows = published.load(task, official)
            shared = [p for p in task.problems if p.key in rows]
            with ThreadPoolExecutor(8) as run:
                same = sum(run.map(lambda p: published.verdict(task, p, rows[p.key]) == bool(rows[p.key]["correct"]), shared))
            out.append((f"{name}: grader agrees with the published verdicts on published LLaDA-8B answers",
                        same >= 0.9 * len(shared), f"{same} of {len(shared)}"))
    return out


def _without_times(value):
    if isinstance(value, dict):
        return {k: _without_times(v) for k, v in value.items() if k != "seconds"}
    return [_without_times(v) for v in value] if isinstance(value, list) else value


def check_runs(name: str, a: list[dict], b: list[dict], n_problems: int) -> list[tuple]:
    """Two runs of the same problems on different GPUs, and what must hold between the arms of every token."""
    same = sum(x == y for x, y in zip(map(_without_times, a), map(_without_times, b)))
    cfg = config_for(name, "smoke")
    states = [s for r in a for s in r["states"]]
    targets = [t for s in states for t in s.get("targets", ())]
    broken = 0
    for t in targets:
        hold, redo, keep = (t["arms"][arm] for arm in ARMS)
        broken += not all((
            all(len(arm["correct"]) == cfg.n_seeds for arm in (hold, redo, keep)),
            all(hold["neighbours"][s] == redo["neighbours"][s] and hold["answers"][s] == redo["answers"][s]
                for s in range(cfg.n_seeds) if t["same_neighbours"][s]),
            redo["neighbours"] == keep["neighbours"], set(keep["final_value"]) == {t["value"]},
            t["signals"]["influence"] >= 0, all(math.isfinite(v) for v in t["signals"].values())))
    return [(f"{name}: all problems finished in both runs", len(a) == len(b) == n_problems, f"{len(a)} and {len(b)} of {n_problems}"),
            (f"{name}: two GPUs give exactly the same record", same == len(a) == len(b) and same > 0, f"{same} of {len(a)}"),
            (f"{name}: the arms differ only where they should", bool(targets) and not broken,
             f"{len(targets) - broken} of {len(targets)} tokens, {len(states)} states")]


def check_official_decoder(name: str, a: list[dict], path: Path) -> list[tuple]:
    rows = json.loads(path.read_text())
    shared = [r for r in a if r["problem"] in rows]
    ids = sum(r["greedy_ids"] == rows[r["problem"]]["ids"] for r in shared)
    verdicts = sum(r["greedy_correct"] == rows[r["problem"]]["correct"] for r in shared)
    # Not all of them: the two break ties between equally confident tokens differently, and bf16 makes ties common.
    return [(f"{name}: our greedy decoder matches LLaDA's official generate.py", bool(shared) and ids >= 0.5 * len(shared),
             f"{ids} of {len(shared)} outputs identical, same verdict on {verdicts}")]


def check_baselines(runs: dict[str, list[dict]], out_dir: Path) -> list[tuple]:
    ours, pig, mc, missing = {"entropy": [], "margin": []}, [], [], 0
    for name, records in runs.items():
        scored = read_baselines(out_dir / name)
        for s in (s for r in records for s in r["states"] if s["status"] == "branched"):
            for t in s["targets"]:
                row = scored.get(f"{s['key']}@{t['offset']}")
                missing += row is None
                if row and t["checks"]["same_guess"]:  # Measured Coupling reveals the current top guess
                    ours["entropy"].append(t["checks"]["entropy_drop"])
                    ours["margin"].append(t["checks"]["margin_drop"])
                    pig.append(row["pig_out"])
                    mc.append(row["mc_out"])

    def r(x, y):
        return float(np.corrcoef(x, y)[0, 1]) if len(x) > 2 and np.std(x) > 0 and np.std(y) > 0 else float("nan")
    r_mc, r_pig = r(ours["margin"], mc), r(ours["entropy"], pig)
    return [("official PIG and Measured Coupling code scored every token", not missing and bool(mc), f"{missing} missing"),
            ("Measured Coupling's influence matches a direct measurement", r_mc >= 0.5, f"correlation {r_mc:.2f}, {len(mc)} tokens"),
            ("PIG's estimated influence against a direct measurement", None, f"correlation {r_pig:.2f}, {len(pig)} tokens")]


def report(args) -> bool:
    out, data, official = args.out_dir, args.data_dir, args.official
    checks = check_graders(data, official)
    runs = {name: read_records(out / "a" / name) for name in NAMES}
    n = args.limit or SMOKE_PROBLEMS
    for name in NAMES:
        checks += check_runs(name, runs[name], read_records(out / "b" / name), n)
        checks += check_official_decoder(name, runs[name], out / "official" / f"{name}.json")
        right = sum(r["greedy_correct"] for r in runs[name])
        theirs = published.compare(name, runs[name], data, official)
        note = f"{right} of {len(runs[name])} right"
        if theirs:
            note += (f"; on the {theirs['problems']} problems with published answers, ours {theirs['ours']:.0%}, "
                     f"published {theirs['published']:.0%}")
        checks.append((f"{name}: greedy accuracy", right >= MIN_GSM8K_RIGHT * n / SMOKE_PROBLEMS if name == "gsm8k" else None,
                       note))
    checks += check_baselines(runs, out / "a")
    lines = ["# Smoke test", "", "| Check | Result | Details |", "| --- | --- | --- |"]
    lines += [f"| {what} | {'info' if ok is None else 'PASS' if ok else 'FAIL'} | {detail} |" for what, ok, detail in checks]
    lines += ["", "GSM8K answers (gold / ours / verdict): "
              + ", ".join(f"{g} / {r['greedy_answer']} / {'right' if r['greedy_correct'] else 'wrong'}"
                          for r, g in zip(runs["gsm8k"], _gold(data, runs["gsm8k"])))]
    failed = [what for what, ok, _ in checks if ok is False]
    lines += ["", "**SMOKE TEST PASSED**" if not failed else f"**SMOKE TEST FAILED: {len(failed)} checks**"]
    text = "\n".join(lines) + "\n"
    (out / "summary.md").write_text(text)
    print(text)
    return not failed


def _gold(data_dir: str, records: list[dict]) -> list[str]:
    gold = {p.key: p.gold for p in load_task("gsm8k", data_dir).problems}
    return [gold[r["problem"]] for r in records]


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("command", choices=["decoder", "report"])
    ap.add_argument("--out-dir", required=True, type=Path)
    ap.add_argument("--data-dir", required=True)
    ap.add_argument("--official", required=True, type=Path, help="holds the pig, measured-coupling and llada checkouts")
    ap.add_argument("--model-dir", help="needed by `decoder`")
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--device", default="cuda")
    args = ap.parse_args(argv)
    if args.command == "decoder":
        from pvc.llada import LLaDA

        os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
        torch.use_deterministic_algorithms(True, warn_only=True)
        run_official_decoder(LLaDA(args.model_dir, device=args.device), args.data_dir, args.official,
                             args.out_dir / "official", limit=args.limit)
        return
    passed = args.out_dir / "PASSED"
    passed.unlink(missing_ok=True)
    if not report(args):
        raise SystemExit(1)
    passed.write_text(commit_hash() + "\n")


if __name__ == "__main__":
    main()
