"""Run the branching harness: one JSON line per problem, resumable, one process per GPU.

  python -m pvc.run --mode measure --model-dir $MODEL --gsm8k test.jsonl --out-dir runs/main --shard 0/3

Modes: `smoke` is 5 reserve problems with a few seeds, `timing` is 3 reserve problems with the protocol's
settings, and `measure` is the experiment. Only `measure` touches the measurement problems.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import time
from dataclasses import asdict
from pathlib import Path

import torch

from pvc.branch import run_state, snapshot
from pvc.config import MEASURE_PROBLEMS, SMOKE, RunConfig
from pvc.gsm8k import Problem, extract, is_correct, load, split

MODES = {"smoke": (SMOKE, "reserve", 5), "timing": (RunConfig(), "reserve", 3),
         "measure": (RunConfig(), "measure", MEASURE_PROBLEMS)}


def run_problem(model, problem: Problem, cfg: RunConfig, max_rows: int) -> dict:
    ids, states = snapshot(model, model.encode_prompt(problem.prompt), cfg, f"gsm8k/{problem.index}")
    answer = extract(model.decode(ids))
    return {"problem": problem.index, "gold": problem.gold, "greedy_answer": answer,
            "greedy_correct": is_correct(answer, problem.gold), "greedy_ids": ids,
            "states": [run_state(model, s, problem.gold, cfg, max_rows) for s in states]}


def finished(path: Path) -> set[int]:
    """Problems already in `path`. A line cut off by a killed job is removed so it can be redone."""
    if not path.exists():
        return set()
    data = path.read_bytes()
    keep = data.rfind(b"\n") + 1
    if keep < len(data):
        with path.open("r+b") as fh:
            fh.truncate(keep)
    return {json.loads(line)["problem"] for line in data[:keep].splitlines()}


def prepare_out_dir(out_dir: Path, meta: dict) -> None:
    """Record the run's settings, and refuse to mix two different settings in one directory."""
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / "meta.json"
    if not path.exists():
        tmp = out_dir / f".meta.{os.getpid()}"
        tmp.write_text(json.dumps(meta, indent=2) + "\n")
        try:
            os.link(tmp, path)  # atomic: only the first shard creates it
        except FileExistsError:
            pass
        tmp.unlink()
    have = json.loads(path.read_text())
    for field in ("fingerprint", "pool", "n_problems"):
        if have[field] != meta[field]:
            raise SystemExit(f"{path} has {field}={have[field]!r}, this run has {meta[field]!r}: use a new --out-dir")


def commit_hash() -> str:
    try:
        return subprocess.run(["git", "describe", "--always", "--dirty", "--abbrev=40"], capture_output=True,
                              text=True, check=True, cwd=Path(__file__).parent).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return "unknown"


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model-dir", required=True)
    ap.add_argument("--gsm8k", required=True, help="official GSM8K test.jsonl")
    ap.add_argument("--out-dir", required=True, type=Path)
    ap.add_argument("--shard", default="0/1", help="i/n: take every n-th problem starting at i")
    ap.add_argument("--mode", required=True, choices=sorted(MODES))
    ap.add_argument("--n-problems", type=int, default=None, help="default: 5 smoke, 3 timing, 600 measure")
    ap.add_argument("--max-rows", type=int, default=64, help="rows per forward pass")
    ap.add_argument("--max-minutes", type=float, default=None, help="stop before starting a problem past this time")
    ap.add_argument("--device", default="cuda")
    args = ap.parse_args(argv)

    from pvc.llada import LLaDA

    cfg, pool, default_n = MODES[args.mode]
    problems = split(load(args.gsm8k), pool)
    n = args.n_problems or default_n
    shard, n_shards = map(int, args.shard.split("/"))
    todo = problems[:n][shard::n_shards]
    prepare_out_dir(args.out_dir, {"fingerprint": cfg.fingerprint(), "pool": pool, "n_problems": n,
                                   "config": asdict(cfg), "commit": commit_hash(), "torch": torch.__version__})
    path = args.out_dir / f"problems-{shard}of{n_shards}.jsonl"
    done = set().union(*(finished(p) if p == path else _read_ids(p) for p in args.out_dir.glob("problems-*.jsonl")))

    model = LLaDA(args.model_dir, device=args.device)
    t0 = time.time()
    print(f"shard {args.shard}: {len(todo)} problems, {sum(p.index in done for p in todo)} already done", flush=True)
    ran = 0
    with path.open("a") as fh:
        for p in todo:
            if p.index in done:
                continue
            if args.max_minutes is not None and time.time() - t0 > 60 * args.max_minutes:
                print("time limit reached: resubmit the same job to continue", flush=True)
                break
            t = time.time()
            record = run_problem(model, p, cfg, args.max_rows)
            record["seconds"] = time.time() - t
            fh.write(json.dumps(record) + "\n")
            fh.flush()
            ran += 1
            status = ", ".join(s["status"] for s in record["states"]) or "no eligible state"
            print(f"[{ran}] problem {p.index}: {status} ({record['seconds']:.0f}s)", flush=True)
    if model.device.type == "cuda":
        print(f"peak GPU memory {torch.cuda.max_memory_allocated() / 2**30:.1f} GiB", flush=True)


def _read_ids(path: Path) -> set[int]:
    """Problems in another shard's file, which may be mid-write."""
    return {json.loads(line)["problem"] for line in path.read_bytes().split(b"\n")[:-1]}


if __name__ == "__main__":
    main()
