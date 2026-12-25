"""Run the harness on one or more problem sets: one JSON line per problem, resumable, one process per GPU.

  python -m pvc.run --mode branch --tasks gsm8k --data-dir data --model-dir $MODEL --out-dir runs/main --shard 0/3

Modes, in the order they are meant to run:
  smoke   20 reserve problems per set with few seeds and no screening, so that every arm runs
  timing  3 of those problems with the protocol's seeds and no screening, to time the main run
  pilot   100 other reserve problems per set, reference rollouts only: which sets have enough open states?
  branch  the experiment, and the only mode that touches the measurement problems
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
from pvc.config import TIMING_PROBLEMS, RunConfig, config_for
from pvc.tasks import NAMES, Problem, Task, load_task, pool

POOLS = {"smoke": "smoke", "timing": "smoke", "pilot": "pilot", "branch": "measure"}


def run_problem(model, problem: Problem, task: Task, cfg: RunConfig, arms: bool, max_rows: int) -> dict:
    clock = time.perf_counter()
    ids, states = snapshot(model, model.encode_prompt(problem.prompt), cfg, problem.key)
    text = model.decode(ids)
    answer = task.extract(text, problem)
    record = {"problem": problem.key, "greedy_text": text, "greedy_answer": answer,
              "greedy_correct": bool(task.grade([answer], problem)[0]), "greedy_ids": ids,
              "states": [run_state(model, s, problem, task, cfg, arms, max_rows) for s in states]}
    return record | {"seconds": time.perf_counter() - clock}


def finished(path: Path) -> set[str]:
    """Problems already in `path`. A line cut off by a killed job is removed so it can be redone."""
    if not path.exists():
        return set()
    data = path.read_bytes()
    keep = data.rfind(b"\n") + 1
    if keep < len(data):
        with path.open("r+b") as fh:
            fh.truncate(keep)
    return {json.loads(line)["problem"] for line in data[:keep].splitlines()}


def read_records(out_dir: Path) -> list[dict]:
    """Every finished problem in the directory, once, in a fixed order. Files may still be growing."""
    seen: dict[str, dict] = {}
    for path in sorted(out_dir.glob("problems-*.jsonl")):
        for line in path.read_bytes().split(b"\n")[:-1]:
            r = json.loads(line)
            seen.setdefault(r["problem"], r)
    return [seen[key] for key in sorted(seen)]


def prepare_out_dir(out_dir: Path, meta: dict) -> None:
    """Record the run's settings, and refuse to mix two different settings in one directory."""
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / "meta.json"
    if not path.exists():
        tmp = out_dir / f".meta.{os.uname().nodename}.{os.getpid()}"
        tmp.write_text(json.dumps(meta, indent=2) + "\n")
        try:
            os.link(tmp, path)  # atomic: only the first shard creates it
        except FileExistsError:
            pass
        tmp.unlink()
    have = json.loads(path.read_text())
    for field in ("task", "mode", "fingerprint", "n_problems"):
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
    ap.add_argument("--mode", required=True, choices=sorted(POOLS))
    ap.add_argument("--tasks", required=True, nargs="+", choices=NAMES)
    ap.add_argument("--data-dir", required=True, help="holds gsm8k_test.jsonl and MbppPlus.jsonl.gz")
    ap.add_argument("--model-dir", required=True)
    ap.add_argument("--out-dir", required=True, type=Path, help="each set gets its own subdirectory")
    ap.add_argument("--shard", default="0/1", help="i/n: take every n-th problem starting at i")
    ap.add_argument("--limit", type=int, default=None, help="only the first problems of the pool")
    ap.add_argument("--max-rows", type=int, default=64, help="rows per forward pass")
    ap.add_argument("--max-minutes", type=float, default=None, help="stop before starting a problem past this time")
    ap.add_argument("--device", default="cuda")
    args = ap.parse_args(argv)

    from pvc.llada import LLaDA

    # The same problem must give the same record on every GPU.
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    torch.use_deterministic_algorithms(True, warn_only=True)
    limit = args.limit or (TIMING_PROBLEMS if args.mode == "timing" else None)
    shard, n_shards = map(int, args.shard.split("/"))
    model, max_rows, t0 = None, args.max_rows, time.time()
    for name in args.tasks:
        task = load_task(name, args.data_dir)
        cfg = config_for(name, args.mode)
        problems = pool(task, POOLS[args.mode])[:limit]
        out_dir = args.out_dir / name
        prepare_out_dir(out_dir, {"task": name, "mode": args.mode, "fingerprint": cfg.fingerprint(),
                                  "n_problems": len(problems), "config": asdict(cfg), "commit": commit_hash(),
                                  "torch": torch.__version__})
        path = out_dir / f"problems-{shard}of{n_shards}.jsonl"
        done = finished(path) | {r["problem"] for r in read_records(out_dir)}
        todo = [p for p in problems[shard::n_shards] if p.key not in done]
        print(f"{name}, shard {args.shard}: {len(todo)} problems to run, {len(done)} of {len(problems)} already done",
              flush=True)
        if todo and model is None:
            model = LLaDA(args.model_dir, device=args.device)
        with path.open("a") as fh:
            for n, p in enumerate(todo, 1):
                if args.max_minutes is not None and time.time() - t0 > 60 * args.max_minutes:
                    print("time limit reached: submit the same job again to continue", flush=True)
                    return
                while True:
                    try:
                        record = run_problem(model, p, task, cfg, args.mode != "pilot", max_rows)
                        break
                    except torch.OutOfMemoryError:
                        if max_rows <= 4:
                            raise
                        max_rows //= 2
                        print(f"out of GPU memory: going on with {max_rows} rows per pass", flush=True)
                    torch.cuda.empty_cache()  # outside the handler, which still holds the failed pass's tensors
                fh.write(json.dumps(record) + "\n")
                fh.flush()
                states = ", ".join(s["status"] for s in record["states"]) or "no eligible state"
                print(f"[{n}/{len(todo)}] {p.key}: {states} ({record['seconds']:.0f}s)", flush=True)
    if model is not None and model.device.type == "cuda":
        print(f"peak GPU memory {torch.cuda.max_memory_allocated() / 2**30:.1f} GiB", flush=True)


if __name__ == "__main__":
    main()
