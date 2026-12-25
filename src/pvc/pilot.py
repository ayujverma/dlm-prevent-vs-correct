"""Which problem sets have enough open states? Reads the pilot and writes sets.json, which the main run follows.

  python -m pvc.pilot runs/pilot --timing runs/smoke/timing

An open state is one where 10-90% of the 16 ordinary rollouts end right. Elsewhere one token cannot change the
answer, so nothing is branched there. No arm is run and hold is never compared with commit.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from pvc.config import MEASURE_PROBLEMS, PILOT_PROBLEMS, PROTOCOL, Thresholds
from pvc.published import compare
from pvc.run import commit_hash, read_records
from pvc.tasks import NAMES


def summarize(task: str, records: list[dict], seconds_per_token: float | None = None, th: Thresholds = Thresholds()) -> dict:
    cfg = PROTOCOL[task]
    states = [s for r in records for s in r["states"]]
    opened = [s for s in states if cfg.screen_lo <= s["reference"]["rate"] <= cfg.screen_hi]
    per_problem = sum(min(cfg.targets_per_state, s["n_uncertain"]) for s in opened) / len(records)
    tokens = round(per_problem * MEASURE_PROBLEMS[task])
    out = {"problems": len(records), "greedy_accuracy": float(np.mean([r["greedy_correct"] for r in records])),
           "states": len(states), "open_states": len(opened), "open_share": len(opened) / max(len(states), 1),
           "always_wrong": sum(s["reference"]["rate"] < cfg.screen_lo for s in states),
           "always_right": sum(s["reference"]["rate"] > cfg.screen_hi for s in states),
           "predicted_tokens": tokens, "keep": tokens >= th.min_predicted_tokens}
    if seconds_per_token is not None:
        seconds = np.mean([r["seconds"] for r in records]) * MEASURE_PROBLEMS[task] + tokens * seconds_per_token
        out["predicted_gpu_hours"] = float(seconds / 3600)
    return out


def seconds_per_token(timing_dir: Path) -> float | None:
    """Time to run every arm for one token at the protocol's settings, from the smoke test."""
    states = [s for r in read_records(timing_dir) for s in r["states"] if s["status"] == "branched"]
    tokens = sum(len(s["targets"]) for s in states)
    return sum(s["seconds"]["arms"] for s in states) / tokens if tokens else None


def summary(sets: dict[str, dict], kept: list[str], gpus: int) -> str:
    lines = ["# Pilot: which sets have enough open states?", "",
             "| Set | Greedy accuracy | Open states | Always wrong | Always right | Tokens expected in the main run | Kept |",
             "| --- | ---: | ---: | ---: | ---: | ---: | --- |"]
    for name, s in sets.items():
        lines.append(f"| {name} | {s['greedy_accuracy']:.0%} | {s['open_states']} of {s['states']} ({s['open_share']:.0%}) | "
                     f"{s['always_wrong']} | {s['always_right']} | {s['predicted_tokens']} | {'yes' if s['keep'] else 'no'} |")
    lines += ["", f"A set needs at least {Thresholds().min_predicted_tokens} expected tokens. Kept: {', '.join(kept) or 'none'}."]
    hours = [sets[k].get("predicted_gpu_hours") for k in kept]
    if kept and None not in hours:
        lines.append(f"Expected time of the main run on {gpus} GPUs: "
                     + ", ".join(f"{k} {h / gpus:.1f} h" for k, h in zip(kept, hours))
                     + f" (total {sum(hours) / gpus:.1f} h).")
    for name, s in sets.items():
        if p := s.get("published"):
            lines.append(f"On {p['problems']} of the same {name} problems, published LLaDA-8B answers score {p['published']:.0%} "
                         f"with our grader and ours {p['ours']:.0%} (they used {p['setting']}).")
    if "gsm8k" not in kept:
        lines.append("GSM8K decides the study and was not kept, so stop here.")
    return "\n".join(lines) + "\n"


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("pilot_dir", type=Path)
    ap.add_argument("--timing", type=Path, default=None, help="timing runs of the smoke test, one folder per set")
    ap.add_argument("--gpus", type=int, default=3)
    ap.add_argument("--data-dir", help="with --official: compare greedy accuracy with published answers")
    ap.add_argument("--official", type=Path, help="folder with the official repositories")
    args = ap.parse_args(argv)
    sets = {}
    for name in NAMES:
        meta = json.loads((args.pilot_dir / name / "meta.json").read_text())
        records = read_records(args.pilot_dir / name)
        if meta["mode"] != "pilot" or meta["fingerprint"] != PROTOCOL[name].fingerprint():
            raise SystemExit(f"{args.pilot_dir / name} is not a pilot run with the protocol's settings")
        if len(records) < PILOT_PROBLEMS:
            raise SystemExit(f"{name}: {len(records)} of {PILOT_PROBLEMS} pilot problems done. Submit the pilot again.")
        timing = args.timing / name if args.timing else None
        sets[name] = summarize(name, records, seconds_per_token(timing) if timing and timing.is_dir() else None)
        if args.official and args.data_dir and (theirs := compare(name, records, args.data_dir, args.official)):
            sets[name]["published"] = theirs
    kept = [name for name in NAMES if sets[name]["keep"]]
    (args.pilot_dir / "sets.json").write_text(json.dumps({"kept": kept, "sets": sets, "commit": commit_hash()}, indent=2)
                                              + "\n")
    text = summary(sets, kept, args.gpus)
    (args.pilot_dir / "summary.md").write_text(text)
    print(text)


if __name__ == "__main__":
    main()
