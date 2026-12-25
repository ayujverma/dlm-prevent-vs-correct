"""Score every branched token with the two published influence methods, running their authors' own code.

  python -m pvc.baselines --run-dir runs/main/gsm8k --official $PVC_OFFICIAL --model-dir $MODEL --shard 0/3

PIG (quentin-fruytier/pig-dlm-release): its released adapter estimates D[i, j], the drop in the entropy of token i
when token j is committed, and its calibration tables turn that into the chance that a token committed now is wrong.
Measured Coupling (taloved1/measured-coupling): commits every candidate in turn, measures D[i, j], the drop in the
log-odds of token i when token j is committed, and turns that into a commit score. The paper's fast version measures
the 12 most confident candidates only. This uses its direct version, which measures them all.

Both are read at the same state as our influence: right after the easy set. The one exception is PIG's price of
committing token i together with the easy set, which is read before it.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import math
import sys
from pathlib import Path

import numpy as np
import torch

from pvc.run import read_records

MC_TAU, MC_ROUNDS = 0.9, 2  # the paper's GSM8K setting


class Official:
    """The two repositories, sharing one LLaDA built from PIG's copy of the modelling code."""

    def __init__(self, official: Path, model_dir: str | Path, device: str = "cuda", dtype=torch.bfloat16):
        sys.path.insert(0, str(official / "pig"))
        import pig
        from pig.backbones.llada import LLaDAConfig, LLaDAModelLM
        from pig.llada import LLaDADecoder

        config = LLaDAConfig.from_pretrained(model_dir)
        model = LLaDAModelLM.from_pretrained(model_dir, config=config, dtype=dtype, use_kernels=False)
        self.pig = pig
        self.decoder = LLaDADecoder(official / "pig" / "assets" / "llada" / "fde.safetensors", device=device, model=model,
                                    tokenizer=False)  # we only pass token ids
        self.tables = pig.load_tables("llada")
        self.mc = _load_file("mf_select", official / "measured-coupling" / "measured_coupling" / "llada" / "mf_select.py")

    def _read(self, x: torch.Tensor, prompt_len: int, mask_id: int, previous: np.ndarray | None) -> dict:
        """One round of LLaDADecoder.generate up to its selection rule."""
        dec, lo, hi = self.decoder, prompt_len, len(x)
        H, conf, _, A = dec._read(x, lo, hi)
        sub = A[lo:hi, lo:hi]
        attention = (0.5 * (sub + sub.T)).astype(np.float16).astype(np.float32)
        committed = set((x[lo:hi] != mask_id).nonzero()[:, 0].tolist())
        D = dec._influence(x, lo, hi, H, conf, committed, attention, attention if previous is None else previous)
        return {"H": H, "conf": conf, "D": D, "attention": attention}

    def pig_signals(self, x: torch.Tensor, easy: dict[int, int], prompt_len: int, mask_id: int,
                    targets: list[tuple[int, list[int]]]) -> list[dict[str, float]]:
        """Positions count from the end of the prompt."""
        pig = self.pig
        before = self._read(x, prompt_len, mask_id, None)
        x = x.clone()
        for p, token in easy.items():
            x[prompt_len + p] = token
        after = self._read(x, prompt_len, mask_id, before["attention"])
        H, D, conf = after["H"], after["D"], after["conf"]
        out = []
        for i, hood in targets:
            with_easy = pig.aggregate_influence(before["D"], i, pig.confidence_order(list(easy), before["conf"]))
            window = pig.confidence_order(hood, conf)
            table = self.tables["entropy"]
            out.append({
                "pig_price": self.tables["confidence"](float(before["conf"][i]), with_easy),
                # predicted errors avoided at i by waiting for its neighbours, and at the neighbours by waiting for i
                "pig_gain_hold": pig.waiting_gain(hood, [i], H, D, table),
                "pig_gain_commit": pig.waiting_gain([i], window, H, D, table),
                "pig_out": float(D[hood, i].sum()),
                "pig_in": float(D[i, hood].sum()),
            })
        return out

    @torch.no_grad()
    def mc_signals(self, x: torch.Tensor, block: tuple[int, int], mask_id: int,
                   targets: list[tuple[int, list[int]]]) -> list[dict[str, float]]:
        """x holds the state after the easy set. Positions count from the start of `block`."""
        mc, (start, end) = self.mc, block
        pos = (x[start:end] == mask_id).nonzero()[:, 0] + start
        logits = self.decoder.model(x[None]).logits[0, pos].float()
        probs, tok = logits.softmax(-1), logits.argmax(-1)
        _, _, c0, _ = mc.mean_field_commit(probs, use_pairwise=False)
        margin, probs_after = mc.oracle_coupling(self.decoder.model, x, pos, tok)
        D = mc.coupling_from_oracle("oracle_signed", c0, probs, margin, probs_after)
        _, q, _, D = mc.mean_field_commit(probs, tau=MC_TAU, R=MC_ROUNDS, D=D)
        row = {int(p) - start: k for k, p in enumerate(pos)}
        score = torch.logit(q, eps=1e-6)
        out = []
        for i, hood in targets:
            others = [row[j] for j in hood]
            out.append({"mc_score": float(score[row[i]]), "mc_out": float(D[others, row[i]].sum()),
                        "mc_in": float(D[row[i], others].sum())})
        return out

    def score(self, state: dict, block_length: int, mask_id: int) -> dict:
        """Both methods' signals for every target of one branched state."""
        x = torch.tensor(state["x"], device=self.decoder.device)
        offset = state["block"] * block_length
        start = state["prompt_len"] + offset
        easy = {offset + j: token for j, token in state["easy"]}
        targets = [(t["offset"], t["neighbours"]) for t in state["targets"]]
        pig = self.pig_signals(x, easy, state["prompt_len"], mask_id,
                               [(offset + i, [offset + j for j in hood]) for i, hood in targets])
        for p, token in easy.items():
            x[state["prompt_len"] + p] = token
        mc = self.mc_signals(x, (start, start + block_length), mask_id, targets)
        signals = {str(i): p | m for (i, _), p, m in zip(targets, pig, mc)}
        if not all(math.isfinite(v) for s in signals.values() for v in s.values()):
            raise ValueError(f"non-finite baseline signal at {state['key']}: {signals}")
        return {"key": state["key"], "targets": signals}


def _load_file(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run-dir", required=True, type=Path, nargs="+", help="finished runs, one per problem set")
    ap.add_argument("--official", required=True, type=Path, help="holds the pig and measured-coupling checkouts")
    ap.add_argument("--model-dir", required=True)
    ap.add_argument("--shard", default="0/1")
    ap.add_argument("--device", default="cuda")
    args = ap.parse_args(argv)

    shard, n_shards = map(int, args.shard.split("/"))
    official = None
    for run_dir in args.run_dir:
        block_length = json.loads((run_dir / "meta.json").read_text())["config"]["block_length"]
        path = run_dir / f"baselines-{shard}of{n_shards}.jsonl"
        done = _finished(path)
        states = [s for r in read_records(run_dir) for s in r["states"] if s["status"] == "branched"]
        todo = [s for s in states[shard::n_shards] if s["key"] not in done]
        print(f"{run_dir.name}, shard {args.shard}: {len(todo)} states to score", flush=True)
        if todo and official is None:
            official = Official(args.official, args.model_dir, args.device)
        with path.open("a") as fh:
            for s in todo:
                mask_id = official.decoder.model.config.mask_token_id
                fh.write(json.dumps(official.score(s, block_length, mask_id)) + "\n")
                fh.flush()


def _finished(path: Path) -> set[str]:
    """State keys already scored. A line cut off by a killed job is removed so it can be redone."""
    if not path.exists():
        return set()
    data = path.read_bytes()
    keep = data.rfind(b"\n") + 1
    if keep < len(data):
        with path.open("r+b") as fh:
            fh.truncate(keep)
    return {json.loads(line)["key"] for line in data[:keep].splitlines()}


if __name__ == "__main__":
    main()
