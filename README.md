# Prevent vs correct in diffusion language models

When LLaDA is unsure about a token, is it better to **hold it back** until its neighbours are filled, or to
**commit it now and redo it** afterwards? This repo branches both from the same decoding state, gives each the
same number of passes, and measures which one ends in the right answer, token by token.

[PROTOCOL.md](PROTOCOL.md) fixes the design and the pass/fail thresholds. There are no results yet.

## Code

| File | What it does |
| --- | --- |
| `pvc/config.py` | Every fixed number and threshold |
| `pvc/decode.py` | LLaDA's blockwise decoding, with noise that can be replayed across arms |
| `pvc/branch.py` | Snapshots, token selection, signals and the three arms |
| `pvc/run.py` | Resumable runner, one JSON line per problem |
| `pvc/analyze.py` | The three tests, in order. Refuses to test smoke runs or unfinished runs |
| `scripts/power.py` | Simulated pass rates for known effect sizes |

## Tests (CPU, seconds)

```bash
pip install -e ".[dev]" && python -m pytest
```

They include a toy world where the right winner can be computed exactly.

## Running on Lonestar6 (gpu-a100)

This reuses the venv, model and GSM8K file that `llada-span-repair` set up under `sv_t2m`.

```bash
git clone https://github.com/ayujverma/dlm-prevent-vs-correct "$WORK/pvc/repo" && cd "$WORK/pvc/repo"
sbatch scripts/tacc/smoke.slurm     # 5-problem smoke test, plus a time estimate for the full run
sbatch scripts/tacc/measure.slurm   # the experiment; submit again until all 600 problems are done
```

Results go to `$WORK/pvc/results`. Set `PVC_VENV`, `PVC_HF_MODEL` or `PVC_GSM8K` if yours live elsewhere.
