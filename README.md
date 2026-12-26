# Prevent vs correct in diffusion language models

When LLaDA is unsure about a token, is it better to **hold it back** until its neighbours are filled, or to
**commit it early**, and can the model itself tell which? This repo branches both choices from the same decoding
state, gives each the same number of passes, and checks which one ends in the right answer, token by token.

[PROTOCOL.md](PROTOCOL.md) fixes the design and the go/no-go rules. There are no results yet.

## Running on Lonestar6

On a login node:

```bash
mkdir -p $WORK/pvc && cd $WORK/pvc
git clone -b claude/project-thread-f25spk https://github.com/ayujverma/dlm-prevent-vs-correct.git repo
cd repo
bash scripts/tacc/setup.sh
```

Setup takes a minute or two. It reuses the Python environment, LLaDA-8B and datasets that `dlm-cw` and
`llada-span-repair` left on TACC, and fetches the official code of the baselines. It ends with `SETUP DONE`. If no
environment is left, it says which job builds one.

Then submit the three jobs, one after the other or all at once. They wait for each other, and each one stops within
a minute if the one before it did not pass.

| Job | Command | Time on one 3-GPU node | Ends with |
| --- | --- | --- | --- |
| Smoke test (step 0) | `sbatch scripts/tacc/smoke.slurm` | About 45 minutes | `SMOKE TEST PASSED`, or what failed |
| Pilot | `sbatch scripts/tacc/pilot.slurm` | 1–2 hours | Which sets are kept, and the time the last job needs |
| Main run (steps 1 and 2) | `sbatch scripts/tacc/branch.slurm` | 10–20 hours for GSM8K, plus the other sets if step 1 passes | A verdict per set: `GO` or `STOP` |

The times are estimates until the smoke test has measured them. The pilot and the main run can be submitted again if
they stop early, and continue where they were. Output goes to `slurm-pvc-*.out` in this folder, and results to
`$WORK/pvc/results`.

## Code

| File | What it does |
| --- | --- |
| `pvc/config.py` | Every fixed number and threshold |
| `pvc/tasks/` | GSM8K, MBPP and Sudoku: prompts, answer extraction, grading, splits |
| `pvc/decode.py` | LLaDA's blockwise decoding, with noise that can be replayed across arms |
| `pvc/branch.py` | States, uncertain tokens, influence and the three arms |
| `pvc/run.py` | Resumable runner, one JSON line per problem |
| `pvc/baselines.py` | Scores the same tokens with the official PIG and Measured Coupling code |
| `pvc/analyze.py` | Steps 1 and 2, in order. Refuses to test smoke runs or unfinished runs |
| `pvc/pilot.py`, `pvc/smoke.py` | Reports of the pilot and the smoke test |
| `pvc/published.py` | Compares our accuracy with published LLaDA-8B answers to the same problems |
| `scripts/power.py` | How often the rules say go on simulated data |

## Tests (CPU, about 2 minutes)

```bash
pip install -e ".[dev]" && python -m pytest
```

They include toy worlds where the right winner can be computed exactly. The tests of the official code are skipped
unless `PVC_OFFICIAL` points to a folder with the `pig`, `measured-coupling` and `llada` repositories, as `setup.sh`
lays them out.
