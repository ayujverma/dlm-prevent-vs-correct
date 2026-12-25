#!/bin/bash
#SBATCH -J pvc
#SBATCH -A ASC26098
#SBATCH -p gpu-a100
#SBATCH -N 1
#SBATCH -n 1
#SBATCH -t 02:00:00
#SBATCH -o slurm-pvc-smoke-%j.out
#SBATCH --dependency=singleton
#SBATCH --no-requeue
#
# Step 0, about 45 minutes: 20 reserve problems per set, each run twice on different GPUs. Checks that the arms are
# deterministic, that grading is right, that the greedy decoder matches LLaDA's own, and that the official baseline
# code gives sensible numbers. Then it times the main run. Ends with SMOKE TEST PASSED or a list of what failed.
#   sbatch scripts/tacc/smoke.slurm

cd "$SLURM_SUBMIT_DIR"
source scripts/tacc/tacc_env.sh
OUT=$RESULTS/smoke/$SLURM_JOB_ID
SETS=(gsm8k mbpp sudoku)
mkdir -p "$OUT"
job_info

echo "== unit tests"
CUDA_VISIBLE_DEVICES="" PVC_OFFICIAL=$PVC_OFFICIAL "$PY" -m pytest -p no:cacheprovider > "$OUT/tests.log" 2>&1 \
    || { tail -n 60 "$OUT/tests.log"; die "the unit tests failed"; }
tail -n 1 "$OUT/tests.log"

echo "== model"
stage_model
awk '{print $1 "  " $3}' "$MANIFEST" | (cd "$MODEL" && sha256sum -c --quiet) \
    || die "the files in $PVC_MODEL differ from the official LLaDA-8B-Instruct"
echo "all files match the official release"

echo "== problems, started $(date +%H:%M)"
first() {
    run --mode smoke --tasks "${SETS[@]}" --out-dir "$OUT/a" && baselines --run-dir "${SETS[@]/#/$OUT/a/}"
}
third() {
    "$PY" -m pvc.smoke decoder --out-dir "$OUT" --data-dir "$PVC_DATA" --official "$PVC_OFFICIAL" --model-dir "$MODEL" \
        && run --mode timing --tasks "${SETS[@]}" --out-dir "$OUT/timing"
}
on_gpu 0 "$OUT/gpu0.log" first
on_gpu 1 "$OUT/gpu1.log" run --mode smoke --tasks "${SETS[@]}" --out-dir "$OUT/b"
on_gpu 2 "$OUT/gpu2.log" third
wait_all || die "a GPU process failed"

echo "== checks, started $(date +%H:%M)"
"$PY" -m pvc.smoke report --out-dir "$OUT" --data-dir "$PVC_DATA" --official "$PVC_OFFICIAL" \
    || die "the smoke test failed: see the table above, also in $OUT/summary.md"
ln -sfn "$SLURM_JOB_ID" "$RESULTS/smoke/passed"
echo "Next, if it is not already in the queue: sbatch scripts/tacc/pilot.slurm"
