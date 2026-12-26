#!/bin/bash
#SBATCH -J pvc
#SBATCH -A ASC26098
#SBATCH -p gpu-a100
#SBATCH -N 1
#SBATCH -n 1
#SBATCH -t 06:00:00
#SBATCH -o slurm-pvc-pilot-%j.out
#SBATCH --dependency=singleton
#SBATCH --no-requeue
#
# The pilot, 1-2 hours: 100 other reserve problems per set, 16 ordinary rollouts per state, no arms. Counts the
# states where 10-90% of the rollouts end right, and decides which sets the main run uses. If it stops early,
# submit it again and it continues.
#   sbatch scripts/tacc/pilot.slurm

set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
source scripts/tacc/tacc_env.sh
[[ -f "$RESULTS/smoke/passed/PASSED" ]] || die "the smoke test has not passed yet: sbatch scripts/tacc/smoke.slurm"
OUT=$RESULTS/pilot
mkdir -p "$OUT"
check_node
stage_model

echo "== pilot, started $(date +%H:%M)"
for gpu in $(seq 0 $((GPUS - 1))); do
    on_gpu "$gpu" "$OUT/gpu$gpu.log" run --mode pilot --tasks gsm8k mbpp sudoku --out-dir "$OUT" \
        --shard "$gpu/$GPUS" --max-minutes 330
done
wait_all || die "a GPU process failed. Submit this job again to continue where it stopped."
"$PY" -m pvc.pilot "$OUT" --timing "$RESULTS/smoke/passed/timing" --gpus "$GPUS" --data-dir "$PVC_DATA" \
    --official "$PVC_OFFICIAL"
echo "Next, if it is not already in the queue: sbatch scripts/tacc/branch.slurm"
