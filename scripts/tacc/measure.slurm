#!/bin/bash
#SBATCH -J pvc-measure
#SBATCH -A ASC26098
#SBATCH -p gpu-a100
#SBATCH -N 1
#SBATCH -n 1
#SBATCH -t 12:00:00
#SBATCH -o slurm-%x-%j.out
#SBATCH --no-requeue
#
# Submit from $WORK/pvc/repo:  sbatch scripts/tacc/measure.slurm
# Runs the 600 measurement problems on 3 GPUs. It stops before the time limit; submit it again to continue
# where it left off. The tests run only once all 600 problems are done.

source "$SLURM_SUBMIT_DIR/scripts/tacc/tacc_env.sh"
OUT=${OUT:-$PVC_RESULTS/measure}
start_job "$OUT"
[[ -z "$(git status --porcelain --untracked-files=no)" ]] || die "commit your changes first: the run records its commit"
stage_model

for gpu in $(seq 0 $((PVC_GPUS - 1))); do
    start_worker "$gpu" "$OUT/worker$gpu.log" --mode measure --out-dir "$OUT" --shard "$gpu/$PVC_GPUS" --max-minutes 660
done
wait_workers
"$PVC_PY" -m pvc.analyze "$OUT"
