#!/bin/bash
#SBATCH -J pvc-smoke
#SBATCH -A ASC26098
#SBATCH -p gpu-a100
#SBATCH -N 1
#SBATCH -n 1
#SBATCH -t 01:30:00
#SBATCH -o slurm-%x-%j.out
#SBATCH --no-requeue
#
# Submit from $WORK/pvc/repo:  sbatch scripts/tacc/smoke.slurm
# GPU 0: 5 problems with a few seeds. GPU 1: 3 problems with the protocol's settings, to time the real run.
# Both use reserve problems, and neither is a result.

source "$SLURM_SUBMIT_DIR/scripts/tacc/tacc_env.sh"
OUT=$PVC_RESULTS/smoke/$SLURM_JOB_ID
start_job "$OUT"
"$PVC_PY" -m pytest -q -p no:cacheprovider
stage_model

start_worker 0 "$OUT/smoke.log" --mode smoke --out-dir "$OUT/smoke"
start_worker 1 "$OUT/timing.log" --mode timing --out-dir "$OUT/timing"
wait_workers
tail -n 5 "$OUT/smoke.log" "$OUT/timing.log"
"$PVC_PY" -m pvc.analyze "$OUT/smoke"
"$PVC_PY" -m pvc.analyze "$OUT/timing"
"$PVC_PY" - "$OUT/timing/report.json" "$PVC_GPUS" <<'EOF'
import json, sys
b = json.load(open(sys.argv[1]))["bookkeeping"]
hours = b["seconds_per_problem"] * 600 / int(sys.argv[2]) / 3600
print(f"full run, extrapolated from {b['problems']} problems: about {hours:.0f} hours on one node")
EOF
echo "SMOKE PASSED: $OUT"
