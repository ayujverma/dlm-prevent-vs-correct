#!/bin/bash
#SBATCH -J pvc
#SBATCH -A ASC26098
#SBATCH -p gpu-a100
#SBATCH -N 1
#SBATCH -n 1
#SBATCH -t 48:00:00
#SBATCH -o slurm-pvc-branch-%j.out
#SBATCH --dependency=singleton
#SBATCH --no-requeue
#
# Steps 1 and 2, the experiment: hold vs commit at uncertain tokens, on the sets the pilot kept. GSM8K runs first and
# decides: if step 1 fails there, the other sets are not run. If it stops early, submit it again and it continues.
#   sbatch scripts/tacc/branch.slurm

set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
source scripts/tacc/tacc_env.sh
OUT=$RESULTS/branch
AGAIN="Submit the same job again to continue: sbatch scripts/tacc/branch.slurm"
[[ -f "$RESULTS/pilot/sets.json" ]] || die "the pilot has not finished yet: sbatch scripts/tacc/pilot.slurm"
[[ -z "$(git status --porcelain --untracked-files=no)" ]] || die "the code has local changes: commit or undo them first"
KEPT=$("$PY" -c 'import json, sys; print(*json.load(open(sys.argv[1]))["kept"])' "$RESULTS/pilot/sets.json")
echo "sets kept by the pilot: ${KEPT:-none}"
[[ "$KEPT" == gsm8k* ]] || die "the pilot found too few open states on GSM8K, which decides the study"
mkdir -p "$OUT"
check_node
stage_model

report() {  # report <set> <field>
    "$PY" -c 'import json, sys; print(json.load(open(sys.argv[1])).get(sys.argv[2]))' "$OUT/$1/report.json" "$2"
}

measure() {  # measure <set>: every arm, then the baselines, then the tests
    local gpu minutes=$(((47 * 3600 - SECONDS) / 60))
    echo "== $1, started $(date '+%a %H:%M')"
    for gpu in $(seq 0 $((GPUS - 1))); do
        on_gpu "$gpu" "$OUT/$1-gpu$gpu.log" run --mode branch --tasks "$1" --out-dir "$OUT" --shard "$gpu/$GPUS" \
            --max-minutes "$minutes"
    done
    wait_all || die "a GPU process failed. $AGAIN"
    for gpu in $(seq 0 $((GPUS - 1))); do
        on_gpu "$gpu" "$OUT/$1-baselines$gpu.log" baselines --run-dir "$OUT/$1" --shard "$gpu/$GPUS"
    done
    wait_all || echo "WARNING: the baselines were not all scored. Submit this job again to retry them."
    "$PY" -m pvc.analyze "$OUT/$1" --data-dir "$PVC_DATA" --official "$PVC_OFFICIAL" || die "$1 was not analysed. $AGAIN"
    if [[ "$(report "$1" step1_passed)" == None ]]; then
        echo "TIME IS UP before $1 was finished. Nothing is lost. $AGAIN"
        exit
    fi
}

for name in $KEPT; do
    measure "$name"
    if [[ "$name" == gsm8k && "$(report gsm8k step1_passed)" != True ]]; then
        echo "GSM8K did not pass step 1, so the other sets are not run."
        break
    fi
done
echo "DONE. Reports: $OUT/*/summary.md"
for name in $KEPT; do
    [[ ! -f "$OUT/$name/report.json" ]] || echo "  $name: $(report "$name" verdict)"
done
