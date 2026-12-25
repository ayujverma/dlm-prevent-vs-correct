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
# Steps 1 and 2, the experiment: hold vs commit at uncertain tokens on the sets the pilot kept. GSM8K runs first and
# decides: if step 1 fails there, the job stops. If it runs out of time, submit it again and it continues.
#   sbatch scripts/tacc/branch.slurm

cd "$SLURM_SUBMIT_DIR"
source scripts/tacc/tacc_env.sh
OUT=$RESULTS/branch
[[ -f "$RESULTS/pilot/sets.json" ]] || die "the pilot has not finished yet: sbatch scripts/tacc/pilot.slurm"
[[ -z "$(git status --porcelain --untracked-files=no)" ]] || die "the code has local changes: commit or undo them first"
read -r -a KEPT <<< "$("$PY" -c 'import json, sys; print(*json.load(open(sys.argv[1]))["kept"])' "$RESULTS/pilot/sets.json")"
[[ "${KEPT[0]:-}" == gsm8k ]] || die "the pilot found too few open states on GSM8K, which decides the study"
mkdir -p "$OUT"
job_info
echo "sets kept by the pilot: ${KEPT[*]}"
stage_model

state_of() {  # state_of <set>: unfinished, "stopped at step 1", or go
    "$PY" - "$OUT/$1" <<'PY'
import json, sys
from pathlib import Path
from pvc.config import HEADLINE
report = json.loads((Path(sys.argv[1]) / "report.json").read_text())
if "comparisons" not in report:
    print("unfinished")
else:
    print("go" if report["comparisons"][HEADLINE].get("step1", {}).get("passed") else "stopped at step 1")
PY
}

measure() {  # measure <set...>: all arms, then the baselines, then the tests
    local gpu name minutes=$(((47 * 3600 - SECONDS) / 60))
    echo "== $*, started $(date '+%a %H:%M')"
    for gpu in $(seq 0 $((GPUS - 1))); do
        on_gpu "$gpu" "$OUT/gpu$gpu.log" run --mode branch --tasks "$@" --out-dir "$OUT" --shard "$gpu/$GPUS" \
            --max-minutes "$minutes"
    done
    wait_all || die "a GPU process failed. Submit this job again to continue where it stopped."
    for gpu in $(seq 0 $((GPUS - 1))); do
        on_gpu "$gpu" "$OUT/baselines$gpu.log" baselines --run-dir "${@/#/$OUT/}" --shard "$gpu/$GPUS"
    done
    wait_all || echo "WARNING: the baselines were not all scored. Submit this job again to retry them."
    for name in "$@"; do
        "$PY" -m pvc.analyze "$OUT/$name" --data-dir "$PVC_DATA" --official "$PVC_OFFICIAL"
    done
}

measure gsm8k
if [[ "$(state_of gsm8k)" == go && "${#KEPT[@]}" -gt 1 ]]; then
    measure "${KEPT[@]:1}"
fi
for name in "${KEPT[@]}"; do
    state=$([[ -f "$OUT/$name/report.json" ]] && state_of "$name" || echo "not run")
    [[ "$state" != unfinished ]] || die "time is up with $name unfinished. Submit the same job again to continue."
    echo "$name: $state"
done
echo "DONE. Reports: $OUT/*/summary.md"
