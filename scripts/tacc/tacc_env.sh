# Shared environment and guardrails for Lonestar6 gpu-a100 jobs (3x A100 40GB per node).
# Source this file; do not execute it directly.
#
# Reuses what llada-span-repair already installed: its venv, LLaDA-8B-Instruct and the GSM8K test file.

set -euo pipefail

die() { echo "ERROR: $*" >&2; exit 1; }

[[ -n "${WORK:-}" && -n "${SCRATCH:-}" ]] || die "WORK and SCRATCH must be set (this script runs on TACC only)"

PVC_REPO=${PVC_REPO:-$WORK/pvc/repo}
PVC_RESULTS=${PVC_RESULTS:-$WORK/pvc/results}
PVC_VENV=${PVC_VENV:-$SCRATCH/sv_t2m/venv}
PVC_HF_MODEL=${PVC_HF_MODEL:-$WORK/sv_t2m/hf/LLaDA-8B-Instruct}
PVC_GSM8K=${PVC_GSM8K:-$WORK/sv_t2m/data/raw/gsm8k_test.jsonl}
PVC_PY=$PVC_VENV/bin/python
PVC_GPUS=3

start_job() {  # start_job <out_dir>
    [[ -n "${SLURM_JOB_ID:-}" ]] || die "submit this with sbatch (never run the model on a login node)"
    [[ "${SLURM_JOB_PARTITION:-}" == gpu-a100 ]] || die "partition '${SLURM_JOB_PARTITION:-}' != gpu-a100"
    [[ -d "$PVC_REPO/.git" ]] || die "$PVC_REPO is not a git checkout"
    [[ "$(cd "$SLURM_SUBMIT_DIR" && pwd -P)" == "$(cd "$PVC_REPO" && pwd -P)" ]] || die "submit from $PVC_REPO"
    [[ -x "$PVC_PY" ]] || die "$PVC_PY missing: rebuild it with llada-span-repair's scripts/tacc/setup_env.sh"
    [[ -f "$PVC_HF_MODEL/config.json" ]] || die "$PVC_HF_MODEL missing: run llada-span-repair's download_hf.sh"
    [[ -f "$PVC_GSM8K" ]] || die "$PVC_GSM8K missing: run llada-span-repair's download_data.sh"
    cd "$PVC_REPO"
    export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONNOUSERSITE=1 PYTHONUNBUFFERED=1
    export HF_HOME=$SCRATCH/pvc/hf-cache PYTHONPATH=$PVC_REPO/src CUDA_DEVICE_ORDER=PCI_BUS_ID
    mkdir -p "$1"
    nvidia-smi --query-gpu=index,name,memory.total,driver_version --format=csv,noheader | tee "$1/gpus.txt"
    [[ "$(grep -c A100 "$1/gpus.txt")" -ge "$PVC_GPUS" ]] || die "expected $PVC_GPUS A100s"
    echo "commit $(git rev-parse HEAD)"
}

# Copy the model to node-local /tmp once so the workers don't all read it from Lustre. Sets MODEL_PATH.
stage_model() {
    MODEL_PATH=$PVC_HF_MODEL
    local avail_gb
    avail_gb=$(df -BG --output=avail /tmp | tail -1 | tr -dc '0-9')
    if [[ "${avail_gb:-0}" -ge 25 ]]; then
        trap 'rm -rf "/tmp/pvc_${SLURM_JOB_ID}"' EXIT
        mkdir -p "/tmp/pvc_${SLURM_JOB_ID}"
        cp -r "$PVC_HF_MODEL" "/tmp/pvc_${SLURM_JOB_ID}/"
        MODEL_PATH=/tmp/pvc_${SLURM_JOB_ID}/$(basename "$PVC_HF_MODEL")
    fi
    echo "model path: $MODEL_PATH"
}

# One independent process per GPU, no DDP.
WORKER_PIDS=()
WORKER_LOGS=()

start_worker() {  # start_worker <gpu_index> <log_file> <pvc.run arguments...>
    local gpu=$1 log=$2
    shift 2
    CUDA_VISIBLE_DEVICES=$gpu "$PVC_PY" -m pvc.run --model-dir "$MODEL_PATH" --gsm8k "$PVC_GSM8K" "$@" \
        >> "$log" 2>&1 &
    WORKER_PIDS+=("$!")
    WORKER_LOGS+=("$log")
}

wait_workers() {
    local i fail=0
    for i in "${!WORKER_PIDS[@]}"; do
        wait "${WORKER_PIDS[$i]}" || { echo "worker $i failed:"; tail -n 30 "${WORKER_LOGS[$i]}"; fail=1; }
    done
    [[ "$fail" -eq 0 ]] || die "one or more workers failed"
}
