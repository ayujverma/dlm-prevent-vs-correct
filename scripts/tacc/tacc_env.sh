# Settings and helpers shared by the jobs. The .slurm files source it; do not run it directly.
# shellcheck shell=bash disable=SC2034

set -euo pipefail
die() { echo "ERROR: $*" >&2; exit 1; }

[[ -n "${SLURM_JOB_ID:-}" && -n "${WORK:-}" ]] || die "submit this with sbatch on Lonestar6"
[[ -f "$WORK/pvc/env.sh" ]] || die "run setup first, on a login node: bash scripts/tacc/setup.sh"
# shellcheck source=/dev/null
source "$WORK/pvc/env.sh"  # PVC_VENV, PVC_MODEL, PVC_DATA, PVC_OFFICIAL
PY=$PVC_VENV/bin/python
RESULTS=$WORK/pvc/results
MANIFEST=$PWD/scripts/tacc/llada-8b-instruct.txt
GPUS=3
[[ -x "$PY" ]] || die "$PVC_VENV is gone (SCRATCH is purged after 10 days): run scripts/tacc/setup.sh again"
[[ -d "$PVC_MODEL" && -d "$PVC_DATA" && -d "$PVC_OFFICIAL" ]] || die "files moved: run scripts/tacc/setup.sh again"

LOCAL=/tmp/pvc_$SLURM_JOB_ID  # on the node's own disk, removed when the job ends
mkdir -p "$LOCAL"
trap 'rm -rf "$LOCAL"' EXIT

export PYTHONPATH=$PWD/src PYTHONNOUSERSITE=1 PYTHONUNBUFFERED=1 OMP_NUM_THREADS=8
export HF_HOME=$LOCAL/hf HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false
export USE_HUB_KERNELS=0  # transformers 5 would otherwise try to download layer kernels, and compute nodes are offline
export CUDA_DEVICE_ORDER=PCI_BUS_ID PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True CUBLAS_WORKSPACE_CONFIG=:4096:8

check_node() {  # the right GPUs, all of them usable from torch
    echo "job $SLURM_JOB_ID on $(hostname), commit $(git describe --always --dirty --abbrev=12), $(date)"
    nvidia-smi --query-gpu=index,name,memory.total,driver_version --format=csv,noheader
    "$PY" - "$GPUS" <<'PY'
import sys
import numpy, torch, transformers
print(f"torch {torch.__version__}, transformers {transformers.__version__}, numpy {numpy.__version__}")
names = [torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())]
if len(names) != int(sys.argv[1]) or not all("A100" in n for n in names):
    sys.exit(f"ERROR: expected {sys.argv[1]} A100s, torch sees {names}")
for i in range(len(names)):
    x = torch.ones(512, 512, device=f"cuda:{i}", dtype=torch.bfloat16)
    if float((x @ x)[0, 0]) != 512:
        sys.exit(f"ERROR: GPU {i} gives wrong results")
PY
}

stage_model() {  # copies the model to the node's own disk, so that three processes don't read it over the network
    MODEL=$PVC_MODEL
    if [[ "$(df -BG --output=avail /tmp | tail -1 | tr -dc '0-9')" -ge 25 ]]; then
        MODEL=$LOCAL/llada
        mkdir -p "$MODEL"
        cut -d' ' -f3 "$MANIFEST" | xargs -P 6 -I{} cp -L "$PVC_MODEL/{}" "$MODEL/"
    fi
    echo "model at $MODEL"
}

PIDS=() LOGS=()
on_gpu() {  # on_gpu <gpu> <log> <command...>: runs a command or function on one GPU, in the background
    local gpu=$1 log=$2
    shift 2
    # Each GPU gets its own copy of LLaDA's modelling code, because transformers cannot write it safely in parallel.
    CUDA_VISIBLE_DEVICES=$gpu HF_MODULES_CACHE=$LOCAL/modules$gpu "$@" >> "$log" 2>&1 &
    PIDS+=("$!")
    LOGS+=("$log")
}

wait_all() {  # fails if any background command failed, and shows why
    local i failed=0
    for i in "${!PIDS[@]}"; do
        if ! wait "${PIDS[$i]}"; then
            echo "---- failed: the end of ${LOGS[$i]}"
            tail -n 40 "${LOGS[$i]}"
            failed=1
        fi
    done
    PIDS=() LOGS=()
    return "$failed"
}

run() { "$PY" -m pvc.run --data-dir "$PVC_DATA" --model-dir "$MODEL" "$@"; }
baselines() { "$PY" -m pvc.baselines --official "$PVC_OFFICIAL" --model-dir "$MODEL" "$@"; }
