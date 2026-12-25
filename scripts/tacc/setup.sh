#!/bin/bash
# Run once on a Lonestar6 login node, from the repository folder:   bash scripts/tacc/setup.sh
#
# Finds the Python environment, LLaDA-8B-Instruct and the datasets that dlm-cw and llada-span-repair left on TACC,
# fetches the official code of the baselines at fixed commits, and writes the paths to $WORK/pvc/env.sh for the jobs.
# It uses no GPU, does not import torch, changes nothing outside $WORK/pvc, and is safe to run again.
# If a path is somewhere else, set it first, e.g.   PVC_MODEL=/path/to/LLaDA-8B-Instruct bash scripts/tacc/setup.sh

set -euo pipefail
die() { echo "ERROR: $*" >&2; exit 1; }

[[ -n "${WORK:-}" && -n "${SCRATCH:-}" ]] || die "WORK and SCRATCH are not set: run this on Lonestar6"
[[ -z "${SLURM_JOB_ID:-}" ]] || die "run this on a login node, not inside a job"
REPO=$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd -P)
ROOT=$WORK/pvc
MANIFEST=$REPO/scripts/tacc/llada-8b-instruct.txt
MODEL_URL=https://huggingface.co/GSAI-ML/LLaDA-8B-Instruct/resolve/08b83a6feb34df1a6011b80c3c00c7563e963b07
mkdir -p "$ROOT/data" "$ROOT/official" "$ROOT/results"

echo "[1/4] Python environment"
check_env() {  # prints the versions, or what is missing and fails
    "$1/bin/python" -I - <<'PY'
import sys
from importlib.metadata import PackageNotFoundError, version

need = {"torch": (2, 5), "transformers": (5, 19), "accelerate": (1, 0), "tokenizers": (0, 21), "safetensors": (0, 4),
        "numpy": (1, 26), "pytest": (8, 0)}
have, bad = {}, []
for name, least in need.items():
    try:
        have[name] = version(name)
        if tuple(int(p) for p in have[name].split("+")[0].split(".")[:2]) < least:
            bad.append(f"{name} {have[name]} is older than {least[0]}.{least[1]}")
    except PackageNotFoundError:
        bad.append(f"{name} is missing")
if "+cu12" not in have.get("torch", "+cu12"):
    bad.append(f"torch {have['torch']} is not a CUDA 12 build, which this cluster's driver needs")
if have.get("transformers", "5").split(".")[0] != "5":
    bad.append(f"transformers {have['transformers']} is not version 5")
print("; ".join(bad) if bad else f"Python {sys.version.split()[0]}, torch {have['torch']}, transformers {have['transformers']}")
sys.exit(bool(bad))
PY
}
VENV=
for candidate in "${PVC_VENV:-}" "$SCRATCH/dlmcw/venv" "$SCRATCH/pvc/venv" "$SCRATCH/sv_t2m/venv"; do
    [[ -n "$candidate" && -x "$candidate/bin/python" ]] || continue
    if said=$(check_env "$candidate" 2>&1); then
        VENV=$candidate
        echo "  $VENV: $said"
        break
    fi
    echo "  skipping $candidate: $said"
done
if [[ -z "$VENV" ]]; then
    # shellcheck source=/dev/null
    source "$REPO/scripts/tacc/uv.sh"
    "$UV" python install "$PYTHON_VERSION"  # here, because downloads from GitHub crawl on compute nodes
    echo
    echo "No usable Python environment was found. Build one (up to 30 minutes), then run this script again:"
    echo "  sbatch scripts/tacc/build_env.slurm"
    exit 1
fi

echo "[2/4] LLaDA-8B-Instruct"
model_complete() {  # every file is there with its official size; the smoke test checks the contents
    local sha size name
    while read -r sha size name; do
        [[ "$(stat -Lc %s "$1/$name" 2>/dev/null)" == "$size" ]] || return 1
    done < "$MANIFEST"
}
MODEL=
for candidate in "${PVC_MODEL:-}" "$WORK/sv_t2m/hf/LLaDA-8B-Instruct" "$WORK/dlmcw/hf/LLaDA-8B-Instruct" \
    "$ROOT/LLaDA-8B-Instruct"; do
    if [[ -n "$candidate" ]] && model_complete "$candidate"; then MODEL=$candidate; break; fi
done
if [[ -z "$MODEL" ]]; then
    MODEL=$ROOT/LLaDA-8B-Instruct
    echo "  no complete copy found, so downloading 16 GB to $MODEL (run this script again if it is interrupted)"
    mkdir -p "$MODEL"
    while read -r sha size name; do
        [[ "$(stat -Lc %s "$MODEL/$name" 2>/dev/null)" == "$size" ]] && continue
        curl -fL --retry 5 -C - -o "$MODEL/$name" "$MODEL_URL/$name"
    done < "$MANIFEST"
    model_complete "$MODEL" || die "the download to $MODEL is incomplete: run this script again"
fi
echo "  $MODEL"

echo "[3/4] datasets"
get_data() {  # get_data <name> <sha256> <url> <places to look...>
    local name=$1 sha=$2 url=$3 place
    shift 3
    for place in "$ROOT/data/$name" "$@"; do
        if [[ -f "$place" && "$(sha256sum < "$place" | cut -d' ' -f1)" == "$sha" ]]; then
            [[ "$place" == "$ROOT/data/$name" ]] || cp "$place" "$ROOT/data/$name"
            echo "  $name (from $place)"
            return
        fi
    done
    curl -fsSL --retry 5 -o "$ROOT/data/$name" "$url"
    [[ "$(sha256sum < "$ROOT/data/$name" | cut -d' ' -f1)" == "$sha" ]] || die "$url is not the expected file"
    echo "  $name (downloaded)"
}
get_data gsm8k_test.jsonl 3730d312f6e3440559ace48831e51066acaca737f6eabec99bccb9e4b3c39d14 \
    https://raw.githubusercontent.com/openai/grade-school-math/master/grade_school_math/data/test.jsonl \
    "$WORK/dlmcw/data/gsm8k_test.jsonl" "$WORK/sv_t2m/data/raw/gsm8k_test.jsonl"
get_data MbppPlus.jsonl.gz af43697e8791c4c149bdfd6b489d8b5412507551ac20e28a439f650b8225db63 \
    https://github.com/evalplus/mbppplus_release/releases/download/v0.2.0/MbppPlus.jsonl.gz \
    "$WORK/dlmcw/data/MbppPlus.jsonl.gz" "$WORK/sv_t2m/data/raw/MbppPlus.jsonl.gz"

echo "[4/4] official code of the baselines"
get_code() {  # get_code <name> <url> <commit>
    local dir=$ROOT/official/$1
    if [[ "$(git -C "$dir" rev-parse HEAD 2>/dev/null)" != "$3" || -n "$(git -C "$dir" status --porcelain --untracked-files=no)" ]]; then
        rm -rf "$dir.new"
        git init -q "$dir.new"
        git -C "$dir.new" fetch -q --depth 1 "$2" "$3"
        git -C "$dir.new" checkout -q FETCH_HEAD
        rm -rf "$dir"
        mv "$dir.new" "$dir"
    fi
    echo "  $1 at ${3:0:7} ($2)"
}
get_code pig https://github.com/quentin-fruytier/pig-dlm-release cc5e9ffaaed3b992d43bc0657ae456623056acd1
get_code measured-coupling https://github.com/taloved1/measured-coupling 6ae1373ec4f2f4e50c83d0b3972c4c5e887aabb6
get_code llada https://github.com/ML-GSAI/LLaDA 9182493720ed723ef8031210d85959364e51cbe0

cat > "$ROOT/env.sh" <<EOF2
# Written by scripts/tacc/setup.sh. Run that script again to change it.
PVC_VENV='$VENV'
PVC_MODEL='$MODEL'
PVC_DATA='$ROOT/data'
PVC_OFFICIAL='$ROOT/official'
EOF2
echo
echo "SETUP DONE (repository at $(git -C "$REPO" rev-parse --short HEAD)). Next:"
echo "  sbatch scripts/tacc/smoke.slurm"
