#!/bin/bash
# Run once on a Lonestar6 login node, from the repository folder:   bash scripts/tacc/setup.sh
#
# Finds the Python environment, LLaDA-8B-Instruct and the datasets that dlm-cw and llada-span-repair left on TACC,
# fetches the official code of the baselines at fixed commits, and writes the paths to $WORK/pvc/env.sh for the jobs.
# It uses no GPU, does not import torch, changes nothing outside $WORK/pvc, and is safe to run again.
# To use another environment or model, set it first, e.g.   PVC_VENV=/path/to/venv bash scripts/tacc/setup.sh

set -euo pipefail
die() { echo "ERROR: $*" >&2; exit 1; }

[[ -n "${WORK:-}" && -n "${SCRATCH:-}" ]] || die "WORK and SCRATCH are not set: run this on Lonestar6"
[[ -z "${SLURM_JOB_ID:-}" ]] || die "run this on a login node, not inside a job"
REPO=$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd -P)
ROOT=$WORK/pvc
mkdir -p "$ROOT/data" "$ROOT/official" "$ROOT/results"

echo "[1/4] Python environment"
VENV=
for candidate in "${PVC_VENV:-}" "$SCRATCH/dlmcw/venv" "$ROOT/venv" "$SCRATCH/sv_t2m/venv"; do
    [[ -n "$candidate" && -x "$candidate/bin/python" ]] || continue
    if said=$("$candidate/bin/python" -I "$REPO/scripts/tacc/check_env.py" 2>&1); then
        VENV=$candidate
        echo "  $VENV: $said"
        break
    fi
    echo "  skipping $candidate: $said"
done
if [[ -z "$VENV" ]]; then
    # shellcheck source=/dev/null
    source "$REPO/scripts/tacc/uv.sh"
    "$UV" python install "$PYTHON_VERSION"  # here, because downloads crawl on compute nodes
    echo
    echo "No usable Python environment is left on TACC. Build one (up to 30 minutes), then run this script again:"
    echo "  sbatch scripts/tacc/build_env.slurm"
    exit 1
fi

echo "[2/4] LLaDA-8B-Instruct"
MODEL=$ROOT/LLaDA-8B-Instruct  # links to the copy already on TACC; whatever that copy lacks is downloaded
MODEL_URL=https://huggingface.co/GSAI-ML/LLaDA-8B-Instruct/resolve/08b83a6feb34df1a6011b80c3c00c7563e963b07
mkdir -p "$MODEL"
is_file() {  # is_file <path> <size> <sha256>. The weights are compared by size here and by checksum in the smoke test.
    [[ "$(stat -Lc %s "$1" 2>/dev/null)" == "$2" ]] || return 1
    [[ "$2" -gt 100000000 || "$(sha256sum < "$1" | cut -d' ' -f1)" == "$3" ]]
}
found=0
while read -r sha size name; do
    for place in "$MODEL" "${PVC_MODEL:-$MODEL}" "$WORK/sv_t2m/hf/LLaDA-8B-Instruct" "$WORK/dlmcw/hf/LLaDA-8B-Instruct"; do
        if is_file "$place/$name" "$size" "$sha"; then
            [[ "$place" == "$MODEL" ]] || ln -sfn "$place/$name" "$MODEL/$name"
            found=$((found + 1))
            continue 2
        fi
    done
    echo "  downloading $name ($((size / 1000000)) MB)"
    if [[ "$(stat -c %s "$MODEL/$name.part" 2>/dev/null)" != "$size" ]]; then
        curl -fL --no-progress-meter --retry 5 -C - -o "$MODEL/$name.part" "$MODEL_URL/$name"
    fi
    is_file "$MODEL/$name.part" "$size" "$sha" || { rm -f "$MODEL/$name.part"; die "$name is damaged: run this again"; }
    mv -f "$MODEL/$name.part" "$MODEL/$name"
done < "$REPO/scripts/tacc/llada-8b-instruct.txt"
echo "  $MODEL ($found files were already on TACC, weights in $(dirname "$(readlink -f "$MODEL/model-00001-of-00006.safetensors")"))"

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
    if [[ "$(git -C "$dir" rev-parse HEAD 2>/dev/null)" != "$3" \
        || -n "$(git -C "$dir" status --porcelain --untracked-files=no)" ]]; then
        rm -rf "$dir" "$dir.new"
        git init -q "$dir.new"
        git -C "$dir.new" fetch -q --depth 1 "$2" "$3"
        git -C "$dir.new" checkout -q FETCH_HEAD
        mv "$dir.new" "$dir"
    fi
    echo "  $1 at ${3:0:7} ($2)"
}
get_code pig https://github.com/quentin-fruytier/pig-dlm-release cc5e9ffaaed3b992d43bc0657ae456623056acd1
get_code measured-coupling https://github.com/taloved1/measured-coupling 6ae1373ec4f2f4e50c83d0b3972c4c5e887aabb6
get_code llada https://github.com/ML-GSAI/LLaDA 9182493720ed723ef8031210d85959364e51cbe0

cat > "$ROOT/env.sh" <<PATHS
# Written by scripts/tacc/setup.sh. Run that script again to change it.
PVC_VENV='$VENV'
PVC_MODEL='$MODEL'
PVC_DATA='$ROOT/data'
PVC_OFFICIAL='$ROOT/official'
PATHS
echo
echo "SETUP DONE, repository at commit $(git -C "$REPO" rev-parse --short HEAD). Next, from $REPO:"
echo "  sbatch scripts/tacc/smoke.slurm"
