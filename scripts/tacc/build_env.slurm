#!/bin/bash
#SBATCH -J pvc-env
#SBATCH -A ASC26098
#SBATCH -p development
#SBATCH -N 1
#SBATCH -n 1
#SBATCH -t 02:00:00
#SBATCH -o slurm-pvc-env-%j.out
#
# Only needed if setup.sh finds no Python environment. Builds $SCRATCH/pvc/venv, then run setup.sh again.
# It runs as a job because the login nodes have too little memory to unpack torch.

set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
source scripts/tacc/uv.sh
VENV=$SCRATCH/pvc/venv
rm -rf "$VENV"
"$UV" venv --python "$PYTHON_VERSION" --python-preference only-managed "$VENV"
"$UV" pip install --python "$VENV/bin/python" --index-url "$TORCH_INDEX" "torch==$TORCH_VERSION"
"$UV" pip install --python "$VENV/bin/python" "torch==$TORCH_VERSION" "transformers>=5.19,<6" accelerate tokenizers \
    safetensors numpy pytest
"$VENV/bin/python" -c "import torch, transformers; print('torch', torch.__version__, 'transformers', transformers.__version__)"
echo "ENVIRONMENT BUILT. Next, on a login node: bash scripts/tacc/setup.sh"
