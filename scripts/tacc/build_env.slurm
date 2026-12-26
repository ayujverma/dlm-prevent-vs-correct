#!/bin/bash
#SBATCH -J pvc-env
#SBATCH -A ASC26098
#SBATCH -p development
#SBATCH -N 1
#SBATCH -n 1
#SBATCH -t 02:00:00
#SBATCH -o slurm-pvc-env-%j.out
#
# Only needed if setup.sh finds no Python environment. Builds $WORK/pvc/venv, then run setup.sh again.
# It is a job because the login nodes have too little memory to install torch.
#   sbatch scripts/tacc/build_env.slurm

set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
source scripts/tacc/uv.sh
VENV=$WORK/pvc/venv
rm -rf "$VENV"
"$UV" venv --python "$PYTHON_VERSION" --python-preference only-managed "$VENV"
"$UV" pip install --python "$VENV/bin/python" --index-url https://download.pytorch.org/whl/cu126 "torch==$TORCH_VERSION"
echo "torch==$TORCH_VERSION" > "$VENV/torch-constraint.txt"  # so that PyPI's CUDA 13 build does not replace it
"$UV" pip install --python "$VENV/bin/python" -c "$VENV/torch-constraint.txt" -e ".[dev]"
"$VENV/bin/python" -c "import torch, transformers; print('torch', torch.__version__, 'transformers', transformers.__version__)"
echo "ENVIRONMENT BUILT. Next, on a login node: bash scripts/tacc/setup.sh"
