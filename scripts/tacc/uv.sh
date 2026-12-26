# Finds or fetches uv. Sourced by setup.sh and build_env.slurm, and only needed if no Python environment is left on
# TACC. The versions are the ones dlm-cw was proven with.
# shellcheck shell=bash disable=SC2034

PYTHON_VERSION=3.14.7
TORCH_VERSION=2.14.1+cu126  # the driver on the A100 nodes supports CUDA 12, not 13
export UV_PYTHON_INSTALL_DIR=$WORK/pvc/python UV_PYTHON_INSTALL_BIN=0 UV_CACHE_DIR=$SCRATCH/pvc/uv-cache
export UV_LINK_MODE=copy UV_HTTP_TIMEOUT=600

UV=$WORK/dlmcw/tools/uv-0.13.9/uv
if [[ ! -x "$UV" ]]; then
    UV=$WORK/pvc/tools/uv
    mkdir -p "$WORK/pvc/tools"
    curl -fsSL --retry 5 -o "$UV.tar.gz" \
        https://github.com/astral-sh/uv/releases/download/0.13.9/uv-x86_64-unknown-linux-gnu.tar.gz
    echo "a7fbaff2b9a271d85c1bdb540941090fd1ce011797b4abeb48e4dcd39c2471d5  $UV.tar.gz" | sha256sum -c --quiet
    tar -xzf "$UV.tar.gz" -C "$WORK/pvc/tools" --strip-components=1
fi
