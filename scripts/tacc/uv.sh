# Finds or fetches uv and sets where it keeps things. Sourced by setup.sh and build_env.slurm, and only needed when
# no Python environment is left on TACC. Versions are the ones dlm-cw was proven with.
PYTHON_VERSION=3.14.7
TORCH_VERSION=2.14.1+cu126  # the driver on the A100 nodes supports CUDA 12 only
TORCH_INDEX=${TORCH_INDEX:-https://download.pytorch.org/whl/cu126}
export UV_CACHE_DIR=$SCRATCH/pvc/uv-cache UV_PYTHON_INSTALL_DIR=$SCRATCH/pvc/python
export UV_LINK_MODE=copy UV_HTTP_TIMEOUT=600

UV=$WORK/pvc/tools/uv
for place in "$UV" "$WORK/dlmcw/tools/uv-0.13.9/uv"; do
    [[ -x "$place" ]] && UV=$place && break
done
if [[ ! -x "$UV" ]]; then
    mkdir -p "$WORK/pvc/tools"
    curl -fsSL --retry 5 -o "$WORK/pvc/tools/uv.tar.gz" \
        https://github.com/astral-sh/uv/releases/download/0.13.9/uv-x86_64-unknown-linux-gnu.tar.gz
    echo "a7fbaff2b9a271d85c1bdb540941090fd1ce011797b4abeb48e4dcd39c2471d5  $WORK/pvc/tools/uv.tar.gz" | sha256sum -c --quiet
    tar -xzf "$WORK/pvc/tools/uv.tar.gz" -C "$WORK/pvc/tools" --strip-components=1
fi
