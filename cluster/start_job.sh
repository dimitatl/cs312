#!/usr/bin/env bash
# Entry point of every RCP job: build this job's own environment, then run its calls.
set -euo pipefail

launch_dir="$(cd -- "$(dirname -- "$0")/.." && pwd)"
cd "$launch_dir"
root="${CS312_ROOT:?set by cluster/launch.py}"

# Where the repo's code looks for data, checkpoints, results, and reference files.
export DL_ALCHEMY_DATA_DIR="$root/data"
export DL_ALCHEMY_MODEL_DIR="$root/ckpts"
export CS312_RESULTS_DIR="$root/results"
export A3_HESSIAN_RUNS="$root/ckpts"    # A3/A4 reference runs are ones we train ourselves
export A4_REFERENCE_ROOT="$root/ckpts"
export A5_REFERENCE_ROOT="$root/references/a5_capacity/v1"
export A6_REFERENCE_ROOT="$root/references/a6_generalization/v1"

# The job's user has no home directory and no name in the image (torch.compile asks for
# one); keep scratch files on the node's local disk.
export HOME=/tmp/home TMPDIR=/tmp
export USER="${USER:-cs312}" LOGNAME="${LOGNAME:-cs312}"
export WANDB_DIR=/tmp/wandb WANDB__SERVICE_WAIT=300
export TORCHINDUCTOR_CACHE_DIR=/tmp/torchinductor TRITON_CACHE_DIR=/tmp/triton
export MPLCONFIGDIR=/tmp/matplotlib HF_HOME=/tmp/huggingface
mkdir -p "$HOME" "$WANDB_DIR" "$MPLCONFIGDIR"
export PYTHONUNBUFFERED=1 UV_LINK_MODE="${UV_LINK_MODE:-copy}"
# Match the job's CPU request; otherwise torch starts a thread per core of the node.
export OMP_NUM_THREADS="${CS312_CPUS:-4}"

venv=/tmp/cs312_venv
echo ">>> Building $venv on $(python3 --version) from $CS312_REQUIREMENTS"
uv venv --quiet --clear --no-managed-python --no-python-downloads \
    --python "$(command -v python3)" --system-site-packages "$venv"
uv pip install --quiet --python "$venv/bin/python" --no-deps -r "$CS312_REQUIREMENTS"
source "$venv/bin/activate"

# BEGIN compiler: torch.compile builds small C modules, and the image has no C compiler.
# ziglang is a complete one in a pip package; keep a single copy on cluster storage.
if ! command -v gcc >/dev/null && ! command -v clang >/dev/null; then
    zig="$root/tools/ziglang-0.17.1"
    if [ ! -x "$zig/ziglang/zig" ]; then
        partial="$zig.partial.$(hostname)"
        uv pip install --quiet --no-cache --no-deps --python "$venv/bin/python" \
            --target "$partial" ziglang==0.17.1
        mv -T "$partial" "$zig" || rm -rf "$partial"  # another job may have finished first
    fi
    cc=/tmp/cs312_cc
    mkdir -p "$cc"
    printf '#!/bin/sh\nexec "%s" cc -L%s "$@"\n' "$zig/ziglang/zig" "$cc" > "$cc/cc"
    chmod +x "$cc/cc"
    # Triton links against libcuda.so; the GPU driver may provide only libcuda.so.1.
    libcuda="$(/sbin/ldconfig -p | awk '/libcuda\.so\.1 /{path = $NF} END {print path}')"
    if [ -n "$libcuda" ]; then ln -sf "$libcuda" "$cc/libcuda.so"; fi
    export CC="$cc/cc" ZIG_GLOBAL_CACHE_DIR=/tmp/zig ZIG_LOCAL_CACHE_DIR=/tmp/zig
fi
# END compiler

python - <<'PY'
import os, sys, torch, wandb
cuda = torch.cuda.is_available()
name = torch.cuda.get_device_name(0) if cuda else "no GPU"
print(f">>> Python {sys.version.split()[0]}, torch {torch.__version__}, wandb {wandb.__version__}, {name}")
if os.environ["CS312_GPUS"] != "0":
    if not cuda:
        sys.exit("This job requested a GPU but torch cannot see one.")
    torch.ones(8, device="cuda").sum().item()  # fails here if torch does not support this GPU
PY

# exec, so that the worker receives the SIGTERM sent on preemption.
exec python -m cluster.worker "$launch_dir/launch.pkl" "$1"
