"""RCP settings: the one file to edit when the cluster setup changes.

Settings read from os.environ can also be changed for a single launch:

    CS312_IMAGE=registry.rcp.epfl.ch/... uv run python -m experiments.smoke.smoke_train
"""

import os

KUBE_CONTEXT = "rcp-caas-prod"
PROJECT = "esl-tatli"
NAMESPACE = f"runai-{PROJECT}"
RUN_AS_UID = 289923
RUN_AS_GID = 78797

# The image provides Python and torch. Every job then builds its own /tmp venv on
# top of it and installs REQUIREMENTS (a path in this repo) without dependencies.
IMAGE = os.environ.get(
    "CS312_IMAGE",
    "registry.rcp.epfl.ch/esl-tatli-uv/pytorch:py3124-torch280-cu126-v1"
    "@sha256:d59a9f192ffe37dd971fcec273fb34ec37b5151277320cf7944609c083b9f6af",
)
REQUIREMENTS = os.environ.get("CS312_REQUIREMENTS", "cluster/requirements.txt")
UV_CACHE_DIR = "/scratch/home/tatli/.uv_cache"

# Storage. Everything this repo writes on the cluster is under ROOT.
PVC = "esl-scratch"
PVC_MOUNT = "/scratch"
ROOT = "/scratch/home/tatli/cs312"
LAUNCHES_DIR = f"{ROOT}/launches"  # one code snapshot per launch
DATA_DIR = f"{ROOT}/data"
MODEL_DIR = f"{ROOT}/ckpts"
RESULTS_DIR = f"{ROOT}/results"

# The Kubernetes secret holding the W&B API key.
WANDB_SECRET_NAME = "wandb-secret"
WANDB_SECRET_KEY = "secret1"

# Resources per job. The trainer expects exactly one GPU.
CPU = 4
MEMORY = "32G"
BACKOFF_LIMIT = 3
# Runs in one launch are split across at most this many jobs (3 = guaranteed GPU quota).
MAX_PARALLEL_JOBS = 3

# gpu="..." in the launchers -> Run:ai node pool. The pool named "default" is the A100 80GB
# nodes. GPU jobs always name a pool, because without one Run:ai may pick V100 (no native
# bf16) or B300 (not supported by the image's cu126 torch).
DEFAULT_GPU = "A100"
NODE_POOLS = {"A100": "default", "A100-40GB": "a100-40g", "H100": "h100", "H200": "h200"}
