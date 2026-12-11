"""One-time setup: put the training data on cluster storage.

    uv run python -m cluster.prepare_data

Submits a CPU-only job that downloads the DCLM tokens (20 GB), builds the seed-42
shuffle that default runs read (another 20 GB), and downloads the A6 files (2 GB).
Rerunning it skips what already exists.
"""

import json
import os
import shutil
from pathlib import Path

import numpy as np

from data import (
    DEFAULT_DATA_SEED,
    METADATA_FILE,
    SHUFFLE_CHUNK_ROWS,
    TOKEN_FILE,
    TRAIN_SPLIT_NAME,
    VAL_SPLIT_NAME,
    default_dataset_root,
    global_shuffle_prefix_indices,
    seeded_dataset_dir_name,
)

A6_REPO_ID = "kothasuhas/dl_alchemy_a6_generalization"
A6_REVISION = "145bebd16541824ae099735b57a830aeb410c716"


def build_shuffled(base, seed=DEFAULT_DATA_SEED):
    """Write the globally shuffled copy of `base` that train() looks for first.

    Without it, every job shuffles its rows with random reads over network storage.
    Both use global_shuffle_prefix_indices, so the row order is the same.
    """
    base = Path(base)
    target = base.with_name(seeded_dataset_dir_name(seed))
    if target.exists():
        print(f"Already present: {target}")
        return target
    source = base / TRAIN_SPLIT_NAME
    metadata = json.loads((source / METADATA_FILE).read_text())
    if metadata.get("data_seed") is not None:
        raise ValueError(f"{base} is already shuffled; expected the base dataset.")
    rows, length = int(metadata["num_sequences"]), int(metadata["seq_len"])
    # One sequential read into memory is far faster than millions of random ones.
    tokens = np.fromfile(source / metadata.get("token_file", TOKEN_FILE), dtype=metadata["dtype"])
    tokens = tokens.reshape(rows, length)
    order = global_shuffle_prefix_indices(rows, rows, seed)

    partial = target.with_name(target.name + ".partial")
    shutil.rmtree(partial, ignore_errors=True)
    (partial / TRAIN_SPLIT_NAME).mkdir(parents=True)
    with open(partial / TRAIN_SPLIT_NAME / TOKEN_FILE, "wb") as f:
        for start in range(0, rows, SHUFFLE_CHUNK_ROWS):
            tokens[order[start : start + SHUFFLE_CHUNK_ROWS]].tofile(f)
    metadata.update(data_seed=seed, token_file=TOKEN_FILE, shuffle="global_row_permutation")
    (partial / TRAIN_SPLIT_NAME / METADATA_FILE).write_text(json.dumps(metadata, indent=2) + "\n")
    shutil.copytree(base / VAL_SPLIT_NAME, partial / VAL_SPLIT_NAME)
    os.replace(partial, target)
    print(f"Wrote {rows:,} shuffled rows to {target}")
    return target


def prepare():
    from download_data import download_default_data
    from huggingface_hub import snapshot_download

    base = default_dataset_root()
    download_default_data(base)
    build_shuffled(base)
    snapshot_download(
        A6_REPO_ID, repo_type="dataset", revision=A6_REVISION,
        local_dir=os.environ["A6_REFERENCE_ROOT"],
    )
    print("All data is ready.")


if __name__ == "__main__":
    from cluster.launch import launch

    launch([("cluster.prepare_data:prepare", (), {})], name="prepare-data", gpus=0, memory="40G")
