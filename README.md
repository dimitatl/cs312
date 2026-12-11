# CS312 Deep Learning Alchemy, on RCP

This repo trains small autoregressive language models on a prepared tokenized DCLM
dataset. The course runs it on Modal; this copy runs it on the EPFL RCP cluster with
Run:ai jobs, and logs to W&B.

For the model, data, optimizer, loss, and checkpointing details, read
[MACHINE_LEARNING.md](MACHINE_LEARNING.md). To train on a GPU in your own machine
instead, read [gpu/README.md](gpu/README.md).

## One-time setup

1. Install [uv](https://docs.astral.sh/uv/getting-started/installation/), then run
   `uv sync`.
2. Set `CONFIG_WANDB_ENTITY` in [utils.py](utils.py) to your W&B username or team.
3. Check [cluster/config.py](cluster/config.py): image, storage paths, W&B secret.
4. Run `runai login`, then put the data on cluster
   storage (about 42 GB):

   ```bash
   uv run python -m cluster.prepare_data
   ```

## Run something

```bash
uv run python -m experiments.smoke.smoke_train             # one default run
uv run python -m experiments.lr_tuning.launch_lr_tuning    # a sweep
```

A launcher returns once its jobs are submitted. To see what it would submit without
contacting the cluster, put `CS312_DRY_RUN=1` in front of it.

```bash
runai list                                   # job states
runai logs JOB --follow                      # output of one job
runai delete job JOB                         # stop a job, or clear a finished one
uv run python -m cluster.remote ls ckpts     # look at files on cluster storage
uv run python -m cluster.remote get ckpts/RUN_NAME    # download to results/cluster/
```

## Write an experiment

Build `TrainConfig` objects (see [train.py](train.py) for every field) and pass them to
`launch_training_jobs`:

```python
from cluster.launch import launch_training_jobs
from train import TrainConfig

launch_training_jobs([
    TrainConfig(learning_rate=lr, run_name_suffix="my-experiment", wandb_tags=("my-experiment",))
    for lr in (1e-3, 3e-3)
])
```

- The runs are split across at most 3 jobs, the guaranteed GPU quota. Pass
  `max_parallel_runs=6` to use more; jobs above the quota can be preempted.
- `gpu="H100"` picks a GPU type: `A100` (default), `A100-40GB`, `H100`, or `H200`.
- A run whose final model is already on the cluster is skipped. Use a new
  `run_name_suffix` to run it again.

Plots read the runs back from W&B by tag; see
[plot_lr_tuning.py](experiments/lr_tuning/plot_lr_tuning.py).

## How it works

Each launch copies the repo, as it is at that moment, to its own directory under
`/scratch/home/tatli/cs312/launches`, so later edits do not affect queued jobs. Files are
copied through a small CPU-only job named `cs312-files-...`, which exits after two hours;
`uv run python -m cluster.remote stop` ends it sooner.

Each job builds a fresh environment in `/tmp`: the image's Python and torch, plus
[cluster/requirements.txt](cluster/requirements.txt). To change it for one launch:

```bash
CS312_REQUIREMENTS=cluster/my-requirements.txt uv run python -m experiments.smoke.smoke_train
CS312_IMAGE=registry.rcp.epfl.ch/... uv run python -m experiments.smoke.smoke_train
```

A preempted job saves a checkpoint, exits with an error so that Run:ai restarts it, and
resumes the same W&B run.

| On cluster storage, under `/scratch/home/tatli/cs312` | |
|---|---|
| `data/` | training data |
| `ckpts/<run name>/` | checkpoints and final models |
| `results/` | measurement results |
| `references/` | course reference files (A5, A6) |
| `launches/` | code snapshots; safe to delete once their jobs have finished |

## Course reference files

The course keeps some files on a Modal volume that this setup cannot read:

| Assignment | What is missing | Instead |
|---|---|---|
| A3, Problem 4 | two training runs | `uv run python -m experiments.a3_optimization.train_reference_runs` |
| A4 | reference checkpoints | train the ones you need with `sweeps.launch_one`; curves are on public W&B |
| A5, Problem 1 | `manifest.json`, checkpoints | not available yet; curves are on public W&B |
| A6 | nothing | `cluster.prepare_data` downloads it |
