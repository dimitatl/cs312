"""Train the two runs that Problem 4 measures.

    uv run python -m experiments.a3_optimization.train_reference_runs

The course supplies these on Modal. Here they are trained from the recipes described in
hessian_checkpoints.py, so their numbers can differ slightly from the course's.
"""

from cluster.launch import launch_training_jobs
from experiments.a3_optimization.hessian_checkpoints import SHIPPED, STEPS
from train import TrainConfig

KEEP = tuple(step for step in STEPS if step > 0)

RUNS = [
    TrainConfig(
        run_name=SHIPPED["adamw"],
        keep_checkpoint_steps=KEEP,
        wandb_tags=("a3-reference",),
    ),
    TrainConfig(
        run_name=SHIPPED["sgdm"],
        optimizer_name="sgd",  # beta1 = 0.9 is its momentum
        learning_rate=1.0,
        weight_decay=0.0,
        keep_checkpoint_steps=KEEP,
        wandb_tags=("a3-reference",),
    ),
]

if __name__ == "__main__":
    launch_training_jobs(RUNS)
