EXPERIMENT_KEY = "lr-tuning-v1"
LEARNING_RATES = (1e-4, 3e-4, 1e-3, 3e-3, 1e-2, 3e-2)


def build_runs():
    from train import TrainConfig

    return [
        TrainConfig(
            learning_rate=learning_rate,
            run_name_suffix=EXPERIMENT_KEY,
            wandb_tags=(EXPERIMENT_KEY,),
        )
        for learning_rate in LEARNING_RATES
    ]


def main() -> None:
    from cluster.launch import launch_training_jobs

    launch_training_jobs(build_runs())


if __name__ == "__main__":
    main()
