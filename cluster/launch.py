"""Launch work on RCP from the laptop.

    launch_training_jobs([TrainConfig(...), ...])          # train; returns after submission
    launch([("module:function", args, kwargs), ...], ...)  # run any functions
    run_and_wait("module:function", *args, name=...)       # run one, return its JSON result

Each launch copies the repo, as it is now, to its own directory on cluster storage, so
later edits do not affect queued jobs. Set CS312_DRY_RUN=1 to print the `runai submit`
commands without contacting the cluster.
"""

from __future__ import annotations

import io
import json
import os
import pickle
import re
import shlex
import subprocess
import tarfile
import time
from collections import Counter
from dataclasses import dataclass, replace
from datetime import datetime

from cluster import config, remote
from utils import REPO_ROOT

MAX_SNAPSHOT_BYTES = 50 * 1024 * 1024
POLL_SECONDS = 20


@dataclass(frozen=True)
class Launch:
    launch_id: str
    jobs: tuple[str, ...]

    @property
    def directory(self):
        return f"{config.LAUNCHES_DIR}/{self.launch_id}"


def _slug(text, limit=26):
    return re.sub(r"[^a-z0-9]+", "-", text.lower()).strip("-")[:limit].strip("-") or "job"


def split(calls, max_parallel=None):
    """Deal calls out to at most max_parallel jobs, as [[call, ...], ...]."""
    limit = config.MAX_PARALLEL_JOBS if max_parallel is None else max_parallel
    if limit < 1:
        raise ValueError(f"max_parallel must be positive, got {limit}.")
    return [calls[i::limit] for i in range(min(limit, len(calls)))]


def _git_files(*options):
    listing = subprocess.run(
        ["git", "ls-files", "-z", *options], cwd=REPO_ROOT, capture_output=True, check=True
    ).stdout.decode()
    return set(filter(None, listing.split("\0")))


def snapshot_files():
    """Tracked files, plus new source files that are not committed yet."""
    new = {
        name for name in _git_files("--others", "--exclude-standard")
        if name.endswith((".py", ".sh")) or name.startswith("cluster/")
    }
    files = _git_files() | new | {config.REQUIREMENTS}
    return sorted(
        name for name in files
        if not name.startswith("lectures/") and (REPO_ROOT / name).is_file()
    )


def _snapshot(shards):
    """The code and the pickled calls, as .tar.gz."""
    buffer = io.BytesIO()
    with tarfile.open(fileobj=buffer, mode="w:gz") as archive:
        for name in snapshot_files():
            archive.add(REPO_ROOT / name, arcname=name)
        payload = pickle.dumps(shards)
        info = tarfile.TarInfo("launch.pkl")
        info.size, info.mtime, info.mode = len(payload), int(time.time()), 0o644
        archive.addfile(info, io.BytesIO(payload))
    if buffer.tell() > MAX_SNAPSHOT_BYTES:
        raise ValueError(
            f"The code snapshot is {buffer.tell() / 2**20:.0f} MB; add large files to .gitignore."
        )
    return buffer.getvalue()


def launch(
    calls, *, name, gpus=1, gpu=None, max_parallel=None, cpu=config.CPU, memory=config.MEMORY,
    wandb=False, dry_run=False,
):
    """Run calls, each ("module:function", args, kwargs), split across runai jobs."""
    calls = list(calls)
    if not calls:
        raise ValueError("Nothing to launch.")
    shards = split(calls, max_parallel)
    launch_id = f"{_slug(name)}-{datetime.now():%m%d-%H%M%S}"
    jobs = tuple(
        f"cs312-{launch_id}" + (f"-{index}" if len(shards) > 1 else "")
        for index in range(len(shards))
    )
    launched = Launch(launch_id, jobs)
    env = {
        "CS312_ROOT": config.ROOT,
        "CS312_GPUS": gpus,
        "CS312_CPUS": cpu,
        "CS312_REQUIREMENTS": config.REQUIREMENTS,
        "UV_CACHE_DIR": config.UV_CACHE_DIR,
    }
    commands = [
        remote.submit_command(
            job, f"exec bash {launched.directory}/cluster/start_job.sh {index}",
            gpus=gpus, gpu=gpu, cpu=cpu, memory=memory, env=env, wandb=wandb,
        )
        for index, job in enumerate(jobs)
    ]
    archive = _snapshot(shards)
    if dry_run or os.environ.get("CS312_DRY_RUN"):
        print(f"Dry run: {len(calls)} call(s) in {len(jobs)} job(s); nothing was submitted.")
        for command in commands:
            print(shlex.join(command))
        return launched

    remote.push_archive(archive, launched.directory)
    print(f"Copied the code to {launched.directory}")
    for job, command, shard in zip(jobs, commands, shards):
        remote.submit(command)
        print(f"Submitted {job} ({len(shard)} call(s)); logs: runai logs {job} --follow", flush=True)
    return launched


def check_wandb_entity(entity=None):
    from utils import WANDB_ENTITY

    entity = WANDB_ENTITY if entity is None else entity
    if not entity or entity.startswith("YOUR_"):
        raise ValueError(f"Set CONFIG_WANDB_ENTITY in utils.py (it is {entity!r}).")


def check_training_configs(configs):
    from train import checked_train_config, training_run_name

    names = [training_run_name(checked_train_config(c)) for c in configs]
    repeated = sorted(name for name, count in Counter(names).items() if count > 1)
    if repeated:
        raise ValueError(f"Runs would overwrite each other; give them distinct names: {repeated}")
    for c in configs:
        if c.wandb_online:
            check_wandb_entity(c.wandb_entity)
    return names


def launch_training_jobs(configs, *, gpu=None, max_parallel_runs=None, dry_run=False):
    """Train each TrainConfig on RCP. Runs already finished on the cluster are skipped there."""
    from metric_logging import importable_metric_loggers

    if not isinstance(configs, list) or not configs:
        raise ValueError("launch_training_jobs expects a nonempty list[TrainConfig].")
    names = check_training_configs(configs)
    for run_name in names:
        print(f"  run {run_name}")
    calls = [
        (
            "cluster.worker:run_training",
            (replace(c, metric_loggers=importable_metric_loggers(c.metric_loggers)),),
            {},
        )
        for c in configs
    ]
    label = names[0] if len(names) == 1 else (configs[0].wandb_tags or ("sweep",))[0]
    return launch(
        calls, name=label, gpu=gpu, max_parallel=max_parallel_runs,
        wandb=any(c.wandb_online for c in configs), dry_run=dry_run,
    )


def run_and_wait(target, *args, name, **options):
    """Run one function on RCP and return its JSON result.

    Ctrl-C stops waiting but not the job. To collect its result later, run the same
    command again with CS312_ATTACH set to the launch id printed at the start.
    """
    launch_id = os.environ.get("CS312_ATTACH")
    if launch_id:
        launched = Launch(launch_id, (f"cs312-{launch_id}",))
    else:
        launched = launch([(target, args, {})], name=name, **options)
        if options.get("dry_run") or os.environ.get("CS312_DRY_RUN"):
            raise SystemExit(0)
    print(f"Waiting for the result; to reattach later: CS312_ATTACH={launched.launch_id}", flush=True)
    failed_polls = 0
    while True:
        contents = remote.read_file(f"{launched.directory}/done/0-0.json")
        if contents is not None:
            return json.loads(contents)["result"]
        # A failed pod may still be retried, so give up only if nothing replaces it.
        phases = remote.job_phases(launched.jobs[0])
        alive = not phases or "Running" in phases or "Pending" in phases
        failed_polls = 0 if alive else failed_polls + 1
        if failed_polls >= 5:
            raise remote.ClusterError(f"The job stopped early; see `runai logs {launched.jobs[0]}`.")
        time.sleep(POLL_SECONDS)
