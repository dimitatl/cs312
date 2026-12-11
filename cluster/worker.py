"""Runs inside an RCP job: python -m cluster.worker LAUNCH_PKL SHARD [CALL]

Without CALL, run the shard's calls one after another, each in a fresh process so that
GPU memory and compiled code do not carry over. A finished call leaves
done/SHARD-CALL.json next to LAUNCH_PKL, holding its result, so a restarted job goes
straight to the call that was interrupted.
"""

from __future__ import annotations

import importlib
import json
import os
import pickle
import signal
import subprocess
import sys
from dataclasses import replace
from pathlib import Path


def run_training(config):
    from train import train
    from utils import MODEL_DIR

    if config.wandb_online and not os.environ.get("WANDB_API_KEY"):
        raise RuntimeError("WANDB_API_KEY is not set; check WANDB_SECRET_* in cluster/config.py.")
    # The config was built on the laptop, so its model_dir is a laptop path.
    train(replace(config, model_dir=MODEL_DIR))


def _done_path(launch_file, shard, index):
    return launch_file.parent / "done" / f"{shard}-{index}.json"


def run_call(launch_file, shard, index):
    target, args, kwargs = pickle.loads(launch_file.read_bytes())[shard][index]
    module, _, function = target.partition(":")
    result = getattr(importlib.import_module(module), function)(*args, **kwargs)
    done = _done_path(launch_file, shard, index)
    done.parent.mkdir(exist_ok=True)
    partial = done.with_suffix(".partial")
    partial.write_text(json.dumps({"result": result}, default=lambda value: value.tolist()))
    os.replace(partial, done)


def run_shard(launch_file, shard):
    calls = pickle.loads(launch_file.read_bytes())[shard]
    child, stopping, failed = None, False, 0

    def stop(signum, _frame):
        nonlocal stopping
        stopping = True
        if child is not None and child.poll() is None:
            child.send_signal(signal.SIGTERM)  # the trainer saves a checkpoint

    signal.signal(signal.SIGTERM, stop)
    signal.signal(signal.SIGINT, stop)
    for index, (target, _args, _kwargs) in enumerate(calls):
        if stopping:
            break
        if _done_path(launch_file, shard, index).exists():
            print(f"[{index + 1}/{len(calls)}] {target}: already finished", flush=True)
            continue
        print(f"[{index + 1}/{len(calls)}] {target}", flush=True)
        child = subprocess.Popen(
            [sys.executable, "-m", "cluster.worker", str(launch_file), str(shard), str(index)]
        )
        if stopping:  # the signal arrived while the process was starting
            child.send_signal(signal.SIGTERM)
        status = child.wait()
        if status and not stopping:
            failed += 1
            print(f"[{index + 1}/{len(calls)}] {target}: failed with status {status}", flush=True)
    # Any nonzero status makes runai restart the job, which then resumes.
    if stopping:
        return 128 + signal.SIGTERM
    return 1 if failed else 0


def main():
    launch_file, shard = Path(sys.argv[1]), int(sys.argv[2])
    if len(sys.argv) > 3:
        run_call(launch_file, shard, int(sys.argv[3]))
    else:
        sys.exit(run_shard(launch_file, shard))


if __name__ == "__main__":
    main()
