"""Run Problem 4 measurements and continuations on RCP (or locally) and collect them.

A job is a dict with a unique `name` and either
    {"measure": {"run": ..., "step": ..., **measure options}}          -> <name>.json
    {"continue": {"run": ..., "step": ..., "transform": ..., ...}}      -> <name>.jsonl
Results are written to results/a3-inside-the-hessian/ on cluster storage, and fetch()
copies them to RESULTS_DIR. Jobs whose result already exists there are skipped, so
re-running a launcher only launches what is missing.

    launch(jobs)               # submit to RCP; returns after submission
    launch(jobs, local=True)   # run here, one after another (needs a CUDA GPU)
    fetch(names)               # copy finished results from the cluster into RESULTS_DIR
    load_result(name)          # read a fetched result
"""

from __future__ import annotations

import json
import os
from pathlib import Path

from cluster import config, remote
from cluster.launch import launch as launch_on_cluster

EXPERIMENT_KEY = "a3-inside-the-hessian"
RESULTS_DIR = Path(__file__).resolve().parent / "results" / EXPERIMENT_KEY
CLUSTER_RESULTS = f"{config.RESULTS_DIR}/{EXPERIMENT_KEY}"


def _filename(job):
    return job["name"] + (".json" if "measure" in job else ".jsonl")


def run_job(job, results_dir):
    """Execute one job and write its result into results_dir (atomically)."""
    results_dir = Path(results_dir)
    results_dir.mkdir(parents=True, exist_ok=True)
    path = results_dir / _filename(job)
    if path.exists():
        return str(path)
    tmp = path.with_name(path.name + ".partial")
    tmp.unlink(missing_ok=True)
    if "measure" in job:
        from experiments.a3_optimization.hessian_measure import measure_checkpoint

        tmp.write_text(json.dumps(measure_checkpoint(**job["measure"])))
    elif "continue" in job:
        from experiments.a3_optimization.hessian_measure import continue_projected

        continue_projected(**job["continue"], log=tmp)
    else:
        raise ValueError(f"Job {job['name']!r} needs a 'measure' or 'continue' entry.")
    tmp.rename(path)
    return str(path)


def _check(jobs):
    names = [j["name"] for j in jobs]
    if len(set(names)) != len(names):
        raise ValueError("Job names must be unique.")
    for j in jobs:
        spec = j.get("continue")
        if spec and not isinstance(spec.get("transform", "full"), str):
            raise ValueError("On the cluster, pass a transform by name (see hessian_measure.ARMS); "
                             "add your own transform to ARMS to run it remotely.")


def run_job_on_cluster(job):
    return run_job(job, Path(os.environ["CS312_RESULTS_DIR"]) / EXPERIMENT_KEY)


def launch(jobs, local=False, max_parallel=None, dry_run=False):
    """Run jobs on RCP (split across at most max_parallel runai jobs) or here."""
    _check(jobs)
    if local:
        return [run_job(j, RESULTS_DIR) for j in jobs]
    dry_run = dry_run or bool(os.environ.get("CS312_DRY_RUN"))
    done = set() if dry_run else set(remote.list_dir(CLUSTER_RESULTS))
    pending = [j for j in jobs if _filename(j) not in done]
    for j in jobs:
        print(("launch " if j in pending else "done   ") + j["name"])
    if not pending:
        return []
    target = "experiments.a3_optimization.hessian_jobs:run_job_on_cluster"
    return launch_on_cluster(
        [(target, (j,), {}) for j in pending],
        name="a3-hessian", max_parallel=max_parallel, dry_run=dry_run,
    ).jobs


def fetch(names=None):
    """Copy finished results from the cluster into RESULTS_DIR (all if names is None)."""
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    got = []
    for filename in sorted(remote.list_dir(CLUSTER_RESULTS)):
        stem = filename.rsplit(".", 1)[0]
        if filename.endswith(".partial") or (names is not None and stem not in names):
            continue
        dest = RESULTS_DIR / filename
        if not dest.exists():
            contents = remote.read_file(f"{CLUSTER_RESULTS}/{filename}")
            tmp = dest.with_name(filename + ".partial")
            tmp.write_bytes(contents)
            tmp.rename(dest)
        got.append(stem)
    return got


def load_result(name):
    """A fetched result: a dict for measurements, a list of records for continuations."""
    path = RESULTS_DIR / f"{name}.json"
    if path.exists():
        return json.loads(path.read_text())
    path = RESULTS_DIR / f"{name}.jsonl"
    if path.exists():
        return [json.loads(line) for line in path.read_text().splitlines()]
    raise FileNotFoundError(f"No result {name!r} in {RESULTS_DIR}; run fetch() once the job finishes.")
