"""Talk to RCP from the laptop: runai, kubectl, and files on cluster storage.

    uv run python -m cluster.remote ls [PATH]           # list files
    uv run python -m cluster.remote get PATH [FOLDER]   # download a file or folder
    uv run python -m cluster.remote stop                # end the file-copy job

PATH is relative to config.ROOT, e.g. ckpts/RUN_NAME. Downloads go to results/cluster
unless FOLDER is given.

Files go through a small CPU-only job that mounts the storage. It starts when first
needed, is reused for two hours, and then exits on its own.
"""

from __future__ import annotations

import json
import os
import posixpath
import subprocess
import sys
import tarfile
import time
from datetime import datetime
from pathlib import Path

from cluster import config

FILE_JOB_PREFIX = "cs312-files-"
FILE_JOB_SECONDS = 2 * 60 * 60
START_TIMEOUT_SECONDS = 15 * 60
MISSING = 44  # exit status our remote scripts use for "no such file"


class ClusterError(RuntimeError):
    pass


def _run(command, *, input=None, allow=(0,)):
    result = subprocess.run(
        command,
        input=input,
        capture_output=True,
        env={**os.environ, "SUPPRESS_DEPRECATION_MESSAGE": "true"},
    )
    if result.returncode not in allow:
        detail = (result.stderr or result.stdout).decode(errors="replace").strip()
        if "no such host" in detail:
            raise ClusterError("Cannot find the cluster by name. Connect (or reconnect) the EPFL VPN.")
        raise ClusterError(f"`{' '.join(command[:2])}` failed: {detail}")
    return result


def _kubectl(*args):
    return ["kubectl", "--context", config.KUBE_CONTEXT, "--namespace", config.NAMESPACE, *args]


def submit_command(
    name, script, *, gpus=0, gpu=None, cpu=config.CPU, memory=config.MEMORY, env=None,
    wandb=False, extra=(),
):
    """The `runai submit` command that runs a shell script as one job."""
    if gpu is not None and gpu not in config.NODE_POOLS:
        raise ValueError(f"Unknown gpu={gpu!r}; cluster/config.py lists {sorted(config.NODE_POOLS)}.")
    command = [
        "runai", "submit",
        "--project", config.PROJECT,
        "--name", name,
        "--image", config.IMAGE,
        "--run-as-uid", str(config.RUN_AS_UID),
        "--run-as-gid", str(config.RUN_AS_GID),
        "--cpu", str(cpu),
        "--memory", memory,
        "--existing-pvc", f"claimname={config.PVC},path={config.PVC_MOUNT}",
        "--backoff-limit", str(config.BACKOFF_LIMIT),
    ]
    if gpus:
        command += ["--gpu", str(gpus)]
        command += ["--node-pools", config.NODE_POOLS[gpu or config.DEFAULT_GPU]]
    for key, value in (env or {}).items():
        command += ["--environment", f"{key}={value}"]
    if wandb:
        secret = f"SECRET:{config.WANDB_SECRET_NAME},{config.WANDB_SECRET_KEY}"
        command += ["--environment", f"WANDB_API_KEY={secret}"]
    return [*command, *extra, "--command", "--", "/bin/bash", "-c", script]


def submit(command):
    _run(command)


def _pods():
    return json.loads(_run(_kubectl("get", "pods", "-o", "json")).stdout)["items"]


def job_phases(job_name):
    """Phases of a job's pods, e.g. ["Running"]; empty before the first pod exists."""
    return [
        pod["status"].get("phase")
        for pod in _pods()
        if pod["metadata"].get("labels", {}).get("release") == job_name
    ]


def _file_pods():
    pods = [
        (pod["metadata"]["name"], pod["status"].get("phase"))
        for pod in _pods()
        if pod["metadata"]["name"].startswith(FILE_JOB_PREFIX)
        and not pod["metadata"].get("deletionTimestamp")
        and pod["status"].get("phase") in ("Pending", "Running")
    ]
    return sorted(pods, key=lambda pod: pod[1] != "Running")


def file_pod():
    """Name of a running pod that mounts the storage, starting one if needed."""
    pods = _file_pods()
    if not pods:
        name = FILE_JOB_PREFIX + datetime.now().strftime("%m%d-%H%M%S")
        print(f"Starting {name}, a CPU-only job for copying files ...", flush=True)
        submit(
            submit_command(
                name, f"exec sleep {FILE_JOB_SECONDS}", cpu=1, memory="2G",
                extra=("--auto-deletion-time-after-completion", "10m"),
            )
        )
    deadline = time.monotonic() + START_TIMEOUT_SECONDS
    while not pods or pods[0][1] != "Running":
        if time.monotonic() > deadline:
            raise ClusterError("The file-copy job did not start within 15 minutes; see `runai list`.")
        time.sleep(3)
        pods = _file_pods()
    return pods[0][0]


def remote_bash(script, *args, input=None, allow=(0,)):
    """Run a bash script on the storage pod; args arrive as $0, $1, ..."""
    command = _kubectl("exec", "-i", file_pod(), "--", "bash", "-c", script, *args)
    return _run(command, input=input, allow=allow)


def push_archive(archive, destination):
    """Unpack a .tar.gz into a new directory, which appears only once complete."""
    remote_bash(
        'set -e; rm -rf "$0.partial"; mkdir -p "$0.partial"; '
        'tar -xzf - -C "$0.partial"; mv "$0.partial" "$0"',
        destination,
        input=archive,
    )


def read_file(path):
    """Contents of a remote file, or None if it does not exist."""
    result = remote_bash(f'[ -f "$0" ] || exit {MISSING}; cat "$0"', path, allow=(0, MISSING))
    return None if result.returncode == MISSING else result.stdout


def list_dir(path):
    """Names in a remote directory; empty if it does not exist."""
    result = remote_bash(f'[ -d "$0" ] || exit {MISSING}; ls -1A "$0"', path, allow=(0, MISSING))
    return [] if result.returncode == MISSING else result.stdout.decode().splitlines()


def stop_file_jobs():
    for name in sorted({pod.rsplit("-", 2)[0] for pod, _ in _file_pods()}):
        _run(["runai", "delete", "job", name, "--project", config.PROJECT])
        print(f"Deleted {name}")


def full_path(path):
    return posixpath.normpath(posixpath.join(config.ROOT, path))


def download(path, folder):
    """Copy a remote file or directory into a local folder; returns where it landed.

    Streams to disk, and leaves nothing behind under the final name if interrupted.
    """
    parent, name = posixpath.split(full_path(path))
    target = Path(folder) / name
    if target.exists():
        raise FileExistsError(f"{target} already exists; delete or rename it first.")
    partial = Path(folder) / f"{name}.partial"
    subprocess.run(["rm", "-rf", str(partial)], check=True)
    partial.mkdir(parents=True)
    script = f'[ -e "$0/$1" ] || exit {MISSING}; tar -cf - -C "$0" "$1"'
    command = _kubectl("exec", "-i", file_pod(), "--", "bash", "-c", script, parent, name)
    with subprocess.Popen(command, stdout=subprocess.PIPE, stderr=subprocess.PIPE) as process:
        try:
            with tarfile.open(fileobj=process.stdout, mode="r|") as archive:
                archive.extractall(partial, filter="data")
        except tarfile.TarError:
            pass  # an empty or cut-off archive; the exit status below says why
        process.stdout.read()
        error = process.stderr.read().decode(errors="replace").strip()
    if process.returncode == MISSING:
        raise FileNotFoundError(f"No such file on the cluster: {full_path(path)}")
    if process.returncode or not (partial / name).exists():
        raise ClusterError(f"Download of {full_path(path)} failed: {error}")
    (partial / name).rename(target)
    partial.rmdir()
    return target


def main(args):
    if args == ["stop"]:
        stop_file_jobs()
    elif args[:1] == ["ls"] and len(args) <= 2:
        path = full_path(args[1] if len(args) == 2 else ".")
        listing = remote_bash(f'[ -e "$0" ] || exit {MISSING}; ls -lhA "$0"', path, allow=(0, MISSING))
        if listing.returncode == MISSING:
            sys.exit(f"No such file on the cluster: {path}")
        print(listing.stdout.decode(), end="")
    elif args[:1] == ["get"] and len(args) in (2, 3):
        folder = args[2] if len(args) == 3 else "results/cluster"
        print(f"Downloaded to {download(args[1], folder)}")
    else:
        sys.exit("usage: python -m cluster.remote ls [PATH] | get PATH [FOLDER] | stop")


if __name__ == "__main__":
    try:
        main(sys.argv[1:])
    except (ClusterError, FileExistsError, FileNotFoundError) as error:
        sys.exit(str(error))
