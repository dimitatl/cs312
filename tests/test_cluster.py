"""Checks for the RCP launcher. Nothing here contacts the cluster or W&B."""
import io
import json
import os
import pickle
import signal
import subprocess
import sys
import tarfile
import tempfile
import time
import unittest
from contextlib import redirect_stdout
from dataclasses import replace
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch

from cluster import config, launch, prepare_data, remote
from data import TokenDatasetConfig, load_preprocessed_token_dataset
from model_config import LMConfig
from train import TrainConfig, training_run_name
from utils import REPO_ROOT


def write_split(path, rows, length=8, seed=0):
    path.mkdir(parents=True)
    tokens = np.random.default_rng(seed).integers(0, 32, size=(rows, length), dtype=np.uint16)
    tokens.tofile(path / "tokens.bin")
    (path / "metadata.json").write_text(
        json.dumps(dict(dtype="uint16", num_sequences=rows, seq_len=length))
    )


class LaunchTests(unittest.TestCase):
    def test_split_covers_every_call_once(self):
        self.assertEqual(launch.split(list("abcde"), 2), [["a", "c", "e"], ["b", "d"]])
        self.assertEqual(len(launch.split(list("abcde"))), config.MAX_PARALLEL_JOBS)
        self.assertEqual(launch.split(["a"], 8), [["a"]])

    def test_submit_command(self):
        command = remote.submit_command("job", "exec true", gpus=1, wandb=True)
        text = " ".join(command)
        for part in (
            f"--image {config.IMAGE}", "--run-as-uid 289923", "--run-as-gid 78797", "--gpu 1",
            "--existing-pvc claimname=esl-scratch,path=/scratch",
            "--environment WANDB_API_KEY=SECRET:wandb-secret,secret1",
        ):
            self.assertIn(part, text)
        self.assertEqual(command[-5:], ["--command", "--", "/bin/bash", "-c", "exec true"])
        self.assertIn("--node-pools default", text)
        self.assertIn("--node-pools h100", " ".join(remote.submit_command("j", "x", gpus=1, gpu="H100")))
        self.assertNotIn("--gpu", remote.submit_command("job", "x"))
        with self.assertRaisesRegex(ValueError, "Unknown gpu"):
            remote.submit_command("job", "x", gpus=1, gpu="B300")

    def test_job_names_are_valid(self):
        with patch.object(remote, "_run", side_effect=AssertionError("contacted the cluster")):
            with redirect_stdout(io.StringIO()):
                made = launch.launch([("m:f", (), {})] * 20, name="model-d8-lr0.003-tok614M-" + "x" * 80,
                                     max_parallel=12, dry_run=True)
        self.assertEqual(len(made.jobs), 12)
        for name in made.jobs:
            self.assertRegex(name, r"^[a-z][a-z0-9-]*[a-z0-9]$")
            self.assertLessEqual(len(name) + len("-0-0"), 63)

    def test_snapshot_has_the_code_and_the_calls(self):
        calls = [[("cluster.worker:run_training", (TrainConfig(metric_loggers=()),), {})]]
        with tarfile.open(fileobj=io.BytesIO(launch._snapshot(calls))) as archive:
            names = archive.getnames()
            loaded = pickle.loads(archive.extractfile("launch.pkl").read())
        for name in ("train.py", "cluster/start_job.sh", "cluster/worker.py", config.REQUIREMENTS):
            self.assertIn(name, names)
        self.assertFalse([n for n in names if n.startswith(("lectures/", ".git/", ".venv"))])
        self.assertEqual(loaded[0][0][1][0], calls[0][0][1][0])

    def test_training_launch_rejects_mistakes(self):
        offline = TrainConfig(wandb_online=False)
        with self.assertRaisesRegex(ValueError, "overwrite each other"):
            launch.launch_training_jobs([offline, offline], dry_run=True)
        with self.assertRaisesRegex(ValueError, "CONFIG_WANDB_ENTITY"):
            launch.launch_training_jobs([TrainConfig(wandb_entity="YOUR_X")], dry_run=True)


class DownloadTests(unittest.TestCase):
    """download(), with kubectl replaced by running the same script here."""

    def run_download(self, path, folder):
        def local(*args):
            return list(args[args.index("--") + 1:])

        with patch.object(remote, "_kubectl", local), patch.object(remote, "file_pod", lambda: "pod"), \
                patch.object(config, "ROOT", self.root):
            return remote.download(path, folder)

    def test_files_folders_and_mistakes(self):
        with tempfile.TemporaryDirectory() as self.root, tempfile.TemporaryDirectory() as here:
            run = Path(self.root) / "ckpts" / "a run"
            run.mkdir(parents=True)
            (run / "metadata.json").write_text("{}")
            (run / "model.pt").write_bytes(os.urandom(3_000_000))
            target = self.run_download("ckpts/a run", here)
            self.assertEqual((target / "model.pt").read_bytes(), (run / "model.pt").read_bytes())
            target = self.run_download("ckpts/a run/metadata.json", here)
            self.assertEqual(target.read_text(), "{}")
            with self.assertRaises(FileExistsError):
                self.run_download("ckpts/a run", here)
            with self.assertRaisesRegex(FileNotFoundError, "ckpts/nope"):
                self.run_download("ckpts/nope", Path(here) / "new")


class WorkerTests(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name)
        self.launch_file = self.root / "launch.pkl"

    def start(self, calls):
        self.launch_file.write_bytes(pickle.dumps([calls]))
        return subprocess.Popen(
            [sys.executable, "-m", "cluster.worker", str(self.launch_file), "0"], cwd=REPO_ROOT,
            stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
            env={**os.environ, "DL_ALCHEMY_MODEL_DIR": str(self.root / "models")},
        )

    def test_results_failures_and_restart(self):
        calls = [("math:sqrt", (9,), {}), ("math:sqrt", (-1,), {}), ("math:sqrt", (4,), {})]
        process = self.start(calls)
        output, _ = process.communicate(timeout=60)
        self.assertEqual(process.returncode, 1, output)  # one failed, the others still ran
        results = {p.name: json.loads(p.read_text())["result"] for p in (self.root / "done").iterdir()}
        self.assertEqual(results, {"0-0.json": 3.0, "0-2.json": 2.0})
        output, _ = self.start(calls).communicate(timeout=60)
        self.assertEqual(output.count("already finished"), 2)

    def test_preempted_training_exits_nonzero_and_resumes(self):
        for split in ("train", "val"):
            write_split(self.root / split, 40)
        run = TrainConfig(
            run_name="tiny",
            model_config=LMConfig("tiny", 32, 8, 16, 32, 1, 2, 2, head_dim=8),
            train_dataset=TokenDatasetConfig("train", "test", 8, path=str(self.root / "train")),
            val_dataset=TokenDatasetConfig("val", "test", 8, path=str(self.root / "val")),
            num_train_sequences=40, batch_size=4, num_epochs=400.0, precision="fp32", num_evals=2,
            data_seed=None, wandb_online=False, metric_loggers=(), latest_checkpoint_frequency=50,
            model_dir="/a/laptop/path",
        )
        calls = [("cluster.worker:run_training", (run,), {}), ("math:sqrt", (4,), {})]
        saved = self.root / "models" / "tiny"
        process = self.start(calls)
        deadline = time.monotonic() + 60
        while not (saved / "latest.pt").exists() and time.monotonic() < deadline:
            time.sleep(0.02)
        process.send_signal(signal.SIGTERM)
        output, _ = process.communicate(timeout=60)
        self.assertEqual(process.returncode, 128 + signal.SIGTERM, output)
        self.assertFalse((saved / "model.pt").exists(), "finished before it could be interrupted")
        self.assertFalse((self.root / "done").exists())  # nor did it go on to the next call

        process = self.start(calls)
        output, _ = process.communicate(timeout=120)
        self.assertEqual(process.returncode, 0, output)
        self.assertIn("Resuming training from completed step", output)
        self.assertTrue((saved / "model.pt").exists())


class DataTests(unittest.TestCase):
    def test_prepared_shuffle_matches_the_runtime_shuffle(self):
        with tempfile.TemporaryDirectory() as folder, redirect_stdout(io.StringIO()):
            base = Path(folder) / "dclm_9p6m_ctx1024"
            write_split(base / "train", 50)
            write_split(base / "val", 5, seed=1)
            target = prepare_data.build_shuffled(base, seed=42)
            self.assertEqual(target.name, "dclm_9p6m_ctx1024_ds42")
            prepared = load_preprocessed_token_dataset(target / "train").select(range(20)).shuffle(42)
            runtime = load_preprocessed_token_dataset(base / "train").select(range(20)).shuffle(42)
            np.testing.assert_array_equal(prepared[:20]["input_ids"], runtime[:20]["input_ids"])
            self.assertIsNone(prepared._tempdir)  # read directly, not shuffled again


class A6ResumeTests(unittest.TestCase):
    def test_interrupted_run_matches_uninterrupted_run(self):
        from experiments.a6_generalization import training
        from experiments.a6_generalization.common import Config

        with tempfile.TemporaryDirectory() as folder, redirect_stdout(io.StringIO()):
            root = Path(folder)
            (root / "splits").mkdir()
            rng = np.random.default_rng(4)
            for name, rows in (("target_30k", 16), ("validation", 4)):
                np.save(root / f"splits/{name}.npy", rng.integers(0, 19, (rows, 16), dtype=np.uint8))
            base = Config(width=64, depth=2, context=16, ntrain=16, batch=8, micro_batch=4, epochs=3,
                          attention_dropout=0.15, architecture="dense", adaptation="toward_initialization")

            def run(name):
                training.train(base, root=root, output=root / name, device="cpu")
                return torch.load(root / name / "model.pt", weights_only=False)["model"]

            whole = run("whole")
            evaluate, calls = training.evaluate, []

            def fail_on_fourth(*args, **kwargs):
                calls.append(1)
                if len(calls) == 4:
                    raise KeyboardInterrupt
                return evaluate(*args, **kwargs)

            with patch.object(training, "evaluate", fail_on_fourth), self.assertRaises(KeyboardInterrupt):
                run("resumed")
            resumed = run("resumed")
            for name in whole:
                torch.testing.assert_close(resumed[name], whole[name], rtol=0, atol=0)
            self.assertEqual(
                (root / "whole/history.json").read_text(), (root / "resumed/history.json").read_text()
            )
            self.assertFalse((root / "resumed/latest.pt").exists())
            with self.assertRaises(FileExistsError):
                run("whole")


if __name__ == "__main__":
    unittest.main()
