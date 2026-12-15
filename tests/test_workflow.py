"""Smoke-test the two commands with synthetic data and an ACT path stub."""
import json
import os
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

import h5py
import numpy as np
from scipy.ndimage import gaussian_filter1d

from adatempo.backends.real_world import generate as real_generate
from adatempo.backends.simulation import aloha_generate


ROOT = Path(__file__).resolve().parents[1]


class WorkflowTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.source = self.root / "episodes"
        self.source.mkdir()
        for i, n in enumerate((24, 29, 34)):
            t = np.linspace(0, 1, n)
            q = np.column_stack([np.sin(t * (j + 1) * .4 + i * .01)
                                 for j in range(14)]).astype("f4")
            with h5py.File(self.source / f"episode_{i}.hdf5", "w") as f:
                f["action"] = q
                f["observations/qpos"] = q
                f["observations/qvel"] = np.gradient(q, axis=0)
                f["observations/images/top"] = np.zeros((n, 8, 8, 3), "u1")

    def command(self, *args):
        env = {k: v for k, v in os.environ.items() if not k.startswith("ADATEMPO_")}
        return subprocess.run([sys.executable, "-m", "adatempo", *map(str, args)],
                              cwd=ROOT, capture_output=True, text=True, env=env)

    def generate(self, group, out, *flags):
        return self.command(group, "generate", "--source", self.source,
                            "--output", out, *flags)

    def test_real_world(self):
        self.check_workflow("real-world", "my-new-robot-task")

    def test_simulation(self):
        self.check_workflow("simulation", "my-new-simulation-task")

    def check_workflow(self, group, task):
        out = self.root / task
        run = self.generate(group, out, "--cmin", "1.91", "--cmax", "3.81")
        self.assertEqual(run.returncode, 0, run.stdout + run.stderr)
        meta = json.loads((out / "run.json").read_text())
        self.assertEqual((meta["episodes"], meta["cmin"], meta["cmax"]), (3, 1.91, 3.81))
        self.assertEqual(meta["consensus_mode"], "paper")
        self.assertNotIn("task", meta)
        root = self.root / f"{task}-fake-act"
        root.mkdir()
        if group == "real-world":
            (root / "train_server.py").touch()
            with np.load(out / "labels/episode_0.npz") as data:
                self.assertLess(len(data["virtual_phase"]), 24)
            target = out / "labels"
        else:
            (root / "constants.py").touch()
            (root / "act").mkdir()
            (root / "act/imitate_episodes.py").touch()
            target = out / "dataset"
            with h5py.File(target / "episode_0.hdf5") as f:
                self.assertLess(int(f.attrs["valid_length"]), 24)
        launch = self.command(group, "train", "--run", out, "--act-root", root,
                              "--epochs", 2, "--chunk-size", 14, "--dry-run")
        self.assertEqual(launch.returncode, 0, launch.stdout + launch.stderr)
        self.assertIn(str(target), launch.stdout)
        self.assertIn(str(out / "act"), launch.stdout)
        self.assertIn("--chunk_size 14" if group == "real-world" else "--chunk-size 14", launch.stdout)
        self.assertFalse((out / "act").exists())

    def test_consensus_on_identical_step_profiles(self):
        bins = 160
        profile = (np.arange(bins) >= bins // 2).astype(float)
        centers = (np.arange(bins) + 0.5) / bins
        boundary = (centers < 0.035) | (centers > 0.965)
        for backend in (real_generate, aloha_generate):
            for mode in ("paper", "legacy"):
                with self.subTest(backend=backend.__name__, mode=mode):
                    labels = self.root / backend.__name__ / mode / "labels"
                    argv = ["generate", "--source-dir", str(self.source),
                            "--labels-dir", str(labels), "--episodes", "3",
                            "--consensus-mode", mode]
                    if backend is aloha_generate:
                        argv += ["--output-dir", str(labels.parent / "dataset")]
                    with (patch.object(sys, "argv", argv),
                          patch.object(backend, "phase_tempo_profile", return_value=profile),
                          redirect_stdout(StringIO())):
                        backend.main()
                    expected_tempo = profile.copy()
                    if mode == "legacy":
                        expected_tempo = gaussian_filter1d(profile, sigma=3.0, mode="nearest")
                    expected_confidence = 1 / (1 + ((profile - expected_tempo) / 0.15) ** 2)
                    expected_tempo[boundary] = expected_confidence[boundary] = 0.0
                    for i in range(3):
                        with np.load(labels / f"episode_{i}.npz") as data:
                            for key, expected in (("tempo_label", expected_tempo),
                                                  ("confidence", expected_confidence)):
                                actual = np.interp(data["aligned_phase"], centers, expected,
                                                   left=0.0, right=0.0)
                                np.testing.assert_allclose(data[key], actual, atol=1e-5)
                    manifest_dir = labels.parent / "dataset" if backend is aloha_generate else labels
                    manifest = json.loads((manifest_dir / "manifest.json").read_text())
                    self.assertEqual(manifest["parameters"]["consensus_mode"], mode)

    def test_missing_bounds_and_dependencies(self):
        out = self.root / "pick"
        self.assertNotEqual(self.generate("real-world", out).returncode, 0)
        self.assertFalse(out.exists())
        self.assertNotEqual(self.generate("real-world", out,
                                          "--cmin", "4", "--cmax", "2").returncode, 0)
        self.assertEqual(self.generate("real-world", out,
                                       "--cmin", "1.9", "--cmax", "3.8").returncode, 0)
        bundled = self.command("real-world", "train", "--run", out, "--dry-run")
        self.assertEqual(bundled.returncode, 0, bundled.stderr)
        self.assertIn(str(ROOT / "real/act"), bundled.stdout)
        missing = self.command("real-world", "train", "--run", out,
                               "--act-root", self.root / "missing", "--dry-run")
        self.assertNotEqual(missing.returncode, 0)
        self.assertIn("ADATEMPO_REAL_ACT_ROOT", missing.stderr)
        self.assertNotEqual(self.generate("real-world", out,
                                          "--cmin", "1.9", "--cmax", "3.8").returncode, 0)
