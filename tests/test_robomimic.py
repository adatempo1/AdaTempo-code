"""Exercise the Robomimic CLI with synthetic episodes and a DP test double."""
import importlib.util
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

import h5py
import numpy as np

from adatempo.backends.robomimic.generate import OBS_SHAPES


ROOT = Path(__file__).resolve().parents[1]


class RobomimicTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory(prefix="robomimic test ")
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.source = self.root / "image_abs.hdf5"
        with h5py.File(self.source, "w") as f:
            data = f.create_group("data")
            data.attrs["env_args"] = json.dumps({"env_name": "Can"})
            for i, n in enumerate((24, 29, 34)):
                t = np.linspace(0, 1, n)
                actions = np.stack([t**2, np.sin(t * 3 + i * .04), t,
                                    t / 3, t / 4, t / 5, np.where(t < .6, -1, 1)],
                                   axis=-1).astype("f4")
                demo = data.create_group(f"demo_{i}")
                demo["actions_abs"] = actions
                demo["actions"] = np.zeros_like(actions)  # Must prefer actions_abs.
                demo["states"] = actions[:, :3]
                demo["rewards"] = np.zeros(n)
                demo["dones"] = np.zeros(n, dtype="u1")
                for group in ("obs", "next_obs"):
                    for key, shape in OBS_SHAPES.items():
                        dtype = "u1" if key.endswith("_image") else "f4"
                        demo[f"{group}/{key}"] = np.zeros((n, *shape), dtype=dtype)
                    demo[f"{group}/robot0_eef_quat"][:, 3] = 1
            f["mask/train"] = np.asarray([b"demo_0", b"demo_1"])
            f["mask/valid"] = np.asarray([b"demo_2"])

    def command(self, *args):
        env = dict(os.environ)
        env.pop("DIFFUSION_POLICY_ROOT", None)
        return subprocess.run([sys.executable, "-m", "adatempo", *map(str, args)],
                              cwd=ROOT, capture_output=True, text=True, env=env)

    def generate(self, out, *flags):
        return self.command("robomimic", "generate", "--source", self.source,
                            "--output", out, "--cmin", 1.6, "--cmax", 2.4, *flags)

    def dp_stub(self):
        dp = self.root / "Diffusion Policy"
        module = dp / "diffusion_policy"
        (module / "dataset").mkdir(parents=True)
        (module / "workspace").mkdir()
        (module / "__init__.py").touch()
        (module / "dataset/robomimic_replay_image_dataset.py").write_text(
            "from pathlib import Path\n"
            "class RobomimicReplayImageDataset:\n"
            "    def __init__(self, dataset_path, shape_meta, **kwargs):\n"
            "        assert Path(dataset_path).is_file() and kwargs['abs_action']\n"
            "        assert shape_meta.action.shape == [10]\n"
            "    def __len__(self): return 130\n"
        )
        (module / "workspace/train_diffusion_unet_hybrid_workspace.py").write_text(
            "import os\n"
            "class TrainDiffusionUnetHybridWorkspace:\n"
            "    def __init__(self, cfg, output_dir):\n"
            "        self.cfg, self.output_dir = cfg, output_dir\n"
            "        self.global_step = self.epoch = 0\n"
            "    def run(self):\n"
            "        assert os.environ['DP_DISABLE_ENV_RUNNER'] == '1'\n"
            "        assert self.cfg.training.seed == 7 and not self.cfg.training.resume\n"
            "        self.epoch = self.cfg.training.num_epochs\n"
            "        self.global_step = 3 * self.epoch\n"
            "    def save_checkpoint(self, path, use_thread):\n"
            "        assert not use_thread\n"
            "        path.parent.mkdir(exist_ok=True)\n"
            "        path.write_text('test checkpoint')\n"
        )
        (dp / "train.py").write_text(
            "import hydra\n"
            "from hydra.core.hydra_config import HydraConfig\n"
            "from hydra.utils import get_class\n"
            "@hydra.main(version_base='1.2')\n"
            "def main(cfg):\n"
            "    get_class(cfg._target_)(cfg, HydraConfig.get().runtime.output_dir).run()\n"
            "if __name__ == '__main__': main()\n"
        )
        return dp

    def test_generate_and_dry_run(self):
        paper, legacy = self.root / "paper", self.root / "legacy"
        source = self.source.read_bytes()
        for out, flags, mode in ((paper, (), "paper"),
                                 (legacy, ("--consensus-mode", "legacy"), "legacy")):
            result = self.generate(out, *flags)
            self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
            meta = json.loads((out / "run.json").read_text())
            self.assertEqual((meta["group"], meta["episodes"], meta["consensus_mode"]),
                             ("robomimic", 3, mode))
            self.assertNotIn("task", meta)
            with h5py.File(out / "dataset.hdf5") as f:
                self.assertEqual(f["data"].attrs["adatempo_consensus_mode"], mode)
                demo = f["data/demo_0"]
                self.assertLess(len(demo["actions"]), 24)
                self.assertGreater(np.abs(demo["actions"][:]).max(), 0)
                np.testing.assert_array_equal(demo["actions"][:], demo["actions_abs"][:])
                self.assertEqual(len(demo["obs/agentview_image"]), len(demo["actions"]))
                np.testing.assert_array_equal(f["mask/valid"][:], [b"demo_2"])
        self.assertEqual(source, self.source.read_bytes())
        with (np.load(paper / "labels/demo_0.npz") as a,
              np.load(legacy / "labels/demo_0.npz") as b):
            self.assertFalse(np.allclose(a["confidence"], b["confidence"]))
        dp = self.dp_stub()
        result = self.command("robomimic", "train", "--run", paper,
                              "--dp-root", dp, "--target-updates", 10, "--dry-run")
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertIn(str(paper / "dataset.hdf5"), result.stdout)
        self.assertIn("--target-updates 10", result.stdout)
        self.assertFalse((paper / "dp").exists())
        self.assertNotEqual(self.generate(paper).returncode, 0)

    def test_reject_unconfirmed_actions(self):
        with h5py.File(self.source, "a") as f:
            demo = f["data/demo_0"]
            demo["actions"][:] = demo["actions_abs"][:]
            del demo["actions_abs"]
        result = self.generate(self.root / "ambiguous")
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("--confirm-absolute-actions", result.stderr)
        result = self.generate(self.root / "absolute", "--confirm-absolute-actions")
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)

    def test_reached_pose_calibration(self):
        out = self.root / "reached"
        result = self.generate(out, "--reached-pose-labels")
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("--base-pos", result.stderr)
        result = self.generate(out, "--reached-pose-labels", "--base-pos", 1, 2, 3,
                               "--base-quat-wxyz", 1, 0, 0, 0,
                               "--eef-to-controller-rotvec", 0, 0, 0)
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        with h5py.File(out / "dataset.hdf5") as f:
            self.assertTrue(f["data"].attrs["adatempo_reached_pose"])
            actions = f["data/demo_0/actions"][:]
            np.testing.assert_array_equal(actions[:, :3], np.tile([-1, -2, -3], (len(actions), 1)))

    @unittest.skipUnless(importlib.util.find_spec("hydra"), "optional Hydra launcher test")
    def test_training_handoff_and_final_checkpoint(self):
        out = self.root / "can"
        result = self.generate(out)
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        result = self.command("robomimic", "train", "--run", out, "--dp-root", self.dp_stub(),
                              "--target-updates", 10, "--seed", 7, "--device", "cpu")
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        training = out / "dp"
        plan = json.loads((training / "training_plan.json").read_text())
        self.assertEqual((plan["epochs"], plan["planned_optimizer_updates"]), (4, 12))
        report = json.loads((training / "final_training.json").read_text())
        self.assertEqual(report["global_step"], 12)
        self.assertEqual(Path(report["checkpoint"]).read_text(), "test checkpoint")
