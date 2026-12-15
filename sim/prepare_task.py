"""Validate a reached-pose retimed RoboMimic task and build a scratch config."""
import argparse
import json
import math
import sys
from pathlib import Path

import h5py
import hydra
import numpy as np
from omegaconf import OmegaConf

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE / "frozen_eval"))
from audit import digest, write

OmegaConf.register_new_resolver("eval", eval, replace=True)

p = argparse.ArgumentParser()
p.add_argument("--variant", type=Path, required=True)
p.add_argument("--source", type=Path, required=True)
# Can uses the same image-absolute reached-pose schema as the other
# RoboMimic tasks; the task name is forwarded into the reference config.
p.add_argument("--task", choices=("square", "lift", "can"), required=True)
p.add_argument("--method", choices=("adatempo",), required=True)
p.add_argument("--target-updates", type=int, required=True)
args = p.parse_args()

variant = args.variant.resolve()
dataset = variant / "dataset.hdf5"
manifest = json.loads((variant / "manifest.json").read_text())
checks = 0
with h5py.File(dataset) as out, h5py.File(args.source) as source:
    assert len(out["data"]) == len(source["data"]) == 200
    for name, demo in out["data"].items():
        assert demo["actions"].shape[1] == 7
        assert np.array_equal(demo["actions"][:], demo["actions_abs"][:])
        for key in ("actions", "obs/robot0_eef_pos", "obs/robot0_eef_quat", "obs/robot0_gripper_qpos"):
            assert len(demo[key]) == len(demo["actions"])
            assert np.isfinite(demo[key][:]).all()
            checks += 1
        assert len(demo["obs/agentview_image"]) == len(demo["actions"])
        if args.method == "adatempo":
            assert np.all(np.diff(demo["adatempo/source_phase"][:]) > 0)
    assert manifest["reached_pose"] is True
    assert manifest["source_total_steps"] == sum(len(x["actions"]) for x in source["data"].values())
    assert digest(dataset) == manifest["output_sha256"]

cfg = OmegaConf.load(HERE / "reference_train.yaml")
cfg.task_name = f"{args.task}_ph"
cfg.task.name = f"{args.task}_image"
cfg.task.task_name = args.task
cfg.task.dataset_path = str(dataset)
cfg.task.dataset.dataset_path = str(dataset)
cfg.task.env_runner.dataset_path = str(dataset)
cfg.training.resume = False
cfg.training.seed = 42
ds = hydra.utils.instantiate(cfg.task.dataset)
from torch.utils.data import DataLoader
batches = len(DataLoader(ds, **cfg.dataloader))
epochs = math.ceil(args.target_updates / batches)
cfg.training.num_epochs = epochs
(variant / "config").mkdir(exist_ok=True)
OmegaConf.save(cfg, variant / "config/train.yaml")
write(variant / "strict_validation.json", dict(
    ok=True, task=args.task, method=args.method, episodes=200,
    checked_arrays=checks, dataset_sha256=digest(dataset)))
write(variant / "training_plan.json", dict(
    scratch=True, task=args.task, method=args.method,
    batches_per_epoch=batches, epochs=epochs,
    target_updates=args.target_updates, actual_updates=batches * epochs,
    train_samples=len(ds), train_demos=int(ds.train_mask.sum()),
    validation_demos=int((~ds.train_mask).sum()),
    observation_order=list(cfg.task.shape_meta.obs)))
print("PREPARED", args.task, args.method, epochs, batches, flush=True)
