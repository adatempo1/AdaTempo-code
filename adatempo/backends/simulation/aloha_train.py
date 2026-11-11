#!/usr/bin/env python3
"""Train a standard ACT policy on trajectories generated from AdaTempo c labels.

This deliberately does not pass --speedup to the DemoSpeedup loader.  The
dataset loader below understands valid_length and computes normalization only
from valid generated frames, while preserving the original ACT loss/trainer.
"""

from __future__ import annotations

import argparse
import json
import os
import pickle
import sys
from pathlib import Path

import h5py
import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset


def make_loader(dataset_dir, num_episodes, camera_names, batch_size_train, batch_size_val, *unused, **kwargs):
    train_ratio = 0.8
    shuffled = np.random.permutation(num_episodes)
    train_ids = shuffled[: int(train_ratio * num_episodes)]
    val_ids = shuffled[int(train_ratio * num_episodes) :]
    stats = get_norm_stats(dataset_dir, num_episodes)
    train = AdaTempoDataset(train_ids, dataset_dir, camera_names, stats)
    val = AdaTempoDataset(val_ids, dataset_dir, camera_names, stats)
    train_loader = DataLoader(train, batch_size=batch_size_train, shuffle=True, pin_memory=True, num_workers=1, prefetch_factor=1)
    val_loader = DataLoader(val, batch_size=batch_size_val, shuffle=True, pin_memory=True, num_workers=1, prefetch_factor=1)
    print(f"AdaTempo loader train={len(train_ids)} val={len(val_ids)} valid-only normalization", flush=True)
    return train_loader, val_loader, stats, True


def get_norm_stats(dataset_dir: str, num_episodes: int) -> dict:
    qpos_parts = []
    action_parts = []
    example_qpos = None
    for episode in range(num_episodes):
        with h5py.File(Path(dataset_dir) / f"episode_{episode}.hdf5", "r") as root:
            valid = int(root.attrs["valid_length"])
            qpos = np.asarray(root["/observations/qpos"][:valid], dtype=np.float32)
            action = np.asarray(root["/action"][:valid], dtype=np.float32)
            qpos_parts.append(torch.from_numpy(qpos))
            action_parts.append(torch.from_numpy(action))
            example_qpos = qpos
    all_qpos = torch.cat(qpos_parts, dim=0)
    all_action = torch.cat(action_parts, dim=0)
    action_mean = all_action.mean(dim=0)
    action_std = torch.clamp(all_action.std(dim=0), 1e-2, 10.0)
    action_max = all_action.max(dim=0).values
    action_min = all_action.min(dim=0).values
    qpos_mean = all_qpos.mean(dim=0)
    qpos_std = torch.clamp(all_qpos.std(dim=0), 1e-2, 10.0)
    return {
        "action_mean": action_mean.numpy(),
        "action_std": (2.0 * action_std).numpy(),
        "qpos_mean": qpos_mean.numpy(),
        "qpos_std": qpos_std.numpy(),
        "example_qpos": example_qpos,
        "valid_frame_count": int(all_qpos.shape[0]),
        "normalization_source": "valid_length_only",
    }


class AdaTempoDataset(Dataset):
    def __init__(self, episode_ids, dataset_dir, camera_names, norm_stats):
        self.episode_ids = [int(x) for x in episode_ids]
        self.dataset_dir = str(dataset_dir)
        self.camera_names = list(camera_names)
        self.norm_stats = norm_stats
        self.is_sim = True

    def __len__(self):
        return len(self.episode_ids)

    def __getitem__(self, index):
        episode_id = self.episode_ids[index]
        path = Path(self.dataset_dir) / f"episode_{episode_id}.hdf5"
        with h5py.File(path, "r") as root:
            max_len = int(root["/action"].shape[0])
            valid_len = int(root.attrs["valid_length"])
            start_ts = int(np.random.choice(valid_len))
            qpos = np.asarray(root["/observations/qpos"][start_ts], dtype=np.float32)
            image_dict = {name: np.asarray(root[f"/observations/images/{name}"][start_ts], dtype=np.uint8) for name in self.camera_names}
            action = np.asarray(root["/action"][start_ts:valid_len], dtype=np.float32)
        action_len = int(action.shape[0])
        padded_action = np.zeros((max_len, action.shape[1]), dtype=np.float32)
        padded_action[:action_len] = action
        is_pad = np.zeros(max_len, dtype=np.bool_)
        is_pad[action_len:] = True
        all_cam_images = np.stack([image_dict[name] for name in self.camera_names], axis=0)
        image_data = torch.from_numpy(all_cam_images).permute(0, 3, 1, 2).float() / 255.0
        action_data = torch.from_numpy(padded_action).float()
        action_data = (action_data - torch.from_numpy(self.norm_stats["action_mean"])) / torch.from_numpy(self.norm_stats["action_std"])
        qpos_data = torch.from_numpy(qpos).float()
        qpos_data = (qpos_data - torch.from_numpy(self.norm_stats["qpos_mean"])) / torch.from_numpy(self.norm_stats["qpos_std"])
        return image_data, qpos_data, action_data, torch.from_numpy(is_pad)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset-dir", required=True)
    parser.add_argument("--ckpt-dir", required=True)
    parser.add_argument("--num-episodes", type=int, default=50)
    parser.add_argument("--episode-len", type=int, default=None)
    parser.add_argument("--chunk-size", type=int, default=25)
    parser.add_argument("--epochs", type=int, default=16000)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--lr", type=float, default=1e-5)
    parser.add_argument("--kl-weight", type=float, default=10.0)
    parser.add_argument("--hidden-dim", type=int, default=512)
    parser.add_argument("--dim-feedforward", type=int, default=3200)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--source-root", required=True)
    parser.add_argument("--task-name", default="sim_adatempo_act")
    args = parser.parse_args()
    dataset_dir = Path(args.dataset_dir).expanduser().resolve()
    ckpt_dir = Path(args.ckpt_dir).expanduser().resolve()
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    with open(dataset_dir / "manifest.json") as handle:
        manifest = json.load(handle)
    episode_len = args.episode_len or int(manifest["max_length"])
    source_root = Path(args.source_root).expanduser().resolve()
    sys.path.insert(0, str(source_root))
    sys.path.insert(0, str(source_root / "act"))
    import constants as top_constants

    top_constants.SIM_TASK_CONFIGS[args.task_name] = {
        "dataset_dir": str(dataset_dir),
        "num_episodes": int(args.num_episodes),
        "episode_len": int(episode_len),
        "camera_names": ["top"],
    }
    import act.imitate_episodes as trainer
    trainer.load_data = make_loader

    metadata = {
        "method": "AdaTempo-labeled virtual-phase ACT",
        "dataset_dir": str(dataset_dir),
        "dataset_manifest": manifest,
        "source_root": str(source_root),
        "task_name": args.task_name,
        "num_episodes": args.num_episodes,
        "episode_len": episode_len,
        "chunk_size": args.chunk_size,
        "num_epochs": args.epochs,
        "batch_size": args.batch_size,
        "lr": args.lr,
        "kl_weight": args.kl_weight,
        "hidden_dim": args.hidden_dim,
        "dim_feedforward": args.dim_feedforward,
        "seed": args.seed,
        "speedup_flag": False,
        "loader": "valid_length_only",
    }
    train_args = {
        "eval": False,
        "eval_speed": False,
        "label": False,
        "ckpt_dir": str(ckpt_dir),
        "policy_class": "ACT",
        "onscreen_render": False,
        "task_name": args.task_name,
        "batch_size": args.batch_size,
        "num_epochs": args.epochs,
        "speedup": False,
        "constant_waypoint": None,
        "lr": args.lr,
        "chunk_size": args.chunk_size,
        "kl_weight": args.kl_weight,
        "hidden_dim": args.hidden_dim,
        "dim_feedforward": args.dim_feedforward,
        "seed": args.seed,
        "temporal_agg": True,
        "diffusion_policy_cfg": "",
    }
    # The upstream ACT DETR builder still calls argparse.parse_args() when it
    # constructs the policy.  Give that parser only the required, harmless
    # arguments; the actual training values are supplied through train_args.
    sys.argv = [
        "adatempo_act_internal",
        "--ckpt_dir", str(ckpt_dir),
        "--policy_class", "ACT",
        "--task_name", args.task_name,
        "--seed", str(args.seed),
        "--num_epochs", str(args.epochs),
    ]
    print(json.dumps(metadata, indent=2), flush=True)
    trainer.main(train_args)
    # Strictly reload the final best state before marking completion.
    best = ckpt_dir / "policy_best.ckpt"
    if not best.exists():
        raise RuntimeError("ACT trainer returned without policy_best.ckpt")
    payload = torch.load(best, map_location="cpu")
    if not isinstance(payload, dict) or not payload:
        raise RuntimeError("policy_best.ckpt is empty or malformed")
    metadata["policy_best_bytes"] = best.stat().st_size
    (ckpt_dir / "config.json").write_text(json.dumps(metadata, indent=2) + "\n")
    (ckpt_dir / "TRAINING_COMPLETE").write_text("strict_reload=passed\n")


if __name__ == "__main__":
    main()
