"""Reliable ACT training entry point for the qz102 server."""

import argparse
import json
import os
import pickle
import random
import re
import time
from pathlib import Path

import h5py
import numpy as np
import torch
from torch.utils.data import DataLoader

from policy import ACTPolicy
from utils import EpisodicDataset, compute_dict_mean, get_norm_stats


CAMERA_NAMES = ["cam_high", "cam_left_wrist", "cam_right_wrist"]
EPISODE_RE = re.compile(r"episode_(\d+)\.hdf5$")


def parse_args():
    parser = argparse.ArgumentParser(description="Train an ACT base policy on ALOHA HDF5 episodes")
    parser.add_argument("--dataset_dir", required=True)
    parser.add_argument("--ckpt_dir", required=True)
    parser.add_argument("--num_episodes", type=int, default=None)
    parser.add_argument("--num_epochs", type=int, default=3000)
    parser.add_argument("--batch_size", type=int, default=4)
    parser.add_argument("--num_workers", type=int, default=2)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--val_ratio", type=float, default=0.2)
    parser.add_argument("--resume", default="", help="Path to training_state_last.pt")
    parser.add_argument("--max_train_steps", type=int, default=0, help="Per-epoch limit for smoke tests")
    parser.add_argument("--max_val_steps", type=int, default=0, help="Per-epoch limit for smoke tests")
    parser.add_argument("--save_every", type=int, default=100)
    parser.add_argument("--lr", type=float, default=4e-5)
    parser.add_argument("--lr_backbone", type=float, default=4e-5)
    parser.add_argument("--weight_decay", type=float, default=1e-4)
    parser.add_argument("--backbone", default="resnet18")
    parser.add_argument("--loss_function", choices=["l1", "l2", "smooth_l1"], default="l1")
    parser.add_argument("--chunk_size", type=int, default=32)
    parser.add_argument("--kl_weight", type=int, default=10)
    parser.add_argument("--hidden_dim", type=int, default=512)
    parser.add_argument("--dim_feedforward", type=int, default=3200)
    parser.add_argument("--enc_layers", type=int, default=4)
    parser.add_argument("--dec_layers", type=int, default=7)
    parser.add_argument("--nheads", type=int, default=8)
    parser.add_argument("--dropout", type=float, default=0.1)
    parser.add_argument("--arm_delay_time", type=int, default=0)
    parser.add_argument("--device", default="cuda")
    return parser.parse_args()


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def discover_and_validate(dataset_dir, requested_count):
    dataset_dir = Path(dataset_dir).expanduser().resolve()
    discovered = []
    for path in dataset_dir.glob("episode_*.hdf5"):
        match = EPISODE_RE.match(path.name)
        if match:
            discovered.append((int(match.group(1)), path))
    discovered.sort()
    if requested_count is not None:
        expected = list(range(requested_count))
        ids = [episode_id for episode_id, _ in discovered if episode_id < requested_count]
        if ids != expected:
            missing = sorted(set(expected) - set(ids))
            raise ValueError(f"Missing requested episode IDs: {missing}")
        discovered = [(episode_id, dataset_dir / f"episode_{episode_id}.hdf5") for episode_id in expected]
    if len(discovered) < 2:
        raise ValueError("At least two complete episodes are required")

    lengths = {}
    for episode_id, path in discovered:
        with h5py.File(path, "r") as root:
            for key in ["/action", "/observations/qpos"]:
                if key not in root:
                    raise ValueError(f"{path}: missing {key}")
            stored_len = int(root["/action"].shape[0])
            valid_len = min(int(root.attrs.get("valid_length", stored_len)), stored_len)
            if valid_len < 2:
                raise ValueError(f"{path}: invalid valid_length={valid_len}")
            if root["/action"].shape[1] != 14 or root["/observations/qpos"].shape[1] != 14:
                raise ValueError(f"{path}: expected 14-dimensional joints")
            if root["/observations/qpos"].shape[0] < valid_len:
                raise ValueError(f"{path}: qpos shorter than valid_length")
            for camera in CAMERA_NAMES:
                key = f"/observations/images/{camera}"
                if key not in root or root[key].shape[0] < valid_len:
                    raise ValueError(f"{path}: missing or short camera stream {camera}")
            lengths[episode_id] = valid_len
    return dataset_dir, [episode_id for episode_id, _ in discovered], lengths


def make_policy_config(args):
    return {
        "lr": args.lr,
        "lr_backbone": args.lr_backbone,
        "backbone": args.backbone,
        "masks": False,
        "weight_decay": args.weight_decay,
        "dilation": False,
        "position_embedding": "sine",
        "loss_function": args.loss_function,
        "chunk_size": args.chunk_size,
        "camera_names": CAMERA_NAMES,
        "use_depth_image": False,
        "use_robot_base": False,
        "kl_weight": args.kl_weight,
        "hidden_dim": args.hidden_dim,
        "dim_feedforward": args.dim_feedforward,
        "enc_layers": args.enc_layers,
        "dec_layers": args.dec_layers,
        "nheads": args.nheads,
        "dropout": args.dropout,
        "pre_norm": False,
    }


def make_loaders(args, dataset_dir, episode_ids, lengths, stats):
    rng = np.random.default_rng(args.seed)
    shuffled = np.array(episode_ids, dtype=np.int64)
    rng.shuffle(shuffled)
    val_count = max(1, int(round(len(shuffled) * args.val_ratio)))
    val_count = min(val_count, len(shuffled) - 1)
    val_ids = shuffled[:val_count].tolist()
    train_ids = shuffled[val_count:].tolist()
    max_len = max(lengths.values())
    dataset_args = (
        str(dataset_dir), CAMERA_NAMES, stats, args.arm_delay_time,
        False, False, max_len,
    )
    train_set = EpisodicDataset(train_ids, *dataset_args)
    val_set = EpisodicDataset(val_ids, *dataset_args)
    common = {
        "batch_size": args.batch_size,
        "num_workers": args.num_workers,
        "pin_memory": True,
        "persistent_workers": args.num_workers > 0,
    }
    if args.num_workers > 0:
        common["prefetch_factor"] = 2
    train_loader = DataLoader(train_set, shuffle=True, **common)
    val_loader = DataLoader(val_set, shuffle=False, **common)
    return train_loader, val_loader, train_ids, val_ids


def to_device(batch, device):
    image, depth, qpos, action, is_pad = batch
    return (
        image.to(device, non_blocking=True),
        None,
        qpos.to(device, non_blocking=True),
        action.to(device, non_blocking=True),
        is_pad.to(device, non_blocking=True),
    )


def mean_metrics(metrics):
    if not metrics:
        raise RuntimeError("No batches were produced")
    result = compute_dict_mean(metrics)
    return {key: float(value.item()) for key, value in result.items()}


def run_epoch(policy, loader, device, optimizer=None, max_steps=0):
    training = optimizer is not None
    policy.train(training)
    metrics = []
    context = torch.enable_grad() if training else torch.inference_mode()
    with context:
        for step, batch in enumerate(loader):
            if max_steps and step >= max_steps:
                break
            image, depth, qpos, action, is_pad = to_device(batch, device)
            output, _ = policy(image, depth, qpos, action, is_pad)
            if training:
                optimizer.zero_grad(set_to_none=True)
                output["loss"].backward()
                optimizer.step()
            metrics.append({key: value.detach() for key, value in output.items()})
    return mean_metrics(metrics)


def atomic_torch_save(value, path):
    path = Path(path)
    temp = path.with_suffix(path.suffix + ".tmp")
    torch.save(value, temp)
    os.replace(temp, path)


def strict_checkpoint_check(policy_config, checkpoint_path, device):
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    probe = ACTPolicy(policy_config).to(device)
    probe.load_state_dict(checkpoint, strict=True)
    del probe


def main():
    args = parse_args()
    if not 0.0 < args.val_ratio < 1.0:
        raise ValueError("--val_ratio must be between 0 and 1")
    if args.device.startswith("cuda") and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is unavailable")

    set_seed(args.seed)
    dataset_dir, episode_ids, lengths = discover_and_validate(args.dataset_dir, args.num_episodes)
    ckpt_dir = Path(args.ckpt_dir).expanduser().resolve()
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    stats = get_norm_stats(str(dataset_dir), max(episode_ids) + 1, False)
    train_loader, val_loader, train_ids, val_ids = make_loaders(
        args, dataset_dir, episode_ids, lengths, stats
    )
    policy_config = make_policy_config(args)
    run_config = {
        "format_version": 1,
        "policy_class": "ACT",
        "policy_config": policy_config,
        "state_dim": 14,
        "camera_names": CAMERA_NAMES,
        "dataset_dir": str(dataset_dir),
        "episode_ids": episode_ids,
        "train_episode_ids": train_ids,
        "val_episode_ids": val_ids,
        "episode_lengths": lengths,
        "dataset_target": "next_follower_qpos",
        "action_denormalization": "qpos_mean_std",
        "seed": args.seed,
        "batch_size": args.batch_size,
        "num_epochs": args.num_epochs,
        "arm_delay_time": args.arm_delay_time,
    }
    with open(ckpt_dir / "dataset_stats.pkl", "wb") as handle:
        pickle.dump(stats, handle)
    with open(ckpt_dir / "config.json", "w", encoding="utf-8") as handle:
        json.dump(run_config, handle, indent=2, sort_keys=True)

    device = torch.device(args.device)
    policy = ACTPolicy(policy_config).to(device)
    optimizer = policy.configure_optimizers()
    start_epoch = 0
    best_val = float("inf")
    best_epoch = -1
    if args.resume:
        resume = torch.load(Path(args.resume).expanduser(), map_location="cpu", weights_only=False)
        if resume["policy_config"] != policy_config:
            raise ValueError("Resume policy configuration does not match current arguments")
        policy.load_state_dict(resume["model"], strict=True)
        optimizer.load_state_dict(resume["optimizer"])
        start_epoch = int(resume["epoch"]) + 1
        best_val = float(resume["best_val"])
        best_epoch = int(resume["best_epoch"])

    log_path = ckpt_dir / "metrics.jsonl"
    for epoch in range(start_epoch, args.num_epochs):
        started = time.time()
        train_metrics = run_epoch(
            policy, train_loader, device, optimizer=optimizer, max_steps=args.max_train_steps
        )
        val_metrics = run_epoch(policy, val_loader, device, max_steps=args.max_val_steps)
        val_loss = val_metrics["loss"]
        if val_loss < best_val:
            best_val = val_loss
            best_epoch = epoch
            atomic_torch_save(policy.serialize(), ckpt_dir / "policy_best.ckpt")
        atomic_torch_save(policy.serialize(), ckpt_dir / "policy_last.ckpt")
        training_state = {
            "epoch": epoch,
            "best_epoch": best_epoch,
            "best_val": best_val,
            "model": policy.serialize(),
            "optimizer": optimizer.state_dict(),
            "policy_config": policy_config,
        }
        atomic_torch_save(training_state, ckpt_dir / "training_state_last.pt")
        if args.save_every > 0 and (epoch + 1) % args.save_every == 0:
            atomic_torch_save(policy.serialize(), ckpt_dir / f"policy_epoch_{epoch + 1}.ckpt")
        record = {
            "epoch": epoch,
            "seconds": round(time.time() - started, 3),
            "train": train_metrics,
            "val": val_metrics,
            "best_epoch": best_epoch,
            "best_val": best_val,
        }
        with open(log_path, "a", encoding="utf-8") as handle:
            handle.write(json.dumps(record, sort_keys=True) + "\n")
        print(json.dumps(record, sort_keys=True), flush=True)

    strict_checkpoint_check(policy_config, ckpt_dir / "policy_best.ckpt", device)
    print(f"Strict checkpoint reload passed: {ckpt_dir / 'policy_best.ckpt'}")


if __name__ == "__main__":
    main()
