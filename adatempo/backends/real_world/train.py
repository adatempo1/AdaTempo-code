#!/usr/bin/env python3
"""Train ACT on DTW-tempo virtual-phase folding trajectories.

Images stay in the original HDF5 files. Current qpos is linearly interpolated at
the sidecar virtual phase, images use the same nearest-frame rule as the source
insertion implementation, and targets are follower qpos at subsequent virtual
next phases.
"""

import argparse
import json
import sys
from pathlib import Path

import h5py
import numpy as np
import torch
from torch.utils.data import DataLoader


def interpolate_rows(values: np.ndarray, phases: np.ndarray) -> np.ndarray:
    phases = np.asarray(phases, dtype=np.float32).clip(0, len(values) - 1)
    lower = np.floor(phases).astype(np.int64)
    upper = np.minimum(lower + 1, len(values) - 1)
    fraction = (phases - lower).astype(np.float32)[:, None]
    return ((1.0 - fraction) * values[lower] + fraction * values[upper]).astype(np.float32)


def main():
    bootstrap = argparse.ArgumentParser(add_help=False)
    bootstrap.add_argument("--labels-dir", required=True)
    bootstrap.add_argument("--act-code-dir", required=True)
    extra, remaining = bootstrap.parse_known_args()
    sys.argv = [sys.argv[0], *remaining]

    labels_dir = Path(extra.labels_dir).resolve()
    if not (labels_dir / "LABELS_DONE").exists():
        raise RuntimeError(f"Incomplete labels directory: {labels_dir}")
    label_manifest = json.loads((labels_dir / "manifest.json").read_text())

    act_dir = Path(extra.act_code_dir).resolve()
    sys.path.insert(0, str(act_dir))
    import train_server as base

    original_discover = base.discover_and_validate

    def discover_and_validate(dataset_dir, requested_count):
        dataset_dir, episode_ids, _ = original_discover(dataset_dir, requested_count)
        lengths = {}
        for episode_id in episode_ids:
            path = labels_dir / f"episode_{episode_id}.npz"
            if not path.exists():
                raise ValueError(f"Missing tempo sidecar: {path}")
            with np.load(path) as saved:
                phase = saved["virtual_phase"]
                next_phase = saved["virtual_next_phase"]
                valid = int(saved["valid_length"])
            if len(phase) != len(next_phase) or len(phase) < 2:
                raise ValueError(f"Invalid virtual phases in {path}")
            if phase[0] != 0 or np.any(np.diff(phase) <= 0) or next_phase[-1] > valid - 1 + 1e-4:
                raise ValueError(f"Out-of-range or non-monotonic virtual phases in {path}")
            lengths[episode_id] = len(phase)
        return dataset_dir, episode_ids, lengths

    class TempoVirtualPhaseDataset(torch.utils.data.Dataset):
        def __init__(self, episode_ids, dataset_dir, camera_names, norm_stats, max_episode_len):
            self.episode_ids = list(episode_ids)
            self.dataset_dir = Path(dataset_dir)
            self.camera_names = list(camera_names)
            self.norm_stats = norm_stats
            self.max_episode_len = max_episode_len
            self.phase = {}
            self.next_phase = {}
            for episode_id in self.episode_ids:
                with np.load(labels_dir / f"episode_{episode_id}.npz") as saved:
                    self.phase[episode_id] = saved["virtual_phase"].astype(np.float32)
                    self.next_phase[episode_id] = saved["virtual_next_phase"].astype(np.float32)

        def __len__(self):
            return len(self.episode_ids)

        def __getitem__(self, index):
            episode_id = self.episode_ids[index]
            phase = self.phase[episode_id]
            next_phase = self.next_phase[episode_id]
            virtual_index = int(np.random.choice(len(phase)))
            current_phase = phase[virtual_index]
            target_phases = next_phase[virtual_index:]
            path = self.dataset_dir / f"episode_{episode_id}.hdf5"
            with h5py.File(path, "r") as root:
                valid = min(int(root.attrs.get("valid_length", root["observations/qpos"].shape[0])),
                            root["observations/qpos"].shape[0])
                qposes = np.asarray(root["observations/qpos"][:valid], dtype=np.float32)
                qpos = interpolate_rows(qposes, np.asarray([current_phase]))[0]
                targets = interpolate_rows(qposes, target_phases)
                image_index = int(np.rint(current_phase).clip(0, valid - 1))
                images = np.stack([root[f"observations/images/{name}"][image_index]
                                   for name in self.camera_names])

            padded = np.zeros((self.max_episode_len, 14), dtype=np.float32)
            padded[:len(targets)] = targets
            is_pad = np.ones(self.max_episode_len, dtype=bool)
            is_pad[:len(targets)] = False
            image = torch.from_numpy(images).permute(0, 3, 1, 2).float() / 255.0
            qpos = (torch.from_numpy(qpos).float() - self.norm_stats["qpos_mean"]) / self.norm_stats["qpos_std"]
            action = (torch.from_numpy(padded).float() - self.norm_stats["qpos_mean"]) / self.norm_stats["qpos_std"]
            return image, np.zeros(1, dtype=np.float32), qpos, action, torch.from_numpy(is_pad)

    def make_loaders(args, dataset_dir, episode_ids, lengths, stats):
        rng = np.random.default_rng(args.seed)
        shuffled = np.asarray(episode_ids, dtype=np.int64)
        rng.shuffle(shuffled)
        val_count = min(max(1, int(round(len(shuffled) * args.val_ratio))), len(shuffled) - 1)
        val_ids, train_ids = shuffled[:val_count].tolist(), shuffled[val_count:].tolist()
        max_len = max(lengths.values())
        train_set = TempoVirtualPhaseDataset(train_ids, dataset_dir, base.CAMERA_NAMES, stats, max_len)
        val_set = TempoVirtualPhaseDataset(val_ids, dataset_dir, base.CAMERA_NAMES, stats, max_len)
        common = dict(batch_size=args.batch_size, num_workers=args.num_workers,
                      pin_memory=True, persistent_workers=args.num_workers > 0)
        if args.num_workers > 0:
            common["prefetch_factor"] = 2
        return (DataLoader(train_set, shuffle=True, **common),
                DataLoader(val_set, shuffle=False, **common), train_ids, val_ids)

    original_json_dump = base.json.dump

    def provenance_json_dump(value, handle, *args, **kwargs):
        if isinstance(value, dict) and value.get("policy_class") == "ACT":
            value = dict(value)
            value["dataset_target"] = "DTW-tempo virtual-phase next follower qpos"
            value["tempo_labels_dir"] = str(labels_dir)
            value["tempo_label_manifest"] = label_manifest
        return original_json_dump(value, handle, *args, **kwargs)

    base.discover_and_validate = discover_and_validate
    base.make_loaders = make_loaders
    base.json.dump = provenance_json_dump

    # train_server writes ~1.7 GB of last-policy + optimizer state every epoch.
    # On the shared Lustre volume that dominates runtime. Keep immediate best
    # saves and numbered 250-epoch snapshots, but checkpoint resumable state
    # every 25 epochs and on the final epoch.
    original_atomic_torch_save = base.atomic_torch_save
    num_epochs = int(remaining[remaining.index("--num_epochs") + 1]) if "--num_epochs" in remaining else 3000
    start_epoch = 0
    if "--resume" in remaining:
        resume_path = Path(remaining[remaining.index("--resume") + 1]).expanduser()
        if resume_path.exists():
            resume_header = torch.load(resume_path, map_location="cpu", weights_only=False)
            start_epoch = int(resume_header["epoch"]) + 1
            del resume_header
    save_cursor = {"epoch": start_epoch - 1}

    def throttled_atomic_torch_save(value, path):
        name = Path(path).name
        if name == "policy_last.ckpt":
            save_cursor["epoch"] += 1
            epoch = save_cursor["epoch"]
            if (epoch + 1) % 25 != 0 and epoch + 1 != num_epochs:
                return
        elif name == "training_state_last.pt":
            epoch = int(value["epoch"])
            if (epoch + 1) % 25 != 0 and epoch + 1 != num_epochs:
                return
        return original_atomic_torch_save(value, path)

    base.atomic_torch_save = throttled_atomic_torch_save
    base.main()


if __name__ == "__main__":
    main()
