#!/usr/bin/env python3
"""Generate an ACT dataset using Robomimic-style DTW tempo labels.

The source demonstrations and the original ACT/DemoSpeedup datasets are never
modified. Unlike the predictor-based ALOHA pipeline, this labeler has no
learned tempo model. It ports the Robomimic construction: robustly normalised
action-motion features, medoid reference selection, DTW phase alignment,
inverse phase-occupancy ranks, median consensus and MAD confidence.

Only the label source changes for the ablation. The downstream ALOHA speed
mapping, soft-min lookahead, slew limits and virtual-phase resampling remain
identical to the predictor experiments.
"""

from __future__ import annotations

import argparse
from adatempo.tempo import add_protocol_arg, consensus_for_run, interpolate_profile, plan
import hashlib
import json
import math
import os
from pathlib import Path

import h5py
import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.spatial.distance import cdist
from scipy.stats import rankdata, spearmanr


def sha256_file(path: Path, block: int = 1024 * 1024) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while True:
            data = handle.read(block)
            if not data:
                break
            digest.update(data)
    return digest.hexdigest()


def interpolate(values: np.ndarray, phase: float) -> float:
    phase = float(np.clip(phase, 0.0, len(values) - 1.0))
    lower = int(math.floor(phase))
    upper = min(lower + 1, len(values) - 1)
    fraction = np.float32(phase - lower)
    return float((1.0 - fraction) * values[lower] + fraction * values[upper])


def interpolate_rows(values: np.ndarray, phases: np.ndarray) -> np.ndarray:
    phases = np.asarray(phases, dtype=np.float32)
    lower = np.floor(phases).astype(np.int64)
    upper = np.minimum(lower + 1, len(values) - 1)
    frac = (phases - lower).astype(np.float32)[:, None]
    return ((1.0 - frac) * values[lower] + frac * values[upper]).astype(np.float32)


def reduce_lookahead(values: np.ndarray, phase: float, frames: int, temperature: float) -> float:
    samples = np.asarray(
        [interpolate(values, phase + offset) for offset in range(int(frames))],
        dtype=np.float64,
    )
    if temperature <= 0.0:
        return float(np.min(samples))
    minimum = float(np.min(samples))
    shifted = samples - minimum
    return float(minimum - temperature * np.log(np.mean(np.exp(-shifted / temperature))))


def slew(current: float, target: float, up: float, down: float) -> float:
    return float(current + np.clip(target - current, -float(down), float(up)))


def normalized_arc(values: np.ndarray) -> np.ndarray:
    increments = np.linalg.norm(np.diff(values, axis=0), axis=1)
    arc = np.concatenate([[0.0], np.cumsum(increments)])
    if not np.isfinite(arc[-1]) or arc[-1] <= 1e-10:
        return np.linspace(0.0, 1.0, len(values), dtype=np.float64)
    return arc / arc[-1]


def smooth_columns(values: np.ndarray, sigma: float) -> np.ndarray:
    if sigma <= 0:
        return values.astype(np.float64, copy=True)
    return gaussian_filter1d(values.astype(np.float64), sigma=sigma, axis=0, mode="nearest")


def resample_by_progress(values: np.ndarray, progress: np.ndarray, grid: np.ndarray) -> np.ndarray:
    unique, indices = np.unique(progress, return_index=True)
    selected = values[indices]
    if len(unique) < 2:
        return np.repeat(selected[:1], len(grid), axis=0)
    return np.column_stack([np.interp(grid, unique, selected[:, dim]) for dim in range(selected.shape[1])])


def dtw_phase_map(features: np.ndarray, progress: np.ndarray,
                  ref_features: np.ndarray, ref_progress: np.ndarray, *, paper=False) -> tuple[np.ndarray, float]:
    local = cdist(features, ref_features, metric="sqeuclidean")
    local += (0.17 if paper else 0.08) * (progress[:, None] - ref_progress[None, :]) ** 2
    rows, columns = local.shape
    accumulated = np.full((rows + 1, columns + 1), np.inf, dtype=np.float64)
    predecessor = np.zeros((rows, columns), dtype=np.uint8)
    accumulated[0, 0] = 0.0
    penalty = float(np.median(local)) * 0.01
    if not paper:
        penalty = max(penalty, 1e-10)
    for row in range(1, rows + 1):
        for column in range(1, columns + 1):
            candidates = (
                accumulated[row - 1, column - 1],
                accumulated[row - 1, column] + penalty,
                accumulated[row, column - 1] + penalty,
            )
            choice = int(np.argmin(candidates))
            predecessor[row - 1, column - 1] = choice
            accumulated[row, column] = local[row - 1, column - 1] + candidates[choice]
    row, column = rows - 1, columns - 1
    matches: list[list[int]] = [[] for _ in range(rows)]
    while True:
        matches[row].append(column)
        if row == 0 and column == 0:
            break
        choice = int(predecessor[row, column])
        if choice == 0:
            row -= 1
            column -= 1
        elif choice == 1:
            row -= 1
        else:
            column -= 1
    phase = np.zeros(rows, dtype=np.float64)
    last = 0.0
    for idx, ref_indices in enumerate(matches):
        if ref_indices:
            last = float(np.median(ref_progress[ref_indices]))
        phase[idx] = last
    if not paper:
        phase = gaussian_filter1d(phase, sigma=0.8, mode="nearest")
    phase = np.maximum.accumulate(phase)
    span = float(phase[-1] - phase[0])
    phase = np.linspace(0.0, 1.0, rows) if span <= 1e-9 else (phase - phase[0]) / span
    return phase, float(accumulated[rows, columns] / max(rows + columns, 1))


def phase_tempo_profile(phase: np.ndarray, bins: int, smooth_bins: float, *, paper=False) -> np.ndarray:
    edges = np.linspace(0.0, 1.0, bins + 1)
    occupancy, _ = np.histogram(phase, bins=edges)
    occupancy = gaussian_filter1d(occupancy.astype(np.float64), sigma=smooth_bins, mode="nearest")
    relative_rate = 1.0 / (occupancy + 1e-8 if paper else np.maximum(occupancy, 1e-3))
    return (rankdata(relative_rate, method="average") - 1.0) / max(bins - 1, 1)


def build_dtw_labels(source_dir: Path, args) -> tuple[list[dict], dict]:
    episodes = []
    for episode in range(args.episodes):
        src = source_dir / f"episode_{episode}.hdf5"
        with h5py.File(src, "r") as root:
            action = np.asarray(root["/action"], dtype=np.float64)
        if action.ndim != 2 or action.shape[1] != 14:
            raise RuntimeError(f"{src} expected 14D ALOHA action, got {action.shape}")
        episodes.append({"episode": episode, "source": str(src), "action": action,
                         "smoothed": smooth_columns(action, args.smooth_sigma)})
    all_actions = np.concatenate([item["smoothed"] for item in episodes], axis=0)
    scale = np.maximum(np.quantile(all_actions, 0.95, axis=0) - np.quantile(all_actions, 0.05, axis=0), 1e-4)
    arm_indices = np.asarray([0, 1, 2, 3, 4, 5, 7, 8, 9, 10, 11, 12])
    gripper_indices = np.asarray([6, 13])
    gripper_center = np.median(all_actions[:, gripper_indices], axis=0)
    for item in episodes:
        action = item["smoothed"]
        motion = action[:, arm_indices] / scale[arm_indices]
        item["progress"] = normalized_arc(motion)
        item["features"] = np.column_stack([
            motion,
            args.gripper_weight * (action[:, gripper_indices] - gripper_center) / scale[gripper_indices],
            *([0.30 * item["progress"]] if args.protocol == "compatible" else []),
        ])
    grid = np.linspace(0.0, 1.0, args.reference_points)
    resampled = np.stack([resample_by_progress(item["features"], item["progress"], grid) for item in episodes])
    medoid_scores = np.empty(len(episodes), dtype=np.float64)
    for idx in range(len(episodes)):
        distances = np.sqrt(np.mean((resampled - resampled[idx]) ** 2, axis=(1, 2)))
        medoid_scores[idx] = np.median(distances)
    reference_index = int(np.argmin(medoid_scores))
    reference = episodes[reference_index]
    print(f"DTW_REFERENCE episode={reference['episode']} medoid_score={medoid_scores[reference_index]:.6f}", flush=True)
    profiles, costs = [], []
    bin_centers = (np.arange(args.phase_bins, dtype=np.float64) + 0.5) / args.phase_bins
    for item in episodes:
        phase, cost = dtw_phase_map(item["features"], item["progress"], reference["features"], reference["progress"],
                                    paper=args.protocol == "paper")
        item["aligned_phase"] = phase
        item["profile"] = phase_tempo_profile(phase, args.phase_bins, args.tempo_smooth_bins, paper=args.protocol == "paper")
        profiles.append(item["profile"])
        costs.append(cost)
        print(f"DTW_ALIGNED episode={item['episode']} cost={cost:.6f}", flush=True)
    profiles_array = np.stack(profiles)
    consensus, confidence_bins = consensus_for_run(profiles_array, bin_centers, args)
    loo_rhos = []
    for idx in range(len(episodes)):
        result = spearmanr(profiles_array[idx], np.median(np.delete(profiles_array, idx, axis=0), axis=0))
        rho = getattr(result, "statistic", result.correlation)
        if np.isfinite(rho):
            loo_rhos.append(float(rho))
    for item in episodes:
        item["tempo_label"] = interpolate_profile(item["aligned_phase"], bin_centers, consensus, args)
        item["confidence"] = interpolate_profile(item["aligned_phase"], bin_centers, confidence_bins, args)
    return episodes, {
        "reference_episode": int(reference["episode"]),
        "reference_medoid_score": float(medoid_scores[reference_index]),
        "mean_dtw_cost": float(np.mean(costs)),
        "mean_loo_spearman": float(np.mean(loo_rhos)) if loo_rhos else None,
        "joint_scale": scale.tolist(),
    }


def build_phase(c_target: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    last = len(c_target) - 1
    phase = []
    next_phase = []
    current = 0.0
    while True:
        phase.append(current)
        c = max(1e-3, interpolate(c_target, current))
        nxt = min(float(last), current + c)
        next_phase.append(nxt)
        if nxt >= float(last) - 1e-6:
            break
        current = nxt
    return np.asarray(phase, dtype=np.float32), np.asarray(next_phase, dtype=np.float32)


def compression_kwargs() -> dict:
    # The qz102 h5py build ships LZF.  Do not probe by opening /dev/null: that
    # pattern can segfault in some HDF5 builds.  If a different host lacks the
    # filter, the HDF5 write raises a normal, actionable error.
    return {"compression": "lzf"}


def main() -> None:
    parser = argparse.ArgumentParser()
    add_protocol_arg(parser)
    parser.add_argument("--source-dir", required=True)
    parser.add_argument("--labels-dir", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--episodes", type=int, default=50)
    parser.add_argument("--c-base", type=float, default=1.7)
    parser.add_argument("--c-free", type=float, default=3.5)
    parser.add_argument("--gamma", type=float, default=1.0)
    parser.add_argument("--phase-bins", type=int, default=160)
    parser.add_argument("--reference-points", type=int, default=160)
    parser.add_argument("--smooth-sigma", type=float, default=1.25)
    parser.add_argument("--tempo-smooth-bins", type=float, default=3.0)
    parser.add_argument("--consensus-mode", choices=("paper", "legacy"), default="paper")
    parser.add_argument("--gripper-weight", type=float, default=1.20)
    parser.add_argument("--confidence-mad-scale", type=float, default=0.15)
    parser.add_argument("--boundary-phase", type=float, default=0.035)
    parser.add_argument("--lookahead", type=int, default=10)
    parser.add_argument("--softmin-temperature", type=float, default=0.10)
    parser.add_argument("--slew-up", type=float, default=0.06)
    parser.add_argument("--slew-down", type=float, default=0.15)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    source_dir = Path(args.source_dir).expanduser().resolve()
    labels_dir = Path(args.labels_dir).expanduser().resolve()
    output_dir = Path(args.output_dir).expanduser().resolve()
    labels_dir.mkdir(parents=True, exist_ok=True)
    output_dir.mkdir(parents=True, exist_ok=True)
    mode_file = output_dir / ".consensus-mode"
    mode_key = args.consensus_mode if args.protocol == "compatible" else f"paper:{args.consensus_mode}"
    if args.resume:
        previous_mode = mode_key
        if mode_file.exists():
            previous_mode = mode_file.read_text().strip()
        elif any(labels_dir.glob("episode_*.npz")) or any(output_dir.glob("episode_*.hdf5")):
            previous_mode = "legacy"  # Outputs created before modes were introduced.
        if previous_mode != mode_key:
            parser.error(f"cannot resume {previous_mode} outputs with {args.consensus_mode} consensus; "
                         "choose the matching mode or use new output directories")
    mode_file.write_text(mode_key + "\n")
    dtw_episodes, dtw_meta = build_dtw_labels(source_dir, args)
    print(f"Robomimic-style DTW labeler episodes={args.episodes}", flush=True)

    records = []
    for item in dtw_episodes:
        episode = int(item["episode"])
        src = Path(item["source"])
        label_path = labels_dir / f"episode_{episode}.npz"
        if args.resume and label_path.exists():
            z = np.load(label_path, allow_pickle=False)
            c = np.asarray(z["c_target"], dtype=np.float32)
            phase, next_phase = build_phase(c)
            records.append({"episode": episode, "source": str(src), "label": str(label_path), "source_length": len(c), "generated_length": len(phase), "phase": phase, "next_phase": next_phase})
            print(f"label episode={episode} resume generated_length={len(phase)}", flush=True)
            continue
        action = np.asarray(item["action"], dtype=np.float32)
        tempo_label = np.asarray(item["tempo_label"], dtype=np.float32)
        confidence = np.asarray(item["confidence"], dtype=np.float32)
        gate = np.clip(tempo_label * confidence, 0.0, 1.0) ** float(args.gamma)
        if args.protocol == "paper":
            speed_prior, speed_lookahead, c_target = plan(gate, args)
        else:
            speed_prior = float(args.c_base) + (float(args.c_free) - float(args.c_base)) * gate
            speed_lookahead = np.asarray([
                reduce_lookahead(speed_prior, i, args.lookahead, args.softmin_temperature)
                for i in range(len(action))
            ], dtype=np.float32)
            c_target = np.empty(len(action), dtype=np.float32)
            c_target[0] = float(args.c_base)
            for i in range(1, len(action)):
                c_target[i] = slew(c_target[i - 1], speed_lookahead[i], args.slew_up, args.slew_down)
        np.savez_compressed(
            label_path,
            episode=np.int32(episode),
            aligned_phase=np.asarray(item["aligned_phase"], dtype=np.float32),
            tempo_label=tempo_label,
            confidence=confidence,
            c_target=c_target,
            speed_prior=speed_prior,
            speed_lookahead=speed_lookahead,
        )
        phase, next_phase = build_phase(c_target)
        records.append({"episode": episode, "source": str(src), "label": str(label_path), "source_length": len(action), "generated_length": len(phase), "phase": phase, "next_phase": next_phase})
        print(f"label episode={episode} length={len(action)} generated_length={len(phase)} c_mean={c_target.mean():.4f} c_min={c_target.min():.4f} c_max={c_target.max():.4f}", flush=True)

    max_len = max(int(r["generated_length"]) for r in records)
    comp = compression_kwargs()
    print(f"writing generated HDF5 episodes max_len={max_len} compression={comp}", flush=True)
    for record in records:
        episode = int(record["episode"])
        out = output_dir / f"episode_{episode}.hdf5"
        if args.resume and out.exists():
            print(f"dataset episode={episode} resume", flush=True)
            continue
        src = Path(record["source"])
        phase = record["phase"]
        next_phase = record["next_phase"]
        label = np.load(record["label"], allow_pickle=False)
        c_target = np.asarray(label["c_target"], dtype=np.float32)
        with h5py.File(src, "r") as root:
            source_qpos = np.asarray(root["/observations/qpos"], dtype=np.float32)
            source_qvel = np.asarray(root["/observations/qvel"], dtype=np.float32)
            source_action = np.asarray(root["/action"], dtype=np.float32)
            source_images = np.asarray(root["/observations/images/top"], dtype=np.uint8)
        qpos = interpolate_rows(source_qpos, phase)
        qvel = interpolate_rows(source_qvel, phase)
        action = interpolate_rows(source_action, next_phase)
        image_indices = np.rint(phase).astype(np.int64).clip(0, len(source_images) - 1)
        images = source_images[image_indices]
        n = len(phase)
        def pad_rows(arr, fill_last=True):
            out_arr = np.empty((max_len,) + arr.shape[1:], dtype=arr.dtype)
            out_arr[:n] = arr
            out_arr[n:] = arr[-1] if fill_last else 0
            return out_arr
        qpos = pad_rows(qpos)
        qvel = pad_rows(qvel)
        action = pad_rows(action)
        images = pad_rows(images)
        c_pad = np.empty(max_len, dtype=np.float32)
        c_pad[:n] = np.asarray([interpolate(c_target, float(p)) for p in phase], dtype=np.float32)
        c_pad[n:] = c_pad[n - 1]
        phase_pad = np.empty(max_len, dtype=np.float32)
        phase_pad[:n] = phase
        phase_pad[n:] = phase[-1]
        next_pad = np.empty(max_len, dtype=np.float32)
        next_pad[:n] = next_phase
        next_pad[n:] = next_phase[-1]
        tmp = out.with_suffix(".hdf5.partial")
        if tmp.exists():
            tmp.unlink()
        with h5py.File(tmp, "w") as root:
            root.attrs["sim"] = True
            root.attrs["adatempo_generated"] = True
            root.attrs["adatempo_label_schema"] = "robomimic_dtw_consensus_alohajoint_virtual_phase_v1"
            root.attrs["source_episode"] = episode
            root.attrs["source_length"] = int(len(source_action))
            root.attrs["valid_length"] = int(n)
            root.attrs["c_base"] = float(args.c_base)
            root.attrs["c_free"] = float(args.c_free)
            root.attrs["lookahead"] = int(args.lookahead)
            root.attrs["slew_up"] = float(args.slew_up)
            root.attrs["slew_down"] = float(args.slew_down)
            root.create_dataset("action", data=action, **comp)
            root.create_dataset("adatempo_c", data=c_pad, **comp)
            root.create_dataset("source_phase", data=phase_pad, **comp)
            root.create_dataset("source_next_phase", data=next_pad, **comp)
            obs = root.create_group("observations")
            obs.create_dataset("qpos", data=qpos, **comp)
            obs.create_dataset("qvel", data=qvel, **comp)
            imgs = obs.create_group("images")
            imgs.create_dataset("top", data=images, chunks=(min(max_len, 8), images.shape[1], images.shape[2], images.shape[3]), **comp)
        os.replace(tmp, out)
        print(f"dataset episode={episode} valid_length={n}/{max_len} file={out}", flush=True)

    manifest = {
        "schema_version": 1,
        "method": "Robomimic-style DTW-consensus virtual-phase ACT dataset",
        "ablation": "tempo predictor replaced; downstream mapping/lookahead/slew matched",
        "source_dir": str(source_dir),
        "tempo_checkpoints": [],
        "dtw_metadata": dtw_meta,
        "episodes": args.episodes,
        "max_length": max_len,
        "parameters": {k: getattr(args, k) for k in (
            "c_base", "c_free", "gamma", "phase_bins", "reference_points",
            "smooth_sigma", "tempo_smooth_bins", "gripper_weight", "consensus_mode", "protocol",
            "confidence_mad_scale", "boundary_phase", "lookahead",
            "softmin_temperature", "slew_up", "slew_down")},
        "episode_records": [{"episode": int(r["episode"]), "source_length": int(r["source_length"]), "generated_length": int(r["generated_length"])} for r in records],
    }
    (output_dir / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    with (output_dir / "SHA256SUMS").open("w") as sums:
        for path in sorted(output_dir.glob("episode_*.hdf5")):
            sums.write(f"{sha256_file(path)}  {path.name}\n")
        for path in sorted(labels_dir.glob("episode_*.npz")):
            sums.write(f"{sha256_file(path)}  labels/{path.name}\n")
    stats = []
    for r in records:
        z = np.load(r["label"], allow_pickle=False)
        stats.append(z["c_target"])
    all_c = np.concatenate(stats)
    manifest["c_stats"] = {"mean": float(all_c.mean()), "p50": float(np.percentile(all_c, 50)), "p95": float(np.percentile(all_c, 95)), "min": float(all_c.min()), "max": float(all_c.max())}
    (output_dir / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print("GENERATION_COMPLETE", json.dumps(manifest["c_stats"], sort_keys=True), flush=True)


if __name__ == "__main__":
    main()
