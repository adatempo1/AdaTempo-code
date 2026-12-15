#!/usr/bin/env python3
"""Generate Robomimic-style DTW tempo labels for real ALOHA folding data.

This is the folding adapter of generate_dtw_labels.py from
robomimic_style_insertion_dtw_label_code_20260824.tar.gz. It preserves the
DTW/percentile/consensus/MAD-confidence and speed mapping, but stores compact
sidecars instead of duplicating the three-camera HDF5 dataset.
"""

from __future__ import annotations

import argparse
from adatempo.tempo import add_protocol_arg, consensus_for_run, interpolate_profile, plan
import hashlib
import json
import math
from pathlib import Path

import h5py
import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.spatial.distance import cdist
from scipy.stats import rankdata, spearmanr


def sha256_file(path: Path, block: int = 1024 * 1024) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while data := handle.read(block):
            digest.update(data)
    return digest.hexdigest()


def interpolate(values: np.ndarray, phase: float) -> float:
    phase = float(np.clip(phase, 0.0, len(values) - 1.0))
    lo = int(math.floor(phase))
    hi = min(lo + 1, len(values) - 1)
    return float((1.0 - (phase - lo)) * values[lo] + (phase - lo) * values[hi])


def reduce_lookahead(values: np.ndarray, phase: float, frames: int, temperature: float) -> float:
    samples = np.asarray([interpolate(values, phase + i) for i in range(frames)])
    if temperature <= 0:
        return float(samples.min())
    minimum = float(samples.min())
    return float(minimum - temperature * np.log(np.mean(np.exp(-(samples - minimum) / temperature))))


def normalized_arc(values: np.ndarray) -> np.ndarray:
    arc = np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(values, axis=0), axis=1))]
    if not np.isfinite(arc[-1]) or arc[-1] <= 1e-10:
        return np.linspace(0.0, 1.0, len(values))
    return arc / arc[-1]


def resample_by_progress(values: np.ndarray, progress: np.ndarray, grid: np.ndarray) -> np.ndarray:
    unique, indices = np.unique(progress, return_index=True)
    selected = values[indices]
    if len(unique) < 2:
        return np.repeat(selected[:1], len(grid), axis=0)
    return np.column_stack([np.interp(grid, unique, selected[:, d]) for d in range(selected.shape[1])])


def dtw_phase_map(features: np.ndarray, progress: np.ndarray,
                  ref_features: np.ndarray, ref_progress: np.ndarray, *, paper=False) -> tuple[np.ndarray, float]:
    local = cdist(features, ref_features, metric="sqeuclidean")
    local += (0.17 if paper else 0.08) * (progress[:, None] - ref_progress[None, :]) ** 2
    rows, cols = local.shape
    accumulated = np.full((rows + 1, cols + 1), np.inf)
    predecessor = np.zeros((rows, cols), dtype=np.uint8)
    accumulated[0, 0] = 0.0
    penalty = float(np.median(local)) * 0.01
    if not paper:
        penalty = max(penalty, 1e-10)
    for row in range(1, rows + 1):
        for col in range(1, cols + 1):
            candidates = (accumulated[row - 1, col - 1],
                          accumulated[row - 1, col] + penalty,
                          accumulated[row, col - 1] + penalty)
            choice = int(np.argmin(candidates))
            predecessor[row - 1, col - 1] = choice
            accumulated[row, col] = local[row - 1, col - 1] + candidates[choice]
    row, col = rows - 1, cols - 1
    matches: list[list[int]] = [[] for _ in range(rows)]
    while True:
        matches[row].append(col)
        if row == 0 and col == 0:
            break
        choice = int(predecessor[row, col])
        if choice == 0:
            row, col = row - 1, col - 1
        elif choice == 1:
            row -= 1
        else:
            col -= 1
    phase = np.zeros(rows)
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
    return phase, float(accumulated[rows, cols] / max(rows + cols, 1))


def phase_tempo_profile(phase: np.ndarray, bins: int, smooth_bins: float, *, paper=False) -> np.ndarray:
    occupancy, _ = np.histogram(phase, bins=np.linspace(0.0, 1.0, bins + 1))
    occupancy = gaussian_filter1d(occupancy.astype(float), sigma=smooth_bins, mode="nearest")
    relative_rate = 1.0 / (occupancy + 1e-8 if paper else np.maximum(occupancy, 1e-3))
    return (rankdata(relative_rate, method="average") - 1.0) / max(bins - 1, 1)


def build_phase(c_target: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    last = len(c_target) - 1
    phase, next_phase = [], []
    current = 0.0
    while True:
        phase.append(current)
        nxt = min(float(last), current + max(1e-3, interpolate(c_target, current)))
        next_phase.append(nxt)
        if nxt >= float(last) - 1e-6:
            break
        current = nxt
    return np.asarray(phase, np.float32), np.asarray(next_phase, np.float32)


def parse_args():
    parser = argparse.ArgumentParser()
    add_protocol_arg(parser)
    parser.add_argument("--source-dir", required=True)
    parser.add_argument("--labels-dir", required=True)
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
    parser.add_argument("--active-arm", choices=("both", "left", "right"), default="both",
                        help="Joint subset used for DTW features; labels still target all 14 joints")
    parser.add_argument("--confidence-mad-scale", type=float, default=0.15)
    parser.add_argument("--normalize-global-gate", action="store_true",
                        help="Scale tempo*confidence by its dataset-wide frame maximum")
    parser.add_argument("--boundary-phase", type=float, default=0.035)
    parser.add_argument("--lookahead", type=int, default=10)
    parser.add_argument("--softmin-temperature", type=float, default=0.10)
    parser.add_argument("--slew-up", type=float, default=0.06)
    parser.add_argument("--slew-down", type=float, default=0.15)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    source_dir = Path(args.source_dir).resolve()
    labels_dir = Path(args.labels_dir).resolve()
    labels_dir.mkdir(parents=True, exist_ok=True)
    episodes = []
    for episode in range(args.episodes):
        path = source_dir / f"episode_{episode}.hdf5"
        with h5py.File(path, "r") as root:
            valid = min(int(root.attrs.get("valid_length", root["observations/qpos"].shape[0])),
                        root["observations/qpos"].shape[0])
            # Executed follower qpos is the real-robot counterpart of the desired
            # action trajectory used by the simulation insertion labeler.
            trajectory = np.asarray(root["observations/qpos"][:valid], dtype=np.float64)
        if trajectory.ndim != 2 or trajectory.shape[1] != 14:
            raise RuntimeError(f"{path}: expected [T,14] qpos, got {trajectory.shape}")
        smoothed = gaussian_filter1d(trajectory, sigma=args.smooth_sigma, axis=0, mode="nearest")
        episodes.append({"episode": episode, "path": str(path), "trajectory": trajectory,
                         "smoothed": smoothed})

    all_motion = np.concatenate([item["smoothed"] for item in episodes])
    scale = np.maximum(np.quantile(all_motion, 0.95, axis=0) -
                       np.quantile(all_motion, 0.05, axis=0), 1e-4)
    if args.active_arm == "left":
        arm = np.asarray([0, 1, 2, 3, 4, 5])
        gripper = np.asarray([6])
    elif args.active_arm == "right":
        arm = np.asarray([7, 8, 9, 10, 11, 12])
        gripper = np.asarray([13])
    else:
        arm = np.asarray([0, 1, 2, 3, 4, 5, 7, 8, 9, 10, 11, 12])
        gripper = np.asarray([6, 13])
    gripper_center = np.median(all_motion[:, gripper], axis=0)
    for item in episodes:
        motion = item["smoothed"][:, arm] / scale[arm]
        progress = normalized_arc(motion)
        item["progress"] = progress
        item["features"] = np.column_stack([
            motion,
            args.gripper_weight * (item["smoothed"][:, gripper] - gripper_center) / scale[gripper],
            *([0.30 * progress] if args.protocol == "compatible" else []),
        ])

    grid = np.linspace(0.0, 1.0, args.reference_points)
    resampled = np.stack([resample_by_progress(x["features"], x["progress"], grid)
                          for x in episodes])
    medoid_scores = np.asarray([
        np.median(np.sqrt(np.mean((resampled - resampled[i]) ** 2, axis=(1, 2))))
        for i in range(len(episodes))
    ])
    reference_index = int(np.argmin(medoid_scores))
    reference = episodes[reference_index]
    print(f"DTW_REFERENCE episode={reference_index} medoid_score={medoid_scores[reference_index]:.6f}", flush=True)

    profiles, costs = [], []
    bin_centers = (np.arange(args.phase_bins) + 0.5) / args.phase_bins
    for item in episodes:
        phase, cost = dtw_phase_map(item["features"], item["progress"],
                                    reference["features"], reference["progress"],
                                    paper=args.protocol == "paper")
        item["aligned_phase"] = phase
        profiles.append(phase_tempo_profile(phase, args.phase_bins, args.tempo_smooth_bins, paper=args.protocol == "paper"))
        costs.append(cost)
        print(f"DTW_ALIGNED episode={item['episode']} cost={cost:.6f}", flush=True)

    profiles_array = np.stack(profiles)
    consensus, confidence_bins = consensus_for_run(profiles_array, bin_centers, args)
    loo_rhos = []
    for i in range(len(episodes)):
        result = spearmanr(profiles_array[i], np.median(np.delete(profiles_array, i, axis=0), axis=0))
        rho = getattr(result, "statistic", result.correlation)
        if np.isfinite(rho):
            loo_rhos.append(float(rho))

    raw_gate_max = 1.0
    if args.normalize_global_gate:
        raw_gate_max = 0.0
        for item in episodes:
            tempo = interpolate_profile(item["aligned_phase"], bin_centers, consensus, args)
            confidence = interpolate_profile(item["aligned_phase"], bin_centers, confidence_bins, args)
            raw_gate_max = max(raw_gate_max, float(np.max(tempo * confidence)))
        if not np.isfinite(raw_gate_max) or raw_gate_max <= 1e-12:
            raise RuntimeError(f"Cannot normalize degenerate global gate: {raw_gate_max}")

    records, all_speeds = [], []
    for item in episodes:
        tempo = interpolate_profile(item["aligned_phase"], bin_centers, consensus, args)
        confidence = interpolate_profile(item["aligned_phase"], bin_centers, confidence_bins, args)
        raw_gate = tempo * confidence
        gate = np.clip(raw_gate / raw_gate_max, 0.0, 1.0) ** args.gamma
        if args.protocol == "paper":
            prior, lookahead, speed = plan(gate, args)
        else:
            prior = args.c_base + (args.c_free - args.c_base) * gate
            lookahead = np.asarray([reduce_lookahead(prior, i, args.lookahead,
                                                    args.softmin_temperature)
                                    for i in range(len(prior))], np.float32)
            speed = np.empty(len(prior), np.float32)
            speed[0] = args.c_base
            for i in range(1, len(speed)):
                speed[i] = speed[i - 1] + np.clip(lookahead[i] - speed[i - 1],
                                                 -args.slew_down, args.slew_up)
        phase, next_phase = build_phase(speed)
        out = labels_dir / f"episode_{item['episode']}.npz"
        np.savez_compressed(out, episode=np.int32(item["episode"]),
                            valid_length=np.int32(len(speed)),
                            aligned_phase=item["aligned_phase"].astype(np.float32),
                            tempo_label=tempo.astype(np.float32),
                            confidence=confidence.astype(np.float32),
                            tempo_confidence_gate=gate.astype(np.float32),
                            c_target=speed, speed_prior=prior.astype(np.float32),
                            speed_lookahead=lookahead, virtual_phase=phase,
                            virtual_next_phase=next_phase)
        all_speeds.append(speed)
        records.append({"episode": item["episode"], "source_length": len(speed),
                        "generated_length": len(phase), "mean_speed": float(speed.mean())})
        print(f"LABEL episode={item['episode']} source={len(speed)} generated={len(phase)} "
              f"c_mean={speed.mean():.4f} c_min={speed.min():.4f} c_max={speed.max():.4f}", flush=True)

    speeds = np.concatenate(all_speeds)
    manifest = {
        "schema_version": 1,
        "method": "Robomimic-style DTW-consensus virtual-phase ACT sidecars",
        "source_archive": "robomimic_style_insertion_dtw_label_code_20260824.tar.gz",
        "source_dir": str(source_dir),
        "trajectory_source": "observations/qpos (executed follower joints)",
        "episodes": args.episodes,
        "dtw_metadata": {"reference_episode": reference_index,
                         "reference_medoid_score": float(medoid_scores[reference_index]),
                         "mean_dtw_cost": float(np.mean(costs)),
                         "mean_loo_spearman": float(np.mean(loo_rhos)),
                         "raw_gate_normalization_max": float(raw_gate_max),
                         "joint_scale": scale.tolist()},
        "parameters": vars(args) | {"source_dir": str(source_dir), "labels_dir": str(labels_dir)},
        "episode_records": records,
        "c_stats": {"mean": float(speeds.mean()), "p50": float(np.percentile(speeds, 50)),
                    "p95": float(np.percentile(speeds, 95)), "min": float(speeds.min()),
                    "max": float(speeds.max())},
    }
    (labels_dir / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    with (labels_dir / "SHA256SUMS").open("w") as handle:
        for path in sorted(labels_dir.glob("episode_*.npz")):
            handle.write(f"{sha256_file(path)}  {path.name}\n")
    (labels_dir / "LABELS_DONE").write_text("ok\n")
    print("GENERATION_COMPLETE", json.dumps(manifest["c_stats"], sort_keys=True), flush=True)


if __name__ == "__main__":
    main()
