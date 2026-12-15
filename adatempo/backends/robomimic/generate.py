#!/usr/bin/env python3
"""Build phase-aligned AdaTempo labels and a retimed Robomimic HDF5.

The source data stores 7D absolute end-effector actions as
``[position, axis_angle, gripper]``.  Retiming is performed in that native
representation: translation is interpolated linearly and rotation with SLERP.
The official Diffusion Policy dataset loader remains responsible for converting
axis-angle actions to its 10D rotation-6D training representation.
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
from scipy.spatial.transform import Rotation, Slerp
from scipy.stats import rankdata, spearmanr


OBS_SHAPES = {
    "agentview_image": (84, 84, 3),
    "robot0_eye_in_hand_image": (84, 84, 3),
    "robot0_eef_pos": (3,),
    "robot0_eef_quat": (4,),
    "robot0_gripper_qpos": (2,),
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    add_protocol_arg(parser)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--labels-dir", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--phase-bins", type=int, default=160)
    parser.add_argument("--reference-points", type=int, default=160)
    parser.add_argument("--smooth-sigma", type=float, default=1.25)
    parser.add_argument("--tempo-smooth-bins", type=float, default=3.0)
    parser.add_argument("--consensus-mode", choices=("paper", "legacy"), default="paper")
    parser.add_argument("--confirm-absolute-actions", action="store_true",
                        help="Confirm that actions are absolute when actions_abs is missing")
    parser.add_argument("--rotation-weight", type=float, default=0.35)
    parser.add_argument("--gripper-weight", type=float, default=1.20)
    parser.add_argument("--confidence-mad-scale", type=float, default=0.15)
    parser.add_argument("--boundary-phase", type=float, default=0.035)
    parser.add_argument("--c-base", type=float, default=1.0)
    parser.add_argument("--c-free", type=float, default=2.5)
    parser.add_argument("--gamma", type=float, default=1.0)
    parser.add_argument("--lookahead", type=int, default=8)
    parser.add_argument("--slew-up", type=float, default=0.08)
    parser.add_argument("--slew-down", type=float, default=0.20)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--reached-pose-labels",
        action="store_true",
        help=(
            "Use the observed reached end-effector pose at each retimed target "
            "phase instead of interpolating commanded actions.  The pose is "
            "converted from world to the Panda base frame, matching the "
            "reached-pose supervision used by AdaTempo/SAIL."
        ),
    )
    parser.add_argument(
        "--base-pos",
        type=float,
        nargs=3,
        default=(-0.5, -0.1, 0.912),
        metavar=("X", "Y", "Z"),
        help="Fixed Panda base position in world coordinates (Can source metadata).",
    )
    parser.add_argument(
        "--base-quat-wxyz",
        type=float,
        nargs=4,
        default=(1.0, 0.0, 0.0, 0.0),
        metavar=("W", "X", "Y", "Z"),
        help="Fixed Panda base orientation in world coordinates, wxyz.",
    )
    parser.add_argument(
        "--eef-to-controller-rotvec",
        type=float,
        nargs=3,
        default=(-0.15475754, -0.08371098, 1.48884248),
        metavar=("RX", "RY", "RZ"),
        help=(
            "Static rotation mapping the Robomimic xyzw eef-body observation "
            "to the legacy OSC absolute-target orientation.  This is the "
            "Panda hand/tool-frame transform for the pinned robosuite stack."
        ),
    )
    args = parser.parse_args()
    if args.protocol == "paper":
        args.lookahead, args.slew_up, args.slew_down = 10, 0.06, 0.15
        args.softmin_temperature = 0.10
    return args


def sha256_file(path: Path, block_size: int = 8 * 1024 * 1024) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while True:
            block = handle.read(block_size)
            if not block:
                break
            digest.update(block)
    return digest.hexdigest()


def demo_index(name: str) -> int:
    return int(name.rsplit("_", 1)[-1])


def rotation_6d(rotvec: np.ndarray) -> np.ndarray:
    matrices = Rotation.from_rotvec(rotvec).as_matrix()
    return matrices[..., :, :2].reshape(len(rotvec), 6)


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
    if span <= 1e-9:
        phase = np.linspace(0.0, 1.0, rows)
    else:
        phase = (phase - phase[0]) / span
    return phase, float(accumulated[rows, columns] / max(rows + columns, 1))


def phase_tempo_profile(phase: np.ndarray, bins: int, smooth_bins: float, *, paper=False) -> np.ndarray:
    edges = np.linspace(0.0, 1.0, bins + 1)
    occupancy, _ = np.histogram(phase, bins=edges)
    occupancy = gaussian_filter1d(occupancy.astype(np.float64), sigma=smooth_bins, mode="nearest")
    relative_rate = 1.0 / (occupancy + 1e-8 if paper else np.maximum(occupancy, 1e-3))
    return (rankdata(relative_rate, method="average") - 1.0) / max(bins - 1, 1)


def interp_scalar(values: np.ndarray, phase: float) -> float:
    phase = float(np.clip(phase, 0.0, len(values) - 1.0))
    lo = int(math.floor(phase))
    hi = min(lo + 1, len(values) - 1)
    frac = phase - lo
    return float((1.0 - frac) * values[lo] + frac * values[hi])


def build_virtual_phase(c_target: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    # Phase denotes an observation boundary.  An episode with N actions has
    # boundaries [0, N], and action_abs[t] is the target reached from boundary
    # t to t+1.  Using N-1 as the terminal boundary both dropped the final
    # sample and shifted every target one frame into the future.
    terminal = float(len(c_target))
    phases: list[float] = []
    next_phases: list[float] = []
    current = 0.0
    while True:
        phases.append(current)
        next_phase = min(terminal, current + max(1e-3, interp_scalar(c_target, current)))
        next_phases.append(next_phase)
        if next_phase >= terminal - 1e-7:
            break
        current = next_phase
    return np.asarray(phases, dtype=np.float64), np.asarray(next_phases, dtype=np.float64)


def action_target_phases(phases: np.ndarray, next_phases: np.ndarray, *, paper=False) -> np.ndarray:
    """Map observation boundaries to source absolute-action sample indices."""
    return np.maximum(0.0 if paper else phases, next_phases - 1.0)


def interp_rows_linear(values: np.ndarray, phases: np.ndarray) -> np.ndarray:
    phases = np.clip(np.asarray(phases, dtype=np.float64), 0.0, len(values) - 1.0)
    lo = np.floor(phases).astype(np.int64)
    hi = np.minimum(lo + 1, len(values) - 1)
    frac = phases - lo
    shape = (len(phases),) + (1,) * (values.ndim - 1)
    return ((1.0 - frac.reshape(shape)) * values[lo] + frac.reshape(shape) * values[hi]).astype(values.dtype)


def interp_absolute_actions(actions: np.ndarray, phases: np.ndarray) -> np.ndarray:
    phases = np.clip(np.asarray(phases, dtype=np.float64), 0.0, len(actions) - 1.0)
    result = np.empty((len(phases), 7), dtype=np.float64)
    result[:, :3] = interp_rows_linear(actions[:, :3], phases)
    key_times = np.arange(len(actions), dtype=np.float64)
    rotations = Rotation.from_rotvec(actions[:, 3:6])
    result[:, 3:6] = Slerp(key_times, rotations)(phases).as_rotvec()
    result[:, 6:] = interp_rows_linear(actions[:, 6:], phases)
    return result.astype(actions.dtype)


def reached_pose_actions(
    src_demo: h5py.Group,
    phases: np.ndarray,
    fallback_actions: np.ndarray,
    base_pos: np.ndarray,
    base_quat_wxyz: np.ndarray,
    eef_to_controller_rotvec: np.ndarray,
) -> np.ndarray:
    """Build reached-pose targets in the robot base frame.

    The source Robosuite observations expose the *reached* EEF pose in the
    world frame.  AdaTempo/SAIL supervises that pose rather than the
    commanded OSC target.  We interpolate only in the native SE(3) pose
    representation, then transform world -> Panda base; no rotation-6D
    interpolation is performed here.

    Important compatibility detail: Robomimic's v1.x HDF5 proprioception
    stores ``robot0_eef_quat`` in xyzw order (the same order returned by the
    legacy robosuite observation wrapper), despite the argument name used for
    the base quaternion below.  Treating these observations as wxyz silently
    turns the downward Panda tool orientation into a near-identity rotation;
    that was the reason the first reached-pose retrain produced 0/8.  We keep
    the base quaternion argument explicitly wxyz and convert it separately.
    """
    if "next_obs" not in src_demo:
        raise RuntimeError("reached-pose labels require next_obs in every demo")
    next_obs = src_demo["next_obs"]
    required = ("robot0_eef_pos", "robot0_eef_quat")
    if any(key not in next_obs for key in required):
        raise RuntimeError(
            "reached-pose labels require next_obs/robot0_eef_pos and "
            "next_obs/robot0_eef_quat"
        )
    world_pos = np.asarray(next_obs["robot0_eef_pos"][:], dtype=np.float64)
    # HDF5 robot0_eef_quat is xyzw for this Robomimic/robosuite 1.2 dataset.
    world_quat_xyzw = np.asarray(next_obs["robot0_eef_quat"][:], dtype=np.float64)
    if world_pos.ndim != 2 or world_pos.shape[1] != 3:
        raise RuntimeError(f"unexpected eef position shape {world_pos.shape}")
    if world_quat_xyzw.ndim != 2 or world_quat_xyzw.shape[1] != 4:
        raise RuntimeError(f"unexpected eef quaternion shape {world_quat_xyzw.shape}")
    n = min(len(world_pos), len(world_quat_xyzw))
    if n < 1:
        return fallback_actions.copy()
    world_pos = world_pos[:n]
    world_quat_xyzw = world_quat_xyzw[:n]
    key_times = np.arange(n, dtype=np.float64)
    query = np.clip(np.asarray(phases, dtype=np.float64), 0.0, n - 1.0)
    pos_world = interp_rows_linear(world_pos, query)
    world_rot = Rotation.from_quat(world_quat_xyzw)
    if n == 1:
        rot_world = Rotation.from_quat(np.repeat(world_quat_xyzw, len(query), axis=0))
    else:
        rot_world = Slerp(key_times, world_rot)(query)
    # The low-dimensional eef quaternion is the Panda eef *body* pose.  The
    # OSC absolute-action target is expressed at the hand/tool reference
    # frame, which differs by a fixed transform.  Preserve that transform
    # before converting world -> base; omitting it makes every reached target
    # look like a near-identity orientation and destroys grasping.
    tool_rot = Rotation.from_rotvec(np.asarray(eef_to_controller_rotvec, dtype=np.float64))
    # Body -> grip-site is a local, right-multiplied rigid transform.
    controller_world_rot = rot_world * tool_rot
    base_rot = Rotation.from_quat(
        np.asarray(base_quat_wxyz, dtype=np.float64)[[1, 2, 3, 0]][None, :]
    )[0]
    base_matrix = base_rot.as_matrix()
    pos_base = (pos_world - np.asarray(base_pos, dtype=np.float64)[None, :]) @ base_matrix
    rot_base = Rotation.from_matrix(
        np.einsum("ij,njk->nik", base_matrix.T, controller_world_rot.as_matrix())
    ).as_rotvec()
    result = np.empty((len(query), 7), dtype=np.float64)
    result[:, :3] = pos_base
    result[:, 3:6] = rot_base
    # Keep the discrete gripper command aligned with the target phase.
    result[:, 6] = interp_rows_linear(fallback_actions[:, 6:7], query)[:, 0]
    return result.astype(fallback_actions.dtype)


def nearest_indices(phases: np.ndarray, length: int) -> np.ndarray:
    return np.rint(phases).astype(np.int64).clip(0, length - 1)


def copy_attrs(source, target) -> None:
    for key, value in source.attrs.items():
        target.attrs[key] = value


def create_dataset(group: h5py.Group, name: str, values: np.ndarray) -> None:
    kwargs = {"compression": "lzf"}
    if values.ndim >= 3:
        kwargs["chunks"] = (1,) + values.shape[1:]
    group.create_dataset(name, data=values, **kwargs)


def copy_selected_group(source: h5py.Group, target: h5py.Group, indices: np.ndarray) -> None:
    copy_attrs(source, target)
    for name, item in source.items():
        if isinstance(item, h5py.Group):
            copy_selected_group(item, target.create_group(name), indices)
        else:
            values = item[:]
            if len(values) == 0:
                create_dataset(target, name, values)
            else:
                create_dataset(target, name, values[indices])


def copy_interpolated_group(source, target, times, terminal=None):
    """Paper time convention: obs[t] is state t, next_obs[t] is state t+1."""
    copy_attrs(source, target)
    for name, item in source.items():
        tail = terminal.get(name) if terminal is not None else None
        if isinstance(item, h5py.Group):
            copy_interpolated_group(item, target.create_group(name), times, tail)
            continue
        values = item[:]
        if len(values) and tail is not None and times[-1] > len(values) - 1:
            values = np.concatenate((values, tail[-1:]), axis=0)
        if not len(values):
            create_dataset(target, name, values)
            continue
        if values.ndim == 2 and name.endswith("_quat") and values.shape[1] == 4 and len(values) >= 2:
            samples = Slerp(np.arange(len(values)), Rotation.from_quat(values))(
                np.clip(times, 0, len(values)-1)).as_quat()
        elif values.ndim == 2 and values.dtype.kind == "f":
            samples = interp_rows_linear(values, times)
        else:
            samples = values[nearest_indices(times, len(values))]
        create_dataset(target, name, samples.astype(values.dtype))


def main() -> None:
    args = parse_args()
    source = args.source.expanduser().resolve()
    output = args.output.expanduser().resolve()
    labels_dir = args.labels_dir.expanduser().resolve()
    manifest_path = args.manifest.expanduser().resolve()
    labels_dir.mkdir(parents=True, exist_ok=True)
    output.parent.mkdir(parents=True, exist_ok=True)
    manifest_path.parent.mkdir(parents=True, exist_ok=True)

    # Mandatory identity gate: c=1 must reproduce every original action index.
    identity_phase, identity_next = build_virtual_phase(np.ones(32, dtype=np.float64))
    if (not np.array_equal(identity_phase, np.arange(32, dtype=np.float64))
            or not np.array_equal(action_target_phases(identity_phase, identity_next),
                                  np.arange(32, dtype=np.float64))):
        raise RuntimeError("c=1 retiming identity gate failed")

    if output.exists():
        raise FileExistsError(f"Refusing to overwrite existing output: {output}")

    source_sha = sha256_file(source)
    episodes: list[dict] = []
    with h5py.File(source, "r") as root:
        data = root.get("data")
        if not isinstance(data, h5py.Group) or len(data) < 2:
            raise ValueError("expected a Robomimic data group with at least two demonstrations")
        if any(not name.startswith("demo_") or not name[5:].isdigit() for name in data):
            raise ValueError("expected demo_<number> groups under data")
        names = sorted(data.keys(), key=demo_index)
        if names != [f"demo_{i}" for i in range(len(names))]:
            raise ValueError("the DP loader requires consecutive demo_0, demo_1, ... groups")
        for name in names:
            demo = data[name]
            action_key = "actions_abs" if "actions_abs" in demo else "actions"
            if action_key == "actions" and not args.confirm_absolute_actions:
                raise ValueError(f"{name} lacks actions_abs; use --confirm-absolute-actions only after "
                                 "verifying that actions are absolute Cartesian targets")
            raw = demo.get(action_key)
            if (not isinstance(raw, h5py.Dataset) or raw.ndim != 2 or raw.shape[1] != 7
                    or not np.issubdtype(raw.dtype, np.floating)):
                raise ValueError(f"{name}/{action_key} must be a floating-point (T, 7) array")
            action = np.asarray(raw[:], dtype=np.float64)
            n = len(action)
            if n < 2 or not np.isfinite(action).all():
                raise ValueError(f"{name} needs at least two finite 7D absolute actions")
            for key in ("actions", "states", "rewards", "dones"):
                arr = demo.get(key)
                if not isinstance(arr, h5py.Dataset) or not arr.ndim or len(arr) != n:
                    raise ValueError(f"{name}/{key} must have {n} frames")
            for group in ("obs", "next_obs"):
                if not isinstance(demo.get(group), h5py.Group):
                    raise ValueError(f"{name}/{group} is required")
            for key, shape in OBS_SHAPES.items():
                arr = demo.get(f"obs/{key}")
                if not isinstance(arr, h5py.Dataset) or arr.shape != (n, *shape):
                    raise ValueError(f"{name}/obs/{key} must have shape {(n, *shape)}")
                if key.endswith("_image") and arr.dtype != np.uint8:
                    raise ValueError(f"{name}/obs/{key} must contain uint8 RGB images")
                if not key.endswith("_image") and not np.isfinite(arr[:]).all():
                    raise ValueError(f"{name}/obs/{key} must contain finite values")
            pos = smooth_columns(action[:, :3], args.smooth_sigma)
            rot6 = smooth_columns(rotation_6d(action[:, 3:6]), args.smooth_sigma)
            grip = smooth_columns(action[:, 6:7], args.smooth_sigma)
            episodes.append({"name": name, "action": action, "pos": pos, "rot6": rot6, "grip": grip})

    all_pos = np.concatenate([item["pos"] for item in episodes], axis=0)
    pos_scale = np.maximum(np.quantile(all_pos, 0.95, axis=0) - np.quantile(all_pos, 0.05, axis=0), 1e-4)
    all_rot = np.concatenate([item["rot6"] for item in episodes], axis=0)
    rot_scale = np.maximum(np.quantile(all_rot, 0.95, axis=0) - np.quantile(all_rot, 0.05, axis=0), 1e-3)
    all_grip = np.concatenate([item["grip"] for item in episodes], axis=0)
    grip_scale = max(float(np.quantile(all_grip, 0.95) - np.quantile(all_grip, 0.05)), 1e-3)
    grip_center = float(np.median(all_grip))

    for item in episodes:
        motion = np.column_stack([item["pos"] / pos_scale, args.rotation_weight * item["rot6"] / rot_scale])
        item["progress"] = normalized_arc(motion)
        item["features"] = np.column_stack([
            motion,
            args.gripper_weight * (item["grip"] - grip_center) / grip_scale,
            *([0.30 * item["progress"]] if args.protocol == "compatible" else []),
        ])

    grid = np.linspace(0.0, 1.0, args.reference_points)
    resampled = np.stack([
        resample_by_progress(item["features"], item["progress"], grid) for item in episodes
    ])
    medoid_scores = np.empty(len(episodes), dtype=np.float64)
    for idx in range(len(episodes)):
        distances = np.sqrt(np.mean((resampled - resampled[idx]) ** 2, axis=(1, 2)))
        medoid_scores[idx] = np.median(distances)
    reference_index = int(np.argmin(medoid_scores))
    reference = episodes[reference_index]
    print(f"reference={reference['name']} medoid_score={medoid_scores[reference_index]:.6f}", flush=True)

    aligned_profiles = []
    dtw_costs = []
    bin_centers = (np.arange(args.phase_bins, dtype=np.float64) + 0.5) / args.phase_bins
    for idx, item in enumerate(episodes):
        phase, cost = dtw_phase_map(item["features"], item["progress"], reference["features"], reference["progress"],
                                    paper=args.protocol == "paper")
        profile = phase_tempo_profile(phase, args.phase_bins, args.tempo_smooth_bins, paper=args.protocol == "paper")
        item["phase"] = phase
        item["profile"] = profile
        aligned_profiles.append(profile)
        dtw_costs.append(cost)
        if idx % 20 == 0 or idx + 1 == len(episodes):
            print(f"aligned={idx + 1}/{len(episodes)} name={item['name']} cost={cost:.6f}", flush=True)

    profiles = np.stack(aligned_profiles)
    consensus, confidence_bins = consensus_for_run(profiles, bin_centers, args)

    loo_rhos = []
    for idx in range(len(episodes)):
        loo = np.median(np.delete(profiles, idx, axis=0), axis=0)
        correlation_result = spearmanr(profiles[idx], loo)
        rho = getattr(correlation_result, "statistic", correlation_result.correlation)
        if np.isfinite(rho):
            loo_rhos.append(float(rho))

    generated: dict[str, dict] = {}
    all_c = []
    for item in episodes:
        phase = item["phase"]
        label = interpolate_profile(phase, bin_centers, consensus, args)
        confidence = interpolate_profile(phase, bin_centers, confidence_bins, args)
        gate = np.clip(label * confidence, 0.0, 1.0) ** args.gamma
        if args.protocol == "paper":
            speed_prior, speed_lookahead, c_target = plan(gate, args)
        else:
            speed_prior = args.c_base + (args.c_free - args.c_base) * gate
            speed_lookahead = np.asarray([
                np.min(speed_prior[idx:min(len(speed_prior), idx + args.lookahead)])
                for idx in range(len(speed_prior))
            ])
            c_target = np.empty_like(speed_lookahead)
            c_target[0] = args.c_base
            for idx in range(1, len(c_target)):
                delta = np.clip(speed_lookahead[idx] - c_target[idx - 1], -args.slew_down, args.slew_up)
                c_target[idx] = c_target[idx - 1] + delta
        phases, next_phases = build_virtual_phase(c_target)
        label_file = labels_dir / f"{item['name']}.npz"
        np.savez_compressed(
            label_file,
            phase=phase.astype(np.float32),
            tempo_label=label.astype(np.float32),
            confidence=confidence.astype(np.float32),
            speed_prior=speed_prior.astype(np.float32),
            speed_lookahead=speed_lookahead.astype(np.float32),
            c_target=c_target.astype(np.float32),
            virtual_phase=phases.astype(np.float32),
            virtual_next_phase=next_phases.astype(np.float32),
        )
        generated[item["name"]] = {
            "phases": phases,
            "next_phases": next_phases,
            "label": label,
            "confidence": confidence,
            "c_target": c_target,
            "source_length": len(item["action"]),
            "generated_length": len(phases),
        }
        all_c.append(c_target)

    partial = output.with_suffix(output.suffix + ".partial")
    if partial.exists():
        partial.unlink()
    total_samples = 0
    with h5py.File(source, "r") as src, h5py.File(partial, "w") as dst:
        copy_attrs(src, dst)
        if "mask" in src:
            src.copy("mask", dst)
        src_data = src["data"]
        dst_data = dst.create_group("data")
        copy_attrs(src_data, dst_data)
        for name in sorted(src_data.keys(), key=demo_index):
            src_demo = src_data[name]
            rec = generated[name]
            phases = rec["phases"]
            next_phases = rec["next_phases"]
            target_phases = action_target_phases(phases, next_phases, paper=args.protocol == "paper")
            obs_indices = nearest_indices(phases, len(src_demo["actions"]))
            next_indices = nearest_indices(target_phases, len(src_demo["actions"]))
            dst_demo = dst_data.create_group(name)
            copy_attrs(src_demo, dst_demo)
            action_key = "actions_abs" if "actions_abs" in src_demo else "actions"
            actions = np.asarray(src_demo[action_key][:])
            if args.reached_pose_labels:
                retimed_actions = reached_pose_actions(
                    src_demo,
                    target_phases,
                    actions,
                    np.asarray(args.base_pos, dtype=np.float64),
                    np.asarray(args.base_quat_wxyz, dtype=np.float64),
                    np.asarray(args.eef_to_controller_rotvec, dtype=np.float64),
                )
            else:
                retimed_actions = interp_absolute_actions(actions, target_phases)
            create_dataset(dst_demo, "actions", retimed_actions)
            create_dataset(dst_demo, "actions_abs", retimed_actions)
            create_dataset(dst_demo, "states", np.asarray(src_demo["states"][:])[obs_indices])
            rewards = np.asarray(src_demo["rewards"][:])[next_indices]
            dones = np.asarray(src_demo["dones"][:])[next_indices]
            if len(dones):
                dones[-1] = 1
            create_dataset(dst_demo, "rewards", rewards)
            create_dataset(dst_demo, "dones", dones)
            if args.protocol == "paper":
                copy_interpolated_group(src_demo["obs"], dst_demo.create_group("obs"),
                                        phases, src_demo["next_obs"])
                copy_interpolated_group(src_demo["next_obs"], dst_demo.create_group("next_obs"),
                                        target_phases)
            else:
                copy_selected_group(src_demo["obs"], dst_demo.create_group("obs"), obs_indices)
                copy_selected_group(src_demo["next_obs"], dst_demo.create_group("next_obs"), next_indices)
            meta = dst_demo.create_group("adatempo")
            create_dataset(meta, "source_phase", phases.astype(np.float32))
            create_dataset(meta, "source_next_phase", next_phases.astype(np.float32))
            create_dataset(meta, "source_action_phase", target_phases.astype(np.float32))
            create_dataset(meta, "tempo_label", np.interp(phases, np.arange(len(rec["label"])), rec["label"]).astype(np.float32))
            create_dataset(meta, "confidence", np.interp(phases, np.arange(len(rec["confidence"])), rec["confidence"]).astype(np.float32))
            create_dataset(meta, "c_target", np.asarray([interp_scalar(rec["c_target"], value) for value in phases], dtype=np.float32))
            dst_demo.attrs["num_samples"] = len(phases)
            dst_demo.attrs["adatempo_source_samples"] = rec["source_length"]
            dst_demo.attrs["adatempo_generated"] = True
            total_samples += len(phases)
            print(f"retimed={name} length={len(phases)}/{rec['source_length']}", flush=True)
        dst_data.attrs["total"] = total_samples
        dst_data.attrs["adatempo_generated"] = True
        dst_data.attrs["adatempo_consensus_mode"] = args.consensus_mode
        dst_data.attrs["adatempo_protocol"] = args.protocol
        dst_data.attrs["adatempo_label_schema"] = (
            "phase_aligned_reached_pose_base_toolframe_right_v3"
            if args.reached_pose_labels
            else "phase_aligned_taskspace_slerp_v1"
        )
        dst_data.attrs["adatempo_reached_pose"] = bool(args.reached_pose_labels)
        if args.reached_pose_labels:
            dst_data.attrs['adatempo_tool_rotation_multiplication'] = 'right'
            dst_data.attrs["adatempo_base_pos_world"] = np.asarray(args.base_pos, dtype=np.float32)
            dst_data.attrs["adatempo_base_quat_wxyz"] = np.asarray(args.base_quat_wxyz, dtype=np.float32)
            dst_data.attrs["adatempo_eef_to_controller_rotvec"] = np.asarray(
                args.eef_to_controller_rotvec, dtype=np.float32)
        dst_data.attrs["adatempo_c_base"] = args.c_base
        dst_data.attrs["adatempo_c_free"] = args.c_free
    os.replace(partial, output)

    all_c_values = np.concatenate(all_c)
    lengths = np.asarray([generated[item["name"]]["source_length"] for item in episodes], dtype=np.float64)
    generated_lengths = np.asarray([generated[item["name"]]["generated_length"] for item in episodes], dtype=np.float64)
    manifest = {
        "schema_version": 1,
        "method": (
            "AdaTempo phase-aligned reached-pose retimed Robomimic dataset"
            if args.reached_pose_labels
            else "AdaTempo phase-aligned retimed Robomimic dataset"
        ),
        "action_label_schema": (
            "reached_pose_base_frame_toolframe_right_v3"
            if args.reached_pose_labels
            else "commanded_pose_interpolated_v1"
        ),
        "reached_pose": bool(args.reached_pose_labels),
        "source": str(source),
        "output": str(output),
        "source_sha256": source_sha,
        "output_sha256": sha256_file(output),
        # Packaging-only portability fix: provenance must not require a server path.
        "source_commit": os.environ.get("ADATEMPO_DP_SOURCE_COMMIT", "unknown"),
        "tool_rotation_multiplication": "right",
        "num_episodes": len(episodes),
        "source_total_steps": int(lengths.sum()),
        "generated_total_steps": int(generated_lengths.sum()),
        "demonstration_compression": float(lengths.sum() / generated_lengths.sum()),
        "reference_demo": reference["name"],
        "dtw_cost": {
            "median": float(np.median(dtw_costs)),
            "p95": float(np.percentile(dtw_costs, 95)),
        },
        "label_reliability": {
            "leave_one_out_spearman_median": float(np.median(loo_rhos)) if loo_rhos else None,
            "leave_one_out_spearman_p10": float(np.percentile(loo_rhos, 10)) if loo_rhos else None,
            "stable_phase_fraction": float(np.mean(confidence_bins >= 0.5)),
            "confidence_mean": float(np.mean(confidence_bins)),
        },
        "c_stats": {
            "mean": float(np.mean(all_c_values)),
            "p50": float(np.percentile(all_c_values, 50)),
            "p95": float(np.percentile(all_c_values, 95)),
            "min": float(np.min(all_c_values)),
            "max": float(np.max(all_c_values)),
        },
        "parameters": vars(args) | {"source": str(source), "output": str(output), "labels_dir": str(labels_dir), "manifest": str(manifest_path)},
        "episodes": [
            {
                "name": item["name"],
                "source_length": int(generated[item["name"]]["source_length"]),
                "generated_length": int(generated[item["name"]]["generated_length"]),
            }
            for item in episodes
        ],
    }
    manifest_path.write_text(json.dumps(manifest, indent=2, default=str) + "\n")
    if sha256_file(source) != source_sha:
        raise RuntimeError("Source dataset changed during AdaTempo generation")
    print("BUILD_COMPLETE", json.dumps({
        "output": str(output),
        "compression": manifest["demonstration_compression"],
        "c_stats": manifest["c_stats"],
        "reliability": manifest["label_reliability"],
    }, sort_keys=True), flush=True)


if __name__ == "__main__":
    main()
