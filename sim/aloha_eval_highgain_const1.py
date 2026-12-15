#!/usr/bin/env python3
"""Deterministic ALOHA-sim evaluation with offline AdaTempo training and unit-rate execution."""

from __future__ import annotations

import argparse
import json
import math
import os
import pickle
import sys
import time
from pathlib import Path

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import numpy as np
import torch
from einops import rearrange


DEFAULT_ALOHA_ROOT = Path(__file__).resolve().parent
TASKS = {
    "sim_transfer_cube_human": {"episode_len": 400, "chunk_size": 25},
    "sim_insertion_human": {"episode_len": 500, "chunk_size": 25},
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--aloha-root", type=Path, default=DEFAULT_ALOHA_ROOT)
    parser.add_argument("--task", choices=sorted(TASKS), required=True)
    parser.add_argument("--ckpt-dir", type=Path, required=True)
    parser.add_argument("--checkpoint", default="policy_best.ckpt")
    parser.add_argument(
        "--chunk-size",
        type=int,
        help="Override the ACT query/chunk length (required for independently trained chunked policies).",
    )
    parser.add_argument("--mode", choices=["constant"], required=True)
    parser.add_argument("--constant-speed", type=float, default=1.0)
    parser.add_argument("--temporal-decay", type=float, default=0.01)
    parser.add_argument("--ensemble-window", type=int, default=100)
    parser.add_argument("--num-rollouts", type=int, default=100)
    parser.add_argument("--seed-offset", type=int, default=1000)
    parser.add_argument("--max-control-steps", type=int)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--resume", action="store_true")
    return parser.parse_args()


def interpolate(values: np.ndarray, phase: float) -> np.ndarray:
    values = np.asarray(values)
    phase = float(np.clip(phase, 0.0, len(values) - 1.0))
    lower = int(math.floor(phase))
    upper = min(lower + 1, len(values) - 1)
    fraction = np.float32(phase - lower)
    return (1.0 - fraction) * values[lower] + fraction * values[upper]


def active_plans(plans: list[dict], phase: float, window: int) -> list[tuple[dict, float]]:
    active = []
    for plan in plans[-window:]:
        local = float(phase - plan["start"])
        if 0.0 <= local <= len(plan["actions"]) - 1.0:
            active.append((plan, local))
    if not active:
        raise RuntimeError(f"No action plan covers virtual phase {phase:.4f}")
    return active


def temporal_weights(count: int, decay: float) -> np.ndarray:
    weights = np.exp(-float(decay) * np.arange(count, dtype=np.float32))
    return weights / np.sum(weights)


def aggregate_action(plans: list[dict], phase: float, decay: float, window: int) -> np.ndarray:
    active = active_plans(plans, phase, window)
    values = np.stack([interpolate(plan["actions"], local) for plan, local in active])
    weights = temporal_weights(len(active), decay)
    return np.sum(values * weights[:, None], axis=0).astype(np.float32)


def get_image(ts, device: torch.device) -> tuple[torch.Tensor, np.ndarray]:
    image = np.asarray(ts.observation["images"]["top"])
    tensor = torch.from_numpy(
        rearrange(image, "h w c -> c h w") / 255.0
    ).float().to(device)[None, None]
    return tensor, image


def wilson(successes: int, total: int, z: float = 1.96) -> list[float]:
    if total == 0:
        return [0.0, 1.0]
    p = successes / total
    denominator = 1.0 + z * z / total
    center = (p + z * z / (2.0 * total)) / denominator
    radius = z * math.sqrt(p * (1.0 - p) / total + z * z / (4.0 * total * total))
    radius /= denominator
    return [max(0.0, center - radius), min(1.0, center + radius)]


def load_completed(progress_path: Path) -> dict[int, dict]:
    completed = {}
    if not progress_path.exists():
        return completed
    for line in progress_path.read_text().splitlines():
        if line.strip():
            record = json.loads(line)
            completed[int(record["seed"])] = record
    return completed


def make_policy(args: argparse.Namespace, device: torch.device):
    sys.path.insert(0, str(args.aloha_root))
    sys.path.insert(0, str(args.aloha_root / "act"))
    from act.policy import ACTPolicy

    # Baseline ACT checkpoints were trained with 50-query chunks, whereas
    # the AdaTempo policies in this run use 25-query chunks.  Infer the
    # checkpoint's query length before constructing the model so the shared
    # evaluator cannot accidentally instantiate a mismatched architecture.
    checkpoint_path = args.ckpt_dir / args.checkpoint
    state = torch.load(checkpoint_path, map_location="cpu")
    query_embed = state.get("model.query_embed.weight")
    if query_embed is not None and getattr(query_embed, "ndim", 0) == 2:
        inferred_chunk = int(query_embed.shape[0])
        if args.chunk_size is not None and int(args.chunk_size) != inferred_chunk:
            raise ValueError("Checkpoint chunk size does not match the requested protocol")
        args.chunk_size = inferred_chunk
    chunk_size = int(args.chunk_size or TASKS[args.task]["chunk_size"])
    config = {
        "lr": 1e-5,
        "num_queries": chunk_size,
        "kl_weight": 10,
        "hidden_dim": 512,
        "dim_feedforward": 3200,
        "lr_backbone": 1e-5,
        "backbone": "resnet18",
        "enc_layers": 4,
        "dec_layers": 7,
        "nheads": 8,
        "camera_names": ["top"],
    }
    # This legacy fork calls argparse.parse_args() inside the model builder.
    # Isolate it from this evaluator's CLI; every architecture field is then
    # overwritten by the explicit config above.
    original_argv = sys.argv
    sys.argv = [
        original_argv[0],
        "--ckpt_dir", str(args.ckpt_dir),
        "--policy_class", "ACT",
        "--task_name", args.task,
        "--seed", "0",
        "--num_epochs", "1",
    ]
    try:
        policy = ACTPolicy(config)
    finally:
        sys.argv = original_argv
    state = state if device.type == "cpu" else {
        key: value.to(device) if hasattr(value, "to") else value
        for key, value in state.items()
    }
    result = policy.load_state_dict(state, strict=True)
    policy.eval().to(device)
    with (args.ckpt_dir / "dataset_stats.pkl").open("rb") as handle:
        stats = pickle.load(handle)
    print(f"STRICT_ACT_LOAD {checkpoint_path} {result}", flush=True)
    return policy, stats, config


def make_environment(args: argparse.Namespace):
    sys.path.insert(0, str(args.aloha_root))
    sys.path.insert(0, str(args.aloha_root / "act"))
    from act.sim_env import make_sim_env

    # The paper uses high-gain position control, without extra retiming.
    return make_sim_env(args.task, speedup=True)


def set_task_pose(task: str, seed: int) -> None:
    from act.act_utils import sample_box_pose, sample_insertion_pose
    from act.sim_env import BOX_POSE

    np.random.seed(seed)
    if task == "sim_transfer_cube_human":
        BOX_POSE[0] = sample_box_pose()
    else:
        BOX_POSE[0] = np.concatenate(sample_insertion_pose())


def evaluate_one(
    args: argparse.Namespace,
    env,
    policy,
    stats,
    device: torch.device,
    seed: int,
) -> dict:
    np.random.seed(seed)
    torch.manual_seed(seed)
    set_task_pose(args.task, seed)
    ts = env.reset()
    max_reward = int(env.task.max_reward)
    chunk_size = int(args.chunk_size or TASKS[args.task]["chunk_size"])
    max_steps = args.max_control_steps or TASKS[args.task]["episode_len"]
    qpos_mean = np.asarray(stats["qpos_mean"], dtype=np.float32)
    qpos_std = np.asarray(stats["qpos_std"], dtype=np.float32)
    action_mean = np.asarray(stats["action_mean"], dtype=np.float32)
    action_std = np.asarray(stats["action_std"], dtype=np.float32)

    plans: list[dict] = []
    virtual_phase = 0.0
    speed_state = args.constant_speed
    rewards = []
    speeds = []
    tempo_means = []
    tempo_stds = []
    inference_seconds = 0.0
    started = time.perf_counter()

    with torch.inference_mode():
        for control_step in range(max_steps):
            qpos_numpy = np.asarray(ts.observation["qpos"], dtype=np.float32)
            qpos = torch.from_numpy((qpos_numpy - qpos_mean) / qpos_std).float()
            qpos = qpos.to(device).unsqueeze(0)
            image_tensor, top_image = get_image(ts, device)

            inference_started = time.perf_counter()
            normalized_chunk = policy(qpos, image_tensor)[0].detach().cpu().numpy()
            action_chunk = normalized_chunk * action_std[None] + action_mean[None]
            plan = {
                "start": virtual_phase,
                "actions": action_chunk.astype(np.float32),
            }
            inference_seconds += time.perf_counter() - inference_started
            plans.append(plan)
            plans = [
                item for item in plans[-args.ensemble_window :]
                if virtual_phase - item["start"] <= chunk_size - 1.0
            ]

            action = aggregate_action(
                plans, virtual_phase, args.temporal_decay, args.ensemble_window
            )
            tempo_mean, tempo_std = 0.0, 0.0
            ts = env.step(action)
            reward = 0 if ts.reward is None else int(ts.reward)
            rewards.append(reward)
            speeds.append(float(speed_state))
            tempo_means.append(float(tempo_mean))
            tempo_stds.append(float(tempo_std))
            virtual_phase += float(speed_state)
            if reward == max_reward:
                break

    elapsed = time.perf_counter() - started
    success = bool(rewards and max(rewards) == max_reward)
    speed_array = np.asarray(speeds, dtype=np.float32)
    return {
        "seed": seed,
        "success": success,
        "highest_reward": int(max(rewards) if rewards else 0),
        "episode_return": int(sum(rewards)),
        "control_steps": len(rewards),
        "sim_seconds": len(rewards) * 0.02,
        "virtual_phase": virtual_phase,
        "speed_mean": float(np.mean(speed_array)),
        "speed_p50": float(np.quantile(speed_array, 0.50)),
        "speed_p95": float(np.quantile(speed_array, 0.95)),
        "speed_max": float(np.max(speed_array)),
        "tempo_mean": float(np.mean(tempo_means)),
        "tempo_std_mean": float(np.mean(tempo_stds)),
        "inference_seconds": inference_seconds,
        "wall_seconds": elapsed,
    }


def main() -> None:
    args = parse_args()
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.use_deterministic_algorithms(True)
    if args.constant_speed != 1.0:
        raise ValueError("No runtime speedup in the paper profile")

    args.output = args.output.expanduser().resolve()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    progress_path = args.output.with_suffix(".rollouts.jsonl")
    if progress_path.exists() and not args.resume:
        raise FileExistsError(f"{progress_path} exists; pass --resume or choose another output")

    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but unavailable")
    policy, stats, policy_config = make_policy(args, device)
    env = make_environment(args)
    completed = load_completed(progress_path) if args.resume else {}
    target_seeds = list(range(args.seed_offset, args.seed_offset + args.num_rollouts))
    with progress_path.open("a", buffering=1) as progress:
        for position, seed in enumerate(target_seeds, start=1):
            if seed in completed:
                continue
            record = evaluate_one(
                args, env, policy, stats, device, seed
            )
            completed[seed] = record
            progress.write(json.dumps(record, separators=(",", ":")) + "\n")
            print(
                f"ROLLOUT {position}/{len(target_seeds)} seed={seed} "
                f"success={record['success']} reward={record['highest_reward']} "
                f"steps={record['control_steps']} c_mean={record['speed_mean']:.3f}",
                flush=True,
            )

    records = [completed[seed] for seed in target_seeds]
    successes = sum(bool(item["success"]) for item in records)
    success_steps = [
        item["control_steps"] for item in records if item["success"]
    ]
    summary = {
        "format_version": 1,
        "method": "continuous_virtual_phase_aligned_act_ensemble",
        "task": args.task,
        "mode": args.mode,
        "checkpoint": str((args.ckpt_dir / args.checkpoint).resolve()),
        "policy_config": policy_config,
        "settings": {
            "constant_speed": args.constant_speed,
            "temporal_decay": args.temporal_decay,
            "ensemble_window": args.ensemble_window,
            "normal_gain_plant": False,
            "high_gain_xml": True,
            "dt": 0.02,
        },
        "num_rollouts": len(records),
        "seed_offset": args.seed_offset,
        "successes": successes,
        "success_rate": successes / len(records),
        "success_rate_wilson95": wilson(successes, len(records)),
        "mean_success_control_steps": (
            float(np.mean(success_steps)) if success_steps else None
        ),
        "median_success_control_steps": (
            float(np.median(success_steps)) if success_steps else None
        ),
        "mean_commanded_speed": float(
            np.mean([item["speed_mean"] for item in records])
        ),
        "mean_wall_seconds_per_rollout": float(
            np.mean([item["wall_seconds"] for item in records])
        ),
        "reward_histogram": {
            str(reward): sum(item["highest_reward"] == reward for item in records)
            for reward in range(5)
        },
        "records": records,
    }
    args.output.write_text(json.dumps(summary, indent=2) + "\n")
    print("SUMMARY " + json.dumps({k: summary[k] for k in (
        "task", "mode", "num_rollouts", "successes", "success_rate",
        "mean_success_control_steps", "mean_commanded_speed",
    )}), flush=True)
    print(f"OUTPUT {args.output}", flush=True)


if __name__ == "__main__":
    main()
