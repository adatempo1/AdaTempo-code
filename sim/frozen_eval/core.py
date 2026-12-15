#!/usr/bin/env python3
"""Strict-load a RoboMimic Can Diffusion Policy and evaluate a fixed seed range.

The upstream Can runner has no ALOHA high-gain XML.  This evaluator defines a
reproducible Can high-gain mode by changing the OSC_POSE controller stiffness
from the dataset default (kp=150) to an explicitly supplied value (default
kp=300, the dataset's configured upper limit).  The same runtime metadata and
seeds are used for baseline and every candidate.
"""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

import numpy as np

import dill
import hydra
import torch
import wandb
from scipy.spatial.transform import Rotation
from schedule import target_alpha


def _install_legacy_base_frame_action_adapter(
        adaptive_microsteps: bool = False,
        base_frequency: float = 20.0,
        position_safe_step: float = 0.00924,
        rotation_safe_step: float = 0.08,
        max_substeps: int = 5,
        gripper_slow_window: int = 0,
        gripper_event_threshold: float = 0.5,
        target_schedule: str = 'A',
        action_reference_frame: str = 'base') -> bool:
    """Convert official image_abs base-frame 7D actions for legacy robosuite.

    Legacy OSC absolute mode interprets position / axis-angle in the world
    frame and ignores ``input_ref_frame=base``.  The trained policy emits them
    in the Panda base frame.  New robosuite handles this in the controller;
    the compatibility build requires this adapter after 10D->7D decoding.
    """
    try:
        from robosuite.controllers.osc import OperationalSpaceController  # noqa: F401
    except ImportError:
        return False
    from diffusion_policy.env.robomimic.robomimic_image_wrapper import RobomimicImageWrapper
    original_step = RobomimicImageWrapper.step
    original_wrapper_reset = RobomimicImageWrapper.reset

    def telemetry_reset(wrapper):
        obs = original_wrapper_reset(wrapper)
        raw = wrapper.env
        while not hasattr(raw, "robots") and hasattr(raw, "env"):
            raw = raw.env
        if hasattr(raw, "robots"):
            for robot in raw.robots:
                if hasattr(robot, "_torque_unclip_acc"):
                    robot._torque_unclip_acc = {k: 0 for k in robot._torque_unclip_acc}
                    robot._torque_unclip_stats = {"count": 0}
        return obs

    RobomimicImageWrapper.reset = telemetry_reset

    def adaptive_stats(wrapper):
        values = getattr(wrapper, "_adaptive_microstep_stats", [])
        if not values:
            return {"count": 0}
        counts = np.asarray([x[0] for x in values], dtype=np.float64)
        pos_errors = np.asarray([x[1] for x in values], dtype=np.float64)
        rot_errors = np.asarray([x[2] for x in values], dtype=np.float64)
        return {
            "count": int(len(values)),
            "mean_substeps": float(np.mean(counts)),
            "p50_substeps": float(np.median(counts)),
            "p95_substeps": float(np.percentile(counts, 95)),
            "mean_inner_frequency_hz": float(base_frequency * np.mean(counts)),
            "mean_final_position_error_m": float(np.mean(pos_errors)),
            "p95_final_position_error_m": float(np.percentile(pos_errors, 95)),
            "mean_final_rotation_error_rad": float(np.mean(rot_errors)),
            "p95_final_rotation_error_rad": float(np.percentile(rot_errors, 95)),
        }

    RobomimicImageWrapper.get_adaptive_microstep_stats = adaptive_stats
    from diffusion_policy.gym_util.multistep_wrapper import MultiStepWrapper
    original_get_attr = MultiStepWrapper.get_attr

    def patched_get_attr(multistep, name):
        if name == "adaptive_microstep_stats":
            node = multistep
            while not isinstance(node, RobomimicImageWrapper) and hasattr(node, "env"):
                node = node.env
            if isinstance(node, RobomimicImageWrapper):
                return node.get_adaptive_microstep_stats()
            return {"count": 0}
        if name == "torque_unclip_stats":
            node = multistep
            while hasattr(node, "env"):
                node = node.env
            raw = node
            while not hasattr(raw, "robots") and hasattr(raw, "env"):
                raw = raw.env
            if hasattr(raw, "robots") and raw.robots:
                return getattr(raw.robots[0], "_torque_unclip_stats", {"count": 0})
            return {"count": 0}
        if name == "gripper_slow_stats":
            node = multistep
            while not isinstance(node, RobomimicImageWrapper) and hasattr(node, "env"):
                node = node.env
            if isinstance(node, RobomimicImageWrapper):
                return getattr(node, "_gripper_slow_stats", {"total": 0, "slow": 0})
            return {"total": 0, "slow": 0}
        return original_get_attr(multistep, name)

    MultiStepWrapper.get_attr = patched_get_attr

    # E3 knows the whole 8-action chunk before executing it, so it can mark
    # actions before and after a gripper transition. A small carry preserves
    # the post-event half of the window across chunk boundaries.
    if gripper_slow_window > 0:
        original_multistep_step = MultiStepWrapper.step
        original_multistep_reset = MultiStepWrapper.reset

        def marked_reset(multistep):
            multistep._gripper_slow_carry = 0
            multistep._previous_gripper_command = None
            return original_multistep_reset(multistep)

        MultiStepWrapper.reset = marked_reset

        def marked_multistep_step(multistep, action):
            actions = np.asarray(action)
            n = len(actions)
            flags = np.zeros(n, dtype=bool)
            carry = int(getattr(multistep, "_gripper_slow_carry", 0))
            flags[:min(carry, n)] = True
            previous = getattr(multistep, "_previous_gripper_command", None)
            gripper = np.asarray(actions[..., -1], dtype=np.float64).reshape(n)
            series = np.concatenate(([previous], gripper)) if previous is not None else gripper
            diffs = np.abs(np.diff(series))
            offset = 0 if previous is not None else 1
            events = [int(i + offset) for i in np.flatnonzero(diffs >= gripper_event_threshold)]
            next_carry = max(0, carry - n)
            for event in events:
                lo = max(0, event - gripper_slow_window)
                hi = min(n, event + gripper_slow_window + 1)
                flags[lo:hi] = True
                next_carry = max(next_carry, event + gripper_slow_window + 1 - n)
            multistep._gripper_slow_carry = int(next_carry)
            multistep._previous_gripper_command = float(gripper[-1])
            node = multistep
            while not isinstance(node, RobomimicImageWrapper) and hasattr(node, "env"):
                node = node.env
            if isinstance(node, RobomimicImageWrapper):
                node._gripper_slow_plan = list(flags)
            return original_multistep_step(multistep, action)

        MultiStepWrapper.step = marked_multistep_step

    def patched_step(wrapper, action):
        converted = np.array(action, dtype=np.float64, copy=True)
        raw = wrapper.env
        while not hasattr(raw, "robots") and hasattr(raw, "env"):
            raw = raw.env
        robot = raw.robots[0]
        import robosuite.utils.transform_utils as T
        base_pos = np.asarray(robot.base_pos, dtype=np.float64)
        base_rot = np.asarray(T.quat2mat(robot.base_ori), dtype=np.float64)
        if action_reference_frame == 'base':
            converted[:3] = base_pos + base_rot @ converted[:3]
            action_rot = Rotation.from_rotvec(converted[3:6]).as_matrix()
            converted[3:6] = Rotation.from_matrix(base_rot @ action_rot).as_rotvec()
        force_slow = False
        if gripper_slow_window > 0:
            plan = getattr(wrapper, "_gripper_slow_plan", [])
            force_slow = bool(plan.pop(0)) if plan else False
            stats = getattr(wrapper, "_gripper_slow_stats", {"total": 0, "slow": 0})
            stats["total"] += 1
            stats["slow"] += int(force_slow)
            wrapper._gripper_slow_stats = stats
        if not adaptive_microsteps or force_slow:
            return original_step(wrapper, converted)

        controller = robot.controller
        start_pos = np.asarray(controller.ee_pos, dtype=np.float64).copy()
        start_rot = np.asarray(controller.ee_ori_mat, dtype=np.float64).copy()
        goal_pos = converted[:3].copy()
        goal_rot = Rotation.from_rotvec(converted[3:6]).as_matrix()
        rel_rotvec = Rotation.from_matrix(start_rot.T @ goal_rot).as_rotvec()
        pos_distance = float(np.linalg.norm(goal_pos - start_pos))
        rot_distance = float(np.linalg.norm(rel_rotvec))
        n_substeps = int(np.ceil(max(
            pos_distance / max(position_safe_step, 1e-9),
            rot_distance / max(rotation_safe_step, 1e-9),
            1.0)))
        n_substeps = int(np.clip(n_substeps, 1, max_substeps))
        if target_schedule != 'A':
            n_substeps = 1 if target_schedule == 'E' else 5

        # Preserve one 20 Hz macro period exactly. Distribute the underlying
        # MuJoCo physics steps across N controller targets, avoiding the time
        # loss that int(1 / (f * model_dt)) would otherwise introduce.
        original_frequency = float(raw.control_freq)
        original_timestep = float(raw.control_timestep)
        model_timestep = float(raw.model_timestep)
        total_physics_steps = max(1, int(round((1.0 / base_frequency) / model_timestep)))
        quotient, remainder = divmod(total_physics_steps, n_substeps)
        physics_steps = [quotient + (1 if i < remainder else 0)
                         for i in range(n_substeps)]

        reward = 0.0
        done = False
        info = {}
        raw_obs = None
        try:
            for index, step_count in enumerate(physics_steps, start=1):
                alpha = target_alpha(target_schedule, index, n_substeps)
                subaction = converted.copy()
                subaction[:3] = start_pos + alpha * (goal_pos - start_pos)
                sub_rot = start_rot @ Rotation.from_rotvec(alpha * rel_rotvec).as_matrix()
                subaction[3:6] = Rotation.from_matrix(sub_rot).as_rotvec()
                raw.control_timestep = step_count * model_timestep
                raw.control_freq = 1.0 / raw.control_timestep
                raw_obs, subreward, done, info = wrapper.env.step(subaction)
                reward = max(float(reward), float(subreward))
                if done:
                    break
        finally:
            raw.control_freq = original_frequency
            raw.control_timestep = original_timestep

        reached_pos = np.asarray(controller.ee_pos, dtype=np.float64)
        reached_rot = np.asarray(controller.ee_ori_mat, dtype=np.float64)
        position_error = float(np.linalg.norm(goal_pos - reached_pos))
        rotation_error = float(np.linalg.norm(
            Rotation.from_matrix(reached_rot.T @ goal_rot).as_rotvec()))
        if not hasattr(wrapper, "_adaptive_microstep_stats"):
            wrapper._adaptive_microstep_stats = []
        wrapper._adaptive_microstep_stats.append(
            (n_substeps, position_error, rotation_error))
        obs = wrapper.get_observation(raw_obs)
        return obs, reward, done, info

    RobomimicImageWrapper.step = patched_step
    return True


def _install_torque_unclipping(ctrl_limit: float = 5000.0,
                               force_limit: float = 40.0) -> None:
    """Process-local SAIL-style arm torque unclipping with telemetry.

    The legacy robot clips OSC output once more in SingleArm.control. Widen
    both that dynamic model range and the controller cache. As in SAIL, only
    actuators whose force limit is already enabled get the +/-40 force range.
    Do not confuse inactive forcerange metadata with a physical force clamp.
    """
    from robosuite.robots.single_arm import SingleArm
    original_control = SingleArm.control

    def patched_control(robot, action, policy_step=False):
        ids = np.asarray(robot._ref_joint_actuator_indexes, dtype=int)
        if not hasattr(robot, "_torque_original_low"):
            ranges = np.asarray(robot.sim.model.actuator_ctrlrange[ids], dtype=np.float64)
            robot._torque_original_low = ranges[:, 0].copy()
            robot._torque_original_high = ranges[:, 1].copy()
            robot._torque_unclip_acc = {
                "count": 0, "joint_count": 0, "steps_any_stock_clip": 0,
                "joints_over_stock": 0, "force_joint_count": 0,
                "force_joints_at_limit": 0, "max_requested_to_stock_ratio": 0.0,
                "sum_requested_to_stock_ratio": 0.0,
            }
        all_force_enabled = np.asarray(robot.sim.model.actuator_forcelimited, dtype=bool)
        enabled_ids = np.flatnonzero(all_force_enabled)
        robot.sim.model.actuator_forcerange[enabled_ids, 0] = -float(force_limit)
        robot.sim.model.actuator_forcerange[enabled_ids, 1] = float(force_limit)
        # Record the previous physics step's realized actuator force.
        acc = robot._torque_unclip_acc
        realized = np.abs(np.asarray(robot.sim.data.actuator_force[ids], dtype=np.float64))
        force_enabled = all_force_enabled[ids]
        acc["force_joint_count"] += int(np.sum(force_enabled))
        acc["force_joints_at_limit"] += int(np.sum(
            (realized >= 0.99 * force_limit) & force_enabled))
        robot.sim.model.actuator_ctrlrange[ids, 0] = -float(ctrl_limit)
        robot.sim.model.actuator_ctrlrange[ids, 1] = float(ctrl_limit)
        robot.controller.actuator_min = np.full_like(robot.controller.actuator_min, -float(ctrl_limit))
        robot.controller.actuator_max = np.full_like(robot.controller.actuator_max, float(ctrl_limit))
        out = original_control(robot, action, policy_step=policy_step)
        requested = np.asarray(robot.torques, dtype=np.float64)
        low, high = robot._torque_original_low, robot._torque_original_high
        exceeded = (requested < low) | (requested > high)
        stock_abs = np.maximum(np.abs(low), np.abs(high))
        ratios = np.abs(requested) / np.maximum(stock_abs, 1e-12)
        acc["count"] += 1
        acc["joint_count"] += int(requested.size)
        acc["steps_any_stock_clip"] += int(np.any(exceeded))
        acc["joints_over_stock"] += int(np.sum(exceeded))
        acc["max_requested_to_stock_ratio"] = max(
            acc["max_requested_to_stock_ratio"], float(np.max(ratios)))
        acc["sum_requested_to_stock_ratio"] += float(np.sum(ratios))
        robot._torque_unclip_stats = {
            **acc,
            "stock_ctrl_low": low.tolist(), "stock_ctrl_high": high.tolist(),
            "ctrl_limit": float(ctrl_limit), "force_limit": float(force_limit),
            "arm_actuator_force_limit_enabled": force_enabled.tolist(),
            "force_range_updated_actuator_ids": enabled_ids.tolist(),
            "step_stock_clip_fraction": acc["steps_any_stock_clip"] / acc["count"],
            "joint_stock_clip_fraction": acc["joints_over_stock"] / acc["joint_count"],
            "mean_requested_to_stock_ratio": (
                acc["sum_requested_to_stock_ratio"] / acc["joint_count"]),
            "force_limit_fraction": (
                acc["force_joints_at_limit"] / acc["force_joint_count"]
                if acc["force_joint_count"] else None),
        }
        return out

    SingleArm.control = patched_control


def _install_gripper_speed_scale(scale: float) -> None:
    """Process-local Panda gripper speed scaling, matching SAIL's patch style."""
    from robosuite.models.grippers.panda_gripper import PandaGripper
    PandaGripper.speed = property(lambda self: 0.01 * float(scale))


def _install_osc_velocity_feedforward(
        gain: float, max_linear_speed: float, max_angular_speed: float,
        smoothing: float) -> None:
    """Add moving-target velocity feed-forward to robosuite's absolute OSC.

    The stock controller always uses desired Cartesian velocity zero.  For an
    accelerated absolute-pose policy that turns a farther target into a strong
    brake term.  This process-local patch estimates desired twist from two
    consecutive absolute goals and changes the damping error from ``-v`` to
    ``v_des-v``.  Rotation is handled on SO(3), never in rotation-6D space.
    """
    try:
        from robosuite.controllers.osc import OperationalSpaceController
    except ImportError:
        from robosuite.controllers.parts.arm.osc import OperationalSpaceController

    original_set_goal = OperationalSpaceController.set_goal
    original_update = OperationalSpaceController.update

    def world_goal(controller):
        if hasattr(controller, "use_delta"):
            return (np.asarray(controller.goal_pos, dtype=np.float64),
                    np.asarray(controller.goal_ori, dtype=np.float64))
        if controller.input_ref_frame == "base":
            pos = controller.origin_pos + controller.origin_ori @ controller.goal_pos
            ori = controller.origin_ori @ controller.goal_ori
        else:
            pos = np.asarray(controller.goal_pos)
            ori = np.asarray(controller.goal_ori)
        return np.asarray(pos, dtype=np.float64), np.asarray(ori, dtype=np.float64)

    def clip_norm(value, limit):
        value = np.asarray(value, dtype=np.float64)
        norm = float(np.linalg.norm(value))
        if norm > limit > 0:
            value = value * (limit / norm)
        return value

    def apply_ff(controller):
        if not getattr(controller, "_velocity_ff_enabled", False):
            return
        if hasattr(controller, "ee_pos_vel"):
            controller.ee_pos_vel = (
                np.asarray(controller.ee_pos_vel) - controller._velocity_ff_linear)
            controller.ee_ori_vel = (
                np.asarray(controller.ee_ori_vel) - controller._velocity_ff_angular)
        else:
            controller.ref_pos_vel = (
                np.asarray(controller.ref_pos_vel) - controller._velocity_ff_linear)
            controller.ref_ori_vel = (
                np.asarray(controller.ref_ori_vel) - controller._velocity_ff_angular)

    def patched_update(controller, force=False):
        refreshed = bool(controller.new_update or force)
        original_update(controller, force=force)
        if refreshed:
            apply_ff(controller)

    def patched_set_goal(controller, action, *goal_args, **goal_kwargs):
        original_set_goal(controller, action, *goal_args, **goal_kwargs)
        is_absolute = ((not controller.use_delta) if hasattr(controller, "use_delta")
                       else controller.input_type == "absolute")
        if not is_absolute:
            controller._velocity_ff_enabled = False
            return
        pos, ori = world_goal(controller)
        previous = getattr(controller, "_velocity_ff_previous_goal", None)
        if previous is None:
            linear = np.zeros(3)
            angular = np.zeros(3)
        else:
            prev_pos, prev_ori = previous
            linear = (pos - prev_pos) * float(controller.control_freq)
            angular = Rotation.from_matrix(ori @ prev_ori.T).as_rotvec()
            angular = angular * float(controller.control_freq)
        linear = clip_norm(linear * gain, max_linear_speed)
        angular = clip_norm(angular * gain, max_angular_speed)
        old_linear = getattr(controller, "_velocity_ff_linear", np.zeros(3))
        old_angular = getattr(controller, "_velocity_ff_angular", np.zeros(3))
        controller._velocity_ff_linear = smoothing * old_linear + (1.0 - smoothing) * linear
        controller._velocity_ff_angular = smoothing * old_angular + (1.0 - smoothing) * angular
        controller._velocity_ff_previous_goal = (pos.copy(), ori.copy())
        controller._velocity_ff_enabled = True
        # set_goal has already refreshed state using the previous desired
        # twist. Refresh once from the simulator, then apply the new twist so
        # the first physics substep receives the current command.
        original_update(controller, force=True)
        apply_ff(controller)

    OperationalSpaceController.update = patched_update
    OperationalSpaceController.set_goal = patched_set_goal


def _set_controller_gains(config, kp: float, damping: float) -> None:
    """Recursively install fixed OSC gains without changing action semantics.

    The PH metadata caps ``kp_limits`` at 300 even though fixed-impedance OSC
    does not normally consume the runtime gain input.  Expand the metadata
    limit as well so the requested SAIL-style gains are represented honestly
    and remain valid across the legacy robosuite compatibility variants.
    """
    if isinstance(config, dict):
        if "kp" in config:
            config["kp"] = float(kp)
        # robosuite's legacy OSC constructor consumes ``damping_ratio``.
        # Keep the older metadata key in sync, but always install the actual
        # constructor key so SAIL-style damping is not silently ignored.
        if "damping" in config:
            config["damping"] = float(damping)
        config["damping_ratio"] = float(damping)
        if "kp_limits" in config:
            config["kp_limits"] = [0.0, max(float(kp), 300.0)]
        if "damping_limits" in config:
            config["damping_limits"] = [0.0, max(float(damping), 10.0)]
        if "damping_ratio_limits" in config:
            config["damping_ratio_limits"] = [0.0, max(float(damping), 10.0)]
        for value in config.values():
            _set_controller_gains(value, kp, damping)
    elif isinstance(config, list):
        for value in config:
            _set_controller_gains(value, kp, damping)


def _first_success_step(rewards_for_env):
    """Return the 1-based first step with a terminal success reward."""
    for index, reward in enumerate(rewards_for_env):
        try:
            if float(np.asarray(reward).max()) >= 1.0:
                return index + 1
        except (TypeError, ValueError):
            continue
    return None


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument(
        "--runtime-config-checkpoint", type=Path,
        help="Use cfg from this trusted checkpoint while loading candidate weights.")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--num-rollouts", type=int, default=300)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--dataset-path", type=Path)
    parser.add_argument("--start-seed", type=int, default=100000)
    parser.add_argument("--n-envs", type=int, default=8)
    parser.add_argument("--high-gain", action="store_true")
    parser.add_argument("--controller-kp", type=float, default=300.0)
    parser.add_argument("--controller-damping", type=float, default=1.0)
    parser.add_argument("--velocity-feedforward", action="store_true")
    parser.add_argument("--velocity-ff-gain", type=float, default=1.0)
    parser.add_argument("--velocity-ff-max-linear", type=float, default=0.60)
    parser.add_argument("--velocity-ff-max-angular", type=float, default=4.0)
    parser.add_argument("--velocity-ff-smoothing", type=float, default=0.25)
    parser.add_argument("--control-frequency", type=float, default=20.0)
    parser.add_argument("--adaptive-microsteps", action="store_true")
    parser.add_argument("--position-safe-step", type=float, default=0.00924)
    parser.add_argument("--rotation-safe-step", type=float, default=0.08)
    parser.add_argument("--max-substeps", type=int, default=5)
    parser.add_argument("--gripper-speed-scale", type=float, default=1.0)
    parser.add_argument("--gripper-slow-window", type=int, default=0)
    parser.add_argument("--gripper-event-threshold", type=float, default=0.5)
    parser.add_argument("--undo-torque-limits", action="store_true")
    parser.add_argument("--torque-ctrl-limit", type=float, default=5000.0)
    parser.add_argument("--torque-force-limit", type=float, default=40.0)
    parser.add_argument("--execute-actions", type=int, choices=[1, 2, 4, 8], default=8)
    parser.add_argument("--inference-seed", type=int, default=42)
    parser.add_argument("--max-steps", type=int, default=400)
    parser.add_argument("--target-schedule", choices=['A', 'B', 'C', 'D', 'E'], default='A')
    parser.add_argument("--action-reference-frame", choices=['base', 'world'], default='base')
    args = parser.parse_args()
    if args.target_schedule != 'A':
        assert args.adaptive_microsteps and args.control_frequency == 20
        assert args.max_substeps == 5 and args.gripper_slow_window == 0
    random.seed(args.inference_seed)
    np.random.seed(args.inference_seed)
    torch.manual_seed(args.inference_seed)
    torch.cuda.manual_seed_all(args.inference_seed)

    if args.output_dir.exists():
        raise RuntimeError(f"Refusing to overwrite existing output: {args.output_dir}")
    args.output_dir.mkdir(parents=True)

    if args.gripper_speed_scale != 1.0:
        _install_gripper_speed_scale(args.gripper_speed_scale)
    if args.undo_torque_limits:
        _install_torque_unclipping(
            ctrl_limit=args.torque_ctrl_limit,
            force_limit=args.torque_force_limit)
    legacy_base_frame_adapter = _install_legacy_base_frame_action_adapter(
        adaptive_microsteps=args.adaptive_microsteps,
        base_frequency=args.control_frequency,
        position_safe_step=args.position_safe_step,
        rotation_safe_step=args.rotation_safe_step,
        max_substeps=args.max_substeps,
        gripper_slow_window=args.gripper_slow_window,
        gripper_event_threshold=args.gripper_event_threshold,
        target_schedule=args.target_schedule,
        action_reference_frame=args.action_reference_frame)
    if args.velocity_feedforward:
        _install_osc_velocity_feedforward(
            gain=args.velocity_ff_gain,
            max_linear_speed=args.velocity_ff_max_linear,
            max_angular_speed=args.velocity_ff_max_angular,
            smoothing=args.velocity_ff_smoothing)

    with args.checkpoint.open("rb") as handle:
        payload = torch.load(handle, pickle_module=dill)
    cfg = payload["cfg"]
    if args.runtime_config_checkpoint is not None:
        with args.runtime_config_checkpoint.open("rb") as handle:
            runtime_payload = torch.load(handle, pickle_module=dill)
        cfg = runtime_payload["cfg"]
        payload = dict(payload)
        payload["cfg"] = cfg

    cfg.task.env_runner.n_train = 0
    cfg.task.env_runner.n_train_vis = 0
    cfg.task.env_runner.n_test = args.num_rollouts
    cfg.task.env_runner.n_test_vis = 0
    cfg.task.env_runner.n_envs = min(args.n_envs, args.num_rollouts)
    cfg.task.env_runner.test_start_seed = args.start_seed
    cfg.task.env_runner.n_action_steps = args.execute_actions
    cfg.task.env_runner.max_steps = args.max_steps
    if args.dataset_path is not None:
        cfg.task.env_runner.dataset_path = str(args.dataset_path.resolve())

    # The runner imports this module object, so patching its function here
    # changes only this evaluator process and not the shared installation.
    import robomimic.utils.file_utils as file_utils
    original_loader = file_utils.get_env_metadata_from_dataset
    if args.high_gain:
        def high_gain_loader(*loader_args, **loader_kwargs):
            metadata = original_loader(*loader_args, **loader_kwargs)
            _set_controller_gains(
                metadata.get("env_kwargs", {}).get("controller_configs"),
                args.controller_kp,
                args.controller_damping)
            return metadata
        file_utils.get_env_metadata_from_dataset = high_gain_loader

    workspace_cls = hydra.utils.get_class(cfg._target_)
    workspace = workspace_cls(cfg, output_dir=args.output_dir)
    workspace.load_payload(payload, exclude_keys=None, include_keys=None)
    policy = workspace.ema_model if cfg.training.use_ema else workspace.model
    policy.to(torch.device(args.device))
    policy.eval()
    # Keep the trained denoising/prediction horizon intact; only execute a
    # shorter prefix before obtaining the next real observation.
    trained_action_steps = int(policy.n_action_steps)
    policy.n_action_steps = args.execute_actions
    original_predict_action = policy.predict_action
    original_policy_reset = policy.reset
    inference_clock = {"batch": -1, "macro_step": 0, "calls": 0}

    def paired_reset():
        inference_clock["batch"] += 1
        inference_clock["macro_step"] = 0
        return original_policy_reset()

    def paired_predict_action(*a, **kw):
        # Matching simulated macro times share diffusion noise across variants.
        seed = (args.inference_seed + 1000000 * inference_clock["batch"]
                + 1000 * inference_clock["macro_step"])
        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        value = original_predict_action(*a, **kw)
        assert value["action"].shape[1] == args.execute_actions
        inference_clock["macro_step"] += args.execute_actions
        inference_clock["calls"] += 1
        return value

    policy.reset = paired_reset
    policy.predict_action = paired_predict_action

    runner = hydra.utils.instantiate(cfg.task.env_runner, output_dir=args.output_dir)
    # The stock runner logs only max reward.  Capture the per-rollout reward
    # list at the same point where it is collected so we can report actual
    # episode lengths without changing the runner, policy, or rollout count.
    # ``AsyncVectorEnv.call`` returns one list per worker; calls occur in
    # deterministic chunk order, and the evaluator uses n_train=0.
    captured_reward_lists = []
    captured_torque_stats = []
    original_env_call = runner.env.call

    def capture_env_call(name, *call_args, **call_kwargs):
        value = original_env_call(name, *call_args, **call_kwargs)
        if name == "get_attr" and call_args and call_args[0] == "reward":
            captured_reward_lists.append(value)
            if args.undo_torque_limits:
                captured_torque_stats.extend(original_env_call("get_attr", "torque_unclip_stats"))
        return value

    runner.env.call = capture_env_call
    runner_log = runner.run(policy)
    microstep_stats = runner.env.call(
        "get_attr", "adaptive_microstep_stats") if args.adaptive_microsteps else None
    torque_stats = captured_torque_stats if args.undo_torque_limits else None
    gripper_slow_stats = runner.env.call(
        "get_attr", "gripper_slow_stats") if args.gripper_slow_window > 0 else None
    result = {"target_schedule": args.target_schedule, "action_reference_frame": args.action_reference_frame}
    for key, value in runner_log.items():
        if isinstance(value, wandb.sdk.data_types.video.Video):
            result[key] = value._path
        else:
            result[key] = value
    rewards = [value for key, value in result.items()
               if key.startswith("test/sim_max_reward_")]
    result.update({
        "strict_reload": True,
        "checkpoint": str(args.checkpoint),
        "runtime_config_checkpoint": (
            str(args.runtime_config_checkpoint)
            if args.runtime_config_checkpoint is not None else None),
        "num_rollouts_requested": args.num_rollouts,
        "test_start_seed": args.start_seed,
        "num_rollouts_observed": len(rewards),
        "successes": int(sum(rewards)),
        "success_rate": float(sum(rewards) / len(rewards)) if rewards else None,
        "high_gain": bool(args.high_gain),
        "controller_kp": float(args.controller_kp) if args.high_gain else None,
        "controller_damping": (
            float(args.controller_damping) if args.high_gain else None),
        "velocity_feedforward": bool(args.velocity_feedforward),
        "velocity_ff_gain": float(args.velocity_ff_gain),
        "velocity_ff_max_linear": float(args.velocity_ff_max_linear),
        "velocity_ff_max_angular": float(args.velocity_ff_max_angular),
        "velocity_ff_smoothing": float(args.velocity_ff_smoothing),
        "control_frequency_hz": float(args.control_frequency),
        "legacy_base_frame_action_adapter": bool(legacy_base_frame_adapter),
        "adaptive_microsteps": bool(args.adaptive_microsteps),
        "position_safe_step_m": float(args.position_safe_step),
        "rotation_safe_step_rad": float(args.rotation_safe_step),
        "max_substeps": int(args.max_substeps),
        "gripper_speed_scale": float(args.gripper_speed_scale),
        "gripper_slow_window": int(args.gripper_slow_window),
        "gripper_event_threshold": float(args.gripper_event_threshold),
        "undo_torque_limits": bool(args.undo_torque_limits),
        "torque_ctrl_limit": float(args.torque_ctrl_limit),
        "torque_force_limit": float(args.torque_force_limit),
        "execute_actions": args.execute_actions,
        "trained_action_steps": trained_action_steps,
        "policy_prediction_horizon": int(policy.horizon),
        "policy_replan_interval_seconds": args.execute_actions / args.control_frequency,
        "policy_replan_frequency_hz": args.control_frequency / args.execute_actions,
        "inference_seed": args.inference_seed,
        "inference_noise_pairing": "seed42 + batch*1000000 + macro_step*1000",
        "policy_inference_calls": inference_clock["calls"],
        "max_steps": args.max_steps,
    })
    if torque_stats is not None:
        valid_torque = [x for x in torque_stats if x.get("count", 0) > 0]
        result["torque_unclip_worker_stats"] = valid_torque
        totals = {key: sum(x.get(key, 0) for x in valid_torque) for key in (
            "count", "joint_count", "steps_any_stock_clip", "joints_over_stock",
            "force_joint_count", "force_joints_at_limit")}
        result["torque_unclip_totals"] = totals
        result["torque_step_stock_clip_fraction"] = (
            totals["steps_any_stock_clip"] / totals["count"] if totals["count"] else None)
        result["torque_joint_stock_clip_fraction"] = (
            totals["joints_over_stock"] / totals["joint_count"] if totals["joint_count"] else None)
        result["torque_force_limit_fraction"] = (
            totals["force_joints_at_limit"] / totals["force_joint_count"]
            if totals["force_joint_count"] else None)
        result["torque_max_requested_to_stock_ratio"] = max(
            (x.get("max_requested_to_stock_ratio", 0.0) for x in valid_torque), default=None)
        result["torque_mean_requested_to_stock_ratio"] = (
            sum(x.get("sum_requested_to_stock_ratio", 0.0) for x in valid_torque) /
            totals["joint_count"] if totals["joint_count"] else None)
    if gripper_slow_stats is not None:
        valid_slow = [x for x in gripper_slow_stats if x.get("total", 0) > 0]
        slow_total = sum(x["total"] for x in valid_slow)
        slow_count = sum(x["slow"] for x in valid_slow)
        result["gripper_slow_worker_stats"] = valid_slow
        result["gripper_slow_fraction"] = (
            slow_count / slow_total if slow_total else None)
    if microstep_stats is not None:
        valid_stats = [x for x in microstep_stats if x.get("count", 0) > 0]
        total_count = sum(x["count"] for x in valid_stats)
        result["adaptive_microstep_worker_stats"] = valid_stats
        result["adaptive_microstep_total_count"] = int(total_count)
        for key in (
                "mean_substeps", "mean_inner_frequency_hz",
                "mean_final_position_error_m", "mean_final_rotation_error_rad"):
            result[key] = (float(sum(x[key] * x["count"] for x in valid_stats) /
                                 total_count) if total_count else None)
    # Flatten worker/chunk results to the requested rollout count.  The last
    # chunk is padded by the runner, so discard padded workers here.
    episode_steps = []
    first_success_steps = []
    n_envs = int(cfg.task.env_runner.n_envs)
    remaining = int(args.num_rollouts)
    for chunk in captured_reward_lists:
        for rewards_for_env in chunk[:remaining]:
            episode_steps.append(int(len(rewards_for_env)))
            first_success_steps.append(_first_success_step(rewards_for_env))
        remaining -= min(len(chunk), remaining)
        if remaining <= 0:
            break
    if len(episode_steps) != result["num_rollouts_observed"]:
        raise RuntimeError(
            f"Could not align episode lengths: captured={len(episode_steps)} "
            f"observed={result['num_rollouts_observed']} chunks={len(captured_reward_lists)} "
            f"n_envs={n_envs}")
    result["episode_steps"] = episode_steps
    result["first_success_steps"] = first_success_steps
    successful_steps = [step for step in first_success_steps if step is not None]
    result["num_first_success_steps"] = len(successful_steps)
    if successful_steps:
        sorted_successful_steps = sorted(successful_steps)
        result["mean_first_success_step_successes"] = float(
            sum(sorted_successful_steps) / len(sorted_successful_steps))
        result["p50_first_success_step_successes"] = float(
            sorted_successful_steps[len(sorted_successful_steps) // 2])
        result["p95_first_success_step_successes"] = float(
            sorted_successful_steps[min(
                len(sorted_successful_steps) - 1,
                int(0.95 * len(sorted_successful_steps)))]
        )
        successful_seconds = [step / args.control_frequency for step in successful_steps]
        result["mean_first_success_physical_seconds"] = float(np.mean(successful_seconds))
        result["p50_first_success_physical_seconds"] = float(np.median(successful_seconds))
        result["p95_first_success_physical_seconds"] = float(np.percentile(successful_seconds, 95))
    else:
        result["mean_first_success_step_successes"] = None
        result["p50_first_success_step_successes"] = None
        result["p95_first_success_step_successes"] = None
        result["mean_first_success_physical_seconds"] = None
        result["p50_first_success_physical_seconds"] = None
        result["p95_first_success_physical_seconds"] = None
    if episode_steps:
        arr = sorted(episode_steps)
        result["mean_episode_steps"] = float(sum(arr) / len(arr))
        result["p50_episode_steps"] = float(arr[len(arr) // 2])
        result["p95_episode_steps"] = float(arr[min(len(arr) - 1, int(0.95 * len(arr)))])
    (args.output_dir / "eval_log.json").write_text(
        json.dumps(result, indent=2, sort_keys=True) + "\n")
    print("EVAL_COMPLETE", json.dumps({
        "successes": result["successes"],
        "rollouts": len(rewards),
        "success_rate": result["success_rate"],
        "strict_reload": True,
        "high_gain": result["high_gain"],
        "controller_kp": result["controller_kp"],
        "controller_damping": result["controller_damping"],
        "mean_first_success_step_successes": result[
            "mean_first_success_step_successes"],
    }, sort_keys=True), flush=True)


if __name__ == "__main__":
    main()
