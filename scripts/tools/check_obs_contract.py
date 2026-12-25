# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Wuji Technology Co., Ltd.

"""Export a deterministic Play-mode observation trace for deployment-contract checking."""

from __future__ import annotations

import argparse
import json
import os
import sys
import traceback
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
DATE_TAG = datetime.now().strftime("%Y%m%d-%H%M%S")
DEFAULT_OUTPUT = REPO_ROOT / "artifacts" / f"hand2-observation-contract-{DATE_TAG}" / f"observations-{DATE_TAG}.npz"


def _parse_args() -> argparse.Namespace:
    from isaaclab.app import AppLauncher

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--num_envs", type=int, default=16)
    parser.add_argument("--steps", type=int, default=60)
    parser.add_argument("--seed", type=int, default=42)
    AppLauncher.add_app_launcher_args(parser)
    args = parser.parse_args()
    args.headless = True
    return args


def _tensor_numpy(value: Any, *, dtype: np.dtype | None = np.float64) -> np.ndarray:
    if hasattr(value, "detach"):
        value = value.detach().cpu().numpy()
    array = np.asarray(value)
    if dtype is not None:
        array = array.astype(dtype, copy=False)
    return array.copy()


def _policy_observation(observation: Any) -> Any:
    if isinstance(observation, dict):
        return observation["policy"]
    if hasattr(observation, "get"):
        value = observation.get("policy")
        if value is not None:
            return value
    return observation


def _snapshot(env: Any) -> dict[str, np.ndarray]:
    from isaaclab.utils.math import matrix_from_quat, quat_apply_inverse, quat_inv, quat_mul

    from wuji_isaaclab.tasks.reorient import mdp

    robot = env.scene["robot"]
    cube = env.scene["object"]
    action_term = env.action_manager.get_term("joint_pos")
    joint_ids = action_term.joint_ids
    mount_id = int(env.command_manager.get_term("reorient_command").mount_body_id)
    command = env.command_manager.get_term("reorient_command")

    joint_pos = robot.data.joint_pos[:, joint_ids]
    joint_vel = robot.data.joint_vel[:, joint_ids]
    soft_limits = robot.data.soft_joint_pos_limits[:, joint_ids]
    soft_center = 0.5 * (soft_limits[..., 0] + soft_limits[..., 1])
    soft_half_range = 0.5 * (soft_limits[..., 1] - soft_limits[..., 0])
    joint_pos_norm = ((joint_pos - soft_center) / (soft_half_range + 1e-6)).clamp(-1.0, 1.0)
    target = action_term.processed_actions
    target_norm = ((target - soft_center) / (soft_half_range + 1e-6)).clamp(-1.0, 1.0)
    qpos_error = joint_pos_norm - target_norm

    tag_pos, tag_quat = mdp.tag_pose_w(robot, mount_id)
    cube_pos_w = cube.data.root_link_pos_w
    cube_quat_w = cube.data.root_link_quat_w
    cube_pos_tag = quat_apply_inverse(tag_quat, cube_pos_w - tag_pos)
    cube_quat_tag = quat_mul(quat_inv(tag_quat), cube_quat_w)
    goal_quat_w = command.goal_quat
    goal_quat_tag = quat_mul(quat_inv(tag_quat), goal_quat_w)
    cube_ori_error = matrix_from_quat(quat_mul(cube_quat_tag, quat_inv(goal_quat_tag))).reshape(-1, 9)[..., 3:]
    mount_pose_w = robot.data.body_link_pose_w[:, mount_id]
    cube_linvel_w = cube.data.root_link_lin_vel_w
    cube_angvel_w = cube.data.root_link_ang_vel_w

    return {
        "joint_pos": _tensor_numpy(joint_pos),
        "joint_vel": _tensor_numpy(joint_vel),
        "soft_lower": _tensor_numpy(soft_limits[..., 0]),
        "soft_upper": _tensor_numpy(soft_limits[..., 1]),
        "joint_pos_normalized": _tensor_numpy(joint_pos_norm),
        "processed_action": _tensor_numpy(target),
        "raw_action": _tensor_numpy(env.action_manager.action),
        "prev_raw_action": _tensor_numpy(env.action_manager.prev_action),
        "cube_pos_w": _tensor_numpy(cube_pos_w),
        "cube_quat_w": _tensor_numpy(cube_quat_w),
        "cube_linvel_w": _tensor_numpy(cube_linvel_w),
        "cube_angvel_w": _tensor_numpy(cube_angvel_w),
        "mount_pose_w": _tensor_numpy(mount_pose_w),
        "tag_pos_w": _tensor_numpy(tag_pos),
        "tag_quat_w": _tensor_numpy(tag_quat),
        "cube_pos_tag": _tensor_numpy(cube_pos_tag),
        "cube_quat_tag": _tensor_numpy(cube_quat_tag),
        "goal_quat_w": _tensor_numpy(goal_quat_w),
        "goal_quat_tag": _tensor_numpy(goal_quat_tag),
        "noisy_joint_angles": _tensor_numpy(joint_pos_norm),
        "qpos_error": _tensor_numpy(qpos_error),
        "cube_ori_error": _tensor_numpy(cube_ori_error),
        "action_history": _tensor_numpy(env.action_manager.prev_action),
        "env_origins": _tensor_numpy(env.scene.env_origins),
    }


def _configure_play_cfg(num_envs: int):
    from wuji_isaaclab.tasks.reorient.config.wuji_hand2.env_cfg import WujiHand2ReorientEnvCfg_PLAY

    cfg = WujiHand2ReorientEnvCfg_PLAY()
    cfg.scene.num_envs = num_envs
    cfg.observations.policy.enable_corruption = False
    cfg.observations.policy.cube_pos_in_tag.params["injection_prob"] = 0.0
    cfg.observations.policy.cube_ori_error.params["injection_prob"] = 0.0
    return cfg


def main() -> None:
    args = _parse_args()
    if args.num_envs <= 0 or args.steps <= 0:
        raise ValueError("--num_envs and --steps must be positive")

    from isaaclab.app import AppLauncher

    launch_args = vars(args).copy()
    launch_args.pop("output", None)
    launch_args.pop("num_envs", None)
    launch_args.pop("steps", None)
    launch_args.pop("seed", None)
    app_launcher = AppLauncher(argparse.Namespace(**launch_args))
    simulation_app = app_launcher.app

    env = None
    try:
        import gymnasium as gym
        import isaaclab.sim as sim_utils
        import torch

        import wuji_isaaclab.tasks  # noqa: F401

        torch.manual_seed(args.seed)
        np_rng = np.random.default_rng(args.seed)
        cfg = _configure_play_cfg(args.num_envs)
        cfg.seed = args.seed
        env = gym.make("Wuji-Hand2-Reorient-Play-v0", cfg=cfg)
        base_env = env.unwrapped
        reset_result = base_env.reset(seed=args.seed)
        if not isinstance(reset_result, tuple) or len(reset_result) != 2:
            raise RuntimeError(f"unexpected reset result type: {type(reset_result)!r}")
        initial_snapshot = _snapshot(base_env)

        observations: list[np.ndarray] = []
        snapshots: dict[str, list[np.ndarray]] = {}
        reset_terminated: list[np.ndarray] = []
        reset_time_outs: list[np.ndarray] = []
        actions: list[np.ndarray] = []

        for _ in range(args.steps):
            action = np_rng.uniform(-1.0, 1.0, size=(args.num_envs, 20)).astype(np.float32)
            action_tensor = torch.as_tensor(action, device=base_env.device)
            step_result = base_env.step(action_tensor)
            if not isinstance(step_result, tuple) or len(step_result) != 5:
                raise RuntimeError(
                    f"unexpected step result length: {len(step_result) if isinstance(step_result, tuple) else 'n/a'}"
                )
            obs, _, terminated, time_outs, _ = step_result
            policy_obs = _tensor_numpy(_policy_observation(obs))
            if policy_obs.ndim != 2 or policy_obs.shape != (args.num_envs, 207):
                raise RuntimeError(f"policy observation shape is {policy_obs.shape}, expected {(args.num_envs, 207)}")
            observations.append(policy_obs)
            actions.append(action.astype(np.float64))
            reset_terminated.append(_tensor_numpy(terminated, dtype=np.bool_))
            reset_time_outs.append(_tensor_numpy(time_outs, dtype=np.bool_))
            current = _snapshot(base_env)
            for name, value in current.items():
                snapshots.setdefault(name, []).append(value)

        payload = {
            **{f"initial_{name}": value for name, value in initial_snapshot.items()},
            "policy_obs": np.stack(observations),
            "actions": np.stack(actions),
            "reset_terminated": np.stack(reset_terminated),
            "reset_time_outs": np.stack(reset_time_outs),
            **{name: np.stack(values) for name, values in snapshots.items()},
            "step_index": np.arange(1, args.steps + 1, dtype=np.int64),
            "seed": np.asarray(args.seed, dtype=np.int64),
            "num_envs": np.asarray(args.num_envs, dtype=np.int64),
            "steps": np.asarray(args.steps, dtype=np.int64),
            "step_dt": np.asarray(float(base_env.step_dt), dtype=np.float64),
            "physics_dt": np.asarray(float(base_env.physics_dt), dtype=np.float64),
            "decimation": np.asarray(int(base_env.cfg.decimation), dtype=np.int64),
            "action_scale": np.asarray(
                float(base_env.action_manager.get_term("joint_pos")._action_scale), dtype=np.float64
            ),
            "ema_alpha": np.asarray(float(base_env.action_manager.get_term("joint_pos")._ema_alpha), dtype=np.float64),
            "warmup_steps": np.asarray(int(base_env.action_manager.get_term("joint_pos").warmup_steps), dtype=np.int64),
            "warmup_time_s": np.asarray(
                float(base_env.action_manager.get_term("joint_pos")._warmup_time_s), dtype=np.float64
            ),
            "metadata_json": np.asarray(
                json.dumps(
                    {
                        "task": "Wuji-Hand2-Reorient-Play-v0",
                        "noise_and_detection_injection": "explicitly disabled",
                        "deployment_inputs": [
                            "joint_pos",
                            "processed_action",
                            "prev_raw_action",
                            "cube_pos_tag",
                            "cube_quat_tag",
                            "goal_quat_tag",
                            "reset_terminated",
                            "reset_time_outs",
                        ],
                        "history_layout": "term-major; oldest-to-newest",
                    },
                    sort_keys=True,
                )
            ),
        }
        args.output.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(args.output, **payload)
        print(
            f"[obs-contract] wrote {args.output} "
            f"shape={payload['policy_obs'].shape} dtype={payload['policy_obs'].dtype}",
            flush=True,
        )
        print(
            f"[obs-contract] step_dt={payload['step_dt'].item():.9g} warmup_steps={payload['warmup_steps'].item()} "
            f"terminated={int(payload['reset_terminated'].sum())} timeouts={int(payload['reset_time_outs'].sum())}",
            flush=True,
        )
        sys.stdout.flush()
        sys.stderr.flush()
    finally:
        if env is not None:
            try:
                env.close()
            except Exception:
                pass
        sim_utils.SimulationContext.clear_instance()
        simulation_app.close()


if __name__ == "__main__":
    try:
        main()
    except Exception:
        traceback.print_exc()
        sys.stdout.flush()
        sys.stderr.flush()
        os._exit(1)
