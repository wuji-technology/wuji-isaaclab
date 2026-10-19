# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Wuji Technology Co., Ltd.

from __future__ import annotations

import torch
from isaaclab.assets import Articulation, RigidObject
from isaaclab.managers import SceneEntityCfg
from isaaclab.utils.math import (
    combine_frame_transforms,
    matrix_from_quat,
    quat_apply_inverse,
    quat_inv,
    quat_mul,
    random_orientation,
)

from wuji_isaaclab.tasks.reorient.config.wuji_hand2.hand2_constants import (
    HAND2_BODY_USD_NAMES,
    HAND2_TAG_IN_MOUNT_POS,
    HAND2_TAG_IN_MOUNT_QUAT,
)
from wuji_isaaclab.tasks.reorient.sync_free import device_constant, device_index

from .runtime_state import get_reorient_runtime_state

PALM_BODY_USD_NAME = HAND2_BODY_USD_NAMES["right_palm_link"]
MOUNT_BODY_USD_NAME = HAND2_BODY_USD_NAMES["right_vendor_mount"]

_DEFAULT_ROBOT_CFG = SceneEntityCfg("robot")
_DEFAULT_OBJECT_CFG = SceneEntityCfg("object")
_DEFAULT_PALM_CFG = SceneEntityCfg("robot", body_names=(PALM_BODY_USD_NAME,))
_DEFAULT_MOUNT_CFG = SceneEntityCfg("robot", body_names=(MOUNT_BODY_USD_NAME,))


def resolve_body_ids(robot: Articulation, cfg: SceneEntityCfg) -> list[int]:
    """Body indices from a SceneEntityCfg; default kwarg cfgs are never resolved by the manager."""
    body_ids = cfg.body_ids
    if isinstance(body_ids, slice):
        resolved, _ = robot.find_bodies(cfg.body_names)
        if not resolved:
            raise ValueError(f"reorient observations: no body matched {cfg.body_names!r} on entity '{cfg.name}'.")
        return resolved
    return list(body_ids)


def tag_pose_w(robot: Articulation, mount_body_id: int) -> tuple[torch.Tensor, torch.Tensor]:
    """World pose of the wrist tag: mount body pose composed with the fixed tag offset.

    The USD has no tag site, so the offset constants are applied to the mount body pose.
    """
    mount_pose = robot.data.body_link_pose_w[:, mount_body_id]
    offset_pos = device_constant(HAND2_TAG_IN_MOUNT_POS, mount_pose.device, mount_pose.dtype)
    offset_quat = device_constant(HAND2_TAG_IN_MOUNT_QUAT, mount_pose.device, mount_pose.dtype)
    return combine_frame_transforms(
        mount_pose[:, :3],
        mount_pose[:, 3:7],
        offset_pos.expand(mount_pose.shape[0], 3),
        offset_quat.expand(mount_pose.shape[0], 4),
    )


def _soft_limit_normalized(joint_pos: torch.Tensor, soft_limits: torch.Tensor) -> torch.Tensor:
    center = 0.5 * (soft_limits[..., 0] + soft_limits[..., 1])
    half_range = 0.5 * (soft_limits[..., 1] - soft_limits[..., 0])
    return ((joint_pos - center) / (half_range + 1e-6)).clamp(-1.0, 1.0)


def joint_pos_limit_normalized(env, asset_cfg: SceneEntityCfg = _DEFAULT_ROBOT_CFG) -> torch.Tensor:
    """``isaaclab.envs.mdp.joint_pos_limit_normalized`` plus a clamp to [-1, 1] and 1e-6 added to the half range."""
    asset: Articulation = env.scene[asset_cfg.name]
    joint_ids = device_index(asset_cfg.joint_ids, asset.data.joint_pos.device)
    return _soft_limit_normalized(asset.data.joint_pos[:, joint_ids], asset.data.soft_joint_pos_limits[:, joint_ids])


def joint_pos_rel(env, asset_cfg: SceneEntityCfg = _DEFAULT_ROBOT_CFG) -> torch.Tensor:
    """``isaaclab.envs.mdp.joint_pos_rel`` indexing through a cached device index."""
    asset: Articulation = env.scene[asset_cfg.name]
    joint_ids = device_index(asset_cfg.joint_ids, asset.data.joint_pos.device)
    return asset.data.joint_pos[:, joint_ids] - asset.data.default_joint_pos[:, joint_ids]


def joint_vel_rel(env, asset_cfg: SceneEntityCfg = _DEFAULT_ROBOT_CFG) -> torch.Tensor:
    """``isaaclab.envs.mdp.joint_vel_rel`` indexing through a cached device index."""
    asset: Articulation = env.scene[asset_cfg.name]
    joint_ids = device_index(asset_cfg.joint_ids, asset.data.joint_vel.device)
    return asset.data.joint_vel[:, joint_ids] - asset.data.default_joint_vel[:, joint_ids]


def joint_pos_target_error(env, asset_cfg: SceneEntityCfg = _DEFAULT_ROBOT_CFG) -> torch.Tensor:
    asset: Articulation = env.scene[asset_cfg.name]
    joint_ids = device_index(asset_cfg.joint_ids, asset.data.joint_pos.device)
    soft_limits = asset.data.soft_joint_pos_limits[:, joint_ids]
    normalized_pos = _soft_limit_normalized(asset.data.joint_pos[:, joint_ids], soft_limits)

    term = env.action_manager.get_term("joint_pos")
    # processed_actions is in the action term's joint order (deploy order), which need not be PhysX order.
    target_full = torch.zeros_like(asset.data.joint_pos)
    target_full[:, device_index(term.joint_ids, target_full.device)] = term.processed_actions
    normalized_target = _soft_limit_normalized(target_full[:, joint_ids], soft_limits)

    return normalized_pos - normalized_target


def cube_pos_in_tag(
    env,
    object_cfg: SceneEntityCfg = _DEFAULT_OBJECT_CFG,
    mount_cfg: SceneEntityCfg = _DEFAULT_MOUNT_CFG,
    injection_prob: float = 0.0,
) -> torch.Tensor:
    """Cube root position expressed in the tag frame; ``injection_prob`` replaces whole frames with noise
    to mimic lost tag detections."""
    obj: RigidObject = env.scene[object_cfg.name]
    robot: Articulation = env.scene[mount_cfg.name]
    tag_pos_w, tag_quat_w = tag_pose_w(robot, resolve_body_ids(robot, mount_cfg)[0])

    cube_pos_tag = quat_apply_inverse(tag_quat_w, obj.data.root_link_pos_w - tag_pos_w)

    if injection_prob > 0:
        n = cube_pos_tag.shape[0]
        mask = torch.rand(n, 1, device=cube_pos_tag.device) < injection_prob
        rand_pos = torch.empty_like(cube_pos_tag).uniform_(-0.5, 0.5)
        cube_pos_tag = torch.where(mask, rand_pos, cube_pos_tag)

    return cube_pos_tag


def goal_rot_err_6d(
    env,
    command_name: str,
    object_cfg: SceneEntityCfg = _DEFAULT_OBJECT_CFG,
    mount_cfg: SceneEntityCfg = _DEFAULT_MOUNT_CFG,
    injection_prob: float = 0.0,
) -> torch.Tensor:
    """6D rotation error in tag frame: ``mat(cube_tag * goal_tag^-1)[3:9]``."""
    command = env.command_manager.get_term(command_name)
    obj: RigidObject = env.scene[object_cfg.name]
    robot: Articulation = env.scene[mount_cfg.name]
    _, tag_quat_w = tag_pose_w(robot, resolve_body_ids(robot, mount_cfg)[0])

    tag_quat_inv = quat_inv(tag_quat_w)
    cube_in_tag = quat_mul(tag_quat_inv, obj.data.root_link_quat_w)
    goal_in_tag = quat_mul(tag_quat_inv, command.goal_quat)
    q_err_tag = quat_mul(cube_in_tag, quat_inv(goal_in_tag))

    rot = matrix_from_quat(q_err_tag)
    ori_error = rot.reshape(*rot.shape[:-2], 9)[..., 3:]

    if injection_prob > 0:
        n = ori_error.shape[0]
        mask = torch.rand(n, 1, device=ori_error.device) < injection_prob
        rand_rot = matrix_from_quat(random_orientation(n, str(ori_error.device)))
        rand_error = rand_rot.reshape(*rand_rot.shape[:-2], 9)[..., 3:]
        ori_error = torch.where(mask, rand_error, ori_error)

    return ori_error


def palm_rot_6d_w(env, asset_cfg: SceneEntityCfg = _DEFAULT_PALM_CFG) -> torch.Tensor:
    """Palm orientation as 6D rotation in world frame."""
    asset: Articulation = env.scene[asset_cfg.name]
    palm_quat_w = asset.data.body_link_quat_w[:, resolve_body_ids(asset, asset_cfg)[0]]
    rot = matrix_from_quat(palm_quat_w)
    return rot.reshape(*rot.shape[:-2], 9)[..., 3:]


def previous_raw_action(env) -> torch.Tensor:
    """Action before the latest one: observations are computed after the step, when ``prev_action`` holds the
    second-to-last action. The deploy side builds its history the same way; ``last_action`` is not equivalent."""
    return env.action_manager.prev_action


def command_state_progress(env, command_name: str = "reorient_command") -> torch.Tensor:
    command = env.command_manager.get_term(command_name)
    hold_progress = command.hold_counter.float() / max(command.cfg.success_hold_steps, 1)
    window_progress = command.reward_window_timer.float() / max(command.cfg.goal_switch_delay, 1)
    episode_progress = env.episode_length_buf.float() / env.max_episode_length
    goal_count = command.goal_reach_count.float()
    return torch.stack([hold_progress, window_progress, episode_progress, goal_count], dim=-1)


def cage_counter_progress(env, max_outside_steps: int = 10) -> torch.Tensor:
    from .cage import read_cage_penalty_counter

    counter = read_cage_penalty_counter(env)
    if counter is None:
        return torch.zeros((env.num_envs, 1), device=env.device)
    return (counter.float() / max(max_outside_steps, 1)).clamp(max=1.0).unsqueeze(-1)


def perturbation_direction(env) -> torch.Tensor:
    return get_reorient_runtime_state(env).pert_force_dir


def perturbation_velocity(env) -> torch.Tensor:
    return get_reorient_runtime_state(env).pert_velocity_cache


def root_lin_vel_w(env, asset_cfg: SceneEntityCfg = _DEFAULT_OBJECT_CFG) -> torch.Tensor:
    """``isaaclab.envs.mdp.root_lin_vel_w`` defaulting to the object and reading the root link (not COM) velocity."""
    asset: RigidObject = env.scene[asset_cfg.name]
    return asset.data.root_link_lin_vel_w


def root_ang_vel_w(env, asset_cfg: SceneEntityCfg = _DEFAULT_OBJECT_CFG) -> torch.Tensor:
    """``isaaclab.envs.mdp.root_ang_vel_w`` defaulting to the object instead of the robot."""
    asset: RigidObject = env.scene[asset_cfg.name]
    return asset.data.root_link_ang_vel_w


def body_pos_rel(
    env,
    asset_cfg: SceneEntityCfg = _DEFAULT_ROBOT_CFG,
    offset: tuple[float, float, float] = (0.0, 0.0, 0.5),
    scale: float = 1.0,
) -> torch.Tensor:
    asset: Articulation = env.scene[asset_cfg.name]
    body_link_pos_w = asset.data.body_link_pos_w
    body_pos_w = body_link_pos_w[:, device_index(asset_cfg.body_ids, body_link_pos_w.device)]
    offset_tensor = device_constant(offset, body_pos_w.device, body_pos_w.dtype)
    return ((body_pos_w - env.scene.env_origins.unsqueeze(1) - offset_tensor) * scale).flatten(start_dim=1)


def dr_params_privileged(env, robot_cfg: SceneEntityCfg = _DEFAULT_ROBOT_CFG) -> torch.Tensor:
    """Current/default ratios: friction, cube mass, kp, kd, joint damping, cube size.

    Friction, cube mass and cube size have no per-env readable default in PhysX, so they are read from the runtime
    state: friction is written by ``ReorientEnv.load_managers``, cube mass and size by the randomization events.
    ``kd`` is the drive damping that the ``pd_gains`` event randomizes; the joint-damping entry is a constant 1.
    """
    robot: Articulation = env.scene[robot_cfg.name]
    state = get_reorient_runtime_state(env)
    joint_ids = device_index(robot_cfg.joint_ids, robot.data.joint_stiffness.device)

    kp_ratio = (
        robot.data.joint_stiffness[:, joint_ids] / robot.data.default_joint_stiffness[:, joint_ids].clamp_min(1e-8)
    ).mean(dim=-1)
    kd_ratio = (
        robot.data.joint_damping[:, joint_ids] / robot.data.default_joint_damping[:, joint_ids].clamp_min(1e-8)
    ).mean(dim=-1)

    return torch.stack(
        [
            state.dr_friction_ratio,
            state.dr_cube_mass_ratio,
            kp_ratio,
            kd_ratio,
            torch.ones_like(kp_ratio),
            state.dr_cube_size_ratio,
        ],
        dim=-1,
    )
