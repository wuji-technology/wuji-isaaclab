# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Wuji Technology Co., Ltd.

from __future__ import annotations

import math
from collections.abc import Sequence
from typing import TYPE_CHECKING

import torch
from isaaclab.assets import Articulation, RigidObject
from isaaclab.managers import SceneEntityCfg
from isaaclab.utils.math import quat_apply, quat_from_euler_xyz, quat_mul, sample_uniform

from wuji_isaaclab.tasks.reorient.mdp.runtime_state import get_reorient_runtime_state
from wuji_isaaclab.tasks.reorient.sync_free import device_constant, fill_rows

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedEnv

_DEFAULT_ROBOT_CFG = SceneEntityCfg("robot")
_DEFAULT_OBJECT_CFG = SceneEntityCfg("object")
_POSE_KEYS = ("x", "y", "z", "roll", "pitch", "yaw")


def resolve_env_ids(env: ManagerBasedEnv, env_ids: Sequence[int] | slice | torch.Tensor | None) -> torch.Tensor:
    # The event manager passes ``slice(None)`` for "all environments" in reset mode and ``None`` in the other modes.
    if env_ids is None or isinstance(env_ids, slice):
        return torch.arange(env.num_envs, device=env.device, dtype=torch.long)[env_ids or slice(None)]
    return torch.as_tensor(env_ids, device=env.device, dtype=torch.long).reshape(-1)


def random_quat_uniform(n: int, device: torch.device | str = "cpu") -> torch.Tensor:
    """Sample *n* quaternions uniformly on SO(3) using Shoemake's method.

    Returns:
        Quaternions in (w, x, y, z) convention.
    """
    u1, u2, u3 = torch.rand(3, n, device=device)
    sqrt1 = torch.sqrt(1.0 - u1)
    sqrt_u1 = torch.sqrt(u1)
    a = 2.0 * math.pi * u2
    b = 2.0 * math.pi * u3
    w = sqrt1 * torch.sin(a)
    x = sqrt1 * torch.cos(a)
    y = sqrt_u1 * torch.sin(b)
    z = sqrt_u1 * torch.cos(b)
    return torch.stack([w, x, y, z], dim=-1)


def reset_root_pose_about_world_axes(
    env: ManagerBasedEnv,
    env_ids: torch.Tensor | None,
    pose_range: dict[str, tuple[float, float]],
    pivot_in_root: tuple[float, float, float] = (0.0, 0.0, 0.0),
    asset_cfg: SceneEntityCfg = _DEFAULT_ROBOT_CFG,
) -> None:
    """Reset a fixed-base root by world-frame rotations about a root-frame pivot.

    Wuji Hand 2's root (the vendor mount) maps local Y onto world Z, so a right-multiplied local pitch
    (``reset_root_state_uniform``) would spin around the palm normal instead of tilting it.
    """
    unknown = pose_range.keys() - _POSE_KEYS
    if unknown:
        raise ValueError(f"Unknown pose_range keys: {sorted(unknown)}")

    asset: Articulation = env.scene[asset_cfg.name]
    if not asset.is_fixed_base:
        raise ValueError(f"World-axis reset requires a fixed-base articulation: {asset_cfg.name}")

    env_ids = resolve_env_ids(env, env_ids)
    if env_ids.numel() == 0:
        return
    default_state = asset.data.default_root_state[env_ids]
    ranges = device_constant([pose_range.get(key, (0.0, 0.0)) for key in _POSE_KEYS], env.device)
    sampled = sample_uniform(ranges[:, 0], ranges[:, 1], (len(env_ids), 6), env.device)
    delta = quat_from_euler_xyz(sampled[:, 3], sampled[:, 4], sampled[:, 5])
    root_pos, root_quat = default_state[:, :3], default_state[:, 3:7]
    pivot = device_constant(pivot_in_root, env.device, root_pos.dtype)
    center = root_pos + quat_apply(root_quat, pivot.expand_as(root_pos))
    positions = center + quat_apply(delta, root_pos - center) + sampled[:, :3] + env.scene.env_origins[env_ids]
    orientations = quat_mul(delta, root_quat)
    asset.write_root_pose_to_sim(torch.cat((positions, orientations), dim=-1), env_ids=env_ids)


def reset_object_orientation(
    env: ManagerBasedEnv,
    env_ids: torch.Tensor | None,
    pos_noise: float = 0.01,
    asset_cfg: SceneEntityCfg = _DEFAULT_OBJECT_CFG,
) -> None:
    env_ids = resolve_env_ids(env, env_ids)
    if env_ids.numel() == 0:
        return

    asset: RigidObject = env.scene[asset_cfg.name]
    default_state = asset.data.default_root_state[env_ids].clone()

    default_state[:, 3:7] = random_quat_uniform(env_ids.numel(), env.device)

    positions = default_state[:, :3] + env.scene.env_origins[env_ids]
    if pos_noise > 0.0:
        positions += (torch.rand(env_ids.numel(), 3, device=env.device) * 2.0 - 1.0) * pos_noise

    default_state[:, 7:] = 0.0

    pose = torch.cat([positions, default_state[:, 3:7]], dim=-1)
    asset.write_root_link_pose_to_sim(pose, env_ids=env_ids)
    asset.write_root_link_velocity_to_sim(default_state[:, 7:], env_ids=env_ids)


def reset_disturbance_caches(env: ManagerBasedEnv, env_ids: torch.Tensor | None) -> None:
    env_ids = resolve_env_ids(env, env_ids)
    if env_ids.numel() == 0:
        return

    state = get_reorient_runtime_state(env)
    fill_rows(state.pert_force_dir, env_ids, 0.0)
    fill_rows(state.pert_velocity_cache, env_ids, 0.0)
