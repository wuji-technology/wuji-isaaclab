# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Wuji Technology Co., Ltd.

from __future__ import annotations

from typing import TYPE_CHECKING

import torch
from isaaclab.managers import SceneEntityCfg

from .cage import cage_drop, read_cage_penalty_counter, update_cage_penalty_counter

if TYPE_CHECKING:
    from isaaclab.assets import Articulation, RigidObject
    from isaaclab.envs import ManagerBasedRLEnv

__all__ = [
    "cage_drop",
    "nan_guard",
    "read_cage_penalty_counter",
    "update_cage_penalty_counter",
]


def nan_guard(
    env: ManagerBasedRLEnv,
    robot_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
    object_cfg: SceneEntityCfg = SceneEntityCfg("object"),
) -> torch.Tensor:
    """True for envs whose joint state or cube root state holds a NaN/Inf.

    PhysX raises no divergence flag, so the joint positions/velocities and the cube's 13-dim root state are
    checked directly. Only the offending envs
    terminate, so one blown-up env resets instead of poisoning the whole rollout.
    """
    robot: Articulation = env.scene[robot_cfg.name]
    obj: RigidObject = env.scene[object_cfg.name]
    bad_joint = ~torch.isfinite(robot.data.joint_pos).all(dim=-1) | ~torch.isfinite(robot.data.joint_vel).all(dim=-1)
    bad_object = ~torch.isfinite(obj.data.root_state_w).all(dim=-1)
    return bad_joint | bad_object
