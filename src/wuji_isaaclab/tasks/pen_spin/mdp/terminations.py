# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Wuji Technology Co., Ltd.

from __future__ import annotations

import math
from typing import TYPE_CHECKING

import torch
from isaaclab.managers import SceneEntityCfg

from .observations import object_position_error, object_shaft_direction_error

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedRLEnv

_ROBOT = SceneEntityCfg("robot")
_OBJECT = SceneEntityCfg("object")


def object_position_error_exceeded(
    env: ManagerBasedRLEnv,
    robot_cfg: SceneEntityCfg = _ROBOT,
    object_cfg: SceneEntityCfg = _OBJECT,
    command_name: str = "motion",
    threshold: float = 0.05,
) -> torch.Tensor:
    error = object_position_error(env, robot_cfg, object_cfg, command_name)
    return torch.linalg.norm(error, dim=-1) > threshold


def object_shaft_direction_error_exceeded(
    env: ManagerBasedRLEnv,
    robot_cfg: SceneEntityCfg = _ROBOT,
    object_cfg: SceneEntityCfg = _OBJECT,
    command_name: str = "motion",
    threshold_deg: float = 60.0,
) -> torch.Tensor:
    """Shaft direction only; roll about the shaft is not checked."""
    error = object_shaft_direction_error(env, robot_cfg, object_cfg, command_name)
    return error.squeeze(-1) >= math.radians(threshold_deg)


def numerical_instability(
    env: ManagerBasedRLEnv,
    object_cfg: SceneEntityCfg = _OBJECT,
    max_pos: float = 3.0,
    max_vel: float = 80.0,
) -> torch.Tensor:
    robot = env.scene["robot"]
    obj = env.scene[object_cfg.name]
    local_pos = obj.data.root_link_pos_w - env.scene.env_origins
    return (
        (local_pos.abs() > max_pos).any(-1)
        | (obj.data.root_link_lin_vel_w.abs() > max_vel).any(-1)
        | (robot.data.joint_vel.abs() > max_vel).any(-1)
        | ~torch.isfinite(local_pos).all(-1)
        | ~torch.isfinite(obj.data.root_link_quat_w).all(-1)
        | ~torch.isfinite(obj.data.root_link_lin_vel_w).all(-1)
        | ~torch.isfinite(obj.data.root_link_ang_vel_w).all(-1)
        | ~torch.isfinite(robot.data.joint_pos).all(-1)
        | ~torch.isfinite(robot.data.joint_vel).all(-1)
    )


def reference_end(env: ManagerBasedRLEnv, command_name: str = "motion") -> torch.Tensor:
    motion = env.command_manager.get_term(command_name)
    return motion.time_steps + 1 >= motion.trajectory_lengths


__all__ = [
    "numerical_instability",
    "object_position_error_exceeded",
    "object_shaft_direction_error_exceeded",
    "reference_end",
]
