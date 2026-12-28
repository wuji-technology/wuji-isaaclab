# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Wuji Technology Co., Ltd.

"""Isaac Lab 2.3.2 has no metrics manager, so the env subclass drives :class:`PenSpinMetrics` directly."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from functools import partial
from typing import TYPE_CHECKING

import torch
from isaaclab.managers import SceneEntityCfg

from wuji_isaaclab.tasks.pen_spin.constants import finger_joint_usd_names

from .observations import ROBOT, object_position_error, object_shaft_direction_error

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedRLEnv

METRIC_LOG_PREFIX = "Episode_Metrics/"


def object_pos_tracking_error_cm(
    env: ManagerBasedRLEnv, command_name: str = "motion", robot_cfg: SceneEntityCfg = ROBOT
) -> torch.Tensor:
    return torch.linalg.norm(object_position_error(env, robot_cfg=robot_cfg, command_name=command_name), dim=-1) * 100.0


def object_ori_tracking_error_deg(
    env: ManagerBasedRLEnv, command_name: str = "motion", robot_cfg: SceneEntityCfg = ROBOT
) -> torch.Tensor:
    return torch.rad2deg(object_shaft_direction_error(env, robot_cfg=robot_cfg, command_name=command_name).squeeze(-1))


def joint_vel_rms(env: ManagerBasedRLEnv, joint_cfg: SceneEntityCfg) -> torch.Tensor:
    vel = env.scene[joint_cfg.name].data.joint_vel[:, joint_cfg.joint_ids]
    return vel.square().mean(dim=-1).sqrt()


def joint_acc_rms(env: ManagerBasedRLEnv, joint_cfg: SceneEntityCfg) -> torch.Tensor:
    acc = env.scene[joint_cfg.name].data.joint_acc[:, joint_cfg.joint_ids]
    return acc.square().mean(dim=-1).sqrt()


def actuator_saturation_share(env: ManagerBasedRLEnv, asset_cfg: SceneEntityCfg) -> torch.Tensor:
    asset = env.scene[asset_cfg.name]
    torque = asset.data.applied_torque[:, asset_cfg.joint_ids].abs()
    limits = asset.data.joint_effort_limits[:, asset_cfg.joint_ids]
    return (torque >= 0.98 * limits).float().mean(dim=-1)


def action_rate_l2(env: ManagerBasedRLEnv, action_name: str = "joint_pos") -> torch.Tensor:
    term = env.action_manager.get_term(action_name)
    delta = term.raw_actions - term.prev_raw_actions
    return torch.sum(delta * delta, dim=-1)


def action_acc_l2(env: ManagerBasedRLEnv, action_name: str = "joint_pos") -> torch.Tensor:
    term = env.action_manager.get_term(action_name)
    acc = term.raw_actions - 2.0 * term.prev_raw_actions + term.prev_prev_raw_actions
    return torch.sum(acc * acc, dim=-1)


def build_metric_terms(env: ManagerBasedRLEnv) -> dict[str, Callable[[ManagerBasedRLEnv], torch.Tensor]]:
    palm = SceneEntityCfg("robot", body_names=["r_wrist"], preserve_order=True)
    joints = SceneEntityCfg("robot", joint_names=list(finger_joint_usd_names()), preserve_order=True)
    palm.resolve(env.scene)
    joints.resolve(env.scene)
    return {
        "object_pos_tracking_error_cm": partial(object_pos_tracking_error_cm, robot_cfg=palm),
        "object_ori_tracking_error_deg": partial(object_ori_tracking_error_deg, robot_cfg=palm),
        "action_rate_sq": action_rate_l2,
        "action_acc_sq": action_acc_l2,
        "joint_vel_rms_rad_s": partial(joint_vel_rms, joint_cfg=joints),
        "joint_acc_rms_rad_s2": partial(joint_acc_rms, joint_cfg=joints),
        "actuator_saturation_share": partial(actuator_saturation_share, asset_cfg=joints),
    }


class PenSpinMetrics:
    def __init__(self, env: ManagerBasedRLEnv, terms: dict[str, Callable] | None = None):
        self._env = env
        self._terms = build_metric_terms(env) if terms is None else terms
        self._episode_sums = {
            name: torch.zeros(env.num_envs, dtype=torch.float, device=env.device) for name in self._terms
        }
        self._step_count = torch.zeros(env.num_envs, dtype=torch.long, device=env.device)

    def compute(self) -> None:
        values = [func(self._env) for func in self._terms.values()]
        # An env the simulator diverged in resets this step; the step stays out of its episode means.
        diverged = self._env.reset_buf & ~torch.stack([torch.isfinite(value) for value in values]).all(dim=0)
        self._step_count += ~diverged
        for sums, value in zip(self._episode_sums.values(), values, strict=True):
            sums += value.masked_fill(diverged, 0.0)

    def reset(self, env_ids: Sequence[int] | torch.Tensor | slice | None = None) -> dict[str, torch.Tensor]:
        if env_ids is None:
            env_ids = slice(None)
        extras = {}
        counts = self._step_count[env_ids]
        # An episode with no counted step has no mean; it stays out of the log instead of entering it as zero.
        counted = counts > 0
        safe_counts = torch.clamp(counts.float(), min=1.0)
        for name, sums in self._episode_sums.items():
            if counted.any():
                extras[METRIC_LOG_PREFIX + name] = torch.mean((sums[env_ids] / safe_counts)[counted])
            sums[env_ids] = 0.0
        self._step_count[env_ids] = 0
        return extras


__all__ = [
    "METRIC_LOG_PREFIX",
    "PenSpinMetrics",
    "action_acc_l2",
    "action_rate_l2",
    "actuator_saturation_share",
    "build_metric_terms",
    "joint_acc_rms",
    "joint_vel_rms",
    "object_ori_tracking_error_deg",
    "object_pos_tracking_error_cm",
]
