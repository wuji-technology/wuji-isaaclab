# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Wuji Technology Co., Ltd.

from __future__ import annotations

from typing import TYPE_CHECKING

import torch
from isaaclab.managers import ManagerTermBase, RewardTermCfg, SceneEntityCfg

from wuji_isaaclab.assets.robots.wuji_hand2 import FINGER_BODIES
from wuji_isaaclab.tasks.pen_spin.constants import PEN_SPIN_HAND2_TORQUE_LIMIT, finger_joint_usd_names
from wuji_isaaclab.tasks.reorient.mdp.contacts import DEFAULT_CONTACT_FORCE_THRESHOLD, finger_self_contact_found

from .observations import (
    OBJECT,
    ROBOT,
    joint_position_error,
    link_pos_wrist_local,
    object_axis_point_error,
    object_pose_wrist_local,
)

if TYPE_CHECKING:
    from isaaclab.assets import Articulation
    from isaaclab.envs import ManagerBasedRLEnv


def _gaussian(error: torch.Tensor, sigma: float) -> torch.Tensor:
    return torch.exp(-torch.square(error / sigma))


def object_position_tracking_reward(
    env, robot_cfg=ROBOT, object_cfg=OBJECT, command_name="motion", sigma: float = 0.05
):
    current = object_pose_wrist_local(env, robot_cfg, object_cfg)
    target = env.command_manager.get_term(command_name).object_pose
    return _gaussian(torch.linalg.norm(current[:, :3] - target[:, :3], dim=-1), sigma)


def object_axis_point_tracking_reward(
    env, robot_cfg=ROBOT, object_cfg=OBJECT, command_name="motion", sigma: float = 0.04
):
    """Two points on the shaft axis: rewards position and direction, ignores roll about the shaft."""
    error = object_axis_point_error(env, robot_cfg, object_cfg, command_name).reshape(env.num_envs, -1, 3)
    return _gaussian(torch.linalg.norm(error, dim=-1).mean(dim=-1), sigma)


def link_position_tracking_reward(
    env, link_cfg: SceneEntityCfg, robot_cfg=ROBOT, command_name="motion", sigma: float = 0.025
):
    current = link_pos_wrist_local(env, link_cfg=link_cfg, robot_cfg=robot_cfg).reshape(env.num_envs, -1, 3)
    ref = env.command_manager.get_term(command_name).link_pos.reshape(env.num_envs, -1, 3)
    return _gaussian(torch.linalg.norm(current - ref, dim=-1), sigma).mean(dim=-1)


def joint_position_tracking_reward(env, joint_cfg: SceneEntityCfg, command_name="motion", sigma: float = 0.1):
    error = joint_position_error(env, joint_cfg, command_name)
    limits = env.scene[joint_cfg.name].data.soft_joint_pos_limits[:, joint_cfg.joint_ids]
    joint_range = (limits[..., 1] - limits[..., 0]).clamp_min(1e-6)
    return _gaussian(torch.abs(error) / joint_range, sigma).mean(dim=-1)


def action_rate_combined(env: ManagerBasedRLEnv, action_name: str = "joint_pos") -> torch.Tensor:
    term = env.action_manager.get_term(action_name)
    action, previous, previous_previous = term.raw_actions, term.prev_raw_actions, term.prev_prev_raw_actions
    velocity = action - previous
    acceleration = action - 2.0 * previous + previous_previous
    return torch.sum(velocity.square() + acceleration.square(), dim=-1)


class normalized_joint_torques_l2(ManagerTermBase):
    """Normalised by the nominal effort limits on purpose, not the per-env randomized ones."""

    def __init__(self, cfg: RewardTermCfg, env: ManagerBasedRLEnv):
        super().__init__(cfg, env)
        asset_cfg: SceneEntityCfg = cfg.params["asset_cfg"]
        self._asset: Articulation = env.scene[asset_cfg.name]
        self._joint_ids = torch.as_tensor(asset_cfg.joint_ids, dtype=torch.long, device=env.device)
        if tuple(asset_cfg.joint_names) != finger_joint_usd_names():
            raise ValueError(
                "torque normalization needs the 20 finger joints in deploy order (finger_joint_cfg()), got "
                f"{asset_cfg.joint_names}"
            )
        self._nominal_limits = torch.tensor(PEN_SPIN_HAND2_TORQUE_LIMIT, dtype=torch.float32, device=env.device)

    def _torque(self) -> torch.Tensor:
        return self._asset.data.applied_torque[:, self._joint_ids]

    def __call__(self, env, asset_cfg: SceneEntityCfg) -> torch.Tensor:
        return torch.sum(torch.square(self._torque() / self._nominal_limits), dim=-1)


class sustained_overcurrent(normalized_joint_torques_l2):
    """Brief peaks at the effort cap are free, holding near it is not; uses the per-env randomized limits."""

    def __init__(self, cfg: RewardTermCfg, env: ManagerBasedRLEnv):
        super().__init__(cfg, env)
        self._charge = torch.zeros(env.num_envs, self._joint_ids.numel(), device=env.device)

    def reset(self, env_ids=None):
        self._charge[slice(None) if env_ids is None else env_ids] = 0.0

    def __call__(
        self, env, asset_cfg: SceneEntityCfg, charge_s: float, leak_s: float, threshold: float
    ) -> torch.Tensor:
        limits = self._asset.data.joint_effort_limits[:, self._joint_ids]
        load = (self._torque().abs() / limits).clamp(max=1.0)
        self._charge += env.step_dt * (load / charge_s - self._charge / leak_s)
        self._charge.clamp_(0.0, 1.0)
        return torch.sum((self._charge - threshold).clamp(min=0.0), dim=-1) / (1.0 - threshold)


class finger_self_collision_penalty(ManagerTermBase):
    """Counts logical finger links in self-contact; a link's cover body (or tip, for link4) counts as that link."""

    def __init__(self, cfg: RewardTermCfg, env: ManagerBasedRLEnv):
        super().__init__(cfg, env)
        columns = {name: index for index, name in enumerate(FINGER_BODIES)}

        def group(*names: str) -> list[int]:
            return [columns[name] for name in names if name in columns]

        groups = []
        for finger in range(1, 6):
            prefix = f"right_finger{finger}_"
            groups.append(group(prefix + "link2", prefix + "link2_cover"))
            groups.append(group(prefix + "link3", prefix + "link3_cover"))
            groups.append(group(prefix + "link4", prefix + "tip_sensor"))
        width = max(len(g) for g in groups)
        # (15 links, width) FINGER_BODIES columns, padded with -1 and masked by _valid.
        self._columns = torch.full((len(groups), width), -1, dtype=torch.long, device=env.device)
        for row, g in enumerate(groups):
            self._columns[row, : len(g)] = torch.tensor(g, dtype=torch.long, device=env.device)
        self._valid = self._columns >= 0
        self._threshold = float(cfg.params.get("threshold", DEFAULT_CONTACT_FORCE_THRESHOLD))

    def __call__(self, env, threshold: float = DEFAULT_CONTACT_FORCE_THRESHOLD) -> torch.Tensor:
        found = finger_self_contact_found(env, self._threshold)  # (N, len(FINGER_BODIES)) bool
        gathered = found[:, self._columns.clamp_min(0)] & self._valid
        return gathered.any(dim=-1).float().sum(dim=-1)


__all__ = [
    "action_rate_combined",
    "finger_self_collision_penalty",
    "joint_position_tracking_reward",
    "link_position_tracking_reward",
    "normalized_joint_torques_l2",
    "object_axis_point_tracking_reward",
    "object_position_tracking_reward",
    "sustained_overcurrent",
]
