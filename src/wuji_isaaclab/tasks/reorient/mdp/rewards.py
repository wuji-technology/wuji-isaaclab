# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Wuji Technology Co., Ltd.

from __future__ import annotations

from typing import TYPE_CHECKING

import torch
from isaaclab.managers import ManagerTermBase, SceneEntityCfg
from isaaclab.utils.math import quat_error_magnitude

from wuji_isaaclab.tasks.reorient.config.wuji_hand2.hand2_constants import (
    FINGERTIP_SITE_BODIES,
    HAND2_BODY_USD_NAMES,
)
from wuji_isaaclab.tasks.reorient.sync_free import device_index, fill_rows

from .cage import CageEscapePenalty
from .contacts import DEFAULT_CONTACT_FORCE_THRESHOLD, contact_found, finger_self_contact_found, fingertip_contact_found

if TYPE_CHECKING:
    from isaaclab.assets import Articulation, RigidObject
    from isaaclab.envs import ManagerBasedRLEnv
    from isaaclab.managers import RewardTermCfg

__all__ = [
    "ActionHighFreqPenalty",
    "CageEscapePenalty",
    "TipSlidePenalty",
    "finger_self_collision_penalty",
    "hand_pose_penalty",
    "hold_escalation",
    "hold_escalation_value",
    "orientation_alignment",
    "palm_detach_reward",
    "tolerance_linear",
    "torque_penalty",
]


def finger_self_collision_penalty(
    env: ManagerBasedRLEnv,
    contact_threshold: float = DEFAULT_CONTACT_FORCE_THRESHOLD,
) -> torch.Tensor:
    return torch.sum(finger_self_contact_found(env, contact_threshold).float(), dim=-1)


def tolerance_linear(
    value: torch.Tensor,
    bounds: tuple[float, float],
    margin: float,
) -> torch.Tensor:
    lower, upper = bounds
    in_bounds = (value >= lower) & (value <= upper)
    if margin <= 0.0:
        return in_bounds.float()

    below = torch.clamp(lower - value, min=0.0)
    above = torch.clamp(value - upper, min=0.0)
    d = torch.maximum(below, above)

    return torch.where(in_bounds, torch.ones_like(d), torch.clamp(1.0 - d / margin, min=0.0))


def orientation_alignment(
    env: ManagerBasedRLEnv,
    command_name: str = "reorient_command",
    object_cfg: SceneEntityCfg = SceneEntityCfg("object"),
    margin: float = 3.14159,
    bound: float = 0.2,
) -> torch.Tensor:
    obj: RigidObject = env.scene[object_cfg.name]
    goal_quat = env.command_manager.get_term(command_name).goal_quat
    ori_err = quat_error_magnitude(obj.data.root_link_quat_w, goal_quat)
    return tolerance_linear(ori_err, bounds=(0.0, bound), margin=margin)


def hand_pose_penalty(
    env: ManagerBasedRLEnv,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
) -> torch.Tensor:
    robot: Articulation = env.scene[asset_cfg.name]
    joint_ids = device_index(asset_cfg.joint_ids, robot.data.joint_pos.device)
    joint_pos = robot.data.joint_pos[:, joint_ids]
    default_pos = robot.data.default_joint_pos[:, joint_ids]
    return torch.sum(torch.square(joint_pos - default_pos), dim=-1)


def torque_penalty(
    env: ManagerBasedRLEnv,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
) -> torch.Tensor:
    robot: Articulation = env.scene[asset_cfg.name]
    torques = robot.data.applied_torque
    torques = torques[:, device_index(asset_cfg.joint_ids, torques.device)]
    return torch.sum(torch.square(torques), dim=-1)


def palm_detach_reward(
    env: ManagerBasedRLEnv,
    contact_threshold: float = DEFAULT_CONTACT_FORCE_THRESHOLD,
) -> torch.Tensor:
    palm_found = contact_found(env, "palm", contact_threshold).any(dim=-1)
    distal_found = contact_found(env, "distal", contact_threshold).any(dim=-1)
    return (~palm_found & distal_found).float()


class TipSlidePenalty(ManagerTermBase):
    """Fingertip-vs-cube relative speed summed over the fingers whose tip touches the cube."""

    def __init__(self, cfg: RewardTermCfg, env: ManagerBasedRLEnv):
        super().__init__(cfg, env)
        robot_cfg = cfg.params.get("robot_cfg", SceneEntityCfg("robot"))
        object_cfg = cfg.params.get("object_cfg", SceneEntityCfg("object"))
        self._robot: Articulation = env.scene[robot_cfg.name]
        self._object: RigidObject = env.scene[object_cfg.name]
        self._threshold: float = cfg.params.get("contact_threshold", DEFAULT_CONTACT_FORCE_THRESHOLD)
        site_ids, site_names = self._robot.find_bodies(
            [HAND2_BODY_USD_NAMES[name] for name in FINGERTIP_SITE_BODIES], preserve_order=True
        )
        self._site_ids = torch.tensor(site_ids, dtype=torch.long, device=env.device)
        self._site_names: list[str] = list(site_names)

    def assert_site_coms_at_link_origin(self) -> None:
        """Raise unless every fingertip site body has its COM exactly at its link origin in every env."""
        offsets = self._robot.data.body_com_pos_b[:, self._site_ids]
        if not bool(torch.any(offsets != 0.0)):
            return
        magnitude = offsets.abs().amax(dim=-1)
        env_id, site = divmod(int(torch.argmax(magnitude)), magnitude.shape[1])
        raise RuntimeError(
            "TipSlidePenalty reads body_com_lin_vel_w as the fingertip link velocity, which requires every fingertip"
            f" site body to keep its COM at the link origin; largest COM offset {magnitude[env_id, site].item():.6g} m"
            f" at env {env_id}, site body '{self._site_names[site]}' (body_com_pos_b={offsets[env_id, site].tolist()})."
        )

    def __call__(
        self,
        env: ManagerBasedRLEnv,
        robot_cfg: SceneEntityCfg | None = None,
        object_cfg: SceneEntityCfg | None = None,
        contact_threshold: float | None = None,
    ) -> torch.Tensor:
        threshold = self._threshold if contact_threshold is None else contact_threshold
        # body_link_lin_vel_w re-reads COMs from PhysX on the CPU; identical here since site COMs sit at link origins.
        tip_lin_vel = self._robot.data.body_com_lin_vel_w[:, self._site_ids]
        obj_lin_vel = self._object.data.root_link_lin_vel_w.unsqueeze(1)
        rel_vel = torch.norm(tip_lin_vel - obj_lin_vel, dim=-1)
        in_contact = fingertip_contact_found(env, threshold)
        return torch.sum(rel_vel * in_contact, dim=-1)


def hold_escalation_value(
    in_window: torch.Tensor,
    within_threshold: torch.Tensor,
    timer: torch.Tensor,
) -> torch.Tensor:
    return (in_window & within_threshold).float() * timer.float()


def hold_escalation(
    env: ManagerBasedRLEnv,
    command_name: str = "reorient_command",
) -> torch.Tensor:
    """``(in_success_window & within_threshold) * reward_hold_counter_snapshot`` as left by the last command update.

    ``ReorientEnv.step`` computes rewards before ``command_manager.compute``; the update that switches the goal also
    clears ``in_success_window``, so this term is 0 on the step after a goal switch.
    """
    command = env.command_manager.get_term(command_name)
    return hold_escalation_value(
        command.in_success_window,
        command.within_threshold,
        command.reward_hold_counter_snapshot,
    )


class ActionHighFreqPenalty(ManagerTermBase):
    """Squared second difference of the smoothed joint target; masked for the first two steps of an episode."""

    def __init__(self, cfg: RewardTermCfg, env: ManagerBasedRLEnv):
        super().__init__(cfg, env)
        self._c1: torch.Tensor | None = None
        self._c2: torch.Tensor | None = None
        self._age: torch.Tensor | None = None

    def reset(self, env_ids=None) -> None:
        if self._c1 is None:
            return
        if env_ids is None:
            env_ids = slice(None)
        fill_rows(self._c1, env_ids, 0.0)
        fill_rows(self._c2, env_ids, 0.0)
        fill_rows(self._age, env_ids, 0)

    def __call__(self, env: ManagerBasedRLEnv) -> torch.Tensor:
        c = env.action_manager.get_term("joint_pos").processed_actions
        if self._c1 is None:
            self._c1 = torch.zeros_like(c)
            self._c2 = torch.zeros_like(c)
            self._age = torch.zeros(c.shape[0], dtype=torch.long, device=c.device)
        jerk = c - 2.0 * self._c1 + self._c2
        penalty = torch.sum(torch.square(jerk), dim=-1)
        penalty = torch.where(self._age >= 2, penalty, torch.zeros_like(penalty))
        self._c2 = self._c1
        self._c1 = c.clone()
        self._age = self._age + 1
        return penalty
