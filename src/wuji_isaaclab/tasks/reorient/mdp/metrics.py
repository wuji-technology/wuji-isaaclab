# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Wuji Technology Co., Ltd.

"""Episode statistics.

Isaac Lab 2.3.2 has no metrics manager. Every statistic is a ``f(env) -> (N,)`` function listed in
:data:`METRIC_TERMS`; :class:`ReorientMetrics` logs the per-episode mean of the per-step values as
``Episode_Metrics/<name>`` for the env subclass to host:
call :meth:`ReorientMetrics.compute` after the reward manager each step and :meth:`ReorientMetrics.reset`
with the ids being reset.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from typing import TYPE_CHECKING

import torch
from isaaclab.utils.math import quat_apply_inverse

from wuji_isaaclab.assets.robots.wuji_hand2 import HAND2_BODY_USD_NAMES, HAND2_PALM_NORMAL_AXIS
from wuji_isaaclab.tasks.reorient.constants import CAGE_BODIES
from wuji_isaaclab.tasks.reorient.sync_free import fill_rows

from .cage import read_cage_penalty_counter
from .contacts import DEFAULT_CONTACT_FORCE_THRESHOLD, contact_found, finger_self_contact_found, fingertip_contact_found

if TYPE_CHECKING:
    from isaaclab.assets import Articulation, RigidObject
    from isaaclab.envs import ManagerBasedRLEnv

__all__ = [
    "METRIC_LOG_PREFIX",
    "METRIC_TERMS",
    "ReorientMetrics",
    "action_delta_rms",
    "action_jerk_rms",
    "cage_escape_frequency",
    "cube_height_above_palm",
    "cube_survival_steps",
    "curriculum_progress",
    "finger_collision_frequency",
    "fingertip_contact_count",
    "joint_acceleration_rms",
    "joint_vel_rms",
    "palm_detach_frequency",
    "success_interval",
    "torque_saturation_ratio",
]

METRIC_LOG_PREFIX = "Episode_Metrics/"
_JERK_PREV_DELTA_ATTR = "_metrics_prev_action_delta"
_PALM_BODY_ID_ATTR = "_metrics_palm_body_id"
_PALM_BODY_NAME = CAGE_BODIES[0]
_COMMAND_NAME = "reorient_command"


def _get_action_delta(env: ManagerBasedRLEnv) -> torch.Tensor:
    return env.action_manager.action - env.action_manager.prev_action


def action_delta_rms(env: ManagerBasedRLEnv) -> torch.Tensor:
    delta = _get_action_delta(env)
    return torch.sqrt(torch.mean(delta * delta, dim=-1))


def action_jerk_rms(env: ManagerBasedRLEnv) -> torch.Tensor:
    delta = _get_action_delta(env)

    cached_delta: torch.Tensor | None = getattr(env, _JERK_PREV_DELTA_ATTR, None)
    if cached_delta is None or cached_delta.shape != delta.shape:
        prev_delta: torch.Tensor = torch.zeros_like(delta)
    else:
        prev_delta = cached_delta

    if hasattr(env, "reset_buf"):
        prev_delta = torch.where(env.reset_buf.bool().unsqueeze(-1), 0.0, prev_delta)

    jerk = delta - prev_delta
    setattr(env, _JERK_PREV_DELTA_ATTR, delta.clone())

    return torch.sqrt(torch.mean(jerk * jerk, dim=-1))


def cage_escape_frequency(env: ManagerBasedRLEnv) -> torch.Tensor:
    """1.0 while the shared cage penalty counter is above zero, else 0.0.

    Averaged over episode steps it is a "recently outside" fraction,
    not a strict fraction of steps spent outside.
    """
    counter = read_cage_penalty_counter(env)
    if counter is None:
        return torch.zeros(env.num_envs, device=env.device)
    return (counter > 0).float()


def fingertip_contact_count(env: ManagerBasedRLEnv) -> torch.Tensor:
    """Number of fingers (0-5) whose distal link or pad touches the cube."""
    return fingertip_contact_found(env, DEFAULT_CONTACT_FORCE_THRESHOLD).sum(dim=-1).float()


def torque_saturation_ratio(env: ManagerBasedRLEnv, threshold_frac: float = 0.9) -> torch.Tensor:
    robot: Articulation = env.scene["robot"]
    torques = robot.data.applied_torque
    limits = robot.data.joint_effort_limits
    saturated = (torques.abs() > threshold_frac * limits).float()
    return saturated.mean(dim=-1)


def joint_acceleration_rms(env: ManagerBasedRLEnv) -> torch.Tensor:
    """RMS of Isaac Lab's finite-difference joint acceleration (velocity change since the previous read)."""
    robot: Articulation = env.scene["robot"]
    acc = robot.data.joint_acc
    return torch.sqrt(torch.mean(acc * acc, dim=-1))


def joint_vel_rms(env: ManagerBasedRLEnv) -> torch.Tensor:
    robot: Articulation = env.scene["robot"]
    vel = robot.data.joint_vel
    return torch.sqrt(torch.mean(vel * vel, dim=-1))


def _palm_body_id(env: ManagerBasedRLEnv, robot: Articulation) -> int:
    body_id = getattr(env, _PALM_BODY_ID_ATTR, None)
    if body_id is None:
        ids, _ = robot.find_bodies(HAND2_BODY_USD_NAMES[_PALM_BODY_NAME])
        body_id = ids[0]
        setattr(env, _PALM_BODY_ID_ATTR, body_id)
    return body_id


def cube_height_above_palm(env: ManagerBasedRLEnv, palm_normal_axis: int = HAND2_PALM_NORMAL_AXIS) -> torch.Tensor:
    """Cube displacement along the palm's surface normal, gravity-invariant."""
    obj: RigidObject = env.scene["object"]
    robot: Articulation = env.scene["robot"]
    palm_id = _palm_body_id(env, robot)
    cube_pos_w = obj.data.root_link_pos_w
    palm_pos_w = robot.data.body_link_pos_w[:, palm_id]
    palm_quat_w = robot.data.body_link_quat_w[:, palm_id]
    cube_in_palm = quat_apply_inverse(palm_quat_w, cube_pos_w - palm_pos_w)
    return cube_in_palm[:, palm_normal_axis]


def finger_collision_frequency(env: ManagerBasedRLEnv) -> torch.Tensor:
    found = finger_self_contact_found(env, DEFAULT_CONTACT_FORCE_THRESHOLD)
    return (torch.sum(found.float(), dim=-1) > 0).float()


def palm_detach_frequency(env: ManagerBasedRLEnv) -> torch.Tensor:
    palm_found = contact_found(env, "palm", DEFAULT_CONTACT_FORCE_THRESHOLD).any(dim=-1)
    distal_found = contact_found(env, "distal", DEFAULT_CONTACT_FORCE_THRESHOLD).any(dim=-1)
    return (~palm_found & distal_found).float()


def cube_survival_steps(env: ManagerBasedRLEnv) -> torch.Tensor:
    return env.episode_length_buf.float()


def success_interval(env: ManagerBasedRLEnv) -> torch.Tensor:
    """Steps since last goal switch (sawtooth proxy for success interval).

    Interpret as rough trend indicator, not exact interval.
    """
    command = env.command_manager.get_term(_COMMAND_NAME)
    return command.goal_timer.float()


def curriculum_progress(env: ManagerBasedRLEnv) -> torch.Tensor:
    command = env.command_manager.get_term(_COMMAND_NAME)
    return command.goal_reach_count.float()


METRIC_TERMS: dict[str, Callable[[ManagerBasedRLEnv], torch.Tensor]] = {
    "action_delta_rms": action_delta_rms,
    "action_jerk_rms": action_jerk_rms,
    "cage_escape_frequency": cage_escape_frequency,
    "fingertip_contact_count": fingertip_contact_count,
    "torque_saturation_ratio": torque_saturation_ratio,
    "joint_acceleration_rms": joint_acceleration_rms,
    "joint_vel_rms": joint_vel_rms,
    "cube_height_above_palm": cube_height_above_palm,
    "finger_collision_frequency": finger_collision_frequency,
    "palm_detach_frequency": palm_detach_frequency,
    "cube_survival_steps": cube_survival_steps,
    "success_interval": success_interval,
    "goal_reach_count": curriculum_progress,
}


class ReorientMetrics:
    """Per-step accumulation and per-episode mean of :data:`METRIC_TERMS`."""

    def __init__(self, env: ManagerBasedRLEnv):
        self._env = env
        self._episode_sums = {
            name: torch.zeros(env.num_envs, dtype=torch.float, device=env.device) for name in METRIC_TERMS
        }
        self._step_count = torch.zeros(env.num_envs, dtype=torch.long, device=env.device)

    def compute(self) -> None:
        values = [func(self._env) for func in METRIC_TERMS.values()]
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
            fill_rows(sums, env_ids, 0.0)
        fill_rows(self._step_count, env_ids, 0)
        return extras
