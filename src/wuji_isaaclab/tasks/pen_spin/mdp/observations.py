# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Wuji Technology Co., Ltd.

"""Wrist-local observation terms, reference errors and the camera model; all in the ``right_palm_link`` frame."""

from __future__ import annotations

import math
from typing import TYPE_CHECKING

import torch
from isaaclab.managers import ManagerTermBase, ObservationTermCfg, SceneEntityCfg
from isaaclab.utils.buffers import CircularBuffer
from isaaclab.utils.math import (
    quat_apply,
    quat_from_angle_axis,
    quat_inv,
    quat_mul,
    quat_unique,
    subtract_frame_transforms,
)

from wuji_isaaclab.tasks.pen_spin.constants import PEN_SHAFT_AXIS

from .runtime_state import get_pen_spin_runtime_state

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedRLEnv

ROBOT = SceneEntityCfg("robot")
OBJECT = SceneEntityCfg("object")


# Must stay identical to wuji-mjlab deploy/pen_spin/lib/motion_clip.py, which builds the same observations on hardware.


def make_axis_points(radius_m: float = 0.10, *, device=None, dtype=None) -> torch.Tensor:
    """The two points on the pen shaft (+X / -X): position and direction, no roll."""
    return torch.tensor([[radius_m, 0.0, 0.0], [-radius_m, 0.0, 0.0]], device=device, dtype=dtype)


def object_pose_to_points_wrist_local(object_pose: torch.Tensor, object_points: torch.Tensor) -> torch.Tensor:
    """(..., 7) wrist-local pose x (P, 3) body points -> (..., P, 3) wrist-local points."""
    pos, quat = object_pose[..., :3], object_pose[..., 3:7]
    batch_shape = object_pose.shape[:-1]
    num_points = object_points.shape[0]
    expanded_quat = quat.unsqueeze(-2).expand(*batch_shape, num_points, 4)
    expanded_points = object_points.expand(*batch_shape, num_points, 3)
    rotated = quat_apply(expanded_quat.reshape(-1, 4), expanded_points.reshape(-1, 3))
    return pos.unsqueeze(-2) + rotated.reshape(*batch_shape, num_points, 3)


def bounded_object_pose_to_points_wrist_local(
    object_pose: torch.Tensor, object_points: torch.Tensor, *, position_tanh_scale_m: float
) -> torch.Tensor:
    """Axis points squashed through ``s * tanh(x / s)`` so a lost pen cannot blow up the observation."""
    points = object_pose_to_points_wrist_local(object_pose, object_points)
    return position_tanh_scale_m * torch.tanh(points / position_tanh_scale_m)


def world_points_to_wrist_local(
    points: torch.Tensor, *, wrist_pos: torch.Tensor, wrist_quat: torch.Tensor
) -> torch.Tensor:
    """(N, P, 3) world points -> wrist-local with the (N, 3) / (N, 4) wrist pose."""
    inv = quat_inv(wrist_quat).unsqueeze(1).expand(*points.shape[:-1], 4)
    return quat_apply(inv, points - wrist_pos.unsqueeze(1))


def _wrist_pose(env: ManagerBasedRLEnv, robot_cfg: SceneEntityCfg) -> tuple[torch.Tensor, torch.Tensor]:
    robot = env.scene[robot_cfg.name]
    if robot_cfg.body_ids is None or robot_cfg.body_ids == slice(None):
        return robot.data.root_link_pos_w, robot.data.root_link_quat_w
    pos = robot.data.body_link_pos_w[:, robot_cfg.body_ids]
    quat = robot.data.body_link_quat_w[:, robot_cfg.body_ids]
    if pos.shape[1] != 1:
        raise ValueError(f"robot_cfg must select exactly one wrist body, selected {pos.shape[1]}")
    return pos[:, 0], quat[:, 0]


def object_pose_wrist_local(
    env: ManagerBasedRLEnv, robot_cfg: SceneEntityCfg = ROBOT, object_cfg: SceneEntityCfg = OBJECT
) -> torch.Tensor:
    obj = env.scene[object_cfg.name]
    wrist_pos, wrist_quat = _wrist_pose(env, robot_cfg)
    pos, quat = subtract_frame_transforms(wrist_pos, wrist_quat, obj.data.root_link_pos_w, obj.data.root_link_quat_w)
    return torch.cat((pos, quat), dim=-1)


def _axis_points(env: ManagerBasedRLEnv, pose: torch.Tensor, command_name: str, *, bounded: bool) -> torch.Tensor:
    motion = env.command_manager.get_term(command_name)
    points = motion.axis_points.to(device=pose.device, dtype=pose.dtype)
    if bounded:
        out = bounded_object_pose_to_points_wrist_local(
            pose, points, position_tanh_scale_m=motion.cfg.object_position_tanh_scale_m
        )
    else:
        out = object_pose_to_points_wrist_local(pose, points)
    return out.reshape(env.num_envs, -1)


def object_axis_points_wrist_local(
    env, robot_cfg=ROBOT, object_cfg=OBJECT, command_name: str = "motion"
) -> torch.Tensor:
    return _axis_points(env, object_pose_wrist_local(env, robot_cfg, object_cfg), command_name, bounded=False)


def object_axis_points_wrist_local_bounded(
    env, robot_cfg=ROBOT, object_cfg=OBJECT, command_name: str = "motion"
) -> torch.Tensor:
    return _axis_points(env, object_pose_wrist_local(env, robot_cfg, object_cfg), command_name, bounded=True)


def link_pos_wrist_local(
    env: ManagerBasedRLEnv, link_cfg: SceneEntityCfg, robot_cfg: SceneEntityCfg = ROBOT
) -> torch.Tensor:
    """(N, 63) wrist-local positions of the 21 reference links in ``link_cfg`` order (preserve_order=True)."""
    robot = env.scene[link_cfg.name]
    wrist_pos, wrist_quat = _wrist_pose(env, robot_cfg)
    value = world_points_to_wrist_local(
        robot.data.body_link_pos_w[:, link_cfg.body_ids], wrist_pos=wrist_pos, wrist_quat=wrist_quat
    )
    return value.reshape(env.num_envs, -1)


def joint_pos_biased(env: ManagerBasedRLEnv, asset_cfg: SceneEntityCfg, biased: bool = False) -> torch.Tensor:
    """Raw joint angles (deploy's default pose is zero: never subtract one); ``biased`` adds the encoder bias."""
    q = env.scene[asset_cfg.name].data.joint_pos[:, asset_cfg.joint_ids]
    if biased:
        q = q + get_pen_spin_runtime_state(env).encoder_bias
    return q


def joint_vel_finger(env: ManagerBasedRLEnv, asset_cfg: SceneEntityCfg) -> torch.Tensor:
    return env.scene[asset_cfg.name].data.joint_vel[:, asset_cfg.joint_ids]


class JointVelLowPass(ManagerTermBase):
    """First-order zero-order-hold low-pass on finite-difference joint velocity, updated every physics step.

    The env calls ``physics_step`` after each physics sub-step. A reset env restarts from zero, and the pose the reset
    wrote never enters the difference.
    """

    def __init__(self, cfg: ObservationTermCfg, env: ManagerBasedRLEnv):
        super().__init__(cfg, env)
        self.asset_cfg: SceneEntityCfg = cfg.params["asset_cfg"]
        cutoff_hz = float(cfg.params["cutoff_hz"])
        if not (math.isfinite(cutoff_hz) and cutoff_hz > 0.0):
            raise ValueError(f"cutoff_hz must be finite and positive, got {cutoff_hz}")
        self._dt = float(env.physics_dt)
        # Zero-order-hold pole matching: the discrete filter keeps the cutoff at any physics rate.
        self._alpha = 1.0 - math.exp(-2.0 * math.pi * cutoff_hz * self._dt)
        self._prev = self._joint_pos(env).clone()
        self._vel = torch.zeros_like(self._prev)
        self._fresh = torch.ones(env.num_envs, dtype=torch.bool, device=env.device)
        env.physics_step_callbacks.append(self.physics_step)

    def _joint_pos(self, env: ManagerBasedRLEnv) -> torch.Tensor:
        return env.scene[self.asset_cfg.name].data.joint_pos[:, self.asset_cfg.joint_ids]

    def _restart_fresh(self, q: torch.Tensor) -> None:
        fresh = self._fresh[:, None]
        self._prev = torch.where(fresh, q, self._prev)
        self._vel = torch.where(fresh, torch.zeros_like(self._vel), self._vel)
        self._fresh.zero_()

    def reset(self, env_ids=None):
        self._fresh[slice(None) if env_ids is None else env_ids] = True

    def physics_step(self) -> None:
        q = self._joint_pos(self._env)
        self._restart_fresh(q)
        self._vel = self._alpha * (q - self._prev) / self._dt + (1.0 - self._alpha) * self._vel
        self._prev = q.clone()

    def __call__(self, env: ManagerBasedRLEnv, asset_cfg: SceneEntityCfg, cutoff_hz: float) -> torch.Tensor:
        # The manager checks the signature against cfg.params statically; both parameters were bound in __init__.
        self._restart_fresh(self._joint_pos(env))
        return self._vel


def previous_raw_action(env: ManagerBasedRLEnv, action_name: str = "joint_pos") -> torch.Tensor:
    """(N, 20) last raw policy output before scaling / clipping / EMA (deploy feeds back the raw action)."""
    return env.action_manager.get_term(action_name).raw_actions


def joint_position_error(
    env: ManagerBasedRLEnv, joint_cfg: SceneEntityCfg, command_name: str = "motion"
) -> torch.Tensor:
    motion = env.command_manager.get_term(command_name)
    return env.scene[joint_cfg.name].data.joint_pos[:, joint_cfg.joint_ids] - motion.joint_pos


def object_position_error(env, robot_cfg=ROBOT, object_cfg=OBJECT, command_name: str = "motion") -> torch.Tensor:
    reference = env.command_manager.get_term(command_name).object_pose
    return object_pose_wrist_local(env, robot_cfg, object_cfg)[:, :3] - reference[:, :3]


def object_shaft_direction_error(env, robot_cfg=ROBOT, object_cfg=OBJECT, command_name: str = "motion") -> torch.Tensor:
    """(N, 1) angle between the real and reference shaft directions. Not a geodesic: roll about the shaft is free."""
    reference = env.command_manager.get_term(command_name).object_pose
    current = object_pose_wrist_local(env, robot_cfg, object_cfg)
    shaft_axis = torch.zeros_like(current[:, :3])
    shaft_axis[:, PEN_SHAFT_AXIS] = 1.0
    cosine = torch.sum(quat_apply(current[:, 3:], shaft_axis) * quat_apply(reference[:, 3:], shaft_axis), dim=-1)
    return torch.acos(cosine.clamp(-1.0, 1.0)).unsqueeze(-1)


def object_axis_point_error(env, robot_cfg=ROBOT, object_cfg=OBJECT, command_name: str = "motion") -> torch.Tensor:
    motion = env.command_manager.get_term(command_name)
    return object_axis_points_wrist_local(env, robot_cfg, object_cfg, command_name) - motion.object_axis_points


def link_position_error(env, link_cfg: SceneEntityCfg, robot_cfg=ROBOT, command_name: str = "motion") -> torch.Tensor:
    motion = env.command_manager.get_term(command_name)
    return link_pos_wrist_local(env, link_cfg, robot_cfg) - motion.link_pos.reshape(env.num_envs, -1)


def _check_range(name: str, value) -> tuple[float, float]:
    lo, hi = (float(v) for v in value)
    if hi < lo:
        raise ValueError(f"{name} must be (lo, hi) with hi >= lo, got {value}")
    return lo, hi


class ObjectPoseCameraModel(ManagerTermBase):
    """Bounded axis points as the real camera delivers them: per-episode bias, per-tick jitter, latency, dropout."""

    def __init__(self, cfg: ObservationTermCfg, env: ManagerBasedRLEnv):
        super().__init__(cfg, env)
        p = cfg.params
        self.robot_cfg: SceneEntityCfg = p["robot_cfg"]
        self.object_cfg: SceneEntityCfg = p["object_cfg"]
        self.command_name: str = p["command_name"]
        self.bias_position = _check_range("bias_position_m", p["bias_position_m"])
        self.bias_orientation = _check_range("bias_orientation_rad", p["bias_orientation_rad"])
        self.noise_position = _check_range("noise_position_m", p["noise_position_m"])
        self.noise_orientation = _check_range("noise_orientation_rad", p["noise_orientation_rad"])
        lag_min, lag_max = (int(v) for v in p["lag_ticks"])
        if lag_min < 0 or lag_max < lag_min:
            raise ValueError(f"lag_ticks must be 0 <= min <= max, got {p['lag_ticks']}")
        self.lag_min, self.lag_max = lag_min, lag_max
        self.dropout_enter_prob = float(p["dropout_enter_prob"])
        self.dropout_continue_prob = float(p["dropout_continue_prob"])
        self.dropout_max_ticks = int(p["dropout_max_ticks"])
        for name, value in (
            ("dropout_enter_prob", self.dropout_enter_prob),
            ("dropout_continue_prob", self.dropout_continue_prob),
        ):
            if not 0.0 <= value <= 1.0:
                raise ValueError(f"{name} must be in [0, 1], got {value}")
        if self.dropout_max_ticks < 0:
            raise ValueError(f"dropout_max_ticks must be >= 0, got {self.dropout_max_ticks}")

        n, device = env.num_envs, env.device
        self._max_age = self.lag_max + self.dropout_max_ticks
        self._history = CircularBuffer(max_len=self._max_age + 1, batch_size=n, device=device)
        self._bias_pos = torch.zeros(n, 3, device=device)
        self._bias_quat = torch.zeros(n, 4, device=device)
        self._bias_quat[:, 0] = 1.0
        self._age = torch.zeros(n, dtype=torch.long, device=device)
        self._holding = torch.zeros(n, dtype=torch.bool, device=device)
        self._hold_ticks = torch.zeros(n, dtype=torch.long, device=device)
        self._resample_bias(slice(None))

    def _resample_bias(self, ids) -> None:
        pos = self._bias_pos[ids]
        if self.bias_position != (0.0, 0.0):
            pos.uniform_(*self.bias_position)
        else:
            pos.zero_()
        self._bias_pos[ids] = pos
        quat = self._bias_quat[ids]
        if self.bias_orientation != (0.0, 0.0):
            angle = torch.empty(len(quat), device=quat.device, dtype=quat.dtype).uniform_(*self.bias_orientation)
            axis = torch.randn(len(quat), 3, device=quat.device, dtype=quat.dtype)
            axis = axis / axis.norm(dim=-1, keepdim=True).clamp_min(1e-6)
            quat = quat_unique(quat_from_angle_axis(angle, axis))
        else:
            quat = torch.zeros_like(quat)
            quat[:, 0] = 1.0
        self._bias_quat[ids] = quat

    def reset(self, env_ids=None):
        ids = slice(None) if env_ids is None else env_ids
        self._history.reset(batch_ids=None if isinstance(ids, slice) else ids)
        self._age[ids] = 0
        self._holding[ids] = False
        self._hold_ticks[ids] = 0
        self._resample_bias(ids)

    def __call__(
        self,
        env: ManagerBasedRLEnv,
        command_name: str,
        robot_cfg: SceneEntityCfg,
        object_cfg: SceneEntityCfg,
        bias_position_m,
        bias_orientation_rad,
        noise_position_m,
        noise_orientation_rad,
        lag_ticks,
        dropout_enter_prob,
        dropout_continue_prob,
        dropout_max_ticks,
    ) -> torch.Tensor:
        # The manager checks the signature against cfg.params statically; every parameter was bound in __init__.
        pose = object_pose_wrist_local(env, self.robot_cfg, self.object_cfg).clone()
        pose[:, :3] += self._bias_pos
        pose[:, 3:] = quat_mul(self._bias_quat, pose[:, 3:])
        if self.noise_position != (0.0, 0.0):
            pose[:, :3] += torch.empty_like(pose[:, :3]).uniform_(*self.noise_position)
        if self.noise_orientation != (0.0, 0.0):
            angle = torch.empty(len(pose), device=pose.device, dtype=pose.dtype).uniform_(*self.noise_orientation)
            axis = torch.randn_like(pose[:, :3])
            axis = axis / axis.norm(dim=-1, keepdim=True).clamp_min(1e-6)
            pose[:, 3:] = quat_mul(quat_from_angle_axis(angle, axis), pose[:, 3:])
        pose[:, 3:] = quat_unique(pose[:, 3:])
        self._history.append(pose)

        if self.dropout_enter_prob > 0.0:
            roll = torch.rand(env.num_envs, device=pose.device)
            capped = self._hold_ticks >= self.dropout_max_ticks
            wants_hold = torch.where(self._holding, roll < self.dropout_continue_prob, roll < self.dropout_enter_prob)
            holding = wants_hold & ~capped
            self._hold_ticks = torch.where(holding, self._hold_ticks + 1, torch.zeros_like(self._hold_ticks))
            self._holding = holding
        else:
            holding = torch.zeros(env.num_envs, dtype=torch.bool, device=pose.device)
        aged = self._age + 1
        if self.lag_max > 0:
            fresh = torch.randint(self.lag_min, self.lag_max + 1, (env.num_envs,), dtype=torch.long, device=pose.device)
        else:
            fresh = torch.zeros(env.num_envs, dtype=torch.long, device=pose.device)
        # A new frame is never older than the held one; a just-reset row has no history to reach back into yet.
        age = torch.where(holding, aged, torch.minimum(fresh, aged))
        self._age = torch.minimum(age, self._history.current_length - 1).clamp_min(0)
        return _axis_points(env, self._history[self._age], self.command_name, bounded=True)


__all__ = [
    "OBJECT",
    "ROBOT",
    "JointVelLowPass",
    "ObjectPoseCameraModel",
    "bounded_object_pose_to_points_wrist_local",
    "joint_pos_biased",
    "joint_position_error",
    "joint_vel_finger",
    "link_pos_wrist_local",
    "link_position_error",
    "make_axis_points",
    "object_axis_point_error",
    "object_axis_points_wrist_local",
    "object_axis_points_wrist_local_bounded",
    "object_pose_to_points_wrist_local",
    "object_pose_wrist_local",
    "object_position_error",
    "object_shaft_direction_error",
    "previous_raw_action",
    "world_points_to_wrist_local",
]
