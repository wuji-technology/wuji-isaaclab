# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Wuji Technology Co., Ltd.

"""Joint-position action with default-pose offset, EMA smoothing and warmup hold."""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import MISSING
from typing import TYPE_CHECKING

import torch
from isaaclab.assets.articulation import Articulation
from isaaclab.managers.action_manager import ActionTerm
from isaaclab.managers.manager_term_cfg import ActionTermCfg
from isaaclab.utils import configclass

from wuji_isaaclab.tasks.reorient.sync_free import device_index, fill_rows

from .runtime_state import get_reorient_runtime_state

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedEnv


def warmup_steps(warmup_time_s: float, step_dt: float) -> int:
    """Control steps to hold at the default pose, as an exact integer count.

    The bound must not be tested by comparing ``step_index * step_dt`` against ``warmup_time_s`` in floating
    point: at 50 Hz that is off by one at step 20. Deployment code must count warmup steps the same way.
    """
    if step_dt <= 0.0:
        raise ValueError(f"step_dt must be positive, got {step_dt}")
    return max(0, math.ceil(warmup_time_s / step_dt - 1e-9))


class JointPositionOffsetEMAAction(ActionTerm):
    r"""Target = EMA(clip(default + scale * clip(a, -1, 1), soft limits)); default pose during warmup.

    The processed action is the smoothed, clipped target in the order of ``cfg.joint_names`` (deploy order when
    ``preserve_order`` is set). The encoder bias from the runtime state is subtracted only on the way to the
    simulator, so observations built from :attr:`processed_actions` never see it.
    """

    cfg: JointPositionOffsetEMAActionCfg
    _asset: Articulation

    def __init__(self, cfg: JointPositionOffsetEMAActionCfg, env: ManagerBasedEnv) -> None:
        super().__init__(cfg, env)

        self._joint_ids, self._joint_names = self._asset.find_joints(cfg.joint_names, preserve_order=cfg.preserve_order)
        self._num_joints = len(self._joint_ids)
        self._joint_index = device_index(self._joint_ids, self.device)

        self._action_scale = cfg.action_scale
        self._ema_alpha = cfg.ema_alpha
        self._warmup_time_s = cfg.warmup_time_s
        self._warmup_steps = warmup_steps(cfg.warmup_time_s, env.step_dt)

        self._default_joint_pos = self._asset.data.default_joint_pos[:, self._joint_ids].clone()
        soft_limits = self._asset.data.soft_joint_pos_limits[:, self._joint_ids]
        self._lower_limits = soft_limits[..., 0].clone()
        self._upper_limits = soft_limits[..., 1].clone()

        self._raw_actions = torch.zeros(self.num_envs, self._num_joints, device=self.device)
        self._processed_actions = self._default_joint_pos.clone()
        self._prev_target = self._default_joint_pos.clone()

    @property
    def action_dim(self) -> int:
        return self._num_joints

    @property
    def raw_actions(self) -> torch.Tensor:
        return self._raw_actions

    @property
    def processed_actions(self) -> torch.Tensor:
        return self._processed_actions

    @property
    def joint_ids(self) -> list[int]:
        return self._joint_ids

    @property
    def joint_names(self) -> list[str]:
        return self._joint_names

    @property
    def default_joint_pos(self) -> torch.Tensor:
        return self._default_joint_pos

    @property
    def warmup_steps(self) -> int:
        return self._warmup_steps

    def process_actions(self, actions: torch.Tensor) -> None:
        self._raw_actions[:] = actions
        clamped = torch.clamp(actions, -1.0, 1.0)

        raw_target = self._default_joint_pos + clamped * self._action_scale
        raw_target = torch.clamp(raw_target, self._lower_limits, self._upper_limits)

        smoothed = self._ema_alpha * raw_target + (1.0 - self._ema_alpha) * self._prev_target

        in_warmup = (self._env.episode_length_buf < self._warmup_steps).unsqueeze(-1)
        self._processed_actions[:] = torch.where(in_warmup, self._default_joint_pos, smoothed)
        self._prev_target[:] = self._processed_actions

    def apply_actions(self) -> None:
        target = self._processed_actions - get_reorient_runtime_state(self._env).encoder_bias
        self._asset.set_joint_position_target(target, joint_ids=self._joint_index)

    def reset(self, env_ids: Sequence[int] | None = None) -> None:
        if env_ids is None:
            env_ids = slice(None)
        fill_rows(self._raw_actions, env_ids, 0.0)
        self._prev_target[env_ids] = self._default_joint_pos[env_ids]
        self._processed_actions[env_ids] = self._default_joint_pos[env_ids]


@configclass
class JointPositionOffsetEMAActionCfg(ActionTermCfg):
    """Configuration for :class:`JointPositionOffsetEMAAction`.

    ``action_scale`` / ``ema_alpha`` / ``warmup_time_s`` are read from the env config by the ONNX exporter
    (``wuji_isaaclab.rl.export``); keep the names.
    """

    class_type: type[ActionTerm] = JointPositionOffsetEMAAction

    joint_names: list[str] = MISSING
    """Joint names (regex allowed) in the order the policy emits them; use USD joint names in deploy order."""

    preserve_order: bool = True

    action_scale: float = 0.5
    ema_alpha: float = 0.5
    warmup_time_s: float = 0.4
