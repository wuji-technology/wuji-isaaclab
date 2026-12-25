# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Wuji Technology Co., Ltd.

"""Residual on the moving reference with the EMA on the residual: must match the pen-spin deploy runtime."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import MISSING
from typing import TYPE_CHECKING

import torch
from isaaclab.assets import Articulation
from isaaclab.managers import ActionTerm, ActionTermCfg
from isaaclab.utils import configclass

from wuji_isaaclab.tasks.pen_spin.constants import (
    ACTION_EMA_ALPHA,
    ACTION_RESIDUAL_CLIP,
    ACTION_SCALE,
    PEN_SPIN_HAND2_TARGET_BIAS,
)

from .curriculums import get_curriculum_value
from .runtime_state import get_pen_spin_runtime_state

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedEnv


class SingleHandResidualEMAAction(ActionTerm):
    cfg: SingleHandResidualEMAActionCfg
    _asset: Articulation

    def __init__(self, cfg: SingleHandResidualEMAActionCfg, env: ManagerBasedEnv) -> None:
        super().__init__(cfg, env)
        if not 0.0 <= cfg.alpha <= 1.0:
            raise ValueError("alpha must be in [0, 1]")
        if not 0.0 <= cfg.mask_prob <= 1.0:
            raise ValueError("mask_prob must be in [0, 1]")
        if cfg.mask_num_dofs < 1 or cfg.mask_duration_min < 1 or cfg.mask_duration_max < cfg.mask_duration_min:
            raise ValueError("mask_num_dofs >= 1 and 1 <= mask_duration_min <= mask_duration_max required")

        joint_ids, joint_names = self._asset.find_joints(list(cfg.joint_names), preserve_order=True)
        if tuple(joint_names) != tuple(cfg.joint_names):
            raise ValueError(
                f"joint_names did not resolve in order: asked {tuple(cfg.joint_names)}, got {tuple(joint_names)}"
            )
        self._joint_ids = torch.tensor(joint_ids, device=self.device, dtype=torch.long)
        self._num_joints = len(joint_ids)
        motion = env.command_manager.get_term(cfg.command_name)
        if len(motion.joint_names) != self._num_joints:
            raise ValueError("action joints must match the command's joint count")

        n = self.num_envs
        self._raw_actions = torch.zeros(n, self._num_joints, device=self.device)
        # ActionManager keeps only prev_action; action_rate_combined also needs a_{t-2}.
        self._raw_prev1 = torch.zeros_like(self._raw_actions)
        self._raw_prev2 = torch.zeros_like(self._raw_actions)
        self._processed_actions = torch.zeros_like(self._raw_actions)
        self._targets = torch.zeros_like(self._raw_actions)
        self._targets_valid = torch.zeros(n, dtype=torch.bool, device=self.device)

        self._target_bias = torch.tensor(PEN_SPIN_HAND2_TARGET_BIAS, device=self.device).unsqueeze(0)
        self._mask_enabled = cfg.mask_prob > 0.0
        self._mask_num_dofs = min(int(cfg.mask_num_dofs), self._num_joints)
        self._mask_active = torch.zeros(n, dtype=torch.bool, device=self.device)
        self._mask_remaining = torch.zeros(n, dtype=torch.long, device=self.device)
        self._mask_dofs = torch.zeros_like(self._raw_actions, dtype=torch.bool)

    @property
    def action_dim(self) -> int:
        return self._num_joints

    @property
    def raw_actions(self) -> torch.Tensor:
        return self._raw_actions

    @property
    def processed_actions(self) -> torch.Tensor:
        """EMA-smoothed residual, not the absolute target."""
        return self._processed_actions

    @property
    def prev_raw_actions(self) -> torch.Tensor:
        return self._raw_prev1

    @property
    def prev_prev_raw_actions(self) -> torch.Tensor:
        return self._raw_prev2

    @property
    def joint_ids(self) -> torch.Tensor:
        return self._joint_ids

    @property
    def targets(self) -> torch.Tensor:
        return self._targets

    def process_actions(self, actions: torch.Tensor) -> None:
        self._raw_prev2[:] = self._raw_prev1
        self._raw_prev1[:] = self._raw_actions
        self._raw_actions[:] = actions
        residual = self._raw_actions * self.cfg.scale
        if self.cfg.residual_clip is not None:
            residual = residual.clamp(*self.cfg.residual_clip)
        self._processed_actions[:] = self.cfg.alpha * residual + (1.0 - self.cfg.alpha) * self._processed_actions
        self._update_action_mask()

        motion = self._env.command_manager.get_term(self.cfg.command_name)
        encoder_bias = get_pen_spin_runtime_state(self._env).encoder_bias
        target = motion.joint_pos + self._processed_actions - encoder_bias + self._target_bias
        if self._mask_enabled:
            frozen = (self._mask_active & self._targets_valid).unsqueeze(-1) & self._mask_dofs
            target = torch.where(frozen, self._targets, target)
        # Deploy clamps to the joint limits; unclamped, PhysX would push into the limit with kp * overshoot.
        limits = self._asset.data.joint_pos_limits[:, self._joint_ids]
        target = torch.minimum(torch.maximum(target, limits[..., 0]), limits[..., 1])
        self._targets[:] = target
        self._targets_valid[:] = True

    def apply_actions(self) -> None:
        self._asset.set_joint_position_target(self._targets, joint_ids=self._joint_ids)

    def reset(self, env_ids: Sequence[int] | None = None) -> None:
        env_ids = slice(None) if env_ids is None else env_ids
        for value in (
            self._raw_actions,
            self._raw_prev1,
            self._raw_prev2,
            self._processed_actions,
            self._targets,
            self._targets_valid,
            self._mask_active,
            self._mask_remaining,
            self._mask_dofs,
        ):
            value[env_ids] = 0

    def _update_action_mask(self) -> None:
        if not self._mask_enabled:
            return
        active_at_start = self._mask_active.clone()
        self._mask_remaining[active_at_start] -= 1
        expired = active_at_start & (self._mask_remaining <= 0)
        self._mask_active[expired] = False
        self._mask_dofs[expired] = False
        fire = (~active_at_start) & (torch.rand(self.num_envs, device=self.device) < self._mask_prob_eff())
        ids = fire.nonzero(as_tuple=True)[0]
        if len(ids):
            scores = torch.rand(len(ids), self._num_joints, device=self.device)
            chosen = scores.topk(self._mask_num_dofs, dim=1).indices
            self._mask_dofs[ids] = False
            self._mask_dofs[ids.unsqueeze(1), chosen] = True
            self._mask_remaining[ids] = torch.randint(
                int(self.cfg.mask_duration_min), self._mask_duration_max_eff() + 1, (len(ids),), device=self.device
            )
            self._mask_active[ids] = True

    def _mask_prob_eff(self) -> float:
        term = self.cfg.mask_curriculum_term
        if term is None:
            return float(self.cfg.mask_prob)
        return float(self.cfg.mask_prob) * float(get_curriculum_value(self._env, term, 0.0))

    def _mask_duration_max_eff(self) -> int:
        dmin, dmax = int(self.cfg.mask_duration_min), int(self.cfg.mask_duration_max)
        term = self.cfg.mask_curriculum_term
        if term is None:
            return dmax
        scale = float(get_curriculum_value(self._env, term, 1.0))
        return max(int(round(dmin + (dmax - dmin) * scale)), dmin)


@configclass
class SingleHandResidualEMAActionCfg(ActionTermCfg):
    class_type: type = SingleHandResidualEMAAction
    asset_name: str = "robot"
    joint_names: list[str] = MISSING
    """Must be in the command's joint order; only the count is checked."""
    command_name: str = "motion"
    scale: float = ACTION_SCALE
    residual_clip: tuple[float, float] | None = ACTION_RESIDUAL_CLIP
    alpha: float = ACTION_EMA_ALPHA
    mask_prob: float = 0.0
    mask_num_dofs: int = 3
    mask_duration_min: int = 1
    mask_duration_max: int = 10
    mask_curriculum_term: str | None = None


__all__ = ["SingleHandResidualEMAAction", "SingleHandResidualEMAActionCfg"]
