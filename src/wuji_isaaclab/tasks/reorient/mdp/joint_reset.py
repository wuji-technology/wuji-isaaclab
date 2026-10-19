# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Wuji Technology Co., Ltd.

"""Joint reset within soft limits."""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch
from isaaclab.assets import Articulation
from isaaclab.managers import ManagerTermBase, SceneEntityCfg

from wuji_isaaclab.tasks.reorient.mdp.reset import resolve_env_ids

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedEnv
    from isaaclab.managers import EventTermCfg

_DEFAULT_ROBOT_CFG = SceneEntityCfg("robot")


class reset_joints_within_limits_range(ManagerTermBase):
    """Reset joints to uniform samples inside their soft limits (optionally offset by the defaults), then clamp.

    Joint patterns, bounds and ``use_default_offset`` are resolved once from ``cfg.params``; like
    IsaacLab's class-based event terms, the parameter values passed to ``__call__`` are not re-read. Positions draw one
    ``torch.rand`` per ``position_range`` entry, in order and with that entry's shape: a single draw over all columns
    would shift the RNG stream, and with it every later sample, relative to sampling pattern by pattern.
    """

    def __init__(self, cfg: EventTermCfg, env: ManagerBasedEnv):
        super().__init__(cfg, env)
        params = cfg.params
        self._asset: Articulation = env.scene[params.get("asset_cfg", _DEFAULT_ROBOT_CFG).name]
        self._use_default_offset = bool(params.get("use_default_offset", False))
        limits = self._asset.data.soft_joint_pos_limits

        widths: list[int] = []
        joint_ids: list[int] = []
        low_cfgs: list[float | None] = []
        high_cfgs: list[float | None] = []
        for joint_name, (low_cfg, high_cfg) in params["position_range"].items():
            ids, _ = self._asset.find_joints(joint_name)
            if len(ids) == 0:
                continue
            widths.append(len(ids))
            joint_ids.extend(ids)
            low_cfgs.extend([low_cfg] * len(ids))
            high_cfgs.extend([high_cfg] * len(ids))
        self._pos_widths = widths
        self._pos_ids = torch.tensor(joint_ids, dtype=torch.long, device=limits.device)
        self._pos_low_set, self._pos_low = self._column_bounds(low_cfgs, limits)
        self._pos_high_set, self._pos_high = self._column_bounds(high_cfgs, limits)
        # Duplicate indices in one CUDA index_put leave the winner unspecified, so only the last pattern is written.
        last_column = {joint_id: column for column, joint_id in enumerate(joint_ids)}
        if len(last_column) == len(joint_ids):
            self._pos_keep = None
            self._pos_write_ids = self._pos_ids
        else:
            self._pos_keep = torch.tensor(sorted(last_column.values()), dtype=torch.long, device=limits.device)
            self._pos_write_ids = self._pos_ids[self._pos_keep]

    @staticmethod
    def _column_bounds(values: list[float | None], like: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        is_set = torch.tensor([v is not None for v in values], dtype=torch.bool, device=like.device)
        bound = torch.tensor([0.0 if v is None else float(v) for v in values], dtype=like.dtype, device=like.device)
        return is_set, bound

    def __call__(
        self,
        env: ManagerBasedEnv,
        env_ids: torch.Tensor | None,
        position_range: dict[str, tuple[float | None, float | None]],
        use_default_offset: bool = False,
        asset_cfg: SceneEntityCfg = _DEFAULT_ROBOT_CFG,
    ) -> None:
        env_ids = resolve_env_ids(env, env_ids)
        if env_ids.numel() == 0:
            return

        asset = self._asset
        default_joint_pos = asset.data.default_joint_pos[env_ids].clone()
        joint_pos = default_joint_pos.clone()
        joint_vel = asset.data.default_joint_vel[env_ids].clone()

        if self._pos_widths:
            soft_pos_limits = asset.data.soft_joint_pos_limits[env_ids]
            lower = soft_pos_limits[:, self._pos_ids, 0]
            upper = soft_pos_limits[:, self._pos_ids, 1]
            num_envs = env_ids.numel()
            rand = torch.cat(
                [torch.rand((num_envs, width), dtype=lower.dtype, device=lower.device) for width in self._pos_widths],
                dim=1,
            )
            low = torch.where(self._pos_low_set, self._pos_low, lower)
            high = torch.where(self._pos_high_set, self._pos_high, upper)
            sampled = low + rand * (high - low)
            if self._use_default_offset:
                sampled = sampled + default_joint_pos[:, self._pos_ids]
            sampled = torch.clamp(sampled, min=lower, max=upper)
            if self._pos_keep is not None:
                sampled = sampled[:, self._pos_keep]
            joint_pos[:, self._pos_write_ids] = sampled

        asset.write_joint_state_to_sim(joint_pos, joint_vel, env_ids=env_ids)
