# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Wuji Technology Co., Ltd.

from __future__ import annotations

from typing import TYPE_CHECKING

import torch
from isaaclab.assets import RigidObject
from isaaclab.managers import SceneEntityCfg

from wuji_isaaclab.tasks.reorient.mdp.reset import resolve_env_ids
from wuji_isaaclab.tasks.reorient.mdp.runtime_state import get_reorient_runtime_state
from wuji_isaaclab.tasks.reorient.sync_free import fill_rows

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedRLEnv

_DEFAULT_OBJECT_CFG = SceneEntityCfg("object")


def apply_velocity_disturbance(
    env: ManagerBasedRLEnv,
    env_ids: torch.Tensor | None,
    asset_cfg: SceneEntityCfg = _DEFAULT_OBJECT_CFG,
    min_speed: float = 0.05,
    max_speed: float = 0.15,
    warmup_time_s: float = 3.0,
    warmup_frac: float = 0.05,
    rampup_frac: float = 0.80,
    adaptive_curriculum_term: str = "",
    use_time_ramp: bool = True,
) -> None:
    from wuji_isaaclab.tasks.reorient.mdp.curriculums import get_curriculum_value, get_linear_progress

    env_ids = resolve_env_ids(env, env_ids)
    if env_ids.numel() == 0:
        return

    if use_time_ramp:
        linear_progress = get_linear_progress(env, warmup_frac=warmup_frac, rampup_frac=rampup_frac)
    else:
        linear_progress = 1.0
    adaptive_scale = 1.0
    if adaptive_curriculum_term:
        adaptive_scale = get_curriculum_value(env, adaptive_curriculum_term, 1.0)

    curr_max_speed = float(min_speed) + (float(max_speed) - float(min_speed)) * linear_progress * adaptive_scale
    state = get_reorient_runtime_state(env)

    episode_time = env.episode_length_buf[env_ids].float() * env.step_dt
    active_mask = episode_time >= float(warmup_time_s)
    active_local = active_mask.nonzero(as_tuple=False).reshape(-1)

    fill_rows(state.pert_force_dir, env_ids, 0.0)
    fill_rows(state.pert_velocity_cache, env_ids, 0.0)

    if active_local.numel() == 0:
        return

    if isinstance(curr_max_speed, torch.Tensor):
        # uniform_ needs host-float bounds; the nonzero() above already synced the stream, so .item() is nearly free.
        upper = torch.where(curr_max_speed > float(min_speed), curr_max_speed, float(min_speed)).item()
    else:
        upper = max(float(min_speed), curr_max_speed)

    active_env_ids = env_ids[active_local]

    vel_dir = torch.randn((active_env_ids.numel(), 3), device=env.device)
    vel_dir = vel_dir / vel_dir.norm(dim=-1, keepdim=True).clamp_min(1e-6)
    speed = torch.empty(active_env_ids.numel(), 1, device=env.device).uniform_(float(min_speed), upper)
    velocity = vel_dir * speed

    state.pert_force_dir[active_env_ids] = vel_dir
    state.pert_velocity_cache[active_env_ids] = torch.cat([velocity, torch.zeros_like(velocity)], dim=-1)

    asset: RigidObject = env.scene[asset_cfg.name]
    root_vel = asset.data.root_link_vel_w[active_env_ids].clone()
    root_vel[:, :3] += velocity
    asset.write_root_link_velocity_to_sim(root_vel, env_ids=active_env_ids)
