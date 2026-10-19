# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Wuji Technology Co., Ltd.

"""Per-environment state shared between reorient events, actions and observations."""

from __future__ import annotations

from dataclasses import dataclass

import torch

from wuji_isaaclab.tasks.reorient.config.wuji_hand2.hand2_constants import HAND2_JOINT_NAMES


@dataclass(slots=True)
class ReorientRuntimeState:
    pert_force_dir: torch.Tensor
    pert_velocity_cache: torch.Tensor
    encoder_bias: torch.Tensor
    dr_friction_ratio: torch.Tensor
    dr_cube_mass_ratio: torch.Tensor
    dr_cube_size_ratio: torch.Tensor


def get_reorient_runtime_state(env) -> ReorientRuntimeState:
    state = getattr(env, "_reorient_runtime_state", None)
    if state is None:
        num_envs, device = env.num_envs, env.device
        num_joints = len(HAND2_JOINT_NAMES)
        state = ReorientRuntimeState(
            pert_force_dir=torch.zeros((num_envs, 3), device=device),
            pert_velocity_cache=torch.zeros((num_envs, 6), device=device),
            encoder_bias=torch.zeros((num_envs, num_joints), device=device),
            dr_friction_ratio=torch.ones(num_envs, device=device),
            dr_cube_mass_ratio=torch.ones(num_envs, device=device),
            dr_cube_size_ratio=torch.ones(num_envs, device=device),
        )
        env._reorient_runtime_state = state
    return state
