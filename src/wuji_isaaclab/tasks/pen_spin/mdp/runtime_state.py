# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Wuji Technology Co., Ltd.

from __future__ import annotations

from dataclasses import dataclass

import torch

from wuji_isaaclab.tasks.pen_spin.constants import (
    HARDWARE_PEN_DIAMETER_M,
    HARDWARE_PEN_LENGTH_M,
    RIGHT_FINGER_JOINT_NAMES,
)


@dataclass(slots=True)
class PenSpinRuntimeState:
    encoder_bias: torch.Tensor
    """(N, 20) rad: added to the policy's joint_pos observation, subtracted from the action target."""
    pen_length_m: torch.Tensor
    """(N,) assembled length including both end blocks, not the exposed shaft."""
    pen_radius_m: torch.Tensor


def get_pen_spin_runtime_state(env) -> PenSpinRuntimeState:
    state = getattr(env, "_pen_spin_runtime_state", None)
    if state is None:
        num_envs, device = env.num_envs, env.device
        state = PenSpinRuntimeState(
            encoder_bias=torch.zeros((num_envs, len(RIGHT_FINGER_JOINT_NAMES)), device=device),
            pen_length_m=torch.full((num_envs,), HARDWARE_PEN_LENGTH_M, device=device),
            pen_radius_m=torch.full((num_envs,), HARDWARE_PEN_DIAMETER_M / 2.0, device=device),
        )
        env._pen_spin_runtime_state = state
    return state


__all__ = ["PenSpinRuntimeState", "get_pen_spin_runtime_state"]
