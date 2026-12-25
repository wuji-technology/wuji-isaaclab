# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Wuji Technology Co., Ltd.

from __future__ import annotations

from collections.abc import Sequence
from typing import TYPE_CHECKING

import torch

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedRLEnv


def linear_step_curriculum(
    env: ManagerBasedRLEnv,
    env_ids: Sequence[int],
    warmup_frac: float = 0.1,
    end_frac: float = 0.6,
) -> float:
    """Ramp from 0 to 1 between ``warmup_frac`` and ``end_frac`` of ``env.max_common_steps``; 0 until that is set."""
    if not 0.0 <= warmup_frac < end_frac <= 1.0:
        raise ValueError(f"need 0 <= warmup_frac < end_frac <= 1, got {warmup_frac} and {end_frac}")
    total_steps = getattr(env, "max_common_steps", None)
    if total_steps is None:
        return 0.0
    progress = env.common_step_counter / max(float(total_steps), 1.0)
    return min(max((progress - warmup_frac) / (end_frac - warmup_frac), 0.0), 1.0)


def get_curriculum_value(env: ManagerBasedRLEnv, term_name: str, default: float) -> float | torch.Tensor:
    """Current value of curriculum term ``term_name``; ``default`` if the term is absent or not computed yet."""
    manager = getattr(env, "curriculum_manager", None)
    if manager is None:
        return default
    state = getattr(manager, "_curriculum_state", {}).get(term_name)
    if state is None:
        return default
    if isinstance(state, dict):
        state = state.get("value", default)
    return state


__all__ = ["get_curriculum_value", "linear_step_curriculum"]
