# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Wuji Technology Co., Ltd.

"""Curriculum terms and training-progress helpers.

Isaac Lab calls curriculum terms from ``ManagerBasedRLEnv._reset_idx`` with the ids being reset, before the
termination manager is reset, so ``episode_length_buf`` and ``termination_manager.terminated`` still describe
the episode that just ended. Each term keeps one global scalar on the environment
(``env._reorient_success_curriculum`` / ``env._adaptive_episode_curriculum``): a 0-dim float64 device tensor, or a
Python float where the runner restores or averages it. The terms return the dict that the curriculum manager logs
under ``Curriculum/<term>/<key>``; its statistics are device tensors so that a reset never waits on the device.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch

from wuji_isaaclab.tasks.reorient.mdp.reset import resolve_env_ids

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedRLEnv

__all__ = [
    "adaptive_episode_curriculum",
    "get_curriculum_value",
    "get_linear_progress",
    "reorient_success_curriculum",
]


def get_curriculum_value(env, term_name: str, default: float = 1.0) -> float | torch.Tensor:
    """Scalar value of a curriculum term as last logged by the curriculum manager (a 0-dim tensor when the term
    returned tensors), else ``default``."""
    manager = getattr(env, "curriculum_manager", None)
    if manager is None:
        return default

    state = getattr(manager, "_curriculum_state", {})
    if term_name not in state or state[term_name] is None:
        return default

    value = state[term_name]
    if isinstance(value, dict):
        if not value:
            return default
        value = next(iter(value.values()))
    if isinstance(value, torch.Tensor):
        return value.mean() if value.numel() > 0 else default
    return float(value)


def _scalar_state(env, attribute: str, initial: float) -> torch.Tensor:
    value = getattr(env, attribute, initial)
    if not isinstance(value, torch.Tensor):
        value = torch.tensor(float(value), dtype=torch.float64, device=env.device)
        setattr(env, attribute, value)
    return value


def get_linear_progress(
    env,
    warmup_frac: float = 0.05,
    rampup_frac: float = 0.60,
) -> float:
    if not hasattr(env, "max_common_steps"):
        raise ValueError(
            "Set env.max_common_steps from the training runner's "
            "max_iterations * num_steps_per_env before using the time ramp."
        )
    effective_total_steps = max(float(env.max_common_steps), 1.0)
    step = float(getattr(env, "common_step_counter", 0))
    warmup = float(warmup_frac) * effective_total_steps
    rampup = float(rampup_frac) * effective_total_steps
    if step <= warmup:
        return 0.0
    if step >= rampup:
        return 1.0
    return float((step - warmup) / max(rampup - warmup, 1.0))


def reorient_success_curriculum(
    env: ManagerBasedRLEnv,
    env_ids,
    command_name: str = "reorient_command",
    count_threshold: int = 3,
    delta_per_loop: float = 0.08,
) -> dict[str, float | torch.Tensor]:
    current = _scalar_state(env, "_reorient_success_curriculum", 0.0)

    env_ids = resolve_env_ids(env, env_ids)

    command = env.command_manager.get_term(command_name)
    goal_reach_count = command.metrics["goal_reach_count"][env_ids]
    if goal_reach_count.numel() == 0:
        return {"value": current}

    delta_per_env = float(delta_per_loop) / float(env.num_envs)
    delta = torch.where(
        goal_reach_count >= float(count_threshold),
        torch.full_like(goal_reach_count, delta_per_env, dtype=torch.float32),
        torch.full_like(goal_reach_count, -delta_per_env, dtype=torch.float32),
    )
    # float64 min-then-max clamping stays bit-identical to the Python float arithmetic of restored checkpoints.
    delta_sum = delta.sum().double()
    value = (current + delta_sum).clamp(max=1.0).clamp(min=0.0)
    env._reorient_success_curriculum = value
    return {
        "value": value,
        "mean_goal_reach_count": goal_reach_count.float().mean(),
        "success_env_frac": (goal_reach_count >= float(count_threshold)).float().mean(),
        "delta": delta_sum,
    }


def adaptive_episode_curriculum(
    env: ManagerBasedRLEnv,
    env_ids,
    target_steps: int = 2000,
    inc_rate: float = 0.1,
    dec_rate: float = 0.2,
    min_scale: float = 0.05,
    drop_gamma: float = 1.0,
) -> dict[str, float | torch.Tensor]:
    current = _scalar_state(env, "_adaptive_episode_curriculum", float(min_scale))

    env_ids = resolve_env_ids(env, env_ids)
    if env_ids.numel() == 0:
        return {"value": current}

    target_steps = max(int(target_steps), 1)
    episode_steps = env.episode_length_buf[env_ids].float()
    progress = torch.clamp(episode_steps / float(target_steps), 0.0, 1.0)
    reached_target = episode_steps >= float(target_steps)

    terminated = getattr(env.termination_manager, "terminated", None)
    if terminated is None:
        terminated = torch.zeros_like(reached_target)
    else:
        terminated = terminated[env_ids]
    early_drop = terminated & ~reached_target

    inc = reached_target.float() * float(inc_rate)
    pen = early_drop.float() * torch.pow(1.0 - progress, float(drop_gamma)) * float(dec_rate)

    delta = (inc - pen).sum().double() / float(env.num_envs)
    value = (current + delta).clamp(max=1.0).clamp(min=float(min_scale))
    env._adaptive_episode_curriculum = value
    return {
        "value": value,
        "mean_episode_steps": episode_steps.mean(),
        "mean_progress": progress.mean(),
        "reached_target_frac": reached_target.float().mean(),
        "early_drop_frac": early_drop.float().mean(),
        "target_steps": float(target_steps),
        "delta": delta,
    }
