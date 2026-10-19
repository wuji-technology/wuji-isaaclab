# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Wuji Technology Co., Ltd.

from __future__ import annotations

import os
from collections.abc import Mapping, Sequence

import torch

_TORCHRUN_USAGE = (
    "python -m torch.distributed.run --nnodes=1 --nproc_per_node=<N> "
    "scripts/rsl_rl/train.py --task <task> --headless --distributed"
)


def _world_size(environ: Mapping[str, str]) -> int:
    raw = environ.get("WORLD_SIZE")
    if raw is None:
        return 1
    try:
        value = int(raw)
    except ValueError as exc:
        raise ValueError(f"WORLD_SIZE must be an integer, got {raw!r}.") from exc
    if value < 1:
        raise ValueError(f"WORLD_SIZE must be at least 1, got {value}.")
    return value


def validate_distributed_launch(
    distributed: bool,
    environ: Mapping[str, str] | None = None,
) -> None:
    env = os.environ if environ is None else environ
    world_size = _world_size(env)
    has_torchrun_environment = "LOCAL_RANK" in env and "WORLD_SIZE" in env

    if world_size > 1 and not distributed:
        raise ValueError(f"WORLD_SIZE>1 requires --distributed. Launch training with: {_TORCHRUN_USAGE}")
    if distributed and not has_torchrun_environment:
        raise ValueError(
            f"--distributed requires LOCAL_RANK and WORLD_SIZE from torchrun. Launch training with: {_TORCHRUN_USAGE}"
        )


def should_write_rank0_files(environ: Mapping[str, str] | None = None) -> bool:
    env = os.environ if environ is None else environ
    if _world_size(env) <= 1:
        return True
    return env.get("RANK", "0") == "0"


def validate_single_process_play(environ: Mapping[str, str] | None = None) -> None:
    env = os.environ if environ is None else environ
    if _world_size(env) > 1:
        raise ValueError(
            "play.py does not support distributed execution; run checkpoint export in a single process "
            "without torchrun or WORLD_SIZE>1."
        )


def merge_running_moments(
    states: Sequence[tuple[int, torch.Tensor, torch.Tensor]],
) -> tuple[int, torch.Tensor, torch.Tensor]:
    if not states:
        raise ValueError("at least one running-moments state is required")

    total_count = sum(count for count, _, _ in states)
    reference_mean = states[0][1]
    reference_m2 = states[0][2]
    if total_count == 0:
        return 0, torch.zeros_like(reference_mean), torch.zeros_like(reference_m2)

    weighted_mean = sum((mean * count for count, mean, _ in states), torch.zeros_like(reference_mean))
    mean = weighted_mean / total_count
    m2 = sum(
        (state_m2 + count * (state_mean - mean).square() for count, state_mean, state_m2 in states),
        torch.zeros_like(reference_m2),
    )
    return total_count, mean, m2


def incremental_running_moments(
    baseline_count: int,
    baseline_mean: torch.Tensor,
    baseline_m2: torch.Tensor,
    current_count: int,
    current_mean: torch.Tensor,
    current_m2: torch.Tensor,
) -> tuple[int, torch.Tensor, torch.Tensor]:
    delta_count = current_count - baseline_count
    if delta_count <= 0:
        return 0, torch.zeros_like(current_mean), torch.zeros_like(current_m2)

    delta_mean = (current_mean * current_count - baseline_mean * baseline_count) / delta_count
    between_m2 = baseline_count * delta_count / current_count * (baseline_mean - delta_mean).square()
    delta_m2 = torch.clamp(current_m2 - baseline_m2 - between_m2, min=0.0)
    return delta_count, delta_mean, delta_m2


def merge_distributed_running_moments(
    baseline_count: int,
    baseline_mean: torch.Tensor,
    baseline_m2: torch.Tensor,
    current_count: int,
    current_mean: torch.Tensor,
    current_m2: torch.Tensor,
    *,
    group=None,
) -> tuple[int, torch.Tensor, torch.Tensor]:
    if not torch.distributed.is_initialized():
        raise RuntimeError("distributed process group must be initialized")

    delta_count, delta_mean, delta_m2 = incremental_running_moments(
        baseline_count,
        baseline_mean,
        baseline_m2,
        current_count,
        current_mean,
        current_m2,
    )
    flat_mean = delta_mean.reshape(-1)
    payload = torch.cat(
        (
            torch.tensor([float(delta_count)], dtype=torch.float64, device=flat_mean.device),
            delta_count * flat_mean,
            delta_m2.reshape(-1) + delta_count * flat_mean.square(),
        )
    )
    torch.distributed.all_reduce(payload, group=group)

    width = flat_mean.numel()
    merged_delta_count = int(round(float(payload[0].item())))
    if merged_delta_count:
        merged_delta_mean = (payload[1 : 1 + width] / merged_delta_count).reshape_as(delta_mean)
        merged_delta_m2 = (
            payload[1 + width :] - merged_delta_count * payload[1 : 1 + width].div(merged_delta_count).square()
        ).reshape_as(delta_m2)
    else:
        merged_delta_mean = torch.zeros_like(delta_mean)
        merged_delta_m2 = torch.zeros_like(delta_m2)

    return merge_running_moments(
        (
            (baseline_count, baseline_mean, baseline_m2),
            (merged_delta_count, merged_delta_mean, merged_delta_m2),
        )
    )
