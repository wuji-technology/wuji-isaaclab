# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0 AND BSD-3-Clause
# Copyright 2026 Wuji Technology Co., Ltd.

"""Observation history buffers that never block the host on the device."""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch
from isaaclab.utils.buffers import CircularBuffer

from wuji_isaaclab.tasks.reorient.sync_free import fill_rows

if TYPE_CHECKING:
    from isaaclab.managers import ObservationManager

__all__ = ["SyncFreeCircularBuffer", "install_sync_free_history_buffers"]


class SyncFreeCircularBuffer(CircularBuffer):
    """IsaacLab ``CircularBuffer`` with bit-identical ``append``/``buffer``/``reset`` results and no device-to-host sync.

    The base class reads ``max_length`` through ``Tensor.item()`` and branches on ``torch.any`` of the first-push mask,
    so on CUDA every history term blocks the host on every step; its ``reset`` writes Python scalars through an index
    tensor, which copies them host-to-device. ``buffer`` is inherited: its only sync was ``max_length``.
    """

    def __init__(self, max_len: int, batch_size: int, device: str):
        super().__init__(max_len=max_len, batch_size=batch_size, device=device)
        self._max_len_int = int(max_len)

    @property
    def max_length(self) -> int:
        return self._max_len_int

    def append(self, data: torch.Tensor):
        if data.shape[0] != self.batch_size:
            raise ValueError(f"The input data has '{data.shape[0]}' batch size while expecting '{self.batch_size}'")
        data = data.to(self._device)
        if self._buffer is None:
            self._pointer = -1
            self._buffer = torch.empty((self._max_len_int, *data.shape), dtype=data.dtype, device=self._device)
        self._pointer = (self._pointer + 1) % self._max_len_int
        self._buffer[self._pointer] = data
        # The base class's fill-on-first-push, selected on the device instead of branching on torch.any.
        first_push = (self._num_pushes == 0).view(1, -1, *((1,) * (data.dim() - 1)))
        torch.where(first_push, data.unsqueeze(0), self._buffer, out=self._buffer)
        self._num_pushes += 1

    def reset(self, batch_ids=None):
        fill_rows(self._num_pushes, batch_ids, 0)
        if self._buffer is not None:
            fill_rows(self._buffer, batch_ids, 0.0, dim=1)


def install_sync_free_history_buffers(observation_manager: ObservationManager) -> None:
    """Replace every history buffer of a freshly built manager by an empty :class:`SyncFreeCircularBuffer`.

    Depends on the internal ``ObservationManager._group_obs_term_history_buffer`` layout of IsaacLab 2.3.2
    (``{group: {term: CircularBuffer}}``) and raises instead of skipping when that layout is not found.
    """
    groups = getattr(observation_manager, "_group_obs_term_history_buffer", None)
    if not isinstance(groups, dict) or not all(isinstance(terms, dict) for terms in groups.values()):
        raise RuntimeError(
            "ObservationManager._group_obs_term_history_buffer is no longer {group: {term: CircularBuffer}};"
            " update install_sync_free_history_buffers for this IsaacLab version."
        )
    for group_name, terms in groups.items():
        for term_name, buf in terms.items():
            if type(buf) is not CircularBuffer:
                raise RuntimeError(
                    f"History buffer '{group_name}/{term_name}' is a {type(buf).__name__}, expected an isaaclab"
                    " CircularBuffer."
                )
            if buf._buffer is not None:
                raise RuntimeError(
                    f"History buffer '{group_name}/{term_name}' already holds data; install before the first"
                    " observation compute."
                )
    for terms in groups.values():
        for term_name, buf in terms.items():
            terms[term_name] = SyncFreeCircularBuffer(
                max_len=buf.max_length, batch_size=buf.batch_size, device=buf.device
            )
