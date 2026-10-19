# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Wuji Technology Co., Ltd.

"""Indexing helpers that keep the reorient step and reset paths from blocking the host on the device.

On CUDA, ``tensor[ids] = <Python scalar>``, ``tensor[:, <Python list>]`` and ``tensor.new_tensor(<constant>)`` each
copy host memory to the device with ``non_blocking=False``, i.e. ``cudaMemcpyAsync`` followed by
``cudaStreamSynchronize``. These helpers give bit-identical results without that copy.
"""

from __future__ import annotations

from collections.abc import Sequence

import torch

__all__ = ["device_constant", "device_index", "fill_rows"]

_CONSTANTS: dict[tuple, torch.Tensor] = {}
_INDICES: dict[tuple, torch.Tensor] = {}


def fill_rows(tensor: torch.Tensor, ids: torch.Tensor | Sequence[int] | slice | None, value, dim: int = 0) -> None:
    """``tensor[(:,) * dim + (ids,)] = value``; an int64 index tensor goes through ``index_fill_``."""
    if isinstance(ids, torch.Tensor):
        tensor.index_fill_(dim, ids, value)
        return
    tensor[(slice(None),) * dim + (slice(None) if ids is None else ids,)] = value


def device_index(ids, device: torch.device | str):
    """A list/tuple index as a cached int64 tensor on ``device``; slices, tensors and ``None`` pass through.

    Indexing with it gathers/scatters exactly like indexing with the list, which PyTorch converts the same way on
    every call. The cached tensor must not be written to.
    """
    if ids is None or isinstance(ids, (slice, torch.Tensor)):
        return ids
    key = (tuple(int(i) for i in ids), torch.device(device))
    index = _INDICES.get(key)
    if index is None:
        index = _INDICES[key] = torch.tensor(key[0], dtype=torch.long, device=device)
    return index


def device_constant(values, device: torch.device | str, dtype: torch.dtype | None = None) -> torch.Tensor:
    """``torch.tensor(values, dtype=dtype, device=device)`` built once and reused; must not be written to."""
    key = (repr(values), dtype, torch.device(device))
    constant = _CONSTANTS.get(key)
    if constant is None:
        constant = _CONSTANTS[key] = torch.tensor(values, dtype=dtype, device=device)
    return constant
