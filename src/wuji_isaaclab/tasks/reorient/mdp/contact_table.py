# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Wuji Technology Co., Ltd.

"""MuJoCo -> PhysX contact map: multipliers -> MuJoCo static penetration -> PhysX ``(K, D, r0)`` of equal penetration.

The MuJoCo grid only spans the unwidened multiplier ranges; draws outside it are clamped to the grid edge.
"""

from __future__ import annotations

import itertools
import json
from collections.abc import Sequence
from functools import lru_cache
from pathlib import Path

import torch

from wuji_isaaclab.tasks.reorient.constants import (
    CONTACT_CALIBRATION_PATH,
    MJLAB_TIMESTEP,
    PHYSX_ENABLE_EXTERNAL_FORCES_EVERY_ITERATION,
    PHYSX_SOLVER_POSITION_ITERATIONS,
    PHYSX_SOLVER_VELOCITY_ITERATIONS,
)

__all__ = ["TABLE_GROUPS", "load_contact_calibration", "table_group_parameters", "table_parameters"]

MULTIPLIER_KEYS = ("timeconst", "dampratio", "width", "dmin")
"""Grid axes of the calibration, in ``contact_dr.CONTACT_SCALE_NAMES`` order."""
TABLE_GROUPS = {"cover": "shell", "pad": "pad"}
"""``contact_dr.CONTACT_GROUPS`` name -> calibration group; the skeleton uses the ``rigid`` section."""
_DTYPE = torch.float64


def _f64(values) -> torch.Tensor:
    return torch.as_tensor(values, dtype=_DTYPE)


@lru_cache(maxsize=None)
def load_contact_calibration(path: str = str(CONTACT_CALIBRATION_PATH)) -> dict:
    with open(path) as handle:
        data = json.load(handle)
    status = data.get("provenance", {}).get("status")
    if data.get("schema_version") != 1 or status != "calibrated":
        raise RuntimeError(
            f"{path}: schema_version={data.get('schema_version')!r} status={status!r}; need 1/'calibrated'."
        )
    expected = {
        "solver": "TGS",
        "position_iterations": PHYSX_SOLVER_POSITION_ITERATIONS,
        "velocity_iterations": PHYSX_SOLVER_VELOCITY_ITERATIONS,
        "dt": MJLAB_TIMESTEP,
        "enable_external_forces_every_iteration": PHYSX_ENABLE_EXTERNAL_FORCES_EVERY_ITERATION,
    }
    physx = data["physx"]
    mismatched = {k: (physx.get(k, "<missing>"), v) for k, v in expected.items() if physx.get(k) != v}
    if mismatched:
        raise RuntimeError(f"{path}: calibrated under other solver settings (json, expected): {mismatched}")
    missing = [g for g in TABLE_GROUPS.values() if g not in data["groups"]]
    if missing:
        raise RuntimeError(f"{path}: calibration lacks groups {missing}")
    return data


def _interp(x: torch.Tensor, xp: torch.Tensor, fp: torch.Tensor) -> torch.Tensor:
    """``np.interp`` semantics: ``xp`` ascending, end values outside the range."""
    idx = torch.searchsorted(xp, x, right=True).clamp(1, xp.numel() - 1)
    x0, x1 = xp[idx - 1], xp[idx]
    t = ((x - x0) / (x1 - x0)).clamp(0.0, 1.0)
    return fp[idx - 1] + t * (fp[idx] - fp[idx - 1])


def interpolate_pen_grid(grid: dict, multipliers: torch.Tensor) -> torch.Tensor:
    """4-D multilinear interpolation of ``pen_mm`` at ``multipliers`` (N, 4), each clamped to its axis range."""
    table = _f64(grid["pen_mm"])
    lower_index, weight = [], []
    for dim, key in enumerate(MULTIPLIER_KEYS):
        axis = _f64(grid[key])
        x = multipliers[:, dim].clamp(axis[0], axis[-1])
        lo = (torch.searchsorted(axis, x, right=True) - 1).clamp(0, axis.numel() - 2)
        lower_index.append(lo)
        weight.append((x - axis[lo]) / (axis[lo + 1] - axis[lo]))
    out = torch.zeros(multipliers.shape[0], dtype=_DTYPE)
    for corner in itertools.product((0, 1), repeat=4):
        w = torch.ones_like(out)
        index = []
        for dim, bit in enumerate(corner):
            w = w * (weight[dim] if bit else 1.0 - weight[dim])
            index.append(lower_index[dim] + bit)
        out += w * table[index[0], index[1], index[2], index[3]]
    return out


def table_parameters(group_cal: dict, multipliers: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """``(K, D, r0)`` for multipliers (N, 4); ``r0`` is the negated stored rest offset (contact_dr writes ``-r0``)."""
    multipliers = multipliers.to(device="cpu", dtype=_DTYPE)
    pen_target = interpolate_pen_grid(group_cal["mujoco_pen_1x_grid"], multipliers)
    family = group_cal["family"]
    s_nodes = _f64(family["s"])
    s = _interp(pen_target, _f64(family["pen_physx_1x_mm"]), s_nodes).clamp(0.0, 1.0)
    stiffness = torch.exp(_interp(s, s_nodes, torch.log(_f64(family["stiffness"]))))
    damping = torch.exp(_interp(s, s_nodes, torch.log(_f64(family["damping"]))))
    rest_offset = -_interp(s, s_nodes, _f64(family["rest_offset"]))
    return stiffness, damping, rest_offset


def table_group_parameters(
    group_names: Sequence[str],
    groups: torch.Tensor,
    multipliers: torch.Tensor,
    path: str | Path = CONTACT_CALIBRATION_PATH,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """``(K, D, r0)`` for ``multipliers`` (N, 4); groups not in ``TABLE_GROUPS`` take the calibrated rigid values."""
    cal = load_contact_calibration(str(path))
    device = multipliers.device
    groups = groups.cpu()
    multipliers = multipliers.to(device="cpu", dtype=_DTYPE)
    stiffness = torch.empty(multipliers.shape[0], dtype=_DTYPE)
    damping = torch.empty_like(stiffness)
    rest_offset = torch.empty_like(stiffness)
    rigid = cal["rigid"]
    for index, name in enumerate(group_names):
        mask = groups == index
        if not bool(mask.any()):
            continue
        if name in TABLE_GROUPS:
            k, d, r0 = table_parameters(cal["groups"][TABLE_GROUPS[name]], multipliers[mask])
        else:
            count = int(mask.sum())
            k = torch.full((count,), float(rigid["stiffness"]), dtype=_DTYPE)
            d = torch.full((count,), float(rigid["damping"]), dtype=_DTYPE)
            r0 = torch.full((count,), -float(rigid["rest_offset"]), dtype=_DTYPE)
        stiffness[mask], damping[mask], rest_offset[mask] = k, d, r0
    return stiffness.to(device), damping.to(device), rest_offset.to(device)
