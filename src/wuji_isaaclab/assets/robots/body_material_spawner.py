# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Wuji Technology Co., Ltd.

"""USD spawner adding empty per-body physics material bindings for a prestartup event to target per environment.

``bind_physics_material`` skips instance proxies; a ``strongerThanDescendants`` body binding reaches their colliders.
"""

from __future__ import annotations

from collections.abc import Callable

import isaaclab.sim as sim_utils
from isaaclab.sim.spawners.from_files.from_files import _spawn_from_usd_file
from isaaclab.sim.utils import clone
from isaaclab.utils import configclass
from pxr import Usd, UsdShade

PHYSICS_MATERIAL_BINDING = "material:binding:physics"


@clone
def spawn_from_usd_with_body_material_bindings(
    prim_path: str,
    cfg: BodyMaterialUsdFileCfg,
    translation: tuple[float, float, float] | None = None,
    orientation: tuple[float, float, float, float] | None = None,
    **kwargs,
) -> Usd.Prim:
    prim = _spawn_from_usd_file(prim_path, cfg.usd_path, cfg, translation, orientation)
    stage = prim.GetStage()
    for body in cfg.material_binding_bodies:
        body_prim = stage.GetPrimAtPath(f"{prim_path}/{body}")
        if not body_prim.IsValid() or body_prim.IsInstanceProxy() or body_prim.IsInstance():
            raise ValueError(f"Material binding body '{body}' is not an editable prim under '{prim_path}'.")
        UsdShade.MaterialBindingAPI.Apply(body_prim)
        relationship = body_prim.CreateRelationship(PHYSICS_MATERIAL_BINDING, False)
        UsdShade.MaterialBindingAPI.SetMaterialBindingStrength(relationship, UsdShade.Tokens.strongerThanDescendants)
    return prim


@configclass
class BodyMaterialUsdFileCfg(sim_utils.UsdFileCfg):
    """``UsdFileCfg`` whose listed body prims (paths relative to the asset root) get a physics binding."""

    func: Callable = spawn_from_usd_with_body_material_bindings

    material_binding_bodies: tuple[str, ...] = ()
