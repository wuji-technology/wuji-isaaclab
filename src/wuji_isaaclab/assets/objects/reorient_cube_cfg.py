# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Wuji Technology Co., Ltd.

"""The 54 mm / 120 g reorient cube with its tag faces."""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path

import isaaclab.sim as sim_utils
from isaaclab.assets import RigidObjectCfg
from isaaclab.sim.spawners.shapes import spawn_cuboid
from isaaclab.sim.utils import clone
from isaaclab.utils import configclass

from wuji_isaaclab.tasks.reorient.constants import (
    CUBE_FRICTION,
    CUBE_HALF_EXTENT,
    CUBE_INIT_POS_W,
    CUBE_INIT_QUAT_W,
    CUBE_MASS,
    PHYSX_SOLVER_POSITION_ITERATIONS,
    PHYSX_SOLVER_VELOCITY_ITERATIONS,
)

CUBE_EDGE = 2.0 * CUBE_HALF_EXTENT

CUBE_PHYSICS_MATERIAL_CFG = sim_utils.RigidBodyMaterialCfg(
    static_friction=CUBE_FRICTION,
    dynamic_friction=CUBE_FRICTION,
    restitution=0.0,
    friction_combine_mode="max",
    restitution_combine_mode="average",
)
"""The max combine mode preserves the hand's friction at hand-cube contacts."""

CUBE_TAGS_USD_PATH = str(Path(__file__).resolve().parent / "cube/cube_tags.usda")


@clone
def spawn_tagged_cuboid(prim_path, cfg, translation=None, orientation=None, **kwargs):
    """The cuboid of ``spawn_cuboid`` plus the visual-only tag faces referenced under ``{prim_path}/tags``."""
    prim = spawn_cuboid.__wrapped__(prim_path, cfg, translation, orientation, **kwargs)
    tags = prim.GetStage().DefinePrim(f"{prim_path}/tags", "Xform")
    tags.GetReferences().AddReference(cfg.tags_usd_path)
    return prim


@configclass
class TaggedCuboidCfg(sim_utils.CuboidCfg):
    func: Callable = spawn_tagged_cuboid
    tags_usd_path: str = CUBE_TAGS_USD_PATH


REORIENT_CUBE_CFG = RigidObjectCfg(
    prim_path="{ENV_REGEX_NS}/Cube",
    spawn=TaggedCuboidCfg(
        size=(CUBE_EDGE, CUBE_EDGE, CUBE_EDGE),
        rigid_props=sim_utils.RigidBodyPropertiesCfg(
            solver_position_iteration_count=PHYSX_SOLVER_POSITION_ITERATIONS,
            solver_velocity_iteration_count=PHYSX_SOLVER_VELOCITY_ITERATIONS,
        ),
        # Explicit mass; PhysX derives the uniform-cube inertia (m a^2 / 6) from the box collider.
        mass_props=sim_utils.MassPropertiesCfg(mass=CUBE_MASS),
        collision_props=sim_utils.CollisionPropertiesCfg(collision_enabled=True),
        physics_material=CUBE_PHYSICS_MATERIAL_CFG,
        visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(0.85, 0.25, 0.2), roughness=0.6),
        activate_contact_sensors=True,
    ),
    init_state=RigidObjectCfg.InitialStateCfg(pos=tuple(CUBE_INIT_POS_W), rot=tuple(CUBE_INIT_QUAT_W)),
)
