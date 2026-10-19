# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Wuji Technology Co., Ltd.

"""The 54 mm / 120 g reorient cube."""

from __future__ import annotations

import isaaclab.sim as sim_utils
from isaaclab.assets import RigidObjectCfg

from wuji_isaaclab.tasks.reorient.config.wuji_hand2 import hand2_constants as K

CUBE_EDGE = 2.0 * K.CUBE_HALF_EXTENT

CUBE_PHYSICS_MATERIAL_CFG = sim_utils.RigidBodyMaterialCfg(
    static_friction=K.CUBE_FRICTION,
    dynamic_friction=K.CUBE_FRICTION,
    restitution=0.0,
    friction_combine_mode="max",
    restitution_combine_mode="average",
)
"""The max combine mode preserves the hand's friction at hand-cube contacts."""

REORIENT_CUBE_CFG = RigidObjectCfg(
    prim_path="{ENV_REGEX_NS}/Cube",
    spawn=sim_utils.CuboidCfg(
        size=(CUBE_EDGE, CUBE_EDGE, CUBE_EDGE),
        rigid_props=sim_utils.RigidBodyPropertiesCfg(
            solver_position_iteration_count=K.PHYSX_SOLVER_POSITION_ITERATIONS,
            solver_velocity_iteration_count=K.PHYSX_SOLVER_VELOCITY_ITERATIONS,
        ),
        # Explicit mass; PhysX derives the uniform-cube inertia (m a^2 / 6) from the box collider.
        mass_props=sim_utils.MassPropertiesCfg(mass=K.CUBE_MASS),
        collision_props=sim_utils.CollisionPropertiesCfg(collision_enabled=True),
        physics_material=CUBE_PHYSICS_MATERIAL_CFG,
        visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(0.85, 0.25, 0.2), roughness=0.6),
        activate_contact_sensors=True,
    ),
    init_state=RigidObjectCfg.InitialStateCfg(pos=tuple(K.CUBE_INIT_POS_W), rot=tuple(K.CUBE_INIT_QUAT_W)),
)
