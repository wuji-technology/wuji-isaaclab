# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Wuji Technology Co., Ltd.

"""Tagged pen: a hand-written USD because ``sim_utils`` shape cfgs cannot build a multi-collider rigid body."""

from __future__ import annotations

from pathlib import Path

import isaaclab.sim as sim_utils
from isaaclab.assets import RigidObjectCfg

from wuji_isaaclab.tasks.pen_spin.constants import (
    PEN_MASS_KG,
    PHYSX_SOLVER_POSITION_ITERATIONS,
    PHYSX_SOLVER_VELOCITY_ITERATIONS,
)

PEN_USD_PATH = str(Path(__file__).resolve().parent / "pen/pen.usda")

PEN_CFG = RigidObjectCfg(
    prim_path="{ENV_REGEX_NS}/Pen",
    spawn=sim_utils.UsdFileCfg(
        usd_path=PEN_USD_PATH,
        rigid_props=sim_utils.RigidBodyPropertiesCfg(
            solver_position_iteration_count=PHYSX_SOLVER_POSITION_ITERATIONS,
            solver_velocity_iteration_count=PHYSX_SOLVER_VELOCITY_ITERATIONS,
        ),
        mass_props=sim_utils.MassPropertiesCfg(mass=PEN_MASS_KG),
        collision_props=sim_utils.CollisionPropertiesCfg(collision_enabled=True),
        activate_contact_sensors=True,
    ),
    # Spawn pose only; events.reset_to_reference_state overwrites it on every reset.
    init_state=RigidObjectCfg.InitialStateCfg(pos=(0.0, 0.0, 0.6), rot=(1.0, 0.0, 0.0, 0.0)),
)

__all__ = ["PEN_CFG", "PEN_USD_PATH"]
