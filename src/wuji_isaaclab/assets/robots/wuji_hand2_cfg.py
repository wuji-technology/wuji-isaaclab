# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Wuji Technology Co., Ltd.

"""Wuji Hand 2 right-hand articulation for the reorient task."""

from __future__ import annotations

import isaaclab.sim as sim_utils
from isaaclab.actuators import ImplicitActuatorCfg
from isaaclab.assets import ArticulationCfg

from wuji_isaaclab import WUJI_HAND2_USD_PATH
from wuji_isaaclab.tasks.reorient.config.wuji_hand2 import hand2_constants as K

HAND2_USD_JOINT_NAMES: tuple[str, ...] = tuple(K.HAND2_JOINT_USD_NAMES[name] for name in K.HAND2_JOINT_NAMES)
"""USD joint names in deployment order; select with ``preserve_order=True`` to get the deployment order back."""

_TASK_TO_USD = K.HAND2_JOINT_USD_NAMES


def _drive_field(index: int) -> dict[str, float]:
    return {_TASK_TO_USD[name]: float(K.HAND2_DRIVE[name][index]) for name in K.HAND2_JOINT_NAMES}


HAND2_FINGER_ACTUATOR_CFG = ImplicitActuatorCfg(
    joint_names_expr=list(HAND2_USD_JOINT_NAMES),
    stiffness=_drive_field(0),
    damping=_drive_field(1),
    effort_limit_sim=_drive_field(2),
    velocity_limit_sim=K.HAND2_VELOCITY_LIMIT,
    armature=_drive_field(3),
    friction=0.0,
)

WUJI_HAND2_CFG = ArticulationCfg(
    prim_path="{ENV_REGEX_NS}/Robot",
    spawn=sim_utils.UsdFileCfg(
        usd_path=WUJI_HAND2_USD_PATH,
        activate_contact_sensors=True,
        articulation_props=sim_utils.ArticulationRootPropertiesCfg(
            solver_position_iteration_count=K.PHYSX_SOLVER_POSITION_ITERATIONS,
            solver_velocity_iteration_count=K.PHYSX_SOLVER_VELOCITY_ITERATIONS,
        ),
    ),
    init_state=ArticulationCfg.InitialStateCfg(
        pos=tuple(K.HAND2_MOUNT_POS_W),
        rot=tuple(K.HAND2_MOUNT_QUAT_W),
        joint_pos={_TASK_TO_USD[name]: value for name, value in K.HAND2_DEFAULT_JOINT_POS.items()},
        joint_vel={".*": 0.0},
    ),
    actuators={"fingers": HAND2_FINGER_ACTUATOR_CFG},
    soft_joint_pos_limit_factor=0.9,
)
