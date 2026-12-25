# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Wuji Technology Co., Ltd.

"""Pen-spin WUJI Hand 2: the shared hand USD with the identified actuator; joint friction is a torque in Isaac Sim 5."""

from __future__ import annotations

import copy

from isaaclab.actuators import ImplicitActuatorCfg
from isaaclab.assets import ArticulationCfg
from isaaclab.utils import configclass

from wuji_isaaclab.assets.robots.wuji_hand2 import HAND2_JOINT_USD_NAMES, WUJI_HAND2_CFG
from wuji_isaaclab.tasks.pen_spin.constants import (
    PEN_SPIN_HAND2_DAMPING,
    PEN_SPIN_HAND2_FRICTIONLOSS,
    PEN_SPIN_HAND2_KP,
    PEN_SPIN_HAND2_KV,
    PEN_SPIN_HAND2_TORQUE_LIMIT,
    PHYSX_SOLVER_POSITION_ITERATIONS,
    PHYSX_SOLVER_VELOCITY_ITERATIONS,
    RIGHT_FINGER_JOINT_NAMES,
    finger_joint_usd_names,
    pen_spin_mount_pose,
)

__all__ = ["PenSpinFingerActuatorCfg", "pen_spin_finger_actuator_cfg", "pen_spin_hand2_cfg", "pen_spin_joint_table"]


def pen_spin_joint_table(values) -> dict[str, float]:
    """A finger-major table (deploy order) as the ``{usd joint name: value}`` dict the actuator cfg takes."""
    return {
        HAND2_JOINT_USD_NAMES[name]: float(value) for name, value in zip(RIGHT_FINGER_JOINT_NAMES, values, strict=True)
    }


@configclass
class PenSpinFingerActuatorCfg(ImplicitActuatorCfg):
    """Implicit drive whose ``damping`` is the servo velocity gain plus the passive joint damping."""

    servo_damping: dict[str, float] | None = None
    """Servo velocity gain (N·m·s/rad) without the passive damping in ``damping``; exported as ``kd_nm_s_per_rad``."""


def pen_spin_finger_actuator_cfg() -> PenSpinFingerActuatorCfg:
    damping = tuple(kv + dj for kv, dj in zip(PEN_SPIN_HAND2_KV, PEN_SPIN_HAND2_DAMPING, strict=True))
    return PenSpinFingerActuatorCfg(
        joint_names_expr=list(finger_joint_usd_names()),
        stiffness=pen_spin_joint_table(PEN_SPIN_HAND2_KP),
        damping=pen_spin_joint_table(damping),
        servo_damping=pen_spin_joint_table(PEN_SPIN_HAND2_KV),
        effort_limit_sim=pen_spin_joint_table(PEN_SPIN_HAND2_TORQUE_LIMIT),
        friction=pen_spin_joint_table(PEN_SPIN_HAND2_FRICTIONLOSS),
        dynamic_friction=pen_spin_joint_table(PEN_SPIN_HAND2_FRICTIONLOSS),
        viscous_friction=0.0,
    )


def pen_spin_hand2_cfg() -> ArticulationCfg:
    """Pen-spin hand articulation; its contact materials are bound later by the ``hand_contact_materials`` event."""
    cfg = copy.deepcopy(WUJI_HAND2_CFG)
    cfg.spawn.articulation_props.solver_position_iteration_count = PHYSX_SOLVER_POSITION_ITERATIONS
    cfg.spawn.articulation_props.solver_velocity_iteration_count = PHYSX_SOLVER_VELOCITY_ITERATIONS
    mount_pos, mount_quat = pen_spin_mount_pose()
    cfg.init_state.pos = tuple(mount_pos)
    cfg.init_state.rot = tuple(mount_quat)
    cfg.init_state.joint_pos = {".*": 0.0}
    cfg.init_state.joint_vel = {".*": 0.0}
    cfg.actuators = {"fingers": pen_spin_finger_actuator_cfg()}
    return cfg
