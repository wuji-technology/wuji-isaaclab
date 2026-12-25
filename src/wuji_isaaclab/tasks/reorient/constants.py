# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Wuji Technology Co., Ltd.

from __future__ import annotations

from pathlib import Path

from wuji_isaaclab.assets.robots.wuji_hand2 import (
    HAND2_PALM_IN_MOUNT_POS,
    HAND2_PALM_IN_MOUNT_QUAT,
    HAND_FRICTION,
    pose_inv,
    pose_mul,
)

HAND2_DEFAULT_JOINT_POS: dict[str, float] = {
    "right_finger1_joint1": 0.8,
    "right_finger1_joint2": -0.3,
    "right_finger1_joint3": 0.5,
    "right_finger1_joint4": 0.4,
    "right_finger2_joint1": 0.45,
    "right_finger2_joint2": -0.15,
    "right_finger2_joint3": 0.8,
    "right_finger2_joint4": 0.5,
    "right_finger3_joint1": 0.45,
    "right_finger3_joint2": 0.0,
    "right_finger3_joint3": 0.9,
    "right_finger3_joint4": 0.3,
    "right_finger4_joint1": 0.6,
    "right_finger4_joint2": 0.15,
    "right_finger4_joint3": 1.1,
    "right_finger4_joint4": 0.2,
    "right_finger5_joint1": 1.2,
    "right_finger5_joint2": 0.2,
    "right_finger5_joint3": 0.8,
    "right_finger5_joint4": 0.4,
}

CAGE_BODIES: tuple[str, ...] = ("right_palm_link",) + tuple(
    f"right_finger{n}_link{k}" for n in range(1, 6) for k in range(1, 5)
)

# Reorient actuators: (stiffness N·m/rad, damping N·m·s/rad, effort limit N·m); the hand clamps a larger effort limit.
HAND2_REORIENT_DRIVE: dict[str, tuple[float, float, float]] = {
    "right_finger1_joint1": (1.354985, 0.04769, 0.8272),
    "right_finger1_joint2": (2.198821, 0.062838, 0.709),
    "right_finger1_joint3": (0.886467, 0.027982, 0.35),
    "right_finger1_joint4": (0.654026, 0.020457, 0.21),
    "right_finger2_joint1": (1.345207, 0.047402, 0.8272),
    "right_finger2_joint2": (0.88946, 0.027239, 0.3346),
    "right_finger2_joint3": (0.779361, 0.024489, 0.31),
    "right_finger2_joint4": (0.656424, 0.020508, 0.30),
    "right_finger3_joint1": (1.299313, 0.045699, 0.8272),
    "right_finger3_joint2": (0.942641, 0.027846, 0.3346),
    "right_finger3_joint3": (0.73725, 0.023408, 0.32),
    "right_finger3_joint4": (0.710314, 0.022366, 0.29),
    "right_finger4_joint1": (1.276892, 0.046209, 0.8272),
    "right_finger4_joint2": (1.013334, 0.028704, 0.3346),
    "right_finger4_joint3": (0.859159, 0.027436, 0.28),
    "right_finger4_joint4": (0.648064, 0.020448, 0.30),
    "right_finger5_joint1": (1.102915, 0.043816, 0.87),
    "right_finger5_joint2": (0.910201, 0.026593, 0.223),
    "right_finger5_joint3": (0.861968, 0.027476, 0.223),
    "right_finger5_joint4": (0.656704, 0.020611, 0.223),
}

HAND2_PALM_POS_W = (-0.0284999, 0.00300004, 0.500250158)
HAND2_PALM_QUAT_W = (0.5, 0.5, 0.5, 0.5)


HAND2_MOUNT_POS_W, HAND2_MOUNT_QUAT_W = pose_mul(
    HAND2_PALM_POS_W, HAND2_PALM_QUAT_W, *pose_inv(HAND2_PALM_IN_MOUNT_POS, HAND2_PALM_IN_MOUNT_QUAT)
)
"""Mount (articulation root) world pose that puts the palm at HAND2_PALM_POS_W / HAND2_PALM_QUAT_W."""

CUBE_HALF_EXTENT = 0.027
CUBE_MASS = 0.120
CUBE_FRICTION = 0.3
CUBE_INIT_POS_W = (-0.108, 0.0072, 0.5616)
CUBE_INIT_QUAT_W = (1.0, 0.0, 0.0, 0.0)

# With this off, TGS reports spurious joint_vel on joints held static under gravity.
PHYSX_ENABLE_EXTERNAL_FORCES_EVERY_ITERATION: bool = True

PHYSX_SOLVER_POSITION_ITERATIONS: int = 8
PHYSX_SOLVER_VELOCITY_ITERATIONS: int = 4

HAND_FRICTION_SCALE_RANGE = (0.7, 1.3)
CUBE_SIZE_SCALE_RANGE = (0.85, 1.15)
# Widens the training ranges only; play keeps the midpoints of the unwidened ranges.
CONTACT_DR_RANGE_EXPANSION = 0.25
# The expanded endpoints are rounded so the ranges are stable across platforms.
HAND_FRICTION_RANGE: tuple[float, float] = tuple(
    HAND_FRICTION
    * round(
        scale + direction * CONTACT_DR_RANGE_EXPANSION * (HAND_FRICTION_SCALE_RANGE[1] - HAND_FRICTION_SCALE_RANGE[0]),
        15,
    )
    for scale, direction in zip(HAND_FRICTION_SCALE_RANGE, (-1, 1), strict=True)
)

# MuJoCo base solref/solimp that the cover/pad multipliers (and the calibration's MuJoCo grid) scale.
HAND_CONTACT_SOLREF: tuple[float, float] = (0.02, 1.5)
HAND_CONTACT_SOLIMP: tuple[float, float, float, float, float] = (0.9, 0.95, 0.001, 0.5, 2.0)
HAND_COVER_CONTACT_SCALE_RANGES: dict[str, tuple[float, float]] = {
    "timeconst": (1.0, 2.0),
    "dampratio": (0.8, 1.2),
    "width": (2.0, 5.0),
    "dmin": (0.5, 1.0),
}
HAND_PAD_CONTACT_SCALE_RANGES: dict[str, tuple[float, float]] = {
    "timeconst": (1.0, 2.0),
    "dampratio": (0.8, 1.2),
    "width": (1.0, 2.0),
    "dmin": (0.5, 1.0),
}
MJLAB_TIMESTEP = 0.01
# Keep timeconst >= 2 * dt and dmin <= dmax after expanding the training ranges.
CONTACT_TIMECONST_SCALE_MIN = 2.0 * MJLAB_TIMESTEP / HAND_CONTACT_SOLREF[0]
CONTACT_DMIN_SCALE_MAX = HAND_CONTACT_SOLIMP[1] / HAND_CONTACT_SOLIMP[0]

CONTACT_REST_OFFSET_JITTER = 0.0005

CONTACT_GRID_STIFFNESS_LEVELS = 94
CONTACT_GRID_DAMPING_RATIO_LEVELS = 12
CONTACT_GRID_FRICTION_LEVELS = 32
HAND_CONTACT_MATERIAL_SCOPE = "/World/ContactMaterials"

# "multiplier": MuJoCo multipliers through the calibration table; "physx": K, damping ratio, r0 drawn directly.
CONTACT_DR_SPACES: tuple[str, ...] = ("multiplier", "physx")
CONTACT_CALIBRATION_PATH = Path(__file__).parent / "config" / "wuji_hand2" / "soft_contact_calibration.json"
PHYSX_DR_STIFFNESS_RANGE: tuple[float, float] = (27_000.0, 227_275.0)
PHYSX_DR_DAMPING_RATIO_RANGE: tuple[float, float] = (0.7, 2.0)
# r0 (m); the shape rest offset written is -r0, i.e. cover in [-1.9, 0.3] mm and pad in [-1.0, 0.3] mm.
PHYSX_DR_REST_OFFSET_RANGES: dict[str, tuple[float, float]] = {"cover": (-0.3e-3, 1.9e-3), "pad": (-0.3e-3, 1.0e-3)}
# Unwidened, unlike HAND_FRICTION_RANGE.
PHYSX_DR_FRICTION_RANGE: tuple[float, float] = tuple(HAND_FRICTION * scale for scale in HAND_FRICTION_SCALE_RANGE)
