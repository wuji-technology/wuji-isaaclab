# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Wuji Technology Co., Ltd.

"""Wuji Hand 2 right-hand constants for the reorient task.

Task names map to the vendor USD names through the *_USD_NAMES tables.
Quaternions are (w, x, y, z); positions are metres; angles are radians.
"""

from __future__ import annotations

import math

_FINGER_USD_STEMS = ("thumb", "index_finger", "middle_finger", "ring_finger", "pinky")

HAND2_JOINT_NAMES: tuple[str, ...] = tuple(
    f"right_finger{finger}_joint{joint}" for finger in range(1, 6) for joint in range(1, 5)
)

HAND2_JOINT_USD_NAMES: dict[str, str] = {
    "right_finger1_joint1": "r_thumb_cmc_flex",
    "right_finger1_joint2": "r_thumb_cmc_abd",
    "right_finger1_joint3": "r_thumb_mcp",
    "right_finger1_joint4": "r_thumb_ip",
    "right_finger2_joint1": "r_index_finger_mcp_flex",
    "right_finger2_joint2": "r_index_finger_mcp_abd",
    "right_finger2_joint3": "r_index_finger_pip",
    "right_finger2_joint4": "r_index_finger_dip",
    "right_finger3_joint1": "r_middle_finger_mcp_flex",
    "right_finger3_joint2": "r_middle_finger_mcp_abd",
    "right_finger3_joint3": "r_middle_finger_pip",
    "right_finger3_joint4": "r_middle_finger_dip",
    "right_finger4_joint1": "r_ring_finger_mcp_flex",
    "right_finger4_joint2": "r_ring_finger_mcp_abd",
    "right_finger4_joint3": "r_ring_finger_pip",
    "right_finger4_joint4": "r_ring_finger_dip",
    "right_finger5_joint1": "r_pinky_mcp_flex",
    "right_finger5_joint2": "r_pinky_mcp_abd",
    "right_finger5_joint3": "r_pinky_pip",
    "right_finger5_joint4": "r_pinky_dip",
}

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

# (stiffness N·m/rad, damping N·m·s/rad, effort limit N·m, armature kg·m²)
HAND2_DRIVE: dict[str, tuple[float, float, float, float]] = {
    "right_finger1_joint1": (1.354985, 0.04769, 1.02, 0.0005),
    "right_finger1_joint2": (2.198821, 0.062838, 0.83, 0.0005),
    "right_finger1_joint3": (0.886467, 0.027982, 0.35, 0.0002),
    "right_finger1_joint4": (0.654026, 0.020457, 0.21, 0.0002),
    "right_finger2_joint1": (1.345207, 0.047402, 1.05, 0.0005),
    "right_finger2_joint2": (0.88946, 0.027239, 0.38, 0.0002),
    "right_finger2_joint3": (0.779361, 0.024489, 0.31, 0.0002),
    "right_finger2_joint4": (0.656424, 0.020508, 0.30, 0.0002),
    "right_finger3_joint1": (1.299313, 0.045699, 1.06, 0.0005),
    "right_finger3_joint2": (0.942641, 0.027846, 0.39, 0.0002),
    "right_finger3_joint3": (0.73725, 0.023408, 0.32, 0.0002),
    "right_finger3_joint4": (0.710314, 0.022366, 0.29, 0.0002),
    "right_finger4_joint1": (1.276892, 0.046209, 1.02, 0.0005),
    "right_finger4_joint2": (1.013334, 0.028704, 0.41, 0.0002),
    "right_finger4_joint3": (0.859159, 0.027436, 0.28, 0.0002),
    "right_finger4_joint4": (0.648064, 0.020448, 0.30, 0.0002),
    "right_finger5_joint1": (1.102915, 0.043816, 0.87, 0.0005),
    "right_finger5_joint2": (0.910201, 0.026593, 0.36, 0.0002),
    "right_finger5_joint3": (0.861968, 0.027476, 0.28, 0.0002),
    "right_finger5_joint4": (0.656704, 0.020611, 0.30, 0.0002),
}

# Not a hardware limit: it only has to stay above anything the fingers ever reach.
HAND2_VELOCITY_LIMIT = 100.0

_LINK_USD_SUFFIX = {1: "proximal", 2: "proximal_abd", 3: "middle", 4: "distal"}


def _body_usd_names() -> dict[str, str]:
    names = {
        "right_palm_link": "r_wrist",
        "right_vendor_mount": "r_mount",
    }
    for finger, stem in enumerate(_FINGER_USD_STEMS, start=1):
        for link, suffix in _LINK_USD_SUFFIX.items():
            names[f"right_finger{finger}_link{link}"] = f"r_{stem}_{suffix}"
        names[f"right_finger{finger}_tip_sensor"] = f"r_{stem}_tip_sensor_frame"
        names[f"right_finger{finger}_tip"] = f"r_{stem}_tip"
    return names


HAND2_BODY_USD_NAMES: dict[str, str] = _body_usd_names()

TIP_CONTACT_BODIES: tuple[str, ...] = tuple(f"right_finger{n}_link4" for n in range(1, 6)) + tuple(
    f"right_finger{n}_tip_sensor" for n in range(1, 6)
)

PALM_OBJECT_BODIES: tuple[str, ...] = ("right_palm_link",) + tuple(
    name
    for n in range(1, 6)
    for name in (
        f"right_finger{n}_link1",
        f"right_finger{n}_link2",
    )
)

DISTAL_OBJECT_BODIES: tuple[str, ...] = tuple(
    name
    for n in range(1, 6)
    for name in (f"right_finger{n}_link3", f"right_finger{n}_link4", f"right_finger{n}_tip_sensor")
)

FINGER_BODIES: tuple[str, ...] = tuple(
    name
    for n in range(1, 6)
    for name in (
        f"right_finger{n}_link1",
        f"right_finger{n}_link2",
        f"right_finger{n}_link3",
        f"right_finger{n}_link4",
        f"right_finger{n}_tip_sensor",
    )
)

CAGE_BODIES: tuple[str, ...] = ("right_palm_link",) + tuple(
    f"right_finger{n}_link{k}" for n in range(1, 6) for k in range(1, 5)
)

FINGERTIP_SITE_BODIES: tuple[str, ...] = tuple(f"right_finger{n}_tip" for n in range(1, 6))
"""The MJCF tip sites exist in the USD as massless bodies (r_*_tip)."""

FINGERTIP_BODIES: tuple[str, ...] = tuple(f"right_finger{n}_link4" for n in range(1, 6))

HAND_COLLIDER_BODIES: tuple[str, ...] = ("right_vendor_mount", "right_palm_link") + FINGER_BODIES

HAND2_PALM_NORMAL_AXIS = 1
"""Palm normal is the palm body's local +Y axis."""

HAND2_PALM_POS_W = (-0.0284999, 0.00300004, 0.500250158)
HAND2_PALM_QUAT_W = (0.5, 0.5, 0.5, 0.5)


def quat_normalize(q: tuple[float, float, float, float]) -> tuple[float, float, float, float]:
    norm = math.sqrt(sum(v * v for v in q))
    return tuple(v / norm for v in q)


def quat_mul(a, b) -> tuple[float, float, float, float]:
    aw, ax, ay, az = a
    bw, bx, by, bz = b
    return (
        aw * bw - ax * bx - ay * by - az * bz,
        aw * bx + ax * bw + ay * bz - az * by,
        aw * by - ax * bz + ay * bw + az * bx,
        aw * bz + ax * by - ay * bx + az * bw,
    )


def quat_conj(q) -> tuple[float, float, float, float]:
    return (q[0], -q[1], -q[2], -q[3])


def quat_rotate(q, v) -> tuple[float, float, float]:
    return quat_mul(quat_mul(q, (0.0, *v)), quat_conj(q))[1:]


def pose_mul(pos_a, quat_a, pos_b, quat_b):
    """Compose poses: (a) then (b) in a's frame, i.e. ``T_a * T_b``."""
    rotated = quat_rotate(quat_a, pos_b)
    return tuple(pa + r for pa, r in zip(pos_a, rotated, strict=True)), quat_normalize(quat_mul(quat_a, quat_b))


def pose_inv(pos, quat):
    inv = quat_conj(quat_normalize(quat))
    return tuple(-v for v in quat_rotate(inv, pos)), inv


HAND2_PALM_IN_MOUNT_POS = (0.00300045189842, 0.0, -0.0284982808512)
HAND2_PALM_IN_MOUNT_QUAT = quat_normalize((1.0, 0.0, 0.0, 8.16917923e-06))

HAND2_MOUNT_POS_W, HAND2_MOUNT_QUAT_W = pose_mul(
    HAND2_PALM_POS_W, HAND2_PALM_QUAT_W, *pose_inv(HAND2_PALM_IN_MOUNT_POS, HAND2_PALM_IN_MOUNT_QUAT)
)
"""Mount (articulation root) world pose that puts the palm at HAND2_PALM_POS_W / HAND2_PALM_QUAT_W."""

HAND2_TAG_IN_MOUNT_POS = (0.0, 0.037408, 0.034737)
HAND2_TAG_IN_MOUNT_QUAT = (0.5, -0.5, -0.5, -0.5)

CUBE_HALF_EXTENT = 0.027
CUBE_MASS = 0.120
CUBE_FRICTION = 0.3
CUBE_INIT_POS_W = (-0.108, 0.0072, 0.5616)
CUBE_INIT_QUAT_W = (1.0, 0.0, 0.0, 0.0)

# With this off, TGS reports up to 0.1696 rad/s joint_vel on joints held static under gravity (7.4e-5 rad/s on).
PHYSX_ENABLE_EXTERNAL_FORCES_EVERY_ITERATION: bool = True

PHYSX_SOLVER_POSITION_ITERATIONS: int = 8
PHYSX_SOLVER_VELOCITY_ITERATIONS: int = 4

HAND_FRICTION = 0.7
HAND_FRICTION_SCALE_RANGE = (0.7, 1.3)
CUBE_SIZE_SCALE_RANGE = (0.85, 1.15)
