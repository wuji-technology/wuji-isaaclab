# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Wuji Technology Co., Ltd.

"""WUJI Hand 2 right-hand asset constants and articulation.

Task names map to the vendor USD names through the *_USD_NAMES tables.
Quaternions are (w, x, y, z); positions are metres; angles are radians.
"""

from __future__ import annotations

import math

import isaaclab.sim as sim_utils
import wuji_hand2_2_description
from isaaclab.assets import ArticulationCfg

from wuji_isaaclab.assets.robots.body_material_spawner import BodyMaterialUsdFileCfg
from wuji_isaaclab.assets.robots.wuji_hand2_joints import HAND2_JOINT_NAMES, HAND2_JOINT_USD_NAMES

# The glove variant has the same bodies, joints and colliders as right_with_cover; only the visual materials differ.
WUJI_HAND2_USD_PATH = str(wuji_hand2_2_description.root() / "usd/right_with_glove/wujihand2_2_glove.usd")

_FINGER_USD_STEMS = ("thumb", "index_finger", "middle_finger", "ring_finger", "pinky")

_LINK_USD_SUFFIX = {1: "proximal", 2: "proximal_abd", 3: "middle", 4: "distal"}
_LINK1_COVER_USD_NAMES = {
    1: "r_thumb_palm_cover",
    2: "r_index_palm_cover",
    3: "r_middle_palm_cover",
    4: "r_ring_palm_cover",
    5: "r_pinky_proximal_cover",
}
_PALM_COVER_PARTS = {
    "adductor_pollicis": "r_adductor_pollicis_cover",
    "thenar": "r_thenar_cover",
    "midpalm": "r_midpalm_cover",
    "hypothenar": "r_hypothenar_cover",
    "index": "r_palm_index_cover",
    "middle": "r_palm_middle_cover",
    "ring": "r_palm_ring_cover",
}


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
        names[f"right_finger{finger}_link1_cover"] = _LINK1_COVER_USD_NAMES[finger]
        if finger != 1:
            names[f"right_finger{finger}_link2_cover"] = f"r_{stem}_proximal_abd_cover"
        names[f"right_finger{finger}_link3_cover"] = f"r_{stem}_middle_cover"
    for part, usd in _PALM_COVER_PARTS.items():
        names[f"right_palm_{part}_cover"] = usd
    return names


HAND2_BODY_USD_NAMES: dict[str, str] = _body_usd_names()
HAND2_PALM_COVER_BODIES: tuple[str, ...] = tuple(f"right_palm_{part}_cover" for part in _PALM_COVER_PARTS)

TIP_CONTACT_BODIES: tuple[str, ...] = tuple(f"right_finger{n}_link4" for n in range(1, 6)) + tuple(
    f"right_finger{n}_tip_sensor" for n in range(1, 6)
)

PALM_OBJECT_BODIES: tuple[str, ...] = (
    ("right_palm_link",)
    + HAND2_PALM_COVER_BODIES
    + tuple(
        name
        for n in range(1, 6)
        for name in (
            f"right_finger{n}_link1",
            f"right_finger{n}_link1_cover",
            f"right_finger{n}_link2",
            *((f"right_finger{n}_link2_cover",) if n != 1 else ()),
        )
    )
)

DISTAL_OBJECT_BODIES: tuple[str, ...] = tuple(
    name
    for n in range(1, 6)
    for name in (
        f"right_finger{n}_link3",
        f"right_finger{n}_link3_cover",
        f"right_finger{n}_link4",
        f"right_finger{n}_tip_sensor",
    )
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
        f"right_finger{n}_link1_cover",
        *((f"right_finger{n}_link2_cover",) if n != 1 else ()),
        f"right_finger{n}_link3_cover",
    )
)

FINGERTIP_SITE_BODIES: tuple[str, ...] = tuple(f"right_finger{n}_tip" for n in range(1, 6))
"""The MJCF tip sites exist in the USD as bodies (r_*_tip) of negligible mass."""

FINGERTIP_BODIES: tuple[str, ...] = tuple(f"right_finger{n}_link4" for n in range(1, 6))

HAND_COLLIDER_BODIES: tuple[str, ...] = (
    ("right_vendor_mount", "right_palm_link") + HAND2_PALM_COVER_BODIES + FINGER_BODIES
)

HAND_COVER_COLLIDER_BODIES: tuple[str, ...] = tuple(
    name for name in HAND_COLLIDER_BODIES if HAND2_BODY_USD_NAMES[name].endswith("_cover")
)
HAND_PAD_COLLIDER_BODIES: tuple[str, ...] = tuple(
    name for name in HAND_COLLIDER_BODIES if HAND2_BODY_USD_NAMES[name].endswith("_tip_sensor_frame")
)
HAND_SKELETON_COLLIDER_BODIES: tuple[str, ...] = tuple(
    name for name in HAND_COLLIDER_BODIES if name not in HAND_COVER_COLLIDER_BODIES + HAND_PAD_COLLIDER_BODIES
)

HAND2_PALM_NORMAL_AXIS = 1
"""Palm normal is the palm body's local +Y axis."""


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

HAND2_TAG_IN_MOUNT_POS = (0.0, 0.037408, 0.034737)
HAND2_TAG_IN_MOUNT_QUAT = (0.5, -0.5, -0.5, -0.5)

HAND_FRICTION = 0.7


HAND2_USD_JOINT_NAMES: tuple[str, ...] = tuple(HAND2_JOINT_USD_NAMES[name] for name in HAND2_JOINT_NAMES)
"""USD joint names in deployment order; select with ``preserve_order=True`` to get the deployment order back."""


WUJI_HAND2_CFG = ArticulationCfg(
    prim_path="{ENV_REGEX_NS}/Robot",
    spawn=BodyMaterialUsdFileCfg(
        usd_path=WUJI_HAND2_USD_PATH,
        activate_contact_sensors=True,
        articulation_props=sim_utils.ArticulationRootPropertiesCfg(),
        material_binding_bodies=tuple(HAND2_BODY_USD_NAMES[name] for name in HAND_COLLIDER_BODIES),
    ),
    init_state=ArticulationCfg.InitialStateCfg(
        joint_pos={".*": 0.0},
        joint_vel={".*": 0.0},
    ),
    soft_joint_pos_limit_factor=0.9,
)
"""Hand articulation without actuators: each task config sets its own gains and torque limits."""
