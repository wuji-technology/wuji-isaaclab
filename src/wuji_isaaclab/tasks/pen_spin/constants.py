# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Wuji Technology Co., Ltd.

"""Pen-spin task constants for the right WUJI Hand 2. Quaternions (w, x, y, z), metres, radians."""

from __future__ import annotations

# Deploy contract: the wuji-mjlab deploy/pen_spin runtime builds its 155-D observation in this joint / link order.
RIGHT_FINGER_JOINT_NAMES = tuple(
    f"right_finger{finger}_joint{joint}" for finger in range(1, 6) for joint in range(1, 5)
)
RIGHT_HAND_LINK_NAMES = ("right_palm_link",) + tuple(
    f"right_finger{finger}_link{link}" for finger in range(1, 6) for link in range(1, 5)
)

# right_palm_link world pose (pos, quat), shared by clips and sim; not reorient's. Root pose: pen_spin_mount_pose().
RIGHT_FIXED_WRIST_POSE_W = (
    -0.028110361960901435,
    0.00300004,
    0.4952974018391883,
    0.5416752204197018,
    0.45451947767204376,
    0.45451947767204376,
    0.5416752204197018,
)

HARDWARE_PEN_LENGTH_M = 0.250
"""Overall length, including the two end blocks."""
HARDWARE_PEN_DIAMETER_M = 0.0149
PEN_MASS_KG = 0.030
PEN_END_BLOCK_SIZE_M = (0.018, 0.018, 0.036)
PEN_SHAFT_AXIS = 0
"""Pen body frame: shaft along +X, the ``A_top`` end block at +X."""
AXIS_POINT_RADIUS_M = 0.10
"""The two shaft points (+-0.10 m along +X) that carry pen position and direction in observations and rewards."""
OBJECT_POSITION_TANH_SCALE_M = 0.15
PEN_DIAMETER_DR_RANGE_M = (0.014, 0.016)
PEN_LENGTH_DR_RANGE_M = (0.205, 0.265)

CONTROL_DT_S = 0.02
"""50 Hz; must equal the clip frame_dt (the command advances one frame per control step)."""
PHYSX_SOLVER_POSITION_ITERATIONS: int = 8
PHYSX_SOLVER_VELOCITY_ITERATIONS: int = 4
ACTION_SCALE = 0.5
ACTION_RESIDUAL_CLIP = (-0.6, 0.6)
ACTION_EMA_ALPHA = 0.5

HAND2_CONTACT_CONDIM = 4
HAND2_MUJOCO_IMPRATIO = 2.0
HAND_FRICTION = 0.7

# Pen-spin actuator PD gains, torque limits and passive joint friction/damping, finger-major. Servo kp (N·m/rad),
# kd (N·m·s/rad) and torque limit (N·m) are MIT_V2 control-mode values, which the export writes to config.json.
# DAMPING (passive viscous, N·m·s/rad) and FRICTIONLOSS (Coulomb, N·m) go with those gains.
PEN_SPIN_HAND2_KP = (
    2.3951028064,
    2.0528625360,
    1.2832562425,
    0.7696062935,
    2.3951028064,
    0.9688121362,
    0.9688121362,
    0.9688121362,
    2.3951028064,
    0.9688121362,
    0.9688121362,
    0.9688121362,
    2.3951028064,
    0.9688121362,
    0.9688121362,
    0.9688121362,
    2.5833060008,
    0.6456817285,
    0.6456817285,
    0.6456817285,
)
PEN_SPIN_HAND2_KV = (
    0.0598775725,
    0.0479001260,
    0.0213876044,
    0.0128267717,
    0.0598775725,
    0.0226056166,
    0.0161468692,
    0.0161468692,
    0.0598775725,
    0.0226056166,
    0.0161468692,
    0.0161468692,
    0.0598775725,
    0.0226056166,
    0.0161468692,
    0.0161468692,
    0.0645826526,
    0.0150659071,
    0.0107613623,
    0.0107613623,
)
PEN_SPIN_HAND2_TORQUE_LIMIT = (
    0.6204000000,
    0.5317500000,
    0.3324000000,
    0.1993500000,
    0.6204000000,
    0.2509500000,
    0.2509500000,
    0.2509500000,
    0.6204000000,
    0.2509500000,
    0.2509500000,
    0.2509500000,
    0.6204000000,
    0.2509500000,
    0.2509500000,
    0.2509500000,
    0.6691500000,
    0.1672500000,
    0.1672500000,
    0.1672500000,
)
PEN_SPIN_HAND2_DAMPING = (
    0.0000000000,
    0.0012700909,
    0.0003842505,
    0.0005752267,
    0.0009245210,
    0.0000000000,
    0.0001400406,
    0.0000000000,
    0.0007166368,
    0.0000000000,
    0.0003617493,
    0.0000000000,
    0.0004917249,
    0.0000000000,
    0.0000643885,
    0.0000000000,
    0.0000000000,
    0.0000000000,
    0.0003373291,
    0.0002461359,
)
PEN_SPIN_HAND2_JOINT_RANGE = (
    (-1.187, 1.291),
    (-1.484, 0.698),
    (-1.047, 1.57),
    (-1.047, 1.57),
    (-1.047, 1.57),
    (-0.698, 0.698),
    (-1.047, 2.094),
    (-1.047, 1.57),
    (-1.047, 1.57),
    (-0.698, 0.698),
    (-1.047, 2.094),
    (-1.047, 1.57),
    (-1.047, 1.57),
    (-0.698, 0.698),
    (-1.047, 2.094),
    (-1.047, 1.57),
    (-1.047, 1.57),
    (-0.698, 0.698),
    (-1.047, 2.094),
    (-1.047, 1.57),
)
PEN_SPIN_HAND2_FRICTIONLOSS = (
    0.0330734115,
    0.0171794080,
    0.0143484559,
    0.0060165180,
    0.0208433447,
    0.0090521878,
    0.0124801720,
    0.0074300492,
    0.0180364914,
    0.0300818861,
    0.0090732481,
    0.0103079267,
    0.0198515514,
    0.0263903084,
    0.0146895887,
    0.0116227645,
    0.0354395947,
    0.0261532428,
    0.0116306819,
    0.0078157928,
)
# Constant offset the action term adds to every commanded joint target, radians.
PEN_SPIN_HAND2_TARGET_BIAS = (0.0,) * 20


def pen_spin_mount_pose() -> tuple[tuple[float, float, float], tuple[float, float, float, float]]:
    """World pose of the articulation root (vendor mount) that puts right_palm_link at RIGHT_FIXED_WRIST_POSE_W."""
    from wuji_isaaclab.assets.robots.wuji_hand2 import (
        HAND2_PALM_IN_MOUNT_POS,
        HAND2_PALM_IN_MOUNT_QUAT,
        pose_inv,
        pose_mul,
    )

    palm_pos, palm_quat = RIGHT_FIXED_WRIST_POSE_W[:3], RIGHT_FIXED_WRIST_POSE_W[3:]
    return pose_mul(palm_pos, palm_quat, *pose_inv(HAND2_PALM_IN_MOUNT_POS, HAND2_PALM_IN_MOUNT_QUAT))


def finger_joint_usd_names() -> tuple[str, ...]:
    """USD joint names in deploy (finger-major) order; select with preserve_order=True (needs Kit: asset import)."""
    from wuji_isaaclab.assets.robots.wuji_hand2 import HAND2_JOINT_USD_NAMES

    return tuple(HAND2_JOINT_USD_NAMES[name] for name in RIGHT_FINGER_JOINT_NAMES)


def hand_link_usd_names() -> tuple[str, ...]:
    """USD body names of the 21 reference links (palm + 5 x 4) in clip order (needs Kit: asset import)."""
    from wuji_isaaclab.assets.robots.wuji_hand2 import HAND2_BODY_USD_NAMES

    return tuple(HAND2_BODY_USD_NAMES[name] for name in RIGHT_HAND_LINK_NAMES)
