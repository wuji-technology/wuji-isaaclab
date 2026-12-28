# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Wuji Technology Co., Ltd.

"""Wrist jig of the pen-spin bench: three static convex colliders that the pen can hit behind the hand."""

from __future__ import annotations

from pathlib import Path

import isaaclab.sim as sim_utils
from isaaclab.assets import AssetBaseCfg

from wuji_isaaclab.assets.robots.wuji_hand2 import pose_mul
from wuji_isaaclab.tasks.pen_spin.constants import pen_spin_mount_pose

JIG_USD_PATH = str(Path(__file__).resolve().parent / "jig/jig.usda")
JIG_COLLIDER_NAMES = ("base", "neck", "head")

# Jig frame in the hand's vendor-mount frame (pos, quat wxyz).
JIG_IN_MOUNT_POS = (0.0, -0.1062088, 0.0178309)
JIG_IN_MOUNT_QUAT = (0.541668573, -0.454527399, 0.454527399, 0.541668573)


def pen_spin_jig_cfg() -> AssetBaseCfg:
    """The jig at its pose under the pen-spin hand, which is fixed at ``pen_spin_mount_pose()``."""
    pos, quat = pose_mul(*pen_spin_mount_pose(), JIG_IN_MOUNT_POS, JIG_IN_MOUNT_QUAT)
    return AssetBaseCfg(
        prim_path="{ENV_REGEX_NS}/Jig",
        spawn=sim_utils.UsdFileCfg(usd_path=JIG_USD_PATH),
        init_state=AssetBaseCfg.InitialStateCfg(pos=tuple(pos), rot=tuple(quat)),
    )


__all__ = ["JIG_COLLIDER_NAMES", "JIG_IN_MOUNT_POS", "JIG_IN_MOUNT_QUAT", "JIG_USD_PATH", "pen_spin_jig_cfg"]
