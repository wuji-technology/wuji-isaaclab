# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Wuji Technology Co., Ltd.

"""WUJI Hand 2 right-hand joint names: task names in deployment order and the vendor USD name of each.

Importable without Isaac Sim, unlike ``wuji_hand2``.
"""

from __future__ import annotations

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
