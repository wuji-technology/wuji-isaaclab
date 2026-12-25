# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Wuji Technology Co., Ltd.

"""Render lights and a close viewer for Play configs; the task scenes carry no light of their own."""

from __future__ import annotations

import isaaclab.sim as sim_utils
from isaaclab.assets import AssetBaseCfg
from isaaclab.envs import ManagerBasedRLEnvCfg

DOME_LIGHT_INTENSITY = 800.0
KEY_LIGHT_INTENSITY = 1500.0
KEY_LIGHT_ANGLE_DEG = 20.0
KEY_LIGHT_QUAT = (0.940, 0.171, 0.296, 0.0)
PLAY_LIGHT_NAMES = ("dome_light", "key_light")


def add_play_view(cfg: ManagerBasedRLEnvCfg, eye: tuple[float, float, float], lookat: tuple[float, float, float]):
    """Light the scene and aim the viewer at environment 0; ``eye`` and ``lookat`` are relative to its origin."""
    cfg.scene.dome_light = AssetBaseCfg(
        prim_path="/World/DomeLight", spawn=sim_utils.DomeLightCfg(intensity=DOME_LIGHT_INTENSITY)
    )
    cfg.scene.key_light = AssetBaseCfg(
        prim_path="/World/KeyLight",
        spawn=sim_utils.DistantLightCfg(intensity=KEY_LIGHT_INTENSITY, angle=KEY_LIGHT_ANGLE_DEG),
        init_state=AssetBaseCfg.InitialStateCfg(rot=KEY_LIGHT_QUAT),
    )
    cfg.viewer.origin_type = "env"
    cfg.viewer.env_index = 0
    cfg.viewer.eye = eye
    cfg.viewer.lookat = lookat


__all__ = ["PLAY_LIGHT_NAMES", "add_play_view"]
