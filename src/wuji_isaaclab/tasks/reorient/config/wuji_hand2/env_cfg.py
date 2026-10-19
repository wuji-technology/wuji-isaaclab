# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Wuji Technology Co., Ltd.

from __future__ import annotations

from wuji_isaaclab.tasks.reorient.reorient_env_cfg import ReorientEnvCfg, make_reorient_env_cfg


def WujiHand2ReorientEnvCfg(num_envs: int | None = None) -> ReorientEnvCfg:
    return make_reorient_env_cfg(play=False, num_envs=num_envs)


def WujiHand2ReorientPlayEnvCfg(num_envs: int | None = None) -> ReorientEnvCfg:
    return make_reorient_env_cfg(play=True, num_envs=num_envs)


__all__ = ["WujiHand2ReorientEnvCfg", "WujiHand2ReorientPlayEnvCfg"]
