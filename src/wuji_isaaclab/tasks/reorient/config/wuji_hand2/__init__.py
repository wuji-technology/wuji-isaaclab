# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Wuji Technology Co., Ltd.

from __future__ import annotations

try:
    import gymnasium as gym

    from . import agents
except ModuleNotFoundError as exc:
    root_name = (exc.name or "").split(".", 1)[0]
    if root_name not in {"gymnasium", "isaaclab", "isaacsim", "omni"}:
        raise
else:
    gym.register(
        id="Wuji-Hand2-Reorient-v0",
        entry_point="wuji_isaaclab.tasks.reorient.reorient_env:ReorientEnv",
        kwargs={
            "env_cfg_entry_point": f"{__name__}.env_cfg:WujiHand2ReorientEnvCfg",
            "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_ppo_cfg:WujiHand2ReorientRslRlRunnerCfg",
        },
        disable_env_checker=True,
    )

    gym.register(
        id="Wuji-Hand2-Reorient-Play-v0",
        entry_point="wuji_isaaclab.tasks.reorient.reorient_env:ReorientEnv",
        kwargs={
            "env_cfg_entry_point": f"{__name__}.env_cfg:WujiHand2ReorientEnvCfg_PLAY",
            "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_ppo_cfg:WujiHand2ReorientRslRlRunnerCfg",
        },
        disable_env_checker=True,
    )


__all__ = ["agents"] if "agents" in globals() else []
