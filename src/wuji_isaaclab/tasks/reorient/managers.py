# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0 AND BSD-3-Clause
# Copyright 2026 Wuji Technology Co., Ltd.

"""IsaacLab 2.3.2 managers with the reorient step/reset paths free of device-to-host synchronisation.

Each override reproduces its base method bit for bit. Logged statistics stay device tensors: the rsl_rl logger reads
them when it writes, instead of every reset reading them through ``Tensor.item()``.
"""

from __future__ import annotations

from collections.abc import Sequence

import torch
from isaaclab.managers import ActionManager, CurriculumManager, EventManager, RewardManager, TerminationManager

from wuji_isaaclab.tasks.reorient.sync_free import fill_rows

__all__ = [
    "SyncFreeActionManager",
    "SyncFreeCurriculumManager",
    "SyncFreeRewardManager",
    "SyncFreeTerminationManager",
    "apply_reset_events",
]


class SyncFreeActionManager(ActionManager):
    def reset(self, env_ids: Sequence[int] | torch.Tensor | None = None) -> dict[str, torch.Tensor]:
        if env_ids is None:
            env_ids = slice(None)
        fill_rows(self._prev_action, env_ids, 0.0)
        fill_rows(self._action, env_ids, 0.0)
        for term in self._terms.values():
            term.reset(env_ids=env_ids)
        return {}


class SyncFreeRewardManager(RewardManager):
    def reset(self, env_ids: Sequence[int] | torch.Tensor | None = None) -> dict[str, torch.Tensor]:
        if env_ids is None:
            env_ids = slice(None)
        extras = {}
        for key, sums in self._episode_sums.items():
            extras["Episode_Reward/" + key] = torch.mean(sums[env_ids]) / self._env.max_episode_length_s
            fill_rows(sums, env_ids, 0.0)
        for term_cfg in self._class_term_cfgs:
            term_cfg.func.reset(env_ids=env_ids)
        return extras


class SyncFreeTerminationManager(TerminationManager):
    def reset(self, env_ids: Sequence[int] | torch.Tensor | None = None) -> dict[str, torch.Tensor]:
        if env_ids is None:
            env_ids = slice(None)
        last_episode_done_stats = self._last_episode_dones.float().mean(dim=0)
        extras = {"Episode_Termination/" + key: last_episode_done_stats[i] for i, key in enumerate(self._term_names)}
        for term_cfg in self._class_term_cfgs:
            term_cfg.func.reset(env_ids=env_ids)
        return extras

    def compute(self) -> torch.Tensor:
        self._truncated_buf[:] = False
        self._terminated_buf[:] = False
        for i, term_cfg in enumerate(self._term_cfgs):
            value = term_cfg.func(self._env, **term_cfg.params)
            if term_cfg.time_out:
                self._truncated_buf |= value
            else:
                self._terminated_buf |= value
            self._term_dones[:, i] = value
        # The base class copies the rows where any term fired, located through nonzero().
        torch.where(
            self._term_dones.any(dim=1, keepdim=True),
            self._term_dones,
            self._last_episode_dones,
            out=self._last_episode_dones,
        )
        return self._truncated_buf | self._terminated_buf


def _loggable(value):
    # rsl_rl's logger stores Python floats as float32 tensors; a float64 tensor would promote that key's mean to float64.
    if isinstance(value, torch.Tensor):
        return value.to(torch.float32)
    return value


class SyncFreeCurriculumManager(CurriculumManager):
    def reset(self, env_ids: Sequence[int] | torch.Tensor | None = None) -> dict[str, float | torch.Tensor]:
        extras = {}
        for term_name, term_state in self._curriculum_state.items():
            if term_state is None:
                continue
            if isinstance(term_state, dict):
                for key, value in term_state.items():
                    extras[f"Curriculum/{term_name}/{key}"] = _loggable(value)
            else:
                extras[f"Curriculum/{term_name}"] = _loggable(term_state)
        for term_cfg in self._class_term_cfgs:
            term_cfg.func.reset(env_ids=env_ids)
        return extras


def apply_reset_events(event_manager: EventManager, env_ids, global_env_step_count: int) -> None:
    """``event_manager.apply(mode="reset", ...)`` with the trigger bookkeeping written through ``index_fill_``.

    Only the branch where every reset term fires on every reset (``min_step_count_between_reset == 0``) is
    reproduced; anything else goes through the base method. The event manager is built in
    ``ManagerBasedEnv.__init__``, before ``load_managers``, so it cannot be swapped for a subclass there.
    """
    term_cfgs = event_manager._mode_term_cfgs["reset"]
    if not isinstance(env_ids, torch.Tensor) or any(cfg.min_step_count_between_reset != 0 for cfg in term_cfgs):
        event_manager.apply(mode="reset", env_ids=env_ids, global_env_step_count=global_env_step_count)
        return
    for index, term_cfg in enumerate(term_cfgs):
        event_manager._reset_term_last_triggered_step_id[index].index_fill_(0, env_ids, global_env_step_count)
        event_manager._reset_term_last_triggered_once[index].index_fill_(0, env_ids, True)
        term_cfg.func(event_manager._env, env_ids, **term_cfg.params)
