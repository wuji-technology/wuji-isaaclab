# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0 AND BSD-3-Clause
# Copyright 2026 Wuji Technology Co., Ltd.

"""Pen-spin env: adds the episode metrics and runs step-mode events after the rewards."""

from __future__ import annotations

from collections.abc import Sequence

import torch
from isaaclab.envs import ManagerBasedRLEnv

from wuji_isaaclab.tasks.pen_spin.mdp.metrics import PenSpinMetrics
from wuji_isaaclab.tasks.reorient.reorient_env import ensure_gpu_rigid_patch_capacity


class PenSpinEnv(ManagerBasedRLEnv):
    def __init__(self, cfg, *args, **kwargs):
        ensure_gpu_rigid_patch_capacity(cfg)
        # Terms that advance at the physics rate register here while the managers load.
        self.physics_step_callbacks: list = []
        super().__init__(cfg, *args, **kwargs)
        self.pen_spin_metrics = PenSpinMetrics(self)

    def _reset_idx(self, env_ids: Sequence[int]):
        super()._reset_idx(env_ids)
        self.extras["log"].update(self.pen_spin_metrics.reset(env_ids))

    def step(self, action: torch.Tensor):
        # Copy of Isaac Lab 2.3.2 ManagerBasedRLEnv.step plus metrics and step-mode events; re-sync on upgrade.
        self.action_manager.process_action(action.to(self.device))
        self.recorder_manager.record_pre_step()

        is_rendering = self.sim.has_gui() or self.sim.has_rtx_sensors()
        for _ in range(self.cfg.decimation):
            self._sim_step_counter += 1
            self.action_manager.apply_action()
            self.scene.write_data_to_sim()
            self.sim.step(render=False)
            self.recorder_manager.record_post_physics_decimation_step()
            if self._sim_step_counter % self.cfg.sim.render_interval == 0 and is_rendering:
                self.sim.render()
            self.scene.update(dt=self.physics_dt)
            for callback in self.physics_step_callbacks:
                callback()

        self.episode_length_buf += 1
        self.common_step_counter += 1
        self.reset_buf = self.termination_manager.compute()
        self.reset_terminated = self.termination_manager.terminated
        self.reset_time_outs = self.termination_manager.time_outs
        self.reward_buf = self.reward_manager.compute(dt=self.step_dt)
        # An env the simulator diverged in resets this step; keep its non-finite reward out of the rollout and of the
        # episode sums logged at that reset.
        self.reward_buf[self.reset_buf & ~torch.isfinite(self.reward_buf)] = 0.0
        for sums in self.reward_manager._episode_sums.values():
            sums.masked_fill_(self.reset_buf & ~torch.isfinite(sums), 0.0)
        self.pen_spin_metrics.compute()
        # Disturbances run before the auto reset; the wrench they write acts in the next step's physics sub-steps.
        if "step" in self.event_manager.available_modes:
            self.event_manager.apply(mode="step")

        if len(self.recorder_manager.active_terms) > 0:
            self.obs_buf = self.observation_manager.compute()
            self.recorder_manager.record_post_step()

        reset_env_ids = self.reset_buf.nonzero(as_tuple=False).squeeze(-1)
        if len(reset_env_ids) > 0:
            self.recorder_manager.record_pre_reset(reset_env_ids)
            self._reset_idx(reset_env_ids)
            if self.sim.has_rtx_sensors() and self.cfg.num_rerenders_on_reset > 0:
                for _ in range(self.cfg.num_rerenders_on_reset):
                    self.sim.render()
            self.recorder_manager.record_post_reset(reset_env_ids)

        self.command_manager.compute(dt=self.step_dt)
        if "interval" in self.event_manager.available_modes:
            self.event_manager.apply(mode="interval", dt=self.step_dt)
        self.obs_buf = self.observation_manager.compute(update_history=True)
        return self.obs_buf, self.reward_buf, self.reset_terminated, self.reset_time_outs, self.extras


__all__ = ["PenSpinEnv"]
