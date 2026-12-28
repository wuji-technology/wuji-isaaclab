# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0 AND BSD-3-Clause
# Copyright 2026 Wuji Technology Co., Ltd.

from __future__ import annotations

from collections.abc import Sequence

import torch
from isaaclab.envs import ManagerBasedRLEnv
from isaaclab.managers import CommandManager, ObservationManager, RecorderManager
from isaacsim.core.simulation_manager import SimulationManager

from wuji_isaaclab.assets.robots.wuji_hand2 import HAND_FRICTION
from wuji_isaaclab.tasks.reorient.history_buffer import install_sync_free_history_buffers
from wuji_isaaclab.tasks.reorient.managers import (
    SyncFreeActionManager,
    SyncFreeCurriculumManager,
    SyncFreeRewardManager,
    SyncFreeTerminationManager,
    apply_reset_events,
)
from wuji_isaaclab.tasks.reorient.mdp.events import assert_no_robot_material_randomization
from wuji_isaaclab.tasks.reorient.mdp.metrics import ReorientMetrics
from wuji_isaaclab.tasks.reorient.mdp.rewards import TipSlidePenalty
from wuji_isaaclab.tasks.reorient.mdp.runtime_state import get_reorient_runtime_state
from wuji_isaaclab.tasks.reorient.sync_free import fill_rows

_MIN_GPU_RIGID_PATCH_COUNT = 2**18
_GPU_RIGID_PATCHES_PER_ENV = 32


def ensure_gpu_rigid_patch_capacity(cfg) -> None:
    """Raise ``sim.physx.gpu_max_rigid_patch_count`` to a power-of-two bound that scales with ``scene.num_envs``;
    a larger value already in the config is kept."""
    # 8192-env rollouts peaked at 167263 rigid patches; PhysX overflowed at its 163840 default.
    physx = cfg.sim.physx
    required = max(_MIN_GPU_RIGID_PATCH_COUNT, _GPU_RIGID_PATCHES_PER_ENV * cfg.scene.num_envs)
    physx.gpu_max_rigid_patch_count = max(physx.gpu_max_rigid_patch_count, 1 << (required - 1).bit_length())


class ReorientEnv(ManagerBasedRLEnv):
    """Manager-based environment with per-episode metrics; reset goal commands are computed after the post-reset forward."""

    def __init__(self, cfg, *args, **kwargs):
        assert_no_robot_material_randomization(cfg.events)
        ensure_gpu_rigid_patch_capacity(cfg)
        super().__init__(cfg, *args, **kwargs)
        self.reorient_metrics = ReorientMetrics(self)

    def load_managers(self):
        # Mirrors IsaacLab 2.3.2 ManagerBasedRLEnv.load_managers order with the sync-free manager subclasses.
        self.command_manager = CommandManager(self.cfg.commands, self)
        print("[INFO] Command Manager: ", self.command_manager)
        print("[INFO] Event Manager: ", self.event_manager)
        self.recorder_manager = RecorderManager(self.cfg.recorders, self)
        print("[INFO] Recorder Manager: ", self.recorder_manager)
        self.action_manager = SyncFreeActionManager(self.cfg.actions, self)
        print("[INFO] Action Manager: ", self.action_manager)
        self.observation_manager = ObservationManager(self.cfg.observations, self)
        print("[INFO] Observation Manager:", self.observation_manager)
        self.termination_manager = SyncFreeTerminationManager(self.cfg.terminations, self)
        print("[INFO] Termination Manager: ", self.termination_manager)
        self.reward_manager = SyncFreeRewardManager(self.cfg.rewards, self)
        print("[INFO] Reward Manager: ", self.reward_manager)
        self.curriculum_manager = SyncFreeCurriculumManager(self.cfg.curriculum, self)
        print("[INFO] Curriculum Manager: ", self.curriculum_manager)
        self._configure_gym_env_spaces()
        if "startup" in self.event_manager.available_modes:
            self.event_manager.apply(mode="startup")

        friction = self.scene["robot"].root_physx_view.get_material_properties()[..., 0]
        get_reorient_runtime_state(self).dr_friction_ratio[:] = friction.mean(dim=1).to(self.device) / HAND_FRICTION

        install_sync_free_history_buffers(self.observation_manager)
        # Startup events (incl. COM randomization) have run above and no reward has been computed yet.
        for term_name in self.reward_manager.active_terms:
            term = self.reward_manager.get_term_cfg(term_name).func
            if isinstance(term, TipSlidePenalty):
                term.assert_site_coms_at_link_origin()

    def _reset_idx(self, env_ids: Sequence[int]):
        # Mirrors IsaacLab 2.3.2 ManagerBasedRLEnv._reset_idx; the manager reset order is significant.
        self.curriculum_manager.compute(env_ids=env_ids)
        self.scene.reset(env_ids)
        if "reset" in self.event_manager.available_modes:
            env_step_count = self._sim_step_counter // self.cfg.decimation
            apply_reset_events(self.event_manager, env_ids, env_step_count)

        self.extras["log"] = dict()
        for manager in (
            self.observation_manager,
            self.action_manager,
            self.reward_manager,
            self.curriculum_manager,
            self.command_manager,
            self.event_manager,
            self.termination_manager,
            self.recorder_manager,
        ):
            self.extras["log"].update(manager.reset(env_ids))

        fill_rows(self.episode_length_buf, env_ids, 0)
        self.extras["log"].update(self.reorient_metrics.reset(env_ids))

    def _compute_reset_commands(self, env_ids: torch.Tensor) -> None:
        for term in self.command_manager._terms.values():
            term._update_command(env_ids=env_ids)

    def reset(self, *, seed: int | None = None, env_ids=None, options: dict | None = None):
        if env_ids is None or isinstance(env_ids, slice):
            env_ids = torch.arange(self.num_envs, dtype=torch.int64, device=self.device)
        else:
            env_ids = torch.as_tensor(env_ids, dtype=torch.int64, device=self.device)

        self.recorder_manager.record_pre_reset(env_ids)
        if seed is not None:
            self.seed(seed)

        self._reset_idx(env_ids)
        self.scene.write_data_to_sim()
        self.sim.forward()
        if self.sim.has_rtx_sensors() and self.cfg.num_rerenders_on_reset > 0:
            for _ in range(self.cfg.num_rerenders_on_reset):
                self.sim.render()

        self.recorder_manager.record_post_reset(env_ids)
        self._compute_reset_commands(env_ids)
        self.obs_buf = self.observation_manager.compute(update_history=True)

        if self.cfg.wait_for_textures and self.sim.has_rtx_sensors():
            while SimulationManager.assets_loading():
                self.sim.render()

        return self.obs_buf, self.extras

    def step(self, action: torch.Tensor):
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
        self.reorient_metrics.compute()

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


__all__ = ["ReorientEnv", "ensure_gpu_rigid_patch_capacity"]
