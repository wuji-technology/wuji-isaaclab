# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0 AND BSD-3-Clause
# Copyright 2026 Wuji Technology Co., Ltd.

"""Hold-then-switch goal orientation command."""

from __future__ import annotations

from collections.abc import Sequence
from typing import TYPE_CHECKING

import isaaclab.sim as sim_utils
import torch
from isaaclab.assets import Articulation, RigidObject
from isaaclab.managers import CommandTerm, CommandTermCfg
from isaaclab.markers import VisualizationMarkers, VisualizationMarkersCfg
from isaaclab.utils import configclass
from isaaclab.utils.math import quat_error_magnitude, quat_mul, random_orientation

from wuji_isaaclab.assets.objects.reorient_cube_cfg import TaggedCuboidCfg
from wuji_isaaclab.tasks.reorient.constants import CUBE_HALF_EXTENT
from wuji_isaaclab.tasks.reorient.sync_free import fill_rows

from .observations import MOUNT_BODY_USD_NAME, PALM_BODY_USD_NAME, tag_pose_w

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedRLEnv

_GOAL_VIS_Z_OFFSET = 0.15
_STATUS_VIS_X_OFFSET = 0.06
_STATUS_VIS_RADIUS = 0.012
_FRAME_TRIAD_LEN = 0.10

GOAL_CUBE_MARKER_CFG = VisualizationMarkersCfg(
    prim_path="/Visuals/Command/reorient_goal",
    markers={
        "goal_cube": TaggedCuboidCfg(
            size=(2 * CUBE_HALF_EXTENT,) * 3,
            visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(1.0, 1.0, 1.0)),
        ),
    },
)

STATUS_MARKER_CFG = VisualizationMarkersCfg(
    prim_path="/Visuals/Command/reorient_status",
    markers={
        "fail": sim_utils.SphereCfg(
            radius=_STATUS_VIS_RADIUS,
            visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(0.95, 0.2, 0.2)),
        ),
        "success": sim_utils.SphereCfg(
            radius=_STATUS_VIS_RADIUS,
            visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(0.2, 0.9, 0.2)),
        ),
    },
)


FRAME_TRIAD_MARKER_CFG = VisualizationMarkersCfg(
    prim_path="/Visuals/Command/reorient_frames",
    markers={
        "frame": sim_utils.CylinderCfg(
            radius=0.002,
            height=_FRAME_TRIAD_LEN,
            visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(1.0, 1.0, 0.0), roughness=1.0),
        ),
    },
)


class InHandReorientCommand(CommandTerm):
    """Goal orientation drawn uniformly on SO(3) in the tag frame, advanced by a two-phase state machine.

    Approaching phase: ``hold_counter`` counts consecutive within-threshold steps and resets on leaving the
    threshold; reaching ``success_hold_steps`` enters the success window and bumps ``goal_reach_count``.
    Success window: ``window_timer`` counts up and the goal switches after ``goal_switch_delay`` steps.
    ``reward_window_timer`` (read by the ``command_state_progress`` observation) and ``reward_hold_counter_snapshot``
    (read by ``hold_escalation``) keep each update's values from before a goal switch zeroes them.
    """

    cfg: InHandReorientCommandCfg

    def __init__(self, cfg: InHandReorientCommandCfg, env: ManagerBasedRLEnv):
        super().__init__(cfg, env)
        self.object: RigidObject = env.scene[cfg.entity_name]
        self.robot: Articulation = env.scene[cfg.robot_entity_name]
        palm_ids, _ = self.robot.find_bodies(cfg.palm_body_name)
        if not palm_ids:
            raise ValueError(
                f"InHandReorientCommand: no palm body matched '{cfg.palm_body_name}' on entity "
                f"'{cfg.robot_entity_name}'."
            )
        self.palm_body_id = int(palm_ids[0])
        mount_ids, _ = self.robot.find_bodies(cfg.mount_body_name)
        if not mount_ids:
            raise ValueError(
                f"InHandReorientCommand: no mount body matched '{cfg.mount_body_name}' on entity "
                f"'{cfg.robot_entity_name}'."
            )
        self.mount_body_id = int(mount_ids[0])

        self.goal_quat_w = torch.zeros(self.num_envs, 4, device=self.device)
        self.goal_quat_w[:, 0] = 1.0

        self.hold_counter = self._zeros(torch.int32)
        self.goal_timer = self._zeros(torch.int32)
        self.goal_reach_count = self._zeros(torch.int32)
        self.in_success_window = self._zeros(torch.bool)
        self.window_timer = self._zeros(torch.int32)
        self._reward_window_timer = self._zeros(torch.int32)
        self.reward_hold_counter = self._zeros(torch.int32)
        self._reward_hold_counter_snapshot = self._zeros(torch.int32)
        self._within_threshold = self._zeros(torch.bool)

        for name in (
            "goal_reach_count",
            "ori_error",
            "hold_counter",
            "goal_timer",
            "in_success_window",
            "window_timer",
        ):
            self.metrics[name] = torch.zeros(self.num_envs, device=self.device)

    def _zeros(self, dtype: torch.dtype) -> torch.Tensor:
        return torch.zeros(self.num_envs, dtype=dtype, device=self.device)

    @property
    def command(self) -> torch.Tensor:
        return self.goal_quat_w

    @property
    def goal_quat(self) -> torch.Tensor:
        return self.goal_quat_w

    @property
    def within_threshold(self) -> torch.Tensor:
        return self._within_threshold

    @property
    def reward_window_timer(self) -> torch.Tensor:
        return self._reward_window_timer

    @property
    def reward_hold_counter_snapshot(self) -> torch.Tensor:
        return self._reward_hold_counter_snapshot

    def _update_metrics(self) -> None:
        self.metrics["goal_reach_count"].copy_(self.goal_reach_count)
        self.metrics["ori_error"].copy_(quat_error_magnitude(self.object.data.root_link_quat_w, self.goal_quat_w))
        self.metrics["hold_counter"].copy_(self.hold_counter)
        self.metrics["goal_timer"].copy_(self.goal_timer)
        self.metrics["in_success_window"].copy_(self.in_success_window)
        self.metrics["window_timer"].copy_(self.window_timer)

    def reset(self, env_ids: Sequence[int] | torch.Tensor | None = None) -> dict[str, torch.Tensor]:
        # IsaacLab 2.3.2 CommandTerm.reset without its per-metric Tensor.item() and host-to-device scalar writes.
        if env_ids is None:
            env_ids = slice(None)
        extras = {}
        for metric_name, metric_value in self.metrics.items():
            extras[metric_name] = torch.mean(metric_value[env_ids])
            fill_rows(metric_value, env_ids, 0.0)
        fill_rows(self.command_counter, env_ids, 0)
        self._resample(env_ids)
        return extras

    def _sample_goal_in_world(self, env_ids: torch.Tensor) -> None:
        """Goal uniform on SO(3) in the tag frame, matching the deploy side, then expressed in world."""
        tag_rel_goal = random_orientation(len(env_ids), str(self.device))
        _, tag_quat_w = tag_pose_w(self.robot, self.mount_body_id)
        self.goal_quat_w[env_ids] = quat_mul(tag_quat_w[env_ids], tag_rel_goal)

    def _resample_command(self, env_ids: Sequence[int]) -> None:
        env_ids = torch.as_tensor(env_ids, device=self.device, dtype=torch.long)
        self._sample_goal_in_world(env_ids)
        for buf in (
            self.hold_counter,
            self.goal_timer,
            self.goal_reach_count,
            self.window_timer,
            self._reward_window_timer,
            self.reward_hold_counter,
            self._reward_hold_counter_snapshot,
        ):
            fill_rows(buf, env_ids, 0)
        for buf in (self.in_success_window, self._within_threshold):
            fill_rows(buf, env_ids, False)

    def _min_goal_steps(self) -> int:
        return max(int(self.cfg.min_goal_interval / self._env.step_dt), 0)

    def _update_command(self, env_ids: torch.Tensor | None = None) -> None:
        selected = slice(None) if env_ids is None else env_ids
        goal_timer = self.goal_timer[selected] + 1
        ori_err = quat_error_magnitude(self.object.data.root_link_quat_w[selected], self.goal_quat_w[selected])
        within_threshold = ori_err < self.cfg.success_threshold

        approaching_mask = ~self.in_success_window[selected]
        hold_counter = self.hold_counter[selected]
        hold_counter = torch.where(
            approaching_mask & within_threshold,
            hold_counter + 1,
            torch.where(approaching_mask, torch.zeros_like(hold_counter), hold_counter),
        )

        just_succeeded = approaching_mask & (hold_counter >= self.cfg.success_hold_steps)

        in_success_window = self.in_success_window[selected] | just_succeeded
        window_timer = self.window_timer[selected]
        window_timer = torch.where(just_succeeded, torch.zeros_like(window_timer), window_timer)
        hold_counter = torch.where(just_succeeded, torch.zeros_like(hold_counter), hold_counter)
        self.goal_reach_count[selected] += just_succeeded.int()

        window_mask = in_success_window
        window_timer = torch.where(window_mask, window_timer + 1, window_timer)

        reward_hold_counter = self.reward_hold_counter[selected]
        reward_hold_counter = torch.where(window_mask & within_threshold, reward_hold_counter + 1, reward_hold_counter)
        reward_hold_counter = torch.where(just_succeeded, torch.zeros_like(reward_hold_counter), reward_hold_counter)

        min_goal_steps = self._min_goal_steps()
        should_switch = window_mask & (window_timer >= self.cfg.goal_switch_delay) & (goal_timer >= min_goal_steps)

        advance_ids = should_switch.nonzero(as_tuple=False).squeeze(-1)
        if env_ids is not None:
            advance_ids = env_ids[advance_ids]
        if advance_ids.numel() > 0:
            self._sample_goal_in_world(advance_ids)

        self._reward_window_timer[selected] = window_timer
        self._reward_hold_counter_snapshot[selected] = reward_hold_counter

        in_success_window = torch.where(should_switch, torch.zeros_like(in_success_window), in_success_window)
        window_timer = torch.where(should_switch, torch.zeros_like(window_timer), window_timer)
        hold_counter = torch.where(should_switch, torch.zeros_like(hold_counter), hold_counter)
        goal_timer = torch.where(should_switch, torch.zeros_like(goal_timer), goal_timer)
        reward_hold_counter = torch.where(should_switch, torch.zeros_like(reward_hold_counter), reward_hold_counter)

        self._within_threshold[selected] = within_threshold

        self.hold_counter[selected] = hold_counter
        self.goal_timer[selected] = goal_timer
        self.in_success_window[selected] = in_success_window
        self.window_timer[selected] = window_timer
        self.reward_hold_counter[selected] = reward_hold_counter

    def _set_debug_vis_impl(self, debug_vis: bool) -> None:
        if debug_vis:
            if not hasattr(self, "goal_visualizer"):
                self.goal_visualizer = VisualizationMarkers(self.cfg.goal_visualizer_cfg)
                self.status_visualizer = VisualizationMarkers(self.cfg.status_visualizer_cfg)
                self.frame_visualizer = VisualizationMarkers(self.cfg.frame_visualizer_cfg)
            self.goal_visualizer.set_visibility(True)
            self.status_visualizer.set_visibility(True)
            self.frame_visualizer.set_visibility(True)
        elif hasattr(self, "goal_visualizer"):
            self.goal_visualizer.set_visibility(False)
            self.status_visualizer.set_visibility(False)
            self.frame_visualizer.set_visibility(False)

    def _debug_vis_callback(self, event) -> None:
        if not self.robot.is_initialized:
            return
        vis_pos = self.object.data.root_link_pos_w.clone()
        vis_pos[:, 2] += _GOAL_VIS_Z_OFFSET
        self.goal_visualizer.visualize(vis_pos, self.goal_quat_w)

        status_pos = vis_pos.clone()
        status_pos[:, 0] += _STATUS_VIS_X_OFFSET
        is_success = (
            quat_error_magnitude(self.object.data.root_link_quat_w, self.goal_quat_w) < self.cfg.success_threshold
        )
        self.status_visualizer.visualize(status_pos, marker_indices=is_success.int())

        palm_pose = self.robot.data.body_link_pose_w[:, self.palm_body_id]
        tag_pos, tag_quat = tag_pose_w(self.robot, self.mount_body_id)
        self.frame_visualizer.visualize(
            torch.cat([palm_pose[:, :3], tag_pos], dim=0), torch.cat([palm_pose[:, 3:7], tag_quat], dim=0)
        )


@configclass
class InHandReorientCommandCfg(CommandTermCfg):
    class_type: type = InHandReorientCommand

    entity_name: str = "object"
    robot_entity_name: str = "robot"
    palm_body_name: str = PALM_BODY_USD_NAME
    mount_body_name: str = MOUNT_BODY_USD_NAME
    resampling_time_range: tuple[float, float] = (1e6, 1e6)
    """Timed resampling is disabled; goals advance only through the state machine."""
    success_threshold: float = 0.2
    success_hold_steps: int = 5
    goal_switch_delay: int = 20
    min_goal_interval: float = 0.0

    goal_visualizer_cfg: VisualizationMarkersCfg = GOAL_CUBE_MARKER_CFG
    status_visualizer_cfg: VisualizationMarkersCfg = STATUS_MARKER_CFG
    frame_visualizer_cfg: VisualizationMarkersCfg = FRAME_TRIAD_MARKER_CFG
