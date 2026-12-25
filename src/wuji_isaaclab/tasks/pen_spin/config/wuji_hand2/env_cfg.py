# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Wuji Technology Co., Ltd.

from __future__ import annotations

from isaaclab.managers import CurriculumTermCfg, RewardTermCfg, SceneEntityCfg, TerminationTermCfg
from isaaclab.utils import configclass

from wuji_isaaclab.assets.play_view import add_play_view
from wuji_isaaclab.tasks.pen_spin import mdp
from wuji_isaaclab.tasks.pen_spin.config.wuji_hand2.hand2_cfg import pen_spin_hand2_cfg
from wuji_isaaclab.tasks.pen_spin.pen_spin_env_cfg import PenSpinEnvCfg, finger_joint_cfg, hand_links_cfg, wrist_cfg

_DISTURBANCE_CURRICULUM = "disturbance_success_rate"


def _build_rewards() -> dict[str, RewardTermCfg]:
    return {
        "object_pos": RewardTermCfg(
            func=mdp.object_position_tracking_reward,
            weight=2.0,
            params={"robot_cfg": wrist_cfg(), "object_cfg": SceneEntityCfg("object"), "sigma": 0.05},
        ),
        "object_rot": RewardTermCfg(
            func=mdp.object_axis_point_tracking_reward,
            weight=8.0,
            params={"robot_cfg": wrist_cfg(), "object_cfg": SceneEntityCfg("object"), "sigma": 0.04},
        ),
        "link_pos": RewardTermCfg(
            func=mdp.link_position_tracking_reward,
            weight=1.0,
            params={"link_cfg": hand_links_cfg(), "robot_cfg": wrist_cfg()},
        ),
        "joint_pos": RewardTermCfg(
            func=mdp.joint_position_tracking_reward, weight=1.0, params={"joint_cfg": finger_joint_cfg()}
        ),
        "action_rate": RewardTermCfg(func=mdp.action_rate_combined, weight=-0.1),
        "torque": RewardTermCfg(
            func=mdp.normalized_joint_torques_l2, weight=-1.0, params={"asset_cfg": finger_joint_cfg()}
        ),
        "overcurrent": RewardTermCfg(
            func=mdp.sustained_overcurrent,
            weight=-4.0,
            params={"asset_cfg": finger_joint_cfg(), "charge_s": 1.0, "leak_s": 2.0, "threshold": 0.8},
        ),
        "finger_collision": RewardTermCfg(func=mdp.finger_self_collision_penalty, weight=-1.0),
    }


def _build_terminations(play: bool) -> dict[str, TerminationTermCfg]:
    terms = {
        "time_out": TerminationTermCfg(func=mdp.time_out, time_out=True),
        "unstable": TerminationTermCfg(func=mdp.numerical_instability, params={"object_cfg": SceneEntityCfg("object")}),
        "reference_end": TerminationTermCfg(func=mdp.reference_end, time_out=True),
    }
    if not play:
        terms["object_position_error"] = TerminationTermCfg(
            func=mdp.object_position_error_exceeded,
            params={"robot_cfg": wrist_cfg(), "object_cfg": SceneEntityCfg("object"), "threshold": 0.05},
        )
        terms["object_orientation_error"] = TerminationTermCfg(
            func=mdp.object_shaft_direction_error_exceeded,
            params={"robot_cfg": wrist_cfg(), "object_cfg": SceneEntityCfg("object"), "threshold_deg": 60.0},
        )
    return terms


def _build_curriculum() -> dict[str, CurriculumTermCfg]:
    # Fractions of the training run (max_iterations), not of an episode.
    return {
        _DISTURBANCE_CURRICULUM: CurriculumTermCfg(
            func=mdp.linear_step_curriculum, params={"warmup_frac": 0.1, "end_frac": 0.6}
        )
    }


@configclass
class WujiHand2PenSpinEnvCfg(PenSpinEnvCfg):
    def __post_init__(self):
        super().__post_init__()
        self.scene.robot = pen_spin_hand2_cfg()

        motion = self.commands.motion
        motion.trajectory_sampling_mode = "adaptive"
        motion.adaptive_sampling_uniform_mix = 0.2
        motion.adaptive_sampling_bin_seconds = 0.5
        motion.first_frame_hold_prob = 0.15
        motion.first_frame_hold_s = (0.5, 3.0)

        # Action mask = random per-DoF freeze, ramped by the disturbance curriculum.
        act = self.actions.joint_pos
        act.mask_prob = 0.06
        act.mask_duration_max = 5
        act.mask_curriculum_term = _DISTURBANCE_CURRICULUM

        self.events = mdp.build_pen_spin_events(play=False)
        self.rewards = _build_rewards()
        self.terminations = _build_terminations(play=False)
        self.curriculum = _build_curriculum()


@configclass
class WujiHand2PenSpinEnvCfg_PLAY(WujiHand2PenSpinEnvCfg):
    """Play mirrors how deploy runs a clip: frame 0, 1 s hold, clean observations, no DR, no error terminations."""

    def __post_init__(self):
        super().__post_init__()
        self.scene.num_envs = 1
        self.scene.env_spacing = 0.5
        add_play_view(self, eye=(-0.388, 0.328, 0.707), lookat=(-0.06, 0.0, 0.52))
        motion = self.commands.motion
        motion.trajectory_sampling_mode = "uniform"
        motion.first_frame_hold_prob = 1.0
        motion.first_frame_hold_s = (1.0, 1.0)

        policy = self.observations.policy
        policy.enable_corruption = False
        policy.joint_pos.noise = None
        policy.joint_vel.noise = None
        policy.object_pose.func = mdp.object_axis_points_wrist_local_bounded
        policy.object_pose.params = {
            "command_name": "motion",
            "robot_cfg": wrist_cfg(),
            "object_cfg": SceneEntityCfg("object"),
        }
        self.observations.critic.enable_corruption = False

        act = self.actions.joint_pos
        act.mask_prob = 0.0
        act.mask_curriculum_term = None

        self.events = mdp.build_pen_spin_events(play=True)
        self.terminations = _build_terminations(play=True)
        self.curriculum = {}


__all__ = ["WujiHand2PenSpinEnvCfg", "WujiHand2PenSpinEnvCfg_PLAY"]
