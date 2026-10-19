# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0 AND BSD-3-Clause
# Copyright 2026 Wuji Technology Co., Ltd.

from __future__ import annotations

import copy
import math
from dataclasses import MISSING

import isaaclab.envs.mdp as lab_mdp
import isaaclab.sim as sim_utils
from isaaclab.assets import ArticulationCfg, RigidObjectCfg
from isaaclab.envs import ManagerBasedRLEnvCfg
from isaaclab.managers import (
    CurriculumTermCfg,
    ObservationGroupCfg,
    ObservationTermCfg,
    RewardTermCfg,
    SceneEntityCfg,
    TerminationTermCfg,
)
from isaaclab.scene import InteractiveSceneCfg
from isaaclab.sensors import ContactSensorCfg
from isaaclab.terrains import TerrainImporter, TerrainImporterCfg
from isaaclab.utils import configclass
from isaaclab.utils.noise import AdditiveGaussianNoiseCfg as Gnoise
from isaaclab.utils.noise import AdditiveUniformNoiseCfg as Unoise

from wuji_isaaclab.assets.objects.reorient_cube_cfg import REORIENT_CUBE_CFG
from wuji_isaaclab.assets.robots.wuji_hand2_cfg import HAND2_USD_JOINT_NAMES, WUJI_HAND2_CFG
from wuji_isaaclab.tasks.reorient import mdp
from wuji_isaaclab.tasks.reorient.config.wuji_hand2 import hand2_constants as K

_HISTORY_LENGTH = 3
_TIP_BODY_NAMES = [K.HAND2_BODY_USD_NAMES[name] for name in K.FINGERTIP_BODIES]
_PALM_BODY_NAMES = [K.HAND2_BODY_USD_NAMES["right_palm_link"]]
_MOUNT_BODY_NAMES = [K.HAND2_BODY_USD_NAMES["right_vendor_mount"]]
_CAGE_BODY_NAMES = [K.HAND2_BODY_USD_NAMES[name] for name in K.CAGE_BODIES]


def _joint_cfg() -> SceneEntityCfg:
    return SceneEntityCfg("robot", joint_names=list(HAND2_USD_JOINT_NAMES), preserve_order=True)


def _body_cfg(body_names: list[str]) -> SceneEntityCfg:
    return SceneEntityCfg("robot", body_names=body_names, preserve_order=True)


class _LocalPlaneTerrainImporter(TerrainImporter):
    def import_ground_plane(self, name: str, size: tuple[float, float] | None = None):
        if size is None:
            num_rows = math.ceil(self.cfg.num_envs / int(math.sqrt(self.cfg.num_envs)))
            num_cols = math.ceil(self.cfg.num_envs / num_rows)
            size = (
                max(0, num_rows - 1) * self.cfg.env_spacing + 100.0,
                max(0, num_cols - 1) * self.cfg.env_spacing + 100.0,
            )
        prim_path = self.cfg.prim_path + f"/{name}"
        if prim_path in self.terrain_prim_paths:
            raise ValueError(
                f"A terrain with the name '{name}' already exists. Existing terrains: {', '.join(self.terrain_names)}."
            )
        self.terrain_prim_paths.append(prim_path)
        plane_cfg = sim_utils.CuboidCfg(
            size=(size[0], size[1], 0.1),
            collision_props=sim_utils.CollisionPropertiesCfg(collision_enabled=True),
            physics_material=self.cfg.physics_material,
            visual_material=self.cfg.visual_material,
        )
        plane_cfg.func(prim_path, plane_cfg, translation=(0.0, 0.0, -0.05))


@configclass
class ReorientSceneCfg(InteractiveSceneCfg):
    terrain = TerrainImporterCfg(
        prim_path="/World/ground",
        terrain_type="plane",
        collision_group=-1,
        class_type=_LocalPlaneTerrainImporter,
    )
    robot: ArticulationCfg = copy.deepcopy(WUJI_HAND2_CFG)
    object: RigidObjectCfg = copy.deepcopy(REORIENT_CUBE_CFG)
    cube_contact: ContactSensorCfg = mdp.make_contact_sensor_cfgs()["cube_contact"]
    hand_contact: ContactSensorCfg = mdp.make_contact_sensor_cfgs()["hand_contact"]


@configclass
class ReorientPolicyObsCfg(ObservationGroupCfg):
    noisy_joint_angles = ObservationTermCfg(
        func=mdp.joint_pos_limit_normalized,
        params={"asset_cfg": _joint_cfg()},
        noise=Unoise(n_min=-0.06, n_max=0.06),
        history_length=_HISTORY_LENGTH,
    )
    qpos_error = ObservationTermCfg(
        func=mdp.joint_pos_target_error,
        params={"asset_cfg": _joint_cfg()},
        history_length=_HISTORY_LENGTH,
    )
    cube_pos_in_tag = ObservationTermCfg(
        func=mdp.cube_pos_in_tag,
        params={
            "object_cfg": SceneEntityCfg("object"),
            "mount_cfg": _body_cfg(_MOUNT_BODY_NAMES),
            "injection_prob": 0.02,
        },
        noise=Unoise(n_min=-0.008, n_max=0.008),
        history_length=_HISTORY_LENGTH,
    )
    cube_ori_error = ObservationTermCfg(
        func=mdp.goal_rot_err_6d,
        params={
            "command_name": "reorient_command",
            "object_cfg": SceneEntityCfg("object"),
            "mount_cfg": _body_cfg(_MOUNT_BODY_NAMES),
            "injection_prob": 0.02,
        },
        noise=Gnoise(std=0.05),
        history_length=_HISTORY_LENGTH,
    )
    action_history = ObservationTermCfg(func=mdp.previous_raw_action, history_length=_HISTORY_LENGTH)
    enable_corruption: bool = True


@configclass
class ReorientCriticObsCfg(ObservationGroupCfg):
    joint_angles = ObservationTermCfg(
        func=mdp.joint_pos_limit_normalized,
        params={"asset_cfg": _joint_cfg()},
        history_length=_HISTORY_LENGTH,
    )
    qpos_error = ObservationTermCfg(
        func=mdp.joint_pos_target_error,
        params={"asset_cfg": _joint_cfg()},
        history_length=_HISTORY_LENGTH,
    )
    cube_pos_in_tag = ObservationTermCfg(
        func=mdp.cube_pos_in_tag,
        params={"object_cfg": SceneEntityCfg("object"), "mount_cfg": _body_cfg(_MOUNT_BODY_NAMES)},
        history_length=_HISTORY_LENGTH,
    )
    cube_ori_error = ObservationTermCfg(
        func=mdp.goal_rot_err_6d,
        params={
            "command_name": "reorient_command",
            "object_cfg": SceneEntityCfg("object"),
            "mount_cfg": _body_cfg(_MOUNT_BODY_NAMES),
        },
        history_length=_HISTORY_LENGTH,
    )
    action_history = ObservationTermCfg(func=mdp.previous_raw_action, history_length=_HISTORY_LENGTH)
    true_joint_pos = ObservationTermCfg(
        func=mdp.joint_pos_rel,
        params={"asset_cfg": _joint_cfg()},
        history_length=_HISTORY_LENGTH,
    )
    true_joint_vel = ObservationTermCfg(
        func=mdp.joint_vel_rel,
        params={"asset_cfg": _joint_cfg()},
        history_length=_HISTORY_LENGTH,
    )
    fingertip_positions = ObservationTermCfg(
        func=mdp.body_pos_rel,
        params={"asset_cfg": _body_cfg(_TIP_BODY_NAMES), "offset": (0.0, 0.0, 0.5)},
        scale=5.0,
        history_length=_HISTORY_LENGTH,
    )
    cube_pos_in_tag_clean = ObservationTermCfg(
        func=mdp.cube_pos_in_tag,
        params={"object_cfg": SceneEntityCfg("object"), "mount_cfg": _body_cfg(_MOUNT_BODY_NAMES)},
    )
    cube_ori_error_clean = ObservationTermCfg(
        func=mdp.goal_rot_err_6d,
        params={
            "command_name": "reorient_command",
            "object_cfg": SceneEntityCfg("object"),
            "mount_cfg": _body_cfg(_MOUNT_BODY_NAMES),
        },
    )
    cube_linvel = ObservationTermCfg(func=mdp.root_lin_vel_w, params={"asset_cfg": SceneEntityCfg("object")})
    cube_angvel = ObservationTermCfg(func=mdp.root_ang_vel_w, params={"asset_cfg": SceneEntityCfg("object")})
    pert_dir = ObservationTermCfg(func=mdp.perturbation_direction)
    pert_velocity = ObservationTermCfg(func=mdp.perturbation_velocity)
    state_progress = ObservationTermCfg(func=mdp.command_state_progress, params={"command_name": "reorient_command"})
    cage_counter = ObservationTermCfg(func=mdp.cage_counter_progress, params={"max_outside_steps": 25})
    dr_params = ObservationTermCfg(
        func=mdp.dr_params_privileged,
        params={"robot_cfg": _joint_cfg()},
    )
    palm_rot_6d = ObservationTermCfg(func=mdp.palm_rot_6d_w, params={"asset_cfg": _body_cfg(_PALM_BODY_NAMES)})
    enable_corruption: bool = False


@configclass
class ReorientObservationsCfg:
    policy: ReorientPolicyObsCfg = ReorientPolicyObsCfg()
    critic: ReorientCriticObsCfg = ReorientCriticObsCfg()


@configclass
class ReorientEnvCfg(ManagerBasedRLEnvCfg):
    scene: ReorientSceneCfg = MISSING
    observations: ReorientObservationsCfg = MISSING
    actions: object = MISSING
    commands: object = MISSING
    events: object = MISSING
    rewards: object = MISSING
    terminations: object = MISSING
    curriculum: object = MISSING


class ReorientCommandsCfg:
    debug_vis = False

    def __init__(self, reorient_command):
        self.reorient_command = reorient_command

    def __getitem__(self, name: str):
        return getattr(self, name)

    def items(self):
        return self.__dict__.items()


class ReorientActionsCfg:
    debug_vis = False

    def __init__(self, joint_pos):
        self.joint_pos = joint_pos

    def __getitem__(self, name: str):
        return getattr(self, name)

    def items(self):
        return self.__dict__.items()


def _build_actions() -> ReorientActionsCfg:
    return ReorientActionsCfg(
        mdp.JointPositionOffsetEMAActionCfg(
            asset_name="robot",
            joint_names=list(HAND2_USD_JOINT_NAMES),
            preserve_order=True,
            action_scale=0.5,
            ema_alpha=0.3,
            warmup_time_s=0.4,
        )
    )


def _build_commands(play: bool) -> ReorientCommandsCfg:
    return ReorientCommandsCfg(
        mdp.InHandReorientCommandCfg(
            entity_name="object",
            robot_entity_name="robot",
            resampling_time_range=(1.0e6, 1.0e6),
            success_threshold=0.2,
            success_hold_steps=13,
            goal_switch_delay=50,
            min_goal_interval=0.0,
            debug_vis=play,
        )
    )


def _build_rewards() -> dict[str, RewardTermCfg]:
    return {
        "orientation_alignment": RewardTermCfg(
            func=mdp.orientation_alignment,
            weight=15.0,
            params={"command_name": "reorient_command", "margin": math.pi, "bound": 0.2},
        ),
        "hand_pose": RewardTermCfg(func=mdp.hand_pose_penalty, weight=-0.2, params={"asset_cfg": _joint_cfg()}),
        "action_hf": RewardTermCfg(func=mdp.ActionHighFreqPenalty, weight=-30.0),
        "torque": RewardTermCfg(func=mdp.torque_penalty, weight=-24.0, params={"asset_cfg": _joint_cfg()}),
        "tip_slide": RewardTermCfg(
            func=mdp.TipSlidePenalty,
            weight=-0.3,
            params={"robot_cfg": _body_cfg([K.HAND2_BODY_USD_NAMES[name] for name in K.FINGERTIP_SITE_BODIES])},
        ),
        "cage_escape": RewardTermCfg(
            func=mdp.CageEscapePenalty,
            weight=-500.0,
            params={
                "object_cfg": SceneEntityCfg("object"),
                "robot_cfg": SceneEntityCfg("robot", body_names=_CAGE_BODY_NAMES, preserve_order=True),
                "margin": 0.01,
                "up_axis": K.HAND2_PALM_NORMAL_AXIS,
                "max_outside_steps": 25,
                "max_count": 37.5,
                "drop_scale": 4.0,
                "counter_decay_rate": 0.5,
            },
        ),
        "finger_collision": RewardTermCfg(func=mdp.finger_self_collision_penalty, weight=-1.0),
        "hold_escalation": RewardTermCfg(
            func=mdp.hold_escalation, weight=4.694, params={"command_name": "reorient_command"}
        ),
        "palm_detach": RewardTermCfg(func=mdp.palm_detach_reward, weight=0.5),
    }


def _build_terminations() -> dict[str, TerminationTermCfg]:
    return {
        "time_out": TerminationTermCfg(func=lab_mdp.time_out, time_out=True),
        "cage_drop": TerminationTermCfg(func=mdp.cage_drop, params={"max_outside_steps": 25}),
        "nan_guard": TerminationTermCfg(func=mdp.nan_guard),
    }


def _build_curriculum() -> dict[str, CurriculumTermCfg]:
    return {
        "success_curriculum": CurriculumTermCfg(
            func=mdp.reorient_success_curriculum,
            params={"command_name": "reorient_command", "count_threshold": 3, "delta_per_loop": 0.08},
        ),
        "adaptive_episode": CurriculumTermCfg(
            func=mdp.adaptive_episode_curriculum,
            params={
                "target_steps": 2000,
                "inc_rate": 0.1,
                "dec_rate": 0.2,
                "min_scale": 0.05,
                "drop_gamma": 1.0,
            },
        ),
    }


def _build_observations() -> ReorientObservationsCfg:
    return ReorientObservationsCfg()


def make_reorient_env_cfg(play: bool = False, num_envs: int | None = None) -> ReorientEnvCfg:
    if num_envs is None:
        num_envs = 4 if play else 16384
    scene = ReorientSceneCfg(num_envs=num_envs, env_spacing=0.5 if play else 0.75, replicate_physics=False)
    cfg = ReorientEnvCfg(
        scene=scene,
        observations=_build_observations(),
        actions=_build_actions(),
        commands=_build_commands(play),
        events=mdp.build_reorient_events(play=play),
        rewards=_build_rewards(),
        terminations=_build_terminations(),
        curriculum={} if play else _build_curriculum(),
        sim=sim_utils.SimulationCfg(
            dt=0.01,
            render_interval=2,
            physx=sim_utils.PhysxCfg(
                enable_external_forces_every_iteration=K.PHYSX_ENABLE_EXTERNAL_FORCES_EVERY_ITERATION,
                max_position_iteration_count=K.PHYSX_SOLVER_POSITION_ITERATIONS,
                max_velocity_iteration_count=K.PHYSX_SOLVER_VELOCITY_ITERATIONS,
            ),
        ),
        decimation=2,
        episode_length_s=60.0 if play else 50.0,
        is_finite_horizon=False,
    )
    if play:
        cfg.observations.policy.enable_corruption = False
        cfg.observations.policy.cube_pos_in_tag.params["injection_prob"] = 0.0
        cfg.observations.policy.cube_ori_error.params["injection_prob"] = 0.0
    return cfg


__all__ = ["ReorientEnvCfg", "ReorientSceneCfg", "make_reorient_env_cfg"]
