# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Wuji Technology Co., Ltd.

"""Robot-agnostic pen-spin env config; events, rewards, terminations and curriculum come from config/wuji_hand2.

Policy obs 155 = motion 89 + joint_pos 20 + joint_vel 20 + object_pose 6 + last_action 20: this term order is the
wuji-mjlab deploy/pen_spin observation, so never reorder or add ``policy`` terms.
"""

from __future__ import annotations

import copy
from dataclasses import MISSING
from pathlib import Path

import isaaclab.sim as sim_utils
from isaaclab.assets import ArticulationCfg, AssetBaseCfg, RigidObjectCfg
from isaaclab.envs import ManagerBasedRLEnvCfg
from isaaclab.managers import ObservationGroupCfg, ObservationTermCfg, SceneEntityCfg
from isaaclab.scene import InteractiveSceneCfg
from isaaclab.sensors import ContactSensorCfg
from isaaclab.terrains import TerrainImporterCfg
from isaaclab.utils import configclass
from isaaclab.utils.noise import AdditiveUniformNoiseCfg as Unoise

from wuji_isaaclab.assets.objects.jig_cfg import pen_spin_jig_cfg
from wuji_isaaclab.assets.objects.pen_cfg import PEN_CFG
from wuji_isaaclab.assets.robots.wuji_hand2 import WUJI_HAND2_CFG
from wuji_isaaclab.tasks.pen_spin import mdp
from wuji_isaaclab.tasks.pen_spin.constants import (
    CONTROL_DT_S,
    PHYSX_SOLVER_POSITION_ITERATIONS,
    PHYSX_SOLVER_VELOCITY_ITERATIONS,
    finger_joint_usd_names,
    hand_link_usd_names,
)
from wuji_isaaclab.tasks.reorient.mdp.contacts import make_contact_sensor_cfgs
from wuji_isaaclab.tasks.reorient.reorient_env_cfg import _LocalPlaneTerrainImporter

_PALM_USD_NAME = "r_wrist"  # HAND2_BODY_USD_NAMES["right_palm_link"]
RECIPE_DIR = Path(__file__).parent / "data" / "recipe"
DEFAULT_RECIPE = "03_continuous_multi_axis"
_SENSORS = make_contact_sensor_cfgs(object_prim_path="{ENV_REGEX_NS}/Pen")


def finger_joint_cfg() -> SceneEntityCfg:
    return SceneEntityCfg("robot", joint_names=list(finger_joint_usd_names()), preserve_order=True)


def wrist_cfg() -> SceneEntityCfg:
    return SceneEntityCfg("robot", body_names=[_PALM_USD_NAME], preserve_order=True)


def hand_links_cfg() -> SceneEntityCfg:
    return SceneEntityCfg("robot", body_names=list(hand_link_usd_names()), preserve_order=True)


@configclass
class PenSpinSceneCfg(InteractiveSceneCfg):
    terrain = TerrainImporterCfg(
        prim_path="/World/ground", terrain_type="plane", collision_group=-1, class_type=_LocalPlaneTerrainImporter
    )
    robot: ArticulationCfg = copy.deepcopy(WUJI_HAND2_CFG)
    """Placeholder; config/wuji_hand2/env_cfg.py replaces it with ``pen_spin_hand2_cfg()``."""
    object: RigidObjectCfg = copy.deepcopy(PEN_CFG)
    jig: AssetBaseCfg = pen_spin_jig_cfg()
    # Reorient's sensor names, which tasks/reorient/mdp/contacts.py looks up; ``cube_contact`` sits on the pen.
    cube_contact: ContactSensorCfg = _SENSORS["cube_contact"]
    hand_contact: ContactSensorCfg = _SENSORS["hand_contact"]


@configclass
class PenSpinPolicyObsCfg(ObservationGroupCfg):
    """155-D, deploy order. The camera model adds its noise regardless of ``enable_corruption``."""

    motion = ObservationTermCfg(func=mdp.generated_commands, params={"command_name": "motion"})
    joint_pos = ObservationTermCfg(
        func=mdp.joint_pos_biased,
        params={"asset_cfg": finger_joint_cfg(), "biased": True},
        noise=Unoise(n_min=-0.015, n_max=0.015),
    )
    # Finite-difference velocity through a 30 Hz low-pass; the critic's joint_vel is the simulator's, unfiltered.
    joint_vel = ObservationTermCfg(
        func=mdp.JointVelLowPass,
        params={"asset_cfg": finger_joint_cfg(), "cutoff_hz": 30.0},
        scale=0.25,
        noise=Unoise(n_min=-0.05, n_max=0.05),
    )
    object_pose = ObservationTermCfg(
        func=mdp.ObjectPoseCameraModel,
        params={
            "command_name": "motion",
            "robot_cfg": wrist_cfg(),
            "object_cfg": SceneEntityCfg("object"),
            "bias_position_m": (-0.008, 0.008),
            "bias_orientation_rad": (-0.05, 0.05),
            "noise_position_m": (-0.002, 0.002),
            "noise_orientation_rad": (-0.015, 0.015),
            "lag_ticks": (1, 1),
            "dropout_enter_prob": 0.03,
            "dropout_continue_prob": 0.78,
            "dropout_max_ticks": 40,
        },
    )
    last_action = ObservationTermCfg(func=mdp.previous_raw_action, params={"action_name": "joint_pos"})
    concatenate_terms: bool = True
    enable_corruption: bool = True


@configclass
class PenSpinCriticObsCfg(ObservationGroupCfg):
    motion = ObservationTermCfg(func=mdp.generated_commands, params={"command_name": "motion"})
    joint_pos = ObservationTermCfg(func=mdp.joint_pos_biased, params={"asset_cfg": finger_joint_cfg(), "biased": False})
    joint_vel = ObservationTermCfg(func=mdp.joint_vel_finger, params={"asset_cfg": finger_joint_cfg()}, scale=0.25)
    object_pose = ObservationTermCfg(
        func=mdp.object_axis_points_wrist_local_bounded,
        params={"command_name": "motion", "robot_cfg": wrist_cfg(), "object_cfg": SceneEntityCfg("object")},
    )
    last_action = ObservationTermCfg(func=mdp.previous_raw_action, params={"action_name": "joint_pos"})
    link_pos = ObservationTermCfg(
        func=mdp.link_pos_wrist_local, params={"link_cfg": hand_links_cfg(), "robot_cfg": wrist_cfg()}
    )
    joint_position_error = ObservationTermCfg(func=mdp.joint_position_error, params={"joint_cfg": finger_joint_cfg()})
    link_position_error = ObservationTermCfg(
        func=mdp.link_position_error, params={"link_cfg": hand_links_cfg(), "robot_cfg": wrist_cfg()}
    )
    concatenate_terms: bool = True
    enable_corruption: bool = False


@configclass
class PenSpinObservationsCfg:
    policy: PenSpinPolicyObsCfg = PenSpinPolicyObsCfg()
    critic: PenSpinCriticObsCfg = PenSpinCriticObsCfg()


@configclass
class PenSpinActionsCfg:
    joint_pos: mdp.SingleHandResidualEMAActionCfg = mdp.SingleHandResidualEMAActionCfg(
        asset_name="robot", joint_names=list(finger_joint_usd_names()), command_name="motion"
    )


@configclass
class PenSpinCommandsCfg:
    motion: mdp.SingleHandTrackingCommandCfg = mdp.SingleHandTrackingCommandCfg(
        recipe_path=str(RECIPE_DIR / f"{DEFAULT_RECIPE}.json"), debug_vis=False
    )


@configclass
class PenSpinEnvCfg(ManagerBasedRLEnvCfg):
    scene: PenSpinSceneCfg = PenSpinSceneCfg(num_envs=16384, env_spacing=0.75, replicate_physics=False)
    observations: PenSpinObservationsCfg = PenSpinObservationsCfg()
    actions: PenSpinActionsCfg = PenSpinActionsCfg()
    commands: PenSpinCommandsCfg = PenSpinCommandsCfg()
    events: object = MISSING
    rewards: object = MISSING
    terminations: object = MISSING
    curriculum: object = MISSING

    def __post_init__(self):
        self.sim = sim_utils.SimulationCfg(
            dt=0.005,
            render_interval=4,
            physx=sim_utils.PhysxCfg(
                enable_external_forces_every_iteration=True,
                max_position_iteration_count=PHYSX_SOLVER_POSITION_ITERATIONS,
                max_velocity_iteration_count=PHYSX_SOLVER_VELOCITY_ITERATIONS,
            ),
        )
        self.decimation = 4
        assert abs(self.sim.dt * self.decimation - CONTROL_DT_S) < 1e-9
        # Longer than any clip; episodes end on reference_end.
        self.episode_length_s = 60.0
        self.is_finite_horizon = False


__all__ = [
    "PenSpinActionsCfg",
    "PenSpinCommandsCfg",
    "PenSpinCriticObsCfg",
    "PenSpinEnvCfg",
    "PenSpinObservationsCfg",
    "PenSpinPolicyObsCfg",
    "PenSpinSceneCfg",
    "finger_joint_cfg",
    "hand_links_cfg",
    "wrist_cfg",
]
