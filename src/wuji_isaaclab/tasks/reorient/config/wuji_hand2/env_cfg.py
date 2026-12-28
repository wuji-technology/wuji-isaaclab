# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Wuji Technology Co., Ltd.

from __future__ import annotations

from isaaclab.actuators import ImplicitActuatorCfg
from isaaclab.utils import configclass

from wuji_isaaclab.assets.play_view import add_play_view
from wuji_isaaclab.assets.robots.wuji_hand2 import HAND2_JOINT_NAMES, HAND2_JOINT_USD_NAMES, HAND2_USD_JOINT_NAMES
from wuji_isaaclab.tasks.reorient import mdp
from wuji_isaaclab.tasks.reorient.constants import (
    HAND2_DEFAULT_JOINT_POS,
    HAND2_MOUNT_POS_W,
    HAND2_MOUNT_QUAT_W,
    HAND2_REORIENT_DRIVE,
    PHYSX_SOLVER_POSITION_ITERATIONS,
    PHYSX_SOLVER_VELOCITY_ITERATIONS,
)
from wuji_isaaclab.tasks.reorient.reorient_env_cfg import ReorientEnvCfg, ReorientSceneCfg


def _drive_field(index: int) -> dict[str, float]:
    return {HAND2_JOINT_USD_NAMES[name]: float(HAND2_REORIENT_DRIVE[name][index]) for name in HAND2_JOINT_NAMES}


def reorient_finger_actuator_cfg() -> ImplicitActuatorCfg:
    return ImplicitActuatorCfg(
        joint_names_expr=list(HAND2_USD_JOINT_NAMES),
        stiffness=_drive_field(0),
        damping=_drive_field(1),
        effort_limit_sim=_drive_field(2),
        friction=0.0,
    )


@configclass
class WujiHand2ReorientEnvCfg(ReorientEnvCfg):
    scene: ReorientSceneCfg = ReorientSceneCfg(num_envs=16384, env_spacing=0.75, replicate_physics=False)

    def __post_init__(self):
        super().__post_init__()
        self.scene.robot.init_state.pos = tuple(HAND2_MOUNT_POS_W)
        self.scene.robot.init_state.rot = tuple(HAND2_MOUNT_QUAT_W)
        self.scene.robot.init_state.joint_pos = {
            HAND2_JOINT_USD_NAMES[name]: value for name, value in HAND2_DEFAULT_JOINT_POS.items()
        }
        self.scene.robot.actuators = {"fingers": reorient_finger_actuator_cfg()}
        self.scene.robot.spawn.articulation_props.solver_position_iteration_count = PHYSX_SOLVER_POSITION_ITERATIONS
        self.scene.robot.spawn.articulation_props.solver_velocity_iteration_count = PHYSX_SOLVER_VELOCITY_ITERATIONS


@configclass
class WujiHand2ReorientEnvCfg_PLAY(WujiHand2ReorientEnvCfg):
    def __post_init__(self):
        super().__post_init__()
        self.scene.num_envs = 4
        self.scene.env_spacing = 0.5
        # Far enough back to keep the goal marker above the hand in frame.
        add_play_view(self, eye=(-0.503, 0.443, 0.822), lookat=(-0.06, 0.0, 0.57))
        self.episode_length_s = 60.0
        self.commands.reorient_command.debug_vis = True
        self.events = mdp.build_reorient_events(play=True)
        self.curriculum = {}
        self.observations.policy.enable_corruption = False
        self.observations.policy.cube_pos_in_tag.params["injection_prob"] = 0.0
        self.observations.policy.cube_ori_error.params["injection_prob"] = 0.0


__all__ = [
    "WujiHand2ReorientEnvCfg",
    "WujiHand2ReorientEnvCfg_PLAY",
]
