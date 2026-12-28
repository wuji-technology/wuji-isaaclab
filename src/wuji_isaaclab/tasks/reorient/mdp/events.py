# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Wuji Technology Co., Ltd.

"""Event terms and domain randomization for the reorient task."""

from __future__ import annotations

from isaaclab.envs.mdp.events import (
    randomize_actuator_gains,
    randomize_joint_parameters,
    randomize_rigid_body_mass,
    randomize_rigid_body_material,
)
from isaaclab.managers import EventTermCfg, SceneEntityCfg
from isaaclab.utils import string_to_callable

from wuji_isaaclab.assets.robots.hand_collision_groups import configure_hand_collision_groups
from wuji_isaaclab.assets.robots.wuji_hand2 import HAND2_JOINT_NAMES, HAND2_JOINT_USD_NAMES
from wuji_isaaclab.tasks.reorient.constants import CUBE_SIZE_SCALE_RANGE
from wuji_isaaclab.tasks.reorient.mdp.contact_dr import (
    randomize_hand_contact_materials,
    rejitter_hand_rest_offsets,
    write_hand_rest_offsets,
)
from wuji_isaaclab.tasks.reorient.mdp.disturbance import apply_velocity_disturbance
from wuji_isaaclab.tasks.reorient.mdp.joint_reset import reset_joints_within_limits_range
from wuji_isaaclab.tasks.reorient.mdp.randomization import (
    randomize_cube_com,
    randomize_cube_mass,
    randomize_cube_scale,
    randomize_encoder_bias,
    randomize_link_inertia,
)
from wuji_isaaclab.tasks.reorient.mdp.reset import (
    random_quat_uniform,
    reset_disturbance_caches,
    reset_object_orientation,
    reset_root_pose_about_world_axes,
    resolve_env_ids,
)

__all__ = [
    "ROBOT_PITCH_RANGE",
    "REORIENT_PLAY_DISABLED_EVENTS",
    "apply_velocity_disturbance",
    "assert_no_robot_material_randomization",
    "build_reorient_events",
    "joint_reset_position_range",
    "random_quat_uniform",
    "randomize_cube_com",
    "randomize_cube_mass",
    "randomize_cube_scale",
    "randomize_encoder_bias",
    "randomize_link_inertia",
    "reset_disturbance_caches",
    "reset_joints_within_limits_range",
    "reset_object_orientation",
    "reset_root_pose_about_world_axes",
    "resolve_env_ids",
]

ROBOT_PITCH_RANGE = (-0.4, 0.1)

_JOINT_RESET_RANGE_BY_JOINT_INDEX = {
    "joint1": (-0.3, -0.1),
    "joint2": (0.0, 0.0),
    "joint3": (-0.3, -0.1),
    "joint4": (-0.3, -0.1),
}

REORIENT_PLAY_DISABLED_EVENTS = frozenset(
    {
        "object_disturbance_force",
        "reset_object_disturbance_force",
        "hand_rest_offset_rejitter",
        "object_com",
        "object_size",
        "object_mass",
        "pd_gains",
        "robot_dof_armature",
        "encoder_bias",
        "robot_link_inertia",
        "robot_link_mass",
    }
)


def joint_reset_position_range() -> dict[str, tuple[float, float]]:
    """Per-joint reset offsets keyed by USD joint name."""
    return {
        HAND2_JOINT_USD_NAMES[name]: _JOINT_RESET_RANGE_BY_JOINT_INDEX[name.rsplit("_", 1)[1]]
        for name in HAND2_JOINT_NAMES
    }


def assert_no_robot_material_randomization(events) -> None:
    """Reject ``randomize_rigid_body_material`` on the robot: it silently breaks the hand's compliant materials."""
    terms = events.items() if isinstance(events, dict) else vars(events).items()
    for name, term in terms:
        if not isinstance(term, EventTermCfg):
            continue
        func = string_to_callable(term.func) if isinstance(term.func, str) else term.func
        material_term = isinstance(func, randomize_rigid_body_material) or (
            isinstance(func, type) and issubclass(func, randomize_rigid_body_material)
        )
        asset_cfg = term.params.get("asset_cfg")
        if material_term and isinstance(asset_cfg, SceneEntityCfg) and asset_cfg.name == "robot":
            raise ValueError(
                f"Event term '{name}' applies randomize_rigid_body_material to the robot; tensor material writes break"
                " the hand's compliant contact materials (see mdp.contact_dr)."
            )


def build_reorient_events(play: bool = False) -> dict[str, EventTermCfg]:
    events = {
        "reset_robot_pose": EventTermCfg(
            func=reset_root_pose_about_world_axes,
            mode="reset",
            params={
                "pose_range": {"pitch": ROBOT_PITCH_RANGE},
                "pivot_in_root": (0.0, 0.0, 0.0),
                "asset_cfg": SceneEntityCfg("robot"),
            },
        ),
        "reset_robot_joints": EventTermCfg(
            func=reset_joints_within_limits_range,
            mode="reset",
            params={
                "asset_cfg": SceneEntityCfg("robot"),
                "position_range": joint_reset_position_range(),
                "use_default_offset": True,
            },
        ),
        "reset_object_pose": EventTermCfg(
            func=reset_object_orientation,
            mode="reset",
            params={"pos_noise": 0.01, "asset_cfg": SceneEntityCfg("object")},
        ),
        "object_disturbance_force": EventTermCfg(
            func=apply_velocity_disturbance,
            mode="interval",
            interval_range_s=(0.6, 1.8),
            params={
                "min_speed": 0.05,
                "max_speed": 0.15,
                "warmup_time_s": 3.0,
                "warmup_frac": 0.05,
                "rampup_frac": 0.80,
                "use_time_ramp": True,
                "adaptive_curriculum_term": "adaptive_episode",
            },
        ),
        "reset_object_disturbance_force": EventTermCfg(func=reset_disturbance_caches, mode="reset"),
        "hand_collision_groups": EventTermCfg(
            mode="prestartup", func=configure_hand_collision_groups, params={"asset_cfg": SceneEntityCfg("robot")}
        ),
        "hand_contact_materials": EventTermCfg(
            mode="prestartup",
            func=randomize_hand_contact_materials,
            params={
                "nominal": play,
                "dr_space": "multiplier",
                "asset_cfg": SceneEntityCfg("robot"),
            },
        ),
        "hand_rest_offsets": EventTermCfg(
            mode="startup", func=write_hand_rest_offsets, params={"asset_cfg": SceneEntityCfg("robot")}
        ),
        "hand_rest_offset_rejitter": EventTermCfg(
            mode="reset", func=rejitter_hand_rest_offsets, params={"asset_cfg": SceneEntityCfg("robot")}
        ),
        "object_size": EventTermCfg(
            mode="prestartup",
            func=randomize_cube_scale,
            params={"asset_cfg": SceneEntityCfg("object"), "scale_range": CUBE_SIZE_SCALE_RANGE},
        ),
        "object_com": EventTermCfg(
            mode="startup",
            func=randomize_cube_com,
            params={"asset_cfg": SceneEntityCfg("object"), "com_range": (-0.003, 0.003)},
        ),
        "object_mass": EventTermCfg(
            mode="startup",
            func=randomize_cube_mass,
            params={
                "asset_cfg": SceneEntityCfg("object"),
                "mass_distribution_params": (0.4, 1.6),
                "operation": "scale",
                "recompute_inertia": True,
            },
        ),
        "pd_gains": EventTermCfg(
            mode="startup",
            func=randomize_actuator_gains,
            params={
                "asset_cfg": SceneEntityCfg("robot"),
                "stiffness_distribution_params": (0.75, 1.5),
                "damping_distribution_params": (0.5, 2.0),
                "operation": "scale",
                "distribution": "log_uniform",
            },
        ),
        "robot_dof_armature": EventTermCfg(
            mode="startup",
            func=randomize_joint_parameters,
            params={
                "asset_cfg": SceneEntityCfg("robot"),
                "armature_distribution_params": (0.75, 1.3),
                "operation": "scale",
                "distribution": "uniform",
            },
        ),
        "encoder_bias": EventTermCfg(mode="startup", func=randomize_encoder_bias, params={"bias_range": (-0.01, 0.01)}),
        "robot_link_inertia": EventTermCfg(
            mode="startup",
            func=randomize_link_inertia,
            params={"asset_cfg": SceneEntityCfg("robot"), "scale_range": (0.4, 1.5)},
        ),
        "robot_link_mass": EventTermCfg(
            mode="startup",
            func=randomize_rigid_body_mass,
            params={
                "asset_cfg": SceneEntityCfg("robot"),
                "mass_distribution_params": (0.4, 1.5),
                "operation": "scale",
                "recompute_inertia": False,
            },
        ),
    }
    if play:
        for name in REORIENT_PLAY_DISABLED_EVENTS:
            events.pop(name)
    return events
