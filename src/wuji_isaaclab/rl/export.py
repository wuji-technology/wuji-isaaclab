# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Wuji Technology Co., Ltd.

"""Deployment export: ``policy.onnx`` + ``config.json`` sidecar + ONNX identity metadata.

The ONNX graph itself comes from rsl-rl's own exporter; this module adds what a deployment-side policy loader
reads back: the control parameters and the semantic policy identity, written both into ``config.json`` and into
the ONNX ``metadata_props`` so a swapped sidecar is detected.

Everything is derived from the env config as a plain dict (``isaaclab.utils.dict.class_to_dict(env_cfg)``), so the
module stays importable without Kit.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import onnx

from wuji_isaaclab import REPO_ROOT
from wuji_isaaclab.assets.robots.wuji_hand2_joints import HAND2_JOINT_NAMES, HAND2_JOINT_USD_NAMES

POLICY_SCHEMA = 1
POLICY_IDENTITY_KEY = "wuji_policy_identity"
POLICY_IDENTITY_FIELDS = (
    "policy_schema",
    "hand_gen",
    "robot_mjcf",
    "joint_order",
    "default_joint_pos",
    "default_joint_pos_source",
    "obs_term_names",
)
DEFAULT_JOINT_POS_SOURCE = "scene.robot.init_state.joint_pos"
CONFIG_FILENAME = "config.json"
# Deployment commands the hand with the training actuator's own values; they stay out of the policy identity.
GAIN_CONFIG_KEYS = ("kp_nm_per_rad", "kd_nm_s_per_rad", "torque_limit_nm")
NUM_HAND_JOINTS = 20
# Import name of the wuji-hand2-2-description package; its directory name appears in the spawn path.
HAND2_DESCRIPTION_PACKAGE = "wuji_hand2_2_description"


class UnsupportedRobotAssetError(ValueError):
    """The env config's robot asset has no deploy identity.

    Accepted is a WUJI Hand 2 USD in the installed ``wuji-hand2-2-description`` package, or one below a ``hand2_2``
    directory inside this repository.
    """


@dataclass(frozen=True)
class JointTables:
    """Deploy joint order (task names) and the USD joint name each task name resolves to."""

    names: tuple[str, ...]
    usd_names: dict[str, str]

    def __post_init__(self) -> None:
        if len(self.names) != NUM_HAND_JOINTS or len(set(self.names)) != len(self.names):
            raise ValueError(f"Joint order must list {NUM_HAND_JOINTS} distinct joints, got {self.names!r}")
        missing = [name for name in self.names if name not in self.usd_names]
        if missing:
            raise ValueError(f"No USD joint name for {missing!r}")


def hand_generation(robot_asset: str) -> int:
    parts = Path(robot_asset).parts
    # "hand2_2" is the directory of the hand in a wuji-description repository checkout.
    is_hand2_2 = HAND2_DESCRIPTION_PACKAGE in parts or "hand2_2" in parts
    if is_hand2_2 and Path(robot_asset).name in {"wujihand2_2.usd", "wujihand2_2_cover.usd", "wujihand2_2_glove.usd"}:
        return 2
    raise UnsupportedRobotAssetError(f"Cannot determine hand generation from robot asset path {robot_asset!r}")


def _portable_asset(robot_asset: str) -> str:
    # The spawn path is absolute; exported files must not carry the local install or checkout location.
    parts = Path(robot_asset).parts
    if HAND2_DESCRIPTION_PACKAGE in parts:
        return Path(*parts[parts.index(HAND2_DESCRIPTION_PACKAGE) :]).as_posix()
    try:
        return Path(robot_asset).relative_to(REPO_ROOT).as_posix()
    except ValueError:
        raise UnsupportedRobotAssetError(
            f"Robot asset {robot_asset!r} is neither in the {HAND2_DESCRIPTION_PACKAGE} package nor under "
            f"{REPO_ROOT}; only those assets have a deploy identity"
        ) from None


def joint_tables_for(hand_gen: int) -> JointTables:
    if hand_gen != 2:
        raise UnsupportedRobotAssetError(f"Only WUJI Hand 2 joint tables ship with wuji_isaaclab, got gen {hand_gen}")
    return JointTables(tuple(HAND2_JOINT_NAMES), dict(HAND2_JOINT_USD_NAMES))


def policy_history_length(policy_obs_cfg: dict[str, Any]) -> int | None:
    group_history = policy_obs_cfg.get("history_length")
    if group_history is not None:
        return int(group_history)
    terms = [cfg for cfg in policy_obs_cfg.values() if _is_term_cfg(cfg)]
    if not terms:
        return None
    return max(int(cfg.get("history_length", 0) or 0) for cfg in terms)


def policy_observation_term_names(policy_obs_cfg: dict[str, Any]) -> list[str]:
    return [name for name, cfg in policy_obs_cfg.items() if _is_term_cfg(cfg)]


def _is_term_cfg(value: Any) -> bool:
    return isinstance(value, dict) and "func" in value


def infer_control_config(env_cfg: dict[str, Any]) -> dict[str, Any]:
    config: dict[str, Any] = {}
    actions = env_cfg.get("actions", {})
    joint_action_cfg = None
    if isinstance(actions, dict):
        if isinstance(actions.get("joint_pos"), dict):
            joint_action_cfg = actions["joint_pos"]
        else:
            joint_action_cfg = next((cfg for cfg in actions.values() if isinstance(cfg, dict)), None)

    if not isinstance(joint_action_cfg, dict):
        config["control_mode"] = "unknown"
        return config

    if all(key in joint_action_cfg for key in ("command_name", "residual_clip", "alpha")):
        # Deploy adds the scaled, clipped, EMA-filtered residual to the reference joint positions of the clip.
        return {
            "control_mode": "reference_residual",
            "action_scale": joint_action_cfg["scale"],
            "action_residual_clip": joint_action_cfg["residual_clip"],
            "action_ema_alpha": joint_action_cfg["alpha"],
        }

    for key in ("action_scale", "ema_alpha", "warmup_time_s"):
        if joint_action_cfg.get(key) is not None:
            config[key] = joint_action_cfg[key]
    if "ema_alpha" in config or "action_scale" in config:
        config["control_mode"] = "absolute"
    else:
        config["control_mode"] = "joint_limits"
    return config


def build_policy_identity(env_cfg: dict[str, Any]) -> dict[str, Any]:
    try:
        robot_cfg = env_cfg["scene"]["robot"]
        robot_asset = robot_cfg["spawn"]["usd_path"]
    except (KeyError, TypeError) as exc:
        raise ValueError("Cannot find the robot asset at scene.robot.spawn.usd_path in the env config") from exc
    if not isinstance(robot_asset, str) or not robot_asset:
        raise ValueError(f"scene.robot.spawn.usd_path must be a non-empty string, got {robot_asset!r}")

    hand_gen = hand_generation(robot_asset)
    robot_asset = _portable_asset(robot_asset)
    tables = joint_tables_for(hand_gen)

    try:
        joint_pos_rules = robot_cfg["init_state"]["joint_pos"]
    except (KeyError, TypeError) as exc:
        raise ValueError(f"Cannot find {DEFAULT_JOINT_POS_SOURCE} in the env config") from exc
    if not isinstance(joint_pos_rules, dict):
        raise ValueError(f"{DEFAULT_JOINT_POS_SOURCE} must be a regex-to-value mapping")

    default_joint_pos: list[float] = []
    for joint_name in tables.names:
        usd_name = tables.usd_names[joint_name]
        matches: list[tuple[str, Any]] = []
        for pattern, value in joint_pos_rules.items():
            if not isinstance(pattern, str):
                raise ValueError(f"Joint position pattern must be a string, got {pattern!r}")
            try:
                matched = re.fullmatch(pattern, usd_name) is not None
            except re.error as exc:
                raise ValueError(f"Invalid joint position regex {pattern!r}: {exc}") from exc
            if matched:
                matches.append((pattern, value))
        if len(matches) != 1:
            matched_patterns = [pattern for pattern, _ in matches]
            raise ValueError(
                f"Joint {joint_name!r} (USD {usd_name!r}) matched {len(matches)} {DEFAULT_JOINT_POS_SOURCE} "
                f"patterns {matched_patterns!r}; expected exactly one"
            )
        pattern, value = matches[0]
        try:
            default_joint_pos.append(float(value))
        except (TypeError, ValueError) as exc:
            raise ValueError(f"Joint position pattern {pattern!r} has non-numeric value {value!r}") from exc

    try:
        policy_obs_cfg = env_cfg["observations"]["policy"]
    except (KeyError, TypeError) as exc:
        raise ValueError("Cannot find observations.policy in the env config") from exc
    if not isinstance(policy_obs_cfg, dict):
        raise ValueError("observations.policy must be a mapping of observation terms")
    obs_term_names = policy_observation_term_names(policy_obs_cfg)
    if not obs_term_names:
        raise ValueError("observations.policy must contain at least one observation term")

    return {
        "policy_schema": POLICY_SCHEMA,
        "hand_gen": hand_gen,
        "robot_mjcf": robot_asset,
        "joint_order": list(tables.names),
        "default_joint_pos": default_joint_pos,
        "default_joint_pos_source": DEFAULT_JOINT_POS_SOURCE,
        "obs_term_names": obs_term_names,
    }


def _joint_parameter(table: Any, usd_name: str, label: str) -> float:
    """One joint's value from an actuator cfg field: a number for every joint, or a regex-to-value mapping."""
    if isinstance(table, dict):
        matches = [value for pattern, value in table.items() if re.fullmatch(str(pattern), usd_name)]
        if len(matches) != 1:
            raise ValueError(f"{label}: {len(matches)} entries match USD joint {usd_name!r}; expected exactly one")
        table = matches[0]
    if isinstance(table, bool) or not isinstance(table, (int, float)):
        raise ValueError(f"{label}: expected a number for USD joint {usd_name!r}, got {table!r}")
    value = float(table)
    if not 0.0 < value < float("inf"):
        raise ValueError(f"{label}: USD joint {usd_name!r} has {value!r}; it must be positive and finite")
    return value


def actuator_gain_config(env_cfg: dict[str, Any], tables: JointTables) -> dict[str, list[float]]:
    """Read the training actuators' stiffness, servo damping and effort limit in deploy joint order.

    Every joint must be driven by exactly one actuator group. ``servo_damping``, where a group defines it, is the
    velocity gain without the passive joint damping folded into ``damping``.
    """
    try:
        actuators = env_cfg["scene"]["robot"]["actuators"]
    except (KeyError, TypeError) as exc:
        raise ValueError("Cannot find scene.robot.actuators in the env config") from exc
    if not isinstance(actuators, dict) or not actuators:
        raise ValueError("scene.robot.actuators must be a non-empty mapping of actuator groups")

    kp: list[float] = []
    kd: list[float] = []
    torque_limit: list[float] = []
    for joint_name in tables.names:
        usd_name = tables.usd_names[joint_name]
        groups = [
            (name, cfg)
            for name, cfg in actuators.items()
            if isinstance(cfg, dict)
            and any(re.fullmatch(str(expr), usd_name) for expr in cfg.get("joint_names_expr") or ())
        ]
        if len(groups) != 1:
            raise ValueError(
                f"Joint {joint_name!r} (USD {usd_name!r}) is driven by {len(groups)} actuator groups "
                f"{[name for name, _ in groups]!r}; expected exactly one"
            )
        name, cfg = groups[0]
        label = f"scene.robot.actuators.{name}"
        damping_field = "servo_damping" if cfg.get("servo_damping") is not None else "damping"
        limit_field = "effort_limit_sim" if cfg.get("effort_limit_sim") is not None else "effort_limit"
        kp.append(_joint_parameter(cfg.get("stiffness"), usd_name, f"{label}.stiffness"))
        kd.append(_joint_parameter(cfg.get(damping_field), usd_name, f"{label}.{damping_field}"))
        torque_limit.append(_joint_parameter(cfg.get(limit_field), usd_name, f"{label}.{limit_field}"))
    return dict(zip(GAIN_CONFIG_KEYS, (kp, kd, torque_limit), strict=True))


def build_control_config(env_cfg: dict[str, Any]) -> dict[str, Any]:
    """The Kit-free part of the export config: control mode / action post-processing, ``ctrl_dt``, history."""
    if not isinstance(env_cfg, dict):
        raise ValueError("Cannot build the export config: env_cfg must be a dict (class_to_dict of the env config)")

    config: dict[str, Any] = {}
    config.update(infer_control_config(env_cfg))

    try:
        config["ctrl_dt"] = int(env_cfg["decimation"]) * float(env_cfg["sim"]["dt"])
    except (KeyError, TypeError, ValueError) as exc:
        raise ValueError("Cannot read decimation and sim.dt from the env config") from exc

    observations = env_cfg.get("observations")
    policy_obs_cfg = observations.get("policy") if isinstance(observations, dict) else None
    if isinstance(policy_obs_cfg, dict):
        history_len = policy_history_length(policy_obs_cfg)
        if history_len is not None:
            config["history_len"] = history_len
    return config


def build_export_config(env_cfg: dict[str, Any]) -> dict[str, Any]:
    config = build_control_config(env_cfg)
    config.update(build_policy_identity(env_cfg))
    config.update(actuator_gain_config(env_cfg, joint_tables_for(config["hand_gen"])))
    return config


def policy_identity_from_config(config: dict[str, Any]) -> dict[str, Any]:
    missing = [field for field in POLICY_IDENTITY_FIELDS if field not in config]
    if missing:
        raise ValueError(f"Export config is missing policy identity fields: {missing}")
    return {field: config[field] for field in POLICY_IDENTITY_FIELDS}


def set_policy_identity_metadata(model: onnx.ModelProto, identity: dict[str, Any]) -> None:
    encoded = json.dumps(identity, sort_keys=True, separators=(",", ":"))
    for prop in model.metadata_props:
        if prop.key == POLICY_IDENTITY_KEY:
            prop.value = encoded
            return
    prop = model.metadata_props.add()
    prop.key = POLICY_IDENTITY_KEY
    prop.value = encoded


def export_policy(
    runner,
    env_cfg: dict[str, Any],
    export_dir: str | Path,
    filename: str = "policy.onnx",
) -> Path:
    """Write ``<export_dir>/<filename>`` (identity-stamped ONNX) and ``<export_dir>/config.json``.

    The config is built before anything is written so a checkpoint whose env config cannot be mapped to a
    deploy identity leaves no partially exported files behind.
    """
    config = build_export_config(env_cfg)
    identity = policy_identity_from_config(config)

    export_dir = Path(export_dir)
    runner.export_policy_to_onnx(path=str(export_dir), filename=filename)
    onnx_path = export_dir / filename
    model = onnx.load(str(onnx_path))
    set_policy_identity_metadata(model, identity)
    onnx.save(model, str(onnx_path))
    (export_dir / CONFIG_FILENAME).write_text(json.dumps(config, indent=2) + "\n")
    return onnx_path
