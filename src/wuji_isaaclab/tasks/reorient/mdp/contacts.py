# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0 AND BSD-3-Clause
# Copyright 2026 Wuji Technology Co., Ltd.

"""Contact queries on two Isaac Lab ContactSensors.

``cube_contact`` sits on the cube (one body per env, so the per-filter force matrix is valid) and filters
against every hand body that carries a collider; ``hand_contact`` sits on all finger bodies without a
filter. A contact counts when the normal-force norm exceeds a threshold; self-contact is the
finger body's net contact force minus its share from the cube (the only other object a finger can touch).
"""

from __future__ import annotations

import re
from typing import TYPE_CHECKING

import torch
from isaaclab.sensors import ContactSensor, ContactSensorCfg

from wuji_isaaclab.assets.robots.wuji_hand2 import (
    DISTAL_OBJECT_BODIES,
    FINGER_BODIES,
    FINGERTIP_SITE_BODIES,
    HAND2_BODY_USD_NAMES,
    PALM_OBJECT_BODIES,
    TIP_CONTACT_BODIES,
)
from wuji_isaaclab.assets.robots.wuji_hand2_geometry import HAND2_GEOMETRY

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedRLEnv

CUBE_CONTACT_SENSOR = "cube_contact"
HAND_CONTACT_SENSOR = "hand_contact"
# A lifted cube reads exactly 0 N and every real touch >= 0.07 N; the low bound also counts light grazes.
DEFAULT_CONTACT_FORCE_THRESHOLD = 1e-3

CONTACT_GROUPS: dict[str, tuple[str, ...]] = {
    "tip": TIP_CONTACT_BODIES,
    "palm": PALM_OBJECT_BODIES,
    "distal": DISTAL_OBJECT_BODIES,
    "finger": FINGER_BODIES,
}

_INDEX_ATTR = "_reorient_contact_index"
_FINGER_RE = re.compile(r"^(.+_finger[1-5])_(?:link4|tip_sensor|tip)$")

__all__ = [
    "CONTACT_GROUPS",
    "CUBE_CONTACT_SENSOR",
    "DEFAULT_CONTACT_FORCE_THRESHOLD",
    "HAND_CONTACT_SENSOR",
    "SyncFreeContactSensor",
    "contact_found",
    "contact_group_bodies",
    "cube_contact_filter_paths",
    "finger_self_contact_force",
    "finger_self_contact_found",
    "fingertip_contact_found",
    "make_contact_sensor_cfgs",
]

_OUTDATED_UNKNOWN = object()


class SyncFreeContactSensor(ContactSensor):
    """IsaacLab ``ContactSensor`` that knows on the host which envs are outdated instead of reading
    ``_is_outdated.nonzero()`` on every data access, and resets through ``index_fill_``.

    With ``update_period == 0`` every ``update`` marks every env outdated (the timestamp never runs behind the last
    update), so until the next data access the outdated set is either all envs or exactly the ids passed to
    ``reset``. Refreshing that set reproduces the base class bit for bit: ``_update_buffers_impl`` only gathers and
    scatters per env. Two partial resets between accesses fall back to the base class's ``nonzero()``.
    """

    def __init__(self, cfg: ContactSensorCfg):
        if cfg.update_period != 0.0:
            raise ValueError(f"SyncFreeContactSensor requires update_period == 0, got {cfg.update_period}.")
        super().__init__(cfg)
        self._all_env_ids: torch.Tensor | None = None
        self._outdated_ids = _OUTDATED_UNKNOWN

    def _initialize_impl(self):
        super()._initialize_impl()
        self._all_env_ids = torch.arange(self._num_envs, device=self._device)
        self._outdated_ids = self._all_env_ids

    def _mark_outdated(self, env_ids) -> None:
        current = self._outdated_ids
        if current is None or env_ids is self._all_env_ids:
            self._outdated_ids = env_ids
        elif current is not self._all_env_ids:
            self._outdated_ids = _OUTDATED_UNKNOWN

    def update(self, dt: float, force_recompute: bool = False):
        self._outdated_ids = self._all_env_ids
        super().update(dt, force_recompute)

    def reset(self, env_ids=None):
        if not isinstance(env_ids, torch.Tensor):
            super().reset(env_ids)
            self._mark_outdated(self._all_env_ids if env_ids is None or env_ids == slice(None) else _OUTDATED_UNKNOWN)
            return
        # SensorBase.reset and ContactSensor.reset of IsaacLab 2.3.2.
        self._timestamp.index_fill_(0, env_ids, 0.0)
        self._timestamp_last_update.index_fill_(0, env_ids, 0.0)
        self._is_outdated.index_fill_(0, env_ids, True)
        data = self._data
        data.net_forces_w.index_fill_(0, env_ids, 0.0)
        data.net_forces_w_history.index_fill_(0, env_ids, 0.0)
        if len(self.cfg.filter_prim_paths_expr) != 0:
            data.force_matrix_w.index_fill_(0, env_ids, 0.0)
            data.force_matrix_w_history.index_fill_(0, env_ids, 0.0)
        if self.cfg.track_air_time:
            for buf in (data.current_air_time, data.last_air_time, data.current_contact_time, data.last_contact_time):
                buf.index_fill_(0, env_ids, 0.0)
        if self.cfg.track_contact_points:
            data.contact_pos_w.index_fill_(0, env_ids, float("nan"))
        if self.cfg.track_friction_forces:
            data.friction_forces_w.index_fill_(0, env_ids, 0.0)
        self._mark_outdated(env_ids)

    def _update_outdated_buffers(self):
        env_ids = self._outdated_ids
        if env_ids is None:
            return
        if env_ids is _OUTDATED_UNKNOWN:
            super()._update_outdated_buffers()
        else:
            self._update_buffers_impl(env_ids)
            self._timestamp_last_update[env_ids] = self._timestamp[env_ids]
            self._is_outdated.index_fill_(0, env_ids, False)
        self._outdated_ids = None


def contact_group_bodies(group: str) -> tuple[str, ...]:
    try:
        return CONTACT_GROUPS[group]
    except KeyError:
        raise KeyError(f"Unknown contact group '{group}'. Expected one of {sorted(CONTACT_GROUPS)}.") from None


def cube_contact_filter_paths(robot_prim_path: str = "{ENV_REGEX_NS}/Robot") -> list[str]:
    return [f"{robot_prim_path}/{HAND2_BODY_USD_NAMES[name]}" for name in HAND2_GEOMETRY.collider_bodies]


def make_contact_sensor_cfgs(
    robot_prim_path: str = "{ENV_REGEX_NS}/Robot", object_prim_path: str = "{ENV_REGEX_NS}/Cube"
) -> dict[str, ContactSensorCfg]:
    """Sensor cfgs keyed by their scene attribute names; both assets must spawn with ``activate_contact_sensors``."""
    finger_regex = "|".join(HAND2_BODY_USD_NAMES[name] for name in FINGER_BODIES)
    return {
        CUBE_CONTACT_SENSOR: ContactSensorCfg(
            class_type=SyncFreeContactSensor,
            prim_path=object_prim_path,
            filter_prim_paths_expr=cube_contact_filter_paths(robot_prim_path),
            update_period=0.0,
            history_length=0,
        ),
        HAND_CONTACT_SENSOR: ContactSensorCfg(
            class_type=SyncFreeContactSensor,
            prim_path=f"{robot_prim_path}/({finger_regex})",
            update_period=0.0,
            history_length=0,
        ),
    }


class _ContactIndex:
    """Column/body indices resolved once per env; order of the constants, not of PhysX."""

    def __init__(self, env: ManagerBasedRLEnv):
        cube_sensor: ContactSensor = env.scene.sensors[CUBE_CONTACT_SENSOR]
        hand_sensor: ContactSensor = env.scene.sensors[HAND_CONTACT_SENSOR]
        device = env.device

        if cube_sensor.num_bodies != 1:
            raise RuntimeError(
                f"'{CUBE_CONTACT_SENSOR}' must cover exactly one body per env (got {cube_sensor.num_bodies}); "
                "Isaac Lab's filtered force matrix is only valid for single-body sensors."
            )
        collider_bodies = HAND2_GEOMETRY.collider_bodies
        usd_to_task = {HAND2_BODY_USD_NAMES[name]: name for name in collider_bodies}
        view = cube_sensor.contact_physx_view
        num_filters = view.filter_count
        # omni.physics.tensors 107.3: filter_paths is [sensor_count][filter_count], each env's filters in column order.
        env0_paths = (
            view.filter_paths[0]
            if view.filter_paths and not isinstance(view.filter_paths[0], str)
            else view.filter_paths[:num_filters]
        )
        filter_leafs = [path.rsplit("/", 1)[-1] for path in env0_paths]
        column_names = [usd_to_task.get(leaf) for leaf in filter_leafs]
        if (
            num_filters != len(collider_bodies)
            or len(column_names) != num_filters
            or None in column_names
            or len(set(column_names)) != num_filters
        ):
            raise RuntimeError(
                f"'{CUBE_CONTACT_SENSOR}' filter columns do not match the hand's collider bodies: "
                f"filter_count={num_filters}, columns={filter_leafs}"
            )
        self.collider_columns = {name: idx for idx, name in enumerate(column_names)}
        self.group_columns = {
            group: torch.tensor([self.collider_columns[name] for name in bodies], dtype=torch.long, device=device)
            for group, bodies in CONTACT_GROUPS.items()
        }

        hand_ids, _ = hand_sensor.find_bodies(
            [HAND2_BODY_USD_NAMES[name] for name in FINGER_BODIES], preserve_order=True
        )
        if len(hand_ids) != len(FINGER_BODIES):
            raise RuntimeError(
                f"'{HAND_CONTACT_SENSOR}' resolved {len(hand_ids)} of {len(FINGER_BODIES)} finger bodies: "
                f"{hand_sensor.body_names}"
            )
        self.finger_body_ids = torch.tensor(hand_ids, dtype=torch.long, device=device)

        tip_fingers = [_FINGER_RE.fullmatch(name) for name in TIP_CONTACT_BODIES]
        site_fingers = [_FINGER_RE.fullmatch(name) for name in FINGERTIP_SITE_BODIES]
        if not all(tip_fingers) or not all(site_fingers):
            raise RuntimeError(
                f"Cannot bind fingertip contacts: tip bodies={TIP_CONTACT_BODIES}, sites={FINGERTIP_SITE_BODIES}"
            )
        tip_by_finger = {}
        for col, match in enumerate(tip_fingers):
            tip_by_finger.setdefault(match.group(1), []).append(col)
        widths = {len(cols) for cols in tip_by_finger.values()}
        if len(widths) != 1 or set(tip_by_finger) != {m.group(1) for m in site_fingers}:
            raise RuntimeError(
                f"Fingertip tip-body/site finger sets do not match: {tip_by_finger}, {FINGERTIP_SITE_BODIES}"
            )
        self.fingertip_tip_columns = torch.tensor(
            [tip_by_finger[m.group(1)] for m in site_fingers], dtype=torch.long, device=device
        )


def _get_index(env: ManagerBasedRLEnv) -> _ContactIndex:
    index = getattr(env, _INDEX_ATTR, None)
    if index is None:
        index = _ContactIndex(env)
        setattr(env, _INDEX_ATTR, index)
    return index


def contact_found(
    env: ManagerBasedRLEnv, group: str, threshold: float = DEFAULT_CONTACT_FORCE_THRESHOLD
) -> torch.Tensor:
    """(N, len(group)) bool: the cube-vs-body normal force exceeds ``threshold`` [N]."""
    bodies = contact_group_bodies(group)
    sensor: ContactSensor = env.scene.sensors[CUBE_CONTACT_SENSOR]
    force_matrix = sensor.data.force_matrix_w
    if force_matrix is None:
        return torch.zeros((env.num_envs, len(bodies)), dtype=torch.bool, device=env.device)
    columns = _get_index(env).group_columns[group]
    return torch.linalg.norm(force_matrix[:, 0, columns], dim=-1) > threshold


def fingertip_contact_found(env: ManagerBasedRLEnv, threshold: float = DEFAULT_CONTACT_FORCE_THRESHOLD) -> torch.Tensor:
    """(N, 5) bool in FINGERTIP_SITE_BODIES order: either tip collider of the finger touches the cube."""
    tip = contact_found(env, "tip", threshold)
    return tip[:, _get_index(env).fingertip_tip_columns].any(dim=-1)


def finger_self_contact_force(env: ManagerBasedRLEnv) -> torch.Tensor | None:
    """Net normal force on each finger body minus its share from the cube, (N, len(FINGER_BODIES), 3)."""
    hand_sensor: ContactSensor = env.scene.sensors[HAND_CONTACT_SENSOR]
    cube_sensor: ContactSensor = env.scene.sensors[CUBE_CONTACT_SENSOR]
    net = hand_sensor.data.net_forces_w
    force_matrix = cube_sensor.data.force_matrix_w
    if net is None or force_matrix is None:
        return None
    index = _get_index(env)
    # force_matrix_w is the force on the cube; the finger receives its negative.
    return net[:, index.finger_body_ids] + force_matrix[:, 0, index.group_columns["finger"]]


def finger_self_contact_found(
    env: ManagerBasedRLEnv, threshold: float = DEFAULT_CONTACT_FORCE_THRESHOLD
) -> torch.Tensor:
    """(N, len(FINGER_BODIES)) bool: residual (non-cube) contact force exceeds ``threshold`` [N]."""
    residual = finger_self_contact_force(env)
    if residual is None:
        return torch.zeros((env.num_envs, len(FINGER_BODIES)), dtype=torch.bool, device=env.device)
    return torch.linalg.norm(residual, dim=-1) > threshold
