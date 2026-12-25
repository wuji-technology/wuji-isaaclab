# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Wuji Technology Co., Ltd.

"""Cage escape penalty and the shared cage counter.

The cage is the axis-aligned bounding box, in the palm frame, of the palm and the 20 finger links,
padded by ``margin`` on every side and by ``up_margin`` along the palm normal. The reward term keeps a
per-env counter that rises while the cube is outside and decays otherwise; the counter is shared on the
environment (``env._cage_penalty_counter``) so the drop termination, the critic observation and the
metrics can read it.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch
from isaaclab.managers import ManagerTermBase, SceneEntityCfg
from isaaclab.utils.math import quat_apply, quat_apply_inverse

from wuji_isaaclab.assets.robots.wuji_hand2 import HAND2_BODY_USD_NAMES, HAND2_PALM_NORMAL_AXIS
from wuji_isaaclab.tasks.reorient.constants import CAGE_BODIES
from wuji_isaaclab.tasks.reorient.sync_free import device_index, fill_rows

if TYPE_CHECKING:
    from isaaclab.assets import Articulation, RigidObject
    from isaaclab.envs import ManagerBasedRLEnv
    from isaaclab.managers import RewardTermCfg

_CAGE_COUNTER_ATTR = "_cage_penalty_counter"
_CAGE_UP_MARGIN = 0.03
_DEFAULT_CAGE_UP_AXIS = HAND2_PALM_NORMAL_AXIS
DEFAULT_MAX_OUTSIDE_STEPS = 25
DEFAULT_MAX_COUNT = 37.5

__all__ = [
    "CageEscapePenalty",
    "DEFAULT_MAX_COUNT",
    "DEFAULT_MAX_OUTSIDE_STEPS",
    "cage_drop",
    "cage_robot_cfg",
    "compute_cage_escalation",
    "compute_cage_geometry",
    "read_cage_penalty_counter",
    "update_cage_penalty_counter",
]


def cage_robot_cfg() -> SceneEntityCfg:
    """Palm first, then the 20 finger links, resolved in exactly this order."""
    return SceneEntityCfg("robot", body_names=[HAND2_BODY_USD_NAMES[name] for name in CAGE_BODIES], preserve_order=True)


def _compute_cage_bounds_in_palm(
    hand_in_palm: torch.Tensor,
    margin: float,
    up_margin: float = _CAGE_UP_MARGIN,
    up_axis: int = _DEFAULT_CAGE_UP_AXIS,
) -> tuple[torch.Tensor, torch.Tensor]:
    lo = hand_in_palm.min(dim=1).values - margin
    hi = hand_in_palm.max(dim=1).values + margin
    hi[:, up_axis] = hand_in_palm[:, :, up_axis].max(dim=1).values + up_margin
    return lo, hi


def _compute_cage_aabb_escape_in_palm(
    cube_in_palm: torch.Tensor,
    hand_in_palm: torch.Tensor,
    margin: float,
    up_margin: float = _CAGE_UP_MARGIN,
    up_axis: int = _DEFAULT_CAGE_UP_AXIS,
) -> torch.Tensor:
    lo, hi = _compute_cage_bounds_in_palm(hand_in_palm, margin=margin, up_margin=up_margin, up_axis=up_axis)
    return (torch.relu(lo - cube_in_palm) + torch.relu(cube_in_palm - hi)).sum(dim=-1)


def _resolve_entity_cfg(env: ManagerBasedRLEnv, cfg: SceneEntityCfg) -> SceneEntityCfg:
    # Params coming through the manager are already resolved; cfgs built in here are not.
    if cfg.body_names is not None and isinstance(cfg.body_ids, slice):
        cfg.resolve(env.scene)
    return cfg


def compute_cage_geometry(
    env: ManagerBasedRLEnv,
    object_cfg: SceneEntityCfg,
    robot_cfg: SceneEntityCfg,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Returns (palm_pos_w, palm_quat_w, hand_in_palm (N, B, 3), cube_in_palm (N, 3))."""
    obj: RigidObject = env.scene[object_cfg.name]
    robot: Articulation = env.scene[robot_cfg.name]

    hand_ids = robot_cfg.body_ids
    palm_id = hand_ids[0] if not isinstance(hand_ids, slice) else 0
    palm_pos = robot.data.body_link_pos_w[:, palm_id]
    palm_quat = robot.data.body_link_quat_w[:, palm_id]

    body_link_pos_w = robot.data.body_link_pos_w
    hand_pos_w = body_link_pos_w[:, device_index(hand_ids, body_link_pos_w.device)]
    hand_rel = hand_pos_w - palm_pos.unsqueeze(1)
    palm_quat_b = palm_quat.unsqueeze(1).expand(-1, hand_rel.shape[1], -1)
    hand_in_palm = quat_apply_inverse(palm_quat_b, hand_rel)

    cube_rel = obj.data.root_link_pos_w - palm_pos
    cube_in_palm = quat_apply_inverse(palm_quat, cube_rel)
    return palm_pos, palm_quat, hand_in_palm, cube_in_palm


def _compute_cage_escape_dist(
    env: ManagerBasedRLEnv,
    object_cfg: SceneEntityCfg,
    robot_cfg: SceneEntityCfg,
    margin: float,
    up_axis: int,
) -> torch.Tensor:
    _, _, hand_in_palm, cube_in_palm = compute_cage_geometry(env, object_cfg, robot_cfg)
    return _compute_cage_aabb_escape_in_palm(
        cube_in_palm, hand_in_palm, margin=margin, up_margin=_CAGE_UP_MARGIN, up_axis=up_axis
    )


def update_cage_penalty_counter(
    counter: torch.Tensor,
    outside: torch.Tensor,
    decay_rate: float = 0.5,
    max_count: float = DEFAULT_MAX_COUNT,
) -> torch.Tensor:
    result = torch.where(outside, counter + 1, (counter - decay_rate).clamp(min=0))
    return result.clamp(max=max_count)


def compute_cage_escalation(
    counter: torch.Tensor,
    outside: torch.Tensor,
    max_outside_steps: int = DEFAULT_MAX_OUTSIDE_STEPS,
    drop_scale: float = 4.0,
) -> torch.Tensor:
    max_outside_steps = max(int(max_outside_steps), 1)
    return outside.float() * counter / float(max_outside_steps) * drop_scale


def read_cage_penalty_counter(env) -> torch.Tensor | None:
    return getattr(env, _CAGE_COUNTER_ATTR, None)


class CageEscapePenalty(ManagerTermBase):
    def __init__(self, cfg: RewardTermCfg, env: ManagerBasedRLEnv):
        super().__init__(cfg, env)
        if cfg.weight == 0.0:
            raise ValueError(
                "CageEscapePenalty weight must not be 0: cage_drop termination "
                "depends on the counter updated by this reward term."
            )
        params = cfg.params
        self._object_cfg: SceneEntityCfg = _resolve_entity_cfg(env, params.get("object_cfg", SceneEntityCfg("object")))
        self._robot_cfg: SceneEntityCfg = _resolve_entity_cfg(env, params.get("robot_cfg", cage_robot_cfg()))
        self._margin: float = params.get("margin", 0.01)
        self._up_axis: int = params.get("up_axis", _DEFAULT_CAGE_UP_AXIS)
        self._max_outside_steps: int = params.get("max_outside_steps", DEFAULT_MAX_OUTSIDE_STEPS)
        self._drop_scale: float = params.get("drop_scale", 4.0)
        self._counter_decay_rate: float = params.get("counter_decay_rate", 0.5)
        self._max_count: float = params.get("max_count", DEFAULT_MAX_COUNT)
        if self._max_count < self._max_outside_steps:
            raise ValueError(
                f"CageEscapePenalty max_count ({self._max_count}) must be >= "
                f"max_outside_steps ({self._max_outside_steps}), else the counter caps "
                "below the cage_drop threshold and termination can never fire."
            )
        self._penalty_counter = torch.zeros(env.num_envs, device=env.device)
        setattr(env, _CAGE_COUNTER_ATTR, self._penalty_counter)

    def reset(self, env_ids=None) -> None:
        if env_ids is None:
            env_ids = slice(None)
        fill_rows(self._penalty_counter, env_ids, 0)
        setattr(self._env, _CAGE_COUNTER_ATTR, self._penalty_counter)

    def __call__(
        self,
        env: ManagerBasedRLEnv,
        object_cfg: SceneEntityCfg | None = None,
        robot_cfg: SceneEntityCfg | None = None,
        margin: float | None = None,
        up_axis: int | None = None,
        max_outside_steps: int | None = None,
        drop_scale: float | None = None,
        counter_decay_rate: float | None = None,
        max_count: float | None = None,
    ) -> torch.Tensor:
        object_cfg = self._object_cfg if object_cfg is None else object_cfg
        robot_cfg = self._robot_cfg if robot_cfg is None else robot_cfg
        margin = self._margin if margin is None else margin
        up_axis = self._up_axis if up_axis is None else up_axis
        max_outside_steps = self._max_outside_steps if max_outside_steps is None else max_outside_steps
        drop_scale = self._drop_scale if drop_scale is None else drop_scale
        counter_decay_rate = self._counter_decay_rate if counter_decay_rate is None else counter_decay_rate
        max_count = self._max_count if max_count is None else max_count

        escape_dist = _compute_cage_escape_dist(env, object_cfg, robot_cfg, margin, up_axis)
        outside = escape_dist > 0

        self._penalty_counter = update_cage_penalty_counter(
            self._penalty_counter, outside, counter_decay_rate, max_count
        )
        setattr(env, _CAGE_COUNTER_ATTR, self._penalty_counter)

        return compute_cage_escalation(self._penalty_counter, outside, max_outside_steps, drop_scale)

    def cage_boxes_w(self) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """World-frame cage boxes for debug drawing: (center (N, 3), palm quat (N, 4), full size (N, 3), outside (N,))."""
        palm_pos, palm_quat, hand_in_palm, cube_in_palm = compute_cage_geometry(
            self._env, self._object_cfg, self._robot_cfg
        )
        lo, hi = _compute_cage_bounds_in_palm(
            hand_in_palm, margin=self._margin, up_margin=_CAGE_UP_MARGIN, up_axis=self._up_axis
        )
        escape = (torch.relu(lo - cube_in_palm) + torch.relu(cube_in_palm - hi)).sum(dim=-1)
        center_palm = 0.5 * (lo + hi)
        center_w = palm_pos + quat_apply(palm_quat, center_palm)
        return center_w, palm_quat, hi - lo, escape > 0


def cage_drop(env: ManagerBasedRLEnv, max_outside_steps: int = DEFAULT_MAX_OUTSIDE_STEPS) -> torch.Tensor:
    counter = read_cage_penalty_counter(env)
    if counter is None:
        return torch.zeros(env.num_envs, dtype=torch.bool, device=env.device)
    return counter >= max_outside_steps
