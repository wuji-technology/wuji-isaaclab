# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Wuji Technology Co., Ltd.

"""Merge the WUJI Hand 2 hardware / cover collision groups with the per-environment groups of ``GridCloner``.

The hand USD carries two collision groups: cover colliders collide with neither the hardware nor the other covers
of the same hand. ``GridCloner.filter_collisions`` inverts the scene's group filter and puts each environment in
one group, which would reverse the meaning of the hand's own groups. ``merge_hand_collision_groups`` gives every
environment three groups (hardware, cover, everything else) with the filters of both policies.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import TYPE_CHECKING

from pxr import Sdf, Usd, UsdPhysics

if TYPE_CHECKING:
    import torch
    from isaaclab.envs import ManagerBasedEnv
    from isaaclab.managers import SceneEntityCfg

COLLISION_ROOT_PATH = "/World/collisions"
HAND_GROUP_NAMES = ("hardware", "cover")
_FILTERED_GROUPS = "physics:filteredGroups"
_INCLUDES = "collection:colliders:includes"
_EXCLUDES = "collection:colliders:excludes"


def _set_targets(layer: Sdf.Layer, prim_path: str, rel_name: str, targets: Sequence[str]) -> None:
    prim = Sdf.CreatePrimInLayer(layer, prim_path)
    rel = prim.relationships.get(rel_name) or Sdf.RelationshipSpec(prim, rel_name, False)
    rel.targetPathList.explicitItems = [Sdf.Path(target) for target in targets]


def _check_hand_groups(stage: Usd.Stage, hand_path: str) -> None:
    """Every collider of the hand must belong to exactly one of its two groups."""
    members: dict[str, set[Sdf.Path]] = {}
    for name in HAND_GROUP_NAMES:
        prim = stage.GetPrimAtPath(f"{hand_path}/collision_groups/{name}")
        if not prim.IsA(UsdPhysics.CollisionGroup):
            raise ValueError(
                f"{hand_path} has no collision group {name!r}; expected wuji-hand2-2-description >= 2026.12.7"
            )
        members[name] = set(prim.GetRelationship(_INCLUDES).GetTargets())
    hardware, cover = (members[name] for name in HAND_GROUP_NAMES)
    if hardware & cover:
        raise ValueError(f"{hand_path}: bodies in both collision groups: {sorted(map(str, hardware & cover))}")
    hand = stage.GetPrimAtPath(hand_path)
    for prim in Usd.PrimRange(hand, Usd.TraverseInstanceProxies()):
        if prim.HasAPI(UsdPhysics.CollisionAPI):
            owners = [body for body in hardware | cover if prim.GetPath().HasPrefix(body)]
            if len(owners) != 1:
                raise ValueError(f"collider {prim.GetPath()} belongs to {len(owners)} hand collision groups")


def merge_hand_collision_groups(
    stage: Usd.Stage,
    env_paths: Sequence[str],
    hand_paths: Sequence[str],
    collision_root_path: str = COLLISION_ROOT_PATH,
) -> None:
    """Rewrite the group filters so that ``hand_paths[i]`` keeps its hardware / cover policy inside ``env_paths[i]``.

    Must run after ``GridCloner.filter_collisions`` and before PhysX parses the stage. With the inverted filter a
    group lists the groups it collides with.
    """
    if len(env_paths) != len(hand_paths):
        raise ValueError(f"{len(env_paths)} environments but {len(hand_paths)} hands")
    for env_path, hand_path in zip(env_paths, hand_paths, strict=True):
        if not hand_path.startswith(env_path + "/"):
            raise ValueError(f"hand {hand_path} is not inside its environment {env_path}")
    _check_hand_groups(stage, hand_paths[0])

    global_group = f"{collision_root_path}/global_group"
    shared = [global_group] if stage.GetPrimAtPath(global_group) else []
    layer = stage.GetRootLayer()
    hand_groups: list[str] = []
    with Sdf.ChangeBlock():
        for index, hand_path in enumerate(hand_paths):
            env_group = f"{collision_root_path}/group{index}"
            hardware, cover = (f"{hand_path}/collision_groups/{name}" for name in HAND_GROUP_NAMES)
            _set_targets(layer, env_group, _FILTERED_GROUPS, [env_group, hardware, cover, *shared])
            _set_targets(layer, env_group, _EXCLUDES, [hand_path])
            _set_targets(layer, hardware, _FILTERED_GROUPS, [env_group, hardware, *shared])
            _set_targets(layer, cover, _FILTERED_GROUPS, [env_group, *shared])
            hand_groups += (hardware, cover)
        if shared:
            env_groups = [f"{collision_root_path}/group{index}" for index in range(len(env_paths))]
            _set_targets(layer, global_group, _FILTERED_GROUPS, [*env_groups, global_group, *hand_groups])

    for index in sorted({0, len(env_paths) - 1}):
        env_group = stage.GetPrimAtPath(f"{collision_root_path}/group{index}")
        if not env_group.IsA(UsdPhysics.CollisionGroup):
            raise ValueError(f"missing GridCloner collision group {env_group.GetPath()}")
        if env_group.GetRelationship(_INCLUDES).GetTargets() != [Sdf.Path(env_paths[index])]:
            raise ValueError(f"{env_group.GetPath()} does not hold exactly {env_paths[index]}")
        cover = stage.GetPrimAtPath(f"{hand_paths[index]}/collision_groups/cover")
        if len(cover.GetRelationship(_FILTERED_GROUPS).GetTargets()) != 1 + len(shared):
            raise ValueError(f"the filter override of {cover.GetPath()} did not take effect")


def configure_hand_collision_groups(
    env: ManagerBasedEnv, env_ids: torch.Tensor | None, asset_cfg: SceneEntityCfg
) -> None:
    """Prestartup event: apply ``merge_hand_collision_groups`` to every environment's hand."""
    if env.sim.is_playing():
        raise RuntimeError("configure_hand_collision_groups edits USD and must run before the simulation plays.")
    stage = env.scene.stage
    scene_prim = stage.GetPrimAtPath(env.scene.physics_scene_path)
    # Without GridCloner's inverted filter the hand's own groups already mean what the asset intends.
    if scene_prim.GetAttribute("physxScene:invertCollisionGroupFilter").Get() is not True:
        return
    env_paths = list(env.scene.env_prim_paths)
    prim_path_expr: str = env.scene[asset_cfg.name].cfg.prim_path
    hand_paths = [prim_path_expr.replace(env.scene.env_regex_ns, env_path) for env_path in env_paths]
    merge_hand_collision_groups(stage, env_paths, hand_paths)
