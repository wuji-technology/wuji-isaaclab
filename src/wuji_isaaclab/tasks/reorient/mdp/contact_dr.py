# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Wuji Technology Co., Ltd.

"""Hand compliant-contact DR: MuJoCo solref/solimp multipliers mapped through ``contact_table`` to PhysX materials.

Tensor material writes (``set_material_properties``, ``randomize_rigid_body_material``) on these shapes silently
turn the compliant contact into an undamped force spring, so friction lives in the bound materials only.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING

import torch
from isaaclab.assets import Articulation
from isaaclab.managers import SceneEntityCfg
from isaacsim.core.simulation_manager import SimulationManager
from pxr import Sdf, Usd, UsdPhysics

from wuji_isaaclab.assets.robots.body_material_spawner import PHYSICS_MATERIAL_BINDING
from wuji_isaaclab.assets.robots.wuji_hand2 import HAND_FRICTION
from wuji_isaaclab.assets.robots.wuji_hand2_geometry import CONTACT_GROUPS, HAND2_GEOMETRY
from wuji_isaaclab.tasks.reorient.constants import (
    CONTACT_DMIN_SCALE_MAX,
    CONTACT_DR_RANGE_EXPANSION,
    CONTACT_DR_SPACES,
    CONTACT_GRID_DAMPING_RATIO_LEVELS,
    CONTACT_GRID_FRICTION_LEVELS,
    CONTACT_GRID_STIFFNESS_LEVELS,
    CONTACT_REST_OFFSET_JITTER,
    CONTACT_TIMECONST_SCALE_MIN,
    HAND_CONTACT_MATERIAL_SCOPE,
    HAND_COVER_CONTACT_SCALE_RANGES,
    HAND_FRICTION_RANGE,
    HAND_PAD_CONTACT_SCALE_RANGES,
    PHYSX_DR_DAMPING_RATIO_RANGE,
    PHYSX_DR_FRICTION_RANGE,
    PHYSX_DR_REST_OFFSET_RANGES,
    PHYSX_DR_STIFFNESS_RANGE,
)
from wuji_isaaclab.tasks.reorient.mdp.contact_table import table_group_parameters
from wuji_isaaclab.tasks.reorient.mdp.randomization import env_asset_prim_path
from wuji_isaaclab.tasks.reorient.mdp.reset import resolve_env_ids

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedEnv

__all__ = [
    "CONTACT_GROUPS",
    "CONTACT_PROFILES",
    "CONTACT_SCALE_NAMES",
    "DEFAULT_CONTACT_PROFILE",
    "ContactMaterialGrid",
    "ContactProfile",
    "HandContactDrState",
    "apply_hand_contact_dr",
    "bind_body_materials",
    "contact_material_grid",
    "define_contact_materials",
    "describe_hand_contact_dr",
    "get_hand_contact_dr_state",
    "hand_contact_slots",
    "randomize_hand_contact_materials",
    "register_contact_profile",
    "rejitter_hand_rest_offsets",
    "sample_hand_contact_dr",
    "write_hand_rest_offsets",
]

CONTACT_SCALE_NAMES = ("timeconst", "dampratio", "width", "dmin")
_SKELETON_GROUP = CONTACT_GROUPS.index("skeleton")

_DEFAULT_ROBOT_CFG = SceneEntityCfg("robot")
_DTYPE = torch.float64
# The global generators share cfg.seed; an offset stream keeps these draws from replaying their uniforms.
_SEED_STREAM_OFFSET = 0x48434452
_STATE_ATTR = "_hand_contact_dr_state"
# 16-bit PhysX material index; materials past it only log in Kit and silently fall back to the default material.
_PHYSX_MATERIAL_LIMIT = 65535
_SCENE_MATERIALS = 2


def hand_contact_slots(device: torch.device | str) -> tuple[tuple[str, ...], torch.Tensor]:
    """Binding prim paths (relative to the asset root) of the hand's contact slots and their group indices."""
    return HAND2_GEOMETRY.slot_paths, torch.tensor(HAND2_GEOMETRY.slot_groups, dtype=torch.long, device=device)


def _reorient_scale_ranges(nominal: bool = False) -> list[list[tuple[float, float]]]:
    """(3 groups, 4 multipliers, lo/hi) of the reorient task; the skeleton keeps the base parameters."""
    ranges = [
        [HAND_COVER_CONTACT_SCALE_RANGES[name] for name in CONTACT_SCALE_NAMES],
        [HAND_PAD_CONTACT_SCALE_RANGES[name] for name in CONTACT_SCALE_NAMES],
        [(1.0, 1.0)] * len(CONTACT_SCALE_NAMES),
    ]
    if not nominal:
        # Rounded endpoints keep the ranges, and the random stream mapped onto them, stable across platforms.
        for group in ranges[:2]:
            for index, (lo, hi) in enumerate(group):
                margin = CONTACT_DR_RANGE_EXPANSION * (hi - lo)
                group[index] = (round(lo - margin, 15), round(hi + margin, 15))
            lo, hi = group[0]
            group[0] = (max(lo, CONTACT_TIMECONST_SCALE_MIN), hi)
            lo, hi = group[3]
            group[3] = (lo, min(hi, CONTACT_DMIN_SCALE_MAX))
    return ranges


@dataclass(frozen=True)
class ContactProfile:
    scale_ranges: tuple[tuple[tuple[float, float], ...], ...]
    """(len(CONTACT_GROUPS), len(CONTACT_SCALE_NAMES)) training ranges (lo, hi)."""
    nominal_scales: tuple[tuple[float, ...], ...]
    """(len(CONTACT_GROUPS), len(CONTACT_SCALE_NAMES)) multipliers play binds (reorient: the unwidened midpoints)."""
    randomized_groups: tuple[int, ...]
    """Group indices that draw multipliers and carry rest-offset jitter; the others stay at ``nominal_scales``."""
    friction_range: tuple[float, float]
    """Friction draw (and grid span) in the multiplier space."""
    friction_log_uniform: bool
    physx_friction_range: tuple[float, float]
    """Friction draw (and grid span) in the physx space."""


CONTACT_PROFILES: dict[str, ContactProfile] = {
    "reorient": ContactProfile(
        scale_ranges=tuple(tuple(group) for group in _reorient_scale_ranges(nominal=False)),
        nominal_scales=tuple(
            tuple(row) for row in torch.tensor(_reorient_scale_ranges(nominal=True), dtype=_DTYPE).mean(dim=-1).tolist()
        ),
        randomized_groups=(0, 1),
        friction_range=HAND_FRICTION_RANGE,
        friction_log_uniform=False,
        physx_friction_range=PHYSX_DR_FRICTION_RANGE,
    )
}
DEFAULT_CONTACT_PROFILE = "reorient"


def register_contact_profile(name: str, profile: ContactProfile) -> None:
    existing = CONTACT_PROFILES.get(name)
    if existing is not None and existing != profile:
        raise ValueError(f"contact profile {name!r} is already registered with different values")
    CONTACT_PROFILES[name] = profile


def _profile(name: str) -> ContactProfile:
    if name not in CONTACT_PROFILES:
        raise ValueError(f"contact_profile={name!r}; expected one of {tuple(CONTACT_PROFILES)}")
    return CONTACT_PROFILES[name]


def _group_scale_ranges(device: torch.device | str, profile: str = DEFAULT_CONTACT_PROFILE) -> torch.Tensor:
    """(3 groups, 4 multipliers, lo/hi) training ranges of ``profile``."""
    return torch.tensor(_profile(profile).scale_ranges, dtype=_DTYPE, device=device)


def _nominal_scales(device: torch.device | str, profile: str = DEFAULT_CONTACT_PROFILE) -> torch.Tensor:
    """(3 groups, 4 multipliers) the multipliers play binds."""
    return torch.tensor(_profile(profile).nominal_scales, dtype=_DTYPE, device=device)


def _log_levels(lo: float, hi: float, count: int, device: torch.device | str) -> torch.Tensor:
    return torch.logspace(math.log10(lo), math.log10(hi), count, dtype=_DTYPE, device=device)


def _nearest_log_level(values: torch.Tensor, levels: torch.Tensor) -> torch.Tensor:
    if levels.numel() == 1:
        return torch.zeros_like(values, dtype=torch.long)
    log_levels = levels.log()
    step = (log_levels[-1] - log_levels[0]) / (levels.numel() - 1)
    return ((values.log() - log_levels[0]) / step).round().long().clamp(0, levels.numel() - 1)


@dataclass(frozen=True, slots=True)
class ContactMaterialGrid:
    """Log-spaced levels (``_nearest_log_level`` assumes it); material ``(k, z, m)`` is ``(k * n_z + z) * n_m + m``."""

    stiffness: torch.Tensor
    damping_ratio: torch.Tensor
    friction: torch.Tensor

    @property
    def size(self) -> int:
        return self.stiffness.numel() * self.damping_ratio.numel() * self.friction.numel()

    def index(self, stiffness: torch.Tensor, damping_ratio: torch.Tensor, friction: torch.Tensor) -> torch.Tensor:
        return (stiffness * self.damping_ratio.numel() + damping_ratio) * self.friction.numel() + friction

    def levels(self) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        k, z, m = torch.meshgrid(self.stiffness, self.damping_ratio, self.friction, indexing="ij")
        return k.reshape(-1), z.reshape(-1), m.reshape(-1)

    def paths(self, scope: str) -> list[str]:
        widths = [len(str(levels.numel() - 1)) for levels in (self.stiffness, self.damping_ratio, self.friction)]
        return [
            f"{scope}/grid_k{k:0{widths[0]}d}_z{z:0{widths[1]}d}_m{m:0{widths[2]}d}"
            for k in range(self.stiffness.numel())
            for z in range(self.damping_ratio.numel())
            for m in range(self.friction.numel())
        ]


def _check_choice(name: str, value: str, choices: Sequence[str]) -> None:
    if value not in choices:
        raise ValueError(f"{name}={value!r}; expected one of {choices}")


def contact_material_grid(
    device: torch.device | str, dr_space: str = CONTACT_DR_SPACES[0], profile: str = DEFAULT_CONTACT_PROFILE
) -> ContactMaterialGrid:
    _check_choice("dr_space", dr_space, CONTACT_DR_SPACES)
    spec = _profile(profile)
    if dr_space == "physx":
        return ContactMaterialGrid(
            stiffness=_log_levels(*PHYSX_DR_STIFFNESS_RANGE, CONTACT_GRID_STIFFNESS_LEVELS, device),
            damping_ratio=_log_levels(*PHYSX_DR_DAMPING_RATIO_RANGE, CONTACT_GRID_DAMPING_RATIO_LEVELS, device),
            friction=_log_levels(*spec.physx_friction_range, CONTACT_GRID_FRICTION_LEVELS, device),
        )
    ranges = _group_scale_ranges(device, profile)
    nominal = _nominal_scales(device, profile)
    randomized = list(spec.randomized_groups)
    lattices = []
    for group in range(len(CONTACT_GROUPS)):
        if group in randomized:
            levels = [torch.stack((lo, 0.5 * (lo + hi), hi)) for lo, hi in ranges[group]]
            lattices.append(torch.cartesian_prod(*levels))
        else:
            lattices.append(nominal[group].reshape(1, -1))
    mu_lo, mu_hi = spec.friction_range
    lattice_groups = torch.cat(
        [torch.full((len(lattice),), group, dtype=torch.long, device=device) for group, lattice in enumerate(lattices)]
    )
    stiffness, damping, _ = table_group_parameters(CONTACT_GROUPS, lattice_groups, torch.cat(lattices))
    zeta = damping / (2.0 * stiffness.sqrt())
    return ContactMaterialGrid(
        stiffness=_log_levels(stiffness.min().item(), stiffness.max().item(), CONTACT_GRID_STIFFNESS_LEVELS, device),
        damping_ratio=_log_levels(zeta.min().item(), zeta.max().item(), CONTACT_GRID_DAMPING_RATIO_LEVELS, device),
        friction=_log_levels(mu_lo, mu_hi, CONTACT_GRID_FRICTION_LEVELS, device),
    )


@dataclass(slots=True)
class HandContactDrState:
    """Per-(environment, slot) contact draw; a slot is one material binding, tensors are (num_envs, num_slots)."""

    nominal: bool
    body_names: tuple[str, ...]
    """Slot binding prim paths relative to the asset root (``HandGeometry.slot_paths``), not body names."""
    body_groups: torch.Tensor
    scales: torch.Tensor
    """(num_envs, num_slots, 4) multipliers ordered as ``CONTACT_SCALE_NAMES``."""
    friction: torch.Tensor
    friction_snapped: torch.Tensor
    stiffness_target: torch.Tensor
    """K (s^-2) of the draw before snapping."""
    stiffness: torch.Tensor
    """K (s^-2) of the bound material."""
    damping_ratio: torch.Tensor
    rest_offset: torch.Tensor
    """r0 (m) of the draw."""
    rest_offset_jitter: torch.Tensor
    """(m) added to ``rest_offset``; the slot's shapes get rest offset ``-(rest_offset + rest_offset_jitter)``."""
    material_ids: torch.Tensor
    material_paths: tuple[str, ...]
    material_stiffness: torch.Tensor
    material_damping: torch.Tensor
    material_friction: torch.Tensor
    stiffness_clamped: int
    dr_space: str = CONTACT_DR_SPACES[0]
    jitter: bool = False
    """Whether ``rejitter_hand_rest_offsets`` redraws the cover/pad rest offset jitter on reset."""
    generator: torch.Generator | None = None
    """CPU stream the draws came from, continued by ``rejitter_hand_rest_offsets``; ``None`` in the nominal state."""
    shape_body_index: torch.Tensor | None = None
    """Slot index (into ``body_names``) of every articulation shape; set when the rest offsets are first written."""
    shape_rest_offsets: torch.Tensor | None = None
    """CPU write buffer to avoid a full PhysX readback on every reset."""
    profile: str = DEFAULT_CONTACT_PROFILE

    def written_rest_offset(self) -> torch.Tensor:
        return -(self.rest_offset + self.rest_offset_jitter)

    def material_path(self, env_id: int, body: int) -> str:
        return self.material_paths[int(self.material_ids[env_id, body])]


def _nominal_paths(scope: str) -> list[str]:
    return [f"{scope}/nominal_{group}" for group in CONTACT_GROUPS]


def _draw_rest_offset_jitter(
    num_envs: int, groups: torch.Tensor, generator: torch.Generator, profile: str = DEFAULT_CONTACT_PROFILE
) -> torch.Tensor:
    unit = torch.rand((num_envs, groups.numel()), generator=generator, dtype=_DTYPE).to(groups.device)
    randomized = torch.tensor(_profile(profile).randomized_groups, dtype=groups.dtype, device=groups.device)
    return torch.where(torch.isin(groups, randomized), CONTACT_REST_OFFSET_JITTER * (2.0 * unit - 1.0), 0.0)


def _nominal_parameters(
    device: torch.device | str, profile: str = DEFAULT_CONTACT_PROFILE
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Per-group ``(scales (3, 4), K, zeta, r0)`` at the profile's play multipliers through the calibration table."""
    nominal_scales = _nominal_scales(device, profile)
    group_index = torch.arange(len(CONTACT_GROUPS), device=device)
    nominal_k, nominal_d, nominal_r0 = table_group_parameters(CONTACT_GROUPS, group_index, nominal_scales)
    return nominal_scales, nominal_k, nominal_d / (2.0 * nominal_k.sqrt()), nominal_r0


def sample_hand_contact_dr(
    num_envs: int,
    seed: int,
    device: torch.device | str,
    nominal: bool = False,
    dr_space: str = CONTACT_DR_SPACES[0],
    contact_profile: str = DEFAULT_CONTACT_PROFILE,
) -> HandContactDrState:
    _check_choice("dr_space", dr_space, CONTACT_DR_SPACES)
    spec = _profile(contact_profile)
    body_names, groups = hand_contact_slots(device)
    group_ids = torch.arange(len(CONTACT_GROUPS), device=device)
    nominal_scales, nominal_k, nominal_zeta, nominal_r0 = _nominal_parameters(device, contact_profile)
    nominal_friction = torch.full((len(CONTACT_GROUPS),), HAND_FRICTION, dtype=_DTYPE, device=device)
    scope = HAND_CONTACT_MATERIAL_SCOPE
    shape = (num_envs, len(body_names))

    if nominal:
        friction = torch.full(shape, HAND_FRICTION, dtype=_DTYPE, device=device)
        return HandContactDrState(
            nominal=True,
            body_names=body_names,
            body_groups=groups,
            scales=nominal_scales[groups].expand(num_envs, -1, -1).clone(),
            friction=friction,
            friction_snapped=friction.clone(),
            stiffness_target=nominal_k[groups].expand(shape).clone(),
            stiffness=nominal_k[groups].expand(shape).clone(),
            damping_ratio=nominal_zeta[groups].expand(shape).clone(),
            rest_offset=nominal_r0[groups].expand(shape).clone(),
            rest_offset_jitter=torch.zeros(shape, dtype=_DTYPE, device=device),
            material_ids=group_ids[groups].expand(shape).clone(),
            material_paths=tuple(_nominal_paths(scope)),
            material_stiffness=nominal_k,
            material_damping=2.0 * nominal_zeta * nominal_k.sqrt(),
            material_friction=nominal_friction,
            stiffness_clamped=0,
            dr_space=dr_space,
            profile=contact_profile,
        )

    generator = torch.Generator(device="cpu").manual_seed(int(seed) + _SEED_STREAM_OFFSET)
    grid = contact_material_grid(device, dr_space, contact_profile)
    rows = (-1, len(body_names))
    if dr_space == "physx":
        # One (K, zeta, r0) per (environment, soft group) and one friction per (environment, slot).
        unit = torch.rand((num_envs, 3, 2), generator=generator, dtype=_DTYPE).to(device)
        unit_friction = torch.rand(shape, generator=generator, dtype=_DTYPE)
        k_lo, k_hi = PHYSX_DR_STIFFNESS_RANGE
        z_lo, z_hi = PHYSX_DR_DAMPING_RATIO_RANGE
        r0_ranges = torch.tensor(
            [PHYSX_DR_REST_OFFSET_RANGES[group] for group in CONTACT_GROUPS[:2]], dtype=_DTYPE, device=device
        )
        skeleton = slice(_SKELETON_GROUP, _SKELETON_GROUP + 1)
        group_k = torch.cat(
            (
                torch.exp(math.log(k_lo) + unit[:, 0] * (math.log(k_hi) - math.log(k_lo))),
                nominal_k[skeleton].expand(num_envs, 1),
            ),
            dim=1,
        )
        group_zeta = torch.cat((z_lo + unit[:, 1] * (z_hi - z_lo), nominal_zeta[skeleton].expand(num_envs, 1)), dim=1)
        group_r0 = torch.cat(
            (
                r0_ranges[:, 0] + unit[:, 2] * (r0_ranges[:, 1] - r0_ranges[:, 0]),
                nominal_r0[skeleton].expand(num_envs, 1),
            ),
            dim=1,
        )
        scales = nominal_scales[groups].expand(num_envs, -1, -1).clone()
        stiffness_target, damping_ratio_target, rest_offset = (
            group_k[:, groups],
            group_zeta[:, groups],
            group_r0[:, groups],
        )
        mu_lo, mu_hi = spec.physx_friction_range
        friction = mu_lo + (mu_hi - mu_lo) * unit_friction.to(device)
        friction_index = _nearest_log_level(friction, grid.friction)
        friction_snapped = grid.friction[friction_index]
        stiffness_index = _nearest_log_level(stiffness_target, grid.stiffness)
        rest_offset_jitter = torch.zeros(shape, dtype=_DTYPE, device=device)
        jitter = False
    else:
        randomized = list(spec.randomized_groups)
        unit_scales = torch.rand(
            (num_envs, len(randomized), len(CONTACT_SCALE_NAMES)), generator=generator, dtype=_DTYPE
        ).to(device)
        unit_friction = torch.rand(shape, generator=generator, dtype=_DTYPE)
        # Drawn last so a seed's multipliers, friction and r0 do not depend on the jitter draw.
        rest_offset_jitter = _draw_rest_offset_jitter(num_envs, groups, generator, contact_profile)
        jitter = True
        ranges = _group_scale_ranges(device, contact_profile)
        lo, hi = ranges[..., 0], ranges[..., 1]
        columns = []
        for group in range(len(CONTACT_GROUPS)):
            if group in randomized:
                index = randomized.index(group)
                columns.append(lo[group] + (hi[group] - lo[group]) * unit_scales[:, index])
            else:
                columns.append(nominal_scales[group].expand(num_envs, -1))
        group_scales = torch.stack(columns, dim=1)
        scales = group_scales[:, groups]
        mu_lo, mu_hi = spec.friction_range
        if spec.friction_log_uniform:
            friction = torch.exp(math.log(mu_lo) + unit_friction.to(device) * (math.log(mu_hi) - math.log(mu_lo)))
        else:
            friction = mu_lo + (mu_hi - mu_lo) * unit_friction.to(device)
        friction_index = _nearest_log_level(friction, grid.friction)
        friction_snapped = grid.friction[friction_index]
        stiffness_target, damping, rest_offset = table_group_parameters(
            CONTACT_GROUPS, groups.repeat(num_envs), scales.reshape(-1, len(CONTACT_SCALE_NAMES))
        )
        stiffness_target, rest_offset = stiffness_target.reshape(rows), rest_offset.reshape(rows)
        damping_ratio_target = (damping / (2.0 * stiffness_target.reshape(-1).sqrt())).reshape(rows)
        stiffness_index = _nearest_log_level(stiffness_target, grid.stiffness)

    stiffness = grid.stiffness[stiffness_index]
    damping_index = _nearest_log_level(damping_ratio_target, grid.damping_ratio)
    clamped = (stiffness_target < grid.stiffness[0]) | (stiffness_target > grid.stiffness[-1])

    grid_k, grid_zeta, grid_mu = grid.levels()
    return HandContactDrState(
        nominal=False,
        body_names=body_names,
        body_groups=groups,
        scales=scales,
        friction=friction,
        friction_snapped=friction_snapped,
        stiffness_target=stiffness_target,
        stiffness=stiffness,
        damping_ratio=grid.damping_ratio[damping_index],
        rest_offset=rest_offset,
        rest_offset_jitter=rest_offset_jitter,
        material_ids=grid.index(stiffness_index, damping_index, friction_index),
        material_paths=tuple(grid.paths(scope) + _nominal_paths(scope)),
        material_stiffness=torch.cat((grid_k, nominal_k)),
        material_damping=torch.cat((2.0 * grid_zeta * grid_k.sqrt(), 2.0 * nominal_zeta * nominal_k.sqrt())),
        material_friction=torch.cat((grid_mu, nominal_friction)),
        stiffness_clamped=int(clamped.sum()),
        dr_space=dr_space,
        jitter=jitter,
        generator=generator,
        profile=contact_profile,
    )


def _count_physics_materials(stage, root_path: str) -> int:
    root = stage.GetPrimAtPath(root_path)
    if not root.IsValid():
        raise ValueError(f"No prim at '{root_path}' to count physics materials under.")
    return sum(
        1
        for prim in Usd.PrimRange(root, Usd.TraverseInstanceProxies())
        if prim.IsActive() and prim.HasAPI(UsdPhysics.MaterialAPI)
    )


def define_contact_materials(
    stage,
    paths: Sequence[str],
    stiffness: Sequence[float],
    damping: Sequence[float],
    friction: Sequence[float],
    scope: str = HAND_CONTACT_MATERIAL_SCOPE,
) -> None:
    """Author the materials as raw Sdf specs: Usd prim definition inside an ``Sdf.ChangeBlock`` is not safe."""
    layer = stage.GetRootLayer()
    float_type, bool_type, token_type = Sdf.ValueTypeNames.Float, Sdf.ValueTypeNames.Bool, Sdf.ValueTypeNames.Token
    varying, uniform = Sdf.VariabilityVarying, Sdf.VariabilityUniform
    api_schemas = Sdf.TokenListOp.Create(prependedItems=["PhysicsMaterialAPI", "PhysxMaterialAPI"])
    with Sdf.ChangeBlock():
        scope_spec = Sdf.CreatePrimInLayer(layer, scope)
        scope_spec.specifier = Sdf.SpecifierDef
        scope_spec.typeName = "Scope"
        for path, k, d, mu in zip(paths, stiffness, damping, friction, strict=True):
            spec = Sdf.CreatePrimInLayer(layer, path)
            spec.specifier = Sdf.SpecifierDef
            spec.typeName = "Material"
            spec.SetInfo("apiSchemas", api_schemas)
            for name, value_type, variability, value in (
                ("physics:staticFriction", float_type, varying, float(mu)),
                ("physics:dynamicFriction", float_type, varying, float(mu)),
                ("physics:restitution", float_type, varying, 0.0),
                ("physxMaterial:compliantContactStiffness", float_type, varying, float(k)),
                ("physxMaterial:compliantContactDamping", float_type, varying, float(d)),
                ("physxMaterial:compliantContactAccelerationSpring", bool_type, varying, True),
                ("physxMaterial:frictionCombineMode", token_type, uniform, "max"),
            ):
                Sdf.AttributeSpec(spec, name, value_type, variability).default = value


def bind_body_materials(
    stage,
    asset_paths: Sequence[str],
    body_names: Sequence[str],
    material_paths: Sequence[str],
    material_ids: torch.Tensor,
) -> None:
    """Retarget the spawner's per-body physics bindings: ``material_ids`` (num_assets, num_bodies) indexes paths."""
    layer = stage.GetRootLayer()
    targets = [Sdf.Path(path) for path in material_paths]
    with Sdf.ChangeBlock():
        for asset_path, row in zip(asset_paths, material_ids.tolist(), strict=True):
            for body, material in zip(body_names, row, strict=True):
                binding = layer.GetRelationshipAtPath(f"{asset_path}/{body}.{PHYSICS_MATERIAL_BINDING}")
                if binding is None:
                    raise RuntimeError(f"No physics material binding authored on '{asset_path}/{body}'.")
                binding.targetPathList.explicitItems = [targets[material]]


def apply_hand_contact_dr(
    env: ManagerBasedEnv, state: HandContactDrState, asset_cfg: SceneEntityCfg = _DEFAULT_ROBOT_CFG
) -> None:
    """Create and bind ``state``'s materials; prestartup only (bindings must exist before PhysX parses the stage)."""
    stage = env.scene.stage
    # PhysX creates a PxMaterial for every material prim of every env, bound or not; count env 0's actual ones.
    per_env = _count_physics_materials(stage, env.scene.env_prim_paths[0])
    total = len(state.material_paths) + per_env * env.num_envs + _SCENE_MATERIALS
    print(
        f"[contact_dr] PhysX material budget: {len(state.material_paths)} hand + {per_env} x {env.num_envs} per-env"
        f" + {_SCENE_MATERIALS} scene = {total} of {_PHYSX_MATERIAL_LIMIT}"
    )
    if total > _PHYSX_MATERIAL_LIMIT:
        raise ValueError(
            f"PhysX material budget exceeded: {len(state.material_paths)} hand contact materials + {per_env} per-env"
            f" asset materials x {env.num_envs} envs + {_SCENE_MATERIALS} scene materials = {total} >"
            f" {_PHYSX_MATERIAL_LIMIT}."
        )
    define_contact_materials(
        stage,
        state.material_paths,
        state.material_stiffness.tolist(),
        state.material_damping.tolist(),
        state.material_friction.tolist(),
    )
    asset_paths = [env_asset_prim_path(env, asset_cfg, env_id) for env_id in range(env.num_envs)]
    bind_body_materials(stage, asset_paths, state.body_names, state.material_paths, state.material_ids.cpu())
    setattr(env, _STATE_ATTR, state)


def describe_hand_contact_dr(state: HandContactDrState) -> str:
    r0_mm = 1e3 * state.written_rest_offset()
    return (
        f"[contact_dr] dr_space={state.dr_space} profile={state.profile}"
        f" nominal={state.nominal} jitter={state.jitter}: {len(state.body_names)} slots,"
        f" {len(state.material_paths)} materials,"
        f" K [{state.stiffness.min():.0f}, {state.stiffness.max():.0f}]"
        f" zeta [{state.damping_ratio.min():.3f}, {state.damping_ratio.max():.3f}]"
        f" mu [{state.friction_snapped.min():.3f}, {state.friction_snapped.max():.3f}]"
        f" written r0 [{r0_mm.min():.3f}, {r0_mm.max():.3f}] mm, {state.stiffness_clamped} K targets clamped"
    )


def randomize_hand_contact_materials(
    env: ManagerBasedEnv,
    env_ids: torch.Tensor | None,
    nominal: bool = False,
    dr_space: str = CONTACT_DR_SPACES[0],
    asset_cfg: SceneEntityCfg = _DEFAULT_ROBOT_CFG,
    contact_profile: str = DEFAULT_CONTACT_PROFILE,
) -> None:
    """Prestartup event only: the material bindings must exist before PhysX parses the stage."""
    if resolve_env_ids(env, env_ids).numel() != env.num_envs:
        raise ValueError("randomize_hand_contact_materials binds every environment at once.")
    seed = env.cfg.seed if env.cfg.seed is not None else torch.initial_seed()
    state = sample_hand_contact_dr(
        env.num_envs, seed, env.device, nominal=nominal, dr_space=dr_space, contact_profile=contact_profile
    )
    print(describe_hand_contact_dr(state))
    apply_hand_contact_dr(env, state, asset_cfg)


def get_hand_contact_dr_state(env) -> HandContactDrState:
    state = getattr(env, _STATE_ATTR, None)
    if state is None:
        raise RuntimeError("The hand contact materials have not been bound; run randomize_hand_contact_materials.")
    return state


def _shape_slot_index(robot: Articulation) -> torch.Tensor:
    """Slot of every articulation shape; PhysX lays shapes out by ``link_paths``, then USD child order in a link."""
    physics_view = SimulationManager.get_physics_sim_view()
    link_slots = HAND2_GEOMETRY.link_slots()
    columns: list[int] = []
    for link_path in robot.root_physx_view.link_paths[0]:
        shape_count = physics_view.create_rigid_body_view(link_path).max_shapes
        slots = link_slots.get(link_path.rsplit("/", 1)[-1], ())
        if shape_count != len(slots):
            raise RuntimeError(f"Link '{link_path}' has {shape_count} collision shapes but {len(slots)} contact slots.")
        columns.extend(slots)
    if len(columns) != robot.root_physx_view.max_shapes or sorted(columns) != list(range(len(HAND2_GEOMETRY.slots))):
        raise RuntimeError(
            f"Shape layout mismatch: {len(columns)} shapes over {len(set(columns))} slots, view has"
            f" {robot.root_physx_view.max_shapes} shapes and the hand geometry {len(HAND2_GEOMETRY.slots)} slots."
        )
    return torch.tensor(columns, dtype=torch.long)


def _check_shape_materials(robot: Articulation, state: HandContactDrState) -> None:
    """Check the bound friction against the draw; it pins binding resolution and shape order."""
    friction = robot.root_physx_view.get_material_properties()[..., 0]
    expected = state.friction_snapped[:, state.shape_body_index].to(friction)
    mismatch = (friction - expected).abs() > 1e-5 * expected.abs().clamp_min(1e-6)
    if mismatch.any():
        env_id, shape = (index[0].item() for index in mismatch.nonzero(as_tuple=True))
        slot = state.body_names[int(state.shape_body_index[shape])]
        raise RuntimeError(
            f"Shape {shape} of env {env_id} (slot '{slot}') reads static friction {friction[env_id, shape]:.6f} but"
            f" its bound material has {expected[env_id, shape]:.6f}; {int(mismatch.sum())} shapes mismatch."
        )
    print(
        f"[contact_dr] {friction.shape[1]} shapes x {friction.shape[0]} envs read back the friction of their"
        f" {len(state.body_names)} slots"
    )


def _write_rest_offsets(
    env: ManagerBasedEnv, state: HandContactDrState, env_ids: torch.Tensor, asset_cfg: SceneEntityCfg
) -> None:
    robot: Articulation = env.scene[asset_cfg.name]
    if state.shape_body_index is None:
        state.shape_body_index = _shape_slot_index(robot)
        _check_shape_materials(robot, state)
    env_ids = env_ids.cpu()
    view = robot.root_physx_view
    if state.shape_rest_offsets is None:
        state.shape_rest_offsets = view.get_rest_offsets().clone()
    offsets = state.shape_rest_offsets
    ids = env_ids.to(state.rest_offset.device)
    written = -(state.rest_offset[ids] + state.rest_offset_jitter[ids]).cpu()
    offsets[env_ids] = written[:, state.shape_body_index].to(offsets.dtype)
    view.set_rest_offsets(offsets, env_ids.to(torch.int32))


def write_hand_rest_offsets(
    env: ManagerBasedEnv, env_ids: torch.Tensor | None, asset_cfg: SceneEntityCfg = _DEFAULT_ROBOT_CFG
) -> None:
    """Startup event (needs the PhysX view): write each slot's ``-(r0 + jitter)`` into its shapes' rest offsets."""
    state = get_hand_contact_dr_state(env)
    _write_rest_offsets(env, state, resolve_env_ids(env, env_ids), asset_cfg)


def rejitter_hand_rest_offsets(
    env: ManagerBasedEnv, env_ids: torch.Tensor | None, asset_cfg: SceneEntityCfg = _DEFAULT_ROBOT_CFG
) -> None:
    """Reset event: redraw the rest offset jitter of ``env_ids``; a no-op for states without jitter (physx, nominal)."""
    state = get_hand_contact_dr_state(env)
    if not state.jitter:
        return
    if state.generator is None:
        raise RuntimeError("The nominal contact materials carry no rest offset jitter to redraw.")
    env_ids = resolve_env_ids(env, env_ids)
    if env_ids.numel() == 0:
        return
    state.rest_offset_jitter[env_ids] = _draw_rest_offset_jitter(
        env_ids.numel(), state.body_groups, state.generator, state.profile
    )
    _write_rest_offsets(env, state, env_ids, asset_cfg)
