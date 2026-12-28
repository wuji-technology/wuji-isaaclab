# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Wuji Technology Co., Ltd.

from __future__ import annotations

import math
from typing import TYPE_CHECKING

import torch
from isaaclab.assets import Articulation, RigidObject
from isaaclab.envs.mdp.events import (
    randomize_actuator_gains,
    randomize_joint_parameters,
    randomize_rigid_body_mass,
)
from isaaclab.managers import EventTermCfg, ManagerTermBase, SceneEntityCfg
from isaaclab.utils.math import (
    combine_frame_transforms,
    quat_apply,
    quat_apply_inverse,
    quat_from_angle_axis,
    quat_mul,
    quat_unique,
    sample_uniform,
)
from pxr import Gf, Sdf, Usd, UsdGeom, UsdPhysics

from wuji_isaaclab.assets.objects.jig_cfg import JIG_COLLIDER_NAMES
from wuji_isaaclab.assets.robots.hand_collision_groups import configure_hand_collision_groups
from wuji_isaaclab.tasks.pen_spin.constants import (
    PEN_DIAMETER_DR_RANGE_M,
    PEN_END_BLOCK_SIZE_M,
    PEN_LENGTH_DR_RANGE_M,
    PEN_SHAFT_AXIS,
    finger_joint_usd_names,
    hand_link_usd_names,
)
from wuji_isaaclab.tasks.reorient.mdp.contact_dr import (
    CONTACT_GROUPS,
    ContactProfile,
    randomize_hand_contact_materials,
    register_contact_profile,
    rejitter_hand_rest_offsets,
    write_hand_rest_offsets,
)
from wuji_isaaclab.tasks.reorient.mdp.randomization import env_asset_prim_path, randomize_link_inertia
from wuji_isaaclab.tasks.reorient.mdp.reset import resolve_env_ids

from .curriculums import get_curriculum_value
from .runtime_state import get_pen_spin_runtime_state

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedRLEnv

_OBJECT = SceneEntityCfg("object")
_ROBOT = SceneEntityCfg("robot")


def reset_to_reference_state(
    env: ManagerBasedRLEnv,
    env_ids: torch.Tensor,
    command_name: str = "motion",
    object_reset_axial_slide_range: tuple[float, float] = (0.0, 0.0),
    object_reset_roll_range: tuple[float, float] = (0.0, 0.0),
    curriculum_term: str | None = None,
) -> None:
    """Runs before the command's reset (hence ``prepare_reset``); noise is shaft slide/roll only, clear of fingers."""
    motion = env.command_manager.get_term(command_name)
    motion.prepare_reset(env_ids)
    if curriculum_term is not None:
        scale = float(get_curriculum_value(env, curriculum_term, 0.0))
        object_reset_axial_slide_range = tuple(float(v) * scale for v in object_reset_axial_slide_range)
        object_reset_roll_range = tuple(float(v) * scale for v in object_reset_roll_range)
    apply_reference_state(
        env,
        env_ids,
        motion,
        object_axial_slide_range=object_reset_axial_slide_range,
        object_roll_range=object_reset_roll_range,
    )


def apply_reference_state(
    env: ManagerBasedRLEnv,
    env_ids: torch.Tensor,
    motion,
    *,
    object_axial_slide_range: tuple[float, float] = (0.0, 0.0),
    object_roll_range: tuple[float, float] = (0.0, 0.0),
) -> None:
    robot: Articulation = env.scene["robot"]
    obj: RigidObject = env.scene["object"]
    joint_ids = _reference_joint_ids(env, robot)

    # Targets are left alone: the action term writes them before the next physics step.
    robot.write_joint_state_to_sim(
        motion.joint_pos[env_ids], motion.joint_vel[env_ids], joint_ids=joint_ids, env_ids=env_ids
    )

    wrist_pose = motion.wrist_pose_w[env_ids]
    pose = motion.object_pose[env_ids]
    pos, quat = combine_frame_transforms(wrist_pose[:, :3], wrist_pose[:, 3:], pose[:, :3], pose[:, 3:])
    n = len(env_ids)
    shaft_axis = torch.zeros_like(pos)
    shaft_axis[:, PEN_SHAFT_AXIS] = 1.0
    slide = torch.empty((n, 1), device=pos.device, dtype=pos.dtype).uniform_(*object_axial_slide_range)
    roll = torch.empty(n, device=pos.device, dtype=pos.dtype).uniform_(*object_roll_range)
    pos = pos + quat_apply(quat, shaft_axis * slide)
    quat = quat_unique(quat_mul(quat, quat_from_angle_axis(roll, shaft_axis)))

    root_state = torch.cat((pos, quat, motion.object_linvel_w[env_ids], motion.object_angvel_w[env_ids]), dim=-1)
    obj.write_root_state_to_sim(root_state, env_ids=env_ids)


def _reference_joint_ids(env: ManagerBasedRLEnv, robot: Articulation) -> torch.Tensor:
    cached = getattr(env, "_pen_spin_reference_joint_ids", None)
    if cached is not None:
        return cached
    names = finger_joint_usd_names()
    ids, found = robot.find_joints(list(names), preserve_order=True)
    if tuple(found) != tuple(names):
        raise ValueError(f"robot joints do not match the clip joint order: expected {names}, found {tuple(found)}")
    ids = torch.tensor(ids, device=env.device, dtype=torch.long)
    env._pen_spin_reference_joint_ids = ids
    return ids


_PEN_END_BLOCK_LENGTH = PEN_END_BLOCK_SIZE_M[2]


def _pen_geometry(length: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    shaft_length = length - 2.0 * _PEN_END_BLOCK_LENGTH
    end_center = length / 2.0 - _PEN_END_BLOCK_LENGTH / 2.0
    return shaft_length, end_center


def randomize_pen_dimensions(
    env: ManagerBasedRLEnv,
    env_ids: torch.Tensor | None,
    diameter_range_m: tuple[float, float] = PEN_DIAMETER_DR_RANGE_M,
    total_length_range_m: tuple[float, float] = PEN_LENGTH_DR_RANGE_M,
    asset_cfg: SceneEntityCfg = _OBJECT,
) -> None:
    """Edits each env's USD before PhysX parses it: colliders cannot be resized later. Needs replicate_physics=False."""
    for name, bounds, minimum in (("diameter", diameter_range_m, 0.0), ("total length", total_length_range_m, 0.072)):
        if len(bounds) != 2 or not all(math.isfinite(v) for v in bounds) or not minimum < bounds[0] <= bounds[1]:
            raise ValueError(f"invalid {name} range: {bounds}")
    if env.sim.is_playing():
        raise RuntimeError("randomize_pen_dimensions edits USD and must run before the simulation plays (prestartup).")
    env_ids = resolve_env_ids(env, env_ids)
    if env_ids.numel() == 0:
        return
    n = env_ids.numel()
    radius = sample_uniform(*diameter_range_m, (n,), device="cpu") / 2.0
    length = sample_uniform(*total_length_range_m, (n,), device="cpu")
    shaft_length, end_center = _pen_geometry(length)

    stage = env.scene.stage
    layer = stage.GetRootLayer()
    paths = [env_asset_prim_path(env, asset_cfg, env_id) for env_id in env_ids.tolist()]
    with Sdf.ChangeBlock():
        for path, r, h, c in zip(paths, radius.tolist(), shaft_length.tolist(), end_center.tolist(), strict=True):
            shaft = Sdf.CreatePrimInLayer(layer, f"{path}/shaft")
            for attr_name, value in (("radius", r), ("height", h)):
                spec = shaft.GetAttributeAtPath(f"{path}/shaft.{attr_name}")
                if spec is None:
                    spec = Sdf.AttributeSpec(shaft, attr_name, Sdf.ValueTypeNames.Double)
                spec.default = value
            # Each end block and the visual tag faces that cover it.
            for block, sign in (("A_bottom", -1.0), ("A_top", 1.0), ("A_bottom_tags", -1.0), ("A_top_tags", 1.0)):
                prim = Sdf.CreatePrimInLayer(layer, f"{path}/{block}")
                spec = prim.GetAttributeAtPath(f"{path}/{block}.xformOp:translate")
                if spec is None:
                    spec = Sdf.AttributeSpec(prim, "xformOp:translate", Sdf.ValueTypeNames.Double3)
                offset = [0.0, 0.0, 0.0]
                offset[PEN_SHAFT_AXIS] = sign * c
                spec.default = Gf.Vec3d(*offset)
    # Read back the first and last env so a silently ignored USD opinion fails loudly.
    for k in sorted({0, n - 1}):
        prim = stage.GetPrimAtPath(f"{paths[k]}/shaft")
        got = (prim.GetAttribute("radius").Get(), prim.GetAttribute("height").Get())
        if abs(got[0] - radius[k].item()) > 1e-9 or abs(got[1] - shaft_length[k].item()) > 1e-9:
            raise RuntimeError(f"pen size override did not compose on {prim.GetPath()}: got {got}")
    state = get_pen_spin_runtime_state(env)
    state.pen_length_m[env_ids] = length.to(env.device)
    state.pen_radius_m[env_ids] = radius.to(env.device)
    print(
        f"[pen_dr] {n} envs: diameter [{2e3 * radius.min():.2f}, {2e3 * radius.max():.2f}] mm, length"
        f" [{1e3 * length.min():.1f}, {1e3 * length.max():.1f}] mm"
    )


def pen_inertia_for(mass: torch.Tensor, radius: torch.Tensor, length: torch.Tensor) -> torch.Tensor:
    """(N, 3) principal inertia (axial, transverse, transverse) at uniform density over shaft and end blocks."""
    shaft_length, end_center = _pen_geometry(length)
    a, b, c = PEN_END_BLOCK_SIZE_M
    shaft_volume = math.pi * radius.square() * shaft_length
    box_volume = a * b * c
    density = mass / (shaft_volume + 2.0 * box_volume)
    shaft_mass, box_mass = density * shaft_volume, density * box_volume
    axial = shaft_mass * radius.square() / 2.0 + 2.0 * box_mass * (a * a + b * b) / 12.0
    transverse = shaft_mass * (3.0 * radius.square() + shaft_length.square()) / 12.0
    transverse = transverse + 2.0 * box_mass * ((a * a + c * c) / 12.0 + end_center.square())
    return torch.stack((axial, transverse, transverse), dim=-1)


def randomize_pen_com(
    env: ManagerBasedRLEnv,
    env_ids: torch.Tensor | None,
    axial_range_m: tuple[float, float],
    radial_range_m: tuple[float, float],
    asset_cfg: SceneEntityCfg = _OBJECT,
) -> None:
    """Isaac Lab's COM event indexes an articulation's (N, bodies, 7) layout; a RigidObject view is (N, 7)."""
    env_ids = resolve_env_ids(env, env_ids)
    if env_ids.numel() == 0:
        return
    obj: RigidObject = env.scene[asset_cfg.name]
    view = obj.root_physx_view
    cpu_ids = env_ids.cpu()
    offsets = sample_uniform(*radial_range_m, (env_ids.numel(), 3), device="cpu")
    offsets[:, PEN_SHAFT_AXIS] = sample_uniform(*axial_range_m, (env_ids.numel(),), device="cpu")
    coms = view.get_coms().clone()
    coms[cpu_ids, :3] += offsets.to(coms.dtype)
    view.set_coms(coms, cpu_ids)


def recompute_pen_inertia(env: ManagerBasedRLEnv, env_ids: torch.Tensor | None, asset_cfg: SceneEntityCfg = _OBJECT):
    """Must run after the mass DR; the usda's explicit inertia is not recomputed by PhysX after the size edit."""
    env_ids = resolve_env_ids(env, env_ids)
    if env_ids.numel() == 0:
        return
    obj: RigidObject = env.scene[asset_cfg.name]
    state = get_pen_spin_runtime_state(env)
    view = obj.root_physx_view
    cpu_ids = env_ids.cpu()
    mass = view.get_masses()[cpu_ids, 0].to(torch.float64)
    principal = pen_inertia_for(
        mass, state.pen_radius_m[env_ids].cpu().to(torch.float64), state.pen_length_m[env_ids].cpu().to(torch.float64)
    )
    inertias = view.get_inertias().clone()
    inertias[cpu_ids] = torch.diag_embed(principal).reshape(-1, 9).to(inertias.dtype)  # RigidObject view: (N, 9)
    view.set_inertias(inertias, cpu_ids)


def randomize_joint_coulomb_friction(
    env: ManagerBasedRLEnv, env_ids: torch.Tensor | None, asset_cfg: SceneEntityCfg, scale_range: tuple[float, float]
) -> None:
    """Sets static and dynamic friction to one scaled value; ``randomize_joint_parameters`` draws them separately."""
    env_ids = resolve_env_ids(env, env_ids)
    robot: Articulation = env.scene[asset_cfg.name]
    joint_ids = asset_cfg.joint_ids
    nominal = robot.data.default_joint_friction_coeff[env_ids][:, joint_ids]
    scale = sample_uniform(*scale_range, nominal.shape, device=env.device)
    value = nominal * scale
    robot.write_joint_friction_coefficient_to_sim(value, value, joint_ids=joint_ids, env_ids=env_ids)


_EFFORT_NOMINAL_ATTR = "_pen_spin_nominal_effort_limits"


def randomize_effort_limits(
    env: ManagerBasedRLEnv, env_ids: torch.Tensor | None, asset_cfg: SceneEntityCfg, scale_range: tuple[float, float]
) -> None:
    env_ids = resolve_env_ids(env, env_ids)
    robot: Articulation = env.scene[asset_cfg.name]
    joint_ids = asset_cfg.joint_ids
    nominal = getattr(env, _EFFORT_NOMINAL_ATTR, None)
    if nominal is None:
        nominal = robot.data.joint_effort_limits.clone()
        setattr(env, _EFFORT_NOMINAL_ATTR, nominal)
    base = nominal[env_ids][:, joint_ids]
    scale = sample_uniform(*scale_range, base.shape, device=env.device)
    robot.write_joint_effort_limit_to_sim(base * scale, joint_ids=joint_ids, env_ids=env_ids)


def _gravity_magnitude(env: ManagerBasedRLEnv) -> float:
    return float(torch.tensor(env.sim.cfg.gravity, dtype=torch.float64).norm())


def _random_unit(count: int, device) -> torch.Tensor:
    v = torch.randn((count, 3), device=device)
    return v / v.norm(dim=-1, keepdim=True).clamp_min(1e-6)


class apply_object_disturbance_wrench(ManagerTermBase):
    def __init__(self, cfg: EventTermCfg, env: ManagerBasedRLEnv):
        super().__init__(cfg, env)
        asset_cfg: SceneEntityCfg = cfg.params.get("asset_cfg", _OBJECT)
        self._asset: RigidObject = env.scene[asset_cfg.name]
        n, device = env.num_envs, env.device
        self._force = torch.zeros((n, 1, 3), device=device)
        self._torque = torch.zeros((n, 1, 3), device=device)
        self._phase_active = torch.zeros(n, dtype=torch.bool, device=device)
        self._phase_time_left = torch.zeros(n, device=device)
        self._decay_rate = torch.ones(n, device=device)
        self._gravity = _gravity_magnitude(env)

    def reset(self, env_ids=None):
        ids = slice(None) if env_ids is None else env_ids
        self._force[ids] = 0.0
        self._torque[ids] = 0.0
        self._phase_active[ids] = False
        self._phase_time_left[ids] = 0.0
        self._decay_rate[ids] = 1.0

    def __call__(
        self,
        env: ManagerBasedRLEnv,
        env_ids,
        *,
        grav_mult_range: tuple[float, float],
        angular_accel: float,
        active_s_range: tuple[float, float],
        silence_s_range: tuple[float, float],
        decay_to_frac: float,
        warmup_time_s: float,
        curriculum_term: str,
        asset_cfg: SceneEntityCfg = _OBJECT,
    ) -> None:
        del env_ids  # step mode acts on every env
        device = env.device
        step_dt = float(env.step_dt)
        scale = float(get_curriculum_value(env, curriculum_term, 0.0))
        episode_time = env.episode_length_buf.float() * step_dt
        disturb = episode_time >= float(warmup_time_s)
        self._phase_time_left[disturb] -= step_dt
        expired = disturb & (self._phase_time_left <= 0.0)
        was_active = self._phase_active.clone()

        continuing = was_active & disturb
        if continuing.any():
            rate = self._decay_rate[continuing].view(-1, 1, 1)
            self._force[continuing] *= rate
            self._torque[continuing] *= rate

        to_active = expired & ~was_active
        if to_active.any():
            ids = to_active.nonzero(as_tuple=False).squeeze(-1)
            k = ids.numel()
            lo, hi = float(grav_mult_range[0]), float(grav_mult_range[1])
            mult = sample_uniform(lo, hi, (k, 1), device=device)
            mass = self._asset.root_physx_view.get_masses()[ids.cpu(), 0].to(device).unsqueeze(-1)
            self._force[ids, 0] = _random_unit(k, device) * (mult * self._gravity * scale * mass)
            # Inertia is in the body frame: rotate the target angular acceleration in and the torque back out.
            inertia = self._asset.root_physx_view.get_inertias()[ids.cpu()].to(device).reshape(k, 3, 3)
            quat = self._asset.data.body_link_quat_w[ids, 0]
            target_w = _random_unit(k, device) * ((mult / max(hi, 1e-6)) * float(angular_accel) * scale)
            torque_b = torch.bmm(inertia, quat_apply_inverse(quat, target_w).unsqueeze(-1)).squeeze(-1)
            self._torque[ids, 0] = quat_apply(quat, torque_b)
            self._phase_active[ids] = True
            duration = sample_uniform(float(active_s_range[0]), float(active_s_range[1]), (k,), device=device)
            self._phase_time_left[ids] = duration
            self._decay_rate[ids] = float(decay_to_frac) ** (step_dt / duration.clamp_min(step_dt))

        to_silence = expired & was_active
        if to_silence.any():
            ids = to_silence.nonzero(as_tuple=False).squeeze(-1)
            self._force[ids] = 0.0
            self._torque[ids] = 0.0
            self._phase_active[ids] = False
            self._phase_time_left[ids] = sample_uniform(
                float(silence_s_range[0]), float(silence_s_range[1]), (ids.numel(),), device=device
            )

        force, torque = self._force.clone(), self._torque.clone()
        force[~disturb] = 0.0
        torque[~disturb] = 0.0
        self._asset.permanent_wrench_composer.set_forces_and_torques(forces=force, torques=torque, is_global=True)


def _link_bounding_radius(stage, prim_path: str) -> float | None:
    prim = stage.GetPrimAtPath(prim_path)
    if not prim.IsValid():
        return None
    cache = UsdGeom.BBoxCache(Usd.TimeCode.Default(), [UsdGeom.Tokens.default_, UsdGeom.Tokens.guide], True)
    box = cache.ComputeLocalBound(prim).ComputeAlignedRange()
    if box.IsEmpty():
        return None
    size = box.GetSize()
    return 0.5 * math.sqrt(size[0] ** 2 + size[1] ** 2 + size[2] ** 2)


class apply_link_random_force(ManagerTermBase):
    """Each (env, link) cell has its own duty cycle, phase-randomized on reset so the tips do not fire together."""

    _FALLBACK_RADIUS = 0.02

    def __init__(self, cfg: EventTermCfg, env: ManagerBasedRLEnv):
        super().__init__(cfg, env)
        asset_cfg: SceneEntityCfg = cfg.params["asset_cfg"]
        self._asset: Articulation = env.scene[asset_cfg.name]
        self._body_ids = torch.as_tensor(asset_cfg.body_ids, dtype=torch.long, device=env.device)
        names = list(asset_cfg.body_names)
        self._num_envs, self._device = env.num_envs, env.device
        self._force_scale = self._by_body(cfg.params.get("force_scale"), names, "force_scale")
        radius_scale = self._by_body(cfg.params.get("offset_radius_scale"), names, "offset_radius_scale")
        root = env_asset_prim_path(env, asset_cfg, 0)
        radii = []
        for name in names:
            r = _link_bounding_radius(env.scene.stage, f"{root}/{name}")
            radii.append(self._FALLBACK_RADIUS if r is None else r)
        self._link_radius = torch.tensor(radii, device=env.device) * radius_scale
        self._cooldown_s = tuple(float(v) for v in cfg.params["cooldown_s"])
        self._mass: torch.Tensor | None = None  # read lazily: masses are final only after the startup mass DR
        shape = (self._num_envs, len(names))
        self._active = torch.zeros(shape, dtype=torch.bool, device=env.device)
        self._time_remaining = torch.zeros(shape, device=env.device)
        self._interval_time_left = torch.rand(shape, device=env.device) * self._cooldown_s[1]
        self._force = torch.zeros((*shape, 3), device=env.device)
        self._torque = torch.zeros((*shape, 3), device=env.device)
        self._gravity = _gravity_magnitude(env)
        print(f"[fingertip_bumps] links {names}, bounding radii {[f'{r:.4f}' for r in radii]} m")

    def _by_body(self, scales, names: list[str], label: str) -> torch.Tensor:
        scales = {} if scales is None else dict(scales)
        unknown = set(scales) - set(names)
        if unknown:
            raise ValueError(f"{label} names bodies the term does not select: {sorted(unknown)}")
        values = [float(scales.get(name, 1.0)) for name in names]
        if any(not math.isfinite(v) or v < 0.0 for v in values):
            raise ValueError(f"{label} must contain finite non-negative coefficients")
        return torch.tensor(values, device=self._device)

    def reset(self, env_ids=None):
        ids = slice(None) if env_ids is None else env_ids
        for buf in (self._active, self._time_remaining, self._force, self._torque):
            buf[ids] = 0
        phase = self._interval_time_left[ids]
        self._interval_time_left[ids] = torch.rand_like(phase) * self._cooldown_s[1]

    def __call__(
        self,
        env: ManagerBasedRLEnv,
        env_ids,
        *,
        grav_mult_range: tuple[float, float],
        duration_s: tuple[float, float],
        cooldown_s: tuple[float, float],
        asset_cfg: SceneEntityCfg,
        force_scale: dict[str, float] | None = None,
        offset_radius_scale: dict[str, float] | None = None,
        curriculum_term: str | None = None,
    ) -> None:
        del env_ids, asset_cfg, force_scale, offset_radius_scale  # bound at construction; step mode acts on all envs
        dt, device = float(env.step_dt), self._device
        if self._mass is None:
            self._mass = self._asset.root_physx_view.get_masses()[:, self._body_ids.cpu()].to(device)
        active, remaining, interval = self._active, self._time_remaining, self._interval_time_left

        remaining[active] -= dt
        expired = active & (remaining <= 0)
        if expired.any():
            self._force[expired] = 0.0
            self._torque[expired] = 0.0
            active[expired] = False
            remaining[expired] = 0.0
            interval[expired] = sample_uniform(*cooldown_s, (int(expired.sum()),), device=device)

        interval[~active] -= dt
        fire = (~active) & (interval <= 0)
        if fire.any():
            k = int(fire.sum())
            mult = sample_uniform(*grav_mult_range, (k, 1), device=device)
            if curriculum_term is not None:
                mult = mult * float(get_curriculum_value(env, curriculum_term, 0.0))
            mass = self._mass[fire].unsqueeze(-1)
            scale = self._force_scale.expand(self._num_envs, -1)[fire].unsqueeze(-1)
            forces = _random_unit(k, device) * (mult * self._gravity * mass * scale)
            # Cube root of the radius draw makes the point uniform over the ball's volume.
            offset = _random_unit(k, device) * torch.rand((k, 1), device=device).pow(1.0 / 3.0)
            radius = self._link_radius.expand(self._num_envs, -1)[fire].unsqueeze(-1)
            quat = self._asset.data.body_link_quat_w[:, self._body_ids][fire]
            offset_w = quat_apply(quat, offset * radius)
            self._force[fire] = forces
            self._torque[fire] = torch.cross(offset_w, forces, dim=-1)
            remaining[fire] = sample_uniform(*duration_s, (k,), device=device)
            active[fire] = True
            interval[fire] = sample_uniform(*cooldown_s, (k,), device=device)

        self._asset.permanent_wrench_composer.set_forces_and_torques(
            forces=self._force, torques=self._torque, body_ids=self._body_ids, is_global=True
        )


def randomize_encoder_bias(
    env: ManagerBasedRLEnv, env_ids: torch.Tensor | None, bias_range: tuple[float, float]
) -> None:
    env_ids = resolve_env_ids(env, env_ids)
    state = get_pen_spin_runtime_state(env)
    state.encoder_bias[env_ids] = torch.empty_like(state.encoder_bias[env_ids]).uniform_(*bias_range)


PEN_SPIN_CONTACT_PROFILE = "pen_spin"
PEN_SPIN_CONTACT_DR_SPACE = "physx"
_PEN_SPIN_CONTACT_SCALE_RANGES = ((1.0, 2.0), (0.8, 1.2), (1.0, 2.0), (0.5, 1.0))
PEN_SPIN_CONTACT_FRICTION_RANGE = (0.35, 1.4)

register_contact_profile(
    PEN_SPIN_CONTACT_PROFILE,
    ContactProfile(
        scale_ranges=tuple(_PEN_SPIN_CONTACT_SCALE_RANGES for _ in CONTACT_GROUPS),
        nominal_scales=tuple((1.0,) * len(_PEN_SPIN_CONTACT_SCALE_RANGES) for _ in CONTACT_GROUPS),
        randomized_groups=tuple(range(len(CONTACT_GROUPS))),
        friction_range=PEN_SPIN_CONTACT_FRICTION_RANGE,
        friction_log_uniform=True,
        physx_friction_range=PEN_SPIN_CONTACT_FRICTION_RANGE,
    ),
)


DISTURBANCE_CURRICULUM = "disturbance_success_rate"


def build_pen_spin_events(play: bool) -> dict[str, EventTermCfg]:
    """Dict order is execution order within a mode: ``pen_inertia`` must follow ``object_mass``."""
    reset_params: dict = {"command_name": "motion"}
    if not play:
        reset_params.update(
            object_reset_axial_slide_range=(-0.02, 0.02),
            object_reset_roll_range=(-math.radians(20.0), math.radians(20.0)),
            curriculum_term=DISTURBANCE_CURRICULUM,
        )
    events = {
        "reset_to_reference_state": EventTermCfg(func=reset_to_reference_state, mode="reset", params=reset_params),
        **hand_contact_events(play=play),
    }
    if play:
        return events

    pen = SceneEntityCfg("object")
    robot = SceneEntityCfg("robot")
    finger_joints = SceneEntityCfg("robot", joint_names=list(finger_joint_usd_names()), preserve_order=True)
    hand_links = SceneEntityCfg("robot", body_names=list(hand_link_usd_names()), preserve_order=True)
    distal = [name for name in hand_link_usd_names() if name.endswith("_distal")]
    events.update(
        {
            "pen_dimensions": EventTermCfg(
                mode="prestartup",
                func=randomize_pen_dimensions,
                params={
                    "diameter_range_m": PEN_DIAMETER_DR_RANGE_M,
                    "total_length_range_m": PEN_LENGTH_DR_RANGE_M,
                    "asset_cfg": pen,
                },
            ),
            "object_com": EventTermCfg(
                mode="startup",
                func=randomize_pen_com,
                params={"asset_cfg": pen, "axial_range_m": (-0.04, 0.04), "radial_range_m": (-0.0005, 0.0005)},
            ),
            "object_mass": EventTermCfg(
                mode="startup",
                func=randomize_rigid_body_mass,
                params={
                    "asset_cfg": pen,
                    "mass_distribution_params": (0.4, 1.6),
                    "operation": "scale",
                    "distribution": "log_uniform",
                    "recompute_inertia": True,
                },
            ),
            "pen_inertia": EventTermCfg(mode="startup", func=recompute_pen_inertia, params={"asset_cfg": pen}),
            "pd_gains": EventTermCfg(
                mode="startup",
                func=randomize_actuator_gains,
                params={
                    "asset_cfg": robot,
                    "stiffness_distribution_params": (0.9, 1.1),
                    "damping_distribution_params": (0.8, 1.1),
                    "operation": "scale",
                    "distribution": "log_uniform",
                },
            ),
            "encoder_bias": EventTermCfg(
                mode="startup", func=randomize_encoder_bias, params={"bias_range": (-0.01, 0.01)}
            ),
            "robot_link_mass": EventTermCfg(
                mode="startup",
                func=randomize_rigid_body_mass,
                params={
                    "asset_cfg": hand_links,
                    "mass_distribution_params": (0.4, 1.5),
                    "operation": "scale",
                    "distribution": "log_uniform",
                    "recompute_inertia": False,
                },
            ),
            "robot_link_inertia": EventTermCfg(
                mode="startup", func=randomize_link_inertia, params={"asset_cfg": hand_links, "scale_range": (0.4, 1.5)}
            ),
            "robot_dof_armature": EventTermCfg(
                mode="startup",
                func=randomize_joint_parameters,
                params={
                    "asset_cfg": finger_joints,
                    "armature_distribution_params": (0.5, 2.0),
                    "operation": "scale",
                    "distribution": "log_uniform",
                },
            ),
            "robot_joint_friction": EventTermCfg(
                mode="startup",
                func=randomize_joint_coulomb_friction,
                params={"asset_cfg": finger_joints, "scale_range": (0.5, 1.5)},
            ),
            "robot_effort_limits": EventTermCfg(
                mode="startup",
                func=randomize_effort_limits,
                params={"asset_cfg": finger_joints, "scale_range": (0.7, 1.05)},
            ),
            "object_disturbance": EventTermCfg(
                mode="step",
                func=apply_object_disturbance_wrench,
                params={
                    "asset_cfg": pen,
                    "grav_mult_range": (1.0, 2.0),
                    "angular_accel": 375.0,
                    "active_s_range": (0.2, 0.4),
                    "silence_s_range": (0.5, 1.2),
                    "decay_to_frac": 0.02,
                    "warmup_time_s": 1.0,
                    "curriculum_term": DISTURBANCE_CURRICULUM,
                },
            ),
            "fingertip_random_force": EventTermCfg(
                mode="step",
                func=apply_link_random_force,
                params={
                    "asset_cfg": SceneEntityCfg("robot", body_names=distal, preserve_order=True),
                    "grav_mult_range": (0.0, 4.0),
                    "force_scale": dict.fromkeys(distal, 1.5),
                    "offset_radius_scale": dict.fromkeys(distal, 0.9),
                    "duration_s": (0.1, 0.3),
                    "cooldown_s": (0.5, 1.5),
                    "curriculum_term": DISTURBANCE_CURRICULUM,
                },
            ),
        }
    )
    return events


_JIG_FILTERED_HAND_BODIES = ("r_mount", "r_wrist")


def filter_jig_hand_base_collisions(
    env: ManagerBasedRLEnv, env_ids: torch.Tensor | None, jig_name: str = "jig", asset_cfg: SceneEntityCfg = _ROBOT
) -> None:
    """Prestartup event: the jig carries the mount, so it must not collide with the mount or the palm it overlaps."""
    if env.sim.is_playing():
        raise RuntimeError("filter_jig_hand_base_collisions edits USD and must run before the simulation plays.")
    stage = env.scene.stage
    jig_expr: str = getattr(env.scene.cfg, jig_name).prim_path
    hand_expr: str = env.scene[asset_cfg.name].cfg.prim_path
    for env_path in env.scene.env_prim_paths:
        hand_path = hand_expr.replace(env.scene.env_regex_ns, env_path)
        jig_path = jig_expr.replace(env.scene.env_regex_ns, env_path)
        bodies = [Sdf.Path(f"{hand_path}/{name}") for name in _JIG_FILTERED_HAND_BODIES]
        for collider in JIG_COLLIDER_NAMES:
            prim = stage.GetPrimAtPath(f"{jig_path}/{collider}")
            if not prim.HasAPI(UsdPhysics.CollisionAPI):
                raise ValueError(f"{prim.GetPath()} is not a collider")
            UsdPhysics.FilteredPairsAPI.Apply(prim).CreateFilteredPairsRel().SetTargets(bodies)
    for body in bodies:
        if not stage.GetPrimAtPath(body).HasAPI(UsdPhysics.RigidBodyAPI):
            raise ValueError(f"{body} is not a rigid body")


def hand_contact_events(
    play: bool, dr_space: str = PEN_SPIN_CONTACT_DR_SPACE, contact_profile: str = PEN_SPIN_CONTACT_PROFILE
) -> dict[str, EventTermCfg]:
    robot = SceneEntityCfg("robot")
    events = {
        "hand_collision_groups": EventTermCfg(
            mode="prestartup", func=configure_hand_collision_groups, params={"asset_cfg": robot}
        ),
        "jig_hand_base_filter": EventTermCfg(mode="prestartup", func=filter_jig_hand_base_collisions),
        "hand_contact_materials": EventTermCfg(
            mode="prestartup",
            func=randomize_hand_contact_materials,
            params={
                "nominal": play,
                "dr_space": dr_space,
                "asset_cfg": robot,
                "contact_profile": contact_profile,
            },
        ),
        "hand_rest_offsets": EventTermCfg(mode="startup", func=write_hand_rest_offsets, params={"asset_cfg": robot}),
    }
    if not play:
        events["hand_rest_offset_rejitter"] = EventTermCfg(
            mode="reset", func=rejitter_hand_rest_offsets, params={"asset_cfg": robot}
        )
    return events


__all__ = [
    "DISTURBANCE_CURRICULUM",
    "PEN_SPIN_CONTACT_DR_SPACE",
    "PEN_SPIN_CONTACT_FRICTION_RANGE",
    "PEN_SPIN_CONTACT_PROFILE",
    "apply_link_random_force",
    "apply_object_disturbance_wrench",
    "apply_reference_state",
    "build_pen_spin_events",
    "filter_jig_hand_base_collisions",
    "hand_contact_events",
    "pen_inertia_for",
    "randomize_effort_limits",
    "randomize_encoder_bias",
    "randomize_joint_coulomb_friction",
    "randomize_pen_com",
    "randomize_pen_dimensions",
    "recompute_pen_inertia",
    "reset_to_reference_state",
]
