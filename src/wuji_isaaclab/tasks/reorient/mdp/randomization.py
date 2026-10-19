# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Wuji Technology Co., Ltd.

"""Startup / pre-startup domain randomization that IsaacLab does not provide verbatim.

Cube size and mass ratios are written to the runtime state for the privileged observation; the encoder bias is
subtracted from the joint target by the action term. PD gains, armature and link mass reuse ``isaaclab.envs.mdp``
terms directly.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Literal

import torch
from isaaclab.assets import Articulation, RigidObject
from isaaclab.envs.mdp.events import randomize_rigid_body_mass, randomize_rigid_body_scale
from isaaclab.managers import EventTermCfg, ManagerTermBase, SceneEntityCfg
from isaaclab.utils.math import sample_uniform

from wuji_isaaclab.tasks.reorient.mdp.reset import resolve_env_ids
from wuji_isaaclab.tasks.reorient.mdp.runtime_state import get_reorient_runtime_state

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedEnv

_DEFAULT_ROBOT_CFG = SceneEntityCfg("robot")
_DEFAULT_OBJECT_CFG = SceneEntityCfg("object")


def env_asset_prim_path(env: ManagerBasedEnv, asset_cfg: SceneEntityCfg, env_id: int) -> str:
    """Absolute prim path of ``asset_cfg``'s asset in environment ``env_id``."""
    prim_path_expr: str = env.scene[asset_cfg.name].cfg.prim_path
    return prim_path_expr.replace(env.scene.env_regex_ns, env.scene.env_prim_paths[env_id])


def randomize_cube_scale(
    env: ManagerBasedEnv,
    env_ids: torch.Tensor | None,
    scale_range: tuple[float, float] = (0.85, 1.15),
    asset_cfg: SceneEntityCfg = _DEFAULT_OBJECT_CFG,
) -> None:
    """Uniform cube scale through ``randomize_rigid_body_scale``; the applied ratio is read back from USD."""
    randomize_rigid_body_scale(env, env_ids, scale_range, asset_cfg)

    env_ids = resolve_env_ids(env, env_ids)
    stage = env.scene.stage
    ratios = torch.empty(env_ids.numel(), dtype=torch.float32)
    for k, env_id in enumerate(env_ids.tolist()):
        prim = stage.GetPrimAtPath(env_asset_prim_path(env, asset_cfg, env_id))
        scale = prim.GetAttribute("xformOp:scale").Get()
        if scale is None or not (scale[0] == scale[1] == scale[2]):
            raise RuntimeError(f"Non-uniform or missing xformOp:scale on {prim.GetPath()}: {scale}")
        ratios[k] = float(scale[0])
    state = get_reorient_runtime_state(env)
    state.dr_cube_size_ratio[env_ids] = ratios.to(env.device)


def randomize_cube_com(
    env: ManagerBasedEnv,
    env_ids: torch.Tensor | None,
    com_range: tuple[float, float] = (-0.003, 0.003),
    asset_cfg: SceneEntityCfg = _DEFAULT_OBJECT_CFG,
) -> None:
    """Additive per-axis COM offset on a RigidObject.

    ``isaaclab.envs.mdp.randomize_rigid_body_com`` indexes ``get_coms()`` as (envs, bodies, 7), which only
    holds for articulation views; a RigidBodyView returns (envs, 7).
    """
    asset: RigidObject = env.scene[asset_cfg.name]
    env_ids = resolve_env_ids(env, env_ids).cpu()
    coms = asset.root_physx_view.get_coms().clone()
    if coms.dim() != 2:
        raise ValueError(f"randomize_cube_com expects a RigidObject (coms shape (N, 7)), got {tuple(coms.shape)}")
    offsets = sample_uniform(float(com_range[0]), float(com_range[1]), (env_ids.numel(), 3), device=coms.device)
    coms[env_ids, :3] += offsets
    asset.root_physx_view.set_coms(coms, env_ids)


class randomize_cube_mass(ManagerTermBase):
    """``randomize_rigid_body_mass`` plus the applied mass ratio written to ``runtime_state.dr_cube_mass_ratio``."""

    def __init__(self, cfg: EventTermCfg, env: ManagerBasedEnv):
        super().__init__(cfg, env)
        self._inner = randomize_rigid_body_mass(cfg, env)
        self.asset: RigidObject = env.scene[cfg.params["asset_cfg"].name]

    def __call__(
        self,
        env: ManagerBasedEnv,
        env_ids: torch.Tensor | None,
        asset_cfg: SceneEntityCfg,
        mass_distribution_params: tuple[float, float],
        operation: Literal["add", "scale", "abs"],
        distribution: Literal["uniform", "log_uniform", "gaussian"] = "uniform",
        recompute_inertia: bool = True,
        min_mass: float = 1e-6,
    ) -> None:
        self._inner(
            env, env_ids, asset_cfg, mass_distribution_params, operation, distribution, recompute_inertia, min_mass
        )
        env_ids = resolve_env_ids(env, env_ids)
        masses = self.asset.root_physx_view.get_masses().reshape(env.num_envs, -1)
        ratio = (masses / self.asset.data.default_mass.reshape(env.num_envs, -1)).mean(dim=-1)
        state = get_reorient_runtime_state(env)
        state.dr_cube_mass_ratio[env_ids] = ratio.to(env.device)[env_ids]


def randomize_encoder_bias(
    env: ManagerBasedEnv,
    env_ids: torch.Tensor | None,
    bias_range: tuple[float, float] = (-0.01, 0.01),
) -> None:
    """Per-joint encoder offset held for the whole run; the action term subtracts it from the commanded target."""
    env_ids = resolve_env_ids(env, env_ids)
    if env_ids.numel() == 0:
        return
    state = get_reorient_runtime_state(env)
    bias = sample_uniform(
        float(bias_range[0]), float(bias_range[1]), (env_ids.numel(), state.encoder_bias.shape[1]), env.device
    )
    state.encoder_bias[env_ids] = bias


def randomize_link_inertia(
    env: ManagerBasedEnv,
    env_ids: torch.Tensor | None,
    scale_range: tuple[float, float] = (0.4, 1.5),
    asset_cfg: SceneEntityCfg = _DEFAULT_ROBOT_CFG,
) -> None:
    """Scale each body's principal moments independently, keeping the principal axes."""
    asset: Articulation = env.scene[asset_cfg.name]
    env_ids = resolve_env_ids(env, env_ids).cpu()
    if env_ids.numel() == 0:
        return
    if asset_cfg.body_ids == slice(None):
        body_ids = torch.arange(asset.num_bodies, dtype=torch.long)
    else:
        body_ids = torch.as_tensor(asset_cfg.body_ids, dtype=torch.long)

    default = asset.data.default_inertia.cpu()[env_ids[:, None], body_ids].to(torch.float64)
    default = default.reshape(env_ids.numel(), body_ids.numel(), 3, 3)
    eigenvalues, axes = torch.linalg.eigh(0.5 * (default + default.transpose(-1, -2)))
    scales = sample_uniform(float(scale_range[0]), float(scale_range[1]), eigenvalues.shape, device="cpu")
    scales = scales.to(torch.float64)
    scaled = axes @ torch.diag_embed(eigenvalues * scales) @ axes.transpose(-1, -2)

    inertias = asset.root_physx_view.get_inertias().clone()
    inertias[env_ids[:, None], body_ids] = scaled.reshape(env_ids.numel(), body_ids.numel(), 9).to(inertias.dtype)
    asset.root_physx_view.set_inertias(inertias, env_ids)
