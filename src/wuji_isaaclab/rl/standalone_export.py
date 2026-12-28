# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Wuji Technology Co., Ltd.

"""Kit-free deployment export: an rsl_rl checkpoint -> ``policy.onnx`` + ``config.json``.

Reads ``params/env.yaml`` and ``params/agent.yaml`` of the training run instead of building the environment. A
pen-spin run (``reference_residual`` control) gets the ``config.json`` of the pen-spin deploy runtime; any other run
gets the ``config.json`` and the ONNX identity metadata that ``wuji_isaaclab.rl.export.export_policy`` writes.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
from pathlib import Path
from typing import Any

import numpy as np
import onnx
import torch
import yaml
from onnx.reference import ReferenceEvaluator
from rsl_rl.modules import MLP, EmpiricalNormalization
from torch import nn

from wuji_isaaclab.rl.export import (
    CONFIG_FILENAME,
    JointTables,
    actuator_gain_config,
    build_control_config,
    build_export_config,
    policy_identity_from_config,
    set_policy_identity_metadata,
)
from wuji_isaaclab.tasks.pen_spin.constants import RIGHT_FINGER_JOINT_NAMES

ONNX_OPSET = 13
# The opset of rsl_rl's own exporter, which export_policy uses.
IDENTITY_ONNX_OPSET = 18
REFERENCE_RESIDUAL_MODE = "reference_residual"
INPUT_NAME, OUTPUT_NAME = "obs", "actions"
NORMALIZER_PREFIX, MLP_PREFIX = "obs_normalizer.", "mlp."
VERIFY_SAMPLES = 32
VERIFY_ATOL = 1e-4


class DeterministicActor(nn.Module):
    """``normalizer -> MLP -> mean``, the same graph rsl_rl's ``_OnnxMLPModel`` exports."""

    def __init__(self, normalizer: nn.Module, mlp: nn.Module, num_actions: int, state_dependent_std: bool) -> None:
        super().__init__()
        self.normalizer = normalizer
        self.mlp = mlp
        self.num_actions = num_actions
        self.state_dependent_std = state_dependent_std

    def forward(self, obs: torch.Tensor) -> torch.Tensor:
        out = self.mlp(self.normalizer(obs))
        if self.state_dependent_std:
            out = out[..., 0, :]  # the mean of the [2, A] head
        return out


def load_actor_state(checkpoint: Path) -> tuple[dict[str, torch.Tensor], int | None]:
    ck = torch.load(checkpoint, map_location="cpu", weights_only=False)
    if not isinstance(ck, dict):
        raise TypeError(f"{checkpoint}: expected a dict checkpoint, got {type(ck).__name__}")
    for key in ("actor_state_dict", "model_state_dict"):
        if isinstance(ck.get(key), dict):
            state = ck[key]
            break
    else:
        raise KeyError(f"{checkpoint}: no actor_state_dict / model_state_dict (keys {list(ck)[:10]})")
    # rsl_rl 5.x MLPModel keys: obs_normalizer.* and mlp.N.*; older ActorCritic keys carry an actor. prefix.
    state = {k.removeprefix("actor."): v for k, v in state.items() if not k.startswith("critic")}
    iteration = ck.get("iter")
    return state, (int(iteration) if iteration is not None else None)


def infer_architecture(state: dict[str, torch.Tensor]) -> dict[str, Any]:
    layers = sorted(
        (int(m.group(1)), k) for k in state if (m := re.fullmatch(rf"{re.escape(MLP_PREFIX)}(\d+)\.weight", k))
    )
    if not layers:
        raise ValueError(f"no {MLP_PREFIX}N.weight entries; keys {sorted(state)[:10]}")
    shapes = [tuple(state[k].shape) for _, k in layers]
    return {
        "obs_dim": shapes[0][1],
        "hidden_dims": [s[0] for s in shapes[:-1]],
        "output_dim": shapes[-1][0],
        "layer_indices": [i for i, _ in layers],
    }


def build_actor(
    state: dict[str, torch.Tensor], num_actions: int | None, state_dependent_std: bool | None, activation: str
) -> DeterministicActor:
    arch = infer_architecture(state)
    output_dim = arch["output_dim"]
    if state_dependent_std is None:
        # A [2, A] head is the only rsl_rl layout whose output is 2 x the action dim; A alone means a scalar-std head.
        if num_actions is None:
            raise ValueError("pass --num-actions or --agent-yaml so the head layout ([2, A] or A) can be decided")
        state_dependent_std = output_dim == 2 * num_actions
    if num_actions is None:
        num_actions = output_dim // 2 if state_dependent_std else output_dim
    expected = 2 * num_actions if state_dependent_std else num_actions
    if output_dim != expected:
        raise ValueError(
            f"MLP output {output_dim} != {expected} for {num_actions} actions (2-slice {state_dependent_std})"
        )

    mlp = MLP(
        input_dim=arch["obs_dim"],
        output_dim=[2, num_actions] if state_dependent_std else num_actions,
        hidden_dims=arch["hidden_dims"],
        activation=activation,
    )
    mlp.load_state_dict({k.removeprefix(MLP_PREFIX): v for k, v in state.items() if k.startswith(MLP_PREFIX)})

    normalizer_state = {
        k.removeprefix(NORMALIZER_PREFIX): v for k, v in state.items() if k.startswith(NORMALIZER_PREFIX)
    }
    if normalizer_state:
        normalizer: nn.Module = EmpiricalNormalization(arch["obs_dim"])
        normalizer.load_state_dict(normalizer_state)
    else:
        normalizer = nn.Identity()
    actor = DeterministicActor(normalizer, mlp, num_actions, state_dependent_std)
    return actor.eval()


def load_yaml_dict(path: Path) -> dict[str, Any]:
    """``params/*.yaml`` as Isaac Lab dumps it, python tags stripped so ``safe_load`` suffices."""
    if not path.is_file():
        raise FileNotFoundError(f"{path} does not exist; the export reads the training run's params/ directory")
    text = re.sub(r"!!python/[^\s]+", "", path.read_text())
    data = yaml.safe_load(text)
    if not isinstance(data, dict):
        raise ValueError(f"{path} is not a mapping")
    return data


def head_layout_from_agent_cfg(agent_cfg: dict[str, Any] | None) -> tuple[bool | None, str | None]:
    """(state_dependent_std, activation) from ``params/agent.yaml``; ``None`` when there is no yaml to say."""
    if not isinstance(agent_cfg, dict) or not isinstance(agent_cfg.get("actor"), dict):
        return None, None
    actor = agent_cfg["actor"]
    activation = str(actor.get("activation", "elu"))
    dist = actor.get("distribution_cfg")
    if dist is None:
        return False, activation
    class_name = str(dist.get("class_name", "")) if isinstance(dist, dict) else str(dist)
    return ("Heteroscedastic" in class_name or "Softplus" in class_name), activation


def pen_spin_joint_tables(env_cfg: dict[str, Any]) -> JointTables:
    """Deploy joint order of a pen-spin run, read from its env config without Kit.

    The pen-spin hand has one actuator group that defines ``servo_damping`` and lists its 20 USD joints in deploy
    (finger-major) order.
    """
    try:
        actuators = env_cfg["scene"]["robot"]["actuators"]
    except (KeyError, TypeError) as exc:
        raise ValueError("Cannot find scene.robot.actuators in the env config") from exc
    if not isinstance(actuators, dict):
        raise ValueError("scene.robot.actuators must be a mapping of actuator groups")
    groups = [cfg for cfg in actuators.values() if isinstance(cfg, dict) and cfg.get("servo_damping") is not None]
    if len(groups) != 1:
        raise ValueError(f"Expected one actuator group that defines servo_damping, found {len(groups)}")
    usd_names = [str(name) for name in groups[0].get("joint_names_expr") or ()]
    if len(usd_names) != len(RIGHT_FINGER_JOINT_NAMES) or len(set(usd_names)) != len(usd_names):
        raise ValueError(
            f"The pen-spin actuator group must list {len(RIGHT_FINGER_JOINT_NAMES)} distinct joints, got {usd_names!r}"
        )
    try:
        action_names = [str(name) for name in env_cfg["actions"]["joint_pos"]["joint_names"]]
    except (KeyError, TypeError) as exc:
        raise ValueError("Cannot find actions.joint_pos.joint_names in the env config") from exc
    if action_names != usd_names:
        # The gains are bound to deploy joints by this order; the action order is the policy's.
        raise ValueError(
            "The actuator group and actions.joint_pos list the joints in different orders:"
            f" {usd_names!r} vs {action_names!r}"
        )
    return JointTables(RIGHT_FINGER_JOINT_NAMES, dict(zip(RIGHT_FINGER_JOINT_NAMES, usd_names, strict=True)))


def export_onnx(actor: DeterministicActor, obs_dim: int, onnx_path: Path, opset: int) -> onnx.ModelProto:
    onnx_path.parent.mkdir(parents=True, exist_ok=True)
    torch.onnx.export(
        actor,
        (torch.zeros(1, obs_dim),),
        str(onnx_path),
        export_params=True,
        opset_version=opset,
        input_names=[INPUT_NAME],
        output_names=[OUTPUT_NAME],
        dynamic_axes={},
        dynamo=False,
    )
    model = onnx.load(str(onnx_path), load_external_data=True)
    data_path = onnx_path.with_name(onnx_path.name + ".data")
    if data_path.exists():  # keep the single-file layout deploy loads
        onnx.save(model, str(onnx_path), save_as_external_data=False)
        data_path.unlink()
        model = onnx.load(str(onnx_path))
    onnx.checker.check_model(model)
    return model


def verify_onnx(model: onnx.ModelProto, actor: DeterministicActor, obs_dim: int, seed: int = 0) -> float:
    """Max |onnx - torch| over random observations (onnx.reference, no onnxruntime needed)."""
    rng = np.random.default_rng(seed)
    obs = rng.standard_normal((VERIFY_SAMPLES, obs_dim)).astype(np.float32) * 2.0
    session = ReferenceEvaluator(model)
    (ref,) = session.run([OUTPUT_NAME], {INPUT_NAME: obs})
    with torch.no_grad():
        ours = actor(torch.from_numpy(obs)).numpy()
    if ref.shape != ours.shape:
        raise ValueError(f"ONNX output shape {ref.shape} != torch {ours.shape}")
    if not (np.isfinite(ref).all() and np.isfinite(ours).all()):
        raise ValueError("the actor outputs non-finite actions on random observations; the checkpoint is corrupt")
    error = float(np.max(np.abs(ref - ours)))
    if error > VERIFY_ATOL:
        raise ValueError(f"ONNX disagrees with the torch actor: max |diff| {error:.3e} > {VERIFY_ATOL}")
    return error


def sha256_of(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def export_checkpoint(
    checkpoint: Path,
    out_dir: Path,
    env_yaml: Path,
    agent_yaml: Path | None = None,
    num_actions: int | None = None,
    filename: str = "policy.onnx",
    activation: str | None = None,
) -> dict[str, Any]:
    """Write ``<out_dir>/<filename>`` and ``<out_dir>/config.json``; nothing is written if a config file is unusable."""
    state, iteration = load_actor_state(checkpoint)
    env_cfg = load_yaml_dict(env_yaml)
    agent_cfg = load_yaml_dict(agent_yaml) if agent_yaml is not None else None
    state_dependent_std, yaml_activation = head_layout_from_agent_cfg(agent_cfg)
    activation = activation or yaml_activation
    if activation is None:
        # The checkpoint does not store the activation, and a wrong one still loads and still passes verify_onnx.
        raise ValueError("pass --activation or --agent-yaml: the checkpoint does not record the actor activation")
    actor = build_actor(state, num_actions, state_dependent_std, activation)
    arch = infer_architecture(state)

    config = build_control_config(env_cfg)
    if config["control_mode"] == REFERENCE_RESIDUAL_MODE:
        identity = None
        opset = ONNX_OPSET
        tables = pen_spin_joint_tables(env_cfg)
        config["joint_order"] = list(tables.names)
        config.update(actuator_gain_config(env_cfg, tables))
        config.update(
            {
                "obs_dim": arch["obs_dim"],
                "action_dim": actor.num_actions,
                "actor_hidden_dims": arch["hidden_dims"],
                "activation": activation,
                "onnx_opset": opset,
                "source_checkpoint": checkpoint.name,
                "source_checkpoint_sha256": sha256_of(checkpoint),
                "source_iteration": iteration,
            }
        )
    else:
        config = build_export_config(env_cfg)
        identity = policy_identity_from_config(config)
        opset = IDENTITY_ONNX_OPSET
    if actor.num_actions != len(config["joint_order"]):
        raise ValueError(f"The actor has {actor.num_actions} actions for {len(config['joint_order'])} joints")

    onnx_path = out_dir / filename
    model = export_onnx(actor, arch["obs_dim"], onnx_path, opset)
    error = verify_onnx(model, actor, arch["obs_dim"])
    if identity is not None:
        set_policy_identity_metadata(model, identity)
        onnx.save(model, str(onnx_path))
    (out_dir / CONFIG_FILENAME).write_text(json.dumps(config, indent=2) + "\n")
    print(
        f"[export] {checkpoint.name} (iter {iteration}) -> {onnx_path}: obs {arch['obs_dim']} -> actions"
        f" {actor.num_actions}, hidden {arch['hidden_dims']}, 2-slice head {actor.state_dependent_std},"
        f" onnx vs torch max|diff| {error:.2e}"
    )
    print(f"[export] {out_dir / CONFIG_FILENAME}: {json.dumps(config)}")
    return config


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("checkpoint", type=Path, help="rsl_rl model_N.pt")
    parser.add_argument("--out", type=Path, default=None, help="output dir (default: <checkpoint dir>/exported)")
    parser.add_argument("--env-yaml", type=Path, default=None, help="default: <checkpoint dir>/params/env.yaml")
    parser.add_argument("--agent-yaml", type=Path, default=None, help="default: <checkpoint dir>/params/agent.yaml")
    parser.add_argument("--num-actions", type=int, default=None, help="replaces agent.yaml together with --activation")
    parser.add_argument("--activation", default=None, help="replaces agent.yaml together with --num-actions")
    parser.add_argument("--filename", default="policy.onnx")
    args = parser.parse_args(argv)
    run_dir = args.checkpoint.resolve().parent
    agent_yaml = args.agent_yaml
    if agent_yaml is None:
        default_agent_yaml = run_dir / "params" / "agent.yaml"
        if default_agent_yaml.is_file() or args.num_actions is None or args.activation is None:
            agent_yaml = default_agent_yaml
    export_checkpoint(
        args.checkpoint,
        args.out if args.out is not None else run_dir / "exported",
        args.env_yaml if args.env_yaml is not None else run_dir / "params" / "env.yaml",
        agent_yaml,
        args.num_actions,
        args.filename,
        args.activation,
    )


if __name__ == "__main__":
    main()
