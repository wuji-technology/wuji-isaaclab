# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Wuji Technology Co., Ltd.

"""RSL-RL 5.x runner configuration.

Uses Isaac Lab's ``configclass`` so the train/play scripts can route Hydra overrides through ``from_dict`` and dump
the config with ``to_dict``. :class:`~wuji_isaaclab.rl.runner.WujiOnPolicyRunner` drops the ``None`` model fields
of the ``to_dict()`` output before handing it to ``rsl_rl.runners.OnPolicyRunner`` (rsl-rl-lib 5.4.2).
"""

from __future__ import annotations

from typing import Any, Literal

from isaaclab.utils import configclass


@configclass
class WujiRslRlModelCfg:
    """Config for one ``rsl_rl.models.MLPModel`` (actor or critic)."""

    class_name: str = "MLPModel"
    """Model class resolved by ``rsl_rl.utils.resolve_callable``."""

    hidden_dims: tuple[int, ...] = (256, 256, 256)
    """Hidden layer widths of the MLP."""

    activation: str = "elu"
    """Activation name accepted by ``rsl_rl.utils.resolve_nn_activation``."""

    obs_normalization: bool = False
    """Whether to prepend an ``EmpiricalNormalization`` layer to the observations."""

    distribution_cfg: dict[str, Any] | None = None
    """Kwargs of the output distribution incl. ``class_name``; ``None`` makes the model deterministic (critic).

    Example::

        {"class_name": "rsl_rl.modules:HeteroscedasticGaussianDistribution",
         "init_std": 0.5, "std_range": (0.2, 50.0), "std_type": "scalar"}
    """


@configclass
class WujiRslRlPpoAlgorithmCfg:
    """Config for ``rsl_rl.algorithms.PPO``; fields map one-to-one onto ``PPO.__init__`` kwargs."""

    class_name: str = "PPO"
    """Algorithm class resolved by ``rsl_rl.utils.resolve_callable``."""

    num_learning_epochs: int = 5
    """Number of optimisation epochs per iteration."""

    num_mini_batches: int = 4
    """Number of mini-batches per epoch (mini batch size = num_envs * num_steps / num_mini_batches)."""

    clip_param: float = 0.2
    """PPO surrogate clipping parameter."""

    gamma: float = 0.99
    """Discount factor."""

    lam: float = 0.95
    """GAE lambda."""

    value_loss_coef: float = 1.0
    """Value loss coefficient."""

    entropy_coef: float = 0.01
    """Entropy bonus coefficient."""

    learning_rate: float = 1.0e-3
    """Initial learning rate."""

    max_grad_norm: float = 1.0
    """Gradient clipping norm."""

    optimizer: Literal["adam", "adamw", "sgd", "rmsprop"] = "adam"
    """Optimizer name accepted by ``rsl_rl.utils.resolve_optimizer``."""

    use_clipped_value_loss: bool = True
    """Whether to clip the value loss."""

    schedule: Literal["adaptive", "fixed"] = "adaptive"
    """Learning-rate schedule; ``adaptive`` adjusts the rate from the measured KL."""

    desired_kl: float = 0.01
    """Target KL for the adaptive schedule."""

    normalize_advantage_per_mini_batch: bool = False
    """Normalise advantages per mini-batch instead of over the whole rollout."""

    rnd_cfg: dict[str, Any] | None = None
    """Random Network Distillation kwargs; ``None`` disables the extension."""

    symmetry_cfg: dict[str, Any] | None = None
    """Symmetry augmentation kwargs; ``None`` disables the extension."""


@configclass
class WujiRslRlOnPolicyRunnerCfg:
    """Config of ``rsl_rl.runners.OnPolicyRunner`` plus the fields read by scripts/rsl_rl and cli_args."""

    class_name: str = "OnPolicyRunner"
    """Runner class name; the train/play scripts only accept ``OnPolicyRunner``."""

    seed: int = 42
    """Seed for the environment and the agent."""

    device: str = "cuda:0"
    """Device of the RL agent."""

    num_steps_per_env: int = 24
    """Rollout length per environment per iteration."""

    max_iterations: int = 300
    """Number of learning iterations run by ``train.py``."""

    save_interval: int = 50
    """Iterations between checkpoints."""

    experiment_name: str = "exp1"
    """Directory grouping runs under ``logs/rsl_rl/{experiment_name}/``."""

    run_name: str = ""
    """Suffix appended to the time-stamped run directory."""

    logger: Literal["tensorboard", "wandb", "neptune"] = "tensorboard"
    """Logging backend handed to ``rsl_rl.utils.logger.Logger``."""

    wandb_project: str = ""
    """Project name used when ``logger == "wandb"``; empty falls back to the ``WANDB_PROJECT`` environment variable."""

    neptune_project: str = ""
    """Project name used when ``logger == "neptune"``."""

    resume: bool = False
    """Resume from the checkpoint resolved by ``load_run`` / ``load_checkpoint``."""

    load_run: str = ".*"
    """Regex of the run directory to load; the latest alphabetical match wins."""

    load_checkpoint: str = "model_.*.pt"
    """Regex of the checkpoint file to load; the latest alphabetical match wins."""

    clip_actions: float | None = None
    """Symmetric action clipping applied inside ``RslRlVecEnvWrapper``; ``None`` disables it."""

    obs_groups: dict[str, list[str]] = {"actor": ["policy"], "critic": ["policy"]}
    """Observation set -> environment observation groups mapping (see ``rsl_rl.utils.resolve_obs_groups``)."""

    actor: WujiRslRlModelCfg = WujiRslRlModelCfg(
        distribution_cfg={"class_name": "GaussianDistribution", "init_std": 1.0, "std_type": "scalar"}
    )
    """Actor model config."""

    critic: WujiRslRlModelCfg = WujiRslRlModelCfg()
    """Critic model config."""

    algorithm: WujiRslRlPpoAlgorithmCfg = WujiRslRlPpoAlgorithmCfg()
    """Algorithm config."""
