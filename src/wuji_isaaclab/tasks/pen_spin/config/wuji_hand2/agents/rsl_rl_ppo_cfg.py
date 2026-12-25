# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Wuji Technology Co., Ltd.

from __future__ import annotations

from isaaclab.utils import configclass

from wuji_isaaclab.rl.rsl_rl_cfg import WujiRslRlModelCfg, WujiRslRlOnPolicyRunnerCfg, WujiRslRlPpoAlgorithmCfg


@configclass
class WujiHand2PenSpinRslRlRunnerCfg(WujiRslRlOnPolicyRunnerCfg):
    seed: int = 42
    num_steps_per_env: int = 40
    max_iterations: int = 4000
    save_interval: int = 500
    experiment_name: str = "wuji_hand2_pen_spin"
    run_name: str = ""
    logger: str = "tensorboard"
    obs_groups: dict[str, tuple[str, ...]] = {"actor": ("policy",), "critic": ("critic",)}
    actor: WujiRslRlModelCfg = WujiRslRlModelCfg(
        hidden_dims=(1024, 512, 256),
        activation="elu",
        obs_normalization=True,
        distribution_cfg={
            "class_name": "wuji_isaaclab.rl.distributions:SoftplusGaussianDistribution",
            "init_std": 0.5,
            "min_std": 0.2,
        },
    )
    critic: WujiRslRlModelCfg = WujiRslRlModelCfg(
        hidden_dims=(1024, 1024, 512, 256),
        activation="elu",
        obs_normalization=True,
        distribution_cfg=None,
    )
    algorithm: WujiRslRlPpoAlgorithmCfg = WujiRslRlPpoAlgorithmCfg(
        num_learning_epochs=4,
        num_mini_batches=32,
        learning_rate=1.0e-4,
        schedule="fixed",
        gamma=0.99,
        lam=0.95,
        entropy_coef=0.001,
        desired_kl=0.01,
        max_grad_norm=1.0,
        value_loss_coef=0.5,
        use_clipped_value_loss=False,
        clip_param=0.2,
        normalize_advantage_per_mini_batch=False,
        optimizer="adam",
    )


__all__ = ["WujiHand2PenSpinRslRlRunnerCfg"]
