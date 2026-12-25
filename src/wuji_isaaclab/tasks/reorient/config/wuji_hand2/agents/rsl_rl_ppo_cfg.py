# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Wuji Technology Co., Ltd.

from __future__ import annotations

from isaaclab.utils import configclass

from wuji_isaaclab.rl.rsl_rl_cfg import WujiRslRlModelCfg, WujiRslRlOnPolicyRunnerCfg, WujiRslRlPpoAlgorithmCfg


@configclass
class WujiHand2ReorientRslRlRunnerCfg(WujiRslRlOnPolicyRunnerCfg):
    seed: int = 42
    num_steps_per_env: int = 40
    max_iterations: int = 4000
    save_interval: int = 50
    experiment_name: str = "wuji_hand2_reorient"
    run_name: str = ""
    logger: str = "tensorboard"
    obs_groups: dict[str, tuple[str, ...]] = {"actor": ("policy",), "critic": ("critic",)}
    actor: WujiRslRlModelCfg = WujiRslRlModelCfg(
        hidden_dims=(512, 256, 128),
        activation="elu",
        obs_normalization=True,
        distribution_cfg={
            "class_name": "rsl_rl.modules:HeteroscedasticGaussianDistribution",
            "init_std": 0.5,
            "std_range": (0.2, 50.0),
            "std_type": "scalar",
        },
    )
    critic: WujiRslRlModelCfg = WujiRslRlModelCfg(
        hidden_dims=(512, 512, 256, 128),
        activation="elu",
        obs_normalization=True,
        distribution_cfg=None,
    )
    algorithm: WujiRslRlPpoAlgorithmCfg = WujiRslRlPpoAlgorithmCfg(
        num_learning_epochs=4,
        num_mini_batches=32,
        learning_rate=1.0e-4,
        schedule="fixed",
        gamma=0.996,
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


__all__ = ["WujiHand2ReorientRslRlRunnerCfg"]
