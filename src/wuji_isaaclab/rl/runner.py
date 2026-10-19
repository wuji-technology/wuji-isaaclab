# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Wuji Technology Co., Ltd.

"""On-policy runner that persists curriculum progress across checkpoints."""

from __future__ import annotations

import torch
from rsl_rl.env import VecEnv
from rsl_rl.runners import OnPolicyRunner

from wuji_isaaclab.rl.distributed import merge_distributed_running_moments


class WujiOnPolicyRunner(OnPolicyRunner):
    def __init__(self, env: VecEnv, train_cfg: dict, log_dir: str | None = None, device: str = "cpu") -> None:
        # rsl_rl splats model dicts into MLPModel(**cfg), which rejects the None fields emitted by to_dict().
        for key in ("actor", "critic"):
            model_cfg = train_cfg.get(key)
            if model_cfg is not None:
                for name in [k for k, v in model_cfg.items() if v is None]:
                    del model_cfg[name]
        env.unwrapped.max_common_steps = train_cfg["max_iterations"] * train_cfg["num_steps_per_env"]
        super().__init__(env, train_cfg, log_dir, device)
        self._sync_baselines: list[tuple[object, int, torch.Tensor, torch.Tensor]] = []
        original_update = self.alg.update

        # OnPolicyRunner reaches alg.update after each rollout and before logging or the next rollout.
        def update_with_distributed_sync(*args, **kwargs):
            self._synchronize_distributed_state()
            return original_update(*args, **kwargs)

        self.alg.update = update_with_distributed_sync

    def learn(self, num_learning_iterations: int, init_at_random_ep_len: bool = False) -> None:
        self._capture_sync_baselines()
        super().learn(num_learning_iterations, init_at_random_ep_len)

    def _normalizers(self) -> list[object]:
        return [
            normalizer
            for model in (self.alg.actor, self.alg.critic)
            if (normalizer := getattr(model, "obs_normalizer", None)) is not None and hasattr(normalizer, "_mean")
        ]

    def _capture_sync_baselines(self) -> None:
        self._sync_baselines = []
        for normalizer in self._normalizers():
            count = int(normalizer.count.item())
            mean = normalizer._mean.detach().to(torch.float64).clone()
            m2 = (normalizer._var.detach().to(torch.float64) * count).clone()
            self._sync_baselines.append((normalizer, count, mean, m2))

    def _synchronize_distributed_state(self) -> None:
        if not self.is_distributed:
            return

        updated_baselines = []
        for normalizer, baseline_count, baseline_mean, baseline_m2 in self._sync_baselines:
            current_count = int(normalizer.count.item())
            current_mean = normalizer._mean.detach().to(torch.float64)
            current_m2 = normalizer._var.detach().to(torch.float64) * current_count
            merged_count, merged_mean, merged_m2 = merge_distributed_running_moments(
                baseline_count,
                baseline_mean,
                baseline_m2,
                current_count,
                current_mean,
                current_m2,
            )
            with torch.inference_mode():
                normalizer._mean.copy_(merged_mean.to(normalizer._mean.dtype))
                if merged_count:
                    normalizer._var.copy_((merged_m2 / merged_count).to(normalizer._var.dtype))
                normalizer._std.copy_(normalizer._var.sqrt())
                normalizer.count.fill_(merged_count)
            updated_baselines.append(
                (
                    normalizer,
                    merged_count,
                    normalizer._mean.detach().to(torch.float64).clone(),
                    (normalizer._var.detach().to(torch.float64) * merged_count).clone(),
                )
            )

        world_size = self.gpu_world_size
        env = self.env.unwrapped
        for attribute in ("_reorient_success_curriculum", "_adaptive_episode_curriculum"):
            value = torch.tensor(float(getattr(env, attribute, 0.0)), dtype=torch.float64, device=self.device)
            torch.distributed.all_reduce(value)
            setattr(env, attribute, float(value.item() / world_size))

        self._sync_baselines = updated_baselines

    def save(self, path: str, infos: dict | None = None) -> None:
        env = self.env.unwrapped
        env_state = {"common_step_counter": env.common_step_counter}
        for attribute, key in (
            ("_reorient_success_curriculum", "reorient_success_curriculum"),
            ("_adaptive_episode_curriculum", "adaptive_episode_curriculum"),
        ):
            value = getattr(env, attribute, None)
            if value is not None:
                env_state[key] = float(value)
        super().save(path, {**(infos or {}), "env_state": env_state})

    def load(
        self, path: str, load_cfg: dict | None = None, strict: bool = True, map_location: str | None = None
    ) -> dict:
        infos = super().load(path, load_cfg, strict, map_location)
        if infos and "env_state" in infos:
            env_state = infos["env_state"]
            env = self.env.unwrapped
            env.common_step_counter = env_state["common_step_counter"]
            for attribute, key in (
                ("_reorient_success_curriculum", "reorient_success_curriculum"),
                ("_adaptive_episode_curriculum", "adaptive_episode_curriculum"),
            ):
                if key in env_state:
                    setattr(env, attribute, env_state[key])
        return infos
