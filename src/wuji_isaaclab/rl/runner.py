# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Wuji Technology Co., Ltd.

"""On-policy runner that persists curriculum progress across checkpoints."""

from __future__ import annotations

import os

import torch
from rsl_rl.env import VecEnv
from rsl_rl.runners import OnPolicyRunner

from wuji_isaaclab.rl.distributed import merge_distributed_running_moments

DISTRIBUTED_BACKENDS = ("nccl", "gloo")


def require_logger_project(train_cfg: dict) -> None:
    """Fail when the wandb or neptune logger has no project name; ``WANDB_PROJECT`` fills an empty wandb project."""
    logger = train_cfg.get("logger")
    if logger not in ("wandb", "neptune"):
        return
    key = f"{logger}_project"
    if logger == "wandb" and not train_cfg.get(key):
        train_cfg[key] = os.environ.get("WANDB_PROJECT", "")
    if not train_cfg.get(key):
        sources = f"--log_project_name <name> or agent.{key}=<name>"
        if logger == "wandb":
            sources += ", or set the WANDB_PROJECT environment variable"
        raise ValueError(f"The {logger} logger needs a project name: pass {sources}.")


class WujiOnPolicyRunner(OnPolicyRunner):
    """rsl_rl's runner with cross-rank state sync and a ``WUJI_DIST_BACKEND`` (``nccl`` or ``gloo``) backend."""

    def __init__(self, env: VecEnv, train_cfg: dict, log_dir: str | None = None, device: str = "cpu") -> None:
        # rsl_rl splats model dicts into MLPModel(**cfg), which rejects the None fields emitted by to_dict().
        for key in ("actor", "critic"):
            model_cfg = train_cfg.get(key)
            if model_cfg is not None:
                for name in [k for k, v in model_cfg.items() if v is None]:
                    del model_cfg[name]
        env.unwrapped.max_common_steps = train_cfg["max_iterations"] * train_cfg["num_steps_per_env"]
        if log_dir is not None:
            require_logger_project(train_cfg)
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

    def _configure_multi_gpu(self) -> None:
        """Sets the CUDA device before creating the process group: NCCL binds its communicator to the current device."""
        self.gpu_world_size = int(os.getenv("WORLD_SIZE", "1"))
        self.is_distributed = self.gpu_world_size > 1
        if not self.is_distributed:
            self.gpu_local_rank = 0
            self.gpu_global_rank = 0
            self.cfg["multi_gpu"] = None
            return
        self.gpu_local_rank = int(os.getenv("LOCAL_RANK", "0"))
        self.gpu_global_rank = int(os.getenv("RANK", "0"))
        backend = os.getenv("WUJI_DIST_BACKEND", "nccl").lower()
        if backend not in DISTRIBUTED_BACKENDS:
            raise ValueError(f"WUJI_DIST_BACKEND must be one of {DISTRIBUTED_BACKENDS}, got {backend!r}.")
        self.cfg["multi_gpu"] = {
            "global_rank": self.gpu_global_rank,
            "local_rank": self.gpu_local_rank,
            "world_size": self.gpu_world_size,
            "backend": backend,
        }
        if self.device != f"cuda:{self.gpu_local_rank}":
            raise ValueError(
                f"Device '{self.device}' does not match expected device for local rank '{self.gpu_local_rank}'."
            )
        if self.gpu_local_rank >= self.gpu_world_size or self.gpu_global_rank >= self.gpu_world_size:
            raise ValueError(
                f"Ranks (local {self.gpu_local_rank}, global {self.gpu_global_rank}) must be below the world size"
                f" {self.gpu_world_size}."
            )
        torch.cuda.set_device(self.gpu_local_rank)
        torch.distributed.init_process_group(backend=backend, rank=self.gpu_global_rank, world_size=self.gpu_world_size)
        print(f"[WujiOnPolicyRunner] distributed backend {backend}, rank {self.gpu_global_rank}/{self.gpu_world_size}")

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
