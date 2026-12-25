# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Wuji Technology Co., Ltd.

"""Softplus-parameterized Gaussian policy output."""

from __future__ import annotations

import math

import torch
import torch.nn.functional as F
from rsl_rl.modules import HeteroscedasticGaussianDistribution
from torch.distributions import Normal


class SoftplusGaussianDistribution(HeteroscedasticGaussianDistribution):
    """MLP output ``[..., 2, output_dim]`` = mean, raw scale; the softplus floor keeps gradients, unlike a clamp."""

    def __init__(self, output_dim: int, init_std: float = 0.5, min_std: float = 0.01) -> None:
        target_softplus = max(init_std - min_std, 1e-6)
        init_bias = math.log(math.exp(target_softplus) - 1.0)
        super().__init__(output_dim, init_bias, std_type="scalar")
        self._min_std = min_std

    def update(self, mlp_output: torch.Tensor) -> None:
        mean, scale_raw = torch.unbind(mlp_output, dim=-2)
        std = F.softplus(scale_raw) + self._min_std
        self._distribution = Normal(mean, std)


__all__ = ["SoftplusGaussianDistribution"]
