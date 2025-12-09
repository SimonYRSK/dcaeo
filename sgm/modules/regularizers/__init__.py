from abc import abstractmethod
from typing import Any, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from ..utils.distributions import DiagonalGaussianDistribution
from .base import AbstractRegularizer


class DiagonalGaussianRegularizer(AbstractRegularizer):
    def __init__(self, sample: bool = True, kl_weight: float = 1.0):
        super().__init__()
        self.sample = sample
        self.kl_weight = kl_weight

    def get_trainable_parameters(self) -> Any:
        yield from ()

    def forward(self, z: torch.Tensor) -> Tuple[torch.Tensor, dict]:
        log = dict()
        posterior = DiagonalGaussianDistribution(z)
        if self.sample:
            z = posterior.sample()
        else:
            z = posterior.mode()
        kl_loss = posterior.kl()
        kl_loss = torch.mean(kl_loss)
        
        # 记录原始值和加权值
        log["kl_loss_raw"] = kl_loss.detach()  # 原始值用于记录
        log["kl_loss"] = kl_loss * self.kl_weight  # 加权值用于优化
        
        return z, log
