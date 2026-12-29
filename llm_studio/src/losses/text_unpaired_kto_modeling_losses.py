"""Unpaired Kahneman-Tversky optimization (https://arxiv.org/abs/2402.01306)."""

import math

import torch
import torch.distributed as dist
from torch import nn


class UnpairedKTOLoss(nn.Module):
    requires_reference_model = True

    def __init__(self, cfg):
        super().__init__()
        self.beta = cfg.training.beta
        self.desirable = cfg.training.desirable_weight
        self.undesirable = cfg.training.undesirable_weight
        for value in (self.beta, self.desirable, self.undesirable):
            if not math.isfinite(value) or value <= 0:
                raise ValueError("KTO beta and weights must be positive and finite.")

    @staticmethod
    @torch.no_grad()
    def estimate_kl(mismatched_logratios):
        # Reduce sums and counts before clamping, including uneven local batches.
        ratios = mismatched_logratios.float()
        stats = torch.stack((ratios.sum(), ratios.new_tensor(ratios.numel())))
        if dist.is_available() and dist.is_initialized():
            dist.all_reduce(stats)
        return (stats[0] / stats[1]).clamp_min(0)

    def forward(self, policy_logps, reference_logps, mismatched_logratios, desirable):
        if desirable.dtype != torch.bool or desirable.shape != policy_logps.shape:
            raise ValueError("Expected one boolean KTO label per completion.")
        kl = self.estimate_kl(mismatched_logratios)
        ratios = policy_logps.float() - reference_logps.detach().float()
        margin = self.beta * (ratios - kl)
        weights = torch.where(desirable, self.desirable, self.undesirable)
        losses = weights * torch.sigmoid(torch.where(desirable, -margin, margin))
        return losses, kl, margin.detach()


class Losses:
    @staticmethod
    def names():
        return ("UnpairedKTOLoss",)

    @staticmethod
    def get(name):
        if name != "UnpairedKTOLoss":
            raise ValueError(f"Unknown unpaired KTO loss: {name}")
        return UnpairedKTOLoss
