from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class MarginSoftmaxLoss(nn.Module):
    """Additive margin softmax (AM-Softmax) for classification."""

    def __init__(self, margin: float = 0.35, scale: float = 30.0):
        super().__init__()
        self.margin = margin
        self.scale = scale

    def forward(self, logits: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
        one_hot = F.one_hot(labels, num_classes=logits.size(1)).float()
        margin_logits = logits - one_hot * self.margin
        scaled = margin_logits * self.scale
        return F.cross_entropy(scaled, labels)
