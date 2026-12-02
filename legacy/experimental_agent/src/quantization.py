"""Hard quantizer Q_B and STE wrapper for discrete thickness levels.

Ported from ../automatic_d2nn_alphav/d2nn_capacity/quantization.py.

Levels are placed at k * h_max / 2^B for k = 0..2^B - 1, giving 2^B
distinct thickness levels covering [0, h_max * (2^B - 1) / 2^B]. The
rounding is non-cyclic (clamped to valid range) because the sin-
parameterised thickness with h_max = 1.25 * lambda_m does not cover a
full 2*pi phase period for typical optical materials (n < 1.8).

Apply Q_B / Q_B_ste to the learnable part h_learnable in [0, h_max]
only; the constant substrate offset h_base is added afterwards and is
not part of the level grid.
"""
from __future__ import annotations
import torch


def Q_B(t: torch.Tensor, B: int, t_max: float) -> torch.Tensor:
    """Quantize t to one of 2^B uniform levels in [0, t_max].

    The gradient through Q_B is identically zero (round has zero
    derivative); use Q_B_ste during training so the optimiser sees the
    same forward but a unit gradient on the backward pass.
    """
    if B < 1:
        raise ValueError(f"B must be >= 1, got {B}")
    levels = 2 ** B
    step = t_max / levels
    clipped = torch.clamp(t, 0.0, t_max)
    idx = torch.clamp(torch.round(clipped / step), 0, levels - 1)
    return idx * step


class _STEQuantize(torch.autograd.Function):
    @staticmethod
    def forward(ctx, t: torch.Tensor, B: int, t_max: float) -> torch.Tensor:
        return Q_B(t, B, t_max)

    @staticmethod
    def backward(ctx, grad_output):
        return grad_output, None, None


def Q_B_ste(t: torch.Tensor, B: int, t_max: float) -> torch.Tensor:
    """Forward = Q_B; backward = identity (straight-through estimator)."""
    return _STEQuantize.apply(t, B, t_max)
