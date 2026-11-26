"""Fixes for the two v2 training defects found in the 2026-11-19 terminal audit.

Defect 1 (KL NaN): pad action columns carry -inf logits; F.kl_div computes
target * (log target - input) which is 0 * -inf = NaN for zero-probability
pads. The NaN is value-only (gradients for pad columns are -t_prob = 0), so
v2 trained healthy CE while every logged kl/loss was NaN.

Defect 2 (export stuck at epoch 1): best-checkpoint selection compared
NaN < NaN which is always False, so best_state froze at epoch 1 and the
exported student.bin was the epoch-1 weights. v2's online eval therefore
tested a nearly-untrained student.

This module provides a zero-safe, legal-masked KL and a finite-metric
checkpoint policy. The exported weights are always the final epoch.
"""
from __future__ import annotations

import math

LOG_EPS = 1e-12


def legal_action_mask(torch, num_actions, width):
    """[B, A] bool mask of real (non-pad) action columns: column < num_actions."""
    arange = torch.arange(width, device=num_actions.device).unsqueeze(0)
    return arange < num_actions.unsqueeze(1)


def masked_kl_div(F, s_logits, t_logits, legal):
    """Zero-safe KL(official || student) averaged over the batch.

    Mirrors F.kl_div(..., reduction="batchmean") restricted to legal columns;
    identical gradients, finite values.
    """
    import torch
    neg = float("-inf")
    s = s_logits.masked_fill(~legal, neg)
    t = t_logits.masked_fill(~legal, neg)
    s_log = F.log_softmax(s, dim=-1)
    t_prob = F.softmax(t, dim=-1)
    log_ratio = t_prob.clamp_min(LOG_EPS).log() - s_log
    terms = torch.where(legal, t_prob * log_ratio, torch.zeros_like(t_prob))
    return terms.sum(dim=-1).mean()


def finite_or_raise(name: str, value: float) -> float:
    if not math.isfinite(value):
        raise RuntimeError(f"{name} is not finite: {value}")
    return value


class FiniteHistory:
    """Epoch metric log that refuses NaN instead of silently poisoning
    best-checkpoint selection."""

    def __init__(self):
        self.rows = []

    def add(self, **rec) -> dict:
        for key, value in rec.items():
            if isinstance(value, float):
                finite_or_raise(key, value)
        self.rows.append(rec)
        return rec
