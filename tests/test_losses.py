"""Tests for the loss functions."""

import torch

from src.losses import FocalLoss, UncertaintyWeightedLoss


def test_focal_reduces_to_cross_entropy_at_gamma_zero():
    torch.manual_seed(0)
    logits = torch.randn(16, 5)
    targets = torch.randint(0, 5, (16,))
    focal = FocalLoss(gamma=0.0)(logits, targets)
    ce = torch.nn.functional.cross_entropy(logits, targets)
    assert torch.allclose(focal, ce, atol=1e-6)


def test_focal_is_nonnegative():
    logits = torch.randn(16, 5)
    targets = torch.randint(0, 5, (16,))
    assert FocalLoss(gamma=2.0)(logits, targets).item() >= 0.0


def test_uncertainty_weighting_returns_scalar_with_grad():
    uw = UncertaintyWeightedLoss()
    l1 = torch.tensor(1.0, requires_grad=True)
    l2 = torch.tensor(2.0, requires_grad=True)
    out = uw(l1, l2)
    assert out.dim() == 0
    out.backward()
    assert uw.log_var_osnr.grad is not None
    assert uw.log_var_mfi.grad is not None


def test_uncertainty_weighting_equal_at_init():
    """At init (log_var=0) the weights are 1 and the penalty term is 0."""
    uw = UncertaintyWeightedLoss()
    l1 = torch.tensor(3.0)
    l2 = torch.tensor(5.0)
    out = uw(l1, l2)
    assert torch.allclose(out, l1 + l2)
