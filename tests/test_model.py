"""Tests for the MT-OPMNet architecture."""

import torch

from src.model import MTOPMNet, SingleTaskOSNR, SingleTaskMFI, FeatureExtractor


def test_forward_shapes():
    model = MTOPMNet(n_bins=100, n_classes=5)
    x = torch.randn(8, 1, 100)
    osnr, logits = model(x)
    assert osnr.shape == (8, 1)
    assert logits.shape == (8, 5)


def test_caam_toggle_changes_param_count():
    with_caam = sum(p.numel() for p in MTOPMNet(use_caam=True).parameters())
    without = sum(p.numel() for p in MTOPMNet(use_caam=False).parameters())
    assert with_caam > without  # CAAM adds parameters


def test_feature_dim_matches_bins():
    fe = FeatureExtractor(n_bins=100, use_caam=False)
    assert fe.out_features == 256 * (100 // 16)
    x = torch.randn(4, 1, 100)
    assert fe(x).shape == (4, fe.out_features)


def test_single_task_baselines():
    x = torch.randn(4, 1, 100)
    assert SingleTaskOSNR()(x).shape == (4, 1)
    assert SingleTaskMFI(n_classes=5)(x).shape == (4, 5)


def test_param_count_reasonable():
    n = sum(p.numel() for p in MTOPMNet().parameters())
    # Paper reports ~0.64M parameters for the full model.
    assert 0.4e6 < n < 1.0e6


def test_backward_pass_runs():
    model = MTOPMNet()
    osnr, logits = model(torch.randn(4, 1, 100))
    (osnr.mean() + logits.mean()).backward()
    grads = [p.grad for p in model.parameters() if p.requires_grad]
    assert any(g is not None and torch.isfinite(g).all() for g in grads)
