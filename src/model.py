"""MT-OPMNet model architecture (paper Section IV).

A four-block 1-D CNN backbone with MaxPool, an optional Channel-Aware
Attention Module (CAAM, reduction=8), and two task-specific heads for OSNR
regression and modulation-format classification. Single-task baselines reuse
the same backbone so that the multi-task and single-task variants are
directly comparable (this module is the single source of truth for all
architectures used in the paper).
"""

import torch
import torch.nn as nn


class CAAM(nn.Module):
    """Channel-Aware Attention Module (paper Section IV-B).

    Squeeze-and-excitation channel attention with reduction ratio ``r``.
    """

    def __init__(self, channels: int, reduction: int = 8):
        super().__init__()
        mid = max(channels // reduction, 8)
        self.squeeze = nn.AdaptiveAvgPool1d(1)
        self.excitation = nn.Sequential(
            nn.Linear(channels, mid),
            nn.ReLU(inplace=True),
            nn.Linear(mid, channels),
            nn.Sigmoid(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, c, _ = x.size()
        w = self.squeeze(x).view(b, c)
        w = self.excitation(w).view(b, c, 1)
        return x * w


class ConvBlock(nn.Module):
    """1-D Conv block: Conv1D -> BatchNorm -> ReLU -> MaxPool(2).

    No dropout in the backbone (dropout is heads-only, per the paper).
    """

    def __init__(self, in_ch: int, out_ch: int, kernel: int = 5):
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv1d(in_ch, out_ch, kernel, padding=kernel // 2),
            nn.BatchNorm1d(out_ch),
            nn.ReLU(inplace=True),
            nn.MaxPool1d(kernel_size=2, stride=2),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.block(x)


class FeatureExtractor(nn.Module):
    """Shared 1-D CNN backbone (paper Table II) with optional CAAM.

    Four Conv blocks (1->32->64->128->256, kernel=5, MaxPool) followed by an
    optional CAAM and flattening. Output dimension is ``256 * (n_bins // 16)``.
    """

    def __init__(self, n_bins: int = 100, use_caam: bool = True,
                 caam_reduction: int = 8):
        super().__init__()
        self.use_caam = use_caam
        self.backbone = nn.Sequential(
            ConvBlock(1, 32, kernel=5),
            ConvBlock(32, 64, kernel=5),
            ConvBlock(64, 128, kernel=5),
            ConvBlock(128, 256, kernel=5),
        )
        if use_caam:
            self.caam = CAAM(256, reduction=caam_reduction)
        self.out_features = 256 * (n_bins // 16)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        features = self.backbone(x)
        if self.use_caam:
            features = self.caam(features)
        return features.view(features.size(0), -1)


def _make_head(in_features: int, out_features: int, dropout: float) -> nn.Sequential:
    """Two-layer task head: FC(128) -> FC(64) -> FC(out) with dropout."""
    return nn.Sequential(
        nn.Linear(in_features, 128),
        nn.ReLU(inplace=True),
        nn.Dropout(dropout),
        nn.Linear(128, 64),
        nn.ReLU(inplace=True),
        nn.Dropout(dropout),
        nn.Linear(64, out_features),
    )


def _init_weights(module: nn.Module):
    """Kaiming initialisation (paper Algorithm 1, line 1)."""
    for m in module.modules():
        if isinstance(m, nn.Conv1d):
            nn.init.kaiming_normal_(m.weight, mode="fan_out", nonlinearity="relu")
            if m.bias is not None:
                nn.init.zeros_(m.bias)
        elif isinstance(m, nn.BatchNorm1d):
            nn.init.ones_(m.weight)
            nn.init.zeros_(m.bias)
        elif isinstance(m, nn.Linear):
            nn.init.kaiming_normal_(m.weight, nonlinearity="relu")
            nn.init.zeros_(m.bias)


class MTOPMNet(nn.Module):
    """Multi-Task Optical Performance Monitoring Network (paper Section IV-A).

    Shared :class:`FeatureExtractor` with two heads: OSNR regression and MFI
    classification.

    Args:
        n_bins: Number of input histogram bins (100).
        n_classes: Number of modulation-format classes (5).
        use_caam: Whether to apply CAAM.
        caam_reduction: CAAM bottleneck reduction ratio (8).
        dropout: Dropout rate for the task heads (0.3).
    """

    def __init__(self, n_bins: int = 100, n_classes: int = 5,
                 use_caam: bool = True, caam_reduction: int = 8,
                 dropout: float = 0.3):
        super().__init__()
        self.use_caam = use_caam
        self.features = FeatureExtractor(n_bins, use_caam, caam_reduction)
        self.osnr_head = _make_head(self.features.out_features, 1, dropout)
        self.mfi_head = _make_head(self.features.out_features, n_classes, dropout)
        _init_weights(self)

    def forward(self, x: torch.Tensor):
        """Forward pass.

        Args:
            x: (batch, 1, n_bins).

        Returns:
            osnr: (batch, 1), mfi_logits: (batch, n_classes).
        """
        flat = self.features(x)
        return self.osnr_head(flat), self.mfi_head(flat)


class SingleTaskOSNR(nn.Module):
    """Single-task OSNR-regression baseline (ST-OSNR), same backbone."""

    def __init__(self, n_bins: int = 100, use_caam: bool = True,
                 caam_reduction: int = 8, dropout: float = 0.3):
        super().__init__()
        self.features = FeatureExtractor(n_bins, use_caam, caam_reduction)
        self.osnr_head = _make_head(self.features.out_features, 1, dropout)
        _init_weights(self)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.osnr_head(self.features(x))


class SingleTaskMFI(nn.Module):
    """Single-task MFI-classification baseline (ST-MFI), same backbone."""

    def __init__(self, n_bins: int = 100, n_classes: int = 5,
                 use_caam: bool = True, caam_reduction: int = 8,
                 dropout: float = 0.3):
        super().__init__()
        self.features = FeatureExtractor(n_bins, use_caam, caam_reduction)
        self.mfi_head = _make_head(self.features.out_features, n_classes, dropout)
        _init_weights(self)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.mfi_head(self.features(x))
