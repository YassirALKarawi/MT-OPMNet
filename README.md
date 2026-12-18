# MT-OPMNet

**Attention-Enhanced Multi-Task Deep Learning for Joint OSNR Estimation and Modulation Format Recognition in Elastic Optical Networks**

[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Python 3.9+](https://img.shields.io/badge/Python-3.9%2B-blue.svg)](https://www.python.org/)
[![PyTorch 2.0+](https://img.shields.io/badge/PyTorch-2.0%2B-ee4c2c.svg)](https://pytorch.org/)
[![Paper: IET Networks 2026](https://img.shields.io/badge/paper-IET%20Networks%202026-00629B.svg)](https://doi.org/10.1049/ntw2.70038)

> **Paper:** published in *IET Networks*, vol. 15, no. 1, e70038, 2026 (open access). DOI: [10.1049/ntw2.70038](https://doi.org/10.1049/ntw2.70038)

---

## Overview

MT-OPMNet is a multi-task deep learning framework for **Optical Performance Monitoring (OPM)** in elastic optical networks. It jointly performs:

- **OSNR Estimation** — accurate regression of Optical Signal-to-Noise Ratio from amplitude histograms.
- **Modulation Format Identification (MFI)** — classification of modulation formats (QPSK, 8QAM, 16QAM, 32QAM, 64QAM).

The architecture leverages a **shared 1-D CNN backbone** with task-specific heads, enhanced by a **Channel-Aware Attention Module (CAAM)** and trained with **homoscedastic uncertainty weighting** for automatic task balancing.

### End-to-End Pipeline

<p align="center">
  <img src="figures/system_overview.svg" alt="MT-OPMNet System Overview" width="100%">
</p>

## Key Features

| Feature | Description |
|---|---|
| **Multi-Task Learning** | Shared feature extraction with OSNR regression and MFI classification heads |
| **CAAM** | Channel-Aware Attention Module for adaptive feature recalibration |
| **Uncertainty Weighting** | Learnable homoscedastic uncertainty parameters for automatic loss balancing |
| **Focal Loss** | Addresses class imbalance in modulation format classification |
| **Complex I/Q Signal Model** | Realistic baseband simulation with proper constellation geometries |
| **Cosine Annealing** | Learning rate scheduling for stable convergence |

---

## Architecture

<p align="center">
  <img src="figures/architecture.svg" alt="MT-OPMNet Architecture" width="580">
</p>

### Channel-Aware Attention Module (CAAM)

<p align="center">
  <img src="figures/caam_module.svg" alt="CAAM Module" width="700">
</p>

### Multi-Task Loss with Uncertainty Weighting

<p align="center">
  <img src="figures/multi_task_loss.svg" alt="Multi-Task Loss" width="700">
</p>

### Training Pipeline

<p align="center">
  <img src="figures/training_pipeline.svg" alt="Training Pipeline" width="100%">
</p>

---

## Signal Processing

### Supported Modulation Formats

<p align="center">
  <img src="figures/constellations.svg" alt="Modulation Format Constellations" width="100%">
</p>

| Index | Format | Symbols | Description |
|:---:|---|:---:|---|
| 0 | **QPSK** | 4 | Quadrature Phase-Shift Keying |
| 1 | **8QAM** | 8 | 8-Quadrature Amplitude Modulation |
| 2 | **16QAM** | 16 | 16-Quadrature Amplitude Modulation |
| 3 | **32QAM** | 32 | 32-Quadrature Amplitude Modulation |
| 4 | **64QAM** | 64 | 64-Quadrature Amplitude Modulation |

### Amplitude Histogram (AAH) Generation

<p align="center">
  <img src="figures/signal_processing.svg" alt="Signal Processing Pipeline" width="100%">
</p>

### AAH Examples at OSNR = 20 dB

<p align="center">
  <img src="figures/results_aah_examples.svg" alt="AAH Examples" width="100%">
</p>

### AAH Sensitivity to OSNR (16-QAM)

<p align="center">
  <img src="figures/results_aah_osnr.svg" alt="AAH OSNR Evolution" width="100%">
</p>

### Dataset Sample Distribution

<p align="center">
  <img src="figures/results_dataset_distribution.svg" alt="Dataset Distribution" width="100%">
</p>

---

## Project Structure

```
MT-OPMNet/
├── configs/
│   └── default.json          # Training and model hyperparameters
├── src/
│   ├── __init__.py
│   ├── model.py              # Architecture: backbone, CAAM, MT-OPMNet + single-task baselines
│   ├── dataset.py            # Analytical WDM channel model + AAH dataset generation
│   ├── losses.py             # Focal loss and uncertainty-weighted loss
│   ├── trainer.py            # Training loop with early stopping
│   ├── evaluate.py           # Evaluation metrics and reporting
│   └── utils.py              # Configuration loading and helpers
├── tests/                    # pytest unit tests (model, signal model, losses)
├── scripts/                  # Figure export helpers
├── figures/                  # Architecture diagrams and result plots
├── results/                  # Training results and metrics
├── .github/workflows/        # Continuous integration (pytest)
├── main.py                   # Main entry point
├── requirements.txt          # Python dependencies
├── pyproject.toml            # Package metadata and build configuration
├── setup.py                  # setuptools shim
├── CITATION.cff              # Citation metadata
├── CONTRIBUTING.md           # Contribution guidelines
├── LICENSE                   # MIT License
└── README.md
```

## Installation

```bash
# Clone the repository
git clone https://github.com/YassirALKarawi/MT-OPMNet.git
cd MT-OPMNet

# Create a virtual environment (recommended)
python -m venv .venv
source .venv/bin/activate  # Linux/macOS
# .venv\Scripts\activate   # Windows

# Install dependencies
pip install -r requirements.txt

# Or install as a package
pip install -e .
```

## Quick Start

### Training

```bash
# Train with default configuration
python main.py --mode train

# Train with custom config
python main.py --mode train --config configs/default.json

# Fast training mode (fewer epochs, for testing)
python main.py --mode train --fast

# Ablation: train without CAAM module
python main.py --mode full --no-caam
```

### Evaluation

```bash
# Evaluate a trained model
python main.py --mode eval --checkpoint results/best_model.pt
```

### Full Pipeline (train + evaluate)

```bash
python main.py --mode full
```

## Tests

Unit tests cover the model (output shapes, parameter count, CAAM toggle),
the signal model (constellation sizes and unit-power normalisation, AAH
shape and normalisation), and the loss functions:

```bash
pip install -e ".[dev]"
pytest -q
```

Continuous integration runs the test suite on every push (see
`.github/workflows/ci.yml`).

## Configuration

All hyperparameters are defined in `configs/default.json`:

```json
{
    "dataset": {
        "n_symbols": 4096,
        "n_bins": 100,
        "n_realisations": 5,
        "seed": 42,
        "train_ratio": 0.70,
        "val_ratio": 0.15,
        "osnr_range": [10.0, 30.0],
        "osnr_step": 2.0,
        "modulation_formats": ["QPSK", "8QAM", "16QAM", "32QAM", "64QAM"],
        "symbol_rates_gbd": [28, 64],
        "launch_powers_dbm": [-2, 0, 2, 3, 4],
        "distances_km": [500, 1000, 1500, 2000, 2500, 3000],
        "augmentation_std": 0.01
    },
    "wdm": {
        "n_channels": 9,
        "channel_spacing_ghz": 50,
        "centre_wavelength_nm": 1550,
        "span_length_km": 80,
        "fibre_attenuation_db_per_km": 0.2,
        "fibre_dispersion_ps_per_nm_per_km": 17.0,
        "nonlinear_coefficient_per_w_per_km": 1.3,
        "edfa_noise_figure_db": 5.5,
        "reference_bandwidth_nm": 0.1,
        "laser_linewidth_khz": 100
    },
    "model": {
        "n_classes": 5,
        "use_caam": true,
        "caam_reduction": 8
    },
    "training": {
        "batch_size": 128,
        "max_epochs": 200,
        "patience": 20,
        "lr": 1e-3,
        "lr_min": 1e-5,
        "focal_gamma": 2.0,
        "dropout": 0.3,
        "use_uncertainty_weighting": true
    }
}
```

### Key Parameters

| Parameter | Description | Default |
|---|---|---|
| `n_symbols` | Symbols per AAH realisation | 4,096 |
| `n_bins` | Number of amplitude histogram bins | 100 |
| `n_realisations` | Monte Carlo realisations per configuration | 5 |
| `osnr_range` | OSNR sweep range (dB) | [10, 30] |
| `n_channels` | WDM channel count | 9 |
| `caam_reduction` | CAAM bottleneck reduction ratio | 8 |
| `batch_size` | Training batch size | 128 |
| `focal_gamma` | Focal loss focusing parameter | 2.0 |
| `dropout` | Dropout rate in task heads | 0.3 |
| `use_uncertainty_weighting` | Adaptive multi-task loss balancing | `true` |
| `patience` | Early stopping patience (epochs) | 20 |

## Results

Performance summary at 28 GBd (paper Tables III–VI):

| Metric | MT-OPMNet | No CAAM | ST-OSNR |
|---|:---:|:---:|:---:|
| **OSNR RMSE** | **0.85 dB** | 1.10 dB | 0.99 dB |
| **OSNR MAE** | **0.68 dB** | 0.86 dB | 0.77 dB |
| **MFI Accuracy** | **98.1%** | 98.1% | — |
| **Parameters** | **0.64M** | 0.61M | 0.42M |
| **Latency (B=128)** | **0.61 ms** | — | — |

### Training Convergence

<p align="center">
  <img src="figures/results_training_curves.svg" alt="Training Curves" width="100%">
</p>

### OSNR Estimation

<p align="center">
  <img src="figures/results_osnr_scatter.svg" alt="OSNR Scatter Plot" width="48%">
  <img src="figures/results_error_distribution.svg" alt="OSNR Error Distribution" width="48%">
</p>

### Per-Format OSNR RMSE

<p align="center">
  <img src="figures/results_performat_rmse.svg" alt="Per-Format RMSE" width="100%">
</p>

### OSNR RMSE Heatmap (Format × OSNR Range)

<p align="center">
  <img src="figures/results_osnr_heatmap.svg" alt="OSNR Heatmap" width="100%">
</p>

### OSNR RMSE vs. Transmission Distance

<p align="center">
  <img src="figures/results_rmse_vs_distance.svg" alt="RMSE vs Distance" width="100%">
</p>

### MFI Accuracy vs. OSNR

<p align="center">
  <img src="figures/results_mfi_vs_osnr.svg" alt="MFI vs OSNR" width="100%">
</p>

### Confusion Matrix &amp; Top Misclassifications

<p align="center">
  <img src="figures/results_confusion_matrix.svg" alt="Confusion Matrix" width="46%">
  <img src="figures/results_top_confusions.svg" alt="Top Misclassifications" width="50%">
</p>

### Ablation Study &amp; Waterfall

<p align="center">
  <img src="figures/results_ablation.svg" alt="Ablation Study" width="100%">
</p>

<p align="center">
  <img src="figures/results_ablation_waterfall.svg" alt="Ablation Waterfall" width="100%">
</p>

### CDF of OSNR Errors

<p align="center">
  <img src="figures/results_cdf.svg" alt="CDF of Errors" width="48%">
  <img src="figures/results_latency.svg" alt="Latency vs Batch Size" width="48%">
</p>

### Distance × Launch Power Heatmap (16-QAM)

<p align="center">
  <img src="figures/results_dist_power_heatmap.svg" alt="Distance Power Heatmap" width="100%">
</p>

### OSNR Residual vs. Distance

<p align="center">
  <img src="figures/results_residual_distance.svg" alt="Residual vs Distance" width="100%">
</p>

### Cross-Symbol-Rate Generalisation

<p align="center">
  <img src="figures/results_cross_rate.svg" alt="Cross-Rate Study" width="100%">
</p>

### CAAM Attention Weights &amp; Bin Saliency

<p align="center">
  <img src="figures/results_attention_saliency.svg" alt="Attention and Saliency" width="100%">
</p>

### Learned Task Weights

<p align="center">
  <img src="figures/results_task_weights.svg" alt="Task Weight Evolution" width="100%">
</p>

### Multi-Metric Model Comparison

<p align="center">
  <img src="figures/results_radar_comparison.svg" alt="Radar Comparison" width="550">
</p>

### Computational Profile

<p align="center">
  <img src="figures/results_params_breakdown.svg" alt="Parameters and MACs" width="100%">
</p>

## Citation

**[Software v1.0.1 on Zenodo](https://doi.org/10.5281/zenodo.25399682)** · [GitHub release](https://github.com/YassirALKarawi/MT-OPMNet/releases/tag/v1.0.1) · [Research record](https://yassiralkarawi.github.io/publications.html#software-mt-opmnet)

Journal article · [MT-OPMNet: Attention-Enhanced Multi-Task Deep Learning for Joint OSNR Estimation and Modulation Format Recognition in Elastic Optical Networks](https://doi.org/10.1049/ntw2.70038)

[Article and full text](https://yassiralkarawi.github.io/research/mt-opmnet-deep-learning-optical-monitoring.html) · [BibTeX](https://yassiralkarawi.github.io/research/mt-opmnet-deep-learning-optical-monitoring.bib) · [RIS](https://yassiralkarawi.github.io/research/mt-opmnet-deep-learning-optical-monitoring.ris) · [Software metadata](CITATION.cff)

For the published results, cite the article separately.

```bibtex
@article{alkarawi2026mtopmnet,
  title   = {MT-OPMNet: Attention-Enhanced Multi-Task Deep Learning for Joint
             OSNR Estimation and Modulation Format Recognition in Elastic
             Optical Networks},
  author  = {Al-Karawi, Yassir and Jasim, Ahmed M. and Alhumaima, Raad S. and
             Al-Raweshidy, Hamed S.},
  journal = {IET Networks},
  volume  = {15},
  number  = {1},
  pages   = {e70038},
  year    = {2026},
  doi     = {10.1049/ntw2.70038}
}
```


## License

This project is licensed under the MIT License — see [LICENSE](LICENSE) for details.

## Authors

- **Yassir Ameen Ahmed Al-Karawi** — University of Diyala, Iraq
- **Raad S. Alhumaima** — University of Diyala / Al-Imam Al-Sadiq University, Iraq
- **Hamed Al-Raweshidy** — Brunel University London, United Kingdom

