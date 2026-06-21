"""Tests for the analytical signal/channel model and AAH generation."""

import numpy as np

from src.dataset import CONSTELLATIONS, generate_amplitude_histogram


EXPECTED_SIZES = {0: 4, 1: 8, 2: 16, 3: 32, 4: 64}


def test_constellation_sizes():
    for idx, size in EXPECTED_SIZES.items():
        pts = CONSTELLATIONS[idx]()
        assert len(pts) == size, f"format {idx}: got {len(pts)} points, want {size}"


def test_constellations_unit_average_power():
    for idx in CONSTELLATIONS:
        pts = CONSTELLATIONS[idx]()
        avg_power = np.mean(np.abs(pts) ** 2)
        assert abs(avg_power - 1.0) < 1e-9


def test_32qam_has_32_unique_points():
    pts = CONSTELLATIONS[3]()
    assert len(set(np.round(pts, 6))) == 32


_WDM = {
    "n_channels": 9, "channel_spacing_ghz": 50, "centre_wavelength_nm": 1550,
    "span_length_km": 80, "fibre_attenuation_db_per_km": 0.2,
    "fibre_dispersion_ps_per_nm_per_km": 17.0,
    "nonlinear_coefficient_per_w_per_km": 1.3, "edfa_noise_figure_db": 5.5,
    "reference_bandwidth_nm": 0.1, "laser_linewidth_khz": 100,
}


def test_aah_shape_and_normalisation():
    rng = np.random.default_rng(0)
    aah = generate_amplitude_histogram(
        mod_idx=2, osnr_db=20.0, n_symbols=4096, n_bins=100,
        symbol_rate_gbd=28, distance_km=1000, launch_power_dbm=0.0,
        wdm_cfg=_WDM, rng=rng,
    )
    assert aah.shape == (100,)
    assert aah.dtype == np.float32
    assert abs(aah.sum() - 1.0) < 1e-5
    assert (aah >= 0).all()


def test_aah_is_deterministic_given_seed():
    a = generate_amplitude_histogram(2, 20.0, 2048, 100, 28, 1000, 0.0,
                                     _WDM, np.random.default_rng(123))
    b = generate_amplitude_histogram(2, 20.0, 2048, 100, 28, 1000, 0.0,
                                     _WDM, np.random.default_rng(123))
    assert np.allclose(a, b)
