"""Unit tests of the SBS-VIX components on synthetic inputs and the paper's published parameters."""

import numpy as np
import pytest

from src.kolmogorov import LogGrid, propagate
from src.sbs_vix import (SbsParams, calibrate_theta, coupling_coefficients, model_futures, quadratic_zero,
                         terminal_polynomial)

K, L = 16.0, 13.0
DAYS = np.array([22, 51, 86, 114, 142, 177])
THETA = np.array([21.30, 21.51, 22.18, 22.30, 22.72, 23.12])  # Section 4.2
ETA = np.array([4.62, 5.05, 5.50, 5.78, 6.05, 6.11])  # Section 4.2


def test_theta_reproduces_futures_curve() -> None:
    breaks = DAYS / 365
    futures = np.array([20.05, 21.09, 21.95, 22.20, 22.57, 23.00])
    theta = calibrate_theta(K, 18.02, breaks, futures)
    assert np.allclose(model_futures(K, 18.02, breaks, theta), futures, atol=1e-10)
    assert np.allclose(theta, THETA, atol=0.1)  # Section 4.2 reports 21.30 ... 23.12


def test_terminal_polynomial_matches_paper() -> None:
    params = SbsParams(K, L, DAYS / 365, THETA, ETA)
    a0, a1, a2 = terminal_polynomial(params, 150 / 365, 30 / 365, 1e-10, 1e-10)
    assert a2 == pytest.approx(0.797, abs=2e-3)
    assert a1 == pytest.approx(10.81, abs=0.05)
    assert a0 == pytest.approx(-287.3, abs=0.3)
    assert quadratic_zero(np.array([a0, a1, a2]), L) == pytest.approx(13.38, abs=0.02)


def test_coupling_function_at_t0_matches_paper() -> None:
    params = SbsParams(K, L, DAYS / 365, THETA, ETA)
    _, coeffs = coupling_coefficients(params, 150, 30, 4, 365.0, 1e-10, 1e-10)
    assert quadratic_zero(coeffs[0], L) == pytest.approx(16.40, abs=0.05)
    assert coeffs[0][2] == pytest.approx(1.389, abs=0.005)


def test_density_conserves_mass_and_futures() -> None:
    grid = LogGrid(L, np.log(1e-3), np.log(5000), 1300)
    params = SbsParams(K, L, DAYS / 365, THETA, ETA)
    p = propagate(grid, grid.delta(18.02), params, 0.0, 22 * 4, 1 / (4 * 365))
    assert grid.h * p.sum() == pytest.approx(1.0, abs=1e-10)
    assert p.min() >= 0.0
    assert float(grid.mean_x(p)) == pytest.approx(model_futures(K, 18.02, params.breaks, THETA)[0], abs=0.02)
