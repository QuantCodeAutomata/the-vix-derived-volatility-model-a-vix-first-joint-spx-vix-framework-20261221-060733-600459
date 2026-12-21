"""Tests for the polynomial-projection recovery of the Heston coupling function."""

import numpy as np

from src.config import EXP2_ETA, EXP2_KAPPA, EXP2_THETA, EXP2_X_MAX, EXP2_XI
from src.heston_vdv import (exact_coupling_coefficients, heston_B, heston_vix_diffusion,
                            heston_vix_drift)
from src.poly_projection import (feynman_kac_integrated_moment, terminal_polynomial_from_projection,
                                 weighted_polynomial_fit)


def test_exact_coefficients() -> None:
    """Exact coefficients match the values of Section 2.8."""
    a0, a1, a2 = exact_coupling_coefficients(EXP2_KAPPA, EXP2_ETA, EXP2_THETA)
    assert abs(a2 - 1.084443) < 2e-6
    assert a1 == 0.0
    assert abs(a0 - (-0.003378)) < 2e-6
    b = heston_B(EXP2_KAPPA, EXP2_THETA)
    assert abs(a2 * b - 1.0) < 1e-14


def test_drift_diffusion_match_ito() -> None:
    """mu and sigma equal Ito's formula for X = f(v) = sqrt(B v + eta (1 - B)) with finite-difference derivatives."""
    b = heston_B(EXP2_KAPPA, EXP2_THETA)

    def f(v: np.ndarray) -> np.ndarray:
        return np.sqrt(b * v + EXP2_ETA * (1.0 - b))

    v = np.array([0.01, 0.04, 0.09, 0.25])
    h = 1e-5
    f1 = (f(v + h) - f(v - h)) / (2 * h)
    f2 = (f(v + h) - 2 * f(v) + f(v - h)) / h**2
    mu_ito = f1 * EXP2_KAPPA * (EXP2_ETA - v) + 0.5 * f2 * EXP2_XI**2 * v
    sig_ito = f1 * EXP2_XI * np.sqrt(v)
    x = f(v)
    np.testing.assert_allclose(heston_vix_drift(x, EXP2_KAPPA, EXP2_ETA, EXP2_XI, EXP2_THETA), mu_ito, rtol=1e-5)
    np.testing.assert_allclose(heston_vix_diffusion(x, EXP2_KAPPA, EXP2_ETA, EXP2_XI, EXP2_THETA), sig_ito, rtol=1e-6)
    x_min = np.sqrt(EXP2_ETA * (1 - b))
    assert heston_vix_diffusion(np.array([x_min]), EXP2_KAPPA, EXP2_ETA, EXP2_XI, EXP2_THETA)[0] == 0.0


def test_gbm_integrated_moments() -> None:
    """Driftless GBM: W^1 = Theta x and W^2 = x^2 (e^{s^2 Theta} - 1) / s^2."""
    s, theta = 0.5, 0.25
    x = np.linspace(0.05, 6.0, 1500)
    mu = lambda t, y: np.zeros_like(y)  # noqa: E731
    sigma = lambda t, y: s * y  # noqa: E731
    inner = (x > 0.5) & (x < 2.5)
    w1 = feynman_kac_integrated_moment(mu, sigma, 1, x, 0.0, theta, 50)
    w2 = feynman_kac_integrated_moment(mu, sigma, 2, x, 0.0, theta, 50)
    np.testing.assert_allclose(w1[inner], theta * x[inner], rtol=1e-4)
    np.testing.assert_allclose(w2[inner], x[inner] ** 2 * (np.exp(s**2 * theta) - 1) / s**2, rtol=1e-3)


def test_time_dependent_drift() -> None:
    """Deterministic growth dX = r(t) X dt with r(t) = 0.5 + t: W^1 = x int_0^T exp(R(u)) du."""
    theta = 1.0
    x = np.linspace(0.5, 3.0, 800)
    mu = lambda t, y: (0.5 + t) * y  # noqa: E731
    sigma = lambda t, y: np.zeros_like(y)  # noqa: E731
    u = np.linspace(0.0, theta, 200001)
    expected_factor = np.trapz(np.exp(0.5 * u + 0.5 * u**2), u)
    w1 = feynman_kac_integrated_moment(mu, sigma, 1, x, 0.0, theta, 100)
    np.testing.assert_allclose(w1[:600], expected_factor * x[:600], rtol=1e-4)


def test_weighted_fit_recovers_quadratic() -> None:
    """A quadratic is reproduced exactly on any range, on uniform and non-uniform grids."""
    x = np.sort(np.concatenate([np.linspace(0.05, 1.0, 200), np.linspace(1.0, 3.0, 50)[1:]]))
    values = 0.3 - 1.2 * x + 2.5 * x**2
    np.testing.assert_allclose(weighted_polynomial_fit(x, values, 2), [0.3, -1.2, 2.5], atol=1e-9)
    np.testing.assert_allclose(weighted_polynomial_fit(x, values, 2, 0.2, 2.0), [0.3, -1.2, 2.5], atol=1e-9)
    np.testing.assert_allclose(weighted_polynomial_fit(x, 4.0 + 0 * x, 0), [4.0], atol=1e-12)


def test_end_to_end_heston_recovery_small_grid() -> None:
    """Small-grid recovery of the Heston coupling coefficients."""
    b = heston_B(EXP2_KAPPA, EXP2_THETA)
    x = np.linspace(np.sqrt(EXP2_ETA * (1 - b)), EXP2_X_MAX, 600)
    mu = lambda t, y: heston_vix_drift(y, EXP2_KAPPA, EXP2_ETA, EXP2_XI, EXP2_THETA)  # noqa: E731
    sigma = lambda t, y: heston_vix_diffusion(y, EXP2_KAPPA, EXP2_ETA, EXP2_XI, EXP2_THETA)  # noqa: E731
    a = terminal_polynomial_from_projection(mu, sigma, x, 0.0, EXP2_THETA, 40, 2, None, 0.6)
    a0, a1, a2 = exact_coupling_coefficients(EXP2_KAPPA, EXP2_ETA, EXP2_THETA)
    assert abs(a[2] / a2 - 1) < 1e-3
    assert abs(a[0] - a0) < 1e-4
    assert abs(a[1]) < 1e-3
