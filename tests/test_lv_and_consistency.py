"""Tests of the LV-VIX components (Appendix A.2), the polynomial scheme on a GBM and Procedure 1 on the SBS-VIX."""

import numpy as np
import pytest

from src.joint_pipeline import build_coupling, m_hat
from src.kolmogorov import LogGrid
from src.lv_coupling import terminal_curve
from src.lv_vix import StrikeGrid, interpolation_step, model_forward, nu_function, second_derivative_operator
from src.sbs_vix import SbsParams

K, L = 16.0, 13.0
DAYS = np.array([22, 51, 86, 114, 142, 177])
THETA = np.array([21.30, 21.51, 22.18, 22.30, 22.72, 23.12])  # Section 4.2
ETA = np.array([4.62, 5.05, 5.50, 5.78, 6.05, 6.11])  # Section 4.2


def test_fourth_order_second_derivative_is_exact_on_cubics() -> None:
    x = np.linspace(0.0, 10.0, 101)
    d2 = second_derivative_operator(x.size, x[1] - x[0])
    f = x**3 - 2 * x**2
    assert np.allclose((d2 @ f)[2:-2], 6 * x[2:-2] - 4, atol=1e-8)


def test_nu_function_is_nonnegative_and_grows_in_the_wing() -> None:
    c = np.array([0.2, 1.0, 1.0, 0.1, 0.8])
    nu = nu_function(np.array([5.0, 20.0, 40.0, 80.0]), c, 20.0)
    assert np.all(nu > 0) and nu[-1] > nu[-2] > nu[-3]


def test_interpolation_step_gives_convex_decreasing_prices_and_forward() -> None:
    x0, k, theta, tau = 20.0, 16.0, 22.0, 0.05
    grid = StrikeGrid.build(150.0, 1501)
    prev = np.maximum(x0 - grid.strikes, 0.0)
    nu = np.full(grid.strikes.size, 0.25)
    c = interpolation_step(grid, prev, x0, k, theta, 0.0, tau, nu)
    assert np.all(np.diff(c) < 1e-9)
    assert np.all(np.diff(c, 2)[5:-5] > -1e-8)
    assert c[0] == pytest.approx(model_forward(x0, k, theta, tau), abs=0.05)


def test_polynomial_projection_recovers_gbm_coupling_constant() -> None:
    """For a driftless GBM VIX the terminal curve is c x^2 with c = s^2 Theta/(e^{s^2 Theta}-1) (Section 2.3)."""
    s, theta_w = 0.7, 30 / 365
    x = np.linspace(0.5, 60.0, 3000)
    a0, a1, a2 = terminal_curve(0.0, np.array([20.0]), np.array([1.0]), lambda t, xs: s + 0 * xs, x, 150 / 365,
                                theta_w, 4, 365.0, 5.0, 40.0)
    assert a2 == pytest.approx(s * s * theta_w / np.expm1(s * s * theta_w), abs=1e-3)
    assert abs(a1) < 5e-3 and abs(a0) < 0.05


def test_procedure_1_on_exact_coupling_is_on_the_45_degree_line() -> None:
    """Above the zero of psi the floor is inactive, so m_hat(x_b) = x_b^2 (Section 4.3)."""
    params = SbsParams(K, L, DAYS / 365, THETA, ETA)
    coupling = build_coupling(params, 150, 30, 4, 365.0, 1e-10, 1e-10)
    grid = LogGrid(L, np.log(1e-3), np.log(1e6), 2000)
    levels = np.array([25.0, 40.0])
    m = m_hat(params, coupling, grid, levels, 60, 30, 8, 365.0)
    assert np.all(np.abs(m / levels**2 - 1) < 5e-3)
