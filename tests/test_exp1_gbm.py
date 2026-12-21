"""Tests for the GBM-driven VDV model on small synthetic runs."""

import numpy as np
import pytest

from src.vdv_gbm import (gbm_coupling_constant, reconstructed_vix, rescale_to_forward,
                         simulate_gbm_vdv, spx_implied_vols, vix_implied_vols)

SIGMA, THETA = 0.7, 1 / 12
MATS = (8 / 12, 9 / 12, 10 / 12)
N_PATHS, N_STEPS = 4000, 60


@pytest.fixture(scope="module")
def sims() -> dict[float, dict[float, tuple[np.ndarray, np.ndarray]]]:
    return {rho: simulate_gbm_vdv(rho, n_paths=N_PATHS, n_steps=N_STEPS, seed=1, maturities=MATS)
            for rho in (-0.6, 0.0)}


def test_coupling_constant_value() -> None:
    assert gbm_coupling_constant(SIGMA, THETA) == pytest.approx(0.98, abs=0.01)


def test_consistency_identity() -> None:
    c = gbm_coupling_constant(SIGMA, THETA)
    a = SIGMA**2 * THETA
    assert c * np.expm1(a) / a == pytest.approx(1.0, abs=1e-12)


def test_rescale_gives_exact_mean() -> None:
    x = np.random.default_rng(0).lognormal(size=500)
    assert np.mean(rescale_to_forward(x, 20.0)) == pytest.approx(20.0, abs=1e-12)


def test_reconstructed_vix_equals_x(sims) -> None:
    x = sims[0.0][MATS[0]][0]
    np.testing.assert_allclose(reconstructed_vix(x, SIGMA, THETA), x, rtol=1e-12)


def test_vix_iv_flat_near_sigma(sims) -> None:
    mny = (0.7, 0.85, 1.0, 1.2, 1.4)
    iv_x, iv_xt, exact = vix_implied_vols(sims[0.0][MATS[1]][0], MATS[1], mny)
    assert np.all(np.isfinite(iv_x))
    assert np.max(np.abs(iv_x - SIGMA)) < 0.04
    np.testing.assert_allclose(iv_x, iv_xt, atol=1e-6)
    np.testing.assert_allclose(exact, SIGMA, atol=1e-6)


def test_spx_skew_monotone_in_rho(sims) -> None:
    mny = (0.8, 1.0, 1.2)
    iv_neg = spx_implied_vols(sims[-0.6][MATS[0]][1], MATS[0], mny)
    iv_zero = spx_implied_vols(sims[0.0][MATS[0]][1], MATS[0], mny)
    assert iv_neg[0] - iv_neg[1] > iv_zero[0] - iv_zero[1]
    assert iv_neg[0] > iv_zero[0]


def test_spx_implied_vols_finite_and_plausible(sims) -> None:
    iv = spx_implied_vols(sims[-0.6][MATS[2]][1], MATS[2], (0.9, 1.0, 1.1))
    assert np.all(np.isfinite(iv))
    assert np.all((iv > 0.1) & (iv < 0.4))


def test_deep_otm_does_not_raise(sims) -> None:
    iv = spx_implied_vols(sims[0.0][MATS[0]][1], MATS[0], (5.0, 10.0))
    assert iv.shape == (2,)
