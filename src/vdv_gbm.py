"""GBM-driven VDV model (paper Section 2.3).

The VIX proxy X is a driftless geometric Brownian motion, dX = sigma X dW^X, and
the SPX instantaneous variance is v_t = psi(X_t) with the analytic consistent
coupling psi(x) = c x^2. Since E[X_{t+u}^2 | X_t] = X_t^2 exp(sigma^2 u), the
VIX-consistency condition
    X_t^2 = (1/Theta) E[int_t^{t+Theta} psi(X_u) du | F_t]
is solved by c = sigma^2 Theta / (exp(sigma^2 Theta) - 1).
Units: X is in percentage points, v in squared percentage points, so the SPX
instantaneous variance is v / 1e4.
"""

import numpy as np

from src.black import black_call, implied_vol
from src.config import (EXP1_HORIZON, EXP1_N_PATHS_RUN, EXP1_N_STEPS, EXP1_MATURITIES,
                        EXP1_S0, EXP1_SIGMA, EXP1_THETA, EXP1_X0, SEED)

PCT_SQ_TO_DECIMAL_VAR = 1e4


def growth_factor(sigma: float, theta: float) -> float:
    """Return (exp(sigma^2 Theta) - 1) / (sigma^2 Theta) = (1/Theta) int_0^Theta e^{sigma^2 u} du."""
    a = sigma**2 * theta
    return float(np.expm1(a) / a)


def gbm_coupling_constant(sigma: float = EXP1_SIGMA, theta: float = EXP1_THETA) -> float:
    """Analytic coupling constant c in psi(x) = c x^2 (inverse of the growth factor)."""
    return 1.0 / growth_factor(sigma, theta)


def reconstructed_vix(x_t: np.ndarray, sigma: float = EXP1_SIGMA,
                      theta: float = EXP1_THETA) -> np.ndarray:
    """VIX reconstructed from the variance coupling: sqrt((1/Theta) E[int v du | X_t]).

    With v = c X^2 the conditional expectation is c X_t^2 times the growth factor,
    which equals X_t^2 when c is the consistent constant.
    """
    c = gbm_coupling_constant(sigma, theta)
    return np.sqrt(c * np.asarray(x_t, float) ** 2 * growth_factor(sigma, theta))


def simulate_gbm_vdv(rho: float, n_paths: int = EXP1_N_PATHS_RUN, n_steps: int = EXP1_N_STEPS,
                     seed: int = SEED, maturities: tuple[float, ...] = EXP1_MATURITIES,
                     sigma: float = EXP1_SIGMA, theta: float = EXP1_THETA,
                     x0: float = EXP1_X0, s0: float = EXP1_S0,
                     horizon: float = EXP1_HORIZON) -> dict[float, tuple[np.ndarray, np.ndarray]]:
    """Simulate (X_T, S_T) at the given maturities by an Euler scheme for log S, exact for X.

    Only the current state is kept; samples are recorded at grid steps matching
    the maturities. The same seed yields the same Z1 (driver of X) for every rho.

    Returns:
        dict mapping maturity -> (X_T samples, S_T samples), each of length n_paths.
    """
    dt = horizon / n_steps
    steps = {T: int(round(T / dt)) for T in maturities}
    for T, k in steps.items():
        if abs(k * dt - T) > 1e-9:
            raise ValueError(f"maturity {T} is not on the time grid")
    c = gbm_coupling_constant(sigma, theta)
    rng = np.random.default_rng(seed)
    x = np.full(n_paths, x0, float)
    log_s = np.full(n_paths, np.log(s0))
    sqrt_dt, orth = np.sqrt(dt), np.sqrt(1.0 - rho**2)
    by_step = {k: T for T, k in steps.items()}
    out: dict[float, tuple[np.ndarray, np.ndarray]] = {}
    for n in range(1, max(steps.values()) + 1):
        z1 = rng.standard_normal(n_paths)
        z2 = rng.standard_normal(n_paths)
        var = c * x**2 / PCT_SQ_TO_DECIMAL_VAR
        dw_s = (rho * z1 + orth * z2) * sqrt_dt
        log_s += -0.5 * var * dt + np.sqrt(var) * dw_s
        x *= np.exp(-0.5 * sigma**2 * dt + sigma * z1 * sqrt_dt)
        if n in by_step:
            out[by_step[n]] = (x.copy(), np.exp(log_s))
    return out


def rescale_to_forward(samples: np.ndarray, forward: float) -> np.ndarray:
    """Multiplicatively rescale samples so that their mean equals the forward (martingale)."""
    return samples * (forward / np.mean(samples))


def call_implied_vols(samples: np.ndarray, forward: float, moneyness: tuple[float, ...],
                      maturity: float) -> np.ndarray:
    """Black implied vols of MC calls with strikes moneyness * forward (NaN if price is degenerate)."""
    strikes = np.asarray(moneyness, float) * forward
    prices = np.array([np.mean(np.maximum(samples - k, 0.0)) for k in strikes])
    return implied_vol(prices, forward, strikes, maturity)


def vix_implied_vols(x_t: np.ndarray, maturity: float, moneyness: tuple[float, ...],
                     x0: float = EXP1_X0, sigma: float = EXP1_SIGMA,
                     theta: float = EXP1_THETA) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """VIX option implied vols from simulated X_T and from the reconstructed VIX.

    Returns:
        (IV from X_T, IV from reconstructed Xtilde_T, exact Black reference prices' IV).
        The last array is the exact lognormal reference, recovered from Black prices
        at flat vol sigma (so it measures the inversion accuracy).
    """
    x_res = rescale_to_forward(x_t, x0)
    xt_res = rescale_to_forward(reconstructed_vix(x_t, sigma, theta), x0)
    iv_x = call_implied_vols(x_res, x0, moneyness, maturity)
    iv_xt = call_implied_vols(xt_res, x0, moneyness, maturity)
    strikes = np.asarray(moneyness, float) * x0
    exact = implied_vol(black_call(x0, strikes, maturity, sigma), x0, strikes, maturity)
    return iv_x, iv_xt, exact


def spx_implied_vols(s_t: np.ndarray, maturity: float, moneyness: tuple[float, ...],
                     s0: float = EXP1_S0) -> np.ndarray:
    """SPX implied vols from terminal samples after rescaling the mean to the forward s0."""
    return call_implied_vols(rescale_to_forward(s_t, s0), s0, moneyness, maturity)
