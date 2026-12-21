"""Joint SPX-VIX pipeline of the SBS-VIX market experiments (Sections 4.3, Appendix D).

Coupling function and floor, conditional consistency analysis (Procedure 1), repricing of the VIX with the VIX
implied by the floored variance, and SPX implied volatilities from the Monte-Carlo simulation.
"""

import numpy as np
import pandas as pd

from src.black import implied_vol
from src.kolmogorov import LogGrid, propagate
from src.sbs_vix import (SbsParams, coefficients_at, coupling_coefficients, psi_value, quadratic_zero,
                         simulate_joint, terminal_polynomial)
from src.vix_calibration import ExpiryQuotes, model_implied_vols


def build_coupling(params: SbsParams, t_f_days: int, window_days: int, steps_per_day: int, days_per_year: float,
                   rtol: float, atol: float) -> dict:
    """Terminal curve and backward coupling coefficients; returns times, coeffs (C,B,A), terminal and the zeros of psi."""
    times, coeffs = coupling_coefficients(params, t_f_days, window_days, steps_per_day, days_per_year, rtol, atol)
    terminal = coeffs[-1].copy()
    assert np.allclose(terminal, terminal_polynomial(params, t_f_days / days_per_year, window_days / days_per_year,
                                                     rtol, atol))
    zero_by_day = {d: quadratic_zero(coeffs[d * steps_per_day], params.lower) for d in range(0, t_f_days + 1, 10)}
    return {"times": times, "coeffs": coeffs, "terminal": terminal, "t_f": t_f_days / days_per_year,
            "zero_t0": quadratic_zero(coeffs[0], params.lower), "zero_terminal": quadratic_zero(terminal, params.lower),
            "zero_by_day": zero_by_day}


def vix_levels(lower: float, n_levels: int, x_max_sq: float = 8000.0, x_split: float = 13.5, n_low: int = 6) -> np.ndarray:
    """Grid of VIX levels x_b of Procedure 1: ``n_low`` levels between L and 13.5 and the rest uniform in x^2 up to 8000."""
    low = np.linspace(lower + 0.02, x_split, n_low, endpoint=False)
    high = np.sqrt(np.linspace(x_split**2, x_max_sq, n_levels - n_low))
    return np.concatenate([low, high])


def m_hat(params: SbsParams, coupling: dict, grid: LogGrid, levels: np.ndarray, t_days: int, window_days: int,
          steps_per_day: int, days_per_year: float) -> np.ndarray:
    """Procedure 1: m_hat(x_b) = (1/Theta) int_t^{t+Theta} E[psi_u^+(X_u) | X_t = x_b] du with t = t_days / 365.

    The transition density of X_u is obtained from the forward Kolmogorov equation in log(X-L) (implicit Euler);
    the time integral uses the trapezoidal rule.
    """
    dt = 1.0 / (steps_per_day * days_per_year)
    t = t_days / days_per_year
    p0 = np.column_stack([grid.delta(x) for x in levels])
    values, times = [], []

    def accumulate(u: float, p: np.ndarray) -> None:
        c = coefficients_at(coupling["times"], coupling["coeffs"], coupling["t_f"], coupling["terminal"], u)
        psi_plus = np.maximum(psi_value(c, grid.x), 0.0)
        values.append(grid.h * (psi_plus @ p))
        times.append(u)

    propagate(grid, p0, params, t, window_days * steps_per_day, dt, accumulate)
    window = window_days / days_per_year
    return np.trapz(np.array(values), np.array(times), axis=0) / window


def consistency_table(m: np.ndarray, levels: np.ndarray) -> pd.DataFrame:
    """Relative deviation m_hat(x_b)/x_b^2 - 1 per level."""
    return pd.DataFrame({"x_b": levels, "m_hat": m, "rel_dev": m / levels**2 - 1.0})


def reprice_floor(grid: LogGrid, p: np.ndarray, levels: np.ndarray, m: np.ndarray, quotes: ExpiryQuotes) -> dict:
    """Prices of X and of X~ = m_hat(X)^{1/2} (m_hat/x^2 interpolated linearly in the level, constant outside).

    ``p`` is the density of X_T on ``grid``. Returns futures of both, implied vols at the quoted strikes (each with
    its own forward), and the number of quotes whose model call price lies inside the bid-ask interval.
    """
    ratio = np.interp(grid.x, levels, m / levels**2)
    x_tilde = grid.x * np.sqrt(ratio)
    strikes, q = quotes.quotes.strike.to_numpy(), quotes.quotes
    out = {}
    for name, values in (("X", grid.x), ("Xtilde", x_tilde)):
        fut = grid.h * (values @ p)
        prices = grid.h * (np.maximum(values[None, :] - strikes[:, None], 0.0) @ p)
        out[name] = {"future": float(fut), "iv": implied_vol(prices, float(fut), strikes, quotes.maturity),
                     "within": int(np.sum((prices >= q.bid.to_numpy()) & (prices <= q.ask.to_numpy())))}
    out["max_iv_diff"] = float(np.nanmax(np.abs(out["Xtilde"]["iv"] - out["X"]["iv"])))
    return out


def spx_model_vols(s_samples: np.ndarray, quotes: pd.DataFrame, maturity: float, forward: float) -> np.ndarray:
    """Implied vols at the quoted strikes from simulated S_T (normalised forward 1); samples are rescaled to mean 1."""
    s = s_samples / s_samples.mean()
    k = quotes.strike.to_numpy() / forward
    prices = np.maximum(np.sort(s)[None, :] - k[:, None], 0.0).mean(axis=1)
    return implied_vol(prices, 1.0, k, maturity)


def spx_mad(model_iv: np.ndarray, quotes: pd.DataFrame, moneyness: np.ndarray, band: tuple[float, float]) -> float:
    """Mean absolute deviation (vol points) of model IV from the market mid inside a forward-moneyness band."""
    sel = (moneyness >= band[0]) & (moneyness <= band[1]) & np.isfinite(model_iv)
    return float(100 * np.mean(np.abs(model_iv[sel] - quotes.iv_mid.to_numpy()[sel])))


def run_joint_simulation(params: SbsParams, x0: float, coupling: dict, rhos: tuple[float, ...], n_paths: int,
                         steps_per_day: int, horizon_days: int, days_per_year: float, record_days: tuple[int, ...],
                         seed: int) -> dict:
    """Monte-Carlo of (X, S) on [t0, t0 + horizon] using the floored coupling function (Section 4.3)."""
    return simulate_joint(params, x0, coupling["times"], coupling["coeffs"], coupling["terminal"], coupling["t_f"],
                          rhos, n_paths, steps_per_day, horizon_days, days_per_year, record_days, seed)
