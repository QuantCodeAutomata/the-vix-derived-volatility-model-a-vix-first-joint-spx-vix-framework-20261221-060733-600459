"""LV-VIX model, paper Section 3.3 and Appendix A.2 (mean-reverting local volatility of Drimus and Farkas).

dX_t = k (theta_t - X_t) dt + sigma_LV(t, X_t) X_t dW_t. Prices between expiries follow the interpolation PDE (A.3)
with the interpolation function nu_i of (A.5); sigma_LV follows the adjusted Dupire formula (3.8).
"""

from dataclasses import dataclass

import numpy as np
import scipy.sparse as sp
from scipy.interpolate import RectBivariateSpline
from scipy.optimize import least_squares
from scipy.sparse.linalg import spsolve
from scipy.stats import norm

from src.black import implied_vol
from src.vix_calibration import ExpiryQuotes


def nu_function(strikes: np.ndarray, c: np.ndarray, x0: float) -> np.ndarray:
    """Sigmoid-plus-log interpolation function (A.5): c1 + c2 N((K/X0 - c3)/c4) + c5 log(max(K/X0, 1))."""
    m = strikes / x0
    return c[0] + c[1] * norm.cdf((m - c[2]) / c[3]) + c[4] * np.log(np.maximum(m, 1.0))


def second_derivative_operator(n: int, h: float) -> sp.csr_matrix:
    """Second-derivative matrix: fourth-order central stencil on interior rows 2..n-3, second order on rows 1 and n-2."""
    d2 = sp.lil_matrix((n, n))
    for j in range(2, n - 2):
        d2[j, j - 2:j + 3] = np.array([-1, 16, -30, 16, -1]) / (12 * h * h)
    for j in (1, n - 2):
        d2[j, j - 1:j + 2] = np.array([1, -2, 1]) / (h * h)
    return d2.tocsr()


def previous_slice_at(k_bar: np.ndarray, grid: np.ndarray, prev: np.ndarray, forward_prev: float) -> np.ndarray:
    """C(T_{i-1}, K_bar): linear interpolation on the grid, F - K below the grid (r = 0), zero above it."""
    out = np.interp(k_bar, grid, prev)
    out = np.where(k_bar < grid[0], forward_prev - k_bar, out)
    return np.where(k_bar > grid[-1], 0.0, out)


@dataclass
class StrikeGrid:
    """Equally spaced strike grid with the fourth-order second-derivative operator."""

    strikes: np.ndarray
    d2: sp.csr_matrix

    @classmethod
    def build(cls, k_max: float, n: int) -> "StrikeGrid":
        strikes = np.linspace(0.0, k_max, n)
        return cls(strikes, second_derivative_operator(n, strikes[1] - strikes[0]))


def interpolation_step(grid: StrikeGrid, prev: np.ndarray, forward_prev: float, k: float, theta: float, r: float,
                       tau: float, nu: np.ndarray) -> np.ndarray:
    """Solve A c_T = c_bar for the call prices at T = T_{i-1} + tau (system after (A.3)); boundary rows are identity."""
    kk = grid.strikes
    k_bar = theta + (kk - theta) * np.exp(k * tau)
    c_bar = previous_slice_at(k_bar, grid.strikes, prev, forward_prev)
    tau_bar = (1.0 - np.exp(-2.0 * k * tau)) / (2.0 * k)
    weight = 0.5 * tau_bar * kk**2 * nu**2
    weight[[0, -1]] = 0.0
    a = np.exp((r + k) * tau) * (sp.identity(kk.size, format="csr") - sp.diags(weight) @ grid.d2)
    return spsolve(a.tocsc(), c_bar)


def model_forward(forward_prev: float, k: float, theta: float, tau: float) -> float:
    """F_X(T) = theta + (F_X(T_{i-1}) - theta) e^{-k tau} for a piecewise-constant theta (Appendix A.1)."""
    return theta + (forward_prev - theta) * np.exp(-k * tau)


def select_fit_quotes(eq: ExpiryQuotes, max_strike: float, min_time_value: float):
    """Quotes with strike <= max_strike and mid time value (mid - (F-K)^+) >= min_time_value (Appendix A.2)."""
    q = eq.quotes
    tv = q.mid - np.maximum(eq.forward - q.strike, 0.0)
    return q[(q.strike <= max_strike) & (tv >= min_time_value) & q.iv_mid.notna()]


def slice_implied_vols(grid: StrikeGrid, prices: np.ndarray, forward: float, strikes: np.ndarray, maturity: float
                       ) -> np.ndarray:
    """Black implied vols at ``strikes`` of grid prices (linear interpolation in strike)."""
    return implied_vol(np.interp(strikes, grid.strikes, prices), forward, strikes, maturity)


NU_LOWER = np.array([0.0, 0.0, 0.2, 0.02, 0.0])
NU_UPPER = np.array([5.0, 5.0, 5.0, 5.0, 5.0])
NU_STARTS = (np.array([0.8, 0.2, 1.2, 0.2, 0.1]), np.array([1.2, 0.5, 1.0, 0.5, 0.3]), np.array([0.5, 0.8, 1.5, 0.3, 0.0]))


def calibrate_nu(grid: StrikeGrid, prev: np.ndarray, forward_prev: float, k: float, theta: float, r: float,
                 tau: float, eq: ExpiryQuotes, x0: float, max_strike: float, min_time_value: float
                 ) -> tuple[np.ndarray, np.ndarray, float]:
    """Fit c_{i,1..5} by least squares of model implied vols to market mid implied vols at T_i (Appendix A.2).

    Returns (c, prices on the grid at T_i, rms implied-vol error in vol points).
    """
    fit = select_fit_quotes(eq, max_strike, min_time_value)
    strikes, target = fit.strike.to_numpy(), fit.iv_mid.to_numpy()

    def residuals(c: np.ndarray) -> np.ndarray:
        prices = interpolation_step(grid, prev, forward_prev, k, theta, r, tau, nu_function(grid.strikes, c, x0))
        iv = slice_implied_vols(grid, prices, eq.forward, strikes, eq.maturity)
        return np.where(np.isnan(iv), 5.0, iv) - target

    best = min((least_squares(residuals, s, bounds=(NU_LOWER, NU_UPPER), x_scale=1.0) for s in NU_STARTS),
               key=lambda sol: sol.cost)
    prices = interpolation_step(grid, prev, forward_prev, k, theta, r, tau, nu_function(grid.strikes, best.x, x0))
    return best.x, prices, float(100 * np.sqrt(2 * best.cost / len(target)))


def calibrate_lv_vix(k: float, theta: np.ndarray, x0: float, expiries: list[ExpiryQuotes], r: float, k_max: float,
                     n_strikes: int, n_sub: int, max_strike: float, min_time_value: float) -> dict:
    """Calibrate nu_i on every expiry interval and build the call-price surface C(T, K) on a (T, K) grid.

    Returns the strike grid, the maturities of the surface (``times``), the price surface (``prices``, one row per
    maturity), the piecewise-constant theta per surface row, the fitted constants and the rms fit errors.
    """
    grid = StrikeGrid.build(k_max, n_strikes)
    prev, forward_prev, t_prev = np.maximum(x0 - grid.strikes, 0.0), x0, 0.0
    times, rows, thetas, coefs, rms = [0.0], [prev], [theta[0]], [], []
    for i, eq in enumerate(expiries):
        tau_i = eq.maturity - t_prev
        c, _, err = calibrate_nu(grid, prev, forward_prev, k, theta[i], r, tau_i, eq, x0, max_strike, min_time_value)
        nu = nu_function(grid.strikes, c, x0)
        for s in range(1, n_sub + 1):
            tau = tau_i * s / n_sub
            rows.append(interpolation_step(grid, prev, forward_prev, k, theta[i], r, tau, nu))
            times.append(t_prev + tau)
            thetas.append(theta[i])
        prev, forward_prev, t_prev = rows[-1], model_forward(forward_prev, k, theta[i], tau_i), eq.maturity
        coefs.append(c)
        rms.append(err)
    return {"grid": grid, "times": np.array(times), "prices": np.array(rows), "theta_rows": np.array(thetas),
            "nu_coefficients": np.array(coefs), "rms_iv_error_vol_points": np.array(rms)}


def dupire_local_vol(surface: dict, k: float, r: float, k_lo: float, k_hi: float, sigma_min: float, sigma_max: float,
                     smoothing: float) -> dict:
    """Adjusted Dupire formula (3.8) on the surface, smoothed by a bivariate spline and extended constantly.

    sigma_LV^2 = [k (theta - K) C_K + (r + k) C + C_T] / (0.5 K^2 C_KK) on strikes in [k_lo, k_hi] and maturities
    after the first surface row. Returns a callable ``sigma(t, x)`` (constant beyond the strike range and the last
    expiry) together with the raw ratio grid. C_T is the backward difference between consecutive surface rows, which is
    consistent with the implicit time step of the interpolation system.
    """
    t, kk, c = surface["times"], surface["grid"].strikes, surface["prices"]
    h = kk[1] - kk[0]
    c_k = np.gradient(c, h, axis=1)
    c_kk = (surface["grid"].d2 @ c.T).T
    c_t = np.vstack([np.zeros((1, c.shape[1])), np.diff(c, axis=0) / np.diff(t)[:, None]])
    sel = (kk >= k_lo) & (kk <= k_hi)
    ks = kk[sel]
    num = k * (surface["theta_rows"][:, None] - ks[None, :]) * c_k[:, sel] + (r + k) * c[:, sel] + c_t[:, sel]
    den = 0.5 * ks[None, :] ** 2 * np.maximum(c_kk[:, sel], 1e-12)
    sigma = np.clip(np.sqrt(np.maximum(num / den, 0.0)), sigma_min, sigma_max)
    ts = t[1:]
    spline = RectBivariateSpline(ts, ks, sigma[1:], kx=1, ky=3, s=smoothing * sigma[1:].size * 1e-4)

    def sigma_lv(time: float, x: np.ndarray) -> np.ndarray:
        values = spline(np.clip(time, ts[0], ts[-1]), np.clip(x, ks[0], ks[-1]), grid=True)[0]
        return np.clip(values, sigma_min, sigma_max)

    return {"sigma": sigma_lv, "raw": sigma, "times": ts, "strikes": ks}
