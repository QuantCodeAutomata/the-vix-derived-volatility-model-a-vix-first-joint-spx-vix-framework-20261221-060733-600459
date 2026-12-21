"""Coupling function of the LV-VIX model (non-polynomial VIX process): paper Sections 2.5-2.6 and 3.3.

The terminal curve on [T_F, T_F + Theta] comes from the polynomial approximation scheme (Feynman-Kac PDE (2.18),
weighted projection (2.19), linear system of Theorem 2.9); for t < T_F the backward equation (2.8),
psi_t(x) = E[psi_{t+Theta}(X_{t+Theta}) | X_t = x] - Theta (2 x mu(t, x) + sigma(t, x)^2),
is evaluated with conditional expectations from the Feynman-Kac backward PDE (2.20).
"""

from typing import Callable

import numpy as np
import scipy.sparse as sp
from scipy.sparse.linalg import splu

from src.poly_projection import (_first_derivative_rows, _second_derivative_rows,
                                 terminal_polynomial_from_projection)

Sigma = Callable[[float, np.ndarray], np.ndarray]


def generator_matrix(x: np.ndarray, mu: np.ndarray, sigma: np.ndarray) -> sp.csc_matrix:
    """Finite-difference matrix of L = mu d/dx + 0.5 sigma^2 d2/dx2 on a (possibly non-uniform) grid.

    Interior nodes use central differences; the end nodes follow the boundary treatment of the polynomial
    projection solver (one-sided drift, no diffusion).
    """
    return (sp.diags(mu) @ _first_derivative_rows(x) + sp.diags(0.5 * sigma**2) @ _second_derivative_rows(x)).tocsc()


def backward_expectation(mu: Callable[[float, np.ndarray], np.ndarray], sigma: Sigma, x: np.ndarray, t_start: float,
                         t_end: float, n_steps: int, terminal: np.ndarray,
                         source: Callable[[float], np.ndarray] | None = None) -> np.ndarray:
    """Solve (d_t + L) W = -source, W(t_end, .) = terminal backward and return W(t_start, x).

    W(t_start, x) = E[terminal(X_{t_end}) + int source(u, X_u) du | X_{t_start} = x]. Crank-Nicolson with
    coefficients at the step midpoint.
    """
    dt = (t_end - t_start) / n_steps
    ident = sp.identity(x.size, format="csc")
    w = terminal.copy()
    for n in range(n_steps, 0, -1):
        t_mid = t_start + (n - 0.5) * dt
        op = generator_matrix(x, mu(t_mid, x), sigma(t_mid, x) * x)
        rhs = (ident + 0.5 * dt * op) @ w
        if source is not None:
            rhs = rhs + dt * source(t_mid)
        w = splu((ident - 0.5 * dt * op).tocsc()).solve(rhs)
    return w


def terminal_curve(k: float, theta: np.ndarray, breaks: np.ndarray, sigma: Sigma, x: np.ndarray, t_f: float,
                   window: float, steps_per_day: int, days_per_year: float, x_lo: float, x_hi: float) -> np.ndarray:
    """Coefficients (a_0, a_1, a_2) of the terminal coupling polynomial on [T_F, T_F + Theta] (Theorem 2.9)."""

    def mu(t: float, xs: np.ndarray) -> np.ndarray:
        return k * (theta[min(int(np.searchsorted(breaks, t, side="left")), len(theta) - 1)] - xs)

    def vol(t: float, xs: np.ndarray) -> np.ndarray:
        return sigma(t, xs) * xs

    n_steps = int(round(window * days_per_year * steps_per_day))
    return terminal_polynomial_from_projection(mu, vol, x, t_f, window, n_steps, 2, x_lo, x_hi)


def propagate_coupling(k: float, theta: np.ndarray, breaks: np.ndarray, sigma: Sigma, x: np.ndarray,
                       terminal: np.ndarray, t_f_days: int, window_days: int, steps_per_day: int,
                       days_per_year: float) -> np.ndarray:
    """psi_t(x) on the daily grid t_j = j / days_per_year, j = 0..t_f_days + window_days, shape (J + 1, len(x)).

    Rows j >= t_f_days hold the terminal polynomial; earlier rows follow the backward equation (2.8).
    """
    window = window_days / days_per_year
    n_total = t_f_days + window_days
    psi = np.zeros((n_total + 1, x.size))
    psi[t_f_days:] = np.polynomial.polynomial.polyval(x, terminal)[None, :]

    def mu_at(t: float, xs: np.ndarray) -> np.ndarray:
        return k * (theta[min(int(np.searchsorted(breaks, t, side="left")), len(theta) - 1)] - xs)

    for j in range(t_f_days - 1, -1, -1):
        t = j / days_per_year
        cond = backward_expectation(mu_at, sigma, x, t, t + window, window_days * steps_per_day, psi[j + window_days])
        psi[j] = cond - window * (2 * x * mu_at(t, x) + (sigma(t, x) * x) ** 2)
    return psi


def consistency_residual(k: float, theta: np.ndarray, breaks: np.ndarray, sigma: Sigma, x: np.ndarray, psi: np.ndarray,
                         j: int, window_days: int, steps_per_day: int, days_per_year: float) -> np.ndarray:
    """m_hat(t_j, x) = (1/Theta) E[int_t^{t+Theta} psi^+_u(X_u) du | X_t = x] with the floored coupling function."""
    window = window_days / days_per_year
    t0 = j / days_per_year
    n_steps = window_days * steps_per_day
    floored = np.maximum(psi, 0.0)

    def mu(t: float, xs: np.ndarray) -> np.ndarray:
        return k * (theta[min(int(np.searchsorted(breaks, t, side="left")), len(theta) - 1)] - xs)

    def source(t: float) -> np.ndarray:
        pos = (t - t0) * days_per_year
        lo = int(np.floor(pos))
        w = pos - lo
        return (1 - w) * floored[j + lo] + w * floored[min(j + lo + 1, floored.shape[0] - 1)]

    return backward_expectation(mu, sigma, x, t0, t0 + window, n_steps, np.zeros_like(x), source) / window


def simulate_lv_vix(k: float, theta: np.ndarray, breaks: np.ndarray, sigma: Sigma, x0: float, maturities: np.ndarray,
                    n_paths: int, steps_per_day: int, days_per_year: float, seed: int) -> list[np.ndarray]:
    """Terminal VIX samples at ``maturities`` (years): exact OU-type drift step times a mean-one lognormal factor."""
    rng = np.random.default_rng(seed)
    dt = 1.0 / (steps_per_day * days_per_year)
    n_steps = int(round(maturities[-1] / dt))
    marks = {int(round(m / dt)): i for i, m in enumerate(maturities)}
    x = np.full(n_paths, x0)
    x_table = np.linspace(1.0, 300.0, 600)
    sigma_rows = {d: sigma(d / days_per_year, x_table) for d in range(int(np.ceil(maturities[-1] * days_per_year)) + 1)}
    out: list[np.ndarray] = [None] * len(maturities)  # type: ignore[list-item]
    for n in range(n_steps):
        t = n * dt
        th = theta[min(int(np.searchsorted(breaks, t, side="left")), len(theta) - 1)]
        s = np.interp(x, x_table, sigma_rows[int(t * days_per_year)])
        x = (x * np.exp(-k * dt) + th * (1 - np.exp(-k * dt))) * np.exp(s * np.sqrt(dt) * rng.standard_normal(n_paths)
                                                                         - 0.5 * s**2 * dt)
        if n + 1 in marks:
            out[marks[n + 1]] = x.copy()
    return out
