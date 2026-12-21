"""Polynomial-projection recovery of the coupling function (paper Sections 2.5-2.6, Theorem 2.9).

The coupling polynomial psi_T(x) = sum_l a_l x^l is recovered from the integrated
moments Mbar^k(x) = int_{T}^{T+Theta} E[X_s^k | X_T = x] ds, which solve backward
Feynman-Kac PDEs (d_t + L_X) W^k = -x^k with zero terminal condition, and are then
projected on polynomials of degree k with the weighted L2 criterion of (2.18).
"""

from typing import Callable

import numpy as np
import scipy.sparse as sp
from scipy.sparse.linalg import spsolve

Field = Callable[[float, np.ndarray], np.ndarray]


def _first_derivative_rows(x: np.ndarray) -> sp.csr_matrix:
    """First-derivative operator: central in the interior, second-order one-sided at both ends."""
    n = x.size
    h = np.diff(x)
    rows, cols, vals = [], [], []
    i = np.arange(1, n - 1)
    hm, hp = h[:-1], h[1:]
    for c, v in (
        (i - 1, -hp / (hm * (hm + hp))),
        (i, (hp - hm) / (hm * hp)),
        (i + 1, hm / (hp * (hm + hp))),
    ):
        rows.append(i)
        cols.append(c)
        vals.append(v)
    h0, h1 = h[0], h[1]
    rows += [np.zeros(3, dtype=int)]
    cols += [np.arange(3)]
    vals += [np.array([-(2 * h0 + h1) / (h0 * (h0 + h1)), (h0 + h1) / (h0 * h1), -h0 / (h1 * (h0 + h1))])]
    g0, g1 = h[-1], h[-2]
    rows += [np.full(3, n - 1)]
    cols += [np.arange(n - 3, n)]
    vals += [np.array([g0 / (g1 * (g0 + g1)), -(g0 + g1) / (g0 * g1), (2 * g0 + g1) / (g0 * (g0 + g1))])]
    return sp.csr_matrix((np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))), shape=(n, n))


def _second_derivative_rows(x: np.ndarray) -> sp.csr_matrix:
    """Second-derivative operator on the interior nodes (boundary rows are zero: no diffusion there)."""
    n = x.size
    h = np.diff(x)
    hm, hp = h[:-1], h[1:]
    i = np.arange(1, n - 1)
    rows = np.concatenate([i, i, i])
    cols = np.concatenate([i - 1, i, i + 1])
    vals = np.concatenate([2 / (hm * (hm + hp)), -2 / (hm * hp), 2 / (hp * (hm + hp))])
    return sp.csr_matrix((vals, (rows, cols)), shape=(n, n))


def feynman_kac_integrated_moment(
    mu: Field,
    sigma: Field,
    order: int,
    x_grid: np.ndarray,
    t_start: float,
    t_end: float,
    n_steps: int,
) -> np.ndarray:
    """Solve (d_t + L_X) W = -x^order, W(t_end, .) = 0 and return W(t_start, x_grid).

    The result is W^k(t_start, x) = E[int_{t_start}^{t_end} X_u^order du | X_{t_start} = x] (Section 2.5).
    Space: finite differences on the (possibly non-uniform) grid; interior rows use central
    differences, the first node uses the upwind (forward) one-sided drift derivative without
    diffusion (sigma = 0 there, drift points into the domain) and the last node drops diffusion
    (zero second derivative) with a backward one-sided drift derivative. Time: Crank-Nicolson on
    n_steps backward steps with the coefficients evaluated at the step midpoint.
    """
    x = np.asarray(x_grid, dtype=float)
    d1 = _first_derivative_rows(x)
    d2 = _second_derivative_rows(x)
    dt = (t_end - t_start) / n_steps
    source = dt * x**order
    ident = sp.identity(x.size, format="csr")
    w = np.zeros_like(x)
    for n in range(n_steps, 0, -1):
        t_mid = t_start + (n - 0.5) * dt
        op = sp.diags(mu(t_mid, x)) @ d1 + sp.diags(0.5 * sigma(t_mid, x) ** 2) @ d2
        w = spsolve((ident - 0.5 * dt * op).tocsc(), (ident + 0.5 * dt * op) @ w + source)
    return w


def weighted_polynomial_fit(
    x_grid: np.ndarray,
    values: np.ndarray,
    order: int,
    x_lo: float | None = None,
    x_hi: float | None = None,
) -> np.ndarray:
    """Coefficients (c_0..c_order) of argmin_q ||(q - values) / x^order||_2 over grid points in [x_lo, x_hi].

    The L2 norm uses trapezoidal quadrature weights on the selected (possibly non-uniform) grid,
    as in the projection criterion (2.18).
    """
    x = np.asarray(x_grid, dtype=float)
    y = np.asarray(values, dtype=float)
    mask = np.ones(x.size, dtype=bool)
    if x_lo is not None:
        mask &= x >= x_lo
    if x_hi is not None:
        mask &= x <= x_hi
    xs, ys = x[mask], y[mask]
    h = np.diff(xs)
    quad = np.zeros(xs.size)
    quad[:-1] += 0.5 * h
    quad[1:] += 0.5 * h
    row_scale = np.sqrt(quad) / xs**order
    scale = np.max(np.abs(xs))
    design = (xs / scale)[:, None] ** np.arange(order + 1)[None, :]
    coef, *_ = np.linalg.lstsq(design * row_scale[:, None], ys * row_scale, rcond=None)
    return coef / scale ** np.arange(order + 1)


def terminal_polynomial_from_projection(
    mu: Field,
    sigma: Field,
    x_grid: np.ndarray,
    t_start: float,
    theta: float,
    n_steps: int,
    degree: int = 2,
    x_lo: float | None = None,
    x_hi: float | None = None,
) -> np.ndarray:
    """Return (a_0..a_degree) of the coupling polynomial from the projection scheme (Theorem 2.9).

    With p_k(x) = sum_l bbar(l, k) x^l the projection of Mbar^k, the coefficients solve
    sum_k a_k bbar(l, k) = theta * 1{l = 2}, l = 0..degree; for k = 0 the projection is the constant theta.
    """
    bbar = np.zeros((degree + 1, degree + 1))
    bbar[0, 0] = theta
    for k in range(1, degree + 1):
        moment = feynman_kac_integrated_moment(mu, sigma, k, x_grid, t_start, t_start + theta, n_steps)
        bbar[:, k] = weighted_polynomial_fit(x_grid, moment, k, x_lo, x_hi).tolist() + [0.0] * (degree - k)
    rhs = np.zeros(degree + 1)
    rhs[2] = theta
    return np.linalg.solve(bbar, rhs)
