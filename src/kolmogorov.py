"""Forward Kolmogorov (Fokker-Planck) solver of log(X_t - L) for the SBS-VIX process (Sections 4.2, 4.3).

Z = log(X - L) follows dZ = [k (theta - L) e^{-Z} - k - eta^2/2] dt + eta dW. The density is discretised by a
cell-centred finite-volume scheme with exponentially fitted (Scharfetter-Gummel) fluxes and zero-flux boundaries,
which conserves probability mass and keeps the density non-negative; time stepping is implicit Euler.
"""

import numpy as np
import scipy.sparse as sp
from scipy.sparse.linalg import splu


def _bernoulli(x: np.ndarray) -> np.ndarray:
    """B(x) = x / (exp(x) - 1) with B(0) = 1."""
    x = np.asarray(x, float)
    out = np.ones_like(x)
    nz = np.abs(x) > 1e-8
    out[nz] = x[nz] / np.expm1(np.minimum(x[nz], 700.0))  # B(x) underflows to 0 beyond x = 700
    return out


class LogGrid:
    """Uniform grid of cell centres z_j for Z = log(X - L)."""

    def __init__(self, lower: float, z_min: float, z_max: float, n: int):
        self.lower = lower
        self.z = np.linspace(z_min, z_max, n)
        self.h = self.z[1] - self.z[0]
        self.x = lower + np.exp(self.z)

    def delta(self, x0: float) -> np.ndarray:
        """Density (cell values) of a point mass at x0, split linearly in X over the two adjacent cells (keeps E[X])."""
        assert x0 > self.lower
        j = int(np.searchsorted(self.x, x0) - 1)
        assert 0 <= j < len(self.x) - 1, "x0 outside the grid"
        w_hi = (x0 - self.x[j]) / (self.x[j + 1] - self.x[j])
        p = np.zeros(len(self.z))
        p[j], p[j + 1] = (1 - w_hi) / self.h, w_hi / self.h
        return p

    def operator(self, k: float, theta: float, eta: float) -> sp.csc_matrix:
        """Generator matrix A (dp/dt = A p) of the exponentially fitted finite-volume scheme."""
        d = 0.5 * eta**2
        zf = 0.5 * (self.z[:-1] + self.z[1:])
        beta = (k * (theta - self.lower) * np.exp(-zf) - k - d) * self.h / d
        c = d / self.h**2
        b_plus, b_minus = _bernoulli(beta), _bernoulli(-beta)
        n = len(self.z)
        diag = np.zeros(n)
        diag[:-1] -= c * b_minus
        diag[1:] -= c * b_plus
        upper = c * b_plus
        lower = c * b_minus
        return sp.diags([lower, diag, upper], [-1, 0, 1], format="csc")

    def implicit_euler(self, k: float, theta: float, eta: float, dt: float):
        """Factorised implicit Euler step (I - dt A)^{-1}; call .solve(p) (p of shape (n,) or (n, m))."""
        a = self.operator(k, theta, eta)
        return splu(sp.identity(len(self.z), format="csc") - dt * a)

    def mean_x(self, p: np.ndarray) -> np.ndarray:
        """E[X] for density cell values p (columns are separate densities)."""
        return self.lower + self.h * (np.exp(self.z) @ p)

    def call_prices(self, p: np.ndarray, strikes: np.ndarray) -> np.ndarray:
        """Undiscounted calls E[(X-K)^+] for density cell values p of shape (n,); returns shape (len(strikes),)."""
        payoff = np.maximum(self.x[None, :] - np.asarray(strikes, float)[:, None], 0.0)
        return self.h * (payoff @ p)


def propagate(grid: LogGrid, p: np.ndarray, params, t_start: float, n_steps: int, dt: float,
              accumulate=None) -> np.ndarray:
    """Evolve p over n_steps implicit Euler steps of length dt from t_start with piecewise-constant coefficients.

    ``params`` is an SbsParams; the piece is chosen at the step mid-point. If ``accumulate(t, p)`` is given it is called
    at every grid time (including the first and last) so callers can integrate functionals (trapezoid rule).
    """
    if accumulate is not None:
        accumulate(t_start, p)
    solver, current = None, None
    for n in range(n_steps):
        m = params.piece(t_start + (n + 0.5) * dt)
        if m != current:
            solver = grid.implicit_euler(params.k, params.theta[m], params.eta[m], dt)
            current = m
        p = solver.solve(p)
        if accumulate is not None:
            accumulate(t_start + (n + 1) * dt, p)
    return p
