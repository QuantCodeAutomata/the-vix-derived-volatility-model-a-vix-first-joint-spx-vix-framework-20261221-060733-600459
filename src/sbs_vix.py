"""Shifted Brennan-Schwartz VIX (SBS-VIX) model, paper Section 3 and Appendix A.1.

dX_t = k (theta_t - X_t) dt + eta_t (X_t - L) dW_t,  v_t = psi_t(X_t),  dS_t/S_t = sqrt(v_t) dW^S_t.
theta and eta are piecewise constant on (T_{m-1}, T_m] (m = 1..M) and extended constantly after T_M.
"""

from dataclasses import dataclass

import numpy as np
from scipy.integrate import solve_ivp

# VIX is quoted in percentage points, so psi is in squared percentage points; SPX variance = psi / 100^2.
VOL_UNIT = 100.0


@dataclass(frozen=True)
class SbsParams:
    """Parameters of the SBS-VIX VIX process; times are year fractions from t0."""

    k: float  # mean-reversion speed
    lower: float  # lower bound L
    breaks: np.ndarray  # expiries T_1 < ... < T_M
    theta: np.ndarray  # mean-reversion levels theta_m, one per piece
    eta: np.ndarray  # volatilities eta_m, one per piece

    def piece(self, t: float) -> int:
        """Index m-1 of the piece (T_{m-1}, T_m] containing t (constant extension after T_M)."""
        return int(min(np.searchsorted(self.breaks, t, side="left"), len(self.breaks) - 1))


def calibrate_theta(k: float, x0: float, breaks: np.ndarray, futures: np.ndarray) -> np.ndarray:
    """Closed-form mean-reversion levels reproducing the futures curve (Appendix A.1).

    theta_n = (F(T_n) e^{k T_n} - X_0 - sum_{i<n} theta_i (e^{k T_i} - e^{k T_{i-1}})) / (e^{k T_n} - e^{k T_{n-1}}).
    """
    breaks, futures = np.asarray(breaks, float), np.asarray(futures, float)
    assert breaks.shape == futures.shape and np.all(np.diff(breaks) > 0)
    growth = np.exp(k * np.concatenate([[0.0], breaks]))
    theta = np.zeros(len(breaks))
    accumulated = 0.0
    for n in range(len(breaks)):
        theta[n] = (futures[n] * growth[n + 1] - x0 - accumulated) / (growth[n + 1] - growth[n])
        accumulated += theta[n] * (growth[n + 1] - growth[n])
    return theta


def model_futures(k: float, x0: float, breaks: np.ndarray, theta: np.ndarray) -> np.ndarray:
    """E[X_{T_n}] of the piecewise-constant-theta process; inverse of calibrate_theta."""
    mean, t_prev, out = x0, 0.0, []
    for t_n, th in zip(breaks, theta):
        mean = th + (mean - th) * np.exp(-k * (t_n - t_prev))
        out.append(mean)
        t_prev = t_n
    return np.array(out)


def _moment_rhs(params: SbsParams, m: int):
    k, L = params.k, params.lower
    th, eta2 = params.theta[m], params.eta[m] ** 2

    def rhs(_s: float, y: np.ndarray) -> np.ndarray:
        a, b, p, q, r = y[:5]
        c = k * th - eta2 * L
        return np.array([-k * a, k * (th - b), (eta2 - 2 * k) * p, (eta2 - 2 * k) * q + 2 * c * a,
                         (eta2 - 2 * k) * r + 2 * c * b + eta2 * L * L, a, b, p, q, r])
    return rhs


def moment_window(params: SbsParams, t: float, tau: float, rtol: float, atol: float) -> np.ndarray:
    """Solve the moment ODEs (3.4) on [t, t+tau] with initial (a,b,p,q,r) = (1,0,1,0,0).

    Returns y = (a, b, p, q, r, Ia, Ib, Ip, Iq, Ir) at t+tau where I* are integrals over the window,
    i.e. the coefficients b(l,k) at tau and their integrals bbar(l,k) of Example 2.1.
    """
    y = np.array([1.0, 0, 1.0, 0, 0, 0, 0, 0, 0, 0])
    cuts = [t] + [x for x in params.breaks if t < x < t + tau] + [t + tau]
    for lo, hi in zip(cuts[:-1], cuts[1:]):
        m = params.piece(0.5 * (lo + hi))
        sol = solve_ivp(_moment_rhs(params, m), (lo, hi), y, method="DOP853", rtol=rtol, atol=atol)
        y = sol.y[:, -1]
    return y


def terminal_polynomial(params: SbsParams, t_f: float, window: float, rtol: float, atol: float) -> np.ndarray:
    """Exact quadratic terminal curve psi = a0 + a1 x + a2 x^2 on [T_F, T_F+Theta] (Example 2.1 linear system).

    Returns (a0, a1, a2).
    """
    y = moment_window(params, t_f, window, rtol, atol)
    i_a, i_b, i_p, i_q, i_r = y[5:]
    a2 = window / i_p
    a1 = -a2 * i_q / i_a
    a0 = -(a2 * i_r + a1 * i_b) / window
    return np.array([a0, a1, a2])


def coupling_coefficients(params: SbsParams, t_f_days: int, window_days: int, steps_per_day: int,
                          days_per_year: float, rtol: float, atol: float) -> tuple[np.ndarray, np.ndarray]:
    """Coefficients (C_t, B_t, A_t) of psi_t(x) = A x^2 + B x + C on the grid t_j = j/(steps_per_day*days_per_year), j=0..J_F.

    The terminal curve p is the exact polynomial on [T_F, T_F+Theta]; for t < T_F the recursion (3.6) is applied
    backward. Returns (times, coeffs) with coeffs of shape (J_F+1, 3) holding (C, B, A).
    """
    h = 1.0 / (steps_per_day * days_per_year)
    n_f, n_w = t_f_days * steps_per_day, window_days * steps_per_day
    window = window_days / days_per_year
    p_poly = terminal_polynomial(params, t_f_days / days_per_year, window, rtol, atol)
    coeffs = np.zeros((n_f + 1, 3))
    coeffs[n_f] = p_poly
    k, L = params.k, params.lower
    for j in range(n_f - 1, -1, -1):
        t = j * h
        m = params.piece(t)
        th, eta2 = params.theta[m], params.eta[m] ** 2
        y = moment_window(params, t, window, rtol, atol)
        a, b, p, q, r = y[:5]
        c_next, b_next, a_next = coeffs[j + n_w] if j + n_w <= n_f else p_poly
        coeffs[j, 2] = p * a_next - window * (eta2 - 2 * k)
        coeffs[j, 1] = q * a_next + a * b_next - 2 * window * (k * th - eta2 * L)
        coeffs[j, 0] = r * a_next + b * b_next + c_next - window * eta2 * L * L
    return np.arange(n_f + 1) * h, coeffs


def psi_value(coeffs: np.ndarray, x: np.ndarray) -> np.ndarray:
    """Evaluate psi(x) = A x^2 + B x + C for coefficients (C, B, A)."""
    return (coeffs[2] * x + coeffs[1]) * x + coeffs[0]


def quadratic_zero(coeffs: np.ndarray, lower: float) -> float:
    """Largest real zero of psi above ``lower``; nan if psi has no such zero."""
    c, b, a = coeffs
    disc = b * b - 4 * a * c
    if disc < 0:
        return float("nan")
    roots = [(-b + s * np.sqrt(disc)) / (2 * a) for s in (1.0, -1.0)]
    roots = [r for r in roots if r > lower]
    return float(max(roots)) if roots else float("nan")


def coefficients_at(times: np.ndarray, coeffs: np.ndarray, t_f: float, terminal: np.ndarray, t: float) -> np.ndarray:
    """Coefficients (C, B, A) of psi_t: linear interpolation in time on [t0, T_F], terminal curve afterwards."""
    if t >= t_f:
        return terminal
    return np.array([np.interp(t, times, coeffs[:, i]) for i in range(3)])


def simulate_joint(params: SbsParams, x0: float, times: np.ndarray, coeffs: np.ndarray, terminal: np.ndarray,
                   t_f: float, rhos: tuple[float, ...], n_paths: int, steps_per_day: int, horizon_days: int,
                   days_per_year: float, record_days: tuple[int, ...], seed: int) -> dict:
    """Monte-Carlo simulation of (X_t, S_t) with exact VIX steps and a log-Euler SPX (Section 4.3).

    Y = X - L is advanced by Y_{n+1} = (Y_n e^{-k dt} + (theta - L)(1 - e^{-k dt})) exp(eta sqrt(dt) Z - eta^2 dt / 2);
    the variance is v = max(psi_t(X_t), 0) (floor); S starts at 1 (forward normalisation, zero rates).
    Returns dict with 'x' (n_rec, n_paths), 's' (n_rho, n_rec, n_paths), 'floor_share' and 'record_days'.
    """
    rng = np.random.default_rng(seed)
    dt = 1.0 / (steps_per_day * days_per_year)
    n_steps = horizon_days * steps_per_day
    k, L = params.k, params.lower
    y = np.full(n_paths, x0 - L)
    log_s = np.zeros((len(rhos), n_paths))
    rhos_arr = np.asarray(rhos, float)[:, None]
    records = {d * steps_per_day: i for i, d in enumerate(record_days)}
    out_x = np.zeros((len(record_days), n_paths))
    out_s = np.zeros((len(rhos), len(record_days), n_paths))
    floored, total = 0, 0
    decay = np.exp(-k * dt)
    for n in range(n_steps):
        t = n * dt
        m = params.piece(t)
        th, eta = params.theta[m], params.eta[m]
        c = coefficients_at(times, coeffs, t_f, terminal, t)
        x = y + L
        v_raw = psi_value(c, x)
        floored += int(np.count_nonzero(v_raw < 0))
        total += n_paths
        v = np.maximum(v_raw, 0.0) / VOL_UNIT**2
        z1 = rng.standard_normal(n_paths)
        z2 = rng.standard_normal(n_paths)
        dw_s = (rhos_arr * z1 + np.sqrt(1 - rhos_arr**2) * z2) * np.sqrt(dt)
        log_s += -0.5 * v * dt + np.sqrt(v) * dw_s
        y = (y * decay + (th - L) * (1 - decay)) * np.exp(eta * np.sqrt(dt) * z1 - 0.5 * eta**2 * dt)
        if (n + 1) in records:
            i = records[n + 1]
            out_x[i] = y + L
            out_s[:, i] = np.exp(log_s)
    return {"x": out_x, "s": out_s, "floor_share": floored / total, "record_days": record_days}
