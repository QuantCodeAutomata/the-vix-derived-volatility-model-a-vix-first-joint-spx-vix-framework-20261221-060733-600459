"""Calibration of the SBS-VIX process to VIX futures and options (paper Section 4.2)."""

from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy.optimize import minimize_scalar

from src.black import implied_vol
from src.kolmogorov import LogGrid, propagate
from src.market_quotes import interval_distance
from src.sbs_vix import SbsParams, calibrate_theta

ETA_BOUNDS = (0.05, 20.0)  # search interval of the per-expiry volatility eta; not specified in the paper
ETA_SCAN = np.array([0.5, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 10.0, 12.0])  # coarse scan before the bounded 1D minimisation


@dataclass
class ExpiryQuotes:
    """Call-equivalent quotes of one VIX expiry with Black implied vols (market forward)."""

    maturity: float  # T in years
    forward: float  # market forward / futures
    quotes: pd.DataFrame  # columns strike, bid, ask, mid, iv_bid, iv_ask, iv_mid


def model_implied_vols(grid: LogGrid, p: np.ndarray, quotes: ExpiryQuotes) -> np.ndarray:
    """Model implied vols of the quoted strikes (Black inversion with the market forward)."""
    prices = grid.call_prices(p, quotes.quotes.strike.to_numpy())
    return implied_vol(prices, quotes.forward, quotes.quotes.strike.to_numpy(), quotes.maturity)


def calibration_loss(model_iv: np.ndarray, quotes: pd.DataFrame, mid_weight: float) -> float:
    """Squared IV distance to the bid-ask interval plus ``mid_weight`` times the squared IV distance to the mid."""
    iv = np.where(np.isnan(model_iv), 5.0, model_iv)
    dist = interval_distance(iv, quotes.iv_bid.to_numpy(), quotes.iv_ask.to_numpy())
    return float(np.sum(dist**2) + mid_weight * np.sum((iv - quotes.iv_mid.to_numpy()) ** 2))


def calibrate_etas(grid: LogGrid, k: float, x0: float, theta: np.ndarray, breaks_days: np.ndarray,
                   expiry_quotes: list[ExpiryQuotes], steps_per_day: int, days_per_year: float,
                   mid_weight: float) -> np.ndarray:
    """Expiry-by-expiry calibration of eta_m; each step is a 1D minimisation since earlier etas are fixed.

    ``theta`` has one level per expiry; ``breaks_days`` are the expiry dates in calendar days from t0.
    """
    dt = 1.0 / (steps_per_day * days_per_year)
    breaks = np.asarray(breaks_days, float) / days_per_year
    etas = np.ones(len(breaks))
    p_prev = grid.delta(x0)
    d_prev = 0
    for m, d_m in enumerate(breaks_days):
        n_steps = int(round((d_m - d_prev) * steps_per_day))
        t_start = d_prev / days_per_year

        def density(eta: float) -> np.ndarray:
            trial = etas.copy()
            trial[m] = eta
            return propagate(grid, p_prev, SbsParams(k, grid.lower, breaks, theta, trial), t_start, n_steps, dt)

        def loss(eta: float) -> float:
            return calibration_loss(model_implied_vols(grid, density(eta), expiry_quotes[m]),
                                    expiry_quotes[m].quotes, mid_weight)

        scan = np.array([loss(e) for e in ETA_SCAN])
        i = int(np.argmin(scan))
        lo, hi = ETA_SCAN[max(i - 1, 0)], ETA_SCAN[min(i + 1, len(ETA_SCAN) - 1)]
        res = minimize_scalar(loss, bounds=(lo, hi), method="bounded", options={"xatol": 1e-4})
        etas[m] = res.x
        p_prev = density(etas[m])
        d_prev = d_m
    return etas


def fit_statistics(grid: LogGrid, k: float, x0: float, theta: np.ndarray, etas: np.ndarray,
                   breaks_days: np.ndarray, expiry_quotes: list[ExpiryQuotes], steps_per_day: int,
                   days_per_year: float) -> dict:
    """Futures reproduction error and share of quotes priced within bid-ask, overall and per expiry.

    A quote is within bid-ask if the model call price (zero rates) lies in [bid, ask] of the call-equivalent quote.
    Returns dict with 'futures' (model E[X_T]), 'futures_error', 'share_within', 'per_expiry_share',
    'per_expiry_counts' and the list of densities 'densities' at the expiries.
    """
    dt = 1.0 / (steps_per_day * days_per_year)
    breaks = np.asarray(breaks_days, float) / days_per_year
    params = SbsParams(k, grid.lower, breaks, theta, etas)
    p, d_prev = grid.delta(x0), 0
    futures, densities, inside, total = [], [], [], []
    for m, d_m in enumerate(breaks_days):
        p = propagate(grid, p, params, d_prev / days_per_year, int(round((d_m - d_prev) * steps_per_day)), dt)
        q = expiry_quotes[m]
        prices = grid.call_prices(p, q.quotes.strike.to_numpy())
        ok = (prices >= q.quotes.bid.to_numpy()) & (prices <= q.quotes.ask.to_numpy())
        inside.append(int(ok.sum()))
        total.append(len(ok))
        futures.append(float(grid.mean_x(p)))
        densities.append(p)
        d_prev = d_m
    futures_err = np.array(futures) - np.array([q.forward for q in expiry_quotes])
    return {"futures": np.array(futures), "futures_error": futures_err, "share_within": sum(inside) / sum(total),
            "per_expiry_share": np.array(inside) / np.array(total), "per_expiry_counts": list(zip(inside, total)),
            "densities": densities}


def calibrate_sbs_vix(k: float, lower: float, x0: float, breaks_days: np.ndarray, expiry_quotes: list[ExpiryQuotes],
                      n_grid: int, z_min: float, z_max: float, steps_per_day: int, days_per_year: float,
                      mid_weight: float) -> tuple[SbsParams, dict]:
    """Full VIX-process calibration for given k and L: closed-form theta, then expiry-by-expiry eta.

    Returns the calibrated SbsParams and the dict of fit_statistics (plus the grid under 'grid').
    """
    breaks = np.asarray(breaks_days, float) / days_per_year
    futures = np.array([q.forward for q in expiry_quotes])
    theta = calibrate_theta(k, x0, breaks, futures)
    grid = LogGrid(lower, z_min, z_max, n_grid)
    etas = calibrate_etas(grid, k, x0, theta, breaks_days, expiry_quotes, steps_per_day, days_per_year, mid_weight)
    stats = fit_statistics(grid, k, x0, theta, etas, breaks_days, expiry_quotes, steps_per_day, days_per_year)
    stats["grid"] = grid
    return SbsParams(k, lower, breaks, theta, etas), stats
