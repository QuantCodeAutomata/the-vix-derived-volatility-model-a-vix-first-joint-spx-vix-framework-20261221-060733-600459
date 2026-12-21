"""Black (1976) call prices and implied volatilities with zero interest rates."""

import numpy as np
from scipy.stats import norm


def black_call(forward: np.ndarray | float, strike: np.ndarray | float,
               maturity: float, vol: np.ndarray | float) -> np.ndarray:
    """Undiscounted Black call price E[(F_T - K)^+] for lognormal F_T.

    Args:
        forward: forward level F.
        strike: strike K (> 0).
        maturity: time to maturity T in years (> 0).
        vol: lognormal (Black) volatility.
    """
    forward, strike, vol = np.broadcast_arrays(
        np.asarray(forward, float), np.asarray(strike, float), np.asarray(vol, float))
    std = np.maximum(vol * np.sqrt(maturity), 1e-14)
    d1 = (np.log(forward / strike) + 0.5 * std**2) / std
    return forward * norm.cdf(d1) - strike * norm.cdf(d1 - std)


def implied_vol(price: np.ndarray | float, forward: float, strike: np.ndarray | float,
                maturity: float, tol: float = 1e-10, max_iter: int = 200) -> np.ndarray:
    """Vectorised Black implied volatility of undiscounted call prices (bisection).

    Prices outside the no-arbitrage range [(F-K)^+, F] return NaN.
    Args:
        price: undiscounted call prices.
        forward: forward level F.
        strike: strikes K.
        maturity: time to maturity in years.
    """
    price, strike = np.broadcast_arrays(np.asarray(price, float), np.asarray(strike, float))
    intrinsic = np.maximum(forward - strike, 0.0)
    out = np.full(price.shape, np.nan)
    valid = (price > intrinsic + 1e-14) & (price < forward) & np.isfinite(price)
    lo = np.full(price.shape, 1e-6)
    hi = np.full(price.shape, 20.0)
    for _ in range(max_iter):
        mid = 0.5 * (lo + hi)
        too_high = black_call(forward, strike, maturity, mid) > price
        hi = np.where(too_high, mid, hi)
        lo = np.where(too_high, lo, mid)
        if np.max(hi - lo) < tol:
            break
    out[valid] = (0.5 * (lo + hi))[valid]
    return out
