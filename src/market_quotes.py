"""Cleaning of option quotes (paper Section 4.1): positive bid and ask, puts converted to calls by put-call parity."""

import numpy as np
import pandas as pd

from src.black import implied_vol

N_FORWARD_STRIKES = 7  # strikes with tightest spreads used to estimate the put-call-parity forward; not specified in the paper
FORWARD_BAND = 0.15  # relative half-width around the preliminary forward in which strikes are used; not specified in the paper


def forward_from_parity(chain: pd.DataFrame) -> float:
    """Forward F = K + C_mid - P_mid (zero rates), median over the strikes with the tightest call+put spreads.

    ``chain`` has columns strike, type ('C'/'P'), bid, ask; only strikes with positive bid and ask on both sides are used.
    """
    q = chain[(chain.bid > 0) & (chain.ask > 0)]
    calls = q[q.type == "C"].set_index("strike")
    puts = q[q.type == "P"].set_index("strike")
    both = calls.index.intersection(puts.index)
    if len(both) == 0:
        raise ValueError("no strike with both call and put quotes")
    c, p = calls.loc[both], puts.loc[both]
    spread = (c.ask - c.bid) + (p.ask - p.bid)
    implied = both.to_numpy() + 0.5 * (c.bid + c.ask).to_numpy() - 0.5 * (p.bid + p.ask).to_numpy()
    near = np.abs(both.to_numpy() - np.median(implied)) <= FORWARD_BAND * np.median(implied)
    tightest = np.flatnonzero(near)[np.argsort(spread.to_numpy()[near])[:N_FORWARD_STRIKES]]
    return float(np.median(implied[tightest]))


def clean_call_quotes(chain: pd.DataFrame, forward: float, max_strike: float = np.inf) -> pd.DataFrame:
    """Out-of-the-money quotes expressed as call prices: calls for K >= F, puts converted for K < F.

    Call price = put price + F - K (zero rates). Only quotes with positive bid and ask are kept. Returns columns
    strike, bid, ask, mid (call prices) sorted by strike.
    """
    q = chain[(chain.bid > 0) & (chain.ask > 0) & (chain.strike <= max_strike)]
    calls = q[(q.type == "C") & (q.strike >= forward)]
    puts = q[(q.type == "P") & (q.strike < forward)].copy()
    shift = forward - puts.strike
    puts["bid"], puts["ask"] = puts.bid + shift, puts.ask + shift
    out = pd.concat([puts, calls])[["strike", "bid", "ask"]].sort_values("strike", ignore_index=True)
    out["mid"] = 0.5 * (out.bid + out.ask)
    return out


def quote_implied_vols(quotes: pd.DataFrame, forward: float, maturity: float) -> pd.DataFrame:
    """Add Black implied vols iv_bid, iv_ask, iv_mid of the call-equivalent quotes; drops quotes without an implied vol."""
    out = quotes.copy()
    for col in ("bid", "ask", "mid"):
        out["iv_" + col] = implied_vol(out[col].to_numpy(), forward, out.strike.to_numpy(), maturity)
    return out.dropna(subset=["iv_bid", "iv_ask", "iv_mid"]).reset_index(drop=True)


def interval_distance(value: np.ndarray, low: np.ndarray, high: np.ndarray) -> np.ndarray:
    """Distance of ``value`` to the interval [low, high] (zero inside)."""
    return np.maximum(low - value, 0.0) + np.maximum(value - high, 0.0)
