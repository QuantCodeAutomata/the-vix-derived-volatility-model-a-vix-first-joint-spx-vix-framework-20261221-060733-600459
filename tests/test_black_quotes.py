"""Tests of Black pricing/inversion and the quote-cleaning rules (paper Section 4.1)."""

import numpy as np
import pandas as pd
import pytest
from scipy.stats import norm

from src.black import black_call, implied_vol
from src.market_quotes import clean_call_quotes, forward_from_parity, interval_distance, quote_implied_vols


def test_black_call_atm_formula_and_bounds() -> None:
    f, t, vol = 20.0, 0.5, 0.4
    assert black_call(f, f, t, vol) == pytest.approx(f * (2 * norm.cdf(vol * np.sqrt(t) / 2) - 1), rel=1e-12)
    strikes = np.array([5.0, 20.0, 80.0])
    c = black_call(f, strikes, t, vol)
    assert np.all(c >= np.maximum(f - strikes, 0)) and np.all(c <= f)


def test_implied_vol_roundtrip_and_nan_outside_bounds() -> None:
    strikes = np.array([10.0, 18.0, 25.0, 60.0])
    prices = black_call(20.0, strikes, 0.3, 0.55)
    assert implied_vol(prices, 20.0, strikes, 0.3) == pytest.approx(0.55, abs=1e-8)
    assert np.isnan(implied_vol(np.array([20.5]), 20.0, np.array([20.0]), 0.3)).all()  # price above the forward


def _chain(forward: float = 20.0) -> pd.DataFrame:
    rows = []
    for k in (15.0, 18.0, 20.0, 22.0, 25.0, 30.0):
        c = float(black_call(forward, k, 0.25, 0.6))
        p = c - forward + k
        rows.append(dict(strike=k, type="C", bid=c * 0.97, ask=c * 1.03))
        rows.append(dict(strike=k, type="P", bid=p * 0.97, ask=p * 1.03))
    rows.append(dict(strike=35.0, type="C", bid=0.0, ask=0.1))
    return pd.DataFrame(rows)


def test_parity_forward_recovers_forward() -> None:
    assert forward_from_parity(_chain(20.0)) == pytest.approx(20.0, abs=1e-6)


def test_cleaning_converts_otm_puts_and_drops_zero_bids() -> None:
    q = clean_call_quotes(_chain(20.0), 20.0)
    assert 35.0 not in q.strike.values
    assert (q.bid > 0).all() and (q.ask >= q.bid).all()
    vols = quote_implied_vols(q, 20.0, 0.25)
    assert vols.iv_mid.to_numpy() == pytest.approx(0.6, abs=0.02)
    assert len(clean_call_quotes(_chain(20.0), 20.0, max_strike=22.0)) == 4


def test_interval_distance() -> None:
    d = interval_distance(np.array([0.1, 0.5, 0.9]), np.array([0.3] * 3), np.array([0.6] * 3))
    assert d == pytest.approx([0.2, 0.0, 0.3])
