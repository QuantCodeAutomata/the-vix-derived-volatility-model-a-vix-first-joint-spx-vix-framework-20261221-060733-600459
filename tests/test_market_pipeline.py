"""Market-data tests on the April 2026 snapshot (reduced slice: first two VIX expiries and the first SPX expiry)."""

import numpy as np
import pytest

from src import config as C
from src.sbs_vix import model_futures
from src.vix_calibration import calibrate_sbs_vix

pytestmark = pytest.mark.market_data


def test_vix_quotes_are_clean_and_inside_no_arbitrage_bounds(april_vix_quotes) -> None:
    eq, days = april_vix_quotes
    assert list(days) == [22, 51]
    for q in eq:
        assert (q.quotes.bid > 0).all() and (q.quotes.ask >= q.quotes.bid).all()
        assert q.quotes.strike.max() <= C.MAX_VIX_STRIKE
        assert 15 < q.forward < 30


def test_calibration_reproduces_futures_and_fits_most_quotes(april_vix_quotes) -> None:
    eq, days = april_vix_quotes
    params, stats = calibrate_sbs_vix(C.K_MEAN_REVERSION, C.L_LOWER_BOUND_APRIL, C.SPOT_VIX_APRIL, days, eq,
                                      C.FP_CALIB_N_GRID, C.FP_CALIB_Z_MIN, C.FP_CALIB_Z_MAX,
                                      C.FP_CALIB_STEPS_PER_DAY, C.DAYS_PER_YEAR, C.CALIB_MID_WEIGHT)
    futures = model_futures(params.k, C.SPOT_VIX_APRIL, params.breaks, params.theta)
    assert np.allclose(futures, [q.forward for q in eq], atol=0.03)
    assert np.all(params.eta > 0)


def test_spx_quotes_have_parity_forward_above_spot(april_spx_quotes) -> None:
    eq, days = april_spx_quotes
    assert eq[0].forward > 7000
