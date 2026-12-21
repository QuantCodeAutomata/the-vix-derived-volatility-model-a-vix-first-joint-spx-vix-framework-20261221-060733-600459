"""Assembly of the market inputs of the SBS-VIX experiments from the option chains loaded by data.data_loader."""

from datetime import date

import numpy as np

from data.data_loader import load_option_chain
from src.config import DAYS_PER_YEAR
from src.market_quotes import clean_call_quotes, forward_from_parity, quote_implied_vols
from src.vix_calibration import ExpiryQuotes


def days_to(day: str, expiry: str) -> int:
    """Calendar days from ``day`` to ``expiry`` (both YYYY-MM-DD)."""
    return (date.fromisoformat(expiry) - date.fromisoformat(day)).days


def load_expiry_quotes(root: str, day: str, expiries: tuple[str, ...], max_strike: float = np.inf
                       ) -> tuple[list[ExpiryQuotes], np.ndarray]:
    """Cleaned call-equivalent quotes with implied vols for each expiry, and the expiries in days from ``day``.

    Quotes of the monthly series (root) are used when listed, otherwise those of the weekly series (root + 'W').
    The forward of every expiry is implied by put-call parity of its own quotes (zero rates).
    """
    out, days = [], []
    for expiry in expiries:
        chain = load_option_chain(root, expiry, day)
        chain = chain[chain.series == (root if (chain.series == root).any() else root + "W")]
        forward = forward_from_parity(chain)
        d = days_to(day, expiry)
        quotes = quote_implied_vols(clean_call_quotes(chain, forward, max_strike), forward, d / DAYS_PER_YEAR)
        out.append(ExpiryQuotes(d / DAYS_PER_YEAR, forward, quotes))
        days.append(d)
    return out, np.array(days)
