"""Market-data access for the SPX/VIX option experiments (paper Section 4.1).

Option contracts and end-of-day bid/ask quotes come from the Massive REST API
(https://api.massive.com, Bearer authentication with MASSIVE_API_KEY). Spot levels of the
VIX and SPX indices come from Yahoo Finance, because the Massive plan used here has no
entitlement for index bars. Downloads are cached outside the repository.

The QuantX Dataloader (https://quantx-api.limex.pro/apis/dataloader) serves OHLCV bars only;
the experiments need option quotes, so it is not called here.
"""

import os
import re
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import date, datetime, time as dtime
from pathlib import Path
from zoneinfo import ZoneInfo

import pandas as pd
import requests
from dotenv import load_dotenv

MASSIVE_ROOT = "https://api.massive.com"
CACHE_DIR = Path(os.environ.get("VDV_CACHE_DIR", "/tmp/vdv_cache"))  # outside the repository
SNAPSHOT_TIME_ET = dtime(16, 30)  # end-of-day snapshot 4:30 PM ET; paper Section 4.1
MAX_PARALLEL = 4  # concurrent quote requests
RETRY_STATUSES = {429, 500, 502, 503, 504}

OPTION_ROOT = re.compile(r"([A-Z]+)\d{6}[CP]")  # option root (e.g. SPX, SPXW, VIX, VIXW) of an OCC-style ticker


class MarketDataError(RuntimeError):
    """A failed market-data request or an unexpectedly empty answer."""


def _massive_headers() -> dict[str, str]:
    load_dotenv()
    key = os.environ.get("MASSIVE_API_KEY")
    if not key:
        raise MarketDataError("MASSIVE_API_KEY must be set")
    return {"Authorization": f"Bearer {key}"}


def _get(path_or_url: str, params: dict | None = None, session: requests.Session | None = None) -> dict:
    """GET with bounded retries on transient statuses; raises on any other failure."""
    url = path_or_url if path_or_url.startswith("http") else MASSIVE_ROOT + path_or_url
    getter = session.get if session is not None else requests.get
    for attempt in range(5):
        response = getter(url, params=params, headers=_massive_headers(), timeout=60)
        if response.status_code not in RETRY_STATUSES:
            break
        time.sleep(float(response.headers.get("Retry-After") or 2 ** attempt))
    if response.status_code != 200:
        raise MarketDataError(f"{url}: HTTP {response.status_code} {response.text[:200]}")
    return response.json()


def snapshot_utc(day: str) -> str:
    """UTC timestamp (ISO 8601) of 4:30 PM New York time on ``day`` (YYYY-MM-DD)."""
    local = datetime.combine(date.fromisoformat(day), SNAPSHOT_TIME_ET, tzinfo=ZoneInfo("America/New_York"))
    return local.astimezone(ZoneInfo("UTC")).strftime("%Y-%m-%dT%H:%M:%SZ")


def list_contracts(underlying: str, expiry: str, as_of: str) -> pd.DataFrame:
    """European call/put contracts of ``underlying`` expiring on ``expiry``, listed as of ``as_of``.

    Columns: ticker, contract_type ('call'/'put'), strike_price. Follows ``next_url`` pagination.
    """
    params = {"underlying_ticker": underlying, "as_of": as_of, "expiration_date": expiry, "limit": 1000}
    rows: list[dict] = []
    url, seen = "/v3/reference/options/contracts", set()
    while url and url not in seen:
        seen.add(url)
        answer = _get(url, params)
        rows += answer.get("results", [])
        url, params = answer.get("next_url"), None
    frame = pd.DataFrame(rows)
    if frame.empty:
        return pd.DataFrame(columns=["ticker", "contract_type", "strike_price"])
    return frame[["ticker", "contract_type", "strike_price"]].astype({"strike_price": float})


def last_quote(ticker: str, until_utc: str, session: requests.Session | None = None) -> tuple[float, float, int] | None:
    """Last NBBO bid, ask and SIP timestamp (ns) of an option at or before ``until_utc``; None if none."""
    answer = _get(f"/v3/quotes/{ticker}", {"timestamp.lte": until_utc, "order": "desc", "limit": 1}, session)
    results = answer.get("results") or []
    if not results:
        return None
    q = results[0]
    return float(q["bid_price"]), float(q["ask_price"]), int(q["sip_timestamp"])


def load_option_chain(root: str, expiry: str, day: str, use_cache: bool = True) -> pd.DataFrame:
    """End-of-day (4:30 PM ET) bid/ask quotes of all calls and puts of one expiry.

    Args:
        root: Massive underlying ticker ('VIX', 'SPX' or 'SPXW').
        expiry: expiration date YYYY-MM-DD.
        day: snapshot date YYYY-MM-DD.
    Returns:
        DataFrame with columns series (option root), strike, type ('C'/'P'), bid, ask, quote_time (UTC); contracts
        without any quote before the snapshot are dropped.
    """
    path = CACHE_DIR / f"{root}_{expiry}_{day}.csv"
    if use_cache and path.exists():
        return pd.read_csv(path)
    contracts = list_contracts(root, expiry, day)
    if contracts.empty:
        raise MarketDataError(f"no {root} contracts expiring {expiry} as of {day}")
    until = snapshot_utc(day)
    session = requests.Session()

    def fetch(row: pd.Series) -> dict | None:
        quote = last_quote(row.ticker, until, session)
        if quote is None:
            return None
        bid, ask, ts = quote
        return {"series": OPTION_ROOT.match(row.ticker.split(":")[1]).group(1), "strike": row.strike_price, "type": row.contract_type[0].upper(), "bid": bid, "ask": ask,
                "quote_time": pd.Timestamp(ts, unit="ns", tz="UTC")}

    with ThreadPoolExecutor(MAX_PARALLEL) as pool:
        rows = [r for r in pool.map(fetch, [r for _, r in contracts.iterrows()]) if r is not None]
    if not rows:
        raise MarketDataError(f"no quotes for {root} {expiry} before {until}")
    chain = pd.DataFrame(rows).sort_values(["type", "strike"], ignore_index=True)
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    chain.to_csv(path, index=False)
    return chain


def load_index_close(symbol: str, day: str) -> float:
    """Official close of a Yahoo Finance index symbol ('^VIX', '^GSPC') on ``day``."""
    import yfinance as yf  # imported here: only needed when spot levels are requested

    end = (date.fromisoformat(day) + pd.Timedelta(days=3)).isoformat()
    bars = yf.download(symbol, start=day, end=end, progress=False, auto_adjust=False)
    if bars.empty:
        raise MarketDataError(f"no Yahoo Finance bars for {symbol} on {day}")
    close = bars["Close"].squeeze()
    if pd.Timestamp(day) not in close.index:
        raise MarketDataError(f"{symbol} has no bar on {day}")
    return float(close.loc[pd.Timestamp(day)])
