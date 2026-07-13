"""Universe construction and price data download.

Universe: current S&P 500 constituents (scraped from Wikipedia). Note this
introduces survivorship bias relative to a point-in-time universe — acceptable
for a methodology study, where the comparison (sample vs. denoised covariance)
uses the same universe on both sides.
"""

from __future__ import annotations

import io
from pathlib import Path

import numpy as np
import pandas as pd
import urllib.request
import yfinance as yf

SP500_URL = "https://en.wikipedia.org/wiki/List_of_S%26P_500_companies"


def get_sp500_tickers() -> list[str]:
    """Scrape current S&P 500 constituents from Wikipedia."""
    req = urllib.request.Request(SP500_URL, headers={"User-Agent": "Mozilla/5.0"})
    with urllib.request.urlopen(req) as resp:
        html = resp.read().decode("utf-8")
    table = pd.read_html(io.StringIO(html))[0]
    # Yahoo uses '-' where the exchange symbol has '.' (e.g. BRK.B -> BRK-B)
    return sorted(t.replace(".", "-") for t in table["Symbol"].astype(str))


def download_prices(
    tickers: list[str],
    start: str,
    end: str,
    cache: Path | None = None,
) -> pd.DataFrame:
    """Download daily adjusted close prices, with a local parquet cache."""
    if cache is not None and cache.exists():
        return pd.read_parquet(cache)
    px = yf.download(
        tickers,
        start=start,
        end=end,
        auto_adjust=True,
        progress=False,
        threads=True,
    )["Close"]
    px = px.sort_index()
    if cache is not None:
        cache.parent.mkdir(parents=True, exist_ok=True)
        px.to_parquet(cache)
    return px


def clean_returns(
    prices: pd.DataFrame,
    min_coverage: float = 0.99,
) -> pd.DataFrame:
    """Log returns for tickers with near-complete history.

    Drops tickers missing more than (1 - min_coverage) of trading days over
    the sample (IPOs, delistings, chronic data gaps), then forward-fills
    isolated gaps before differencing.
    """
    coverage = prices.notna().mean()
    keep = coverage[coverage >= min_coverage].index
    px = prices[keep].ffill()
    rets = np.log(px).diff().iloc[1:]
    rets = rets.dropna(axis=1)
    return rets
