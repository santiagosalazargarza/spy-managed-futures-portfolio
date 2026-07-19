"""
data.py

Loads daily returns for a simple core-satellite portfolio: SPY (the
core, full market beta) and a managed futures / CTA proxy ETF (the
satellite diversifier).

- `load_market_data()` -- REAL daily prices via Yahoo Finance.
- `generate_synthetic_data()` -- synthetic returns, used ONLY as an
  offline fallback when real data can't be fetched.
- `load_data()` -- convenience wrapper the app calls: tries real data
  first, falls back to synthetic on failure, and reports which source
  was actually used and whether the CTA sleeve was included.

One real, non-obvious data-quality issue is handled explicitly: the CTA
sleeve (DBMF, the iMGP DBi Managed Futures Strategy ETF -- a real,
liquid ETF that seeks to replicate a basket of CTA/trend-following
hedge funds) launched May 8, 2019. `cta_available()` reports whether a
requested start date predates that, so the app can disable the sleeve
rather than pull a column full of NaNs.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

MARKET_TICKER = "SPY"

CTA_TICKER = "DBMF"
CTA_NAME = "Managed Futures (DBMF)"
CTA_INCEPTION = "2019-05-08"

# Historical stress regimes, used for LABELING/SHADING charts and for
# calibrating the synthetic fallback and Monte Carlo engines. These
# apply whether the underlying data is real or synthetic; for real
# data the actual event is already in the numbers, these just annotate
# where it is.
REGIMES = {
    "GFC (2007-09)": {
        "start": "2007-10-09", "end": "2009-03-09",
        "market_mean": -0.0009, "market_vol": 0.023,
    },
    "COVID Crash (2020)": {
        "start": "2020-02-19", "end": "2020-04-07",
        "market_mean": -0.014, "market_vol": 0.045,
    },
    "2022 Rate Hikes": {
        "start": "2022-01-03", "end": "2022-10-14",
        "market_mean": -0.0006, "market_vol": 0.016,
    },
}
NORMAL_REGIME = {"market_mean": 0.0004, "market_vol": 0.009}


def get_regime_periods(dates: pd.DatetimeIndex | None = None) -> list[dict]:
    """Return the historical regime periods (name, start, end), clipped
    to `dates` if provided. Used to shade/label GFC, COVID, and the
    2022 rate-hike window on the dashboard, real or synthetic data."""
    periods = []
    for name, params in REGIMES.items():
        start, end = pd.Timestamp(params["start"]), pd.Timestamp(params["end"])
        if dates is not None:
            if end < dates.min() or start > dates.max():
                continue
            start, end = max(start, dates.min()), min(end, dates.max())
        periods.append({"name": name, "start": start, "end": end})
    return periods


def cta_available(start: str) -> bool:
    """Whether the CTA sleeve (DBMF, inception 2019-05-08) has history
    back to the requested start date."""
    return pd.Timestamp(start) >= pd.Timestamp(CTA_INCEPTION)


def load_market_data(
    start: str = "2019-05-09", end: str | None = None, include_cta: bool = True
) -> pd.DataFrame:
    """
    Pull REAL daily adjusted close prices for SPY and (if requested and
    available) DBMF from Yahoo Finance, returning daily simple returns.
    Requires internet access; raises if the download fails or comes
    back empty (callers should catch and fall back to
    `generate_synthetic_data`, which `load_data` does automatically).
    """
    import yfinance as yf

    tickers = [MARKET_TICKER]
    if include_cta and cta_available(start):
        tickers = tickers + [CTA_TICKER]

    raw = yf.download(tickers, start=start, end=end, interval="1d", progress=False)["Close"]
    if raw is None or raw.empty:
        raise ValueError("Yahoo Finance returned no data -- check internet access / ticker validity.")
    returns = raw.pct_change().dropna(how="all")
    returns = returns.dropna(how="any")
    if returns.empty:
        raise ValueError("Yahoo Finance data did not align to any common trading dates.")
    return returns


def generate_synthetic_data(
    start_date: str = "2019-05-09",
    n_days: int = 5400,
    seed: int = 11,
    include_cta: bool = True,
) -> pd.DataFrame:
    """
    Generate synthetic daily returns for SPY and (if requested) a
    stylized CTA proxy. OFFLINE FALLBACK ONLY, used when real data
    can't be fetched. Embeds the same three named stress regimes as
    `REGIMES` at their real calendar dates, but these are STYLIZED
    stand-ins, not real data.

    The synthetic CTA leg reflects the documented, real behavior
    pattern of trend-following managed futures during 2022
    specifically (a genuinely differentiated "crisis alpha" regime --
    positive returns while both stocks and bonds fell) vs. a sharp,
    whipsaw-prone equity panic like COVID (a tougher environment for
    trend-following) -- modest positive drift normally, a pronounced
    POSITIVE drift and lower vol during "2022 Rate Hikes," roughly
    flat/noisier during "COVID Crash." This is a stylized illustration
    of a real, documented pattern, not a fitted/calibrated model.
    """
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range(start_date, periods=n_days)
    n = len(dates)

    market_mean_arr = np.full(n, NORMAL_REGIME["market_mean"])
    market_vol_arr = np.full(n, NORMAL_REGIME["market_vol"])
    cta_mean_arr = np.full(n, 0.0002)
    cta_vol_arr = np.full(n, 0.006)

    for name, params in REGIMES.items():
        mask = (dates >= pd.Timestamp(params["start"])) & (dates <= pd.Timestamp(params["end"]))
        market_mean_arr[mask] = params["market_mean"]
        market_vol_arr[mask] = params["market_vol"]

        if name == "2022 Rate Hikes":
            cta_mean_arr[mask] = 0.0011
            cta_vol_arr[mask] = 0.0055
        elif name == "COVID Crash (2020)":
            cta_mean_arr[mask] = 0.0001
            cta_vol_arr[mask] = 0.014
        elif name == "GFC (2007-09)":
            cta_mean_arr[mask] = 0.0006
            cta_vol_arr[mask] = 0.010

    data = {MARKET_TICKER: rng.normal(market_mean_arr, market_vol_arr)}
    if include_cta:
        data[CTA_TICKER] = rng.normal(cta_mean_arr, cta_vol_arr)

    return pd.DataFrame(data, index=dates)


def load_data(
    start: str = "2019-05-09",
    end: str | None = None,
    prefer_real: bool = True,
    synthetic_seed: int = 11,
    include_cta: bool = True,
) -> tuple[pd.DataFrame, str, bool]:
    """
    Convenience wrapper for the app: try real Yahoo Finance data first
    (if `prefer_real`), fall back to synthetic data on any failure.

    Returns (returns_df, source_label, cta_included).
    """
    cta_ok = include_cta and cta_available(start)

    if prefer_real:
        try:
            df = load_market_data(start=start, end=end, include_cta=cta_ok)
            cta_included = cta_ok and CTA_TICKER in df.columns
            return df, "real", cta_included
        except Exception:
            pass

    n_days = 5400 if end is None else max(252, (pd.Timestamp(end) - pd.Timestamp(start)).days * 5 // 7)
    df = generate_synthetic_data(start_date=start, n_days=n_days, seed=synthetic_seed, include_cta=cta_ok)
    source = "synthetic (fallback)" if prefer_real else "synthetic"
    return df, source, cta_ok