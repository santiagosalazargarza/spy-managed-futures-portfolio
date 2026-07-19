"""
backtest.py

Performance statistics and return-blending for the core-satellite
portfolio (SPY + CTA sleeve). No optimizer or walk-forward rebalancing
here -- both legs are held directly (SPY as buy-and-hold, CTA as the
ETF's own realized returns), so "backtest" here just means computing
and comparing realized performance, not re-solving anything at each
rebalance date.
"""

from __future__ import annotations

import numpy as np
import pandas as pd


def return_stats(returns: pd.Series, periods_per_year: int = 252) -> dict:
    """
    Standard performance stats for a single return series: arithmetic
    vs. geometric annualized return (and the volatility-drag gap
    between them), annualized vol, Sharpe, and max drawdown.
    """
    returns = returns.dropna()
    mean_daily = returns.mean()
    # IMPORTANT: annualize the arithmetic mean via compounding
    # ((1+mean)^N - 1), not by linear scaling (mean*N). Mixing a
    # linearly-scaled "arithmetic annual" against a properly compounded
    # "geometric annual" breaks the AM-GM guarantee that geometric
    # return can never exceed arithmetic return for a series with any
    # variance -- caught early in this project by a test that found a
    # negative "drag" for the market series before this fix. Using the
    # same compounding convention for both restores the exact inequality.
    arithmetic_annual = (1 + mean_daily) ** periods_per_year - 1
    vol_annual = returns.std() * np.sqrt(periods_per_year)
    geometric_annual = (1 + returns).prod() ** (periods_per_year / len(returns)) - 1
    sharpe = (mean_daily / returns.std()) * np.sqrt(periods_per_year) if returns.std() > 0 else 0.0
    cumulative = (1 + returns).cumprod()
    running_max = cumulative.cummax()
    max_drawdown = ((cumulative - running_max) / running_max).min()
    volatility_drag = arithmetic_annual - geometric_annual
    return {
        "arithmetic_return": arithmetic_annual,
        "geometric_return": geometric_annual,
        "volatility_drag": volatility_drag,
        "annual_vol": vol_annual,
        "sharpe_ratio": sharpe,
        "max_drawdown": max_drawdown,
    }


def performance_summary(named_returns: dict[str, pd.Series], periods_per_year: int = 252) -> pd.DataFrame:
    """
    Performance comparison table for any set of named return series
    (e.g. {"Combined (SPY+CTA)": ..., "SPY (Buy & Hold)": ..., "CTA
    Sleeve Alone": ...}).
    """
    rows = {name: return_stats(series, periods_per_year) for name, series in named_returns.items()}
    return pd.DataFrame(rows).T


def blend_returns(returns: dict[str, pd.Series], weights: dict[str, float]) -> pd.Series:
    """
    Combine named return series into a single blended daily return
    series using fixed dollar weights (e.g. SPY core + CTA sleeve).
    Aligns on the intersection of all series' dates (so the CTA leg's
    later inception doesn't inject NaNs). Weights need not sum to
    exactly 1 (the caller can leave a residual as implicit cash), but
    if they exceed 1 that means leverage -- passed straight through
    without extra checks, since the caller (the app) is responsible for
    surfacing that to the user.
    """
    names = [n for n in weights if n in returns]
    aligned = pd.concat([returns[n] for n in names], axis=1, join="inner")
    aligned.columns = names
    blended = sum(aligned[n] * weights[n] for n in names)
    return blended