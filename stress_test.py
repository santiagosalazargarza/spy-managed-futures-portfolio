"""
stress_test.py

Monte Carlo scenario engine for the core-satellite portfolio: SPY core
+ managed futures (CTA) sleeve. Both legs are modeled directly as their
own i.i.d. regime-conditional return series (no factor model / betas
needed, since neither leg is built from one) at two horizons:

  - 60-day scenario fan charts (`simulate_iid_paths`, `path_
    percentiles`): simulates SPY and the CTA sleeve forward under three
    named regimes.
  - 50-year long-horizon simulation (`long_horizon_simulation`): models
    stress as ONE-TIME deterministic events at chosen points in the
    50-year horizon (e.g. "a single COVID-like crisis at year 15"),
    rather than a recurring random regime -- every simulated path gets
    the same event(s) at the same time; what varies path to path is
    the actual random returns realized during that window.

Two distinct stress regimes (Crisis vs. Rate-Shock), not one, because a
sharp equity panic (COVID-like) and a grinding, rate-driven selloff
(2022-like) are genuinely different environments for a managed futures
sleeve specifically: real DBMF data shows 2022 was one of its best
years (positive while stocks AND bonds fell), while a sudden liquidity
panic like March 2020 is a much less favorable environment for
trend-following. `estimate_regime_return_stats` pulls these empirical
CTA regime stats directly from real data when available, rather than
assuming the pattern.
"""

from __future__ import annotations

import numpy as np
import pandas as pd


def simulate_iid_paths(
    mean: float, vol: float, n_days: int = 60, n_simulations: int = 500, seed: int = 7
) -> np.ndarray:
    """
    Simulate a simple i.i.d. Normal daily-return path (no factor
    structure) -- used for both SPY and the CTA sleeve, neither of
    which is built from per-asset betas/residuals. Returns cumulative
    return paths, shape (n_simulations, n_days).
    """
    rng = np.random.default_rng(seed)
    daily = rng.normal(mean, vol, (n_simulations, n_days))
    return np.cumprod(1 + daily, axis=1) - 1


def path_percentiles(paths: np.ndarray, percentiles: tuple = (5, 25, 50, 75, 95)) -> pd.DataFrame:
    """Collapse a (n_simulations x n_days) path array into percentile
    bands at each day, for fan-chart plotting."""
    pct_array = np.percentile(paths, percentiles, axis=0)
    return pd.DataFrame(pct_array.T, columns=[f"p{p}" for p in percentiles])


def estimate_regime_return_stats(series: pd.Series, regime_periods: list[dict]) -> dict:
    """
    Compute empirical mean/vol of `series` (e.g. the CTA sleeve's real
    daily returns) within each named historical regime period, plus the
    remaining "Normal" (non-regime) dates. Only returns an entry for a
    regime if the series actually has enough data there (e.g. DBMF has
    none during the 2007-09 GFC, since it didn't exist yet) -- callers
    should fall back to a stylized default for any regime not present
    here, rather than assume coverage.

    Returns {regime_name_or_"Normal": {"mean": ..., "vol": ..., "n_obs": ...}}.
    """
    out = {}
    covered = pd.Series(False, index=series.index)
    for period in regime_periods:
        mask = (series.index >= period["start"]) & (series.index <= period["end"])
        sub = series[mask].dropna()
        covered |= mask
        if len(sub) >= 5:
            out[period["name"]] = {"mean": float(sub.mean()), "vol": float(sub.std()), "n_obs": int(len(sub))}
    normal_sub = series[~covered].dropna()
    if len(normal_sub) >= 5:
        out["Normal"] = {"mean": float(normal_sub.mean()), "vol": float(normal_sub.std()), "n_obs": int(len(normal_sub))}
    return out


# Stylized fallback CTA regime stats (daily), used whenever real,
# empirically-estimated stats aren't available for a given regime (not
# enough real history, or running on the synthetic fallback). Mirrors
# the documented real pattern: modest positive drift normally, a
# pronounced tailwind during a grinding rate-hike-style selloff, and
# roughly flat/noisier behavior during a sharp panic.
DEFAULT_CTA_REGIME_STATS = {
    "Normal": {"mean": 0.0002, "vol": 0.006},
    "Crisis": {"mean": 0.0001, "vol": 0.014},
    "RateShock": {"mean": 0.0011, "vol": 0.0055},
}

# Stylized SPY regime stats (daily), matching data.REGIMES.
DEFAULT_SPY_REGIME_STATS = {
    "Normal": {"mean": 0.0004, "vol": 0.009},
    "Crisis": {"mean": -0.014, "vol": 0.045},
    "RateShock": {"mean": -0.0006, "vol": 0.016},
}


def long_horizon_simulation(
    n_years: int = 50,
    n_simulations: int = 1000,
    include_crisis_event: bool = True,
    crisis_event_year: float = 15.0,
    crisis_duration_months: int = 2,
    include_rate_shock_event: bool = True,
    rate_shock_event_year: float = 35.0,
    rate_shock_duration_months: int = 9,
    spy_pct: float = 1.0,
    cta_pct: float = 0.0,
    cta_regime_stats: dict | None = None,
    seed: int = 99,
) -> dict:
    """
    Long-horizon (default 50-year) Monte Carlo simulation of the
    core-satellite portfolio: `spy_pct` in SPY, `cta_pct` in the
    managed-futures/CTA sleeve. Default (spy_pct=1, cta_pct=0)
    reproduces a pure SPY buy-and-hold simulation.

    Stress is modeled as ONE-TIME, deterministically-timed events -- "a
    single COVID-like crisis happens at year `crisis_event_year`"
    and/or "a single 2022-like rate shock happens at year `rate_shock_
    event_year`" -- rather than a recurring Markov chain where a
    crisis-type regime could randomly trigger many times (or not at
    all) over the horizon. Every simulated path gets the SAME event(s)
    at the SAME point in time (so the fan chart shows a visible, shared
    dip/kink there); what varies path to path is the actual random
    returns realized during that window, not whether or when it
    happens. Both events default ON (crisis at year 15, rate shock at
    year 35) so the CTA sleeve's documented differentiation between the
    two regime types is visible by default; either can be toggled off
    independently. Outside these fixed windows, every month uses
    Normal-regime parameters -- there's no probabilistic background
    crisis risk in this design.

    `cta_regime_stats`, if provided, should be a dict like
    `DEFAULT_CTA_REGIME_STATS` (keys "Normal"/"Crisis"/"RateShock",
    each with daily "mean"/"vol") -- typically built by mapping
    `estimate_regime_return_stats(real_cta_returns, regime_periods)`
    onto those three keys, falling back to `DEFAULT_CTA_REGIME_STATS`
    for any regime without enough real history.

    Returns combined/SPY/CTA percentile paths, the combined portfolio's
    probability of beating SPY alone at the horizon, and realized
    annualized vols.
    """
    rng = np.random.default_rng(seed)
    n_months = n_years * 12

    cta_stats = dict(DEFAULT_CTA_REGIME_STATS)
    if cta_regime_stats:
        for k, v in cta_regime_stats.items():
            if k in cta_stats and v:
                cta_stats[k] = v
    spy_stats = DEFAULT_SPY_REGIME_STATS

    # Monthly regime params (approximated from daily params, scaled to monthly).
    spy_normal_mean, spy_normal_vol = spy_stats["Normal"]["mean"] * 21, spy_stats["Normal"]["vol"] * np.sqrt(21)
    spy_crisis_mean, spy_crisis_vol = spy_stats["Crisis"]["mean"] * 21, spy_stats["Crisis"]["vol"] * np.sqrt(21)
    spy_rate_shock_mean = spy_stats["RateShock"]["mean"] * 21
    spy_rate_shock_vol = spy_stats["RateShock"]["vol"] * np.sqrt(21)

    cta_normal_mean, cta_normal_vol = cta_stats["Normal"]["mean"] * 21, cta_stats["Normal"]["vol"] * np.sqrt(21)
    cta_crisis_mean, cta_crisis_vol = cta_stats["Crisis"]["mean"] * 21, cta_stats["Crisis"]["vol"] * np.sqrt(21)
    cta_rate_shock_mean = cta_stats["RateShock"]["mean"] * 21
    cta_rate_shock_vol = cta_stats["RateShock"]["vol"] * np.sqrt(21)

    # Build a per-month regime label (0=Normal, 1=Crisis, 2=Rate-Shock),
    # IDENTICAL for every simulated path -- only the timing is fixed;
    # the realized returns within each window are still random per path.
    regime = np.zeros(n_months, dtype=int)
    if include_crisis_event:
        start = max(0, min(n_months - 1, int(round(crisis_event_year * 12))))
        end = min(n_months, start + crisis_duration_months)
        regime[start:end] = 1
    if include_rate_shock_event:
        start2 = max(0, min(n_months - 1, int(round(rate_shock_event_year * 12))))
        end2 = min(n_months, start2 + rate_shock_duration_months)
        regime[start2:end2] = 2

    spy_mean_arr = np.where(regime == 1, spy_crisis_mean, np.where(regime == 2, spy_rate_shock_mean, spy_normal_mean))
    spy_vol_arr = np.where(regime == 1, spy_crisis_vol, np.where(regime == 2, spy_rate_shock_vol, spy_normal_vol))
    cta_mean_arr = np.where(regime == 1, cta_crisis_mean, np.where(regime == 2, cta_rate_shock_mean, cta_normal_mean))
    cta_vol_arr = np.where(regime == 1, cta_crisis_vol, np.where(regime == 2, cta_rate_shock_vol, cta_normal_vol))

    spy_ret = rng.normal(spy_mean_arr[None, :], spy_vol_arr[None, :], size=(n_simulations, n_months))
    cta_ret = rng.normal(cta_mean_arr[None, :], cta_vol_arr[None, :], size=(n_simulations, n_months))
    combined_ret = spy_pct * spy_ret + cta_pct * cta_ret

    combined_paths = np.cumprod(1 + combined_ret, axis=1) - 1
    spy_paths = np.cumprod(1 + spy_ret, axis=1) - 1
    cta_paths = np.cumprod(1 + cta_ret, axis=1) - 1

    terminal_combined = 1 + combined_paths[:, -1]
    terminal_spy = 1 + spy_paths[:, -1]

    return {
        "combined_percentiles": path_percentiles(combined_paths),
        "spy_percentiles": path_percentiles(spy_paths),
        "cta_percentiles": path_percentiles(cta_paths),
        "n_months": n_months,
        "combined_annual_vol": float(combined_ret.std() * np.sqrt(12)),
        "spy_annual_vol": float(spy_ret.std() * np.sqrt(12)),
        "prob_outperform": float((terminal_combined > terminal_spy).mean()),
        "terminal_combined_wealth": terminal_combined,
        "terminal_spy_wealth": terminal_spy,
        "spy_pct": spy_pct,
        "cta_pct": cta_pct,
        "include_crisis_event": include_crisis_event,
        "crisis_event_year": crisis_event_year if include_crisis_event else None,
        "include_rate_shock_event": include_rate_shock_event,
        "rate_shock_event_year": rate_shock_event_year if include_rate_shock_event else None,
    }