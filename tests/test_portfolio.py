"""
tests/test_portfolio.py

Unit tests for the simplified core-satellite portfolio (SPY core + CTA
satellite): data loading and CTA-inception handling, return blending
and performance stats, the ex-post alpha/beta regression, and the
50-year long-horizon simulation's one-time crisis/rate-shock events.

Run with:  pytest tests/
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from data import (
    CTA_TICKER,
    MARKET_TICKER,
    cta_available,
    generate_synthetic_data,
    get_regime_periods,
    load_data,
)
from factor_model import regression_alpha_beta
from backtest import blend_returns, performance_summary, return_stats
from stress_test import (
    estimate_regime_return_stats,
    long_horizon_simulation,
    path_percentiles,
    simulate_iid_paths,
)


# ---------------------------------------------------------------------------
# data.py -- CTA inception handling and real/synthetic fallback
# ---------------------------------------------------------------------------

def test_cta_available_respects_inception_date():
    assert cta_available("2019-05-09") is True
    assert cta_available("2019-01-01") is False
    assert cta_available("2010-01-01") is False


def test_synthetic_data_includes_cta_only_when_requested():
    with_cta = generate_synthetic_data(start_date="2019-05-09", n_days=500, seed=3, include_cta=True)
    without_cta = generate_synthetic_data(start_date="2019-05-09", n_days=500, seed=3, include_cta=False)
    assert CTA_TICKER in with_cta.columns
    assert CTA_TICKER not in without_cta.columns
    assert MARKET_TICKER in with_cta.columns and MARKET_TICKER in without_cta.columns


def test_load_data_falls_back_to_synthetic_when_real_disabled():
    df, source, cta_included = load_data(start="2019-05-09", prefer_real=False)
    assert source == "synthetic"
    assert not df.empty
    assert MARKET_TICKER in df.columns
    assert cta_included is True  # 2019-05-09 postdates DBMF's inception


def test_load_data_excludes_cta_before_inception():
    df, source, cta_included = load_data(start="2010-01-01", prefer_real=False)
    assert cta_included is False
    assert CTA_TICKER not in df.columns


def test_regime_periods_cover_expected_windows():
    df = generate_synthetic_data(start_date="2005-01-01", n_days=5000, seed=1, include_cta=False)
    periods = get_regime_periods(df.index)
    names = {p["name"] for p in periods}
    assert "GFC (2007-09)" in names
    assert "COVID Crash (2020)" in names
    assert "2022 Rate Hikes" in names
    for p in periods:
        assert df.index.min() <= p["start"] <= p["end"] <= df.index.max()


# ---------------------------------------------------------------------------
# backtest.py -- return stats and blending
# ---------------------------------------------------------------------------

def test_return_stats_volatility_drag_non_negative():
    rng = np.random.default_rng(0)
    idx = pd.bdate_range("2020-01-01", periods=2000)
    returns = pd.Series(rng.normal(0.0004, 0.01, len(idx)), index=idx)
    stats = return_stats(returns)
    assert stats["volatility_drag"] >= -1e-9


def test_blend_returns_weighted_combination():
    idx = pd.date_range("2024-01-01", periods=5, freq="B")
    a = pd.Series([0.01, 0.02, -0.01, 0.0, 0.03], index=idx)
    b = pd.Series([0.00, 0.01, 0.01, -0.02, 0.02], index=idx)
    blended = blend_returns({"a": a, "b": b}, {"a": 0.7, "b": 0.3})
    expected = 0.7 * a + 0.3 * b
    pd.testing.assert_series_equal(blended, expected, check_names=False)


def test_blend_returns_aligns_on_common_dates_only():
    """A later-inception series (like the CTA leg) shouldn't inject NaNs
    into the blend -- blend_returns should align on the intersection."""
    idx_long = pd.date_range("2020-01-01", periods=10, freq="B")
    idx_short = idx_long[5:]
    a = pd.Series(np.arange(10) * 0.01, index=idx_long)
    b = pd.Series(np.arange(5) * 0.02, index=idx_short)
    blended = blend_returns({"a": a, "b": b}, {"a": 0.5, "b": 0.5})
    assert len(blended) == 5
    assert not blended.isna().any()


def test_performance_summary_multiple_series():
    rng = np.random.default_rng(1)
    idx = pd.bdate_range("2020-01-01", periods=1000)
    spy = pd.Series(rng.normal(0.0004, 0.009, len(idx)), index=idx)
    cta = pd.Series(rng.normal(0.0002, 0.006, len(idx)), index=idx)
    combined = 0.8 * spy + 0.2 * cta
    summary = performance_summary({"Combined": combined, "SPY": spy, "CTA": cta})
    assert set(summary.index) == {"Combined", "SPY", "CTA"}
    assert "sharpe_ratio" in summary.columns


# ---------------------------------------------------------------------------
# factor_model.py -- ex-post alpha/beta regression
# ---------------------------------------------------------------------------

def test_regression_alpha_beta_recovers_known_parameters():
    rng = np.random.default_rng(0)
    market = pd.Series(rng.normal(0.0004, 0.01, 2000))
    true_beta, true_alpha = 0.35, 0.0003
    noise = rng.normal(0, 0.002, 2000)
    series = true_alpha + true_beta * market + noise

    result = regression_alpha_beta(series, market)
    assert result["beta"] == pytest.approx(true_beta, abs=0.05)
    assert result["alpha_daily"] == pytest.approx(true_alpha, abs=0.0005)
    assert 0.0 <= result["r_squared"] <= 1.0


def test_regression_alpha_beta_low_beta_for_uncorrelated_series():
    """A series constructed with no dependence on the market at all
    (like the CTA sleeve conceptually) should regress to a beta near 0."""
    rng = np.random.default_rng(2)
    market = pd.Series(rng.normal(0.0004, 0.01, 2000))
    independent = pd.Series(rng.normal(0.0002, 0.006, 2000))
    result = regression_alpha_beta(independent, market)
    assert abs(result["beta"]) < 0.1


# ---------------------------------------------------------------------------
# stress_test.py -- percentiles, CTA regime-stat estimation, one-time events
# ---------------------------------------------------------------------------

def test_path_percentiles_are_monotonic_across_columns():
    rng = np.random.default_rng(0)
    paths = rng.normal(0, 1, (500, 20)).cumsum(axis=1)
    pct = path_percentiles(paths)
    for i in range(len(pct)):
        row = pct.iloc[i]
        assert row["p5"] <= row["p25"] <= row["p50"] <= row["p75"] <= row["p95"]


def test_simulate_iid_paths_shape():
    paths = simulate_iid_paths(0.0004, 0.01, n_days=30, n_simulations=100)
    assert paths.shape == (100, 30)


def test_estimate_regime_return_stats_only_covers_available_history():
    cta_data = generate_synthetic_data(start_date="2019-05-09", n_days=1400, seed=7, include_cta=True)
    regime_periods = get_regime_periods(cta_data.index)
    stats = estimate_regime_return_stats(cta_data[CTA_TICKER], regime_periods)
    # GFC predates this window entirely -- should not appear.
    assert "GFC (2007-09)" not in stats
    assert "COVID Crash (2020)" in stats
    assert "2022 Rate Hikes" in stats
    assert stats["2022 Rate Hikes"]["n_obs"] > 0


def test_long_horizon_default_pure_spy_matches_zero_cta():
    """spy_pct=1, cta_pct=0 (the default) should make the combined
    portfolio behave identically to SPY alone."""
    result = long_horizon_simulation(
        n_years=20, n_simulations=300, seed=1,
        spy_pct=1.0, cta_pct=0.0,
        include_crisis_event=False, include_rate_shock_event=False,
    )
    np.testing.assert_allclose(
        result["terminal_combined_wealth"], result["terminal_spy_wealth"], rtol=1e-10
    )


def test_long_horizon_blend_reduces_vol_relative_to_pure_spy():
    result = long_horizon_simulation(
        n_years=20, n_simulations=1000, seed=1,
        spy_pct=0.8, cta_pct=0.2,
        include_crisis_event=False, include_rate_shock_event=False,
    )
    assert result["combined_annual_vol"] < result["spy_annual_vol"]


def test_long_horizon_event_hits_exactly_at_chosen_year():
    """Stress is a deterministic ONE-TIME event at a chosen year, identical
    across every simulated path -- not a recurring random regime. Confirm
    the median path actually dips within the crisis event's window relative
    to a run with no events at all."""
    with_event = long_horizon_simulation(
        n_years=30, n_simulations=1000, seed=1,
        spy_pct=1.0, cta_pct=0.0,
        include_crisis_event=True, crisis_event_year=10.0, crisis_duration_months=2,
        include_rate_shock_event=False,
    )
    no_events = long_horizon_simulation(
        n_years=30, n_simulations=1000, seed=1,
        spy_pct=1.0, cta_pct=0.0,
        include_crisis_event=False, include_rate_shock_event=False,
    )
    spy_with_event = with_event["spy_percentiles"]["p50"]
    spy_no_events = no_events["spy_percentiles"]["p50"]
    crisis_month = 120  # year 10, 0-indexed months
    assert spy_with_event.iloc[crisis_month] < spy_no_events.iloc[crisis_month] - 0.02
    assert with_event["crisis_event_year"] == 10.0
    assert with_event["rate_shock_event_year"] is None
    assert no_events["crisis_event_year"] is None


def test_crisis_and_rate_shock_events_are_independently_toggleable():
    only_crisis = long_horizon_simulation(
        n_years=30, n_simulations=150, seed=5,
        include_crisis_event=True, crisis_event_year=12.0,
        include_rate_shock_event=False,
    )
    only_rate_shock = long_horizon_simulation(
        n_years=30, n_simulations=150, seed=5,
        include_crisis_event=False,
        include_rate_shock_event=True, rate_shock_event_year=20.0,
    )
    both = long_horizon_simulation(
        n_years=30, n_simulations=150, seed=5,
        include_crisis_event=True, crisis_event_year=12.0,
        include_rate_shock_event=True, rate_shock_event_year=20.0,
    )
    assert only_crisis["crisis_event_year"] == 12.0
    assert only_crisis["rate_shock_event_year"] is None
    assert only_rate_shock["crisis_event_year"] is None
    assert only_rate_shock["rate_shock_event_year"] == 20.0
    assert both["crisis_event_year"] == 12.0 and both["rate_shock_event_year"] == 20.0