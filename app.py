"""
app.py

Interactive Streamlit dashboard for a simple core-satellite portfolio:
  - CORE: SPY (full market beta, capturing the equity risk premium)
  - SATELLITE: a managed futures / CTA sleeve (DBMF), a real, liquid
    ETF replicating a basket of trend-following hedge funds

Uses REAL Yahoo Finance data by default (falling back to synthetic
data automatically if it can't be fetched), and covers: performance
comparison with historical regime shading, an ex-post alpha/beta
regression check for the combined portfolio and the CTA sleeve alone,
60-day fan-chart stress testing, a 50-year long-horizon simulation
(with one-time crisis / rate-shock event toggles), and a methodology
page.

Run with:  streamlit run app.py
"""

import warnings

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from backtest import blend_returns, performance_summary
from data import (
    CTA_NAME,
    CTA_TICKER,
    MARKET_TICKER,
    cta_available,
    get_regime_periods,
    load_data,
)
from factor_model import regression_alpha_beta
from stress_test import (
    DEFAULT_CTA_REGIME_STATS,
    DEFAULT_SPY_REGIME_STATS,
    estimate_regime_return_stats,
    long_horizon_simulation,
    path_percentiles,
    simulate_iid_paths,
)

warnings.filterwarnings("ignore")

st.set_page_config(page_title="Core-Satellite Portfolio", layout="wide")

st.title("Core-Satellite Portfolio: SPY + Managed Futures")
st.caption(
    "SPY as the core beta exposure (keeps the equity risk premium), a "
    "managed futures (CTA) sleeve as a diversifying satellite. Uses real "
    "market data by default -- see the Data panel in the sidebar."
)


def metric_with_delta(col, label, value, benchmark_value, value_fmt, higher_is_better=True, note="SPY"):
    """
    st.metric's delta coloring bug, worked around: passing a purely
    descriptive string like "vs -55.2% SPY" as `delta` makes Streamlit's
    naive sign-detection (does the STRING start with '-'?) treat it as
    positive/favorable regardless of what it actually says, since the
    string starts with 'v', not '-'. Fixed by computing a real numeric
    delta and formatting it with an explicit +/- sign, so the string's
    leading character always matches its true sign, and setting
    delta_color to reflect whether higher is actually better for this
    specific metric.
    """
    delta = value - benchmark_value
    delta_str = f"{delta:+{value_fmt}} vs {benchmark_value:{value_fmt}} {note}"
    col.metric(label, f"{value:{value_fmt}}", delta_str, delta_color="normal" if higher_is_better else "inverse")


START_OPTIONS = {
    "2019-05-09": "2019 -- includes the CTA sleeve (DBMF), covers COVID + 2022 (no GFC)",
    "2005-01-01": "2005 -- max history (GFC + COVID + 2022), SPY only, no CTA sleeve",
    "2010-01-01": "2010 -- post-GFC history, SPY only, no CTA sleeve",
}

with st.sidebar:
    st.header("Data")
    prefer_real = st.checkbox(
        "Use real market data (Yahoo Finance)", value=True,
        help="Falls back automatically to synthetic data if real data can't be "
             "fetched (no internet access, Yahoo Finance rate limit, etc.).",
    )
    start_date = st.selectbox(
        "Backtest start date", options=list(START_OPTIONS.keys()),
        format_func=lambda s: START_OPTIONS[s], index=0,
        help="DBMF (the managed futures sleeve) launched May 8, 2019. An "
             "earlier start date means excluding the CTA sleeve entirely.",
    )
    cta_ok = cta_available(start_date)

    st.header("Portfolio Construction")
    cta_pct = st.slider(
        "Managed futures (CTA) allocation", 0.0, 0.50, 0.20 if cta_ok else 0.0, step=0.05,
        disabled=not cta_ok,
        help="Fraction of capital in DBMF. Disabled when the backtest start "
             "date predates DBMF's May 2019 inception." if not cta_ok else
             "Fraction of capital in the managed futures sleeve (DBMF).",
    )
    if not cta_ok:
        cta_pct = 0.0
    spy_pct = max(0.0, 1.0 - cta_pct)
    st.metric("SPY core allocation (remainder)", f"{spy_pct:.0%}")


@st.cache_data(show_spinner=False, ttl=3600)
def load_data_cached(start: str, prefer_real: bool, include_cta: bool):
    return load_data(start=start, prefer_real=prefer_real, include_cta=include_cta)


with st.spinner("Loading market data..."):
    df, data_source, cta_included = load_data_cached(start_date, prefer_real, cta_ok)

with st.sidebar:
    if data_source == "real":
        st.success(f"Live: real Yahoo Finance data from {start_date[:4]}.")
        st.caption(f"CTA sleeve ({CTA_TICKER}): {'included' if cta_included else 'not included'}.")
    else:
        st.warning(
            "Using SYNTHETIC fallback data -- real data fetch failed or was "
            "disabled (no internet access, or Yahoo Finance unreachable). "
            "Results below are illustrative only, not a real backtest."
        )

if cta_pct > 0 and not cta_included:
    cta_pct = 0.0
    spy_pct = 1.0
    st.sidebar.warning("CTA allocation reset to 0% -- CTA sleeve unavailable for this data source/start date.")

regime_periods = get_regime_periods(df.index)
spy_returns = df[MARKET_TICKER]
cta_returns = df[CTA_TICKER] if cta_included and CTA_TICKER in df.columns else None

sleeve_returns = {"SPY (Buy & Hold)": spy_returns}
sleeve_weights = {"SPY (Buy & Hold)": spy_pct}
if cta_included and cta_pct > 0 and cta_returns is not None:
    sleeve_returns["CTA Sleeve Alone (DBMF)"] = cta_returns
    sleeve_weights["CTA Sleeve Alone (DBMF)"] = cta_pct

combined_return = blend_returns(sleeve_returns, sleeve_weights)
combined_cumulative = (1 + combined_return).cumprod()

named_returns = {"Combined (SPY+CTA)": combined_return, **sleeve_returns}
summary = performance_summary(named_returns)

# Empirically calibrate the CTA leg's regime behavior from real data where
# available (falls back to the stylized DEFAULT_CTA_REGIME_STATS otherwise).
cta_regime_stats = None
if cta_included and cta_returns is not None:
    raw_cta_stats = estimate_regime_return_stats(cta_returns, regime_periods)
    cta_regime_stats = {
        "Normal": raw_cta_stats.get("Normal"),
        "Crisis": raw_cta_stats.get("COVID Crash (2020)"),
        "RateShock": raw_cta_stats.get("2022 Rate Hikes"),
    }

tab_backtest, tab_stress, tab_horizon, tab_methodology = st.tabs(
    ["Backtest & Regression", "60-Day Stress Test", "50-Year Monte Carlo", "Methodology"]
)

# ---------------------------------------------------------------------------
# TAB 1: Performance comparison + ex-post alpha/beta regression
# ---------------------------------------------------------------------------
with tab_backtest:
    combined_stats = summary.loc["Combined (SPY+CTA)"]
    spy_stats = summary.loc["SPY (Buy & Hold)"]

    col1, col2, col3, col4 = st.columns(4)
    metric_with_delta(col1, "Combined Annual Vol", combined_stats["annual_vol"], spy_stats["annual_vol"],
                       ".1%", higher_is_better=False)
    metric_with_delta(col2, "Combined Sharpe", combined_stats["sharpe_ratio"], spy_stats["sharpe_ratio"],
                       ".2f", higher_is_better=True)
    metric_with_delta(col3, "Combined Max Drawdown", combined_stats["max_drawdown"], spy_stats["max_drawdown"],
                       ".1%", higher_is_better=True)
    col4.metric("SPY / CTA Weights", f"{spy_pct:.0%} / {cta_pct:.0%}")

    st.divider()

    st.subheader(f"Cumulative Performance: Combined Portfolio vs. SPY ({data_source} data)")
    st.caption(
        "Shaded regions mark three historical stress regimes -- the 2007-09 "
        "GFC, the 2020 COVID crash, and the 2022 rate-hike selloff. With real "
        "data these are the actual events; with synthetic fallback data "
        "they're stylized stand-ins at the same calendar dates."
    )

    fig1 = go.Figure()
    fig1.add_scatter(x=combined_cumulative.index, y=combined_cumulative, name="Combined (SPY+CTA)",
                      mode="lines", line=dict(width=3))
    spy_cumulative = (1 + spy_returns).cumprod()
    fig1.add_scatter(x=spy_cumulative.index, y=spy_cumulative, name="SPY Only", mode="lines")
    if cta_returns is not None:
        cta_cumulative = (1 + cta_returns).cumprod()
        fig1.add_scatter(x=cta_cumulative.index, y=cta_cumulative, name=f"CTA Sleeve Only ({CTA_TICKER})", mode="lines")
    for period in regime_periods:
        if period["end"] < df.index.min() or period["start"] > df.index.max():
            continue
        fig1.add_vrect(x0=period["start"], x1=period["end"], fillcolor="gray", opacity=0.18, line_width=0)
        fig1.add_annotation(
            x=period["start"], y=1.0, yref="paper", yanchor="bottom",
            text=period["name"], showarrow=False, font=dict(size=10, color="gray"),
            textangle=-90, xanchor="left",
        )
    fig1.update_layout(xaxis_title="Date", yaxis_title="Cumulative Value ($1 initial)",
                        yaxis_type="log", height=440)
    st.plotly_chart(fig1, use_container_width=True)

    st.subheader("Performance Summary")
    st.dataframe(
        summary.style.format({
            "arithmetic_return": "{:.2%}", "geometric_return": "{:.2%}",
            "volatility_drag": "{:.2%}", "annual_vol": "{:.2%}",
            "sharpe_ratio": "{:.2f}", "max_drawdown": "{:.2%}",
        }),
        use_container_width=True,
    )

    st.divider()

    st.subheader("Regression Check: Realized Alpha & Beta")
    st.caption(
        "Ex-post CAPM-style regressions against SPY, over the full sample. "
        "The COMBINED portfolio is expected to show beta below 1 (since only "
        "spy_pct of capital carries full market beta), not near 0 -- that's "
        "the point of this design, not a flaw."
    )

    reg_combined = regression_alpha_beta(combined_return, spy_returns)
    rc1, rc2, rc3 = st.columns(3)
    rc1.metric("Combined Beta (vs SPY)", f"{reg_combined['beta']:.3f}")
    rc2.metric("Combined Annualized Alpha", f"{reg_combined['alpha_annualized']:.2%}")
    rc3.metric("Combined R-squared", f"{reg_combined['r_squared']:.3f}")

    if cta_returns is not None:
        reg_cta = regression_alpha_beta(cta_returns, spy_returns)
        rt1, rt2, rt3 = st.columns(3)
        rt1.metric(f"CTA-Only Beta (vs SPY)", f"{reg_cta['beta']:.3f}")
        rt2.metric("CTA-Only Annualized Alpha", f"{reg_cta['alpha_annualized']:.2%}")
        rt3.metric("CTA-Only R-squared", f"{reg_cta['r_squared']:.3f}")

    x_line = np.array([reg_combined["market_x"].min(), reg_combined["market_x"].max()])
    y_line = reg_combined["alpha_daily"] + reg_combined["beta"] * x_line

    fig_reg = go.Figure()
    fig_reg.add_scatter(
        x=reg_combined["market_x"], y=reg_combined["portfolio_y"], mode="markers",
        marker=dict(size=4, color="rgba(31,119,180,0.35)"), name="Daily observations (combined)",
    )
    fig_reg.add_scatter(
        x=x_line, y=y_line, mode="lines",
        line=dict(color="rgba(214,39,40,0.9)", width=2),
        name=f"Fit: beta={reg_combined['beta']:.3f}, alpha={reg_combined['alpha_annualized']:.2%}/yr",
    )
    fig_reg.add_hline(y=0, line_dash="dot", line_color="gray")
    fig_reg.add_vline(x=0, line_dash="dot", line_color="gray")
    fig_reg.update_layout(
        xaxis_title="SPY Daily Return", yaxis_title="Combined Portfolio Daily Return",
        xaxis_tickformat=".1%", yaxis_tickformat=".1%", height=420,
    )
    st.plotly_chart(fig_reg, use_container_width=True)

# ---------------------------------------------------------------------------
# TAB 2: 60-day scenario stress test (fan charts)
# ---------------------------------------------------------------------------
with tab_stress:
    st.subheader("60-Day Scenario Simulation: Combined Portfolio vs. SPY")
    st.caption(
        "Fan charts show the 5th-95th percentile range of simulated cumulative "
        "return paths over 60 trading days, blending SPY and the CTA sleeve at "
        "your sidebar allocations, under three regimes."
    )

    scenario_params = {
        "Normal": {"spy": DEFAULT_SPY_REGIME_STATS["Normal"], "cta": DEFAULT_CTA_REGIME_STATS["Normal"]},
        "Crisis / Macro Shock": {"spy": DEFAULT_SPY_REGIME_STATS["Crisis"], "cta": DEFAULT_CTA_REGIME_STATS["Crisis"]},
        "Rate Shock (2022-like)": {"spy": DEFAULT_SPY_REGIME_STATS["RateShock"], "cta": DEFAULT_CTA_REGIME_STATS["RateShock"]},
    }
    if cta_regime_stats:
        for key, mapped in [("Normal", "Normal"), ("Crisis / Macro Shock", "Crisis"), ("Rate Shock (2022-like)", "RateShock")]:
            if cta_regime_stats.get(mapped):
                scenario_params[key]["cta"] = cta_regime_stats[mapped]

    scenario_tabs = st.tabs(list(scenario_params.keys()))
    for stab, (name, params) in zip(scenario_tabs, scenario_params.items()):
        with stab:
            spy_paths = simulate_iid_paths(params["spy"]["mean"], params["spy"]["vol"], n_days=60, n_simulations=1000)
            combined_paths = spy_pct * spy_paths
            if cta_pct > 0:
                cta_paths = simulate_iid_paths(params["cta"]["mean"], params["cta"]["vol"], n_days=60, n_simulations=1000)
                combined_paths = combined_paths + cta_pct * cta_paths

            comb_pct = path_percentiles(combined_paths)
            spy_pct_bands = path_percentiles(spy_paths)

            fig = go.Figure()
            x = list(range(1, 61))
            fig.add_scatter(x=x, y=comb_pct["p95"], line=dict(width=0), showlegend=False, hoverinfo="skip")
            fig.add_scatter(x=x, y=comb_pct["p5"], fill="tonexty", fillcolor="rgba(31,119,180,0.2)",
                             line=dict(width=0), name="Combined 5th-95th pct")
            fig.add_scatter(x=x, y=comb_pct["p50"], line=dict(color="rgb(31,119,180)"), name="Combined median")

            fig.add_scatter(x=x, y=spy_pct_bands["p95"], line=dict(width=0), showlegend=False, hoverinfo="skip")
            fig.add_scatter(x=x, y=spy_pct_bands["p5"], fill="tonexty", fillcolor="rgba(255,127,14,0.15)",
                             line=dict(width=0), name="SPY 5th-95th pct")
            fig.add_scatter(x=x, y=spy_pct_bands["p50"], line=dict(color="rgb(255,127,14)"), name="SPY median")

            fig.update_layout(xaxis_title="Trading Day", yaxis_title="Cumulative Return",
                               yaxis_tickformat=".0%", height=420)
            st.plotly_chart(fig, use_container_width=True)

# ---------------------------------------------------------------------------
# TAB 3: 50-year long-horizon Monte Carlo
# ---------------------------------------------------------------------------
with tab_horizon:
    st.subheader("50-Year Forward Simulation")
    st.caption(
        "Blends SPY core + CTA sleeve at your sidebar allocations over a "
        "50-year horizon. Stress is modeled as ONE-TIME events at a chosen "
        "point in time (not a recurring random regime) -- so you can see "
        "exactly how this portfolio would handle, say, a single COVID-like "
        "crisis at year 15. Illustrative, not a calibrated forecast -- see "
        "the Methodology tab for details."
    )

    st.info(
        f"Current allocation: **{spy_pct:.0%} SPY / {cta_pct:.0%} CTA**. Because "
        "the core holds real SPY exposure, the combined portfolio's long-run "
        "growth should roughly track spy_pct's share of the market's "
        "compounding, adjusted by whatever the CTA sleeve adds or subtracts."
    )

    st.markdown("**Simulated one-time stress events** (each happens exactly once, at the year you choose):")
    ev1, ev2 = st.columns(2)
    with ev1:
        include_crisis_event = st.checkbox("COVID-like crisis event", value=True)
        crisis_event_year = st.slider(
            "Crisis event year", 1, 49, 15, disabled=not include_crisis_event,
            help="A ~2-month sharp equity panic, modeled on COVID, inserted at this year "
                 "for every simulated path (the exact returns realized during it still vary).",
        )
    with ev2:
        include_rate_shock_event = st.checkbox("2022-like rate-shock event", value=True)
        rate_shock_event_year = st.slider(
            "Rate-shock event year", 1, 49, 35, disabled=not include_rate_shock_event,
            help="A ~9-month grinding, rate-driven selloff, modeled on 2022. The CTA sleeve "
                 "is calibrated to behave differently here than in the crisis event -- real "
                 "DBMF data shows 2022 was one of its best years, while a sudden panic like "
                 "COVID is a tougher environment for trend-following.",
        )

    n_sims = st.select_slider("Simulations", options=[300, 1000, 2000], value=1000)

    with st.spinner("Running 50-year simulation..."):
        long_result = long_horizon_simulation(
            n_years=50, n_simulations=n_sims,
            spy_pct=spy_pct, cta_pct=cta_pct, cta_regime_stats=cta_regime_stats,
            include_crisis_event=include_crisis_event, crisis_event_year=float(crisis_event_year),
            include_rate_shock_event=include_rate_shock_event, rate_shock_event_year=float(rate_shock_event_year),
        )

    m1, m2, m3, m4 = st.columns(4)
    m1.metric("P(Combined > SPY at Year 50)", f"{long_result['prob_outperform']:.1%}")
    m2.metric("Combined Annualized Vol", f"{long_result['combined_annual_vol']:.1%}",
              f"vs {long_result['spy_annual_vol']:.1%} SPY")
    m3.metric("Median Terminal Wealth (Combined)", f"${np.median(long_result['terminal_combined_wealth']):.2f}")
    m4.metric("Median Terminal Wealth (SPY)", f"${np.median(long_result['terminal_spy_wealth']):.2f}")

    events_desc = []
    if long_result["crisis_event_year"] is not None:
        events_desc.append(f"crisis at year {long_result['crisis_event_year']:.0f}")
    if long_result["rate_shock_event_year"] is not None:
        events_desc.append(f"rate shock at year {long_result['rate_shock_event_year']:.0f}")
    st.caption("Events simulated: " + (", ".join(events_desc) if events_desc else "none (pure Normal regime throughout)"))

    years_axis = np.arange(1, long_result["n_months"] + 1) / 12
    comb_wealth = 1 + long_result["combined_percentiles"]
    spy_wealth = 1 + long_result["spy_percentiles"]

    fig4 = go.Figure()
    fig4.add_scatter(x=years_axis, y=spy_wealth["p95"], line=dict(width=0), showlegend=False, hoverinfo="skip")
    fig4.add_scatter(x=years_axis, y=spy_wealth["p5"], fill="tonexty", fillcolor="rgba(255,127,14,0.15)",
                      line=dict(width=0), name="SPY 5th-95th pct")
    fig4.add_scatter(x=years_axis, y=spy_wealth["p50"], line=dict(color="rgb(255,127,14)"), name="SPY median")

    fig4.add_scatter(x=years_axis, y=comb_wealth["p95"], line=dict(width=0), showlegend=False, hoverinfo="skip")
    fig4.add_scatter(x=years_axis, y=comb_wealth["p5"], fill="tonexty", fillcolor="rgba(31,119,180,0.25)",
                      line=dict(width=0), name="Combined 5th-95th pct")
    fig4.add_scatter(x=years_axis, y=comb_wealth["p50"], line=dict(color="rgb(31,119,180)"), name="Combined median")

    if long_result["crisis_event_year"] is not None:
        fig4.add_vline(x=long_result["crisis_event_year"], line_dash="dash", line_color="gray",
                        annotation_text="Crisis event", annotation_position="top")
    if long_result["rate_shock_event_year"] is not None:
        fig4.add_vline(x=long_result["rate_shock_event_year"], line_dash="dash", line_color="gray",
                        annotation_text="Rate-shock event", annotation_position="top")

    fig4.update_layout(
        xaxis_title="Years Forward", yaxis_title="Cumulative Wealth ($1 initial, log scale)",
        yaxis_type="log", yaxis_tickprefix="$", height=450,
    )
    st.plotly_chart(fig4, use_container_width=True)
    st.caption(
        "Log scale on the y-axis: over 50 years, SPY's upper tail can widen to "
        "50-100x+ initial wealth (a normal, expected feature of compounding "
        "~15% annual vol over multiple decades) which would otherwise squash "
        "the combined portfolio's band on a linear scale."
    )

    st.subheader("Terminal Wealth Distribution (Year 50)")
    fig5 = go.Figure()
    fig5.add_trace(go.Histogram(x=np.log10(long_result["terminal_combined_wealth"]), name="Combined",
                                 marker_color="rgba(31,119,180,0.7)", nbinsx=40))
    fig5.add_trace(go.Histogram(x=np.log10(long_result["terminal_spy_wealth"]), name="SPY",
                                 marker_color="rgba(255,127,14,0.7)", nbinsx=40))
    fig5.update_layout(barmode="overlay", xaxis_title="log10(terminal wealth / $1 initial)", height=340)
    fig5.update_traces(opacity=0.65)
    st.plotly_chart(fig5, use_container_width=True)

# ---------------------------------------------------------------------------
# TAB 4: Methodology
# ---------------------------------------------------------------------------
with tab_methodology:
    st.subheader("Methodology")

    st.markdown(
        f"""
### The idea

A simple core-satellite construction:

- **Core: SPY** -- full market beta, the portfolio's main long-run growth
  engine and the source of the equity risk premium.
- **Satellite: Managed futures (CTA)** -- {CTA_TICKER} ({CTA_NAME}), a real,
  liquid ETF that seeks to replicate a basket of trend-following CTA hedge
  funds. Held directly (long the ETF), not built from a factor model.

Both legs are held directly at fixed weights (adjustable in the sidebar) --
there's no optimizer or rebalancing model in between. The combined
portfolio's beta is expected to sit close to `spy_pct` (adjusted a little by
the CTA sleeve's own typically-low beta), not forced to any particular
target.

### Why a managed futures sleeve, and why it's calibrated the way it is

Trend-following CTAs are a real, well-documented equity diversifier with a
distinctive property: they've historically done best during **sustained,
directional moves** -- including sustained equity/bond selloffs -- rather
than sudden panics. {CTA_TICKER} itself is a good illustration: 2022 (a
grinding, rate-hike-driven selloff where stocks and bonds both fell
together) was one of its best years, while a sudden liquidity panic like
March 2020 is a tougher environment for trend-following (a new trend
hasn't had time to establish, so a manager can get caught offside).

This is why the 50-year simulation supports two DISTINCT one-time stress
events -- a "Crisis" event (a sharp panic, modeled on COVID) and a
"Rate-Shock" event (a grinding selloff, modeled on 2022) -- rather than one
generic "bad regime." Collapsing them into one would hide exactly the
differentiation the CTA sleeve is there to show. Where real data is
available, `estimate_regime_return_stats()` calibrates the CTA leg's
regime behavior directly from {CTA_TICKER}'s own actual returns during the
real COVID and 2022 windows, rather than assuming the documented pattern
holds. **Caveat stated plainly**: {CTA_TICKER} only launched in May 2019,
so this calibration rests on exactly one real instance of each regime --
informative, not statistically robust. The stylized `DEFAULT_CTA_REGIME_
STATS` fallback is used wherever real coverage is insufficient (e.g. the
synthetic fallback, or the GFC, which predates the ETF entirely).

### One-time events, not a recurring random regime

The 50-year simulation inserts each enabled event at a FIXED point in time
(the year you choose), identical across every simulated path -- the fan
chart shows a visible, shared dip right where the event occurs. What
varies path to path is the actual random return realized during that
window, not whether or when the event happens. This answers a specific,
literal question -- "how does this portfolio handle a single crisis at
year 15" -- rather than "what's the long-run steady-state frequency of
crises," which an earlier, more complex Markov-chain version of this
simulation tried to answer and made harder to reason about.

### Regression checks

Two ex-post CAPM-style regressions against SPY: **combined vs. SPY**
(expected beta below 1 but generally not near 0 -- that's the intended
design) and **CTA-only vs. SPY** (an empirical check on how correlated the
real managed futures sleeve actually was to equities over this sample).

### Historical regimes

Three historical stress windows are shaded on the cumulative performance
chart -- the 2007-09 GFC, the 2020 COVID crash, and the 2022 rate-hike
selloff -- regardless of whether the underlying data is real or synthetic.

### Volatility drag

Measured directly as the gap between arithmetic and geometric annualized
return, using the *same* compounding convention for both so the AM-GM
inequality (geometric <= arithmetic) holds exactly.

## A few real things caught or deliberately changed during development

- **Volatility drag calculation initially violated a hard math guarantee**
  (linearly-scaled arithmetic vs. properly compounded geometric return
  broke the AM-GM inequality) -- fixed by using consistent compounding
  conventions.
- **A fully beta-neutral long/short book made "is this better than
  indexing" mathematically unanswerable in its favor by default** (zero
  beta = zero equity risk premium) -- the reason this project moved first
  to a core-satellite design with a hedge overlay, and then simplified
  further by dropping the overlay sleeve entirely once it became clear the
  CTA sleeve alone made the diversification point more simply.
- **The header's "vs SPY" delta arrows showed green/up regardless of
  whether the portfolio was actually better or worse.** Passing a purely
  descriptive string like "vs -55.2% SPY" to `st.metric`'s `delta` argument
  gets sign-parsed by whether the STRING starts with "-", not by whether
  the comparison is favorable. Fixed with real signed deltas and
  metric-appropriate `delta_color`.
- **An earlier Markov-chain crisis model made stress timing random and
  hard to reason about** -- replaced with a simpler, deterministic
  one-time-event design at a user-chosen year.

### Where this could be extended

- A second, longer-history managed futures proxy (e.g. a CTA index
  predating 2019) to calibrate GFC-era CTA behavior directly instead of
  relying on the stylized fallback for that regime
- Dynamic sleeve weighting (e.g. risk-parity between the two legs) instead
  of a fixed sidebar allocation
- Transaction costs / rebalancing frequency effects on the blended series
        """
    )