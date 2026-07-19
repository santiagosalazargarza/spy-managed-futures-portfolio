# Core-Satellite Portfolio: SPY + Managed Futures

A simple core-satellite construction:

- **Core: SPY** -- full market beta, the portfolio's main long-run growth
  engine and the source of the equity risk premium.
- **Satellite: Managed futures (CTA)** -- DBMF (iMGP DBi Managed Futures
  Strategy ETF), a real, liquid ETF replicating a basket of trend-following
  CTA hedge funds.

Both legs are held directly at fixed weights -- there's no optimizer, no
factor model, no rebalancing logic in between. Uses **real market data by
default**, compared against SPY through the actual 2020 COVID crash and
2022 rate-hike selloff (and the 2008 GFC too, if you choose an earlier
start date that drops the CTA sleeve, since it wasn't there yet), then
Monte Carlo stress-tested at both a 60-day and a 50-year horizon, with an
ex-post regression check of realized alpha and beta.

## Project history, briefly

This project went through two earlier, more complex designs before landing
here, and the reasoning at each step is worth keeping:

1. **A fully beta-neutral long/short sector book.** Mean-variance optimized
   over regression-residual sector returns, constrained to exactly zero net
   market beta. A real finding from this version: a beta-neutral portfolio
   earns none of the market's long-run equity risk premium by construction,
   and a naive trailing-mean "expected return" signal has close to zero
   (sometimes slightly negative) correlation with the *next* period's
   actual return -- not a bug, just the expected result of a non-predictive
   signal on reasonably efficient markets.
2. **Core-satellite with a hedge overlay + CTA sleeve.** SPY as the core,
   plus BOTH a beta-neutral sector-residual "hedge overlay" (sized as a
   fraction of capital, not the whole portfolio) and a managed futures
   sleeve as two separate satellites.
3. **This version: SPY + CTA only.** The hedge overlay sleeve was removed
   entirely to simplify the project -- it added a full factor model,
   optimizer, and walk-forward rebalancing machinery to answer a question
   the CTA sleeve already answers more simply and with real, liquid,
   directly-investable data.

## What's implemented

- **Real data by default** (`data.py`): `load_data()` pulls real daily
  prices via Yahoo Finance (SPY and DBMF) and falls back to synthetic data
  automatically and visibly if that fails.
- **CTA-inception-aware handling**: DBMF launched May 8, 2019.
  `cta_available()` reports whether a chosen start date has history back
  that far; the sidebar disables the CTA allocation slider otherwise
  rather than silently pulling a NaN-filled column. Default start date is
  **2019-05-09**, which includes the CTA sleeve and covers both COVID and
  2022, though not the GFC.
- **`backtest.blend_returns` / `performance_summary`**: combine SPY + CTA
  at chosen weights into one return series and report it (plus each leg
  alone) in one comparison table -- works directly on named return series,
  no walk-forward rebalancing needed since neither leg requires one.
- **Ex-post alpha/beta regression** (`factor_model.regression_alpha_beta`):
  computed for the combined portfolio and the CTA sleeve alone, each
  against SPY.
- **60-day Monte Carlo stress testing**: fan charts for the combined
  portfolio against SPY, under Normal / Crisis / Rate-Shock regimes.
- **50-year long-horizon Monte Carlo**: stress modeled as ONE-TIME,
  deterministically-timed events -- "a single COVID-like crisis at year
  15" and/or "a single 2022-like rate-shock at year 35" -- rather than a
  recurring random regime. Every simulated path gets the same event(s) at
  the same time (so the fan chart shows a visible, shared dip there); only
  the realized returns within each window vary path to path. Two distinct
  event types exist specifically because real DBMF data shows 2022 was one
  of its best years (positive while stocks AND bonds fell), while a sudden
  panic like COVID is a tougher environment for trend-following --
  collapsing both into one generic "bad regime" would erase exactly the
  differentiation the CTA sleeve is there to show.
- **Fixed metric delta coloring**: `st.metric`'s delta argument is now a
  real signed number (not a descriptive string), with the correct
  `delta_color` direction per metric (e.g. `inverse` for volatility, where
  lower is better).

## Methodology

**1. Both legs held directly.** SPY: buy-and-hold. CTA: DBMF's own daily
returns. No optimization, no factor model, no beta constraint on either.

**2. CTA regime calibration.** `stress_test.estimate_regime_return_stats`
estimates DBMF's own mean/vol during the real COVID Crash and 2022 Rate
Hikes windows when using real data with sufficient history; otherwise a
stylized default (`DEFAULT_CTA_REGIME_STATS`) is used. **Caveat stated
plainly**: DBMF only launched May 2019, so any real-data calibration rests
on exactly one instance of each regime -- informative, not statistically
robust.

**3. Blending (`backtest.blend_returns`).** Combined daily return =
`spy_pct * SPY_return + cta_pct * CTA_return`, aligned on the intersection
of both series' dates. Weights are adjustable via a sidebar slider; SPY's
allocation is the remainder.

**4. Regression checks.** Two ex-post CAPM-style regressions against SPY:
combined (expected beta below 1, not necessarily near 0) and CTA-only (an
empirical check on how correlated the real managed futures sleeve actually
was over this sample).

**5. Stress testing.** 60-day fan charts and a 50-year simulation with
one-time crisis/rate-shock event toggles, both blending SPY + CTA.

## A few real things caught or deliberately changed during development

- **Volatility drag calculation initially violated a hard math guarantee**
  (linearly-scaled arithmetic vs. properly compounded geometric return
  broke the AM-GM inequality) -- fixed by using consistent compounding
  conventions.
- **A fully beta-neutral book makes "is this better than indexing"
  mathematically unanswerable in its favor by default** -- the reason this
  project first moved to a core-satellite design, and then simplified
  further by dropping the hedge overlay sleeve once the CTA sleeve alone
  made the point more simply, with real, investable data.
- **The header's "vs SPY" delta arrows showed green/up regardless of
  whether the portfolio was actually better or worse**, because a
  descriptive delta string doesn't get sign-parsed the way a real number
  does. Fixed with real signed deltas and metric-appropriate
  `delta_color`.
- **An earlier Markov-chain crisis model made stress timing random and
  hard to reason about** -- replaced with a simpler, deterministic
  one-time-event design at a user-chosen year.

## Data

See `data.py`:

1. **`load_market_data()`** -- real daily prices via Yahoo Finance (SPY,
   DBMF). Requires internet access.
2. **`generate_synthetic_data()`** -- an OFFLINE FALLBACK ONLY. Includes a
   stylized CTA leg with the same documented regime-dependent pattern
   (tailwind in a rate-shock-style regime, flatter/noisier in a sharp
   panic) as a stand-in when real data isn't available.
3. **`load_data()`** -- tries (1), falls back to (2) on any failure, and
   reports the source and whether the CTA sleeve was actually included.

## Structure

```
data.py           Real (Yahoo Finance) + synthetic-fallback data, CTA inception handling
factor_model.py   Ex-post alpha/beta regression (generic, used for combined-vs-SPY and CTA-vs-SPY)
backtest.py       return_stats/performance_summary, blend_returns
stress_test.py    60-day fan-chart scenarios + 50-year one-time-event simulation
app.py            Streamlit dashboard: Backtest & Regression / 60-Day Stress Test / 50-Year Monte Carlo / Methodology
tests/            18 tests covering CTA inception handling, real/synthetic fallback, return blending,
                  performance summary, regression alpha/beta recovery, CTA regime-stat estimation,
                  and the one-time crisis/rate-shock event mechanics
```

## Running it

```bash
pip install -r requirements.txt
pytest tests/          # 18 tests
streamlit run app.py
```

## Possible extensions

- A second, longer-history managed futures proxy (e.g. a CTA index
  predating 2019) to calibrate GFC-era CTA behavior directly instead of
  relying on the stylized fallback for that regime
- Dynamic sleeve weighting (e.g. risk-parity between the two legs) instead
  of a fixed sidebar allocation
- Transaction costs / rebalancing frequency effects on the blended series