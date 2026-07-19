"""
factor_model.py

Ex-post CAPM-style regression: regresses one return series (e.g. the
combined portfolio, or the CTA sleeve alone) against another (SPY),
extracting realized beta and alpha over the full sample. This is the
standard way an allocator sanity-checks a manager's track record --
regress returns on the benchmark and look at the intercept (alpha) and
slope (beta) -- rather than trusting a label like "diversifier" on
faith.
"""

from __future__ import annotations

import numpy as np
import pandas as pd


def regression_alpha_beta(return_series: pd.Series, market_returns: pd.Series) -> dict:
    """
    Full-sample regression: return_series_t = alpha + beta * market_
    returns_t + epsilon_t.

    Returns a dict with: beta, alpha_daily, alpha_annualized (via
    compounding, consistent with the rest of this project's
    annualization convention), r_squared, and the aligned (x, y) arrays
    used for the fit, for plotting a scatter + regression line.
    """
    aligned = pd.concat([return_series, market_returns], axis=1, sort=False).dropna()
    aligned.columns = ["series", "market"]
    x = aligned["market"].values
    y = aligned["series"].values

    beta, alpha_daily = np.polyfit(x, y, 1)
    y_pred = alpha_daily + beta * x
    ss_res = float(np.sum((y - y_pred) ** 2))
    ss_tot = float(np.sum((y - y.mean()) ** 2))
    r_squared = 1 - ss_res / ss_tot if ss_tot > 0 else 0.0
    alpha_annualized = (1 + alpha_daily) ** 252 - 1

    return {
        "beta": float(beta),
        "alpha_daily": float(alpha_daily),
        "alpha_annualized": float(alpha_annualized),
        "r_squared": float(r_squared),
        "market_x": x,
        "portfolio_y": y,
    }