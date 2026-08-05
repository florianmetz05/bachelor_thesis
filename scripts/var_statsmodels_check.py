"""
Validates IteratedVARForecaster against statsmodels' VAR class directly.

Re-runs the iterated bivariate VAR forecast for the German Phillips-curve pair
(same setup as scripts/var_german_phillips.py) using
statsmodels.tsa.vector_ar.var_model.VAR for lag selection, estimation, AND
h-step forecasting, instead of the self-coded IteratedVARForecaster. Per-
forecast output (forecast, actual, error, p) and the resulting MSFE are
compared row-by-row across all four lag specs (AIC, BIC, p4, p12), both
target directions, horizons 3/6/12/24 — see [[statsmodels comparison]] for
the methodology already cross-checked (OLS via np.linalg.lstsq, AIC/BIC
formula, the _trim_for_ic window convention). No statsmodels equivalent
exists for the direct forecast, so only the iterated side is checked here
(see [[DirectVARForecaster]]).

Run from the project root:
    python scripts/var_statsmodels_check.py
"""
import os, sys
sys.path.insert(0, os.path.abspath("."))

import numpy as np
import pandas as pd
from statsmodels.tsa.vector_ar.var_model import VAR

from src.data import make_stationary
from src.pairs import build_pair_panels
from src.models import IteratedVARForecaster

PROCESSED_DIR = "data"
DATA_END      = "2019-12"   # truncate before COVID, consistent with main.py
N_TRAIN       = 120
HORIZONS      = [3, 6, 12, 24]

PAIR_NAMES = ("germany_unemployment", "germany_cpi")
PAIR_KEY   = f"{PAIR_NAMES[0]}__{PAIR_NAMES[1]}"

CRITERIA = {
    "aic": {"lag_criterion": "aic", "fixed_lags": None},
    "bic": {"lag_criterion": "bic", "fixed_lags": None},
    "p4":  {"lag_criterion": "aic", "fixed_lags": 4},
    "p12": {"lag_criterion": "aic", "fixed_lags": 12},
}


# ── statsmodels-backed iterated VAR forecast ──────────────────────────────────
# Mirrors VARForecaster.rolling_forecast / IteratedVARForecaster exactly, but
# delegates fitting, lag selection, and h-step iteration to statsmodels' own
# VAR class rather than the project's _fit_ols / _step / predict.

def _var_forecast_statsmodels(Y_train: np.ndarray, maxlags: int, horizon: int,
                               ic: str | None) -> tuple[np.ndarray, int]:
    # ic=None fits VAR(maxlags) exactly (fixed_lags case); ic="aic"/"bic" lets
    # statsmodels pick the order itself.
    model = VAR(Y_train)
    res = model.fit(maxlags=maxlags, trend="c") if ic is None else model.fit(maxlags=maxlags, ic=ic, trend="c")
    p = res.k_ar
    if p == 0:
        # statsmodels' VARResults.forecast() indexes coefs[0] unconditionally
        # and raises IndexError when k_ar=0 (coefs has shape (0, N, N)) — with
        # no lag terms the h-step forecast is just the intercept, repeated.
        fc = np.tile(res.intercept, (horizon, 1))
    else:
        fc = res.forecast(Y_train[-p:], steps=horizon)
    return fc, p


def iterated_rolling_forecast_statsmodels(
    Y: np.ndarray, horizon: int, target_index: int, integration_order: int,
    n_train: int, lag_criterion: str | None = None, fixed_lags: int | None = None,
    max_lag_search: int = 12,
) -> pd.DataFrame:
    # Identical expanding-window loop, level-anchor logic, and h-step target
    # construction to VARForecaster.rolling_forecast — only the fit/forecast
    # step is swapped out for statsmodels.
    Y = np.asarray(Y, dtype=float)
    y = Y[:, target_index]
    h = horizon
    T = len(Y)
    cs  = np.concatenate([[0.0], np.cumsum(y)])   # cs[k]  = sum(y[0:k])
    cs2 = np.concatenate([[0.0], np.cumsum(cs)])  # cs2[k] = sum(cs[0:k])

    records = []
    for t in range(n_train, T - h):
        Y_train = Y[0 : t + 1, :]
        if fixed_lags is not None:
            fc, p = _var_forecast_statsmodels(Y_train, fixed_lags, h, ic=None)
        else:
            fc, p = _var_forecast_statsmodels(Y_train, max_lag_search, h, ic=lag_criterion)

        col = fc[:, target_index]
        if integration_order == 0:
            forecast_diff = float(col[-1])
        elif integration_order == 1:
            forecast_diff = float(col.sum())
        else:  # integration_order == 2
            weights = np.arange(h, 0, -1)
            forecast_diff = float(np.dot(weights, col))

        if integration_order == 0:
            actual_diff = float(y[t + h])
        elif integration_order == 1:
            actual_diff = float(np.sum(y[t + 1 : t + 1 + h]))
        else:
            weights = np.arange(h, 0, -1)
            actual_diff = float(np.dot(weights, y[t + 1 : t + 1 + h]))

        if integration_order == 0:
            forecast, actual = forecast_diff, actual_diff
        elif integration_order == 1:
            level_t  = cs[t + 1]
            forecast = level_t + forecast_diff
            actual   = level_t + actual_diff
        else:  # integration_order == 2
            level_t  = cs2[t + 1] + h * cs[t + 1]
            forecast = level_t + forecast_diff
            actual   = level_t + actual_diff

        records.append({"t": t, "forecast": forecast, "actual": actual,
                         "error": actual - forecast, "p": p})

    return pd.DataFrame(records)


# ── Load the same German Phillips-curve panel as var_german_phillips.py ──────
raw = {}
for name in PAIR_NAMES:
    df = pd.read_csv(os.path.join(PROCESSED_DIR, f"{name}.csv"),
                      parse_dates=["observation_date"], index_col="observation_date")
    raw[name] = df[df.columns[0]].loc[:DATA_END]

g_start = max(s.index.min() for s in raw.values())
g_end   = min(s.index.max() for s in raw.values())
print(f"Common window: {g_start.date()} → {g_end.date()}")

raw_levels = {n: s.loc[g_start:g_end].values for n, s in raw.items()}
series_dict, integration_order = make_stationary(raw_levels)

panels = build_pair_panels([PAIR_NAMES], raw, integration_order)
Y      = panels[PAIR_KEY]["Y"]
orders = panels[PAIR_KEY]["integration_orders"]
print(f"Panel: {PAIR_KEY}  T={len(Y)}  orders={orders}")

# ── Run both implementations for every (criterion, target, horizon) combo ────
records = []
mismatches = []

for criterion, kwargs in CRITERIA.items():
    for target_index in (0, 1):
        d_target = orders[target_index]
        for h in HORIZONS:
            custom = IteratedVARForecaster(
                horizon=h, target_index=target_index, integration_order=d_target,
                max_lag_search=12, **kwargs,
            ).rolling_forecast(Y, n_train=N_TRAIN)

            sm = iterated_rolling_forecast_statsmodels(
                Y, horizon=h, target_index=target_index, integration_order=d_target,
                n_train=N_TRAIN, max_lag_search=12, **kwargs,
            )

            same_length = len(custom) == len(sm)
            same_p       = same_length and bool((custom["p"].values == sm["p"].values).all())
            max_fc_diff  = float(np.abs(custom["forecast"].values - sm["forecast"].values).max()) if same_length else np.nan
            max_err_diff = float(np.abs(custom["error"].values - sm["error"].values).max()) if same_length else np.nan

            msfe_custom = float(np.mean(custom["error"] ** 2))
            msfe_sm     = float(np.mean(sm["error"] ** 2))

            identical = same_length and same_p and max_fc_diff < 1e-8
            if not identical:
                mismatches.append((criterion, target_index, h))

            records.append({
                "pair":              PAIR_KEY,
                "target":            panels[PAIR_KEY]["names"][target_index],
                "target_index":      target_index,
                "horizon":           h,
                "criterion":         criterion,
                "n_forecasts":       len(custom),
                "msfe_custom":       round(msfe_custom, 6),
                "msfe_statsmodels":  round(msfe_sm, 6),
                "max_forecast_diff": max_fc_diff,
                "max_error_diff":    max_err_diff,
                "identical":         identical,
            })

results = pd.DataFrame(records)
print("\n" + results.to_string(index=False))

os.makedirs("results/tables", exist_ok=True)
out_path = "results/tables/var_statsmodels_check.csv"
results.to_csv(out_path, index=False)
print(f"\nSaved → {out_path}")

if mismatches:
    print(f"\n✗ {len(mismatches)} combo(s) did NOT match: {mismatches}")
else:
    print(f"\n✓ All {len(results)} combos identical (self-coded IteratedVARForecaster == statsmodels VAR), "
          f"max forecast diff = {results['max_forecast_diff'].max():.2e}")
