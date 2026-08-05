"""
h=1 identity check for DirectVARForecaster.

At horizon 1 the direct bivariate regression IS the iterated VAR's equation for
the target series: same h-step target (which collapses to y_{t+1} for both
integration_order 0 and 1), same regressor block [1, Y_t, ..., Y_{t-p+1}], same
OLS. So with p held FIXED, DirectVARForecaster and IteratedVARForecaster must
produce numerically identical h=1 forecasts.

p must be fixed rather than selected: DirectVARForecaster._aic scores a single
equation (log sigma^2, k = 1 + N*p) while IteratedVARForecaster._aic scores the
system (log|Sigma|, k = N*(N*p+1)), so AIC/BIC will generally pick different p
and the identity would not apply.

This is the only external-style validation available for DirectVARForecaster —
statsmodels has no direct-forecast variant (see vault/statsmodels comparison.md).
It exercises _build_target's row alignment and predict()'s row-major flattening,
the two places most likely to be subtly off by one.

Run from the project root:
    python scripts/var_h1_identity_check.py
"""
import os, sys
sys.path.insert(0, os.path.abspath("."))

import numpy as np
import pandas as pd

from src.data import make_stationary
from src.pairs import build_pair_panels
from src.models import DirectVARForecaster, IteratedVARForecaster

PROCESSED_DIR = "data"
DATA_END      = "2019-12"
N_TRAIN       = 120
FIXED_LAGS    = [1, 2, 4, 12]
TOL           = 1e-8

PAIR_NAMES = ("germany_unemployment", "germany_cpi")
PAIR_KEY   = f"{PAIR_NAMES[0]}__{PAIR_NAMES[1]}"

# ── Load the German Phillips-curve pair (same setup as var_german_phillips.py) ─
raw = {}
for name in PAIR_NAMES:
    df = pd.read_csv(os.path.join(PROCESSED_DIR, f"{name}.csv"),
                     parse_dates=["observation_date"], index_col="observation_date")
    raw[name] = df[df.columns[0]].loc[:DATA_END]

g_start = max(s.index.min() for s in raw.values())
g_end   = min(s.index.max() for s in raw.values())
raw_levels = {n: s.loc[g_start:g_end].values for n, s in raw.items()}

_, integration_order = make_stationary(raw_levels)
panels  = build_pair_panels([PAIR_NAMES], raw, integration_order)
panel   = panels[PAIR_KEY]
Y       = panel["Y"]
orders  = panel["integration_orders"]

print(f"Pair {PAIR_KEY}  T={len(Y)}  integration orders={orders}")
print(f"Comparing h=1 forecasts, tol={TOL:g}\n")

# ── Compare rolling h=1 forecasts, both target directions, each fixed p ───────
records = []
for target_index in (0, 1):
    d_order = orders[target_index]
    for p in FIXED_LAGS:
        kwargs = dict(horizon=1, target_index=target_index,
                      integration_order=d_order, fixed_lags=p)

        df_dir = DirectVARForecaster(**kwargs).rolling_forecast(Y, n_train=N_TRAIN)
        df_itr = IteratedVARForecaster(**kwargs).rolling_forecast(Y, n_train=N_TRAIN)

        assert (df_dir["t"].values == df_itr["t"].values).all(), "forecast origins differ"

        max_diff  = np.abs(df_dir["forecast"].values - df_itr["forecast"].values).max()
        msfe_dir  = float(np.mean(df_dir["error"].values ** 2))
        msfe_itr  = float(np.mean(df_itr["error"].values ** 2))

        records.append({
            "target":        PAIR_NAMES[target_index],
            "p":             p,
            "n_forecasts":   len(df_dir),
            "max_abs_diff":  max_diff,
            "msfe_direct":   msfe_dir,
            "msfe_iterated": msfe_itr,
            "msfe_ratio":    msfe_dir / msfe_itr,
            "identical":     bool(max_diff < TOL),
        })

results = pd.DataFrame(records)
print(results.to_string(index=False))

worst = results["max_abs_diff"].max()
print(f"\nWorst max_abs_diff across all combos: {worst:.3e}")
if results["identical"].all():
    print("PASS — direct and iterated VAR coincide at h=1 for every fixed p, "
          "both target directions.")
else:
    print("FAIL — the h=1 identity is violated; check _build_target row alignment "
          "and predict()'s flattening order.")

os.makedirs("results/tables", exist_ok=True)
out_path = "results/tables/var_h1_identity_check.csv"
results.to_csv(out_path, index=False)
print(f"\nSaved → {out_path}")
