"""
Run from the project root:
    python scripts/bootstrap_exports.py
"""
import os, sys
sys.path.insert(0, os.path.abspath("."))

import joblib
import pandas as pd
from src.data import make_stationary, EXCLUDED_SERIES
from src.evaluation import run_comparison_multi, bootstrap_factor_msfe

PROCESSED_DIR = "data"
DATA_END      = "2019-12"
N_TRAIN       = 120
N_BOOT        = 20
HORIZONS      = [3, 6, 12, 24]
CRITERIA = {
    "aic": {"lag_criterion": "aic", "fixed_lags": None},
    "bic": {"lag_criterion": "bic", "fixed_lags": None},
    "p4":  {"lag_criterion": "aic", "fixed_lags": 4},
    "p12": {"lag_criterion": "aic", "fixed_lags": 12},
}

# Load exports series
raw = {}
for fname in os.listdir(PROCESSED_DIR):
    if not fname.endswith(".csv"):
        continue
    name = fname.replace(".csv", "")
    if not name.endswith("_exports") or name in EXCLUDED_SERIES:
        continue
    df = pd.read_csv(os.path.join(PROCESSED_DIR, fname),
                     parse_dates=["observation_date"], index_col="observation_date")
    raw[name] = df[df.columns[0]].loc[:DATA_END]

print(f"Loaded {len(raw)} exports series: {list(raw.keys())}")

# Common window + stationarity
g_start = max(s.index.min() for s in raw.values())
g_end   = min(s.index.max() for s in raw.values())
print(f"Common window: {g_start.date()} → {g_end.date()}")

raw_levels  = {n: s.loc[g_start:g_end].values for n, s in raw.items()}
series_dict, integration_order = make_stationary(raw_levels)

# MSFE ratios
frames = []
for criterion, kwargs in CRITERIA.items():
    df_c, _ = run_comparison_multi(
        series_dict, horizons=HORIZONS, n_train=N_TRAIN,
        integration_orders=integration_order,
        save_path=f"results/tables/msfe_all_series_exports_{criterion}.csv",
        **kwargs,
    )
    df_c["criterion"] = criterion
    frames.append(df_c)
combined_exports = pd.concat(frames, ignore_index=True)

# Bootstrap
os.makedirs("results/bootstrap", exist_ok=True)
for criterion, kwargs in CRITERIA.items():
    boot_path = f"results/bootstrap/factor_boot_exports_{criterion}.joblib"
    print(f"\nBootstrap: exports / {criterion} ...")
    df_boot = bootstrap_factor_msfe(
        series_dict,
        combined_exports[combined_exports["criterion"] == criterion],
        horizons=HORIZONS, n_train=N_TRAIN, n_boot=N_BOOT,
        n_factors=min(4, len(series_dict) - 1),
        max_lag_search=12,
        integration_orders=integration_order,
        lag_criterion=kwargs["lag_criterion"],
        fixed_lags=kwargs["fixed_lags"],
    )
    joblib.dump(df_boot, boot_path)
    print(f"  saved → {boot_path}")

print("\nDone.")
