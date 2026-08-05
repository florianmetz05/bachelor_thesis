import os
import joblib
import numpy as np
import pandas as pd
from collections import defaultdict
from src.data import make_stationary, EXCLUDED_SERIES
from src.evaluation import run_comparison_multi, bootstrap_factor_msfe
from src.plots import (
    plot_msfe_heatmap, plot_forecast_vs_actual, plot_horizon_scatter,
    plot_data_ranges,
)

# ── Parameters ────────────────────────────────────────────────────────────────
PROCESSED_DIR    = "data"
HORIZONS         = [3, 6, 12, 24]         # forecast horizons in months
N_TRAIN          = 120                    # initial training window in months (MSW use 120)
N_BOOT           = 100                    # bootstrap replications
REUSE_BOOTSTRAP  = False                  # set to False to recompute the bootstrap
DATA_END         = "2019-12"              # truncate all series here to exclude COVID

# ── Load data ─────────────────────────────────────────────────────────────────
# Read each CSV as a date-indexed Series so we can align across countries later.
# EXCLUDED_SERIES is imported from src/data.py — edit it there.

raw: dict[str, pd.Series] = {}
for fname in os.listdir(PROCESSED_DIR):
    if not fname.endswith(".csv"):
        continue
    name = fname.replace(".csv", "")
    if name in EXCLUDED_SERIES:
        continue
    df   = pd.read_csv(os.path.join(PROCESSED_DIR, fname),
                       parse_dates=["observation_date"], index_col="observation_date")
    raw[name] = df[df.columns[0]].loc[:DATA_END]

print(f"Loaded {len(raw)} series: {list(raw.keys())}")

# ── Per-variable-group windowing ──────────────────────────────────────────────
# Each variable type (unemployment, cpi, bond_yield, etc.) gets its own common
# window across countries — the longest period all countries in that group share.
# This avoids bond yields (shorter history) trimming the unemployment sample.
raw_by_type: dict[str, dict[str, pd.Series]] = defaultdict(dict)
for name, s in raw.items():
    var_type = name.split("_", 1)[1]
    raw_by_type[var_type][name] = s

raw_levels: dict[str, np.ndarray] = {}
group_windows: dict[str, tuple] = {}

print("\nPer-variable-group common windows:")
for var_type, group in raw_by_type.items():
    g_start = max(s.index.min() for s in group.values())
    g_end   = min(s.index.max() for s in group.values())
    group_windows[var_type] = (g_start, g_end)
    print(f"  {var_type:20s}  {g_start.date()} → {g_end.date()}  ({len(group)} series)")
    for name, s in group.items():
        raw_levels[name] = s.loc[g_start:g_end].values

# ── Stationarity — ADF per series, differenced individually ──────────────────
print()
series_dict, integration_order = make_stationary(raw_levels)
print(f"\nObservations per series after differencing:")
for var_type, group in raw_by_type.items():
    names = list(group.keys())
    obs = {n: len(series_dict[n]) for n in names}
    print(f"  {var_type:20s}  {obs}")

# ── Direct vs. iterated comparison ───────────────────────────────────────────
# Four lag specifications following MSW: AIC, BIC, fixed p=4, fixed p=12.
# Results stacked into one DataFrame with a "criterion" column.
CRITERIA = {
    "aic": {"lag_criterion": "aic", "fixed_lags": None},
    "bic": {"lag_criterion": "bic", "fixed_lags": None},
    "p4":  {"lag_criterion": "aic", "fixed_lags": 4},
    "p12": {"lag_criterion": "aic", "fixed_lags": 12},
}

frames, raw_forecasts = [], {}
for criterion, kwargs in CRITERIA.items():
    df_c, raw_fc_c = run_comparison_multi(
        series_dict, horizons=HORIZONS, n_train=N_TRAIN,
        integration_orders=integration_order,
        save_path=f"results/tables/msfe_all_series_{criterion}.csv",
        **kwargs,
    )
    df_c["criterion"] = criterion
    frames.append(df_c)
    raw_forecasts[criterion] = raw_fc_c

combined = pd.concat(frames, ignore_index=True)
print(combined.to_string(index=False))

# ── Factor model bootstrap (MSW Section 2.4) ─────────────────────────────────
# Bootstrap runs separately per variable type AND per criterion.
# Mixing variable types in one PCA is economically meaningless — unemployment,
# CPI, and bond yields have different scales and dynamics, so factors are
# estimated within each group only.
# REUSE_BOOTSTRAP=True loads from disk if available.
boot_frames = []
for criterion in CRITERIA:
    obs_criterion = combined[combined["criterion"] == criterion]

    for var_type, group in raw_by_type.items():
        boot_path    = f"results/bootstrap/factor_boot_{var_type}_{criterion}.joblib"
        group_series = {n: series_dict[n] for n in group.keys()}
        group_orders = {n: integration_order[n] for n in group.keys()}
        obs_group    = obs_criterion[obs_criterion["series"].isin(group.keys())]

        if REUSE_BOOTSTRAP and os.path.exists(boot_path):
            print(f"Loading bootstrap from {boot_path} ...")
            df_boot = joblib.load(boot_path)
        else:
            df_boot = bootstrap_factor_msfe(
                group_series, obs_group,
                horizons=HORIZONS, n_train=N_TRAIN, n_boot=N_BOOT,
                n_factors=min(4, len(group) - 1),
                max_lag_search=12,
                integration_orders=group_orders,
                lag_criterion=CRITERIA[criterion]["lag_criterion"],
                fixed_lags=CRITERIA[criterion]["fixed_lags"],
            )
            os.makedirs(os.path.dirname(boot_path), exist_ok=True)
            joblib.dump(df_boot, boot_path)
            print(f"Bootstrap saved to {boot_path}")

        df_boot["criterion"] = criterion
        df_boot["var_type"]  = var_type
        boot_frames.append(df_boot)

df_factor_boot = pd.concat(boot_frames, ignore_index=True)
print("\nFactor bootstrap — cross-series median MSFE ratio p-values:")
print(df_factor_boot.to_string(index=False))
os.makedirs("results/tables", exist_ok=True)
df_factor_boot.to_csv("results/tables/factor_boot_pvalues.csv", index=False)

# Save combined before plots so results survive a crash mid-plotting.
combined.to_csv("results/tables/combined_final.csv", index=False)

# ── Plots ─────────────────────────────────────────────────────────────────────
plot_msfe_heatmap(
    combined,
    df_factor_boot=df_factor_boot,
    integration_orders=integration_order,
    save_path="results/plots/msfe_heatmap.png",
)
plot_horizon_scatter(combined,     save_path="results/plots/msfe_horizon_scatter.png")
plot_data_ranges(PROCESSED_DIR,    save_path="results/plots/data_ranges.png")

# Save all forecast inputs so plots.py can regenerate any figure without recomputing.
os.makedirs("results/cache", exist_ok=True)
joblib.dump(raw_forecasts,     "results/cache/raw_forecasts.joblib")
joblib.dump(raw,               "results/cache/raw_series.joblib")
joblib.dump(group_windows,     "results/cache/group_windows.joblib")
joblib.dump(series_dict,       "results/cache/series_dict.joblib")
joblib.dump(integration_order, "results/cache/integration_order.joblib")

# Default forecast vs actual plot — Germany unemployment, h=24, AIC.
_series, _horizon, _criterion = "germany_unemployment", 24, "aic"
_var_type = _series.split("_", 1)[1]
_g_start, _g_end = group_windows[_var_type]
df_direct, df_iterated = raw_forecasts[_criterion][_series][_horizon]
plot_forecast_vs_actual(
    series_name       = _series,
    y                 = series_dict[_series],
    df_direct         = df_direct,
    df_iterated       = df_iterated,
    horizon           = _horizon,
    criterion         = _criterion,
    integration_order = integration_order[_series],
    dates             = raw[_series].loc[_g_start:_g_end].index,
    y_levels          = raw[_series].loc[_g_start:_g_end].values,
    save_path         = f"results/plots/forecast_vs_actual_{_series}_h{_horizon}.png",
)
