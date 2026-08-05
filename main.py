import os
import time
import joblib
import numpy as np
import pandas as pd
from collections import defaultdict
from src.data import make_stationary, EXCLUDED_SERIES
from src.evaluation import (
    run_comparison_multi, bootstrap_factor_msfe,
    run_comparison_var_multi, bootstrap_factor_msfe_var,
)
from src.pairs import random_pairs, build_pair_panels
from src.plots import (
    plot_msfe_heatmap, plot_forecast_vs_actual, plot_horizon_scatter,
    plot_data_ranges,
)

_RUN_START = time.perf_counter()  # reported at the very end of the script

# ── Parameters ────────────────────────────────────────────────────────────────
PROCESSED_DIR    = "data"
HORIZONS         = [3, 6, 12, 24]         # forecast horizons in months
N_TRAIN          = 120                    # initial training window in months (MSW use 120)
N_BOOT           = 50                     # bootstrap replications
N_PAIRS          = 50                     # bivariate VAR pairs drawn (MSW draw 2000 from 170 series)
PAIR_SEED        = 42                     # fixes WHICH pairs are drawn — keep stable across runs
REUSE_BOOTSTRAP  = False                  # set to False to recompute the bootstrap
DATA_END         = "2019-12"              # truncate all series here to exclude COVID

# Which halves of the analysis to run. Both are expensive; the VAR side more so,
# since the iterated model estimates a full system per pair and every pair is
# evaluated twice (once per target column). Toggle to iterate on one side
# without recomputing the other.
RUN_UNIVARIATE   = True
RUN_VAR          = True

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

# ── Lag specifications ───────────────────────────────────────────────────────
# Four lag specifications following MSW §2.1.3: AIC, BIC, fixed p=4, fixed p=12.
# MSW §2.2: "The same four methods of lag determination are used as in the
# analysis of the univariate models" — so the VAR section below reuses this dict.
CRITERIA = {
    "aic": {"lag_criterion": "aic", "fixed_lags": None},
    "bic": {"lag_criterion": "bic", "fixed_lags": None},
    "p4":  {"lag_criterion": "aic", "fixed_lags": 4},
    "p12": {"lag_criterion": "aic", "fixed_lags": 12},
}

os.makedirs("results/tables", exist_ok=True)
os.makedirs("results/cache",  exist_ok=True)

# ═════════════════════════════════════════════════════════════════════════════
# Univariate (AR) — direct vs. iterated
# ═════════════════════════════════════════════════════════════════════════════
if RUN_UNIVARIATE:
    print(f"\n{'=' * 78}\nUnivariate AR — direct vs. iterated\n{'=' * 78}")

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

    # ── Factor model bootstrap (MSW Section 2.4) ─────────────────────────────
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
    df_factor_boot.to_csv("results/tables/factor_boot_pvalues.csv", index=False)

    # Save combined before plots so results survive a crash mid-plotting.
    combined.to_csv("results/tables/combined_final.csv", index=False)

    # ── Plots ────────────────────────────────────────────────────────────────
    plot_msfe_heatmap(
        combined,
        df_factor_boot=df_factor_boot,
        integration_orders=integration_order,
        save_path="results/plots/msfe_heatmap.png",
    )
    plot_horizon_scatter(combined,     save_path="results/plots/msfe_horizon_scatter.png")
    plot_data_ranges(PROCESSED_DIR,    save_path="results/plots/data_ranges.png")

    # Save all forecast inputs so plots.py can regenerate any figure without recomputing.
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
else:
    print("\nRUN_UNIVARIATE = False — skipping the univariate section.")


# ═════════════════════════════════════════════════════════════════════════════
# Bivariate (VAR) — direct vs. iterated, MSW Section 2.2 / 5
# ═════════════════════════════════════════════════════════════════════════════
if RUN_VAR:
    print(f"\n{'=' * 78}\nBivariate VAR — direct vs. iterated\n{'=' * 78}")

    # ── Pair selection ───────────────────────────────────────────────────────
    # MSW pair 170 series into bivariate VARs and draw a stratified random
    # subsample (2000 pairs), always ACROSS series categories — never two series
    # of the same kind. random_pairs() implements that rule. N_PAIRS controls how
    # many are drawn, PAIR_SEED which ones — keeping the seed fixed means a rerun
    # evaluates the identical pair set, so results stay comparable across runs.
    #
    # Only random pairs are used here, matching MSW's design. The economically
    # motivated (unemployment, CPI) Phillips pairs are deliberately NOT part of
    # this pipeline — see scripts/var_german_phillips.py for that separate cut.
    available = sorted(series_dict.keys())
    pairs     = random_pairs(available, n_pairs=N_PAIRS, seed=PAIR_SEED)
    panels    = build_pair_panels(pairs, raw, integration_order)
    print(f"Drew {len(pairs)} pairs, built {len(panels)} usable panels.")

    # ── Observed MSFE ratios ─────────────────────────────────────────────────
    # Each pair is evaluated twice — once per target column — as in MSW, who
    # compute 4000 forecasts from 2000 pairs.
    var_frames, raw_forecasts_var = [], {}
    for criterion, kwargs in CRITERIA.items():
        df_v, raw_fc_v = run_comparison_var_multi(
            panels, horizons=HORIZONS, n_train=N_TRAIN,
            max_lag_search=12,
            **kwargs,
        )
        df_v["criterion"] = criterion
        df_v.to_csv(f"results/tables/msfe_all_pairs_{criterion}.csv", index=False)
        var_frames.append(df_v)
        raw_forecasts_var[criterion] = raw_fc_v

    combined_var = pd.concat(var_frames, ignore_index=True)
    print(combined_var.to_string(index=False))

    # ── Factor bootstrap for pairs ───────────────────────────────────────────
    # Unlike the univariate bootstrap above, this does NOT split by variable
    # type: every pair spans two different variable types by construction (the
    # cross-category rule), so there is no variable-type grouping to split on.
    # All pairs therefore enter one PCA — the residual matrix is T x 2*n_pairs
    # in pair-major column order. See [[factor bootstrap VAR]] in the vault for
    # the three ways this differs from the univariate version.
    boot_var_frames = []
    for criterion in CRITERIA:
        boot_path     = f"results/bootstrap/factor_boot_var_{criterion}.joblib"
        obs_criterion = combined_var[combined_var["criterion"] == criterion]

        if REUSE_BOOTSTRAP and os.path.exists(boot_path):
            print(f"Loading VAR bootstrap from {boot_path} ...")
            df_boot_v = joblib.load(boot_path)
        else:
            df_boot_v = bootstrap_factor_msfe_var(
                panels, obs_criterion,
                horizons=HORIZONS, n_train=N_TRAIN, n_boot=N_BOOT,
                n_factors=min(4, 2 * len(panels) - 1),
                max_lag_search=12,
                lag_criterion=CRITERIA[criterion]["lag_criterion"],
                fixed_lags=CRITERIA[criterion]["fixed_lags"],
            )
            os.makedirs(os.path.dirname(boot_path), exist_ok=True)
            joblib.dump(df_boot_v, boot_path)
            print(f"VAR bootstrap saved to {boot_path}")

        df_boot_v["criterion"] = criterion
        boot_var_frames.append(df_boot_v)

    df_factor_boot_var = pd.concat(boot_var_frames, ignore_index=True)
    print("\nFactor bootstrap (VAR) — cross-pair median MSFE ratio p-values:")
    print(df_factor_boot_var.to_string(index=False))
    df_factor_boot_var.to_csv("results/tables/factor_boot_pvalues_var.csv", index=False)
    combined_var.to_csv("results/tables/combined_final_var.csv", index=False)

    # Cache everything the (still to be written) VAR plotting functions will need,
    # so figures can be designed after the run without recomputing anything.
    joblib.dump(raw_forecasts_var, "results/cache/raw_forecasts_var.joblib")
    joblib.dump(panels,            "results/cache/pair_panels.joblib")
    joblib.dump(pairs,             "results/cache/pairs.joblib")

    # NOTE: no VAR plots yet. plot_msfe_heatmap / plot_horizon_scatter are built
    # around the univariate `series` -> `var_type` split, which does not exist on
    # this output (columns are pair / target / target_index instead). VAR-specific
    # plotting functions are deferred until after the run — the caches above make
    # that safe.
else:
    print("\nRUN_VAR = False — skipping the bivariate VAR section.")


# ── Total runtime ─────────────────────────────────────────────────────────────
_elapsed = time.perf_counter() - _RUN_START
_h, _rem = divmod(_elapsed, 3600)
_m, _s   = divmod(_rem, 60)
print(f"\n{'=' * 78}\nTotal runtime: {int(_h)}h {int(_m)}m {_s:.1f}s ({_elapsed:.1f}s)\n{'=' * 78}")
