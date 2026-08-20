"""
Boxplot of the univariate AR MSFE-ratio distributions across the four lag
specifications (AIC, BIC, p=4, p=12).

Reads results/tables/msfe_all_series_{criterion}.csv (one row per series x
horizon, msfe_ratio = direct/iterated) and draws one box per criterion.

Drawing delegates to src.plots.plot_var_lag_boxplots -- the same routine used
for the VAR panel, since both tables carry criterion/msfe_ratio columns -- so
this figure shares the lag-rule palette, median/mean markers and axis
convention with the thesis figures. Fliers are hidden and the axis is clipped
to the whisker range; nothing is dropped from any computed statistic.

Note this is the RAW per-series distribution. The thesis figure
(results/plots/msfe_lag_boxplots.png, via plots.plot_lag_ratio_boxplots) shows
the cross-country group medians instead, which is the quantity MSW summarise.

Run from the project root:
    python scripts/ar_msfe_boxplot.py
"""
import os, sys
sys.path.insert(0, os.path.abspath("."))

import pandas as pd

from src.plots import plot_var_lag_boxplots

TABLES_DIR = "results/tables"
PLOTS_DIR = "results/plots"
CRITERIA = ["aic", "bic", "p4", "p12"]

frames = []
for crit in CRITERIA:
    df = pd.read_csv(os.path.join(TABLES_DIR, f"msfe_all_series_{crit}.csv"))
    df["criterion"] = crit
    frames.append(df)
combined = pd.concat(frames, ignore_index=True)

plot_var_lag_boxplots(
    combined,
    save_path=os.path.join(PLOTS_DIR, "ar_msfe_boxplot.png"),
    log_label="AR MSFE ratio boxplot",
)
