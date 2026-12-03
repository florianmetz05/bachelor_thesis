"""
Boxplot of the VAR MSFE-ratio distributions across the four lag
specifications (AIC, BIC, p=4, p=12).

Reads results/tables/msfe_all_pairs_{criterion}.csv (one row per pair x
target x horizon, msfe_ratio = direct/iterated) and draws one box per
criterion.

Drawing delegates to src.plots.plot_var_lag_boxplots so this figure uses the
same lag-rule palette, median/mean markers and axis convention as the figures
in the thesis. Fliers are hidden and the axis is clipped to the whisker range:
the raw ratios have a long right tail (max ~13, from a few near-zero iterated
MSFEs) that otherwise compresses every box into a flat line. Nothing is
dropped from any computed statistic -- box, whiskers, median and mean are all
built from the full sample.

Run from the project root:
    python scripts/var_msfe_boxplot.py
"""
import os, sys
sys.path.insert(0, os.path.abspath("."))

import pandas as pd

from src.plots import plot_var_lag_boxplots, LABEL_CRIT_VAR

TABLES_DIR = "results/tables"
PLOTS_DIR = "results/plots"
CRITERIA = ["aic", "bic", "p4", "p12"]

frames = []
for crit in CRITERIA:
    df = pd.read_csv(os.path.join(TABLES_DIR, f"msfe_all_pairs_{crit}.csv"))
    df["criterion"] = crit
    frames.append(df)
combined = pd.concat(frames, ignore_index=True)

plot_var_lag_boxplots(
    combined,
    save_path=os.path.join(PLOTS_DIR, "var_msfe_boxplot.png"),
    log_label="VAR MSFE ratio boxplot",
    labels=LABEL_CRIT_VAR,
)
