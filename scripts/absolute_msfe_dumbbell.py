"""
Absolute performance of the eight univariate forecasting methods
(2 models x 4 lag rules), for the appendix.

Every MSFE figure in the results section draws R = MSFE(direct)/MSFE(iterated),
which compares the two models within a lag rule and is silent on which of the
eight specifications forecasts best. This figure fills that gap: each method's
MSFE is divided by the MSFE of the iterated AIC forecast within the same series
and horizon, so the numbers are scale-free and can be pooled across series.

One panel per horizon, one row per lag rule, two markers per row -- iterated
(filled) and direct (open) -- joined by a segment whose length is that lag
rule's iterated-over-direct advantage. Marker positions therefore give the
absolute ranking and segment lengths give R, in one figure.

Reads results/tables/combined_final.csv and delegates to
src.plots.plot_absolute_msfe_dumbbell, so the lag-rule palette and the on-page
text sizing match the thesis figures.

Run from the project root:
    python scripts/absolute_msfe_dumbbell.py
"""
import os, sys
sys.path.insert(0, os.path.abspath("."))

import pandas as pd

from src.plots import plot_absolute_msfe_dumbbell

TABLES_DIR = "results/tables"
PLOTS_DIR = "results/plots"

combined = pd.read_csv(os.path.join(TABLES_DIR, "combined_final.csv"))

plot_absolute_msfe_dumbbell(
    combined,
    save_path=os.path.join(PLOTS_DIR, "msfe_absolute_dumbbell.png"),
    bench_model="iterated",
    bench_crit="aic",
)

# Bivariate counterpart. The pairs cross variable groups, so the ratios are
# summarised as the median across the 4000 pair-targets at each horizon rather
# than through the cell structure of the univariate results.
combined_var = pd.read_csv(os.path.join(TABLES_DIR, "combined_final_var.csv"))

plot_absolute_msfe_dumbbell(
    combined_var,
    save_path=os.path.join(PLOTS_DIR, "var_absolute_dumbbell.png"),
    bench_model="iterated",
    bench_crit="aic",
    design="bivariate",
)
