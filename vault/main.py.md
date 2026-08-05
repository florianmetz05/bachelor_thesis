#pythonfile

Orchestration script — ties [[data.py]], [[models.py]], [[evaluation.py]], and [[plots.py]] together into one end-to-end run. Reads results/tables and results/plots as output.

what it does, in order:

1. Loads every processed CSV in `data/processed/`, one series per European country/variable, skipping `EXCLUDED_SERIES` (from [[data.py]]).
2. Groups series by variable type (e.g. all countries' unemployment together) and clips each group to the common date window shared by all its countries — so a shorter bond-yield history doesn't trim the unemployment sample.
3. Runs [[make_stationary]] on every raw series to get the [[differenced time series]] and each series' integration order.
4. For each of 4 lag specifications following [[MSW]] (AIC, BIC, fixed p=4, fixed p=12 — see [[lag order]]), calls `run_comparison_multi` (in [[evaluation.py]]) to run [[DirectForecaster]] vs [[IteratedForecaster]] across all [[horizon]]s for every series, producing the [[MSFE ratio]] table.
5. For each variable group × lag criterion, runs the [[factor bootstrap]] (`bootstrap_factor_msfe`, in [[evaluation.py]]) to get a p-value for whether the observed [[median MSFE ratio]] is significant. Results are cached to `results/bootstrap/*.joblib` when `REUSE_BOOTSTRAP=True`.
6. Saves the combined MSFE table and bootstrap p-values to `results/tables/`, then generates the figures in `results/plots/` via [[plots.py]] (MSFE heatmap, horizon scatter, data-range plot, one example forecast-vs-actual plot for German unemployment at h=24, AIC).

Key parameters set here: `HORIZONS = [3, 6, 12, 24]`, `N_TRAIN = 120` ([[n_train]]), `N_BOOT = 100`, `DATA_END = "2019-12"` (excludes COVID).
