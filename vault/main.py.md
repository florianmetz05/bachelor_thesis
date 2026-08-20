#pythonfile

Orchestration script — ties [[data.py]], [[models.py]], [[evaluation.py]], and [[plots.py]] together into one end-to-end run. Reads results/tables and results/plots as output.

what it does, in order:

1. Loads every processed CSV in `data/processed/`, one series per European country/variable, skipping `EXCLUDED_SERIES` (from [[data.py]]).
2. Groups series by variable type (e.g. all countries' unemployment together) and clips each group to the common date window shared by all its countries — so a shorter bond-yield history doesn't trim the unemployment sample.
3. Runs [[make_stationary]] on every raw series to get the [[differenced time series]] and each series' integration order.
4. For each of 4 lag specifications following [[MSW]] (AIC, BIC, fixed p=4, fixed p=12 — see [[lag order]]), calls `run_comparison_multi` (in [[evaluation.py]]) to run [[DirectForecaster]] vs [[IteratedForecaster]] across all [[horizon]]s for every series, producing the [[MSFE ratio]] table.
5. For each variable group × lag criterion, runs the [[factor bootstrap]] (`bootstrap_factor_msfe`, in [[evaluation.py]]) to get a p-value for whether the observed [[median MSFE ratio]] is significant. Results are cached to `results/bootstrap/*.joblib` when `REUSE_BOOTSTRAP=True`.
6. Saves the combined MSFE table and bootstrap p-values to `results/tables/`, then generates the figures in `results/plots/` via [[plots.py]] (MSFE heatmap, horizon scatter, data-range plot, one example forecast-vs-actual plot for German unemployment at h=24, AIC).

Steps 4–6 are the univariate half, guarded by `RUN_UNIVARIATE`. The bivariate half (`RUN_VAR`) was added 2026-08-05 and follows the same shape:

7. `random_pairs(available, N_PAIRS, PAIR_SEED)` draws the pairs (the [[cross-category rule]] applies), `build_pair_panels()` turns them into T×2 panels — both from [[pairs.py]].
8. For each of the same 4 lag specifications, `run_comparison_var_multi` runs [[DirectVARForecaster]] vs [[IteratedVARForecaster]] over every pair × both target columns × every [[horizon]] → `results/tables/msfe_all_pairs_{criterion}.csv`.
9. `bootstrap_factor_msfe_var` ([[factor bootstrap VAR]]) per criterion → `results/tables/factor_boot_pvalues_var.csv`. #tobeincluded — **Not** split by variable type, unlike the univariate bootstrap: every pair spans two types by construction, so all pairs enter one PCA together. Worth a sentence in the thesis methodology — it's a real departure from the univariate rationale ("mixing variable types in one PCA is economically meaningless"), forced by the [[cross-category rule]].
10. Caches `raw_forecasts_var`, `panels`, and `pairs` to `results/cache/` so VAR figures can be designed after the run without recomputing. **No VAR plots yet** — `plot_msfe_heatmap`/`plot_horizon_scatter` are built around the univariate `series` → `var_type` split, which doesn't exist on VAR output (columns are `pair`/`target`/`target_index`), so VAR-specific plotting functions are still to be written.

#tobeincluded — Only random pairs are used — the economically motivated Phillips pairs are deliberately excluded from this pipeline, since [[MSW]]'s design is a stratified random subsample with no such subset. `scripts/var_german_phillips.py` remains as a separate cut for that discussion.

Key parameters set here: `HORIZONS = [3, 6, 12, 24]`, `N_TRAIN = 120` ([[n_train]]), `N_BOOT`, `N_PAIRS`, `PAIR_SEED` (fixes which pairs are drawn — keep stable across runs), `DATA_END = "2019-12"` (excludes COVID), and the `RUN_UNIVARIATE` / `RUN_VAR` toggles so one half can be re-run without recomputing the other.
