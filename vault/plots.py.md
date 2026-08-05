#pythonfile

Generates the figures [[main.py]] saves to `results/plots/` from the tables produced by [[evaluation.py]].

- `plot_msfe_heatmap`: [[MSFE ratio]] grid across series/[[horizon]], annotated with [[factor bootstrap]] p-values.
- `plot_forecast_vs_actual`: forecast vs. real values for one series/horizon/criterion (default: German unemployment, h=24, AIC — set at the bottom of [[main.py]]).
- `plot_horizon_scatter`: MSFE ratio vs. horizon, one point per series.
- `plot_individual_ratios`, `plot_lag_criterion_bars`: additional ratio breakdowns, not currently called from [[main.py]].
- `plot_data_ranges`: shows each series' available date range before the common-window clipping described in [[main.py]].
