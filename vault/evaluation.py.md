#pythonfile

Runs the direct-vs-iterated comparison and the significance test. Imports [[build_lagged_matrix]], [[DirectForecaster]], [[IteratedForecaster]] from [[models.py]].

- `run_comparison`: for one series, fits [[DirectForecaster]] and [[IteratedForecaster]] at every [[horizon]] (via [[rolling_forecast]]) and computes the [[MSFE ratio]].
- `run_comparison_multi`: runs `run_comparison` for every series in a group in parallel, stacks results into one table — this is what [[main.py]] calls per lag criterion.
- `bootstrap_factor_msfe` (+ helpers `_simulate_ar`, `_fit_factor_model`, `_one_bootstrap_factor`): implements the [[factor bootstrap]] — fits the null [[autoregressive model]] per series, extracts common/idiosyncratic components, reshuffles them, and re-evaluates MSFE ratios to build the null distribution and p-values. Called once per variable group × lag criterion from [[main.py]].

bivariate versions (see [[var_model]]), operating on panels from [[pairs.py]]:

- `run_comparison_var`: one pair, both target columns, all horizons — [[DirectVARForecaster]] vs [[IteratedVARForecaster]].
- `run_comparison_var_multi`: parallel over all pairs, adds a `pair_type` column ("phillips"/"random") so the two groups can be compared downstream.
- `bootstrap_factor_msfe_var` (+ `_simulate_var`, `_one_bootstrap_factor_var`): see [[factor bootstrap VAR]].
