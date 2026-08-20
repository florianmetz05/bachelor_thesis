#decision

the only validation available for [[DirectVARForecaster]] — statsmodels has no direct-forecast variant to check it against (see [[statsmodels comparison]]), so it is pinned against [[IteratedVARForecaster]], which *was* verified externally.

**the argument:** at h=1 the direct regression IS the iterated VAR's equation for the target series. `_build_target` at h=1 collapses to `y_{t+1}` for both integration_order 0 (`y[starts+1]`) and 1 (`cs[starts+1]-cs[starts]`), and the regressor block `[1, Y_t, …, Y_{t-p+1}]` from [[build_lagged_matrix_multi]] is shared. Same target, same regressors, same OLS ⇒ the two forecasters must agree to floating-point precision.

**p must be fixed.** `DirectVARForecaster._aic` scores one equation (`log σ²`, k = 1 + N·p); `IteratedVARForecaster._aic` scores the system (`log|Σ̂|`, k = N(Np+1)). They generally select different p, and the identity only holds at equal p. So the check runs `fixed_lags` ∈ {1, 2, 4, 12}, not AIC/BIC.

**what it actually exercises:** `_build_target`'s row alignment (the `starts = arange(n_rows) + p - 1` vs `+ p` offset) and `predict()`'s row-major flattening against the `[1, Y_t, Y_{t-1}, …]` column order — the two places most likely to be off by one. It does *not* validate the h>1 direct targets, which remain unchecked by construction.

**result (2026-08-04):** pass. `scripts/var_h1_identity_check.py` on the German Phillips pair, both target directions × 4 fixed lag orders × 226 rolling origins: worst max |direct − iterated| = 1.8e-15, MSFE ratio exactly 1.000 in all 8 combos. Both integration orders are covered incidentally — `germany_unemployment` is I(1), `germany_cpi` is I(0). Output: `results/tables/var_h1_identity_check.csv`.

**for the thesis:** #tobeincluded — no limitations section exists in `thesis.tex` yet, and neither validation is mentioned. Still worth one sentence in the limitations — the iterated VAR is validated against an external implementation, the direct VAR only internally, and only at h=1.
