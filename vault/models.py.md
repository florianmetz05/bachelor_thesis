#pythonfile

**OLS backend (2026-08-05):** all regressions go through `_ols_fit` / `_ols_residuals`, thin wrappers over `np.linalg.lstsq`. These replaced `sklearn.linear_model.LinearRegression(fit_intercept=False)`, which was pure overhead here — sklearn solves the same problem with the same LAPACK routine (gelsd) but adds per-call validation that dominates on these small designs, and `_select_lags` refits 13 candidates at *every* rolling origin. Verified bit-for-bit identical (192/192 snapshot blocks, 0 changes across 22080 lag-selection decisions) via `scripts/capture_model_snapshot.py --diff`. Measured ~4.5× faster for AR, ~2× for VAR (the iterated VAR already used `lstsq` directly, so it had less to gain). sklearn is still a dependency for PCA in the [[factor bootstrap]]. 

heart of the codebase

[[build_lagged_matrix]] turns the time series into the correct format .

[[ARForecaster]] is the shared parent class — handles lag selection (AIC/BIC) and [[rolling_forecast]], the expanding-window pseudo-out-of-sample evaluation loop.

[[IteratedForecaster]] and [[DirectForecaster]] subclass it and then predict the target value.

bivariate half (see [[var_model]]): [[build_lagged_matrix_multi]] → [[VARForecaster]] parent → [[IteratedVARForecaster]] and [[DirectVARForecaster]]. Pairs come from [[pairs.py]].

Used by [[evaluation.py]] to run the comparisons that [[main.py]] orchestrates.



