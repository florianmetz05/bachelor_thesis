#class

subclass of [[VARForecaster]] — the [[IteratedForecaster]] analogue for pairs

what happens:
- `fit()`: builds regressors via [[build_lagged_matrix_multi]], fits ONE one-step VAR(p) by multivariate OLS (`np.linalg.lstsq` — all equations share the same X, so this equals N separate OLS regressions). Stores `Phi_` (p matrices, N×N) and a length-N `intercept_`.
- `_aic()`: system criterion `log|Σ̂| + penalty(k, n)` with k = N(Np+1) (Lütkepohl 2005 eq. 4.3.9), computed on the one-step regression — same convention as [[IteratedForecaster]].
- `predict()`: chains the one-step VAR forward h times, accumulating only the target column into `cumulative` (I(1)) / `double_cumulative` (I(2)).

output: h-step forecast of the target column, same difference-space convention as [[IteratedForecaster]]

`fit()`'s residual is T×2 (both equations at once), unlike [[DirectVARForecaster]]'s single column — see [[residual vector vs scalar]] for why, and why it doesn't change what gets scored.
