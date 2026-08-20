#class

subclass of [[VARForecaster]] — the [[DirectForecaster]] analogue for pairs

per [[MSW]] Sec 2.2 the direct bivariate forecast is NOT a full system: it is a single OLS regression of the h-step target for series i on a constant and p lags of BOTH series. The other series enters purely as an extra regressor block.

what happens:
- `fit()`: regressors from [[build_lagged_matrix_multi]], target from `_build_target()` (identical h-step targets as [[DirectForecaster]], built on the target column). One equation, one model per horizon.
- `_aic()`: univariate-form criterion `log(σ²) + penalty(k, n)` on that single equation, but k = 1 + N·p since both series' lags are regressors.
- `predict()`: one-shot, last p rows flattened row-major to match the `[1, Y_t, Y_{t-1}, ...]` column order.

the faster growth in k vs [[DirectForecaster]] (two lag blocks instead of one) is the mechanism that should push direct toward higher estimation variance in the bivariate case — see [[var_model]].

`fit()`'s residual is a single column — only one equation is ever estimated, no π-target is ever built. Contrast with [[IteratedVARForecaster]]'s T×2 residual — see [[residual vector vs scalar]].

**validation:** #tobeincluded — belongs in the thesis limitations, not written up anywhere. No external implementation exists to check this against. Verified via the [[h=1 identity check]] (passes at 1.8e-15) — which covers `_build_target`'s row alignment and `predict()`'s flattening, but only at horizon 1. The h>1 direct targets remain unvalidated by construction.
