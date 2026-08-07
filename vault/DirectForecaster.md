#class

input: [[differenced time series]], lag order p (fixed or selected by AIC/BIC), horizon h

what happens:
- `fit()`: builds the regressor matrix via [[build_lagged_matrix]] (rows `[1, y_t, ..., y_{t-p+1}]`), then builds a horizon-specific target with `_build_target()` — not the one-step-ahead value, but the h-step-ahead cumulative target (MSW eq. 5): plain `y[t'+h]` for I(0), the cumulative sum `X_{t+h} - X_t` for I(1), or the double cumulative sum `X_{t+h} - X_t - h·ΔX_t` for I(2). A single OLS regression is fit directly against that h-step target — one model per horizon, no iteration.
- `predict()`: one-shot — takes the last p lags, prepends the intercept, and calls the fitted model once to get the h-step-ahead forecast directly.

output: forecast of the target [[differenced time series]] value at t+h (still in difference/cumulative-sum space; [[rolling_forecast]] adds the level anchor back for I(1)/I(2))

Contrast with [[IteratedForecaster]]: same [[build_lagged_matrix]] input format and same lag-selection logic, but here the regression target is horizon-specific from the start, instead of chaining a one-step model forward.

Worked numeric example: [[iterated vs direct toy example]]
