#class

input: [[differenced time series]], lag order p (fixed or selected by AIC/BIC), horizon h

what happens:
- `fit()`: builds the regressor matrix via [[build_lagged_matrix]] and fits a single one-step-ahead AR(p) by OLS (MSW eq. 1-2) — no horizon shift, the target is always just the next value.
- `predict()`: chains that one-step model forward h times ("reiteration" — see the loop at `src/models.py:261`). At each of the h steps it predicts the next value from the current lag window, then slides the window forward (drops the oldest lag, inserts the new prediction) and repeats. Along the way it accumulates the running sum (I(1): `cumulative`) or weighted double-running-sum (I(2): `double_cumulative`) of the h one-step predictions, per MSW eq. 3.

output: forecast of the target [[differenced time series]] value at t+h — for I(0) just the final iterated prediction, for I(1)/I(2) the accumulated sum ([[rolling_forecast]] then adds the level anchor back to get an actual level forecast)

Contrast with [[DirectForecaster]]: same [[build_lagged_matrix]] input format and same lag-selection logic, but here only one one-step model is ever fit, and the h-step forecast is built by repeatedly feeding its own output back in, instead of estimating a separate regression per horizon.

Worked numeric example: [[iterated vs direct toy example]]
