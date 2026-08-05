#function 

input: [[differenced time series]]

`build_lagged_matrix(y, p)` in `src/models.py` turns a 1D series into the regressor matrix used to fit an AR(p) by OLS: each row is `[1, y_t, y_{t-1}, ..., y_{t-p+1}]` (intercept, then lags most-recent-first), paired with `y_{t+1}` as the one-step-ahead target.

Example: `y = [1,2,3,4,5,6,7,8,9]`, `p = 2`.

```
X (intercept, lag1, lag2)     y_out (target)
[1,  2,  1]                →   3
[1,  3,  2]                →   4
[1,  4,  3]                →   5
[1,  5,  4]                →   6
[1,  6,  5]                →   7
[1,  7,  6]                →   8
[1,  8,  7]                →   9
```

Each row slides forward one step: row 1 says "given y=2 preceded by y=1, predict the next value" (which was 3). With T=9 points and p=2 lags, the first p points are consumed as pure history, leaving T−p = 7 usable rows.

Used by both [[IteratedForecaster]] (fits this one-step model, then iterates forward) and, indirectly, [[DirectForecaster]] (same lag structure, but regresses on the h-step-ahead target instead of the one-step target).
