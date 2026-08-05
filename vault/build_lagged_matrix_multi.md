#function

VAR analogue of [[build_lagged_matrix]] in `src/models.py`

input: T×N panel `Y` (N=2 here), lag order p

each row is `[1, Y_t, Y_{t-1}, ..., Y_{t-p+1}]` where each `Y_t` is an N-vector — so intercept first, then p lag BLOCKS of width N, most-recent-first. Target is the T×N block `Y[p:]`.

with N=1 it reduces exactly to [[build_lagged_matrix]].

used by [[IteratedVARForecaster]] (one-step system fit) and [[DirectVARForecaster]] (regressor side only, target comes from `_build_target`).
