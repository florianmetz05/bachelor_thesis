"""Verification of the models.py fixes. Run from the project root."""
import sys, numpy as np, pandas as pd
sys.path.insert(0, ".")
from src.models import (build_lagged_matrix, build_lagged_matrix_multi, trim_for_ic,
                        DirectForecaster, IteratedForecaster,
                        DirectVARForecaster, IteratedVARForecaster)

ok = lambda c, m: print(("  PASS  " if c else "  FAIL  ") + m) or c
fails = []
def check(c, m):
    if not ok(c, m): fails.append(m)

print("\n[1] build_lagged_matrix p=0")
X, yo = build_lagged_matrix(np.arange(10.0), 0)
check(X.shape == (10, 1) and np.all(X == 1.0), "p=0 gives intercept-only 10x1 design")
check(len(yo) == 10, "p=0 target keeps all T rows")
Xm, Ym = build_lagged_matrix_multi(np.arange(10.0).reshape(-1, 1), 0)
check(np.allclose(X, Xm) and np.allclose(yo, Ym.ravel()), "p=0 matches build_lagged_matrix_multi")
for p in (1, 3, 7):  # regression: p>0 unchanged
    Xa, ya = build_lagged_matrix(np.arange(20.0), p)
    Xb, yb = build_lagged_matrix_multi(np.arange(20.0).reshape(-1, 1), p)
    check(np.allclose(Xa, Xb) and np.allclose(ya, yb.ravel()), f"p={p} AR/VAR design matrices agree")

print("\n[2] trim_for_ic gives a constant IC sample across p")
rng = np.random.default_rng(0)
y = rng.standard_normal(300)
for h, cls in ((3, DirectForecaster), (1, IteratedForecaster)):
    m = cls(horizon=h, integration_order=1, max_lag_search=12)
    n_rows = set()
    for p in range(0, 13):
        T = len(m._trim_for_ic(y, p))
        n_rows.add(T - p - h + 1 if cls is DirectForecaster else T - p)
    check(len(n_rows) == 1, f"{cls.__name__}: n_rows identical for all p (got {n_rows})")
check(len(trim_for_ic(y, 12, 12)) == len(y), "no trim when p == max_lag_search")
Y2 = rng.standard_normal((300, 2))
check(trim_for_ic(Y2, 4, 12).shape == (292, 2), "trim works on a T x N panel too")

print("\n[3] univariate fit no longer crashes (AIC/BIC, all horizons)")
for crit in ("aic", "bic"):
    for h in (1, 3, 6, 12, 24):
        for cls in (DirectForecaster, IteratedForecaster):
            m = cls(horizon=h, integration_order=1, lag_criterion=crit)
            try:
                m.fit(y); m.predict_from_series(y)
                check(True, f"{cls.__name__} h={h} {crit} -> p={m.fitted_lags_}")
            except Exception as e:
                check(False, f"{cls.__name__} h={h} {crit}: {type(e).__name__}: {e}")

print("\n[4] p=0 forecasting path (white noise forces p=0)")
wn = rng.standard_normal(400) * 0.001
for h in (1, 6, 24):
    m = IteratedForecaster(horizon=h, integration_order=1, fixed_lags=0)
    m.fit(wn)
    v = m.predict_from_series(wn)
    check(np.isfinite(v) and abs(v - h * m.intercept_) < 1e-9,
          f"p=0 iterated h={h}: forecast == h * intercept ({v:.3e})")
    mv = IteratedVARForecaster(horizon=h, integration_order=1, fixed_lags=0)
    mv.fit(np.column_stack([wn, wn * 2]))
    vv = mv.predict_from_series(np.column_stack([wn, wn * 2]))
    check(np.isfinite(vv), f"p=0 iterated VAR h={h}: finite forecast")

print("\n[5] h=1 identity: direct == iterated at fixed lags (unchanged invariant)")
for p in (1, 2, 4, 12):
    d = DirectForecaster(horizon=1, integration_order=1, fixed_lags=p).rolling_forecast(y, 150)
    i = IteratedForecaster(horizon=1, integration_order=1, fixed_lags=p).rolling_forecast(y, 150)
    mx = float(np.max(np.abs(d["forecast"] - i["forecast"])))
    check(mx < 1e-9, f"AR p={p}: max |direct-iterated| = {mx:.2e}")
for p in (1, 2, 4):
    Yp = np.column_stack([y, np.roll(y, 1) * 0.5 + rng.standard_normal(300) * 0.3])
    d = DirectVARForecaster(horizon=1, integration_order=1, fixed_lags=p).rolling_forecast(Yp, 150)
    i = IteratedVARForecaster(horizon=1, integration_order=1, fixed_lags=p).rolling_forecast(Yp, 150)
    mx = float(np.max(np.abs(d["forecast"] - i["forecast"])))
    check(mx < 1e-9, f"VAR p={p}: max |direct-iterated| = {mx:.2e}")

print("\n[6] VAR lag selection unchanged by the refactor (spot check vs. explicit offset)")
mv = IteratedVARForecaster(horizon=1, target_index=0, integration_order=1)
same = all(np.array_equal(mv._trim_for_ic(Y2, p), Y2[max(0, 12 - p):]) for p in range(13))
check(same, "VARForecaster._trim_for_ic delegation is byte-identical to the old inline code")

print("\n" + ("ALL CHECKS PASSED" if not fails else f"{len(fails)} FAILURES: {fails}"))
sys.exit(1 if fails else 0)
