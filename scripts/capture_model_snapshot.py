"""Capture a broad snapshot of AR + VAR forecaster outputs to a joblib file.

Regression-testing tool: run it before a refactor, run it again after, and diff
the two files. Any change in forecasts, errors, fitted coefficients, or selected
lag orders shows up immediately. Used on 2026-08-05 to verify that replacing
sklearn's LinearRegression with np.linalg.lstsq left results bit-for-bit
identical (192/192 blocks, 22080 lag-selection decisions unchanged).

Run from the project root:

    python3 scripts/capture_model_snapshot.py before.joblib
    #  ... make the change ...
    python3 scripts/capture_model_snapshot.py after.joblib
    python3 scripts/capture_model_snapshot.py --diff before.joblib after.joblib
"""
import sys, os, numpy as np, pandas as pd, joblib
sys.path.insert(0, ".")
from src.models import (DirectForecaster, IteratedForecaster,
                        DirectVARForecaster, IteratedVARForecaster)
from src.data import EXCLUDED_SERIES

# --diff mode: compare two previously captured snapshots.
if len(sys.argv) > 1 and sys.argv[1] == "--diff":
    a, b = joblib.load(sys.argv[2]), joblib.load(sys.argv[3])
    assert set(a) == set(b), "snapshots have different keys"
    worst, lag_mismatch, lag_cells = 0.0, 0, 0
    for k in a:
        x, y_ = a[k], b[k]
        if k[-1] == "coef":
            c1, i1, p1 = x; c2, i2, p2 = y_
            assert p1 == p2, f"selected p differs at {k}: {p1} vs {p2}"
            d = max(np.max(np.abs(c1 - c2)) if c1.size else 0.0, abs(i1 - i2))
        else:
            f1, e1, p1 = x; f2, e2, p2 = y_
            lag_cells += len(p1); lag_mismatch += int((p1 != p2).sum())
            d = max(np.max(np.abs(f1 - f2)), np.max(np.abs(e1 - e2)))
        worst = max(worst, d)
    print(f"blocks compared   : {len(a)}")
    print(f"max abs diff      : {worst:.3e}")
    print(f"lag-order changes : {lag_mismatch} / {lag_cells} rolling origins")
    print("VERDICT:", "IDENTICAL (bit-for-bit)" if worst == 0
          else f"numerically identical ({worst:.2e}, float noise)" if worst < 1e-8
          else f"*** DIFFERS: {worst:.3e} ***")
    sys.exit(0)

out_path = sys.argv[1]

# Real data, so the comparison covers realistic conditioning / lag choices.
raw = {}
for f in sorted(os.listdir("data")):
    if not f.endswith(".csv"):
        continue
    n = f[:-4]
    if n in EXCLUDED_SERIES:
        continue
    df = pd.read_csv(os.path.join("data", f), parse_dates=["observation_date"],
                     index_col="observation_date")
    raw[n] = df[df.columns[0]].loc[:"2019-12"]

names = sorted(raw)[:4]                      # 4 real series
TRUNC = 300                                  # shorter window -> fewer rolling origins
snap = {}

# ── Univariate ───────────────────────────────────────────────────────────────
for name in names:
    y = np.diff(raw[name].to_numpy(dtype=float))[-TRUNC:]
    for crit in ("aic", "bic"):
        for fixed in (None, 12):
            for h in (3, 12):
                for cls in (DirectForecaster, IteratedForecaster):
                    m = cls(horizon=h, integration_order=1, lag_criterion=crit,
                            fixed_lags=fixed)
                    df_r = m.rolling_forecast(y, n_train=120)
                    key = ("ar", name, crit, fixed, h, cls.__name__)
                    snap[key] = (df_r["forecast"].to_numpy(),
                                 df_r["error"].to_numpy(),
                                 df_r["p"].to_numpy())
                    # also the full-sample fitted coefficients
                    m.fit(y)
                    snap[key + ("coef",)] = (np.asarray(m.coef_, dtype=float),
                                             float(m.intercept_),
                                             int(m.fitted_lags_))

# ── Bivariate ────────────────────────────────────────────────────────────────
pairs = [(names[0], names[3]), (names[1], names[2])]
for a, b in pairs:
    ya = np.diff(raw[a].to_numpy(dtype=float))[-TRUNC:]
    yb = np.diff(raw[b].to_numpy(dtype=float))[-TRUNC:]
    n = min(len(ya), len(yb))
    Y = np.column_stack([ya[-n:], yb[-n:]])
    for crit in ("aic", "bic"):
        for fixed in (None, 4):
            for h in (3, 12):
                for ti in (0, 1):
                    for cls in (DirectVARForecaster, IteratedVARForecaster):
                        m = cls(horizon=h, target_index=ti, integration_order=1,
                                lag_criterion=crit, fixed_lags=fixed)
                        df_r = m.rolling_forecast(Y, n_train=120)
                        key = ("var", a, b, crit, fixed, h, ti, cls.__name__)
                        snap[key] = (df_r["forecast"].to_numpy(),
                                     df_r["error"].to_numpy(),
                                     df_r["p"].to_numpy())

joblib.dump(snap, out_path)
print(f"captured {len(snap)} result blocks -> {out_path}")
