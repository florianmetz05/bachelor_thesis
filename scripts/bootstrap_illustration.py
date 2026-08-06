"""
Illustration of a single factor-bootstrap replication, for the thesis write-up.

Runs the exact pipeline used in the real bootstrap (src/evaluation.py) on the
unemployment variable group, but stops after ONE replication and plots the
generated pseudo-series instead of running the rolling evaluation.

Two variants are drawn from the SAME residual matrix E, so the only difference
between them is how the residuals are reshuffled:

  solid   factor bootstrap (what the thesis implements)
          e_it = λ_i·F_t + u_it, factor scores F reshuffled with ONE shared time
          index across all countries, idiosyncratic u reshuffled independently.
          Co-movement across countries is preserved.

  dotted  naive bootstrap (no factor model)
          the raw residual columns are reshuffled independently per country.
          Any cross-country co-movement in the shocks is destroyed.

Both are then fed through the SAME fitted null AR(p_i) recursion, so in both
cases the null "the iterated AR(p_i) is the true DGP" holds by construction —
the variants differ only in the cross-sectional dependence of the shocks.

Run from the project root:
    python scripts/bootstrap_illustration.py
"""
import os, sys
sys.path.insert(0, os.path.abspath("."))

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from src.data import make_stationary, EXCLUDED_SERIES
from src.models import IteratedForecaster, build_lagged_matrix
from src.evaluation import _fit_factor_model, _simulate_ar

# ── Parameters (match main.py) ───────────────────────────────────────────────
PROCESSED_DIR = "data"
DATA_END      = "2019-12"
# Variable group used for the illustration. bond_yield is chosen because its
# one-step residuals have by far the strongest cross-country co-movement
# (mean |corr| 0.64, vs 0.07 for unemployment — shared euro-area rate shocks),
# so the difference the factor model makes is actually visible, and because the
# series are reported with enough precision to avoid the rounding staircase
# that shows up in the differenced unemployment rates.
VAR_TYPE      = "bond_yield"
MAX_LAG       = 12
LAG_CRITERION = "aic"
FIXED_LAGS    = None
SEED          = 42
SHOW_COUNTRIES = [f"germany_{VAR_TYPE}", f"france_{VAR_TYPE}"]

OUT_PATH = "results/plots/bootstrap_illustration.png"

# ── Load the unemployment group on its common window ─────────────────────────
raw: dict[str, pd.Series] = {}
for fname in os.listdir(PROCESSED_DIR):
    if not fname.endswith(".csv"):
        continue
    name = fname.replace(".csv", "")
    if name in EXCLUDED_SERIES:
        continue
    if name.split("_", 1)[1] != VAR_TYPE:
        continue
    df = pd.read_csv(os.path.join(PROCESSED_DIR, fname),
                     parse_dates=["observation_date"], index_col="observation_date")
    raw[name] = df[df.columns[0]].loc[:DATA_END]

# common window across the group, as in main.py
g_start = max(s.index.min() for s in raw.values())
g_end   = min(s.index.max() for s in raw.values())
raw_levels = {name: s.loc[g_start:g_end].values for name, s in raw.items()}
dates      = next(iter(raw.values())).loc[g_start:g_end].index

print(f"{VAR_TYPE}: {len(raw_levels)} series, {g_start.date()} → {g_end.date()}")

# ── Stationarity (ADF, differenced per series) ───────────────────────────────
series_dict, integration_order = make_stationary(raw_levels)
names = list(series_dict.keys())
N     = len(names)

# ── Step 1: fit the null AR(p_i) on each series, collect one-step residuals ──
all_p, all_coef, all_intercept, residuals_list = [], [], [], []
for name in names:
    y  = np.asarray(series_dict[name], dtype=float)
    nm = IteratedForecaster(horizon=1, integration_order=integration_order[name],
                            max_lag_search=MAX_LAG, lag_criterion=LAG_CRITERION,
                            fixed_lags=FIXED_LAGS)
    nm.fit(y)
    p = nm.fitted_lags_
    X_full, y_out_full = build_lagged_matrix(y, p)
    residuals_list.append(y_out_full - nm.model_.predict(X_full))
    all_p.append(p)
    all_coef.append(nm.coef_)
    all_intercept.append(nm.intercept_)

# ── Step 2: T×N residual matrix + factor model ───────────────────────────────
min_len = min(len(r) for r in residuals_list)
E = np.column_stack([r[-min_len:] for r in residuals_list])      # T × N
n_factors = min(4, N - 1)
F, Lambda, U = _fit_factor_model(E, n_factors=n_factors)
print(f"residual matrix E: {E.shape[0]}×{E.shape[1]}, {n_factors} factors")

# ── Step 3: ONE replication, both variants, same rng seed ────────────────────
T_f = F.shape[0]
T_u = U.shape[0]
T_e = E.shape[0]

# (a) factor bootstrap: shared factor reshuffle + independent idiosyncratic
rng = np.random.default_rng(SEED)
f_idx  = rng.integers(0, T_f, size=T_f)            # ONE shared index, all series
F_boot = F[f_idx]
U_boot = np.column_stack([U[rng.integers(0, T_u, size=T_u), i] for i in range(N)])
E_factor = F_boot @ Lambda.T + U_boot

# (b) naive bootstrap: reshuffle raw residual columns independently
rng_naive = np.random.default_rng(SEED)
E_naive = np.column_stack([E[rng_naive.integers(0, T_e, size=T_e), i] for i in range(N)])

# ── Step 4: feed both through the SAME null AR(p_i) recursion ────────────────
sim_factor, sim_naive = {}, {}
for i, name in enumerate(names):
    y_i = np.asarray(series_dict[name], dtype=float)
    sim_factor[name] = _simulate_ar(y_i[:all_p[i]], all_coef[i], all_intercept[i], E_factor[:, i])
    sim_naive[name]  = _simulate_ar(y_i[:all_p[i]], all_coef[i], all_intercept[i], E_naive[:, i])

# ── Cross-country correlation: the thing the factor model is there to keep ───
def _mean_abs_offdiag_corr(M: np.ndarray) -> float:
    C = np.corrcoef(M, rowvar=False)
    iu = np.triu_indices_from(C, k=1)
    return float(np.mean(np.abs(C[iu])))

print("\nmean |cross-country correlation| of the one-step shocks")
print(f"  real residuals E      : {_mean_abs_offdiag_corr(E):.3f}")
print(f"  factor bootstrap      : {_mean_abs_offdiag_corr(E_factor):.3f}   (preserved)")
print(f"  naive reshuffle       : {_mean_abs_offdiag_corr(E_naive):.3f}   (destroyed)")

# ── Plot the two example countries ───────────────────────────────────────────
show = [c for c in SHOW_COUNTRIES if c in sim_factor][:2]
if len(show) < 2:
    show = names[:2]

# Both countries share each panel, so that co-movement (the thing the factor
# model exists to preserve) is actually visible: solid = factor bootstrap,
# dotted = naive reshuffle.
COL = {show[0]: "#0072B2", show[1]: "#D55E00"}
WINDOW = 120   # months plotted; the full 250 is too dense to read co-movement

fig, axes = plt.subplots(2, 1, figsize=(11, 6.5), sharex=True, sharey=True)

panels = [
    (axes[0], sim_factor, "-",
     f"factor bootstrap — shared factor reshuffle, co-movement preserved "
     f"(mean |corr| = {_mean_abs_offdiag_corr(E_factor):.2f})"),
    (axes[1], sim_naive, ":",
     f"naive reshuffle — no factor model, shocks independent per country "
     f"(mean |corr| = {_mean_abs_offdiag_corr(E_naive):.2f})"),
]

for ax, sim, ls, title in panels:
    ax.axhline(0, color="#c8c8c8", lw=0.8, zorder=1)
    # Real observed data behind, in black — the pseudo-series are meant to be
    # plausible alternative realisations of this, not reproductions of it.
    for name in show:
        y_real = np.asarray(series_dict[name], dtype=float)[:WINDOW]
        ax.plot(np.arange(len(y_real)), y_real, color="#2b2b2b", lw=1.0,
                alpha=0.45, zorder=2,
                label="real data" if name == show[0] else None)
    for name in show:
        y = sim[name][:WINDOW]
        ax.plot(np.arange(len(y)), y, color=COL[name], lw=1.4, ls=ls, zorder=3,
                label=name.replace(f"_{VAR_TYPE}", "").capitalize())
    ax.set_title(title, loc="left", fontsize=10.5)
    ax.set_ylabel("stationary transform")
    ax.spines[["top", "right"]].set_visible(False)

axes[0].legend(frameon=False, fontsize=9, loc="upper right", ncol=3)
axes[-1].set_xlabel("months since start of the common window")
fig.suptitle(
    f"One bootstrap replication under $H_0$ — {VAR_TYPE.replace('_', ' ')} group "
    f"({N} countries, {n_factors} factors, real data mean |corr| = "
    f"{_mean_abs_offdiag_corr(E):.2f})",
    fontsize=12, y=0.99,
)
fig.tight_layout()

os.makedirs(os.path.dirname(OUT_PATH), exist_ok=True)
fig.savefig(OUT_PATH, dpi=200, bbox_inches="tight")
print(f"\nsaved → {OUT_PATH}")
