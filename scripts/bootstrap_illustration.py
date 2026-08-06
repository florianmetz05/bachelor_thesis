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

from collections import defaultdict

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
VAR_TYPE      = sys.argv[1] if len(sys.argv) > 1 else "bond_yield"
MAX_LAG       = 12
LAG_CRITERION = "aic"
FIXED_LAGS    = None
SEED          = 42
SHOW_COUNTRIES = [f"germany_{VAR_TYPE}", f"france_{VAR_TYPE}"]

OUT_PATH = f"results/plots/bootstrap_illustration_{VAR_TYPE}.png"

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
# The [p_i:] slice is the alignment fix now applied in src/evaluation.py:
# _simulate_ar writes shock row k at array index k + p_i, so without the slice
# the same common shock lands at a different calendar position in every country.
# sim_*_unfixed keeps the old behaviour so the fix can be verified below.
sim_factor, sim_naive, sim_factor_unfixed = {}, {}, {}
stripped_factor, stripped_naive = {}, {}
for i, name in enumerate(names):
    y_i = np.asarray(series_dict[name], dtype=float)
    raw_f = _simulate_ar(y_i[:all_p[i]], all_coef[i], all_intercept[i], E_factor[:, i])
    raw_n = _simulate_ar(y_i[:all_p[i]], all_coef[i], all_intercept[i], E_naive[:, i])
    sim_factor[name]         = raw_f[all_p[i]:]     # fixed: aligned on shock index
    sim_naive[name]          = raw_n[all_p[i]:]
    sim_factor_unfixed[name] = raw_f                # pre-fix, for the check below

    # Take the FINISHED pseudo-series and strip out the shocks that were added
    # to build it. Since y*_t = alpha + sum(phi_i y*_{t-i}) + eps*_t, subtracting
    # eps*_t leaves alpha + sum(phi_i y*_{t-i}) — the one-step-ahead conditional
    # mean evaluated along the realised path. Unlike a shock-free re-simulation,
    # this re-conditions on the actual simulated history at every t, so it keeps
    # tracking the series instead of decaying to the unconditional mean. It is
    # what the data would look like if the null AR were not merely unbiased but
    # exactly right every single period; the vertical gap to the coloured line
    # is precisely that period's shock.
    stripped_factor[name] = sim_factor[name] - E_factor[:, i]
    stripped_naive[name]  = sim_naive[name]  - E_naive[:, i]

# Real data on the same calendar window: the residual matrix is end-trimmed to
# min_len, so the matching real observations are the last min_len of each series.
real_aligned = {n: np.asarray(series_dict[n], dtype=float)[-min_len:] for n in names}


# ── Cross-country correlation: the thing the factor model is there to keep ───
def _mean_abs_offdiag_corr(M: np.ndarray) -> float:
    C = np.corrcoef(M, rowvar=False)
    iu = np.triu_indices_from(C, k=1)
    return float(np.mean(np.abs(C[iu])))


def _stack(d: dict) -> np.ndarray:
    m = min(len(v) for v in d.values())
    return np.column_stack([v[:m] for v in d.values()])


print("\nmean |cross-country correlation| of the one-step SHOCKS")
print(f"  real residuals E      : {_mean_abs_offdiag_corr(E):.3f}")
print(f"  factor bootstrap      : {_mean_abs_offdiag_corr(E_factor):.3f}   (preserved)")
print(f"  naive reshuffle       : {_mean_abs_offdiag_corr(E_naive):.3f}   (destroyed)")

# The shocks were never the problem — the misalignment only showed up once they
# were fed through the AR recursion, which is what the evaluation actually sees.
print("\nmean |cross-country correlation| of the SIMULATED SERIES")
print(f"  real data                     : {_mean_abs_offdiag_corr(_stack(real_aligned)):.3f}   <- target")
print(f"  factor bootstrap, before fix  : {_mean_abs_offdiag_corr(_stack(sim_factor_unfixed)):.3f}   (co-movement lost)")
print(f"  factor bootstrap, after fix   : {_mean_abs_offdiag_corr(_stack(sim_factor)):.3f}   (restored)")
print(f"  naive reshuffle               : {_mean_abs_offdiag_corr(_stack(sim_naive)):.3f}   (no factor model)")

lens = {len(v) for v in sim_factor.values()}
print(f"\nlag orders p_i across the group : {sorted(all_p)}")
print(f"simulated series lengths        : {lens}  (equal after the fix)")

# ── Pick the two example countries ───────────────────────────────────────────
# They MUST share an integration order: an I(0) series is a log level (~24) while
# an I(1) series is a log difference (~0.005), so plotting one of each on shared
# axes compares incomparable units. Within the largest same-d block, prefer the
# requested countries, otherwise take the two with the most real data.
by_d = defaultdict(list)
for n in names:
    by_d[integration_order[n]].append(n)
block = max(by_d.values(), key=len)
preferred = [c for c in SHOW_COUNTRIES if c in block]
show = (preferred + [n for n in block if n not in preferred])[:2]
print(f"\nplotting {show[0]} and {show[1]}  (both I({integration_order[show[0]]}); "
      f"largest same-order block has {len(block)} of {N} countries)")

# How much of the finished pseudo-series is predictable, vs pure shock?
print("\nvariance decomposition of the finished pseudo-series")
for name in show:
    i    = names.index(name)
    tot  = sim_factor[name].var()
    pred = stripped_factor[name].var()
    print(f"  {name:24s} var(y*) = {tot:.5f}   var(y* - eps*) = {pred:.5f}"
          f"   -> {pred/tot:5.1%} predictable, {1-pred/tot:5.1%} shock")

# Both countries share each panel, so that co-movement (the thing the factor
# model exists to preserve) is actually visible.
#
# One colour FAMILY per country (first = reds, second = blues), with the light
# shade for the pseudo-series and the dark shade for the same series with its
# shocks stripped out. Deliberately NOT the blue/orange pairing used elsewhere
# for direct vs iterated: everything here is the iterated model, and reusing
# that palette would suggest a comparison that is not being made.
FAM = [("#EF8A80", "#8B0000"),    # light red / dark red
       ("#7FB3D5", "#0B3C5D")]    # light blue / dark blue
COL_SIM   = {show[0]: FAM[0][0], show[1]: FAM[1][0]}
COL_STRIP = {show[0]: FAM[0][1], show[1]: FAM[1][1]}
WINDOW = 120   # months plotted; the full 250 is too dense to read co-movement

fig, axes = plt.subplots(2, 1, figsize=(11, 6.5), sharex=True, sharey=True)

panels = [
    (axes[0], sim_factor, stripped_factor,
     f"factor bootstrap — shared factor reshuffle, co-movement preserved "
     f"(mean |corr| = {_mean_abs_offdiag_corr(_stack(sim_factor)):.2f})"),
    (axes[1], sim_naive, stripped_naive,
     f"naive reshuffle — no factor model, shocks independent per country "
     f"(mean |corr| = {_mean_abs_offdiag_corr(_stack(sim_naive)):.2f})"),
]

for ax, sim, stripped, title in panels:
    ax.axhline(0, color="#c8c8c8", lw=0.8, zorder=1)
    # Real observed data behind, dotted black — the pseudo-series are meant to be
    # plausible alternative realisations of this, not reproductions of it.
    for name in show:
        y_real = real_aligned[name][:WINDOW]
        ax.plot(np.arange(len(y_real)), y_real, color="#2b2b2b", lw=0.5,
                ls=":", alpha=1.0, zorder=2,
                label="real data" if name == show[0] else None)
    for name in show:
        short = name.replace(f"_{VAR_TYPE}", "").capitalize()
        y = sim[name][:WINDOW]
        ax.plot(np.arange(len(y)), y, color=COL_SIM[name], lw=0.7, zorder=3,
                label=short)
        # The same pseudo-series with its own shocks subtracted back out.
        y_str = stripped[name][:WINDOW]
        ax.plot(np.arange(len(y_str)), y_str, color=COL_STRIP[name], lw=0.8,
                alpha=0.7, zorder=4,
                label=f"{short}, shocks stripped ($y^*_t-\\varepsilon^*_t$)")
    ax.set_title(title, loc="left", fontsize=10.5)
    ax.set_ylabel("stationary transform")
    ax.spines[["top", "right"]].set_visible(False)

axes[0].legend(frameon=False, fontsize=8.5, loc="upper right", ncol=3)
axes[-1].set_xlabel("months since start of the common window")
fig.suptitle(
    f"One bootstrap replication under $H_0$ — {VAR_TYPE.replace('_', ' ')} group "
    f"({N} countries, {n_factors} factors, real data mean |corr| = "
    f"{_mean_abs_offdiag_corr(_stack(real_aligned)):.2f})",
    fontsize=12, y=0.99,
)
fig.tight_layout()

os.makedirs(os.path.dirname(OUT_PATH), exist_ok=True)
fig.savefig(OUT_PATH, dpi=200, bbox_inches="tight")
print(f"\nsaved → {OUT_PATH}")
