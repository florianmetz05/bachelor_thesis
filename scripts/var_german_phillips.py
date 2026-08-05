"""
Direct-vs-iterated VAR comparison for the German Phillips-curve pair
(germany_unemployment, germany_cpi) — MSW (2006) Section 2.2. No bootstrap;
just the observed MSFE ratios across the four lag specifications (AIC, BIC,
fixed p=4, fixed p=12), for both target directions.

Run from the project root:
    python scripts/var_german_phillips.py
"""
import os, sys
sys.path.insert(0, os.path.abspath("."))

import pandas as pd
from src.data import make_stationary
from src.pairs import build_pair_panels
from src.evaluation import run_comparison_var_multi

PROCESSED_DIR = "data"
DATA_END      = "2019-12"   # truncate before COVID, consistent with main.py
N_TRAIN       = 120
HORIZONS      = [3, 6, 12, 24]

PAIR_NAMES = ("germany_unemployment", "germany_cpi")
PAIR_KEY   = f"{PAIR_NAMES[0]}__{PAIR_NAMES[1]}"

CRITERIA = {
    "aic": {"lag_criterion": "aic", "fixed_lags": None},
    "bic": {"lag_criterion": "bic", "fixed_lags": None},
    "p4":  {"lag_criterion": "aic", "fixed_lags": 4},
    "p12": {"lag_criterion": "aic", "fixed_lags": 12},
}

# ── Load the two German series ────────────────────────────────────────────────
raw = {}
for name in PAIR_NAMES:
    df = pd.read_csv(os.path.join(PROCESSED_DIR, f"{name}.csv"),
                      parse_dates=["observation_date"], index_col="observation_date")
    raw[name] = df[df.columns[0]].loc[:DATA_END]

g_start = max(s.index.min() for s in raw.values())
g_end   = min(s.index.max() for s in raw.values())
print(f"Common window: {g_start.date()} → {g_end.date()}")

raw_levels = {n: s.loc[g_start:g_end].values for n, s in raw.items()}

# ── Stationarity — ADF per series ─────────────────────────────────────────────
series_dict, integration_order = make_stationary(raw_levels)

# ── Build the aligned bivariate panel ─────────────────────────────────────────
panels = build_pair_panels([PAIR_NAMES], raw, integration_order)
print(f"Panel: {PAIR_KEY}  T={len(panels[PAIR_KEY]['Y'])}  "
      f"orders={panels[PAIR_KEY]['integration_orders']}")

# ── Direct vs. iterated VAR comparison, no bootstrap ─────────────────────────
frames = []
for criterion, kwargs in CRITERIA.items():
    df_c, _ = run_comparison_var_multi(
        panels, horizons=HORIZONS, n_train=N_TRAIN,
        pair_types={PAIR_KEY: "phillips"},
        **kwargs,
    )
    df_c["criterion"] = criterion
    frames.append(df_c)

combined = pd.concat(frames, ignore_index=True)
print("\n" + combined.to_string(index=False))

os.makedirs("results/tables", exist_ok=True)
out_path = "results/tables/var_german_phillips.csv"
combined.to_csv(out_path, index=False)
print(f"\nSaved → {out_path}")
