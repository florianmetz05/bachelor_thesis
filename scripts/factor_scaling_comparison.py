"""
Before/after comparison: covariance-PCA vs correlation-PCA in the factor bootstrap.

The factor model E = F Λ' + U is the engine of the bootstrap's cross-country
dependence. Because U is defined residually, BOTH schemes reproduce E exactly —
the total variance of the pseudo-residuals is identical either way. What changes
is the SPLIT between the common component F Λ' and the idiosyncratic part U, and
that split is what the bootstrap actually exploits: F is resampled with ONE
shared time index (preserving co-movement) while U is resampled independently
per country (destroying it).

So the quantity that matters in practice is the contemporaneous cross-country
correlation the bootstrap implies. Under the Step-3 scheme,

    Var(e*_i)      = Λ_i' Cov(F) Λ_i + Var(u_i)
    Cov(e*_i,e*_j) = Λ_i' Cov(F) Λ_j        (i ≠ j, idiosyncratic independent)

which is compared here against the correlation actually present in E.

Run from the project root:
    python scripts/factor_scaling_comparison.py
"""
import os
import sys

sys.path.insert(0, os.path.abspath("."))

import joblib
import numpy as np
from sklearn.decomposition import PCA

from src.models import IteratedForecaster, build_lagged_matrix

N_FACTORS      = 4
MAX_LAG_SEARCH = 12
LAG_CRITERION  = "aic"


# ─────────────────────────────────────────────────────────────────────────────
# The two decompositions
# ─────────────────────────────────────────────────────────────────────────────
def fit_covariance(E, n_factors):
    """OLD: PCA on centred-but-not-standardised E (covariance matrix)."""
    n_factors = max(1, min(n_factors, E.shape[0], E.shape[1]))
    pca = PCA(n_components=n_factors)
    F = pca.fit_transform(E)
    Lambda = pca.components_.T
    return F, Lambda, E - F @ Lambda.T


def fit_correlation(E, n_factors):
    """NEW: PCA on standardised E (correlation matrix), Λ rescaled to original units."""
    n_factors = max(1, min(n_factors, E.shape[0], E.shape[1]))
    sigma = E.std(axis=0, ddof=1)
    sigma = np.where(sigma > 0, sigma, 1.0)
    pca = PCA(n_components=n_factors)
    F = pca.fit_transform(E / sigma)
    Lambda = pca.components_.T * sigma[:, None]
    return F, Lambda, E - F @ Lambda.T


# ─────────────────────────────────────────────────────────────────────────────
# Diagnostics
# ─────────────────────────────────────────────────────────────────────────────
def implied_correlation(F, Lambda):
    """Contemporaneous cross-country correlation the bootstrap actually generates."""
    cov_F   = np.cov(F, rowvar=False, ddof=1)
    cov_F   = np.atleast_2d(cov_F)
    common  = Lambda @ cov_F @ Lambda.T          # N × N common covariance
    return common


def summarise(name, E, F, Lambda, U):
    N = E.shape[1]
    total_var = E.var(axis=0, ddof=1).sum()
    common_var = (F @ Lambda.T).var(axis=0, ddof=1).sum()
    var_expl = common_var / total_var

    # Per-country communality: share of that country's residual variance that is common.
    country_var   = E.var(axis=0, ddof=1)
    country_common = (F @ Lambda.T).var(axis=0, ddof=1)
    communality   = country_common / country_var

    # Concentration: what share of the TOTAL common variance sits in one country?
    top_share = country_common.max() / country_common.sum()

    # Implied vs actual cross-country correlation (off-diagonal only).
    common_cov = implied_correlation(F, Lambda)
    idio_var   = U.var(axis=0, ddof=1)
    implied_cov = common_cov.copy()
    np.fill_diagonal(implied_cov, np.diag(common_cov) + idio_var)
    d = np.sqrt(np.diag(implied_cov))
    implied_corr = implied_cov / np.outer(d, d)

    actual_corr = np.corrcoef(E, rowvar=False)
    off = ~np.eye(N, dtype=bool)
    corr_mae  = np.abs(implied_corr[off] - actual_corr[off]).mean()
    corr_mean_implied = implied_corr[off].mean()
    corr_mean_actual  = actual_corr[off].mean()

    # Reconstruction check
    recon_err = np.abs(E - (F @ Lambda.T + U)).max()

    return {
        "var_expl":          var_expl,
        "top_share":         top_share,
        "communality_min":   communality.min(),
        "communality_max":   communality.max(),
        "communality_range": communality.max() - communality.min(),
        "corr_mae":          corr_mae,
        "corr_implied":      corr_mean_implied,
        "corr_actual":       corr_mean_actual,
        "recon_err":         recon_err,
    }


# ─────────────────────────────────────────────────────────────────────────────
# Build the residual matrix E exactly as bootstrap_factor_msfe does (Step 1)
# ─────────────────────────────────────────────────────────────────────────────
def build_E(group_series, group_orders):
    residuals_list = []
    for name, y in group_series.items():
        y = np.asarray(y, dtype=float)
        nm = IteratedForecaster(
            horizon=1,
            integration_order=group_orders[name],
            max_lag_search=MAX_LAG_SEARCH,
            lag_criterion=LAG_CRITERION,
            fixed_lags=None,
        )
        nm.fit(y)
        p = nm.fitted_lags_
        X_full, y_out_full = build_lagged_matrix(y, p)
        residuals_list.append(y_out_full - nm.model_.predict(X_full))

    min_len = min(len(r) for r in residuals_list)
    return np.column_stack([r[-min_len:] for r in residuals_list])


def main():
    series_dict       = joblib.load("results/cache/series_dict.joblib")
    integration_order = joblib.load("results/cache/integration_order.joblib")

    groups = {}
    for full_name in series_dict:
        var_type = full_name.split("_", 1)[1]
        groups.setdefault(var_type, []).append(full_name)

    rows = []
    print(f"\n{'=' * 100}")
    print("FACTOR DECOMPOSITION: covariance-PCA (old) vs correlation-PCA (new)")
    print(f"{'=' * 100}\n")

    for var_type in sorted(groups):
        names        = groups[var_type]
        group_series = {n: series_dict[n] for n in names}
        group_orders = {n: integration_order[n] for n in names}

        E = build_E(group_series, group_orders)
        n_factors = min(N_FACTORS, len(names) - 1)

        old = summarise(var_type, E, *fit_covariance(E, n_factors))
        new = summarise(var_type, E, *fit_correlation(E, n_factors))

        # How unequal are the residual scales in this group? This predicts the impact.
        sds = E.std(axis=0, ddof=1)
        scale_ratio = sds.max() / sds.min()

        rows.append((var_type, E.shape, scale_ratio, old, new))

        print(f"── {var_type}  (T={E.shape[0]}, N={E.shape[1]}, "
              f"max/min residual sd = {scale_ratio:6.1f}×)")
        print(f"{'':22s} {'covariance':>14s} {'correlation':>14s} {'Δ':>12s}")
        for key, label, fmt in [
            ("var_expl",          "var. explained",       "{:>13.1%}"),
            ("top_share",         "top-country share",    "{:>13.1%}"),
            ("communality_range", "communality spread",   "{:>13.1%}"),
            ("corr_implied",      "implied mean corr",    "{:>13.3f}"),
            ("corr_actual",       "actual mean corr",     "{:>13.3f}"),
            ("corr_mae",          "corr. MAE vs actual",  "{:>13.3f}"),
        ]:
            o, n = old[key], new[key]
            delta = n - o
            ds = f"{delta:+.3f}" if abs(delta) < 1 or "corr" in key else f"{delta:+.1%}"
            if key in ("var_expl", "top_share", "communality_range"):
                ds = f"{delta:+.1%}"
            print(f"  {label:20s} {fmt.format(o)} {fmt.format(n)} {ds:>12s}")
        print(f"  {'reconstruction err':20s} {old['recon_err']:13.2e} "
              f"{new['recon_err']:13.2e}")
        print()

    # ── Overall ──────────────────────────────────────────────────────────────
    print(f"{'=' * 100}")
    print("SUMMARY — where the change bites hardest")
    print(f"{'=' * 100}\n")

    ranked = sorted(rows, key=lambda r: -abs(r[4]["corr_mae"] - r[3]["corr_mae"]))
    print(f"{'group':22s} {'scale ratio':>12s} {'MAE old':>10s} {'MAE new':>10s} {'improvement':>13s}")
    for var_type, shape, scale_ratio, old, new in ranked:
        impr = old["corr_mae"] - new["corr_mae"]
        print(f"{var_type:22s} {scale_ratio:11.1f}× {old['corr_mae']:10.3f} "
              f"{new['corr_mae']:10.3f} {impr:+12.3f}")

    mean_old = np.mean([r[3]["corr_mae"] for r in rows])
    mean_new = np.mean([r[4]["corr_mae"] for r in rows])
    print(f"\n{'mean':22s} {'':12s} {mean_old:10.3f} {mean_new:10.3f} "
          f"{mean_old - mean_new:+12.3f}")

    max_recon = max(max(r[3]["recon_err"], r[4]["recon_err"]) for r in rows)
    print(f"\nMax reconstruction error across all groups and both schemes: {max_recon:.2e}")
    print("(E = F Λ' + U holds exactly in both — total pseudo-residual variance is unchanged.)\n")


if __name__ == "__main__":
    main()
