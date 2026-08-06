import os
import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from tqdm import tqdm
from sklearn.decomposition import PCA

from src.models import (
    build_lagged_matrix, build_lagged_matrix_multi,
    DirectForecaster, IteratedForecaster,
    DirectVARForecaster, IteratedVARForecaster,
)


def run_comparison(
    y: np.ndarray,
    horizons: list[int] = [1, 3, 6, 12],
    n_train: int = 120,
    series_name: str = "series",
    integration_order: int = 1,
    lag_criterion: str = "aic",
    fixed_lags: int | None = None,
    save_dir: str | None = None,
) -> tuple:
    # Run the direct vs. iterated comparison for one series across all horizons.
    # integration_order from make_stationary controls the target construction.
    # lag_criterion: "aic" or "bic" — ignored when fixed_lags is set.
    # fixed_lags: if set, bypasses lag selection and uses a fixed p (e.g. 4 or 12).
    # Returns the summary DataFrame and the raw forecast DataFrames for reuse in plots.
    y = np.asarray(y, dtype=float)
    records = []
    raw_forecasts = {}

    for h in horizons:
        direct   = DirectForecaster(horizon=h, integration_order=integration_order, lag_criterion=lag_criterion, fixed_lags=fixed_lags)
        iterated = IteratedForecaster(horizon=h, integration_order=integration_order, lag_criterion=lag_criterion, fixed_lags=fixed_lags)

        df_direct   = direct.rolling_forecast(y, n_train=n_train)
        df_iterated = iterated.rolling_forecast(y, n_train=n_train)

        msfe_direct   = float(np.mean(df_direct["error"] ** 2))
        msfe_iterated = float(np.mean(df_iterated["error"] ** 2))

        raw_forecasts[h] = (df_direct, df_iterated)

        records.append({
            "series":        series_name,
            "horizon":       h,
            "msfe_direct":   round(msfe_direct, 6),
            "msfe_iterated": round(msfe_iterated, 6),
            # ratio < 1 means direct wins, > 1 means iterated wins
            "msfe_ratio":    round(msfe_direct / msfe_iterated, 4) if msfe_iterated > 0 else np.nan,
            "n_forecasts":   len(df_direct),
        })

    results = pd.DataFrame(records)

    return results, raw_forecasts


def run_comparison_multi(
    series_dict: dict[str, np.ndarray],
    horizons: list[int] = [1, 3, 6, 12],
    n_train: int = 120,
    integration_orders: dict[str, int] | None = None,
    lag_criterion: str = "aic",
    fixed_lags: int | None = None,
    save_path: str | None = None,
) -> tuple:
    # Run run_comparison() for every series in parallel and stack into one DataFrame.
    # integration_orders maps series name to order — if None, defaults to 1 for all series.
    # fixed_lags: if set, all series use a fixed lag order (p=4 or p=12 benchmarks).
    # save_path: full path to the output csv (e.g. results/tables/msfe_all_series_aic.csv).
    # Callers distinguish lag-criterion runs via the filename, not a subfolder.
    if integration_orders is None:
        integration_orders = {name: 1 for name in series_dict}

    results = Parallel(n_jobs=-1)(
        delayed(run_comparison)(y, horizons, n_train, name, integration_orders[name], lag_criterion, fixed_lags, None)
        for name, y in series_dict.items()
    )

    all_results, all_raw = [], {}
    for (df, raw), name in zip(results, series_dict.keys()):
        all_results.append(df)
        all_raw[name] = raw

    combined = pd.concat(all_results, ignore_index=True)

    if save_path is not None:
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        combined.to_csv(save_path, index=False)

    return combined, all_raw


# ─────────────────────────────────────────────────────────────────────────────
# Bivariate VAR comparison — MSW (2006) Section 5
# ─────────────────────────────────────────────────────────────────────────────
# The bivariate counterpart of run_comparison / run_comparison_multi above.
# MSW compute one forecast per series in each pair (4000 forecasts from 2000
# pairs), so each pair is evaluated twice — once with each column as the target.
# See src/pairs.py for how pairs are selected and aligned.


def run_comparison_var(
    Y: np.ndarray,
    integration_orders: tuple[int, int],
    horizons: list[int] = [1, 3, 6, 12],
    n_train: int = 120,
    pair_name: str = "pair",
    names: tuple[str, str] = ("i", "j"),
    lag_criterion: str = "aic",
    fixed_lags: int | None = None,
    max_lag_search: int = 12,
    pair_type: str = "random",
) -> tuple:
    # Direct vs. iterated comparison for ONE pair, both target columns, all horizons.
    # Y is the aligned T x 2 panel from pairs.build_pair_panels.
    # integration_orders is (d_i, d_j) — the target column's own order is used,
    # since the level anchor and h-step target are defined on the target series.
    Y = np.asarray(Y, dtype=float)
    records = []
    raw_forecasts = {}

    for target_index in (0, 1):
        d_target = integration_orders[target_index]

        for h in horizons:
            common = dict(horizon=h, target_index=target_index, integration_order=d_target,
                          max_lag_search=max_lag_search, lag_criterion=lag_criterion,
                          fixed_lags=fixed_lags)
            direct   = DirectVARForecaster(**common)
            iterated = IteratedVARForecaster(**common)

            df_direct   = direct.rolling_forecast(Y, n_train=n_train)
            df_iterated = iterated.rolling_forecast(Y, n_train=n_train)

            msfe_direct   = float(np.mean(df_direct["error"] ** 2))
            msfe_iterated = float(np.mean(df_iterated["error"] ** 2))

            raw_forecasts[(target_index, h)] = (df_direct, df_iterated)

            records.append({
                "pair":          pair_name,
                "pair_type":     pair_type,
                "target":        names[target_index],
                "other":         names[1 - target_index],
                "target_index":  target_index,
                "horizon":       h,
                "msfe_direct":   round(msfe_direct, 6),
                "msfe_iterated": round(msfe_iterated, 6),
                # ratio < 1 means direct wins, > 1 means iterated wins
                "msfe_ratio":    round(msfe_direct / msfe_iterated, 4) if msfe_iterated > 0 else np.nan,
                "n_forecasts":   len(df_direct),
            })

    return pd.DataFrame(records), raw_forecasts


def run_comparison_var_multi(
    panels: dict[str, dict],
    horizons: list[int] = [1, 3, 6, 12],
    n_train: int = 120,
    lag_criterion: str = "aic",
    fixed_lags: int | None = None,
    max_lag_search: int = 12,
    pair_types: dict[str, str] | None = None,
    save_dir: str | None = None,
) -> tuple:
    # Run run_comparison_var() for every pair in parallel and stack the results.
    # panels comes from pairs.build_pair_panels; pair_types maps pair name to
    # "phillips" or "random" so the two groups can be compared downstream.
    if pair_types is None:
        pair_types = {name: "random" for name in panels}

    results = Parallel(n_jobs=-1)(
        delayed(run_comparison_var)(
            panel["Y"], panel["integration_orders"], horizons, n_train,
            pair_name, panel["names"], lag_criterion, fixed_lags, max_lag_search,
            pair_types.get(pair_name, "random"),
        )
        for pair_name, panel in panels.items()
    )

    all_results, all_raw = [], {}
    for (df, raw), pair_name in zip(results, panels.keys()):
        all_results.append(df)
        all_raw[pair_name] = raw

    combined = pd.concat(all_results, ignore_index=True)

    if save_dir is not None:
        os.makedirs(save_dir, exist_ok=True)
        combined.to_csv(os.path.join(save_dir, "msfe_all_pairs.csv"), index=False)

    return combined, all_raw


def _simulate_ar(
    y_seed: np.ndarray,
    coef: np.ndarray,
    intercept: float,
    boot_residuals: np.ndarray,
) -> np.ndarray:
    # Simulate one AR(p) pseudo-series by feeding shuffled residuals through the
    # AR dynamics. y_seed (the first p real observations) initialises the recursion.
    p = len(coef)
    T = p + len(boot_residuals)
    y_star = np.empty(T)
    y_star[:p] = y_seed

    for t in range(p, T):
        # y_star[t-p:t][::-1] = [y_{t-1}, ..., y_{t-p}] — most-recent-first,
        # matching the column order that build_lagged_matrix produces.
        y_star[t] = intercept + np.dot(coef, y_star[t - p : t][::-1]) + boot_residuals[t - p]

    return y_star


# ─────────────────────────────────────────────────────────────────────────────
# Factor model bootstrap — MSW (2006) Section 2.4
# ─────────────────────────────────────────────────────────────────────────────
# The per-series bootstrap above treats each country independently, ignoring
# that unemployment rates move together (common business-cycle factor).
# MSW's factor bootstrap preserves cross-series co-movement by decomposing
# one-step residuals into a common factor part and an idiosyncratic part:
#
#   e_it = λ_i · F_t + u_it       (static factor model, K factors)
#
# In each replication, the T factor observations F_t are reshuffled with one
# shared index — so the same reshuffle is applied to every series — while the
# idiosyncratic residuals u_it are reshuffled independently per series.
# This keeps the cross-country correlation structure intact under H0.
#
# The test statistic is the cross-series median MSFE ratio at each horizon,
# matching MSW's focus on summary statistics rather than individual countries.


def _fit_factor_model(
    E: np.ndarray,
    n_factors: int = 3,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    # Decompose the T×N residual matrix into factors and idiosyncratic parts.
    # PCA on E gives K factors F (T×K) and loadings Λ (N×K).
    # Idiosyncratic residuals U = E − F @ Λ.T capture series-specific noise.
    # Callers pass n_factors (main.py uses min(4, group_size - 1)); it is clamped
    # here to what PCA can actually extract, since n_components > min(T, N) raises.
    n_factors = max(1, min(n_factors, E.shape[0], E.shape[1]))
    pca = PCA(n_components=n_factors)
    F = pca.fit_transform(E)           # T × K  (factor scores, already scaled)
    Lambda = pca.components_.T         # N × K  (loadings)
    U = E - F @ Lambda.T               # T × N  (idiosyncratic residuals)
    return F, Lambda, U


def _one_bootstrap_factor(
    b: int,
    names: list,
    all_y: list,
    all_p: list,
    all_coef: list,
    all_intercept: list,
    all_integration_orders: list,
    F: np.ndarray,
    Lambda: np.ndarray,
    U: np.ndarray,
    horizons: list,
    n_train: int,
    max_lag_search: int,
    seed: int,
    lag_criterion: str = "aic",
    fixed_lags: int | None = None,
) -> dict:
    # One joint replication of the factor bootstrap.
    #
    # Step A: Reshuffle factors — one shared index for all series so that the
    #   co-movement pattern (e.g. all countries spike simultaneously) is preserved.
    # Step B: Reshuffle idiosyncratic residuals independently per series.
    # Step C: Reconstruct bootstrap residuals E_boot = F_boot @ Λ.T + U_boot.
    # Step D: Simulate each series y*_i under its null AR(p*_i) using e_boot_i.
    # Step E: Run the full rolling evaluation on y*_i and collect MSFE ratios.
    #
    # Returns {h: [ratio_s0, ratio_s1, ..., ratio_sN-1]} — one ratio per series.
    rng = np.random.default_rng(seed + b)
    T_f, K = F.shape
    N = len(names)

    # Step A: shared factor reshuffle
    f_idx = rng.integers(0, T_f, size=T_f)
    F_boot = F[f_idx]                          # T × K, same permutation for all

    # Step B & C: idiosyncratic + reconstruct
    T_u = U.shape[0]
    U_boot = np.column_stack([
        U[rng.integers(0, T_u, size=T_u), i] for i in range(N)
    ])                                          # T × N, independent per series
    E_boot = F_boot @ Lambda.T + U_boot        # T × N

    # Step D & E: simulate each series and evaluate
    ratios_per_h = {h: [] for h in horizons}

    for i, name in enumerate(names):
        y_i             = all_y[i]
        p_i             = all_p[i]
        coef_i          = all_coef[i]
        intercept_i     = all_intercept[i]
        int_order_i     = all_integration_orders[i]
        e_boot_i        = E_boot[:, i]         # T one-step bootstrap residuals

        # Drop the p_i seed observations. _simulate_ar writes bootstrap residual
        # row k at array index k + p_i, and p_i is fitted per series, so without
        # this slice the same common shock row lands at a DIFFERENT calendar
        # position in each country (up to 11 months apart when p ranges 1..12).
        # That smears the contemporaneous cross-section the shared factor
        # reshuffle just built, destroying the co-movement the factor bootstrap
        # exists to preserve. After the slice, position k is driven by shock row
        # k in every series. Side benefits: all series now have equal length
        # (min_len), so no country contributes more rolling origins than another,
        # and the evaluated series contains no real observations at all.
        y_star = _simulate_ar(y_i[:p_i], coef_i, intercept_i, e_boot_i)[p_i:]

        for h in horizons:
            df_d = DirectForecaster(horizon=h, integration_order=int_order_i, max_lag_search=max_lag_search, lag_criterion=lag_criterion, fixed_lags=fixed_lags).rolling_forecast(y_star, n_train)
            df_i = IteratedForecaster(horizon=h, integration_order=int_order_i, max_lag_search=max_lag_search, lag_criterion=lag_criterion, fixed_lags=fixed_lags).rolling_forecast(y_star, n_train)

            msfe_d = float(np.mean(df_d["error"] ** 2))
            msfe_i_val = float(np.mean(df_i["error"] ** 2))
            ratio = msfe_d / msfe_i_val if msfe_i_val > 0 else np.nan
            ratios_per_h[h].append(ratio)

    return ratios_per_h


def bootstrap_factor_msfe(
    series_dict: dict,
    observed_combined: pd.DataFrame,
    horizons: list = [1, 3, 6, 12],
    n_train: int = 120,
    n_boot: int = 100,
    n_factors: int = 4,
    max_lag_search: int = 12,
    integration_orders: dict | None = None,
    lag_criterion: str = "aic",
    fixed_lags: int | None = None,
    seed: int = 42,
) -> pd.DataFrame:
    # Factor model bootstrap for the cross-series median MSFE ratio (MSW Sec 2.4).
    #
    # Steps:
    #   1. Fit a null AR(p*_i) on each series i by AIC — one model per country.
    #   2. Collect one-step residuals into a T×N matrix E and fit the factor model.
    #   3. Run n_boot joint replications (parallel): shared factor reshuffle +
    #      independent idiosyncratic reshuffle → simulate all series → rolling eval.
    #   4. For each horizon, compare the bootstrap distribution of the cross-series
    #      median ratio to the observed median ratio to get a p-value.
    #      p-value = fraction of bootstrap medians < observed median (MSW definition).
    #
    # Returns a DataFrame with one row per horizon:
    #   horizon, mean_ratio_obs, p_value_factor, boot_mean, boot_p05, boot_p95
    names = list(series_dict.keys())
    N = len(names)

    if integration_orders is None:
        integration_orders = {name: 1 for name in names}

    # Step 1: fit null ARs on all series
    null_models, residuals_list = [], []
    for name in names:
        y = np.asarray(series_dict[name], dtype=float)
        nm = IteratedForecaster(horizon=1, integration_order=integration_orders[name], max_lag_search=max_lag_search, lag_criterion=lag_criterion, fixed_lags=fixed_lags)
        nm.fit(y)
        p = nm.fitted_lags_
        X_full, y_out_full = build_lagged_matrix(y, p)
        resid = y_out_full - nm.model_.predict(X_full)
        null_models.append(nm)
        residuals_list.append(resid)

    # Step 2: align residual lengths (trim to shortest) and build T×N matrix
    min_len = min(len(r) for r in residuals_list)
    E = np.column_stack([r[-min_len:] for r in residuals_list])  # T × N

    F, Lambda, U = _fit_factor_model(E, n_factors=n_factors)

    # Unpack null model attributes for pickling (joblib/loky can't send bound methods)
    all_y                  = [np.asarray(series_dict[n], dtype=float) for n in names]
    all_p                  = [nm.fitted_lags_ for nm in null_models]
    all_coef               = [nm.coef_        for nm in null_models]
    all_intercept          = [nm.intercept_   for nm in null_models]
    all_integration_orders = [integration_orders[n] for n in names]

    # Step 3: parallel joint replications
    raw = Parallel(n_jobs=-1, backend="loky")(
        delayed(_one_bootstrap_factor)(
            b, names, all_y, all_p, all_coef, all_intercept,
            all_integration_orders, F, Lambda, U, horizons, n_train, max_lag_search, seed,
            lag_criterion=lag_criterion, fixed_lags=fixed_lags,
        )
        for b in tqdm(range(n_boot), desc="factor bootstrap", unit="rep")
    )

    # Step 4: p-values on cross-series mean ratio
    # observed mean ratio per horizon from the combined results table
    records = []
    for h in horizons:
        obs_ratios = observed_combined.loc[
            observed_combined["horizon"] == h, "msfe_ratio"
        ].dropna().values
        obs_median = float(np.median(obs_ratios)) if len(obs_ratios) > 0 else np.nan

        # bootstrap distribution of cross-series median ratio (MSW Section 2.4)
        boot_medians = np.array([
            float(np.nanmedian(rep[h])) for rep in raw
        ])
        valid = boot_medians[~np.isnan(boot_medians)]

        p_val = float(np.mean(valid < obs_median)) if (len(valid) > 0 and not np.isnan(obs_median)) else np.nan

        records.append({
            "horizon":           h,
            "median_ratio_obs":  round(obs_median, 4) if not np.isnan(obs_median) else np.nan,
            "p_value_factor":    round(p_val, 4),
            "boot_median":       round(float(np.nanmedian(boot_medians)), 4),
            "boot_p05":          round(float(np.nanpercentile(boot_medians,  5)), 4),
            "boot_p95":          round(float(np.nanpercentile(boot_medians, 95)), 4),
        })

    return pd.DataFrame(records)


# ─────────────────────────────────────────────────────────────────────────────
# Factor bootstrap for the bivariate VAR comparison
# ─────────────────────────────────────────────────────────────────────────────
# Same four-step skeleton as bootstrap_factor_msfe above, with three changes:
#
#   1. The null model per unit is a bivariate VAR(p*) rather than a univariate
#      AR(p*), so each pair contributes TWO residual columns to E instead of one.
#   2. The idiosyncratic reshuffle draws ONE shared time index PER PAIR and
#      applies it to both of that pair's columns. The two equations of a VAR have
#      contemporaneously correlated residuals — for a Phillips-curve pair that
#      correlation IS the relationship being tested — so reshuffling the two
#      columns independently would simulate a null world in which the pair's own
#      shocks are unrelated. The shared cross-pair factor reshuffle (step A) is
#      unchanged: it still captures EU-wide co-movement across pairs.
#   3. The DGP is a vector recursion (_simulate_var) driven by the fitted Phi
#      matrices, rather than the scalar AR recursion in _simulate_ar.
#
# Note MSW themselves only describe this bootstrap for the univariate case
# (their Section 2.4); applying it to the bivariate results extends their design.


def _simulate_var(
    Y_seed: np.ndarray,
    Phi: list[np.ndarray],
    intercept: np.ndarray,
    boot_residuals: np.ndarray,
) -> np.ndarray:
    # Simulate one bivariate VAR(p) pseudo-panel by feeding reshuffled residual
    # VECTORS through the VAR dynamics. Y_seed (first p real rows) initialises it.
    # boot_residuals is (T-p) x N; returns a T x N panel.
    p = len(Phi)
    N = Y_seed.shape[1]
    T = p + len(boot_residuals)

    Y_star = np.empty((T, N))
    Y_star[:p, :] = Y_seed

    for t in range(p, T):
        # Y_star[t-p:t][::-1] = [Y_{t-1}, ..., Y_{t-p}] — most-recent-first, the
        # same ordering build_lagged_matrix_multi produces.
        window = Y_star[t - p : t][::-1]
        nxt = intercept.copy()
        for Phi_i, Y_lag in zip(Phi, window):
            nxt = nxt + Phi_i @ Y_lag
        Y_star[t, :] = nxt + boot_residuals[t - p]

    return Y_star


def _one_bootstrap_factor_var(
    b: int,
    pair_names: list,
    all_Y: list,
    all_p: list,
    all_Phi: list,
    all_intercept: list,
    all_integration_orders: list,
    F: np.ndarray,
    Lambda: np.ndarray,
    U: np.ndarray,
    horizons: list,
    n_train: int,
    max_lag_search: int,
    seed: int,
    lag_criterion: str = "aic",
    fixed_lags: int | None = None,
) -> dict:
    # One joint replication. Columns of E/U are ordered pair-major: pair k owns
    # columns 2k and 2k+1, which is what lets step B reshuffle them together.
    #
    # Returns {h: [ratio, ...]} with one ratio per (pair, target column).
    rng = np.random.default_rng(seed + b)
    T_f, K = F.shape
    n_pairs = len(pair_names)

    # Step A: shared factor reshuffle — one permutation for every pair
    f_idx  = rng.integers(0, T_f, size=T_f)
    F_boot = F[f_idx]

    # Step B: idiosyncratic reshuffle — one shared index PER PAIR, applied to
    # both of that pair's columns so within-pair residual correlation survives.
    T_u = U.shape[0]
    U_boot = np.empty_like(U)
    for k in range(n_pairs):
        u_idx = rng.integers(0, T_u, size=T_u)
        U_boot[:, 2 * k]     = U[u_idx, 2 * k]
        U_boot[:, 2 * k + 1] = U[u_idx, 2 * k + 1]

    # Step C: reconstruct bootstrap residuals
    E_boot = F_boot @ Lambda.T + U_boot          # T x 2*n_pairs

    # Step D & E: simulate each pair under its null VAR and re-run the comparison
    ratios_per_h = {h: [] for h in horizons}

    for k, pair_name in enumerate(pair_names):
        Y_k          = all_Y[k]
        p_k          = all_p[k]
        Phi_k        = all_Phi[k]
        intercept_k  = all_intercept[k]
        d_k          = all_integration_orders[k]        # (d_i, d_j)
        e_boot_k     = E_boot[:, 2 * k : 2 * k + 2]     # T x 2

        # Drop the p_k seed rows — same alignment fix as in the univariate
        # bootstrap above. Within a pair both columns share p_k, so the pair's
        # own contemporaneous correlation was never affected; it is the ACROSS-
        # pair co-movement (the point of the shared factor reshuffle) that is
        # misaligned when pairs have different lag orders.
        Y_star = _simulate_var(Y_k[:p_k, :], Phi_k, intercept_k, e_boot_k)[p_k:]

        for target_index in (0, 1):
            d_target = d_k[target_index]
            for h in horizons:
                common = dict(horizon=h, target_index=target_index,
                              integration_order=d_target, max_lag_search=max_lag_search,
                              lag_criterion=lag_criterion, fixed_lags=fixed_lags)
                df_d = DirectVARForecaster(**common).rolling_forecast(Y_star, n_train)
                df_i = IteratedVARForecaster(**common).rolling_forecast(Y_star, n_train)

                msfe_d = float(np.mean(df_d["error"] ** 2))
                msfe_i = float(np.mean(df_i["error"] ** 2))
                ratio  = msfe_d / msfe_i if msfe_i > 0 else np.nan
                ratios_per_h[h].append(ratio)

    return ratios_per_h


def bootstrap_factor_msfe_var(
    panels: dict[str, dict],
    observed_combined: pd.DataFrame,
    horizons: list = [1, 3, 6, 12],
    n_train: int = 120,
    n_boot: int = 100,
    n_factors: int = 4,
    max_lag_search: int = 12,
    lag_criterion: str = "aic",
    fixed_lags: int | None = None,
    seed: int = 42,
) -> pd.DataFrame:
    # Factor bootstrap for the cross-pair median MSFE ratio.
    #
    # Steps:
    #   1. Fit a null bivariate VAR(p*) on each pair — one model per pair.
    #   2. Stack the one-step residuals into a T x 2*n_pairs matrix E (pair-major
    #      column order) and fit the factor model on it.
    #   3. Run n_boot joint replications in parallel.
    #   4. Compare the bootstrap distribution of the cross-pair median ratio to
    #      the observed median, as in bootstrap_factor_msfe.
    pair_names = list(panels.keys())

    # Step 1: fit null VARs (target_index is irrelevant for the fit itself —
    # the same one-step system is estimated regardless of which column is scored)
    all_p, all_Phi, all_intercept, residuals_list = [], [], [], []
    for pair_name in pair_names:
        Y = np.asarray(panels[pair_name]["Y"], dtype=float)
        nm = IteratedVARForecaster(horizon=1, target_index=0, integration_order=1,
                                   max_lag_search=max_lag_search,
                                   lag_criterion=lag_criterion, fixed_lags=fixed_lags)
        nm.fit(Y)
        p = nm.fitted_lags_
        X_full, Y_out_full = build_lagged_matrix_multi(Y, p)
        beta, _, _, _ = np.linalg.lstsq(X_full, Y_out_full, rcond=None)
        resid = Y_out_full - X_full @ beta            # (T-p) x 2

        all_p.append(p)
        all_Phi.append(nm.Phi_)
        all_intercept.append(nm.intercept_)
        residuals_list.append(resid)

    # Step 2: align residual lengths (trim to shortest) into a T x 2*n_pairs matrix.
    # Column order is pair-major — pair k occupies columns 2k, 2k+1.
    min_len = min(len(r) for r in residuals_list)
    E = np.hstack([r[-min_len:, :] for r in residuals_list])

    F, Lambda, U = _fit_factor_model(E, n_factors=n_factors)

    all_Y                  = [np.asarray(panels[n]["Y"], dtype=float) for n in pair_names]
    all_integration_orders = [panels[n]["integration_orders"] for n in pair_names]

    # Step 3: parallel joint replications
    raw = Parallel(n_jobs=-1, backend="loky")(
        delayed(_one_bootstrap_factor_var)(
            b, pair_names, all_Y, all_p, all_Phi, all_intercept,
            all_integration_orders, F, Lambda, U, horizons, n_train, max_lag_search, seed,
            lag_criterion=lag_criterion, fixed_lags=fixed_lags,
        )
        for b in tqdm(range(n_boot), desc="factor bootstrap (VAR)", unit="rep")
    )

    # Step 4: p-values on the cross-pair median ratio
    records = []
    for h in horizons:
        obs_ratios = observed_combined.loc[
            observed_combined["horizon"] == h, "msfe_ratio"
        ].dropna().values
        obs_median = float(np.median(obs_ratios)) if len(obs_ratios) > 0 else np.nan

        boot_medians = np.array([float(np.nanmedian(rep[h])) for rep in raw])
        valid = boot_medians[~np.isnan(boot_medians)]

        p_val = float(np.mean(valid < obs_median)) if (len(valid) > 0 and not np.isnan(obs_median)) else np.nan

        records.append({
            "horizon":           h,
            "median_ratio_obs":  round(obs_median, 4) if not np.isnan(obs_median) else np.nan,
            "p_value_factor":    round(p_val, 4),
            "boot_median":       round(float(np.nanmedian(boot_medians)), 4),
            "boot_p05":          round(float(np.nanpercentile(boot_medians,  5)), 4),
            "boot_p95":          round(float(np.nanpercentile(boot_medians, 95)), 4),
        })

    return pd.DataFrame(records)
