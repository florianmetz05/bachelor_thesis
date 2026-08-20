#decision #tobeincluded

None of this validation work appears in `thesis.tex`. Two parts are methodological rather than merely engineering, and belong in the write-up: the `trim_for_ic` convention (MSW never specify whether the IC sample size is held fixed across candidate p, so this fills a gap in the *paper* — see [[lag order]]), and the asymmetry that the iterated VAR is externally validated while the direct VAR is not.

checked [[VARForecaster]] against `statsmodels.tsa.vector_ar.var_model.VAR` (read its source, not just docs) to sanity-check the methodology.

**consistent:**
- OLS estimation: statsmodels uses `np.linalg.lstsq(z, y_sample)` — same as `IteratedVARForecaster._fit_ols`.
- iterated recursion: statsmodels' `forecast()` does `intercept + sum(coefs[i] @ prior_y)`, stepping on its own forecasts once the window runs out — same as `_step()`.
- lag criterion structure: `log|Σ̂| + penalty(k, n)`, same as [[IteratedVARForecaster]] (Lütkepohl 2005 eq. 4.3.9).

**was inconsistent, now fixed:** statsmodels' `select_order()` fits every candidate p on the SAME window (`_estimate_var(p, offset=maxlags-p)`) so AIC/BIC values are comparable across p. Our `_aic` originally let n_rows shrink as p grew (used all available data per p) — double-penalizing high p (via k AND a smaller n). Added `VARForecaster._trim_for_ic(Y, p)` = drop `max_lag_search - p` rows from the front, used inside both `IteratedVARForecaster._aic` and `DirectVARForecaster._aic`. Only affects lag *selection* — `fit()` still estimates the chosen p on the full sample.

**still no external comparison point:** statsmodels has no direct-forecast variant at all — [[DirectVARForecaster]] is necessarily custom. Validated instead by the internal [[h=1 identity check]], which pins it against the already-statsmodels-verified [[IteratedVARForecaster]] at horizon 1.

**resolved 2026-08-05 — now applied univariately too:** the univariate [[ARForecaster]] had the exact same shrinking-n_rows pattern. The trim logic moved to a module-level `trim_for_ic(data, p, max_lag_search)` in `models.py`; `ARForecaster._trim_for_ic` and `VARForecaster._trim_for_ic` are thin wrappers over it, so AR and VAR lag selection now follow one convention. Applied inside `DirectForecaster._aic` and `IteratedForecaster._aic`.

Impact measured on full-sample fits (109 series × {aic, bic} × h ∈ {3,6,12,24} × {direct, iterated} = 1744 cells): the selected p changes in 24% of cells, but the shift is close to symmetric — mean p 5.13 → 5.20, median 3 → 4. AIC lengthens lags slightly (iterated 6.96 → 7.27), BIC shortens them for the direct model (3.31 → 3.13). So this is not a systematic lengthening; it removes a bias, it does not replace it with another one. All univariate MSFE tables on disk predate the change and must be regenerated in the final run.
