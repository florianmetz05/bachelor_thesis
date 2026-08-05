import numpy as np
import pandas as pd


# ─────────────────────────────────────────────────────────────────────────────
# OLS helpers
# ─────────────────────────────────────────────────────────────────────────────
# These replace sklearn's LinearRegression(fit_intercept=False), which is what
# the models used until 2026-08-05. The maths is unchanged — sklearn solves the
# same unregularised least-squares problem via LAPACK's gelsd, which is exactly
# what np.linalg.lstsq calls — but sklearn adds per-call input validation and
# object construction that dominates the runtime on designs this small (a few
# hundred rows, at most ~25 columns). _select_lags fits max_lag_search+1
# candidate models at EVERY rolling origin, so that overhead is paid tens of
# thousands of times per series; going direct removes it.
#
# An intercept column is already built into X by build_lagged_matrix /
# build_lagged_matrix_multi, hence fit_intercept=False on the sklearn side and
# no special handling here.


class _OLS:
    # Minimal stand-in for a fitted LinearRegression. Only `.coef_` and
    # `.predict()` are ever used (here and in evaluation.py), so only those exist.
    __slots__ = ("coef_",)

    def __init__(self, coef: np.ndarray):
        self.coef_ = coef

    def predict(self, X: np.ndarray) -> np.ndarray:
        return X @ self.coef_


def _ols_fit(X: np.ndarray, y: np.ndarray) -> _OLS:
    # Least-squares fit returning an object with the sklearn-compatible surface.
    coef, _, _, _ = np.linalg.lstsq(X, y, rcond=None)
    return _OLS(coef)


def _ols_residuals(X: np.ndarray, y: np.ndarray) -> np.ndarray:
    # Hot path for the lag-selection criteria: residuals only, no wrapper object,
    # since _aic never needs the coefficients themselves.
    coef, _, _, _ = np.linalg.lstsq(X, y, rcond=None)
    return y - X @ coef


def build_lagged_matrix(y: np.ndarray, p: int) -> tuple[np.ndarray, np.ndarray]:
    # Build the regressor matrix for an AR(p): each row is [1, y_t, y_{t-1}, ..., y_{t-p+1}]
    # (intercept first, then most-recent-first lags), paired with y_{t+1} as the one-step target.
    # p=0 needs an explicit branch: np.column_stack([]) raises "need at least one
    # array to concatenate", so the intercept-only design matrix is built directly
    # (same guard build_lagged_matrix_multi already had).
    T = len(y)
    ones = np.ones((T - p, 1))
    if p > 0:
        lags = np.column_stack([y[p - i - 1 : T - i - 1] for i in range(p)])
        X = np.hstack([ones, lags])
    else:
        X = ones
    y_out = y[p:]
    return X, y_out


def build_lagged_matrix_multi(Y: np.ndarray, p: int) -> tuple[np.ndarray, np.ndarray]:
    # VAR(p) analogue of build_lagged_matrix: Y is T x N (N series as columns).
    # Each row is [1, Y_t, Y_{t-1}, ..., Y_{t-p+1}] with Y_t itself an N-vector
    # (intercept first, then most-recent-first lag blocks of width N), paired
    # with Y_{t+1} (N-vector) as the one-step target. p=0/N=1 reduces to
    # build_lagged_matrix exactly.
    T, N = Y.shape
    lag_blocks = [Y[p - i - 1 : T - i - 1, :] for i in range(p)]
    ones = np.ones((T - p, 1))
    X = np.hstack([ones] + lag_blocks) if p > 0 else ones
    Y_out = Y[p:, :]
    return X, Y_out


def trim_for_ic(data: np.ndarray, p: int, max_lag_search: int) -> np.ndarray:
    # statsmodels' VAR.select_order() convention (var_model.py, _estimate_var
    # called with offset=maxlags-p): every candidate lag order is scored on the
    # SAME window, trimmed to what the longest candidate (max_lag_search) would
    # need. Without this, n_rows shrinks as p grows and a higher-p model is
    # penalised twice — once through k, once through a genuinely smaller sample —
    # which biases the criterion toward short lags beyond what the AIC/BIC
    # formula itself intends.
    #
    # Only used for lag-order comparison (_aic); the finally selected p is still
    # fit on the full available sample in fit(). Shared by ARForecaster and
    # VARForecaster: only leading rows are dropped, so the same code works for a
    # 1-D series and a T x N panel.
    offset = max_lag_search - p
    return data[offset:] if offset > 0 else data


class ARForecaster:
    # Base class shared by DirectForecaster and IteratedForecaster.
    # Handles lag selection via AIC, the expanding-window rolling forecast loop,
    # and the predict_from_series convenience wrapper.

    def __init__(self, horizon: int, integration_order: int = 1, fixed_lags: int | None = None, max_lag_search: int = 12, lag_criterion: str = "aic"):
        self.horizon = horizon
        self.integration_order = integration_order  # 0, 1, or 2
        self.fixed_lags = fixed_lags
        self.max_lag_search = max_lag_search
        self.lag_criterion = lag_criterion          # "aic" or "bic"
        self.fitted_lags_: int | None = None
        self.model_: _OLS | None = None
        self.coef_: np.ndarray | None = None
        self.intercept_: float | None = None

    def _penalty(self, k: int, n: int) -> float:
        # AIC: 2k/n — penalises less, selects longer lags, consistent with infinite-order processes.
        # BIC: log(n)*k/n — penalises more, selects shorter lags, consistent when true order is finite.
        if self.lag_criterion == "bic":
            return np.log(n) * k / n
        return 2 * k / n

    def _select_lags(self, y: np.ndarray) -> int:
        # Try every p in {0, ..., max_lag_search} and return the one with the lowest
        # criterion. Every candidate is scored on the same window — see _trim_for_ic.
        criterion_values = {p: self._aic(y, p) for p in range(0, self.max_lag_search + 1)}
        return min(criterion_values, key=criterion_values.get)

    def _trim_for_ic(self, y: np.ndarray, p: int) -> np.ndarray:
        # Univariate counterpart of VARForecaster._trim_for_ic — same fixed-window
        # convention, so AR and VAR lag selection are methodologically identical.
        # See the module-level trim_for_ic docstring for the reasoning.
        return trim_for_ic(y, p, self.max_lag_search)

    def predict_from_series(self, y: np.ndarray | pd.Series) -> float:
        # Slice the last p values from the full series and pass them to predict().
        # Uses len(y)-p rather than -p so p=0 correctly yields an empty slice
        # instead of `y[-0:]`, which Python/NumPy treat as the full array.
        y = np.asarray(y, dtype=float)
        p = self.fitted_lags_
        if len(y) < p:
            raise ValueError(f"Need at least {p} observations, got {len(y)}.")
        return self.predict(y[len(y) - p:][::-1])

    def _actual(self, y: np.ndarray, t: int) -> float:
        # Realised h-step target in difference space, consistent with the fit() target.
        # I(0): future level y_{t+h}.
        # I(1): cumulative h-step sum      = X_{t+h} - X_t              (MSW eq. 3).
        # I(2): double cumulative h-step sum = X_{t+h} - X_t - h*ΔX_t  (MSW eq. 4).
        # rolling_forecast() adds back the level anchor for I(1)/I(2).
        h = self.horizon
        if self.integration_order == 0:
            return float(y[t + h])
        elif self.integration_order == 1:
            return float(np.sum(y[t + 1 : t + 1 + h]))
        else:  # integration_order == 2
            # sum_{i=1}^h sum_{j=1}^i y_{t+j} = sum_{j=1}^h (h-j+1)*y_{t+j}
            weights = np.arange(h, 0, -1)
            return float(np.dot(weights, y[t + 1 : t + 1 + h]))

    def rolling_forecast(self, y: np.ndarray | pd.Series, n_train: int) -> pd.DataFrame:
        # Expanding-window pseudo-out-of-sample evaluation following MSW (2006).
        # At each origin t, refit on y[0:t+1] and forecast the h-step target.
        # Actuals and forecasts are reported in (proxy) levels so errors are in levels.
        # For I(1): X_{t+h} = X_t + sum_of_differences          (MSW eq. 3)
        # For I(2): X_{t+h} = X_t + h*ΔX_t + double_cum_sum    (MSW eq. 3)
        # Level anchors are proxies (up to constants), which cancel in errors.
        y = np.asarray(y, dtype=float)
        h = self.horizon
        T = len(y)
        cs  = np.concatenate([[0.0], np.cumsum(y)])   # cs[k]  = sum(y[0:k]) — proxy for ΔX_k
        cs2 = np.concatenate([[0.0], np.cumsum(cs)])  # cs2[k] = sum(cs[0:k]) — proxy for X_k

        records = []
        for t in range(n_train, T - h):
            y_train = y[0 : t + 1]
            self.fit(y_train)
            forecast_diff = self.predict_from_series(y_train)
            actual_diff   = self._actual(y, t)

            if self.integration_order == 0:
                forecast, actual = forecast_diff, actual_diff
            elif self.integration_order == 1:
                # Add X_t proxy (relative to X_0) — matches MSW eq. (3) for I(1).
                level_t  = cs[t + 1]
                forecast = level_t + forecast_diff
                actual   = level_t + actual_diff
            else:  # integration_order == 2
                # Add X_t + h*ΔX_t proxy — matches MSW eq. (3) for I(2).
                # Constants (X_0, ΔX_0 terms) cancel in errors.
                level_t  = cs2[t + 1] + h * cs[t + 1]
                forecast = level_t + forecast_diff
                actual   = level_t + actual_diff

            records.append({"t": t, "forecast": forecast, "actual": actual,
                             "error": actual - forecast, "p": self.fitted_lags_})

        return pd.DataFrame(records)


class DirectForecaster(ARForecaster):
    # Estimates a separate h-step-ahead regression for each horizon (MSW eq. 5).
    # I(0): target is the future level y_{t+h}.
    # I(1): target is the cumulative h-step sum = X_{t+h} - X_t                (MSW eq. 3).
    # I(2): target is the double cumulative sum = X_{t+h} - X_t - h*ΔX_t      (MSW eq. 4).

    def _build_target(self, y: np.ndarray, p: int, n_rows: int) -> np.ndarray:
        # Construct the h-step regression target for the given integration order.
        # Row k has lag origin t' = k+p-1 (0-indexed into y).
        h = self.horizon
        if self.integration_order == 0:
            # h-step target is y[t'+h] = y[k+p-1+h].
            starts = np.arange(n_rows) + p - 1
            return y[starts + h]
        elif self.integration_order == 1:
            # sum(y[t'+1 : t'+1+h]) = cs[k+p+h] - cs[k+p]
            starts = np.arange(n_rows) + p
            cs = np.concatenate([[0.0], np.cumsum(y)])
            return cs[starts + h] - cs[starts]
        else:  # integration_order == 2
            # sum_{i=1}^h sum_{j=1}^i y[t'+j] = sum_{j=0}^{h-1} (h-j)*y[k+p+j] (MSW eq. 4)
            weights = np.arange(h, 0, -1)                                    # [h, h-1, ..., 1]
            idx = np.arange(n_rows)[:, None] + np.arange(p, p + h)[None, :] # (n_rows, h)
            return (y[idx] * weights).sum(axis=1)

    def _aic(self, y: np.ndarray, p: int) -> float:
        # y is trimmed via _trim_for_ic so every candidate p is scored on the
        # same sample size (statsmodels convention — see trim_for_ic docstring).
        h = self.horizon
        y = self._trim_for_ic(y, p)
        T = len(y)

        if p + h - 1 > T - 1:
            return np.inf

        X, _ = build_lagged_matrix(y, p)
        # For both I(0) and I(1): X[k] origin is t'=k+p-1, last valid target is T-1.
        # I(0): t'+h = k+p-1+h ≤ T-1 → k ≤ T-p-h → n_rows = T-p-h+1
        # I(1): cs has T+1 elements, last start k+p+h ≤ T → same n_rows = T-p-h+1
        n_rows = T - p - h + 1

        if n_rows <= p + 1:
            return np.inf

        X_fit = X[:n_rows]
        y_fit = self._build_target(y, p, n_rows)

        residuals = _ols_residuals(X_fit, y_fit)
        sigma2 = np.mean(residuals ** 2)

        if sigma2 <= 0:
            return np.inf

        k = p + 1
        return np.log(sigma2) + self._penalty(k, n_rows)

    def fit(self, y: np.ndarray | pd.Series) -> "DirectForecaster":
        y = np.asarray(y, dtype=float)
        h = self.horizon
        T = len(y)

        p = self.fixed_lags if self.fixed_lags is not None else self._select_lags(y)
        self.fitted_lags_ = p

        n_rows = T - p - h + 1
        if n_rows <= 0:
            raise ValueError(f"Not enough observations: need at least p+h={p+h}, got {T}.")

        X, _ = build_lagged_matrix(y, p)
        X_fit = X[:n_rows]
        y_fit = self._build_target(y, p, n_rows)

        self.model_ = _ols_fit(X_fit, y_fit)
        # coef_ = [β_0, ρ_1, ..., ρ_p] — intercept is coef_[0], lag coefficients are coef_[1:]
        self.coef_ = self.model_.coef_[1:]
        self.intercept_ = float(self.model_.coef_[0])

        return self

    def predict(self, y_last_p: np.ndarray | pd.Series) -> float:
        # One-shot prediction of the h-step target from the last p lags.
        # Prepend 1 to match the [1, y_t, ..., y_{t-p+1}] column layout from build_lagged_matrix.
        if self.model_ is None:
            raise RuntimeError("Call fit() before predict().")
        lags = np.asarray(y_last_p, dtype=float).flatten()
        x = np.concatenate([[1.0], lags]).reshape(1, -1)
        return float(self.model_.predict(x)[0])


class IteratedForecaster(ARForecaster):
    # Fits a single one-step AR(p) model and chains it h times (MSW eq. 1-2).
    # I(1): cumulative sum of h one-step predictions = X_{t+h} - X_t.
    # I(2): weighted double cumulative sum = X_{t+h} - X_t - h*ΔX_t.

    def _aic(self, y: np.ndarray, p: int) -> float:
        # AIC is computed on the one-step regression — not the h-step target.
        # y is trimmed via _trim_for_ic so every candidate p is scored on the
        # same sample size (statsmodels convention — see trim_for_ic docstring).
        y = self._trim_for_ic(y, p)
        T = len(y)

        if p + 1 > T:
            return np.inf

        X, y_out = build_lagged_matrix(y, p)
        n_rows = T - p

        if n_rows <= p + 1:
            return np.inf

        residuals = _ols_residuals(X, y_out)
        sigma2 = np.mean(residuals ** 2)

        if sigma2 <= 0:
            return np.inf

        k = p + 1
        return np.log(sigma2) + self._penalty(k, n_rows)

    def fit(self, y: np.ndarray | pd.Series) -> "IteratedForecaster":
        # Estimate the one-step AR(p) by OLS — no horizon shift needed here.
        y = np.asarray(y, dtype=float)
        T = len(y)

        p = self.fixed_lags if self.fixed_lags is not None else self._select_lags(y)
        self.fitted_lags_ = p

        if T - p <= 0:
            raise ValueError(f"Not enough observations: need at least p+1={p+1}, got {T}.")

        X, y_out = build_lagged_matrix(y, p)
        self.model_ = _ols_fit(X, y_out)
        # coef_ = [β_0, φ_1, ..., φ_p] — intercept is coef_[0], lag coefficients are coef_[1:]
        self.coef_ = self.model_.coef_[1:]
        self.intercept_ = float(self.model_.coef_[0])

        return self

    def predict(self, y_last_p: np.ndarray | pd.Series) -> float:
        # Iterate the one-step model h times, accumulating outputs for I(1)/I(2).
        # I(0): return the final predicted value (future level at t+h).
        # I(1): return sum of all h predictions = X_{t+h} - X_t          (MSW eq. 3).
        # I(2): return double cumulative sum = X_{t+h} - X_t - h*ΔX_t   (MSW eq. 3).
        #        At iteration k (1-indexed), ŷ_{t+k} contributes weight (h-k+1)
        #        because it appears in inner sums i=k, k+1, ..., h.
        if self.model_ is None:
            raise RuntimeError("Call fit() before predict().")

        p = self.fitted_lags_
        h = self.horizon

        window = np.asarray(y_last_p, dtype=float).flatten().copy()
        if len(window) != p:
            raise ValueError(f"predict() expects {p} values, got {len(window)}.")

        cumulative        = 0.0   # I(1): sum_{k=1}^h ŷ_{t+k}
        double_cumulative = 0.0   # I(2): sum_{k=1}^h (h-k+1)*ŷ_{t+k}
        for k in range(1, h + 1):
            next_val = self.intercept_ + float(np.dot(self.coef_, window))
            cumulative        += next_val
            double_cumulative += (h - k + 1) * next_val
            # p=0 has no window to roll forward; window[:-1] on an empty array is
            # empty, so the concatenate would GROW it to length 1 and break the
            # next np.dot against the length-0 coef_ vector.
            if p > 0:
                window = np.concatenate(([next_val], window[:-1]))

        if self.integration_order == 0:
            return next_val
        elif self.integration_order == 1:
            return cumulative
        else:  # integration_order == 2
            return double_cumulative


# ─────────────────────────────────────────────────────────────────────────────
# Bivariate VAR forecasters — MSW (2006) Section 2.2
# ─────────────────────────────────────────────────────────────────────────────
# MSW extend the univariate comparison to bivariate VARs: for two series i and j
# the VAR is specified in the stationary transforms y_it, y_jt (same I(0)/I(1)/I(2)
# machinery as the AR case). The iterated forecast iterates the one-step VAR
# forward h times; the direct forecast is a single OLS regression of the h-step
# target for series i on a constant and p lags each of y_it and y_jt. The same
# p is used for both regressors, and the same four lag rules apply (p=4, p=12,
# AIC, BIC) — but the criterion is evaluated on the VAR system, not per series.
#
# Both classes take Y as a T x 2 array (column 0 and 1 are the paired series)
# and forecast the column given by target_index, so a pair yields two forecasts
# (one per series) as in MSW.


class VARForecaster:
    # Base class shared by DirectVARForecaster and IteratedVARForecaster —
    # the bivariate counterpart of ARForecaster. Handles system lag selection,
    # the expanding-window rolling forecast, and predict_from_series.

    def __init__(self, horizon: int, target_index: int = 0, integration_order: int = 1,
                 fixed_lags: int | None = None, max_lag_search: int = 12, lag_criterion: str = "aic"):
        self.horizon = horizon
        self.target_index = target_index            # which column of Y is being forecast
        self.integration_order = integration_order  # order of the TARGET series (0, 1, or 2)
        self.fixed_lags = fixed_lags
        self.max_lag_search = max_lag_search
        self.lag_criterion = lag_criterion          # "aic" or "bic"
        self.fitted_lags_: int | None = None
        self.n_vars_: int | None = None
        self.model_: _OLS | None = None                  # DirectVARForecaster only
        self.Phi_: list[np.ndarray] | None = None        # IteratedVARForecaster only, p matrices N x N
        self.coef_: np.ndarray | None = None
        self.intercept_: np.ndarray | float | None = None

    def _penalty(self, k: int, n: int) -> float:
        # Same shape as ARForecaster._penalty, but k counts all VAR parameters.
        if self.lag_criterion == "bic":
            return np.log(n) * k / n
        return 2 * k / n

    def _select_lags(self, Y: np.ndarray) -> int:
        criterion_values = {p: self._aic(Y, p) for p in range(0, self.max_lag_search + 1)}
        return min(criterion_values, key=criterion_values.get)

    @staticmethod
    def _as_matrix(Y: np.ndarray | pd.DataFrame) -> np.ndarray:
        Y = np.asarray(Y, dtype=float)
        return Y.reshape(-1, 1) if Y.ndim == 1 else Y

    def _trim_for_ic(self, Y: np.ndarray, p: int) -> np.ndarray:
        # Shared with ARForecaster._trim_for_ic since the trim only drops leading
        # rows. See the module-level trim_for_ic docstring for the reasoning.
        return trim_for_ic(Y, p, self.max_lag_search)

    def predict_from_series(self, Y: np.ndarray | pd.DataFrame) -> float:
        # Slice the last p rows of the panel, most-recent-first (mirrors ARForecaster).
        # Uses len(Y)-p rather than -p so p=0 correctly yields an empty slice
        # instead of `Y[-0:]`, which Python/NumPy treat as the full array.
        Y = self._as_matrix(Y)
        p = self.fitted_lags_
        if len(Y) < p:
            raise ValueError(f"Need at least {p} observations, got {len(Y)}.")
        return self.predict(Y[len(Y) - p:][::-1])

    def _actual(self, y: np.ndarray, t: int) -> float:
        # Identical to ARForecaster._actual, applied to the target column only.
        h = self.horizon
        if self.integration_order == 0:
            return float(y[t + h])
        elif self.integration_order == 1:
            return float(np.sum(y[t + 1 : t + 1 + h]))
        else:  # integration_order == 2
            weights = np.arange(h, 0, -1)
            return float(np.dot(weights, y[t + 1 : t + 1 + h]))

    def rolling_forecast(self, Y: np.ndarray | pd.DataFrame, n_train: int) -> pd.DataFrame:
        # Same expanding-window loop as ARForecaster.rolling_forecast: at each
        # origin t refit the VAR on Y[0:t+1] and forecast the target column's
        # h-step target, then add back the level anchor for I(1)/I(2).
        Y = self._as_matrix(Y)
        y = Y[:, self.target_index]
        h = self.horizon
        T = len(Y)
        cs  = np.concatenate([[0.0], np.cumsum(y)])   # cs[k]  = sum(y[0:k]) — proxy for ΔX_k
        cs2 = np.concatenate([[0.0], np.cumsum(cs)])  # cs2[k] = sum(cs[0:k]) — proxy for X_k

        records = []
        for t in range(n_train, T - h):
            Y_train = Y[0 : t + 1, :]
            self.fit(Y_train)
            forecast_diff = self.predict_from_series(Y_train)
            actual_diff   = self._actual(y, t)

            if self.integration_order == 0:
                forecast, actual = forecast_diff, actual_diff
            elif self.integration_order == 1:
                level_t  = cs[t + 1]
                forecast = level_t + forecast_diff
                actual   = level_t + actual_diff
            else:  # integration_order == 2
                level_t  = cs2[t + 1] + h * cs[t + 1]
                forecast = level_t + forecast_diff
                actual   = level_t + actual_diff

            records.append({"t": t, "forecast": forecast, "actual": actual,
                             "error": actual - forecast, "p": self.fitted_lags_})

        return pd.DataFrame(records)


class DirectVARForecaster(VARForecaster):
    # Direct bivariate forecast (MSW Sec 2.2): a single OLS regression of the
    # h-step target for the target series on a constant and p lags of BOTH series.
    # Only one equation is estimated (not a full system) — the other series enters
    # purely as an additional regressor block. Target construction is identical to
    # DirectForecaster, applied to the target column.

    def _build_target(self, y: np.ndarray, p: int, n_rows: int) -> np.ndarray:
        # Same h-step targets as DirectForecaster._build_target (MSW eq. 3-5),
        # where y is the target column of the panel. Row k has lag origin t'=k+p-1.
        h = self.horizon
        if self.integration_order == 0:
            starts = np.arange(n_rows) + p - 1
            return y[starts + h]
        elif self.integration_order == 1:
            starts = np.arange(n_rows) + p
            cs = np.concatenate([[0.0], np.cumsum(y)])
            return cs[starts + h] - cs[starts]
        else:  # integration_order == 2
            weights = np.arange(h, 0, -1)
            idx = np.arange(n_rows)[:, None] + np.arange(p, p + h)[None, :]
            return (y[idx] * weights).sum(axis=1)

    def _aic(self, Y: np.ndarray, p: int) -> float:
        # Criterion on the single h-step direct equation (univariate residuals),
        # so the same log(sigma2) + penalty form as DirectForecaster._aic applies.
        # k = 1 + N*p regressors, since both series' lags enter the equation.
        # Y is trimmed via _trim_for_ic so every candidate p is scored on the
        # same sample size (statsmodels convention — see _trim_for_ic docstring).
        h = self.horizon
        Y = self._trim_for_ic(Y, p)
        T, N = Y.shape

        if p + h - 1 > T - 1:
            return np.inf

        n_rows = T - p - h + 1
        k = 1 + N * p
        if n_rows <= k:
            return np.inf

        X, _ = build_lagged_matrix_multi(Y, p)
        X_fit = X[:n_rows]
        y_fit = self._build_target(Y[:, self.target_index], p, n_rows)

        residuals = _ols_residuals(X_fit, y_fit)
        sigma2 = np.mean(residuals ** 2)

        if sigma2 <= 0:
            return np.inf

        return np.log(sigma2) + self._penalty(k, n_rows)

    def fit(self, Y: np.ndarray | pd.DataFrame) -> "DirectVARForecaster":
        Y = self._as_matrix(Y)
        h = self.horizon
        T, N = Y.shape
        self.n_vars_ = N

        p = self.fixed_lags if self.fixed_lags is not None else self._select_lags(Y)
        self.fitted_lags_ = p

        n_rows = T - p - h + 1
        if n_rows <= 0:
            raise ValueError(f"Not enough observations: need at least p+h={p + h}, got {T}.")

        X, _ = build_lagged_matrix_multi(Y, p)
        X_fit = X[:n_rows]
        y_fit = self._build_target(Y[:, self.target_index], p, n_rows)

        self.model_ = _ols_fit(X_fit, y_fit)
        # coef_ = [β_0, then p blocks of N lag coefficients, most-recent-first]
        self.coef_ = self.model_.coef_[1:]
        self.intercept_ = float(self.model_.coef_[0])

        return self

    def predict(self, Y_last_p: np.ndarray | pd.DataFrame) -> float:
        # One-shot prediction of the h-step target from the last p rows of the panel.
        # Flattened row-major so the layout matches build_lagged_matrix_multi's
        # [1, Y_t, Y_{t-1}, ...] column order.
        if self.model_ is None:
            raise RuntimeError("Call fit() before predict().")
        lags = self._as_matrix(Y_last_p)
        if len(lags) != self.fitted_lags_:
            raise ValueError(f"predict() expects {self.fitted_lags_} rows, got {len(lags)}.")
        x = np.concatenate([[1.0], lags.flatten()]).reshape(1, -1)
        return float(self.model_.predict(x)[0])


class IteratedVARForecaster(VARForecaster):
    # Iterated bivariate forecast (MSW Sec 2.2): fit one one-step VAR(p) by OLS
    # and chain it h times, accumulating the target column's predictions exactly
    # as IteratedForecaster does in the univariate case.

    def _fit_ols(self, Y: np.ndarray, p: int) -> tuple[np.ndarray, np.ndarray, int]:
        # Multivariate LS. Every equation shares the same regressor matrix X, so
        # solving jointly via lstsq is equivalent to N separate OLS regressions.
        X, Y_out = build_lagged_matrix_multi(Y, p)
        beta, _, _, _ = np.linalg.lstsq(X, Y_out, rcond=None)  # (1+N*p) x N
        residuals = Y_out - X @ beta
        return beta, residuals, X.shape[0]

    def _aic(self, Y: np.ndarray, p: int) -> float:
        # System criterion on the one-step VAR (Lütkepohl 2005, eq. 4.3.9):
        # log|Sigma_hat| + penalty(k, n), with k = N*(N*p + 1) total parameters.
        # Computed on the one-step regression, not the h-step target — matching
        # IteratedForecaster and MSW's convention (see their footnote 5).
        # Y is trimmed via _trim_for_ic so every candidate p is scored on the
        # same sample size (statsmodels convention — see _trim_for_ic docstring).
        Y = self._trim_for_ic(Y, p)
        T, N = Y.shape

        if p + 1 > T:
            return np.inf

        n_rows = T - p
        k = N * (N * p + 1)
        if n_rows <= N * p + 1:
            return np.inf

        _, residuals, n_rows = self._fit_ols(Y, p)
        Sigma = (residuals.T @ residuals) / n_rows

        sign, logdet = np.linalg.slogdet(Sigma)
        if sign <= 0:
            return np.inf

        return logdet + self._penalty(k, n_rows)

    def fit(self, Y: np.ndarray | pd.DataFrame) -> "IteratedVARForecaster":
        # Estimate the one-step VAR(p) by OLS — no horizon shift needed here.
        Y = self._as_matrix(Y)
        T, N = Y.shape
        self.n_vars_ = N

        p = self.fixed_lags if self.fixed_lags is not None else self._select_lags(Y)
        self.fitted_lags_ = p

        if T - p <= 0:
            raise ValueError(f"Not enough observations: need at least p+1={p + 1}, got {T}.")

        beta, _, _ = self._fit_ols(Y, p)
        # beta rows: [intercept, lag-1 block (N rows), ..., lag-p block (N rows)],
        # one column per equation. Transpose each block so Phi_[i] is N x N.
        self.intercept_ = beta[0, :]                                              # length N
        self.Phi_ = [beta[1 + i * N : 1 + (i + 1) * N, :].T for i in range(p)]    # p matrices, N x N

        return self

    def _step(self, window: list[np.ndarray]) -> np.ndarray:
        # One-step VAR forecast: Y_{t+1} = c + sum_i Phi_i @ Y_{t+1-i}.
        # window[i] is Y_{t-i} (most-recent-first), as in IteratedForecaster.
        next_vec = self.intercept_.copy()
        for Phi_i, Y_lag in zip(self.Phi_, window):
            next_vec = next_vec + Phi_i @ Y_lag
        return next_vec

    def predict(self, Y_last_p: np.ndarray | pd.DataFrame) -> float:
        # Iterate the one-step VAR h times, accumulating the TARGET column for
        # I(1)/I(2) — the vector analogue of IteratedForecaster.predict.
        if self.Phi_ is None:
            raise RuntimeError("Call fit() before predict().")

        p = self.fitted_lags_
        h = self.horizon
        j = self.target_index

        Y_last_p = self._as_matrix(Y_last_p)
        if len(Y_last_p) != p:
            raise ValueError(f"predict() expects {p} rows, got {len(Y_last_p)}.")

        window = [Y_last_p[i, :].copy() for i in range(p)]  # window[0] = most recent

        cumulative        = 0.0   # I(1): sum_{k=1}^h ŷ_{t+k,j}
        double_cumulative = 0.0   # I(2): sum_{k=1}^h (h-k+1)*ŷ_{t+k,j}
        for k in range(1, h + 1):
            next_vec = self._step(window)
            next_val = float(next_vec[j])
            cumulative        += next_val
            double_cumulative += (h - k + 1) * next_val
            # Same p=0 guard as IteratedForecaster.predict — harmless there
            # (Phi_ is empty so the extra element is never read), but kept
            # explicit so the window length always equals p.
            if p > 0:
                window = [next_vec] + window[:-1]

        if self.integration_order == 0:
            return next_val
        elif self.integration_order == 1:
            return cumulative
        else:  # integration_order == 2
            return double_cumulative
