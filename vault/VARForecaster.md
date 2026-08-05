#class

parent class of [[DirectVARForecaster]] and [[IteratedVARForecaster]] — bivariate counterpart of [[ARForecaster]]

input: aligned T×2 panel `Y` (see [[pairs.py]]), `target_index` (which column is forecast), horizon h, lag order p

same as [[ARForecaster]] but on a panel: system lag selection, [[rolling_forecast]] loop, `predict_from_series`, and the I(0)/I(1)/I(2) level anchors — all applied to the target column only.

a pair is evaluated twice, once per `target_index`, matching [[MSW]] (4000 forecasts from 2000 pairs).

`_trim_for_ic(Y, p)`: fixes the sample window used to compute the lag-order criterion so every candidate p is scored on the same n — see [[statsmodels comparison]]. Only used inside `_aic`; `fit()` still uses the full sample once p is chosen. Since 2026-08-05 a thin wrapper over the module-level `trim_for_ic(data, p, max_lag_search)`, shared with [[ARForecaster]].

Why the AIC/BIC penalty for an added lag is steeper here than in [[ARForecaster]] — see [[lag order]].
