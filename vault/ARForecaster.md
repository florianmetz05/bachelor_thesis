#class 

parent class of [[DirectForecaster]] and [[IteratedForecaster]]

bivariate counterpart: [[VARForecaster]]

`_trim_for_ic(y, p)`: added 2026-08-05, closing the gap flagged in [[statsmodels comparison]]. Same fixed-window convention as [[VARForecaster]] — both delegate to the module-level `trim_for_ic(data, p, max_lag_search)` in `models.py`. Used inside `_aic` only; `fit()` still estimates the chosen p on the full sample.