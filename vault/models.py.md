#pythonfile 

heart of the codebase

[[build_lagged_matrix]] turns the time series into the correct format .

[[ARForecaster]] is the shared parent class — handles lag selection (AIC/BIC) and [[rolling_forecast]], the expanding-window pseudo-out-of-sample evaluation loop.

[[IteratedForecaster]] and [[DirectForecaster]] subclass it and then predict the target value.

bivariate half (see [[var_model]]): [[build_lagged_matrix_multi]] → [[VARForecaster]] parent → [[IteratedVARForecaster]] and [[DirectVARForecaster]]. Pairs come from [[pairs.py]].

Used by [[evaluation.py]] to run the comparisons that [[main.py]] orchestrates.



