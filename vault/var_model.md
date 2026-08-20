#decision #tobeincluded

The whole design rationale below is absent from `thesis.tex`: the pair-selection scheme (Phillips vs random), the rejected alternatives, and the argument for why random pairs are informative as a baseline.

extending [[ARForecaster]] (univariate) to a bivariate VAR, following [[MSW]]'s own extension from univariate AR to bivariate VAR forecasts.

**pair selection — two groups:**
1. Phillips curve pairs: (unemployment, CPI) same country, one pair per country (14 pairs) — economically motivated, testable prior on sign/lag structure, gives the VAR a real relationship to potentially exploit.
2. random pairs (~100): drawn across countries and variable types, one constraint — never pair two series of the same variable type (e.g. no CPI-vs-CPI). Mirrors [[MSW]]'s own category-stratified random sampling (they drew only cross-category pairs from their 5 series categories, never same-category). Same country allowed, cross-country allowed — no restriction there, unlike the constraint on variable type.

**why not other options:**
- fully unrestricted random (allowing same variable type, e.g. French CPI vs German CPI): rejected — same-type series across EU countries are mechanically/highly correlated (shared monetary policy, harmonized HICP), so these pairs aren't "no relationship" pairs, they're near-duplicate pairs — risks collinearity and muddles the random baseline's interpretation.
- same-country-only random pairs: rejected — would just re-run the Phillips-curve-style design with the variable pair randomized, losing the point of a genuinely independent robustness check across the broader population.

**why random pairs are still useful despite not being economically motivated:**
[[MSW]] never justify their random bivariate pairs on economic grounds — their stated goal is a population-average claim ("iterated vs direct, on average across macro series"), and random stratified sampling is purely for generalizability + computational tractability (28,730 possible pairs from 170 series, so they subsample). Pairs with no real relationship just make the VAR degenerate toward the univariate AR — informative as a null/baseline, not informative on their own about VAR-specific behavior.

**why the Phillips curve pairs are still worth adding on top:**
random/unrelated pairs mostly re-test the univariate AR case with extra noise regressors — direct vs iterated behavior specific to genuine multivariate structure (direct VAR's parameter count grows faster with a second variable's lags → more estimation variance; iterated VAR still leverages one compact one-step model) only shows up when the second variable carries real information. Comparing sensible-pair results against the random-pair baseline shows whether the direct/iterated ranking is a real feature of forecasting with genuine cross-variable structure, or indistinguishable from noise.

**implementation:**
[[pairs.py]] (selection + alignment) → [[build_lagged_matrix_multi]] → [[VARForecaster]] / [[IteratedVARForecaster]] / [[DirectVARForecaster]] in [[models.py]] → `run_comparison_var_multi` in [[evaluation.py]] → [[factor bootstrap VAR]].

lag-selection methodology cross-checked against the standard library implementation: see [[statsmodels comparison]].
