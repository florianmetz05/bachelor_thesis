The number of lags p included in an AR(p) or VAR(p) model. Chosen either by fixing it (p=4 or p=12, MSW's benchmarks) or by minimising an information criterion ([[AIC]]/[[BIC]]) over p ∈ {0, ..., max_lag_search} — see `_select_lags` on [[ARForecaster]] and [[VARForecaster]].

## Why the AIC/BIC penalty bites differently for AR vs. VAR

Same criterion shape everywhere — `log(σ²) + penalty(k, n)`, AIC uses `2k/n`, BIC uses `log(n)·k/n` — but what counts as "one more parameter" k changes a lot depending on how many equations a lag actually touches.

**AR (univariate):** one new lag = one new number to estimate, the coefficient on that lag of the single series being modelled. `k = p + 1` (intercept + p lag coefficients). Cost per lag: 1 parameter, flat.

**Direct VAR (single equation):** [[DirectVARForecaster]] still only estimates *one* regression — the h-step target for series i — but its regressors are a constant plus p lags of *both* series (own lags and the partner series' lags, since the whole point of the VAR is letting series j help predict series i). `k = 1 + N·p`. Cost per lag: N parameters (N=2 here → 2), because adding a lag means adding a lag of the target *and* a lag of the partner simultaneously.

**Iterated VAR (full system):** [[IteratedVARForecaster]] needs the entire one-step VAR system, not just the target equation — to iterate forward h steps you have to know where series j is heading too, since i's forecast next period depends on j's current value. One equation per series, each with N·p+1 parameters: `k = N·(N·p + 1)` (Lütkepohl 2005, eq. 4.3.9). Cost per lag: N² parameters (N=2 → 4).

So the price of one more lag scales roughly 1 → N → N² going from AR → direct VAR → iterated VAR. Intuition: a scalar AR only has to explain its own past. A single VAR equation has to explain its own past *and* absorb a whole extra series' worth of lags. A full iterated VAR system has to explain *everyone's* past dynamics at once, because forecasting anyone requires modelling how everyone evolves.

**Practical consequence:** on comparable data, AIC/BIC will tend to select shorter lags for VAR than for the univariate AR — especially iterated VAR — not because of a bug, but because each additional VAR lag is a genuinely bigger, more overfitting-prone commitment than an AR lag, and the criterion prices that in correctly.

## MSW's own specification vs. what's implemented

Checked directly against `pdfs/sources/MarecellinoStockWatson.pdf`, §2.1.3 "Lag-length determination" (p. 504) and §2.2 "Multivariate models" (2026-08-05). What MSW pin down and the code matches: four methods (p=4, p=12, AIC 0≤p≤12, BIC 0≤p≤12); iterated criterion uses one-step SSR, direct criterion uses the h-step regression's own SSR; lag selection is recomputed at every rolling-forecast origin t; the bivariate VAR uses the same p for both regressors and the same four methods as the univariate case.

What MSW do *not* pin down: their only formula is a boxed one-liner, "Criterion = log(SSR) + penalty × (number of parameters)" — no detail on whether the sample size n behind SSR is held fixed across candidate p. That's precisely the gap [[statsmodels comparison]] closed via `trim_for_ic`, resolved by following `statsmodels`' convention since the paper itself is silent on it. One consequence worth keeping in mind: MSW write `log(SSR)`, the code uses `log(σ²) = log(SSR/n)` — these only rank candidate p identically once n is fixed across p (since `log(SSR) = log(n) + log(σ²)` and a p-independent constant doesn't move the arg-min). Before the trim fix this equivalence didn't hold; after it, it does — so the fix also makes the implementation consistent with MSW's literal formula, not just with statsmodels' engineering convention.
