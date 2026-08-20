#tobeincluded

`thesis.tex` §3.5 currently states the bootstrap "will be limited to the univariate models", so none of this extension is written up — including the departure noted at the bottom of [[main.py]] (all pairs enter one PCA, since the [[cross-category rule]] leaves no variable type to group on).

the [[factor bootstrap]] applied to pairs. [[MSW]] only describe their bootstrap for the univariate case (Sec 2.4), so this extends their design.

same four steps, three changes:

1. null model per unit is a bivariate VAR(p*) ([[IteratedVARForecaster]]) instead of an AR(p*) → each pair contributes TWO residual columns to E. Column order is pair-major: pair k owns columns 2k, 2k+1.
2. **idiosyncratic reshuffle uses one shared time index PER PAIR**, applied to both of that pair's columns. The two VAR equations have contemporaneously correlated residuals — for a Phillips-curve pair that correlation *is* the relationship being tested — so shuffling the columns independently would simulate a null world where the pair's own shocks are unrelated. The shared cross-pair factor reshuffle (step A) is unchanged and still captures EU-wide co-movement.
3. DGP is `_simulate_var`, a vector recursion driven by the fitted `Phi_` matrices, instead of the scalar `_simulate_ar`.

p-value logic unchanged: fraction of bootstrap cross-pair medians below the observed median.
