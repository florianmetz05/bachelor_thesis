#concept

#tobeincluded — one methodological point here is thesis-relevant rather than code-internal: the two VAR forecasters use *different* lag criteria, the iterated a system criterion $\log|\widehat\Sigma|$ and the direct a single-equation $\log\widehat\sigma^2$. `thesis.tex` presents one AIC/BIC formula for both methods, which does not hold in the bivariate case. The rest of this note is implementation detail and can stay out.

why [[IteratedVARForecaster]]'s `fit()` residual is a T×2 matrix but [[DirectVARForecaster]]'s is a single column — and why neither affects the final scored error.

**what this residual is actually FOR — it's internal machinery, never a scored quantity:**
- both models: feeds `_aic()`, i.e. picking the lag order p via AIC/BIC. That's it for [[DirectVARForecaster]] — its residual is never touched anywhere else in the code.
- [[IteratedVARForecaster]] only: ALSO reused a second time, in [[factor bootstrap VAR]] — `bootstrap_factor_msfe_var` re-extracts the T×2 residual from the null fit (separately from the AIC/BIC calls) to build the factor model (common + idiosyncratic shocks) the whole bootstrap simulates from. So Iterated's vector residual has two jobs, Direct's has one.

**two different "residuals", easy to conflate:**
1. fit-time, one-step, in-sample — internal only, used for AIC/BIC (both models) and the bootstrap DGP (Iterated only). Shape depends on how many equations were estimated.
2. final scored h-step error (`actual - forecast` in [[rolling_forecast]]) — ALWAYS scalar, target column only, same for both models. This is the only residual that ever reaches an MSFE table or a plot.

**why fit-time differs:**
- Iterated estimates the one-step SYSTEM in one `lstsq(X, Y_out)` call, `Y_out` is T×2 (both series). Jointly fitting 2 equations necessarily produces 2 residual columns — not a choice, just what "residual" means for a 2-equation fit. Needed because the recursion has to predict BOTH series at every intermediate step (predicting u 2 steps out needs a predicted π 1 step out as input) — see [[VARForecaster]].
- Direct only ever estimates ONE equation (`_build_target` builds the target column's h-step value only). One equation fit → one residual column. No π-equation is ever built, so there's nothing to have a second column of.

**toy example** (u=unemployment, π=inflation, p=1, h=2):
Iterated fit residual table: 5 dates × 2 cols (e_u, e_π) — byproduct of estimating both equations at once.
Direct fit residual table: 4 dates × 1 col (e_u only).
Both models still only ever report one number at evaluation: `û_{t+7} - actual u_{t+7}`.

the fit-time vector residual is what feeds [[IteratedVARForecaster]]'s `log|Σ̂|` criterion (vs Direct's `log(σ̂²)`) and what [[factor bootstrap VAR]] reshuffles pair-wise — it never appears in the scored forecast error itself.
