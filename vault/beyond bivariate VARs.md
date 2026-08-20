#tobeincluded

Outlook / future-work note: why the comparison stops at bivariate [[VARForecaster]] models, and what evaluating relative accuracy on wider systems would add. Nothing here is in `thesis.tex` — the thesis currently says only "The comparisons were limited to bivariate VAR(p) models, as in MSW."

## Bivariate is the unusual choice, not the default

Two series is a tractability device, not a natural system size. [[MSW]] use it because they want a population-average claim across a stratified random subsample (28,730 possible pairs from 170 series), and this thesis inherits that design via the [[cross-category rule]]. Standard macro practice is wider:

- The canonical small monetary VAR is **three** variables: output, prices, a policy rate.
- Sims (1980), *Macroeconomics and Reality*, used **six**.
- The monetary-policy VAR literature (Christiano–Eichenbaum–Evans and successors) typically runs **six to nine**, because identifying a policy shock requires the system to plausibly span the central bank's information set.

## Why it does not simply scale

The binding constraint is the parameter count already worked out in [[lag order]]: a VAR($p$) system has $N(Np+1)$ coefficients, so the cost of one added lag scales $1 \to N \to N^2$ going AR → direct VAR → iterated VAR. At $N=7$, $p=12$ that is 595 parameters against roughly 300 monthly observations — hopeless under plain OLS. Two established responses:

- **Bayesian shrinkage** — Minnesota-prior VARs (Litterman; Doan–Litterman–Sims), extended by Bańbura, Giannone and Reichlin (2010) to systems of 100+ variables by tightening the prior as $N$ grows.
- **Dimension reduction** — factor-augmented VARs (Bernanke, Boivin and Eliasz 2005), which compress many series into a few principal components and put those into a small VAR. Note this is the same factor machinery already used in the [[factor bootstrap]], applied to the forecasting model instead of to the null.

## Why it is the natural next test for *this* research question

The direct/iterated ranking turns on the bias–variance tradeoff, and $N$ moves the variance side asymmetrically:

- iterated VAR parameters grow as $N^2$ (it must model every series' dynamics to iterate forward),
- direct VAR parameters grow as $N$ (one equation, the partner series only ever enters as a regressor).

So as $N$ rises the iterated method's efficiency advantage should erode faster than the direct method's, pushing $\mathcal{R}$ downward. The results in [[AR vs VAR MSFE dispersion]] are the first step of exactly that pattern: MSFE-ratio dispersion is 2.5–5× wider for bivariate VAR than for univariate AR, worst under AIC (std 0.53 vs 0.11), which is the criterion that selects the longest lags.

**The testable claim:** if the mechanism is estimation variance, a trivariate run should widen the dispersion further and shift the median ratio toward the direct method, monotonically in $N$. Under plain OLS this would eventually hit the same wall the shrinkage literature exists to solve — which is itself the finding, and bounds how far the MSW design can be pushed without changing estimator.

## Caveats before writing this up

- The claim about $N$ is a prediction, not a result — nothing beyond $N=2$ has been run.
- Widening $N$ interacts with the [[cross-category rule]]: with three or more series the "never pair two of the same type" restriction needs restating as a rule about the composition of a set, not a pair.
- Sample length becomes binding faster than parameter count for the shorter groups (see the $T_i$ column in the thesis bootstrap table — consumer confidence has 277 observations).

Related: [[var_model]], [[lag order]], [[AR vs VAR MSFE dispersion]], [[factor bootstrap VAR]], [[roadmap]]
