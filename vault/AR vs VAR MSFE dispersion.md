#tobeincluded

Nothing in this note is in `thesis.tex` — the Results section reports univariate findings only, and no VAR result appears anywhere.

Notes from a Claude conversation (2026-08-08) comparing [[MSFE ratio]] dispersion between the univariate AR and bivariate [[VARForecaster]] results, across the four [[lag order]] specifications (AIC, BIC, p=4, p=12).

## Summary stats

VAR (`results/tables/msfe_all_pairs_{criterion}.csv`, n=1600 per criterion — pairs × target × horizon):

| Criterion | Median | Mean | Std | Min | Max |
|---|---|---|---|---|---|
| AIC | 1.021 | 1.076 | 0.529 | 0.016 | 12.165 |
| BIC | 1.007 | 1.021 | 0.278 | 0.015 | 7.628 |
| p=4 | 1.015 | 1.031 | 0.283 | 0.024 | 7.180 |
| p=12 | 1.027 | 1.070 | 0.328 | 0.016 | 8.886 |

Min ratio is the same pair at every criterion: `portugal_ip__greece_ppi`, target `greece_ppi`, h=24.

AR (`results/tables/msfe_all_series_{criterion}.csv`, n=436 per criterion — series × horizon):

| Criterion | Std |
|---|---|
| AIC | 0.109 |
| BIC | 0.113 |
| p=4 | 0.080 |
| p=12 | 0.130 |

## Key finding: VAR ratios are 2.5–5x more dispersed than AR

Ratio of VAR/AR std: AIC 4.8x, BIC 2.4x, p=4 3.5x, p=12 2.5x. Visible directly in the boxplots (outliers to ~12 for VAR vs ~2.2 for AR).

Criterion ranking also flips between the two model types: for AR, p=4 is tightest and p=12 loosest; for VAR, BIC is tightest and **AIC** is loosest by a wide margin (nearly 2x the next-highest). Read as: AIC picks longer lags than BIC/p=4, and more parameters relative to sample size (worse in the multivariate case, since a VAR(p) has $N^2p$ coefficients vs $p$ for a univariate AR) means more estimation variance, so the ratio spreads out more.

## Boxplot scripts (quick, not part of main pipeline)

- `scripts/var_msfe_boxplot.py` → `results/plots/var_msfe_boxplot.png`
- `scripts/ar_msfe_boxplot.py` → `results/plots/ar_msfe_boxplot.png`

Both read the `msfe_all_{pairs,series}_{criterion}.csv` tables directly and plot one box per criterion.

## Cross-check against [[MSW]]

MSW doesn't state this univariate-vs-bivariate dispersion comparison explicitly in the text. But their own tables show the same widening: comparing Table 1 (univariate) to Table 5 (bivariate VAR), 10th–90th percentile spread at h=24 is wider for every lag method in the bivariate case:

| Lag method | AR 10th–90th (spread) | VAR 10th–90th (spread) |
|---|---|---|
| p=4 | 0.85–1.23 (0.38) | 0.82–1.37 (0.55) |
| BIC | 0.88–1.20 (0.32) | 0.79–1.31 (0.52) |
| AIC | 0.91–1.29 (0.38) | 0.87–1.47 (0.60) |

Their closest textual explanation (section 4, re: direct vs iterated, not AR vs VAR specifically): "the robustness of the direct estimator is outweighed by its larger variance." Same logic extends to explain our AR-vs-VAR gap — more estimated parameters, more estimation variance, wider MSFE-ratio distribution.
