#tobeincluded — created 2026-08-19. Open until the bootstrap + POOS rerun is done.

## Why the rerun is needed

`ireland_cpi` and `latvia_consumer_confidence` were added to `EXCLUDED_SERIES` in `src/data.py` on 2026-08-19.

- **ireland_cpi** — FRED reports it quarterly (Feb/May/Aug/Nov) from 1967 to 1975, so 71 of the 636 months in the CPI window are missing. `fetch_all()` does `s.dropna()` and `make_stationary()` differences with `np.diff` on array position, not calendar date, so ~35 quarterly gaps were silently differenced as if they were one-month changes.
- **latvia_consumer_confidence** — 13 consecutive months missing, 2000-04 to 2001-04, with a level jump across the gap (−19.9 in 2000-03 → −5.9 in 2001-05). Same silent-differencing problem.

Both were the *binding* (shortest-effective) series in their group, so N, T and the p range all move for those two groups. Nothing else in the panel has gaps — verified across all 109 series against each group's own window.

## Only these two groups need rerunning

The factor bootstrap runs per `(variable group, criterion)` and caches to its own file, so the other six groups stay valid. Delete/recompute only:

```
results/bootstrap/factor_boot_cpi_{aic,bic,p4,p12}.joblib
results/bootstrap/factor_boot_consumer_confidence_{aic,bic,p4,p12}.joblib
```

The POOS evaluation for those two groups needs rerunning too (N drops by one each).

Note: anything pooled across all eight groups still changes, even though six groups' own numbers do not.

## Numbers in thesis.tex to re-verify against fresh output

Everything below was correct for the *old* run. Line numbers as of 2026-08-19.

### §5.1.1 Overall relative performance (~line 720)
- [ ] `34` of `128` rejections and `26.6\%`
- [ ] `89` of `128` with R̃ > 1 and `69.5\%`
- [ ] mean `1.011`, sd `0.0264`

Old values confirmed against `results/tables/factor_boot_pvalues.csv`: 34/128, 89/128, mean 1.0107, sd 0.0265 (pandas ddof=1).

### §5.1.2 By variable group (~line 730)
- [ ] "improvement of over 8\% in several cases" for CPI + unemployment — CPI composition changed
- [ ] group ordering in `fig:group_boxplots` (figure is sorted by group mean, so the bar order itself may change)

### §5.1.3 By lag order (~line 757)
- [ ] mean `1.003` for AR(4)
- [ ] "around 1\%" for p=12 and BIC
- [ ] that AIC is still the best-performing rule

### §5.1.4 By horizon (~line 783)
- [ ] `11/32` at h=6, `10/32` at h=12, `7/32` at h=24

Reworded 2026-08-19 to "no deterioration among the longer horizons" — the old wording claimed *relative reliability at long horizons*, which h=3 (6/32, the lowest of all four) contradicted. If the new counts are non-monotone in the same way, keep the scoped wording; do not reintroduce a comparison against short horizons.

### Table 1 `tab:groups` (~line 515)
- [ ] CPI row: `13 & 635 & 623 & 5--12`
- [ ] Consumer confidence row: `13 & 290 & 285 & 0--5`

These were recomputed analytically on 2026-08-19 from `series_dict.joblib` + `IteratedForecaster` under AIC (deterministic, no bootstrap involved), so they should already be right — but confirm against the actual run.

The other six rows were verified unchanged: unemployment `17 & 260 & 248 & 3--12`, retail `14 & 299 & 286 & 1--12`, bond yield `13 & 314 & 305 & 1--9`, exports `13 & 600 & 587 & 4--12`, IP `12 & 660 & 647 & 3--12`, PPI `12 & 456 & 443 & 1--12`.

### Appendix Table `tab:windows` (~line 1039)
- [ ] CPI `N = 13`, Consumer Confidence `N = 13`

Sample period and Months are unchanged for both — neither Ireland nor Latvia set its group's window boundary (Denmark sets CPI's 1967-01 start, Sweden sets consumer confidence's 1995-10 start).

### §2 Data (~line 136)
- [ ] `107 series` — already updated from 109

### Figures — regenerate automatically, just confirm they rebuilt
- [ ] `msfe_heatmap.png`, `msfe_group_boxplots.png`, `msfe_lag_boxplots.png`, `msfe_horizon_scatter.png`
- [ ] `data_availability_heatmap.png`, `data_ranges_cpi.png` — Ireland/Latvia should now render as excluded (light) cells

## Bivariate section — check separately

`msfe_all_pairs_*.csv` and the VAR figures are separate machinery (no factor bootstrap, per §3.5). But if `ireland_cpi` or `latvia_consumer_confidence` were drawn into any of the 2000 pairs, those pairs need excluding and probably redrawing. `PAIR_SEED = 42` fixes which pairs are drawn, so removing two series from the pool changes the draw.

- [ ] check whether either series appears in `results/cache/pairs.joblib`
- [ ] if yes: `64000` ratio count, median `1.017`, `63.3\%`, mean `1.043`, range `0.007`–`36.54`, IQR `0.043`→`0.212`, per-horizon medians `1.011/1.016/1.023/1.034`, share `65.9\%`→`60.8\%`, per-lag medians `1.021/1.028/1.014/1.007`

## Known issues deliberately NOT fixed

- **Bootstrap vs. real sample length.** Bootstrap series run at `min_len = min_i(T_i − p_i)`; the real POOS evaluation runs at each series' own `T_i`. Gap is 9–14 observations, driven by `max_i(p_i)` (one country selecting p=12 shortens every country's bootstrap series), not by any series being genuinely shorter. Measured effect on the median ratio by truncating real series by the gap: ±0.001–0.007 typically, worst case −0.033 (unemployment h=24, the shortest group at the longest horizon). Sign is inconsistent across cells, so it behaves as noise rather than directional bias, and most of it averages out over 1000 replications. Decision 2026-08-19: leave as is, do not disclose a direction if writing it up.
- **ADF fragility.** Dropping just the first 14 observations flips the integration order for 11 of 107 series, including 4 of 13 bond yields (I(1)→I(0), with ADF p-values swinging e.g. 0.675→0.011 for sweden). This is a reason *not* to perturb the sample definition. Relevant to the §5.1.2 bond-yield argument if it ever gets challenged.
- **Notation:** `eq:arp` indexes ε_t as the innovation *to* y_{t+1}, `eq:simulate` indexes e*_it contemporaneously with y*_t. Both individually standard, inconsistent with each other, no effect on code or results. Left alone.

See also [[planned changes in thesis.tex]], [[roadmap]], [[factor bootstrap]], [[lag order]].
