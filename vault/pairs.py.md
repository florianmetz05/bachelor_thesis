#pythonfile

pair selection + alignment for the bivariate VAR runs. Selection rules and their justification live in [[var_model]].

- `phillips_pairs()`: (unemployment, CPI) per country → 14 pairs (latvia/lithuania/poland CPI are in `EXCLUDED_SERIES`).
- `random_pairs(available, n_pairs, seed)`: ~100 distinct pairs, rejection-sampled so the two series never share a variable type — [[MSW]]'s [[cross-category rule]]. Cross-country and same-country both allowed. `seed` fixes *which* pairs are drawn, so a rerun evaluates the identical set.
- `align_pair()`: #tobeincluded — the alignment convention is a methodological choice not stated in `thesis.tex`: **d is reused, not re-tested**, so a series keeps one integration order thesis-wide even when it enters a pair whose sample window differs from its own variable group's. Builds the T×2 panel. Two-step alignment — (1) intersect the two RAW date ranges (the per-variable-type windows from [[main.py]] align countries within a type, not types within a pair), (2) apply the log transform + each series' own d from [[make_stationary]], then trim the front so both differenced arrays start on the same date. d is reused, not re-tested, so a series keeps one integration order thesis-wide.
- `build_pair_panels()`: assembles all pairs into `{pair_name: {Y, dates, names, integration_orders}}`, keyed `series_i__series_j`.
