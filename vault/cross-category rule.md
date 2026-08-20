#tobeincluded

Pair selection is not described in `thesis.tex` at all — the VAR subsection defines the model but never says which pairs are formed or why.

[[MSW]]'s one structural restriction on pair selection: bivariate VAR pairs are always drawn ACROSS series categories, never within — two series of the same kind are never paired.

Implemented in `random_pairs()` ([[pairs.py]]) as a rejection-sampling filter:

```python
if var_type_of(a) == var_type_of(b):
    continue        # MSW cross-category rule
```

Only the variable *type* is restricted. Same-country pairs are allowed (e.g. german_cpi + german_unemployment), and so are cross-country ones.

**Why exclude same-type pairs:** EU series of the same type — French CPI vs. German CPI, say — are mechanically near-identical through shared monetary policy and harmonised HICP methodology. Those are near-duplicate pairs, not "no relationship" pairs. Including them would distort the random baseline (a VAR looks informative when it's really just seeing the same series twice) and risks near-collinear regressor matrices.

**Verified 2026-08-05** against the actual data — `random_pairs(available, n_pairs=100, seed=42)` gives 100 pairs with 0 same-variable-type, 0 duplicates, 0 self-pairs, and 4 same-country pairs (allowed). Most common type combos: (cpi, unemployment) ×9, (bond_yield, ppi) ×8, (exports, retail) ×6.

Note this rule is what makes the VAR [[factor bootstrap VAR]] unable to group by variable type the way the univariate [[factor bootstrap]] does: every pair spans two types by construction, so there is no type to group on and all pairs enter one PCA together. See [[main.py]].
