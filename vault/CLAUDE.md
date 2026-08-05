This vault holds companion notes for the bachelor thesis in `../` (direct vs. iterated AR forecasting, replicating [[MSW]] on European series). Start at [[thesis]] — it's the hub note with the research question and links to every key concept.

## Note types (tagged)

- `#pythonfile` — one note per source file (`data.py.md`, `models.py.md`, `main.py.md`), summarising what that file does at a glance.
- `#function` / `#class` — one note per function or class, named exactly after the Python identifier (e.g. `build_lagged_matrix.md`, `DirectForecaster.md`). Grep the identifier name to jump straight to `src/` or vice versa.
- Untagged notes — statistical/conceptual terms (`autoregressive model.md`, `MSFE ratio.md`, `differenced time series.md`) that multiple function notes link into, so the same concept isn't re-explained everywhere.

## Conventions to follow when adding notes

- Link liberally with `[[wikilinks]]` — that's how this vault is meant to be navigated, not via folders.
- Function/class notes follow the pattern: `input:` → processing steps → `output:`, with inputs/outputs linked to their concept notes.
- Keep notes short; the code is the source of truth, the note is a pointer plus the "why."

## Current state (as of 2026-08-04)

**Code.** Univariate and bivariate paths both implemented in `src/`:

- `data.py` — 8 FRED variable groups (unemployment, cpi, bond_yield, ip, retail, ppi, consumer_confidence, exports) across up to 17 EU countries, `EXCLUDED_SERIES`, [[make_stationary]] (majority-vote ADF per group, log-transform for `LOG_VAR_TYPES`).
- `models.py` — [[ARForecaster]] → [[DirectForecaster]]/[[IteratedForecaster]]; [[VARForecaster]] → [[DirectVARForecaster]]/[[IteratedVARForecaster]].
- `evaluation.py` — `run_comparison`/`run_comparison_multi` (univariate) and `run_comparison_var`/`run_comparison_var_multi` (pairs); [[factor bootstrap]] as `bootstrap_factor_msfe` and [[factor bootstrap VAR]] as `bootstrap_factor_msfe_var`.
- `pairs.py` — [[phillips_pairs]], `random_pairs()`, `align_pair()`, `build_pair_panels()`.
- `plots.py` — 6 figures (`plot_msfe_heatmap`, `plot_forecast_vs_actual`, `plot_horizon_scatter`, `plot_individual_ratios`, `plot_data_ranges`, `plot_lag_criterion_bars`).

**The VAR path is now in `main.py`** (wired 2026-08-05, was the open blocker). `RUN_UNIVARIATE` / `RUN_VAR` toggles run either half independently; `N_PAIRS` and `PAIR_SEED` sit next to `N_BOOT` as the knobs for the expensive run. Random pairs only — see [[main.py]] and [[cross-category rule]]. Still missing: VAR-specific plotting functions (deferred until after the run; the joblib caches make that safe).

**Results on disk.** `results/tables/` has the univariate MSFE tables (all four criteria), `factor_boot_pvalues.csv`, `combined_final.csv`, the FVA tables, and the two VAR check outputs. `results/bootstrap/` holds cached `.joblib` runs per variable group × criterion. `results/plots/` has 10 PNGs. All of this is from N_BOOT=100 — the final run will supersede it.

**Writing.** `latex_scripts/` has `expose.tex`, `presentation.tex`, `math_description.tex` — no `thesis.tex` yet. Bibliography at `pdfs/bib/references.bib`, sources in `pdfs/sources/`. Timeline in [[roadmap]]; formal submission requirements (exact title, deadlines, binding, 20-page limit, AI declaration) in [[abgabe formalia]] — read that before writing the title page. Layout, structure, citation style and the title-page template are in [[formale gestaltung]] — read that before setting up `thesis.tex`.

**Open decisions.**

- ~~Univariate `_trim_for_ic` gap~~ — resolved 2026-08-05, see the session log below and [[statsmodels comparison]].
- Direct VAR validation: resolved as far as it can be, see [[h=1 identity check]]; the residual gap goes in the thesis limitations.

**Not code, but worth noting:** local git initialised 2026-08-05 (first commit `7809535`); not yet pushed to GitHub. `data/`, `results/`, `venv/`, and downloaded PDFs are `.gitignore`d — regenerate rather than expect them in the repo. `FRED_API_KEY` moved from hardcoded to `.env` (see `.env.example`) in the same session.

**Stub notes** (intentional, not missing content): [[ADF test]], [[MSFE ratio]], [[horizon]], [[lag order]], [[median MSFE ratio]], [[rolling_forecast]]. Filling these in (mirroring [[build_lagged_matrix]] and [[make_stationary]] as templates) is an open task.

## Session log

### 2026-08-05 (later still) — OLS backend swapped to `np.linalg.lstsq`

Runtime optimisation, no methodological change. `sklearn.linear_model.LinearRegression(fit_intercept=False)` replaced throughout [[models.py]] by `_ols_fit` / `_ols_residuals` wrapping `np.linalg.lstsq`. Same LAPACK routine (gelsd), same solution — sklearn's per-call input validation was simply overhead on designs this small, paid 13× per rolling origin by `_select_lags`.

- **Verified bit-for-bit identical**: `scripts/capture_model_snapshot.py` (new) captures forecasts, errors, fitted coefficients and selected lag orders across 192 AR/VAR configurations on real data; before-vs-after diff gives max abs difference **0.000e+00** and **0 changes across 22080 lag-selection decisions**. It has a `--diff` mode, so reuse it before/after any future refactor.
- **Measured speedup** (sandbox hardware, ratios transfer): AR ~4.5×, VAR ~2× (the iterated VAR already called `lstsq` directly, so it had less to gain).
- Revised runtime estimate for the final run on Florian's M3, scaling from the measured 35 h univariate/N_BOOT=100 run: univariate ≈ 8 h, VAR ≈ 26 h at N_BOOT=100 — roughly 34 h total, down from ~85 h.
- sklearn is still required for PCA in the [[factor bootstrap]]; only the regression backend changed.

### 2026-08-05 (later) — VAR wired into `main.py`, git/GitHub set up

- **VAR pipeline in `main.py`.** `RUN_UNIVARIATE` / `RUN_VAR` toggles, `N_PAIRS` + `PAIR_SEED` next to `N_BOOT`. Random pairs only (Phillips pairs deliberately excluded — [[MSW]]'s design is a stratified random subsample with no economically-motivated subset; `scripts/var_german_phillips.py` keeps that cut separate). Writes `msfe_all_pairs_{criterion}.csv`, `combined_final_var.csv`, `factor_boot_pvalues_var.csv`, plus joblib caches. Details in [[main.py]]. Smoke-tested end-to-end at N_PAIRS=4/N_BOOT=3: ran clean, row counts exact (pairs × 2 targets × horizons × 4 criteria).
- **Open methodological point:** the VAR bootstrap puts all pairs in one PCA, because the [[cross-category rule]] means every pair spans two variable types and there is no type to group on. This departs from the univariate bootstrap's per-variable-type split and should be stated explicitly in the thesis methodology.
- **Lag-order note written up** — [[lag order]] was an empty stub, now covers the AR-vs-VAR penalty scaling (1 → N → N² parameters per added lag) and a direct comparison against MSW §2.1.3/§2.2 as read from the source PDF. Notable: MSW never specify whether the IC sample size is held fixed across candidate p, so the `trim_for_ic` convention fills a gap in the *paper*, not just in the code.
- **Version control.** Local git initialised and pushed to a private GitHub repo (`florianmetz05/bachelor_thesis`). `FRED_API_KEY` moved out of `src/data.py` *and* `scripts/fred_tools.py` (it was duplicated) into `.env` via python-dotenv; `.env.example` is the tracked template. `data/`, `results/`, `venv/`, `pdfs/sources|notes|output`, and LaTeX build artifacts are git-ignored.

### 2026-08-05 — univariate `_trim_for_ic` gap closed + three latent bugs

Closed the open lag-selection decision and fixed bugs found while auditing `src/`.

- **`_trim_for_ic` gap (the open decision above).** Trim logic extracted to a module-level `trim_for_ic(data, p, max_lag_search)` in `models.py` — it only drops leading rows, so the same function serves a 1-D series and a T×N panel. `ARForecaster._trim_for_ic` and `VARForecaster._trim_for_ic` now both delegate to it, and it is applied inside `DirectForecaster._aic` / `IteratedForecaster._aic`. AR and VAR lag selection finally follow the same statsmodels convention. Effect size in [[statsmodels comparison]]: 24% of full-sample cells change p, near-symmetric (mean p 5.13 → 5.20). **All univariate results on disk are now stale.**
- **`build_lagged_matrix` crashed at p=0** — `np.column_stack([])` raises `ValueError: need at least one array to concatenate`, so *every* AIC/BIC run died on the p=0 candidate. This has been broken since the 2026-08-02 session, when `_select_lags` started at p=0 to match the VAR path; the univariate tables on disk are from 24/25 June and predate it, which is why it went unnoticed — `main.py` could not have run since. Fixed with the same explicit p=0 branch `build_lagged_matrix_multi` already had.
- **`IteratedForecaster.predict` grew its window at p=0** — `window[:-1]` on an empty array is empty, so the concatenate produced a length-1 window and the *next* iteration's `np.dot` against the length-0 `coef_` failed. Only reachable for h>1 with p=0, i.e. exactly the case the two fixes above unlock. Guarded; the same guard added to `IteratedVARForecaster.predict` for symmetry (harmless there — `Phi_` is empty).
- **`_fit_factor_model` had no `n_factors` guard** — `PCA(n_components=k)` raises when k > min(T, N). `main.py` passes `min(4, len(group) - 1)`, which is safe for the current groups but not for a small one. Now clamped to `max(1, min(n_factors, T, N))`; the stale docstring claiming automatic reduction was corrected.
- Verified with `verify_fixes.py` (23 checks): p=0 design matrices agree between the AR and VAR builders, IC sample size is now constant across all p for both univariate models, all AIC/BIC × horizon combinations fit and predict, p=0 forecasts equal h × intercept, and the h=1 direct≡iterated identity still holds at ~1e-15 for AR and VAR.

### 2026-08-02 — VAR extension (bivariate direct vs. iterated)

Extended the univariate direct-vs-iterated framework to a bivariate VAR, following [[MSW]]'s own extension from AR to VAR:

- `src/pairs.py`: pair selection/alignment — [[phillips_pairs]] ((unemployment, CPI) per country, 14 pairs) and `random_pairs()` (~100 cross-variable-type pairs as a null baseline), plus `align_pair()`/`build_pair_panels()` to build calendar-aligned T×2 panels.
- `src/models.py`: [[VARForecaster]] base class plus [[DirectVARForecaster]] and [[IteratedVARForecaster]], mirroring `ARForecaster`/`DirectForecaster`/`IteratedForecaster` but operating on a T×N panel via `build_lagged_matrix_multi`.
- `src/evaluation.py`: `run_comparison_var` / `run_comparison_var_multi` (observed MSFE ratios per pair, both target directions) and `bootstrap_factor_msfe_var` (factor bootstrap extended to pairs — see [[factor bootstrap VAR]] for the three changes vs. the univariate version).
- Cross-checked lag-selection methodology against `statsmodels.tsa.vector_ar.var_model.VAR` (see [[statsmodels comparison]]); fixed an n_rows-shrinks-with-p bug in the VAR lag criterion (`_trim_for_ic`) that the univariate models still have, left unfixed there pending a decision.
- Documented the design rationale in [[var_model]] and the fit-time residual shape distinction in [[residual vector vs scalar]].
- Added `scripts/var_german_phillips.py`: runs the direct-vs-iterated VAR comparison on the German Phillips-curve pair (`germany_unemployment`, `germany_cpi`) across all four lag specs (AIC, BIC, p4, p12), both target directions, horizons 3/6/12/24 — observed MSFE ratios only, no bootstrap. Output: `results/tables/var_german_phillips.csv`.
- Bug fix in `src/models.py`: `predict_from_series()` (both `ARForecaster` and `VARForecaster`) sliced the last p observations with `y[-p:]`, which in Python/NumPy means "the full array" when p=0 instead of empty — crashed whenever AIC/BIC selected zero lags (hit while running the German Phillips-curve script). Fixed to `y[len(y)-p:]` in both classes.

### 2026-08-03 — statsmodels VAR cross-check (iterated forecast)

Added `scripts/var_statsmodels_check.py`: re-runs the German Phillips-curve iterated VAR comparison (same pair, criteria, horizons as `var_german_phillips.py`) with `statsmodels.tsa.vector_ar.var_model.VAR` doing lag selection, estimation, AND h-step forecasting directly, instead of [[IteratedVARForecaster]]. Per-forecast output and MSFE are compared row-by-row against the self-coded implementation across all 32 (criterion × target × horizon) combos.

- Result: perfectly identical — max forecast/error diff across all combos is ~8.9e-16 (floating-point noise only). Confirms [[statsmodels comparison]]'s conclusion empirically rather than just by source-reading.
- One statsmodels quirk found: `VARResults.forecast()` unconditionally does `coefs[0]`, which throws `IndexError` when `k_ar=0` (AIC/BIC selects zero lags — the same edge case behind the `predict_from_series` bug fix above). Worked around by special-casing p=0 to `np.tile(res.intercept, (horizon, 1))`, since with no lag terms the h-step forecast is just the repeated intercept — mathematically what `IteratedVARForecaster.predict()` already does when `Phi_` is empty.
- Output saved to `results/tables/var_statsmodels_check.csv`. As before, no statsmodels equivalent exists for the direct forecast, so [[DirectVARForecaster]] remains unchecked against an external library — this only validates the iterated side.

### 2026-08-04 — direct VAR validated at h=1

Closed the open validation gap on [[DirectVARForecaster]] the only way available: since statsmodels offers no direct-forecast variant, pin it against [[IteratedVARForecaster]] (already externally verified above) at the one horizon where the two are mathematically the same regression. Full reasoning in [[h=1 identity check]].

- `scripts/var_h1_identity_check.py`: German Phillips pair, both target directions × `fixed_lags` ∈ {1, 2, 4, 12} × 226 rolling origins. Lags must be *fixed* — the two classes use different lag criteria (single-equation `log σ²` vs system `log|Σ̂|`) and would otherwise select different p.
- Result: pass. Worst max |direct − iterated| = 1.8e-15 across all 8 combos, MSFE ratio exactly 1.000 everywhere. Covers both integration orders incidentally (`germany_unemployment` I(1), `germany_cpi` I(0)). Output: `results/tables/var_h1_identity_check.csv`.
- Remaining limitation for the thesis write-up: the iterated VAR is validated externally, the direct VAR only internally and only at h=1. The h>1 direct targets have no independent check.
