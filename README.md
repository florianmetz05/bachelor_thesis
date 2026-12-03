# Comparing Direct and Iterated Forecasts for European Macroeconomic Time Series

Bachelor thesis, University of Konstanz. Extends Marcellino, Stock & Watson (2006) from the U.S. to a European panel. The thesis compares direct and iterated multi-step forecasts for 107 monthly macroeconomic series from 17 EU countries, using univariate AR models and bivariate VARs.

**Main result:** iterated forecasts are usually more accurate, but only by a small margin. In the univariate comparison the iterated forecast wins in 68.8% of cases (median MSFE ratio direct/iterated 1.007). In the bivariate VAR comparison it wins in 63.2% of cases (median ratio 1.017). Bond yields are the exception, where direct forecasts do slightly better. Unlike in MSW, BIC lag selection beats AIC.

![Median MSFE ratio of direct vs. iterated AR forecasts by variable group, lag rule and horizon, with bootstrap p-values](docs/msfe_heatmap.png)

*Median MSFE ratio of the direct relative to the iterated AR forecast (values > 1 favour iteration), with factor-bootstrap p-values in parentheses. Thesis Figure 1.*

## Data

Monthly FRED series for 17 EU countries (Austria, Belgium, Denmark, Finland, France, Germany, Greece, Ireland, Italy, Latvia, Lithuania, Luxembourg, Netherlands, Poland, Portugal, Spain, Sweden) in 8 variable groups: unemployment, CPI, bond yields, industrial production, retail trade, PPI, consumer confidence and exports. Samples end in December 2019 to exclude COVID. Each group uses the longest window that all of its countries share. Series with short histories or data problems are dropped (see `EXCLUDED_SERIES` in `src/data.py`).

## Method

- **Stationarity:** industrial production, PPI, retail trade and exports are logged. Each series is then tested individually with an ADF test (5% level, AIC lag choice) and differenced until stationary, at most twice.
- **Univariate models:** direct and iterated AR(p), estimated by OLS.
- **Bivariate models:** direct and iterated VAR(p) on 2000 randomly drawn pairs. The two series in a pair always come from different variable groups (MSW's cross-category rule). Each pair is evaluated with both series as the target.
- **Lag rules:** AIC, BIC, fixed p = 4, fixed p = 12.
- **Evaluation:** pseudo out-of-sample forecasts with a recursive (expanding) window starting at T₀ = 120 months. Horizons h = 3, 6, 12 and 24 months. Accuracy is measured by the MSFE ratio of direct to iterated forecasts.
- **Inference:** factor-model bootstrap (MSW §2.4) with B = 1000 replications, run for each variable group and lag rule. As in MSW, the VAR results are reported descriptively, without a bootstrap.

## Structure

```
├── main.py                 # full pipeline: data → AR and VAR comparison → bootstrap → figures
├── src/
│   ├── data.py             # FRED series codes, exclusions, download, stationarity
│   ├── models.py           # Direct/Iterated AR and VAR forecasters
│   ├── evaluation.py       # rolling MSFE comparison, factor bootstrap
│   ├── pairs.py            # random cross-category pair selection for the VARs
│   └── plots.py            # thesis figures
├── scripts/                # standalone helpers (see below)
├── latex_scripts/          # thesis, exposé and presentation (LaTeX)
├── pdfs/bib/               # bibliography
└── docs/                   # README figure
```

`data/` (downloaded CSVs) and `results/` (tables, caches, plots) are generated locally and not tracked.

**`scripts/`** contains standalone helpers, run from the project root:

- *Data:* `fred_tools.py` (FRED download and inspection)
- *Figures:* `ar_msfe_boxplot.py`, `var_msfe_boxplot.py`, `absolute_msfe_dumbbell.py`, `bootstrap_illustration.py`, `presentation_plots.py`
- *Validation:* `var_h1_identity_check.py` (direct and iterated VAR coincide at h = 1), `var_statsmodels_check.py` (iterated VAR against statsmodels), `verify_model_fixes.py` and `capture_model_snapshot.py` (regression checks for refactors), `factor_scaling_comparison.py` (covariance vs. correlation PCA in the bootstrap)
- *Side analyses:* `var_german_phillips.py` (German unemployment/CPI VAR), `bootstrap_exports.py` (bootstrap for the exports group alone)

## Usage

```bash
pip install -r requirements.txt
cp .env.example .env        # add your FRED API key
python src/data.py          # download series into data/
python main.py
```

The bootstrap takes several hours at B = 1000. After a first run, set `REUSE_BOOTSTRAP = True` in `main.py` to load the cached results instead.

## Reference

Marcellino, M., Stock, J. H. & Watson, M. W. (2006). A comparison of direct and iterated multistep AR methods for forecasting macroeconomic time series. *Journal of Econometrics*, 135(1–2), 499–526.

## License

MIT, see [LICENSE](LICENSE).
