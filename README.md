# Comparing Direct and Iterated Forecasts for European Macroeconomic Time Series

Extension of Marcellino, Stock & Watson (2006) to a European panel. Compares direct and iterated AR forecasts across 7 macroeconomic variables, up to 17 EU countries, and five forecast horizons using pseudo-out-of-sample MSFE evaluation with a factor-model bootstrap significance test.

## Data

Monthly FRED series for up to 17 EU countries (Austria, Belgium, Denmark, Finland, France, Germany, Greece, Ireland, Italy, Latvia, Lithuania, Luxembourg, Netherlands, Poland, Portugal, Spain, Sweden) across 7 variable groups: unemployment, CPI, bond yields, industrial production, retail trade, PPI, consumer confidence. Some series are excluded per group due to short history or data quality — see `EXCLUDED_SERIES` in `src/data.py`.

## Method

- **Stationarity**: majority-vote ADF per variable group; I(1) series first-differenced
- **Models**: AR(p) by OLS, four lag specs: AIC, BIC, p=4, p=12
- **Horizons**: h = 1, 3, 6, 12, 24 months; T₀ = 120 months training window
- **Inference**: factor-model bootstrap (MSW §2.4), B = 200, run per variable group and criterion

## Structure

```
├── main.py              # pipeline
├── src/
│   ├── data.py          # FRED codes, exclusions, stationarity
│   ├── models.py        # DirectForecaster, IteratedForecaster
│   ├── evaluation.py    # MSFE comparison, factor bootstrap
│   └── plots.py         # all figures
├── data/processed/      # downloaded CSVs
├── results/             # tables, bootstrap cache, plots
└── slides/              # LaTeX presentation
```

## Usage

```bash
pip install -r requirements.txt
python main.py
```

Set `REUSE_BOOTSTRAP = True` in `main.py` to skip recomputing the bootstrap (takes hours or even days).

## Reference

Marcellino, Stock & Watson (2006). A comparison of direct and iterated multistep AR methods for forecasting macroeconomic time series. *Journal of Econometrics*, 135(1–2), 499–526.
