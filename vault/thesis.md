Topic: Comparing Direct and Iterated Forecasts for European Macroeconomic Time Series
Research Question: Can direct autoregressive forecasts systematically outperform iterated autoregressive forecasts for European macroeconomic time series?
Reference Paper: [[MSW]]
Key Concepts: [[DirectForecaster]], [[IteratedForecaster]], [[make_stationary]], [[MSFE ratio]], [[factor bootstrap]]
Code: [[main.py]] (orchestration) → [[data.py]] → [[models.py]] → [[evaluation.py]] → [[plots.py]]

Ideas still missing from `thesis.tex` are tagged **#tobeincluded** across the vault (audited 2026-08-08 against the write-up as it then stood). Search the tag to get the full list; the largest cluster is everything VAR-side — [[var_model]], [[cross-category rule]], [[IteratedVARProcess]], [[factor bootstrap VAR]], [[AR vs VAR MSFE dispersion]], [[beyond bivariate VARs]] — since the thesis defines the VAR model but reports no VAR results.
