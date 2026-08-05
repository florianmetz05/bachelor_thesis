for the [[time series]] we can compute the [[MSFE ratio]] and [[median MSFE ratio]] across countries for a specific [[lag order]] and [[horizon]].

a given MSFE ratio, eg 1.02, indicates relative performance of the [[IteratedForecaster]] vs the [[DirectForecaster]].  Our [[thesis]] asks not only if the direct model outperforms the iterated but also whether this outperformance is systematic (significant).

to test this, we need to determine the standard deviation of the MSFE ratio, which is unknown.

"The natural single-series test of equal predictive accuracy, that of Diebold and Mariano (1995), is not appropriate here: the statistic is computed across series, and series within a variable group move together because they respond to common shocks, so treating them as independent would overstate the precision of the median and make the test unreliable."

this is why we use the factor bootstrap to simulate the null hypothesis directly.

goal: simulate data that behaves just like the real data, except that the true [[DGP]] is the iterated model with the respective lag order.

for this data, the hypothesis is true by construction.

specifically interesting are cases where the median MSFE ration is high, eg. 1.05.
"In what % of cases would IteratedForecaster perform so poorly even when it is correctly specified"

Create fake data with following scheme: 

take the full [[differenced time series]] and fit the iterated model. This yields a the ß's of our [[autoregressive model]]

With these ß's, predict the entire series (in sample) and compare the predictions to the real values. This yields the errors the model made in each period.

The data gets simulated for each variable group and lag order, eg we create unemployment data for all EU series, forcing the true DGP to be a linear iterated model with 4 lags.

We now have multiple series of errors which are correlated across countries, eg. spike in german unemployment is likely to be at the same time as a french spike in unemployment.

When simulating the new data, we want this co-movement to be preserved. Thus we use a factor model: 

error = weight * common shock + idiosyncratic residual

for one country it would explain a part of the shock with some common shock. the strength with which this common shock influences the respective observation varies per country but is fixed over time.

reshuffling the common shocks across time:
we take the F's and rearrange them across time for all series at once.

reshuffling the idiosyncratic shocks across time:
we take the idiosyncratic residuals and shuffle them across time within a single series.
this part that is not captured by the factor model and therefore was caused by the countries individual fluctuation.

see code_notes.pdf for formulas and example.

bivariate extension: [[factor bootstrap VAR]]
