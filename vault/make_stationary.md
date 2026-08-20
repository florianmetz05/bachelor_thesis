#function

#tobeincluded — the **log transform** is missing from `thesis.tex`. `LOG_VAR_TYPES = {ip, ppi, retail, exports}` are logged before differencing, so for four of the eight variable groups the modelled series is $\Delta^d \ln X_t$ and the reported MSFEs are in log units. §3.3 defines $y_t = \Delta^d X_t$ with no mention of this, and the Data section does not list it either.

Note also that the "majority-vote ADF per group" claim in [[CLAUDE.md]] is stale — the code tests each series individually, which is what `thesis.tex` §3.3 now says.

input: [[time series]]

performs [[ADF test]]
if significantly not stationary at 5% level
-> differences the series
repeat
until series is stationary (maximum order of integration: 2)

output: [[differenced time series]]
