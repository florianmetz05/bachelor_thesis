#function 

input: [[time series]]

performs [[ADF test]]
if significantly not stationary at 5% level
-> differences the series
repeat
until series is stationary (maximum order of integration: 2)

output: [[differenced time series]]
