whats the goal?
we want to know how a pausible dataset looks under the null that the iterated AR/VAR is the true data generating process.
that means the iterated AR/VAR model predicts the right value on average at any point in time

eg. when it knows y0, y1, y2, its prediction of y3 is unbiased (the guess is right on average)
this means that the iterated AR/VAR is correctly specified

some underlying process has to define y3 given y0, y1, y2
this process is called the true data generating process
we assume that y3 depends on its lags only in a linear fashion


if we want that to be true by construction, we might as well create the data using the iterated AR/VAR itself, since the value they produce is the same on average

if we simply take y0, y1, y2 to create y3
then take y1, y2, y3 to create y4

we assume that the iterated model guesses perfectly right every time, but that is not what we said.

we said that the **average** guess is right (unbiased)

so we need to add some kind of artificial noise to the guess y3

now this is where MSW assumes that the artificial noise is normally distributed

but my thesis avoids this assumption (fat tails or skews possible)

instead i take the actual errors that have been measured in the real data and reshuffle them to different yt's than before

the shuffling is not totally random across all time points and series, this is where the [[factor-model]] comes in