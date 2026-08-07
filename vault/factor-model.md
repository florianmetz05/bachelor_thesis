goal: dictate the way in which the residuals are reshuffled in the bootstrap

lets say the series y is the unemployment of germany
when the iterated model makes an error guessing y3 from y0, y1, y2

eg it guesses y3 = 10 but in reality y3 = 8

this can have 2 reasons

1. unemployment changed in all of the eu due to a shock (eg. ECB raises interest rate)
2. unemployment changed only in germany due to a shock (eg. a national change in laws of layoffs)

these can, of course, occur simultaneously. for example, the models guess of 0 would have been right, but the ECB and the german government made a decision that caused a 1% decrease in unemployment in the same month, leading to the value of 8.

lets say this occured in january 2000

if we were to simply reshuffle the entire residual (10-8  = 2) and put it somewhere else,
eg the reshuffling puts the +2 on top of the guess that the model made for the unemployment of france in january 2008, we ignore that half of the error was caused by an event that affected both german and french unemployment at that time point.

so we have a reshuffle where at each time point, france doing better than expected and germany doing worse than expected is just as likely as their series moving together

in reality they heavily correlate, so our fake data would look nothing like the real data. 