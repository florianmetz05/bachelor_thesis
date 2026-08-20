#note #tobeincluded

Not in `thesis.tex`. The $I(2)$ point at the end is the substantive one and is nowhere in the write-up: identical one-step forecasts produce a gap of 0.5 under $I(1)$ but 3.7 under $I(2)$, because the iterated level recovery double-accumulates. That is the mechanism behind any group-level split in the results, and [[formale gestaltung]] allows worked examples in the appendix.

Worked numeric examples of a 3-step-ahead forecast ($h=3$) with the [[IteratedForecaster]] and [[DirectForecaster]], for one $I(1)$ series and one $I(2)$ series. Both start from the same toy AR(1) coefficients so the only thing that differs between the two examples is the level-recovery step.

## I(1) example

Toy series $X_t$ (e.g. a price index), $I(1)$:

$X_{t-4}=100,\ X_{t-3}=102,\ X_{t-2}=101,\ X_{t-1}=104,\ X_t=106$

Transform to the [[differenced time series]] $y_t=\Delta X_t=X_t-X_{t-1}$:

$y_{t-3}=2,\quad y_{t-2}=-1,\quad y_{t-1}=3,\quad y_t=2$

Toy AR(1) fit on $y$: $\widehat\alpha=0.2$, $\widehat\phi=0.5$.

**Iterated** — one model, chained forward 3 times:

$\widehat y_{t+1\mid t}=0.2+0.5(2)=1.2$
$\widehat y_{t+2\mid t}=0.2+0.5(1.2)=0.8$
$\widehat y_{t+3\mid t}=0.2+0.5(0.8)=0.6$

Recover the level (I(1) case: $X_t+\sum_{i=1}^h \widehat y_{t+i\mid t}$):

$\widehat X^{I}_{t+3\mid t}=106+(1.2+0.8+0.6)=108.6$

**Direct** — single regression aimed straight at the 3-step target $y^3_{t+3}=X_{t+3}-X_t$. Toy coefficients $\widehat\beta=0.3$, $\widehat\rho=0.9$:

$\widehat y^{D,3}_{t+3}=0.3+0.9(2)=2.1$

Recover the level (I(1) case: $X_t+\widehat y^{D,h}_{t+h}$):

$\widehat X^{D}_{t+3\mid t}=106+2.1=108.1$

Gap: $108.6-108.1=0.5$.

## I(2) example

Toy series $X_t$, $I(2)$ (six points needed since the second difference eats two lags):

$X_{t-5}=100,\ X_{t-4}=102,\ X_{t-3}=105,\ X_{t-2}=109,\ X_{t-1}=113,\ X_t=119$

First differences $\Delta X_t$: $2,\ 3,\ 4,\ 4,\ 6$ (for $t-4,\dots,t$).

Second differences, the [[differenced time series]] actually modeled, $y_t=\Delta^2X_t=\Delta X_t-\Delta X_{t-1}$:

$y_{t-3}=1,\quad y_{t-2}=1,\quad y_{t-1}=0,\quad y_t=2$

Note $y_t=2$ again — same value as the I(1) example, on purpose, so the one-step forecasts below come out identical and the recovery formula is the only source of difference.

**Iterated** — same $\widehat\alpha=0.2$, $\widehat\phi=0.5$, so the one-step forecasts are identical to before: $1.2,\ 0.8,\ 0.6$.

Recover the level (I(2) case: $X_t+h\,\Delta X_t+\sum_{i=1}^h\sum_{j=1}^i \widehat y_{t+j\mid t}$ — the double sum compounds each one-step forecast more than once):

$i=1:\ 1.2\qquad i=2:\ 1.2+0.8=2.0\qquad i=3:\ 1.2+0.8+0.6=2.6$

Sum $=1.2+2.0+2.6=5.8$, drift term $h\,\Delta X_t=3(6)=18$:

$\widehat X^{I}_{t+3\mid t}=119+18+5.8=142.8$

**Direct** — target is now $y^3_{t+3}=X_{t+3}-X_t-3\,\Delta X_t$ (cumulative change net of the current drift). Same toy coefficients $\widehat\beta=0.3$, $\widehat\rho=0.9$, so $\widehat y^{D,3}_{t+3}=0.3+0.9(2)=2.1$ again.

Recover the level (I(2) case: $X_t+h\,\Delta X_t+\widehat y^{D,h}_{t+h}$):

$\widehat X^{D}_{t+3\mid t}=119+18+2.1=139.1$

Gap: $142.8-139.1=3.7$ — much larger than the $I(1)$ gap of $0.5$, even though both examples share identical one-step forecasts. The double-accumulation in the iterated $I(2)$ recovery amplifies one-step model error more than the single sum does for $I(1)$, which is the intuition for why more persistent/higher-order-integrated series (e.g. the bond yield) can show a bigger iterated-vs-direct split.

Related: [[IteratedForecaster]], [[DirectForecaster]], [[differenced time series]]
