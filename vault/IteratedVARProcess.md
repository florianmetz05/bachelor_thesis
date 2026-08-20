#tobeincluded

`thesis.tex` has the iterated/direct forecast equations for the AR case only (§3.4). The VAR analogues below — the $h$-step recursion, the level-recovery cases for $N>1$, and the direct-VAR contrast in Section 9 — have no counterpart in the thesis, which defines the VAR model but never states how a forecast is produced from it.

Living note — general (non-numeric) notation for the rolling iterated-VAR forecast pipeline, written as LaTeX blocks to drop into [[expose]] once the write-up reaches the VAR section. Mirrors the univariate iterated-AR notation already there (`eq:arp`, `eq:iter`), generalized to $N$ series. Code side: [[VARForecaster]] / [[IteratedVARForecaster]] / [[build_lagged_matrix_multi]] / [[rolling_forecast]] / [[n_train]] / [[horizon]] / [[MSFE ratio]].

Kept up to date as the conversation with Claude progresses — covers the full pipeline through MSFE as of 2026-08-03.

## 1. Series, target, and the VAR(p)

```latex
% N-variate system, stationarity-transformed (analogue of y_t = \Delta^d X_t in eq:arp)
\mathbf{Y}_t \in \mathbb{R}^N, \qquad t = 0, \dots, T-1

\mathbf{Y}_t = \mathbf{c} + \sum_{i=1}^{p} \Phi_i \, \mathbf{Y}_{t-i} + \boldsymbol{\varepsilon}_t,
\qquad \mathbf{c} \in \mathbb{R}^N, \ \Phi_i \in \mathbb{R}^{N \times N},
\label{eq:varp}
```

Target series is the component $k$ of $\mathbf{Y}_t$ (`target_index` in code); the remaining components are auxiliary.

## 2. Training window ([[n_train]])

```latex
% expanding-window origin t^\ast \geq n_{\text{train}}; training sample uses all
% observations up to and including t^\ast
\{\mathbf{Y}_0, \dots, \mathbf{Y}_{t^\ast}\}, \qquad t^\ast + 1 \text{ observations available for fitting}
```

## 3. Design matrix ([[build_lagged_matrix_multi]])

```latex
% one row per usable time index s = p-1, \dots, t^\ast - 1
\mathbf{x}_s = \big(1,\ \mathbf{Y}_s^\top,\ \mathbf{Y}_{s-1}^\top,\ \dots,\ \mathbf{Y}_{s-p+1}^\top\big)^\top
\in \mathbb{R}^{Np+1},
\qquad
\mathbf{y}^{\text{out}}_s = \mathbf{Y}_{s+1} \in \mathbb{R}^N

% stacked over all usable s within the training window
\mathbf{X} \in \mathbb{R}^{m \times (Np+1)}, \qquad
\mathbf{Y}_{\text{out}} \in \mathbb{R}^{m \times N}, \qquad
m = t^\ast - p + 1
```

Note the target is always $\mathbf{Y}_{s+1}$ — **one step ahead**, regardless of the eventual forecast horizon $h$. This is what makes the model "iterated": a single one-step system is estimated once, then chained forward $h$ times (Section 6). [[DirectVARForecaster]] instead sets the target to $\mathbf{Y}_{s+h}$ and fits a separate model per horizon — that's the contrast.

## 4. OLS estimation

```latex
% multivariate OLS: N equations sharing the same design matrix X, solved jointly
\mathbf{Y}_{\text{out}} = \mathbf{X} B + \mathbf{E}, \qquad B \in \mathbb{R}^{(Np+1)\times N}

% closed-form / normal-equation solution (equivalently one np.linalg.lstsq call,
% which is numerically preferable to inverting X^\top X directly)
\widehat{B} = (\mathbf{X}^\top \mathbf{X})^{-1} \mathbf{X}^\top \mathbf{Y}_{\text{out}}

% column n of \widehat{B} is exactly the OLS estimate of the n-th equation alone,
% i.e. N separate univariate regressions that happen to share X:
\widehat{B}_{\cdot, n} = (\mathbf{X}^\top \mathbf{X})^{-1} \mathbf{X}^\top \mathbf{Y}_{\text{out}, \cdot, n},
\qquad n = 1, \dots, N

% residuals, m x N
\widehat{\mathbf{E}} = \mathbf{Y}_{\text{out}} - \mathbf{X}\widehat{B}
```

## 5. Recovering $\widehat{\mathbf{c}}$ and $\widehat{\Phi}_i$ from $\widehat{B}$

```latex
% row 0 of B is the intercept; the p blocks of N rows that follow are the lag
% coefficients, each transposed so that rows = equation (target), columns = source series
\widehat{\mathbf{c}} = \widehat{B}_{0, \cdot}^\top \in \mathbb{R}^N

\widehat{\Phi}_i = \big(\widehat{B}_{1 + (i-1)N : 1 + iN,\ \cdot}\big)^\top \in \mathbb{R}^{N\times N},
\qquad i = 1, \dots, p
```

**What the regression yields, in words:** a fitted one-step VAR system — $\widehat{\mathbf{c}}$ (the unconditional drift) plus $p$ transition matrices $\widehat{\Phi}_i$. Entry $(\widehat{\Phi}_i)_{k,l}$ is the effect of a one-unit change in series $l$ at lag $i$ on the one-step-ahead forecast of series $k$; off-diagonal entries are exactly the cross-series feedback a univariate AR cannot capture. Together $(\widehat{\mathbf{c}}, \widehat{\Phi}_1,\dots,\widehat{\Phi}_p)$ is the complete one-step map used to drive the recursion in Section 6 — nothing else from the regression is needed for forecasting (residuals $\widehat{\mathbf{E}}$ feed [[AIC]]/model-selection diagnostics only, not the forecast recursion itself).

## 6. Iterated $h$-step forecast ([[horizon]], [[IteratedVARForecaster]])

```latex
% chain the one-step VAR forward from origin t^\ast, feeding forecasts back in
% once realized values run out (analogue of eq:iter)
\widehat{\mathbf{Y}}_{t^\ast + j \mid t^\ast}
= \widehat{\mathbf{c}} + \sum_{i=1}^{p} \widehat{\Phi}_i \, \widehat{\mathbf{Y}}_{t^\ast+j-i \mid t^\ast},
\qquad \widehat{\mathbf{Y}}_{s \mid t^\ast} = \mathbf{Y}_s \text{ for } s \leq t^\ast,
\qquad j = 1, \dots, h

% h-step-ahead forecast of the target component
\widehat{Y}^{(k)}_{t^\ast+h \mid t^\ast} = \big[\widehat{\mathbf{Y}}_{t^\ast+h \mid t^\ast}\big]_k
```

Component-wise, each step of the chain is an ordinary matrix–vector product plus a vector sum — worth writing out explicitly once since it's easy to lose the matrix shapes in the compact $\sum_i \Phi_i \mathbf{Y}$ notation:

```latex
\widehat{\mathbf{Y}}_{t^\ast+j\mid t^\ast}
= \underbrace{\begin{pmatrix} \widehat c_1 \\ \vdots \\ \widehat c_N \end{pmatrix}}_{\widehat{\mathbf{c}}}
+ \underbrace{\begin{pmatrix} \widehat\phi^{(1)}_{11} & \cdots & \widehat\phi^{(1)}_{1N} \\ \vdots & \ddots & \vdots \\ \widehat\phi^{(1)}_{N1} & \cdots & \widehat\phi^{(1)}_{NN}\end{pmatrix}}_{\widehat\Phi_1}
\underbrace{\begin{pmatrix} \widehat Y^{(1)}_{t^\ast+j-1\mid t^\ast} \\ \vdots \\ \widehat Y^{(N)}_{t^\ast+j-1\mid t^\ast} \end{pmatrix}}_{\widehat{\mathbf{Y}}_{t^\ast+j-1\mid t^\ast}}
+ \ \cdots\ +\
\widehat\Phi_p\, \widehat{\mathbf{Y}}_{t^\ast+j-p\mid t^\ast}
```

Level recovery by order of integration $d$ (componentwise accumulation, generalizing the $I(0)/I(1)/I(2)$ cases already in `eq:iter`'s surrounding text) is not yet worked out for $N>1$ in general — current toy example is $I(0)$ only, so $\widehat{X}^{(k)}_{t^\ast+h\mid t^\ast} = \widehat{Y}^{(k)}_{t^\ast+h\mid t^\ast}$. Revisit once a non-stationary pair is run.

## 7. Rolling / expanding window ([[rolling_forecast]])

```latex
% re-fit from scratch at every origin t^\ast in the evaluation range, refitting on
% \{Y_0,\dots,Y_{t^\ast}\} each time (window grows, never slides/truncates)
t^\ast = n_{\text{train}}, \dots, T-h-1
```

**Indexing convention:** results are indexed by the forecast **origin** $t^\ast$, not by the predicted time $t^\ast+h$. Verified consistent across the codebase — both `rolling_forecast` implementations (`ARForecaster`, `VARForecaster`) write the loop variable into the `t` column, and the only consumer that needs the target time (`plots.py`) converts explicitly via `t_vals = t_orig + horizon`.

## 8. Forecast error and MSFE ([[MSFE ratio]])

Sign convention follows the code (`models.py`, `rolling_forecast`): **actual minus forecast**, so a positive $e$ means the forecast undershot. Squaring makes this irrelevant for MSFE, but it matters when reading the per-origin error column.

```latex
e_{t^\ast} = X^{(k)}_{t^\ast+h} - \widehat{X}^{(k)}_{t^\ast+h \mid t^\ast}

\mathrm{MSFE} = \frac{1}{T-h-n_{\text{train}}} \sum_{t^\ast = n_{\text{train}}}^{T-h-1} e_{t^\ast}^2
```

Only the target component $k$ is scored — the auxiliary components of $\widehat{\mathbf{Y}}$ are computed by the recursion but discarded. Scoring the other series means re-running the whole loop with $k$ swapped (see `evaluation.py`, `for target_index in (0, 1)`).

**Redundancy worth flagging:** for the *iterated* model the second pass re-estimates an identical system — $\widehat{B}$ does not depend on $k$ at all (Section 4), only the column read off at the end does. Both series could be scored from one pass. Blockers to actually doing this: `predict()` returns a scalar with $k$ baked in; `integration_order` is a single per-target attribute (the two series may have different $d$); `rolling_forecast` builds its level anchors from one column. For the *direct* model the two passes are genuinely necessary, since $k$ enters the regression itself — so fixing only the iterated side makes the two class APIs asymmetric.

## 9. Contrast: direct method ([[DirectVARForecaster]])

Easy point to trip on, so spelled out explicitly: the direct method's training pairs *do* target $t+h$ directly — this is the one place the "shift the target forward" intuition is correct, but it belongs to the direct model, not the iterated one.

```latex
% direct: same regressor row as the iterated case, but target is shifted by h,
% and only the target component k is regressed (not the full N-vector) —
% no iteration is ever needed, so a forecast of the auxiliary series is never required
\mathbf{x}_s = \big(1,\ \mathbf{Y}_s^\top, \dots, \mathbf{Y}_{s-p+1}^\top\big)^\top,
\qquad
y^{(k),h}_{s+h} = \big[\mathbf{Y}_{s+h}\big]_k

y^{(k),h}_{s+h} = \beta_0 + \sum_{i=1}^{p} \boldsymbol{\rho}_i^\top \mathbf{Y}_{s-i+1} + \varepsilon_{s+h}
```

Two axes of difference from Sections 3 and 6, both worth stating plainly:

1. **Target horizon in the training pairs:** iterated always uses $s+1$; direct uses $s+h$ and must be refit separately for every $h$ of interest.
2. **Number of equations estimated:** iterated fits all $N$ equations jointly (it needs a forecast of *every* series to feed the next iteration step); direct fits a single equation for the target component only (auxiliary series' lags are regressors, never something direct needs to forecast).
