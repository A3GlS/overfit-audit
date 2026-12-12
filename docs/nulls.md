# Null markets and false-positive calibration

Use `overfit_audit.nulls` to generate synthetic per-period simple returns and
measure how often a procedure declares a discovery under a chosen null model.
Each generator returns an array of shape `(n_obs, n_assets)`, or `(n_obs,)`
for one asset. Pass an integer `seed` for repeatability or a NumPy `Generator`
to advance an existing random stream.

## Geometric Brownian motion

`gbm(n_obs, n_assets=1, mu=0.0, sigma=0.01, corr=None, seed=None)` draws
independent periods of correlated Gaussian log returns. With a unit time step,
the simple return for asset $j$ is

$$
R_{t,j} = \exp(\mu - \sigma^2/2 + \sigma Z_{t,j}) - 1.
$$

`mu` is the per-period drift and `sigma` is the nonnegative per-period
log-return volatility. The simple-return mean is $e^\mu-1$ and the variance is
$e^{2\mu}(e^{\sigma^2}-1)$. With the default drift, the expected simple return
is zero. `corr` is an optional positive semidefinite correlation matrix for
the Gaussian innovations $Z_t$, which are independent across assets when
`corr=None`. Simple-return correlations can differ from the correlations of
the Gaussian innovations.

## Student-t GARCH(1,1)

`garch11(n_obs, omega=1e-6, alpha=0.08, beta=0.9, df=5.0, seed=None)` draws
zero-mean returns with time-varying conditional variance. For independent
Student-t draws $U_t$ with `df` degrees of freedom, the formulas are

$$
Z_t = U_t \sqrt{(\mathrm{df}-2)/\mathrm{df}}, \qquad
R_t = \sqrt{h_t} Z_t, \qquad
h_t = \omega + \alpha R_{t-1}^2 + \beta h_{t-1}.
$$

The initial variance is $\omega/(1-\alpha-\beta)$. `omega` is the positive
variance intercept, `alpha` controls the response to the last squared return,
and `beta` controls the carryover of the last conditional variance. Both
coefficients are nonnegative and their sum must be below one so the
unconditional variance is finite. `df` must exceed two so the innovations can
be scaled to unit variance. The unbounded Student-t model can generate simple
returns below $-1$, especially with high volatility or heavy tails.

## Stationary block bootstrap

`block_bootstrap(returns, n_obs=None, mean_block=20.0, demean=True, seed=None)`
resamples rows jointly to preserve their contemporaneous cross-asset
relationships. `returns` is a finite, nonconstant series or matrix of returns
ordered from oldest to newest. The output length `n_obs` defaults to the source
length $T$. The first index $I_0$ is uniform over the source rows. At each later
step, draw a new uniform index with probability $1/\mathrm{mean\_block}$.
Otherwise advance to $(I_{t-1}+1)\bmod T$. `mean_block` must be at least one,
and a value of one gives independent row draws. Longer blocks retain more of
the source's serial structure, including volatility clustering. Circular
wraparound can join different market regimes if the source changes over time.

With `demean=True`, each source column is centered once before sampling,
$R^*_{t,j}=R_{I_t,j}-\overline R_j$. Each bootstrap replicate can have a
nonzero sample mean even though the expected mean across replicates is zero.

## Measuring false positives

`false_positive_rate(pipeline, generator, n_series=300, seed=0)` calls
`generator(rng)` for each replication and passes that sample to `pipeline`.
The pipeline returns a boolean recording whether it declared a discovery.
Include any search and selection performed by the actual procedure so the
calibration measures their contribution. The report contains the number of
hits $H$, the number of samples $M$, the rate $H/M$, and an exact two-sided
95% Clopper–Pearson interval. Its endpoints are the 2.5% quantile of
${\rm Beta}(H,M-H+1)$ and the 97.5% quantile of ${\rm Beta}(H+1,M-H)$,
using zero and one at the respective boundary counts.

```python
from overfit_audit.nulls import false_positive_rate, gbm
from overfit_audit.sharpe import probabilistic_sharpe_ratio

result = false_positive_rate(
    pipeline=lambda returns: probabilistic_sharpe_ratio(returns) > 0.95,
    generator=lambda rng: gbm(240, seed=rng),
    n_series=300,
    seed=73,
)
```

The interval assumes independent replications of the same discovery procedure
and reflects Monte Carlo uncertainty under the chosen null. Its relevance to
real returns depends on how closely the null models their properties.

## Same-shape random-trade null

When a market has positive drift, a plain test of $\bar{R} > 0$ or a
zero-drift synthetic null will call even a randomly timed long-only rule
"significant". The same-shape random-trade null answers a sharper question:
would trades with the exact same side, stop, target, holding limit, calendar
window, and transaction cost have performed as well if placed at random entry
bars on the **observed** price path?

### Bar rules (`simulate_trades`)

`simulate_trades(trades, high, low, close, cost=0.0)` evaluates each row of
`trades` (columns `entry`, `side`, `stop`, `target`, `max_bars`) against
equal-length finite positive price series satisfying
$\text{low}_t \le \text{close}_t \le \text{high}_t$. `entry` is either a
0-based bar position or a timestamp present in the price `DatetimeIndex` when
prices are pandas `Series`. A price `DatetimeIndex` must be strictly
increasing; duplicate or out-of-order timestamps raise `ValueError`, because
bar $i + 1$ must come after bar $i$. A missing value (`pd.NA`, `None`, `NaN`)
in `entry`, `side`, `stop` or `max_bars` raises `ValueError` naming the column
and row. In `target` only `NaN` means no target; `pd.NA` or `None` there
raises `ValueError`. Note that pandas turns `None` in a list of floats into
`NaN` before the library sees it, so `trades["target"] = [0.04, None, 0.04]`
means no target on row 1; only an object column keeps `None` (and is then
rejected).

For a trade entering at bar $i$ at price $e = \text{close}_i$, bars
$k = i + 1, \dots, i + \text{max\_bars}$ are scanned in order with stop
fraction $s > 0$ and optional target fraction $g > 0$ (or `NaN` for no target):

- **Long** (`side` is `1` or `"long"`): stop level $e(1 - s)$, triggered when
  $\text{low}_k \le e(1 - s)$; target level $e(1 + g)$, triggered when
  $\text{high}_k \ge e(1 + g)$.
- **Short** (`side` is `-1` or `"short"`): stop level $e(1 + s)$, triggered
  when $\text{high}_k \ge e(1 + s)$; target level $e(1 - g)$, triggered when
  $\text{low}_k \le e(1 - g)$.

On the first bar $k$ that reaches a barrier:

- If the stop is reached, the trade exits at the stop level with $R = -1$,
  **even when the same bar also reaches the target** (pessimistic
  tie-breaking).
- Otherwise, if the target is reached, the trade exits at the target level
  with $R = g / s$.
- If neither level is reached on bars $i + 1, \dots, i + \text{max\_bars}$,
  the trade exits at $\text{close}_{i + \text{max\_bars}}$ with

$$
R = \text{side} \cdot \frac{\text{close}_{i + \text{max\_bars}} / e - 1}{s}.
$$

Round-trip fractional transaction cost `cost` is deducted in $R$ units:

$$
R_{\text{net}} = R - \frac{\text{cost}}{s}.
$$

Any trade with $i + \text{max\_bars} > T - 1$ raises `ValueError` naming the
row.

### Candidate windows and Monte Carlo test (`draw_entries`, `random_trade_null`)

`draw_entries(trades, index, window="month", n_sims=1000, seed=None)` draws
one candidate entry bar $j$ per trade per simulation, uniformly and
independently, from all bars satisfying $j + \text{max\_bars} \le T - 1$ that
lie in the same window as the real entry:

- `window="month"`: same calendar year and month (requires a `DatetimeIndex`).
- positive integer `w`: same fixed block `entry // w` of `w` bars.
- `window="all"`: any bar with `max_bars` bars of room.

`random_trade_null(trades, high, low, close, window="month", statistic="mean_r", n_sims=1000, cost=0.0, seed=None)`
evaluates both the real trades (`observed`) and `n_sims` random-entry
histories (`null_values`) through the same `simulate_trades` bar rules.
Supported statistics are `"mean_r"` (mean $R$ per trade), `"total_r"` (sum of
$R$), and `"sharpe_r"` (mean divided by sample standard deviation with
`ddof=1`, returning `0.0` when the deviation is zero). The Monte Carlo
p-value and share of strictly better random histories are

$$
p = \frac{1 + \#\{\text{null} \ge \text{observed}\}}{n_{\text{sims}} + 1},
\qquad
\text{share\_better} = \frac{\#\{\text{null} > \text{observed}\}}{n_{\text{sims}}}.
$$

Draws are made, and statistics summed, in a fixed trade order (sorted by
entry bar, then holding limit, side, stop and target), so with the same `seed`
the result does not depend on the row order of `trades`.

A null value equal to `observed` up to floating-point rounding
(`numpy.isclose` with `rtol=1e-9`, `atol=1e-12`) is a tie: it counts in the
p-value and not in `share_better`. Without this, the same trades in another
row order can change the last bits of the mean and move the p-value.
`statistic="sharpe_r"` needs at least two trades; with one trade
`random_trade_null` raises `ValueError`.

```python
import numpy as np
import pandas as pd
from overfit_audit.nulls import gbm, random_trade_null

rng = np.random.default_rng(0)
dates = pd.date_range("2023-01-01", periods=365, freq="D")
close = pd.Series(100.0 * np.cumprod(1.0 + gbm(365, mu=0.002, sigma=0.015, seed=rng)), index=dates)
high = close * (1.0 + np.abs(rng.normal(0.0, 0.006, len(close))))
low = close * (1.0 - np.minimum(np.abs(rng.normal(0.0, 0.006, len(close))), 0.5))

trades = pd.DataFrame({
    "entry": dates[[10, 40, 75, 110, 150, 195, 240, 290]],
    "side": ["long"] * 8,
    "stop": [0.02] * 8,
    "target": [0.04] * 8,
    "max_bars": [10] * 8,
})
null = random_trade_null(trades, high, low, close, window="month", n_sims=1000, cost=0.001, seed=0)
print(null.observed, null.null_mean, null.p_value)
```

### Pitfalls

- **Fills at the barrier level**: exits fill exactly at the stop or target
  price, with no gap-through slippage. Include an allowance for slippage and
  fees in `cost`.
- **Same-bar stop/target ambiguity**: OHLC bars do not record intrabar order,
  so any bar touching both stop and target is scored pessimistically as a stop
  ($R = -1$). Because both observed and simulated trades use the same rule,
  the comparison remains like for like, though absolute levels can be lower
  than tick-level fills.
- **Independent draws**: `draw_entries` samples each trade's entry bar
  independently within its window. Simulated histories therefore ignore
  overlapping positions, maximum concurrent position limits, and signal
  clustering across trades.
- **Single-rule timing test**: this test asks whether entry timing beats
  chance for one trade history; it does not adjust for searching over many
  strategy variants. Combine it with `sharpe.deflated_sharpe_ratio`,
  `pbo.cscv`, or `bootstrap.spa` when selecting among many rules.

## References

- Aronson, D. R. (2006). *Evidence-Based Technical Analysis: Applying the
  Scientific Method and Statistical Inference to Trading Signals*. John Wiley
  & Sons.
- Black, F. and Scholes, M. (1973). The pricing of options and corporate
  liabilities. *Journal of Political Economy*, 81(3), 637–654.
- Bollerslev, T. (1986). Generalized autoregressive conditional
  heteroskedasticity. *Journal of Econometrics*, 31(3), 307–327.
- Bollerslev, T. (1987). A conditionally heteroskedastic time series model for
  speculative prices and rates of return. *Review of Economics and
  Statistics*, 69(3), 542–547.
- Clopper, C. J. and Pearson, E. S. (1934). The use of confidence or fiducial
  limits illustrated in the case of the binomial. *Biometrika*, 26(4), 404–413.
- Masters, T. (2020). *Permutation and Randomization Tests for Trading System
  Development: Algorithms in C++*. Independently Published.
- Politis, D. N. and Romano, J. P. (1994). The stationary bootstrap.
  *Journal of the American Statistical Association*, 89(428), 1303–1313.
