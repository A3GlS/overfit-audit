# overfit-audit roadmap

Version `0.2.0` covers the deflated Sharpe ratio and related Sharpe statistics, effective trial counts,
probability of backtest overfitting (CSCV), White's Reality Check, Hansen's SPA, Romano-Wolf StepM,
purged walk-forward and combinatorial purged cross-validation, look-ahead checks, null models and a
same-shape random-trade null, a one-call `audit()` report, an experimental Freqtrade reader and a
Claude Code plugin.

## Possible future work

- Lower peak memory in the stationary bootstrap for long histories.
- Read-only adapters for other backtesting tools' saved results.
- More worked examples and plots in the documentation.
- A documentation page on the conventions behind each statistic and how they differ between
  implementations.

Nothing here is promised for a date. Open an issue to discuss a new module or API change before
implementing it (see [CONTRIBUTING.md](CONTRIBUTING.md)).

## Good first issues

### Lower the memory use of `stationary_bootstrap_indices`

`stationary_bootstrap_indices` builds three `n_boot x n_obs` arrays at once (about 1.2 GB for
`n_obs = 5000`, `n_boot = 10000`). Draw the indices in batches so peak memory stays near the batch size,
and say in the pull request whether results for a given seed stay identical.

### Add an example that audits a Freqtrade hyperopt run end to end

Add a runnable, offline example with tiny synthetic Freqtrade output files that builds the trial return
table and prints `audit(...).to_markdown()`. Link it from `docs/freqtrade.md`.

### Read-only adapter for backtesting.py or vectorbt results

Turn saved optimisation results into the `T x N` return table `audit()` expects, without adding either
library as a runtime dependency.

### Add a plotting example for PBO

An example script (matplotlib, not a package dependency) that draws the rank-logit histogram and the
in-sample against out-of-sample scatter from `pbo(...)`, with the images added to `docs/pbo.md`.

### Document how results compare with other implementations

A `docs/conventions.md` page listing the conventions used for each statistic, with formulas and
references.
