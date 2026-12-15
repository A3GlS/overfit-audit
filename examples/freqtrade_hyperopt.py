"""Audit a synthetic Freqtrade parameter search, without installing Freqtrade."""

from pathlib import Path

import pandas as pd

from overfit_audit import audit
from overfit_audit.adapters import freqtrade

DATA = Path(__file__).resolve().parent / "data"
# All four fixture backtests cover these same UTC days, with no missing exports.
CALENDAR = pd.date_range("2024-01-01", "2024-01-24", freq="D", name="date")
STARTING_BALANCE = 1000.0


def load_demo() -> tuple[pd.DataFrame, int]:
    """Return daily realised returns and the number of Hyperopt epochs."""
    epochs = freqtrade.load_hyperopt(DATA / "freqtrade_demo.fthypt")
    trades = freqtrade.load_backtest(DATA / "freqtrade_demo_backtest.json")
    # This fixture labels each re-export by its matching epoch. There is no
    # universal mapping from a Freqtrade export's strategy name to an epoch.
    names = [f"epoch_{epoch}" for epoch in epochs["epoch"]]
    if len(set(names)) != len(names) or set(names) != set(trades):
        raise ValueError("Demo fixtures must contain exactly one re-export per epoch")
    columns = {}
    for name in names:
        daily = freqtrade.daily_returns(trades[name], starting_balance=STARTING_BALANCE)
        if not daily.index.isin(CALENDAR).all():
            raise ValueError(f"{name} has trade closes outside the demo backtest window")
        # Only zero-fill because the fixture's full shared coverage is known.
        columns[name] = daily.reindex(CALENDAR, fill_value=0.0)
    return pd.DataFrame(columns, index=CALENDAR), len(epochs)


def main() -> None:
    daily, n_trials = load_demo()
    days = daily.shape[0]
    print(f"Synthetic fixture: {n_trials} Hyperopt epochs, {days} UTC days.\n")
    print(audit(daily, n_trials=n_trials, n_boot=199, pbo_blocks=6, seed=0).to_markdown())


if __name__ == "__main__":
    main()
