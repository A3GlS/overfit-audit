"""Input checks for overfit_audit.sharpe added after the final 0.2 review."""

from __future__ import annotations

import math

import numpy as np
import pytest

from overfit_audit import sharpe as S


@pytest.mark.parametrize("periods", [math.nan, math.inf, -math.inf, 0, -252.0])
def test_annualise_refuses_non_finite_or_non_positive_periods(periods: float) -> None:
    with pytest.raises(ValueError, match="periods_per_year"):
        S.annualise(0.1, periods)
    with pytest.raises(ValueError, match="periods_per_year"):
        S.deannualise(0.1, periods)


def test_annualise_still_accepts_positive_periods() -> None:
    assert S.annualise(0.1, 252) == pytest.approx(0.1 * math.sqrt(252))
    assert S.deannualise(S.annualise(0.05, 365.25), 365.25) == pytest.approx(0.05)


@pytest.mark.parametrize("flag", [True, False, np.bool_(True)])
def test_deflated_sharpe_ratio_refuses_bool_n_trials(flag: object) -> None:
    returns = np.random.default_rng(0).normal(0.001, 0.01, 250)
    with pytest.raises(ValueError, match="n_trials"):
        S.deflated_sharpe_ratio(returns, n_trials=flag, sr_variance=0.1)  # type: ignore[arg-type]


def test_deflated_sharpe_ratio_accepts_numeric_n_trials() -> None:
    returns = np.random.default_rng(0).normal(0.001, 0.01, 250)
    one = S.deflated_sharpe_ratio(returns, n_trials=1, sr_variance=0.1)
    eff = S.deflated_sharpe_ratio(returns, n_trials=np.float64(3.5), sr_variance=0.1)
    assert one.n_trials == 1.0
    assert eff.n_trials == 3.5
