"""Tests for the user-facing offline Freqtrade example."""

import runpy
import subprocess
import sys
from pathlib import Path

import pytest

SCRIPT = Path(__file__).resolve().parents[1] / "examples" / "freqtrade_hyperopt.py"


def test_demo_aligns_returns_on_known_calendar():
    demo = runpy.run_path(str(SCRIPT))
    returns, n_trials = demo["load_demo"]()
    assert n_trials == 4
    assert returns.shape == (24, 4)
    assert tuple(returns.columns) == ("epoch_1", "epoch_2", "epoch_3", "epoch_4")
    assert not returns.isna().any().any()
    assert returns["epoch_1"].iloc[0] == 0.0
    assert returns["epoch_1"].iloc[1] == pytest.approx(-10 / 1000)
    assert returns["epoch_1"].iloc[2] == pytest.approx(7 / 990)
    assert returns["epoch_1"].iloc[-1] == 0.0
    assert returns["epoch_2"].iloc[0] == pytest.approx(4 / 1000)
    assert returns["epoch_2"].iloc[-1] != 0.0


def test_demo_script_runs_outside_checkout(tmp_path):
    result = subprocess.run(
        [sys.executable, str(SCRIPT)],
        cwd=tmp_path,
        capture_output=True,
        text=True,
        check=True,
    )
    assert "Synthetic fixture: 4 Hyperopt epochs, 24 UTC days." in result.stdout
    assert "| Selected trial | epoch_1 |" in result.stdout
    assert "| DSR (n_trials=4) |" in result.stdout
    assert "| PBO (CSCV) |" in result.stdout
