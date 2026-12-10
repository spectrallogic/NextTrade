import math

import numpy as np
import pytest

from nexttrade.evaluation.backtest import portfolio_returns
from nexttrade.evaluation.metrics import (
    compounded_annual,
    deflated_sharpe,
    equity_from_returns,
    max_drawdown,
    norm_cdf,
    norm_ppf,
    observations_for_tstat,
    pbo_cscv,
    pct_days_at_least,
    profit_factor,
    sharpe,
    sortino,
    target_annual,
    win_rate,
)


def test_normal_helpers_match_known_values():
    assert norm_cdf(0.0) == pytest.approx(0.5)
    assert norm_ppf(0.975) == pytest.approx(1.95996398454, abs=1e-4)


def test_max_drawdown_known_path():
    equity = np.array([100.0, 120.0, 90.0, 95.0, 80.0, 130.0])
    assert max_drawdown(equity) == pytest.approx(40.0 / 120.0)


def test_sharpe_sortino_profit_factor_and_hit_rate():
    returns = np.array([0.02, -0.01, 0.01, -0.01])
    sd = float(np.std(returns, ddof=1))
    assert sharpe(returns, periods_per_year=365) == pytest.approx(float(np.mean(returns) / sd * math.sqrt(365)))
    downside = math.sqrt(float(np.mean(np.minimum(returns, 0.0) ** 2)))
    assert sortino(returns, periods_per_year=365) == pytest.approx(float(np.mean(returns) / downside * math.sqrt(365)))
    assert profit_factor(returns) == pytest.approx(0.03 / 0.02)
    assert win_rate(returns) == pytest.approx(0.5)
    assert pct_days_at_least(returns, 0.02) == pytest.approx(0.25)


def test_equity_compounds():
    equity = equity_from_returns(np.array([0.10, -0.10]), start=100.0)
    assert equity[0] == 100
    assert equity[-1] == pytest.approx(100 * 1.1 * 0.9)


def test_deflated_sharpe_falls_as_more_trials_are_logged():
    rng = np.random.default_rng(0)
    returns = rng.normal(0.002, 0.01, size=250)
    few = deflated_sharpe(returns, 2)
    many = deflated_sharpe(returns, 500)
    assert 0.0 <= many < few <= 1.0


def test_observation_bookmarks_for_t_of_three():
    # N = 252 * (t / SR)^2 + 1, the usual daily-bar citations.
    assert observations_for_tstat(2.0, 3.0, 252.0) == 568
    assert observations_for_tstat(1.0, 3.0, 252.0) == 2269
    assert observations_for_tstat(-1.0) is None


def test_stretch_is_about_147x_over_252_trading_days():
    wealth = (1.02) ** 252
    assert wealth == pytest.approx(147, abs=1.0)
    assert target_annual(0.02, 252) == pytest.approx(wealth - 1.0)
    # Compounding the same daily rate for a full calendar year is a different, larger number.
    assert target_annual(0.02, 365) > 10.0


def test_compounded_annual_of_flat_zero_is_zero():
    assert compounded_annual(np.zeros(30)) == pytest.approx(0.0)


def test_pbo_is_zero_when_one_strategy_dominates_both_sides():
    rng = np.random.default_rng(1)
    good = np.full((80, 1), 0.01) + rng.normal(0, 1e-6, size=(80, 1))
    bad = np.full((80, 1), -0.01) + rng.normal(0, 1e-6, size=(80, 1))
    assert pbo_cscv(np.hstack([good, bad]), blocks=8) == pytest.approx(0.0)
    assert pbo_cscv(np.zeros((10, 2)), blocks=8) is None


def test_signal_cannot_earn_the_bar_it_was_computed_on():
    close = np.array([[100.0], [110.0], [100.0], [110.0], [100.0]])
    # Sign of the move that just happened. A lagged fill should lose on this alternation.
    signal = np.array([[0.0], [1.0], [-1.0], [1.0], [-1.0]])
    pnl = portfolio_returns(signal, close, np.array([0.0]))
    assert pnl.sum() < 0
