import numpy as np

from nexttrade.config import Settings
from nexttrade.data.providers import parse_binance_klines, parse_coinbase_candles, parse_kraken_ohlc
from nexttrade.data.synthetic import demo_market
from nexttrade.evaluation.research import run_research
from nexttrade.strategies import SignalContext, compute_signal


LIMITS = {"max_position_pct": 0.10, "max_gross_pct": 0.80, "stop_loss_pct": 0.03}


def _ctx(n, assets, sentiment=None, intensity=None):
    hours = np.arange(n) % 24
    dates = np.array([20260101 + (i // 24) for i in range(n)], dtype=np.int64)
    close = np.linspace(100, 130, n)[:, None] * np.ones((1, assets))
    return close, SignalContext(
        symbols=["BTC-USD", "ETH-USD", "SOL-USD", "DOGE-USD", "GC=F", "CL=F", "NVDA", "TSLA"][:assets],
        high=close * 1.002,
        low=close * 0.998,
        hour_utc=hours,
        ny_hour=(hours - 5) % 24,
        ny_date=dates,
        utc_date=dates,
        funding=np.zeros_like(close),
        sentiment=np.zeros_like(close) if sentiment is None else sentiment,
        intensity=np.zeros_like(close) if intensity is None else intensity,
    )


def test_social_spike_is_flat_after_the_hold_cap():
    n = 40
    close, ctx = _ctx(n, 2)
    ctx.sentiment[10, 0] = 0.9
    ctx.sentiment[11, 0] = 0.9
    ctx.intensity[10, 0] = 2
    ctx.intensity[11, 0] = 2
    signal = compute_signal(
        "social_spike",
        {"threshold": 0.2, "hold_bars": 1},
        {"risk_budget": 1.0, "name_cap": 0.1},
        {"stop_pct": 0.02, "gross_cap": 0.5},
        close,
        ctx.hour_utc,
        ["crypto", "crypto"],
        ctx,
        LIMITS,
    )
    assert signal[10, 0] != 0
    assert signal[12, 0] == 0
    assert signal[20, 0] == 0
    assert int(np.max(np.where(signal[:, 0] != 0)[0]) - np.min(np.where(signal[:, 0] != 0)[0])) <= 2


def test_grid_does_not_average_down_without_a_cap():
    n = 80
    close = np.ones((n, 1)) * 100
    close[40:] = 20  # far through every band
    hours = np.arange(n) % 24
    dates = np.full(n, 20260101)
    ctx = SignalContext(
        symbols=["BTC-USD"],
        high=close * 1.01,
        low=close * 0.99,
        hour_utc=hours,
        ny_hour=hours,
        ny_date=dates,
        utc_date=dates,
        funding=np.zeros_like(close),
        sentiment=np.zeros_like(close),
        intensity=np.zeros_like(close),
    )
    signal = compute_signal(
        "grid_dca",
        {"window": 12, "max_weight": 0.08},
        {"risk_budget": 1.0, "name_cap": 0.10},
        {"stop_pct": 0.02, "gross_cap": 0.8},
        close,
        hours,
        ["crypto"],
        ctx,
        LIMITS,
    )
    assert np.nanmax(np.abs(signal)) <= 0.08 + 1e-9


def test_public_venue_parsers_and_no_copyleft_imports():
    binance = parse_binance_klines([[0, "100", "110", "90", "105", "12"]])
    assert binance["close"][0] == 105
    assert binance["venue"] == "binance"
    coinbase = parse_coinbase_candles([[1700000000, 90, 110, 100, 105, 3]])
    assert coinbase["venue"] == "coinbase"
    assert coinbase["high"][0] == 110
    kraken = parse_kraken_ohlc([[1700000000, "100", "110", "90", "105", "102", "4", 10]])
    assert kraken["venue"] == "kraken"
    forbidden = ("freqtrade", "octobot", "nautilus_trader", "nautilus")
    from pathlib import Path
    root = Path(__file__).resolve().parents[1] / "nexttrade"
    text = "\n".join(path.read_text() for path in root.rglob("*.py"))
    for name in forbidden:
        assert f"import {name}" not in text
        assert f"from {name}" not in text


def test_holdout_corruption_does_not_change_the_selection_path():
    settings = Settings(
        history_days=36,
        holdout_days=6,
        burn_days=10,
        fold_days=4,
        population=10,
        min_history_days=4,
        min_oos_days=2,
        min_trades=1,
        seed=3,
    )
    market = demo_market(36 * 24, seed=3)
    original = run_research(market, settings)
    corrupted = market.clone()
    cut = market.n - settings.holdout_days * 24
    corrupted.close[cut:] *= 1.4
    corrupted.high[cut:] *= 1.4
    corrupted.low[cut:] *= 1.4
    other = run_research(corrupted, settings)
    assert np.allclose(original.total_path[:cut], other.total_path[:cut])
    assert original.trials.n_trials == other.trials.n_trials
    assert original.funded_count == 0
    assert other.funded_count == 0
    assert original.pbo is None or other.pbo == original.pbo


def test_snapshot_hides_secrets_and_reports_the_stretch(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    from nexttrade.engine import Desk

    settings = Settings(
        history_days=36,
        holdout_days=6,
        burn_days=10,
        fold_days=4,
        population=10,
        min_history_days=4,
        min_oos_days=2,
        min_trades=1,
        seed=3,
        twitter_bearer_token="super-secret-token",
    )
    desk = Desk(settings)
    desk.bootstrap()
    snap = desk.snapshot()
    blob = str(snap).lower()
    assert "super-secret-token" not in blob
    assert "bearer" not in blob
    assert snap["live_trading"] == "hard_disabled"
    assert snap["gates"]["funded_count"] == 0
    assert snap["benchmark"]["stretch_multiple"] == (1.02) ** 252
    assert snap["benchmark"]["confidence"]["days_for_t3_sharpe_2"] == 568
    assert snap["benchmark"]["confidence"]["verdict"] == "engineering_check"
    from nexttrade.strategies import FAMILIES

    assert len({row["type"] for row in snap["strategies"]}) >= min(8, len(FAMILIES))
