import numpy as np
import pytest

from nexttrade.broker import BookPair, PaperBroker
from nexttrade.broker.stubs import alpaca_paper, assert_trade_only_scopes, coinbase_sandbox
from nexttrade.config import CONFIRMATION_PHRASE, LiveTradingDisabled, Settings
from nexttrade.evaluation.costs import Cost
from nexttrade.risk import RiskManager, size_notionals


def test_round_trip_pays_the_fee_and_does_not_invent_cash():
    broker = PaperBroker(100_000)
    cost = Cost(fee=0.001, slippage=0.0, half_spread=0.0)
    buy = broker.market_order("BTC-USD", 1, 100, cost)
    assert buy.rejected is False
    assert broker.cash == pytest.approx(100_000 - 100 - 0.1)
    sell = broker.market_order("BTC-USD", -1, 100, cost)
    assert sell.rejected is False
    assert broker.equity({"BTC-USD": 100}) == pytest.approx(99_999.8)
    assert "BTC-USD" not in broker.positions


def test_no_leverage_and_no_negative_cash():
    broker = PaperBroker(1_000)
    cost = Cost(0, 0, 0)
    result = broker.market_order("BTC-USD", 100, 100, cost)  # $10_000 asked, $1_000 available
    assert result.rejected is False
    assert broker.cash >= -1e-6
    assert broker.gross({"BTC-USD": 100}) <= broker.equity({"BTC-USD": 100}) + 1e-4
    short = PaperBroker(1_000)
    short.market_order("BTC-USD", -50, 100, cost)
    assert short.gross({"BTC-USD": 100}) <= short.equity({"BTC-USD": 100}) + 1e-4


def test_spread_makes_the_buy_worse_than_mid():
    broker = PaperBroker(10_000)
    cost = Cost(fee=0.0, slippage=0.0, half_spread=0.01)
    broker.market_order("X", 1, 100, cost)
    assert broker.positions["X"].avg_price == pytest.approx(101.0)


def test_sleeve_takes_ten_percent_of_realized_profit_and_cannot_reach_into_core():
    books = BookPair.start(10_000, skim_share=0.10)
    cost = Cost(0, 0, 0)
    books.core.market_order("XYZ", 10, 100, cost)
    realized = books.core.market_order("XYZ", -10, 120, cost).fill.realized
    books.note_realized(realized)
    assert realized == pytest.approx(200)
    assert books.sleeve.cash == pytest.approx(20)
    assert books.core.cash + books.sleeve.cash == pytest.approx(10_200)
    core_after = books.core.cash
    # Sleeve spends its own cash and loses it.
    books.sleeve.market_order("XYZ", 0.1, 100, cost)
    books.sleeve.market_order("XYZ", -0.1, 50, cost)
    assert books.core.cash == pytest.approx(core_after)
    assert books.sleeve.equity({"XYZ": 50}) < 20


def test_daily_loss_flattens_core_and_blocks_new_entries():
    broker = PaperBroker(10_000, "core")
    cost = Cost(0, 0, 0)
    broker.market_order("X", 50, 100, cost)
    risk = RiskManager(daily_loss_limit=0.03, sleeve_loss_limit=0.5, stop_loss_pct=0.5)
    risk.on_new_day("d1", 10_000, 0)
    crashed = broker.equity({"X": 80})
    assert crashed == pytest.approx(9_000)
    assert risk.trip_core(crashed) is True
    broker.halted = True
    broker.flatten({"X": 80}, {"X": cost}, reason="daily_loss_kill")
    assert broker.positions == {}
    blocked = broker.market_order("X", 1, 80, cost)
    assert blocked.rejected is True
    assert blocked.reason == "halted"


def test_sleeve_loss_does_not_trip_the_core_kill():
    risk = RiskManager(daily_loss_limit=0.03, sleeve_loss_limit=0.5, stop_loss_pct=0.03)
    risk.on_new_day("d1", 10_000, 100)
    assert risk.trip_sleeve(40) is True
    assert risk.trip_core(10_000) is False
    assert risk.core_killed is False


def test_sizer_never_scales_up_and_shrinks_when_equity_or_vol_falls():
    weights = {"BTC-USD": 0.05, "ETH-USD": 0.05}
    base = size_notionals(weights, 100_000, max_position_pct=0.10, max_gross_pct=0.80)
    assert base["BTC-USD"] == pytest.approx(5_000)
    smaller = size_notionals(weights, 50_000, max_position_pct=0.10, max_gross_pct=0.80)
    assert abs(smaller["BTC-USD"]) < abs(base["BTC-USD"])
    stressed = size_notionals(
        weights, 100_000, 0.10, 0.80, target_vol=0.10, portfolio_vol=0.20
    )
    assert abs(stressed["BTC-USD"]) < abs(base["BTC-USD"])
    quiet = size_notionals(
        weights, 100_000, 0.10, 0.80, target_vol=0.10, portfolio_vol=0.01
    )
    assert quiet["BTC-USD"] == pytest.approx(base["BTC-USD"])
    gross = sum(abs(v) for v in base.values())
    assert gross <= 0.80 * 100_000 + 1e-6


def test_deposits_withdrawals_and_adapters_stay_disabled():
    settings_off = Settings(live_trading_enabled=False)
    broker = PaperBroker(1_000)
    with pytest.raises(LiveTradingDisabled):
        broker.deposit(10, settings_off)
    with pytest.raises(LiveTradingDisabled):
        broker.withdraw(10, settings_off)
    confirmed = Settings(live_trading_enabled=True, live_confirmation=CONFIRMATION_PHRASE)
    with pytest.raises(LiveTradingDisabled, match="hard-disables"):
        alpaca_paper().submit_order(confirmed, {"symbol": "AAPL"})
    with pytest.raises(LiveTradingDisabled, match="confirmation"):
        coinbase_sandbox().withdraw(Settings(live_trading_enabled=True, live_confirmation="nope"), 5)


def test_withdrawal_scopes_are_refused_even_before_the_v1_gate():
    with pytest.raises(LiveTradingDisabled, match="trade-only"):
        assert_trade_only_scopes({"trade", "withdraw"})
    # A trade-only scope list gets past this check and still dies on the v1 hard disable.
    assert_trade_only_scopes({"trade"})
    with pytest.raises(LiveTradingDisabled, match="hard-disables"):
        alpaca_paper().submit_order(
            Settings(live_trading_enabled=True, live_confirmation=CONFIRMATION_PHRASE),
            {"symbol": "AAPL"},
            scopes={"trade"},
        )
