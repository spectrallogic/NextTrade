import numpy as np
import pytest

from nexttrade.config import Settings, apply_real_window
from nexttrade.data.history import _ffill_with_mask, parse_yahoo_chart
from nexttrade.data.universe_wide import parse_constituents_csv
from nexttrade.evaluation.lockdown import strategy_lockdown
from nexttrade.evaluation.metrics import deflated_sharpe
from nexttrade.evaluation.milestones import evaluate_milestones
from nexttrade.ideation import draw_words, ideate
from nexttrade.evolution import IdFactory


def test_constituents_and_survivorship_note():
    symbols = parse_constituents_csv("Symbol,Name\nAAPL,Apple\nBRK.B,Berkshire\n")
    assert symbols == ["AAPL", "BRK-B"]
    from nexttrade.data.universe_wide import SURVIVORSHIP_NOTE, build_specs

    specs = build_specs(["AAPL", "MSFT"])
    classes = {spec.asset_class for spec in specs}
    assert {"equity", "etf", "commodity", "fx", "crypto"} <= classes
    assert "survivorship" in SURVIVORSHIP_NOTE.lower() or "survivorship-biased" in SURVIVORSHIP_NOTE


def test_no_backfill_of_future_prices():
    origin = np.array([np.nan, np.nan, 10.0, np.nan, 12.0])
    filled, tradable = _ffill_with_mask(origin, origin)
    assert tradable.tolist() == [0, 0, 1, 0, 1]
    assert filled[2] == 10
    assert filled[3] == 10  # forward fill
    assert filled[4] == 12
    # Leading gap is the first real price, and it is not tradable.
    assert filled[0] == 10
    assert tradable[0] == 0


def test_yahoo_parser_skips_null_closes():
    payload = {
        "chart": {
            "result": [
                {
                    "timestamp": [1_700_000_000, 1_700_086_400],
                    "indicators": {"quote": [{"open": [1, None], "high": [1, 2], "low": [1, 1], "close": [None, 2], "volume": [5, 6]}]},
                }
            ]
        }
    }
    frame = parse_yahoo_chart(payload)
    assert frame is not None
    assert frame["close"].tolist() == [2.0]


def test_milestones_ignore_a_single_day_and_short_samples():
    short = np.full(59, 0.02)
    report = evaluate_milestones(short, n_trials=10)
    assert report["enough_days"] is False
    assert all(not row["hit"] for row in report["checkpoints"])
    # One +3% day does not lift a 60-day average to +0.1%/day, and it is nowhere near +2%.
    lumpy = np.zeros(60)
    lumpy[0] = 0.03
    lumpy_report = evaluate_milestones(lumpy, n_trials=10)
    assert lumpy_report["mean_daily"] < 0.001
    assert lumpy_report["checkpoints"][0]["hit"] is False
    assert lumpy_report["checkpoints"][-1]["hit"] is False
    steady = np.full(60, 0.001)
    hit = evaluate_milestones(steady, n_trials=5)
    assert hit["checkpoints"][0]["hit"] is True
    assert hit["checkpoints"][-1]["hit"] is False
    assert "max_drawdown" in hit and "deflated_sharpe" in hit


def test_lockdown_needs_gates_sample_and_sharpe():
    weak = strategy_lockdown(
        passed_capital_gates=False,
        holdout_daily=np.full(80, 0.002),
        live_daily=None,
        n_trials=20,
        dsr_min=0.95,
    )
    assert weak["triggered"] is False
    # A tiny edge over 80 quiet days can pass the return hurdle and still fail
    # the deflated-Sharpe gate once many trials are on the books.
    quiet = np.full(80, 0.001)
    dsr = deflated_sharpe(quiet, 500)
    blocked = strategy_lockdown(
        passed_capital_gates=True,
        holdout_daily=quiet,
        live_daily=None,
        n_trials=500,
        dsr_min=0.95,
    )
    if dsr < 0.95:
        assert blocked["triggered"] is False
    short = strategy_lockdown(
        passed_capital_gates=True,
        holdout_daily=np.full(10, 0.01),
        live_daily=None,
        n_trials=1,
        dsr_min=0.0,
    )
    assert short["triggered"] is False


def test_word_ideation_is_seeded_and_logged():
    from nexttrade.evolution import TrialLog

    rng = np.random.default_rng(11)
    words_a = draw_words(rng, 50)
    rng = np.random.default_rng(11)
    words_b = draw_words(np.random.default_rng(11), 50)
    assert words_a == words_b
    assert len(words_a) == 50
    log = TrialLog()
    limits = {"max_position_pct": 0.1, "max_gross_pct": 0.8, "stop_loss_pct": 0.03}
    genomes, drawn = ideate(
        np.random.default_rng(3),
        generation=4,
        ids=IdFactory(),
        global_limits=limits,
        n_assets=12,
        settings=Settings(llm_enabled=False),
        log=log,
        bar=10,
        slots=4,
    )
    assert len(genomes) == 4
    assert all(len(genome.words) == 2 for genome in genomes)
    assert log.n_trials == 4
    assert len(drawn) == 50
    # The hook does not invent words while the LLM is off.
    from nexttrade.ideation import llm_expand_words

    assert llm_expand_words(Settings(llm_enabled=False), ["tide"]) == ["tide"]


def test_real_window_fits_and_stays_daily():
    settings = apply_real_window(Settings(), n_bars=1000)
    assert settings.bars_per_day == 1
    assert settings.burn_days + settings.holdout_days < 1000
    assert settings.population == 12


def test_point_in_time_membership_does_not_look_ahead():
    from nexttrade.data.membership import membership_mask, parse_pit_csv

    text = "date,tickers\n2020-01-02,\"AAA,BBB\"\n2020-01-05,\"AAA,CCC\"\n"
    rows = parse_pit_csv(text)
    dates = np.array([20200101, 20200102, 20200103, 20200104, 20200105])
    mask = membership_mask(dates, ["AAA", "BBB", "CCC", "SPY"], ["equity", "equity", "equity", "etf"], rows)
    # Before the first snapshot, equities are out. The ETF is not in the file.
    assert mask[0, 0] == 0
    assert mask[1, 1] == 1  # BBB is in on the 2nd
    assert mask[2, 1] == 1  # still in on the 3rd; the 5th snapshot is not used yet
    assert mask[2, 2] == 0  # CCC is not in until the 5th
    assert mask[4, 2] == 1
    assert mask[4, 1] == 0  # BBB was removed
    assert mask[:, 3].tolist() == [1, 1, 1, 1, 1]


def test_cross_section_is_long_only_and_capped():
    from nexttrade.strategies import SignalContext, compute_signal

    n, assets = 80, 6
    close = np.cumprod(1 + np.linspace(-0.001, 0.004, assets) + np.zeros((n, 1)), axis=0) * 100
    # Give each column its own drift.
    drift = np.linspace(-0.002, 0.004, assets)
    noise = np.random.default_rng(0).normal(0, 0.001, size=(n, assets))
    rets = drift + noise
    close = 100 * np.cumprod(1 + rets, axis=0)
    hours = np.arange(n) % 24
    dates = np.full(n, 20200101)
    ctx = SignalContext(
        symbols=[f"S{i}" for i in range(assets)],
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
        "cross_section",
        {"lookback": 21, "top_frac": 0.3},
        {"risk_budget": 1.0, "name_cap": 0.1},
        {"stop_pct": 0.02, "gross_cap": 0.8},
        close,
        hours,
        ["equity"] * assets,
        ctx,
        {"max_position_pct": 0.1, "max_gross_pct": 0.8, "stop_loss_pct": 0.03},
    )
    assert np.nanmin(signal) >= -1e-9
    assert np.nanmax(signal.sum(axis=1)) <= 0.8 + 1e-6


def test_liquidity_costs_never_undercut_the_base_schedule():
    from nexttrade.evaluation.costs import cost_for, liquidity_scaled_costs

    close = np.full((40, 3), 100.0)
    volume = np.array([1.0, 10.0, 1000.0]) * np.ones((40, 1))
    costs = liquidity_scaled_costs(close, volume, ["equity", "equity", "equity"])
    base = cost_for("equity").one_way
    assert costs.shape == close.shape
    assert np.nanmin(costs) >= base - 1e-12
    assert np.nanmax(costs) <= base * 3 + 1e-9


def test_tenfold_listing_jump_earns_nothing():
    from nexttrade.evaluation.backtest import portfolio_returns

    close = np.array([[1.0, 10.0], [1.0, 10.0], [1.0, 100000.0], [1.0, 100000.0]])
    signal = np.ones_like(close) * 0.1
    pnl = portfolio_returns(signal, close, np.array([0.0, 0.0]))
    assert abs(pnl).max() < 0.05


def test_scratch_forecast_does_not_read_future_prices():
    pytest.importorskip("torch")
    from nexttrade.model import scratch_forecast

    rng = np.random.default_rng(0)
    base = 100 * np.exp(np.cumsum(rng.normal(0, 0.01, size=(120, 2)), axis=0))
    close = np.column_stack([base, base[:, 0]])
    symbols = ["BTC-USD", "ETH-USD", "AAA"]
    original = scratch_forecast(close, symbols, 7, 30, 40)
    corrupt = close.copy()
    corrupt[90:] *= 5.0
    shifted = scratch_forecast(corrupt, symbols, 7, 30, 40)
    assert np.allclose(original[:90], shifted[:90])


def test_context_signal_is_flat_without_a_forecast():
    from nexttrade.strategies import SignalContext, compute_signal

    n = 12
    close = np.linspace(100, 110, n)[:, None]
    hours = np.arange(n) % 24
    dates = np.full(n, 20200101)
    ctx = SignalContext(
        symbols=["BTC-USD"],
        high=close,
        low=close,
        hour_utc=hours,
        ny_hour=hours,
        ny_date=dates,
        utc_date=dates,
        funding=np.zeros_like(close),
        sentiment=np.zeros_like(close),
        intensity=np.zeros_like(close),
    )
    signal = compute_signal(
        "context",
        {"scale": 1.0},
        {"risk_budget": 1.0, "name_cap": 0.1},
        {"stop_pct": 0.02, "gross_cap": 0.8},
        close,
        hours,
        ["crypto"],
        ctx,
        {"max_position_pct": 0.1, "max_gross_pct": 0.8, "stop_loss_pct": 0.03},
    )
    assert np.all(signal == 0)


def test_headline_is_visible_only_on_a_later_session():
    from datetime import datetime, timezone

    from nexttrade.data.news import expand_symbols, first_visible_index, lexicon_polarity, parse_gdelt_payload, parse_rss

    dates = np.array([20261201, 20261202, 20261203])
    assert first_visible_index(datetime(2026, 12, 2, 15, tzinfo=timezone.utc), dates) == 2
    assert first_visible_index(datetime(2026, 12, 3, 1, tzinfo=timezone.utc), dates) is None
    rows = parse_gdelt_payload(
        {"articles": [{"title": "Elon Musk cheers dogecoin", "seendate": "20261202T150000Z", "url": "http://x"}]},
        ("DOGE-USD", "TSLA"),
    )
    linked = expand_symbols(rows[0]["title"], rows[0]["symbols"])
    assert "TSLA" in linked and "DOGE-USD" in linked
    xml = """<?xml version="1.0"?><rss><channel><item>
      <title>Nvidia shares plunge after a downgrade</title>
      <pubDate>Tue, 01 Dec 2026 15:00:00 GMT</pubDate>
      <link>http://example.test/nvda</link>
      </item></channel></rss>"""
    rss = parse_rss(xml, ("NVDA", "AMD"), "yahoo_rss")
    assert rss[0]["source"] == "yahoo_rss"
    assert "AMD" in expand_symbols(rss[0]["title"], rss[0]["symbols"])
    tone, _hype = lexicon_polarity(rss[0]["title"])
    assert tone < 0


def test_relative_value_spreads_and_ensemble_can_be_flat():
    from nexttrade.strategies import SignalContext, compute_signal

    n = 80
    close = np.column_stack([np.linspace(100, 180, n), np.full(n, 100.0)])
    hours = np.full(n, 15)
    dates = np.arange(n) + 20200101
    ctx = SignalContext(
        symbols=["GLD", "GC=F"],
        high=close,
        low=close,
        hour_utc=hours,
        ny_hour=hours,
        ny_date=dates,
        utc_date=dates,
        funding=np.zeros_like(close),
        sentiment=np.zeros_like(close),
        intensity=np.zeros_like(close),
    )
    limits = {"max_position_pct": 0.1, "max_gross_pct": 0.8, "stop_loss_pct": 0.03}
    spread = compute_signal(
        "relative_value",
        {"lookback": 21, "entry_z": 1.0},
        {"risk_budget": 1.0, "name_cap": 0.1},
        {"stop_pct": 0.02, "gross_cap": 0.8},
        close,
        hours,
        ["etf", "commodity"],
        ctx,
        limits,
    )
    assert spread[-1, 0] < 0
    assert spread[-1, 1] > 0
    assert np.abs(spread).sum(axis=1).max() <= 0.8 + 1e-9
    flat = compute_signal(
        "ensemble",
        {"lookback": 10, "use_momentum": 0, "use_reversion": 0, "use_cross_section": 0, "use_news": 0},
        {"risk_budget": 1.0, "name_cap": 0.1},
        {"stop_pct": 0.02, "gross_cap": 0.8},
        close,
        hours,
        ["etf", "commodity"],
        ctx,
        limits,
    )
    assert np.all(flat == 0)


def test_news_spike_does_not_chase_hype():
    from nexttrade.strategies import SignalContext, compute_signal

    n = 8
    close = np.full((n, 1), 100.0)
    hours = np.full(n, 16)
    dates = np.arange(n) + 20200101
    sentiment = np.zeros((n, 1))
    sentiment[4, 0] = 0.9
    intensity = np.ones((n, 1))
    hype = np.zeros((n, 1))
    hype[4, 0] = 2.0
    ctx = SignalContext(
        symbols=["NVDA"],
        high=close,
        low=close,
        hour_utc=hours,
        ny_hour=hours,
        ny_date=dates,
        utc_date=dates,
        funding=np.zeros_like(close),
        sentiment=sentiment,
        intensity=intensity,
        hype=hype,
    )
    signal = compute_signal(
        "news_spike",
        {"threshold": 0.2, "hold_bars": 2},
        {"risk_budget": 1.0, "name_cap": 0.1},
        {"stop_pct": 0.02, "gross_cap": 0.8},
        close,
        hours,
        ["equity"],
        ctx,
        {"max_position_pct": 0.1, "max_gross_pct": 0.8, "stop_loss_pct": 0.03},
    )
    assert np.all(signal == 0)


def test_gdelt_file_date_is_the_seen_date_and_motive_titles_are_closed():
    from nexttrade.data.archives import parse_gdelt_day
    from nexttrade.data.news import is_motive, title_sha

    columns = [""] * 58
    columns[1] = "20100101"
    columns[6] = "TESLA"
    columns[16] = "GROUP"
    columns[34] = "5"
    columns[-1] = "http://example.test/tesla"
    rows = parse_gdelt_day("\t".join(columns), "20200106")
    assert rows[0]["seen"].startswith("2020-01-06")
    assert rows[0]["symbols"] == ["TSLA"]
    assert rows[0]["polarity"] == 0.5
    assert is_motive({"source": "yahoo_rss", "seen": "2026-06-01T12:00:00+00:00", "title": "a fresh headline"})
    assert not is_motive({"source": "gdelt_export", "seen": "2020-01-06T12:00:00+00:00", "title": "TESLA GROUP"})
    assert len(title_sha("Hello   World")) == 64


def test_contrarian_fades_and_confirmation_is_costed():
    from nexttrade.data.news import confirmation_report
    from nexttrade.sentiment.scoring import Event
    from nexttrade.strategies import SignalContext, compute_signal

    n = 6
    close = np.full((n, 1), 100.0)
    hours = np.full(n, 16)
    dates = np.arange(n) + 20200101
    sentiment = np.zeros((n, 1))
    sentiment[2, 0] = 0.8
    intensity = np.ones((n, 1))
    limits = {"max_position_pct": 0.1, "max_gross_pct": 0.8, "stop_loss_pct": 0.03}
    ctx = SignalContext(
        symbols=["NVDA"],
        high=close,
        low=close,
        hour_utc=hours,
        ny_hour=hours,
        ny_date=dates,
        utc_date=dates,
        funding=np.zeros_like(close),
        sentiment=sentiment,
        intensity=intensity,
    )
    kwargs = dict(
        sizing={"risk_budget": 1.0, "name_cap": 0.1},
        risk={"stop_pct": 0.02, "gross_cap": 0.8},
        close=close,
        hours=hours,
        asset_classes=["equity"],
        ctx=ctx,
        global_limits=limits,
    )
    follow = compute_signal("news_spike", {"threshold": 0.2, "hold_bars": 1}, **kwargs)
    fade = compute_signal("contrarian_news", {"threshold": 0.2, "hold_bars": 1}, **kwargs)
    assert follow[2, 0] > 0
    assert fade[2, 0] < 0
    assert abs(fade[2, 0] + follow[2, 0]) < 1e-9
    prices = np.array([[100.0], [100.0], [100.0], [90.0], [90.0], [90.0]])
    report = confirmation_report([Event(2, "gdelt_export", 0, 1, "up")], prices, ["equity"])
    assert report["n"] == 1
    assert report["fade_mean_1"] > 0
    assert report["costed_fade_1"] < report["fade_mean_1"]


def test_fresh_slice_excludes_focus_names_and_does_not_fund_a_short_sample():
    from nexttrade.data import Market
    from nexttrade.evaluation.fresh_ideas import evaluate_fresh_ideas, holdout_names

    symbols = ["NVDA", "QCOM", "AAPL", "GLD"]
    classes = ["equity", "equity", "equity", "etf"]
    assert holdout_names(symbols, classes) == [1]
    n = 30
    close = np.linspace(50, 40, n)
    panel = np.column_stack([close, close])
    dates = np.array([20180102 + i for i in range(n)])
    market = Market(
        symbols=["QCOM", "V"],
        names=["Q", "V"],
        asset_classes=["equity", "equity"],
        venues=["yahoo", "yahoo"],
        hour_index=np.arange(n) * 24,
        open=panel,
        high=panel,
        low=panel,
        close=panel,
        volume=np.ones_like(panel) * 1000,
        prints=np.ones_like(panel),
        imbalance=np.zeros_like(panel),
        funding=np.zeros_like(panel),
    )
    market.utc_date = dates
    market.weekday = np.array([i % 7 for i in range(n)])
    report = evaluate_fresh_ideas(market)
    assert report["sleeve"] == "report-only"
    assert all(row["funded"] is False for row in report["hypotheses"])


def test_ga_names_are_d_e_f_equities_and_a_short_panel_stays_report_only():
    from datetime import date, timedelta

    from nexttrade.data import Market
    from nexttrade.evaluation.ga_search import complexity, evaluate_ga, ga_names

    assert ga_names(["NVDA", "DIS", "QCOM", "EA"], ["equity", "equity", "equity", "equity"]) == [1, 3]
    assert complexity(("momentum", 21, "off", "off", "none", "any", "off")) == 0
    assert complexity(("reversal", 5, "high", "stress", "gold", "monday", "fade_spike")) == 5
    day = date(2016, 1, 4)
    dates = []
    while day <= date(2024, 12, 31):
        if day.weekday() < 5:
            dates.append(day.year * 10000 + day.month * 100 + day.day)
        day += timedelta(days=1)
    n = len(dates)
    rng = np.random.default_rng(1)
    noise = np.cumsum(rng.normal(-0.001, 0.01, size=(n, 2)), axis=0)
    close = 100 * np.exp(noise)
    market = Market(
        symbols=["DIS", "EA", "GC=F"],
        names=["Disney", "EA", "Gold"],
        asset_classes=["equity", "equity", "commodity"],
        venues=["yahoo", "yahoo", "yahoo"],
        hour_index=np.arange(n) * 24,
        open=np.column_stack([close, close[:, 0]]),
        high=np.column_stack([close, close[:, 0]]),
        low=np.column_stack([close, close[:, 0]]),
        close=np.column_stack([close, close[:, 0]]),
        volume=np.ones((n, 3)),
        prints=np.ones((n, 3)),
        imbalance=np.zeros((n, 3)),
        funding=np.zeros((n, 3)),
    )
    market.utc_date = np.array(dates)
    market.weekday = np.array([date(d // 10000, (d // 100) % 100, d % 100).weekday() for d in dates])
    import os

    os.environ["NEXTTRADE_GA"] = "1"
    try:
        report = evaluate_ga(market)
    finally:
        os.environ["NEXTTRADE_GA"] = "0"
    assert report["ran"] is True
    assert report["names"] == 2
    assert report["trials"] >= 9
    assert report["funded"] is False or report["champion"]["stat_pass"] is True


def test_crowd_stays_off_without_the_flag(monkeypatch):
    monkeypatch.delenv("NEXTTRADE_CROWD", raising=False)
    from nexttrade.crowd.eval import evaluate_crowd

    assert evaluate_crowd(object())["ran"] is False


def test_wednesday_grid_misses_the_monday_and_thursday_files():
    from datetime import datetime, timedelta

    from nexttrade.crowd.feeds import wednesday_dates

    days = set(wednesday_dates())
    assert days
    assert all(datetime.strptime(day, "%Y%m%d").weekday() == 2 for day in days)
    mondays = {(datetime(2016, 1, 4) + timedelta(days=7 * i)).strftime("%Y%m%d") for i in range(600)}
    thursdays = {(datetime(2016, 1, 7) + timedelta(days=7 * i)).strftime("%Y%m%d") for i in range(600)}
    assert not days & mondays
    assert not days & thursdays
    origin = datetime(2016, 1, 6)
    parsed = [datetime.strptime(day, "%Y%m%d") for day in days]
    assert all((day - origin).days % 7 == 0 for day in parsed)
    assert min(parsed) < datetime(2024, 1, 2)
    assert max(parsed) <= datetime(2024, 6, 28)
    assert any(datetime(2024, 1, 2) <= day <= datetime(2024, 6, 28) for day in parsed)


def test_simulator_shows_fat_tails_clustering_and_volume():
    from nexttrade.crowd.simulator import fingerprints_present, simulate, stylized_facts

    facts = stylized_facts(**simulate())
    assert fingerprints_present(facts)
    assert facts["kurtosis"] > 3.0


def test_scaled_search_names_and_it_stays_off_without_the_flag():
    from nexttrade.evaluation.ga_scale import complexity, evaluate_ga_big, scale_names

    symbols = ["DIS", "AAPL", "QCOM", "BTC-USD", "NVDA"]
    classes = ["equity", "equity", "equity", "crypto", "equity"]
    assert scale_names(symbols, classes) == [1, 3, 4]
    assert complexity(("momentum", 21, "low", "off", "none", "any", "off")) == 1
    assert evaluate_ga_big(object())["ran"] is False


def test_holm_stops_at_the_first_failure():
    from nexttrade.evaluation.fresh_ideas import _holm

    assert _holm([0.01, 0.04, 0.2, 0.5]) == [True, False, False, False]


def test_holdout_dates_were_not_in_the_round5_grid():
    from nexttrade.data.archives import holdout_gdelt_dates, weekly_gdelt_dates

    weekly = set(weekly_gdelt_dates())
    holdout = holdout_gdelt_dates()
    assert holdout
    assert weekly.isdisjoint(holdout)
    assert holdout[0] == "20160107"


def test_costed_fade_uses_two_costs_and_newey_west_rejects_a_flat_series():
    from nexttrade.evaluation.fade_holdout import compound_return, newey_west_t

    close = np.array([[100.0], [110.0], [121.0]])
    assert abs(compound_return(close, 0, 2, 0) - 0.21) < 1e-9
    assert newey_west_t(np.zeros(30), 4) is None
    series = np.array([0.01, -0.01] * 20)
    stat = newey_west_t(series, 4)
    assert stat is not None and abs(stat) < 1.0


def test_h4_does_not_fund_when_the_mean_is_negative():
    from nexttrade.data import Market
    from nexttrade.evaluation.fade_holdout import evaluate_fade_holdout

    n = 40
    close = np.linspace(100, 140, n)[:, None]
    dates = np.array([20160101 + i for i in range(n)])
    market = Market(
        symbols=["TSLA"],
        names=["Tesla"],
        asset_classes=["equity"],
        venues=["yahoo"],
        hour_index=np.arange(n) * 24,
        open=close,
        high=close,
        low=close,
        close=close,
        volume=np.ones_like(close),
        prints=np.ones_like(close),
        imbalance=np.zeros_like(close),
        funding=np.zeros_like(close),
    )
    market.utc_date = dates
    items = [
        {
            "seen": "2016-01-01T12:00:00+00:00",
            "title": "TESLA",
            "url": "http://example.test/t",
            "source": "gdelt_export",
            "symbols": ["TSLA"],
            "polarity": 1.0,
            "hype": False,
        }
    ]
    report = evaluate_fade_holdout(market, items=items)
    assert report["funded"] is False
    assert report["sleeve"] == "report-only"
    assert report["h4"]["stat_pass"] is False


def test_pbo_collapses_clones_and_flat_paths():
    from nexttrade.evaluation.metrics import collapse_candidate_paths

    noisy = np.array([0.01, -0.02, 0.03, 0.01])
    other = np.array([0.02, 0.01, -0.01, 0.0])
    kept = collapse_candidate_paths([noisy, noisy.copy(), np.zeros(4), other])
    assert len(kept) == 2


def test_gates_are_unchanged():
    settings = Settings()
    assert settings.dsr_min == 0.95
    assert settings.pbo_max == 0.20
    assert settings.max_gross_pct <= 1.0


def test_shortvol_stays_off_without_the_flag(monkeypatch):
    monkeypatch.delenv("NEXTTRADE_SHORTVOL", raising=False)
    from nexttrade.shortvol.eval import evaluate_shortvol

    assert evaluate_shortvol(object())["ran"] is False


def test_shortvol_windows_match_the_preregistration():
    from nexttrade.shortvol.eval import banned, covid, holdout, rate_label, stress

    assert holdout(20140602) and holdout(20151231) and not holdout(20160104)
    assert banned(20220615) and banned(20240301) and not banned(20240701)
    assert stress(20100104) and stress(20240702) and not stress(20140602) and not stress(20220615)
    assert rate_label(20140602) == "other"
    assert rate_label(20151217) == "hike"
    assert rate_label(20200301) == "cut"
    assert rate_label(20240919) == "cut"
    assert rate_label(20220317) == "hike"
    assert rate_label(20260917) == "hike"
    assert covid(20200301) and not covid(20200401)


def test_short_file_parser_reads_both_layouts():
    from nexttrade.shortvol.feeds import parse_short_file

    modern = "Date|Symbol|ShortVolume|ShortExemptVolume|TotalVolume|Market\n20140102|SPY|40|1|100|Q\n"
    older = "Date|Symbol|ShortVolume|TotalVolume|Market\n20090803|SPY|25|100|Q\n20090803|QQQ|10|40|Q\n"
    assert parse_short_file(modern, {"SPY"})["SPY"] == (40.0, 100.0)
    assert parse_short_file(older, {"SPY", "QQQ"})["QQQ"] == (10.0, 40.0)


def test_extreme_short_volume_fires_and_the_banned_window_is_dropped():
    from nexttrade.shortvol.eval import NAMES, score_panel

    early = [20100101 + i for i in range(65)]
    hold = [20140602 + i for i in range(8)]
    late = [20220601 + i for i in range(7)]
    calendar = np.array(early + hold + late)
    n = calendar.size
    close = np.full((n, len(NAMES)), 100.0)
    close[65:, 0] = 100.0 * np.cumprod(np.full(n - 65, 1.01))
    vix = np.full(n, 12.0)
    vix[65] = 30.0
    spy = {int(day): 0.10 for day in early}
    spy[20140601] = 0.01
    spy[20140602] = 0.80
    spy[20220601] = 0.80
    rows = [spy if symbol == "SPY" else {} for symbol in NAMES]
    # 20140601 is not on the calendar; the holdout spike is.
    report = score_panel(calendar, close, vix, rows)
    h12, h12b = report["hypotheses"]
    assert h12["n"] >= 1
    assert h12b["n"] >= 1
    assert h12["sleeve"] == "report-only"
    assert all(cell["year"] != "2022" for cell in report["years"])
    assert report["pbo"] is None or report["sleeve"] == "report-only"


def test_private_output_is_gitignored():
    from pathlib import Path

    text = Path(".gitignore").read_text() if Path(".gitignore").exists() else Path("../.gitignore").read_text()
    # The check is the repo rule, not a file we might write.
    root = Path(__file__).resolve().parents[2]
    assert "/data/" in (root / ".gitignore").read_text()
