import numpy as np

from nexttrade.anomalies import detect, venue_is_reputable
from nexttrade.sentiment import ReadBudget, TwitterAdapter, parse_reddit_listing, parse_rss
from nexttrade.sentiment.linker import link_post
from nexttrade.sentiment.scoring import Event, Source, build_sentiment, event_study


def _flat(n=120, assets=3):
    close = np.full((n, assets), 100.0)
    high = close * 1.001
    low = close * 0.999
    volume = np.ones_like(close)
    prints = np.ones_like(close) * 10
    imbalance = np.zeros_like(close)
    hype = np.zeros_like(close)
    intensity = np.zeros_like(close)
    return close, high, low, volume, prints, imbalance, hype, intensity


def test_wash_spoof_and_pump_change_the_size_multiplier():
    close, high, low, volume, prints, imbalance, hype, intensity = _flat()
    # Wash: huge volume and prints, no range.
    volume[80, 0] = 50
    prints[80, 0] = 400
    high[80, 0] = 100.01
    low[80, 0] = 99.99
    close[80, 0] = 100.0
    # Spoof: imbalance flips, price does not follow.
    imbalance[90, 1] = 0.95
    imbalance[91, 1] = -0.9
    close[91, 1] = close[90, 1]
    # Pump with a pile of hype.
    close[100, 2] = 110
    high[100, 2] = 110
    hype[100, 2] = 4
    mult, hits = detect(
        ["BTC-USD", "ETH-USD", "DOGE-USD"],
        ["crypto", "crypto", "crypto"],
        ["binance", "binance", "off-exchange"],
        close, high, low, volume, prints, imbalance, hype, intensity,
    )
    kinds = {hit.kind for hit in hits}
    assert "wash_like" in kinds
    assert "spoof" in kinds
    assert "pump_dump" in kinds or "coordinated_hype" in kinds
    assert mult[80, 0] < 1.0
    assert mult[91, 1] == 0.0
    assert mult[100, 2] == 0.0
    assert venue_is_reputable("binance", "crypto")
    assert venue_is_reputable("kraken", "crypto")
    assert not venue_is_reputable("off-exchange", "crypto")


def test_indirect_links_and_rss():
    assert "TSLA" in link_post("looking at production pace", handle="elonmusk")
    assert "DOGE-USD" in link_post("looking at production pace", handle="elonmusk")
    assert link_post("OPEC cuts supply") == ["CL=F"]
    assert "NVDA" in link_post("Blackwell gpu demand is the story")
    assert "GC=F" in link_post("Powell and the real yield", handle="fedwatch")
    rss = parse_rss(
        """<?xml version="1.0"?><rss><channel>
        <item><title>OPEC supply note</title><link>http://example.test</link></item>
        </channel></rss>"""
    )
    assert rss[0]["assets"] == ["CL=F"]
    reddit = parse_reddit_listing({"data": {"children": [{"data": {"title": "NVIDIA gpu shortage"}}]}})
    assert "NVDA" in reddit[0]["assets"]


def test_hype_source_is_downweighted_and_event_study_is_short_horizon():
    rng = np.random.default_rng(9)
    close = np.cumprod(1 + rng.normal(0, 0.002, size=(200, 1)), axis=0) * 100
    events = []
    for t in range(10, 180):
        fwd = close[t + 1, 0] / close[t, 0] - 1
        if abs(fwd) < 1e-8:
            continue
        # Skilled source matches the next hour. Hype source is a coin flip.
        events.append(Event(t, "skilled", 0, 1 if fwd > 0 else -1, "synthetic", False))
        events.append(Event(t, "hype", 0, 1 if rng.random() < 0.45 else -1, "noise", True))
    sources = [Source("skilled", "Skilled", "news", _skill=0.7), Source("hype", "Hype", "hype", _skill=0.45)]
    state = build_sentiment(events, sources, close, lookback=2, horizon=1)
    by_id = {s.id: s for s in state.sources}
    assert by_id["skilled"].credibility > by_id["hype"].credibility
    study = {row["source"]: row for row in event_study(events, close, sources)}
    assert study["skilled"]["h1"] > 0
    # The 24-hour column is not the thing we would hold.
    assert study["skilled"]["n"] > 20


def test_twitter_budget_and_disabled_adapter():
    budget = ReadBudget(daily=1000, per_minute=30)
    now = 1_700_000_000.0
    for _ in range(30):
        assert budget.spend(1, now)
    assert budget.can_spend(1, now) is False
    assert budget.spend(1, now + 61)
    limited = ReadBudget(daily=5, per_minute=30)
    assert limited.spend(5, now)
    assert limited.can_spend(1, now) is False
    off = TwitterAdapter(bearer_token="")
    assert off.enabled is False
    assert off.fetch(["elonmusk"]) == []
    on = TwitterAdapter(bearer_token="test-token", daily_reads=10, per_minute=30, max_results=5)

    class Fake:
        def get(self, *args, **kwargs):
            assert "Bearer test-token" in kwargs["headers"]["Authorization"]
            return type("R", (), {"status_code": 200, "json": lambda self: {"data": [{"text": "oil supply", "id": "1"}]}})()

    rows = on.fetch(["opec"], client=Fake(), now=now)
    assert rows and "CL=F" in rows[0]["assets"]
    assert on.budget.used_today == 5
