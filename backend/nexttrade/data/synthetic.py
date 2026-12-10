"""Deterministic demo tape. Prices are simulated. Posts are labeled synthetic.

The hidden `_skill` on a source decides how often a demo post's direction
matches the next hour. The trading system never reads `_skill`. It only sees
the post and, later, whether the next hour agreed.
"""

from __future__ import annotations

from datetime import datetime, timedelta, timezone

import numpy as np

from nexttrade.data import Market, hour_index_of
from nexttrade.sentiment.scoring import Event, Source, default_sources
from nexttrade.universe import UNIVERSE

UTC = timezone.utc
DEMO_END = datetime(2026, 12, 1, tzinfo=UTC)

_SOURCE_ASSETS = {
    "fedwatch": ("GC=F",),
    "reuters_cmd": ("CL=F", "GC=F"),
    "semibrief": ("NVDA",),
    "elonmusk": ("TSLA", "DOGE-USD"),
    "coindesk": ("BTC-USD", "ETH-USD"),
    "moonboy": ("BTC-USD",),
    "tsla_parody": ("TSLA",),
    "oil_rumors": ("CL=F",),
    "doge_army": ("DOGE-USD",),
}

_TEMPLATES = {
    "fedwatch": "Synthetic demo post: real-yield note ahead of the 8:30 ET release window.",
    "reuters_cmd": "Synthetic demo post: commodity desk flags a supply headline.",
    "semibrief": "Synthetic demo post: AI accelerator shipment chatter.",
    "elonmusk": "Synthetic demo post: production-pace remark. Not a real tweet.",
    "coindesk": "Synthetic demo post: crypto market wrap.",
    "moonboy": "Synthetic demo post: high-volume hype, no new information.",
    "tsla_parody": "Synthetic demo post: parody account copying a car headline.",
    "oil_rumors": "Synthetic demo post: unverified barrel rumor.",
    "doge_army": "Synthetic demo post: coordinated meme-coin chatter.",
}


class SyntheticTape:
    def __init__(self, n_bars: int, seed: int = 7, end: datetime = DEMO_END) -> None:
        self.rng = np.random.default_rng(seed)
        self.sources = default_sources()
        self.end = end
        start = end - timedelta(hours=n_bars - 1)
        self.hour0 = hour_index_of(start)
        self.market = self._build(n_bars)

    def _build(self, n_bars: int) -> Market:
        rng = self.rng
        symbols = [asset.symbol for asset in UNIVERSE]
        index = {symbol: i for i, symbol in enumerate(symbols)}
        n_assets = len(symbols)
        start_px = np.array([67500.0, 3550.0, 175.0, 0.16, 2680.0, 71.0, 138.0, 248.0])
        daily_vol = np.array([0.028, 0.034, 0.048, 0.062, 0.008, 0.018, 0.025, 0.032])
        hour_vol = daily_vol / np.sqrt(24.0)
        # crypto, risk, oil, chip, elon, rates
        load = np.array(
            [
                [1.00, 0.35, 0.00, 0.05, 0.05, 0.00],
                [0.90, 0.40, 0.00, 0.05, 0.05, 0.00],
                [0.80, 0.45, 0.00, 0.08, 0.05, 0.00],
                [0.55, 0.30, 0.00, 0.00, 0.70, 0.00],
                [0.00, -0.25, 0.05, 0.00, 0.00, 0.55],
                [0.05, 0.20, 0.90, 0.00, 0.00, 0.05],
                [0.10, 0.55, 0.00, 0.80, 0.05, -0.05],
                [0.08, 0.50, 0.00, 0.10, 0.65, 0.00],
            ]
        )
        factors = np.zeros((n_bars, 6))
        regime = 0
        for t in range(1, n_bars):
            if rng.random() < 0.03:
                regime = int(rng.integers(0, 4))
            drift = np.zeros(6)
            if regime == 1:
                drift[0] = 0.00012
                drift[1] = 0.00008
            elif regime == 2:
                drift[0] = -0.00012
                drift[1] = -0.00008
            elif regime == 3:
                drift[1] = -0.0002
                drift[5] = 0.00005
            shock = rng.normal(0.0, 1.0, size=6) * np.array([0.004, 0.003, 0.004, 0.004, 0.005, 0.0015])
            factors[t] = 0.2 * factors[t - 1] + drift + shock
        idio = rng.normal(0.0, 1.0, size=(n_bars, n_assets)) * hour_vol
        asset_ret = factors @ load.T + idio
        asset_ret[0] = 0.0
        close = np.empty((n_bars, n_assets))
        close[0] = start_px
        for t in range(1, n_bars):
            close[t] = close[t - 1] * np.exp(np.clip(asset_ret[t], -0.08, 0.08))
        open_ = np.vstack([close[0], close[:-1]])
        wick_up = np.abs(rng.normal(0.0008, 0.0006, size=close.shape))
        wick_dn = np.abs(rng.normal(0.0008, 0.0006, size=close.shape))
        high = np.maximum(open_, close) * (1.0 + wick_up)
        low = np.minimum(open_, close) * (1.0 - wick_dn)
        volume = rng.lognormal(mean=0.0, sigma=0.35, size=close.shape)
        volume *= np.array([1.4, 1.2, 1.0, 1.1, 0.6, 0.7, 0.8, 0.9])
        prints = rng.poisson(20, size=close.shape).astype(float) * volume
        imbalance = np.clip(rng.normal(0.0, 0.25, size=close.shape), -1.0, 1.0)
        funding = np.zeros_like(close)
        funding_level = np.zeros(4)
        for t in range(1, n_bars):
            funding_level = 0.95 * funding_level + rng.normal(0.0, 0.00004, size=4)
            funding[t, :4] = funding_level
        # Planted anomalies the detector is meant to see. Still causal: the
        # plant is part of the tape, not a label the sizer reads directly.
        for t in range(80, n_bars, 420):
            j = int(t // 420) % n_assets
            low[t, j] = min(low[t, j], close[t, j] * 0.965)
            high[t, j] = max(high[t, j], close[t, j] * 1.002)
            close[t, j] = open_[t, j] * 1.0005
            volume[t, j] *= 2.5
        for t in range(140, n_bars, 510):
            j = t % 4  # crypto names only
            volume[t, j] *= 8.0
            prints[t, j] *= 12.0
            high[t, j] = close[t, j] * 1.0004
            low[t, j] = close[t, j] * 0.9996
            open_[t, j] = close[t, j]
        for t in range(200, n_bars - 1, 640):
            j = (t // 64) % n_assets
            imbalance[t, j] = 0.92
            imbalance[t + 1, j] = -0.88
            close[t + 1, j] = close[t, j] * (1.0 + rng.normal(0.0, 0.0002))
        events: list[Event] = []
        sources = self.sources
        post_p = {"news": 0.04, "account": 0.03, "hype": 0.07}
        for t in range(1, n_bars - 1):
            for source in sources:
                if rng.random() > post_p[source.kind]:
                    continue
                symbols_for = _SOURCE_ASSETS[source.id]
                symbol = symbols_for[int(rng.integers(0, len(symbols_for)))]
                asset = index[symbol]
                fwd = close[t + 1, asset] / close[t, asset] - 1.0
                if abs(fwd) < 1e-8:
                    continue
                truthful = rng.random() < source._skill
                direction = (1 if fwd > 0 else -1) if truthful else (-1 if fwd > 0 else 1)
                events.append(
                    Event(
                        t=t,
                        source=source.id,
                        asset=asset,
                        direction=direction,
                        text=_TEMPLATES[source.id],
                        hype=source.kind == "hype",
                    )
                )
            if t % 600 == 0:
                # Coordinated hype cluster on BTC, plus a price pop, so the pump rule has a tape to see.
                btc = index["BTC-USD"]
                close[t, btc] = close[t - 1, btc] * 1.035
                high[t, btc] = close[t, btc]
                for source in sources:
                    if source.kind != "hype":
                        continue
                    events.append(
                        Event(t, source.id, btc, 1, _TEMPLATES[source.id], True)
                    )
        hour_index = self.hour0 + np.arange(n_bars, dtype=np.int64)
        venues = []
        for asset in UNIVERSE:
            if asset.asset_class == "crypto":
                venues.append("binance")
            elif asset.asset_class == "commodity":
                venues.append("cme-proxy")
            else:
                venues.append("nasdaq")
        return Market(
            symbols=symbols,
            names=[asset.name for asset in UNIVERSE],
            asset_classes=[asset.asset_class for asset in UNIVERSE],
            venues=venues,
            hour_index=hour_index,
            open=open_,
            high=high,
            low=np.minimum(low, np.minimum(open_, close)),
            close=close,
            volume=volume,
            prints=prints,
            imbalance=np.clip(imbalance, -1, 1),
            funding=funding,
            events=events,
        )


def demo_market(n_bars: int, seed: int = 7) -> Market:
    return SyntheticTape(n_bars, seed=seed).market
