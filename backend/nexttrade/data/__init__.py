"""Market container shared by the simulator, the research loop, and the paper feeds."""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from zoneinfo import ZoneInfo

import numpy as np

from nexttrade.sentiment.scoring import Event

NY = ZoneInfo("America/New_York")
UTC = timezone.utc
EPOCH = datetime(1970, 1, 1, tzinfo=UTC)


def hour_index_of(moment: datetime) -> int:
    moment = moment.astimezone(UTC)
    return int(moment.timestamp() // 3600)


def calendars(hour_index: np.ndarray) -> dict[str, np.ndarray]:
    n = int(hour_index.shape[0])
    hour_utc = np.empty(n, dtype=int)
    ny_hour = np.empty(n, dtype=int)
    ny_date = np.empty(n, dtype=np.int64)
    utc_date = np.empty(n, dtype=np.int64)
    weekday = np.empty(n, dtype=int)
    for i, raw in enumerate(hour_index):
        moment = EPOCH + timedelta(hours=int(raw))
        hour_utc[i] = moment.hour
        utc_date[i] = moment.year * 10000 + moment.month * 100 + moment.day
        local = moment.astimezone(NY)
        ny_hour[i] = local.hour
        ny_date[i] = local.year * 10000 + local.month * 100 + local.day
        weekday[i] = local.weekday()
    return {
        "hour_utc": hour_utc,
        "ny_hour": ny_hour,
        "ny_date": ny_date,
        "utc_date": utc_date,
        "weekday": weekday,
    }


@dataclass
class Market:
    symbols: list[str]
    names: list[str]
    asset_classes: list[str]
    venues: list[str]
    hour_index: np.ndarray
    open: np.ndarray
    high: np.ndarray
    low: np.ndarray
    close: np.ndarray
    volume: np.ndarray
    prints: np.ndarray
    imbalance: np.ndarray
    funding: np.ndarray
    events: list[Event] = field(default_factory=list)
    hour_utc: np.ndarray = field(default_factory=lambda: np.zeros(0, dtype=int))
    ny_hour: np.ndarray = field(default_factory=lambda: np.zeros(0, dtype=int))
    ny_date: np.ndarray = field(default_factory=lambda: np.zeros(0, dtype=np.int64))
    utc_date: np.ndarray = field(default_factory=lambda: np.zeros(0, dtype=np.int64))
    weekday: np.ndarray = field(default_factory=lambda: np.zeros(0, dtype=int))
    # 1 where that date had a real print. Leading history and gaps stay 0 so a
    # forward-filled price cannot be traded before the asset existed.
    tradable: np.ndarray | None = None
    # Causal next-period return forecast, aligned so index t uses data through t.
    forecast: np.ndarray | None = None

    def __post_init__(self) -> None:
        if self.hour_utc.size != self.close.shape[0]:
            cal = calendars(self.hour_index)
            self.hour_utc = cal["hour_utc"]
            self.ny_hour = cal["ny_hour"]
            self.ny_date = cal["ny_date"]
            self.utc_date = cal["utc_date"]
            self.weekday = cal["weekday"]

    @property
    def n(self) -> int:
        return int(self.close.shape[0])

    @property
    def n_assets(self) -> int:
        return int(self.close.shape[1])

    def prefix(self, end: int) -> "Market":
        end = int(end)
        return Market(
            symbols=self.symbols,
            names=self.names,
            asset_classes=self.asset_classes,
            venues=self.venues,
            hour_index=self.hour_index[:end],
            open=self.open[:end],
            high=self.high[:end],
            low=self.low[:end],
            close=self.close[:end],
            volume=self.volume[:end],
            prints=self.prints[:end],
            imbalance=self.imbalance[:end],
            funding=self.funding[:end],
            events=[event for event in self.events if event.t < end],
            hour_utc=self.hour_utc[:end],
            ny_hour=self.ny_hour[:end],
            ny_date=self.ny_date[:end],
            utc_date=self.utc_date[:end],
            weekday=self.weekday[:end],
            tradable=None if self.tradable is None else self.tradable[:end],
            forecast=None if self.forecast is None else self.forecast[:end],
        )

    def clone(self) -> "Market":
        return Market(
            symbols=list(self.symbols),
            names=list(self.names),
            asset_classes=list(self.asset_classes),
            venues=list(self.venues),
            hour_index=self.hour_index.copy(),
            open=self.open.copy(),
            high=self.high.copy(),
            low=self.low.copy(),
            close=self.close.copy(),
            volume=self.volume.copy(),
            prints=self.prints.copy(),
            imbalance=self.imbalance.copy(),
            funding=self.funding.copy(),
            events=[
                Event(e.t, e.source, e.asset, e.direction, e.text, e.hype) for e in self.events
            ],
            hour_utc=self.hour_utc.copy(),
            ny_hour=self.ny_hour.copy(),
            ny_date=self.ny_date.copy(),
            utc_date=self.utc_date.copy(),
            weekday=self.weekday.copy(),
            tradable=None if self.tradable is None else self.tradable.copy(),
            forecast=None if self.forecast is None else self.forecast.copy(),
        )
